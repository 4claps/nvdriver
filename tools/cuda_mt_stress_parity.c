/* Multi-Thread Concurrent CUDA Stress & Resource-Leak Parity Test
 * Compares stock nvidia.ko (580.178.04) against nvidia_rs.ko on Tesla V100 (SM70).
 *
 * Build:
 *   cc -O2 -Wall -Wextra -pthread tools/cuda_mt_stress_parity.c -ldl \
 *      -o target/hardware-hello/cuda-mt-stress-parity
 *
 * Tests:
 *   1. 4-Thread Concurrent Primary Context Stress:
 *      Retain primary context, spawn 4 pthreads; each thread creates its own
 *      CUstream & CUevent, runs 16 iterations of cuMemAlloc (64 KiB) +
 *      cuMemAllocHost + cuMemcpyHtoDAsync + SM70 kernel + cuMemcpyDtoHAsync +
 *      cuEventRecord + cuEventSynchronize + cuMemFree + cuMemFreeHost,
 *      verifying exact output and computing a deterministic per-thread FNV-1a digest.
 *   2. Cross-Thread Producer/Consumer cuStreamWaitEvent:
 *      Thread A launches kernel & records event on Stream A; Thread B waits on
 *      Stream A's event via cuStreamWaitEvent on Stream B, consumes the buffer
 *      in a second kernel, and verifies exact output digest.
 *   3. Repeated Context Create/Destroy Leak Check:
 *      8 consecutive full cuCtxCreate_v2 -> cuMemAlloc (4 MiB) -> cuMemsetD32 ->
 *      SM70 kernel -> cuMemcpyDtoH -> cuMemFree -> cuCtxDestroy_v2 cycles,
 *      verifying every cycle succeeds with identical digest and zero exhaustion.
 */
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <pthread.h>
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

/* SM70 PTX module:
 * 1. vec_xform_inplace(ptr, xor_mask, add_val, count):
 *      ptr[i] = (ptr[i] ^ xor_mask) + add_val
 * 2. vec_prod_mix(in_ptr, out_ptr, rounds, count):
 *      v = in_ptr[i]; repeat `rounds` times: v = (v ^ 0x5A3C9617u) + (i * 2654435761u);
 *      out_ptr[i] = v;
 * 3. vec_cons_mix(in_ptr, out_ptr, add_val, count):
 *      v = in_ptr[i];
 *      out_ptr[i] = ((v ^ 0xA5C369E8u) + add_val) ^ (i * 2246822519u);
 */
static char PTX_MODULE[] =
    ".version 6.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    "\n"
    ".visible .entry vec_xform_inplace(\n"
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
    "    @%p1 bra DONE1;\n"
    "    ld.param.u64 %rd1, [buf_ptr];\n"
    "    ld.param.u32 %r6, [xor_mask];\n"
    "    ld.param.u32 %r7, [add_val];\n"
    "    mul.wide.u32 %rd2, %r4, 4;\n"
    "    add.u64 %rd3, %rd1, %rd2;\n"
    "    ld.global.u32 %r8, [%rd3];\n"
    "    xor.b32 %r9, %r8, %r6;\n"
    "    add.u32 %r9, %r9, %r7;\n"
    "    st.global.u32 [%rd3], %r9;\n"
    "DONE1:\n"
    "    ret;\n"
    "}\n"
    "\n"
    ".visible .entry vec_prod_mix(\n"
    "    .param .u64 in_ptr,\n"
    "    .param .u64 out_ptr,\n"
    "    .param .u32 rounds,\n"
    "    .param .u32 count\n"
    ") {\n"
    "    .reg .u32 %r<12>;\n"
    "    .reg .u64 %rd<6>;\n"
    "    .reg .pred %p<3>;\n"
    "    mov.u32 %r1, %ctaid.x;\n"
    "    mov.u32 %r2, %ntid.x;\n"
    "    mov.u32 %r3, %tid.x;\n"
    "    mad.lo.u32 %r4, %r1, %r2, %r3;\n"
    "    ld.param.u32 %r5, [count];\n"
    "    setp.ge.u32 %p1, %r4, %r5;\n"
    "    @%p1 bra DONE2;\n"
    "    ld.param.u64 %rd1, [in_ptr];\n"
    "    ld.param.u64 %rd2, [out_ptr];\n"
    "    ld.param.u32 %r6, [rounds];\n"
    "    mul.wide.u32 %rd3, %r4, 4;\n"
    "    add.u64 %rd4, %rd1, %rd3;\n"
    "    add.u64 %rd5, %rd2, %rd3;\n"
    "    ld.global.u32 %r7, [%rd4];\n"
    "    mul.lo.u32 %r8, %r4, 2654435761;\n"
    "    mov.u32 %r9, 0;\n"
    "LOOP2:\n"
    "    setp.ge.u32 %p2, %r9, %r6;\n"
    "    @%p2 bra STORE2;\n"
    "    xor.b32 %r7, %r7, 1513920023;\n"
    "    add.u32 %r7, %r7, %r8;\n"
    "    add.u32 %r9, %r9, 1;\n"
    "    bra LOOP2;\n"
    "STORE2:\n"
    "    st.global.u32 [%rd5], %r7;\n"
    "DONE2:\n"
    "    ret;\n"
    "}\n"
    "\n"
    ".visible .entry vec_cons_mix(\n"
    "    .param .u64 in_ptr,\n"
    "    .param .u64 out_ptr,\n"
    "    .param .u32 add_val,\n"
    "    .param .u32 count\n"
    ") {\n"
    "    .reg .u32 %r<11>;\n"
    "    .reg .u64 %rd<6>;\n"
    "    .reg .pred %p<2>;\n"
    "    mov.u32 %r1, %ctaid.x;\n"
    "    mov.u32 %r2, %ntid.x;\n"
    "    mov.u32 %r3, %tid.x;\n"
    "    mad.lo.u32 %r4, %r1, %r2, %r3;\n"
    "    ld.param.u32 %r5, [count];\n"
    "    setp.ge.u32 %p1, %r4, %r5;\n"
    "    @%p1 bra DONE3;\n"
    "    ld.param.u64 %rd1, [in_ptr];\n"
    "    ld.param.u64 %rd2, [out_ptr];\n"
    "    ld.param.u32 %r6, [add_val];\n"
    "    mul.wide.u32 %rd3, %r4, 4;\n"
    "    add.u64 %rd4, %rd1, %rd3;\n"
    "    add.u64 %rd5, %rd2, %rd3;\n"
    "    ld.global.u32 %r7, [%rd4];\n"
    "    xor.b32 %r8, %r7, 2781047272;\n"
    "    add.u32 %r8, %r8, %r6;\n"
    "    mul.lo.u32 %r9, %r4, 2246822519;\n"
    "    xor.b32 %r10, %r8, %r9;\n"
    "    st.global.u32 [%rd5], %r10;\n"
    "DONE3:\n"
    "    ret;\n"
    "}\n";

typedef struct {
    CUresult (*cuInit)(unsigned int);
    CUresult (*cuDeviceGetCount)(int *);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice);
    CUresult (*cuCtxCreate)(CUcontext *, unsigned int, CUdevice);
    CUresult (*cuCtxDestroy)(CUcontext);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuCtxSynchronize)(void);
    CUresult (*cuModuleLoadData)(CUmodule *, const void *);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuModuleUnload)(CUmodule);
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemAllocHost)(void **, size_t);
    CUresult (*cuMemFreeHost)(void *);
    CUresult (*cuMemsetD32)(CUdeviceptr, unsigned int, size_t);
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
    CUresult (*cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
    CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
    CUresult (*cuStreamCreate)(CUstream *, unsigned int);
    CUresult (*cuStreamSynchronize)(CUstream);
    CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned int);
    CUresult (*cuStreamDestroy)(CUstream);
    CUresult (*cuEventCreate)(CUevent *, unsigned int);
    CUresult (*cuEventRecord)(CUevent, CUstream);
    CUresult (*cuEventSynchronize)(CUevent);
    CUresult (*cuEventDestroy)(CUevent);
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void **, void **);
} CudaApi;

static void *must_sym(void *lib, const char *name) {
    void *p = dlsym(lib, name);
    if (!p) {
        fprintf(stderr, "missing symbol %s\n", name);
        exit(2);
    }
    return p;
}

static uint64_t fnv1a_update(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t fnv1a_init(void) {
    return 14695981039346656037ULL;
}

/* =========================================================================
 * Test 1: 4-Thread Concurrent Primary Context Stress
 * ========================================================================= */
#define MT_THREADS 4
#define MT_ITERS   16
#define MT_BYTES   (64u * 1024u)
#define MT_WORDS   (MT_BYTES / 4u)

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int arrived;
    int target;
    int aborted;
} MtStartGate;

static int mt_gate_wait(MtStartGate *g) {
    pthread_mutex_lock(&g->mu);
    g->arrived++;
    if (g->arrived >= g->target) {
        pthread_cond_broadcast(&g->cv);
    }
    while (g->arrived < g->target && !g->aborted) {
        pthread_cond_wait(&g->cv, &g->mu);
    }
    int aborted = g->aborted;
    pthread_mutex_unlock(&g->mu);
    return aborted;
}

typedef struct {
    const CudaApi *api;
    CUcontext ctx;
    CUfunction fn_xform;
    MtStartGate *gate;
    int tid;
    int ok;
    int failed_iter;
    int failed_rc;
    char fail_step[64];
    uint64_t digest;
} MtWorkerArg;

static void *mt_worker(void *arg_v) {
    MtWorkerArg *a = (MtWorkerArg *)arg_v;
    const CudaApi *cu = a->api;
    a->ok = 0;
    a->failed_iter = -1;
    a->failed_rc = 0;
    a->fail_step[0] = '\0';
    a->digest = fnv1a_init();

    CUresult rc = cu->cuCtxSetCurrent(a->ctx);
    if (rc != 0) {
        a->failed_rc = rc;
        snprintf(a->fail_step, sizeof(a->fail_step), "cuCtxSetCurrent");
        mt_gate_wait(a->gate);
        return NULL;
    }

    CUstream stream = NULL;
    CUevent ev = NULL;
    rc = cu->cuStreamCreate(&stream, 0);
    if (rc != 0) {
        a->failed_rc = rc;
        snprintf(a->fail_step, sizeof(a->fail_step), "cuStreamCreate");
        mt_gate_wait(a->gate);
        return NULL;
    }
    rc = cu->cuEventCreate(&ev, 0);
    if (rc != 0) {
        a->failed_rc = rc;
        snprintf(a->fail_step, sizeof(a->fail_step), "cuEventCreate");
        cu->cuStreamDestroy(stream);
        mt_gate_wait(a->gate);
        return NULL;
    }

    /* Synchronize all 4 threads so they hit the driver concurrently */
    if (mt_gate_wait(a->gate)) {
        a->failed_rc = -1;
        snprintf(a->fail_step, sizeof(a->fail_step), "gate_aborted");
        goto cleanup;
    }

    uint64_t h = fnv1a_init();
    for (int iter = 0; iter < MT_ITERS; iter++) {
        CUdeviceptr d_buf = 0;
        void *h_raw = NULL;

        rc = cu->cuMemAlloc(&d_buf, MT_BYTES);
        if (rc != 0) {
            a->failed_iter = iter;
            a->failed_rc = rc;
            snprintf(a->fail_step, sizeof(a->fail_step), "cuMemAlloc");
            goto cleanup;
        }
        rc = cu->cuMemAllocHost(&h_raw, MT_BYTES);
        if (rc != 0) {
            a->failed_iter = iter;
            a->failed_rc = rc;
            snprintf(a->fail_step, sizeof(a->fail_step), "cuMemAllocHost");
            cu->cuMemFree(d_buf);
            goto cleanup;
        }

        uint32_t *h_buf = (uint32_t *)h_raw;
        uint32_t seed = 0x10000000u * (uint32_t)(a->tid + 1) + 0x00010001u * (uint32_t)(iter + 1);
        for (uint32_t i = 0; i < MT_WORDS; i++) {
            h_buf[i] = seed ^ (i * 2654435761u);
        }

        rc = cu->cuMemcpyHtoDAsync(d_buf, h_buf, MT_BYTES, stream);
        if (rc != 0) {
            a->failed_iter = iter;
            a->failed_rc = rc;
            snprintf(a->fail_step, sizeof(a->fail_step), "cuMemcpyHtoDAsync");
            cu->cuMemFreeHost(h_raw);
            cu->cuMemFree(d_buf);
            goto cleanup;
        }

        uint32_t xor_mask = 0xA5A50000u ^ ((uint32_t)a->tid << 8) ^ (uint32_t)iter;
        uint32_t add_val = 0x0013579Bu + (uint32_t)(a->tid * 97 + iter * 13);
        uint32_t count = MT_WORDS;
        void *params[] = { &d_buf, &xor_mask, &add_val, &count };
        unsigned int block = 256;
        unsigned int grid = (MT_WORDS + block - 1u) / block;

        rc = cu->cuLaunchKernel(a->fn_xform, grid, 1, 1, block, 1, 1, 0, stream, params, NULL);
        if (rc != 0) {
            a->failed_iter = iter;
            a->failed_rc = rc;
            snprintf(a->fail_step, sizeof(a->fail_step), "cuLaunchKernel");
            cu->cuMemFreeHost(h_raw);
            cu->cuMemFree(d_buf);
            goto cleanup;
        }

        rc = cu->cuMemcpyDtoHAsync(h_buf, d_buf, MT_BYTES, stream);
        if (rc != 0) {
            a->failed_iter = iter;
            a->failed_rc = rc;
            snprintf(a->fail_step, sizeof(a->fail_step), "cuMemcpyDtoHAsync");
            cu->cuMemFreeHost(h_raw);
            cu->cuMemFree(d_buf);
            goto cleanup;
        }

        rc = cu->cuEventRecord(ev, stream);
        if (rc != 0) {
            a->failed_iter = iter;
            a->failed_rc = rc;
            snprintf(a->fail_step, sizeof(a->fail_step), "cuEventRecord");
            cu->cuMemFreeHost(h_raw);
            cu->cuMemFree(d_buf);
            goto cleanup;
        }

        rc = cu->cuEventSynchronize(ev);
        if (rc != 0) {
            a->failed_iter = iter;
            a->failed_rc = rc;
            snprintf(a->fail_step, sizeof(a->fail_step), "cuEventSynchronize");
            cu->cuMemFreeHost(h_raw);
            cu->cuMemFree(d_buf);
            goto cleanup;
        }

        for (uint32_t i = 0; i < MT_WORDS; i++) {
            uint32_t in_v = seed ^ (i * 2654435761u);
            uint32_t exp_v = (in_v ^ xor_mask) + add_val;
            if (h_buf[i] != exp_v) {
                a->failed_iter = iter;
                a->failed_rc = -1;
                snprintf(a->fail_step, sizeof(a->fail_step),
                         "mismatch_idx_%u_got_0x%08x_exp_0x%08x", i, h_buf[i], exp_v);
                cu->cuMemFreeHost(h_raw);
                cu->cuMemFree(d_buf);
                goto cleanup;
            }
        }

        h = fnv1a_update(h, h_buf, MT_BYTES);

        rc = cu->cuMemFree(d_buf);
        if (rc != 0) {
            a->failed_iter = iter;
            a->failed_rc = rc;
            snprintf(a->fail_step, sizeof(a->fail_step), "cuMemFree");
            cu->cuMemFreeHost(h_raw);
            goto cleanup;
        }

        rc = cu->cuMemFreeHost(h_raw);
        if (rc != 0) {
            a->failed_iter = iter;
            a->failed_rc = rc;
            snprintf(a->fail_step, sizeof(a->fail_step), "cuMemFreeHost");
            goto cleanup;
        }
    }

    a->digest = h;
    a->ok = 1;

cleanup:
    cu->cuEventDestroy(ev);
    cu->cuStreamDestroy(stream);
    return NULL;
}

/* =========================================================================
 * Test 2: Cross-Thread Producer/Consumer cuStreamWaitEvent
 * ========================================================================= */
#define PC_BYTES  (64u * 1024u)
#define PC_WORDS  (PC_BYTES / 4u)
#define PC_ROUNDS 64u
#define PC_ADD    0x07654321u

typedef struct {
    const CudaApi *api;
    CUcontext ctx;
    CUfunction fn_prod;
    CUfunction fn_cons;
    CUstream stream_a;
    CUstream stream_b;
    CUevent ev_prod;
    CUdeviceptr d_in;
    CUdeviceptr d_mid;
    CUdeviceptr d_out;
    uint32_t *h_in;
    uint32_t *h_out;

    pthread_mutex_t mu;
    pthread_cond_t cv;
    int ev_recorded;
    int prod_failed;

    int prod_ok;
    int prod_rc;
    char prod_step[64];

    int cons_ok;
    int cons_rc;
    char cons_step[64];
    uint64_t digest;
} ProdConsShared;

static void *producer_thread(void *arg_v) {
    ProdConsShared *s = (ProdConsShared *)arg_v;
    const CudaApi *cu = s->api;
    CUresult rc = cu->cuCtxSetCurrent(s->ctx);
    if (rc != 0) {
        s->prod_rc = rc;
        snprintf(s->prod_step, sizeof(s->prod_step), "cuCtxSetCurrent");
        goto signal_fail;
    }

    for (uint32_t i = 0; i < PC_WORDS; i++) {
        s->h_in[i] = 0x31415926u ^ (i * 1597334677u);
    }

    rc = cu->cuMemcpyHtoDAsync(s->d_in, s->h_in, PC_BYTES, s->stream_a);
    if (rc != 0) {
        s->prod_rc = rc;
        snprintf(s->prod_step, sizeof(s->prod_step), "cuMemcpyHtoDAsync");
        goto signal_fail;
    }

    uint32_t rounds = PC_ROUNDS;
    uint32_t count = PC_WORDS;
    void *params[] = { &s->d_in, &s->d_mid, &rounds, &count };
    unsigned int block = 256;
    unsigned int grid = (PC_WORDS + block - 1u) / block;

    rc = cu->cuLaunchKernel(s->fn_prod, grid, 1, 1, block, 1, 1, 0, s->stream_a, params, NULL);
    if (rc != 0) {
        s->prod_rc = rc;
        snprintf(s->prod_step, sizeof(s->prod_step), "cuLaunchKernel_prod");
        goto signal_fail;
    }

    rc = cu->cuEventRecord(s->ev_prod, s->stream_a);
    if (rc != 0) {
        s->prod_rc = rc;
        snprintf(s->prod_step, sizeof(s->prod_step), "cuEventRecord");
        goto signal_fail;
    }

    pthread_mutex_lock(&s->mu);
    s->ev_recorded = 1;
    pthread_cond_signal(&s->cv);
    pthread_mutex_unlock(&s->mu);

    s->prod_ok = 1;
    return NULL;

signal_fail:
    pthread_mutex_lock(&s->mu);
    s->prod_failed = 1;
    pthread_cond_signal(&s->cv);
    pthread_mutex_unlock(&s->mu);
    return NULL;
}

static void *consumer_thread(void *arg_v) {
    ProdConsShared *s = (ProdConsShared *)arg_v;
    const CudaApi *cu = s->api;
    CUresult rc = cu->cuCtxSetCurrent(s->ctx);
    if (rc != 0) {
        s->cons_rc = rc;
        snprintf(s->cons_step, sizeof(s->cons_step), "cuCtxSetCurrent");
        return NULL;
    }

    pthread_mutex_lock(&s->mu);
    while (!s->ev_recorded && !s->prod_failed) {
        pthread_cond_wait(&s->cv, &s->mu);
    }
    int failed = s->prod_failed;
    pthread_mutex_unlock(&s->mu);

    if (failed) {
        s->cons_rc = -1;
        snprintf(s->cons_step, sizeof(s->cons_step), "producer_failed");
        return NULL;
    }

    rc = cu->cuStreamWaitEvent(s->stream_b, s->ev_prod, 0);
    if (rc != 0) {
        s->cons_rc = rc;
        snprintf(s->cons_step, sizeof(s->cons_step), "cuStreamWaitEvent");
        return NULL;
    }

    uint32_t add_val = PC_ADD;
    uint32_t count = PC_WORDS;
    void *params[] = { &s->d_mid, &s->d_out, &add_val, &count };
    unsigned int block = 256;
    unsigned int grid = (PC_WORDS + block - 1u) / block;

    rc = cu->cuLaunchKernel(s->fn_cons, grid, 1, 1, block, 1, 1, 0, s->stream_b, params, NULL);
    if (rc != 0) {
        s->cons_rc = rc;
        snprintf(s->cons_step, sizeof(s->cons_step), "cuLaunchKernel_cons");
        return NULL;
    }

    rc = cu->cuMemcpyDtoHAsync(s->h_out, s->d_out, PC_BYTES, s->stream_b);
    if (rc != 0) {
        s->cons_rc = rc;
        snprintf(s->cons_step, sizeof(s->cons_step), "cuMemcpyDtoHAsync");
        return NULL;
    }

    rc = cu->cuStreamSynchronize(s->stream_b);
    if (rc != 0) {
        s->cons_rc = rc;
        snprintf(s->cons_step, sizeof(s->cons_step), "cuStreamSynchronize");
        return NULL;
    }

    for (uint32_t i = 0; i < PC_WORDS; i++) {
        uint32_t v = 0x31415926u ^ (i * 1597334677u);
        uint32_t step = i * 2654435761u;
        for (uint32_t r = 0; r < PC_ROUNDS; r++) {
            v = (v ^ 0x5A3C9617u) + step;
        }
        uint32_t exp_v = ((v ^ 0xA5C369E8u) + PC_ADD) ^ (i * 2246822519u);
        if (s->h_out[i] != exp_v) {
            s->cons_rc = -1;
            snprintf(s->cons_step, sizeof(s->cons_step),
                     "mismatch_idx_%u_got_0x%08x_exp_0x%08x", i, s->h_out[i], exp_v);
            return NULL;
        }
    }

    s->digest = fnv1a_update(fnv1a_init(), s->h_out, PC_BYTES);
    s->cons_ok = 1;
    return NULL;
}

/* =========================================================================
 * Test 3: Repeated Context Create/Destroy Leak Check
 * ========================================================================= */
#define CTX_CYCLES      8
#define CTX_ALLOC_BYTES (4u * 1024u * 1024u)
#define CTX_ALLOC_WORDS (CTX_ALLOC_BYTES / 4u)
#define CTX_INIT_VAL    0xCAFEBABEu
#define CTX_XOR_MASK    0x55AA33CCu
#define CTX_ADD_VAL     0x01020304u

int main(void) {
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "dlopen libcuda.so.1 failed: %s\n", dlerror());
        return 2;
    }

    CudaApi cu;
    memset(&cu, 0, sizeof(cu));
    cu.cuInit = must_sym(lib, "cuInit");
    cu.cuDeviceGetCount = must_sym(lib, "cuDeviceGetCount");
    cu.cuDeviceGet = must_sym(lib, "cuDeviceGet");
    cu.cuDevicePrimaryCtxRetain = must_sym(lib, "cuDevicePrimaryCtxRetain");
    cu.cuDevicePrimaryCtxRelease = must_sym(lib, "cuDevicePrimaryCtxRelease_v2");
    cu.cuCtxCreate = must_sym(lib, "cuCtxCreate_v2");
    cu.cuCtxDestroy = must_sym(lib, "cuCtxDestroy_v2");
    cu.cuCtxSetCurrent = must_sym(lib, "cuCtxSetCurrent");
    cu.cuCtxSynchronize = must_sym(lib, "cuCtxSynchronize");
    cu.cuModuleLoadData = must_sym(lib, "cuModuleLoadData");
    cu.cuModuleGetFunction = must_sym(lib, "cuModuleGetFunction");
    cu.cuModuleUnload = must_sym(lib, "cuModuleUnload");
    cu.cuMemAlloc = must_sym(lib, "cuMemAlloc_v2");
    cu.cuMemFree = must_sym(lib, "cuMemFree_v2");
    cu.cuMemAllocHost = must_sym(lib, "cuMemAllocHost_v2");
    cu.cuMemFreeHost = must_sym(lib, "cuMemFreeHost");
    cu.cuMemsetD32 = must_sym(lib, "cuMemsetD32_v2");
    cu.cuMemcpyHtoDAsync = must_sym(lib, "cuMemcpyHtoDAsync_v2");
    cu.cuMemcpyDtoHAsync = must_sym(lib, "cuMemcpyDtoHAsync_v2");
    cu.cuMemcpyDtoH = must_sym(lib, "cuMemcpyDtoH_v2");
    cu.cuStreamCreate = must_sym(lib, "cuStreamCreate");
    cu.cuStreamSynchronize = must_sym(lib, "cuStreamSynchronize");
    cu.cuStreamWaitEvent = must_sym(lib, "cuStreamWaitEvent");
    cu.cuStreamDestroy = must_sym(lib, "cuStreamDestroy_v2");
    cu.cuEventCreate = must_sym(lib, "cuEventCreate");
    cu.cuEventRecord = must_sym(lib, "cuEventRecord");
    cu.cuEventSynchronize = must_sym(lib, "cuEventSynchronize");
    cu.cuEventDestroy = must_sym(lib, "cuEventDestroy_v2");
    cu.cuLaunchKernel = must_sym(lib, "cuLaunchKernel");

    CUresult rc_init = cu.cuInit(0);
    int dev_count = 0;
    CUresult rc_count = (rc_init == 0) ? cu.cuDeviceGetCount(&dev_count) : rc_init;
    CUdevice dev = 0;
    CUresult rc_dev = (rc_count == 0 && dev_count > 0) ? cu.cuDeviceGet(&dev, 0) : -1;

    int mt_ok = 0;
    MtWorkerArg mt_args[MT_THREADS];
    memset(mt_args, 0, sizeof(mt_args));

    int prod_cons_ok = 0;
    uint64_t prod_cons_digest = 0;
    char prod_cons_err[256] = "";

    int ctx_cycle_ok = 0;
    int ctx_cycle_count = 0;
    uint64_t ctx_cycle_digest = 0;
    char ctx_cycle_err[128] = "";

    if (rc_init == 0 && rc_count == 0 && rc_dev == 0) {
        ptx_retarget_for_device(PTX_MODULE, dev);
        /* Retain primary context for Tests 1 & 2 */
        CUcontext pctx = NULL;
        CUmodule pmod = NULL;
        CUfunction fn_xform = NULL, fn_prod = NULL, fn_cons = NULL;
        CUresult rc = cu.cuDevicePrimaryCtxRetain(&pctx, dev);
        if (rc == 0) rc = cu.cuCtxSetCurrent(pctx);
        if (rc == 0) rc = cu.cuModuleLoadData(&pmod, PTX_MODULE);
        if (rc == 0) rc = cu.cuModuleGetFunction(&fn_xform, pmod, "vec_xform_inplace");
        if (rc == 0) rc = cu.cuModuleGetFunction(&fn_prod, pmod, "vec_prod_mix");
        if (rc == 0) rc = cu.cuModuleGetFunction(&fn_cons, pmod, "vec_cons_mix");

        if (rc == 0) {
            /* --- Test 1: 4-Thread Concurrent Primary Context Stress --- */
            pthread_t tids[MT_THREADS];
            MtStartGate gate;
            memset(&gate, 0, sizeof(gate));
            pthread_mutex_init(&gate.mu, NULL);
            pthread_cond_init(&gate.cv, NULL);
            gate.target = MT_THREADS;
            int spawned = 0;
            int spawn_failed = 0;
            for (int t = 0; t < MT_THREADS; t++) {
                mt_args[t].api = &cu;
                mt_args[t].ctx = pctx;
                mt_args[t].fn_xform = fn_xform;
                mt_args[t].gate = &gate;
                mt_args[t].tid = t;
                int perr = pthread_create(&tids[t], NULL, mt_worker, &mt_args[t]);
                if (perr != 0) {
                    mt_args[t].failed_rc = perr;
                    snprintf(mt_args[t].fail_step, sizeof(mt_args[t].fail_step), "pthread_create");
                    spawn_failed = 1;
                    break;
                }
                spawned++;
            }
            if (spawn_failed) {
                pthread_mutex_lock(&gate.mu);
                gate.aborted = 1;
                pthread_cond_broadcast(&gate.cv);
                pthread_mutex_unlock(&gate.mu);
            }
            mt_ok = !spawn_failed;
            for (int t = 0; t < spawned; t++) {
                pthread_join(tids[t], NULL);
                if (!mt_args[t].ok) mt_ok = 0;
            }
            pthread_cond_destroy(&gate.cv);
            pthread_mutex_destroy(&gate.mu);

            /* --- Test 2: Cross-Thread Producer/Consumer cuStreamWaitEvent --- */
            ProdConsShared pc;
            memset(&pc, 0, sizeof(pc));
            pc.api = &cu;
            pc.ctx = pctx;
            pc.fn_prod = fn_prod;
            pc.fn_cons = fn_cons;
            pthread_mutex_init(&pc.mu, NULL);
            pthread_cond_init(&pc.cv, NULL);

            CUresult prc = cu.cuStreamCreate(&pc.stream_a, 0);
            if (prc == 0) prc = cu.cuStreamCreate(&pc.stream_b, 0);
            if (prc == 0) prc = cu.cuEventCreate(&pc.ev_prod, 0);
            if (prc == 0) prc = cu.cuMemAlloc(&pc.d_in, PC_BYTES);
            if (prc == 0) prc = cu.cuMemAlloc(&pc.d_mid, PC_BYTES);
            if (prc == 0) prc = cu.cuMemAlloc(&pc.d_out, PC_BYTES);
            if (prc == 0) prc = cu.cuMemAllocHost((void **)&pc.h_in, PC_BYTES);
            if (prc == 0) prc = cu.cuMemAllocHost((void **)&pc.h_out, PC_BYTES);

            if (prc == 0) {
                pthread_t ta, tb;
                int err_b = pthread_create(&tb, NULL, consumer_thread, &pc);
                if (err_b != 0) {
                    snprintf(prod_cons_err, sizeof(prod_cons_err),
                             "pthread_create_consumer=%d", err_b);
                } else {
                    int err_a = pthread_create(&ta, NULL, producer_thread, &pc);
                    if (err_a != 0) {
                        pthread_mutex_lock(&pc.mu);
                        pc.prod_failed = 1;
                        pthread_cond_signal(&pc.cv);
                        pthread_mutex_unlock(&pc.mu);
                        pthread_join(tb, NULL);
                        snprintf(prod_cons_err, sizeof(prod_cons_err),
                                 "pthread_create_producer=%d", err_a);
                    } else {
                        pthread_join(ta, NULL);
                        pthread_join(tb, NULL);
                        cu.cuStreamSynchronize(pc.stream_a);
                        if (pc.prod_ok && pc.cons_ok) {
                            prod_cons_ok = 1;
                            prod_cons_digest = pc.digest;
                        } else {
                            snprintf(prod_cons_err, sizeof(prod_cons_err),
                                     "prod_ok=%d(%s:%d) cons_ok=%d(%s:%d)",
                                     pc.prod_ok, pc.prod_step, pc.prod_rc,
                                     pc.cons_ok, pc.cons_step, pc.cons_rc);
                        }
                    }
                }
            } else {
                snprintf(prod_cons_err, sizeof(prod_cons_err), "setup_rc=%d", prc);
            }

            if (pc.h_out) cu.cuMemFreeHost(pc.h_out);
            if (pc.h_in) cu.cuMemFreeHost(pc.h_in);
            if (pc.d_out) cu.cuMemFree(pc.d_out);
            if (pc.d_mid) cu.cuMemFree(pc.d_mid);
            if (pc.d_in) cu.cuMemFree(pc.d_in);
            if (pc.ev_prod) cu.cuEventDestroy(pc.ev_prod);
            if (pc.stream_b) cu.cuStreamDestroy(pc.stream_b);
            if (pc.stream_a) cu.cuStreamDestroy(pc.stream_a);
            pthread_cond_destroy(&pc.cv);
            pthread_mutex_destroy(&pc.mu);
        } else {
            snprintf(prod_cons_err, sizeof(prod_cons_err), "primary_ctx_setup_rc=%d", rc);
        }

        if (pmod) cu.cuModuleUnload(pmod);
        if (pctx) cu.cuDevicePrimaryCtxRelease(dev);

        /* --- Test 3: Repeated Context Create/Destroy Leak Check --- */
        uint32_t *h_check = (uint32_t *)malloc(CTX_ALLOC_BYTES);
        if (!h_check) {
            snprintf(ctx_cycle_err, sizeof(ctx_cycle_err), "host_malloc_failed");
        } else {
            uint32_t expected_val = (CTX_INIT_VAL ^ CTX_XOR_MASK) + CTX_ADD_VAL;
            int all_ok = 1;
            uint64_t first_digest = 0;

            for (int c = 0; c < CTX_CYCLES; c++) {
                CUcontext ctx = NULL;
                CUmodule mod = NULL;
                CUfunction fn = NULL;
                CUdeviceptr d_buf = 0;

                CUresult crc = cu.cuCtxCreate(&ctx, 0, dev);
                if (crc != 0) {
                    snprintf(ctx_cycle_err, sizeof(ctx_cycle_err), "cycle_%d_cuCtxCreate_rc=%d", c, crc);
                    all_ok = 0;
                    break;
                }
                crc = cu.cuModuleLoadData(&mod, PTX_MODULE);
                if (crc != 0) {
                    snprintf(ctx_cycle_err, sizeof(ctx_cycle_err), "cycle_%d_cuModuleLoadData_rc=%d", c, crc);
                    cu.cuCtxDestroy(ctx);
                    all_ok = 0;
                    break;
                }
                crc = cu.cuModuleGetFunction(&fn, mod, "vec_xform_inplace");
                if (crc != 0) {
                    snprintf(ctx_cycle_err, sizeof(ctx_cycle_err), "cycle_%d_cuModuleGetFunction_rc=%d", c, crc);
                    cu.cuModuleUnload(mod);
                    cu.cuCtxDestroy(ctx);
                    all_ok = 0;
                    break;
                }
                crc = cu.cuMemAlloc(&d_buf, CTX_ALLOC_BYTES);
                if (crc != 0) {
                    snprintf(ctx_cycle_err, sizeof(ctx_cycle_err), "cycle_%d_cuMemAlloc_rc=%d", c, crc);
                    cu.cuModuleUnload(mod);
                    cu.cuCtxDestroy(ctx);
                    all_ok = 0;
                    break;
                }
                crc = cu.cuMemsetD32(d_buf, CTX_INIT_VAL, CTX_ALLOC_WORDS);
                if (crc != 0) {
                    snprintf(ctx_cycle_err, sizeof(ctx_cycle_err), "cycle_%d_cuMemsetD32_rc=%d", c, crc);
                    cu.cuMemFree(d_buf);
                    cu.cuModuleUnload(mod);
                    cu.cuCtxDestroy(ctx);
                    all_ok = 0;
                    break;
                }

                uint32_t xor_mask = CTX_XOR_MASK;
                uint32_t add_val = CTX_ADD_VAL;
                uint32_t count = CTX_ALLOC_WORDS;
                void *params[] = { &d_buf, &xor_mask, &add_val, &count };
                unsigned int block = 256;
                unsigned int grid = (CTX_ALLOC_WORDS + block - 1u) / block;

                crc = cu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, NULL, params, NULL);
                if (crc != 0) {
                    snprintf(ctx_cycle_err, sizeof(ctx_cycle_err), "cycle_%d_cuLaunchKernel_rc=%d", c, crc);
                    cu.cuMemFree(d_buf);
                    cu.cuModuleUnload(mod);
                    cu.cuCtxDestroy(ctx);
                    all_ok = 0;
                    break;
                }

                memset(h_check, 0, CTX_ALLOC_BYTES);
                crc = cu.cuMemcpyDtoH(h_check, d_buf, CTX_ALLOC_BYTES);
                if (crc != 0) {
                    snprintf(ctx_cycle_err, sizeof(ctx_cycle_err), "cycle_%d_cuMemcpyDtoH_rc=%d", c, crc);
                    cu.cuMemFree(d_buf);
                    cu.cuModuleUnload(mod);
                    cu.cuCtxDestroy(ctx);
                    all_ok = 0;
                    break;
                }

                for (uint32_t i = 0; i < CTX_ALLOC_WORDS; i++) {
                    if (h_check[i] != expected_val) {
                        snprintf(ctx_cycle_err, sizeof(ctx_cycle_err),
                                 "cycle_%d_mismatch_idx_%u_got_0x%08x_exp_0x%08x",
                                 c, i, h_check[i], expected_val);
                        all_ok = 0;
                        break;
                    }
                }
                if (!all_ok) {
                    cu.cuMemFree(d_buf);
                    cu.cuModuleUnload(mod);
                    cu.cuCtxDestroy(ctx);
                    break;
                }

                uint64_t dig = fnv1a_update(fnv1a_init(), h_check, CTX_ALLOC_BYTES);
                if (c == 0) {
                    first_digest = dig;
                } else if (dig != first_digest) {
                    snprintf(ctx_cycle_err, sizeof(ctx_cycle_err),
                             "cycle_%d_digest_mismatch_0x%016llx_vs_0x%016llx",
                             c, (unsigned long long)dig, (unsigned long long)first_digest);
                    cu.cuMemFree(d_buf);
                    cu.cuModuleUnload(mod);
                    cu.cuCtxDestroy(ctx);
                    all_ok = 0;
                    break;
                }

                crc = cu.cuMemFree(d_buf);
                if (crc != 0) {
                    snprintf(ctx_cycle_err, sizeof(ctx_cycle_err), "cycle_%d_cuMemFree_rc=%d", c, crc);
                    cu.cuModuleUnload(mod);
                    cu.cuCtxDestroy(ctx);
                    all_ok = 0;
                    break;
                }

                crc = cu.cuModuleUnload(mod);
                if (crc != 0) {
                    snprintf(ctx_cycle_err, sizeof(ctx_cycle_err), "cycle_%d_cuModuleUnload_rc=%d", c, crc);
                    cu.cuCtxDestroy(ctx);
                    all_ok = 0;
                    break;
                }

                crc = cu.cuCtxDestroy(ctx);
                if (crc != 0) {
                    snprintf(ctx_cycle_err, sizeof(ctx_cycle_err), "cycle_%d_cuCtxDestroy_rc=%d", c, crc);
                    all_ok = 0;
                    break;
                }

                ctx_cycle_count++;
            }

            if (all_ok && ctx_cycle_count == CTX_CYCLES) {
                ctx_cycle_ok = 1;
                ctx_cycle_digest = first_digest;
            }
            free(h_check);
        }
    }

    int passed = (rc_init == 0 && rc_count == 0 && rc_dev == 0 &&
                  mt_ok && prod_cons_ok && ctx_cycle_ok);

    printf("{");
    printf("\"passed\":%s,", passed ? "true" : "false");
    printf("\"rc_init\":%d,", rc_init);
    printf("\"rc_count\":%d,", rc_count);
    printf("\"dev_count\":%d,", dev_count);
    printf("\"mt_stress_ok\":%s,", mt_ok ? "true" : "false");
    printf("\"mt_threads\":%d,", MT_THREADS);
    printf("\"mt_iters_per_thread\":%d,", MT_ITERS);
    printf("\"thread_digests\":[");
    for (int t = 0; t < MT_THREADS; t++) {
        printf("\"0x%016llx\"%s",
               (unsigned long long)mt_args[t].digest,
               (t + 1 < MT_THREADS) ? "," : "");
    }
    printf("],");
    if (!mt_ok) {
        printf("\"mt_errors\":[");
        for (int t = 0; t < MT_THREADS; t++) {
            printf("{\"tid\":%d,\"ok\":%s,\"iter\":%d,\"rc\":%d,\"step\":\"%s\"}%s",
                   t, mt_args[t].ok ? "true" : "false",
                   mt_args[t].failed_iter, mt_args[t].failed_rc, mt_args[t].fail_step,
                   (t + 1 < MT_THREADS) ? "," : "");
        }
        printf("],");
    }
    printf("\"prod_cons_ok\":%s,", prod_cons_ok ? "true" : "false");
    printf("\"prod_cons_digest\":\"0x%016llx\",", (unsigned long long)prod_cons_digest);
    if (!prod_cons_ok) {
        printf("\"prod_cons_error\":\"%s\",", prod_cons_err);
    }
    printf("\"ctx_cycle_ok\":%s,", ctx_cycle_ok ? "true" : "false");
    printf("\"ctx_cycle_count\":%d,", ctx_cycle_count);
    printf("\"ctx_cycle_digest\":\"0x%016llx\"", (unsigned long long)ctx_cycle_digest);
    if (!ctx_cycle_ok) {
        printf(",\"ctx_cycle_error\":\"%s\"", ctx_cycle_err);
    }
    printf("}\n");

    dlclose(lib);
    return passed ? 0 : 1;
}
