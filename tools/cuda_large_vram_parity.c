/* Large-VRAM (>4 GiB) + Heavy Compute CUDA Parity Test.
 *
 * Tests:
 *   1. 4.5 GiB Multi-Buffer VRAM Allocation (3 x 1.5 GiB) + SM70 full-range
 *      pattern fill + 512 MiB cuMemcpyDtoD_v2 + sampled 64 KiB window digest
 *      at logical offsets 0, 512 MiB, 1.5 GiB, 3.0 GiB, 4.4 GiB.
 *   2. 2048x2048x2048 FP16->FP32 Tensor Core cublasGemmEx via cuBLAS.
 *   3. 64x64x64 3D C2C cufftPlan3d forward + inverse round-trip via cuFFT.
 *   4. 512-Node chained kernel + D2D memcpy CUDA Graph.
 *
 * Build:
 *   cc -O2 -Wall -Wextra tools/cuda_large_vram_parity.c -ldl -lm -o target/hardware-hello/cuda-large-vram-parity
 */
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cuda_ptx_target.h"
#include "cuda_parity_math_libs.h"

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef void *CUgraph;
typedef void *CUgraphNode;
typedef void *CUgraphExec;
typedef uint64_t CUdeviceptr;

#define CU_MEMORYTYPE_DEVICE 2
#define CUDA_R_32F 0
#define CUDA_R_16F 2
#define CUBLAS_OP_N 0
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP 99
#define CUFFT_C2C 0x29
#define CUFFT_FORWARD -1
#define CUFFT_INVERSE 1

typedef struct {
    CUfunction func;
    unsigned int gridDimX, gridDimY, gridDimZ;
    unsigned int blockDimX, blockDimY, blockDimZ;
    unsigned int sharedMemBytes;
    void **kernelParams;
    void **extra;
} CUDA_KERNEL_NODE_PARAMS_LOCAL;

typedef struct {
    size_t srcXInBytes, srcY, srcZ, srcLOD;
    int srcMemoryType;
    const void *srcHost;
    CUdeviceptr srcDevice;
    void *srcArray;
    void *reserved0;
    size_t srcPitch, srcHeight;
    size_t dstXInBytes, dstY, dstZ, dstLOD;
    int dstMemoryType;
    void *dstHost;
    CUdeviceptr dstDevice;
    void *dstArray;
    void *reserved1;
    size_t dstPitch, dstHeight;
    size_t WidthInBytes, Height, Depth;
} CUDA_MEMCPY3D_LOCAL;

static void *must_sym(void *lib, const char *name) {
    void *sym = dlsym(lib, name);
    if (!sym) {
        fprintf(stderr, "dlsym(%s) failed: %s\n", name, dlerror());
        exit(2);
    }
    return sym;
}

#define CHECK_CU(expr)                                                     \
    do {                                                                   \
        CUresult _r = (expr);                                              \
        if (_r != 0) {                                                     \
            fprintf(stderr, "CUDA error %d at %s:%d: %s\n",                \
                    _r, __FILE__, __LINE__, #expr);                        \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

#define CHECK_LIB(expr)                                                    \
    do {                                                                   \
        int _r = (expr);                                                   \
        if (_r != 0) {                                                     \
            fprintf(stderr, "Library error %d at %s:%d: %s\n",             \
                    _r, __FILE__, __LINE__, #expr);                        \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

static uint32_t fnv1a_update_u32(uint32_t h, uint32_t v) {
    h ^= v;
    h *= 16777619u;
    return h;
}

static uint32_t expected_vram_word(uint32_t buf_id, uint32_t idx) {
    return (buf_id << 28) ^ (idx * 2654435761u) ^ 0xA5A55A5Au;
}

/* SM70 PTX kernels:
 * 1) fill_vram_u32(uint32_t *dst, uint64_t count, uint32_t buf_id):
 *    grid-stride loop writing expected_vram_word(buf_id, (uint32_t)idx)
 * 2) graph_lcg_step(const uint32_t *src, uint32_t *dst, uint32_t count, uint32_t step):
 *    dst[i] = (src[i] * 1664525u + 1013904223u) ^ step
 */
static char PTX_KERNELS[] =
    ".version 6.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    "\n"
    ".visible .entry fill_vram_u32(\n"
    "    .param .u64 dst_ptr,\n"
    "    .param .u64 count,\n"
    "    .param .u32 buf_id\n"
    ") {\n"
    "    .reg .u32 %r<10>;\n"
    "    .reg .u64 %rd<10>;\n"
    "    .reg .pred %p<2>;\n"
    "    ld.param.u64 %rd1, [dst_ptr];\n"
    "    ld.param.u64 %rd2, [count];\n"
    "    ld.param.u32 %r1, [buf_id];\n"
    "    shl.b32 %r2, %r1, 28;\n"
    "    mov.u32 %r3, %ctaid.x;\n"
    "    mov.u32 %r4, %ntid.x;\n"
    "    mov.u32 %r5, %tid.x;\n"
    "    mad.lo.u32 %r6, %r3, %r4, %r5;\n"
    "    cvt.u64.u32 %rd3, %r6;\n"
    "    mov.u32 %r7, %nctaid.x;\n"
    "    mul.wide.u32 %rd4, %r7, %r4;\n"
    "LOOP:\n"
    "    setp.ge.u64 %p1, %rd3, %rd2;\n"
    "    @%p1 bra DONE;\n"
    "    cvt.u32.u64 %r8, %rd3;\n"
    "    mul.lo.u32 %r9, %r8, 2654435761;\n"
    "    xor.b32 %r9, %r9, %r2;\n"
    "    xor.b32 %r9, %r9, 0xA5A55A5A;\n"
    "    shl.b64 %rd5, %rd3, 2;\n"
    "    add.u64 %rd6, %rd1, %rd5;\n"
    "    st.global.u32 [%rd6], %r9;\n"
    "    add.u64 %rd3, %rd3, %rd4;\n"
    "    bra LOOP;\n"
    "DONE:\n"
    "    ret;\n"
    "}\n"
    "\n"
    ".visible .entry graph_lcg_step(\n"
    "    .param .u64 src_ptr,\n"
    "    .param .u64 dst_ptr,\n"
    "    .param .u32 count,\n"
    "    .param .u32 step\n"
    ") {\n"
    "    .reg .u32 %r<10>;\n"
    "    .reg .u64 %rd<6>;\n"
    "    .reg .pred %p<2>;\n"
    "    ld.param.u64 %rd1, [src_ptr];\n"
    "    ld.param.u64 %rd2, [dst_ptr];\n"
    "    ld.param.u32 %r1, [count];\n"
    "    ld.param.u32 %r2, [step];\n"
    "    mov.u32 %r3, %ctaid.x;\n"
    "    mov.u32 %r4, %ntid.x;\n"
    "    mov.u32 %r5, %tid.x;\n"
    "    mad.lo.u32 %r6, %r3, %r4, %r5;\n"
    "    setp.ge.u32 %p1, %r6, %r1;\n"
    "    @%p1 bra DONE2;\n"
    "    mul.wide.u32 %rd3, %r6, 4;\n"
    "    add.u64 %rd4, %rd1, %rd3;\n"
    "    add.u64 %rd5, %rd2, %rd3;\n"
    "    ld.global.u32 %r7, [%rd4];\n"
    "    mad.lo.u32 %r8, %r7, 1664525, 1013904223;\n"
    "    xor.b32 %r8, %r8, %r2;\n"
    "    st.global.u32 [%rd5], %r8;\n"
    "DONE2:\n"
    "    ret;\n"
    "}\n";

int main(int argc, char **argv) {
    if (argc != 1) {
        fprintf(stderr, "usage: %s\n", argv[0]);
        return 2;
    }
    void *libcuda = dlopen("libcuda.so.1", RTLD_NOW);
    if (!libcuda) {
        fprintf(stderr, "dlopen(libcuda.so.1) failed: %s\n", dlerror());
        return 2;
    }

    void *cublas = open_parity_cublas();
    if (!cublas) {
        fprintf(stderr, "dlopen cuBLAS failed: %s\n", dlerror());
        return 2;
    }
    void *cufft = open_toolkit_library("libcufft.so.10", "libcufft.so.11", "libcufft.so.12", NULL);
    if (!cufft) {
        fprintf(stderr, "dlopen cuFFT failed: %s\n", dlerror());
        return 2;
    }

    CUresult (*cuInit)(unsigned int) = must_sym(libcuda, "cuInit");
    CUresult (*cuDeviceGet)(CUdevice *, int) = must_sym(libcuda, "cuDeviceGet");
    CUresult (*cuCtxCreate)(CUcontext *, unsigned int, CUdevice) = must_sym(libcuda, "cuCtxCreate_v2");
    CUresult (*cuCtxDestroy)(CUcontext) = must_sym(libcuda, "cuCtxDestroy_v2");
    CUresult (*cuCtxSetCurrent)(CUcontext) = must_sym(libcuda, "cuCtxSetCurrent");
    CUresult (*cuCtxSynchronize)(void) = must_sym(libcuda, "cuCtxSynchronize");
    CUresult (*cuMemGetInfo)(size_t *, size_t *) = must_sym(libcuda, "cuMemGetInfo_v2");
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t) = must_sym(libcuda, "cuMemAlloc_v2");
    CUresult (*cuMemFree)(CUdeviceptr) = must_sym(libcuda, "cuMemFree_v2");
    CUresult (*cuMemsetD32)(CUdeviceptr, unsigned int, size_t) = must_sym(libcuda, "cuMemsetD32_v2");
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t) = must_sym(libcuda, "cuMemcpyHtoD_v2");
    CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t) = must_sym(libcuda, "cuMemcpyDtoH_v2");
    CUresult (*cuMemcpyDtoD)(CUdeviceptr, CUdeviceptr, size_t) = must_sym(libcuda, "cuMemcpyDtoD_v2");
    CUresult (*cuModuleLoadData)(CUmodule *, const void *) = must_sym(libcuda, "cuModuleLoadData");
    CUresult (*cuModuleUnload)(CUmodule) = must_sym(libcuda, "cuModuleUnload");
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *) = must_sym(libcuda, "cuModuleGetFunction");
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void **, void **) = must_sym(libcuda, "cuLaunchKernel");
    CUresult (*cuStreamCreate)(CUstream *, unsigned int) = must_sym(libcuda, "cuStreamCreate");
    CUresult (*cuStreamSynchronize)(CUstream) = must_sym(libcuda, "cuStreamSynchronize");
    CUresult (*cuStreamDestroy)(CUstream) = must_sym(libcuda, "cuStreamDestroy_v2");
    CUresult (*cuGraphCreate)(CUgraph *, unsigned int) = must_sym(libcuda, "cuGraphCreate");
    CUresult (*cuGraphAddKernelNode)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t,
                                     const CUDA_KERNEL_NODE_PARAMS_LOCAL *) = must_sym(libcuda, "cuGraphAddKernelNode");
    CUresult (*cuGraphAddMemcpyNode)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t,
                                     const CUDA_MEMCPY3D_LOCAL *, CUcontext) = must_sym(libcuda, "cuGraphAddMemcpyNode");
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec *, CUgraph, unsigned long long) =
        must_sym(libcuda, "cuGraphInstantiateWithFlags");
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream) = must_sym(libcuda, "cuGraphLaunch");
    CUresult (*cuGraphExecDestroy)(CUgraphExec) = must_sym(libcuda, "cuGraphExecDestroy");
    CUresult (*cuGraphDestroy)(CUgraph) = must_sym(libcuda, "cuGraphDestroy");

    CHECK_CU(cuInit(0));
    CUdevice dev = 0;
    CHECK_CU(cuDeviceGet(&dev, 0));
    ptx_retarget_for_device(PTX_KERNELS, dev);
    CUcontext ctx = NULL;
    CHECK_CU(cuCtxCreate(&ctx, 0, dev));

    CUmodule mod = NULL;
    CHECK_CU(cuModuleLoadData(&mod, PTX_KERNELS));
    CUfunction fn_fill = NULL, fn_graph = NULL;
    CHECK_CU(cuModuleGetFunction(&fn_fill, mod, "fill_vram_u32"));
    CHECK_CU(cuModuleGetFunction(&fn_graph, mod, "graph_lcg_step"));

    /* =========================================================================
     * Test 1: 4.5 GiB Multi-Buffer VRAM Allocation & Strided Kernel Verification
     * ========================================================================= */
    const uint64_t BUF_BYTES = 1536ULL * 1024ULL * 1024ULL; /* 1.5 GiB */
    const uint64_t BUF_WORDS = BUF_BYTES / sizeof(uint32_t);
    const uint64_t D2D_BYTES = 512ULL * 1024ULL * 1024ULL;  /* 512 MiB */
    const uint64_t D2D_OFF   = 512ULL * 1024ULL * 1024ULL;  /* 512 MiB */
    const size_t WIN_BYTES   = 64ULL * 1024ULL;             /* 64 KiB */
    const size_t WIN_WORDS   = WIN_BYTES / sizeof(uint32_t);

    size_t free_before = 0, total_vram = 0;
    CHECK_CU(cuMemGetInfo(&free_before, &total_vram));

    /* Cards that cannot hold the 4.5 GiB skip Test 1 and still run Tests 2..4. */
    const int vram_4g_skipped = free_before < 3ULL * BUF_BYTES + 64ULL * 1024ULL * 1024ULL;
    size_t free_after = free_before;
    uint32_t vram_4g_digest = 2166136261u;
    int vram_4g_ok = 0;
    if (!vram_4g_skipped) {
        CUdeviceptr bufs[3] = {0, 0, 0};
        for (int i = 0; i < 3; i++) {
            CHECK_CU(cuMemAlloc(&bufs[i], BUF_BYTES));
        }

        size_t total_vram2 = 0;
        CHECK_CU(cuMemGetInfo(&free_after, &total_vram2));
        int vram_drop_ok = (free_before >= free_after) && ((free_before - free_after) >= 3ULL * BUF_BYTES);

        for (uint32_t i = 0; i < 3; i++) {
            CUdeviceptr dst = bufs[i];
            uint64_t cnt = BUF_WORDS;
            uint32_t bid = i;
            void *params[] = { &dst, &cnt, &bid };
            CHECK_CU(cuLaunchKernel(fn_fill, 4096, 1, 1, 256, 1, 1, 0, NULL, params, NULL));
        }
        CHECK_CU(cuCtxSynchronize());

        /* 512 MiB D2D copy from buf[2] + 512 MiB (logical 3.5 GiB) -> buf[0] + 512 MiB */
        CHECK_CU(cuMemcpyDtoD(bufs[0] + D2D_OFF, bufs[2] + D2D_OFF, D2D_BYTES));
        CHECK_CU(cuCtxSynchronize());

        /* Sample 64 KiB windows at logical offsets: 0, 512 MiB, 1.5 GiB, 3.0 GiB, 4.4 GiB */
        struct {
            int buf_idx;
            uint64_t byte_off;
            uint32_t expected_buf_id;
        } windows[5] = {
            { 0, 0ULL,                               0u }, /* 0 */
            { 0, 512ULL * 1024ULL * 1024ULL,         2u }, /* 512 MiB (copied from buf 2 + 512 MiB) */
            { 1, 0ULL,                               1u }, /* 1.5 GiB */
            { 2, 0ULL,                               2u }, /* 3.0 GiB */
            { 2, 1434ULL * 1024ULL * 1024ULL,        2u }, /* 4.4 GiB (3.0 GiB + 1434 MiB) */
        };

        uint32_t *h_win = malloc(WIN_BYTES);
        if (!h_win) {
            fprintf(stderr, "malloc(WIN_BYTES) failed\n");
            return 2;
        }

        int vram_pattern_ok = 1;
        for (int w = 0; w < 5; w++) {
            memset(h_win, 0, WIN_BYTES);
            CHECK_CU(cuMemcpyDtoH(h_win, bufs[windows[w].buf_idx] + windows[w].byte_off, WIN_BYTES));
            uint32_t base_word_idx = (uint32_t)(windows[w].byte_off / sizeof(uint32_t));
            for (size_t j = 0; j < WIN_WORDS; j++) {
                uint32_t got = h_win[j];
                uint32_t exp = expected_vram_word(windows[w].expected_buf_id, base_word_idx + (uint32_t)j);
                if (got != exp) {
                    if (vram_pattern_ok) {
                        fprintf(stderr, "VRAM mismatch win=%d j=%zu got=0x%08x exp=0x%08x\n",
                                w, j, got, exp);
                    }
                    vram_pattern_ok = 0;
                }
                vram_4g_digest = fnv1a_update_u32(vram_4g_digest, got);
            }
        }
        free(h_win);

        for (int i = 0; i < 3; i++) {
            CHECK_CU(cuMemFree(bufs[i]));
        }
        vram_4g_ok = vram_drop_ok && vram_pattern_ok;
    }

    /* =========================================================================
     * Test 2: 2048x2048x2048 FP16->FP32 Tensor Core cublasGemmEx
     * ========================================================================= */
    typedef void *cublasHandle_t;
    int (*cublasCreate)(cublasHandle_t *) = must_sym(cublas, "cublasCreate_v2");
    int (*cublasDestroy)(cublasHandle_t) = must_sym(cublas, "cublasDestroy_v2");
    int (*cublasGemmEx)(cublasHandle_t, int, int, int, int, int,
                        const void *, const void *, int, int,
                        const void *, int, int, const void *,
                        void *, int, int, int, int) = must_sym(cublas, "cublasGemmEx");

    cublasHandle_t bh = NULL;
    CHECK_LIB(cublasCreate(&bh));

    const int GM = 2048;
    const size_t G_ELEMS = (size_t)GM * (size_t)GM;
    const size_t G_F16_BYTES = G_ELEMS * sizeof(uint16_t);
    const size_t G_F32_BYTES = G_ELEMS * sizeof(float);

    /* Exact IEEE 754 binary16 values (all exact multiples of 0.25 so FP32 sum of 2048 products is bit-exact) */
    static const uint16_t f16_lut[8] = {
        0x3400u, /*  0.25 */
        0x3800u, /*  0.50 */
        0x3A00u, /*  0.75 */
        0x3C00u, /*  1.00 */
        0xB400u, /* -0.25 */
        0xB800u, /* -0.50 */
        0xBA00u, /* -0.75 */
        0x0000u  /*  0.00 */
    };
    static const float f32_lut[8] = {
        0.25f, 0.50f, 0.75f, 1.00f, -0.25f, -0.50f, -0.75f, 0.00f
    };

    uint16_t *hGA = malloc(G_F16_BYTES);
    uint16_t *hGB = malloc(G_F16_BYTES);
    float *hGC = calloc(G_ELEMS, sizeof(float));
    if (!hGA || !hGB || !hGC) {
        fprintf(stderr, "malloc for GEMM failed\n");
        free(hGA);
        free(hGB);
        free(hGC);
        return 2;
    }
    for (size_t i = 0; i < G_ELEMS; i++) {
        hGA[i] = f16_lut[(i * 7 + (i >> 11)) & 7];
        hGB[i] = f16_lut[(i * 5 + (i >> 9) + 3) & 7];
    }

    CUdeviceptr dGA = 0, dGB = 0, dGC = 0;
    CHECK_CU(cuMemAlloc(&dGA, G_F16_BYTES));
    CHECK_CU(cuMemAlloc(&dGB, G_F16_BYTES));
    CHECK_CU(cuMemAlloc(&dGC, G_F32_BYTES));
    CHECK_CU(cuMemcpyHtoD(dGA, hGA, G_F16_BYTES));
    CHECK_CU(cuMemcpyHtoD(dGB, hGB, G_F16_BYTES));
    CHECK_CU(cuMemsetD32(dGC, 0, G_ELEMS));

    float alpha = 1.0f, beta = 0.0f;
    CHECK_LIB(cublasGemmEx(bh, CUBLAS_OP_N, CUBLAS_OP_N, GM, GM, GM,
                           &alpha,
                           (const void *)(uintptr_t)dGA, CUDA_R_16F, GM,
                           (const void *)(uintptr_t)dGB, CUDA_R_16F, GM,
                           &beta,
                           (void *)(uintptr_t)dGC, CUDA_R_32F, GM,
                           CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK_CU(cuMemcpyDtoH(hGC, dGC, G_F32_BYTES));

    int gemm2048_ok = 1;
    /* Spot-check 8 elements (row, col) against exact CPU reference (column-major) */
    const int check_coords[8][2] = {
        {0, 0}, {0, 2047}, {2047, 0}, {2047, 2047},
        {513, 1029}, {1024, 512}, {1777, 333}, {999, 1999}
    };
    for (int c = 0; c < 8; c++) {
        int r = check_coords[c][0];
        int col = check_coords[c][1];
        double ref = 0.0;
        for (int k = 0; k < GM; k++) {
            size_t ia = (size_t)k * GM + (size_t)r;
            size_t ib = (size_t)col * GM + (size_t)k;
            float va = f32_lut[(ia * 7 + (ia >> 11)) & 7];
            float vb = f32_lut[(ib * 5 + (ib >> 9) + 3) & 7];
            ref += (double)va * (double)vb;
        }
        float got = hGC[(size_t)col * GM + (size_t)r];
        if (got != (float)ref) {
            fprintf(stderr, "GEMM mismatch at (%d,%d): got=%f ref=%f\n", r, col, got, (float)ref);
            gemm2048_ok = 0;
        }
    }

    uint32_t gemm2048_digest = 2166136261u;
    for (size_t i = 0; i < G_ELEMS; i++) {
        uint32_t bits = 0;
        memcpy(&bits, &hGC[i], 4);
        gemm2048_digest = fnv1a_update_u32(gemm2048_digest, bits);
    }

    CHECK_CU(cuMemFree(dGC));
    CHECK_CU(cuMemFree(dGB));
    CHECK_CU(cuMemFree(dGA));
    free(hGC);
    free(hGB);
    free(hGA);
    CHECK_LIB(cublasDestroy(bh));
    CHECK_CU(cuCtxSetCurrent(ctx));

    /* =========================================================================
     * Test 3: 64x64x64 3D C2C cufftPlan3d Forward + Inverse Round-Trip
     * ========================================================================= */
    typedef int cufftHandle;
    int (*cufftPlan3d)(cufftHandle *, int, int, int, int) = must_sym(cufft, "cufftPlan3d");
    int (*cufftExecC2C)(cufftHandle, void *, void *, int) = must_sym(cufft, "cufftExecC2C");
    int (*cufftDestroy)(cufftHandle) = must_sym(cufft, "cufftDestroy");

    const int NX = 64, NY = 64, NZ = 64;
    const size_t N3 = (size_t)NX * (size_t)NY * (size_t)NZ;
    const size_t F3_BYTES = N3 * 2 * sizeof(float);
    float *h3_in = malloc(F3_BYTES);
    float *h3_fwd = calloc(N3 * 2, sizeof(float));
    float *h3_inv = calloc(N3 * 2, sizeof(float));
    if (!h3_in || !h3_fwd || !h3_inv) {
        fprintf(stderr, "malloc for cuFFT 3D failed\n");
        free(h3_in);
        free(h3_fwd);
        free(h3_inv);
        return 2;
    }
    for (size_t i = 0; i < N3; i++) {
        h3_in[2 * i]     = (float)((int)(i % 13) - 6) * 0.25f;
        h3_in[2 * i + 1] = (float)((int)((i * 7) % 11) - 5) * 0.25f;
    }

    CUdeviceptr d_fft3 = 0;
    CHECK_CU(cuMemAlloc(&d_fft3, F3_BYTES));
    CHECK_CU(cuMemcpyHtoD(d_fft3, h3_in, F3_BYTES));

    cufftHandle plan3 = 0;
    CHECK_LIB(cufftPlan3d(&plan3, NX, NY, NZ, CUFFT_C2C));
    CHECK_LIB(cufftExecC2C(plan3, (void *)(uintptr_t)d_fft3, (void *)(uintptr_t)d_fft3, CUFFT_FORWARD));
    CHECK_CU(cuMemcpyDtoH(h3_fwd, d_fft3, F3_BYTES));

    uint32_t cufft3d_digest = 2166136261u;
    for (size_t i = 0; i < N3 * 2; i++) {
        uint32_t bits = 0;
        memcpy(&bits, &h3_fwd[i], 4);
        cufft3d_digest = fnv1a_update_u32(cufft3d_digest, bits);
    }

    CHECK_LIB(cufftExecC2C(plan3, (void *)(uintptr_t)d_fft3, (void *)(uintptr_t)d_fft3, CUFFT_INVERSE));
    CHECK_CU(cuMemcpyDtoH(h3_inv, d_fft3, F3_BYTES));

    int cufft3d_ok = 1;
    const float inv_scale = 1.0f / (float)N3;
    for (size_t i = 0; i < N3 * 2; i++) {
        float diff = fabsf(h3_inv[i] * inv_scale - h3_in[i]);
        if (!(diff < 1e-3f)) {
            if (cufft3d_ok) {
                fprintf(stderr, "cuFFT 3D round-trip mismatch at %zu: got=%f exp=%f diff=%f\n",
                        i, h3_inv[i] * inv_scale, h3_in[i], diff);
            }
            cufft3d_ok = 0;
        }
    }

    CHECK_LIB(cufftDestroy(plan3));
    CHECK_CU(cuCtxSetCurrent(ctx));
    CHECK_CU(cuMemFree(d_fft3));
    free(h3_inv);
    free(h3_fwd);
    free(h3_in);

    /* =========================================================================
     * Test 4: 512-Node Chained Kernel + D2D Memcpy CUDA Graph
     * ========================================================================= */
    const uint32_t G_WORDS = 16384u; /* 64 KiB */
    const size_t G_BYTES = (size_t)G_WORDS * sizeof(uint32_t);
    uint32_t *h_g0 = malloc(G_BYTES);
    uint32_t *h_g_out = calloc(G_WORDS, sizeof(uint32_t));
    if (!h_g0 || !h_g_out) {
        fprintf(stderr, "malloc for Graph512 failed\n");
        free(h_g0);
        free(h_g_out);
        return 2;
    }
    for (uint32_t i = 0; i < G_WORDS; i++) {
        h_g0[i] = (i * 2654435761u) ^ 0x13579BDFu;
    }

    CUdeviceptr d_g0 = 0, d_g1 = 0;
    CHECK_CU(cuMemAlloc(&d_g0, G_BYTES));
    CHECK_CU(cuMemAlloc(&d_g1, G_BYTES));
    CHECK_CU(cuMemcpyHtoD(d_g0, h_g0, G_BYTES));
    CHECK_CU(cuMemsetD32(d_g1, 0, G_WORDS));

    CUgraph graph = NULL;
    CHECK_CU(cuGraphCreate(&graph, 0));

    CUgraphNode prev = NULL;
    uint32_t steps[256];
    for (uint32_t k = 0; k < 256; k++) {
        steps[k] = k + 1u;
        uint32_t cnt = G_WORDS;
        void *kparams[] = { &d_g0, &d_g1, &cnt, &steps[k] };
        CUDA_KERNEL_NODE_PARAMS_LOCAL kn;
        memset(&kn, 0, sizeof(kn));
        kn.func = fn_graph;
        kn.gridDimX = G_WORDS / 256u;
        kn.gridDimY = 1;
        kn.gridDimZ = 1;
        kn.blockDimX = 256;
        kn.blockDimY = 1;
        kn.blockDimZ = 1;
        kn.sharedMemBytes = 0;
        kn.kernelParams = kparams;
        kn.extra = NULL;

        CUgraphNode knode = NULL;
        CHECK_CU(cuGraphAddKernelNode(&knode, graph, prev ? &prev : NULL, prev ? 1 : 0, &kn));

        CUDA_MEMCPY3D_LOCAL mc;
        memset(&mc, 0, sizeof(mc));
        mc.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        mc.srcDevice = d_g1;
        mc.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        mc.dstDevice = d_g0;
        mc.WidthInBytes = G_BYTES;
        mc.Height = 1;
        mc.Depth = 1;

        CUgraphNode mnode = NULL;
        CHECK_CU(cuGraphAddMemcpyNode(&mnode, graph, &knode, 1, &mc, ctx));
        prev = mnode;
    }

    CUgraphExec gexec = NULL;
    CHECK_CU(cuGraphInstantiateWithFlags(&gexec, graph, 0));
    CUstream stream = NULL;
    CHECK_CU(cuStreamCreate(&stream, 0));
    CHECK_CU(cuGraphLaunch(gexec, stream));
    CHECK_CU(cuStreamSynchronize(stream));
    CHECK_CU(cuMemcpyDtoH(h_g_out, d_g0, G_BYTES));

    int graph512_ok = 1;
    uint32_t graph512_digest = 2166136261u;
    for (uint32_t i = 0; i < G_WORDS; i++) {
        uint32_t v = h_g0[i];
        for (uint32_t k = 0; k < 256; k++) {
            v = (v * 1664525u + 1013904223u) ^ (k + 1u);
        }
        if (h_g_out[i] != v) {
            if (graph512_ok) {
                fprintf(stderr, "Graph512 mismatch at %u: got=0x%08x exp=0x%08x\n",
                        i, h_g_out[i], v);
            }
            graph512_ok = 0;
        }
        graph512_digest = fnv1a_update_u32(graph512_digest, h_g_out[i]);
    }

    CHECK_CU(cuStreamDestroy(stream));
    CHECK_CU(cuGraphExecDestroy(gexec));
    CHECK_CU(cuGraphDestroy(graph));
    CHECK_CU(cuMemFree(d_g1));
    CHECK_CU(cuMemFree(d_g0));
    free(h_g_out);
    free(h_g0);

    CHECK_CU(cuModuleUnload(mod));
    CHECK_CU(cuCtxDestroy(ctx));

    int passed = (vram_4g_skipped || vram_4g_ok) && gemm2048_ok && cufft3d_ok && graph512_ok;
    printf("{\"passed\":%s,"
           "%s\"vram_total_bytes\":%zu,\"vram_free_before\":%zu,\"vram_free_after\":%zu,"
           "\"vram_4g_ok\":%s,\"vram_4g_digest\":\"0x%08x\","
           "\"gemm2048_ok\":%s,\"gemm2048_digest\":\"0x%08x\","
           "\"cufft3d_ok\":%s,\"cufft3d_digest\":\"0x%08x\","
           "\"graph512_ok\":%s,\"graph512_digest\":\"0x%08x\"}\n",
           passed ? "true" : "false",
           vram_4g_skipped ? "\"vram_4g_skipped\":true," : "",
           total_vram, free_before, free_after,
           vram_4g_ok ? "true" : "false", vram_4g_digest,
           gemm2048_ok ? "true" : "false", gemm2048_digest,
           cufft3d_ok ? "true" : "false", cufft3d_digest,
           graph512_ok ? "true" : "false", graph512_digest);
    return passed ? 0 : 1;
}
