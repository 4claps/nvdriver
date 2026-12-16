/* Side-by-side CUDA Driver API parity suite for comparing stock nvidia (e.g. 0000:b2:00.0)
 * against nvidia_rs (0000:b3:00.0) using unmodified libcuda.so.1.
 *
 * Build: cc -O2 -Wall -Wextra tools/cuda_parity_suite.c -ldl -o target/hardware-hello/cuda-parity-suite
 * Run:   target/hardware-hello/cuda-parity-suite <cubin> <pci_bdf>
 */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include "cuda_ptx_target.h"

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef void *CUevent;
typedef uint64_t CUdeviceptr;

typedef struct {
    size_t srcXInBytes, srcY;
    int srcMemoryType;
    const void *srcHost;
    CUdeviceptr srcDevice;
    void *srcArray;
    size_t srcPitch;
    size_t dstXInBytes, dstY;
    int dstMemoryType;
    void *dstHost;
    CUdeviceptr dstDevice;
    void *dstArray;
    size_t dstPitch;
    size_t WidthInBytes;
    size_t Height;
} CUDA_MEMCPY2D_LOCAL;

/* Multi-block SM70 PTX kernel: 64 blocks x 256 threads = 16,384 threads.
 * Each block reduces tid into shared memory (bar.sync 0), then thread 0
 * atomically adds the block sum into out[0] and stores per-block sum at out[1 + ctaid]. */
static const char PTX_SHMEM_ATOMIC[] =
    ".version 6.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry shmem_atomic_sum(\n"
    "    .param .u64 out_ptr,\n"
    "    .param .u32 scale\n"
    ") {\n"
    "    .shared .align 4 .u32 sdata[256];\n"
    "    .reg .u32 %r<12>;\n"
    "    .reg .u64 %rd<6>;\n"
    "    .reg .pred %p<4>;\n"
    "    ld.param.u64 %rd1, [out_ptr];\n"
    "    ld.param.u32 %r1, [scale];\n"
    "    mov.u32 %r2, %tid.x;\n"
    "    mov.u32 %r3, %ctaid.x;\n"
    "    add.u32 %r4, %r2, %r3;\n"
    "    add.u32 %r4, %r4, %r1;\n"
    "    mul.wide.u32 %rd2, %r2, 4;\n"
    "    mov.u64 %rd3, sdata;\n"
    "    add.u64 %rd3, %rd3, %rd2;\n"
    "    st.shared.u32 [%rd3], %r4;\n"
    "    bar.sync 0;\n"
    "    setp.ne.u32 %p1, %r2, 0;\n"
    "    @%p1 bra DONE;\n"
    "    mov.u32 %r5, 0;\n"
    "    mov.u32 %r6, 0;\n"
    "LOOP:\n"
    "    mul.wide.u32 %rd4, %r6, 4;\n"
    "    mov.u64 %rd5, sdata;\n"
    "    add.u64 %rd5, %rd5, %rd4;\n"
    "    ld.shared.u32 %r7, [%rd5];\n"
    "    add.u32 %r5, %r5, %r7;\n"
    "    add.u32 %r6, %r6, 1;\n"
    "    setp.lt.u32 %p2, %r6, 256;\n"
    "    @%p2 bra LOOP;\n"
    "    atom.global.add.u32 %r8, [%rd1], %r5;\n"
    "    add.u32 %r9, %r3, 1;\n"
    "    mul.wide.u32 %rd4, %r9, 4;\n"
    "    add.u64 %rd4, %rd1, %rd4;\n"
    "    st.global.u32 [%rd4], %r5;\n"
    "DONE:\n"
    "    ret;\n"
    "}\n";

/* 3D grid/block + dynamic shared memory + FP64 (fma.rn.f64) SM70 PTX kernel */
static const char PTX_FP64_3D_DYNSHMEM[] =
    ".version 6.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".extern .shared .align 8 .b8 dyn_smem[];\n"
    ".visible .entry fp64_3d_dyn(\n"
    "    .param .u64 out_ptr\n"
    ") {\n"
    "    .reg .u32 %r<16>;\n"
    "    .reg .u64 %rd<8>;\n"
    "    .reg .f64 %fd<8>;\n"
    "    ld.param.u64 %rd1, [out_ptr];\n"
    "    mov.u32 %r1, %tid.x;\n"
    "    mov.u32 %r2, %tid.y;\n"
    "    mov.u32 %r3, %tid.z;\n"
    "    mov.u32 %r4, %ntid.x;\n"
    "    mov.u32 %r5, %ntid.y;\n"
    "    mad.lo.u32 %r6, %r3, %r5, %r2;\n"
    "    mad.lo.u32 %r6, %r6, %r4, %r1;\n"
    "    mov.u32 %r7, %ctaid.x;\n"
    "    mov.u32 %r8, %ctaid.y;\n"
    "    mov.u32 %r9, %ctaid.z;\n"
    "    mov.u32 %r10, %nctaid.x;\n"
    "    mov.u32 %r11, %nctaid.y;\n"
    "    mad.lo.u32 %r12, %r9, %r11, %r8;\n"
    "    mad.lo.u32 %r12, %r12, %r10, %r7;\n"
    "    mul.lo.u32 %r13, %r4, %r5;\n"
    "    mov.u32 %r14, %ntid.z;\n"
    "    mul.lo.u32 %r13, %r13, %r14;\n"
    "    mad.lo.u32 %r15, %r12, %r13, %r6;\n"
    "    cvt.rn.f64.u32 %fd1, %r15;\n"
    "    mov.f64 %fd2, 0d3ff6a09e667f3bcd;\n"
    "    mov.f64 %fd3, 0d3fe0000000000000;\n"
    "    fma.rn.f64 %fd4, %fd1, %fd2, %fd3;\n"
    "    mul.wide.u32 %rd2, %r6, 8;\n"
    "    mov.u64 %rd3, dyn_smem;\n"
    "    add.u64 %rd3, %rd3, %rd2;\n"
    "    st.shared.f64 [%rd3], %fd4;\n"
    "    bar.sync 0;\n"
    "    ld.shared.f64 %fd5, [%rd3];\n"
    "    mul.wide.u32 %rd4, %r15, 8;\n"
    "    add.u64 %rd5, %rd1, %rd4;\n"
    "    st.global.f64 [%rd5], %fd5;\n"
    "    ret;\n"
    "}\n";

/* Volta SM70 Tensor Core WMMA (16x16x16 FP16->FP32) + Warp Butterfly Shuffle (shfl.sync.bfly.b32) */
static const char PTX_WMMA_SHFL[] =
    ".version 6.3\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry wmma_shfl_test(\n"
    "    .param .u64 out_ptr,\n"
    "    .param .u64 shfl_ptr\n"
    ") {\n"
    "    .shared .align 16 .u16 smA[256];\n"
    "    .shared .align 16 .u16 smB[256];\n"
    "    .shared .align 16 .f32 smC[256];\n"
    "    .reg .u16 %h<4>;\n"
    "    .reg .u32 %r<24>;\n"
    "    .reg .u64 %rd<12>;\n"
    "    .reg .f32 %f<16>;\n"
    "    .reg .b32 %fa<8>;\n"
    "    .reg .b32 %fb<8>;\n"
    "    .reg .f32 %fc<8>;\n"
    "    .reg .pred %p<4>;\n"
    "    ld.param.u64 %rd1, [out_ptr];\n"
    "    ld.param.u64 %rd2, [shfl_ptr];\n"
    "    mov.u32 %r1, %tid.x;\n"
    "    mov.u16 %h1, 0x3c00;\n"
    "    mov.u16 %h2, 0x4000;\n"
    "    mov.u32 %r2, %r1;\n"
    "FILL:\n"
    "    setp.ge.u32 %p1, %r2, 256;\n"
    "    @%p1 bra FILL_DONE;\n"
    "    mul.wide.u32 %rd3, %r2, 2;\n"
    "    mov.u64 %rd4, smA;\n"
    "    add.u64 %rd4, %rd4, %rd3;\n"
    "    st.shared.u16 [%rd4], %h1;\n"
    "    mov.u64 %rd5, smB;\n"
    "    add.u64 %rd5, %rd5, %rd3;\n"
    "    st.shared.u16 [%rd5], %h2;\n"
    "    add.u32 %r2, %r2, 32;\n"
    "    bra FILL;\n"
    "FILL_DONE:\n"
    "    bar.sync 0;\n"
    "    mov.u64 %rd6, smA;\n"
    "    mov.u64 %rd7, smB;\n"
    "    mov.u64 %rd8, smC;\n"
    "    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, [%rd6], 16;\n"
    "    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%fb0,%fb1,%fb2,%fb3,%fb4,%fb5,%fb6,%fb7}, [%rd7], 16;\n"
    "    mov.f32 %fc0, 0f00000000; mov.f32 %fc1, 0f00000000;\n"
    "    mov.f32 %fc2, 0f00000000; mov.f32 %fc3, 0f00000000;\n"
    "    mov.f32 %fc4, 0f00000000; mov.f32 %fc5, 0f00000000;\n"
    "    mov.f32 %fc6, 0f00000000; mov.f32 %fc7, 0f00000000;\n"
    "    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%fc0,%fc1,%fc2,%fc3,%fc4,%fc5,%fc6,%fc7}, {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, {%fb0,%fb1,%fb2,%fb3,%fb4,%fb5,%fb6,%fb7}, {%fc0,%fc1,%fc2,%fc3,%fc4,%fc5,%fc6,%fc7};\n"
    "    wmma.store.d.sync.aligned.row.m16n16k16.shared.f32 [%rd8], {%fc0,%fc1,%fc2,%fc3,%fc4,%fc5,%fc6,%fc7}, 16;\n"
    "    bar.sync 0;\n"
    "    mov.u32 %r3, %r1;\n"
    "COPY:\n"
    "    setp.ge.u32 %p2, %r3, 256;\n"
    "    @%p2 bra COPY_DONE;\n"
    "    mul.wide.u32 %rd9, %r3, 4;\n"
    "    add.u64 %rd10, %rd8, %rd9;\n"
    "    ld.shared.f32 %f0, [%rd10];\n"
    "    add.u64 %rd11, %rd1, %rd9;\n"
    "    st.global.f32 [%rd11], %f0;\n"
    "    add.u32 %r3, %r3, 32;\n"
    "    bra COPY;\n"
    "COPY_DONE:\n"
    "    add.u32 %r10, %r1, 1;\n"
    "    shfl.sync.bfly.b32 %r11, %r10, 16, 31, 0xffffffff; add.u32 %r10, %r10, %r11;\n"
    "    shfl.sync.bfly.b32 %r11, %r10, 8,  31, 0xffffffff; add.u32 %r10, %r10, %r11;\n"
    "    shfl.sync.bfly.b32 %r11, %r10, 4,  31, 0xffffffff; add.u32 %r10, %r10, %r11;\n"
    "    shfl.sync.bfly.b32 %r11, %r10, 2,  31, 0xffffffff; add.u32 %r10, %r10, %r11;\n"
    "    shfl.sync.bfly.b32 %r11, %r10, 1,  31, 0xffffffff; add.u32 %r10, %r10, %r11;\n"
    "    mul.wide.u32 %rd9, %r1, 4;\n"
    "    add.u64 %rd10, %rd2, %rd9;\n"
    "    st.global.u32 [%rd10], %r10;\n"
    "    ret;\n"
    "}\n";

/* SM70 PTX module with .global symbol + 2D texture fetch kernel */
static const char PTX_GLOBAL_AND_TEX[] =
    ".version 6.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .global .align 4 .u32 g_bias = 0;\n"
    ".visible .entry add_global_bias(\n"
    "    .param .u64 out_ptr\n"
    ") {\n"
    "    .reg .u32 %r<4>;\n"
    "    .reg .u64 %rd<4>;\n"
    "    ld.param.u64 %rd1, [out_ptr];\n"
    "    mov.u32 %r1, %tid.x;\n"
    "    ld.global.u32 %r2, [g_bias];\n"
    "    add.u32 %r3, %r1, %r2;\n"
    "    mul.wide.u32 %rd2, %r1, 4;\n"
    "    add.u64 %rd3, %rd1, %rd2;\n"
    "    st.global.u32 [%rd3], %r3;\n"
    "    ret;\n"
    "}\n"
    ".visible .entry sample_tex2d(\n"
    "    .param .u64 tex_obj,\n"
    "    .param .u64 out_ptr\n"
    ") {\n"
    "    .reg .u32 %r<6>;\n"
    "    .reg .u64 %rd<6>;\n"
    "    .reg .f32 %f<8>;\n"
    "    ld.param.u64 %rd1, [tex_obj];\n"
    "    ld.param.u64 %rd2, [out_ptr];\n"
    "    mov.u32 %r1, %tid.x;\n"
    "    mov.u32 %r2, %tid.y;\n"
    "    cvt.rn.f32.u32 %f0, %r1;\n"
    "    cvt.rn.f32.u32 %f1, %r2;\n"
    "    add.f32 %f0, %f0, 0f3f000000;\n"
    "    add.f32 %f1, %f1, 0f3f000000;\n"
    "    tex.2d.v4.f32.f32 {%f4, %f5, %f6, %f7}, [%rd1, {%f0, %f1}];\n"
    "    mad.lo.u32 %r3, %r2, 16, %r1;\n"
    "    mul.wide.u32 %rd3, %r3, 4;\n"
    "    add.u64 %rd4, %rd2, %rd3;\n"
    "    st.global.f32 [%rd4], %f4;\n"
    "    ret;\n"
    "}\n"
    ".visible .entry rw_surf3d(\n"
    "    .param .u64 surf_obj,\n"
    "    .param .u64 out_ptr\n"
    ") {\n"
    "    .reg .u32 %r<10>;\n"
    "    .reg .u64 %rd<6>;\n"
    "    ld.param.u64 %rd1, [surf_obj];\n"
    "    ld.param.u64 %rd2, [out_ptr];\n"
    "    mov.u32 %r1, %tid.x;\n"
    "    mov.u32 %r2, %tid.y;\n"
    "    mov.u32 %r3, %tid.z;\n"
    "    shl.b32 %r4, %r1, 2;\n"
    "    mad.lo.u32 %r5, %r3, 64, %r1;\n"
    "    mad.lo.u32 %r5, %r2, 8, %r5;\n"
    "    add.u32 %r6, %r5, 100;\n"
    "    sust.b.3d.b32.trap [%rd1, {%r4, %r2, %r3, %r3}], %r6;\n"
    "    bar.sync 0;\n"
    "    suld.b.3d.b32.trap %r7, [%rd1, {%r4, %r2, %r3, %r3}];\n"
    "    mul.wide.u32 %rd3, %r5, 4;\n"
    "    add.u64 %rd4, %rd2, %rd3;\n"
    "    st.global.u32 [%rd4], %r7;\n"
    "    ret;\n"
    "}\n";

#define CHECK(expr) do { \
    CUresult _r = (expr); \
    if (_r != 0) { \
        fprintf(stderr, "FAIL %s: status=%d\n", #expr, _r); \
        printf("{\"passed\":false,\"failed_call\":\"%s\",\"status\":%d}\n", #expr, _r); \
        return 1; \
    } \
} while (0)

static void *must_sym(void *h, const char *name) {
    void *p = dlsym(h, name);
    if (!p) {
        fprintf(stderr, "missing symbol: %s\n", name);
        exit(2);
    }
    return p;
}

static void *must_malloc(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) {
        fprintf(stderr, "malloc(%zu) failed\n", bytes);
        exit(2);
    }
    return p;
}

static void *must_calloc(size_t nmemb, size_t size) {
    void *p = calloc(nmemb ? nmemb : 1, size ? size : 1);
    if (!p) {
        fprintf(stderr, "calloc(%zu, %zu) failed\n", nmemb, size);
        exit(2);
    }
    return p;
}

/* The inline PTX in this file is written for sm_70 and retargeted for older GPUs (see
 * cuda_ptx_target.h). Section 1o (WMMA) is the exception and is skipped below sm_70. */
static char *ptx_for_device(const char *ptx, int cc_major, int cc_minor) {
    size_t n = strlen(ptx);
    char *out = must_malloc(n + 1);
    memcpy(out, ptx, n + 1);
    ptx_retarget(out, cc_major, cc_minor);
    return out;
}

static uint32_t expected_word(uint32_t seed, uint32_t i) {
    /* Same formula verified by native_hello.sm70.cubin:
     * check native-hello output or run with seed and compare against stock nvidia! */
    return seed ^ i;
}

static void host_func_cb(void *userData) {
    uint32_t *flag = (uint32_t *)userData;
    *flag = 0x5A5A1234u;
}

/* Select a CUDA device by PCI BDF ("0000:b3:00.0") or ordinal ("dev:0", for SoC/platform GPUs). */
static CUresult select_cuda_device(void *clib, CUdevice *out, const char *selector) {
    if (strncmp(selector, "dev:", 4) == 0) {
        char *end = NULL;
        long ord = strtol(selector + 4, &end, 10);
        CUresult (*c_ord)(CUdevice *, int) = dlsym(clib, "cuDeviceGet");
        if (!c_ord || !end || end == selector + 4 || *end != '\0' || ord < 0 || ord > 1024)
            return 1;
        return c_ord(out, (int)ord);
    }
    CUresult (*c_bdf)(CUdevice *, const char *) = dlsym(clib, "cuDeviceGetByPCIBusId");
    return c_bdf ? c_bdf(out, selector) : 1;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <cubin> <bdf>\n", argv[0]);
        return 2;
    }
    const char *cubin_path = argv[1];
    const char *bdf = argv[2];

    /* Multi-process test (fork before cuInit): child runs an independent CUDA lifecycle,
     * plus a second concurrent child waits on a pipe for a CUipcMemHandle from the parent! */
    int mp_ok = 0;
    int p2c[2] = {-1, -1}, c2p[2] = {-1, -1};
    pid_t ipc_pid = -1;
    if (pipe(p2c) == 0 && pipe(c2p) == 0) {
        ipc_pid = fork();
        if (ipc_pid == 0) {
            close(p2c[1]); close(c2p[0]);
            unsigned char hbytes[128];
            typedef struct { unsigned char reserved[64]; } CUipcMemHandle_local;
            typedef struct { unsigned char reserved[64]; } CUipcEventHandle_local;
            uint8_t status = 1;
            if (read(p2c[0], hbytes, 128) == 128) {
                CUipcMemHandle_local ih;
                CUipcEventHandle_local eh;
                memcpy(ih.reserved, hbytes, 64);
                memcpy(eh.reserved, hbytes + 64, 64);
                void *clib = dlopen("libcuda.so.1", RTLD_NOW);
                if (clib) {
                    CUresult (*c_init)(unsigned int) = dlsym(clib, "cuInit");
                    CUresult (*c_cc)(CUcontext *, unsigned int, CUdevice) = dlsym(clib, "cuCtxCreate_v2");
                    CUresult (*c_cd)(CUcontext) = dlsym(clib, "cuCtxDestroy_v2");
                    CUresult (*c_open)(CUdeviceptr *, CUipcMemHandle_local, unsigned int) = dlsym(clib, "cuIpcOpenMemHandle_v2");
                    CUresult (*c_close)(CUdeviceptr) = dlsym(clib, "cuIpcCloseMemHandle");
                    CUresult (*c_eopen)(CUevent *, CUipcEventHandle_local) = dlsym(clib, "cuIpcOpenEventHandle");
                    CUresult (*c_esync)(CUevent) = dlsym(clib, "cuEventSynchronize");
                    CUresult (*c_edest)(CUevent) = dlsym(clib, "cuEventDestroy_v2");
                    CUresult (*c_dh)(void *, CUdeviceptr, size_t) = dlsym(clib, "cuMemcpyDtoH_v2");
                    CUresult (*c_ms)(CUdeviceptr, unsigned int, size_t) = dlsym(clib, "cuMemsetD32_v2");
                    CUresult (*c_sync)(void) = dlsym(clib, "cuCtxSynchronize");
                    CUdevice d = 0; CUcontext c = NULL; CUdeviceptr p = 0; CUevent ie = NULL; uint32_t v = 0;
                    CUresult r_init = c_init ? c_init(0) : -1;
                    CUresult r_dev = (r_init == 0) ? select_cuda_device(clib, &d, bdf) : -1;
                    CUresult r_cc = (r_dev == 0 && c_cc) ? c_cc(&c, 0, d) : -1;
                    CUresult r_ev = (r_cc == 0 && c_eopen) ? c_eopen(&ie, eh) : -1;
                    if (r_ev == 0 && c_esync) r_ev = c_esync(ie);
                    CUresult r_open = (r_cc == 0 && c_open) ? c_open(&p, ih, 1) : -1;
                    if (r_open == 0) {
                        CUresult r_dh = c_dh(&v, p, 4);
                        CUresult r_ms = (r_dh == 0 && v == 0x42420000u) ? c_ms(p, 0xBEEF7777u, 1024) : -1;
                        CUresult r_sy = (r_ms == 0) ? c_sync() : -1;
                        if (r_sy == 0) status = (r_ev == 0) ? 0 : 2;
                        c_close(p);
                        if (ie && c_edest) c_edest(ie);
                        c_cd(c);
                    }
                }
            }
            if (write(c2p[1], &status, 1) != 1) {}
            _exit(status);
        }
        close(p2c[0]); close(c2p[1]);
    }
    {
        pid_t pid = fork();
        if (pid == 0) {
            void *clib = dlopen("libcuda.so.1", RTLD_NOW);
            if (!clib) _exit(10);
            CUresult (*c_init)(unsigned int) = dlsym(clib, "cuInit");
            CUresult (*c_cc)(CUcontext *, unsigned int, CUdevice) = dlsym(clib, "cuCtxCreate_v2");
            CUresult (*c_cd)(CUcontext) = dlsym(clib, "cuCtxDestroy_v2");
            CUresult (*c_ma)(CUdeviceptr *, size_t) = dlsym(clib, "cuMemAlloc_v2");
            CUresult (*c_mf)(CUdeviceptr) = dlsym(clib, "cuMemFree_v2");
            CUresult (*c_ms)(CUdeviceptr, unsigned int, size_t) = dlsym(clib, "cuMemsetD32_v2");
            CUresult (*c_dh)(void *, CUdeviceptr, size_t) = dlsym(clib, "cuMemcpyDtoH_v2");
            CUdevice d = 0; CUcontext c = NULL; CUdeviceptr p = 0; uint32_t v = 0;
            if (!c_init || c_init(0) != 0) _exit(11);
            if (select_cuda_device(clib, &d, bdf) != 0) _exit(12);
            if (!c_cc || c_cc(&c, 0, d) != 0) _exit(13);
            if (!c_ma || c_ma(&p, 4096) != 0) _exit(14);
            if (!c_ms || c_ms(p, 0x13579BDFu, 1024) != 0) _exit(15);
            if (!c_dh || c_dh(&v, p, 4) != 0) _exit(16);
            c_mf(p); c_cd(c);
            _exit(v == 0x13579BDFu ? 0 : 17);
        } else if (pid > 0) {
            int st = 0;
            if (waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0) {
                mp_ok = 1;
            }
        }
    }

    void *lib = dlopen("libcuda.so.1", RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "dlopen libcuda.so.1 failed: %s\n", dlerror());
        return 2;
    }

    CUresult (*cuInit)(unsigned int) = must_sym(lib, "cuInit");
    CUresult (*cuDriverGetVersion)(int *) = must_sym(lib, "cuDriverGetVersion");
    CUresult (*cuDeviceGetName)(char *, int, CUdevice) = must_sym(lib, "cuDeviceGetName");
    CUresult (*cuDeviceTotalMem)(size_t *, CUdevice) = must_sym(lib, "cuDeviceTotalMem_v2");
    CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice) = must_sym(lib, "cuDeviceGetAttribute");
    CUresult (*cuDeviceGetUuid)(unsigned char *, CUdevice) = must_sym(lib, "cuDeviceGetUuid");
    CUresult (*cuPointerGetAttribute)(void *, int, CUdeviceptr) = must_sym(lib, "cuPointerGetAttribute");
    CUresult (*cuEventQuery)(CUevent) = must_sym(lib, "cuEventQuery");
    CUresult (*cuCtxCreate)(CUcontext *, unsigned int, CUdevice) = must_sym(lib, "cuCtxCreate_v2");
    CUresult (*cuCtxDestroy)(CUcontext) = must_sym(lib, "cuCtxDestroy_v2");
    CUresult (*cuCtxPushCurrent)(CUcontext) = must_sym(lib, "cuCtxPushCurrent_v2");
    CUresult (*cuCtxPopCurrent)(CUcontext *) = must_sym(lib, "cuCtxPopCurrent_v2");
    CUresult (*cuCtxGetCurrent)(CUcontext *) = must_sym(lib, "cuCtxGetCurrent");
    CUresult (*cuCtxSetCurrent)(CUcontext) = must_sym(lib, "cuCtxSetCurrent");
    CUresult (*cuModuleLoad)(CUmodule *, const char *) = must_sym(lib, "cuModuleLoad");
    CUresult (*cuModuleLoadData)(CUmodule *, const void *) = must_sym(lib, "cuModuleLoadData");
    CUresult (*cuModuleUnload)(CUmodule) = must_sym(lib, "cuModuleUnload");
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *) = must_sym(lib, "cuModuleGetFunction");
    CUresult (*cuMemGetInfo)(size_t *, size_t *) = must_sym(lib, "cuMemGetInfo_v2");
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t) = must_sym(lib, "cuMemAlloc_v2");
    CUresult (*cuMemAllocPitch)(CUdeviceptr *, size_t *, size_t, size_t, unsigned int) = must_sym(lib, "cuMemAllocPitch_v2");
    CUresult (*cuMemFree)(CUdeviceptr) = must_sym(lib, "cuMemFree_v2");
    CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, size_t) = must_sym(lib, "cuMemsetD8_v2");
    CUresult (*cuMemsetD16)(CUdeviceptr, unsigned short, size_t) = must_sym(lib, "cuMemsetD16_v2");
    CUresult (*cuMemsetD32)(CUdeviceptr, unsigned int, size_t) = must_sym(lib, "cuMemsetD32_v2");
    CUresult (*cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream) = must_sym(lib, "cuMemsetD32Async");
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice) = must_sym(lib, "cuDevicePrimaryCtxRetain");
    CUresult (*cuDevicePrimaryCtxGetState)(CUdevice, unsigned int *, int *) = must_sym(lib, "cuDevicePrimaryCtxGetState");
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice) = must_sym(lib, "cuDevicePrimaryCtxRelease_v2");
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t) = must_sym(lib, "cuMemcpyHtoD_v2");
    CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t) = must_sym(lib, "cuMemcpyDtoH_v2");
    CUresult (*cuMemcpyDtoD)(CUdeviceptr, CUdeviceptr, size_t) = must_sym(lib, "cuMemcpyDtoD_v2");
    CUresult (*cuMemcpy2D)(const CUDA_MEMCPY2D_LOCAL *) = must_sym(lib, "cuMemcpy2D_v2");
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream) = must_sym(lib, "cuMemcpyHtoDAsync_v2");
    CUresult (*cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream) = must_sym(lib, "cuMemcpyDtoHAsync_v2");
    CUresult (*cuMemAllocHost)(void **, size_t) = must_sym(lib, "cuMemAllocHost_v2");
    CUresult (*cuMemHostAlloc)(void **, size_t, unsigned int) = must_sym(lib, "cuMemHostAlloc");
    CUresult (*cuMemHostGetDevicePointer)(CUdeviceptr *, void *, unsigned int) = must_sym(lib, "cuMemHostGetDevicePointer_v2");
    CUresult (*cuMemFreeHost)(void *) = must_sym(lib, "cuMemFreeHost");
    CUresult (*cuStreamCreate)(CUstream *, unsigned int) = must_sym(lib, "cuStreamCreate");
    CUresult (*cuStreamSynchronize)(CUstream) = must_sym(lib, "cuStreamSynchronize");
    CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned int) = must_sym(lib, "cuStreamWaitEvent");
    CUresult (*cuStreamDestroy)(CUstream) = must_sym(lib, "cuStreamDestroy_v2");
    CUresult (*cuEventCreate)(CUevent *, unsigned int) = must_sym(lib, "cuEventCreate");
    CUresult (*cuEventRecord)(CUevent, CUstream) = must_sym(lib, "cuEventRecord");
    CUresult (*cuEventSynchronize)(CUevent) = must_sym(lib, "cuEventSynchronize");
    CUresult (*cuEventElapsedTime)(float *, CUevent, CUevent) = must_sym(lib, "cuEventElapsedTime");
    CUresult (*cuEventDestroy)(CUevent) = must_sym(lib, "cuEventDestroy_v2");
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void **, void **) = must_sym(lib, "cuLaunchKernel");
    CUresult (*cuLaunchCooperativeKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                                          unsigned int, unsigned int, unsigned int,
                                          unsigned int, CUstream, void **) = must_sym(lib, "cuLaunchCooperativeKernel");
    typedef void *CUgraph;
    typedef void *CUgraphNode;
    typedef void *CUgraphExec;
    typedef struct {
        CUfunction func;
        unsigned int gridDimX, gridDimY, gridDimZ;
        unsigned int blockDimX, blockDimY, blockDimZ;
        unsigned int sharedMemBytes;
        void **kernelParams;
        void **extra;
    } CUDA_KERNEL_NODE_PARAMS_LOCAL;
    CUresult (*cuGraphCreate)(CUgraph *, unsigned int) = must_sym(lib, "cuGraphCreate");
    CUresult (*cuGraphAddKernelNode)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t,
                                     const CUDA_KERNEL_NODE_PARAMS_LOCAL *) = must_sym(lib, "cuGraphAddKernelNode");
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec *, CUgraph, unsigned long long) = must_sym(lib, "cuGraphInstantiateWithFlags");
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream) = must_sym(lib, "cuGraphLaunch");
    CUresult (*cuGraphExecDestroy)(CUgraphExec) = must_sym(lib, "cuGraphExecDestroy");
    CUresult (*cuGraphDestroy)(CUgraph) = must_sym(lib, "cuGraphDestroy");
    CUresult (*cuStreamBeginCapture)(CUstream, int) = must_sym(lib, "cuStreamBeginCapture_v2");
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph *) = must_sym(lib, "cuStreamEndCapture");
    CUresult (*cuCtxGetStreamPriorityRange)(int *, int *) = must_sym(lib, "cuCtxGetStreamPriorityRange");
    CUresult (*cuStreamCreateWithPriority)(CUstream *, unsigned int, int) = must_sym(lib, "cuStreamCreateWithPriority");
    CUresult (*cuOccupancyMaxActiveBlocksPerMultiprocessor)(int *, CUfunction, int, size_t) =
        must_sym(lib, "cuOccupancyMaxActiveBlocksPerMultiprocessor");
    typedef unsigned long long CUmemGenericAllocationHandle_local;
    typedef struct {
        int type;
        int requestedHandleTypes;
        struct { int type; int id; } location;
        void *win32HandleMetaData;
        struct { unsigned char compressionType; unsigned char gpuDirectRDMACapable; unsigned short usage; unsigned char reserved[4]; } allocFlags;
    } CUmemAllocationProp_local;
    typedef struct {
        struct { int type; int id; } location;
        int flags;
    } CUmemAccessDesc_local;
    CUresult (*cuMemGetAllocationGranularity)(size_t *, const CUmemAllocationProp_local *, int) =
        must_sym(lib, "cuMemGetAllocationGranularity");
    CUresult (*cuMemAddressReserve)(CUdeviceptr *, size_t, size_t, CUdeviceptr, unsigned long long) =
        must_sym(lib, "cuMemAddressReserve");
    CUresult (*cuMemAddressFree)(CUdeviceptr, size_t) = must_sym(lib, "cuMemAddressFree");
    CUresult (*cuMemCreate)(CUmemGenericAllocationHandle_local *, size_t, const CUmemAllocationProp_local *, unsigned long long) =
        must_sym(lib, "cuMemCreate");
    CUresult (*cuMemRelease)(CUmemGenericAllocationHandle_local) = must_sym(lib, "cuMemRelease");
    CUresult (*cuMemMap)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle_local, unsigned long long) =
        must_sym(lib, "cuMemMap");
    CUresult (*cuMemUnmap)(CUdeviceptr, size_t) = must_sym(lib, "cuMemUnmap");
    CUresult (*cuMemSetAccess)(CUdeviceptr, size_t, const CUmemAccessDesc_local *, size_t) =
        must_sym(lib, "cuMemSetAccess");
    CUresult (*cuMemAllocAsync)(CUdeviceptr *, size_t, CUstream) = must_sym(lib, "cuMemAllocAsync");
    CUresult (*cuMemFreeAsync)(CUdeviceptr, CUstream) = must_sym(lib, "cuMemFreeAsync");
    CUresult (*cuLaunchHostFunc)(CUstream, void (*)(void *), void *) = must_sym(lib, "cuLaunchHostFunc");
    CUresult (*cuMemHostRegister)(void *, size_t, unsigned int) = must_sym(lib, "cuMemHostRegister_v2");
    CUresult (*cuMemHostUnregister)(void *) = must_sym(lib, "cuMemHostUnregister");
    CUresult (*cuMemGetAddressRange)(CUdeviceptr *, size_t *, CUdeviceptr) = must_sym(lib, "cuMemGetAddressRange_v2");
    CUresult (*cuCtxGetLimit)(size_t *, int) = must_sym(lib, "cuCtxGetLimit");
    CUresult (*cuCtxSetLimit)(int, size_t) = must_sym(lib, "cuCtxSetLimit");
    CUresult (*cuFuncGetAttribute)(int *, int, CUfunction) = must_sym(lib, "cuFuncGetAttribute");
    CUresult (*cuMemAllocManaged)(CUdeviceptr *, size_t, unsigned int) = must_sym(lib, "cuMemAllocManaged");
    CUresult (*cuMemAdvise)(CUdeviceptr, size_t, int, CUdevice) = must_sym(lib, "cuMemAdvise");
    CUresult (*cuMemPrefetchAsync)(CUdeviceptr, size_t, CUdevice, CUstream) = must_sym(lib, "cuMemPrefetchAsync");
    CUresult (*cuModuleGetGlobal)(CUdeviceptr *, size_t *, CUmodule, const char *) = must_sym(lib, "cuModuleGetGlobal_v2");
    typedef void *CUarray;
    typedef unsigned long long CUtexObject;
    typedef unsigned long long CUsurfObject;
    typedef struct { size_t Width, Height; int Format; unsigned int NumChannels; } CUDA_ARRAY_DESCRIPTOR_LOCAL;
    typedef struct { size_t Width, Height, Depth; int Format; unsigned int NumChannels; unsigned int Flags; } CUDA_ARRAY3D_DESCRIPTOR_LOCAL;
    typedef struct { int resType; union { struct { CUarray hArray; } array; unsigned char pad[128]; } res; unsigned int flags; } CUDA_RESOURCE_DESC_LOCAL;
    typedef struct {
        int addressMode[3]; int filterMode; unsigned int flags;
        unsigned int maxAnisotropy; int mipmapFilterMode;
        float mipmapLevelBias; float minMipmapLevelClamp; float maxMipmapLevelClamp;
        float borderColor[4]; int reserved[12];
    } CUDA_TEXTURE_DESC_LOCAL;
    CUresult (*cuArrayCreate)(CUarray *, const CUDA_ARRAY_DESCRIPTOR_LOCAL *) = must_sym(lib, "cuArrayCreate_v2");
    CUresult (*cuArray3DCreate)(CUarray *, const CUDA_ARRAY3D_DESCRIPTOR_LOCAL *) = must_sym(lib, "cuArray3DCreate_v2");
    CUresult (*cuArrayDestroy)(CUarray) = must_sym(lib, "cuArrayDestroy");
    CUresult (*cuTexObjectCreate)(CUtexObject *, const CUDA_RESOURCE_DESC_LOCAL *, const CUDA_TEXTURE_DESC_LOCAL *, const void *) =
        must_sym(lib, "cuTexObjectCreate");
    CUresult (*cuTexObjectDestroy)(CUtexObject) = must_sym(lib, "cuTexObjectDestroy");
    CUresult (*cuSurfObjectCreate)(CUsurfObject *, const CUDA_RESOURCE_DESC_LOCAL *) = must_sym(lib, "cuSurfObjectCreate");
    CUresult (*cuSurfObjectDestroy)(CUsurfObject) = must_sym(lib, "cuSurfObjectDestroy");
    typedef struct {
        CUdeviceptr dst;
        size_t pitch;
        unsigned int value;
        unsigned int elementSize;
        size_t width;
        size_t height;
    } CUDA_MEMSET_NODE_PARAMS_LOCAL;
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
    CUresult (*cuGraphAddMemsetNode)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t,
                                     const CUDA_MEMSET_NODE_PARAMS_LOCAL *, CUcontext) =
        must_sym(lib, "cuGraphAddMemsetNode");
    CUresult (*cuGraphAddMemcpyNode)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t,
                                     const CUDA_MEMCPY3D_LOCAL *, CUcontext) =
        must_sym(lib, "cuGraphAddMemcpyNode");
    CUresult (*cuIpcGetMemHandle)(unsigned char[64], CUdeviceptr) = must_sym(lib, "cuIpcGetMemHandle");
    CUresult (*cuIpcGetEventHandle)(unsigned char[64], CUevent) = must_sym(lib, "cuIpcGetEventHandle");
    CUresult (*cuGraphAddChildGraphNode)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t, CUgraph) =
        must_sym(lib, "cuGraphAddChildGraphNode");
    CUresult (*cuStreamWriteValue32)(CUstream, CUdeviceptr, uint32_t, unsigned int) = must_sym(lib, "cuStreamWriteValue32_v2");
    CUresult (*cuStreamWaitValue32)(CUstream, CUdeviceptr, uint32_t, unsigned int) = must_sym(lib, "cuStreamWaitValue32_v2");
    CUresult (*cuCtxSynchronize)(void) = must_sym(lib, "cuCtxSynchronize");
    (void)expected_word;

    CHECK(cuInit(0));
    int drv_ver = 0;
    CHECK(cuDriverGetVersion(&drv_ver));

    CUdevice dev = 0;
    CHECK(select_cuda_device(lib, &dev, bdf));

    int is_integrated = 0;
    int concurrent_managed = 1;
    (void)cuDeviceGetAttribute(&is_integrated, 18 /* CU_DEVICE_ATTRIBUTE_INTEGRATED */, dev);
    (void)cuDeviceGetAttribute(&concurrent_managed, 89 /* CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS */, dev);

    char name[128] = {0};
    CHECK(cuDeviceGetName(name, sizeof(name), dev));
    size_t total_mem = 0;
    CHECK(cuDeviceTotalMem(&total_mem, dev));

    /* Key CUdevice_attribute values to compare bit-for-bit across both drivers */
    static const struct { const char *k; int attr; } attrs[] = {
        {"max_threads_per_block", 1},
        {"max_block_dim_x", 2},
        {"max_grid_dim_x", 5},
        {"max_shared_mem_per_block", 8},
        {"warp_size", 10},
        {"max_registers_per_block", 12},
        {"clock_rate", 13},
        {"multiprocessor_count", 16},
        {"can_map_host_memory", 19},
        {"compute_mode", 20},
        {"concurrent_kernels", 31},
        {"ecc_enabled", 32},
        {"memory_clock_rate", 36},
        {"global_memory_bus_width", 37},
        {"l2_cache_size", 38},
        {"max_threads_per_mp", 39},
        {"async_engine_count", 40},
        {"unified_addressing", 41},
        {"compute_cap_major", 75},
        {"compute_cap_minor", 76},
        {"max_shared_mem_per_mp", 81},
        {"max_registers_per_mp", 82},
        {"managed_memory", 83},
        {"pageable_memory_access", 88},
        {"cooperative_launch", 95},
        {"max_blocks_per_mp", 106},
    };
    const size_t nattrs = sizeof(attrs) / sizeof(attrs[0]);
    int attr_vals[32] = {0};
    for (size_t i = 0; i < nattrs; i++) {
        CHECK(cuDeviceGetAttribute(&attr_vals[i], attrs[i].attr, dev));
    }
    int cc_major = 0, cc_minor = 0;
    CHECK(cuDeviceGetAttribute(&cc_major, 75 /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR */, dev));
    CHECK(cuDeviceGetAttribute(&cc_minor, 76 /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR */, dev));
    const int wmma_skipped = cc_major < 7; /* WMMA (section 1o) needs sm_70 tensor cores */
    int coop_supported = 0;                /* cooperative launch (section 1n) needs sm_60+ */
    for (size_t i = 0; i < nattrs; i++)
        if (attrs[i].attr == 95 /* CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH */) coop_supported = attr_vals[i];
    const int coop_skipped = !coop_supported;
    int mempools = 0; /* stream-ordered allocator (section 1r) is not supported on Maxwell */
    CHECK(cuDeviceGetAttribute(&mempools, 115 /* CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED */, dev));
    const int mempool_skipped = !mempools;
    char *ptx_shmem_atomic = ptx_for_device(PTX_SHMEM_ATOMIC, cc_major, cc_minor);
    char *ptx_fp64_3d_dynshmem = ptx_for_device(PTX_FP64_3D_DYNSHMEM, cc_major, cc_minor);
    char *ptx_global_and_tex = ptx_for_device(PTX_GLOBAL_AND_TEX, cc_major, cc_minor);

    /* Test 1: Context create/destroy cycle #1 + HtoD/DtoH + memset + pinned host + stream/event */
    CUcontext ctx = NULL;
    CHECK(cuCtxCreate(&ctx, 0, dev));

    /* 1a: Device alloc + cuMemsetD32 + cuMemcpyDtoH (64 KiB) */
    const size_t nwords = 16384;
    CUdeviceptr d_buf = 0;
    CHECK(cuMemAlloc(&d_buf, nwords * sizeof(uint32_t)));
    CHECK(cuMemsetD32(d_buf, 0xA55A1234u, nwords));
    uint32_t *h_out = must_calloc(nwords, sizeof(uint32_t));
    CHECK(cuMemcpyDtoH(h_out, d_buf, nwords * sizeof(uint32_t)));
    int memset_ok = 1;
    for (size_t i = 0; i < nwords; i++) {
        if (h_out[i] != 0xA55A1234u) { memset_ok = 0; break; }
    }

    /* 1b: Pinned host memory + HtoD + DtoH roundtrip (64 KiB) */
    void *h_pin = NULL;
    CHECK(cuMemAllocHost(&h_pin, nwords * sizeof(uint32_t)));
    uint32_t *pin_u32 = (uint32_t *)h_pin;
    for (size_t i = 0; i < nwords; i++) pin_u32[i] = (uint32_t)(0x55000000u ^ (i * 2654435761u));
    CHECK(cuMemcpyHtoD(d_buf, h_pin, nwords * sizeof(uint32_t)));
    memset(h_out, 0, nwords * sizeof(uint32_t));
    CHECK(cuMemcpyDtoH(h_out, d_buf, nwords * sizeof(uint32_t)));
    int h2d_d2h_ok = (memcmp(h_out, h_pin, nwords * sizeof(uint32_t)) == 0);
    CHECK(cuMemFreeHost(h_pin));
    free(h_out);

    /* 1c: Stream + Event + Multi-launch (4 seeds) of native_hello.sm70.cubin */
    CUmodule mod = NULL;
    CUfunction fn = NULL;
    CHECK(cuModuleLoad(&mod, cubin_path));
    CHECK(cuModuleGetFunction(&fn, mod, "native_hello"));

    CUstream stream = NULL;
    CUevent ev = NULL;
    CHECK(cuStreamCreate(&stream, 0));
    CHECK(cuEventCreate(&ev, 0));

    uint32_t seeds[4] = { 317866785u, 0x12345678u, 0xdeadbeefu, 0x00000001u };
    uint32_t digests[4] = { 0, 0, 0, 0 };
    uint32_t kout[64];
    for (int s = 0; s < 4; s++) {
        uint32_t seed = seeds[s];
        uint32_t count = 64;
        void *params[] = { &d_buf, &seed, &count };
        CHECK(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, stream, params, NULL));
        CHECK(cuEventRecord(ev, stream));
        CHECK(cuEventSynchronize(ev));
        CHECK(cuStreamSynchronize(stream));
        CHECK(cuMemcpyDtoH(kout, d_buf, sizeof(kout)));
        uint32_t h = 2166136261u;
        for (int i = 0; i < 64; i++) {
            h ^= kout[i];
            h *= 16777619u;
        }
        digests[s] = h;
    }

    /* 1d: Large 16 MiB DtoD Copy Engine roundtrip */
    const size_t big_words = 4 * 1024 * 1024; /* 16 MiB */
    CUdeviceptr d_big_a = 0, d_big_b = 0;
    CHECK(cuMemAlloc(&d_big_a, big_words * sizeof(uint32_t)));
    CHECK(cuMemAlloc(&d_big_b, big_words * sizeof(uint32_t)));
    CHECK(cuMemsetD32(d_big_a, 0x13579BDFu, big_words));
    CHECK(cuMemcpyDtoD(d_big_b, d_big_a, big_words * sizeof(uint32_t)));
    uint32_t big_sample[4] = {0};
    CHECK(cuMemcpyDtoH(&big_sample[0], d_big_b, 4));
    CHECK(cuMemcpyDtoH(&big_sample[1], d_big_b + (big_words / 2) * 4, 4));
    CHECK(cuMemcpyDtoH(&big_sample[2], d_big_b + (big_words - 1) * 4, 4));
    int d2d_16m_ok = (big_sample[0] == 0x13579BDFu &&
                      big_sample[1] == 0x13579BDFu &&
                      big_sample[2] == 0x13579BDFu);
    CHECK(cuMemFree(d_big_b));
    CHECK(cuMemFree(d_big_a));

    /* 1e: Zero-copy mapped host memory (CU_MEMHOSTALLOC_DEVICEMAP = 0x2) + async stream + cross-stream event */
    void *h_mapped = NULL;
    CUdeviceptr d_mapped = 0;
    CHECK(cuMemHostAlloc(&h_mapped, 4096, 0x2));
    CHECK(cuMemHostGetDevicePointer(&d_mapped, h_mapped, 0));
    memset(h_mapped, 0, 4096);
    CUstream s2 = NULL;
    CUevent ev_start = NULL, ev_end = NULL;
    CHECK(cuStreamCreate(&s2, 0));
    CHECK(cuEventCreate(&ev_start, 0));
    CHECK(cuEventCreate(&ev_end, 0));
    CHECK(cuEventRecord(ev_start, stream));
    {
        uint32_t seed = 317866785u, count = 64;
        void *params[] = { &d_mapped, &seed, &count };
        CHECK(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, stream, params, NULL));
    }
    CHECK(cuEventRecord(ev_end, stream));
    CHECK(cuStreamWaitEvent(s2, ev_end, 0));
    uint32_t async_out[64] = {0};
    CHECK(cuMemcpyHtoDAsync(d_buf, h_mapped, sizeof(async_out), s2));
    CHECK(cuMemcpyDtoHAsync(async_out, d_buf, sizeof(async_out), s2));
    CHECK(cuStreamSynchronize(s2));
    float elapsed_ms = -1.0f;
    CHECK(cuEventElapsedTime(&elapsed_ms, ev_start, ev_end));
    uint32_t mapped_h = 2166136261u;
    for (int i = 0; i < 64; i++) {
        mapped_h ^= async_out[i];
        mapped_h *= 16777619u;
    }
    int zerocopy_ok = (mapped_h == digests[0] && elapsed_ms >= 0.0f);
    CHECK(cuEventDestroy(ev_end));
    CHECK(cuEventDestroy(ev_start));
    CHECK(cuStreamDestroy(s2));
    CHECK(cuMemFreeHost(h_mapped));

    /* 1f: cuMemGetInfo + 64 MiB alloc + cuMemsetD8/D16 + cuMemcpy2D */
    size_t free0 = 0, total0 = 0, free1 = 0, total1 = 0;
    CHECK(cuMemGetInfo(&free0, &total0));
    CUdeviceptr d_64m = 0;
    CHECK(cuMemAlloc(&d_64m, 64ULL * 1024 * 1024));
    CHECK(cuMemGetInfo(&free1, &total1));
    CHECK(cuMemsetD8(d_64m, 0x5Au, 4096));
    CHECK(cuMemsetD16(d_64m + 4096, 0xBEEFu, 2048));
    uint8_t b8 = 0;
    uint16_t b16 = 0;
    CHECK(cuMemcpyDtoH(&b8, d_64m + 4095, 1));
    CHECK(cuMemcpyDtoH(&b16, d_64m + 4096 + 4094, 2));
    int meminfo_64m_ok = (total0 == total_mem && total1 == total_mem &&
                          free0 > free1 && (free0 - free1) >= 64ULL * 1024 * 1024 &&
                          b8 == 0x5Au && b16 == 0xBEEFu);
    CHECK(cuMemFree(d_64m));

    /* 1g: cuMemcpy2D (pitched 2D HtoD -> DtoD -> DtoH: 16 rows x 64 bytes, pitch 256) */
    uint8_t h2d_src[16 * 256], h2d_dst[16 * 256];
    memset(h2d_src, 0, sizeof(h2d_src));
    memset(h2d_dst, 0, sizeof(h2d_dst));
    for (int r = 0; r < 16; r++)
        for (int c = 0; c < 64; c++)
            h2d_src[r * 256 + c] = (uint8_t)((r * 37 + c * 13 + 7) & 0xff);
    CUdeviceptr d2d_a = 0, d2d_b = 0;
    CHECK(cuMemAlloc(&d2d_a, 16 * 256));
    CHECK(cuMemAlloc(&d2d_b, 16 * 256));
    CUDA_MEMCPY2D_LOCAL cp;
    memset(&cp, 0, sizeof(cp));
    cp.srcMemoryType = 1; cp.srcHost = h2d_src; cp.srcPitch = 256;
    cp.dstMemoryType = 2; cp.dstDevice = d2d_a; cp.dstPitch = 256;
    cp.WidthInBytes = 64; cp.Height = 16;
    CHECK(cuMemcpy2D(&cp));
    memset(&cp, 0, sizeof(cp));
    cp.srcMemoryType = 2; cp.srcDevice = d2d_a; cp.srcPitch = 256;
    cp.dstMemoryType = 2; cp.dstDevice = d2d_b; cp.dstPitch = 256;
    cp.WidthInBytes = 64; cp.Height = 16;
    CHECK(cuMemcpy2D(&cp));
    memset(&cp, 0, sizeof(cp));
    cp.srcMemoryType = 2; cp.srcDevice = d2d_b; cp.srcPitch = 256;
    cp.dstMemoryType = 1; cp.dstHost = h2d_dst; cp.dstPitch = 256;
    cp.WidthInBytes = 64; cp.Height = 16;
    CHECK(cuMemcpy2D(&cp));
    int memcpy2d_ok = 1;
    for (int r = 0; r < 16 && memcpy2d_ok; r++)
        if (memcmp(h2d_src + r * 256, h2d_dst + r * 256, 64) != 0) memcpy2d_ok = 0;
    CHECK(cuMemFree(d2d_b));
    CHECK(cuMemFree(d2d_a));

    /* 1h: Multi-block SM70 PTX kernel (64 blocks x 256 threads = 16,384 threads, shared mem + atomicAdd) */
    CUmodule ptx_mod = NULL;
    CUfunction ptx_fn = NULL;
    CHECK(cuModuleLoadData(&ptx_mod, ptx_shmem_atomic));
    CHECK(cuModuleGetFunction(&ptx_fn, ptx_mod, "shmem_atomic_sum"));
    CUdeviceptr d_sum = 0;
    CHECK(cuMemAlloc(&d_sum, 65 * sizeof(uint32_t)));
    CHECK(cuMemsetD32(d_sum, 0, 65));
    uint32_t scale = 7u;
    void *ptx_params[] = { &d_sum, &scale };
    CHECK(cuLaunchKernel(ptx_fn, 64, 1, 1, 256, 1, 1, 0, stream, ptx_params, NULL));
    CHECK(cuStreamSynchronize(stream));
    uint32_t sum_out[65] = {0};
    CHECK(cuMemcpyDtoH(sum_out, d_sum, sizeof(sum_out)));
    uint32_t expected_total = 0;
    int shmem_atomic_ok = 1;
    for (uint32_t b = 0; b < 64; b++) {
        uint32_t exp_b = 0;
        for (uint32_t t = 0; t < 256; t++) exp_b += (t + b + scale);
        expected_total += exp_b;
        if (sum_out[1 + b] != exp_b) shmem_atomic_ok = 0;
    }
    if (sum_out[0] != expected_total) shmem_atomic_ok = 0;
    CHECK(cuMemFree(d_sum));
    CHECK(cuModuleUnload(ptx_mod));

    /* 1j: FP64 (fma.rn.f64) + 3D grid/block (4x2x2 x 8x8x2 = 2048 threads) + dynamic shared mem */
    CUmodule fp64_mod = NULL;
    CUfunction fp64_fn = NULL;
    CHECK(cuModuleLoadData(&fp64_mod, ptx_fp64_3d_dynshmem));
    CHECK(cuModuleGetFunction(&fp64_fn, fp64_mod, "fp64_3d_dyn"));
    CUdeviceptr d_fp64 = 0;
    CHECK(cuMemAlloc(&d_fp64, 2048 * sizeof(double)));
    void *fp64_params[] = { &d_fp64 };
    CHECK(cuLaunchKernel(fp64_fn, 4, 2, 2, 8, 8, 2, 128 * sizeof(double), stream, fp64_params, NULL));
    CHECK(cuStreamSynchronize(stream));
    uint64_t fp64_bits[2048];
    CHECK(cuMemcpyDtoH(fp64_bits, d_fp64, sizeof(fp64_bits)));
    uint64_t fp64_digest = 14695981039346656037ULL;
    for (size_t i = 0; i < 2048; i++) {
        fp64_digest ^= fp64_bits[i];
        fp64_digest *= 1099511628211ULL;
    }
    CHECK(cuMemFree(d_fp64));
    CHECK(cuModuleUnload(fp64_mod));

    /* 1k: cuMemAllocPitch + cuMemsetD32Async */
    CUdeviceptr d_pitch = 0;
    size_t pitch = 0;
    CHECK(cuMemAllocPitch(&d_pitch, &pitch, 100, 16, 4));
    CHECK(cuMemsetD32Async(d_pitch, 0x13579BDFu, (pitch / 4) * 16, stream));
    CHECK(cuStreamSynchronize(stream));
    uint32_t pitch_w = 0;
    CHECK(cuMemcpyDtoH(&pitch_w, d_pitch + pitch * 15 + 96, sizeof(pitch_w)));
    int pitch_async_ok = (pitch >= 100 && (pitch % 256) == 0 && pitch_w == 0x13579BDFu);
    CHECK(cuMemFree(d_pitch));

    /* 1l: Multi-stream concurrent execution (3 streams launching SM70 kernels + async D2H) */
    CUstream ms[3] = {NULL, NULL, NULL};
    CUdeviceptr d_ms[3] = {0, 0, 0};
    uint32_t *h_ms[3] = {NULL, NULL, NULL};
    uint32_t ms_seeds[3] = {0x11111111u, 0x22222222u, 0x33333333u};
    uint32_t n64 = 64u;
    for (int s = 0; s < 3; s++) {
        CHECK(cuStreamCreate(&ms[s], 0));
        CHECK(cuMemAlloc(&d_ms[s], 64 * sizeof(uint32_t)));
        CHECK(cuMemAllocHost((void **)&h_ms[s], 64 * sizeof(uint32_t)));
        void *p[] = { &d_ms[s], &n64, &ms_seeds[s] };
        CHECK(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, ms[s], p, NULL));
        CHECK(cuMemcpyDtoHAsync(h_ms[s], d_ms[s], 64 * sizeof(uint32_t), ms[s]));
    }
    uint32_t multistream_digest = 2166136261u;
    for (int s = 0; s < 3; s++) {
        CHECK(cuStreamSynchronize(ms[s]));
        for (int i = 0; i < 64; i++) {
            multistream_digest ^= h_ms[s][i];
            multistream_digest *= 16777619u;
        }
        CHECK(cuMemFreeHost(h_ms[s]));
        CHECK(cuMemFree(d_ms[s]));
        CHECK(cuStreamDestroy(ms[s]));
    }

    /* 1m: CUDA Graph (create -> add 2 dependent kernel nodes -> instantiate -> launch 2x) */
    CUdeviceptr d_graph = 0;
    CHECK(cuMemAlloc(&d_graph, 64 * sizeof(uint32_t)));
    uint32_t g_seed1 = 0x44444444u, g_seed2 = 0x55555555u;
    void *gp1[] = { &d_graph, &n64, &g_seed1 };
    void *gp2[] = { &d_graph, &n64, &g_seed2 };
    CUDA_KERNEL_NODE_PARAMS_LOCAL kn1 = { fn, 1, 1, 1, 64, 1, 1, 0, gp1, NULL };
    CUDA_KERNEL_NODE_PARAMS_LOCAL kn2 = { fn, 1, 1, 1, 64, 1, 1, 0, gp2, NULL };
    CUgraph graph = NULL;
    CUgraphNode n1 = NULL, n2 = NULL;
    CUgraphExec gexec = NULL;
    CHECK(cuGraphCreate(&graph, 0));
    CHECK(cuGraphAddKernelNode(&n1, graph, NULL, 0, &kn1));
    CHECK(cuGraphAddKernelNode(&n2, graph, &n1, 1, &kn2));
    CHECK(cuGraphInstantiateWithFlags(&gexec, graph, 0));
    CHECK(cuGraphLaunch(gexec, stream));
    CHECK(cuGraphLaunch(gexec, stream));
    CHECK(cuStreamSynchronize(stream));
    uint32_t graph_out[64] = {0};
    CHECK(cuMemcpyDtoH(graph_out, d_graph, sizeof(graph_out)));
    uint32_t graph_digest = 2166136261u;
    for (int i = 0; i < 64; i++) {
        graph_digest ^= graph_out[i];
        graph_digest *= 16777619u;
    }
    CHECK(cuGraphExecDestroy(gexec));
    CHECK(cuGraphDestroy(graph));
    CHECK(cuMemFree(d_graph));

    /* 1n: Cooperative kernel launch (cuLaunchCooperativeKernel).
     * Skipped where CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH is 0 (pre-Pascal);
     * reported as "coop_skipped":true. */
    uint32_t coop_digest = 2166136261u;
    if (!coop_skipped) {
        CUdeviceptr d_coop = 0;
        CHECK(cuMemAlloc(&d_coop, 64 * sizeof(uint32_t)));
        uint32_t coop_seed = 0x66666666u;
        void *coop_p[] = { &d_coop, &n64, &coop_seed };
        CHECK(cuLaunchCooperativeKernel(fn, 1, 1, 1, 64, 1, 1, 0, stream, coop_p));
        CHECK(cuStreamSynchronize(stream));
        uint32_t coop_out[64] = {0};
        CHECK(cuMemcpyDtoH(coop_out, d_coop, sizeof(coop_out)));
        for (int i = 0; i < 64; i++) {
            coop_digest ^= coop_out[i];
            coop_digest *= 16777619u;
        }
        CHECK(cuMemFree(d_coop));
    }

    /* 1o: Volta SM70 Tensor Core WMMA (16x16x16 FP16->FP32) + Warp Shuffle (shfl.sync.bfly).
     * Skipped below sm_70 (no tensor cores); reported as "wmma_shfl_skipped":true. */
    int wmma_shfl_ok = 1;
    if (!wmma_skipped) {
        CUmodule wmma_mod = NULL;
        CUfunction wmma_fn = NULL;
        CHECK(cuModuleLoadData(&wmma_mod, PTX_WMMA_SHFL));
        CHECK(cuModuleGetFunction(&wmma_fn, wmma_mod, "wmma_shfl_test"));
        CUdeviceptr d_wmma = 0, d_shfl = 0;
        CHECK(cuMemAlloc(&d_wmma, 256 * sizeof(float)));
        CHECK(cuMemAlloc(&d_shfl, 32 * sizeof(uint32_t)));
        void *wmma_p[] = { &d_wmma, &d_shfl };
        CHECK(cuLaunchKernel(wmma_fn, 1, 1, 1, 32, 1, 1, 0, stream, wmma_p, NULL));
        CHECK(cuStreamSynchronize(stream));
        float wmma_out[256] = {0};
        uint32_t shfl_out[32] = {0};
        CHECK(cuMemcpyDtoH(wmma_out, d_wmma, sizeof(wmma_out)));
        CHECK(cuMemcpyDtoH(shfl_out, d_shfl, sizeof(shfl_out)));
        for (int i = 0; i < 256; i++) if (wmma_out[i] != 32.0f) wmma_shfl_ok = 0;
        for (int i = 0; i < 32; i++) if (shfl_out[i] != 528u) wmma_shfl_ok = 0;
        CHECK(cuMemFree(d_shfl));
        CHECK(cuMemFree(d_wmma));
        CHECK(cuModuleUnload(wmma_mod));
    }

    /* 1p: CUDA Stream Capture -> Graph Instantiate -> Launch */
    CUdeviceptr d_cap = 0;
    CHECK(cuMemAlloc(&d_cap, 64 * sizeof(uint32_t)));
    uint32_t cap_seed = 0x77777777u;
    void *cap_p[] = { &d_cap, &n64, &cap_seed };
    CUstream cap_s = NULL;
    CUgraph cap_g = NULL;
    CUgraphExec cap_e = NULL;
    CHECK(cuStreamCreate(&cap_s, 0));
    CHECK(cuStreamBeginCapture(cap_s, 0));
    CHECK(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, cap_s, cap_p, NULL));
    CHECK(cuStreamEndCapture(cap_s, &cap_g));
    CHECK(cuGraphInstantiateWithFlags(&cap_e, cap_g, 0));
    CHECK(cuGraphLaunch(cap_e, cap_s));
    CHECK(cuStreamSynchronize(cap_s));
    uint32_t cap_out[64] = {0};
    CHECK(cuMemcpyDtoH(cap_out, d_cap, sizeof(cap_out)));
    uint32_t cap_digest = 2166136261u;
    for (int i = 0; i < 64; i++) {
        cap_digest ^= cap_out[i];
        cap_digest *= 16777619u;
    }
    CHECK(cuGraphExecDestroy(cap_e));
    CHECK(cuGraphDestroy(cap_g));
    CHECK(cuStreamDestroy(cap_s));
    CHECK(cuMemFree(d_cap));

    /* 1q: Stream Priority Range + Occupancy API + CUDA Virtual Memory Management (VMM) */
    int prio_lo = 0, prio_hi = 0;
    CHECK(cuCtxGetStreamPriorityRange(&prio_lo, &prio_hi));
    CUstream prio_s = NULL;
    CHECK(cuStreamCreateWithPriority(&prio_s, 0, prio_hi));
    CHECK(cuStreamDestroy(prio_s));
    int occ_blocks = 0;
    CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ_blocks, fn, 64, 0));

    CUmemAllocationProp_local vmm_prop;
    memset(&vmm_prop, 0, sizeof(vmm_prop));
    vmm_prop.type = 1; /* CU_MEM_ALLOCATION_TYPE_PINNED */
    vmm_prop.location.type = 1; /* CU_MEM_LOCATION_TYPE_DEVICE */
    vmm_prop.location.id = dev;
    size_t vmm_gran = 0;
    CHECK(cuMemGetAllocationGranularity(&vmm_gran, &vmm_prop, 0));
    CUdeviceptr vmm_va = 0;
    CUmemGenericAllocationHandle_local vmm_h = 0;
    CHECK(cuMemAddressReserve(&vmm_va, vmm_gran, 0, 0, 0));
    CHECK(cuMemCreate(&vmm_h, vmm_gran, &vmm_prop, 0));
    CHECK(cuMemMap(vmm_va, vmm_gran, 0, vmm_h, 0));
    CUmemAccessDesc_local vmm_acc;
    memset(&vmm_acc, 0, sizeof(vmm_acc));
    vmm_acc.location.type = 1;
    vmm_acc.location.id = dev;
    vmm_acc.flags = 3; /* CU_MEM_ACCESS_FLAGS_PROT_READWRITE */
    CHECK(cuMemSetAccess(vmm_va, vmm_gran, &vmm_acc, 1));
    uint32_t vmm_seed = 0x88888888u;
    void *vmm_p[] = { &vmm_va, &n64, &vmm_seed };
    CHECK(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, stream, vmm_p, NULL));
    CHECK(cuStreamSynchronize(stream));
    uint32_t vmm_out[64] = {0};
    CHECK(cuMemcpyDtoH(vmm_out, vmm_va, sizeof(vmm_out)));
    uint32_t vmm_digest = 2166136261u;
    for (int i = 0; i < 64; i++) {
        vmm_digest ^= vmm_out[i];
        vmm_digest *= 16777619u;
    }
    CHECK(cuMemUnmap(vmm_va, vmm_gran));
    CHECK(cuMemRelease(vmm_h));
    CHECK(cuMemAddressFree(vmm_va, vmm_gran));

    /* 1r: Stream-Ordered Memory Allocator (cuMemAllocAsync / cuMemFreeAsync) */
    uint32_t async_pool_digest = 2166136261u;
    if (!mempool_skipped) {
        CUdeviceptr d_async_pool = 0;
        CHECK(cuMemAllocAsync(&d_async_pool, 64 * sizeof(uint32_t), stream));
        uint32_t async_pool_seed = 0x99999999u;
        void *ap_p[] = { &d_async_pool, &n64, &async_pool_seed };
        CHECK(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, stream, ap_p, NULL));
        uint32_t ap_out[64] = {0};
        CHECK(cuMemcpyDtoHAsync(ap_out, d_async_pool, sizeof(ap_out), stream));
        CHECK(cuMemFreeAsync(d_async_pool, stream));
        CHECK(cuStreamSynchronize(stream));
        for (int i = 0; i < 64; i++) {
            async_pool_digest ^= ap_out[i];
            async_pool_digest *= 16777619u;
        }
    }

    /* 1s & 1t: Real unmodified libcublas.so.11 SGEMM (256x256x256 FP32) +
     *          FP16->FP32 Tensor Core cublasGemmEx (128x128x128) +
     *          Strided Batched SGEMM (8x 64x64x64) */
    uint32_t cublas_sgemm_digest = 0;
    uint32_t cublas_tensor_digest = 0;
    uint32_t cublas_batched_digest = 0;
    int cublas_ok = 0;
    void *cublas = dlopen("libcublas.so.11", RTLD_NOW);
    if (!cublas) cublas = dlopen("libcublas.so.12", RTLD_NOW);
    if (!cublas) cublas = dlopen("libcublas.so.13", RTLD_NOW);
    if (cublas) {
        typedef void *cublasHandle_t;
        int (*cublasCreate)(cublasHandle_t *) = must_sym(cublas, "cublasCreate_v2");
        int (*cublasDestroy)(cublasHandle_t) = must_sym(cublas, "cublasDestroy_v2");
        int (*cublasSgemm)(cublasHandle_t, int, int, int, int, int,
                           const float *, const float *, int,
                           const float *, int, const float *, float *, int) = must_sym(cublas, "cublasSgemm_v2");
        int (*cublasGemmEx)(cublasHandle_t, int, int, int, int, int,
                            const void *, const void *, int, int,
                            const void *, int, int, const void *,
                            void *, int, int, int, int) = must_sym(cublas, "cublasGemmEx");
        int (*cublasSgemmStridedBatched)(cublasHandle_t, int, int, int, int, int,
                                         const float *, const float *, int, long long,
                                         const float *, int, long long, const float *,
                                         float *, int, long long, int) = must_sym(cublas, "cublasSgemmStridedBatched");
        cublasHandle_t bh = NULL;
        CHECK(cublasCreate(&bh));
        const int M = 256;
        size_t mat_bytes = (size_t)M * M * sizeof(float);
        float *hA = must_malloc(mat_bytes), *hB = must_malloc(mat_bytes), *hC = must_calloc((size_t)M * M, sizeof(float));
        for (int i = 0; i < M * M; i++) {
            hA[i] = (float)((i % 17) - 8) * 0.25f;
            hB[i] = (float)(((i * 3) % 13) - 6) * 0.25f;
        }
        CUdeviceptr dA = 0, dB = 0, dC = 0;
        CHECK(cuMemAlloc(&dA, mat_bytes));
        CHECK(cuMemAlloc(&dB, mat_bytes));
        CHECK(cuMemAlloc(&dC, mat_bytes));
        CHECK(cuMemcpyHtoD(dA, hA, mat_bytes));
        CHECK(cuMemcpyHtoD(dB, hB, mat_bytes));
        CHECK(cuMemsetD32(dC, 0, M * M));
        float alpha = 1.0f, beta = 0.0f;
        CHECK(cublasSgemm(bh, 0, 0, M, M, M, &alpha,
                          (const float *)(uintptr_t)dA, M,
                          (const float *)(uintptr_t)dB, M,
                          &beta, (float *)(uintptr_t)dC, M));
        CHECK(cuMemcpyDtoH(hC, dC, mat_bytes));
        cublas_sgemm_digest = 2166136261u;
        for (int i = 0; i < M * M; i++) {
            uint32_t bits = 0;
            memcpy(&bits, &hC[i], 4);
            cublas_sgemm_digest ^= bits;
            cublas_sgemm_digest *= 16777619u;
        }
        /* Spot-check C[0,0] = sum_k A[0,k]*B[k,0] (column-major) */
        double ref00 = 0.0;
        for (int k = 0; k < M; k++) ref00 += (double)hA[k * M] * (double)hB[k];
        int sgemm_ok = (hC[0] == (float)ref00);
        CHECK(cuMemFree(dC));
        CHECK(cuMemFree(dB));
        CHECK(cuMemFree(dA));
        free(hC); free(hB); free(hA);

        /* 1t-a: FP16->FP32 Tensor Core cublasGemmEx (128x128x128, all 1.0h -> all 128.0f) */
        const int TM = 128;
        size_t h16_bytes = (size_t)TM * TM * sizeof(uint16_t);
        size_t f32_bytes = (size_t)TM * TM * sizeof(float);
        uint16_t *h16 = must_malloc(h16_bytes);
        float *hTC = must_calloc((size_t)TM * TM, sizeof(float));
        for (int i = 0; i < TM * TM; i++) h16[i] = 0x3c00u; /* IEEE 754 binary16 1.0 */
        CUdeviceptr dTA = 0, dTB = 0, dTC = 0;
        CHECK(cuMemAlloc(&dTA, h16_bytes));
        CHECK(cuMemAlloc(&dTB, h16_bytes));
        CHECK(cuMemAlloc(&dTC, f32_bytes));
        CHECK(cuMemcpyHtoD(dTA, h16, h16_bytes));
        CHECK(cuMemcpyHtoD(dTB, h16, h16_bytes));
        CHECK(cuMemsetD32(dTC, 0, TM * TM));
        /* CUDA_R_16F=2, CUDA_R_32F=0, CUBLAS_GEMM_DEFAULT_TENSOR_OP=99 */
        CHECK(cublasGemmEx(bh, 0, 0, TM, TM, TM, &alpha,
                           (const void *)(uintptr_t)dTA, 2, TM,
                           (const void *)(uintptr_t)dTB, 2, TM,
                           &beta, (void *)(uintptr_t)dTC, 0, TM,
                           0, 99));
        CHECK(cuMemcpyDtoH(hTC, dTC, f32_bytes));
        cublas_tensor_digest = 2166136261u;
        int tensor_ok = 1;
        for (int i = 0; i < TM * TM; i++) {
            if (hTC[i] != 128.0f) tensor_ok = 0;
            uint32_t bits = 0;
            memcpy(&bits, &hTC[i], 4);
            cublas_tensor_digest ^= bits;
            cublas_tensor_digest *= 16777619u;
        }
        CHECK(cuMemFree(dTC));
        CHECK(cuMemFree(dTB));
        CHECK(cuMemFree(dTA));
        free(hTC); free(h16);

        /* 1t-b: Strided Batched SGEMM (batch=8, 64x64x64) */
        const int BM = 64, BATCH = 8;
        size_t b_elems = (size_t)BATCH * BM * BM;
        size_t b_bytes = b_elems * sizeof(float);
        float *hbA = must_malloc(b_bytes), *hbB = must_malloc(b_bytes), *hbC = must_calloc(b_elems, sizeof(float));
        for (size_t i = 0; i < b_elems; i++) {
            hbA[i] = 1.0f;
            hbB[i] = (float)((i / (BM * BM)) + 1);
        }
        CUdeviceptr dbA = 0, dbB = 0, dbC = 0;
        CHECK(cuMemAlloc(&dbA, b_bytes));
        CHECK(cuMemAlloc(&dbB, b_bytes));
        CHECK(cuMemAlloc(&dbC, b_bytes));
        CHECK(cuMemcpyHtoD(dbA, hbA, b_bytes));
        CHECK(cuMemcpyHtoD(dbB, hbB, b_bytes));
        CHECK(cuMemsetD32(dbC, 0, b_elems));
        long long stride = (long long)BM * BM;
        CHECK(cublasSgemmStridedBatched(bh, 0, 0, BM, BM, BM, &alpha,
                                        (const float *)(uintptr_t)dbA, BM, stride,
                                        (const float *)(uintptr_t)dbB, BM, stride,
                                        &beta, (float *)(uintptr_t)dbC, BM, stride, BATCH));
        CHECK(cuMemcpyDtoH(hbC, dbC, b_bytes));
        cublas_batched_digest = 2166136261u;
        int batched_ok = 1;
        for (int b = 0; b < BATCH; b++) {
            float exp_v = (float)(BM * (b + 1));
            for (int i = 0; i < BM * BM; i++) {
                float v = hbC[b * BM * BM + i];
                if (v != exp_v) batched_ok = 0;
                uint32_t bits = 0;
                memcpy(&bits, &v, 4);
                cublas_batched_digest ^= bits;
                cublas_batched_digest *= 16777619u;
            }
        }
        CHECK(cuMemFree(dbC));
        CHECK(cuMemFree(dbB));
        CHECK(cuMemFree(dbA));
        free(hbC); free(hbB); free(hbA);

        cublas_ok = (sgemm_ok && tensor_ok && batched_ok);
        CHECK(cublasDestroy(bh));
    }

    /* 1u: Real unmodified libcufft.so.10 (1024-pt 1D + 64x64 2D C2C forward + inverse round-trip) */
    uint32_t cufft_digest = 0;
    uint32_t cufft2d_digest = 0;
    int cufft_ok = 0;
    int cufft2d_ok = 0;
    void *cufft = dlopen("libcufft.so.10", RTLD_NOW);
    if (!cufft) cufft = dlopen("libcufft.so.11", RTLD_NOW);
    if (!cufft) cufft = dlopen("libcufft.so.12", RTLD_NOW);
    if (cufft) {
        typedef int cufftHandle;
        int (*cufftPlan1d)(cufftHandle *, int, int, int) = must_sym(cufft, "cufftPlan1d");
        int (*cufftPlan2d)(cufftHandle *, int, int, int) = must_sym(cufft, "cufftPlan2d");
        int (*cufftExecC2C)(cufftHandle, void *, void *, int) = must_sym(cufft, "cufftExecC2C");
        int (*cufftDestroy)(cufftHandle) = must_sym(cufft, "cufftDestroy");
        const int FN = 1024;
        size_t fbytes = (size_t)FN * 2 * sizeof(float);
        float *h_in = must_malloc(fbytes), *h_fwd = must_calloc((size_t)FN * 2, sizeof(float)), *h_inv = must_calloc((size_t)FN * 2, sizeof(float));
        for (int i = 0; i < FN; i++) {
            h_in[2 * i]     = (float)((i % 16) - 8) * 0.25f;
            h_in[2 * i + 1] = (float)(((i * 5) % 11) - 5) * 0.25f;
        }
        CUdeviceptr d_fft = 0;
        CHECK(cuMemAlloc(&d_fft, fbytes));
        CHECK(cuMemcpyHtoD(d_fft, h_in, fbytes));
        cufftHandle plan = 0;
        CHECK(cufftPlan1d(&plan, FN, 0x29 /* CUFFT_C2C */, 1));
        CHECK(cufftExecC2C(plan, (void *)(uintptr_t)d_fft, (void *)(uintptr_t)d_fft, -1 /* CUFFT_FORWARD */));
        CHECK(cuMemcpyDtoH(h_fwd, d_fft, fbytes));
        cufft_digest = 2166136261u;
        for (int i = 0; i < FN * 2; i++) {
            uint32_t bits = 0;
            memcpy(&bits, &h_fwd[i], 4);
            cufft_digest ^= bits;
            cufft_digest *= 16777619u;
        }
        CHECK(cufftExecC2C(plan, (void *)(uintptr_t)d_fft, (void *)(uintptr_t)d_fft, 1 /* CUFFT_INVERSE */));
        CHECK(cuMemcpyDtoH(h_inv, d_fft, fbytes));
        int rt_ok = 1;
        for (int i = 0; i < FN * 2; i++) {
            float diff = (h_inv[i] / (float)FN) - h_in[i];
            if (diff < 0.0f) diff = -diff;
            if (!(diff < 1e-3f)) rt_ok = 0;
        }
        cufft_ok = rt_ok;
        CHECK(cufftDestroy(plan));
        CHECK(cuCtxSetCurrent(ctx));
        CHECK(cuMemFree(d_fft));
        free(h_inv); free(h_fwd); free(h_in);

        /* 2D 64x64 C2C FFT forward + inverse round-trip */
        const int NX = 64, NY = 64, N2 = NX * NY;
        size_t f2bytes = (size_t)N2 * 2 * sizeof(float);
        float *h2_in = must_malloc(f2bytes), *h2_fwd = must_calloc((size_t)N2 * 2, sizeof(float)), *h2_inv = must_calloc((size_t)N2 * 2, sizeof(float));
        for (int i = 0; i < N2; i++) {
            h2_in[2 * i]     = (float)((i % 13) - 6) * 0.25f;
            h2_in[2 * i + 1] = (float)(((i * 7) % 9) - 4) * 0.25f;
        }
        CUdeviceptr d_fft2 = 0;
        CHECK(cuMemAlloc(&d_fft2, f2bytes));
        CHECK(cuMemcpyHtoD(d_fft2, h2_in, f2bytes));
        cufftHandle plan2 = 0;
        CHECK(cufftPlan2d(&plan2, NX, NY, 0x29 /* CUFFT_C2C */));
        CHECK(cufftExecC2C(plan2, (void *)(uintptr_t)d_fft2, (void *)(uintptr_t)d_fft2, -1));
        CHECK(cuMemcpyDtoH(h2_fwd, d_fft2, f2bytes));
        cufft2d_digest = 2166136261u;
        for (int i = 0; i < N2 * 2; i++) {
            uint32_t bits = 0;
            memcpy(&bits, &h2_fwd[i], 4);
            cufft2d_digest ^= bits;
            cufft2d_digest *= 16777619u;
        }
        CHECK(cufftExecC2C(plan2, (void *)(uintptr_t)d_fft2, (void *)(uintptr_t)d_fft2, 1));
        CHECK(cuMemcpyDtoH(h2_inv, d_fft2, f2bytes));
        int rt2_ok = 1;
        for (int i = 0; i < N2 * 2; i++) {
            float diff = (h2_inv[i] / (float)N2) - h2_in[i];
            if (diff < 0.0f) diff = -diff;
            if (!(diff < 1e-2f)) rt2_ok = 0;
        }
        cufft2d_ok = rt2_ok;
        CHECK(cufftDestroy(plan2));
        CHECK(cuCtxSetCurrent(ctx));
        CHECK(cuMemFree(d_fft2));
        free(h2_inv); free(h2_fwd); free(h2_in);
    }

    /* 1v: Real unmodified libcurand.so.10 (4096-float Philox4x32-10 uniform PRNG) */
    uint32_t curand_digest = 0;
    int curand_ok = 0;
    void *curand = dlopen("libcurand.so.10", RTLD_NOW);
    if (curand) {
        typedef void *curandGenerator_t;
        int (*curandCreateGenerator)(curandGenerator_t *, int) = must_sym(curand, "curandCreateGenerator");
        int (*curandSetSeed)(curandGenerator_t, unsigned long long) = must_sym(curand, "curandSetPseudoRandomGeneratorSeed");
        int (*curandGenerateUniform)(curandGenerator_t, float *, size_t) = must_sym(curand, "curandGenerateUniform");
        int (*curandDestroyGenerator)(curandGenerator_t) = must_sym(curand, "curandDestroyGenerator");
        const size_t RN = 4096;
        size_t rbytes = RN * sizeof(float);
        float *h_rng = must_calloc(RN, sizeof(float));
        CUdeviceptr d_rng = 0;
        CHECK(cuMemAlloc(&d_rng, rbytes));
        curandGenerator_t gen = NULL;
        CHECK(curandCreateGenerator(&gen, 161 /* CURAND_RNG_PSEUDO_PHILOX4_32_10 */));
        CHECK(curandSetSeed(gen, 0x58017804ULL));
        CHECK(curandGenerateUniform(gen, (float *)(uintptr_t)d_rng, RN));
        CHECK(cuMemcpyDtoH(h_rng, d_rng, rbytes));
        curand_digest = 2166136261u;
        int range_ok = 1;
        double sum = 0.0;
        for (size_t i = 0; i < RN; i++) {
            float v = h_rng[i];
            if (!(v > 0.0f && v <= 1.0f)) range_ok = 0;
            sum += (double)v;
            uint32_t bits = 0;
            memcpy(&bits, &v, 4);
            curand_digest ^= bits;
            curand_digest *= 16777619u;
        }
        double mean = sum / (double)RN;
        curand_ok = (range_ok && mean > 0.45 && mean < 0.55);
        CHECK(curandDestroyGenerator(gen));
        CHECK(cuCtxSetCurrent(ctx));
        CHECK(cuMemFree(d_rng));
        free(h_rng);
    }

    /* 1w: Real unmodified libcublasLt.so.11 (128x128x128 FP32 cublasLtMatmul) */
    uint32_t cublaslt_digest = 0;
    int cublaslt_ok = 0;
    void *cublaslt = dlopen("libcublasLt.so.11", RTLD_NOW);
    if (!cublaslt) cublaslt = dlopen("libcublasLt.so.12", RTLD_NOW);
    if (!cublaslt) cublaslt = dlopen("libcublasLt.so.13", RTLD_NOW);
    if (cublaslt) {
        typedef void *cublasLtHandle_t;
        typedef void *cublasLtMatmulDesc_t;
        typedef void *cublasLtMatrixLayout_t;
        int (*ltCreate)(cublasLtHandle_t *) = must_sym(cublaslt, "cublasLtCreate");
        int (*ltDestroy)(cublasLtHandle_t) = must_sym(cublaslt, "cublasLtDestroy");
        int (*ltDescCreate)(cublasLtMatmulDesc_t *, int, int) = must_sym(cublaslt, "cublasLtMatmulDescCreate");
        int (*ltDescDestroy)(cublasLtMatmulDesc_t) = must_sym(cublaslt, "cublasLtMatmulDescDestroy");
        int (*ltLayoutCreate)(cublasLtMatrixLayout_t *, int, uint64_t, uint64_t, int64_t) = must_sym(cublaslt, "cublasLtMatrixLayoutCreate");
        int (*ltLayoutDestroy)(cublasLtMatrixLayout_t) = must_sym(cublaslt, "cublasLtMatrixLayoutDestroy");
        int (*ltMatmul)(cublasLtHandle_t, cublasLtMatmulDesc_t,
                        const void *, const void *, cublasLtMatrixLayout_t,
                        const void *, cublasLtMatrixLayout_t,
                        const void *, const void *, cublasLtMatrixLayout_t,
                        void *, cublasLtMatrixLayout_t,
                        const void *, void *, size_t, CUstream) = must_sym(cublaslt, "cublasLtMatmul");
        const int LM = 128;
        size_t lbytes = (size_t)LM * LM * sizeof(float);
        float *hlA = must_malloc(lbytes), *hlB = must_malloc(lbytes), *hlC = must_calloc((size_t)LM * LM, sizeof(float));
        for (int i = 0; i < LM * LM; i++) {
            hlA[i] = 1.0f;
            hlB[i] = 2.0f;
        }
        CUdeviceptr dlA = 0, dlB = 0, dlC = 0;
        CHECK(cuMemAlloc(&dlA, lbytes));
        CHECK(cuMemAlloc(&dlB, lbytes));
        CHECK(cuMemAlloc(&dlC, lbytes));
        CHECK(cuMemcpyHtoD(dlA, hlA, lbytes));
        CHECK(cuMemcpyHtoD(dlB, hlB, lbytes));
        CHECK(cuMemsetD32(dlC, 0, LM * LM));
        cublasLtHandle_t lth = NULL;
        cublasLtMatmulDesc_t desc = NULL;
        cublasLtMatrixLayout_t layA = NULL, layB = NULL, layC = NULL;
        CHECK(ltCreate(&lth));
        CHECK(ltDescCreate(&desc, 68 /* CUBLAS_COMPUTE_32F */, 0 /* CUDA_R_32F */));
        CHECK(ltLayoutCreate(&layA, 0, LM, LM, LM));
        CHECK(ltLayoutCreate(&layB, 0, LM, LM, LM));
        CHECK(ltLayoutCreate(&layC, 0, LM, LM, LM));
        float lalpha = 1.0f, lbeta = 0.0f;
        CHECK(ltMatmul(lth, desc, &lalpha,
                       (const void *)(uintptr_t)dlA, layA,
                       (const void *)(uintptr_t)dlB, layB,
                       &lbeta, (const void *)(uintptr_t)dlC, layC,
                       (void *)(uintptr_t)dlC, layC,
                       NULL, NULL, 0, NULL));
        CHECK(cuMemcpyDtoH(hlC, dlC, lbytes));
        cublaslt_digest = 2166136261u;
        int lt_ok = 1;
        for (int i = 0; i < LM * LM; i++) {
            if (hlC[i] != 256.0f) lt_ok = 0;
            uint32_t bits = 0;
            memcpy(&bits, &hlC[i], 4);
            cublaslt_digest ^= bits;
            cublaslt_digest *= 16777619u;
        }
        cublaslt_ok = lt_ok;
        CHECK(ltLayoutDestroy(layC));
        CHECK(ltLayoutDestroy(layB));
        CHECK(ltLayoutDestroy(layA));
        CHECK(ltDescDestroy(desc));
        CHECK(ltDestroy(lth));
        CHECK(cuCtxSetCurrent(ctx));
        CHECK(cuMemFree(dlC));
        CHECK(cuMemFree(dlB));
        CHECK(cuMemFree(dlA));
        free(hlC); free(hlB); free(hlA);
    }

    /* 1i: Context stack (cuCtxPopCurrent / cuCtxGetCurrent / cuCtxPushCurrent) + UUID + Pointer + EventQuery + Error-code parity */
    unsigned char uuid_bytes[16];
    memset(uuid_bytes, 0, sizeof(uuid_bytes));
    CHECK(cuDeviceGetUuid(uuid_bytes, dev));
    char uuid_hex[33];
    for (int i = 0; i < 16; i++)
        snprintf(uuid_hex + i * 2, sizeof(uuid_hex) - (size_t)(i * 2), "%02x", uuid_bytes[i]);
    uuid_hex[32] = '\0';

    unsigned int ptr_mem_type = 0;
    CUdeviceptr ptr_dev_addr = 0;
    CHECK(cuPointerGetAttribute(&ptr_mem_type, 2 /* CU_POINTER_ATTRIBUTE_MEMORY_TYPE */, d_buf));
    CHECK(cuPointerGetAttribute(&ptr_dev_addr, 3 /* CU_POINTER_ATTRIBUTE_DEVICE_POINTER */, d_buf));
    int ptr_attr_ok = (ptr_mem_type == 2 /* CU_MEMORYTYPE_DEVICE */ && ptr_dev_addr == d_buf);

    CHECK(cuEventRecord(ev, stream));
    CHECK(cuStreamSynchronize(stream));
    int event_query_ok = (cuEventQuery(ev) == 0);

    /* 1x (v14): cuLaunchHostFunc + cuMemHostRegister + cuMemGetAddressRange + cuCtxGetLimit/cuFuncGetAttribute + cuMemAllocManaged */
    uint32_t host_cb_val = 0;
    CHECK(cuLaunchHostFunc(stream, host_func_cb, &host_cb_val));
    CHECK(cuStreamSynchronize(stream));
    int host_func_ok = (host_cb_val == 0x5A5A1234u);

    int host_reg_ok = 0;
    {
        void *reg_src = NULL, *reg_dst = NULL;
        if (posix_memalign(&reg_src, 4096, 8192) == 0 && posix_memalign(&reg_dst, 4096, 8192) == 0) {
            uint32_t *s32 = (uint32_t *)reg_src;
            uint32_t *d32 = (uint32_t *)reg_dst;
            for (size_t i = 0; i < 2048; i++) { s32[i] = 0xA5000000u ^ (uint32_t)(i * 131u); d32[i] = 0; }
            CHECK(cuMemHostRegister(reg_src, 8192, 0));
            CHECK(cuMemHostRegister(reg_dst, 8192, 0));
            CUdeviceptr d_reg = 0;
            CHECK(cuMemAlloc(&d_reg, 8192));
            CHECK(cuMemcpyHtoDAsync(d_reg, reg_src, 8192, stream));
            CHECK(cuMemcpyDtoHAsync(reg_dst, d_reg, 8192, stream));
            CHECK(cuStreamSynchronize(stream));
            host_reg_ok = (memcmp(reg_src, reg_dst, 8192) == 0);
            CHECK(cuMemFree(d_reg));
            CHECK(cuMemHostUnregister(reg_dst));
            CHECK(cuMemHostUnregister(reg_src));
        }
        free(reg_dst); free(reg_src);
    }

    CUdeviceptr ar_base = 0;
    size_t ar_size = 0;
    CHECK(cuMemGetAddressRange(&ar_base, &ar_size, d_buf + 128));
    int addr_range_ok = (ar_base == d_buf && ar_size >= 4096);

    size_t lim_printf = 0, lim_malloc = 0, lim_malloc_after = 0;
    CHECK(cuCtxGetLimit(&lim_printf, 1 /* CU_LIMIT_PRINTF_FIFO_SIZE */));
    CHECK(cuCtxGetLimit(&lim_malloc, 2 /* CU_LIMIT_MALLOC_HEAP_SIZE */));
    CHECK(cuCtxSetLimit(2, 16u * 1024u * 1024u));
    CHECK(cuCtxGetLimit(&lim_malloc_after, 2));
    int fn_max_threads = 0, fn_num_regs = 0;
    CHECK(cuFuncGetAttribute(&fn_max_threads, 0 /* CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK */, fn));
    CHECK(cuFuncGetAttribute(&fn_num_regs, 4 /* CU_FUNC_ATTRIBUTE_NUM_REGS */, fn));
    int ctx_func_attr_ok = (lim_printf > 0 && lim_malloc > 0 && lim_malloc_after >= 16u * 1024u * 1024u &&
                            fn_max_threads > 0 && fn_num_regs > 0);

    int uvm_managed_ok = 0;
    uint32_t uvm_managed_digest = 0;
    {
        CUdeviceptr d_uvm = 0;
        CUresult ur = cuMemAllocManaged(&d_uvm, 65536, 1 /* CU_MEM_ATTACH_GLOBAL */);
        if (ur == 0 && d_uvm != 0) {
            CUmodule mod_uvm = NULL;
            CUfunction fn_uvm = NULL;
            CHECK(cuModuleLoadData(&mod_uvm, ptx_shmem_atomic));
            CHECK(cuModuleGetFunction(&fn_uvm, mod_uvm, "shmem_atomic_sum"));
            uint32_t *uptr = (uint32_t *)(uintptr_t)d_uvm;
            for (size_t i = 0; i < 65; i++) uptr[i] = 0;
            uint32_t uvm_scale = 7u;
            void *uvm_params[2] = { &d_uvm, &uvm_scale };
            CHECK(cuLaunchKernel(fn_uvm, 64, 1, 1, 256, 1, 1, 0, NULL, uvm_params, NULL));
            CHECK(cuCtxSynchronize());
            CHECK(cuModuleUnload(mod_uvm));
            uvm_managed_digest = 2166136261u;
            for (size_t i = 0; i < 65; i++) {
                uvm_managed_digest ^= uptr[i];
                uvm_managed_digest *= 16777619u;
            }
            /* Expected total: 64 blocks * 256 threads * (avg tid 127.5 + avg cta 31.5 + 7) = 16384 * 166 = 2719744 */
            uvm_managed_ok = (uptr[0] == 2719744u);
            if (concurrent_managed) {
                CHECK(cuMemAdvise(d_uvm, 65536, 3 /* CU_MEM_ADVISE_SET_PREFERRED_LOCATION */, dev));
                CHECK(cuMemAdvise(d_uvm, 65536, 5 /* CU_MEM_ADVISE_SET_ACCESSED_BY */, dev));
                CHECK(cuMemPrefetchAsync(d_uvm, 65536, dev, stream));
                CHECK(cuStreamSynchronize(stream));
            }
            CHECK(cuMemFree(d_uvm));
        } else {
            fprintf(stderr, "uvm_managed_alloc_status=%d\n", ur);
        }
    }

    /* 1y (v15): cuModuleGetGlobal_v2 + 2D CUDA Array & Texture Object (tex.2d.v4.f32.f32) */
    int global_sym_ok = 0;
    uint32_t global_sym_digest = 0;
    int tex2d_ok = 0;
    uint32_t tex2d_digest = 0;
    int surf3d_ok = 0;
    uint32_t surf3d_digest = 0;
    {
        CUmodule mod_gt = NULL;
        CUfunction fn_glob = NULL, fn_tex = NULL;
        CHECK(cuModuleLoadData(&mod_gt, ptx_global_and_tex));
        CHECK(cuModuleGetFunction(&fn_glob, mod_gt, "add_global_bias"));
        CHECK(cuModuleGetFunction(&fn_tex, mod_gt, "sample_tex2d"));

        CUdeviceptr g_ptr = 0;
        size_t g_bytes = 0;
        CHECK(cuModuleGetGlobal(&g_ptr, &g_bytes, mod_gt, "g_bias"));
        uint32_t bias = 0x12340000u;
        CHECK(cuMemcpyHtoD(g_ptr, &bias, sizeof(bias)));
        CUdeviceptr d_gout = 0;
        CHECK(cuMemAlloc(&d_gout, 64 * sizeof(uint32_t)));
        void *g_params[1] = { &d_gout };
        CHECK(cuLaunchKernel(fn_glob, 1, 1, 1, 64, 1, 1, 0, NULL, g_params, NULL));
        uint32_t h_gout[64] = {0};
        CHECK(cuMemcpyDtoH(h_gout, d_gout, sizeof(h_gout)));
        global_sym_digest = 2166136261u;
        global_sym_ok = (g_bytes == 4);
        for (uint32_t i = 0; i < 64; i++) {
            if (h_gout[i] != (bias + i)) global_sym_ok = 0;
            global_sym_digest ^= h_gout[i];
            global_sym_digest *= 16777619u;
        }
        CHECK(cuMemFree(d_gout));

        /* 16x16 FP32 2D CUDA array + texture object */
        CUDA_ARRAY_DESCRIPTOR_LOCAL adesc;
        memset(&adesc, 0, sizeof(adesc));
        adesc.Width = 16; adesc.Height = 16;
        adesc.Format = 0x20 /* CU_AD_FORMAT_FLOAT */;
        adesc.NumChannels = 1;
        CUarray arr = NULL;
        CUresult ar = cuArrayCreate(&arr, &adesc);
        if (ar == 0 && arr != NULL) {
            float h_tex_in[256], h_tex_out[256];
            for (int i = 0; i < 256; i++) { h_tex_in[i] = (float)(i + 1) * 0.5f; h_tex_out[i] = 0.0f; }
            CUDA_MEMCPY2D_LOCAL cp;
            memset(&cp, 0, sizeof(cp));
            cp.srcMemoryType = 1 /* HOST */; cp.srcHost = h_tex_in; cp.srcPitch = 16 * sizeof(float);
            cp.dstMemoryType = 3 /* ARRAY */; cp.dstArray = arr;
            cp.WidthInBytes = 16 * sizeof(float); cp.Height = 16;
            CHECK(cuMemcpy2D(&cp));

            CUDA_RESOURCE_DESC_LOCAL rdesc;
            memset(&rdesc, 0, sizeof(rdesc));
            rdesc.resType = 0 /* CU_RESOURCE_TYPE_ARRAY */;
            rdesc.res.array.hArray = arr;
            CUDA_TEXTURE_DESC_LOCAL tdesc;
            memset(&tdesc, 0, sizeof(tdesc));
            tdesc.addressMode[0] = 1 /* CLAMP */; tdesc.addressMode[1] = 1; tdesc.addressMode[2] = 1;
            tdesc.filterMode = 0 /* POINT */;
            CUtexObject tex = 0;
            CHECK(cuTexObjectCreate(&tex, &rdesc, &tdesc, NULL));
            CUdeviceptr d_tout = 0;
            CHECK(cuMemAlloc(&d_tout, sizeof(h_tex_out)));
            void *t_params[2] = { &tex, &d_tout };
            CHECK(cuLaunchKernel(fn_tex, 1, 1, 1, 16, 16, 1, 0, NULL, t_params, NULL));
            CHECK(cuMemcpyDtoH(h_tex_out, d_tout, sizeof(h_tex_out)));
            tex2d_digest = 2166136261u;
            tex2d_ok = 1;
            for (int i = 0; i < 256; i++) {
                if (h_tex_out[i] != h_tex_in[i]) tex2d_ok = 0;
                uint32_t bits = 0; memcpy(&bits, &h_tex_out[i], 4);
                tex2d_digest ^= bits; tex2d_digest *= 16777619u;
            }
            CHECK(cuMemFree(d_tout));
            CHECK(cuTexObjectDestroy(tex));
            CHECK(cuArrayDestroy(arr));
        } else {
            fprintf(stderr, "cuArrayCreate_status=%d\n", ar);
        }

        /* 1z (v16): 8x8x4 3D CUDA Array + Surface Object (sust.b.3d + suld.b.3d) */
        CUfunction fn_surf = NULL;
        CHECK(cuModuleGetFunction(&fn_surf, mod_gt, "rw_surf3d"));
        CUDA_ARRAY3D_DESCRIPTOR_LOCAL a3desc;
        memset(&a3desc, 0, sizeof(a3desc));
        a3desc.Width = 8; a3desc.Height = 8; a3desc.Depth = 4;
        a3desc.Format = 0x03 /* CU_AD_FORMAT_UNSIGNED_INT32 */;
        a3desc.NumChannels = 1;
        a3desc.Flags = 2 /* CUDA_ARRAY3D_SURFACE_LDST */;
        CUarray arr3 = NULL;
        CUresult a3r = cuArray3DCreate(&arr3, &a3desc);
        if (a3r == 0 && arr3 != NULL) {
            CUDA_RESOURCE_DESC_LOCAL srdesc;
            memset(&srdesc, 0, sizeof(srdesc));
            srdesc.resType = 0 /* CU_RESOURCE_TYPE_ARRAY */;
            srdesc.res.array.hArray = arr3;
            CUsurfObject surf = 0;
            CHECK(cuSurfObjectCreate(&surf, &srdesc));
            CUdeviceptr d_sout = 0;
            uint32_t h_sout[256] = {0};
            CHECK(cuMemAlloc(&d_sout, sizeof(h_sout)));
            void *s_params[2] = { &surf, &d_sout };
            CHECK(cuLaunchKernel(fn_surf, 1, 1, 1, 8, 8, 4, 0, NULL, s_params, NULL));
            CHECK(cuMemcpyDtoH(h_sout, d_sout, sizeof(h_sout)));
            surf3d_digest = 2166136261u;
            surf3d_ok = 1;
            for (uint32_t i = 0; i < 256; i++) {
                if (h_sout[i] != (i + 100u)) surf3d_ok = 0;
                surf3d_digest ^= h_sout[i];
                surf3d_digest *= 16777619u;
            }
            CHECK(cuMemFree(d_sout));
            CHECK(cuSurfObjectDestroy(surf));
            CHECK(cuArrayDestroy(arr3));
        } else {
            fprintf(stderr, "cuArray3DCreate_status=%d\n", a3r);
        }
        CHECK(cuModuleUnload(mod_gt));
    }

    /* 1aa (v16): Stream Memory Operations (cuStreamWriteValue32 + cuStreamWaitValue32) */
    int stream_memop_ok = 0;
    {
        CUstream s_wr = NULL, s_rd = NULL;
        CHECK(cuStreamCreate(&s_wr, 0));
        CHECK(cuStreamCreate(&s_rd, 0));
        CUdeviceptr d_sem = 0;
        CHECK(cuMemAlloc(&d_sem, 4096));
        CHECK(cuMemsetD32(d_sem, 0, 1024));
        CHECK(cuStreamWriteValue32(s_wr, d_sem, 0xCAFE1234u, 0));
        CHECK(cuStreamWaitValue32(s_rd, d_sem, 0xCAFE1234u, 2 /* CU_STREAM_WAIT_VALUE_EQ */));
        CHECK(cuStreamSynchronize(s_rd));
        CHECK(cuStreamSynchronize(s_wr));
        uint32_t sv = 0;
        CHECK(cuMemcpyDtoH(&sv, d_sem, sizeof(sv)));
        stream_memop_ok = (sv == 0xCAFE1234u);
        CHECK(cuMemFree(d_sem));
        CHECK(cuStreamDestroy(s_rd));
        CHECK(cuStreamDestroy(s_wr));
    }

    /* 1ab (v17): CUDA Graph MemsetNode -> MemcpyNode (D2D) -> MemcpyNode (D2H) */
    int graph_mem_ok = 0;
    uint32_t graph_mem_digest = 0;
    {
        CUdeviceptr d_ga = 0, d_gb = 0;
        uint32_t h_gout[256] = {0};
        CHECK(cuMemAlloc(&d_ga, 1024));
        CHECK(cuMemAlloc(&d_gb, 1024));
        CUgraph gm = NULL;
        CUgraphNode n_set = NULL, n_d2d = NULL, n_d2h = NULL;
        CHECK(cuGraphCreate(&gm, 0));
        CUDA_MEMSET_NODE_PARAMS_LOCAL mp;
        memset(&mp, 0, sizeof(mp));
        mp.dst = d_ga; mp.value = 0x11223344u; mp.elementSize = 4; mp.width = 256; mp.height = 1;
        CHECK(cuGraphAddMemsetNode(&n_set, gm, NULL, 0, &mp, ctx));
        CUDA_MEMCPY3D_LOCAL cp1, cp2;
        memset(&cp1, 0, sizeof(cp1));
        cp1.srcMemoryType = 2; cp1.srcDevice = d_ga;
        cp1.dstMemoryType = 2; cp1.dstDevice = d_gb;
        cp1.WidthInBytes = 1024; cp1.Height = 1; cp1.Depth = 1;
        CHECK(cuGraphAddMemcpyNode(&n_d2d, gm, &n_set, 1, &cp1, ctx));
        memset(&cp2, 0, sizeof(cp2));
        cp2.srcMemoryType = 2; cp2.srcDevice = d_gb;
        cp2.dstMemoryType = 1; cp2.dstHost = h_gout;
        cp2.WidthInBytes = 1024; cp2.Height = 1; cp2.Depth = 1;
        CHECK(cuGraphAddMemcpyNode(&n_d2h, gm, &n_d2d, 1, &cp2, ctx));
        CUgraphExec gme = NULL;
        CHECK(cuGraphInstantiateWithFlags(&gme, gm, 0));
        CHECK(cuGraphLaunch(gme, stream));
        CHECK(cuStreamSynchronize(stream));
        graph_mem_digest = 2166136261u;
        graph_mem_ok = 1;
        for (int i = 0; i < 256; i++) {
            if (h_gout[i] != 0x11223344u) graph_mem_ok = 0;
            graph_mem_digest ^= h_gout[i];
            graph_mem_digest *= 16777619u;
        }
        CHECK(cuGraphExecDestroy(gme));
        CHECK(cuGraphDestroy(gm));
        CHECK(cuMemFree(d_gb));
        CHECK(cuMemFree(d_ga));
    }

    /* 1ac (v17+v18): Concurrent Multi-Process CUDA + CUDA IPC Memory & Event Handles */
    int mp_ipc_ok = 0;
    int ipc_event_ok = 0;
    int ipc_unsupported = 0;
    if (ipc_pid > 0) {
        CUdeviceptr d_ipc = 0;
        CHECK(cuMemAlloc(&d_ipc, 4096));
        CUevent ipc_ev = NULL;
        CHECK(cuEventCreate(&ipc_ev, 0x2 | 0x4 /* DISABLE_TIMING | INTERPROCESS */));
        CHECK(cuMemsetD32(d_ipc, 0x42420000u, 1024));
        CHECK(cuEventRecord(ipc_ev, stream));
        CHECK(cuStreamSynchronize(stream));
        unsigned char hbytes[128];
        memset(hbytes, 0, sizeof(hbytes));
        CUresult ir = cuIpcGetMemHandle(hbytes, d_ipc);
        CUresult er = cuIpcGetEventHandle(hbytes + 64, ipc_ev);
        if (ir == 0 && er == 0) {
            if (write(p2c[1], hbytes, 128) == 128) {
                uint8_t child_st = 1;
                if (read(c2p[0], &child_st, 1) == 1 && (child_st == 0 || child_st == 2)) {
                    uint32_t v = 0;
                    CHECK(cuMemcpyDtoH(&v, d_ipc, sizeof(v)));
                    mp_ipc_ok = (v == 0xBEEF7777u);
                    ipc_event_ok = (child_st == 0);
                }
            }
        } else if (is_integrated && (ir == 0 || ir == 801) && (er == 0 || er == 801)) {
            ipc_unsupported = 1;
            fprintf(stderr, "cuIpcGetHandle_unsupported_on_integrated_gpu mem=%d ev=%d\n", ir, er);
        } else {
            fprintf(stderr, "cuIpcGetHandle_status mem=%d ev=%d\n", ir, er);
        }
        close(p2c[1]); close(c2p[0]);
        int st = 0;
        waitpid(ipc_pid, &st, 0);
        CHECK(cuEventDestroy(ipc_ev));
        CHECK(cuMemFree(d_ipc));
    }

    /* 1ad (v18): CUDA Graph Child Graph Node (cuGraphAddChildGraphNode) */
    int graph_child_ok = 0;
    uint32_t graph_child_digest = 0;
    {
        CUdeviceptr d_ca = 0, d_cb = 0;
        uint32_t h_cout[128] = {0};
        CHECK(cuMemAlloc(&d_ca, 512));
        CHECK(cuMemAlloc(&d_cb, 512));
        CUgraph child_g = NULL, parent_g = NULL;
        CUgraphNode cn_set = NULL, cn_d2d = NULL, pn_child = NULL, pn_d2h = NULL;
        CHECK(cuGraphCreate(&child_g, 0));
        CUDA_MEMSET_NODE_PARAMS_LOCAL cmp;
        memset(&cmp, 0, sizeof(cmp));
        cmp.dst = d_ca; cmp.value = 0x55667788u; cmp.elementSize = 4; cmp.width = 128; cmp.height = 1;
        CHECK(cuGraphAddMemsetNode(&cn_set, child_g, NULL, 0, &cmp, ctx));
        CUDA_MEMCPY3D_LOCAL ccp1, ccp2;
        memset(&ccp1, 0, sizeof(ccp1));
        ccp1.srcMemoryType = 2; ccp1.srcDevice = d_ca;
        ccp1.dstMemoryType = 2; ccp1.dstDevice = d_cb;
        ccp1.WidthInBytes = 512; ccp1.Height = 1; ccp1.Depth = 1;
        CHECK(cuGraphAddMemcpyNode(&cn_d2d, child_g, &cn_set, 1, &ccp1, ctx));
        CHECK(cuGraphCreate(&parent_g, 0));
        CHECK(cuGraphAddChildGraphNode(&pn_child, parent_g, NULL, 0, child_g));
        memset(&ccp2, 0, sizeof(ccp2));
        ccp2.srcMemoryType = 2; ccp2.srcDevice = d_cb;
        ccp2.dstMemoryType = 1; ccp2.dstHost = h_cout;
        ccp2.WidthInBytes = 512; ccp2.Height = 1; ccp2.Depth = 1;
        CHECK(cuGraphAddMemcpyNode(&pn_d2h, parent_g, &pn_child, 1, &ccp2, ctx));
        CUgraphExec pge = NULL;
        CHECK(cuGraphInstantiateWithFlags(&pge, parent_g, 0));
        CHECK(cuGraphLaunch(pge, stream));
        CHECK(cuStreamSynchronize(stream));
        graph_child_digest = 2166136261u;
        graph_child_ok = 1;
        for (int i = 0; i < 128; i++) {
            if (h_cout[i] != 0x55667788u) graph_child_ok = 0;
            graph_child_digest ^= h_cout[i];
            graph_child_digest *= 16777619u;
        }
        CHECK(cuGraphExecDestroy(pge));
        CHECK(cuGraphDestroy(parent_g));
        CHECK(cuGraphDestroy(child_g));
        CHECK(cuMemFree(d_cb));
        CHECK(cuMemFree(d_ca));
    }

    /* 1ae (v18): Concurrent Multi-Context Switching in One Process */
    int multi_ctx_ok = 0;
    uint32_t multi_ctx_digest = 0;
    {
        CUdeviceptr d_a = 0;
        CHECK(cuMemAlloc(&d_a, 4096));
        CHECK(cuMemsetD32(d_a, 0xAAAA1111u, 1024));
        CUcontext ctx_b = NULL;
        CHECK(cuCtxCreate(&ctx_b, 0, dev));
        CUdeviceptr d_b = 0;
        CHECK(cuMemAlloc(&d_b, 4096));
        CHECK(cuMemsetD32(d_b, 0xBBBB2222u, 1024));
        uint32_t wb = 0, wa = 0;
        CHECK(cuMemcpyDtoH(&wb, d_b, 4));
        CHECK(cuCtxSetCurrent(ctx));
        CHECK(cuMemcpyDtoH(&wa, d_a, 4));
        CHECK(cuCtxSetCurrent(ctx_b));
        CHECK(cuMemFree(d_b));
        CHECK(cuCtxDestroy(ctx_b));
        CHECK(cuCtxSetCurrent(ctx));
        CHECK(cuMemFree(d_a));
        multi_ctx_ok = (wa == 0xAAAA1111u && wb == 0xBBBB2222u);
        multi_ctx_digest = (wa ^ (wb * 16777619u));
    }

    /* 1af (v19): Real unmodified libnvrtc.so.11.2 (runtime CUDA C++ -> PTX -> SM70 execution) */
    int nvrtc_ok = 0;
    uint32_t nvrtc_digest = 0;
    int nvrtc_from_so13 = 0;
    void *nvrtc = dlopen("libnvrtc.so.11.2", RTLD_NOW);
    if (!nvrtc) nvrtc = dlopen("libnvrtc.so.12", RTLD_NOW);
    if (!nvrtc) { nvrtc = dlopen("libnvrtc.so.13", RTLD_NOW); nvrtc_from_so13 = (nvrtc != NULL); }
    if (nvrtc) {
        typedef void *nvrtcProgram;
        int (*nvrtcCreateProgram)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *) =
            must_sym(nvrtc, "nvrtcCreateProgram");
        int (*nvrtcCompileProgram)(nvrtcProgram, int, const char *const *) = must_sym(nvrtc, "nvrtcCompileProgram");
        int (*nvrtcGetPTXSize)(nvrtcProgram, size_t *) = must_sym(nvrtc, "nvrtcGetPTXSize");
        int (*nvrtcGetPTX)(nvrtcProgram, char *) = must_sym(nvrtc, "nvrtcGetPTX");
        int (*nvrtcDestroyProgram)(nvrtcProgram *) = must_sym(nvrtc, "nvrtcDestroyProgram");
        const char *src =
            "extern \"C\" __global__ void saxpy_k(float a, const float *x, float *y, int n) {\n"
            "  int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "  if (i < n) y[i] = a * x[i] + y[i];\n"
            "}\n";
        nvrtcProgram prog = NULL;
        char *ptx = NULL;
        CUmodule nmod = NULL;
        CUfunction nfn = NULL;
        const char *cuda_arch = getenv("NV_RS_CUDA_ARCH");
        char arch_opt[64];
        if (cuda_arch && *cuda_arch)
            snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=%s", cuda_arch);
        else if (cc_major < 7)
            snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", cc_major, cc_minor);
        else if (nvrtc_from_so13)
            snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_75");
        else
            snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_70");
        const char *opts[] = {arch_opt};
        /* nvrtcCreateProgram/nvrtcCompileProgram/nvrtcGetPTXSize/nvrtcGetPTX/cuModuleLoadData
         * are soft-checked: an arch mismatch between NV_RS_CUDA_ARCH (or the guess above) and
         * the dlopen'd NVRTC is a parity-suite config problem, not a driver bug, so it must
         * leave nvrtc_ok=0 and fall through to the rest of the suite and the JSON summary
         * instead of aborting the whole process like CHECK does. */
        do {
            int nr = nvrtcCreateProgram(&prog, src, "saxpy.cu", 0, NULL, NULL);
            if (nr != 0) { fprintf(stderr, "FAIL nvrtcCreateProgram: status=%d\n", nr); break; }
            nr = nvrtcCompileProgram(prog, 1, opts);
            if (nr != 0) { fprintf(stderr, "FAIL nvrtcCompileProgram: status=%d\n", nr); break; }
            size_t ptx_sz = 0;
            nr = nvrtcGetPTXSize(prog, &ptx_sz);
            if (nr != 0) { fprintf(stderr, "FAIL nvrtcGetPTXSize: status=%d\n", nr); break; }
            ptx = must_malloc(ptx_sz + 1);
            nr = nvrtcGetPTX(prog, ptx);
            if (nr != 0) { fprintf(stderr, "FAIL nvrtcGetPTX: status=%d\n", nr); break; }
            ptx[ptx_sz] = '\0';
            CHECK(nvrtcDestroyProgram(&prog));
            prog = NULL;
            nr = cuModuleLoadData(&nmod, ptx);
            if (nr != 0) { fprintf(stderr, "FAIL cuModuleLoadData: status=%d\n", nr); break; }
            free(ptx);
            ptx = NULL;
            CHECK(cuModuleGetFunction(&nfn, nmod, "saxpy_k"));
            const int NN = 1024;
            float hx[1024], hy[1024];
            for (int i = 0; i < NN; i++) { hx[i] = (float)(i + 1); hy[i] = 0.5f * (float)i; }
            CUdeviceptr dx = 0, dy = 0;
            CHECK(cuMemAlloc(&dx, sizeof(hx)));
            CHECK(cuMemAlloc(&dy, sizeof(hy)));
            CHECK(cuMemcpyHtoD(dx, hx, sizeof(hx)));
            CHECK(cuMemcpyHtoD(dy, hy, sizeof(hy)));
            float alpha = 2.5f; int nn = NN;
            void *kargs[] = {&alpha, &dx, &dy, &nn};
            CHECK(cuLaunchKernel(nfn, 4, 1, 1, 256, 1, 1, 0, stream, kargs, NULL));
            CHECK(cuStreamSynchronize(stream));
            CHECK(cuMemcpyDtoH(hy, dy, sizeof(hy)));
            nvrtc_digest = 2166136261u;
            nvrtc_ok = 1;
            for (int i = 0; i < NN; i++) {
                float exp = 2.5f * (float)(i + 1) + 0.5f * (float)i;
                if (hy[i] != exp) nvrtc_ok = 0;
                uint32_t bits = 0; memcpy(&bits, &hy[i], 4);
                nvrtc_digest ^= bits; nvrtc_digest *= 16777619u;
            }
            CHECK(cuMemFree(dy));
            CHECK(cuMemFree(dx));
            CHECK(cuModuleUnload(nmod));
        } while (0);
        if (prog) nvrtcDestroyProgram(&prog);
        free(ptx);
    }

    /* 1ag (v19): Real unmodified libcusparse.so.11 (64x64 CSR tridiagonal SpMV) */
    int cusparse_ok = 0;
    uint32_t cusparse_digest = 0;
    void *cusparse = dlopen("libcusparse.so.11", RTLD_NOW);
    if (!cusparse) cusparse = dlopen("libcusparse.so.12", RTLD_NOW);
    if (cusparse) {
        typedef void *cusparseHandle_t;
        typedef void *cusparseSpMatDescr_t;
        typedef void *cusparseDnVecDescr_t;
        int (*cusparseCreate)(cusparseHandle_t *) = must_sym(cusparse, "cusparseCreate");
        int (*cusparseDestroy)(cusparseHandle_t) = must_sym(cusparse, "cusparseDestroy");
        int (*cusparseCreateCsr)(cusparseSpMatDescr_t *, int64_t, int64_t, int64_t, void *, void *, void *, int, int, int, int) =
            must_sym(cusparse, "cusparseCreateCsr");
        int (*cusparseDestroySpMat)(cusparseSpMatDescr_t) = must_sym(cusparse, "cusparseDestroySpMat");
        int (*cusparseCreateDnVec)(cusparseDnVecDescr_t *, int64_t, void *, int) = must_sym(cusparse, "cusparseCreateDnVec");
        int (*cusparseDestroyDnVec)(cusparseDnVecDescr_t) = must_sym(cusparse, "cusparseDestroyDnVec");
        int (*cusparseSpMV_bufferSize)(cusparseHandle_t, int, const void *, cusparseSpMatDescr_t, cusparseDnVecDescr_t, const void *, cusparseDnVecDescr_t, int, int, size_t *) =
            must_sym(cusparse, "cusparseSpMV_bufferSize");
        int (*cusparseSpMV)(cusparseHandle_t, int, const void *, cusparseSpMatDescr_t, cusparseDnVecDescr_t, const void *, cusparseDnVecDescr_t, int, int, void *) =
            must_sym(cusparse, "cusparseSpMV");
        const int SN = 64;
        int h_row[65], h_col[192];
        float h_val[192], h_x[64], h_y[64];
        int nnz = 0;
        for (int r = 0; r < SN; r++) {
            h_row[r] = nnz;
            h_x[r] = (float)(r + 1);
            h_y[r] = 0.0f;
            if (r > 0)      { h_col[nnz] = r - 1; h_val[nnz] = -1.0f; nnz++; }
            h_col[nnz] = r; h_val[nnz] = 4.0f; nnz++;
            if (r + 1 < SN) { h_col[nnz] = r + 1; h_val[nnz] = -1.0f; nnz++; }
        }
        h_row[SN] = nnz;
        CUdeviceptr d_row = 0, d_col = 0, d_val = 0, d_sx = 0, d_sy = 0, d_ws = 0;
        CHECK(cuMemAlloc(&d_row, sizeof(h_row)));
        CHECK(cuMemAlloc(&d_col, (size_t)nnz * sizeof(int)));
        CHECK(cuMemAlloc(&d_val, (size_t)nnz * sizeof(float)));
        CHECK(cuMemAlloc(&d_sx, sizeof(h_x)));
        CHECK(cuMemAlloc(&d_sy, sizeof(h_y)));
        CHECK(cuMemcpyHtoD(d_row, h_row, sizeof(h_row)));
        CHECK(cuMemcpyHtoD(d_col, h_col, (size_t)nnz * sizeof(int)));
        CHECK(cuMemcpyHtoD(d_val, h_val, (size_t)nnz * sizeof(float)));
        CHECK(cuMemcpyHtoD(d_sx, h_x, sizeof(h_x)));
        CHECK(cuMemcpyHtoD(d_sy, h_y, sizeof(h_y)));
        cusparseHandle_t sh = NULL;
        cusparseSpMatDescr_t matA = NULL;
        cusparseDnVecDescr_t vecX = NULL, vecY = NULL;
        CHECK(cusparseCreate(&sh));
        /* CUSPARSE_INDEX_32I=2, CUSPARSE_INDEX_BASE_ZERO=0, CUDA_R_32F=0 */
        CHECK(cusparseCreateCsr(&matA, SN, SN, nnz, (void *)(uintptr_t)d_row, (void *)(uintptr_t)d_col, (void *)(uintptr_t)d_val, 2, 2, 0, 0));
        CHECK(cusparseCreateDnVec(&vecX, SN, (void *)(uintptr_t)d_sx, 0));
        CHECK(cusparseCreateDnVec(&vecY, SN, (void *)(uintptr_t)d_sy, 0));
        float sp_alpha = 1.0f, sp_beta = 0.0f;
        size_t ws_sz = 0;
        /* CUSPARSE_OPERATION_NON_TRANSPOSE=0, CUSPARSE_SPMV_ALG_DEFAULT=0 */
        CHECK(cusparseSpMV_bufferSize(sh, 0, &sp_alpha, matA, vecX, &sp_beta, vecY, 0, 0, &ws_sz));
        if (ws_sz > 0) CHECK(cuMemAlloc(&d_ws, ws_sz));
        CHECK(cusparseSpMV(sh, 0, &sp_alpha, matA, vecX, &sp_beta, vecY, 0, 0, (void *)(uintptr_t)d_ws));
        CHECK(cuCtxSynchronize());
        CHECK(cuMemcpyDtoH(h_y, d_sy, sizeof(h_y)));
        cusparse_digest = 2166136261u;
        cusparse_ok = 1;
        for (int r = 0; r < SN; r++) {
            float exp = 4.0f * h_x[r] - (r > 0 ? h_x[r - 1] : 0.0f) - (r + 1 < SN ? h_x[r + 1] : 0.0f);
            if (h_y[r] != exp) cusparse_ok = 0;
            uint32_t bits = 0; memcpy(&bits, &h_y[r], 4);
            cusparse_digest ^= bits; cusparse_digest *= 16777619u;
        }
        CHECK(cusparseDestroyDnVec(vecY));
        CHECK(cusparseDestroyDnVec(vecX));
        CHECK(cusparseDestroySpMat(matA));
        CHECK(cusparseDestroy(sh));
        if (d_ws) CHECK(cuMemFree(d_ws));
        CHECK(cuMemFree(d_sy)); CHECK(cuMemFree(d_sx));
        CHECK(cuMemFree(d_val)); CHECK(cuMemFree(d_col)); CHECK(cuMemFree(d_row));
    }

    /* 1ah (v19): Real unmodified libcusolver.so.11 (32x32 LU factorization + linear solve) */
    int cusolver_ok = 0;
    uint32_t cusolver_digest = 0;
    void *cusolver = dlopen("libcusolver.so.11", RTLD_NOW);
    if (!cusolver) cusolver = dlopen("libcusolver.so.12", RTLD_NOW);
    if (cusolver) {
        typedef void *cusolverDnHandle_t;
        int (*cusolverDnCreate)(cusolverDnHandle_t *) = must_sym(cusolver, "cusolverDnCreate");
        int (*cusolverDnDestroy)(cusolverDnHandle_t) = must_sym(cusolver, "cusolverDnDestroy");
        int (*cusolverDnSgetrf_bufferSize)(cusolverDnHandle_t, int, int, float *, int, int *) =
            must_sym(cusolver, "cusolverDnSgetrf_bufferSize");
        int (*cusolverDnSgetrf)(cusolverDnHandle_t, int, int, float *, int, float *, int *, int *) =
            must_sym(cusolver, "cusolverDnSgetrf");
        int (*cusolverDnSgetrs)(cusolverDnHandle_t, int, int, int, const float *, int, const int *, float *, int, int *) =
            must_sym(cusolver, "cusolverDnSgetrs");
        const int LN = 32;
        float hA[32 * 32], hB[32];
        for (int c = 0; c < LN; c++) {
            for (int r = 0; r < LN; r++) {
                hA[c * LN + r] = (r == c) ? 10.0f : ((r == c - 1 || r == c + 1) ? 1.0f : 0.0f);
            }
        }
        for (int r = 0; r < LN; r++) {
            /* True solution x_i = 1.0f => b_r = sum_c A[r,c] */
            hB[r] = 10.0f + (r > 0 ? 1.0f : 0.0f) + (r + 1 < LN ? 1.0f : 0.0f);
        }
        CUdeviceptr dA = 0, dB = 0, dIpiv = 0, dInfo = 0, dWork = 0;
        CHECK(cuMemAlloc(&dA, sizeof(hA)));
        CHECK(cuMemAlloc(&dB, sizeof(hB)));
        CHECK(cuMemAlloc(&dIpiv, LN * sizeof(int)));
        CHECK(cuMemAlloc(&dInfo, sizeof(int)));
        CHECK(cuMemcpyHtoD(dA, hA, sizeof(hA)));
        CHECK(cuMemcpyHtoD(dB, hB, sizeof(hB)));
        cusolverDnHandle_t luh = NULL;
        CHECK(cusolverDnCreate(&luh));
        int lwork = 0;
        CHECK(cusolverDnSgetrf_bufferSize(luh, LN, LN, (float *)(uintptr_t)dA, LN, &lwork));
        if (lwork < 1) lwork = 1;
        CHECK(cuMemAlloc(&dWork, (size_t)lwork * sizeof(float)));
        CHECK(cusolverDnSgetrf(luh, LN, LN, (float *)(uintptr_t)dA, LN, (float *)(uintptr_t)dWork, (int *)(uintptr_t)dIpiv, (int *)(uintptr_t)dInfo));
        CHECK(cusolverDnSgetrs(luh, 0 /* CUBLAS_OP_N */, LN, 1, (const float *)(uintptr_t)dA, LN, (const int *)(uintptr_t)dIpiv, (float *)(uintptr_t)dB, LN, (int *)(uintptr_t)dInfo));
        CHECK(cuCtxSynchronize());
        int hInfo = -1;
        CHECK(cuMemcpyDtoH(&hInfo, dInfo, sizeof(hInfo)));
        CHECK(cuMemcpyDtoH(hB, dB, sizeof(hB)));
        cusolver_digest = 2166136261u;
        cusolver_ok = (hInfo == 0);
        for (int r = 0; r < LN; r++) {
            float diff = hB[r] - 1.0f;
            if (diff < 0.0f) diff = -diff;
            if (!(diff < 1e-4f)) cusolver_ok = 0;
            uint32_t bits = 0; memcpy(&bits, &hB[r], 4);
            cusolver_digest ^= bits; cusolver_digest *= 16777619u;
        }
        CHECK(cusolverDnDestroy(luh));
        CHECK(cuMemFree(dWork)); CHECK(cuMemFree(dInfo)); CHECK(cuMemFree(dIpiv));
        CHECK(cuMemFree(dB)); CHECK(cuMemFree(dA));
    }

    CUcontext popped = NULL, cur = NULL;
    CHECK(cuCtxPopCurrent(&popped));
    CHECK(cuCtxGetCurrent(&cur));
    int ctx_stack_ok = (popped == ctx && cur == NULL);
    CHECK(cuCtxPushCurrent(popped));
    CHECK(cuCtxGetCurrent(&cur));
    ctx_stack_ok = ctx_stack_ok && (cur == ctx);

    CUdeviceptr bad_ptr = 0;
    int err_oom = cuMemAlloc(&bad_ptr, 1ULL << 50);
    int bad_attr = 0;
    int err_inv_attr = cuDeviceGetAttribute(&bad_attr, 999999, dev);
    int err_free0 = cuMemFree(0);

    CHECK(cuEventDestroy(ev));
    CHECK(cuStreamDestroy(stream));
    CHECK(cuModuleUnload(mod));
    CHECK(cuMemFree(d_buf));
    CHECK(cuCtxDestroy(ctx));

    /* Test 2: Second context create/destroy cycle + Primary Context retain/state/release */
    CUcontext ctx2 = NULL;
    CHECK(cuCtxCreate(&ctx2, 0, dev));
    CUdeviceptr d2 = 0;
    CHECK(cuMemAlloc(&d2, 4096));
    CHECK(cuMemsetD32(d2, 0xCAFEBABEu, 1024));
    uint32_t w0 = 0;
    CHECK(cuMemcpyDtoH(&w0, d2, sizeof(w0)));
    int ctx2_ok = (w0 == 0xCAFEBABEu);
    CHECK(cuMemFree(d2));
    CHECK(cuCtxDestroy(ctx2));

    CUcontext pctx = NULL;
    unsigned int pflags = 0;
    int pactive0 = 0, pactive1 = 0;
    CHECK(cuDevicePrimaryCtxRetain(&pctx, dev));
    CHECK(cuDevicePrimaryCtxGetState(dev, &pflags, &pactive0));
    CHECK(cuDevicePrimaryCtxRelease(dev));
    CHECK(cuDevicePrimaryCtxGetState(dev, &pflags, &pactive1));
    int primary_ctx_ok = (pctx != NULL && pactive0 == 1 && pactive1 == 0);

    int all_ok = (memset_ok && h2d_d2h_ok && d2d_16m_ok && zerocopy_ok &&
                  meminfo_64m_ok && memcpy2d_ok && shmem_atomic_ok && pitch_async_ok &&
                  wmma_shfl_ok && cublas_ok && cufft_ok && curand_ok && cublaslt_ok &&
                  mp_ok && ptr_attr_ok && event_query_ok &&
                  host_func_ok && host_reg_ok && addr_range_ok && ctx_func_attr_ok && uvm_managed_ok &&
                  global_sym_ok && tex2d_ok && surf3d_ok && stream_memop_ok &&
                  graph_mem_ok && (ipc_unsupported || (mp_ipc_ok && ipc_event_ok)) && cufft2d_ok && graph_child_ok && multi_ctx_ok &&
                  nvrtc_ok && cusparse_ok && cusolver_ok &&
                  ctx_stack_ok && ctx2_ok && primary_ctx_ok);
    printf("{\"passed\":%s,\"driver_version\":%d,\"device_name\":\"%s\",\"uuid\":\"%s\",\"total_mem\":%zu,",
           all_ok ? "true" : "false",
           drv_ver, name, uuid_hex, total_mem);
    printf("\"attributes\":{");
    for (size_t i = 0; i < nattrs; i++) {
        printf("\"%s\":%d%s", attrs[i].k, attr_vals[i], i + 1 < nattrs ? "," : "");
    }
    printf("},\"memset_ok\":%s,\"h2d_d2h_ok\":%s,\"d2d_16m_ok\":%s,\"zerocopy_ok\":%s,"
           "\"meminfo_64m_ok\":%s,\"memcpy2d_ok\":%s,\"shmem_atomic_ok\":%s,\"pitch_async_ok\":%s,"
           "\"wmma_shfl_ok\":%s,\"cublas_ok\":%s,\"cufft_ok\":%s,\"curand_ok\":%s,\"cublaslt_ok\":%s,"
           "\"mp_ok\":%s,\"ptr_attr_ok\":%s,\"event_query_ok\":%s,"
           "\"host_func_ok\":%s,\"host_reg_ok\":%s,\"addr_range_ok\":%s,\"ctx_func_attr_ok\":%s,\"uvm_managed_ok\":%s,"
           "\"global_sym_ok\":%s,\"tex2d_ok\":%s,\"surf3d_ok\":%s,\"stream_memop_ok\":%s,"
           "\"graph_mem_ok\":%s,\"mp_ipc_ok\":%s,\"ipc_event_ok\":%s,\"cufft2d_ok\":%s,\"graph_child_ok\":%s,\"multi_ctx_ok\":%s,"
           "\"nvrtc_ok\":%s,\"cusparse_ok\":%s,\"cusolver_ok\":%s,"
           "\"ctx_stack_ok\":%s,\"ctx2_ok\":%s,\"primary_ctx_ok\":%s,"
           "\"shmem_atomic_total\":%u,\"fp64_3d_digest\":\"0x%016llx\","
           "\"multistream_digest\":\"0x%08x\",\"graph_digest\":\"0x%08x\",\"coop_digest\":\"0x%08x\",\"capture_digest\":\"0x%08x\","
           "\"vmm_granularity\":%zu,\"vmm_digest\":\"0x%08x\",\"async_pool_digest\":\"0x%08x\","
           "\"cublas_sgemm_digest\":\"0x%08x\",\"cublas_tensor_digest\":\"0x%08x\",\"cublas_batched_digest\":\"0x%08x\","
           "\"cufft_digest\":\"0x%08x\",\"cufft2d_digest\":\"0x%08x\",\"curand_digest\":\"0x%08x\",\"cublaslt_digest\":\"0x%08x\",\"uvm_managed_digest\":\"0x%08x\","
           "\"global_sym_digest\":\"0x%08x\",\"tex2d_digest\":\"0x%08x\",\"surf3d_digest\":\"0x%08x\",\"graph_mem_digest\":\"0x%08x\","
           "\"graph_child_digest\":\"0x%08x\",\"multi_ctx_digest\":\"0x%08x\",\"nvrtc_digest\":\"0x%08x\",\"cusparse_digest\":\"0x%08x\",\"cusolver_digest\":\"0x%08x\","
           "\"fn_max_threads\":%d,\"fn_num_regs\":%d,\"prio_lo\":%d,\"prio_hi\":%d,\"occ_blocks\":%d,"
           "\"err_oom\":%d,\"err_inv_attr\":%d,\"err_free0\":%d,"
           "\"concurrent_managed_access\":%d,\"uvm_advise_prefetch_skipped\":%s,\"ipc_unsupported\":%s,",
           memset_ok ? "true" : "false",
           h2d_d2h_ok ? "true" : "false",
           d2d_16m_ok ? "true" : "false",
           zerocopy_ok ? "true" : "false",
           meminfo_64m_ok ? "true" : "false",
           memcpy2d_ok ? "true" : "false",
           shmem_atomic_ok ? "true" : "false",
           pitch_async_ok ? "true" : "false",
           wmma_shfl_ok ? "true" : "false",
           cublas_ok ? "true" : "false",
           cufft_ok ? "true" : "false",
           curand_ok ? "true" : "false",
           cublaslt_ok ? "true" : "false",
           mp_ok ? "true" : "false",
           ptr_attr_ok ? "true" : "false",
           event_query_ok ? "true" : "false",
           host_func_ok ? "true" : "false",
           host_reg_ok ? "true" : "false",
           addr_range_ok ? "true" : "false",
           ctx_func_attr_ok ? "true" : "false",
           uvm_managed_ok ? "true" : "false",
           global_sym_ok ? "true" : "false",
           tex2d_ok ? "true" : "false",
           surf3d_ok ? "true" : "false",
           stream_memop_ok ? "true" : "false",
           graph_mem_ok ? "true" : "false",
           mp_ipc_ok ? "true" : "false",
           ipc_event_ok ? "true" : "false",
           cufft2d_ok ? "true" : "false",
           graph_child_ok ? "true" : "false",
           multi_ctx_ok ? "true" : "false",
           nvrtc_ok ? "true" : "false",
           cusparse_ok ? "true" : "false",
           cusolver_ok ? "true" : "false",
           ctx_stack_ok ? "true" : "false",
           ctx2_ok ? "true" : "false",
           primary_ctx_ok ? "true" : "false",
           sum_out[0], (unsigned long long)fp64_digest,
           multistream_digest, graph_digest, coop_digest, cap_digest,
           vmm_gran, vmm_digest, async_pool_digest,
           cublas_sgemm_digest, cublas_tensor_digest, cublas_batched_digest,
           cufft_digest, cufft2d_digest, curand_digest, cublaslt_digest, uvm_managed_digest,
           global_sym_digest, tex2d_digest, surf3d_digest, graph_mem_digest,
           graph_child_digest, multi_ctx_digest, nvrtc_digest, cusparse_digest, cusolver_digest,
           fn_max_threads, fn_num_regs, prio_lo, prio_hi, occ_blocks,
           err_oom, err_inv_attr, err_free0,
           concurrent_managed,
           concurrent_managed ? "false" : "true",
           ipc_unsupported ? "true" : "false");
    if (coop_skipped)
        printf("\"coop_skipped\":true,");
    if (wmma_skipped)
        printf("\"wmma_shfl_skipped\":true,");
    if (mempool_skipped)
        printf("\"mempool_skipped\":true,");
    printf("\"kernel_digests\":[\"0x%08x\",\"0x%08x\",\"0x%08x\",\"0x%08x\"]}\n",
           digests[0], digests[1], digests[2], digests[3]);
    free(ptx_shmem_atomic);
    free(ptx_fp64_3d_dynshmem);
    free(ptx_global_and_tex);
    return all_ok ? 0 : 1;
}
