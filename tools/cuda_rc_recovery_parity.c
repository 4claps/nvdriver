/* Hardware MMU Fault / PGRAPH Exception & RC Context Recovery Parity Test.
 *
 * Tests:
 *   Phase 1 (Healthy Baseline):
 *     Create Context 1, run a normal SM70 kernel (fill_pattern_u32), verify FNV-1a digest.
 *   Phase 2 (Trigger Real Hardware Fault):
 *     In Context 1, launch an SM70 kernel that writes to unmapped illegal GPU VA
 *     (0x000000deadbe0000ULL), call cuCtxSynchronize() with a watchdog alarm
 *     (expect CUDA_ERROR_ILLEGAL_ADDRESS = 700), and destroy Context 1.
 *   Phase 3 (Post-Fault Recovery on Same GPU):
 *     Create Context 2 on the SAME GPU in the same process, run the normal SM70
 *     kernel with a new seed, verify exact output digest, and exit cleanly.
 *     If same-process Context 2 fails (e.g. process-wide CUDA poison), also
 *     exec a fresh child (--phase3-only) to test fresh-process recovery on the
 *     same GPU.
 *
 * Build:
 *   cc -O2 -Wall -Wextra tools/cuda_rc_recovery_parity.c -ldl -o target/hardware-hello/cuda-rc-recovery-parity
 */
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <signal.h>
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
typedef uint64_t CUdeviceptr;

#define CUDA_SUCCESS 0
#define CUDA_ERROR_ILLEGAL_ADDRESS 700

static const uint32_t NUM_WORDS = 1024;
static const uint32_t PHASE1_SEED = 0x11223344u;
static const uint32_t PHASE3_SEED = 0x55667788u;
static const uint64_t ILLEGAL_VA = 0x000000deadbe0000ULL;

static volatile sig_atomic_t g_timed_out = 0;

static void on_alarm(int sig) {
    (void)sig;
    g_timed_out = 1;
    const char msg[] = "{\"passed\":false,\"error\":\"watchdog_timeout\"}\n";
    ssize_t unused = write(STDOUT_FILENO, msg, sizeof(msg) - 1);
    (void)unused;
    _exit(124);
}

static void *must_sym(void *lib, const char *name) {
    void *sym = dlsym(lib, name);
    if (!sym) {
        fprintf(stderr, "dlsym(%s) failed: %s\n", name, dlerror());
        exit(2);
    }
    return sym;
}

static uint32_t fnv1a_u32(const uint32_t *data, uint32_t count) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < count; i++) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h;
}

static uint32_t expected_digest(uint32_t count, uint32_t seed) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t v = (i * 2654435761u) ^ seed ^ 0xA5A55A5Au;
        h ^= v;
        h *= 16777619u;
    }
    return h;
}

static char PTX_KERNELS[] =
    ".version 6.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    "\n"
    ".visible .entry fill_pattern_u32(\n"
    "    .param .u64 dst_ptr,\n"
    "    .param .u32 count,\n"
    "    .param .u32 seed\n"
    ") {\n"
    "    .reg .u32 %r<8>;\n"
    "    .reg .u64 %rd<4>;\n"
    "    .reg .pred %p<2>;\n"
    "    ld.param.u64 %rd1, [dst_ptr];\n"
    "    ld.param.u32 %r1, [count];\n"
    "    ld.param.u32 %r2, [seed];\n"
    "    mov.u32 %r3, %ctaid.x;\n"
    "    mov.u32 %r4, %ntid.x;\n"
    "    mov.u32 %r5, %tid.x;\n"
    "    mad.lo.u32 %r6, %r3, %r4, %r5;\n"
    "    setp.ge.u32 %p1, %r6, %r1;\n"
    "    @%p1 bra DONE;\n"
    "    mul.lo.u32 %r7, %r6, 2654435761;\n"
    "    xor.b32 %r7, %r7, %r2;\n"
    "    xor.b32 %r7, %r7, 0xA5A55A5A;\n"
    "    mul.wide.u32 %rd2, %r6, 4;\n"
    "    add.u64 %rd3, %rd1, %rd2;\n"
    "    st.global.u32 [%rd3], %r7;\n"
    "DONE:\n"
    "    ret;\n"
    "}\n"
    "\n"
    ".visible .entry trigger_illegal_write(\n"
    "    .param .u64 bad_ptr\n"
    ") {\n"
    "    .reg .u32 %r<2>;\n"
    "    .reg .u64 %rd<2>;\n"
    "    ld.param.u64 %rd1, [bad_ptr];\n"
    "    mov.u32 %r1, 0xDEADBEEF;\n"
    "    st.global.u32 [%rd1], %r1;\n"
    "    ret;\n"
    "}\n";

typedef struct {
    CUresult (*cuInit)(unsigned int);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuCtxCreate)(CUcontext *, unsigned int, CUdevice);
    CUresult (*cuCtxDestroy)(CUcontext);
    CUresult (*cuCtxSynchronize)(void);
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
    CUresult (*cuModuleLoadData)(CUmodule *, const void *);
    CUresult (*cuModuleUnload)(CUmodule);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void **, void **);
} CudaApi;

static void load_cuda_api(CudaApi *api) {
    void *libcuda = dlopen("libcuda.so.1", RTLD_NOW);
    if (!libcuda) {
        fprintf(stderr, "dlopen(libcuda.so.1) failed: %s\n", dlerror());
        exit(2);
    }
    api->cuInit = must_sym(libcuda, "cuInit");
    api->cuDeviceGet = must_sym(libcuda, "cuDeviceGet");
    api->cuCtxCreate = must_sym(libcuda, "cuCtxCreate_v2");
    api->cuCtxDestroy = must_sym(libcuda, "cuCtxDestroy_v2");
    api->cuCtxSynchronize = must_sym(libcuda, "cuCtxSynchronize");
    api->cuMemAlloc = must_sym(libcuda, "cuMemAlloc_v2");
    api->cuMemFree = must_sym(libcuda, "cuMemFree_v2");
    api->cuMemcpyDtoH = must_sym(libcuda, "cuMemcpyDtoH_v2");
    api->cuModuleLoadData = must_sym(libcuda, "cuModuleLoadData");
    api->cuModuleUnload = must_sym(libcuda, "cuModuleUnload");
    api->cuModuleGetFunction = must_sym(libcuda, "cuModuleGetFunction");
    api->cuLaunchKernel = must_sym(libcuda, "cuLaunchKernel");
}

static int run_healthy_phase(const CudaApi *api, CUcontext ctx, uint32_t seed,
                             uint32_t *out_digest, CUresult *out_rc) {
    (void)ctx;
    CUmodule mod = NULL;
    CUfunction fn_fill = NULL;
    CUdeviceptr d_buf = 0;
    uint32_t host_buf[1024];
    memset(host_buf, 0, sizeof(host_buf));

    CUresult rc = api->cuModuleLoadData(&mod, PTX_KERNELS);
    if (rc != CUDA_SUCCESS) { *out_rc = rc; return 0; }
    rc = api->cuModuleGetFunction(&fn_fill, mod, "fill_pattern_u32");
    if (rc != CUDA_SUCCESS) { api->cuModuleUnload(mod); *out_rc = rc; return 0; }
    rc = api->cuMemAlloc(&d_buf, NUM_WORDS * sizeof(uint32_t));
    if (rc != CUDA_SUCCESS) { api->cuModuleUnload(mod); *out_rc = rc; return 0; }

    uint32_t count = NUM_WORDS;
    uint32_t s = seed;
    void *params[] = { &d_buf, &count, &s };
    rc = api->cuLaunchKernel(fn_fill, (NUM_WORDS + 255) / 256, 1, 1,
                             256, 1, 1, 0, NULL, params, NULL);
    if (rc != CUDA_SUCCESS) {
        api->cuMemFree(d_buf);
        api->cuModuleUnload(mod);
        *out_rc = rc;
        return 0;
    }
    rc = api->cuCtxSynchronize();
    if (rc != CUDA_SUCCESS) {
        api->cuMemFree(d_buf);
        api->cuModuleUnload(mod);
        *out_rc = rc;
        return 0;
    }
    rc = api->cuMemcpyDtoH(host_buf, d_buf, NUM_WORDS * sizeof(uint32_t));
    api->cuMemFree(d_buf);
    api->cuModuleUnload(mod);
    if (rc != CUDA_SUCCESS) { *out_rc = rc; return 0; }

    *out_digest = fnv1a_u32(host_buf, NUM_WORDS);
    *out_rc = CUDA_SUCCESS;
    return (*out_digest == expected_digest(NUM_WORDS, seed)) ? 1 : 0;
}

static int run_phase3_child(void) {
    signal(SIGALRM, on_alarm);
    alarm(30);

    CudaApi api;
    load_cuda_api(&api);
    CUresult rc = api.cuInit(0);
    if (rc != CUDA_SUCCESS) {
        fprintf(stderr, "child cuInit failed: %d\n", rc);
        return 10;
    }
    CUdevice dev = 0;
    rc = api.cuDeviceGet(&dev, 0);
    if (rc != CUDA_SUCCESS) {
        fprintf(stderr, "child cuDeviceGet failed: %d\n", rc);
        return 11;
    }
    ptx_retarget_for_device(PTX_KERNELS, dev);
    CUcontext ctx = NULL;
    rc = api.cuCtxCreate(&ctx, 0, dev);
    if (rc != CUDA_SUCCESS) {
        fprintf(stderr, "child cuCtxCreate failed: %d\n", rc);
        return 12;
    }
    uint32_t digest = 0;
    CUresult phase_rc = CUDA_SUCCESS;
    int ok = run_healthy_phase(&api, ctx, PHASE3_SEED, &digest, &phase_rc);
    api.cuCtxDestroy(ctx);
    alarm(0);
    printf("CHILD_PHASE3 ok=%d rc=%d digest=0x%08x\n", ok, phase_rc, digest);
    fflush(stdout);
    return ok ? 0 : 13;
}

int main(int argc, char **argv) {
    int fault_only = 0;
    if (argc == 2 && strcmp(argv[1], "--phase3-only") == 0) {
        return run_phase3_child();
    } else if (argc == 2 && strcmp(argv[1], "--fault-only") == 0) {
        fault_only = 1;
    } else if (argc > 1) {
        fprintf(stderr, "usage: %s [--fault-only | --phase3-only]\n", argv[0]);
        return 2;
    }

    signal(SIGALRM, on_alarm);
    alarm(30);

    CudaApi api;
    load_cuda_api(&api);

    CUresult rc = api.cuInit(0);
    if (rc != CUDA_SUCCESS) {
        fprintf(stderr, "cuInit failed: %d\n", rc);
        return 1;
    }
    CUdevice dev = 0;
    rc = api.cuDeviceGet(&dev, 0);
    if (rc != CUDA_SUCCESS) {
        fprintf(stderr, "cuDeviceGet failed: %d\n", rc);
        return 1;
    }
    ptx_retarget_for_device(PTX_KERNELS, dev);

    /* Phase 1: Healthy Baseline on Context 1 */
    CUcontext ctx1 = NULL;
    rc = api.cuCtxCreate(&ctx1, 0, dev);
    if (rc != CUDA_SUCCESS) {
        fprintf(stderr, "Phase 1 cuCtxCreate failed: %d\n", rc);
        return 1;
    }
    uint32_t phase1_digest = 0;
    CUresult phase1_rc = CUDA_SUCCESS;
    int phase1_ok = run_healthy_phase(&api, ctx1, PHASE1_SEED, &phase1_digest, &phase1_rc);
    if (!phase1_ok) {
        fprintf(stderr, "Phase 1 failed: rc=%d digest=0x%08x expected=0x%08x\n",
                phase1_rc, phase1_digest, expected_digest(NUM_WORDS, PHASE1_SEED));
        api.cuCtxDestroy(ctx1);
        return 1;
    }

    /* Phase 2: Trigger Real Hardware Illegal Address Fault in Context 1 */
    CUmodule fault_mod = NULL;
    CUfunction fn_fault = NULL;
    CUresult fault_load_rc = api.cuModuleLoadData(&fault_mod, PTX_KERNELS);
    CUresult fault_fn_rc = (fault_load_rc == CUDA_SUCCESS)
                               ? api.cuModuleGetFunction(&fn_fault, fault_mod, "trigger_illegal_write")
                               : fault_load_rc;
    uint64_t bad_va = ILLEGAL_VA;
    void *fault_params[] = { &bad_va };
    CUresult fault_launch_rc = (fault_fn_rc == CUDA_SUCCESS)
                                   ? api.cuLaunchKernel(fn_fault, 1, 1, 1, 1, 1, 1, 0, NULL, fault_params, NULL)
                                   : fault_fn_rc;

    /* Reset watchdog for fault sync specifically (20s) */
    alarm(20);
    CUresult fault_sync_rc = (fault_launch_rc == CUDA_SUCCESS)
                                 ? api.cuCtxSynchronize()
                                 : fault_launch_rc;
    alarm(30);

    if (fault_mod) {
        api.cuModuleUnload(fault_mod);
    }
    CUresult destroy_ctx1_rc = api.cuCtxDestroy(ctx1);
    if (fault_only) {
        alarm(0);
        printf("FAULT_ONLY fault_sync_rc=%d destroy_ctx1_rc=%d\n", fault_sync_rc, destroy_ctx1_rc);
        return (fault_sync_rc == CUDA_ERROR_ILLEGAL_ADDRESS) ? 0 : 1;
    }

    /* Phase 3A: Same-Process Post-Fault Recovery (Context 2 on same GPU) */
    CUcontext ctx2 = NULL;
    CUresult same_proc_create_rc = api.cuCtxCreate(&ctx2, 0, dev);
    uint32_t same_proc_digest = 0;
    CUresult same_proc_run_rc = CUDA_SUCCESS;
    int same_proc_ok = 0;
    if (same_proc_create_rc == CUDA_SUCCESS) {
        same_proc_ok = run_healthy_phase(&api, ctx2, PHASE3_SEED, &same_proc_digest, &same_proc_run_rc);
        api.cuCtxDestroy(ctx2);
    }

    /* Phase 3B: Fresh-Process Recovery on same GPU if needed (or to verify cross-process) */
    int fresh_proc_ok = 0;
    uint32_t fresh_proc_digest = 0;
    if (!same_proc_ok) {
        char self_exe_buf[PATH_MAX];
        const char *self_exe = argv[0];
        ssize_t exe_len = readlink("/proc/self/exe", self_exe_buf, sizeof(self_exe_buf) - 1);
        if (exe_len > 0 && (size_t)exe_len < sizeof(self_exe_buf)) {
            self_exe_buf[exe_len] = '\0';
            self_exe = self_exe_buf;
        }
        int pipefd[2];
        if (pipe(pipefd) == 0) {
            pid_t pid = fork();
            if (pid == 0) {
                close(pipefd[0]);
                dup2(pipefd[1], STDOUT_FILENO);
                close(pipefd[1]);
                char *child_argv[] = { (char *)self_exe, "--phase3-only", NULL };
                execv(self_exe, child_argv);
                _exit(127);
            } else if (pid > 0) {
                close(pipefd[1]);
                char buf[256];
                size_t pos = 0;
                while (pos + 1 < sizeof(buf)) {
                    ssize_t n = read(pipefd[0], buf + pos, sizeof(buf) - 1 - pos);
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        break;
                    }
                    if (n == 0) break;
                    pos += (size_t)n;
                }
                buf[pos] = '\0';
                close(pipefd[0]);
                int status = 0;
                pid_t wr;
                do {
                    wr = waitpid(pid, &status, 0);
                } while (wr < 0 && errno == EINTR);
                if (wr == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0 && pos > 0) {
                    int ok_val = 0, rc_val = -1;
                    unsigned int dig_val = 0;
                    if (sscanf(buf, "CHILD_PHASE3 ok=%d rc=%d digest=0x%x",
                               &ok_val, &rc_val, &dig_val) == 3) {
                        fresh_proc_ok = ok_val;
                        fresh_proc_digest = dig_val;
                    }
                }
            } else {
                close(pipefd[0]);
                close(pipefd[1]);
            }
        }
    }

    int phase3_ok = same_proc_ok ? 1 : fresh_proc_ok;
    uint32_t phase3_digest = same_proc_ok ? same_proc_digest : fresh_proc_digest;
    int passed = (phase1_ok && fault_sync_rc == CUDA_ERROR_ILLEGAL_ADDRESS && phase3_ok) ? 1 : 0;

    alarm(0);

    printf("{\"passed\":%s,\"phase1_ok\":%s,\"phase1_digest\":\"0x%08x\","
           "\"fault_launch_rc\":%d,\"fault_sync_rc\":%d,\"destroy_ctx1_rc\":%d,"
           "\"same_proc_create_rc\":%d,\"same_proc_run_rc\":%d,\"same_proc_ok\":%s,"
           "\"fresh_proc_ok\":%s,\"phase3_ok\":%s,\"phase3_digest\":\"0x%08x\"}\n",
           passed ? "true" : "false",
           phase1_ok ? "true" : "false",
           phase1_digest,
           fault_launch_rc,
           fault_sync_rc,
           destroy_ctx1_rc,
           same_proc_create_rc,
           same_proc_run_rc,
           same_proc_ok ? "true" : "false",
           fresh_proc_ok ? "true" : "false",
           phase3_ok ? "true" : "false",
           phase3_digest);
    fflush(stdout);
    return passed ? 0 : 1;
}
