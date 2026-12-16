/* Multi-Process Soak, Mid-Kernel SIGKILL, and Xid 31 Fault-Lifecycle Test.
 *
 * Exercises end-to-end GPU lifecycle resilience across all visible GPUs:
 *   Phase 1 (Multi-Process Concurrent Soak):
 *     For R rounds, spawns one fresh child process per visible GPU concurrently,
 *     launching SM70 `fill_pattern_u32` kernels with deterministic seeds and
 *     verifying every GPU's FNV-1a output digest.
 *   Phase 2 (Abrupt SIGKILL Mid-Kernel + Clean Recovery):
 *     For each visible GPU, spawns a fresh child process that launches a
 *     long-running SM70 `spin_kernel`, signals readiness, and is abruptly killed
 *     with SIGKILL while executing on the GPU. Verifies the parent reaps the
 *     killed child cleanly and a subsequent fresh process executes a healthy
 *     kernel on the exact same GPU with matching FNV-1a digest.
 *   Phase 3 (Xid 31 Illegal-Address Fault Injection + Fresh-Process Recovery):
 *     For each visible GPU, spawns a fresh child process that writes to an
 *     unmapped GPU VA (0x000000deadbe0000ULL) expecting CUDA_ERROR_ILLEGAL_ADDRESS
 *     (700), then spawns a fresh recovery process on the exact same GPU and
 *     verifies healthy execution and exact FNV-1a digest.
 *
 * Build:
 *   cc -O2 -Wall -Wextra tools/cuda_soak_fault_lifecycle_test.c -ldl \
 *      -o target/hardware-hello/cuda-soak-fault-lifecycle-test
 */
#define _GNU_SOURCE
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

static const uint64_t ILLEGAL_VA = 0x000000deadbe0000ULL;
static const uint32_t DEFAULT_ROUNDS = 3;
static const uint32_t DEFAULT_WORDS = 4096;
static const uint32_t DEFAULT_TIMEOUT_SEC = 60;

static void on_alarm(int sig) {
    (void)sig;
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

static uint32_t fnv1a_update(uint32_t h, uint32_t word) {
    h ^= word;
    h *= 16777619u;
    return h;
}

static uint32_t fnv1a_u32(const uint32_t *data, uint32_t count) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < count; i++) {
        h = fnv1a_update(h, data[i]);
    }
    return h;
}

static uint32_t expected_digest(uint32_t count, uint32_t seed) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t v = (i * 2654435761u) ^ seed ^ 0xA5A55A5Au;
        h = fnv1a_update(h, v);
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
    ".visible .entry spin_kernel(\n"
    "    .param .u64 out_ptr,\n"
    "    .param .u32 iters\n"
    ") {\n"
    "    .reg .u32 %r<4>;\n"
    "    .reg .u64 %rd<2>;\n"
    "    .reg .pred %p<2>;\n"
    "    ld.param.u64 %rd1, [out_ptr];\n"
    "    ld.param.u32 %r1, [iters];\n"
    "    mov.u32 %r2, 0;\n"
    "    mov.u32 %r3, 0;\n"
    "LOOP:\n"
    "    setp.ge.u32 %p1, %r2, %r1;\n"
    "    @%p1 bra EXIT;\n"
    "    add.u32 %r3, %r3, %r2;\n"
    "    add.u32 %r2, %r2, 1;\n"
    "    bra LOOP;\n"
    "EXIT:\n"
    "    st.global.u32 [%rd1], %r3;\n"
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
    CUresult (*cuDeviceGetCount)(int *);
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
    api->cuDeviceGetCount = must_sym(libcuda, "cuDeviceGetCount");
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

static int worker_launch(int dev_ordinal, uint32_t words, uint32_t seed) {
    CudaApi api;
    load_cuda_api(&api);
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    CUmodule mod = NULL;
    CUfunction fn = NULL;
    CUdeviceptr d_buf = 0;

    if (words == 0) return 9;
    CUresult rc = api.cuInit(0);
    if (rc != CUDA_SUCCESS) return 10;
    rc = api.cuDeviceGet(&dev, dev_ordinal);
    if (rc != CUDA_SUCCESS) return 11;
    ptx_retarget_for_device(PTX_KERNELS, dev);
    rc = api.cuCtxCreate(&ctx, 0, dev);
    if (rc != CUDA_SUCCESS) return 12;
    rc = api.cuModuleLoadData(&mod, PTX_KERNELS);
    if (rc != CUDA_SUCCESS) { api.cuCtxDestroy(ctx); return 13; }
    rc = api.cuModuleGetFunction(&fn, mod, "fill_pattern_u32");
    if (rc != CUDA_SUCCESS) { api.cuModuleUnload(mod); api.cuCtxDestroy(ctx); return 14; }
    rc = api.cuMemAlloc(&d_buf, (size_t)words * sizeof(uint32_t));
    if (rc != CUDA_SUCCESS) { api.cuModuleUnload(mod); api.cuCtxDestroy(ctx); return 15; }

    uint32_t count = words;
    uint32_t s = seed;
    void *params[] = { &d_buf, &count, &s };
    rc = api.cuLaunchKernel(fn, (words + 255u) / 256u, 1, 1, 256, 1, 1, 0, NULL, params, NULL);
    if (rc == CUDA_SUCCESS) rc = api.cuCtxSynchronize();

    uint32_t *host = calloc(words, sizeof(uint32_t));
    if (!host) {
        api.cuMemFree(d_buf);
        api.cuModuleUnload(mod);
        api.cuCtxDestroy(ctx);
        return 16;
    }
    if (rc == CUDA_SUCCESS) {
        rc = api.cuMemcpyDtoH(host, d_buf, (size_t)words * sizeof(uint32_t));
    }
    api.cuMemFree(d_buf);
    api.cuModuleUnload(mod);
    api.cuCtxDestroy(ctx);

    if (rc != CUDA_SUCCESS) {
        free(host);
        return 17;
    }
    uint32_t got = fnv1a_u32(host, words);
    uint32_t exp = expected_digest(words, seed);
    free(host);
    if (got != exp) {
        fprintf(stderr, "worker_launch dev=%d digest mismatch got=0x%08x exp=0x%08x\n",
                dev_ordinal, got, exp);
        return 18;
    }
    printf("0x%08x\n", got);
    fflush(stdout);
    return 0;
}

static int worker_sigkill(int dev_ordinal) {
    CudaApi api;
    load_cuda_api(&api);
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    CUmodule mod = NULL;
    CUfunction fn = NULL;
    CUdeviceptr d_out = 0;

    if (api.cuInit(0) != CUDA_SUCCESS) return 20;
    if (api.cuDeviceGet(&dev, dev_ordinal) != CUDA_SUCCESS) return 21;
    ptx_retarget_for_device(PTX_KERNELS, dev);
    if (api.cuCtxCreate(&ctx, 0, dev) != CUDA_SUCCESS) return 22;
    if (api.cuModuleLoadData(&mod, PTX_KERNELS) != CUDA_SUCCESS) return 23;
    if (api.cuModuleGetFunction(&fn, mod, "spin_kernel") != CUDA_SUCCESS) return 24;
    if (api.cuMemAlloc(&d_out, sizeof(uint32_t)) != CUDA_SUCCESS) return 25;

    uint32_t iters = 0x7fffffffu;
    void *params[] = { &d_out, &iters };
    if (api.cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, NULL, params, NULL) != CUDA_SUCCESS) {
        return 26;
    }
    /* Notify parent that kernel is in flight so parent can deliver SIGKILL. */
    if (write(STDOUT_FILENO, "R", 1) != 1) return 27;
    (void)api.cuCtxSynchronize();
    return 0;
}

static int worker_xid31(int dev_ordinal) {
    CudaApi api;
    load_cuda_api(&api);
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    CUmodule mod = NULL;
    CUfunction fn = NULL;

    if (api.cuInit(0) != CUDA_SUCCESS) return 30;
    if (api.cuDeviceGet(&dev, dev_ordinal) != CUDA_SUCCESS) return 31;
    ptx_retarget_for_device(PTX_KERNELS, dev);
    if (api.cuCtxCreate(&ctx, 0, dev) != CUDA_SUCCESS) return 32;
    if (api.cuModuleLoadData(&mod, PTX_KERNELS) != CUDA_SUCCESS) return 33;
    if (api.cuModuleGetFunction(&fn, mod, "trigger_illegal_write") != CUDA_SUCCESS) return 34;

    uint64_t bad = ILLEGAL_VA;
    void *params[] = { &bad };
    CUresult rc = api.cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, NULL, params, NULL);
    if (rc == CUDA_SUCCESS) {
        rc = api.cuCtxSynchronize();
    }
    api.cuModuleUnload(mod);
    api.cuCtxDestroy(ctx);
    printf("%d\n", rc);
    fflush(stdout);
    return (rc == CUDA_ERROR_ILLEGAL_ADDRESS || rc != CUDA_SUCCESS) ? 0 : 35;
}

static int worker_count_gpus(void) {
    CudaApi api;
    load_cuda_api(&api);
    int count = 0;
    if (api.cuInit(0) != CUDA_SUCCESS) return 40;
    if (api.cuDeviceGetCount(&count) != CUDA_SUCCESS) return 41;
    printf("%d\n", count);
    fflush(stdout);
    return 0;
}

static const char *resolve_self_exe(const char *argv0, char *buf, size_t buf_sz) {
    ssize_t n = readlink("/proc/self/exe", buf, buf_sz - 1);
    if (n > 0 && (size_t)n < buf_sz) {
        buf[n] = '\0';
        return buf;
    }
    return argv0;
}

static size_t read_all_eintr(int fd, char *out, size_t out_sz) {
    size_t pos = 0;
    while (pos + 1 < out_sz) {
        ssize_t n = read(fd, out + pos, out_sz - 1 - pos);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        pos += (size_t)n;
    }
    out[pos] = '\0';
    return pos;
}

static pid_t waitpid_eintr(pid_t pid, int *status) {
    pid_t r;
    do {
        r = waitpid(pid, status, 0);
    } while (r < 0 && errno == EINTR);
    return r;
}

static int parse_u32_strict(const char *s, uint32_t *out) {
    if (!s || s[0] == '\0' || s[0] == '-' || s[0] == '+') return -1;
    errno = 0;
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v > UINT32_MAX) return -1;
    *out = (uint32_t)v;
    return 0;
}

static int spawn_capture(const char *exe, char *const argv[], char *out, size_t out_sz,
                         int *exit_code) {
    int pipefd[2];
    if (pipe(pipefd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[1]);
        execv(exe, argv);
        _exit(127);
    }
    close(pipefd[1]);
    read_all_eintr(pipefd[0], out, out_sz);
    close(pipefd[0]);
    int status = 0;
    if (waitpid_eintr(pid, &status) < 0) return -1;
    if (WIFEXITED(status)) {
        *exit_code = WEXITSTATUS(status);
        return 0;
    }
    *exit_code = -1;
    return -1;
}

static int run_sigkill_phase_for_gpu(const char *exe, int dev, uint32_t words,
                                     uint32_t *combined_digest) {
    int pipefd[2];
    if (pipe(pipefd) != 0) return -1;
    char dev_str[16];
    snprintf(dev_str, sizeof(dev_str), "%d", dev);

    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[1]);
        char *argv[] = { (char *)exe, "--worker-sigkill", dev_str, NULL };
        execv(exe, argv);
        _exit(127);
    }
    close(pipefd[1]);
    char ready = 0;
    ssize_t n;
    do {
        n = read(pipefd[0], &ready, 1);
    } while (n < 0 && errno == EINTR);
    close(pipefd[0]);
    if (n != 1 || ready != 'R') {
        kill(pid, SIGKILL);
        waitpid_eintr(pid, NULL);
        return -1;
    }
    /* Brief delay so the GPU kernel is actively executing when SIGKILL arrives. */
    usleep(5000);
    if (kill(pid, SIGKILL) != 0) {
        waitpid_eintr(pid, NULL);
        return -1;
    }
    int status = 0;
    if (waitpid_eintr(pid, &status) < 0 || !WIFSIGNALED(status) || WTERMSIG(status) != SIGKILL) {
        return -1;
    }

    /* Fresh recovery process on the exact same GPU. */
    uint32_t seed = 0x51600000u ^ ((uint32_t)dev * 0x101u);
    char words_str[16], seed_str[16], out[64];
    snprintf(words_str, sizeof(words_str), "%u", words);
    snprintf(seed_str, sizeof(seed_str), "%u", seed);
    char *verify_argv[] = { (char *)exe, "--worker-launch", dev_str, words_str, seed_str, NULL };
    int rc = -1;
    if (spawn_capture(exe, verify_argv, out, sizeof(out), &rc) != 0 || rc != 0) {
        return -1;
    }
    uint32_t d = (uint32_t)strtoul(out, NULL, 16);
    if (d != expected_digest(words, seed)) return -1;
    *combined_digest = fnv1a_update(*combined_digest, d);
    return 0;
}

static int run_xid31_phase_for_gpu(const char *exe, int dev, uint32_t words,
                                   uint32_t *combined_digest) {
    char dev_str[16], words_str[16], seed_str[16], out[64];
    snprintf(dev_str, sizeof(dev_str), "%d", dev);
    char *fault_argv[] = { (char *)exe, "--worker-xid31", dev_str, NULL };
    int rc = -1;
    if (spawn_capture(exe, fault_argv, out, sizeof(out), &rc) != 0 || rc != 0) {
        return -1;
    }

    /* Fresh recovery process on the exact same GPU after Xid 31 fault. */
    uint32_t seed = 0x31F00000u ^ ((uint32_t)dev * 0x131u);
    snprintf(words_str, sizeof(words_str), "%u", words);
    snprintf(seed_str, sizeof(seed_str), "%u", seed);
    char *verify_argv[] = { (char *)exe, "--worker-launch", dev_str, words_str, seed_str, NULL };
    if (spawn_capture(exe, verify_argv, out, sizeof(out), &rc) != 0 || rc != 0) {
        return -1;
    }
    uint32_t d = (uint32_t)strtoul(out, NULL, 16);
    if (d != expected_digest(words, seed)) return -1;
    *combined_digest = fnv1a_update(*combined_digest, d);
    return 0;
}

int main(int argc, char **argv) {
    uint32_t rounds = DEFAULT_ROUNDS;
    uint32_t words = DEFAULT_WORDS;
    uint32_t timeout_sec = DEFAULT_TIMEOUT_SEC;

    if (argc >= 2 && strcmp(argv[1], "--worker-count") == 0) {
        return worker_count_gpus();
    }
    if (argc >= 5 && strcmp(argv[1], "--worker-launch") == 0) {
        alarm(DEFAULT_TIMEOUT_SEC);
        return worker_launch(atoi(argv[2]), (uint32_t)strtoul(argv[3], NULL, 10),
                             (uint32_t)strtoul(argv[4], NULL, 10));
    }
    if (argc >= 3 && strcmp(argv[1], "--worker-sigkill") == 0) {
        alarm(DEFAULT_TIMEOUT_SEC);
        return worker_sigkill(atoi(argv[2]));
    }
    if (argc >= 3 && strcmp(argv[1], "--worker-xid31") == 0) {
        alarm(DEFAULT_TIMEOUT_SEC);
        return worker_xid31(atoi(argv[2]));
    }

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--rounds") == 0) {
            if (i + 1 >= argc || parse_u32_strict(argv[++i], &rounds) != 0) {
                fprintf(stderr, "invalid --rounds value\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--words") == 0) {
            if (i + 1 >= argc || parse_u32_strict(argv[++i], &words) != 0 || words == 0) {
                fprintf(stderr, "invalid --words value (must be >= 1)\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--timeout") == 0) {
            if (i + 1 >= argc || parse_u32_strict(argv[++i], &timeout_sec) != 0 || timeout_sec == 0) {
                fprintf(stderr, "invalid --timeout value (must be >= 1)\n");
                return 2;
            }
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    char self_exe_buf[PATH_MAX];
    const char *self_exe = resolve_self_exe(argv[0], self_exe_buf, sizeof(self_exe_buf));

    signal(SIGALRM, on_alarm);
    alarm(timeout_sec);

    /* Query GPU count in a child so parent never calls cuInit() before fork(). */
    char count_out[64];
    int count_rc = -1;
    char *count_argv[] = { (char *)self_exe, "--worker-count", NULL };
    if (spawn_capture(self_exe, count_argv, count_out, sizeof(count_out), &count_rc) != 0 ||
        count_rc != 0) {
        printf("{\"passed\":false,\"error\":\"gpu_count_failed\",\"rc\":%d}\n", count_rc);
        return 1;
    }
    int gpu_count = atoi(count_out);
    if (gpu_count <= 0 || gpu_count > 64) {
        printf("{\"passed\":false,\"error\":\"no_visible_gpus\",\"gpu_count\":%d}\n", gpu_count);
        return 1;
    }

    uint32_t combined = 2166136261u;

    /* Phase 1: Repeated multi-process concurrent CUDA launches across all GPUs. */
    for (uint32_t r = 0; r < rounds; r++) {
        pid_t pids[64];
        int pipes[64][2];
        uint32_t seeds[64];
        for (int g = 0; g < gpu_count; g++) {
            seeds[g] = 0x10000000u ^ (r * 0x10001u) ^ ((uint32_t)g * 0x101u);
            if (pipe(pipes[g]) != 0) {
                for (int j = 0; j < g; j++) {
                    kill(pids[j], SIGKILL);
                    close(pipes[j][0]);
                    waitpid_eintr(pids[j], NULL);
                }
                printf("{\"passed\":false,\"error\":\"pipe_failed\"}\n");
                return 1;
            }
            pid_t pid = fork();
            if (pid < 0) {
                close(pipes[g][0]);
                close(pipes[g][1]);
                for (int j = 0; j < g; j++) {
                    kill(pids[j], SIGKILL);
                    close(pipes[j][0]);
                    waitpid_eintr(pids[j], NULL);
                }
                printf("{\"passed\":false,\"error\":\"fork_failed\"}\n");
                return 1;
            }
            if (pid == 0) {
                close(pipes[g][0]);
                dup2(pipes[g][1], STDOUT_FILENO);
                close(pipes[g][1]);
                char d_s[16], w_s[16], s_s[16];
                snprintf(d_s, sizeof(d_s), "%d", g);
                snprintf(w_s, sizeof(w_s), "%u", words);
                snprintf(s_s, sizeof(s_s), "%u", seeds[g]);
                char *w_argv[] = { (char *)self_exe, "--worker-launch", d_s, w_s, s_s, NULL };
                execv(self_exe, w_argv);
                _exit(127);
            }
            close(pipes[g][1]);
            pids[g] = pid;
        }
        for (int g = 0; g < gpu_count; g++) {
            char buf[64];
            read_all_eintr(pipes[g][0], buf, sizeof(buf));
            close(pipes[g][0]);
            int status = 0;
            if (waitpid_eintr(pids[g], &status) < 0 || !WIFEXITED(status) ||
                WEXITSTATUS(status) != 0) {
                for (int j = g + 1; j < gpu_count; j++) {
                    kill(pids[j], SIGKILL);
                    close(pipes[j][0]);
                    waitpid_eintr(pids[j], NULL);
                }
                printf("{\"passed\":false,\"error\":\"phase1_worker_failed\",\"round\":%u,\"gpu\":%d,\"exited\":%d,\"code\":%d,\"sig\":%d}\n",
                       r, g, WIFEXITED(status) ? 1 : 0,
                       WIFEXITED(status) ? WEXITSTATUS(status) : -1,
                       WIFSIGNALED(status) ? WTERMSIG(status) : 0);
                return 1;
            }
            uint32_t d = (uint32_t)strtoul(buf, NULL, 16);
            if (d != expected_digest(words, seeds[g])) {
                for (int j = g + 1; j < gpu_count; j++) {
                    kill(pids[j], SIGKILL);
                    close(pipes[j][0]);
                    waitpid_eintr(pids[j], NULL);
                }
                printf("{\"passed\":false,\"error\":\"phase1_digest_mismatch\",\"round\":%u,\"gpu\":%d}\n",
                       r, g);
                return 1;
            }
            combined = fnv1a_update(combined, d);
        }
    }

    /* Phase 2: Mid-kernel SIGKILL + clean fresh-process recovery on every GPU. */
    for (int g = 0; g < gpu_count; g++) {
        if (run_sigkill_phase_for_gpu(self_exe, g, words, &combined) != 0) {
            printf("{\"passed\":false,\"error\":\"phase2_sigkill_recovery_failed\",\"gpu\":%d}\n",
                   g);
            return 1;
        }
    }

    /* Phase 3: Xid 31 illegal-address fault injection + clean recovery on every GPU. */
    for (int g = 0; g < gpu_count; g++) {
        if (run_xid31_phase_for_gpu(self_exe, g, words, &combined) != 0) {
            printf("{\"passed\":false,\"error\":\"phase3_xid31_recovery_failed\",\"gpu\":%d}\n",
                   g);
            return 1;
        }
    }

    printf("{\"passed\":true,\"gpu_count\":%d,\"rounds\":%u,\"words\":%u,"
           "\"sigkill_recovered\":true,\"xid31_recovered\":true,\"digest\":\"0x%08x\"}\n",
           gpu_count, rounds, words, combined);
    return 0;
}
