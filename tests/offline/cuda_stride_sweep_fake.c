/* Fake libcuda for tests/offline/test_cuda_stride_sweep.py: the driver calls that
 * tools/cuda_stride_sweep.c makes, with the three kernels run on the CPU. "Device" memory is
 * host memory and a device pointer is its address.
 *
 * Environment: FAKE_CC=MAJOR.MINOR (default 5.0), FAKE_FREE_BYTES (allocations above it
 * fail), FAKE_CORRUPT_WORD (index of a filled word to flip, to test the checksum),
 * FAKE_LOG (file that records every sweep_read launch as "loads mask stride"; a launch fails
 * when the file cannot be written), FAKE_FAIL_DESTROY (cuCtxDestroy fails), FAKE_TRACE (file
 * that records every context, module and memory call with its status), FAKE_FAIL_MODULE_LOAD
 * (cuModuleLoadData fails), FAKE_FAIL_READ_AT (the sweep_read launch with this number, from 1,
 * fails), FAKE_FAIL_FREE (cuMemFree and cuModuleUnload fail).
 *
 * FAKE_VIRTUAL_MS_STEP gives the tool a clock that does not depend on the machine. The test
 * loads this library with LD_PRELOAD as well, so the tool's clock_gettime is the one below.
 * Time then moves only in two ways: 1 microsecond per clock read, and n times the step, in
 * milliseconds, for sweep_read launch number n (from 1). FAKE_VIRTUAL_SYNC_MS adds that many
 * milliseconds to every cuCtxSynchronize, and FAKE_VIRTUAL_ALLOC_MS to every cuMemAlloc of
 * 1 MiB or more. Nothing sleeps, so scheduling cannot change what
 * the tool measures or when its deadline passes. */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int contexts, modules, read_launches;
static int64_t virtual_ns = 1000 * 1000000000ll;

int clock_gettime(clockid_t clock, struct timespec *stamp) {
    if (!getenv("FAKE_VIRTUAL_MS_STEP"))
        return (int)syscall(SYS_clock_gettime, clock, stamp);
    virtual_ns += 1000;
    stamp->tv_sec = virtual_ns / 1000000000ll;
    stamp->tv_nsec = virtual_ns % 1000000000ll;
    return 0;
}

static int trace(const char *call, unsigned long long value, int status) {
    const char *path = getenv("FAKE_TRACE");
    FILE *file = path ? fopen(path, "a") : NULL;
    if (file) {
        fprintf(file, "%s %llu %d\n", call, value, status);
        fclose(file);
    }
    return status;
}
static size_t allocated;

static long env_long(const char *name, long fallback) {
    const char *value = getenv(name);
    return value ? atol(value) : fallback;
}
static int cc_major(void) { const char *v = getenv("FAKE_CC"); return v ? atoi(v) : 5; }
static int cc_minor(void) { const char *v = getenv("FAKE_CC"); const char *dot = v ? strchr(v, '.') : NULL; return dot ? atoi(dot + 1) : 0; }

int cuInit(unsigned flags) { return flags ? 1 : 0; }
int cuDeviceGet(int *device, int ordinal) { *device = ordinal; return ordinal ? 101 : 0; }
int cuDeviceGetByPCIBusId(int *device, const char *bdf) { *device = 0; return strcmp(bdf, "0000:0a:00.0") ? 101 : 0; }
int cuDeviceGetName(char *name, int len, int device) { (void)device; snprintf(name, (size_t)len, "Fake GPU"); return 0; }
int cuDeviceTotalMem_v2(size_t *bytes, int device) { (void)device; *bytes = 2ull << 30; return 0; }
int cuDriverGetVersion(int *version) { *version = 12080; return 0; }
int cuGetErrorName(int status, const char **name) { (void)status; *name = "FAKE_ERROR"; return 0; }
int cuDeviceGetAttribute(int *value, int attribute, int device) {
    (void)device;
    switch (attribute) {
    case 75: *value = cc_major(); return 0;
    case 76: *value = cc_minor(); return 0;
    case 13: *value = 1084500; return 0;
    case 36: *value = 2700000; return 0;
    case 33: *value = 0x0a; return 0;
    case 34: *value = 0; return 0;
    case 50: *value = 0; return 0;
    }
    return 1;
}
int cuCtxCreate_v2(void **context, unsigned flags, int device) {
    if (flags || device || contexts)
        return trace("ctx_create", 0, 1);
    contexts++;
    *context = &contexts;
    return trace("ctx_create", 0, 0);
}
int cuCtxDestroy_v2(void *context) {
    (void)context;
    contexts--;
    return trace("ctx_destroy", 0, allocated || modules || getenv("FAKE_FAIL_DESTROY") ? 1 : 0);
}
int cuCtxSynchronize(void) {
    if (getenv("FAKE_VIRTUAL_MS_STEP"))
        virtual_ns += env_long("FAKE_VIRTUAL_SYNC_MS", 0) * 1000000ll;
    return contexts == 1 ? 0 : 1;
}
int cuMemGetInfo_v2(size_t *free_bytes, size_t *total) {
    *total = 2ull << 30;
    *free_bytes = (size_t)env_long("FAKE_FREE_BYTES", 2147483647L);
    return 0;
}
int cuMemAlloc_v2(uint64_t *pointer, size_t bytes) {
    if (getenv("FAKE_VIRTUAL_MS_STEP") && bytes >= (1u << 20))
        virtual_ns += env_long("FAKE_VIRTUAL_ALLOC_MS", 0) * 1000000ll;
    if (bytes > (size_t)env_long("FAKE_FREE_BYTES", 2147483647L))
        return trace("mem_alloc", bytes, 2);
    void *memory = malloc(bytes);
    if (!memory)
        return trace("mem_alloc", bytes, 2);
    allocated++;
    *pointer = (uint64_t)(uintptr_t)memory;
    return trace("mem_alloc", bytes, 0);
}
int cuMemFree_v2(uint64_t pointer) {
    free((void *)(uintptr_t)pointer);
    allocated--;
    return trace("mem_free", 0, getenv("FAKE_FAIL_FREE") ? 1 : 0);
}
int cuMemcpyDtoH_v2(void *host, uint64_t device, size_t bytes) { memcpy(host, (void *)(uintptr_t)device, bytes); return 0; }

/* The module must be the tool's PTX, retargeted to this device (sm_70 stays for Volta and up). */
int cuModuleLoadData(void **module, const void *image) {
    char want[32];
    int major = cc_major(), minor = cc_minor();
    if (getenv("FAKE_FAIL_MODULE_LOAD"))
        return trace("module_load", 0, 218);
    snprintf(want, sizeof want, ".target sm_%d%d\n", major >= 7 ? 7 : major, major >= 7 ? 0 : minor);
    if (!strstr(image, want) || !strstr(image, "sweep_fill") || !strstr(image, "sweep_read") ||
        !strstr(image, "sweep_clock") || !strstr(image, "ld.global.cg.u32"))
        return 218; /* CUDA_ERROR_INVALID_PTX */
    modules++;
    *module = &modules;
    return trace("module_load", 0, 0);
}
int cuModuleUnload(void *module) { (void)module; modules--; return trace("module_unload", 0, getenv("FAKE_FAIL_FREE") ? 1 : 0); }
int cuModuleGetFunction(void **function, void *module, const char *name) {
    static const char *names[] = {"sweep_fill", "sweep_read", "sweep_clock"};
    (void)module;
    for (size_t i = 0; i < 3; i++)
        if (!strcmp(name, names[i])) {
            *function = (void *)names[i];
            return 0;
        }
    return 500;
}

int cuLaunchKernel(void *function, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                   unsigned shared, void *stream, void **params, void **extra) {
    const char *name = function;
    unsigned lanes = gx * bx;
    if (gy != 1 || gz != 1 || by != 1 || bz != 1 || shared || stream || extra || contexts != 1)
        return 1;
    if (!strcmp(name, "sweep_fill")) {
        uint32_t *words = (uint32_t *)(uintptr_t)*(uint64_t *)params[0];
        unsigned count = *(unsigned *)params[1];
        for (unsigned i = 0; i < count; i++)
            words[i] = i * 1664525u + 1013904223u;
        long corrupt = env_long("FAKE_CORRUPT_WORD", -1);
        if (corrupt >= 0 && (unsigned long)corrupt < count)
            words[corrupt] ^= 1;
    } else if (!strcmp(name, "sweep_read")) {
        const uint32_t *words = (const uint32_t *)(uintptr_t)*(uint64_t *)params[0];
        unsigned loads = *(unsigned *)params[1], mask = *(unsigned *)params[2], stride = *(unsigned *)params[3];
        uint32_t *out = (uint32_t *)(uintptr_t)*(uint64_t *)params[4];
        const char *log = getenv("FAKE_LOG");
        if (log) {
            FILE *file = fopen(log, "a");
            int bad = !file || fprintf(file, "%u %u %u\n", loads, mask, stride) < 0;
            if (file && fclose(file))
                bad = 1;
            if (bad) {
                fprintf(stderr, "fake libcuda: cannot write FAKE_LOG %s\n", log);
                return 999; /* CUDA_ERROR_UNKNOWN */
            }
        }
        virtual_ns += env_long("FAKE_VIRTUAL_MS_STEP", 0) * 1000000ll * ++read_launches;
        if (read_launches == env_long("FAKE_FAIL_READ_AT", 0))
            return 700; /* CUDA_ERROR_LAUNCH_FAILED */
        for (unsigned lane = 0; lane < lanes; lane++) {
            uint32_t sum = 0;
            for (uint64_t i = lane; i < loads; i += lanes)
                sum += words[(((uint32_t)i * 0x9e3779b1u) & mask) * stride];
            out[lane] = sum;
        }
    } else {
        *(uint64_t *)(uintptr_t)*(uint64_t *)params[0] = *(unsigned *)params[1];
    }
    return 0;
}
