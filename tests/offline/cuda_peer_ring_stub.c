/* CPU implementation for cuda_p2p_cyclic_read_stress and cuda_multigpu_parity. */
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

/* Resolve dlsym against the test executable. No CUDA installation is needed. */
void *__real_dlopen(const char *, int);
void *__wrap_dlopen(const char *file, int flags) {
    if (!file || strcmp(file, "libcuda.so.1") != 0) abort();
    return __real_dlopen(NULL, flags);
}

/* A two-device ring has two peer enables, followed by four directed copies.
 * Only fail the requested call, so the other directions are independent controls. */
static unsigned enabled, hits;
static int inject(const char *step) {
    const char *target = getenv("FAULT");
    const char *at = getenv("AT");
    if (enabled < 2 || !target || !at || strcmp(step, target)) return 0;
    return ++hits == strtoul(at, NULL, 10);
}

int cuInit(unsigned flags) { return flags != 0; }
int cuDeviceGetCount(int *count) { *count = 2; return 0; }
int cuDeviceGet(int *device, int ordinal) { *device = ordinal; return 0; }
int cuDeviceGetName(char *out, int n, int dev) { snprintf(out, n, "mock%d", dev); return 0; }
typedef struct { unsigned char bytes[16]; } MockUuid;
int cuDeviceGetUuid(MockUuid *out, int dev) { memset(out, dev + 1, sizeof(*out)); return 0; }
int cuDeviceGetPCIBusId(char *out, int n, int dev) { snprintf(out, n, "mock-%d", dev); return 0; }
int cuDeviceTotalMem_v2(size_t *out, int dev) { (void)dev; *out = 24ULL << 30; return 0; }
int cuCtxCreate_v2(void **ctx, unsigned flags, int device) {
    *ctx = (void *)(uintptr_t)(device + 1);
    return flags != 0;
}
int cuCtxSetCurrent(void *ctx) { return inject("ctx") ? 201 : ctx == NULL; }
int cuCtxDestroy_v2(void *ctx) { return ctx == NULL; }
int cuCtxSynchronize(void) { return inject("sync") ? 719 : 0; }
int cuModuleLoadData(void **module, const void *source) { *module = (void *)source; return 0; }
enum kernel_op { CYCLIC_READ, TRANSFORM, ADD, RING_ACCUM, DIRECT_STORE };
struct mock_kernel {
    const char *name;
    enum kernel_op op;
    unsigned count_arg;
};
int cuModuleGetFunction(void **function, void *module, const char *name) {
    static const struct mock_kernel kernels[] = {
        {"p2p_cyclic_read", CYCLIC_READ, 3},
        {"vec_transform", TRANSFORM, 4},
        {"vec_add", ADD, 2},
        {"p2p_ring_accum", RING_ACCUM, 3},
        {"p2p_direct_store", DIRECT_STORE, 2},
    };
    if (!module) return 1;
    for (size_t i = 0; i < sizeof(kernels) / sizeof(*kernels); i++) {
        if (!strcmp(name, kernels[i].name)) {
            *function = (void *)&kernels[i];
            return 0;
        }
    }
    return 1;
}
int cuModuleUnload(void *module) { return module == NULL; }
int cuMemAlloc_v2(uint64_t *dev, size_t size) {
    if (inject("alloc")) return 2;
    *dev = (uintptr_t)calloc(1, size);
    return *dev == 0;
}
int cuMemFree_v2(uint64_t dev) { free((void *)(uintptr_t)dev); return inject("free") ? 1 : 0; }
int cuMemcpyHtoD_v2(uint64_t dst, const void *src, size_t n) { memcpy((void *)(uintptr_t)dst, src, n); return 0; }
int cuMemcpyDtoH_v2(void *dst, uint64_t src, size_t n) {
    if (inject("dtoh")) return 1;
    memcpy(dst, (void *)(uintptr_t)src, n);
    if (n && inject("data")) ((unsigned char *)dst)[0] ^= 1;
    return 0;
}
int cuMemcpyDtoD_v2(uint64_t dst, uint64_t src, size_t n) {
    return cuMemcpyHtoD_v2(dst, (void *)(uintptr_t)src, n);
}
int cuMemcpyPeer(uint64_t dst, void *dc, uint64_t src, void *sc, size_t n) {
    if (!dc || !sc || dc == sc) abort();
    return inject("memcpy") ? 217 : cuMemcpyDtoD_v2(dst, src, n);
}
int cuDeviceCanAccessPeer(int *can, int dev, int peer) {
    *can = dev != peer && (dev == 0 ? !getenv("MISSING_FORWARD_LINK") : !getenv("MISSING_RETURN_LINK"));
    return getenv("QUERY_ERROR") ? 101 : 0;
}
int cuCtxEnablePeerAccess(void *peer, unsigned flags) {
    if (getenv("ENABLE_ERROR")) return 704;
    if (!peer || flags) return 1;
    enabled++;
    return 0;
}
int cuCtxDisablePeerAccess(void *peer) { return peer == NULL; }
static uint32_t *buffer(void *arg) { return (uint32_t *)(uintptr_t)*(uint64_t *)arg; }
int cuLaunchKernel(void *fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                   unsigned bz, unsigned shared, void *stream, void **args, void **extra) {
    (void)gy; (void)gz; (void)by; (void)bz; (void)shared; (void)stream; (void)extra;
    uint32_t *a = buffer(args[0]), *b = buffer(args[1]);
    size_t n = (size_t)gx * bx;
    const struct mock_kernel *kernel = fn;
    uint32_t count = *(uint32_t *)args[kernel->count_arg];
    if (n > count) n = count;
    if (kernel->op == CYCLIC_READ) {
        uint32_t mask = *(uint32_t *)args[2];
        fprintf(stderr, "ring kernel launched\n");
        for (size_t i = 0; i < n; i++) b[i] = a[i] ^ mask;
    } else if (kernel->op == TRANSFORM) {
        uint32_t mask = *(uint32_t *)args[2], add = *(uint32_t *)args[3];
        for (size_t i = 0; i < n; i++) b[i] = (a[i] ^ mask) + add;
    } else if (kernel->op == ADD) {
        for (size_t i = 0; i < n; i++) a[i] += b[i];
    } else if (kernel->op == RING_ACCUM) {
        uint32_t *out = buffer(args[2]);
        for (size_t i = 0; i < n; i++) { b[i] += a[i]; out[i] = a[i]; }
    } else if (kernel->op == DIRECT_STORE) {
        memcpy(b, a, n * sizeof(*b));
    } else return 1;
    return 0;
}
