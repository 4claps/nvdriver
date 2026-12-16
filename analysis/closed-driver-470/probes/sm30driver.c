/* CUDA Driver API probe for the GTX 770 (GK104, sm_30).
 *
 * Uses the Driver API directly so the host side is plain C compiled by the
 * system gcc, with no CUDA 10.2 frontend involved at all. The kernel is
 * loaded either as a prebuilt cubin or as PTX that the driver JITs at
 * runtime -- the latter is what proves the driver's own JIT can target
 * sm_30 with a modern PTX ISA version. */
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 4096
#define CK(x) do { CUresult _e = (x); if (_e != CUDA_SUCCESS) { \
    const char *_s = NULL; cuGetErrorString(_e, &_s); \
    printf("FAIL %s: %s (%d)\n", #x, _s ? _s : "?", _e); return 1; } } while (0)

int main(int argc, char **argv) {
    const char *image = (argc > 1) ? argv[1] : "/tmp/vadd.cubin";
    int use_ptx = (argc > 2 && strcmp(argv[2], "ptx") == 0);

    CUdevice dev; CUcontext ctx; CUmodule mod; CUfunction fn;
    CUdeviceptr da, db, dc;
    float *ha = malloc(N * sizeof(float)), *hb = malloc(N * sizeof(float)), *hc = malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) { ha[i] = (float)i; hb[i] = (float)(i * 2); hc[i] = -1.0f; }

    CK(cuInit(0));
    int ndev = 0;
    CK(cuDeviceGetCount(&ndev));
    printf("devices=%d\n", ndev);
    if (ndev < 1) { printf("FAIL no CUDA device\n"); return 1; }

    CK(cuDeviceGet(&dev, 0));
    char name[256] = {0};
    CK(cuDeviceGetName(name, sizeof name, dev));
    int major = 0, minor = 0, sms = 0, clock = 0;
    size_t total = 0;
    CK(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CK(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    CK(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    CK(cuDeviceGetAttribute(&clock, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev));
    CK(cuDeviceTotalMem(&total, dev));
    printf("device: %s\n", name);
    printf("compute capability: %d.%d  SMs: %d  clock: %d MHz  mem: %.0f MiB\n",
           major, minor, sms, clock / 1000, total / (1024.0 * 1024.0));

    CK(cuCtxCreate(&ctx, 0, dev));

    if (use_ptx) {
        /* Driver-side PTX JIT: the driver's embedded compiler must accept this
         * PTX ISA version and emit sm_30 SASS. */
        FILE *f = fopen(image, "rb");
        if (!f) { printf("FAIL cannot open %s\n", image); return 1; }
        fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
        char *buf = malloc((size_t)sz + 1);
        if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { printf("FAIL read ptx\n"); return 1; }
        buf[sz] = 0; fclose(f);
        CK(cuModuleLoadDataEx(&mod, buf, 0, NULL, NULL));
        printf("PTX JIT: driver compiled the PTX at runtime -> OK\n");
    } else {
        CK(cuModuleLoad(&mod, image));
        printf("cubin load -> OK\n");
    }

    CK(cuModuleGetFunction(&fn, mod, "vadd"));
    CK(cuMemAlloc(&da, N * sizeof(float)));
    CK(cuMemAlloc(&db, N * sizeof(float)));
    CK(cuMemAlloc(&dc, N * sizeof(float)));
    CK(cuMemcpyHtoD(da, ha, N * sizeof(float)));
    CK(cuMemcpyHtoD(db, hb, N * sizeof(float)));

    int n = N;
    void *args[] = { &da, &db, &dc, &n };
    CK(cuLaunchKernel(fn, (N + 255) / 256, 1, 1, 256, 1, 1, 0, NULL, args, NULL));
    CK(cuCtxSynchronize());
    CK(cuMemcpyDtoH(hc, dc, N * sizeof(float)));

    double sum = 0;
    for (int i = 0; i < N; i++) sum += hc[i];
    double expect = 0;
    for (int i = 0; i < N; i++) expect += (double)i * 3.0;
    printf("vector-add sum=%.1f expect=%.1f -> %s\n", sum, expect, sum == expect ? "PASS" : "FAIL");
    if (sum != expect) return 1;
    printf("ALL OK\n");
    return 0;
}
