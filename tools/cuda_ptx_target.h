/* Retargets the inline sm_70 PTX of the CUDA parity tools to the device they run on. */
#ifndef CUDA_PTX_TARGET_H
#define CUDA_PTX_TARGET_H

#include <dlfcn.h>
#include <string.h>

/* Volta and newer load sm_70 PTX unchanged. Pre-Volta GPUs (Maxwell sm_5x, Pascal sm_6x)
 * reject a .target above their own arch (cuModuleLoadData -> CUDA_ERROR_INVALID_PTX), so for
 * them the two digits of the .target line are lowered in place. Calling it twice is harmless. */
static void ptx_retarget(char *ptx, int cc_major, int cc_minor) {
    static const char tgt[] = ".target sm_70\n";
    if (cc_major >= 7 || cc_major < 1 || cc_minor < 0 || cc_minor > 9)
        return;
    char *t = strstr(ptx, tgt);
    if (t) {
        t[sizeof(".target sm_") - 1] = (char)('0' + cc_major);
        t[sizeof(".target sm_")] = (char)('0' + cc_minor);
    }
}

/* Same, for a CUDA device ordinal; needs cuInit. Leaves the PTX alone if the query fails. */
static inline void ptx_retarget_for_device(char *ptx, int dev) {
    void *libcuda = dlopen("libcuda.so.1", RTLD_NOW);
    if (!libcuda)
        libcuda = dlopen("libcuda.so", RTLD_NOW);
    if (!libcuda)
        return;
    int (*get_attr)(int *, int, int) = (int (*)(int *, int, int))dlsym(libcuda, "cuDeviceGetAttribute");
    int major = 0, minor = 0;
    if (get_attr && get_attr(&major, 75 /* COMPUTE_CAPABILITY_MAJOR */, dev) == 0 &&
        get_attr(&minor, 76 /* COMPUTE_CAPABILITY_MINOR */, dev) == 0)
        ptx_retarget(ptx, major, minor);
    dlclose(libcuda);
}

#endif
