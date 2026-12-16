// SPDX-License-Identifier: MIT
/* Host render of kernel-open/nvidia/procfs_params.h; tests/offline/test_procfs_params.py compares the output
 * against the goldens next to this file. */
#define NV_RS_PROCFS_PARAMS_FIXTURE
#include "../../kernel-open/nvidia/procfs_params.h"

#include <string.h>

int main(int argc, char **argv)
{
    /* nvdriver's module defaults: NVreg_EnableMSI=1, unpriv_profiling=1, nvlink=1, enable_resizable_bar=1. */
    struct nv_rs_proc_params_live live = {
        .enable_msi = 1,
        .unpriv_profiling = true,
        .nvlink = true,
        .enable_resizable_bar = true,
    };
    const char *mode = argc > 1 ? argv[1] : "";

    if (strcmp(mode, "default") == 0) {
        nv_rs_proc_params_render(stdout, &live);
    } else if (strcmp(mode, "stock-options") == 0) {
        /* The nvdriver options set to what stock's defaults mean. */
        live.unpriv_profiling = false;
        live.enable_resizable_bar = false;
        nv_rs_proc_params_render(stdout, &live);
    } else if (strcmp(mode, "options") == 0) {
        live.enable_msi = 0;
        live.unpriv_profiling = false;
        live.nvlink = false;
        live.enable_resizable_bar = false;
        live.registry_dwords = "RMForceP2PType=2;RmLogonRC=0";
        live.registry_dwords_per_device = "pci=0000:01:00.0;EnableMSI=0";
        nv_rs_proc_params_render(stdout, &live);
    } else if (strcmp(mode, "warnings-readme") == 0) {
        fputs(nv_rs_proc_warnings_readme, stdout);
    } else if (strcmp(mode, "patches-readme") == 0) {
        fputs(nv_rs_proc_patches_readme, stdout);
    } else {
        fprintf(stderr, "usage: %s default|stock-options|options|warnings-readme|patches-readme\n", argv[0]);
        return 2;
    }
    return 0;
}
