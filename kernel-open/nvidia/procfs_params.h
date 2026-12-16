/* SPDX-License-Identifier: MIT */
/* Text of /proc/driver/nvidia/params and of the README files in /proc/driver/nvidia/{warnings,patches}.
 *
 * Layout reference: stock 580 nv-procfs.c (nv_procfs_read_params, nv_procfs_init) and the nv_parms table
 * in nv-reg.h (580.196.07). params is every nv_parms entry in table order as "<name>: <u32>", then the
 * seven string parameters as "<name>: \"<value>\"". Stock prints the module parameter values, so a key
 * prints nvdriver's own option where nvdriver has an equivalent (see nv_rs_proc_params_live) and stock's
 * default where nvdriver has no such option. ModifyDeviceFiles is the one fixed divergence: nvdriver never
 * creates or chmods device files (udev and tools/bind_dev_nodes.sh own the nodes), and libcuda/libnvidia-ml
 * read this key to decide whether to create them.
 *
 * Header-only so tests/procfs-params/fixture.c renders the same text on the host. */
#ifndef NV_RS_PROCFS_PARAMS_H
#define NV_RS_PROCFS_PARAMS_H

#ifdef NV_RS_PROCFS_PARAMS_FIXTURE
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
typedef uint32_t u32;
typedef FILE nv_rs_proc_params_out;
#define nv_rs_proc_params_printf fprintf
#define nv_rs_proc_params_puts(out, s) fputs((s), (out))
#else
#include <linux/seq_file.h>
#include <linux/types.h>
typedef struct seq_file nv_rs_proc_params_out;
#define nv_rs_proc_params_printf seq_printf
#define nv_rs_proc_params_puts seq_puts
#endif

/* nvdriver options with a stock equivalent. */
struct nv_rs_proc_params_live {
    u32 enable_msi;                         /* NVreg_EnableMSI -> EnableMSI */
    bool unpriv_profiling;                  /* unpriv_profiling -> RmProfilingAdminOnly (inverted) */
    bool nvlink;                            /* nvlink -> NvLinkDisable (inverted) */
    bool enable_resizable_bar;              /* enable_resizable_bar -> EnableResizableBar */
    const char *registry_dwords;            /* NVreg_RegistryDwords */
    const char *registry_dwords_per_device; /* NVreg_RegistryDwordsPerDevice */
};

enum nv_rs_proc_param_source {
    NV_RS_PROC_PARAM_FIXED,
    NV_RS_PROC_PARAM_ENABLE_MSI,
    NV_RS_PROC_PARAM_PROFILING_ADMIN_ONLY,
    NV_RS_PROC_PARAM_NVLINK_DISABLE,
    NV_RS_PROC_PARAM_RESIZABLE_BAR,
};

struct nv_rs_proc_param {
    const char *name;
    u32 value; /* printed for NV_RS_PROC_PARAM_FIXED */
    enum nv_rs_proc_param_source source;
};

/* Stock nv_parms order. Fixed values are stock's defaults (nv-reg.h NV_DEFINE_REG_ENTRY*), except
 * ModifyDeviceFiles (see above). */
static const struct nv_rs_proc_param nv_rs_proc_params[] = {
    { "ResmanDebugLevel", 0xffffffffu, NV_RS_PROC_PARAM_FIXED },
    { "RmLogonRC", 1, NV_RS_PROC_PARAM_FIXED },
    { "ModifyDeviceFiles", 0, NV_RS_PROC_PARAM_FIXED },
    { "DeviceFileUID", 0, NV_RS_PROC_PARAM_FIXED },
    { "DeviceFileGID", 0, NV_RS_PROC_PARAM_FIXED },
    { "DeviceFileMode", 0666, NV_RS_PROC_PARAM_FIXED },
    { "InitializeSystemMemoryAllocations", 1, NV_RS_PROC_PARAM_FIXED },
    { "UsePageAttributeTable", 0xffffffffu, NV_RS_PROC_PARAM_FIXED },
    { "EnableMSI", 1, NV_RS_PROC_PARAM_ENABLE_MSI },
    { "EnablePCIeGen3", 0, NV_RS_PROC_PARAM_FIXED },
    { "MemoryPoolSize", 0, NV_RS_PROC_PARAM_FIXED },
    { "KMallocHeapMaxSize", 0, NV_RS_PROC_PARAM_FIXED },
    { "VMallocHeapMaxSize", 0, NV_RS_PROC_PARAM_FIXED },
    { "IgnoreMMIOCheck", 0, NV_RS_PROC_PARAM_FIXED },
    { "EnableStreamMemOPs", 0, NV_RS_PROC_PARAM_FIXED },
    { "EnableUserNUMAManagement", 1, NV_RS_PROC_PARAM_FIXED },
    { "NvLinkDisable", 0, NV_RS_PROC_PARAM_NVLINK_DISABLE },
    { "RmProfilingAdminOnly", 1, NV_RS_PROC_PARAM_PROFILING_ADMIN_ONLY },
    { "PreserveVideoMemoryAllocations", 0, NV_RS_PROC_PARAM_FIXED },
    { "EnableS0ixPowerManagement", 0, NV_RS_PROC_PARAM_FIXED },
    { "S0ixPowerManagementVideoMemoryThreshold", 256, NV_RS_PROC_PARAM_FIXED },
    { "DynamicPowerManagement", 3, NV_RS_PROC_PARAM_FIXED },
    { "DynamicPowerManagementVideoMemoryThreshold", 200, NV_RS_PROC_PARAM_FIXED },
    { "RegisterPCIDriver", 1, NV_RS_PROC_PARAM_FIXED },
    { "EnablePCIERelaxedOrderingMode", 0, NV_RS_PROC_PARAM_FIXED },
    { "EnableResizableBar", 0, NV_RS_PROC_PARAM_RESIZABLE_BAR },
    /* 0x12: mode DEFAULT, policy ALLOW_FALLBACK (nv-firmware-registry.h). nvdriver has no option to turn GPU
     * firmware off: ga10x_gsp=0 only selects gsp_bringup's own GSP path. */
    { "EnableGpuFirmware", 0x12, NV_RS_PROC_PARAM_FIXED },
    { "EnableGpuFirmwareLogs", 2, NV_RS_PROC_PARAM_FIXED },
    { "RmNvlinkBandwidthLinkCount", 0, NV_RS_PROC_PARAM_FIXED },
    { "EnableDbgBreakpoint", 0, NV_RS_PROC_PARAM_FIXED },
    { "OpenRmEnableUnsupportedGpus", 1, NV_RS_PROC_PARAM_FIXED },
    { "DmaRemapPeerMmio", 1, NV_RS_PROC_PARAM_FIXED },
    /* nvdriver serves the profile default, 2048, to GET_FEATURES (rmapi/system.rs imex_channel_count). */
    { "ImexChannelCount", 2048, NV_RS_PROC_PARAM_FIXED },
    { "CreateImexChannel0", 0, NV_RS_PROC_PARAM_FIXED },
    { "GrdmaPciTopoCheckOverride", 0, NV_RS_PROC_PARAM_FIXED },
};

#define NV_RS_PROC_PARAMS_COUNT (sizeof(nv_rs_proc_params) / sizeof(nv_rs_proc_params[0]))

static inline u32 nv_rs_proc_param_value(const struct nv_rs_proc_param *p,
                                         const struct nv_rs_proc_params_live *live)
{
    switch (p->source) {
    case NV_RS_PROC_PARAM_ENABLE_MSI:
        return live->enable_msi;
    case NV_RS_PROC_PARAM_PROFILING_ADMIN_ONLY:
        return live->unpriv_profiling ? 0u : 1u;
    case NV_RS_PROC_PARAM_NVLINK_DISABLE:
        return live->nvlink ? 0u : 1u;
    case NV_RS_PROC_PARAM_RESIZABLE_BAR:
        return live->enable_resizable_bar ? 1u : 0u;
    case NV_RS_PROC_PARAM_FIXED:
    default:
        return p->value;
    }
}

static inline void nv_rs_proc_params_render(nv_rs_proc_params_out *out,
                                            const struct nv_rs_proc_params_live *live)
{
    unsigned int i;

    for (i = 0; i < NV_RS_PROC_PARAMS_COUNT; i++)
        nv_rs_proc_params_printf(out, "%s: %u\n", nv_rs_proc_params[i].name,
                                 nv_rs_proc_param_value(&nv_rs_proc_params[i], live));
    /* nvdriver has no CoherentGPUMemoryMode, RmMsg, GpuBlacklist, TemporaryFilePath or ExcludedGpus
     * option; stock's default for each is NULL, printed as "". */
    nv_rs_proc_params_puts(out, "CoherentGPUMemoryMode: \"\"\n");
    nv_rs_proc_params_printf(out, "RegistryDwords: \"%s\"\n",
                             live->registry_dwords ? live->registry_dwords : "");
    nv_rs_proc_params_printf(out, "RegistryDwordsPerDevice: \"%s\"\n",
                             live->registry_dwords_per_device ? live->registry_dwords_per_device : "");
    nv_rs_proc_params_puts(out, "RmMsg: \"\"\n"
                                "GpuBlacklist: \"\"\n"
                                "TemporaryFilePath: \"\"\n"
                                "ExcludedGpus: \"\"\n");
}

/* Stock nv-procfs.c __README_warning and __README_patches. nvdriver logs no warning files and carries no
 * official NVIDIA patches, so each directory holds only its README, as on an unpatched stock install. */
static const char nv_rs_proc_warnings_readme[] =
    "The NVIDIA graphics driver tries to detect potential problems\n"
    "with the host system and warns about them using the system's\n"
    "logging mechanisms. Important warning message are also logged\n"
    "to dedicated text files in this directory.\n";

static const char nv_rs_proc_patches_readme[] =
    "The NVIDIA graphics driver's kernel interface files can be\n"
    "patched to improve compatibility with new Linux kernels or to\n"
    "fix bugs in these files. When applied, each official patch\n"
    "provides a short text file with a short description of itself\n"
    "in this directory.\n";

#endif
