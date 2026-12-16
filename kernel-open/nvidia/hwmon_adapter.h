/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_HWMON_ADAPTER_H
#define NV_RS_HWMON_ADAPTER_H

#include <linux/types.h>

struct device;
struct pci_dev;

/* Bitmask bits for nv_rs_hwmon_sample::valid_mask (must match gpu::hwmon_telemetry). */
#define NV_RS_HWMON_VALID_TEMP      (1u << 0)
#define NV_RS_HWMON_VALID_TEMP_MAX  (1u << 1)
#define NV_RS_HWMON_VALID_TEMP_CRIT (1u << 2)
#define NV_RS_HWMON_VALID_POWER     (1u << 3)
#define NV_RS_HWMON_VALID_POWER_CAP (1u << 4)
#define NV_RS_HWMON_VALID_VOLT      (1u << 5)
#define NV_RS_HWMON_VALID_GPC_CLK   (1u << 6)
#define NV_RS_HWMON_VALID_MEM_CLK   (1u << 7)
#define NV_RS_HWMON_VALID_GPU_UTIL  (1u << 8)
#define NV_RS_HWMON_VALID_MEM_UTIL  (1u << 9)
#define NV_RS_HWMON_VALID_PSTATE    (1u << 10)

/* Layout-identical to Rust `nv_rs_core::gpu::hwmon_telemetry::HwmonSample` (56 bytes). */
struct nv_rs_hwmon_sample {
    u32 valid_mask;
    s32 temp_mc;
    s32 temp_max_mc;
    s32 temp_crit_mc;
    u64 power_uw;
    u64 power_cap_uw;
    u32 volt_mv;
    u32 gpc_mhz;
    u32 mem_mhz;
    u32 gpu_util_pct;
    u32 mem_util_pct;
    u32 pstate;
};

/* Optional on-demand telemetry poll callback for platform/non-GSP GPUs. */
typedef int (*nv_rs_hwmon_poll_fn)(void *cookie, struct nv_rs_hwmon_sample *out);

/* Register/unregister a standard Linux /sys/class/hwmon sensor node per GPU. */
int nv_rs_hwmon_register_dev(struct device *dev, u32 gpu_id);
int nv_rs_hwmon_register_dev_poll(struct device *dev, u32 gpu_id,
                                  nv_rs_hwmon_poll_fn poll_fn, void *cookie);
void nv_rs_hwmon_unregister_dev(struct device *dev);
int nv_rs_hwmon_register(struct pci_dev *pdev);
void nv_rs_hwmon_unregister(struct pci_dev *pdev);

/* Called from Rust 1 Hz live telemetry tick (GV100) to publish fresh readings to hwmon. */
void nv_rs_hwmon_update(u32 gpu_id,
                        u32 temp_c,
                        u32 power_mw,
                        u32 volt_uv,
                        u32 gpc_mhz,
                        u32 mem_mhz,
                        u32 gpu_util_pct,
                        u32 mem_util_pct);

/* Explicitly invalidate the cached memory-clock channel when GV100 loses HBM verification. */
void nv_rs_hwmon_invalidate_mem_clk(u32 gpu_id);

/* Called from Rust GSP-RM control mirroring (zero extra RPCs) to publish partial/full snapshots. */
void nv_rs_hwmon_update_sample(u32 gpu_id, const struct nv_rs_hwmon_sample *sample);

/* Update per-GPU power cap and thermal limits (non-zero arguments replace current values). */
void nv_rs_hwmon_set_limits(u32 gpu_id,
                            u32 power_cap_mw,
                            u32 temp_max_c,
                            u32 temp_crit_c);

/* Record completion of a full telemetry poll so on-demand sysfs reads observe the cooldown. */
void nv_rs_hwmon_mark_polled(u32 gpu_id);

#endif
