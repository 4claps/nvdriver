/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_PLATFORM_DRIVER_H
#define NV_RS_PLATFORM_DRIVER_H
#ifndef NV_RS_PLATFORM_HOST_FIXTURE
#include <linux/types.h>
#else
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#endif

#define NV_RS_GV11B_BOOT42_CHIP_MASK 0x3ffU
#define NV_RS_GV11B_BOOT42_CHIP_ID   0x15bU
/* Synthetic BDF 0xffff:00:00.0 for a single integrated GV11B SoC platform GPU;
 * SoCs using this path are not expected to host a real PCI domain 0xffff. */
#define NV_RS_PLAT_DOMAIN            0xffffU
#define NV_RS_PLAT_BUS               0U
#define NV_RS_PLAT_SLOT              0U
#define NV_RS_PLAT_FUNC              0U
#define NV_RS_PLAT_GPU_ID            (((NV_RS_PLAT_DOMAIN) << 16) | ((NV_RS_PLAT_BUS) << 8) | (NV_RS_PLAT_SLOT))
#define NV_RS_GV11B_PCI_VENDOR       0x10deU
#define NV_RS_GV11B_PCI_DEVICE       0x015bU

#define NV_RS_PMC_INTR_0_OFF            0x100U
#define NV_RS_PMC_INTR_1_OFF            0x104U
#define NV_RS_PMC_INTR_EN_0_OFF         0x140U
#define NV_RS_PMC_INTR_EN_1_OFF         0x144U
#define NV_RS_PMC_INTR_EN_SET_0         0x160U
#define NV_RS_PMC_INTR_EN_SET_1         0x164U
#define NV_RS_PMC_INTR_EN_CLEAR_0       0x180U
#define NV_RS_PMC_INTR_EN_CLEAR_1       0x184U
#define NV_RS_PMC_INTR_EN_CLEAR_ALL     0xffffffffU
#define NV_RS_PBUS_BIND_STATUS_OFF      0x1710U
#define NV_RS_PBUS_BIND_STATUS_BAR2_MASK 0xcU
#define NV_RS_PBUS_BAR2_BLOCK_OFF       0x1714U
#define NV_RS_PBUS_BAR2_BLOCK_MODE_BIT  0x80000000U
#define NV_RS_GV11B_INST_BLOCK_BYTES    4096U
#define NV_RS_GV11B_FW_COUNT            10U
/* FB bring-up sysmem pages: FB flush page and MMU debug write/read buffers (4 KiB each). */
#define NV_RS_GV11B_FB_PAGE_BYTES       4096U
/*
 * Ceiling for the non-WPR LS blob allocation (also clamped to the WPR1 size, which
 * the blob must fit). FECS/GPCCS BL + inst + data are bounded by the 64 KiB falcon
 * IMEM/DMEM windows, so two falcons plus headers stay well below this.
 */
#define NV_RS_GV11B_LS_BLOB_MAX_BYTES (1024U * 1024U)
#define NV_RS_GV11B_ECC_STATUS_WORDS    8U

/*
 * GV11B firmware bundle in load order; must match nv_rs_core::gpu::gv11b_fw::Gv11bFwFile.
 * The GR netlist is the silicon-signed NETD image (NETA is the simulation netlist).
 */
#define NV_RS_GV11B_FW_FILES(X)      \
    X("gv11b/acr_ucode_prod.bin")    \
    X("gv11b/pmu_bl.bin")            \
    X("gv11b/pmu_sig.bin")           \
    X("gv11b/gpmu_ucode_desc.bin")   \
    X("gv11b/gpmu_ucode_image.bin")  \
    X("gv11b/fecs.bin")              \
    X("gv11b/fecs_sig.bin")          \
    X("gv11b/gpccs.bin")             \
    X("gv11b/gpccs_sig.bin")         \
    X("gv11b/NETD_img.bin")

/* Index of each NV_RS_GV11B_FW_FILES entry. */
enum nv_rs_gv11b_fw_idx {
    NV_RS_GV11B_FW_ACR,
    NV_RS_GV11B_FW_PMU_BL,
    NV_RS_GV11B_FW_PMU_SIG,
    NV_RS_GV11B_FW_PMU_DESC,
    NV_RS_GV11B_FW_PMU_IMAGE,
    NV_RS_GV11B_FW_FECS,
    NV_RS_GV11B_FW_FECS_SIG,
    NV_RS_GV11B_FW_GPCCS,
    NV_RS_GV11B_FW_GPCCS_SIG,
    NV_RS_GV11B_FW_NETLIST,
};
_Static_assert(NV_RS_GV11B_FW_NETLIST + 1 == NV_RS_GV11B_FW_COUNT,
               "nv_rs_gv11b_fw_idx must cover NV_RS_GV11B_FW_FILES");

/*
 * Rust FFI structs (src/nvidia/kernel/gv11b_platform.rs); sizes are asserted on
 * both sides.
 */
struct nv_rs_gv11b_regio {
    void *ctx;
    int (*read32)(void *ctx, u32 offset, u32 *value);
    int (*write32)(void *ctx, u32 offset, u32 value);
    void (*delay_us)(u32 us);
};

struct nv_rs_gv11b_fb_cfg {
    u64 flush_dma;
    u64 debug_wr_dma;
    u64 debug_rd_dma;
    u8 coherent;
};

struct nv_rs_gv11b_sec_state {
    u64 wpr1_start;
    u64 wpr1_end;
    u8 priv_sec_en;
    u8 sec_debug_en;
    u8 debug_mode;
    u8 wpr1_valid;
};

struct nv_rs_gv11b_ls_fw {
    const u8 *fecs;
    size_t fecs_len;
    const u8 *fecs_sig;
    size_t fecs_sig_len;
    const u8 *gpccs;
    size_t gpccs_len;
    const u8 *gpccs_sig;
    size_t gpccs_sig_len;
    const u8 *netlist;
    size_t netlist_len;
};

struct nv_rs_gv11b_acr_status {
    u32 mailbox0;
    u32 mailbox1;
    u32 bar0_error;
    u32 ecc_status;
};

struct nv_rs_gv11b_gr_state {
    u32 image_size;
    u32 zcull_size;
    u32 preempt_size;
    u32 pm_size;
    u32 ecc_status[NV_RS_GV11B_ECC_STATUS_WORDS];
    u32 fecs_ecc_corrected;
    u32 fecs_ecc_uncorrected;
    u8 ecc_enabled;
};

_Static_assert(sizeof(struct nv_rs_gv11b_fb_cfg) == 32, "nv_rs_gv11b_fb_cfg ABI");
_Static_assert(sizeof(struct nv_rs_gv11b_sec_state) == 24, "nv_rs_gv11b_sec_state ABI");
_Static_assert(sizeof(struct nv_rs_gv11b_acr_status) == 16, "nv_rs_gv11b_acr_status ABI");
_Static_assert(sizeof(struct nv_rs_gv11b_gr_state) == 60, "nv_rs_gv11b_gr_state ABI");

struct nv_rs_platform_gpu;

int nv_rs_platform_driver_register(void);
void nv_rs_platform_driver_unregister(void);

static inline bool nv_rs_platform_is_gv11b(u32 boot42)
{
    return ((boot42 >> 20) & NV_RS_GV11B_BOOT42_CHIP_MASK) == NV_RS_GV11B_BOOT42_CHIP_ID;
}

bool nv_rs_platform_is_removed(struct nv_rs_platform_gpu *g);
int nv_rs_platform_read32(struct nv_rs_platform_gpu *g, u64 offset, u32 *value);
int nv_rs_platform_write32(struct nv_rs_platform_gpu *g, u64 offset, u32 value);
int nv_rs_platform_bar0_info(struct nv_rs_platform_gpu *g, u64 *physical, u64 *bytes);
u32 nv_rs_platform_boot0(const struct nv_rs_platform_gpu *g);
u32 nv_rs_platform_boot42(const struct nv_rs_platform_gpu *g);
int nv_rs_platform_irq_stall(const struct nv_rs_platform_gpu *g);
int nv_rs_platform_irq_nonstall(const struct nv_rs_platform_gpu *g);
unsigned int nv_rs_platform_dma_bits(const struct nv_rs_platform_gpu *g);
int nv_rs_platform_load_gv11b_fw(struct nv_rs_platform_gpu *g);
void nv_rs_platform_release_gv11b_fw(struct nv_rs_platform_gpu *g);
int nv_rs_platform_alloc_inst_block(struct nv_rs_platform_gpu *g, u64 *dma_out, u32 *bar2_reg_out);
void nv_rs_platform_free_inst_block(struct nv_rs_platform_gpu *g);
int nv_rs_platform_bind_bar2(struct nv_rs_platform_gpu *g);
int nv_rs_platform_irq_register(struct nv_rs_platform_gpu *g);
void nv_rs_platform_irq_unregister(struct nv_rs_platform_gpu *g);
unsigned long nv_rs_platform_irq_count(const struct nv_rs_platform_gpu *g);
int nv_rs_platform_fb_bringup(struct nv_rs_platform_gpu *g);
int nv_rs_platform_acr_bringup(struct nv_rs_platform_gpu *g);
int nv_rs_platform_gr_bringup(struct nv_rs_platform_gpu *g);
#endif
