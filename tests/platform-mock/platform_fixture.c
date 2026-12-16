// SPDX-License-Identifier: MIT
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NV_RS_PLATFORM_HOST_FIXTURE 1
#include "platform_driver.c"

static inline int nv_rs_mock_fire_irq(unsigned int idx)
{
    irqreturn_t rc;
    if (idx >= 2 || !nv_rs_mock_irqs[idx].active || !nv_rs_mock_irqs[idx].top)
        return -ENOENT;
    rc = nv_rs_mock_irqs[idx].top(nv_rs_mock_irqs[idx].irq, nv_rs_mock_irqs[idx].dev_id);
    if (rc == IRQ_WAKE_THREAD && nv_rs_mock_irqs[idx].thread)
        return nv_rs_mock_irqs[idx].thread(nv_rs_mock_irqs[idx].irq, nv_rs_mock_irqs[idx].dev_id);
    return rc;
}

static inline void nv_rs_mock_run_pending_works(void)
{
    unsigned int i;
    bool ran;

    do {
        ran = false;
        for (i = 0; i < NV_RS_MOCK_WORK_SLOTS; i++) {
            struct work_struct *w = nv_rs_mock_pending_works[i];

            if (w && w->delay == 0UL) {
                nv_rs_mock_pending_works[i] = NULL;
                w->pending = false;
                if (w->func)
                    w->func(w);
                ran = true;
            }
        }
    } while (ran);
}

static inline void nv_rs_mock_run_delayed_works(void)
{
    struct work_struct *batch[NV_RS_MOCK_WORK_SLOTS];
    unsigned int i;

    for (i = 0; i < NV_RS_MOCK_WORK_SLOTS; i++) {
        struct work_struct *w = nv_rs_mock_pending_works[i];

        batch[i] = NULL;
        if (w && w->delay > 0UL) {
            nv_rs_mock_pending_works[i] = NULL;
            w->pending = false;
            w->delay = 0UL;
            batch[i] = w;
        }
    }
    for (i = 0; i < NV_RS_MOCK_WORK_SLOTS; i++) {
        if (batch[i] && batch[i]->func)
            batch[i]->func(batch[i]);
    }
}

static struct generic_pm_domain *nv_rs_mock_hook_genpd;
static void nv_rs_mock_fire_off_before_resume(struct device *dev)
{
    (void)dev;
    if (nv_rs_mock_hook_genpd) {
        nv_rs_mock_genpd_notify_all(nv_rs_mock_hook_genpd, GENPD_NOTIFY_OFF);
        nv_rs_mock_hook_genpd = NULL;
    }
}

static inline void nv_rs_mock_fire_genpd_off(struct generic_pm_domain *genpd)
{
    nv_rs_mock_genpd_notify_all(genpd, GENPD_NOTIFY_OFF);
    nv_rs_mock_run_pending_works();
}

/* Host shims for testing rmapi_plat_io.h directly alongside platform_driver.c. */
typedef int64_t loff_t;
typedef unsigned int vm_fault_t;
#define PAGE_SHIFT 12
#define PAGE_SIZE (1ULL << PAGE_SHIFT)
#define MAX_LFS_FILESIZE ((loff_t)0x7fffffffffffffffLL)
#define VM_FAULT_NOPAGE 0x0100U
#define VM_FAULT_SIGBUS 0x0002U
#define NV_RS_RMAPI_MAX_GPUS 32
#define DEFINE_MUTEX(name) struct mutex name = { 0 }

struct list_head { struct list_head *next, *prev; };
#define LIST_HEAD(name) struct list_head name = { &(name), &(name) }
static inline void list_add_tail(struct list_head *new_entry, struct list_head *head)
{
    struct list_head *prev = head->prev;
    prev->next = new_entry;
    new_entry->prev = prev;
    new_entry->next = head;
    head->prev = new_entry;
}
static inline void list_del_init(struct list_head *entry)
{
    entry->prev->next = entry->next;
    entry->next->prev = entry->prev;
    entry->next = entry;
    entry->prev = entry;
}
static inline int list_empty(const struct list_head *head) { return head->next == head; }
#define list_for_each_entry(pos, head, member) \
    for (pos = container_of((head)->next, __typeof__(*pos), member); \
         &pos->member != (head); \
         pos = container_of(pos->member.next, __typeof__(*pos), member))
#define list_for_each_entry_safe(pos, n, head, member) \
    for (pos = container_of((head)->next, __typeof__(*pos), member), \
         n = container_of(pos->member.next, __typeof__(*pos), member); \
         &pos->member != (head); \
         pos = n, n = container_of(n->member.next, __typeof__(*pos), member))

struct address_space { int dummy; };
struct file { struct address_space *f_mapping; int refs; };
static inline struct file *nv_rs_plat_io_try_get_file(struct file *f)
{
    if (f->refs <= 0)
        return NULL;
    f->refs++;
    return f;
}
static inline void fput(struct file *f) { f->refs--; }

struct vm_area_struct;
struct vm_fault { struct vm_area_struct *vma; unsigned long address; unsigned long pgoff; };
struct vm_operations_struct {
    void (*open)(struct vm_area_struct *);
    void (*close)(struct vm_area_struct *);
    vm_fault_t (*fault)(struct vm_fault *);
};
struct vm_area_struct {
    unsigned long vm_start;
    unsigned long vm_end;
    unsigned long vm_pgoff;
    unsigned long vm_page_prot;
    void *vm_private_data;
    const struct vm_operations_struct *vm_ops;
};

static int nv_rs_mock_vma_allocs;
static void *nv_rs_mock_vma_alloc(size_t sz)
{
    nv_rs_mock_vma_allocs++;
    return calloc(1, sz);
}
static void nv_rs_mock_vma_free(void *p)
{
    if (p) {
        nv_rs_mock_vma_allocs--;
        free(p);
    }
}
#undef kzalloc
#undef kfree
#define kzalloc(sz, flags) ((void)(flags), nv_rs_mock_vma_alloc(sz))
#define kfree(p) nv_rs_mock_vma_free(p)

static int nv_rs_mock_pfn_inserts;
static unsigned long nv_rs_mock_last_pfn;
static vm_fault_t vmf_insert_pfn_prot(struct vm_area_struct *vma, unsigned long addr,
                                      unsigned long pfn, unsigned long prot)
{
    (void)vma;
    (void)addr;
    (void)prot;
    nv_rs_mock_pfn_inserts++;
    nv_rs_mock_last_pfn = pfn;
    return VM_FAULT_NOPAGE;
}

static struct {
    struct address_space *mapping;
    loff_t start;
    loff_t len;
} nv_rs_mock_zaps[8];
static int nv_rs_mock_zap_count;
static void unmap_mapping_range(struct address_space *mapping, loff_t holebegin,
                                loff_t holelen, int even_cows)
{
    (void)even_cows;
    assert(nv_rs_mock_zap_count < 8);
    nv_rs_mock_zaps[nv_rs_mock_zap_count].mapping = mapping;
    nv_rs_mock_zaps[nv_rs_mock_zap_count].start = holebegin;
    nv_rs_mock_zaps[nv_rs_mock_zap_count].len = holelen;
    nv_rs_mock_zap_count++;
}

static bool nv_rs_mock_plat_node_is_live;
static unsigned int nv_rs_mock_plat_node_gen = 1;
static bool nv_rs_rmapi_plat_node_live(int gpu, unsigned int generation)
{
    return gpu == 0 && nv_rs_mock_plat_node_is_live && generation == nv_rs_mock_plat_node_gen;
}

#include "rmapi_plat_io.h"

static void test_platform_io_vma_revocation(void)
{
    struct address_space mapping = { 0 };
    struct file f = { .f_mapping = &mapping, .refs = 1 };
    struct vm_area_struct vma1 = { .vm_start = 0x10000, .vm_end = 0x12000 };
    struct vm_area_struct vma2 = { .vm_start = 0x20000, .vm_end = 0x21000 };
    struct vm_area_struct vma1_copy;
    struct vm_area_struct vma_bad = { .vm_start = 0x30000, .vm_end = 0x31000 };
    struct file f_orphan = { .f_mapping = &mapping, .refs = 1 };
    struct vm_area_struct vma_orphan = { .vm_start = 0x40000, .vm_end = 0x41000 };
    struct vm_fault vmf;
    int zaps_before;

    nv_rs_mock_plat_node_is_live = true;
    nv_rs_mock_plat_node_gen = 7;

    /* Map platform IO and touch page 1 while live. */
    assert(nv_rs_rmapi_plat_io_mmap_setup(&f, &vma1, 0, 7, 0x17000000ULL, 0x2000) == 0);
    assert(vma1.vm_pgoff >= (1UL << 20));
    assert(vma1.vm_ops == &nv_rs_rmapi_plat_io_vm_operations);
    vmf = (struct vm_fault){ .vma = &vma1, .address = vma1.vm_start + PAGE_SIZE, .pgoff = vma1.vm_pgoff + 1 };
    assert(vma1.vm_ops->fault(&vmf) == VM_FAULT_NOPAGE);
    assert(nv_rs_mock_pfn_inserts == 1);
    assert(nv_rs_mock_last_pfn == ((0x17000000ULL + PAGE_SIZE) >> PAGE_SHIFT));

    /* Fork/copy VMA then close original: copied VMA stays active while live. */
    vma1_copy = vma1;
    vma1_copy.vm_ops->open(&vma1_copy);
    vma1.vm_ops->close(&vma1);
    vmf = (struct vm_fault){ .vma = &vma1_copy, .address = vma1_copy.vm_start, .pgoff = vma1_copy.vm_pgoff };
    assert(vma1_copy.vm_ops->fault(&vmf) == VM_FAULT_NOPAGE);
    assert(nv_rs_mock_pfn_inserts == 2);
    assert(nv_rs_mock_last_pfn == (0x17000000ULL >> PAGE_SHIFT));

    /* Second mapping admitted just before removal (never faulted yet, racing remove). */
    assert(nv_rs_rmapi_plat_io_mmap_setup(&f, &vma2, 0, 7, 0x17004000ULL, 0x1000) == 0);

    /* Remove device and revoke platform IO VMAs before quiesce. */
    nv_rs_mock_plat_node_is_live = false;
    nv_rs_rmapi_revoke_gpu_plat_io(0, 7);
    assert(f.refs == 1);
    assert(nv_rs_mock_zap_count == 2);
    assert(nv_rs_mock_zaps[0].mapping == &mapping &&
           nv_rs_mock_zaps[0].start == (loff_t)vma1_copy.vm_pgoff * (loff_t)PAGE_SIZE &&
           nv_rs_mock_zaps[0].len == 0x2000);
    assert(nv_rs_mock_zaps[1].mapping == &mapping &&
           nv_rs_mock_zaps[1].start == (loff_t)vma2.vm_pgoff * (loff_t)PAGE_SIZE &&
           nv_rs_mock_zaps[1].len == 0x1000);

    /* Existing copied mapping and unfaulted racing mapping both lose access on fault. */
    vmf = (struct vm_fault){ .vma = &vma1_copy, .address = vma1_copy.vm_start, .pgoff = vma1_copy.vm_pgoff };
    assert(vma1_copy.vm_ops->fault(&vmf) == VM_FAULT_SIGBUS);
    vmf = (struct vm_fault){ .vma = &vma2, .address = vma2.vm_start, .pgoff = vma2.vm_pgoff };
    assert(vma2.vm_ops->fault(&vmf) == VM_FAULT_SIGBUS);
    assert(nv_rs_mock_pfn_inserts == 2);

    /* New mmap fails after removal or with stale generation without leaking tracking state. */
    assert(nv_rs_rmapi_plat_io_mmap_setup(&f, &vma_bad, 0, 7, 0x17000000ULL, 0x1000) == -ENODEV);
    nv_rs_mock_plat_node_is_live = true;
    nv_rs_mock_plat_node_gen = 8;
    assert(nv_rs_rmapi_plat_io_mmap_setup(&f, &vma_bad, 0, 7, 0x17000000ULL, 0x1000) == -ENODEV);

    /* Close remaining VMAs and confirm complete list & allocation cleanup. */
    vma1_copy.vm_ops->close(&vma1_copy);
    vma2.vm_ops->close(&vma2);
    assert(list_empty(&nv_rs_rmapi_plat_io_vmas));
    assert(nv_rs_mock_vma_allocs == 0);

    /* Simulate a pre-rework mmap failure freeing the VMA without vm_ops->close:
     * revoke skips the dying file (refs == 0) safely, and ->release cleans up. */
    assert(nv_rs_rmapi_plat_io_mmap_setup(&f_orphan, &vma_orphan, 0, 8, 0x17008000ULL, 0x1000) == 0);
    assert(nv_rs_mock_vma_allocs == 1);
    f_orphan.refs = 0;
    zaps_before = nv_rs_mock_zap_count;
    nv_rs_rmapi_revoke_gpu_plat_io(0, 8);
    assert(f_orphan.refs == 0);
    assert(nv_rs_mock_zap_count == zaps_before);
    nv_rs_rmapi_plat_io_release_file(&f_orphan);
    assert(list_empty(&nv_rs_rmapi_plat_io_vmas));
    assert(nv_rs_mock_vma_allocs == 0);
}

static const u32 *nv_rs_mock_bar2_addr;
static u32 nv_rs_mock_bar2_read_mask = 0xffffffffU;
static u32 nv_rs_mock_bar2_read_set;
static const struct device *nv_rs_mock_pm_guard_dev;
static u32 nv_rs_mock_test_readl(const volatile void *addr, u32 raw)
{
    if (nv_rs_mock_pm_guard_dev)
        assert(nv_rs_mock_pm_guard_dev->pm_enabled && nv_rs_mock_pm_guard_dev->pm_usage > 0);
    if (addr == (const volatile void *)nv_rs_mock_bar2_addr)
        return (raw & nv_rs_mock_bar2_read_mask) | nv_rs_mock_bar2_read_set;
    return raw;
}

#define FIX_WPR1_START 0xc9800000ULL
#define FIX_WPR1_END   0xc9a00000ULL
#define FIX_BLOB_SIZE  0x9000U

static u8 fix_fb_pages[3][NV_RS_GV11B_FB_PAGE_BYTES];
static u8 fix_pmu_inst[NV_RS_GV11B_INST_BLOCK_BYTES];
static u8 fix_blob[NV_RS_GV11B_LS_BLOB_MAX_BYTES];

static void bringup_reset_mocks(struct platform_device *pdev, bool priv_sec, bool wpr_valid)
{
    unsigned int i;

    memset(&nv_rs_mock_bringup, 0, sizeof(nv_rs_mock_bringup));
    nv_rs_mock_bringup.fb_publish = true;
    nv_rs_mock_bringup.acr_publish = true;
    nv_rs_mock_bringup.sec.priv_sec_en = priv_sec ? 1U : 0U;
    nv_rs_mock_bringup.sec.wpr1_valid = wpr_valid ? 1U : 0U;
    nv_rs_mock_bringup.sec.wpr1_start = wpr_valid ? FIX_WPR1_START : 0ULL;
    nv_rs_mock_bringup.sec.wpr1_end = wpr_valid ? FIX_WPR1_END : 0ULL;
    nv_rs_mock_bringup.blob_size = FIX_BLOB_SIZE;
    nv_rs_mock_bringup.acr_status.mailbox1 = 0x11U;
    nv_rs_mock_bringup.gr_state.image_size = 0x12000U;
    nv_rs_mock_bringup.gr_state.zcull_size = 0x400U;
    nv_rs_mock_bringup.gr_state.preempt_size = 0x80000U;
    nv_rs_mock_bringup.gr_state.pm_size = 0x2000U;
    /* Slot 0 (BAR2 instance block) is set up by the caller; 1-3 FB, 4 PMU inst, 5 blob. */
    for (i = 0; i < 3; i++)
        pdev->dev.mock_dma[1 + i] = (struct nv_rs_mock_dma_slot){
            .cpu = fix_fb_pages[i], .dma = 0x200000000ULL + i * 0x1000ULL, .cap = sizeof(fix_fb_pages[i]) };
    pdev->dev.mock_dma[4] = (struct nv_rs_mock_dma_slot){
        .cpu = fix_pmu_inst, .dma = 0x210000000ULL, .cap = sizeof(fix_pmu_inst) };
    pdev->dev.mock_dma[5] = (struct nv_rs_mock_dma_slot){
        .cpu = fix_blob, .dma = 0x220000000ULL, .cap = sizeof(fix_blob) };
    pdev->dev.mock_dma_allocs = 0;
    pdev->dev.mock_dma_frees = 0;
    nv_rs_mock_dma_frees_powered = 0;
}

/* A failed bring-up probe must leave nothing behind (optionally except pinned PMU DMA). */
static void bringup_assert_rolled_back(struct platform_device *pdev, struct clk *c_gpu,
                                     struct reset_control *rst, int pinned)
{
    assert(!nv_rs_mock_gpu_in_use);
    assert(nv_rs_mock_fw_held == 0 && nv_rs_mock_kv_live == 0);
    assert(nv_rs_mock_hwmon_registered == 0 && nv_rs_mock_rmapi_registered == 0);
    assert(!nv_rs_mock_irqs[0].active && !nv_rs_mock_irqs[1].active);
    assert(c_gpu->enabled == 0 && rst->deasserted == 0 && !pdev->dev.pm_enabled);
    assert(pdev->dev.mock_dma_allocs - pdev->dev.mock_dma_frees == pinned);
}

static void test_cold_bringup(struct platform_device *pdev, struct clk *c_gpu,
                         struct reset_control *rst, const struct firmware *fw, u32 *bar0)
{
    struct nv_rs_platform_gpu *g;

    pdev->dev.mock_dma_coherent = true;
    pdev->dev.mock_dma[0].live = false;

    /* tegra_gv11b_bringup=5: FB/MMU, PMU HS ACR and GR come up in order. */
    bringup_reset_mocks(pdev, true, true);
    tegra_gv11b_bringup = 5U;
    bar0[NV_RS_MOCK_PROBE_REG / 4] = 0U;
    nv_rs_mock_delay_us = 0;
    assert(nv_rs_platform_probe(pdev) == 0);
    g = (struct nv_rs_platform_gpu *)platform_get_drvdata(pdev);
    assert(g && g->bar2_bound && g->fb_ready && g->acr_done && g->gr_ready);
    assert(nv_rs_mock_bringup.fb_saw_rmapi_unregistered &&
           nv_rs_mock_bringup.acr_saw_rmapi_unregistered &&
           nv_rs_mock_bringup.gr_saw_rmapi_unregistered);
    assert(nv_rs_mock_rmapi_registered == 1 && nv_rs_mock_hwmon_registered == 1);
    assert(nv_rs_mock_bringup.fb_calls == 1 && nv_rs_mock_bringup.compose_calls == 1);
    assert(nv_rs_mock_bringup.acr_calls == 1 && nv_rs_mock_bringup.gr_calls == 1);
    /* regio callbacks route through the locked BAR0 accessors and the delay helper. */
    assert(nv_rs_mock_bringup.fb_regio_ok && nv_rs_mock_bringup.acr_regio_ok &&
           nv_rs_mock_bringup.gr_regio_ok && bar0[NV_RS_MOCK_PROBE_REG / 4] == 0x5a5a0003U);
    assert(nv_rs_mock_delay_us > 0);
    assert(nv_rs_mock_bringup.fb_cfg.flush_dma == pdev->dev.mock_dma[1].dma);
    assert(nv_rs_mock_bringup.fb_cfg.debug_wr_dma == pdev->dev.mock_dma[2].dma);
    assert(nv_rs_mock_bringup.fb_cfg.debug_rd_dma == pdev->dev.mock_dma[3].dma);
    assert(nv_rs_mock_bringup.fb_cfg.coherent == 1U);
    assert(nv_rs_mock_bringup.wpr_start == FIX_WPR1_START && nv_rs_mock_bringup.wpr_end == FIX_WPR1_END);
    assert(nv_rs_mock_bringup.blob_cap == NV_RS_GV11B_LS_BLOB_MAX_BYTES);
    assert(nv_rs_mock_bringup.ls.fecs == fw[NV_RS_GV11B_FW_FECS].data &&
           nv_rs_mock_bringup.ls.fecs_len == fw[NV_RS_GV11B_FW_FECS].size);
    assert(nv_rs_mock_bringup.ls.fecs_sig == fw[NV_RS_GV11B_FW_FECS_SIG].data);
    assert(nv_rs_mock_bringup.ls.gpccs == fw[NV_RS_GV11B_FW_GPCCS].data &&
           nv_rs_mock_bringup.ls.gpccs_len == fw[NV_RS_GV11B_FW_GPCCS].size);
    assert(nv_rs_mock_bringup.ls.gpccs_sig == fw[NV_RS_GV11B_FW_GPCCS_SIG].data);
    assert(nv_rs_mock_bringup.ls.netlist == fw[NV_RS_GV11B_FW_NETLIST].data &&
           nv_rs_mock_bringup.ls.netlist_len == fw[NV_RS_GV11B_FW_NETLIST].size);
    assert(nv_rs_mock_bringup.acr_copy_ok && nv_rs_mock_kv_live == 0);
    assert(nv_rs_mock_bringup.acr_inst_dma == pdev->dev.mock_dma[4].dma);
    assert(nv_rs_mock_bringup.acr_blob_dma == pdev->dev.mock_dma[5].dma);
    assert(nv_rs_mock_bringup.acr_blob_size == FIX_BLOB_SIZE && nv_rs_mock_bringup.acr_coherent == 1U);
    assert(g->acr_status.mailbox1 == 0x11U && g->gr.image_size == 0x12000U);
    assert(pdev->dev.mock_dma_allocs == 6);
    nv_rs_mock_dma_frees_powered = 0;
    nv_rs_platform_remove(pdev);
    bringup_assert_rolled_back(pdev, c_gpu, rst, 0);
    assert(nv_rs_mock_dma_frees_powered == 0);

    /* Non-coherent device selects the non-coherent sysmem aperture for FB and PMU. */
    bringup_reset_mocks(pdev, true, true);
    pdev->dev.mock_dma_coherent = false;
    tegra_gv11b_bringup = 4U;
    assert(nv_rs_platform_probe(pdev) == 0);
    assert(nv_rs_mock_bringup.fb_cfg.coherent == 0U && nv_rs_mock_bringup.acr_coherent == 0U);
    assert(nv_rs_mock_bringup.fb_regio_ok && nv_rs_mock_bringup.acr_regio_ok &&
           !nv_rs_mock_bringup.gr_regio_ok && bar0[NV_RS_MOCK_PROBE_REG / 4] == 0x5a5a0002U);
    assert(nv_rs_mock_bringup.gr_calls == 0);
    nv_rs_platform_remove(pdev);
    bringup_assert_rolled_back(pdev, c_gpu, rst, 0);
    pdev->dev.mock_dma_coherent = true;

    /* FB bring-up failure rolls back the FB pages only after the GPU is powered down. */
    bringup_reset_mocks(pdev, true, true);
    nv_rs_mock_bringup.fb_rc = -ETIMEDOUT;
    tegra_gv11b_bringup = 3U;
    assert(nv_rs_platform_probe(pdev) == -ETIMEDOUT);
    assert(bar0[NV_RS_MOCK_PROBE_REG / 4] == 0x5a5a0001U);
    bringup_assert_rolled_back(pdev, c_gpu, rst, 0);
    assert(nv_rs_mock_dma_frees_powered == 0);

    /* The HS ACR step refuses to run without priv_sec_en or without a firmware-carved WPR1. */
    tegra_gv11b_bringup = 4U;
    bringup_reset_mocks(pdev, false, true);
    assert(nv_rs_platform_probe(pdev) == -EOPNOTSUPP);
    assert(nv_rs_mock_bringup.compose_calls == 0 && nv_rs_mock_bringup.acr_calls == 0);
    bringup_assert_rolled_back(pdev, c_gpu, rst, 0);
    bringup_reset_mocks(pdev, true, false);
    assert(nv_rs_platform_probe(pdev) == -ENODEV);
    assert(nv_rs_mock_bringup.compose_calls == 0 && nv_rs_mock_bringup.acr_calls == 0);
    bringup_assert_rolled_back(pdev, c_gpu, rst, 0);

    /* LS blob compose failure never starts the PMU. */
    bringup_reset_mocks(pdev, true, true);
    nv_rs_mock_bringup.compose_rc = -ENOSPC;
    assert(nv_rs_platform_probe(pdev) == -ENOSPC);
    assert(nv_rs_mock_bringup.acr_calls == 0);
    bringup_assert_rolled_back(pdev, c_gpu, rst, 0);

    /* ACR halted with an error: PMU is quiesced, so every buffer is released. */
    bringup_reset_mocks(pdev, true, true);
    nv_rs_mock_bringup.acr_rc = -EIO;
    nv_rs_mock_bringup.acr_status.mailbox0 = 0x12U;
    assert(nv_rs_platform_probe(pdev) == -EIO);
    assert(nv_rs_mock_bringup.acr_copy_ok);
    bringup_assert_rolled_back(pdev, c_gpu, rst, 0);

    /* ACR -EBUSY with confirmed reset: frees both ACR buffers cleanly (nothing pinned). */
    {
        int dev_refs_base = pdev->dev.mock_dev_refs;

        bringup_reset_mocks(pdev, true, true);
        nv_rs_mock_bringup.acr_rc = -EBUSY;
        assert(nv_rs_platform_probe(pdev) == -EBUSY);
        bringup_assert_rolled_back(pdev, c_gpu, rst, 0);
        assert(!pdev->dev.mock_dma[4].live && !pdev->dev.mock_dma[5].live);
        assert(!pdev->dev.mock_dma[0].live && !pdev->dev.mock_dma[1].live &&
               !pdev->dev.mock_dma[2].live && !pdev->dev.mock_dma[3].live);
        assert(nv_rs_mock_recs_live == 0 && pdev->dev.mock_dev_refs == dev_refs_base &&
               nv_rs_mock_module_refs == 0);
        assert(pdev->dev.mock_dma_allocs == pdev->dev.mock_dma_frees);
    }

    /* Failed reset_control_assert retains bring-up DMA even when runtime PM reports suspended,
     * and a subsequent probe+remove with confirmed reset reclaims every retained buffer cleanly. */
    {
        int dev_refs_base = pdev->dev.mock_dev_refs;

        tegra_gv11b_bringup = 5U;
        bringup_reset_mocks(pdev, true, true);
        pdev->dev.mock_pm_stay_active = false;
        rst->assert_rc = -EIO;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        assert(pm_runtime_status_suspended(&pdev->dev));
        assert(!nv_rs_mock_gpu_in_use && !pdev->dev.pm_enabled);
        assert(rst->deasserted == 1);
        assert(!pdev->dev.mock_dma[0].live);
        assert(pdev->dev.mock_dma[1].live && pdev->dev.mock_dma[2].live &&
               pdev->dev.mock_dma[3].live && pdev->dev.mock_dma[4].live &&
               pdev->dev.mock_dma[5].live);
        assert(nv_rs_mock_recs_live == 5 && nv_rs_mock_module_refs == 5 &&
               pdev->dev.mock_dev_refs == dev_refs_base + 5);
        assert(pdev->dev.mock_dma_allocs - pdev->dev.mock_dma_frees == 5);

        /* Subsequent probe+remove with reset_control_assert == 0 reclaims all 5 retained buffers. */
        rst->assert_rc = 0;
        tegra_gv11b_bringup = 1U;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        assert(rst->deasserted == 0);
        assert(!pdev->dev.mock_dma[0].live && !pdev->dev.mock_dma[1].live &&
               !pdev->dev.mock_dma[2].live && !pdev->dev.mock_dma[3].live &&
               !pdev->dev.mock_dma[4].live && !pdev->dev.mock_dma[5].live);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_module_refs == 0 &&
               pdev->dev.mock_dev_refs == dev_refs_base);
        assert(pdev->dev.mock_dma_allocs == pdev->dev.mock_dma_frees);
    }

    /* ACR -EBUSY combined with unconfirmed reset: all 5 published buffers (3 FB + 2 ACR)
     * are retained with ownership records and reclaimed cleanly on a later confirmed reset. */
    {
        int dev_refs_base = pdev->dev.mock_dev_refs;

        tegra_gv11b_bringup = 4U;
        bringup_reset_mocks(pdev, true, true);
        nv_rs_mock_bringup.acr_rc = -EBUSY;
        rst->assert_rc = -EIO;
        assert(nv_rs_platform_probe(pdev) == -EBUSY);
        assert(pdev->dev.mock_dma[1].live && pdev->dev.mock_dma[2].live &&
               pdev->dev.mock_dma[3].live && pdev->dev.mock_dma[4].live &&
               pdev->dev.mock_dma[5].live);
        assert(nv_rs_mock_recs_live == 5 && nv_rs_mock_module_refs == 5 &&
               pdev->dev.mock_dev_refs == dev_refs_base + 5);
        assert(pdev->dev.mock_dma_allocs - pdev->dev.mock_dma_frees == 5);

        /* Rebind at level 4 while assert still fails is refused with -EBUSY. */
        assert(nv_rs_platform_probe(pdev) == -EBUSY);
        assert(nv_rs_mock_bringup.fb_calls == 1);
        assert(nv_rs_mock_recs_live == 5 && nv_rs_mock_module_refs == 5 &&
               pdev->dev.mock_dev_refs == dev_refs_base + 5);

        rst->assert_rc = 0;
        tegra_gv11b_bringup = 1U;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        assert(!pdev->dev.mock_dma[0].live && !pdev->dev.mock_dma[1].live &&
               !pdev->dev.mock_dma[2].live && !pdev->dev.mock_dma[3].live &&
               !pdev->dev.mock_dma[4].live && !pdev->dev.mock_dma[5].live);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_module_refs == 0 &&
               pdev->dev.mock_dev_refs == dev_refs_base);
        assert(pdev->dev.mock_dma_allocs == pdev->dev.mock_dma_frees);
    }

    /* GR bring-up: ECC-fused parts are refused before GR is touched; GR timeouts roll back. */
    tegra_gv11b_bringup = 5U;
    bringup_reset_mocks(pdev, true, true);
    nv_rs_mock_bringup.gr_rc = -EOPNOTSUPP;
    nv_rs_mock_bringup.gr_state.ecc_enabled = 1U;
    assert(nv_rs_platform_probe(pdev) == -EOPNOTSUPP);
    bringup_assert_rolled_back(pdev, c_gpu, rst, 0);
    bringup_reset_mocks(pdev, true, true);
    nv_rs_mock_bringup.gr_rc = -ETIMEDOUT;
    assert(nv_rs_platform_probe(pdev) == -ETIMEDOUT);
    assert(nv_rs_mock_bringup.acr_calls == 1);
    bringup_assert_rolled_back(pdev, c_gpu, rst, 0);

    /* Partial FB/ACR allocation failure before hardware publish frees unpublished buffers
     * immediately even when reset is unconfirmed. */
    {
        int dev_refs_base = pdev->dev.mock_dev_refs;

        tegra_gv11b_bringup = 3U;
        bringup_reset_mocks(pdev, true, true);
        pdev->dev.mock_dma[3].cpu = NULL;
        pdev->dev.mock_dma[4].cpu = NULL;
        pdev->dev.mock_dma[5].cpu = NULL;
        rst->assert_rc = -EIO;
        assert(nv_rs_platform_probe(pdev) == -ENOMEM);
        assert(!nv_rs_mock_gpu_in_use && nv_rs_mock_fw_held == 0 && nv_rs_mock_kv_live == 0);
        assert(nv_rs_mock_hwmon_registered == 0 && nv_rs_mock_rmapi_registered == 0);
        assert(!nv_rs_mock_irqs[0].active && !nv_rs_mock_irqs[1].active);
        assert(c_gpu->enabled == 0 && rst->deasserted == 1 && !pdev->dev.pm_enabled);
        assert(pdev->dev.mock_dma_allocs == pdev->dev.mock_dma_frees);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_module_refs == 0 &&
               pdev->dev.mock_dev_refs == dev_refs_base);

        /* Unpublished ACR blob/PMU inst are freed even when published FB pages are retained. */
        tegra_gv11b_bringup = 4U;
        bringup_reset_mocks(pdev, true, true);
        pdev->dev.mock_dma[4].cpu = NULL;
        assert(nv_rs_platform_probe(pdev) == -ENOMEM);
        assert(!nv_rs_mock_gpu_in_use && nv_rs_mock_fw_held == 0 && nv_rs_mock_kv_live == 0);
        assert(nv_rs_mock_hwmon_registered == 0 && nv_rs_mock_rmapi_registered == 0);
        assert(!nv_rs_mock_irqs[0].active && !nv_rs_mock_irqs[1].active);
        assert(c_gpu->enabled == 0 && rst->deasserted == 1 && !pdev->dev.pm_enabled);
        assert(pdev->dev.mock_dma_allocs - pdev->dev.mock_dma_frees == 3);
        assert(pdev->dev.mock_dma[1].live && pdev->dev.mock_dma[2].live &&
               pdev->dev.mock_dma[3].live);
        assert(!pdev->dev.mock_dma[4].live && !pdev->dev.mock_dma[5].live);
        assert(nv_rs_mock_recs_live == 3 && nv_rs_mock_module_refs == 3 &&
               pdev->dev.mock_dev_refs == dev_refs_base + 3);

        rst->assert_rc = 0;
        tegra_gv11b_bringup = 1U;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        bringup_assert_rolled_back(pdev, c_gpu, rst, 0);

        tegra_gv11b_bringup = 4U;
        bringup_reset_mocks(pdev, true, true);
        rst->assert_rc = -EIO;
        nv_rs_mock_bringup.compose_rc = -ENOSPC;
        assert(nv_rs_platform_probe(pdev) == -ENOSPC);
        assert(!nv_rs_mock_gpu_in_use && nv_rs_mock_fw_held == 0 && nv_rs_mock_kv_live == 0);
        assert(nv_rs_mock_hwmon_registered == 0 && nv_rs_mock_rmapi_registered == 0);
        assert(!nv_rs_mock_irqs[0].active && !nv_rs_mock_irqs[1].active);
        assert(c_gpu->enabled == 0 && rst->deasserted == 1 && !pdev->dev.pm_enabled);
        assert(pdev->dev.mock_dma_allocs - pdev->dev.mock_dma_frees == 3);
        assert(pdev->dev.mock_dma[1].live && pdev->dev.mock_dma[2].live &&
               pdev->dev.mock_dma[3].live);
        assert(!pdev->dev.mock_dma[4].live && !pdev->dev.mock_dma[5].live);
        assert(nv_rs_mock_recs_live == 3 && nv_rs_mock_module_refs == 3 &&
               pdev->dev.mock_dev_refs == dev_refs_base + 3);

        rst->assert_rc = 0;
        tegra_gv11b_bringup = 1U;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        bringup_assert_rolled_back(pdev, c_gpu, rst, 0);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_module_refs == 0 &&
               pdev->dev.mock_dev_refs == dev_refs_base);
    }

    /* Genpd-backed device (pm_domain != NULL, no rst_gpu): owns a virtual pd_dev on genpd
     * so platform_remove's pdev->dev.pm_domain detachment cannot break post-detach GENPD_NOTIFY_OFF
     * or domain notifier removal; rebind >= 3 while awaiting stop returns -EBUSY. */
    {
        struct generic_pm_domain dummy_genpd = { 0 };
        int dev_refs_base = pdev->dev.mock_dev_refs;
        struct reset_control *saved_rst = pdev->rst_gpu;

        pdev->rst_gpu = NULL;
        pdev->dev.pm_domain = &dummy_genpd;
        pdev->dev.mock_pm_stay_active = false;

        /* Unconfirmed genpd power-off retains all 5 buffers and keeps pd_dev notifier armed. */
        tegra_gv11b_bringup = 5U;
        bringup_reset_mocks(pdev, true, true);
        dummy_genpd.mock_poweroff_fail = true;
        assert(nv_rs_platform_probe(pdev) == 0);
        assert(dummy_genpd.power_notifiers != NULL && dummy_genpd.attached_devs == 1U &&
               nv_rs_mock_pd_devs_live == 1 && nv_rs_mock_module_refs == 1);
        nv_rs_platform_remove(pdev);
        /* Simulate Linux platform_remove -> dev_pm_domain_detach clearing pdev->dev.pm_domain. */
        pdev->dev.pm_domain = NULL;
        assert(dev_pm_genpd_remove_notifier(&pdev->dev) == -EINVAL);
        assert(dummy_genpd.power_notifiers != NULL && dummy_genpd.attached_devs == 1U &&
               nv_rs_mock_pd_devs_live == 1);
        assert(pm_runtime_status_suspended(&pdev->dev));
        assert(!nv_rs_mock_gpu_in_use && !pdev->dev.pm_enabled);
        assert(nv_rs_mock_recs_live == 5 && nv_rs_mock_module_refs == 6 &&
               pdev->dev.mock_dev_refs == dev_refs_base + 6);
        assert(pdev->dev.mock_dma[1].live && pdev->dev.mock_dma[2].live &&
               pdev->dev.mock_dma[3].live && pdev->dev.mock_dma[4].live &&
               pdev->dev.mock_dma[5].live);

        /* Rebind at levels 3 and 5 while GENPD_NOTIFY_OFF has not fired returns -EBUSY. */
        pdev->dev.pm_domain = &dummy_genpd;
        tegra_gv11b_bringup = 3U;
        assert(nv_rs_platform_probe(pdev) == -EBUSY);
        pdev->dev.pm_domain = NULL;
        assert(nv_rs_mock_bringup.fb_calls == 1);
        assert(dummy_genpd.power_notifiers != NULL && nv_rs_mock_pd_devs_live == 1);
        assert(nv_rs_mock_recs_live == 5 && nv_rs_mock_module_refs == 6 &&
               pdev->dev.mock_dev_refs == dev_refs_base + 6);

        pdev->dev.pm_domain = &dummy_genpd;
        tegra_gv11b_bringup = 5U;
        assert(nv_rs_platform_probe(pdev) == -EBUSY);
        pdev->dev.pm_domain = NULL;
        assert(nv_rs_mock_bringup.fb_calls == 1);

        /* Level <= 2 remains allowed while awaiting stop. */
        pdev->dev.pm_domain = &dummy_genpd;
        tegra_gv11b_bringup = 2U;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        pdev->dev.pm_domain = NULL;
        assert(dummy_genpd.power_notifiers != NULL && nv_rs_mock_pd_devs_live == 1);
        assert(nv_rs_mock_recs_live == 5 && nv_rs_mock_module_refs == 6 &&
               pdev->dev.mock_dev_refs == dev_refs_base + 6);

        /* Post-detach GENPD_NOTIFY_OFF delivered via domain chain with pdev->dev detached
         * reclaims all 5 buffers, unlinks domain notifier, and tears down pd_dev before unregister. */
        dummy_genpd.mock_poweroff_fail = false;
        nv_rs_mock_fire_genpd_off(&dummy_genpd);
        assert(dummy_genpd.power_notifiers == NULL && dummy_genpd.attached_devs == 0U &&
               nv_rs_mock_pd_devs_live == 0);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_module_refs == 0 &&
               pdev->dev.mock_dev_refs == dev_refs_base);
        assert(pdev->dev.mock_dma_allocs == pdev->dev.mock_dma_frees);

        /* Re-test unconfirmed power-off reclaimed synchronously on subsequent probe before resume
         * when GENPD_NOTIFY_OFF fired on domain chain while detached before reclaim_work ran. */
        pdev->dev.pm_domain = &dummy_genpd;
        tegra_gv11b_bringup = 5U;
        bringup_reset_mocks(pdev, true, true);
        dummy_genpd.mock_poweroff_fail = true;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        pdev->dev.pm_domain = NULL;
        assert(dummy_genpd.power_notifiers != NULL && nv_rs_mock_recs_live == 5);
        dummy_genpd.mock_poweroff_fail = false;
        nv_rs_mock_genpd_notify_all(&dummy_genpd, GENPD_NOTIFY_OFF);
        assert(nv_rs_mock_recs_live == 5);
        pdev->dev.pm_domain = &dummy_genpd;
        nv_rs_mock_bringup.fb_calls = 0;
        nv_rs_mock_bringup.acr_calls = 0;
        nv_rs_mock_bringup.gr_calls = 0;
        assert(nv_rs_platform_probe(pdev) == 0);
        assert(nv_rs_mock_bringup.fb_calls == 1 && nv_rs_mock_bringup.acr_calls == 1 &&
               nv_rs_mock_bringup.gr_calls == 1);
        nv_rs_platform_remove(pdev);
        assert(dummy_genpd.power_notifiers == NULL && dummy_genpd.attached_devs == 0U &&
               nv_rs_mock_pd_devs_live == 0);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_module_refs == 0 &&
               pdev->dev.mock_dev_refs == dev_refs_base);
        assert(pdev->dev.mock_dma_allocs == pdev->dev.mock_dma_frees);

        /* Monotonic off_seq prevents PRE_ON/ON delivered after GENPD_NOTIFY_OFF from erasing
         * OFF evidence when reclaim_work has not run before re-probe at bringup=5. */
        pdev->dev.pm_domain = &dummy_genpd;
        tegra_gv11b_bringup = 5U;
        bringup_reset_mocks(pdev, true, true);
        dummy_genpd.mock_poweroff_fail = true;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        pdev->dev.pm_domain = NULL;
        assert(dummy_genpd.power_notifiers != NULL && nv_rs_mock_recs_live == 5);
        dummy_genpd.mock_poweroff_fail = false;
        nv_rs_mock_genpd_notify_all(&dummy_genpd, GENPD_NOTIFY_OFF);
        pdev->dev.pm_domain = &dummy_genpd;
        nv_rs_mock_genpd_notify_all(&dummy_genpd, GENPD_NOTIFY_PRE_ON);
        nv_rs_mock_genpd_notify_all(&dummy_genpd, GENPD_NOTIFY_ON);
        assert(nv_rs_mock_recs_live == 5);
        nv_rs_mock_bringup.fb_calls = 0;
        nv_rs_mock_bringup.acr_calls = 0;
        nv_rs_mock_bringup.gr_calls = 0;
        assert(nv_rs_platform_probe(pdev) == 0);
        assert(nv_rs_mock_bringup.fb_calls == 1 && nv_rs_mock_bringup.acr_calls == 1 &&
               nv_rs_mock_bringup.gr_calls == 1);
        nv_rs_platform_remove(pdev);
        assert(dummy_genpd.power_notifiers == NULL && dummy_genpd.attached_devs == 0U &&
               nv_rs_mock_pd_devs_live == 0);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_module_refs == 0 &&
               pdev->dev.mock_dev_refs == dev_refs_base);
        assert(pdev->dev.mock_dma_allocs == pdev->dev.mock_dma_frees);

        /* If dev_pm_genpd_remove_notifier fails, keep watch active/allocated and module pinned
         * (no dangling chain UAF into unloaded text) until removal succeeds on a subsequent unregister. */
        tegra_gv11b_bringup = 2U;
        bringup_reset_mocks(pdev, true, true);
        dummy_genpd.mock_remove_fail = -EINVAL;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        assert(dummy_genpd.power_notifiers != NULL && dummy_genpd.attached_devs == 1U &&
               nv_rs_mock_pd_devs_live == 1 && nv_rs_mock_watches_live >= 1 &&
               nv_rs_mock_module_refs == 1);
        nv_rs_platform_driver_unregister();
        assert(dummy_genpd.power_notifiers != NULL && dummy_genpd.attached_devs == 1U &&
               nv_rs_mock_pd_devs_live == 1 && nv_rs_mock_watches_live >= 1 &&
               nv_rs_mock_module_refs == 1);
        dummy_genpd.mock_remove_fail = 0;
        nv_rs_platform_driver_unregister();
        assert(dummy_genpd.power_notifiers == NULL && dummy_genpd.attached_devs == 0U &&
               nv_rs_mock_pd_devs_live == 0 && nv_rs_mock_watches_live == 0 &&
               nv_rs_mock_module_refs == 0 && pdev->dev.mock_dev_refs == dev_refs_base);
        assert(nv_rs_platform_driver_register() == 0);

        /* If pm_genpd_remove_device returns -EAGAIN (e.g. system-sleep prepare), keep pd_dev
         * attached/registered and reuse/retry detachment cleanly instead of unregistering early. */
        tegra_gv11b_bringup = 5U;
        bringup_reset_mocks(pdev, true, true);
        dummy_genpd.mock_poweroff_fail = true;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        pdev->dev.pm_domain = NULL;
        dummy_genpd.mock_poweroff_fail = false;
        dummy_genpd.mock_dev_remove_fail = -EAGAIN;
        nv_rs_mock_fire_genpd_off(&dummy_genpd);
        assert(nv_rs_mock_recs_live == 0 && dummy_genpd.power_notifiers == NULL);
        assert(dummy_genpd.attached_devs == 1U && nv_rs_mock_pd_devs_live == 1 &&
               nv_rs_mock_module_refs == 1 && nv_rs_mock_watches_live >= 1);
        pdev->dev.pm_domain = &dummy_genpd;
        tegra_gv11b_bringup = 2U;
        assert(nv_rs_platform_probe(pdev) == 0);
        assert(dummy_genpd.attached_devs == 1U && nv_rs_mock_pd_devs_live == 1);
        dummy_genpd.mock_dev_remove_fail = 0;
        nv_rs_platform_remove(pdev);
        assert(dummy_genpd.power_notifiers == NULL && dummy_genpd.attached_devs == 0U &&
               nv_rs_mock_pd_devs_live == 0 && nv_rs_mock_module_refs == 0 &&
               pdev->dev.mock_dev_refs == dev_refs_base);

        /* Rollback when dev_pm_genpd_add_notifier fails while pm_genpd_remove_device returns -EAGAIN
         * keeps pd_dev attached/registered until a later unregister succeeds. */
        tegra_gv11b_bringup = 3U;
        dummy_genpd.mock_add_fail = -ENOMEM;
        dummy_genpd.mock_dev_remove_fail = -EAGAIN;
        assert(nv_rs_platform_probe(pdev) == -ENOMEM);
        assert(dummy_genpd.attached_devs == 1U && nv_rs_mock_pd_devs_live == 1 &&
               nv_rs_mock_module_refs == 1 && nv_rs_mock_watches_live >= 1);
        dummy_genpd.mock_add_fail = 0;
        dummy_genpd.mock_dev_remove_fail = 0;
        nv_rs_platform_driver_unregister();
        assert(dummy_genpd.power_notifiers == NULL && dummy_genpd.attached_devs == 0U &&
               nv_rs_mock_pd_devs_live == 0 && nv_rs_mock_watches_live == 0 &&
               nv_rs_mock_module_refs == 0 && pdev->dev.mock_dev_refs == dev_refs_base);
        assert(nv_rs_platform_driver_register() == 0);

        /* Deferred pd_dev->release (CONFIG_DEBUG_KOBJECT_RELEASE model) must finish
         * before module_put(THIS_MODULE) on both teardown and setup-failure paths. */
        nv_rs_mock_defer_pd_dev_release = true;
        nv_rs_mock_deferred_release_dev = NULL;
        nv_rs_mock_deferred_release_runs = 0;
        nv_rs_mock_release_mod_refs_seen = 0;
        tegra_gv11b_bringup = 5U;
        bringup_reset_mocks(pdev, true, true);
        dummy_genpd.mock_poweroff_fail = true;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        pdev->dev.pm_domain = NULL;
        dummy_genpd.mock_poweroff_fail = false;
        nv_rs_mock_fire_genpd_off(&dummy_genpd);
        assert(nv_rs_mock_deferred_release_runs == 1 && nv_rs_mock_release_mod_refs_seen > 0);
        assert(nv_rs_mock_deferred_release_dev == NULL && nv_rs_mock_pd_devs_live == 0);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_module_refs == 0 &&
               pdev->dev.mock_dev_refs == dev_refs_base);

        pdev->dev.pm_domain = &dummy_genpd;
        tegra_gv11b_bringup = 3U;
        nv_rs_mock_deferred_release_runs = 0;
        nv_rs_mock_release_mod_refs_seen = 0;
        dummy_genpd.mock_add_device_fail = -ENODEV;
        assert(nv_rs_platform_probe(pdev) == -ENODEV);
        dummy_genpd.mock_add_device_fail = 0;
        assert(nv_rs_mock_deferred_release_runs == 1 && nv_rs_mock_release_mod_refs_seen > 0);
        assert(nv_rs_mock_deferred_release_dev == NULL && nv_rs_mock_pd_devs_live == 0);
        assert(nv_rs_mock_module_refs == 0 && pdev->dev.mock_dev_refs == dev_refs_base);
        nv_rs_mock_defer_pd_dev_release = false;

        /* Deferred -EAGAIN detach after notifier removal retries via reclaim_work without rebind. */
        tegra_gv11b_bringup = 5U;
        bringup_reset_mocks(pdev, true, true);
        dummy_genpd.mock_poweroff_fail = true;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        pdev->dev.pm_domain = NULL;
        dummy_genpd.mock_poweroff_fail = false;
        dummy_genpd.mock_dev_remove_fail = -EAGAIN;
        nv_rs_mock_fire_genpd_off(&dummy_genpd);
        assert(nv_rs_mock_recs_live == 0 && dummy_genpd.power_notifiers == NULL);
        assert(dummy_genpd.attached_devs == 1U && nv_rs_mock_pd_devs_live == 1 &&
               nv_rs_mock_module_refs == 1 && nv_rs_mock_watches_live >= 1);
        nv_rs_mock_run_delayed_works();
        assert(dummy_genpd.attached_devs == 1U && nv_rs_mock_pd_devs_live == 1 &&
               nv_rs_mock_module_refs == 1);
        dummy_genpd.mock_dev_remove_fail = 0;
        nv_rs_mock_run_delayed_works();
        assert(dummy_genpd.power_notifiers == NULL && dummy_genpd.attached_devs == 0U &&
               nv_rs_mock_pd_devs_live == 0 && nv_rs_mock_module_refs == 0 &&
               pdev->dev.mock_dev_refs == dev_refs_base);

        /* Bringup >= 3 BAR2 unbind timeout + failed genpd power-off does NOT free BAR2 from
         * runtime suspend alone; blocks rebind until GENPD_NOTIFY_OFF confirms DMA stop. */
        pdev->dev.pm_domain = &dummy_genpd;
        tegra_gv11b_bringup = 3U;
        bringup_reset_mocks(pdev, true, true);
        dummy_genpd.mock_poweroff_fail = true;
        assert(nv_rs_platform_probe(pdev) == 0);
        bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = NV_RS_PBUS_BIND_STATUS_BAR2_MASK;
        nv_rs_platform_remove(pdev);
        bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = 0U;
        pdev->dev.pm_domain = NULL;
        assert(pm_runtime_status_suspended(&pdev->dev));
        assert(nv_rs_mock_recs_live == 4 && nv_rs_mock_module_refs == 5 &&
               pdev->dev.mock_dev_refs == dev_refs_base + 5);
        assert(pdev->dev.mock_dma[0].live);
        pdev->dev.pm_domain = &dummy_genpd;
        assert(nv_rs_platform_probe(pdev) == -EBUSY);
        pdev->dev.pm_domain = NULL;
        assert(nv_rs_mock_recs_live == 4 && pdev->dev.mock_dma[0].live);
        dummy_genpd.mock_poweroff_fail = false;
        nv_rs_mock_fire_genpd_off(&dummy_genpd);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_pd_devs_live == 0 &&
               nv_rs_mock_module_refs == 0 && pdev->dev.mock_dev_refs == dev_refs_base);
        assert(!pdev->dev.mock_dma[0].live &&
               pdev->dev.mock_dma_allocs == pdev->dev.mock_dma_frees);

        /* Confirmed OFF delivered between genpd_watch_attach and pm_runtime_resume_and_get:
         * 1) On resume success, post-resume reclaim allows level-5 probe to succeed cleanly. */
        pdev->dev.pm_domain = &dummy_genpd;
        tegra_gv11b_bringup = 5U;
        bringup_reset_mocks(pdev, true, true);
        dummy_genpd.mock_poweroff_fail = true;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        assert(nv_rs_mock_recs_live == 5);
        nv_rs_mock_hook_genpd = &dummy_genpd;
        nv_rs_mock_before_resume_hook = nv_rs_mock_fire_off_before_resume;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_mock_before_resume_hook = NULL;
        nv_rs_mock_hook_genpd = NULL;
        dummy_genpd.mock_poweroff_fail = false;
        nv_rs_platform_remove(pdev);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_pd_devs_live == 0 &&
               nv_rs_mock_module_refs == 0 && pdev->dev.mock_dev_refs == dev_refs_base);

        /* 2) On early probe failure before post-resume reclaim, rollback preserves off_seq
         *    and schedules reclaim_work to release prior retained DMA cleanly. */
        bringup_reset_mocks(pdev, true, true);
        dummy_genpd.mock_poweroff_fail = true;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        assert(nv_rs_mock_recs_live == 5);
        nv_rs_mock_hook_genpd = &dummy_genpd;
        nv_rs_mock_before_resume_hook = nv_rs_mock_fire_off_before_resume;
        pdev->dev.mock_resume_fail = -EIO;
        assert(nv_rs_platform_probe(pdev) == -EIO);
        pdev->dev.mock_resume_fail = 0;
        nv_rs_mock_before_resume_hook = NULL;
        nv_rs_mock_hook_genpd = NULL;
        nv_rs_mock_run_pending_works();
        dummy_genpd.mock_poweroff_fail = false;
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_pd_devs_live == 0 &&
               nv_rs_mock_module_refs == 0 && pdev->dev.mock_dev_refs == dev_refs_base);

        /* Direct-reset overlap gate: retained DMA blocks bringup >= 3 while reset fails,
         * and fresh bringup=5 reclaims & succeeds once reset assertion works. */
        pdev->dev.pm_domain = NULL;
        pdev->rst_gpu = saved_rst;
        tegra_gv11b_bringup = 5U;
        bringup_reset_mocks(pdev, true, true);
        rst->assert_rc = -EIO;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        assert(nv_rs_mock_recs_live == 5 && nv_rs_mock_module_refs == 5 &&
               pdev->dev.mock_dev_refs == dev_refs_base + 5);

        tegra_gv11b_bringup = 3U;
        assert(nv_rs_platform_probe(pdev) == -EBUSY);
        assert(nv_rs_mock_bringup.fb_calls == 1);
        tegra_gv11b_bringup = 5U;
        assert(nv_rs_platform_probe(pdev) == -EBUSY);
        assert(nv_rs_mock_bringup.fb_calls == 1);
        assert(nv_rs_mock_recs_live == 5 && nv_rs_mock_module_refs == 5 &&
               pdev->dev.mock_dev_refs == dev_refs_base + 5);

        rst->assert_rc = 0;
        nv_rs_mock_bringup.fb_calls = 0;
        nv_rs_mock_bringup.acr_calls = 0;
        nv_rs_mock_bringup.gr_calls = 0;
        assert(nv_rs_platform_probe(pdev) == 0);
        assert(nv_rs_mock_bringup.fb_calls == 1 && nv_rs_mock_bringup.acr_calls == 1 &&
               nv_rs_mock_bringup.gr_calls == 1);
        nv_rs_platform_remove(pdev);
        bringup_assert_rolled_back(pdev, c_gpu, rst, 0);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_module_refs == 0 &&
               pdev->dev.mock_dev_refs == dev_refs_base);
        assert(pdev->dev.mock_dma_allocs == pdev->dev.mock_dma_frees);
    }

    /* Pre-publish failures in Rust FB/ACR bring-up free unpublished buffers immediately even
     * when reset is unconfirmed. */
    {
        int dev_refs_base = pdev->dev.mock_dev_refs;

        tegra_gv11b_bringup = 3U;
        bringup_reset_mocks(pdev, true, true);
        nv_rs_mock_bringup.fb_publish = false;
        nv_rs_mock_bringup.fb_rc = -EIO;
        rst->assert_rc = -EIO;
        assert(nv_rs_platform_probe(pdev) == -EIO);
        assert(!nv_rs_mock_gpu_in_use && nv_rs_mock_fw_held == 0 && nv_rs_mock_kv_live == 0);
        assert(nv_rs_mock_hwmon_registered == 0 && nv_rs_mock_rmapi_registered == 0);
        assert(!nv_rs_mock_irqs[0].active && !nv_rs_mock_irqs[1].active);
        assert(c_gpu->enabled == 0 && rst->deasserted == 1 && !pdev->dev.pm_enabled);
        assert(!pdev->dev.mock_dma[1].live && !pdev->dev.mock_dma[2].live &&
               !pdev->dev.mock_dma[3].live);
        assert(pdev->dev.mock_dma_allocs == pdev->dev.mock_dma_frees);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_module_refs == 0 &&
               pdev->dev.mock_dev_refs == dev_refs_base);

        tegra_gv11b_bringup = 4U;
        bringup_reset_mocks(pdev, true, true);
        nv_rs_mock_bringup.acr_publish = false;
        nv_rs_mock_bringup.acr_rc = -EIO;
        rst->assert_rc = -EIO;
        assert(nv_rs_platform_probe(pdev) == -EIO);
        assert(!nv_rs_mock_gpu_in_use && nv_rs_mock_fw_held == 0 && nv_rs_mock_kv_live == 0);
        assert(nv_rs_mock_hwmon_registered == 0 && nv_rs_mock_rmapi_registered == 0);
        assert(!nv_rs_mock_irqs[0].active && !nv_rs_mock_irqs[1].active);
        assert(c_gpu->enabled == 0 && rst->deasserted == 1 && !pdev->dev.pm_enabled);
        assert(pdev->dev.mock_dma[1].live && pdev->dev.mock_dma[2].live &&
               pdev->dev.mock_dma[3].live);
        assert(!pdev->dev.mock_dma[4].live && !pdev->dev.mock_dma[5].live);
        assert(pdev->dev.mock_dma_allocs - pdev->dev.mock_dma_frees == 3);
        assert(nv_rs_mock_recs_live == 3 && nv_rs_mock_module_refs == 3 &&
               pdev->dev.mock_dev_refs == dev_refs_base + 3);

        rst->assert_rc = 0;
        tegra_gv11b_bringup = 1U;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        bringup_assert_rolled_back(pdev, c_gpu, rst, 0);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_module_refs == 0 &&
               pdev->dev.mock_dev_refs == dev_refs_base);
    }

    /* Genpd-backed device without rst_gpu refuses bringup >= 3 when genpd notifier registration
     * fails, while bringup <= 2 still succeeds and tears down cleanly. */
    {
        struct generic_pm_domain dummy_genpd = { .mock_add_fail = -ENOMEM };
        int dev_refs_base = pdev->dev.mock_dev_refs;
        unsigned int lvl;

        pdev->dev.pm_domain = &dummy_genpd;

        for (lvl = 3U; lvl <= 5U; lvl += 2U) {
            tegra_gv11b_bringup = lvl;
            bringup_reset_mocks(pdev, true, true);
            assert(nv_rs_platform_probe(pdev) == -ENOMEM);
            assert(nv_rs_mock_bringup.fb_calls == 0);
            assert(dummy_genpd.power_notifiers == NULL && dummy_genpd.attached_devs == 0U &&
                   nv_rs_mock_pd_devs_live == 0);
            bringup_assert_rolled_back(pdev, c_gpu, rst, 0);
            assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_module_refs == 0 &&
                   pdev->dev.mock_dev_refs == dev_refs_base);
        }

        tegra_gv11b_bringup = 2U;
        bringup_reset_mocks(pdev, true, true);
        assert(nv_rs_platform_probe(pdev) == 0);
        g = (struct nv_rs_platform_gpu *)platform_get_drvdata(pdev);
        assert(g && !g->genpd_nb_registered);
        assert(nv_rs_platform_fb_bringup(g) == -EOPNOTSUPP);
        nv_rs_platform_remove(pdev);
        bringup_assert_rolled_back(pdev, c_gpu, rst, 0);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_module_refs == 0 &&
               pdev->dev.mock_dev_refs == dev_refs_base);

        pdev->dev.pm_domain = NULL;
    }

    /* Missing both pm_domain and rst_gpu refuses bringup >= 3 with -EOPNOTSUPP while
     * bringup <= 2 succeeds and direct nv_rs_platform_fb_bringup returns -EOPNOTSUPP. */
    {
        int dev_refs_base = pdev->dev.mock_dev_refs;
        struct reset_control *saved_rst = pdev->rst_gpu;

        pdev->rst_gpu = NULL;
        pdev->dev.pm_domain = NULL;
        tegra_gv11b_bringup = 3U;
        bringup_reset_mocks(pdev, true, true);
        assert(nv_rs_platform_probe(pdev) == -EOPNOTSUPP);
        assert(nv_rs_mock_bringup.fb_calls == 0);
        assert(!nv_rs_mock_gpu_in_use && nv_rs_mock_fw_held == 0 && nv_rs_mock_kv_live == 0);
        assert(c_gpu->enabled == 0 && !pdev->dev.pm_enabled);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_module_refs == 0 &&
               pdev->dev.mock_dev_refs == dev_refs_base);

        tegra_gv11b_bringup = 2U;
        bringup_reset_mocks(pdev, true, true);
        assert(nv_rs_platform_probe(pdev) == 0);
        g = (struct nv_rs_platform_gpu *)platform_get_drvdata(pdev);
        assert(g && nv_rs_platform_fb_bringup(g) == -EOPNOTSUPP);
        nv_rs_platform_remove(pdev);
        assert(!nv_rs_mock_gpu_in_use && nv_rs_mock_fw_held == 0 && nv_rs_mock_kv_live == 0);
        assert(c_gpu->enabled == 0 && !pdev->dev.pm_enabled);
        assert(pdev->dev.mock_dma_allocs == pdev->dev.mock_dma_frees);

        pdev->rst_gpu = saved_rst;
    }

    /* Genpd-only level-3 re-probe checks retained DMA before binding BAR2 so a
     * refused probe cannot write or retain a fresh BAR2 instance block. */
    {
        struct generic_pm_domain dummy_genpd = { 0 };
        struct reset_control *saved_rst = pdev->rst_gpu;
        int dev_refs_base = pdev->dev.mock_dev_refs;

        pdev->rst_gpu = NULL;
        pdev->dev.pm_domain = &dummy_genpd;
        tegra_gv11b_bringup = 3U;
        bringup_reset_mocks(pdev, true, true);
        dummy_genpd.mock_poweroff_fail = true;
        assert(nv_rs_platform_probe(pdev) == 0);
        nv_rs_platform_remove(pdev);
        assert(nv_rs_mock_recs_live == 3 && nv_rs_mock_module_refs == 4 &&
               pdev->dev.mock_dev_refs == dev_refs_base + 4);
        assert((bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4] & NV_RS_PBUS_BAR2_BLOCK_MODE_BIT) == 0U);

        nv_rs_mock_bringup.fb_calls = 0;
        bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4] = 0U;
        assert(nv_rs_platform_probe(pdev) == -EBUSY);
        assert(bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4] == 0U);
        assert(nv_rs_mock_recs_live == 3 && nv_rs_mock_module_refs == 4 &&
               pdev->dev.mock_dev_refs == dev_refs_base + 4);
        assert(nv_rs_mock_bringup.fb_calls == 0);

        dummy_genpd.mock_poweroff_fail = false;
        nv_rs_mock_fire_genpd_off(&dummy_genpd);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_pd_devs_live == 0 &&
               nv_rs_mock_module_refs == 0 && pdev->dev.mock_dev_refs == dev_refs_base);

        assert(nv_rs_platform_probe(pdev) == 0);
        assert((bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4] & NV_RS_PBUS_BAR2_BLOCK_MODE_BIT) != 0U);
        nv_rs_platform_remove(pdev);
        assert(nv_rs_mock_recs_live == 0 && nv_rs_mock_pd_devs_live == 0 &&
               nv_rs_mock_module_refs == 0 && pdev->dev.mock_dev_refs == dev_refs_base);
        assert(pdev->dev.mock_dma_allocs == pdev->dev.mock_dma_frees);

        pdev->dev.pm_domain = NULL;
        pdev->rst_gpu = saved_rst;
    }

    /* Mock DMA pool rejects frees whose size mismatches the recorded allocation size. */
    {
        dma_addr_t dma = 0;
        void *cpu;
        int frees_before;
        int inst_allocs_before, inst_frees_before;

        bringup_reset_mocks(pdev, true, true);
        cpu = dma_alloc_coherent(&pdev->dev, 0x9000U, &dma, GFP_KERNEL);
        assert(cpu == fix_blob && pdev->dev.mock_dma[5].live &&
               pdev->dev.mock_dma[5].alloc_size == 0x9000U);
        frees_before = pdev->dev.mock_dma_frees;
        inst_allocs_before = pdev->dev.mock_inst_allocs;
        inst_frees_before = pdev->dev.mock_inst_frees;
        dma_free_coherent(&pdev->dev, NV_RS_GV11B_INST_BLOCK_BYTES, cpu, dma);
        assert(pdev->dev.mock_dma_frees == frees_before && pdev->dev.mock_dma[5].live &&
               pdev->dev.mock_dma[5].alloc_size == 0x9000U &&
               pdev->dev.mock_inst_allocs == inst_allocs_before &&
               pdev->dev.mock_inst_frees == inst_frees_before);
        dma_free_coherent(&pdev->dev, 0x9000U, cpu, dma);
        assert(pdev->dev.mock_dma_frees == frees_before + 1 && !pdev->dev.mock_dma[5].live &&
               pdev->dev.mock_dma[5].alloc_size == 0);
    }

    tegra_gv11b_bringup = 0U;
}

static void put32(u8 *b, size_t off, u32 v) {
    b[off] = (u8)(v & 0xffU);
    b[off + 1] = (u8)((v >> 8) & 0xffU);
    b[off + 2] = (u8)((v >> 16) & 0xffU);
    b[off + 3] = (u8)((v >> 24) & 0xffU);
}

static struct nv_rs_platform_gpu *nv_rs_mock_hwmon_drain_gpu;
static struct clk *nv_rs_mock_hwmon_drain_clk;
static int nv_rs_mock_hwmon_unreg_calls;
static void nv_rs_mock_verify_hwmon_drain_before_quiesce(void)
{
    nv_rs_mock_hwmon_unreg_calls++;
    assert(nv_rs_mock_gpu_in_use);
    assert(nv_rs_mock_hwmon_drain_gpu != NULL);
    assert(nv_rs_mock_hwmon_drain_gpu->clk_gpu_on);
    assert(nv_rs_mock_hwmon_drain_clk != NULL && nv_rs_mock_hwmon_drain_clk->enabled == 1);
}

static void test_platform_hwmon_live_poll(void)
{
    static u32 bar0[0x2000 / 4];
    struct platform_device pdev;
    struct clk c_gpu = { .rate_hz = 675000000UL };
    struct clk c_pwr = { 0 };
    struct clk c_fuse = { 0 };
    struct reset_control rst = { 0 };
    struct nv_rs_platform_gpu *g;
    struct nv_rs_hwmon_sample sample;

    memset(&pdev, 0, sizeof(pdev));
    pdev.name = "17000000.gpu";
    pdev.res[0].start = 0x17000000ULL;
    pdev.res[0].end = 0x17001fffULL;
    pdev.res[0].flags = IORESOURCE_MEM;
    pdev.num_resources = 1;
    pdev.irqs[0] = 70;
    pdev.irqs[1] = 71;
    pdev.num_irqs = 2;
    pdev.clk_gpu = &c_gpu;
    pdev.clk_pwr = &c_pwr;
    pdev.clk_fuse = &c_fuse;
    pdev.rst_gpu = &rst;
    pdev.mmio_bar0 = bar0;
    bar0[0] = 0x15b000a2U;
    bar0[0xa00 / 4] = 0x15b000a2U;

    tegra_gv11b = true;
    tegra_gv11b_bringup = 0U;
    assert(nv_rs_platform_driver_register() == 0);
    assert(nv_rs_platform_probe(&pdev) == 0);
    g = (struct nv_rs_platform_gpu *)platform_get_drvdata(&pdev);
    assert(g != NULL && g->hwmon_registered);
    assert(nv_rs_mock_hwmon_registered == 1);
    assert(nv_rs_mock_hwmon_poll_fn == nv_rs_platform_hwmon_poll);
    assert(nv_rs_mock_hwmon_poll_cookie == g);

    /* Live poll returns scaled MHz and static thermal/power limits. */
    memset(&sample, 0, sizeof(sample));
    assert(nv_rs_mock_hwmon_poll_fn(nv_rs_mock_hwmon_poll_cookie, &sample) == 0);
    assert(sample.gpc_mhz == 675U);
    assert(sample.power_cap_uw == 15000000ULL);
    assert(sample.temp_max_mc == 95000);
    assert(sample.temp_crit_mc == 105000);
    assert(sample.valid_mask == (NV_RS_HWMON_VALID_TEMP_MAX |
                                 NV_RS_HWMON_VALID_TEMP_CRIT |
                                 NV_RS_HWMON_VALID_POWER_CAP |
                                 NV_RS_HWMON_VALID_GPC_CLK));

    /* Subsequent polls reflect updated clock rate dynamically. */
    c_gpu.rate_hz = 1377000000UL;
    memset(&sample, 0, sizeof(sample));
    assert(nv_rs_mock_hwmon_poll_fn(nv_rs_mock_hwmon_poll_cookie, &sample) == 0);
    assert(sample.gpc_mhz == 1377U);

    /* Zero or sub-MHz clock rate returns -ENODATA without publishing 0 MHz. */
    c_gpu.rate_hz = 0UL;
    memset(&sample, 0xaa, sizeof(sample));
    assert(nv_rs_mock_hwmon_poll_fn(nv_rs_mock_hwmon_poll_cookie, &sample) == -ENODATA);
    c_gpu.rate_hz = 500000UL;
    assert(nv_rs_mock_hwmon_poll_fn(nv_rs_mock_hwmon_poll_cookie, &sample) == -ENODATA);
    c_gpu.rate_hz = 675000000UL;

    /* Missing/disabled clock, NULL args, or removed device return -ENODEV. */
    assert(nv_rs_platform_hwmon_poll(NULL, &sample) == -ENODEV);
    assert(nv_rs_platform_hwmon_poll(g, NULL) == -ENODEV);
    g->clk_gpu_on = false;
    assert(nv_rs_platform_hwmon_poll(g, &sample) == -ENODEV);
    g->clk_gpu_on = true;
    g->clk_gpu = NULL;
    assert(nv_rs_platform_hwmon_poll(g, &sample) == -ENODEV);
    g->clk_gpu = &c_gpu;
    g->removed = true;
    assert(nv_rs_platform_hwmon_poll(g, &sample) == -ENODEV);
    g->removed = false;

    /* Unregister drains/clears callback before quiesce disables clocks and frees g. */
    nv_rs_mock_hwmon_drain_gpu = g;
    nv_rs_mock_hwmon_drain_clk = &c_gpu;
    nv_rs_mock_hwmon_unreg_calls = 0;
    nv_rs_mock_hwmon_on_unregister = nv_rs_mock_verify_hwmon_drain_before_quiesce;
    nv_rs_platform_remove(&pdev);
    nv_rs_mock_hwmon_on_unregister = NULL;
    nv_rs_mock_hwmon_drain_gpu = NULL;
    nv_rs_mock_hwmon_drain_clk = NULL;
    assert(nv_rs_mock_hwmon_unreg_calls == 1);
    assert(nv_rs_mock_hwmon_registered == 0);
    assert(nv_rs_mock_hwmon_poll_fn == NULL);
    assert(nv_rs_mock_hwmon_poll_cookie == NULL);
    assert(!nv_rs_mock_gpu_in_use);
    assert(c_gpu.enabled == 0);

    /* Non-fatal hwmon registration failure leaves hwmon_registered=false cleanly. */
    nv_rs_mock_hwmon_fail = -ENOMEM;
    assert(nv_rs_platform_probe(&pdev) == 0);
    g = (struct nv_rs_platform_gpu *)platform_get_drvdata(&pdev);
    assert(g != NULL && !g->hwmon_registered);
    assert(nv_rs_mock_hwmon_registered == 0);
    nv_rs_mock_hwmon_fail = 0;
    nv_rs_platform_remove(&pdev);
    assert(!nv_rs_mock_gpu_in_use);
    nv_rs_platform_driver_unregister();
    assert(nv_rs_mock_plat_registered == 0);
}

int main(void) {
    static u32 bar0[0x2000 / 4];
    struct platform_device pdev;
    struct clk c_gpu = { .rate_hz = 675000000UL }, c_pwr = {0}, c_fuse = {0};
    struct reset_control rst = {0};
    struct nv_rs_platform_gpu *g;
    u32 val = 0;
    u64 phys = 0, len = 0;

    memset(&pdev, 0, sizeof(pdev));
    pdev.name = "17000000.gpu";
    pdev.res[0].start = 0x17000000ULL;
    pdev.res[0].end = 0x17001fffULL;
    pdev.res[0].flags = IORESOURCE_MEM;
    pdev.num_resources = 1;
    pdev.irqs[0] = 70;
    pdev.irqs[1] = 71;
    pdev.num_irqs = 2;
    pdev.clk_gpu = &c_gpu;
    pdev.clk_pwr = &c_pwr;
    pdev.clk_fuse = &c_fuse;
    pdev.rst_gpu = &rst;
    pdev.mmio_bar0 = bar0;

    bar0[0] = 0x15b000a2U;
    bar0[0xa00 / 4] = 0x15b000a2U;

    /* Default opt-in off: must neither register nor bind. */
    assert(nv_rs_platform_driver_register() == 0);
    assert(nv_rs_mock_plat_registered == 0);
    assert(nv_rs_platform_probe(&pdev) == -ENODEV);

    /* Enable tegra_gv11b=1; reject out-of-range bringup levels (> 5) before binding. */
    tegra_gv11b = true;
    tegra_gv11b_bringup = 6U;
    assert(nv_rs_platform_driver_register() == -EINVAL);
    assert(nv_rs_mock_plat_registered == 0);
    assert(nv_rs_platform_probe(&pdev) == -EINVAL);
    tegra_gv11b_bringup = 0U;

    assert(nv_rs_platform_driver_register() == 0);
    assert(nv_rs_mock_plat_registered == 1);
    assert(nv_rs_platform_probe(&pdev) == 0);
    g = (struct nv_rs_platform_gpu *)platform_get_drvdata(&pdev);
    assert(g != NULL);
    assert(nv_rs_platform_boot0(g) == 0x15b000a2U);
    assert(nv_rs_platform_boot42(g) == 0x15b000a2U);
    assert(nv_rs_platform_is_gv11b(nv_rs_platform_boot42(g)));
    assert(nv_rs_platform_dma_bits(g) == 40U);
    assert(nv_rs_platform_irq_stall(g) == 70);
    assert(nv_rs_platform_irq_nonstall(g) == 71);
    assert(c_gpu.enabled == 1 && c_pwr.enabled == 1 && c_fuse.enabled == 1);
    assert(rst.deasserted == 1);
    assert(pdev.dev.pm_enabled && pdev.dev.pm_usage == 1);
    assert(nv_rs_platform_bar0_info(g, &phys, &len) == 0);
    assert(phys == 0x17000000ULL && len == 0x2000ULL);
#ifndef ENOSPC
#define ENOSPC 28
#endif
    assert(nv_rs_mock_rmapi_registered == 1);
    assert(nv_rs_mock_hwmon_registered == 1);
    assert(nv_rs_mock_hwmon_gpu_id == NV_RS_PLAT_GPU_ID);
    assert(nv_rs_mock_hwmon_cap_mw == 15000U && nv_rs_mock_hwmon_tmax == 95U && nv_rs_mock_hwmon_tcrit == 105U);
    assert(nv_rs_mock_rmapi_early_read_rc == 0 && nv_rs_mock_rmapi_early_boot42 == 0x15b000a2U);
    assert(nv_rs_mock_rmapi_desc.domain == NV_RS_PLAT_DOMAIN);
    assert(nv_rs_mock_rmapi_desc.device == NV_RS_GV11B_PCI_DEVICE);
    assert(nv_rs_mock_rmapi_desc.boot0 == 0x15b000a2U);
    assert(nv_rs_mock_rmapi_desc.dma_bits == 40U);
    assert(nv_rs_mock_rmapi_desc.bar0 == 0x17000000ULL);
    assert(nv_rs_mock_rmapi_read32 != NULL);
    assert(nv_rs_mock_rmapi_read32(nv_rs_mock_rmapi_cookie, 0xa00, &val) == 0 && val == 0x15b000a2U);
    assert(nv_rs_platform_write32(g, 0x100, 0x1234abcdU) == 0);
    assert(nv_rs_platform_read32(g, 0x100, &val) == 0 && val == 0x1234abcdU);
    assert(nv_rs_platform_read32(g, 0x101, &val) == -EINVAL);
    assert(nv_rs_platform_read32(g, 0x2000, &val) == -ERANGE);

    bar0[NV_RS_PMC_INTR_EN_0_OFF / 4] = 0U;
    bar0[NV_RS_PMC_INTR_EN_1_OFF / 4] = 0U;
    bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] = 0U;
    bar0[NV_RS_PMC_INTR_EN_CLEAR_1 / 4] = 0U;
    nv_rs_platform_remove(&pdev);
    assert(nv_rs_mock_rmapi_registered == 0);
    assert(nv_rs_mock_hwmon_registered == 0);
    assert(nv_rs_mock_rmapi_read32 == NULL);
    assert(!nv_rs_mock_gpu_in_use);
    assert(c_gpu.enabled == 0 && c_pwr.enabled == 0 && c_fuse.enabled == 0);
    assert(rst.deasserted == 0);
    assert(!pdev.dev.pm_enabled && pdev.dev.pm_usage == 0);
    assert(bar0[NV_RS_PMC_INTR_EN_0_OFF / 4] == 0U && bar0[NV_RS_PMC_INTR_EN_1_OFF / 4] == 0U);
    assert(bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] == 0U && bar0[NV_RS_PMC_INTR_EN_CLEAR_1 / 4] == 0U);

    /* RMAPI add failure must roll back the reader kref cleanly without leaking g. */
    nv_rs_mock_rmapi_add_fail = -ENOSPC;
    assert(nv_rs_platform_probe(&pdev) == 0);
    assert(nv_rs_mock_rmapi_registered == 0);
    nv_rs_platform_remove(&pdev);
    nv_rs_mock_rmapi_add_fail = 0;
    assert(!nv_rs_mock_gpu_in_use);

    /* Deferred optional nonstall IRQ does not block level-0 discovery, but defers bringup >= 1. */
    pdev.irqs[1] = -EPROBE_DEFER;
    tegra_gv11b_bringup = 0U;
    assert(nv_rs_platform_probe(&pdev) == 0);
    assert(nv_rs_mock_rmapi_registered == 1);
    nv_rs_platform_remove(&pdev);
    assert(!nv_rs_mock_gpu_in_use);

    tegra_gv11b_bringup = 1U;
    assert(nv_rs_platform_probe(&pdev) == -EPROBE_DEFER);
    tegra_gv11b_bringup = 0U;
    pdev.irqs[1] = 71;
    assert(!nv_rs_mock_gpu_in_use);
    assert(c_gpu.enabled == 0 && c_pwr.enabled == 0 && c_fuse.enabled == 0);
    assert(rst.deasserted == 0 && !pdev.dev.pm_enabled && pdev.dev.pm_usage == 0);

    /* All-ones BOOT_0 read must fail probe cleanly even if BOOT_42 looks valid, without touching PMC IRQ regs. */
    bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] = 0U;
    bar0[NV_RS_PMC_INTR_EN_CLEAR_1 / 4] = 0U;
    bar0[0] = U32_MAX;
    bar0[0xa00 / 4] = 0x15b000a2U;
    assert(nv_rs_platform_probe(&pdev) == -ENODEV);
    assert(nv_rs_mock_rmapi_registered == 0);
    assert(!nv_rs_mock_gpu_in_use);
    assert(c_gpu.enabled == 0 && rst.deasserted == 0 && !pdev.dev.pm_enabled);
    assert(bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] == 0U && bar0[NV_RS_PMC_INTR_EN_CLEAR_1 / 4] == 0U);

    /* Non-GV11B chip tuple must fail probe cleanly with full rollback and no PMC IRQ writes. */
    bar0[0] = 0x15b000a2U;
    bar0[0xa00 / 4] = 0x140000a1U;
    assert(nv_rs_platform_probe(&pdev) == -ENODEV);
    assert(nv_rs_mock_rmapi_registered == 0);
    assert(!nv_rs_mock_gpu_in_use);
    assert(c_gpu.enabled == 0 && rst.deasserted == 0 && !pdev.dev.pm_enabled);
    assert(bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] == 0U && bar0[NV_RS_PMC_INTR_EN_CLEAR_1 / 4] == 0U);

    /* Tegra genpd (pm_domain != NULL) owns GPU reset via MRQ_PG; direct reset_control is skipped. */
    {
        struct generic_pm_domain dummy_genpd = { 0 };
        bar0[0] = 0x15b000a2U;
        bar0[0xa00 / 4] = 0x15b000a2U;
        pdev.dev.pm_domain = &dummy_genpd;
        rst.deasserted = 0;
        assert(nv_rs_platform_probe(&pdev) == 0);
        assert(rst.deasserted == 0);
        nv_rs_platform_remove(&pdev);
        pdev.dev.pm_domain = NULL;
        assert(!nv_rs_mock_gpu_in_use);
    }

    /* GV11B firmware bundle load/rollback, sysmem BAR2 bind, and platform IRQs. */
    {
        static u8 acr_buf[24832];
        static u8 pmu_bl_buf[1280];
        static u8 sig_buf[108];
        static u8 pmu_desc_buf[0x290];
        static u8 pmu_img_buf[0x500];
        static u8 fecs_buf[528];
        static u8 gpccs_buf[528];
        static u8 net_buf[24];
        static u8 inst_page[4096];
        static u8 cold_inst_page[NV_RS_GV11B_INST_BLOCK_BYTES];
        static struct firmware fw_objs[NV_RS_GV11B_FW_COUNT];
        u64 inst_dma = 0;
        u32 bar2_reg = 0;
        unsigned int i;

        put32(acr_buf, 0x00, 0x10deU);
        put32(acr_buf, 0x04, 1U);
        put32(acr_buf, 0x08, 0x6100U);
        put32(acr_buf, 0x0c, 0x100U);
        put32(acr_buf, 0x10, 0x200U);
        put32(acr_buf, 0x14, 0x5f00U);

        put32(pmu_bl_buf, 0x00, 0x10deU);
        put32(pmu_bl_buf, 0x04, 1U);
        put32(pmu_bl_buf, 0x08, 0x500U);
        put32(pmu_bl_buf, 0x0c, 0x100U);
        put32(pmu_bl_buf, 0x10, 0x200U);
        put32(pmu_bl_buf, 0x14, 0x300U);

        put32(pmu_desc_buf, 0x00, 0x290U);
        put32(pmu_desc_buf, 0x04, 0x400U);
        put32(pmu_desc_buf, 0x54, 0x100U);
        put32(pmu_desc_buf, 0x58, 0x5e00U);
        put32(pmu_desc_buf, 0x5c, 0x5e00U);
        put32(pmu_desc_buf, 0x64, 0x400U);

        put32(fecs_buf, 0x04, 0x100U);
        put32(fecs_buf, 0x08, 0x7e00U);
        put32(fecs_buf, 0x0c, 0x7e00U);

        put32(gpccs_buf, 0x04, 0x100U);
        put32(gpccs_buf, 0x08, 0x3400U);
        put32(gpccs_buf, 0x0c, 0x3400U);

        put32(net_buf, 0x04, 1U);
        put32(net_buf, 0x08, 1U);
        put32(net_buf, 0x0c, 4U);
        put32(net_buf, 0x10, 20U);

        fw_objs[0] = (struct firmware){ .size = sizeof(acr_buf), .data = acr_buf };
        fw_objs[1] = (struct firmware){ .size = sizeof(pmu_bl_buf), .data = pmu_bl_buf };
        fw_objs[2] = (struct firmware){ .size = sizeof(sig_buf), .data = sig_buf };
        fw_objs[3] = (struct firmware){ .size = sizeof(pmu_desc_buf), .data = pmu_desc_buf };
        fw_objs[4] = (struct firmware){ .size = sizeof(pmu_img_buf), .data = pmu_img_buf };
        fw_objs[5] = (struct firmware){ .size = sizeof(fecs_buf), .data = fecs_buf };
        fw_objs[6] = (struct firmware){ .size = sizeof(sig_buf), .data = sig_buf };
        fw_objs[7] = (struct firmware){ .size = sizeof(gpccs_buf), .data = gpccs_buf };
        fw_objs[8] = (struct firmware){ .size = sizeof(sig_buf), .data = sig_buf };
        fw_objs[9] = (struct firmware){ .size = sizeof(net_buf), .data = net_buf };
        for (i = 0; i < NV_RS_GV11B_FW_COUNT; i++)
            nv_rs_mock_fw_table[i] = &fw_objs[i];

        bar0[0] = 0x15b000a2U;
        bar0[0xa00 / 4] = 0x15b000a2U;
        assert(nv_rs_platform_probe(&pdev) == 0);
        g = (struct nv_rs_platform_gpu *)platform_get_drvdata(&pdev);

        /* Partial request_firmware failure must release earlier blobs (0 held). */
        nv_rs_mock_fw_fail_idx = 5;
        assert(nv_rs_platform_load_gv11b_fw(g) == -ENOENT);
        assert(nv_rs_mock_fw_held == 0);
        nv_rs_mock_fw_fail_idx = -1;

        /* Validation failure must also release all 10 blobs cleanly. */
        fw_objs[2].size = 64U;
        assert(nv_rs_platform_load_gv11b_fw(g) == -EINVAL);
        assert(nv_rs_mock_fw_held == 0);
        fw_objs[2].size = sizeof(sig_buf);

        /* Valid bundle loads cleanly and is idempotent. */
        assert(nv_rs_platform_load_gv11b_fw(g) == 0);
        assert(nv_rs_mock_fw_held == NV_RS_GV11B_FW_COUNT);
        assert(nv_rs_platform_load_gv11b_fw(g) == 0);
        assert(nv_rs_mock_fw_held == NV_RS_GV11B_FW_COUNT);

        /* Sysmem BAR2 bind rejects >= 1ULL << 40 DMA addresses without leaking. */
        memset(inst_page, 0xaa, sizeof(inst_page));
        pdev.dev.mock_inst_cpu = inst_page;
        pdev.dev.mock_inst_dma = (1ULL << 40);
        assert(nv_rs_platform_alloc_inst_block(g, &inst_dma, &bar2_reg) == -EINVAL);
        assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees);

        /* Valid 40-bit coherent sysmem DMA address succeeds and zeros page. */
        pdev.dev.mock_inst_dma = 0x123450000ULL;
        assert(nv_rs_platform_alloc_inst_block(g, &inst_dma, &bar2_reg) == 0);
        assert(inst_dma == 0x123450000ULL);
        assert(bar2_reg == (0xc0000000U | (2U << 28) | (u32)(inst_dma >> 12)));
        assert(inst_page[0] == 0 && inst_page[4095] == 0);

        /* Platform IRQs filter raw status against EN_{0,1}, mask EN_CLEAR (0x180/0x184) in
         * top-half, re-arm cleared sources via EN_SET (0x160/0x164), and quarantine stuck ones. */
        assert(nv_rs_platform_irq_register(g) == 0);
        assert(nv_rs_mock_irqs[0].active && nv_rs_mock_irqs[1].active);
        bar0[NV_RS_PMC_INTR_EN_0_OFF / 4] = 0x00000101U;
        bar0[NV_RS_PMC_INTR_EN_1_OFF / 4] = 0x00000020U;
        bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] = 0;
        bar0[NV_RS_PMC_INTR_EN_CLEAR_1 / 4] = 0;
        bar0[NV_RS_PMC_INTR_EN_SET_0 / 4] = 0;
        bar0[NV_RS_PMC_INTR_EN_SET_1 / 4] = 0;

        /* Disabled status bit on shared IRQ line must return IRQ_NONE without EN_CLEAR/EN_SET. */
        bar0[NV_RS_PMC_INTR_0_OFF / 4] = 0x80000000U;
        assert(nv_rs_mock_irqs[0].top(nv_rs_mock_irqs[0].irq, nv_rs_mock_irqs[0].dev_id) == IRQ_NONE);
        assert(bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] == 0U && bar0[NV_RS_PMC_INTR_EN_SET_0 / 4] == 0U);
        assert(nv_rs_platform_irq_count(g) == 0UL);

        bar0[NV_RS_PMC_INTR_0_OFF / 4] = 0x00000101U;
        assert(nv_rs_mock_irqs[0].top(nv_rs_mock_irqs[0].irq, nv_rs_mock_irqs[0].dev_id) == IRQ_WAKE_THREAD);
        assert(bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] == 0x00000101U);
        bar0[NV_RS_PMC_INTR_0_OFF / 4] = 0U;
        assert(nv_rs_mock_irqs[0].thread(nv_rs_mock_irqs[0].irq, nv_rs_mock_irqs[0].dev_id) == IRQ_HANDLED);
        assert(bar0[NV_RS_PMC_INTR_EN_SET_0 / 4] == 0x00000101U);
        assert(g->irq_stuck_stall == 0U);

        bar0[NV_RS_PMC_INTR_1_OFF / 4] = 0x00000020U;
        assert(nv_rs_mock_fire_irq(1) == IRQ_HANDLED);
        assert(bar0[NV_RS_PMC_INTR_EN_CLEAR_1 / 4] == 0x00000020U);
        assert(bar0[NV_RS_PMC_INTR_EN_SET_1 / 4] == 0U);
        assert(g->irq_stuck_nonstall == 0x00000020U);
        assert(nv_rs_platform_irq_count(g) == 2UL);

        /* A quarantined source is re-armed by the next thread run on its line once it has cleared,
         * while a newly pending source that stays asserted is quarantined in turn. */
        bar0[NV_RS_PMC_INTR_EN_1_OFF / 4] = 0x00000060U;
        bar0[NV_RS_PMC_INTR_EN_SET_1 / 4] = 0U;
        bar0[NV_RS_PMC_INTR_1_OFF / 4] = 0x00000040U;
        assert(nv_rs_mock_fire_irq(1) == IRQ_HANDLED);
        assert(bar0[NV_RS_PMC_INTR_EN_SET_1 / 4] == 0x00000020U);
        assert(g->irq_stuck_nonstall == 0x00000040U);
        bar0[NV_RS_PMC_INTR_1_OFF / 4] = 0U;

        /* BAR2 bind rejects pending BIND_STATUS timeout and preserves DMA record when free cannot unbind. */
        bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = NV_RS_PBUS_BIND_STATUS_BAR2_MASK;
        assert(nv_rs_platform_bind_bar2(g) == -ETIMEDOUT);
        assert(!g->bar2_bound && g->bar2_hw_written);
        {
            int frees_before = pdev.dev.mock_inst_frees;
            nv_rs_platform_free_inst_block(g);
            assert(pdev.dev.mock_inst_frees == frees_before);
            assert(g->inst_cpu == inst_page && g->inst_dma == inst_dma);
        }
        bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = 0U;

        nv_rs_mock_bar2_addr = &bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4];
        nv_rs_mock_bar2_read_mask = 0x7fffffffU;
        nv_rs_mock_readl_hook = nv_rs_mock_test_readl;
        assert(nv_rs_platform_bind_bar2(g) == -EIO);
        assert(!g->bar2_bound && g->bar2_hw_written);
        nv_rs_mock_readl_hook = NULL;
        nv_rs_mock_bar2_read_mask = 0xffffffffU;
        nv_rs_mock_bar2_addr = NULL;

        /* remove() masks IRQs (0x180/0x184), unbinds BAR2 before dma_free_coherent + after PM off,
         * releases hwmon and all firmware blobs cleanly. */
        pdev.dev.mock_free_saw_bar2_unbound = false;
        pdev.dev.mock_free_saw_pm_off = false;
        nv_rs_platform_remove(&pdev);
        assert(!nv_rs_mock_gpu_in_use);
        assert(bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] == NV_RS_PMC_INTR_EN_CLEAR_ALL);
        assert(bar0[NV_RS_PMC_INTR_EN_CLEAR_1 / 4] == NV_RS_PMC_INTR_EN_CLEAR_ALL);
        assert((bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4] & NV_RS_PBUS_BAR2_BLOCK_MODE_BIT) == 0U);
        assert(pdev.dev.mock_free_saw_bar2_unbound && pdev.dev.mock_free_saw_pm_off);
        assert(nv_rs_mock_hwmon_registered == 0);
        assert(nv_rs_mock_fw_held == 0);
        assert(!nv_rs_mock_irqs[0].active && !nv_rs_mock_irqs[1].active);
        assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees);

        /* tegra_gv11b_bringup=1 loads FW + allocs inst block + registers IRQs without binding BAR2. */
        bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4] = 0U;
        bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = 0U;
        tegra_gv11b_bringup = 1U;
        assert(nv_rs_platform_probe(&pdev) == 0);
        g = (struct nv_rs_platform_gpu *)platform_get_drvdata(&pdev);
        assert(g != NULL && g->fw_loaded && !g->bar2_bound && !g->bar2_hw_written);
        assert(bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4] == 0U);
        assert(nv_rs_mock_fw_held == NV_RS_GV11B_FW_COUNT);
        assert(nv_rs_mock_irqs[0].active && nv_rs_mock_irqs[1].active);
        nv_rs_platform_remove(&pdev);
        assert(!nv_rs_mock_gpu_in_use && nv_rs_mock_fw_held == 0 && !nv_rs_mock_irqs[0].active);
        assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees);

        /* tegra_gv11b_bringup=2 performs FW + sysmem BAR2 alloc/bind + IRQ during probe. */
        bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4] = 0U;
        tegra_gv11b_bringup = 2U;
        pdev.dev.mock_free_saw_bar2_unbound = false;
        pdev.dev.mock_free_saw_pm_off = false;
        assert(nv_rs_platform_probe(&pdev) == 0);
        g = (struct nv_rs_platform_gpu *)platform_get_drvdata(&pdev);
        assert(g != NULL && g->fw_loaded && g->bar2_bound);
        assert(bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4] == bar2_reg);
        assert(nv_rs_mock_fw_held == NV_RS_GV11B_FW_COUNT);
        assert(nv_rs_mock_hwmon_registered == 1 && nv_rs_mock_rmapi_registered == 1);
        assert(nv_rs_mock_irqs[0].active && nv_rs_mock_irqs[1].active);

        /* An unbind whose BAR2_BLOCK readback still reports virtual mode keeps DMA ownership. */
        {
            int frees_before = pdev.dev.mock_inst_frees;

            nv_rs_mock_bar2_addr = &bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4];
            nv_rs_mock_bar2_read_set = NV_RS_PBUS_BAR2_BLOCK_MODE_BIT;
            nv_rs_mock_readl_hook = nv_rs_mock_test_readl;
            assert(nv_rs_platform_unbind_bar2(g) == -EIO);
            assert(!g->bar2_bound && g->bar2_hw_written);
            nv_rs_platform_free_inst_block(g);
            assert(pdev.dev.mock_inst_frees == frees_before && g->inst_cpu == inst_page);
            nv_rs_mock_readl_hook = NULL;
            nv_rs_mock_bar2_read_set = 0U;
            nv_rs_mock_bar2_addr = NULL;
        }
        nv_rs_platform_remove(&pdev);
        assert(!nv_rs_mock_gpu_in_use && nv_rs_mock_fw_held == 0 && nv_rs_mock_hwmon_registered == 0);
        assert(nv_rs_mock_rmapi_registered == 0 && !nv_rs_mock_irqs[0].active);
        assert((bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4] & NV_RS_PBUS_BAR2_BLOCK_MODE_BIT) == 0U);
        assert(pdev.dev.mock_free_saw_bar2_unbound && pdev.dev.mock_free_saw_pm_off);

        /* A BAR2 bind failure during bringup=2 after FW + DMA + IRQ setup rolls back everything. */
        pdev.res[0].end = 0x17000fffULL;
        assert(nv_rs_platform_probe(&pdev) == -ERANGE);
        pdev.res[0].end = 0x17001fffULL;
        assert(nv_rs_mock_fw_held == 0);
        assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees);
        assert(!nv_rs_mock_irqs[0].active && !nv_rs_mock_irqs[1].active);
        assert(!nv_rs_mock_gpu_in_use && nv_rs_mock_hwmon_registered == 0 && nv_rs_mock_rmapi_registered == 0);
        assert(c_gpu.enabled == 0 && rst.deasserted == 0 && !pdev.dev.pm_enabled && pdev.dev.pm_usage == 0);

        /* A firmware load error during tegra_gv11b_bringup probe rolls back hwmon, RMAPI, power, and clocks cleanly. */
        nv_rs_mock_fw_fail_idx = 3;
        assert(nv_rs_platform_probe(&pdev) == -ENOENT);
        nv_rs_mock_fw_fail_idx = -1;
        tegra_gv11b_bringup = 0U;
        assert(!nv_rs_mock_gpu_in_use && nv_rs_mock_hwmon_registered == 0 && nv_rs_mock_rmapi_registered == 0);
        assert(c_gpu.enabled == 0 && rst.deasserted == 0 && !pdev.dev.pm_enabled);

        /* Persistent BAR2 unbind failure + unconfirmed power-off: no MMIO after pm_runtime_disable,
         * and coherent DMA record is retained cleanly until suspend confirms DMA stop. */
        {
            struct generic_pm_domain dummy_genpd = { 0 };
            pdev.dev.pm_domain = &dummy_genpd;
            pdev.dev.mock_pm_stay_active = true;
            tegra_gv11b_bringup = 2U;
            assert(nv_rs_platform_probe(&pdev) == 0);
            bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = NV_RS_PBUS_BIND_STATUS_BAR2_MASK;
            nv_rs_mock_pm_guard_dev = &pdev.dev;
            nv_rs_mock_readl_hook = nv_rs_mock_test_readl;
            nv_rs_platform_remove(&pdev);
            nv_rs_mock_readl_hook = NULL;
            nv_rs_mock_pm_guard_dev = NULL;
            assert(!nv_rs_mock_gpu_in_use && !pdev.dev.pm_enabled);
            assert(pdev.dev.mock_dev_refs == 1 && nv_rs_mock_module_refs == 1 && nv_rs_mock_recs_live == 1);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees + 1);

            bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = 0U;
            pdev.dev.mock_pm_stay_active = false;
            nv_rs_platform_driver_unregister();
            assert(nv_rs_mock_plat_registered == 0);
            assert(pdev.dev.mock_dev_refs == 0 && nv_rs_mock_module_refs == 0 && nv_rs_mock_recs_live == 0);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees);
            pdev.dev.pm_domain = NULL;
            tegra_gv11b_bringup = 0U;
            assert(nv_rs_platform_driver_register() == 0);
        }

        /* A block retained after an unbind failure with unconfirmed suspension stays pinned across a
         * reprobe that fails before writing BAR2, until runtime suspend or reset confirms the stop. */
        {
            struct generic_pm_domain dummy_genpd = { 0 };
            pdev.dev.pm_domain = &dummy_genpd;
            pdev.dev.mock_pm_stay_active = true;
            tegra_gv11b_bringup = 2U;
            assert(nv_rs_platform_probe(&pdev) == 0);
            bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = NV_RS_PBUS_BIND_STATUS_BAR2_MASK;
            nv_rs_platform_remove(&pdev);
            bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = 0U;
            assert(pdev.dev.mock_dev_refs == 1);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees + 1);

            /* Reprobe fails at firmware load, before BAR2 is written; no reset, PM stays active. */
            nv_rs_mock_fw_fail_idx = 3;
            assert(nv_rs_platform_probe(&pdev) == -ENOENT);
            assert(!nv_rs_mock_gpu_in_use && !pdev.dev.pm_enabled && pdev.dev.pm_usage == 0);
            assert(pdev.dev.mock_dev_refs == 1);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees + 1);

            /* Same failure with confirmed runtime suspend frees the retained block. */
            pdev.dev.mock_pm_stay_active = false;
            assert(nv_rs_platform_probe(&pdev) == -ENOENT);
            assert(!nv_rs_mock_gpu_in_use);
            assert(pdev.dev.mock_dev_refs == 0);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees);

            /* Retain again, then a confirmed reset (PM still active) frees it on the failing reprobe. */
            pdev.dev.mock_pm_stay_active = true;
            nv_rs_mock_fw_fail_idx = -1;
            assert(nv_rs_platform_probe(&pdev) == 0);
            bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = NV_RS_PBUS_BIND_STATUS_BAR2_MASK;
            nv_rs_platform_remove(&pdev);
            bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = 0U;
            assert(pdev.dev.mock_dev_refs == 1);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees + 1);
            pdev.dev.pm_domain = NULL;
            nv_rs_mock_fw_fail_idx = 3;
            assert(nv_rs_platform_probe(&pdev) == -ENOENT);
            assert(!nv_rs_mock_gpu_in_use && rst.deasserted == 0);
            assert(pdev.dev.mock_dev_refs == 0);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees);

            nv_rs_mock_fw_fail_idx = -1;
            pdev.dev.mock_pm_stay_active = false;
            tegra_gv11b_bringup = 0U;
        }

        /* More retained blocks than a fixed table would hold each keep their record and a module
         * reference, so unload is refused until a confirmed stop releases them all. */
        {
            struct generic_pm_domain dummy_genpd = { 0 };
            unsigned int n;

            pdev.dev.pm_domain = &dummy_genpd;
            pdev.dev.mock_pm_stay_active = true;
            tegra_gv11b_bringup = 2U;
            for (n = 0; n < 10U; n++) {
                assert(nv_rs_platform_probe(&pdev) == 0);
                bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = NV_RS_PBUS_BIND_STATUS_BAR2_MASK;
                nv_rs_platform_remove(&pdev);
                bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = 0U;
            }
            assert(!nv_rs_mock_gpu_in_use && pdev.dev.mock_dev_refs == 10);
            assert(nv_rs_mock_module_refs == 10 && nv_rs_mock_recs_live == 10);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees + 10);

            pdev.dev.mock_pm_stay_active = false;
            nv_rs_mock_fw_fail_idx = 3;
            assert(nv_rs_platform_probe(&pdev) == -ENOENT);
            nv_rs_mock_fw_fail_idx = -1;
            assert(pdev.dev.mock_dev_refs == 0 && nv_rs_mock_module_refs == 0 && nv_rs_mock_recs_live == 0);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees);
        }

        /* A block first retained while the module exits cannot pin the module: the final sweep keeps
         * it pinned with its device reference and drops only the record. Runs last: it leaks by design. */
        {
            struct generic_pm_domain dummy_genpd = { 0 };

            pdev.dev.pm_domain = &dummy_genpd;
            pdev.dev.mock_pm_stay_active = true;
            tegra_gv11b_bringup = 2U;
            assert(nv_rs_platform_probe(&pdev) == 0);
            bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = NV_RS_PBUS_BIND_STATUS_BAR2_MASK;
            nv_rs_mock_module_going = true;
            nv_rs_platform_remove(&pdev);
            assert(nv_rs_mock_module_refs == 0 && nv_rs_mock_recs_live == 1);
            nv_rs_platform_driver_unregister();
            assert(nv_rs_mock_plat_registered == 0 && nv_rs_mock_recs_live == 0);
            assert(pdev.dev.mock_dev_refs == 1);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees + 1);
            nv_rs_mock_module_going = false;
            bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = 0U;
            pdev.dev.mock_pm_stay_active = false;
            pdev.dev.pm_domain = NULL;
            tegra_gv11b_bringup = 0U;
        }

        /* Cold bring-up cases run on the DMA slot pool; slot 0 is the BAR2 instance block,
         * kept distinct from inst_page which the preceding retained case leaves pinned. */
        pdev.dev.mock_inst_cpu = NULL;
        pdev.dev.mock_dma[0] = (struct nv_rs_mock_dma_slot){
            .cpu = cold_inst_page, .dma = 0x123460000ULL, .cap = sizeof(cold_inst_page) };
        test_cold_bringup(&pdev, &c_gpu, &rst, fw_objs, bar0);
    }

    nv_rs_platform_driver_unregister();
    assert(nv_rs_mock_plat_registered == 0);
    assert(nv_rs_mock_watches_live == 0 && nv_rs_mock_pd_devs_live == 0);
    test_platform_hwmon_live_poll();
    test_platform_io_vma_revocation();
    printf("platform_driver.c host fixture: PASS\n");
    return 0;
}
