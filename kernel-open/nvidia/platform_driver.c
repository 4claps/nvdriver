// SPDX-License-Identifier: MIT
/* Opt-in Tegra194 internal GV11B (0x15b, nvidia,gv11b) platform driver shim. */
#ifdef NV_RS_PLATFORM_HOST_FIXTURE
#include <limits.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef int32_t s32;
typedef int64_t s64;
typedef uint32_t u32;
typedef uint64_t u64;
typedef uint64_t resource_size_t;
#define __iomem
#define __init
#define __exit
#ifndef ENOENT
#define ENOENT 2
#endif
#ifndef EIO
#define EIO 5
#endif
#ifndef ENXIO
#define ENXIO 6
#endif
#ifndef ENOMEM
#define ENOMEM 12
#endif
#ifndef EAGAIN
#define EAGAIN 11
#endif
#ifndef EBUSY
#define EBUSY 16
#endif
#ifndef ENODEV
#define ENODEV 19
#endif
#ifndef EINVAL
#define EINVAL 22
#endif
#ifndef ENODATA
#define ENODATA 61
#endif
#ifndef ENOSPC
#define ENOSPC 28
#endif
#ifndef ERANGE
#define ERANGE 34
#endif
#ifndef EOPNOTSUPP
#define EOPNOTSUPP 95
#endif
#ifndef ETIMEDOUT
#define ETIMEDOUT 110
#endif
#ifndef EPROBE_DEFER
#define EPROBE_DEFER 517
#endif
#ifndef U32_MAX
#define U32_MAX UINT32_MAX
#endif
#ifndef GFP_KERNEL
#define GFP_KERNEL 0
#endif
#ifndef IORESOURCE_MEM
#define IORESOURCE_MEM 0x00000200U
#endif
#define DMA_BIT_MASK(bits) ((bits) == 64 ? UINT64_MAX : ((1ULL << (bits)) - 1ULL))
#define READ_ONCE(v) (v)
#define WRITE_ONCE(v, n) ((v) = (n))
#define IS_ERR(ptr) ((uintptr_t)(ptr) >= (uintptr_t)-4095L)
#define PTR_ERR(ptr) ((int)(intptr_t)(ptr))
#define ERR_PTR(err) ((void *)(intptr_t)(err))
#ifndef container_of
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#endif
#define module_param(name, type, perm)
#define MODULE_PARM_DESC(name, desc)
#define dev_info(dev, fmt, ...) ((void)(dev))
#define dev_warn(dev, fmt, ...) ((void)(dev))
#define dev_err(dev, fmt, ...) ((void)(dev))
#define dev_crit(dev, fmt, ...) ((void)(dev))
#define pr_info(fmt, ...) ((void)0)
#define pr_err(fmt, ...) ((void)0)
#define LINUX_VERSION_CODE 0x070306
#define KERNEL_VERSION(a, b, c) (((a) << 16) + ((b) << 8) + (c))
typedef uint8_t u8;
typedef uint16_t u16;
typedef u64 dma_addr_t;
typedef int irqreturn_t;
#define IRQ_NONE        0
#define IRQ_HANDLED     1
#define IRQ_WAKE_THREAD 2
#define IRQF_SHARED     0x00000080UL
typedef irqreturn_t (*irq_handler_t)(int, void *);
typedef struct { int counter; } atomic_t;
static inline int atomic_read(const atomic_t *v) { return v->counter; }
static inline void atomic_set(atomic_t *v, int i) { v->counter = i; }
static inline void atomic_inc(atomic_t *v) { v->counter++; }
static inline int atomic_inc_return(atomic_t *v) { return ++v->counter; }
typedef struct { s64 counter; } atomic64_t;
static inline s64 atomic64_read(const atomic64_t *v) { return v->counter; }
static inline void atomic64_inc(atomic64_t *v) { v->counter++; }
#ifndef smp_mb
#define smp_mb() ((void)0)
#endif
struct work_struct;
typedef void (*work_func_t)(struct work_struct *work);
struct work_struct {
    work_func_t func;
    bool pending;
    unsigned long delay;
};
struct delayed_work {
    struct work_struct work;
};
#define INIT_DELAYED_WORK(dw, f) \
    do { (dw)->work.func = (f); (dw)->work.pending = false; (dw)->work.delay = 0UL; } while (0)
static inline struct delayed_work *to_delayed_work(struct work_struct *w)
{
    return (struct delayed_work *)((char *)w - offsetof(struct delayed_work, work));
}
static inline unsigned long msecs_to_jiffies(unsigned int m) { return (unsigned long)m; }
#define NV_RS_MOCK_WORK_SLOTS 8U
static struct work_struct *nv_rs_mock_pending_works[NV_RS_MOCK_WORK_SLOTS];
static inline bool schedule_delayed_work(struct delayed_work *dw, unsigned long delay)
{
    unsigned int i;

    if (!dw || dw->work.pending)
        return false;
    dw->work.delay = delay;
    for (i = 0; i < NV_RS_MOCK_WORK_SLOTS; i++) {
        if (!nv_rs_mock_pending_works[i]) {
            dw->work.pending = true;
            nv_rs_mock_pending_works[i] = &dw->work;
            return true;
        }
    }
    return false;
}
static inline bool cancel_delayed_work_sync(struct delayed_work *dw)
{
    unsigned int i;
    bool was_pending = false;

    if (!dw)
        return false;
    for (i = 0; i < NV_RS_MOCK_WORK_SLOTS; i++) {
        if (nv_rs_mock_pending_works[i] == &dw->work) {
            nv_rs_mock_pending_works[i] = NULL;
            was_pending = true;
        }
    }
    dw->work.pending = false;
    dw->work.delay = 0UL;
    return was_pending;
}
#define NOTIFY_OK 0x0001
enum gpd_on_off_notify {
    GENPD_NOTIFY_PRE_OFF = 0,
    GENPD_NOTIFY_OFF,
    GENPD_NOTIFY_PRE_ON,
    GENPD_NOTIFY_ON,
};
struct notifier_block;
typedef int (*notifier_fn_t)(struct notifier_block *nb, unsigned long action, void *data);
struct notifier_block {
    notifier_fn_t notifier_call;
    struct notifier_block *next;
    int priority;
};
#include "platform_driver.h"
#include "rmapi_node.h"

struct kref { unsigned int count; };
static inline void kref_init(struct kref *k) { k->count = 1; }
static inline void kref_get(struct kref *k) { k->count++; }
static inline int kref_put(struct kref *k, void (*release)(struct kref *))
{
    if (k->count > 0 && --k->count == 0) {
        release(k);
        return 1;
    }
    return 0;
}

struct module;
#define THIS_MODULE ((struct module *)0)
static int nv_rs_mock_module_refs;
static bool nv_rs_mock_module_going;
static inline bool try_module_get(struct module *m)
{
    (void)m;
    if (nv_rs_mock_module_going)
        return false;
    nv_rs_mock_module_refs++;
    return true;
}
static inline void module_put(struct module *m)
{
    (void)m;
    if (nv_rs_mock_module_refs > 0)
        nv_rs_mock_module_refs--;
}

struct mutex { int locked; };
#ifndef DEFINE_MUTEX
#define DEFINE_MUTEX(name) struct mutex name = { 0 }
#endif
static inline void mutex_init(struct mutex *m) { m->locked = 0; }
static inline void mutex_lock(struct mutex *m) { m->locked = 1; }
static inline void mutex_unlock(struct mutex *m) { m->locked = 0; }
typedef struct { int locked; } spinlock_t;
static inline void spin_lock_init(spinlock_t *l) { l->locked = 0; }
#define spin_lock_irqsave(lock, flags) \
    do { (flags) = 0; (lock)->locked = 1; } while (0)
#define spin_unlock_irqrestore(lock, flags) \
    do { (void)(flags); (lock)->locked = 0; } while (0)
struct of_device_id { const char *compatible; };
struct resource { resource_size_t start; resource_size_t end; unsigned long flags; };
static inline resource_size_t resource_size(const struct resource *r)
{
    return (r && r->end >= r->start) ? (r->end - r->start + 1) : 0;
}
/* Coherent DMA pool: each alloc takes the first idle slot with enough capacity. */
#define NV_RS_MOCK_DMA_SLOTS 6
struct nv_rs_mock_dma_slot {
    void *cpu;
    dma_addr_t dma;
    size_t cap;
    size_t alloc_size;
    bool live;
};
struct device {
    u64 dma_mask;
    bool pm_enabled;
    int pm_usage;
    bool mock_pm_stay_active;
    bool mock_genpd_poweroff_fail;
    int mock_resume_fail;
    int mock_genpd_add_fail;
    struct notifier_block *mock_genpd_nb;
    void (*release)(struct device *dev);
    bool mock_registered;
    bool mock_pm_suspended;
    int mock_refcount;
    char mock_name[32];
    int mock_dev_refs;
    void *pm_domain;
    void *mock_inst_cpu;
    dma_addr_t mock_inst_dma;
    size_t mock_inst_alloc_size;
    int mock_inst_allocs;
    int mock_inst_frees;
    bool mock_free_saw_bar2_unbound;
    bool mock_free_saw_pm_off;
    bool mock_dma_coherent;
    struct nv_rs_mock_dma_slot mock_dma[NV_RS_MOCK_DMA_SLOTS];
    int mock_dma_allocs;
    int mock_dma_frees;
};
struct generic_pm_domain {
    struct notifier_block *power_notifiers;
    bool mock_poweroff_fail;
    int mock_add_fail;
    int mock_remove_fail;
    int mock_add_device_fail;
    int mock_dev_remove_fail;
    unsigned int attached_devs;
};
static int nv_rs_mock_pd_devs_live;
struct completion { bool done; };
#define DECLARE_COMPLETION_ONSTACK(name) struct completion name = { false }
static inline void complete(struct completion *c) { if (c) c->done = true; }
static bool nv_rs_mock_defer_pd_dev_release;
static struct device *nv_rs_mock_deferred_release_dev;
static int nv_rs_mock_deferred_release_runs;
static int nv_rs_mock_release_mod_refs_seen;
static inline struct generic_pm_domain *pd_to_genpd(void *pd)
{
    return (struct generic_pm_domain *)pd;
}
static inline void device_initialize(struct device *dev)
{
    if (dev) {
        dev->mock_refcount = 1;
        dev->mock_registered = false;
    }
}
static inline int dev_set_name(struct device *dev, const char *fmt, ...)
{
    va_list ap;

    if (!dev || !fmt)
        return -EINVAL;
    va_start(ap, fmt);
    vsnprintf(dev->mock_name, sizeof(dev->mock_name), fmt, ap);
    va_end(ap);
    return 0;
}
static inline int device_add(struct device *dev)
{
    if (!dev)
        return -EINVAL;
    dev->mock_registered = true;
    nv_rs_mock_pd_devs_live++;
    return 0;
}
static inline struct device *get_device(struct device *dev)
{
    if (dev) {
        dev->mock_dev_refs++;
        dev->mock_refcount++;
    }
    return dev;
}
static inline void put_device(struct device *dev)
{
    if (!dev)
        return;
    if (dev->mock_dev_refs > 0)
        dev->mock_dev_refs--;
    if (dev->release && dev->mock_refcount > 0 && --dev->mock_refcount == 0) {
        if (nv_rs_mock_defer_pd_dev_release && !nv_rs_mock_deferred_release_dev)
            nv_rs_mock_deferred_release_dev = dev;
        else
            dev->release(dev);
    }
}
static inline void wait_for_completion(struct completion *c)
{
    if (!c)
        return;
    while (!c->done && nv_rs_mock_deferred_release_dev) {
        struct device *d = nv_rs_mock_deferred_release_dev;

        nv_rs_mock_deferred_release_dev = NULL;
        nv_rs_mock_release_mod_refs_seen = nv_rs_mock_module_refs;
        nv_rs_mock_deferred_release_runs++;
        d->release(d);
    }
    if (!c->done)
        abort();
}
static inline void device_unregister(struct device *dev)
{
    if (!dev)
        return;
    if (dev->mock_registered) {
        dev->mock_registered = false;
        if (nv_rs_mock_pd_devs_live > 0)
            nv_rs_mock_pd_devs_live--;
        put_device(dev);
    }
}
static void nv_rs_mock_record_dma_free(struct device *dev);
enum dev_dma_attr { DEV_DMA_NOT_SUPPORTED, DEV_DMA_NON_COHERENT, DEV_DMA_COHERENT };
static enum dev_dma_attr device_get_dma_attr(struct device *dev)
{
    return dev->mock_dma_coherent ? DEV_DMA_COHERENT : DEV_DMA_NON_COHERENT;
}
struct firmware {
    size_t size;
    const u8 *data;
};
static int nv_rs_mock_fw_fail_idx = -1;
static int nv_rs_mock_fw_held;
static const struct firmware *nv_rs_mock_fw_table[NV_RS_GV11B_FW_COUNT];
static const char *nv_rs_gv11b_fw_path(unsigned int idx);
static int request_firmware(const struct firmware **fw_out, const char *name, struct device *dev)
{
    unsigned int i;
    (void)dev;
    if (!fw_out || !name)
        return -EINVAL;
    for (i = 0; i < NV_RS_GV11B_FW_COUNT; i++) {
        const char *expected = nv_rs_gv11b_fw_path(i);
        if (expected && strcmp(name, expected) == 0) {
            if ((int)i == nv_rs_mock_fw_fail_idx || !nv_rs_mock_fw_table[i])
                return -ENOENT;
            *fw_out = nv_rs_mock_fw_table[i];
            nv_rs_mock_fw_held++;
            return 0;
        }
    }
    return -ENOENT;
}
static void release_firmware(const struct firmware *fw)
{
    if (fw && nv_rs_mock_fw_held > 0)
        nv_rs_mock_fw_held--;
}
static void *dma_alloc_coherent(struct device *dev, size_t size, dma_addr_t *dma_handle, int gfp)
{
    unsigned int i;

    (void)gfp;
    if (!dev || !dma_handle)
        return NULL;
    for (i = 0; i < NV_RS_MOCK_DMA_SLOTS; i++) {
        struct nv_rs_mock_dma_slot *slot = &dev->mock_dma[i];

        if (slot->cpu && !slot->live && slot->cap >= size) {
            slot->live = true;
            slot->alloc_size = size;
            *dma_handle = slot->dma;
            dev->mock_dma_allocs++;
            return slot->cpu;
        }
    }
    /* No pool configured: hand out the single BAR2 instance-block page. */
    if (!dev->mock_inst_cpu || size > NV_RS_GV11B_INST_BLOCK_BYTES)
        return NULL;
    *dma_handle = dev->mock_inst_dma;
    dev->mock_inst_alloc_size = size;
    dev->mock_inst_allocs++;
    return dev->mock_inst_cpu;
}
/* Frees issued while the device is still runtime-active (GPU not yet powered down). */
static int nv_rs_mock_dma_frees_powered;
static void dma_free_coherent(struct device *dev, size_t size, void *cpu_addr, dma_addr_t dma_handle)
{
    unsigned int i;

    if (!dev || !cpu_addr)
        return;
    if (dev->pm_usage > 0)
        nv_rs_mock_dma_frees_powered++;
    for (i = 0; i < NV_RS_MOCK_DMA_SLOTS; i++) {
        struct nv_rs_mock_dma_slot *slot = &dev->mock_dma[i];

        if (slot->live && slot->cpu == cpu_addr && slot->dma == dma_handle &&
            slot->alloc_size == size) {
            nv_rs_mock_record_dma_free(dev);
            slot->live = false;
            slot->alloc_size = 0;
            dev->mock_dma_frees++;
            return;
        }
    }
    if (dev->mock_inst_frees < dev->mock_inst_allocs &&
        dev->mock_inst_cpu &&
        cpu_addr == dev->mock_inst_cpu &&
        dma_handle == dev->mock_inst_dma &&
        size == dev->mock_inst_alloc_size) {
        nv_rs_mock_record_dma_free(dev);
        dev->mock_inst_frees++;
    }
}
static int nv_rs_mock_kv_live;
static void *kvmalloc(size_t size, int gfp)
{
    void *p;

    (void)gfp;
    p = malloc(size);
    if (p)
        nv_rs_mock_kv_live++;
    return p;
}
static void kvfree(void *p)
{
    if (p) {
        nv_rs_mock_kv_live--;
        free(p);
    }
}
static unsigned long nv_rs_mock_delay_us;
static void udelay(unsigned long us) { nv_rs_mock_delay_us += us; }
static void usleep_range(unsigned long min, unsigned long max)
{
    (void)max;
    nv_rs_mock_delay_us += min;
}
struct nv_rs_mock_irq_slot {
    bool active;
    int irq;
    irq_handler_t top;
    irq_handler_t thread;
    void *dev_id;
};
static struct nv_rs_mock_irq_slot nv_rs_mock_irqs[2];
static int request_threaded_irq(unsigned int irq, irq_handler_t handler, irq_handler_t thread_fn,
                                unsigned long flags, const char *name, void *dev)
{
    unsigned int idx;
    (void)flags;
    (void)name;
    for (idx = 0; idx < 2; idx++) {
        if (!nv_rs_mock_irqs[idx].active) {
            nv_rs_mock_irqs[idx].active = true;
            nv_rs_mock_irqs[idx].irq = (int)irq;
            nv_rs_mock_irqs[idx].top = handler;
            nv_rs_mock_irqs[idx].thread = thread_fn;
            nv_rs_mock_irqs[idx].dev_id = dev;
            return 0;
        }
    }
    return -ENOSPC;
}
static void free_irq(unsigned int irq, void *dev_id)
{
    unsigned int idx;
    for (idx = 0; idx < 2; idx++) {
        if (nv_rs_mock_irqs[idx].active &&
            nv_rs_mock_irqs[idx].irq == (int)irq &&
            nv_rs_mock_irqs[idx].dev_id == dev_id) {
            nv_rs_mock_irqs[idx].active = false;
            nv_rs_mock_irqs[idx].top = NULL;
            nv_rs_mock_irqs[idx].thread = NULL;
            nv_rs_mock_irqs[idx].dev_id = NULL;
        }
    }
}
/* Host-fixture stand-ins for the Rust validators in src/nvidia/kernel/gv11b_platform.rs;
 * limits mirror the constants of src/nvidia/src/gpu/gv11b_fw.rs and mmu/bar2.rs. */
#define NV_RS_MOCK_NVFW_BIN_MAGIC         0x10deU
#define NV_RS_MOCK_NVFW_BIN_HDR_VERSION   1U
#define NV_RS_MOCK_NVFW_BIN_HDR_BYTES     24U
#define NV_RS_MOCK_CTXSW_DESC_FILE_BYTES  528U
#define NV_RS_MOCK_CTXSW_DESC_HDR_BYTES   16U
#define NV_RS_MOCK_PMU_UCODE_DESC_BYTES   0x290U
#define NV_RS_MOCK_NETLIST_HDR_BYTES      8U
#define NV_RS_MOCK_NETLIST_MAX_BYTES      (256U * 1024U)
#define NV_RS_MOCK_NETLIST_MAX_REGIONS    64U
#define NV_RS_MOCK_BAR2_INST_ALIGN_MASK   (NV_RS_GV11B_INST_BLOCK_BYTES - 1U)
#define NV_RS_MOCK_BAR2_DMA_BITS          40U
#define NV_RS_MOCK_BAR2_PTR_SHIFT         12U
#define NV_RS_MOCK_BAR2_BIND_VIRTUAL      0xc0000000U
#define NV_RS_MOCK_BAR2_TARGET_SYS_COH    (2U << 28)
static u32 nv_rs_mock_rd32_le(const u8 *p)
{
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}
static int nv_rs_gv11b_validate_acr(const u8 *b, size_t len, u32 *out_off, u32 *out_sz)
{
    u32 bin_sz, hdr_off, d_off, d_sz;
    if (!b || len < NV_RS_MOCK_NVFW_BIN_HDR_BYTES ||
        nv_rs_mock_rd32_le(b) != NV_RS_MOCK_NVFW_BIN_MAGIC)
        return -EINVAL;
    if (nv_rs_mock_rd32_le(b + 4) != NV_RS_MOCK_NVFW_BIN_HDR_VERSION)
        return -EINVAL;
    bin_sz = nv_rs_mock_rd32_le(b + 8);
    hdr_off = nv_rs_mock_rd32_le(b + 12);
    d_off = nv_rs_mock_rd32_le(b + 16);
    d_sz = nv_rs_mock_rd32_le(b + 20);
    if (bin_sz < NV_RS_MOCK_NVFW_BIN_HDR_BYTES || bin_sz > len ||
        hdr_off < NV_RS_MOCK_NVFW_BIN_HDR_BYTES || hdr_off > d_off || d_sz == 0 ||
        d_off + d_sz > bin_sz)
        return -EINVAL;
    if (out_off) *out_off = d_off;
    if (out_sz) *out_sz = d_sz;
    return 0;
}
static int nv_rs_gv11b_validate_falcon_desc(const u8 *b, size_t len, u32 *out_imem, u32 *out_entry)
{
    u32 start, sz, imem, entry;
    if (!b || len < NV_RS_MOCK_CTXSW_DESC_FILE_BYTES)
        return -EINVAL;
    start = nv_rs_mock_rd32_le(b);
    sz = nv_rs_mock_rd32_le(b + 4);
    imem = nv_rs_mock_rd32_le(b + 8);
    entry = nv_rs_mock_rd32_le(b + 12);
    if (sz == 0 || (sz & 3U) != 0 || NV_RS_MOCK_CTXSW_DESC_HDR_BYTES + start + sz > len ||
        entry < imem || entry >= imem + sz)
        return -EINVAL;
    if (out_imem) *out_imem = imem;
    if (out_entry) *out_entry = entry;
    return 0;
}
static int nv_rs_gv11b_validate_pmu_desc(const u8 *b, size_t len, size_t img_len, u32 *out_img_sz)
{
    u32 d_sz, img_sz;
    if (!b || len < NV_RS_MOCK_PMU_UCODE_DESC_BYTES)
        return -EINVAL;
    d_sz = nv_rs_mock_rd32_le(b);
    img_sz = nv_rs_mock_rd32_le(b + 4);
    if (d_sz != NV_RS_MOCK_PMU_UCODE_DESC_BYTES || img_sz == 0 || img_len < img_sz || (img_len & 3U) != 0)
        return -EINVAL;
    if (out_img_sz) *out_img_sz = img_sz;
    return 0;
}
static int nv_rs_gv11b_validate_netlist(const u8 *b, size_t len, u32 *out_regions)
{
    u32 regions;
    if (!b || len < NV_RS_MOCK_NETLIST_HDR_BYTES || len > NV_RS_MOCK_NETLIST_MAX_BYTES)
        return -EINVAL;
    regions = nv_rs_mock_rd32_le(b + 4);
    if (regions == 0 || regions > NV_RS_MOCK_NETLIST_MAX_REGIONS)
        return -EINVAL;
    if (out_regions) *out_regions = regions;
    return 0;
}
static int nv_rs_gv11b_encode_bar2_bind(u64 dma_addr, u32 *out_reg)
{
    if (!out_reg || dma_addr == 0 || (dma_addr & NV_RS_MOCK_BAR2_INST_ALIGN_MASK) != 0 ||
        (dma_addr >> NV_RS_MOCK_BAR2_DMA_BITS) != 0)
        return -EINVAL;
    *out_reg = NV_RS_MOCK_BAR2_BIND_VIRTUAL | NV_RS_MOCK_BAR2_TARGET_SYS_COH |
               (u32)(dma_addr >> NV_RS_MOCK_BAR2_PTR_SHIFT);
    return 0;
}
static int nv_rs_mock_rmapi_registered;
static int nv_rs_mock_hwmon_registered;
/*
 * Recording stand-ins for the Rust bring-up entry points. Register sequences are
 * covered by the Rust tests in gv11b_platform.rs; these check the C side: the
 * arguments it passes, that the regio callbacks reach BAR0, and rollback.
 */
#define NV_RS_MOCK_PROBE_REG 0x1000U
struct nv_rs_mock_bringup {
    int fb_calls, compose_calls, acr_calls, gr_calls;
    int fb_rc, compose_rc, acr_rc, gr_rc;
    bool fb_publish, acr_publish;
    bool fb_regio_ok, acr_regio_ok, gr_regio_ok;
    bool fb_saw_rmapi_unregistered, acr_saw_rmapi_unregistered, gr_saw_rmapi_unregistered;
    struct nv_rs_gv11b_fb_cfg fb_cfg;
    struct nv_rs_gv11b_sec_state sec;
    struct nv_rs_gv11b_ls_fw ls;
    u64 wpr_start, wpr_end;
    size_t blob_cap;
    u32 blob_size;
    u64 acr_inst_dma, acr_blob_dma;
    u32 acr_blob_size;
    u8 acr_coherent;
    bool acr_copy_ok;
    struct nv_rs_gv11b_acr_status acr_status;
    struct nv_rs_gv11b_gr_state gr_state;
};
static struct nv_rs_mock_bringup nv_rs_mock_bringup;
static bool nv_rs_mock_regio_roundtrip(const struct nv_rs_gv11b_regio *io, u32 pattern)
{
    u32 v = 0;

    if (!io || !io->read32 || !io->write32 || !io->delay_us)
        return false;
    io->delay_us(20U);
    return io->write32(io->ctx, NV_RS_MOCK_PROBE_REG, pattern) == 0 &&
           io->read32(io->ctx, NV_RS_MOCK_PROBE_REG, &v) == 0 && v == pattern;
}
static int nv_rs_gv11b_fb_bringup(const struct nv_rs_gv11b_regio *io,
                                  const struct nv_rs_gv11b_fb_cfg *cfg,
                                  struct nv_rs_gv11b_sec_state *out,
                                  u8 *out_published)
{
    nv_rs_mock_bringup.fb_calls++;
    if (!out_published)
        return -EINVAL;
    *out_published = 0U;
    if (!cfg || !out)
        return -EINVAL;
    nv_rs_mock_bringup.fb_saw_rmapi_unregistered =
        (nv_rs_mock_rmapi_registered == 0 && nv_rs_mock_hwmon_registered == 0);
    nv_rs_mock_bringup.fb_regio_ok = nv_rs_mock_regio_roundtrip(io, 0x5a5a0001U);
    nv_rs_mock_bringup.fb_cfg = *cfg;
    if (nv_rs_mock_bringup.fb_publish)
        *out_published = 1U;
    if (nv_rs_mock_bringup.fb_rc < 0)
        return nv_rs_mock_bringup.fb_rc;
    *out = nv_rs_mock_bringup.sec;
    return 0;
}
static int nv_rs_gv11b_compose_ls_blob(const struct nv_rs_gv11b_ls_fw *fw,
                                       u64 wpr_start, u64 wpr_end,
                                       u8 *out_blob, size_t out_cap, u32 *out_size)
{
    nv_rs_mock_bringup.compose_calls++;
    if (!fw || !out_blob || !out_size)
        return -EINVAL;
    nv_rs_mock_bringup.ls = *fw;
    nv_rs_mock_bringup.wpr_start = wpr_start;
    nv_rs_mock_bringup.wpr_end = wpr_end;
    nv_rs_mock_bringup.blob_cap = out_cap;
    if (nv_rs_mock_bringup.compose_rc < 0)
        return nv_rs_mock_bringup.compose_rc;
    *out_size = nv_rs_mock_bringup.blob_size;
    return 0;
}
static int nv_rs_gv11b_acr_run_pmu(const struct nv_rs_gv11b_regio *io, u8 *acr, size_t acr_len,
                                   u64 inst_dma, u64 blob_dma, u32 blob_size, u8 coherent,
                                   struct nv_rs_gv11b_acr_status *out, u8 *out_published)
{
    const struct firmware *fw = nv_rs_mock_fw_table[NV_RS_GV11B_FW_ACR];

    nv_rs_mock_bringup.acr_calls++;
    if (!out_published)
        return -EINVAL;
    *out_published = 0U;
    if (!out || !acr)
        return -EINVAL;
    nv_rs_mock_bringup.acr_saw_rmapi_unregistered =
        (nv_rs_mock_rmapi_registered == 0 && nv_rs_mock_hwmon_registered == 0);
    nv_rs_mock_bringup.acr_regio_ok = nv_rs_mock_regio_roundtrip(io, 0x5a5a0002U);
    nv_rs_mock_bringup.acr_copy_ok = fw && acr != fw->data && acr_len == fw->size &&
                                   memcmp(acr, fw->data, acr_len) == 0;
    nv_rs_mock_bringup.acr_inst_dma = inst_dma;
    nv_rs_mock_bringup.acr_blob_dma = blob_dma;
    nv_rs_mock_bringup.acr_blob_size = blob_size;
    nv_rs_mock_bringup.acr_coherent = coherent;
    if (nv_rs_mock_bringup.acr_publish)
        *out_published = 1U;
    if (nv_rs_mock_bringup.acr_rc == 0 || nv_rs_mock_bringup.acr_rc == -EIO)
        *out = nv_rs_mock_bringup.acr_status;
    return nv_rs_mock_bringup.acr_rc;
}
static int nv_rs_gv11b_gr_bringup(const struct nv_rs_gv11b_regio *io, struct nv_rs_gv11b_gr_state *out)
{
    nv_rs_mock_bringup.gr_calls++;
    if (!out)
        return -EINVAL;
    nv_rs_mock_bringup.gr_saw_rmapi_unregistered =
        (nv_rs_mock_rmapi_registered == 0 && nv_rs_mock_hwmon_registered == 0);
    nv_rs_mock_bringup.gr_regio_ok = nv_rs_mock_regio_roundtrip(io, 0x5a5a0003U);
    if (nv_rs_mock_bringup.gr_rc == 0 || nv_rs_mock_bringup.gr_rc == -EOPNOTSUPP)
        *out = nv_rs_mock_bringup.gr_state;
    return nv_rs_mock_bringup.gr_rc;
}
struct clk { int enabled; unsigned long rate_hz; };
struct reset_control { int deasserted; int assert_rc; };
struct platform_device {
    const char *name;
    struct device dev;
    struct resource res[2];
    int num_resources;
    int irqs[2];
    int num_irqs;
    void *drvdata;
    struct clk *clk_gpu;
    struct clk *clk_pwr;
    struct clk *clk_fuse;
    struct reset_control *rst_gpu;
    void *mmio_bar0;
    void *mmio_bar1;
    int fail_dma_bits_gt;
};
struct device_driver {
    const char *name;
    const struct of_device_id *of_match_table;
};
struct platform_driver {
    int (*probe)(struct platform_device *);
    void (*remove)(struct platform_device *);
    struct device_driver driver;
};

static void *nv_rs_mock_alloc(size_t sz);
static void nv_rs_mock_free(void *p);
#define kzalloc(sz, flags) ((void)(flags), nv_rs_mock_alloc(sz))
#define kfree(p) nv_rs_mock_free(p)
static inline void *platform_get_drvdata(const struct platform_device *pdev) { return pdev->drvdata; }
static inline void platform_set_drvdata(struct platform_device *pdev, void *d) { pdev->drvdata = d; }
static inline struct resource *platform_get_resource(struct platform_device *pdev,
                                                     unsigned int type, unsigned int num)
{
    if ((int)num >= pdev->num_resources)
        return NULL;
    if ((pdev->res[num].flags & type) != type)
        return NULL;
    return &pdev->res[num];
}
static inline void __iomem *devm_ioremap_resource(struct device *dev, const struct resource *r)
{
    struct platform_device *pdev = (struct platform_device *)((char *)dev - offsetof(struct platform_device, dev));
    if (!r)
        return ERR_PTR(-EINVAL);
    if (r == &pdev->res[0])
        return pdev->mmio_bar0 ? pdev->mmio_bar0 : ERR_PTR(-ENOMEM);
    if (r == &pdev->res[1])
        return pdev->mmio_bar1 ? pdev->mmio_bar1 : ERR_PTR(-ENOMEM);
    return ERR_PTR(-EINVAL);
}
static inline int dma_set_mask_and_coherent(struct device *dev, u64 mask)
{
    struct platform_device *pdev = (struct platform_device *)((char *)dev - offsetof(struct platform_device, dev));
    if (pdev->fail_dma_bits_gt > 0 && mask > DMA_BIT_MASK(pdev->fail_dma_bits_gt))
        return -EIO;
    dev->dma_mask = mask;
    return 0;
}
static inline struct clk *devm_clk_get_optional(struct device *dev, const char *id)
{
    struct platform_device *pdev = (struct platform_device *)((char *)dev - offsetof(struct platform_device, dev));
    if (!id)
        return NULL;
    if (id[0] == 'g') return pdev->clk_gpu;
    if (id[0] == 'p') return pdev->clk_pwr;
    if (id[0] == 'f') return pdev->clk_fuse;
    return NULL;
}
static inline int clk_prepare_enable(struct clk *c) { if (c) c->enabled++; return 0; }
static inline void clk_disable_unprepare(struct clk *c) { if (c && c->enabled > 0) c->enabled--; }
static inline unsigned long clk_get_rate(struct clk *c) { return c ? c->rate_hz : 0UL; }
static inline struct reset_control *devm_reset_control_get_optional(struct device *dev, const char *id)
{
    struct platform_device *pdev = (struct platform_device *)((char *)dev - offsetof(struct platform_device, dev));
    (void)id;
    return pdev->rst_gpu;
}
static inline int reset_control_deassert(struct reset_control *r) { if (r) r->deasserted = 1; return 0; }
static inline int reset_control_assert(struct reset_control *r)
{
    if (r && r->assert_rc < 0)
        return r->assert_rc;
    if (r)
        r->deasserted = 0;
    return 0;
}
static inline void pm_runtime_set_suspended(struct device *dev)
{
    if (dev) {
        dev->mock_pm_suspended = true;
        dev->pm_usage = 0;
    }
}
static inline void pm_runtime_enable(struct device *dev) { dev->pm_enabled = true; }
static inline void pm_runtime_disable(struct device *dev) { dev->pm_enabled = false; }
static inline void nv_rs_mock_genpd_notify_all(struct generic_pm_domain *genpd, unsigned long action)
{
    struct notifier_block *nb;

    if (!genpd)
        return;
    for (nb = genpd->power_notifiers; nb != NULL; nb = nb->next) {
        if (nb->notifier_call)
            nb->notifier_call(nb, action, NULL);
    }
}
static void (*nv_rs_mock_before_resume_hook)(struct device *dev);
static inline int pm_runtime_resume_and_get(struct device *dev)
{
    if (nv_rs_mock_before_resume_hook)
        nv_rs_mock_before_resume_hook(dev);
    if (dev->mock_resume_fail < 0)
        return dev->mock_resume_fail;
    if (dev->pm_usage == 0 && dev->pm_domain) {
        struct generic_pm_domain *genpd = pd_to_genpd(dev->pm_domain);

        nv_rs_mock_genpd_notify_all(genpd, GENPD_NOTIFY_PRE_ON);
        nv_rs_mock_genpd_notify_all(genpd, GENPD_NOTIFY_ON);
    }
    dev->pm_usage++;
    return 0;
}
static inline void pm_runtime_put_sync(struct device *dev)
{
    if (dev->pm_usage > 0) {
        dev->pm_usage--;
        if (dev->pm_usage == 0 && !dev->mock_pm_stay_active && dev->pm_domain) {
            struct generic_pm_domain *genpd = pd_to_genpd(dev->pm_domain);

            if (!dev->mock_genpd_poweroff_fail && !genpd->mock_poweroff_fail)
                nv_rs_mock_genpd_notify_all(genpd, GENPD_NOTIFY_OFF);
        }
    }
}
static inline bool pm_runtime_status_suspended(struct device *dev)
{
    return dev && dev->pm_usage == 0 && !dev->mock_pm_stay_active;
}
static inline int pm_genpd_add_device(struct generic_pm_domain *genpd, struct device *dev)
{
    if (!genpd || !dev || dev->pm_domain)
        return -EINVAL;
    if (genpd->mock_add_device_fail < 0)
        return genpd->mock_add_device_fail;
    dev->pm_domain = genpd;
    genpd->attached_devs++;
    return 0;
}
static inline int pm_genpd_remove_device(struct device *dev)
{
    struct generic_pm_domain *genpd;

    if (!dev || !dev->pm_domain)
        return -EINVAL;
    genpd = pd_to_genpd(dev->pm_domain);
    if (genpd->mock_dev_remove_fail < 0)
        return genpd->mock_dev_remove_fail;
    if (genpd->attached_devs > 0)
        genpd->attached_devs--;
    dev->pm_domain = NULL;
    return 0;
}
static inline int dev_pm_genpd_add_notifier(struct device *dev, struct notifier_block *nb)
{
    struct generic_pm_domain *genpd;

    if (!dev || !dev->pm_domain || !nb)
        return -EINVAL;
    if (dev->mock_genpd_add_fail < 0)
        return dev->mock_genpd_add_fail;
    genpd = pd_to_genpd(dev->pm_domain);
    if (genpd->mock_add_fail < 0)
        return genpd->mock_add_fail;
    if (dev->mock_genpd_nb)
        return -EBUSY;
    nb->next = genpd->power_notifiers;
    genpd->power_notifiers = nb;
    dev->mock_genpd_nb = nb;
    return 0;
}
static inline int dev_pm_genpd_remove_notifier(struct device *dev)
{
    struct generic_pm_domain *genpd;
    struct notifier_block **link;

    if (!dev || !dev->pm_domain || !dev->mock_genpd_nb)
        return -EINVAL;
    genpd = pd_to_genpd(dev->pm_domain);
    if (genpd->mock_remove_fail < 0)
        return genpd->mock_remove_fail;
    link = &genpd->power_notifiers;
    while (*link) {
        if (*link == dev->mock_genpd_nb) {
            *link = (*link)->next;
            dev->mock_genpd_nb->next = NULL;
            dev->mock_genpd_nb = NULL;
            return 0;
        }
        link = &(*link)->next;
    }
    return -ENOENT;
}
static inline int platform_get_irq(struct platform_device *pdev, unsigned int num)
{
    if ((int)num >= pdev->num_irqs) return -ENXIO;
    return pdev->irqs[num];
}
static inline int platform_get_irq_optional(struct platform_device *pdev, unsigned int num)
{
    if ((int)num >= pdev->num_irqs) return -ENXIO;
    return pdev->irqs[num];
}
static u32 (*nv_rs_mock_readl_hook)(const volatile void *addr, u32 raw);
static inline u32 readl(const volatile void __iomem *addr)
{
    u32 raw = *(const volatile u32 *)addr;
    return nv_rs_mock_readl_hook ? nv_rs_mock_readl_hook(addr, raw) : raw;
}
static inline void writel(u32 val, volatile void __iomem *addr)
{
    *(volatile u32 *)addr = val;
}
static void nv_rs_mock_record_dma_free(struct device *dev)
{
    struct platform_device *pdev = (struct platform_device *)((char *)dev - offsetof(struct platform_device, dev));
    const u32 *bar0 = (const u32 *)pdev->mmio_bar0;
    bool unbound = true;

    if (bar0 && pdev->num_resources > 0 &&
        resource_size(&pdev->res[0]) >= NV_RS_PBUS_BAR2_BLOCK_OFF + 4U)
        unbound = (bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4U] & NV_RS_PBUS_BAR2_BLOCK_MODE_BIT) == 0U;
    dev->mock_free_saw_bar2_unbound = unbound;
    dev->mock_free_saw_pm_off = (dev->pm_usage == 0);
}
static int nv_rs_mock_plat_registered;
static inline int platform_driver_register(struct platform_driver *drv)
{
    (void)drv;
    nv_rs_mock_plat_registered++;
    return 0;
}
static inline void platform_driver_unregister(struct platform_driver *drv)
{
    (void)drv;
    if (nv_rs_mock_plat_registered > 0)
        nv_rs_mock_plat_registered--;
}
static int nv_rs_mock_rmapi_add_fail;
static int nv_rs_mock_rmapi_early_read_rc;
static u32 nv_rs_mock_rmapi_early_boot42;
static struct nv_rs_rmapi_gpu_desc nv_rs_mock_rmapi_desc;
static int (*nv_rs_mock_rmapi_read32)(void *cookie, u64 offset, u32 *value);
static void (*nv_rs_mock_rmapi_release)(void *cookie);
static void *nv_rs_mock_rmapi_cookie;
int nv_rs_rmapi_node_gpu_add_desc(const struct nv_rs_rmapi_gpu_desc *desc)
{
    if (!desc)
        return -EINVAL;
    if (nv_rs_mock_rmapi_add_fail < 0)
        return nv_rs_mock_rmapi_add_fail;
    nv_rs_mock_rmapi_desc = *desc;
    nv_rs_mock_rmapi_read32 = desc->read32;
    nv_rs_mock_rmapi_release = desc->release;
    nv_rs_mock_rmapi_cookie = desc->cookie;
    nv_rs_mock_rmapi_early_read_rc = -ENOENT;
    nv_rs_mock_rmapi_early_boot42 = 0U;
    if (desc->read32)
        nv_rs_mock_rmapi_early_read_rc =
            desc->read32(desc->cookie, 0xa00U, &nv_rs_mock_rmapi_early_boot42);
    nv_rs_mock_rmapi_registered++;
    return 0;
}
int nv_rs_rmapi_node_gpu_reader_by_bdf(u32 domain, u8 bus, u8 slot,
                                       int (*read32)(void *cookie, u64 offset, u32 *value),
                                       void (*release)(void *cookie), void *cookie)
{
    if (!nv_rs_mock_rmapi_registered || domain != NV_RS_PLAT_DOMAIN ||
        bus != NV_RS_PLAT_BUS || slot != NV_RS_PLAT_SLOT)
        return -ENOENT;
    nv_rs_mock_rmapi_read32 = read32;
    nv_rs_mock_rmapi_release = release;
    nv_rs_mock_rmapi_cookie = cookie;
    return 0;
}
void nv_rs_rmapi_node_gpu_remove_by_bdf(u32 domain, u8 bus, u8 slot)
{
    void (*rel)(void *) = nv_rs_mock_rmapi_release;
    void *cookie = nv_rs_mock_rmapi_cookie;
    if (domain != NV_RS_PLAT_DOMAIN || bus != NV_RS_PLAT_BUS || slot != NV_RS_PLAT_SLOT)
        return;
    nv_rs_mock_rmapi_read32 = NULL;
    nv_rs_mock_rmapi_release = NULL;
    nv_rs_mock_rmapi_cookie = NULL;
    if (nv_rs_mock_rmapi_registered > 0)
        nv_rs_mock_rmapi_registered--;
    if (rel)
        rel(cookie);
}
#define NV_RS_HWMON_VALID_TEMP_MAX  (1u << 1)
#define NV_RS_HWMON_VALID_TEMP_CRIT (1u << 2)
#define NV_RS_HWMON_VALID_POWER_CAP (1u << 4)
#define NV_RS_HWMON_VALID_GPC_CLK   (1u << 6)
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
_Static_assert(sizeof(struct nv_rs_hwmon_sample) == 56,
               "nv_rs_hwmon_sample ABI mismatch");
typedef int (*nv_rs_hwmon_poll_fn)(void *cookie, struct nv_rs_hwmon_sample *out);
static int nv_rs_mock_hwmon_registered;
static int nv_rs_mock_hwmon_fail;
static u32 nv_rs_mock_hwmon_gpu_id;
static u32 nv_rs_mock_hwmon_cap_mw, nv_rs_mock_hwmon_tmax, nv_rs_mock_hwmon_tcrit;
static nv_rs_hwmon_poll_fn nv_rs_mock_hwmon_poll_fn;
static void *nv_rs_mock_hwmon_poll_cookie;
static void (*nv_rs_mock_hwmon_on_unregister)(void);
static int nv_rs_hwmon_register_dev_poll(struct device *dev, u32 gpu_id,
                                         nv_rs_hwmon_poll_fn poll_fn, void *cookie)
{
    (void)dev;
    if (nv_rs_mock_hwmon_fail < 0)
        return nv_rs_mock_hwmon_fail;
    nv_rs_mock_hwmon_registered++;
    nv_rs_mock_hwmon_gpu_id = gpu_id;
    nv_rs_mock_hwmon_poll_fn = poll_fn;
    nv_rs_mock_hwmon_poll_cookie = cookie;
    return 0;
}
static void nv_rs_hwmon_unregister_dev(struct device *dev)
{
    (void)dev;
    if (nv_rs_mock_hwmon_on_unregister)
        nv_rs_mock_hwmon_on_unregister();
    if (nv_rs_mock_hwmon_registered > 0)
        nv_rs_mock_hwmon_registered--;
    nv_rs_mock_hwmon_poll_fn = NULL;
    nv_rs_mock_hwmon_poll_cookie = NULL;
}
static void nv_rs_hwmon_set_limits(u32 gpu_id, u32 cap_mw, u32 tmax, u32 tcrit)
{
    if (gpu_id == nv_rs_mock_hwmon_gpu_id) {
        nv_rs_mock_hwmon_cap_mw = cap_mw;
        nv_rs_mock_hwmon_tmax = tmax;
        nv_rs_mock_hwmon_tcrit = tcrit;
    }
}
static int nv_rs_gv11b_dvfs_hwmon_sample(u32 gpc_khz, u32 power_cap_mw,
                                         u32 *out_gpc_mhz, u64 *out_cap_uw,
                                         s32 *out_tmax_mc, s32 *out_tcrit_mc,
                                         u32 *out_valid_mask)
{
    u32 mask = NV_RS_HWMON_VALID_TEMP_MAX | NV_RS_HWMON_VALID_TEMP_CRIT |
               NV_RS_HWMON_VALID_POWER_CAP;
    u32 cap_mw = power_cap_mw;
    u32 mhz = (gpc_khz > 0U) ? (gpc_khz / 1000U) : 0U;

    if (cap_mw < 10000U)
        cap_mw = 10000U;
    if (cap_mw > 30000U)
        cap_mw = 30000U;
    if (mhz > 0U)
        mask |= NV_RS_HWMON_VALID_GPC_CLK;
    if (out_gpc_mhz)
        *out_gpc_mhz = mhz;
    if (out_cap_uw)
        *out_cap_uw = (u64)cap_mw * 1000ULL;
    if (out_tmax_mc)
        *out_tmax_mc = 95000;
    if (out_tcrit_mc)
        *out_tcrit_mc = 105000;
    if (out_valid_mask)
        *out_valid_mask = mask;
    return 0;
}
#else
#include <linux/atomic.h>
#include <linux/clk.h>
#include <linux/completion.h>
#include <linux/delay.h>
#include <linux/device.h>
#include <linux/dma-mapping.h>
#include <linux/firmware.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/ioport.h>
#include <linux/jiffies.h>
#include <linux/kernel.h>
#include <linux/kref.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/mutex.h>
#include <linux/notifier.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/pm_domain.h>
#include <linux/pm_runtime.h>
#include <linux/property.h>
#include <linux/reset.h>
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/version.h>
#include <linux/workqueue.h>
#include "hwmon_adapter.h"
#include "platform_driver.h"
#include "rmapi_node.h"

extern int nv_rs_gv11b_validate_acr(const u8 *bytes, size_t len, u32 *out_data_offset, u32 *out_data_size);
extern int nv_rs_gv11b_validate_falcon_desc(const u8 *bytes, size_t len, u32 *out_imem_offset, u32 *out_entry);
extern int nv_rs_gv11b_validate_pmu_desc(const u8 *bytes, size_t len, size_t image_len, u32 *out_image_size);
extern int nv_rs_gv11b_validate_netlist(const u8 *bytes, size_t len, u32 *out_regions);
extern int nv_rs_gv11b_encode_bar2_bind(u64 inst_dma, u32 *out_reg);
extern int nv_rs_gv11b_fb_bringup(const struct nv_rs_gv11b_regio *io,
                                  const struct nv_rs_gv11b_fb_cfg *cfg,
                                  struct nv_rs_gv11b_sec_state *out,
                                  u8 *out_published);
extern int nv_rs_gv11b_compose_ls_blob(const struct nv_rs_gv11b_ls_fw *fw,
                                       u64 wpr_start, u64 wpr_end,
                                       u8 *out_blob, size_t out_cap, u32 *out_size);
extern int nv_rs_gv11b_acr_run_pmu(const struct nv_rs_gv11b_regio *io, u8 *acr, size_t acr_len,
                                   u64 inst_dma, u64 blob_dma, u32 blob_size, u8 coherent,
                                   struct nv_rs_gv11b_acr_status *out, u8 *out_published);
extern int nv_rs_gv11b_gr_bringup(const struct nv_rs_gv11b_regio *io,
                                  struct nv_rs_gv11b_gr_state *out);
extern int nv_rs_gv11b_dvfs_hwmon_sample(u32 gpc_khz, u32 power_cap_mw,
                                         u32 *out_gpc_mhz, u64 *out_cap_uw,
                                         s32 *out_tmax_mc, s32 *out_tcrit_mc,
                                         u32 *out_valid_mask);

#define NV_RS_GV11B_FW_MODULE_FIRMWARE(path) MODULE_FIRMWARE(path);
NV_RS_GV11B_FW_FILES(NV_RS_GV11B_FW_MODULE_FIRMWARE)
#undef NV_RS_GV11B_FW_MODULE_FIRMWARE
#endif

static const char *nv_rs_gv11b_fw_path(unsigned int idx)
{
#define NV_RS_GV11B_FW_PATH_ENTRY(path) path,
    static const char *const paths[] = { NV_RS_GV11B_FW_FILES(NV_RS_GV11B_FW_PATH_ENTRY) };
#undef NV_RS_GV11B_FW_PATH_ENTRY
    _Static_assert(sizeof(paths) / sizeof(paths[0]) == NV_RS_GV11B_FW_COUNT,
                   "NV_RS_GV11B_FW_FILES must list NV_RS_GV11B_FW_COUNT entries");
    _Static_assert(NV_RS_GV11B_FW_NETLIST + 1 == NV_RS_GV11B_FW_COUNT,
                   "enum nv_rs_gv11b_fw_idx must cover NV_RS_GV11B_FW_FILES");

    return (idx < NV_RS_GV11B_FW_COUNT) ? paths[idx] : NULL;
}

#define NV_RS_PMC_BOOT_0_OFF   0x0U
#define NV_RS_PMC_BOOT_42_OFF  0xa00U
#define NV_RS_PLAT_MIN_BAR0    0xa04U
#define NV_RS_GV11B_SIG_BYTES  108U
#define NV_RS_GV11B_PMU_BL_MAX (64U * 1024U)
#define NV_RS_PBUS_BIND_POLL_LIMIT 1000U
#define NV_RS_GV11B_BRINGUP_MAX    5U
#define NV_RS_GV11B_HWMON_POWER_CAP_MW 15000U
#define NV_RS_GV11B_HWMON_TEMP_MAX_C   95U
#define NV_RS_GV11B_HWMON_TEMP_CRIT_C  105U
/* Documentation/timers/timers-howto: busy-wait below 10 us, sleep above. */
#define NV_RS_PLAT_SLEEP_MIN_US 10U

static bool tegra_gv11b = false;
module_param(tegra_gv11b, bool, 0400);
MODULE_PARM_DESC(tegra_gv11b,
                 "Opt-in Tegra194 internal GV11B (nvidia,gv11b) platform device binding (default: 0)");

static unsigned int tegra_gv11b_bringup = 0;
module_param(tegra_gv11b_bringup, uint, 0400);
MODULE_PARM_DESC(tegra_gv11b_bringup,
                 "Tegra194 GV11B bring-up level (0=probe+rmapi+hwmon, 1=+fw+bar2_inst+irq, 2=+bar2_bind, "
                 "3=+privring/fb/mmu/wpr1_probe, 4=+pmu_hs_acr(fecs/gpccs), 5=+gr_deltas/ctxsw/ecc; default: 0)");

/* Bookkeeping for DMA buffers kept pinned until a GPU stop/reset is confirmed. */
struct nv_rs_retained_inst {
    struct nv_rs_retained_inst *next;
    struct device *dev;
    void *cpu;
    dma_addr_t dma;
    size_t size;
    bool require_reset;
    bool module_ref;
};

/* Per-device genpd OFF watch; owns a virtual pd_dev so detach of pdev->dev cannot drop it. */
struct nv_rs_genpd_watch {
    struct nv_rs_genpd_watch *next;
    struct device *dev_key;       /* lookup key (non-owning when !active) */
    struct device *dev;           /* get_device() ref held ONLY while active */
    struct device *pd_dev;        /* virtual device attached to genpd while active */
    struct notifier_block nb;
    struct delayed_work reclaim_work;
    atomic_t bound;               /* 1 while owned by a probed nv_rs_platform_gpu */
    atomic_t domain_off;          /* 1 while latest genpd notice is OFF; cleared on PRE_ON/ON */
    atomic64_t off_seq;           /* monotonic count of GENPD_NOTIFY_OFF deliveries */
    s64 retained_off_seq;         /* off_seq when retained DMA was kept or last reclaimed */
    bool nb_registered;           /* true while nb is linked on genpd power_notifiers */
    bool pd_attached;             /* true while pd_dev is attached to genpd & registered */
    bool module_ref;              /* true while holding THIS_MODULE ref for nb or pd_dev */
    bool exiting;                 /* true while module exit is draining watches */
};

struct nv_rs_platform_gpu {
    struct kref refcount;
    struct platform_device *pdev;
    void __iomem *bar0;
    resource_size_t bar0_phys;
    resource_size_t bar0_len;
    void __iomem *bar1;
    resource_size_t bar1_phys;
    resource_size_t bar1_len;
    struct clk *clk_gpu;
    struct clk *clk_pwr;
    struct clk *clk_fuse;
    struct reset_control *rst_gpu;
    int irq_stall;
    int irq_nonstall;
    unsigned int dma_bits;
    u32 boot0;
    u32 boot42;
    struct mutex access;
    const struct firmware *fw_blobs[NV_RS_GV11B_FW_COUNT];
    bool fw_loaded;
    void *inst_cpu;
    dma_addr_t inst_dma;
    /* Allocated with the instance block so retaining it after a failed unbind cannot fail. */
    struct nv_rs_retained_inst *inst_rec;
    u32 bar2_block_reg;
    bool bar2_hw_written;
    bool bar2_bound;
    bool irq_hw_owned;
    bool irq_stopping;
    bool dma_coherent;
    bool bringup_strict_stop;
    bool retained_reset_in_quiesce;
    /* Sysmem pages referenced by FB/MMU registers once programmed. */
    void *fb_flush_cpu;
    dma_addr_t fb_flush_dma;
    struct nv_rs_retained_inst *fb_flush_rec;
    void *fb_dbg_wr_cpu;
    dma_addr_t fb_dbg_wr_dma;
    struct nv_rs_retained_inst *fb_dbg_wr_rec;
    void *fb_dbg_rd_cpu;
    dma_addr_t fb_dbg_rd_dma;
    struct nv_rs_retained_inst *fb_dbg_rd_rec;
    struct nv_rs_gv11b_sec_state sec;
    bool fb_dma_published;
    bool fb_ready;
    /* PMU instance block and non-WPR LS blob DMA'd by the HS ACR. */
    void *pmu_inst_cpu;
    dma_addr_t pmu_inst_dma;
    struct nv_rs_retained_inst *pmu_inst_rec;
    void *acr_blob_cpu;
    dma_addr_t acr_blob_dma;
    struct nv_rs_retained_inst *acr_blob_rec;
    size_t acr_blob_cap;
    u32 acr_blob_size;
    struct nv_rs_gv11b_acr_status acr_status;
    bool acr_dma_published;
    bool acr_done;
    /* PMU reset never confirmed: PMU DMA buffers must outlive this device. */
    bool acr_dma_pinned;
    /* GR bring-up state. */
    struct nv_rs_gv11b_gr_state gr;
    bool gr_ready;
    bool irq_stall_registered;
    bool irq_nonstall_registered;
    spinlock_t irq_lock;
    u32 irq_masked_stall;
    u32 irq_masked_nonstall;
    u32 irq_stuck_stall;
    u32 irq_stuck_nonstall;
    atomic_t irq_events;
    bool pm_active;
    struct nv_rs_genpd_watch *genpd_watch;
    bool genpd_nb_registered;
    bool clk_gpu_on;
    bool clk_pwr_on;
    bool clk_fuse_on;
    bool reset_deasserted;
    bool rmapi_registered;
    bool hwmon_registered;
    bool removed;
};

#if defined(CONFIG_PM_GENERIC_DOMAINS) || defined(NV_RS_PLATFORM_HOST_FIXTURE)
struct nv_rs_genpd_pd_dev {
    struct device dev;
    struct completion *released;
};
#endif

#ifdef NV_RS_PLATFORM_HOST_FIXTURE
static struct nv_rs_platform_gpu nv_rs_mock_gpu_slot;
static bool nv_rs_mock_gpu_in_use;
#define NV_RS_MOCK_REC_POOL 32U
static struct nv_rs_retained_inst nv_rs_mock_rec_pool[NV_RS_MOCK_REC_POOL];
static bool nv_rs_mock_rec_used[NV_RS_MOCK_REC_POOL];
static int nv_rs_mock_recs_live;
#define NV_RS_MOCK_WATCH_POOL 8U
static struct nv_rs_genpd_watch nv_rs_mock_watch_pool[NV_RS_MOCK_WATCH_POOL];
static bool nv_rs_mock_watch_used[NV_RS_MOCK_WATCH_POOL];
static int nv_rs_mock_watches_live;
#define NV_RS_MOCK_PD_DEV_POOL 8U
static struct nv_rs_genpd_pd_dev nv_rs_mock_pd_dev_pool[NV_RS_MOCK_PD_DEV_POOL];
static bool nv_rs_mock_pd_dev_used[NV_RS_MOCK_PD_DEV_POOL];
_Static_assert(sizeof(struct nv_rs_genpd_watch) != sizeof(struct nv_rs_retained_inst) &&
               sizeof(struct nv_rs_genpd_pd_dev) != sizeof(struct nv_rs_retained_inst) &&
               sizeof(struct nv_rs_genpd_pd_dev) != sizeof(struct nv_rs_genpd_watch) &&
               sizeof(struct nv_rs_platform_gpu) != sizeof(struct nv_rs_genpd_pd_dev) &&
               sizeof(struct nv_rs_platform_gpu) != sizeof(struct nv_rs_genpd_watch) &&
               sizeof(struct nv_rs_platform_gpu) != sizeof(struct nv_rs_retained_inst),
               "host fixture pool allocator distinguishes structs by size");
static void *nv_rs_mock_alloc(size_t sz)
{
    unsigned char *p = (unsigned char *)&nv_rs_mock_gpu_slot;
    size_t i;

    if (sz == sizeof(struct nv_rs_retained_inst)) {
        for (i = 0; i < NV_RS_MOCK_REC_POOL; i++) {
            if (!nv_rs_mock_rec_used[i]) {
                memset(&nv_rs_mock_rec_pool[i], 0, sizeof(nv_rs_mock_rec_pool[i]));
                nv_rs_mock_rec_used[i] = true;
                nv_rs_mock_recs_live++;
                return &nv_rs_mock_rec_pool[i];
            }
        }
        return NULL;
    }
    if (sz == sizeof(struct nv_rs_genpd_watch)) {
        for (i = 0; i < NV_RS_MOCK_WATCH_POOL; i++) {
            if (!nv_rs_mock_watch_used[i]) {
                memset(&nv_rs_mock_watch_pool[i], 0, sizeof(nv_rs_mock_watch_pool[i]));
                nv_rs_mock_watch_used[i] = true;
                nv_rs_mock_watches_live++;
                return &nv_rs_mock_watch_pool[i];
            }
        }
        return NULL;
    }
    if (sz == sizeof(struct nv_rs_genpd_pd_dev)) {
        for (i = 0; i < NV_RS_MOCK_PD_DEV_POOL; i++) {
            if (!nv_rs_mock_pd_dev_used[i]) {
                memset(&nv_rs_mock_pd_dev_pool[i], 0, sizeof(nv_rs_mock_pd_dev_pool[i]));
                nv_rs_mock_pd_dev_used[i] = true;
                return &nv_rs_mock_pd_dev_pool[i];
            }
        }
        return NULL;
    }
    if (nv_rs_mock_gpu_in_use || sz > sizeof(nv_rs_mock_gpu_slot))
        return NULL;
    for (i = 0; i < sizeof(nv_rs_mock_gpu_slot); i++)
        p[i] = 0;
    nv_rs_mock_gpu_in_use = true;
    return &nv_rs_mock_gpu_slot;
}
static void nv_rs_mock_free(void *p)
{
    size_t i;

    if (p == &nv_rs_mock_gpu_slot)
        nv_rs_mock_gpu_in_use = false;
    for (i = 0; i < NV_RS_MOCK_REC_POOL; i++) {
        if (p == &nv_rs_mock_rec_pool[i] && nv_rs_mock_rec_used[i]) {
            nv_rs_mock_rec_used[i] = false;
            nv_rs_mock_recs_live--;
        }
    }
    for (i = 0; i < NV_RS_MOCK_WATCH_POOL; i++) {
        if (p == &nv_rs_mock_watch_pool[i] && nv_rs_mock_watch_used[i]) {
            nv_rs_mock_watch_used[i] = false;
            nv_rs_mock_watches_live--;
        }
    }
    for (i = 0; i < NV_RS_MOCK_PD_DEV_POOL; i++) {
        if (p == &nv_rs_mock_pd_dev_pool[i] && nv_rs_mock_pd_dev_used[i])
            nv_rs_mock_pd_dev_used[i] = false;
    }
}
#endif

static bool platform_driver_registered;

static void nv_rs_platform_free(struct kref *ref)
{
    struct nv_rs_platform_gpu *g = container_of(ref, struct nv_rs_platform_gpu, refcount);
    kfree(g);
}

static int nv_rs_platform_rmapi_read32(void *cookie, u64 offset, u32 *value)
{
    return nv_rs_platform_read32((struct nv_rs_platform_gpu *)cookie, offset, value);
}

static void nv_rs_platform_rmapi_release(void *cookie)
{
    struct nv_rs_platform_gpu *g = (struct nv_rs_platform_gpu *)cookie;
    if (g)
        kref_put(&g->refcount, nv_rs_platform_free);
}

static int nv_rs_platform_wait_bar2_bind_raw(struct nv_rs_platform_gpu *g)
{
    unsigned int i;

    if (!g || !g->bar0 || g->bar0_len < NV_RS_PBUS_BAR2_BLOCK_OFF + 4U)
        return -ERANGE;
    for (i = 0; i < NV_RS_PBUS_BIND_POLL_LIMIT; i++) {
        u32 status = readl((const volatile char __iomem *)g->bar0 + NV_RS_PBUS_BIND_STATUS_OFF);
        if ((status & NV_RS_PBUS_BIND_STATUS_BAR2_MASK) == 0U)
            return 0;
        usleep_range(10U, 20U);
    }
    return -ETIMEDOUT;
}

static int nv_rs_platform_unbind_bar2(struct nv_rs_platform_gpu *g)
{
    u32 val;
    int err;

    if (!g || (!g->bar2_bound && !g->bar2_hw_written))
        return 0;
    if (!g->bar0 || g->bar0_len < NV_RS_PBUS_BAR2_BLOCK_OFF + 4U)
        return -ERANGE;

    val = readl((const volatile char __iomem *)g->bar0 + NV_RS_PBUS_BAR2_BLOCK_OFF);
    writel(val & ~NV_RS_PBUS_BAR2_BLOCK_MODE_BIT,
           (volatile char __iomem *)g->bar0 + NV_RS_PBUS_BAR2_BLOCK_OFF);
    err = nv_rs_platform_wait_bar2_bind_raw(g);
    /* BAR2_BLOCK_MODE is read/write: like the bind readback, require physical mode before releasing DMA. */
    if (err == 0 &&
        (readl((const volatile char __iomem *)g->bar0 + NV_RS_PBUS_BAR2_BLOCK_OFF) &
         NV_RS_PBUS_BAR2_BLOCK_MODE_BIT) != 0U)
        err = -EIO;
    g->bar2_bound = false;
    if (err == 0)
        g->bar2_hw_written = false;
    else if (g->pdev)
        dev_warn(&g->pdev->dev, "nvidia_rs: GV11B BAR2 unbind incomplete (%d)\n", err);
    return err;
}

static DEFINE_MUTEX(nv_rs_retained_lock);
static struct nv_rs_retained_inst *nv_rs_retained_head;
static DEFINE_MUTEX(nv_rs_genpd_watch_lock);
static struct nv_rs_genpd_watch *nv_rs_genpd_watches;

static bool nv_rs_platform_has_retained_reset_locked(const struct device *dev)
{
    const struct nv_rs_retained_inst *e;

    for (e = nv_rs_retained_head; e != NULL; e = e->next) {
        if ((!dev || e->dev == dev) && e->require_reset)
            return true;
    }
    return false;
}

static bool nv_rs_platform_has_retained_reset(const struct device *dev)
{
    bool found;

    mutex_lock(&nv_rs_retained_lock);
    found = nv_rs_platform_has_retained_reset_locked(dev);
    mutex_unlock(&nv_rs_retained_lock);
    return found;
}

static bool nv_rs_platform_has_stop_provider(const struct nv_rs_platform_gpu *g)
{
    return g && (g->rst_gpu != NULL || g->genpd_nb_registered);
}

/* Moves a DMA buffer into the retained list; *rec is always pre-allocated with the buffer. */
static void nv_rs_platform_retain_dma(struct nv_rs_platform_gpu *g,
                                      struct nv_rs_retained_inst **rec,
                                      void **cpu, dma_addr_t *dma,
                                      size_t size, bool require_reset)
{
    struct nv_rs_retained_inst *e = *rec;

    if (!*cpu) {
        kfree(e);
        *rec = NULL;
        *dma = 0;
        return;
    }
    e->dev = get_device(&g->pdev->dev);
    e->cpu = *cpu;
    e->dma = *dma;
    e->size = size;
    e->require_reset = require_reset;
    /*
     * Pin the module so unload cannot drop the record before a confirmed stop releases it. This only
     * fails once module exit has begun; nv_rs_platform_driver_unregister() then makes the final call.
     */
    e->module_ref = try_module_get(THIS_MODULE);
    if (require_reset)
        g->retained_reset_in_quiesce = true;
    mutex_lock(&nv_rs_retained_lock);
    e->next = nv_rs_retained_head;
    nv_rs_retained_head = e;
    mutex_unlock(&nv_rs_retained_lock);
    *rec = NULL;
    *cpu = NULL;
    *dma = 0;
}

/* Moves g's BAR2 instance block into the retained list; g->inst_rec is always allocated with it. */
static void nv_rs_platform_retain_inst(struct nv_rs_platform_gpu *g)
{
    bool require_reset = g->bringup_strict_stop || g->fb_dma_published || g->acr_dma_published;

    nv_rs_platform_retain_dma(g, &g->inst_rec, &g->inst_cpu, &g->inst_dma,
                              NV_RS_GV11B_INST_BLOCK_BYTES, require_reset);
    g->bar2_block_reg = 0;
    g->bar2_bound = false;
}

static void nv_rs_platform_reclaim_retained_for(struct device *dev, bool force_stopped)
{
    struct nv_rs_retained_inst **link;

    mutex_lock(&nv_rs_retained_lock);
    link = &nv_rs_retained_head;
    while (*link) {
        struct nv_rs_retained_inst *e = *link;
        bool skip = e->require_reset ? !force_stopped :
                    (!force_stopped && !pm_runtime_status_suspended(e->dev));

        if ((dev && e->dev != dev) || skip) {
            link = &e->next;
            continue;
        }
        *link = e->next;
        dma_free_coherent(e->dev, e->size, e->cpu, e->dma);
        put_device(e->dev);
        if (e->module_ref)
            module_put(THIS_MODULE);
        kfree(e);
    }
    mutex_unlock(&nv_rs_retained_lock);
}

static void nv_rs_platform_free_bringup_dma(struct nv_rs_platform_gpu *g, bool stop_confirmed);
#if defined(CONFIG_PM_GENERIC_DOMAINS) || defined(NV_RS_PLATFORM_HOST_FIXTURE)
static void nv_rs_genpd_pd_dev_destroy(struct device *pd_dev, bool added);
#endif

static bool nv_rs_platform_genpd_watch_teardown_locked(struct nv_rs_genpd_watch *w)
{
    if (!w || (!w->nb_registered && !w->pd_attached))
        return true;
#if defined(CONFIG_PM_GENERIC_DOMAINS) || defined(NV_RS_PLATFORM_HOST_FIXTURE)
    {
        int ret;

        if (w->nb_registered) {
            ret = dev_pm_genpd_remove_notifier(w->pd_dev);
            if (ret != 0) {
                dev_warn(w->dev ? w->dev : w->pd_dev,
                         "nvidia_rs: GV11B dev_pm_genpd_remove_notifier failed (%d); keeping genpd watch pinned\n",
                         ret);
                return false;
            }
            w->nb_registered = false;
        }
        if (w->pd_attached) {
            ret = pm_genpd_remove_device(w->pd_dev);
            if (ret != 0) {
                dev_warn(w->dev ? w->dev : w->pd_dev,
                         "nvidia_rs: GV11B pm_genpd_remove_device failed (%d); keeping virtual pd_dev alive for retry\n",
                         ret);
                return false;
            }
            pm_runtime_disable(w->pd_dev);
            nv_rs_genpd_pd_dev_destroy(w->pd_dev, true);
            w->pd_dev = NULL;
            w->pd_attached = false;
        }
        return true;
    }
#else
    return true;
#endif
}

#if defined(CONFIG_PM_GENERIC_DOMAINS) || defined(NV_RS_PLATFORM_HOST_FIXTURE)
static atomic_t nv_rs_genpd_watch_seq;

static void nv_rs_genpd_pd_dev_release(struct device *dev)
{
    struct nv_rs_genpd_pd_dev *pd = container_of(dev, struct nv_rs_genpd_pd_dev, dev);
    struct completion *done = pd->released;

    kfree(pd);
    if (done)
        complete(done);
}

static void nv_rs_genpd_pd_dev_destroy(struct device *pd_dev, bool added)
{
    struct nv_rs_genpd_pd_dev *pd = container_of(pd_dev, struct nv_rs_genpd_pd_dev, dev);
    DECLARE_COMPLETION_ONSTACK(released);

    pd->released = &released;
    if (added)
        device_unregister(pd_dev);
    else
        put_device(pd_dev);
    wait_for_completion(&released);
}

static int nv_rs_platform_genpd_notify(struct notifier_block *nb, unsigned long action, void *data)
{
    struct nv_rs_genpd_watch *w = container_of(nb, struct nv_rs_genpd_watch, nb);

    (void)data;
    if (action == GENPD_NOTIFY_OFF) {
        atomic_set(&w->domain_off, 1);
        atomic64_inc(&w->off_seq);
        smp_mb();
        if (atomic_read(&w->bound) == 0)
            schedule_delayed_work(&w->reclaim_work, 0);
    } else if (action == GENPD_NOTIFY_ON || action == GENPD_NOTIFY_PRE_ON) {
        atomic_set(&w->domain_off, 0);
    }
    return NOTIFY_OK;
}

static void nv_rs_platform_genpd_reclaim_work(struct work_struct *work)
{
    struct nv_rs_genpd_watch *w =
        container_of(to_delayed_work(work), struct nv_rs_genpd_watch, reclaim_work);
    struct device *drop_dev = NULL;
    bool drop_mod = false;
    s64 seq;

    mutex_lock(&nv_rs_genpd_watch_lock);
    if (atomic_read(&w->bound) != 0 || (!w->nb_registered && !w->pd_attached)) {
        mutex_unlock(&nv_rs_genpd_watch_lock);
        return;
    }
    if (w->nb_registered) {
        seq = atomic64_read(&w->off_seq);
        if (seq != w->retained_off_seq) {
            nv_rs_platform_reclaim_retained_for(w->dev, true);
            w->retained_off_seq = seq;
        } else if (nv_rs_platform_has_retained_reset(w->dev)) {
            mutex_unlock(&nv_rs_genpd_watch_lock);
            return;
        }
    }
    if (nv_rs_platform_genpd_watch_teardown_locked(w)) {
        drop_dev = w->dev;
        w->dev = NULL;
        drop_mod = w->module_ref;
        w->module_ref = false;
    } else if (!w->exiting) {
        /* pm_genpd_remove_device() can fail transiently (e.g. -EAGAIN during system sleep
         * prepare) after notifier removal: keep retrying detach without requiring rebind. */
        schedule_delayed_work(&w->reclaim_work, msecs_to_jiffies(250));
    }
    mutex_unlock(&nv_rs_genpd_watch_lock);
    if (drop_dev)
        put_device(drop_dev);
    if (drop_mod)
        module_put(THIS_MODULE);
}

static void nv_rs_platform_genpd_reclaim_if_off(struct nv_rs_platform_gpu *g)
{
    struct nv_rs_genpd_watch *w;
    s64 seq;

    if (!g || !g->pdev || !g->genpd_watch)
        return;
    w = g->genpd_watch;
    mutex_lock(&nv_rs_genpd_watch_lock);
    if (w->nb_registered) {
        seq = atomic64_read(&w->off_seq);
        if (seq != w->retained_off_seq) {
            nv_rs_platform_reclaim_retained_for(&g->pdev->dev, true);
            w->retained_off_seq = seq;
        }
    }
    mutex_unlock(&nv_rs_genpd_watch_lock);
}

static int nv_rs_platform_genpd_watch_attach(struct nv_rs_platform_gpu *g)
{
    struct device *dev = &g->pdev->dev;
    struct nv_rs_genpd_watch *w;
    struct device *pd_dev;
    struct device *drop_dev = NULL;
    bool drop_mod = false;
    int err;
    s64 seq;

    mutex_lock(&nv_rs_genpd_watch_lock);
    for (w = nv_rs_genpd_watches; w != NULL; w = w->next) {
        if (w->dev_key == dev)
            break;
    }
    if (!w) {
        w = kzalloc(sizeof(*w), GFP_KERNEL);
        if (!w) {
            mutex_unlock(&nv_rs_genpd_watch_lock);
            return -ENOMEM;
        }
        w->dev_key = dev;
        w->nb.notifier_call = nv_rs_platform_genpd_notify;
        INIT_DELAYED_WORK(&w->reclaim_work, nv_rs_platform_genpd_reclaim_work);
        w->next = nv_rs_genpd_watches;
        nv_rs_genpd_watches = w;
    }
    w->exiting = false;
    atomic_set(&w->bound, 1);
    mutex_unlock(&nv_rs_genpd_watch_lock);

    cancel_delayed_work_sync(&w->reclaim_work);

    mutex_lock(&nv_rs_genpd_watch_lock);
    if (w->nb_registered) {
        seq = atomic64_read(&w->off_seq);
        if (seq != w->retained_off_seq) {
            nv_rs_platform_reclaim_retained_for(dev, true);
            w->retained_off_seq = seq;
        }
    } else if (w->pd_attached) {
        atomic_set(&w->domain_off, 0);
        w->retained_off_seq = atomic64_read(&w->off_seq);
        err = dev_pm_genpd_add_notifier(w->pd_dev, &w->nb);
        if (err != 0) {
            if (nv_rs_platform_genpd_watch_teardown_locked(w)) {
                drop_dev = w->dev;
                w->dev = NULL;
                drop_mod = w->module_ref;
                w->module_ref = false;
                atomic_set(&w->bound, 0);
            } else {
                atomic_set(&w->bound, 0);
                if (!w->exiting)
                    schedule_delayed_work(&w->reclaim_work, msecs_to_jiffies(250));
            }
            mutex_unlock(&nv_rs_genpd_watch_lock);
            if (drop_dev)
                put_device(drop_dev);
            if (drop_mod)
                module_put(THIS_MODULE);
            return err;
        }
        w->nb_registered = true;
    } else {
        struct nv_rs_genpd_pd_dev *pd;

        atomic_set(&w->domain_off, 0);
        w->retained_off_seq = atomic64_read(&w->off_seq);
        pd = kzalloc(sizeof(*pd), GFP_KERNEL);
        if (!pd) {
            atomic_set(&w->bound, 0);
            mutex_unlock(&nv_rs_genpd_watch_lock);
            return -ENOMEM;
        }
        pd_dev = &pd->dev;
        device_initialize(pd_dev);
        pd_dev->release = nv_rs_genpd_pd_dev_release;
        err = dev_set_name(pd_dev, "nv_rs_genpd_%u",
                           (unsigned int)atomic_inc_return(&nv_rs_genpd_watch_seq));
        if (err < 0) {
            nv_rs_genpd_pd_dev_destroy(pd_dev, false);
            atomic_set(&w->bound, 0);
            mutex_unlock(&nv_rs_genpd_watch_lock);
            return err;
        }
        err = device_add(pd_dev);
        if (err < 0) {
            nv_rs_genpd_pd_dev_destroy(pd_dev, false);
            atomic_set(&w->bound, 0);
            mutex_unlock(&nv_rs_genpd_watch_lock);
            return err;
        }
        pm_runtime_set_suspended(pd_dev);
        pm_runtime_enable(pd_dev);
        if (!try_module_get(THIS_MODULE)) {
            pm_runtime_disable(pd_dev);
            nv_rs_genpd_pd_dev_destroy(pd_dev, true);
            atomic_set(&w->bound, 0);
            mutex_unlock(&nv_rs_genpd_watch_lock);
            return -ENODEV;
        }
        err = pm_genpd_add_device(pd_to_genpd(dev->pm_domain), pd_dev);
        if (err != 0) {
            pm_runtime_disable(pd_dev);
            nv_rs_genpd_pd_dev_destroy(pd_dev, true);
            module_put(THIS_MODULE);
            atomic_set(&w->bound, 0);
            mutex_unlock(&nv_rs_genpd_watch_lock);
            return err;
        }
        w->pd_dev = pd_dev;
        w->dev = get_device(dev);
        w->pd_attached = true;
        w->module_ref = true;
        err = dev_pm_genpd_add_notifier(pd_dev, &w->nb);
        if (err != 0) {
            if (nv_rs_platform_genpd_watch_teardown_locked(w)) {
                drop_dev = w->dev;
                w->dev = NULL;
                drop_mod = w->module_ref;
                w->module_ref = false;
                atomic_set(&w->bound, 0);
            } else {
                atomic_set(&w->bound, 0);
                if (!w->exiting)
                    schedule_delayed_work(&w->reclaim_work, msecs_to_jiffies(250));
            }
            mutex_unlock(&nv_rs_genpd_watch_lock);
            if (drop_dev)
                put_device(drop_dev);
            if (drop_mod)
                module_put(THIS_MODULE);
            return err;
        }
        w->nb_registered = true;
    }
    g->genpd_watch = w;
    g->genpd_nb_registered = true;
    mutex_unlock(&nv_rs_genpd_watch_lock);
    return 0;
}
#else
static void nv_rs_platform_genpd_reclaim_if_off(struct nv_rs_platform_gpu *g)
{
    (void)g;
}
static int nv_rs_platform_genpd_watch_attach(struct nv_rs_platform_gpu *g)
{
    (void)g;
    return -EOPNOTSUPP;
}
#endif

static void nv_rs_platform_quiesce(struct nv_rs_platform_gpu *g)
{
    struct device *dev;
    bool reset_asserted_ok = false;
    bool genpd_off_ok = false;
    bool stop_confirmed = false;
    bool pm_suspended = false;
    s64 off_seq_before = 0;

    if (!g || !g->pdev)
        return;
    dev = &g->pdev->dev;
    g->retained_reset_in_quiesce = false;

    nv_rs_platform_irq_unregister(g);
    nv_rs_platform_unbind_bar2(g);
    nv_rs_platform_release_gv11b_fw(g);

    /* Stop the GPU before freeing sysmem that FB/MMU/PMU/BAR2 may still reference. */
    if (g->reset_deasserted && g->rst_gpu) {
        reset_asserted_ok = reset_control_assert(g->rst_gpu) == 0;
        g->reset_deasserted = false;
    }
    if (g->clk_fuse_on) {
        clk_disable_unprepare(g->clk_fuse);
        g->clk_fuse_on = false;
    }
    if (g->clk_pwr_on) {
        clk_disable_unprepare(g->clk_pwr);
        g->clk_pwr_on = false;
    }
    if (g->clk_gpu_on) {
        clk_disable_unprepare(g->clk_gpu);
        g->clk_gpu_on = false;
    }
    off_seq_before = g->genpd_watch ? atomic64_read(&g->genpd_watch->off_seq) : 0;
    if (g->pm_active) {
        pm_runtime_put_sync(dev);
        pm_suspended = pm_runtime_status_suspended(dev);
    }
    genpd_off_ok = g->genpd_nb_registered && g->genpd_watch &&
                   atomic64_read(&g->genpd_watch->off_seq) != off_seq_before;
    stop_confirmed = reset_asserted_ok || genpd_off_ok;
    /*
     * Legacy (bringup <= 2, unpublished DMA) BAR2 instance blocks may be reclaimed on runtime
     * suspend; bringup >= 3 or published FB/ACR paths must wait for confirmed reset or genpd OFF.
     */
    if (stop_confirmed || (pm_suspended && !g->bringup_strict_stop &&
                           !g->fb_dma_published && !g->acr_dma_published))
        g->bar2_hw_written = false;
    if (stop_confirmed || pm_suspended)
        nv_rs_platform_reclaim_retained_for(dev, stop_confirmed);
    if (g->pm_active) {
        pm_runtime_disable(dev);
        g->pm_active = false;
    }
    nv_rs_platform_free_bringup_dma(g, stop_confirmed);
    nv_rs_platform_free_inst_block(g);

    if (g->genpd_watch) {
        struct nv_rs_genpd_watch *w = g->genpd_watch;
        struct device *drop_dev = NULL;
        bool drop_mod = false;

        mutex_lock(&nv_rs_genpd_watch_lock);
        if (nv_rs_platform_has_retained_reset(dev)) {
            if (g->retained_reset_in_quiesce)
                w->retained_off_seq = off_seq_before;
            atomic_set(&w->bound, 0);
            smp_mb();
            if (atomic64_read(&w->off_seq) != w->retained_off_seq && !w->exiting)
                schedule_delayed_work(&w->reclaim_work, 0);
        } else {
            if (nv_rs_platform_genpd_watch_teardown_locked(w)) {
                drop_dev = w->dev;
                w->dev = NULL;
                drop_mod = w->module_ref;
                w->module_ref = false;
                atomic_set(&w->bound, 0);
            } else {
                atomic_set(&w->bound, 0);
                if (!w->exiting)
                    schedule_delayed_work(&w->reclaim_work, msecs_to_jiffies(250));
            }
        }
        mutex_unlock(&nv_rs_genpd_watch_lock);
        if (drop_dev)
            put_device(drop_dev);
        if (drop_mod)
            module_put(THIS_MODULE);
        g->genpd_watch = NULL;
    }
    g->genpd_nb_registered = false;
}

void nv_rs_platform_release_gv11b_fw(struct nv_rs_platform_gpu *g)
{
    unsigned int i;

    if (!g)
        return;
    for (i = 0; i < NV_RS_GV11B_FW_COUNT; i++) {
        if (g->fw_blobs[i]) {
            release_firmware(g->fw_blobs[i]);
            g->fw_blobs[i] = NULL;
        }
    }
    g->fw_loaded = false;
}

int nv_rs_platform_load_gv11b_fw(struct nv_rs_platform_gpu *g)
{
    const struct firmware *const *fw;
    u32 tmp_a = 0, tmp_b = 0;
    unsigned int i;
    int err;

    if (!g || !g->pdev)
        return -EINVAL;
    if (nv_rs_platform_is_removed(g))
        return -ENODEV;
    if (g->fw_loaded)
        return 0;

    for (i = 0; i < NV_RS_GV11B_FW_COUNT; i++) {
        const char *fw_path = nv_rs_gv11b_fw_path(i);

        if (!fw_path) {
            nv_rs_platform_release_gv11b_fw(g);
            return -EINVAL;
        }
        err = request_firmware(&g->fw_blobs[i], fw_path, &g->pdev->dev);
        if (err < 0 || !g->fw_blobs[i]) {
            nv_rs_platform_release_gv11b_fw(g);
            return err < 0 ? err : -ENOENT;
        }
    }

    fw = g->fw_blobs;
    if (nv_rs_gv11b_validate_acr(fw[NV_RS_GV11B_FW_ACR]->data, fw[NV_RS_GV11B_FW_ACR]->size,
                                 &tmp_a, &tmp_b) != 0)
        goto fail_val;
    if (fw[NV_RS_GV11B_FW_PMU_BL]->size > NV_RS_GV11B_PMU_BL_MAX ||
        nv_rs_gv11b_validate_acr(fw[NV_RS_GV11B_FW_PMU_BL]->data, fw[NV_RS_GV11B_FW_PMU_BL]->size,
                                 &tmp_a, &tmp_b) != 0 ||
        (tmp_b & 3U) != 0)
        goto fail_val;
    if (fw[NV_RS_GV11B_FW_PMU_SIG]->size != NV_RS_GV11B_SIG_BYTES ||
        fw[NV_RS_GV11B_FW_FECS_SIG]->size != NV_RS_GV11B_SIG_BYTES ||
        fw[NV_RS_GV11B_FW_GPCCS_SIG]->size != NV_RS_GV11B_SIG_BYTES)
        goto fail_val;
    if (nv_rs_gv11b_validate_pmu_desc(fw[NV_RS_GV11B_FW_PMU_DESC]->data,
                                      fw[NV_RS_GV11B_FW_PMU_DESC]->size,
                                      fw[NV_RS_GV11B_FW_PMU_IMAGE]->size, &tmp_a) != 0)
        goto fail_val;
    if (nv_rs_gv11b_validate_falcon_desc(fw[NV_RS_GV11B_FW_FECS]->data, fw[NV_RS_GV11B_FW_FECS]->size,
                                         &tmp_a, &tmp_b) != 0)
        goto fail_val;
    if (nv_rs_gv11b_validate_falcon_desc(fw[NV_RS_GV11B_FW_GPCCS]->data, fw[NV_RS_GV11B_FW_GPCCS]->size,
                                         &tmp_a, &tmp_b) != 0)
        goto fail_val;
    if (nv_rs_gv11b_validate_netlist(fw[NV_RS_GV11B_FW_NETLIST]->data, fw[NV_RS_GV11B_FW_NETLIST]->size,
                                     &tmp_a) != 0)
        goto fail_val;

    g->fw_loaded = true;
    return 0;

fail_val:
    nv_rs_platform_release_gv11b_fw(g);
    return -EINVAL;
}

void nv_rs_platform_free_inst_block(struct nv_rs_platform_gpu *g)
{
    if (!g || !g->pdev)
        return;
    /* Only unbind via MMIO while runtime PM is still active; quiesce() must not touch MMIO after power-down. */
    if ((g->bar2_bound || g->bar2_hw_written) && g->pm_active)
        (void)nv_rs_platform_unbind_bar2(g);
    if (g->bar2_hw_written) {
        if (g->pm_active || !g->inst_cpu) {
            dev_warn(&g->pdev->dev,
                     "nvidia_rs: keeping GV11B BAR2 instance block pinned after unbind failure\n");
            return;
        }
        nv_rs_platform_retain_inst(g);
        dev_warn(&g->pdev->dev,
                 "nvidia_rs: retained GV11B BAR2 instance block until GPU suspend/reset stops DMA\n");
        return;
    }
    if (g->inst_cpu) {
        dma_free_coherent(&g->pdev->dev, NV_RS_GV11B_INST_BLOCK_BYTES,
                          g->inst_cpu, g->inst_dma);
        g->inst_cpu = NULL;
    }
    kfree(g->inst_rec);
    g->inst_rec = NULL;
    g->inst_dma = 0;
    g->bar2_block_reg = 0;
    g->bar2_bound = false;
}

int nv_rs_platform_alloc_inst_block(struct nv_rs_platform_gpu *g, u64 *dma_out, u32 *bar2_reg_out)
{
    int err;

    if (!g || !g->pdev)
        return -EINVAL;
    if (nv_rs_platform_is_removed(g))
        return -ENODEV;
    if (!g->inst_cpu) {
        void *cpu;
        dma_addr_t dma = 0;
        u32 reg = 0;

        if (!g->inst_rec) {
            g->inst_rec = kzalloc(sizeof(*g->inst_rec), GFP_KERNEL);
            if (!g->inst_rec)
                return -ENOMEM;
        }
        cpu = dma_alloc_coherent(&g->pdev->dev, NV_RS_GV11B_INST_BLOCK_BYTES,
                                 &dma, GFP_KERNEL);
        if (!cpu)
            return -ENOMEM;
        memset(cpu, 0, NV_RS_GV11B_INST_BLOCK_BYTES);
        err = nv_rs_gv11b_encode_bar2_bind((u64)dma, &reg);
        if (err < 0) {
            dma_free_coherent(&g->pdev->dev, NV_RS_GV11B_INST_BLOCK_BYTES, cpu, dma);
            return err;
        }
        g->inst_cpu = cpu;
        g->inst_dma = dma;
        g->bar2_block_reg = reg;
    }
    if (dma_out)
        *dma_out = (u64)g->inst_dma;
    if (bar2_reg_out)
        *bar2_reg_out = g->bar2_block_reg;
    return 0;
}

int nv_rs_platform_bind_bar2(struct nv_rs_platform_gpu *g)
{
    u32 readback = 0;
    u32 status = 0;
    unsigned int i;
    int err;

    if (!g || !g->pdev || !g->bar2_block_reg)
        return -EINVAL;
    if (nv_rs_platform_is_removed(g))
        return -ENODEV;
    err = nv_rs_platform_write32(g, NV_RS_PBUS_BAR2_BLOCK_OFF, g->bar2_block_reg);
    if (err < 0)
        return err;
    g->bar2_hw_written = true;

    for (i = 0; i < NV_RS_PBUS_BIND_POLL_LIMIT; i++) {
        err = nv_rs_platform_read32(g, NV_RS_PBUS_BIND_STATUS_OFF, &status);
        if (err < 0)
            return err;
        if ((status & NV_RS_PBUS_BIND_STATUS_BAR2_MASK) == 0U)
            break;
        usleep_range(10U, 20U);
    }
    if ((status & NV_RS_PBUS_BIND_STATUS_BAR2_MASK) != 0U) {
        dev_err(&g->pdev->dev,
                "nvidia_rs: GV11B BAR2 bind timeout status=0x%08x\n", status);
        return -ETIMEDOUT;
    }

    err = nv_rs_platform_read32(g, NV_RS_PBUS_BAR2_BLOCK_OFF, &readback);
    if (err < 0)
        return err;
    if (readback != g->bar2_block_reg) {
        dev_err(&g->pdev->dev,
                "nvidia_rs: GV11B BAR2 bind mismatch wrote=0x%08x read=0x%08x\n",
                g->bar2_block_reg, readback);
        return -EIO;
    }
    g->bar2_bound = true;
    return 0;
}

static void nv_rs_platform_mask_all_irqs(struct nv_rs_platform_gpu *g)
{
    if (!g || !g->bar0 || g->bar0_len < NV_RS_PMC_INTR_EN_CLEAR_1 + 4U)
        return;
    writel(NV_RS_PMC_INTR_EN_CLEAR_ALL,
           (volatile char __iomem *)g->bar0 + NV_RS_PMC_INTR_EN_CLEAR_0);
    writel(NV_RS_PMC_INTR_EN_CLEAR_ALL,
           (volatile char __iomem *)g->bar0 + NV_RS_PMC_INTR_EN_CLEAR_1);
    (void)readl((const volatile char __iomem *)g->bar0 + NV_RS_PMC_INTR_EN_0_OFF);
    (void)readl((const volatile char __iomem *)g->bar0 + NV_RS_PMC_INTR_EN_1_OFF);
}

/* Platform IRQ top-half: reads NV_PMC_INTR_{0,1} and masks EN_CLEAR without touching PCIe XVE. */
static irqreturn_t nv_rs_platform_irq_top(int irq, void *cookie)
{
    struct nv_rs_platform_gpu *g = (struct nv_rs_platform_gpu *)cookie;
    u32 intr_off, en_off, clear_off, enabled, pending;
    u32 *masked_ptr;
    unsigned long flags;

    if (!g || READ_ONCE(g->removed) || READ_ONCE(g->irq_stopping) || !g->bar0)
        return IRQ_NONE;
    if (g->bar0_len < NV_RS_PMC_INTR_EN_CLEAR_1 + 4U)
        return IRQ_NONE;
    if (irq == g->irq_nonstall && g->irq_nonstall > 0) {
        intr_off = NV_RS_PMC_INTR_1_OFF;
        en_off = NV_RS_PMC_INTR_EN_1_OFF;
        clear_off = NV_RS_PMC_INTR_EN_CLEAR_1;
        masked_ptr = &g->irq_masked_nonstall;
    } else {
        intr_off = NV_RS_PMC_INTR_0_OFF;
        en_off = NV_RS_PMC_INTR_EN_0_OFF;
        clear_off = NV_RS_PMC_INTR_EN_CLEAR_0;
        masked_ptr = &g->irq_masked_stall;
    }
    enabled = readl((const volatile char __iomem *)g->bar0 + en_off);
    pending = readl((const volatile char __iomem *)g->bar0 + intr_off) & enabled;
    if (!pending)
        return IRQ_NONE;
    writel(pending, (volatile char __iomem *)g->bar0 + clear_off);
    (void)readl((const volatile char __iomem *)g->bar0 + en_off);
    spin_lock_irqsave(&g->irq_lock, flags);
    *masked_ptr |= pending;
    spin_unlock_irqrestore(&g->irq_lock, flags);
    atomic_inc(&g->irq_events);
    return IRQ_WAKE_THREAD;
}

/*
 * Re-arm cleared sources via EN_SET. This driver has no unit handlers to service a source that stays
 * asserted, so it stays masked (re-enabling a level source would storm) and the next thread run on
 * the same line re-arms it once its status has cleared.
 */
static irqreturn_t nv_rs_platform_irq_thread(int irq, void *cookie)
{
    struct nv_rs_platform_gpu *g = (struct nv_rs_platform_gpu *)cookie;
    u32 intr_off, en_off, set_off;
    u32 *masked_ptr;
    u32 *stuck_ptr;
    u32 masked, still_pending, rearm;
    unsigned long flags;

    if (!g || READ_ONCE(g->removed) || READ_ONCE(g->irq_stopping) || !g->bar0)
        return IRQ_HANDLED;
    if (g->bar0_len < NV_RS_PMC_INTR_EN_CLEAR_1 + 4U)
        return IRQ_HANDLED;
    if (irq == g->irq_nonstall && g->irq_nonstall > 0) {
        intr_off = NV_RS_PMC_INTR_1_OFF;
        en_off = NV_RS_PMC_INTR_EN_1_OFF;
        set_off = NV_RS_PMC_INTR_EN_SET_1;
        masked_ptr = &g->irq_masked_nonstall;
        stuck_ptr = &g->irq_stuck_nonstall;
    } else {
        intr_off = NV_RS_PMC_INTR_0_OFF;
        en_off = NV_RS_PMC_INTR_EN_0_OFF;
        set_off = NV_RS_PMC_INTR_EN_SET_0;
        masked_ptr = &g->irq_masked_stall;
        stuck_ptr = &g->irq_stuck_stall;
    }

    spin_lock_irqsave(&g->irq_lock, flags);
    masked = *masked_ptr | *stuck_ptr;
    *masked_ptr = 0U;
    *stuck_ptr = 0U;
    spin_unlock_irqrestore(&g->irq_lock, flags);
    if (!masked)
        return IRQ_HANDLED;

    still_pending = readl((const volatile char __iomem *)g->bar0 + intr_off) & masked;
    rearm = masked & ~still_pending;

    spin_lock_irqsave(&g->irq_lock, flags);
    if (still_pending)
        *stuck_ptr |= still_pending;
    if (rearm && !READ_ONCE(g->removed) && !READ_ONCE(g->irq_stopping)) {
        writel(rearm, (volatile char __iomem *)g->bar0 + set_off);
        (void)readl((const volatile char __iomem *)g->bar0 + en_off);
    }
    spin_unlock_irqrestore(&g->irq_lock, flags);
    return IRQ_HANDLED;
}

void nv_rs_platform_irq_unregister(struct nv_rs_platform_gpu *g)
{
    unsigned long flags;

    if (!g)
        return;
    spin_lock_irqsave(&g->irq_lock, flags);
    WRITE_ONCE(g->irq_stopping, true);
    g->irq_masked_stall = 0U;
    g->irq_masked_nonstall = 0U;
    spin_unlock_irqrestore(&g->irq_lock, flags);

    if (g->irq_hw_owned)
        nv_rs_platform_mask_all_irqs(g);
    if (g->irq_nonstall_registered && g->irq_nonstall > 0) {
        free_irq((unsigned int)g->irq_nonstall, g);
        g->irq_nonstall_registered = false;
    }
    if (g->irq_stall_registered && g->irq_stall > 0) {
        free_irq((unsigned int)g->irq_stall, g);
        g->irq_stall_registered = false;
    }
    if (g->irq_hw_owned) {
        nv_rs_platform_mask_all_irqs(g);
        g->irq_hw_owned = false;
    }
}

int nv_rs_platform_irq_register(struct nv_rs_platform_gpu *g)
{
    int err;

    if (!g || !g->pdev)
        return -EINVAL;
    if (nv_rs_platform_is_removed(g))
        return -ENODEV;
    if (g->irq_stall <= 0)
        return -ENXIO;
    WRITE_ONCE(g->irq_stopping, false);
    if (!g->irq_stall_registered) {
        err = request_threaded_irq((unsigned int)g->irq_stall,
                                   nv_rs_platform_irq_top,
                                   nv_rs_platform_irq_thread,
                                   IRQF_SHARED,
                                   "nvidia_rs_gv11b_stall",
                                   g);
        if (err < 0)
            return err;
        g->irq_stall_registered = true;
        g->irq_hw_owned = true;
    }
    if (g->irq_nonstall > 0 && !g->irq_nonstall_registered) {
        err = request_threaded_irq((unsigned int)g->irq_nonstall,
                                   nv_rs_platform_irq_top,
                                   nv_rs_platform_irq_thread,
                                   IRQF_SHARED,
                                   "nvidia_rs_gv11b_nonstall",
                                   g);
        if (err < 0) {
            nv_rs_platform_irq_unregister(g);
            return err;
        }
        g->irq_nonstall_registered = true;
    }
    return 0;
}

unsigned long nv_rs_platform_irq_count(const struct nv_rs_platform_gpu *g)
{
    return g ? (unsigned long)atomic_read(&g->irq_events) : 0UL;
}

bool nv_rs_platform_is_removed(struct nv_rs_platform_gpu *g)
{
    return !g || READ_ONCE(g->removed);
}

int nv_rs_platform_read32(struct nv_rs_platform_gpu *g, u64 offset, u32 *value)
{
    int err = 0;

    if (!g || !value)
        return -EINVAL;
    if ((offset & 3ULL) != 0)
        return -EINVAL;
    if (g->bar0_len < 4 || offset > (u64)(g->bar0_len - 4))
        return -ERANGE;

    mutex_lock(&g->access);
    if (nv_rs_platform_is_removed(g))
        err = -ENODEV;
    else
        *value = readl((const volatile char __iomem *)g->bar0 + offset);
    mutex_unlock(&g->access);
    return err;
}

int nv_rs_platform_write32(struct nv_rs_platform_gpu *g, u64 offset, u32 value)
{
    int err = 0;

    if (!g)
        return -EINVAL;
    if ((offset & 3ULL) != 0)
        return -EINVAL;
    if (g->bar0_len < 4 || offset > (u64)(g->bar0_len - 4))
        return -ERANGE;

    mutex_lock(&g->access);
    if (nv_rs_platform_is_removed(g))
        err = -ENODEV;
    else
        writel(value, (volatile char __iomem *)g->bar0 + offset);
    mutex_unlock(&g->access);
    return err;
}

int nv_rs_platform_bar0_info(struct nv_rs_platform_gpu *g, u64 *physical, u64 *bytes)
{
    if (!g || !physical || !bytes)
        return -EINVAL;
    if (nv_rs_platform_is_removed(g))
        return -ENODEV;
    *physical = (u64)g->bar0_phys;
    *bytes = (u64)g->bar0_len;
    return 0;
}

u32 nv_rs_platform_boot0(const struct nv_rs_platform_gpu *g)
{
    return g ? g->boot0 : 0U;
}

u32 nv_rs_platform_boot42(const struct nv_rs_platform_gpu *g)
{
    return g ? g->boot42 : 0U;
}

int nv_rs_platform_irq_stall(const struct nv_rs_platform_gpu *g)
{
    return g ? g->irq_stall : -ENODEV;
}

int nv_rs_platform_irq_nonstall(const struct nv_rs_platform_gpu *g)
{
    return g ? g->irq_nonstall : -ENODEV;
}

unsigned int nv_rs_platform_dma_bits(const struct nv_rs_platform_gpu *g)
{
    return g ? g->dma_bits : 0U;
}

static int nv_rs_platform_hwmon_poll(void *cookie, struct nv_rs_hwmon_sample *out)
{
    struct nv_rs_platform_gpu *g = (struct nv_rs_platform_gpu *)cookie;
    unsigned long rate_hz;
    unsigned long rate_khz;
    u32 gpc_khz;
    u32 gpc_mhz = 0U;
    u32 valid_mask = 0U;
    u64 cap_uw = 0ULL;
    s32 tmax_mc = 0;
    s32 tcrit_mc = 0;
    int err;

    if (!g || !out)
        return -ENODEV;

    mutex_lock(&g->access);
    if (READ_ONCE(g->removed) || !g->clk_gpu || !g->clk_gpu_on) {
        mutex_unlock(&g->access);
        return -ENODEV;
    }
    rate_hz = clk_get_rate(g->clk_gpu);
    mutex_unlock(&g->access);

    if (rate_hz == 0UL)
        return -ENODATA;

    rate_khz = rate_hz / 1000UL;
    gpc_khz = (rate_khz > (unsigned long)U32_MAX) ? U32_MAX : (u32)rate_khz;
    memset(out, 0, sizeof(*out));
    err = nv_rs_gv11b_dvfs_hwmon_sample(gpc_khz, NV_RS_GV11B_HWMON_POWER_CAP_MW,
                                        &gpc_mhz, &cap_uw, &tmax_mc, &tcrit_mc,
                                        &valid_mask);
    if (err != 0)
        return err;
    if (!(valid_mask & NV_RS_HWMON_VALID_GPC_CLK) || gpc_mhz == 0U)
        return -ENODATA;

    out->valid_mask = valid_mask;
    out->gpc_mhz = gpc_mhz;
    out->power_cap_uw = cap_uw;
    out->temp_max_mc = tmax_mc;
    out->temp_crit_mc = tcrit_mc;
    return 0;
}

static void nv_rs_platform_hwmon_init(struct nv_rs_platform_gpu *g)
{
    struct device *dev = &g->pdev->dev;

    if (nv_rs_hwmon_register_dev_poll(dev, NV_RS_PLAT_GPU_ID,
                                      nv_rs_platform_hwmon_poll, g) != 0)
        return;
    g->hwmon_registered = true;
    /* Static thermal/power limits are seeded immediately so they remain readable even when
     * hwmon_poll_ms=0; live GPCCLK telemetry refreshes on demand via nv_rs_platform_hwmon_poll. */
    nv_rs_hwmon_set_limits(NV_RS_PLAT_GPU_ID, NV_RS_GV11B_HWMON_POWER_CAP_MW,
                           NV_RS_GV11B_HWMON_TEMP_MAX_C, NV_RS_GV11B_HWMON_TEMP_CRIT_C);
}

static int nv_rs_platform_cb_read32(void *ctx, u32 offset, u32 *value)
{
    return nv_rs_platform_read32((struct nv_rs_platform_gpu *)ctx, (u64)offset, value);
}

static int nv_rs_platform_cb_write32(void *ctx, u32 offset, u32 value)
{
    return nv_rs_platform_write32((struct nv_rs_platform_gpu *)ctx, (u64)offset, value);
}

static void nv_rs_platform_cb_delay_us(u32 us)
{
    if (us < NV_RS_PLAT_SLEEP_MIN_US)
        udelay(us);
    else
        usleep_range(us, 2UL * us);
}

static void nv_rs_platform_regio(struct nv_rs_platform_gpu *g, struct nv_rs_gv11b_regio *io)
{
    io->ctx = g;
    io->read32 = nv_rs_platform_cb_read32;
    io->write32 = nv_rs_platform_cb_write32;
    io->delay_us = nv_rs_platform_cb_delay_us;
}

static int nv_rs_platform_dma_alloc(struct nv_rs_platform_gpu *g, size_t size,
                                    struct nv_rs_retained_inst **rec,
                                    void **cpu, dma_addr_t *dma)
{
    if (*cpu)
        return 0;
    if (!*rec) {
        *rec = kzalloc(sizeof(**rec), GFP_KERNEL);
        if (!*rec)
            return -ENOMEM;
    }
    *cpu = dma_alloc_coherent(&g->pdev->dev, size, dma, GFP_KERNEL);
    if (!*cpu) {
        kfree(*rec);
        *rec = NULL;
        *dma = 0;
        return -ENOMEM;
    }
    memset(*cpu, 0, size);
    return 0;
}

static void nv_rs_platform_dma_free(struct nv_rs_platform_gpu *g, size_t size,
                                    struct nv_rs_retained_inst **rec,
                                    void **cpu, dma_addr_t *dma)
{
    if (*cpu)
        dma_free_coherent(&g->pdev->dev, size, *cpu, *dma);
    kfree(*rec);
    *rec = NULL;
    *cpu = NULL;
    *dma = 0;
}

/*
 * Frees or retains the FB/MMU pages, PMU instance block and LS blob. Called from
 * quiesce after the GPU stop attempt: published buffers may still be referenced
 * by FB/MMU or the PMU until reset or genpd power-off confirms the GPU stopped.
 */
static void nv_rs_platform_free_bringup_dma(struct nv_rs_platform_gpu *g, bool stop_confirmed)
{
    bool have_acr = g->acr_blob_cpu || g->pmu_inst_cpu;
    bool have_fb = g->fb_flush_cpu || g->fb_dbg_wr_cpu || g->fb_dbg_rd_cpu;

    if (!stop_confirmed && (g->acr_dma_pinned || g->acr_dma_published)) {
        if (have_acr)
            dev_warn(&g->pdev->dev,
                     "nvidia_rs: retaining GV11B ACR blob/PMU instance block until GPU stop is confirmed\n");
        nv_rs_platform_retain_dma(g, &g->acr_blob_rec, &g->acr_blob_cpu, &g->acr_blob_dma,
                                  g->acr_blob_cap, true);
        nv_rs_platform_retain_dma(g, &g->pmu_inst_rec, &g->pmu_inst_cpu, &g->pmu_inst_dma,
                                  NV_RS_GV11B_INST_BLOCK_BYTES, true);
    } else {
        nv_rs_platform_dma_free(g, g->acr_blob_cap, &g->acr_blob_rec,
                                &g->acr_blob_cpu, &g->acr_blob_dma);
        nv_rs_platform_dma_free(g, NV_RS_GV11B_INST_BLOCK_BYTES, &g->pmu_inst_rec,
                                &g->pmu_inst_cpu, &g->pmu_inst_dma);
    }
    g->acr_blob_cap = 0;
    g->acr_blob_size = 0;
    if (!stop_confirmed && g->fb_dma_published) {
        if (have_fb)
            dev_warn(&g->pdev->dev,
                     "nvidia_rs: retaining GV11B FB/MMU sysmem pages until GPU stop is confirmed\n");
        nv_rs_platform_retain_dma(g, &g->fb_flush_rec, &g->fb_flush_cpu, &g->fb_flush_dma,
                                  NV_RS_GV11B_FB_PAGE_BYTES, true);
        nv_rs_platform_retain_dma(g, &g->fb_dbg_wr_rec, &g->fb_dbg_wr_cpu, &g->fb_dbg_wr_dma,
                                  NV_RS_GV11B_FB_PAGE_BYTES, true);
        nv_rs_platform_retain_dma(g, &g->fb_dbg_rd_rec, &g->fb_dbg_rd_cpu, &g->fb_dbg_rd_dma,
                                  NV_RS_GV11B_FB_PAGE_BYTES, true);
    } else {
        nv_rs_platform_dma_free(g, NV_RS_GV11B_FB_PAGE_BYTES, &g->fb_flush_rec,
                                &g->fb_flush_cpu, &g->fb_flush_dma);
        nv_rs_platform_dma_free(g, NV_RS_GV11B_FB_PAGE_BYTES, &g->fb_dbg_wr_rec,
                                &g->fb_dbg_wr_cpu, &g->fb_dbg_wr_dma);
        nv_rs_platform_dma_free(g, NV_RS_GV11B_FB_PAGE_BYTES, &g->fb_dbg_rd_rec,
                                &g->fb_dbg_rd_cpu, &g->fb_dbg_rd_dma);
    }
    g->fb_dma_published = false;
    g->acr_dma_published = false;
    g->acr_dma_pinned = false;
    g->fb_ready = false;
    g->acr_done = false;
    g->gr_ready = false;
}

/* Privring, security fuses, sysmem FB/MMU init and WPR1 probe. */
int nv_rs_platform_fb_bringup(struct nv_rs_platform_gpu *g)
{
    struct nv_rs_gv11b_regio io;
    struct nv_rs_gv11b_fb_cfg cfg;
    u8 published = 0;
    int err;

    if (!g || !g->pdev)
        return -EINVAL;
    if (nv_rs_platform_is_removed(g))
        return -ENODEV;
    if (g->fb_ready)
        return 0;
    if (!nv_rs_platform_has_stop_provider(g))
        return -EOPNOTSUPP;
    if (nv_rs_platform_has_retained_reset(&g->pdev->dev))
        return -EBUSY;
    err = nv_rs_platform_dma_alloc(g, NV_RS_GV11B_FB_PAGE_BYTES, &g->fb_flush_rec,
                                   &g->fb_flush_cpu, &g->fb_flush_dma);
    if (!err)
        err = nv_rs_platform_dma_alloc(g, NV_RS_GV11B_FB_PAGE_BYTES, &g->fb_dbg_wr_rec,
                                       &g->fb_dbg_wr_cpu, &g->fb_dbg_wr_dma);
    if (!err)
        err = nv_rs_platform_dma_alloc(g, NV_RS_GV11B_FB_PAGE_BYTES, &g->fb_dbg_rd_rec,
                                       &g->fb_dbg_rd_cpu, &g->fb_dbg_rd_dma);
    if (err < 0)
        return err;

    memset(&cfg, 0, sizeof(cfg));
    cfg.flush_dma = (u64)g->fb_flush_dma;
    cfg.debug_wr_dma = (u64)g->fb_dbg_wr_dma;
    cfg.debug_rd_dma = (u64)g->fb_dbg_rd_dma;
    cfg.coherent = g->dma_coherent ? 1U : 0U;
    nv_rs_platform_regio(g, &io);
    memset(&g->sec, 0, sizeof(g->sec));
    /* Set only once Rust actually programs FB/MMU registers with these DMA addresses. */
    err = nv_rs_gv11b_fb_bringup(&io, &cfg, &g->sec, &published);
    if (published)
        g->fb_dma_published = true;
    if (err < 0) {
        dev_err(&g->pdev->dev, "nvidia_rs: GV11B privring/FB/MMU init failed (%d)\n", err);
        return err;
    }
    g->fb_ready = true;
    dev_info(&g->pdev->dev,
             "nvidia_rs: GV11B FB/MMU up coherent=%u priv_sec=%u sec_debug=%u debug_mode=%u wpr1=%u 0x%llx..0x%llx\n",
             cfg.coherent, g->sec.priv_sec_en, g->sec.sec_debug_en, g->sec.debug_mode,
             g->sec.wpr1_valid, (unsigned long long)g->sec.wpr1_start,
             (unsigned long long)g->sec.wpr1_end);
    return 0;
}

/* Compose the non-WPR LS blob and boot the PMU HS ACR, which loads FECS/GPCCS. */
int nv_rs_platform_acr_bringup(struct nv_rs_platform_gpu *g)
{
    const struct firmware *const *fw;
    struct nv_rs_gv11b_regio io;
    struct nv_rs_gv11b_ls_fw ls;
    u64 wpr_bytes;
    u8 *acr_copy;
    u8 published = 0;
    int err;

    if (!g || !g->pdev)
        return -EINVAL;
    if (nv_rs_platform_is_removed(g))
        return -ENODEV;
    if (g->acr_done)
        return 0;
    if (!g->fb_ready || !g->fw_loaded || g->acr_dma_pinned)
        return -EINVAL;
    if (!g->sec.priv_sec_en) {
        dev_err(&g->pdev->dev,
                "nvidia_rs: GV11B priv_sec_en not fused; non-secure FECS/GPCCS load is not supported\n");
        return -EOPNOTSUPP;
    }
    if (!g->sec.wpr1_valid) {
        dev_err(&g->pdev->dev, "nvidia_rs: GV11B WPR1 not carved by firmware; cannot run the HS ACR\n");
        return -ENODEV;
    }

    wpr_bytes = g->sec.wpr1_end - g->sec.wpr1_start;
    if (!g->acr_blob_cpu)
        g->acr_blob_cap = wpr_bytes < NV_RS_GV11B_LS_BLOB_MAX_BYTES ?
                          (size_t)wpr_bytes : NV_RS_GV11B_LS_BLOB_MAX_BYTES;
    err = nv_rs_platform_dma_alloc(g, g->acr_blob_cap, &g->acr_blob_rec,
                                   &g->acr_blob_cpu, &g->acr_blob_dma);
    if (!err)
        err = nv_rs_platform_dma_alloc(g, NV_RS_GV11B_INST_BLOCK_BYTES, &g->pmu_inst_rec,
                                       &g->pmu_inst_cpu, &g->pmu_inst_dma);
    if (err < 0)
        return err;

    fw = g->fw_blobs;
    memset(&ls, 0, sizeof(ls));
    ls.fecs = fw[NV_RS_GV11B_FW_FECS]->data;
    ls.fecs_len = fw[NV_RS_GV11B_FW_FECS]->size;
    ls.fecs_sig = fw[NV_RS_GV11B_FW_FECS_SIG]->data;
    ls.fecs_sig_len = fw[NV_RS_GV11B_FW_FECS_SIG]->size;
    ls.gpccs = fw[NV_RS_GV11B_FW_GPCCS]->data;
    ls.gpccs_len = fw[NV_RS_GV11B_FW_GPCCS]->size;
    ls.gpccs_sig = fw[NV_RS_GV11B_FW_GPCCS_SIG]->data;
    ls.gpccs_sig_len = fw[NV_RS_GV11B_FW_GPCCS_SIG]->size;
    ls.netlist = fw[NV_RS_GV11B_FW_NETLIST]->data;
    ls.netlist_len = fw[NV_RS_GV11B_FW_NETLIST]->size;
    err = nv_rs_gv11b_compose_ls_blob(&ls, g->sec.wpr1_start, g->sec.wpr1_end,
                                      (u8 *)g->acr_blob_cpu, g->acr_blob_cap, &g->acr_blob_size);
    if (err < 0) {
        dev_err(&g->pdev->dev, "nvidia_rs: GV11B LS blob compose failed (%d) cap=%zu\n",
                err, g->acr_blob_cap);
        return err;
    }

    /* The HS ACR descriptor is patched in place, so run from a private copy. */
    acr_copy = kvmalloc(fw[NV_RS_GV11B_FW_ACR]->size, GFP_KERNEL);
    if (!acr_copy)
        return -ENOMEM;
    memcpy(acr_copy, fw[NV_RS_GV11B_FW_ACR]->data, fw[NV_RS_GV11B_FW_ACR]->size);
    nv_rs_platform_regio(g, &io);
    memset(&g->acr_status, 0, sizeof(g->acr_status));
    /* writel() orders the coherent blob/instance-block stores before the PMU starts. */
    err = nv_rs_gv11b_acr_run_pmu(&io, acr_copy, fw[NV_RS_GV11B_FW_ACR]->size,
                                  (u64)g->pmu_inst_dma, (u64)g->acr_blob_dma, g->acr_blob_size,
                                  g->dma_coherent ? 1U : 0U, &g->acr_status, &published);
    kvfree(acr_copy);
    if (published)
        g->acr_dma_published = true;
    if (err == -EBUSY) {
        g->acr_dma_pinned = true;
        dev_crit(&g->pdev->dev,
                 "nvidia_rs: GV11B PMU HS ACR stuck and PMU reset not confirmed; keeping its DMA pinned\n");
        return err;
    }
    if (err == -EIO &&
        (g->acr_status.mailbox0 || g->acr_status.bar0_error || g->acr_status.ecc_status)) {
        dev_err(&g->pdev->dev,
                "nvidia_rs: GV11B PMU HS ACR failed (%d) blob=%u mb0=0x%08x mb1=0x%08x bar0_err=0x%08x ecc=0x%08x\n",
                err, g->acr_blob_size, g->acr_status.mailbox0, g->acr_status.mailbox1,
                g->acr_status.bar0_error, g->acr_status.ecc_status);
        return err;
    }
    if (err < 0) {
        dev_err(&g->pdev->dev,
                "nvidia_rs: GV11B PMU HS ACR failed (%d) blob=%u\n",
                err, g->acr_blob_size);
        return err;
    }
    g->acr_done = true;
    dev_info(&g->pdev->dev,
             "nvidia_rs: GV11B PMU HS ACR done blob=%u mb1=0x%08x ecc=0x%08x\n",
             g->acr_blob_size, g->acr_status.mailbox1, g->acr_status.ecc_status);
    return 0;
}

/* GR deltas, FECS/GPCCS start + ctxsw handshake, ECC readback. */
int nv_rs_platform_gr_bringup(struct nv_rs_platform_gpu *g)
{
    struct nv_rs_gv11b_regio io;
    int err;

    if (!g || !g->pdev)
        return -EINVAL;
    if (nv_rs_platform_is_removed(g))
        return -ENODEV;
    if (g->gr_ready)
        return 0;
    if (!g->acr_done)
        return -EINVAL;
    nv_rs_platform_regio(g, &io);
    memset(&g->gr, 0, sizeof(g->gr));
    err = nv_rs_gv11b_gr_bringup(&io, &g->gr);
    if (err == -EOPNOTSUPP && g->gr.ecc_enabled) {
        dev_err(&g->pdev->dev,
                "nvidia_rs: GV11B ECC fused on; SM ECC scrub is not implemented, refusing GR bring-up\n");
        return err;
    }
    if (err < 0) {
        dev_err(&g->pdev->dev, "nvidia_rs: GV11B GR bring-up failed (%d)\n", err);
        return err;
    }
    g->gr_ready = true;
    dev_info(&g->pdev->dev,
             "nvidia_rs: GV11B GR up ctx image=%u zcull=%u preempt=%u pm=%u fecs_ecc=%u/%u\n",
             g->gr.image_size, g->gr.zcull_size, g->gr.preempt_size, g->gr.pm_size,
             g->gr.fecs_ecc_corrected, g->gr.fecs_ecc_uncorrected);
    return 0;
}

static void nv_rs_platform_teardown_interfaces(struct nv_rs_platform_gpu *g)
{
    if (g->hwmon_registered) {
        nv_rs_hwmon_unregister_dev(&g->pdev->dev);
        g->hwmon_registered = false;
    }
    if (g->rmapi_registered) {
        nv_rs_rmapi_node_gpu_remove_by_bdf(NV_RS_PLAT_DOMAIN, NV_RS_PLAT_BUS,
                                           NV_RS_PLAT_SLOT);
        g->rmapi_registered = false;
    }
}

static int nv_rs_platform_probe(struct platform_device *pdev)
{
    struct device *dev = &pdev->dev;
    struct nv_rs_platform_gpu *g;
    struct resource *res0;
    struct resource *res1;
    int err;

    if (!tegra_gv11b)
        return -ENODEV;
    if (tegra_gv11b_bringup > NV_RS_GV11B_BRINGUP_MAX) {
        dev_err(dev, "nvidia_rs: invalid tegra_gv11b_bringup=%u (max %u)\n",
                tegra_gv11b_bringup, NV_RS_GV11B_BRINGUP_MAX);
        return -EINVAL;
    }

    res0 = platform_get_resource(pdev, IORESOURCE_MEM, 0);
    if (!res0 || resource_size(res0) < NV_RS_PLAT_MIN_BAR0)
        return -ENXIO;

    g = kzalloc(sizeof(*g), GFP_KERNEL);
    if (!g)
        return -ENOMEM;

    kref_init(&g->refcount);
    g->pdev = pdev;
    g->bringup_strict_stop = (tegra_gv11b_bringup >= 3U);
    mutex_init(&g->access);
    spin_lock_init(&g->irq_lock);
    g->bar0_phys = res0->start;
    g->bar0_len = resource_size(res0);
    g->bar0 = devm_ioremap_resource(dev, res0);
    if (IS_ERR(g->bar0)) {
        err = PTR_ERR(g->bar0);
        dev_err(dev, "nvidia_rs: GV11B bar0 ioremap failed (%d)\n", err);
        goto fail_alloc;
    }

    res1 = platform_get_resource(pdev, IORESOURCE_MEM, 1);
    if (res1 && resource_size(res1) > 0) {
        g->bar1_phys = res1->start;
        g->bar1_len = resource_size(res1);
        g->bar1 = devm_ioremap_resource(dev, res1);
        if (IS_ERR(g->bar1)) {
            err = PTR_ERR(g->bar1);
            dev_err(dev, "nvidia_rs: GV11B bar1 ioremap failed (%d)\n", err);
            goto fail_alloc;
        }
    }

    if (!dma_set_mask_and_coherent(dev, DMA_BIT_MASK(40)))
        g->dma_bits = 40;
    else if (!dma_set_mask_and_coherent(dev, DMA_BIT_MASK(36)))
        g->dma_bits = 36;
    else if (!dma_set_mask_and_coherent(dev, DMA_BIT_MASK(32)))
        g->dma_bits = 32;
    else {
        err = -EIO;
        dev_err(dev, "nvidia_rs: GV11B dma_set_mask failed (%d)\n", err);
        goto fail_alloc;
    }
    g->dma_coherent = device_get_dma_attr(dev) == DEV_DMA_COHERENT;

    g->clk_gpu = devm_clk_get_optional(dev, "gpu");
    if (IS_ERR(g->clk_gpu)) {
        err = PTR_ERR(g->clk_gpu);
        dev_err(dev, "nvidia_rs: GV11B clk_get gpu failed (%d)\n", err);
        goto fail_alloc;
    }
    g->clk_pwr = devm_clk_get_optional(dev, "pwr");
    if (IS_ERR(g->clk_pwr)) {
        err = PTR_ERR(g->clk_pwr);
        dev_err(dev, "nvidia_rs: GV11B clk_get pwr failed (%d)\n", err);
        goto fail_alloc;
    }
    g->clk_fuse = devm_clk_get_optional(dev, "fuse");
    if (IS_ERR(g->clk_fuse)) {
        err = PTR_ERR(g->clk_fuse);
        dev_err(dev, "nvidia_rs: GV11B clk_get fuse failed (%d)\n", err);
        goto fail_alloc;
    }
    /* Tegra194 BPMP genpd (dev->pm_domain) owns GPU reset via MRQ_PG; direct MRQ_RESET returns -EINVAL. */
    if (!dev->pm_domain) {
        g->rst_gpu = devm_reset_control_get_optional(dev, "gpu");
        if (IS_ERR(g->rst_gpu)) {
            err = PTR_ERR(g->rst_gpu);
            dev_err(dev, "nvidia_rs: GV11B reset_get gpu failed (%d)\n", err);
            goto fail_alloc;
        }
    }

    /* Register genpd watch before pm_runtime_resume_and_get so a post-detach OFF reclaims first. */
    if (dev->pm_domain) {
        err = nv_rs_platform_genpd_watch_attach(g);
        if (err != 0) {
            if (tegra_gv11b_bringup >= 3U) {
                dev_err(dev,
                        "nvidia_rs: GV11B genpd notifier registration failed (%d); refusing bringup=%u without stop confirmation\n",
                        err, tegra_gv11b_bringup);
                goto fail_alloc;
            }
            dev_warn(dev, "nvidia_rs: GV11B genpd notifier registration failed (%d)\n", err);
            g->genpd_nb_registered = false;
        }
    }

    pm_runtime_enable(dev);
    err = pm_runtime_resume_and_get(dev);
    if (err < 0) {
        dev_err(dev, "nvidia_rs: GV11B pm_runtime_resume_and_get failed (%d)\n", err);
        pm_runtime_disable(dev);
        goto fail_power;
    }
    g->pm_active = true;
    nv_rs_platform_genpd_reclaim_if_off(g);
    if (tegra_gv11b_bringup >= 3U && !nv_rs_platform_has_stop_provider(g)) {
        dev_err(dev,
                "nvidia_rs: GV11B has no GPU stop confirmation provider; refusing bringup=%u\n",
                tegra_gv11b_bringup);
        err = -EOPNOTSUPP;
        goto fail_power;
    }

    if (g->clk_gpu) {
        err = clk_prepare_enable(g->clk_gpu);
        if (err) {
            dev_err(dev, "nvidia_rs: GV11B clk_enable gpu failed (%d)\n", err);
            goto fail_power;
        }
        g->clk_gpu_on = true;
    }
    if (g->clk_pwr) {
        err = clk_prepare_enable(g->clk_pwr);
        if (err) {
            dev_err(dev, "nvidia_rs: GV11B clk_enable pwr failed (%d)\n", err);
            goto fail_power;
        }
        g->clk_pwr_on = true;
    }
    if (g->clk_fuse) {
        err = clk_prepare_enable(g->clk_fuse);
        if (err) {
            dev_err(dev, "nvidia_rs: GV11B clk_enable fuse failed (%d)\n", err);
            goto fail_power;
        }
        g->clk_fuse_on = true;
    }
    if (g->rst_gpu) {
        if (nv_rs_platform_has_retained_reset(dev)) {
            err = reset_control_assert(g->rst_gpu);
            if (err == 0) {
                nv_rs_platform_reclaim_retained_for(dev, true);
            } else if (tegra_gv11b_bringup >= 3U) {
                dev_err(dev,
                        "nvidia_rs: GV11B reset_assert failed (%d) with retained bring-up DMA; refusing bringup=%u\n",
                        err, tegra_gv11b_bringup);
                err = -EBUSY;
                goto fail_power;
            }
        }
        err = reset_control_deassert(g->rst_gpu);
        if (err) {
            dev_err(dev, "nvidia_rs: GV11B reset_deassert gpu failed (%d)\n", err);
            goto fail_power;
        }
        g->reset_deasserted = true;
    }

    g->irq_stall = platform_get_irq(pdev, 0);
    if (g->irq_stall < 0) {
        err = g->irq_stall;
        dev_err(dev, "nvidia_rs: GV11B platform_get_irq(0) failed (%d)\n", err);
        goto fail_power;
    }
    g->irq_nonstall = platform_get_irq_optional(pdev, 1);
    if (g->irq_nonstall == -EPROBE_DEFER && tegra_gv11b_bringup >= 1U) {
        err = -EPROBE_DEFER;
        goto fail_power;
    }

    g->boot0 = readl((const volatile char __iomem *)g->bar0 + NV_RS_PMC_BOOT_0_OFF);
    g->boot42 = readl((const volatile char __iomem *)g->bar0 + NV_RS_PMC_BOOT_42_OFF);
    if (g->boot0 == U32_MAX || g->boot42 == U32_MAX ||
        !nv_rs_platform_is_gv11b(g->boot42)) {
        dev_err(dev, "unexpected platform GPU identity boot0=0x%08x boot42=0x%08x\n",
                g->boot0, g->boot42);
        err = -ENODEV;
        goto fail_power;
    }

    platform_set_drvdata(pdev, g);
    if (tegra_gv11b_bringup >= 1U) {
        err = nv_rs_platform_load_gv11b_fw(g);
        if (err < 0)
            goto fail_bringup;
        err = nv_rs_platform_alloc_inst_block(g, NULL, NULL);
        if (err < 0)
            goto fail_bringup;
        err = nv_rs_platform_irq_register(g);
        if (err < 0)
            goto fail_bringup;
    }
    if (tegra_gv11b_bringup >= 3U) {
        if (nv_rs_platform_has_retained_reset(dev)) {
            dev_err(dev,
                    "nvidia_rs: GV11B still has retained bring-up DMA awaiting confirmed GPU stop; refusing bringup=%u\n",
                    tegra_gv11b_bringup);
            err = -EBUSY;
            goto fail_bringup;
        }
    }
    if (tegra_gv11b_bringup >= 2U) {
        err = nv_rs_platform_bind_bar2(g);
        if (err < 0)
            goto fail_bringup;
    }
    if (tegra_gv11b_bringup >= 3U) {
        err = nv_rs_platform_fb_bringup(g);
        if (err < 0)
            goto fail_bringup;
    }
    if (tegra_gv11b_bringup >= 4U) {
        err = nv_rs_platform_acr_bringup(g);
        if (err < 0)
            goto fail_bringup;
    }
    if (tegra_gv11b_bringup >= 5U) {
        err = nv_rs_platform_gr_bringup(g);
        if (err < 0)
            goto fail_bringup;
    }
    {
        u16 chip_dev = (u16)((g->boot42 >> 20) & NV_RS_GV11B_BOOT42_CHIP_MASK);
        struct nv_rs_rmapi_gpu_desc rmapi_desc = {
            .dev = dev,
            .domain = NV_RS_PLAT_DOMAIN,
            .bus = NV_RS_PLAT_BUS,
            .slot = NV_RS_PLAT_SLOT,
            .function = NV_RS_PLAT_FUNC,
            .vendor = NV_RS_GV11B_PCI_VENDOR,
            .device = chip_dev ? chip_dev : NV_RS_GV11B_PCI_DEVICE,
            .subsystem_vendor = NV_RS_GV11B_PCI_VENDOR,
            .subsystem = chip_dev ? chip_dev : NV_RS_GV11B_PCI_DEVICE,
            .revision = (u8)(g->boot0 & 0xffU),
            .irq = (g->irq_stall > 0) ? (u32)g->irq_stall : 0U,
            .bar0 = (u64)g->bar0_phys,
            .bar0_size = (u64)g->bar0_len,
            .bar1 = (u64)g->bar1_phys,
            .bar1_size = (u64)g->bar1_len,
            .boot0 = g->boot0,
            .dma_bits = (u8)g->dma_bits,
            .read32 = nv_rs_platform_rmapi_read32,
            .release = nv_rs_platform_rmapi_release,
            .cookie = g,
        };
        int rmapi_err;

        kref_get(&g->refcount);
        rmapi_err = nv_rs_rmapi_node_gpu_add_desc(&rmapi_desc);
        if (rmapi_err < 0) {
            kref_put(&g->refcount, nv_rs_platform_free);
            dev_warn(dev, "nvidia_rs: GV11B not listed on RM API control node (%d)\n",
                     rmapi_err);
        } else {
            g->rmapi_registered = true;
        }
    }
    nv_rs_platform_hwmon_init(g);
    dev_info(dev,
             "nvidia_rs: GV11B platform probe boot0=0x%08x boot42=0x%08x dma=%u-bit irq=%d bringup=%u fw=%u bar2=0x%08x hwmon=%u fb=%u acr=%u gr=%u\n",
             g->boot0, g->boot42, g->dma_bits, g->irq_stall, tegra_gv11b_bringup,
             g->fw_loaded ? 1U : 0U, g->bar2_block_reg, g->hwmon_registered ? 1U : 0U,
             g->fb_ready ? 1U : 0U, g->acr_done ? 1U : 0U, g->gr_ready ? 1U : 0U);
    return 0;

fail_bringup:
    platform_set_drvdata(pdev, NULL);
    nv_rs_platform_teardown_interfaces(g);
fail_power:
    nv_rs_platform_quiesce(g);
fail_alloc:
    kref_put(&g->refcount, nv_rs_platform_free);
    return err;
}

#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 11, 0)
static void nv_rs_platform_remove(struct platform_device *pdev)
#else
static int nv_rs_platform_remove(struct platform_device *pdev)
#endif
{
    struct nv_rs_platform_gpu *g = platform_get_drvdata(pdev);

    if (g) {
        mutex_lock(&g->access);
        WRITE_ONCE(g->removed, true);
        mutex_unlock(&g->access);
        platform_set_drvdata(pdev, NULL);
        nv_rs_platform_teardown_interfaces(g);
        nv_rs_platform_quiesce(g);
        kref_put(&g->refcount, nv_rs_platform_free);
    }
#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 11, 0)
    return 0;
#endif
}

static const struct of_device_id nv_rs_platform_of_match[] = {
    { .compatible = "nvidia,gv11b" },
    { /* sentinel */ }
};
/* No MODULE_DEVICE_TABLE(of, ...): opt-in only (tegra_gv11b=1), never competes with nvgpu. */

static struct platform_driver nv_rs_platform_driver = {
    .probe = nv_rs_platform_probe,
    .remove = nv_rs_platform_remove,
    .driver = {
        .name = "nvidia_rs_gv11b",
        .of_match_table = nv_rs_platform_of_match,
    },
};

int nv_rs_platform_driver_register(void)
{
    int err;

    if (!tegra_gv11b)
        return 0;
    if (tegra_gv11b_bringup > NV_RS_GV11B_BRINGUP_MAX) {
        pr_err("nvidia_rs: invalid tegra_gv11b_bringup=%u (max %u)\n",
               tegra_gv11b_bringup, NV_RS_GV11B_BRINGUP_MAX);
        return -EINVAL;
    }

    err = platform_driver_register(&nv_rs_platform_driver);
    if (!err)
        platform_driver_registered = true;
    return err;
}

void nv_rs_platform_driver_unregister(void)
{
    struct nv_rs_retained_inst *e;
    struct nv_rs_genpd_watch *w;
    struct nv_rs_genpd_watch *pinned_head = NULL;

    if (platform_driver_registered) {
        platform_driver_unregister(&nv_rs_platform_driver);
        platform_driver_registered = false;
    }
    mutex_lock(&nv_rs_genpd_watch_lock);
    while ((w = nv_rs_genpd_watches) != NULL) {
        struct device *drop_dev = NULL;
        bool drop_mod = false;
        bool detached;

        nv_rs_genpd_watches = w->next;
        w->next = NULL;
        w->exiting = true;
        detached = nv_rs_platform_genpd_watch_teardown_locked(w);
        if (detached) {
            drop_dev = w->dev;
            w->dev = NULL;
            drop_mod = w->module_ref;
            w->module_ref = false;
        }
        mutex_unlock(&nv_rs_genpd_watch_lock);
        if (drop_dev)
            put_device(drop_dev);
        cancel_delayed_work_sync(&w->reclaim_work);
        if (drop_mod)
            module_put(THIS_MODULE);
        if (detached) {
            kfree(w);
        } else {
            w->next = pinned_head;
            pinned_head = w;
        }
        mutex_lock(&nv_rs_genpd_watch_lock);
    }
    nv_rs_genpd_watches = pinned_head;
    mutex_unlock(&nv_rs_genpd_watch_lock);

    nv_rs_platform_reclaim_retained_for(NULL, false);
    /*
     * Module exit cannot be refused, and blocks retained earlier hold a module reference, so what is
     * left was retained by this unregister with no confirmed stop: keep each block pinned with its
     * device reference so DMA can never target freed memory, and drop only the bookkeeping.
     */
    mutex_lock(&nv_rs_retained_lock);
    while ((e = nv_rs_retained_head) != NULL) {
        nv_rs_retained_head = e->next;
        dev_warn(e->dev, "nvidia_rs: leaving GV11B %s pinned at unload (DMA stop unconfirmed)\n",
                 e->require_reset ? "bring-up DMA buffer" : "BAR2 instance block");
        kfree(e);
    }
    mutex_unlock(&nv_rs_retained_lock);
}
