// SPDX-License-Identifier: MIT
#ifdef NV_RS_DMA_HOST_FIXTURE
#include "dma_mock.h"
#else
#include <linux/atomic.h>
#include <linux/device.h>
#include <linux/dma-mapping.h>
#include <linux/errno.h>
#include <linux/kernel.h>
#include <linux/mm.h>
#ifdef CONFIG_X86
#include <asm/cacheflush.h>
#endif
#ifndef NV_RS_DMA_HOST_FIXTURE
#include <linux/module.h>
#endif
#include <linux/mutex.h>
#include <linux/overflow.h>
#include <linux/slab.h>
#include "pci_adapter.h"
#endif
#include "dma_adapter.h"
#ifdef CONFIG_X86
#include <asm/cacheflush.h>
#include <asm/processor.h>
#endif
#define NV_RS_DMA_SLOTS 64
#define NV_RS_DMA_MAX_MASK_BITS 64
/*
 * Per-allocation ceiling. No GSP boot request needs one huge coherent buffer: the
 * `kgspCreateRadix3` page tables are a separate 69,632-byte allocation for the
 * 580.178.04 TU10x container and the 30,469,792-byte `.fwimage` is requested page
 * by page, the 4 KiB addresses filling the level-2 PTEs, so the largest single
 * request on that path is one page. The cap is kept as a general upper sanity bound
 * for every caller of this adapter; the real limits remain the device DMA mask and
 * host fragmentation, which can still fail a request with -ENOMEM.
 */
#define NV_RS_DMA_MAX_BYTES (64UL * 1024 * 1024)
/*
 * Explicit retention limit for quarantined contexts (#1038). A context whose PCI
 * lease is released keeps its coherent allocations, because freeing them needs
 * proof that the old firmware can no longer master through the device and that
 * the struct device stays valid through the free; neither proof exists while the
 * function can still reappear. The GA10x path is bounded by its 32-record table
 * and the runtime slots, but that bound is implicit and invisible to the caller.
 *
 * Every PCI-backed context takes one of NV_RS_DMA_MAX_ABANDONED tokens when it is
 * created and returns the token when it closes cleanly; abandoning keeps the
 * token, because the allocations stay. The limit therefore bounds retained sets,
 * not just releases: once all tokens are held, no further PCI context can be
 * created (or booted) until the module is reloaded, and the refusal arrives as
 * -EBUSY from the DMA lease path, before any allocation is made. 160 is sized
 * against the module-wide ownership model: NV_RS_MAX_RUNTIME_OWNERS admits 32
 * devices and a GA10x device holds up to four PCI contexts at once (probe in
 * devinit_bringup, boot_rm, the GSP transport in gsp_bringup, and the SysPool
 * held by ga10x_objects), i.e. 128 for a full house, plus 32 transient bring-up
 * contexts. Any growth of the per-device footprint has to raise this number in
 * the same change. Contexts that
 * are leaked (dropped without close or abandon) and abandonments with no live
 * allocation keep their token too, so the cap fails closed. Per-object contexts
 * (sysmem, method buffers, BAR2 pools) would each take a token once wired, and
 * the number must be revisited before the first such path is reachable.
 */
#define NV_RS_DMA_MAX_ABANDONED 160
static atomic_t nv_rs_dma_abandoned = ATOMIC_INIT(0);
struct nv_rs_dma_slot {
    u64 token, bytes, alignment;
    size_t allocated;
    void *cpu;
    dma_addr_t dma;
    bool mapped;
};
struct nv_rs_dma_context {
    struct device *device;
    struct nv_rs_pci *pci;
    bool pci_abandoned;
    /* This context holds one of the module's quarantine tokens (#1038). */
    bool retention_slot;
    /* Retired context: its token is never returned and it pins the module. */
    bool module_pinned;
    struct mutex lock;
    u64 mask;
    struct nv_rs_dma_slot slots[NV_RS_DMA_SLOTS];
};
static atomic64_t nv_rs_dma_next_token = ATOMIC64_INIT(1);
static u64 allocate_token(void)
{
    s64 old = atomic64_read(&nv_rs_dma_next_token);
    for (;;) {
        s64 previous;
        if (old <= 0 || old == S64_MAX) return 0;
        previous = atomic64_cmpxchg(&nv_rs_dma_next_token, old, old + 1);
        if (previous == old) return (u64)old;
        old = previous;
    }
}
/*
 * A context is owned either through a PCI lease (ctx->pci != NULL: DMA user
 * count plus PCI reference) or, for platform GPUs such as Tegra194 GV11B,
 * through a plain struct device reference (ctx->pci == NULL).
 */
static void context_release_owner(struct device *dev, struct nv_rs_pci *pci)
{
    if (pci) {
        nv_rs_pci_dma_release(pci);
        nv_rs_pci_put(pci);
    } else {
        put_device(dev);
    }
}
static bool context_removed(const struct nv_rs_dma_context *ctx)
{
    return ctx->pci_abandoned || (ctx->pci && nv_rs_pci_is_removed(ctx->pci));
}
/* Consumes the owner reference on failure. */
static int context_init(struct device *dev, struct nv_rs_pci *pci, unsigned int bits,
                        struct nv_rs_dma_context **result)
{
    struct nv_rs_dma_context *ctx;
    u64 mask;
    int error;
    if (!dev || bits == 0 || bits > NV_RS_DMA_MAX_MASK_BITS || !dev->dma_mask) {
        error = -EINVAL;
        goto fail;
    }
    if (pci && nv_rs_pci_is_removed(pci)) {
        error = -ENODEV;
        goto fail;
    }
    mask = DMA_BIT_MASK(bits);
    if (mask > *dev->dma_mask || mask > dev->coherent_dma_mask) {
        error = -ERANGE;
        goto fail;
    }
    ctx = kzalloc(sizeof(*ctx), GFP_KERNEL);
    if (!ctx) {
        error = -ENOMEM;
        goto fail;
    }
    if (pci) {
        if (atomic_inc_return(&nv_rs_dma_abandoned) > NV_RS_DMA_MAX_ABANDONED) {
            atomic_dec(&nv_rs_dma_abandoned);
            kfree(ctx);
            error = -EBUSY;
            goto fail;
        }
        ctx->retention_slot = true;
    }
    ctx->device = dev;
    ctx->pci = pci;
    mutex_init(&ctx->lock);
    ctx->mask = mask;
    *result = ctx;
    return 0;
fail:
    context_release_owner(dev, pci);
    return error;
}
static void context_destroy(struct nv_rs_dma_context *ctx)
{
#ifndef NV_RS_DMA_HOST_FIXTURE
    mutex_destroy(&ctx->lock);
#endif
    if (ctx->retention_slot) {
        ctx->retention_slot = false;
        atomic_dec(&nv_rs_dma_abandoned);
    }
#ifndef NV_RS_DMA_HOST_FIXTURE
    if (ctx->module_pinned)
        module_put(THIS_MODULE);
#endif
    if (!ctx->pci_abandoned)
        context_release_owner(ctx->device, ctx->pci);
    kfree(ctx);
}
int nv_rs_dma_context_create(struct nv_rs_pci *pci, unsigned int bits,
                            struct nv_rs_dma_context **result)
{
    int error;
    BUILD_BUG_ON(sizeof(struct nv_rs_dma_backing) != 40);
    BUILD_BUG_ON(sizeof(struct nv_rs_dma_mapping) != 24);
    if (!result) return -EINVAL;
    *result = NULL;
    if (!pci || !nv_rs_pci_get(pci)) return -ENODEV;
    error = nv_rs_pci_dma_acquire(pci, bits);
    if (error) { nv_rs_pci_put(pci); return error; }
    return context_init(nv_rs_pci_device(pci), pci, bits, result);
}
int nv_rs_dma_context_create_dev(struct device *dev, unsigned int bits,
                                 struct nv_rs_dma_context **result)
{
    if (!result) return -EINVAL;
    *result = NULL;
    if (!dev) return -ENODEV;
    return context_init(get_device(dev), NULL, bits, result);
}
int nv_rs_dma_context_close(struct nv_rs_dma_context *ctx)
{
    unsigned int i;
    if (!ctx) return -EINVAL;
    mutex_lock(&ctx->lock);
    for (i = 0; i < NV_RS_DMA_SLOTS; ++i)
        if (ctx->slots[i].cpu) { mutex_unlock(&ctx->lock); return -EBUSY; }
    mutex_unlock(&ctx->lock);
    context_destroy(ctx);
    return 0;
}
int nv_rs_dma_context_force_close(struct nv_rs_dma_context *ctx, unsigned int *freed)
{
    unsigned int i, count = 0;
    if (!ctx) return -EINVAL;
    mutex_lock(&ctx->lock);
    if (ctx->pci_abandoned) {
        mutex_unlock(&ctx->lock);
        return -ENODEV;
    }
    for (i = 0; i < NV_RS_DMA_SLOTS; ++i) {
        struct nv_rs_dma_slot *s = &ctx->slots[i];
        if (!s->cpu) continue;
        dma_free_coherent(ctx->device, s->allocated, s->cpu, s->dma);
        memset(s, 0, sizeof(*s));
        ++count;
    }
    mutex_unlock(&ctx->lock);
    if (freed) *freed = count;
    context_destroy(ctx);
    return 0;
}
unsigned int nv_rs_dma_context_live(struct nv_rs_dma_context *ctx)
{
    unsigned int i, count = 0;
    if (!ctx) return 0;
    mutex_lock(&ctx->lock);
    for (i = 0; i < NV_RS_DMA_SLOTS; ++i)
        if (ctx->slots[i].cpu) ++count;
    mutex_unlock(&ctx->lock);
    return count;
}
void nv_rs_dma_context_leaked(struct nv_rs_dma_context *ctx)
{
    bool abandoned;
    if (!ctx) return;
    mutex_lock(&ctx->lock);
    abandoned = ctx->pci_abandoned;
    mutex_unlock(&ctx->lock);
    if (abandoned) return;
    dev_warn(ctx->device,
             "nvidia_rs: a DMA context was dropped open with %u allocations; its memory and its device reference are kept\n",
             nv_rs_dma_context_live(ctx));
}
bool nv_rs_dma_retention_available(void)
{
    return atomic_read(&nv_rs_dma_abandoned) < NV_RS_DMA_MAX_ABANDONED;
}
unsigned int nv_rs_dma_retained_count(void)
{
    return (unsigned int)atomic_read(&nv_rs_dma_abandoned);
}
int nv_rs_dma_context_abandon_pci(struct nv_rs_dma_context *ctx)
{
    struct nv_rs_pci *pci;
    unsigned int i, live = 0;
    int quiesce_err;
    if (!ctx) return -EINVAL;
    mutex_lock(&ctx->lock);
    for (i = 0; i < NV_RS_DMA_SLOTS; ++i)
        if (ctx->slots[i].cpu) ++live;
    pci = ctx->pci;
    if (!pci) {
        mutex_unlock(&ctx->lock);
        return 0;
    }
    /* Verify PCIe DMA quiescence (bus master cleared + pending transactions
     * drained) before releasing the PCI lease. If quiescence cannot be
     * verified, fail closed and keep the PCI lease so BAR0 cannot pass to a
     * new owner while the device may still be mastering DMA. */
    quiesce_err = nv_rs_pci_quiesce_retained_dma(pci);
    if (quiesce_err) {
        mutex_unlock(&ctx->lock);
        dev_warn_ratelimited(ctx->device,
                 "nvidia_rs: quarantined DMA context retaining %u allocations; PCIe DMA quiesce failed, keeping PCI lease\n",
                 live);
        return quiesce_err;
    }
    /* The set stays; its token is not returned on close. A release with no live
     * allocation keeps the token too: fail closed rather than over-count down. */
    /* Only a retired set outlives the driver, so only it pins the module:
     * rmmod must fail while the retained memory still exists, instead of
     * dropping it and resetting the accounting on the next load. A healthy
     * context keeps the counter until it closes and releases the token. */
#ifndef NV_RS_DMA_HOST_FIXTURE
    if (try_module_get(THIS_MODULE))
        ctx->module_pinned = true;
    else
        dev_warn_ratelimited(ctx->device,
                 "nvidia_rs: module reference not taken while unloading; retained set is not pinned\n");
#endif
    ctx->retention_slot = false;
    if (atomic_read(&nv_rs_dma_abandoned) == NV_RS_DMA_MAX_ABANDONED)
        dev_warn(ctx->device,
                 "nvidia_rs: all %d quarantine tokens are in use by live or retained contexts; no further device opens this module load\n",
                 NV_RS_DMA_MAX_ABANDONED);
    ctx->pci = NULL;
    ctx->pci_abandoned = true;
    mutex_unlock(&ctx->lock);
    dev_warn(ctx->device,
             "nvidia_rs: quarantined DMA context retaining %u allocations; DMA quiesced, releasing PCI lease\n",
             live);
    nv_rs_pci_dma_release(pci);
    nv_rs_pci_put(pci);
    return 0;
}
static struct nv_rs_dma_slot *lookup(struct nv_rs_dma_context *ctx,
                                     const struct nv_rs_dma_backing *backing)
{
    unsigned int i;
    if (!backing || backing->token == 0 || backing->reserved != 0 || backing->coherent != 1)
        return NULL;
    for (i = 0; i < NV_RS_DMA_SLOTS; ++i) {
        struct nv_rs_dma_slot *s = &ctx->slots[i];
        if (s->cpu && s->token == backing->token &&
            backing->cpu_token == s->token && s->bytes == backing->bytes &&
            s->alignment == backing->alignment)
            return s;
    }
    return NULL;
}
static bool mapping_matches(const struct nv_rs_dma_slot *s,
                             const struct nv_rs_dma_mapping *mapping)
{
    return mapping && mapping->token == s->token && mapping->address == s->dma &&
           mapping->bytes == s->bytes;
}
int nv_rs_dma_allocate(struct nv_rs_dma_context *ctx, u64 bytes, u64 alignment,
                       struct nv_rs_dma_backing *result)
{
    unsigned int i;
    size_t allocated;
    u64 last, token;
    struct nv_rs_dma_slot *s;
    if (!ctx || !result || bytes == 0 || bytes > NV_RS_DMA_MAX_BYTES ||
        alignment < PAGE_SIZE || alignment > NV_RS_DMA_MAX_BYTES ||
        !is_power_of_2(alignment)) return -EINVAL;
    allocated = max_t(size_t, (size_t)bytes, (size_t)alignment);
    mutex_lock(&ctx->lock);
    if (context_removed(ctx)) { mutex_unlock(&ctx->lock); return -ENODEV; }
    token = allocate_token();
    if (!token) { mutex_unlock(&ctx->lock); return -ENOSPC; }
    for (i = 0; i < NV_RS_DMA_SLOTS && ctx->slots[i].cpu; ++i) {}
    if (i == NV_RS_DMA_SLOTS) { mutex_unlock(&ctx->lock); return -ENOSPC; }
    s = &ctx->slots[i];
    s->cpu = dma_alloc_coherent(ctx->device, allocated, &s->dma, GFP_KERNEL);
    if (!s->cpu) { mutex_unlock(&ctx->lock); return -ENOMEM; }
    if (context_removed(ctx)) {
        dma_free_coherent(ctx->device, allocated, s->cpu, s->dma);
        memset(s, 0, sizeof(*s)); mutex_unlock(&ctx->lock); return -ENODEV;
    }
    if (((u64)s->dma & (alignment - 1)) ||
        check_add_overflow((u64)s->dma, bytes - 1, &last) || last > ctx->mask) {
        dma_free_coherent(ctx->device, allocated, s->cpu, s->dma);
        memset(s, 0, sizeof(*s)); mutex_unlock(&ctx->lock); return -ERANGE;
    }
    s->token = token;
    s->bytes = bytes; s->alignment = alignment; s->allocated = allocated; s->mapped = false;
    /* Memory may contain data from earlier allocations; initialize before any
     * caller can publish mappings or DMA descriptors referencing this backing. */
    memset(s->cpu, 0, allocated);
    *result = (struct nv_rs_dma_backing){ .token = s->token, .cpu_token = s->token,
              .bytes = bytes, .alignment = alignment, .coherent = 1 };
    mutex_unlock(&ctx->lock); return 0;
}
int nv_rs_dma_map(struct nv_rs_dma_context *ctx, const struct nv_rs_dma_backing *b,
                  struct nv_rs_dma_mapping *result)
{
    struct nv_rs_dma_slot *s;
    if (!ctx || !result) return -EINVAL;
    mutex_lock(&ctx->lock);
    if (context_removed(ctx)) { mutex_unlock(&ctx->lock); return -ENODEV; }
    s = lookup(ctx, b);
    if (!s || s->mapped) { mutex_unlock(&ctx->lock); return s ? -EBUSY : -EINVAL; }
    /* dma_alloc_coherent already established the actual mapping. */
    dma_wmb(); /* Publish initialized coherent backing before handing out DMA identity. */
    s->mapped = true;
    *result = (struct nv_rs_dma_mapping){.token = s->token, .address = s->dma, .bytes = s->bytes};
    mutex_unlock(&ctx->lock); return 0;
}
#ifdef CONFIG_X86
/*
 * dma_alloc_coherent() returns write-back cacheable memory on x86, where
 * the DMA layer treats the CPU and device views as coherent and its sync
 * operations are no-ops. A device that fetches with PCIe No-Snoop
 * transactions breaks that assumption: it reads DRAM directly and can
 * observe stale bytes the CPU still holds in its caches. The GV100 ACR
 * unload image is such a fetch (its FBIF slot is programmed
 * NONCOHERENT_SYSMEM), and on a cold boot the falcon could execute a stale
 * image whose HS authentication then failed silently (#558). Flush the
 * synced range so a for-device sync really publishes the CPU's writes.
 */
static void nv_rs_dma_flush_for_device(const void *cpu, u64 offset, u64 bytes)
{
    unsigned long line = boot_cpu_data.x86_clflush_size ?
                         boot_cpu_data.x86_clflush_size : 64;
    unsigned long start = (unsigned long)cpu + (unsigned long)offset;
    unsigned long end = start + (unsigned long)bytes;
    unsigned long p;

    if (!cpu || !bytes)
        return;
    /* CLFLUSHOPT is weakly ordered with prior stores; order them before
     * the flush, matching clflush_cache_range(). */
    mb();
    for (p = start & ~(line - 1); p < end; p += line)
        clflushopt((void *)p);
    /* clflushopt is weakly ordered; keep the flush ahead of the caller's
     * doorbell or descriptor publication. */
    mb();
}
#else
static void nv_rs_dma_flush_for_device(const void *cpu, u64 offset, u64 bytes)
{
    (void)cpu;
    (void)offset;
    (void)bytes;
}
#endif

static int sync_range(struct nv_rs_dma_context *ctx, const struct nv_rs_dma_backing *b,
                      const struct nv_rs_dma_mapping *mapping, u64 offset, u64 bytes,
                      bool for_device)
{
    struct nv_rs_dma_slot *s;
    u64 end;
    if (!ctx || bytes == 0 || check_add_overflow(offset, bytes, &end)) return -EINVAL;
    mutex_lock(&ctx->lock); s = lookup(ctx, b);
    if (!s || !s->mapped || !mapping_matches(s, mapping) || end > s->bytes) {
        mutex_unlock(&ctx->lock); return -EINVAL;
    }
    /* Coherent memory needs no streaming DMA sync, but ordering remains explicit.
     * Neither barrier waits for GPU work; caller must retain in-flight pins.
     * On x86 the coherent allocation is write-back cacheable, so a for-device
     * sync must also flush the range for No-Snoop device fetches (#558). */
    if (for_device) {
        nv_rs_dma_flush_for_device(s->cpu, offset, bytes);
        dma_wmb();
    } else {
        dma_rmb();
    }
    mutex_unlock(&ctx->lock); return 0;
}
int nv_rs_dma_sync_device(struct nv_rs_dma_context *c, const struct nv_rs_dma_backing *b,
                          const struct nv_rs_dma_mapping *m, u64 o, u64 n)
{ return sync_range(c, b, m, o, n, true); }
int nv_rs_dma_sync_cpu(struct nv_rs_dma_context *c, const struct nv_rs_dma_backing *b,
                       const struct nv_rs_dma_mapping *m, u64 o, u64 n)
{ return sync_range(c, b, m, o, n, false); }
int nv_rs_dma_unmap(struct nv_rs_dma_context *ctx, const struct nv_rs_dma_backing *b,
                    const struct nv_rs_dma_mapping *mapping)
{
    struct nv_rs_dma_slot *s;
    if (!ctx) return -EINVAL;
    mutex_lock(&ctx->lock);
    if (ctx->pci_abandoned) { mutex_unlock(&ctx->lock); return -ENODEV; }
    s = lookup(ctx, b);
    if (!s || !s->mapped || !mapping_matches(s, mapping)) {
        mutex_unlock(&ctx->lock); return -EINVAL;
    }
    /* Logical unmap only: coherent mapping exists until release. No GPU or IOMMU
     * quiescence is implied. The owner must remove GPU PTEs and drain work first. */
    s->mapped = false;
    mutex_unlock(&ctx->lock); return 0;
}
int nv_rs_dma_release(struct nv_rs_dma_context *ctx, const struct nv_rs_dma_backing *b)
{
    struct nv_rs_dma_slot *s;
    if (!ctx) return -EINVAL;
    mutex_lock(&ctx->lock);
    if (ctx->pci_abandoned) { mutex_unlock(&ctx->lock); return -ENODEV; }
    s = lookup(ctx, b);
    if (!s || s->mapped) { mutex_unlock(&ctx->lock); return s ? -EBUSY : -EINVAL; }
    dma_free_coherent(ctx->device, s->allocated, s->cpu, s->dma);
    memset(s, 0, sizeof(*s)); mutex_unlock(&ctx->lock); return 0;
}

int nv_rs_dma_read(struct nv_rs_dma_context *ctx, const struct nv_rs_dma_backing *b,
                    u64 offset, void *destination, u64 bytes)
{
    struct nv_rs_dma_slot *s;
    u64 end;
    if (!ctx || (!destination && bytes) || check_add_overflow(offset, bytes, &end))
        return -EINVAL;
    mutex_lock(&ctx->lock); s = lookup(ctx, b);
    if (!s || end > s->bytes) { mutex_unlock(&ctx->lock); return -EINVAL; }
    if (bytes) {
        /* Coherent DMA allocations are already mapped non-cacheable/coherent on
         * non-coherent ARM64; only memory barriers are valid (never dma_sync_single_*). */
        dma_rmb();
        memcpy(destination, (char *)s->cpu + offset, (size_t)bytes);
    }
    mutex_unlock(&ctx->lock); return 0;
}
int nv_rs_dma_write(struct nv_rs_dma_context *ctx, const struct nv_rs_dma_backing *b,
                     u64 offset, const void *source, u64 bytes)
{
    struct nv_rs_dma_slot *s;
    u64 end;
    if (!ctx || (!source && bytes) || check_add_overflow(offset, bytes, &end))
        return -EINVAL;
    mutex_lock(&ctx->lock); s = lookup(ctx, b);
    if (!s || end > s->bytes) { mutex_unlock(&ctx->lock); return -EINVAL; }
    if (bytes) {
        memcpy((char *)s->cpu + offset, source, (size_t)bytes);
        dma_wmb();
    }
    mutex_unlock(&ctx->lock); return 0;
}

/* No implicit DMA ordering here: the owner must order valid/payload/GET using
 * sync_cpu/sync_device at the protocol boundaries, not before header reads. */
static int shared_word(struct nv_rs_dma_context *ctx, const struct nv_rs_dma_backing *b,
                       const struct nv_rs_dma_mapping *mapping, u64 offset,
                       u32 *value, bool write)
{
    struct nv_rs_dma_slot *s;
    u64 end;
    if (!ctx || !value || (offset & 3) || check_add_overflow(offset, 4ULL, &end))
        return -EINVAL;
    mutex_lock(&ctx->lock);
    if (context_removed(ctx)) { mutex_unlock(&ctx->lock); return -ENODEV; }
    s = lookup(ctx, b);
    if (!s || !s->mapped || !mapping_matches(s, mapping) || end > s->bytes) {
        mutex_unlock(&ctx->lock); return -EINVAL;
    }
    if (write) WRITE_ONCE(*(u32 *)((char *)s->cpu + offset), *value);
    else *value = READ_ONCE(*(u32 *)((char *)s->cpu + offset));
    mutex_unlock(&ctx->lock); return 0;
}
int nv_rs_dma_read_word(struct nv_rs_dma_context *ctx, const struct nv_rs_dma_backing *b,
                        const struct nv_rs_dma_mapping *m, u64 offset, u32 *value)
{ return shared_word(ctx, b, m, offset, value, false); }
int nv_rs_dma_write_word(struct nv_rs_dma_context *ctx, const struct nv_rs_dma_backing *b,
                         const struct nv_rs_dma_mapping *m, u64 offset, u32 value)
{ return shared_word(ctx, b, m, offset, &value, true); }

int nv_rs_dma_cpu_ptr(struct nv_rs_dma_context *ctx, const struct nv_rs_dma_backing *b,
                      const struct nv_rs_dma_mapping *m, void **cpu_out, u64 *bytes_out)
{
    struct nv_rs_dma_slot *s;
    if (!ctx || !cpu_out || !bytes_out)
        return -EINVAL;
    *cpu_out = NULL;
    *bytes_out = 0;
    mutex_lock(&ctx->lock);
    if (context_removed(ctx)) {
        mutex_unlock(&ctx->lock);
        return -ENODEV;
    }
    s = lookup(ctx, b);
    if (!s || !s->mapped || !mapping_matches(s, m)) {
        mutex_unlock(&ctx->lock);
        return -EINVAL;
    }
    *cpu_out = s->cpu;
    *bytes_out = s->bytes;
    mutex_unlock(&ctx->lock);
    return 0;
}

int nv_rs_dma_flush_sysmem(struct nv_rs_dma_context *ctx, const struct nv_rs_dma_backing *b)
{
    struct nv_rs_dma_slot *s;
    if (!ctx) return -EINVAL;
    mutex_lock(&ctx->lock); s = lookup(ctx, b);
    if (!s || !s->mapped) { mutex_unlock(&ctx->lock); return -EINVAL; }
    /* Exact580 SYSTEM_MEMORY kbusFlushSingle path: full CPU fence. Coherent DMA
     * allocations are already non-cacheable/coherent on ARM64. */
    mb();
    mutex_unlock(&ctx->lock); return 0;
}
