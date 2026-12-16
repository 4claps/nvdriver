// SPDX-License-Identifier: MIT
/*
 * Native Linux dma-buf + P2PDMA export over GPU BAR1/VRAM bus addresses.
 *
 * Single- and multi-extent RM video memory exports (including batched
 * NV_ESC_EXPORT_TO_DMABUF_FD calls for >128 VMM chunks), contiguous physical
 * range coalescing, >1 GiB scatterlist segmentation, optional write-combined
 * CPU mmap, and revocation when the GPU goes away. Importers must be
 * peer-to-peer capable and revocable (dma_buf_attach_revocable()), e.g. the
 * NVMe dma-buf I/O path of io_uring.
 */
#include <linux/atomic.h>
#include <linux/dma-buf.h>
#include <linux/dma-mapping.h>
#include <linux/dma-resv.h>
#include <linux/err.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/list.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/scatterlist.h>
#include <linux/slab.h>
#include <linux/version.h>
#include <linux/vmalloc.h>
#include <linux/wait.h>
#include <linux/workqueue.h>
#include "dmabuf_p2p.h"
#include "pci_adapter.h"

#if defined(NV_RS_HAVE_MODULE_IMPORT_NS_STR) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 13, 0)
MODULE_IMPORT_NS("DMA_BUF");
#elif LINUX_VERSION_CODE >= KERNEL_VERSION(5, 16, 0) || defined(RHEL_RELEASE_CODE)
MODULE_IMPORT_NS(DMA_BUF);
#endif

/* Keep each sg_dma_len well under U32_MAX and strictly PAGE_SIZE-aligned. */
#define NV_RS_DMABUF_MAX_SEG_SIZE (1ULL << 30)

struct nv_rs_dmabuf_priv {
    struct list_head list;
    struct mutex lock;
    struct dma_buf *dmabuf;
    struct pci_dev *pdev;
    u64 owner;
    u32 h_client;
    u32 gpu_id;
    u32 total_objects;
    u32 filled_objects;
    u64 total_size;
    u64 filled_size;
    bool allow_mmap;
    bool revoked;
    /* live importer mappings (map_dma_buf not yet unmapped); a revoke waits for 0 */
    u32 mapped;
    wait_queue_head_t unmap_wq;
    /* the BAR1 pieces, in dma-buf offset order (an object may have several) */
    struct nv_rs_dmabuf_extent *extents;
    u32 num_extents;
    u32 cap_extents;
    /* one pin per filled object (NULL for the raw BAR1 export); dropped on release, or by
     * the GPU-removal revoke (pins_dropped) */
    struct nv_rs_dmabuf_pin *pins;
    u32 cap_pins;
    bool pins_dropped;
    /* the GPU-removal revoke has invalidated the importers (used by the revoker only) */
    bool revoke_invalidated;
};

static DEFINE_MUTEX(nv_rs_dmabuf_list_lock);
static LIST_HEAD(nv_rs_dmabuf_list);
/* struct nv_rs_dmabuf_removal entries, under nv_rs_dmabuf_list_lock */
static LIST_HEAD(nv_rs_dmabuf_removals);
static atomic_t nv_rs_dmabuf_live_count = ATOMIC_INIT(0);
/* Bumped, under nv_rs_dmabuf_list_lock, by each release once it has left nv_rs_dmabuf_list. */
static atomic_t nv_rs_dmabuf_release_seq = ATOMIC_INIT(0);
static DECLARE_WAIT_QUEUE_HEAD(nv_rs_dmabuf_release_wq);

/* Opt-in load-time flag permitting verified drain-on-notify unpinned dynamic peer2peer
 * importers (amdgpu, mlx5_core ODP RDMA, nvme) when dma_buf_attach_revocable() is unavailable
 * or not set. Kept off by default so strict bounded-time revoke semantics remain the default
 * on GPU removal. */
static bool dmabuf_p2p_dynamic;
module_param(dmabuf_p2p_dynamic, bool, 0444);
MODULE_PARM_DESC(dmabuf_p2p_dynamic,
                 "Allow verified drain-on-notify unpinned dynamic peer2peer dma-buf importers (amdgpu/mlx5_core/nvme) without dma_buf_attach_revocable (default: 0)");

static inline void nv_rs_dmabuf_invalidate(struct dma_buf *dmabuf)
{
#ifdef NV_RS_HAVE_DMABUF_INVALIDATE_MAPPINGS
    dma_buf_invalidate_mappings(dmabuf);
#else
    dma_buf_move_notify(dmabuf);
#endif
}

static inline bool nv_rs_dmabuf_try_get(struct dma_buf *dmabuf)
{
    if (!dmabuf || !dmabuf->file)
        return false;
#ifdef NV_RS_HAVE_GET_FILE_ACTIVE
    return get_file_active(&dmabuf->file) != NULL;
#else
    return atomic_long_inc_not_zero(&dmabuf->file->f_count) != 0;
#endif
}

static bool nv_rs_dmabuf_importer_drains_on_notify(struct dma_buf_attachment *attachment)
{
    const char *drv_name;

    if (!attachment->dev || !attachment->dev->driver || !attachment->dev->driver->name)
        return false;
    drv_name = attachment->dev->driver->name;
    /* Only admit unpinned dynamic importers verified to call dma_buf_unmap_attachment()
     * from move_notify/invalidate_mappings so nv_rs_dmabuf_wait_idle() drains in bounded
     * time on GPU removal:
     * - amdgpu: amdgpu_dma_buf_move_notify -> ttm_bo_validate({}) -> amdgpu_ttm_backend_unbind
     * - mlx5_core (mlx5_ib ODP): mlx5_ib_dmabuf_invalidate_cb -> ib_umem_dmabuf_unmap_pages
     *   (pinned ib_umem_dmabuf_attach_pinned_ops is rejected in nv_rs_dmabuf_pin())
     * - nvme: drains I/O and unmaps synchronously on invalidation
     * Intel xe's Linux <= 6.12 move_notify evicts to XE_PL_SYSTEM without unmapping the
     * exporter scatterlist, so xe and other unverified drivers require
     * dma_buf_attach_revocable(). */
    return strcmp(drv_name, "amdgpu") == 0 ||
           strcmp(drv_name, "mlx5_core") == 0 ||
           strcmp(drv_name, "nvme") == 0;
}

static bool nv_rs_dmabuf_attach_allowed(struct dma_buf_attachment *attachment)
{
#if defined(NV_RS_HAVE_DMABUF_ATTACH_REVOCABLE)
    if (dma_buf_attach_revocable(attachment))
        return true;
#endif
    if (!dmabuf_p2p_dynamic || !attachment->importer_ops)
        return false;
#if defined(NV_RS_HAVE_DMABUF_INVALIDATE_MAPPINGS)
    if (!attachment->importer_ops->invalidate_mappings)
        return false;
#else
    if (!attachment->importer_ops->move_notify)
        return false;
#endif
    return nv_rs_dmabuf_importer_drains_on_notify(attachment);
}

static int nv_rs_dmabuf_attach(struct dma_buf *dmabuf,
                               struct dma_buf_attachment *attachment)
{
    struct nv_rs_dmabuf_priv *priv = dmabuf->priv;
    bool revoked;

    if (!attachment || !attachment->dev || !priv)
        return -EINVAL;
    /* The scatterlist carries BAR1 bus addresses with no struct page: only importers that
     * declared they handle peer-to-peer memory (importer_ops->allow_peer2peer) may map it. */
    if (!attachment->peer2peer)
        return -EOPNOTSUPP;
    /* The GPU can go away under the importer (revoke): by default only revocable importers
     * (dma_buf_attach_revocable()) may attach. With dmabuf_p2p_dynamic=1, verified
     * drain-on-notify dynamic importers (amdgpu, mlx5_core ODP RDMA, nvme) may also attach
     * for cross-vendor PCIe P2P and are drained via nv_rs_dmabuf_invalidate() on GPU removal. */
    if (!nv_rs_dmabuf_attach_allowed(attachment))
        return -EOPNOTSUPP;

    mutex_lock(&priv->lock);
    revoked = priv->revoked;
    mutex_unlock(&priv->lock);
    return revoked ? -ENODEV : 0;
}

static void nv_rs_dmabuf_detach(struct dma_buf *dmabuf,
                                struct dma_buf_attachment *attachment)
{
    (void)dmabuf;
    (void)attachment;
}

static unsigned int nv_rs_dmabuf_count_segments_locked(const struct nv_rs_dmabuf_priv *priv)
{
    unsigned int segs = 0;
    u32 i = 0;

    while (i < priv->num_extents) {
        phys_addr_t run_phys = priv->extents[i].bar1_phys;
        u64 run_len = priv->extents[i].size;

        i++;
        while (i < priv->num_extents &&
               priv->extents[i].bar1_phys == run_phys + (phys_addr_t)run_len) {
            run_len += priv->extents[i].size;
            i++;
        }
        segs += (unsigned int)DIV_ROUND_UP_ULL(run_len, NV_RS_DMABUF_MAX_SEG_SIZE);
    }
    return segs;
}

static struct sg_table *nv_rs_dmabuf_map(struct dma_buf_attachment *attachment,
                                         enum dma_data_direction dir)
{
    struct nv_rs_dmabuf_priv *priv = attachment ? attachment->dmabuf->priv : NULL;
    struct sg_table *sgt = NULL;
    struct scatterlist *sg;
    unsigned int n_segs, mapped = 0;
    u32 i = 0;
    int err;

    if (!priv || !priv->pdev || !pci_device_is_present(priv->pdev))
        return ERR_PTR(-ENODEV);

    mutex_lock(&priv->lock);
    if (priv->revoked) {
        mutex_unlock(&priv->lock);
        return ERR_PTR(-ENODEV);
    }
    if (priv->total_objects == 0 ||
        priv->filled_objects != priv->total_objects ||
        priv->filled_size != priv->total_size) {
        mutex_unlock(&priv->lock);
        return ERR_PTR(-EINVAL);
    }

    n_segs = nv_rs_dmabuf_count_segments_locked(priv);
    if (n_segs == 0) {
        mutex_unlock(&priv->lock);
        return ERR_PTR(-EINVAL);
    }

    sgt = kzalloc(sizeof(*sgt), GFP_KERNEL);
    if (!sgt) {
        mutex_unlock(&priv->lock);
        return ERR_PTR(-ENOMEM);
    }

    err = sg_alloc_table(sgt, n_segs, GFP_KERNEL);
    if (err) {
        kfree(sgt);
        mutex_unlock(&priv->lock);
        return ERR_PTR(err);
    }

    sg = sgt->sgl;
    while (i < priv->num_extents) {
        phys_addr_t run_phys = priv->extents[i].bar1_phys;
        u64 run_len = priv->extents[i].size;

        i++;
        while (i < priv->num_extents &&
               priv->extents[i].bar1_phys == run_phys + (phys_addr_t)run_len) {
            run_len += priv->extents[i].size;
            i++;
        }

        while (run_len > 0) {
            u64 chunk = min_t(u64, run_len, NV_RS_DMABUF_MAX_SEG_SIZE);
            dma_addr_t dma_addr = dma_map_resource(attachment->dev, run_phys,
                                                   chunk, dir,
                                                   DMA_ATTR_SKIP_CPU_SYNC);
            if (dma_mapping_error(attachment->dev, dma_addr)) {
                struct scatterlist *u_sg;
                unsigned int j;

                for_each_sg(sgt->sgl, u_sg, mapped, j) {
                    dma_unmap_resource(attachment->dev, sg_dma_address(u_sg),
                                       sg_dma_len(u_sg), dir,
                                       DMA_ATTR_SKIP_CPU_SYNC);
                }
                sg_free_table(sgt);
                kfree(sgt);
                mutex_unlock(&priv->lock);
                return ERR_PTR(-EIO);
            }

            sg_assign_page(sg, NULL);
            sg->offset = 0;
            sg->length = 0;
            sg_dma_address(sg) = dma_addr;
            sg_dma_len(sg) = (unsigned int)chunk;
            mapped++;
            sg = sg_next(sg);

            run_phys += (phys_addr_t)chunk;
            run_len -= chunk;
        }
    }

    sgt->nents = mapped;
    WRITE_ONCE(priv->mapped, priv->mapped + 1);
    mutex_unlock(&priv->lock);
    return sgt;
}

static void nv_rs_dmabuf_unmap(struct dma_buf_attachment *attachment,
                               struct sg_table *sgt,
                               enum dma_data_direction dir)
{
    struct nv_rs_dmabuf_priv *priv = attachment ? attachment->dmabuf->priv : NULL;
    struct scatterlist *sg;
    unsigned int i;

    if (!attachment || !sgt || !sgt->sgl)
        return;

    for_each_sgtable_dma_sg(sgt, sg, i) {
        dma_unmap_resource(attachment->dev, sg_dma_address(sg),
                           sg_dma_len(sg), dir, DMA_ATTR_SKIP_CPU_SYNC);
    }
    sg_free_table(sgt);
    kfree(sgt);

    if (priv) {
        mutex_lock(&priv->lock);
        if (priv->mapped) {
            WRITE_ONCE(priv->mapped, priv->mapped - 1);
            if (!priv->mapped)
                wake_up_all(&priv->unmap_wq);
        }
        mutex_unlock(&priv->lock);
    }
}

/* CPU mappings are filled in at fault time, not at mmap time: the kernel links a new VMA into
 * the file's i_mmap only after .mmap returns, so a revoke racing an mmap could not zap pages
 * inserted by .mmap itself (unmap_mapping_range would not see the VMA yet). A fault always
 * comes after the link, and it checks `revoked` under priv->lock, which the revoke sets before
 * it zaps: every page is either zapped or never inserted. */
static vm_fault_t nv_rs_dmabuf_vm_fault(struct vm_fault *vmf)
{
    struct vm_area_struct *vma = vmf->vma;
    struct nv_rs_dmabuf_priv *priv = vma->vm_private_data;
    u64 off = (u64)vmf->pgoff << PAGE_SHIFT, cursor = 0;
    vm_fault_t ret = VM_FAULT_SIGBUS;
    u32 i;

    if (!priv)
        return VM_FAULT_SIGBUS;
    mutex_lock(&priv->lock);
    if (!priv->revoked && off < priv->total_size) {
        for (i = 0; i < priv->num_extents; i++) {
            u64 len = priv->extents[i].size;

            if (off < cursor + len) {
                phys_addr_t phys = priv->extents[i].bar1_phys + (phys_addr_t)(off - cursor);

                ret = vmf_insert_pfn(vma, vmf->address, phys >> PAGE_SHIFT);
                break;
            }
            cursor += len;
        }
    }
    mutex_unlock(&priv->lock);
    return ret;
}

static const struct vm_operations_struct nv_rs_dmabuf_vm_ops = {
    .fault = nv_rs_dmabuf_vm_fault,
};

static int nv_rs_dmabuf_mmap(struct dma_buf *dmabuf, struct vm_area_struct *vma)
{
    struct nv_rs_dmabuf_priv *priv = dmabuf->priv;
    u64 req_off, req_len;
    int ret = 0;

    if (!priv)
        return -EINVAL;

    mutex_lock(&priv->lock);
    if (!priv->allow_mmap) {
        ret = -EPERM;
        goto out_unlock;
    }
    if (priv->revoked) {
        ret = -ENODEV;
        goto out_unlock;
    }
    if (priv->filled_objects != priv->total_objects ||
        priv->filled_size != priv->total_size) {
        ret = -EINVAL;
        goto out_unlock;
    }

    /* Shared mappings only: a private one may be COW (VM_MAYWRITE without VM_SHARED, the fd is
     * O_RDWR), and vmf_insert_pfn() BUG()s on a COW VM_PFNMAP mapping. */
    if (!(vma->vm_flags & VM_SHARED)) {
        ret = -EINVAL;
        goto out_unlock;
    }
    req_off = (u64)vma->vm_pgoff << PAGE_SHIFT;
    req_len = (u64)(vma->vm_end - vma->vm_start);
    if (req_len == 0 || req_off >= priv->total_size || req_len > priv->total_size - req_off) {
        ret = -EINVAL;
        goto out_unlock;
    }

    vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
#if defined(NV_RS_HAVE_VMA_FLAGS_SET_WORD)
    vma_flags_set_word(&vma->flags, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP);
#elif defined(NV_RS_HAVE_VM_FLAGS_SET) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 3, 0)
    vm_flags_set(vma, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP);
#else
    vma->vm_flags |= VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP;
#endif
    vma->vm_ops = &nv_rs_dmabuf_vm_ops;
    vma->vm_private_data = priv;

out_unlock:
    mutex_unlock(&priv->lock);
    return ret;
}

static void nv_rs_dmabuf_free_priv(struct nv_rs_dmabuf_priv *priv)
{
    pci_dev_put(priv->pdev);
    kvfree(priv->pins);
    kvfree(priv->extents);
    mutex_destroy(&priv->lock);
    kfree(priv);
}

/* Released dma-bufs whose pins are still held wait here (on their `list`) for the work item to
 * drop the pins under nv_rs_rmapi_lock: a dma-buf can be released with that lock held (the last
 * reference may be the one a revoke or an append took). */
static LIST_HEAD(nv_rs_dmabuf_unpin_list);
static DEFINE_SPINLOCK(nv_rs_dmabuf_unpin_lock);

static void nv_rs_dmabuf_unpin_work_fn(struct work_struct *work)
{
    for (;;) {
        struct nv_rs_dmabuf_priv *priv;

        spin_lock(&nv_rs_dmabuf_unpin_lock);
        priv = list_first_entry_or_null(&nv_rs_dmabuf_unpin_list, struct nv_rs_dmabuf_priv, list);
        if (priv)
            list_del_init(&priv->list);
        spin_unlock(&nv_rs_dmabuf_unpin_lock);
        if (!priv)
            break;
        nv_rs_dmabuf_unpin_pins(priv->pins, priv->filled_objects);
        nv_rs_dmabuf_free_priv(priv);
    }
}
static DECLARE_WORK(nv_rs_dmabuf_unpin_work, nv_rs_dmabuf_unpin_work_fn);

void nv_rs_dmabuf_flush_unpins(void)
{
    flush_work(&nv_rs_dmabuf_unpin_work);
}

static void nv_rs_dmabuf_release(struct dma_buf *dmabuf)
{
    struct nv_rs_dmabuf_priv *priv = dmabuf->priv;

    if (!priv)
        return;

    /* Leaving the list and queuing the unpin happen in one hold of the list lock: a GPU-removal
     * revoke that finds the dma-buf gone from the list then finds its pins queued, and flushes
     * them before the GPU leaves the RM. */
    mutex_lock(&nv_rs_dmabuf_list_lock);
    if (!list_empty(&priv->list))
        list_del_init(&priv->list);
    atomic_dec(&nv_rs_dmabuf_live_count);
    if (priv->pins && priv->filled_objects && !priv->pins_dropped) {
        spin_lock(&nv_rs_dmabuf_unpin_lock);
        list_add_tail(&priv->list, &nv_rs_dmabuf_unpin_list);
        spin_unlock(&nv_rs_dmabuf_unpin_lock);
        schedule_work(&nv_rs_dmabuf_unpin_work);
        priv = NULL;
    }
    atomic_inc(&nv_rs_dmabuf_release_seq);
    mutex_unlock(&nv_rs_dmabuf_list_lock);
    wake_up_all(&nv_rs_dmabuf_release_wq);
    if (priv)
        nv_rs_dmabuf_free_priv(priv);
}

/* pin/unpin make this a dynamic exporter. Before 6.16 ("dma-buf: stop mapping sg_tables on
 * attach") a static exporter with a dynamic importer gets its mapping cached at attach time, and
 * the importer's unmap of the cached table never reaches unmap_dma_buf: `mapped` would stay up
 * until detach and a revoke would wait for it. BAR1 memory never moves, so a pin has nothing to
 * hold in place — however, non-revocable pinned importers (such as ib_umem_dmabuf_attach_pinned_ops
 * with a warning-only move_notify, or kernels without CONFIG_DMABUF_MOVE_NOTIFY) cannot drain
 * their mappings on revoke. Only allow pin() when dma_buf_attach_revocable() guarantees bounded
 * revocation; verified drain-on-notify unpinned dynamic peer2peer importers (amdgpu,
 * mlx5_core ODP RDMA, nvme) do not call pin() and remain admitted when dmabuf_p2p_dynamic=1. */
static int nv_rs_dmabuf_pin(struct dma_buf_attachment *attachment)
{
#if defined(NV_RS_HAVE_DMABUF_ATTACH_REVOCABLE)
    if (dma_buf_attach_revocable(attachment))
        return 0;
#endif
    return -EOPNOTSUPP;
}

static void nv_rs_dmabuf_unpin(struct dma_buf_attachment *attachment)
{
}

static const struct dma_buf_ops nv_rs_dmabuf_ops = {
    .attach = nv_rs_dmabuf_attach,
    .pin = nv_rs_dmabuf_pin,
    .unpin = nv_rs_dmabuf_unpin,
    .detach = nv_rs_dmabuf_detach,
    .map_dma_buf = nv_rs_dmabuf_map,
    .unmap_dma_buf = nv_rs_dmabuf_unmap,
    .mmap = nv_rs_dmabuf_mmap,
    .release = nv_rs_dmabuf_release,
};

/* Validate a batch of extents against the bytes the dma-buf still has room for; returns its size
 * or 0 when it does not fit. */
static u64 nv_rs_dmabuf_batch_size(const struct nv_rs_dmabuf_extent *extents, u32 num_extents,
                                   u64 room)
{
    u64 batch = 0;
    u32 i;

    for (i = 0; i < num_extents; i++) {
        if (extents[i].size == 0 || (extents[i].size & (PAGE_SIZE - 1)) ||
            (extents[i].bar1_phys & (PAGE_SIZE - 1)) || extents[i].size > room - batch)
            return 0;
        batch += extents[i].size;
    }
    return batch;
}

/* Make room for `more` extents after the filled ones. */
static int nv_rs_dmabuf_reserve_extents(struct nv_rs_dmabuf_priv *priv, u32 more)
{
    struct nv_rs_dmabuf_extent *grown;
    u32 cap;

    /* the whole dma-buf, not only one call's batch: appends would otherwise grow it unbounded */
    if (more > NV_RS_DMABUF_MAX_EXTENTS - priv->num_extents)
        return -EINVAL;
    if (priv->num_extents + more <= priv->cap_extents)
        return 0;
    cap = min_t(u32, max_t(u32, priv->num_extents + more, priv->cap_extents * 2),
                NV_RS_DMABUF_MAX_EXTENTS);
    grown = kvmalloc_array(cap, sizeof(*grown), GFP_KERNEL_ACCOUNT);
    if (!grown)
        return -ENOMEM;
    if (priv->num_extents)
        memcpy(grown, priv->extents, (size_t)priv->num_extents * sizeof(*grown));
    kvfree(priv->extents);
    priv->extents = grown;
    priv->cap_extents = cap;
    return 0;
}

/* Room for `more` pins after the filled ones. The array grows with the objects actually
 * appended, not to the declared total up front: an export left incomplete holds only what it
 * was given. Charged to the caller's memory cgroup, as the extents are. */
static int nv_rs_dmabuf_reserve_pins(struct nv_rs_dmabuf_priv *priv, u32 more)
{
    struct nv_rs_dmabuf_pin *grown;
    u32 cap;

    if (more > priv->total_objects - priv->filled_objects)
        return -EINVAL;
    if (priv->filled_objects + more <= priv->cap_pins)
        return 0;
    cap = min_t(u32, max_t(u32, priv->filled_objects + more, priv->cap_pins * 2),
                priv->total_objects);
    grown = kvmalloc_array(cap, sizeof(*grown), GFP_KERNEL_ACCOUNT);
    if (!grown)
        return -ENOMEM;
    if (priv->filled_objects)
        memcpy(grown, priv->pins, (size_t)priv->filled_objects * sizeof(*grown));
    kvfree(priv->pins);
    priv->pins = grown;
    priv->cap_pins = cap;
    return 0;
}

/* pins == NULL is the raw BAR1 export (no RM memory, one object). */
static bool nv_rs_dmabuf_removing_locked(struct pci_dev *pdev)
{
    struct nv_rs_dmabuf_removal *r;

    lockdep_assert_held(&nv_rs_dmabuf_list_lock);
    list_for_each_entry(r, &nv_rs_dmabuf_removals, list) {
        if (r->pdev == pdev)
            return true;
    }
    return false;
}

static struct dma_buf *nv_rs_dmabuf_create_internal(
    struct pci_dev *pdev,
    u64 owner,
    u32 h_client,
    u32 gpu_id,
    u32 total_objects,
    u64 total_size,
    bool allow_mmap,
    const struct nv_rs_dmabuf_extent *extents,
    u32 num_extents,
    const struct nv_rs_dmabuf_pin *pins,
    u32 num_pins)
{
    DEFINE_DMA_BUF_EXPORT_INFO(exp_info);
    struct nv_rs_dmabuf_priv *priv;
    struct dma_buf *dmabuf;
    u64 batch_size;

    if (!pins)
        num_pins = total_objects;
    if (!pdev || !extents || total_objects == 0 ||
        total_objects > NV_RS_DMABUF_MAX_OBJECTS ||
        num_extents == 0 || num_pins == 0 || num_pins > total_objects ||
        total_size == 0 || (total_size & (PAGE_SIZE - 1)))
        return ERR_PTR(-EINVAL);

    batch_size = nv_rs_dmabuf_batch_size(extents, num_extents, total_size);
    if (batch_size == 0 || (num_pins == total_objects && batch_size != total_size))
        return ERR_PTR(-EINVAL);

    priv = kzalloc(sizeof(*priv), GFP_KERNEL_ACCOUNT);
    if (!priv)
        return ERR_PTR(-ENOMEM);
    INIT_LIST_HEAD(&priv->list);
    mutex_init(&priv->lock);
    init_waitqueue_head(&priv->unmap_wq);
    if (nv_rs_dmabuf_reserve_extents(priv, num_extents))
        goto err_free;
    if (pins) {
        priv->total_objects = total_objects;
        if (nv_rs_dmabuf_reserve_pins(priv, num_pins))
            goto err_free;
        memcpy(priv->pins, pins, (size_t)num_pins * sizeof(*pins));
    }

    priv->pdev = pci_dev_get(pdev);
    priv->owner = owner;
    priv->h_client = h_client;
    priv->gpu_id = gpu_id;
    priv->total_objects = total_objects;
    priv->filled_objects = num_pins;
    priv->total_size = total_size;
    priv->filled_size = batch_size;
    priv->allow_mmap = allow_mmap;
    memcpy(priv->extents, extents, (size_t)num_extents * sizeof(*extents));
    priv->num_extents = num_extents;

    exp_info.ops = &nv_rs_dmabuf_ops;
    exp_info.size = total_size;
    exp_info.flags = O_RDWR | O_CLOEXEC;
    exp_info.priv = priv;

    /* Held from the removal check to the list insertion: a removal of this device either is
     * already registered (refused here) or registers later and finds the dma-buf listed. */
    mutex_lock(&nv_rs_dmabuf_list_lock);
    if (nv_rs_dmabuf_removing_locked(pdev)) {
        mutex_unlock(&nv_rs_dmabuf_list_lock);
        /* the pins go back to the caller */
        nv_rs_dmabuf_free_priv(priv);
        return ERR_PTR(-ENODEV);
    }
    dmabuf = dma_buf_export(&exp_info);
    if (IS_ERR(dmabuf)) {
        mutex_unlock(&nv_rs_dmabuf_list_lock);
        nv_rs_dmabuf_free_priv(priv);
        return dmabuf;
    }

    priv->dmabuf = dmabuf;
    atomic_inc(&nv_rs_dmabuf_live_count);
    list_add_tail(&priv->list, &nv_rs_dmabuf_list);
    mutex_unlock(&nv_rs_dmabuf_list_lock);
    return dmabuf;

err_free:
    kvfree(priv->pins);
    kvfree(priv->extents);
    mutex_destroy(&priv->lock);
    kfree(priv);
    return ERR_PTR(-ENOMEM);
}

struct dma_buf *nv_rs_dmabuf_export_create(struct pci_dev *pdev,
                                           u64 owner,
                                           u32 h_client,
                                           u32 gpu_id,
                                           u32 total_objects,
                                           u64 total_size,
                                           bool allow_mmap,
                                           const struct nv_rs_dmabuf_extent *extents,
                                           u32 num_extents,
                                           const struct nv_rs_dmabuf_pin *pins,
                                           u32 num_pins)
{
    if (!pins)
        return ERR_PTR(-EINVAL);
    return nv_rs_dmabuf_create_internal(pdev, owner, h_client, gpu_id, total_objects,
                                        total_size, allow_mmap, extents, num_extents, pins,
                                        num_pins);
}

int nv_rs_dmabuf_reserve_fd(struct nv_rs_dmabuf_pending *pending, struct dma_buf *dmabuf)
{
    int fd = get_unused_fd_flags(O_CLOEXEC);

    if (fd < 0) {
        dma_buf_put(dmabuf);
        return fd;
    }
    pending->dmabuf = dmabuf;
    pending->fd = fd;
    return fd;
}

void nv_rs_dmabuf_publish_fd(struct nv_rs_dmabuf_pending *pending, bool delivered)
{
    if (!pending->dmabuf)
        return;
    if (delivered) {
        fd_install(pending->fd, pending->dmabuf->file);
    } else {
        put_unused_fd(pending->fd);
        dma_buf_put(pending->dmabuf);
    }
    pending->dmabuf = NULL;
}

int nv_rs_dmabuf_export_append_fd(int fd,
                                  u64 owner,
                                  u32 h_client,
                                  u32 gpu_id,
                                  u32 total_objects,
                                  u32 index,
                                  const struct nv_rs_dmabuf_extent *extents,
                                  u32 num_extents,
                                  const struct nv_rs_dmabuf_pin *pins,
                                  u32 num_pins)
{
    struct dma_buf *dmabuf;
    struct nv_rs_dmabuf_priv *priv;
    u64 batch_size;
    int ret = 0;

    if (fd < 0 || !extents || num_extents == 0 || !pins || num_pins == 0)
        return -EINVAL;

    dmabuf = dma_buf_get(fd);
    if (IS_ERR(dmabuf))
        return PTR_ERR(dmabuf);

    if (dmabuf->ops != &nv_rs_dmabuf_ops || !dmabuf->priv) {
        dma_buf_put(dmabuf);
        return -EINVAL;
    }

    priv = dmabuf->priv;
    mutex_lock(&priv->lock);
    if (priv->revoked) {
        ret = -ENODEV;
        goto out_unlock;
    }
    if (!priv->pins || priv->owner != owner || priv->h_client != h_client ||
        priv->gpu_id != gpu_id || priv->total_objects != total_objects ||
        index != priv->filled_objects ||
        num_pins > priv->total_objects - priv->filled_objects) {
        ret = -EINVAL;
        goto out_unlock;
    }

    batch_size = nv_rs_dmabuf_batch_size(extents, num_extents,
                                         priv->total_size - priv->filled_size);
    if (batch_size == 0 ||
        (priv->filled_objects + num_pins == priv->total_objects &&
         priv->filled_size + batch_size != priv->total_size)) {
        ret = -EINVAL;
        goto out_unlock;
    }
    ret = nv_rs_dmabuf_reserve_extents(priv, num_extents);
    if (ret)
        goto out_unlock;
    ret = nv_rs_dmabuf_reserve_pins(priv, num_pins);
    if (ret)
        goto out_unlock;

    memcpy(&priv->extents[priv->num_extents], extents, (size_t)num_extents * sizeof(*extents));
    priv->num_extents += num_extents;
    memcpy(&priv->pins[index], pins, (size_t)num_pins * sizeof(*pins));
    priv->filled_objects += num_pins;
    priv->filled_size += batch_size;

out_unlock:
    mutex_unlock(&priv->lock);
    dma_buf_put(dmabuf);
    return ret;
}

/* dma_buf_invalidate_mappings() returning does not mean the importers stopped (see its
 * kernel-doc): wait until the fences on the reservation object retire, then until every
 * mapping has been unmapped. Only revocable importers can attach, and they unmap in bounded
 * time after the invalidation; the NVMe dma-buf I/O path has already drained its I/O and
 * unmapped when the invalidation returns. Map refuses a revoked buffer, so the count only
 * falls. */
static void nv_rs_dmabuf_wait_idle(struct dma_buf *dmabuf, struct nv_rs_dmabuf_priv *priv)
{
#ifdef NV_RS_HAVE_DMA_RESV_USAGE
    dma_resv_wait_timeout(dmabuf->resv, DMA_RESV_USAGE_BOOKKEEP, false, MAX_SCHEDULE_TIMEOUT);
#else
    dma_resv_wait_timeout(dmabuf->resv, true, false, MAX_SCHEDULE_TIMEOUT);
#endif
    while (!wait_event_timeout(priv->unmap_wq, READ_ONCE(priv->mapped) == 0, 10 * HZ))
        pr_warn("nvidia_rs: dma-buf revoke: still waiting for %u importer mapping(s) to be unmapped\n",
                READ_ONCE(priv->mapped));
}

/* Dma-bufs revoked by nv_rs_dmabuf_revoke_pdev() that still hold pins, each with a reference,
 * until nv_rs_dmabuf_drop_pdev_pins() drops the pins under nv_rs_rmapi_lock. */
static LIST_HEAD(nv_rs_dmabuf_revoked_list);

/* Whether a dma-buf over `pdev` is still on the live list. After the revoke's scan only those
 * whose last reference was already going remain: their release has not reached the list yet. */
static bool nv_rs_dmabuf_pdev_listed(struct pci_dev *pdev, int *seq)
{
    struct nv_rs_dmabuf_priv *priv;
    bool listed = false;

    mutex_lock(&nv_rs_dmabuf_list_lock);
    *seq = atomic_read(&nv_rs_dmabuf_release_seq);
    list_for_each_entry(priv, &nv_rs_dmabuf_list, list) {
        if (priv->pdev == pdev) {
            listed = true;
            break;
        }
    }
    mutex_unlock(&nv_rs_dmabuf_list_lock);
    return listed;
}

/* Revokes every dma-buf over `pdev` in passes, so that one slow importer does not keep the
 * others reading: first mark them all revoked (attach, map and faults refuse from then on) and
 * zap their CPU mappings, then invalidate their importers (those whose reservation object is
 * free first), and only then wait for each to go idle. One that still holds pins goes on the
 * revoked list with its reference. Exports over `pdev` are refused once its removal is
 * registered, so a single scan finds them all; one already being released is waited for until
 * its release has queued its pins, which the caller flushes. */
static void nv_rs_dmabuf_revoke_all(struct pci_dev *pdev)
{
    struct nv_rs_dmabuf_priv *priv, *tmp;
    LIST_HEAD(revoking);
    int seq;

    mutex_lock(&nv_rs_dmabuf_list_lock);
    list_for_each_entry_safe(priv, tmp, &nv_rs_dmabuf_list, list) {
        if (priv->pdev != pdev)
            continue;
        mutex_lock(&priv->lock);
        priv->revoked = true;
        mutex_unlock(&priv->lock);
        /* A dma-buf with no reference left stays listed until its release takes it off. */
        if (nv_rs_dmabuf_try_get(priv->dmabuf))
            list_move_tail(&priv->list, &revoking);
    }
    mutex_unlock(&nv_rs_dmabuf_list_lock);

    /* Zap CPU mappings (bAllowMmap): a later access faults, sees `revoked` and gets SIGBUS
     * instead of reaching a GPU that is gone. This takes no lock an importer holds. */
    list_for_each_entry(priv, &revoking, list) {
        struct dma_buf *dmabuf = priv->dmabuf;

        if (dmabuf->file && dmabuf->file->f_mapping)
            unmap_mapping_range(dmabuf->file->f_mapping, 0, 0, 1);
    }
    /* Invalidate the importers' mappings, first of the dma-bufs whose reservation object is
     * free, so that one an importer holds does not delay the others. */
    list_for_each_entry(priv, &revoking, list) {
        struct dma_buf *dmabuf = priv->dmabuf;

        if (!dma_resv_trylock(dmabuf->resv))
            continue;
        nv_rs_dmabuf_invalidate(dmabuf);
        dma_resv_unlock(dmabuf->resv);
        priv->revoke_invalidated = true;
    }
    list_for_each_entry(priv, &revoking, list) {
        struct dma_buf *dmabuf = priv->dmabuf;

        if (priv->revoke_invalidated)
            continue;
        dma_resv_lock(dmabuf->resv, NULL);
        nv_rs_dmabuf_invalidate(dmabuf);
        dma_resv_unlock(dmabuf->resv);
        priv->revoke_invalidated = true;
    }

    /* The references held keep release away from priv->list until the dma_buf_put below. */
    list_for_each_entry_safe(priv, tmp, &revoking, list) {
        struct dma_buf *dmabuf = priv->dmabuf;

        nv_rs_dmabuf_wait_idle(dmabuf, priv);
        /* Nothing reaches the memory any more: its frames may go with the GPU. */
        mutex_lock(&nv_rs_dmabuf_list_lock);
        list_del_init(&priv->list);
        if (priv->pins && !priv->pins_dropped) {
            list_add_tail(&priv->list, &nv_rs_dmabuf_revoked_list);
            mutex_unlock(&nv_rs_dmabuf_list_lock);
            continue;
        }
        mutex_unlock(&nv_rs_dmabuf_list_lock);
        dma_buf_put(dmabuf);
    }

    while (nv_rs_dmabuf_pdev_listed(pdev, &seq))
        wait_event(nv_rs_dmabuf_release_wq, atomic_read(&nv_rs_dmabuf_release_seq) != seq);
}

void nv_rs_dmabuf_revoke_pdev(struct pci_dev *pdev, struct nv_rs_dmabuf_removal *removal)
{
    removal->pdev = pdev;
    mutex_lock(&nv_rs_dmabuf_list_lock);
    list_add_tail(&removal->list, &nv_rs_dmabuf_removals);
    mutex_unlock(&nv_rs_dmabuf_list_lock);

    if (!atomic_read(&nv_rs_dmabuf_live_count))
        return;
    nv_rs_dmabuf_revoke_all(pdev);
}

void nv_rs_dmabuf_drop_pdev_pins(struct pci_dev *pdev)
{
    struct nv_rs_dmabuf_priv *priv, *tmp;
    LIST_HEAD(drop);

    mutex_lock(&nv_rs_dmabuf_list_lock);
    list_for_each_entry_safe(priv, tmp, &nv_rs_dmabuf_revoked_list, list) {
        if (priv->pdev == pdev)
            list_move_tail(&priv->list, &drop);
    }
    mutex_unlock(&nv_rs_dmabuf_list_lock);

    list_for_each_entry_safe(priv, tmp, &drop, list) {
        list_del_init(&priv->list);
        nv_rs_dmabuf_unpin_pins_locked(priv->pins, priv->filled_objects);
        priv->pins_dropped = true;
        dma_buf_put(priv->dmabuf);
    }
}

void nv_rs_dmabuf_removal_done(struct nv_rs_dmabuf_removal *removal)
{
    mutex_lock(&nv_rs_dmabuf_list_lock);
    list_del(&removal->list);
    mutex_unlock(&nv_rs_dmabuf_list_lock);
}

struct dma_buf *nv_rs_dmabuf_export_bar1(struct pci_dev *pdev,
                                         u64 bar1_offset,
                                         u64 size)
{
    resource_size_t bar1_start, bar1_len;
    struct nv_rs_dmabuf_extent ext;

    if (!pdev || size == 0 || (size & (PAGE_SIZE - 1)) || (bar1_offset & (PAGE_SIZE - 1)))
        return ERR_PTR(-EINVAL);

    bar1_start = pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 1));
    bar1_len = pci_resource_len(pdev, nv_rs_pci_bar_index(pdev, 1));
    if (!bar1_start || bar1_offset >= (u64)bar1_len || size > (u64)bar1_len - bar1_offset)
        return ERR_PTR(-ERANGE);

    ext.bar1_phys = bar1_start + (resource_size_t)bar1_offset;
    ext.size = size;

    return nv_rs_dmabuf_create_internal(pdev, 0, 0, 0, 1, size, false, &ext, 1, NULL, 0);
}
EXPORT_SYMBOL(nv_rs_dmabuf_export_bar1);

int nv_rs_dmabuf_export_bar1_fd(struct pci_dev *pdev,
                                u64 bar1_offset,
                                u64 size)
{
    struct dma_buf *dmabuf;
    int fd;

    dmabuf = nv_rs_dmabuf_export_bar1(pdev, bar1_offset, size);
    if (IS_ERR(dmabuf))
        return PTR_ERR(dmabuf);

    fd = dma_buf_fd(dmabuf, O_RDWR | O_CLOEXEC);
    if (fd < 0)
        dma_buf_put(dmabuf);
    return fd;
}
EXPORT_SYMBOL(nv_rs_dmabuf_export_bar1_fd);

int nv_rs_p2p_get_pages(struct pci_dev *pdev,
                        u64 bar1_offset,
                        u64 length,
                        struct nv_rs_p2p_page_table **page_table)
{
    resource_size_t bar1_start, bar1_len;
    struct nv_rs_p2p_page_table *pt;
    u64 count, i;

    if (!pdev || !page_table || length == 0)
        return -EINVAL;
    if ((bar1_offset & (NV_RS_P2P_PAGE_SIZE_64KB - 1)) ||
        (length & (NV_RS_P2P_PAGE_SIZE_64KB - 1)))
        return -EINVAL;

    bar1_start = pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 1));
    bar1_len = pci_resource_len(pdev, nv_rs_pci_bar_index(pdev, 1));
    if (!bar1_start || bar1_offset >= (u64)bar1_len || length > (u64)bar1_len - bar1_offset)
        return -ERANGE;

    count = length / NV_RS_P2P_PAGE_SIZE_64KB;
    if (count == 0 || count > (1ULL << 20))
        return -EINVAL;

    pt = kzalloc(sizeof(*pt), GFP_KERNEL);
    if (!pt)
        return -ENOMEM;

    pt->pages = kcalloc((size_t)count, sizeof(struct nv_rs_p2p_page *), GFP_KERNEL);
    if (!pt->pages) {
        kfree(pt);
        return -ENOMEM;
    }

    pt->version = 0x00010000u;
    pt->page_size = NV_RS_P2P_PAGE_SIZE_64KB;
    pt->entries = (u32)count;

    for (i = 0; i < count; i++) {
        pt->pages[i] = kzalloc(sizeof(struct nv_rs_p2p_page), GFP_KERNEL);
        if (!pt->pages[i]) {
            pt->entries = (u32)i;
            nv_rs_p2p_free_page_table(pt);
            return -ENOMEM;
        }
        pt->pages[i]->physical_address =
            (u64)bar1_start + bar1_offset + i * NV_RS_P2P_PAGE_SIZE_64KB;
        pt->pages[i]->registers_volatile = 0;
    }

    *page_table = pt;
    return 0;
}
EXPORT_SYMBOL(nv_rs_p2p_get_pages);

int nv_rs_p2p_free_page_table(struct nv_rs_p2p_page_table *page_table)
{
    u32 i;
    if (!page_table)
        return -EINVAL;
    if (page_table->pages) {
        for (i = 0; i < page_table->entries; i++)
            kfree(page_table->pages[i]);
        kfree(page_table->pages);
    }
    kfree(page_table);
    return 0;
}
EXPORT_SYMBOL(nv_rs_p2p_free_page_table);

int nv_rs_p2p_put_pages(struct nv_rs_p2p_page_table *page_table)
{
    return nv_rs_p2p_free_page_table(page_table);
}
EXPORT_SYMBOL(nv_rs_p2p_put_pages);
