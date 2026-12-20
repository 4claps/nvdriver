/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_PCI_ADAPTER_H
#define NV_RS_PCI_ADAPTER_H
#ifndef NV_RS_PCI_HOST_FIXTURE
#include <linux/types.h>
#endif
struct pci_dev;
struct device;
struct task_struct;
struct nv_rs_pci;
/* Called only by this driver's PCI probe, after Linux has assigned ownership.
 * Does not initialize engines or claim CUDA readiness. */
int nv_rs_pci_open(struct pci_dev *pdev, struct nv_rs_pci **out);
bool nv_rs_pci_get(struct nv_rs_pci *pci);
void nv_rs_pci_put(struct nv_rs_pci *pci);
struct device *nv_rs_pci_device(struct nv_rs_pci *pci);
void *nv_rs_pci_pdev(struct nv_rs_pci *pci);
bool nv_rs_pci_is_removed(struct nv_rs_pci *pci);
bool nv_rs_pci_is_suspended(struct nv_rs_pci *pci);
/* Internal mapping metadata only. Caller retains the PCI lease throughout use;
 * mapped is this driver's kernel mapping, never a userspace-visible address. */
int nv_rs_pci_bar0_info(struct nv_rs_pci *,u64 *mapped,u64 *physical,u64 *bytes);
/* Caller quiesces engines/IRQs first; leases retain OS resources until drained. */
void nv_rs_pci_mark_removed(struct nv_rs_pci *pci);
int nv_rs_pci_power_get(struct nv_rs_pci *pci);
void nv_rs_pci_power_put(struct nv_rs_pci *pci);
void nv_rs_pci_pm_resume_enter(struct nv_rs_pci *pci);
void nv_rs_pci_pm_resume_leave(struct nv_rs_pci *pci);
bool nv_rs_pci_is_pm_resuming_current(struct nv_rs_pci *pci);
bool nv_rs_pci_is_pm_resume_caller(struct nv_rs_pci *pci);
void nv_rs_pci_pm_resume_set_rt_task(struct nv_rs_pci *pci, struct task_struct *task);
void nv_rs_pci_pm_runtime_err_schedule(struct nv_rs_pci *pci,
                                       bool (*can_retry)(struct pci_dev *pdev));
void nv_rs_pci_pm_runtime_err_flush(struct nv_rs_pci *pci);
void nv_rs_pci_pm_runtime_err_stop(struct nv_rs_pci *pci);
int nv_rs_pci_negotiate_dma(struct nv_rs_pci *pci, unsigned int bits);
int nv_rs_pci_dma_acquire(struct nv_rs_pci *pci, unsigned int bits);
int nv_rs_pci_widen_dma(struct nv_rs_pci *pci, unsigned int bits);
/* A 4 KiB coherent page the GPU's sysmem flush (NV_PFB_NISO_FLUSH_SYSMEM_ADDR) may read, allocated
 * on first use and kept until the binding is released (after bus mastering is off). */
int nv_rs_pci_flush_page(struct nv_rs_pci *pci, u64 *dma_out);
/* P2P without a usable BAR address: the address at which `local` reaches BAR `bar` of `owner`, from
 * dma_map_resource on `local` (behind a translating IOMMU an IOVA below `local`'s DMA mask; in an
 * identity domain the bus address itself). -ERANGE when it does not fit in `limit_bits` (logged once
 * per device). Cached per (local, owner, bar); undone when either device is removed. */
int nv_rs_pci_peer_bar_dma(struct nv_rs_pci *local, struct nv_rs_pci *owner, unsigned int bar,
                           unsigned int limit_bits, u64 *dma_out);
void nv_rs_pci_dma_release(struct nv_rs_pci *pci);
/* Enable returns -EIO only after attempting to set PCI_COMMAND_MASTER. */
int nv_rs_pci_bus_master(struct nv_rs_pci *pci, bool enable);
int nv_rs_pci_bus_master_disable_for_gen(struct nv_rs_pci *pci, u64 expected_gen);
/* Revoke Bus Master enable authority and clear PCI_COMMAND_MASTER under p->access
 * on lost-device PM suspend so no concurrent boot worker can re-enable Bus Master. */
void nv_rs_pci_revoke_bus_master_for_suspend(struct nv_rs_pci *pci);
bool nv_rs_pci_clear_suspend_dma_revoked(struct nv_rs_pci *pci);
bool nv_rs_pci_is_suspend_dma_revoked(struct nv_rs_pci *pci);
u64 nv_rs_pci_suspend_dma_gen(struct nv_rs_pci *pci);
void nv_rs_pci_advance_suspend_dma_gen(struct nv_rs_pci *pci);
/* Process-context metadata lookup only; acquires/releases the target PCI ref.
 * Inputs stay wide until validated, before PCI_DEVFN can truncate them. */
/* Disable bus mastering, verify it in PCI config, and drain pending transactions. */
int nv_rs_pci_quiesce_dma(struct nv_rs_pci *pci);
int nv_rs_pci_quiesce_retained_dma(struct nv_rs_pci *pci);
int nv_rs_pci_save_state_master_disabled(struct pci_dev *pdev);
void nv_rs_pci_retain_devinit_dma(struct nv_rs_pci *pci);
int nv_rs_pci_drain_removed_dma(struct nv_rs_pci *pci);
int nv_rs_pci_function_present(struct nv_rs_pci *pci, u32 domain, u32 bus,
                               u32 slot, u32 function, bool *present);
/* Read-only target config access. Missing target is ENOENT, disconnected owner
 * or target ENODEV, PCI read failure EIO. A successful ffffffff is a value. */
int nv_rs_pci_read_config32(struct nv_rs_pci *pci, u32 domain, u32 bus,
                           u32 slot, u32 function, u32 offset, u32 *value);
int nv_rs_pci_bar2_map(struct nv_rs_pci *pci, u64 bytes);
void nv_rs_pci_bar2_unmap(struct nv_rs_pci *pci);
int nv_rs_pci_bar2_read32(struct nv_rs_pci *pci, u64 offset, u32 *value);
int nv_rs_pci_bar2_write32(struct nv_rs_pci *pci, u64 offset, u32 value);
int nv_rs_pci_bar1_bytes(struct nv_rs_pci *pci, u64 *bytes);
int nv_rs_pci_bar1_map(struct nv_rs_pci *pci, u64 offset, u64 bytes);
void nv_rs_pci_bar1_unmap(struct nv_rs_pci *pci);
int nv_rs_pci_bar1_read32(struct nv_rs_pci *pci, u64 offset, u32 *value);
int nv_rs_pci_bar1_write32(struct nv_rs_pci *pci, u64 offset, u32 value);
int nv_rs_pci_bar1_zero_wc(struct nv_rs_pci *pci, u64 offset, u64 bytes);
int nv_rs_pci_bar1_zero(struct nv_rs_pci *pci, u64 offset, u64 bytes);
int nv_rs_pci_bar1_wc_map(struct nv_rs_pci *pci, u64 offset, u64 bytes);
void nv_rs_pci_bar1_wc_unmap(struct nv_rs_pci *pci);
int nv_rs_pci_bar1_wc_read64(struct nv_rs_pci *pci, u64 rel_off, u64 *value);
int nv_rs_pci_bar1_wc_write64(struct nv_rs_pci *pci, u64 rel_off, u64 value);
int nv_rs_pci_bar1_wc_write_words(struct nv_rs_pci *pci, u64 rel_off, const u32 *words, u32 count);
int nv_rs_pci_bar1_wc_fill32(struct nv_rs_pci *pci, u64 rel_off, u32 value, u32 count);
int nv_rs_pci_bar1_wc_write_vram_ptes(struct nv_rs_pci *pci, u64 rel_off, u64 phys_start,
                                      u64 step_bytes, u64 flags, u32 count);
int nv_rs_pci_bar1_wc_write_sysmem_ptes(struct nv_rs_pci *pci, u64 rel_off, const u64 *dmas,
                                        u64 flags, u32 count);
int nv_rs_pci_read32(struct nv_rs_pci *pci, u64 offset, u32 *value);
int nv_rs_pci_write32(struct nv_rs_pci *pci, u64 offset, u32 value);
/* BAR0 32-bit write serialized under p->access against suspend DMA revocation. */
int nv_rs_pci_write32_unless_suspend_revoked(struct nv_rs_pci *pci, u64 offset, u32 value);
/* Execute a non-sleeping callback under p->access iff the PCI lease is neither
 * removed (-ENODEV) nor suspend-DMA-revoked (-EIO). */
int nv_rs_pci_call_unless_suspend_revoked(struct nv_rs_pci *pci,
                                          void (*fn)(void *),
                                          void *ctx);
/* Perform a release store `*dst = value` under p->access iff the PCI lease is
 * neither removed (-ENODEV) nor suspend-DMA-revoked (-EIO), serializing shared
 * queue write-pointer commits against suspend DMA revocation. */
int nv_rs_pci_store_u32_release_unless_suspend_revoked(struct nv_rs_pci *pci,
                                                       u32 *dst,
                                                       u32 value);
/* Publish session state under p->access only for the current live DMA generation. */
int nv_rs_pci_store_u32_release_for_gen(struct nv_rs_pci *pci, u32 *dst,
                                       u32 value, u64 generation);
int nv_rs_pci_bar0_read64(struct nv_rs_pci *pci, u64 offset, u64 *value);
int nv_rs_pci_bar0_write64(struct nv_rs_pci *pci, u64 offset, u64 value);
int nv_rs_pci_bar0_is_zero64(struct nv_rs_pci *pci, u64 offset, u32 count, bool *all_zero);
int nv_rs_pci_bar0_fill32(struct nv_rs_pci *pci, u64 offset, u32 value, u32 count);
int nv_rs_pci_bar0_write_vram_ptes(struct nv_rs_pci *pci, u64 offset, u64 phys_start,
                                   u64 step_bytes, u64 flags, u32 count);
int nv_rs_pci_bar0_write_sysmem_ptes(struct nv_rs_pci *pci, u64 offset, const u64 *dmas,
                                     u64 flags, u32 count);
/* Hardirq callers hold a PCI lease; close/synchronize IRQs before remove.
 * No sleeping or register-RMW serialization is provided by these primitives. */
int nv_rs_pci_read32_irq(struct nv_rs_pci *pci, u64 offset, u32 *value);
int nv_rs_pci_write32_irq(struct nv_rs_pci *pci, u64 offset, u32 value);
unsigned long nv_rs_pci_timer_irq_lock(struct nv_rs_pci *pci);
void nv_rs_pci_timer_irq_unlock(struct nv_rs_pci *pci, unsigned long flags);
unsigned long nv_rs_pci_fifo_irq_lock(struct nv_rs_pci *pci);
void nv_rs_pci_fifo_irq_unlock(struct nv_rs_pci *pci, unsigned long flags);
void nv_rs_pci_context_wc_flush(void);
unsigned long nv_rs_pci_context_irq_lock(struct nv_rs_pci *pci);
void nv_rs_pci_context_irq_unlock(struct nv_rs_pci *pci, unsigned long flags);
unsigned long nv_rs_pci_pmu_mutex_lock(struct nv_rs_pci *pci);
void nv_rs_pci_pmu_mutex_unlock(struct nv_rs_pci *pci, unsigned long flags);
unsigned long nv_rs_pci_pmu_dmem_lock(struct nv_rs_pci *pci);
void nv_rs_pci_pmu_dmem_unlock(struct nv_rs_pci *pci, unsigned long flags);
int nv_rs_pci_flush32(struct nv_rs_pci *pci, u64 offset, u32 *value);
#endif
