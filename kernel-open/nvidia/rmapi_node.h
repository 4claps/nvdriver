/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_RMAPI_NODE_H
#define NV_RS_RMAPI_NODE_H
struct device;
struct pci_dev;
struct nv_rs_gpu_owner;
struct nv_rs_pci;

/* Bus-agnostic GPU identity and BAR/IRQ descriptor for PCIe or SoC platform GPUs. */
struct nv_rs_rmapi_gpu_desc {
    struct device *dev;
    u32 domain;
    u8 bus;
    u8 slot;
    u8 function;
    u16 vendor;
    u16 device;
    u16 subsystem_vendor;
    u16 subsystem;
    u8 revision;
    u32 pci_class; /* pdev->class: base, sub, programming interface */
    u32 irq;
    u64 bar0;
    u64 bar0_size;
    u64 bar1;
    u64 bar1_size;
    u64 bar2;
    u64 bar2_size;
    u32 boot0;
    u8 dma_bits;
    /* PDB_PROP_GPU_PRIMARY_DEVICE: the boot VGA device or the GPU of a firmware framebuffer console
     * (bit 0 of nv_rs_rmapi_gpu.reserved, the BOOT_MASTER bit of the GPU id info). */
    u8 primary;
    int (*read32)(void *cookie, u64 offset, u32 *value);
    void (*release)(void *cookie);
    void *cookie;
};
/* RM API nodes of the Rust driver: the control node /dev/nvidia-rs-rmapi-ctl and one device
 * node /dev/nvidia-rs-rmapi-gpu<minor> per listed GPU. They speak the escape protocol of the
 * original's nodes as far as the implementation notes say; they do not use the original's
 * names or major number. Process context only. */
/* nv->primary_vga (nv-pci.c): the GPU's ROM resource is the shadowed boot VGA ROM (IORESOURCE_ROM_SHADOW). */
bool nv_rs_rmapi_primary_vga(struct pci_dev *pdev);
/* nv_get_screen_info's fbSize: the size of a firmware framebuffer console mapped on this GPU, 0 without one. */
u64 nv_rs_rmapi_console_size(struct pci_dev *pdev);

int nv_rs_rmapi_node_init(void);
void nv_rs_rmapi_node_exit(void);
void nv_rs_rmapi_stop_backing_reclaim(void);
/* Query after RM node initialization, before publishing UVM compatibility names. */
bool nv_rs_rmapi_owns_standard_nodes(void);
/* A PCI function this driver has bound becomes visible to NV_ESC_CARD_INFO and the
 * probed-GPU controls and gets its device node. `boot0` is PMC_BOOT_0 as the probe read
 * it. Returns the minor number assigned to it or a negative errno. */
int nv_rs_rmapi_node_gpu_add(struct pci_dev *pdev, u32 boot0);
/* Register access for the listed GPU: `read32(cookie, offset, &value)` reads one BAR0
 * register. It is called under the node lock, only at the first open of the GPU's device
 * node, for the read-only registers the Rust side names (the Jtag word 0x1373a0 and the
 * display fuse word 0x21c04 of a GV100). `release(cookie)` is called once, outside the lock,
 * when the GPU leaves the node (nv_rs_rmapi_node_gpu_remove or node exit). */
int nv_rs_rmapi_node_gpu_reader(struct pci_dev *pdev,
                                int (*read32)(void *cookie, u64 offset, u32 *value),
                                void (*release)(void *cookie), void *cookie);
int nv_rs_rmapi_node_gpu_add_desc(const struct nv_rs_rmapi_gpu_desc *desc);
int nv_rs_rmapi_node_gpu_reader_by_bdf(u32 domain, u8 bus, u8 slot,
                                       int (*read32)(void *cookie, u64 offset, u32 *value),
                                       void (*release)(void *cookie), void *cookie);
int nv_rs_rmapi_node_gpu_runtime(struct pci_dev *pdev, struct nv_rs_gpu_owner *owner);
void nv_rs_rmapi_node_gpu_remove_by_bdf(u32 domain, u8 bus, u8 slot);
void nv_rs_rmapi_node_gpu_remove(struct pci_dev *pdev);
void nv_rs_rmapi_unmap_pci_dma(struct nv_rs_pci *pci);
#ifndef NV_RS_PCI_TEST_EDU
void nv_rs_rmapi_retire_pci_dma(struct nv_rs_pci *pci);
bool nv_rs_rmapi_defer_pci_dma_unmap(struct nv_rs_pci *pci);
#endif
bool nv_rs_rmapi_gp104_ce_config(u32 gpu_id, u32 *value);
void nv_rs_rmapi_revoke_runtime_userd(u32 gpu_id, bool pm_lost);
void nv_rs_rmapi_runtime_userd_ready(u32 gpu_id, bool verified_pm_resume);
struct device *nv_rs_rmapi_gpu_device_get(u32 gpu_id);
void nv_rs_rmapi_file_post(u64 owner);
bool nv_rs_rmapi_file_post_data(u64 owner, u32 h_object, u32 notify_index, u32 info32, u16 info16);
unsigned int nv_rs_rmapi_gpu_dma_bits(u32 gpu_id);
void nv_rs_rmapi_gpu_negotiate_dma(u32 gpu_id, unsigned int bits);
bool nv_rs_rmapi_gpu_is_suspend_dma_revoked(u32 gpu_id);
#ifndef NV_RS_PCI_TEST_EDU
void nv_rs_rmapi_engine_events_later(void);
u64 nv_rs_rmapi_pgraph_rc_reserve_slot(u32 gpu_id, bool mark_poll_retry);
void nv_rs_rmapi_pgraph_rc_release_slots(u32 gpu_id, u64 reservation_epoch, u32 slots);
void nv_rs_rmapi_pgraph_rc_request_poll(u32 gpu_id);
void nv_rs_rmapi_schedule_pgraph_rc_fault(u32 gpu_id, u64 runtime_gen, u64 inst_ptr,
                                          u32 xid_code, u32 ex_mask, u32 detail, u32 warp_esr,
                                          u64 reservation_epoch);
void nv_rs_rmapi_purge_pgraph_rc_gpu(u32 gpu_id);
void nv_rs_rmapi_cancel_pgraph_rc_faults_for_inst(u32 gpu_id, u64 inst_ptr);
#else
static inline void nv_rs_rmapi_engine_events_later(void) {}
#endif
void nv_rs_rmapi_update_power_telemetry(u32 gpu_id, u8 idle_mode, u64 transitions,
                                        u64 idle_secs, u32 power_cap_mw);
void nv_rs_rmapi_set_power_cap_mw(u32 gpu_id, u32 power_cap_mw);
void nv_rs_rmapi_set_tensor_fp32_rate(u32 gpu_id, u8 rate);
void nv_rs_rmapi_set_gcx_support(u32 gpu_id, bool gc6, bool gcoff);
u32 nv_rs_rmapi_handle_rc_fault(u32 gpu_id, u64 inst_ptr, u64 fault_va, u32 xid_code);
void nv_rs_gv100_irq_diag_log(u32 gpu_id, u32 kind, u32 a, u32 b, u32 c, u32 d);
u64 nv_rs_rmapi_os_ctl_fd_owner(s32 descriptor);
u32 nv_rs_rmapi_os_ns_pid(u32 pid);
u32 nv_rs_rmapi_os_acquire_cap(u32 expected_minor, s32 fd, u64 *token_out);
void nv_rs_rmapi_os_release_cap(u64 token);
int nv_rs_rmapi_kernel_open_gpu(u32 gpu_id);
void nv_rs_rmapi_kernel_close_gpu(u32 gpu_id);
#endif
