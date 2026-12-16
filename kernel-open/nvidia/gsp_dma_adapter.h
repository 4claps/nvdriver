/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_GSP_DMA_ADAPTER_H
#define NV_RS_GSP_DMA_ADAPTER_H

#include <linux/types.h>

struct nv_rs_pci;

struct nv_rs_gsp_pci_info {
	u64 bar0_phys;
	u64 bar1_phys;
	u64 bar2_phys;
	u64 max_user_va;
	u64 host_page_size;
	u32 domain;
	u16 vendor_id;
	u16 device_id;
	u16 subvendor_id;
	u16 subdevice_id;
	u8 bus;
	u8 device;
	u8 function;
	u8 revision_id;
	u8 is_primary;
	u8 pad[3];
};

int nv_rs_gsp_radix3_alloc(struct nv_rs_pci *pci, const u8 *fw_bytes,
			   size_t fw_len, u64 *out_lvl0_dma, void **out_handle);
void nv_rs_gsp_radix3_free(void *handle);
void nv_rs_gsp_radix3_abandon_pci(void *handle);

int nv_rs_gsp_queue_alloc(struct nv_rs_pci *pci, u32 cmdq_bytes,
			  u32 statq_bytes, u64 *out_pt_dma, u8 **out_vmap,
			  size_t *out_total_bytes, u32 *out_pt_entries,
			  void **out_handle);
void nv_rs_gsp_queue_sync_write(void *handle);
void nv_rs_gsp_queue_sync_write_range(void *handle, size_t byte_off, size_t len);
void nv_rs_gsp_queue_sync_page(void *handle, size_t byte_off);
void nv_rs_gsp_queue_sync_read(void *handle);
void nv_rs_gsp_queue_sync_read_range(void *handle, size_t byte_off, size_t len);
void nv_rs_gsp_queue_free(void *handle);
void nv_rs_gsp_queue_abandon_pci(void *handle);

int nv_rs_gsp_pci_info(struct nv_rs_pci *pci, struct nv_rs_gsp_pci_info *out);
int nv_rs_gsp_read_vbios(struct nv_rs_pci *pci, u8 *dst, size_t max_bytes,
			 size_t *out_bytes);
void nv_rs_gsp_log(struct nv_rs_pci *pci, u32 stage, u32 a, u32 b);

#endif
