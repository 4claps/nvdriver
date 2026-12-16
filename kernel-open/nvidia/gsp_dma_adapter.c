// SPDX-License-Identifier: MIT
#include <linux/device.h>
#include <linux/dma-mapping.h>
#include <linux/errno.h>
#include <linux/mm.h>
#include <linux/pci.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/vmalloc.h>
#include <asm/barrier.h>
#include "gsp_dma_adapter.h"
#include "pci_adapter.h"

extern void *nv_rs_pci_pdev(struct nv_rs_pci *p);

/* GSP Radix3 firmware tables and message queues always use 4 KiB entries,
 * independent of the host kernel PAGE_SIZE (4 KiB / 16 KiB / 64 KiB). */
#define NV_GSP_PAGE_SHIFT 12U
#define NV_GSP_PAGE_SIZE  (1UL << NV_GSP_PAGE_SHIFT)

struct nv_rs_gsp_radix3 {
	struct nv_rs_pci *pci;
	struct device *dev;
	struct page **data_pages;
	dma_addr_t *data_dmas;
	size_t num_data;
	void **lvl2_cpu;
	dma_addr_t *lvl2_dmas;
	size_t num_lvl2;
	void **lvl1_cpu;
	dma_addr_t *lvl1_dmas;
	size_t num_lvl1;
	void *lvl0_cpu;
	dma_addr_t lvl0_dma;
};

void nv_rs_gsp_radix3_free(void *handle)
{
	struct nv_rs_gsp_radix3 *r = handle;
	size_t i;

	if (!r)
		return;
	if (r->lvl0_cpu)
		dma_free_coherent(r->dev, NV_GSP_PAGE_SIZE, r->lvl0_cpu, r->lvl0_dma);
	/* Each count covers only the contiguous prefix of successful
	 * allocations (and mappings for data pages). No unused entries
	 * need inspecting, even after a failure on a large image. */
	for (i = 0; i < r->num_lvl1; ++i)
		dma_free_coherent(r->dev, NV_GSP_PAGE_SIZE,
				  r->lvl1_cpu[i], r->lvl1_dmas[i]);
	for (i = 0; i < r->num_lvl2; ++i)
		dma_free_coherent(r->dev, NV_GSP_PAGE_SIZE,
				  r->lvl2_cpu[i], r->lvl2_dmas[i]);
	for (i = 0; i < r->num_data; ++i) {
		dma_unmap_page(r->dev, r->data_dmas[i], PAGE_SIZE, DMA_TO_DEVICE);
		__free_page(r->data_pages[i]);
	}
	kvfree(r->lvl1_cpu);
	kvfree(r->lvl1_dmas);
	kvfree(r->lvl2_cpu);
	kvfree(r->lvl2_dmas);
	kvfree(r->data_pages);
	kvfree(r->data_dmas);
	if (r->pci)
		nv_rs_pci_put(r->pci);
	kfree(r);
}

/*
 * Drop the PCI lease of a radix3 image whose device can no longer be reset or
 * waited for. The pages, their DMA mappings and the table pages stay: firmware
 * may still read them, so this is a deliberate leak, like
 * nv_rs_dma_context_abandon_pci(). The caller verifies PCIe DMA quiescence
 * before calling; a handle that already lost its lease is left alone.
 */
void nv_rs_gsp_radix3_abandon_pci(void *handle)
{
	struct nv_rs_gsp_radix3 *r = handle;

	if (!r)
		return;
	if (r->pci) {
		nv_rs_pci_put(r->pci);
		r->pci = NULL;
	}
}

int nv_rs_gsp_radix3_alloc(struct nv_rs_pci *pci, const u8 *fw_bytes,
			   size_t fw_len, u64 *out_lvl0_dma, void **out_handle)
{
	struct nv_rs_gsp_radix3 *r;
	size_t num_gsp_pages, num_host_pages, last, num_lvl1, num_lvl2, i;

	BUILD_BUG_ON(PAGE_SIZE < NV_GSP_PAGE_SIZE ||
		     (PAGE_SIZE & (NV_GSP_PAGE_SIZE - 1)));

	if (!pci || !fw_bytes || fw_len == 0 || !out_lvl0_dma || !out_handle)
		return -EINVAL;
	if (fw_len > SIZE_MAX - PAGE_SIZE)
		return -EFBIG;
	*out_lvl0_dma = 0;
	*out_handle = NULL;
	if (!nv_rs_pci_get(pci))
		return -ENODEV;
	if (nv_rs_pci_is_removed(pci)) {
		nv_rs_pci_put(pci);
		return -ENODEV;
	}

	num_gsp_pages = (fw_len + NV_GSP_PAGE_SIZE - 1) >> NV_GSP_PAGE_SHIFT;
	num_host_pages = (fw_len + PAGE_SIZE - 1) >> PAGE_SHIFT;
	last = num_gsp_pages - 1;
	if (((last >> 27) + 1) != 1) {
		nv_rs_pci_put(pci);
		return -EFBIG;
	}
	num_lvl1 = (last >> 18) + 1;
	num_lvl2 = (last >> 9) + 1;

	r = kzalloc(sizeof(*r), GFP_KERNEL);
	if (!r) {
		nv_rs_pci_put(pci);
		return -ENOMEM;
	}
	r->pci = pci;
	r->dev = nv_rs_pci_device(pci);

	r->data_pages = kvcalloc(num_host_pages, sizeof(*r->data_pages), GFP_KERNEL);
	r->data_dmas = kvcalloc(num_host_pages, sizeof(*r->data_dmas), GFP_KERNEL);
	r->lvl2_cpu = kvcalloc(num_lvl2, sizeof(*r->lvl2_cpu), GFP_KERNEL);
	r->lvl2_dmas = kvcalloc(num_lvl2, sizeof(*r->lvl2_dmas), GFP_KERNEL);
	r->lvl1_cpu = kvcalloc(num_lvl1, sizeof(*r->lvl1_cpu), GFP_KERNEL);
	r->lvl1_dmas = kvcalloc(num_lvl1, sizeof(*r->lvl1_dmas), GFP_KERNEL);
	if (!r->data_pages || !r->data_dmas || !r->lvl2_cpu || !r->lvl2_dmas ||
	    !r->lvl1_cpu || !r->lvl1_dmas) {
		nv_rs_gsp_radix3_free(r);
		return -ENOMEM;
	}

	for (i = 0; i < num_host_pages; ++i) {
		size_t off = i << PAGE_SHIFT;
		size_t chunk = min_t(size_t, PAGE_SIZE, fw_len - off);
		/* Full pages are overwritten before mapping; only the last
		 * partial page needs allocation-time zero padding. */
		struct page *pg = alloc_page(GFP_KERNEL |
					     (chunk < PAGE_SIZE ? __GFP_ZERO : 0));
		dma_addr_t dma;
		if (!pg) {
			nv_rs_gsp_radix3_free(r);
			return -ENOMEM;
		}
		/* Private normal memory until dma_map_page publishes it. The
		 * zeroed allocation also preserves padding on the final page. */
		memcpy(page_address(pg), fw_bytes + off, chunk);
		dma = dma_map_page(r->dev, pg, 0, PAGE_SIZE, DMA_TO_DEVICE);
		if (dma_mapping_error(r->dev, dma)) {
			__free_page(pg);
			nv_rs_gsp_radix3_free(r);
			return -EIO;
		}
		r->data_pages[i] = pg;
		r->data_dmas[i] = dma;
		++r->num_data;
	}

	for (i = 0; i < num_lvl2; ++i) {
		u64 *pt;
		size_t j, base = i * 512;

		r->lvl2_cpu[i] = dma_alloc_coherent(r->dev, NV_GSP_PAGE_SIZE,
						    &r->lvl2_dmas[i],
						    GFP_KERNEL);
		if (!r->lvl2_cpu[i]) {
			nv_rs_gsp_radix3_free(r);
			return -ENOMEM;
		}
		++r->num_lvl2;
		pt = r->lvl2_cpu[i];
		for (j = 0; j < 512 && base + j < num_gsp_pages; ++j) {
			size_t gsp_off = (base + j) << NV_GSP_PAGE_SHIFT;
			size_t hp = gsp_off >> PAGE_SHIFT;
			size_t page_off = gsp_off & (PAGE_SIZE - 1);

			pt[j] = (u64)r->data_dmas[hp] + (u64)page_off;
		}
	}

	for (i = 0; i < num_lvl1; ++i) {
		u64 *pt;
		size_t j, base = i * 512;

		r->lvl1_cpu[i] = dma_alloc_coherent(r->dev, NV_GSP_PAGE_SIZE,
						    &r->lvl1_dmas[i],
						    GFP_KERNEL);
		if (!r->lvl1_cpu[i]) {
			nv_rs_gsp_radix3_free(r);
			return -ENOMEM;
		}
		++r->num_lvl1;
		pt = r->lvl1_cpu[i];
		for (j = 0; j < 512 && base + j < num_lvl2; ++j)
			pt[j] = (u64)r->lvl2_dmas[base + j];
	}

	r->lvl0_cpu = dma_alloc_coherent(r->dev, NV_GSP_PAGE_SIZE, &r->lvl0_dma,
					 GFP_KERNEL);
	if (!r->lvl0_cpu) {
		nv_rs_gsp_radix3_free(r);
		return -ENOMEM;
	}
	for (i = 0; i < num_lvl1; ++i)
		((u64 *)r->lvl0_cpu)[i] = (u64)r->lvl1_dmas[i];

	dma_wmb();
	*out_lvl0_dma = (u64)r->lvl0_dma;
	*out_handle = r;
	return 0;
}

struct nv_rs_gsp_queue {
	struct nv_rs_pci *pci;
	struct device *dev;
	void *coherent_cpu;
	dma_addr_t coherent_dma;
	size_t total_bytes;
	size_t cmdq_bytes;
};

void nv_rs_gsp_queue_free(void *handle)
{
	struct nv_rs_gsp_queue *q = handle;

	if (!q)
		return;
	if (q->coherent_cpu)
		dma_free_coherent(q->dev, q->total_bytes, q->coherent_cpu,
				  q->coherent_dma);
	if (q->pci)
		nv_rs_pci_put(q->pci);
	kfree(q);
}

/*
 * Drop the PCI lease of a GSP shared queue whose device could not be confirmed
 * quiesced. Like nv_rs_gsp_radix3_abandon_pci(), the coherent DMA pages remain
 * mapped and allocated (deliberate leak) so firmware cannot fault or corrupt
 * reused host memory. The caller must verify PCIe DMA quiescence first.
 */
void nv_rs_gsp_queue_abandon_pci(void *handle)
{
	struct nv_rs_gsp_queue *q = handle;

	if (!q)
		return;
	if (q->pci) {
		nv_rs_pci_put(q->pci);
		q->pci = NULL;
	}
}

int nv_rs_gsp_queue_alloc(struct nv_rs_pci *pci, u32 cmdq_bytes,
			  u32 statq_bytes, u64 *out_pt_dma, u8 **out_vmap,
			  size_t *out_total_bytes, u32 *out_pt_entries,
			  void **out_handle)
{
	struct nv_rs_gsp_queue *q;
	size_t q_pages, pt_pages, total_gsp_pages, total_bytes, i;
	u64 *pt;

	BUILD_BUG_ON(PAGE_SIZE < NV_GSP_PAGE_SIZE ||
		     (PAGE_SIZE & (NV_GSP_PAGE_SIZE - 1)));

	if (!pci || !out_pt_dma || !out_vmap || !out_total_bytes ||
	    !out_pt_entries || !out_handle)
		return -EINVAL;
	if ((cmdq_bytes & (NV_GSP_PAGE_SIZE - 1)) ||
	    (statq_bytes & (NV_GSP_PAGE_SIZE - 1)) ||
	    cmdq_bytes < 2 * NV_GSP_PAGE_SIZE ||
	    statq_bytes < 2 * NV_GSP_PAGE_SIZE)
		return -EINVAL;

	*out_pt_dma = 0;
	*out_vmap = NULL;
	*out_total_bytes = 0;
	*out_pt_entries = 0;
	*out_handle = NULL;

	if (!nv_rs_pci_get(pci))
		return -ENODEV;
	if (nv_rs_pci_is_removed(pci)) {
		nv_rs_pci_put(pci);
		return -ENODEV;
	}

	q_pages = ((size_t)cmdq_bytes + (size_t)statq_bytes) >> NV_GSP_PAGE_SHIFT;
	pt_pages = ((q_pages * sizeof(u64)) + NV_GSP_PAGE_SIZE - 1) >> NV_GSP_PAGE_SHIFT;
	pt_pages = (((q_pages + pt_pages) * sizeof(u64)) + NV_GSP_PAGE_SIZE - 1) >> NV_GSP_PAGE_SHIFT;
	total_gsp_pages = q_pages + pt_pages;
	/* Note: `pt` maps `total_gsp_pages` 4 KiB entries (including the PT page itself at [0]),
	 * matching GspMsgQueuesInit (`numPtes` fits in 1 4 KiB page = 512 u64s for 256K+512K = 193). */
	if (pt_pages != 1 || total_gsp_pages > 512) {
		nv_rs_pci_put(pci);
		return -EINVAL;
	}
	total_bytes = total_gsp_pages << NV_GSP_PAGE_SHIFT;

	q = kzalloc(sizeof(*q), GFP_KERNEL);
	if (!q) {
		nv_rs_pci_put(pci);
		return -ENOMEM;
	}
	q->pci = pci;
	q->dev = nv_rs_pci_device(pci);
	q->total_bytes = total_bytes;
	q->cmdq_bytes = cmdq_bytes;

	/* Allocate the GSP message queue with coherent DMA so the firmware-owned
	 * RX read pointer at +0x20 (MSGQ_RX_HDR_OFF) and host-owned TX header at
	 * +0x00..+0x1f never share a CPU cache line on noncoherent backends and
	 * are never subject to SWIOTLB bounce-buffer clobbering or reordering. */
	q->coherent_cpu = dma_alloc_coherent(q->dev, total_bytes,
					     &q->coherent_dma,
					     GFP_KERNEL | __GFP_ZERO);
	if (!q->coherent_cpu) {
		nv_rs_gsp_queue_free(q);
		return -ENOMEM;
	}
	memset(q->coherent_cpu, 0, total_bytes);

	pt = (u64 *)q->coherent_cpu;
	for (i = 0; i < total_gsp_pages; ++i)
		pt[i] = (u64)q->coherent_dma + ((u64)i << NV_GSP_PAGE_SHIFT);

	dma_wmb();

	nv_rs_gsp_log(pci, 123, (u32)(pt[1] >> 32), (u32)pt[1]);
	nv_rs_gsp_log(pci, 124, (u32)(pt[total_gsp_pages - 1] >> 32),
		      (u32)pt[total_gsp_pages - 1]);

	*out_pt_dma = (u64)q->coherent_dma;
	*out_vmap = (u8 *)q->coherent_cpu;
	*out_total_bytes = total_bytes;
	*out_pt_entries = (u32)total_gsp_pages;
	*out_handle = q;
	return 0;
}

void nv_rs_gsp_queue_sync_write(void *handle)
{
	struct nv_rs_gsp_queue *q = handle;

	if (!q)
		return;
	/* Coherent DMA requires no cache clean or bounce copy; order all prior
	 * slot and tx_write_ptr stores before the subsequent MMIO doorbell. */
	dma_wmb();
}

void nv_rs_gsp_queue_sync_write_range(void *handle, size_t byte_off, size_t len)
{
	struct nv_rs_gsp_queue *q = handle;

	if (!q || len == 0 || byte_off >= q->total_bytes)
		return;
	dma_wmb();
}

void nv_rs_gsp_queue_sync_page(void *handle, size_t byte_off)
{
	struct nv_rs_gsp_queue *q = handle;

	if (!q || byte_off >= q->total_bytes)
		return;
	dma_wmb();
}

void nv_rs_gsp_queue_sync_read(void *handle)
{
	struct nv_rs_gsp_queue *q = handle;

	if (!q)
		return;
	dma_rmb();
}

void nv_rs_gsp_queue_sync_read_range(void *handle, size_t byte_off, size_t len)
{
	struct nv_rs_gsp_queue *q = handle;

	if (!q || len == 0 || byte_off >= q->total_bytes)
		return;
	dma_rmb();
}

int nv_rs_gsp_pci_info(struct nv_rs_pci *pci, struct nv_rs_gsp_pci_info *out)
{
	struct pci_dev *pdev;

	if (!pci || !out)
		return -EINVAL;
	if (nv_rs_pci_is_removed(pci))
		return -ENODEV;
	pdev = nv_rs_pci_pdev(pci);
	if (!pdev)
		return -ENODEV;

	memset(out, 0, sizeof(*out));
	out->bar0_phys = pci_resource_start(pdev, 0);
	out->bar1_phys = pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 1));
	out->bar2_phys = pci_resource_start(pdev, nv_rs_pci_bar_index(pdev, 2));
	out->max_user_va = TASK_SIZE_MAX;
	out->host_page_size = PAGE_SIZE;
	out->domain = pdev->bus ? (u32)pci_domain_nr(pdev->bus) : 0;
	out->bus = pdev->bus ? pdev->bus->number : 0;
	out->device = PCI_SLOT(pdev->devfn);
	out->function = PCI_FUNC(pdev->devfn);
	out->vendor_id = pdev->vendor;
	out->device_id = pdev->device;
	out->subvendor_id = pdev->subsystem_vendor;
	out->subdevice_id = pdev->subsystem_device;
	out->revision_id = pdev->revision;
	out->is_primary = (pdev->resource[PCI_ROM_RESOURCE].flags &
			   IORESOURCE_ROM_SHADOW) ? 1 : 0;
	return 0;
}

static int prom_read_u32(struct nv_rs_pci *pci, size_t off, u32 *out)
{
	u32 lo = 0, hi = 0;
	size_t aligned = off & ~3ULL;
	unsigned int shift = (unsigned int)(off & 3ULL) * 8U;
	int err;

	if (off >= 0x100000U || aligned + (shift ? 8U : 4U) > 0x100000U)
		return -ERANGE;
	err = nv_rs_pci_read32(pci, 0x300000ULL + aligned, &lo);
	if (err)
		return err;
	if (shift == 0) {
		*out = lo;
		return 0;
	}
	err = nv_rs_pci_read32(pci, 0x300000ULL + aligned + 4, &hi);
	if (err)
		return err;
	*out = (lo >> shift) | (hi << (32U - shift));
	return 0;
}

static int prom_read_u16(struct nv_rs_pci *pci, size_t off, u16 *out)
{
	u32 lo = 0, hi = 0;
	size_t aligned = off & ~3ULL;
	unsigned int byte_off = (unsigned int)(off & 3ULL);
	int err;

	if (off > 0x100000U - 2U)
		return -ERANGE;
	err = nv_rs_pci_read32(pci, 0x300000ULL + aligned, &lo);
	if (err)
		return err;
	if (byte_off <= 2U) {
		*out = (u16)((lo >> (byte_off * 8U)) & 0xffffU);
		return 0;
	}
	err = nv_rs_pci_read32(pci, 0x300000ULL + aligned + 4, &hi);
	if (err)
		return err;
	*out = (u16)(((lo >> 24) & 0xffU) | ((hi & 0xffU) << 8));
	return 0;
}

static int prom_read_u8(struct nv_rs_pci *pci, size_t off, u8 *out)
{
	u32 lo = 0;
	size_t aligned = off & ~3ULL;
	unsigned int shift = (unsigned int)(off & 3ULL) * 8U;
	int err;

	if (off >= 0x100000U)
		return -ERANGE;
	err = nv_rs_pci_read32(pci, 0x300000ULL + aligned, &lo);
	if (err)
		return err;
	*out = (u8)((lo >> shift) & 0xffU);
	return 0;
}

static bool is_vbios_rom_sig(u16 sig)
{
	return sig == 0xaa55U || sig == 0x4e56U || sig == 0xbb77U;
}

/* Faithful `kgspExtractVbiosFromRom_TU102` / `kvbiosRomImgFindPciHeader_TU102`:
 * skips NVGI v1/v2/v3 (IFR/RFRD) prefix in BAR0 PROM (0x300000), walks PCIR/NPDS/RGIS +
 * NPDE sub-image descriptors, and copies the VBIOS image starting at `bios_start`. */
int nv_rs_gsp_read_vbios(struct nv_rs_pci *pci, u8 *dst, size_t max_bytes,
			 size_t *out_bytes)
{
	u16 sig16 = 0;
	size_t bios_start = 0, off = 0, total = 0;
	int err, img;

	if (!pci || !dst || max_bytes < 512 || !out_bytes)
		return -EINVAL;
	*out_bytes = 0;
	if (nv_rs_pci_is_removed(pci))
		return -ENODEV;

	err = prom_read_u16(pci, 0, &sig16);
	if (err || !is_vbios_rom_sig(sig16)) {
		if (!err) {
			u32 w0 = 0, w1 = 0, w2 = 0;
			err = prom_read_u32(pci, 0, &w0);
			if (!err)
				err = prom_read_u32(pci, 4, &w1);
			if (!err)
				err = prom_read_u32(pci, 8, &w2);
			if (!err && w0 == 0x4947564eU) { /* "NVGI" */
				u8 ver = (u8)((w1 >> 8) & 0xffU);
				u32 start32 = 0;
				if (ver == 1 || ver == 2) {
					size_t ptr_off = ((w1 >> 16) & 0x7fffU) + 4U;
					err = prom_read_u32(pci, ptr_off, &start32);
				} else if (ver == 3) {
					u32 rfrd_base = 0, rfrd_sig = 0;
					err = prom_read_u32(pci, w2 & 0xfffffU, &rfrd_base);
					if (!err)
						err = prom_read_u32(pci, (size_t)rfrd_base + 0x1000U,
								    &rfrd_sig);
					if (!err && rfrd_sig == 0x44524652U) /* "RFRD" */
						err = prom_read_u32(pci, (size_t)rfrd_base + 0x1008U,
								    &start32);
					else if (!err)
						err = -EINVAL;
				} else {
					err = -EINVAL;
				}
				if (!err && (start32 & 3U) == 0 && start32 < 0x100000U) {
					bios_start = start32;
					err = prom_read_u16(pci, bios_start, &sig16);
				}
			}
		}
		if (err || !is_vbios_rom_sig(sig16))
			goto fallback_rom;
	}

	/* Walk PCI Expansion ROM images from `bios_start` honoring NPDE overrides. */
	off = bios_start;
	{
		bool walk_ok = false;

		for (img = 0; img < 16; ++img) {
			u16 pcir_rel = 0, pcir_len = 0, img_blocks = 0;
			u32 pcir_sig = 0, npde_sig = 0;
			u8 indicator = 0, last_img = 0;
			size_t pcir_off, npde_off, img_bytes;

			err = prom_read_u16(pci, off + 0x18U, &pcir_rel);
			if (err)
				goto fallback_rom;
			pcir_off = off + (size_t)pcir_rel;
			err = prom_read_u32(pci, pcir_off, &pcir_sig);
			if (err || (pcir_sig != 0x52494350U && /* "PCIR" */
				    pcir_sig != 0x5344504eU && /* "NPDS" */
				    pcir_sig != 0x53494752U)) { /* "RGIS" */
				if (!err)
					err = -EINVAL;
				goto fallback_rom;
			}
			err = prom_read_u8(pci, pcir_off + 0x15U, &indicator);
			if (err)
				goto fallback_rom;
			last_img = (indicator >> 7) & 1U;
			err = prom_read_u16(pci, pcir_off + 0x10U, &img_blocks);
			if (err)
				goto fallback_rom;
			err = prom_read_u16(pci, pcir_off + 0x0aU, &pcir_len);
			if (err)
				goto fallback_rom;

			npde_off = (pcir_off + (size_t)pcir_len + 0xfU) & ~0xfULL;
			if (prom_read_u32(pci, npde_off, &npde_sig) == 0 &&
			    npde_sig == 0x4544504eU) { /* "NPDE" */
				u16 npde_rev = 0, npde_len = 0, npde_sub = 0;
				if (prom_read_u16(pci, npde_off + 4U, &npde_rev) == 0 &&
				    (npde_rev == 0x0100U || npde_rev == 0x0101U) &&
				    prom_read_u16(pci, npde_off + 6U, &npde_len) == 0 &&
				    prom_read_u16(pci, npde_off + 8U, &npde_sub) == 0) {
					if (npde_len > 0x0aU) {
						u8 npde_ind = 0;
						if (prom_read_u8(pci, npde_off + 0x0aU,
								 &npde_ind) == 0)
							last_img = (npde_ind >> 7) & 1U;
						img_blocks = npde_sub;
					} else {
						if (img_blocks > npde_sub)
							last_img = 0;
						img_blocks = npde_sub;
					}
				}
			}

			img_bytes = (size_t)img_blocks << 9;
			if (img_bytes == 0) {
				err = -EINVAL;
				goto fallback_rom;
			}
			if (img_bytes > 0x100000U - off) {
				/* Declared image extends beyond the 1 MiB PROM aperture:
				 * fall back to the PCI Expansion ROM BAR instead of truncating. */
				err = -ERANGE;
				goto fallback_rom;
			}
			if ((off - bios_start) + img_bytes > max_bytes) {
				err = -ENOSPC;
				goto fallback_rom;
			}
			off += img_bytes;
			total = off - bios_start;
			if (last_img) {
				walk_ok = true;
				break;
			}
		}
		if (!walk_ok || total < 512) {
			err = -EINVAL;
			goto fallback_rom;
		}
	}

	for (off = 0; off + 4 <= total; off += 4) {
		u32 val = 0;
		err = nv_rs_pci_read32(pci, 0x300000ULL + bios_start + off, &val);
		if (err)
			goto fallback_rom;
		dst[off + 0] = (u8)(val & 0xff);
		dst[off + 1] = (u8)((val >> 8) & 0xff);
		dst[off + 2] = (u8)((val >> 16) & 0xff);
		dst[off + 3] = (u8)((val >> 24) & 0xff);
	}
	*out_bytes = off;
	return 0;

fallback_rom: {
	/* Fallback to PCI Expansion ROM BAR if PROM is inaccessible or fails mid-read. */
	struct pci_dev *pdev = nv_rs_pci_pdev(pci);
	size_t rom_sz = 0;
	void __iomem *rom;

	*out_bytes = 0;
	if (!pdev)
		return err ? err : -ENOENT;
	rom = pci_map_rom(pdev, &rom_sz);
	if (!rom || rom_sz < 512) {
		if (rom)
			pci_unmap_rom(pdev, rom);
		return err ? err : -ENOENT;
	}
	total = min(rom_sz, max_bytes);
	memcpy_fromio(dst, rom, total);
	pci_unmap_rom(pdev, rom);
	*out_bytes = total;
	return 0;
}
}

void nv_rs_gsp_log(struct nv_rs_pci *pci, u32 stage, u32 a, u32 b)
{
	if (!pci)
		return;
	dev_info(nv_rs_pci_device(pci),
		 "nvidia_rs: gsp stage=%u a=0x%x b=0x%x\n", stage, a, b);
}
