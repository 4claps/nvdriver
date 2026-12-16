// SPDX-License-Identifier: MIT
/* Standalone RM<->UVM symbol bridge module (`nvidia_rs_uvm_bridge.ko`).
 *
 * Exports all 76 `nvUvmInterface*` symbols with exact 580.178.04 C prototypes
 * and Linux CONFIG_MODVERSIONS CRCs, forwarding every call into `nvidia_rs.ko`'s
 * Rust `nv_rs_uvm_iface_*` state machine. */
#include <linux/dma-mapping.h>
#include <linux/io.h>
#include <linux/module.h>
#include <linux/mm.h>
#include <linux/overflow.h>
#include <linux/pci.h>
#include <linux/string.h>
#include <linux/types.h>
#include <linux/version.h>
#include <linux/vmalloc.h>
#include <linux/workqueue.h>

#include "nv_uvm_abi.h"

/* Imported from nvidia_rs.ko (all 76 Rust UVM interface handlers). */
extern u32 nv_rs_uvm_iface_register_uvm_callbacks(size_t ops_cookie);
extern void nv_rs_uvm_iface_deregister_uvm_ops(void);
extern u32 nv_rs_uvm_iface_register_gpu(const u8 *uuid, void *out_info);
extern void nv_rs_uvm_iface_unregister_gpu(const u8 *uuid);
extern u32 nv_rs_uvm_iface_session_create(u64 *session_out, void *platform_out);
extern u32 nv_rs_uvm_iface_session_destroy(u64 session);
extern void nv_rs_uvm_iface_release_session_completions(void);
extern u32 nv_rs_uvm_iface_device_create(u64 session, const u8 *uuid, u64 *device_out);
extern void nv_rs_uvm_iface_device_destroy(u64 device);
extern u32 nv_rs_uvm_iface_get_gpu_info(const u8 *uuid, const void *client_info, void *out_info);
extern u32 nv_rs_uvm_iface_get_fb_info(u64 device, void *out_info);
extern u32 nv_rs_uvm_iface_get_ecc_info(u64 device, void *out_info);
extern u32 nv_rs_uvm_iface_get_nvlink_info(u64 device, void *out_info);
extern u32 nv_rs_uvm_iface_query_caps(u64 device, void *out_caps);
extern u32 nv_rs_uvm_iface_query_copy_engines_caps(u64 device, void *out_caps);
extern u32 nv_rs_uvm_iface_memory_alloc_fb(u64 va_space, u64 length, u64 *gpu_va_out, void *alloc_info);
extern u32 nv_rs_uvm_iface_memory_alloc_sys(u64 va_space, u64 length, const u64 *page_phys_list, u64 page_count, u64 *gpu_va_out, void *alloc_info, size_t cpu_ptr);
extern void nv_rs_uvm_iface_memory_free(u64 va_space, u64 gpu_va);
extern u32 nv_rs_uvm_iface_service_device_interrupts_rm(u64 device);
extern u32 nv_rs_uvm_iface_own_page_fault_intr(u64 device, bool own);
extern u32 nv_rs_uvm_iface_address_space_create(u64 device, u64 va_base, u64 va_size, bool enable_ats, u64 *va_space_out, void *info_out);
extern u32 nv_rs_uvm_iface_address_space_destroy(u64 va_space);
extern u32 nv_rs_uvm_iface_set_page_directory(u64 va_space, u64 phys_address, u32 num_entries, bool vidmem_aperture, u32 pasid, u64 *dma_addr_out);
extern u32 nv_rs_uvm_iface_unset_page_directory(u64 va_space);
extern u32 nv_rs_uvm_iface_p2p_object_create(u64 dev1, u64 dev2, u32 *p2p_handle_out);
extern u32 nv_rs_uvm_iface_p2p_object_destroy(u64 session, u32 p2p_handle);
extern u32 nv_rs_uvm_iface_tsg_allocate(u64 va_space, const void *params, u64 *tsg_out);
extern u32 nv_rs_uvm_iface_tsg_destroy(u64 tsg);
extern u32 nv_rs_uvm_iface_channel_allocate(u64 tsg, const void *params, u64 userd_phys, u64 gpfifo_phys, u64 gpfifo_bytes, u64 *channel_out, u32 *hw_runlist_out, u32 *hw_chid_out, u64 *bar0_vaddr_out);
extern u32 nv_rs_uvm_iface_channel_destroy(u64 channel);
extern u32 nv_rs_uvm_iface_filter_live_channels(const u64 *handles, size_t count, u8 *live_out);
extern u32 nv_rs_uvm_iface_retain_channel_pages(u64 channel, size_t userd_cpu, size_t userd_size,
					       size_t gpfifo_cpu, size_t gpfifo_size);
extern u32 nv_rs_uvm_iface_paging_channel_allocate(u64 device, const void *params, u64 *channel_out);
extern u32 nv_rs_uvm_iface_paging_channel_destroy(u64 channel);
extern u32 nv_rs_uvm_iface_toggle_prefetch_faults(u64 device, bool enable);
extern void nv_rs_uvm_iface_report_fatal_error(u32 error);
extern u32 nv_rs_uvm_iface_init_access_cntr_info(u64 device, void *out_info);
extern u32 nv_rs_uvm_iface_destroy_access_cntr_info(u64 device, u32 handle);
extern u32 nv_rs_uvm_iface_enable_access_cntr(u64 device, u32 handle, const void *config);
extern u32 nv_rs_uvm_iface_disable_access_cntr(u64 device, u32 handle);
extern u32 nv_rs_uvm_iface_flush_replayable_fault_buffer(u64 device);
extern u32 nv_rs_uvm_iface_has_pending_non_replayable_faults(u64 device, bool *out_pending);
extern u32 nv_rs_uvm_iface_dup_address_space(u64 device, u32 user_client, u32 user_va_space, u64 *va_space_out, void *info_out);
extern u32 nv_rs_uvm_iface_dup_allocation(u64 src_va_space, u64 src_address, u64 dst_va_space, u64 dst_va_alignment, u64 *dst_address_out);
extern u32 nv_rs_uvm_iface_dup_memory(u64 device, u32 user_client, u32 user_memory, u32 *duped_handle_out, u32 *kind_out, u8 *sysmem_out, u8 *dev_desc_out, u8 *contig_out, u64 *page_size_out, u64 *phys_addr_out, u64 *size_out, u8 *uuid_out);
extern u32 nv_rs_uvm_iface_free_duped_handle(u64 device, u32 duped_handle);
extern u32 nv_rs_uvm_iface_memory_cpu_map(u64 va_space, u64 gpu_va, u64 length, u64 *cpu_ptr_out);
extern u32 nv_rs_uvm_iface_memory_cpu_unmap(u64 va_space, u64 cpu_ptr);
extern u32 nv_rs_uvm_iface_retain_channel(u64 va_space, u32 user_client, u32 user_channel, u64 *retained_out, u64 *inst_base_out, u32 *runlist_out, u32 *chid_out, u32 *tsg_id_out, u32 *engine_type_out, u64 *ctx_vram_out, u64 *ctx_size_out, u8 *uuid_out);
extern u32 nv_rs_uvm_iface_bind_channel_resources(u64 retained_channel, const u32 *resource_ids, const u64 *resource_vas, u32 count);
extern u32 nv_rs_uvm_iface_stop_channel(u64 retained_channel, bool immediate);
extern u32 nv_rs_uvm_iface_release_channel(u64 retained_channel);
extern u32 nv_rs_uvm_iface_paging_channels_map(u64 src_va_space, u64 src_address, u64 device, u64 *dst_address_out);
extern u32 nv_rs_uvm_iface_paging_channels_unmap(u64 src_va_space, u64 device);
extern u32 nv_rs_uvm_iface_paging_channel_push_stream(u64 channel, const u8 *method_stream, size_t method_stream_size);
extern u32 nv_rs_uvm_iface_report_non_replayable_fault(u64 device);
extern u32 nv_rs_uvm_iface_get_non_replayable_faults(u64 device, u32 *count_out);
extern u32 nv_rs_uvm_iface_get_pma_object(u64 device, u64 *pma_out);
extern u32 nv_rs_uvm_iface_pma_register_eviction_callbacks(size_t cookie);
extern void nv_rs_uvm_iface_pma_unregister_eviction_callbacks(void);
extern u32 nv_rs_uvm_iface_init_fault_info(u64 device, u32 *replayable_sz_out, u32 *non_replayable_sz_out, u64 *bar0_vaddr_out, u64 *ring_cpu_out, u32 *handle_out);
extern u32 nv_rs_uvm_iface_destroy_fault_info(u64 device);
extern u32 nv_rs_uvm_iface_get_external_alloc_ptes(u64 va_space, u32 duped_handle, u64 offset, u64 size, u32 caching_type, u32 mapping_type, u32 format_type, u64 mapping_page_size, u64 *pte_buf, u64 pte_buf_bytes, u64 *num_written_out, u64 *num_remaining_out);
extern u32 nv_rs_uvm_iface_get_external_alloc_phys_addrs(u64 va_space, u32 duped_handle, u64 offset, u64 size, u32 mapping_type, u64 mapping_page_size, u64 *phys_buf, u64 phys_buf_bytes, u64 *num_written_out, u64 *num_remaining_out);
extern u32 nv_rs_uvm_iface_get_channel_resource_ptes(u64 va_space, u64 resource_descriptor, u64 offset, u64 size, u64 mapping_page_size, u64 *pte_buf, u64 pte_buf_bytes, u64 *num_written_out, u64 *num_remaining_out);
extern u32 nv_rs_uvm_iface_pma_alloc_pages(u64 pma, u64 page_size, u64 *out_pages, size_t page_count);
extern u32 nv_rs_uvm_iface_pma_pin_pages(u64 pma, const u64 *pages_ptr, size_t page_count, u64 page_size);
extern u32 nv_rs_uvm_iface_pma_free_pages(u64 pma, const u64 *pages_ptr, size_t page_count, u64 page_size);
extern u32 nv_rs_uvm_iface_csl_init_context(u64 channel, u64 *csl_ctx_out);
extern u32 nv_rs_uvm_iface_deinit_csl_context(u64 csl_ctx);
extern u32 nv_rs_uvm_iface_csl_rotate_key(const u64 *ctx_handles, size_t count);
extern u32 nv_rs_uvm_iface_csl_rotate_iv(u64 csl_ctx);
extern u32 nv_rs_uvm_iface_csl_increment_iv(u64 csl_ctx, u64 increment, u64 *new_iv_out);
extern u32 nv_rs_uvm_iface_csl_query_message_pool(u64 csl_ctx, u64 *remaining_out);
extern u32 nv_rs_uvm_iface_csl_log_encryption(u64 csl_ctx, u32 buffer_size);
extern u32 nv_rs_uvm_iface_csl_encrypt(u64 csl_ctx, const u8 *input, u8 *output, size_t len);
extern u32 nv_rs_uvm_iface_csl_decrypt(u64 csl_ctx, const u8 *input, u8 *output, size_t len);
extern u32 nv_rs_uvm_iface_get_p2p_caps(u64 dev_a, u64 dev_b, void *out_caps);
extern u32 nv_rs_uvm_iface_csl_sign(u64 csl_ctx, const u8 *input, size_t len, u8 *auth_tag_out);
/* R620 nvUvmInterface* extensions (5 new symbols). */
extern u32 nv_rs_uvm_iface_access_bits_buf_alloc(u64 device, u64 *handle_out,
						 u8 *dirty_out, u32 *granularity_out,
						 u64 *enabled_mask_out);
extern u32 nv_rs_uvm_iface_access_bits_buf_free(u64 device, u64 handle);
extern u32 nv_rs_uvm_iface_access_bits_buf_dump(u64 device, u64 handle, u32 mode,
						u64 *current_bits_out, u32 *count_out);
extern u32 nv_rs_uvm_iface_register_uvm_events(size_t cookie);
extern void nv_rs_uvm_iface_deregister_uvm_events(void);

static UvmPmaStatistics g_pma_stats;
static bool debug_trace;
module_param(debug_trace, bool, 0644);
#define UVM_TRACE(fmt, ...) do { if (debug_trace) pr_info("uvm_bridge: " fmt "\n", ##__VA_ARGS__); } while (0)

#define MAX_BRIDGE_GPUS             32
#define NV_RS_BRIDGE_MAX_DEVS       64
#define NV_RS_BRIDGE_MAX_VAS        64
#define NV_RS_BRIDGE_MAX_TSGS       128
#define NV_RS_BRIDGE_MAX_MEM_ALLOCS 1024
#define NV_RS_BRIDGE_MAX_CHANNELS   256

struct nv_rs_bridge_gpu {
	bool registered;
	u32 refcount;
	NvProcessorUuid uuid;
	u64 bar0_vaddr;
	u32 last_pi0[16];
};

struct nv_rs_bridge_handle_gpu {
	bool used;
	u64 handle;
	int gpu_idx;
};

struct nv_rs_bridge_mem {
	bool used;
	bool pages_exact;
	u64 va_space;
	u64 gpu_va;
	void *cpu_ptr;
	size_t alloc_size;
};

struct nv_rs_bridge_chan_pages {
	void *userd_cpu;
	size_t userd_size;
	void *gpfifo_cpu;
	size_t gpfifo_size;
};

struct nv_rs_bridge_chan {
	bool used;
	u64 handle;
	u32 work_submit;
	NvNotification error_notifier;
	struct nv_rs_bridge_chan_pages pages;
};

static DEFINE_MUTEX(g_bridge_lock);
static DEFINE_MUTEX(g_bridge_chan_publish_lock);
static struct nv_rs_bridge_gpu g_bridge_gpus[MAX_BRIDGE_GPUS];
static struct nv_rs_bridge_handle_gpu g_bridge_devs[NV_RS_BRIDGE_MAX_DEVS];
static struct nv_rs_bridge_handle_gpu g_bridge_vas[NV_RS_BRIDGE_MAX_VAS];
static struct nv_rs_bridge_handle_gpu g_bridge_tsgs[NV_RS_BRIDGE_MAX_TSGS];
static struct nv_rs_bridge_mem g_bridge_mems[NV_RS_BRIDGE_MAX_MEM_ALLOCS];
static struct nv_rs_bridge_chan g_bridge_chans[NV_RS_BRIDGE_MAX_CHANNELS];

static atomic_t g_pbdma_poll_active = ATOMIC_INIT(0);
static struct UvmOpsUvmEvents g_uvm_ops;
static atomic_t g_uvm_ops_valid = ATOMIC_INIT(0);

static void bridge_pbdma_poll_fn(struct work_struct *w);
static DECLARE_DELAYED_WORK(g_pbdma_work, bridge_pbdma_poll_fn);

static int bridge_gpu_find_locked(const NvProcessorUuid *uuid)
{
	int i;

	for (i = 0; i < MAX_BRIDGE_GPUS; i++) {
		if (g_bridge_gpus[i].registered &&
		    memcmp(g_bridge_gpus[i].uuid.uuid, uuid->uuid, sizeof(uuid->uuid)) == 0)
			return i;
	}
	return -1;
}

static void bridge_handle_map_set(struct nv_rs_bridge_handle_gpu *tbl, int cap, u64 handle, int gpu_idx)
{
	int i;

	if (gpu_idx < 0 || gpu_idx >= MAX_BRIDGE_GPUS)
		return;
	mutex_lock(&g_bridge_lock);
	for (i = 0; i < cap; i++) {
		if (tbl[i].used && tbl[i].handle == handle) {
			tbl[i].gpu_idx = gpu_idx;
			mutex_unlock(&g_bridge_lock);
			return;
		}
	}
	for (i = 0; i < cap; i++) {
		if (!tbl[i].used) {
			tbl[i].used = true;
			tbl[i].handle = handle;
			tbl[i].gpu_idx = gpu_idx;
			break;
		}
	}
	mutex_unlock(&g_bridge_lock);
}

static int bridge_handle_map_get(const struct nv_rs_bridge_handle_gpu *tbl, int cap, u64 handle)
{
	int i, idx = -1;

	mutex_lock(&g_bridge_lock);
	for (i = 0; i < cap; i++) {
		if (tbl[i].used && tbl[i].handle == handle) {
			idx = tbl[i].gpu_idx;
			break;
		}
	}
	mutex_unlock(&g_bridge_lock);
	return idx;
}

static void bridge_handle_map_del(struct nv_rs_bridge_handle_gpu *tbl, int cap, u64 handle)
{
	int i;

	mutex_lock(&g_bridge_lock);
	for (i = 0; i < cap; i++) {
		if (tbl[i].used && tbl[i].handle == handle) {
			tbl[i].used = false;
			tbl[i].handle = 0;
			tbl[i].gpu_idx = -1;
			break;
		}
	}
	mutex_unlock(&g_bridge_lock);
}

static void bridge_gpu_set_bar0(int gpu_idx, u64 bar0_vaddr)
{
	bool start_poll = false;

	if (bar0_vaddr == 0 || gpu_idx < 0 || gpu_idx >= MAX_BRIDGE_GPUS)
		return;
	mutex_lock(&g_bridge_lock);
	if (g_bridge_gpus[gpu_idx].registered) {
		g_bridge_gpus[gpu_idx].bar0_vaddr = bar0_vaddr;
		start_poll = true;
	}
	mutex_unlock(&g_bridge_lock);
	if (start_poll && !atomic_xchg(&g_pbdma_poll_active, 1))
		schedule_delayed_work(&g_pbdma_work, 1);
}

/* Dedicated scratch list for the single non-reentrant delayed_work poller so
 * bridge_pbdma_poll_fn stays well within the 1024-byte kernel stack budget. */
static struct {
	NvProcessorUuid uuid;
	u64 bar0;
	int idx;
} g_pbdma_poll_active_gpus[MAX_BRIDGE_GPUS];

static void bridge_pbdma_poll_fn(struct work_struct *w)
{
	int count = 0;
	int k;

	(void)w;
	if (!atomic_read(&g_pbdma_poll_active))
		return;

	mutex_lock(&g_bridge_lock);
	for (k = 0; k < MAX_BRIDGE_GPUS; k++) {
		if (g_bridge_gpus[k].registered && g_bridge_gpus[k].bar0_vaddr != 0) {
			g_pbdma_poll_active_gpus[count].uuid = g_bridge_gpus[k].uuid;
			g_pbdma_poll_active_gpus[count].bar0 = g_bridge_gpus[k].bar0_vaddr;
			g_pbdma_poll_active_gpus[count].idx = k;
			count++;
		}
	}
	mutex_unlock(&g_bridge_lock);

	for (k = 0; k < count; k++) {
		void __iomem *b = (void __iomem *)(uintptr_t)g_pbdma_poll_active_gpus[k].bar0;
		u32 pbdma_id = readl(b + 0x25a0);
		u32 i;

		if (pbdma_id == U32_MAX)
			continue;
		if (pbdma_id) {
			for (i = 0; i < 16; i++) {
				if (pbdma_id & (1u << i)) {
					u32 pi0 = readl(b + 0x40108 + i * 0x2000);
					if (pi0 == U32_MAX)
						continue;
					if (pi0 & 0x00800000u) {
						/* Acknowledge PBDMA SW_METHOD (e.g. GP100_UVM_SW 0xc076
						 * SET_OBJECT on subchannel 5) by clearing METHOD0.VALID
						 * and W1Cing NV_PPBDMA_INTR_0_DEVICE (bit 23). */
						u32 pm0 = readl(b + 0x400c0 + i * 0x2000);
						if (pm0 != U32_MAX) {
							writel(pm0 & ~0x80000000u, b + 0x400c0 + i * 0x2000);
							writel(0x00800000u, b + 0x40108 + i * 0x2000);
						}
					} else if (pi0 && debug_trace) {
						if (pi0 != READ_ONCE(g_bridge_gpus[g_pbdma_poll_active_gpus[k].idx].last_pi0[i])) {
							WRITE_ONCE(g_bridge_gpus[g_pbdma_poll_active_gpus[k].idx].last_pi0[i], pi0);
							pr_info("uvm_bridge: GPU[%d] PBDMA[%u] intr0=0x%x fifo_intr=0x%x m0=0x%x d0=0x%x\n",
								g_pbdma_poll_active_gpus[k].idx, i, pi0, readl(b + 0x2100),
								readl(b + 0x400c0 + i * 0x2000),
								readl(b + 0x400c4 + i * 0x2000));
						}
					}
				}
			}
		}
		/* Dispatch GV100 replayable MMU page fault notifications to stock nvidia-uvm.ko's
		 * registered isrTopHalf callback whenever fault buffer GET != PUT or the replayable
		 * fault interrupt bit (0x08000000 in 0x100a20) is asserted. */
		if (atomic_read(&g_uvm_ops_valid)) {
			smp_rmb();
			if (g_uvm_ops.isrTopHalf) {
				u32 fget = readl(b + 0x100e40);
				u32 fput = readl(b + 0x100e44);
				u32 pmc_mmu = readl(b + 0x100a20);
				if (fget != U32_MAX && fput != U32_MAX && pmc_mmu != U32_MAX &&
				    (fget != fput || (pmc_mmu & 0x08000000u))) {
					g_uvm_ops.isrTopHalf(&g_pbdma_poll_active_gpus[k].uuid);
				}
			}
		}
	}
	if (atomic_read(&g_pbdma_poll_active))
		schedule_delayed_work(&g_pbdma_work, 1);
}

static int bridge_mem_insert(u64 va_space, u64 gpu_va, void *cpu_ptr, size_t alloc_size, bool pages_exact)
{
	int i;

	mutex_lock(&g_bridge_lock);
	for (i = 0; i < NV_RS_BRIDGE_MAX_MEM_ALLOCS; i++) {
		if (!g_bridge_mems[i].used) {
			g_bridge_mems[i].used = true;
			g_bridge_mems[i].pages_exact = pages_exact;
			g_bridge_mems[i].va_space = va_space;
			g_bridge_mems[i].gpu_va = gpu_va;
			g_bridge_mems[i].cpu_ptr = cpu_ptr;
			g_bridge_mems[i].alloc_size = alloc_size;
			mutex_unlock(&g_bridge_lock);
			return 0;
		}
	}
	mutex_unlock(&g_bridge_lock);
	return -ENOMEM;
}

static void *bridge_mem_find(u64 va_space, u64 gpu_va)
{
	int i;
	void *ptr = NULL;

	mutex_lock(&g_bridge_lock);
	for (i = 0; i < NV_RS_BRIDGE_MAX_MEM_ALLOCS; i++) {
		if (g_bridge_mems[i].used &&
		    g_bridge_mems[i].va_space == va_space &&
		    g_bridge_mems[i].gpu_va == gpu_va) {
			ptr = g_bridge_mems[i].cpu_ptr;
			break;
		}
	}
	mutex_unlock(&g_bridge_lock);
	return ptr;
}

static void bridge_mem_remove(u64 va_space, u64 gpu_va)
{
	int i;
	void *ptr = NULL;
	size_t sz = 0;
	bool exact = false;

	mutex_lock(&g_bridge_lock);
	for (i = 0; i < NV_RS_BRIDGE_MAX_MEM_ALLOCS; i++) {
		if (g_bridge_mems[i].used &&
		    g_bridge_mems[i].va_space == va_space &&
		    g_bridge_mems[i].gpu_va == gpu_va) {
			ptr = g_bridge_mems[i].cpu_ptr;
			sz = g_bridge_mems[i].alloc_size;
			exact = g_bridge_mems[i].pages_exact;
			g_bridge_mems[i].used = false;
			g_bridge_mems[i].cpu_ptr = NULL;
			break;
		}
	}
	mutex_unlock(&g_bridge_lock);
	if (ptr) {
		if (exact)
			free_pages_exact(ptr, sz);
		else
			kvfree(ptr);
	}
}

static struct nv_rs_bridge_chan *bridge_chan_reserve(void)
{
	int i;

	mutex_lock(&g_bridge_lock);
	for (i = 0; i < NV_RS_BRIDGE_MAX_CHANNELS; i++) {
		struct nv_rs_bridge_chan *bc = &g_bridge_chans[i];

		if (!bc->used) {
			memset(bc, 0, sizeof(*bc));
			bc->used = true;
			mutex_unlock(&g_bridge_lock);
			return bc;
		}
	}
	mutex_unlock(&g_bridge_lock);
	return NULL;
}

static void bridge_chan_free_pages(struct nv_rs_bridge_chan_pages pages)
{
	if (pages.userd_cpu)
		free_pages_exact(pages.userd_cpu, pages.userd_size);
	if (pages.gpfifo_cpu)
		free_pages_exact(pages.gpfifo_cpu, pages.gpfifo_size);
}

static struct nv_rs_bridge_chan_pages bridge_chan_detach_locked(struct nv_rs_bridge_chan *bc)
{
	struct nv_rs_bridge_chan_pages pages = bc->pages;

	bc->pages  = (struct nv_rs_bridge_chan_pages){};
	bc->used   = false;
	bc->handle = 0;
	return pages;
}

static void bridge_chan_free(u64 handle)
{
	struct nv_rs_bridge_chan_pages pages = {};
	int i;

	mutex_lock(&g_bridge_lock);
	for (i = 0; i < NV_RS_BRIDGE_MAX_CHANNELS; i++) {
		struct nv_rs_bridge_chan *bc = &g_bridge_chans[i];

		if (bc->used && bc->handle == handle) {
			pages = bridge_chan_detach_locked(bc);
			break;
		}
	}
	mutex_unlock(&g_bridge_lock);
	bridge_chan_free_pages(pages);
}

enum { NV_RS_BRIDGE_CHANNEL_ACTIVE = 1 };

static void bridge_chan_handoff_retiring(void)
{
	u64 handles[16];
	u8 live[ARRAY_SIZE(handles)];
	unsigned int indices[ARRAY_SIZE(handles)];
	unsigned int i = 0;

	mutex_lock(&g_bridge_chan_publish_lock);
	while (i < ARRAY_SIZE(g_bridge_chans)) {
		unsigned int count = 0, k;

		mutex_lock(&g_bridge_lock);
		for (; i < ARRAY_SIZE(g_bridge_chans) && count < ARRAY_SIZE(handles); i++) {
			const struct nv_rs_bridge_chan *bc = &g_bridge_chans[i];

			if (bc->used && bc->handle != 0) {
				indices[count] = i;
				handles[count] = bc->handle;
				count++;
			}
		}
		mutex_unlock(&g_bridge_lock);

		if (!count || nv_rs_uvm_iface_filter_live_channels(handles, count, live) != NV_OK)
			break;

		for (k = 0; k < count; k++) {
			struct nv_rs_bridge_chan_pages pages = {};
			struct nv_rs_bridge_chan *bc = &g_bridge_chans[indices[k]];

			if (live[k] == NV_RS_BRIDGE_CHANNEL_ACTIVE)
				continue;
			mutex_lock(&g_bridge_lock);
			if (bc->used && bc->handle == handles[k])
				pages = bridge_chan_detach_locked(bc);
			mutex_unlock(&g_bridge_lock);
			if (pages.userd_cpu)
				nv_rs_uvm_iface_retain_channel_pages(handles[k], (size_t)pages.userd_cpu, pages.userd_size,
								   (size_t)pages.gpfifo_cpu, pages.gpfifo_size);
		}
	}
	mutex_unlock(&g_bridge_chan_publish_lock);
}

static inline u64 h2u(const void *p) { return (u64)(uintptr_t)p; }
static inline void *u2h(u64 v) { return (void *)(uintptr_t)v; }

#include "uvm_bridge_exports.h"

NV_STATUS nvUvmInterfaceRegisterUvmCallbacks(struct UvmOpsUvmEvents *importedUvmOps)
{
	NV_STATUS st;

	if (!importedUvmOps)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_register_uvm_callbacks((size_t)(uintptr_t)importedUvmOps);
	if (st == NV_OK) {
		g_uvm_ops = *importedUvmOps;
		smp_wmb();
		atomic_set(&g_uvm_ops_valid, 1);
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceRegisterUvmCallbacks);

void nvUvmInterfaceDeRegisterUvmOps(void)
{
	atomic_set(&g_uvm_ops_valid, 0);
	atomic_set(&g_pbdma_poll_active, 0);
	cancel_delayed_work_sync(&g_pbdma_work);
	memset(&g_uvm_ops, 0, sizeof(g_uvm_ops));
	nv_rs_uvm_iface_deregister_uvm_ops();
}
EXPORT_SYMBOL(nvUvmInterfaceDeRegisterUvmOps);

NV_STATUS nvUvmInterfaceRegisterGpu(const NvProcessorUuid *gpuUuid, UvmGpuPlatformInfo *gpuInfo)
{
	NV_STATUS st;
	int i, idx;

	if (!gpuUuid || !gpuInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_register_gpu(gpuUuid->uuid, gpuInfo);
	if (st == NV_OK) {
		if (gpuInfo->pci_dev && gpuInfo->dma_addressable_limit > DMA_BIT_MASK(32))
			(void)dma_set_mask_and_coherent(&gpuInfo->pci_dev->dev,
							gpuInfo->dma_addressable_limit);
		mutex_lock(&g_bridge_lock);
		idx = bridge_gpu_find_locked(gpuUuid);
		if (idx >= 0) {
			if (g_bridge_gpus[idx].refcount < U32_MAX)
				g_bridge_gpus[idx].refcount++;
		} else {
			for (i = 0; i < MAX_BRIDGE_GPUS; i++) {
				if (!g_bridge_gpus[i].registered) {
					memset(&g_bridge_gpus[i], 0, sizeof(g_bridge_gpus[i]));
					g_bridge_gpus[i].registered = true;
					g_bridge_gpus[i].refcount = 1;
					g_bridge_gpus[i].uuid = *gpuUuid;
					break;
				}
			}
		}
		mutex_unlock(&g_bridge_lock);
	}
	UVM_TRACE("RegisterGpu -> st=0x%x", st);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceRegisterGpu);

void nvUvmInterfaceUnregisterGpu(const NvProcessorUuid *gpuUuid)
{
	int i, idx;
	bool became_inactive = false;
	bool any_active = false;

	if (!gpuUuid)
		return;
	UVM_TRACE("UnregisterGpu");
	mutex_lock(&g_bridge_lock);
	idx = bridge_gpu_find_locked(gpuUuid);
	if (idx >= 0) {
		if (g_bridge_gpus[idx].refcount > 1) {
			g_bridge_gpus[idx].refcount--;
		} else {
			g_bridge_gpus[idx].refcount = 0;
			g_bridge_gpus[idx].registered = false;
			g_bridge_gpus[idx].bar0_vaddr = 0;
			became_inactive = true;
		}
	}
	for (i = 0; i < MAX_BRIDGE_GPUS; i++) {
		if (g_bridge_gpus[i].registered && g_bridge_gpus[i].bar0_vaddr != 0)
			any_active = true;
	}
	mutex_unlock(&g_bridge_lock);

	if (became_inactive) {
		if (!any_active) {
			atomic_set(&g_pbdma_poll_active, 0);
			cancel_delayed_work_sync(&g_pbdma_work);
		} else {
			flush_delayed_work(&g_pbdma_work);
		}
	}
	nv_rs_uvm_iface_unregister_gpu(gpuUuid->uuid);
}
EXPORT_SYMBOL(nvUvmInterfaceUnregisterGpu);

NV_STATUS nvUvmInterfaceSessionCreate(uvmGpuSessionHandle *session, UvmPlatformInfo *platformInfo)
{
	u64 h = 0;
	NV_STATUS st;

	if (!session || !platformInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_session_create(&h, platformInfo);
	if (st == NV_OK)
		*session = (uvmGpuSessionHandle)u2h(h);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceSessionCreate);

NV_STATUS nvUvmInterfaceSessionDestroy(uvmGpuSessionHandle session)
{
	NV_STATUS st = nv_rs_uvm_iface_session_destroy(h2u(session));

	bridge_chan_handoff_retiring();
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceSessionDestroy);

NV_STATUS nvUvmInterfaceDeviceCreate(uvmGpuSessionHandle session,
				     const UvmGpuInfo *pGpuInfo,
				     const NvProcessorUuid *gpuUuid,
				     uvmGpuDeviceHandle *device,
				     NvBool bCreateSmcPartition)
{
	u64 h = 0;
	NV_STATUS st;

	(void)pGpuInfo;
	(void)bCreateSmcPartition;
	if (!gpuUuid || !device)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_device_create(h2u(session), gpuUuid->uuid, &h);
	if (st == NV_OK) {
		int gpu_idx;

		*device = (uvmGpuDeviceHandle)u2h(h);
		mutex_lock(&g_bridge_lock);
		gpu_idx = bridge_gpu_find_locked(gpuUuid);
		mutex_unlock(&g_bridge_lock);
		bridge_handle_map_set(g_bridge_devs, NV_RS_BRIDGE_MAX_DEVS, h, gpu_idx);
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceDeviceCreate);

void nvUvmInterfaceDeviceDestroy(uvmGpuDeviceHandle device)
{
	bridge_handle_map_del(g_bridge_devs, NV_RS_BRIDGE_MAX_DEVS, h2u(device));
	nv_rs_uvm_iface_device_destroy(h2u(device));
	bridge_chan_handoff_retiring();
}
EXPORT_SYMBOL(nvUvmInterfaceDeviceDestroy);

NV_STATUS nvUvmInterfaceDupAddressSpace(uvmGpuDeviceHandle device,
					NvHandle hUserClient,
					NvHandle hUserVASpace,
					uvmGpuAddressSpaceHandle *vaSpace,
					UvmGpuAddressSpaceInfo *vaSpaceInfo)
{
	u64 h = 0;
	NV_STATUS st;

	if (!vaSpace || !vaSpaceInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_dup_address_space(h2u(device), hUserClient, hUserVASpace, &h, vaSpaceInfo);
	if (st == NV_OK) {
		int gpu_idx = bridge_handle_map_get(g_bridge_devs, NV_RS_BRIDGE_MAX_DEVS, h2u(device));

		*vaSpace = (uvmGpuAddressSpaceHandle)u2h(h);
		bridge_handle_map_set(g_bridge_vas, NV_RS_BRIDGE_MAX_VAS, h, gpu_idx);
	}
	UVM_TRACE("DupAddressSpace(dev=0x%llx, cli=0x%x, vas=0x%x) -> st=0x%x h=0x%llx",
		  h2u(device), hUserClient, hUserVASpace, st, h);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceDupAddressSpace);

NV_STATUS nvUvmInterfaceAddressSpaceCreate(uvmGpuDeviceHandle device,
					   unsigned long long vaBase,
					   unsigned long long vaSize,
					   NvBool enableAts,
					   uvmGpuAddressSpaceHandle *vaSpace,
					   UvmGpuAddressSpaceInfo *vaSpaceInfo)
{
	u64 h = 0;
	NV_STATUS st;

	if (!vaSpace || !vaSpaceInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_address_space_create(h2u(device), vaBase, vaSize, !!enableAts, &h, vaSpaceInfo);
	if (st == NV_OK) {
		int gpu_idx = bridge_handle_map_get(g_bridge_devs, NV_RS_BRIDGE_MAX_DEVS, h2u(device));

		*vaSpace = (uvmGpuAddressSpaceHandle)u2h(h);
		bridge_handle_map_set(g_bridge_vas, NV_RS_BRIDGE_MAX_VAS, h, gpu_idx);
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceAddressSpaceCreate);

void nvUvmInterfaceAddressSpaceDestroy(uvmGpuAddressSpaceHandle vaSpace)
{
	bridge_handle_map_del(g_bridge_vas, NV_RS_BRIDGE_MAX_VAS, h2u(vaSpace));
	(void)nv_rs_uvm_iface_address_space_destroy(h2u(vaSpace));
	bridge_chan_handoff_retiring();
}
EXPORT_SYMBOL(nvUvmInterfaceAddressSpaceDestroy);

NV_STATUS nvUvmInterfaceMemoryAllocFB(uvmGpuAddressSpaceHandle vaSpace,
				      NvLength length,
				      UvmGpuPointer *gpuPointer,
				      UvmGpuAllocInfo *allocInfo)
{
	NV_STATUS st;
	void *cpu_ptr;

	st = nv_rs_uvm_iface_memory_alloc_fb(h2u(vaSpace), length, gpuPointer, allocInfo);
	if (st == NV_OK && gpuPointer && length > 0) {
		cpu_ptr = kvzalloc((size_t)length, GFP_KERNEL);
		if (!cpu_ptr || bridge_mem_insert(h2u(vaSpace), *gpuPointer, cpu_ptr, (size_t)length, false) != 0) {
			kvfree(cpu_ptr);
			nv_rs_uvm_iface_memory_free(h2u(vaSpace), *gpuPointer);
			return 0x51U; /* NV_ERR_NO_MEMORY */
		}
	}
	UVM_TRACE("MemoryAllocFB(vas=0x%llx, len=0x%llx) -> st=0x%x va=0x%llx",
		  h2u(vaSpace), (u64)length, st, gpuPointer ? *gpuPointer : 0ULL);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceMemoryAllocFB);

NV_STATUS nvUvmInterfaceMemoryAllocSys(uvmGpuAddressSpaceHandle vaSpace,
				       NvLength length,
				       UvmGpuPointer *gpuPointer,
				       UvmGpuAllocInfo *allocInfo)
{
	const size_t uvm_page_size = 4096;
	NV_STATUS st;
	void *cpu_ptr = NULL;
	u64 *phys_arr = NULL;
	size_t alloc_sz = 0;
	u64 num_pages = 0;
	u64 i;

	if (length > 0) {
		if ((u64)length > (u64)(SIZE_MAX - PAGE_SIZE + 1))
			return NV_ERR_INVALID_ARGUMENT;
		alloc_sz = PAGE_ALIGN((size_t)length);
		if (alloc_sz == 0)
			return NV_ERR_INVALID_ARGUMENT;
		num_pages = DIV_ROUND_UP_ULL(length, uvm_page_size);
		cpu_ptr = vzalloc(alloc_sz);
		if (!cpu_ptr)
			return 0x51U; /* NV_ERR_NO_MEMORY */
		phys_arr = kvmalloc_array((size_t)num_pages, sizeof(u64), GFP_KERNEL);
		if (!phys_arr) {
			kvfree(cpu_ptr);
			return 0x51U; /* NV_ERR_NO_MEMORY */
		}
		for (i = 0; i < num_pages; i++) {
			void *p = (u8 *)cpu_ptr + i * uvm_page_size;

			phys_arr[i] = (u64)PFN_PHYS(vmalloc_to_pfn(p)) + offset_in_page(p);
		}
	}

	st = nv_rs_uvm_iface_memory_alloc_sys(h2u(vaSpace), length, phys_arr, num_pages,
                                             gpuPointer, allocInfo, (size_t)cpu_ptr);
	kvfree(phys_arr);
	if (st != NV_OK)
		return st;
	if (bridge_mem_insert(h2u(vaSpace), *gpuPointer, NULL, 0, false) != 0) {
		nv_rs_uvm_iface_memory_free(h2u(vaSpace), *gpuPointer);
		return 0x51U;
	}
	UVM_TRACE("MemoryAllocSys(vas=0x%llx, len=0x%llx) -> st=0x%x va=0x%llx",
		  h2u(vaSpace), (u64)length, st, gpuPointer ? *gpuPointer : 0ULL);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceMemoryAllocSys);

NV_STATUS nvUvmInterfaceGetP2PCaps(uvmGpuDeviceHandle device1,
				   uvmGpuDeviceHandle device2,
				   UvmGpuP2PCapsParams *p2pCapsParams)
{
	return nv_rs_uvm_iface_get_p2p_caps(h2u(device1), h2u(device2), p2pCapsParams);
}
EXPORT_SYMBOL(nvUvmInterfaceGetP2PCaps);

NV_STATUS nvUvmInterfaceGetPmaObject(uvmGpuDeviceHandle device,
				     void **pPma,
				     const UvmPmaStatistics **pPmaPubStats)
{
	u64 pma = 0;
	NV_STATUS st;

	if (!pPma || !pPmaPubStats)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_get_pma_object(h2u(device), &pma);
	if (st == NV_OK) {
		*pPma = u2h(pma);
		*pPmaPubStats = &g_pma_stats;
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceGetPmaObject);

NV_STATUS nvUvmInterfacePmaRegisterEvictionCallbacks(void *pPma,
						     uvmPmaEvictPagesCallback evictPages,
						     uvmPmaEvictRangeCallback evictRange,
						     void *callbackData)
{
	(void)pPma;
	(void)evictRange;
	(void)callbackData;
	return nv_rs_uvm_iface_pma_register_eviction_callbacks((size_t)(uintptr_t)evictPages);
}
EXPORT_SYMBOL(nvUvmInterfacePmaRegisterEvictionCallbacks);

void nvUvmInterfacePmaUnregisterEvictionCallbacks(void *pPma)
{
	(void)pPma;
	nv_rs_uvm_iface_pma_unregister_eviction_callbacks();
}
EXPORT_SYMBOL(nvUvmInterfacePmaUnregisterEvictionCallbacks);

/* UVM_PMA_ALLOCATE_CONTIGUOUS (nv_uvm_types.h:50). */
#define NV_RS_PMA_CONTIGUOUS (1u << 6)

NV_STATUS nvUvmInterfacePmaAllocPages(void *pPma,
				      NvLength pageCount,
				      NvU64 pageSize,
				      UvmPmaAllocationOptions *pPmaAllocOptions,
				      NvU64 *pPages)
{
	NV_STATUS st;

	/* A contiguous request gives one base address in pPages[0]; refuse it, as the
	 * Rust side writes pageCount entries (uvm_pmm_gpu.c:3396 passes one slot). */
	if (pPmaAllocOptions && (pPmaAllocOptions->flags & NV_RS_PMA_CONTIGUOUS) && pageCount > 1)
		return NV_ERR_NOT_SUPPORTED;
	st = nv_rs_uvm_iface_pma_alloc_pages(h2u(pPma), pageSize, pPages, (size_t)pageCount);

	if (st == NV_OK && pPmaAllocOptions)
		pPmaAllocOptions->numPagesAllocated = pageCount;
	return st;
}
EXPORT_SYMBOL(nvUvmInterfacePmaAllocPages);

NV_STATUS nvUvmInterfacePmaPinPages(void *pPma,
				    NvU64 *pPages,
				    NvLength pageCount,
				    NvU64 pageSize,
				    NvU32 flags)
{
	(void)flags;
	return nv_rs_uvm_iface_pma_pin_pages(h2u(pPma), pPages, (size_t)pageCount, pageSize);
}
EXPORT_SYMBOL(nvUvmInterfacePmaPinPages);

void nvUvmInterfaceMemoryFree(uvmGpuAddressSpaceHandle vaSpace, UvmGpuPointer gpuPointer)
{
	nv_rs_uvm_iface_memory_free(h2u(vaSpace), gpuPointer);
	bridge_mem_remove(h2u(vaSpace), gpuPointer);
}
EXPORT_SYMBOL(nvUvmInterfaceMemoryFree);

void nvUvmInterfacePmaFreePages(void *pPma,
				NvU64 *pPages,
				NvLength pageCount,
				NvU64 pageSize,
				NvU32 flags)
{
	/* Contiguous allocs of more than one page are refused above; never read past pPages[0]. */
	if ((flags & NV_RS_PMA_CONTIGUOUS) && pageCount > 1)
		return;
	(void)nv_rs_uvm_iface_pma_free_pages(h2u(pPma), pPages, (size_t)pageCount, pageSize);
}
EXPORT_SYMBOL(nvUvmInterfacePmaFreePages);

NV_STATUS nvUvmInterfaceMemoryCpuMap(uvmGpuAddressSpaceHandle vaSpace,
				     UvmGpuPointer gpuPointer,
				     NvLength length,
				     void **cpuPtr,
				     NvU64 pageSize)
{
	u64 ptr_val = 0;
	NV_STATUS st;
	void *real_ptr;

	(void)pageSize;
	if (!cpuPtr)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_memory_cpu_map(h2u(vaSpace), gpuPointer, length, &ptr_val);
	if (st == NV_OK) {
		real_ptr = bridge_mem_find(h2u(vaSpace), gpuPointer);
		*cpuPtr = real_ptr ? real_ptr : u2h(ptr_val);
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceMemoryCpuMap);

void nvUvmInterfaceMemoryCpuUnMap(uvmGpuAddressSpaceHandle vaSpace, void *cpuPtr)
{
	(void)nv_rs_uvm_iface_memory_cpu_unmap(h2u(vaSpace), h2u(cpuPtr));
}
EXPORT_SYMBOL(nvUvmInterfaceMemoryCpuUnMap);

NV_STATUS nvUvmInterfaceTsgAllocate(uvmGpuAddressSpaceHandle vaSpace,
				    const UvmGpuTsgAllocParams *allocParams,
				    uvmGpuTsgHandle *tsg)
{
	u64 h = 0;
	NV_STATUS st;

	if (!allocParams || !tsg)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_tsg_allocate(h2u(vaSpace), allocParams, &h);
	if (st == NV_OK) {
		int gpu_idx = bridge_handle_map_get(g_bridge_vas, NV_RS_BRIDGE_MAX_VAS, h2u(vaSpace));

		*tsg = (uvmGpuTsgHandle)u2h(h);
		bridge_handle_map_set(g_bridge_tsgs, NV_RS_BRIDGE_MAX_TSGS, h, gpu_idx);
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceTsgAllocate);

void nvUvmInterfaceTsgDestroy(uvmGpuTsgHandle tsg)
{
	bridge_handle_map_del(g_bridge_tsgs, NV_RS_BRIDGE_MAX_TSGS, h2u(tsg));
	(void)nv_rs_uvm_iface_tsg_destroy(h2u(tsg));
	bridge_chan_handoff_retiring();
}
EXPORT_SYMBOL(nvUvmInterfaceTsgDestroy);

NV_STATUS nvUvmInterfaceChannelAllocate(const uvmGpuTsgHandle tsg,
					const UvmGpuChannelAllocParams *allocParams,
					uvmGpuChannelHandle *channel,
					UvmGpuChannelInfo *channelInfo)
{
	u64 h = 0, bar0_vaddr = 0;
	u32 hw_runlist = 1, hw_chid = 0;
	NV_STATUS st;
	struct nv_rs_bridge_chan_pages pages;
	size_t userd_sz = PAGE_SIZE;
	size_t gpfifo_raw, gpfifo_sz, entries;
	u64 userd_phys, gpfifo_phys;
	struct nv_rs_bridge_chan *bc;

	if (!allocParams || !channel || !channelInfo)
		return NV_ERR_INVALID_ARGUMENT;
	entries = allocParams->numGpFifoEntries ? (size_t)allocParams->numGpFifoEntries : 1;
	if (check_mul_overflow(entries, sizeof(UvmGpuPointer), &gpfifo_raw) ||
	    gpfifo_raw > SIZE_MAX - PAGE_SIZE + 1)
		return NV_ERR_INVALID_ARGUMENT;
	gpfifo_sz = PAGE_ALIGN(gpfifo_raw);
	if (gpfifo_sz == 0)
		return NV_ERR_INVALID_ARGUMENT;
	pages = (struct nv_rs_bridge_chan_pages){
		.userd_cpu   = alloc_pages_exact(userd_sz, GFP_KERNEL | __GFP_ZERO),
		.userd_size  = userd_sz,
		.gpfifo_cpu  = alloc_pages_exact(gpfifo_sz, GFP_KERNEL | __GFP_ZERO),
		.gpfifo_size = gpfifo_sz,
	};
	st = 0x51U; /* NV_ERR_NO_MEMORY */
	if (!pages.userd_cpu || !pages.gpfifo_cpu)
		goto free_pages;
	userd_phys  = (u64)virt_to_phys(pages.userd_cpu);
	gpfifo_phys = (u64)virt_to_phys(pages.gpfifo_cpu);

	bc = bridge_chan_reserve();
	if (!bc) {
		bridge_chan_handoff_retiring();
		bc = bridge_chan_reserve();
		if (!bc)
			goto free_pages;
	}

	mutex_lock(&g_bridge_chan_publish_lock);
	st = nv_rs_uvm_iface_channel_allocate(h2u(tsg), allocParams, userd_phys, gpfifo_phys,
					      gpfifo_sz, &h, &hw_runlist, &hw_chid, &bar0_vaddr);
	if (st != NV_OK) {
		mutex_lock(&g_bridge_lock);
		bc->used = false;
		mutex_unlock(&g_bridge_lock);
		mutex_unlock(&g_bridge_chan_publish_lock);
		if (h) {
			nv_rs_uvm_iface_retain_channel_pages(h, (size_t)pages.userd_cpu, pages.userd_size,
							   (size_t)pages.gpfifo_cpu, pages.gpfifo_size);
			return st;
		}
		goto free_pages;
	}
	memset(channelInfo, 0, sizeof(*channelInfo));
	channelInfo->gpGet = (volatile unsigned *)((u8 *)pages.userd_cpu + 0x88);
	channelInfo->gpPut = (volatile unsigned *)((u8 *)pages.userd_cpu + 0x8c);
	channelInfo->gpFifoEntries = (UvmGpuPointer *)pages.gpfifo_cpu;
	channelInfo->numGpFifoEntries = allocParams->numGpFifoEntries;
	channelInfo->channelClassNum = 0xc36fU; /* VOLTA_CHANNEL_GPFIFO_A */
	channelInfo->errorNotifier = &bc->error_notifier;
	channelInfo->hwRunlistId = hw_runlist;
	channelInfo->hwChannelId = hw_chid;
	channelInfo->workSubmissionOffset = (bar0_vaddr != 0)
		? (volatile NvU32 *)((u8 *)(uintptr_t)bar0_vaddr + 0x810090)
		: &bc->work_submit;
	channelInfo->workSubmissionToken = hw_chid;
	if (bar0_vaddr != 0) {
		int gpu_idx = bridge_handle_map_get(g_bridge_tsgs, NV_RS_BRIDGE_MAX_TSGS, h2u(tsg));

		bridge_gpu_set_bar0(gpu_idx, bar0_vaddr);
	}
	mutex_lock(&g_bridge_lock);
	bc->pages  = pages;
	bc->handle = h;
	mutex_unlock(&g_bridge_lock);
	*channel = (uvmGpuChannelHandle)u2h(h);
	mutex_unlock(&g_bridge_chan_publish_lock);

	UVM_TRACE("ChannelAllocate(tsg=0x%llx, ch=0x%llx, rl=%u, chid=%u) -> st=0x%x",
		  h2u(tsg), h, hw_runlist, hw_chid, st);
	return st;

free_pages:
	bridge_chan_free_pages(pages);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceChannelAllocate);

void nvUvmInterfaceChannelDestroy(uvmGpuChannelHandle channel)
{
	NV_STATUS st;

	UVM_TRACE("ChannelDestroy(ch=0x%llx)", h2u(channel));
	st = nv_rs_uvm_iface_channel_destroy(h2u(channel));
	if (st == NV_OK)
		bridge_chan_free(h2u(channel));
	else
		bridge_chan_handoff_retiring();
}
EXPORT_SYMBOL(nvUvmInterfaceChannelDestroy);

NV_STATUS nvUvmInterfaceQueryCaps(uvmGpuDeviceHandle device, UvmGpuCaps *caps)
{
	return nv_rs_uvm_iface_query_caps(h2u(device), caps);
}
EXPORT_SYMBOL(nvUvmInterfaceQueryCaps);

NV_STATUS nvUvmInterfaceQueryCopyEnginesCaps(uvmGpuDeviceHandle device, UvmGpuCopyEnginesCaps *caps)
{
	return nv_rs_uvm_iface_query_copy_engines_caps(h2u(device), caps);
}
EXPORT_SYMBOL(nvUvmInterfaceQueryCopyEnginesCaps);

NV_STATUS nvUvmInterfaceGetGpuInfo(const NvProcessorUuid *gpuUuid,
				   const UvmGpuClientInfo *pGpuClientInfo,
				   UvmGpuInfo *pGpuInfo)
{
	if (!gpuUuid || !pGpuClientInfo || !pGpuInfo)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_get_gpu_info(gpuUuid->uuid, pGpuClientInfo, pGpuInfo);
}
EXPORT_SYMBOL(nvUvmInterfaceGetGpuInfo);

NV_STATUS nvUvmInterfaceServiceDeviceInterruptsRM(uvmGpuDeviceHandle device)
{
	return nv_rs_uvm_iface_service_device_interrupts_rm(h2u(device));
}
EXPORT_SYMBOL(nvUvmInterfaceServiceDeviceInterruptsRM);

NV_STATUS nvUvmInterfaceSetPageDirectory(uvmGpuAddressSpaceHandle vaSpace,
					 NvU64 physAddress,
					 unsigned numEntries,
					 NvBool bVidMemAperture,
					 NvU32 pasid,
					 NvU64 *dmaAddress)
{
	NV_STATUS st = nv_rs_uvm_iface_set_page_directory(h2u(vaSpace), physAddress, numEntries,
							  !!bVidMemAperture, pasid, dmaAddress);

	UVM_TRACE("SetPageDirectory(vas=0x%llx, phys=0x%llx, n=%u, vid=%u) -> st=0x%x",
		  h2u(vaSpace), physAddress, numEntries, (unsigned)bVidMemAperture, st);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceSetPageDirectory);

NV_STATUS nvUvmInterfaceUnsetPageDirectory(uvmGpuAddressSpaceHandle vaSpace)
{
	return nv_rs_uvm_iface_unset_page_directory(h2u(vaSpace));
}
EXPORT_SYMBOL(nvUvmInterfaceUnsetPageDirectory);

NV_STATUS nvUvmInterfaceDupAllocation(uvmGpuAddressSpaceHandle srcVaSpace,
				      NvU64 srcAddress,
				      uvmGpuAddressSpaceHandle dstVaSpace,
				      NvU64 dstVaAlignment,
				      NvU64 *dstAddress)
{
	return nv_rs_uvm_iface_dup_allocation(h2u(srcVaSpace), srcAddress, h2u(dstVaSpace),
					      dstVaAlignment, dstAddress);
}
EXPORT_SYMBOL(nvUvmInterfaceDupAllocation);

NV_STATUS nvUvmInterfaceDupMemory(uvmGpuDeviceHandle device,
				  NvHandle hClient,
				  NvHandle hPhysMemory,
				  NvHandle *hDupMemory,
				  UvmGpuMemoryInfo *pGpuMemoryInfo)
{
	NV_STATUS st;
	u32 kind = 0;
	u8 sysmem = 0, dev_desc = 1, contig = 0;
	u64 page_size = 4096, phys_addr = 0, size = 0;
	u8 uuid[16] = { 0 };

	if (!hDupMemory)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_dup_memory(h2u(device), hClient, hPhysMemory, hDupMemory,
					&kind, &sysmem, &dev_desc, &contig,
					&page_size, &phys_addr, &size, uuid);
	if (st == NV_OK && pGpuMemoryInfo) {
		memset(pGpuMemoryInfo, 0, sizeof(*pGpuMemoryInfo));
		pGpuMemoryInfo->kind = kind;
		pGpuMemoryInfo->sysmem = sysmem;
		pGpuMemoryInfo->egm = 0;
		pGpuMemoryInfo->deviceDescendant = dev_desc;
		pGpuMemoryInfo->pageSize = page_size;
		pGpuMemoryInfo->contig = contig;
		pGpuMemoryInfo->physAddr = phys_addr;
		pGpuMemoryInfo->size = size;
		memcpy(pGpuMemoryInfo->uuid.uuid, uuid, 16);
	}
	UVM_TRACE("DupMemory(dev=0x%llx, cli=0x%x, mem=0x%x) -> st=0x%x dup=0x%x sys=%u sz=0x%llx phys=0x%llx",
		  h2u(device), hClient, hPhysMemory, st, st == NV_OK ? *hDupMemory : 0U,
		  (unsigned)sysmem, size, phys_addr);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceDupMemory);

NV_STATUS nvUvmInterfaceFreeDupedHandle(uvmGpuDeviceHandle device, NvHandle hPhysHandle)
{
	return nv_rs_uvm_iface_free_duped_handle(h2u(device), hPhysHandle);
}
EXPORT_SYMBOL(nvUvmInterfaceFreeDupedHandle);

NV_STATUS nvUvmInterfaceGetFbInfo(uvmGpuDeviceHandle device, UvmGpuFbInfo *fbInfo)
{
	return nv_rs_uvm_iface_get_fb_info(h2u(device), fbInfo);
}
EXPORT_SYMBOL(nvUvmInterfaceGetFbInfo);

NV_STATUS nvUvmInterfaceGetEccInfo(uvmGpuDeviceHandle device, UvmGpuEccInfo *eccInfo)
{
	return nv_rs_uvm_iface_get_ecc_info(h2u(device), eccInfo);
}
EXPORT_SYMBOL(nvUvmInterfaceGetEccInfo);

NV_STATUS nvUvmInterfaceOwnPageFaultIntr(uvmGpuDeviceHandle device, NvBool bOwnInterrupts)
{
	return nv_rs_uvm_iface_own_page_fault_intr(h2u(device), !!bOwnInterrupts);
}
EXPORT_SYMBOL(nvUvmInterfaceOwnPageFaultIntr);

NV_STATUS nvUvmInterfaceInitFaultInfo(uvmGpuDeviceHandle device, UvmGpuFaultInfo *pFaultInfo)
{
	u32 rep_sz = 0, non_rep_sz = 0, handle = 0;
	u64 bar0_vaddr = 0, ring_cpu = 0;
	NV_STATUS st;

	if (!pFaultInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_init_fault_info(h2u(device), &rep_sz, &non_rep_sz,
					     &bar0_vaddr, &ring_cpu, &handle);
	if (st == NV_OK) {
		memset(pFaultInfo, 0, sizeof(*pFaultInfo));
		if (bar0_vaddr != 0) {
			u8 *bar0 = (u8 *)(uintptr_t)bar0_vaddr;
			int gpu_idx = bridge_handle_map_get(g_bridge_devs, NV_RS_BRIDGE_MAX_DEVS, h2u(device));

			bridge_gpu_set_bar0(gpu_idx, bar0_vaddr);
			/* Exact GV100 register mappings verified via REA _nv040801rm
			 * (kmmufaultbufferGetRegisterMappings_GV100). */
			pFaultInfo->replayable.pFaultBufferGet = (volatile NvU32 *)(bar0 + 0x100e40);
			pFaultInfo->replayable.pFaultBufferPut = (volatile NvU32 *)(bar0 + 0x100e44);
			pFaultInfo->replayable.pFaultBufferInfo = NULL;
			pFaultInfo->replayable.pPmcIntr = (volatile NvU32 *)(bar0 + 0x100a20);
			pFaultInfo->replayable.pPmcIntrEnSet = (volatile NvU32 *)(bar0 + 0x100a2c);
			pFaultInfo->replayable.pPmcIntrEnClear = (volatile NvU32 *)(bar0 + 0x100a34);
			pFaultInfo->replayable.pPrefetchCtrl = (volatile NvU32 *)(bar0 + 0x100cf8);
			pFaultInfo->replayable.replayableFaultMask = 0x08000000U;
			pFaultInfo->nonReplayable.pFaultBufferPut = (volatile NvU32 *)(bar0 + 0x100e30);
		}
		pFaultInfo->replayable.bufferAddress = (void *)(uintptr_t)ring_cpu;
		pFaultInfo->replayable.bufferSize = rep_sz;
		pFaultInfo->nonReplayable.bufferSize = non_rep_sz;
		pFaultInfo->faultBufferHandle = handle;
		pFaultInfo->pDevice = (struct Device *)device;
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceInitFaultInfo);

NV_STATUS nvUvmInterfaceInitAccessCntrInfo(uvmGpuDeviceHandle device,
					   UvmGpuAccessCntrInfo *pAccessCntrInfo,
					   NvU32 accessCntrIndex)
{
	(void)accessCntrIndex;
	return nv_rs_uvm_iface_init_access_cntr_info(h2u(device), pAccessCntrInfo);
}
EXPORT_SYMBOL(nvUvmInterfaceInitAccessCntrInfo);

NV_STATUS nvUvmInterfaceEnableAccessCntr(uvmGpuDeviceHandle device,
					 UvmGpuAccessCntrInfo *pAccessCntrInfo,
					 const UvmGpuAccessCntrConfig *pAccessCntrConfig)
{
	if (!pAccessCntrInfo || !pAccessCntrConfig)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_enable_access_cntr(h2u(device),
						  pAccessCntrInfo->accessCntrBufferHandle,
						  pAccessCntrConfig);
}
EXPORT_SYMBOL(nvUvmInterfaceEnableAccessCntr);

NV_STATUS nvUvmInterfaceDestroyFaultInfo(uvmGpuDeviceHandle device, UvmGpuFaultInfo *pFaultInfo)
{
	(void)pFaultInfo;
	return nv_rs_uvm_iface_destroy_fault_info(h2u(device));
}
EXPORT_SYMBOL(nvUvmInterfaceDestroyFaultInfo);

NV_STATUS nvUvmInterfaceHasPendingNonReplayableFaults(UvmGpuFaultInfo *pFaultInfo,
						      NvBool *hasPendingFaults)
{
	bool pending = false;
	NV_STATUS st;

	if (!pFaultInfo || !hasPendingFaults)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_has_pending_non_replayable_faults(h2u(pFaultInfo->pDevice), &pending);
	if (st == NV_OK)
		*hasPendingFaults = pending ? 1 : 0;
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceHasPendingNonReplayableFaults);

NV_STATUS nvUvmInterfaceGetNonReplayableFaults(UvmGpuFaultInfo *pFaultInfo,
					       void *pFaultBuffer,
					       NvU32 *numFaults)
{
	(void)pFaultBuffer;
	if (!pFaultInfo || !numFaults)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_get_non_replayable_faults(h2u(pFaultInfo->pDevice), numFaults);
}
EXPORT_SYMBOL(nvUvmInterfaceGetNonReplayableFaults);

NV_STATUS nvUvmInterfaceFlushReplayableFaultBuffer(UvmGpuFaultInfo *pFaultInfo, NvBool bCopyAndFlush)
{
	(void)bCopyAndFlush;
	if (!pFaultInfo)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_flush_replayable_fault_buffer(h2u(pFaultInfo->pDevice));
}
EXPORT_SYMBOL(nvUvmInterfaceFlushReplayableFaultBuffer);

NV_STATUS nvUvmInterfaceTogglePrefetchFaults(UvmGpuFaultInfo *pFaultInfo, NvBool bEnable)
{
	if (!pFaultInfo)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_toggle_prefetch_faults(h2u(pFaultInfo->pDevice), !!bEnable);
}
EXPORT_SYMBOL(nvUvmInterfaceTogglePrefetchFaults);

NV_STATUS nvUvmInterfaceDestroyAccessCntrInfo(uvmGpuDeviceHandle device,
					      UvmGpuAccessCntrInfo *pAccessCntrInfo)
{
	if (!pAccessCntrInfo)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_destroy_access_cntr_info(h2u(device),
							pAccessCntrInfo->accessCntrBufferHandle);
}
EXPORT_SYMBOL(nvUvmInterfaceDestroyAccessCntrInfo);

NV_STATUS nvUvmInterfaceDisableAccessCntr(uvmGpuDeviceHandle device,
					  UvmGpuAccessCntrInfo *pAccessCntrInfo)
{
	if (!pAccessCntrInfo)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_disable_access_cntr(h2u(device),
						   pAccessCntrInfo->accessCntrBufferHandle);
}
EXPORT_SYMBOL(nvUvmInterfaceDisableAccessCntr);

/*
 * Access-bits buffer interface (R620 nv_gpu_ops.c:nvGpuOpsAccessBitsBufAlloc/Free/Dump).
 * Wired to Rust UvmInterfaceRegistry NVC763 access-bits state machine (AGGREGATE/DIFF/CURRENT).
 */
NV_STATUS nvUvmInterfaceAccessBitsBufAlloc(uvmGpuDeviceHandle device,
					   UvmGpuAccessBitsBufferAlloc *pAccessBitsInfo)
{
	u64 handle = 0;
	u8 dirty = 0;
	u32 gran = 0;
	NV_STATUS st;

	if (!device || !pAccessBitsInfo)
		return NV_ERR_INVALID_ARGUMENT;
	pAccessBitsInfo->accessBitsBufferHandle = 0;
	st = nv_rs_uvm_iface_access_bits_buf_alloc(h2u(device), &handle,
						   &dirty, &gran,
						   pAccessBitsInfo->enabledMask);
	if (st != NV_OK)
		return st;
	pAccessBitsInfo->accessBitsBufferHandle = (NvHandle)handle;
	pAccessBitsInfo->bDirtyBits = dirty;
	pAccessBitsInfo->granularity = gran;
	memset(pAccessBitsInfo->currentBits, 0, sizeof(pAccessBitsInfo->currentBits));
	return NV_OK;
}
EXPORT_SYMBOL(nvUvmInterfaceAccessBitsBufAlloc);

NV_STATUS nvUvmInterfaceAccessBitsBufFree(uvmGpuDeviceHandle device,
					  UvmGpuAccessBitsBufferAlloc *pAccessBitsInfo)
{
	NV_STATUS st;

	if (!device || !pAccessBitsInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_access_bits_buf_free(h2u(device),
						  pAccessBitsInfo->accessBitsBufferHandle);
	if (st == NV_OK)
		pAccessBitsInfo->accessBitsBufferHandle = 0;
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceAccessBitsBufFree);

NV_STATUS nvUvmInterfaceAccessBitsDump(uvmGpuDeviceHandle device,
				       UvmGpuAccessBitsBufferAlloc *pAccessBitsInfo,
				       UVM_ACCESS_BITS_DUMP_MODE mode)
{
	if (!device || !pAccessBitsInfo || (unsigned int)mode > UVM_ACCESS_BITS_DUMP_MODE_CURRENT)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_access_bits_buf_dump(h2u(device),
						    pAccessBitsInfo->accessBitsBufferHandle,
						    (u32)mode,
						    pAccessBitsInfo->currentBits,
						    NULL);
}
EXPORT_SYMBOL(nvUvmInterfaceAccessBitsDump);

/*
 * 620 event registration. Stock (seen): NULL -> NV_ERR_INVALID_ARGUMENT; a
 * second registration -> NV_ERR_IN_USE; otherwise store the pointer. Here the
 * events are mapped onto the existing 580-style callback path (startDevice and
 * stopDevice are absent from UvmEventsLinux, left NULL; inferred equivalent).
 */
static DEFINE_MUTEX(g_uvm_events_lock);
static bool g_uvm_events_registered;

NV_STATUS nvUvmInterfaceRegisterUvmEvents(struct UvmEventsLinux *importedEvents)
{
	struct UvmOpsUvmEvents ops;
	NV_STATUS st;

	if (!importedEvents)
		return NV_ERR_INVALID_ARGUMENT;
	mutex_lock(&g_uvm_events_lock);
	if (g_uvm_events_registered) {
		mutex_unlock(&g_uvm_events_lock);
		return NV_ERR_IN_USE;
	}
	memset(&ops, 0, sizeof(ops));
	ops.isrTopHalf = importedEvents->isrTopHalf;
	ops.suspend = importedEvents->suspend;
	ops.resume = importedEvents->resume;
	ops.drainP2P = importedEvents->drainP2P;
	ops.resumeP2P = importedEvents->resumeP2P;
	st = nvUvmInterfaceRegisterUvmCallbacks(&ops);
	if (st == NV_OK)
		g_uvm_events_registered = true;
	mutex_unlock(&g_uvm_events_lock);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceRegisterUvmEvents);

void nvUvmInterfaceDeRegisterUvmEvents(void)
{
	mutex_lock(&g_uvm_events_lock);
	nvUvmInterfaceDeRegisterUvmOps();
	g_uvm_events_registered = false;
	mutex_unlock(&g_uvm_events_lock);
}
EXPORT_SYMBOL(nvUvmInterfaceDeRegisterUvmEvents);

NV_STATUS nvUvmInterfaceGetNvlinkInfo(uvmGpuDeviceHandle device, UvmGpuNvlinkInfo *nvlinkInfo)
{
	return nv_rs_uvm_iface_get_nvlink_info(h2u(device), nvlinkInfo);
}
EXPORT_SYMBOL(nvUvmInterfaceGetNvlinkInfo);

NV_STATUS nvUvmInterfaceP2pObjectCreate(uvmGpuDeviceHandle device1,
					uvmGpuDeviceHandle device2,
					NvHandle *hP2pObject)
{
	return nv_rs_uvm_iface_p2p_object_create(h2u(device1), h2u(device2), hP2pObject);
}
EXPORT_SYMBOL(nvUvmInterfaceP2pObjectCreate);

void nvUvmInterfaceP2pObjectDestroy(uvmGpuSessionHandle session, NvHandle hP2pObject)
{
	(void)nv_rs_uvm_iface_p2p_object_destroy(h2u(session), hP2pObject);
}
EXPORT_SYMBOL(nvUvmInterfaceP2pObjectDestroy);

NV_STATUS nvUvmInterfaceGetExternalAllocPtes(uvmGpuAddressSpaceHandle vaSpace,
					     NvHandle hDupedMemory,
					     NvU64 offset,
					     NvU64 size,
					     UvmGpuExternalMappingInfo *gpuExternalMappingInfo)
{
	u64 num_written = 0, num_remaining = 0;
	NV_STATUS st;

	if (!gpuExternalMappingInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_get_external_alloc_ptes(h2u(vaSpace), hDupedMemory, offset, size,
						     (u32)gpuExternalMappingInfo->cachingType,
						     (u32)gpuExternalMappingInfo->mappingType,
						     (u32)gpuExternalMappingInfo->formatType,
						     gpuExternalMappingInfo->mappingPageSize,
						     gpuExternalMappingInfo->pteBuffer,
						     gpuExternalMappingInfo->pteBufferSize,
						     &num_written, &num_remaining);
	if (st == NV_OK) {
		gpuExternalMappingInfo->numWrittenPtes = num_written;
		gpuExternalMappingInfo->numRemainingPtes = num_remaining;
		gpuExternalMappingInfo->pteSize = sizeof(NvU64);
		gpuExternalMappingInfo->bNeedL2InvalidateAtUnmap = 0;
	}
	UVM_TRACE("GetExternalAllocPtes(vas=0x%llx, dup=0x%x, off=0x%llx, sz=0x%llx) -> st=0x%x w=%llu r=%llu",
		  h2u(vaSpace), hDupedMemory, offset, size, st, num_written, num_remaining);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceGetExternalAllocPtes);

NV_STATUS nvUvmInterfaceGetExternalAllocPhysAddrs(uvmGpuAddressSpaceHandle vaSpace,
						  NvHandle hDupedMemory,
						  NvU64 offset,
						  NvU64 size,
						  UvmGpuExternalPhysAddrInfo *gpuExternalPhysAddrInfo)
{
	u64 num_written = 0, num_remaining = 0;
	NV_STATUS st;

	if (!gpuExternalPhysAddrInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_get_external_alloc_phys_addrs(h2u(vaSpace), hDupedMemory, offset, size,
							   (u32)gpuExternalPhysAddrInfo->mappingType,
							   gpuExternalPhysAddrInfo->mappingPageSize,
							   gpuExternalPhysAddrInfo->physAddrBuffer,
							   gpuExternalPhysAddrInfo->physAddrBufferSize,
							   &num_written, &num_remaining);
	if (st == NV_OK) {
		gpuExternalPhysAddrInfo->numWrittenPhysAddrs = num_written;
		gpuExternalPhysAddrInfo->numRemainingPhysAddrs = num_remaining;
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceGetExternalAllocPhysAddrs);

NV_STATUS nvUvmInterfaceRetainChannel(uvmGpuAddressSpaceHandle vaSpace,
				      NvHandle hClient,
				      NvHandle hChannel,
				      void **retainedChannel,
				      UvmGpuChannelInstanceInfo *channelInstanceInfo)
{
	u64 h = 0, inst_base = 0, ctx_vram = 0, ctx_size = 0;
	u32 runlist = 0, chid = 0, tsg_id = 0, engine_type = 1;
	u8 uuid[16] = { 0 };
	NV_STATUS st;

	if (!retainedChannel || !channelInstanceInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_retain_channel(h2u(vaSpace), hClient, hChannel, &h,
					    &inst_base, &runlist, &chid, &tsg_id,
					    &engine_type, &ctx_vram, &ctx_size, uuid);
	if (st == NV_OK) {
		*retainedChannel = u2h(h);
		memset(channelInstanceInfo, 0, sizeof(*channelInstanceInfo));
		channelInstanceInfo->base = inst_base;
		channelInstanceInfo->sysmem = 0;
		channelInstanceInfo->runlistId = runlist;
		channelInstanceInfo->chId = chid;
		channelInstanceInfo->bInSubctx = 0;
		channelInstanceInfo->subctxId = 0;
		channelInstanceInfo->bTsgChannel = 1;
		channelInstanceInfo->tsgId = tsg_id;
		channelInstanceInfo->tsgMaxSubctxCount = 64;
		channelInstanceInfo->channelEngineType = engine_type;
		if (ctx_vram != 0 && ctx_size != 0) {
			UvmGpuChannelResourceInfo *r = &channelInstanceInfo->resourceInfo[0];

			r->resourceDescriptor = (NvP64)(uintptr_t)ctx_vram;
			r->resourceId = 0;
			r->alignment = 4096;
			r->resourceInfo.kind = 0;
			r->resourceInfo.sysmem = 0;
			r->resourceInfo.egm = 0;
			r->resourceInfo.deviceDescendant = 1;
			r->resourceInfo.pageSize = 4096;
			r->resourceInfo.contig = 1;
			r->resourceInfo.physAddr = ctx_vram;
			r->resourceInfo.size = ctx_size;
			memcpy(r->resourceInfo.uuid.uuid, uuid, 16);
			channelInstanceInfo->resourceCount = 1;
		}
	}
	UVM_TRACE("RetainChannel(vas=0x%llx, cli=0x%x, ch=0x%x) -> st=0x%x h=0x%llx inst=0x%llx rl=%u chid=%u ctx=0x%llx/0x%llx",
		  h2u(vaSpace), hClient, hChannel, st, h, inst_base, runlist, chid, ctx_vram, ctx_size);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceRetainChannel);

NV_STATUS nvUvmInterfaceBindChannelResources(void *retainedChannel,
					     UvmGpuChannelResourceBindParams *channelResourceBindParams)
{
	u32 res_id = 0, count = 0;
	u64 res_va = 0;
	NV_STATUS st;

	if (!ZERO_OR_NULL_PTR(channelResourceBindParams)) {
		res_id = channelResourceBindParams[0].resourceId;
		res_va = channelResourceBindParams[0].resourceVa;
		count = 1;
	}
	st = nv_rs_uvm_iface_bind_channel_resources(h2u(retainedChannel), &res_id, &res_va, count);
	UVM_TRACE("BindChannelResources(ch=0x%llx, cnt=%u, id=%u, va=0x%llx) -> st=0x%x",
		  h2u(retainedChannel), count, res_id, res_va, st);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceBindChannelResources);

void nvUvmInterfaceReleaseChannel(void *retainedChannel)
{
	(void)nv_rs_uvm_iface_release_channel(h2u(retainedChannel));
}
EXPORT_SYMBOL(nvUvmInterfaceReleaseChannel);

void nvUvmInterfaceStopChannel(void *retainedChannel, NvBool bImmediate)
{
	(void)nv_rs_uvm_iface_stop_channel(h2u(retainedChannel), !!bImmediate);
}
EXPORT_SYMBOL(nvUvmInterfaceStopChannel);

NV_STATUS nvUvmInterfaceGetChannelResourcePtes(uvmGpuAddressSpaceHandle vaSpace,
					       NvP64 resourceDescriptor,
					       NvU64 offset,
					       NvU64 size,
					       UvmGpuExternalMappingInfo *externalMappingInfo)
{
	u64 num_written = 0, num_remaining = 0;
	NV_STATUS st;

	if (!externalMappingInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_get_channel_resource_ptes(h2u(vaSpace), h2u(resourceDescriptor),
						       offset, size,
						       externalMappingInfo->mappingPageSize,
						       externalMappingInfo->pteBuffer,
						       externalMappingInfo->pteBufferSize,
						       &num_written, &num_remaining);
	if (st == NV_OK) {
		externalMappingInfo->numWrittenPtes = num_written;
		externalMappingInfo->numRemainingPtes = num_remaining;
		externalMappingInfo->pteSize = sizeof(NvU64);
		externalMappingInfo->bNeedL2InvalidateAtUnmap = 0;
	}
	UVM_TRACE("GetChannelResourcePtes(vas=0x%llx, desc=0x%llx, off=0x%llx, sz=0x%llx) -> st=0x%x w=%llu r=%llu",
		  h2u(vaSpace), h2u(resourceDescriptor), offset, size, st, num_written, num_remaining);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceGetChannelResourcePtes);

NV_STATUS nvUvmInterfaceReportNonReplayableFault(uvmGpuDeviceHandle device, const void *pFaultPacket)
{
	(void)pFaultPacket;
	return nv_rs_uvm_iface_report_non_replayable_fault(h2u(device));
}
EXPORT_SYMBOL(nvUvmInterfaceReportNonReplayableFault);

NV_STATUS nvUvmInterfacePagingChannelAllocate(uvmGpuDeviceHandle device,
					      const UvmGpuPagingChannelAllocParams *allocParams,
					      UvmGpuPagingChannelHandle *channel,
					      UvmGpuPagingChannelInfo *channelInfo)
{
	u64 h = 0;
	NV_STATUS st;

	if (!allocParams || !channel || !channelInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_paging_channel_allocate(h2u(device), allocParams, &h);
	if (st == NV_OK) {
		*channel = (UvmGpuPagingChannelHandle)u2h(h);
		memset(channelInfo, 0, sizeof(*channelInfo));
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfacePagingChannelAllocate);

void nvUvmInterfacePagingChannelDestroy(UvmGpuPagingChannelHandle channel)
{
	(void)nv_rs_uvm_iface_paging_channel_destroy(h2u(channel));
}
EXPORT_SYMBOL(nvUvmInterfacePagingChannelDestroy);

NV_STATUS nvUvmInterfacePagingChannelsMap(uvmGpuAddressSpaceHandle srcVaSpace,
					  UvmGpuPointer srcAddress,
					  uvmGpuDeviceHandle device,
					  NvU64 *dstAddress)
{
	return nv_rs_uvm_iface_paging_channels_map(h2u(srcVaSpace), srcAddress, h2u(device), dstAddress);
}
EXPORT_SYMBOL(nvUvmInterfacePagingChannelsMap);

void nvUvmInterfacePagingChannelsUnmap(uvmGpuAddressSpaceHandle srcVaSpace,
				       UvmGpuPointer srcAddress,
				       uvmGpuDeviceHandle device)
{
	(void)srcAddress;
	(void)nv_rs_uvm_iface_paging_channels_unmap(h2u(srcVaSpace), h2u(device));
}
EXPORT_SYMBOL(nvUvmInterfacePagingChannelsUnmap);

NV_STATUS nvUvmInterfacePagingChannelPushStream(UvmGpuPagingChannelHandle channel,
						char *methodStream,
						NvU32 methodStreamSize)
{
	return nv_rs_uvm_iface_paging_channel_push_stream(h2u(channel),
							  (const u8 *)methodStream,
							  methodStreamSize);
}
EXPORT_SYMBOL(nvUvmInterfacePagingChannelPushStream);

void nvUvmInterfaceReportFatalError(NV_STATUS error)
{
	nv_rs_uvm_iface_report_fatal_error(error);
}
EXPORT_SYMBOL(nvUvmInterfaceReportFatalError);

NV_STATUS nvUvmInterfaceCslInitContext(UvmCslContext *uvmCslContext, uvmGpuChannelHandle channel)
{
	u64 h = 0;
	NV_STATUS st;

	if (!uvmCslContext)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_csl_init_context(h2u(channel), &h);
	if (st == NV_OK) {
		uvmCslContext->ctx = (struct ccslContext_t *)u2h(h);
		uvmCslContext->nvidia_stack = NULL;
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceCslInitContext);

void nvUvmInterfaceDeinitCslContext(UvmCslContext *uvmCslContext)
{
	if (!uvmCslContext)
		return;
	(void)nv_rs_uvm_iface_deinit_csl_context(h2u(uvmCslContext->ctx));
	uvmCslContext->ctx = NULL;
}
EXPORT_SYMBOL(nvUvmInterfaceDeinitCslContext);

NV_STATUS nvUvmInterfaceCslRotateKey(UvmCslContext *contextList[], NvU32 contextListCount)
{
	u64 handles[32];
	u32 i;

	if (!contextList && contextListCount != 0)
		return NV_ERR_INVALID_ARGUMENT;
	if (contextListCount > 32)
		return NV_ERR_INVALID_ARGUMENT;
	for (i = 0; i < contextListCount; i++)
		handles[i] = contextList[i] ? h2u(contextList[i]->ctx) : 0;
	return nv_rs_uvm_iface_csl_rotate_key(handles, contextListCount);
}
EXPORT_SYMBOL(nvUvmInterfaceCslRotateKey);

NV_STATUS nvUvmInterfaceCslRotateIv(UvmCslContext *uvmCslContext, UvmCslOperation operation)
{
	(void)operation;
	if (!uvmCslContext)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_csl_rotate_iv(h2u(uvmCslContext->ctx));
}
EXPORT_SYMBOL(nvUvmInterfaceCslRotateIv);

NV_STATUS nvUvmInterfaceCslEncrypt(UvmCslContext *uvmCslContext,
				   NvU32 bufferSize,
				   NvU8 const *inputBuffer,
				   UvmCslIv *encryptIv,
				   NvU8 *outputBuffer,
				   NvU8 *authTagBuffer)
{
	NV_STATUS st;

	if (!uvmCslContext)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_csl_encrypt(h2u(uvmCslContext->ctx), inputBuffer, outputBuffer, bufferSize);
	if (st == NV_OK) {
		if (encryptIv) {
			memset(encryptIv, 0, sizeof(*encryptIv));
			encryptIv->fresh = 1;
		}
		if (authTagBuffer)
			memset(authTagBuffer, 0, UVM_CSL_CRYPT_AUTH_TAG_SIZE_BYTES);
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceCslEncrypt);

NV_STATUS nvUvmInterfaceCslDecrypt(UvmCslContext *uvmCslContext,
				   NvU32 bufferSize,
				   NvU8 const *inputBuffer,
				   UvmCslIv const *decryptIv,
				   NvU32 keyRotationId,
				   NvU8 *outputBuffer,
				   NvU8 const *addAuthData,
				   NvU32 addAuthDataSize,
				   NvU8 const *authTagBuffer)
{
	(void)decryptIv;
	(void)keyRotationId;
	(void)addAuthData;
	(void)addAuthDataSize;
	(void)authTagBuffer;
	if (!uvmCslContext)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_csl_decrypt(h2u(uvmCslContext->ctx), inputBuffer, outputBuffer, bufferSize);
}
EXPORT_SYMBOL(nvUvmInterfaceCslDecrypt);

NV_STATUS nvUvmInterfaceCslSign(UvmCslContext *uvmCslContext,
				NvU32 bufferSize,
				NvU8 const *inputBuffer,
				NvU8 *authTagBuffer)
{
	u8 tag[16];
	NV_STATUS st;

	if (!uvmCslContext || !authTagBuffer)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_csl_sign(h2u(uvmCslContext->ctx), inputBuffer, bufferSize, tag);
	if (st == NV_OK) {
		memcpy(authTagBuffer, tag, sizeof(tag));
		memset(authTagBuffer + sizeof(tag), 0, UVM_CSL_SIGN_AUTH_TAG_SIZE_BYTES - sizeof(tag));
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceCslSign);

NV_STATUS nvUvmInterfaceCslQueryMessagePool(UvmCslContext *uvmCslContext,
					    UvmCslOperation operation,
					    NvU64 *messageNum)
{
	(void)operation;
	if (!uvmCslContext || !messageNum)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_csl_query_message_pool(h2u(uvmCslContext->ctx), messageNum);
}
EXPORT_SYMBOL(nvUvmInterfaceCslQueryMessagePool);

NV_STATUS nvUvmInterfaceCslIncrementIv(UvmCslContext *uvmCslContext,
				       UvmCslOperation operation,
				       NvU64 increment,
				       UvmCslIv *iv)
{
	u64 new_iv = 0;
	NV_STATUS st;

	(void)operation;
	if (!uvmCslContext)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_csl_increment_iv(h2u(uvmCslContext->ctx), increment, &new_iv);
	if (st == NV_OK && iv) {
		memset(iv, 0, sizeof(*iv));
		memcpy(iv->iv, &new_iv, sizeof(new_iv));
		iv->fresh = 1;
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceCslIncrementIv);

NV_STATUS nvUvmInterfaceCslLogEncryption(UvmCslContext *uvmCslContext,
					 UvmCslOperation operation,
					 NvU32 bufferSize)
{
	(void)operation;
	if (!uvmCslContext)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_csl_log_encryption(h2u(uvmCslContext->ctx), bufferSize);
}
EXPORT_SYMBOL(nvUvmInterfaceCslLogEncryption);

#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 4, 0)
/* Stock 580.178.04+ exports nv_vma_start_write() from nvidia.ko when the kernel's
 * __vma_start_write() is GPL-only (Linux 6.19+/7.0). Both stock nvidia-uvm.ko
 * and stock nvidia-drm.ko import it. Exported here once so uvm_bridge and
 * modeset_bridge can stay loaded together without duplicate symbols. */
void nv_vma_start_write(struct vm_area_struct *vma)
{
	vma_start_write(vma);
}
EXPORT_SYMBOL(nv_vma_start_write);
#endif

static void __exit nv_rs_uvm_bridge_exit(void)
{
	int i;

	atomic_set(&g_pbdma_poll_active, 0);
	cancel_delayed_work_sync(&g_pbdma_work);
	bridge_chan_handoff_retiring();
	mutex_lock(&g_bridge_lock);
	for (i = 0; i < NV_RS_BRIDGE_MAX_MEM_ALLOCS; i++) {
		if (g_bridge_mems[i].used) {
			nv_rs_uvm_iface_memory_free(g_bridge_mems[i].va_space, g_bridge_mems[i].gpu_va);
			if (g_bridge_mems[i].pages_exact)
				free_pages_exact(g_bridge_mems[i].cpu_ptr, g_bridge_mems[i].alloc_size);
			else
				kvfree(g_bridge_mems[i].cpu_ptr);
			g_bridge_mems[i].cpu_ptr = NULL;
			g_bridge_mems[i].used = false;
		}
	}
	memset(g_bridge_gpus, 0, sizeof(g_bridge_gpus));
	memset(g_bridge_devs, 0, sizeof(g_bridge_devs));
	memset(g_bridge_vas, 0, sizeof(g_bridge_vas));
	memset(g_bridge_tsgs, 0, sizeof(g_bridge_tsgs));
	mutex_unlock(&g_bridge_lock);

	for (i = 0; i < NV_RS_BRIDGE_MAX_CHANNELS; i += 16) {
		struct {
			u64 handle;
			struct nv_rs_bridge_chan_pages pages;
		} detached[16];
		unsigned int count = 0, k;

		mutex_lock(&g_bridge_lock);
		for (k = 0; k < ARRAY_SIZE(detached) && i + k < NV_RS_BRIDGE_MAX_CHANNELS; k++) {
			struct nv_rs_bridge_chan *bc = &g_bridge_chans[i + k];

			if (bc->used) {
				detached[count].handle = bc->handle;
				detached[count].pages  = bridge_chan_detach_locked(bc);
				count++;
			}
		}
		mutex_unlock(&g_bridge_lock);
		for (k = 0; k < count; k++) {
			struct nv_rs_bridge_chan_pages pages = detached[k].pages;
			u64 handle = detached[k].handle;

			if (handle)
				nv_rs_uvm_iface_retain_channel_pages(handle, (size_t)pages.userd_cpu, pages.userd_size,
								   (size_t)pages.gpfifo_cpu, pages.gpfifo_size);
			else
				bridge_chan_free_pages(pages);
		}
	}
	nv_rs_uvm_iface_release_session_completions();
}

static int __init nv_rs_uvm_bridge_init(void)
{
	return 0;
}

module_init(nv_rs_uvm_bridge_init);
module_exit(nv_rs_uvm_bridge_exit);

MODULE_LICENSE("Dual MIT/GPL");
MODULE_AUTHOR("nvidia-driver-rs");
MODULE_DESCRIPTION("RM<->UVM nvUvmInterface* 580.178.04 symbol bridge for nvidia_rs.ko");
