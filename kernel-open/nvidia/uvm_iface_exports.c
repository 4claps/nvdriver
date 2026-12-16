// SPDX-License-Identifier: MIT
/* Export all 76 nv_rs_uvm_iface_* Rust FFI entry points from nvidia_rs.ko.
 *
 * Keeping these in the nv_rs_* namespace avoids colliding with stock nvidia.ko's
 * nvUvmInterface* exports during host Dual-GPU Parity runs, while allowing the
 * standalone nvidia_rs_uvm_bridge.ko module to expose all 76 nvUvmInterface*
 * symbols with exact 580.178.04 C prototypes and modversions CRCs to stock
 * nvidia-uvm.ko. */
#include <linux/gfp.h>
#include <linux/module.h>
#include <linux/types.h>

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
extern u32 nv_rs_uvm_iface_access_bits_buf_alloc(u64 device, u64 *handle_out,
						 u8 *dirty_out, u32 *granularity_out,
						 u64 *enabled_mask_out);
extern u32 nv_rs_uvm_iface_access_bits_buf_free(u64 device, u64 handle);
extern u32 nv_rs_uvm_iface_access_bits_buf_dump(u64 device, u64 handle, u32 mode,
						u64 *current_bits_out, u32 *count_out);
extern u32 nv_rs_uvm_iface_access_bits_buf_push_hw_word(u64 device, u64 handle,
							u32 word_idx, u64 bits);
extern u32 nv_rs_uvm_iface_register_uvm_events(size_t cookie);
extern void nv_rs_uvm_iface_deregister_uvm_events(void);

void nv_rs_uvm_free_pages_exact(size_t ptr, size_t size);
void nv_rs_uvm_free_pages_exact(size_t ptr, size_t size)
{
	if (ptr && size)
		free_pages_exact((void *)ptr, size);
}

EXPORT_SYMBOL(nv_rs_uvm_iface_register_uvm_callbacks);
EXPORT_SYMBOL(nv_rs_uvm_iface_deregister_uvm_ops);
EXPORT_SYMBOL(nv_rs_uvm_iface_register_gpu);
EXPORT_SYMBOL(nv_rs_uvm_iface_unregister_gpu);
EXPORT_SYMBOL(nv_rs_uvm_iface_session_create);
EXPORT_SYMBOL(nv_rs_uvm_iface_session_destroy);
EXPORT_SYMBOL(nv_rs_uvm_iface_release_session_completions);
EXPORT_SYMBOL(nv_rs_uvm_iface_device_create);
EXPORT_SYMBOL(nv_rs_uvm_iface_device_destroy);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_gpu_info);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_fb_info);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_ecc_info);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_nvlink_info);
EXPORT_SYMBOL(nv_rs_uvm_iface_query_caps);
EXPORT_SYMBOL(nv_rs_uvm_iface_query_copy_engines_caps);
EXPORT_SYMBOL(nv_rs_uvm_iface_memory_alloc_fb);
EXPORT_SYMBOL(nv_rs_uvm_iface_memory_alloc_sys);
EXPORT_SYMBOL(nv_rs_uvm_iface_memory_free);
EXPORT_SYMBOL(nv_rs_uvm_iface_service_device_interrupts_rm);
EXPORT_SYMBOL(nv_rs_uvm_iface_own_page_fault_intr);
EXPORT_SYMBOL(nv_rs_uvm_iface_address_space_create);
EXPORT_SYMBOL(nv_rs_uvm_iface_address_space_destroy);
EXPORT_SYMBOL(nv_rs_uvm_iface_set_page_directory);
EXPORT_SYMBOL(nv_rs_uvm_iface_unset_page_directory);
EXPORT_SYMBOL(nv_rs_uvm_iface_p2p_object_create);
EXPORT_SYMBOL(nv_rs_uvm_iface_p2p_object_destroy);
EXPORT_SYMBOL(nv_rs_uvm_iface_tsg_allocate);
EXPORT_SYMBOL(nv_rs_uvm_iface_tsg_destroy);
EXPORT_SYMBOL(nv_rs_uvm_iface_channel_allocate);
EXPORT_SYMBOL(nv_rs_uvm_iface_channel_destroy);
EXPORT_SYMBOL(nv_rs_uvm_iface_filter_live_channels);
EXPORT_SYMBOL(nv_rs_uvm_iface_retain_channel_pages);
EXPORT_SYMBOL(nv_rs_uvm_iface_paging_channel_allocate);
EXPORT_SYMBOL(nv_rs_uvm_iface_paging_channel_destroy);
EXPORT_SYMBOL(nv_rs_uvm_iface_toggle_prefetch_faults);
EXPORT_SYMBOL(nv_rs_uvm_iface_report_fatal_error);
EXPORT_SYMBOL(nv_rs_uvm_iface_init_access_cntr_info);
EXPORT_SYMBOL(nv_rs_uvm_iface_destroy_access_cntr_info);
EXPORT_SYMBOL(nv_rs_uvm_iface_enable_access_cntr);
EXPORT_SYMBOL(nv_rs_uvm_iface_disable_access_cntr);
EXPORT_SYMBOL(nv_rs_uvm_iface_flush_replayable_fault_buffer);
EXPORT_SYMBOL(nv_rs_uvm_iface_has_pending_non_replayable_faults);
EXPORT_SYMBOL(nv_rs_uvm_iface_dup_address_space);
EXPORT_SYMBOL(nv_rs_uvm_iface_dup_allocation);
EXPORT_SYMBOL(nv_rs_uvm_iface_dup_memory);
EXPORT_SYMBOL(nv_rs_uvm_iface_free_duped_handle);
EXPORT_SYMBOL(nv_rs_uvm_iface_memory_cpu_map);
EXPORT_SYMBOL(nv_rs_uvm_iface_memory_cpu_unmap);
EXPORT_SYMBOL(nv_rs_uvm_iface_retain_channel);
EXPORT_SYMBOL(nv_rs_uvm_iface_bind_channel_resources);
EXPORT_SYMBOL(nv_rs_uvm_iface_stop_channel);
EXPORT_SYMBOL(nv_rs_uvm_iface_release_channel);
EXPORT_SYMBOL(nv_rs_uvm_iface_paging_channels_map);
EXPORT_SYMBOL(nv_rs_uvm_iface_paging_channels_unmap);
EXPORT_SYMBOL(nv_rs_uvm_iface_paging_channel_push_stream);
EXPORT_SYMBOL(nv_rs_uvm_iface_report_non_replayable_fault);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_non_replayable_faults);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_pma_object);
EXPORT_SYMBOL(nv_rs_uvm_iface_pma_register_eviction_callbacks);
EXPORT_SYMBOL(nv_rs_uvm_iface_pma_unregister_eviction_callbacks);
EXPORT_SYMBOL(nv_rs_uvm_iface_init_fault_info);
EXPORT_SYMBOL(nv_rs_uvm_iface_destroy_fault_info);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_external_alloc_ptes);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_external_alloc_phys_addrs);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_channel_resource_ptes);
EXPORT_SYMBOL(nv_rs_uvm_iface_pma_alloc_pages);
EXPORT_SYMBOL(nv_rs_uvm_iface_pma_pin_pages);
EXPORT_SYMBOL(nv_rs_uvm_iface_pma_free_pages);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_init_context);
EXPORT_SYMBOL(nv_rs_uvm_iface_deinit_csl_context);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_rotate_key);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_rotate_iv);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_increment_iv);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_query_message_pool);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_log_encryption);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_encrypt);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_decrypt);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_p2p_caps);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_sign);
EXPORT_SYMBOL(nv_rs_uvm_iface_access_bits_buf_alloc);
EXPORT_SYMBOL(nv_rs_uvm_iface_access_bits_buf_free);
EXPORT_SYMBOL(nv_rs_uvm_iface_access_bits_buf_dump);
EXPORT_SYMBOL(nv_rs_uvm_iface_access_bits_buf_push_hw_word);
EXPORT_SYMBOL(nv_rs_uvm_iface_register_uvm_events);
EXPORT_SYMBOL(nv_rs_uvm_iface_deregister_uvm_events);
