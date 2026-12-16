// SPDX-License-Identifier: MIT
/*
 * Clean-room standalone kernel modeset module for nvdriver/nvdriver (nvidia_rs_modeset.ko).
 *
 * Implements:
 *  1. Live GSP-RM / Display RM session management via nvidia_rs.ko's exported
 *     nv_rs_modeset_* interface (0x0073 DispCommon, NvDisplay *70, DispSfUser *71,
 *     Core *7d, Window *7e channels, NV0073 connector/EDID/SOR discovery).
 *  2. Clean-room KAPI (`nv_rs_kms_get_ops_v2`) exported directly to `nvidia_rs_drm.ko`:
 *     GPU discovery, connector/EDID enumeration, real page-backed GEM/scanout
 *     memory allocation & handle sharing, atomic head/window commit + vblank
 *     dispatch, and semaphore surface explicit-sync primitives.
 *  3. Userspace `/dev/nvidia-rs-modeset` chardev (symlinked to `/dev/nvidia-modeset`)
 *     implementing the exact 580.178.04 `NVKMS_IOCTL_IOWR` wrapper + `poll()`.
 */
#include <linux/atomic.h>
#include <linux/delay.h>
#include <linux/dma-buf.h>
#include <linux/dma-mapping.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/highmem.h>
#include <linux/idr.h>
#include <linux/io.h>
#include <linux/ioctl.h>
#include <linux/ktime.h>
#include <linux/list.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/pm_runtime.h>
#include <linux/poll.h>
#include <linux/random.h>
#include <linux/refcount.h>
#include <linux/rwsem.h>
#include <linux/scatterlist.h>
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/sysfs.h>
#include <linux/uaccess.h>
#include <linux/version.h>
#include <linux/vmalloc.h>
#include <linux/wait.h>
#include <linux/workqueue.h>
#include <uapi/drm/drm_mode.h>

#include "nv_rs_kms_abi.h"

/* Exported by nvidia_rs.ko (modeset_iface_exports.c). */
extern u32 nv_rs_modeset_get_rm_ops(void *rm_ops);
extern int nv_rs_modeset_alloc_stack(void **sp);
extern void nv_rs_modeset_free_stack(void *sp);
extern u32 nv_rs_modeset_enumerate_gpus(void *gpu_info);
extern int nv_rs_modeset_open_gpu(u32 gpu_id, void *sp);
extern void nv_rs_modeset_close_gpu(u32 gpu_id, void *sp);
extern void nv_rs_modeset_op(void *sp, void *ops_cmd);
extern int nv_rs_modeset_set_callbacks(const void *cb);
extern int nv_rs_modeset_query_gpu_caps(u32 gpu_id, void *out_caps);
extern int nv_rs_modeset_register_irq_callback(u32 kind, u32 gpu_id,
					       u32 head_or_dpy_mask,
					       u32 rg_line_num,
					       unsigned long callback_fn,
					       unsigned long user_data);
extern bool nv_rs_modeset_unregister_irq_callback(u32 slot);
extern int nv_rs_modeset_vram_alloc(u32 gpu_id, u64 size, u64 align, u32 flags,
				    struct nv_rs_modeset_vram_alloc *out);
extern void nv_rs_modeset_vram_free(u32 gpu_id, u64 token);
extern int nv_rs_modeset_vram_bar1_info(u32 gpu_id, u64 vram_offset, u64 size,
					u64 *out_bar1_phys);
extern int nv_rs_modeset_bar1_map(u32 gpu_id, u64 vram_offset, u64 size,
				  u64 *out_bar1_phys, u64 *out_cookie);
extern void nv_rs_modeset_bar1_unmap(u32 gpu_id, u64 cookie);
extern void nv_rs_modeset_register_bar1_revoke(void (*fn)(u32 gpu_id));
extern int nv_rs_modeset_query_rm_mem(u32 h_client, u32 h_memory,
				      struct nv_rs_modeset_vram_alloc *out);
extern int nv_rs_modeset_acquire_rm_sysmem_pages(u32 h_client, u32 h_memory,
						 struct page ***out_pages,
						 u32 *out_page_count,
						 u64 *out_size,
						 u64 *out_pin_token);
extern int nv_rs_modeset_read_semsurf(u32 h_client, u32 h_semsurf,
				      u64 index, u64 *out_value);
extern int nv_rs_rmapi_register_kms_pages(u32 client, u32 device, u32 handle,
					  u32 gpu_id, struct page *const *pages,
					  u32 page_count);
extern void nv_rs_rmapi_os_release_kms_pages(u64 token);
extern int nv_rs_modeset_dma_alloc(u32 gpu_id, u64 size,
				   struct nv_rs_modeset_dma_buf *out);
extern void nv_rs_modeset_dma_free(struct nv_rs_modeset_dma_buf *buf);
/* A notifier buffer the firmware may still own stays parked in the core module, which outlives
 * this one; reclaim() retries the client free and only then hands the buffer back. */
extern void nv_rs_modeset_dma_park(struct nv_rs_modeset_dma_buf *buf, u32 gpu_id,
				   u32 h_client);
extern u32 nv_rs_modeset_dma_reclaim(u32 gpu_id);
/* Settles the buffers parked for a client whose free was confirmed by another path, so they are
 * released with their retention slots instead of waiting for a second free that handle cannot
 * answer. */
extern void nv_rs_modeset_dma_release_client(u32 gpu_id, u32 h_client);
/* True while the core module still records that the last teardown of this GPU confirmed the
 * firmware stopped and has not yet settled its parked buffers with that verdict. */
extern bool nv_rs_modeset_dma_gpu_stop_confirmed(u32 gpu_id);
extern u32 nv_rs_modeset_gsp_register_mem(u32 gpu_id, u32 h_client, u32 h_device,
					  u32 h_memory, u32 h_class,
					  u64 phys_addr, u64 size,
					  u32 pte_kind, u32 flags);
extern u32 nv_rs_modeset_gsp_alloc_ctxdma(u32 gpu_id, u32 h_client, u32 h_device,
					  u32 h_subdevice, u32 h_ctxdma,
					  u32 h_memory, u32 flags,
					  u64 offset, u64 limit);
extern u32 nv_rs_modeset_gsp_bind_ctxdma(u32 gpu_id, u32 h_client, u32 h_channel,
					 u32 h_ctxdma);
extern u32 nv_rs_modeset_gsp_detach_pushbuf(u32 gpu_id, u32 h_client, u32 h_class,
					    u32 h_instance);
extern void nv_rs_irq_stats_dump(void);
/* Exported by nvidia_rs.ko (rmapi_node.c, EXPORT_SYMBOL_GPL). */
extern void nv_rs_gpu_nice_set_drm_master(u32 gpu_id, u32 pid, u64 start_time);
extern int nv_rs_modeset_plan_dp_dsc(const u8 *dp_caps_raw, u32 dp_caps_len,
				     const u8 *sink_dpcd_60, u32 sink_dpcd_60_len,
				     const void *mode, void *out_plan);
extern int nv_rs_modeset_calc_dp_sst_watermark(const u8 *dp_caps_raw, u32 dp_caps_len,
					       u32 link_bw, u32 lanes, u64 pclk_hz,
					       u32 hactive, u32 htotal, u32 bpc,
					       u32 *out_tu_size, u32 *out_watermark,
					       u32 *out_hblank_sym, u32 *out_vblank_sym);
extern u32 nv_rs_nvkms_param_size_580(u32 cmd);
extern int nv_rs_nvkms_validate_alloc_device(u64 address, u32 size, u32 rm_device_id,
					     u32 mig_device);
extern int nv_rs_nvkms_validate_event_interest(u64 address, u32 size, u32 mask);
extern int nv_rs_nvkms_validate_alloc_swap_group(u64 address, u32 size, const u32 *head_masks);
extern int nv_rs_nvkms_validate_free_device(u64 address, u32 size, u32 device_handle);
extern int nv_rs_nvkms_validate_query_disp(u64 address, u32 size, u8 device_exists,
					   u32 disp_handle, u32 num_disps);
extern int nv_rs_nvkms_validate_query_framelock(u64 address, u32 size, u32 framelock_handle,
						u32 num_framelocks);
extern int nv_rs_nvkms_validate_get_next_event(u64 address, u32 size);
extern int nv_rs_nvkms_validate_free_swap_group(u64 address, u32 size, u32 device_handle,
						u32 swap_group_handle);
extern int nv_rs_nvkms_ownership_grab(u32 rm_device_id, u64 file_id, u32 device_handle);
extern int nv_rs_nvkms_ownership_release(u32 rm_device_id, u64 file_id, u32 device_handle);
extern u8 nv_rs_nvkms_ownership_is_owner(u32 rm_device_id, u64 file_id, u32 device_handle);
extern void nv_rs_nvkms_ownership_release_device(u64 file_id, u32 device_handle);
extern void nv_rs_nvkms_ownership_release_file(u64 file_id);
extern int nv_rs_nvkms_surface_register(u64 file_id, u32 device_handle, u32 rm_device_id,
					u8 use_fd, s32 plane0_fd, u64 plane0_offset,
					u32 plane0_pitch, u64 plane0_size, u32 width,
					u32 height, u32 layout, u32 format,
					u64 backing_token, u32 *out_surface_handle);
extern int nv_rs_nvkms_surface_unregister(u64 file_id, u32 device_handle, u32 surface_handle,
					  u8 skip_sync);
extern int nv_rs_nvkms_surface_grant(u64 owner_file_id, u32 device_handle, u32 surface_handle,
				     u64 grant_file_id);
extern int nv_rs_nvkms_surface_grant_rm_device(u64 grant_file_id, u32 *out_rm_device_id);
extern int nv_rs_nvkms_surface_acquire(u64 acquirer_file_id, u32 acquirer_device_handle,
				       u32 acquirer_rm_device_id, u64 grant_file_id,
				       u32 *out_surface_handle);
extern int nv_rs_nvkms_surface_release(u64 acquirer_file_id, u32 device_handle, u32 surface_handle);
extern void nv_rs_nvkms_surface_release_device(u64 file_id, u32 device_handle);
extern void nv_rs_nvkms_surface_release_file(u64 file_id);
extern u64 nv_rs_nvkms_surface_pop_reaped_backing(void);
extern int nv_rs_nvkms_validate_fbcon_disabled_userspace(u64 address, u32 size, u8 device_exists);
extern int nv_rs_nvkms_validate_set_cursor_image(u64 address, u32 size, u32 device_handle,
						 u32 disp_handle, u32 head);
extern int nv_rs_nvkms_validate_move_cursor(u64 address, u32 size, u32 device_handle,
					    u32 disp_handle, u32 head);
extern int nv_rs_nvkms_validate_set_lut(u64 address, u32 size, u32 device_handle,
					u32 disp_handle, u32 head);
extern int nv_rs_nvkms_validate_check_lut_notifier(u64 address, u32 size, u32 device_handle,
						   u32 disp_handle, u32 head);
extern int nv_rs_nvkms_validate_idle_base_channel(u64 address, u32 size, u32 device_handle);
extern int nv_rs_nvkms_validate_declare_dynamic_dpy_interest(u64 address, u32 size,
							     u32 device_handle, u32 disp_handle,
							     u32 dpy_id);
extern int nv_rs_nvkms_validate_grant_permissions(u64 address, u32 size, u32 device_handle,
						  s32 fd, u32 perm_type);
extern int nv_rs_nvkms_validate_acquire_permissions(u64 address, u32 size, u32 device_handle,
						    s32 fd);
extern int nv_rs_nvkms_validate_revoke_permissions(u64 address, u32 size, u32 device_handle,
						   u32 perm_type);
extern int nv_rs_nvkms_validate_query_dpy_crc32(u64 address, u32 size, u32 device_handle,
						u32 disp_handle, u32 dpy_id);
extern int nv_rs_nvkms_validate_join_swap_group(u64 address, u32 size, u32 device_handle,
						u32 swap_group_handle);
extern int nv_rs_nvkms_validate_leave_swap_group(u64 address, u32 size, u32 device_handle,
						 u32 swap_group_handle);
extern int nv_rs_nvkms_validate_set_swap_group_clip_list(u64 address, u32 size, u32 device_handle,
							 u32 swap_group_handle, u32 n_clip_rects);
extern int nv_rs_nvkms_validate_enable_vblank_sync_object(u64 address, u32 size, u32 device_handle,
							  u32 disp_handle, u32 head);
extern int nv_rs_nvkms_validate_disable_vblank_sync_object(u64 address, u32 size, u32 device_handle,
							   u32 disp_handle, u32 head);
extern int nv_rs_nvkms_validate_notify_vblank(u64 address, u32 size, u32 device_handle,
					      u32 disp_handle, u32 head);
extern int nv_rs_nvkms_validate_query_connector_static_data(u64 address, u32 size, u32 device_handle,
							    u32 disp_handle, u32 connector_handle);
extern int nv_rs_nvkms_validate_query_connector_dynamic_data(u64 address, u32 size, u32 device_handle,
							     u32 disp_handle, u32 connector_handle);
extern int nv_rs_nvkms_validate_query_dpy_static_data(u64 address, u32 size, u32 device_handle,
						      u32 disp_handle, u32 dpy_id);
extern int nv_rs_nvkms_validate_query_dpy_dynamic_data(u64 address, u32 size, u32 device_handle,
						       u32 disp_handle, u32 dpy_id);
extern int nv_rs_nvkms_validate_mode_index(u64 address, u32 size, u32 device_handle,
					   u32 disp_handle, u32 dpy_id);
extern int nv_rs_nvkms_validate_mode(u64 address, u32 size, u32 device_handle,
				     u32 disp_handle, u32 dpy_id);
extern int nv_rs_nvkms_validate_set_mode(u64 address, u32 size, u32 device_handle,
					 u32 requested_disps_bitmask);
extern int nv_rs_nvkms_validate_flip(u64 address, u32 size, u32 device_handle, u32 disp_handle);
extern int nv_rs_nvkms_validate_set_dpy_attribute(u64 address, u32 size, u32 device_handle,
						  u32 disp_handle, u32 dpy_id);
extern int nv_rs_nvkms_validate_get_dpy_attribute(u64 address, u32 size, u32 device_handle,
						  u32 disp_handle, u32 dpy_id);
extern int nv_rs_nvkms_validate_get_dpy_attribute_valid_values(u64 address, u32 size, u32 device_handle,
							       u32 disp_handle, u32 dpy_id);
extern int nv_rs_nvkms_validate_set_disp_attribute(u64 address, u32 size, u32 device_handle,
						   u32 disp_handle);
extern int nv_rs_nvkms_validate_get_disp_attribute(u64 address, u32 size, u32 device_handle,
						   u32 disp_handle);
extern int nv_rs_nvkms_validate_get_disp_attribute_valid_values(u64 address, u32 size, u32 device_handle,
								u32 disp_handle);
extern int nv_rs_nvkms_validate_set_framelock_attribute(u64 address, u32 size, u32 framelock_handle);
extern int nv_rs_nvkms_validate_get_framelock_attribute(u64 address, u32 size, u32 framelock_handle);
extern int nv_rs_nvkms_validate_get_framelock_attr_valid_values(u64 address, u32 size,
								     u32 framelock_handle);
extern int nv_rs_nvkms_validate_clear_unicast_event(u64 address, u32 size, s32 event_fd);
extern int nv_rs_nvkms_validate_get_3dvision_dongle_param_bytes(u64 address, u32 size,
								u32 device_handle, u32 disp_handle);
extern int nv_rs_nvkms_validate_set_3dvision_aegis_params(u64 address, u32 size,
							  u32 device_handle, u32 disp_handle);
extern int nv_rs_nvkms_validate_set_layer_position(u64 address, u32 size, u32 device_handle,
						   u32 disp_handle, u32 head);
extern int nv_rs_nvkms_validate_register_deferred_request_fifo(u64 address, u32 size,
							       u32 device_handle, u32 surface_handle);
extern int nv_rs_nvkms_validate_unregister_deferred_request_fifo(u64 address, u32 size,
								 u32 device_handle, u32 fifo_handle);
extern int nv_rs_nvkms_validate_grant_swap_group(u64 address, u32 size, u32 device_handle,
						 u32 swap_group_handle, s32 fd);
extern int nv_rs_nvkms_validate_acquire_swap_group(u64 address, u32 size, u32 device_handle, s32 fd);
extern int nv_rs_nvkms_validate_release_swap_group(u64 address, u32 size, u32 device_handle,
						   u32 swap_group_handle);
extern int nv_rs_nvkms_validate_switch_mux(u64 address, u32 size, u32 device_handle, u32 disp_handle);
extern int nv_rs_nvkms_validate_get_mux_state(u64 address, u32 size, u32 device_handle, u32 disp_handle);
extern int nv_rs_nvkms_validate_set_fliplock_group(u64 address, u32 size, u32 device_handle,
						   u32 disp_handle, u32 head);
extern int nv_rs_nvkms_validate_enable_vblank_sem_control(u64 address, u32 size, u32 device_handle,
							  u32 disp_handle, u32 head);
extern int nv_rs_nvkms_validate_disable_vblank_sem_control(u64 address, u32 size, u32 device_handle,
							   u32 disp_handle, u32 head);
extern int nv_rs_nvkms_validate_accel_vblank_sem_controls(u64 address, u32 size, u32 device_handle,
							  u32 disp_handle);
extern int nv_rs_nvkms_validate_580_cmd_63(u64 address, u32 size, u32 device_handle);
extern int nv_rs_nvkms_validate_580_cmd_64(u64 address, u32 size, u32 device_handle);
extern int nv_rs_nvkms_mode_from_edid(const u8 *edid, u32 edid_len, u32 mode_index,
				      void *out_timing);
extern int nv_rs_nvkms_mode_validate(const void *timing, u32 max_w, u32 max_h,
				     u32 max_pclk_khz);
extern u32 nv_rs_nvkms_edid_name(const u8 *edid, u32 edid_len, u8 *out_name, u32 out_cap);
extern u8 nv_rs_nvkms_surface_exists(u64 file_id, u32 device_handle, u32 surface_handle);
extern int nv_rs_nvkms_validate_flip_580(u64 address, u32 size, u32 device_handle,
					 u64 p_flip_head, u32 num_flip_heads);
extern int nv_rs_nvkms_event_interest_ok(u64 address, u32 size, u32 mask);
extern int nv_rs_nvkms_perm_grant(u64 owner_file_id, u32 owner_device_handle, u32 rm_device_id,
				  u64 grant_file_id, u32 perm_type, const u8 *payload);
extern int nv_rs_nvkms_perm_grant_rm_dev(u64 grant_file_id, u32 *out_rm_device_id);
extern int nv_rs_nvkms_perm_acquire(u64 acquirer_file_id, u32 acquirer_device_handle,
				    u32 acquirer_rm_device_id, u64 grant_file_id,
				    u32 *out_perm_type, u8 *out_payload, u64 *out_pending_token);
extern void nv_rs_nvkms_perm_commit(u64 grant_file_id, u64 pending_token);
extern void nv_rs_nvkms_perm_rollback(u64 acquirer_file_id, u32 acquirer_device_handle,
				      u64 grant_file_id, u64 pending_token);
extern int nv_rs_nvkms_perm_revoke_expl(u64 owner_file_id, u32 rm_device_id,
					u32 perm_type, const u8 *payload);
extern int nv_rs_nvkms_perm_revoke(u64 owner_file_id, u32 rm_device_id,
				   u32 type_mask, u32 dpy_mask);
extern u8 nv_rs_nvkms_perm_has(u64 file_id, u32 rm_device_id, u32 perm_type);
extern int nv_rs_nvkms_fifo_register(u64 file_id, u32 device_handle, u32 surface_handle,
				     u32 *out_fifo_handle);
extern int nv_rs_nvkms_fifo_unregister(u64 file_id, u32 device_handle, u32 fifo_handle);
extern int nv_rs_nvkms_sg_alloc(u64 owner_file_id, u32 owner_device_handle, u32 rm_device_id,
				const u32 *head_masks, u32 num_disps, u32 num_heads,
				u32 *out_handle);
extern int nv_rs_nvkms_sg_free(u64 owner_file_id, u32 device_handle, u32 handle);
extern int nv_rs_nvkms_sg_grant(u64 owner_file_id, u32 device_handle, u32 handle,
				u64 grant_file_id);
extern int nv_rs_nvkms_sg_grant_rm_dev(u64 grant_file_id, u32 *out_rm_device_id);
extern int nv_rs_nvkms_sg_acquire(u64 acquirer_file_id, u32 acquirer_device_handle,
				  u32 acquirer_rm_device_id, u64 grant_file_id,
				  u32 *out_handle, u64 *out_pending_token);
extern void nv_rs_nvkms_sg_commit(u64 grant_file_id, u64 pending_token);
extern void nv_rs_nvkms_sg_rollback(u64 grant_file_id, u64 acquirer_file_id,
				    u32 device_handle, u32 handle, u64 pending_token);
extern int nv_rs_nvkms_sg_release(u64 acquirer_file_id, u32 device_handle, u32 handle);
extern int nv_rs_nvkms_sg_join(u64 file_id, u32 device_handle, u32 handle, u32 member_id);
extern int nv_rs_nvkms_sg_leave(u64 file_id, u32 device_handle, u32 handle, u32 member_id);
extern int nv_rs_nvkms_sg_set_clip(u64 file_id, u32 device_handle, u32 handle, u32 n_clip_rects);
extern int nv_rs_nvkms_dpy_attr_set(u32 rm_device_id, u32 dpy_id, u32 attr, s64 value);
extern int nv_rs_nvkms_dpy_attr_get(u32 rm_device_id, u32 dpy_id, u32 attr, s64 *out_val);
extern int nv_rs_nvkms_dpy_attr_valid(u32 attr, void *out_valid);
extern int nv_rs_nvkms_disp_attr_set(u32 rm_device_id, u32 disp_handle, u32 attr, s64 value);
extern int nv_rs_nvkms_disp_attr_get(u32 rm_device_id, u32 disp_handle, u32 attr, s64 *out_val);
extern int nv_rs_nvkms_disp_attr_valid(u32 attr, void *out_valid);
extern int nv_rs_nvkms_vblank_sync_en(u64 file_id, u32 device_handle, u32 rm_device_id,
				      u32 head, u32 *out_handle);
extern int nv_rs_nvkms_vblank_sync_dis(u64 file_id, u32 device_handle, u32 head, u32 handle);
extern int nv_rs_nvkms_vblank_sem_en(u64 file_id, u32 device_handle, u32 rm_device_id,
				     u32 head, u32 *out_handle);
extern int nv_rs_nvkms_vblank_sem_dis(u64 file_id, u32 device_handle, u32 head, u32 handle);
extern int nv_rs_nvkms_vblank_sem_accel(u32 rm_device_id, u32 head_mask);
extern int nv_rs_nvkms_fliplock_set(u32 rm_device_id, u32 head, u32 group_id);
extern int nv_rs_nvkms_mux_switch(u32 rm_device_id, u32 target_state);
extern int nv_rs_nvkms_mux_get(u32 rm_device_id, u32 *out_state);
extern int nv_rs_nvkms_cmd64_mark(u32 rm_device_id, u32 index);
extern int nv_rs_nvkms_decode_crc32_notifier(const u32 *words, u32 *comp_out,
					     u32 *rg_out, u32 *out_out);
extern void nv_rs_nvkms_state_rel_dev(u64 file_id, u32 device_handle);
extern void nv_rs_nvkms_state_rel_file(u64 file_id);

/* Matches Rust #[repr(C)] nv_rs_core::nvkms::modes::NvkmsModeTiming. */
struct nv_rs_nvkms_mode_timing {
	u32 pixel_clock_khz;
	u32 hdisplay;
	u32 hsync_start;
	u32 hsync_end;
	u32 htotal;
	u32 vdisplay;
	u32 vsync_start;
	u32 vsync_end;
	u32 vtotal;
	u32 flags;
	u32 width_mm;
	u32 height_mm;
	u16 image_size_mm[2];
	u32 refresh_mhz;
	u8  preferred;
	u8  source;
	u8  pad[2];
};

/* Matches Rust #[repr(C)] nv_rs_core::nvkms::state::NvkmsAttrValidValues. */
struct nv_rs_nvkms_attr_valid_values {
	u32 value_type;
	u32 flags;
	s64 min_or_mask;
	s64 max_val;
};

/* Matches Rust #[repr(C)] NvRsDpDscMode in src/nvidia/kernel/modeset_ffi.rs. */
struct nv_rs_dp_dsc_mode {
	u64 pclk_hz;
	u32 core_class;
	u32 hactive;
	u32 htotal;
	u32 vactive;
	u32 bpc;
	u32 override_bpp_x16;
	u8  sink_fec_cap;
	u8  dual_mode;
	u8  sink_max_link_bw;
	u8  sink_max_lanes;
	u8  pad[4];
};

/* Matches Rust #[repr(C)] NvRsDpDscPlan in src/nvidia/kernel/modeset_ffi.rs. */
struct nv_rs_dp_dsc_plan {
	u32 dsc_enabled;
	u32 dual_mode;
	u32 bpp_x16;
	u32 slice_count;
	u32 slice_width;
	u32 slice_height;
	u32 slice_count_mask;
	u32 link_bw;
	u32 lane_count;
	u32 tu_size;
	u32 watermark;
	u32 hblank_sym;
	u32 vblank_sym;
	u32 dsc_ctrl_val;
	u32 dsc_pps_ctrl_val;
	u32 dsc_pps_head_val;
	u32 pps[32];
};

static bool virtual_display = true;
module_param(virtual_display, bool, 0444);
MODULE_PARM_DESC(virtual_display,
		 "Expose a virtual DP connector when no physical display is attached (default 1)");

static unsigned int virtual_heads = 1;
module_param(virtual_heads, uint, 0444);
MODULE_PARM_DESC(virtual_heads,
		 "Number of DisplayPort outputs on the virtual platform device (1-4, default 1)");

static unsigned int max_alloc_mb = 512;
module_param(max_alloc_mb, uint, 0644);
MODULE_PARM_DESC(max_alloc_mb,
		 "Maximum single KMS/GEM buffer allocation in MiB (default 512)");

/* Detach every display channel from its push buffer through GSP-RM before the
 * client is freed.  nouveau does the same in r535_chan_fini() ->
 * r535_disp_chan_set_pushbuf(..., NULL): the control
 * NV2080_CTRL_CMD_INTERNAL_DISPLAY_CHANNEL_PUSHBUFFER (0x20800a58) with
 * nothing bound.  Freeing the root client instead destroys the channels
 * without a per-channel destructor, leaving the FE push-buffer client armed
 * against display instance memory that goes away with our GSP-RM instance. */
static bool detach_pushbuf = true;
module_param(detach_pushbuf, bool, 0644);
MODULE_PARM_DESC(detach_pushbuf,
		 "Detach display channels from their push buffer at teardown (default 1)");

static bool modeset_sysfs_compat = true;
module_param(modeset_sysfs_compat, bool, 0444);
MODULE_PARM_DESC(modeset_sysfs_compat,
		 "Expose /sys/module/nvidia_modeset when /dev/nvidia-modeset compat node is registered (default 1)");
static bool nv_rs_sysfs_nvidia_modeset_linked;


/* Exact rm_kernel_rmapi_op opcodes (580.178.04). */
#define NV_RM_OP_ALLOC      0x15U
#define NV_RM_OP_CONTROL    0x36U
#define NV_RM_OP_DUP_OBJECT 0x37U

/* Exact NV0073 control IDs (580.178.04 & 620.73.04 SDK headers). */
#define NV0073_CMD_SYSTEM_GET_NUM_HEADS       0x00730102U
#define NV0073_CMD_SYSTEM_GET_SUPPORTED       0x00730107U
#define NV0073_CMD_SYSTEM_GET_CONNECT_STATE   0x00730108U
#define NV0073_CMD_SYSTEM_GET_ACTIVE          0x0073010cU
#define NV0073_CMD_SYSTEM_GET_BOOT_DISPLAYS   0x0073011eU
#define NV0073_CMD_SPECIFIC_GET_TYPE          0x00730240U
#define NV0073_CMD_SPECIFIC_GET_EDID_V2       0x00730245U
#define NV0073_CMD_SPECIFIC_GET_CONNECTOR     0x00730250U
#define NV0073_CMD_DFP_GET_INFO               0x00731140U
#define NV0073_CMD_SPECIFIC_SET_HDMI_ENABLE   0x00730273U
#define NV0073_CMD_SPECIFIC_SET_HDMI_AUDIO_MUTESTREAM 0x00730275U
#define NV0073_CMD_SPECIFIC_OR_GET_INFO       0x0073028bU
#define NV0073_CMD_SPECIFIC_SET_MONITOR_POWER 0x00730295U
#define NV0073_CMD_SPECIFIC_SET_HDMI_FRL_CFG  0x0073029aU
#define NV0073_CMD_DFP_SET_ELD_AUDIO_CAPS     0x00731144U
#define NV0073_CMD_DFP_SET_AUDIO_ENABLE       0x00731150U
#define NV0073_CMD_DFP_ASSIGN_SOR             0x00731152U
#define NV0073_CMD_DP_AUXCH_CTRL              0x00731341U
#define NV0073_CMD_DP_CTRL                    0x00731343U
#define NV0073_CMD_DP_SET_AUDIO_MUTESTREAM    0x00731359U
#define NV0073_CMD_DP_CONFIG_STREAM           0x00731362U
#define NV0073_CMD_DP_SET_MANUAL_DISPLAYPORT  0x00731365U
#define NV0073_CMD_DP_GET_CAPS                0x00731369U
#define NV0073_CMD_DP_CONFIGURE_FEC           0x0073137aU
#define NV0073_CMD_DP2X_LINK_TRAINING_CTRL    0x00731383U
#define NV5070_CMD_SET_SOR_FLUSH_MODE         0x50700457U

/* ABI-aware NV0073 parameter sizes (580.178.04 vs 620.73.04):
 * - DP_GET_CAPS (0x00731369): 60 B on R580, 64 B on GMCAPI/R620+ (ctrl0073dp.h:1725-1745).
 * - SYSTEM_GET_ACTIVE (0x0073010c): 16 B on R580, 20 B on GMCAPI/R620+ (ctrl0073system.h:664-670).
 */
#define NV0073_DP_GET_CAPS_SIZE_580           60U
#define NV0073_DP_GET_CAPS_SIZE_620           64U
#define NV0073_SYSTEM_GET_ACTIVE_SIZE_580     16U
#define NV0073_SYSTEM_GET_ACTIVE_SIZE_620     20U

/* NV0073 DP 1.4a DSC / FEC / AUX constants (ogkm-620.73.04 ctrl0073dp.h & dpcd14.h). */
#define NV0073_DP_CMD_ENABLE_FEC_TRUE         (1U << 15)
#define NV0073_DP_ERR_ENABLE_FEC              (1U << 7)
#define NV0073_DP_AUXCH_CMD_NATIVE_WRITE      0x08U
#define NV0073_DP_AUXCH_CMD_NATIVE_READ       0x09U
#define NV_ERR_BUSY_RETRY                     0x00000003U
#define NV_ERR_TIMEOUT                        0x00000065U
#define NV_ERR_TIMEOUT_RETRY                  0x00000066U
#define NV_DPCD_MAX_LINK_RATE                 0x00001U
#define NV_DPCD_MAIN_LINK_CODING_CAP          0x00006U
#define NV_DPCD_MAX_LANE_COUNT                0x00002U
#define NV_DPCD14_TRAINING_AUX_RD_INTERVAL    0x0000eU
#define NV_DPCD14_EXTENDED_RX_CAP_BIT         0x80U
#define NV_DPCD14_EXTENDED_MAX_LINK_RATE      0x02201U
#define NV_DPCD14_DSC_CAPS_BASE               0x00060U
#define NV_DPCD14_DSC_CAPS_LEN                16U
#define NV_DPCD14_FEC_CAPABILITY              0x00090U
#define NV_DPCD14_FEC_CONFIGURATION           0x00120U
#define NV_DPCD14_DSC_ENABLE                  0x00160U
#define NV_DPCD20_MAIN_LINK_CODING_CAP        0x02206U
#define NV_DPCD20_128B_132B_LINK_RATES        0x02215U

/* NV0073_CTRL_SPECIFIC_GET_CONNECTOR_DATA type encodings. */
#define NV0073_CONN_TYPE_VGA      0x00U
#define NV0073_CONN_TYPE_DVI_I    0x30U
#define NV0073_CONN_TYPE_DVI_D    0x31U
#define NV0073_CONN_TYPE_DP_EXT   0x46U
#define NV0073_CONN_TYPE_DP_INT   0x47U
#define NV0073_CONN_TYPE_HDMI_A   0x61U
#define NV0073_CONN_TYPE_HDMI_C   0x63U

/* NvDisplay BAR0 user-area bases & pushbuffer ring constants (REA nv-modeset-kernel.o_binary). */
#define NV_UDISP_NVDISP_CORE_BASE      0x00680000U
#define NV_UDISP_NVDISP_NONCORE_BASE   0x0068f000U
#define NV_UDISP_CHANNEL_STRIDE        0x00001000U
#define NVDISP_PB_RING_BYTES           0x00001000U
#define NVDISP_PB_PUT_LIMIT            0x00000fd0U
#define NVDISP_PB_JUMP_0               0x20000000U

/* Exact NvDisplay Core / Window / CursorImm method byte offsets (580.178.04 REA). */
#define NVDISP_CORE_UPDATE             0x0200U
#define NVDISP_CORE_SOR_SET_CTRL_BASE  0x0300U
#define NVDISP_CORE_WIN_SET_CTRL_BASE  0x1000U
#define NVDISP_CORE_WIN_FMT_BOUNDS_OFF 0x0004U
#define NVDISP_CORE_WIN_MAX_SCALE_OFF  0x000cU
#define NVDISP_CORE_WIN_USAGE_BOUNDS_OFF 0x0010U
#define NVDISP_CORE_HEAD_BASE          0x2000U
#define NVDISP_HEAD_SET_CONTROL_OR     0x0004U
#define NVDISP_HEAD_SET_CONTROL        0x0008U
#define NVDISP_HEAD_SET_PCLK_FREQ      0x000cU
#define NVDISP_HEAD_SET_OUTPUT_SCALER  0x0014U
#define NVDISP_HEAD_SET_PCLK_CFG       0x001cU
#define NVDISP_HEAD_SET_DISPLAY_ID0    0x0020U
#define NVDISP_HEAD_SET_PCLK_MAX       0x0028U
#define NVDISP_HEAD_SET_MAX_OUT_SCALE  0x002cU
#define NVDISP_HEAD_SET_USAGE_BOUNDS   0x0030U
#define NVDISP_HEAD_SET_VP_POINT_IN    0x0048U
#define NVDISP_HEAD_SET_VP_SIZE_IN     0x004cU
#define NVDISP_HEAD_SET_VP_SIZE_OUT    0x0058U
#define NVDISP_HEAD_SET_VP_OUT_ADJUST  0x005cU
#define NVDISP_HEAD_SET_RASTER_SIZE    0x0064U
#define NVDISP_HEAD_SET_RASTER_SYNC    0x0068U
#define NVDISP_HEAD_SET_RASTER_BLK_END 0x006cU
#define NVDISP_HEAD_SET_RASTER_BLK_ST  0x0070U
#define NVDISP_HEAD_SET_CTX_CURSOR0    0x0088U
#define NVDISP_HEAD_SET_CTX_CURSOR1    0x008cU
#define NVDISP_HEAD_SET_OFF_CURSOR0    0x0090U
#define NVDISP_HEAD_SET_OFF_CURSOR1    0x0094U
#define NVDISP_HEAD_SET_STORAGE_CURSOR 0x0098U
#define NVDISP_HEAD_SET_CTRL_CURSOR    0x009cU
#define NVDISP_HEAD_SET_CTRL_CURSOR_COMP 0x00a0U
#define NVDISP_HEAD_SET_PCLK_FREQ_HI   0x00c0U
#define NVDISP_HEAD_SET_PCLK_MAX_HI    0x00c4U
#define NVDISP_HEAD_SET_CUR_ADDR_HI    0x0170U
#define NVDISP_HEAD_SET_CUR_ADDR_LO    0x0178U
#define NVDISP_HEAD_SET_MIN_FRAME_IDLE 0x0218U
#define NVDISP_HEAD_SET_DSC_CONTROL    0x02d4U
#define NVDISP_HEAD_SET_DSC_PPS_CTRL   0x02d8U
#define NVDISP_HEAD_SET_DSC_PPS_HEAD   0x02dcU
#define NVDISP_HEAD_SET_DSC_PPS_DATA0  0x02e0U
#define NVDISP_HEAD_DSC_PPS_DWORDS     32U
#define NVDISP_HEAD_SET_HBLANK_DELAY   0x0364U
#define NVDISP_SCALE_FACTOR_1X_XY      0x04000400U

#define NVDISP_SOR_PROTO_SINGLE_TMDS_A 0x1U
#define NVDISP_SOR_PROTO_SINGLE_TMDS_B 0x2U
#define NVDISP_SOR_PROTO_DUAL_TMDS     0x5U
#define NVDISP_SOR_PROTO_DP_A          0x8U
#define NVDISP_SOR_PROTO_DP_B          0x9U
#define NVDISP_SOR_PROTO_HDMI_FRL      0xcU

#define NVDISP_WIN_UPDATE              0x0200U
#define NVDISP_WIN_SET_SIZE            0x0224U
#define NVDISP_WIN_SET_STORAGE         0x0228U
#define NVDISP_WIN_SET_PARAMS          0x022cU
#define NVDISP_WIN_SET_PLANAR_STRG0    0x0230U
#define NVDISP_WIN_SET_CTX_DMA_ISO0    0x0240U
#define NVDISP_WIN_SET_OFFSET_ISO0     0x0260U
#define NVDISP_WIN_SET_CROPPED_SIZE_IN 0x0298U
#define NVDISP_WIN_SET_SIZE_OUT        0x02a4U
#define NVDISP_WIN_SET_CONTROL         0x0308U
/* NVC37E/NVC67E/NVC97E_SET_PRESENT_CONTROL (0x0308):
 * bits [3:0] = MIN_PRESENT_INTERVAL, bits [6:4] = BEGIN_MODE (0=NON_TEARING, 1=IMMEDIATE). */
#define NVDISP_WIN_PRESENT_CTRL_NON_TEARING 0x00000001U
#define NVDISP_WIN_PRESENT_CTRL_IMMEDIATE   (1U << 4)
#define NVDISP_WIN_SET_SURF_HI_ISO0    0x0658U
#define NVDISP_WIN_SET_SURF_LO_ISO0    0x0670U

/* Standard DRM fourcc codes (inline so nvidia_rs_modeset.ko has zero DRM dependency). */
#define NV_FOURCC(a, b, c, d) \
	((u32)(a) | ((u32)(b) << 8) | ((u32)(c) << 16) | ((u32)(d) << 24))
#define NV_DRM_FMT_RGB565        NV_FOURCC('R', 'G', '1', '6')
#define NV_DRM_FMT_ARGB8888      NV_FOURCC('A', 'R', '2', '4')
#define NV_DRM_FMT_XRGB8888      NV_FOURCC('X', 'R', '2', '4')
#define NV_DRM_FMT_ABGR8888      NV_FOURCC('A', 'B', '2', '4')
#define NV_DRM_FMT_XBGR8888      NV_FOURCC('X', 'B', '2', '4')
#define NV_DRM_FMT_ABGR2101010   NV_FOURCC('A', 'B', '3', '0')
#define NV_DRM_FMT_XBGR2101010   NV_FOURCC('X', 'B', '3', '0')
#define NV_DRM_FMT_ABGR16161616F NV_FOURCC('A', 'B', '4', 'H')
#define NV_DRM_FMT_XBGR16161616F NV_FOURCC('X', 'B', '4', 'H')

/* RM handles allocated per display device. */
#define NV_KMS_H_CLIENT_BASE     0xc1d00000U
#define NV_KMS_H_DEVICE          0x00080001U
#define NV_KMS_H_SUBDEVICE       0x00080002U
#define NV_KMS_H_DISP_COMMON     0x00080003U
#define NV_KMS_H_NVDISPLAY       0x00080004U
#define NV_KMS_H_SF_USER         0x00080005U
#define NV_KMS_H_CORE_PB_MEM     0x00080008U
#define NV_KMS_H_CORE_PB_CTX     0x00080009U
#define NV_KMS_H_WIN_PB_MEM_BASE 0x00080010U
#define NV_KMS_H_WIN_PB_CTX_BASE 0x00080018U
#define NV_KMS_H_CORE_CH         0x00080020U
#define NV_KMS_H_WIN_CH_BASE     0x00080030U
#define NV_KMS_H_CURSOR_CH_BASE  0x00080040U
#define NV_KMS_H_CRC_MEM_BASE    0x00080050U
#define NV_KMS_H_CRC_CTX_BASE    0x00080058U
#define NVDISP_HEAD_SET_CONTEXT_DMA_CRC 0x0180U
#define NVDISP_HEAD_SET_CRC_CONTROL     0x0184U
#define NV_KMS_H_FB_MEM_BASE     0x00090000U
#define NV_KMS_H_FB_CTX_BASE     0x000a0000U
#define NV_KMS_H_SYNC_PB_MEM     0x0040U
#define NV_KMS_H_SYNC_PB_CTX     0x0041U

#define NVDISP_NOTIFIER_SIZE     0x1000U
#define NVDISP_CORE_SET_CONTEXT_DMA_NOTIFIER 0x0208U
/* Blackwell C9+ Core channel notifier surface address: the same surface the C3..C7 classes take as
 * a ctxdma handle is a 64-bit address split over two methods
 * (EvoSetCoreNotifierSurfaceAddressAndControlC9), the split CoreEncoder::set_notifier() in
 * src/nvidia/src/gpu/nvdisp_pushbuf.rs emits. */
#define NVDISP_CORE_SET_NOTIFIER_ADDR_HI 0x0260U
#define NVDISP_CORE_SET_NOTIFIER_ADDR_LO 0x0264U
/* Blackwell C9+ surface address LO flags: aperture bits [3:2] plus VALID.  The notifier buffer is
 * dma-coherent system memory, so it carries the coherent system memory aperture. */
#define NVDISP_C9_ADDR_APERTURE_SYSMEM_COH 0x0000000cU
#define NVDISP_C9_ADDR_VALID               0x00000001U
#define NVDISP_CORE_WIN_ROTATED_FMT_BOUNDS_OFF 0x0008U

/* NV50VAIO_CHANNELDMA_ALLOCATION_PARAMETERS (40 bytes, REA RmAllocEvoChannel). */
struct nvdisp_dma_ch_alloc_params {
	u32 channel_instance;
	u32 h_object_buffer;
	u32 h_object_notify;
	u32 offset;
	u64 p_control;
	u32 flags;
	u32 initial_get_put_offset;
	u32 h_object_error;
	u32 pad;
};

/* NV50VAIO_CHANNELPIO_ALLOCATION_PARAMETERS (16 bytes, REA nvAllocCursorEvo). */
struct nvdisp_pio_ch_alloc_params {
	u32 channel_instance;
	u32 h_object_notify;
	u64 p_control;
};

/* Exact rm_kernel_rmapi_op command wrappers (580.178.04 `rm_kernel_rmapi_op`:
 * op=0x15 carries 48-byte NVOS64_PARAMETERS with `status` at +0x28). */
struct nv_rm_op_alloc_cmd {
	u32 op;
	u32 pad;
	u32 h_root;
	u32 h_parent;
	u32 h_new;
	u32 h_class;
	u64 p_alloc_params;
	u64 p_rights_requested;
	u32 params_size;
	u32 flags;
	u32 status;
	u32 pad2;
};

struct nv_rm_op_control_cmd {
	u32 op;
	u32 pad;
	u32 h_client;
	u32 h_object;
	u32 cmd;
	u32 flags;
	u64 params;
	u32 params_size;
	u32 status;
};

struct nv_rm_op_dup_cmd {
	u32 op;
	u32 pad;
	u32 h_client;
	u32 h_parent;
	u32 h_object;
	u32 h_client_src;
	u32 h_object_src;
	u32 flags;
	u32 status;
	u32 pad2;
};

/* Exact NV0073 parameter structs matching 580.178.04 control_table.rs. */
struct nv0073_get_num_heads_params {
	u32 sub_device_instance;
	u32 flags;
	u32 num_heads;
};

struct nv0073_get_supported_params {
	u32 sub_device_instance;
	u32 display_mask;
	u32 display_mask_ddc;
};

/* NV0073_CTRL_SYSTEM_GET_CONNECT_STATE_PARAMS (0x00730108, 16 bytes, REA nvRmGetConnectedDpys). */
struct nv0073_get_connect_state_params {
	u32 sub_device_instance;
	u32 flags;
	u32 display_mask;
	u32 retry_time_ms;
};

struct nv0073_specific_get_type_params {
	u32 sub_device_instance;
	u32 display_id;
	u32 display_type;
};

struct nv0073_specific_get_edid_v2_params {
	u32 sub_device_instance;
	u32 display_id;
	u32 buffer_size;
	u32 flags;
	u8  edid_buffer[NV_RS_KMS_EDID_MAX_BYTES];
};

/* NV0073_CTRL_SPECIFIC_GET_CONNECTOR_DATA_PARAMS (0x00730250, 72 bytes, REA nvRmAllocDisplays). */
struct nv0073_connector_entry {
	u32 index;
	u32 type;
	u32 location;
};

struct nv0073_specific_get_connector_data_params {
	u32 sub_device_instance;
	u32 display_id;
	u32 flags;
	u32 ddc_partners;
	u32 count;
	struct nv0073_connector_entry data[4];
	u32 platform;
};

struct nv0073_dfp_get_info_params {
	u32 sub_device_instance;
	u32 display_id;
	u32 flags;
	u32 flags2;
};

/* Valid 128-byte VESA EDID 1.4 block for virtual/headless display testing (1920x1080@60). */
static const u8 nv_rs_virtual_edid[128] = {
#include "virtual_edid.inc"
};

struct nv_rs_kms_mem_entry {
	struct list_head link;
	struct nv_rs_kms_memory mem;
	u64 export_token;
	u32 fb_slot;
	u8 scanout_vram_valid;
	u32 unconfirmed_ctxdma_handle;
	struct sg_table *sysmem_dma_sgt;
	struct device *sysmem_dma_dev;
	bool exported;
};

#define NV_SEMSURF_CMD_REF_MEMORY        0x00da0001U
#define NV_SEMSURF_CMD_REGISTER_WAITER   0x00da0003U
#define NV_SEMSURF_CMD_SET_VALUE         0x00da0004U
#define NV_SEMSURF_CMD_UNREGISTER_WAITER 0x00da0005U
#define NV_RM_STATUS_ALREADY_SIGNALLED   0x0000007bU

/* Exact NVOS10_EVENT_KERNEL_CALLBACK_EX layout read by nvidia_rs.ko's
 * read_kernel_callback_ex() (rmapi_memory.rs) and dispatched by ga10x_events.rs. */
struct nv_rs_rm_kernel_cb_ex {
	void (*func)(void *arg, void *data, u32 h_event, u32 data_val, u32 status);
	void *arg;
};

struct nv_rs_kms_semsurf_waiter {
	struct list_head link;
	struct nv_rs_kms_semsurf *ss;
	struct nv_rs_rm_kernel_cb_ex kcb;
	refcount_t refs;
	unsigned long id;
	u64 index;
	u64 wait_value;
	nv_rs_kms_semsurf_cb_t cb;
	void *ctx;
	bool armed;
	bool rm_backed;
};

static atomic_long_t nv_rs_kms_waiter_id_gen = ATOMIC_LONG_INIT(0);

struct nv_rs_kms_semsurf {
	spinlock_t lock;
	u64 *values;
	u64 count;
	u32 rm_client;
	u32 rm_semsurf_handle;
	u32 rm_sem_mem_handle;
	u32 rm_max_mem_handle;
	struct list_head waiters;
};

struct nv_rs_modeset_file;

struct nv_rs_vblank_waiter {
	struct list_head link;
	struct nv_rs_modeset_file *owner_file;
	u32 owner_device_handle;
	struct file *ev_filp;
	u64 arm_seq;
	bool is_hw;
};

/* Bitmask of pending per-head audio teardown controls retained across retries. */
#define NV_KMS_AUDIO_CLEANUP_ELD        (1U << 0)
#define NV_KMS_AUDIO_CLEANUP_MUTE       (1U << 1)
#define NV_KMS_AUDIO_CLEANUP_DP_DISABLE (1U << 2)

struct nv_rs_kms_head_state {
	struct nv_rs_kms_device *dev;
	u32 head;
	u8  active;
	atomic_t vblank_enabled;
	atomic_t hw_vblank_seen;
	u32 dpy_id;
	u32 vblank_seq;
	u32 flip_seq;
	u32 lut_seq;
	u32 cursor_surface_handle;
	s32 cursor_x;
	s32 cursor_y;
	s32 layer_x;
	s32 layer_y;
	int vblank_irq_slot;
	struct delayed_work vblank_work;
	struct list_head vblank_waiters;
	atomic_t vblank_waiters_count;
	atomic64_t hw_vblank_seq;
	spinlock_t vblank_work_lock;
	struct mutex vblank_deliver_lock;
	struct nv_rs_kms_mode_timings mode;
	/* Last programmed hardware display state so page flips skip full modeset/link training. */
	bool hw_active;
	u32  hw_dpy_id;
	u32  hw_sor;
	u32  hw_sor_proto;
	u64  hw_cursor_handle_id;
	u32  hw_cursor_w;
	u32  hw_fb_format;
	struct nv_rs_kms_mode_timings hw_mode;
	/* Per-head DP 1.4a DSC state (stored in head_state to keep kernel stack tiny). */
	bool hw_detach_pending;          /* Core disable timed out; force quiesce + full modeset */
	bool hw_disable_cleanup_pending; /* Core detach confirmed; retry DSC teardown + DPMS off only */
	u32  hw_pending_cleanup_dpy_mask;/* Attempted displays needing DSC teardown retry */
	bool hw_dsc_enabled;
	struct nv_rs_dp_dsc_plan hw_dsc_plan;
	struct nv_rs_dp_dsc_plan pending_dsc_plan;
	/* Per-head NVDisplay CRC32 DMA notifier (clc37dcrcnotif.h / nvkms-dma.c). */
	struct nv_rs_modeset_dma_buf crc_notifier_buf;
	u32 crc_notifier_ctxdma;
	bool crc_notifier_ready;
	/* Per-head HDMI/DP HDA audio ELD state (nvkms-hdmi.c). */
	bool hw_audio_active;
	u32  hw_audio_dpy_id;
	u32  hw_audio_conn_type;
	u8   hw_audio_eld[NV_RS_KMS_ELD_MAX_BYTES];
	u8   hw_audio_eld_len;
	u8   hw_audio_max_freq;
	u32  hw_audio_cleanup_mask;
	u32  hw_audio_cleanup_dpy_id;
	u32  hw_audio_cleanup_conn_type;
};

/* Unconfirmed display session resources and unquiesced DSC cleanup bits
 * retained when root RM FREE fails at final close, so neither channel DMA
 * buffers nor sink DSC teardown run until RM confirms teardown of h_client. */
struct nv_rs_kms_retained_session {
	struct list_head link;
	struct list_head retiring_link;
	bool retiring;
	u64 seq;
	u32 gpu_id;
	u32 h_client;
	u32 unquiesced_sink_mask;
	u32 unquiesced_fec_mask;
	u32 unquiesced_fec_ready_mask;
	u32 unquiesced_power_off_mask;
	struct nv_rs_modeset_dma_buf core_pb;
	struct nv_rs_modeset_dma_buf win_pb[NV_RS_KMS_MAX_HEADS];
	struct nv_rs_modeset_dma_buf crc_notifier_buf[NV_RS_KMS_MAX_HEADS];
	struct list_head retained_mem_list;
};

struct nv_rs_kms_device {
	struct list_head link;
	struct list_head closing_link;
	u32 refcount;
	u32 gpu_id;
	u32 h_client;
	bool rm_open;
	bool is_placeholder;
	bool rm_disp_ready;
	bool hw_channels_ready;
	/* The core channel object exists, whether or not its initialization
	 * batch completed.  Teardown must free it either way: leaving it to the
	 * client cascade is exactly what wedged the display engine. */
	bool core_ch_ready;
	bool has_physical_connectors;
	bool connector_probe_ok;
	bool dp_manual_enabled;
	bool dp_uhbr_capable;
	struct nv_rs_kms_gpu_caps caps;
	bool notify_ready;
	void __iomem *disp_bar0;
	/* BAR0 window over the NVDISP front end (0x610000..0x640000).  Diagnostic
	 * mapping: the FE registers show whether the raster and the push-buffer
	 * client are still armed when we hand the engine back.  The single write
	 * through it is the teardown stop of the FE push-buffer client, which has
	 * to run before the channels lose their instance memory. */
	void __iomem *disp_fe;
	struct nv_rs_modeset_dma_buf core_pb;
	u32 core_put;
	struct nv_rs_modeset_dma_buf win_pb[NV_RS_KMS_MAX_HEADS];
	u32 win_put[NV_RS_KMS_MAX_HEADS];
	bool win_ready[NV_RS_KMS_MAX_HEADS];
	bool cursor_ready[NV_RS_KMS_MAX_HEADS];
	u32 num_heads;
	u32 boot_display_mask;
	u32 dsc_teardown_sink_mask;      /* displayId bits needing DPCD 0x00160 = 0 */
	u32 dsc_teardown_fec_mask;       /* displayId bits needing DP_CONFIGURE_FEC(false) */
	u32 dsc_teardown_fec_ready_mask; /* displayId bits needing DPCD 0x00120 = 0 */
	u32 dsc_disconnected_mask;       /* displayId bits confirmed disconnected by probe */
	u32 dsc_pending_power_off_mask;  /* displayId bits needing DPMS off after DSC cleanup */
	u64 dsc_teardown_gen;            /* bumped under nv_rs_kms_lock on cleanup/reuse */
	struct mutex conn_probe_lock;    /* serializes RM GET_CONNECT_STATE sample + publish */
	struct nv_rs_kms_retained_session *session_retention;
	int hotplug_irq_slot;
	struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
	struct list_head mem_list;
	spinlock_t retained_mem_lock;
	struct list_head retained_mem_list;
	struct nv_rs_modeset_dma_buf notify_pb;
	u64 bar1_revoke_epoch;
	struct ida fb_slot_ida;
	struct mutex scanout_bind_lock;
	/* Serializes hardware head commits per GPU so a slow commit / Core wait
	 * on one GPU never blocks global nv_rs_kms_lock or other GPUs (#1650).
	 * Lock order: nv_rs_kms_open_lock -> dev->commit_lock -> nv_rs_kms_lock. */
	struct mutex commit_lock;
};

static DEFINE_MUTEX(nv_rs_kms_open_lock);
static DEFINE_MUTEX(nv_rs_kms_lock);
/*
 * Module-wide lock guarding Rust NVKMS global state tables (OwnershipTable,
 * SurfaceRegistry, PermissionTable, DeferredFifoRegistry, SwapGroupRegistry,
 * DisplayControlState).
 * Lock ordering: nv_rs_modeset_owner_lock -> f->lock -> nv_rs_kms_lock.
 * kms_close_device() is ALWAYS invoked with none of these locks held.
 */
static DEFINE_MUTEX(nv_rs_modeset_owner_lock);
/* Lock order: nv_rs_drm_lifecycle_rwsem (outer, probe/remove/suspend/resume) ->
 * nv_rs_drm_cbs_rwsem (inner, vblank/hotplug). Splitting lifecycle from vblank
 * prevents cancel_delayed_work_sync() in gpu_remove -> kms_close_device from
 * deadlocking against kms_vblank_work_fn() when kms_set_drm_callbacks(NULL) is
 * waiting for a write lock. */
static DECLARE_RWSEM(nv_rs_drm_lifecycle_rwsem);
static DECLARE_RWSEM(nv_rs_drm_cbs_rwsem);
static LIST_HEAD(nv_rs_kms_devices);
static DEFINE_SPINLOCK(nv_rs_kms_closing_lock);
static LIST_HEAD(nv_rs_kms_closing_devices);
static DECLARE_WAIT_QUEUE_HEAD(nv_rs_kms_close_wq);
#define NV_RS_KMS_MAX_RETAINED_DSC 32U
struct nv_rs_kms_retained_dsc_cleanup {
	bool active;
	u32 gpu_id;
	u32 sink_mask;
	u32 fec_mask;
	u32 fec_ready_mask;
	u32 power_off_mask;
};
static struct nv_rs_kms_retained_dsc_cleanup
	nv_rs_retained_dsc_cleanups[NV_RS_KMS_MAX_RETAINED_DSC];
static LIST_HEAD(nv_rs_retained_session_list);
static LIST_HEAD(nv_rs_kms_retiring_sessions);
static atomic64_t nv_rs_retire_seq_gen = ATOMIC64_INIT(0);
static atomic64_t nv_rs_kms_handle_gen = ATOMIC64_INIT(1);
static struct nv_rs_kms_drm_callbacks nv_rs_drm_cbs;
static bool nv_rs_drm_cbs_set;
static struct workqueue_struct *nv_rs_kms_wq;

static u32 kms_rm_control(u32 h_client, u32 h_object, u32 cmd, void *params, u32 size);
static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *dev, u32 sink_bits,
				    u32 fec_bits, u32 fec_ready_bits);
static u32 kms_dp_pending_dsc_mask_locked(const struct nv_rs_kms_device *dev);
static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *dev);
static bool kms_dp_teardown_dsc_gsp(struct nv_rs_kms_device *dev, u32 dpy_id);
static int kms_set_monitor_power_gsp(struct nv_rs_kms_device *dev, u32 dpy_id, bool on);
static bool kms_head_needs_quiesce(const struct nv_rs_kms_head_state *hs);
static bool kms_hw_detach_head_core(struct nv_rs_kms_device *dev, u32 head);
static void kms_audio_disable_head(struct nv_rs_kms_device *dev,
				   struct nv_rs_kms_head_state *hs,
				   bool pre_modeset);

/* ---- Low-level RM kernel op helpers ---- */

static u32 kms_rm_alloc_root(u32 *out_client)
{
	struct nv_rm_op_alloc_cmd cmd;

	memset(&cmd, 0, sizeof(cmd));
	cmd.op = NV_RM_OP_ALLOC;
	cmd.h_root = 0;
	cmd.h_parent = 0;
	cmd.h_new = 0;
	cmd.h_class = 0x0000U;
	cmd.p_alloc_params = 0;
	cmd.status = 0xffffU;
	nv_rs_modeset_op(NULL, &cmd);
	if (cmd.status == 0 && out_client)
		*out_client = cmd.h_new ? cmd.h_new : cmd.h_root;
	return cmd.status;
}

static u32 kms_rm_alloc_sized(u32 h_root, u32 h_parent, u32 h_new, u32 h_class,
			      void *params, u32 params_size)
{
	struct nv_rm_op_alloc_cmd cmd;

	memset(&cmd, 0, sizeof(cmd));
	cmd.op = NV_RM_OP_ALLOC;
	cmd.h_root = h_root;
	cmd.h_parent = h_parent;
	cmd.h_new = h_new;
	cmd.h_class = h_class;
	cmd.p_alloc_params = (u64)(uintptr_t)params;
	cmd.params_size = params_size;
	cmd.status = 0xffffU;
	nv_rs_modeset_op(NULL, &cmd);
	return cmd.status;
}

static u32 kms_rm_alloc(u32 h_root, u32 h_parent, u32 h_new, u32 h_class,
			void *params)
{
	return kms_rm_alloc_sized(h_root, h_parent, h_new, h_class, params, 0);
}

static u32 kms_rm_control(u32 h_client, u32 h_object, u32 ctrl_cmd,
			  void *params, u32 params_size)
{
	struct nv_rm_op_control_cmd cmd;

	memset(&cmd, 0, sizeof(cmd));
	cmd.op = NV_RM_OP_CONTROL;
	cmd.h_client = h_client;
	cmd.h_object = h_object;
	cmd.cmd = ctrl_cmd;
	cmd.params = (u64)(uintptr_t)params;
	cmd.params_size = params_size;
	cmd.status = 0xffffU;
	nv_rs_modeset_op(NULL, &cmd);
	return cmd.status;
}

static u32 kms_rm_free_status(u32 h_root, u32 h_parent, u32 h_old)
{
	struct nv_rs_rm_free_cmd cmd;

	memset(&cmd, 0, sizeof(cmd));
	cmd.op = NV_RS_RM_OP_FREE;
	cmd.h_root = h_root;
	cmd.h_parent = h_parent;
	cmd.h_old = h_old;
	/* The status word is the only evidence that the free ran: the kernel RM
	 * op returns without touching it when the node is not usable, and a zero
	 * would then read as a confirmed free.  A failure value makes an
	 * unreachable node indistinguishable from a refused free, which is what
	 * the teardown needs -- neither may hand a bound buffer back. */
	cmd.status = 0xffffU;
	nv_rs_modeset_op(NULL, &cmd);
	return cmd.status;
}

/* Returns a firmware-bound buffer to the allocator, or parks its descriptor in the core module when the
 * client free that would release the binding never went through. */
static void kms_dma_release(struct nv_rs_modeset_dma_buf *buf, u32 gpu_id,
			    u32 client_h, bool client_freed)
{
	if (!buf->os_handle)
		return;
	if (client_freed)
		nv_rs_modeset_dma_free(buf);
	else
		nv_rs_modeset_dma_park(buf, gpu_id, client_h);
}

static bool kms_rm_free_confirmed(u32 h_root, u32 h_parent, u32 h_old)
{
	u32 st = kms_rm_free_status(h_root, h_parent, h_old);

	/* 0 = NV_OK, 0x57 = NV_ERR_OBJECT_NOT_FOUND (object already absent). */
	return st == 0U || st == 0x57U;
}

static void kms_rm_free(u32 h_root, u32 h_parent, u32 h_old)
{
	(void)kms_rm_free_status(h_root, h_parent, h_old);
}

static u32 kms_rm_dup(u32 h_client, u32 h_parent, u32 h_object,
		      u32 h_client_src, u32 h_object_src, u32 flags)
{
	struct nv_rm_op_dup_cmd cmd;

	memset(&cmd, 0, sizeof(cmd));
	cmd.op = NV_RM_OP_DUP_OBJECT;
	cmd.h_client = h_client;
	cmd.h_parent = h_parent;
	cmd.h_object = h_object;
	cmd.h_client_src = h_client_src;
	cmd.h_object_src = h_object_src;
	cmd.flags = flags;
	cmd.status = 0xffffU;
	nv_rs_modeset_op(NULL, &cmd);
	return cmd.status;
}

static unsigned long kms_vblank_delay_jiffies(const struct nv_rs_kms_head_state *hs)
{
	u64 clock_hz, ticks;
	u32 htotal, vtotal, flags;

	if (!hs)
		return msecs_to_jiffies(16);
	htotal = READ_ONCE(hs->mode.htotal);
	vtotal = READ_ONCE(hs->mode.vtotal);
	clock_hz = (u64)READ_ONCE(hs->mode.pixel_clock_khz) * 1000;
	if (!htotal || !vtotal || !clock_hz)
		return msecs_to_jiffies(16);

	/* DRM supplies full-frame totals. An interlaced field takes half a
	 * frame and double-scan repeats each line. Round only in timer ticks. */
	flags = READ_ONCE(hs->mode.flags);
	ticks = (u64)htotal * vtotal * HZ;
	if (flags & DRM_MODE_FLAG_INTERLACE)
		clock_hz *= 2;
	if (flags & DRM_MODE_FLAG_DBLSCAN)
		ticks *= 2;
	return max_t(unsigned long, div64_u64(ticks + clock_hz / 2, clock_hz), 1UL);
}

static void nv_rs_modeset_signal_unicast_file(struct file *ev_filp);

static void kms_vblank_work_fn(struct work_struct *work)
{
	struct nv_rs_kms_head_state *hs =
		container_of(to_delayed_work(work), struct nv_rs_kms_head_state, vblank_work);
	struct nv_rs_kms_device *dev = hs->dev;
	LIST_HEAD(pending);
	struct nv_rs_vblank_waiter *w, *tmp;
	u64 cur_hw_seq;
	bool keep_running;
	bool need_virtual_rearm = false;

	if (!dev)
		return;

	/* Hold vblank_deliver_lock across detach + delivery so FREE_DEVICE can
	 * synchronize with already-detached waiters without cancelling other clients. */
	mutex_lock(&hs->vblank_deliver_lock);
	mutex_lock(&nv_rs_kms_lock);
	cur_hw_seq = (u64)atomic64_read(&hs->hw_vblank_seq);
	list_for_each_entry_safe(w, tmp, &hs->vblank_waiters, link) {
		/* On physical heads, deliver only waiters armed BEFORE the IRQ that
		 * incremented hw_vblank_seq; newer waiters stay queued for the next IRQ. */
		if (!w->is_hw || w->arm_seq < cur_hw_seq) {
			list_move_tail(&w->link, &pending);
			atomic_dec(&hs->vblank_waiters_count);
		}
	}
	keep_running = atomic_read(&hs->vblank_enabled) != 0;
	if (!dev->has_physical_connectors && atomic_read(&hs->vblank_waiters_count) > 0)
		need_virtual_rearm = true;
	if (!keep_running && list_empty(&pending)) {
		mutex_unlock(&nv_rs_kms_lock);
		mutex_unlock(&hs->vblank_deliver_lock);
		return;
	}
	hs->vblank_seq++;
	mutex_unlock(&nv_rs_kms_lock);

	list_for_each_entry_safe(w, tmp, &pending, link) {
		list_del(&w->link);
		if (w->ev_filp) {
			nv_rs_modeset_signal_unicast_file(w->ev_filp);
			fput(w->ev_filp);
		}
		kfree(w);
	}
	mutex_unlock(&hs->vblank_deliver_lock);

	if (keep_running) {
		down_read(&nv_rs_drm_cbs_rwsem);
		if (nv_rs_drm_cbs_set && nv_rs_drm_cbs.vblank)
			nv_rs_drm_cbs.vblank(dev->gpu_id, hs->head);
		up_read(&nv_rs_drm_cbs_rwsem);
	}

	if ((atomic_read(&hs->vblank_enabled) || need_virtual_rearm) && nv_rs_kms_wq) {
		unsigned long delay = kms_vblank_delay_jiffies(hs);

		/* Consume hw_vblank_seen on each work pass: while real HW vblank IRQs keep
		 * arriving, back off the synthetic timer to a watchdog interval; if HW IRQs
		 * stop and the watchdog expires, resume mode-rate cadence immediately. */
		if (!need_virtual_rearm && atomic_xchg(&hs->hw_vblank_seen, 0))
			delay = max_t(unsigned long, delay * 4UL, msecs_to_jiffies(100));
		queue_delayed_work(nv_rs_kms_wq, &hs->vblank_work, delay);
	}
}

static void kms_vblank_irq_trampoline(unsigned long user_data, u32 head)
{
	struct nv_rs_kms_device *dev = (struct nv_rs_kms_device *)user_data;

	if (!dev || head >= NV_RS_KMS_MAX_HEADS)
		return;
	atomic_set(&dev->heads[head].hw_vblank_seen, 1);
	atomic64_inc(&dev->heads[head].hw_vblank_seq);
	smp_mb__after_atomic();
	if ((atomic_read(&dev->heads[head].vblank_enabled) ||
	     atomic_read(&dev->heads[head].vblank_waiters_count) > 0) &&
	    nv_rs_kms_wq)
		mod_delayed_work(nv_rs_kms_wq, &dev->heads[head].vblank_work, 0);
}

static void nv_rs_modeset_broadcast_hotplug_event(u32 gpu_id, u32 dpy_mask);

static void kms_hotplug_irq_trampoline(unsigned long user_data, u32 dpy_mask)
{
	struct nv_rs_kms_device *dev = (struct nv_rs_kms_device *)user_data;

	if (!dev)
		return;
	nv_rs_modeset_broadcast_hotplug_event(dev->gpu_id, dpy_mask);
	down_read(&nv_rs_drm_cbs_rwsem);
	if (nv_rs_drm_cbs_set && nv_rs_drm_cbs.hotplug)
		nv_rs_drm_cbs.hotplug(dev->gpu_id, dpy_mask);
	up_read(&nv_rs_drm_cbs_rwsem);
}

/* ---- Callbacks from nvidia_rs.ko ---- */

static void nv_rs_ms_cb_probe(const struct nv_rs_modeset_gpu_info *info)
{
	if (!info)
		return;
	down_read(&nv_rs_drm_lifecycle_rwsem);
	if (nv_rs_drm_cbs_set && nv_rs_drm_cbs.gpu_probe)
		nv_rs_drm_cbs.gpu_probe(info->gpu_id);
	up_read(&nv_rs_drm_lifecycle_rwsem);
}

static void kms_revoke_bar1(u32 gpu_id, bool include_static);

static void nv_rs_ms_cb_remove(u32 gpu_id)
{
	down_read(&nv_rs_drm_lifecycle_rwsem);
	if (nv_rs_drm_cbs_set && nv_rs_drm_cbs.gpu_remove)
		nv_rs_drm_cbs.gpu_remove(gpu_id);
	up_read(&nv_rs_drm_lifecycle_rwsem);
	/* Revoke all static and dynamic BAR1 mappings (and synchronously drain active
	 * static BAR1 kernel vmap holders) BEFORE nv_rs_rmapi_gpu_remove() releases
	 * device-bound VRAM (#1525). */
	kms_revoke_bar1(gpu_id, true);
}

static void nv_rs_ms_cb_suspend(u32 gpu_id)
{
	down_read(&nv_rs_drm_lifecycle_rwsem);
	if (nv_rs_drm_cbs_set && nv_rs_drm_cbs.gpu_suspend)
		nv_rs_drm_cbs.gpu_suspend(gpu_id);
	up_read(&nv_rs_drm_lifecycle_rwsem);
}

static void nv_rs_ms_cb_resume(u32 gpu_id)
{
	down_read(&nv_rs_drm_lifecycle_rwsem);
	if (nv_rs_drm_cbs_set && nv_rs_drm_cbs.gpu_resume)
		nv_rs_drm_cbs.gpu_resume(gpu_id);
	up_read(&nv_rs_drm_lifecycle_rwsem);
}

static const struct nv_rs_modeset_callbacks nv_rs_ms_rm_callbacks = {
	.suspend = nv_rs_ms_cb_suspend,
	.resume  = nv_rs_ms_cb_resume,
	.remove  = nv_rs_ms_cb_remove,
	.probe   = nv_rs_ms_cb_probe,
};

/* ---- KAPI Implementation ---- */

static u32 kms_enumerate_gpus(u32 *gpu_ids, u32 max_gpus)
{
	struct nv_rs_modeset_gpu_info *infos;
	u32 count, i, out_n = 0;

	if (!gpu_ids || max_gpus == 0)
		return 0;
	infos = kcalloc(NV_RS_KMS_MAX_GPUS, sizeof(*infos), GFP_KERNEL);
	if (!infos)
		return 0;
	count = nv_rs_modeset_enumerate_gpus(infos);
	if (count > NV_RS_KMS_MAX_GPUS)
		count = NV_RS_KMS_MAX_GPUS;
	for (i = 0; i < count && out_n < max_gpus; i++)
		gpu_ids[out_n++] = infos[i].gpu_id;
	kfree(infos);
	return out_n;
}

static int kms_set_drm_callbacks(const struct nv_rs_kms_drm_callbacks *cb)
{
	/* Write-lock waits for any in-flight lifecycle (probe/remove/suspend/resume)
	 * callbacks first, then any in-flight hotplug/vblank callbacks before
	 * updating or clearing the table. */
	down_write(&nv_rs_drm_lifecycle_rwsem);
	down_write(&nv_rs_drm_cbs_rwsem);
	if (cb) {
		nv_rs_drm_cbs = *cb;
		nv_rs_drm_cbs_set = true;
	} else {
		memset(&nv_rs_drm_cbs, 0, sizeof(nv_rs_drm_cbs));
		nv_rs_drm_cbs_set = false;
	}
	up_write(&nv_rs_drm_cbs_rwsem);
	up_write(&nv_rs_drm_lifecycle_rwsem);
	if (!cb && nv_rs_kms_wq)
		flush_workqueue(nv_rs_kms_wq);
	return 0;
}

static int kms_find_device_instance_strict(u32 gpu_id, u32 *out_inst)
{
	struct nv_rs_modeset_gpu_info *infos;
	u32 count, i;
	int rc = -ENODEV;

	if (!out_inst)
		return -EINVAL;
	infos = kcalloc(NV_RS_KMS_MAX_GPUS, sizeof(*infos), GFP_KERNEL);
	if (!infos)
		return -ENOMEM;
	count = nv_rs_modeset_enumerate_gpus(infos);
	if (count > NV_RS_KMS_MAX_GPUS)
		count = NV_RS_KMS_MAX_GPUS;
	if (count == 0 && gpu_id == 0) {
		*out_inst = 0;
		rc = 0;
	} else {
		for (i = 0; i < count; i++) {
			if (infos[i].gpu_id == gpu_id) {
				*out_inst = i;
				rc = 0;
				break;
			}
		}
	}
	kfree(infos);
	return rc;
}

static u32 kms_find_device_instance(u32 gpu_id)
{
	u32 inst = 0;

	(void)kms_find_device_instance_strict(gpu_id, &inst);
	return inst;
}

static u32 kms_get_boot_displays(u32 h_client)
{
	struct {
		u32 sub_device_instance;
		u32 boot_display_mask;
	} params = { 0 };

	if (kms_rm_control(h_client, NV_KMS_H_DISP_COMMON,
			   NV0073_CMD_SYSTEM_GET_BOOT_DISPLAYS, &params, sizeof(params)) != 0)
		return 0;
	return params.boot_display_mask;
}

/* Push-buffer helpers, defined below; the display-session init programs the
 * core bounds block before any flip, so it needs them early. */
static bool nvdisp_pb_make_room(void __iomem *ch_ctrl,
				struct nv_rs_modeset_dma_buf *pb,
				u32 *put, u32 need_bytes);
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put,
			    u32 method, u32 data);
static void nvdisp_pb_kickoff(void __iomem *ch_ctrl, u32 put_byte_off);
static bool nvdisp_pb_wait_idle(void __iomem *ch_ctrl, u32 target_put);

/* The Core channel class decides how a surface reaches the hardware: C3..C7 take a ctxdma
 * handle, C97D+ (Blackwell) take a 64-bit surface address.  The host-side encoder makes the same
 * cut (CoreEncoder in src/nvidia/src/gpu/nvdisp_pushbuf.rs), so every class-dependent encoding in
 * this file asks this instead of open-coding the compare. */
static inline bool nvdisp_core_is_c9_plus(const struct nv_rs_kms_device *dev)
{
	return dev->caps.core_channel_class >= 0xc97dU;
}

static void kms_init_rm_display_session(struct nv_rs_kms_device *dev)
{
	u32 h_client = 0;
	u8 dev_params[56];
	u32 dev_inst = kms_find_device_instance(dev->gpu_id);
	u32 sub_params = 0;
	u32 disp_params = 0;
	u32 st, h, head_count;
	struct nv0073_get_num_heads_params heads_p;
	ktime_t t_start = ktime_get(), t_mark = t_start;

/* A second nvdriver load in the same boot spends four seconds somewhere
 * between this entry and the first window push: name the calls that eat it,
 * one line per stage, so the next run answers it from dmesg alone. */
#define KMS_MARK(label) do {							\
	ktime_t kms_now = ktime_get();						\
	pr_info("nvidia_rs_modeset: display session mark %s %lld ms (total %lld ms)\n", \
		(label), ktime_to_ms(ktime_sub(kms_now, t_mark)),		\
		ktime_to_ms(ktime_sub(kms_now, t_start)));			\
	t_mark = kms_now;							\
} while (0)

	/* One line at entry: without it a silent early return in this function is
	 * indistinguishable from "channels were never attempted" in dmesg, which
	 * is exactly the ambiguity the teardown A/B experiment ran into. */
	pr_info("nvidia_rs_modeset: display session init: gpu_id=%u dev_inst=%u core_class=0x%x win_class=0x%x display_present=%u disp_bar0=%u\n",
		dev->gpu_id, dev_inst, dev->caps.core_channel_class,
		dev->caps.window_channel_class, dev->caps.display_present,
		dev->disp_bar0 ? 1U : 0U);

	/* Root client (NV01_ROOT_CLIENT = 0x0000): capture RM-assigned client handle. */
	st = kms_rm_alloc_root(&h_client);
	if (st != 0 || h_client == 0)
		goto done;
	dev->h_client = h_client;
	KMS_MARK("root-client");

	/* Device (0x0080): bind to the exact device instance matching dev->gpu_id. */
	memset(dev_params, 0, sizeof(dev_params));
	memcpy(dev_params, &dev_inst, sizeof(dev_inst));
	st = kms_rm_alloc(h_client, h_client, NV_KMS_H_DEVICE, 0x0080U, dev_params);
	if (st != 0)
		goto done;

	/* Subdevice (0x2080). */
	st = kms_rm_alloc(h_client, NV_KMS_H_DEVICE, NV_KMS_H_SUBDEVICE,
			  0x2080U, &sub_params);
	if (st != 0)
		goto done;
	KMS_MARK("device+subdevice");

	/* NV04_DISPLAY_COMMON (0x0073) -> routed to GSP-RM on Turing-Blackwell. */
	st = kms_rm_alloc(h_client, NV_KMS_H_DEVICE, NV_KMS_H_DISP_COMMON,
			  0x0073U, NULL);
	if (st != 0)
		goto done;

	/* Arch NvDisplay object (e.g. 0xc570/0xc670/0xc770/0xc970/0xca70/0xcb70; 0-byte params). */
	if (dev->caps.disp_class != 0) {
		(void)disp_params;
		(void)kms_rm_alloc(h_client, NV_KMS_H_DEVICE, NV_KMS_H_NVDISPLAY,
				   dev->caps.disp_class, NULL);
	}
	if (dev->caps.sf_user_class != 0) {
		(void)kms_rm_alloc(h_client, NV_KMS_H_SUBDEVICE, NV_KMS_H_SF_USER,
				   dev->caps.sf_user_class, NULL);
	}
	KMS_MARK("display-class-objects");

	/* Query hardware head count via NV0073_CTRL_CMD_SYSTEM_GET_NUM_HEADS. */
	memset(&heads_p, 0, sizeof(heads_p));
	st = kms_rm_control(h_client, NV_KMS_H_DISP_COMMON,
			    NV0073_CMD_SYSTEM_GET_NUM_HEADS,
			    &heads_p, sizeof(heads_p));
	if (st == 0 && heads_p.num_heads > 0 && heads_p.num_heads <= NV_RS_KMS_MAX_HEADS)
		dev->num_heads = heads_p.num_heads;
	dev->boot_display_mask = kms_get_boot_displays(h_client);
	KMS_MARK("num-heads+boot-displays");

	head_count = dev->num_heads ? dev->num_heads : dev->caps.max_heads;
	if (head_count == 0 || head_count > NV_RS_KMS_MAX_HEADS)
		head_count = 1;

	/* Notifier ctxdma: nouveau corec57d_init() programs SET_CONTEXT_DMA_NOTIFIER
	 * first, before any window/head method; without it the engine rejects the
	 * channel's methods (Xid 56, runlist/chid = 0xffffffff).
	 * The notifier buffer keeps the VIDMEM class (0x0040), unlike the core and
	 * window push buffers below: the front end writes this buffer itself, and
	 * registering it as SYSMEM (0x003e) halved flip event delivery on TU106
	 * (30 fps instead of 59 fps at 1080p60). */
	if (dev->caps.display_present &&
	    nv_rs_modeset_dma_alloc(dev->gpu_id, NVDISP_NOTIFIER_SIZE, &dev->notify_pb) == 0 &&
	    nv_rs_modeset_gsp_register_mem(dev->gpu_id, h_client, NV_KMS_H_DEVICE,
					   NV_KMS_H_SYNC_PB_MEM, 0x0040U,
					   dev->notify_pb.dma_addr, dev->notify_pb.size,
					   0, 0) == 0 &&
	    nv_rs_modeset_gsp_alloc_ctxdma(dev->gpu_id, h_client, NV_KMS_H_DEVICE,
					   NV_KMS_H_SUBDEVICE, NV_KMS_H_SYNC_PB_CTX,
					   NV_KMS_H_SYNC_PB_MEM, 0, 0,
					   dev->notify_pb.size - 1) == 0)
		dev->notify_ready = true;
	else if (dev->caps.display_present)
		pr_warn("nvidia_rs_modeset: display notifier ctxdma setup failed\n");
	KMS_MARK("notifier-ctxdma");

	/* Allocate DMA-coherent Core + per-head Window & CursorImm channels on display GPUs. */
	if (dev->caps.display_present && dev->caps.core_channel_class != 0 &&
	    dev->caps.window_channel_class != 0 &&
	    nv_rs_modeset_dma_alloc(dev->gpu_id, NVDISP_PB_RING_BYTES, &dev->core_pb) == 0) {
		struct nvdisp_dma_ch_alloc_params ch_p;
		struct nvdisp_pio_ch_alloc_params cur_p;
		bool core_init_ok = false;

		if (nv_rs_modeset_gsp_register_mem(dev->gpu_id, h_client, NV_KMS_H_DEVICE,
						   NV_KMS_H_CORE_PB_MEM, 0x003eU,
						   dev->core_pb.dma_addr, dev->core_pb.size,
						   0, 0) == 0 &&
		    nv_rs_modeset_gsp_alloc_ctxdma(dev->gpu_id, h_client, NV_KMS_H_DEVICE,
						   NV_KMS_H_SUBDEVICE, NV_KMS_H_CORE_PB_CTX,
						   NV_KMS_H_CORE_PB_MEM, 0, 0,
						   dev->core_pb.size - 1) == 0) {
			memset(&ch_p, 0, sizeof(ch_p));
			ch_p.channel_instance = 0;
			ch_p.h_object_buffer = NV_KMS_H_CORE_PB_CTX;
			ch_p.p_control = dev->core_pb.dma_addr;
			st = kms_rm_alloc_sized(h_client, NV_KMS_H_NVDISPLAY, NV_KMS_H_CORE_CH,
						dev->caps.core_channel_class,
						&ch_p, sizeof(ch_p));
			KMS_MARK("core-channel-alloc");
			if (st == 0) {
				dev->core_ch_ready = true;
				/* Program the core window bounds the engine needs before
				 * any window channel runs (nouveau corec57d_init()).
				 * The batch is one notifier packet plus three packets per
				 * window for all eight windows: 25 * 8 = 200 bytes.
				 * C9+ splits the notifier address over two methods instead
				 * of one ctxdma packet; the 200-byte reservation covers the
				 * extra word. */
				if (dev->notify_ready && dev->disp_bar0 &&
				    nvdisp_pb_make_room(dev->disp_bar0, &dev->core_pb,
							&dev->core_put, 200U)) {
					u32 b;
					bool notifier_ok = true;

					if (!nvdisp_core_is_c9_plus(dev)) {
						u32 bind_st = nv_rs_modeset_gsp_bind_ctxdma(
							dev->gpu_id, h_client,
							NV_KMS_H_CORE_CH,
							NV_KMS_H_SYNC_PB_CTX);

						if (bind_st == 0) {
							nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
									NVDISP_CORE_SET_CONTEXT_DMA_NOTIFIER,
									NV_KMS_H_SYNC_PB_CTX);
						} else {
							pr_warn("nvidia_rs_modeset: failed to bind core notifier ctxdma (rc=0x%x)\n",
								bind_st);
							notifier_ok = false;
						}
					} else {
						u64 addr = dev->notify_pb.dma_addr;

						nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
								NVDISP_CORE_SET_NOTIFIER_ADDR_HI,
								(u32)(addr >> 32));
						nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
								NVDISP_CORE_SET_NOTIFIER_ADDR_LO,
								((u32)addr & ~0xfU) |
								NVDISP_C9_ADDR_APERTURE_SYSMEM_COH |
								NVDISP_C9_ADDR_VALID);
					}
					if (notifier_ok) {
						for (b = 0; b < 8U; b++) {
							nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
									NVDISP_CORE_WIN_SET_CTRL_BASE + NVDISP_CORE_WIN_FMT_BOUNDS_OFF + b * 0x80U,
									0x0000000fU);
							nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
									NVDISP_CORE_WIN_SET_CTRL_BASE + NVDISP_CORE_WIN_ROTATED_FMT_BOUNDS_OFF + b * 0x80U,
									0x00000000U);
							nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
									NVDISP_CORE_WIN_SET_CTRL_BASE + NVDISP_CORE_WIN_USAGE_BOUNDS_OFF + b * 0x80U,
									0x00117fffU);
						}
						nvdisp_pb_kickoff(dev->disp_bar0, dev->core_put);
						core_init_ok = nvdisp_pb_wait_idle(dev->disp_bar0,
										  dev->core_put);
					}
				}
				if (!core_init_ok)
					pr_warn("nvidia_rs_modeset: core channel init did not complete\n");
				for (h = 0; h < head_count; h++) {
					u32 h_pb_mem = NV_KMS_H_WIN_PB_MEM_BASE + h;
					u32 h_pb_ctx = NV_KMS_H_WIN_PB_CTX_BASE + h;

					if (nv_rs_modeset_dma_alloc(dev->gpu_id,
								    NVDISP_PB_RING_BYTES,
								    &dev->win_pb[h]) != 0)
						continue;
					if (nv_rs_modeset_gsp_register_mem(
						    dev->gpu_id, h_client, NV_KMS_H_DEVICE,
						    h_pb_mem, 0x003eU,
						    dev->win_pb[h].dma_addr,
						    dev->win_pb[h].size, 0, 0) != 0)
						continue;
					if (nv_rs_modeset_gsp_alloc_ctxdma(
						    dev->gpu_id, h_client, NV_KMS_H_DEVICE,
						    NV_KMS_H_SUBDEVICE, h_pb_ctx,
						    h_pb_mem, 0, 0,
						    dev->win_pb[h].size - 1) != 0)
						continue;
					memset(&ch_p, 0, sizeof(ch_p));
					ch_p.channel_instance = h;
					ch_p.h_object_buffer = h_pb_ctx;
					/* Window channel pushbuffer base: without it the
					 * channel never runs, GET stays 0xffffffff and every
					 * flip fails with -EBUSY in nvdisp_pb_make_room(). */
					ch_p.p_control = dev->win_pb[h].dma_addr;
					if (kms_rm_alloc_sized(h_client, NV_KMS_H_NVDISPLAY,
							       NV_KMS_H_WIN_CH_BASE + h,
							       dev->caps.window_channel_class,
							       &ch_p,
							       sizeof(ch_p)) == 0) {
						void __iomem *wc;

						dev->win_ready[h] = true;
						KMS_MARK("win-channel-alloc");
						/* The window channel may inherit a non-zero GET
						 * from the previous owner of the physical
						 * channel (stock driver).  Align the software
						 * PUT with it, otherwise the first flips land
						 * behind GET and make_room() starves
						 * (GET=0x138 vs PUT=240).  Virtual/headless
						 * devices have no BAR0 window area at all. */
						if (!dev->disp_bar0)
							goto win_crc_notifier;
						wc = dev->disp_bar0 + 0x10000U +
						     h * NV_UDISP_CHANNEL_STRIDE;
						{
							u32 get = readl(wc + 0x004U);

							pr_info("nvidia_rs_modeset: win ch %u initial GET=0x%08x\n",
								h, get);
							if (get != 0xffffffffU &&
							    get < NVDISP_PB_PUT_LIMIT) {
								dev->win_put[h] = get;
							} else if (get != 0xffffffffU) {
								/* GET sits at/past the wrap limit:
								 * wrap before the first flip writes
								 * from 0. */
								dev->win_put[h] = 0;
								nvdisp_pb_kickoff(wc, 0);
							}
						}
win_crc_notifier:
						/* Allocate & bind per-head CRC32 DMA notifier (clc37dcrcnotif.h). */
						if (nv_rs_modeset_dma_alloc(
							    dev->gpu_id, PAGE_SIZE,
							    &dev->heads[h].crc_notifier_buf) == 0) {
							u32 h_crc_mem = NV_KMS_H_CRC_MEM_BASE + h;
							u32 h_crc_ctx = NV_KMS_H_CRC_CTX_BASE + h;

							memset(dev->heads[h].crc_notifier_buf.cpu_va,
							       0, PAGE_SIZE);
							if (nv_rs_modeset_gsp_register_mem(
								    dev->gpu_id, h_client,
								    NV_KMS_H_DEVICE, h_crc_mem,
								    0x003eU,
								    dev->heads[h].crc_notifier_buf.dma_addr,
								    dev->heads[h].crc_notifier_buf.size,
								    0, 0) == 0 &&
							    nv_rs_modeset_gsp_alloc_ctxdma(
								    dev->gpu_id, h_client,
								    NV_KMS_H_DEVICE,
								    NV_KMS_H_SUBDEVICE, h_crc_ctx,
								    h_crc_mem, 0, 0,
								    dev->heads[h].crc_notifier_buf.size - 1) == 0 &&
							    nv_rs_modeset_gsp_bind_ctxdma(
								    dev->gpu_id, h_client,
								    NV_KMS_H_CORE_CH,
								    h_crc_ctx) == 0) {
								dev->heads[h].crc_notifier_ctxdma =
									h_crc_ctx;
								dev->heads[h].crc_notifier_ready =
									true;
							} else {
								nv_rs_modeset_dma_free(
									&dev->heads[h].crc_notifier_buf);
							}
						}
					}
					if (dev->caps.cursor_channel_class != 0) {
						memset(&cur_p, 0, sizeof(cur_p));
						cur_p.channel_instance = h;
						if (kms_rm_alloc(h_client, NV_KMS_H_NVDISPLAY,
								 NV_KMS_H_CURSOR_CH_BASE + h,
								 dev->caps.cursor_channel_class,
								 &cur_p) == 0)
							dev->cursor_ready[h] = true;
					}
				}
				/* Hardware channel readiness means the core engine
				 * completed its setup; the windows are useless without
				 * it.  win_ready[] stays set so teardown still frees
				 * every object that was allocated. */
				dev->hw_channels_ready = core_init_ok;
			} else {
				pr_warn("nvidia_rs_modeset: core channel alloc failed rc=0x%x\n", st);
			}
		} else {
			pr_warn("nvidia_rs_modeset: core push buffer setup (register_mem/alloc_ctxdma) failed\n");
		}
	} else if (dev->caps.display_present && dev->caps.core_channel_class != 0 &&
		   dev->caps.window_channel_class != 0) {
		pr_warn("nvidia_rs_modeset: core push buffer DMA alloc failed\n");
	}

	for (h = 0; h < head_count; h++) {
		if (!dev->win_ready[h])
			pr_warn("nvidia_rs_modeset: win ch %u not allocated\n", h);
	}

	dev->rm_disp_ready = true;

done:
	pr_info("nvidia_rs_modeset: display session init done: h_client=0x%x notify=%u core=%u win=%u%u%u%u rc=0x%x\n",
		dev->h_client, dev->notify_ready, dev->hw_channels_ready,
		dev->win_ready[0] ? 1U : 0U, dev->win_ready[1] ? 1U : 0U,
		dev->win_ready[2] ? 1U : 0U, dev->win_ready[3] ? 1U : 0U, st);
	KMS_MARK("done");
#undef KMS_MARK
}

static struct nv_rs_kms_device *kms_dev_get(struct nv_rs_kms_device *dev)
{
	if (!dev)
		return NULL;
	mutex_lock(&nv_rs_kms_lock);
	if (dev->refcount == 0) {
		mutex_unlock(&nv_rs_kms_lock);
		return NULL;
	}
	dev->refcount++;
	mutex_unlock(&nv_rs_kms_lock);
	return dev;
}

static void kms_cancel_vblank_waiters(struct nv_rs_kms_device *dev,
				      struct nv_rs_modeset_file *owner_file,
				      u32 owner_device_handle, bool all)
{
	LIST_HEAD(dropped);
	struct nv_rs_vblank_waiter *w, *tmp;
	int i;

	if (!dev)
		return;
	mutex_lock(&nv_rs_kms_lock);
	for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
		list_for_each_entry_safe(w, tmp, &dev->heads[i].vblank_waiters, link) {
			if (all ||
			    (w->owner_file == owner_file &&
			     (owner_device_handle == 0 ||
			      w->owner_device_handle == owner_device_handle))) {
				list_move_tail(&w->link, &dropped);
				atomic_dec(&dev->heads[i].vblank_waiters_count);
			}
		}
	}
	mutex_unlock(&nv_rs_kms_lock);

	list_for_each_entry_safe(w, tmp, &dropped, link) {
		list_del(&w->link);
		if (w->ev_filp)
			fput(w->ev_filp);
		kfree(w);
	}

	/* Wait for any in-flight worker delivery pass that already detached a waiter
	 * for this device handle before FREE_DEVICE returns (without disturbing other
	 * clients' queued waiters). */
	for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
		mutex_lock(&dev->heads[i].vblank_deliver_lock);
		mutex_unlock(&dev->heads[i].vblank_deliver_lock);
	}
}

/* Map the NvDisplay user area (0x680000..0x6e0000: Core, Window, WindowImm,
 * CursorImm).  kms_init_rm_display_session() programs the core channel and
 * aligns the window push-buffer PUT against the inherited GET, so the mapping
 * must exist before that call -- upstream maps it later only because its
 * display session never touches disp_bar0. */
static void kms_map_disp_bar0(struct nv_rs_kms_device *dev)
{
	if (!dev->caps.display_present || dev->caps.bar0_phys == 0 ||
	    dev->caps.bar0_size < (NV_UDISP_NVDISP_CORE_BASE + 0x60000ULL))
		return;
	/* Guard each mapping by its own pointer: a retry after only one of the
	 * two ioremaps failed must not throw away the mapping that worked. */
	if (!dev->disp_bar0)
		dev->disp_bar0 = ioremap(dev->caps.bar0_phys + NV_UDISP_NVDISP_CORE_BASE,
					 0x60000UL);
	if (!dev->disp_fe)
		dev->disp_fe = ioremap(dev->caps.bar0_phys + 0x600000ULL, 0x40000UL);
}

static void kms_dp_retain_masks_locked(u32 gpu_id, u32 sink, u32 fec,
				       u32 fec_ready, u32 power_off)
{
	struct nv_rs_kms_retained_dsc_cleanup *dst = NULL;
	struct nv_rs_kms_device *live;
	u32 i;

	if ((sink | fec | fec_ready | power_off) == 0U)
		return;
	/* If a live device for this GPU already holds an active RM client,
	 * deliver newly-retired masks directly so it never misses them. */
	list_for_each_entry(live, &nv_rs_kms_devices, link) {
		if (live->gpu_id == gpu_id && live->refcount > 0 && live->h_client != 0U) {
			live->dsc_teardown_sink_mask |= sink;
			live->dsc_teardown_fec_mask |= fec;
			live->dsc_teardown_fec_ready_mask |= fec_ready;
			live->dsc_pending_power_off_mask |= power_off;
			if (power_off != 0U)
				live->heads[0].hw_pending_cleanup_dpy_mask |= power_off;
			live->dsc_teardown_gen++;
			return;
		}
	}
	for (i = 0; i < NV_RS_KMS_MAX_RETAINED_DSC; i++) {
		if (nv_rs_retained_dsc_cleanups[i].active &&
		    nv_rs_retained_dsc_cleanups[i].gpu_id == gpu_id) {
			dst = &nv_rs_retained_dsc_cleanups[i];
			break;
		}
		if (!nv_rs_retained_dsc_cleanups[i].active && !dst)
			dst = &nv_rs_retained_dsc_cleanups[i];
	}
	if (dst) {
		dst->active = true;
		dst->gpu_id = gpu_id;
		dst->sink_mask |= sink;
		dst->fec_mask |= fec;
		dst->fec_ready_mask |= fec_ready;
		dst->power_off_mask |= power_off;
	}
}

static void kms_dp_retain_pending_cleanups(struct nv_rs_kms_device *dev,
					   u32 exclude_mask)
{
	u32 sink, fec, fec_ready, power_off;

	if (!dev)
		return;
	mutex_lock(&nv_rs_kms_lock);
	sink = dev->dsc_teardown_sink_mask & ~exclude_mask;
	fec = dev->dsc_teardown_fec_mask & ~exclude_mask;
	fec_ready = dev->dsc_teardown_fec_ready_mask & ~exclude_mask;
	power_off = dev->dsc_pending_power_off_mask & ~exclude_mask;
	kms_dp_retain_masks_locked(dev->gpu_id, sink, fec, fec_ready, power_off);
	dev->dsc_teardown_sink_mask &= exclude_mask;
	dev->dsc_teardown_fec_mask &= exclude_mask;
	dev->dsc_teardown_fec_ready_mask &= exclude_mask;
	dev->dsc_pending_power_off_mask &= exclude_mask;
	mutex_unlock(&nv_rs_kms_lock);
}

/* The client is gone: either the firmware confirmed its free or the teardown of its GPU confirmed
 * the firmware stopped.  The record can go, but the sink-side work it still holds cannot: a stopped
 * firmware proves nothing about whether the monitor was told to disable DSC or FEC, or to power
 * off, so those masks move to the retained-DSC table where the next device on this GPU adopts them
 * and retries the link work.  The caller has already marked the record retiring and linked it into
 * the retiring list, so a concurrent open cannot pick the same record. */
static void kms_release_retained_mem_list(struct list_head *list);

static void kms_retained_session_release(struct nv_rs_kms_retained_session *s)
{
	unsigned long flags;
	int i;

	mutex_lock(&nv_rs_kms_lock);
	spin_lock_irqsave(&nv_rs_kms_closing_lock, flags);
	list_del_init(&s->retiring_link);
	spin_unlock_irqrestore(&nv_rs_kms_closing_lock, flags);
	list_del_init(&s->link);
	kms_dp_retain_masks_locked(s->gpu_id, s->unquiesced_sink_mask,
				   s->unquiesced_fec_mask,
				   s->unquiesced_fec_ready_mask,
				   s->unquiesced_power_off_mask);
	mutex_unlock(&nv_rs_kms_lock);
	if (s->core_pb.os_handle)
		nv_rs_modeset_dma_free(&s->core_pb);
	for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
		if (s->crc_notifier_buf[i].os_handle)
			nv_rs_modeset_dma_free(&s->crc_notifier_buf[i]);
		if (s->win_pb[i].os_handle)
			nv_rs_modeset_dma_free(&s->win_pb[i]);
	}
	kms_release_retained_mem_list(&s->retained_mem_list);
	/* One free covers the whole client, so any buffer the core module still holds
	 * for it is free too: a second free of the same handle would only come back
	 * invalid and leave those buffers parked. */
	nv_rs_modeset_dma_release_client(s->gpu_id, s->h_client);
	kfree(s);
}

/* Releases the retained records of a GPU whose teardown confirmed that the firmware stopped.  The
 * verdict means the handles of that generation are dead, so freeing one of them can only answer
 * INVALID_OBJECT_HANDLE; a record that keeps such a handle would answer -EBUSY to every reopen,
 * because local retirement gives a record up only on a confirmed free.
 *
 * The caller must hold nv_rs_kms_open_lock, and that is what binds the verdict to these records: a
 * session is created and closed only under that mutex, and the reclaimer that consumes the verdict
 * runs inside the open it belongs to, also under it.  With the mutex held no successor session can
 * start, close, or consume the verdict, so every record this scan sees predates the verdict that is
 * about to release it.
 *
 * Returns false when a record of this GPU was left behind because another caller is retiring it.
 * The caller then has to wait and scan again: a record can hold buffers without holding any sink
 * mask, so the -EBUSY gate would not see it, the open would go on to spend the verdict in the
 * reclaimer, and the stopped path would never release that record again.  Reading the verdict without the mutex, as the first version did, let a
 * second opener retire the old records, consume the verdict itself, open, close and publish a fresh
 * record while the first opener was paused -- and that fresh record was then released with DMA
 * buffers its own firmware still owned. */
static bool kms_release_stopped_retained_sessions(u32 gpu_id)
{
	if (gpu_id == 0U || !nv_rs_modeset_dma_gpu_stop_confirmed(gpu_id))
		return true;

	for (;;) {
		struct nv_rs_kms_retained_session *s, *victim = NULL;
		unsigned long flags;

		mutex_lock(&nv_rs_kms_lock);
		list_for_each_entry(s, &nv_rs_retained_session_list, link) {
			/* A retry on the lockless path may already be freeing this record; it
			 * holds no open lock, so the scan has to skip it instead of linking
			 * retiring_link a second time.  The skip is reported to the caller,
			 * which waits for that retry and scans again before the verdict can be
			 * spent. */
			if (s->gpu_id == gpu_id && !s->retiring) {
				victim = s;
				break;
			}
		}
		if (victim) {
			victim->retiring = true;
			spin_lock_irqsave(&nv_rs_kms_closing_lock, flags);
			list_add_tail(&victim->retiring_link,
				      &nv_rs_kms_retiring_sessions);
			spin_unlock_irqrestore(&nv_rs_kms_closing_lock, flags);
		}
		mutex_unlock(&nv_rs_kms_lock);
		if (!victim) {
			/* Nothing selectable, but a record of this GPU may still exist under
			 * another caller's retirement.  Report that instead of claiming the set
			 * is settled: the caller must not let the reclaimer spend the verdict
			 * while such a record can come back into the scan. */
			mutex_lock(&nv_rs_kms_lock);
			list_for_each_entry(s, &nv_rs_retained_session_list, link) {
				if (s->gpu_id == gpu_id && s->retiring) {
					mutex_unlock(&nv_rs_kms_lock);
					return false;
				}
			}
			mutex_unlock(&nv_rs_kms_lock);
			return true;
		}
		pr_info("nvidia_rs_modeset: gpu %u firmware confirmed stopped, releasing retained client 0x%x without an RM free\n",
			gpu_id, victim->h_client);
		kms_retained_session_release(victim);
		wake_up_all(&nv_rs_kms_close_wq);
	}
}

static void kms_retire_retained_sessions(u32 gpu_id, bool filter_gpu)
{
	u64 cursor_seq = 0ULL;
	u64 limit_seq = 0ULL;
	bool have_limit = false;

	for (;;) {
		struct nv_rs_kms_retained_session *s, *target = NULL;
		u64 target_seq = U64_MAX;
		u32 h_client = 0U, st;

		mutex_lock(&nv_rs_kms_lock);
		if (!have_limit) {
			list_for_each_entry(s, &nv_rs_retained_session_list, link) {
				if (s->seq == 0ULL)
					s->seq = (u64)atomic64_inc_return(&nv_rs_retire_seq_gen);
				if (s->seq > limit_seq)
					limit_seq = s->seq;
			}
			have_limit = true;
		}
		list_for_each_entry(s, &nv_rs_retained_session_list, link) {
			if (s->seq == 0ULL)
				s->seq = (u64)atomic64_inc_return(&nv_rs_retire_seq_gen);
			if (filter_gpu && s->gpu_id != gpu_id)
				continue;
			if (s->retiring || s->seq <= cursor_seq || s->seq > limit_seq)
				continue;
			if (s->seq < target_seq) {
				target = s;
				target_seq = s->seq;
			}
		}
		if (target) {
			unsigned long flags;

			target->retiring = true;
			spin_lock_irqsave(&nv_rs_kms_closing_lock, flags);
			list_add_tail(&target->retiring_link, &nv_rs_kms_retiring_sessions);
			spin_unlock_irqrestore(&nv_rs_kms_closing_lock, flags);
			cursor_seq = target_seq;
			h_client = target->h_client;
		}
		mutex_unlock(&nv_rs_kms_lock);
		if (!target)
			break;

		st = kms_rm_free_status(h_client, 0, h_client);
		if (st == 0U || st == 0x57U /* NV_ERR_OBJECT_NOT_FOUND */) {
			kms_retained_session_release(target);
		} else {
			unsigned long flags;

			mutex_lock(&nv_rs_kms_lock);
			spin_lock_irqsave(&nv_rs_kms_closing_lock, flags);
			list_del_init(&target->retiring_link);
			spin_unlock_irqrestore(&nv_rs_kms_closing_lock, flags);
			target->retiring = false;
			mutex_unlock(&nv_rs_kms_lock);
		}
		wake_up_all(&nv_rs_kms_close_wq);
	}
}

static bool kms_has_retiring_session_locked(u32 gpu_id)
{
	struct nv_rs_kms_retained_session *s;

	list_for_each_entry(s, &nv_rs_retained_session_list, link) {
		if (s->gpu_id == gpu_id && s->retiring)
			return true;
	}
	return false;
}

static bool kms_has_retiring_session(u32 gpu_id)
{
	struct nv_rs_kms_retained_session *s;
	unsigned long flags;
	bool found = false;

	spin_lock_irqsave(&nv_rs_kms_closing_lock, flags);
	list_for_each_entry(s, &nv_rs_kms_retiring_sessions, retiring_link) {
		if (s->gpu_id == gpu_id) {
			found = true;
			break;
		}
	}
	spin_unlock_irqrestore(&nv_rs_kms_closing_lock, flags);
	return found;
}

static bool kms_has_unquiesced_retained_session_locked(u32 gpu_id)
{
	struct nv_rs_kms_retained_session *s;

	list_for_each_entry(s, &nv_rs_retained_session_list, link) {
		if (s->gpu_id == gpu_id &&
		    (s->unquiesced_sink_mask | s->unquiesced_fec_mask |
		     s->unquiesced_fec_ready_mask | s->unquiesced_power_off_mask) != 0U)
			return true;
	}
	return false;
}

static void kms_dp_adopt_retained_cleanups_locked(struct nv_rs_kms_device *dev)
{
	u32 i;

	if (!dev)
		return;
	for (i = 0; i < NV_RS_KMS_MAX_RETAINED_DSC; i++) {
		struct nv_rs_kms_retained_dsc_cleanup *r =
			&nv_rs_retained_dsc_cleanups[i];

		if (!r->active || r->gpu_id != dev->gpu_id)
			continue;
		dev->dsc_teardown_sink_mask |= r->sink_mask;
		dev->dsc_teardown_fec_mask |= r->fec_mask;
		dev->dsc_teardown_fec_ready_mask |= r->fec_ready_mask;
		dev->dsc_pending_power_off_mask |= r->power_off_mask;
		if (r->power_off_mask != 0U)
			dev->heads[0].hw_pending_cleanup_dpy_mask |= r->power_off_mask;
		if ((r->sink_mask | r->fec_mask | r->fec_ready_mask | r->power_off_mask) != 0U)
			dev->dsc_teardown_gen++;
		memset(r, 0, sizeof(*r));
	}
}

static void kms_dp_cancel_pending_power_off_locked(struct nv_rs_kms_device *dev,
						   u32 dpy_id)
{
	u32 hi;

	if (!dev || dpy_id == 0U)
		return;
	dev->dsc_pending_power_off_mask &= ~dpy_id;
	if ((kms_dp_pending_dsc_mask_locked(dev) & dpy_id) == 0U) {
		for (hi = 0; hi < NV_RS_KMS_MAX_HEADS; hi++)
			dev->heads[hi].hw_pending_cleanup_dpy_mask &= ~dpy_id;
	}
}

static bool kms_has_closing_device(u32 gpu_id)
{
	struct nv_rs_kms_device *cdev;
	unsigned long flags;
	bool found = false;

	spin_lock_irqsave(&nv_rs_kms_closing_lock, flags);
	list_for_each_entry(cdev, &nv_rs_kms_closing_devices, closing_link) {
		if (cdev->gpu_id == gpu_id) {
			found = true;
			break;
		}
	}
	spin_unlock_irqrestore(&nv_rs_kms_closing_lock, flags);
	return found;
}

static int kms_open_device(u32 gpu_id, struct nv_rs_kms_device **out_dev)
{
	struct nv_rs_kms_device *dev, *existing;
	struct nv_rs_kms_gpu_caps probe_caps;
	bool gpu_bound;
	bool settled;
	int i, rc;

	if (!out_dev)
		return -EINVAL;

	/* Probe outside nv_rs_kms_lock (queries nvidia_rs under nv_rs_rmapi_lock)
	 * so a GPU bound after a placeholder was opened never reuses the placeholder
	 * (#1674). */
	gpu_bound = (gpu_id != 0 &&
		     nv_rs_modeset_query_gpu_caps(gpu_id, &probe_caps) == 0);

	/* Fast path for an already-live device runs without nv_rs_kms_open_lock
	 * so opens on an active GPU never block behind another GPU's RM init or
	 * retained-session retirement. First-open retries ONLY this GPU's retained
	 * sessions outside nv_rs_kms_open_lock and refuses to publish a new device
	 * while an unretired session still holds unquiesced DSC/power-off work. */
	for (;;) {
		mutex_lock(&nv_rs_kms_lock);
		list_for_each_entry(existing, &nv_rs_kms_devices, link) {
			if (existing->gpu_id == gpu_id && existing->refcount > 0 &&
			    !(gpu_bound && existing->is_placeholder)) {
				if (existing->h_client != 0U)
					kms_dp_adopt_retained_cleanups_locked(existing);
				existing->refcount++;
				mutex_unlock(&nv_rs_kms_lock);
				*out_dev = existing;
				return 0;
			}
		}
		mutex_unlock(&nv_rs_kms_lock);

		kms_retire_retained_sessions(gpu_id, true);
		if (kms_has_closing_device(gpu_id) || kms_has_retiring_session(gpu_id)) {
			wait_event(nv_rs_kms_close_wq,
				   !kms_has_closing_device(gpu_id) &&
				   !kms_has_retiring_session(gpu_id));
			continue;
		}

		mutex_lock(&nv_rs_kms_open_lock);
		settled = kms_release_stopped_retained_sessions(gpu_id);
		mutex_lock(&nv_rs_kms_lock);
		list_for_each_entry(existing, &nv_rs_kms_devices, link) {
			if (existing->gpu_id == gpu_id && existing->refcount > 0 &&
			    !(gpu_bound && existing->is_placeholder)) {
				if (existing->h_client != 0U)
					kms_dp_adopt_retained_cleanups_locked(existing);
				existing->refcount++;
				mutex_unlock(&nv_rs_kms_lock);
				mutex_unlock(&nv_rs_kms_open_lock);
				*out_dev = existing;
				return 0;
			}
		}
		if (!settled || kms_has_closing_device(gpu_id) ||
		    kms_has_retiring_session_locked(gpu_id)) {
			mutex_unlock(&nv_rs_kms_lock);
			mutex_unlock(&nv_rs_kms_open_lock);
			wait_event(nv_rs_kms_close_wq,
				   !kms_has_closing_device(gpu_id) &&
				   !kms_has_retiring_session(gpu_id));
			continue;
		}
		if (kms_has_unquiesced_retained_session_locked(gpu_id)) {
			mutex_unlock(&nv_rs_kms_lock);
			mutex_unlock(&nv_rs_kms_open_lock);
			return -EBUSY;
		}
		break;
	}
	mutex_unlock(&nv_rs_kms_lock);

	dev = kzalloc(sizeof(*dev), GFP_KERNEL);
	if (!dev) {
		mutex_unlock(&nv_rs_kms_open_lock);
		return -ENOMEM;
	}
	dev->session_retention = kzalloc(sizeof(*dev->session_retention), GFP_KERNEL);
	if (!dev->session_retention) {
		kfree(dev);
		mutex_unlock(&nv_rs_kms_open_lock);
		return -ENOMEM;
	}

	INIT_LIST_HEAD(&dev->closing_link);
	mutex_init(&dev->conn_probe_lock);
	ida_init(&dev->fb_slot_ida);
	mutex_init(&dev->scanout_bind_lock);
	mutex_init(&dev->commit_lock);
	dev->refcount = 1;
	dev->gpu_id = gpu_id;
	dev->hotplug_irq_slot = -1;
	INIT_LIST_HEAD(&dev->mem_list);
	spin_lock_init(&dev->retained_mem_lock);
	INIT_LIST_HEAD(&dev->retained_mem_list);
	for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
		dev->heads[i].dev = dev;
		dev->heads[i].head = (u32)i;
		atomic_set(&dev->heads[i].vblank_enabled, 0);
		atomic_set(&dev->heads[i].vblank_waiters_count, 0);
		atomic64_set(&dev->heads[i].hw_vblank_seq, 0);
		spin_lock_init(&dev->heads[i].vblank_work_lock);
		mutex_init(&dev->heads[i].vblank_deliver_lock);
		dev->heads[i].vblank_irq_slot = -1;
		INIT_LIST_HEAD(&dev->heads[i].vblank_waiters);
		INIT_DELAYED_WORK(&dev->heads[i].vblank_work, kms_vblank_work_fn);
	}

	if (gpu_id != 0) {
		rc = nv_rs_modeset_query_gpu_caps(gpu_id, &dev->caps);
		if (rc == 0) {
			/* The display session programs the core channel and aligns the
			 * window PUT against the inherited GET, so the user area has to be
			 * mapped before it runs.  A display device whose mapping did not
			 * come up can never submit a commit, and no later call redoes the
			 * channel setup, so it is refused here -- while no RM object exists
			 * to unwind.  Publishing it instead would answer -EIO to every flip
			 * for the rest of the device's life. */
			kms_map_disp_bar0(dev);
			if (dev->caps.display_present && dev->caps.bar0_phys != 0 &&
			    !dev->disp_bar0) {
				pr_warn("nvidia_rs_modeset: display user area unmappable, refusing to open gpu_id=%u\n",
					gpu_id);
				/* The front-end mapping is separate and may have come
				 * up while the user area did not; nothing else owns it
				 * once the device is dropped here. */
				if (dev->disp_fe) {
					iounmap(dev->disp_fe);
					dev->disp_fe = NULL;
				}
				ida_destroy(&dev->fb_slot_ida);
				mutex_destroy(&dev->scanout_bind_lock);
	mutex_destroy(&dev->commit_lock);
				kfree(dev->session_retention);
				kfree(dev);
				mutex_unlock(&nv_rs_kms_open_lock);
				return -ENODEV;
			}
			if (nv_rs_modeset_open_gpu(gpu_id, NULL) == 0) {
				dev->rm_open = true;
				/* A teardown whose client free GSP-RM refused parked its
				 * buffers in the core module.  Retry that free here: the RM
				 * path is alive again, and no client of this open exists yet,
				 * so the numeric handle the parked entry names cannot belong
				 * to a live client of ours. */
				nv_rs_modeset_dma_reclaim(gpu_id);
				kms_init_rm_display_session(dev);
			}
		} else {
			/* Fallback defaults for non-registered / synthetic PCI device. */
			dev->is_placeholder = true;
			dev->caps.gpu_id = gpu_id;
			dev->caps.display_present = 1;
			dev->caps.max_heads = 2;
			dev->caps.max_sors = 4;
			dev->caps.max_windows = 4;
			dev->caps.generic_page_kind = 0x06;
			dev->caps.page_kind_generation = 2;
			dev->caps.sector_layout = 1;
		}
	} else {
		/* Headless / QEMU platform fallback device. */
		dev->caps.gpu_id = 0;
		dev->caps.display_present = 1;
		dev->caps.max_heads = virtual_heads;
		dev->caps.max_sors = virtual_heads;
		dev->caps.max_windows = 2 * virtual_heads;
		dev->caps.generic_page_kind = 0x06;
		dev->caps.page_kind_generation = 2;
		dev->caps.sector_layout = 1;
	}

	if (dev->num_heads == 0) {
		dev->num_heads = dev->caps.max_heads;
		if (dev->num_heads == 0 || dev->num_heads > NV_RS_KMS_MAX_HEADS)
			dev->num_heads = 1;
	}

	/* NvDisplay user area (0x680000..0x6e0000: Core, Window, WindowImm,
	 * CursorImm) is already mapped above, before the display session that needs
	 * it; the mapping is idempotent and gated on its own pointers. */

	if (dev->rm_open) {
		dev->hotplug_irq_slot = nv_rs_modeset_register_irq_callback(
			1, gpu_id, 0xffffffffU, 0,
			(unsigned long)kms_hotplug_irq_trampoline,
			(unsigned long)dev);
		for (i = 0; i < (int)dev->num_heads && i < NV_RS_KMS_MAX_HEADS; i++) {
			dev->heads[i].vblank_irq_slot = nv_rs_modeset_register_irq_callback(
				2, gpu_id, (u32)i, 0,
				(unsigned long)kms_vblank_irq_trampoline,
				(unsigned long)dev);
		}
	}

	mutex_lock(&nv_rs_kms_lock);
	if (dev->h_client != 0U)
		kms_dp_adopt_retained_cleanups_locked(dev);
	list_add_tail(&dev->link, &nv_rs_kms_devices);
	mutex_unlock(&nv_rs_kms_lock);
	mutex_unlock(&nv_rs_kms_open_lock);

	*out_dev = dev;
	return 0;
}

static void kms_init_mem_entry_sync(struct nv_rs_kms_mem_entry *entry)
{
	mutex_init(&entry->mem.bar1_lock);
	mutex_init(&entry->mem.bar1_revoke_lock);
	INIT_LIST_HEAD(&entry->mem.bar1_revokers);
}

static void kms_destroy_mem_entry_sync(struct nv_rs_kms_mem_entry *entry)
{
	mutex_destroy(&entry->mem.bar1_lock);
	mutex_destroy(&entry->mem.bar1_revoke_lock);
}

static void kms_zap_mem_bar1_revokers(struct nv_rs_kms_memory *mem)
{
	struct nv_rs_kms_bar1_revoker *rev;
	void __iomem *unmap_io = NULL;

	/* Mark revoked under bar1_lock so any in-flight fault finishes vmf_insert_pfn()
	 * before we zap all VMAs via unmap_mapping_range(), and any subsequent fault
	 * observes bar1_revoked == true and returns VM_FAULT_SIGBUS. */
	mutex_lock(&mem->bar1_lock);
	mem->bar1_revoked = true;
	if (mem->is_vidmem && mem->kmap_addr) {
		unmap_io = (void __iomem __force *)mem->kmap_addr;
		mem->kmap_addr = NULL;
	}
	mutex_unlock(&mem->bar1_lock);

	mutex_lock(&mem->bar1_revoke_lock);
	list_for_each_entry(rev, &mem->bar1_revokers, link) {
		if (rev->revoke)
			rev->revoke(rev);
	}
	mutex_unlock(&mem->bar1_revoke_lock);

	if (unmap_io)
		iounmap(unmap_io);
}

static bool kms_release_entry_rm_handles(struct nv_rs_kms_device *dev,
					 struct nv_rs_kms_mem_entry *entry,
					 bool free_vram)
{
	bool slot_free_ok = true;
	u32 h_ctx = entry->mem.rm_ctxdma_handle ?
		    entry->mem.rm_ctxdma_handle :
		    entry->unconfirmed_ctxdma_handle;

	if (h_ctx) {
		if (dev && dev->h_client &&
		    kms_rm_free_confirmed(dev->h_client, NV_KMS_H_DEVICE, h_ctx)) {
			entry->mem.rm_ctxdma_handle = 0;
			entry->unconfirmed_ctxdma_handle = 0;
		} else {
			slot_free_ok = false;
			entry->mem.rm_ctxdma_handle = 0;
			entry->unconfirmed_ctxdma_handle = h_ctx;
		}
	}
	if (entry->mem.rm_mem_handle) {
		if (dev && dev->h_client &&
		    kms_rm_free_confirmed(dev->h_client, NV_KMS_H_DEVICE,
					  entry->mem.rm_mem_handle)) {
			entry->mem.rm_mem_handle = 0;
		} else {
			slot_free_ok = false;
		}
	}
	if (free_vram && dev && entry->mem.vram_token) {
		nv_rs_modeset_vram_free(dev->gpu_id, entry->mem.vram_token);
		entry->mem.vram_token = 0;
	}
	if (dev && entry->fb_slot != 0 && slot_free_ok) {
		ida_free(&dev->fb_slot_ida, entry->fb_slot);
		entry->fb_slot = 0;
	}
	return slot_free_ok;
}

static void kms_release_sysmem_pages(struct nv_rs_kms_mem_entry *entry)
{
	u32 i;

	if (entry->mem.pages) {
		for (i = 0; i < entry->mem.page_count; i++) {
			if (entry->mem.pages[i])
				put_page(entry->mem.pages[i]);
		}
		kvfree(entry->mem.pages);
		entry->mem.pages = NULL;
	}
	if (entry->mem.sysmem_pin_token) {
		nv_rs_rmapi_os_release_kms_pages(entry->mem.sysmem_pin_token);
		entry->mem.sysmem_pin_token = 0;
	}
}

static void kms_release_sysmem_dma(struct nv_rs_kms_mem_entry *entry)
{
	if (entry->sysmem_dma_sgt) {
		dma_unmap_sgtable(entry->sysmem_dma_dev,
				  entry->sysmem_dma_sgt,
				  DMA_TO_DEVICE, 0);
		sg_free_table(entry->sysmem_dma_sgt);
		kfree(entry->sysmem_dma_sgt);
		entry->sysmem_dma_sgt = NULL;
	}
	if (entry->sysmem_dma_dev) {
		put_device(entry->sysmem_dma_dev);
		entry->sysmem_dma_dev = NULL;
	}
}

static void kms_release_retained_mem_list(struct list_head *list)
{
	struct nv_rs_kms_mem_entry *entry, *tmp;

	list_for_each_entry_safe(entry, tmp, list, link) {
		list_del_init(&entry->link);
		kms_release_sysmem_dma(entry);
		kms_release_sysmem_pages(entry);
		kms_destroy_mem_entry_sync(entry);
		kfree(entry);
	}
}

static void kms_free_memory_entry(struct nv_rs_kms_device *dev,
				  struct nv_rs_kms_mem_entry *entry)
{
	if (!entry)
		return;
	if (entry->mem.is_vidmem) {
		void __iomem *kmap_io = NULL;

		if (entry->mem.bar1_phys)
			kms_zap_mem_bar1_revokers(&entry->mem);
		mutex_lock(&entry->mem.bar1_lock);
		if (entry->mem.kmap_addr) {
			kmap_io = (void __iomem __force *)entry->mem.kmap_addr;
			entry->mem.kmap_addr = NULL;
		}
		mutex_unlock(&entry->mem.bar1_lock);
		if (kmap_io)
			iounmap(kmap_io);
		if (dev && entry->mem.bar1_cookie) {
			nv_rs_modeset_bar1_unmap(dev->gpu_id, entry->mem.bar1_cookie);
			entry->mem.bar1_cookie = 0;
			entry->mem.bar1_phys = 0;
		}
		(void)kms_release_entry_rm_handles(dev, entry, true);
		kms_destroy_mem_entry_sync(entry);
		kfree(entry);
		return;
	}
	if (entry->mem.kmap_addr) {
		vunmap(entry->mem.kmap_addr);
		entry->mem.kmap_addr = NULL;
	}
	if (entry->sysmem_dma_sgt) {
		/* A GSP-mirrored pre-C9 scanout sysmem handle holds a live GPU DMA
		 * mapping. Confirm the RM/GSP free before unmapping DMA or releasing
		 * page references; on refusal, transfer ownership to the GPU session's
		 * retained-memory list so cleanup runs once client teardown is confirmed. */
		if (!kms_release_entry_rm_handles(dev, entry, false)) {
			if (dev) {
				unsigned long flags;

				INIT_LIST_HEAD(&entry->link);
				spin_lock_irqsave(&dev->retained_mem_lock, flags);
				list_add_tail(&entry->link, &dev->retained_mem_list);
				spin_unlock_irqrestore(&dev->retained_mem_lock, flags);
			}
			return;
		}
		kms_release_sysmem_dma(entry);
		kms_release_sysmem_pages(entry);
	} else {
		/* Release KMS page references before dropping the RM allocation retention / handle
		 * so an imported 0x003e allocation cannot return pages to the sysmem reuse pool
		 * while KMS still holds page references. */
		kms_release_sysmem_pages(entry);
		(void)kms_release_entry_rm_handles(dev, entry, false);
	}
	kms_destroy_mem_entry_sync(entry);
	kfree(entry);
}

static void kms_close_device(struct nv_rs_kms_device *dev)
{
	struct nv_rs_kms_mem_entry *entry, *tmp;
	bool client_freed = true;
	u32 client_h = 0;
	int i;

	if (!dev)
		return;

	/* Final close programs the same display registers a concurrent open
	 * would initialize for a new session on this GPU.  The device is off the
	 * list by then, so the open side cannot see it; holding the open lock
	 * across the whole teardown makes the next open wait until the hardware
	 * is quiet.  Openers take this lock first, and close is always entered
	 * with no other nv_rs lock held. */
	mutex_lock(&nv_rs_kms_open_lock);

	mutex_lock(&nv_rs_kms_lock);
	if (dev->refcount > 1) {
		dev->refcount--;
		mutex_unlock(&nv_rs_kms_lock);
		mutex_unlock(&nv_rs_kms_open_lock);
		return;
	}
	dev->refcount = 0;
	list_del_init(&dev->link);
	{
		unsigned long flags;

		spin_lock_irqsave(&nv_rs_kms_closing_lock, flags);
		list_add_tail(&dev->closing_link, &nv_rs_kms_closing_devices);
		spin_unlock_irqrestore(&nv_rs_kms_closing_lock, flags);
	}
	mutex_unlock(&nv_rs_kms_lock);

	for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
		atomic_set(&dev->heads[i].vblank_enabled, 0);
		if (dev->heads[i].vblank_irq_slot >= 0) {
			nv_rs_modeset_unregister_irq_callback(
				(u32)dev->heads[i].vblank_irq_slot);
			dev->heads[i].vblank_irq_slot = -1;
		}
	}
	if (dev->hotplug_irq_slot >= 0) {
		nv_rs_modeset_unregister_irq_callback((u32)dev->hotplug_irq_slot);
		dev->hotplug_irq_slot = -1;
	}
	for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++)
		cancel_delayed_work_sync(&dev->heads[i].vblank_work);
	kms_cancel_vblank_waiters(dev, NULL, 0, true);

	mutex_lock(&nv_rs_kms_lock);
	list_for_each_entry_safe(entry, tmp, &dev->mem_list, link) {
		list_del(&entry->link);
		kms_free_memory_entry(dev, entry);
	}
	mutex_unlock(&nv_rs_kms_lock);

	/* Quiesce the display engine before the DMA-backed push buffers are
	 * freed.  A ring left with in-flight methods keeps the display PBDMA
	 * reading memory that we are about to hand back to the allocator; the
	 * engine then wedges and the next driver (stock nvidia) times out
	 * allocating its own display push buffer (NV_ERR_TIMEOUT 0x65).
	 * nouveau only destroys the channels once GET has reached PUT. */
	if (dev->disp_bar0 && dev->hw_channels_ready) {
		for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
			void __iomem *wctrl;
			u32 tries;

			if (!dev->win_ready[i])
				continue;
			wctrl = dev->disp_bar0 + 0x10000U + i * NV_UDISP_CHANNEL_STRIDE;
			for (tries = 0; tries < 4000U; tries++) {
				if (readl(wctrl + 0x004U) == dev->win_put[i])
					break;
				udelay(5);
			}
			if (tries == 4000U)
				pr_warn_ratelimited("nvidia_rs_modeset: win ch %u not drained at teardown (put=%u get=0x%08x)\n",
						    i, dev->win_put[i], readl(wctrl + 0x004U));
		}
		for (i = 0; i < 4000; i++) {
			if (readl(dev->disp_bar0 + 0x004U) == dev->core_put)
				break;
			udelay(5);
		}
		if (i == 4000)
			pr_warn_ratelimited("nvidia_rs_modeset: core ch not drained at teardown (put=%u get=0x%08x)\n",
					    dev->core_put, readl(dev->disp_bar0 + 0x004U));
	}

	if (dev->disp_bar0) {
		u32 s, hh;

		/* Snapshot the display engine exactly as we hand it back, so the
		 * next driver's alloc timeout can be correlated with what we left
		 * behind (SOR still clocking, head raster armed, PUT/GET skew). */
		pr_info("nvidia_rs_modeset: teardown core put=%u get=0x%08x\n",
			dev->core_put, readl(dev->disp_bar0 + 0x004U));
		for (hh = 0; hh < NV_RS_KMS_MAX_HEADS; hh++) {
			void __iomem *wctrl = dev->disp_bar0 + 0x10000U +
					      hh * NV_UDISP_CHANNEL_STRIDE;

			if (dev->win_ready[hh])
				pr_info("nvidia_rs_modeset: teardown win %u put=%u get=0x%08x\n",
					hh, dev->win_put[hh], readl(wctrl + 0x004U));
		}
		for (s = 0; s < 4U; s++)
			pr_info("nvidia_rs_modeset: teardown SOR[%u] ctrl=0x%08x\n", s,
				readl(dev->disp_bar0 + 0x0300U + s * 0x20U));
		for (hh = 0; hh < NV_RS_KMS_MAX_HEADS; hh++) {
			void __iomem *hb = dev->disp_bar0 + 0x2000U + hh * 0x400U;

			pr_info("nvidia_rs_modeset: teardown head %u r00=0x%08x r04=0x%08x r08=0x%08x r20=0x%08x r74=0x%08x\n",
				hh, readl(hb + 0x0000U), readl(hb + 0x0004U),
				readl(hb + 0x0008U), readl(hb + 0x0020U),
				readl(hb + 0x0074U));
		}
		/* Host-side FE push-buffer client: the state the next RM cannot
		 * reprogram while it waits for the engine to go idle.  Stop it
		 * here, while the display instance memory it points at is still
		 * alive, and log the transition.  This is the only write through
		 * the FE window, and it has to stay ahead of both the unmapping
		 * below and nv_rs_modeset_gsp_detach_pushbuf(): once the channels
		 * are detached the FE must no longer be polling their memory. */
		if (dev->disp_fe && dev->rm_disp_ready) {
			u32 cfg_before = readl(dev->disp_fe + 0x10010U);
			u32 addr_before = readl(dev->disp_fe + 0x10014U);

			writel(0U, dev->disp_fe + 0x10010U);
			writel(0U, dev->disp_fe + 0x10014U);
			/* Read back: the write is posted only once the
			 * register returns the new value. */
			(void)readl(dev->disp_fe + 0x10014U);
			usleep_range(200, 500);
			pr_info("nvidia_rs_modeset: teardown FE pbclient cfg 0x%08x->0x%08x addr 0x%08x->0x%08x\n",
				cfg_before,
				readl(dev->disp_fe + 0x10010U),
				addr_before,
				readl(dev->disp_fe + 0x10014U));
		}
	}

	/* Vblank provenance: hw counts interrupts delivered by the engine
	 * through nv_rs_modeset_irq, sw counts deliveries made by the synthetic
	 * timer in kms_vblank_deliver_work().  hw == sw means every flip
	 * completion we reported came from the fallback timer, not from the
	 * display engine.  Logged outside the disp_bar0 block so it also shows
	 * up for virtual display sessions. */
	for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
		struct nv_rs_kms_head_state *hs = &dev->heads[i];

		pr_info("nvidia_rs_modeset: teardown vblank head %d hw=%llu sw=%u enabled=%d\n",
			i,
			(unsigned long long)atomic64_read(&hs->hw_vblank_seq),
			hs->vblank_seq,
			atomic_read(&hs->vblank_enabled));
	}

	/* Per-vector IRQ accounting for the same session: separates "the engine
	 * never raised the display interrupt" from "it was raised and the top
	 * half returned IRQ_NONE". */
	nv_rs_irq_stats_dump();

	if (dev->disp_fe) {
		iounmap(dev->disp_fe);
		dev->disp_fe = NULL;
	}
	{
		u32 unquiesced_mask = 0U;
		u32 h_client = dev->h_client;
		bool root_freed = true;

		if (h_client != 0U) {
			u32 pending_mask, pwr_off_mask;
			bool need_quiesce = (kms_dp_pending_dsc_mask(dev) != 0U);

			for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
				kms_audio_disable_head(dev, &dev->heads[i], false);
				if (kms_head_needs_quiesce(&dev->heads[i])) {
					need_quiesce = true;
					if (kms_hw_detach_head_core(dev, (u32)i)) {
						dev->heads[i].hw_active = false;
						dev->heads[i].hw_detach_pending = false;
					} else if (dev->heads[i].hw_dsc_enabled &&
						   dev->heads[i].hw_dpy_id != 0) {
						unquiesced_mask |= dev->heads[i].hw_dpy_id;
					}
				}
				if (dev->heads[i].hw_dsc_enabled && dev->heads[i].hw_dpy_id != 0) {
					u32 dpy = dev->heads[i].hw_dpy_id;

					kms_dp_mark_dsc_cleanup(dev, dpy, dpy, dpy);
					dev->heads[i].hw_dsc_enabled = false;
				}
			}
			if (dev->disp_bar0) {
				iounmap(dev->disp_bar0);
				dev->disp_bar0 = NULL;
			}
			/* Unbind every display channel from its push buffer while both the
			 * channel and the display instance memory it reads still exist, then
			 * free each channel as its own RM object the way upstream does it
			 * (`r535_chan_fini` -> `nvkm_gsp_rm_free(&chan->rm.object)`).  Client
			 * destroy cascades to the children, but the cascade is what leaves the
			 * display engine wedged for the next driver: after a session that really
			 * scanned out, the stock driver's own core-channel alloc (class 0xc57d)
			 * fails with NV_ERR_TIMEOUT 0x65.  Channels are allocated with fixed
			 * pseudo handles, so they can be freed by handle without a descriptor. */
			if (detach_pushbuf && dev->rm_disp_ready) {
				u32 rc;

				rc = nv_rs_modeset_gsp_detach_pushbuf(dev->gpu_id, h_client,
								      dev->caps.core_channel_class, 0U);
				pr_info("nvidia_rs_modeset: teardown detach core class=0x%x rc=0x%x\n",
					dev->caps.core_channel_class, rc);
				for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
					if (dev->win_ready[i]) {
						rc = nv_rs_modeset_gsp_detach_pushbuf(
							dev->gpu_id, h_client,
							dev->caps.window_channel_class, (u32)i);
						pr_info("nvidia_rs_modeset: teardown detach win %d rc=0x%x\n", i, rc);
					}
					if (dev->cursor_ready[i]) {
						rc = nv_rs_modeset_gsp_detach_pushbuf(
							dev->gpu_id, h_client,
							dev->caps.cursor_channel_class, (u32)i);
						pr_info("nvidia_rs_modeset: teardown detach cursor %d rc=0x%x\n", i, rc);
					}
				}
			}
			if (dev->rm_disp_ready) {
				u32 rc;

				for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
					if (dev->cursor_ready[i]) {
						rc = kms_rm_free_status(h_client, NV_KMS_H_NVDISPLAY,
									NV_KMS_H_CURSOR_CH_BASE + (u32)i);
						pr_info("nvidia_rs_modeset: teardown free cursor %d rc=0x%x\n",
							i, rc);
					}
					if (dev->win_ready[i]) {
						rc = kms_rm_free_status(h_client, NV_KMS_H_NVDISPLAY,
								    NV_KMS_H_WIN_CH_BASE + (u32)i);
						pr_info("nvidia_rs_modeset: teardown free win %d rc=0x%x\n",
							i, rc);
					}
				}
				if (dev->core_ch_ready) {
					rc = kms_rm_free_status(h_client, NV_KMS_H_NVDISPLAY,
								NV_KMS_H_CORE_CH);
					pr_info("nvidia_rs_modeset: teardown free core rc=0x%x\n", rc);
				}
			}
			pending_mask = kms_dp_pending_dsc_mask(dev);
			if (need_quiesce && dev->hw_channels_ready && dev->caps.disp_class != 0) {
				/* Free NvDisplay (parent of Core/Window/Cursor channels) before
				 * mutating DP sink DSC/FEC via NV_KMS_H_DISP_COMMON so even a
				 * stalled Core channel cannot still be scanning out compressed pixels. */
				u32 disp_st = kms_rm_free_status(h_client, NV_KMS_H_DEVICE,
								 NV_KMS_H_NVDISPLAY);

				if (disp_st == 0U || disp_st == 0x57U /* NV_ERR_OBJECT_NOT_FOUND */) {
					dev->hw_channels_ready = false;
					unquiesced_mask = 0U;
				}
			}
			pending_mask &= ~unquiesced_mask;
			for (i = 0; i < 32 && pending_mask != 0U; i++) {
				u32 dpy_bit = 1U << i;

				if (pending_mask & dpy_bit) {
					kms_dp_teardown_dsc_gsp(dev, dpy_bit);
					pending_mask &= ~dpy_bit;
				}
			}
			pwr_off_mask = dev->dsc_pending_power_off_mask &
				       ~unquiesced_mask &
				       ~kms_dp_pending_dsc_mask(dev);
			for (i = 0; i < 32 && pwr_off_mask != 0U; i++) {
				u32 dpy_bit = 1U << i;

				if (pwr_off_mask & dpy_bit) {
					if (kms_set_monitor_power_gsp(dev, dpy_bit, false) == 0)
						dev->dsc_pending_power_off_mask &= ~dpy_bit;
					pwr_off_mask &= ~dpy_bit;
				}
			}
			{
				u32 root_st = 0xffffU;
				u32 tries = 0;

				/* A channel still mid-flip made the cascading client destroy
				 * time out (NV_ERR_TIMEOUT 0x65), and the client then stayed in
				 * GSP-RM with its channels pinned.  The channels are freed above;
				 * keep a retry here for the client object itself and log the
				 * status so a leftover stays visible. */
				for (tries = 0; tries < 40U; tries++) {
					root_st = kms_rm_free_status(h_client, 0, h_client);
					if (root_st != 0x65U)
						break;
					usleep_range(5000, 10000);
				}
				pr_info("nvidia_rs_modeset: teardown client free rc=0x%x tries=%u\n",
					root_st, tries);
				root_freed = (root_st == 0U ||
					      root_st == 0x57U /* NV_ERR_OBJECT_NOT_FOUND */);
				if (root_freed)
					unquiesced_mask = 0U;
				client_freed = root_freed;
				client_h = h_client;
			}
			dev->h_client = 0;
		} else if (dev->disp_bar0) {
			iounmap(dev->disp_bar0);
			dev->disp_bar0 = NULL;
		}
		/* Already-quiesced displays remain eligible for successor adoption; any
		 * displays still unquiesced after a failed root FREE stay gated until RM
		 * confirms teardown of h_client. */
		kms_dp_retain_pending_cleanups(dev, root_freed ? 0U : unquiesced_mask);
		kms_retire_retained_sessions(dev->gpu_id, true);
		if (root_freed) {
			LIST_HEAD(retained_mem);
			unsigned long flags;

			if (dev->core_pb.os_handle)
				nv_rs_modeset_dma_free(&dev->core_pb);
			for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
				dev->heads[i].crc_notifier_ready = false;
				dev->heads[i].crc_notifier_ctxdma = 0;
				if (dev->heads[i].crc_notifier_buf.os_handle)
					nv_rs_modeset_dma_free(&dev->heads[i].crc_notifier_buf);
				if (dev->win_pb[i].os_handle)
					nv_rs_modeset_dma_free(&dev->win_pb[i]);
			}
			spin_lock_irqsave(&dev->retained_mem_lock, flags);
			list_splice_init(&dev->retained_mem_list, &retained_mem);
			spin_unlock_irqrestore(&dev->retained_mem_lock, flags);
			kms_release_retained_mem_list(&retained_mem);
		} else {
			LIST_HEAD(retained_mem);
			unsigned long flags;
			bool has_unconfirmed;

			spin_lock_irqsave(&dev->retained_mem_lock, flags);
			list_splice_init(&dev->retained_mem_list, &retained_mem);
			spin_unlock_irqrestore(&dev->retained_mem_lock, flags);

			has_unconfirmed = (unquiesced_mask != 0U) ||
					  (dev->core_pb.os_handle != NULL) ||
					  !list_empty(&retained_mem);

			for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
				dev->heads[i].crc_notifier_ready = false;
				dev->heads[i].crc_notifier_ctxdma = 0;
				if (dev->heads[i].crc_notifier_buf.os_handle ||
				    dev->win_pb[i].os_handle)
					has_unconfirmed = true;
			}
			if (has_unconfirmed) {
				struct nv_rs_kms_retained_session *ret = dev->session_retention;

				dev->session_retention = NULL;
				pr_warn("nvidia_rs_modeset: root RM FREE failed for client 0x%x; retaining channel DMA and unquiesced DSC mask 0x%x\n",
					h_client, unquiesced_mask);
				if (ret) {
					INIT_LIST_HEAD(&ret->link);
					INIT_LIST_HEAD(&ret->retiring_link);
					INIT_LIST_HEAD(&ret->retained_mem_list);
					list_splice_init(&retained_mem, &ret->retained_mem_list);
					ret->seq = (u64)atomic64_inc_return(&nv_rs_retire_seq_gen);
					ret->gpu_id = dev->gpu_id;
					ret->h_client = h_client;
					ret->unquiesced_sink_mask =
						dev->dsc_teardown_sink_mask & unquiesced_mask;
					ret->unquiesced_fec_mask =
						dev->dsc_teardown_fec_mask & unquiesced_mask;
					ret->unquiesced_fec_ready_mask =
						dev->dsc_teardown_fec_ready_mask & unquiesced_mask;
					ret->unquiesced_power_off_mask =
						dev->dsc_pending_power_off_mask & unquiesced_mask;
					ret->core_pb = dev->core_pb;
					memset(&dev->core_pb, 0, sizeof(dev->core_pb));
					for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
						ret->crc_notifier_buf[i] =
							dev->heads[i].crc_notifier_buf;
						memset(&dev->heads[i].crc_notifier_buf, 0,
						       sizeof(dev->heads[i].crc_notifier_buf));
						ret->win_pb[i] = dev->win_pb[i];
						memset(&dev->win_pb[i], 0,
						       sizeof(dev->win_pb[i]));
					}
					mutex_lock(&nv_rs_kms_lock);
					list_add_tail(&ret->link, &nv_rs_retained_session_list);
					mutex_unlock(&nv_rs_kms_lock);
				}
			}
			dev->dsc_teardown_sink_mask = 0U;
			dev->dsc_teardown_fec_mask = 0U;
			dev->dsc_teardown_fec_ready_mask = 0U;
			dev->dsc_pending_power_off_mask = 0U;
		}
		/* notify_pb is not part of the upstream retained-session set: GSP-RM
		 * reaches it through a ctxdma of the client that is going away, so it
		 * is parked when the client free is unconfirmed and freed when it is. */
		kms_dma_release(&dev->notify_pb, dev->gpu_id, client_h, client_freed);
		kfree(dev->session_retention);
		dev->session_retention = NULL;
	}
	if (dev->rm_open) {
		nv_rs_modeset_close_gpu(dev->gpu_id, NULL);
		dev->rm_open = false;
	}
	{
		unsigned long flags;

		spin_lock_irqsave(&nv_rs_kms_closing_lock, flags);
		list_del_init(&dev->closing_link);
		spin_unlock_irqrestore(&nv_rs_kms_closing_lock, flags);
	}
	wake_up_all(&nv_rs_kms_close_wq);
	ida_destroy(&dev->fb_slot_ida);
	mutex_destroy(&dev->scanout_bind_lock);
	mutex_destroy(&dev->commit_lock);
	kfree(dev);
	mutex_unlock(&nv_rs_kms_open_lock);
}

static int kms_get_gpu_caps(struct nv_rs_kms_device *dev,
			    struct nv_rs_kms_gpu_caps *out_caps)
{
	if (!dev || !out_caps)
		return -EINVAL;
	*out_caps = dev->caps;
	out_caps->max_heads = (u8)dev->num_heads;
	return 0;
}

static u32 kms_map_nv0073_connector_type(u32 nv0073_type, u32 disp_type,
					 u8 *out_internal)
{
	*out_internal = 0;
	switch (nv0073_type) {
	case NV0073_CONN_TYPE_DP_INT:
		*out_internal = 1;
		return NV_RS_KMS_CONN_EDP;
	case NV0073_CONN_TYPE_DP_EXT:
		return NV_RS_KMS_CONN_DP;
	case NV0073_CONN_TYPE_HDMI_A:
	case NV0073_CONN_TYPE_HDMI_C:
		return NV_RS_KMS_CONN_HDMI;
	case NV0073_CONN_TYPE_DVI_I:
	case NV0073_CONN_TYPE_DVI_D:
		return NV_RS_KMS_CONN_DVI;
	case NV0073_CONN_TYPE_VGA:
		return NV_RS_KMS_CONN_VGA;
	default:
		if (disp_type == 1)
			return NV_RS_KMS_CONN_VGA;
		return NV_RS_KMS_CONN_DP;
	}
}

/* A registered GPU keeps its single headless fallback. Only the platform device
 * exposes the configurable virtual topology. */
static u32 kms_virtual_connector_count(const struct nv_rs_kms_device *dev)
{
	if (!virtual_display || dev->has_physical_connectors)
		return 0;
	return dev->gpu_id == 0 ? dev->num_heads : 1;
}

static int kms_query_connectors(struct nv_rs_kms_device *dev,
				struct nv_rs_kms_connector_info *out_conns,
				u32 max_conns, u32 *out_count)
{
	u32 supported_mask = 0;
	u32 connected_mask = 0;
	u32 count = 0;
	u32 head_mask;
	u32 bit;
	bool probe_ok = false;

	if (!dev || !out_conns || !out_count || max_conns == 0)
		return -EINVAL;

	head_mask = (dev->num_heads >= 32) ? 0xffffffffU : ((1U << dev->num_heads) - 1U);

	if (dev->rm_disp_ready) {
		struct nv0073_get_supported_params sup;
		struct nv0073_get_connect_state_params conn;

		memset(&sup, 0, sizeof(sup));
		if (kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
				   NV0073_CMD_SYSTEM_GET_SUPPORTED,
				   &sup, sizeof(sup)) == 0) {
			supported_mask = sup.display_mask;
			probe_ok = true;
		} else {
			bool had_phys;

			mutex_lock(&dev->conn_probe_lock);
			had_phys = dev->has_physical_connectors;
			mutex_unlock(&dev->conn_probe_lock);
			if (had_phys) {
				/* Preserve physical-display classification on transient RM probe failure
				 * so DRM hardware commits are never silently disabled. */
				*out_count = 0;
				return -EIO;
			}
		}
		if (supported_mask != 0) {
			u32 retries;
			bool conn_state_ok = false;
			u64 probe_gen;

			/* Record physical-connector presence as soon as GET_SUPPORTED reports
			 * hardware displays so a transient GET_CONNECT_STATE failure never leaves
			 * has_physical_connectors == false on a new device. */
			mutex_lock(&dev->conn_probe_lock);
			dev->has_physical_connectors = true;
			mutex_unlock(&dev->conn_probe_lock);
			for (retries = 0; retries < 5; retries++) {
				u32 st;

				/* Serialize each device's RM GET_CONNECT_STATE sample with its
				 * publication so observations always follow RM sample order,
				 * while dsc_teardown_gen still catches intervening modesets. */
				mutex_lock(&dev->conn_probe_lock);
				mutex_lock(&nv_rs_kms_lock);
				probe_gen = dev->dsc_teardown_gen;
				mutex_unlock(&nv_rs_kms_lock);
				memset(&conn, 0, sizeof(conn));
				conn.display_mask = supported_mask;
				st = kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
						    NV0073_CMD_SYSTEM_GET_CONNECT_STATE,
						    &conn, sizeof(conn));
				if (st == 0) {
					u32 disconnected;

					connected_mask = conn.display_mask;
					conn_state_ok = true;
					disconnected = supported_mask & ~connected_mask;
					/* Update confirmed disconnect observation and retire stale
					 * absent-sink AUX bits ONLY if no DSC commit/reuse
					 * interleaved; preserve source-side GPU FEC cleanup until
					 * DP_CONFIGURE_FEC(false) succeeds. */
					mutex_lock(&nv_rs_kms_lock);
					if (dev->dsc_teardown_gen == probe_gen) {
						dev->dsc_disconnected_mask =
							(dev->dsc_disconnected_mask & ~connected_mask) |
							disconnected;
						if (disconnected != 0U) {
							dev->dsc_teardown_sink_mask &= ~disconnected;
							dev->dsc_teardown_fec_ready_mask &= ~disconnected;
							dev->dsc_pending_power_off_mask &= ~disconnected;
						}
					}
					mutex_unlock(&nv_rs_kms_lock);
					mutex_unlock(&dev->conn_probe_lock);
					break;
				}
				mutex_unlock(&dev->conn_probe_lock);
				if (st != 0x55U) /* NV_ERR_NOT_READY */
					break;
				msleep(conn.retry_time_ms ? min_t(u32, conn.retry_time_ms, 100U) : 20U);
			}
			if (!conn_state_ok) {
				*out_count = 0;
				return -EIO;
			}
		}
	}

	for (bit = 0; bit < 32 && count < max_conns; bit++) {
		u32 dpy_id = 1U << bit;
		struct nv_rs_kms_connector_info *c;
		struct nv0073_specific_get_type_params tp;
		struct nv0073_specific_get_connector_data_params cd;
		u32 nv_conn_type = 0;

		if (!(supported_mask & dpy_id))
			continue;

		c = &out_conns[count];
		memset(c, 0, sizeof(*c));
		c->dpy_id = dpy_id;
		c->physical_index = U32_MAX; /* GET_CONNECTOR may not supply an index. */
		c->sor_index = count % (dev->caps.max_sors ? dev->caps.max_sors : 4);
		c->possible_heads = head_mask;
		c->connected = (connected_mask & dpy_id) ? 1 : 0;

		memset(&tp, 0, sizeof(tp));
		tp.display_id = dpy_id;
		if (kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
				   NV0073_CMD_SPECIFIC_GET_TYPE, &tp, sizeof(tp)) == 0)
			c->display_type = (u8)tp.display_type;

		memset(&cd, 0, sizeof(cd));
		cd.display_id = dpy_id;
		if (kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
				   NV0073_CMD_SPECIFIC_GET_CONNECTOR,
				   &cd, sizeof(cd)) == 0 && cd.count > 0) {
			nv_conn_type = cd.data[0].type;
			c->physical_index = cd.data[0].index;
		}
		c->type = kms_map_nv0073_connector_type(nv_conn_type,
							tp.display_type,
							&c->internal);
		count++;
	}

	if (!dev->rm_disp_ready || probe_ok) {
		mutex_lock(&dev->conn_probe_lock);
		dev->has_physical_connectors = (count > 0);
		dev->connector_probe_ok = true;
		mutex_unlock(&dev->conn_probe_lock);
	}

	if (dev->rm_disp_ready && !probe_ok) {
		*out_count = 0;
		return -EIO;
	}

	/* Headless/VM virtual display fallback when no physical display connectors exist. */
	if (count == 0) {
		u32 virtual_count = min(max_conns, kms_virtual_connector_count(dev));

		for (; count < virtual_count; count++) {
			struct nv_rs_kms_connector_info *c = &out_conns[count];

			memset(c, 0, sizeof(*c));
			c->dpy_id = BIT(count);
			c->physical_index = count;
			c->sor_index = count;
			c->possible_heads = head_mask;
			c->type = NV_RS_KMS_CONN_DP;
			c->display_type = 2u; /* NV0073_CTRL_SPECIFIC_DISPLAY_TYPE_DFP */
			c->connected = 1;
		}
	}

	*out_count = count;
	return 0;
}

static int kms_get_edid(struct nv_rs_kms_device *dev, u32 dpy_id,
			u8 *buf, u32 buf_len, u32 *out_len)
{
	struct nv0073_specific_get_edid_v2_params *edid;
	u32 st;

	if (!dev || !buf || !out_len || buf_len < 128)
		return -EINVAL;
	*out_len = 0;

	if (dev->rm_disp_ready && dev->has_physical_connectors) {
		edid = kzalloc(sizeof(*edid), GFP_KERNEL);
		if (!edid)
			return -ENOMEM;
		edid->display_id = dpy_id;
		edid->buffer_size = min_t(u32, buf_len, NV_RS_KMS_EDID_MAX_BYTES);
		st = kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
				    NV0073_CMD_SPECIFIC_GET_EDID_V2,
				    edid, sizeof(*edid));
		if (st == 0 && edid->buffer_size >= 128 &&
		    edid->buffer_size <= buf_len) {
			memcpy(buf, edid->edid_buffer, edid->buffer_size);
			*out_len = edid->buffer_size;
			kfree(edid);
			return 0;
		}
		kfree(edid);
		return -ENODATA;
	}

	if (is_power_of_2(dpy_id) && dpy_id < BIT(kms_virtual_connector_count(dev))) {
		memcpy(buf, nv_rs_virtual_edid, sizeof(nv_rs_virtual_edid));
		*out_len = sizeof(nv_rs_virtual_edid);
		return 0;
	}
	return -ENODATA;
}

extern int nv_rs_rmapi_register_external_sgt(u32 client, u32 device, u32 handle,
					     u32 gpu_id,
					     const struct sg_table *sgt,
					     u64 size,
					     void (*release_fn)(void *),
					     void *release_priv,
					     struct module *release_owner);

/* Registers a page-backed fallback buffer under `dev->h_client` (class 0x0071) so
 * `0x00003d05` (`EXPORT_OBJECT_TO_FD`) and `0x00003d06` (`IMPORT_OBJECT_FROM_FD`)
 * preserve both RM-exportable ownership and recoverable CPU `struct page *` backing
 * when dynamic BAR1 cannot map a VRAM buffer. Coherency/no-bounce is enforced by
 * `nv_rs_rmapi_register_kms_pages()` (rejecting non-coherent or SWIOTLB-bounced
 * devices so GEM CPU mmap writes can never diverge from GPU DMA views). */
static bool kms_bind_fb_ctxdma(struct nv_rs_kms_device *dev,
			       struct nv_rs_kms_mem_entry *entry,
			       u32 h_mem, u32 h_ctx, bool *ctx_freed_out)
{
	bool bind_ok = true;

	if (dev->caps.window_channel_class >= 0xc97eU)
		return false;
	if (nv_rs_modeset_gsp_alloc_ctxdma(dev->gpu_id, dev->h_client, NV_KMS_H_DEVICE,
					   NV_KMS_H_SUBDEVICE, h_ctx, h_mem, 0, 0,
					   entry->mem.size - 1) != 0)
		return false;
	if (dev->hw_channels_ready) {
		u32 h;

		if (nv_rs_modeset_gsp_bind_ctxdma(dev->gpu_id, dev->h_client,
						  NV_KMS_H_CORE_CH, h_ctx) != 0)
			bind_ok = false;
		for (h = 0; h < NV_RS_KMS_MAX_HEADS && bind_ok; h++) {
			if (dev->win_ready[h] &&
			    nv_rs_modeset_gsp_bind_ctxdma(dev->gpu_id, dev->h_client,
							  NV_KMS_H_WIN_CH_BASE + h,
							  h_ctx) != 0)
				bind_ok = false;
		}
	}
	if (bind_ok) {
		entry->mem.rm_ctxdma_handle = h_ctx;
		return true;
	}
	if (ctx_freed_out)
		*ctx_freed_out = kms_rm_free_confirmed(dev->h_client, NV_KMS_H_DEVICE, h_ctx);
	else
		kms_rm_free(dev->h_client, NV_KMS_H_DEVICE, h_ctx);
	return false;
}

static bool kms_sgt_dma_contiguous(struct sg_table *sgt, u64 expected_size,
				   dma_addr_t *base_out)
{
	struct scatterlist *sg;
	unsigned int i;
	dma_addr_t base = 0, cursor = 0;
	u64 total = 0;

	if (!sgt || sgt->nents == 0 || !base_out)
		return false;
	for_each_sg(sgt->sgl, sg, sgt->nents, i) {
		dma_addr_t addr = sg_dma_address(sg);
		unsigned int len = sg_dma_len(sg);

		if (len == 0)
			continue;
		if (total == 0) {
			base = addr;
			cursor = addr + len;
		} else {
			if (addr != cursor)
				return false;
			cursor += len;
		}
		total += len;
	}
	if (total != expected_size)
		return false;
	*base_out = base;
	return true;
}

static int kms_attach_sysmem_rm_handle(struct nv_rs_kms_device *dev,
				       struct nv_rs_kms_mem_entry *entry)
{
	int slot_id = ida_alloc_range(&dev->fb_slot_ida, 1, 0xffff, GFP_KERNEL);
	u32 h_mem, h_ctx;
	int ret;

	if (slot_id < 0)
		return slot_id;
	h_mem = NV_KMS_H_FB_MEM_BASE + (u32)slot_id;
	h_ctx = NV_KMS_H_FB_CTX_BASE + (u32)slot_id;
	ret = nv_rs_rmapi_register_kms_pages(dev->h_client, NV_KMS_H_DEVICE, h_mem,
					     dev->gpu_id, entry->mem.pages,
					     entry->mem.page_count);
	if (ret) {
		ida_free(&dev->fb_slot_ida, (u32)slot_id);
		return ret;
	}
	entry->fb_slot = (u32)slot_id;
	entry->mem.rm_mem_handle = h_mem;
	if (!entry->mem.no_scanout && dev->caps.window_channel_class < 0xc97eU &&
	    dev->caps.os_device_ptr && entry->mem.pages && entry->mem.page_count > 0) {
		struct device *dma_dev = (struct device *)dev->caps.os_device_ptr;
		struct sg_table *sgt = kzalloc(sizeof(*sgt), GFP_KERNEL);

		if (sgt) {
			dma_addr_t dma_base = 0;

			if (sg_alloc_table_from_pages(sgt, entry->mem.pages,
						      entry->mem.page_count, 0,
						      entry->mem.size,
						      GFP_KERNEL) == 0) {
				if (dma_map_sgtable(dma_dev, sgt, DMA_TO_DEVICE, 0) == 0) {
					if (kms_sgt_dma_contiguous(sgt, entry->mem.size,
								   &dma_base) &&
					    nv_rs_modeset_gsp_register_mem(
						    dev->gpu_id, dev->h_client,
						    NV_KMS_H_DEVICE, h_mem, 0x003eU,
						    (u64)dma_base, entry->mem.size,
						    0, 0) == 0) {
						bool ctx_freed = true;

						entry->sysmem_dma_sgt = sgt;
						entry->sysmem_dma_dev = get_device(dma_dev);
						if (!kms_bind_fb_ctxdma(dev, entry, h_mem,
									h_ctx, &ctx_freed) &&
						    !ctx_freed)
							entry->unconfirmed_ctxdma_handle = h_ctx;
						return 0;
					}
					dma_unmap_sgtable(dma_dev, sgt, DMA_TO_DEVICE, 0);
				}
				sg_free_table(sgt);
			}
			kfree(sgt);
		}
	}
	return 0;
}

static struct nv_rs_kms_memory *kms_alloc_memory(struct nv_rs_kms_device *dev,
						 u64 size, u8 block_linear,
						 u8 compressible, u32 flags)
{
	struct nv_rs_kms_mem_entry *entry;
	u64 aligned_size, max_bytes;
	u32 page_count, i;

	if (!dev || size == 0)
		return NULL;

	max_bytes = (u64)max_alloc_mb << 20;
	aligned_size = PAGE_ALIGN(size);
	if (aligned_size == 0 || aligned_size > max_bytes)
		return NULL;

	page_count = (u32)(aligned_size >> PAGE_SHIFT);
	entry = kzalloc(sizeof(*entry), GFP_KERNEL);
	if (!entry)
		return NULL;
	kms_init_mem_entry_sync(entry);

	/*
	 * Prefer RM-owned BAR1-mappable GPU VRAM (`0x0040` NV01_MEMORY_LOCAL_USER) when an
	 * active RM display client is open so `0x00003d05` (`EXPORT_OBJECT_TO_FD`) finds the
	 * object in Node's RM handle table, falling back to `nv_rs_modeset_vram_alloc` or
	 * page-backed sysmem.
	 */
	if (dev->rm_disp_ready && dev->h_client != 0 && dev->caps.bar1_phys != 0 &&
	    !(flags & (1U | NV_RS_KMS_ALLOC_FORCE_SYSMEM))) {
		int slot_id = ida_alloc_range(&dev->fb_slot_ida, 1, 0xffff, GFP_KERNEL);

		if (slot_id >= 0) {
			u64 hid = (u64)atomic64_inc_return(&nv_rs_kms_handle_gen);
			u32 slot = (u32)slot_id;
			u32 h_mem = NV_KMS_H_FB_MEM_BASE + slot;
			u32 h_ctx = NV_KMS_H_FB_CTX_BASE + slot;
			u8 mp[128];
			u32 owner_tag = 0x4b4d5300U; /* "KMS\0" */
			u32 alloc_flags = 0x00008000U; /* NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED */
			u32 alloc_attr = (2U << 27) | (2U << 23); /* CONTIGUOUS | VIDMEM | PAGE_64K */
			u32 req_pte_kind = block_linear ? dev->caps.generic_page_kind : 0U;
			u64 req_align = 65536ULL;
			u32 st;

			memset(mp, 0, sizeof(mp));
			memcpy(mp + 0x00, &owner_tag, 4);
			memcpy(mp + 0x08, &alloc_flags, 4);
			memcpy(mp + 0x18, &alloc_attr, 4);
			memcpy(mp + 0x20, &req_pte_kind, 4);
			memcpy(mp + 0x40, &aligned_size, 8);
			memcpy(mp + 0x48, &req_align, 8);
			st = kms_rm_alloc_sized(dev->h_client, NV_KMS_H_DEVICE, h_mem, 0x0040U,
						mp, sizeof(mp));
			if (st != 0) {
				ida_free(&dev->fb_slot_ida, slot);
			} else {
				struct nv_rs_modeset_vram_alloc qinfo;
				u64 vram_size = aligned_size;
				u64 vram_off = 0;
				u64 bar1_phys = 0;
				u64 bar1_cookie = 0;
				u64 revoke_epoch = READ_ONCE(dev->bar1_revoke_epoch);
				u32 pte_kind = req_pte_kind;
				bool bar1_ok = false;

				memcpy(&vram_size, mp + 0x40, 8);
				memcpy(&vram_off, mp + 0x50, 8);
				if (vram_size < aligned_size)
					vram_size = aligned_size;

				memset(&qinfo, 0, sizeof(qinfo));
				if (nv_rs_modeset_query_rm_mem(dev->h_client, h_mem, &qinfo) == 0 &&
				    qinfo.bar1_phys != 0) {
					bar1_phys = qinfo.bar1_phys;
					bar1_ok = true;
				} else if (nv_rs_modeset_vram_bar1_info(dev->gpu_id, vram_off,
									vram_size, &bar1_phys) == 0 &&
					   bar1_phys != 0) {
					bar1_ok = true;
				} else if (nv_rs_modeset_bar1_map(dev->gpu_id, vram_off, vram_size,
								  &bar1_phys, &bar1_cookie) == 0 &&
					   bar1_phys != 0 && bar1_cookie != 0) {
					bar1_ok = true;
				}

				if (!bar1_ok) {
					/* Non-ReBAR GPU (e.g. 256 MiB BAR1): allocation landed above BAR1
					 * or dynamic BAR1 window is full; free and fall through. */
					if (kms_rm_free_confirmed(dev->h_client, NV_KMS_H_DEVICE, h_mem))
						ida_free(&dev->fb_slot_ida, slot);
				} else {
					entry->fb_slot = slot;
					entry->scanout_vram_valid = 1;
					entry->mem.handle_id = hid;
					entry->mem.size = vram_size;
					entry->mem.page_count = (u32)(vram_size >> PAGE_SHIFT);
					entry->mem.block_linear = block_linear;
					entry->mem.compressible = compressible;
					entry->mem.is_vidmem = 1;
					entry->mem.no_scanout = 0;
					entry->mem.vram_offset = vram_off;
					entry->mem.vram_token = 0;
					entry->mem.bar1_phys = bar1_phys;
					entry->mem.bar1_cookie = bar1_cookie;
					entry->mem.rm_mem_handle = h_mem;
					entry->mem.refcount = 1;

					{
						bool ctx_ok = false;
						bool ctx_freed = true;

						if (dev->caps.window_channel_class < 0xc97eU &&
						    nv_rs_modeset_gsp_register_mem(
							    dev->gpu_id, dev->h_client, NV_KMS_H_DEVICE,
							    h_mem, 0x0040U, vram_off, vram_size,
							    pte_kind, 0) == 0 &&
						    nv_rs_modeset_gsp_alloc_ctxdma(
							    dev->gpu_id, dev->h_client, NV_KMS_H_DEVICE,
							    NV_KMS_H_SUBDEVICE, h_ctx, h_mem, 0, 0,
							    vram_size - 1) == 0) {
							bool bind_ok = true;

							if (dev->hw_channels_ready) {
								u32 h;

								if (nv_rs_modeset_gsp_bind_ctxdma(
									    dev->gpu_id, dev->h_client,
									    NV_KMS_H_CORE_CH, h_ctx) != 0)
									bind_ok = false;
								for (h = 0; h < NV_RS_KMS_MAX_HEADS && bind_ok; h++) {
									if (dev->win_ready[h] &&
									    nv_rs_modeset_gsp_bind_ctxdma(
										    dev->gpu_id,
										    dev->h_client,
										    NV_KMS_H_WIN_CH_BASE + h,
										    h_ctx) != 0)
										bind_ok = false;
								}
							}
							if (bind_ok) {
								entry->mem.rm_ctxdma_handle = h_ctx;
								ctx_ok = true;
							} else {
								ctx_freed = kms_rm_free_confirmed(
									dev->h_client, NV_KMS_H_DEVICE, h_ctx);
							}
						}
						if (!ctx_ok && dev->caps.window_channel_class < 0xc97eU) {
							bool mem_freed;

							if (bar1_cookie)
								nv_rs_modeset_bar1_unmap(dev->gpu_id, bar1_cookie);
							mem_freed = kms_rm_free_confirmed(
								dev->h_client, NV_KMS_H_DEVICE, h_mem);
							if (ctx_freed && mem_freed)
								ida_free(&dev->fb_slot_ida, slot);
							entry->fb_slot = 0;
							kms_destroy_mem_entry_sync(entry);
							kfree(entry);
							return NULL;
						}
					}

					mutex_lock(&nv_rs_kms_lock);
					if (bar1_cookie && dev->bar1_revoke_epoch != revoke_epoch) {
						entry->mem.bar1_revoked = true;
						entry->mem.bar1_zap_done = true;
						entry->mem.bar1_cookie = 0;
						entry->mem.bar1_phys = 0;
						mutex_unlock(&nv_rs_kms_lock);
						nv_rs_modeset_bar1_unmap(dev->gpu_id, bar1_cookie);
						kms_free_memory_entry(dev, entry);
						return NULL;
					}
					list_add_tail(&entry->link, &dev->mem_list);
					mutex_unlock(&nv_rs_kms_lock);
					return &entry->mem;
				}
			}
		}
	}

	if (dev->rm_open && dev->caps.bar1_phys != 0 &&
	    !(flags & (1U | NV_RS_KMS_ALLOC_FORCE_SYSMEM))) {
		struct nv_rs_modeset_vram_alloc va;

		memset(&va, 0, sizeof(va));
		if (nv_rs_modeset_vram_alloc(dev->gpu_id, aligned_size, 65536ULL,
					     1U | (block_linear ? 2U : 0U),
					     &va) == 0 && va.size >= aligned_size) {
			u64 hid = (u64)atomic64_inc_return(&nv_rs_kms_handle_gen);

			entry->scanout_vram_valid = 1;
			entry->mem.handle_id = hid;
			entry->mem.size = va.size;
			entry->mem.page_count = (u32)(va.size >> PAGE_SHIFT);
			entry->mem.block_linear = block_linear;
			entry->mem.compressible = compressible;
			entry->mem.is_vidmem = 1;
			entry->mem.no_scanout = 0;
			entry->mem.vram_offset = va.vram_offset;
			entry->mem.vram_token = va.token;
			entry->mem.bar1_phys = va.bar1_phys;
			entry->mem.refcount = 1;

			if (dev->rm_disp_ready && dev->h_client != 0) {
				int slot_id = ida_alloc_range(&dev->fb_slot_ida, 1, 0xffff, GFP_KERNEL);
				u32 slot, h_mem, h_ctx;
				bool ctx_ok = false;
				bool ctx_freed = true;

				if (slot_id < 0) {
					nv_rs_modeset_vram_free(dev->gpu_id, va.token);
					kms_destroy_mem_entry_sync(entry);
					kfree(entry);
					return NULL;
				}
				slot = (u32)slot_id;
				h_mem = NV_KMS_H_FB_MEM_BASE + slot;
				h_ctx = NV_KMS_H_FB_CTX_BASE + slot;
				entry->fb_slot = slot;

				if (nv_rs_modeset_gsp_register_mem(
					    dev->gpu_id, dev->h_client, NV_KMS_H_DEVICE,
					    h_mem, 0x0040U, va.vram_offset, va.size,
					    va.pte_kind, 0) == 0) {
					entry->mem.rm_mem_handle = h_mem;
					ctx_ok = kms_bind_fb_ctxdma(dev, entry, h_mem, h_ctx,
								    &ctx_freed);
				}
				if (!ctx_ok && dev->caps.window_channel_class < 0xc97eU) {
					bool mem_freed = true;

					if (entry->mem.rm_mem_handle)
						mem_freed = kms_rm_free_confirmed(
							dev->h_client, NV_KMS_H_DEVICE,
							entry->mem.rm_mem_handle);
					if (ctx_freed && mem_freed)
						ida_free(&dev->fb_slot_ida, slot);
					entry->fb_slot = 0;
					nv_rs_modeset_vram_free(dev->gpu_id, va.token);
					kms_destroy_mem_entry_sync(entry);
					kfree(entry);
					return NULL;
				}
			}

			mutex_lock(&nv_rs_kms_lock);
			list_add_tail(&entry->link, &dev->mem_list);
			mutex_unlock(&nv_rs_kms_lock);
			return &entry->mem;
		}
	}

	entry->mem.pages = kvcalloc(page_count, sizeof(struct page *), GFP_KERNEL);
	if (!entry->mem.pages) {
		kms_destroy_mem_entry_sync(entry);
		kfree(entry);
		return NULL;
	}

#ifdef MAX_PAGE_ORDER
	if ((flags & NV_RS_KMS_ALLOC_FORCE_SYSMEM) &&
	    get_order(aligned_size) <= MAX_PAGE_ORDER) {
#else
	if ((flags & NV_RS_KMS_ALLOC_FORCE_SYSMEM) &&
	    get_order(aligned_size) < MAX_ORDER) {
#endif
		unsigned int order = get_order(aligned_size);
		struct page *base_page = alloc_pages(GFP_KERNEL | __GFP_ZERO | __GFP_NOWARN, order);

		if (base_page) {
			unsigned int total_pages = 1U << order;

			split_page(base_page, order);
			for (i = 0; i < page_count; i++)
				entry->mem.pages[i] = base_page + i;
			for (; i < total_pages; i++)
				__free_page(base_page + i);
		}
	}
	if (!entry->mem.pages[0]) {
		for (i = 0; i < page_count; i++) {
			entry->mem.pages[i] = alloc_page(GFP_KERNEL | __GFP_ZERO);
			if (!entry->mem.pages[i]) {
				entry->mem.page_count = i;
				kms_free_memory_entry(dev, entry);
				return NULL;
			}
		}
	}

	entry->mem.handle_id = (u64)atomic64_inc_return(&nv_rs_kms_handle_gen);
	entry->mem.size = aligned_size;
	entry->mem.page_count = page_count;
	entry->mem.block_linear = block_linear;
	entry->mem.compressible = compressible;
	entry->mem.no_scanout = (flags & 1U) ? 1 : 0;
	entry->mem.refcount = 1;

	/* Preserve RM-exportable ownership (`0x00003d05`) on an active RM display client even
	 * when dynamic BAR1 fell back to system pages. For forced-sysmem pre-C9 scanout
	 * (fbdev=1), require a bound display ctxdma so commits never silently skip ISO0. */
	if (dev->rm_disp_ready && dev->h_client != 0) {
		(void)kms_attach_sysmem_rm_handle(dev, entry);
		if ((flags & NV_RS_KMS_ALLOC_FORCE_SYSMEM) && !entry->mem.no_scanout &&
		    dev->caps.window_channel_class < 0xc97eU &&
		    entry->mem.rm_ctxdma_handle == 0U) {
			kms_free_memory_entry(dev, entry);
			return NULL;
		}
	}

	mutex_lock(&nv_rs_kms_lock);
	list_add_tail(&entry->link, &dev->mem_list);
	mutex_unlock(&nv_rs_kms_lock);

	return &entry->mem;
}

static struct nv_rs_kms_memory *kms_import_memory(struct nv_rs_kms_device *dev,
						  u64 handle_id, u64 size)
{
	struct nv_rs_kms_mem_entry *entry;

	(void)size;
	if (!dev || handle_id == 0)
		return NULL;

	mutex_lock(&nv_rs_kms_lock);
	list_for_each_entry(entry, &dev->mem_list, link) {
		if (entry->exported && entry->export_token == handle_id) {
			entry->mem.refcount++;
			mutex_unlock(&nv_rs_kms_lock);
			return &entry->mem;
		}
	}
	mutex_unlock(&nv_rs_kms_lock);
	return NULL;
}

/* Exact 580.178.04 ImportMemory (`nv-modeset-kernel.o_binary`):
 * issues NV0000_CTRL_CMD_OS_UNIX_IMPORT_OBJECT_FROM_FD (0x00003d06, 20 bytes)
 * so the imported memory object owns a real RM handle in `dev->h_client` and can
 * later be re-exported via `0x00003d05` (`EXPORT_OBJECT_TO_FD`) or bound to display. */
static struct nv_rs_kms_memory *kms_import_memory_fd(struct nv_rs_kms_device *dev,
						     u32 fd, u64 size, u8 is_vidmem)
{
	struct nv_rs_kms_mem_entry *entry;
	u64 hid, aligned_size;
	u32 slot, h_mem, h_dev, type_rm, st;
	int slot_id;
	u8 p[20];

	if (!dev || !dev->h_client || size == 0)
		return NULL;

	aligned_size = PAGE_ALIGN(size);
	if (aligned_size == 0)
		return NULL;

	slot_id = ida_alloc_range(&dev->fb_slot_ida, 1, 0xffff, GFP_KERNEL);
	if (slot_id < 0)
		return NULL;

	hid = (u64)atomic64_inc_return(&nv_rs_kms_handle_gen);
	slot = (u32)slot_id;
	h_mem = NV_KMS_H_FB_MEM_BASE + slot;
	h_dev = NV_KMS_H_DEVICE;
	type_rm = 1U;

	memset(p, 0, sizeof(p));
	memcpy(p + 0x00, &fd, 4);
	memcpy(p + 0x04, &type_rm, 4);
	memcpy(p + 0x08, &h_dev, 4);
	memcpy(p + 0x0c, &h_dev, 4);
	memcpy(p + 0x10, &h_mem, 4);
	st = kms_rm_control(dev->h_client, dev->h_client, 0x00003d06U, p, sizeof(p));
	if (st != 0) {
		ida_free(&dev->fb_slot_ida, slot);
		return NULL;
	}

	entry = kzalloc(sizeof(*entry), GFP_KERNEL);
	if (!entry) {
		if (kms_rm_free_confirmed(dev->h_client, NV_KMS_H_DEVICE, h_mem))
			ida_free(&dev->fb_slot_ida, slot);
		return NULL;
	}
	kms_init_mem_entry_sync(entry);
	entry->fb_slot = slot;
	entry->mem.handle_id = hid;
	entry->mem.size = aligned_size;
	entry->mem.page_count = (u32)(aligned_size >> PAGE_SHIFT);
	entry->mem.is_vidmem = is_vidmem ? 1 : 0;
	entry->mem.rm_mem_handle = h_mem;
	entry->mem.refcount = 1;

	/* Resolve imported VRAM backing; defer NV01_CONTEXT_DMA allocation and
	 * display channel binding to kms_prepare_scanout() on FB creation. */
	{
		struct nv_rs_modeset_vram_alloc va;
		u64 bar1_cookie = 0;
		u64 revoke_epoch = READ_ONCE(dev->bar1_revoke_epoch);
		int q_rc;

		memset(&va, 0, sizeof(va));
		q_rc = nv_rs_modeset_query_rm_mem(dev->h_client, h_mem, &va);
		if (q_rc == 0) {
			/* RM's allocation size is authoritative: reject callers asking for a
			 * larger extent so GEM/BAR1 mmap cannot reach beyond the exported object. */
			if (va.size == 0 || aligned_size > va.size) {
				kms_destroy_mem_entry_sync(entry);
				kfree(entry);
				if (kms_rm_free_confirmed(dev->h_client, NV_KMS_H_DEVICE, h_mem))
					ida_free(&dev->fb_slot_ida, slot);
				return NULL;
			}
			if (va.bar1_phys == 0) {
				u64 dyn_phys = 0;

				if (nv_rs_modeset_bar1_map(dev->gpu_id, va.vram_offset, va.size,
							   &dyn_phys, &bar1_cookie) == 0 &&
				    dyn_phys != 0 && bar1_cookie != 0) {
					va.bar1_phys = dyn_phys;
				} else {
					bar1_cookie = 0;
				}
			}
			entry->mem.is_vidmem = 1;
			entry->mem.vram_offset = va.vram_offset;
			entry->mem.bar1_phys = va.bar1_phys;
			entry->mem.bar1_cookie = bar1_cookie;
			entry->mem.block_linear = (va.pte_kind != 0) ? 1 : 0;
			entry->mem.size = va.size;
			entry->mem.page_count = (u32)(va.size >> PAGE_SHIFT);
			entry->scanout_vram_valid = 1;

			if (bar1_cookie) {
				mutex_lock(&nv_rs_kms_lock);
				if (dev->bar1_revoke_epoch != revoke_epoch) {
					entry->mem.bar1_revoked = true;
					entry->mem.bar1_zap_done = true;
					entry->mem.bar1_cookie = 0;
					entry->mem.bar1_phys = 0;
					mutex_unlock(&nv_rs_kms_lock);
					nv_rs_modeset_bar1_unmap(dev->gpu_id, bar1_cookie);
					kms_free_memory_entry(dev, entry);
					return NULL;
				}
				list_add_tail(&entry->link, &dev->mem_list);
				mutex_unlock(&nv_rs_kms_lock);
				return &entry->mem;
			}
		} else if (q_rc == -ENODEV) {
			struct page **sys_pages = NULL;
			u32 sys_page_count = 0;
			u64 sys_size = 0;
			u64 sys_pin_token = 0;
			int sys_rc = nv_rs_modeset_acquire_rm_sysmem_pages(
				dev->h_client, h_mem, &sys_pages, &sys_page_count,
				&sys_size, &sys_pin_token);

			if (sys_rc == 0) {
				if (sys_size == 0 || aligned_size > sys_size) {
					u32 i;

					for (i = 0; i < sys_page_count; i++) {
						if (sys_pages[i])
							put_page(sys_pages[i]);
					}
					kvfree(sys_pages);
					nv_rs_rmapi_os_release_kms_pages(sys_pin_token);
					kms_destroy_mem_entry_sync(entry);
					kfree(entry);
					if (kms_rm_free_confirmed(dev->h_client, NV_KMS_H_DEVICE, h_mem))
						ida_free(&dev->fb_slot_ida, slot);
					return NULL;
				}
				entry->mem.is_vidmem = 0;
				entry->mem.pages = sys_pages;
				entry->mem.page_count = sys_page_count;
				entry->mem.size = sys_size;
				entry->mem.sysmem_pin_token = sys_pin_token;
			} else if (sys_rc == -ENOMEM || sys_rc == -EBUSY) {
				kms_destroy_mem_entry_sync(entry);
				kfree(entry);
				if (kms_rm_free_confirmed(dev->h_client, NV_KMS_H_DEVICE, h_mem))
					ida_free(&dev->fb_slot_ida, slot);
				return NULL;
			} else {
				entry->mem.is_vidmem = 0;
			}
		}
	}

	mutex_lock(&nv_rs_kms_lock);
	list_add_tail(&entry->link, &dev->mem_list);
	mutex_unlock(&nv_rs_kms_lock);
	return &entry->mem;
}

static int kms_export_memory(struct nv_rs_kms_device *dev,
			     struct nv_rs_kms_memory *mem, u64 *out_handle_id)
{
	struct nv_rs_kms_mem_entry *entry, *target = NULL;
	u64 token;

	if (!dev || !mem || !out_handle_id)
		return -EINVAL;

	mutex_lock(&nv_rs_kms_lock);
	list_for_each_entry(entry, &dev->mem_list, link) {
		if (&entry->mem == mem) {
			target = entry;
			break;
		}
	}
	if (!target) {
		mutex_unlock(&nv_rs_kms_lock);
		return -ENOENT;
	}
	if (!target->exported) {
		for (;;) {
			bool collision = false;

			token = get_random_u64();
			if (token == 0)
				continue;
			list_for_each_entry(entry, &dev->mem_list, link) {
				if (entry->exported && entry->export_token == token) {
					collision = true;
					break;
				}
			}
			if (!collision)
				break;
		}
		target->export_token = token;
		target->exported = true;
	}
	*out_handle_id = target->export_token;
	mutex_unlock(&nv_rs_kms_lock);
	return 0;
}

/* Exact 580.178.04 ExportMemory (`nv-modeset-kernel.o_binary`):
 * issues NV0000_CTRL_CMD_OS_UNIX_EXPORT_OBJECT_TO_FD (0x00003d05, 24 bytes). */
static int kms_export_memory_fd(struct nv_rs_kms_device *dev,
				struct nv_rs_kms_memory *mem, u32 fd)
{
	u8 p[24];
	u32 type_rm = 1U;
	u32 h_dev = NV_KMS_H_DEVICE;
	u32 st;

	if (!dev || !mem)
		return -EINVAL;
	if (!dev->h_client)
		return 0; /* Synthetic/guest mode without RM client. */
	if (!mem->rm_mem_handle)
		return -EINVAL; /* CPU-backed buffer has no RM memory handle to export via 0x3d05. */
	memset(p, 0, sizeof(p));
	memcpy(p + 0x00, &type_rm, 4);
	memcpy(p + 0x04, &h_dev, 4);
	memcpy(p + 0x08, &h_dev, 4);
	memcpy(p + 0x0c, &mem->rm_mem_handle, 4);
	memcpy(p + 0x10, &fd, 4);
	st = kms_rm_control(dev->h_client, dev->h_client, 0x00003d05U, p, sizeof(p));
	return (st == 0) ? 0 : -EINVAL;
}

/* Exact 580.178.04 GetSystemMemoryHandleFromSgt + ExportMemory + FreeMemory
 * (`nvkms-kapi.c:1939-2013`, `nvidia-drm-gem-dma-buf.c:168-249`):
 * wraps `sgt` in a temporary RM 0x0071 handle, binds it to RM export FD `fd`
 * via 0x00003d05, and frees the temporary handle (the export FD pin keeps the
 * DMA-BUF attachment alive until the FD and all imported RM handles close).
 * Always consumes `(release_priv, release_owner)` on both success and error. */
static int kms_export_dmabuf_sgt_fd(struct nv_rs_kms_device *dev,
				    const struct sg_table *sgt, u64 size, u32 fd,
				    void (*release_fn)(void *),
				    void *release_priv,
				    struct module *release_owner)
{
	u8 p[24];
	u32 slot = 0, h_tmp, type_rm = 1U, h_dev = NV_KMS_H_DEVICE, st;
	int slot_id, ret;

	if (!dev || !dev->h_client || !sgt || size == 0 || (size & (PAGE_SIZE - 1))) {
		ret = -EINVAL;
		goto err_release;
	}

	slot_id = ida_alloc_range(&dev->fb_slot_ida, 1, 0xffff, GFP_KERNEL);
	if (slot_id < 0) {
		ret = slot_id;
		goto err_release;
	}
	slot = (u32)slot_id;
	h_tmp = NV_KMS_H_FB_MEM_BASE + slot;

	ret = nv_rs_rmapi_register_external_sgt(dev->h_client, NV_KMS_H_DEVICE,
						h_tmp, dev->gpu_id, sgt, size,
						release_fn, release_priv,
						release_owner);
	if (ret != 0)
		goto err_release;

	/* Ownership of `(release_priv, release_owner)` is now held by `h_tmp`. */
	memset(p, 0, sizeof(p));
	memcpy(p + 0x00, &type_rm, 4);
	memcpy(p + 0x04, &h_dev, 4);
	memcpy(p + 0x08, &h_dev, 4);
	memcpy(p + 0x0c, &h_tmp, 4);
	memcpy(p + 0x10, &fd, 4);
	st = kms_rm_control(dev->h_client, dev->h_client, 0x00003d05U, p, sizeof(p));

	/* Always drop the temporary handle to avoid circular refcounting:
	 * on success, the export FD holds the pin; on failure, freeing `h_tmp`
	 * releases the backing and schedules `release_fn(release_priv)`. */
	if (kms_rm_free_confirmed(dev->h_client, NV_KMS_H_DEVICE, h_tmp))
		ida_free(&dev->fb_slot_ida, slot);
	return (st == 0) ? 0 : -EINVAL;

err_release:
	if (slot != 0)
		ida_free(&dev->fb_slot_ida, slot);
	if (release_fn)
		release_fn(release_priv);
	if (release_owner)
		module_put(release_owner);
	return ret;
}

/* Lazy scanout ContextDma allocation & channel binding (matches ogkm-620.73.04
 * nvkms-kapi.c:1677-1804): offscreen Vulkan/DMA-BUF imports never consume
 * MODESET_CTXS or display channel bindings unless promoted to a DRM FB. */
static int kms_prepare_scanout(struct nv_rs_kms_device *dev,
			       struct nv_rs_kms_memory *mem)
{
	struct nv_rs_kms_mem_entry *entry;
	u32 h_ctx;

	if (!dev || !mem)
		return -EINVAL;
	if (smp_load_acquire(&mem->rm_ctxdma_handle) != 0U)
		return 0;
	if (!dev->rm_disp_ready || dev->caps.window_channel_class >= 0xc97eU ||
	    !mem->is_vidmem)
		return 0;

	/* Lock order: scanout_bind_lock -> nv_rs_rm_api_lock -> nv_rs_rmapi_lock
	 * (never hold nv_rs_kms_lock across GSP/RM calls). */
	mutex_lock(&dev->scanout_bind_lock);
	if (READ_ONCE(mem->rm_ctxdma_handle) != 0U) {
		mutex_unlock(&dev->scanout_bind_lock);
		return 0;
	}

	entry = container_of(mem, struct nv_rs_kms_mem_entry, mem);
	if (!entry->scanout_vram_valid || !mem->rm_mem_handle ||
	    !entry->fb_slot || !mem->size) {
		mutex_unlock(&dev->scanout_bind_lock);
		return -EINVAL;
	}

	/* If a previous failed bind left context cleanup unconfirmed, confirm the
	 * old handle is absent before allocating the same handle again. */
	if (entry->unconfirmed_ctxdma_handle) {
		if (!kms_rm_free_confirmed(dev->h_client, NV_KMS_H_DEVICE,
					   entry->unconfirmed_ctxdma_handle)) {
			mutex_unlock(&dev->scanout_bind_lock);
			return -ENOMEM;
		}
		entry->unconfirmed_ctxdma_handle = 0;
	}

	h_ctx = NV_KMS_H_FB_CTX_BASE + entry->fb_slot;
	if (nv_rs_modeset_gsp_alloc_ctxdma(dev->gpu_id, dev->h_client,
					   NV_KMS_H_DEVICE, NV_KMS_H_SUBDEVICE,
					   h_ctx, mem->rm_mem_handle, 0, 0,
					   mem->size - 1) != 0) {
		mutex_unlock(&dev->scanout_bind_lock);
		return -ENOMEM;
	}

	if (dev->hw_channels_ready) {
		bool bind_ok = true;
		u32 h;

		if (nv_rs_modeset_gsp_bind_ctxdma(dev->gpu_id, dev->h_client,
						  NV_KMS_H_CORE_CH, h_ctx) != 0)
			bind_ok = false;
		for (h = 0; h < NV_RS_KMS_MAX_HEADS && bind_ok; h++) {
			if (dev->win_ready[h] &&
			    nv_rs_modeset_gsp_bind_ctxdma(dev->gpu_id,
							  dev->h_client,
							  NV_KMS_H_WIN_CH_BASE + h,
							  h_ctx) != 0)
				bind_ok = false;
		}
		if (!bind_ok) {
			if (!kms_rm_free_confirmed(dev->h_client, NV_KMS_H_DEVICE, h_ctx))
				entry->unconfirmed_ctxdma_handle = h_ctx;
			mutex_unlock(&dev->scanout_bind_lock);
			return -ENOMEM;
		}
	}

	entry->unconfirmed_ctxdma_handle = 0;
	smp_store_release(&mem->rm_ctxdma_handle, h_ctx);
	mutex_unlock(&dev->scanout_bind_lock);
	return 0;
}

static void kms_free_memory(struct nv_rs_kms_device *dev,
			    struct nv_rs_kms_memory *mem)
{
	struct nv_rs_kms_mem_entry *entry;

	if (!dev || !mem)
		return;

	entry = container_of(mem, struct nv_rs_kms_mem_entry, mem);
	mutex_lock(&nv_rs_kms_lock);
	if (entry->mem.refcount > 1) {
		entry->mem.refcount--;
		mutex_unlock(&nv_rs_kms_lock);
		return;
	}
	list_del(&entry->link);
	mutex_unlock(&nv_rs_kms_lock);
	kms_free_memory_entry(dev, entry);
}

/* ---- NvDisplay Core / Window / CursorImm hardware pushbuffer commit (REA 580.178.04) ---- */

/* Polls BAR0 GET (ch_ctrl + 0x04) to ensure `need_bytes` of pushbuffer space
 * are free ahead of `*put` (clean-room equivalent of `nvEvoMakeRoom`).
 * Returns false if hardware GET did not advance within the timeout window. */
static bool nvdisp_pb_make_room(void __iomem *ch_ctrl,
				struct nv_rs_modeset_dma_buf *pb,
				u32 *put, u32 need_bytes)
{
	u32 *ring = (u32 *)pb->cpu_va;
	u32 tries;
	bool ready = false;

	if (!ring || !ch_ctrl)
		return false;
	if (*put + need_bytes + 4U > NVDISP_PB_PUT_LIMIT) {
		/* Wait until GPU GET has crossed any prior wrap (get <= *put) AND cleared
		 * [0 .. need_bytes + 16] before writing JUMP_0 or mutating *put. */
		for (tries = 0; tries < 4000; tries++) {
			u32 get = readl(ch_ctrl + 0x004U);

			if (get != 0xffffffffU && get <= *put && get > need_bytes + 16U) {
				ready = true;
				break;
			}
			udelay(5);
		}
		if (!ready) {
			pr_info_ratelimited("nvidia_rs_modeset: pb wrap timeout put=%u need=%u get=0x%08x\n",
					    *put, need_bytes,
					    readl(ch_ctrl + 0x004U));
			return false;
		}
		WRITE_ONCE(ring[*put >> 2], NVDISP_PB_JUMP_0);
		*put = 0;
		/* Commit the wrap to hardware immediately.  Otherwise the stale PUT
		 * keeps GET reading the old lap past the new software PUT (GET=0x138
		 * vs PUT=240) and the next flip starves in make_room.  Mirrors
		 * nouveau nv50_dmac_wind() -> nv50_dmac_kick(PUT=0). */
		nvdisp_pb_kickoff(ch_ctrl, 0);
		return true;
	}
	ready = false;
	for (tries = 0; tries < 4000; tries++) {
		u32 get = readl(ch_ctrl + 0x004U);

		if (get != 0xffffffffU) {
			/* Free space ahead of put: (RING_BYTES - put + get) % RING_BYTES.
			 * Must cover need_bytes + 16 (header/overhead). */
			int free_space = (NVDISP_PB_RING_BYTES - *put + get) %
					 NVDISP_PB_RING_BYTES;

			if ((get <= *put) || (free_space >= (int)need_bytes + 16)) {
				ready = true;
				break;
			}
		}
		udelay(5);
	}
	if (!ready)
		pr_info_ratelimited("nvidia_rs_modeset: pb make_room timeout put=%u need=%u get=0x%08x\n",
				    *put, need_bytes,
				    readl(ch_ctrl + 0x004U));
	return ready;
}

static inline void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put,
				   u32 method_byte_off, u32 data)
{
	u32 *ring = (u32 *)pb->cpu_va;

	if (!ring)
		return;
	if (*put + 8U > NVDISP_PB_PUT_LIMIT) {
		WRITE_ONCE(ring[*put >> 2], NVDISP_PB_JUMP_0);
		*put = 0;
	}
	WRITE_ONCE(ring[*put >> 2], (1U << 18) | (method_byte_off & 0xfffcU));
	*put += 4U;
	WRITE_ONCE(ring[*put >> 2], data);
	*put += 4U;
}

static inline void nvdisp_pb_kickoff(void __iomem *ch_ctrl, u32 put_byte_off)
{
	/* Flush DMA-coherent pushbuffer writes before ringing BAR0 PUT (byte offset). */
	wmb();
	writel(put_byte_off, ch_ctrl);
}

static bool nvdisp_pb_wait_idle(void __iomem *ch_ctrl, u32 target_put)
{
	u32 tries;

	if (!ch_ctrl)
		return true;
	for (tries = 0; tries < 200U; tries++) {
		u32 get = readl(ch_ctrl + 4U);

		if (get == target_put)
			return true;
		/* GET can be ahead of target only by wrapping to a new lap, which
		 * happens exactly when a disable batch starts at a low PUT while
		 * the engine is still finishing the previous lap.  Treating that
		 * as "already consumed" let the disable return before the batch
		 * ran, so wait for the counters to meet. */
		usleep_range(200, 500);
	}
	return false;
}

static u32 kms_sor_protocol_for_conn(u32 conn_type)
{
	switch (conn_type) {
	case NV_RS_KMS_CONN_HDMI:
	case NV_RS_KMS_CONN_DVI:
		return NVDISP_SOR_PROTO_SINGLE_TMDS_A;
	case NV_RS_KMS_CONN_DP:
	case NV_RS_KMS_CONN_EDP:
	default:
		return NVDISP_SOR_PROTO_DP_A;
	}
}

/* Issues NV0073_CTRL_CMD_DFP_ASSIGN_SOR (0x00731152, 80 bytes, REA nvAssignSOREvo &
 * RefreshSORAssignments) so GSP-RM assigns the SOR crossbar for `dpy_id`, and returns
 * the assigned primary SOR index from `sorAssignList[4]` at +0x28 (stride 8:
 * `{ u32 displayMask, u32 sorType }`, sorType 1=primary / 2=secondary), or `fallback`. */
static u32 kms_assign_sor_gsp(struct nv_rs_kms_device *dev, u32 dpy_id, u32 fallback)
{
	u8 params[80];
	u32 st, sor;

	if (!dev || !dev->h_client || dpy_id == 0)
		return fallback;
	memset(params, 0, sizeof(params));
	/* +0x00 subDeviceInstance = 0, +0x04 displayId = dpy_id, +0x08 sorExcludeMask = 0 */
	memcpy(params + 4, &dpy_id, sizeof(dpy_id));
	st = kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
			    NV0073_CMD_DFP_ASSIGN_SOR, params, sizeof(params));
	if (st != 0)
		return fallback;
	for (sor = 0; sor < 4U; sor++) {
		u32 dpy_mask = 0, sor_type = 0;

		memcpy(&dpy_mask, params + 0x28 + sor * 8U, sizeof(dpy_mask));
		memcpy(&sor_type, params + 0x2c + sor * 8U, sizeof(sor_type));
		if ((dpy_mask & dpy_id) == dpy_id && (sor_type == 1U || sor_type == 2U))
			return sor;
	}
	return fallback;
}

/* Issues NV0073_CTRL_CMD_SPECIFIC_SET_HDMI_ENABLE (0x00730273, 12 bytes, REA
 * nvDpyUpdateHdmiPreModesetEvo) before Core modeset kickoff on HDMI connectors. */
static void kms_enable_hdmi_gsp(struct nv_rs_kms_device *dev, u32 dpy_id, bool enable)
{
	u8 params[12];

	if (!dev || !dev->h_client || dpy_id == 0)
		return;
	memset(params, 0, sizeof(params));
	/* +0x00 u8 subDeviceInstance = 0, +0x04 u32 displayId, +0x08 u8 enable */
	memcpy(params + 4, &dpy_id, sizeof(dpy_id));
	params[8] = enable ? 1U : 0U;
	(void)kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
			     NV0073_CMD_SPECIFIC_SET_HDMI_ENABLE, params, sizeof(params));
}

/* Locate the GPU's sibling function-1 HDA audio PCI device (if present) so
 * runtime PM keeps it awake while RM writes the ELD buffer (matching stock
 * nvkms-hdmi.c:RmSetELDAudioCaps + NV2080_CTRL_CMD_OS_UNIX_AUDIO_DYNAMIC_POWER). */
static struct pci_dev *kms_hda_sibling_get(struct nv_rs_kms_device *dev)
{
	struct device *os_dev;
	struct pci_dev *gpu_pdev, *hda_pdev;

	if (!dev || !dev->caps.os_device_ptr)
		return NULL;
	os_dev = (struct device *)dev->caps.os_device_ptr;
	if (!dev_is_pci(os_dev))
		return NULL;
	gpu_pdev = to_pci_dev(os_dev);
	if (!gpu_pdev->bus)
		return NULL;
	hda_pdev = pci_get_slot(gpu_pdev->bus,
				PCI_DEVFN(PCI_SLOT(gpu_pdev->devfn), 1));
	if (!hda_pdev)
		return NULL;
	if ((hda_pdev->class >> 8) != PCI_CLASS_MULTIMEDIA_HD_AUDIO) {
		pci_dev_put(hda_pdev);
		return NULL;
	}
	return hda_pdev;
}

/* Issues NV0073_CTRL_CMD_SPECIFIC_SET_HDMI_AUDIO_MUTESTREAM (0x00730275, 12 bytes,
 * ctrl0073specific.h: u8 subDeviceInstance, pad[3], u32 displayId, u8 mute, pad[3]). */
static u32 kms_set_hdmi_audio_mute_gsp(struct nv_rs_kms_device *dev,
				       u32 dpy_id, bool mute)
{
	u8 params[12];

	if (!dev || !dev->h_client || dpy_id == 0)
		return 0;
	memset(params, 0, sizeof(params));
	memcpy(params + 4, &dpy_id, sizeof(dpy_id));
	params[8] = mute ? 1U : 0U;
	return kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
			      NV0073_CMD_SPECIFIC_SET_HDMI_AUDIO_MUTESTREAM,
			      params, sizeof(params));
}

/* Issues NV0073_CTRL_CMD_DP_SET_AUDIO_MUTESTREAM (0x00731359, 12 bytes,
 * ctrl0073dp.h: u32 subDeviceInstance, u32 displayId, u32 mute). */
static u32 kms_set_dp_audio_mute_gsp(struct nv_rs_kms_device *dev,
				     u32 dpy_id, bool mute)
{
	u32 params[3];

	if (!dev || !dev->h_client || dpy_id == 0)
		return 0;
	params[0] = 0U;
	params[1] = dpy_id;
	params[2] = mute ? 1U : 0U;
	return kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
			      NV0073_CMD_DP_SET_AUDIO_MUTESTREAM,
			      params, sizeof(params));
}

/* Issues NV0073_CTRL_CMD_DFP_SET_AUDIO_ENABLE (0x00731150, 12 bytes,
 * ctrl0073dfp.h: u32 subDeviceInstance, u32 displayId, u8 enable, pad[3]). */
static u32 kms_set_dfp_audio_enable_gsp(struct nv_rs_kms_device *dev,
					u32 dpy_id, bool enable)
{
	u8 params[12];

	if (!dev || !dev->h_client || dpy_id == 0)
		return 0;
	memset(params, 0, sizeof(params));
	memcpy(params + 4, &dpy_id, sizeof(dpy_id));
	params[8] = enable ? 1U : 0U;
	return kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
			      NV0073_CMD_DFP_SET_AUDIO_ENABLE,
			      params, sizeof(params));
}

/* Issues NV0073_CTRL_CMD_DFP_SET_ELD_AUDIO_CAPS (0x00731144, 120 bytes,
 * ctrl0073dfp.h: subDeviceInstance, displayId, numELDSize, bufferELD[96],
 * maxFreqSupported, ctrl(bit0=PD, bit1=ELDV), deviceEntry). */
static u32 kms_set_eld_audio_caps_gsp(struct nv_rs_kms_device *dev, u32 dpy_id,
				      const u8 *eld, u32 eld_len, u32 max_freq,
				      u32 ctrl, u32 device_entry)
{
	u8 params[120];
	struct pci_dev *hda_pdev;
	u32 clamped_len = min_t(u32, eld_len, NV_RS_KMS_ELD_MAX_BYTES);
	u32 st;

	if (!dev || !dev->h_client || dpy_id == 0)
		return 0;
	memset(params, 0, sizeof(params));
	/* +0x00 subDeviceInstance = 0 */
	memcpy(params + 0x04, &dpy_id, sizeof(dpy_id));
	if ((ctrl & 0x2U) && eld && clamped_len > 0U) {
		memcpy(params + 0x08, &clamped_len, sizeof(clamped_len));
		memcpy(params + 0x0c, eld, clamped_len);
		memcpy(params + 0x6c, &max_freq, sizeof(max_freq));
	}
	memcpy(params + 0x70, &ctrl, sizeof(ctrl));
	memcpy(params + 0x74, &device_entry, sizeof(device_entry));

	hda_pdev = kms_hda_sibling_get(dev);
	if (hda_pdev) {
		int pm_rc = pm_runtime_resume_and_get(&hda_pdev->dev);

		if (pm_rc < 0) {
			pci_dev_put(hda_pdev);
			return 0x00000059U; /* NV_ERR_OPERATING_SYSTEM */
		}
	}

	st = kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
			    NV0073_CMD_DFP_SET_ELD_AUDIO_CAPS,
			    params, sizeof(params));

	if (hda_pdev) {
		pm_runtime_put_autosuspend(&hda_pdev->dev);
		pci_dev_put(hda_pdev);
	}
	return st;
}

static void kms_audio_disable_head(struct nv_rs_kms_device *dev,
				   struct nv_rs_kms_head_state *hs,
				   bool pre_modeset)
{
	u32 dpy_id, conn_type, mask;

	if (!dev || !hs)
		return;
	if (hs->hw_audio_active && hs->hw_audio_dpy_id != 0U) {
		hs->hw_audio_cleanup_dpy_id = hs->hw_audio_dpy_id;
		hs->hw_audio_cleanup_conn_type = hs->hw_audio_conn_type;
		hs->hw_audio_cleanup_mask |= NV_KMS_AUDIO_CLEANUP_ELD |
					     NV_KMS_AUDIO_CLEANUP_MUTE;
		if (hs->hw_audio_conn_type == NV_RS_KMS_CONN_DP)
			hs->hw_audio_cleanup_mask |= NV_KMS_AUDIO_CLEANUP_DP_DISABLE;
		hs->hw_audio_active = false;
		hs->hw_audio_dpy_id = 0U;
		hs->hw_audio_conn_type = NV_RS_KMS_CONN_UNKNOWN;
		hs->hw_audio_eld_len = 0U;
		hs->hw_audio_max_freq = 0U;
	}

	mask = hs->hw_audio_cleanup_mask;
	dpy_id = hs->hw_audio_cleanup_dpy_id;
	conn_type = hs->hw_audio_cleanup_conn_type;
	if (mask == 0U || dpy_id == 0U)
		return;

	/* Stock nvkms-hdmi.c:nvHdmiDpEnableDisableAudio(FALSE): invalidate ELD
	 * first (PD=1,ELDV=0 pre-modeset or PD=0,ELDV=0 on power-off/detach),
	 * then mute/disable stream on DP or mute stream on HDMI. Clear each
	 * pending bit only once RM confirms it so failed controls are retried.
	 * During pre-modeset (`pre_modeset == true`), PD stays asserted (ctrl=1),
	 * so retain NV_KMS_AUDIO_CLEANUP_ELD until either kms_audio_enable_head
	 * succeeds or a final disable sends ctrl=0 (PD=0,ELDV=0). */
	if ((mask & NV_KMS_AUDIO_CLEANUP_ELD) &&
	    kms_set_eld_audio_caps_gsp(dev, dpy_id, NULL, 0U, 0U,
				       pre_modeset ? 0x1U : 0x0U, 0U) == 0U &&
	    !pre_modeset)
		mask &= ~NV_KMS_AUDIO_CLEANUP_ELD;

	if (conn_type == NV_RS_KMS_CONN_DP) {
		if ((mask & NV_KMS_AUDIO_CLEANUP_MUTE) &&
		    kms_set_dp_audio_mute_gsp(dev, dpy_id, true) == 0U)
			mask &= ~NV_KMS_AUDIO_CLEANUP_MUTE;
		if ((mask & NV_KMS_AUDIO_CLEANUP_DP_DISABLE) &&
		    kms_set_dfp_audio_enable_gsp(dev, dpy_id, false) == 0U)
			mask &= ~NV_KMS_AUDIO_CLEANUP_DP_DISABLE;
	} else if (conn_type == NV_RS_KMS_CONN_HDMI) {
		if ((mask & NV_KMS_AUDIO_CLEANUP_MUTE) &&
		    kms_set_hdmi_audio_mute_gsp(dev, dpy_id, true) == 0U)
			mask &= ~NV_KMS_AUDIO_CLEANUP_MUTE;
		mask &= ~NV_KMS_AUDIO_CLEANUP_DP_DISABLE;
	} else {
		mask = 0U;
	}

	hs->hw_audio_cleanup_mask = mask;
	if (mask == 0U) {
		hs->hw_audio_cleanup_dpy_id = 0U;
		hs->hw_audio_cleanup_conn_type = NV_RS_KMS_CONN_UNKNOWN;
	}
}

static void kms_audio_enable_head(struct nv_rs_kms_device *dev, u32 head,
				  struct nv_rs_kms_head_state *hs,
				  const struct nv_rs_kms_head_commit *commit)
{
	u32 st_stream = 0U, st_eld = 0U, progressed_mask = 0U;
	u32 max_freq, i;

	if (!dev || !hs || !commit || commit->dpy_id == 0U)
		return;
	if (commit->audio_eld_len == 0U ||
	    (commit->connector_type != NV_RS_KMS_CONN_HDMI &&
	     commit->connector_type != NV_RS_KMS_CONN_DP)) {
		/* Incoming commit owns commit->dpy_id without audio: drain or adopt
		 * any leftover display-scoped audio obligations from other heads so
		 * later disables on this head do not leave them orphaned. */
		for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
			struct nv_rs_kms_head_state *other = &dev->heads[i];

			if (other == hs)
				continue;
			if ((other->hw_audio_active &&
			     other->hw_audio_dpy_id == commit->dpy_id) ||
			    (other->hw_audio_cleanup_mask != 0U &&
			     other->hw_audio_cleanup_dpy_id == commit->dpy_id)) {
				kms_audio_disable_head(dev, other, false);
				if (other->hw_audio_cleanup_mask != 0U &&
				    other->hw_audio_cleanup_dpy_id == commit->dpy_id &&
				    (hs->hw_audio_cleanup_mask == 0U ||
				     hs->hw_audio_cleanup_dpy_id == commit->dpy_id)) {
					hs->hw_audio_cleanup_dpy_id = other->hw_audio_cleanup_dpy_id;
					hs->hw_audio_cleanup_conn_type =
						other->hw_audio_cleanup_conn_type;
					hs->hw_audio_cleanup_mask |= other->hw_audio_cleanup_mask;
					other->hw_audio_cleanup_mask = 0U;
					other->hw_audio_cleanup_dpy_id = 0U;
					other->hw_audio_cleanup_conn_type = NV_RS_KMS_CONN_UNKNOWN;
				}
			}
		}
		return;
	}

	if ((hs->hw_audio_active && hs->hw_audio_dpy_id != commit->dpy_id) ||
	    (hs->hw_audio_cleanup_mask != 0U &&
	     hs->hw_audio_cleanup_dpy_id != commit->dpy_id)) {
		kms_audio_disable_head(dev, hs, false);
		/* Keep unresolved cleanup associated with the previous display
		 * rather than overwriting its display ID or clearing source heads. */
		if (hs->hw_audio_cleanup_mask != 0U &&
		    hs->hw_audio_cleanup_dpy_id != commit->dpy_id)
			return;
	}

	/* Retiring/handing off the same connector to another head transfers any active
	 * or pending cleanup obligations to this head before clearing the previous head,
	 * so an immediate enable failure here never drops outstanding teardown work. */
	for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
		struct nv_rs_kms_head_state *other = &dev->heads[i];

		if (other == hs)
			continue;
		if (other->hw_audio_active && other->hw_audio_dpy_id == commit->dpy_id) {
			progressed_mask |= NV_KMS_AUDIO_CLEANUP_ELD | NV_KMS_AUDIO_CLEANUP_MUTE;
			if (other->hw_audio_conn_type == NV_RS_KMS_CONN_DP)
				progressed_mask |= NV_KMS_AUDIO_CLEANUP_DP_DISABLE;
			other->hw_audio_active = false;
			other->hw_audio_dpy_id = 0U;
			other->hw_audio_conn_type = NV_RS_KMS_CONN_UNKNOWN;
			other->hw_audio_eld_len = 0U;
			other->hw_audio_max_freq = 0U;
		}
		if (other->hw_audio_cleanup_mask != 0U &&
		    other->hw_audio_cleanup_dpy_id == commit->dpy_id) {
			progressed_mask |= other->hw_audio_cleanup_mask;
			other->hw_audio_cleanup_mask = 0U;
			other->hw_audio_cleanup_dpy_id = 0U;
			other->hw_audio_cleanup_conn_type = NV_RS_KMS_CONN_UNKNOWN;
		}
	}

	/* If this display already had active audio (e.g. live ELD refresh), retain
	 * full teardown obligations if the refresh fails partway through. */
	if (hs->hw_audio_active && hs->hw_audio_dpy_id == commit->dpy_id) {
		progressed_mask |= NV_KMS_AUDIO_CLEANUP_ELD | NV_KMS_AUDIO_CLEANUP_MUTE;
		if (hs->hw_audio_conn_type == NV_RS_KMS_CONN_DP)
			progressed_mask |= NV_KMS_AUDIO_CLEANUP_DP_DISABLE;
	}

	max_freq = (commit->audio_max_freq >= 1U && commit->audio_max_freq <= 7U) ?
		   (u32)commit->audio_max_freq : 3U;

	/* Stock nvkms-hdmi.c:nvHdmiDpEnableDisableAudio(TRUE): unmute/enable
	 * audio stream, then push ELD with PD=1 | ELDV=1 (0x3). Mark audio
	 * active only after every required control succeeds; record any
	 * partial progress in hw_audio_cleanup_mask so teardown/retries undo it. */
	if (commit->connector_type == NV_RS_KMS_CONN_HDMI) {
		st_stream = kms_set_hdmi_audio_mute_gsp(dev, commit->dpy_id, false);
		if (st_stream == 0U)
			progressed_mask |= NV_KMS_AUDIO_CLEANUP_MUTE;
	} else {
		u32 st_en = kms_set_dfp_audio_enable_gsp(dev, commit->dpy_id, true);

		if (st_en == 0U) {
			progressed_mask |= NV_KMS_AUDIO_CLEANUP_DP_DISABLE;
			st_stream = kms_set_dp_audio_mute_gsp(dev, commit->dpy_id, false);
			if (st_stream == 0U)
				progressed_mask |= NV_KMS_AUDIO_CLEANUP_MUTE;
		} else {
			st_stream = st_en;
		}
	}

	if (st_stream == 0U) {
		st_eld = kms_set_eld_audio_caps_gsp(dev, commit->dpy_id,
						    commit->audio_eld,
						    commit->audio_eld_len,
						    max_freq, 0x3U, 0U);
		if (st_eld == 0U)
			progressed_mask |= NV_KMS_AUDIO_CLEANUP_ELD;
	}

	if (st_stream == 0U && st_eld == 0U) {
		hs->hw_audio_active = true;
		hs->hw_audio_dpy_id = commit->dpy_id;
		hs->hw_audio_conn_type = commit->connector_type;
		hs->hw_audio_eld_len = min_t(u8, commit->audio_eld_len,
					     (u8)NV_RS_KMS_ELD_MAX_BYTES);
		memcpy(hs->hw_audio_eld, commit->audio_eld, hs->hw_audio_eld_len);
		hs->hw_audio_max_freq = (u8)max_freq;
		if (hs->hw_audio_cleanup_dpy_id == commit->dpy_id) {
			hs->hw_audio_cleanup_mask = 0U;
			hs->hw_audio_cleanup_dpy_id = 0U;
			hs->hw_audio_cleanup_conn_type = NV_RS_KMS_CONN_UNKNOWN;
		}
		pr_info("nvidia_rs_modeset: head %u %s audio ELD programmed (dpy=0x%x max_freq=%u)\n",
			head,
			commit->connector_type == NV_RS_KMS_CONN_DP ? "DP" : "HDMI",
			commit->dpy_id, max_freq);
	} else {
		hs->hw_audio_active = false;
		hs->hw_audio_dpy_id = 0U;
		hs->hw_audio_conn_type = NV_RS_KMS_CONN_UNKNOWN;
		hs->hw_audio_eld_len = 0U;
		hs->hw_audio_max_freq = 0U;
		if (progressed_mask != 0U) {
			hs->hw_audio_cleanup_dpy_id = commit->dpy_id;
			hs->hw_audio_cleanup_conn_type = commit->connector_type;
			hs->hw_audio_cleanup_mask |= progressed_mask;
		}
		pr_warn_ratelimited("nvidia_rs_modeset: head %u %s audio enable failed (dpy=0x%x stream_rc=0x%x eld_rc=0x%x)\n",
				    head,
				    commit->connector_type == NV_RS_KMS_CONN_DP ? "DP" : "HDMI",
				    commit->dpy_id, st_stream, st_eld);
	}
}

/* Issues NV0073_CTRL_CMD_SPECIFIC_OR_GET_INFO (0x0073028b, 56 bytes, REA _nv003197kms)
 * to discover the board-wired SOR sublink protocol (SINGLE_TMDS_A/B, DUAL_TMDS, DP_A/B).
 * Promotes HDMI whose effective TMDS character clock (`pclk * bpc / 8`) exceeds 600 MHz
 * to SOR_PROTOCOL_HDMI_FRL (0xc). */
static u32 kms_query_or_protocol_gsp(struct nv_rs_kms_device *dev, u32 dpy_id,
				     u32 conn_type, u64 tmds_hz)
{
	u8 params[56];
	u32 proto = kms_sor_protocol_for_conn(conn_type);

	if (conn_type == NV_RS_KMS_CONN_HDMI && tmds_hz > 600000000ULL)
		return NVDISP_SOR_PROTO_HDMI_FRL;

	if (!dev || !dev->h_client || dpy_id == 0)
		return proto;

	memset(params, 0, sizeof(params));
	memcpy(params + 0x04, &dpy_id, sizeof(dpy_id));
	if (kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
			   NV0073_CMD_SPECIFIC_OR_GET_INFO, params, sizeof(params)) == 0) {
		u32 or_type = 0, or_proto = 0;

		memcpy(&or_type, params + 0x0c, sizeof(or_type));
		memcpy(&or_proto, params + 0x10, sizeof(or_proto));
		if (or_type == 2U) { /* SOR */
			switch (or_proto) {
			case NVDISP_SOR_PROTO_SINGLE_TMDS_A:
			case NVDISP_SOR_PROTO_SINGLE_TMDS_B:
			case NVDISP_SOR_PROTO_DUAL_TMDS:
			case NVDISP_SOR_PROTO_DP_A:
			case NVDISP_SOR_PROTO_DP_B:
				proto = or_proto;
				break;
			default:
				break;
			}
		}
	}
	return proto;
}

/* Issues NV0073_CTRL_CMD_SPECIFIC_SET_HDMI_FRL_CONFIG (0x0073029a, 16 bytes)
 * to train an HDMI 2.1 FRL link for >600 MHz effective TMDS clocks (4K@120/144Hz, 10bpc, 8K).
 * Returns true if FRL training succeeded. */
static bool kms_train_hdmi_frl_gsp(struct nv_rs_kms_device *dev, u32 dpy_id, u64 eff_pclk_hz)
{
	u8 params[16];
	u32 frl_rate;

	if (!dev || !dev->h_client || dpy_id == 0)
		return false;
	/* Effective 24bpp-equivalent pixel clock (`pclk * bpc / 8`) vs 4-lane FRL usable rate:
	 * 4L@6G (~21.3G) ~880M, 4L@8G (~28.4G) ~1180M, 4L@10G (~35.5G) ~1480M, 4L@12G (~42.6G). */
	if (eff_pclk_hz > 1480000000ULL)
		frl_rate = 6U; /* 4 lanes @ 12 Gbps (48G) */
	else if (eff_pclk_hz > 1180000000ULL)
		frl_rate = 5U; /* 4 lanes @ 10 Gbps (40G) */
	else if (eff_pclk_hz > 880000000ULL)
		frl_rate = 4U; /* 4 lanes @ 8 Gbps (32G) */
	else
		frl_rate = 3U; /* 4 lanes @ 6 Gbps (24G) */
	memset(params, 0, sizeof(params));
	memcpy(params + 0x04, &dpy_id, sizeof(dpy_id));
	memcpy(params + 0x08, &frl_rate, sizeof(frl_rate));
	return kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
			      NV0073_CMD_SPECIFIC_SET_HDMI_FRL_CFG,
			      params, sizeof(params)) == 0;
}

/* Issues NV5070_CTRL_CMD_SET_SOR_FLUSH_MODE (0x50700457, 20 bytes, ctrl5070or.h)
 * around DisplayPort link training. Exiting flush mode MUST set bImmediate=1 (+0x09)
 * because RM does not support exit flush in LoadV mode. */
static bool kms_set_sor_flush_mode_gsp(struct nv_rs_kms_device *dev, u32 sor,
				       u32 head, bool enable)
{
	u8 params[20];
	u32 head_mask = (head < NV_RS_KMS_MAX_HEADS) ? (1U << head) : 0U;

	if (!dev || !dev->h_client)
		return false;
	memset(params, 0, sizeof(params));
	memcpy(params + 0x04, &sor, sizeof(sor));
	params[0x08] = enable ? 1U : 0U;
	params[0x09] = enable ? 0U : 1U; /* bImmediate=1 required on flush exit */
	memcpy(params + 0x0c, &head_mask, sizeof(head_mask));
	return kms_rm_control(dev->h_client, NV_KMS_H_NVDISPLAY,
			      NV5070_CMD_SET_SOR_FLUSH_MODE, params, sizeof(params)) == 0;
}

static bool kms_dp2x_uhbr_has_rate(u32 uhbr_mask, u32 lanes, u64 req_mbps)
{
	if (lanes != 1U && lanes != 2U && lanes != 4U)
		return false;
	if ((uhbr_mask & 0x1U) && req_mbps <= (38680ULL * lanes) / 4ULL)
		return true;
	if ((uhbr_mask & 0x2U) && req_mbps <= (52220ULL * lanes) / 4ULL)
		return true;
	if ((uhbr_mask & 0x4U) && req_mbps <= (77370ULL * lanes) / 4ULL)
		return true;
	return false;
}

/* Issues 4-stage NV0073_CTRL_CMD_DP2X_LINK_TRAINING_CTRL (0x00731383, 24 bytes) for
 * Blackwell RTX 50 DP 2.1 UHBR10 / UHBR13.5 / UHBR20 (128b/132b channel coding).
 * Tries each GPU-supported UHBR rate that carries req_mbps on `lanes` in ascending
 * order so a sink lacking an intermediate rate (e.g. UHBR13.5) cleanly falls through
 * to a higher mutually supported rate (e.g. UHBR20). Checks both RM control status
 * and the reply `err` field (+0x14) after every stage. Returns true only when SOR
 * flush entry, all four training stages for a candidate rate, and SOR flush exit succeed. */
static bool kms_train_dp2x_uhbr_gsp(struct nv_rs_kms_device *dev, u32 dpy_id,
				    u32 sor, u32 head, u32 lanes, u64 req_mbps,
				    u32 uhbr_mask)
{
	static const struct {
		u32 mask_bit;
		u32 bw_code;
		u64 max_mbps;
	} uhbr_rates[3] = {
		{ 0x1U, 0x0aU, 38680ULL }, /* UHBR10.0 (~38680 Mbps usable, 4 lanes) */
		{ 0x2U, 0x0bU, 52220ULL }, /* UHBR13.5 (~52220 Mbps usable, 4 lanes) */
		{ 0x4U, 0x0cU, 77370ULL }, /* UHBR20.0 (~77370 Mbps usable, 4 lanes) */
	};
	static const u32 stages[4] = {
		0x00000003U, /* SETTING_TRUE | SET_PRE_LT  (1 << 1) */
		0x00000005U, /* SETTING_TRUE | SET_CHNL_EQ (2 << 1) */
		0x00000007U, /* SETTING_TRUE | SET_CDS     (3 << 1) */
		0x00000009U, /* SETTING_TRUE | SET_POST_LT (4 << 1) */
	};
	bool has_candidate = false;
	bool trained = false;
	bool flush_ok;
	u32 c, i;

	if (lanes != 1U && lanes != 2U && lanes != 4U)
		return false;

	for (c = 0; c < ARRAY_SIZE(uhbr_rates); c++) {
		if ((uhbr_mask & uhbr_rates[c].mask_bit) &&
		    req_mbps <= (uhbr_rates[c].max_mbps * lanes) / 4ULL) {
			has_candidate = true;
			break;
		}
	}
	if (!has_candidate)
		return false;

	if (!kms_set_sor_flush_mode_gsp(dev, sor, head, true))
		return false;

	for (c = 0; c < ARRAY_SIZE(uhbr_rates); c++) {
		u32 data;
		bool stage_ok = true;

		if (!(uhbr_mask & uhbr_rates[c].mask_bit) ||
		    req_mbps > (uhbr_rates[c].max_mbps * lanes) / 4ULL)
			continue;

		data = ((uhbr_rates[c].bw_code & 0xfU) << 4) | (lanes & 0xfU);
		for (i = 0; i < ARRAY_SIZE(stages); i++) {
			u8 params[24];
			u32 cmd = stages[i];
			u32 st, err = 0;

			memset(params, 0, sizeof(params));
			memcpy(params + 0x04, &dpy_id, sizeof(dpy_id));
			memcpy(params + 0x08, &cmd, sizeof(cmd));
			memcpy(params + 0x0c, &data, sizeof(data));
			st = kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
					    NV0073_CMD_DP2X_LINK_TRAINING_CTRL,
					    params, sizeof(params));
			memcpy(&err, params + 0x14, sizeof(err));
			if (st != 0 || err != 0) {
				stage_ok = false;
				break;
			}
		}
		if (stage_ok) {
			trained = true;
			break;
		}
	}

	flush_ok = kms_set_sor_flush_mode_gsp(dev, sor, head, false);
	return trained && flush_ok;
}

static inline u32 kms_dp_get_caps_param_size(const struct nv_rs_kms_device *dev)
{
	return (dev && (dev->caps.rm_abi_flags & NV_RS_KMS_ABI_FLAG_GMC)) ?
		NV0073_DP_GET_CAPS_SIZE_620 : NV0073_DP_GET_CAPS_SIZE_580;
}

static inline u32 kms_system_get_active_param_size(const struct nv_rs_kms_device *dev)
{
	return (dev && (dev->caps.rm_abi_flags & NV_RS_KMS_ABI_FLAG_GMC)) ?
		NV0073_SYSTEM_GET_ACTIVE_SIZE_620 : NV0073_SYSTEM_GET_ACTIVE_SIZE_580;
}

/* Queries NV0073_CTRL_CMD_DP_GET_CAPS (0x00731369), trying the R620+ 64-byte layout
 * first and falling back to the R580 60-byte layout so both GSP-RM ABIs succeed. */
static bool kms_query_dp_caps_gsp(struct nv_rs_kms_device *dev, u32 sor,
				  u8 caps_out[NV0073_DP_GET_CAPS_SIZE_620],
				  u32 *out_len)
{
	static const u32 sizes[2] = {
		NV0073_DP_GET_CAPS_SIZE_620,
		NV0073_DP_GET_CAPS_SIZE_580,
	};
	u32 i;

	if (!dev || !dev->h_client || !caps_out || !out_len)
		return false;

	for (i = 0; i < ARRAY_SIZE(sizes); i++) {
		memset(caps_out, 0, NV0073_DP_GET_CAPS_SIZE_620);
		memcpy(caps_out + 0x04, &sor, sizeof(sor));
		if (kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
				   NV0073_CMD_DP_GET_CAPS, caps_out,
				   sizes[i]) == 0) {
			*out_len = sizes[i];
			return true;
		}
	}
	*out_len = 0U;
	return false;
}

/* Native DP AUX read/write via NV0073_CTRL_CMD_DP_AUXCH_CTRL (0x00731341, 48 bytes).
 * Stock dp_evoadapter.cpp:1100 passes 0-based `size = len - 1` on input and receives
 * 1-based bytes completed on output (`replyType == 0` = ACK). */
static bool kms_dp_aux_transfer_gsp(struct nv_rs_kms_device *dev, u32 dpy_id,
				    u32 addr, u8 *data, u32 len, bool is_write)
{
	u8 params[48];
	u32 done = 0U;

	if (!dev || !dev->h_client || dpy_id == 0 || !data || len == 0 || len > 16U)
		return false;

	/* Per ctrl0073dp.h:113, sinks may return fewer bytes than requested; advance
	 * through remaining chunks until all `len` bytes complete. */
	while (done < len) {
		u32 chunk = len - done;
		u32 attempt;
		u32 got = 0U;

		for (attempt = 0; attempt < 5U; attempt++) {
			u32 cmd = is_write ? NV0073_DP_AUXCH_CMD_NATIVE_WRITE
					   : NV0073_DP_AUXCH_CMD_NATIVE_READ;
			u32 sz_in = chunk - 1U;
			u32 cur_addr = addr + done;
			u32 sz_out = 0U, reply_type = 0xffU, retry_ms = 0U;
			u32 st;

			memset(params, 0, sizeof(params));
			memcpy(params + 0x04, &dpy_id, sizeof(dpy_id));
			memcpy(params + 0x0c, &cmd, sizeof(cmd));
			memcpy(params + 0x10, &cur_addr, sizeof(cur_addr));
			if (is_write)
				memcpy(params + 0x14, data + done, chunk);
			memcpy(params + 0x24, &sz_in, sizeof(sz_in));

			st = kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
					    NV0073_CMD_DP_AUXCH_CTRL, params,
					    sizeof(params));
			memcpy(&sz_out, params + 0x24, sizeof(sz_out));
			memcpy(&reply_type, params + 0x28, sizeof(reply_type));
			memcpy(&retry_ms, params + 0x2c, sizeof(retry_ms));

			if (st == 0 && (reply_type & 0xfU) == 0U && sz_out > 0U) {
				if (sz_out > chunk)
					sz_out = chunk;
				if (!is_write)
					memcpy(data + done, params + 0x14, sz_out);
				got = sz_out;
				break;
			}
			/* Stock dp_evoadapter.cpp:1152-1164 treats NV_ERR_TIMEOUT as AUX defer/retry
			 * alongside NV_ERR_BUSY_RETRY and NV_ERR_TIMEOUT_RETRY; stop on hard errors. */
			if (st != 0U && st != NV_ERR_BUSY_RETRY &&
			    st != NV_ERR_TIMEOUT && st != NV_ERR_TIMEOUT_RETRY) {
				pr_warn("nvidia_rs_modeset: DP AUX %s addr=0x%x len=%u dpy=0x%x failed st=0x%x reply=0x%x sz=%u\n",
					is_write ? "wr" : "rd", cur_addr, chunk, dpy_id,
					st, reply_type, sz_out);
				return false;
			}
			if (retry_ms > 0U && attempt + 1U < 5U) {
				if (retry_ms > 50U)
					retry_ms = 50U;
				msleep(retry_ms);
			}
		}
		if (got == 0U) {
			pr_warn("nvidia_rs_modeset: DP AUX %s addr=0x%x len=%u dpy=0x%x exhausted retries\n",
				is_write ? "wr" : "rd", addr + done, chunk, dpy_id);
			return false;
		}
		done += got;
	}
	return true;
}

/* Issues NV0073_CTRL_CMD_DP_CONFIGURE_FEC (0x0073137a, 12 bytes, dp_connectorimpl.cpp:7350). */
static bool kms_dp_configure_fec_gsp(struct nv_rs_kms_device *dev, u32 dpy_id,
				     bool enable)
{
	u8 params[12];

	if (!dev || !dev->h_client || dpy_id == 0)
		return false;
	memset(params, 0, sizeof(params));
	memcpy(params + 0x04, &dpy_id, sizeof(dpy_id));
	params[0x08] = enable ? 1U : 0U;
	return kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
			      NV0073_CMD_DP_CONFIGURE_FEC, params,
			      sizeof(params)) == 0;
}

/* Writes Sink DPCD 0x00160 (DSC_ENABLE: bit 0 = DECOMPRESSION_ENABLE, dp_deviceimpl.cpp:3069). */
static bool kms_dp_set_sink_dsc_enable_gsp(struct nv_rs_kms_device *dev,
					   u32 dpy_id, bool enable)
{
	u8 val = enable ? 0x01U : 0x00U;

	return kms_dp_aux_transfer_gsp(dev, dpy_id, NV_DPCD14_DSC_ENABLE,
				       &val, 1U, true);
}

/* Clears Sink DPCD 0x00120 (FEC_CONFIGURATION: bit 0 = FEC_READY, dpcd14.h:257)
 * set by RM when NV0073_CTRL_CMD_DP_CTRL runs with ENABLE_FEC_TRUE. */
static bool kms_dp_clear_sink_fec_ready_gsp(struct nv_rs_kms_device *dev, u32 dpy_id)
{
	u8 val = 0x00U;

	return kms_dp_aux_transfer_gsp(dev, dpy_id, NV_DPCD14_FEC_CONFIGURATION,
				       &val, 1U, true);
}

/* Return codes for kms_dp_read_rx_link_caps_gsp():
 *   KMS_DP_RX_CAPS_OK          ( 1): verified base or extended DPCD caps in rx_caps[2].
 *   KMS_DP_RX_CAPS_UNAVAILABLE ( 0): host AUX cap read unavailable (0x0000E unreadable or
 *                                    base 0x00001..0x00002 unreadable); preserve merge-base
 *                                    RM uncompressed DP_CTRL path, never trust base caps when
 *                                    0x0000E failed, and disallow DSC.
 *   KMS_DP_RX_CAPS_EXT_FAILED  (-1): sink advertised 0x0000E[7] and 0x02201..0x02202 failed;
 *                                    abort training rather than falling back or assuming 4 lanes. */
#define KMS_DP_RX_CAPS_EXT_FAILED  (-1)
#define KMS_DP_RX_CAPS_UNAVAILABLE 0
#define KMS_DP_RX_CAPS_OK          1

/* Reads Sink MAX_LINK_RATE and MAX_LANE_COUNT from the Extended Receiver Capability block
 * (DPCD 0x02201..0x02202) when DPCD 0x0000E[7] (TRAINING_AUX_RD_INTERVAL
 * EXTENDED_RECEIVER_CAPABILITY_FIELD_PRESENT; dpcd14.h:40, dp_configcaps.cpp:194-216) is set,
 * and from the base DPCD block (0x00001..0x00002) ONLY after 0x0000E succeeds with bit 7 clear. */
static int kms_dp_read_rx_link_caps_gsp(struct nv_rs_kms_device *dev, u32 dpy_id,
					u8 rx_caps[2])
{
	u8 aux_rd_int = 0U;

	if (!kms_dp_aux_transfer_gsp(dev, dpy_id, NV_DPCD14_TRAINING_AUX_RD_INTERVAL,
				     &aux_rd_int, 1U, false))
		return KMS_DP_RX_CAPS_UNAVAILABLE;
	if ((aux_rd_int & NV_DPCD14_EXTENDED_RX_CAP_BIT) != 0U) {
		return kms_dp_aux_transfer_gsp(dev, dpy_id,
					       NV_DPCD14_EXTENDED_MAX_LINK_RATE,
					       rx_caps, 2U, false) ?
		       KMS_DP_RX_CAPS_OK : KMS_DP_RX_CAPS_EXT_FAILED;
	}
	return kms_dp_aux_transfer_gsp(dev, dpy_id, NV_DPCD_MAX_LINK_RATE,
				       rx_caps, 2U, false) ?
	       KMS_DP_RX_CAPS_OK : KMS_DP_RX_CAPS_UNAVAILABLE;
}

/* Issues NV0073_CTRL_CMD_DP_SET_MANUAL_DISPLAYPORT (0x00731365, 4 bytes; stock
 * dp_evoadapter.cpp:162-165). GSP-RM requires pDisp->bManualDisplayPort == 1 before
 * accepting NV0073_CTRL_CMD_DP_CONFIG_STREAM (0x00731362); otherwise headConfigDpStream
 * rejects it with NV_ERR_ILLEGAL_ACTION (0x16). Once enabled, RM disables automatic DP
 * watermark programming so every DP 1.4a SST stream (both DSC and uncompressed) must be
 * configured via 0x00731362. */
static bool kms_enable_dp_manual_mode_gsp(struct nv_rs_kms_device *dev)
{
	u32 subdev = 0U;
	u32 st;

	if (!dev || !dev->h_client)
		return false;
	if (dev->dp_manual_enabled)
		return true;
	st = kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
			    NV0073_CMD_DP_SET_MANUAL_DISPLAYPORT,
			    &subdev, sizeof(subdev));
	if (st == 0U) {
		dev->dp_manual_enabled = true;
		return true;
	}
	pr_warn("nvidia_rs_modeset: DP_SET_MANUAL_DISPLAYPORT (0x00731365) failed st=0x%x\n", st);
	return false;
}

/* Issues NV0073_CTRL_CMD_DP_CONFIG_STREAM (0x00731362, 84 bytes, dp_connectorimpl.cpp:8045)
 * for Single-Stream Transport (SST) DSC and uncompressed TU/watermark/HBlankSym/VBlankSym
 * overrides. */
static bool kms_dp_config_stream_sst_gsp(struct nv_rs_kms_device *dev, u32 head,
					 u32 sor, u32 sor_proto,
					 u32 tu_size, u32 watermark,
					 u32 hblank_sym, u32 vblank_sym,
					 bool dual_mode, u32 *out_st)
{
	u8 params[84];
	u32 dp_link = (sor_proto == NVDISP_SOR_PROTO_DP_B) ? 1U : 0U;
	u32 color_fmt = 0U; /* RGB */
	u32 st;

	if (out_st)
		*out_st = 0xffffffffU;
	if (!dev || !dev->h_client)
		return false;
	memset(params, 0, sizeof(params));
	memcpy(params + 0x04, &head, sizeof(head));
	memcpy(params + 0x08, &sor, sizeof(sor));
	memcpy(params + 0x0c, &dp_link, sizeof(dp_link));
	params[0x10] = 1U; /* bEnableOverride = TRUE */
	params[0x11] = 0U; /* bMST = FALSE (SST) */
	memcpy(params + 0x18, &hblank_sym, sizeof(hblank_sym));
	memcpy(params + 0x1c, &vblank_sym, sizeof(vblank_sym));
	memcpy(params + 0x20, &color_fmt, sizeof(color_fmt));
	params[0x24] = dual_mode ? 1U : 0U; /* bEnableTwoHeadOneOr */
	params[0x44] = 1U; /* SST.bEnhancedFraming = TRUE */
	memcpy(params + 0x48, &tu_size, sizeof(tu_size));
	memcpy(params + 0x4c, &watermark, sizeof(watermark));
	st = kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
			    NV0073_CMD_DP_CONFIG_STREAM, params,
			    sizeof(params));
	if (out_st)
		*out_st = st;
	return st == 0U;
}

static u32 kms_dp14_norm_link_bw(u8 raw)
{
	if (raw >= 0x1eU)
		return 0x1eU;
	if (raw >= 0x14U)
		return 0x14U;
	if (raw >= 0x0aU)
		return 0x0aU;
	if (raw >= 0x06U)
		return 0x06U;
	return 0U;
}

static u32 kms_dp14_norm_lanes(u8 raw)
{
	u32 lanes = raw & 0x1fU;

	if (lanes == 1U || lanes == 2U)
		return lanes;
	if (lanes == 4U || lanes == 8U)
		return 4U;
	return 0U;
}

static u64 kms_dp14_uncomp_cap_mbps(u32 link_bw, u32 lanes)
{
	if ((link_bw != 0x06U && link_bw != 0x0aU &&
	     link_bw != 0x14U && link_bw != 0x1eU) ||
	    (lanes != 1U && lanes != 2U && lanes != 4U))
		return 0ULL;
	return (u64)link_bw * 216ULL * (u64)lanes;
}

static u64 kms_dp14_uncomp_cap_bps_margin(u32 link_bw, u32 lanes)
{
	/* Exact margin-adjusted capacity in bps: mbps * 10^6 * 994 / 1000 = mbps * 1000 * 994. */
	return kms_dp14_uncomp_cap_mbps(link_bw, lanes) * 1000ULL * 994ULL;
}

static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *dev, u32 sink_bits,
				    u32 fec_bits, u32 fec_ready_bits)
{
	u32 disconn;

	if (!dev || (sink_bits | fec_bits | fec_ready_bits) == 0U)
		return;
	/* Never re-arm absent-sink AUX writes once GET_CONNECT_STATE confirmed a
	 * disconnect on that display; keep source-side GPU FEC cleanup active. */
	mutex_lock(&nv_rs_kms_lock);
	disconn = dev->dsc_disconnected_mask;
	dev->dsc_teardown_sink_mask |= (sink_bits & ~disconn);
	dev->dsc_teardown_fec_mask |= fec_bits;
	dev->dsc_teardown_fec_ready_mask |= (fec_ready_bits & ~disconn);
	dev->dsc_teardown_gen++;
	mutex_unlock(&nv_rs_kms_lock);
}

static u32 kms_dp_pending_dsc_mask_locked(const struct nv_rs_kms_device *dev)
{
	return dev->dsc_teardown_sink_mask |
	       dev->dsc_teardown_fec_mask |
	       dev->dsc_teardown_fec_ready_mask;
}

static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *dev)
{
	u32 mask;

	mutex_lock(&nv_rs_kms_lock);
	mask = kms_dp_pending_dsc_mask_locked(dev);
	mutex_unlock(&nv_rs_kms_lock);
	return mask;
}

static bool kms_dp_is_disconnected(const struct nv_rs_kms_device *dev, u32 dpy_id)
{
	bool disconnected;

	mutex_lock(&nv_rs_kms_lock);
	disconnected = (dev->dsc_disconnected_mask & dpy_id) != 0U;
	mutex_unlock(&nv_rs_kms_lock);
	return disconnected;
}

static void kms_dp_clear_disconnected(struct nv_rs_kms_device *dev, u32 dpy_id)
{
	mutex_lock(&nv_rs_kms_lock);
	dev->dsc_disconnected_mask &= ~dpy_id;
	dev->dsc_teardown_gen++;
	mutex_unlock(&nv_rs_kms_lock);
}

static bool kms_dp_has_pending_power_off(const struct nv_rs_kms_device *dev, u32 dpy_id)
{
	bool pending;

	mutex_lock(&nv_rs_kms_lock);
	pending = (dev->dsc_pending_power_off_mask & dpy_id) != 0U;
	mutex_unlock(&nv_rs_kms_lock);
	return pending;
}

static void kms_dp_set_pending_power_off(struct nv_rs_kms_device *dev, u32 dpy_id,
					 bool bump_gen)
{
	mutex_lock(&nv_rs_kms_lock);
	if ((dev->dsc_disconnected_mask & dpy_id) == 0U) {
		dev->dsc_pending_power_off_mask |= dpy_id;
		if (bump_gen)
			dev->dsc_teardown_gen++;
	}
	mutex_unlock(&nv_rs_kms_lock);
}

static void kms_dp_clear_pending_power_off(struct nv_rs_kms_device *dev, u32 dpy_id)
{
	mutex_lock(&nv_rs_kms_lock);
	dev->dsc_pending_power_off_mask &= ~dpy_id;
	mutex_unlock(&nv_rs_kms_lock);
}

/* Cleanly disables Sink DPCD 0x00160 DSC decompression, GPU FEC (dp_connectorimpl.cpp:4941),
 * and Sink DPCD 0x00120 FEC_READY. Preserves per-displayId pending cleanup masks on failure
 * so unfinished steps are retried before reusing the link, on head disable retry, or on device
 * close until confirmed or a fresh disconnect probe retires them. */
static bool kms_dp_teardown_dsc_gsp(struct nv_rs_kms_device *dev, u32 dpy_id)
{
	bool sink_ok = true, fec_ok = true, fec_ready_ok = true;
	bool need_sink, need_fec, need_fec_ready;

	if (!dev || !dev->h_client || dpy_id == 0)
		return false;

	mutex_lock(&nv_rs_kms_lock);
	need_sink = (dev->dsc_teardown_sink_mask & dpy_id) != 0U;
	need_fec = (dev->dsc_teardown_fec_mask & dpy_id) != 0U;
	need_fec_ready = (dev->dsc_teardown_fec_ready_mask & dpy_id) != 0U;
	mutex_unlock(&nv_rs_kms_lock);
	if (!need_sink && !need_fec && !need_fec_ready)
		return true;

	if (need_sink) {
		sink_ok = kms_dp_set_sink_dsc_enable_gsp(dev, dpy_id, false);
		if (sink_ok) {
			mutex_lock(&nv_rs_kms_lock);
			dev->dsc_teardown_sink_mask &= ~dpy_id;
			mutex_unlock(&nv_rs_kms_lock);
		}
	}
	if (need_fec) {
		fec_ok = kms_dp_configure_fec_gsp(dev, dpy_id, false);
		if (fec_ok) {
			mutex_lock(&nv_rs_kms_lock);
			dev->dsc_teardown_fec_mask &= ~dpy_id;
			mutex_unlock(&nv_rs_kms_lock);
		}
	}
	if (need_fec_ready) {
		fec_ready_ok = kms_dp_clear_sink_fec_ready_gsp(dev, dpy_id);
		if (fec_ready_ok) {
			mutex_lock(&nv_rs_kms_lock);
			dev->dsc_teardown_fec_ready_mask &= ~dpy_id;
			mutex_unlock(&nv_rs_kms_lock);
		}
	}
	return sink_ok && fec_ok && fec_ready_ok;
}

/* Issues NV0073_CTRL_CMD_DP_CTRL (0x00731343, 28 bytes, REA _nv000100kms / DPSerializerLinkTrain)
 * with NV5070_CTRL_CMD_SET_SOR_FLUSH_MODE bracketing, DP 2.1 UHBR10/13.5/20 (0x00731383) on
 * Blackwell+ when stream bitrate exceeds 4-lane HBR3 (25920 Mbps), DP 1.4a DSC + FEC
 * (`0x00731341` DPCD + `nv_rs_modeset_plan_dp_dsc` + `0x00731343` ENABLE_FEC +
 * `0x0073137a` CONFIGURE_FEC + DPCD `0x00160` + `0x00731362` CONFIG_STREAM) when
 * `req_mbps` exceeds available uncompressed source/sink DP 1.4a link capacity on Turing+
 * (`core_channel_class >= 0xc57d`), DP 1.4a rate/lane selection via 64B/60B `DP_GET_CAPS`
 * (`0x00731369`) + Sink DPCD `0x00001..0x00002`, and `FALLBACK_CONFIG` retry (`0x4000`).
 * Returns true only when link training (and DSC/FEC stream setup when used) and SOR flush exit succeed. */
static bool kms_dp_select_sst_rate(const u8 *caps, u32 caps_len,
				   bool manual_enabled, bool legacy_fallback,
				   u32 eff_max_bw, u32 eff_max_lanes,
				   const struct nv_rs_kms_mode_timings *mode,
				   u64 pclk_hz, u64 req_bps, bool is_10bpc,
				   u32 *out_bw, u32 *out_tu, u32 *out_wm,
				   u32 *out_hb, u32 *out_vb, int *out_last_wm_rc)
{
	static const u32 sst_rates[4] = { 0x06U, 0x0aU, 0x14U, 0x1eU };
	u32 r_idx;
	int last_wm_rc = 0;

	if (out_last_wm_rc)
		*out_last_wm_rc = 0;
	if (manual_enabled && !mode)
		return false;

	for (r_idx = 0; r_idx < ARRAY_SIZE(sst_rates); r_idx++) {
		u32 cand_bw = sst_rates[r_idx];
		u32 tu = 0U, wm = 0U, hb = 0U, vb = 0U;
		u64 cand_cap_bps;
		bool cand_exceeded;

		if (cand_bw > eff_max_bw)
			break;
		cand_cap_bps = legacy_fallback
			? (kms_dp14_uncomp_cap_mbps(cand_bw, eff_max_lanes) * 1000000ULL)
			: kms_dp14_uncomp_cap_bps_margin(cand_bw, eff_max_lanes);
		cand_exceeded = legacy_fallback ? (req_bps > cand_cap_bps)
						: (req_bps >= cand_cap_bps);
		if (cand_exceeded)
			continue;
		if (manual_enabled) {
			last_wm_rc = nv_rs_modeset_calc_dp_sst_watermark(
				caps, caps_len,
				cand_bw, eff_max_lanes, pclk_hz,
				mode->hdisplay, mode->htotal,
				is_10bpc ? 10U : 8U,
				&tu, &wm, &hb, &vb);
			if (last_wm_rc != 0)
				continue;
		}
		if (out_bw)
			*out_bw = cand_bw;
		if (out_tu)
			*out_tu = tu;
		if (out_wm)
			*out_wm = wm;
		if (out_hb)
			*out_hb = hb;
		if (out_vb)
			*out_vb = vb;
		if (out_last_wm_rc)
			*out_last_wm_rc = 0;
		return true;
	}
	if (out_last_wm_rc)
		*out_last_wm_rc = last_wm_rc;
	return false;
}

static bool kms_train_dp_link_gsp(struct nv_rs_kms_device *dev, u32 dpy_id,
				  u32 sor, u32 head, u32 sor_proto,
				  const struct nv_rs_kms_mode_timings *mode,
				  u64 pclk_hz, bool is_10bpc,
				  bool prev_dsc_enabled,
				  struct nv_rs_dp_dsc_plan *out_plan)
{
	u8 caps[NV0073_DP_GET_CAPS_SIZE_620];
	u8 rx_caps[2];
	u32 caps_len = 0U;
	bool caps_ok;
	int rx_st;
	u8 params[28];
	/* SET_LANE_COUNT_ENABLE | SET_LINK_BW_ENABLE | SET_ENHANCED_FRAMING (0x83). */
	u32 cmd = 0x00000083U;
	u32 max_bw = 0x1eU; /* Allow HBR3 (8.1G) on DP 1.4a GPUs (Ada/Ampere/Turing/Blackwell). */
	u32 eff_max_bw, eff_max_lanes = 4U;
	u32 sink_max_bw = 0U, sink_max_lanes = 0U;
	u32 dp_vers = 0U, uhbr_mask = 0U;
	u64 req_bps, req_mbps, max_uncomp_bps;
	u32 link_bw;
	u32 data;
	u32 st;
	bool flush_entered, flush_ok = true;
	bool have_sink_caps, legacy_fallback, uncomp_exceeded;

	if (out_plan)
		memset(out_plan, 0, sizeof(*out_plan));
	if (!dev || !dev->h_client || dpy_id == 0)
		return false;

	/* Reusing the display link invalidates any prior disconnect observation. */
	kms_dp_clear_disconnected(dev, dpy_id);

	caps_ok = kms_query_dp_caps_gsp(dev, sor, caps, &caps_len);
	if (caps_ok) {
		u32 cap_rate = 0;

		/* NV0073_CTRL_CMD_DP_GET_CAPS (+0x08) returns maxLinkRate as enum 1..4
		 * (1=RBR 1.62G, 2=HBR 2.7G, 3=HBR2 5.4G, 4=HBR3 8.1G; REA _nv001208kms). */
		memcpy(&cap_rate, caps + 0x08, sizeof(cap_rate));
		memcpy(&dp_vers, caps + 0x0c, sizeof(dp_vers));
		memcpy(&uhbr_mask, caps + 0x10, sizeof(uhbr_mask));
		switch (cap_rate & 0x7U) {
		case 1U:
			max_bw = 0x06U;
			break;
		case 2U:
			max_bw = 0x0aU;
			break;
		case 3U:
			max_bw = 0x14U;
			break;
		case 4U:
			max_bw = 0x1eU;
			break;
		default:
			break;
		}
	}

	eff_max_bw = max_bw;
	rx_caps[0] = 0U;
	rx_caps[1] = 0U;
	rx_st = kms_dp_read_rx_link_caps_gsp(dev, dpy_id, rx_caps);
	if (rx_st == KMS_DP_RX_CAPS_EXT_FAILED)
		return false;
	if (rx_st == KMS_DP_RX_CAPS_OK) {
		u32 parsed_bw = kms_dp14_norm_link_bw(rx_caps[0]);
		u32 parsed_lanes = kms_dp14_norm_lanes(rx_caps[1]);

		if (parsed_bw != 0U && parsed_lanes != 0U) {
			sink_max_bw = parsed_bw;
			sink_max_lanes = parsed_lanes;
			if (sink_max_bw < eff_max_bw)
				eff_max_bw = sink_max_bw;
			eff_max_lanes = sink_max_lanes;
		}
	}

	/* Required stream bitrate (bps) = pclk_hz * (3 * bpc). Compare against the
	 * 0.6%-margin DP 1.4a capacity with strict `<` (matching dp_dsc.rs::calc_sst_watermark
	 * `stream_rate_scaled >= link_cap_scaled`) when sink DPCD caps are verified or manual
	 * mode is active; when sink caps are unavailable and manual mode is off, preserve the
	 * legacy RM-managed fallback thresholds (5184/8640/17280/25920 Mbps). */
	have_sink_caps = (rx_st == KMS_DP_RX_CAPS_OK &&
			  sink_max_bw != 0U && sink_max_lanes != 0U);
	legacy_fallback = !have_sink_caps && !dev->dp_manual_enabled;
	req_bps = pclk_hz * (is_10bpc ? 30ULL : 24ULL);
	req_mbps = div_u64(req_bps + 999999ULL, 1000000ULL);
	max_uncomp_bps = legacy_fallback
		? (kms_dp14_uncomp_cap_mbps(eff_max_bw, eff_max_lanes) * 1000000ULL)
		: kms_dp14_uncomp_cap_bps_margin(eff_max_bw, eff_max_lanes);
	uncomp_exceeded = legacy_fallback ? (req_bps > max_uncomp_bps)
					  : (req_bps >= max_uncomp_bps);

	if ((dp_vers & 0x4U) && uhbr_mask != 0U)
		dev->dp_uhbr_capable = true;

	/* DP 2.1 UHBR uses 128b/132b MST MTP timeslots (dp_connectorimpl2x.cpp:614,1355;
	 * dp_watermark.cpp:172) rather than DP 1.4a SST watermarks; once manual DP mode
	 * is latched on this device, skip UHBR so the mode never runs without stream
	 * programming. */
	if (!dev->dp_manual_enabled && uncomp_exceeded &&
	    (dp_vers & 0x4U) && uhbr_mask != 0U) {
		if (prev_dsc_enabled)
			kms_dp_mark_dsc_cleanup(dev, dpy_id, dpy_id, dpy_id);
		if (((kms_dp_pending_dsc_mask(dev) & dpy_id) == 0U ||
		     kms_dp_teardown_dsc_gsp(dev, dpy_id)) &&
		    kms_train_dp2x_uhbr_gsp(dev, dpy_id, sor, head, eff_max_lanes,
					    req_mbps, uhbr_mask))
			return true;
	}

	if (uncomp_exceeded) {
		u8 dpcd_60[NV_DPCD14_DSC_CAPS_LEN];
		u8 fec_cap = 0U;
		struct nv_rs_dp_dsc_mode dsc_mode;
		u32 err = 0U, stream_st = 0U;
		bool manual_ok = false, lt_ok = false, fec_ok = false;
		bool sink_dsc_ok = false, stream_ok = false;
		u64 nominal_uncomp_bps =
			kms_dp14_uncomp_cap_mbps(eff_max_bw, eff_max_lanes) * 1000000ULL;
		bool allow_rm_nominal_sst = !dev->dp_manual_enabled &&
					    req_bps <= nominal_uncomp_bps;

		/* NV0073_CTRL_CMD_DP_SET_MANUAL_DISPLAYPORT (0x00731365) irreversibly
		 * disables RM automatic DP stream/watermark programming device-wide.
		 * Without 128b/132b manual MTP programming, refuse latching manual mode
		 * on DP 2.1 UHBR-capable GPUs so a DSC attempt on output A can never
		 * disable RM-managed UHBR on output B. */
		if (!dev->dp_manual_enabled && dev->dp_uhbr_capable) {
			if (allow_rm_nominal_sst) {
				legacy_fallback = true;
				goto try_uncomp_sst;
			}
			pr_warn("nvidia_rs_modeset: refusing device-wide manual DP mode (0x00731365) on DP 2.1 UHBR-capable GPU (dpy=0x%x uhbr_mask=0x%x) to preserve RM-managed UHBR\n",
				dpy_id, uhbr_mask);
			memset(out_plan, 0, sizeof(*out_plan));
			return false;
		}

		if (dev->caps.core_channel_class < 0xc57dU || !caps_ok ||
		    sink_max_bw == 0U || sink_max_lanes == 0U ||
		    !mode || !out_plan || mode->hdisplay == 0 ||
		    mode->vdisplay == 0 || mode->htotal <= mode->hdisplay) {
			if (allow_rm_nominal_sst) {
				legacy_fallback = true;
				goto try_uncomp_sst;
			}
			pr_warn("nvidia_rs_modeset: DSC precheck fail dpy=0x%x class=0x%x caps_ok=%u rx_st=%d sink_bw=0x%x sink_lanes=%u\n",
				dpy_id, dev->caps.core_channel_class, caps_ok ? 1U : 0U,
				rx_st, sink_max_bw, sink_max_lanes);
			return false;
		}

		if (!kms_dp_aux_transfer_gsp(dev, dpy_id, NV_DPCD14_DSC_CAPS_BASE,
					     dpcd_60, sizeof(dpcd_60), false) ||
		    !kms_dp_aux_transfer_gsp(dev, dpy_id, NV_DPCD14_FEC_CAPABILITY,
					     &fec_cap, 1U, false)) {
			if (allow_rm_nominal_sst) {
				legacy_fallback = true;
				goto try_uncomp_sst;
			}
			pr_warn("nvidia_rs_modeset: DSC DPCD read fail dpy=0x%x fec_cap=0x%x\n",
				dpy_id, fec_cap);
			return false;
		}

		memset(&dsc_mode, 0, sizeof(dsc_mode));
		dsc_mode.pclk_hz = pclk_hz;
		dsc_mode.core_class = dev->caps.core_channel_class;
		dsc_mode.hactive = mode->hdisplay;
		dsc_mode.htotal = mode->htotal;
		dsc_mode.vactive = mode->vdisplay;
		dsc_mode.bpc = is_10bpc ? 10U : 8U;
		dsc_mode.override_bpp_x16 = 0U;
		dsc_mode.sink_fec_cap = fec_cap;
		dsc_mode.dual_mode = 0U;
		dsc_mode.sink_max_link_bw = (u8)sink_max_bw;
		dsc_mode.sink_max_lanes = (u8)sink_max_lanes;

		{
			int plan_rc = nv_rs_modeset_plan_dp_dsc(caps, caps_len, dpcd_60,
								sizeof(dpcd_60), &dsc_mode,
								out_plan);
			if (plan_rc != 0 ||
			    !out_plan->dsc_enabled || out_plan->link_bw > eff_max_bw ||
			    out_plan->lane_count > eff_max_lanes) {
				memset(out_plan, 0, sizeof(*out_plan));
				if (allow_rm_nominal_sst) {
					legacy_fallback = true;
					goto try_uncomp_sst;
				}
				pr_warn("nvidia_rs_modeset: DSC plan fail dpy=0x%x rc=%d en=%u bw=0x%x/0x%x lanes=%u/%u caps_len=%u fec_cap=0x%x dpcd60=%02x,%02x,%02x,%02x,%02x,%02x,%02x,%02x\n",
					dpy_id, plan_rc, out_plan->dsc_enabled,
					out_plan->link_bw, eff_max_bw,
					out_plan->lane_count, eff_max_lanes, caps_len, fec_cap,
					dpcd_60[0], dpcd_60[1], dpcd_60[2], dpcd_60[3],
					dpcd_60[4], dpcd_60[5], dpcd_60[6], dpcd_60[7]);
				return false;
			}
		}

		manual_ok = kms_enable_dp_manual_mode_gsp(dev);
		if (!manual_ok) {
			memset(out_plan, 0, sizeof(*out_plan));
			return false;
		}

		cmd = 0x00000083U | NV0073_DP_CMD_ENABLE_FEC_TRUE;
		data = (out_plan->link_bw << 8) | (out_plan->lane_count & 0x1fU);

		if (!kms_set_sor_flush_mode_gsp(dev, sor, head, true)) {
			memset(out_plan, 0, sizeof(*out_plan));
			return false;
		}

		/* NV0073_DP_CMD_ENABLE_FEC_TRUE causes RM to write Sink DPCD 0x00120 FEC_READY
		 * before link training; track it immediately so any abort/rejection clears it. */
		kms_dp_mark_dsc_cleanup(dev, 0U, 0U, dpy_id);
		memset(params, 0, sizeof(params));
		memcpy(params + 0x04, &dpy_id, sizeof(dpy_id));
		memcpy(params + 0x08, &cmd, sizeof(cmd));
		memcpy(params + 0x0c, &data, sizeof(data));
		st = kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
				    NV0073_CMD_DP_CTRL, params, sizeof(params));
		memcpy(&err, params + 0x10, sizeof(err));
		lt_ok = (st == 0) && ((err & NV0073_DP_ERR_ENABLE_FEC) == 0U);
		if (!lt_ok) {
			cmd |= 0x00004000U; /* FALLBACK_CONFIG_TRUE */
			memset(params, 0, sizeof(params));
			memcpy(params + 0x04, &dpy_id, sizeof(dpy_id));
			memcpy(params + 0x08, &cmd, sizeof(cmd));
			memcpy(params + 0x0c, &data, sizeof(data));
			st = kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
					    NV0073_CMD_DP_CTRL, params, sizeof(params));
			memcpy(&err, params + 0x10, sizeof(err));
			lt_ok = (st == 0) && ((err & NV0073_DP_ERR_ENABLE_FEC) == 0U);
		}

		/* Verify actual trained link rate & lane count returned in DP_CTRL params.data
		 * (ctrl0073dp.h:383-394); recompute PPS/watermarks if RM fell back. */
		if (lt_ok) {
			u32 trained_data = 0U, trained_bw, trained_lanes;

			memcpy(&trained_data, params + 0x0c, sizeof(trained_data));
			trained_lanes = trained_data & 0x1fU;
			trained_bw = (trained_data >> 8) & 0xffU;
			if ((trained_lanes != 1U && trained_lanes != 2U && trained_lanes != 4U) ||
			    kms_dp14_norm_link_bw((u8)trained_bw) != trained_bw ||
			    trained_bw > eff_max_bw || trained_lanes > eff_max_lanes) {
				lt_ok = false;
			} else if (trained_bw != out_plan->link_bw ||
				   trained_lanes != out_plan->lane_count) {
				dsc_mode.sink_max_link_bw = (u8)trained_bw;
				dsc_mode.sink_max_lanes = (u8)trained_lanes;
				if (nv_rs_modeset_plan_dp_dsc(caps, caps_len, dpcd_60,
							      sizeof(dpcd_60), &dsc_mode,
							      out_plan) != 0 ||
				    !out_plan->dsc_enabled ||
				    out_plan->link_bw != trained_bw ||
				    out_plan->lane_count != trained_lanes) {
					lt_ok = false;
				}
			}
		}

		if (lt_ok) {
			kms_dp_mark_dsc_cleanup(dev, 0U, dpy_id, 0U);
			fec_ok = kms_dp_configure_fec_gsp(dev, dpy_id, true);
		}

		/* Stock dp_connectorimpl.cpp:6762 -> 4510 -> 4524: exit SOR flush mode after
		 * link training + FEC enable, then enable sink DSC (DPCD 0x00160) and call
		 * DP_CONFIG_STREAM (0x00731362). */
		flush_ok = kms_set_sor_flush_mode_gsp(dev, sor, head, false);

		if (fec_ok && flush_ok) {
			kms_dp_mark_dsc_cleanup(dev, dpy_id, 0U, 0U);
			sink_dsc_ok = kms_dp_set_sink_dsc_enable_gsp(dev, dpy_id, true);
		}
		if (sink_dsc_ok)
			stream_ok = kms_dp_config_stream_sst_gsp(dev, head, sor, sor_proto,
								 out_plan->tu_size,
								 out_plan->watermark,
								 out_plan->hblank_sym,
								 out_plan->vblank_sym,
								 out_plan->dual_mode != 0U,
								 &stream_st);

		if (!(lt_ok && fec_ok && sink_dsc_ok && stream_ok && flush_ok)) {
			pr_warn("nvidia_rs_modeset: DSC link/stream fail dpy=0x%x head=%u sor=%u proto=0x%x lt=%u(st=0x%x err=0x%x) fec=%u flush=%u sink_dsc=%u stream=%u(st=0x%x tu=%u wm=%u hb=%u vb=%u)\n",
				dpy_id, head, sor, sor_proto, lt_ok ? 1U : 0U, st, err,
				fec_ok ? 1U : 0U, flush_ok ? 1U : 0U,
				sink_dsc_ok ? 1U : 0U, stream_ok ? 1U : 0U, stream_st,
				out_plan->tu_size, out_plan->watermark,
				out_plan->hblank_sym, out_plan->vblank_sym);
			kms_dp_teardown_dsc_gsp(dev, dpy_id);
			memset(out_plan, 0, sizeof(*out_plan));
			return false;
		}
		pr_info("nvidia_rs_modeset: DP 1.4a DSC head=%u dpy=0x%x %ux%u pclk=%lluHz %ubpc bpp=%u.%04u slices=%u bw=0x%x lanes=%u tu=%u wm=%u hblank=%u vblank=%u\n",
			head, dpy_id, mode->hdisplay, mode->vdisplay,
			(unsigned long long)pclk_hz, is_10bpc ? 10U : 8U,
			out_plan->bpp_x16 >> 4, (out_plan->bpp_x16 & 0xfU) * 625U,
			out_plan->slice_count, out_plan->link_bw, out_plan->lane_count,
			out_plan->tu_size, out_plan->watermark,
			out_plan->hblank_sym, out_plan->vblank_sym);
		return true;
	}

try_uncomp_sst:
	if (prev_dsc_enabled)
		kms_dp_mark_dsc_cleanup(dev, dpy_id, dpy_id, dpy_id);
	if ((kms_dp_pending_dsc_mask(dev) & dpy_id) != 0U &&
	    !kms_dp_teardown_dsc_gsp(dev, dpy_id))
		return false;

	/* Once manual DP mode has been latched (e.g. by a prior DSC commit), RM disables
	 * automatic DP watermark programming for the device, so every subsequent SST stream
	 * must validate and submit NV0073_CTRL_CMD_DP_CONFIG_STREAM (0x00731362). When the
	 * lowest bitrate-fitting rate fails watermark/blanking checks (e.g. tight HBlank at
	 * RBR), step up through higher supported rates before rejecting the mode. Pure
	 * uncompressed sessions leave dp_manual_enabled=false and keep RM auto-watermarks. */
	{
		u32 tu = 0U, wm = 0U, hb = 0U, vb = 0U;
		bool have_wm;
		int last_wm_rc = 0;

		if (dev->dp_manual_enabled && !mode) {
			pr_warn("nvidia_rs_modeset: DP SST missing mode timings in manual mode dpy=0x%x\n",
				dpy_id);
			return false;
		}

		link_bw = 0U;
		if (!kms_dp_select_sst_rate(caps_ok ? caps : NULL, caps_len,
					    dev->dp_manual_enabled, legacy_fallback,
					    eff_max_bw, eff_max_lanes, mode,
					    pclk_hz, req_bps, is_10bpc,
					    &link_bw, &tu, &wm, &hb, &vb,
					    &last_wm_rc)) {
			if (dev->dp_manual_enabled && last_wm_rc != 0)
				pr_warn("nvidia_rs_modeset: DP SST precheck fail dpy=0x%x max_bw=0x%x lanes=%u w=%u htot=%u rc=%d\n",
					dpy_id, eff_max_bw, eff_max_lanes,
					mode->hdisplay, mode->htotal, last_wm_rc);
			return false;
		}
		have_wm = dev->dp_manual_enabled;

		data = (link_bw << 8) | (eff_max_lanes & 0x1fU);

		flush_entered = kms_set_sor_flush_mode_gsp(dev, sor, head, true);
		if (dev->dp_manual_enabled && !flush_entered)
			return false;

		memset(params, 0, sizeof(params));
		memcpy(params + 0x04, &dpy_id, sizeof(dpy_id));
		memcpy(params + 0x08, &cmd, sizeof(cmd));
		memcpy(params + 0x0c, &data, sizeof(data));
		st = kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
				    NV0073_CMD_DP_CTRL, params, sizeof(params));
		if (st != 0) {
			/* Stock ctrl0073dp.h: NV0073_CTRL_DP_CMD_FALLBACK_CONFIG_TRUE is bit 14 (0x4000). */
			cmd |= 0x00004000U;
			memset(params, 0, sizeof(params));
			memcpy(params + 0x04, &dpy_id, sizeof(dpy_id));
			memcpy(params + 0x08, &cmd, sizeof(cmd));
			memcpy(params + 0x0c, &data, sizeof(data));
			st = kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
					    NV0073_CMD_DP_CTRL, params, sizeof(params));
		}

		if (flush_entered)
			flush_ok = kms_set_sor_flush_mode_gsp(dev, sor, head, false);

		if (st == 0U && flush_ok && dev->dp_manual_enabled) {
			u32 trained_data = 0U, trained_bw, trained_lanes;
			u32 stream_st = 0U;
			int wm_rc = 0;

			memcpy(&trained_data, params + 0x0c, sizeof(trained_data));
			trained_lanes = trained_data & 0x1fU;
			trained_bw = (trained_data >> 8) & 0xffU;
			if ((trained_lanes != 1U && trained_lanes != 2U && trained_lanes != 4U) ||
			    kms_dp14_norm_link_bw((u8)trained_bw) != trained_bw) {
				trained_bw = link_bw;
				trained_lanes = eff_max_lanes;
			}
			if (!have_wm || trained_bw != link_bw || trained_lanes != eff_max_lanes) {
				wm_rc = nv_rs_modeset_calc_dp_sst_watermark(caps_ok ? caps : NULL,
									    caps_len, trained_bw,
									    trained_lanes, pclk_hz,
									    mode->hdisplay,
									    mode->htotal,
									    is_10bpc ? 10U : 8U,
									    &tu, &wm, &hb, &vb);
			}
			if (wm_rc != 0 ||
			    !kms_dp_config_stream_sst_gsp(dev, head, sor, sor_proto,
							  tu, wm, hb, vb, false, &stream_st)) {
				pr_warn("nvidia_rs_modeset: DP SST config_stream fail dpy=0x%x head=%u sor=%u bw=0x%x lanes=%u wm_rc=%d st=0x%x tu=%u wm=%u hb=%u vb=%u\n",
					dpy_id, head, sor, trained_bw, trained_lanes,
					wm_rc, stream_st, tu, wm, hb, vb);
				return false;
			}
		}
	}
	return (st == 0) && flush_ok;
}

/* Issues NV0073_CTRL_CMD_SPECIFIC_SET_MONITOR_POWER (0x00730295, 20 bytes, REA
 * nvRmSetDpmsEvo) to turn monitor power on/off cleanly on modeset/DPMS transitions. */
static int kms_set_monitor_power_gsp(struct nv_rs_kms_device *dev, u32 dpy_id, bool on)
{
	u8 params[20];
	u32 pwr = on ? 1U : 0U;
	u32 st;

	if (!dev || !dev->h_client || dpy_id == 0)
		return -ENODEV;
	memset(params, 0, sizeof(params));
	memcpy(params + 4, &dpy_id, sizeof(dpy_id));
	memcpy(params + 8, &pwr, sizeof(pwr));
	st = kms_rm_control(dev->h_client, NV_KMS_H_DISP_COMMON,
			    NV0073_CMD_SPECIFIC_SET_MONITOR_POWER, params, sizeof(params));
	return st == 0 ? 0 : -EIO;
}

static u32 nvdisp_cursor_size_code(u32 w)
{
	if (w <= 32U)
		return 0U; /* 32x32 */
	if (w <= 64U)
		return 1U; /* 64x64 */
	if (w <= 128U)
		return 2U; /* 128x128 */
	return 3U;         /* 256x256 */
}

static bool nvdisp_fourcc_is_10bpc(u32 fourcc)
{
	switch (fourcc) {
	case NV_DRM_FMT_ABGR2101010:
	case NV_DRM_FMT_XBGR2101010:
	case NV_DRM_FMT_ABGR16161616F:
	case NV_DRM_FMT_XBGR16161616F:
		return true;
	default:
		return false;
	}
}

static u32 nvdisp_fourcc_to_hw_fmt(u32 win_class, u32 fourcc)
{
	switch (fourcc) {
	case NV_DRM_FMT_RGB565:
		return 0xe8U;
	case NV_DRM_FMT_ARGB8888:
		return 0xcfU;
	case NV_DRM_FMT_XRGB8888:
		return 0xe6U;
	case NV_DRM_FMT_ABGR8888:
		return 0xd5U;
	case NV_DRM_FMT_XBGR8888:
		return 0xf9U;
	case NV_DRM_FMT_ABGR2101010:
		return 0xd1U;
	case NV_DRM_FMT_XBGR2101010:
		return (win_class == 0xc37eU) ? 0x22U : 0xd1U;
	case NV_DRM_FMT_ABGR16161616F:
	case NV_DRM_FMT_XBGR16161616F:
		return 0xcaU;
	default:
		return 0xe6U; /* X8R8G8B8 */
	}
}

static u32 nvdisp_cursor_ctrl_disabled(const struct nv_rs_kms_device *dev)
{
	/* C57D+ (Turing) and C67D/C77D+ still validate FORMAT with ENABLE clear: the
	 * class rejects the cursor method outright when it is sent as 0. */
	return dev->caps.core_channel_class >= 0xc57dU ? 0xcfU : 0U;
}

static void kms_hw_push_cursor_core(struct nv_rs_kms_device *dev, u32 hbase,
				    const struct nv_rs_kms_head_commit *commit)
{
	bool cur_valid = false;

	if (commit->cursor_mem && commit->cursor_w > 0) {
		u32 sz_code = nvdisp_cursor_size_code(commit->cursor_w);
		/* ENABLE=1 (bit 31) | SIZE (sz_code << 8, bits 9:8) | FORMAT=A8R8G8B8 (0xcf, bits 7:0). */
		u32 cur_ctrl_val = 0x800000cfU | ((sz_code & 0x3U) << 8);

		if (nvdisp_core_is_c9_plus(dev)) {
			/* Blackwell C9/CA: only enable HW cursor when backed by a real VRAM
			 * offset (never program VRAM address 0x0 for non-vidmem buffers). */
			if (commit->cursor_mem->is_vidmem && commit->cursor_mem->vram_offset != 0ULL) {
				u64 caddr = commit->cursor_mem->vram_offset;
				u32 clo = ((u32)(caddr & ~0xfULL)) | 0x5U; /* VIDMEM | VALID */

				nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
						hbase + NVDISP_HEAD_SET_CUR_ADDR_HI,
						(u32)(caddr >> 32));
				nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
						hbase + NVDISP_HEAD_SET_CUR_ADDR_LO, clo);
				cur_valid = true;
			}
		} else if (commit->cursor_mem->rm_ctxdma_handle != 0) {
			u32 hctx = commit->cursor_mem->rm_ctxdma_handle;

			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_CTX_CURSOR0, hctx);
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_CTX_CURSOR1, hctx);
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_OFF_CURSOR0, 0U);
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_OFF_CURSOR1, 0U);
			cur_valid = true;
		}
		if (cur_valid) {
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_STORAGE_CURSOR, 0U);
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_CTRL_CURSOR, cur_ctrl_val);
			/* Premultiplied alpha cursor blend (EvoSetCursorImageC3):
			 * K1=255 | CURSOR_COLOR_FACTOR=K1 (2<<8) |
			 * VIEWPORT_COLOR_FACTOR=NEG_K1_TIMES_SRC (7<<12) | MODE=BLEND (0). */
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_CTRL_CURSOR_COMP, 0x000072ffU);
		}
	}
	if (!cur_valid) {
		if (!nvdisp_core_is_c9_plus(dev)) {
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_CTX_CURSOR0, 0U);
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_CTX_CURSOR1, 0U);
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_OFF_CURSOR0, 0U);
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_OFF_CURSOR1, 0U);
		}
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_CTRL_CURSOR,
				nvdisp_cursor_ctrl_disabled(dev));
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_CTRL_CURSOR_COMP, 0x000072ffU);
	}
}

/* Emits EVO3/EVO4 Core channel per-head DSC methods matching EvoSetDscParamsC5
 * (nvkms-evo3.c:7312-7398) and EvoSetDscParamsC9 (nvkms-evo4.c:1450-1535).
 * Guarded by core_channel_class >= 0xc57d so Volta (C37D) never receives DSC methods.
 * Enabled emits 35 push1 calls (280 bytes); disabled emits 2 push1 calls (16 bytes). */
static void kms_hw_push_dsc_core(struct nv_rs_kms_device *dev, u32 hbase,
				 const struct nv_rs_dp_dsc_plan *plan)
{
	u32 i;

	if (dev->caps.core_channel_class < 0xc57dU)
		return;

	if (plan && plan->dsc_enabled) {
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_DSC_CONTROL,
				plan->dsc_ctrl_val);
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_DSC_PPS_CTRL,
				plan->dsc_pps_ctrl_val);
		for (i = 0; i < NVDISP_HEAD_DSC_PPS_DWORDS; i++) {
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_DSC_PPS_DATA0 + i * 4U,
					plan->pps[i]);
		}
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_DSC_PPS_HEAD,
				plan->dsc_pps_head_val);
	} else {
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_DSC_CONTROL, 0U);
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_DSC_PPS_CTRL, 0U);
	}
}

static bool kms_head_needs_quiesce(const struct nv_rs_kms_head_state *hs)
{
	return hs->hw_dsc_enabled || hs->hw_detach_pending;
}

/* Submits Core channel head detach (window detach, cursor off, CRC off, DISPLAY_ID0=0,
 * CORE_UPDATE) and waits for Core idle so scanout is confirmed quiesced before touching
 * DP sink DSC / GPU FEC link controls. */
static bool kms_hw_detach_head_core(struct nv_rs_kms_device *dev, u32 head)
{
	u32 head_stride, hbase, win = head;
	void __iomem *core_ctrl;
	struct nv_rs_kms_head_state *hs;

	if (!dev || head >= NV_RS_KMS_MAX_HEADS || !dev->hw_channels_ready ||
	    !dev->disp_bar0 || !dev->core_pb.cpu_va)
		return false;

	head_stride = (dev->caps.core_channel_class >= 0xc97dU) ? 0x800U : 0x400U;
	hbase = NVDISP_CORE_HEAD_BASE + head * head_stride;
	core_ctrl = dev->disp_bar0;
	hs = &dev->heads[head];

	if (!nvdisp_pb_make_room(core_ctrl, &dev->core_pb, &dev->core_put, 64U))
		return false;
	/* Tear down head audio only after confirming Core ring space for detach. */
	kms_audio_disable_head(dev, hs, false);
	/* Detach the SOR as well: nouveau does it in
	 * nv50_sor_atomic_disable() -> nv_encoder->update(..., NULL, ...)
	 * -> SOR_SET_CONTROL = 0.  Leaving the SOR enabled keeps the output
	 * clocking after the driver is gone, and a freshly booted GSP-RM then
	 * fails to allocate the display core push buffer with NV_ERR_TIMEOUT
	 * (0x65) when the next driver loads.  Only a head that was assigned a
	 * display owns an SOR: an unassigned one still has hw_sor == 0 from its
	 * initial state, and writing SOR[0] there would detach whatever head
	 * currently drives it.  hw_dpy_id survives a timed-out disable, so a
	 * retry still detaches the SOR it was left owning. */
	if (hs->hw_dpy_id != 0)
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				NVDISP_CORE_SOR_SET_CTRL_BASE + hs->hw_sor * 0x20U, 0U);
	/* Detach window from head and issue Core UPDATE. */
	nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
			NVDISP_CORE_WIN_SET_CTRL_BASE + win * 0x80U, 0x0fU);
	nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
			hbase + NVDISP_HEAD_SET_CTRL_CURSOR,
			nvdisp_cursor_ctrl_disabled(dev));
	if (hs->crc_notifier_ready) {
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_CRC_CONTROL, 0U);
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_CONTEXT_DMA_CRC, 0U);
	}
	nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
			hbase + NVDISP_HEAD_SET_DISPLAY_ID0, 0U);
	nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
			NVDISP_CORE_UPDATE, 0U);
	nvdisp_pb_kickoff(core_ctrl, dev->core_put);
	/* Ensure the window detach + Core UPDATE completes before disable/teardown
	 * so DRM/DP never tear down scanout or link state while active. */
	return nvdisp_pb_wait_idle(core_ctrl, dev->core_put);
}

static bool kms_dp_drain_head_pending_mask(struct nv_rs_kms_device *dev,
					   struct nv_rs_kms_head_state *hs,
					   u32 skip_dpy_mask)
{
	u32 pending = hs->hw_pending_cleanup_dpy_mask & ~skip_dpy_mask;
	bool all_ok = true;
	u32 bit;

	for (bit = 0; bit < 32 && pending != 0U; bit++) {
		u32 dpy = 1U << bit;
		u32 h;
		bool owned_elsewhere = false;

		if (!(pending & dpy))
			continue;
		pending &= ~dpy;
		for (h = 0; h < NV_RS_KMS_MAX_HEADS; h++) {
			const struct nv_rs_kms_head_state *oh = &dev->heads[h];

			if (oh != hs && (oh->hw_active || oh->hw_detach_pending) &&
			    oh->hw_dpy_id == dpy) {
				owned_elsewhere = true;
				break;
			}
		}
		if (owned_elsewhere) {
			hs->hw_pending_cleanup_dpy_mask &= ~dpy;
		} else if ((kms_dp_pending_dsc_mask(dev) & dpy) == 0U ||
			   kms_dp_teardown_dsc_gsp(dev, dpy)) {
			if (kms_dp_has_pending_power_off(dev, dpy)) {
				if (kms_set_monitor_power_gsp(dev, dpy, false) == 0) {
					kms_dp_clear_pending_power_off(dev, dpy);
					hs->hw_pending_cleanup_dpy_mask &= ~dpy;
				} else {
					all_ok = false;
				}
			} else {
				hs->hw_pending_cleanup_dpy_mask &= ~dpy;
			}
		} else {
			all_ok = false;
		}
	}
	return all_ok;
}

static void kms_dp_record_rollback_cleanup(struct nv_rs_kms_device *dev,
					   struct nv_rs_kms_head_state *hs,
					   u32 dpy_id)
{
	if ((kms_dp_pending_dsc_mask(dev) & dpy_id) != 0U) {
		if (!kms_dp_teardown_dsc_gsp(dev, dpy_id))
			hs->hw_pending_cleanup_dpy_mask |= dpy_id;
		else
			hs->hw_pending_cleanup_dpy_mask &= ~dpy_id;
	} else {
		hs->hw_pending_cleanup_dpy_mask &= ~dpy_id;
	}
}

/* Quiesces any active compressed scanout or unconfirmed prior detach on `head`
 * (or another head still referencing `new_dpy_id`) before SOR/DP link controls
 * or sink DSC/FEC state are mutated. Returns true once safe to proceed. */
static bool kms_hw_quiesce_heads_for_enable(struct nv_rs_kms_device *dev,
					    u32 head, u32 new_dpy_id)
{
	u32 h;

	for (h = 0; h < NV_RS_KMS_MAX_HEADS; h++) {
		struct nv_rs_kms_head_state *oh = &dev->heads[h];

		if (h != head && oh->hw_dpy_id != new_dpy_id)
			continue;
		if (kms_head_needs_quiesce(oh)) {
			if (!kms_hw_detach_head_core(dev, h)) {
				oh->hw_detach_pending = true;
				if (oh->hw_dsc_enabled && oh->hw_dpy_id != 0)
					kms_dp_mark_dsc_cleanup(dev, oh->hw_dpy_id,
								oh->hw_dpy_id,
								oh->hw_dpy_id);
				return false;
			}
			oh->hw_active = false;
			oh->hw_detach_pending = false;
			if (oh->hw_dsc_enabled && oh->hw_dpy_id != 0) {
				kms_dp_mark_dsc_cleanup(dev, oh->hw_dpy_id,
							oh->hw_dpy_id,
							oh->hw_dpy_id);
				if (h != head) {
					oh->hw_disable_cleanup_pending = true;
					kms_dp_set_pending_power_off(dev, oh->hw_dpy_id, false);
				}
			}
			oh->hw_dsc_enabled = false;
			memset(&oh->hw_dsc_plan, 0, sizeof(oh->hw_dsc_plan));
		}
		/* Preserve oh->hw_disable_cleanup_pending and oh->hw_dpy_id on h != head
		 * until the enabling head completes link cleanup or takes Core ownership. */
	}
	return true;
}

/* Reads sink DP 2.0/2.1 128b/132b UHBR capability (DPCD 0x02206/0x00006 bit 1 +
 * 0x02215 bits [2:0]) and maps it to NV0073_CTRL_CMD_DP_GET_CAPS::uhbr_mask
 * layout (bit 0 = UHBR10, bit 1 = UHBR13.5, bit 2 = UHBR20).
 * Returns 0 with `*out_mask` populated when DPCD reads succeeded (including a
 * confirmed zero mask for non-UHBR sinks), or -EIO when AUX reads failed. */
static int kms_dp_read_rx_uhbr_mask_gsp(struct nv_rs_kms_device *dev, u32 dpy_id,
					u32 *out_mask)
{
	u8 coding_cap = 0U, rates = 0U;
	u32 mask = 0U;
	bool coding_ok;

	if (!out_mask)
		return -EINVAL;
	*out_mask = 0U;

	coding_ok = kms_dp_aux_transfer_gsp(dev, dpy_id, NV_DPCD20_MAIN_LINK_CODING_CAP,
					    &coding_cap, 1U, false);
	if (!coding_ok || coding_cap == 0U) {
		u8 base_cap = 0U;

		coding_ok = kms_dp_aux_transfer_gsp(dev, dpy_id, NV_DPCD_MAIN_LINK_CODING_CAP,
						    &base_cap, 1U, false);
		if (coding_ok)
			coding_cap = base_cap;
	}
	if (!coding_ok)
		return -EIO;
	if ((coding_cap & 0x02U) == 0U)
		return 0;
	if (!kms_dp_aux_transfer_gsp(dev, dpy_id, NV_DPCD20_128B_132B_LINK_RATES,
				     &rates, 1U, false))
		return -EIO;
	if (rates & 0x01U)
		mask |= 0x1U; /* UHBR10 */
	if (rates & 0x04U)
		mask |= 0x2U; /* UHBR13.5 */
	if (rates & 0x02U)
		mask |= 0x4U; /* UHBR20 */
	*out_mask = mask;
	return 0;
}

/* Side-effect-free mode validation shared between DRM mode_valid / atomic_check
 * and kms_hw_commit_head() (before quiescing any active head). Evaluates across
 * all eligible GPU SORs so a fallback connector sor_index with lower capability
 * never causes a false rejection when another eligible SOR can carry the mode.
 * Rejects pre-C97D >31-bit pixel clocks and DP modes requiring unavailable DSC
 * (including on DP 2.1 UHBR-capable GPUs where manual DP mode is refused to
 * preserve RM-managed UHBR across outputs when the sink lacks a fitting rate). */
static int kms_validate_mode_locked(struct nv_rs_kms_device *dev, u32 dpy_id,
				    u32 connector_type, u32 sor_index,
				    const struct nv_rs_kms_mode_timings *mode,
				    u32 fb_format)
{
	bool is_10bpc;
	u64 pclk_hz, tmds_hz, req_bps, req_mbps;
	u32 max_sors, n_sors, pref_sor, sor_proto, s, idx;
	u8 sor_caps[4][NV0073_DP_GET_CAPS_SIZE_620];
	u32 sor_caps_len[4];
	bool sor_caps_ok[4];
	u32 sor_max_bw[4], sor_dp_vers[4], sor_uhbr_mask[4];
	u32 sink_max_bw = 0U, sink_max_lanes = 0U, eff_max_lanes = 4U;
	u8 rx_caps[2];
	int rx_st;
	bool have_sink_caps, legacy_fallback;
	bool uhbr_read_done = false, dsc_aux_done = false, dsc_aux_ok = false;
	u32 sink_uhbr = 0U;
	int uhbr_rc = -EIO;
	u8 dpcd_60[NV_DPCD14_DSC_CAPS_LEN];
	u8 fec_cap = 0U;
	struct nv_rs_dp_dsc_plan *plan = NULL;
	int rc = -EINVAL;

	if (!dev || !mode || mode->pixel_clock_khz == 0U ||
	    mode->hdisplay == 0U || mode->vdisplay == 0U)
		return -EINVAL;

	pclk_hz = (u64)mode->pixel_clock_khz * 1000ULL;
	if (dev->caps.core_channel_class != 0U &&
	    dev->caps.core_channel_class < 0xc97dU && pclk_hz > 0x7fffffffULL)
		return -EINVAL;

	if (!dev->rm_disp_ready || dev->h_client == 0U ||
	    !dev->has_physical_connectors || dpy_id == 0U)
		return 0;
	if (connector_type != NV_RS_KMS_CONN_DP &&
	    connector_type != NV_RS_KMS_CONN_EDP)
		return 0;

	is_10bpc = nvdisp_fourcc_is_10bpc(fb_format);
	tmds_hz = is_10bpc ? div_u64(pclk_hz * 5ULL, 4U) : pclk_hz;
	sor_proto = kms_query_or_protocol_gsp(dev, dpy_id, connector_type, tmds_hz);
	if (sor_proto != NVDISP_SOR_PROTO_DP_A && sor_proto != NVDISP_SOR_PROTO_DP_B)
		return 0;

	rx_caps[0] = 0U;
	rx_caps[1] = 0U;
	rx_st = kms_dp_read_rx_link_caps_gsp(dev, dpy_id, rx_caps);
	if (rx_st == KMS_DP_RX_CAPS_EXT_FAILED)
		return -EINVAL;
	if (rx_st == KMS_DP_RX_CAPS_OK) {
		u32 parsed_bw = kms_dp14_norm_link_bw(rx_caps[0]);
		u32 parsed_lanes = kms_dp14_norm_lanes(rx_caps[1]);

		if (parsed_bw != 0U && parsed_lanes != 0U) {
			sink_max_bw = parsed_bw;
			sink_max_lanes = parsed_lanes;
			eff_max_lanes = sink_max_lanes;
		}
	}

	have_sink_caps = (rx_st == KMS_DP_RX_CAPS_OK &&
			  sink_max_bw != 0U && sink_max_lanes != 0U);
	legacy_fallback = !have_sink_caps && !dev->dp_manual_enabled;
	req_bps = pclk_hz * (is_10bpc ? 30ULL : 24ULL);
	req_mbps = div_u64(req_bps + 999999ULL, 1000000ULL);

	max_sors = dev->caps.max_sors ? dev->caps.max_sors : 4U;
	n_sors = (max_sors > 4U) ? 4U : max_sors;
	pref_sor = (sor_index < n_sors) ? sor_index : 0U;

	for (s = 0U; s < n_sors; s++) {
		u32 cap_rate = 0U, dp_vers = 0U, uhbr_mask = 0U, max_bw = 0x1eU;

		sor_caps_len[s] = 0U;
		sor_caps_ok[s] = kms_query_dp_caps_gsp(dev, s, sor_caps[s], &sor_caps_len[s]);
		if (sor_caps_ok[s]) {
			memcpy(&cap_rate, sor_caps[s] + 0x08, sizeof(cap_rate));
			memcpy(&dp_vers, sor_caps[s] + 0x0c, sizeof(dp_vers));
			memcpy(&uhbr_mask, sor_caps[s] + 0x10, sizeof(uhbr_mask));
			switch (cap_rate & 0x7U) {
			case 1U: max_bw = 0x06U; break;
			case 2U: max_bw = 0x0aU; break;
			case 3U: max_bw = 0x14U; break;
			case 4U: max_bw = 0x1eU; break;
			default: break;
			}
			if ((dp_vers & 0x4U) && uhbr_mask != 0U)
				dev->dp_uhbr_capable = true;
		}
		sor_max_bw[s] = max_bw;
		sor_dp_vers[s] = dp_vers;
		sor_uhbr_mask[s] = uhbr_mask;
	}

	for (idx = 0U; idx < n_sors; idx++) {
		u32 sor = (pref_sor + idx) % n_sors;
		bool is_alt_sor = (sor != pref_sor);
		u32 eff_max_bw = sor_max_bw[sor];
		u64 max_uncomp_bps, nominal_uncomp_bps;
		bool uncomp_exceeded;

		/* Only a verified capability read on an alternate SOR may override a
		 * preferred-SOR rejection; keep fallback defaults for pref_sor only. */
		if (is_alt_sor && !sor_caps_ok[sor])
			continue;

		if (sink_max_bw != 0U && sink_max_bw < eff_max_bw)
			eff_max_bw = sink_max_bw;

		max_uncomp_bps = legacy_fallback
			? (kms_dp14_uncomp_cap_mbps(eff_max_bw, eff_max_lanes) * 1000000ULL)
			: kms_dp14_uncomp_cap_bps_margin(eff_max_bw, eff_max_lanes);
		uncomp_exceeded = legacy_fallback ? (req_bps > max_uncomp_bps)
						  : (req_bps >= max_uncomp_bps);
		if (!uncomp_exceeded) {
			if (!dev->dp_manual_enabled) {
				rc = 0;
				break;
			}
			if (kms_dp_select_sst_rate(sor_caps_ok[sor] ? sor_caps[sor] : NULL,
						   sor_caps_ok[sor] ? sor_caps_len[sor] : 0U,
						   true, legacy_fallback,
						   eff_max_bw, eff_max_lanes, mode,
						   pclk_hz, req_bps, is_10bpc,
						   NULL, NULL, NULL, NULL, NULL, NULL)) {
				rc = 0;
				break;
			}
			continue;
		}

		nominal_uncomp_bps =
			kms_dp14_uncomp_cap_mbps(eff_max_bw, eff_max_lanes) * 1000000ULL;

		if (!dev->dp_manual_enabled && dev->dp_uhbr_capable) {
			u32 eff_uhbr_mask;

			if (!uhbr_read_done) {
				uhbr_rc = kms_dp_read_rx_uhbr_mask_gsp(dev, dpy_id, &sink_uhbr);
				uhbr_read_done = true;
			}
			eff_uhbr_mask = (uhbr_rc == 0)
				? (sor_uhbr_mask[sor] & sink_uhbr)
				: sor_uhbr_mask[sor];
			if (((sor_dp_vers[sor] & 0x4U) &&
			     kms_dp2x_uhbr_has_rate(eff_uhbr_mask, eff_max_lanes, req_mbps)) ||
			    req_bps <= nominal_uncomp_bps) {
				rc = 0;
				break;
			}
			continue;
		}

		if (dev->caps.core_channel_class < 0xc57dU || !sor_caps_ok[sor] ||
		    sink_max_bw == 0U || sink_max_lanes == 0U ||
		    mode->htotal <= mode->hdisplay) {
			if (!dev->dp_manual_enabled && req_bps <= nominal_uncomp_bps) {
				rc = 0;
				break;
			}
			continue;
		}

		if (!dsc_aux_done) {
			dsc_aux_ok =
				kms_dp_aux_transfer_gsp(dev, dpy_id, NV_DPCD14_DSC_CAPS_BASE,
							dpcd_60, sizeof(dpcd_60), false) &&
				kms_dp_aux_transfer_gsp(dev, dpy_id, NV_DPCD14_FEC_CAPABILITY,
							&fec_cap, 1U, false);
			dsc_aux_done = true;
		}
		if (!dsc_aux_ok) {
			if (!dev->dp_manual_enabled && req_bps <= nominal_uncomp_bps) {
				rc = 0;
				break;
			}
			continue;
		}
		if (!plan) {
			plan = kzalloc(sizeof(*plan), GFP_KERNEL);
			if (!plan) {
				rc = -ENOMEM;
				break;
			}
		}
		{
			struct nv_rs_dp_dsc_mode dsc_mode;
			int plan_rc;

			memset(&dsc_mode, 0, sizeof(dsc_mode));
			dsc_mode.pclk_hz = pclk_hz;
			dsc_mode.core_class = dev->caps.core_channel_class;
			dsc_mode.hactive = mode->hdisplay;
			dsc_mode.htotal = mode->htotal;
			dsc_mode.vactive = mode->vdisplay;
			dsc_mode.bpc = is_10bpc ? 10U : 8U;
			dsc_mode.sink_fec_cap = fec_cap;
			dsc_mode.sink_max_link_bw = (u8)sink_max_bw;
			dsc_mode.sink_max_lanes = (u8)sink_max_lanes;
			plan_rc = nv_rs_modeset_plan_dp_dsc(sor_caps[sor], sor_caps_len[sor],
							    dpcd_60, sizeof(dpcd_60),
							    &dsc_mode, plan);
			if ((plan_rc == 0 && plan->dsc_enabled &&
			     plan->link_bw <= eff_max_bw &&
			     plan->lane_count <= eff_max_lanes) ||
			    (!dev->dp_manual_enabled && req_bps <= nominal_uncomp_bps)) {
				rc = 0;
				break;
			}
		}
	}

	kfree(plan);
	return rc;
}

static int kms_validate_mode(struct nv_rs_kms_device *dev, u32 dpy_id,
			     u32 connector_type, u32 sor_index,
			     const struct nv_rs_kms_mode_timings *mode,
			     u32 fb_format)
{
	int rc;

	if (!dev)
		return -EINVAL;
	mutex_lock(&nv_rs_kms_lock);
	rc = kms_validate_mode_locked(dev, dpy_id, connector_type, sor_index,
				      mode, fb_format);
	mutex_unlock(&nv_rs_kms_lock);
	return rc;
}

/* Write CursorImm PIO hotspot coordinates and trigger immediate update (no Core/Window push). */
static void kms_hw_cursor_imm_move(struct nv_rs_kms_device *dev, u32 head, s32 x, s32 y)
{
	void __iomem *cur_ctrl = dev->disp_bar0 + 0x58000U +
				 head * NV_UDISP_CHANNEL_STRIDE;
	u32 pos = (((u32)y & 0xffffU) << 16) | ((u32)x & 0xffffU);
	int tries;

	for (tries = 0; tries < 10 && readl(cur_ctrl + 0x008U) < 2U; tries++)
		udelay(1);
	if (readl(cur_ctrl + 0x008U) >= 2U) {
		writel(pos, cur_ctrl + 0x208U);
		writel(0U, cur_ctrl + 0x200U);
	}
}

static int kms_hw_commit_head(struct nv_rs_kms_device *dev,
			      const struct nv_rs_kms_head_commit *commit,
			      void __iomem **out_wait_win_ctrl,
			      u32 *out_wait_win_put)
{
	u32 head = commit->head;
	u32 head_stride = nvdisp_core_is_c9_plus(dev) ? 0x800U : 0x400U;
	u32 hbase = NVDISP_CORE_HEAD_BASE + head * head_stride;
	u32 win = head;
	void __iomem *core_ctrl = dev->disp_bar0;
	void __iomem *win_ctrl = dev->disp_bar0 + 0x10000U + win * NV_UDISP_CHANNEL_STRIDE;
	struct nv_rs_kms_head_state *hs;
	u64 cur_handle_id;
	bool needs_modeset, cursor_changed, will_flip, have_surface;

	if (dev->rm_disp_ready && !dev->connector_probe_ok && !dev->has_physical_connectors)
		return -EIO;
	if (!dev->disp_bar0 || !dev->has_physical_connectors)
		return 0;
	/* On a GPU with real connectors nothing below can be submitted without the
	 * core channel, so a failed core initialization must not turn every commit
	 * into a silent success: userspace would wait for a vblank for a frame the
	 * hardware never received. */
	if (!dev->hw_channels_ready)
		return -EIO;
	if (head >= NV_RS_KMS_MAX_HEADS || !dev->core_pb.cpu_va)
		return 0;

	hs = &dev->heads[head];

	if (!commit->enable) {
		u32 prev_dpy = hs->hw_dpy_id;
		bool prev_dsc = hs->hw_dsc_enabled;
		bool was_cleanup_only = hs->hw_disable_cleanup_pending;

		if (!hs->hw_active && !hs->hw_detach_pending && prev_dpy == 0U &&
		    hs->hw_pending_cleanup_dpy_mask != 0U) {
			/* Failed first enable never started active scanout: retry pending audio
			 * and DSC cleanup directly without detaching Core. */
			kms_audio_disable_head(dev, hs, false);
			if (!kms_dp_drain_head_pending_mask(dev, hs, 0U))
				return -EBUSY;
			return 0;
		}

		if (!hs->hw_disable_cleanup_pending) {
			if (!kms_hw_detach_head_core(dev, head)) {
				/* Detach is unconfirmed; force quiesce + full Core modeset if
				 * re-enabled. Keep compressed link controls armed while Core may
				 * still be scanning out compressed pixels (`prev_dsc`), but when
				 * Core never started compressed scanout finish any leftover
				 * uncommitted DSC cleanup and preserve monitor power-off fallback. */
				hs->hw_detach_pending = true;
				if (prev_dsc && prev_dpy != 0) {
					kms_dp_mark_dsc_cleanup(dev, prev_dpy, prev_dpy, prev_dpy);
				} else if (prev_dpy != 0) {
					if ((kms_dp_pending_dsc_mask(dev) & prev_dpy) != 0U)
						kms_dp_teardown_dsc_gsp(dev, prev_dpy);
					if (!kms_dp_is_disconnected(dev, prev_dpy) &&
					    kms_set_monitor_power_gsp(dev, prev_dpy, false) == 0)
						kms_dp_clear_pending_power_off(dev, prev_dpy);
				}
				return -EBUSY;
			}
			hs->hw_active = false;
			hs->hw_detach_pending = false;
			hs->hw_disable_cleanup_pending = true;
		} else {
			/* Retry unresolved audio cleanup independently of Core detach. */
			kms_audio_disable_head(dev, hs, false);
		}
		/* Core detach is confirmed (now or on a prior attempt). Stock
		 * ApplyProposedModeSetHwStateOneHeadShutDown does NOT push HEAD_SET_DSC_*
		 * during head disable; Sink DPCD 0x00160, GPU FEC, and 0x00120 tear down
		 * post-detach without resubmitting Core detach on cleanup-only retries. */
		if (prev_dpy != 0 &&
		    (prev_dsc || (kms_dp_pending_dsc_mask(dev) & prev_dpy) != 0U)) {
			if (prev_dsc)
				kms_dp_mark_dsc_cleanup(dev, prev_dpy, prev_dpy, prev_dpy);
			if (!kms_dp_teardown_dsc_gsp(dev, prev_dpy)) {
				hs->hw_pending_cleanup_dpy_mask |= prev_dpy;
				if (!was_cleanup_only)
					kms_dp_set_pending_power_off(dev, prev_dpy, true);
				hs->hw_dsc_enabled = false;
				memset(&hs->hw_dsc_plan, 0, sizeof(hs->hw_dsc_plan));
				return -EBUSY;
			}
			hs->hw_pending_cleanup_dpy_mask &= ~prev_dpy;
		}
		{
			bool power_off_ok = true;
			bool drain_ok;

			if (prev_dpy != 0 &&
			    !kms_dp_is_disconnected(dev, prev_dpy) &&
			    (!was_cleanup_only || kms_dp_has_pending_power_off(dev, prev_dpy))) {
				if (kms_set_monitor_power_gsp(dev, prev_dpy, false) == 0) {
					kms_dp_clear_pending_power_off(dev, prev_dpy);
				} else {
					kms_dp_set_pending_power_off(dev, prev_dpy, true);
					hs->hw_pending_cleanup_dpy_mask |= prev_dpy;
					power_off_ok = false;
				}
			}
			hs->hw_active = false;
			hs->hw_detach_pending = false;
			hs->hw_disable_cleanup_pending = false;
			hs->hw_dpy_id = 0;
			hs->hw_dsc_enabled = false;
			memset(&hs->hw_dsc_plan, 0, sizeof(hs->hw_dsc_plan));
			hs->hw_cursor_handle_id = 0;
			hs->hw_cursor_w = 0;
			hs->hw_fb_format = 0;
			memset(&hs->hw_mode, 0, sizeof(hs->hw_mode));
			drain_ok = kms_dp_drain_head_pending_mask(dev, hs, prev_dpy);
			if (!power_off_ok || !drain_ok)
				return -EBUSY;
			return 0;
		}
	}

	cur_handle_id = commit->cursor_mem ? commit->cursor_mem->handle_id : 0ULL;
	needs_modeset = !hs->hw_active ||
			hs->hw_detach_pending ||
			hs->hw_dpy_id != commit->dpy_id ||
			memcmp(&hs->hw_mode, &commit->mode, sizeof(hs->hw_mode)) != 0 ||
			(nvdisp_fourcc_is_10bpc(commit->fb_format) !=
			 nvdisp_fourcc_is_10bpc(hs->hw_fb_format));
	cursor_changed = (hs->hw_cursor_handle_id != cur_handle_id) ||
			 (hs->hw_cursor_w != commit->cursor_w);
	have_surface = (commit->primary_mem || commit->primary_dma_addr != 0) &&
		       commit->fb_width > 0 && commit->fb_height > 0;
	will_flip = dev->win_ready[head] && dev->win_pb[head].cpu_va &&
		    have_surface;
	/* A commit that carries a scanout surface has to go through the head's
	 * Window channel.  When that channel is not there nothing below submits
	 * the surface, and a zero return would have kms_commit_head() report the
	 * frame as flipped and advance flip_seq for content the hardware never
	 * received.  The core channel is checked the same way above. */
	if (have_surface && !will_flip) {
		pr_warn_ratelimited("nvidia_rs_modeset: head %u flip not programmed: %s\n",
				    head, dev->win_ready[head] ?
				    "window channel push buffer missing" :
				    "window channel not allocated");
		return -EIO;
	}

	/* Reserve Window pushbuffer space up front so Core modeset/cursor submission is never
	 * split from a Window flip that times out with -EBUSY. */
	if (will_flip &&
	    !nvdisp_pb_make_room(win_ctrl, &dev->win_pb[head], &dev->win_put[head], 128U))
		return -EBUSY;

	/* 1. Full Core modeset (ONLY on off->on, mode change, connector change, or bpc change).
	 * Programming Core FIRST guarantees window ownership, format/usage bounds, SOR crossbar,
	 * and DP/HDMI link training are active before the first Window channel flip. */
	if (needs_modeset && commit->mode.hdisplay > 0 && commit->mode.vdisplay > 0) {
		const struct nv_rs_kms_mode_timings *m = &commit->mode;
		bool is_c67d_plus = dev->caps.core_channel_class >= 0xc67dU;
		/* Turing (C57D) already validates the format, usage and usage-bounds
		 * words the way C67D does: the older encodings below are rejected with a
		 * display command error on TU106, so the new ones must not be gated on
		 * C67D. */
		bool is_c57d_plus = dev->caps.core_channel_class >= 0xc57dU;
		bool is_10bpc = nvdisp_fourcc_is_10bpc(commit->fb_format);
		u64 pclk_hz = (u64)m->pixel_clock_khz * 1000ULL;
		u32 pclk_lo = (u32)(pclk_hz & 0x7fffffffULL);
		u32 pclk_hi = (u32)((pclk_hz >> 31) & 0xfULL);
		u64 tmds_hz = is_10bpc ? div_u64(pclk_hz * 5ULL, 4U) : pclk_hz;
		u32 sync_w = (m->hsync_end > m->hsync_start) ?
			     (m->hsync_end - m->hsync_start) : 1U;
		u32 sync_h = (m->vsync_end > m->vsync_start) ?
			     (m->vsync_end - m->vsync_start) : 1U;
		u32 h_blank_end = (m->htotal > m->hsync_start) ?
				  (m->htotal - m->hsync_start) : sync_w;
		u32 v_blank_end = (m->vtotal > m->vsync_start) ?
				  (m->vtotal - m->vsync_start) : sync_h;
		u32 h_blank_start = h_blank_end + m->hdisplay;
		u32 v_blank_start = v_blank_end + m->vdisplay;
		u32 min_idle_lead = v_blank_end;
		u32 min_idle_trail = (m->vtotal > v_blank_start) ?
				     (m->vtotal - v_blank_start) : 0U;
		u32 vp = ((m->vdisplay & 0x7fffU) << 16) | (m->hdisplay & 0x7fffU);
		u32 max_sors = dev->caps.max_sors ? dev->caps.max_sors : 4U;
		u32 fallback_sor = (commit->sor_index < max_sors) ? commit->sor_index : (head % max_sors);
		u32 sor;
		u32 sor_proto;
		bool link_ok = true;
		/* NVC57D/NVC67D/NVC77D/NVC97D/NVCA7D_HEAD_SET_CONTROL_OUTPUT_RESOURCE:
		 * bits [1:0]=COMPLETE_RASTER (1), bit 2=NHSYNC, bit 3=NVSYNC,
		 * bits [7:4]=PIXEL_DEPTH (4=BPP_24_444 8bpc, 5=BPP_30_444 10bpc),
		 * bits [31:26]=EXT_PACKET_WIN_NONE (0x3f on C57D+; 0 selects WIN0 and faults). */
		u32 ctrl_or = 0x00000001U |
			      (is_10bpc ? 0x50U : 0x40U) |
			      ((m->flags & (1U << 1)) ? (1U << 2) : 0U) |
			      ((m->flags & (1U << 3)) ? (1U << 3) : 0U) |
			      ((dev->caps.core_channel_class >= 0xc57dU) ? (0x3fU << 26) : 0U);

		{
			int vrc = kms_validate_mode_locked(dev, commit->dpy_id,
							   commit->connector_type,
							   commit->sor_index, m,
							   commit->fb_format);

			if (vrc != 0) {
				pr_warn("nvidia_rs_modeset: head %u mode validation failed dpy=0x%x pclk=%lluHz core=0x%x rc=%d\n",
					head, commit->dpy_id, (unsigned long long)pclk_hz,
					dev->caps.core_channel_class, vrc);
				return vrc;
			}
		}
		if (!kms_hw_quiesce_heads_for_enable(dev, head, commit->dpy_id))
			return -EBUSY;
		if (!nvdisp_pb_make_room(core_ctrl, &dev->core_pb, &dev->core_put, 352U))
			return -EBUSY;
		/* Tear down prior audio only after mode validation, Core quiesce, and
		 * Core ring space checks succeed so a rejected/busy modeset never mutes
		 * currently running audio. */
		if (hs->hw_audio_active || hs->hw_audio_cleanup_mask != 0U) {
			u32 cur_dpy = hs->hw_audio_active ?
				      hs->hw_audio_dpy_id :
				      hs->hw_audio_cleanup_dpy_id;
			bool will_reenable = cur_dpy == commit->dpy_id &&
					     commit->audio_eld_len > 0U &&
					     (commit->connector_type == NV_RS_KMS_CONN_HDMI ||
					      commit->connector_type == NV_RS_KMS_CONN_DP);
			kms_audio_disable_head(dev, hs, will_reenable);
		}
		/* Reusing commit->dpy_id invalidates any prior disconnect observation. */
		if (commit->dpy_id != 0U)
			kms_dp_clear_disconnected(dev, commit->dpy_id);
		memset(&hs->pending_dsc_plan, 0, sizeof(hs->pending_dsc_plan));
		if (!hs->hw_active && hs->hw_dpy_id != 0 && hs->hw_dpy_id != commit->dpy_id) {
			u32 old_dpy = hs->hw_dpy_id;

			if ((kms_dp_pending_dsc_mask(dev) & old_dpy) != 0U &&
			    !kms_dp_teardown_dsc_gsp(dev, old_dpy)) {
				hs->hw_pending_cleanup_dpy_mask |= old_dpy;
			} else if (kms_dp_has_pending_power_off(dev, old_dpy)) {
				if (kms_set_monitor_power_gsp(dev, old_dpy, false) == 0) {
					kms_dp_clear_pending_power_off(dev, old_dpy);
					hs->hw_pending_cleanup_dpy_mask &= ~old_dpy;
				} else {
					hs->hw_pending_cleanup_dpy_mask |= old_dpy;
				}
			} else {
				hs->hw_pending_cleanup_dpy_mask &= ~old_dpy;
			}
			hs->hw_dpy_id = 0;
			hs->hw_disable_cleanup_pending = false;
		} else if (hs->hw_dpy_id == commit->dpy_id) {
			hs->hw_disable_cleanup_pending = false;
		}
		(void)kms_dp_drain_head_pending_mask(dev, hs, commit->dpy_id);
		sor = kms_assign_sor_gsp(dev, commit->dpy_id, fallback_sor);
		if (sor >= max_sors)
			sor = fallback_sor;
		sor_proto = kms_query_or_protocol_gsp(dev, commit->dpy_id,
						      commit->connector_type, tmds_hz);
		if (commit->connector_type == NV_RS_KMS_CONN_HDMI) {
			kms_enable_hdmi_gsp(dev, commit->dpy_id, true);
			if (sor_proto == NVDISP_SOR_PROTO_HDMI_FRL &&
			    !kms_train_hdmi_frl_gsp(dev, commit->dpy_id, tmds_hz))
				link_ok = false;
		} else if ((commit->connector_type == NV_RS_KMS_CONN_DP ||
			    commit->connector_type == NV_RS_KMS_CONN_EDP) &&
			   (sor_proto == NVDISP_SOR_PROTO_DP_A || sor_proto == NVDISP_SOR_PROTO_DP_B)) {
			/* A passive dual-mode adapter carries TMDS over the physical DP port. */
			link_ok = kms_train_dp_link_gsp(dev, commit->dpy_id, sor, head,
							sor_proto, m, pclk_hz, is_10bpc,
							hs->hw_dsc_enabled, &hs->pending_dsc_plan);
		}
		if (!link_ok) {
			/* Any prior active/pending-detach compressed head was already quiesced
			 * above; tear down any remaining pending sink/FEC cleanup for this display,
			 * and keep its bit armed in hw_pending_cleanup_dpy_mask if rollback fails
			 * without clobbering any other display still queued on this head. */
			kms_dp_record_rollback_cleanup(dev, hs, commit->dpy_id);
			hs->hw_active = false;
			hs->hw_dsc_enabled = false;
			memset(&hs->hw_dsc_plan, 0, sizeof(hs->hw_dsc_plan));
			return -EIO;
		}
		if (!hs->pending_dsc_plan.dsc_enabled &&
		    !(sor_proto == NVDISP_SOR_PROTO_DP_A || sor_proto == NVDISP_SOR_PROTO_DP_B) &&
		    (kms_dp_pending_dsc_mask(dev) & commit->dpy_id) != 0U) {
			if (!kms_dp_teardown_dsc_gsp(dev, commit->dpy_id)) {
				hs->hw_pending_cleanup_dpy_mask |= commit->dpy_id;
				hs->hw_active = false;
				hs->hw_dsc_enabled = false;
				memset(&hs->hw_dsc_plan, 0, sizeof(hs->hw_dsc_plan));
				return -EIO;
			}
			hs->hw_pending_cleanup_dpy_mask &= ~commit->dpy_id;
		}
		if (!nvdisp_pb_make_room(core_ctrl, &dev->core_pb, &dev->core_put,
					 hs->pending_dsc_plan.dsc_enabled ? 672U : 352U)) {
			kms_dp_record_rollback_cleanup(dev, hs, commit->dpy_id);
			hs->hw_active = false;
			hs->hw_dsc_enabled = false;
			memset(&hs->hw_dsc_plan, 0, sizeof(hs->hw_dsc_plan));
			return -EBUSY;
		}
		kms_set_monitor_power_gsp(dev, commit->dpy_id, true);
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				NVDISP_CORE_WIN_SET_CTRL_BASE + win * 0x80U, head & 0xfU);
		/* The primary plane advertises packed RGB at 2, 4 and 8 bytes per pixel. */
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				NVDISP_CORE_WIN_SET_CTRL_BASE + NVDISP_CORE_WIN_FMT_BOUNDS_OFF +
				win * 0x80U, is_c57d_plus ? 0x0eU : 0x0003ffffU);
		if (dev->caps.core_channel_class >= 0xc57dU) {
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					NVDISP_CORE_WIN_SET_CTRL_BASE + NVDISP_CORE_WIN_MAX_SCALE_OFF +
					win * 0x80U, NVDISP_SCALE_FACTOR_1X_XY);
		}
		/* C57D+ unscaled viewport: allow ILUT/TMO LUT and two input taps.
		 * At unity scale nvGetMaxPixelsFetchedPerLine is width + 14 + 8. */
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				NVDISP_CORE_WIN_SET_CTRL_BASE + NVDISP_CORE_WIN_USAGE_BOUNDS_OFF +
				win * 0x80U, is_c57d_plus ? 0x10110000U | ((m->hdisplay + 22U) & 0x7fffU)
							  : 0x00120000U);
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				NVDISP_CORE_SOR_SET_CTRL_BASE + sor * 0x20U,
				((sor_proto & 0xfU) << 8) | (1U << head));
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_CONTROL_OR, ctrl_or);
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_CONTROL, 0U);
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_OUTPUT_SCALER, 0x00000011U);
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_PCLK_CFG, 0U);
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_DISPLAY_ID0, commit->dpy_id);
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_PCLK_FREQ, pclk_lo);
		if (nvdisp_core_is_c9_plus(dev)) {
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_PCLK_FREQ_HI, pclk_hi);
		}
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_PCLK_MAX, pclk_lo);
		if (nvdisp_core_is_c9_plus(dev)) {
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_PCLK_MAX_HI, pclk_hi);
		}
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_MAX_OUT_SCALE, NVDISP_SCALE_FACTOR_1X_XY);
		/* C57D+ and C67D/C77D+: cursor up to 256x256, OLUT allowed, two output
		 * scaler taps. */
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_USAGE_BOUNDS, is_c57d_plus ? 0x1014U : 0x4U);
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_RASTER_SIZE,
				((m->vtotal & 0x7fffU) << 16) |
				(m->htotal & 0x7fffU));
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_RASTER_SYNC,
				(((sync_h - 1U) & 0x7fffU) << 16) |
				((sync_w - 1U) & 0x7fffU));
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_RASTER_BLK_END,
				(((v_blank_end - 1U) & 0x7fffU) << 16) |
				((h_blank_end - 1U) & 0x7fffU));
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_RASTER_BLK_ST,
				(((v_blank_start - 1U) & 0x7fffU) << 16) |
				((h_blank_start - 1U) & 0x7fffU));
		if (min_idle_lead < 2U) {
			min_idle_lead = 2U;
			min_idle_trail = 1U;
		}
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_MIN_FRAME_IDLE,
				((min_idle_trail & 0x7fffU) << 16) |
				(min_idle_lead & 0x7fffU));
		if (is_c67d_plus) {
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_HBLANK_DELAY, 0U);
		}
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_VP_POINT_IN, 0U);
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_VP_SIZE_IN, vp);
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_VP_OUT_ADJUST, 0U);
		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				hbase + NVDISP_HEAD_SET_VP_SIZE_OUT, vp);
		if (hs->crc_notifier_ready && hs->crc_notifier_ctxdma != 0) {
			/* Arm NVC37D/NVC77D_HEAD_SET_CONTEXT_DMA_CRC + HEAD_SET_CRC_CONTROL:
			 * DP_A/DP_B use PRIMARY_CRC_SF (0x30), while TMDS/HDMI_FRL use
			 * PRIMARY_CRC_SOR(sor) (0x50 + sor) (EvoStartHeadCRC32CaptureC3).
			 * CONTROLLING_CHANNEL bits [4:0] = head's Window channel index. */
			u32 crc_src = (sor_proto == NVDISP_SOR_PROTO_DP_A ||
				       sor_proto == NVDISP_SOR_PROTO_DP_B) ?
				      0x30U : (0x50U + (sor & 0x7U));

			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_CONTEXT_DMA_CRC,
					hs->crc_notifier_ctxdma);
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					hbase + NVDISP_HEAD_SET_CRC_CONTROL,
					(crc_src << 12) | (win & 0x1fU));
		}

		kms_hw_push_dsc_core(dev, hbase, &hs->pending_dsc_plan);
		kms_hw_push_cursor_core(dev, hbase, commit);

		nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
				NVDISP_CORE_UPDATE, 0x1U);
		nvdisp_pb_kickoff(core_ctrl, dev->core_put);

		hs->hw_active = true;
		hs->hw_detach_pending = false;
		hs->hw_disable_cleanup_pending = false;
		hs->hw_dpy_id = commit->dpy_id;
		hs->hw_pending_cleanup_dpy_mask &= ~commit->dpy_id;
		kms_dp_clear_pending_power_off(dev, commit->dpy_id);
		{
			u32 oh_idx;

			for (oh_idx = 0; oh_idx < NV_RS_KMS_MAX_HEADS; oh_idx++) {
				struct nv_rs_kms_head_state *oh = &dev->heads[oh_idx];

				if (oh_idx != head) {
					oh->hw_pending_cleanup_dpy_mask &= ~commit->dpy_id;
					if (!oh->hw_active && oh->hw_dpy_id == commit->dpy_id) {
						oh->hw_disable_cleanup_pending = false;
						oh->hw_dpy_id = 0;
					}
				}
			}
		}
		hs->hw_sor = sor;
		hs->hw_sor_proto = sor_proto;
		hs->hw_dsc_enabled = (hs->pending_dsc_plan.dsc_enabled != 0U);
		hs->hw_dsc_plan = hs->pending_dsc_plan;
		hs->hw_mode = commit->mode;
		hs->hw_fb_format = commit->fb_format;
		hs->hw_cursor_handle_id = cur_handle_id;
		hs->hw_cursor_w = commit->cursor_w;
		kms_audio_enable_head(dev, head, hs, commit);
	} else {
		if (cursor_changed) {
			/* Fast Core update for cursor image/enable change without modeset or link retrain. */
			if (!nvdisp_pb_make_room(core_ctrl, &dev->core_pb, &dev->core_put, 64U))
				return -EBUSY;
			kms_hw_push_cursor_core(dev, hbase, commit);
			nvdisp_pb_push1(&dev->core_pb, &dev->core_put,
					NVDISP_CORE_UPDATE, 0x1U);
			nvdisp_pb_kickoff(core_ctrl, dev->core_put);
			hs->hw_cursor_handle_id = cur_handle_id;
			hs->hw_cursor_w = commit->cursor_w;
		}
		if (hs->hw_active) {
			bool want_audio = (commit->audio_eld_len > 0U &&
					   (commit->connector_type == NV_RS_KMS_CONN_HDMI ||
					    commit->connector_type == NV_RS_KMS_CONN_DP));
			if (!want_audio &&
			    (hs->hw_audio_active || hs->hw_audio_cleanup_mask != 0U)) {
				kms_audio_disable_head(dev, hs, false);
			} else if (want_audio &&
				   (!hs->hw_audio_active ||
				    hs->hw_audio_dpy_id != commit->dpy_id ||
				    hs->hw_audio_eld_len != commit->audio_eld_len ||
				    hs->hw_audio_max_freq != commit->audio_max_freq ||
				    memcmp(hs->hw_audio_eld, commit->audio_eld,
					   min_t(u32, commit->audio_eld_len,
						 NV_RS_KMS_ELD_MAX_BYTES)) != 0)) {
				kms_audio_enable_head(dev, head, hs, commit);
			}
		}
	}

	/* 2. Program Window[head] channel surface geometry, format, storage & address (fast flip path). */
	if (will_flip) {
		u32 fmt = nvdisp_fourcc_to_hw_fmt(dev->caps.window_channel_class,
						  commit->fb_format);
		u32 wh = ((commit->fb_height & 0x7fffU) << 16) |
			 (commit->fb_width & 0x7fffU);
		bool is_bl = (commit->fb_modifier == 0ULL) ? false :
			     (((commit->fb_modifier >> 56) == 0x03ULL) ?
			      ((commit->fb_modifier & 0x10ULL) != 0ULL) :
			      (commit->primary_mem ? (commit->primary_mem->block_linear != 0) : false));
		bool is_vid = commit->primary_mem ? (commit->primary_mem->is_vidmem != 0) : false;
		u32 storage;
		u64 addr = is_vid ? (commit->primary_mem->vram_offset + commit->fb_offset)
				  : (commit->primary_dma_addr + commit->fb_offset);

		/* Never emit a Blackwell C9/CA VALID=1 surface descriptor pointing at DMA 0x0. */
		if (dev->caps.window_channel_class >= 0xc97eU && addr == 0ULL)
			goto out_cursor_imm;

		if (is_bl) {
			u32 log2_gobs = 4U;
			if ((commit->fb_modifier >> 56) == 0x03ULL)
				log2_gobs = (u32)(commit->fb_modifier & 0xfULL);
			storage = log2_gobs & 0xfU;
		} else {
			/* Pitch storage: 0x10 on C3/C5 (Volta/Turing), 0x00 on C6+ (Ampere/Ada+). */
			storage = (dev->caps.window_channel_class >= 0xc67eU) ? 0x00U : 0x10U;
		}

		nvdisp_pb_push1(&dev->win_pb[head], &dev->win_put[head],
				NVDISP_WIN_SET_SIZE, wh);
		nvdisp_pb_push1(&dev->win_pb[head], &dev->win_put[head],
				NVDISP_WIN_SET_STORAGE, storage);
		nvdisp_pb_push1(&dev->win_pb[head], &dev->win_put[head],
				NVDISP_WIN_SET_PARAMS, fmt);
		nvdisp_pb_push1(&dev->win_pb[head], &dev->win_put[head],
				NVDISP_WIN_SET_PLANAR_STRG0,
				(commit->fb_pitch >> 6) & 0x1fffU);
		if (dev->caps.window_channel_class >= 0xc97eU) {
			/* Blackwell C9+ aperture: VIDMEM = 0x4, SYSMEM_COH = 0xc (nvdisp_pushbuf.rs). */
			u32 aperture = is_vid ? 0x4U : 0xcU;
			u32 lo = ((u32)(addr & ~0xfULL)) |
				 (is_bl ? 0x2U : 0x0U) | aperture | 0x1U;
			nvdisp_pb_push1(&dev->win_pb[head], &dev->win_put[head],
					NVDISP_WIN_SET_SURF_HI_ISO0, (u32)(addr >> 32));
			nvdisp_pb_push1(&dev->win_pb[head], &dev->win_put[head],
					NVDISP_WIN_SET_SURF_LO_ISO0, lo);
		} else if (commit->primary_mem && commit->primary_mem->rm_ctxdma_handle != 0) {
			nvdisp_pb_push1(&dev->win_pb[head], &dev->win_put[head],
					NVDISP_WIN_SET_CTX_DMA_ISO0,
					commit->primary_mem->rm_ctxdma_handle);
			nvdisp_pb_push1(&dev->win_pb[head], &dev->win_put[head],
					NVDISP_WIN_SET_OFFSET_ISO0,
					(u32)(commit->fb_offset >> 8));
		}
		nvdisp_pb_push1(&dev->win_pb[head], &dev->win_put[head],
				NVDISP_WIN_SET_CROPPED_SIZE_IN, wh);
		nvdisp_pb_push1(&dev->win_pb[head], &dev->win_put[head],
				NVDISP_WIN_SET_SIZE_OUT, wh);
		/* Program NVC37E..NVC97E_SET_PRESENT_CONTROL (0x0308, EvoFlipC3Common):
		 * - async/tearing flip: BEGIN_MODE=IMMEDIATE (1<<4), MIN_PRESENT_INTERVAL=0
		 * - vsync flip:         BEGIN_MODE=NON_TEARING (0),  MIN_PRESENT_INTERVAL=1
		 * UPDATE (0x0200) is always the flip trigger (0x1). */
		nvdisp_pb_push1(&dev->win_pb[head], &dev->win_put[head],
				NVDISP_WIN_SET_CONTROL,
				commit->tearing ? NVDISP_WIN_PRESENT_CTRL_IMMEDIATE
						: NVDISP_WIN_PRESENT_CTRL_NON_TEARING);
		nvdisp_pb_push1(&dev->win_pb[head], &dev->win_put[head],
				NVDISP_WIN_UPDATE, 0x1U);
		nvdisp_pb_kickoff(win_ctrl, dev->win_put[head]);
		/* For immediate tearing flips, defer the window-channel idle wait until
		 * after dev->commit_lock is released so a slow flip on one head does not
		 * block commits on other heads (#1650). */
		if (commit->tearing && out_wait_win_ctrl && out_wait_win_put) {
			*out_wait_win_ctrl = win_ctrl;
			*out_wait_win_put = dev->win_put[head];
		}
	}

	/* 3. Update CursorImm PIO hotspot position if a hardware cursor is attached. */
out_cursor_imm:
	if (commit->cursor_mem && dev->cursor_ready[head] &&
	    dev->caps.cursor_channel_class != 0)
		kms_hw_cursor_imm_move(dev, head, commit->cursor_x, commit->cursor_y);
	return 0;
}

static int kms_move_cursor(struct nv_rs_kms_device *dev, u32 head, s32 x, s32 y)
{
	struct nv_rs_kms_head_state *hs;

	if (!dev || head >= dev->num_heads)
		return -EINVAL;

	mutex_lock(&nv_rs_kms_lock);
	hs = &dev->heads[head];
	if (!dev->disp_bar0 || !dev->cursor_ready[head] ||
	    dev->caps.cursor_channel_class == 0 ||
	    !hs->hw_active || hs->hw_cursor_handle_id == 0) {
		mutex_unlock(&nv_rs_kms_lock);
		return -EINVAL;
	}
	kms_hw_cursor_imm_move(dev, head, x, y);
	mutex_unlock(&nv_rs_kms_lock);
	return 0;
}

static int kms_commit_head(struct nv_rs_kms_device *dev,
			   const struct nv_rs_kms_head_commit *commit)
{
	struct nv_rs_kms_head_state *hs;
	void __iomem *wait_win_ctrl = NULL;
	u32 wait_win_put = 0;
	int ret;

	if (!dev || !commit || commit->head >= dev->num_heads)
		return -EINVAL;

	hs = &dev->heads[commit->head];
	mutex_lock(&dev->commit_lock);
	if (dev->h_client != 0U) {
		mutex_lock(&nv_rs_kms_lock);
		kms_dp_adopt_retained_cleanups_locked(dev);
		mutex_unlock(&nv_rs_kms_lock);
	}
	ret = kms_hw_commit_head(dev, commit, &wait_win_ctrl, &wait_win_put);
	if (ret == 0) {
		mutex_lock(&nv_rs_kms_lock);
		hs->active = commit->enable;
		hs->dpy_id = commit->dpy_id;
		if (commit->enable) {
			hs->mode = commit->mode;
			hs->flip_seq++;
		}
		mutex_unlock(&nv_rs_kms_lock);
	}
	mutex_unlock(&dev->commit_lock);
	if (ret == 0 && wait_win_ctrl && !nvdisp_pb_wait_idle(wait_win_ctrl, wait_win_put))
		return -ETIMEDOUT;
	return ret;
}

static int kms_enable_vblank(struct nv_rs_kms_device *dev, u32 head)
{
	struct nv_rs_kms_head_state *hs;
	unsigned long flags;

	if (!dev || head >= dev->num_heads)
		return -EINVAL;

	hs = &dev->heads[head];
	spin_lock_irqsave(&hs->vblank_work_lock, flags);
	atomic_set(&hs->hw_vblank_seen, 0);
	if (atomic_xchg(&hs->vblank_enabled, 1) == 0 && nv_rs_kms_wq)
		queue_delayed_work(nv_rs_kms_wq, &hs->vblank_work,
				   kms_vblank_delay_jiffies(hs));
	spin_unlock_irqrestore(&hs->vblank_work_lock, flags);
	return 0;
}

static void kms_disable_vblank(struct nv_rs_kms_device *dev, u32 head)
{
	struct nv_rs_kms_head_state *hs;
	unsigned long flags;

	if (!dev || head >= dev->num_heads)
		return;

	hs = &dev->heads[head];
	/* Use irq-safe spinlock (never sleeping mutex) because DRM core invokes
	 * disable_vblank from its softirq vblank-disable timer with IRQs disabled. */
	spin_lock_irqsave(&hs->vblank_work_lock, flags);
	atomic_set(&hs->vblank_enabled, 0);
	if (atomic_read(&hs->vblank_waiters_count) == 0)
		cancel_delayed_work(&hs->vblank_work);
	spin_unlock_irqrestore(&hs->vblank_work_lock, flags);
}

static int kms_get_crc32(struct nv_rs_kms_device *dev, u32 head,
			 u32 *comp_crc, u32 *rg_crc, u32 *out_crc)
{
	struct nv_rs_kms_head_state *hs;
	const u32 *src;
	u32 *words;
	int i, rc;

	if (!dev || head >= dev->num_heads)
		return -EINVAL;
	if (comp_crc)
		*comp_crc = 0;
	if (rg_crc)
		*rg_crc = 0;
	if (out_crc)
		*out_crc = 0;
	hs = &dev->heads[head];
	if (!dev->disp_bar0 || !dev->hw_channels_ready ||
	    !hs->crc_notifier_ready || !hs->crc_notifier_buf.cpu_va)
		return -ENODEV;
	words = kmalloc_array(336u, sizeof(u32), GFP_KERNEL);
	if (!words)
		return -ENOMEM;
	src = (const u32 *)hs->crc_notifier_buf.cpu_va;
	rmb();
	for (i = 0; i < 336; i++)
		words[i] = READ_ONCE(src[i]);
	rc = nv_rs_nvkms_decode_crc32_notifier(words, comp_crc, rg_crc, out_crc);
	kfree(words);
	return rc;
}

/* ---- Semaphore Surface Explicit Sync Engine ---- */

static struct nv_rs_kms_semsurf *kms_semsurf_create(struct nv_rs_kms_device *dev,
						    u64 size)
{
	struct nv_rs_kms_semsurf *ss;
	u64 count;

	(void)dev;
	if (size < sizeof(u64))
		size = PAGE_SIZE;
	count = min_t(u64, size / sizeof(u64), 4096ULL);

	ss = kzalloc(sizeof(*ss), GFP_KERNEL);
	if (!ss)
		return NULL;
	ss->values = kvcalloc(count, sizeof(u64), GFP_KERNEL);
	if (!ss->values) {
		kfree(ss);
		return NULL;
	}
	ss->count = count;
	spin_lock_init(&ss->lock);
	INIT_LIST_HEAD(&ss->waiters);
	return ss;
}

static void kms_semsurf_destroy(struct nv_rs_kms_device *dev,
				struct nv_rs_kms_semsurf *ss);

static struct nv_rs_kms_semsurf *kms_semsurf_import(struct nv_rs_kms_device *dev,
						    u32 rm_client, u32 rm_object,
						    u64 size)
{
	struct nv_rs_kms_semsurf *ss;

	ss = kms_semsurf_create(dev, size);
	if (!ss)
		return NULL;
	if (rm_client != 0 || rm_object != 0) {
		u32 h_dup;
		u32 ref_mem[2] = { 0, 0 };

		if (!dev || !dev->h_client || rm_client == 0 || rm_object == 0 ||
		    rm_client == dev->h_client) {
			kms_semsurf_destroy(dev, ss);
			return NULL;
		}
		h_dup = 0x000b0000U +
			((u32)atomic64_inc_return(&nv_rs_kms_handle_gen) & 0xffffU);
		/* Exact `nvKmsKapiImportSemaphoreSurface` sequence:
		 * 1. DupObject (0x37) the user's 0x00da NV_SEMAPHORE_SURFACE under h_subdevice
		 *    (RM enforces requester share policy on non-modeset source clients).
		 * 2. NV_SEMSURF_CTRL_CMD_REF_MEMORY (0x00da0001, 8 bytes) to verify class 0x00da
		 *    and acquire backing memory handles. */
		if (kms_rm_dup(dev->h_client, NV_KMS_H_SUBDEVICE, h_dup,
			       rm_client, rm_object, 0) != 0) {
			kms_semsurf_destroy(dev, ss);
			return NULL;
		}
		ss->rm_client = dev->h_client;
		ss->rm_semsurf_handle = h_dup;
		if (kms_rm_control(dev->h_client, h_dup, NV_SEMSURF_CMD_REF_MEMORY,
				   ref_mem, sizeof(ref_mem)) != 0) {
			kms_semsurf_destroy(dev, ss);
			return NULL;
		}
		ss->rm_sem_mem_handle = ref_mem[0];
		ss->rm_max_mem_handle = ref_mem[1];
	}
	return ss;
}

static void kms_semsurf_waiter_put(struct nv_rs_kms_semsurf_waiter *w)
{
	if (w && refcount_dec_and_test(&w->refs))
		kfree(w);
}

static void kms_semsurf_rm_callback_ex(void *arg, void *data, u32 h_event,
				       u32 data_val, u32 status)
{
	struct nv_rs_kms_semsurf_waiter *w = arg;
	struct nv_rs_kms_semsurf *ss;
	nv_rs_kms_semsurf_cb_t cb = NULL;
	void *ctx = NULL;
	unsigned long flags;

	(void)data;
	(void)h_event;
	(void)data_val;
	(void)status;

	if (!w || !w->ss)
		return;
	ss = w->ss;
	spin_lock_irqsave(&ss->lock, flags);
	if (w->armed) {
		w->armed = false;
		list_del_init(&w->link);
		cb = w->cb;
		ctx = w->ctx;
	}
	spin_unlock_irqrestore(&ss->lock, flags);

	if (cb)
		cb(ctx);
	kms_semsurf_waiter_put(w);
}

static void kms_semsurf_destroy(struct nv_rs_kms_device *dev,
				struct nv_rs_kms_semsurf *ss)
{
	struct nv_rs_kms_semsurf_waiter *w, *tmp;
	LIST_HEAD(pending);
	unsigned long flags;

	if (!ss)
		return;

	/* Free the RM 0x00da object BEFORE freeing waiters/ss: kms_rm_free()
	 * purges queued kernel callbacks and waits for any in-flight callback
	 * on this handle to return, preventing use-after-free. */
	if (dev && ss->rm_client != 0) {
		if (ss->rm_semsurf_handle)
			kms_rm_free(ss->rm_client, NV_KMS_H_SUBDEVICE, ss->rm_semsurf_handle);
		if (ss->rm_max_mem_handle &&
		    ss->rm_max_mem_handle != ss->rm_sem_mem_handle)
			kms_rm_free(ss->rm_client, NV_KMS_H_DEVICE, ss->rm_max_mem_handle);
		if (ss->rm_sem_mem_handle)
			kms_rm_free(ss->rm_client, NV_KMS_H_DEVICE, ss->rm_sem_mem_handle);
	}

	spin_lock_irqsave(&ss->lock, flags);
	list_splice_init(&ss->waiters, &pending);
	spin_unlock_irqrestore(&ss->lock, flags);

	list_for_each_entry_safe(w, tmp, &pending, link) {
		list_del_init(&w->link);
		kms_semsurf_waiter_put(w);
	}
	kvfree(ss->values);
	kfree(ss);
}

static u64 kms_semsurf_read(struct nv_rs_kms_semsurf *ss, u64 index)
{
	unsigned long flags;
	u64 val = 0;

	if (!ss)
		return 0;
	if (ss->rm_client != 0U && ss->rm_semsurf_handle != 0U) {
		if (nv_rs_modeset_read_semsurf(ss->rm_client,
					       ss->rm_semsurf_handle,
					       index, &val) != 0)
			return 0;
		return val;
	}
	if (index >= ss->count)
		return 0;
	spin_lock_irqsave(&ss->lock, flags);
	val = ss->values[index];
	spin_unlock_irqrestore(&ss->lock, flags);
	return val;
}

static int kms_semsurf_signal(struct nv_rs_kms_semsurf *ss, u64 index, u64 value)
{
	struct nv_rs_kms_semsurf_waiter *w, *tmp;
	LIST_HEAD(ready);
	unsigned long flags;

	if (!ss)
		return -EINVAL;

	if (ss->rm_client != 0U && ss->rm_semsurf_handle != 0U) {
		u64 params[2] = { index, value };
		u32 st = kms_rm_control(ss->rm_client, ss->rm_semsurf_handle,
					NV_SEMSURF_CMD_SET_VALUE,
					params, sizeof(params));
		if (st == NV_ERR_BUSY_RETRY)
			return -EAGAIN;
		if (st != 0U)
			return -EIO;
		return 0;
	}

	if (index >= ss->count)
		return -EINVAL;

	spin_lock_irqsave(&ss->lock, flags);
	ss->values[index] = value;
	list_for_each_entry_safe(w, tmp, &ss->waiters, link) {
		if (w->index == index && value >= w->wait_value) {
			w->armed = false;
			list_move_tail(&w->link, &ready);
		}
	}
	spin_unlock_irqrestore(&ss->lock, flags);

	list_for_each_entry_safe(w, tmp, &ready, link) {
		nv_rs_kms_semsurf_cb_t cb = w->cb;
		void *ctx = w->ctx;

		list_del_init(&w->link);
		kms_semsurf_waiter_put(w);
		if (cb)
			cb(ctx);
	}
	return 0;
}

static int kms_semsurf_register_waiter(struct nv_rs_kms_semsurf *ss,
				       u64 index, u64 wait_value,
				       nv_rs_kms_semsurf_cb_t cb, void *ctx,
				       struct nv_rs_kms_semsurf_waiter **out_waiter)
{
	struct nv_rs_kms_semsurf_waiter *w;
	unsigned long flags;
	unsigned long id;
	bool rm_backed;

	if (!ss || !out_waiter)
		return -EINVAL;
	rm_backed = (ss->rm_client != 0U && ss->rm_semsurf_handle != 0U);
	if (!rm_backed && index >= ss->count)
		return -EINVAL;
	*out_waiter = NULL;

	w = kzalloc(sizeof(*w), GFP_KERNEL);
	if (!w)
		return -ENOMEM;

	do {
		id = (unsigned long)atomic_long_inc_return(&nv_rs_kms_waiter_id_gen);
	} while (id == 0);

	INIT_LIST_HEAD(&w->link);
	w->ss = ss;
	w->id = id;
	w->index = index;
	w->wait_value = wait_value;
	w->cb = cb;
	w->ctx = ctx;
	w->armed = true;
	w->rm_backed = rm_backed;

	if (rm_backed) {
		u64 params[4];
		u32 st;

		/* Ref 1: RM callback/list ownership. Ref 2: local register_waiter
		 * ownership so an immediate callback on another CPU cannot free w
		 * before we inspect st below. */
		refcount_set(&w->refs, 2);
		w->kcb.func = kms_semsurf_rm_callback_ex;
		w->kcb.arg = w;

		spin_lock_irqsave(&ss->lock, flags);
		list_add_tail(&w->link, &ss->waiters);
		spin_unlock_irqrestore(&ss->lock, flags);

		*out_waiter = (struct nv_rs_kms_semsurf_waiter *)(uintptr_t)id;
		params[0] = index;
		params[1] = wait_value;
		params[2] = 0ULL; /* newValue = 0 (notify only, no auto-update) */
		params[3] = (u64)(uintptr_t)&w->kcb;
		st = kms_rm_control(ss->rm_client, ss->rm_semsurf_handle,
				    NV_SEMSURF_CMD_REGISTER_WAITER,
				    params, sizeof(params));
		if (st == 0U) {
			kms_semsurf_waiter_put(w); /* Drop local ref; RM owns remaining ref. */
			return 0;
		}

		/* Not registered in RM (already signaled or error): unlink & free. */
		*out_waiter = NULL;
		spin_lock_irqsave(&ss->lock, flags);
		if (w->armed) {
			w->armed = false;
			list_del_init(&w->link);
		}
		spin_unlock_irqrestore(&ss->lock, flags);
		kms_semsurf_waiter_put(w); /* Drop RM/list ref. */
		kms_semsurf_waiter_put(w); /* Drop local ref. */

		if (st == NV_RM_STATUS_ALREADY_SIGNALLED)
			return 1;
		if (st == NV_ERR_BUSY_RETRY)
			return -EAGAIN;
		return -EIO;
	}

	refcount_set(&w->refs, 1);
	spin_lock_irqsave(&ss->lock, flags);
	if (ss->values[index] >= wait_value) {
		spin_unlock_irqrestore(&ss->lock, flags);
		kfree(w);
		return 1; /* Already signaled. */
	}
	*out_waiter = (struct nv_rs_kms_semsurf_waiter *)(uintptr_t)id;
	list_add_tail(&w->link, &ss->waiters);
	spin_unlock_irqrestore(&ss->lock, flags);

	return 0;
}

static bool kms_semsurf_cancel_waiter(struct nv_rs_kms_semsurf *ss,
				      struct nv_rs_kms_semsurf_waiter *waiter)
{
	struct nv_rs_kms_semsurf_waiter *w, *tmp, *matched = NULL;
	unsigned long target_id = (unsigned long)(uintptr_t)waiter;
	unsigned long flags;
	u64 index = 0, wait_value = 0, notify_handle = 0;
	bool rm_backed = false;

	if (!ss || target_id == 0)
		return false;

	spin_lock_irqsave(&ss->lock, flags);
	list_for_each_entry_safe(w, tmp, &ss->waiters, link) {
		if (w->id == target_id && w->armed) {
			matched = w;
			rm_backed = w->rm_backed;
			if (rm_backed) {
				refcount_inc(&w->refs);
				index = w->index;
				wait_value = w->wait_value;
				notify_handle = (u64)(uintptr_t)&w->kcb;
			} else {
				w->armed = false;
				list_del_init(&w->link);
			}
			break;
		}
	}
	spin_unlock_irqrestore(&ss->lock, flags);

	if (!matched)
		return false;

	if (!rm_backed) {
		kms_semsurf_waiter_put(matched);
		return true;
	}

	{
		u64 params[3] = { index, wait_value, notify_handle };
		u32 st = kms_rm_control(ss->rm_client, ss->rm_semsurf_handle,
					NV_SEMSURF_CMD_UNREGISTER_WAITER,
					params, sizeof(params));
		bool canceled = false;

		if (st == 0U) {
			spin_lock_irqsave(&ss->lock, flags);
			if (matched->armed) {
				matched->armed = false;
				list_del_init(&matched->link);
				canceled = true;
			}
			spin_unlock_irqrestore(&ss->lock, flags);
			if (canceled)
				kms_semsurf_waiter_put(matched); /* Drop RM/list ref. */
		}
		kms_semsurf_waiter_put(matched); /* Drop temporary lookup ref. */
		return canceled;
	}
}

static int kms_open_for_rm_device(u32 rm_device_id,
				  struct nv_rs_kms_device **out_dev)
{
	u32 gpu_ids[NV_RS_KMS_MAX_GPUS];
	u32 count;
	u32 gpu_id = 0;

	if (!out_dev)
		return -EINVAL;
	*out_dev = NULL;

	count = kms_enumerate_gpus(gpu_ids, NV_RS_KMS_MAX_GPUS);
	if (rm_device_id < count) {
		gpu_id = gpu_ids[rm_device_id];
		return kms_open_device(gpu_id, out_dev);
	}
	if (!virtual_display)
		return 0;

	if (kms_open_device(gpu_id, out_dev) != 0)
		*out_dev = NULL;
	return 0;
}

static int kms_publish_perm_grant_fd(s32 fd, u64 owner_id, u32 owner_dev_handle,
				     u32 rm_dev_id, u32 perm_type,
				     const u8 *payload);

static int kms_grant_permissions(struct nv_rs_kms_device *dev, u64 issuer_id,
				 s32 fd, u32 dpy_id, u32 type)
{
	u8 payload[128];
	u32 eff_dpy = dpy_id ? dpy_id : 1u;
	u32 rm_inst = 0;
	int rc;

	/* Stock 580.178.04 nvidia-drm-drv.c:1375 admits MODESET (2) and SUB_OWNER (3)
	 * on DRM_IOCTL_NVIDIA_GRANT_PERMISSIONS (NV_DRM_PERMISSIONS_TYPE_MODESET/SUB_OWNER). */
	if (!dev || issuer_id == 0 || fd < 0 || (type != 2U && type != 3U))
		return -EINVAL;
	rc = kms_find_device_instance_strict(dev->gpu_id, &rm_inst);
	if (rc != 0)
		return rc;
	memset(payload, 0, sizeof(payload));
	memcpy(payload, &eff_dpy, sizeof(eff_dpy));
	return kms_publish_perm_grant_fd(fd, issuer_id, 1u, rm_inst, type, payload);
}

static int kms_revoke_permissions(struct nv_rs_kms_device *dev, u64 issuer_id,
				  u32 dpy_id, u32 type)
{
	u32 rm_inst = 0;
	int rc;

	if (!dev || issuer_id == 0 || (type != 2U && type != 3U))
		return -EINVAL;
	rc = kms_find_device_instance_strict(dev->gpu_id, &rm_inst);
	if (rc != 0)
		return rc;
	mutex_lock(&nv_rs_modeset_owner_lock);
	rc = nv_rs_nvkms_perm_revoke(issuer_id, rm_inst, 1u << type, dpy_id);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	return rc;
}

static void kms_release_issuer_permissions(u64 issuer_id)
{
	if (issuer_id == 0)
		return;
	mutex_lock(&nv_rs_modeset_owner_lock);
	nv_rs_nvkms_state_rel_file(issuer_id);
	mutex_unlock(&nv_rs_modeset_owner_lock);
}

static void kms_set_drm_master(u32 gpu_id, u32 pid, u64 start_time)
{
	nv_rs_gpu_nice_set_drm_master(gpu_id, pid, start_time);
}

int nv_rs_kms_get_ops_v2(struct nv_rs_kms_ops *out_ops, u32 abi_version,
			 size_t ops_size, size_t head_commit_size)
{
	if (!out_ops || abi_version != NV_RS_KMS_ABI_VERSION ||
	    ops_size != sizeof(*out_ops) ||
	    head_commit_size != sizeof(struct nv_rs_kms_head_commit)) {
		pr_err("nvidia_rs_modeset: KMS ABI mismatch (got v%u ops=%zu commit=%zu, want v%u ops=%zu commit=%zu)\n",
		       abi_version, ops_size, head_commit_size,
		       NV_RS_KMS_ABI_VERSION, sizeof(*out_ops),
		       sizeof(struct nv_rs_kms_head_commit));
		return -EINVAL;
	}
	memset(out_ops, 0, sizeof(*out_ops));
	out_ops->enumerate_gpus          = kms_enumerate_gpus;
	out_ops->set_drm_callbacks       = kms_set_drm_callbacks;
	out_ops->open_device             = kms_open_device;
	out_ops->close_device            = kms_close_device;
	out_ops->get_gpu_caps            = kms_get_gpu_caps;
	out_ops->query_connectors        = kms_query_connectors;
	out_ops->get_edid                = kms_get_edid;
	out_ops->alloc_memory            = kms_alloc_memory;
	out_ops->import_memory           = kms_import_memory;
	out_ops->import_memory_fd        = kms_import_memory_fd;
	out_ops->export_memory           = kms_export_memory;
	out_ops->export_memory_fd        = kms_export_memory_fd;
	out_ops->export_dmabuf_sgt_fd    = kms_export_dmabuf_sgt_fd;
	out_ops->free_memory             = kms_free_memory;
	out_ops->commit_head             = kms_commit_head;
	out_ops->move_cursor             = kms_move_cursor;
	out_ops->validate_mode           = kms_validate_mode;
	out_ops->enable_vblank           = kms_enable_vblank;
	out_ops->disable_vblank          = kms_disable_vblank;
	out_ops->get_crc32               = kms_get_crc32;
	out_ops->semsurf_create          = kms_semsurf_create;
	out_ops->semsurf_import          = kms_semsurf_import;
	out_ops->semsurf_destroy         = kms_semsurf_destroy;
	out_ops->semsurf_read            = kms_semsurf_read;
	out_ops->semsurf_signal          = kms_semsurf_signal;
	out_ops->semsurf_register_waiter = kms_semsurf_register_waiter;
	out_ops->semsurf_cancel_waiter   = kms_semsurf_cancel_waiter;
	out_ops->grant_permissions       = kms_grant_permissions;
	out_ops->revoke_permissions      = kms_revoke_permissions;
	out_ops->release_issuer_permissions = kms_release_issuer_permissions;
	out_ops->prepare_scanout         = kms_prepare_scanout;
	out_ops->set_drm_master          = kms_set_drm_master;
	return 0;
}
EXPORT_SYMBOL(nv_rs_kms_get_ops_v2);

/* ---- Userspace /dev/nvidia-rs-modeset (/dev/nvidia-modeset) chardev ---- */

/* Exact NvKmsIoctlParams UAPI from 580.178.04 nvkms-ioctl.h. */
struct nv_rs_kms_ioctl_params {
	u32 cmd;
	u32 size;
	u64 address;
};

#define NV_RS_KMS_IOCTL_MAGIC 'm'
#define NV_RS_KMS_IOCTL_CMD   0
#define NV_RS_KMS_IOCTL_IOWR \
	_IOWR(NV_RS_KMS_IOCTL_MAGIC, NV_RS_KMS_IOCTL_CMD, struct nv_rs_kms_ioctl_params)

/*
 * Exact NvKmsIoctlCommand values verified directly from stock 580.178.04
 * nvidia-modeset.ko nvKmsIoctl dispatch table (.rodata+0x25ee0, 66 entries,
 * which retains NVKMS_IOCTL_CHECK_LUT_NOTIFIER at index 13).
 */
#define NV_RS_KMS_CMD_ALLOC_DEVICE                 0u
#define NV_RS_KMS_CMD_FREE_DEVICE                  1u
#define NV_RS_KMS_CMD_QUERY_DISP                   2u
#define NV_RS_KMS_CMD_QUERY_CONNECTOR_STATIC_DATA  3u
#define NV_RS_KMS_CMD_QUERY_CONNECTOR_DYNAMIC_DATA 4u
#define NV_RS_KMS_CMD_QUERY_DPY_STATIC_DATA        5u
#define NV_RS_KMS_CMD_QUERY_DPY_DYNAMIC_DATA       6u
#define NV_RS_KMS_CMD_VALIDATE_MODE_INDEX          7u
#define NV_RS_KMS_CMD_VALIDATE_MODE                8u
#define NV_RS_KMS_CMD_SET_MODE                     9u
#define NV_RS_KMS_CMD_SET_CURSOR_IMAGE             10u
#define NV_RS_KMS_CMD_MOVE_CURSOR                  11u
#define NV_RS_KMS_CMD_SET_LUT                      12u
#define NV_RS_KMS_CMD_CHECK_LUT_NOTIFIER           13u
#define NV_RS_KMS_CMD_IDLE_BASE_CHANNEL            14u
#define NV_RS_KMS_CMD_FLIP                         15u
#define NV_RS_KMS_CMD_DECLARE_DYNAMIC_DPY_INTEREST 16u
#define NV_RS_KMS_CMD_REGISTER_SURFACE             17u
#define NV_RS_KMS_CMD_UNREGISTER_SURFACE           18u
#define NV_RS_KMS_CMD_GRANT_SURFACE                19u
#define NV_RS_KMS_CMD_ACQUIRE_SURFACE              20u
#define NV_RS_KMS_CMD_RELEASE_SURFACE              21u
#define NV_RS_KMS_CMD_SET_DPY_ATTRIBUTE            22u
#define NV_RS_KMS_CMD_GET_DPY_ATTRIBUTE            23u
#define NV_RS_KMS_CMD_GET_DPY_ATTRIBUTE_VALID_VALUES 24u
#define NV_RS_KMS_CMD_SET_DISP_ATTRIBUTE           25u
#define NV_RS_KMS_CMD_GET_DISP_ATTRIBUTE           26u
#define NV_RS_KMS_CMD_GET_DISP_ATTRIBUTE_VALID_VALUES 27u
#define NV_RS_KMS_CMD_QUERY_FRAMELOCK              28u
#define NV_RS_KMS_CMD_SET_FRAMELOCK_ATTRIBUTE      29u
#define NV_RS_KMS_CMD_GET_FRAMELOCK_ATTRIBUTE      30u
#define NV_RS_KMS_CMD_GET_FRAMELOCK_ATTRIBUTE_VALID_VALUES 31u
#define NV_RS_KMS_CMD_GET_NEXT_EVENT               32u
#define NV_RS_KMS_CMD_DECLARE_EVENT_INTEREST       33u
#define NV_RS_KMS_CMD_CLEAR_UNICAST_EVENT          34u
#define NV_RS_KMS_CMD_GET_3DVISION_DONGLE_PARAM_BYTES 35u
#define NV_RS_KMS_CMD_SET_3DVISION_AEGIS_PARAMS    36u
#define NV_RS_KMS_CMD_SET_LAYER_POSITION           37u
#define NV_RS_KMS_CMD_GRAB_OWNERSHIP               38u
#define NV_RS_KMS_CMD_RELEASE_OWNERSHIP            39u
#define NV_RS_KMS_CMD_GRANT_PERMISSIONS            40u
#define NV_RS_KMS_CMD_ACQUIRE_PERMISSIONS          41u
#define NV_RS_KMS_CMD_REVOKE_PERMISSIONS           42u
#define NV_RS_KMS_CMD_QUERY_DPY_CRC32              43u
#define NV_RS_KMS_CMD_REGISTER_DEFERRED_REQUEST_FIFO 44u
#define NV_RS_KMS_CMD_UNREGISTER_DEFERRED_REQUEST_FIFO 45u
#define NV_RS_KMS_CMD_ALLOC_SWAP_GROUP             46u
#define NV_RS_KMS_CMD_FREE_SWAP_GROUP              47u
#define NV_RS_KMS_CMD_JOIN_SWAP_GROUP              48u
#define NV_RS_KMS_CMD_LEAVE_SWAP_GROUP             49u
#define NV_RS_KMS_CMD_SET_SWAP_GROUP_CLIP_LIST     50u
#define NV_RS_KMS_CMD_GRANT_SWAP_GROUP             51u
#define NV_RS_KMS_CMD_ACQUIRE_SWAP_GROUP           52u
#define NV_RS_KMS_CMD_RELEASE_SWAP_GROUP           53u
#define NV_RS_KMS_CMD_SWITCH_MUX                   54u
#define NV_RS_KMS_CMD_GET_MUX_STATE                55u
#define NV_RS_KMS_CMD_ENABLE_VBLANK_SYNC_OBJECT    56u
#define NV_RS_KMS_CMD_DISABLE_VBLANK_SYNC_OBJECT   57u
#define NV_RS_KMS_CMD_NOTIFY_VBLANK                58u
#define NV_RS_KMS_CMD_SET_FLIPLOCK_GROUP           59u
#define NV_RS_KMS_CMD_ENABLE_VBLANK_SEM_CONTROL    60u
#define NV_RS_KMS_CMD_DISABLE_VBLANK_SEM_CONTROL   61u
#define NV_RS_KMS_CMD_ACCEL_VBLANK_SEM_CONTROLS    62u
#define NV_RS_KMS_CMD_580_CMD_63                   63u
#define NV_RS_KMS_CMD_580_CMD_64                   64u
#define NV_RS_KMS_CMD_FRAMEBUFFER_CONSOLE_DISABLED 65u
#define NV_RS_KMS_CMD_MAX                          66u
#define NV_RS_KMS_VERSION_LEN                      32u
#define NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET        624u
#define NV_RS_KMS_ALLOC_DEVICE_STATUS_SUCCESS      0u
#define NV_RS_KMS_MAX_DEVICES_PER_FILE             16u
#define NV_RS_KMS_MAX_RM_DEVICES                   32u
#define NV_RS_KMS_MAX_SWAP_GROUPS_PER_FILE         16u
#define NV_RS_KMS_MAX_SURFACE_BACKINGS_PER_FILE    64u
#define NV_RS_KMS_REGISTER_SURFACE_SIZE            152u
#define NV_RS_KMS_REGISTER_SURFACE_REPLY_OFFSET    144u
#define NV_RS_KMS_UNREGISTER_SURFACE_SIZE          16u
#define NV_RS_KMS_GRANT_SURFACE_SIZE               16u
#define NV_RS_KMS_ACQUIRE_SURFACE_SIZE             12u
#define NV_RS_KMS_RELEASE_SURFACE_SIZE             12u
#define NV_RS_FD_ROLE_FRESH                        0
#define NV_RS_FD_ROLE_CLIENT                       1
#define NV_RS_FD_ROLE_GRANT                        2
#define NV_RS_FD_ROLE_GRANT_PERM                   3
#define NV_RS_FD_ROLE_GRANT_SG                     4
#define NV_RS_FD_ROLE_UNICAST_EVENT                5
#define NV_RS_FD_ROLE_RESERVING                    6
#define NV_RS_KMS_EVENT_QUEUE_CAP                  16u
#define NV_RS_KMS_GET_NEXT_EVENT_SIZE              48u
#define NV_RS_KMS_GET_NEXT_EVENT_REPLY_OFFSET      8u
#define NV_RS_KMS_GET_NEXT_EVENT_REPLY_SIZE        40u
#define NV_RS_KMS_SIMPLE_8B_SIZE                   8u
#define NV_RS_KMS_ALLOC_SWAP_GROUP_SIZE            40u
#define NV_RS_KMS_ALLOC_SWAP_GROUP_REPLY_OFFSET    36u
#define NV_RS_KMS_FREE_SWAP_GROUP_SIZE             12u
#define NV_RS_KMS_FREE_SWAP_GROUP_REPLY_OFFSET     8u

/*
 * Exact 580.178.04 sizeof(struct NvKms*Params) table lives in Rust
 * (nv_rs_core::nvkms::NVKMS_PARAM_SIZES_580) and is queried via
 * nv_rs_nvkms_param_size_580().
 */

struct nv_rs_kms_alloc_device_req_head {
	char version_string[NV_RS_KMS_VERSION_LEN];
	u32 rm_device_id;
	u32 mig_device;
};

struct nv_rs_kms_alloc_device_reply_head {
	u32 status;
	u32 device_handle;
	u32 subdevice_mask;
	u32 num_heads;
	u32 num_disps;
	u32 disp_handles[8];
};

struct nv_rs_kms_free_device_req {
	u32 device_handle;
};

struct nv_rs_kms_device_slot {
	bool in_use;
	bool has_ownership;
	bool conns_valid;
	u32 handle;
	u32 rm_device_id;
	u32 gpu_id;
	u32 mig_device;
	u32 num_disps;
	u32 num_heads;
	u32 num_conns;
	u32 dynamic_dpy_interest_mask;
	struct nv_rs_kms_device *kms_dev;
	struct nv_rs_kms_connector_info conns[NV_RS_KMS_MAX_CONNECTORS];
};

struct nv_rs_kms_event_item {
	u32 type;
	u32 device_handle;
	u32 disp_handle;
	u32 head;
	u64 seq;
	u64 reserved;
};

struct nv_rs_kms_surface_backing {
	struct dma_buf *dmabuf;
	struct file *rm_filp;
};

struct nv_rs_modeset_file {
	struct list_head open_link;
	struct mutex lock;
	wait_queue_head_t event_wq;
	atomic_t fd_role;
	u32 next_handle;
	u32 event_interest_mask;
	bool unicast_event_pending;
	u32 ev_head;
	u32 ev_tail;
	struct nv_rs_kms_event_item events[NV_RS_KMS_EVENT_QUEUE_CAP];
	struct nv_rs_kms_device_slot devices[NV_RS_KMS_MAX_DEVICES_PER_FILE];
};

static DEFINE_SPINLOCK(nv_rs_modeset_files_lock);
static LIST_HEAD(nv_rs_modeset_open_files);

static void nv_rs_modeset_broadcast_hotplug_event(u32 gpu_id, u32 dpy_mask)
{
	struct nv_rs_modeset_file *f;
	unsigned long flags;

	spin_lock_irqsave(&nv_rs_modeset_files_lock, flags);
	list_for_each_entry(f, &nv_rs_modeset_open_files, open_link) {
		u32 i;
		u32 tail;
		u32 next_tail;
		bool want_dpy_changed = (f->event_interest_mask & (1u << 0)) != 0;

		for (i = 0; i < NV_RS_KMS_MAX_DEVICES_PER_FILE; i++) {
			struct nv_rs_kms_device_slot *slot = &f->devices[i];

			if (!slot->in_use || slot->gpu_id == 0U || slot->gpu_id != gpu_id)
				continue;
			if (!want_dpy_changed &&
			    (slot->dynamic_dpy_interest_mask & dpy_mask) == 0)
				continue;
			tail = f->ev_tail;
			next_tail = (tail + 1u) % NV_RS_KMS_EVENT_QUEUE_CAP;
			if (next_tail == READ_ONCE(f->ev_head))
				break;
			{
				struct nv_rs_kms_event_item *ev = &f->events[tail];

				ev->type = 0u; /* NVKMS_EVENT_TYPE_DPY_CHANGED */
				ev->device_handle = slot->handle;
				ev->disp_handle = 1u;
				ev->head = dpy_mask; /* NvKmsEventDpyChanged::dpyId */
				ev->seq = 0;
				ev->reserved = 0;
				smp_store_release(&f->ev_tail, next_tail);
				wake_up_interruptible(&f->event_wq);
			}
		}
	}
	spin_unlock_irqrestore(&nv_rs_modeset_files_lock, flags);
}

static const struct file_operations nv_rs_modeset_fops;

static void nv_rs_modeset_drain_reaped_backings_locked(void)
{
	u64 tok;

	while ((tok = nv_rs_nvkms_surface_pop_reaped_backing()) != 0) {
		struct nv_rs_kms_surface_backing *b =
			(struct nv_rs_kms_surface_backing *)(uintptr_t)tok;

		if (b->dmabuf)
			dma_buf_put(b->dmabuf);
		if (b->rm_filp)
			fput(b->rm_filp);
		kfree(b);
	}
}

static void nv_rs_modeset_release_owner_locked(struct nv_rs_modeset_file *f,
					       u32 device_handle,
					       bool all_for_file)
{
	u64 file_id = (u64)(uintptr_t)f;

	if (all_for_file) {
		nv_rs_nvkms_ownership_release_file(file_id);
		nv_rs_nvkms_surface_release_file(file_id);
		nv_rs_nvkms_state_rel_file(file_id);
	} else {
		nv_rs_nvkms_ownership_release_device(file_id, device_handle);
		nv_rs_nvkms_surface_release_device(file_id, device_handle);
		nv_rs_nvkms_state_rel_dev(file_id, device_handle);
	}
	nv_rs_modeset_drain_reaped_backings_locked();
}

static bool nv_rs_modeset_is_owner_locked(const struct nv_rs_modeset_file *f,
					  const struct nv_rs_kms_device_slot *dev)
{
	if (!dev)
		return false;
	return nv_rs_nvkms_ownership_is_owner(dev->rm_device_id,
					      (u64)(uintptr_t)f,
					      dev->handle) != 0;
}

static int nv_rs_modeset_open(struct inode *inode, struct file *file)
{
	struct nv_rs_modeset_file *f;

	(void)inode;
	f = kzalloc(sizeof(*f), GFP_KERNEL);
	if (!f)
		return -ENOMEM;
	mutex_init(&f->lock);
	init_waitqueue_head(&f->event_wq);
	f->next_handle = 1;
	{
		unsigned long flags;

		spin_lock_irqsave(&nv_rs_modeset_files_lock, flags);
		list_add_tail(&f->open_link, &nv_rs_modeset_open_files);
		spin_unlock_irqrestore(&nv_rs_modeset_files_lock, flags);
	}
	file->private_data = f;
	return 0;
}

static int nv_rs_modeset_release(struct inode *inode, struct file *file)
{
	struct nv_rs_modeset_file *f = file->private_data;
	struct nv_rs_kms_device *to_close[NV_RS_KMS_MAX_DEVICES_PER_FILE];
	u32 n_close = 0;
	u32 i;

	(void)inode;
	if (f) {
		{
			unsigned long flags;

			spin_lock_irqsave(&nv_rs_modeset_files_lock, flags);
			list_del_init(&f->open_link);
			spin_unlock_irqrestore(&nv_rs_modeset_files_lock, flags);
		}
		mutex_lock(&nv_rs_modeset_owner_lock);
		mutex_lock(&f->lock);
		for (i = 0; i < NV_RS_KMS_MAX_DEVICES_PER_FILE; i++) {
			if (f->devices[i].in_use && f->devices[i].kms_dev) {
				to_close[n_close++] = f->devices[i].kms_dev;
				f->devices[i].kms_dev = NULL;
			}
			f->devices[i].in_use = false;
			f->devices[i].gpu_id = 0;
		}
		nv_rs_modeset_release_owner_locked(f, 0, true);
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);

		for (i = 0; i < n_close; i++) {
			kms_cancel_vblank_waiters(to_close[i], f, 0, false);
			kms_close_device(to_close[i]);
		}
	}
	file->private_data = NULL;
	kfree(f);
	return 0;
}

static void nv_rs_modeset_signal_unicast_file(struct file *ev_filp)
{
	struct nv_rs_modeset_file *ev_f;

	if (!ev_filp || !ev_filp->private_data)
		return;
	ev_f = ev_filp->private_data;
	mutex_lock(&ev_f->lock);
	ev_f->unicast_event_pending = true;
	wake_up_interruptible(&ev_f->event_wq);
	mutex_unlock(&ev_f->lock);
}

static int kms_publish_perm_grant_fd(s32 fd, u64 owner_id, u32 owner_dev_handle,
				     u32 rm_dev_id, u32 perm_type,
				     const u8 *payload)
{
	struct file *filp;
	struct nv_rs_modeset_file *grant_f;
	int rc;

	if (fd < 0 || !payload)
		return -EINVAL;
	filp = fget(fd);
	if (!filp)
		return -EBADF;
	if (filp->f_op != &nv_rs_modeset_fops || !filp->private_data) {
		fput(filp);
		return -EINVAL;
	}
	grant_f = filp->private_data;
	if (atomic_cmpxchg(&grant_f->fd_role, NV_RS_FD_ROLE_FRESH, NV_RS_FD_ROLE_GRANT_PERM) !=
	    NV_RS_FD_ROLE_FRESH) {
		fput(filp);
		return -EINVAL;
	}
	mutex_lock(&nv_rs_modeset_owner_lock);
	rc = nv_rs_nvkms_perm_grant(owner_id, owner_dev_handle, rm_dev_id,
				    (u64)(uintptr_t)grant_f, perm_type, payload);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		atomic_set(&grant_f->fd_role, NV_RS_FD_ROLE_FRESH);
	fput(filp);
	return rc;
}

static long nv_rs_modeset_alloc_device(struct nv_rs_modeset_file *f,
				       const struct nv_rs_kms_ioctl_params *p)
{
	struct nv_rs_kms_alloc_device_req_head req;
	struct nv_rs_kms_alloc_device_reply_head head;
	struct nv_rs_kms_device_slot *slot = NULL;
	struct nv_rs_kms_device *kms_dev = NULL;
	struct nv_rs_kms_connector_info *conns = NULL;
	u32 num_conns = 0;
	bool conns_valid = false;
	u32 num_heads = 0;
	u32 num_disps = 0;
	size_t reply_len;
	u8 *zeros;
	u32 i;
	u32 handle = 0;

	if (!p->address || p->size < NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET + sizeof(head))
		return -EINVAL;
	if (p->size > 65536u || p->address > U64_MAX - p->size)
		return -EINVAL;
	if (copy_from_user(&req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	{
		int rc = nv_rs_nvkms_validate_alloc_device(p->address, p->size,
							   req.rm_device_id, req.mig_device);
		if (rc)
			return rc;
	}

	conns = kcalloc(NV_RS_KMS_MAX_CONNECTORS, sizeof(*conns), GFP_KERNEL);
	if (!conns)
		return -ENOMEM;

	{
		int open_rc = kms_open_for_rm_device(req.rm_device_id, &kms_dev);

		if (open_rc != 0) {
			kfree(conns);
			return open_rc;
		}
	}
	if (kms_dev) {
		if (kms_query_connectors(kms_dev, conns, NV_RS_KMS_MAX_CONNECTORS,
					 &num_conns) == 0)
			conns_valid = true;
		if (kms_dev->caps.display_present || num_conns > 0) {
			num_heads = kms_dev->num_heads ? kms_dev->num_heads : 1u;
			if (num_heads > NV_RS_KMS_MAX_HEADS)
				num_heads = NV_RS_KMS_MAX_HEADS;
			num_disps = 1u;
		}
	}

	mutex_lock(&f->lock);
	for (i = 0; i < NV_RS_KMS_MAX_DEVICES_PER_FILE; i++) {
		if (!f->devices[i].in_use) {
			slot = &f->devices[i];
			break;
		}
	}
	if (!slot) {
		mutex_unlock(&f->lock);
		kfree(conns);
		if (kms_dev)
			kms_close_device(kms_dev);
		return -ENOSPC;
	}

	handle = f->next_handle++;
	if (handle == 0)
		handle = f->next_handle++;
	{
		unsigned long flags;

		spin_lock_irqsave(&nv_rs_modeset_files_lock, flags);
		slot->has_ownership = false;
		slot->conns_valid = conns_valid;
		slot->handle = handle;
		slot->rm_device_id = req.rm_device_id;
		slot->gpu_id = kms_dev ? kms_dev->gpu_id : 0U;
		slot->mig_device = req.mig_device;
		slot->num_disps = num_disps;
		slot->num_heads = num_heads;
		slot->num_conns = num_conns;
		slot->dynamic_dpy_interest_mask = 0;
		slot->kms_dev = kms_dev;
		if (num_conns > 0)
			memcpy(slot->conns, conns, num_conns * sizeof(*conns));
		slot->in_use = true;
		spin_unlock_irqrestore(&nv_rs_modeset_files_lock, flags);
	}
	mutex_unlock(&f->lock);
	kfree(conns);

	memset(&head, 0, sizeof(head));
	head.status = NV_RS_KMS_ALLOC_DEVICE_STATUS_SUCCESS;
	head.device_handle = handle;
	head.subdevice_mask = 1u;
	head.num_heads = num_heads;
	head.num_disps = num_disps;
	if (num_disps > 0)
		head.disp_handles[0] = 1u;

	reply_len = p->size - NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET;
	zeros = kzalloc(reply_len, GFP_KERNEL);
	if (!zeros) {
		struct nv_rs_kms_device *drop_dev = NULL;

		mutex_lock(&nv_rs_modeset_owner_lock);
		mutex_lock(&f->lock);
		if (slot->in_use && slot->handle == handle) {
			unsigned long flags;

			spin_lock_irqsave(&nv_rs_modeset_files_lock, flags);
			drop_dev = slot->kms_dev;
			slot->kms_dev = NULL;
			slot->in_use = false;
			slot->has_ownership = false;
			slot->conns_valid = false;
			slot->handle = 0;
			slot->rm_device_id = 0;
			slot->gpu_id = 0;
			spin_unlock_irqrestore(&nv_rs_modeset_files_lock, flags);
			nv_rs_modeset_release_owner_locked(f, handle, false);
		}
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		if (drop_dev)
			kms_close_device(drop_dev);
		return -ENOMEM;
	}
	memcpy(zeros, &head, sizeof(head));
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET,
			 zeros, reply_len)) {
		struct nv_rs_kms_device *drop_dev = NULL;

		kfree(zeros);
		mutex_lock(&nv_rs_modeset_owner_lock);
		mutex_lock(&f->lock);
		if (slot->in_use && slot->handle == handle) {
			unsigned long flags;

			spin_lock_irqsave(&nv_rs_modeset_files_lock, flags);
			drop_dev = slot->kms_dev;
			slot->kms_dev = NULL;
			slot->in_use = false;
			slot->has_ownership = false;
			slot->conns_valid = false;
			slot->handle = 0;
			slot->rm_device_id = 0;
			slot->gpu_id = 0;
			spin_unlock_irqrestore(&nv_rs_modeset_files_lock, flags);
			nv_rs_modeset_release_owner_locked(f, handle, false);
		}
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		if (drop_dev) {
			kms_cancel_vblank_waiters(drop_dev, f, handle, false);
			kms_close_device(drop_dev);
		}
		return -EFAULT;
	}
	kfree(zeros);
	return 0;
}

static long nv_rs_modeset_free_device(struct nv_rs_modeset_file *f,
				      const struct nv_rs_kms_ioctl_params *p)
{
	struct nv_rs_kms_free_device_req req;
	struct nv_rs_kms_device *drop_dev = NULL;
	u32 i;
	bool found = false;

	if (!p->address || p->size < sizeof(req))
		return -EINVAL;
	if (copy_from_user(&req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	{
		int rc = nv_rs_nvkms_validate_free_device(p->address, p->size, req.device_handle);
		if (rc)
			return rc;
	}

	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	for (i = 0; i < NV_RS_KMS_MAX_DEVICES_PER_FILE; i++) {
		if (f->devices[i].in_use && f->devices[i].handle == req.device_handle) {
			unsigned long flags;

			spin_lock_irqsave(&nv_rs_modeset_files_lock, flags);
			drop_dev = f->devices[i].kms_dev;
			f->devices[i].kms_dev = NULL;
			f->devices[i].in_use = false;
			f->devices[i].gpu_id = 0;
			f->devices[i].has_ownership = false;
			f->devices[i].conns_valid = false;
			f->devices[i].handle = 0;
			f->devices[i].rm_device_id = 0;
			f->devices[i].gpu_id = 0;
			f->devices[i].mig_device = 0;
			f->devices[i].num_disps = 0;
			f->devices[i].num_heads = 0;
			f->devices[i].num_conns = 0;
			f->devices[i].dynamic_dpy_interest_mask = 0;
			spin_unlock_irqrestore(&nv_rs_modeset_files_lock, flags);
			nv_rs_modeset_release_owner_locked(f, req.device_handle, false);
			found = true;
			break;
		}
	}
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (drop_dev) {
		kms_cancel_vblank_waiters(drop_dev, f, req.device_handle, false);
		kms_close_device(drop_dev);
	}
	return found ? 0 : -EINVAL;
}

static struct nv_rs_kms_device_slot *
nv_rs_modeset_find_device_locked(struct nv_rs_modeset_file *f, u32 handle)
{
	u32 i;

	if (handle == 0)
		return NULL;
	for (i = 0; i < NV_RS_KMS_MAX_DEVICES_PER_FILE; i++) {
		if (f->devices[i].in_use && f->devices[i].handle == handle)
			return &f->devices[i];
	}
	return NULL;
}

static long nv_rs_modeset_register_surface(struct nv_rs_modeset_file *f,
					   const struct nv_rs_kms_ioctl_params *p)
{
	u8 *buf;
	u32 device_handle;
	u8 use_fd;
	s32 plane0_fd;
	u64 plane0_offset;
	u32 plane0_pitch;
	u64 plane0_size;
	u32 width;
	u32 height;
	u32 layout;
	u32 format;
	u32 rm_device_id = 0;
	u32 surface_handle = 0;
	struct nv_rs_kms_device_slot *dev;
	struct nv_rs_kms_surface_backing *backing;
	struct dma_buf *dmabuf = NULL;
	struct file *rm_filp = NULL;
	int rc;

	if (!p->address || p->size != NV_RS_KMS_REGISTER_SURFACE_SIZE)
		return -EINVAL;
	buf = kmalloc(NV_RS_KMS_REGISTER_SURFACE_SIZE, GFP_KERNEL);
	if (!buf)
		return -ENOMEM;
	if (copy_from_user(buf, (const void __user *)(uintptr_t)p->address,
			   NV_RS_KMS_REGISTER_SURFACE_SIZE)) {
		kfree(buf);
		return -EFAULT;
	}

	/* Exact 580.178.04 NvKmsRegisterSurfaceParams byte offsets (152 bytes). */
	memcpy(&device_handle, buf + 0, sizeof(device_handle));
	use_fd = buf[4];
	memcpy(&plane0_fd, buf + 16, sizeof(plane0_fd));
	memcpy(&plane0_offset, buf + 24, sizeof(plane0_offset));
	memcpy(&plane0_pitch, buf + 32, sizeof(plane0_pitch));
	memcpy(&plane0_size, buf + 40, sizeof(plane0_size));
	memcpy(&width, buf + 112, sizeof(width));
	memcpy(&height, buf + 116, sizeof(height));
	memcpy(&layout, buf + 120, sizeof(layout));
	memcpy(&format, buf + 124, sizeof(format));
	kfree(buf);

	if (!use_fd || plane0_fd < 0)
		return -EINVAL;

	dmabuf = dma_buf_get(plane0_fd);
	if (IS_ERR(dmabuf)) {
		struct file *cand = fget(plane0_fd);

		dmabuf = NULL;
		if (!cand)
			return -EBADF;
		if (!S_ISCHR(file_inode(cand)->i_mode) || imajor(file_inode(cand)) != 195) {
			fput(cand);
			return -EINVAL;
		}
		rm_filp = cand;
	} else if (plane0_size > dmabuf->size) {
		dma_buf_put(dmabuf);
		return -EINVAL;
	}

	backing = kzalloc(sizeof(*backing), GFP_KERNEL);
	if (!backing) {
		if (dmabuf)
			dma_buf_put(dmabuf);
		if (rm_filp)
			fput(rm_filp);
		return -ENOMEM;
	}
	backing->dmabuf = dmabuf;
	backing->rm_filp = rm_filp;

	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, device_handle);
	if (!dev) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		if (dmabuf)
			dma_buf_put(dmabuf);
		if (rm_filp)
			fput(rm_filp);
		kfree(backing);
		return -EINVAL;
	}
	rm_device_id = dev->rm_device_id;
	rc = nv_rs_nvkms_surface_register((u64)(uintptr_t)f, device_handle, rm_device_id,
					  use_fd, plane0_fd, plane0_offset, plane0_pitch,
					  plane0_size, width, height, layout, format,
					  (u64)(uintptr_t)backing, &surface_handle);
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc) {
		if (dmabuf)
			dma_buf_put(dmabuf);
		if (rm_filp)
			fput(rm_filp);
		kfree(backing);
		return rc;
	}

	if (copy_to_user((u8 __user *)(uintptr_t)p->address +
			     NV_RS_KMS_REGISTER_SURFACE_REPLY_OFFSET,
			 &surface_handle, sizeof(surface_handle))) {
		mutex_lock(&nv_rs_modeset_owner_lock);
		nv_rs_nvkms_surface_unregister((u64)(uintptr_t)f, device_handle, surface_handle, 0);
		nv_rs_modeset_drain_reaped_backings_locked();
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EFAULT;
	}
	return 0;
}

static long nv_rs_modeset_unregister_surface(struct nv_rs_modeset_file *f,
					     const struct nv_rs_kms_ioctl_params *p)
{
	struct {
		u32 device_handle;
		u32 surface_handle;
		u8 skip_sync;
	} req;
	u32 zero = 0;
	int rc;

	if (!p->address || p->size != NV_RS_KMS_UNREGISTER_SURFACE_SIZE)
		return -EINVAL;
	if (copy_from_user(&req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;

	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	if (!nv_rs_modeset_find_device_locked(f, req.device_handle)) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EINVAL;
	}
	rc = nv_rs_nvkms_surface_unregister((u64)(uintptr_t)f, req.device_handle,
					    req.surface_handle, req.skip_sync);
	if (rc == 0)
		nv_rs_modeset_drain_reaped_backings_locked();
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		return rc;

	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 12u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_grant_surface(struct nv_rs_modeset_file *f,
					const struct nv_rs_kms_ioctl_params *p)
{
	struct {
		u32 device_handle;
		u32 surface_handle;
		s32 fd;
	} req;
	u32 zero = 0;
	struct file *grant_filp;
	struct nv_rs_modeset_file *grant_f;
	int rc;

	if (!p->address || p->size != NV_RS_KMS_GRANT_SURFACE_SIZE)
		return -EINVAL;
	if (copy_from_user(&req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	if (req.fd < 0)
		return -EBADF;

	grant_filp = fget(req.fd);
	if (!grant_filp)
		return -EBADF;
	if (grant_filp->f_op != &nv_rs_modeset_fops || !grant_filp->private_data) {
		fput(grant_filp);
		return -EINVAL;
	}
	grant_f = grant_filp->private_data;
	/* Stock nvkms-api.h:2689-2693: grant fd must be fresh (never used for ioctl or prior grant). */
	if (atomic_cmpxchg(&grant_f->fd_role, NV_RS_FD_ROLE_FRESH, NV_RS_FD_ROLE_GRANT) !=
	    NV_RS_FD_ROLE_FRESH) {
		fput(grant_filp);
		return -EINVAL;
	}

	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	if (!nv_rs_modeset_find_device_locked(f, req.device_handle)) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		atomic_set(&grant_f->fd_role, NV_RS_FD_ROLE_FRESH);
		fput(grant_filp);
		return -EINVAL;
	}
	rc = nv_rs_nvkms_surface_grant((u64)(uintptr_t)f, req.device_handle, req.surface_handle,
				       (u64)(uintptr_t)grant_f);
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc) {
		atomic_set(&grant_f->fd_role, NV_RS_FD_ROLE_FRESH);
		fput(grant_filp);
		return rc;
	}
	fput(grant_filp);

	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 12u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_acquire_surface(struct nv_rs_modeset_file *f,
					  const struct nv_rs_kms_ioctl_params *p)
{
	s32 grant_fd = -1;
	struct file *grant_filp;
	struct nv_rs_modeset_file *grant_f;
	u32 rm_device_id = 0;
	u32 reply[2] = { 0, 0 }; /* deviceHandle, surfaceHandle */
	u32 i;
	int rc;

	if (!p->address || p->size != NV_RS_KMS_ACQUIRE_SURFACE_SIZE)
		return -EINVAL;
	if (copy_from_user(&grant_fd, (const void __user *)(uintptr_t)p->address, sizeof(grant_fd)))
		return -EFAULT;
	if (grant_fd < 0)
		return -EBADF;

	grant_filp = fget(grant_fd);
	if (!grant_filp)
		return -EBADF;
	if (grant_filp->f_op != &nv_rs_modeset_fops || !grant_filp->private_data) {
		fput(grant_filp);
		return -EINVAL;
	}
	grant_f = grant_filp->private_data;

	mutex_lock(&nv_rs_modeset_owner_lock);
	rc = nv_rs_nvkms_surface_grant_rm_device((u64)(uintptr_t)grant_f, &rm_device_id);
	if (rc) {
		mutex_unlock(&nv_rs_modeset_owner_lock);
		fput(grant_filp);
		return rc;
	}

	mutex_lock(&f->lock);
	for (i = 0; i < NV_RS_KMS_MAX_DEVICES_PER_FILE; i++) {
		if (f->devices[i].in_use && f->devices[i].rm_device_id == rm_device_id) {
			reply[0] = f->devices[i].handle;
			break;
		}
	}
	if (reply[0] == 0) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		fput(grant_filp);
		return -EINVAL;
	}
	rc = nv_rs_nvkms_surface_acquire((u64)(uintptr_t)f, reply[0], rm_device_id,
					 (u64)(uintptr_t)grant_f, &reply[1]);
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	fput(grant_filp);
	if (rc)
		return rc;

	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 4u, reply, sizeof(reply))) {
		mutex_lock(&nv_rs_modeset_owner_lock);
		nv_rs_nvkms_surface_release((u64)(uintptr_t)f, reply[0], reply[1]);
		nv_rs_modeset_drain_reaped_backings_locked();
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EFAULT;
	}
	return 0;
}

static long nv_rs_modeset_release_surface(struct nv_rs_modeset_file *f,
					  const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[2] = { 0, 0 }; /* deviceHandle, surfaceHandle */
	u32 zero = 0;
	int rc;

	if (!p->address || p->size != NV_RS_KMS_RELEASE_SURFACE_SIZE)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;

	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	if (!nv_rs_modeset_find_device_locked(f, req[0])) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EINVAL;
	}
	rc = nv_rs_nvkms_surface_release((u64)(uintptr_t)f, req[0], req[1]);
	if (rc == 0)
		nv_rs_modeset_drain_reaped_backings_locked();
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		return rc;

	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 8u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_query_disp(struct nv_rs_modeset_file *f,
				     const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[2] = { 0, 0 }; /* deviceHandle, dispHandle */
	struct nv_rs_kms_device_slot *dev;
	struct nv_rs_kms_device *kms_dev = NULL;
	struct nv_rs_kms_connector_info *conns = NULL;
	u32 num_conns = 0;
	u32 num_disps = 0;
	bool exists = false;
	u8 reply[164];
	u32 valid_dpys = 0;
	u32 boot_dpys = 0;
	u32 i;
	int rc;

	if (!p->address || p->size != 172u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;

	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, req[0]);
	if (dev) {
		exists = true;
		num_disps = dev->num_disps;
		kms_dev = kms_dev_get(dev->kms_dev);
	}
	mutex_unlock(&f->lock);

	rc = nv_rs_nvkms_validate_query_disp(p->address, p->size, exists ? 1 : 0, req[1],
					     num_disps);
	if (rc) {
		if (kms_dev)
			kms_close_device(kms_dev);
		return rc;
	}

	conns = kcalloc(NV_RS_KMS_MAX_CONNECTORS, sizeof(*conns), GFP_KERNEL);
	if (!conns) {
		if (kms_dev)
			kms_close_device(kms_dev);
		return -ENOMEM;
	}

	if (kms_dev) {
		int qrc = kms_query_connectors(kms_dev, conns, NV_RS_KMS_MAX_CONNECTORS, &num_conns);

		boot_dpys = kms_dev->boot_display_mask;
		kms_close_device(kms_dev);
		kms_dev = NULL;
		mutex_lock(&f->lock);
		dev = nv_rs_modeset_find_device_locked(f, req[0]);
		if (dev) {
			if (qrc == 0) {
				dev->num_conns = num_conns;
				dev->conns_valid = true;
				if (num_conns > 0)
					memcpy(dev->conns, conns, num_conns * sizeof(*conns));
			} else if (dev->conns_valid) {
				/* Keep previously cached connectors (including a confirmed empty
				 * result) on transient RM probe failure. */
				num_conns = dev->num_conns;
				if (num_conns > 0)
					memcpy(conns, dev->conns, num_conns * sizeof(*conns));
				qrc = 0;
			}
		}
		mutex_unlock(&f->lock);
		if (qrc != 0) {
			kfree(conns);
			return qrc;
		}
	}

	memset(reply, 0, sizeof(reply));
	if (num_conns > 16u)
		num_conns = 16u;
	for (i = 0; i < num_conns; i++) {
		u32 conn_h = i + 1u;

		valid_dpys |= conns[i].dpy_id;
		memcpy(reply + 0x14u + i * 4u, &conn_h, sizeof(conn_h));
	}
	kfree(conns);

	/* Exact 580 NvKmsQueryDispReply starting at +0x08 (164 bytes):
	 * +0x00 validDpys, +0x04 bootDpys, +0x08 muxDpys, +0x0c frameLockHandle,
	 * +0x10 numConnectors, +0x14 connectorHandles[16], +0x54 gpuString[80]. */
	memcpy(reply + 0x00u, &valid_dpys, 4);
	memcpy(reply + 0x04u, &boot_dpys, 4);
	memcpy(reply + 0x10u, &num_conns, 4);
	strscpy((char *)(reply + 0x54u), "NVIDIA Clean-Room KMS", 80);

	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 8u, reply, sizeof(reply)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_query_framelock(const struct nv_rs_kms_ioctl_params *p)
{
	u32 fl_handle = 0;

	if (!p->address || p->size != 20u)
		return -EINVAL;
	if (copy_from_user(&fl_handle, (const void __user *)(uintptr_t)p->address, sizeof(fl_handle)))
		return -EFAULT;
	/* No Quadro Sync / framelock boards attached (numFrameLocks == 0). */
	return nv_rs_nvkms_validate_query_framelock(p->address, p->size, fl_handle, 0);
}

static long nv_rs_modeset_get_next_event(struct nv_rs_modeset_file *f,
					 const struct nv_rs_kms_ioctl_params *p)
{
	u8 reply[NV_RS_KMS_GET_NEXT_EVENT_REPLY_SIZE];
	struct nv_rs_kms_event_item ev;
	bool has_ev = false;
	int rc = nv_rs_nvkms_validate_get_next_event(p->address, p->size);

	if (rc)
		return rc;

	memset(reply, 0, sizeof(reply));
	mutex_lock(&f->lock);
	if (f->ev_head != smp_load_acquire(&f->ev_tail)) {
		ev = f->events[f->ev_head];
		WRITE_ONCE(f->ev_head, (f->ev_head + 1u) % NV_RS_KMS_EVENT_QUEUE_CAP);
		has_ev = true;
	}
	mutex_unlock(&f->lock);

	if (has_ev) {
		reply[0] = 1u; /* +0x08 valid = TRUE */
		memcpy(reply + 8u, &ev, sizeof(ev)); /* +0x10..+0x30 NvKmsEventData */
	}
	if (copy_to_user((u8 __user *)(uintptr_t)p->address +
			     NV_RS_KMS_GET_NEXT_EVENT_REPLY_OFFSET,
			 reply, sizeof(reply)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_declare_event_interest(struct nv_rs_modeset_file *f,
						 const struct nv_rs_kms_ioctl_params *p)
{
	u32 mask = 0;
	u32 zero = 0;
	int rc;

	if (!p->address || p->size != NV_RS_KMS_SIMPLE_8B_SIZE)
		return -EINVAL;
	if (copy_from_user(&mask, (const void __user *)(uintptr_t)p->address, sizeof(mask)))
		return -EFAULT;
	rc = nv_rs_nvkms_event_interest_ok(p->address, p->size, mask);
	if (rc)
		return rc;
	{
		unsigned long flags;

		spin_lock_irqsave(&nv_rs_modeset_files_lock, flags);
		f->event_interest_mask = mask;
		spin_unlock_irqrestore(&nv_rs_modeset_files_lock, flags);
	}
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 4u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_clear_unicast_event(const struct nv_rs_kms_ioctl_params *p)
{
	s32 event_fd = -1;
	u32 zero = 0;
	struct file *filp;
	struct nv_rs_modeset_file *ev_f;
	int rc;

	if (!p->address || p->size != NV_RS_KMS_SIMPLE_8B_SIZE)
		return -EINVAL;
	if (copy_from_user(&event_fd, (const void __user *)(uintptr_t)p->address,
			   sizeof(event_fd)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_clear_unicast_event(p->address, p->size, event_fd);
	if (rc)
		return rc;
	filp = fget(event_fd);
	if (!filp)
		return -EBADF;
	if (filp->f_op != &nv_rs_modeset_fops || !filp->private_data) {
		fput(filp);
		return -EINVAL;
	}
	ev_f = filp->private_data;
	if (atomic_read(&ev_f->fd_role) != NV_RS_FD_ROLE_UNICAST_EVENT) {
		fput(filp);
		return -EINVAL;
	}
	mutex_lock(&ev_f->lock);
	ev_f->unicast_event_pending = false;
	mutex_unlock(&ev_f->lock);
	fput(filp);
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 4u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_fbcon_disabled(struct nv_rs_modeset_file *f,
					 const struct nv_rs_kms_ioctl_params *p)
{
	u32 device_handle = 0;
	bool exists;

	if (!p->address || p->size != NV_RS_KMS_SIMPLE_8B_SIZE)
		return -EINVAL;
	if (copy_from_user(&device_handle, (const void __user *)(uintptr_t)p->address,
			   sizeof(device_handle)))
		return -EFAULT;
	mutex_lock(&f->lock);
	exists = nv_rs_modeset_find_device_locked(f, device_handle) != NULL;
	mutex_unlock(&f->lock);
	return nv_rs_nvkms_validate_fbcon_disabled_userspace(p->address, p->size, exists ? 1 : 0);
}

static long nv_rs_modeset_ownership(struct nv_rs_modeset_file *f,
				    const struct nv_rs_kms_ioctl_params *p,
				    bool grab)
{
	u32 device_handle = 0;
	u32 zero = 0;
	struct nv_rs_kms_device_slot *dev;
	int rc;

	if (!p->address || p->size != NV_RS_KMS_SIMPLE_8B_SIZE)
		return -EINVAL;
	if (copy_from_user(&device_handle, (const void __user *)(uintptr_t)p->address,
			   sizeof(device_handle)))
		return -EFAULT;

	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, device_handle);
	if (!dev) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EINVAL;
	}

	if (grab) {
		rc = nv_rs_nvkms_ownership_grab(dev->rm_device_id, (u64)(uintptr_t)f, device_handle);
		if (rc == 0)
			dev->has_ownership = true;
	} else {
		rc = nv_rs_nvkms_ownership_release(dev->rm_device_id, (u64)(uintptr_t)f, device_handle);
		if (rc == 0) {
			/* Stock ownership release frees swap groups allocated on this device. */
			nv_rs_nvkms_state_rel_dev((u64)(uintptr_t)f, device_handle);
			dev->has_ownership = false;
		}
	}
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		return rc;

	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 4u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_alloc_swap_group(struct nv_rs_modeset_file *f,
					   const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[9] = { 0 }; /* deviceHandle + headMask[8] (36 bytes) */
	u32 sg_handle = 0;
	struct nv_rs_kms_device_slot *dev;
	int rc;

	/* 580.178.04 NvKmsAllocSwapGroupParams: 40 bytes (deviceHandle + headMask[8] + reply). */
	if (!p->address || p->size != NV_RS_KMS_ALLOC_SWAP_GROUP_SIZE)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;

	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, req[0]);
	if (!dev) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EINVAL;
	}
	if (dev->num_disps == 0) {
		rc = nv_rs_nvkms_validate_alloc_swap_group(p->address, p->size, &req[1]);
		if (rc) {
			mutex_unlock(&f->lock);
			mutex_unlock(&nv_rs_modeset_owner_lock);
			return rc;
		}
	}
	if (!nv_rs_modeset_is_owner_locked(f, dev)) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EPERM;
	}
	rc = nv_rs_nvkms_sg_alloc((u64)(uintptr_t)f, req[0], dev->rm_device_id,
				  &req[1], dev->num_disps, dev->num_heads, &sg_handle);
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		return rc;

	if (copy_to_user((u8 __user *)(uintptr_t)p->address +
			     NV_RS_KMS_ALLOC_SWAP_GROUP_REPLY_OFFSET,
			 &sg_handle, sizeof(sg_handle))) {
		mutex_lock(&nv_rs_modeset_owner_lock);
		(void)nv_rs_nvkms_sg_free((u64)(uintptr_t)f, req[0], sg_handle);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EFAULT;
	}
	return 0;
}

static long nv_rs_modeset_free_swap_group(struct nv_rs_modeset_file *f,
					  const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[2] = { 0, 0 };
	u32 zero = 0;
	struct nv_rs_kms_device_slot *dev;
	int rc;

	if (!p->address || p->size != NV_RS_KMS_FREE_SWAP_GROUP_SIZE)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_free_swap_group(p->address, p->size, req[0], req[1]);
	if (rc)
		return rc;

	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, req[0]);
	if (!dev) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EINVAL;
	}
	if (!nv_rs_modeset_is_owner_locked(f, dev)) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EPERM;
	}
	rc = nv_rs_nvkms_sg_free((u64)(uintptr_t)f, req[0], req[1]);
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		return rc;
	if (copy_to_user((u8 __user *)(uintptr_t)p->address +
			     NV_RS_KMS_FREE_SWAP_GROUP_REPLY_OFFSET,
			 &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static bool nv_rs_modeset_get_device_info(struct nv_rs_modeset_file *f,
					  u32 device_handle,
					  u32 *out_rm_dev_id,
					  u32 *out_num_disps,
					  u32 *out_num_heads,
					  struct nv_rs_kms_device **out_kms_dev)
{
	struct nv_rs_kms_device_slot *dev;
	bool found = false;

	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, device_handle);
	if (dev) {
		if (out_rm_dev_id)
			*out_rm_dev_id = dev->rm_device_id;
		if (out_num_disps)
			*out_num_disps = dev->num_disps;
		if (out_num_heads)
			*out_num_heads = dev->num_heads;
		if (out_kms_dev)
			*out_kms_dev = kms_dev_get(dev->kms_dev);
		found = true;
	}
	mutex_unlock(&f->lock);
	return found;
}

static bool nv_rs_modeset_find_conn_type(struct nv_rs_modeset_file *f,
					 u32 device_handle, u32 disp_handle,
					 u32 dpy_id, u32 *out_rm_dev_id,
					 u32 *out_conn_type)
{
	struct nv_rs_kms_device_slot *dev;
	bool found = false;
	u32 i;

	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, device_handle);
	if (dev && disp_handle >= 1u && disp_handle <= dev->num_disps) {
		for (i = 0; i < dev->num_conns; i++) {
			if (dev->conns[i].dpy_id == dpy_id) {
				if (out_rm_dev_id)
					*out_rm_dev_id = dev->rm_device_id;
				if (out_conn_type)
					*out_conn_type = dev->conns[i].type;
				found = true;
				break;
			}
		}
	}
	mutex_unlock(&f->lock);
	return found;
}

static bool nv_rs_modeset_has_disp(struct nv_rs_modeset_file *f,
				   u32 device_handle, u32 disp_handle)
{
	struct nv_rs_kms_device_slot *dev;
	bool found = false;

	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, device_handle);
	if (dev && disp_handle >= 1u && disp_handle <= dev->num_disps)
		found = true;
	mutex_unlock(&f->lock);
	return found;
}

static bool nv_rs_modeset_has_disp_head(struct nv_rs_modeset_file *f,
					u32 device_handle, u32 disp_handle, u32 head)
{
	struct nv_rs_kms_device_slot *dev;
	bool found = false;

	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, device_handle);
	if (dev && disp_handle >= 1u && disp_handle <= dev->num_disps &&
	    head < dev->num_heads)
		found = true;
	mutex_unlock(&f->lock);
	return found;
}

static long nv_rs_modeset_set_cursor_image(struct nv_rs_modeset_file *f,
					   const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[4] = { 0, 0, 0, 0 }; /* deviceHandle, dispHandle, head, surfaceHandle */
	int rc;

	if (!p->address || p->size != 52u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_set_cursor_image(p->address, p->size, req[0], req[1], req[2]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp_head(f, req[0], req[1], req[2]))
		return -EINVAL;
	if (req[3] != 0) {
		mutex_lock(&nv_rs_modeset_owner_lock);
		if (!nv_rs_nvkms_surface_exists((u64)(uintptr_t)f, req[0], req[3])) {
			mutex_unlock(&nv_rs_modeset_owner_lock);
			return -EINVAL;
		}
		mutex_unlock(&nv_rs_modeset_owner_lock);
	}
	{
		struct nv_rs_kms_device *kms_dev = NULL;
		u32 zero = 0;

		if (!nv_rs_modeset_get_device_info(f, req[0], NULL, NULL, NULL, &kms_dev) ||
		    !kms_dev)
			return -ENODEV;
		mutex_lock(&kms_dev->commit_lock);
		if (!kms_dev->disp_bar0 || !kms_dev->hw_channels_ready ||
		    !kms_dev->cursor_ready[req[2]]) {
			mutex_unlock(&kms_dev->commit_lock);
			kms_close_device(kms_dev);
			return -ENODEV;
		}
		if (req[3] == 0) {
			struct nv_rs_kms_head_commit c;
			void __iomem *core_ctrl = kms_dev->disp_bar0 + 0x000U;

			if (!kms_dev->core_pb.cpu_va ||
			    !nvdisp_pb_make_room(core_ctrl, &kms_dev->core_pb,
						 &kms_dev->core_put, 64U)) {
				mutex_unlock(&kms_dev->commit_lock);
				kms_close_device(kms_dev);
				return -EBUSY;
			}
			memset(&c, 0, sizeof(c));
			c.head = req[2];
			kms_hw_push_cursor_core(kms_dev, 0x2000U + req[2] * 0x400U, &c);
			nvdisp_pb_push1(&kms_dev->core_pb, &kms_dev->core_put,
					NVDISP_CORE_UPDATE, 0x1U);
			nvdisp_pb_kickoff(core_ctrl, kms_dev->core_put);
			mutex_lock(&nv_rs_kms_lock);
			kms_dev->heads[req[2]].cursor_surface_handle = 0;
			mutex_unlock(&nv_rs_kms_lock);
			mutex_unlock(&kms_dev->commit_lock);
			kms_close_device(kms_dev);
			if (copy_to_user((u8 __user *)(uintptr_t)p->address + 48u, &zero,
					 sizeof(zero)))
				return -EFAULT;
			return 0;
		}
		mutex_unlock(&kms_dev->commit_lock);
		kms_close_device(kms_dev);
		return -ENODEV;
	}
}

static long nv_rs_modeset_move_cursor(struct nv_rs_modeset_file *f,
				      const struct nv_rs_kms_ioctl_params *p)
{
	struct {
		u32 device_handle;
		u32 disp_handle;
		u32 head;
		s16 x;
		s16 y;
	} req;
	struct nv_rs_kms_device_slot *dev;
	struct nv_rs_kms_device *kms_dev = NULL;
	u32 zero = 0;
	int rc;

	if (!p->address || p->size != 20u)
		return -EINVAL;
	if (copy_from_user(&req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_move_cursor(p->address, p->size, req.device_handle,
					      req.disp_handle, req.head);
	if (rc)
		return rc;

	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, req.device_handle);
	if (!dev || req.disp_handle < 1u || req.disp_handle > dev->num_disps ||
	    req.head >= dev->num_heads) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EINVAL;
	}
	/* Require exclusive display-control ownership before programming shared CursorImm MMIO. */
	if (!nv_rs_modeset_is_owner_locked(f, dev)) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EPERM;
	}
	kms_dev = dev->kms_dev;
	if (!kms_dev) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EOPNOTSUPP;
	}
	mutex_lock(&nv_rs_kms_lock);
	if (kms_dev->disp_bar0 && kms_dev->cursor_ready[req.head] &&
	    kms_dev->caps.cursor_channel_class != 0) {
		void __iomem *cur_ctrl = kms_dev->disp_bar0 + 0x58000U +
					 req.head * NV_UDISP_CHANNEL_STRIDE;
		u32 pos = (((u32)(s32)req.y & 0xffffU) << 16) |
			  ((u32)(s32)req.x & 0xffffU);

		if (readl(cur_ctrl + 0x008U) >= 2U) {
			writel(pos, cur_ctrl + 0x208U);
			writel(0U, cur_ctrl + 0x200U);
			kms_dev->heads[req.head].cursor_x = req.x;
			kms_dev->heads[req.head].cursor_y = req.y;
			rc = 0;
		} else {
			rc = -EBUSY;
		}
	} else {
		rc = -EOPNOTSUPP;
	}
	mutex_unlock(&nv_rs_kms_lock);
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		return rc;
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 16u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_set_lut(struct nv_rs_modeset_file *f,
				  const struct nv_rs_kms_ioctl_params *p)
{
	u8 req_buf[68];
	u32 req[3] = { 0, 0, 0 };
	u32 in_surf = 0, out_surf = 0;
	u8 in_en = 0, out_en = 0;
	struct nv_rs_kms_device *kms_dev = NULL;
	u32 zero = 0;
	int rc;

	if (!p->address || p->size != 72u)
		return -EINVAL;
	if (copy_from_user(req_buf, (const void __user *)(uintptr_t)p->address, sizeof(req_buf)))
		return -EFAULT;
	memcpy(req, req_buf, sizeof(req));
	rc = nv_rs_nvkms_validate_set_lut(p->address, p->size, req[0], req[1], req[2]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp_head(f, req[0], req[1], req[2]))
		return -EINVAL;
	/* NvKmsSetLutCommonParams starts at +0x0c: inputLut/outputLut surface handles & enable flags. */
	memcpy(&in_surf, req_buf + 12u, 4u);
	in_en = req_buf[24u];
	memcpy(&out_surf, req_buf + 40u, 4u);
	out_en = req_buf[52u];
	if (in_surf != 0 || out_surf != 0) {
		mutex_lock(&nv_rs_modeset_owner_lock);
		if ((in_surf != 0 && !nv_rs_nvkms_surface_exists((u64)(uintptr_t)f, req[0], in_surf)) ||
		    (out_surf != 0 && !nv_rs_nvkms_surface_exists((u64)(uintptr_t)f, req[0], out_surf))) {
			mutex_unlock(&nv_rs_modeset_owner_lock);
			return -EINVAL;
		}
		mutex_unlock(&nv_rs_modeset_owner_lock);
	}
	if (!nv_rs_modeset_get_device_info(f, req[0], NULL, NULL, NULL, &kms_dev) || !kms_dev)
		return -ENODEV;
	mutex_lock(&kms_dev->commit_lock);
	if (!kms_dev->disp_bar0 || !kms_dev->hw_channels_ready || !kms_dev->core_pb.cpu_va) {
		mutex_unlock(&kms_dev->commit_lock);
		kms_close_device(kms_dev);
		return -ENODEV;
	}
	if (in_en != 0 || out_en != 0 || in_surf != 0 || out_surf != 0) {
		/* Active LUT surface DMA upload requires LUT ctxdma binding; do not report fake success. */
		mutex_unlock(&kms_dev->commit_lock);
		kms_close_device(kms_dev);
		return -ENODEV;
	}
	{
		void __iomem *core_ctrl = kms_dev->disp_bar0 + 0x000U;

		if (!nvdisp_pb_make_room(core_ctrl, &kms_dev->core_pb,
					 &kms_dev->core_put, 8U)) {
			mutex_unlock(&kms_dev->commit_lock);
			kms_close_device(kms_dev);
			return -EBUSY;
		}
		nvdisp_pb_push1(&kms_dev->core_pb, &kms_dev->core_put,
				NVDISP_CORE_UPDATE, 0x1U);
		nvdisp_pb_kickoff(core_ctrl, kms_dev->core_put);
		mutex_lock(&nv_rs_kms_lock);
		kms_dev->heads[req[2]].lut_seq++;
		mutex_unlock(&nv_rs_kms_lock);
	}
	mutex_unlock(&kms_dev->commit_lock);
	kms_close_device(kms_dev);
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 68u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_check_lut_notifier(struct nv_rs_modeset_file *f,
					     const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[3] = { 0, 0, 0 };
	struct nv_rs_kms_device *kms_dev = NULL;
	u8 done = 0;
	int rc;

	if (!p->address || p->size != 20u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_check_lut_notifier(p->address, p->size, req[0], req[1], req[2]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp_head(f, req[0], req[1], req[2]))
		return -EINVAL;
	if (!nv_rs_modeset_get_device_info(f, req[0], NULL, NULL, NULL, &kms_dev) || !kms_dev)
		return -ENODEV;
	mutex_lock(&nv_rs_kms_lock);
	if (!kms_dev->disp_bar0 || !kms_dev->hw_channels_ready) {
		mutex_unlock(&nv_rs_kms_lock);
		kms_close_device(kms_dev);
		return -ENODEV;
	}
	done = (readl(kms_dev->disp_bar0 + 0x000U) == readl(kms_dev->disp_bar0 + 0x004U)) ? 1u : 0u;
	mutex_unlock(&nv_rs_kms_lock);
	kms_close_device(kms_dev);
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 16u, &done, sizeof(done)))
		return -EFAULT;
	return 0;
}

/* [D] stock IdleBaseChannel (.text+0x1cb0, 580.178.04) returns FALSE, which nvkms_ioctl_common maps to -EPERM,
 * for an unknown device handle (handle 0 included) or a caller that is neither the modeset owner
 * (pDevEvo[0x4e]) nor the sub-owner. nv_rs_nvkms_perm_has is called under f->lock, as the other
 * SUB_OWNER-admitting gates do; it matches a committed SUB_OWNER acquire by this file on this GPU, where stock
 * matches the device handle (pDevEvo's sub-owner is one open device). Stock also admits a
 * privileged open (pOpenDev byte +0xe50), but only NVKMS's internal one has that flag, never an ioctl client. */
static bool nv_rs_modeset_file_is_owner(struct nv_rs_modeset_file *f, u32 device_handle)
{
	struct nv_rs_kms_device_slot *dev;
	bool owner;

	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, device_handle);
	owner = dev && (nv_rs_modeset_is_owner_locked(f, dev) ||
			nv_rs_nvkms_perm_has((u64)(uintptr_t)f, dev->rm_device_id, 3u /* SUB_OWNER */));
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	return owner;
}

/* [D] stock 580.178.04 (.text+0x1cb0) skips heads whose committed activeDpys is empty and polls every selected
 * head until all are idle or 2 s passed. hs->active is that committed state. A head without a window channel
 * (win_ready false) has no main layer to wait on; stock never has an active head in that state, so it is skipped. */
static bool kms_head_base_idle(struct nv_rs_kms_device *dev, u32 head)
{
	void __iomem *ctrl = dev->disp_bar0 + 0x10000U + head * NV_UDISP_CHANNEL_STRIDE;
	u32 get = readl(ctrl + 0x000U);

	/* An all-ones read means the device is gone: never idle. */
	return get != ~0U && get == readl(ctrl + 0x004U);
}

#define NV_RS_KMS_IDLE_TIMEOUT_US 2000000LL

/* NvKmsIdleBaseChannelParams, 36 bytes: request {deviceHandle, subDevicesPerHead[4]} at +0, reply
 * {stopSubDevicesPerHead[4]} at +20, the heads still busy at the timeout. The ioctl succeeds either way.
 * [D] Stock waits 200 s instead of 2 s when pDevEvo field 0x272 is neither 0 nor 7 (a simulation platform
 * in nvExceedsTimeoutUSec; not applicable to real GPUs).
 * [D] Stock does not stop the busy channels: IdleBaseChannelAll() only reports them, whatever its comment says.
 * [D] Stock decides "busy" per hw head from RM NVC370 GET_CHANNEL_INFO (state != IDLE) on the main layer
 * channel, and an RM failure counts as idle; a head with a headSurface channel (this driver has none) is
 * judged by its flip queue alone. Here the window channel's PUT (+0x000) != GET (+0x004) is used,
 * the offsets of NVC37E/NVC57E/NVC67E_PUT/GET and of this file's own nvdisp_pb_wait_idle(); a failed
 * (all-ones) read counts as busy instead. */
static long nv_rs_modeset_idle_base_channel(struct nv_rs_modeset_file *f,
					    const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[5] = { 0, 0, 0, 0, 0 }, stop[4];
	struct nv_rs_kms_device *kms_dev = NULL;
	ktime_t deadline;
	bool all_idle;
	u32 head;
	int rc;

	if (!p->address || p->size != 36u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_idle_base_channel(p->address, p->size, req[0]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_file_is_owner(f, req[0]))
		return -EPERM;
	/* The handle was freed since the owner check: unknown handle, as above. */
	if (!nv_rs_modeset_get_device_info(f, req[0], NULL, NULL, NULL, &kms_dev))
		return -EPERM;
	/* [D] stock returns TRUE with the reply zeroed when the device has no display (no pDispEvo). */
	if (!kms_dev) {
		memset(stop, 0, sizeof(stop));
		goto reply;
	}
	deadline = ktime_add_us(ktime_get(), NV_RS_KMS_IDLE_TIMEOUT_US);
	for (;;) {
		all_idle = true;
		memset(stop, 0, sizeof(stop));
		mutex_lock(&nv_rs_kms_lock);
		/* Stock reports success with an empty reply when there is no display hardware to poll. */
		if (!kms_dev->disp_bar0 || !kms_dev->hw_channels_ready) {
			mutex_unlock(&nv_rs_kms_lock);
			break;
		}
		for (head = 0; head < kms_dev->num_heads && head < 4u; head++) {
			if (!(req[1 + head] & 1u) || !kms_dev->heads[head].active ||
			    !kms_dev->win_ready[head])
				continue;
			if (!kms_head_base_idle(kms_dev, head)) {
				stop[head] = 1u;
				all_idle = false;
			}
		}
		/* The lock is dropped while waiting so a busy channel does not stall other ioctls. */
		mutex_unlock(&nv_rs_kms_lock);
		if (all_idle || ktime_after(ktime_get(), deadline))
			break;
		usleep_range(100, 200);
	}
	kms_close_device(kms_dev);
	/* shortcut: PUT/GET stands in for the RM channel state; switch to NVC370 GET_CHANNEL_INFO once the
	 * display RM control object (NVC372_DISPLAY_SW) is allocated by this driver. */
reply:
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 20u, stop, sizeof(stop)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_declare_dynamic_dpy_interest(struct nv_rs_modeset_file *f,
						       const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[4] = { 0, 0, 0, 0 }; /* deviceHandle, dispHandle, dpyId, interest */
	struct nv_rs_kms_device_slot *dev;
	u32 zero = 0;
	unsigned long flags;
	int rc;

	if (!p->address || p->size != 20u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_declare_dynamic_dpy_interest(p->address, p->size,
							       req[0], req[1], req[2]);
	if (rc)
		return rc;
	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, req[0]);
	if (!dev || req[1] < 1u || req[1] > dev->num_disps) {
		mutex_unlock(&f->lock);
		return -EINVAL;
	}
	spin_lock_irqsave(&nv_rs_modeset_files_lock, flags);
	if (req[3] != 0u)
		dev->dynamic_dpy_interest_mask |= req[2];
	else
		dev->dynamic_dpy_interest_mask &= ~req[2];
	spin_unlock_irqrestore(&nv_rs_modeset_files_lock, flags);
	mutex_unlock(&f->lock);
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 16u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_grant_permissions(struct nv_rs_modeset_file *f,
					    const struct nv_rs_kms_ioctl_params *p)
{
	/* Exact 580 NvKmsGrantPermissionsRequest (140 B):
	 * +0x00 s32 fd, +0x04 u32 deviceHandle, +0x08 NvKmsPermissions { u32 type, u8 payload[128] }. */
	u8 req_buf[140];
	s32 grant_fd = -1;
	u32 dev_handle = 0, perm_type = 0;
	u32 zero = 0;
	struct file *filp;
	struct nv_rs_modeset_file *grant_f;
	struct nv_rs_kms_device_slot *dev;
	bool authorized = false;
	int rc;

	if (!p->address || p->size != 144u)
		return -EINVAL;
	if (copy_from_user(req_buf, (const void __user *)(uintptr_t)p->address, sizeof(req_buf)))
		return -EFAULT;
	memcpy(&grant_fd, req_buf + 0x00, 4);
	memcpy(&dev_handle, req_buf + 0x04, 4);
	memcpy(&perm_type, req_buf + 0x08, 4);
	rc = nv_rs_nvkms_validate_grant_permissions(p->address, p->size, dev_handle,
						    grant_fd, perm_type);
	if (rc)
		return rc;
	filp = fget(grant_fd);
	if (!filp)
		return -EBADF;
	if (filp->f_op != &nv_rs_modeset_fops || !filp->private_data) {
		fput(filp);
		return -EINVAL;
	}
	grant_f = filp->private_data;

	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, dev_handle);
	if (!dev) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		fput(filp);
		return -EINVAL;
	}
	/* Enforce stock 580 issuer authority: device owner may grant FLIPPING/MODESET/SUB_OWNER;
	 * SUB_OWNER may grant FLIPPING/MODESET; unauthorized clients receive -EPERM. */
	if (nv_rs_modeset_is_owner_locked(f, dev))
		authorized = true;
	else if ((perm_type == 1u || perm_type == 2u) &&
		 nv_rs_nvkms_perm_has((u64)(uintptr_t)f, dev->rm_device_id, 3u /* SUB_OWNER */))
		authorized = true;
	if (!authorized) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		fput(filp);
		return -EPERM;
	}
	if (atomic_cmpxchg(&grant_f->fd_role, NV_RS_FD_ROLE_FRESH, NV_RS_FD_ROLE_RESERVING) !=
	    NV_RS_FD_ROLE_FRESH) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		fput(filp);
		return -EINVAL;
	}
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);

	/* Write the 4-byte zero reply BEFORE publishing the grant so a reply fault leaves
	 * zero grant published and restores grant_f to NV_RS_FD_ROLE_FRESH for retry. */
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 140u, &zero, sizeof(zero))) {
		atomic_set(&grant_f->fd_role, NV_RS_FD_ROLE_FRESH);
		fput(filp);
		return -EFAULT;
	}

	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, dev_handle);
	authorized = false;
	if (dev) {
		if (nv_rs_modeset_is_owner_locked(f, dev))
			authorized = true;
		else if ((perm_type == 1u || perm_type == 2u) &&
			 nv_rs_nvkms_perm_has((u64)(uintptr_t)f, dev->rm_device_id, 3u))
			authorized = true;
	}
	if (!dev) {
		rc = -EINVAL;
	} else if (!authorized) {
		rc = -EPERM;
	} else {
		rc = nv_rs_nvkms_perm_grant((u64)(uintptr_t)f, dev_handle, dev->rm_device_id,
					    (u64)(uintptr_t)grant_f, perm_type, req_buf + 0x0c);
	}
	if (rc == 0)
		atomic_set(&grant_f->fd_role, NV_RS_FD_ROLE_GRANT_PERM);
	else
		atomic_set(&grant_f->fd_role, NV_RS_FD_ROLE_FRESH);
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	fput(filp);
	return rc;
}

static long nv_rs_modeset_acquire_permissions(struct nv_rs_modeset_file *f,
					      const struct nv_rs_kms_ioctl_params *p)
{
	s32 grant_fd = -1;
	struct file *filp;
	struct nv_rs_modeset_file *grant_f;
	u32 rm_device_id = 0;
	u32 dev_handle = 0;
	u32 perm_type = 0;
	u64 pending_token = 0;
	u8 reply[136]; /* +0 deviceHandle, +4 NvKmsPermissions { type(4), payload[128] } */
	u32 i;
	int rc;

	if (!p->address || p->size != 140u)
		return -EINVAL;
	if (copy_from_user(&grant_fd, (const void __user *)(uintptr_t)p->address,
			   sizeof(grant_fd)))
		return -EFAULT;
	if (grant_fd < 0)
		return -EBADF;
	filp = fget(grant_fd);
	if (!filp)
		return -EBADF;
	if (filp->f_op != &nv_rs_modeset_fops || !filp->private_data) {
		fput(filp);
		return -EINVAL;
	}
	grant_f = filp->private_data;
	if (atomic_read(&grant_f->fd_role) != NV_RS_FD_ROLE_GRANT_PERM) {
		fput(filp);
		return -EINVAL;
	}

	memset(reply, 0, sizeof(reply));
	mutex_lock(&nv_rs_modeset_owner_lock);
	rc = nv_rs_nvkms_perm_grant_rm_dev((u64)(uintptr_t)grant_f, &rm_device_id);
	if (rc) {
		mutex_unlock(&nv_rs_modeset_owner_lock);
		fput(filp);
		return rc;
	}
	mutex_lock(&f->lock);
	for (i = 0; i < NV_RS_KMS_MAX_DEVICES_PER_FILE; i++) {
		if (f->devices[i].in_use && f->devices[i].rm_device_id == rm_device_id) {
			dev_handle = f->devices[i].handle;
			break;
		}
	}
	if (dev_handle == 0) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		fput(filp);
		return -EINVAL;
	}
	rc = nv_rs_nvkms_validate_acquire_permissions(p->address, p->size, dev_handle, grant_fd);
	if (rc == 0) {
		rc = nv_rs_nvkms_perm_acquire((u64)(uintptr_t)f, dev_handle, rm_device_id,
					      (u64)(uintptr_t)grant_f,
					      &perm_type, reply + 8u, &pending_token);
	}
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc) {
		fput(filp);
		return rc;
	}

	memcpy(reply + 0u, &dev_handle, 4);
	memcpy(reply + 4u, &perm_type, 4);
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 4u, reply, sizeof(reply))) {
		/* Un-reserve the held grant slot and remove acquisition so retry succeeds. */
		mutex_lock(&nv_rs_modeset_owner_lock);
		nv_rs_nvkms_perm_rollback((u64)(uintptr_t)f, dev_handle,
					  (u64)(uintptr_t)grant_f, pending_token);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		fput(filp);
		return -EFAULT;
	}
	mutex_lock(&nv_rs_modeset_owner_lock);
	nv_rs_nvkms_perm_commit((u64)(uintptr_t)grant_f, pending_token);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	fput(filp);
	return 0;
}

static long nv_rs_modeset_revoke_permissions(struct nv_rs_modeset_file *f,
					     const struct nv_rs_kms_ioctl_params *p)
{
	/* Exact 580 NvKmsRevokePermissionsRequest (140 B):
	 * +0x00 deviceHandle, +0x04 typeMask, +0x08 NvKmsPermissions { type(4), payload[128] }. */
	u8 req_buf[140];
	u32 dev_handle = 0, type_mask = 0, perm_type = 0;
	u32 zero = 0;
	struct nv_rs_kms_device_slot *dev;
	int rc;

	if (!p->address || p->size != 144u)
		return -EINVAL;
	if (copy_from_user(req_buf, (const void __user *)(uintptr_t)p->address, sizeof(req_buf)))
		return -EFAULT;
	memcpy(&dev_handle, req_buf + 0x00, 4);
	memcpy(&type_mask, req_buf + 0x04, 4);
	memcpy(&perm_type, req_buf + 0x08, 4);
	rc = nv_rs_nvkms_validate_revoke_permissions(p->address, p->size, dev_handle, type_mask);
	if (rc)
		return rc;

	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, dev_handle);
	if (!dev) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EINVAL;
	}
	if (type_mask == 0) {
		rc = nv_rs_nvkms_perm_revoke_expl((u64)(uintptr_t)f, dev->rm_device_id,
						  perm_type, req_buf + 0x0c);
	} else {
		/* Non-zero typeMask selects permission types only; ignore unused explicit payload. */
		rc = nv_rs_nvkms_perm_revoke((u64)(uintptr_t)f, dev->rm_device_id,
					     type_mask, 0u);
	}
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		return rc;
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 140u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_query_dpy_crc32(struct nv_rs_modeset_file *f,
					  const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[3] = { 0, 0, 0 }; /* deviceHandle, dispHandle, head (0..=3) */
	struct nv_rs_kms_device *kms_dev = NULL;
	u32 comp_crc = 0, rg_crc = 0, out_crc = 0;
	u8 reply[24];
	int rc, crc_rc = -EOPNOTSUPP;

	if (!p->address || p->size != 36u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_query_dpy_crc32(p->address, p->size, req[0], req[1], req[2]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp_head(f, req[0], req[1], req[2]))
		return -EINVAL;
	if (nv_rs_modeset_get_device_info(f, req[0], NULL, NULL, NULL, &kms_dev) && kms_dev) {
		crc_rc = kms_get_crc32(kms_dev, req[2], &comp_crc, &rg_crc, &out_crc);
		kms_close_device(kms_dev);
	}

	/* Exact 580 reply at +0x0c (24 bytes): 3x { u32 value; u8 supported; u8 pad[3]; }.
	 * Only mark sources supported when backed by actual hardware CRC readout. */
	memset(reply, 0, sizeof(reply));
	if (crc_rc == 0) {
		memcpy(reply + 0u, &comp_crc, 4);
		reply[4] = 1u;
		memcpy(reply + 8u, &rg_crc, 4);
		reply[12] = 1u;
		memcpy(reply + 16u, &out_crc, 4);
		reply[20] = 1u;
	}
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 12u, reply, sizeof(reply)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_join_swap_group(struct nv_rs_modeset_file *f,
					  const struct nv_rs_kms_ioctl_params *p)
{
	/* Stock 580 NvKmsJoinSwapGroupRequest: +0x00 u32 numMembers,
	 * +0x04 member[128], each 20 B: deviceHandle, swapGroupHandle, fifoHandle, fd, specified. */
	u8 *buf;
	u8 newly_added[128];
	u32 num_members = 0, i, j;
	u32 zero = 0;
	int rc = 0;

	if (!p->address || p->size != 2568u)
		return -EINVAL;
	memset(newly_added, 0, sizeof(newly_added));
	buf = kzalloc(2564u, GFP_KERNEL);
	if (!buf)
		return -ENOMEM;
	if (copy_from_user(buf, (const void __user *)(uintptr_t)p->address, 2564u)) {
		kfree(buf);
		return -EFAULT;
	}
	memcpy(&num_members, buf, 4u);
	if (num_members == 0 || num_members > 128u) {
		kfree(buf);
		return -EINVAL;
	}
	/* Validate all declared members before mutating registry state. */
	for (i = 0; i < num_members; i++) {
		u32 m_dev = 0, m_sg = 0, m_fifo = 0;
		const u8 *mp = buf + 4u + i * 20u;

		memcpy(&m_dev, mp + 0u, 4u);
		memcpy(&m_sg, mp + 4u, 4u);
		memcpy(&m_fifo, mp + 8u, 4u);
		rc = nv_rs_nvkms_validate_join_swap_group(p->address, p->size, m_dev, m_sg);
		if (rc || m_fifo == 0) {
			kfree(buf);
			return rc ? rc : -EINVAL;
		}
	}
	mutex_lock(&nv_rs_modeset_owner_lock);
	for (i = 0; i < num_members; i++) {
		u32 m_dev = 0, m_sg = 0, m_fifo = 0;
		const u8 *mp = buf + 4u + i * 20u;

		memcpy(&m_dev, mp + 0u, 4u);
		memcpy(&m_sg, mp + 4u, 4u);
		memcpy(&m_fifo, mp + 8u, 4u);
		rc = nv_rs_nvkms_sg_join((u64)(uintptr_t)f, m_dev, m_sg, m_fifo);
		if (rc < 0) {
			for (j = 0; j < i; j++) {
				u32 r_dev = 0, r_sg = 0, r_fifo = 0;
				const u8 *rp = buf + 4u + j * 20u;

				if (!newly_added[j])
					continue;
				memcpy(&r_dev, rp + 0u, 4u);
				memcpy(&r_sg, rp + 4u, 4u);
				memcpy(&r_fifo, rp + 8u, 4u);
				(void)nv_rs_nvkms_sg_leave((u64)(uintptr_t)f, r_dev, r_sg, r_fifo);
			}
			break;
		}
		newly_added[i] = (rc == 0) ? 1u : 0u;
		rc = 0;
	}
	mutex_unlock(&nv_rs_modeset_owner_lock);
	kfree(buf);
	if (rc)
		return rc;
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 2564u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_leave_swap_group(struct nv_rs_modeset_file *f,
					   const struct nv_rs_kms_ioctl_params *p)
{
	/* Stock 580 NvKmsLeaveSwapGroupRequest: +0x00 u32 numMembers,
	 * +0x04 member[128], each 8 B: deviceHandle, deferredRequestFifoHandle. */
	u8 *buf;
	u32 num_members = 0, i;
	u32 zero = 0;
	int rc = 0;

	if (!p->address || p->size != 1032u)
		return -EINVAL;
	buf = kzalloc(1028u, GFP_KERNEL);
	if (!buf)
		return -ENOMEM;
	if (copy_from_user(buf, (const void __user *)(uintptr_t)p->address, 1028u)) {
		kfree(buf);
		return -EFAULT;
	}
	memcpy(&num_members, buf, 4u);
	if (num_members == 0 || num_members > 128u) {
		kfree(buf);
		return -EINVAL;
	}
	for (i = 0; i < num_members; i++) {
		u32 m_dev = 0, m_fifo = 0;
		const u8 *mp = buf + 4u + i * 8u;

		memcpy(&m_dev, mp + 0u, 4u);
		memcpy(&m_fifo, mp + 4u, 4u);
		rc = nv_rs_nvkms_validate_leave_swap_group(p->address, p->size, m_dev, m_fifo);
		if (rc) {
			kfree(buf);
			return rc;
		}
	}
	mutex_lock(&nv_rs_modeset_owner_lock);
	for (i = 0; i < num_members; i++) {
		u32 m_dev = 0, m_fifo = 0;
		const u8 *mp = buf + 4u + i * 8u;

		memcpy(&m_dev, mp + 0u, 4u);
		memcpy(&m_fifo, mp + 4u, 4u);
		/* Resolve recorded swap-group membership by FIFO handle (handle=0). */
		rc = nv_rs_nvkms_sg_leave((u64)(uintptr_t)f, m_dev, 0u, m_fifo);
		if (rc)
			break;
	}
	mutex_unlock(&nv_rs_modeset_owner_lock);
	kfree(buf);
	if (rc)
		return rc;
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 1028u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_set_swap_group_clip_list(struct nv_rs_modeset_file *f,
						   const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[3] = { 0, 0, 0 }; /* deviceHandle, swapGroupHandle, nClipRects */
	struct nv_rs_kms_device_slot *dev;
	int rc;

	if (!p->address || p->size != 32u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_set_swap_group_clip_list(p->address, p->size,
							   req[0], req[1], req[2]);
	if (rc)
		return rc;
	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, req[0]);
	if (!dev) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EINVAL;
	}
	if (!nv_rs_modeset_is_owner_locked(f, dev)) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EPERM;
	}
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	/* Requires active hardware swap-group scanout channels. */
	return -ENODEV;
}

static long nv_rs_modeset_enable_vblank_sync_object(struct nv_rs_modeset_file *f,
						    const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[3] = { 0, 0, 0 }; /* deviceHandle, dispHandle, head */
	int rc;

	if (!p->address || p->size != 12u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_enable_vblank_sync_object(p->address, p->size,
							    req[0], req[1], req[2]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp_head(f, req[0], req[1], req[2]))
		return -EINVAL;
	/* Tegra/host1x vblank syncpt hardware is absent on discrete PCIe GPUs. */
	return -ENODEV;
}

static long nv_rs_modeset_disable_vblank_sync_object(struct nv_rs_modeset_file *f,
						     const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[4] = { 0, 0, 0, 0 }; /* deviceHandle, dispHandle, head, handle */
	int rc;

	if (!p->address || p->size != 20u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_disable_vblank_sync_object(p->address, p->size,
							     req[0], req[1], req[2]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp_head(f, req[0], req[1], req[2]))
		return -EINVAL;
	return -ENODEV;
}

static long nv_rs_modeset_notify_vblank(struct nv_rs_modeset_file *f,
					const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[4] = { 0, 0, 0, 0 }; /* deviceHandle, dispHandle, head, eventFd */
	struct nv_rs_kms_device *kms_dev = NULL;
	struct nv_rs_kms_device_slot *dev;
	struct file *filp = NULL;
	struct nv_rs_modeset_file *ev_f = NULL;
	struct nv_rs_vblank_waiter *waiter = NULL;
	u32 zero = 0;
	s32 ev_fd;
	int rc, role;

	if (!p->address || p->size != 20u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_notify_vblank(p->address, p->size, req[0], req[1], req[2]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp_head(f, req[0], req[1], req[2]))
		return -EINVAL;

	ev_fd = (s32)req[3];
	if (ev_fd < 0)
		return -EBADF;
	filp = fget(ev_fd);
	if (!filp)
		return -EBADF;
	if (filp->f_op != &nv_rs_modeset_fops || !filp->private_data) {
		fput(filp);
		return -EINVAL;
	}
	ev_f = filp->private_data;
	role = atomic_read(&ev_f->fd_role);
	if (role != NV_RS_FD_ROLE_FRESH && role != NV_RS_FD_ROLE_UNICAST_EVENT) {
		fput(filp);
		return -EINVAL;
	}

	if (!nv_rs_modeset_get_device_info(f, req[0], NULL, NULL, NULL, &kms_dev) || !kms_dev) {
		fput(filp);
		return -EINVAL;
	}

	waiter = kzalloc(sizeof(*waiter), GFP_KERNEL);
	if (!waiter) {
		kms_close_device(kms_dev);
		fput(filp);
		return -ENOMEM;
	}
	waiter->owner_file = f;
	waiter->owner_device_handle = req[0];
	waiter->ev_filp = filp;

	/* Write the zero reply before mutating ev_f->fd_role or linking the waiter so a
	 * fault here leaves zero side effects and cannot clobber concurrent registrations. */
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 16u, &zero, sizeof(zero))) {
		kfree(waiter);
		kms_close_device(kms_dev);
		fput(filp);
		return -EFAULT;
	}

	/* Follow lock order (f->lock -> nv_rs_kms_lock) and revalidate the device slot so
	 * concurrent FREE_DEVICE either removes our linked waiter or causes us to reject. */
	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, req[0]);
	if (!dev || dev->kms_dev != kms_dev || req[1] < 1u || req[1] > dev->num_disps ||
	    req[2] >= dev->num_heads) {
		mutex_unlock(&f->lock);
		kfree(waiter);
		kms_close_device(kms_dev);
		fput(filp);
		return -EINVAL;
	}
	/* Reject physical-display NOTIFY_VBLANK when the head has no registered HW IRQ
	 * callback so the caller never blocks forever waiting on an unregistered IRQ. */
	if (kms_dev->has_physical_connectors && kms_dev->heads[req[2]].vblank_irq_slot < 0) {
		mutex_unlock(&f->lock);
		kfree(waiter);
		kms_close_device(kms_dev);
		fput(filp);
		return -EOPNOTSUPP;
	}
	role = atomic_cmpxchg(&ev_f->fd_role,
			      NV_RS_FD_ROLE_FRESH,
			      NV_RS_FD_ROLE_UNICAST_EVENT);
	if (role != NV_RS_FD_ROLE_FRESH && role != NV_RS_FD_ROLE_UNICAST_EVENT) {
		mutex_unlock(&f->lock);
		kfree(waiter);
		kms_close_device(kms_dev);
		fput(filp);
		return -EINVAL;
	}
	mutex_lock(&nv_rs_kms_lock);
	{
		struct nv_rs_kms_head_state *hs = &kms_dev->heads[req[2]];
		unsigned long flags;

		waiter->is_hw = kms_dev->has_physical_connectors;
		waiter->arm_seq = (u64)atomic64_read(&hs->hw_vblank_seq);
		list_add_tail(&waiter->link, &hs->vblank_waiters);
		spin_lock_irqsave(&hs->vblank_work_lock, flags);
		atomic_inc(&hs->vblank_waiters_count);
		smp_mb__after_atomic();
		/* On physical displays, real HW vblank IRQs wake vblank_work via kms_vblank_irq_trampoline;
		 * re-check hw_vblank_seq after publishing the waiter so an IRQ racing between arm_seq
		 * and vblank_waiters_count still delivers promptly. */
		if (kms_dev->has_physical_connectors) {
			if ((u64)atomic64_read(&hs->hw_vblank_seq) > waiter->arm_seq &&
			    nv_rs_kms_wq)
				queue_delayed_work(nv_rs_kms_wq, &hs->vblank_work, 0);
		} else if (nv_rs_kms_wq) {
			queue_delayed_work(nv_rs_kms_wq, &hs->vblank_work,
					   kms_vblank_delay_jiffies(hs));
		}
		spin_unlock_irqrestore(&hs->vblank_work_lock, flags);
	}
	mutex_unlock(&nv_rs_kms_lock);
	mutex_unlock(&f->lock);
	kms_close_device(kms_dev);
	return 0;
}

struct nv_rs_connector_class {
	u32 type;
	u32 signal;
	const char *name;
};

static struct nv_rs_connector_class nv_rs_connector_class(u32 type)
{
	/* NvKmsConnectorType and NvKmsConnectorSignalFormat from nvkms-api-types.h. */
	switch (type) {
	case NV_RS_KMS_CONN_DP:
	case NV_RS_KMS_CONN_EDP:
		return (struct nv_rs_connector_class){ 0, 3, "DP" };
	case NV_RS_KMS_CONN_VGA:
		return (struct nv_rs_connector_class){ 1, 0, "VGA" };
	case NV_RS_KMS_CONN_DVI:
		return (struct nv_rs_connector_class){ 3, 2, "DVI-D" };
	case NV_RS_KMS_CONN_HDMI:
		return (struct nv_rs_connector_class){ 6, 2, "HDMI" };
	default:
		return (struct nv_rs_connector_class){ 10, 5, "Unknown" };
	}
}

static u32 nv_rs_connector_group(u32 type, bool legacy)
{
	u32 connector_type = nv_rs_connector_class(type).type;

	/* The legacy namespace numbers CRT and DFP connectors independently. */
	return legacy ? (connector_type == 1) : connector_type;
}

static u32 nv_rs_connector_index(const struct nv_rs_kms_device_slot *dev, u32 index, bool legacy)
{
	const struct nv_rs_kms_connector_info *target = &dev->conns[index];
	u32 group = nv_rs_connector_group(target->type, legacy);
	u32 i, j, ordinal = 0;

	for (i = 0; i < index; i++) {
		const struct nv_rs_kms_connector_info *ci = &dev->conns[i];

		if (nv_rs_connector_group(ci->type, legacy) != group)
			continue;
		if (ci->physical_index != U32_MAX) {
			if (ci->physical_index == target->physical_index)
				break;
			/* Count only the first display ID on this port within the group. */
			for (j = 0; j < i; j++)
				if (dev->conns[j].physical_index == ci->physical_index &&
				    nv_rs_connector_group(dev->conns[j].type, legacy) == group)
					break;
			if (j != i)
				continue;
		}
		ordinal++;
	}
	return ordinal;
}

static long nv_rs_modeset_query_connector_static_data(struct nv_rs_modeset_file *f,
						      const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[3] = { 0, 0, 0 }; /* deviceHandle, dispHandle, connectorHandle (1-based) */
	struct nv_rs_kms_device_slot *dev;
	struct nv_rs_kms_connector_info ci;
	bool found = false;
	u8 reply[32];
	struct nv_rs_connector_class cls;
	u32 type_index = 0, legacy_index = 0;
	int rc;

	if (!p->address || p->size != 44u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_query_connector_static_data(p->address, p->size,
							      req[0], req[1], req[2]);
	if (rc)
		return rc;

	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, req[0]);
	if (dev && req[1] >= 1u && req[1] <= dev->num_disps &&
	    req[2] >= 1u && req[2] <= dev->num_conns) {
		ci = dev->conns[req[2] - 1u];
		type_index = nv_rs_connector_index(dev, req[2] - 1u, false);
		legacy_index = nv_rs_connector_index(dev, req[2] - 1u, true);
		if (ci.physical_index == U32_MAX)
			ci.physical_index = req[2] - 1u; /* Public fallback for this handle. */
		found = true;
	}
	mutex_unlock(&f->lock);
	if (!found)
		return -EINVAL;

	cls = nv_rs_connector_class(ci.type);

	/* Exact 580 NvKmsQueryConnectorStaticDataReply at +0x0c (32 bytes):
	 * dpyId(+0), isDP(+4), isLvds(+5), locationOnChip(+6), legacyTypeIndex(+8),
	 * type(+12), typeIndex(+16), signalFormat(+20), physicalIndex(+24),
	 * physicalLocation(+28). Internal eDP is DP (isDP=1, isLvds=0). */
	memset(reply, 0, sizeof(reply));
	memcpy(reply + 0u, &ci.dpy_id, 4);
	reply[4] = (ci.type == NV_RS_KMS_CONN_DP || ci.type == NV_RS_KMS_CONN_EDP) ? 1u : 0u;
	reply[5] = 0u; /* isLvds: false for DP/eDP/HDMI/DVI/VGA */
	reply[6] = 1u; /* locationOnChip */
	memcpy(reply + 8u, &legacy_index, 4);        /* legacyTypeIndex */
	memcpy(reply + 12u, &cls.type, 4);         /* type */
	memcpy(reply + 16u, &type_index, 4);         /* typeIndex */
	memcpy(reply + 20u, &cls.signal, 4);        /* signalFormat */
	memcpy(reply + 24u, &ci.physical_index, 4); /* physicalIndex */
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 12u, reply, sizeof(reply)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_query_connector_dynamic_data(struct nv_rs_modeset_file *f,
						       const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[3] = { 0, 0, 0 };
	struct nv_rs_kms_device_slot *dev;
	bool found = false;
	u8 reply[8];
	int rc;

	if (!p->address || p->size != 20u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_query_connector_dynamic_data(p->address, p->size,
							       req[0], req[1], req[2]);
	if (rc)
		return rc;
	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, req[0]);
	if (dev && req[1] >= 1u && req[1] <= dev->num_disps &&
	    req[2] >= 1u && req[2] <= dev->num_conns)
		found = true;
	mutex_unlock(&f->lock);
	if (!found)
		return -EINVAL;

	memset(reply, 0, sizeof(reply));
	reply[0] = 1u; /* detectComplete = TRUE */
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 12u, reply, sizeof(reply)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_query_dpy_static_data(struct nv_rs_modeset_file *f,
						const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[3] = { 0, 0, 0 }; /* deviceHandle, dispHandle, dpyId */
	struct nv_rs_kms_device_slot *dev;
	/* Stock NvKmsQueryDpyStaticDataReply (nvkms-api.h). */
	struct {
		u32 connector_handle;
		u32 type;
		char dp_address[64];
		u8 mobile_internal;
		u8 is_dp_mst;
		u32 head_mask;
	} reply = { 0 };
	u32 i;
	int rc;

	static_assert(sizeof(reply) == 80);
	if (!p->address || p->size != 92u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_query_dpy_static_data(p->address, p->size,
							req[0], req[1], req[2]);
	if (rc)
		return rc;

	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, req[0]);
	if (dev && req[1] >= 1u && req[1] <= dev->num_disps) {
		for (i = 0; i < dev->num_conns; i++) {
			const struct nv_rs_kms_connector_info *ci = &dev->conns[i];

			if (ci->dpy_id == req[2]) {
				reply.connector_handle = i + 1u;
				reply.type = ci->display_type;
				reply.mobile_internal = ci->internal;
				reply.is_dp_mst = ci->is_dp_mst;
				reply.head_mask = ci->possible_heads;
				break;
			}
		}
	}
	mutex_unlock(&f->lock);
	if (!reply.connector_handle)
		return -EINVAL;

	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 12u, &reply, sizeof(reply)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_query_dpy_dynamic_data(struct nv_rs_modeset_file *f,
						 const struct nv_rs_kms_ioctl_params *p)
{
	u8 req_hdr[22];
	u32 dev_h, disp_h, dpy_id;
	u8 force_conn, force_disconn, override_edid, ignore_edid;
	u16 ov_edid_len = 0;
	struct nv_rs_kms_device_slot *dev;
	struct nv_rs_kms_device *kms_dev = NULL;
	struct nv_rs_kms_connector_info ci;
	bool found = false;
	u8 *edid_buf = NULL;
	u8 *reply = NULL;
	u32 edid_len = 0;
	u32 max_pclk_khz = 1620000u; /* 1.62 GHz display max pixel clock */
	u8 connected;
	u8 monitor_name[14] = { 0 }; /* E-EDID monitor name is at most 13 bytes. */
	u32 type_index = 0;
	struct nv_rs_connector_class cls;
	u32 i;
	int rc;

	if (!p->address || p->size != 37160u)
		return -EINVAL;
	if (copy_from_user(req_hdr, (const void __user *)(uintptr_t)p->address, sizeof(req_hdr)))
		return -EFAULT;
	memcpy(&dev_h, req_hdr + 0u, 4);
	memcpy(&disp_h, req_hdr + 4u, 4);
	memcpy(&dpy_id, req_hdr + 8u, 4);
	force_conn = req_hdr[12];
	force_disconn = req_hdr[13];
	override_edid = req_hdr[14];
	ignore_edid = req_hdr[15];
	memcpy(&ov_edid_len, req_hdr + 20u, sizeof(ov_edid_len));

	rc = nv_rs_nvkms_validate_query_dpy_dynamic_data(p->address, p->size,
							 dev_h, disp_h, dpy_id);
	if (rc)
		return rc;
	if (override_edid && (ov_edid_len < 128u || ov_edid_len > 2048u))
		return -EINVAL;

	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, dev_h);
	if (dev && disp_h >= 1u && disp_h <= dev->num_disps) {
		kms_dev = kms_dev_get(dev->kms_dev);
		for (i = 0; i < dev->num_conns; i++) {
			if (dev->conns[i].dpy_id == dpy_id) {
				ci = dev->conns[i];
				type_index = nv_rs_connector_index(dev, i, false);
				found = true;
				break;
			}
		}
	}
	mutex_unlock(&f->lock);
	if (!found) {
		if (kms_dev)
			kms_close_device(kms_dev);
		return -EINVAL;
	}

	edid_buf = kzalloc(NV_RS_KMS_EDID_MAX_BYTES, GFP_KERNEL);
	if (!edid_buf) {
		if (kms_dev)
			kms_close_device(kms_dev);
		return -ENOMEM;
	}
	reply = kvzalloc(0x8910u, GFP_KERNEL);
	if (!reply) {
		kfree(edid_buf);
		if (kms_dev)
			kms_close_device(kms_dev);
		return -ENOMEM;
	}

	connected = ci.connected ? 1u : 0u;
	if (force_conn)
		connected = 1u;
	if (force_disconn)
		connected = 0u;

	if (connected) {
		if (ignore_edid) {
			edid_len = 0;
		} else if (override_edid) {
			if (copy_from_user(edid_buf,
					   (const u8 __user *)(uintptr_t)p->address + 22u,
					   ov_edid_len)) {
				kvfree(reply);
				kfree(edid_buf);
				if (kms_dev)
					kms_close_device(kms_dev);
				return -EFAULT;
			}
			edid_len = ov_edid_len;
		} else if (kms_dev) {
			(void)kms_get_edid(kms_dev, dpy_id, edid_buf,
					   NV_RS_KMS_EDID_MAX_BYTES, &edid_len);
		}
	}
	if (kms_dev) {
		kms_close_device(kms_dev);
		kms_dev = NULL;
	}

	/* Exact 580 NvKmsQueryDpyDynamicDataReply starting at +0x818 (0x8910 bytes):
	 * reply+0x000 name[128], reply+0x080 maxPixelClockKHz(u32), reply+0x084 connected(u8),
	 * reply+0x086 physicalDimensions{heightInCM,widthInCM},
	 * reply+0x0ce edid.bufferSize(u16), reply+0x0d0 edid.valid(u8), reply+0x0d1 edid.buffer[]. */
	if (edid_len >= 128u && edid_len <= 2048u) {
		static const u8 edid_hdr[8] = { 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00 };
		u8 csum = 0;
		u32 b;
		bool base_valid = (memcmp(edid_buf, edid_hdr, sizeof(edid_hdr)) == 0);

		for (b = 0; b < 128u && base_valid; b++)
			csum += edid_buf[b];
		if (base_valid && csum == 0u) {
			u16 bsz = (u16)edid_len;

			(void)nv_rs_nvkms_edid_name(edid_buf, edid_len, monitor_name,
						    sizeof(monitor_name));
			reply[0x086u] = edid_buf[22]; /* heightInCM */
			reply[0x087u] = edid_buf[21]; /* widthInCM */
			memcpy(reply + 0x0ceu, &bsz, sizeof(bsz));
			reply[0x0d0u] = 1u; /* edid.valid */
			memcpy(reply + 0x0d1u, edid_buf, edid_len);
		}
	}
	cls = nv_rs_connector_class(ci.type);
	if (monitor_name[0])
		snprintf((char *)reply, 128, "%s (%s-%u)", monitor_name, cls.name, type_index);
	else
		snprintf((char *)reply, 128, "%s-%u", cls.name, type_index);
	memcpy(reply + 0x080u, &max_pclk_khz, sizeof(max_pclk_khz));
	reply[0x084u] = connected;
	/* E-EDID 1.4 Table 3.12 requires both values for a physical size. */
	if (!reply[0x086u] || !reply[0x087u])
		memset(reply + 0x086u, 0, 2);

	rc = copy_to_user((u8 __user *)(uintptr_t)p->address + 0x818u, reply, 0x8910u) ? -EFAULT : 0;
	kvfree(reply);
	kfree(edid_buf);
	return rc;
}

/* Validate stock 580 NvKmsModeValidationParams (176 bytes at req+12) against a candidate timing.
 * Returns true if the mode satisfies all supplied constraints, false otherwise. */
static bool nv_rs_frequency_in_ranges(const u8 *ranges, u64 frequency)
{
	u32 count, i;

	memcpy(&count, ranges + 4u, sizeof(count));
	if (!count)
		return true;
	if (count > 8u)
		return false;
	for (i = 0; i < count; i++) {
		u32 high, low;

		memcpy(&high, ranges + 8u + i * 8u, sizeof(high));
		memcpy(&low, ranges + 12u + i * 8u, sizeof(low));
		/* ValidateMode uses strict bounds and a rounded one-percent tolerance. */
		if (frequency > div_u64((u64)low * 99u + 50u, 100u) &&
		    frequency < div_u64((u64)high * 101u + 50u, 100u))
			return true;
	}
	return false;
}

static bool nv_rs_modeset_check_mode_validation(const u8 *mv,
						const struct nv_rs_nvkms_mode_timing *mt)
{
	u32 stereo_mode, dsc_mode, dsc_bpp, overrides;
	u64 hsync_hz;

	if (!mv || !mt || mt->htotal == 0 || mt->vtotal == 0)
		return false;
	if (nv_rs_nvkms_mode_validate(mt, 16384u, 16384u, 2400000u) != 0)
		return false;

	/* NvKmsModeValidationParams offsets (stock 580 nvkms-api.h):
	 * +4 stereoMode(u32), +12 validSyncs { +0 ignoreEdid(u8), +4 horizSyncHz(72 B),
	 * +76 vertRefreshHz1k(72 B) }, +160 dscMode(u32), +164 dscOverrideBitsPerPixelX16(u32). */
	memcpy(&stereo_mode, mv + 4u, 4);
	memcpy(&overrides, mv + 8u, 4);
	memcpy(&dsc_mode, mv + 160u, 4);
	memcpy(&dsc_bpp, mv + 164u, 4);
	if (stereo_mode != 0u || dsc_mode > 2u)
		return false;
	if (dsc_bpp != 0u && (dsc_bpp < 128u || dsc_bpp > 512u))
		return false;

	/* Clock per horizontal period, rounded as in the stock axb_div_c().
	 * RRx1k already represents the field rate for interlace and the frame
	 * rate for doublescan. Both VALIDATE_MODE entry points supply it. */
	hsync_hz = div_u64((u64)mt->pixel_clock_khz * 1000u + mt->htotal / 2u, mt->htotal);
	return ((overrides & (1u << 2)) || nv_rs_frequency_in_ranges(mv + 16u, hsync_hz)) &&
	       ((overrides & (1u << 3)) || nv_rs_frequency_in_ranges(mv + 88u, mt->refresh_mhz));
}

/* Encode nv_rs_nvkms_mode_timing into NvModeTimings (580.178.04,
 * src/common/unix/common/inc/nv_mode_timings.h). _nv000614kms clears 48
 * bytes and stores sizeMM.w and sizeMM.h at 0x1e and 0x20, respectively. */
static void nv_rs_modeset_encode_nv_mode_timings(u8 dst[48],
						 const struct nv_rs_nvkms_mode_timing *mt)
{
	u64 pclk_hz = (u64)mt->pixel_clock_khz * 1000ULL;
	u16 hv = (u16)mt->hdisplay;
	u16 hss = (u16)mt->hsync_start;
	u16 hse = (u16)mt->hsync_end;
	u16 ht = (u16)mt->htotal;
	u16 vv = (u16)mt->vdisplay;
	u16 vss = (u16)mt->vsync_start;
	u16 vse = (u16)mt->vsync_end;
	u16 vt = (u16)mt->vtotal;

	memset(dst, 0, 48);
	memcpy(dst + 0u, &pclk_hz, 8);
	memcpy(dst + 8u, &mt->refresh_mhz, 4);
	memcpy(dst + 12u, &hv, 2);
	memcpy(dst + 14u, &hss, 2);
	memcpy(dst + 16u, &hse, 2);
	memcpy(dst + 18u, &ht, 2);
	memcpy(dst + 22u, &vv, 2);
	memcpy(dst + 24u, &vss, 2);
	memcpy(dst + 26u, &vse, 2);
	memcpy(dst + 28u, &vt, 2);
	memcpy(dst + 30u, mt->image_size_mm, sizeof(mt->image_size_mm));
	dst[34] = (mt->flags & 0x10u) ? 1u : 0u; /* interlaced */
	dst[36] = (mt->flags & 0x01u) ? 1u : 0u; /* hSyncPos */
	dst[37] = (mt->flags & 0x02u) ? 1u : 0u; /* hSyncNeg */
	dst[38] = (mt->flags & 0x04u) ? 1u : 0u; /* vSyncPos */
	dst[39] = (mt->flags & 0x08u) ? 1u : 0u; /* vSyncNeg */
}

static long nv_rs_modeset_validate_mode_index(struct nv_rs_modeset_file *f,
					      const struct nv_rs_kms_ioctl_params *p)
{
	u8 *req_buf = NULL;
	u32 dev_h = 0, disp_h = 0, dpy_id = 0, mode_idx = 0;
	struct nv_rs_kms_device *kms_dev = NULL;
	struct nv_rs_nvkms_mode_timing mt;
	u8 *edid_buf = NULL;
	u8 *reply = NULL;
	u32 edid_len = 0;
	int mrc, rc;

	if (!p->address || p->size != 720u)
		return -EINVAL;
	req_buf = kzalloc(208u, GFP_KERNEL);
	if (!req_buf)
		return -ENOMEM;
	if (copy_from_user(req_buf, (const void __user *)(uintptr_t)p->address, 208u)) {
		kfree(req_buf);
		return -EFAULT;
	}
	memcpy(&dev_h, req_buf + 0u, 4);
	memcpy(&disp_h, req_buf + 4u, 4);
	memcpy(&dpy_id, req_buf + 8u, 4);
	/* Stock 580 NvKmsValidateModeIndexRequest: modeValidation is 176 B at +12,
	 * modeIndex is u32 at +188 (+0xbc). */
	memcpy(&mode_idx, req_buf + 188u, 4);

	rc = nv_rs_nvkms_validate_mode_index(p->address, p->size, dev_h, disp_h, dpy_id);
	if (rc) {
		kfree(req_buf);
		return rc;
	}
	if (!nv_rs_modeset_has_disp(f, dev_h, disp_h)) {
		kfree(req_buf);
		return -EINVAL;
	}
	(void)nv_rs_modeset_get_device_info(f, dev_h, NULL, NULL, NULL, &kms_dev);

	edid_buf = kzalloc(NV_RS_KMS_EDID_MAX_BYTES, GFP_KERNEL);
	if (!edid_buf) {
		kfree(req_buf);
		if (kms_dev)
			kms_close_device(kms_dev);
		return -ENOMEM;
	}
	reply = kzalloc(0x200u, GFP_KERNEL);
	if (!reply) {
		kfree(edid_buf);
		kfree(req_buf);
		if (kms_dev)
			kms_close_device(kms_dev);
		return -ENOMEM;
	}

	if (kms_dev) {
		(void)kms_get_edid(kms_dev, dpy_id, edid_buf, NV_RS_KMS_EDID_MAX_BYTES, &edid_len);
		kms_close_device(kms_dev);
		kms_dev = NULL;
	}
	memset(&mt, 0, sizeof(mt));
	mrc = nv_rs_nvkms_mode_from_edid(edid_buf, edid_len, mode_idx, &mt);
	kfree(edid_buf);

	/* Exact 580 NvKmsValidateModeIndexReply at +0xd0 (512 bytes):
	 * +0 end(u8), +1 valid(u8), +8 NvKmsMode { timings(48 B), name[32] },
	 * +236 preferredMode(u8), +237 description[64], +304 source(u32: NvKmsModeSource). */
	if (mrc == 0) {
		u32 source = mt.source;

		reply[0] = 0u; /* end = FALSE */
		reply[236] = mt.preferred ? 1u : 0u;
		memcpy(reply + 304u, &source, sizeof(source));
		if (nv_rs_modeset_check_mode_validation(req_buf + 12u, &mt)) {
			reply[1] = 1u; /* valid = TRUE */
			nv_rs_modeset_encode_nv_mode_timings(reply + 8u, &mt);
			scnprintf((char *)(reply + 8u + 48u), 32, "%ux%u",
				  mt.hdisplay, mt.vdisplay);
			scnprintf((char *)(reply + 237u), 64, "%ux%u@%u.%03uHz",
				  mt.hdisplay, mt.vdisplay,
				  mt.refresh_mhz / 1000u, mt.refresh_mhz % 1000u);
		} else {
			reply[1] = 0u; /* candidate exists, but failed validation constraints */
		}
	} else {
		reply[0] = 1u; /* end = TRUE */
		reply[1] = 0u; /* valid = FALSE */
	}

	kfree(req_buf);
	rc = copy_to_user((u8 __user *)(uintptr_t)p->address + 0xd0u, reply, 0x200u) ? -EFAULT : 0;
	kfree(reply);
	return rc;
}

static long nv_rs_modeset_validate_mode(struct nv_rs_modeset_file *f,
					const struct nv_rs_kms_ioctl_params *p)
{
	u8 *req_buf = NULL;
	u32 dev_h = 0, disp_h = 0, dpy_id = 0;
	struct nv_rs_nvkms_mode_timing mt;
	u64 pclk_hz = 0;
	u16 hv = 0, hss = 0, hse = 0, ht = 0, vv = 0, vss = 0, vse = 0, vt = 0;
	u8 *reply;
	bool valid;
	int rc;

	if (!p->address || p->size != 640u)
		return -EINVAL;
	req_buf = kzalloc(288u, GFP_KERNEL);
	if (!req_buf)
		return -ENOMEM;
	if (copy_from_user(req_buf, (const void __user *)(uintptr_t)p->address, 288u)) {
		kfree(req_buf);
		return -EFAULT;
	}
	memcpy(&dev_h, req_buf + 0u, 4);
	memcpy(&disp_h, req_buf + 4u, 4);
	memcpy(&dpy_id, req_buf + 8u, 4);
	rc = nv_rs_nvkms_validate_mode(p->address, p->size, dev_h, disp_h, dpy_id);
	if (rc) {
		kfree(req_buf);
		return rc;
	}
	if (!nv_rs_modeset_has_disp(f, dev_h, disp_h)) {
		kfree(req_buf);
		return -EINVAL;
	}

	/* Stock 580 NvKmsValidateModeRequest: modeValidation at +12 (176 B),
	 * mode (NvKmsMode: 48 B NvModeTimings + 32 B name) at +192 (+0xc0). */
	memset(&mt, 0, sizeof(mt));
	memcpy(&pclk_hz, req_buf + 0xc0u + 0u, 8);
	memcpy(&mt.refresh_mhz, req_buf + 0xc0u + 8u, 4);
	memcpy(&hv, req_buf + 0xc0u + 12u, 2);
	memcpy(&hss, req_buf + 0xc0u + 14u, 2);
	memcpy(&hse, req_buf + 0xc0u + 16u, 2);
	memcpy(&ht, req_buf + 0xc0u + 18u, 2);
	memcpy(&vv, req_buf + 0xc0u + 22u, 2);
	memcpy(&vss, req_buf + 0xc0u + 24u, 2);
	memcpy(&vse, req_buf + 0xc0u + 26u, 2);
	memcpy(&vt, req_buf + 0xc0u + 28u, 2);
	{
		u64 pclk_khz = div_u64(pclk_hz, 1000u);

		mt.pixel_clock_khz = (pclk_khz > 2400000ULL) ? 0u : (u32)pclk_khz;
	}
	mt.hdisplay = hv;
	mt.hsync_start = hss;
	mt.hsync_end = hse;
	mt.htotal = ht;
	mt.vdisplay = vv;
	mt.vsync_start = vss;
	mt.vsync_end = vse;
	mt.vtotal = vt;
	if (req_buf[0xc0u + 34u])
		mt.flags |= 0x10u;
	if (req_buf[0xc0u + 36u])
		mt.flags |= 0x01u;
	if (req_buf[0xc0u + 37u])
		mt.flags |= 0x02u;
	if (req_buf[0xc0u + 38u])
		mt.flags |= 0x04u;
	if (req_buf[0xc0u + 39u])
		mt.flags |= 0x08u;

	valid = (mt.pixel_clock_khz != 0u) &&
		nv_rs_modeset_check_mode_validation(req_buf + 12u, &mt);
	kfree(req_buf);

	reply = kzalloc(0x160u, GFP_KERNEL);
	if (!reply)
		return -ENOMEM;
	reply[0] = valid ? 1u : 0u; /* +0x120 valid */
	rc = copy_to_user((u8 __user *)(uintptr_t)p->address + 0x120u, reply, 0x160u) ? -EFAULT : 0;
	kfree(reply);
	return rc;
}

static long nv_rs_modeset_set_mode(struct nv_rs_modeset_file *f,
				   const struct nv_rs_kms_ioctl_params *p)
{
	/* Exact 580.178.04 NvKmsSetModeRequest: +0x00 deviceHandle, +0x04 commit (u8 + pad),
	 * +0x08 requestedDispsBitMask (nvkms-api.h:2039-2062). */
	u32 req[3] = { 0, 0, 0 };
	struct nv_rs_kms_device_slot *dev;
	u8 commit_flag;
	u32 disps_mask;
	bool authorized = false;
	int rc;

	if (!p->address || p->size != 171936u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	commit_flag = (u8)(req[1] & 0xffu);
	disps_mask = req[2];
	rc = nv_rs_nvkms_validate_set_mode(p->address, p->size, req[0], disps_mask);
	if (rc)
		return rc;

	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, req[0]);
	if (!dev) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EINVAL;
	}
	if (nv_rs_modeset_is_owner_locked(f, dev) ||
	    nv_rs_nvkms_perm_has((u64)(uintptr_t)f, dev->rm_device_id, 2u /* MODESET */) ||
	    nv_rs_nvkms_perm_has((u64)(uintptr_t)f, dev->rm_device_id, 3u /* SUB_OWNER */))
		authorized = true;
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);

	if (!authorized)
		return -EPERM;

	{
		struct nv_rs_kms_device *kms_dev = NULL;
		u32 num_disps = 0;

		if (!nv_rs_modeset_get_device_info(f, req[0], NULL, &num_disps, NULL, &kms_dev) ||
		    !kms_dev)
			return -ENODEV;
		if (num_disps == 0 || (disps_mask & ~((1u << num_disps) - 1u)) != 0) {
			kms_close_device(kms_dev);
			return -EINVAL;
		}
		mutex_lock(&nv_rs_kms_lock);
		if (!kms_dev->disp_bar0 || !kms_dev->hw_channels_ready ||
		    !kms_dev->core_pb.cpu_va) {
			mutex_unlock(&nv_rs_kms_lock);
			kms_close_device(kms_dev);
			return -ENODEV;
		}
		if (commit_flag != 0) {
			/* Full per-head NVKMS chardev modeset commit is served via DRM atomic/KAPI;
			 * never report fake success without applying requested head configurations. */
			mutex_unlock(&nv_rs_kms_lock);
			kms_close_device(kms_dev);
			return -ENODEV;
		}
		mutex_unlock(&nv_rs_kms_lock);
		kms_close_device(kms_dev);
	}
	return 0;
}

static long nv_rs_modeset_flip(struct nv_rs_modeset_file *f,
			       const struct nv_rs_kms_ioctl_params *p)
{
	struct {
		u32 device_handle;
		u32 pad;
		u64 p_flip_head;
		u32 num_flip_heads;
		u8  commit;
		u8  pad2[3];
	} req;
	struct nv_rs_kms_device_slot *dev;
	bool authorized = false;
	int rc;

	if (!p->address || p->size != 3112u)
		return -EINVAL;
	if (copy_from_user(&req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_flip_580(p->address, p->size, req.device_handle,
					   req.p_flip_head, req.num_flip_heads);
	if (rc)
		return rc;

	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	dev = nv_rs_modeset_find_device_locked(f, req.device_handle);
	if (!dev) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EINVAL;
	}
	if (nv_rs_modeset_is_owner_locked(f, dev) ||
	    nv_rs_nvkms_perm_has((u64)(uintptr_t)f, dev->rm_device_id, 1u /* FLIPPING */) ||
	    nv_rs_nvkms_perm_has((u64)(uintptr_t)f, dev->rm_device_id, 2u /* MODESET */) ||
	    nv_rs_nvkms_perm_has((u64)(uintptr_t)f, dev->rm_device_id, 3u /* SUB_OWNER */))
		authorized = true;
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);

	if (!authorized)
		return -EPERM;

	{
		struct nv_rs_kms_device *kms_dev = NULL;
		u32 num_heads = 0;
		u32 fh_hdr[2] = { 0, 0 }; /* NvKmsFlipRequestOneHead: sd, head */

		if (!nv_rs_modeset_get_device_info(f, req.device_handle, NULL, NULL, &num_heads,
						   &kms_dev) ||
		    !kms_dev)
			return -ENODEV;
		if (copy_from_user(fh_hdr, (const void __user *)(uintptr_t)req.p_flip_head,
				   sizeof(fh_hdr))) {
			kms_close_device(kms_dev);
			return -EFAULT;
		}
		if (fh_hdr[0] != 0 || fh_hdr[1] >= num_heads) {
			kms_close_device(kms_dev);
			return -EINVAL;
		}
		mutex_lock(&nv_rs_kms_lock);
		if (!kms_dev->disp_bar0 || !kms_dev->hw_channels_ready ||
		    !kms_dev->core_pb.cpu_va) {
			mutex_unlock(&nv_rs_kms_lock);
			kms_close_device(kms_dev);
			return -ENODEV;
		}
		if (req.commit != 0) {
			/* Full per-head surface flip commit is served via DRM atomic/KAPI;
			 * do not report fake success without programming the requested surface. */
			mutex_unlock(&nv_rs_kms_lock);
			kms_close_device(kms_dev);
			return -ENODEV;
		}
		mutex_unlock(&nv_rs_kms_lock);
		kms_close_device(kms_dev);
	}
	return 0;
}

static long nv_rs_modeset_set_dpy_attribute(struct nv_rs_modeset_file *f,
					    const struct nv_rs_kms_ioctl_params *p)
{
	struct {
		u32 device_handle;
		u32 disp_handle;
		u32 dpy_id;
		u32 attr;
		s64 value;
	} req;
	u32 rm_dev_id = 0;
	u32 zero = 0;
	int rc;

	if (!p->address || p->size != 32u)
		return -EINVAL;
	if (copy_from_user(&req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_set_dpy_attribute(p->address, p->size, req.device_handle,
						    req.disp_handle, req.dpy_id);
	if (rc)
		return rc;
	if (!nv_rs_modeset_find_conn_type(f, req.device_handle, req.disp_handle,
					  req.dpy_id, &rm_dev_id, NULL))
		return -EINVAL;
	{
		struct nv_rs_nvkms_attr_valid_values vv;

		memset(&vv, 0, sizeof(vv));
		rc = nv_rs_nvkms_dpy_attr_valid(req.attr, &vv);
		if (rc)
			return rc;
		if (!(vv.flags & 2u))
			return -EPERM;
		if (req.value < vv.min_or_mask || req.value > vv.max_val)
			return -EINVAL;
	}
	if (req.attr == 29u) {
		/* NV_KMS_DPY_ATTRIBUTE_DPMS (29): hold owner_lock across authorization,
		 * hardware power control, and readable-state update (lock order:
		 * nv_rs_modeset_owner_lock -> f->lock -> nv_rs_kms_lock). */
		struct nv_rs_kms_device *kms_dev = NULL;
		struct nv_rs_kms_device_slot *dev_slot;
		bool authorized = false;

		mutex_lock(&nv_rs_modeset_owner_lock);
		mutex_lock(&f->lock);
		dev_slot = nv_rs_modeset_find_device_locked(f, req.device_handle);
		if (dev_slot &&
		    (nv_rs_modeset_is_owner_locked(f, dev_slot) ||
		     nv_rs_nvkms_perm_has((u64)(uintptr_t)f, dev_slot->rm_device_id, 2u) ||
		     nv_rs_nvkms_perm_has((u64)(uintptr_t)f, dev_slot->rm_device_id, 3u))) {
			authorized = true;
			kms_dev = dev_slot->kms_dev;
		}
		if (!authorized) {
			mutex_unlock(&f->lock);
			mutex_unlock(&nv_rs_modeset_owner_lock);
			return -EPERM;
		}
		if (!kms_dev) {
			mutex_unlock(&f->lock);
			mutex_unlock(&nv_rs_modeset_owner_lock);
			return -ENODEV;
		}
		/* Serialize DPMS ON/OFF + cancellation with kms_hw_commit_head()
		 * pending power-off cleanups (lock order: owner -> f->lock -> commit_lock -> kms_lock). */
		mutex_lock(&kms_dev->commit_lock);
		rc = kms_set_monitor_power_gsp(kms_dev, req.dpy_id, req.value == 0);
		if (rc == 0 && req.value == 0) {
			mutex_lock(&nv_rs_kms_lock);
			kms_dp_cancel_pending_power_off_locked(kms_dev, req.dpy_id);
			mutex_unlock(&nv_rs_kms_lock);
		}
		mutex_unlock(&kms_dev->commit_lock);
		mutex_unlock(&f->lock);
		if (rc) {
			mutex_unlock(&nv_rs_modeset_owner_lock);
			return rc;
		}
		(void)nv_rs_nvkms_dpy_attr_set(rm_dev_id, req.dpy_id, 29u, req.value);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		if (copy_to_user((u8 __user *)(uintptr_t)p->address + 24u, &zero, sizeof(zero)))
			return -EFAULT;
		return 0;
	}
	mutex_lock(&nv_rs_modeset_owner_lock);
	rc = nv_rs_nvkms_dpy_attr_set(rm_dev_id, req.dpy_id, req.attr, req.value);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		return rc == -EOPNOTSUPP ? -ENODEV : rc;
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 24u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_get_dpy_attribute(struct nv_rs_modeset_file *f,
					    const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[4] = { 0, 0, 0, 0 }; /* dev, disp, dpyId, attr */
	u32 rm_dev_id = 0, conn_type = NV_RS_KMS_CONN_DP;
	s64 val = 0;
	int rc;

	if (!p->address || p->size != 24u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_get_dpy_attribute(p->address, p->size, req[0], req[1], req[2]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_find_conn_type(f, req[0], req[1], req[2], &rm_dev_id, &conn_type))
		return -EINVAL;

	mutex_lock(&nv_rs_modeset_owner_lock);
	rc = nv_rs_nvkms_dpy_attr_get(rm_dev_id, req[2], req[3], &val);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		return rc;
	/* Resolve DigitalSignal (stock enum ID 19) from the actual queried connector type.
	 * Stock enum NvKmsDpyAttributeDigitalSignalValue: LVDS=0, TMDS=1, DISPLAYPORT=2. */
	if (req[3] == 19u) {
		switch (conn_type) {
		case NV_RS_KMS_CONN_HDMI:
		case NV_RS_KMS_CONN_DVI:
			val = 1; /* NV_KMS_DPY_ATTRIBUTE_DIGITAL_SIGNAL_TMDS */
			break;
		case NV_RS_KMS_CONN_VGA:
			val = 0;
			break;
		default:
			val = 2; /* NV_KMS_DPY_ATTRIBUTE_DIGITAL_SIGNAL_DISPLAYPORT */
			break;
		}
	}
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 16u, &val, sizeof(val)))
		return -EFAULT;
	return 0;
}

/* Encode internal Rust NvkmsAttrValidValues into stock 580 24-byte
 * NvKmsAttributeValidValuesCommonReply: readable(+0), writable(+1), type(+4),
 * range{min(+8), max(+16)} or bits.ints(+8). */
static void nv_rs_modeset_encode_attr_valid_values(
	const struct nv_rs_nvkms_attr_valid_values *vv, u8 out[24])
{
	u32 api_type;

	memset(out, 0, 24);
	out[0] = (vv->flags & 1u) ? 1u : 0u; /* readable */
	out[1] = (vv->flags & 2u) ? 1u : 0u; /* writable */
	switch (vv->value_type) {
	case 1u:
		api_type = 2u; /* NV_KMS_ATTRIBUTE_TYPE_INTBITS */
		break;
	case 2u:
		api_type = 1u; /* NV_KMS_ATTRIBUTE_TYPE_BOOLEAN */
		break;
	case 0u:
	default:
		api_type = 3u; /* NV_KMS_ATTRIBUTE_TYPE_RANGE */
		break;
	}
	memcpy(out + 4u, &api_type, sizeof(api_type));
	if (api_type == 3u) {
		memcpy(out + 8u, &vv->min_or_mask, sizeof(vv->min_or_mask));
		memcpy(out + 16u, &vv->max_val, sizeof(vv->max_val));
	} else if (api_type == 2u) {
		u32 bits = (u32)vv->min_or_mask;

		memcpy(out + 8u, &bits, sizeof(bits));
	}
}

static long nv_rs_modeset_get_dpy_attribute_valid_values(struct nv_rs_modeset_file *f,
							 const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[4] = { 0, 0, 0, 0 }; /* dev, disp, dpyId, attr */
	struct nv_rs_nvkms_attr_valid_values vv;
	u8 reply[24];
	int rc;

	if (!p->address || p->size != 40u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_get_dpy_attribute_valid_values(p->address, p->size,
								 req[0], req[1], req[2]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_find_conn_type(f, req[0], req[1], req[2], NULL, NULL))
		return -EINVAL;
	memset(&vv, 0, sizeof(vv));
	rc = nv_rs_nvkms_dpy_attr_valid(req[3], &vv);
	if (rc)
		return rc;
	nv_rs_modeset_encode_attr_valid_values(&vv, reply);
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 16u, reply, sizeof(reply)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_set_disp_attribute(struct nv_rs_modeset_file *f,
					     const struct nv_rs_kms_ioctl_params *p)
{
	struct {
		u32 device_handle;
		u32 disp_handle;
		u32 attr;
		u32 pad;
		s64 value;
	} req;
	u32 rm_dev_id = 0;
	u32 zero = 0;
	int rc;

	if (!p->address || p->size != 32u)
		return -EINVAL;
	if (copy_from_user(&req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_set_disp_attribute(p->address, p->size, req.device_handle,
						     req.disp_handle);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp(f, req.device_handle, req.disp_handle))
		return -EINVAL;
	if (!nv_rs_modeset_get_device_info(f, req.device_handle, &rm_dev_id, NULL, NULL, NULL))
		return -EINVAL;
	{
		struct nv_rs_nvkms_attr_valid_values vv;

		memset(&vv, 0, sizeof(vv));
		rc = nv_rs_nvkms_disp_attr_valid(req.attr, &vv);
		if (rc)
			return rc;
		if (!(vv.flags & 2u))
			return -EPERM;
		if (req.value < vv.min_or_mask || req.value > vv.max_val)
			return -EINVAL;
	}
	mutex_lock(&nv_rs_modeset_owner_lock);
	rc = nv_rs_nvkms_disp_attr_set(rm_dev_id, req.disp_handle, req.attr, req.value);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		return rc == -EOPNOTSUPP ? -ENODEV : rc;
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 24u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_get_disp_attribute(struct nv_rs_modeset_file *f,
					     const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[3] = { 0, 0, 0 }; /* dev, disp, attr */
	u32 rm_dev_id = 0;
	s64 val = 0;
	int rc;

	if (!p->address || p->size != 24u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_get_disp_attribute(p->address, p->size, req[0], req[1]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp(f, req[0], req[1]))
		return -EINVAL;
	if (!nv_rs_modeset_get_device_info(f, req[0], &rm_dev_id, NULL, NULL, NULL))
		return -EINVAL;

	mutex_lock(&nv_rs_modeset_owner_lock);
	rc = nv_rs_nvkms_disp_attr_get(rm_dev_id, req[1], req[2], &val);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		return rc;
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 16u, &val, sizeof(val)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_get_disp_attribute_valid_values(struct nv_rs_modeset_file *f,
							  const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[3] = { 0, 0, 0 }; /* dev, disp, attr */
	struct nv_rs_nvkms_attr_valid_values vv;
	u8 reply[24];
	int rc;

	if (!p->address || p->size != 40u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_get_disp_attribute_valid_values(p->address, p->size,
								  req[0], req[1]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp(f, req[0], req[1]))
		return -EINVAL;
	memset(&vv, 0, sizeof(vv));
	rc = nv_rs_nvkms_disp_attr_valid(req[2], &vv);
	if (rc)
		return rc;
	nv_rs_modeset_encode_attr_valid_values(&vv, reply);
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 16u, reply, sizeof(reply)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_set_framelock_attribute(const struct nv_rs_kms_ioctl_params *p)
{
	u32 fl_handle = 0;
	int rc;

	if (!p->address || p->size != 24u)
		return -EINVAL;
	if (copy_from_user(&fl_handle, (const void __user *)(uintptr_t)p->address, sizeof(fl_handle)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_set_framelock_attribute(p->address, p->size, fl_handle);
	if (rc)
		return rc;
	/* No Quadro Sync / framelock boards attached (numFrameLocks == 0). */
	return -EINVAL;
}

static long nv_rs_modeset_get_framelock_attribute(const struct nv_rs_kms_ioctl_params *p)
{
	u32 fl_handle = 0;
	int rc;

	if (!p->address || p->size != 16u)
		return -EINVAL;
	if (copy_from_user(&fl_handle, (const void __user *)(uintptr_t)p->address, sizeof(fl_handle)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_get_framelock_attribute(p->address, p->size, fl_handle);
	if (rc)
		return rc;
	/* No Quadro Sync / framelock boards attached (numFrameLocks == 0). */
	return -EINVAL;
}

static long nv_rs_modeset_get_framelock_attribute_valid_values(
	const struct nv_rs_kms_ioctl_params *p)
{
	u32 fl_handle = 0;
	int rc;

	if (!p->address || p->size != 32u)
		return -EINVAL;
	if (copy_from_user(&fl_handle, (const void __user *)(uintptr_t)p->address, sizeof(fl_handle)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_get_framelock_attr_valid_values(p->address, p->size, fl_handle);
	if (rc)
		return rc;
	/* No Quadro Sync / framelock boards attached (numFrameLocks == 0). */
	return -EINVAL;
}

static long nv_rs_modeset_get_3dvision_dongle_param_bytes(struct nv_rs_modeset_file *f,
							  const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[3] = { 0, 0, 0 }; /* dev, disp, dpyId */
	int rc;

	if (!p->address || p->size != 32u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_get_3dvision_dongle_param_bytes(p->address, p->size,
								  req[0], req[1]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp(f, req[0], req[1]))
		return -EINVAL;
	return -ENODEV;
}

static long nv_rs_modeset_set_3dvision_aegis_params(struct nv_rs_modeset_file *f,
						    const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[3] = { 0, 0, 0 };
	int rc;

	if (!p->address || p->size != 24u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_set_3dvision_aegis_params(p->address, p->size, req[0], req[1]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp(f, req[0], req[1]))
		return -EINVAL;
	return -ENODEV;
}

static long nv_rs_modeset_set_layer_position(struct nv_rs_modeset_file *f,
					     const struct nv_rs_kms_ioctl_params *p)
{
	/* Exact 580.178.04 NvKmsSetLayerPositionRequest (1192 B + 4 B reply = 1196 B):
	 * +0x00 u32 deviceHandle
	 * +0x04 u32 requestedDispsBitMask
	 * +0x08 disp[8] (each 148 B: +0x00 requestedHeadsBitMask,
	 *        +0x04 head[4] (each 36 B: s16 layerPosition[8][2] + u32 requestedLayerBitMask)). */
	u8 *buf;
	u32 dev_handle = 0, disps_mask = 0;
	u32 num_disps = 0, num_heads = 0;
	struct nv_rs_kms_device *kms_dev = NULL;
	u32 d, h;
	u32 zero = 0;
	int rc;

	if (!p->address || p->size != 1196u)
		return -EINVAL;
	buf = kzalloc(1192u, GFP_KERNEL);
	if (!buf)
		return -ENOMEM;
	if (copy_from_user(buf, (const void __user *)(uintptr_t)p->address, 1192u)) {
		kfree(buf);
		return -EFAULT;
	}
	memcpy(&dev_handle, buf + 0u, 4u);
	memcpy(&disps_mask, buf + 4u, 4u);
	rc = nv_rs_nvkms_validate_set_layer_position(p->address, p->size, dev_handle,
						     disps_mask, 0u);
	if (rc) {
		kfree(buf);
		return rc;
	}
	if (!nv_rs_modeset_get_device_info(f, dev_handle, NULL, &num_disps, &num_heads,
					   &kms_dev) ||
	    !kms_dev) {
		kfree(buf);
		return -EINVAL;
	}
	/* Validate all selected disps, heads, and layers before any hardware write. */
	if (disps_mask == 0 || (disps_mask & ~((1u << num_disps) - 1u)) != 0 ||
	    num_disps > 8u || num_heads > NV_RS_KMS_MAX_HEADS) {
		kms_close_device(kms_dev);
		kfree(buf);
		return -EINVAL;
	}
	for (d = 0; d < num_disps; d++) {
		u32 hmask = 0;
		const u8 *disp_p;

		if (!(disps_mask & BIT(d)))
			continue;
		disp_p = buf + 8u + d * 148u;
		memcpy(&hmask, disp_p, 4u);
		if ((hmask & ~((1u << num_heads) - 1u)) != 0) {
			kms_close_device(kms_dev);
			kfree(buf);
			return -EINVAL;
		}
		for (h = 0; h < num_heads; h++) {
			u32 lmask = 0;

			if (!(hmask & BIT(h)))
				continue;
			memcpy(&lmask, disp_p + 4u + h * 36u + 32u, 4u);
			/* Only primary layer 0 has an allocated Window channel per head. */
			if ((lmask & ~1u) != 0) {
				kms_close_device(kms_dev);
				kfree(buf);
				return -EINVAL;
			}
		}
	}
	mutex_lock(&nv_rs_kms_lock);
	if (!kms_dev->disp_bar0 || !kms_dev->hw_channels_ready) {
		mutex_unlock(&nv_rs_kms_lock);
		kms_close_device(kms_dev);
		kfree(buf);
		return -ENODEV;
	}
	/* Verify every targeted head has an allocated Window channel before any write. */
	for (d = 0; d < num_disps; d++) {
		u32 hmask = 0;
		const u8 *disp_p;

		if (!(disps_mask & BIT(d)))
			continue;
		disp_p = buf + 8u + d * 148u;
		memcpy(&hmask, disp_p, 4u);
		for (h = 0; h < num_heads; h++) {
			u32 lmask = 0;

			if (!(hmask & BIT(h)))
				continue;
			memcpy(&lmask, disp_p + 4u + h * 36u + 32u, 4u);
			if ((lmask & 1u) && !kms_dev->win_ready[h]) {
				mutex_unlock(&nv_rs_kms_lock);
				kms_close_device(kms_dev);
				kfree(buf);
				return -ENODEV;
			}
		}
	}
	for (d = 0; d < num_disps; d++) {
		u32 hmask = 0;
		const u8 *disp_p;

		if (!(disps_mask & BIT(d)))
			continue;
		disp_p = buf + 8u + d * 148u;
		memcpy(&hmask, disp_p, 4u);
		for (h = 0; h < num_heads; h++) {
			u32 lmask = 0;
			const u8 *head_p;

			if (!(hmask & BIT(h)))
				continue;
			head_p = disp_p + 4u + h * 36u;
			memcpy(&lmask, head_p + 32u, 4u);
			if (lmask & 1u) {
				s16 lx = 0, ly = 0;
				void __iomem *win_imm;
				u32 pos;

				memcpy(&lx, head_p, 2u);
				memcpy(&ly, head_p + 2u, 2u);
				win_imm = kms_dev->disp_bar0 + 0x38000U +
					  h * NV_UDISP_CHANNEL_STRIDE;
				pos = (((u32)(s32)ly & 0xffffU) << 16) |
				      ((u32)(s32)lx & 0xffffU);
				writel(pos, win_imm + 0x208U);
				writel(0U, win_imm + 0x200U);
				kms_dev->heads[h].layer_x = lx;
				kms_dev->heads[h].layer_y = ly;
			}
		}
	}
	mutex_unlock(&nv_rs_kms_lock);
	kms_close_device(kms_dev);
	kfree(buf);
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 1192u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_register_deferred_request_fifo(struct nv_rs_modeset_file *f,
							 const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[2] = { 0, 0 }; /* deviceHandle, surfaceHandle */
	u32 fifo_handle = 0;
	int rc;

	if (!p->address || p->size != 12u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_register_deferred_request_fifo(p->address, p->size,
								 req[0], req[1]);
	if (rc)
		return rc;
	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	if (!nv_rs_modeset_find_device_locked(f, req[0])) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EINVAL;
	}
	if (!nv_rs_nvkms_surface_exists((u64)(uintptr_t)f, req[0], req[1])) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EINVAL;
	}
	rc = nv_rs_nvkms_fifo_register((u64)(uintptr_t)f, req[0], req[1], &fifo_handle);
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		return rc;
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 8u, &fifo_handle,
			 sizeof(fifo_handle))) {
		mutex_lock(&nv_rs_modeset_owner_lock);
		(void)nv_rs_nvkms_fifo_unregister((u64)(uintptr_t)f, req[0], fifo_handle);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EFAULT;
	}
	return 0;
}

static long nv_rs_modeset_unregister_deferred_request_fifo(struct nv_rs_modeset_file *f,
							   const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[2] = { 0, 0 }; /* deviceHandle, fifoHandle */
	u32 zero = 0;
	int rc;

	if (!p->address || p->size != 12u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_unregister_deferred_request_fifo(p->address, p->size,
								   req[0], req[1]);
	if (rc)
		return rc;
	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	if (!nv_rs_modeset_find_device_locked(f, req[0])) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EINVAL;
	}
	rc = nv_rs_nvkms_fifo_unregister((u64)(uintptr_t)f, req[0], req[1]);
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		return rc;
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 8u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_grant_swap_group(struct nv_rs_modeset_file *f,
					   const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[3] = { 0, 0, 0 }; /* deviceHandle, swapGroupHandle, fd */
	u32 zero = 0;
	struct file *filp;
	struct nv_rs_modeset_file *grant_f;
	int rc;

	if (!p->address || p->size != 16u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_grant_swap_group(p->address, p->size,
						   req[0], req[1], (s32)req[2]);
	if (rc)
		return rc;
	filp = fget((s32)req[2]);
	if (!filp)
		return -EBADF;
	if (filp->f_op != &nv_rs_modeset_fops || !filp->private_data) {
		fput(filp);
		return -EINVAL;
	}
	grant_f = filp->private_data;
	if (atomic_cmpxchg(&grant_f->fd_role, NV_RS_FD_ROLE_FRESH, NV_RS_FD_ROLE_RESERVING) !=
	    NV_RS_FD_ROLE_FRESH) {
		fput(filp);
		return -EINVAL;
	}

	/* Write the 4-byte zero reply BEFORE publishing the swap-group grant so a reply
	 * fault leaves zero grant published and restores grant_f to NV_RS_FD_ROLE_FRESH. */
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 12u, &zero, sizeof(zero))) {
		atomic_set(&grant_f->fd_role, NV_RS_FD_ROLE_FRESH);
		fput(filp);
		return -EFAULT;
	}

	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	if (!nv_rs_modeset_find_device_locked(f, req[0])) {
		rc = -EINVAL;
	} else {
		rc = nv_rs_nvkms_sg_grant((u64)(uintptr_t)f, req[0], req[1],
					  (u64)(uintptr_t)grant_f);
	}
	if (rc == 0)
		atomic_set(&grant_f->fd_role, NV_RS_FD_ROLE_GRANT_SG);
	else
		atomic_set(&grant_f->fd_role, NV_RS_FD_ROLE_FRESH);
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	fput(filp);
	return rc;
}

static long nv_rs_modeset_acquire_swap_group(struct nv_rs_modeset_file *f,
					     const struct nv_rs_kms_ioctl_params *p)
{
	s32 grant_fd = -1;
	struct file *filp;
	struct nv_rs_modeset_file *grant_f;
	u32 rm_device_id = 0;
	u64 pending_token = 0;
	u32 reply[2] = { 0, 0 }; /* deviceHandle, swapGroupHandle */
	u32 i;
	int rc;

	if (!p->address || p->size != 12u)
		return -EINVAL;
	if (copy_from_user(&grant_fd, (const void __user *)(uintptr_t)p->address,
			   sizeof(grant_fd)))
		return -EFAULT;
	if (grant_fd < 0)
		return -EBADF;
	filp = fget(grant_fd);
	if (!filp)
		return -EBADF;
	if (filp->f_op != &nv_rs_modeset_fops || !filp->private_data) {
		fput(filp);
		return -EINVAL;
	}
	grant_f = filp->private_data;
	if (atomic_read(&grant_f->fd_role) != NV_RS_FD_ROLE_GRANT_SG) {
		fput(filp);
		return -EINVAL;
	}

	mutex_lock(&nv_rs_modeset_owner_lock);
	rc = nv_rs_nvkms_sg_grant_rm_dev((u64)(uintptr_t)grant_f, &rm_device_id);
	if (rc) {
		mutex_unlock(&nv_rs_modeset_owner_lock);
		fput(filp);
		return rc;
	}
	mutex_lock(&f->lock);
	for (i = 0; i < NV_RS_KMS_MAX_DEVICES_PER_FILE; i++) {
		if (f->devices[i].in_use && f->devices[i].rm_device_id == rm_device_id) {
			reply[0] = f->devices[i].handle;
			break;
		}
	}
	if (reply[0] == 0) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		fput(filp);
		return -EINVAL;
	}
	rc = nv_rs_nvkms_validate_acquire_swap_group(p->address, p->size, reply[0], grant_fd);
	if (rc == 0) {
		rc = nv_rs_nvkms_sg_acquire((u64)(uintptr_t)f, reply[0], rm_device_id,
					    (u64)(uintptr_t)grant_f, &reply[1], &pending_token);
	}
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc) {
		fput(filp);
		return rc;
	}

	/* Keep filp reference alive until commit/rollback finishes so grant_f's address
	 * cannot be freed and reused before the terminal state transition completes. */
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 4u, reply, sizeof(reply))) {
		mutex_lock(&nv_rs_modeset_owner_lock);
		nv_rs_nvkms_sg_rollback((u64)(uintptr_t)grant_f, (u64)(uintptr_t)f,
					reply[0], reply[1], pending_token);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		fput(filp);
		return -EFAULT;
	}
	mutex_lock(&nv_rs_modeset_owner_lock);
	nv_rs_nvkms_sg_commit((u64)(uintptr_t)grant_f, pending_token);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	fput(filp);
	return 0;
}

static long nv_rs_modeset_release_swap_group(struct nv_rs_modeset_file *f,
					     const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[2] = { 0, 0 }; /* deviceHandle, swapGroupHandle */
	u32 zero = 0;
	int rc;

	if (!p->address || p->size != 12u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_release_swap_group(p->address, p->size, req[0], req[1]);
	if (rc)
		return rc;
	mutex_lock(&nv_rs_modeset_owner_lock);
	mutex_lock(&f->lock);
	if (!nv_rs_modeset_find_device_locked(f, req[0])) {
		mutex_unlock(&f->lock);
		mutex_unlock(&nv_rs_modeset_owner_lock);
		return -EINVAL;
	}
	rc = nv_rs_nvkms_sg_release((u64)(uintptr_t)f, req[0], req[1]);
	mutex_unlock(&f->lock);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		return rc;
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 8u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_switch_mux(struct nv_rs_modeset_file *f,
				     const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[4] = { 0, 0, 0, 0 }; /* dev, disp, dpyId, targetState */
	int rc;

	if (!p->address || p->size != 24u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_switch_mux(p->address, p->size, req[0], req[1]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp(f, req[0], req[1]))
		return -EINVAL;
	/* No ACPI Optimus display MUX present on discrete PCIe GPUs. */
	return -ENODEV;
}

static long nv_rs_modeset_get_mux_state(struct nv_rs_modeset_file *f,
					const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[3] = { 0, 0, 0 }; /* dev, disp, dpyId */
	u32 state = 2; /* NV_KMS_MUX_STATE_DISCRETE */
	int rc;

	if (!p->address || p->size != 16u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_get_mux_state(p->address, p->size, req[0], req[1]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp(f, req[0], req[1]))
		return -EINVAL;
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 12u, &state, sizeof(state)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_set_fliplock_group(struct nv_rs_modeset_file *f,
					     const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[4] = { 0, 0, 0, 0 }; /* dev, disp, head, groupId */
	u32 rm_dev_id = 0;
	u32 zero = 0;
	int rc;

	if (!p->address || p->size != 20u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_set_fliplock_group(p->address, p->size, req[0], req[1], req[2]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp_head(f, req[0], req[1], req[2]))
		return -EINVAL;
	if (!nv_rs_modeset_get_device_info(f, req[0], &rm_dev_id, NULL, NULL, NULL))
		return -EINVAL;
	mutex_lock(&nv_rs_modeset_owner_lock);
	rc = nv_rs_nvkms_fliplock_set(rm_dev_id, req[2], req[3]);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		return rc;
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 16u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_enable_vblank_sem_control(struct nv_rs_modeset_file *f,
						    const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[3] = { 0, 0, 0 };
	int rc;

	if (!p->address || p->size != 328u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_enable_vblank_sem_control(p->address, p->size,
							    req[0], req[1], req[2]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp(f, req[0], req[1]))
		return -EINVAL;
	return -ENODEV;
}

static long nv_rs_modeset_disable_vblank_sem_control(struct nv_rs_modeset_file *f,
						     const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[4] = { 0, 0, 0, 0 };
	int rc;

	if (!p->address || p->size != 32u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_disable_vblank_sem_control(p->address, p->size,
							     req[0], req[1], req[2]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp(f, req[0], req[1]))
		return -EINVAL;
	return -ENODEV;
}

static long nv_rs_modeset_accel_vblank_sem_controls(struct nv_rs_modeset_file *f,
						    const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[3] = { 0, 0, 0 };
	int rc;

	if (!p->address || p->size != 16u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_accel_vblank_sem_controls(p->address, p->size, req[0], req[1]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_has_disp(f, req[0], req[1]))
		return -EINVAL;
	return -ENODEV;
}

static long nv_rs_modeset_580_cmd_63(struct nv_rs_modeset_file *f,
				     const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[3] = { 0, 0, 0 };
	u32 zero = 0;
	int rc;

	if (!p->address || p->size != 16u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_580_cmd_63(p->address, p->size, req[0]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_get_device_info(f, req[0], NULL, NULL, NULL, NULL))
		return -EINVAL;
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 12u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_580_cmd_64(struct nv_rs_modeset_file *f,
				     const struct nv_rs_kms_ioctl_params *p)
{
	u32 req[2] = { 0, 0 }; /* dev, index (0..=255) */
	u32 rm_dev_id = 0;
	u32 zero = 0;
	int rc;

	if (!p->address || p->size != 12u)
		return -EINVAL;
	if (copy_from_user(req, (const void __user *)(uintptr_t)p->address, sizeof(req)))
		return -EFAULT;
	rc = nv_rs_nvkms_validate_580_cmd_64(p->address, p->size, req[0]);
	if (rc)
		return rc;
	if (!nv_rs_modeset_get_device_info(f, req[0], &rm_dev_id, NULL, NULL, NULL))
		return -EINVAL;
	mutex_lock(&nv_rs_modeset_owner_lock);
	rc = nv_rs_nvkms_cmd64_mark(rm_dev_id, req[1]);
	mutex_unlock(&nv_rs_modeset_owner_lock);
	if (rc)
		return rc;
	if (copy_to_user((u8 __user *)(uintptr_t)p->address + 8u, &zero, sizeof(zero)))
		return -EFAULT;
	return 0;
}

static long nv_rs_modeset_headless_disp_cmd(struct nv_rs_modeset_file *f,
					    const struct nv_rs_kms_ioctl_params *p)
{
	u32 expected;
	u32 device_handle = 0;

	expected = nv_rs_nvkms_param_size_580(p->cmd);
	if (expected == 0 || !p->address || p->size != expected)
		return -EINVAL;
	if (copy_from_user(&device_handle, (const void __user *)(uintptr_t)p->address,
			   sizeof(device_handle)))
		return -EFAULT;
	mutex_lock(&f->lock);
	if (!nv_rs_modeset_find_device_locked(f, device_handle)) {
		mutex_unlock(&f->lock);
		return -EINVAL;
	}
	mutex_unlock(&f->lock);
	return -EINVAL;
}

static long nv_rs_modeset_ioctl(struct file *file, unsigned int cmd,
				unsigned long arg)
{
	struct nv_rs_modeset_file *f = file->private_data;
	struct nv_rs_kms_ioctl_params p;
	int role;

	if (!f)
		return -EINVAL;
	role = atomic_cmpxchg(&f->fd_role, NV_RS_FD_ROLE_FRESH, NV_RS_FD_ROLE_CLIENT);
	if (role == NV_RS_FD_ROLE_RESERVING || role == NV_RS_FD_ROLE_GRANT ||
	    role == NV_RS_FD_ROLE_GRANT_PERM || role == NV_RS_FD_ROLE_GRANT_SG)
		return -EINVAL;
	if (cmd != NV_RS_KMS_IOCTL_IOWR)
		return -ENOTTY;
	if (copy_from_user(&p, (void __user *)arg, sizeof(p)))
		return -EFAULT;

	pr_debug("nvidia_rs_modeset: nvkms ioctl cmd=%u size=%u\n", p.cmd, p.size);
	switch (p.cmd) {
	case NV_RS_KMS_CMD_ALLOC_DEVICE:
		return nv_rs_modeset_alloc_device(f, &p);
	case NV_RS_KMS_CMD_FREE_DEVICE:
		return nv_rs_modeset_free_device(f, &p);
	case NV_RS_KMS_CMD_QUERY_DISP:
		return nv_rs_modeset_query_disp(f, &p);
	case NV_RS_KMS_CMD_QUERY_CONNECTOR_STATIC_DATA:
		return nv_rs_modeset_query_connector_static_data(f, &p);
	case NV_RS_KMS_CMD_QUERY_CONNECTOR_DYNAMIC_DATA:
		return nv_rs_modeset_query_connector_dynamic_data(f, &p);
	case NV_RS_KMS_CMD_QUERY_DPY_STATIC_DATA:
		return nv_rs_modeset_query_dpy_static_data(f, &p);
	case NV_RS_KMS_CMD_QUERY_DPY_DYNAMIC_DATA:
		return nv_rs_modeset_query_dpy_dynamic_data(f, &p);
	case NV_RS_KMS_CMD_VALIDATE_MODE_INDEX:
		return nv_rs_modeset_validate_mode_index(f, &p);
	case NV_RS_KMS_CMD_VALIDATE_MODE:
		return nv_rs_modeset_validate_mode(f, &p);
	case NV_RS_KMS_CMD_SET_MODE:
		return nv_rs_modeset_set_mode(f, &p);
	case NV_RS_KMS_CMD_SET_CURSOR_IMAGE:
		return nv_rs_modeset_set_cursor_image(f, &p);
	case NV_RS_KMS_CMD_MOVE_CURSOR:
		return nv_rs_modeset_move_cursor(f, &p);
	case NV_RS_KMS_CMD_SET_LUT:
		return nv_rs_modeset_set_lut(f, &p);
	case NV_RS_KMS_CMD_CHECK_LUT_NOTIFIER:
		return nv_rs_modeset_check_lut_notifier(f, &p);
	case NV_RS_KMS_CMD_IDLE_BASE_CHANNEL:
		return nv_rs_modeset_idle_base_channel(f, &p);
	case NV_RS_KMS_CMD_FLIP:
		return nv_rs_modeset_flip(f, &p);
	case NV_RS_KMS_CMD_DECLARE_DYNAMIC_DPY_INTEREST:
		return nv_rs_modeset_declare_dynamic_dpy_interest(f, &p);
	case NV_RS_KMS_CMD_REGISTER_SURFACE:
		return nv_rs_modeset_register_surface(f, &p);
	case NV_RS_KMS_CMD_UNREGISTER_SURFACE:
		return nv_rs_modeset_unregister_surface(f, &p);
	case NV_RS_KMS_CMD_GRANT_SURFACE:
		return nv_rs_modeset_grant_surface(f, &p);
	case NV_RS_KMS_CMD_ACQUIRE_SURFACE:
		return nv_rs_modeset_acquire_surface(f, &p);
	case NV_RS_KMS_CMD_RELEASE_SURFACE:
		return nv_rs_modeset_release_surface(f, &p);
	case NV_RS_KMS_CMD_SET_DPY_ATTRIBUTE:
		return nv_rs_modeset_set_dpy_attribute(f, &p);
	case NV_RS_KMS_CMD_GET_DPY_ATTRIBUTE:
		return nv_rs_modeset_get_dpy_attribute(f, &p);
	case NV_RS_KMS_CMD_GET_DPY_ATTRIBUTE_VALID_VALUES:
		return nv_rs_modeset_get_dpy_attribute_valid_values(f, &p);
	case NV_RS_KMS_CMD_SET_DISP_ATTRIBUTE:
		return nv_rs_modeset_set_disp_attribute(f, &p);
	case NV_RS_KMS_CMD_GET_DISP_ATTRIBUTE:
		return nv_rs_modeset_get_disp_attribute(f, &p);
	case NV_RS_KMS_CMD_GET_DISP_ATTRIBUTE_VALID_VALUES:
		return nv_rs_modeset_get_disp_attribute_valid_values(f, &p);
	case NV_RS_KMS_CMD_QUERY_FRAMELOCK:
		return nv_rs_modeset_query_framelock(&p);
	case NV_RS_KMS_CMD_SET_FRAMELOCK_ATTRIBUTE:
		return nv_rs_modeset_set_framelock_attribute(&p);
	case NV_RS_KMS_CMD_GET_FRAMELOCK_ATTRIBUTE:
		return nv_rs_modeset_get_framelock_attribute(&p);
	case NV_RS_KMS_CMD_GET_FRAMELOCK_ATTRIBUTE_VALID_VALUES:
		return nv_rs_modeset_get_framelock_attribute_valid_values(&p);
	case NV_RS_KMS_CMD_GET_NEXT_EVENT:
		return nv_rs_modeset_get_next_event(f, &p);
	case NV_RS_KMS_CMD_DECLARE_EVENT_INTEREST:
		return nv_rs_modeset_declare_event_interest(f, &p);
	case NV_RS_KMS_CMD_CLEAR_UNICAST_EVENT:
		return nv_rs_modeset_clear_unicast_event(&p);
	case NV_RS_KMS_CMD_GET_3DVISION_DONGLE_PARAM_BYTES:
		return nv_rs_modeset_get_3dvision_dongle_param_bytes(f, &p);
	case NV_RS_KMS_CMD_SET_3DVISION_AEGIS_PARAMS:
		return nv_rs_modeset_set_3dvision_aegis_params(f, &p);
	case NV_RS_KMS_CMD_SET_LAYER_POSITION:
		return nv_rs_modeset_set_layer_position(f, &p);
	case NV_RS_KMS_CMD_FRAMEBUFFER_CONSOLE_DISABLED:
		return nv_rs_modeset_fbcon_disabled(f, &p);
	case NV_RS_KMS_CMD_GRAB_OWNERSHIP:
		return nv_rs_modeset_ownership(f, &p, true);
	case NV_RS_KMS_CMD_RELEASE_OWNERSHIP:
		return nv_rs_modeset_ownership(f, &p, false);
	case NV_RS_KMS_CMD_GRANT_PERMISSIONS:
		return nv_rs_modeset_grant_permissions(f, &p);
	case NV_RS_KMS_CMD_ACQUIRE_PERMISSIONS:
		return nv_rs_modeset_acquire_permissions(f, &p);
	case NV_RS_KMS_CMD_REVOKE_PERMISSIONS:
		return nv_rs_modeset_revoke_permissions(f, &p);
	case NV_RS_KMS_CMD_QUERY_DPY_CRC32:
		return nv_rs_modeset_query_dpy_crc32(f, &p);
	case NV_RS_KMS_CMD_REGISTER_DEFERRED_REQUEST_FIFO:
		return nv_rs_modeset_register_deferred_request_fifo(f, &p);
	case NV_RS_KMS_CMD_UNREGISTER_DEFERRED_REQUEST_FIFO:
		return nv_rs_modeset_unregister_deferred_request_fifo(f, &p);
	case NV_RS_KMS_CMD_ALLOC_SWAP_GROUP:
		return nv_rs_modeset_alloc_swap_group(f, &p);
	case NV_RS_KMS_CMD_FREE_SWAP_GROUP:
		return nv_rs_modeset_free_swap_group(f, &p);
	case NV_RS_KMS_CMD_JOIN_SWAP_GROUP:
		return nv_rs_modeset_join_swap_group(f, &p);
	case NV_RS_KMS_CMD_LEAVE_SWAP_GROUP:
		return nv_rs_modeset_leave_swap_group(f, &p);
	case NV_RS_KMS_CMD_SET_SWAP_GROUP_CLIP_LIST:
		return nv_rs_modeset_set_swap_group_clip_list(f, &p);
	case NV_RS_KMS_CMD_GRANT_SWAP_GROUP:
		return nv_rs_modeset_grant_swap_group(f, &p);
	case NV_RS_KMS_CMD_ACQUIRE_SWAP_GROUP:
		return nv_rs_modeset_acquire_swap_group(f, &p);
	case NV_RS_KMS_CMD_RELEASE_SWAP_GROUP:
		return nv_rs_modeset_release_swap_group(f, &p);
	case NV_RS_KMS_CMD_SWITCH_MUX:
		return nv_rs_modeset_switch_mux(f, &p);
	case NV_RS_KMS_CMD_GET_MUX_STATE:
		return nv_rs_modeset_get_mux_state(f, &p);
	case NV_RS_KMS_CMD_ENABLE_VBLANK_SYNC_OBJECT:
		return nv_rs_modeset_enable_vblank_sync_object(f, &p);
	case NV_RS_KMS_CMD_DISABLE_VBLANK_SYNC_OBJECT:
		return nv_rs_modeset_disable_vblank_sync_object(f, &p);
	case NV_RS_KMS_CMD_NOTIFY_VBLANK:
		return nv_rs_modeset_notify_vblank(f, &p);
	case NV_RS_KMS_CMD_SET_FLIPLOCK_GROUP:
		return nv_rs_modeset_set_fliplock_group(f, &p);
	case NV_RS_KMS_CMD_ENABLE_VBLANK_SEM_CONTROL:
		return nv_rs_modeset_enable_vblank_sem_control(f, &p);
	case NV_RS_KMS_CMD_DISABLE_VBLANK_SEM_CONTROL:
		return nv_rs_modeset_disable_vblank_sem_control(f, &p);
	case NV_RS_KMS_CMD_ACCEL_VBLANK_SEM_CONTROLS:
		return nv_rs_modeset_accel_vblank_sem_controls(f, &p);
	case NV_RS_KMS_CMD_580_CMD_63:
		return nv_rs_modeset_580_cmd_63(f, &p);
	case NV_RS_KMS_CMD_580_CMD_64:
		return nv_rs_modeset_580_cmd_64(f, &p);
	default:
		return nv_rs_modeset_headless_disp_cmd(f, &p);
	}
}

static __poll_t nv_rs_modeset_poll(struct file *file, poll_table *wait)
{
	struct nv_rs_modeset_file *f = file->private_data;
	__poll_t mask = 0;

	if (!f)
		return EPOLLERR;
	poll_wait(file, &f->event_wq, wait);
	mutex_lock(&f->lock);
	if (f->ev_head != f->ev_tail || f->unicast_event_pending)
		mask = EPOLLIN | EPOLLRDNORM;
	mutex_unlock(&f->lock);
	return mask;
}

static const struct file_operations nv_rs_modeset_fops = {
	.owner          = THIS_MODULE,
	.open           = nv_rs_modeset_open,
	.release        = nv_rs_modeset_release,
	.poll           = nv_rs_modeset_poll,
	.unlocked_ioctl = nv_rs_modeset_ioctl,
#ifdef CONFIG_COMPAT
	.compat_ioctl   = compat_ptr_ioctl,
#endif
};

static struct miscdevice nv_rs_modeset_misc = {
	.minor = MISC_DYNAMIC_MINOR,
	.name  = "nvidia-rs-modeset",
	.fops  = &nv_rs_modeset_fops,
	.mode  = 0666,
};

static struct miscdevice nv_rs_modeset_compat_misc = {
	.minor = MISC_DYNAMIC_MINOR,
	.name  = "nvidia-modeset",
	.fops  = &nv_rs_modeset_fops,
	.mode  = 0666,
};

static bool nv_rs_modeset_compat_registered;

struct nv_rs_modeset_rm_ops_layout {
	unsigned long version_string;
	u8 system_info[8];
	unsigned long alloc_stack;
	unsigned long free_stack;
	unsigned long enumerate_gpus;
	unsigned long open_gpu;
	unsigned long close_gpu;
	unsigned long op;
	unsigned long set_callbacks;
};

static const char nv_rs_modeset_version[] = "580.178.04";
static struct nv_rs_modeset_rm_ops_layout nv_rs_rm_ops;

/* Revokes BAR1 KMS/DRM mappings on `gpu_id`. When `include_static` is false (suspend
 * and runtime teardown), only dynamic BAR1 mappings (`bar1_cookie != 0`) are revoked so
 * surviving static BAR1 allocations remain usable after resume. When `include_static` is
 * true (permanent PCI removal), static BAR1 mappings are also revoked and drained (#1525). */
static void kms_revoke_bar1(u32 gpu_id, bool include_static)
{
	for (;;) {
		struct nv_rs_kms_device *dev, *target_dev = NULL;
		struct nv_rs_kms_mem_entry *entry, *target_entry = NULL;

		mutex_lock(&nv_rs_kms_lock);
		list_for_each_entry(dev, &nv_rs_kms_devices, link) {
			if (dev->gpu_id != gpu_id)
				continue;
			dev->bar1_revoke_epoch++;
			list_for_each_entry(entry, &dev->mem_list, link) {
				bool match = include_static
					? (entry->mem.is_vidmem && entry->mem.bar1_phys != 0)
					: (entry->mem.bar1_cookie != 0);

				if (match && !entry->mem.bar1_zap_done) {
					entry->mem.bar1_zap_done = true;
					entry->mem.refcount++;
					dev->refcount++;
					target_dev = dev;
					target_entry = entry;
					break;
				}
			}
			if (target_entry)
				break;
		}
		mutex_unlock(&nv_rs_kms_lock);

		if (!target_entry)
			break;
		kms_zap_mem_bar1_revokers(&target_entry->mem);
		kms_free_memory(target_dev, &target_entry->mem);
		kms_close_device(target_dev);
	}
}

static void kms_revoke_dyn_bar1(u32 gpu_id)
{
	kms_revoke_bar1(gpu_id, false);
}

static int __init nv_rs_modeset_init(void)
{
	int ret;
	u32 ops_st;

	if (virtual_heads < 1 || virtual_heads > NV_RS_KMS_MAX_HEADS) {
		pr_err("nvidia_rs_modeset: virtual_heads must be between 1 and %u\n",
		       NV_RS_KMS_MAX_HEADS);
		return -EINVAL;
	}

	/* Verify RM ops handshake with nvidia_rs.ko & register hotplug/PM callbacks (#466). */
	memset(&nv_rs_rm_ops, 0, sizeof(nv_rs_rm_ops));
	nv_rs_rm_ops.version_string = (unsigned long)nv_rs_modeset_version;
	ops_st = nv_rs_modeset_get_rm_ops(&nv_rs_rm_ops);
	if (ops_st != 0)
		pr_warn("nvidia_rs_modeset: nv_rs_modeset_get_rm_ops returned 0x%x\n", ops_st);
	nv_rs_kms_wq = alloc_workqueue("nv_rs_kms_wq", WQ_HIGHPRI | WQ_UNBOUND, 0);
	if (!nv_rs_kms_wq)
		return -ENOMEM;
	nv_rs_modeset_set_callbacks(&nv_rs_ms_rm_callbacks);
	nv_rs_modeset_register_bar1_revoke(kms_revoke_dyn_bar1);

	ret = misc_register(&nv_rs_modeset_misc);
	if (ret) {
		nv_rs_modeset_register_bar1_revoke(NULL);
		nv_rs_modeset_set_callbacks(NULL);
		destroy_workqueue(nv_rs_kms_wq);
		nv_rs_kms_wq = NULL;
		return ret;
	}
	if (misc_register(&nv_rs_modeset_compat_misc) == 0)
		nv_rs_modeset_compat_registered = true;
	if (modeset_sysfs_compat && nv_rs_modeset_compat_registered &&
	    THIS_MODULE->mkobj.kobj.parent)
		nv_rs_sysfs_nvidia_modeset_linked =
			sysfs_create_link_nowarn(THIS_MODULE->mkobj.kobj.parent,
						 &THIS_MODULE->mkobj.kobj,
						 "nvidia_modeset") == 0;

	pr_info("nvidia_rs_modeset: registered /dev/nvidia-rs-modeset%s (standalone KAPI, virtual_display=%u)\n",
		nv_rs_modeset_compat_registered ? " and /dev/nvidia-modeset" : "",
		virtual_display ? 1u : 0u);
	return 0;
}

static void __exit nv_rs_modeset_exit(void)
{
	nv_rs_modeset_register_bar1_revoke(NULL);
	nv_rs_modeset_set_callbacks(NULL);
	/* Buffers whose client free never confirmed stay parked in the core module: it owns them
	 * after this unload and releases them once the GPU itself is gone. */
	if (nv_rs_sysfs_nvidia_modeset_linked) {
		sysfs_remove_link(THIS_MODULE->mkobj.kobj.parent, "nvidia_modeset");
		nv_rs_sysfs_nvidia_modeset_linked = false;
	}
	kms_retire_retained_sessions(0U, false);
	/* A session whose root free never confirmed still owns buffers the firmware may be writing
	 * through.  Upstream leaves them on this module's list, which the unload then destroys while
	 * their retention slots stay consumed in the core module.  Parking hands them to that module
	 * instead: it outlives this unload, retries the free on the next open of the GPU, and keeps
	 * them allocated when the GPU itself is gone. */
	for (;;) {
		struct nv_rs_kms_retained_session *s;
		int i;

		mutex_lock(&nv_rs_kms_lock);
		if (list_empty(&nv_rs_retained_session_list)) {
			mutex_unlock(&nv_rs_kms_lock);
			break;
		}
		s = list_first_entry(&nv_rs_retained_session_list,
				     struct nv_rs_kms_retained_session, link);
		list_del_init(&s->link);
		mutex_unlock(&nv_rs_kms_lock);
		pr_warn("nvidia_rs_modeset: parking the buffers of retained client 0x%x\n",
			s->h_client);
		if (s->core_pb.os_handle)
			nv_rs_modeset_dma_park(&s->core_pb, s->gpu_id, s->h_client);
		for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
			if (s->crc_notifier_buf[i].os_handle)
				nv_rs_modeset_dma_park(&s->crc_notifier_buf[i],
						       s->gpu_id, s->h_client);
			if (s->win_pb[i].os_handle)
				nv_rs_modeset_dma_park(&s->win_pb[i], s->gpu_id,
						       s->h_client);
		}
		kfree(s);
	}
	if (nv_rs_modeset_compat_registered) {
		misc_deregister(&nv_rs_modeset_compat_misc);
		nv_rs_modeset_compat_registered = false;
	}
	misc_deregister(&nv_rs_modeset_misc);
	if (nv_rs_kms_wq) {
		destroy_workqueue(nv_rs_kms_wq);
		nv_rs_kms_wq = NULL;
	}
	pr_info("nvidia_rs_modeset: unloaded\n");
}

module_init(nv_rs_modeset_init);
module_exit(nv_rs_modeset_exit);
MODULE_LICENSE("Dual MIT/GPL");
MODULE_DESCRIPTION("nvdriver standalone modeset & KAPI module (/dev/nvidia-rs-modeset)");
#if defined(NV_RS_HAVE_MODULE_IMPORT_NS_STR) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 13, 0)
MODULE_IMPORT_NS("DMA_BUF");
#elif LINUX_VERSION_CODE >= KERNEL_VERSION(5, 16, 0) || defined(RHEL_RELEASE_CODE)
MODULE_IMPORT_NS(DMA_BUF);
#endif
