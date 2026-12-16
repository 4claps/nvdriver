/* SPDX-License-Identifier: MIT */
/*
 * Clean-room internal KAPI & NVKMS ABI shared between standalone
 * nvidia_rs_modeset.ko and nvidia_rs_drm.ko (matching NVIDIA 580.178.04).
 */
#ifndef _NV_RS_KMS_ABI_H_
#define _NV_RS_KMS_ABI_H_

#include <linux/types.h>
#include <linux/ioctl.h>
#include <linux/list.h>
#include <linux/mutex.h>

struct sg_table;
struct module;

#define NV_RS_KMS_MAX_GPUS        32
#define NV_RS_KMS_MAX_HEADS        4
#define NV_RS_KMS_MAX_CONNECTORS  16
#define NV_RS_KMS_EDID_MAX_BYTES 2048
#define NV_RS_KMS_ALLOC_FORCE_SYSMEM (1U << 31)
#define NV_RS_KMS_ELD_MAX_BYTES    96U

/* Exact 580.178.04 /dev/nvidia-modeset ioctl wrapper (nvkms-ioctl.h). */
struct nv_rs_nvkms_ioctl_params {
	u32 cmd;
	u32 size;
	u64 address __aligned(8);
};

#define NV_RS_NVKMS_IOCTL_MAGIC 'm'
#define NV_RS_NVKMS_IOCTL_CMD   0
#define NV_RS_NVKMS_IOCTL_IOWR \
	_IOWR(NV_RS_NVKMS_IOCTL_MAGIC, NV_RS_NVKMS_IOCTL_CMD, \
	      struct nv_rs_nvkms_ioctl_params)

/* Bitmask for nv_rs_kms_gpu_caps::rm_abi_flags. */
#define NV_RS_KMS_ABI_FLAG_GMC  (1U << 0)

/* Must match Rust #[repr(C)] NvRsKmsGpuCaps in src/nvidia/kernel/modeset_ffi.rs. */
struct nv_rs_kms_gpu_caps {
	u32 gpu_id;
	u32 boot0;
	u32 arch_family;
	u8  display_present;
	u8  is_gsp_rm;
	u8  max_heads;
	u8  max_sors;
	u8  max_windows;
	u8  generic_page_kind;
	u8  page_kind_generation;
	u8  sector_layout;
	u32 disp_class;
	u32 sf_user_class;
	u32 core_channel_class;
	u32 window_channel_class;
	u32 window_imm_channel_class;
	u32 cursor_channel_class;
	u32 rm_abi_flags;
	u64 bar0_phys;
	u64 bar0_size;
	u64 bar1_phys;
	u64 bar1_size;
	void *os_device_ptr;
};

/* Must match nv_gpu_info_t / NvGpuInfo in src/nvidia/src/gpu/display.rs. */
struct nv_rs_modeset_gpu_info {
	u32 gpu_id;
	struct {
		u32 domain;
		u8  bus;
		u8  slot;
		u8  function;
	} pci_info;
	u8  needs_numa_setup;
	void *os_device_ptr;
};

struct nv_rs_modeset_callbacks {
	void (*suspend)(u32 gpu_id);
	void (*resume)(u32 gpu_id);
	void (*remove)(u32 gpu_id);
	void (*probe)(const struct nv_rs_modeset_gpu_info *gpu_info);
};

/* Connector signal/protocol types mapped cleanly to DRM_MODE_CONNECTOR_*. */
enum nv_rs_kms_connector_type {
	NV_RS_KMS_CONN_UNKNOWN = 0,
	NV_RS_KMS_CONN_DP      = 1,
	NV_RS_KMS_CONN_HDMI    = 2,
	NV_RS_KMS_CONN_EDP     = 3,
	NV_RS_KMS_CONN_DVI     = 4,
	NV_RS_KMS_CONN_VGA     = 5,
	NV_RS_KMS_CONN_VIRTUAL = 6,
};

struct nv_rs_kms_connector_info {
	u32 dpy_id;           /* NV0073 display ID bitmask */
	u32 physical_index;   /* RM connector index or U32_MAX if unavailable */
	u32 sor_index;
	u32 possible_heads;   /* Bitmask of heads able to drive this connector */
	u32 type;             /* enum nv_rs_kms_connector_type */
	u8  connected;
	u8  is_dp_mst;
	u8  internal;
	u8  display_type;     /* NV0073_CTRL_SPECIFIC_DISPLAY_TYPE_* */
};

struct nv_rs_kms_mode_timings {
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
};

/* Must match Rust #[repr(C)] NvRsModesetVramAlloc in src/nvidia/kernel/modeset_ffi.rs. */
struct nv_rs_modeset_vram_alloc {
	u64 vram_offset;
	u64 bar1_phys;
	u64 size;
	u64 token;
	u8  pte_kind;
	u8  bar1_mappable;
	u8  pad[6];
};

/* Must match modeset_iface_exports.c nv_rs_modeset_dma_alloc / dma_free. */
struct nv_rs_modeset_dma_buf {
	void *cpu_va;
	u64   dma_addr;
	u64   size;
	void *os_handle;
	/* Set while the buffer holds one of the core module's retention slots.  The slot is taken when
	 * the buffer is created and travels with the descriptor into the parked list, so it goes back
	 * to the pool only once the buffer is really freed: on a clean teardown, or on a later reclaim
	 * after the firmware confirmed the client is gone. */
	bool  retained;
};

/* The free opcode of the kernel RM control node (`NVOS00`): six words, the status of the call left
 * in the last one.  Shared so the core module can re-issue a free for a client whose notifier
 * buffer it holds, without the modeset module being loaded. */
#define NV_RS_RM_OP_FREE 0x00U
struct nv_rs_rm_free_cmd {
	u32 op;
	u32 pad;
	u32 h_root;
	u32 h_parent;
	u32 h_old;
	u32 status;
};

struct nv_rs_kms_bar1_revoker {
	struct list_head link;
	void (*revoke)(struct nv_rs_kms_bar1_revoker *rev);
};

struct nv_rs_kms_memory {
	u64 handle_id;
	u64 size;
	u32 page_count;
	u8  block_linear;
	u8  compressible;
	u8  is_vidmem;
	u8  no_scanout;
	u64 vram_offset;
	u64 vram_token;
	u64 bar1_phys;
	u64 bar1_cookie;
	struct mutex bar1_lock;
	bool bar1_revoked;
	bool bar1_zap_done;
	struct mutex bar1_revoke_lock;
	struct list_head bar1_revokers;
	u32 rm_mem_handle;
	u32 rm_ctxdma_handle;
	u64 sysmem_pin_token;
	struct page **pages;
	void *kmap_addr;
	u32 refcount;
};

struct nv_rs_kms_head_commit {
	u32 head;
	u32 dpy_id;
	u32 connector_type;   /* enum nv_rs_kms_connector_type */
	u32 sor_index;
	u8  enable;
	u8  tearing;
	u8  pad[2];
	struct nv_rs_kms_mode_timings mode;
	struct nv_rs_kms_memory *primary_mem;
	u64 primary_dma_addr; /* Fallback DMA address for foreign DMA-BUF FBs */
	u32 fb_width;
	u32 fb_height;
	u32 fb_pitch;
	u32 fb_format;        /* DRM_FORMAT_* fourcc */
	u64 fb_modifier;      /* DRM_FORMAT_MOD_* */
	u32 fb_offset;
	struct nv_rs_kms_memory *cursor_mem;
	s32 cursor_x;
	s32 cursor_y;
	u32 cursor_w;
	u32 cursor_h;
	u8  audio_eld[NV_RS_KMS_ELD_MAX_BYTES];
	u8  audio_eld_len;
	u8  audio_max_freq;
	u8  audio_pad[2];
};

struct nv_rs_kms_device;
struct nv_rs_kms_semsurf;
struct nv_rs_kms_semsurf_waiter;

typedef void (*nv_rs_kms_semsurf_cb_t)(void *ctx);

struct nv_rs_kms_drm_callbacks {
	void (*gpu_probe)(u32 gpu_id);
	void (*gpu_remove)(u32 gpu_id);
	void (*gpu_suspend)(u32 gpu_id);
	void (*gpu_resume)(u32 gpu_id);
	void (*hotplug)(u32 gpu_id, u32 dpy_mask);
	void (*vblank)(u32 gpu_id, u32 head);
};

struct nv_rs_kms_ops {
	u32 (*enumerate_gpus)(u32 *gpu_ids, u32 max_gpus);
	int (*set_drm_callbacks)(const struct nv_rs_kms_drm_callbacks *cb);

	int (*open_device)(u32 gpu_id, struct nv_rs_kms_device **out_dev);
	void (*close_device)(struct nv_rs_kms_device *dev);

	int (*get_gpu_caps)(struct nv_rs_kms_device *dev,
			    struct nv_rs_kms_gpu_caps *out_caps);
	int (*query_connectors)(struct nv_rs_kms_device *dev,
				struct nv_rs_kms_connector_info *out_conns,
				u32 max_conns, u32 *out_count);
	int (*get_edid)(struct nv_rs_kms_device *dev, u32 dpy_id,
			u8 *buf, u32 buf_len, u32 *out_len);

	struct nv_rs_kms_memory *(*alloc_memory)(struct nv_rs_kms_device *dev,
						 u64 size, u8 block_linear,
						 u8 compressible, u32 flags);
	struct nv_rs_kms_memory *(*import_memory)(struct nv_rs_kms_device *dev,
						  u64 handle_id, u64 size);
	struct nv_rs_kms_memory *(*import_memory_fd)(struct nv_rs_kms_device *dev,
						     u32 fd, u64 size, u8 is_vidmem);
	int (*export_memory)(struct nv_rs_kms_device *dev,
			     struct nv_rs_kms_memory *mem, u64 *out_handle_id);
	int (*export_memory_fd)(struct nv_rs_kms_device *dev,
				struct nv_rs_kms_memory *mem, u32 fd);
	/* Wraps an imported PRIME DMA-BUF scatterlist in a temporary RM 0x0071
	 * external-memory handle, exports it to `fd` via 0x00003d05, and drops
	 * the temporary handle (the export FD and any imported RM handles keep
	 * `(release_priv, release_owner)` pinned until the last RM ref drops).
	 * Always consumes `(release_priv, release_owner)` on both success and error. */
	int (*export_dmabuf_sgt_fd)(struct nv_rs_kms_device *dev,
				    const struct sg_table *sgt, u64 size, u32 fd,
				    void (*release_fn)(void *),
				    void *release_priv,
				    struct module *release_owner);
	void (*free_memory)(struct nv_rs_kms_device *dev,
			    struct nv_rs_kms_memory *mem);

	int (*commit_head)(struct nv_rs_kms_device *dev,
			   const struct nv_rs_kms_head_commit *commit);
	int (*move_cursor)(struct nv_rs_kms_device *dev, u32 head, s32 x, s32 y);
	int (*validate_mode)(struct nv_rs_kms_device *dev, u32 dpy_id,
			     u32 connector_type, u32 sor_index,
			     const struct nv_rs_kms_mode_timings *mode,
			     u32 fb_format);
	int (*enable_vblank)(struct nv_rs_kms_device *dev, u32 head);
	void (*disable_vblank)(struct nv_rs_kms_device *dev, u32 head);
	int (*get_crc32)(struct nv_rs_kms_device *dev, u32 head,
			 u32 *comp_crc, u32 *rg_crc, u32 *out_crc);

	struct nv_rs_kms_semsurf *(*semsurf_create)(struct nv_rs_kms_device *dev,
						    u64 size);
	struct nv_rs_kms_semsurf *(*semsurf_import)(struct nv_rs_kms_device *dev,
						    u32 rm_client, u32 rm_object,
						    u64 size);
	void (*semsurf_destroy)(struct nv_rs_kms_device *dev,
				struct nv_rs_kms_semsurf *ss);
	u64 (*semsurf_read)(struct nv_rs_kms_semsurf *ss, u64 index);
	int (*semsurf_signal)(struct nv_rs_kms_semsurf *ss, u64 index, u64 value);
	int (*semsurf_register_waiter)(struct nv_rs_kms_semsurf *ss,
				       u64 index, u64 wait_value,
				       nv_rs_kms_semsurf_cb_t cb, void *ctx,
				       struct nv_rs_kms_semsurf_waiter **out_waiter);
	bool (*semsurf_cancel_waiter)(struct nv_rs_kms_semsurf *ss,
				      struct nv_rs_kms_semsurf_waiter *waiter);

	int (*grant_permissions)(struct nv_rs_kms_device *dev, u64 issuer_id,
				 s32 fd, u32 dpy_id, u32 type);
	int (*revoke_permissions)(struct nv_rs_kms_device *dev, u64 issuer_id,
				  u32 dpy_id, u32 type);
	void (*release_issuer_permissions)(u64 issuer_id);
	int (*prepare_scanout)(struct nv_rs_kms_device *dev,
			       struct nv_rs_kms_memory *mem);
	void (*set_drm_master)(u32 gpu_id, u32 pid, u64 start_time);
};

#define NV_RS_KMS_ABI_VERSION      2U

int nv_rs_kms_get_ops_v2(struct nv_rs_kms_ops *out_ops, u32 abi_version,
			 size_t ops_size, size_t head_commit_size);

#endif /* _NV_RS_KMS_ABI_H_ */
