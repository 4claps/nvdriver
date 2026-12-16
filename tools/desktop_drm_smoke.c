/* SPDX-License-Identifier: MIT */
/*
 * Self-contained zero-external-dependency userspace desktop DRM/KMS/NVKMS smoke test
 * for nvdriver/nvdriver (nvidia_rs_drm.ko + nvidia_rs_modeset.ko).
 *
 * Build (dynamic):
 *   mkdir -p target && gcc -O2 -Wall -Wextra -o target/desktop-drm-smoke tools/desktop_drm_smoke.c
 * Build (static, for initramfs / QEMU guest):
 *   mkdir -p target && gcc -static -O2 -Wall -Wextra -o target/desktop-drm-smoke tools/desktop_drm_smoke.c
 *
 * Usage:
 *   desktop-drm-smoke [--connector <name>] [drm_card_path [modeset_dev_path]]
 *   desktop-drm-smoke --card <path> [--connector <name>] [modeset_dev_path]
 * A modeset_dev_path argument is accepted but never opened: any run that names a node, card or connector skips NVKMS.
 * Checked by every run: the DRM node named (or /dev/dri/card0), if it is the NVIDIA DRM driver (any other driver
 * stops the run with exit 1 before a private ioctl is sent; one DRM check, the dmabuf re-import, can open
 * /dev/nvidiactl). The live NVKMS part (modeset, permission grant) runs only for the bare run (no option, no
 * node): NVKMS device 0 cannot be tied to a DRM node. It needs GET_DEV_INFO to succeed and a complete PCI census
 * (/sys/bus/pci/devices) of NVIDIA display functions that matches the device: none for the virtual device
 * (gpu_id 0), exactly one for a real GPU; anything else is refused.
 * Exit: 0 all checks passed; 3 every DRM check passed and NVKMS was skipped by that gate (always so for --card,
 * --connector or a positional node: read the per-check JSON); 2 bad arguments; 1 anything else.
 */

#define SMOKE_EXIT_DRM_ONLY 3

#include <drm/drm.h>
#include <dirent.h>
#include <drm/drm_mode.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/ioctl.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

/* =========================================================================
 * Exact 580.178.04 nvidia-drm-ioctl.h UAPI definitions
 * ========================================================================= */

#define DRM_NVIDIA_GET_CRTC_CRC32                   0x00
#define DRM_NVIDIA_GEM_IMPORT_NVKMS_MEMORY          0x01
#define DRM_NVIDIA_GEM_IMPORT_USERSPACE_MEMORY      0x02
#define DRM_NVIDIA_GET_DEV_INFO                     0x03
#define DRM_NVIDIA_FENCE_SUPPORTED                  0x04
#define DRM_NVIDIA_GET_CLIENT_CAPABILITY            0x08
#define DRM_NVIDIA_GEM_EXPORT_NVKMS_MEMORY          0x09
#define DRM_NVIDIA_GEM_MAP_OFFSET                   0x0a
#define DRM_NVIDIA_GEM_ALLOC_NVKMS_MEMORY           0x0b
#define DRM_NVIDIA_GET_CRTC_CRC32_V2                0x0c
#define DRM_NVIDIA_GEM_EXPORT_DMABUF_MEMORY         0x0d
#define DRM_NVIDIA_GEM_IDENTIFY_OBJECT              0x0e
#define DRM_NVIDIA_DMABUF_SUPPORTED                 0x0f
#define DRM_NVIDIA_GET_DPY_ID_FOR_CONNECTOR_ID      0x10
#define DRM_NVIDIA_GET_CONNECTOR_ID_FOR_DPY_ID      0x11
#define DRM_NVIDIA_GRANT_PERMISSIONS                0x12
#define DRM_NVIDIA_REVOKE_PERMISSIONS               0x13
#define DRM_NVIDIA_SEMSURF_FENCE_CTX_CREATE         0x14
#define DRM_NVIDIA_SEMSURF_FENCE_CREATE             0x15
#define DRM_NVIDIA_SEMSURF_FENCE_WAIT               0x16
#define DRM_NVIDIA_SEMSURF_FENCE_ATTACH             0x17
#define DRM_NVIDIA_GET_DRM_FILE_UNIQUE_ID           0x18

#define NV_DRM_FORMAT_XRGB8888                      0x34325258U /* 'XR24' */
#ifndef DRM_PLANE_TYPE_PRIMARY
#define DRM_PLANE_TYPE_PRIMARY                      1U
#endif

enum drm_nvidia_gem_object_type {
	NV_GEM_OBJECT_NVKMS      = 0,
	NV_GEM_OBJECT_DMABUF     = 1,
	NV_GEM_OBJECT_USERMEMORY = 2,
	NV_GEM_OBJECT_UNKNOWN    = 0x7fffffff,
};

struct drm_nvidia_gem_import_nvkms_memory_params {
	uint64_t mem_size;
	uint64_t nvkms_params_ptr;
	uint64_t nvkms_params_size;
	uint32_t handle;
	uint32_t __pad;
};

struct drm_nvidia_gem_import_userspace_memory_params {
	uint64_t size;
	uint64_t address;
	uint32_t handle;
};

struct drm_nvidia_get_dev_info_params {
	uint32_t gpu_id;
	uint32_t mig_device;
	uint32_t primary_index;
	uint32_t supports_alloc;
	uint32_t generic_page_kind;
	uint32_t page_kind_generation;
	uint32_t sector_layout;
	uint32_t supports_sync_fd;
	uint32_t supports_semsurf;
};

struct drm_nvidia_get_client_capability_params {
	uint64_t capability;
	uint64_t value;
};

struct drm_nvidia_crtc_crc32 {
	uint32_t value;
	uint8_t  supported;
	uint8_t  __pad0;
	uint16_t __pad1;
};

struct drm_nvidia_crtc_crc32_v2_out {
	struct drm_nvidia_crtc_crc32 compositorCrc32;
	struct drm_nvidia_crtc_crc32 rasterGeneratorCrc32;
	struct drm_nvidia_crtc_crc32 outputCrc32;
};

struct drm_nvidia_get_crtc_crc32_v2_params {
	uint32_t crtc_id;
	struct drm_nvidia_crtc_crc32_v2_out crc32;
};

struct drm_nvidia_get_crtc_crc32_params {
	uint32_t crtc_id;
	uint32_t crc32;
};

struct drm_nvidia_gem_export_nvkms_memory_params {
	uint32_t handle;
	uint32_t __pad;
	uint64_t nvkms_params_ptr;
	uint64_t nvkms_params_size;
};

struct drm_nvidia_gem_map_offset_params {
	uint32_t handle;
	uint32_t __pad;
	uint64_t offset;
};

struct drm_nvidia_gem_alloc_nvkms_memory_params {
	uint32_t handle;
	uint8_t  block_linear;
	uint8_t  compressible;
	uint16_t __pad0;
	uint64_t memory_size;
	uint32_t flags;
	uint32_t __pad1;
};

struct drm_nvidia_gem_identify_object_params {
	uint32_t handle;
	uint32_t object_type;
};

struct drm_nvidia_get_dpy_id_for_connector_id_params {
	uint32_t connectorId;
	uint32_t dpyId;
};

struct drm_nvidia_get_connector_id_for_dpy_id_params {
	uint32_t dpyId;
	uint32_t connectorId;
};

struct drm_nvidia_semsurf_fence_ctx_create_params {
	uint64_t index;
	uint64_t nvkms_params_ptr;
	uint64_t nvkms_params_size;
	uint32_t handle;
	uint32_t __pad;
};

struct drm_nvidia_semsurf_fence_create_params {
	uint32_t fence_context_handle;
	uint32_t timeout_value_ms;
	uint64_t wait_value;
	int32_t  fd;
	uint32_t __pad;
};

struct drm_nvidia_semsurf_fence_wait_params {
	uint32_t fence_context_handle;
	int32_t  fd;
	uint64_t pre_wait_value;
	uint64_t post_wait_value;
};

struct drm_nvidia_semsurf_fence_attach_params {
	uint32_t handle;
	uint32_t fence_context_handle;
	uint32_t timeout_value_ms;
	uint32_t shared;
	uint64_t wait_value;
};

struct drm_nvidia_get_drm_file_unique_id_params {
	uint64_t id;
};

struct drm_nvidia_grant_permissions_params {
	int32_t  fd;
	uint32_t dpyId;
	uint32_t type;
};

struct drm_nvidia_revoke_permissions_params {
	uint32_t dpyId;
	uint32_t type;
};

struct drm_nvidia_gem_export_dmabuf_memory_params {
	uint32_t handle;
	uint32_t __pad;
	uint64_t nvkms_params_ptr;
	uint64_t nvkms_params_size;
};

#define DRM_IOCTL_NVIDIA_GET_CRTC_CRC32 \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_GET_CRTC_CRC32, \
		 struct drm_nvidia_get_crtc_crc32_params)
#define DRM_IOCTL_NVIDIA_GEM_IMPORT_NVKMS_MEMORY \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_GEM_IMPORT_NVKMS_MEMORY, \
		 struct drm_nvidia_gem_import_nvkms_memory_params)
#define DRM_IOCTL_NVIDIA_GEM_IMPORT_USERSPACE_MEMORY \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_GEM_IMPORT_USERSPACE_MEMORY, \
		 struct drm_nvidia_gem_import_userspace_memory_params)
#define DRM_IOCTL_NVIDIA_GET_DEV_INFO \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_GET_DEV_INFO, \
		 struct drm_nvidia_get_dev_info_params)
#define DRM_IOCTL_NVIDIA_FENCE_SUPPORTED \
	DRM_IO(DRM_COMMAND_BASE + DRM_NVIDIA_FENCE_SUPPORTED)
#define DRM_IOCTL_NVIDIA_GET_CLIENT_CAPABILITY \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_GET_CLIENT_CAPABILITY, \
		 struct drm_nvidia_get_client_capability_params)
#define DRM_IOCTL_NVIDIA_GEM_EXPORT_NVKMS_MEMORY \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_GEM_EXPORT_NVKMS_MEMORY, \
		 struct drm_nvidia_gem_export_nvkms_memory_params)
#define DRM_IOCTL_NVIDIA_GEM_MAP_OFFSET \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_GEM_MAP_OFFSET, \
		 struct drm_nvidia_gem_map_offset_params)
#define DRM_IOCTL_NVIDIA_GEM_ALLOC_NVKMS_MEMORY \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_GEM_ALLOC_NVKMS_MEMORY, \
		 struct drm_nvidia_gem_alloc_nvkms_memory_params)
#define DRM_IOCTL_NVIDIA_GET_CRTC_CRC32_V2 \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_GET_CRTC_CRC32_V2, \
		 struct drm_nvidia_get_crtc_crc32_v2_params)
#define DRM_IOCTL_NVIDIA_GEM_IDENTIFY_OBJECT \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_GEM_IDENTIFY_OBJECT, \
		 struct drm_nvidia_gem_identify_object_params)
#define DRM_IOCTL_NVIDIA_DMABUF_SUPPORTED \
	DRM_IO(DRM_COMMAND_BASE + DRM_NVIDIA_DMABUF_SUPPORTED)
#define DRM_IOCTL_NVIDIA_GET_DPY_ID_FOR_CONNECTOR_ID \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_GET_DPY_ID_FOR_CONNECTOR_ID, \
		 struct drm_nvidia_get_dpy_id_for_connector_id_params)
#define DRM_IOCTL_NVIDIA_GET_CONNECTOR_ID_FOR_DPY_ID \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_GET_CONNECTOR_ID_FOR_DPY_ID, \
		 struct drm_nvidia_get_connector_id_for_dpy_id_params)
#define DRM_IOCTL_NVIDIA_SEMSURF_FENCE_CTX_CREATE \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_SEMSURF_FENCE_CTX_CREATE, \
		 struct drm_nvidia_semsurf_fence_ctx_create_params)
#define DRM_IOCTL_NVIDIA_SEMSURF_FENCE_CREATE \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_SEMSURF_FENCE_CREATE, \
		 struct drm_nvidia_semsurf_fence_create_params)
#define DRM_IOCTL_NVIDIA_SEMSURF_FENCE_WAIT \
	DRM_IOW(DRM_COMMAND_BASE + DRM_NVIDIA_SEMSURF_FENCE_WAIT, \
		struct drm_nvidia_semsurf_fence_wait_params)
#define DRM_IOCTL_NVIDIA_SEMSURF_FENCE_ATTACH \
	DRM_IOW(DRM_COMMAND_BASE + DRM_NVIDIA_SEMSURF_FENCE_ATTACH, \
		struct drm_nvidia_semsurf_fence_attach_params)
#define DRM_IOCTL_NVIDIA_GET_DRM_FILE_UNIQUE_ID \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_GET_DRM_FILE_UNIQUE_ID, \
		 struct drm_nvidia_get_drm_file_unique_id_params)
#define DRM_IOCTL_NVIDIA_GRANT_PERMISSIONS \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_GRANT_PERMISSIONS, \
		 struct drm_nvidia_grant_permissions_params)
#define DRM_IOCTL_NVIDIA_REVOKE_PERMISSIONS \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_REVOKE_PERMISSIONS, \
		 struct drm_nvidia_revoke_permissions_params)
#define DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NVIDIA_GEM_EXPORT_DMABUF_MEMORY, \
		 struct drm_nvidia_gem_export_dmabuf_memory_params)

/* Exact 580.178.04 /dev/nvidia-modeset ioctl wrapper (nvkms-ioctl.h). */
struct nv_rs_nvkms_ioctl_params {
	uint32_t cmd;
	uint32_t size;
	uint64_t address;
};

#define NVKMS_IOCTL_MAGIC 'm'
#define NVKMS_IOCTL_CMD   0
#define NVKMS_IOCTL_IOWR \
	_IOWR(NVKMS_IOCTL_MAGIC, NVKMS_IOCTL_CMD, struct nv_rs_nvkms_ioctl_params)

_Static_assert(sizeof(struct drm_nvidia_get_dev_info_params) == 36,
	       "drm_nvidia_get_dev_info_params must be 36 bytes");
_Static_assert(sizeof(struct nv_rs_nvkms_ioctl_params) == 16,
	       "nv_rs_nvkms_ioctl_params must be 16 bytes");

/* =========================================================================
 * Smoke Test State & Helpers
 * ========================================================================= */

struct smoke_result {
	int open_drm;
	int version;
	int client_caps;
	int resources;
	int connector;
	int dumb_fb;
	int dev_info;
	int dmabuf_fence_supported;
	int gem_nvkms;
	int prime_dmabuf;
	int gem_usermem;
	int semsurf_sync;
	int dpy_conn_roundtrip;
	int crtc_crc32;
	int unique_id;
	int gem_export_dmabuf;
	int atomic_modeset_vblank;
	int drm_permissions;
	int modeset_ioctl;
	int nvkms_skipped; /* the gate refused the live NVKMS part (not a failure of an NVKMS check) */

	char driver_name[64];
	char modeset_path[64];
	char connector_name[32];
	uint32_t gpu_id;
	uint32_t count_crtcs;
	uint32_t count_connectors;
	uint32_t count_encoders;
	uint32_t count_modes;
	uint32_t first_crtc_id;
	uint32_t crtc_mask;
	uint32_t first_connector_id;
	struct drm_mode_modeinfo first_mode;
	uint32_t dpy_id;
	int gpu_id_known; /* GET_DEV_INFO succeeded: gpu_id is the GPU of the DRM node */
	uint64_t unique_id_1;
	uint64_t unique_id_2;
};

/* A real GPU whose GET_DEV_INFO answered gpu_id 0 does not exist: 0 is the virtual device, and only when known */
static int virtual_device(const struct smoke_result *r)
{
	return r->gpu_id_known && r->gpu_id == 0;
}

static void gem_close(int fd, uint32_t handle)
{
	struct drm_gem_close req;

	if (handle == 0)
		return;
	memset(&req, 0, sizeof(req));
	req.handle = handle;
	(void)ioctl(fd, DRM_IOCTL_GEM_CLOSE, &req);
}

static void print_json_escaped(const char *s)
{
	const unsigned char *p = (const unsigned char *)s;

	putchar('"');
	while (*p) {
		if (*p == '"' || *p == '\\') {
			putchar('\\');
			putchar((int)*p);
		} else if (*p >= 0x20 && *p < 0x7f) {
			putchar((int)*p);
		} else {
			printf("\\u%04x", (unsigned int)*p);
		}
		p++;
	}
	putchar('"');
}

static int check_version(int fd, struct smoke_result *r)
{
	struct drm_version ver;
	char name[64];
	char date[64];
	char desc[128];

	memset(&ver, 0, sizeof(ver));
	memset(name, 0, sizeof(name));
	memset(date, 0, sizeof(date));
	memset(desc, 0, sizeof(desc));

	ver.name = name;
	ver.name_len = sizeof(name) - 1;
	ver.date = date;
	ver.date_len = sizeof(date) - 1;
	ver.desc = desc;
	ver.desc_len = sizeof(desc) - 1;

	if (ioctl(fd, DRM_IOCTL_VERSION, &ver) != 0)
		return 0;

	if (ver.name_len >= sizeof(name))
		name[sizeof(name) - 1] = '\0';
	else
		name[ver.name_len] = '\0';

	strncpy(r->driver_name, name, sizeof(r->driver_name) - 1);
	r->driver_name[sizeof(r->driver_name) - 1] = '\0';

	return (strcmp(name, "nvidia-drm") == 0 ||
		strcmp(name, "nvidia-rs-drm") == 0);
}

static int check_client_caps(int fd)
{
	static const uint64_t caps[2] = {
		DRM_CLIENT_CAP_UNIVERSAL_PLANES,
		DRM_CLIENT_CAP_ATOMIC,
	};
	size_t i;

	for (i = 0; i < 2; i++) {
		struct drm_set_client_cap set_p;
		struct drm_nvidia_get_client_capability_params get_p;

		memset(&set_p, 0, sizeof(set_p));
		set_p.capability = caps[i];
		set_p.value = 1;
		if (ioctl(fd, DRM_IOCTL_SET_CLIENT_CAP, &set_p) != 0)
			return 0;

		memset(&get_p, 0, sizeof(get_p));
		get_p.capability = caps[i];
		if (ioctl(fd, DRM_IOCTL_NVIDIA_GET_CLIENT_CAPABILITY, &get_p) != 0)
			return 0;
		if (get_p.value != 1)
			return 0;
	}
	return 1;
}

static const char *drm_connector_type_str(uint32_t type)
{
	switch (type) {
	case DRM_MODE_CONNECTOR_VGA:         return "VGA";
	case DRM_MODE_CONNECTOR_DVII:        return "DVI-I";
	case DRM_MODE_CONNECTOR_DVID:        return "DVI-D";
	case DRM_MODE_CONNECTOR_DVIA:        return "DVI-A";
	case DRM_MODE_CONNECTOR_Composite:   return "Composite";
	case DRM_MODE_CONNECTOR_SVIDEO:      return "SVIDEO";
	case DRM_MODE_CONNECTOR_LVDS:        return "LVDS";
	case DRM_MODE_CONNECTOR_Component:   return "Component";
	case DRM_MODE_CONNECTOR_9PinDIN:     return "DIN";
	case DRM_MODE_CONNECTOR_DisplayPort: return "DP";
	case DRM_MODE_CONNECTOR_HDMIA:       return "HDMI-A";
	case DRM_MODE_CONNECTOR_HDMIB:       return "HDMI-B";
	case DRM_MODE_CONNECTOR_TV:          return "TV";
	case DRM_MODE_CONNECTOR_eDP:         return "eDP";
	case DRM_MODE_CONNECTOR_VIRTUAL:     return "Virtual";
	case DRM_MODE_CONNECTOR_DSI:         return "DSI";
	case DRM_MODE_CONNECTOR_DPI:         return "DPI";
#ifdef DRM_MODE_CONNECTOR_WRITEBACK
	case DRM_MODE_CONNECTOR_WRITEBACK:   return "Writeback";
#endif
#ifdef DRM_MODE_CONNECTOR_SPI
	case DRM_MODE_CONNECTOR_SPI:         return "SPI";
#endif
#ifdef DRM_MODE_CONNECTOR_USB
	case DRM_MODE_CONNECTOR_USB:         return "USB";
#endif
	default:                             return "Unknown";
	}
}

static int pick_encoder_crtc(int fd, uint32_t encoder_id, const uint32_t *crtcs,
			     uint32_t ncrtcs, struct smoke_result *r)
{
	struct drm_mode_get_encoder enc = { .encoder_id = encoder_id };
	uint32_t i, selected = ncrtcs;

	if (!encoder_id || ioctl(fd, DRM_IOCTL_MODE_GETENCODER, &enc) != 0)
		return 0;
	for (i = 0; i < ncrtcs && i < 32; i++) {
		if (!(enc.possible_crtcs & (1u << i)))
			continue;
		if (crtcs[i] == enc.crtc_id) {
			selected = i;
			break;
		}
		if (selected == ncrtcs)
			selected = i;
	}
	if (selected == ncrtcs)
		return 0;
	r->first_crtc_id = crtcs[selected];
	r->crtc_mask = 1u << selected;
	return 1;
}

static int probe_output(int fd, uint32_t id, const uint32_t *crtcs,
			uint32_t ncrtcs, struct smoke_result *r,
			const char *want_connector)
{
	struct drm_mode_get_connector conn = { .connector_id = id };
	struct drm_mode_modeinfo *modes;
	uint32_t *encoders, i, nmodes, nencoders;
	char cname[32];
	int found = 0;

	if (ioctl(fd, DRM_IOCTL_MODE_GETCONNECTOR, &conn) != 0 ||
	    conn.connection != 1 /* DRM_MODE_CONNECTED */ || !conn.count_modes)
		return 0;
	snprintf(cname, sizeof(cname), "%s-%u",
		 drm_connector_type_str(conn.connector_type),
		 conn.connector_type_id);
	if (want_connector && want_connector[0] != '\0' &&
	    strcmp(cname, want_connector) != 0)
		return 0;
	nmodes = conn.count_modes;
	nencoders = conn.count_encoders;
	modes = calloc(nmodes, sizeof(*modes));
	encoders = calloc(nencoders, sizeof(*encoders));
	if (!modes || (nencoders && !encoders))
		goto out;
	conn.count_props = 0;
	conn.modes_ptr = (uintptr_t)modes;
	conn.encoders_ptr = (uintptr_t)encoders;
	if (ioctl(fd, DRM_IOCTL_MODE_GETCONNECTOR, &conn) != 0 || conn.connection != 1)
		goto out;
	if (conn.count_modes > nmodes || conn.count_encoders > nencoders) {
		found = -EAGAIN;
		goto out;
	}
	if (!conn.count_modes || !modes[0].hdisplay || !modes[0].vdisplay)
		goto out;
	found = pick_encoder_crtc(fd, conn.encoder_id, crtcs, ncrtcs, r);
	for (i = 0; !found && i < conn.count_encoders; i++) {
		if (encoders[i] != conn.encoder_id)
			found = pick_encoder_crtc(fd, encoders[i], crtcs, ncrtcs, r);
	}
	if (found) {
		r->first_connector_id = id;
		r->first_mode = modes[0];
		r->count_modes = conn.count_modes;
		r->connector = 1;
		snprintf(r->connector_name, sizeof(r->connector_name), "%s", cname);
	}
out:
	free(encoders);
	free(modes);
	return found;
}

static int probe_output_routes(int fd, struct smoke_result *r,
			       const char *want_connector)
{
	struct drm_mode_card_res res = { 0 };
	uint32_t *crtcs, *conns, i;
	int found = 0;

	if (ioctl(fd, DRM_IOCTL_MODE_GETRESOURCES, &res) != 0)
		return 0;
	r->count_crtcs = res.count_crtcs;
	r->count_connectors = res.count_connectors;
	r->count_encoders = res.count_encoders;
	if (!res.count_crtcs || !res.count_connectors || !res.count_encoders)
		return 0;
	crtcs = calloc(res.count_crtcs, sizeof(*crtcs));
	conns = calloc(res.count_connectors, sizeof(*conns));
	if (!crtcs || !conns)
		goto out;
	res.crtc_id_ptr = (uintptr_t)crtcs;
	res.connector_id_ptr = (uintptr_t)conns;
	res.count_fbs = res.count_encoders = 0;
	if (ioctl(fd, DRM_IOCTL_MODE_GETRESOURCES, &res) != 0 ||
	    !res.count_crtcs || !res.count_connectors)
		goto out;
	if (res.count_crtcs > r->count_crtcs || res.count_connectors > r->count_connectors) {
		found = -EAGAIN;
		goto out;
	}
	r->count_crtcs = res.count_crtcs;
	r->count_connectors = res.count_connectors;
	r->count_encoders = res.count_encoders;
	r->resources = 1;
	r->first_crtc_id = crtcs[0];
	r->first_connector_id = conns[0];
	for (i = 0; !found && i < res.count_connectors; i++)
		found = probe_output(fd, conns[i], crtcs, res.count_crtcs, r, want_connector);
out:
	free(conns);
	free(crtcs);
	return found;
}

static int check_resources_and_connector(int fd, struct smoke_result *r,
					 const char *want_connector)
{
	int attempt;

	for (attempt = 0; attempt < 3; attempt++) {
		int result = probe_output_routes(fd, r, want_connector);

		if (result != -EAGAIN)
			return result;
	}
	return 0;
}

static int check_dumb_fb(int fd)
{
	struct drm_mode_create_dumb create;
	struct drm_mode_map_dumb map_req;
	struct drm_mode_fb_cmd2 fb;
	struct drm_mode_destroy_dumb destroy;
	void *mapped = MAP_FAILED;
	uint32_t *words;
	uint32_t fb_id = 0;
	int ok = 0;

	memset(&create, 0, sizeof(create));
	create.width = 256;
	create.height = 256;
	create.bpp = 32;
	if (ioctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &create) != 0)
		return 0;
	if (create.handle == 0 || create.pitch < 256U * 4U || create.size == 0)
		goto out_destroy;

	memset(&map_req, 0, sizeof(map_req));
	map_req.handle = create.handle;
	if (ioctl(fd, DRM_IOCTL_MODE_MAP_DUMB, &map_req) != 0)
		goto out_destroy;

	mapped = mmap(NULL, (size_t)create.size, PROT_READ | PROT_WRITE,
		      MAP_SHARED, fd, (off_t)map_req.offset);
	if (mapped == MAP_FAILED)
		goto out_destroy;

	words = (uint32_t *)mapped;
	words[0] = 0xdeadbeefU;
	words[1] = 0x12345678U;
	if (words[0] != 0xdeadbeefU || words[1] != 0x12345678U)
		goto out_unmap;

	munmap(mapped, (size_t)create.size);
	mapped = MAP_FAILED;

	memset(&fb, 0, sizeof(fb));
	fb.width = create.width;
	fb.height = create.height;
	fb.pixel_format = NV_DRM_FORMAT_XRGB8888;
	fb.handles[0] = create.handle;
	fb.pitches[0] = create.pitch;
	fb.offsets[0] = 0;
	if (ioctl(fd, DRM_IOCTL_MODE_ADDFB2, &fb) != 0 || fb.fb_id == 0)
		goto out_destroy;
	fb_id = fb.fb_id;

	if (ioctl(fd, DRM_IOCTL_MODE_RMFB, &fb_id) != 0)
		goto out_destroy;
	fb_id = 0;

	ok = 1;

out_unmap:
	if (mapped != MAP_FAILED)
		munmap(mapped, (size_t)create.size);
	if (fb_id != 0)
		(void)ioctl(fd, DRM_IOCTL_MODE_RMFB, &fb_id);
out_destroy:
	memset(&destroy, 0, sizeof(destroy));
	destroy.handle = create.handle;
	if (ioctl(fd, DRM_IOCTL_MODE_DESTROY_DUMB, &destroy) != 0)
		ok = 0;
	return ok;
}

static int check_dev_info(int fd, struct smoke_result *r)
{
	struct drm_nvidia_get_dev_info_params info;

	memset(&info, 0, sizeof(info));
	if (ioctl(fd, DRM_IOCTL_NVIDIA_GET_DEV_INFO, &info) != 0)
		return 0;

	r->gpu_id = info.gpu_id;
	r->gpu_id_known = 1;
	return (info.supports_alloc == 1 &&
		info.supports_sync_fd == 1 &&
		info.supports_semsurf == 1);
}

static int check_dmabuf_and_fence_supported(int fd)
{
	if (ioctl(fd, DRM_IOCTL_NVIDIA_DMABUF_SUPPORTED, 0) != 0)
		return 0;
	if (ioctl(fd, DRM_IOCTL_NVIDIA_FENCE_SUPPORTED, 0) != 0)
		return 0;
	return 1;
}

static int check_gem_nvkms_prime_and_semsurf(int fd, struct smoke_result *r)
{
	const uint64_t mem_size = 65536ULL;
	struct drm_nvidia_gem_alloc_nvkms_memory_params alloc_p;
	struct drm_nvidia_gem_map_offset_params map_p;
	struct drm_nvidia_gem_identify_object_params id_p;
	struct drm_nvidia_gem_export_nvkms_memory_params exp_p;
	struct drm_nvidia_gem_import_nvkms_memory_params imp_p;
	struct drm_prime_handle prime_exp;
	struct drm_prime_handle prime_imp;
	struct drm_nvidia_semsurf_fence_ctx_create_params ctx_p;
	struct drm_nvidia_semsurf_fence_create_params fc_p;
	struct drm_nvidia_semsurf_fence_attach_params fa_p;
	struct drm_nvidia_semsurf_fence_wait_params fw_p;
	uint64_t export_id = 0;
	uint32_t nvkms_handle = 0;
	uint32_t imp_handle = 0;
	uint32_t prime_imp_handle = 0;
	uint32_t fence_ctx_handle = 0;
	int dmabuf_fd = -1;
	int sync_fd = -1;
	void *mapped = MAP_FAILED;
	uint32_t *words;

	/* 1. GEM_ALLOC_NVKMS_MEMORY + GEM_MAP_OFFSET + mmap write/readback. */
	memset(&alloc_p, 0, sizeof(alloc_p));
	alloc_p.memory_size = mem_size;
	if (ioctl(fd, DRM_IOCTL_NVIDIA_GEM_ALLOC_NVKMS_MEMORY, &alloc_p) != 0 ||
	    alloc_p.handle == 0)
		goto cleanup;
	nvkms_handle = alloc_p.handle;

	memset(&map_p, 0, sizeof(map_p));
	map_p.handle = nvkms_handle;
	if (ioctl(fd, DRM_IOCTL_NVIDIA_GEM_MAP_OFFSET, &map_p) != 0)
		goto cleanup;

	mapped = mmap(NULL, (size_t)mem_size, PROT_READ | PROT_WRITE,
		      MAP_SHARED, fd, (off_t)map_p.offset);
	if (mapped == MAP_FAILED)
		goto cleanup;

	words = (uint32_t *)mapped;
	words[0] = 0xcafebabeU;
	words[1] = 0xdeadbeefU;
	if (words[0] != 0xcafebabeU || words[1] != 0xdeadbeefU)
		goto cleanup;
	munmap(mapped, (size_t)mem_size);
	mapped = MAP_FAILED;

	/* 2. GEM_IDENTIFY_OBJECT == NV_GEM_OBJECT_NVKMS (0). */
	memset(&id_p, 0, sizeof(id_p));
	id_p.handle = nvkms_handle;
	if (ioctl(fd, DRM_IOCTL_NVIDIA_GEM_IDENTIFY_OBJECT, &id_p) != 0 ||
	    id_p.object_type != NV_GEM_OBJECT_NVKMS)
		goto cleanup;

	/* 3. GEM_EXPORT_NVKMS_MEMORY + GEM_IMPORT_NVKMS_MEMORY round-trip. */
	memset(&exp_p, 0, sizeof(exp_p));
	exp_p.handle = nvkms_handle;
	exp_p.nvkms_params_ptr = (uint64_t)(uintptr_t)&export_id;
	exp_p.nvkms_params_size = sizeof(export_id);
	if (ioctl(fd, DRM_IOCTL_NVIDIA_GEM_EXPORT_NVKMS_MEMORY, &exp_p) != 0 ||
	    export_id == 0)
		goto cleanup;

	memset(&imp_p, 0, sizeof(imp_p));
	imp_p.mem_size = mem_size;
	imp_p.nvkms_params_ptr = (uint64_t)(uintptr_t)&export_id;
	imp_p.nvkms_params_size = sizeof(export_id);
	if (ioctl(fd, DRM_IOCTL_NVIDIA_GEM_IMPORT_NVKMS_MEMORY, &imp_p) != 0 ||
	    imp_p.handle == 0)
		goto cleanup;
	imp_handle = imp_p.handle;

	r->gem_nvkms = 1;

	/* 4. PRIME_HANDLE_TO_FD + PRIME_FD_TO_HANDLE DMA-BUF round-trip. */
	memset(&prime_exp, 0, sizeof(prime_exp));
	prime_exp.handle = nvkms_handle;
	prime_exp.flags = DRM_CLOEXEC | DRM_RDWR;
	prime_exp.fd = -1;
	if (ioctl(fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime_exp) != 0 ||
	    prime_exp.fd < 0)
		goto cleanup;
	dmabuf_fd = prime_exp.fd;

	memset(&prime_imp, 0, sizeof(prime_imp));
	prime_imp.fd = dmabuf_fd;
	if (ioctl(fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime_imp) != 0 ||
	    prime_imp.handle == 0)
		goto cleanup;
	if (prime_imp.handle != nvkms_handle)
		prime_imp_handle = prime_imp.handle;

	close(dmabuf_fd);
	dmabuf_fd = -1;
	r->prime_dmabuf = 1;

	/* 5. SEMSURF_FENCE_CTX_CREATE + FENCE_CREATE + FENCE_ATTACH + FENCE_WAIT. */
	memset(&ctx_p, 0, sizeof(ctx_p));
	ctx_p.index = 0;
	if (ioctl(fd, DRM_IOCTL_NVIDIA_SEMSURF_FENCE_CTX_CREATE, &ctx_p) != 0 ||
	    ctx_p.handle == 0)
		goto cleanup;
	fence_ctx_handle = ctx_p.handle;

	memset(&fc_p, 0, sizeof(fc_p));
	fc_p.fence_context_handle = fence_ctx_handle;
	fc_p.timeout_value_ms = 100;
	fc_p.wait_value = 0;
	fc_p.fd = -1;
	if (ioctl(fd, DRM_IOCTL_NVIDIA_SEMSURF_FENCE_CREATE, &fc_p) != 0 ||
	    fc_p.fd < 0)
		goto cleanup;
	sync_fd = fc_p.fd;

	memset(&fa_p, 0, sizeof(fa_p));
	fa_p.handle = nvkms_handle;
	fa_p.fence_context_handle = fence_ctx_handle;
	fa_p.timeout_value_ms = 100;
	fa_p.shared = 0;
	fa_p.wait_value = 0;
	if (ioctl(fd, DRM_IOCTL_NVIDIA_SEMSURF_FENCE_ATTACH, &fa_p) != 0)
		goto cleanup;

	memset(&fw_p, 0, sizeof(fw_p));
	fw_p.fence_context_handle = fence_ctx_handle;
	fw_p.fd = sync_fd;
	fw_p.pre_wait_value = 0;
	fw_p.post_wait_value = 1;
	if (ioctl(fd, DRM_IOCTL_NVIDIA_SEMSURF_FENCE_WAIT, &fw_p) != 0)
		goto cleanup;

	close(sync_fd);
	sync_fd = -1;
	r->semsurf_sync = 1;

cleanup:
	if (mapped != MAP_FAILED)
		munmap(mapped, (size_t)mem_size);
	if (sync_fd >= 0)
		close(sync_fd);
	if (dmabuf_fd >= 0)
		close(dmabuf_fd);
	gem_close(fd, fence_ctx_handle);
	gem_close(fd, prime_imp_handle);
	gem_close(fd, imp_handle);
	gem_close(fd, nvkms_handle);
	return (r->gem_nvkms && r->prime_dmabuf && r->semsurf_sync);
}

static int check_gem_usermem(int fd)
{
	long page_sz = sysconf(_SC_PAGESIZE);
	size_t buf_sz = (page_sz > 0) ? (size_t)page_sz * 4U : 16384U;
	void *ubuf;
	struct drm_nvidia_gem_import_userspace_memory_params imp;
	struct drm_nvidia_gem_identify_object_params id_p;
	int ok = 0;

	ubuf = mmap(NULL, buf_sz, PROT_READ | PROT_WRITE,
		    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (ubuf == MAP_FAILED)
		return 0;

	/* Fault in pages before pin_user_pages_fast. */
	memset(ubuf, 0x5a, buf_sz);

	memset(&imp, 0, sizeof(imp));
	imp.size = (uint64_t)buf_sz;
	imp.address = (uint64_t)(uintptr_t)ubuf;
	if (ioctl(fd, DRM_IOCTL_NVIDIA_GEM_IMPORT_USERSPACE_MEMORY, &imp) != 0 ||
	    imp.handle == 0)
		goto out_unmap;

	memset(&id_p, 0, sizeof(id_p));
	id_p.handle = imp.handle;
	if (ioctl(fd, DRM_IOCTL_NVIDIA_GEM_IDENTIFY_OBJECT, &id_p) == 0 &&
	    id_p.object_type == NV_GEM_OBJECT_USERMEMORY)
		ok = 1;

	gem_close(fd, imp.handle);
out_unmap:
	munmap(ubuf, buf_sz);
	return ok;
}

static int check_dpy_conn_roundtrip(int fd, struct smoke_result *r)
{
	struct drm_nvidia_get_dpy_id_for_connector_id_params to_dpy;
	struct drm_nvidia_get_connector_id_for_dpy_id_params to_conn;

	if (r->first_connector_id == 0)
		return 0;

	memset(&to_dpy, 0, sizeof(to_dpy));
	to_dpy.connectorId = r->first_connector_id;
	if (ioctl(fd, DRM_IOCTL_NVIDIA_GET_DPY_ID_FOR_CONNECTOR_ID, &to_dpy) != 0 ||
	    to_dpy.dpyId == 0)
		return 0;

	r->dpy_id = to_dpy.dpyId;

	memset(&to_conn, 0, sizeof(to_conn));
	to_conn.dpyId = to_dpy.dpyId;
	if (ioctl(fd, DRM_IOCTL_NVIDIA_GET_CONNECTOR_ID_FOR_DPY_ID, &to_conn) != 0)
		return 0;

	return (to_conn.connectorId == r->first_connector_id);
}

static int check_crtc_crc32_errno(int fd, uint32_t crtc_id, int expected_errno)
{
	struct drm_nvidia_get_crtc_crc32_params v1 = { .crtc_id = crtc_id };
	struct drm_nvidia_get_crtc_crc32_v2_params v2 = { .crtc_id = crtc_id };

	return ioctl(fd, DRM_IOCTL_NVIDIA_GET_CRTC_CRC32, &v1) == -1 &&
	       errno == expected_errno &&
	       ioctl(fd, DRM_IOCTL_NVIDIA_GET_CRTC_CRC32_V2, &v2) == -1 &&
	       errno == expected_errno;
}

static int check_crtc_crc32(int fd, struct smoke_result *r)
{
	struct drm_mode_crtc crtc = { .crtc_id = r->first_crtc_id };

	if (r->first_crtc_id == 0)
		return 0;

	if (r->dev_info && virtual_device(r)) {
		/* The virtual CRTC has no hardware CRC notifier. Query ID 0 as
		 * well so a disconnected DRM device returning ENODEV cannot pass. */
		return check_crtc_crc32_errno(fd, r->first_crtc_id, ENODEV) &&
		       check_crtc_crc32_errno(fd, 0, ENOENT);
	}

	/* Before modeset, stock NVKMS rejects CRC queries on inactive heads. */
	if (!check_crtc_crc32_errno(fd, r->first_crtc_id, ENODEV))
		return 0;

	/* ENODEV alone does not distinguish an inactive head from a lost device. */
	return ioctl(fd, DRM_IOCTL_MODE_GETCRTC, &crtc) == 0 && !crtc.mode_valid;
}

static int check_unique_id(int fd, const char *drm_path, struct smoke_result *r)
{
	struct drm_nvidia_get_drm_file_unique_id_params p1a;
	struct drm_nvidia_get_drm_file_unique_id_params p1b;
	struct drm_nvidia_get_drm_file_unique_id_params p2;
	int fd2;

	memset(&p1a, 0, sizeof(p1a));
	memset(&p1b, 0, sizeof(p1b));
	if (ioctl(fd, DRM_IOCTL_NVIDIA_GET_DRM_FILE_UNIQUE_ID, &p1a) != 0)
		return 0;
	if (ioctl(fd, DRM_IOCTL_NVIDIA_GET_DRM_FILE_UNIQUE_ID, &p1b) != 0)
		return 0;
	if (p1a.id == 0 || p1a.id != p1b.id)
		return 0;

	fd2 = open(drm_path, O_RDWR | O_CLOEXEC);
	if (fd2 < 0)
		return 0;

	memset(&p2, 0, sizeof(p2));
	if (ioctl(fd2, DRM_IOCTL_NVIDIA_GET_DRM_FILE_UNIQUE_ID, &p2) != 0) {
		close(fd2);
		return 0;
	}
	close(fd2);

	r->unique_id_1 = p1a.id;
	r->unique_id_2 = p2.id;
	return (p2.id != 0 && p2.id != p1a.id);
}

static int check_gem_export_dmabuf(int fd, const char *drm_path)
{
	const uint64_t mem_size = 65536ULL;
	struct drm_nvidia_gem_alloc_nvkms_memory_params alloc_p;
	struct drm_prime_handle prime_exp, prime_imp;
	struct drm_nvidia_gem_identify_object_params id_p;
	struct drm_nvidia_gem_export_dmabuf_memory_params exp_p;
	struct drm_nvidia_gem_import_nvkms_memory_params imp_p;
	uint64_t export_id = 0;
	uint32_t src_handle = 0, imp_handle = 0, reimp_handle = 0;
	int dmabuf_fd = -1;
	int fd2 = -1;
	int ok = 0;

	memset(&alloc_p, 0, sizeof(alloc_p));
	alloc_p.memory_size = mem_size;
	if (ioctl(fd, DRM_IOCTL_NVIDIA_GEM_ALLOC_NVKMS_MEMORY, &alloc_p) != 0 ||
	    alloc_p.handle == 0)
		goto out;
	src_handle = alloc_p.handle;

	/* Negative check: non-dmabuf GEM handle must fail with EINVAL (not ENOTTY). */
	memset(&exp_p, 0, sizeof(exp_p));
	exp_p.handle = src_handle;
	exp_p.nvkms_params_ptr = (uint64_t)(uintptr_t)&export_id;
	exp_p.nvkms_params_size = sizeof(export_id);
	if (ioctl(fd, DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY, &exp_p) == 0 ||
	    errno != EINVAL)
		goto out;

	/* Export as PRIME DMA-BUF, then import on a second DRM fd so it becomes
	 * a genuine NV_RS_GEM_DMABUF object. */
	memset(&prime_exp, 0, sizeof(prime_exp));
	prime_exp.handle = src_handle;
	prime_exp.flags = DRM_CLOEXEC | DRM_RDWR;
	prime_exp.fd = -1;
	if (ioctl(fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime_exp) != 0 ||
	    prime_exp.fd < 0)
		goto out;
	dmabuf_fd = prime_exp.fd;

	fd2 = open(drm_path, O_RDWR | O_CLOEXEC);
	if (fd2 < 0)
		goto out;

	memset(&prime_imp, 0, sizeof(prime_imp));
	prime_imp.fd = dmabuf_fd;
	if (ioctl(fd2, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime_imp) != 0 ||
	    prime_imp.handle == 0)
		goto out;
	imp_handle = prime_imp.handle;

	/* Note: same-device PRIME re-import in Linux DRM returns the original GEM
	 * object (NV_GEM_OBJECT_NVKMS), so also verify negative pad check & clean
	 * handling. If the imported handle is NV_GEM_OBJECT_DMABUF, verify full
	 * export + re-import round-trip. */
	memset(&id_p, 0, sizeof(id_p));
	id_p.handle = imp_handle;
	if (ioctl(fd2, DRM_IOCTL_NVIDIA_GEM_IDENTIFY_OBJECT, &id_p) != 0)
		goto out;

	/* Non-zero __pad must always fail with EINVAL. */
	memset(&exp_p, 0, sizeof(exp_p));
	exp_p.handle = imp_handle;
	exp_p.__pad = 1;
	exp_p.nvkms_params_ptr = (uint64_t)(uintptr_t)&export_id;
	exp_p.nvkms_params_size = sizeof(export_id);
	if (ioctl(fd2, DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY, &exp_p) == 0 ||
	    errno != EINVAL)
		goto out;

	if (id_p.object_type == NV_GEM_OBJECT_DMABUF) {
		int rm_fd = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
		uint32_t exp_fd_u32;
		uint8_t imp_raw[28];

		if (rm_fd < 0)
			goto out;
		exp_fd_u32 = (uint32_t)rm_fd;
		memset(&exp_p, 0, sizeof(exp_p));
		exp_p.handle = imp_handle;
		exp_p.nvkms_params_ptr = (uint64_t)(uintptr_t)&exp_fd_u32;
		exp_p.nvkms_params_size = sizeof(exp_fd_u32);
		if (ioctl(fd2, DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY, &exp_p) != 0) {
			close(rm_fd);
			goto out;
		}
		memset(imp_raw, 0, sizeof(imp_raw));
		memcpy(imp_raw, &exp_fd_u32, sizeof(exp_fd_u32));
		memset(&imp_p, 0, sizeof(imp_p));
		imp_p.mem_size = mem_size;
		imp_p.nvkms_params_ptr = (uint64_t)(uintptr_t)imp_raw;
		imp_p.nvkms_params_size = sizeof(imp_raw);
		if (ioctl(fd2, DRM_IOCTL_NVIDIA_GEM_IMPORT_NVKMS_MEMORY, &imp_p) != 0 ||
		    imp_p.handle == 0) {
			close(rm_fd);
			goto out;
		}
		reimp_handle = imp_p.handle;
		close(rm_fd);
	}

	ok = 1;

out:
	if (fd2 >= 0) {
		gem_close(fd2, reimp_handle);
		gem_close(fd2, imp_handle);
		close(fd2);
	}
	if (dmabuf_fd >= 0)
		close(dmabuf_fd);
	gem_close(fd, src_handle);
	return ok;
}

static uint32_t drm_object_property(int fd, uint32_t obj_id, uint32_t obj_type,
				    const char *name, uint64_t *value)
{
	struct drm_mode_obj_get_properties props = { .obj_id = obj_id, .obj_type = obj_type };
	uint32_t *ids, capacity, i, found = 0;
	uint64_t *values;

	if (ioctl(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &props) != 0 || !props.count_props)
		return 0;
	capacity = props.count_props;
	ids = calloc(capacity, sizeof(*ids));
	values = calloc(capacity, sizeof(*values));
	if (!ids || !values)
		goto out;
	props.props_ptr = (uintptr_t)ids;
	props.prop_values_ptr = (uintptr_t)values;
	if (ioctl(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &props) != 0 || props.count_props > capacity)
		goto out;
	for (i = 0; i < props.count_props; i++) {
		struct drm_mode_get_property gp = { .prop_id = ids[i] };

		if (ioctl(fd, DRM_IOCTL_MODE_GETPROPERTY, &gp) == 0 && strcmp(gp.name, name) == 0) {
			found = ids[i];
			if (value)
				*value = values[i];
			break;
		}
	}
out:
	free(values);
	free(ids);
	return found;
}

static uint32_t find_drm_prop_id(int fd, uint32_t obj_id, uint32_t obj_type, const char *name)
{
	return drm_object_property(fd, obj_id, obj_type, name, NULL);
}

static uint32_t find_primary_plane_id(int fd, uint32_t crtc_mask)
{
	struct drm_mode_get_plane_res pres = { 0 };
	uint32_t *ids, capacity, i, found = 0;

	if (ioctl(fd, DRM_IOCTL_MODE_GETPLANERESOURCES, &pres) != 0 || !pres.count_planes)
		return 0;
	capacity = pres.count_planes;
	ids = calloc(capacity, sizeof(*ids));
	if (!ids)
		return 0;
	pres.plane_id_ptr = (uintptr_t)ids;
	if (ioctl(fd, DRM_IOCTL_MODE_GETPLANERESOURCES, &pres) == 0 && pres.count_planes <= capacity) {
		for (i = 0; i < pres.count_planes; i++) {
			struct drm_mode_get_plane plane = { .plane_id = ids[i] };
			uint64_t type;

			if (ioctl(fd, DRM_IOCTL_MODE_GETPLANE, &plane) == 0 &&
			    (plane.possible_crtcs & crtc_mask) &&
			    drm_object_property(fd, ids[i], DRM_MODE_OBJECT_PLANE, "type", &type) &&
			    type == DRM_PLANE_TYPE_PRIMARY) {
				found = ids[i];
				break;
			}
		}
	}
	free(ids);
	return found;
}

static int64_t monotonic_ms(void)
{
	struct timespec t;

	if (clock_gettime(CLOCK_MONOTONIC, &t) != 0)
		return -1;
	return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

static int wait_drm_flip_event(int fd, int timeout_ms, uint64_t expected_cookie)
{
	struct pollfd pfd = { .fd = fd, .events = POLLIN };
	uint8_t evbuf[4096]; /* DRM's per-file event space. */
	int64_t start = monotonic_ms();
	int64_t deadline = start + timeout_ms;

	if (start < 0)
		return 0;
	for (;;) {
		int64_t now = monotonic_ms();
		size_t offset = 0;
		ssize_t n;
		int ready;

		if (now < 0 || now > deadline)
			return 0;
		ready = poll(&pfd, 1, (int)(deadline - now));
		if (ready < 0 && errno == EINTR)
			continue;
		if (ready <= 0 || !(pfd.revents & POLLIN))
			return 0;
		n = read(fd, evbuf, sizeof(evbuf));
		if (n < 0 && (errno == EINTR || errno == EAGAIN))
			continue;
		if (n <= 0)
			return 0;
		while (offset + sizeof(struct drm_event) <= (size_t)n) {
			struct drm_event ev;

			memcpy(&ev, evbuf + offset, sizeof(ev));
			if (ev.length < sizeof(ev) || ev.length > (size_t)n - offset)
				return 0;
			if (ev.type == DRM_EVENT_FLIP_COMPLETE &&
			    ev.length >= sizeof(struct drm_event_vblank)) {
				struct drm_event_vblank flip;

				memcpy(&flip, evbuf + offset, sizeof(flip));
				if (flip.user_data == expected_cookie)
					return 1;
			}
			offset += ev.length;
		}
	}
}

static int check_atomic_modeset_vblank(int fd, const struct smoke_result *r)
{
	struct drm_mode_create_dumb dumb, dumb2;
	struct drm_mode_destroy_dumb destroy;
	struct drm_mode_fb_cmd2 fb, fb2;
	struct drm_mode_create_blob blob;
	struct drm_mode_destroy_blob dblob;
	uint32_t plane_id, fb_id = 0, fb_id2 = 0, blob_id = 0;
	uint32_t p_conn_crtc, p_crtc_active, p_crtc_mode;
	uint32_t p_fb, p_crtc, p_sx, p_sy, p_sw, p_sh, p_cx, p_cy, p_cw, p_ch;
	uint32_t objs[3];
	uint32_t counts[3];
	uint32_t prop_ids[16];
	uint64_t prop_vals[16];
	struct drm_mode_atomic req;
	int ok = 0;

	if (!r->first_crtc_id || !r->first_connector_id ||
	    r->first_mode.hdisplay == 0 || r->first_mode.vdisplay == 0)
		return 0;

	plane_id = find_primary_plane_id(fd, r->crtc_mask);
	if (!plane_id)
		return 0;

	p_conn_crtc = find_drm_prop_id(fd, r->first_connector_id,
				       DRM_MODE_OBJECT_CONNECTOR, "CRTC_ID");
	p_crtc_active = find_drm_prop_id(fd, r->first_crtc_id,
					 DRM_MODE_OBJECT_CRTC, "ACTIVE");
	p_crtc_mode = find_drm_prop_id(fd, r->first_crtc_id,
				       DRM_MODE_OBJECT_CRTC, "MODE_ID");
	p_fb = find_drm_prop_id(fd, plane_id, DRM_MODE_OBJECT_PLANE, "FB_ID");
	p_crtc = find_drm_prop_id(fd, plane_id, DRM_MODE_OBJECT_PLANE, "CRTC_ID");
	p_sx = find_drm_prop_id(fd, plane_id, DRM_MODE_OBJECT_PLANE, "SRC_X");
	p_sy = find_drm_prop_id(fd, plane_id, DRM_MODE_OBJECT_PLANE, "SRC_Y");
	p_sw = find_drm_prop_id(fd, plane_id, DRM_MODE_OBJECT_PLANE, "SRC_W");
	p_sh = find_drm_prop_id(fd, plane_id, DRM_MODE_OBJECT_PLANE, "SRC_H");
	p_cx = find_drm_prop_id(fd, plane_id, DRM_MODE_OBJECT_PLANE, "CRTC_X");
	p_cy = find_drm_prop_id(fd, plane_id, DRM_MODE_OBJECT_PLANE, "CRTC_Y");
	p_cw = find_drm_prop_id(fd, plane_id, DRM_MODE_OBJECT_PLANE, "CRTC_W");
	p_ch = find_drm_prop_id(fd, plane_id, DRM_MODE_OBJECT_PLANE, "CRTC_H");
	if (!p_conn_crtc || !p_crtc_active || !p_crtc_mode || !p_fb || !p_crtc ||
	    !p_sw || !p_sh || !p_cw || !p_ch)
		return 0;

	memset(&dumb, 0, sizeof(dumb));
	dumb.width = r->first_mode.hdisplay;
	dumb.height = r->first_mode.vdisplay;
	dumb.bpp = 32;
	if (ioctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &dumb) != 0 || dumb.handle == 0)
		return 0;

	memset(&fb, 0, sizeof(fb));
	fb.width = dumb.width;
	fb.height = dumb.height;
	fb.pixel_format = NV_DRM_FORMAT_XRGB8888;
	fb.handles[0] = dumb.handle;
	fb.pitches[0] = dumb.pitch;
	if (ioctl(fd, DRM_IOCTL_MODE_ADDFB2, &fb) != 0 || fb.fb_id == 0)
		goto out_dumb;
	fb_id = fb.fb_id;

	memset(&dumb2, 0, sizeof(dumb2));
	dumb2.width = r->first_mode.hdisplay;
	dumb2.height = r->first_mode.vdisplay;
	dumb2.bpp = 32;
	if (ioctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &dumb2) != 0 || dumb2.handle == 0)
		goto out_fb;

	memset(&fb2, 0, sizeof(fb2));
	fb2.width = dumb2.width;
	fb2.height = dumb2.height;
	fb2.pixel_format = NV_DRM_FORMAT_XRGB8888;
	fb2.handles[0] = dumb2.handle;
	fb2.pitches[0] = dumb2.pitch;
	if (ioctl(fd, DRM_IOCTL_MODE_ADDFB2, &fb2) != 0 || fb2.fb_id == 0)
		goto out_dumb2;
	fb_id2 = fb2.fb_id;

	memset(&blob, 0, sizeof(blob));
	blob.data = (uint64_t)(uintptr_t)&r->first_mode;
	blob.length = sizeof(r->first_mode);
	if (ioctl(fd, DRM_IOCTL_MODE_CREATEPROPBLOB, &blob) != 0 || blob.blob_id == 0)
		goto out_fb2;
	blob_id = blob.blob_id;

	objs[0] = r->first_connector_id; counts[0] = 1;
	objs[1] = r->first_crtc_id;      counts[1] = 2;
	objs[2] = plane_id;              counts[2] = 10;

	prop_ids[0] = p_conn_crtc;   prop_vals[0] = r->first_crtc_id;
	prop_ids[1] = p_crtc_active; prop_vals[1] = 1;
	prop_ids[2] = p_crtc_mode;   prop_vals[2] = blob_id;
	prop_ids[3] = p_fb;          prop_vals[3] = fb_id;
	prop_ids[4] = p_crtc;        prop_vals[4] = r->first_crtc_id;
	prop_ids[5] = p_sx;          prop_vals[5] = 0;
	prop_ids[6] = p_sy;          prop_vals[6] = 0;
	prop_ids[7] = p_sw;          prop_vals[7] = (uint64_t)dumb.width << 16;
	prop_ids[8] = p_sh;          prop_vals[8] = (uint64_t)dumb.height << 16;
	prop_ids[9] = p_cx;          prop_vals[9] = 0;
	prop_ids[10] = p_cy;         prop_vals[10] = 0;
	prop_ids[11] = p_cw;         prop_vals[11] = dumb.width;
	prop_ids[12] = p_ch;         prop_vals[12] = dumb.height;

	/* 1. Atomic TEST_ONLY. */
	memset(&req, 0, sizeof(req));
	req.flags = DRM_MODE_ATOMIC_TEST_ONLY | DRM_MODE_ATOMIC_ALLOW_MODESET;
	req.count_objs = 3;
	req.objs_ptr = (uint64_t)(uintptr_t)objs;
	req.count_props_ptr = (uint64_t)(uintptr_t)counts;
	req.props_ptr = (uint64_t)(uintptr_t)prop_ids;
	req.prop_values_ptr = (uint64_t)(uintptr_t)prop_vals;
	if (ioctl(fd, DRM_IOCTL_MODE_ATOMIC, &req) != 0)
		goto out_blob;

	/* 2. Live atomic modeset + PAGE_FLIP_EVENT -> wait for matching cookie. */
	req.flags = DRM_MODE_ATOMIC_ALLOW_MODESET | DRM_MODE_PAGE_FLIP_EVENT;
	req.user_data = 0x11223344ULL;
	if (ioctl(fd, DRM_IOCTL_MODE_ATOMIC, &req) != 0)
		goto out_blob;
	if (!wait_drm_flip_event(fd, 1000, 0x11223344ULL))
		goto out_blob;

	/* 3. Live non-modeset atomic page flip switching to fb_id2 + PAGE_FLIP_EVENT. */
	prop_vals[3] = fb_id2;
	req.flags = DRM_MODE_PAGE_FLIP_EVENT;
	req.user_data = 0x55667788ULL;
	if (ioctl(fd, DRM_IOCTL_MODE_ATOMIC, &req) != 0)
		goto out_blob;
	if (!wait_drm_flip_event(fd, 1000, 0x55667788ULL))
		goto out_blob;

	/* 4. Atomic CRTC disable with PAGE_FLIP_EVENT (tests atomic_disable event delivery). */
	prop_vals[0] = 0; /* conn CRTC_ID = 0 */
	prop_vals[1] = 0; /* crtc ACTIVE = 0 */
	prop_vals[2] = 0; /* crtc MODE_ID = 0 */
	prop_vals[3] = 0; /* plane FB_ID = 0 */
	prop_vals[4] = 0; /* plane CRTC_ID = 0 */
	req.flags = DRM_MODE_ATOMIC_ALLOW_MODESET | DRM_MODE_PAGE_FLIP_EVENT;
	req.user_data = 0x99aabbccULL;
	if (ioctl(fd, DRM_IOCTL_MODE_ATOMIC, &req) != 0)
		goto out_blob;
	if (!wait_drm_flip_event(fd, 1000, 0x99aabbccULL))
		goto out_blob;

	ok = 1;

out_blob:
	memset(&dblob, 0, sizeof(dblob));
	dblob.blob_id = blob_id;
	(void)ioctl(fd, DRM_IOCTL_MODE_DESTROYPROPBLOB, &dblob);
out_fb2:
	(void)ioctl(fd, DRM_IOCTL_MODE_RMFB, &fb_id2);
out_dumb2:
	memset(&destroy, 0, sizeof(destroy));
	destroy.handle = dumb2.handle;
	(void)ioctl(fd, DRM_IOCTL_MODE_DESTROY_DUMB, &destroy);
out_fb:
	(void)ioctl(fd, DRM_IOCTL_MODE_RMFB, &fb_id);
out_dumb:
	memset(&destroy, 0, sizeof(destroy));
	destroy.handle = dumb.handle;
	(void)ioctl(fd, DRM_IOCTL_MODE_DESTROY_DUMB, &destroy);
	return ok;
}

static int nvkms_call(int ms_fd, uint32_t cmd, void *buf, uint32_t sz);

static int check_drm_permissions(int drm_fd, const char *ms_path, uint32_t dpy_id)
{
	struct drm_nvidia_grant_permissions_params gp;
	struct drm_nvidia_revoke_permissions_params rp;
	int perm_fd = -1, acq_fd = -1;
	uint8_t alloc_buf[1512], ap[140];
	uint32_t st = 99, dev_h = 0, acq_dev = 0, acq_pt = 0;
	int ok = 0;

	if (dpy_id == 0) /* never a guessed display ID: the caller resolves it from DRM or skips this check */
		return 0;
	perm_fd = open(ms_path, O_RDWR | O_CLOEXEC);
	acq_fd = open(ms_path, O_RDWR | O_CLOEXEC);
	if (perm_fd < 0 || acq_fd < 0)
		goto out;

	memset(alloc_buf, 0, sizeof(alloc_buf));
	memcpy(alloc_buf, "580.178.04", 11);
	if (nvkms_call(acq_fd, 0, alloc_buf, sizeof(alloc_buf)) != 0)
		goto out;
	memcpy(&st, alloc_buf + 624, 4);
	memcpy(&dev_h, alloc_buf + 628, 4);
	if (st != 0 || dev_h == 0)
		goto out;

	memset(&gp, 0, sizeof(gp));
	gp.fd = perm_fd;
	gp.dpyId = dpy_id;
	gp.type = 2u; /* MODESET */
	if (ioctl(drm_fd, DRM_IOCTL_NVIDIA_GRANT_PERMISSIONS, &gp) != 0)
		goto out;

	/* Verify the DRM-granted modeset fd is properly typed and acquirable via NVKMS. */
	memset(ap, 0, sizeof(ap));
	memcpy(ap + 0, &perm_fd, 4);
	if (nvkms_call(acq_fd, 41, ap, sizeof(ap)) != 0)
		goto out;
	memcpy(&acq_dev, ap + 4, 4);
	memcpy(&acq_pt, ap + 8, 4);
	if (acq_dev != dev_h || acq_pt != 2u)
		goto out;

	memset(&rp, 0, sizeof(rp));
	rp.dpyId = dpy_id;
	rp.type = 2u;
	if (ioctl(drm_fd, DRM_IOCTL_NVIDIA_REVOKE_PERMISSIONS, &rp) != 0)
		goto out;

	ok = 1;
out:
	if (acq_fd >= 0)
		close(acq_fd);
	if (perm_fd >= 0)
		close(perm_fd);
	return ok;
}

static int nvkms_call(int ms_fd, uint32_t cmd, void *buf, uint32_t sz)
{
	struct nv_rs_nvkms_ioctl_params req;

	memset(&req, 0, sizeof(req));
	req.cmd = cmd;
	req.size = sz;
	req.address = (uint64_t)(uintptr_t)buf;
	return ioctl(ms_fd, NVKMS_IOCTL_IOWR, &req);
}

/* Physical GPUs: the first connector is often an unconnected DP/eDP, unlike the always-connected virtual DP of a
 * headless device. Returns the first connector handle whose dpy reports connected, or 0. */
static uint32_t nvkms_first_connected_conn(int ms_fd, uint32_t dev_h, uint32_t disp_h, uint32_t nconns)
{
	uint8_t sbuf[44], *dbuf = calloc(1, 37160);
	uint32_t h, found = 0;

	if (!dbuf)
		return 0;
	for (h = 1; h <= nconns && !found; h++) {
		uint32_t dpy = 0;

		memset(sbuf, 0, sizeof(sbuf));
		memcpy(sbuf + 0, &dev_h, 4);
		memcpy(sbuf + 4, &disp_h, 4);
		memcpy(sbuf + 8, &h, 4);
		if (nvkms_call(ms_fd, 3, sbuf, sizeof(sbuf)) != 0)
			continue;
		memcpy(&dpy, sbuf + 12, 4);
		memset(dbuf, 0, 37160);
		memcpy(dbuf + 0, &dev_h, 4);
		memcpy(dbuf + 4, &disp_h, 4);
		memcpy(dbuf + 8, &dpy, 4);
		if (nvkms_call(ms_fd, 6, dbuf, 37160) == 0 && dbuf[0x818 + 0x084] == 1)
			found = h;
	}
	free(dbuf);
	return found;
}

/* PCI devices root; a variable only so a test can point it at a temporary tree */
static const char *pci_devices_root = "/sys/bus/pci/devices";

/* NVIDIA display-class PCI functions (vendor 0x10de, class 0x03xxxx); -1 when anything could not be read */
static int count_nvidia_display_functions(const char *root)
{
	DIR *d = opendir(root);
	struct dirent *e;
	int n = 0;

	if (!d)
		return -1;
	for (;;) {
		char path[512], vendor[32], cls[32];
		FILE *f;
		unsigned long v, c;
		char *end;

		errno = 0;
		e = readdir(d);
		if (!e)
			break;
		if (e->d_name[0] == '.')
			continue;
		snprintf(path, sizeof(path), "%s/%s/vendor", root, e->d_name);
		f = fopen(path, "r");
		if (!f || !fgets(vendor, sizeof(vendor), f)) {
			if (f)
				fclose(f);
			goto bad;
		}
		fclose(f);
		v = strtoul(vendor, &end, 16);
		if (end == vendor)
			goto bad;
		if (v != 0x10de)
			continue;
		snprintf(path, sizeof(path), "%s/%s/class", root, e->d_name);
		f = fopen(path, "r");
		if (!f || !fgets(cls, sizeof(cls), f)) {
			if (f)
				fclose(f);
			goto bad;
		}
		fclose(f);
		c = strtoul(cls, &end, 16);
		if (end == cls)
			goto bad;
		if ((c >> 16) == 0x03)
			n++;
	}
	if (errno)
		goto bad;
	closedir(d);
	return n;
bad:
	closedir(d);
	return -1;
}

/*
 * The gate in front of the live NVKMS part (modeset, permission grant). NVKMS device 0 cannot be tied to a DRM
 * node, so the part runs only for the bare run (no --card, --connector or node argument) and only for one of two
 * pairs: the virtual device (GET_DEV_INFO answered gpu_id 0) with no NVIDIA display function on the PCI bus, or a
 * real GPU (known, nonzero gpu_id) with exactly one. Anything else, including a census that could not be read
 * completely, is refused.
 */
static const char *live_nvkms_refusal(const struct smoke_result *r, int named, int nvidia_gpus)
{
	if (named)
		return "NVKMS is not covered for a named card, connector or node (NVKMS device 0 cannot be tied to it)";
	if (!r->open_drm)
		return "the DRM node was not opened";
	if (!r->gpu_id_known)
		return "GET_DEV_INFO failed on the DRM node";
	if (nvidia_gpus < 0)
		return "the PCI devices could not be read completely";
	if (virtual_device(r))
		return nvidia_gpus == 0 ? NULL : "the virtual device, but an NVIDIA display function is on the PCI bus";
	return nvidia_gpus == 1 ? NULL : "a real GPU, but the NVIDIA display functions on the PCI bus are not exactly one";
}

static int check_modeset_ioctl(const char *override_path, int drm_fd,
			       struct smoke_result *r)
{
	const char *candidates[3];
	size_t n = 0;
	size_t i;
	int ms_fd = -1, ms_fd2 = -1;
	int surf_grant_fd = -1, perm_grant_fd = -1, sg_grant_fd = -1, ev_fd = -1;
	int dmabuf_fd = -1;
	uint32_t drm_gem_handle = 0;
	uint32_t dev_h = 0, dev_h2 = 0, disp_h = 0, dpy_id = 0, conn_h = 0;
	uint32_t surf_h = 0, acq_surf_h = 0, fifo_h = 0, sg_h = 0, acq_sg_h = 0;
	uint32_t vbsync_h = 0, vbsem_h = 0;
	int ok = 0;
	int fail_stage = 0;
	(void)fail_stage;
#define MS_FAIL(stage) do { fail_stage = (stage); fprintf(stderr, "modeset_ioctl failed at stage %d (errno=%d)\n", (stage), errno); goto out; } while (0)

	if (override_path && override_path[0] != '\0') {
		candidates[n++] = override_path;
	} else {
		candidates[n++] = "/dev/nvidia-rs-modeset";
		candidates[n++] = "/dev/nvidia-modeset";
	}

	for (i = 0; i < n; i++) {
		ms_fd = open(candidates[i], O_RDWR | O_CLOEXEC);
		if (ms_fd >= 0) {
			strncpy(r->modeset_path, candidates[i],
				sizeof(r->modeset_path) - 1);
			r->modeset_path[sizeof(r->modeset_path) - 1] = '\0';
			break;
		}
	}
	if (ms_fd < 0)
		return 0;

	/* 1. ALLOC_DEVICE (cmd 0, 1512 B) exact 580 layout:
	 * req: versionString[32] @ +0x00, deviceId @ +0x20, migDevice @ +0x24.
	 * reply @ +0x270 (624): status(+0), devHandle(+4), subdevMask(+8),
	 * numHeads(+12), numDisps(+16), dispHandles[8](+20). */
	{
		uint8_t buf[1512];
		uint32_t st = 99, nh = 0, nd = 0;

		memset(buf, 0, sizeof(buf));
		memcpy(buf, "580.178.04", 11);
		if (nvkms_call(ms_fd, 0, buf, sizeof(buf)) != 0)
			MS_FAIL(1);
		memcpy(&st, buf + 624, 4);
		memcpy(&dev_h, buf + 628, 4);
		memcpy(&nh, buf + 636, 4);
		memcpy(&nd, buf + 640, 4);
		memcpy(&disp_h, buf + 644, 4);
		if (st != 0 || dev_h == 0 || nh < 1 || nd < 1 || disp_h == 0)
			MS_FAIL(2);
	}

	/* Second client fd for cross-fd surface/permissions/swap-group sharing. */
	ms_fd2 = open(r->modeset_path, O_RDWR | O_CLOEXEC);
	if (ms_fd2 < 0)
		MS_FAIL(3);
	{
		uint8_t buf[1512];
		uint32_t st = 99;

		memset(buf, 0, sizeof(buf));
		memcpy(buf, "580.178.04", 11);
		if (nvkms_call(ms_fd2, 0, buf, sizeof(buf)) != 0)
			MS_FAIL(4);
		memcpy(&st, buf + 624, 4);
		memcpy(&dev_h2, buf + 628, 4);
		if (st != 0 || dev_h2 == 0)
			MS_FAIL(5);
	}

	/* 2. QUERY_DISP (cmd 2, 172 B) & 3. QUERY_CONNECTOR_STATIC/DYNAMIC (cmds 3, 4). */
	{
		uint8_t buf[172], sbuf[44], dbuf[20];
		uint32_t valid_dpys = 0, nconns = 0, rep_dpy = 0;

		memset(buf, 0, sizeof(buf));
		memcpy(buf + 0, &dev_h, 4);
		memcpy(buf + 4, &disp_h, 4);
		if (nvkms_call(ms_fd, 2, buf, sizeof(buf)) != 0)
			MS_FAIL(6);
		memcpy(&valid_dpys, buf + 8, 4);
		memcpy(&nconns, buf + 24, 4);
		memcpy(&conn_h, buf + 28, 4);
		if (valid_dpys == 0 || nconns < 1 || conn_h == 0)
			MS_FAIL(7);
		if (!virtual_device(r)) {
			uint32_t c = nvkms_first_connected_conn(ms_fd, dev_h, disp_h, nconns);

			if (c)
				conn_h = c;
		}

		memset(sbuf, 0, sizeof(sbuf));
		memcpy(sbuf + 0, &dev_h, 4);
		memcpy(sbuf + 4, &disp_h, 4);
		memcpy(sbuf + 8, &conn_h, 4);
		if (nvkms_call(ms_fd, 3, sbuf, sizeof(sbuf)) != 0)
			MS_FAIL(8);
		memcpy(&rep_dpy, sbuf + 12, 4);
		{
			uint32_t ctype = 99u, sigfmt = 99u;

			memcpy(&ctype, sbuf + 12 + 12, 4);
			memcpy(&sigfmt, sbuf + 12 + 20, 4);
			/* Stock 580: virtual DP is NVKMS_CONNECTOR_TYPE_DP (0) and
			 * NVKMS_CONNECTOR_SIGNAL_FORMAT_DP (3), isDP=1, isLvds=0. */
			if (rep_dpy == 0 || (valid_dpys & rep_dpy) != rep_dpy ||
			    (virtual_device(r) &&
			     (sbuf[12 + 4] != 1 || sbuf[12 + 5] != 0 ||
			      ctype != 0u || sigfmt != 3u)))
				MS_FAIL(9);
		}
		dpy_id = rep_dpy;

		memset(dbuf, 0, sizeof(dbuf));
		memcpy(dbuf + 0, &dev_h, 4);
		memcpy(dbuf + 4, &disp_h, 4);
		memcpy(dbuf + 8, &conn_h, 4);
		if (nvkms_call(ms_fd, 4, dbuf, sizeof(dbuf)) != 0 || dbuf[12] != 1)
			MS_FAIL(10);
	}

	/* 4. QUERY_DPY_STATIC_DATA (cmd 5, 92 B) & QUERY_DPY_DYNAMIC_DATA (cmd 6, 37160 B). */
	{
		uint8_t sbuf[92];
		uint32_t rep_conn = 0;
		uint8_t *dbuf;
		uint32_t connected = 0;
		uint16_t edid_sz = 0;

		memset(sbuf, 0, sizeof(sbuf));
		memcpy(sbuf + 0, &dev_h, 4);
		memcpy(sbuf + 4, &disp_h, 4);
		memcpy(sbuf + 8, &dpy_id, 4);
		if (nvkms_call(ms_fd, 5, sbuf, sizeof(sbuf)) != 0)
			MS_FAIL(11);
		memcpy(&rep_conn, sbuf + 12, 4);
		if (rep_conn != conn_h)
			MS_FAIL(12);

		dbuf = calloc(1, 37160);
		if (!dbuf)
			MS_FAIL(13);
		memcpy(dbuf + 0, &dev_h, 4);
		memcpy(dbuf + 4, &disp_h, 4);
		memcpy(dbuf + 8, &dpy_id, 4);
		if (nvkms_call(ms_fd, 6, dbuf, 37160) != 0) {
			free(dbuf);
			MS_FAIL(14);
		}
		{
			uint32_t max_pclk_khz = 0;
			uint8_t conn_b = dbuf[0x818 + 0x084];
			uint8_t edid_valid = dbuf[0x818 + 0x0d0];

			memcpy(&max_pclk_khz, dbuf + 0x818 + 0x080, 4);
			memcpy(&edid_sz, dbuf + 0x818 + 0x0ce, 2);
			free(dbuf);
			if (max_pclk_khz < 100000u || conn_b != 1 || edid_valid != 1 ||
			    edid_sz < 128) {
				fprintf(stderr, "stage 15: max_pclk_khz=%u connected=%u edid_valid=%u edid_size=%u\n",
					max_pclk_khz, conn_b, edid_valid, edid_sz);
				MS_FAIL(15);
			}
			(void)connected;
		}
	}

	/* 5. VALIDATE_MODE_INDEX (cmd 7, 720 B) & VALIDATE_MODE (cmd 8, 640 B). */
	{
		uint8_t mbuf[720], mbuf1[720], mbuf_end[720], vbuf[640];
		uint32_t idx0 = 0, idx1 = 1, idx_end = 99;
		uint16_t hv0 = 0, vv0 = 0, hv1 = 0, vv1 = 0;

		/* Stock 580: modeIndex is at req+188 (+0xbc); reply at +0xd0 has
		 * +0 end, +1 valid, +8 NvModeTimings (hVisible @ +12 u16, vVisible @ +22 u16). */
		memset(mbuf, 0, sizeof(mbuf));
		memcpy(mbuf + 0, &dev_h, 4);
		memcpy(mbuf + 4, &disp_h, 4);
		memcpy(mbuf + 8, &dpy_id, 4);
		memcpy(mbuf + 188, &idx0, 4);
		if (nvkms_call(ms_fd, 7, mbuf, sizeof(mbuf)) != 0)
			MS_FAIL(16);
		memcpy(&hv0, mbuf + 0xd0 + 8 + 12, 2);
		memcpy(&vv0, mbuf + 0xd0 + 8 + 22, 2);
		if (mbuf[0xd0 + 0] != 0 || mbuf[0xd0 + 1] != 1 ||
		    (virtual_device(r) ? (hv0 != 1920 || vv0 != 1080) : (hv0 == 0 || vv0 == 0))) /* real panel: its own mode 0 */
			MS_FAIL(17);

		/* Verify a second distinct index (1) and end-of-list (99). */
		memset(mbuf1, 0, sizeof(mbuf1));
		memcpy(mbuf1 + 0, &dev_h, 4);
		memcpy(mbuf1 + 4, &disp_h, 4);
		memcpy(mbuf1 + 8, &dpy_id, 4);
		memcpy(mbuf1 + 188, &idx1, 4);
		if (nvkms_call(ms_fd, 7, mbuf1, sizeof(mbuf1)) != 0)
			MS_FAIL(16);
		memcpy(&hv1, mbuf1 + 0xd0 + 8 + 12, 2);
		memcpy(&vv1, mbuf1 + 0xd0 + 8 + 22, 2);
		if (mbuf1[0xd0 + 0] != 0 || mbuf1[0xd0 + 1] != 1 ||
		    hv1 == 0 || vv1 == 0 ||
		    memcmp(mbuf + 0xd0 + 8, mbuf1 + 0xd0 + 8, 48) == 0)
			MS_FAIL(17);

		memset(mbuf_end, 0, sizeof(mbuf_end));
		memcpy(mbuf_end + 0, &dev_h, 4);
		memcpy(mbuf_end + 4, &disp_h, 4);
		memcpy(mbuf_end + 8, &dpy_id, 4);
		memcpy(mbuf_end + 188, &idx_end, 4);
		if (nvkms_call(ms_fd, 7, mbuf_end, sizeof(mbuf_end)) != 0 ||
		    mbuf_end[0xd0 + 0] != 1 || mbuf_end[0xd0 + 1] != 0)
			MS_FAIL(17);

		/* Validate mode timing copied directly from VALIDATE_MODE_INDEX reply. */
		memset(vbuf, 0, sizeof(vbuf));
		memcpy(vbuf + 0, &dev_h, 4);
		memcpy(vbuf + 4, &disp_h, 4);
		memcpy(vbuf + 8, &dpy_id, 4);
		memcpy(vbuf + 0xc0, mbuf + 0xd0 + 8, 48);
		if (nvkms_call(ms_fd, 8, vbuf, sizeof(vbuf)) != 0 || vbuf[0x120] != 1)
			MS_FAIL(18);
	}

	/* 6. Real PRIME DMA-BUF -> REGISTER_SURFACE (17), GRANT (19), ACQUIRE (20), RELEASE (21). */
	if (drm_fd >= 0) {
		struct drm_nvidia_gem_alloc_nvkms_memory_params alloc_p;
		struct drm_prime_handle prime_exp;
		uint8_t rbuf[152], gbuf[16], abuf[12], lbuf[12];
		uint32_t pitch = 1024, w = 256, h = 256, layout = 1, fmt = 4;
		uint64_t off = 0, sz = 262144ULL;
		uint32_t acq_dev = 0;

		memset(&alloc_p, 0, sizeof(alloc_p));
		alloc_p.memory_size = sz;
		if (ioctl(drm_fd, DRM_IOCTL_NVIDIA_GEM_ALLOC_NVKMS_MEMORY, &alloc_p) != 0 ||
		    alloc_p.handle == 0)
			MS_FAIL(19);
		drm_gem_handle = alloc_p.handle;

		memset(&prime_exp, 0, sizeof(prime_exp));
		prime_exp.handle = drm_gem_handle;
		prime_exp.flags = DRM_CLOEXEC | DRM_RDWR;
		prime_exp.fd = -1;
		if (ioctl(drm_fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime_exp) != 0 ||
		    prime_exp.fd < 0)
			MS_FAIL(20);
		dmabuf_fd = prime_exp.fd;

		memset(rbuf, 0, sizeof(rbuf));
		memcpy(rbuf + 0, &dev_h, 4);
		rbuf[4] = 1; /* useFd = 1 */
		memcpy(rbuf + 16, &dmabuf_fd, 4);
		memcpy(rbuf + 24, &off, 8);
		memcpy(rbuf + 32, &pitch, 4);
		memcpy(rbuf + 40, &sz, 8);
		memcpy(rbuf + 112, &w, 4);
		memcpy(rbuf + 116, &h, 4);
		memcpy(rbuf + 120, &layout, 4);
		memcpy(rbuf + 124, &fmt, 4);
		if (nvkms_call(ms_fd, 17, rbuf, sizeof(rbuf)) != 0)
			MS_FAIL(21);
		memcpy(&surf_h, rbuf + 144, 4);
		if (surf_h == 0)
			MS_FAIL(22);

		surf_grant_fd = open(r->modeset_path, O_RDWR | O_CLOEXEC);
		if (surf_grant_fd < 0)
			MS_FAIL(23);
		memset(gbuf, 0, sizeof(gbuf));
		memcpy(gbuf + 0, &dev_h, 4);
		memcpy(gbuf + 4, &surf_h, 4);
		memcpy(gbuf + 8, &surf_grant_fd, 4);
		if (nvkms_call(ms_fd, 19, gbuf, sizeof(gbuf)) != 0)
			MS_FAIL(24);

		memset(abuf, 0, sizeof(abuf));
		memcpy(abuf + 0, &surf_grant_fd, 4);
		if (nvkms_call(ms_fd2, 20, abuf, sizeof(abuf)) != 0)
			MS_FAIL(25);
		memcpy(&acq_dev, abuf + 4, 4);
		memcpy(&acq_surf_h, abuf + 8, 4);
		if (acq_dev != dev_h2 || acq_surf_h == 0)
			MS_FAIL(26);

		memset(lbuf, 0, sizeof(lbuf));
		memcpy(lbuf + 0, &dev_h2, 4);
		memcpy(lbuf + 4, &acq_surf_h, 4);
		if (nvkms_call(ms_fd2, 21, lbuf, sizeof(lbuf)) != 0)
			MS_FAIL(27);
	}

	/* 7. GRAB_OWNERSHIP (38) -> SET_MODE validate-only (9, exact +0x04 commit / +0x08 mask)
	 * -> DECLARE_EVENT_INTEREST (33) -> FLIP authorization & honest EOPNOTSUPP (15). */
	{
		uint8_t own[8], evi[8], flp[3112], ev[48];
		uint8_t *sm;
		uint32_t disps_mask = 1u, mask = 0x3fu, nfh = 1u;
		uint8_t flip_head_buf[64];
		uint64_t p_fh = (uint64_t)(uintptr_t)flip_head_buf;

		memset(own, 0, sizeof(own));
		memcpy(own + 0, &dev_h, 4);
		if (nvkms_call(ms_fd, 38, own, sizeof(own)) != 0)
			MS_FAIL(28);

		sm = calloc(1, 171936);
		if (!sm)
			MS_FAIL(29);
		/* Unauthorized non-owner ms_fd2 must fail SET_MODE with EPERM. */
		memcpy(sm + 0, &dev_h2, 4);
		sm[4] = 0;
		memcpy(sm + 8, &disps_mask, 4);
		if (nvkms_call(ms_fd2, 9, sm, 171936) == 0 || errno != EPERM) {
			free(sm);
			MS_FAIL(30);
		}
		/* Authorized owner gets honest ENODEV without physical display channels (or 0 if live). */
		memcpy(sm + 0, &dev_h, 4);
		sm[4] = 0;
		if (nvkms_call(ms_fd, 9, sm, 171936) != 0 && errno != ENODEV) {
			free(sm);
			MS_FAIL(31);
		}
		sm[4] = 1;
		if (nvkms_call(ms_fd, 9, sm, 171936) != 0 && errno != ENODEV) {
			free(sm);
			MS_FAIL(31);
		}
		free(sm);

		/* Event interest subscription succeeds for valid mask and for clearing to 0. */
		memset(evi, 0, sizeof(evi));
		memcpy(evi + 0, &mask, 4);
		if (nvkms_call(ms_fd, 33, evi, sizeof(evi)) != 0)
			MS_FAIL(32);
		memset(evi, 0, sizeof(evi));
		if (nvkms_call(ms_fd, 33, evi, sizeof(evi)) != 0)
			MS_FAIL(32);

		/* Unauthorized non-owner ms_fd2 must fail FLIP with EPERM. */
		memset(flip_head_buf, 0, sizeof(flip_head_buf));
		memset(flp, 0, sizeof(flp));
		memcpy(flp + 0, &dev_h2, 4);
		memcpy(flp + 0x08, &p_fh, 8);
		memcpy(flp + 0x10, &nfh, 4);
		flp[0x14] = 1;
		if (nvkms_call(ms_fd2, 15, flp, sizeof(flp)) == 0 || errno != EPERM)
			MS_FAIL(33);

		/* Owner ms_fd gets honest ENODEV without physical display channels (or 0 if live). */
		memcpy(flp + 0, &dev_h, 4);
		if (nvkms_call(ms_fd, 15, flp, sizeof(flp)) != 0 && errno != ENODEV)
			MS_FAIL(34);

		/* GET_NEXT_EVENT with no pending events succeeds with valid = 0. */
		memset(ev, 0, sizeof(ev));
		if (nvkms_call(ms_fd, 32, ev, sizeof(ev)) != 0 || ev[8] != 0)
			MS_FAIL(35);
	}

	/* 8. Cursor (10 EOPNOTSUPP, 11 live), LUT (12,13 EOPNOTSUPP), IdleBase (14),
	 * DynDpy (16), LayerPos (37), CRC32 (43 supported=0). */
	{
		uint8_t cur[52], mcur[20], lut[72], clut[20], idle[36], ddpy[20], crc[36];
		uint8_t *lpos;
		uint32_t head = 0, hmask = 1u;
		int16_t cx = 64, cy = 48;

		memset(cur, 0, sizeof(cur));
		memcpy(cur + 0, &dev_h, 4);
		memcpy(cur + 4, &disp_h, 4);
		memcpy(cur + 8, &head, 4);
		memcpy(cur + 12, &surf_h, 4);
		if (nvkms_call(ms_fd, 10, cur, sizeof(cur)) != 0 && errno != ENODEV)
			MS_FAIL(37);

		/* Unauthorized non-owner ms_fd2 must fail MOVE_CURSOR with EPERM. */
		memset(mcur, 0, sizeof(mcur));
		memcpy(mcur + 0, &dev_h2, 4);
		memcpy(mcur + 4, &disp_h, 4);
		memcpy(mcur + 8, &head, 4);
		memcpy(mcur + 12, &cx, 2);
		memcpy(mcur + 14, &cy, 2);
		if (nvkms_call(ms_fd2, 11, mcur, sizeof(mcur)) == 0 || errno != EPERM)
			MS_FAIL(38);

		/* The owner can move the cursor, or get EOPNOTSUPP without CursorImm. */
		memcpy(mcur + 0, &dev_h, 4);
		if (nvkms_call(ms_fd, 11, mcur, sizeof(mcur)) != 0 && errno != EOPNOTSUPP)
			MS_FAIL(38);

		memset(lut, 0, sizeof(lut));
		memcpy(lut + 0, &dev_h, 4);
		memcpy(lut + 4, &disp_h, 4);
		memcpy(lut + 8, &head, 4);
		if (nvkms_call(ms_fd, 12, lut, sizeof(lut)) != 0 && errno != ENODEV)
			MS_FAIL(39);

		memset(clut, 0, sizeof(clut));
		memcpy(clut + 0, &dev_h, 4);
		memcpy(clut + 4, &disp_h, 4);
		memcpy(clut + 8, &head, 4);
		if (nvkms_call(ms_fd, 13, clut, sizeof(clut)) != 0 && errno != ENODEV)
			MS_FAIL(40);

		memset(idle, 0, sizeof(idle));
		memcpy(idle + 0, &dev_h, 4);
		memcpy(idle + 4, &hmask, 4); /* subDevicesPerHead[0]; reply stopSubDevicesPerHead[] at +20 */
		memset(idle + 20, 0xaa, 16);
		/* Stock 580 succeeds whether or not the heads idle; the reply (stop bit per head) is at +20. */
		{
			struct timespec ts0, ts1;
			int idle_rc;

			clock_gettime(CLOCK_MONOTONIC, &ts0);
			idle_rc = nvkms_call(ms_fd, 14, idle, sizeof(idle));
			clock_gettime(CLOCK_MONOTONIC, &ts1);
			/* Timestamps share CLOCK_MONOTONIC with tools/vm/window_chan_sampler.c. */
			fprintf(stderr, "IDLE_BASE_CHANNEL start_ns=%lld end_ns=%lld rc=%d stop=%u,%u,%u,%u\n",
				(long long)ts0.tv_sec * 1000000000LL + ts0.tv_nsec,
				(long long)ts1.tv_sec * 1000000000LL + ts1.tv_nsec, idle_rc,
				((uint32_t *)(idle + 20))[0], ((uint32_t *)(idle + 20))[1],
				((uint32_t *)(idle + 20))[2], ((uint32_t *)(idle + 20))[3]);
			if (idle_rc != 0)
				MS_FAIL(41);
		}
		{
			uint32_t stop[4], i;

			memcpy(stop, idle + 20, sizeof(stop));
			/* Nothing is queued here, so a head still busy after 2 s is a wedged channel. */
			for (i = 0; i < 4; i++)
				if (stop[i] != 0)
					MS_FAIL(41);
		}

		memset(ddpy, 0, sizeof(ddpy));
		memcpy(ddpy + 0, &dev_h, 4);
		memcpy(ddpy + 4, &disp_h, 4);
		memcpy(ddpy + 8, &dpy_id, 4);
		if (nvkms_call(ms_fd, 16, ddpy, sizeof(ddpy)) != 0)
			MS_FAIL(42);

		lpos = calloc(1, 1196);
		if (!lpos)
			MS_FAIL(43);
		memcpy(lpos + 0, &dev_h, 4);
		memcpy(lpos + 4, &hmask, 4);
		memcpy(lpos + 8, &hmask, 4);
		if (nvkms_call(ms_fd, 37, lpos, 1196) != 0 && errno != ENODEV) {
			free(lpos);
			MS_FAIL(44);
		}
		free(lpos);

		memset(crc, 0, sizeof(crc));
		memcpy(crc + 0, &dev_h, 4);
		memcpy(crc + 4, &disp_h, 4);
		memcpy(crc + 8, &head, 4);
		if (nvkms_call(ms_fd, 43, crc, sizeof(crc)) != 0 ||
		    crc[16] != 0 || crc[24] != 0 || crc[32] != 0)
			MS_FAIL(45);
	}

	/* 9. DPY & DISP Attributes (22..27) + 3DVision (35,36). */
	{
		uint8_t sbuf[32], gbuf[24], vbuf[40], td1[32], td2[24];
		uint32_t dpy_attr = 10u, disp_attr = 1u;
		int64_t set_v = 128, got_v = 0, min_v = 0, max_v = 0;

		memset(sbuf, 0, sizeof(sbuf));
		memcpy(sbuf + 0, &dev_h, 4);
		memcpy(sbuf + 4, &disp_h, 4);
		memcpy(sbuf + 8, &dpy_id, 4);
		memcpy(sbuf + 12, &dpy_attr, 4);
		memcpy(sbuf + 16, &set_v, 8);
		if (nvkms_call(ms_fd, 22, sbuf, sizeof(sbuf)) == 0 || errno != ENODEV)
			MS_FAIL(46);

		memset(gbuf, 0, sizeof(gbuf));
		memcpy(gbuf + 0, &dev_h, 4);
		memcpy(gbuf + 4, &disp_h, 4);
		memcpy(gbuf + 8, &dpy_id, 4);
		memcpy(gbuf + 12, &dpy_attr, 4);
		if (nvkms_call(ms_fd, 23, gbuf, sizeof(gbuf)) != 0)
			MS_FAIL(47);
		memcpy(&got_v, gbuf + 16, 8);
		if (virtual_device(r) && got_v != 0) /* a real connector may report a live value */
			MS_FAIL(48);

		memset(vbuf, 0, sizeof(vbuf));
		memcpy(vbuf + 0, &dev_h, 4);
		memcpy(vbuf + 4, &disp_h, 4);
		memcpy(vbuf + 8, &dpy_id, 4);
		memcpy(vbuf + 12, &dpy_attr, 4);
		if (nvkms_call(ms_fd, 24, vbuf, sizeof(vbuf)) != 0)
			MS_FAIL(49);
		{
			uint32_t vtype = 0;

			memcpy(&vtype, vbuf + 20, 4);
			memcpy(&min_v, vbuf + 24, 8);
			memcpy(&max_v, vbuf + 32, 8);
			/* Stock NvKmsAttributeValidValuesCommonReply: readable=1, writable=1,
			 * type=NV_KMS_ATTRIBUTE_TYPE_RANGE (3), min=-1024, max=1023. */
			if (vbuf[16] != 1 || vbuf[17] != 1 || vtype != 3u ||
			    min_v != -1024 || max_v != 1023)
				MS_FAIL(50);
		}
		/* Stock DIGITAL_SIGNAL (attr 19) returns DISPLAYPORT (2) on virtual DP. */
		{
			uint32_t ds_attr = 19u;

			memset(gbuf, 0, sizeof(gbuf));
			memcpy(gbuf + 0, &dev_h, 4);
			memcpy(gbuf + 4, &disp_h, 4);
			memcpy(gbuf + 8, &dpy_id, 4);
			memcpy(gbuf + 12, &ds_attr, 4);
			if (nvkms_call(ms_fd, 23, gbuf, sizeof(gbuf)) != 0)
				MS_FAIL(47);
			memcpy(&got_v, gbuf + 16, 8);
			if (virtual_device(r) && got_v != 2) /* HDMI reports TMDS, not DP */
				MS_FAIL(48);
		}

		set_v = 42;
		memset(sbuf, 0, sizeof(sbuf));
		memcpy(sbuf + 0, &dev_h, 4);
		memcpy(sbuf + 4, &disp_h, 4);
		memcpy(sbuf + 8, &disp_attr, 4);
		memcpy(sbuf + 16, &set_v, 8);
		if (nvkms_call(ms_fd, 25, sbuf, sizeof(sbuf)) == 0 || errno != ENODEV)
			MS_FAIL(51);

		memset(gbuf, 0, sizeof(gbuf));
		memcpy(gbuf + 0, &dev_h, 4);
		memcpy(gbuf + 4, &disp_h, 4);
		memcpy(gbuf + 8, &disp_attr, 4);
		if (nvkms_call(ms_fd, 26, gbuf, sizeof(gbuf)) != 0)
			MS_FAIL(52);
		memcpy(&got_v, gbuf + 16, 8);
		if (got_v != 0)
			MS_FAIL(53);

		memset(vbuf, 0, sizeof(vbuf));
		memcpy(vbuf + 0, &dev_h, 4);
		memcpy(vbuf + 4, &disp_h, 4);
		memcpy(vbuf + 8, &disp_attr, 4);
		if (nvkms_call(ms_fd, 27, vbuf, sizeof(vbuf)) != 0)
			MS_FAIL(54);

		memset(td1, 0, sizeof(td1));
		memcpy(td1 + 0, &dev_h, 4);
		memcpy(td1 + 4, &disp_h, 4);
		if (nvkms_call(ms_fd, 35, td1, sizeof(td1)) == 0 || errno != ENODEV)
			MS_FAIL(55);

		memset(td2, 0, sizeof(td2));
		memcpy(td2 + 0, &dev_h, 4);
		memcpy(td2 + 4, &disp_h, 4);
		if (nvkms_call(ms_fd, 36, td2, sizeof(td2)) == 0 || errno != ENODEV)
			MS_FAIL(56);
	}

	/* 10. Permissions (40,41,42), Deferred FIFO (44,45), SwapGroups (46..53). */
	{
		uint8_t gp[144], ap[140], rp[144], rf[12], uf[12];
		uint8_t asg[40], gsg[16], acsg[12], rsg[12], fsg[12], clip[32];
		uint8_t *jsg, *lsg;
		uint32_t ptype = 2u, tmask = 0x0eu, acq_dev = 0, acq_pt = 0;
		uint32_t hmask = 1u, nclips = 2u;

		/* Unauthorized non-owner ms_fd2 must be rejected with EPERM on GRANT_PERMISSIONS. */
		perm_grant_fd = open(r->modeset_path, O_RDWR | O_CLOEXEC);
		if (perm_grant_fd < 0)
			MS_FAIL(57);
		memset(gp, 0, sizeof(gp));
		memcpy(gp + 0, &perm_grant_fd, 4);
		memcpy(gp + 4, &dev_h2, 4);
		memcpy(gp + 8, &ptype, 4);
		gp[12] = 0x03u;
		if (nvkms_call(ms_fd2, 40, gp, sizeof(gp)) == 0 || errno != EPERM)
			MS_FAIL(58);

		/* Owner ms_fd grants MODESET with exact payload byte 0 = 0x03, upper bytes 0. */
		memcpy(gp + 4, &dev_h, 4);
		if (nvkms_call(ms_fd, 40, gp, sizeof(gp)) != 0)
			MS_FAIL(58);

		memset(ap, 0, sizeof(ap));
		memcpy(ap + 0, &perm_grant_fd, 4);
		if (nvkms_call(ms_fd2, 41, ap, sizeof(ap)) != 0)
			MS_FAIL(59);
		memcpy(&acq_dev, ap + 4, 4);
		memcpy(&acq_pt, ap + 8, 4);
		if (acq_dev != dev_h2 || acq_pt != 2u || ap[12] != 0x03u || ap[16] != 0x00u)
			MS_FAIL(60);

		/* Type-mask revoke ignores explicit payload bytes. */
		memset(rp, 0, sizeof(rp));
		memcpy(rp + 0, &dev_h, 4);
		memcpy(rp + 4, &tmask, 4);
		rp[8] = 0x99u;
		if (nvkms_call(ms_fd, 42, rp, sizeof(rp)) != 0)
			MS_FAIL(61);

		if (surf_h != 0) {
			memset(rf, 0, sizeof(rf));
			memcpy(rf + 0, &dev_h, 4);
			memcpy(rf + 4, &surf_h, 4);
			/* Deferred request FIFO requires hardware consumer -> honest EOPNOTSUPP. */
			if (nvkms_call(ms_fd, 44, rf, sizeof(rf)) == 0 || errno != EOPNOTSUPP)
				MS_FAIL(62);
			(void)uf;
			(void)fifo_h;
		}

		memset(asg, 0, sizeof(asg));
		memcpy(asg + 0, &dev_h, 4);
		memcpy(asg + 4, &hmask, 4);
		if (nvkms_call(ms_fd, 46, asg, sizeof(asg)) != 0)
			MS_FAIL(65);
		memcpy(&sg_h, asg + 36, 4);
		if (sg_h == 0)
			MS_FAIL(66);

		sg_grant_fd = open(r->modeset_path, O_RDWR | O_CLOEXEC);
		if (sg_grant_fd < 0)
			MS_FAIL(67);
		memset(gsg, 0, sizeof(gsg));
		memcpy(gsg + 0, &dev_h, 4);
		memcpy(gsg + 4, &sg_h, 4);
		memcpy(gsg + 8, &sg_grant_fd, 4);
		if (nvkms_call(ms_fd, 51, gsg, sizeof(gsg)) != 0)
			MS_FAIL(68);

		memset(acsg, 0, sizeof(acsg));
		memcpy(acsg + 0, &sg_grant_fd, 4);
		if (nvkms_call(ms_fd2, 52, acsg, sizeof(acsg)) != 0)
			MS_FAIL(69);
		memcpy(&acq_dev, acsg + 4, 4);
		memcpy(&acq_sg_h, acsg + 8, 4);
		if (acq_dev != dev_h2 || acq_sg_h == 0)
			MS_FAIL(70);

		jsg = calloc(1, 2568);
		lsg = calloc(1, 1032);
		if (!jsg || !lsg) {
			free(jsg);
			free(lsg);
			MS_FAIL(71);
		}
		{
			uint32_t one = 1u;

			memcpy(jsg + 0, &one, 4);
			/* Unpopulated member[0] device/swapGroup handles -> EINVAL. */
			if (nvkms_call(ms_fd2, 48, jsg, 2568) == 0 || errno != EINVAL) {
				free(jsg);
				free(lsg);
				MS_FAIL(72);
			}
			memset(clip, 0, sizeof(clip));
			memcpy(clip + 0, &dev_h, 4);
			memcpy(clip + 4, &sg_h, 4);
			memcpy(clip + 8, &nclips, 4);
			if (nvkms_call(ms_fd, 50, clip, sizeof(clip)) == 0 || errno != ENODEV) {
				free(jsg);
				free(lsg);
				MS_FAIL(73);
			}
			memcpy(lsg + 0, &one, 4);
			if (nvkms_call(ms_fd2, 49, lsg, 1032) == 0 || errno != EINVAL) {
				free(jsg);
				free(lsg);
				MS_FAIL(74);
			}
		}
		free(jsg);
		free(lsg);

		memset(rsg, 0, sizeof(rsg));
		memcpy(rsg + 0, &dev_h2, 4);
		memcpy(rsg + 4, &acq_sg_h, 4);
		if (nvkms_call(ms_fd2, 53, rsg, sizeof(rsg)) != 0)
			MS_FAIL(75);

		memset(fsg, 0, sizeof(fsg));
		memcpy(fsg + 0, &dev_h, 4);
		memcpy(fsg + 4, &sg_h, 4);
		if (nvkms_call(ms_fd, 47, fsg, sizeof(fsg)) != 0)
			MS_FAIL(76);
	}

	/* 11. Mux (54,55), Vblank Sync/Notify/ClearUnicast (56..58,34),
	 * FlipLock (59), Vblank Sem (60..62), Cmd 63 & 64, FBCON_DISABLED (65). */
	{
		uint8_t swm[24], gm[16], evbs[12], dvbs[20], nvb[20], cue[8];
		uint8_t flg[20], evsem[328], dvsem[32], avsem[16], c63[16], c64[12], fbcon[8];
		uint32_t head = 0, target = 2u, mstate = 0, grp = 1u, idx = 7u, hmask = 1u;
		struct pollfd pfd;

		memset(swm, 0, sizeof(swm));
		memcpy(swm + 0, &dev_h, 4);
		memcpy(swm + 4, &disp_h, 4);
		memcpy(swm + 8, &dpy_id, 4);
		memcpy(swm + 12, &target, 4);
		if (nvkms_call(ms_fd, 54, swm, sizeof(swm)) == 0 || errno != ENODEV)
			MS_FAIL(77);

		memset(gm, 0, sizeof(gm));
		memcpy(gm + 0, &dev_h, 4);
		memcpy(gm + 4, &disp_h, 4);
		memcpy(gm + 8, &dpy_id, 4);
		if (nvkms_call(ms_fd, 55, gm, sizeof(gm)) != 0)
			MS_FAIL(78);
		memcpy(&mstate, gm + 12, 4);
		if (mstate != 2u) /* NV_KMS_MUX_STATE_DISCRETE */
			MS_FAIL(79);

		memset(evbs, 0, sizeof(evbs));
		memcpy(evbs + 0, &dev_h, 4);
		memcpy(evbs + 4, &disp_h, 4);
		memcpy(evbs + 8, &head, 4);
		if (nvkms_call(ms_fd, 56, evbs, sizeof(evbs)) == 0 || errno != ENODEV)
			MS_FAIL(80);

		ev_fd = open(r->modeset_path, O_RDWR | O_CLOEXEC);
		if (ev_fd < 0)
			MS_FAIL(82);
		memset(nvb, 0, sizeof(nvb));
		memcpy(nvb + 0, &dev_h, 4);
		memcpy(nvb + 4, &disp_h, 4);
		memcpy(nvb + 8, &head, 4);
		memcpy(nvb + 12, &ev_fd, 4);
		if (nvkms_call(ms_fd, 58, nvb, sizeof(nvb)) != 0)
			MS_FAIL(83);

		/* One-shot NOTIFY_VBLANK must deliver asynchronously on the next vblank. */
		pfd.fd = ev_fd;
		pfd.events = POLLIN;
		pfd.revents = 0;
		if (poll(&pfd, 1, 500) <= 0 || !(pfd.revents & POLLIN))
			MS_FAIL(84);

		memset(cue, 0, sizeof(cue));
		memcpy(cue + 0, &ev_fd, 4);
		if (nvkms_call(ms_fd, 34, cue, sizeof(cue)) != 0)
			MS_FAIL(85);

		memset(dvbs, 0, sizeof(dvbs));
		memcpy(dvbs + 0, &dev_h, 4);
		memcpy(dvbs + 4, &disp_h, 4);
		memcpy(dvbs + 8, &head, 4);
		memcpy(dvbs + 12, &vbsync_h, 4);
		if (nvkms_call(ms_fd, 57, dvbs, sizeof(dvbs)) == 0 || errno != ENODEV)
			MS_FAIL(86);

		/* FlipLock state-machine succeeds; VblankSem controls report honest ENODEV without HW. */
		memset(flg, 0, sizeof(flg));
		memcpy(flg + 0, &dev_h, 4);
		memcpy(flg + 4, &disp_h, 4);
		memcpy(flg + 8, &head, 4);
		memcpy(flg + 12, &grp, 4);
		if (nvkms_call(ms_fd, 59, flg, sizeof(flg)) != 0)
			MS_FAIL(87);

		memset(evsem, 0, sizeof(evsem));
		memcpy(evsem + 0, &dev_h, 4);
		memcpy(evsem + 4, &disp_h, 4);
		memcpy(evsem + 8, &head, 4);
		if (nvkms_call(ms_fd, 60, evsem, sizeof(evsem)) == 0 || errno != ENODEV)
			MS_FAIL(88);

		memset(avsem, 0, sizeof(avsem));
		memcpy(avsem + 0, &dev_h, 4);
		memcpy(avsem + 4, &disp_h, 4);
		memcpy(avsem + 8, &hmask, 4);
		if (nvkms_call(ms_fd, 62, avsem, sizeof(avsem)) == 0 || errno != ENODEV)
			MS_FAIL(90);

		memset(dvsem, 0, sizeof(dvsem));
		memcpy(dvsem + 0, &dev_h, 4);
		memcpy(dvsem + 4, &disp_h, 4);
		memcpy(dvsem + 8, &head, 4);
		memcpy(dvsem + 12, &vbsem_h, 4);
		if (nvkms_call(ms_fd, 61, dvsem, sizeof(dvsem)) == 0 || errno != ENODEV)
			MS_FAIL(91);

		memset(c63, 0, sizeof(c63));
		memcpy(c63 + 0, &dev_h, 4);
		memcpy(c63 + 4, &disp_h, 4);
		memcpy(c63 + 8, &hmask, 4);
		if (nvkms_call(ms_fd, 63, c63, sizeof(c63)) != 0 ||
		    c63[12] != 0 || c63[13] != 0 || c63[14] != 0 || c63[15] != 0)
			MS_FAIL(92);

		memset(c64, 0, sizeof(c64));
		memcpy(c64 + 0, &dev_h, 4);
		memcpy(c64 + 4, &idx, 4);
		if (nvkms_call(ms_fd, 64, c64, sizeof(c64)) != 0)
			MS_FAIL(93);

		/* Cmd 65 (FBCON_DISABLED) is kernel-client-only in stock 580 -> EPERM. */
		memset(fbcon, 0, sizeof(fbcon));
		memcpy(fbcon + 0, &dev_h, 4);
		if (nvkms_call(ms_fd, 65, fbcon, sizeof(fbcon)) == 0 || errno != EPERM)
			MS_FAIL(94);
	}

	/* 12. RELEASE_OWNERSHIP (39), UNREGISTER_SURFACE (18), FREE_DEVICE (1). */
	{
		uint8_t rel[8], uns[16], fdev[8];

		memset(rel, 0, sizeof(rel));
		memcpy(rel + 0, &dev_h, 4);
		if (nvkms_call(ms_fd, 39, rel, sizeof(rel)) != 0)
			MS_FAIL(95);

		if (surf_h != 0) {
			memset(uns, 0, sizeof(uns));
			memcpy(uns + 0, &dev_h, 4);
			memcpy(uns + 4, &surf_h, 4);
			if (nvkms_call(ms_fd, 18, uns, sizeof(uns)) != 0)
				MS_FAIL(96);
		}

		memset(fdev, 0, sizeof(fdev));
		memcpy(fdev + 0, &dev_h2, 4);
		if (nvkms_call(ms_fd2, 1, fdev, sizeof(fdev)) != 0)
			MS_FAIL(97);

		memset(fdev, 0, sizeof(fdev));
		memcpy(fdev + 0, &dev_h, 4);
		if (nvkms_call(ms_fd, 1, fdev, sizeof(fdev)) != 0)
			MS_FAIL(98);
	}

	ok = 1;

out:
	if (ev_fd >= 0)
		close(ev_fd);
	if (sg_grant_fd >= 0)
		close(sg_grant_fd);
	if (perm_grant_fd >= 0)
		close(perm_grant_fd);
	if (surf_grant_fd >= 0)
		close(surf_grant_fd);
	if (dmabuf_fd >= 0)
		close(dmabuf_fd);
	if (drm_fd >= 0 && drm_gem_handle != 0)
		gem_close(drm_fd, drm_gem_handle);
	if (ms_fd2 >= 0)
		close(ms_fd2);
	if (ms_fd >= 0)
		close(ms_fd);
	return ok;
}

static void run_live_part(int fd, const char *ms_override, int named, int nvidia_gpus, struct smoke_result *r)
{
	const char *refusal = live_nvkms_refusal(r, named, nvidia_gpus);

	if (refusal) {
		r->nvkms_skipped = 1;
		fprintf(stderr, "skipping the NVKMS modeset and permission checks: %s\n", refusal);
		return;
	}
	r->modeset_ioctl = check_modeset_ioctl(ms_override, fd, r);
	if (!r->modeset_path[0]) {
		fprintf(stderr, "no NVKMS node could be opened: skipping the permission check\n");
		return;
	}
	if (r->dpy_id)
		r->drm_permissions = check_drm_permissions(fd, r->modeset_path, r->dpy_id);
	else
		fprintf(stderr, "no display ID from DRM: skipping the permission check\n");
}

/* 3: every DRM check passed and the gate skipped NVKMS (a named card, connector or node, or an unsafe host) */
static int smoke_exit_code(int passed, int drm_passed, int nvkms_skipped)
{
	return passed ? 0 : (drm_passed && nvkms_skipped) ? SMOKE_EXIT_DRM_ONLY : 1;
}

int main(int argc, char **argv)
{
	const char *drm_path = "/dev/dri/card0";
	const char *ms_override = NULL;
	const char *want_connector = NULL;
	int card_explicit = 0;
	int connector_seen = 0;
	int pos = 0;
	int i;
	struct smoke_result r;
	int fd;
	int passed, drm_passed;

	for (i = 1; i < argc; i++) {
		if ((strcmp(argv[i], "--card") == 0 || strncmp(argv[i], "--card=", 7) == 0) && pos > 0) {
			/* a modeset tool must not silently use another node than the one named */
			fprintf(stderr, "--card must come before positional arguments\n");
			return 2;
		}
		if ((strcmp(argv[i], "--card") == 0 || strncmp(argv[i], "--card=", 7) == 0) && card_explicit) {
			fprintf(stderr, "--card given twice\n");
			return 2;
		}
		if ((strcmp(argv[i], "--connector") == 0 || strncmp(argv[i], "--connector=", 12) == 0) && connector_seen) {
			fprintf(stderr, "--connector given twice\n");
			return 2;
		}
		if (strcmp(argv[i], "--connector") == 0 || strncmp(argv[i], "--connector=", 12) == 0)
			connector_seen = 1;
		if (strcmp(argv[i], "--card") == 0) {
			if (i + 1 >= argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {
				fprintf(stderr, "missing argument for --card\n");
				return 2;
			}
			drm_path = argv[++i];
			card_explicit = 1;
		} else if (strncmp(argv[i], "--card=", 7) == 0) {
			if (argv[i][7] == '\0') {
				fprintf(stderr, "missing argument for --card\n");
				return 2;
			}
			drm_path = argv[i] + 7;
			card_explicit = 1;
		} else if (strcmp(argv[i], "--connector") == 0) {
			if (i + 1 >= argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {
				fprintf(stderr, "missing argument for --connector\n");
				return 2;
			}
			want_connector = argv[++i];
		} else if (strncmp(argv[i], "--connector=", 12) == 0) {
			if (argv[i][12] == '\0') {
				fprintf(stderr, "missing argument for --connector\n");
				return 2;
			}
			want_connector = argv[i] + 12;
		} else if (argv[i][0] == '-') {
			fprintf(stderr, "unknown option: %s\n", argv[i]);
			return 2;
		} else if (pos == 0) {
			if (argv[i][0] != '\0') {
				if (card_explicit)
					ms_override = argv[i];
				else
					drm_path = argv[i];
			}
			pos++;
		} else if (pos == 1 && !card_explicit) {
			if (argv[i][0] != '\0')
				ms_override = argv[i];
			pos++;
		} else {
			fprintf(stderr, "unexpected argument: %s\n", argv[i]);
			return 2;
		}
	}

#ifdef SMOKE_PARSE_ONLY /* argument tests: print the parse result, open nothing */
	printf("card=%s connector=%s modeset=%s\n", drm_path, want_connector ? want_connector : "", ms_override ? ms_override : "");
	return 0;
#endif
	memset(&r, 0, sizeof(r));

	fd = open(drm_path, O_RDWR | O_CLOEXEC);
	if (fd >= 0) {
		int conn_ok;

		r.open_drm = 1;
		r.version = check_version(fd, &r);
		if (!r.version) {
			/* another driver (an AMD or Intel panel) answers the private ioctls below too: stop here */
			fprintf(stderr, "%s: the DRM driver is \"%s\", not the NVIDIA one: nothing else is checked\n",
				drm_path, r.driver_name);
			close(fd);
			return 1;
		}
		r.client_caps = check_client_caps(fd);
		conn_ok = check_resources_and_connector(fd, &r, want_connector);
		r.dumb_fb = check_dumb_fb(fd);
		r.dev_info = check_dev_info(fd, &r);
		r.dmabuf_fence_supported = check_dmabuf_and_fence_supported(fd);
		(void)check_gem_nvkms_prime_and_semsurf(fd, &r);
		r.gem_usermem = check_gem_usermem(fd);
		/* unfiltered runs keep the merge base's checks even with no connected route; --connector needs one */
		if (conn_ok || !want_connector || want_connector[0] == '\0') {
			r.dpy_conn_roundtrip = check_dpy_conn_roundtrip(fd, &r);
			r.crtc_crc32 = check_crtc_crc32(fd, &r);
		}
		r.unique_id = check_unique_id(fd, drm_path, &r);
		r.gem_export_dmabuf = check_gem_export_dmabuf(fd, drm_path);
		r.atomic_modeset_vblank = check_atomic_modeset_vblank(fd, &r);
		run_live_part(fd, ms_override, card_explicit || pos > 0 || want_connector != NULL,
			      count_nvidia_display_functions(pci_devices_root), &r);
		close(fd);
	} else {
		fprintf(stderr, "cannot open %s: the NVKMS modeset check is not run without a DRM node\n", drm_path);
	}

	passed = (r.open_drm &&
		  r.version &&
		  r.client_caps &&
		  r.resources &&
		  r.connector &&
		  r.dumb_fb &&
		  r.dev_info &&
		  r.dmabuf_fence_supported &&
		  r.gem_nvkms &&
		  r.prime_dmabuf &&
		  r.gem_usermem &&
		  r.semsurf_sync &&
		  r.dpy_conn_roundtrip &&
		  r.crtc_crc32 &&
		  r.unique_id &&
		  r.gem_export_dmabuf &&
		  r.atomic_modeset_vblank);
	drm_passed = passed;
	passed = passed && r.drm_permissions && r.modeset_ioctl;

	printf("{\"passed\": %s, \"drm_path\": ", passed ? "true" : "false");
	print_json_escaped(drm_path);
	printf(", \"driver_name\": ");
	print_json_escaped(r.driver_name);
	printf(", \"modeset_path\": ");
	print_json_escaped(r.modeset_path);
	printf(", \"connector_name\": ");
	print_json_escaped(r.connector_name);
	printf(", \"gpu_id\": %u"
	       ", \"counts\": {\"crtcs\": %u, \"connectors\": %u, \"encoders\": %u, \"modes\": %u}"
	       ", \"dpy_id\": %u"
	       ", \"unique_ids\": [%llu, %llu]"
	       ", \"checks\": {"
	       "\"open_drm\": %s, "
	       "\"version\": %s, "
	       "\"client_caps\": %s, "
	       "\"resources\": %s, "
	       "\"connector\": %s, "
	       "\"dumb_fb\": %s, "
	       "\"dev_info\": %s, "
	       "\"dmabuf_fence_supported\": %s, "
	       "\"gem_nvkms\": %s, "
	       "\"prime_dmabuf\": %s, "
	       "\"gem_usermem\": %s, "
	       "\"semsurf_sync\": %s, "
	       "\"dpy_conn_roundtrip\": %s, "
	       "\"crtc_crc32\": %s, "
	       "\"unique_id\": %s, "
	       "\"gem_export_dmabuf\": %s, "
	       "\"atomic_modeset_vblank\": %s, "
	       "\"drm_permissions\": %s, "
	       "\"modeset_ioctl\": %s"
	       "}}\n",
	       r.gpu_id,
	       r.count_crtcs,
	       r.count_connectors,
	       r.count_encoders,
	       r.count_modes,
	       r.dpy_id,
	       (unsigned long long)r.unique_id_1,
	       (unsigned long long)r.unique_id_2,
	       r.open_drm ? "true" : "false",
	       r.version ? "true" : "false",
	       r.client_caps ? "true" : "false",
	       r.resources ? "true" : "false",
	       r.connector ? "true" : "false",
	       r.dumb_fb ? "true" : "false",
	       r.dev_info ? "true" : "false",
	       r.dmabuf_fence_supported ? "true" : "false",
	       r.gem_nvkms ? "true" : "false",
	       r.prime_dmabuf ? "true" : "false",
	       r.gem_usermem ? "true" : "false",
	       r.semsurf_sync ? "true" : "false",
	       r.dpy_conn_roundtrip ? "true" : "false",
	       r.crtc_crc32 ? "true" : "false",
	       r.unique_id ? "true" : "false",
	       r.gem_export_dmabuf ? "true" : "false",
	       r.atomic_modeset_vblank ? "true" : "false",
	       r.drm_permissions ? "true" : "false",
	       r.modeset_ioctl ? "true" : "false");

	return smoke_exit_code(passed, drm_passed, r.nvkms_skipped);
}
