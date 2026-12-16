# Shared Linux kernel header compatibility probes (5.15 through 7.3+).
# Included by kernel-open/Kbuild, kernel-open/uvm_bridge/Kbuild, and tools/vm/build_guest_test.sh.
ccflags-y += -DNV_RS_KBUILD_PROBED

NV_RS_PCI_H := $(srctree)/include/linux/pci.h
ifeq ($(shell grep -A2 -E 'pci_resize_resource' $(NV_RS_PCI_H) 2>/dev/null | grep -q exclude_bars && echo y),y)
ccflags-y += -DNV_RS_PCI_RESIZE_EXCLUDE_BARS
endif

NV_RS_TIMER_H := $(srctree)/include/linux/timer.h
ifeq ($(shell grep -q 'timer_delete_sync' $(NV_RS_TIMER_H) 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_TIMER_DELETE_SYNC
endif

NV_RS_MM_HEADERS := $(srctree)/include/linux/mm.h $(srctree)/include/linux/mm_types.h
# Require both the declaration and exported symbol. Kbuild/modpost verify
# the actual call signature and availability; otherwise keep scalar mmap.
ifeq ($(shell grep -qs 'int vm_insert_pages' $(NV_RS_MM_HEADERS) && grep -qsw 'vm_insert_pages' $(objtree)/Module.symvers && echo y),y)
ccflags-y += -DNV_RS_HAVE_VM_INSERT_PAGES
endif
ifeq ($(shell grep -qs 'vm_flags_set' $(NV_RS_MM_HEADERS) && echo y),y)
ccflags-y += -DNV_RS_HAVE_VM_FLAGS_SET
endif
ifeq ($(shell grep -qs 'vma_flags_set_word' $(NV_RS_MM_HEADERS) && echo y),y)
ccflags-y += -DNV_RS_HAVE_VMA_FLAGS_SET_WORD
endif
ifeq ($(shell grep -qs 'vma_start_write' $(NV_RS_MM_HEADERS) && echo y),y)
ccflags-y += -DNV_RS_HAVE_VMA_START_WRITE
endif
# pin_user_pages() lost its `vmas` argument in 6.5 (stock conftest: NV_PIN_USER_PAGES_HAS_ARGS_VMAS)
ifeq ($(shell grep -A2 'long pin_user_pages.unsigned long start' $(srctree)/include/linux/mm.h 2>/dev/null | grep -q 'vm_area_struct' && echo y),y)
ccflags-y += -DNV_RS_PIN_USER_PAGES_HAS_VMAS
endif

# video_is_primary_device() moved to <asm/video.h> in 6.9 (fb_is_primary_device() before)
ifeq ($(shell grep -qs 'video_is_primary_device' $(srctree)/arch/$(SRCARCH)/include/asm/video.h $(srctree)/include/asm-generic/video.h && echo y),y)
ccflags-y += -DNV_RS_HAVE_VIDEO_IS_PRIMARY_DEVICE
endif

# The firmware's console (stock nv_get_screen_info: NV_CHECK_EXPORT_SYMBOL(screen_info)), declared and exported by
# this kernel (Module.symvers): newer kernels keep it as sysfb_primary_display.screen (linux/sysfb.h) and no longer
# export screen_info; older ones export screen_info (linux/screen_info.h); not every architecture exports either
ifeq ($(shell grep -qs 'extern struct sysfb_display_info sysfb_primary_display' $(srctree)/include/linux/sysfb.h && grep -qsw 'sysfb_primary_display' $(objtree)/Module.symvers && echo y),y)
ccflags-y += -DNV_RS_HAVE_SYSFB_PRIMARY_DISPLAY
else ifeq ($(shell grep -qs 'extern struct screen_info screen_info' $(srctree)/include/linux/screen_info.h && grep -qsw 'screen_info' $(objtree)/Module.symvers && echo y),y)
ccflags-y += -DNV_RS_HAVE_SCREEN_INFO
endif

# class_create() lost its owner argument in 6.4 and class.devnode took a const device in 6.2;
# RHEL 9 backports both to 5.14, so probe the header instead of LINUX_VERSION_CODE.
NV_RS_CLASS_H := $(srctree)/include/linux/device/class.h
NV_RS_CLASS_CREATE_DECL := class_create(const char *name)
NV_RS_CLASS_DEVNODE_DECL := (*devnode)(const struct device
ifeq ($(shell grep -Fq '$(NV_RS_CLASS_CREATE_DECL)' $(NV_RS_CLASS_H) 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_CLASS_CREATE_NO_OWNER
endif
ifeq ($(shell grep -Fq '$(NV_RS_CLASS_DEVNODE_DECL)' $(NV_RS_CLASS_H) 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_CLASS_DEVNODE_CONST_DEV
endif

NV_RS_MODULE_H := $(srctree)/include/linux/module.h
ifeq ($(shell grep -Eq 'MODULE_INFO\(import_ns,[[:space:]]*ns\)' $(NV_RS_MODULE_H) 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_MODULE_IMPORT_NS_STR
endif

NV_RS_HRTIMER_H := $(srctree)/include/linux/hrtimer.h
ifeq ($(shell grep -q 'hrtimer_setup' $(NV_RS_HRTIMER_H) 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_HRTIMER_SETUP
endif

NV_RS_DRM_DRV_H := $(srctree)/include/drm/drm_drv.h
ifeq ($(shell grep -Eq '(const[[:space:]]+)?char[[:space:]]+\*date;' $(NV_RS_DRM_DRV_H) 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_DRM_DRIVER_DATE
endif

ifeq ($(shell test -f $(srctree)/include/linux/aperture.h && echo y),y)
ccflags-y += -DNV_RS_HAVE_LINUX_APERTURE_H
endif
ifeq ($(shell test -f $(srctree)/include/drm/drm_aperture.h && echo y),y)
ccflags-y += -DNV_RS_HAVE_DRM_APERTURE_H
endif
ifeq ($(shell test -f $(srctree)/include/drm/clients/drm_client_setup.h && echo y),y)
ccflags-y += -DNV_RS_HAVE_DRM_CLIENTS_CLIENT_SETUP_H
endif
ifeq ($(shell test -f $(srctree)/include/drm/drm_client_setup.h && echo y),y)
ccflags-y += -DNV_RS_HAVE_DRM_CLIENT_SETUP_H
endif
ifeq ($(shell test -f $(srctree)/include/drm/drm_fbdev_ttm.h && echo y),y)
ccflags-y += -DNV_RS_HAVE_DRM_FBDEV_TTM_H
endif
ifeq ($(shell test -f $(srctree)/include/drm/drm_fbdev_generic.h && echo y),y)
ccflags-y += -DNV_RS_HAVE_DRM_FBDEV_GENERIC_H
endif
NV_RS_DRM_MODE_CFG_H := $(srctree)/include/drm/drm_mode_config.h
ifeq ($(shell grep -A4 '\*fb_create' $(NV_RS_DRM_MODE_CFG_H) 2>/dev/null | grep -q 'drm_format_info' && echo y),y)
ccflags-y += -DNV_RS_HAVE_DRM_FB_CREATE_FORMAT_INFO
endif

# The atomic state container was renamed from struct drm_atomic_state to
# struct drm_atomic_commit (seen in 7.3); the plane and CRTC helper callbacks
# take the renamed type there.
NV_RS_DRM_ATOMIC_H := $(srctree)/include/drm/drm_atomic.h
ifeq ($(shell grep -Eq '^struct[[:space:]]+drm_atomic_commit[[:space:]]*\{' $(NV_RS_DRM_ATOMIC_H) 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_DRM_ATOMIC_COMMIT
endif

NV_RS_DRM_MODESET_HELPER_H := $(srctree)/include/drm/drm_modeset_helper_vtables.h
ifeq ($(shell grep -A1 'mode_valid.*struct drm_connector \*connector' $(NV_RS_DRM_MODESET_HELPER_H) 2>/dev/null | grep -q 'const struct drm_display_mode' && echo y),y)
ccflags-y += -DNV_RS_HAVE_DRM_CONN_MODE_VALID_CONST
endif
ifeq ($(shell grep -A2 'atomic_async_check.*struct drm_plane \*plane' $(NV_RS_DRM_MODESET_HELPER_H) 2>/dev/null | grep -q 'bool flip' && echo y),y)
ccflags-y += -DNV_RS_HAVE_DRM_ATOMIC_ASYNC_CHECK_FLIP
endif

NV_RS_DRM_GEM_H := $(srctree)/include/drm/drm_gem.h
ifeq ($(shell grep -q 'struct iosys_map' $(NV_RS_DRM_GEM_H) 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_DRM_IOSYS_MAP
endif

NV_RS_DRM_EDID_H := $(srctree)/include/drm/drm_edid.h
ifeq ($(shell grep -q 'drm_edid_connector_add_modes' $(NV_RS_DRM_EDID_H) 2>/dev/null && grep -q 'drm_edid_read_custom' $(NV_RS_DRM_EDID_H) 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_DRM_EDID_READ_CUSTOM
endif

ifeq ($(shell test -f $(srctree)/include/linux/iosys-map.h && echo y),y)
ccflags-y += -DNV_RS_HAVE_LINUX_IOSYS_MAP_H
endif

NV_RS_DMA_RESV_H := $(srctree)/include/linux/dma-resv.h
ifeq ($(shell grep -q 'dma_resv_reserve_fences' $(NV_RS_DMA_RESV_H) 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_DMA_RESV_RESERVE_FENCES
endif
ifeq ($(shell grep -q 'dma_resv_add_fence' $(NV_RS_DMA_RESV_H) 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_DMA_RESV_ADD_FENCE
endif

NV_RS_DMA_FENCE_H := $(srctree)/include/linux/dma-fence.h
ifeq ($(shell grep -q 'dma_fence_init64' $(NV_RS_DMA_FENCE_H) 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_DMA_FENCE_INIT64
endif

NV_RS_LINUX_FS_H := $(srctree)/include/linux/fs.h
ifeq ($(shell grep -Eq 'file_ref_t[[:space:]]+f_ref;' $(NV_RS_LINUX_FS_H) 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_FILE_REF
endif

NV_RS_DMABUF_H := $(srctree)/include/linux/dma-buf.h
ifeq ($(shell grep -q 'dma_buf_invalidate_mappings' $(NV_RS_DMABUF_H) 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_DMABUF_INVALIDATE_MAPPINGS
endif
ifeq ($(shell grep -q 'dma_buf_attach_revocable' $(NV_RS_DMABUF_H) 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_DMABUF_ATTACH_REVOCABLE
endif
ifeq ($(shell grep -q 'enum dma_resv_usage' $(srctree)/include/linux/dma-resv.h 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_DMA_RESV_USAGE
endif
ifeq ($(shell grep -q 'get_file_active' $(NV_RS_LINUX_FS_H) 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_GET_FILE_ACTIVE
endif

NV_RS_FTRACE_HEADERS := $(srctree)/include/linux/ftrace.h $(srctree)/arch/$(SRCARCH)/include/asm/ftrace.h
ifeq ($(shell grep -qs 'ftrace_regs_set_instruction_pointer' $(NV_RS_FTRACE_HEADERS) && echo y),y)
ccflags-y += -DNV_RS_HAVE_FTRACE_REGS_SET_IP
endif
ifeq ($(shell grep -qs 'ftrace_regs_has_args' $(srctree)/include/linux/ftrace.h 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_FTRACE_REGS_HAS_ARGS
endif

# system_percpu_wq replaced deprecated system_wq and system_dfl_wq replaced system_unbound_wq in 6.19+/7.x
NV_RS_WORKQUEUE_H := $(srctree)/include/linux/workqueue.h
ifeq ($(shell grep -qsw 'system_percpu_wq' $(NV_RS_WORKQUEUE_H) && echo y),y)
ccflags-y += -DNV_RS_HAVE_SYSTEM_PERCPU_WQ
endif
ifeq ($(shell grep -qsw 'system_dfl_wq' $(NV_RS_WORKQUEUE_H) && echo y),y)
ccflags-y += -DNV_RS_HAVE_SYSTEM_DFL_WQ
endif

# struct drm_connector::eld_mutex was introduced in Linux 6.6
ifeq ($(shell grep -Eq 'struct mutex[[:space:]]+eld_mutex;' $(srctree)/include/drm/drm_connector.h 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_DRM_CONN_ELD_MUTEX
endif

# struct drm_display_info::has_audio was introduced in Linux 6.5
ifeq ($(shell grep -Eq 'bool[[:space:]]+has_audio;' $(srctree)/include/drm/drm_connector.h 2>/dev/null && echo y),y)
ccflags-y += -DNV_RS_HAVE_DRM_DISPLAY_INFO_HAS_AUDIO
endif
