/* SPDX-License-Identifier: MIT */
/*
 * Self-contained desktop GBM/EGL-device + GLES2 + Vulkan offscreen 3D probe.
 * Uses dlopen() so it builds with zero -dev packages and runs on stock NVIDIA
 * 580.178.04 as well as nvdriver (for ioctl capture and parity comparison).
 *
 * Build:
 *   mkdir -p target && gcc -O2 -Wall -Wextra -o target/desktop-gl-vk-probe tools/ioctl_capture/desktop_gl_vk_probe.c -ldl
 *
 * Usage:
 *   desktop-gl-vk-probe [drm_render_node | --egl-device] [--only-gles|--only-vk|--with-vk]
 *                       [--expect-renderer "<substring>"] [--dry-run]
 * Without --expect-renderer the probe only claims that some device rendered the expected pixels (any GPU, AMD or llvmpipe
 * included); pass the NVIDIA name to prove which one.
 * A bare invocation (or a render node alone) is GBM GLES only. Vulkan selects its own device, so it
 * runs only when asked: --only-vk, or --with-vk for GLES followed by Vulkan (neither takes a render node).
 * A render node and --egl-device exclude each other (exit 2).
 * --dry-run validates the arguments, prints the plan and exits without opening any device.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <unistd.h>

/* ---- Minimal GBM ABI ---- */
#define GBM_FORMAT_XRGB8888 0x34325258U
#define GBM_FORMAT_ARGB8888 0x34325241U
#define GBM_BO_USE_SCANOUT   (1U << 0)
#define GBM_BO_USE_RENDERING (1U << 2)
#define GBM_BO_USE_LINEAR    (1U << 4)

typedef void *(*gbm_create_device_fn)(int fd);
typedef void (*gbm_device_destroy_fn)(void *gbm);
typedef const char *(*gbm_device_get_backend_name_fn)(void *gbm);
typedef void *(*gbm_bo_create_fn)(void *gbm, uint32_t w, uint32_t h, uint32_t fmt, uint32_t flags);
typedef void (*gbm_bo_destroy_fn)(void *bo);
typedef int (*gbm_bo_get_fd_fn)(void *bo);
typedef uint32_t (*gbm_bo_get_stride_fn)(void *bo);
typedef uint64_t (*gbm_bo_get_modifier_fn)(void *bo);

/* ---- Minimal EGL ABI ---- */
typedef int32_t EGLint;
typedef unsigned int EGLBoolean;
typedef unsigned int EGLenum;
typedef void *EGLDisplay;
typedef void *EGLConfig;
typedef void *EGLContext;
typedef void *EGLSurface;
typedef void *EGLSync;
typedef void *EGLDeviceEXT;
typedef intptr_t EGLAttrib;

#define EGL_FALSE 0
#define EGL_TRUE  1
#define EGL_NO_DISPLAY ((EGLDisplay)0)
#define EGL_NO_CONTEXT ((EGLContext)0)
#define EGL_NO_SURFACE ((EGLSurface)0)
#define EGL_NO_SYNC    ((EGLSync)0)
#define EGL_NONE       0x3038
#define EGL_SURFACE_TYPE 0x3033
#define EGL_PBUFFER_BIT  0x0001
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_OPENGL_ES2_BIT  0x0004
#define EGL_RED_SIZE   0x3024
#define EGL_GREEN_SIZE 0x3023
#define EGL_BLUE_SIZE  0x3022
#define EGL_ALPHA_SIZE 0x3021
#define EGL_WIDTH      0x3057
#define EGL_HEIGHT     0x3056
#define EGL_CONTEXT_CLIENT_VERSION 0x3098
#define EGL_OPENGL_ES_API 0x30A0
#define EGL_VENDOR     0x3053
#define EGL_VERSION    0x3054
#define EGL_PLATFORM_DEVICE_EXT 0x313F
#define EGL_PLATFORM_GBM_KHR    0x31D7
#define EGL_SYNC_NATIVE_FENCE_ANDROID 0x3144
#define EGL_DRM_DEVICE_FILE_EXT 0x3233

typedef EGLDisplay (*eglGetPlatformDisplay_fn)(EGLenum platform, void *native_display, const EGLAttrib *attrib_list);
typedef EGLDisplay (*eglGetPlatformDisplayEXT_fn)(EGLenum platform, void *native_display, const EGLint *attrib_list);
typedef EGLBoolean (*eglQueryDevicesEXT_fn)(EGLint max_devices, EGLDeviceEXT *devices, EGLint *num_devices);
typedef const char *(*eglQueryDeviceStringEXT_fn)(EGLDeviceEXT device, EGLint name);
typedef EGLBoolean (*eglInitialize_fn)(EGLDisplay dpy, EGLint *major, EGLint *minor);
typedef EGLBoolean (*eglTerminate_fn)(EGLDisplay dpy);
typedef const char *(*eglQueryString_fn)(EGLDisplay dpy, EGLint name);
typedef EGLBoolean (*eglBindAPI_fn)(EGLenum api);
typedef EGLBoolean (*eglChooseConfig_fn)(EGLDisplay dpy, const EGLint *attrib_list, EGLConfig *configs, EGLint config_size, EGLint *num_config);
typedef EGLSurface (*eglCreatePbufferSurface_fn)(EGLDisplay dpy, EGLConfig config, const EGLint *attrib_list);
typedef EGLContext (*eglCreateContext_fn)(EGLDisplay dpy, EGLConfig config, EGLContext share_context, const EGLint *attrib_list);
typedef EGLBoolean (*eglMakeCurrent_fn)(EGLDisplay dpy, EGLSurface draw, EGLSurface read, EGLContext ctx);
typedef EGLBoolean (*eglDestroyContext_fn)(EGLDisplay dpy, EGLContext ctx);
typedef EGLBoolean (*eglDestroySurface_fn)(EGLDisplay dpy, EGLSurface surf);
typedef void *(*eglGetProcAddress_fn)(const char *procname);
typedef EGLSync (*eglCreateSync_fn)(EGLDisplay dpy, EGLenum type, const EGLAttrib *attrib_list);
typedef EGLBoolean (*eglDestroySync_fn)(EGLDisplay dpy, EGLSync sync);
typedef int (*eglDupNativeFenceFDANDROID_fn)(EGLDisplay dpy, EGLSync sync);

/* ---- Minimal GLES2 ABI ---- */
#define GL_COLOR_BUFFER_BIT 0x00004000
#define GL_RGBA             0x1908
#define GL_UNSIGNED_BYTE    0x1401
#define GL_RENDERER         0x1F01
#define GL_VERSION          0x1F02

typedef void (*glClearColor_fn)(float r, float g, float b, float a);
typedef void (*glClear_fn)(unsigned int mask);
typedef void (*glFinish_fn)(void);
typedef void (*glReadPixels_fn)(int x, int y, int w, int h, unsigned int fmt, unsigned int type, void *data);
typedef const unsigned char *(*glGetString_fn)(unsigned int name);

/* ---- Minimal Vulkan 1.0 ABI (64-bit) ---- */
typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t VkResult;
typedef void *VkInstance;
typedef void *VkPhysicalDevice;
typedef void *VkDevice;
typedef void *VkQueue;
typedef void *VkCommandBuffer;
typedef uint64_t VkDeviceMemory;
typedef uint64_t VkImage;
typedef uint64_t VkImageView;
typedef uint64_t VkRenderPass;
typedef uint64_t VkFramebuffer;
typedef uint64_t VkBuffer;
typedef uint64_t VkCommandPool;
typedef uint64_t VkFence;
typedef uint64_t VkSemaphore;
typedef void (*PFN_vkVoidFunction)(void);

#define VK_SUCCESS 0
#define VK_INCOMPLETE 5
#define VK_ERROR_DEVICE_LOST (-4)
#define VK_WHOLE_SIZE (~0ULL)
#define VK_QUEUE_FAMILY_IGNORED (~0U)
#define VK_SUBPASS_EXTERNAL (~0U)
#define VK_API_VERSION_1_0 ((1U << 22) | (0U << 12) | 0U)

#define VK_STRUCTURE_TYPE_APPLICATION_INFO 0U
#define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO 1U
#define VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO 2U
#define VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO 3U
#define VK_STRUCTURE_TYPE_SUBMIT_INFO 4U
#define VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO 5U
#define VK_STRUCTURE_TYPE_FENCE_CREATE_INFO 8U
#define VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO 12U
#define VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO 14U
#define VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO 15U
#define VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO 37U
#define VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO 38U
#define VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO 39U
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO 40U
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO 42U
#define VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO 43U
#define VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER 44U

#define VK_QUEUE_GRAPHICS_BIT 0x00000001U
#define VK_FORMAT_R8G8B8A8_UNORM 37U
#define VK_IMAGE_TYPE_2D 1U
#define VK_IMAGE_VIEW_TYPE_2D 1U
#define VK_IMAGE_TILING_OPTIMAL 0U
#define VK_IMAGE_USAGE_TRANSFER_SRC_BIT 0x00000001U
#define VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT 0x00000010U
#define VK_BUFFER_USAGE_TRANSFER_DST_BIT 0x00000002U
#define VK_SHARING_MODE_EXCLUSIVE 0U
#define VK_SAMPLE_COUNT_1_BIT 1U
#define VK_IMAGE_LAYOUT_UNDEFINED 0U
#define VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL 2U
#define VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL 6U
#define VK_IMAGE_ASPECT_COLOR_BIT 0x00000001U
#define VK_ATTACHMENT_LOAD_OP_CLEAR 1U
#define VK_ATTACHMENT_STORE_OP_STORE 0U
#define VK_ATTACHMENT_LOAD_OP_DONT_CARE 2U
#define VK_ATTACHMENT_STORE_OP_DONT_CARE 1U
#define VK_PIPELINE_BIND_POINT_GRAPHICS 0U
#define VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT 0x00000400U
#define VK_PIPELINE_STAGE_TRANSFER_BIT 0x00001000U
#define VK_PIPELINE_STAGE_HOST_BIT 0x00004000U
#define VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT 0x00000100U
#define VK_ACCESS_TRANSFER_READ_BIT 0x00000800U
#define VK_ACCESS_TRANSFER_WRITE_BIT 0x00001000U
#define VK_ACCESS_HOST_READ_BIT 0x00002000U
#define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT 0x00000001U
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT 0x00000002U
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT 0x00000004U
#define VK_COMMAND_BUFFER_LEVEL_PRIMARY 0U
#define VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT 0x00000001U
#define VK_SUBPASS_CONTENTS_INLINE 0U

typedef struct VkExtent2D {
    uint32_t width;
    uint32_t height;
} VkExtent2D;

typedef struct VkExtent3D {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
} VkExtent3D;

typedef struct VkOffset2D {
    int32_t x;
    int32_t y;
} VkOffset2D;

typedef struct VkOffset3D {
    int32_t x;
    int32_t y;
    int32_t z;
} VkOffset3D;

typedef struct VkRect2D {
    VkOffset2D offset;
    VkExtent2D extent;
} VkRect2D;

typedef struct VkApplicationInfo {
    uint32_t sType;
    const void *pNext;
    const char *pApplicationName;
    uint32_t applicationVersion;
    const char *pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
} VkApplicationInfo;

typedef struct VkInstanceCreateInfo {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    const VkApplicationInfo *pApplicationInfo;
    uint32_t enabledLayerCount;
    const char * const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char * const *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct VkPhysicalDevicePropertiesBuf {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    uint8_t tail[1024];
} __attribute__((aligned(8))) VkPhysicalDevicePropertiesBuf;
/* real VkPhysicalDeviceProperties: 824 bytes, 8-byte aligned (limits hold uint64/size_t members) */
_Static_assert(sizeof(VkPhysicalDevicePropertiesBuf) >= 824, "buffer smaller than VkPhysicalDeviceProperties");
_Static_assert(_Alignof(VkPhysicalDevicePropertiesBuf) >= 8, "buffer under-aligned for VkPhysicalDeviceProperties");
_Static_assert(offsetof(VkPhysicalDevicePropertiesBuf, vendorID) == 8 &&
               offsetof(VkPhysicalDevicePropertiesBuf, deviceID) == 12 &&
               offsetof(VkPhysicalDevicePropertiesBuf, deviceType) == 16 &&
               offsetof(VkPhysicalDevicePropertiesBuf, deviceName) == 20, "VkPhysicalDeviceProperties field offsets");

typedef struct VkQueueFamilyProperties {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    VkExtent3D minImageTransferGranularity;
} VkQueueFamilyProperties;

typedef struct VkMemoryType {
    VkFlags propertyFlags;
    uint32_t heapIndex;
} VkMemoryType;

typedef struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags flags;
} VkMemoryHeap;

typedef struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
} VkPhysicalDeviceMemoryProperties;

typedef struct VkDeviceQueueCreateInfo {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct VkDeviceCreateInfo {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo *pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char * const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char * const *ppEnabledExtensionNames;
    const void *pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct VkImageCreateInfo {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t imageType;
    uint32_t format;
    VkExtent3D extent;
    uint32_t mipLevels;
    uint32_t arrayLayers;
    uint32_t samples;
    uint32_t tiling;
    VkFlags usage;
    uint32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices;
    uint32_t initialLayout;
} VkImageCreateInfo;

typedef struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
} VkMemoryRequirements;

typedef struct VkBufferMemoryBarrier {
    uint32_t sType;
    const void *pNext;
    VkFlags srcAccessMask;
    VkFlags dstAccessMask;
    uint32_t srcQueueFamilyIndex;
    uint32_t dstQueueFamilyIndex;
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize size;
} VkBufferMemoryBarrier;

typedef struct VkMemoryAllocateInfo {
    uint32_t sType;
    const void *pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct VkComponentMapping {
    uint32_t r;
    uint32_t g;
    uint32_t b;
    uint32_t a;
} VkComponentMapping;

typedef struct VkImageSubresourceRange {
    VkFlags aspectMask;
    uint32_t baseMipLevel;
    uint32_t levelCount;
    uint32_t baseArrayLayer;
    uint32_t layerCount;
} VkImageSubresourceRange;

typedef struct VkImageViewCreateInfo {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    VkImage image;
    uint32_t viewType;
    uint32_t format;
    VkComponentMapping components;
    VkImageSubresourceRange subresourceRange;
} VkImageViewCreateInfo;

typedef struct VkAttachmentDescription {
    VkFlags flags;
    uint32_t format;
    uint32_t samples;
    uint32_t loadOp;
    uint32_t storeOp;
    uint32_t stencilLoadOp;
    uint32_t stencilStoreOp;
    uint32_t initialLayout;
    uint32_t finalLayout;
} VkAttachmentDescription;

typedef struct VkAttachmentReference {
    uint32_t attachment;
    uint32_t layout;
} VkAttachmentReference;

typedef struct VkSubpassDescription {
    VkFlags flags;
    uint32_t pipelineBindPoint;
    uint32_t inputAttachmentCount;
    const VkAttachmentReference *pInputAttachments;
    uint32_t colorAttachmentCount;
    const VkAttachmentReference *pColorAttachments;
    const VkAttachmentReference *pResolveAttachments;
    const VkAttachmentReference *pDepthStencilAttachment;
    uint32_t preserveAttachmentCount;
    const uint32_t *pPreserveAttachments;
} VkSubpassDescription;

typedef struct VkSubpassDependency {
    uint32_t srcSubpass;
    uint32_t dstSubpass;
    VkFlags srcStageMask;
    VkFlags dstStageMask;
    VkFlags srcAccessMask;
    VkFlags dstAccessMask;
    VkFlags dependencyFlags;
} VkSubpassDependency;

typedef struct VkRenderPassCreateInfo {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t attachmentCount;
    const VkAttachmentDescription *pAttachments;
    uint32_t subpassCount;
    const VkSubpassDescription *pSubpasses;
    uint32_t dependencyCount;
    const VkSubpassDependency *pDependencies;
} VkRenderPassCreateInfo;

typedef struct VkFramebufferCreateInfo {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    VkRenderPass renderPass;
    uint32_t attachmentCount;
    const VkImageView *pAttachments;
    uint32_t width;
    uint32_t height;
    uint32_t layers;
} VkFramebufferCreateInfo;

typedef struct VkBufferCreateInfo {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    uint32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct VkCommandPoolCreateInfo {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct VkCommandBufferAllocateInfo {
    uint32_t sType;
    const void *pNext;
    VkCommandPool commandPool;
    uint32_t level;
    uint32_t commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct VkCommandBufferBeginInfo {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    const void *pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef union VkClearColorValue {
    float float32[4];
    int32_t int32[4];
    uint32_t uint32[4];
} VkClearColorValue;

typedef struct VkClearDepthStencilValue {
    float depth;
    uint32_t stencil;
} VkClearDepthStencilValue;

typedef union VkClearValue {
    VkClearColorValue color;
    VkClearDepthStencilValue depthStencil;
} VkClearValue;

typedef struct VkRenderPassBeginInfo {
    uint32_t sType;
    const void *pNext;
    VkRenderPass renderPass;
    VkFramebuffer framebuffer;
    VkRect2D renderArea;
    uint32_t clearValueCount;
    const VkClearValue *pClearValues;
} VkRenderPassBeginInfo;

typedef struct VkImageSubresourceLayers {
    VkFlags aspectMask;
    uint32_t mipLevel;
    uint32_t baseArrayLayer;
    uint32_t layerCount;
} VkImageSubresourceLayers;

typedef struct VkBufferImageCopy {
    VkDeviceSize bufferOffset;
    uint32_t bufferRowLength;
    uint32_t bufferImageHeight;
    VkImageSubresourceLayers imageSubresource;
    VkOffset3D imageOffset;
    VkExtent3D imageExtent;
} VkBufferImageCopy;

typedef struct VkFenceCreateInfo {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
} VkFenceCreateInfo;

typedef struct VkSubmitInfo {
    uint32_t sType;
    const void *pNext;
    uint32_t waitSemaphoreCount;
    const VkSemaphore *pWaitSemaphores;
    const VkFlags *pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBuffer *pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const VkSemaphore *pSignalSemaphores;
} VkSubmitInfo;

typedef VkResult (*vkCreateInstance_fn)(const VkInstanceCreateInfo *, const void *, VkInstance *);
typedef void (*vkDestroyInstance_fn)(VkInstance, const void *);
typedef VkResult (*vkEnumeratePhysicalDevices_fn)(VkInstance, uint32_t *, VkPhysicalDevice *);
typedef void (*vkGetPhysicalDeviceProperties_fn)(VkPhysicalDevice, VkPhysicalDevicePropertiesBuf *);
typedef void (*vkGetPhysicalDeviceQueueFamilyProperties_fn)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
typedef void (*vkGetPhysicalDeviceMemoryProperties_fn)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);
typedef VkResult (*vkCreateDevice_fn)(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *, VkDevice *);
typedef PFN_vkVoidFunction (*vkGetDeviceProcAddr_fn)(VkDevice, const char *);

typedef void (*vkDestroyDevice_fn)(VkDevice, const void *);
typedef void (*vkGetDeviceQueue_fn)(VkDevice, uint32_t, uint32_t, VkQueue *);
typedef VkResult (*vkCreateImage_fn)(VkDevice, const VkImageCreateInfo *, const void *, VkImage *);
typedef void (*vkDestroyImage_fn)(VkDevice, VkImage, const void *);
typedef void (*vkGetImageMemoryRequirements_fn)(VkDevice, VkImage, VkMemoryRequirements *);
typedef VkResult (*vkAllocateMemory_fn)(VkDevice, const VkMemoryAllocateInfo *, const void *, VkDeviceMemory *);
typedef void (*vkFreeMemory_fn)(VkDevice, VkDeviceMemory, const void *);
typedef VkResult (*vkBindImageMemory_fn)(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize);
typedef VkResult (*vkCreateImageView_fn)(VkDevice, const VkImageViewCreateInfo *, const void *, VkImageView *);
typedef void (*vkDestroyImageView_fn)(VkDevice, VkImageView, const void *);
typedef VkResult (*vkCreateRenderPass_fn)(VkDevice, const VkRenderPassCreateInfo *, const void *, VkRenderPass *);
typedef void (*vkDestroyRenderPass_fn)(VkDevice, VkRenderPass, const void *);
typedef VkResult (*vkCreateFramebuffer_fn)(VkDevice, const VkFramebufferCreateInfo *, const void *, VkFramebuffer *);
typedef void (*vkDestroyFramebuffer_fn)(VkDevice, VkFramebuffer, const void *);
typedef VkResult (*vkCreateBuffer_fn)(VkDevice, const VkBufferCreateInfo *, const void *, VkBuffer *);
typedef void (*vkDestroyBuffer_fn)(VkDevice, VkBuffer, const void *);
typedef void (*vkGetBufferMemoryRequirements_fn)(VkDevice, VkBuffer, VkMemoryRequirements *);
typedef VkResult (*vkBindBufferMemory_fn)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef VkResult (*vkMapMemory_fn)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void **);
typedef void (*vkUnmapMemory_fn)(VkDevice, VkDeviceMemory);
typedef VkResult (*vkCreateCommandPool_fn)(VkDevice, const VkCommandPoolCreateInfo *, const void *, VkCommandPool *);
typedef void (*vkDestroyCommandPool_fn)(VkDevice, VkCommandPool, const void *);
typedef VkResult (*vkAllocateCommandBuffers_fn)(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
typedef VkResult (*vkBeginCommandBuffer_fn)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
typedef VkResult (*vkEndCommandBuffer_fn)(VkCommandBuffer);
typedef void (*vkCmdBeginRenderPass_fn)(VkCommandBuffer, const VkRenderPassBeginInfo *, uint32_t);
typedef void (*vkCmdEndRenderPass_fn)(VkCommandBuffer);
typedef void (*vkCmdCopyImageToBuffer_fn)(VkCommandBuffer, VkImage, uint32_t, VkBuffer, uint32_t, const VkBufferImageCopy *);
typedef void (*vkCmdPipelineBarrier_fn)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const void *, uint32_t, const VkBufferMemoryBarrier *, uint32_t, const void *);
typedef VkResult (*vkCreateFence_fn)(VkDevice, const VkFenceCreateInfo *, const void *, VkFence *);
typedef void (*vkDestroyFence_fn)(VkDevice, VkFence, const void *);
typedef VkResult (*vkQueueSubmit_fn)(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);
typedef VkResult (*vkWaitForFences_fn)(VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t);
typedef VkResult (*vkDeviceWaitIdle_fn)(VkDevice);

static int pixel_matches_expected(const uint8_t px[4])
{
    return (px[0] >= 60 && px[0] <= 68 &&
            px[1] >= 124 && px[1] <= 132 &&
            px[2] >= 188 && px[2] <= 196 &&
            px[3] >= 250);
}

static int run_egl_gles_on_display(void *libegl, void *libgles, EGLDisplay dpy,
                                   const char *expect_renderer,
                                   char renderer_str[256], int *have_renderer)
{
    int rc = 0;
    eglInitialize_fn p_eglInitialize = dlsym(libegl, "eglInitialize");
    eglTerminate_fn p_eglTerminate = dlsym(libegl, "eglTerminate");
    eglQueryString_fn p_eglQueryString = dlsym(libegl, "eglQueryString");
    eglBindAPI_fn p_eglBindAPI = dlsym(libegl, "eglBindAPI");
    eglChooseConfig_fn p_eglChooseConfig = dlsym(libegl, "eglChooseConfig");
    eglCreatePbufferSurface_fn p_eglCreatePbufferSurface = dlsym(libegl, "eglCreatePbufferSurface");
    eglCreateContext_fn p_eglCreateContext = dlsym(libegl, "eglCreateContext");
    eglMakeCurrent_fn p_eglMakeCurrent = dlsym(libegl, "eglMakeCurrent");
    eglDestroyContext_fn p_eglDestroyContext = dlsym(libegl, "eglDestroyContext");
    eglDestroySurface_fn p_eglDestroySurface = dlsym(libegl, "eglDestroySurface");
    eglGetProcAddress_fn p_eglGetProcAddress = dlsym(libegl, "eglGetProcAddress");
    eglCreateSync_fn p_eglCreateSync = dlsym(libegl, "eglCreateSync");
    eglDestroySync_fn p_eglDestroySync = dlsym(libegl, "eglDestroySync");

    glClearColor_fn p_glClearColor = dlsym(libgles, "glClearColor");
    glClear_fn p_glClear = dlsym(libgles, "glClear");
    glFinish_fn p_glFinish = dlsym(libgles, "glFinish");
    glReadPixels_fn p_glReadPixels = dlsym(libgles, "glReadPixels");
    glGetString_fn p_glGetString = dlsym(libgles, "glGetString");
    if (!p_eglInitialize || !p_eglTerminate || !p_eglQueryString || !p_eglBindAPI ||
        !p_eglChooseConfig || !p_eglCreatePbufferSurface || !p_eglCreateContext ||
        !p_eglMakeCurrent || !p_eglDestroyContext || !p_eglDestroySurface ||
        !p_glClearColor || !p_glClear || !p_glFinish || !p_glReadPixels || !p_glGetString) {
        fprintf(stderr, "dlsym(libEGL/libGLESv2) missing core symbols\n");
        return 4;
    }

    EGLint maj = 0, min = 0;
    if (dpy == EGL_NO_DISPLAY || !p_eglInitialize(dpy, &maj, &min)) {
        fprintf(stderr, "eglInitialize failed\n");
        return 4;
    }
    const char *vendor = p_eglQueryString(dpy, EGL_VENDOR);
    printf("egl_version=%d.%d egl_vendor=%s\n", maj, min, vendor ? vendor : "null");

    p_eglBindAPI(EGL_OPENGL_ES_API);
    const EGLint cfg_attrs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
        EGL_RED_SIZE, 8,
        EGL_GREEN_SIZE, 8,
        EGL_BLUE_SIZE, 8,
        EGL_ALPHA_SIZE, 8,
        EGL_NONE,
    };
    EGLConfig cfg = NULL;
    EGLint ncfg = 0;
    if (!p_eglChooseConfig(dpy, cfg_attrs, &cfg, 1, &ncfg) || ncfg < 1) {
        fprintf(stderr, "eglChooseConfig failed\n");
        rc = 5;
        goto out_egl;
    }
    const EGLint pb_attrs[] = { EGL_WIDTH, 64, EGL_HEIGHT, 64, EGL_NONE };
    EGLSurface surf = p_eglCreatePbufferSurface(dpy, cfg, pb_attrs);
    const EGLint ctx_attrs[] = { EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE };
    EGLContext ctx = p_eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attrs);
    if (surf == EGL_NO_SURFACE || ctx == EGL_NO_CONTEXT ||
        !p_eglMakeCurrent(dpy, surf, surf, ctx)) {
        fprintf(stderr, "eglMakeCurrent failed\n");
        if (ctx != EGL_NO_CONTEXT) p_eglDestroyContext(dpy, ctx);
        if (surf != EGL_NO_SURFACE) p_eglDestroySurface(dpy, surf);
        rc = 6;
        goto out_egl;
    }

    const char *raw_renderer = (const char *)p_glGetString(GL_RENDERER);
    const char *raw_version = (const char *)p_glGetString(GL_VERSION);
    if (raw_renderer && raw_renderer[0] != '\0') {
        snprintf(renderer_str, 256, "%s", raw_renderer);
        *have_renderer = 1;
    }
    printf("gl_renderer=%s\ngl_version=%s\n",
           raw_renderer ? raw_renderer : "null",
           raw_version ? raw_version : "null");

    p_glClearColor(64.0f / 255.0f, 128.0f / 255.0f, 191.0f / 255.0f, 1.0f);
    p_glClear(GL_COLOR_BUFFER_BIT);

    int fence_fd = -1;
    if (p_eglCreateSync && p_eglGetProcAddress) {
        eglDupNativeFenceFDANDROID_fn p_dup_fence =
            (eglDupNativeFenceFDANDROID_fn)p_eglGetProcAddress("eglDupNativeFenceFDANDROID");
        if (p_dup_fence) {
            EGLSync sync = p_eglCreateSync(dpy, EGL_SYNC_NATIVE_FENCE_ANDROID, NULL);
            if (sync != EGL_NO_SYNC) {
                p_glFinish();
                fence_fd = p_dup_fence(dpy, sync);
                printf("egl_native_fence_fd=%d\n", fence_fd);
                if (fence_fd >= 0) close(fence_fd);
                p_eglDestroySync(dpy, sync);
            }
        }
    }

    p_glFinish();
    uint8_t img[64 * 64 * 4];
    memset(img, 0xAA, sizeof(img));
    p_glReadPixels(0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, img);
    const uint8_t *center = &img[(32 * 64 + 32) * 4];
    uint32_t matched_px = 0;
    for (uint32_t i = 0; i < 64 * 64; i++) {
        if (pixel_matches_expected(&img[i * 4]))
            matched_px++;
    }
    printf("gl_pixel=%u,%u,%u,%u gl_pixels_matched=%u/4096\n",
           center[0], center[1], center[2], center[3], matched_px);

    p_eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    p_eglDestroyContext(dpy, ctx);
    p_eglDestroySurface(dpy, surf);

    if (matched_px != 4096) {
        rc = 7;
    } else if (expect_renderer &&
               (!*have_renderer || strstr(renderer_str, expect_renderer) == NULL)) {
        rc = 8;
    }

out_egl:
    p_eglTerminate(dpy);
    return rc;
}

static int test_gbm_egl_gles(const char *drm_path, const char *expect_renderer)
{
    int rc = 0;
    int have_renderer = 0;
    char renderer_str[256] = "none";
    void *libgbm = dlopen("libgbm.so.1", RTLD_NOW | RTLD_LOCAL);
    void *libegl = dlopen("libEGL.so.1", RTLD_NOW | RTLD_LOCAL);
    void *libgles = dlopen("libGLESv2.so.2", RTLD_NOW | RTLD_LOCAL);
    if (!libgbm || !libegl || !libgles) {
        fprintf(stderr, "dlopen failed: gbm=%p egl=%p gles=%p\n", libgbm, libegl, libgles);
        printf("gles_result=FAIL renderer=%s\n", renderer_str);
        return 1;
    }

    gbm_create_device_fn p_gbm_create_device = dlsym(libgbm, "gbm_create_device");
    gbm_device_destroy_fn p_gbm_device_destroy = dlsym(libgbm, "gbm_device_destroy");
    gbm_device_get_backend_name_fn p_gbm_backend = dlsym(libgbm, "gbm_device_get_backend_name");
    gbm_bo_create_fn p_gbm_bo_create = dlsym(libgbm, "gbm_bo_create");
    gbm_bo_destroy_fn p_gbm_bo_destroy = dlsym(libgbm, "gbm_bo_destroy");
    gbm_bo_get_fd_fn p_gbm_bo_get_fd = dlsym(libgbm, "gbm_bo_get_fd");
    gbm_bo_get_stride_fn p_gbm_bo_get_stride = dlsym(libgbm, "gbm_bo_get_stride");
    gbm_bo_get_modifier_fn p_gbm_bo_get_modifier = dlsym(libgbm, "gbm_bo_get_modifier");
    eglGetPlatformDisplay_fn p_eglGetPlatformDisplay = dlsym(libegl, "eglGetPlatformDisplay");
    if (!p_gbm_create_device || !p_gbm_device_destroy || !p_gbm_bo_create || !p_gbm_bo_destroy ||
        !p_gbm_bo_get_fd || !p_gbm_bo_get_stride || !p_eglGetPlatformDisplay) {
        fprintf(stderr, "dlsym(libgbm/libEGL) missing core symbols\n");
        printf("gles_result=FAIL renderer=%s\n", renderer_str);
        return 1;
    }

    int fd = open(drm_path, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        perror("open drm");
        printf("gles_result=FAIL renderer=%s\n", renderer_str);
        return 2;
    }

    void *gbm = p_gbm_create_device(fd);
    if (!gbm) {
        fprintf(stderr, "gbm_create_device(%s) failed\n", drm_path);
        close(fd);
        printf("gles_result=FAIL renderer=%s\n", renderer_str);
        return 3;
    }
    const char *backend = p_gbm_backend ? p_gbm_backend(gbm) : "unknown";
    printf("gbm_backend=%s\n", backend ? backend : "null");

    void *bo = p_gbm_bo_create(gbm, 256, 256, GBM_FORMAT_XRGB8888,
                               GBM_BO_USE_SCANOUT | GBM_BO_USE_RENDERING);
    int bo_fd = -1;
    uint32_t stride = 0;
    uint64_t modifier = 0;
    if (bo) {
        stride = p_gbm_bo_get_stride(bo);
        modifier = p_gbm_bo_get_modifier ? p_gbm_bo_get_modifier(bo) : 0;
        bo_fd = p_gbm_bo_get_fd(bo);
        printf("gbm_bo_ok=1 stride=%u modifier=0x%llx dmabuf_fd=%d\n",
               stride, (unsigned long long)modifier, bo_fd);
    } else {
        printf("gbm_bo_ok=0\n");
    }

    EGLDisplay dpy = p_eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR, gbm, NULL);
    rc = run_egl_gles_on_display(libegl, libgles, dpy, expect_renderer, renderer_str, &have_renderer);

    if (bo_fd >= 0) close(bo_fd);
    if (bo) p_gbm_bo_destroy(bo);
    p_gbm_device_destroy(gbm);
    close(fd);
    if (rc == 0 && (!bo || bo_fd < 0)) { /* a PASS line must not hide a failed GBM buffer or dma-buf export */
        fprintf(stderr, "GBM buffer or dma-buf export failed\n");
        rc = 10;
    }
    printf("gles_result=%s renderer=%s\n", (rc == 0) ? "PASS" : "FAIL", renderer_str);
    return rc;
}

static int test_egl_device_gles(const char *expect_renderer)
{
    int rc = 1;
    char best_renderer[256] = "none";
    void *libegl = dlopen("libEGL.so.1", RTLD_NOW | RTLD_LOCAL);
    void *libgles = dlopen("libGLESv2.so.2", RTLD_NOW | RTLD_LOCAL);
    if (!libegl || !libgles) {
        fprintf(stderr, "dlopen failed: egl=%p gles=%p\n", libegl, libgles);
        printf("gles_result=FAIL renderer=%s\n", best_renderer);
        return 1;
    }

    eglGetProcAddress_fn p_eglGetProcAddress = dlsym(libegl, "eglGetProcAddress");
    eglGetPlatformDisplay_fn p_eglGetPlatformDisplay = dlsym(libegl, "eglGetPlatformDisplay");
    if (!p_eglGetProcAddress) {
        fprintf(stderr, "dlsym(eglGetProcAddress) failed\n");
        printf("gles_result=FAIL renderer=%s\n", best_renderer);
        return 1;
    }

    eglQueryDevicesEXT_fn p_eglQueryDevicesEXT =
        (eglQueryDevicesEXT_fn)p_eglGetProcAddress("eglQueryDevicesEXT");
    eglGetPlatformDisplayEXT_fn p_eglGetPlatformDisplayEXT =
        (eglGetPlatformDisplayEXT_fn)p_eglGetProcAddress("eglGetPlatformDisplayEXT");
    eglQueryDeviceStringEXT_fn p_eglQueryDeviceStringEXT =
        (eglQueryDeviceStringEXT_fn)p_eglGetProcAddress("eglQueryDeviceStringEXT");

    if (!p_eglQueryDevicesEXT || (!p_eglGetPlatformDisplay && !p_eglGetPlatformDisplayEXT)) {
        fprintf(stderr, "EGL_EXT_device_enumeration / platform_device unavailable\n");
        printf("gles_result=FAIL renderer=%s\n", best_renderer);
        return 3;
    }

    EGLDeviceEXT devices[256];
    EGLint num_devices = 0;
    if (!p_eglQueryDevicesEXT(0, NULL, &num_devices) || num_devices <= 0) {
        fprintf(stderr, "eglQueryDevicesEXT failed or returned 0 devices\n");
        printf("gles_result=FAIL renderer=%s\n", best_renderer);
        return 3;
    }
    if (num_devices > 256) {
        fprintf(stderr, "eglQueryDevicesEXT reports %d devices, probe holds 256: search would be incomplete\n", num_devices);
        printf("gles_result=FAIL renderer=%s\n", best_renderer);
        return 3;
    }
    if (!p_eglQueryDevicesEXT(256, devices, &num_devices) || num_devices <= 0) {
        fprintf(stderr, "eglQueryDevicesEXT failed on the second query\n");
        printf("gles_result=FAIL renderer=%s\n", best_renderer);
        return 3;
    }
    printf("egl_platform=device egl_device_count=%d\n", num_devices);

    for (EGLint i = 0; i < num_devices; i++) {
        const char *drm_node = p_eglQueryDeviceStringEXT
            ? p_eglQueryDeviceStringEXT(devices[i], EGL_DRM_DEVICE_FILE_EXT)
            : NULL;
        printf("egl_device[%d]=%p drm=%s\n", i, devices[i], drm_node ? drm_node : "none");

        EGLDisplay dpy = p_eglGetPlatformDisplay
            ? p_eglGetPlatformDisplay(EGL_PLATFORM_DEVICE_EXT, devices[i], NULL)
            : p_eglGetPlatformDisplayEXT(EGL_PLATFORM_DEVICE_EXT, devices[i], NULL);
        if (dpy == EGL_NO_DISPLAY)
            continue;

        char renderer_str[256] = "none";
        int have_renderer = 0;
        int dev_rc = run_egl_gles_on_display(libegl, libgles, dpy, expect_renderer,
                                             renderer_str, &have_renderer);
        if (have_renderer && strcmp(best_renderer, "none") == 0)
            snprintf(best_renderer, sizeof(best_renderer), "%s", renderer_str);
        if (dev_rc == 0) {
            snprintf(best_renderer, sizeof(best_renderer), "%s", renderer_str);
            rc = 0;
            break;
        }
        /* wrong pixels on the expected GPU (any GPU when none is expected) are final: a later device must not hide them */
        if (dev_rc == 7 && (!expect_renderer || (have_renderer && strstr(renderer_str, expect_renderer)))) {
            snprintf(best_renderer, sizeof(best_renderer), "%s", renderer_str);
            rc = dev_rc;
            break;
        }
        if (rc != 0)
            rc = dev_rc;
    }

    printf("gles_result=%s renderer=%s\n", (rc == 0) ? "PASS" : "FAIL", best_renderer);
    return rc;
}

static int find_memory_type(const VkPhysicalDeviceMemoryProperties *mem_props,
                            uint32_t type_bits, VkFlags required_flags)
{
    for (uint32_t i = 0; i < mem_props->memoryTypeCount; i++) {
        if ((type_bits & (1U << i)) &&
            (mem_props->memoryTypes[i].propertyFlags & required_flags) == required_flags) {
            return (int)i;
        }
    }
    return -1;
}

static int test_vulkan(const char *expect_renderer)
{
    int rc = 1;
    char reported_name[256] = "none";

    void *libvk = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!libvk) {
        fprintf(stderr, "dlopen(libvulkan.so.1) failed: %s\n", dlerror());
        printf("vk_result=FAIL device=none\n");
        return 1;
    }

    vkCreateInstance_fn p_vkCreateInstance = dlsym(libvk, "vkCreateInstance");
    vkDestroyInstance_fn p_vkDestroyInstance = dlsym(libvk, "vkDestroyInstance");
    vkEnumeratePhysicalDevices_fn p_vkEnumeratePhysicalDevices =
        dlsym(libvk, "vkEnumeratePhysicalDevices");
    vkGetPhysicalDeviceProperties_fn p_vkGetPhysicalDeviceProperties =
        dlsym(libvk, "vkGetPhysicalDeviceProperties");
    vkGetPhysicalDeviceQueueFamilyProperties_fn p_vkGetPhysicalDeviceQueueFamilyProperties =
        dlsym(libvk, "vkGetPhysicalDeviceQueueFamilyProperties");
    vkGetPhysicalDeviceMemoryProperties_fn p_vkGetPhysicalDeviceMemoryProperties =
        dlsym(libvk, "vkGetPhysicalDeviceMemoryProperties");
    vkCreateDevice_fn p_vkCreateDevice = dlsym(libvk, "vkCreateDevice");
    vkGetDeviceProcAddr_fn p_vkGetDeviceProcAddr = dlsym(libvk, "vkGetDeviceProcAddr");

    if (!p_vkCreateInstance || !p_vkDestroyInstance ||
        !p_vkEnumeratePhysicalDevices || !p_vkGetPhysicalDeviceProperties ||
        !p_vkGetPhysicalDeviceQueueFamilyProperties ||
        !p_vkGetPhysicalDeviceMemoryProperties ||
        !p_vkCreateDevice || !p_vkGetDeviceProcAddr) {
        fprintf(stderr, "dlsym(libvulkan.so.1) missing core symbols\n");
        printf("vk_result=FAIL device=none\n");
        return 1;
    }

    VkApplicationInfo app;
    memset(&app, 0, sizeof(app));
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "desktop_gl_vk_probe";
    app.applicationVersion = 1;
    app.apiVersion = VK_API_VERSION_1_0;

    VkInstanceCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;

    VkInstance inst = NULL;
    VkResult vres = p_vkCreateInstance(&ci, NULL, &inst);
    if (vres != VK_SUCCESS || !inst) {
        fprintf(stderr, "vkCreateInstance failed: %d\n", (int)vres);
        printf("vk_result=FAIL device=none\n");
        return 1;
    }

    uint32_t dev_count = 0;
    vres = p_vkEnumeratePhysicalDevices(inst, &dev_count, NULL);
    if (vres != VK_SUCCESS || dev_count == 0) {
        fprintf(stderr, "vkEnumeratePhysicalDevices count failed: res=%d count=%u\n",
                (int)vres, dev_count);
        p_vkDestroyInstance(inst, NULL);
        printf("vk_result=FAIL device=none\n");
        return 1;
    }

    VkPhysicalDevice devs[256];
    if (dev_count > 256) {
        fprintf(stderr, "vkEnumeratePhysicalDevices reports %u devices, probe holds 256: search would be incomplete\n", dev_count);
        p_vkDestroyInstance(inst, NULL);
        printf("vk_result=FAIL device=none\n");
        return 1;
    }
    uint32_t cap = dev_count;
    vres = p_vkEnumeratePhysicalDevices(inst, &cap, devs);
    if (vres != VK_SUCCESS) {  /* VK_INCOMPLETE means the list changed under us: not a "no match" result */
        fprintf(stderr, "vkEnumeratePhysicalDevices failed or incomplete: %d\n", (int)vres);
        p_vkDestroyInstance(inst, NULL);
        printf("vk_result=FAIL device=none\n");
        return 1;
    }

    VkPhysicalDevice chosen = NULL;
    int gfx_qfam = -1;
    int name_matched = 0, qfam_truncated = 0;
    for (uint32_t i = 0; i < cap; i++) {
        VkPhysicalDevicePropertiesBuf props;
        memset(&props, 0, sizeof(props));
        p_vkGetPhysicalDeviceProperties(devs[i], &props);
        props.deviceName[sizeof(props.deviceName) - 1] = '\0';
        printf("vk_device[%u]=%s vendor=0x%04x device=0x%04x type=%u\n",
               i, props.deviceName, props.vendorID, props.deviceID, props.deviceType);
        if (i == 0 && props.deviceName[0] != '\0')
            snprintf(reported_name, sizeof(reported_name), "%s", props.deviceName);
        if (chosen || (expect_renderer && strstr(props.deviceName, expect_renderer) == NULL))
            continue;
        name_matched = 1;
        /* judge each name-matching candidate on graphics support: compute-only devices are skipped */
        uint32_t qcount = 0;
        p_vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qcount, NULL);
        if (qcount == 0)
            continue;
        if (qcount > 64) {
            qfam_truncated = 1;
            continue;
        }
        VkQueueFamilyProperties qprops[64];
        memset(qprops, 0, sizeof(qprops));
        p_vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qcount, qprops);
        for (uint32_t q = 0; q < qcount; q++) {
            if ((qprops[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) && qprops[q].queueCount > 0) {
                chosen = devs[i];
                gfx_qfam = (int)q;
                snprintf(reported_name, sizeof(reported_name), "%s", props.deviceName);
                break;
            }
        }
    }

    if (!chosen) {
        if (qfam_truncated)
            fprintf(stderr, "a candidate exposes more than 64 queue families: search incomplete\n");
        else if (name_matched)
            fprintf(stderr, "no VK_QUEUE_GRAPHICS_BIT queue family found on any matching device\n");
        else
            fprintf(stderr, "no Vulkan physical device matched expect_renderer=%s\n",
                    expect_renderer ? expect_renderer : "(any)");
        p_vkDestroyInstance(inst, NULL);
        printf("vk_result=FAIL device=%s\n", reported_name);
        return (name_matched || qfam_truncated) ? 1 : 9;
    }

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci;
    memset(&qci, 0, sizeof(qci));
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = (uint32_t)gfx_qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qprio;

    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    VkDevice dev = NULL;
    vres = p_vkCreateDevice(chosen, &dci, NULL, &dev);
    if (vres != VK_SUCCESS || !dev) {
        fprintf(stderr, "vkCreateDevice failed: %d\n", (int)vres);
        p_vkDestroyInstance(inst, NULL);
        printf("vk_result=FAIL device=%s\n", reported_name);
        return 1;
    }

#define LOAD_DEV_FN(name) name##_fn p_##name = (name##_fn)p_vkGetDeviceProcAddr(dev, #name)
    LOAD_DEV_FN(vkDestroyDevice);
    LOAD_DEV_FN(vkGetDeviceQueue);
    LOAD_DEV_FN(vkCreateImage);
    LOAD_DEV_FN(vkDestroyImage);
    LOAD_DEV_FN(vkGetImageMemoryRequirements);
    LOAD_DEV_FN(vkAllocateMemory);
    LOAD_DEV_FN(vkFreeMemory);
    LOAD_DEV_FN(vkBindImageMemory);
    LOAD_DEV_FN(vkCreateImageView);
    LOAD_DEV_FN(vkDestroyImageView);
    LOAD_DEV_FN(vkCreateRenderPass);
    LOAD_DEV_FN(vkDestroyRenderPass);
    LOAD_DEV_FN(vkCreateFramebuffer);
    LOAD_DEV_FN(vkDestroyFramebuffer);
    LOAD_DEV_FN(vkCreateBuffer);
    LOAD_DEV_FN(vkDestroyBuffer);
    LOAD_DEV_FN(vkGetBufferMemoryRequirements);
    LOAD_DEV_FN(vkBindBufferMemory);
    LOAD_DEV_FN(vkMapMemory);
    LOAD_DEV_FN(vkUnmapMemory);
    LOAD_DEV_FN(vkCreateCommandPool);
    LOAD_DEV_FN(vkDestroyCommandPool);
    LOAD_DEV_FN(vkAllocateCommandBuffers);
    LOAD_DEV_FN(vkBeginCommandBuffer);
    LOAD_DEV_FN(vkEndCommandBuffer);
    LOAD_DEV_FN(vkCmdBeginRenderPass);
    LOAD_DEV_FN(vkCmdEndRenderPass);
    LOAD_DEV_FN(vkCmdCopyImageToBuffer);
    LOAD_DEV_FN(vkCmdPipelineBarrier);
    LOAD_DEV_FN(vkCreateFence);
    LOAD_DEV_FN(vkDestroyFence);
    LOAD_DEV_FN(vkQueueSubmit);
    LOAD_DEV_FN(vkWaitForFences);
    LOAD_DEV_FN(vkDeviceWaitIdle);
#undef LOAD_DEV_FN

    VkImage img = 0;
    VkDeviceMemory img_mem = 0;
    VkImageView img_view = 0;
    VkRenderPass rpass = 0;
    VkFramebuffer fb = 0;
    VkBuffer buf = 0;
    VkDeviceMemory buf_mem = 0;
    VkCommandPool cmd_pool = 0;
    VkFence fence = 0;
    int work_pending = 0;

    if (!p_vkDestroyDevice || !p_vkGetDeviceQueue || !p_vkCreateImage || !p_vkDestroyImage ||
        !p_vkGetImageMemoryRequirements || !p_vkAllocateMemory || !p_vkFreeMemory ||
        !p_vkBindImageMemory || !p_vkCreateImageView || !p_vkDestroyImageView ||
        !p_vkCreateRenderPass || !p_vkDestroyRenderPass || !p_vkCreateFramebuffer ||
        !p_vkDestroyFramebuffer || !p_vkCreateBuffer || !p_vkDestroyBuffer ||
        !p_vkGetBufferMemoryRequirements || !p_vkBindBufferMemory || !p_vkMapMemory ||
        !p_vkUnmapMemory || !p_vkCreateCommandPool || !p_vkDestroyCommandPool ||
        !p_vkAllocateCommandBuffers || !p_vkBeginCommandBuffer || !p_vkEndCommandBuffer ||
        !p_vkCmdBeginRenderPass || !p_vkCmdEndRenderPass || !p_vkCmdCopyImageToBuffer ||
        !p_vkCmdPipelineBarrier || !p_vkCreateFence || !p_vkDestroyFence ||
        !p_vkQueueSubmit || !p_vkWaitForFences || !p_vkDeviceWaitIdle) {
        fprintf(stderr, "vkGetDeviceProcAddr missing required core device symbols\n");
        goto cleanup;
    }

    VkPhysicalDeviceMemoryProperties mem_props;
    memset(&mem_props, 0, sizeof(mem_props));
    p_vkGetPhysicalDeviceMemoryProperties(chosen, &mem_props);

    VkQueue queue = NULL;
    p_vkGetDeviceQueue(dev, (uint32_t)gfx_qfam, 0, &queue);

    /* 1. Offscreen 64x64 RGBA8 render-target image in VRAM */
    VkImageCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent.width = 64;
    ici.extent.height = 64;
    ici.extent.depth = 1;
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    { VkImage t_img = 0; vres = p_vkCreateImage(dev, &ici, NULL, &t_img); if (vres == VK_SUCCESS) img = t_img; } /* publish only on success: a failed create may leave a partial handle */
    if (vres != VK_SUCCESS) {
        fprintf(stderr, "vkCreateImage failed: %d\n", (int)vres);
        goto cleanup;
    }

    VkMemoryRequirements img_req;
    memset(&img_req, 0, sizeof(img_req));
    p_vkGetImageMemoryRequirements(dev, img, &img_req);
    int img_mem_type = find_memory_type(&mem_props, img_req.memoryTypeBits,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (img_mem_type < 0)
        img_mem_type = find_memory_type(&mem_props, img_req.memoryTypeBits, 0);
    if (img_mem_type < 0) {
        fprintf(stderr, "no memory type for image (bits=0x%x)\n", img_req.memoryTypeBits);
        goto cleanup;
    }

    VkMemoryAllocateInfo img_ai;
    memset(&img_ai, 0, sizeof(img_ai));
    img_ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    img_ai.allocationSize = img_req.size;
    img_ai.memoryTypeIndex = (uint32_t)img_mem_type;
    { VkDeviceMemory t_img_mem = 0; vres = p_vkAllocateMemory(dev, &img_ai, NULL, &t_img_mem); if (vres == VK_SUCCESS) img_mem = t_img_mem; } /* publish only on success: a failed create may leave a partial handle */
    if (vres != VK_SUCCESS) {
        fprintf(stderr, "vkAllocateMemory(image) failed: %d\n", (int)vres);
        goto cleanup;
    }
    vres = p_vkBindImageMemory(dev, img, img_mem, 0);
    if (vres != VK_SUCCESS) {
        fprintf(stderr, "vkBindImageMemory failed: %d\n", (int)vres);
        goto cleanup;
    }

    VkImageViewCreateInfo ivci;
    memset(&ivci, 0, sizeof(ivci));
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = img;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.levelCount = 1;
    ivci.subresourceRange.layerCount = 1;
    { VkImageView t_img_view = 0; vres = p_vkCreateImageView(dev, &ivci, NULL, &t_img_view); if (vres == VK_SUCCESS) img_view = t_img_view; } /* publish only on success: a failed create may leave a partial handle */
    if (vres != VK_SUCCESS) {
        fprintf(stderr, "vkCreateImageView failed: %d\n", (int)vres);
        goto cleanup;
    }

    /* 2. RenderPass with LOAD_OP_CLEAR -> STORE_OP_STORE -> TRANSFER_SRC_OPTIMAL */
    VkAttachmentDescription att;
    memset(&att, 0, sizeof(att));
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    VkAttachmentReference color_ref;
    color_ref.attachment = 0;
    color_ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkSubpassDescription subpass;
    memset(&subpass, 0, sizeof(subpass));
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color_ref;

    VkSubpassDependency dep;
    memset(&dep, 0, sizeof(dep));
    dep.srcSubpass = 0;
    dep.dstSubpass = VK_SUBPASS_EXTERNAL;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
    dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dep.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;

    VkRenderPassCreateInfo rpci;
    memset(&rpci, 0, sizeof(rpci));
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &att;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &subpass;
    rpci.dependencyCount = 1;
    rpci.pDependencies = &dep;
    { VkRenderPass t_rpass = 0; vres = p_vkCreateRenderPass(dev, &rpci, NULL, &t_rpass); if (vres == VK_SUCCESS) rpass = t_rpass; } /* publish only on success: a failed create may leave a partial handle */
    if (vres != VK_SUCCESS) {
        fprintf(stderr, "vkCreateRenderPass failed: %d\n", (int)vres);
        goto cleanup;
    }

    VkFramebufferCreateInfo fbci;
    memset(&fbci, 0, sizeof(fbci));
    fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass = rpass;
    fbci.attachmentCount = 1;
    fbci.pAttachments = &img_view;
    fbci.width = 64;
    fbci.height = 64;
    fbci.layers = 1;
    { VkFramebuffer t_fb = 0; vres = p_vkCreateFramebuffer(dev, &fbci, NULL, &t_fb); if (vres == VK_SUCCESS) fb = t_fb; } /* publish only on success: a failed create may leave a partial handle */
    if (vres != VK_SUCCESS) {
        fprintf(stderr, "vkCreateFramebuffer failed: %d\n", (int)vres);
        goto cleanup;
    }

    /* 3. Host-visible staging buffer pre-filled with 0xAA sentinel */
    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = 64 * 64 * 4;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    { VkBuffer t_buf = 0; vres = p_vkCreateBuffer(dev, &bci, NULL, &t_buf); if (vres == VK_SUCCESS) buf = t_buf; } /* publish only on success: a failed create may leave a partial handle */
    if (vres != VK_SUCCESS) {
        fprintf(stderr, "vkCreateBuffer failed: %d\n", (int)vres);
        goto cleanup;
    }

    VkMemoryRequirements buf_req;
    memset(&buf_req, 0, sizeof(buf_req));
    p_vkGetBufferMemoryRequirements(dev, buf, &buf_req);
    int buf_mem_type = find_memory_type(
        &mem_props, buf_req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (buf_mem_type < 0) {
        fprintf(stderr, "no HOST_VISIBLE|HOST_COHERENT memory type (bits=0x%x)\n",
                buf_req.memoryTypeBits);
        goto cleanup;
    }

    VkMemoryAllocateInfo buf_ai;
    memset(&buf_ai, 0, sizeof(buf_ai));
    buf_ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    buf_ai.allocationSize = buf_req.size;
    buf_ai.memoryTypeIndex = (uint32_t)buf_mem_type;
    { VkDeviceMemory t_buf_mem = 0; vres = p_vkAllocateMemory(dev, &buf_ai, NULL, &t_buf_mem); if (vres == VK_SUCCESS) buf_mem = t_buf_mem; } /* publish only on success: a failed create may leave a partial handle */
    if (vres != VK_SUCCESS) {
        fprintf(stderr, "vkAllocateMemory(staging) failed: %d\n", (int)vres);
        goto cleanup;
    }
    vres = p_vkBindBufferMemory(dev, buf, buf_mem, 0);
    if (vres != VK_SUCCESS) {
        fprintf(stderr, "vkBindBufferMemory failed: %d\n", (int)vres);
        goto cleanup;
    }

    void *mapped = NULL;
    vres = p_vkMapMemory(dev, buf_mem, 0, 64 * 64 * 4, 0, &mapped);
    if (vres != VK_SUCCESS || !mapped) {
        fprintf(stderr, "vkMapMemory(pre-fill) failed: %d\n", (int)vres);
        goto cleanup;
    }
    memset(mapped, 0xAA, 64 * 64 * 4);
    p_vkUnmapMemory(dev, buf_mem);
    mapped = NULL;

    /* 4. Record render pass clear + copy to staging buffer */
    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = (uint32_t)gfx_qfam;
    { VkCommandPool t_cmd_pool = 0; vres = p_vkCreateCommandPool(dev, &cpci, NULL, &t_cmd_pool); if (vres == VK_SUCCESS) cmd_pool = t_cmd_pool; } /* publish only on success: a failed create may leave a partial handle */
    if (vres != VK_SUCCESS) {
        fprintf(stderr, "vkCreateCommandPool failed: %d\n", (int)vres);
        goto cleanup;
    }

    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = NULL;
    vres = p_vkAllocateCommandBuffers(dev, &cbai, &cmd);
    if (vres != VK_SUCCESS || !cmd) {
        fprintf(stderr, "vkAllocateCommandBuffers failed: %d\n", (int)vres);
        goto cleanup;
    }

    VkCommandBufferBeginInfo cbbi;
    memset(&cbbi, 0, sizeof(cbbi));
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vres = p_vkBeginCommandBuffer(cmd, &cbbi);
    if (vres != VK_SUCCESS) {
        fprintf(stderr, "vkBeginCommandBuffer failed: %d\n", (int)vres);
        goto cleanup;
    }

    VkClearValue clear_val;
    memset(&clear_val, 0, sizeof(clear_val));
    clear_val.color.float32[0] = 64.0f / 255.0f;
    clear_val.color.float32[1] = 128.0f / 255.0f;
    clear_val.color.float32[2] = 191.0f / 255.0f;
    clear_val.color.float32[3] = 1.0f;

    VkRenderPassBeginInfo rpbi;
    memset(&rpbi, 0, sizeof(rpbi));
    rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpbi.renderPass = rpass;
    rpbi.framebuffer = fb;
    rpbi.renderArea.extent.width = 64;
    rpbi.renderArea.extent.height = 64;
    rpbi.clearValueCount = 1;
    rpbi.pClearValues = &clear_val;

    p_vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    p_vkCmdEndRenderPass(cmd);

    VkBufferImageCopy region;
    memset(&region, 0, sizeof(region));
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.layerCount = 1;
    region.imageExtent.width = 64;
    region.imageExtent.height = 64;
    region.imageExtent.depth = 1;
    p_vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &region);

    VkBufferMemoryBarrier bmb;
    memset(&bmb, 0, sizeof(bmb));
    bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bmb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bmb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.buffer = buf;
    bmb.offset = 0;
    bmb.size = VK_WHOLE_SIZE;
    p_vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                           0, 0, NULL, 1, &bmb, 0, NULL);

    vres = p_vkEndCommandBuffer(cmd);
    if (vres != VK_SUCCESS) {
        fprintf(stderr, "vkEndCommandBuffer failed: %d\n", (int)vres);
        goto cleanup;
    }

    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    { VkFence t_fence = 0; vres = p_vkCreateFence(dev, &fci, NULL, &t_fence); if (vres == VK_SUCCESS) fence = t_fence; } /* publish only on success: a failed create may leave a partial handle */
    if (vres != VK_SUCCESS) {
        fprintf(stderr, "vkCreateFence failed: %d\n", (int)vres);
        goto cleanup;
    }

    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vres = p_vkQueueSubmit(queue, 1, &si, fence);
    if (vres != VK_SUCCESS) {
        fprintf(stderr, "vkQueueSubmit failed: %d\n", (int)vres);
        if (vres == VK_ERROR_DEVICE_LOST) {
            /* the submit error alone is not proof the work finished: bounded fence check decides if teardown is safe */
            work_pending = 1;
            VkResult wr = p_vkWaitForFences(dev, 1, &fence, 1, 5000000000ULL);
            if (wr == VK_SUCCESS || wr == VK_ERROR_DEVICE_LOST)
                work_pending = 0;
        }
        goto cleanup;
    }
    work_pending = 1;

    vres = p_vkWaitForFences(dev, 1, &fence, 1, 5000000000ULL);
    if (vres != VK_SUCCESS) {
        fprintf(stderr, "vkWaitForFences failed: %d\n", (int)vres);
        /* device loss counts as completion for resource lifetime; a timeout does not */
        if (vres == VK_ERROR_DEVICE_LOST)
            work_pending = 0;
        goto cleanup;
    }
    vres = p_vkDeviceWaitIdle(dev);
    if (vres != VK_SUCCESS) {
        fprintf(stderr, "vkDeviceWaitIdle failed: %d\n", (int)vres);
        if (vres == VK_ERROR_DEVICE_LOST)
            work_pending = 0;
        goto cleanup;
    }
    work_pending = 0;

    vres = p_vkMapMemory(dev, buf_mem, 0, 64 * 64 * 4, 0, &mapped);
    if (vres != VK_SUCCESS || !mapped) {
        fprintf(stderr, "vkMapMemory(readback) failed: %d\n", (int)vres);
        goto cleanup;
    }

    const uint8_t *px_buf = (const uint8_t *)mapped;
    const uint8_t *center = &px_buf[(32 * 64 + 32) * 4];
    uint32_t matched_px = 0;
    for (uint32_t i = 0; i < 64 * 64; i++) {
        if (pixel_matches_expected(&px_buf[i * 4]))
            matched_px++;
    }
    printf("vk_pixel=%u,%u,%u,%u vk_pixels_matched=%u/4096 vk_qfam=%d vk_img_mem_type=%d\n",
           center[0], center[1], center[2], center[3], matched_px, gfx_qfam, img_mem_type);
    p_vkUnmapMemory(dev, buf_mem);

    rc = (matched_px == 4096) ? 0 : 7;

cleanup:
    if (!work_pending) {
        if (fence) p_vkDestroyFence(dev, fence, NULL);
        if (cmd_pool) p_vkDestroyCommandPool(dev, cmd_pool, NULL);
        if (buf) p_vkDestroyBuffer(dev, buf, NULL);
        if (buf_mem) p_vkFreeMemory(dev, buf_mem, NULL);
        if (fb) p_vkDestroyFramebuffer(dev, fb, NULL);
        if (rpass) p_vkDestroyRenderPass(dev, rpass, NULL);
        if (img_view) p_vkDestroyImageView(dev, img_view, NULL);
        if (img) p_vkDestroyImage(dev, img, NULL);
        if (img_mem) p_vkFreeMemory(dev, img_mem, NULL);
        if (dev && p_vkDestroyDevice) p_vkDestroyDevice(dev, NULL);
        p_vkDestroyInstance(inst, NULL);
    }
    printf("vk_result=%s device=%s\n", (rc == 0) ? "PASS" : "FAIL", reported_name);
    return rc;
}

int main(int argc, char **argv)
{
    const char *drm_path = "/dev/dri/renderD128";
    const char *expect_renderer = NULL;
    int use_egl_device = 0;
    int run_gles = 1;
    int run_vk = 0; /* opt-in: Vulkan picks its own device, a bare run stays GLES only as before */
    int dry_run = 0;
    int mode_flags = 0; /* how many of --only-gles/--only-vk/--with-vk were given */
    int pos = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--expect-renderer") == 0) {
            if (i + 1 >= argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {
                fprintf(stderr, "usage: %s [drm_render_node (GBM GLES only)] [--egl-device] [--only-gles|--only-vk|--with-vk] [--expect-renderer \"<substring>\"] [--dry-run]\n", argv[0]);
                return 2;
            }
            expect_renderer = argv[++i];
        } else if (strncmp(argv[i], "--expect-renderer=", 18) == 0) {
            if (argv[i][18] == '\0') {
                fprintf(stderr, "usage: %s [drm_render_node (GBM GLES only)] [--egl-device] [--only-gles|--only-vk|--with-vk] [--expect-renderer \"<substring>\"] [--dry-run]\n", argv[0]);
                return 2;
            }
            expect_renderer = argv[i] + 18;
        } else if (strcmp(argv[i], "--egl-device") == 0) {
            use_egl_device = 1;
        } else if (strcmp(argv[i], "--only-gles") == 0) {
            mode_flags++;
            run_gles = 1;
            run_vk = 0;
        } else if (strcmp(argv[i], "--with-vk") == 0) {
            mode_flags++;
            run_gles = 1;
            run_vk = 1;
        } else if (strcmp(argv[i], "--dry-run") == 0) {
            dry_run = 1;
        } else if (strcmp(argv[i], "--only-vk") == 0) {
            mode_flags++;
            run_gles = 0;
            run_vk = 1;
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            return 2;
        } else if (pos == 0) {
            drm_path = argv[i];
            pos++;
        } else {
            fprintf(stderr, "unexpected argument: %s\n", argv[i]);
            return 2;
        }
    }

    if (mode_flags > 1 || (use_egl_device && !run_gles)) {
        fprintf(stderr, "conflicting options: use one of --only-gles/--only-vk/--with-vk, and --egl-device only with a GLES run\n");
        return 2;
    }
    if (pos > 0 && (!run_gles || run_vk || use_egl_device)) {
        fprintf(stderr, "the positional render node applies only to the GBM GLES path; it cannot be honored with --only-vk, --with-vk or --egl-device\n");
        return 2;
    }
    if (dry_run) {
        printf("plan: gles=%d vk=%d egl_device=%d node=%s\n", run_gles, run_vk, use_egl_device,
               (run_gles && !use_egl_device) ? drm_path : "-");
        return 0;
    }
    int gles_rc = 0;
    int vk_rc = 0;
    if (run_gles) {
        gles_rc = use_egl_device
            ? test_egl_device_gles(expect_renderer)
            : test_gbm_egl_gles(drm_path, expect_renderer);
    }
    /* stop policy: a failed GLES result is final, no further driver work in the same run */
    if (run_vk && gles_rc != 0)
        printf("vk_result=SKIP reason=gles_failed\n");
    if (run_vk && gles_rc == 0) {
        vk_rc = test_vulkan(expect_renderer);
    }
    if (gles_rc != 0)
        return gles_rc;
    if (vk_rc != 0)
        return (expect_renderer && vk_rc == 9) ? 9 : vk_rc;
    return 0;
}
