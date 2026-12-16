// End-to-end Vulkan 1.4 hardware smoke test for nvidia_rs + nvidia_rs_drm + nvidia_rs_modeset.
// Exercises:
//   1. DRM UAPI (/dev/dri/renderD128): VERSION, NVIDIA_GET_DEV_INFO, DMABUF_SUPPORTED,
//      FENCE_SUPPORTED, GET_CLIENT_CAPABILITY.
//   2. Vulkan instance + physical device enumeration + logical device creation.
//   3. DEVICE_LOCAL VRAM buffer + HOST_VISIBLE|HOST_COHERENT staging buffer.
//   4. Hardware vkCmdFillBuffer (0xdeadbeef) + vkCmdCopyBuffer + VkFence wait + readback check.
//   5. Hardware SPIR-V compute shader dispatch (data[i] = data[i] * 3 + 7) on 256 elements in
//      DEVICE_LOCAL VRAM, DMA readback to staging, and bit-exact verification.
//   6. Hardware SPIR-V 3D graphics pipeline draw (when a graphics+compute queue is present):
//      64x64 optimal-tiled R8G8B8A8_UNORM color + D24_UNORM_S8_UINT (or D32_SFLOAT) depth
//      attachments in DEVICE_LOCAL VRAM, DEVICE_LOCAL vertex buffer, two overlapping depth-tested
//      quads (near green z=0.25 drawn before far red z=0.75), vkCmdCopyImageToBuffer readback,
//      and bit-exact pixel + FNV-1a verification.
//
// Zero external header dependencies: loads libvulkan.so.1 dynamically via dlopen.
// Build: gcc -O2 -Wall -Wextra tools/vm/vulkan_smoke.c -ldl -o target/vk/vulkan_smoke

#include <dlfcn.h>
#include <errno.h>
#include <stdbool.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t VkResult;

typedef struct VkInstance_T *VkInstance;
typedef struct VkPhysicalDevice_T *VkPhysicalDevice;
typedef struct VkDevice_T *VkDevice;
typedef struct VkQueue_T *VkQueue;
typedef struct VkCommandBuffer_T *VkCommandBuffer;

typedef uint64_t VkBuffer;
typedef uint64_t VkDeviceMemory;
typedef uint64_t VkCommandPool;
typedef uint64_t VkFence;
typedef uint64_t VkShaderModule;
typedef uint64_t VkDescriptorSetLayout;
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkDescriptorSet;
typedef uint64_t VkPipelineLayout;
typedef uint64_t VkPipeline;
typedef uint64_t VkPipelineCache;
typedef uint64_t VkImage;
typedef uint64_t VkImageView;
typedef uint64_t VkRenderPass;
typedef uint64_t VkFramebuffer;

enum {
    VK_SUCCESS = 0,
    VK_TIMEOUT = 2,
    VK_INCOMPLETE = 5,
    VK_ERROR_OUT_OF_HOST_MEMORY = -1,
    VK_ERROR_DEVICE_LOST = -4,
    VK_STRUCTURE_TYPE_APPLICATION_INFO = 0,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
    VK_STRUCTURE_TYPE_SUBMIT_INFO = 4,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
    VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO = 14,
    VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO = 15,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
    VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO = 19,
    VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO = 20,
    VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO = 22,
    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO = 23,
    VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO = 24,
    VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO = 25,
    VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO = 26,
    VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO = 28,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35,
    VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO = 37,
    VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO = 38,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
    VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO = 43,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT = 1000212000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT = 1000353000,
};

enum {
    VK_API_VERSION_1_3 = (1u << 22) | (3u << 12),
    VK_API_VERSION_1_4 = (1u << 22) | (4u << 12),
    VK_QUEUE_GRAPHICS_BIT = 0x1,
    VK_QUEUE_COMPUTE_BIT = 0x2,
    VK_QUEUE_TRANSFER_BIT = 0x4,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x1,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x2,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x4,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x1,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x2,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x20,
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT = 0x80,
    VK_SHARING_MODE_EXCLUSIVE = 0,
    VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x1,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7,
    VK_SHADER_STAGE_VERTEX_BIT = 0x1,
    VK_SHADER_STAGE_FRAGMENT_BIT = 0x10,
    VK_SHADER_STAGE_COMPUTE_BIT = 0x20,
    VK_PIPELINE_BIND_POINT_GRAPHICS = 0,
    VK_PIPELINE_BIND_POINT_COMPUTE = 1,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT = 0x1,
    VK_PIPELINE_STAGE_VERTEX_INPUT_BIT = 0x4,
    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT = 0x100,
    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT = 0x200,
    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT = 0x400,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x800,
    VK_PIPELINE_STAGE_TRANSFER_BIT = 0x1000,
    VK_PIPELINE_STAGE_HOST_BIT = 0x4000,
    VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT = 0x4,
    VK_ACCESS_SHADER_READ_BIT = 0x20,
    VK_ACCESS_SHADER_WRITE_BIT = 0x40,
    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT = 0x100,
    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT = 0x200,
    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT = 0x400,
    VK_ACCESS_TRANSFER_READ_BIT = 0x800,
    VK_ACCESS_TRANSFER_WRITE_BIT = 0x1000,
    VK_ACCESS_HOST_READ_BIT = 0x2000,
    VK_FORMAT_R8G8B8A8_UNORM = 37,
    VK_FORMAT_R32G32B32_SFLOAT = 106,
    VK_FORMAT_D32_SFLOAT = 126,
    VK_FORMAT_D24_UNORM_S8_UINT = 129,
    VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT = 0x200,
    VK_IMAGE_TYPE_2D = 1,
    VK_IMAGE_VIEW_TYPE_2D = 1,
    VK_IMAGE_TILING_OPTIMAL = 0,
    VK_SAMPLE_COUNT_1_BIT = 0x1,
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT = 0x1,
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT = 0x10,
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT = 0x20,
    VK_IMAGE_ASPECT_COLOR_BIT = 0x1,
    VK_IMAGE_ASPECT_DEPTH_BIT = 0x2,
    VK_IMAGE_LAYOUT_UNDEFINED = 0,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL = 2,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL = 3,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL = 6,
    VK_ATTACHMENT_LOAD_OP_CLEAR = 1,
    VK_ATTACHMENT_LOAD_OP_DONT_CARE = 2,
    VK_ATTACHMENT_STORE_OP_STORE = 0,
    VK_ATTACHMENT_STORE_OP_DONT_CARE = 1,
    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST = 3,
    VK_POLYGON_MODE_FILL = 0,
    VK_CULL_MODE_NONE = 0,
    VK_FRONT_FACE_COUNTER_CLOCKWISE = 0,
    VK_COMPARE_OP_LESS = 1,
    VK_VERTEX_INPUT_RATE_VERTEX = 0,
    VK_COLOR_COMPONENT_RGBA_BITS = 0xf,
    VK_SUBPASS_CONTENTS_INLINE = 0,
    VK_SUBPASS_EXTERNAL = 0xffffffffu,
};

typedef struct {
    uint32_t sType;
    const void *pNext;
    const char *pApplicationName;
    uint32_t applicationVersion;
    const char *pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
} VkApplicationInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    const VkApplicationInfo *pApplicationInfo;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    uint8_t pad[1024];
} VkPhysicalDeviceProperties;

typedef struct {
    uint32_t sType;
    void *pNext;
    VkBool32 hasPrimary;
    VkBool32 hasRender;
    int64_t primaryMajor;
    int64_t primaryMinor;
    int64_t renderMajor;
    int64_t renderMinor;
} VkPhysicalDeviceDrmPropertiesEXT;

typedef struct {
    uint32_t sType;
    void *pNext;
    uint32_t pciDomain, pciBus, pciDevice, pciFunction;
} VkPhysicalDevicePCIBusInfoPropertiesEXT;

typedef struct VkExtensionProperties {
    char extensionName[256];
    uint32_t specVersion;
} VkExtensionProperties;

typedef struct {
    uint32_t sType;
    void *pNext;
    VkPhysicalDeviceProperties properties;
} VkPhysicalDeviceProperties2;

typedef struct {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImageTransferGranularity[3];
} VkQueueFamilyProperties;

typedef struct {
    VkFlags propertyFlags;
    uint32_t heapIndex;
} VkMemoryType;

typedef struct {
    VkDeviceSize size;
    VkFlags flags;
} VkMemoryHeap;

typedef struct {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
} VkPhysicalDeviceMemoryProperties;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo *pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
    const void *pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    uint32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
} VkMemoryRequirements;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkCommandPool commandPool;
    uint32_t level;
    uint32_t commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    const void *pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
} VkBufferCopy;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags srcAccessMask;
    VkFlags dstAccessMask;
} VkMemoryBarrier;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t waitSemaphoreCount;
    const uint64_t *pWaitSemaphores;
    const VkFlags *pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBuffer *pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const uint64_t *pSignalSemaphores;
} VkSubmitInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
} VkFenceCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    size_t codeSize;
    const uint32_t *pCode;
} VkShaderModuleCreateInfo;

typedef struct {
    uint32_t binding;
    uint32_t descriptorType;
    uint32_t descriptorCount;
    VkFlags stageFlags;
    const uint64_t *pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding *pBindings;
} VkDescriptorSetLayoutCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayout *pSetLayouts;
    uint32_t pushConstantRangeCount;
    const void *pPushConstantRanges;
} VkPipelineLayoutCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    VkFlags stage;
    VkShaderModule module;
    const char *pName;
    const void *pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
} VkComputePipelineCreateInfo;

typedef struct {
    uint32_t type;
    uint32_t descriptorCount;
} VkDescriptorPoolSize;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t maxSets;
    uint32_t poolSizeCount;
    const VkDescriptorPoolSize *pPoolSizes;
} VkDescriptorPoolCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount;
    const VkDescriptorSetLayout *pSetLayouts;
} VkDescriptorSetAllocateInfo;

typedef struct {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
} VkDescriptorBufferInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkDescriptorSet dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    uint32_t descriptorType;
    const void *pImageInfo;
    const VkDescriptorBufferInfo *pBufferInfo;
    const uint64_t *pTexelBufferView;
} VkWriteDescriptorSet;

typedef struct {
    VkFlags linearTilingFeatures;
    VkFlags optimalTilingFeatures;
    VkFlags bufferFeatures;
} VkFormatProperties;

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
} VkExtent3D;

typedef struct {
    uint32_t width;
    uint32_t height;
} VkExtent2D;

typedef struct {
    int32_t x;
    int32_t y;
} VkOffset2D;

typedef struct {
    int32_t x;
    int32_t y;
    int32_t z;
} VkOffset3D;

typedef struct {
    VkOffset2D offset;
    VkExtent2D extent;
} VkRect2D;

typedef struct {
    float x;
    float y;
    float width;
    float height;
    float minDepth;
    float maxDepth;
} VkViewport;

typedef struct {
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

typedef struct {
    uint32_t r;
    uint32_t g;
    uint32_t b;
    uint32_t a;
} VkComponentMapping;

typedef struct {
    VkFlags aspectMask;
    uint32_t baseMipLevel;
    uint32_t levelCount;
    uint32_t baseArrayLayer;
    uint32_t layerCount;
} VkImageSubresourceRange;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    VkImage image;
    uint32_t viewType;
    uint32_t format;
    VkComponentMapping components;
    VkImageSubresourceRange subresourceRange;
} VkImageViewCreateInfo;

typedef struct {
    VkFlags aspectMask;
    uint32_t mipLevel;
    uint32_t baseArrayLayer;
    uint32_t layerCount;
} VkImageSubresourceLayers;

typedef struct {
    VkDeviceSize bufferOffset;
    uint32_t bufferRowLength;
    uint32_t bufferImageHeight;
    VkImageSubresourceLayers imageSubresource;
    VkOffset3D imageOffset;
    VkExtent3D imageExtent;
} VkBufferImageCopy;

typedef struct {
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

typedef struct {
    uint32_t attachment;
    uint32_t layout;
} VkAttachmentReference;

typedef struct {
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

typedef struct {
    uint32_t srcSubpass;
    uint32_t dstSubpass;
    VkFlags srcStageMask;
    VkFlags dstStageMask;
    VkFlags srcAccessMask;
    VkFlags dstAccessMask;
    VkFlags dependencyFlags;
} VkSubpassDependency;

typedef struct {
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

typedef struct {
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

typedef struct {
    uint32_t binding;
    uint32_t stride;
    uint32_t inputRate;
} VkVertexInputBindingDescription;

typedef struct {
    uint32_t location;
    uint32_t binding;
    uint32_t format;
    uint32_t offset;
} VkVertexInputAttributeDescription;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t vertexBindingDescriptionCount;
    const VkVertexInputBindingDescription *pVertexBindingDescriptions;
    uint32_t vertexAttributeDescriptionCount;
    const VkVertexInputAttributeDescription *pVertexAttributeDescriptions;
} VkPipelineVertexInputStateCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t topology;
    VkBool32 primitiveRestartEnable;
} VkPipelineInputAssemblyStateCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t viewportCount;
    const VkViewport *pViewports;
    uint32_t scissorCount;
    const VkRect2D *pScissors;
} VkPipelineViewportStateCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    VkBool32 depthClampEnable;
    VkBool32 rasterizerDiscardEnable;
    uint32_t polygonMode;
    VkFlags cullMode;
    uint32_t frontFace;
    VkBool32 depthBiasEnable;
    float depthBiasConstantFactor;
    float depthBiasClamp;
    float depthBiasSlopeFactor;
    float lineWidth;
} VkPipelineRasterizationStateCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t rasterizationSamples;
    VkBool32 sampleShadingEnable;
    float minSampleShading;
    const uint32_t *pSampleMask;
    VkBool32 alphaToCoverageEnable;
    VkBool32 alphaToOneEnable;
} VkPipelineMultisampleStateCreateInfo;

typedef struct {
    uint32_t failOp;
    uint32_t passOp;
    uint32_t depthFailOp;
    uint32_t compareOp;
    uint32_t compareMask;
    uint32_t writeMask;
    uint32_t reference;
} VkStencilOpState;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    VkBool32 depthTestEnable;
    VkBool32 depthWriteEnable;
    uint32_t depthCompareOp;
    VkBool32 depthBoundsTestEnable;
    VkBool32 stencilTestEnable;
    VkStencilOpState front;
    VkStencilOpState back;
    float minDepthBounds;
    float maxDepthBounds;
} VkPipelineDepthStencilStateCreateInfo;

typedef struct {
    VkBool32 blendEnable;
    uint32_t srcColorBlendFactor;
    uint32_t dstColorBlendFactor;
    uint32_t colorBlendOp;
    uint32_t srcAlphaBlendFactor;
    uint32_t dstAlphaBlendFactor;
    uint32_t alphaBlendOp;
    VkFlags colorWriteMask;
} VkPipelineColorBlendAttachmentState;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    VkBool32 logicOpEnable;
    uint32_t logicOp;
    uint32_t attachmentCount;
    const VkPipelineColorBlendAttachmentState *pAttachments;
    float blendConstants[4];
} VkPipelineColorBlendStateCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t stageCount;
    const VkPipelineShaderStageCreateInfo *pStages;
    const VkPipelineVertexInputStateCreateInfo *pVertexInputState;
    const VkPipelineInputAssemblyStateCreateInfo *pInputAssemblyState;
    const void *pTessellationState;
    const VkPipelineViewportStateCreateInfo *pViewportState;
    const VkPipelineRasterizationStateCreateInfo *pRasterizationState;
    const VkPipelineMultisampleStateCreateInfo *pMultisampleState;
    const VkPipelineDepthStencilStateCreateInfo *pDepthStencilState;
    const VkPipelineColorBlendStateCreateInfo *pColorBlendState;
    const void *pDynamicState;
    VkPipelineLayout layout;
    VkRenderPass renderPass;
    uint32_t subpass;
    VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
} VkGraphicsPipelineCreateInfo;

typedef union {
    float float32[4];
    int32_t int32[4];
    uint32_t uint32[4];
} VkClearColorValue;

typedef struct {
    float depth;
    uint32_t stencil;
} VkClearDepthStencilValue;

typedef union {
    VkClearColorValue color;
    VkClearDepthStencilValue depthStencil;
} VkClearValue;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkRenderPass renderPass;
    VkFramebuffer framebuffer;
    VkRect2D renderArea;
    uint32_t clearValueCount;
    const VkClearValue *pClearValues;
} VkRenderPassBeginInfo;

// DRM UAPI structs matching NVIDIA 580.126.09 nvidia-drm-ioctl.h
struct drm_version_uapi {
    int version_major;
    int version_minor;
    int version_patchlevel;
    size_t name_len;
    char *name;
    size_t date_len;
    char *date;
    size_t desc_len;
    char *desc;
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

#define DRM_IOCTL_VERSION_UAPI _IOWR('d', 0x00, struct drm_version_uapi)
#define DRM_IOCTL_NVIDIA_GET_DEV_INFO _IOWR('d', 0x40 + 0x03, struct drm_nvidia_get_dev_info_params)
#define DRM_IOCTL_NVIDIA_FENCE_SUPPORTED _IO('d', 0x40 + 0x04)
#define DRM_IOCTL_NVIDIA_GET_CLIENT_CAPABILITY _IOWR('d', 0x40 + 0x08, struct drm_nvidia_get_client_capability_params)
#define DRM_IOCTL_NVIDIA_DMABUF_SUPPORTED _IO('d', 0x40 + 0x0f)

struct drm_target_info {
    int64_t dev_major;
    int64_t dev_minor;
    uint32_t gpu_id;
    bool has_sysfs_parent;
    struct stat sysfs_parent;
};

static int open_nvidia_drm_node(const char *explicit_path, char *out_path, size_t out_sz) {
    char cand[64];
    for (int pass = 0; pass < 2; pass++) {
        int limit = explicit_path ? 1 : 8;
        for (int idx = 0; idx < limit; idx++) {
            const char *path = explicit_path;
            if (!path) {
                if (pass == 0)
                    snprintf(cand, sizeof(cand), "/dev/dri/renderD%d", 128 + idx);
                else
                    snprintf(cand, sizeof(cand), "/dev/dri/card%d", idx);
                path = cand;
            }
            int fd = open(path, O_RDWR);
            if (fd < 0)
                continue;
            char name[64] = {0}, date[64] = {0}, desc[128] = {0};
            struct drm_version_uapi ver = {
                .name_len = sizeof(name) - 1, .name = name,
                .date_len = sizeof(date) - 1, .date = date,
                .desc_len = sizeof(desc) - 1, .desc = desc,
            };
            if (ioctl(fd, DRM_IOCTL_VERSION_UAPI, &ver) == 0 && strcmp(name, "nvidia-drm") == 0) {
                snprintf(out_path, out_sz, "%s", path);
                return fd;
            }
            close(fd);
            if (explicit_path)
                return -1;
        }
        if (explicit_path)
            break;
    }
    return -1;
}

static int check_drm_uapi(const char *explicit_path, struct drm_target_info *out) {
    char used[64] = {0};
    int fd = open_nvidia_drm_node(explicit_path, used, sizeof(used));
    if (fd < 0) {
        fprintf(stderr, "DRM: no nvidia-drm node found\n");
        return -1;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        fprintf(stderr, "DRM: fstat(%s) failed: %s\n", used, strerror(errno));
        close(fd);
        return -1;
    }
    char node_parent[64];
    snprintf(node_parent, sizeof(node_parent), "/sys/dev/char/%u:%u/device",
             major(st.st_rdev), minor(st.st_rdev));
    out->has_sysfs_parent = stat(node_parent, &out->sysfs_parent) == 0;

    struct drm_nvidia_get_dev_info_params info = {0};
    if (ioctl(fd, DRM_IOCTL_NVIDIA_GET_DEV_INFO, &info) != 0) {
        fprintf(stderr, "DRM: GET_DEV_INFO failed: %s\n", strerror(errno));
        close(fd);
        return -1;
    }

    int fence_rc = ioctl(fd, DRM_IOCTL_NVIDIA_FENCE_SUPPORTED);
    int fence_err = fence_rc == 0 ? 0 : errno;
    int dmabuf_rc = ioctl(fd, DRM_IOCTL_NVIDIA_DMABUF_SUPPORTED);
    int dmabuf_err = dmabuf_rc == 0 ? 0 : errno;
    struct drm_nvidia_get_client_capability_params cap = {.capability = 1, .value = 0};
    int cap_rc = ioctl(fd, DRM_IOCTL_NVIDIA_GET_CLIENT_CAPABILITY, &cap);
    int cap_err = cap_rc == 0 ? 0 : errno;
    close(fd);
    // Stock nvidia-drm-drv.c (580.178.04) registers NVIDIA_GET_CLIENT_CAPABILITY without
    // DRM_RENDER_ALLOW, and so does the standalone nvidia_rs_drm: on a render node the DRM core
    // refuses it with EACCES before the driver sees it. Only a primary node must answer.
    bool render_node = minor(st.st_rdev) >= 128;
    bool cap_ok = cap_rc == 0 || (render_node && cap_err == EACCES);

    printf("DRM_OK node=%s dev=%u:%u driver=nvidia-drm gpu_id=0x%x primary=%u alloc=%u fence_err=%d dmabuf_err=%d cap1_rc=%d cap1_err=%d cap1=%llu\n",
           used, major(st.st_rdev), minor(st.st_rdev), info.gpu_id, info.primary_index,
           info.supports_alloc, fence_err, dmabuf_err, cap_rc, cap_err, (unsigned long long)cap.value);

    if (info.gpu_id == 0 || !cap_ok ||
        (fence_rc != 0 && fence_err != EOPNOTSUPP) ||
        (dmabuf_rc != 0 && dmabuf_err != EOPNOTSUPP)) {
        fprintf(stderr, "DRM: unexpected UAPI values\n");
        return -1;
    }
    out->dev_major = (int64_t)major(st.st_rdev);
    out->dev_minor = (int64_t)minor(st.st_rdev);
    out->gpu_id = info.gpu_id;
    return 0;
}

// SPIR-V 1.0 compute shader:
//   layout(local_size_x = 64) in;
//   layout(set = 0, binding = 0) buffer Buf { uint data[]; };
//   void main() { uint i = gl_GlobalInvocationID.x; data[i] = data[i] * 3u + 7u; }
static const uint32_t kComputeSpv[] = {
    // Header: magic, SPIR-V 1.0, generator=0, bound=26, schema=0
    0x07230203u, 0x00010000u, 0u, 26u, 0u,
    // OpCapability Shader
    (2u << 16) | 17u, 1u,
    // OpMemoryModel Logical GLSL450
    (3u << 16) | 14u, 0u, 1u,
    // OpEntryPoint GLCompute %4 "main" %11
    (6u << 16) | 15u, 5u, 4u, 0x6e69616du, 0x00000000u, 11u,
    // OpExecutionMode %4 LocalSize 64 1 1
    (6u << 16) | 16u, 4u, 17u, 64u, 1u, 1u,
    // OpDecorate %11 BuiltIn GlobalInvocationId(28)
    (4u << 16) | 71u, 11u, 11u, 28u,
    // OpDecorate %12 ArrayStride 4
    (4u << 16) | 71u, 12u, 6u, 4u,
    // OpMemberDecorate %13 0 Offset 0
    (5u << 16) | 72u, 13u, 0u, 35u, 0u,
    // OpDecorate %13 BufferBlock(3)
    (3u << 16) | 71u, 13u, 3u,
    // OpDecorate %15 DescriptorSet 0
    (4u << 16) | 71u, 15u, 34u, 0u,
    // OpDecorate %15 Binding 0
    (4u << 16) | 71u, 15u, 33u, 0u,
    // Types & constants
    (2u << 16) | 19u, 2u,                  // %2 = OpTypeVoid
    (3u << 16) | 33u, 3u, 2u,              // %3 = OpTypeFunction %2
    (4u << 16) | 21u, 6u, 32u, 0u,         // %6 = OpTypeInt 32 0 (u32)
    (4u << 16) | 43u, 6u, 7u, 0u,          // %7 = OpConstant %6 0
    (4u << 16) | 43u, 6u, 8u, 3u,          // %8 = OpConstant %6 3
    (4u << 16) | 43u, 6u, 18u, 7u,         // %18 = OpConstant %6 7
    (4u << 16) | 23u, 9u, 6u, 3u,          // %9 = OpTypeVector %6 3
    (4u << 16) | 32u, 10u, 1u, 9u,         // %10 = OpTypePointer Input %9
    (4u << 16) | 59u, 10u, 11u, 1u,        // %11 = OpVariable %10 Input
    (3u << 16) | 29u, 12u, 6u,             // %12 = OpTypeRuntimeArray %6
    (3u << 16) | 30u, 13u, 12u,            // %13 = OpTypeStruct %12
    (4u << 16) | 32u, 14u, 2u, 13u,        // %14 = OpTypePointer Uniform %13
    (4u << 16) | 59u, 14u, 15u, 2u,        // %15 = OpVariable %14 Uniform
    (4u << 16) | 32u, 16u, 1u, 6u,         // %16 = OpTypePointer Input %6
    (4u << 16) | 32u, 17u, 2u, 6u,         // %17 = OpTypePointer Uniform %6
    // Function %4 = main()
    (5u << 16) | 54u, 2u, 4u, 0u, 3u,      // OpFunction %2 %4 None %3
    (2u << 16) | 248u, 5u,                 // %5 = OpLabel
    (5u << 16) | 65u, 16u, 19u, 11u, 7u,   // %19 = OpAccessChain %16 %11 %7
    (4u << 16) | 61u, 6u, 20u, 19u,        // %20 = OpLoad %6 %19
    (6u << 16) | 65u, 17u, 21u, 15u, 7u, 20u, // %21 = OpAccessChain %17 %15 %7 %20
    (4u << 16) | 61u, 6u, 22u, 21u,        // %22 = OpLoad %6 %21
    (5u << 16) | 132u, 6u, 23u, 22u, 8u,   // %23 = OpIMul %6 %22 %8
    (5u << 16) | 128u, 6u, 24u, 23u, 18u,  // %24 = OpIAdd %6 %23 %18
    (3u << 16) | 62u, 21u, 24u,            // OpStore %21 %24
    (1u << 16) | 253u,                     // OpReturn
    (1u << 16) | 56u,                      // OpFunctionEnd
};

// SPIR-V 1.0 vertex shader (glslc --target-env=vulkan1.0 -O):
//   #version 450
//   layout(location = 0) in vec3 inPos;
//   layout(location = 1) in vec3 inColor;
//   layout(location = 0) out vec3 fragColor;
//   void main() {
//       gl_Position = vec4(inPos, 1.0);
//       fragColor = inColor;
//   }
static const uint32_t kVertSpv[] = {
    0x07230203u, 0x00010000u, 0x000d000bu, 0x0000001fu,
    0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
    0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0009000fu, 0x00000000u, 0x00000004u, 0x6e69616du,
    0x00000000u, 0x0000000du, 0x00000012u, 0x0000001cu,
    0x0000001du, 0x00030047u, 0x0000000bu, 0x00000002u,
    0x00050048u, 0x0000000bu, 0x00000000u, 0x0000000bu,
    0x00000000u, 0x00050048u, 0x0000000bu, 0x00000001u,
    0x0000000bu, 0x00000001u, 0x00050048u, 0x0000000bu,
    0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u,
    0x0000000bu, 0x00000003u, 0x0000000bu, 0x00000004u,
    0x00040047u, 0x00000012u, 0x0000001eu, 0x00000000u,
    0x00040047u, 0x0000001cu, 0x0000001eu, 0x00000000u,
    0x00040047u, 0x0000001du, 0x0000001eu, 0x00000001u,
    0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
    0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
    0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u,
    0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u,
    0x0004002bu, 0x00000008u, 0x00000009u, 0x00000001u,
    0x0004001cu, 0x0000000au, 0x00000006u, 0x00000009u,
    0x0006001eu, 0x0000000bu, 0x00000007u, 0x00000006u,
    0x0000000au, 0x0000000au, 0x00040020u, 0x0000000cu,
    0x00000003u, 0x0000000bu, 0x0004003bu, 0x0000000cu,
    0x0000000du, 0x00000003u, 0x00040015u, 0x0000000eu,
    0x00000020u, 0x00000001u, 0x0004002bu, 0x0000000eu,
    0x0000000fu, 0x00000000u, 0x00040017u, 0x00000010u,
    0x00000006u, 0x00000003u, 0x00040020u, 0x00000011u,
    0x00000001u, 0x00000010u, 0x0004003bu, 0x00000011u,
    0x00000012u, 0x00000001u, 0x0004002bu, 0x00000006u,
    0x00000014u, 0x3f800000u, 0x00040020u, 0x00000019u,
    0x00000003u, 0x00000007u, 0x00040020u, 0x0000001bu,
    0x00000003u, 0x00000010u, 0x0004003bu, 0x0000001bu,
    0x0000001cu, 0x00000003u, 0x0004003bu, 0x00000011u,
    0x0000001du, 0x00000001u, 0x00050036u, 0x00000002u,
    0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
    0x00000005u, 0x0004003du, 0x00000010u, 0x00000013u,
    0x00000012u, 0x00050051u, 0x00000006u, 0x00000015u,
    0x00000013u, 0x00000000u, 0x00050051u, 0x00000006u,
    0x00000016u, 0x00000013u, 0x00000001u, 0x00050051u,
    0x00000006u, 0x00000017u, 0x00000013u, 0x00000002u,
    0x00070050u, 0x00000007u, 0x00000018u, 0x00000015u,
    0x00000016u, 0x00000017u, 0x00000014u, 0x00050041u,
    0x00000019u, 0x0000001au, 0x0000000du, 0x0000000fu,
    0x0003003eu, 0x0000001au, 0x00000018u, 0x0004003du,
    0x00000010u, 0x0000001eu, 0x0000001du, 0x0003003eu,
    0x0000001cu, 0x0000001eu, 0x000100fdu, 0x00010038u,
};

// SPIR-V 1.0 fragment shader (glslc --target-env=vulkan1.0 -O):
//   #version 450
//   layout(location = 0) in vec3 fragColor;
//   layout(location = 0) out vec4 outColor;
//   void main() {
//       outColor = vec4(fragColor, 1.0);
//   }
static const uint32_t kFragSpv[] = {
    0x07230203u, 0x00010000u, 0x000d000bu, 0x00000013u,
    0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
    0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du,
    0x00000000u, 0x00000009u, 0x0000000cu, 0x00030010u,
    0x00000004u, 0x00000007u, 0x00040047u, 0x00000009u,
    0x0000001eu, 0x00000000u, 0x00040047u, 0x0000000cu,
    0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u,
    0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u,
    0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u,
    0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u,
    0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u,
    0x00000009u, 0x00000003u, 0x00040017u, 0x0000000au,
    0x00000006u, 0x00000003u, 0x00040020u, 0x0000000bu,
    0x00000001u, 0x0000000au, 0x0004003bu, 0x0000000bu,
    0x0000000cu, 0x00000001u, 0x0004002bu, 0x00000006u,
    0x0000000eu, 0x3f800000u, 0x00050036u, 0x00000002u,
    0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
    0x00000005u, 0x0004003du, 0x0000000au, 0x0000000du,
    0x0000000cu, 0x00050051u, 0x00000006u, 0x0000000fu,
    0x0000000du, 0x00000000u, 0x00050051u, 0x00000006u,
    0x00000010u, 0x0000000du, 0x00000001u, 0x00050051u,
    0x00000006u, 0x00000011u, 0x0000000du, 0x00000002u,
    0x00070050u, 0x00000007u, 0x00000012u, 0x0000000fu,
    0x00000010u, 0x00000011u, 0x0000000eu, 0x0003003eu,
    0x00000009u, 0x00000012u, 0x000100fdu, 0x00010038u,
};

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((bits & (1u << i)) && ((mp->memoryTypes[i].propertyFlags & req) == req)) {
            return i;
        }
    }
    return UINT32_MAX;
}

typedef VkResult (*PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t *, VkPhysicalDevice *);
typedef VkResult (*PFN_vkEnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char *,
                                                            uint32_t *, VkExtensionProperties *);

/* A count can change before the fill. Never select from a partial list. */
enum { ENUMERATION_ATTEMPTS = 4 };

static VkResult enumerate_devices(PFN_vkEnumeratePhysicalDevices enumerate, VkInstance inst,
                                  uint32_t *count, VkPhysicalDevice **devices) {
    for (unsigned attempt = 0; attempt < ENUMERATION_ATTEMPTS; attempt++) {
        VkResult r = enumerate(inst, count, NULL);
        if (r != VK_SUCCESS || *count == 0) return r;
        VkPhysicalDevice *list = calloc(*count, sizeof(*list));
        if (!list) return VK_ERROR_OUT_OF_HOST_MEMORY;
        r = enumerate(inst, count, list);
        if (r == VK_SUCCESS) {
            *devices = list;
            return VK_SUCCESS;
        }
        free(list);
        if (r != VK_INCOMPLETE) return r;
    }
    return VK_INCOMPLETE;
}

static VkResult identity_extensions(PFN_vkEnumerateDeviceExtensionProperties enumerate,
                                    VkPhysicalDevice pd, bool *has_drm, bool *has_pci) {
    for (unsigned attempt = 0; attempt < ENUMERATION_ATTEMPTS; attempt++) {
        uint32_t count = 0;
        VkResult r = enumerate(pd, NULL, &count, NULL);
        if (r != VK_SUCCESS || count == 0) return r;
        VkExtensionProperties *list = calloc(count, sizeof(*list));
        if (!list) return VK_ERROR_OUT_OF_HOST_MEMORY;
        r = enumerate(pd, NULL, &count, list);
        if (r == VK_SUCCESS) {
            for (uint32_t i = 0; i < count; i++) {
                if (!strcmp(list[i].extensionName, "VK_EXT_physical_device_drm")) *has_drm = true;
                /* Revision 2 defines the four uint32_t PCI address fields. */
                if (!strcmp(list[i].extensionName, "VK_EXT_pci_bus_info") && list[i].specVersion >= 2)
                    *has_pci = true;
            }
        }
        free(list);
        if (r != VK_INCOMPLETE) return r;
    }
    return VK_INCOMPLETE;
}

static bool same_pci_device(const struct drm_target_info *drm, const VkPhysicalDevicePCIBusInfoPropertiesEXT *pci) {
    char pci_device[80];
    struct stat pci_stat;
    snprintf(pci_device, sizeof(pci_device), "/sys/bus/pci/devices/%04x:%02x:%02x.%x",
             pci->pciDomain, pci->pciBus, pci->pciDevice, pci->pciFunction);
    return drm->has_sysfs_parent && stat(pci_device, &pci_stat) == 0 &&
           drm->sysfs_parent.st_dev == pci_stat.st_dev && drm->sysfs_parent.st_ino == pci_stat.st_ino;
}

#define VK_LOAD(name) fn_##name = dlsym(lib, #name); if (!fn_##name) { fprintf(stderr, "missing %s\n", #name); return 1; }
#define VK_CHECK(expr) do { VkResult _r = (expr); if (_r != VK_SUCCESS) { fprintf(stderr, "FAIL %s -> %d\n", #expr, _r); return 1; } } while (0)

int main(int argc, char **argv) {
    struct drm_target_info drm_target = {0};
    const char *explicit_drm = argc > 1 ? argv[1] : NULL;
    if (check_drm_uapi(explicit_drm, &drm_target) != 0) {
        return 1;
    }

    void *lib = dlopen("libvulkan.so.1", RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "dlopen libvulkan.so.1 failed: %s\n", dlerror());
        return 1;
    }

    VkResult (*fn_vkEnumerateInstanceVersion)(uint32_t *);
    VkResult (*fn_vkCreateInstance)(const VkInstanceCreateInfo *, const void *, VkInstance *);
    void (*fn_vkDestroyInstance)(VkInstance, const void *);
    PFN_vkEnumeratePhysicalDevices fn_vkEnumeratePhysicalDevices;
    PFN_vkEnumerateDeviceExtensionProperties fn_vkEnumerateDeviceExtensionProperties;
    void (*fn_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties *);
    void (*fn_vkGetPhysicalDeviceProperties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2 *);
    void (*fn_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
    void (*fn_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);
    VkResult (*fn_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *, VkDevice *);
    void (*fn_vkDestroyDevice)(VkDevice, const void *);
    void (*fn_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue *);
    VkResult (*fn_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo *, const void *, VkBuffer *);
    void (*fn_vkDestroyBuffer)(VkDevice, VkBuffer, const void *);
    void (*fn_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements *);
    VkResult (*fn_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo *, const void *, VkDeviceMemory *);
    void (*fn_vkFreeMemory)(VkDevice, VkDeviceMemory, const void *);
    VkResult (*fn_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
    VkResult (*fn_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void **);
    void (*fn_vkUnmapMemory)(VkDevice, VkDeviceMemory);
    VkResult (*fn_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo *, const void *, VkCommandPool *);
    void (*fn_vkDestroyCommandPool)(VkDevice, VkCommandPool, const void *);
    VkResult (*fn_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
    VkResult (*fn_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
    VkResult (*fn_vkEndCommandBuffer)(VkCommandBuffer);
    void (*fn_vkCmdFillBuffer)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t);
    void (*fn_vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy *);
    void (*fn_vkCmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier *, uint32_t, const void *, uint32_t, const void *);
    VkResult (*fn_vkCreateFence)(VkDevice, const VkFenceCreateInfo *, const void *, VkFence *);
    void (*fn_vkDestroyFence)(VkDevice, VkFence, const void *);
    VkResult (*fn_vkWaitForFences)(VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t);
    VkResult (*fn_vkResetFences)(VkDevice, uint32_t, const VkFence *);
    VkResult (*fn_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);
    VkResult (*fn_vkQueueWaitIdle)(VkQueue);
    VkResult (*fn_vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo *, const void *, VkShaderModule *);
    void (*fn_vkDestroyShaderModule)(VkDevice, VkShaderModule, const void *);
    VkResult (*fn_vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo *, const void *, VkDescriptorSetLayout *);
    void (*fn_vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void *);
    VkResult (*fn_vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo *, const void *, VkPipelineLayout *);
    void (*fn_vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void *);
    VkResult (*fn_vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo *, const void *, VkPipeline *);
    void (*fn_vkDestroyPipeline)(VkDevice, VkPipeline, const void *);
    VkResult (*fn_vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo *, const void *, VkDescriptorPool *);
    void (*fn_vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void *);
    VkResult (*fn_vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo *, VkDescriptorSet *);
    void (*fn_vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet *, uint32_t, const void *);
    void (*fn_vkCmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline);
    void (*fn_vkCmdBindDescriptorSets)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet *, uint32_t, const uint32_t *);
    void (*fn_vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);

    VK_LOAD(vkEnumerateInstanceVersion);
    VK_LOAD(vkCreateInstance);
    VK_LOAD(vkDestroyInstance);
    VK_LOAD(vkEnumeratePhysicalDevices);
    VK_LOAD(vkEnumerateDeviceExtensionProperties);
    VK_LOAD(vkGetPhysicalDeviceProperties);
    VK_LOAD(vkGetPhysicalDeviceProperties2);
    VK_LOAD(vkGetPhysicalDeviceQueueFamilyProperties);
    VK_LOAD(vkGetPhysicalDeviceMemoryProperties);
    VK_LOAD(vkCreateDevice);
    VK_LOAD(vkDestroyDevice);
    VK_LOAD(vkGetDeviceQueue);
    VK_LOAD(vkCreateBuffer);
    VK_LOAD(vkDestroyBuffer);
    VK_LOAD(vkGetBufferMemoryRequirements);
    VK_LOAD(vkAllocateMemory);
    VK_LOAD(vkFreeMemory);
    VK_LOAD(vkBindBufferMemory);
    VK_LOAD(vkMapMemory);
    VK_LOAD(vkUnmapMemory);
    VK_LOAD(vkCreateCommandPool);
    VK_LOAD(vkDestroyCommandPool);
    VK_LOAD(vkAllocateCommandBuffers);
    VK_LOAD(vkBeginCommandBuffer);
    VK_LOAD(vkEndCommandBuffer);
    VK_LOAD(vkCmdFillBuffer);
    VK_LOAD(vkCmdCopyBuffer);
    VK_LOAD(vkCmdPipelineBarrier);
    VK_LOAD(vkCreateFence);
    VK_LOAD(vkDestroyFence);
    VK_LOAD(vkWaitForFences);
    VK_LOAD(vkResetFences);
    VK_LOAD(vkQueueSubmit);
    VK_LOAD(vkQueueWaitIdle);
    VK_LOAD(vkCreateShaderModule);
    VK_LOAD(vkDestroyShaderModule);
    VK_LOAD(vkCreateDescriptorSetLayout);
    VK_LOAD(vkDestroyDescriptorSetLayout);
    VK_LOAD(vkCreatePipelineLayout);
    VK_LOAD(vkDestroyPipelineLayout);
    VK_LOAD(vkCreateComputePipelines);
    VK_LOAD(vkDestroyPipeline);
    VK_LOAD(vkCreateDescriptorPool);
    VK_LOAD(vkDestroyDescriptorPool);
    VK_LOAD(vkAllocateDescriptorSets);
    VK_LOAD(vkUpdateDescriptorSets);
    VK_LOAD(vkCmdBindPipeline);
    VK_LOAD(vkCmdBindDescriptorSets);
    VK_LOAD(vkCmdDispatch);

    uint32_t loader_ver = 0;
    VK_CHECK(fn_vkEnumerateInstanceVersion(&loader_ver));
    // The device must be Vulkan 1.4 (checked below); the loader only needs 1.3, which is what
    // Ubuntu 24.04 / Debian 13 ship (1.3.275). Ask the instance for what the loader offers.
    if (loader_ver < VK_API_VERSION_1_3) {
        fprintf(stderr, "Vulkan loader version %u.%u.%u < 1.3.0\n",
                (loader_ver >> 22) & 0x7f, (loader_ver >> 12) & 0x3ff, loader_ver & 0xfff);
        return 1;
    }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "nvdriver_vk_smoke",
        .apiVersion = loader_ver >= VK_API_VERSION_1_4 ? VK_API_VERSION_1_4 : VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = NULL;
    VK_CHECK(fn_vkCreateInstance(&ici, NULL, &inst));

    uint32_t dev_count = 0;
    VkPhysicalDevice *pds = NULL;
    VK_CHECK(enumerate_devices(fn_vkEnumeratePhysicalDevices, inst, &dev_count, &pds));
    if (dev_count == 0) {
        free(pds);
        fprintf(stderr, "No Vulkan physical devices found\n");
        return 1;
    }

    VkPhysicalDevice pd = NULL, pci_match = NULL;
    uint32_t pci_matches = 0;
    VkPhysicalDeviceProperties props;
    for (uint32_t i = 0; i < dev_count; i++) {
        fn_vkGetPhysicalDeviceProperties(pds[i], &props);
        if (props.vendorID != 0x10de || props.apiVersion < VK_API_VERSION_1_4) continue;

        bool has_drm = false, has_pci = false;
        VkResult r = identity_extensions(fn_vkEnumerateDeviceExtensionProperties, pds[i],
                                         &has_drm, &has_pci);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "vkEnumerateDeviceExtensionProperties failed: %d\n", r);
            free(pds);
            return 1;
        }
        if (!has_drm && !has_pci) continue;
        VkPhysicalDevicePCIBusInfoPropertiesEXT pci = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT,
        };
        VkPhysicalDeviceDrmPropertiesEXT drm = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT,
            .pNext = has_pci ? &pci : NULL,
        };
        VkPhysicalDeviceProperties2 p2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = has_drm ? (void *)&drm : (void *)&pci,
        };
        fn_vkGetPhysicalDeviceProperties2(pds[i], &p2);
        if ((drm.hasRender && drm.renderMajor == drm_target.dev_major &&
             drm.renderMinor == drm_target.dev_minor) ||
            (drm.hasPrimary && drm.primaryMajor == drm_target.dev_major &&
             drm.primaryMinor == drm_target.dev_minor)) {
            pd = pds[i];
            break;
        }
        if (has_pci && same_pci_device(&drm_target, &pci)) {
            pci_matches++;
            if (!drm.hasRender && !drm.hasPrimary) pci_match = pds[i];
        }
    }
    free(pds);
    bool matched_by_pci = !pd && pci_match && pci_matches == 1;
    if (matched_by_pci) pd = pci_match;
    if (!pd) {
        fprintf(stderr, "No unique NVIDIA Vulkan 1.4+ physical device matched DRM node %lld:%lld\n",
                (long long)drm_target.dev_major, (long long)drm_target.dev_minor);
        return 1;
    }
    fn_vkGetPhysicalDeviceProperties(pd, &props);
    printf("VK_DEVICE name=\"%s\" vendor=0x%04x device=0x%04x api=%u.%u.%u match=%s\n",
           props.deviceName, props.vendorID, props.deviceID,
           (props.apiVersion >> 22) & 0x7f, (props.apiVersion >> 12) & 0x3ff, props.apiVersion & 0xfff,
           matched_by_pci ? "pci" : "drm");

    uint32_t qf_count = 0;
    fn_vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, NULL);
    VkQueueFamilyProperties qfs[16];
    if (qf_count > 16) qf_count = 16;
    fn_vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs);
    uint32_t qf_idx = UINT32_MAX;
    bool qf_has_graphics = false;
    for (uint32_t i = 0; i < qf_count; i++) {
        if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            qf_idx = i;
            qf_has_graphics = true;
            break;
        }
    }
    if (qf_idx == UINT32_MAX) {
        for (uint32_t i = 0; i < qf_count; i++) {
            if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                qf_idx = i;
                break;
            }
        }
    }
    if (qf_idx == UINT32_MAX) {
        fprintf(stderr, "No compute queue family\n");
        return 1;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qf_idx,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    VkDevice dev = NULL;
    VK_CHECK(fn_vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue queue = NULL;
    fn_vkGetDeviceQueue(dev, qf_idx, 0, &queue);

    VkPhysicalDeviceMemoryProperties mp;
    fn_vkGetPhysicalDeviceMemoryProperties(pd, &mp);

    const uint32_t N = 256;
    const VkDeviceSize buf_bytes = N * sizeof(uint32_t);

    VkBufferCreateInfo bci_dev = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = buf_bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBufferCreateInfo bci_host = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = buf_bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer dev_buf = 0, host_buf = 0;
    VK_CHECK(fn_vkCreateBuffer(dev, &bci_dev, NULL, &dev_buf));
    VK_CHECK(fn_vkCreateBuffer(dev, &bci_host, NULL, &host_buf));

    VkMemoryRequirements req_dev, req_host;
    fn_vkGetBufferMemoryRequirements(dev, dev_buf, &req_dev);
    fn_vkGetBufferMemoryRequirements(dev, host_buf, &req_host);

    uint32_t mt_dev = find_mem_type(&mp, req_dev.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    uint32_t mt_host = find_mem_type(&mp, req_host.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt_dev == UINT32_MAX || mt_host == UINT32_MAX) {
        fprintf(stderr, "Missing memory type (dev=%u host=%u)\n", mt_dev, mt_host);
        return 1;
    }

    VkMemoryAllocateInfo mai_dev = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req_dev.size,
        .memoryTypeIndex = mt_dev,
    };
    VkMemoryAllocateInfo mai_host = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req_host.size,
        .memoryTypeIndex = mt_host,
    };
    VkDeviceMemory dev_mem = 0, host_mem = 0;
    VK_CHECK(fn_vkAllocateMemory(dev, &mai_dev, NULL, &dev_mem));
    VK_CHECK(fn_vkAllocateMemory(dev, &mai_host, NULL, &host_mem));
    VK_CHECK(fn_vkBindBufferMemory(dev, dev_buf, dev_mem, 0));
    VK_CHECK(fn_vkBindBufferMemory(dev, host_buf, host_mem, 0));

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = qf_idx,
    };
    VkCommandPool pool = 0;
    VK_CHECK(fn_vkCreateCommandPool(dev, &cpci, NULL, &pool));

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 2,
    };
    VkCommandBuffer cbs[2] = {NULL, NULL};
    VK_CHECK(fn_vkAllocateCommandBuffers(dev, &cbai, cbs));

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = 0;
    VK_CHECK(fn_vkCreateFence(dev, &fci, NULL, &fence));

    // ---- Test 1: Hardware VRAM Fill + DMA Copy ----
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VK_CHECK(fn_vkBeginCommandBuffer(cbs[0], &cbbi));
    fn_vkCmdFillBuffer(cbs[0], dev_buf, 0, buf_bytes, 0xdeadbeefu);
    VkMemoryBarrier bar_fill = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
    };
    fn_vkCmdPipelineBarrier(cbs[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 1, &bar_fill, 0, NULL, 0, NULL);
    VkBufferCopy copy_region = {.srcOffset = 0, .dstOffset = 0, .size = buf_bytes};
    fn_vkCmdCopyBuffer(cbs[0], dev_buf, host_buf, 1, &copy_region);
    VkMemoryBarrier bar_host_read = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    fn_vkCmdPipelineBarrier(cbs[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                            0, 1, &bar_host_read, 0, NULL, 0, NULL);
    VK_CHECK(fn_vkEndCommandBuffer(cbs[0]));

    VkSubmitInfo si0 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cbs[0],
    };
    VK_CHECK(fn_vkQueueSubmit(queue, 1, &si0, fence));
    VK_CHECK(fn_vkWaitForFences(dev, 1, &fence, 1, 5000000000ULL));
    VK_CHECK(fn_vkResetFences(dev, 1, &fence));

    uint32_t *mapped = NULL;
    VK_CHECK(fn_vkMapMemory(dev, host_mem, 0, buf_bytes, 0, (void **)&mapped));
    uint32_t fill_bad = 0;
    for (uint32_t i = 0; i < N; i++) {
        if (mapped[i] != 0xdeadbeefu) {
            if (fill_bad < 4) fprintf(stderr, "FILL mismatch [%u]=0x%08x\n", i, mapped[i]);
            fill_bad++;
        }
    }
    if (fill_bad != 0) {
        fprintf(stderr, "VK_TRANSFER_FAIL mismatches=%u\n", fill_bad);
        return 1;
    }
    printf("VK_TRANSFER_OK dwords=%u pattern=0xdeadbeef\n", N);

    // ---- Test 2: Hardware SPIR-V Compute Dispatch (data[i] = data[i] * 3 + 7) ----
    for (uint32_t i = 0; i < N; i++) {
        mapped[i] = 100u + i;
    }

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(kComputeSpv),
        .pCode = kComputeSpv,
    };
    VkShaderModule shader = 0;
    VK_CHECK(fn_vkCreateShaderModule(dev, &smci, NULL, &shader));

    VkDescriptorSetLayoutBinding dslb = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &dslb,
    };
    VkDescriptorSetLayout dsl = 0;
    VK_CHECK(fn_vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));

    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
    };
    VkPipelineLayout pl = 0;
    VK_CHECK(fn_vkCreatePipelineLayout(dev, &plci, NULL, &pl));

    VkComputePipelineCreateInfo cp_info = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = shader,
            .pName = "main",
        },
        .layout = pl,
    };
    VkPipeline pipe = 0;
    VK_CHECK(fn_vkCreateComputePipelines(dev, 0, 1, &cp_info, NULL, &pipe));

    VkDescriptorPoolSize dps = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    VkDescriptorPool dpool = 0;
    VK_CHECK(fn_vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VkDescriptorSet dset = 0;
    VK_CHECK(fn_vkAllocateDescriptorSets(dev, &dsai, &dset));

    VkDescriptorBufferInfo dbi = {.buffer = dev_buf, .offset = 0, .range = buf_bytes};
    VkWriteDescriptorSet wds = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = dset,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &dbi,
    };
    fn_vkUpdateDescriptorSets(dev, 1, &wds, 0, NULL);

    VK_CHECK(fn_vkBeginCommandBuffer(cbs[1], &cbbi));
    fn_vkCmdCopyBuffer(cbs[1], host_buf, dev_buf, 1, &copy_region);
    VkMemoryBarrier bar_h2c = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    fn_vkCmdPipelineBarrier(cbs[1], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 1, &bar_h2c, 0, NULL, 0, NULL);
    fn_vkCmdBindPipeline(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    fn_vkCmdBindDescriptorSets(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, NULL);
    fn_vkCmdDispatch(cbs[1], N / 64, 1, 1);
    VkMemoryBarrier bar_c2h = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
    };
    fn_vkCmdPipelineBarrier(cbs[1], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 1, &bar_c2h, 0, NULL, 0, NULL);
    fn_vkCmdCopyBuffer(cbs[1], dev_buf, host_buf, 1, &copy_region);
    fn_vkCmdPipelineBarrier(cbs[1], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                            0, 1, &bar_host_read, 0, NULL, 0, NULL);
    VK_CHECK(fn_vkEndCommandBuffer(cbs[1]));

    VkSubmitInfo si1 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cbs[1],
    };
    VK_CHECK(fn_vkQueueSubmit(queue, 1, &si1, fence));
    VK_CHECK(fn_vkWaitForFences(dev, 1, &fence, 1, 5000000000ULL));
    VK_CHECK(fn_vkQueueWaitIdle(queue));

    uint32_t comp_bad = 0;
    for (uint32_t i = 0; i < N; i++) {
        uint32_t want = (100u + i) * 3u + 7u;
        if (mapped[i] != want) {
            if (comp_bad < 4) fprintf(stderr, "COMPUTE mismatch [%u]=%u want=%u\n", i, mapped[i], want);
            comp_bad++;
        }
    }
    if (comp_bad != 0) {
        fprintf(stderr, "VK_COMPUTE_FAIL mismatches=%u\n", comp_bad);
        return 1;
    }
    printf("VK_COMPUTE_OK dwords=%u sample0=%u sample255=%u\n", N, mapped[0], mapped[N - 1]);

    // ---- Test 3: Hardware SPIR-V 3D Graphics Pipeline Draw (Color + Depth + Z-Test) ----
    int gfx_rc = 0;
    bool gfx_can_destroy = true;
    if (!qf_has_graphics) {
        printf("VK_GRAPHICS_SKIP reason=no_graphics_queue\n");
    } else {
        void (*fn_vkGetPhysicalDeviceFormatProperties)(VkPhysicalDevice, uint32_t, VkFormatProperties *) = NULL;
        VkResult (*fn_vkCreateImage)(VkDevice, const VkImageCreateInfo *, const void *, VkImage *) = NULL;
        void (*fn_vkDestroyImage)(VkDevice, VkImage, const void *) = NULL;
        void (*fn_vkGetImageMemoryRequirements)(VkDevice, VkImage, VkMemoryRequirements *) = NULL;
        VkResult (*fn_vkBindImageMemory)(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize) = NULL;
        VkResult (*fn_vkCreateImageView)(VkDevice, const VkImageViewCreateInfo *, const void *, VkImageView *) = NULL;
        void (*fn_vkDestroyImageView)(VkDevice, VkImageView, const void *) = NULL;
        VkResult (*fn_vkCreateRenderPass)(VkDevice, const VkRenderPassCreateInfo *, const void *, VkRenderPass *) = NULL;
        void (*fn_vkDestroyRenderPass)(VkDevice, VkRenderPass, const void *) = NULL;
        VkResult (*fn_vkCreateFramebuffer)(VkDevice, const VkFramebufferCreateInfo *, const void *, VkFramebuffer *) = NULL;
        void (*fn_vkDestroyFramebuffer)(VkDevice, VkFramebuffer, const void *) = NULL;
        VkResult (*fn_vkCreateGraphicsPipelines)(VkDevice, VkPipelineCache, uint32_t, const VkGraphicsPipelineCreateInfo *, const void *, VkPipeline *) = NULL;
        void (*fn_vkCmdBeginRenderPass)(VkCommandBuffer, const VkRenderPassBeginInfo *, uint32_t) = NULL;
        void (*fn_vkCmdEndRenderPass)(VkCommandBuffer) = NULL;
        void (*fn_vkCmdBindVertexBuffers)(VkCommandBuffer, uint32_t, uint32_t, const VkBuffer *, const VkDeviceSize *) = NULL;
        void (*fn_vkCmdDraw)(VkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t) = NULL;
        void (*fn_vkCmdCopyImageToBuffer)(VkCommandBuffer, VkImage, uint32_t, VkBuffer, uint32_t, const VkBufferImageCopy *) = NULL;

        VkImage color_img = 0, depth_img = 0;
        VkDeviceMemory color_mem = 0, depth_mem = 0;
        VkImageView color_view = 0, depth_view = 0;
        VkBuffer vtx_dev_buf = 0, gfx_host_buf = 0;
        VkDeviceMemory vtx_mem = 0, gfx_host_mem = 0;
        uint8_t *gfx_host_ptr = NULL;
        VkRenderPass rpass = 0;
        VkFramebuffer fb = 0;
        VkShaderModule vs = 0, fs = 0;
        VkPipelineLayout gfx_pl = 0;
        VkPipeline gfx_pipe = 0;
        bool gfx_submitted = false;
        bool gfx_completed = false;

#define GFX_LOAD(name) do { fn_##name = dlsym(lib, #name); if (!fn_##name) { fprintf(stderr, "missing %s\n", #name); gfx_rc = 1; goto gfx_cleanup; } } while (0)
#define GFX_CHECK(expr) do { VkResult _r = (expr); if (_r != VK_SUCCESS) { fprintf(stderr, "FAIL %s -> %d\n", #expr, _r); gfx_rc = 1; goto gfx_cleanup; } } while (0)

        GFX_LOAD(vkGetPhysicalDeviceFormatProperties);
        GFX_LOAD(vkCreateImage);
        GFX_LOAD(vkDestroyImage);
        GFX_LOAD(vkGetImageMemoryRequirements);
        GFX_LOAD(vkBindImageMemory);
        GFX_LOAD(vkCreateImageView);
        GFX_LOAD(vkDestroyImageView);
        GFX_LOAD(vkCreateRenderPass);
        GFX_LOAD(vkDestroyRenderPass);
        GFX_LOAD(vkCreateFramebuffer);
        GFX_LOAD(vkDestroyFramebuffer);
        GFX_LOAD(vkCreateGraphicsPipelines);
        GFX_LOAD(vkCmdBeginRenderPass);
        GFX_LOAD(vkCmdEndRenderPass);
        GFX_LOAD(vkCmdBindVertexBuffers);
        GFX_LOAD(vkCmdDraw);
        GFX_LOAD(vkCmdCopyImageToBuffer);

        const uint32_t W = 64, H = 64;
        const VkDeviceSize img_bytes = (VkDeviceSize)W * H * 4u;

        VkFormatProperties d24_fp = {0};
        fn_vkGetPhysicalDeviceFormatProperties(pd, VK_FORMAT_D24_UNORM_S8_UINT, &d24_fp);
        uint32_t depth_fmt = (d24_fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
            ? VK_FORMAT_D24_UNORM_S8_UINT
            : VK_FORMAT_D32_SFLOAT;

        VkImageCreateInfo color_ici = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .extent = {W, H, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        VkImageCreateInfo depth_ici = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = depth_fmt,
            .extent = {W, H, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        GFX_CHECK(fn_vkCreateImage(dev, &color_ici, NULL, &color_img));
        GFX_CHECK(fn_vkCreateImage(dev, &depth_ici, NULL, &depth_img));

        VkMemoryRequirements req_color, req_depth;
        fn_vkGetImageMemoryRequirements(dev, color_img, &req_color);
        fn_vkGetImageMemoryRequirements(dev, depth_img, &req_depth);
        uint32_t mt_color = find_mem_type(&mp, req_color.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        uint32_t mt_depth = find_mem_type(&mp, req_depth.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt_color == UINT32_MAX || mt_depth == UINT32_MAX) {
            fprintf(stderr, "Missing image memory type (color=%u depth=%u)\n", mt_color, mt_depth);
            gfx_rc = 1;
            goto gfx_cleanup;
        }
        VkMemoryAllocateInfo mai_color = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req_color.size,
            .memoryTypeIndex = mt_color,
        };
        VkMemoryAllocateInfo mai_depth = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req_depth.size,
            .memoryTypeIndex = mt_depth,
        };
        GFX_CHECK(fn_vkAllocateMemory(dev, &mai_color, NULL, &color_mem));
        GFX_CHECK(fn_vkAllocateMemory(dev, &mai_depth, NULL, &depth_mem));
        GFX_CHECK(fn_vkBindImageMemory(dev, color_img, color_mem, 0));
        GFX_CHECK(fn_vkBindImageMemory(dev, depth_img, depth_mem, 0));

        VkImageViewCreateInfo color_ivci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = color_img,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        VkImageViewCreateInfo depth_ivci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = depth_img,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = depth_fmt,
            .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
        };
        GFX_CHECK(fn_vkCreateImageView(dev, &color_ivci, NULL, &color_view));
        GFX_CHECK(fn_vkCreateImageView(dev, &depth_ivci, NULL, &depth_view));

        // Vertex buffer: two integer-pixel-aligned overlapping quads (12 vertices total):
        //   Quad 1 (near green, z=0.25, drawn FIRST): pixels [8, 40) x [8, 40) -> 1024 px.
        //   Quad 2 (far red,    z=0.75, drawn SECOND): pixels [24, 56) x [24, 56).
        //   Depth test (LESS) keeps overlap [24, 40) x [24, 40) green -> 768 red, 2304 bg.
        typedef struct { float x, y, z, r, g, b; } GfxVertex;
        static const GfxVertex kQuads[12] = {
            // Near green quad (z = 0.25)
            {-0.75f, -0.75f, 0.25f, 0.0f, 1.0f, 0.0f},
            { 0.25f, -0.75f, 0.25f, 0.0f, 1.0f, 0.0f},
            { 0.25f,  0.25f, 0.25f, 0.0f, 1.0f, 0.0f},
            {-0.75f, -0.75f, 0.25f, 0.0f, 1.0f, 0.0f},
            { 0.25f,  0.25f, 0.25f, 0.0f, 1.0f, 0.0f},
            {-0.75f,  0.25f, 0.25f, 0.0f, 1.0f, 0.0f},
            // Far red quad (z = 0.75)
            {-0.25f, -0.25f, 0.75f, 1.0f, 0.0f, 0.0f},
            { 0.75f, -0.25f, 0.75f, 1.0f, 0.0f, 0.0f},
            { 0.75f,  0.75f, 0.75f, 1.0f, 0.0f, 0.0f},
            {-0.25f, -0.25f, 0.75f, 1.0f, 0.0f, 0.0f},
            { 0.75f,  0.75f, 0.75f, 1.0f, 0.0f, 0.0f},
            {-0.25f,  0.75f, 0.75f, 1.0f, 0.0f, 0.0f},
        };
        const VkDeviceSize vtx_bytes = sizeof(kQuads);

        VkBufferCreateInfo bci_vtx_dev = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = vtx_bytes,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        VkBufferCreateInfo bci_gfx_host = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = img_bytes,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        GFX_CHECK(fn_vkCreateBuffer(dev, &bci_vtx_dev, NULL, &vtx_dev_buf));
        GFX_CHECK(fn_vkCreateBuffer(dev, &bci_gfx_host, NULL, &gfx_host_buf));

        VkMemoryRequirements req_vtx, req_gfx_host;
        fn_vkGetBufferMemoryRequirements(dev, vtx_dev_buf, &req_vtx);
        fn_vkGetBufferMemoryRequirements(dev, gfx_host_buf, &req_gfx_host);
        uint32_t mt_vtx = find_mem_type(&mp, req_vtx.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        uint32_t mt_gfx_host = find_mem_type(&mp, req_gfx_host.memoryTypeBits,
                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mt_vtx == UINT32_MAX || mt_gfx_host == UINT32_MAX) {
            fprintf(stderr, "Missing gfx buffer memory type (vtx=%u host=%u)\n", mt_vtx, mt_gfx_host);
            gfx_rc = 1;
            goto gfx_cleanup;
        }
        VkMemoryAllocateInfo mai_vtx = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req_vtx.size,
            .memoryTypeIndex = mt_vtx,
        };
        VkMemoryAllocateInfo mai_gfx_host = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req_gfx_host.size,
            .memoryTypeIndex = mt_gfx_host,
        };
        GFX_CHECK(fn_vkAllocateMemory(dev, &mai_vtx, NULL, &vtx_mem));
        GFX_CHECK(fn_vkAllocateMemory(dev, &mai_gfx_host, NULL, &gfx_host_mem));
        GFX_CHECK(fn_vkBindBufferMemory(dev, vtx_dev_buf, vtx_mem, 0));
        GFX_CHECK(fn_vkBindBufferMemory(dev, gfx_host_buf, gfx_host_mem, 0));

        void *gfx_mapped = NULL;
        GFX_CHECK(fn_vkMapMemory(dev, gfx_host_mem, 0, img_bytes, 0, &gfx_mapped));
        gfx_host_ptr = (uint8_t *)gfx_mapped;
        memset(gfx_host_ptr, 0, (size_t)img_bytes);
        memcpy(gfx_host_ptr, kQuads, sizeof(kQuads));

        VkAttachmentDescription attachments[2] = {
            {
                .format = VK_FORMAT_R8G8B8A8_UNORM,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            },
            {
                .format = depth_fmt,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            },
        };
        VkAttachmentReference color_ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference depth_ref = {1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription subpass = {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = 1,
            .pColorAttachments = &color_ref,
            .pDepthStencilAttachment = &depth_ref,
        };
        VkSubpassDependency deps[2] = {
            {
                .srcSubpass = VK_SUBPASS_EXTERNAL,
                .dstSubpass = 0,
                .srcStageMask = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            },
            {
                .srcSubpass = 0,
                .dstSubpass = VK_SUBPASS_EXTERNAL,
                .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT,
                .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            },
        };
        VkRenderPassCreateInfo rpci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 2,
            .pAttachments = attachments,
            .subpassCount = 1,
            .pSubpasses = &subpass,
            .dependencyCount = 2,
            .pDependencies = deps,
        };
        GFX_CHECK(fn_vkCreateRenderPass(dev, &rpci, NULL, &rpass));

        VkImageView fb_views[2] = {color_view, depth_view};
        VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = rpass,
            .attachmentCount = 2,
            .pAttachments = fb_views,
            .width = W,
            .height = H,
            .layers = 1,
        };
        GFX_CHECK(fn_vkCreateFramebuffer(dev, &fbci, NULL, &fb));

        VkShaderModuleCreateInfo vs_ci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = sizeof(kVertSpv),
            .pCode = kVertSpv,
        };
        VkShaderModuleCreateInfo fs_ci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = sizeof(kFragSpv),
            .pCode = kFragSpv,
        };
        GFX_CHECK(fn_vkCreateShaderModule(dev, &vs_ci, NULL, &vs));
        GFX_CHECK(fn_vkCreateShaderModule(dev, &fs_ci, NULL, &fs));

        VkPipelineLayoutCreateInfo gfx_plci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        };
        GFX_CHECK(fn_vkCreatePipelineLayout(dev, &gfx_plci, NULL, &gfx_pl));

        VkPipelineShaderStageCreateInfo stages[2] = {
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_VERTEX_BIT,
                .module = vs,
                .pName = "main",
            },
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                .module = fs,
                .pName = "main",
            },
        };
        VkVertexInputBindingDescription vbind = {
            .binding = 0,
            .stride = sizeof(GfxVertex),
            .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
        };
        VkVertexInputAttributeDescription vattrs[2] = {
            {.location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = 0},
            {.location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = 3u * sizeof(float)},
        };
        VkPipelineVertexInputStateCreateInfo vi = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .vertexBindingDescriptionCount = 1,
            .pVertexBindingDescriptions = &vbind,
            .vertexAttributeDescriptionCount = 2,
            .pVertexAttributeDescriptions = vattrs,
        };
        VkPipelineInputAssemblyStateCreateInfo ia = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        };
        VkViewport vp = {0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
        VkRect2D scissor = {{0, 0}, {W, H}};
        VkPipelineViewportStateCreateInfo vps = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .pViewports = &vp,
            .scissorCount = 1,
            .pScissors = &scissor,
        };
        VkPipelineRasterizationStateCreateInfo rs = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = VK_CULL_MODE_NONE,
            .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
            .lineWidth = 1.0f,
        };
        VkPipelineMultisampleStateCreateInfo ms = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        };
        VkPipelineDepthStencilStateCreateInfo ds = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = 1,
            .depthWriteEnable = 1,
            .depthCompareOp = VK_COMPARE_OP_LESS,
        };
        VkPipelineColorBlendAttachmentState cba = {
            .colorWriteMask = VK_COLOR_COMPONENT_RGBA_BITS,
        };
        VkPipelineColorBlendStateCreateInfo cb_state = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &cba,
        };
        VkGraphicsPipelineCreateInfo gpci = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .stageCount = 2,
            .pStages = stages,
            .pVertexInputState = &vi,
            .pInputAssemblyState = &ia,
            .pViewportState = &vps,
            .pRasterizationState = &rs,
            .pMultisampleState = &ms,
            .pDepthStencilState = &ds,
            .pColorBlendState = &cb_state,
            .layout = gfx_pl,
            .renderPass = rpass,
            .subpass = 0,
            .basePipelineIndex = -1,
        };
        GFX_CHECK(fn_vkCreateGraphicsPipelines(dev, 0, 1, &gpci, NULL, &gfx_pipe));

        VkCommandBufferAllocateInfo gfx_cbai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        VkCommandBuffer cb_gfx = NULL;
        GFX_CHECK(fn_vkAllocateCommandBuffers(dev, &gfx_cbai, &cb_gfx));
        GFX_CHECK(fn_vkResetFences(dev, 1, &fence));

        GFX_CHECK(fn_vkBeginCommandBuffer(cb_gfx, &cbbi));
        VkBufferCopy vtx_copy = {.srcOffset = 0, .dstOffset = 0, .size = vtx_bytes};
        fn_vkCmdCopyBuffer(cb_gfx, gfx_host_buf, vtx_dev_buf, 1, &vtx_copy);
        VkMemoryBarrier bar_vtx = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
        };
        fn_vkCmdPipelineBarrier(cb_gfx, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                                0, 1, &bar_vtx, 0, NULL, 0, NULL);

        VkClearValue clears[2] = {0};
        clears[0].color.float32[0] = 16.0f / 255.0f;
        clears[0].color.float32[1] = 32.0f / 255.0f;
        clears[0].color.float32[2] = 48.0f / 255.0f;
        clears[0].color.float32[3] = 1.0f;
        clears[1].depthStencil.depth = 1.0f;
        clears[1].depthStencil.stencil = 0;

        VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = rpass,
            .framebuffer = fb,
            .renderArea = {{0, 0}, {W, H}},
            .clearValueCount = 2,
            .pClearValues = clears,
        };
        fn_vkCmdBeginRenderPass(cb_gfx, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        fn_vkCmdBindPipeline(cb_gfx, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
        VkDeviceSize vtx_off = 0;
        fn_vkCmdBindVertexBuffers(cb_gfx, 0, 1, &vtx_dev_buf, &vtx_off);
        fn_vkCmdDraw(cb_gfx, 12, 1, 0, 0);
        fn_vkCmdEndRenderPass(cb_gfx);

        VkBufferImageCopy img_copy = {
            .bufferOffset = 0,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageOffset = {0, 0, 0},
            .imageExtent = {W, H, 1},
        };
        fn_vkCmdCopyImageToBuffer(cb_gfx, color_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                  gfx_host_buf, 1, &img_copy);
        fn_vkCmdPipelineBarrier(cb_gfx, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                0, 1, &bar_host_read, 0, NULL, 0, NULL);
        GFX_CHECK(fn_vkEndCommandBuffer(cb_gfx));

        VkSubmitInfo si2 = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb_gfx,
        };
        GFX_CHECK(fn_vkQueueSubmit(queue, 1, &si2, fence));
        gfx_submitted = true;
        VkResult wait_r = fn_vkWaitForFences(dev, 1, &fence, 1, 5000000000ULL);
        if (wait_r != VK_SUCCESS) {
            fprintf(stderr, "FAIL fn_vkWaitForFences(gfx) -> %d%s\n", wait_r,
                    wait_r == VK_TIMEOUT ? " (timeout)" : "");
            if (wait_r == VK_ERROR_DEVICE_LOST) gfx_completed = true;
            gfx_rc = 1;
            goto gfx_cleanup;
        }
        gfx_completed = true;
        GFX_CHECK(fn_vkQueueWaitIdle(queue));

        const uint8_t want_bg[4] = {16, 32, 48, 255};
        const uint8_t want_green[4] = {0, 255, 0, 255};
        const uint8_t want_red[4] = {255, 0, 0, 255};
        const uint32_t kWantFnv1a = 0x49850bc5u;
        uint32_t bg_cnt = 0, green_cnt = 0, red_cnt = 0, other_cnt = 0, pos_bad = 0;
        uint32_t fnv1a = 2166136261u;
        for (uint32_t y = 0; y < H; y++) {
            for (uint32_t x = 0; x < W; x++) {
                const uint8_t *px = gfx_host_ptr + ((size_t)y * W + x) * 4u;
                for (uint32_t c = 0; c < 4u; c++) {
                    fnv1a ^= px[c];
                    fnv1a *= 16777619u;
                }
                if (memcmp(px, want_bg, 4) == 0) bg_cnt++;
                else if (memcmp(px, want_green, 4) == 0) green_cnt++;
                else if (memcmp(px, want_red, 4) == 0) red_cnt++;
                else other_cnt++;

                bool in_green = (x >= 8u && x < 40u && y >= 8u && y < 40u);
                bool in_red = (!in_green && x >= 24u && x < 56u && y >= 24u && y < 56u);
                const uint8_t *want = in_green ? want_green : (in_red ? want_red : want_bg);
                if (memcmp(px, want, 4) != 0) {
                    if (pos_bad < 4u) {
                        fprintf(stderr, "GFX pixel (%u,%u)=(%u,%u,%u,%u) want=(%u,%u,%u,%u)\n",
                                x, y, px[0], px[1], px[2], px[3],
                                want[0], want[1], want[2], want[3]);
                    }
                    pos_bad++;
                }
            }
        }
        const uint8_t *p_bg = gfx_host_ptr + ((size_t)2u * W + 2u) * 4u;
        const uint8_t *p_grn = gfx_host_ptr + ((size_t)12u * W + 12u) * 4u;
        const uint8_t *p_z = gfx_host_ptr + ((size_t)32u * W + 32u) * 4u;
        const uint8_t *p_red = gfx_host_ptr + ((size_t)48u * W + 48u) * 4u;
        if (bg_cnt != 2304u || green_cnt != 1024u || red_cnt != 768u || other_cnt != 0u ||
            pos_bad != 0u || fnv1a != kWantFnv1a ||
            memcmp(p_bg, want_bg, 4) != 0 || memcmp(p_grn, want_green, 4) != 0 ||
            memcmp(p_z, want_green, 4) != 0 || memcmp(p_red, want_red, 4) != 0) {
            fprintf(stderr,
                    "VK_GRAPHICS_FAIL bg=%u green=%u red=%u other=%u pos_bad=%u fnv1a=0x%08x want_fnv1a=0x%08x "
                    "p_bg=(%u,%u,%u,%u) p_grn=(%u,%u,%u,%u) p_z=(%u,%u,%u,%u) p_red=(%u,%u,%u,%u)\n",
                    bg_cnt, green_cnt, red_cnt, other_cnt, pos_bad, fnv1a, kWantFnv1a,
                    p_bg[0], p_bg[1], p_bg[2], p_bg[3],
                    p_grn[0], p_grn[1], p_grn[2], p_grn[3],
                    p_z[0], p_z[1], p_z[2], p_z[3],
                    p_red[0], p_red[1], p_red[2], p_red[3]);
            gfx_rc = 1;
            goto gfx_cleanup;
        }
        printf("VK_GRAPHICS_OK extent=%ux%u depth_fmt=%u bg=%u green=%u red=%u fnv1a=0x%08x\n",
               W, H, depth_fmt, bg_cnt, green_cnt, red_cnt, fnv1a);

gfx_cleanup:
#undef GFX_CHECK
#undef GFX_LOAD
        if (gfx_submitted && !gfx_completed) {
            VkResult poll_r = fn_vkWaitForFences(dev, 1, &fence, 1, 0);
            if (poll_r != VK_SUCCESS && poll_r != VK_ERROR_DEVICE_LOST) {
                fprintf(stderr,
                        "WARN: gfx fence still pending (rc=%d); skipping destroy of in-flight handles\n",
                        poll_r);
                gfx_can_destroy = false;
            }
        }
        if (gfx_host_ptr) fn_vkUnmapMemory(dev, gfx_host_mem);
        if (gfx_can_destroy) {
            if (gfx_pipe) fn_vkDestroyPipeline(dev, gfx_pipe, NULL);
            if (gfx_pl) fn_vkDestroyPipelineLayout(dev, gfx_pl, NULL);
            if (fs) fn_vkDestroyShaderModule(dev, fs, NULL);
            if (vs) fn_vkDestroyShaderModule(dev, vs, NULL);
            if (fb) fn_vkDestroyFramebuffer(dev, fb, NULL);
            if (rpass) fn_vkDestroyRenderPass(dev, rpass, NULL);
            if (gfx_host_buf) fn_vkDestroyBuffer(dev, gfx_host_buf, NULL);
            if (vtx_dev_buf) fn_vkDestroyBuffer(dev, vtx_dev_buf, NULL);
            if (gfx_host_mem) fn_vkFreeMemory(dev, gfx_host_mem, NULL);
            if (vtx_mem) fn_vkFreeMemory(dev, vtx_mem, NULL);
            if (depth_view) fn_vkDestroyImageView(dev, depth_view, NULL);
            if (color_view) fn_vkDestroyImageView(dev, color_view, NULL);
            if (depth_img) fn_vkDestroyImage(dev, depth_img, NULL);
            if (color_img) fn_vkDestroyImage(dev, color_img, NULL);
            if (depth_mem) fn_vkFreeMemory(dev, depth_mem, NULL);
            if (color_mem) fn_vkFreeMemory(dev, color_mem, NULL);
        }
    }

    fn_vkUnmapMemory(dev, host_mem);
    if (gfx_can_destroy) {
        fn_vkDestroyDescriptorPool(dev, dpool, NULL);
        fn_vkDestroyPipeline(dev, pipe, NULL);
        fn_vkDestroyPipelineLayout(dev, pl, NULL);
        fn_vkDestroyDescriptorSetLayout(dev, dsl, NULL);
        fn_vkDestroyShaderModule(dev, shader, NULL);
        fn_vkDestroyFence(dev, fence, NULL);
        fn_vkDestroyCommandPool(dev, pool, NULL);
        fn_vkDestroyBuffer(dev, host_buf, NULL);
        fn_vkDestroyBuffer(dev, dev_buf, NULL);
        fn_vkFreeMemory(dev, host_mem, NULL);
        fn_vkFreeMemory(dev, dev_mem, NULL);
        fn_vkDestroyDevice(dev, NULL);
        fn_vkDestroyInstance(inst, NULL);
    }
    if (gfx_rc != 0) return 1;
    printf("VK_SMOKE_PASS\n");
    return 0;
}
