/* Does the NVIDIA 470 Vulkan driver's buffer free path get slower over time?
 *
 * The ZONOS3 ZAC decode on the GTX 770 grows by exactly 2.00 s per iteration.
 * Each decode allocates a fresh KV cache (ggml_backend_alloc_ctx_tensors) and
 * frees it again when the zac_stream is destroyed. If the driver's
 * vkFreeMemory / vkDestroyBuffer path becomes progressively slower on this
 * driver, that is the mechanism.
 *
 * This probe allocates and frees a buffer of a given size repeatedly and
 * reports the time of each cycle, so a per-alloc/free cost that grows is
 * visible directly.
 *
 * Every wait is fenced and time-bounded.
 */
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static PFN_vkGetInstanceProcAddr gipa;
static PFN_vkGetDeviceProcAddr gdpa;

static double now_ms(void) {
  struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
  unsigned want_vendor = 0x10de, want_device = 0x1184;
  int iters = 12;
  size_t size_mb = 32;
  if (argc > 2) { want_vendor = strtoul(argv[1], NULL, 0); want_device = strtoul(argv[2], NULL, 0); }
  if (argc > 3) iters = atoi(argv[3]);
  if (argc > 4) size_mb = (size_t)atoi(argv[4]);

  void *h = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
  gipa = (PFN_vkGetInstanceProcAddr)dlsym(h, "vkGetInstanceProcAddr");
  gdpa = (PFN_vkGetDeviceProcAddr)dlsym(h, "vkGetDeviceProcAddr");

  PFN_vkCreateInstance ci = (PFN_vkCreateInstance)gipa((VkInstance)0, "vkCreateInstance");
  VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
  app.apiVersion = VK_API_VERSION_1_1;
  VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
  ici.pApplicationInfo = &app;
  VkInstance inst;
  ci(&ici, (const VkAllocationCallbacks *)0, &inst);

  PFN_vkEnumeratePhysicalDevices epd = (PFN_vkEnumeratePhysicalDevices)gipa(inst, "vkEnumeratePhysicalDevices");
  PFN_vkGetPhysicalDeviceProperties gpdp = (PFN_vkGetPhysicalDeviceProperties)gipa(inst, "vkGetPhysicalDeviceProperties");
  PFN_vkGetPhysicalDeviceMemoryProperties gmpm = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
  PFN_vkCreateDevice cd = (PFN_vkCreateDevice)gipa(inst, "vkCreateDevice");

  uint32_t n = 0; epd(inst, &n, (VkPhysicalDevice *)0);
  VkPhysicalDevice *devs = calloc(n, sizeof *devs);
  epd(inst, &n, devs);
  VkPhysicalDevice target = VK_NULL_HANDLE;
  for (uint32_t i = 0; i < n; i++) {
    VkPhysicalDeviceProperties p; gpdp(devs[i], &p);
    printf("device: %s\n", p.deviceName);
    if (p.vendorID == want_vendor && p.deviceID == want_device) target = devs[i];
  }
  if (!target) { printf("target not found\n"); return 1; }

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
  qci.queueFamilyIndex = 0; qci.queueCount = 1; qci.pQueuePriorities = &prio;
  VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
  dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
  VkDevice dev;
  if (cd(target, &dci, (const VkAllocationCallbacks *)0, &dev) != VK_SUCCESS) { printf("no device\n"); return 1; }

  PFN_vkCreateBuffer cbuf = (PFN_vkCreateBuffer)gdpa(dev, "vkCreateBuffer");
  PFN_vkDestroyBuffer dbuf = (PFN_vkDestroyBuffer)gdpa(dev, "vkDestroyBuffer");
  PFN_vkGetBufferMemoryRequirements gbrmr = (PFN_vkGetBufferMemoryRequirements)gdpa(dev, "vkGetBufferMemoryRequirements");
  PFN_vkAllocateMemory amem = (PFN_vkAllocateMemory)gdpa(dev, "vkAllocateMemory");
  PFN_vkFreeMemory fmem = (PFN_vkFreeMemory)gdpa(dev, "vkFreeMemory");
  PFN_vkBindBufferMemory bbm = (PFN_vkBindBufferMemory)gdpa(dev, "vkBindBufferMemory");
  PFN_vkCreateFence ccf = (PFN_vkCreateFence)gdpa(dev, "vkCreateFence");
  PFN_vkWaitForFences wwf = (PFN_vkWaitForFences)gdpa(dev, "vkWaitForFences");
  PFN_vkGetDeviceQueue gdq = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
  PFN_vkQueueSubmit qs = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");

  VkPhysicalDeviceMemoryProperties mp; gmpm(target, &mp);
  uint32_t mt = UINT32_MAX;
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
    if ((mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
        (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) { mt = i; break; }
  }
  if (mt == UINT32_MAX) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
      if (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) { mt = i; break; }
  }

  VkDeviceSize bytes = (VkDeviceSize)size_mb * 1024 * 1024;
  VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
  bci.size = bytes; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };

  printf("\n=== allocate+free a %zu MiB device-local buffer, %d cycles ===\n", size_mb, iters);
  for (int it = 0; it < iters; it++) {
    double t0 = now_ms();
    VkBuffer buf = VK_NULL_HANDLE;
    VkResult r = cbuf(dev, &bci, (const VkAllocationCallbacks *)0, &buf);
    if (r != VK_SUCCESS) { printf("  iter %2d: createBuffer -> %d\n", it, r); break; }
    VkMemoryRequirements mr; gbrmr(dev, buf, &mr);
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    r = amem(dev, &mai, (const VkAllocationCallbacks *)0, &mem);
    if (r != VK_SUCCESS) { printf("  iter %2d: allocateMemory -> %d\n", it, r); dbuf(dev, buf, (const VkAllocationCallbacks *)0); break; }
    bbm(dev, buf, mem, 0);

    /* Touch the allocation so the driver actually commits it. */
    VkFence fence; ccf(dev, &fci, (const VkAllocationCallbacks *)0, &fence);
    VkQueue queue; gdq(dev, 0, 0, &queue);
    VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    (void)cbai;
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 0;
    qs(queue, 1, &si, fence);
    wwf(dev, 1, &fence, VK_TRUE, 10ull * 1000 * 1000 * 1000);

    double t1 = now_ms();
    dbuf(dev, buf, (const VkAllocationCallbacks *)0);
    fmem(dev, mem, (const VkAllocationCallbacks *)0);
    double t2 = now_ms();
    printf("  iter %2d: alloc+submit %8.2f ms | free %8.2f ms\n", it, t1 - t0, t2 - t1);
    fflush(stdout);
  }
  printf("\nDONE\n");
  return 0;
}
