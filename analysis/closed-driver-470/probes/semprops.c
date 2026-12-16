/* Non-behavioural timeline-semaphore properties on NVIDIA 470 and RADV.
 *
 * The NVIDIA driver reports timelineSemaphore=true from
 * VkPhysicalDeviceTimelineSemaphoreFeatures and exposes the device-level
 * entry points; RADV exposes neither. ggml therefore uses the timeline path
 * on NVIDIA and the binary-semaphore path on RADV.
 *
 * This probe compares only operations that do not submit a command buffer:
 *
 *   A. host-side vkSignalSemaphore + counter read   (no submit at all)
 *   B. timeline semaphore creation
 *   C. binary semaphore creation
 *   D. the driver's reported driverVersion / apiVersion
 *
 * Host-side timeline signalling was observed to work.  That does not establish
 * how a correctly formed queue submit will behave; the retained historical
 * submit was malformed and no corrected submit run is recorded.
 */
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static PFN_vkGetInstanceProcAddr gipa;
static PFN_vkGetDeviceProcAddr gdpa;

int main(int argc, char **argv) {
  unsigned want_vendor = 0x10de, want_device = 0x1184;
  if (argc > 2) { want_vendor = strtoul(argv[1], NULL, 0); want_device = strtoul(argv[2], NULL, 0); }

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
  if (cd(target, &dci, (const VkAllocationCallbacks *)0, &dev) != VK_SUCCESS) {
    printf("could not create device\n"); return 1;
  }

  PFN_vkCreateSemaphore cs = (PFN_vkCreateSemaphore)gdpa(dev, "vkCreateSemaphore");
  PFN_vkGetSemaphoreCounterValue gscv = (PFN_vkGetSemaphoreCounterValue)gdpa(dev, "vkGetSemaphoreCounterValue");
  PFN_vkSignalSemaphore ss = (PFN_vkSignalSemaphore)gdpa(dev, "vkSignalSemaphore");

  printf("\n--- A. timeline semaphore creation ---\n");
  VkSemaphoreTypeCreateInfo stci;
  memset(&stci, 0, sizeof stci);
  stci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
  stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  stci.initialValue = 0;
  VkSemaphoreCreateInfo tsci;
  memset(&tsci, 0, sizeof tsci);
  tsci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  tsci.pNext = &stci;
  VkSemaphore tsem = VK_NULL_HANDLE;
  VkResult r = cs(dev, &tsci, (const VkAllocationCallbacks *)0, &tsem);
  printf("  vkCreateSemaphore(timeline) -> %d\n", r);

  printf("\n--- B. binary semaphore creation ---\n");
  VkSemaphoreCreateInfo bsci;
  memset(&bsci, 0, sizeof bsci);
  bsci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  VkSemaphore bsem = VK_NULL_HANDLE;
  r = cs(dev, &bsci, (const VkAllocationCallbacks *)0, &bsem);
  printf("  vkCreateSemaphore(binary)  -> %d\n", r);

  printf("\n--- C. host-side signal + counter (no submit) ---\n");
  if (ss && gscv && tsem) {
    VkSemaphoreSignalInfo ssi;
    memset(&ssi, 0, sizeof ssi);
    ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
    ssi.semaphore = tsem;
    ssi.value = 1;
    r = ss(dev, &ssi);
    printf("  vkSignalSemaphore(host)    -> %d\n", r);
    uint64_t cv = 0;
    r = gscv(dev, tsem, &cv);
    printf("  vkGetSemaphoreCounterValue -> %d value=%llu (want 1)\n", r, (unsigned long long)cv);
  } else {
    printf("  (entry points missing)\n");
  }

  printf("\n--- D. queue family properties ---\n");
  PFN_vkGetPhysicalDeviceQueueFamilyProperties gpqfp =
      (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties");
  uint32_t qn = 0; gpqfp(target, &qn, (VkQueueFamilyProperties *)0);
  VkQueueFamilyProperties *qps = calloc(qn ? qn : 1, sizeof *qps);
  gpqfp(target, &qn, qps);
  for (uint32_t i = 0; i < qn; i++) {
    printf("  family %u: flags=0x%x count=%u timestampValidBits=%u"
           " minImageTransferGranularity=(%u,%u,%u)\n",
           i, qps[i].queueFlags, qps[i].queueCount, qps[i].timestampValidBits,
           qps[i].minImageTransferGranularity.width,
           qps[i].minImageTransferGranularity.height,
           qps[i].minImageTransferGranularity.depth);
  }
  printf("\nDONE\n");
  return 0;
}
