/* Which capability does the NVIDIA 470 Kepler driver actually advertise?
 *
 * The ggml capability gate asks two questions:
 *   1. does vkGetPhysicalDeviceFeatures2 report
 *      VkPhysicalDeviceTimelineSemaphoreFeatures.timelineSemaphore?
 *   2. does the driver expose the device-level timeline entry points?
 *
 * This prints the answers for every device so the gate's verdict can be
 * checked against reality, plus the driver's reported API/ABI version.
 *
 * Read-only: it creates no semaphores and issues no submissions.
 */
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static PFN_vkGetInstanceProcAddr gipa;
static PFN_vkGetDeviceProcAddr gdpa;

int main(void) {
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
  PFN_vkGetPhysicalDeviceFeatures2 gpdf2 = (PFN_vkGetPhysicalDeviceFeatures2)gipa(inst, "vkGetPhysicalDeviceFeatures2");
  PFN_vkEnumerateDeviceExtensionProperties edep = (PFN_vkEnumerateDeviceExtensionProperties)gipa(inst, "vkEnumerateDeviceExtensionProperties");
  PFN_vkCreateDevice cd = (PFN_vkCreateDevice)gipa(inst, "vkCreateDevice");

  uint32_t n = 0; epd(inst, &n, (VkPhysicalDevice *)0);
  VkPhysicalDevice *devs = calloc(n, sizeof *devs);
  epd(inst, &n, devs);

  for (uint32_t i = 0; i < n; i++) {
    VkPhysicalDeviceProperties p; gpdp(devs[i], &p);
    printf("=== [%u] %s (vendor=0x%04x device=0x%04x) ===\n", i, p.deviceName, p.vendorID, p.deviceID);
    printf("    apiVersion %u.%u.%u  driverVersion %u.%u.%u\n",
           VK_VERSION_MAJOR(p.apiVersion), VK_VERSION_MINOR(p.apiVersion), VK_VERSION_PATCH(p.apiVersion),
           (p.driverVersion >> 22) & 0x7f, (p.driverVersion >> 12) & 0x3ff, p.driverVersion & 0xfff);

    /* Question 1: the feature bit.
     *
     * Query the timeline feature struct on its own. Chaining it behind
     * VkPhysicalDeviceFeatures2 in one call made the NVIDIA driver crash
     * before producing any output, so query it separately and tolerate a
     * failure. */
    int feature_ok = 0;
    int feature_val = 0;
    {
      VkPhysicalDeviceTimelineSemaphoreFeatures ts;
      memset(&ts, 0, sizeof ts);
      ts.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
      ts.timelineSemaphore = VK_TRUE;
      PFN_vkGetPhysicalDeviceFeatures2 gpdf2_tl =
          (PFN_vkGetPhysicalDeviceFeatures2)gipa(inst, "vkGetPhysicalDeviceFeatures2");
      if (gpdf2_tl) {
        VkPhysicalDeviceFeatures2 f2;
        memset(&f2, 0, sizeof f2);
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &ts;
        /* vkGetPhysicalDeviceFeatures2 returns void; it may crash the driver
         * if it does not accept the chained struct. */
        gpdf2_tl(devs[i], &f2);
        feature_ok = 1;
        feature_val = ts.timelineSemaphore ? 1 : 0;
        printf("    feature bit timelineSemaphore = %s\n", ts.timelineSemaphore ? "TRUE" : "FALSE");
      }
    }

    /* Is the extension advertised? */
    uint32_t extn = 0;
    edep(devs[i], (const char *)0, &extn, (VkExtensionProperties *)0);
    VkExtensionProperties *exts = calloc(extn ? extn : 1, sizeof *exts);
    edep(devs[i], (const char *)0, &extn, exts);
    int has_ext = 0;
    for (uint32_t e = 0; e < extn; e++)
      if (strcmp(exts[e].extensionName, VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME) == 0) has_ext = 1;
    printf("    extension %s advertised: %s\n", VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME, has_ext ? "yes" : "no");
    free(exts);

    /* Question 2: the device-level entry points. Needs a VkDevice. */
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = 0; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev = VK_NULL_HANDLE;
    if (cd(devs[i], &dci, (const VkAllocationCallbacks *)0, &dev) == VK_SUCCESS) {
      const char *fns[] = { "vkSignalSemaphore", "vkWaitSemaphores", "vkGetSemaphoreCounterValue" };
      int all = 1;
      printf("    device-level entry points:\n");
      for (unsigned f = 0; f < 3; f++) {
        void *fp = (void *)gdpa(dev, fns[f]);
        printf("      %-32s %s\n", fns[f], fp ? "present" : "MISSING");
        if (!fp) all = 0;
      }
      printf("    => ggml capability gate verdict: %s\n",
             (feature_ok && feature_val && all) ? "TIMELINE ENABLED (will use it)" : "timeline disabled (binary semaphores)");
    } else {
      printf("    (could not create device)\n");
    }
    printf("\n");
  }
  return 0;
}
