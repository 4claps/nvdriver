/* Which NVIDIA driver versions expose the timeline-semaphore API?
 *
 * The NVIDIA 470 driver (Kepler) exposes the device-level timeline entry
 * points and reports timelineSemaphore=true from
 * VkPhysicalDeviceTimelineSemaphoreFeatures.  RADV, by contrast, does not
 * expose the device-level entry points at all.
 *
 * A capability gate therefore cannot tell them apart: the NVIDIA driver looks
 * more capable than the other one.  The retained behavioural
 * evidence does not isolate timeline signalling as the cause of the observed
 * device loss, so the exclusion remains conservative.
 *
 * This probe reports the driver's own identity so the gate can be based on
 * what the driver says about itself rather than on a behavioural test that
 * reached the failing operation. It creates no semaphores and issues no
 * submissions.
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

  const char *fns[] = { "vkSignalSemaphore", "vkWaitSemaphores", "vkGetSemaphoreCounterValue" };
  int all = 1;
  for (unsigned f = 0; f < 3; f++) {
    void *fp = (void *)gdpa(dev, fns[f]);
    if (!fp) all = 0;
  }

  VkPhysicalDeviceDriverProperties drv;
  memset(&drv, 0, sizeof drv);
  drv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
  PFN_vkGetPhysicalDeviceProperties2 gpdp2 =
      (PFN_vkGetPhysicalDeviceProperties2)gipa(inst, "vkGetPhysicalDeviceProperties2");
  int drv_ok = 0;
  if (gpdp2) {
    VkPhysicalDeviceProperties2 p2;
    memset(&p2, 0, sizeof p2);
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &drv;
    gpdp2(target, &p2);
    drv_ok = 1;
  }

  VkPhysicalDeviceProperties p; gpdp(target, &p);
  printf("  apiVersion          = %u.%u.%u\n",
         VK_VERSION_MAJOR(p.apiVersion), VK_VERSION_MINOR(p.apiVersion), VK_VERSION_PATCH(p.apiVersion));
  printf("  driverVersion       = %u.%u.%u\n",
         (p.driverVersion >> 22) & 0x7f, (p.driverVersion >> 12) & 0x3ff, p.driverVersion & 0xfff);
  if (drv_ok) {
    printf("  driverName          = %s\n", drv.driverName);
    printf("  driverInfo          = %s\n", drv.driverInfo);
  }
  printf("  timeline entry points present: %s\n", all ? "yes" : "no");
  printf("  vendorID=0x%04x deviceID=0x%04x\n", p.vendorID, p.deviceID);
  printf("DONE\n");
  return 0;
}
