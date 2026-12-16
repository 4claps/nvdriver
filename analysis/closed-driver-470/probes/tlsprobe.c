/* Focused timeline-semaphore test.
 *
 * Separates three things the previous probe conflated:
 *   1. does vkSignalSemaphore complete?
 *   2. does the counter actually advance?
 *   3. does vkWaitSemaphores return?
 *
 * The historical submit omitted VkSubmitInfo::pSignalSemaphores even though
 * it supplied timeline signal values.  The source below now names the
 * timeline semaphore in both places; no corrected run is recorded.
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
static PFN_vkCreateInstance ci;
static PFN_vkEnumeratePhysicalDevices epd;
static PFN_vkGetPhysicalDeviceProperties gpdp;
static PFN_vkCreateDevice cd;
static PFN_vkGetDeviceQueue gdq;
static PFN_vkCreateCommandPool ccp;
static PFN_vkAllocateCommandBuffers acb;
static PFN_vkBeginCommandBuffer bcb;
static PFN_vkEndCommandBuffer ecb;
static PFN_vkQueueSubmit qs;
static PFN_vkQueueWaitIdle qwi;
static PFN_vkCreateSemaphore cs;
static PFN_vkGetSemaphoreCounterValue gscv;
static PFN_vkSignalSemaphore ss;
static PFN_vkWaitSemaphores ws;

static double now_ms(void) {
  struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
  unsigned want_vendor = 0x10de, want_device = 0x1184;
  if (argc > 2) { want_vendor = strtoul(argv[1], NULL, 0); want_device = strtoul(argv[2], NULL, 0); }

  void *h = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
  gipa = (PFN_vkGetInstanceProcAddr)dlsym(h, "vkGetInstanceProcAddr");
  gdpa = (PFN_vkGetDeviceProcAddr)dlsym(h, "vkGetDeviceProcAddr");
  ci = (PFN_vkCreateInstance)gipa((VkInstance)0, "vkCreateInstance");

  VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
  app.apiVersion = VK_API_VERSION_1_1;
  VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
  ici.pApplicationInfo = &app;
  VkInstance inst;
  ci(&ici, (const VkAllocationCallbacks *)0, &inst);

  epd = (PFN_vkEnumeratePhysicalDevices)gipa(inst, "vkEnumeratePhysicalDevices");
  gpdp = (PFN_vkGetPhysicalDeviceProperties)gipa(inst, "vkGetPhysicalDeviceProperties");
  cd = (PFN_vkCreateDevice)gipa(inst, "vkCreateDevice");

  uint32_t n = 0; epd(inst, &n, (VkPhysicalDevice *)0);
  VkPhysicalDevice *devs = calloc(n, sizeof *devs);
  epd(inst, &n, devs);
  VkPhysicalDevice target = VK_NULL_HANDLE;
  for (uint32_t i = 0; i < n; i++) {
    VkPhysicalDeviceProperties p; gpdp(devs[i], &p);
    printf("[%u] %s\n", i, p.deviceName);
    if (p.vendorID == want_vendor && p.deviceID == want_device) target = devs[i];
  }
  if (!target) { printf("target not found\n"); return 1; }

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
  qci.queueFamilyIndex = 0; qci.queueCount = 1; qci.pQueuePriorities = &prio;
  VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
  dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
  VkDevice dev;
  cd(target, &dci, (const VkAllocationCallbacks *)0, &dev);

  gdq = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
  ccp = (PFN_vkCreateCommandPool)gdpa(dev, "vkCreateCommandPool");
  acb = (PFN_vkAllocateCommandBuffers)gdpa(dev, "vkAllocateCommandBuffers");
  bcb = (PFN_vkBeginCommandBuffer)gdpa(dev, "vkBeginCommandBuffer");
  ecb = (PFN_vkEndCommandBuffer)gdpa(dev, "vkEndCommandBuffer");
  qs = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
  qwi = (PFN_vkQueueWaitIdle)gdpa(dev, "vkQueueWaitIdle");
  cs = (PFN_vkCreateSemaphore)gdpa(dev, "vkCreateSemaphore");
  gscv = (PFN_vkGetSemaphoreCounterValue)gdpa(dev, "vkGetSemaphoreCounterValue");
  ss = (PFN_vkSignalSemaphore)gdpa(dev, "vkSignalSemaphore");
  ws = (PFN_vkWaitSemaphores)gdpa(dev, "vkWaitSemaphores");

  printf("vkSignalSemaphore=%p vkWaitSemaphores=%p vkGetSemaphoreCounterValue=%p\n",
         (void *)ss, (void *)ws, (void *)gscv);
  fflush(stdout);
  if (!ss || !ws || !gscv) { printf("SKIP: timeline entry points unavailable\n"); return 0; }

  VkQueue queue; gdq(dev, 0, 0, &queue);

  VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
  cpi.queueFamilyIndex = 0;
  VkCommandPool pool; ccp(dev, &cpi, (const VkAllocationCallbacks *)0, &pool);
  VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
  cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
  VkCommandBuffer cb; acb(dev, &cbai, &cb);

  VkSemaphoreTypeCreateInfo stci = { VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
  stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE; stci.initialValue = 0;
  VkSemaphoreCreateInfo sci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
  sci.pNext = &stci;
  VkSemaphore sem;
  VkResult r;
  r = cs(dev, &sci, (const VkAllocationCallbacks *)0, &sem);
  if (r != VK_SUCCESS) {
    printf("vkCreateSemaphore -> %d\n", r);
    fflush(stdout);
    return 1;
  }
  printf("timeline semaphore created\n"); fflush(stdout);

  /* Stage 1: host-side signal (no submit). */
  uint64_t want = 1;
  double t0 = now_ms();
  VkSemaphoreSignalInfo ssi = { VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO };
  ssi.semaphore = sem; ssi.value = want;
  r = ss(dev, &ssi);
  double t1 = now_ms();
  printf("1) vkSignalSemaphore(host) -> %d in %.2f ms\n", r, t1 - t0); fflush(stdout);
  if (r != VK_SUCCESS) return 1;

  uint64_t cv = 0;
  t0 = now_ms();
  r = gscv(dev, sem, &cv);
  t1 = now_ms();
  printf("2) vkGetSemaphoreCounterValue -> %d value=%llu in %.2f ms\n",
         r, (unsigned long long)cv, t1 - t0); fflush(stdout);
  if (r != VK_SUCCESS || cv != want) return 1;

  /* Stage 3: submit signalling the timeline semaphore. */
  VkCommandBufferBeginInfo cbbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
  r = bcb(cb, &cbbi);
  if (r != VK_SUCCESS) { printf("3) vkBeginCommandBuffer -> %d\n", r); return 1; }
  r = ecb(cb);
  if (r != VK_SUCCESS) { printf("3) vkEndCommandBuffer -> %d\n", r); return 1; }
  uint64_t sig = 2;
  VkTimelineSemaphoreSubmitInfo tl = { VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO };
  tl.signalSemaphoreValueCount = 1; tl.pSignalSemaphoreValues = &sig;
  VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
  si.pNext = &tl; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
  si.signalSemaphoreCount = 1; si.pSignalSemaphores = &sem;
  t0 = now_ms();
  r = qs(queue, 1, &si, VK_NULL_HANDLE);
  t1 = now_ms();
  printf("3) vkQueueSubmit(timeline signal=%llu) -> %d in %.2f ms\n",
         (unsigned long long)sig, r, t1 - t0); fflush(stdout);
  if (r != VK_SUCCESS) return 1;

  t0 = now_ms();
  r = qwi(queue);
  t1 = now_ms();
  printf("4) vkQueueWaitIdle -> %d in %.2f ms\n", r, t1 - t0); fflush(stdout);
  if (r != VK_SUCCESS) return 1;

  t0 = now_ms();
  r = gscv(dev, sem, &cv);
  t1 = now_ms();
  printf("5) vkGetSemaphoreCounterValue -> %d value=%llu (want>=2) in %.2f ms\n",
         r, (unsigned long long)cv, t1 - t0); fflush(stdout);
  if (r != VK_SUCCESS || cv < sig) return 1;

  /* Stage 6: the wait. Its result is reported independently; no expected
   * timeline-specific failure is assumed. */
  uint64_t wait_for = 2;
  VkSemaphoreWaitInfo wi = { VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
  wi.semaphoreCount = 1; wi.pSemaphores = &sem; wi.pValues = &wait_for;
  t0 = now_ms();
  printf("6) vkWaitSemaphores(value=2) calling...\n"); fflush(stdout);
  r = ws(dev, &wi, 5ull * 1000ull * 1000ull * 1000ull);
  t1 = now_ms();
  printf("6) vkWaitSemaphores -> %d in %.2f ms\n", r, t1 - t0); fflush(stdout);
  if (r != VK_SUCCESS) return 1;
  printf("ALL OK\n");
  return 0;
}
