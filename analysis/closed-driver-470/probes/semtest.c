/* Which NVIDIA Vulkan semaphore paths work on this Kepler driver?
 *
 * Historical runs of the timeline section returned VK_ERROR_DEVICE_LOST, but
 * those submits populated VkTimelineSemaphoreSubmitInfo without naming the
 * timeline semaphore in VkSubmitInfo::pSignalSemaphores.  They also reused one
 * command buffer without resetting it.  That does not establish a
 * timeline-signal implementation failure.  The source below now supplies both
 * sides of the Vulkan signal mapping and resets the command buffer between
 * sections; no corrected run is recorded.
 */
#define VK_NO_PROTOTYPES
/* Section C submits work that can never retire.  A fence timeout only ends
 * the observer's wait; it neither cancels that submission nor unblocks the
 * queue.  Keep this disabled by default and use an isolated sacrificial host
 * if a diagnostic genuinely requires it. */
#define RUN_UNSATISFIABLE_SEMAPHORE_TEST 0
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
static PFN_vkResetCommandBuffer rcb;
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

static int begin_probe_record(PFN_vkResetCommandBuffer rcb,
                              VkCommandBuffer cb,
                              const VkCommandBufferBeginInfo *cbbi) {
  VkResult r = rcb(cb, 0);
  if (r != VK_SUCCESS) {
    printf("  vkResetCommandBuffer -> %d\n", r);
    fflush(stdout);
    return 0;
  }
  r = bcb(cb, cbbi);
  if (r != VK_SUCCESS) {
    printf("  vkBeginCommandBuffer -> %d\n", r);
    fflush(stdout);
    return 0;
  }
  return 1;
}

static int end_probe_record(PFN_vkEndCommandBuffer ecb, VkCommandBuffer cb) {
  VkResult r = ecb(cb);
  if (r != VK_SUCCESS) {
    printf("  vkEndCommandBuffer -> %d\n", r);
    fflush(stdout);
    return 0;
  }
  return 1;
}

static int create_probe_semaphore(VkDevice dev, PFN_vkCreateSemaphore cs,
                                  const VkSemaphoreCreateInfo *ci,
                                  VkSemaphore *semaphore) {
  VkResult r = cs(dev, ci, (const VkAllocationCallbacks *)0, semaphore);
  if (r != VK_SUCCESS) {
    printf("  vkCreateSemaphore -> %d\n", r);
    fflush(stdout);
    return 0;
  }
  return 1;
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
  cd(target, &dci, (const VkAllocationCallbacks *)0, &dev);

  gdq = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
  ccp = (PFN_vkCreateCommandPool)gdpa(dev, "vkCreateCommandPool");
  acb = (PFN_vkAllocateCommandBuffers)gdpa(dev, "vkAllocateCommandBuffers");
  bcb = (PFN_vkBeginCommandBuffer)gdpa(dev, "vkBeginCommandBuffer");
  ecb = (PFN_vkEndCommandBuffer)gdpa(dev, "vkEndCommandBuffer");
  rcb = (PFN_vkResetCommandBuffer)gdpa(dev, "vkResetCommandBuffer");
  qs = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
  qwi = (PFN_vkQueueWaitIdle)gdpa(dev, "vkQueueWaitIdle");
  cs = (PFN_vkCreateSemaphore)gdpa(dev, "vkCreateSemaphore");
  gscv = (PFN_vkGetSemaphoreCounterValue)gdpa(dev, "vkGetSemaphoreCounterValue");
  ss = (PFN_vkSignalSemaphore)gdpa(dev, "vkSignalSemaphore");
  ws = (PFN_vkWaitSemaphores)gdpa(dev, "vkWaitSemaphores");
  if (!rcb) {
    printf("FAIL unresolved vkResetCommandBuffer\n");
    return 1;
  }

  VkQueue queue; gdq(dev, 0, 0, &queue);
  VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
  cpi.queueFamilyIndex = 0;
  cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  VkCommandPool pool; ccp(dev, &cpi, (const VkAllocationCallbacks *)0, &pool);
  VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
  cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
  VkCommandBuffer cb; acb(dev, &cbai, &cb);

  VkCommandBufferBeginInfo cbbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

  /* --- A: plain submit, no semaphore signalling at all --- */
  printf("=== A: plain submit (no semaphore) ===\n");
  if (!begin_probe_record(rcb, cb, &cbbi)) return 1;
  if (!end_probe_record(ecb, cb)) return 1;
  VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
  si.commandBufferCount = 1; si.pCommandBuffers = &cb;
  double t0 = now_ms();
  VkResult r = qs(queue, 1, &si, VK_NULL_HANDLE);
  double t1 = now_ms();
  printf("  vkQueueSubmit -> %d (%.2f ms)\n", r, t1 - t0); fflush(stdout);
  if (r != VK_SUCCESS) return 1;
  t0 = now_ms(); r = qwi(queue); t1 = now_ms();
  printf("  vkQueueWaitIdle -> %d (%.2f ms)\n", r, t1 - t0); fflush(stdout);
  if (r != VK_SUCCESS) return 1;
  /* NOTE: vkQueueWaitIdle has no timeout. Safe here only because these
   * submissions carry no semaphore wait. Never call it after a wait on an
   * unsignalled semaphore. */

  /* --- B: submit signalling a plain BINARY semaphore --- */
  printf("=== B: submit signalling a BINARY semaphore ===\n");
  VkSemaphoreCreateInfo bsci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
  VkSemaphore bsem;
  if (!create_probe_semaphore(dev, cs, &bsci, &bsem)) return 1;
  if (!begin_probe_record(rcb, cb, &cbbi)) return 1;
  if (!end_probe_record(ecb, cb)) return 1;
  VkSubmitInfo si2 = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
  si2.commandBufferCount = 1; si2.pCommandBuffers = &cb;
  si2.signalSemaphoreCount = 1; si2.pSignalSemaphores = &bsem;
  t0 = now_ms(); r = qs(queue, 1, &si2, VK_NULL_HANDLE); t1 = now_ms();
  printf("  vkQueueSubmit(binary signal) -> %d (%.2f ms)\n", r, t1 - t0); fflush(stdout);
  if (r != VK_SUCCESS) return 1;
  t0 = now_ms(); r = qwi(queue); t1 = now_ms();
  printf("  vkQueueWaitIdle -> %d (%.2f ms)\n", r, t1 - t0); fflush(stdout);
  if (r != VK_SUCCESS) return 1;
  /* NOTE: vkQueueWaitIdle has no timeout. Safe here only because these
   * submissions carry no semaphore wait. Never call it after a wait on an
   * unsignalled semaphore. */

#if RUN_UNSATISFIABLE_SEMAPHORE_TEST
  /* --- C: submit WAITING on a plain BINARY semaphore (never signalled) ---
   *
   * DANGER: this submission can never retire.  A fence timeout only ends the
   * observer's wait; it neither cancels the submission nor unblocks the queue.
   * The NVIDIA 470 Kepler driver can keep the GPU in P0 and block the whole
   * host behind its internal locks.  This section is disabled by default and
   * must only be enabled on an isolated sacrificial host.
   */
  printf("=== C: submit WAITING on an unsignalled binary semaphore (fenced, 2s timeout) ===\n");
  VkSemaphoreCreateInfo bsci2 = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
  VkSemaphore bsem2;
  if (!create_probe_semaphore(dev, cs, &bsci2, &bsem2)) return 1;
  if (!begin_probe_record(rcb, cb, &cbbi)) return 1;
  if (!end_probe_record(ecb, cb)) return 1;
  VkSubmitInfo si3 = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
  si3.commandBufferCount = 1; si3.pCommandBuffers = &cb;
  si3.waitSemaphoreCount = 1; si3.pWaitSemaphores = &bsem2;
  VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
  VkFence fence;
  PFN_vkCreateFence pcf = (PFN_vkCreateFence)gdpa(dev, "vkCreateFence");
  PFN_vkWaitForFences pwf = (PFN_vkWaitForFences)gdpa(dev, "vkWaitForFences");
  if (pcf && pwf) pcf(dev, &fci, (const VkAllocationCallbacks *)0, &fence);
  t0 = now_ms(); r = qs(queue, 1, &si3, fence); t1 = now_ms();
  printf("  vkQueueSubmit(binary wait, fenced) -> %d (%.2f ms)\n", r, t1 - t0); fflush(stdout);
  if (r != VK_SUCCESS) return 1;
  if (pcf && pwf) {
    t0 = now_ms();
    r = pwf(dev, 1, &fence, VK_TRUE, 2ull * 1000ull * 1000ull * 1000ull);
    t1 = now_ms();
    printf("  vkWaitForFences(2s timeout) -> %d (%.2f ms) [expect VK_TIMEOUT=%d]\n",
           r, t1 - t0, VK_TIMEOUT);
    fflush(stdout);
  }
#endif

  /* --- D: timeline semaphore submit --- */
  printf("=== D: submit signalling a TIMELINE semaphore ===\n");
  VkSemaphoreTypeCreateInfo stci = { VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
  stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE; stci.initialValue = 0;
  VkSemaphoreCreateInfo tsci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
  tsci.pNext = &stci;
  VkSemaphore tsem;
  if (!create_probe_semaphore(dev, cs, &tsci, &tsem)) return 1;
  if (!begin_probe_record(rcb, cb, &cbbi)) return 1;
  if (!end_probe_record(ecb, cb)) return 1;
  uint64_t sig = 1;
  VkTimelineSemaphoreSubmitInfo tl = { VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO };
  tl.signalSemaphoreValueCount = 1; tl.pSignalSemaphoreValues = &sig;
  VkSubmitInfo si4 = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
  si4.pNext = &tl; si4.commandBufferCount = 1; si4.pCommandBuffers = &cb;
  si4.signalSemaphoreCount = 1; si4.pSignalSemaphores = &tsem;
  t0 = now_ms(); r = qs(queue, 1, &si4, VK_NULL_HANDLE); t1 = now_ms();
  printf("  vkQueueSubmit(timeline signal) -> %d (%.2f ms)\n", r, t1 - t0); fflush(stdout);
  if (r != VK_SUCCESS) return 1;
  uint64_t cv = 0;
  if (gscv) { gscv(dev, tsem, &cv); printf("  counter after submit = %llu\n", (unsigned long long)cv); }
  t0 = now_ms(); r = qwi(queue); t1 = now_ms();
  printf("  vkQueueWaitIdle -> %d (%.2f ms)\n", r, t1 - t0); fflush(stdout);
  if (r != VK_SUCCESS) return 1;
  /* NOTE: vkQueueWaitIdle has no timeout. Safe here only because these
   * submissions carry no semaphore wait. Never call it after a wait on an
   * unsignalled semaphore. */

  /* --- E: timeline WAIT via vkWaitSemaphores --- */
  if (ws) {
    printf("=== E: vkWaitSemaphores on the timeline semaphore (5s timeout) ===\n");
    uint64_t wait_for = 1;
    VkSemaphoreWaitInfo wi = { VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
    wi.semaphoreCount = 1; wi.pSemaphores = &tsem; wi.pValues = &wait_for;
    t0 = now_ms();
    r = ws(dev, &wi, 5ull * 1000ull * 1000ull * 1000ull);
    t1 = now_ms();
    printf("  vkWaitSemaphores -> %d (%.2f ms)\n", r, t1 - t0); fflush(stdout);
    if (r != VK_SUCCESS) return 1;
  }
  printf("DONE\n");
  return 0;
}
