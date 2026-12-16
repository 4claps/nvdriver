/* Where does the time go on the NVIDIA 470 Kepler Vulkan path?
 *
 * The ZONOS3 ZAC decode on the GTX 770 grows by exactly 2.00 s per iteration
 * while the same workload on RADV is flat. The 2 s is suspiciously round, so
 * this probe measures the cost of each candidate operation separately:
 *
 *   1. a plain buffer upload + readback
 *   2. a compute dispatch + readback
 *   3. repeated dispatches in one submit (batched work)
 *   4. the same across multiple submits
 *
 * If the cost grows per *submit* it is a per-submission driver cost. If it
 * grows per *dispatch* it is a shader/compiler problem. If it is flat, the
 * growth is in the application, not the driver.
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
static PFN_vkCreateFence ccf;
static PFN_vkResetFences crf;
static PFN_vkWaitForFences wwf;
static PFN_vkCreateBuffer cbuf;
static PFN_vkGetBufferMemoryRequirements gbrmr;
static PFN_vkAllocateMemory amem;
static PFN_vkBindBufferMemory bbm;
static PFN_vkMapMemory mapmem;
static PFN_vkUnmapMemory unmapmem;
static PFN_vkCreateDescriptorSetLayout cdsl;
static PFN_vkCreatePipelineLayout cpl;
static PFN_vkCreateShaderModule csm;
static PFN_vkCreateComputePipelines ccpip;
static PFN_vkCreateDescriptorPool cdp;
static PFN_vkAllocateDescriptorSets ads;
static PFN_vkUpdateDescriptorSets uds;
static PFN_vkCmdBindPipeline cbp;
static PFN_vkCmdBindDescriptorSets cbds;
static PFN_vkCmdDispatch cdisp;
static PFN_vkCmdCopyBuffer ccb;

static double now_ms(void) {
  struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static int reset_iteration(VkDevice dev, PFN_vkResetCommandBuffer rcb,
                           VkCommandBuffer cb, PFN_vkResetFences crf,
                           VkFence fence) {
  VkResult r = crf(dev, 1, &fence);
  if (r != VK_SUCCESS) {
    printf("FAIL vkResetFences -> %d\n", r);
    fflush(stdout);
    return 0;
  }
  r = rcb(cb, 0);
  if (r != VK_SUCCESS) {
    printf("FAIL vkResetCommandBuffer -> %d\n", r);
    fflush(stdout);
    return 0;
  }
  return 1;
}

#define VKX(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
    printf("FAIL %s -> %d\n", #x, _r); fflush(stdout); return 1; } } while (0)

int main(int argc, char **argv) {
  unsigned want_vendor = 0x10de, want_device = 0x1184;
  int iters = 6;
  if (argc > 2) { want_vendor = strtoul(argv[1], NULL, 0); want_device = strtoul(argv[2], NULL, 0); }
  if (argc > 3) iters = atoi(argv[3]);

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
  VKX(cd(target, &dci, (const VkAllocationCallbacks *)0, &dev));

  gdq = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
  ccp = (PFN_vkCreateCommandPool)gdpa(dev, "vkCreateCommandPool");
  acb = (PFN_vkAllocateCommandBuffers)gdpa(dev, "vkAllocateCommandBuffers");
  bcb = (PFN_vkBeginCommandBuffer)gdpa(dev, "vkBeginCommandBuffer");
  ecb = (PFN_vkEndCommandBuffer)gdpa(dev, "vkEndCommandBuffer");
  rcb = (PFN_vkResetCommandBuffer)gdpa(dev, "vkResetCommandBuffer");
  qs = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
  qwi = (PFN_vkQueueWaitIdle)gdpa(dev, "vkQueueWaitIdle");
  ccf = (PFN_vkCreateFence)gdpa(dev, "vkCreateFence");
  crf = (PFN_vkResetFences)gdpa(dev, "vkResetFences");
  wwf = (PFN_vkWaitForFences)gdpa(dev, "vkWaitForFences");
  cbuf = (PFN_vkCreateBuffer)gdpa(dev, "vkCreateBuffer");
  gbrmr = (PFN_vkGetBufferMemoryRequirements)gdpa(dev, "vkGetBufferMemoryRequirements");
  amem = (PFN_vkAllocateMemory)gdpa(dev, "vkAllocateMemory");
  bbm = (PFN_vkBindBufferMemory)gdpa(dev, "vkBindBufferMemory");
  mapmem = (PFN_vkMapMemory)gdpa(dev, "vkMapMemory");
  unmapmem = (PFN_vkUnmapMemory)gdpa(dev, "vkUnmapMemory");
  cdsl = (PFN_vkCreateDescriptorSetLayout)gdpa(dev, "vkCreateDescriptorSetLayout");
  cpl = (PFN_vkCreatePipelineLayout)gdpa(dev, "vkCreatePipelineLayout");
  csm = (PFN_vkCreateShaderModule)gdpa(dev, "vkCreateShaderModule");
  ccpip = (PFN_vkCreateComputePipelines)gdpa(dev, "vkCreateComputePipelines");
  cdp = (PFN_vkCreateDescriptorPool)gdpa(dev, "vkCreateDescriptorPool");
  ads = (PFN_vkAllocateDescriptorSets)gdpa(dev, "vkAllocateDescriptorSets");
  uds = (PFN_vkUpdateDescriptorSets)gdpa(dev, "vkUpdateDescriptorSets");
  cbp = (PFN_vkCmdBindPipeline)gdpa(dev, "vkCmdBindPipeline");
  cbds = (PFN_vkCmdBindDescriptorSets)gdpa(dev, "vkCmdBindDescriptorSets");
  cdisp = (PFN_vkCmdDispatch)gdpa(dev, "vkCmdDispatch");
  ccb = (PFN_vkCmdCopyBuffer)gdpa(dev, "vkCmdCopyBuffer");
  if (!rcb || !crf) {
    printf("FAIL unresolved vkResetCommandBuffer/vkResetFences\n");
    return 1;
  }

  VkQueue queue; gdq(dev, 0, 0, &queue);
  VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
  cpi.queueFamilyIndex = 0;
  cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  VkCommandPool pool; VKX(ccp(dev, &cpi, (const VkAllocationCallbacks *)0, &pool));

  /* One buffer, host visible, used as storage. */
  const uint32_t N = 4096;
  /* The first word is the stable element count read by the shader; the N
   * output words follow it. */
  VkDeviceSize bytes = (N + 1) * 4;
  VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
  bci.size = bytes; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkBuffer buf; VKX(cbuf(dev, &bci, (const VkAllocationCallbacks *)0, &buf));
  VkMemoryRequirements mr; gbrmr(dev, buf, &mr);
  VkPhysicalDeviceMemoryProperties mp;
  PFN_vkGetPhysicalDeviceMemoryProperties gmpm = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
  gmpm(target, &mp);
  uint32_t mt = UINT32_MAX;
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
    if (!(mr.memoryTypeBits & (1u << i))) continue;
    VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if ((mp.memoryTypes[i].propertyFlags & want) == want) { mt = i; break; }
  }
  VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
  mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
  VkDeviceMemory mem; VKX(amem(dev, &mai, (const VkAllocationCallbacks *)0, &mem));
  VKX(bbm(dev, buf, mem, 0));
  uint32_t *host = NULL;
  VKX(mapmem(dev, mem, 0, bytes, 0, (void **)&host));

  /* Minimal compute shader: values[i] = i*3+7, with a stable count
   * header before the output words. */
  static const char *src =
    "#version 450\n"
    "layout(local_size_x = 64) in;\n"
    "layout(set = 0, binding = 0) buffer B { uint count; uint values[]; };\n"
    "void main() { uint i = gl_GlobalInvocationID.x;\n"
    "  if (i < count) values[i] = i * 3u + 7u; }\n";

  VkDescriptorSetLayoutBinding b = { 0 };
  b.binding = 0; b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  b.descriptorCount = 1; b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  VkDescriptorSetLayoutCreateInfo dslci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
  dslci.bindingCount = 1; dslci.pBindings = &b;
  VkDescriptorSetLayout dsl; VKX(cdsl(dev, &dslci, (const VkAllocationCallbacks *)0, &dsl));
  VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
  plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
  VkPipelineLayout pl; VKX(cpl(dev, &plci, (const VkAllocationCallbacks *)0, &pl));

  /* Use the precompiled SPIR-V if present, else GLSL source is not accepted
   * by Vulkan, so load probe.spv. */
  FILE *sf = fopen("/tmp/probe.spv", "rb");
  if (!sf) { printf("need /tmp/probe.spv\n"); return 1; }
  fseek(sf, 0, SEEK_END); long ssz = ftell(sf); fseek(sf, 0, SEEK_SET);
  uint32_t *spirv = malloc((size_t)ssz);
  if (fread(spirv, 1, (size_t)ssz, sf) != (size_t)ssz) { printf("read fail\n"); return 1; }
  fclose(sf);
  VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
  smci.codeSize = (size_t)ssz; smci.pCode = spirv;
  VkShaderModule sm; VKX(csm(dev, &smci, (const VkAllocationCallbacks *)0, &sm));
  VkPipelineShaderStageCreateInfo st = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
  st.stage = VK_SHADER_STAGE_COMPUTE_BIT; st.module = sm; st.pName = "main";
  VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
  cpci.stage = st; cpci.layout = pl;
  VkPipeline pipe; VKX(ccpip(dev, VK_NULL_HANDLE, 1, &cpci, (const VkAllocationCallbacks *)0, &pipe));

  VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
  VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
  dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
  VkDescriptorPool dp; VKX(cdp(dev, &dpci, (const VkAllocationCallbacks *)0, &dp));
  VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
  dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
  VkDescriptorSet ds; VKX(ads(dev, &dsai, &ds));
  VkDescriptorBufferInfo dbi = { buf, 0, bytes };
  VkWriteDescriptorSet w = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
  w.dstSet = ds; w.dstBinding = 0; w.descriptorCount = 1;
  w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = &dbi;
  uds(dev, 1, &w, 0, (VkCopyDescriptorSet *)0);

  VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
  cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
  VkCommandBuffer cb; VKX(acb(dev, &cbai, &cb));
  VkCommandBufferBeginInfo cbbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

  VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
  VkFence fence; VKX(ccf(dev, &fci, (const VkAllocationCallbacks *)0, &fence));

  host[0] = N;

  printf("\n=== 1: one dispatch per submit, %d iterations (fenced, 10s timeout) ===\n", iters);
  for (int it = 0; it < iters; it++) {
    if (!reset_iteration(dev, rcb, cb, crf, fence)) return 1;
    double t0 = now_ms();
    VKX(bcb(cb, &cbbi));
    cbp(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    cbds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, (uint32_t *)0);
    cdisp(cb, (N + 63) / 64, 1, 1);
    VKX(ecb(cb));
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    VkResult submit_result = qs(queue, 1, &si, fence);
    VKX(submit_result);
    VkResult r = wwf(dev, 1, &fence, VK_TRUE, 10ull * 1000 * 1000 * 1000);
    VKX(r);
    double t1 = now_ms();
    printf("  iter %2d: submit+dispatch+fence %8.2f ms (r=%d)\n", it, t1 - t0, r);
    fflush(stdout);
  }

  printf("\n=== 2: 16 dispatches in ONE submit, %d iterations ===\n", iters);
  for (int it = 0; it < iters; it++) {
    if (!reset_iteration(dev, rcb, cb, crf, fence)) return 1;
    double t0 = now_ms();
    VKX(bcb(cb, &cbbi));
    cbp(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    cbds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, (uint32_t *)0);
    for (int d = 0; d < 16; d++) cdisp(cb, (N + 63) / 64, 1, 1);
    VKX(ecb(cb));
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    VkResult submit_result = qs(queue, 1, &si, fence);
    VKX(submit_result);
    VkResult r = wwf(dev, 1, &fence, VK_TRUE, 10ull * 1000 * 1000 * 1000);
    VKX(r);
    double t1 = now_ms();
    printf("  iter %2d: 16 dispatches + fence %8.2f ms (r=%d)\n", it, t1 - t0, r);
    fflush(stdout);
  }

  printf("\n=== 3: buffer copy only (no compute), %d iterations ===\n", iters);
  for (int it = 0; it < iters; it++) {
    if (!reset_iteration(dev, rcb, cb, crf, fence)) return 1;
    double t0 = now_ms();
    VKX(bcb(cb, &cbbi));
    VkBufferCopy region = { 0, 0, bytes };
    ccb(cb, buf, buf, 1, &region);
    VKX(ecb(cb));
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    VkResult submit_result = qs(queue, 1, &si, fence);
    VKX(submit_result);
    VkResult r = wwf(dev, 1, &fence, VK_TRUE, 10ull * 1000 * 1000 * 1000);
    VKX(r);
    double t1 = now_ms();
    printf("  iter %2d: copy + fence %8.2f ms (r=%d)\n", it, t1 - t0, r);
    fflush(stdout);
  }

  printf("\nDONE\n");
  return 0;
}
