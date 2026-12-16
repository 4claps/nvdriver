/* Minimal Vulkan compute probe: allocates device memory, dispatches a trivial
 * shader, and reads the result back. Used to characterise the NVIDIA 470
 * Kepler Vulkan crash without involving ggml or ZONOS3.
 *
 * Selects the device by PCI vendor/device id so the same binary can target
 * either the NVIDIA 470 ICD or RADV on the Kaveri. */
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The Vulkan headers define vkGetInstanceProcAddr as a macro that redirects to
 * the loader's interception symbol, whose signature differs from the core
 * PFN. Take the core function pointer's address directly instead. */
static PFN_vkGetInstanceProcAddr gipa_core;
static PFN_vkGetDeviceProcAddr gdpa_core;
static PFN_vkCreateInstance pvkCreateInstance;
static PFN_vkEnumeratePhysicalDevices pvkEnumeratePhysicalDevices;
static PFN_vkGetPhysicalDeviceProperties pvkGetPhysicalDeviceProperties;
static PFN_vkGetPhysicalDeviceQueueFamilyProperties pvkGetPhysicalDeviceQueueFamilyProperties;
static PFN_vkGetPhysicalDeviceMemoryProperties pvkGetPhysicalDeviceMemoryProperties;
static PFN_vkCreateDevice pvkCreateDevice;
static PFN_vkGetDeviceQueue pvkGetDeviceQueue;
static PFN_vkCreateBuffer pvkCreateBuffer;
static PFN_vkGetBufferMemoryRequirements pvkGetBufferMemoryRequirements;
static PFN_vkAllocateMemory pvkAllocateMemory;
static PFN_vkBindBufferMemory pvkBindBufferMemory;
static PFN_vkMapMemory pvkMapMemory;
static PFN_vkUnmapMemory pvkUnmapMemory;
static PFN_vkCreateDescriptorSetLayout pvkCreateDescriptorSetLayout;
static PFN_vkCreatePipelineLayout pvkCreatePipelineLayout;
static PFN_vkCreateShaderModule pvkCreateShaderModule;
static PFN_vkCreateComputePipelines pvkCreateComputePipelines;
static PFN_vkCreateDescriptorPool pvkCreateDescriptorPool;
static PFN_vkAllocateDescriptorSets pvkAllocateDescriptorSets;
static PFN_vkUpdateDescriptorSets pvkUpdateDescriptorSets;
static PFN_vkCreateCommandPool pvkCreateCommandPool;
static PFN_vkAllocateCommandBuffers pvkAllocateCommandBuffers;
static PFN_vkBeginCommandBuffer pvkBeginCommandBuffer;
static PFN_vkEndCommandBuffer pvkEndCommandBuffer;
static PFN_vkResetCommandBuffer pvkResetCommandBuffer;
static PFN_vkQueueSubmit pvkQueueSubmit;
static PFN_vkQueueWaitIdle pvkQueueWaitIdle;
static PFN_vkCreateFence pvkCreateFence;
static PFN_vkCmdBindPipeline pvkCmdBindPipeline;
static PFN_vkCmdBindDescriptorSets pvkCmdBindDescriptorSets;
static PFN_vkCmdDispatch pvkCmdDispatch;

#define VK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
    printf("FAIL %s -> %d\n", #x, _r); fflush(stdout); return 1; } } while (0)

static const char *shader =
  "#version 450\n"
  "layout(local_size_x = 64) in;\n"
  "layout(set = 0, binding = 0) buffer B { uint v[]; };\n"
  "void main() { uint i = gl_GlobalInvocationID.x;\n"
  "  if (i < v[1]) v[i] = i * 3u + 7u; }\n";

static int load_vulkan(void) {
  void *h = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!h) { printf("FAIL dlopen libvulkan.so.1: %s\n", dlerror()); return 0; }
  /* Resolve the core entry points by name via dlsym. The Vulkan headers
   * macro-redirect vkGetInstanceProcAddr to the loader's interception symbol
   * with a different signature, so the raw symbol is fetched by name. */
  gipa_core = (PFN_vkGetInstanceProcAddr)dlsym(h, "vkGetInstanceProcAddr");
  if (!gipa_core) { printf("FAIL no vkGetInstanceProcAddr\n"); return 0; }
  gdpa_core = (PFN_vkGetDeviceProcAddr)dlsym(h, "vkGetDeviceProcAddr");
  if (!gdpa_core) { printf("FAIL no vkGetDeviceProcAddr\n"); return 0; }
  return 1;
}

static void load_instance_fns(void) {
  /* Only vkCreateInstance is resolvable with a NULL instance. The rest are
   * instance-level commands and must be resolved after the instance exists,
   * via vkGetInstanceProcAddr(instance, name). */
  pvkCreateInstance = (PFN_vkCreateInstance)gipa_core((VkInstance)0, "vkCreateInstance");
}

/* Resolve instance-level entry points. Must be called after vkCreateInstance. */
static void load_inst_fns(VkInstance inst) {
  pvkEnumeratePhysicalDevices = (PFN_vkEnumeratePhysicalDevices)gipa_core(inst, "vkEnumeratePhysicalDevices");
  pvkGetPhysicalDeviceProperties = (PFN_vkGetPhysicalDeviceProperties)gipa_core(inst, "vkGetPhysicalDeviceProperties");
  pvkGetPhysicalDeviceQueueFamilyProperties = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa_core(inst, "vkGetPhysicalDeviceQueueFamilyProperties");
  pvkGetPhysicalDeviceMemoryProperties = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa_core(inst, "vkGetPhysicalDeviceMemoryProperties");
  pvkCreateDevice = (PFN_vkCreateDevice)gipa_core(inst, "vkCreateDevice");
  if (!pvkEnumeratePhysicalDevices || !pvkCreateDevice) {
    printf("FAIL could not resolve instance-level entry points\n"); fflush(stdout);
  }
}

static void load_device_fns(VkDevice dev) {
  PFN_vkGetDeviceProcAddr gdpa = gdpa_core;
  pvkGetDeviceQueue = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
  pvkCreateBuffer = (PFN_vkCreateBuffer)gdpa(dev, "vkCreateBuffer");
  pvkGetBufferMemoryRequirements = (PFN_vkGetBufferMemoryRequirements)gdpa(dev, "vkGetBufferMemoryRequirements");
  pvkAllocateMemory = (PFN_vkAllocateMemory)gdpa(dev, "vkAllocateMemory");
  pvkBindBufferMemory = (PFN_vkBindBufferMemory)gdpa(dev, "vkBindBufferMemory");
  pvkMapMemory = (PFN_vkMapMemory)gdpa(dev, "vkMapMemory");
  pvkUnmapMemory = (PFN_vkUnmapMemory)gdpa(dev, "vkUnmapMemory");
  pvkCreateDescriptorSetLayout = (PFN_vkCreateDescriptorSetLayout)gdpa(dev, "vkCreateDescriptorSetLayout");
  pvkCreatePipelineLayout = (PFN_vkCreatePipelineLayout)gdpa(dev, "vkCreatePipelineLayout");
  pvkCreateShaderModule = (PFN_vkCreateShaderModule)gdpa(dev, "vkCreateShaderModule");
  pvkCreateComputePipelines = (PFN_vkCreateComputePipelines)gdpa(dev, "vkCreateComputePipelines");
  pvkCreateDescriptorPool = (PFN_vkCreateDescriptorPool)gdpa(dev, "vkCreateDescriptorPool");
  pvkAllocateDescriptorSets = (PFN_vkAllocateDescriptorSets)gdpa(dev, "vkAllocateDescriptorSets");
  pvkUpdateDescriptorSets = (PFN_vkUpdateDescriptorSets)gdpa(dev, "vkUpdateDescriptorSets");
  pvkCreateCommandPool = (PFN_vkCreateCommandPool)gdpa(dev, "vkCreateCommandPool");
  pvkAllocateCommandBuffers = (PFN_vkAllocateCommandBuffers)gdpa(dev, "vkAllocateCommandBuffers");
  pvkBeginCommandBuffer = (PFN_vkBeginCommandBuffer)gdpa(dev, "vkBeginCommandBuffer");
  pvkEndCommandBuffer = (PFN_vkEndCommandBuffer)gdpa(dev, "vkEndCommandBuffer");
  pvkResetCommandBuffer = (PFN_vkResetCommandBuffer)gdpa(dev, "vkResetCommandBuffer");
  pvkQueueSubmit = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
  pvkQueueWaitIdle = (PFN_vkQueueWaitIdle)gdpa(dev, "vkQueueWaitIdle");
  pvkCreateFence = (PFN_vkCreateFence)gdpa(dev, "vkCreateFence");
  pvkCmdBindPipeline = (PFN_vkCmdBindPipeline)gdpa(dev, "vkCmdBindPipeline");
  pvkCmdBindDescriptorSets = (PFN_vkCmdBindDescriptorSets)gdpa(dev, "vkCmdBindDescriptorSets");
  pvkCmdDispatch = (PFN_vkCmdDispatch)gdpa(dev, "vkCmdDispatch");
  /* Every entry point used below must be non-NULL; a NULL here would
   * segfault at the call site rather than at a meaningful place. */
  {
    struct { const char *n; void *p; } t[] = {
      {"vkGetDeviceQueue",(void*)pvkGetDeviceQueue},{"vkCreateBuffer",(void*)pvkCreateBuffer},
      {"vkGetBufferMemoryRequirements",(void*)pvkGetBufferMemoryRequirements},{"vkAllocateMemory",(void*)pvkAllocateMemory},
      {"vkBindBufferMemory",(void*)pvkBindBufferMemory},{"vkMapMemory",(void*)pvkMapMemory},
      {"vkUnmapMemory",(void*)pvkUnmapMemory},{"vkCreateDescriptorSetLayout",(void*)pvkCreateDescriptorSetLayout},
      {"vkCreatePipelineLayout",(void*)pvkCreatePipelineLayout},{"vkCreateShaderModule",(void*)pvkCreateShaderModule},
      {"vkCreateComputePipelines",(void*)pvkCreateComputePipelines},{"vkCreateDescriptorPool",(void*)pvkCreateDescriptorPool},
      {"vkAllocateDescriptorSets",(void*)pvkAllocateDescriptorSets},{"vkUpdateDescriptorSets",(void*)pvkUpdateDescriptorSets},
      {"vkCreateCommandPool",(void*)pvkCreateCommandPool},{"vkAllocateCommandBuffers",(void*)pvkAllocateCommandBuffers},
      {"vkBeginCommandBuffer",(void*)pvkBeginCommandBuffer},{"vkEndCommandBuffer",(void*)pvkEndCommandBuffer},
      {"vkResetCommandBuffer",(void*)pvkResetCommandBuffer},
      {"vkQueueSubmit",(void*)pvkQueueSubmit},{"vkQueueWaitIdle",(void*)pvkQueueWaitIdle},
      {"vkCreateFence",(void*)pvkCreateFence},{"vkCmdBindPipeline",(void*)pvkCmdBindPipeline},
      {"vkCmdBindDescriptorSets",(void*)pvkCmdBindDescriptorSets},{"vkCmdDispatch",(void*)pvkCmdDispatch},
    };
    for (unsigned i = 0; i < sizeof t / sizeof t[0]; i++) {
      if (!t[i].p) { printf("FAIL unresolved %s\n", t[i].n); fflush(stdout); return; }
    }
  }
  printf("device entry points: all resolved\n"); fflush(stdout);
}

int main(int argc, char **argv) {
  unsigned want_vendor = 0x10de, want_device = 0x1184;
  const char *spv_path = "/tmp/probe.spv";
  if (argc > 2) { want_vendor = strtoul(argv[1], NULL, 0); want_device = strtoul(argv[2], NULL, 0); }
  if (argc > 3) spv_path = argv[3];

  if (!load_vulkan()) return 1;
  load_instance_fns();

  VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
  app.apiVersion = VK_API_VERSION_1_1;
  app.pApplicationName = "vkprobe";

  VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
  ici.pApplicationInfo = &app;

  VkInstance inst;
  VK(pvkCreateInstance(&ici, (const VkAllocationCallbacks *)0, &inst));
  load_inst_fns(inst);

  uint32_t n = 0;
  VK(pvkEnumeratePhysicalDevices(inst, &n, NULL));
  if (n == 0) { printf("FAIL no physical devices\n"); return 1; }
  VkPhysicalDevice *devs = calloc(n, sizeof *devs);
  pvkEnumeratePhysicalDevices(inst, &n, devs);
  printf("physical devices: %u\n", n); fflush(stdout);

  VkPhysicalDevice target = VK_NULL_HANDLE;
  for (uint32_t i = 0; i < n; i++) {
    VkPhysicalDeviceProperties p;
    pvkGetPhysicalDeviceProperties(devs[i], &p);
    printf("  [%u] %s  vendor=0x%04x device=0x%04x  api=%u.%u.%u  type=%d\n",
           i, p.deviceName, p.vendorID, p.deviceID,
           VK_VERSION_MAJOR(p.apiVersion), VK_VERSION_MINOR(p.apiVersion), VK_VERSION_PATCH(p.apiVersion),
           (int)p.deviceType);
    fflush(stdout);
    if (p.vendorID == want_vendor && p.deviceID == want_device) target = devs[i];
  }
  if (target == VK_NULL_HANDLE) { printf("FAIL target device not found\n"); return 1; }

  uint32_t qn = 0;
  pvkGetPhysicalDeviceQueueFamilyProperties(target, &qn, NULL);
  VkQueueFamilyProperties *qps = calloc(qn, sizeof *qps);
  pvkGetPhysicalDeviceQueueFamilyProperties(target, &qn, qps);
  uint32_t qf = UINT32_MAX;
  for (uint32_t i = 0; i < qn; i++) if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
  if (qf == UINT32_MAX) { printf("FAIL no compute queue family\n"); return 1; }
  printf("compute queue family: %u\n", qf); fflush(stdout);

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
  qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;

  VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
  dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
  VkDevice dev;
  printf("calling vkCreateDevice...\n"); fflush(stdout);
  VK(pvkCreateDevice(target, &dci, (const VkAllocationCallbacks *)0, &dev));
  printf("vkCreateDevice OK\n"); fflush(stdout);
  load_device_fns(dev);

  VkQueue queue; pvkGetDeviceQueue(dev, qf, 0, &queue);
  printf("got queue\n"); fflush(stdout);

  const uint32_t N = 256;
  /* The first word is the stable element count read by the shader; the N
   * output words follow it. */
  VkDeviceSize bytes = (N + 1) * sizeof(uint32_t);
  VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
  bci.size = bytes; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VkBuffer buf; VK(pvkCreateBuffer(dev, &bci, (const VkAllocationCallbacks *)0, &buf));
  printf("created buffer\n"); fflush(stdout);

  VkMemoryRequirements mr; pvkGetBufferMemoryRequirements(dev, buf, &mr);
  VkPhysicalDeviceMemoryProperties mp; pvkGetPhysicalDeviceMemoryProperties(target, &mp);
  uint32_t mt = UINT32_MAX;
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
    if (!(mr.memoryTypeBits & (1u << i))) continue;
    VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if ((mp.memoryTypes[i].propertyFlags & want) == want) { mt = i; break; }
  }
  if (mt == UINT32_MAX) { printf("FAIL no host-visible coherent memory type\n"); return 1; }
  printf("memory type %u (of %u)\n", mt, mp.memoryTypeCount); fflush(stdout);

  VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
  mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
  VkDeviceMemory mem; VK(pvkAllocateMemory(dev, &mai, (const VkAllocationCallbacks *)0, &mem));
  printf("allocated memory (%zu bytes)\n", (size_t)mr.size); fflush(stdout);
  VK(pvkBindBufferMemory(dev, buf, mem, 0));
  printf("bound buffer\n"); fflush(stdout);

  VkDescriptorSetLayoutBinding b = { 0 };
  b.binding = 0; b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  b.descriptorCount = 1; b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  VkDescriptorSetLayoutCreateInfo dslci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
  dslci.bindingCount = 1; dslci.pBindings = &b;
  VkDescriptorSetLayout dsl; VK(pvkCreateDescriptorSetLayout(dev, &dslci, (const VkAllocationCallbacks *)0, &dsl));
  printf("descriptor set layout\n"); fflush(stdout);

  VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
  plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
  VkPipelineLayout pl; VK(pvkCreatePipelineLayout(dev, &plci, (const VkAllocationCallbacks *)0, &pl));
  printf("pipeline layout\n"); fflush(stdout);

  /* Load a precompiled SPIR-V module: the shader compiler is not part of
   * this probe, so a pipeline failure is a driver failure. */
  FILE *sf = fopen(spv_path, "rb");
  if (!sf) { printf("FAIL cannot open %s\n", spv_path); return 1; }
  fseek(sf, 0, SEEK_END); long ssz = ftell(sf); fseek(sf, 0, SEEK_SET);
  uint32_t *spirv = malloc((size_t)ssz);
  if (fread(spirv, 1, (size_t)ssz, sf) != (size_t)ssz) { printf("FAIL read spirv\n"); return 1; }
  fclose(sf);
  printf("spirv module: %ld bytes\n", ssz); fflush(stdout);

  VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
  smci.codeSize = (size_t)ssz; smci.pCode = spirv;
  VkShaderModule sm; VK(pvkCreateShaderModule(dev, &smci, (const VkAllocationCallbacks *)0, &sm));
  printf("shader module\n"); fflush(stdout);

  VkPipelineShaderStageCreateInfo st = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
  st.stage = VK_SHADER_STAGE_COMPUTE_BIT; st.module = sm; st.pName = "main";
  VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
  cpci.stage = st; cpci.layout = pl;
  VkPipeline pipe; VK(pvkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, (const VkAllocationCallbacks *)0, &pipe));
  printf("compute pipeline\n"); fflush(stdout);

  VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
  VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
  dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
  VkDescriptorPool dp; VK(pvkCreateDescriptorPool(dev, &dpci, (const VkAllocationCallbacks *)0, &dp));
  printf("descriptor pool\n"); fflush(stdout);

  VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
  dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
  VkDescriptorSet ds; VK(pvkAllocateDescriptorSets(dev, &dsai, &ds));
  printf("descriptor set\n"); fflush(stdout);

  VkDescriptorBufferInfo dbi = { buf, 0, bytes };
  VkWriteDescriptorSet w = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
  w.dstSet = ds; w.dstBinding = 0; w.descriptorCount = 1;
  w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = &dbi;
  pvkUpdateDescriptorSets(dev, 1, &w, 0, NULL);

  uint32_t *host = NULL;
  VK(pvkMapMemory(dev, mem, 0, bytes, 0, (void **)&host));
  host[0] = N;

  VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
  cpi.queueFamilyIndex = qf;
  cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  VkCommandPool cp; VK(pvkCreateCommandPool(dev, &cpi, NULL, &cp));

  VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
  cbai.commandPool = cp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
  VkCommandBuffer cb; VK(pvkAllocateCommandBuffers(dev, &cbai, &cb));

  VkCommandBufferBeginInfo cbbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
  VK(pvkBeginCommandBuffer(cb, &cbbi));
  pvkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
  pvkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, (uint32_t *)0);
  pvkCmdDispatch(cb, (N + 63) / 64, 1, 1);
  VK(pvkEndCommandBuffer(cb));

  VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
  si.commandBufferCount = 1; si.pCommandBuffers = &cb;
  VK(pvkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
  printf("submit: OK (waiting)\n"); fflush(stdout);

  VK(pvkQueueWaitIdle(queue));
  printf("queue idle: OK\n"); fflush(stdout);

  int ok = 1;
  for (uint32_t i = 0; i < N; i++) {
    uint32_t want = i * 3u + 7u;
    if (host[i + 1] != want) { printf("FAIL host[%u]=%u want=%u\n", i + 1, host[i + 1], want); ok = 0; break; }
  }
  printf("compute result: %s\n", ok ? "PASS" : "FAIL");
  pvkUnmapMemory(dev, mem);

  /* Repeat the submit+wait cycle and time each iteration. If a driver
   * accumulates per-submission state, the per-iteration wall time grows
   * even though the work is identical every time. */
  if (argc > 4) {
    int iters = atoi(argv[4]);
    printf("--- timing %d identical submit+wait cycles ---\n", iters);
    for (int it = 0; it < iters; it++) {
      struct timespec t0, t1;
      VK(pvkResetCommandBuffer(cb, 0));
      clock_gettime(CLOCK_MONOTONIC, &t0);
      pvkBeginCommandBuffer(cb, &cbbi);
      pvkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      pvkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, (uint32_t *)0);
      pvkCmdDispatch(cb, (N + 63) / 64, 1, 1);
      pvkEndCommandBuffer(cb);
      VkSubmitInfo si2 = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
      si2.commandBufferCount = 1; si2.pCommandBuffers = &cb;
      pvkQueueSubmit(queue, 1, &si2, VK_NULL_HANDLE);
      pvkQueueWaitIdle(queue);
      clock_gettime(CLOCK_MONOTONIC, &t1);
      double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
      printf("  iter %2d: %.2f ms\n", it, ms);
      fflush(stdout);
    }
  }
  printf("ALL OK\n");
  return ok ? 0 : 1;
}
