/* Does the NVIDIA 470 Vulkan driver's pipeline compilation get slower over
 * time on the same host, and is it the flash-attn path?
 *
 * The ZONOS3 ZAC decode on the GTX 770 grows by exactly 2.00 s per iteration.
 * ggml's flash-attn pipeline is keyed by a vk_fa_pipeline_state that includes
 * split_k, and split_k is derived from the KV length, so a changing KV length
 * produces a new pipeline that has to be compiled. NVIDIA's 470 driver reports
 * no shaderCoreCount, so ggml falls back to 16 and takes a different split_k
 * path than RADV does.
 *
 * This probe compiles a compute pipeline repeatedly from the same SPIR-V and
 * reports each compile's wall time. If the driver's pipeline compiler becomes
 * progressively slower (or if each compile leaves state behind), that is the
 * mechanism behind a per-decode cost that grows.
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
  if (argc > 2) { want_vendor = strtoul(argv[1], NULL, 0); want_device = strtoul(argv[2], NULL, 0); }
  if (argc > 3) iters = atoi(argv[3]);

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
  if (cd(target, &dci, (const VkAllocationCallbacks *)0, &dev) != VK_SUCCESS) { printf("no device\n"); return 1; }

  PFN_vkCreateShaderModule csm = (PFN_vkCreateShaderModule)gdpa(dev, "vkCreateShaderModule");
  PFN_vkCreatePipelineLayout cpl = (PFN_vkCreatePipelineLayout)gdpa(dev, "vkCreatePipelineLayout");
  PFN_vkCreateComputePipelines ccpip = (PFN_vkCreateComputePipelines)gdpa(dev, "vkCreateComputePipelines");
  PFN_vkDestroyPipeline dpip = (PFN_vkDestroyPipeline)gdpa(dev, "vkDestroyPipeline");
  PFN_vkDestroyShaderModule dsm = (PFN_vkDestroyShaderModule)gdpa(dev, "vkDestroyShaderModule");

  FILE *sf = fopen("/tmp/probe.spv", "rb");
  if (!sf) { printf("need /tmp/probe.spv\n"); return 1; }
  fseek(sf, 0, SEEK_END); long ssz = ftell(sf); fseek(sf, 0, SEEK_SET);
  uint32_t *spirv = malloc((size_t)ssz);
  if (fread(spirv, 1, (size_t)ssz, sf) != (size_t)ssz) { printf("read fail\n"); return 1; }
  fclose(sf);

  VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
  smci.codeSize = (size_t)ssz; smci.pCode = spirv;
  VkShaderModule sm;
  if (csm(dev, &smci, (const VkAllocationCallbacks *)0, &sm) != VK_SUCCESS) { printf("shader fail\n"); return 1; }

  VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
  VkPipelineLayout pl;
  if (cpl(dev, &plci, (const VkAllocationCallbacks *)0, &pl) != VK_SUCCESS) { printf("layout fail\n"); return 1; }

  VkPipelineShaderStageCreateInfo st = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
  st.stage = VK_SHADER_STAGE_COMPUTE_BIT; st.module = sm; st.pName = "main";
  VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
  cpci.stage = st; cpci.layout = pl;

  printf("\n=== compile+destroy a compute pipeline, %d cycles ===\n", iters);
  for (int it = 0; it < iters; it++) {
    double t0 = now_ms();
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r = ccpip(dev, VK_NULL_HANDLE, 1, &cpci, (const VkAllocationCallbacks *)0, &pipe);
    double t1 = now_ms();
    if (r != VK_SUCCESS) { printf("  iter %2d: createComputePipelines -> %d\n", it, r); break; }
    dpip(dev, pipe, (const VkAllocationCallbacks *)0);
    double t2 = now_ms();
    printf("  iter %2d: compile %8.2f ms | destroy %6.2f ms\n", it, t1 - t0, t2 - t1);
    fflush(stdout);
  }
  printf("\nDONE\n");
  return 0;
}
