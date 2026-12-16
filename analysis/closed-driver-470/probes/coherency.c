/* Is the NVIDIA 470 Vulkan driver's failure a host-memory coherency problem?
 *
 * The compute results are intermittently wrong on the GTX 770 but always
 * correct on RADV. The probe writes the input from the host, dispatches, then
 * reads the output from the host through a HOST_VISIBLE|HOST_COHERENT
 * mapping.
 *
 * Three candidate mechanisms, tested separately:
 *
 *   A. host write is not visible to the GPU  -> wrong input
 *   B. GPU write is not visible to the host  -> wrong output
 *   C. neither                              -> the dispatch itself is broken
 *
 * Method: put a known value in the host buffer, dispatch a shader that copies
 * it and writes a marker, then read the host buffer back. If the marker is
 * missing the dispatch did not happen. If the input value was corrupted the
 * host->device direction is broken. If the output is stale the device->host
 * direction is broken.
 *
 * The shader reads v[0] and writes v[1] = v[0] + 1. v[2] = 0xA5A5A5A5 is the
 * "dispatch happened" marker.
 *
 * Every wait is fenced and time-bounded.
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
  if (!target) { printf("TARGET NOT FOUND\n"); return 1; }

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
  qci.queueFamilyIndex = 0; qci.queueCount = 1; qci.pQueuePriorities = &prio;
  VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
  dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
  VkDevice dev;
  if (cd(target, &dci, (const VkAllocationCallbacks *)0, &dev) != VK_SUCCESS) { printf("no device\n"); return 1; }

  /* Memory type: prefer DEVICE_LOCAL + HOST_VISIBLE, else HOST_VISIBLE. */
  VkPhysicalDeviceMemoryProperties mp; gmpm(target, &mp);
  uint32_t mt = UINT32_MAX, mt_device = UINT32_MAX;
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
    if (!(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
    if (!(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) continue;
    if (mt == UINT32_MAX) mt = i;
    if ((mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && mt_device == UINT32_MAX)
      mt_device = i;
  }
  printf("using memory type %u (device-local variant %u)\n", mt, mt_device);
  if (mt == UINT32_MAX) { printf("no host-visible coherent memory\n"); return 1; }

  PFN_vkCreateBuffer cbuf = (PFN_vkCreateBuffer)gdpa(dev, "vkCreateBuffer");
  PFN_vkGetBufferMemoryRequirements gbrmr = (PFN_vkGetBufferMemoryRequirements)gdpa(dev, "vkGetBufferMemoryRequirements");
  PFN_vkAllocateMemory amem = (PFN_vkAllocateMemory)gdpa(dev, "vkAllocateMemory");
  PFN_vkBindBufferMemory bbm = (PFN_vkBindBufferMemory)gdpa(dev, "vkBindBufferMemory");
  PFN_vkMapMemory mapmem = (PFN_vkMapMemory)gdpa(dev, "vkMapMemory");
  PFN_vkUnmapMemory unmapmem = (PFN_vkUnmapMemory)gdpa(dev, "vkUnmapMemory");
  PFN_vkFlushMappedMemoryRanges fmmr = (PFN_vkFlushMappedMemoryRanges)gdpa(dev, "vkFlushMappedMemoryRanges");
  PFN_vkInvalidateMappedMemoryRanges immr = (PFN_vkInvalidateMappedMemoryRanges)gdpa(dev, "vkInvalidateMappedMemoryRanges");
  PFN_vkCreateDescriptorSetLayout cdsl = (PFN_vkCreateDescriptorSetLayout)gdpa(dev, "vkCreateDescriptorSetLayout");
  PFN_vkCreatePipelineLayout cpl = (PFN_vkCreatePipelineLayout)gdpa(dev, "vkCreatePipelineLayout");
  PFN_vkCreateShaderModule csm = (PFN_vkCreateShaderModule)gdpa(dev, "vkCreateShaderModule");
  PFN_vkCreateComputePipelines ccpip = (PFN_vkCreateComputePipelines)gdpa(dev, "vkCreateComputePipelines");
  PFN_vkCreateDescriptorPool cdp = (PFN_vkCreateDescriptorPool)gdpa(dev, "vkCreateDescriptorPool");
  PFN_vkAllocateDescriptorSets ads = (PFN_vkAllocateDescriptorSets)gdpa(dev, "vkAllocateDescriptorSets");
  PFN_vkUpdateDescriptorSets uds = (PFN_vkUpdateDescriptorSets)gdpa(dev, "vkUpdateDescriptorSets");
  PFN_vkCreateCommandPool ccp = (PFN_vkCreateCommandPool)gdpa(dev, "vkCreateCommandPool");
  PFN_vkAllocateCommandBuffers acb = (PFN_vkAllocateCommandBuffers)gdpa(dev, "vkAllocateCommandBuffers");
  PFN_vkResetCommandBuffer rcb = (PFN_vkResetCommandBuffer)gdpa(dev, "vkResetCommandBuffer");
  PFN_vkBeginCommandBuffer bcb = (PFN_vkBeginCommandBuffer)gdpa(dev, "vkBeginCommandBuffer");
  PFN_vkEndCommandBuffer ecb = (PFN_vkEndCommandBuffer)gdpa(dev, "vkEndCommandBuffer");
  PFN_vkQueueSubmit qs = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
  PFN_vkCreateFence ccf = (PFN_vkCreateFence)gdpa(dev, "vkCreateFence");
  PFN_vkResetFences crf = (PFN_vkResetFences)gdpa(dev, "vkResetFences");
  PFN_vkWaitForFences wwf = (PFN_vkWaitForFences)gdpa(dev, "vkWaitForFences");
  PFN_vkGetDeviceQueue gdq = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
  PFN_vkCmdBindPipeline cbp = (PFN_vkCmdBindPipeline)gdpa(dev, "vkCmdBindPipeline");
  PFN_vkCmdBindDescriptorSets cbds = (PFN_vkCmdBindDescriptorSets)gdpa(dev, "vkCmdBindDescriptorSets");
  PFN_vkCmdDispatch cdisp = (PFN_vkCmdDispatch)gdpa(dev, "vkCmdDispatch");
  PFN_vkCmdPipelineBarrier cpb = (PFN_vkCmdPipelineBarrier)gdpa(dev, "vkCmdPipelineBarrier");

  const uint32_t N = 64;
  VkDeviceSize bytes = N * 4;
  VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
  bci.size = bytes; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  VkBuffer buf;
  if (cbuf(dev, &bci, (const VkAllocationCallbacks *)0, &buf) != VK_SUCCESS) { printf("buffer fail\n"); return 1; }
  VkMemoryRequirements mr; gbrmr(dev, buf, &mr);
  VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
  mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
  VkDeviceMemory mem;
  if (amem(dev, &mai, (const VkAllocationCallbacks *)0, &mem) != VK_SUCCESS) { printf("mem fail\n"); return 1; }
  bbm(dev, buf, mem, 0);
  uint32_t *host = NULL;
  mapmem(dev, mem, 0, bytes, 0, (void **)&host);

  /* SPIR-V: v[1] = v[0] + 1; v[2] = 0xA5A5A5A5 (dispatch marker). */
  FILE *sf = fopen("/tmp/marker.spv", "rb");
  if (!sf) { printf("need /tmp/marker.spv\n"); return 1; }
  fseek(sf, 0, SEEK_END); long ssz = ftell(sf); fseek(sf, 0, SEEK_SET);
  uint32_t *spirv = malloc((size_t)ssz);
  if (fread(spirv, 1, (size_t)ssz, sf) != (size_t)ssz) { printf("read fail\n"); return 1; }
  fclose(sf);

  VkDescriptorSetLayoutBinding b = { 0 };
  b.binding = 0; b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  b.descriptorCount = 1; b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  VkDescriptorSetLayoutCreateInfo dslci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
  dslci.bindingCount = 1; dslci.pBindings = &b;
  VkDescriptorSetLayout dsl; cdsl(dev, &dslci, (const VkAllocationCallbacks *)0, &dsl);
  VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
  plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
  VkPipelineLayout pl; cpl(dev, &plci, (const VkAllocationCallbacks *)0, &pl);
  VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
  smci.codeSize = (size_t)ssz; smci.pCode = spirv;
  VkShaderModule sm; csm(dev, &smci, (const VkAllocationCallbacks *)0, &sm);
  VkPipelineShaderStageCreateInfo st = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
  st.stage = VK_SHADER_STAGE_COMPUTE_BIT; st.module = sm; st.pName = "main";
  VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
  cpci.stage = st; cpci.layout = pl;
  VkPipeline pipe; ccpip(dev, VK_NULL_HANDLE, 1, &cpci, (const VkAllocationCallbacks *)0, &pipe);
  VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
  VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
  dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
  VkDescriptorPool dp; cdp(dev, &dpci, (const VkAllocationCallbacks *)0, &dp);
  VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
  dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
  VkDescriptorSet ds; ads(dev, &dsai, &ds);
  VkDescriptorBufferInfo dbi = { buf, 0, bytes };
  VkWriteDescriptorSet w = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
  w.dstSet = ds; w.dstBinding = 0; w.descriptorCount = 1;
  w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = &dbi;
  uds(dev, 1, &w, 0, (VkCopyDescriptorSet *)0);
  VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
  cpi.queueFamilyIndex = 0;
  cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  VkCommandPool pool; ccp(dev, &cpi, (const VkAllocationCallbacks *)0, &pool);
  VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
  cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
  VkCommandBuffer cb; acb(dev, &cbai, &cb);
  VkCommandBufferBeginInfo cbbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
  VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
  VkFence fence; ccf(dev, &fci, (const VkAllocationCallbacks *)0, &fence);
  VkQueue queue; gdq(dev, 0, 0, &queue);

  const uint32_t INPUT = 0x12345678;
  const uint32_t MARKER = 0xA5A5A5A5;

  printf("\n=== %d cycles: classify each failure ===\n", iters);
  int ok = 0, ambiguous = 0, host_to_dev = 0, dev_to_host = 0;
  int submit_failed = 0, wait_failed = 0, reset_failed = 0;
  for (int it = 0; it < iters; it++) {
    host[0] = INPUT;
    host[1] = 0;
    host[2] = 0;

    /* Explicit flush/invalidate if the driver offers them, to separate a
     * coherency problem from a dispatch problem. */
    if (fmmr) {
      VkMappedMemoryRange range = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
      range.memory = mem; range.offset = 0; range.size = VK_WHOLE_SIZE;
      fmmr(dev, 1, &range);
    }

    /* The same command buffer is reused, so it must be returned to the
     * initial state before every begin.  The pool was created with
     * VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT for this reset. */
    VkResult res_reset = rcb(cb, 0);
    if (res_reset != VK_SUCCESS) {
      printf("  iter %2d: reset=0x%x -> RESET FAILED\n", it, res_reset);
      reset_failed++;
      fflush(stdout);
      break;
    }

    /* A successful wait from the preceding iteration proves that the fence
     * is no longer pending, so it is safe to return it to the unsignaled
     * state before the next submit. */
    crf(dev, 1, &fence);
    bcb(cb, &cbbi);
    cbp(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    cbds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, (uint32_t *)0);
    cdisp(cb, 1, 1, 1);
    VkMemoryBarrier host_read_barrier = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    host_read_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    host_read_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    cpb(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
        0, 1, &host_read_barrier, 0, NULL, 0, NULL);
    ecb(cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    VkResult res_qs = qs(queue, 1, &si, fence);
    VkResult res_wait = VK_SUCCESS;
    if (res_qs == VK_SUCCESS) {
      res_wait = wwf(dev, 1, &fence, VK_TRUE, 10ull * 1000 * 1000 * 1000);
    }

    if (res_qs != VK_SUCCESS) {
      /* Do not reuse the host buffer, fence, or command buffer after a failed
       * submit.  The submission state is not known to be quiescent. */
      printf("  iter %2d: submit=0x%x wait=not-called -> SUBMIT FAILED (stopping)\n",
             it, res_qs);
      submit_failed++;
      fflush(stdout);
      break;
    }
    if (res_wait != VK_SUCCESS) {
      /* The timed wait failed, so the submission may still be pending.  Do
       * not reset the fence, reset the command buffer, rewrite the host
       * buffer, or submit again. */
      printf("  iter %2d: submit=0x%x wait=0x%x -> WAIT FAILED (stopping; "
             "outstanding work not reused)\n", it, res_qs, res_wait);
      wait_failed++;
      fflush(stdout);
      break;
    }

    if (immr) {
      VkMappedMemoryRange range = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
      range.memory = mem; range.offset = 0; range.size = VK_WHOLE_SIZE;
      immr(dev, 1, &range);
    }

    const char *verdict;
    if (host[1] == INPUT + 1 && host[2] == MARKER) {
      verdict = "correct";
      ok++;
    } else if (host[1] == 0 && host[2] == 0) {
      /* No GPU-written value is visible.  The dispatch may never have run,
       * or both writes may have been lost on their way to the host.  This
       * probe has no independent execution signal, so it cannot distinguish
       * those causes and must not call it a missing dispatch. */
      verdict = "AMBIGUOUS (dispatch may not have run, or D2H visibility failed)";
      ambiguous++;
    } else if (host[1] == INPUT + 1) {
      /* The shader ran (it consumed the input) but the marker it wrote is not
       * visible to the host: a device-to-host visibility failure, not a
       * missing dispatch. */
      verdict = "DEVICE->HOST broken (shader ran, marker not visible)";
      dev_to_host++;
    } else if (host[2] == MARKER) {
      /* The marker proves that the shader ran, but it read the wrong input. */
      verdict = "HOST->DEVICE broken (GPU read the wrong input)";
      host_to_dev++;
    } else {
      verdict = "AMBIGUOUS (unexpected visible values)";
      ambiguous++;
    }
    printf("  iter %2d: submit=0x%x wait=0x%x v[0]=%08x v[1]=%08x v[2]=%08x -> %s\n",
           it, res_qs, res_wait, host[0], host[1], host[2], verdict);
    fflush(stdout);
  }
  printf("\ncorrect=%d ambiguous=%d host_to_dev_broken=%d dev_to_host_broken=%d"
         " submit_failed=%d wait_failed=%d reset_failed=%d\n",
         ok, ambiguous, host_to_dev, dev_to_host, submit_failed, wait_failed,
         reset_failed);
  if (ok != iters || submit_failed || wait_failed || reset_failed) {
    printf("PROBE FAILED\n");
    return 1;
  }
  printf("DONE\n");
  return 0;
}
