// SPDX-License-Identifier: MIT
// Minimal one-queue Vulkan timeline baseline; not a hardware waiter count.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <time.h>
#include <vector>
#include <vulkan/vulkan.h>
#define VK(x)                                                                  \
  do {                                                                         \
    VkResult status_ = (x);                                                    \
    if (status_ != VK_SUCCESS)                                                 \
      throw std::runtime_error(std::string(#x) + ": " +                        \
                               std::to_string(status_));                       \
  } while (0)
using Clock = std::chrono::steady_clock;
static double ns(Clock::duration d) {
  return std::chrono::duration<double, std::nano>(d).count();
}
static long long cpu_ns() {
  timespec t{};
  if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t))
    throw std::runtime_error("CPU clock");
  return 1000000000LL * t.tv_sec + t.tv_nsec;
}
static int parse(const char *s, int lo, int hi) {
  char *end = nullptr;
  long n = strtol(s, &end, 10);
  if (!*s || *end || n < lo || n > hi)
    throw std::runtime_error("invalid numeric argument");
  return int(n);
}
int main(int argc, char **argv) try {
  if (argc != 5)
    throw std::runtime_error(
        "usage: vulkan_wait timeline 1|8|64|512 idle|sparse|dense samples");
  int n = parse(argv[2], 1, 512), rounds = parse(argv[4], 1, 10000);
  std::string mode = argv[1], pattern = argv[3];
  if (mode != "timeline" || (n != 1 && n != 8 && n != 64 && n != 512) ||
      (pattern != "idle" && pattern != "sparse" && pattern != "dense"))
    throw std::runtime_error("invalid case");
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  ai.pApplicationName = "ADDS timeline baseline";
  ai.apiVersion = VK_API_VERSION_1_2;
  VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ii.pApplicationInfo = &ai;
  VkInstance inst;
  VK(vkCreateInstance(&ii, nullptr, &inst));
  uint32_t count = 0;
  VK(vkEnumeratePhysicalDevices(inst, &count, nullptr));
  if (count != 1)
    throw std::runtime_error(
        "exactly one visible Vulkan device required; use an explicit ICD");
  std::vector<VkPhysicalDevice> devices(count);
  VK(vkEnumeratePhysicalDevices(inst, &count, devices.data()));
  auto physical = devices[0];
  VkPhysicalDeviceProperties prop{};
  vkGetPhysicalDeviceProperties(physical, &prop);
  if (prop.apiVersion < VK_API_VERSION_1_2)
    throw std::runtime_error("Vulkan 1.2 required");
  uint32_t extension_count = 0;
  VK(vkEnumerateDeviceExtensionProperties(physical, nullptr, &extension_count,
                                          nullptr));
  std::vector<VkExtensionProperties> extensions(extension_count);
  VK(vkEnumerateDeviceExtensionProperties(physical, nullptr, &extension_count,
                                          extensions.data()));
  bool has_pci = false;
  for (const auto &ext : extensions)
    if (std::string(ext.extensionName) == VK_EXT_PCI_BUS_INFO_EXTENSION_NAME)
      has_pci = true;
  if (!has_pci)
    throw std::runtime_error(
        "VK_EXT_pci_bus_info required for physical device attribution");
  VkPhysicalDevicePCIBusInfoPropertiesEXT pci{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
  VkPhysicalDeviceProperties2 props2{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  props2.pNext = &pci;
  vkGetPhysicalDeviceProperties2(physical, &props2);
  fprintf(stderr, "pci_bdf=%04x:%02x:%02x.%x\n", pci.pciDomain, pci.pciBus,
          pci.pciDevice, pci.pciFunction);
  VkPhysicalDeviceTimelineSemaphoreFeatures timeline{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
  VkPhysicalDeviceFeatures2 features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  features.pNext = &timeline;
  vkGetPhysicalDeviceFeatures2(physical, &features);
  if (!timeline.timelineSemaphore)
    throw std::runtime_error("timeline semaphore unsupported");
  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(physical, &nq, nullptr);
  std::vector<VkQueueFamilyProperties> queues(nq);
  vkGetPhysicalDeviceQueueFamilyProperties(physical, &nq, queues.data());
  uint32_t family = UINT32_MAX;
  for (uint32_t i = 0; i < nq; ++i)
    if ((queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
        queues[i].timestampValidBits) {
      family = i;
      break;
    }
  if (family == UINT32_MAX)
    throw std::runtime_error("no timestamp-capable compute queue");
  float priority = 1;
  VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qi.queueFamilyIndex = family;
  qi.queueCount = 1;
  qi.pQueuePriorities = &priority;
  VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  di.pNext = &timeline;
  di.queueCreateInfoCount = 1;
  di.pQueueCreateInfos = &qi;
  VkDevice dev;
  VK(vkCreateDevice(physical, &di, nullptr, &dev));
  VkQueue queue;
  vkGetDeviceQueue(dev, family, 0, &queue);
  fprintf(stderr,
          "device=%s vendor=%04x device_id=%04x driver=%u timestamp_bits=%u "
          "period_ns=%g\n",
          prop.deviceName, prop.vendorID, prop.deviceID, prop.driverVersion,
          queues[family].timestampValidBits, prop.limits.timestampPeriod);
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = (n + 2) * sizeof(uint32_t);
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VkBuffer buffer;
  VK(vkCreateBuffer(dev, &bi, nullptr, &buffer));
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(dev, buffer, &mr);
  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(physical, &mp);
  uint32_t mt = UINT32_MAX;
  for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
    if ((mr.memoryTypeBits & (1u << i)) &&
        (mp.memoryTypes[i].propertyFlags &
         (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
      mt = i;
      break;
    }
  if (mt == UINT32_MAX)
    throw std::runtime_error("host coherent storage memory unsupported");
  VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mi.allocationSize = mr.size;
  mi.memoryTypeIndex = mt;
  VkDeviceMemory memory;
  VK(vkAllocateMemory(dev, &mi, nullptr, &memory));
  VK(vkBindBufferMemory(dev, buffer, memory, 0));
  void *ptr;
  VK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, &ptr));
  auto data = static_cast<uint32_t *>(ptr);
  VkDescriptorSetLayoutBinding binding{};
  binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  binding.descriptorCount = 1;
  binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  VkDescriptorSetLayoutCreateInfo li{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount = 1;
  li.pBindings = &binding;
  VkDescriptorSetLayout layout;
  VK(vkCreateDescriptorSetLayout(dev, &li, nullptr, &layout));
  VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
  VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pli.setLayoutCount = 1;
  pli.pSetLayouts = &layout;
  pli.pushConstantRangeCount = 1;
  pli.pPushConstantRanges = &range;
  VkPipelineLayout pl;
  VK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
  std::ifstream f("dependency.spv", std::ios::binary | std::ios::ate);
  if (!f)
    throw std::runtime_error("missing dependency.spv");
  auto bytes = f.tellg();
  if (bytes <= 0 || bytes % 4)
    throw std::runtime_error("bad SPIR-V");
  std::vector<uint32_t> code(size_t(bytes) / 4);
  f.seekg(0);
  if (!f.read(reinterpret_cast<char *>(code.data()), bytes))
    throw std::runtime_error("SPIR-V read");
  VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  si.codeSize = code.size() * 4;
  si.pCode = code.data();
  VkShaderModule shader;
  VK(vkCreateShaderModule(dev, &si, nullptr, &shader));
  VkComputePipelineCreateInfo ci{
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.layout = pl;
  ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  ci.stage.module = shader;
  ci.stage.pName = "main";
  VkPipeline pipeline;
  VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline));
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
  VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pi.maxSets = 1;
  pi.poolSizeCount = 1;
  pi.pPoolSizes = &ps;
  VkDescriptorPool pool;
  VK(vkCreateDescriptorPool(dev, &pi, nullptr, &pool));
  VkDescriptorSetAllocateInfo da{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = pool;
  da.descriptorSetCount = 1;
  da.pSetLayouts = &layout;
  VkDescriptorSet set;
  VK(vkAllocateDescriptorSets(dev, &da, &set));
  VkDescriptorBufferInfo db{buffer, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  write.dstSet = set;
  write.descriptorCount = 1;
  write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  write.pBufferInfo = &db;
  vkUpdateDescriptorSets(dev, 1, &write, 0, nullptr);
  VkSemaphoreTypeCreateInfo st{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  st.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  sci.pNext = &st;
  VkSemaphore sem;
  VK(vkCreateSemaphore(dev, &sci, nullptr, &sem));
  VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence;
  VK(vkCreateFence(dev, &fi, nullptr, &fence));
  VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qpi.queryCount = n + 1;
  VkQueryPool query;
  VK(vkCreateQueryPool(dev, &qpi, nullptr, &query));
  VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cp.queueFamilyIndex = family;
  VkCommandPool commands;
  VK(vkCreateCommandPool(dev, &cp, nullptr, &commands));
  std::vector<VkCommandBuffer> cb(n + 2);
  VkCommandBufferAllocateInfo ca{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ca.commandPool = commands;
  ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ca.commandBufferCount = cb.size();
  VK(vkAllocateCommandBuffers(dev, &ca, cb.data()));
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  VK(vkBeginCommandBuffer(cb[n + 1], &begin));
  vkCmdResetQueryPool(cb[n + 1], query, 0, n + 1);
  VK(vkEndCommandBuffer(cb[n + 1]));
  for (int i = 0; i <= n; ++i) {
    VK(vkBeginCommandBuffer(cb[i], &begin));
    vkCmdBindPipeline(cb[i], VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cb[i], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1,
                            &set, 0, nullptr);
    uint32_t args[] = {uint32_t(i ? i - 1 : 0), uint32_t(i == 0)};
    vkCmdPushConstants(cb[i], pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args),
                       args);
    vkCmdDispatch(cb[i], 1, 1, 1);
    vkCmdWriteTimestamp(cb[i], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query, i);
    if (i) {
      VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
      vkCmdPipelineBarrier(cb[i], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0,
                           nullptr, 0, nullptr);
    }
    VK(vkEndCommandBuffer(cb[i]));
  }
  printf("sample,waiter,host_batch_ns,process_cpu_ns,voluntary_context_"
         "switches,producer_end_to_consumer_end_ns,correct\n");
  std::vector<uint64_t> timestamps(n + 1);
  uint32_t bits = queues[family].timestampValidBits;
  uint64_t mask = bits >= 64 ? UINT64_MAX : ((uint64_t(1) << bits) - 1);
  for (int r = -1; r < rounds; ++r) {
    uint32_t value = 0x9e3779b9u ^ uint32_t(r + 2);
    data[0] = value;
    std::fill(data + 1, data + n + 2, 0);
    VkSubmitInfo reset{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    reset.commandBufferCount = 1;
    reset.pCommandBuffers = &cb[n + 1];
    VK(vkQueueSubmit(queue, 1, &reset, fence));
    VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 10000000000ULL));
    VK(vkResetFences(dev, 1, &fence));
    // Complete all benchmark setup work before the quiet interval.
    if (pattern == "idle")
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if (pattern == "sparse")
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    uint64_t v = uint64_t(r + 2);
    VkTimelineSemaphoreSubmitInfo ts{
        VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ts.signalSemaphoreValueCount = 1;
    ts.pSignalSemaphoreValues = &v;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.pNext = &ts;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cb[0];
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &sem;
    rusage a{}, b{};
    if (getrusage(RUSAGE_SELF, &a))
      throw std::runtime_error("rusage");
    auto start = Clock::now();
    auto cpu = cpu_ns();
    VK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
    ts.signalSemaphoreValueCount = 0;
    ts.pSignalSemaphoreValues = nullptr;
    ts.waitSemaphoreValueCount = 1;
    ts.pWaitSemaphoreValues = &v;
    submit.signalSemaphoreCount = 0;
    submit.pSignalSemaphores = nullptr;
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &sem;
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    submit.pWaitDstStageMask = &stage;
    for (int i = 1; i <= n; ++i) {
      submit.pCommandBuffers = &cb[i];
      VK(vkQueueSubmit(queue, 1, &submit, i == n ? fence : VK_NULL_HANDLE));
    }
    VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 10000000000ULL));
    auto end = Clock::now();
    auto used = cpu_ns() - cpu;
    if (getrusage(RUSAGE_SELF, &b))
      throw std::runtime_error("rusage");
    VK(vkGetQueryPoolResults(
        dev, query, 0, n + 1, timestamps.size() * 8, timestamps.data(), 8,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    for (int i = 0; i < n; ++i) {
      if (data[i + 2] != value)
        throw std::runtime_error("incorrect consumer output");
      double dt = double((timestamps[i + 1] - timestamps[0]) & mask) *
                  prop.limits.timestampPeriod;
      if (r >= 0)
        printf("%d,%d,%.0f,%lld,%ld,%.3f,1\n", r, i, ns(end - start), used,
               b.ru_nvcsw - a.ru_nvcsw, dt);
    }
    if (fflush(stdout) == EOF)
      throw std::runtime_error("CSV flush failed");
    VK(vkResetFences(dev, 1, &fence));
  }
  VK(vkDeviceWaitIdle(dev));
  vkDestroyCommandPool(dev, commands, nullptr);
  vkDestroyQueryPool(dev, query, nullptr);
  vkDestroyFence(dev, fence, nullptr);
  vkDestroySemaphore(dev, sem, nullptr);
  vkDestroyDescriptorPool(dev, pool, nullptr);
  vkDestroyPipeline(dev, pipeline, nullptr);
  vkDestroyShaderModule(dev, shader, nullptr);
  vkDestroyPipelineLayout(dev, pl, nullptr);
  vkDestroyDescriptorSetLayout(dev, layout, nullptr);
  vkUnmapMemory(dev, memory);
  vkDestroyBuffer(dev, buffer, nullptr);
  vkFreeMemory(dev, memory, nullptr);
  vkDestroyDevice(dev, nullptr);
  vkDestroyInstance(inst, nullptr);
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
