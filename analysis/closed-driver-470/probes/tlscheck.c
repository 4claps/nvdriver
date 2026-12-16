/* Report exactly which timeline-semaphore entry points each ICD exposes. */
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
static PFN_vkGetInstanceProcAddr gipa;
static PFN_vkGetDeviceProcAddr gdpa;
int main(void){
  void *h=dlopen("libvulkan.so.1",RTLD_NOW|RTLD_LOCAL);
  gipa=(PFN_vkGetInstanceProcAddr)dlsym(h,"vkGetInstanceProcAddr");
  gdpa=(PFN_vkGetDeviceProcAddr)dlsym(h,"vkGetDeviceProcAddr");
  PFN_vkCreateInstance ci=(PFN_vkCreateInstance)gipa((VkInstance)0,"vkCreateInstance");
  VkInstanceCreateInfo ici={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; VkInstance inst;
  ci(&ici,(const VkAllocationCallbacks*)0,&inst);
  PFN_vkEnumeratePhysicalDevices epd=(PFN_vkEnumeratePhysicalDevices)gipa(inst,"vkEnumeratePhysicalDevices");
  PFN_vkGetPhysicalDeviceProperties gpdp=(PFN_vkGetPhysicalDeviceProperties)gipa(inst,"vkGetPhysicalDeviceProperties");
  PFN_vkCreateDevice cd=(PFN_vkCreateDevice)gipa(inst,"vkCreateDevice");
  uint32_t n=0;epd(inst,&n,0);VkPhysicalDevice*d=calloc(n,sizeof*d);epd(inst,&n,d);
  VkPhysicalDevice tgt=0;
  for(uint32_t i=0;i<n;i++){VkPhysicalDeviceProperties p;gpdp(d[i],&p);
    printf("[%u] %s\n",i,p.deviceName);
    if(p.vendorID==0x1002&&p.deviceID==0x1313)tgt=d[i];}
  float pr=1;VkDeviceQueueCreateInfo qci={VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex=0;qci.queueCount=1;qci.pQueuePriorities=&pr;
  VkDeviceCreateInfo dci={VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};dci.queueCreateInfoCount=1;dci.pQueueCreateInfos=&qci;
  VkDevice dev;cd(tgt,&dci,(const VkAllocationCallbacks*)0,&dev);
  const char* fns[]={"vkCreateSemaphore","vkGetSemaphoreCounterValue","vkSignalSemaphore","vkWaitSemaphores","vkGetSemaphoreCounterValueKHR"};
  for(unsigned i=0;i<sizeof fns/sizeof*fns;i++){
    void *p=(void*)gdpa(dev,fns[i]);
    printf("  %-32s -> %s\n",fns[i],p?"present":"MISSING");
  }
  return 0;
}
