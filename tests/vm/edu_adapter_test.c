// SPDX-License-Identifier: MIT
/* Guest-only exercise of production Linux adapters, not an NVIDIA HAL. */
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/completion.h>
#include <linux/delay.h>
#include <linux/jiffies.h>
#include <linux/iommu.h>
#include <linux/mm.h>
#include <linux/mman.h>
#include <linux/uaccess.h>
#include <linux/slab.h>
#include <linux/mm.h>
#include <linux/kthread.h>
#include <linux/fs.h>
#include <linux/file.h>
#include <linux/fdtable.h>
#include <linux/interrupt.h>
#include "rmapi_node.h"
#include "pci_adapter.h"
#include "dma_adapter.h"
#include "irq_adapter.h"
#include "thread_adapter.h"
#include "gpu_owner.h"
#include "event_work_adapter.h"
#include "system_memory_bridge.h"
#include "rom_fw_test.h"
#include "fault_word_test.h"
#include "uvm_node.h"
#include <linux/version.h>
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 12, 0)
#include <linux/unaligned.h>
#else
#include <asm/unaligned.h>
#endif
void nv_rs_uvm_unmap_gpu_dev(struct device *dev) { (void)dev; }
void *nv_rs_uvm_kvzalloc(size_t size);
void nv_rs_uvm_kvfree(void *ptr);
void nv_rs_uvm_cond_resched(void);
void *nv_rs_uvm_kvzalloc(size_t size) { return kvzalloc(size, GFP_KERNEL); }
void nv_rs_uvm_kvfree(void *ptr) { kvfree(ptr); }
void nv_rs_uvm_cond_resched(void) { cond_resched(); }
extern size_t vm_rust_backing_size(void);
extern size_t vm_rust_backing_align(void);
extern int vm_rust_backing(struct nv_rs_pci *, void *, size_t);
extern size_t vm_gpu_lease_size(void);
extern int vm_gpu_lease_acquire(void *, void *);
extern bool vm_gpu_lease_ready(void *);
extern void vm_gpu_lease_drop(void *);
extern size_t vm_gpu_registers_size(void);
extern int vm_gpu_registers_acquire(void *,void *);
extern int vm_gpu_registers_read(void *,u32,u32 *);
extern int vm_gpu_registers_write(void *,u32,u32);
extern void vm_gpu_registers_drop(void *);
extern size_t vm_gpu_locked_size(void);
extern int vm_gpu_locked_acquire(void *,void *);
extern int vm_cold_msi_config(void *,u32);
extern int vm_gpu_locked_read(void *,u32,u32 *);
extern int vm_gpu_locked_write(void *,u32,u32);
extern void vm_gpu_locked_drop(void *);
extern int vm_gpu_waited_acquire(void *);
extern int vm_host_services(void);
extern int vm_thread_state(void);
extern int vm_rom_cpu_test(void);
extern int vm_nano_timer(void *);
extern int vm_os_event(void *);
extern int vm_device_software(void *, struct nv_rs_pci *);
extern int vm_first_open_cpu_state(void *);
int vm_pci_power_usage(struct nv_rs_pci *pci)
{
#ifdef CONFIG_PM
    return atomic_read(&nv_rs_pci_device(pci)->power.usage_count);
#else
    return 0;
#endif
}
extern int vm_software_manager_init(void);
extern int vm_software_manager_shutdown(void);
extern size_t vm_nano_size(void);
extern int vm_nano_hold(void *,void *);
extern int vm_nano_removed(void *);
extern int vm_gpu_registry_probe(void *,struct nv_rs_gpu_key *,u32,u32,u32,u32,u64,u64);
extern int vm_gpu_registry_removed(const struct nv_rs_gpu_key *);
int vm_nano_call_irqoff(void *timer,int (*call)(void *))
{
 unsigned long flags;int result;
 local_irq_save(flags);result=call(timer);local_irq_restore(flags);
 return result;
}
extern int vm_host_irq_services(void);
extern void vm_gpu_fail_closes(unsigned int);
struct test_device {struct nv_rs_pci *pci;struct completion interrupt;bool producer_enabled;bool irq_thread_context_valid;};
extern int vm_native_memory(void *,struct nv_rs_pci *);
static unsigned int native_memory_checks,os_event_checks,device_software_checks;
static unsigned int checks;
static unsigned int gpu_cleanup_retries;
static unsigned int gpu_register_checks;
static unsigned int gpu_operation_checks;
static unsigned int dma_poll_reads;
static unsigned int host_os_checks,host_irq_checks,thread_state_checks,nano_timer_checks,rom_cpu_checks,gpu_registry_checks,gpu_registry_cleanup_retries;
static bool passed;
static unsigned int irq_allowed = NV_RS_IRQ_MSI;
module_param(irq_allowed, uint, 0400);
#define CHECK(x) do { if (!(x)) panic("NV_RS_VM_FAIL line %d",__LINE__); checks++; } while(0)
#define REGISTER_CHECK(x) do { CHECK(x); gpu_register_checks++; } while(0)
#define OPERATION_CHECK(x) do { CHECK(x); gpu_operation_checks++; } while(0)
struct removal_work {struct nv_rs_gpu_owner *owner;struct completion done;};
struct acquisition_work {void *state;struct completion done;int result;};
static int acquire_owner_thread(void *opaque)
{
 struct acquisition_work *work=opaque;
 work->result=vm_gpu_waited_acquire(work->state);
 complete(&work->done);
 return 0;
}
static int remove_owner_thread(void *opaque)
{
 struct removal_work *work=opaque;
 nv_rs_gpu_owner_remove(work->owner);
 complete(&work->done);
 return 0;
}
static int open_fixture_node(const char *name)
{
 struct file *file=filp_open(name,O_RDONLY,0);
 if (IS_ERR(file)) return PTR_ERR(file);
 filp_close(file,NULL);
 return 0;
}
int vm_verify_open_irq(struct nv_rs_pci *pci, u32 mode)
{
 struct pci_dev *pdev=to_pci_dev(nv_rs_pci_device(pci));
 if (mode!=irq_allowed || !irq_has_action(pdev->irq)) return -EIO;
 if (pdev->msi_enabled!=(mode==NV_RS_IRQ_MSI)) return -EIO;
 return 0;
}
static void gpu_lifetime(struct nv_rs_pci *pci)
{
 struct nv_rs_gpu_owner *owner;void *state,*lease,*sysmem,*registers,*locked,*rejected,*nano;unsigned int retry_before;u32 value;int nano_result;
 struct removal_work removal;struct task_struct *remover;unsigned long deadline,flags;int error;
 struct acquisition_work acquisition;struct task_struct *acquirer;
 struct nv_rs_gpu_owner *duplicate=NULL;struct nv_rs_gpu_key registry_key;int registry_result;unsigned int probe_retry_before;
 u32 initialized=0,request[12]={1,2,3,0x3e};u8 params[128]={0};
 char node[64];
 struct pci_dev *pdev=to_pci_dev(nv_rs_pci_device(pci));
 bool line_action;
 unsigned int irq_before;
 struct nv_rs_sysmem_config config={1,2,3,32,4096,U64_MAX,4096,4096,0,0,0,0};
 /* Synthetic identity tests Rust lifetime policy on EDU, not NVIDIA support.
  * This preparation does not issue GPU register writes or publish readiness. */
 struct nv_rs_probe_info info={0x10de,0x1db5,0x10de,0,0x140000a1,0,0x14000000};
 CHECK(!nv_rs_gpu_owner_queue_init());
 CHECK(nv_rs_pci_get(pci));
 CHECK(!nv_rs_gpu_owner_create(pci,&info,&owner));
 CHECK(nv_rs_gpu_owner_pending()==1);
 state=nv_rs_gpu_owner_state(owner);
 CHECK(vm_gpu_lease_size()>0&&vm_gpu_lease_size()<1024);
 lease=kzalloc(vm_gpu_lease_size(),GFP_KERNEL);CHECK(lease!=NULL);
 CHECK(!vm_gpu_lease_acquire(state,lease));CHECK(!vm_gpu_lease_ready(lease));
 {
 struct pci_dev *pdev=to_pci_dev(nv_rs_pci_device(pci));
 registry_result=vm_gpu_registry_probe(lease,&registry_key,(u32)pci_domain_nr(pdev->bus),pdev->bus->number,PCI_SLOT(pdev->devfn),PCI_FUNC(pdev->devfn),pci_resource_start(pdev,0),pci_resource_len(pdev,0));CHECK(registry_result==14);gpu_registry_checks=registry_result;
 }
 native_memory_checks=vm_native_memory(lease,pci);CHECK(native_memory_checks==24);
 /* A failed duplicate probe must not consume the caller's existing PCI lease. */
 CHECK(nv_rs_pci_get(pci));
 probe_retry_before=nv_rs_gpu_owner_retries();vm_gpu_fail_closes(1);
 CHECK(nv_rs_gpu_owner_create(pci,&info,&duplicate)==-EEXIST);
 CHECK(duplicate==NULL);CHECK(nv_rs_gpu_owner_pending()==2);
 nv_rs_pci_put(pci); /* Failure returned our newly acquired caller reference. */
 deadline=jiffies+HZ;
 while(nv_rs_gpu_owner_pending()!=1 && time_before(jiffies,deadline))msleep(1);
 CHECK(nv_rs_gpu_owner_pending()==1);
 gpu_registry_cleanup_retries=nv_rs_gpu_owner_retries()-probe_retry_before;
 nano_result=vm_nano_timer(lease);CHECK(nano_result==23);nano_timer_checks=nano_result;
 os_event_checks=vm_os_event(lease);CHECK(os_event_checks==32);
 CHECK(vm_first_open_cpu_state(lease)==0);
 CHECK(!nv_rs_gpu_owner_register_open(owner));
 snprintf(node,sizeof(node),"/dev/nvidia-rs-%s",dev_name(nv_rs_pci_device(pci)));
 error=vm_pci_power_usage(pci);
 irq_before=pdev->irq;
 line_action=irq_has_action(irq_before);
 CHECK(open_fixture_node(node)==-EOPNOTSUPP);
 CHECK(!pdev->msi_enabled && !pdev->msix_enabled && pdev->irq==irq_before &&
       irq_has_action(irq_before)==line_action);
 CHECK(vm_pci_power_usage(pci)==error);
 CHECK(vm_first_open_cpu_state(lease)==1);
 CHECK(open_fixture_node(node)==-EOPNOTSUPP);
 CHECK(!pdev->msi_enabled && !pdev->msix_enabled && pdev->irq==irq_before &&
       irq_has_action(irq_before)==line_action);
 CHECK(vm_pci_power_usage(pci)==error);
 device_software_checks=vm_device_software(lease,pci);CHECK(device_software_checks==16);
 CHECK(vm_nano_size()>0 && vm_nano_size()<1024);
 nano=kzalloc(vm_nano_size(),GFP_KERNEL);CHECK(nano!=NULL);
 CHECK(!vm_nano_hold(lease,nano));
 REGISTER_CHECK(vm_gpu_registers_size()>0&&vm_gpu_registers_size()<1024);
 registers=kzalloc(vm_gpu_registers_size(),GFP_KERNEL);REGISTER_CHECK(registers!=NULL);
 REGISTER_CHECK(!vm_gpu_registers_acquire(lease,registers));
 /* Only EDU's documented value-inversion test register, never NVIDIA MMIO. */
 REGISTER_CHECK(!vm_gpu_registers_write(registers,4,0x01020304));
 REGISTER_CHECK(!vm_gpu_registers_read(registers,4,&value));REGISTER_CHECK(value==~0x01020304U);
 OPERATION_CHECK(vm_gpu_locked_size()>0&&vm_gpu_locked_size()<1024);
 locked=kzalloc(vm_gpu_locked_size(),GFP_KERNEL);OPERATION_CHECK(locked!=NULL);
 rejected=kzalloc(vm_gpu_locked_size(),GFP_KERNEL);OPERATION_CHECK(rejected!=NULL);
 OPERATION_CHECK(!vm_gpu_locked_acquire(lease,locked));
 CHECK(!vm_cold_msi_config(locked,irq_allowed==NV_RS_IRQ_MSI));
 OPERATION_CHECK(!vm_gpu_locked_write(locked,4,0x11223344));
 OPERATION_CHECK(!vm_gpu_locked_read(locked,4,&value));OPERATION_CHECK(value==~0x11223344U);
 local_irq_save(flags);error=vm_gpu_locked_acquire(lease,rejected);local_irq_restore(flags);
 OPERATION_CHECK(error==-EWOULDBLOCK);
 CHECK(nv_rs_gpu_close(state)==-EBUSY);
 CHECK(nv_rs_sysmem_state_size()>0&&nv_rs_sysmem_state_size()<65536);
 sysmem=kzalloc(nv_rs_sysmem_state_size(),GFP_KERNEL);CHECK(sysmem!=NULL);
 CHECK(IS_ALIGNED((unsigned long)sysmem,nv_rs_sysmem_state_align()));
 CHECK(!nv_rs_sysmem_prepare(pci,state,&config,sysmem,&initialized));CHECK(initialized==1);
 /* NVOS64: params pointer16, rights pointer24, paramsSize32, status40. */
 put_unaligned_le64((u64)params,&request[4]);request[8]=128;
 CHECK(nv_rs_sysmem_allocate(sysmem,request,48,params,128)==0x40);CHECK(request[10]==0x40);
 acquisition.state=state;acquisition.result=999;init_completion(&acquisition.done);
 acquirer=kthread_create(acquire_owner_thread,&acquisition,"nv_rs_acquire_test");OPERATION_CHECK(!IS_ERR(acquirer));
 get_task_struct(acquirer);wake_up_process(acquirer);
 deadline=jiffies+HZ;
 while(nv_rs_gpu_owner_waiters(owner)!=1&&time_before(jiffies,deadline))msleep(1);
 OPERATION_CHECK(nv_rs_gpu_owner_waiters(owner)==1);
 OPERATION_CHECK(!completion_done(&acquisition.done));
 removal.owner=owner;init_completion(&removal.done);
 remover=kthread_create(remove_owner_thread,&removal,"nv_rs_remove_test");OPERATION_CHECK(!IS_ERR(remover));
 get_task_struct(remover);wake_up_process(remover);
 deadline=jiffies+HZ;
 while(nv_rs_gpu_owner_waiters(owner)!=2&&time_before(jiffies,deadline))msleep(1);
 OPERATION_CHECK(nv_rs_gpu_owner_waiters(owner)==2);
 OPERATION_CHECK(!completion_done(&removal.done));
 OPERATION_CHECK(vm_gpu_locked_acquire(lease,rejected)==-ENODEV);
 OPERATION_CHECK(vm_gpu_locked_read(locked,4,&value)==-ENODEV);
 REGISTER_CHECK(vm_gpu_registers_read(registers,4,&value)==-ENODEV);
 REGISTER_CHECK(vm_gpu_registers_write(registers,4,0)==-ENODEV);
 /* Prove the Rust removed gate, before C PCI removal has blocked access. */
 REGISTER_CHECK(!nv_rs_pci_read32(pci,0,&value));
 vm_gpu_locked_drop(locked);kfree(locked);kfree(rejected);
 OPERATION_CHECK(wait_for_completion_timeout(&removal.done,HZ)!=0);
 OPERATION_CHECK(!kthread_stop(remover));put_task_struct(remover);
 OPERATION_CHECK(wait_for_completion_timeout(&acquisition.done,HZ)!=0);
 OPERATION_CHECK(acquisition.result==-ENODEV);
 OPERATION_CHECK(!kthread_stop(acquirer));put_task_struct(acquirer);
 OPERATION_CHECK(nv_rs_pci_read32(pci,0,&value)==-ENODEV);
 registry_result=vm_gpu_registry_removed(&registry_key);CHECK(registry_result==2);gpu_registry_checks+=registry_result;
 CHECK(open_fixture_node(node)==-ENOENT);
 CHECK(nv_rs_gpu_owner_pending()==1);CHECK(!vm_gpu_lease_ready(lease));
 CHECK(nv_rs_gpu_close(state)==-EBUSY);
 CHECK(nv_rs_sysmem_allocate(sysmem,request,48,params,128)==0x40);
 CHECK(!nv_rs_sysmem_close(sysmem));kfree(sysmem);
 retry_before=nv_rs_gpu_owner_retries();vm_gpu_fail_closes(1);
 vm_gpu_lease_drop(lease);kfree(lease); /* Register owner still retains state. */
 REGISTER_CHECK(nv_rs_gpu_owner_pending()==1);
 REGISTER_CHECK(nv_rs_gpu_owner_retries()==retry_before);
 vm_gpu_registers_drop(registers);kfree(registers); /* Nano owner still pins GPU storage. */
 CHECK(nv_rs_gpu_owner_pending()==1);
 CHECK(nv_rs_gpu_owner_retries()==retry_before);
 nano_result=vm_nano_removed(nano);CHECK(nano_result==6);nano_timer_checks+=nano_result;kfree(nano);
 CHECK(nv_rs_gpu_owner_retries()>retry_before);
 /* Deliberately destroy without polling the pending retry first. Shutdown
  * must wait for delayed-timer owners and then join their finishing worker. */
 nv_rs_gpu_owner_queue_destroy();
 CHECK(nv_rs_gpu_owner_pending()==0);
 gpu_cleanup_retries=nv_rs_gpu_owner_retries()-retry_before;
}
static int mask(void *opaque)
{
 struct test_device *t=opaque;u32 busy,pending;int e;
 e=nv_rs_pci_read32(t->pci,0x98,&busy);if(e)return e;
 if(busy&1)return -EBUSY; /* All EDU producers belong to this test thread. */
 WRITE_ONCE(t->producer_enabled,false);
 e=nv_rs_pci_read32(t->pci,0x24,&pending);if(e)return e;
 return nv_rs_pci_write32(t->pci,0x64,pending);
}
static int unmask(void *opaque){struct test_device *t=opaque;WRITE_ONCE(t->producer_enabled,true);return 0;}
static unsigned int top(void *opaque,unsigned int vector)
{
 struct test_device*t=opaque;u32 pending;struct nv_rs_thread_context context;
 if(vector||nv_rs_pci_read32_irq(t->pci,0x24,&pending)||!pending)return NV_RS_IRQ_NONE;
 if(nv_rs_pci_write32_irq(t->pci,0x64,pending))return NV_RS_IRQ_NONE;
 WRITE_ONCE(t->irq_thread_context_valid,
     !nv_rs_thread_current(&context) && context.thread_id==0 && context.in_interrupt==1);
 if(vm_host_irq_services()!=4)panic("NV_RS_VM_FAIL host OS IRQ services");
 host_irq_checks+=4;
 complete(&t->interrupt);return NV_RS_IRQ_HANDLED;
}
static void thread(void *opaque,unsigned int vector){(void)opaque;(void)vector;}
static void transfer(struct test_device*t,u64 source,u64 destination,u32 bytes,u32 command)
{
 unsigned long deadline=jiffies+3*HZ;u32 busy;int error;
 CHECK(READ_ONCE(t->producer_enabled));reinit_completion(&t->interrupt);
 CHECK(!nv_rs_pci_write32(t->pci,0x80,(u32)source));CHECK(!nv_rs_pci_write32(t->pci,0x84,(u32)(source>>32)));
 CHECK(!nv_rs_pci_write32(t->pci,0x88,(u32)destination));CHECK(!nv_rs_pci_write32(t->pci,0x8c,(u32)(destination>>32)));
 CHECK(!nv_rs_pci_write32(t->pci,0x90,bytes));CHECK(!nv_rs_pci_write32(t->pci,0x94,0));
 CHECK(!nv_rs_pci_write32(t->pci,0x98,command|4));
 /* Check every read, count the assertion once per transfer. Poll iterations
  * depend on scheduling and are separate evidence rather than test coverage. */
 do {error=nv_rs_pci_read32(t->pci,0x98,&busy);if(error)panic("NV_RS_VM_FAIL DMA status read");dma_poll_reads++;if(!(busy&1))break;msleep(5);}while(time_before(jiffies,deadline));
 CHECK(!error);
 CHECK(!(busy&1));CHECK(wait_for_completion_timeout(&t->interrupt,HZ)!=0);
}
static int probe(struct pci_dev*pdev,const struct pci_device_id*id)
{
 struct test_device t;struct nv_rs_dma_context*dma;struct nv_rs_dma_backing b;struct nv_rs_dma_mapping m;struct nv_rs_irq*irq;
 void *rust_storage; size_t rust_size; int rust_checks;
 struct nv_rs_vm_fw_result fw;struct nv_rs_vm_fw_pending fw_pending;
 struct nv_rs_vm_fault_words fault_words;
 struct nv_rs_irq_ops ops={mask,unmask,top,thread};u8 data[64],result[64];u32 value;unsigned int i,mode;bool translated;struct iommu_domain *domain;(void)id;
 memset(&t,0,sizeof(t));init_completion(&t.interrupt);CHECK(!nv_rs_pci_open(pdev,&t.pci));
 CHECK(!nv_rs_pci_read32(t.pci,0,&value));CHECK((value&0xff)==0xed);
 CHECK(!nv_rs_pci_write32(t.pci,4,0x12345678));CHECK(!nv_rs_pci_read32(t.pci,4,&value));CHECK(value==~0x12345678U);
 host_os_checks=vm_host_services();CHECK(host_os_checks==9);
 thread_state_checks=vm_thread_state();CHECK(thread_state_checks==12);
 rom_cpu_checks=vm_rom_cpu_test();CHECK(rom_cpu_checks==5);
 CHECK(!vm_rom_fw_test(t.pci,&fw));
 CHECK(!vm_fault_words_test(t.pci,&fault_words));
 rust_size=vm_rust_backing_size();CHECK(rust_size>0&&rust_size<65536);
 rust_storage=kzalloc(rust_size,GFP_KERNEL);CHECK(rust_storage!=NULL);
 CHECK(IS_ALIGNED((unsigned long)rust_storage,vm_rust_backing_align()));
 rust_checks=vm_rust_backing(t.pci,rust_storage,rust_size);CHECK(rust_checks>=35);kfree(rust_storage);
 CHECK(!nv_rs_dma_context_create(t.pci,32,&dma));CHECK(!nv_rs_dma_allocate(dma,4096,4096,&b));CHECK(!nv_rs_dma_map(dma,&b,&m));
 domain=iommu_get_domain_for_dev(&pdev->dev);translated=domain&&(domain->type==IOMMU_DOMAIN_DMA||domain->type==IOMMU_DOMAIN_DMA_FQ);
 CHECK(!nv_rs_pci_bus_master(t.pci,true));
 CHECK(!nv_rs_irq_prepare_cold_pci(t.pci, irq_allowed == NV_RS_IRQ_MSI, 0,
                                  irq_allowed == NV_RS_IRQ_MSI, irq_allowed == NV_RS_IRQ_INTX,
                                  &ops, &t, &irq));CHECK(nv_rs_irq_vectors(irq)==1);mode=nv_rs_irq_mode(irq);CHECK(mode==irq_allowed);CHECK(!nv_rs_irq_arm(irq));
 for(i=0;i<sizeof data;i++)data[i]=(u8)(i^0x5a);
 CHECK(!nv_rs_dma_write(dma,&b,0,data,sizeof data));CHECK(!nv_rs_dma_sync_device(dma,&b,&m,0,sizeof data));
 transfer(&t,m.address,0x40000,sizeof data,1);
 transfer(&t,0x40000,m.address+128,sizeof data,3);
 CHECK(!nv_rs_dma_sync_cpu(dma,&b,&m,128,sizeof result));CHECK(!nv_rs_dma_read(dma,&b,128,result,sizeof result));CHECK(!memcmp(data,result,sizeof data));
 CHECK(!nv_rs_irq_close(irq));CHECK(READ_ONCE(t.irq_thread_context_valid));CHECK(!nv_rs_pci_bus_master(t.pci,false));CHECK(!nv_rs_dma_unmap(dma,&b,&m));CHECK(!nv_rs_dma_release(dma,&b));CHECK(!nv_rs_dma_context_close(dma));
 CHECK(!vm_rom_fw_hold(t.pci,&fw_pending,&fw));
 gpu_lifetime(t.pci);
 CHECK(!vm_rom_fw_removed(&fw_pending,&fw));
 CHECK(!vm_fault_words_removed(&fault_words));
 CHECK(host_irq_checks>=8);
 nv_rs_pci_mark_removed(t.pci);nv_rs_pci_put(t.pci);passed=true;
 pr_info("NV_RS_VM_PASS {\"checks\":%u,\"rust_backing_checks\":%d,\"gpu_cleanup_retries\":%u,\"gpu_register_checks\":%u,\"gpu_operation_checks\":%u,\"dma_poll_reads\":%u,\"host_os_checks\":%u,\"host_irq_checks\":%u,\"thread_state_checks\":%u,\"nano_timer_checks\":%u,\"os_event_checks\":%u,\"device_software_checks\":%u,\"gpu_registry_checks\":%u,\"native_memory_checks\":%u,\"gpu_registry_cleanup_retries\":%u,\"rom_cpu_checks\":%u,\"fault_word_checks\":%u,\"rom_fw_checks\":%u,\"rom_fw_uc_pages\":%u,\"rom_fw_cached_pages\":%u,\"rom_fw_wb_pages\":%u,\"rom_fw_wb_retries\":%u,\"rom_fw_dma_bytes\":%llu,\"rom_fw_removed\":%u,\"dma_roundtrip_bytes\":64,\"irq_mode\":%u,\"iommu_dma_domain\":%s,\"gpu_parity\":false}\n",checks,rust_checks,gpu_cleanup_retries,gpu_register_checks,gpu_operation_checks,dma_poll_reads,host_os_checks,host_irq_checks,thread_state_checks,nano_timer_checks,os_event_checks,device_software_checks,gpu_registry_checks,native_memory_checks,gpu_registry_cleanup_retries,rom_cpu_checks,fault_words.checks,fw.checks,fw.uc_pages,fw.cached_pages,fw.wb_pages,fw.wb_retries,(unsigned long long)fw.dma_bytes,fw.removed,mode,translated?"true":"false");return 0;
}
static void remove_device(struct pci_dev*p){(void)p;}
static const struct pci_device_id ids[]={{PCI_DEVICE(0x1234,0x11e8)},{0}};
static struct pci_driver driver={.name="nvidia_rs",.id_table=ids,.probe=probe,.remove=remove_device};
/* RM API control node for the guest userspace test (tests/vm/rmapi_user_test.c): the EDU
 * function stands for the one GPU the driver has bound. Registered after the adapter tests
 * have passed and removed before the driver goes away. */
static struct pci_dev *rmapi_gpu;
/* Fixture register reader: the EDU function has no GPU registers. It answers the two words
 * the first open of the device node reads with the values the physical transcript of a V100
 * shows (Jtag 0x1373a0 = 0xa, display fuse 0x21c04 = 1) and counts the reads. */
static unsigned int rmapi_register_reads;
static int rmapi_read32(void *cookie,u64 offset,u32 *value)
{
 (void)cookie;rmapi_register_reads++;
 if(offset==0x1373a0){*value=0xa;return 0;}
 if(offset==0x21c04){*value=1;return 0;}
 /* PCE-LCE words of the copy engines as the transcript shows them: PCE 0..7 on LCE 2, 3, 4,
  * 4, 5, 5, 6, 7, PCE 8 unassigned, both graphics copy engines shared. */
 if(offset>=0x104040&&offset<=0x104060&&!(offset&3)){static const u32 lce[9]={2,3,4,4,5,5,6,7,0xf};*value=lce[(offset-0x104040)/4];return 0;}
 if(offset==0x104034){*value=0x40000004;return 0;}
 if(offset==0x104038){*value=0x40000005;return 0;}
 /* GV100 GPC/TPC floorsweeping registers (PTOP + FUSE) matching V100-SXM2-32GB. */
 if(offset==0x22430){*value=6;return 0;}
 if(offset==0x22434){*value=7;return 0;}
 if(offset==0x21c1c){*value=0;return 0;}
 if(offset>=0x21c38&&offset<=0x21c4c&&!(offset&3)){static const u32 opt[6]={0,0,0,1,0,1};*value=opt[(offset-0x21c38)/4];return 0;}
 if(offset==0x9a050c){*value=0x111;return 0;}
 if(offset>=0xa10000&&offset<=0xa38000&&!((offset-0xa10000)&0x7fff)){*value=0;return 0;}
 if(offset==0x20400){*value=30<<8;return 0;}
 /* GV100 FB/L2 geometry registers (FbGeometry::REGISTERS) matching V100-SXM2-32GB
  * (8 FBPs, 16 HBM2 FBPAs -> 4096-bit bus, 16 LTCs * 4 slices * 96 KiB = 6 MiB L2). */
 if(offset==0x22438){*value=8;return 0;}
 if(offset==0x2243c||offset==0x12006c){*value=16;return 0;}
 if(offset==0x21d38||offset==0x21c14||offset==0x21c00){*value=0;return 0;}
 if(offset==0x17e480){*value=4U<<28;return 0;}
 if(offset==0x14058c||offset==0x17e58c){*value=(4U<<16)|96U;return 0;}
 if(offset==0x9a0590){*value=7;return 0;}
 if(offset==0x10f590){*value=0xbadf0000U;return 0;}
 return -ERANGE;
}
/* System memory of the RM API (rmapi_node.c) DMA-mapped for the listed GPU: an allocation of more than one page is
 * mapped in one scatterlist, as the original does (nv_dma_map_scatterlist), so behind a translating IOMMU its pages
 * get one IOVA range, in order; without one each page's DMA address is its own physical address. An allocation that
 * is not cached (cache type 1 or 2) has an uncached (UC-) kernel mapping until it is freed (nv_set_memory_type). */
u32 nv_rs_rmapi_os_alloc_pages(u64 count,u64 page,bool contiguous,u32 cache,u64 *token);
void nv_rs_rmapi_os_free_pages(u64 token);
u32 nv_rs_rmapi_os_page_phys(u64 token,u64 page_index,u64 *phys);
u32 nv_rs_rmapi_os_page_dma(u32 gpu_id,u64 token,u64 page_index,u64 *dma_out);
u32 nv_rs_rmapi_os_kernel_write(u32 gpu_id,u64 token,u64 offset,const u8 *bytes,size_t length);
u32 nv_rs_rmapi_os_page_dma_batch(u32 gpu_id,u64 token,u64 start_page,u64 count,u64 *dmas_out);
/* The batch lookup runs first on a fresh allocation, so it makes the DMA map. It gives the layout the scalar check
 * below expects (one IOVA range under a translating domain, else the physical pages), and the scalar lookup then
 * reads the same addresses. A zero count and a range past the end are refused. */
static int rmapi_dma_batch_check(u32 gpu_id,bool translated,bool contiguous,u32 cache)
{
 u64 token=0,dma[16]={0},spare[2]={0},one=0,phys=0;unsigned int i;int e=0;
 if(nv_rs_rmapi_os_alloc_pages(16,PAGE_SIZE,contiguous,cache,&token))return -ENOMEM;
 if(nv_rs_rmapi_os_page_dma_batch(gpu_id,token,0,5,dma)||nv_rs_rmapi_os_page_dma_batch(gpu_id,token,5,11,dma+5))e=-EIO;
 if(!e&&(!nv_rs_rmapi_os_page_dma_batch(gpu_id,token,0,0,spare)||!nv_rs_rmapi_os_page_dma_batch(gpu_id,token,15,2,spare)))e=-EINVAL;
 for(i=0;i<16&&!e;i++){
  if(nv_rs_rmapi_os_page_dma(gpu_id,token,i,&one)||nv_rs_rmapi_os_page_phys(token,i,&phys))e=-EIO;
  else if(one!=dma[i])e=-EXDEV;
  else if(translated?dma[i]!=dma[0]+(u64)i*PAGE_SIZE:dma[i]!=phys)e=-ERANGE;
 }
 nv_rs_rmapi_os_free_pages(token);
 if(e)pr_err("NV_RS_VM_FAIL rmapi DMA batch (contiguous %d, cache type %u): %d\n",contiguous,cache,e);
 return e;
}
/* The cache mode of the kernel page-table entry of `address` (the linear map or a vmap), read as rom_fw_adapter.c
 * verify_pages does. */
static bool rmapi_pte_cache_is(unsigned long address,enum page_cache_mode mode)
{
 unsigned int level;pteval_t value;unsigned long expected=cachemode2protval(mode)&_PAGE_CACHE_MASK;
 pte_t *entry=lookup_address(address,&level);
 if(!entry)return false;
 value=pte_val(*entry);
 if(level>PG_LEVEL_4K)value=protval_large_2_4k(value);
 return (value&_PAGE_CACHE_MASK)==expected;
}
/* The cache mode of the kernel's linear mapping of the page at `phys`. */
static bool rmapi_page_cache_is(u64 phys,bool uncached)
{
 return rmapi_pte_cache_is((unsigned long)page_address(pfn_to_page(phys>>PAGE_SHIFT)),uncached?_PAGE_CACHE_MODE_UC_MINUS:_PAGE_CACHE_MODE_WB);
}
static int rmapi_sysmem_check(struct pci_dev *pdev,u32 cache)
{
 struct iommu_domain *domain=iommu_get_domain_for_dev(&pdev->dev);
 bool translated=domain&&(domain->type==IOMMU_DOMAIN_DMA||domain->type==IOMMU_DOMAIN_DMA_FQ);
 u32 gpu_id=((u32)(pci_domain_nr(pdev->bus)&0xffff)<<16)|((u32)pdev->bus->number<<8)|PCI_SLOT(pdev->devfn);
 u64 token=0,first=0,dma=0,phys[16]={0};unsigned int i;int e=0;u8 byte=0x5a;
 if(nv_rs_rmapi_os_alloc_pages(16,PAGE_SIZE,false,cache,&token))e=-ENOMEM;
 /* the kernel mapping of the whole allocation (vmap; PAGE_KERNEL_NOCACHE when it is not cached) */
 if(!e&&nv_rs_rmapi_os_kernel_write(gpu_id,token,15*PAGE_SIZE+7,&byte,1))e=-EIO;
 for(i=0;i<16&&!e;i++){
  if(nv_rs_rmapi_os_page_dma(gpu_id,token,i,&dma)||nv_rs_rmapi_os_page_phys(token,i,&phys[i]))e=-EIO;
  else if(!i)first=dma;
  if(!e&&(translated?dma!=first+(u64)i*PAGE_SIZE:dma!=phys[i]))e=-ERANGE;
  if(!e&&!rmapi_page_cache_is(phys[i],cache!=0))e=-EPROTO;
 }
 if(token)nv_rs_rmapi_os_free_pages(token);
 /* freed pages are write-back again (only the direct map's entry is read) */
 for(i=0;i<16&&!e;i++)if(!rmapi_page_cache_is(phys[i],false))e=-EPROTO;
 if(e)pr_err("NV_RS_VM_FAIL rmapi system memory (cache type %u): %d\n",cache,e);
 if(!e)e=rmapi_dma_batch_check(gpu_id,translated,false,cache);
 if(!e)e=rmapi_dma_batch_check(gpu_id,translated,true,cache);
 return e;
}
/* Pinned user pages (class 0x71) of anonymous memory, pinned under the mmap lock as os_lock_user_pages does: the
 * kernel mapping of the pinned range writes the process's own pages; a range that is not mapped is refused with
 * NV_ERR_INVALID_ADDRESS (0x1e). Module init runs in the insmod process, whose address space this borrows. */
u32 nv_rs_rmapi_os_lock_user_pages(u64 address,u64 count,bool writable,u64 *token);
void nv_rs_rmapi_os_unlock_user_pages(u64 token);
static int rmapi_user_pages_check(void)
{
 unsigned long user=vm_mmap(NULL,0,16*PAGE_SIZE,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,0);
 u64 token=0;u8 byte=0x3c;int e=0;
 if(IS_ERR_VALUE(user)){pr_err("NV_RS_VM_FAIL rmapi pinned user pages: %ld\n",(long)user);return (int)(long)user;}
 if(nv_rs_rmapi_os_lock_user_pages(user,16,true,&token))e=-ENOMEM;
 if(!e&&nv_rs_rmapi_os_kernel_write(0,token,9*PAGE_SIZE+1,&byte,1))e=-EIO;
 byte=0;
 if(!e&&(copy_from_user(&byte,(const void __user *)(user+9*PAGE_SIZE+1),1)||byte!=0x3c))e=-EPROTO;
 if(token)nv_rs_rmapi_os_unlock_user_pages(token);
 token=0;
 vm_munmap(user,16*PAGE_SIZE);
 if(!e&&nv_rs_rmapi_os_lock_user_pages(user,16,true,&token)!=0x1e)e=-EFAULT;
 if(token)nv_rs_rmapi_os_unlock_user_pages(token);
 if(e)pr_err("NV_RS_VM_FAIL rmapi pinned user pages: %d\n",e);
 return e;
}
/* Pinned user pages through user mappings of this node's system memory, for a source allocation of cache type `cache`
 * (1 uncached, 2 write-combined). The source is mapped from the control node into the insmod process, as a client
 * maps one (mapping context, then mmap), over pages 16-31 of a 48-page anonymous mapping, and an allocation of the
 * other of the two types over pages 32-47:
 * - both allocations have a UC- linear map (set_pages_array_uc) and the source's own kernel mapping (vmap) is UC
 *   (PAGE_KERNEL_NOCACHE) for either type, as the original's (nv_set_memory_type(at, NV_MEMORY_UNCACHED), nv_vmap);
 *   each user mapping has its allocation's type: UC- (pgprot_noncached) or WC (nv_encode_caching);
 * - ranges across the anonymous memory and the source, and across the source and the other allocation, are refused
 *   with NV_ERR_INVALID_ADDRESS (0x1e): one mapping of them would alias some of their pages with a second type;
 * - the source's range is pinned. A user mapping of the record has the source user mapping's type; the record's
 *   kernel mapping is WC for a write-combined source and UC (PAGE_KERNEL_NOCACHE) for an uncached one. A byte written
 *   through the kernel mapping is read back through both user mappings, and a range pinned through the record's user
 *   mapping gets the same types;
 * - with the RM objects freed, the mappings removed and their files released, the pinned record still holds the
 *   source: its pages stay UC- in the linear map, and become write-back only when the record goes. The other
 *   allocation, which no refused range kept, is write-back as soon as its file is released. */
u32 nv_rs_rmapi_os_add_context(s32 descriptor,u32 protection,u64 token,u64 page_index,u32 caching);
u32 nv_rs_rmapi_os_kernel_map(u64 token,u64 size);
void *nv_rs_rmapi_os_kernel_address(u64 token);
/* The cache mode of the user area at `address` of the insmod process: the protection nv_rs_rmapi_mmap gave the area,
 * which vm_insert_page maps every page of it with. */
static bool rmapi_user_cache_is(unsigned long address,enum page_cache_mode mode)
{
 struct vm_area_struct *vma;bool same=false;
 mmap_read_lock(current->mm);
 vma=find_vma(current->mm,address);
 if(vma&&vma->vm_start<=address)same=(pgprot_val(vma->vm_page_prot)&_PAGE_CACHE_MASK)==(cachemode2protval(mode)&_PAGE_CACHE_MASK);
 mmap_read_unlock(current->mm);
 return same;
}
/* Every page of the kernel mapping of `token` has `mode`. */
static bool rmapi_kernel_map_cache_is(u64 token,enum page_cache_mode mode)
{
 unsigned long kernel=(unsigned long)nv_rs_rmapi_os_kernel_address(token);unsigned int i;
 for(i=0;i<16;i++)if(!kernel||!rmapi_pte_cache_is(kernel+i*PAGE_SIZE,mode))return false;
 return true;
}
/* A file of the control node and a descriptor of it in the insmod process, which holds a reference of its own. */
static int rmapi_ctl_open(struct file **node,int *fd)
{
 struct file *opened=filp_open("/dev/nvidia-rs-rmapi-ctl",O_RDWR,0);
 if(IS_ERR(opened))return (int)PTR_ERR(opened);
 *node=opened;
 *fd=get_unused_fd_flags(O_CLOEXEC);
 if(*fd<0)return *fd;
 fd_install(*fd,get_file(opened));
 return 0;
}
static int rmapi_user_pages_memtype_check(u32 cache)
{
 /* user mappings (pgprot_writecombine / pgprot_noncached) and the record's kernel mapping */
 enum page_cache_mode mode=cache==2?_PAGE_CACHE_MODE_WC:_PAGE_CACHE_MODE_UC_MINUS;
 enum page_cache_mode other_mode=cache==2?_PAGE_CACHE_MODE_UC_MINUS:_PAGE_CACHE_MODE_WC;
 enum page_cache_mode kernel_mode=cache==2?_PAGE_CACHE_MODE_WC:_PAGE_CACHE_MODE_UC;
 u32 other_cache=cache==2?1:2;
 struct file *node[3]={NULL,NULL,NULL};int fd[3]={-1,-1,-1};
 unsigned long base=0,record=0,mapped;u64 source=0,other=0,pin=0,again=0,phys[16]={0},other_phys[16]={0};
 int e=0;unsigned int i;u8 byte=0xa5;
 for(i=0;i<3&&!e;i++)e=rmapi_ctl_open(&node[i],&fd[i]);
 if(!e&&(nv_rs_rmapi_os_alloc_pages(16,PAGE_SIZE,false,cache,&source)||nv_rs_rmapi_os_alloc_pages(16,PAGE_SIZE,false,other_cache,&other)))e=-ENOMEM;
 for(i=0;i<16&&!e;i++)if(nv_rs_rmapi_os_page_phys(source,i,&phys[i])||nv_rs_rmapi_os_page_phys(other,i,&other_phys[i])||!rmapi_page_cache_is(phys[i],true)||!rmapi_page_cache_is(other_phys[i],true))e=-EPROTO;
 if(!e&&nv_rs_rmapi_os_kernel_map(source,16*PAGE_SIZE))e=-ENOMEM;
 if(!e&&!rmapi_kernel_map_cache_is(source,_PAGE_CACHE_MODE_UC))e=-EBADMSG;
 /* read-write contexts of the whole allocations (as RmMapMemory hands them to the control file) */
 if(!e&&(nv_rs_rmapi_os_add_context(fd[0],3,source,0,cache)||nv_rs_rmapi_os_add_context(fd[1],3,other,0,other_cache)))e=-EINVAL;
 if(!e){base=vm_mmap(NULL,0,48*PAGE_SIZE,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,0);if(IS_ERR_VALUE(base)){e=(int)(long)base;base=0;}}
 if(!e){mapped=vm_mmap(node[0],base+16*PAGE_SIZE,16*PAGE_SIZE,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_FIXED,0);if(mapped!=base+16*PAGE_SIZE)e=IS_ERR_VALUE(mapped)?(int)(long)mapped:-EFAULT;}
 if(!e){mapped=vm_mmap(node[1],base+32*PAGE_SIZE,16*PAGE_SIZE,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_FIXED,0);if(mapped!=base+32*PAGE_SIZE)e=IS_ERR_VALUE(mapped)?(int)(long)mapped:-EFAULT;}
 if(!e&&(!rmapi_user_cache_is(base+16*PAGE_SIZE,mode)||!rmapi_user_cache_is(base+32*PAGE_SIZE,other_mode)))e=-EMEDIUMTYPE;
 /* anonymous memory and the source; the source and the other type; all three */
 if(!e&&nv_rs_rmapi_os_lock_user_pages(base+15*PAGE_SIZE,2,true,&pin)!=0x1e)e=-EBADE;
 if(!e&&nv_rs_rmapi_os_lock_user_pages(base+31*PAGE_SIZE,2,true,&pin)!=0x1e)e=-EBADE;
 if(!e&&nv_rs_rmapi_os_lock_user_pages(base+16*PAGE_SIZE,32,true,&pin)!=0x1e)e=-EBADE;
 if(!e&&nv_rs_rmapi_os_lock_user_pages(base,48,true,&pin)!=0x1e)e=-EBADE;
 if(pin){nv_rs_rmapi_os_unlock_user_pages(pin);pin=0;}
 if(!e&&nv_rs_rmapi_os_lock_user_pages(base+16*PAGE_SIZE,16,true,&pin))e=-ENOMEM;
 if(!e&&nv_rs_rmapi_os_kernel_write(0,pin,3*PAGE_SIZE+5,&byte,1))e=-EIO;
 if(!e&&!rmapi_kernel_map_cache_is(pin,kernel_mode))e=-EBADSLT;
 /* a user mapping of the pinned record, and a range pinned through it */
 if(!e&&nv_rs_rmapi_os_add_context(fd[2],3,pin,0,cache))e=-EINVAL;
 if(!e){record=vm_mmap(node[2],0,16*PAGE_SIZE,PROT_READ|PROT_WRITE,MAP_SHARED,0);if(IS_ERR_VALUE(record)){e=(int)(long)record;record=0;}}
 if(!e&&!rmapi_user_cache_is(record,mode))e=-EBADRQC;
 byte=0;
 if(!e&&(copy_from_user(&byte,(const void __user *)(base+19*PAGE_SIZE+5),1)||byte!=0xa5))e=-EPROTO;
 byte=0;
 if(!e&&(copy_from_user(&byte,(const void __user *)(record+3*PAGE_SIZE+5),1)||byte!=0xa5))e=-EPROTO;
 if(!e&&nv_rs_rmapi_os_lock_user_pages(record,16,true,&again))e=-ENOMEM;
 if(!e&&nv_rs_rmapi_os_kernel_map(again,16*PAGE_SIZE))e=-ENOMEM;
 if(!e&&!rmapi_kernel_map_cache_is(again,kernel_mode))e=-EBADSLT;
 if(again)nv_rs_rmapi_os_unlock_user_pages(again);
 /* the RM objects, the mappings and the last references to their files go first */
 if(record)vm_munmap(record,16*PAGE_SIZE);
 if(source)nv_rs_rmapi_os_free_pages(source);
 if(other)nv_rs_rmapi_os_free_pages(other);
 if(base)vm_munmap(base,48*PAGE_SIZE);
 for(i=0;i<3;i++)if(fd[i]>=0)close_fd(fd[i]);
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 6, 0)
 for(i=0;i<3;i++)if(node[i])__fput_sync(node[i]);
 for(i=0;i<16&&!e;i++)if(!rmapi_page_cache_is(other_phys[i],false))e=-EUCLEAN;
 for(i=0;i<16&&!e;i++)if(!rmapi_page_cache_is(phys[i],true))e=-ESTALE;
 if(!e&&nv_rs_rmapi_os_kernel_write(0,pin,15*PAGE_SIZE,&byte,1))e=-EIO;
 if(pin)nv_rs_rmapi_os_unlock_user_pages(pin);
 for(i=0;i<16&&!e;i++)if(!rmapi_page_cache_is(phys[i],false))e=-EPROTO;
#else
 /* Before 6.6, __fput_sync() BUG()s outside a kthread, and fput() from insmod defers the final release to the return
  * to user space, after this check. Only the half before the release runs there. */
 for(i=0;i<3;i++)if(node[i])fput(node[i]);
 if(pin)nv_rs_rmapi_os_unlock_user_pages(pin);
 if(!e)pr_info("NV_RS_VM_NOTE rmapi pinned mapping (cache type %u): lifetime half skipped before 6.6\n",cache);
#endif
 if(e)pr_err("NV_RS_VM_FAIL rmapi pinned mapping (cache type %u): %d\n",cache,e);
 return e;
}
/* CodeRabbit on #388: a pinned record holds each allocation once, however many areas of the range map it. An uncached
 * source allocation of 16 pages is mapped over pages 0-15 of a 32-page area of the insmod process, and that mapping is
 * split in two at page 8 into the areas mprotect of its second half leaves (no module can call mprotect): a second
 * context of the source from its page 8 is mapped over pages 8-15 (MAP_FIXED), so two adjacent areas map the source's
 * pages 0-7 and 8-15 as before.
 * - the range over both areas is pinned (record 1) and holds the source once;
 * - record 1 is mapped over pages 16-31 and split at page 24 the same way, and the range over both of its areas is
 *   pinned (record 2): it holds the source once, the allocation record 1 holds, once;
 * - all 32 pages, two areas of the source and two of record 1, are pinned (record 3): the source once.
 * Counting every area held it 2, 4 and 6 times. A byte written through record 3 reads back through both mappings.
 * With records 2 and 3 gone, the source's RM object freed, the mappings removed and their files released, record 1
 * alone keeps the source (its pages stay UC-); when record 1 goes the last use is dropped and they are write-back. */
u64 nv_rs_rmapi_os_pinned_sources(u64 token,u64 source,u64 *of_source);
/* Maps the mapping context of `node` at `address` for `pages` pages, over what is there. */
static int rmapi_map_fixed(struct file *node,unsigned long address,unsigned long pages)
{
 unsigned long mapped=vm_mmap(node,address,pages*PAGE_SIZE,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_FIXED,0);
 if(mapped==address)return 0;
 return IS_ERR_VALUE(mapped)?(int)(long)mapped:-EFAULT;
}
/* Two areas of the insmod process meet at `address` and map the same allocation of the RM API node. */
static bool rmapi_split_at(unsigned long address)
{
 struct vm_area_struct *low,*high;bool split=false;
 mmap_read_lock(current->mm);
 low=find_vma(current->mm,address-1);
 high=find_vma(current->mm,address);
 if(low&&high&&low!=high&&low->vm_end==address&&high->vm_start==address)
  split=low->vm_ops==high->vm_ops&&low->vm_private_data&&low->vm_private_data==high->vm_private_data;
 mmap_read_unlock(current->mm);
 return split;
}
/* The pinned record `pin` (record `number`) holds one entry, the allocation `source`. */
static int rmapi_holds_once(u64 pin,u64 source,unsigned int number)
{
 u64 of=0,held=nv_rs_rmapi_os_pinned_sources(pin,source,&of);
 if(held==1&&of==1)return 0;
 pr_err("NV_RS_VM_FAIL rmapi pinned split mapping: record %u holds %llu entries, %llu of them the source\n",number,held,of);
 return -EBADE;
}
static int rmapi_user_pages_split_check(void)
{
 struct file *node[4]={NULL,NULL,NULL,NULL};int fd[4]={-1,-1,-1,-1};
 unsigned long base=0;u64 source=0,pin[3]={0,0,0},phys[16]={0};
 int e=0;unsigned int i;u8 byte=0x6b;
 for(i=0;i<4&&!e;i++)e=rmapi_ctl_open(&node[i],&fd[i]);
 if(!e&&nv_rs_rmapi_os_alloc_pages(16,PAGE_SIZE,false,1,&source))e=-ENOMEM;
 for(i=0;i<16&&!e;i++)if(nv_rs_rmapi_os_page_phys(source,i,&phys[i]))e=-EPROTO;
 if(!e&&(nv_rs_rmapi_os_add_context(fd[0],3,source,0,1)||nv_rs_rmapi_os_add_context(fd[1],3,source,8,1)))e=-EINVAL;
 if(!e){base=vm_mmap(NULL,0,32*PAGE_SIZE,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,0);if(IS_ERR_VALUE(base)){e=(int)(long)base;base=0;}}
 if(!e)e=rmapi_map_fixed(node[0],base,16);
 if(!e)e=rmapi_map_fixed(node[1],base+8*PAGE_SIZE,8);
 if(!e&&!rmapi_split_at(base+8*PAGE_SIZE))e=-ENOTUNIQ;
 if(!e&&nv_rs_rmapi_os_lock_user_pages(base,16,true,&pin[0]))e=-ENOMEM;
 if(!e)e=rmapi_holds_once(pin[0],source,1);
 /* record 1's mapping, split the same way, pinned across both of its areas */
 if(!e&&(nv_rs_rmapi_os_add_context(fd[2],3,pin[0],0,1)||nv_rs_rmapi_os_add_context(fd[3],3,pin[0],8,1)))e=-EINVAL;
 if(!e)e=rmapi_map_fixed(node[2],base+16*PAGE_SIZE,16);
 if(!e)e=rmapi_map_fixed(node[3],base+24*PAGE_SIZE,8);
 if(!e&&!rmapi_split_at(base+24*PAGE_SIZE))e=-ENOTUNIQ;
 if(!e&&nv_rs_rmapi_os_lock_user_pages(base+16*PAGE_SIZE,16,true,&pin[1]))e=-ENOMEM;
 if(!e)e=rmapi_holds_once(pin[1],source,2);
 if(!e&&nv_rs_rmapi_os_lock_user_pages(base,32,true,&pin[2]))e=-ENOMEM;
 if(!e)e=rmapi_holds_once(pin[2],source,3);
 /* page 20 of the range is record 1's page 4, the source's page 4 */
 if(!e&&nv_rs_rmapi_os_kernel_write(0,pin[2],20*PAGE_SIZE+3,&byte,1))e=-EIO;
 byte=0;
 if(!e&&(copy_from_user(&byte,(const void __user *)(base+4*PAGE_SIZE+3),1)||byte!=0x6b))e=-EPROTO;
 byte=0;
 if(!e&&(copy_from_user(&byte,(const void __user *)(base+20*PAGE_SIZE+3),1)||byte!=0x6b))e=-EPROTO;
 for(i=2;i>0;i--)if(pin[i])nv_rs_rmapi_os_unlock_user_pages(pin[i]);
 if(source)nv_rs_rmapi_os_free_pages(source);
 if(base)vm_munmap(base,32*PAGE_SIZE);
 for(i=0;i<4;i++)if(fd[i]>=0)close_fd(fd[i]);
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 6, 0)
 for(i=0;i<4;i++)if(node[i])__fput_sync(node[i]);
 for(i=0;i<16&&!e;i++)if(!rmapi_page_cache_is(phys[i],true))e=-ESTALE;
 if(pin[0])nv_rs_rmapi_os_unlock_user_pages(pin[0]);
 for(i=0;i<16&&!e;i++)if(!rmapi_page_cache_is(phys[i],false))e=-EUCLEAN;
#else
 /* as in rmapi_user_pages_memtype_check: the files' last release comes after this check before 6.6 */
 for(i=0;i<4;i++)if(node[i])fput(node[i]);
 if(pin[0])nv_rs_rmapi_os_unlock_user_pages(pin[0]);
 if(!e)pr_info("NV_RS_VM_NOTE rmapi pinned split mapping: lifetime half skipped before 6.6\n");
#endif
 if(e)pr_err("NV_RS_VM_FAIL rmapi pinned split mapping: %d\n",e);
 return e;
}
static int rmapi_start(void)
{
 int e=nv_rs_rmapi_node_init();
 if(e)return e;
 rmapi_gpu=pci_get_device(0x1234,0x11e8,NULL);
 if(!rmapi_gpu){nv_rs_rmapi_node_exit();return -ENODEV;}
 e=nv_rs_rmapi_node_gpu_add(rmapi_gpu,0x140000a1);
 if(e!=0){pci_dev_put(rmapi_gpu);rmapi_gpu=NULL;nv_rs_rmapi_node_exit();return e<0?e:-EINVAL;}
 e=nv_rs_rmapi_node_gpu_reader(rmapi_gpu,rmapi_read32,NULL,NULL);
 if(!e)e=rmapi_sysmem_check(rmapi_gpu,0);
 if(!e)e=rmapi_sysmem_check(rmapi_gpu,2);
 if(!e)e=rmapi_user_pages_check();
 if(!e)e=rmapi_user_pages_memtype_check(1);
 if(!e)e=rmapi_user_pages_memtype_check(2);
 if(!e)e=rmapi_user_pages_split_check();
 if(e){nv_rs_rmapi_node_gpu_remove(rmapi_gpu);pci_dev_put(rmapi_gpu);rmapi_gpu=NULL;nv_rs_rmapi_node_exit();return e;}
 return 0;
}
static void rmapi_stop(void){if(!rmapi_gpu)return;nv_rs_rmapi_node_gpu_remove(rmapi_gpu);pci_dev_put(rmapi_gpu);rmapi_gpu=NULL;nv_rs_rmapi_node_exit();}
static int __init start(void){int e=nv_rs_event_workqueue_init();if(e)return e;e=vm_software_manager_init();if(e){WARN_ON(vm_software_manager_shutdown());nv_rs_event_workqueue_destroy();return e;}e=pci_register_driver(&driver);if(e){WARN_ON(vm_software_manager_shutdown());nv_rs_event_workqueue_destroy();return e;}if(!passed){pci_unregister_driver(&driver);WARN_ON(vm_software_manager_shutdown());nv_rs_event_workqueue_destroy();return -ENODEV;}e=rmapi_start();if(e){pci_unregister_driver(&driver);WARN_ON(vm_software_manager_shutdown());nv_rs_event_workqueue_destroy();return e;}return 0;}
static void __exit stop(void){rmapi_stop();pci_unregister_driver(&driver);nv_rs_event_workqueue_destroy();WARN_ON(vm_software_manager_shutdown());}
module_init(start);module_exit(stop);MODULE_LICENSE("Dual MIT/GPL");MODULE_DESCRIPTION("Guest-only PCI/DMA/IRQ adapter validation on QEMU EDU");
