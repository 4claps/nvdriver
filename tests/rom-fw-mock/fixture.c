/* This specialized fixture owns faultable CPU storage hooks. Generic DMA
 * fixture storage remains unchanged for its other integration tests. */
#define nv_rs_clock_store_alloc fifo_base_cpu_alloc
#define nv_rs_clock_store_free fifo_base_cpu_free
#define nv_rs_clock_store_process_context fifo_base_cpu_process
#define NV_RS_ROM_SOURCE_HOST_FIXTURE
#define NV_RS_FIFO_INIT_HOST_FIXTURE
#define nv_rs_pci_write32 fifo_base_write32
#include "../dma-mock/rom_capture.c"
#undef nv_rs_pci_write32
#undef nv_rs_clock_store_alloc
#undef nv_rs_clock_store_free
#undef nv_rs_clock_store_process_context
static bool fifo_cpu_process=true;static unsigned fifo_cpu_calls,fifo_cpu_fail,fifo_cpu_live;
bool nv_rs_clock_store_process_context(void){return fifo_cpu_process;}
void *nv_rs_clock_store_alloc(size_t bytes){void *p;assert(fifo_cpu_process);fifo_cpu_calls++;if(fifo_cpu_calls==fifo_cpu_fail)return NULL;p=calloc(1,bytes);if(p)fifo_cpu_live++;return p;}
int nv_rs_clock_store_free(void *p){if(!fifo_cpu_process)return -EWOULDBLOCK;if(p){assert(fifo_cpu_live);fifo_cpu_live--;free(p);}return 0;}
void fixture_process(bool value){fifo_cpu_process=value;}
void fixture_failure(unsigned value){fifo_cpu_fail=value;fifo_cpu_calls=0;}
unsigned fixture_live(void){return fifo_cpu_live;}

static bool fifo_init_mode;
static u32 fifo_init_capacity,fifo_init_calls,fifo_init_fail;
void fixture_fifo_init(u32 capacity,u32 fail){fifo_init_mode=true;fifo_init_capacity=capacity;fifo_init_calls=0;fifo_init_fail=fail;}
void fixture_fifo_init_disable(void){fifo_init_mode=false;}
u32 fixture_fifo_init_calls(void){return fifo_init_calls;}
int fixture_fifo_read(void *raw,u64 offset,u32 *value)
{
    struct nv_rs_pci *pci=raw;
    if(!fifo_init_mode)return -ENOSYS;
    if(pci->removed)return -ENODEV;
    fifo_init_calls++;if(fifo_init_calls==fifo_init_fail)return -EIO;
    if(offset==0x2008)*value=fifo_init_capacity;
    else if(offset==0x88014)*value=0xabcdef01;
    else if(offset==0x88018)*value=0x12345678;
    else *value=0xa5a5a5a5;
    return 0;
}
int nv_rs_pci_write32(struct nv_rs_pci *pci,u64 offset,u32 value)
{
    if(!fifo_init_mode)return fifo_base_write32(pci,offset,value);
    if(pci->removed)return -ENODEV;
    fifo_init_calls++;if(fifo_init_calls==fifo_init_fail)return -EIO;
    return 0;
}

#define NV_RS_ROM_FW_HOST_FIXTURE
#define lookup rom_fw_lookup
#include "../../kernel-open/nvidia/rom_fw_adapter.c"
#undef lookup
#define NV_RS_ROM_ACPI_HOST_FIXTURE
#include "../../kernel-open/nvidia/rom_acpi_adapter.c"
#undef kfree
_Static_assert(sizeof(struct nv_rs_rom_fw_spec)==40,"create layout");
_Static_assert(sizeof(struct nv_rs_rom_fw_info)==48,"info layout");
void fixture_fw_reset(void){assert(!fw_live_pages&&!fw_live_heap);fw_alloc_calls=fw_uc_calls=fw_wb_calls=fw_maps=fw_unmaps=fw_sync_cpu=fw_sync_device=fw_audits=0;fw_fail_pages=fw_fail_uc=fw_fail_wb=fw_fail_map=fw_fail_audit=fw_fail_heap=fw_bad_address=fw_fail_cpu_address=0;}
void fixture_fw_fail(unsigned stage,unsigned count){switch(stage){case 1:fw_fail_pages=count;break;case 2:fw_fail_uc=count;break;case 3:fw_fail_map=count;break;case 4:fw_fail_wb=count;break;case 5:fw_fail_audit=count;break;case 6:fw_fail_heap=count;break;case 7:fw_bad_address=count;break;default:assert(0);}}
unsigned fixture_fw_pages(void){return fw_live_pages;}
unsigned fixture_fw_heap(void){return fw_live_heap;}
unsigned fixture_fw_uc(void){return fw_uc_calls;}
unsigned fixture_fw_wb(void){return fw_wb_calls;}
unsigned fixture_fw_audits(void){return fw_audits;}
unsigned fixture_fw_sync_cpu(void){return fw_sync_cpu;}
unsigned fixture_fw_sync_device(void){return fw_sync_device;}
unsigned fixture_fw_unmaps(void){return fw_unmaps;}
unsigned fixture_fw_compare(const unsigned char*source,unsigned bytes){unsigned i;for(i=0;i<16;i++)if(fw_pages[i]){assert(fw_pages[i]->mapped&&!fw_pages[i]->cpu_owned);return !memcmp(source,fw_pages[i]->cpu,bytes);}return 0;}
unsigned fixture_fw_c_checks(void)
{
    struct nv_rs_pci*pci=fixture_pci_create();struct nv_rs_rom_fw*c=NULL;struct nv_rs_rom_fw_info info;
    struct nv_rs_rom_fw_spec spec={64,0,1,1,1,0,0};u64 token=0,cookie=0;unsigned checks=0;unsigned char data[64];memset(data,0x5a,sizeof(data));
    assert(nv_rs_rom_fw_create(pci,32,4096,&c)==0);checks++;
    spec.bytes=0;assert(nv_rs_rom_fw_desc_create(c,&spec,&token)==-EINVAL&&token==0);checks++;spec.bytes=64;
    spec.address_space=2;assert(nv_rs_rom_fw_desc_create(c,&spec,&token)==-EOPNOTSUPP);checks++;spec.address_space=1;
    assert(nv_rs_rom_fw_desc_create(c,&spec,&token)==0&&token);checks++;
    assert(nv_rs_rom_fw_tag(c,token,61)==0);checks++;
    assert(nv_rs_rom_fw_allocate(c,token)==0);checks++;
    assert(nv_rs_rom_fw_map(c,token,1,64,1,3,&cookie)==-EINVAL);checks++;
    assert(nv_rs_rom_fw_map(c,token,0,64,1,3,&cookie)==0&&cookie);checks++;
    assert(nv_rs_rom_fw_copy(c,token,cookie+1,data,64)==-EINVAL);checks++;
    assert(nv_rs_rom_fw_copy(c,token,cookie,data,64)==0);checks++;
    assert(nv_rs_rom_fw_info(c,token,&info)==-EINVAL);checks++;
    assert(nv_rs_rom_fw_free(c,token)==-EBUSY);checks++;
    assert(nv_rs_rom_fw_destroy(c,token)==-EBUSY);checks++;
    assert(nv_rs_rom_fw_close(c)==-EBUSY);checks++;
    assert(nv_rs_rom_fw_unmap(c,token,cookie+1)==-EINVAL);checks++;
    assert(nv_rs_rom_fw_unmap(c,token,cookie)==0);checks++;
    assert(nv_rs_rom_fw_info(c,token,&info)==0&&info.cpu_cache==1&&info.physically_contiguous==1&&info.tag==61&&info.copied==1);checks++;
    assert(fixture_fw_compare(data,64));checks++;
    assert(nv_rs_rom_fw_free(c,token)==0);checks++;
    assert(nv_rs_rom_fw_destroy(c,token)==0);checks++;
    assert(nv_rs_rom_fw_destroy(c,token)==-EINVAL);checks++;
    assert(nv_rs_rom_fw_desc_create(c,&spec,&token)==0);checks++;
    fw_bad_address=1;
    assert(nv_rs_rom_fw_allocate(c,token)==-ERANGE);checks++;
    assert(nv_rs_rom_fw_map(c,token,0,64,1,3,&cookie)==-EINVAL);checks++;
    assert(nv_rs_rom_fw_info(c,token,&info)==-EINVAL);checks++;
    assert(nv_rs_rom_fw_free(c,token)==0);checks++;
    assert(nv_rs_rom_fw_destroy(c,token)==0);checks++;
    fw_bad_address=0;
    {
        unsigned uc=fw_uc_calls,wb=fw_wb_calls;
        assert(nv_rs_rom_fw_desc_create(c,&spec,&token)==0);checks++;
        fw_fail_cpu_address=1;
        assert(nv_rs_rom_fw_allocate(c,token)==-ENOMEM && !fw_live_pages);checks++;
        assert(fw_uc_calls==uc && fw_wb_calls==wb);checks++;
        assert(nv_rs_rom_fw_map(c,token,0,64,1,3,&cookie)==-EINVAL);checks++;
        assert(nv_rs_rom_fw_free(c,token)==0);checks++;
        assert(nv_rs_rom_fw_destroy(c,token)==0);checks++;
    }
    assert(nv_rs_rom_fw_desc_create(c,&spec,&token)==0);checks++;
    assert(nv_rs_rom_fw_allocate(c,token)==0);checks++;
    assert(nv_rs_rom_fw_map(c,token,0,64,1,3,&cookie)==0);checks++;
    assert(nv_rs_rom_fw_copy(c,token,cookie,data,64)==0);checks++;
    assert(nv_rs_rom_fw_unmap(c,token,cookie)==0);checks++;
    pci->removed=true;assert(nv_rs_rom_fw_info(c,token,&info)==-ENODEV);checks++;
    assert(nv_rs_rom_fw_free(c,token)==0);checks++;
    assert(nv_rs_rom_fw_destroy(c,token)==0);checks++;
    assert(nv_rs_rom_fw_close(c)==0);checks++;
    assert(fixture_pci_close(pci)==0);checks++;return checks;
}
unsigned fixture_acpi_checks(void)
{
    struct nv_rs_pci *pci=fixture_pci_create();unsigned char out[16];u32 status;unsigned mode,checks=0,refs=pci->refs;
    memset(out,0x6d,sizeof(out));fixture_rom_valid_image();
    assert(nv_rs_rom_acpi_read(pci,0,16,out,NULL)==-EINVAL);checks++;
    assert(!nv_rs_rom_acpi_read(pci,0,16,NULL,&status)&&status==0x3d);checks++;
    assert(!nv_rs_rom_acpi_read(pci,0,4097,out,&status)&&status==0x1f);checks++;
    fixture_acpi_mode(0);assert(!nv_rs_rom_acpi_read(pci,0,16,out,&status)&&status==0x1f&&!acpi_calls);checks++;
    fixture_acpi_mode(6);assert(!nv_rs_rom_acpi_read(pci,0,16,out,&status)&&status==0x56&&!acpi_calls);checks++;
    for(mode=2;mode<=4;mode++){fixture_acpi_mode(mode);assert(!nv_rs_rom_acpi_read(pci,0,16,out,&status)&&status==0xffff&&!acpi_live);checks++;}
    fixture_acpi_mode(7);assert(!nv_rs_rom_acpi_read(pci,0,16,out,&status)&&status==0xffff&&!acpi_live);checks++;
    fixture_acpi_mode(1);assert(!nv_rs_rom_acpi_read(pci,0,16,out,&status)&&!status&&!memcmp(out,image,16)&&!acpi_live);checks++;
    {
        int rc;
        unsigned char bad = 0;
        size_t i;
        memset(out, 0x6d, sizeof(out));
        fixture_acpi_mode(5);
        rc = nv_rs_rom_acpi_read(pci, 0, 16, out, &status);
        for (i = 0; i < sizeof(out); i++)
            bad |= (unsigned char)(out[i] ^ 0x6d);
        if (rc != -ENODEV || acpi_live || bad != 0)
            abort();
        checks++;
    }
    assert(pci->refs==refs);checks++;assert(!fixture_pci_close(pci));checks++;
    fixture_acpi_mode(0);return checks;
}
/* Multi-owner identity fixture restores the primary device used by optional
 * allocation/removal injection; it does not alter any real PCI device. */
void fixture_fifo_restore_pci(void *pci){mock_pci=(struct nv_rs_pci*)pci;}
static bool fifo_irq_locked;
unsigned long nv_rs_pci_fifo_irq_lock(struct nv_rs_pci *pci)
{
    assert(pci != NULL);
    assert(!fifo_irq_locked);
    fifo_irq_locked = true;
    return 0x51a7UL;
}
void nv_rs_pci_fifo_irq_unlock(struct nv_rs_pci *pci, unsigned long flags)
{
    assert(pci != NULL);
    assert(fifo_irq_locked);
    assert(flags == 0x51a7UL);
    fifo_irq_locked = false;
}
