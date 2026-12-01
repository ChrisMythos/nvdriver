/* SPDX-License-Identifier: MIT */
/* Guest-only measurement of actual PFNs/PTEs and read-only EDU DMA. */
#include <linux/slab.h>
#include <linux/mm.h>
#include <linux/delay.h>
#include <linux/jiffies.h>
#include <linux/printk.h>
#include <asm/pgtable.h>
#include "rom_fw_adapter.h"
#include "pci_adapter.h"
#include "dma_adapter.h"
#include "rom_fw_test.h"
#define FW_CHECK(p) do { if(!(p)) panic("NV_RS_VM_FAIL firmware-copy line%d",__LINE__); result->checks++; } while(0)
static u8 pattern(u64 offset) { return (u8)(offset*13+97); }
static u64 checksum(const u8 *p,size_t bytes)
{
    u64 hash=14695981039346656037ULL;size_t i;
    for(i=0;i<bytes;i++)hash=(hash^p[i])*1099511628211ULL;
    return hash;
}
static void audit(const struct nv_rs_rom_fw_audit *a,u32 cache,
                  struct nv_rs_vm_fw_result *result)
{
    unsigned int i;
    u64 expected=cachemode2protval(cache?_PAGE_CACHE_MODE_UC_MINUS:_PAGE_CACHE_MODE_WB)&_PAGE_CACHE_MASK;
    FW_CHECK(a->pages>0 && a->pages<=NV_RS_ROM_FW_AUDIT_PAGES);
    FW_CHECK(a->allocated==(u64)a->pages*PAGE_SIZE);
    for(i=0;i<a->pages;i++) {
        u64 flags=a->pte[i];
        FW_CHECK(a->pfn[i]==a->pfn[0]+i);
        FW_CHECK(flags&_PAGE_PRESENT);
        if(a->level[i]>PG_LEVEL_4K)flags=protval_large_2_4k(flags);
        FW_CHECK((flags&_PAGE_CACHE_MASK)==expected);
    }
}
void vm_edu_copy(struct nv_rs_pci *pci,u64 source,u64 destination,u32 bytes,u32 command)
{
    unsigned long deadline=jiffies+3*HZ;u32 busy=1;
    if(nv_rs_pci_write32(pci,0x80,(u32)source) || nv_rs_pci_write32(pci,0x84,source>>32) ||
       nv_rs_pci_write32(pci,0x88,(u32)destination) || nv_rs_pci_write32(pci,0x8c,destination>>32) ||
       nv_rs_pci_write32(pci,0x90,bytes) || nv_rs_pci_write32(pci,0x94,0) ||
       nv_rs_pci_write32(pci,0x98,command)) panic("NV_RS_VM_FAIL firmware DMA issue");
    do {
        if(nv_rs_pci_read32(pci,0x98,&busy))panic("NV_RS_VM_FAIL firmware DMA poll");
        if(!(busy&1))return;
        msleep(1);
    }while(time_before(jiffies,deadline));
    /* This fixture cannot free an allocation still owned by a DMA producer. */
    panic("NV_RS_VM_FAIL firmware DMA did not quiesce");
}
static void device_read(struct nv_rs_pci *pci,u64 source,const u8 *expected,u64 bytes,
                        struct nv_rs_vm_fw_result *result)
{
    struct nv_rs_dma_context *dma;
    struct nv_rs_dma_backing backing;
    struct nv_rs_dma_mapping mapping;
    u8 *data=kmalloc(PAGE_SIZE,GFP_KERNEL);u64 offset=0;
    FW_CHECK(data!=NULL);
    FW_CHECK(!nv_rs_dma_context_create(pci,32,&dma));
    FW_CHECK(!nv_rs_dma_allocate(dma,PAGE_SIZE,PAGE_SIZE,&backing));
    FW_CHECK(!nv_rs_dma_map(dma,&backing,&mapping));
    FW_CHECK(!nv_rs_pci_bus_master(pci,true));
    while(offset<bytes) {
        /* Installed EDU rejects a transfer ending at its last scratch byte.
         * Use an interior2KiB window while still checking every source byte. */
        u32 length=min_t(u64,bytes-offset,PAGE_SIZE/2);
        FW_CHECK(!nv_rs_dma_sync_device(dma,&backing,&mapping,0,length));
        /* No IRQ request bit: existing IRQ fixture/counters stay independent. */
        vm_edu_copy(pci,source+offset,0x40000,length,1);
        vm_edu_copy(pci,0x40000,mapping.address,length,3);
        FW_CHECK(!nv_rs_dma_sync_cpu(dma,&backing,&mapping,0,length));
        FW_CHECK(!nv_rs_dma_read(dma,&backing,0,data,length));
        FW_CHECK(!memcmp(data,expected+offset,length));
        offset+=length;
    }
    result->dma_bytes+=bytes;
    FW_CHECK(!nv_rs_pci_bus_master(pci,false));
    FW_CHECK(!nv_rs_dma_unmap(dma,&backing,&mapping));
    FW_CHECK(!nv_rs_dma_release(dma,&backing));
    FW_CHECK(!nv_rs_dma_context_close(dma));
    kfree(data);
}
int vm_rom_fw_test(struct nv_rs_pci *pci,struct nv_rs_vm_fw_result *result)
{
    static const struct {u64 bytes,alignment;u32 cache;bool dma,retry;} cases[]={
        {3*PAGE_SIZE+17,PAGE_SIZE,1,true,true},
        {PAGE_SIZE+7,PAGE_SIZE,0,false,false},
        {0x80000,0x10000,1,false,false},
    };
    struct nv_rs_rom_fw_audit *raw=kzalloc(sizeof(*raw),GFP_KERNEL);
    u8 *data=kvzalloc(0x80000,GFP_KERNEL);unsigned int i,j;
    memset(result,0,sizeof(*result));
    FW_CHECK(raw && data);
    for(j=0;j<0x80000;j++)data[j]=pattern(j);
    for(i=0;i<ARRAY_SIZE(cases);i++) {
        struct nv_rs_rom_fw *context;
        struct nv_rs_rom_fw_spec spec={.bytes=cases[i].bytes,.address_space=1,
            .cpu_cache=cases[i].cache,.physically_contiguous=1};
        struct nv_rs_rom_fw_info info;
        u64 token=0,cookie=0;
        FW_CHECK(!nv_rs_rom_fw_create(pci,32,cases[i].alignment,&context));
        FW_CHECK(!nv_rs_rom_fw_desc_create(context,&spec,&token) && token);
        FW_CHECK(!nv_rs_rom_fw_tag(context,token,0x3d));
        FW_CHECK(!nv_rs_rom_fw_allocate(context,token));
        FW_CHECK(nv_rs_rom_fw_info(context,token,&info)==-EINVAL);
        FW_CHECK(!nv_rs_rom_fw_map(context,token,0,spec.bytes,1,3,&cookie) && cookie);
        FW_CHECK(!nv_rs_rom_fw_copy(context,token,cookie,data,spec.bytes));
        FW_CHECK(!nv_rs_rom_fw_vm_audit(context,token,raw));
        audit(raw,cases[i].cache,result);
        FW_CHECK(raw->hash==checksum(data,spec.bytes));
        if(cases[i].cache)result->uc_pages+=raw->pages;
        else result->cached_pages+=raw->pages;
        FW_CHECK(!nv_rs_rom_fw_unmap(context,token,cookie));
        FW_CHECK(!nv_rs_rom_fw_info(context,token,&info));
        FW_CHECK(info.bytes==spec.bytes && info.cpu_cache==cases[i].cache &&
                 info.physically_contiguous && info.tag==0x3d && info.copied);
        FW_CHECK(info.dma_address+info.allocated_bytes-1<=U32_MAX &&
                 !(info.dma_address&(cases[i].alignment-1)));
        if(cases[i].dma)device_read(pci,info.dma_address,data,spec.bytes,result);
        if(cases[i].retry) {
            nv_rs_rom_fw_vm_fail_wb(1);
            FW_CHECK(nv_rs_rom_fw_free(context,token)==-EIO);
            FW_CHECK(nv_rs_rom_fw_info(context,token,&info)==-EINVAL);
            FW_CHECK(nv_rs_rom_fw_close(context)==-EBUSY);
            FW_CHECK(nv_rs_rom_fw_destroy(context,token)==-EBUSY);
            FW_CHECK(!nv_rs_rom_fw_vm_audit(context,token,raw));
            audit(raw,1,result); /* Still UC and physically owned after failure. */
            result->wb_retries++;
        }
        FW_CHECK(!nv_rs_rom_fw_free(context,token));
        nv_rs_rom_fw_vm_last_free(raw);
        audit(raw,0,result); /* Raw WB PTEs measured immediately before free. */
        result->wb_pages+=raw->pages;
        FW_CHECK(!nv_rs_rom_fw_destroy(context,token));
        FW_CHECK(!nv_rs_rom_fw_close(context));
    }
    kvfree(data);kfree(raw);return 0;
}
int vm_rom_fw_hold(struct nv_rs_pci *pci,struct nv_rs_vm_fw_pending *pending,
                   struct nv_rs_vm_fw_result *result)
{
    struct nv_rs_rom_fw_spec spec={.bytes=17,.address_space=1,.cpu_cache=1,.physically_contiguous=1};
    struct nv_rs_rom_fw_audit *raw=kzalloc(sizeof(*raw),GFP_KERNEL);
    struct nv_rs_rom_fw_info info;u8 data[17];u64 cookie;unsigned int i;
    FW_CHECK(raw!=NULL);for(i=0;i<sizeof(data);i++)data[i]=pattern(i);
    FW_CHECK(!nv_rs_rom_fw_create(pci,32,PAGE_SIZE,&pending->context));
    FW_CHECK(!nv_rs_rom_fw_desc_create(pending->context,&spec,&pending->token));
    FW_CHECK(!nv_rs_rom_fw_tag(pending->context,pending->token,0x3d));
    FW_CHECK(!nv_rs_rom_fw_allocate(pending->context,pending->token));
    FW_CHECK(!nv_rs_rom_fw_map(pending->context,pending->token,0,17,1,3,&cookie));
    FW_CHECK(!nv_rs_rom_fw_copy(pending->context,pending->token,cookie,data,17));
    FW_CHECK(!nv_rs_rom_fw_vm_audit(pending->context,pending->token,raw));
    audit(raw,1,result);result->uc_pages+=raw->pages;
    FW_CHECK(!nv_rs_rom_fw_unmap(pending->context,pending->token,cookie));
    FW_CHECK(!nv_rs_rom_fw_info(pending->context,pending->token,&info));
    kfree(raw);return 0;
}
int vm_rom_fw_removed(struct nv_rs_vm_fw_pending *pending,struct nv_rs_vm_fw_result *result)
{
    struct nv_rs_rom_fw_audit *raw=kzalloc(sizeof(*raw),GFP_KERNEL);
    struct nv_rs_rom_fw_info info;u64 cookie;
    FW_CHECK(raw!=NULL);
    FW_CHECK(nv_rs_rom_fw_info(pending->context,pending->token,&info)==-ENODEV);
    FW_CHECK(nv_rs_rom_fw_map(pending->context,pending->token,0,17,1,3,&cookie)==-ENODEV);
    FW_CHECK(!nv_rs_rom_fw_free(pending->context,pending->token));
    nv_rs_rom_fw_vm_last_free(raw);audit(raw,0,result);result->wb_pages+=raw->pages;
    FW_CHECK(!nv_rs_rom_fw_destroy(pending->context,pending->token));
    FW_CHECK(!nv_rs_rom_fw_close(pending->context));
    result->removed++;kfree(raw);return 0;
}
