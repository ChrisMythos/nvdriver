/* SPDX-License-Identifier: MIT */
/* Real Linux coherent-word accesses with an EDU-produced packet. This is not
 * an NVIDIA fault producer, IRQ HAL test, or complete Rust fault-ring VM run. */
#include <linux/kernel.h>
#include <linux/string.h>
#include <linux/errno.h>
#include "pci_adapter.h"
#include "fault_word_test.h"
#include "rom_fw_test.h"
#define WORD_CHECK(p) do { if(!(p))panic("NV_RS_VM_FAIL shared-word line%d",__LINE__); owner->checks++; } while(0)
int vm_fault_words_test(struct nv_rs_pci *pci,struct nv_rs_vm_fault_words *owner)
{
    u32 input[8],output[8],value=0xdeadbeef;unsigned int i;
    struct nv_rs_dma_mapping invalid;
    memset(owner,0,sizeof(*owner));
    WORD_CHECK(!nv_rs_dma_context_create(pci,32,&owner->context));
    WORD_CHECK(!nv_rs_dma_allocate(owner->context,4096,4096,&owner->backing));
    WORD_CHECK(!nv_rs_dma_map(owner->context,&owner->backing,&owner->mapping));
    WORD_CHECK(nv_rs_dma_read_word(owner->context,&owner->backing,&owner->mapping,1,&value)==-EINVAL && value==0xdeadbeef);
    WORD_CHECK(nv_rs_dma_write_word(owner->context,&owner->backing,&owner->mapping,1,0)==-EINVAL);
    WORD_CHECK(nv_rs_dma_read_word(owner->context,&owner->backing,&owner->mapping,4096,&value)==-EINVAL);
    WORD_CHECK(nv_rs_dma_write_word(owner->context,&owner->backing,&owner->mapping,4096,0)==-EINVAL);
    WORD_CHECK(nv_rs_dma_read_word(owner->context,&owner->backing,&owner->mapping,U64_MAX-3,&value)==-EINVAL);
    WORD_CHECK(nv_rs_dma_write_word(owner->context,&owner->backing,&owner->mapping,U64_MAX-3,0)==-EINVAL);
    invalid=owner->mapping;invalid.token++;
    WORD_CHECK(nv_rs_dma_read_word(owner->context,&owner->backing,&invalid,0,&value)==-EINVAL);
    WORD_CHECK(nv_rs_dma_write_word(owner->context,&owner->backing,&invalid,0,0)==-EINVAL);
    WORD_CHECK(!nv_rs_dma_read_word(owner->context,&owner->backing,&owner->mapping,284,&value) && value==0);
    for(i=0;i<7;i++)input[i]=cpu_to_le32(0x10203040+i);
    input[7]=cpu_to_le32(0x80000007);
    WORD_CHECK(!nv_rs_dma_write(owner->context,&owner->backing,64,input,sizeof(input)));
    WORD_CHECK(!nv_rs_dma_sync_device(owner->context,&owner->backing,&owner->mapping,64,sizeof(input)));
    WORD_CHECK(!nv_rs_pci_bus_master(pci,true));
    vm_edu_copy(pci,owner->mapping.address+64,0x40000,32,1);
    vm_edu_copy(pci,0x40000,owner->mapping.address+256,28,3);
    WORD_CHECK(!nv_rs_dma_sync_cpu(owner->context,&owner->backing,&owner->mapping,256,32));
    WORD_CHECK(!nv_rs_dma_read_word(owner->context,&owner->backing,&owner->mapping,284,&value) && value==0);
    /* Device publishes valid separately, after the payload DMA completed. */
    vm_edu_copy(pci,0x40000+28,owner->mapping.address+284,4,3);
    WORD_CHECK(!nv_rs_dma_read_word(owner->context,&owner->backing,&owner->mapping,284,&value) && value==input[7]);
    WORD_CHECK(!nv_rs_dma_sync_cpu(owner->context,&owner->backing,&owner->mapping,256,32));
    for(i=0;i<8;i++) {
        WORD_CHECK(!nv_rs_dma_read_word(owner->context,&owner->backing,&owner->mapping,256+4*i,&value) && value==input[i]);
    }
    for(i=0;i<8;i++) {
        WORD_CHECK(!nv_rs_dma_write_word(owner->context,&owner->backing,&owner->mapping,256+4*i,0));
    }
    WORD_CHECK(!nv_rs_dma_sync_device(owner->context,&owner->backing,&owner->mapping,256,32));
    /* A device readback must observe all32 bytes cleared by shared-word writes. */
    vm_edu_copy(pci,owner->mapping.address+256,0x40000,32,1);
    vm_edu_copy(pci,0x40000,owner->mapping.address+512,32,3);
    WORD_CHECK(!nv_rs_dma_sync_cpu(owner->context,&owner->backing,&owner->mapping,512,32));
    WORD_CHECK(!nv_rs_dma_read(owner->context,&owner->backing,512,output,sizeof(output)));
    memset(input,0,sizeof(input));
    WORD_CHECK(!memcmp(input,output,sizeof(output)));
    WORD_CHECK(!nv_rs_pci_bus_master(pci,false));
    /* No producer remains active. Retain allocation until logical removal. */
    return 0;
}
int vm_fault_words_removed(struct nv_rs_vm_fault_words *owner)
{
    u32 value;
    WORD_CHECK(nv_rs_dma_read_word(owner->context,&owner->backing,&owner->mapping,0,&value)==-ENODEV);
    WORD_CHECK(nv_rs_dma_write_word(owner->context,&owner->backing,&owner->mapping,0,0)==-ENODEV);
    WORD_CHECK(!nv_rs_dma_unmap(owner->context,&owner->backing,&owner->mapping));
    WORD_CHECK(!nv_rs_dma_release(owner->context,&owner->backing));
    WORD_CHECK(!nv_rs_dma_context_close(owner->context));
    owner->context=NULL;
    return 0;
}
