/* SPDX-License-Identifier: MIT */
#include <linux/types.h>
struct nv_rs_pci;
struct nv_rs_rom_fw;
struct nv_rs_vm_fw_pending { struct nv_rs_rom_fw *context; u64 token; };
struct nv_rs_vm_fw_result {
    u32 checks, uc_pages, cached_pages, wb_pages, wb_retries, removed;
    u64 dma_bytes;
};
int vm_rom_fw_test(struct nv_rs_pci *,struct nv_rs_vm_fw_result *);
int vm_rom_fw_hold(struct nv_rs_pci *,struct nv_rs_vm_fw_pending *,struct nv_rs_vm_fw_result *);
int vm_rom_fw_removed(struct nv_rs_vm_fw_pending *,struct nv_rs_vm_fw_result *);
/* Bounded guest EDU command: returns only after device DMA has stopped. */
void vm_edu_copy(struct nv_rs_pci *,u64,u64,u32,u32);
