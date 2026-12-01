/* SPDX-License-Identifier: MIT */
#include "dma_adapter.h"
struct nv_rs_vm_fault_words {
    struct nv_rs_dma_context *context;
    struct nv_rs_dma_backing backing;
    struct nv_rs_dma_mapping mapping;
    unsigned int checks;
};
int vm_fault_words_test(struct nv_rs_pci *,struct nv_rs_vm_fault_words *);
int vm_fault_words_removed(struct nv_rs_vm_fault_words *);
