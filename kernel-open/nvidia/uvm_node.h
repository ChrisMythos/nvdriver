/* SPDX-License-Identifier: GPL-2.0 */
#ifndef NV_RS_UVM_NODE_H
#define NV_RS_UVM_NODE_H
struct device;
int nv_rs_uvm_node_init(void);
void nv_rs_uvm_node_exit(void);
void *nv_rs_uvm_dev_get(u32 gpu_id);
void nv_rs_uvm_dev_put(void *dev_ptr);
int nv_rs_uvm_alloc_pt_page_for_dev(void *dev_ptr, u64 *dma_out, void **cpu_out);
void nv_rs_uvm_free_pt_page_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr);
void nv_rs_uvm_unmap_gpu_dev(struct device *dev);
#endif
