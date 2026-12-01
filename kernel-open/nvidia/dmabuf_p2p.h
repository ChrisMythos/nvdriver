/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_DMABUF_P2P_H
#define NV_RS_DMABUF_P2P_H

#include <linux/types.h>

struct pci_dev;
struct dma_buf;

/* Page size enum matching NVIDIA GPUDirect RDMA P2P contract (64 KiB pages). */
#define NV_RS_P2P_PAGE_SIZE_64KB 0x00010000u

struct nv_rs_p2p_page {
    u64 physical_address;
    u32 registers_volatile;
};

struct nv_rs_p2p_page_table {
    u32 version;
    u32 page_size;
    u32 entries;
    struct nv_rs_p2p_page **pages;
};

/* Export a GPU BAR1/VRAM window as a mainline Linux dma-buf for P2PDMA
 * (ConnectX RDMA NICs, NVMe GPUDirect Storage, PCIe FPGAs). */
struct dma_buf *nv_rs_dmabuf_export_bar1(struct pci_dev *pdev,
                                         u64 bar1_offset,
                                         u64 size);

/* Export a GPU BAR1/VRAM window directly as a userspace dma-buf file descriptor
 * (used by stock-ABI NV_ESC_EXPORT_TO_DMABUF_FD / 0xd9). */
int nv_rs_dmabuf_export_bar1_fd(struct pci_dev *pdev,
                                u64 bar1_offset,
                                u64 size);

/* GPUDirect RDMA P2P page-table helpers over GPU BAR1 physical bus addresses. */
int nv_rs_p2p_get_pages(struct pci_dev *pdev,
                        u64 bar1_offset,
                        u64 length,
                        struct nv_rs_p2p_page_table **page_table);
int nv_rs_p2p_put_pages(struct nv_rs_p2p_page_table *page_table);
int nv_rs_p2p_free_page_table(struct nv_rs_p2p_page_table *page_table);

#endif
