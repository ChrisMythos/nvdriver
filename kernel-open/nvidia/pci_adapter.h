/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_PCI_ADAPTER_H
#define NV_RS_PCI_ADAPTER_H
#ifndef NV_RS_PCI_HOST_FIXTURE
#include <linux/types.h>
#endif
struct pci_dev;
struct device;
struct nv_rs_pci;
/* Called only by this driver's PCI probe, after Linux has assigned ownership.
 * Does not initialize engines or claim CUDA readiness. */
int nv_rs_pci_open(struct pci_dev *pdev, struct nv_rs_pci **out);
bool nv_rs_pci_get(struct nv_rs_pci *pci);
void nv_rs_pci_put(struct nv_rs_pci *pci);
struct device *nv_rs_pci_device(struct nv_rs_pci *pci);
bool nv_rs_pci_is_removed(struct nv_rs_pci *pci);
/* Internal mapping metadata only. Caller retains the PCI lease throughout use;
 * mapped is this driver's kernel mapping, never a userspace-visible address. */
int nv_rs_pci_bar0_info(struct nv_rs_pci *,u64 *mapped,u64 *physical,u64 *bytes);
struct nv_rs_pci_gsp_info {
    u64 bars[3]; /* Linux PCI resources 0, 1, and 3. */
    u32 pci_identity[3]; /* Device/vendor, subsystem device/vendor, revision. */
    u32 host_page_bytes;
    u64 max_user_va;
    u32 pcie_device_control2;
    u32 pcie_link_cap;
};
int nv_rs_pci_gsp_info(struct nv_rs_pci *pci, struct nv_rs_pci_gsp_info *info);
/* GPU and root-port PCIe LNKCAP, LNKCTL | LNKSTA << 16 (regs[4]); 0 where unreadable. */
int nv_rs_pci_link_regs(struct nv_rs_pci *pci, u32 *regs);
/* Caller quiesces engines/IRQs first; leases retain OS resources until drained. */
void nv_rs_pci_mark_removed(struct nv_rs_pci *pci);
int nv_rs_pci_power_get(struct nv_rs_pci *pci);
void nv_rs_pci_power_put(struct nv_rs_pci *pci);
int nv_rs_pci_negotiate_dma(struct nv_rs_pci *pci, unsigned int bits);
int nv_rs_pci_dma_acquire(struct nv_rs_pci *pci, unsigned int bits);
int nv_rs_pci_widen_dma(struct nv_rs_pci *pci, unsigned int bits);
void nv_rs_pci_dma_release(struct nv_rs_pci *pci);
int nv_rs_pci_bus_master(struct nv_rs_pci *pci, bool enable);
/* After device engines have stopped, verify bus mastering off and wait for
 * PCIe transactions. Caller prevents other users from starting DMA. */
int nv_rs_pci_quiesce_dma(struct nv_rs_pci *pci);
/* Process-context metadata lookup only; acquires/releases the target PCI ref.
 * Inputs stay wide until validated, before PCI_DEVFN can truncate them. */
int nv_rs_pci_function_present(struct nv_rs_pci *pci, u32 domain, u32 bus,
                               u32 slot, u32 function, bool *present);
/* Read-only target config access. Missing target is ENOENT, disconnected owner
 * or target ENODEV, PCI read failure EIO. A successful ffffffff is a value. */
int nv_rs_pci_read_config32(struct nv_rs_pci *pci, u32 domain, u32 bus,
                           u32 slot, u32 function, u32 offset, u32 *value);
int nv_rs_pci_bar2_map(struct nv_rs_pci *pci, u64 bytes);
void nv_rs_pci_bar2_unmap(struct nv_rs_pci *pci);
int nv_rs_pci_bar2_read32(struct nv_rs_pci *pci, u64 offset, u32 *value);
int nv_rs_pci_bar2_write32(struct nv_rs_pci *pci, u64 offset, u32 value);
int nv_rs_pci_bar1_bytes(struct nv_rs_pci *pci, u64 *bytes);
int nv_rs_pci_bar1_map(struct nv_rs_pci *pci, u64 offset, u64 bytes);
void nv_rs_pci_bar1_unmap(struct nv_rs_pci *pci);
int nv_rs_pci_bar1_read32(struct nv_rs_pci *pci, u64 offset, u32 *value);
int nv_rs_pci_bar1_write32(struct nv_rs_pci *pci, u64 offset, u32 value);
/* A persistent write-combined BAR1 range of its own (not the bar1 slot above),
 * for zeroing video memory: the caller flushes the PRAMIN window at bar0_flush. */
int nv_rs_pci_bar1_int_map(struct nv_rs_pci *pci, u64 offset, u64 bytes);
void nv_rs_pci_bar1_int_unmap(struct nv_rs_pci *pci);
int nv_rs_pci_bar1_int_zero(struct nv_rs_pci *pci, u64 offset, u64 bytes, u64 bar0_flush);
/* Zeroes client video memory in that range without holding the access mutex
 * across the stores (the caller holds the RM API node's lock, which keeps the
 * mapping alive); *nonzero counts pieces whose read back was not zero. */
int nv_rs_pci_bar1_int_zero_client(struct nv_rs_pci *pci, u64 offset, u64 bytes, u64 *nonzero);
/* One word of that mapping, without the access mutex (the R620 UVM kernel channel's GPPut store and dummy BAR1
 * read, managed plan S2 step B); the caller keeps the mapping alive (see pci_adapter.c). */
int nv_rs_pci_bar1_int_read32_irq(struct nv_rs_pci *pci, u64 offset, u32 *value);
int nv_rs_pci_bar1_int_write32_irq(struct nv_rs_pci *pci, u64 offset, u32 value);
int nv_rs_pci_read32(struct nv_rs_pci *pci, u64 offset, u32 *value);
int nv_rs_pci_write32(struct nv_rs_pci *pci, u64 offset, u32 value);
int nv_rs_pci_bar0_fill32(struct nv_rs_pci *pci, u64 offset, u32 value, u32 count);
/* Hardirq callers hold a PCI lease; close/synchronize IRQs before remove.
 * No sleeping or register-RMW serialization is provided by these primitives. */
int nv_rs_pci_read32_irq(struct nv_rs_pci *pci, u64 offset, u32 *value);
int nv_rs_pci_write32_irq(struct nv_rs_pci *pci, u64 offset, u32 value);
unsigned long nv_rs_pci_timer_irq_lock(struct nv_rs_pci *pci);
void nv_rs_pci_timer_irq_unlock(struct nv_rs_pci *pci, unsigned long flags);
unsigned long nv_rs_pci_fifo_irq_lock(struct nv_rs_pci *pci);
void nv_rs_pci_fifo_irq_unlock(struct nv_rs_pci *pci, unsigned long flags);
void nv_rs_pci_context_wc_flush(void);
unsigned long nv_rs_pci_context_irq_lock(struct nv_rs_pci *pci);
void nv_rs_pci_context_irq_unlock(struct nv_rs_pci *pci, unsigned long flags);
unsigned long nv_rs_pci_pmu_mutex_lock(struct nv_rs_pci *pci);
void nv_rs_pci_pmu_mutex_unlock(struct nv_rs_pci *pci, unsigned long flags);
unsigned long nv_rs_pci_pmu_dmem_lock(struct nv_rs_pci *pci);
void nv_rs_pci_pmu_dmem_unlock(struct nv_rs_pci *pci, unsigned long flags);
int nv_rs_pci_flush32(struct nv_rs_pci *pci, u64 offset, u32 *value);
#endif
