// SPDX-License-Identifier: MIT
/* Character-device adapter for /dev/nvidia-rs-uvm. User memory is copied here;
 * all UVM ioctl and VA-space rules live in Rust (src/nvidia/src/uvm). */
#include <linux/delay.h>
#include <linux/device.h>
#include <linux/dma-mapping.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/dma-mapping.h>
#include <linux/hashtable.h>
#include <linux/miscdevice.h>
#include <linux/version.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/uaccess.h>
#include <linux/version.h>
#include <linux/vmalloc.h>
#include <linux/workqueue.h>
#ifdef CONFIG_COMPAT
#include <linux/compat.h>
#endif
#include "gpu_owner.h"
#include "rmapi_node.h"
#include "uvm_node.h"

#define NV_RS_UVM_MIGRATE 0x33
#define NV_RS_UVM_MIGRATE_RANGE_GROUP 0x35
#define NV_RS_UVM_MM_INITIALIZE 0x4b
/* 620.73.04 only (uvm_ioctl.h:939-956): sizeof(UVM_QUERY_RESIDENCY_PARAMS) 0x50, numSamples at 0x20,
 * pageAddresses at 0x28, pageStatus at 0x30. */
#define NV_RS_UVM_QUERY_RESIDENCY 0x51
#define NV_RS_UVM_QUERY_RESIDENCY_SIZE 0x50

/* NV_PROCESSOR_UUID_CPU_DEFAULT (nvidia-uvm/nvCpuUuid.c:26-33). */
static const u8 nv_rs_uvm_cpu_uuid[16] = {
    0xa6, 0x5e, 0x0f, 0x4e, 0xd7, 0xd4, 0x7b, 0xa2,
    0x50, 0x47, 0x41, 0x2c, 0x14, 0x2a, 0x77, 0x73,
};

/* UVM_QUERY_RESIDENCY's sample arrays (ResidencySamples in src/nvidia/kernel/uvm_node.rs). */
struct nv_rs_uvm_residency_samples {
    u64 *addresses;
    s32 *status;
    u64 count;
    u32 result; /* 0 copied, 1 an allocation failed, 2 a copy faulted */
};

extern size_t nv_rs_uvm_file_size(void);
extern size_t nv_rs_uvm_file_align(void);
extern int nv_rs_uvm_file_init(void *file);
extern int nv_rs_uvm_set_client_abi(u32 rm_api);
extern int nv_rs_uvm_route_size(u32 command, size_t *size);
extern int nv_rs_uvm_route_status_offset(u32 command, size_t *offset);
extern int nv_rs_uvm_file_ioctl(void *file, u32 command, u8 *block, size_t length,
                                bool mm_same, void *mm_other,
                                const struct nv_rs_uvm_residency_samples *residency,
                                bool mmap_locked);
extern int nv_rs_uvm_file_mmap(void *file, void *vma, u64 start, u64 end,
                               u64 offset, bool shared_rw, bool same_mm, u32 *tracked_out);
extern void nv_rs_uvm_file_vma_closed(void *file, u64 start, u64 end, bool tracked);
extern int nv_rs_uvm_file_teardown_stop(void *file, u64 start, bool rm_held);
extern int nv_rs_uvm_file_vma_split(void *file, u64 boundary);
extern int nv_rs_uvm_file_cpu_fault(void *file, void *vma, u64 addr, bool write, bool mkwrite);
extern bool nv_rs_uvm_cpu_fault_lock_free(void);
extern void nv_rs_uvm_r620_resolve_mode(void);
extern int nv_rs_uvm_set_managed_mode(u32 mode, u32 sys2m);
extern void nv_rs_uvm_managed_counters(u64 *out, u32 n);
extern void nv_rs_uvm_file_release(void *file);
extern void nv_rs_uvm_node_cleanup(void);
extern u32 nv_rs_uvm_service_replayable_faults(u32 *pages_mapped_out, u32 *replays_out,
                                               u32 *cancelled_gpu_id_out,
                                               u64 *cancelled_inst_ptr_out,
                                               u64 *cancelled_va_out);

static DEFINE_MUTEX(nv_rs_uvm_lock);
/* rmapi_node.c's lock, taken BEFORE nv_rs_uvm_lock where GPU state changes: UVM calls reach the RM objects of a GPU
 * run by GSP-RM (src/nvidia/kernel/gsp_route.rs) and GSP-RM's RPC channel, which the RM API node uses under its lock.
 * The RM API node pins user pages under its lock (nv_rs_rmapi_os_lock_user_pages: rmapi -> mmap_lock), and the kernel
 * calls our .mmap / vm_ops->close under mmap_lock (mmap_lock -> uvm), so taking the UVM lock first and then the RM API
 * lock (uvm -> rmapi) closes a cycle that lockdep reports and that deadlocks a multi-threaded CUDA process. Order:
 * rmapi, then uvm; the fault worker trylocks both in that order too. */
void nv_rs_rmapi_node_lock(void);
int nv_rs_rmapi_node_trylock(void);
void nv_rs_rmapi_node_unlock(void);
/* Managed memory (cudaMallocManaged) mode, read once at load (managed plan, nvdriver-work/notes/managed-plan.json).
 * 0: eager 4 KiB path. 1 (stage S1, R620 GPU only): order-9 chunks, block GPU PTEs, CPU fault insert, per-file
 * address_space. 2 (stage S4b, default since 2026-12-09): lazy O(1) mmap into sysmem, requires uvm_r620_faults=3.
 * 3 (stage S5, opt-in): VRAM residency with UvmPmmPool + CE migration (requires uvm_r620_faults=3 and
 * uvm_r620_vram_cap_mb >= 2, else downgrades fail-safe to mode 2 or 1).
 * 4 (stage S6, opt-in): mode 3 + bounded LRU VRAM eviction on oversubscription & thrashing heuristics (CPU pin /
 * remote SYS mapping on rapid CPU<->GPU ping-pong). */
static unsigned int uvm_managed = 2;
module_param(uvm_managed, uint, 0444);
MODULE_PARM_DESC(uvm_managed,
                 "Managed memory mode: 0 eager 4 KiB, 1 block chunks (R620), 2 lazy sysmem (default), 3 VRAM residency + CE migration (S5), 4 + LRU eviction & thrashing heuristics (S6, opt-in)");
/* uvm_managed=3/4 (stages S5/S6): cap in MiB for the per-GPU UvmPmmPool of 2 MiB VRAM chunks (rounded down to 2 MiB
 * chunks; 0 disables VRAM grants and downgrades uvm_managed=3/4 cleanly to mode 2). Default 4096 MiB. */
static unsigned int uvm_r620_vram_cap_mb = 4096;
module_param(uvm_r620_vram_cap_mb, uint, 0444);
MODULE_PARM_DESC(uvm_r620_vram_cap_mb,
                 "uvm_managed=3/4 (S5/S6): VRAM pool cap in MiB (2 MiB chunks; 0 disables VRAM grants and downgrades to mode 2; default 4096)");

u32 nv_rs_uvm_r620_vram_cap_mb(void);
u32 nv_rs_uvm_r620_vram_cap_mb(void)
{
    return uvm_r620_vram_cap_mb;
}
/* uvm_managed=1: write a 2 MiB sysmem PTE for a full block whose chunk is 2 MiB contiguous and aligned (1, default) or
 * 4 KiB PTEs only (0, the fallback if 2 MiB SYS_COH PTEs misbehave on the GPU). */
static unsigned int uvm_managed_sys2m = 1;
module_param(uvm_managed_sys2m, uint, 0444);
MODULE_PARM_DESC(uvm_managed_sys2m,
                 "uvm_managed=1: 2 MiB sysmem PTEs for full 2 MiB-aligned chunks (1, default) or 4 KiB only (0)");

/* The R620 UVM kernel copy-engine channel (managed plan S2, src/nvidia/kernel/ga10x_uvmch.rs), read by Rust through
 * nv_rs_uvm_r620_kchan(): 0 never builds it, so the module behaves as without it; 1 builds it at the R620
 * GPU's first UVM_REGISTER_GPU and self-tests it; 2 the same, and (plan step C) pushes the managed path's TLB
 * invalidates on it (MEM_OP, waited for), falling back to the runtime worker's invalidate when a push does not
 * complete; this is the default since 2026-12-03 (RTX 4090 runs 046, 047). Any other value counts as 0. */
static unsigned int uvm_r620_kchan = 2;
module_param(uvm_r620_kchan, uint, 0444);
MODULE_PARM_DESC(uvm_r620_kchan,
                 "R620 UVM kernel CE channel: 0 never, 1 build and self-test, 2 also route managed invalidates (default)");

u32 nv_rs_uvm_r620_kchan(void);
u32 nv_rs_uvm_r620_kchan(void)
{
    return uvm_r620_kchan;
}

/* Debug only (managed plan S2 hardware validation, "Injected fault"), read through nv_rs_uvm_r620_kchan_hang(): with
 * uvm_r620_kchan 1 or 2, 1 pushes one host semaphore acquire that nothing satisfies right after the channel's self-test
 * passed, once per session, so its 4 s wait must leave the channel Invalid and quarantined with the system stable
 * (the managed path then keeps the runtime worker's invalidates). 0 (default) never. Any other value counts as 0. */
static unsigned int uvm_r620_kchan_hang;
module_param(uvm_r620_kchan_hang, uint, 0444);
MODULE_PARM_DESC(uvm_r620_kchan_hang,
                 "Debug: 1 hangs the R620 UVM kernel channel once after its self-test (Invalid expected), 0 never");

u32 nv_rs_uvm_r620_kchan_hang(void);
u32 nv_rs_uvm_r620_kchan_hang(void)
{
    return uvm_r620_kchan_hang;
}

/* The R620 GPU's replayable MMU fault buffer (managed plan S3, src/nvidia/kernel/uvm_r620.rs), read by Rust through
 * nv_rs_uvm_r620_faults(): 0 (default) never touches anything of it, so the module behaves as without it; 1 probes it
 * at the session's first UVM_REGISTER_GPU of the R620 GPU (GMMU_GET_STATIC_INFO and the kernel interrupt table on
 * GSP-RM's internal client, then CPU reads of the VF GET/PUT/PAGE_FAULT_CTRL and replayable leaf registers), and notes
 * the instance fields of every retained channel; nothing is registered and the CPU writes no register. Not read-only
 * on the GPU: GSP-RM answers GMMU_GET_STATIC_INFO with the _SET_DEFAULT read-modify-write of both fault buffers'
 * MMU_FAULT_BUFFER_SIZE registers (kern_gmmu.c:3181-3186, kern_gmmu_tu102.c:548-566), the write stock CPU-RM triggers
 * once per GSP boot (kern_gmmu.c:165-191); here once per R620 session, at the first UVM_REGISTER_GPU. 2 (step S3b)
 * probes as 1 does, then, once the UVM kernel channel (uvm_r620_kchan >= 1) is Ready, registers the buffer with
 * GSP-RM (REGISTER_FAULT_BUFFER 0x20800a9b), services it cancel-only with the poller below (cancels and replays pushed
 * on the UVM kernel channel; managed ranges stay eagerly mapped, so they never fault), and unregisters it
 * (0x20800a9c) at the GPU's last UVM release or the session's end; any failure leaves it unregistered. 3 (managed plan
 * stage S4a, opt-in) is 2 plus servicing: a replayable fault inside a managed block of the faulting VA space's owner
 * gets that block mapped in that page tree (system memory, as it is resident), a pushed MEM_OP invalidate and the
 * replay; the non-replayable client shadow buffer is registered (0x20800a9d) and its CE/PBDMA faults are serviced the
 * same way, the faulted channel cleared through its CHRAM register and the runlist doorbell; CPU faults of managed
 * ranges take nv_rs_uvm_managed_sem and the block mutex instead of nv_rs_uvm_lock. 3 needs uvm_managed 1 or 2 and
 * uvm_r620_kchan=2, else it runs as 2 (noted once); with uvm_managed=2 (stage S4b) it also gives a lazy block its
 * zeroed backing on a GPU's first touch. Any other value counts as 0. Default 3 since 2026-12-09, with uvm_managed=2
 * (RTX 4090 runs 054, 055, 056c, 057). */
static unsigned int uvm_r620_faults = 3;
module_param(uvm_r620_faults, uint, 0444);
MODULE_PARM_DESC(uvm_r620_faults,
                 "R620 fault buffers: 0 never, 1 probe, 2 register + cancel-only, 3 service managed faults (default)");

u32 nv_rs_uvm_r620_faults(void);
u32 nv_rs_uvm_r620_faults(void)
{
    return uvm_r620_faults;
}

u32 nv_rs_uvm_managed_param(void);
u32 nv_rs_uvm_managed_param(void)
{
    return uvm_managed;
}

/* Debug only (managed plan S4a hardware validation): with uvm_r620_faults=3 servicing, 1 makes UVM_MIGRATE to the CPU
 * really clear the R620 GPU's PTEs of the managed blocks it covers (a pushed downgrade invalidate), so the next GPU
 * access faults and is serviced while mapping otherwise stays eager. 0 (default) keeps the S1 behaviour (the GPU keeps
 * its mappings, managed plan hazard H3). Any other value counts as 0; without mode 3 servicing it does nothing (noted
 * once). */
static unsigned int uvm_r620_test_revoke;
module_param(uvm_r620_test_revoke, uint, 0444);
MODULE_PARM_DESC(uvm_r620_test_revoke,
                 "Debug: 1 makes UVM_MIGRATE to the CPU clear R620 GPU PTEs (needs uvm_r620_faults=3), 0 never");

u32 nv_rs_uvm_r620_test_revoke(void);
u32 nv_rs_uvm_r620_test_revoke(void)
{
    return uvm_r620_test_revoke == 1;
}

/* Managed plan S7: R620 hardware fault-buffer interrupt delivery (src/nvidia/kernel/uvm_r620.rs,
 * src/nvidia/src/uvm/r620_irq.rs), read by Rust through nv_rs_uvm_r620_fault_irq():
 * - 0: adaptive delayed-work polling (r620_poll), zero PCI IRQ allocation, zero CPU_INTR_* writes.
 * - 1 (default): direct single-MSI hardware IRQ on stall vector 0x40 (leaf 2 bit 0, subtree 1) + separate NR work
 *      item, with automatic storm-breaker fallback to adaptive polling.
 * - 2: read-only S7a diagnostic probe (dumps CPU_INTR_TOP/LEAF, subtreeMap, MC_ENGINE_IDX_GSP and PCI IRQ
 *      capabilities; zero register writes, keeps adaptive polling active).
 * Any other value counts as 0. */
static unsigned int uvm_r620_fault_irq = 1;
module_param(uvm_r620_fault_irq, uint, 0444);
MODULE_PARM_DESC(uvm_r620_fault_irq,
                 "R620 fault IRQ delivery (S7): 0 adaptive polling, 1 hardware IRQ + fallback (default), 2 read-only S7a probe");

u32 nv_rs_uvm_r620_fault_irq(void);
u32 nv_rs_uvm_r620_fault_irq(void)
{
    return uvm_r620_fault_irq;
}

/* The managed plan S4a lock split (src/nvidia/src/uvm/lock_order.rs has the whole order and every path).
 * - nv_rs_uvm_managed_sem covers the lifetime of the managed ranges and the page trees (MANAGED_RANGES, PAGE_TREES in
 *   uvm_node.rs): writers are .mmap, the closes, page-tree create and destroy, the file's release and unload; readers
 *   are the fault servicer, CPU faults and UVM_MIGRATE. It comes after nv_rs_uvm_lock and the fault service mutex.
 * - 64 hashed block mutexes (stock's va_block->lock) under it, one block at a time: a block's mapping in a tree, its
 *   revoke and its CPU insert are serialized.
 * - nv_rs_uvm_pt_mutex, a leaf, around every mutation of a page tree and every reader of PAGE_TREES or a tree's pages:
 *   a KernelVec push may move the buffer. Only the UVM channel's producer and the DMA leaves come after it.
 * No GSP-RM RPC and no runtime-worker request is made under a block mutex or pt_lock, and no RPC under managed_sem.
 * The servicer takes managed_sem for reading only and never nv_rs_uvm_lock, the RM API lock or the worker. */
static DECLARE_RWSEM(nv_rs_uvm_managed_sem);
#define NV_RS_UVM_BLOCK_LOCKS 64
static struct mutex nv_rs_uvm_block_mutex[NV_RS_UVM_BLOCK_LOCKS];
static DEFINE_MUTEX(nv_rs_uvm_pt_mutex);

void nv_rs_uvm_managed_down_read(void);
void nv_rs_uvm_managed_down_read(void)
{
    down_read(&nv_rs_uvm_managed_sem);
}

void nv_rs_uvm_managed_up_read(void);
void nv_rs_uvm_managed_up_read(void)
{
    up_read(&nv_rs_uvm_managed_sem);
}

void nv_rs_uvm_managed_down_write(void);
void nv_rs_uvm_managed_down_write(void)
{
    down_write(&nv_rs_uvm_managed_sem);
}

void nv_rs_uvm_managed_up_write(void);
void nv_rs_uvm_managed_up_write(void)
{
    up_write(&nv_rs_uvm_managed_sem);
}

void nv_rs_uvm_block_lock(u32 index);
void nv_rs_uvm_block_lock(u32 index)
{
    mutex_lock(&nv_rs_uvm_block_mutex[index % NV_RS_UVM_BLOCK_LOCKS]);
}

int nv_rs_uvm_block_trylock(u32 index);
int nv_rs_uvm_block_trylock(u32 index)
{
    return mutex_trylock(&nv_rs_uvm_block_mutex[index % NV_RS_UVM_BLOCK_LOCKS]);
}

void nv_rs_uvm_block_unlock(u32 index);
void nv_rs_uvm_block_unlock(u32 index)
{
    mutex_unlock(&nv_rs_uvm_block_mutex[index % NV_RS_UVM_BLOCK_LOCKS]);
}

void nv_rs_uvm_pt_lock(void);
void nv_rs_uvm_pt_lock(void)
{
    mutex_lock(&nv_rs_uvm_pt_mutex);
}

void nv_rs_uvm_pt_unlock(void);
void nv_rs_uvm_pt_unlock(void)
{
    mutex_unlock(&nv_rs_uvm_pt_mutex);
}

/* The UVM kernel channel's ring producer (stock serializes a channel's pushes with its pool lock,
 * channel_pool_lock in uvm_channel_end_push, uvm_channel.c:1495-1601): held across one push's begin, methods and
 * submit, and across each progress update. Its holders may hold the RM API node lock, mmap_lock and nv_rs_uvm_lock,
 * all taken before it (order: rmapi -> mmap_lock -> uvm -> kchan): the build and self-test under rmapi + uvm, the
 * managed invalidates of uvm_r620_kchan=2 under mmap_lock + uvm (.mmap, vm_ops->open/close) or rmapi + uvm (ioctls,
 * release), the session's end and the RC delivery under rmapi alone. It is never held across a sleep, an RPC or a
 * runtime-worker request (a wait takes it per poll only), and nothing but one leaf is taken under it: the DMA
 * adapter's context mutex, for the live work-submit token that callers holding the RM API node lock read before each
 * doorbell (stock reads the token before every doorbell, uvm_channel.h:776-792); the managed invalidates ring with the
 * token read at the build and take nothing under it. So every holder is in process context and no cycle runs through
 * it. */
static DEFINE_MUTEX(nv_rs_uvm_kchan_mutex);

void nv_rs_uvm_kchan_lock(void);
void nv_rs_uvm_kchan_lock(void)
{
    mutex_lock(&nv_rs_uvm_kchan_mutex);
}

void nv_rs_uvm_kchan_unlock(void);
void nv_rs_uvm_kchan_unlock(void)
{
    mutex_unlock(&nv_rs_uvm_kchan_mutex);
}

static atomic_t nv_rs_uvm_fault_poll_active = ATOMIC_INIT(0);
static void nv_rs_uvm_fault_work_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_rs_uvm_fault_work, nv_rs_uvm_fault_work_fn);
static const struct file_operations nv_rs_uvm_fops;

/* Coherent zeroed 4 KiB sysmem page helpers for the 5-level GV100 GPU page-table tree
 * and UVM semaphore pools, plus 16 KiB contiguous ring for GV100 replayable faults. */
void *nv_rs_uvm_dev_get(u32 gpu_id);
void nv_rs_uvm_dev_put(void *dev_ptr);
int nv_rs_uvm_alloc_pt_page_for_dev(void *dev_ptr, u64 *dma_out, void **cpu_out);
void nv_rs_uvm_free_pt_page_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr);
int nv_rs_uvm_alloc_pt_page(u64 *phys_out, void **cpu_out);
void nv_rs_uvm_free_pt_page(void *cpu_ptr);
int nv_rs_uvm_alloc_fault_ring(u32 gpu_id, u64 *dma_out, void **cpu_out,
                               void **dev_out, u32 *entries_out);
void nv_rs_uvm_free_fault_ring(void *dev_ptr, void *cpu_ptr, u64 dma_addr);
u64 nv_rs_uvm_cpu_to_phys(void *cpu_ptr);
u64 nv_rs_uvm_cpu_to_dma(u32 gpu_id, void *cpu_ptr);
void nv_rs_uvm_fault_poll_start(void);
void nv_rs_uvm_fault_poll_stop(void);
void nv_rs_uvm_write64(void *cpu_ptr, u32 offset, u64 val);
u64 nv_rs_uvm_read64(const void *cpu_ptr, u32 offset);
void nv_rs_uvm_write32(void *cpu_ptr, u32 offset, u32 val);
int nv_rs_uvm_insert_page(void *vma_ptr, u64 addr, void *cpu_ptr);
void *nv_rs_uvm_chunk_alloc(u32 order);
void *nv_rs_uvm_chunk_alloc_flags(u32 order, bool account);
void *nv_rs_uvm_chunk_alloc_ex(u32 order, bool account, bool zero);
void nv_rs_uvm_chunk_zero_pages(void *chunk, bool array, u32 first, u32 count);
void nv_rs_uvm_chunk_free(void *kva);
int nv_rs_uvm_chunk_dma_map(void *dev_ptr, u32 gpu_id, void *kva, u64 size, u64 *dma_out);
int nv_rs_uvm_insert_pages(void *vma_ptr, u64 window_va, void *chunk, bool array, u32 first, u32 count,
                           u64 upgrade_va);
int nv_rs_uvm_insert_pages_mm(void *mapping_ptr, u64 window_va, void *chunk, bool array, u32 first, u32 count);
void *nv_rs_uvm_vma_mapping(void *vma_ptr);
void nv_rs_uvm_unmap_cpu_range(void *mapping_ptr, u64 offset, u64 len);
void *nv_rs_uvm_kvzalloc(size_t size);
void nv_rs_uvm_kvfree(void *ptr);
int nv_rs_uvm_page_nid(void *cpu_ptr);
unsigned int nv_rs_uvm_nr_node_ids(void);

static void nv_rs_uvm_fault_work_fn(struct work_struct *work)
{
    u32 mapped = 0;
    u32 replays = 0;
    u32 raw = 0;
    u32 cancelled_gpu_id = 0;
    u64 cancelled_inst_ptr = 0;
    u64 cancelled_va = 0;
    (void)work;
    if (!atomic_read(&nv_rs_uvm_fault_poll_active))
        return;
    /* only tried: the RM API side may stop this worker while it holds the lock (same order as elsewhere) */
    if (nv_rs_rmapi_node_trylock()) {
        u32 chid = 0, tsg_id = 0, diag[3] = {0, 0, 0}, notified = 0;
        if (mutex_trylock(&nv_rs_uvm_lock)) {
            raw = nv_rs_uvm_service_replayable_faults(&mapped, &replays,
                                                      &cancelled_gpu_id,
                                                      &cancelled_inst_ptr,
                                                      &cancelled_va);
            mutex_unlock(&nv_rs_uvm_lock);
        }
        if (cancelled_inst_ptr != 0) {
            extern u32 nv_rs_rmapi_rc_recover_fault(u32 gpu_id, u64 inst_ptr, u32 xid_code,
                                                    u32 *ch_out, u32 *tsg_out, u32 *diag_out);
            notified = nv_rs_rmapi_rc_recover_fault(cancelled_gpu_id, cancelled_inst_ptr,
                                                    31, &chid, &tsg_id, diag);
        }
        nv_rs_rmapi_node_unlock();
        if (raw > 0) {
            pr_info("nvidia_rs: UVM replayable fault batch serviced: raw=%u mapped=%u replays=%u\n",
                    raw, mapped, replays);
        }
        if (cancelled_inst_ptr != 0) {
            pr_err("NVRM: Xid (PCI:%04x:%02x:%02x.0): 31, pid=%d, name=%s, Channel %08x, TSG %u, FaultVA 0x%llx (inst=0x%llx notified=%u gr_st=0x%x ctx=0x%x eng=0x%x)\n",
                   (cancelled_gpu_id >> 16) & 0xffffu, (cancelled_gpu_id >> 8) & 0xffu,
                   cancelled_gpu_id & 0xffu, task_pid_nr(current), current->comm,
                   chid, tsg_id, (unsigned long long)cancelled_va,
                   (unsigned long long)cancelled_inst_ptr, notified,
                   diag[0], diag[1], diag[2]);
        }
    }
    if (atomic_read(&nv_rs_uvm_fault_poll_active))
        schedule_delayed_work(&nv_rs_uvm_fault_work, 1);
}

void nv_rs_uvm_fault_poll_start(void)
{
    atomic_set(&nv_rs_uvm_fault_poll_active, 1);
    schedule_delayed_work(&nv_rs_uvm_fault_work, 1);
}

void nv_rs_uvm_fault_poll_stop(void)
{
    atomic_set(&nv_rs_uvm_fault_poll_active, 0);
    cancel_delayed_work_sync(&nv_rs_uvm_fault_work);
}

/* The R620 replayable fault buffer's poller (managed plan S3 step b, uvm_r620_faults=2; src/nvidia/kernel/uvm_r620.rs).
 * Stock services the buffer in a bottom half that the interrupt's top half schedules while faults are pending
 * (uvm_gpu_isr.c:86-120, 592-623), holding the GPU's replayable service_lock for the whole pass; this driver owns no
 * interrupt for it (managed plan U11), so a delayed work polls for the registration's whole life (started after the
 * REGISTER, stopped before the UNREGISTER). It is not the GV100 poller above and never runs on that path.
 *
 * The interval is adaptive (src/nvidia/src/uvm/r620_poll.rs, a bounded deviation that approximates the interrupt's
 * latency until plan stage S7 delivers it): the pass answers when the work runs next. At once after a pass that
 * fetched entries (requeued with no delay); after an empty pass within about 2 ms of the last one that fetched any, a
 * usleep_range of 20-30 us in this work item with the service mutex dropped, then requeued with no delay; otherwise
 * after one jiffy, as before, so an idle registration costs what it did. The short sleep is taken in the work item
 * itself rather than from an hrtimer or a kthread: an hrtimer callback cannot take the service mutex, so it would only
 * queue this work and add a second object whose re-arm races poll_stop, and a kthread would add a creation failure
 * under the RM API node lock and a task to stop at module unload. Here poll_stop's cancel_delayed_work_sync stays the
 * whole teardown: it waits for a running pass and its sleep (at most 30 us more), and the work requeues itself only
 * while active, so nothing of the poller runs after it returns.
 *
 * nv_rs_uvm_r620_fault_mutex is stock's service_lock: the pass holds it and, per push and per poll, takes only the UVM
 * kernel channel's producer (nv_rs_uvm_kchan_mutex) under it (mode 3's block service also managed_sem for reading, a
 * block mutex and pt_lock); it never takes the RM API node lock, nv_rs_uvm_lock,
 * mmap_lock or a runtime-worker request. The channel registrations and releases and the GPU VA space teardowns (RM
 * API node lock + nv_rs_uvm_lock) take it after those to edit the instance table and flush the buffers (in mode 3 the
 * non-replayable drain also takes what the poller's pass takes: managed_sem for reading, a block mutex, pt_lock),
 * waiting for a pass to end; an RM free of a channel or client (RM API node lock only) takes it to drop the channel
 * from the table and pushes nothing; no RPC is sent under it. Order: rmapi -> mmap_lock -> uvm -> r620 fault service
 * -> managed_sem -> block -> pt_lock -> kchan -> ctx->lock. The poll is stopped (cancel_delayed_work_sync) without the
 * service mutex held. */
static DEFINE_MUTEX(nv_rs_uvm_r620_fault_mutex);
static atomic_t nv_rs_uvm_r620_fault_active = ATOMIC_INIT(0);
static void nv_rs_uvm_r620_fault_work_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_rs_uvm_r620_fault_work, nv_rs_uvm_r620_fault_work_fn);
extern u32 nv_rs_uvm_r620_fault_service(void);

/* nv_rs_uvm_r620_fault_service's answer (r620_poll::NextPoll::encode): 0 a jiffy, 1 at once, this flag | us a short
 * sleep first (r620_poll::POLL_SHORT_FLAG); the sleep's slack is r620_poll::SHORT_POLL_SLACK_US. */
#define NV_RS_R620_POLL_SHORT 0x80000000u
#define NV_RS_R620_POLL_SLACK_US 10u

static void nv_rs_uvm_r620_fault_work_fn(struct work_struct *work)
{
    u32 next;
    u32 us;

    (void)work;
    if (!atomic_read(&nv_rs_uvm_r620_fault_active))
        return;
    mutex_lock(&nv_rs_uvm_r620_fault_mutex);
    next = nv_rs_uvm_r620_fault_service();
    mutex_unlock(&nv_rs_uvm_r620_fault_mutex);
    if (next & NV_RS_R620_POLL_SHORT) {
        /* the service mutex is not held across the sleep */
        us = next & ~NV_RS_R620_POLL_SHORT;
        if (us != 0 && atomic_read(&nv_rs_uvm_r620_fault_active))
            usleep_range(us, us + NV_RS_R620_POLL_SLACK_US);
    }
    if (atomic_read(&nv_rs_uvm_r620_fault_active))
        schedule_delayed_work(&nv_rs_uvm_r620_fault_work, next != 0 ? 0 : 1);
}

void nv_rs_uvm_r620_fault_lock(void);
void nv_rs_uvm_r620_fault_lock(void)
{
    mutex_lock(&nv_rs_uvm_r620_fault_mutex);
}

void nv_rs_uvm_r620_fault_unlock(void);
void nv_rs_uvm_r620_fault_unlock(void)
{
    mutex_unlock(&nv_rs_uvm_r620_fault_mutex);
}

void nv_rs_uvm_r620_fault_poll_start(void);
void nv_rs_uvm_r620_fault_poll_start(void)
{
    atomic_set(&nv_rs_uvm_r620_fault_active, 1);
    schedule_delayed_work(&nv_rs_uvm_r620_fault_work, 1);
}

/* Synchronous: a pass in progress and its short sleep end first (the work requeues itself only while active, and
 * cancel_delayed_work_sync handles a self-requeueing work). Never called with nv_rs_uvm_r620_fault_mutex held. */
void nv_rs_uvm_r620_fault_poll_stop(void);
void nv_rs_uvm_r620_fault_poll_stop(void)
{
    atomic_set(&nv_rs_uvm_r620_fault_active, 0);
    cancel_delayed_work_sync(&nv_rs_uvm_r620_fault_work);
}

/* Managed plan S7: hardirq-safe raw spinlock (lock_order::Lock::FaultIntr, rank 11) protecting R620 fault
 * interrupt state and lock-free VF BAR0 interrupt register accesses. Strict leaf lock: never nests any other
 * lock, never sleeps, never allocates, never calls workqueue APIs or RPCs. */
static DEFINE_RAW_SPINLOCK(nv_rs_uvm_r620_intr_lock);

unsigned long nv_rs_uvm_r620_intr_lock_irqsave(void);
unsigned long nv_rs_uvm_r620_intr_lock_irqsave(void)
{
    unsigned long flags;

    raw_spin_lock_irqsave(&nv_rs_uvm_r620_intr_lock, flags);
    return flags;
}

void nv_rs_uvm_r620_intr_unlock_irqrestore(unsigned long flags);
void nv_rs_uvm_r620_intr_unlock_irqrestore(unsigned long flags)
{
    raw_spin_unlock_irqrestore(&nv_rs_uvm_r620_intr_lock, flags);
}

/* Managed plan S7: dedicated non-replayable fault work item for uvm_r620_fault_irq=1 mode, completely separate
 * from nv_rs_uvm_r620_fault_work (which remains exclusively the adaptive replayable+NR poller). Gated by a
 * normal spinlock_t (lock_order::Lock::NrWork, rank 10 — PREEMPT_RT-safe with mod_delayed_work /
 * queue_delayed_work, NEVER taken in hardirq context) to prevent any kick-vs-teardown TOCTOU requeue race. */
#ifdef NV_RS_HAVE_SYSTEM_PERCPU_WQ
#define NV_RS_SYSTEM_PERCPU_WQ system_percpu_wq
#else
#define NV_RS_SYSTEM_PERCPU_WQ system_wq
#endif
static DEFINE_SPINLOCK(nv_rs_uvm_r620_nr_lock);
static bool nv_rs_uvm_r620_nr_armed;
static void nv_rs_uvm_r620_nr_work_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_rs_uvm_r620_nr_work, nv_rs_uvm_r620_nr_work_fn);
extern u32 nv_rs_uvm_r620_nr_peek_pending(void);
extern u32 nv_rs_uvm_r620_nr_service(void);

static void nv_rs_uvm_r620_nr_work_fn(struct work_struct *work)
{
    u32 popped = 0;

    (void)work;
    spin_lock(&nv_rs_uvm_r620_nr_lock);
    if (!nv_rs_uvm_r620_nr_armed) {
        spin_unlock(&nv_rs_uvm_r620_nr_lock);
        return;
    }
    spin_unlock(&nv_rs_uvm_r620_nr_lock);

    /* Lockless RAM-only atomic peek: zero BAR0 MMIO and zero FaultService lock when empty. */
    if (nv_rs_uvm_r620_nr_peek_pending() != 0) {
        mutex_lock(&nv_rs_uvm_r620_fault_mutex);
        popped = nv_rs_uvm_r620_nr_service();
        mutex_unlock(&nv_rs_uvm_r620_fault_mutex);
    }

    spin_lock(&nv_rs_uvm_r620_nr_lock);
    if (nv_rs_uvm_r620_nr_armed)
        queue_delayed_work(NV_RS_SYSTEM_PERCPU_WQ, &nv_rs_uvm_r620_nr_work, popped ? 0 : 1);
    spin_unlock(&nv_rs_uvm_r620_nr_lock);
}

void nv_rs_uvm_r620_nr_work_start(void);
void nv_rs_uvm_r620_nr_work_start(void)
{
    spin_lock(&nv_rs_uvm_r620_nr_lock);
    nv_rs_uvm_r620_nr_armed = true;
    queue_delayed_work(NV_RS_SYSTEM_PERCPU_WQ, &nv_rs_uvm_r620_nr_work, 1);
    spin_unlock(&nv_rs_uvm_r620_nr_lock);
}

void nv_rs_uvm_r620_nr_kick(void);
void nv_rs_uvm_r620_nr_kick(void)
{
    spin_lock(&nv_rs_uvm_r620_nr_lock);
    if (nv_rs_uvm_r620_nr_armed)
        mod_delayed_work(NV_RS_SYSTEM_PERCPU_WQ, &nv_rs_uvm_r620_nr_work, 0);
    spin_unlock(&nv_rs_uvm_r620_nr_lock);
}

/* Non-blocking disarm for storm-breaker fallback inside nv_rs_irq_thread (never calls cancel_delayed_work_sync
 * from a servicer thread; any in-flight nr_work exits harmlessly without requeueing). */
void nv_rs_uvm_r620_nr_work_disarm(void);
void nv_rs_uvm_r620_nr_work_disarm(void)
{
    spin_lock(&nv_rs_uvm_r620_nr_lock);
    nv_rs_uvm_r620_nr_armed = false;
    spin_unlock(&nv_rs_uvm_r620_nr_lock);
}

/* Synchronous stop before unpublishing NR_PEEK_QUEUE and freeing the queue page. Never called with
 * nv_rs_uvm_r620_fault_mutex held or from a servicer thread. */
void nv_rs_uvm_r620_nr_work_stop(void);
void nv_rs_uvm_r620_nr_work_stop(void)
{
    spin_lock(&nv_rs_uvm_r620_nr_lock);
    nv_rs_uvm_r620_nr_armed = false;
    spin_unlock(&nv_rs_uvm_r620_nr_lock);
    cancel_delayed_work_sync(&nv_rs_uvm_r620_nr_work);
}

/* Managed plan S5: leaf spinlock_t (lock_order::Lock::VramPool, rank 10 — process/WQ only, NEVER hardirq, NEVER
 * taken under Pt) protecting UvmPmmPool, the pending VRAM release/quarantine queue, and refill work arming, plus a
 * dedicated refill/release work item queued on NV_RS_SYSTEM_PERCPU_WQ (never deprecated system_wq). The work item
 * acquires nv_rs_rmapi_node_lock (blocking) while holding ZERO UVM locks, drains pending releases/quarantines, and
 * grants up to HIGH_WATER chunks pushed under nv_rs_uvm_vram_pool_lock. */
static DEFINE_SPINLOCK(nv_rs_uvm_vram_pool_lock);
static bool nv_rs_uvm_r620_vram_refill_armed;
static void nv_rs_uvm_r620_vram_refill_work_fn(struct work_struct *work);
static DECLARE_WORK(nv_rs_uvm_r620_vram_refill_work, nv_rs_uvm_r620_vram_refill_work_fn);
extern void nv_rs_uvm_r620_vram_refill_run(void);

static void nv_rs_uvm_r620_vram_refill_work_fn(struct work_struct *work)
{
    bool armed;

    (void)work;
    spin_lock(&nv_rs_uvm_vram_pool_lock);
    armed = nv_rs_uvm_r620_vram_refill_armed;
    spin_unlock(&nv_rs_uvm_vram_pool_lock);
    if (!armed)
        return;
    nv_rs_uvm_r620_vram_refill_run();
}

void nv_rs_uvm_vram_pool_lock_acquire(void);
void nv_rs_uvm_vram_pool_lock_acquire(void)
{
    spin_lock(&nv_rs_uvm_vram_pool_lock);
}

void nv_rs_uvm_vram_pool_lock_release(void);
void nv_rs_uvm_vram_pool_lock_release(void)
{
    spin_unlock(&nv_rs_uvm_vram_pool_lock);
}

/* Caller holds nv_rs_uvm_vram_pool_lock. */
void nv_rs_uvm_r620_vram_refill_arm_locked(void);
void nv_rs_uvm_r620_vram_refill_arm_locked(void)
{
    nv_rs_uvm_r620_vram_refill_armed = true;
}

/* Caller holds nv_rs_uvm_vram_pool_lock (normal spinlock, PREEMPT_RT-safe with queue_work). */
void nv_rs_uvm_r620_vram_refill_kick_locked(void);
void nv_rs_uvm_r620_vram_refill_kick_locked(void)
{
    if (nv_rs_uvm_r620_vram_refill_armed)
        queue_work(NV_RS_SYSTEM_PERCPU_WQ, &nv_rs_uvm_r620_vram_refill_work);
}

/* Non-blocking disarm (safe under RmapiNode + VramPool during last_release or session_stop). */
void nv_rs_uvm_r620_vram_refill_disarm_locked(void);
void nv_rs_uvm_r620_vram_refill_disarm_locked(void)
{
    nv_rs_uvm_r620_vram_refill_armed = false;
}

/* Synchronous stop: MUST NOT hold nv_rs_rmapi_node_lock or nv_rs_uvm_vram_pool_lock (lock_order::Step::StopRefillWork).
 * Called after nv_rs_rmapi_node_unlock() in r620_unpublish and at nv_rs_uvm_node_exit(). */
void nv_rs_uvm_r620_vram_refill_stop(void);
void nv_rs_uvm_r620_vram_refill_stop(void)
{
    spin_lock(&nv_rs_uvm_vram_pool_lock);
    nv_rs_uvm_r620_vram_refill_armed = false;
    spin_unlock(&nv_rs_uvm_vram_pool_lock);
    cancel_work_sync(&nv_rs_uvm_r620_vram_refill_work);
}

/* uvm_r620_faults=3: a fatal non-replayable fault's channel is handed to RM from its own work item, as stock's
 * schedule_kill_channel queues kill_channel_delayed on the GPU's kill_channel_q (uvm_gpu_non_replayable_faults.c:
 * 528-596): NV2080_CTRL_CMD_GPU_REPORT_NON_REPLAYABLE_FAULT (ROUTE_TO_PHYSICAL) is an RPC, which the servicer never
 * makes. The work takes the RM API node lock (stock: uvm_va_space_down_read_rm), then Rust takes the fault service
 * mutex only to take the queued packets, and sends each control without it. */
static void nv_rs_uvm_r620_kill_work_fn(struct work_struct *work);
static DECLARE_WORK(nv_rs_uvm_r620_kill_work, nv_rs_uvm_r620_kill_work_fn);
extern void nv_rs_uvm_r620_kill_pending(void);

static void nv_rs_uvm_r620_kill_work_fn(struct work_struct *work)
{
    (void)work;
    nv_rs_rmapi_node_lock();
    nv_rs_uvm_r620_kill_pending();
    nv_rs_rmapi_node_unlock();
}

void nv_rs_uvm_r620_kill_schedule(void);
void nv_rs_uvm_r620_kill_schedule(void)
{
    schedule_work(&nv_rs_uvm_r620_kill_work);
}

/* Waits for a kill in progress, at module unload only (the work takes the RM API node lock, so a holder of it must
 * never wait for it: the GPU's last UVM release instead drops what is still queued, under the service mutex). */
void nv_rs_uvm_r620_kill_flush(void);
void nv_rs_uvm_r620_kill_flush(void)
{
    flush_work(&nv_rs_uvm_r620_kill_work);
}

/* uvm_cpu_num_va_bits() (uvm_common.h:360-363) of the calling process: 48 with 4-level paging, 57 with 5. */
u32 nv_rs_uvm_cpu_va_bits(void);
u32 nv_rs_uvm_cpu_va_bits(void)
{
    return fls64(TASK_SIZE - 1) + 1;
}

struct nv_rs_uvm_cpu_dma_entry {
    struct hlist_node node;
    void *cpu_ptr;
    struct page *page;
    u32 gpu_id;
    struct device *dev;
    dma_addr_t dma;
    /* bytes mapped from cpu_ptr: PAGE_SIZE, or a whole managed CPU chunk (nv_rs_uvm_chunk_dma_map) */
    size_t size;
};

/* The DMA address of each (page, GPU) that UVM mapped: managed-range pages, semaphore-pool pages. It stays the only
 * owner of these mappings, so GPU unbind (nv_rs_uvm_unmap_gpu_dev) and module exit (nv_rs_uvm_drain_cpu_dma_ht) find
 * them all. Stock finds a CPU chunk's DMA address per GPU in O(1) (chunk_phys_mapping_get, uvm_pmm_sysmem.c:143-158,
 * from cpu_chunk_map_gpu_phys, :279-345). With 1024 buckets one 256 MiB managed range put 64 entries on every chain,
 * walked twice per page under the spinlock; 2^16 buckets (512 KiB of BSS) keep chains at 4 entries per GiB of
 * mapped pages. */
static DEFINE_HASHTABLE(nv_rs_uvm_cpu_dma_ht, 16);
static DEFINE_SPINLOCK(nv_rs_uvm_cpu_dma_lock);

void *nv_rs_uvm_dev_get(u32 gpu_id)
{
    struct device *dev = nv_rs_rmapi_gpu_device_get(gpu_id);
    if (dev)
        nv_rs_rmapi_gpu_negotiate_dma(gpu_id, 47);
    return dev;
}

void nv_rs_uvm_dev_put(void *dev_ptr)
{
    if (dev_ptr)
        put_device(dev_ptr);
}

int nv_rs_uvm_alloc_pt_page_for_dev(void *dev_ptr, u64 *dma_out, void **cpu_out)
{
    struct device *dev = dev_ptr;
    dma_addr_t dma = 0;
    void *cpu;

    if (!dma_out || !cpu_out)
        return -EINVAL;
    if (dev) {
        cpu = dma_alloc_coherent(dev, PAGE_SIZE, &dma, GFP_KERNEL);
        if (!cpu)
            return -ENOMEM;
        memset(cpu, 0, PAGE_SIZE);
        *dma_out = (u64)dma;
        *cpu_out = cpu;
        return 0;
    }
    return nv_rs_uvm_alloc_pt_page(dma_out, cpu_out);
}

void nv_rs_uvm_free_pt_page_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr)
{
    struct device *dev = dev_ptr;
    if (!cpu_ptr)
        return;
    if (dev)
        dma_free_coherent(dev, PAGE_SIZE, cpu_ptr, (dma_addr_t)dma_addr);
    else
        free_page((unsigned long)cpu_ptr);
}

int nv_rs_uvm_alloc_fault_ring(u32 gpu_id, u64 *dma_out, void **cpu_out,
                               void **dev_out, u32 *entries_out)
{
    struct device *dev;
    dma_addr_t dma = 0;
    void *cpu;
    struct page *p;

    if (!dma_out || !cpu_out || !dev_out || !entries_out)
        return -EINVAL;
    dev = nv_rs_uvm_dev_get(gpu_id);
    if (dev) {
        cpu = dma_alloc_coherent(dev, 4 * PAGE_SIZE, &dma, GFP_KERNEL);
        if (!cpu) {
            put_device(dev);
            return -ENOMEM;
        }
        memset(cpu, 0, 4 * PAGE_SIZE);
        *dma_out = (u64)dma;
        *cpu_out = cpu;
        *dev_out = dev;
        *entries_out = (4 * PAGE_SIZE) / 32;
        return 0;
    }
    /* Order 2 = 4 pages = 16 KiB = 512 x 32-byte NVC369_BUF_ENTRY slots. */
    p = alloc_pages(GFP_KERNEL | __GFP_ZERO, 2);
    if (!p)
        return -ENOMEM;
    *dma_out = (u64)PFN_PHYS(page_to_pfn(p));
    *cpu_out = page_address(p);
    *dev_out = NULL;
    *entries_out = (4 * PAGE_SIZE) / 32;
    return 0;
}

void nv_rs_uvm_free_fault_ring(void *dev_ptr, void *cpu_ptr, u64 dma_addr)
{
    struct device *dev = dev_ptr;
    if (!cpu_ptr) {
        if (dev)
            put_device(dev);
        return;
    }
    if (dev) {
        dma_free_coherent(dev, 4 * PAGE_SIZE, cpu_ptr, (dma_addr_t)dma_addr);
        put_device(dev);
    } else {
        __free_pages(virt_to_page(cpu_ptr), 2);
    }
}

u64 nv_rs_uvm_cpu_to_phys(void *cpu_ptr)
{
    if (!cpu_ptr)
        return 0;
    return (u64)PFN_PHYS(page_to_pfn(virt_to_page(cpu_ptr)));
}

u64 nv_rs_uvm_cpu_to_dma(u32 gpu_id, void *cpu_ptr)
{
    unsigned long flags;
    struct nv_rs_uvm_cpu_dma_entry *e, *fresh;
    struct device *dev;
    struct page *page;
    dma_addr_t dma;
    u64 key;

    if (!cpu_ptr)
        return 0;
    key = (u64)(unsigned long)cpu_ptr;

    spin_lock_irqsave(&nv_rs_uvm_cpu_dma_lock, flags);
    hash_for_each_possible(nv_rs_uvm_cpu_dma_ht, e, node, key) {
        if (e->cpu_ptr == cpu_ptr && e->gpu_id == gpu_id) {
            dma = e->dma;
            spin_unlock_irqrestore(&nv_rs_uvm_cpu_dma_lock, flags);
            return (u64)dma;
        }
    }
    spin_unlock_irqrestore(&nv_rs_uvm_cpu_dma_lock, flags);

    page = virt_to_page(cpu_ptr);
    dev = nv_rs_uvm_dev_get(gpu_id);
    if (!dev)
        return (u64)PFN_PHYS(page_to_pfn(page));
    /* Hold a page reference across the lifetime of the DMA mapping so concurrent
     * page release cannot reuse the page before dma_unmap_page() completes. */
    get_page(page);
    dma = dma_map_page(dev, page, 0, PAGE_SIZE, DMA_BIDIRECTIONAL);
    if (dma_mapping_error(dev, dma)) {
        put_page(page);
        put_device(dev);
        return 0;
    }
    fresh = kmalloc(sizeof(*fresh), GFP_KERNEL);
    if (!fresh) {
        dma_unmap_page(dev, dma, PAGE_SIZE, DMA_BIDIRECTIONAL);
        put_page(page);
        put_device(dev);
        return 0;
    }
    fresh->cpu_ptr = cpu_ptr;
    fresh->page = page;
    fresh->gpu_id = gpu_id;
    fresh->dev = dev;
    fresh->dma = dma;
    fresh->size = PAGE_SIZE;

    spin_lock_irqsave(&nv_rs_uvm_cpu_dma_lock, flags);
    hash_for_each_possible(nv_rs_uvm_cpu_dma_ht, e, node, key) {
        if (e->cpu_ptr == cpu_ptr && e->gpu_id == gpu_id) {
            dma_addr_t existing = e->dma;
            spin_unlock_irqrestore(&nv_rs_uvm_cpu_dma_lock, flags);
            dma_unmap_page(dev, dma, PAGE_SIZE, DMA_BIDIRECTIONAL);
            put_page(page);
            put_device(dev);
            kfree(fresh);
            return (u64)existing;
        }
    }
    hash_add(nv_rs_uvm_cpu_dma_ht, &fresh->node, key);
    spin_unlock_irqrestore(&nv_rs_uvm_cpu_dma_lock, flags);
    return (u64)dma;
}

static void nv_rs_uvm_unmap_cpu_dma(void *cpu_ptr)
{
    unsigned long flags;
    struct nv_rs_uvm_cpu_dma_entry *e;
    struct hlist_node *tmp;
    HLIST_HEAD(dead);
    u64 key = (u64)(unsigned long)cpu_ptr;

    spin_lock_irqsave(&nv_rs_uvm_cpu_dma_lock, flags);
    hash_for_each_possible_safe(nv_rs_uvm_cpu_dma_ht, e, tmp, node, key) {
        if (e->cpu_ptr == cpu_ptr) {
            hash_del(&e->node);
            hlist_add_head(&e->node, &dead);
        }
    }
    spin_unlock_irqrestore(&nv_rs_uvm_cpu_dma_lock, flags);

    hlist_for_each_entry_safe(e, tmp, &dead, node) {
        dma_unmap_page(e->dev, e->dma, e->size, DMA_BIDIRECTIONAL);
        put_page(e->page);
        put_device(e->dev);
        kfree(e);
    }
}

/* uvm_managed=1 CPU chunks (managed plan S1). One physically contiguous chunk of 2^order pages, zeroed, as
 * uvm_cpu_chunk_alloc_page allocates one (uvm_pmm_sysmem.c:536-583): NV_UVM_GFP_FLAGS (GFP_KERNEL |
 * __GFP_NOMEMALLOC, uvm_linux.h:150) with __GFP_ACCOUNT (block_populate_pages_cpu charges the mm's memcg when it has
 * one, uvm_va_block.c:1883-1884; .mmap runs in that mm), GFP_HIGHUSER, __GFP_COMP | __GFP_NORETRY | __GFP_NOWARN
 * above PAGE_SIZE (no compaction stalls, failures handled by the caller's order-0 fallback) and __GFP_ZERO (the pages
 * are resident nowhere yet, uvm_va_block.c:1908-1915). Returns the kernel address of the first page, or NULL. */
void *nv_rs_uvm_chunk_alloc(u32 order)
{
    return nv_rs_uvm_chunk_alloc_flags(order, true);
}

/* nv_rs_uvm_chunk_alloc, with __GFP_ACCOUNT only when account (stage S4b, uvm_managed=2): stock adds
 * UVM_CPU_CHUNK_ALLOC_FLAGS_ACCOUNT only when the request carries an mm (uvm_va_block.c:1883-1884; NV_UVM_GFP_FLAGS
 * otherwise, uvm_pmm_sysmem.c:546-549). The R620 fault servicer populates a block on a GPU's first touch from a work
 * item without the process's mm, so it passes false; the CPU fault and the ioctls run in the process and pass true.
 * Always zeroed: a lazily populated block is resident nowhere yet (uvm_va_block.c:1911-1915). */
void *nv_rs_uvm_chunk_alloc_flags(u32 order, bool account)
{
    return nv_rs_uvm_chunk_alloc_ex(order, account, true);
}

/* Managed plan S5: chunk allocation with explicit zero control so whole-block VRAM->CPU CE copies can skip
 * redundant CPU __GFP_ZERO (uvm_va_block.c:1908-1915). */
void *nv_rs_uvm_chunk_alloc_ex(u32 order, bool account, bool zero)
{
    gfp_t flags = GFP_KERNEL | __GFP_NOMEMALLOC | GFP_HIGHUSER;
    struct page *page;

    if (zero)
        flags |= __GFP_ZERO;
    if (account)
        flags |= __GFP_ACCOUNT;
    if (order > 9)
        return NULL;
    if (order > 0)
        flags |= __GFP_COMP | __GFP_NORETRY | __GFP_NOWARN;
    page = alloc_pages(flags, order);
    if (!page)
        return NULL;
    if (!page_address(page)) {
        __free_pages(page, order);
        return NULL;
    }
    return page_address(page);
}

/* Zeroes pages [first, first + count) in an existing CPU chunk (order-9 contiguous or order-0 page array). */
void nv_rs_uvm_chunk_zero_pages(void *chunk, bool array, u32 first, u32 count)
{
    u32 i;

    if (!chunk || first > 512 || count > 512 - first)
        return;
    if (!array) {
        memset((u8 *)chunk + (size_t)first * PAGE_SIZE, 0, (size_t)count * PAGE_SIZE);
        return;
    }
    for (i = first; i < first + count; i++) {
        void *kva = ((void **)chunk)[i];
        if (kva)
            clear_page(kva);
    }
}

/* Frees a chunk of nv_rs_uvm_chunk_alloc: its DMA mappings on every GPU first (they hold a page reference each),
 * then the allocation's own reference (cpu_chunk_release puts the page, uvm_pmm_sysmem.c:507; a compound chunk goes
 * whole with its head). */
void nv_rs_uvm_chunk_free(void *kva)
{
    if (!kva)
        return;
    nv_rs_uvm_unmap_cpu_dma(kva);
    put_page(virt_to_page(kva));
}

/* The DMA address of a whole chunk (size bytes from kva) for GPU gpu_id through dev: one dma_map_page for the chunk,
 * as cpu_chunk_map_gpu_phys maps a physical chunk once per GPU (uvm_pmm_sysmem.c:279-345, uvm_gpu.c:4027-4055),
 * recorded in nv_rs_uvm_cpu_dma_ht with its size so GPU unbind and module exit unmap it. An existing mapping of
 * (kva, gpu_id) is returned. dev NULL (no device): the physical address. 0 on success, -ENOMEM on failure. */
int nv_rs_uvm_chunk_dma_map(void *dev_ptr, u32 gpu_id, void *kva, u64 size, u64 *dma_out)
{
    struct device *dev = dev_ptr;
    struct nv_rs_uvm_cpu_dma_entry *e, *fresh;
    unsigned long flags;
    struct page *page;
    dma_addr_t dma;
    u64 key;

    if (!kva || !dma_out || !size)
        return -EINVAL;
    key = (u64)(unsigned long)kva;
    page = virt_to_page(kva);
    spin_lock_irqsave(&nv_rs_uvm_cpu_dma_lock, flags);
    hash_for_each_possible(nv_rs_uvm_cpu_dma_ht, e, node, key) {
        if (e->cpu_ptr == kva && e->gpu_id == gpu_id && e->size == size) {
            *dma_out = (u64)e->dma;
            spin_unlock_irqrestore(&nv_rs_uvm_cpu_dma_lock, flags);
            return 0;
        }
    }
    spin_unlock_irqrestore(&nv_rs_uvm_cpu_dma_lock, flags);
    if (!dev) {
        *dma_out = (u64)PFN_PHYS(page_to_pfn(page));
        return 0;
    }

    fresh = kmalloc(sizeof(*fresh), GFP_KERNEL);
    if (!fresh)
        return -ENOMEM;
    get_page(page);
    dma = dma_map_page(dev, page, 0, size, DMA_BIDIRECTIONAL);
    if (dma_mapping_error(dev, dma)) {
        put_page(page);
        kfree(fresh);
        return -ENOMEM;
    }
    get_device(dev);
    fresh->cpu_ptr = kva;
    fresh->page = page;
    fresh->gpu_id = gpu_id;
    fresh->dev = dev;
    fresh->dma = dma;
    fresh->size = size;
    spin_lock_irqsave(&nv_rs_uvm_cpu_dma_lock, flags);
    hash_add(nv_rs_uvm_cpu_dma_ht, &fresh->node, key);
    spin_unlock_irqrestore(&nv_rs_uvm_cpu_dma_lock, flags);
    *dma_out = (u64)dma;
    return 0;
}

/* CPU-maps the pages [first, first + count) of a managed block whose 2 MiB window starts at window_va, clipped to the
 * VMA (the pages of a VMA are always live). Page i is chunk + i * PAGE_SIZE when array is false, else the kernel
 * address in ((void **)chunk)[i]. As uvm_cpu_insert_page (uvm_va_block.c:7931-7990): vm_page_prot is set to the
 * VMA's own protection first (with ->page_mkwrite the kernel made it read-only to catch the first write), then
 * vm_insert_page per page; -EBUSY (already mapped, a racing or repeated fault) counts as done. upgrade_va != 0: that
 * page is mapped read-only (a write after mprotect) and is unmapped first, as block_map_cpu_page does before an
 * RO -> RW upgrade (uvm_va_block.c:8130-8135). The caller holds mmap_lock (the fault path) and nv_rs_uvm_lock. */
int nv_rs_uvm_insert_pages(void *vma_ptr, u64 window_va, void *chunk, bool array, u32 first, u32 count,
                           u64 upgrade_va)
{
    struct vm_area_struct *vma = vma_ptr;
    pgprot_t target_prot;
    u32 i;

    if (!vma || !chunk || first > 512 || count > 512 - first)
        return -EINVAL;
    target_prot = vm_get_page_prot(vma->vm_flags);
    if (pgprot_val(vma->vm_page_prot) != pgprot_val(target_prot))
        WRITE_ONCE(vma->vm_page_prot, target_prot);
    if (upgrade_va)
        unmap_mapping_range(vma->vm_file->f_mapping, upgrade_va, PAGE_SIZE, 1);
    for (i = first; i < first + count; i++) {
        u64 addr = window_va + (u64)i * PAGE_SIZE;
        void *kva = array ? ((void **)chunk)[i] : (u8 *)chunk + (size_t)i * PAGE_SIZE;
        int rc;

        if (addr < vma->vm_start || addr >= vma->vm_end || !kva)
            continue;
        rc = vm_insert_page(vma, (unsigned long)addr, virt_to_page(kva));
        if (rc && rc != -EBUSY)
            return rc;
    }
    return 0;
}

static const struct vm_operations_struct nv_rs_uvm_vm_ops_managed;

/* Managed plan S5: CPU mapping for UVM_MIGRATE to CPU (MAKE_RESIDENT_AND_MAP, uvm_migrate.c:268, 881).
 * Caller holds mmap_read_lock(current->mm) taken in nv_rs_uvm_ioctl between RmapiNode and Uvm. */
int nv_rs_uvm_insert_pages_mm(void *mapping_ptr, u64 window_va, void *chunk, bool array, u32 first, u32 count)
{
    struct mm_struct *mm = current->mm;
    u64 start, end, cur;

    if (!mm || !mapping_ptr || !chunk || first > 512 || count > 512 - first || !count)
        return 0;
    start = window_va + (u64)first * PAGE_SIZE;
    end = start + (u64)count * PAGE_SIZE;
    cur = start;
    while (cur < end) {
        struct vm_area_struct *vma = find_vma(mm, cur);
        u64 seg_end;

        if (!vma || (u64)vma->vm_start >= end)
            break;
        if ((u64)vma->vm_start > cur)
            cur = (u64)vma->vm_start;
        seg_end = min_t(u64, end, (u64)vma->vm_end);
        if (vma->vm_file && vma->vm_file->f_mapping == mapping_ptr &&
            vma->vm_ops == &nv_rs_uvm_vm_ops_managed &&
            (vma->vm_flags & (VM_READ | VM_WRITE))) {
            u32 seg_first = (u32)((cur - window_va) >> PAGE_SHIFT);
            u32 seg_count = (u32)((seg_end - cur) >> PAGE_SHIFT);
            int rc = nv_rs_uvm_insert_pages(vma, window_va, chunk, array, seg_first, seg_count, 0);
            if (rc)
                return rc;
        }
        cur = seg_end;
    }
    return 0;
}

void *nv_rs_uvm_vma_mapping(void *vma_ptr)
{
    struct vm_area_struct *vma = vma_ptr;

    if (!vma || !vma->vm_file)
        return NULL;
    return vma->vm_file->f_mapping;
}

/* Managed plan S5 (PlanStep::UnmapCpu, uvm_va_block.c:5878; and r620_unpublish session-stop zap): zaps CPU PTEs
 * on this file's private address_space (takes i_mmap_rwsem only, never mmap_lock). */
void nv_rs_uvm_unmap_cpu_range(void *mapping_ptr, u64 offset, u64 len)
{
    struct address_space *mapping = mapping_ptr;

    if (!mapping || !len)
        return;
    unmap_mapping_range(mapping, (loff_t)offset, (loff_t)len, 1);
}

void nv_rs_uvm_unmap_gpu_dev(struct device *dev)
{
    unsigned long flags;
    struct nv_rs_uvm_cpu_dma_entry *e;
    struct hlist_node *tmp;
    HLIST_HEAD(dead);
    unsigned int bkt;

    if (!dev)
        return;
    spin_lock_irqsave(&nv_rs_uvm_cpu_dma_lock, flags);
    hash_for_each_safe(nv_rs_uvm_cpu_dma_ht, bkt, tmp, e, node) {
        if (e->dev == dev) {
            hash_del(&e->node);
            hlist_add_head(&e->node, &dead);
        }
    }
    spin_unlock_irqrestore(&nv_rs_uvm_cpu_dma_lock, flags);

    hlist_for_each_entry_safe(e, tmp, &dead, node) {
        dma_unmap_page(e->dev, e->dma, e->size, DMA_BIDIRECTIONAL);
        put_page(e->page);
        put_device(e->dev);
        kfree(e);
    }
}

void nv_rs_uvm_write32(void *cpu_ptr, u32 offset, u32 val)
{
    if (cpu_ptr && offset <= PAGE_SIZE - sizeof(u32)) {
        smp_wmb();
        WRITE_ONCE(*(u32 *)((u8 *)cpu_ptr + offset), val);
    }
}

void *nv_rs_uvm_kvzalloc(size_t size)
{
    return kvzalloc(size, GFP_KERNEL);
}

void nv_rs_uvm_kvfree(void *ptr)
{
    kvfree(ptr);
}

/* UVM_QUERY_RESIDENCY's NUMA histogram (620.73.04 uvm_va_range.c:925-985, 1182-1187): the node of a page
 * nv_rs_uvm_alloc_pt_page returned, and nr_node_ids. */
int nv_rs_uvm_page_nid(void *cpu_ptr)
{
    return cpu_ptr ? page_to_nid(virt_to_page(cpu_ptr)) : NUMA_NO_NODE;
}

unsigned int nv_rs_uvm_nr_node_ids(void)
{
    return nr_node_ids;
}

int nv_rs_uvm_alloc_pt_page(u64 *phys_out, void **cpu_out)
{
    struct page *p;
    if (!phys_out || !cpu_out)
        return -EINVAL;
    p = alloc_page(GFP_KERNEL | __GFP_ZERO);
    if (!p)
        return -ENOMEM;
    *phys_out = (u64)PFN_PHYS(page_to_pfn(p));
    *cpu_out = page_address(p);
    return 0;
}

void nv_rs_uvm_free_pt_page(void *cpu_ptr)
{
    if (!cpu_ptr)
        return;
    nv_rs_uvm_unmap_cpu_dma(cpu_ptr);
    free_page((unsigned long)cpu_ptr);
}

void nv_rs_uvm_write64(void *cpu_ptr, u32 offset, u64 val)
{
    if (cpu_ptr && offset <= PAGE_SIZE - sizeof(u64))
        WRITE_ONCE(*(u64 *)((u8 *)cpu_ptr + offset), val);
}

/* The entry nv_rs_uvm_write64 last wrote at offset of a page-table page (0 for an argument it would refuse). */
u64 nv_rs_uvm_read64(const void *cpu_ptr, u32 offset)
{
    if (cpu_ptr && offset <= PAGE_SIZE - sizeof(u64))
        return READ_ONCE(*(const u64 *)((const u8 *)cpu_ptr + offset));
    return 0;
}

int nv_rs_uvm_insert_page(void *vma_ptr, u64 addr, void *cpu_ptr)
{
    struct vm_area_struct *vma = vma_ptr;
    struct page *page;
    if (!vma || !cpu_ptr)
        return -EINVAL;
    page = virt_to_page(cpu_ptr);
    return vm_insert_page(vma, (unsigned long)addr, page);
}

struct nv_rs_uvm_handle {
    void *state;
    /* uvm_managed != 0: this file's own address_space (stock uvm_open, uvm.c:145-180) */
    struct address_space *mapping;
};

static int nv_rs_uvm_open(struct inode *inode, struct file *file)
{
    struct nv_rs_uvm_handle *handle;
    int err;
    if (nv_rs_uvm_file_align() > ARCH_KMALLOC_MINALIGN ||
        nv_rs_uvm_file_size() > 4 * 1024 * 1024)
        return -EINVAL;
    handle = kzalloc(sizeof(*handle), GFP_KERNEL);
    if (!handle)
        return -ENOMEM;
    handle->state = kvzalloc(nv_rs_uvm_file_size(), GFP_KERNEL);
    if (!handle->state) {
        kfree(handle);
        return -ENOMEM;
    }
    err = nv_rs_uvm_file_init(handle->state);
    if (err) {
        kvfree(handle->state);
        kfree(handle);
        return err;
    }
    if (uvm_managed) {
        /* As stock uvm_open (uvm.c:145-180): the file offset of a managed mapping is its VA, and every file of the
         * inode shares the inode's address_space, so unmap_mapping_range (the fork/mremap disable path and the
         * page_mkwrite upgrade) would zap every process's mapping at that VA. Each file gets its own, with the
         * inode's a_ops for the paths that look at f_mapping->a_ops (madvise MADV_WILLNEED, fadvise). */
        handle->mapping = kzalloc(sizeof(*handle->mapping), GFP_KERNEL);
        if (!handle->mapping) {
            kvfree(handle->state);
            kfree(handle);
            return -ENOMEM;
        }
        address_space_init_once(handle->mapping);
        handle->mapping->host = inode;
        handle->mapping->a_ops = inode->i_mapping->a_ops;
        file->f_mapping = handle->mapping;
    }
    file->private_data = handle;
    return 0;
}

static int nv_rs_uvm_release(struct inode *inode, struct file *file)
{
    struct nv_rs_uvm_handle *handle = file->private_data;
    (void)inode;
    if (!handle)
        return 0;
    nv_rs_rmapi_node_lock();
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_file_release(handle->state);
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
    /* Every VMA of the file holds a reference on it, so none maps through the mapping any more; stock clears
     * f_mapping and frees its mapping the same way (uvm_release_va_space, uvm.c:207-208, then uvm_va_space_destroy,
     * uvm_va_space.c:683; an uninitialized file, uvm_release, uvm.c:256-257). */
    if (handle->mapping) {
        u64 c[11] = { 0 };

        file->f_mapping = NULL;
        kfree(handle->mapping);
        /* cumulative since load: the hardware evidence for 2 MiB sysmem PTEs, order-9 success and splits */
        nv_rs_uvm_managed_counters(c, uvm_managed == 4 ? 11 : 6);
        pr_debug("nvidia_rs: uvm_managed: blocks_2m=%llu blocks_4k=%llu chunks_order9=%llu pages_order0=%llu "
                "pde0_splits=%llu pde0_split_failures=%llu\n",
                c[0], c[1], c[2], c[3], c[4], c[5]);
        if (uvm_managed == 4) {
            if (c[6] || c[7] || c[8] || c[9] || c[10]) {
                pr_info("nvidia_rs: uvm_managed(S6): evictions=%llu evict_reuses=%llu evict_skipped=%llu "
                        "thrash_detected=%llu thrash_remote_maps=%llu\n",
                        c[6], c[7], c[8], c[9], c[10]);
            } else {
                pr_debug("nvidia_rs: uvm_managed(S6): evictions=%llu evict_reuses=%llu evict_skipped=%llu "
                         "thrash_detected=%llu thrash_remote_maps=%llu\n",
                         c[6], c[7], c[8], c[9], c[10]);
            }
        }
    }
    kvfree(handle->state);
    kfree(handle);
    return 0;
}

/* UVM_QUERY_RESIDENCY copies numSamples entries of pageAddresses (u64) and pageStatus (s32) in before it looks at the
 * VA space (620.73.04 uvm_va_range.c:1176-1212). They are copied here, before the locks: a fault on user memory takes
 * mmap_lock, which .mmap holds when it takes nv_rs_uvm_lock. Rust checks the parameters first, as the module does,
 * then answers a failed allocation with NV_ERR_NO_MEMORY and a failed copy with NV_ERR_INVALID_ARGUMENT.
 * The module caps numSamples only through its allocations (uvm_kvmalloc(numSamples * sizeof(void *)), then
 * numSamples * sizeof(int)), which it makes only after uvm_api_range_invalid and the sampling checks pass, the second
 * only after the first succeeded (uvm_va_range.c:1164-1200). So nothing is allocated here for a request Rust rejects
 * before the samples (the same checks, with its 4 KiB page), and kvmalloc_array fails a count whose size overflows
 * or exceeds INT_MAX instead of attempting more than the module would. */
static void nv_rs_uvm_residency_copy_in(const u8 *params, struct nv_rs_uvm_residency_samples *samples)
{
    u64 base, length, stride, addresses, status;

    memcpy(&base, params + 0x00, sizeof(base));
    memcpy(&length, params + 0x08, sizeof(length));
    memcpy(&stride, params + 0x10, sizeof(stride));
    memcpy(&samples->count, params + 0x20, sizeof(samples->count));
    memcpy(&addresses, params + 0x28, sizeof(addresses));
    memcpy(&status, params + 0x30, sizeof(status));
    if (base == 0 || length == 0 || ((base | length) & 0xfff) || base + length < base)
        return;
    if (stride == 0 || (stride & 0xfff) || samples->count == 0)
        return;
    samples->addresses = kvmalloc_array(samples->count, sizeof(*samples->addresses), GFP_KERNEL | __GFP_NOWARN);
    if (samples->addresses)
        samples->status = kvmalloc_array(samples->count, sizeof(*samples->status), GFP_KERNEL | __GFP_NOWARN);
    if (!samples->addresses || !samples->status)
        samples->result = 1;
    else if (copy_from_user(samples->addresses, u64_to_user_ptr(addresses),
                            samples->count * sizeof(*samples->addresses)) ||
             copy_from_user(samples->status, u64_to_user_ptr(status), samples->count * sizeof(*samples->status)))
        samples->result = 2;
}

static bool nv_rs_uvm_migrate_is_cpu(unsigned int cmd, const u8 *buf, size_t size)
{
    if (cmd == NV_RS_UVM_MIGRATE && size >= 32)
        return memcmp(buf + 16, nv_rs_uvm_cpu_uuid, sizeof(nv_rs_uvm_cpu_uuid)) == 0;
    if (cmd == NV_RS_UVM_MIGRATE_RANGE_GROUP && size >= 24)
        return memcmp(buf + 8, nv_rs_uvm_cpu_uuid, sizeof(nv_rs_uvm_cpu_uuid)) == 0;
    return false;
}

static long nv_rs_uvm_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
    struct nv_rs_uvm_handle *handle = file->private_data;
    struct nv_rs_uvm_residency_samples residency = { 0 };
    struct file *target_file = NULL;
    struct mm_struct *locked_mm = NULL;
    void *mm_other = NULL;
    bool mm_same = false;
    size_t size = 0;
    u8 *buf = NULL;
    int route, rc;

    route = nv_rs_uvm_route_size(cmd, &size);
    if (route < 0)
        return route;
    if (route == 1)
        return 0;
    buf = kvmalloc(size ? size : 1, GFP_KERNEL);
    if (!buf)
        return -ENOMEM;
    if (size && copy_from_user(buf, (void __user *)arg, size)) {
        kvfree(buf);
        return -EFAULT;
    }
    if (cmd == NV_RS_UVM_MM_INITIALIZE && size >= 4) {
        s32 target_fd;
        memcpy(&target_fd, buf, sizeof(target_fd));
        target_file = fget(target_fd);
        if (target_file && target_file->f_op == &nv_rs_uvm_fops) {
            struct nv_rs_uvm_handle *other = target_file->private_data;
            if (other == handle)
                mm_same = true;
            else if (other)
                mm_other = other->state;
        }
    }
    /* Only the 620 interface routes it (the 580 one answers -ENOSYS above). */
    if (cmd == NV_RS_UVM_QUERY_RESIDENCY && size == NV_RS_UVM_QUERY_RESIDENCY_SIZE)
        nv_rs_uvm_residency_copy_in(buf, &residency);
    nv_rs_rmapi_node_lock();
    /* Managed plan S5/S6 (uvm_migrate.c:881, lock_order::uvm_migrate_cpu): UVM_MIGRATE to CPU takes
     * mmap_read_lock(current->mm) between RmapiNode and Uvm so MAKE_RESIDENT_AND_MAP (:268) can safely
     * vm_insert_page migrated CPU pages. Only in modes 3-4 so modes 0-2 stay 100% behavior-identical. */
    if (uvm_managed >= 3 && current->mm && nv_rs_uvm_migrate_is_cpu(cmd, buf, size)) {
        locked_mm = current->mm;
        mmap_read_lock(locked_mm);
    }
    if (mutex_lock_interruptible(&nv_rs_uvm_lock)) {
        if (locked_mm)
            mmap_read_unlock(locked_mm);
        nv_rs_rmapi_node_unlock();
        if (target_file)
            fput(target_file);
        kvfree(residency.addresses);
        kvfree(residency.status);
        kvfree(buf);
        return -ERESTARTSYS;
    }
    rc = nv_rs_uvm_file_ioctl(handle->state, cmd, buf, size, mm_same, mm_other,
                              cmd == NV_RS_UVM_QUERY_RESIDENCY ? &residency : NULL,
                              locked_mm != NULL);
    if (nv_rs_runtime_engines()) {
        size_t status_off = 0;
        u32 rm_st = 0;
        if (nv_rs_uvm_route_status_offset(cmd, &status_off) == 0 && status_off + 4 <= size)
            memcpy(&rm_st, buf + status_off, sizeof(rm_st));
        if (rc != 0 || rm_st != 0) {
            u64 a0 = 0, a1 = 0;
            if (size >= 8)
                memcpy(&a0, buf, sizeof(a0));
            if (size >= 16)
                memcpy(&a1, buf + 8, sizeof(a1));
            pr_info("nvidia_rs: rt UVM cmd=0x%x rc=%d rmStatus=0x%x a0=0x%llx a1=0x%llx\n",
                    cmd, rc, rm_st, (unsigned long long)a0, (unsigned long long)a1);
        }
    }
    mutex_unlock(&nv_rs_uvm_lock);
    if (locked_mm)
        mmap_read_unlock(locked_mm);
    nv_rs_rmapi_node_unlock();
    if (target_file)
        fput(target_file);
    kvfree(residency.addresses);
    kvfree(residency.status);
    if (rc == 0 && size && copy_to_user((void __user *)arg, buf, size))
        rc = -EFAULT;
    kvfree(buf);
    return rc;
}

#ifdef CONFIG_COMPAT
static long nv_rs_uvm_compat_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
    return nv_rs_uvm_ioctl(file, cmd, (unsigned long)compat_ptr(arg));
}
#endif

/* The teardown branch of uvm_vm_close_managed (uvm.c:516-540). current->mm is NULL when the VMA closes because its mm
 * is torn down (exit_mm clears it before the last mmput, whose exit_mmap closes the VMAs): unless the VA space is in
 * multi-process sharing mode, the user channels are stopped before the managed pages under the VMA go, "to avoid
 * spurious MMU faults" (uvm.c:526-528). exit_mm runs before exit_files, so the process's channels (RM objects of its
 * still open RM file) can still be running its kernels here: without the stop they fault on the unmapped range (an
 * MMU-fault RC on GR) and are torn down by RM only afterwards. Semaphore pools stop nothing (uvm_vm_close_semaphore_pool,
 * uvm.c:645-660); Rust decides by the range at vm_start, and once per VA space (user_channels_stopped).
 *
 * The stop is an RM call (StopChannel, then EVICT_CTX for GR, through GSP-RM on the R620 GPU), so it needs the RM API
 * node lock, taken here under mmap_lock: the reverse of the rmapi -> mmap_lock order above. Stock UVM takes its RM
 * calls under mmap_lock the same way (uvm_lock.h:525-537 orders UVM_LOCK_ORDER_MMAP_LOCK before UVM_LOCK_ORDER_RM_API).
 * It cannot close a cycle here: the mmap_lock held is a dying mm's (mm_users is 0, so no task can take it through
 * mmget_not_zero), the node lock's holders lock only the mmap_lock of their own live mm (pin_user_pages of the RM
 * ioctl caller), and with current->mm NULL no RM ioctl of this task is on the stack. The first call, under the UVM
 * lock only, makes no RM call; the node lock is taken only when a bound channel is left to stop. */
static void nv_rs_uvm_vma_teardown_stop(struct nv_rs_uvm_handle *handle, struct vm_area_struct *vma)
{
    int again;

    if (current->mm)
        return;
    mutex_lock(&nv_rs_uvm_lock);
    again = nv_rs_uvm_file_teardown_stop(handle->state, (u64)vma->vm_start, false);
    mutex_unlock(&nv_rs_uvm_lock);
    if (again <= 0)
        return;
    nv_rs_rmapi_node_lock();
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_file_teardown_stop(handle->state, (u64)vma->vm_start, true);
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
}

/* The VMA ops of every semaphore-pool mapping, and of every managed mapping with uvm_managed=0 (or one the eager
 * path took): the whole range goes when any piece of its VMA closes. */
static void nv_rs_uvm_vma_close(struct vm_area_struct *vma)
{
    struct nv_rs_uvm_handle *handle;
    if (!vma || !vma->vm_file)
        return;
    handle = vma->vm_file->private_data;
    if (!handle)
        return;
    nv_rs_uvm_vma_teardown_stop(handle, vma);
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_file_vma_closed(handle->state, (u64)vma->vm_start, (u64)vma->vm_end, false);
    mutex_unlock(&nv_rs_uvm_lock);
}

static const struct vm_operations_struct nv_rs_uvm_vm_ops = {
    .close = nv_rs_uvm_vma_close,
};

/* uvm_managed=1 managed mappings: stock's uvm_vm_ops_managed (uvm.c:570-576) and uvm_vm_ops_disabled (uvm.c:340-343).
 * vm_private_data is the VMA itself (stock keeps a wrapper holding it, uvm.c:851-855), so .open finds the VMA it was
 * copied from: open runs before the original is adjusted or closed (uvm.c:418-437). */
static vm_fault_t nv_rs_uvm_vm_fault_sigbus(struct vm_fault *vmf)
{
    (void)vmf;
    return VM_FAULT_SIGBUS;
}

static const struct vm_operations_struct nv_rs_uvm_vm_ops_disabled = {
    .fault = nv_rs_uvm_vm_fault_sigbus,
};

/* uvm_disable_vma (uvm.c:345-371): zap the CPU mappings at the VMA's file offset (with offset == VA this reaches the
 * original's PTEs too: on fork they were copied, on mremap they move afterwards) and take the managed ops away, so the
 * copy faults SIGBUS and its close does nothing; the original re-faults through .fault. */
static void nv_rs_uvm_disable_vma(struct vm_area_struct *vma)
{
    unmap_mapping_range(vma->vm_file->f_mapping, (loff_t)vma->vm_pgoff << PAGE_SHIFT, vma->vm_end - vma->vm_start, 1);
    vma->vm_ops = &nv_rs_uvm_vm_ops_disabled;
    vma->vm_private_data = NULL;
}

/* uvm_vm_open_managed (uvm.c:418-506) under mmap_lock (write): a fork (another mm) or a move (neither end shared with
 * the original) disables the new VMA; a split cuts the managed ranges at the new boundary, so each piece's close
 * removes exactly its own pages. A failed cut destroys the original's ranges and disables both pieces, as
 * uvm_vm_open_failure does (uvm.c:385-395). */
static void nv_rs_uvm_vma_open_managed(struct vm_area_struct *vma)
{
    struct vm_area_struct *original = vma->vm_private_data;
    struct nv_rs_uvm_handle *handle = vma->vm_file ? vma->vm_file->private_data : NULL;
    u64 boundary;
    int rc;

    vma->vm_private_data = NULL;
    if (!handle || !original || vma->vm_mm != original->vm_mm ||
        (vma->vm_start != original->vm_start && vma->vm_end != original->vm_end)) {
        nv_rs_uvm_disable_vma(vma);
        return;
    }
    /* left piece [orig start, new end) or right piece [new start, orig end) */
    boundary = vma->vm_start == original->vm_start ? (u64)vma->vm_end : (u64)vma->vm_start;
    vma->vm_private_data = vma;
    mutex_lock(&nv_rs_uvm_lock);
    rc = nv_rs_uvm_file_vma_split(handle->state, boundary);
    if (rc)
        nv_rs_uvm_file_vma_closed(handle->state, (u64)original->vm_start, (u64)original->vm_end, true);
    mutex_unlock(&nv_rs_uvm_lock);
    if (rc) {
        nv_rs_uvm_disable_vma(original);
        nv_rs_uvm_disable_vma(vma);
    }
}

/* uvm_vm_close_managed (uvm.c:511-556): the pieces of the managed ranges under this VMA go; a block's pages are freed
 * once none of them is mapped by a VMA any more. Same lock order as .mmap: mmap_lock, then nv_rs_uvm_lock; at mm
 * teardown the user channels are stopped first (nv_rs_uvm_vma_teardown_stop). */
static void nv_rs_uvm_vma_close_managed(struct vm_area_struct *vma)
{
    struct nv_rs_uvm_handle *handle = vma->vm_file ? vma->vm_file->private_data : NULL;

    if (!handle)
        return;
    nv_rs_uvm_vma_teardown_stop(handle, vma);
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_file_vma_closed(handle->state, (u64)vma->vm_start, (u64)vma->vm_end, true);
    mutex_unlock(&nv_rs_uvm_lock);
    vma->vm_private_data = NULL;
}

/* .fault and .page_mkwrite (uvm_vm_fault, uvm.c:559-568): the block's pages are inserted (the faulting page re-inserted
 * writable for page_mkwrite). Called with mmap_lock held: a VMA-lock fault on a VMA without ->map_pages is retried
 * under mmap_lock (vmf_can_call_fault, docs/KERNEL_COMPAT.md), so the order is mmap_lock, then nv_rs_uvm_lock, as in
 * .mmap and .close. UVM ioctls copy user memory outside nv_rs_uvm_lock, so a user pointer into a managed range cannot
 * fault back into it. Return values as uvm_va_space_cpu_fault (uvm_va_space.c:2771-2780). */
static vm_fault_t nv_rs_uvm_cpu_fault(struct vm_fault *vmf, bool mkwrite)
{
    struct vm_area_struct *vma = vmf->vma;
    struct nv_rs_uvm_handle *handle = vma->vm_file ? vma->vm_file->private_data : NULL;
    /* uvm_r620_faults=3 (managed plan S4a: "CPU faults in mode 1 move to managed_sem plus the block mutex"): Rust
     * takes nv_rs_uvm_managed_sem for reading and the block's mutex and nothing else, as stock's uvm_va_space_cpu_fault
     * takes the VA space lock for reading and the block lock (uvm_va_space.c:2697-2780); otherwise nv_rs_uvm_lock
     * around them as before. Decided once at load. */
    bool global = !nv_rs_uvm_cpu_fault_lock_free();
    int rc;

    if (!handle)
        return VM_FAULT_SIGBUS;
    if (global)
        mutex_lock(&nv_rs_uvm_lock);
    rc = nv_rs_uvm_file_cpu_fault(handle->state, vma, (u64)vmf->address, (vmf->flags & FAULT_FLAG_WRITE) != 0,
                                  mkwrite);
    if (global)
        mutex_unlock(&nv_rs_uvm_lock);
    if (rc == 0)
        return VM_FAULT_NOPAGE;
    if (rc > 0)
        return VM_FAULT_NOPAGE | VM_FAULT_MAJOR;
    if (rc == -ENOMEM)
        return VM_FAULT_OOM;
    return VM_FAULT_SIGBUS;
}

static vm_fault_t nv_rs_uvm_vm_fault(struct vm_fault *vmf)
{
    return nv_rs_uvm_cpu_fault(vmf, false);
}

static vm_fault_t nv_rs_uvm_vm_page_mkwrite(struct vm_fault *vmf)
{
    return nv_rs_uvm_cpu_fault(vmf, true);
}

static const struct vm_operations_struct nv_rs_uvm_vm_ops_managed = {
    .open = nv_rs_uvm_vma_open_managed,
    .close = nv_rs_uvm_vma_close_managed,
    .fault = nv_rs_uvm_vm_fault,
    .page_mkwrite = nv_rs_uvm_vm_page_mkwrite,
};

static int nv_rs_uvm_mmap(struct file *file, struct vm_area_struct *vma)
{
    struct nv_rs_uvm_handle *handle = file->private_data;
    bool shared_rw;
    u32 tracked = 0;
    int rc;

    if (!handle)
        return -EBADFD;
    shared_rw = (vma->vm_flags & (VM_SHARED | VM_READ | VM_WRITE)) ==
                (VM_SHARED | VM_READ | VM_WRITE);
#if defined(NV_RS_HAVE_VMA_FLAGS_SET_WORD)
    vma_flags_set_word(&vma->flags, VM_MIXEDMAP | VM_DONTEXPAND | VM_DONTCOPY);
#elif defined(NV_RS_HAVE_VM_FLAGS_SET) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 3, 0)
    vm_flags_set(vma, VM_MIXEDMAP | VM_DONTEXPAND | VM_DONTCOPY);
#else
    vma->vm_flags |= VM_MIXEDMAP | VM_DONTEXPAND | VM_DONTCOPY;
#endif
    vma->vm_ops = &nv_rs_uvm_vm_ops;

    if (mutex_lock_interruptible(&nv_rs_uvm_lock))
        return -ERESTARTSYS;
    rc = nv_rs_uvm_file_mmap(handle->state, vma, (u64)vma->vm_start,
                             (u64)vma->vm_end,
                             (u64)vma->vm_pgoff << PAGE_SHIFT,
                             shared_rw, true, &tracked);
    mutex_unlock(&nv_rs_uvm_lock);
    /* a managed range of uvm_managed=1 follows its VMA's splits, forks and moves (uvm_mmap sets uvm_vm_ops_managed
     * and the wrapper, uvm.c:851-855); semaphore pools and the eager path keep the close-only ops */
    if (rc == 0 && tracked) {
        vma->vm_ops = &nv_rs_uvm_vm_ops_managed;
        vma->vm_private_data = vma;
    }
    if (nv_rs_runtime_engines() && rc != 0)
        pr_info("nvidia_rs: rt UVM mmap [0x%lx, 0x%lx) off=0x%lx rc=%d\n",
                vma->vm_start, vma->vm_end, vma->vm_pgoff << PAGE_SHIFT, rc);
    return rc;
}

static const struct file_operations nv_rs_uvm_fops = {
    .owner = THIS_MODULE,
    .open = nv_rs_uvm_open,
    .release = nv_rs_uvm_release,
    .mmap = nv_rs_uvm_mmap,
    .unlocked_ioctl = nv_rs_uvm_ioctl,
#ifdef CONFIG_COMPAT
    .compat_ioctl = nv_rs_uvm_compat_ioctl,
#endif
    /* Match stock 580.178.04 uvm_fops: omit .llseek (NULL -> -ESPIPE on all kernels). */
};

static struct miscdevice nv_rs_uvm_device = {
    .minor = MISC_DYNAMIC_MINOR,
    .name = "nvidia-rs-uvm",
    .fops = &nv_rs_uvm_fops,
    .mode = 0666,
};

int nv_rs_uvm_node_init(void)
{
    /* UVM ioctl layouts follow the userspace release of the RM API node (rm_api): the
     * 620.73.04 parameter blocks differ (UVM_FREE, UVM_UNREGISTER_CHANNEL). The RM API
     * node is initialized first (diagnostic.c) and has validated the value. */
    int err = nv_rs_uvm_set_client_abi(nv_rs_rmapi_client_abi());
    unsigned int i;

    if (err)
        return err;
    err = nv_rs_uvm_set_managed_mode(uvm_managed, uvm_managed_sys2m);
    if (err) {
        pr_err("nvidia_rs: uvm_managed=%u is not implemented (0, 1, 2, 3 or 4)\n", uvm_managed);
        return err;
    }
    for (i = 0; i < NV_RS_UVM_BLOCK_LOCKS; i++)
        mutex_init(&nv_rs_uvm_block_mutex[i]);
    /* uvm_r620_faults=3's prerequisites (uvm_managed 1 or 2, uvm_r620_kchan=2) are read once here; without them it runs
     * as 2, with one klog line (managed plan S4a: fail safe to the lower mode); then uvm_managed=2 without mode 3 in
     * effect runs as 1, with one klog line and a counter (stage S4b) */
    nv_rs_uvm_r620_resolve_mode();
    return misc_register(&nv_rs_uvm_device);
}

static void nv_rs_uvm_drain_cpu_dma_ht(void)
{
    unsigned long flags;
    struct nv_rs_uvm_cpu_dma_entry *e;
    struct hlist_node *tmp;
    HLIST_HEAD(dead);
    unsigned int bkt;

    spin_lock_irqsave(&nv_rs_uvm_cpu_dma_lock, flags);
    hash_for_each_safe(nv_rs_uvm_cpu_dma_ht, bkt, tmp, e, node) {
        hash_del(&e->node);
        hlist_add_head(&e->node, &dead);
    }
    spin_unlock_irqrestore(&nv_rs_uvm_cpu_dma_lock, flags);

    hlist_for_each_entry_safe(e, tmp, &dead, node) {
        dma_unmap_page(e->dev, e->dma, e->size, DMA_BIDIRECTIONAL);
        put_page(e->page);
        put_device(e->dev);
        kfree(e);
    }
}

void nv_rs_uvm_node_exit(void)
{
    nv_rs_uvm_fault_poll_stop();
    nv_rs_uvm_r620_nr_work_stop();
    nv_rs_uvm_r620_fault_poll_stop();
    nv_rs_uvm_r620_vram_refill_stop();
    nv_rs_uvm_r620_kill_flush();
    misc_deregister(&nv_rs_uvm_device);
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_node_cleanup();
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_uvm_drain_cpu_dma_ht();
}
