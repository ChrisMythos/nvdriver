// SPDX-License-Identifier: MIT
/* Character-device adapter for /dev/nvidia-rs-uvm. User memory is copied here;
 * all UVM ioctl and VA-space rules live in Rust (src/nvidia/src/uvm). */
#include <linux/cdev.h>
#include <linux/delay.h>
#include <linux/device.h>
#include <linux/dma-mapping.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/list.h>
#include <linux/memcontrol.h>
#include <linux/miscdevice.h>
#include <linux/version.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/rwsem.h>
#include <linux/sched.h>
#include <linux/sched/mm.h>
#include <linux/sched/stat.h>
#include <linux/sizes.h>
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/swiotlb.h>
#include <linux/sysfs.h>
#include <linux/uaccess.h>
#include <linux/vmalloc.h>
#include <linux/workqueue.h>
#ifdef CONFIG_COMPAT
#include <linux/compat.h>
#endif
#include "gpu_bridge.h"
#include "gpu_owner.h"
#include "dmabuf_p2p.h"
#include "lock_waiters.h"
#include "nv_rs_wq.h"
#include "rmapi_node.h"
#include "uvm_node.h"

#define NV_RS_UVM_INITIALIZE 0x30000001u
#define NV_RS_UVM_MAP_EXTERNAL_ALLOCATION 0x21
struct nv_rs_external_map_diagnostic {
    const char *stage;
    s32 gpu_minor;
    u64 mapped_bytes;
};

#define NV_RS_UVM_UNREGISTER_GPU_VASPACE 0x1a
#define NV_RS_UVM_UNREGISTER_CHANNEL 0x1c
#define NV_RS_UVM_FREE 0x22
#define NV_RS_UVM_UNREGISTER_GPU 0x26
#define NV_RS_UVM_MIGRATE 0x33
#define NV_RS_UVM_MIGRATE_RANGE_GROUP 0x35 /* 580 only: destination at 8, status at 24 */
#define NV_RS_UVM_MIGRATE_RANGE_GROUP_SIZE 0x20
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
/* How far the passes of a UVM_MIGRATE came (MigratePass in src/nvidia/kernel/uvm_node.rs). */
struct nv_rs_uvm_migrate_pass {
    u64 at;
    bool only_chunks;
    bool hand_over;
    bool mapped;
};
/* UVM_MIGRATE_PARAMS (nvidia-uvm/uvm_ioctl.h). */
struct nv_rs_uvm_migrate_params {
    u64 base;
    u64 length;
    u8 destination[16];
    u32 flags; /* bit 0: asynchronous */
    u64 semaphore;
    u32 payload;
    s32 cpu_node;
    u64 user_space[2];
    u32 status;
};
_Static_assert(sizeof(struct nv_rs_uvm_migrate_params) == 0x50, "UVM_MIGRATE_PARAMS");

extern size_t nv_rs_uvm_file_size(void);
extern size_t nv_rs_uvm_file_align(void);
extern const void *nv_rs_uvm_file_template(void);
extern int nv_rs_uvm_file_init(void *file);
extern int nv_rs_uvm_set_client_abi(u32 rm_api);
extern int nv_rs_uvm_route_size(u32 command, size_t *size);
extern int nv_rs_uvm_route_status_offset(u32 command, size_t *offset);
extern int nv_rs_uvm_file_route_size(const void *file, u32 command, size_t *size);
extern int nv_rs_uvm_file_route_status_offset(const void *file, u32 command, size_t *offset);
extern int nv_rs_uvm_file_ioctl(void *file, u32 command, u8 *block, size_t length,
                                bool mm_same, void *mm_other,
                                struct nv_rs_external_map_diagnostic *diagnostic,
                                const struct nv_rs_uvm_residency_samples *residency,
                                bool mmap_locked, bool rm_lock_held,
                                struct nv_rs_uvm_migrate_pass *migrate);
#define NV_RS_UVM_VMA_SEMAPHORE 0u
#define NV_RS_UVM_VMA_TRACKED   1u
#define NV_RS_UVM_VMA_EAGER     2u

extern int nv_rs_uvm_file_mmap(void *file, void *vma, u64 start, u64 end,
                               u64 offset, bool shared_rw, bool same_mm, u8 *tracked_out);
extern void nv_rs_uvm_file_vma_closed(void *file, u64 start, u64 end, bool tracked);
extern int nv_rs_uvm_file_teardown_stop(void *file, u64 start, bool rm_held);
extern int nv_rs_uvm_file_vma_split(void *file, u64 boundary);
extern bool nv_rs_uvm_file_is_semaphore(const void *file, u64 addr);
extern int nv_rs_uvm_file_cpu_fault(void *file, void *vma, u64 addr, bool write, bool mkwrite);
extern bool nv_rs_uvm_cpu_fault_lock_free(void);
extern void nv_rs_uvm_r620_resolve_mode(void);
extern int nv_rs_uvm_set_managed_mode(u32 mode, u32 sys2m);
extern void nv_rs_uvm_managed_counters(u64 *out, u32 n);
extern void nv_rs_uvm_file_release(void *file);
extern void nv_rs_uvm_node_cleanup(void);
extern void nv_rs_uvm_retire_gpu_page_trees(struct device *dev);
extern void nv_rs_uvm_vid_area_lost(u32 gpu_id);
extern bool nv_rs_uvm_gpu_has_va_space(u32 gpu_id);
extern bool nv_rs_uvm_drain_deferred_frees(void);
extern u32 nv_rs_uvm_service_replayable_faults(u32 *pages_mapped_out, u32 *replays_out,
                                               u32 *cancelled_gpu_id_out,
                                               u64 *cancelled_inst_ptr_out,
                                               u64 *cancelled_va_out);

static DEFINE_MUTEX(nv_rs_uvm_lock);
/* What changes GPU state holds the RM node lock too. It protects the GPU's RM objects and GSP-RM's
 * RPC channel, and comes before nv_rs_uvm_lock: with that one held it is only tried. Calls that need
 * both take them with nv_rs_uvm_lock_with_rm(). The fault worker trylocks both in this order.
 * The kernel calls our .mmap and vm_ops->close under mmap_lock. The RM ioctl pins user
 * pages before acquiring the RM node lock. The stock UVM bridge waits for the node lock
 * during page directory unset and channel stop with both rm_api and nv_rs_uvm_lock released. */
void nv_rs_rmapi_node_lock(void);
int nv_rs_rmapi_node_lock_interruptible(void);
int nv_rs_rmapi_node_trylock(void);
bool nv_rs_rmapi_node_trylock_bounded(void);
void nv_rs_rmapi_node_unlock(void);

static atomic_t nv_rs_uvm_lock_waiters = ATOMIC_INIT(0);
/* How many of them are passes of a migrate that do not hold RM's lock. */
static atomic_t nv_rs_uvm_migrate_waiters = ATOMIC_INIT(0);

static int nv_rs_uvm_lock_acquire_state(unsigned int state)
{
    return nv_rs_lock_counted(&nv_rs_uvm_lock, &nv_rs_uvm_lock_waiters, state);
}

static void nv_rs_uvm_lock_acquire(void)
{
    nv_rs_uvm_lock_acquire_state(TASK_UNINTERRUPTIBLE);
}

/* Whether a call waits for nv_rs_uvm_lock that should not wait for a whole pass of a migrate. A pass, which holds
 * that lock, asks between two blocks and may end early. Another migrate counts only with also_migrates, late in a long
 * pass: two that cut each other short would both pay for more passes, and gain nothing. One that waits with RM's lock
 * held always counts, because all RM calls wait with it. Only a hint, so it needs no order. */
bool nv_rs_uvm_call_waits(bool also_migrates);
bool nv_rs_uvm_call_waits(bool also_migrates)
{
    return atomic_read(&nv_rs_uvm_lock_waiters) > (also_migrates ? 0 : atomic_read(&nv_rs_uvm_migrate_waiters));
}

/* nv_rs_uvm_lock for a caller without RM's lock. migrate: a pass of a UVM_MIGRATE (nv_rs_uvm_call_waits). */
static int nv_rs_uvm_lock_wait(unsigned int state, bool migrate)
{
    int err;

    if (migrate)
        atomic_inc(&nv_rs_uvm_migrate_waiters);
    err = nv_rs_uvm_lock_acquire_state(state);
    if (migrate)
        atomic_dec(&nv_rs_uvm_migrate_waiters);
    return err;
}

/* RM's lock. It has no killable wait: any signal ends one that is not TASK_UNINTERRUPTIBLE. */
static int nv_rs_uvm_rm_lock(unsigned int state)
{
    if (state != TASK_UNINTERRUPTIBLE)
        return nv_rs_rmapi_node_lock_interruptible();
    nv_rs_rmapi_node_lock();
    return 0;
}

/* Takes RM's lock and nv_rs_uvm_lock, or returns -EINTR with neither. The holder of nv_rs_uvm_lock may be a pass of
 * a migrate, which takes more than 1 ms, and all RM calls of all programs would wait for it too if this caller waited
 * with RM's lock. So it gives that back, waits with nothing held and then tries for RM's lock, which closes no circle:
 * others may wait in the other order. If RM's lock is busy at every try, both waits begin again, once, in the normal
 * order. More rounds would each cost another pass, and beside steady RM calls they need not come to an end.
 * Stock never waits for its VA space lock with RM's locks held: those are taken after it, inside each call into RM
 * (620.73.04 uvm_lock.h:533-538). */
static int nv_rs_uvm_lock_with_rm(unsigned int state, bool migrate)
{
    int err = nv_rs_uvm_rm_lock(state);

    if (err || mutex_trylock(&nv_rs_uvm_lock))
        return err;
    nv_rs_rmapi_node_unlock();
    err = nv_rs_uvm_lock_wait(state, migrate);
    if (err || nv_rs_rmapi_node_trylock_bounded())
        return err;
    mutex_unlock(&nv_rs_uvm_lock);
    err = nv_rs_uvm_rm_lock(state);
    if (err)
        return err;
    err = nv_rs_uvm_lock_acquire_state(state);
    if (err)
        nv_rs_rmapi_node_unlock();
    return err;
}

bool nv_rs_uvm_drain_deferred_work(void);
extern void nv_rs_uvm_queue_backing_reclaim(bool retry);

bool nv_rs_uvm_drain_deferred_work(void)
{
    bool pending;

    nv_rs_uvm_lock_with_rm(TASK_UNINTERRUPTIBLE, false);
    pending = nv_rs_uvm_drain_deferred_frees();
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
    return pending;
}

static void nv_rs_uvm_drain_work_fn(struct work_struct *work)
{
    (void)work;
    if (nv_rs_uvm_drain_deferred_work())
        nv_rs_uvm_queue_backing_reclaim(true);
}

static DECLARE_WORK(nv_rs_uvm_drain_work, nv_rs_uvm_drain_work_fn);

void nv_rs_uvm_schedule_deferred_drain(void)
{
    schedule_work(&nv_rs_uvm_drain_work);
}

/* Demand-paged UVM managed memory (managed plan S1-S7):
 * 0 = eager (4 KiB pages populated & pinned up front),
 * 1 = managed CPU faults / lazy demand-paged,
 * 2 = GPU demand-paged managed VRAM on fault (with CPU migration),
 * 3 = eviction + thrashing control (requires uvm_r620_faults=3). */
static unsigned int uvm_managed = 2;
module_param(uvm_managed, uint, 0444);
MODULE_PARM_DESC(uvm_managed, "UVM managed memory mode (0 eager, 1 managed, 2 VRAM fault demand, 3+ eviction; default 2)");

static unsigned int uvm_r620_vram_cap_mb = 4096;
module_param(uvm_r620_vram_cap_mb, uint, 0444);
MODULE_PARM_DESC(uvm_r620_vram_cap_mb, "R620 UVM managed VRAM pool cap in MiB (0 = uncapped, default 4096)");

u32 nv_rs_uvm_r620_vram_cap_mb(void);
u32 nv_rs_uvm_r620_vram_cap_mb(void)
{
    return uvm_r620_vram_cap_mb;
}

static unsigned int uvm_managed_sys2m = 1;
module_param(uvm_managed_sys2m, uint, 0444);
MODULE_PARM_DESC(uvm_managed_sys2m, "Allow 2 MiB order-9 sysmem pages in managed blocks (default 1)");

static unsigned int uvm_r620_kchan = 2;
module_param(uvm_r620_kchan, uint, 0444);
MODULE_PARM_DESC(uvm_r620_kchan, "R620 UVM kernel copy channel (0 off, 1 probe/self-test, 2 managed pushes; default 2)");

u32 nv_rs_uvm_r620_kchan(void);
u32 nv_rs_uvm_r620_kchan(void)
{
    return uvm_r620_kchan;
}

static unsigned int uvm_r620_kchan_hang;
module_param(uvm_r620_kchan_hang, uint, 0444);
MODULE_PARM_DESC(uvm_r620_kchan_hang, "Debug: inject R620 UVM channel timeout on self-test/push");

u32 nv_rs_uvm_r620_kchan_hang(void);
u32 nv_rs_uvm_r620_kchan_hang(void)
{
    return uvm_r620_kchan_hang;
}

static unsigned int uvm_r620_faults = 3;
module_param(uvm_r620_faults, uint, 0444);
MODULE_PARM_DESC(uvm_r620_faults, "R620 replayable/non-replayable fault servicing (0 off, 1 probe, 2 service, 3 managed; default 3)");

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

static unsigned int uvm_r620_test_revoke;
module_param(uvm_r620_test_revoke, uint, 0444);
MODULE_PARM_DESC(uvm_r620_test_revoke, "Debug: revoke GPU PTEs on CPU migrate in mode 3");

u32 nv_rs_uvm_r620_test_revoke(void);
u32 nv_rs_uvm_r620_test_revoke(void)
{
    return uvm_r620_test_revoke;
}

static unsigned int uvm_r620_fault_irq = 1;
module_param(uvm_r620_fault_irq, uint, 0444);
MODULE_PARM_DESC(uvm_r620_fault_irq, "R620 fault IRQ delivery (0 poll, 1 HW IRQ + fallback, 2 probe only; default 1)");

u32 nv_rs_uvm_r620_fault_irq(void);
u32 nv_rs_uvm_r620_fault_irq(void)
{
    return uvm_r620_fault_irq;
}

static unsigned int uvm_r620_fault_look_us;
module_param(uvm_r620_fault_look_us, uint, 0644);
MODULE_PARM_DESC(uvm_r620_fault_look_us, "How long the R620 fault thread looks for a next fault before it arms the interrupt again, in us (0 not at all, at most 50; default 0)");

u32 nv_rs_uvm_r620_fault_look_us(void);
u32 nv_rs_uvm_r620_fault_look_us(void)
{
    return READ_ONCE(uvm_r620_fault_look_us);
}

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

/* Zeroed 4 KiB sysmem page helpers for the 5-level GPU page-table tree
 * (streaming-mapped under the widened DMA mask) and UVM semaphore pools,
 * plus 16 KiB coherent contiguous ring for GV100 replayable faults. */
void *nv_rs_uvm_dev_get(u32 gpu_id);
void nv_rs_uvm_dev_put(void *dev_ptr);
int nv_rs_uvm_alloc_pt_page_for_dev(void *dev_ptr, u64 *dma_out, void **cpu_out,
                                    bool *coherent_out);
void nv_rs_uvm_free_pt_page_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                                    bool coherent);
int nv_rs_uvm_alloc_pt_page(u64 *phys_out, void **cpu_out);
void nv_rs_uvm_free_pt_page(void *cpu_ptr);
int nv_rs_uvm_alloc_fault_ring(u32 gpu_id, u64 *dma_out, void **cpu_out,
                               void **dev_out, u32 *entries_out);
void nv_rs_uvm_free_fault_ring(void *dev_ptr, void *cpu_ptr, u64 dma_addr);
u64 nv_rs_uvm_cpu_to_phys(void *cpu_ptr);
u64 nv_rs_uvm_cpu_to_dma(u32 gpu_id, void *cpu_ptr);
void nv_rs_uvm_fault_poll_start(void);
void nv_rs_uvm_fault_poll_stop(void);
void nv_rs_uvm_write64_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                               bool coherent, u32 offset, u64 val);
void nv_rs_uvm_write64_batch_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                                     bool coherent, u32 first_offset,
                                     const u64 *vals, u32 count);
void nv_rs_uvm_zero64_batch_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                                    bool coherent, u32 first_offset, u32 count);
void nv_rs_uvm_write32(void *cpu_ptr, u32 offset, u32 val);
u64 nv_rs_uvm_read64(const void *cpu_ptr, u32 offset);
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
void nv_rs_uvm_cond_resched(void);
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
            pr_err("NVRM: Xid (PCI:%04x:%02x:%02x.0): 31, Channel %08x, TSG %u, FaultVA 0x%llx (inst=0x%llx notified=%u gr_st=0x%x ctx=0x%x eng=0x%x)\n",
                   (cancelled_gpu_id >> 16) & 0xffffu, (cancelled_gpu_id >> 8) & 0xffu,
                   cancelled_gpu_id & 0xffu,
                   chid, tsg_id, (unsigned long long)cancelled_va,
                   (unsigned long long)cancelled_inst_ptr, notified,
                   diag[0], diag[1], diag[2]);
        }
    }
    if (atomic_read(&nv_rs_uvm_fault_poll_active))
        queue_delayed_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_uvm_fault_work, 1);
}

void nv_rs_uvm_fault_poll_start(void)
{
    atomic_set(&nv_rs_uvm_fault_poll_active, 1);
    queue_delayed_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_uvm_fault_work, 1);
}

void nv_rs_uvm_fault_poll_stop(void)
{
    atomic_set(&nv_rs_uvm_fault_poll_active, 0);
    cancel_delayed_work_sync(&nv_rs_uvm_fault_work);
}

static DEFINE_MUTEX(nv_rs_uvm_r620_fault_mutex);
/* Calls that wait for the mutex. The two work items below are not counted: the poller does not run beside the fault
 * interrupt, and a packet that the other one takes the mutex for ends a look by itself. */
static atomic_t nv_rs_uvm_r620_fault_waiters = ATOMIC_INIT(0);
static atomic_t nv_rs_uvm_r620_fault_active = ATOMIC_INIT(0);
static void nv_rs_uvm_r620_fault_work_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_rs_uvm_r620_fault_work, nv_rs_uvm_r620_fault_work_fn);
extern u32 nv_rs_uvm_r620_fault_service(void);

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
        us = next & ~NV_RS_R620_POLL_SHORT;
        if (us != 0 && atomic_read(&nv_rs_uvm_r620_fault_active))
            usleep_range(us, us + NV_RS_R620_POLL_SLACK_US);
    }
    if (atomic_read(&nv_rs_uvm_r620_fault_active))
        queue_delayed_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_uvm_r620_fault_work, next != 0 ? 0 : 1);
}

void nv_rs_uvm_r620_fault_lock(void);
void nv_rs_uvm_r620_fault_lock(void)
{
    nv_rs_lock_counted(&nv_rs_uvm_r620_fault_mutex, &nv_rs_uvm_r620_fault_waiters, TASK_UNINTERRUPTIBLE);
}

/* Whether the fault thread, which holds the mutex, may go on looking for a next fault: no call waits for the mutex and
 * no other task for this CPU. That task may be the program that makes the next fault. */
bool nv_rs_uvm_r620_fault_look_on(void);
bool nv_rs_uvm_r620_fault_look_on(void)
{
    return atomic_read(&nv_rs_uvm_r620_fault_waiters) == 0 && single_task_running() && !need_resched();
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
    queue_delayed_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_uvm_r620_fault_work, 1);
}

void nv_rs_uvm_r620_fault_poll_stop(void);
void nv_rs_uvm_r620_fault_poll_stop(void)
{
    atomic_set(&nv_rs_uvm_r620_fault_active, 0);
    cancel_delayed_work_sync(&nv_rs_uvm_r620_fault_work);
}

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

    if (nv_rs_uvm_r620_nr_peek_pending() != 0) {
        mutex_lock(&nv_rs_uvm_r620_fault_mutex);
        popped = nv_rs_uvm_r620_nr_service();
        mutex_unlock(&nv_rs_uvm_r620_fault_mutex);
    }

    spin_lock(&nv_rs_uvm_r620_nr_lock);
    if (nv_rs_uvm_r620_nr_armed)
        queue_delayed_work(
            NV_RS_SYSTEM_PERCPU_WQ,
            &nv_rs_uvm_r620_nr_work,
            popped ? 0 : msecs_to_jiffies(250));
    spin_unlock(&nv_rs_uvm_r620_nr_lock);
}

void nv_rs_uvm_r620_nr_work_start(void);
void nv_rs_uvm_r620_nr_work_start(void)
{
    spin_lock(&nv_rs_uvm_r620_nr_lock);
    nv_rs_uvm_r620_nr_armed = true;
    queue_delayed_work(NV_RS_SYSTEM_PERCPU_WQ, &nv_rs_uvm_r620_nr_work, msecs_to_jiffies(250));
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

void nv_rs_uvm_r620_nr_work_disarm(void);
void nv_rs_uvm_r620_nr_work_disarm(void)
{
    spin_lock(&nv_rs_uvm_r620_nr_lock);
    nv_rs_uvm_r620_nr_armed = false;
    spin_unlock(&nv_rs_uvm_r620_nr_lock);
}

void nv_rs_uvm_r620_nr_work_stop(void);
void nv_rs_uvm_r620_nr_work_stop(void)
{
    spin_lock(&nv_rs_uvm_r620_nr_lock);
    nv_rs_uvm_r620_nr_armed = false;
    spin_unlock(&nv_rs_uvm_r620_nr_lock);
    cancel_delayed_work_sync(&nv_rs_uvm_r620_nr_work);
}

static DEFINE_SPINLOCK(nv_rs_uvm_vram_pool_lock);
static bool nv_rs_uvm_r620_vram_refill_armed;
static void nv_rs_uvm_r620_vram_refill_work_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_rs_uvm_r620_vram_refill_work, nv_rs_uvm_r620_vram_refill_work_fn);
extern void nv_rs_uvm_r620_vram_refill_run(void);

/* Delay normal managed-free CE scrub drain so short post-free workloads (such as
 * event/sync microbenchmarks right after a large cuMemFree) do not contend with
 * background COPY2 scrubbing; demand refills, quarantine, ring pressure, and RM
 * VRAM OOM still expedite or drain immediately. */
#define NV_RS_UVM_VRAM_FREE_DRAIN_DELAY_MS 100U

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

void nv_rs_uvm_r620_vram_refill_arm_locked(void);
void nv_rs_uvm_r620_vram_refill_arm_locked(void)
{
    nv_rs_uvm_r620_vram_refill_armed = true;
}

void nv_rs_uvm_r620_vram_refill_kick_locked(void);
void nv_rs_uvm_r620_vram_refill_kick_locked(void)
{
    if (nv_rs_uvm_r620_vram_refill_armed)
        mod_delayed_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_uvm_r620_vram_refill_work, 0);
}

void nv_rs_uvm_r620_vram_refill_kick_deferred_locked(void);
void nv_rs_uvm_r620_vram_refill_kick_deferred_locked(void)
{
    if (nv_rs_uvm_r620_vram_refill_armed)
        queue_delayed_work(NV_RS_SYSTEM_DFL_WQ,
                           &nv_rs_uvm_r620_vram_refill_work,
                           msecs_to_jiffies(NV_RS_UVM_VRAM_FREE_DRAIN_DELAY_MS));
}

void nv_rs_uvm_r620_vram_refill_disarm_locked(void);
void nv_rs_uvm_r620_vram_refill_disarm_locked(void)
{
    nv_rs_uvm_r620_vram_refill_armed = false;
}

void nv_rs_uvm_r620_vram_refill_stop(void);
void nv_rs_uvm_r620_vram_refill_stop(void)
{
    spin_lock(&nv_rs_uvm_vram_pool_lock);
    nv_rs_uvm_r620_vram_refill_armed = false;
    spin_unlock(&nv_rs_uvm_vram_pool_lock);
    cancel_delayed_work_sync(&nv_rs_uvm_r620_vram_refill_work);
}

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

static void nv_rs_uvm_r620_kill_flush(void)
{
    flush_work(&nv_rs_uvm_r620_kill_work);
}

u32 nv_rs_uvm_cpu_va_bits(void);
u32 nv_rs_uvm_cpu_va_bits(void)
{
    return fls64(TASK_SIZE - 1) + 1;
}

/* Mirrors `UvmCpuDmaRecord` in `src/nvidia/src/rmapi/alloc_registry.rs`. */
struct nv_rs_uvm_cpu_dma_record {
    void *cpu_ptr;
    struct page *page;
    u32 gpu_id;
    struct device *dev;
    u64 dma;
};

extern bool nv_rs_uvm_dma_find(void *cpu_ptr, u32 gpu_id, u64 *dma_out);
extern int nv_rs_uvm_dma_cached_prefix(void *const *cpu_pages, u32 gpu_id, u64 first_dma, u32 count);
extern int nv_rs_uvm_dma_insert(void *cpu_ptr, struct page *page, u32 gpu_id,
                                struct device *dev, u64 dma, u64 *existing_dma_out);
extern bool nv_rs_uvm_dma_pop_cpu(void *cpu_ptr, struct nv_rs_uvm_cpu_dma_record *out);
extern u32 nv_rs_uvm_dma_detach_dev(struct device *dev);
extern u32 nv_rs_uvm_dma_pop_detached_batch(u32 *head,
                                          struct nv_rs_uvm_cpu_dma_record *out, u32 capacity);
extern u32 nv_rs_uvm_dma_pop_batch(struct nv_rs_uvm_cpu_dma_record *out, u32 capacity);
extern void nv_rs_uvm_dma_release_storage(void);

/* Leaf mutex serializing Rust's `UvmCpuDmaLedger` (never acquires uvm or rmapi locks). */
static DEFINE_MUTEX(nv_rs_uvm_cpu_dma_lock);

void *nv_rs_uvm_dev_get(u32 gpu_id)
{
    struct device *dev = nv_rs_rmapi_gpu_device_get(gpu_id);
    if (dev)
        nv_rs_rmapi_gpu_negotiate_dma(gpu_id, nv_rs_rmapi_gpu_dma_bits(gpu_id));
    return dev;
}

void nv_rs_uvm_dev_put(void *dev_ptr)
{
    if (dev_ptr)
        put_device(dev_ptr);
}

int nv_rs_uvm_alloc_pt_page_for_dev(void *dev_ptr, u64 *dma_out, void **cpu_out,
                                    bool *coherent_out)
{
    struct device *dev = dev_ptr;
    struct page *page;
    dma_addr_t dma = 0;
    void *cpu;

    if (!dma_out || !cpu_out || !coherent_out)
        return -EINVAL;
    *coherent_out = false;
    if (dev) {
        u64 mask = dma_get_mask(dev);
        u64 limit = dev->bus_dma_limit ? min(mask, dev->bus_dma_limit) : mask;

        /* Prefer normal-memory streaming DMA under the widened DMA mask rather
         * than dma_alloc_coherent(). Probe keeps coherent_dma_mask at 32 bits
         * for 32-bit DMA leases, so coherent page-table pages pull from
         * ZONE_DMA32 and exhaust it under large multi-GPU cudaHostRegister
         * mappings. Skip streaming DMA whenever swiotlb could bounce the page
         * (swiotlb=force, confidential computing, or a page above the device's
         * direct DMA limit), because dma_sync_single_for_device() copies into
         * a bounce buffer with memcpy (which is not guaranteed atomic for 8B
         * GPU PTE/PDE updates) and fall back to dma_alloc_coherent() instead. */
        if (!is_swiotlb_force_bounce(dev) && limit > DMA_BIT_MASK(32)) {
            page = alloc_page(GFP_KERNEL | __GFP_ZERO);
            if (!page)
                return -ENOMEM;
            if ((u64)PFN_PHYS(page_to_pfn(page)) + PAGE_SIZE - 1 <= limit) {
                dma = dma_map_page(dev, page, 0, PAGE_SIZE, DMA_TO_DEVICE);
                if (!dma_mapping_error(dev, dma)) {
                    *dma_out = (u64)dma;
                    *cpu_out = page_address(page);
                    *coherent_out = false;
                    return 0;
                }
            }
            __free_page(page);
        }

        cpu = dma_alloc_coherent(dev, PAGE_SIZE, &dma, GFP_KERNEL);
        if (!cpu)
            return -ENOMEM;
        memset(cpu, 0, PAGE_SIZE);
        *dma_out = (u64)dma;
        *cpu_out = cpu;
        *coherent_out = true;
        return 0;
    }
    return nv_rs_uvm_alloc_pt_page(dma_out, cpu_out);
}

void nv_rs_uvm_free_pt_page_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                                    bool coherent)
{
    struct device *dev = dev_ptr;
    if (!cpu_ptr)
        return;
    if (dev) {
        if (coherent) {
            dma_free_coherent(dev, PAGE_SIZE, cpu_ptr, (dma_addr_t)dma_addr);
        } else {
            dma_unmap_page(dev, (dma_addr_t)dma_addr, PAGE_SIZE, DMA_TO_DEVICE);
            __free_page(virt_to_page(cpu_ptr));
        }
    } else {
        free_page((unsigned long)cpu_ptr);
    }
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
    p = alloc_pages(GFP_KERNEL_ACCOUNT | __GFP_ZERO, 2);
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
    struct device *dev;
    struct page *page;
    dma_addr_t dma;
    u64 existing = 0;
    int rc;

    if (!cpu_ptr)
        return 0;

    mutex_lock(&nv_rs_uvm_cpu_dma_lock);
    if (nv_rs_uvm_dma_find(cpu_ptr, gpu_id, &existing)) {
        mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
        return existing;
    }
    mutex_unlock(&nv_rs_uvm_cpu_dma_lock);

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

    mutex_lock(&nv_rs_uvm_cpu_dma_lock);
    rc = nv_rs_uvm_dma_insert(cpu_ptr, page, gpu_id, dev, (u64)dma, &existing);
    mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
    if (rc == 0)
        return (u64)dma;

    dma_unmap_page(dev, dma, PAGE_SIZE, DMA_BIDIRECTIONAL);
    put_page(page);
    put_device(dev);
    return rc == 1 ? existing : 0;
}

/* Read-only batch of already mapped pages, never creates a DMA mapping.
 * The outer fault-service locks retain the existing range/engine lifetime;
 * this leaf mutex is acquired in the same order as cpu_to_dma(). */
int nv_rs_uvm_cached_dma_prefix(u32 gpu_id, void *const *cpu_pages, u64 first_dma, u32 count);
int nv_rs_uvm_cached_dma_prefix(u32 gpu_id, void *const *cpu_pages, u64 first_dma, u32 count)
{
    int matched;
    if (!cpu_pages || !count || count > 32 || !cpu_pages[0])
        return -1;
    mutex_lock(&nv_rs_uvm_cpu_dma_lock);
    matched = nv_rs_uvm_dma_cached_prefix(cpu_pages, gpu_id, first_dma, count);
    mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
    return matched;
}

static void nv_rs_uvm_unmap_cpu_dma(void *cpu_ptr)
{
    struct nv_rs_uvm_cpu_dma_record rec;

    if (!cpu_ptr)
        return;
    for (;;) {
        bool found;
        size_t sz;

        mutex_lock(&nv_rs_uvm_cpu_dma_lock);
        found = nv_rs_uvm_dma_pop_cpu(cpu_ptr, &rec);
        mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
        if (!found)
            break;
        sz = PAGE_SIZE << compound_order(rec.page);
        dma_unmap_page(rec.dev, (dma_addr_t)rec.dma, sz, DMA_BIDIRECTIONAL);
        put_page(rec.page);
        put_device(rec.dev);
    }
}

void nv_rs_uvm_unmap_gpu_dev(struct device *dev)
{
    struct nv_rs_uvm_cpu_dma_record records[16] = {};
    u32 dead_head;

    if (!dev)
        return;
    mutex_lock(&nv_rs_uvm_cpu_dma_lock);
    dead_head = nv_rs_uvm_dma_detach_dev(dev);
    mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
    while (dead_head) {
        u32 count, i;

        mutex_lock(&nv_rs_uvm_cpu_dma_lock);
        count = nv_rs_uvm_dma_pop_detached_batch(&dead_head, records, ARRAY_SIZE(records));
        mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
        if (!count)
            break;
        for (i = 0; i < count; i++) {
            size_t sz = PAGE_SIZE << compound_order(records[i].page);
            dma_unmap_page(records[i].dev, (dma_addr_t)records[i].dma,
                           sz, DMA_BIDIRECTIONAL);
            put_page(records[i].page);
            put_device(records[i].dev);
        }
    }
}

void *nv_rs_uvm_chunk_alloc(u32 order)
{
    return nv_rs_uvm_chunk_alloc_flags(order, true);
}

void *nv_rs_uvm_chunk_alloc_flags(u32 order, bool account)
{
    return nv_rs_uvm_chunk_alloc_ex(order, account, true);
}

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

void nv_rs_uvm_chunk_free(void *kva)
{
    if (!kva)
        return;
    nv_rs_uvm_unmap_cpu_dma(kva);
    put_page(virt_to_page(kva));
}

int nv_rs_uvm_chunk_dma_map(void *dev_ptr, u32 gpu_id, void *kva, u64 size, u64 *dma_out)
{
    struct device *dev = dev_ptr;
    struct page *page;
    dma_addr_t dma;
    u64 existing = 0;
    int rc;

    if (!kva || !dma_out || !size)
        return -EINVAL;
    page = virt_to_page(kva);
    mutex_lock(&nv_rs_uvm_cpu_dma_lock);
    if (nv_rs_uvm_dma_find(kva, gpu_id, &existing)) {
        *dma_out = existing;
        mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
        return 0;
    }
    mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
    if (!dev) {
        *dma_out = (u64)PFN_PHYS(page_to_pfn(page));
        return 0;
    }

    get_page(page);
    dma = dma_map_page(dev, page, 0, size, DMA_BIDIRECTIONAL);
    if (dma_mapping_error(dev, dma)) {
        put_page(page);
        return -ENOMEM;
    }
    get_device(dev);
    mutex_lock(&nv_rs_uvm_cpu_dma_lock);
    rc = nv_rs_uvm_dma_insert(kva, page, gpu_id, dev, (u64)dma, &existing);
    mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
    if (rc == 0) {
        *dma_out = (u64)dma;
        return 0;
    }
    dma_unmap_page(dev, dma, size, DMA_BIDIRECTIONAL);
    put_page(page);
    put_device(dev);
    if (rc == 1) {
        *dma_out = existing;
        return 0;
    }
    return -ENOMEM;
}

struct nv_rs_uvm_handle {
    void *state;
    /* Per-file address_space (stock uvm_open, uvm.c:152-177) so unmap_mapping_range
     * never zaps PTEs of another /dev/nvidia-uvm open sharing the same offset. */
    struct address_space *mapping;
    /* Leaf rw_semaphore matching stock uvm_va_block_map's vma_wrapper->lock: serializes
     * restoring vma->vm_page_prot = vm_get_page_prot(vma->vm_flags) against concurrent
     * faults/inserts after Linux vma_wants_writenotify() strips _PAGE_RW on .page_mkwrite VMAs. */
    struct rw_semaphore vma_prot_lock;
    /* struct nv_rs_uvm_migrate_job in the order of their calls, under nv_rs_uvm_lock. */
    struct list_head migrate_jobs;
    struct work_struct migrate_work;
};

/* Synchronize vma->vm_page_prot with pure vm_get_page_prot(vma->vm_flags) (never _PAGE_DIRTY,
 * preventing x86 CET _PAGE_DIRTY && !_PAGE_RW shadow-stack PTEs on mprotect(PROT_READ)) while
 * returning handle->vma_prot_lock held for reading across vm_insert_page(s). Matches stock
 * nvidia-uvm.ko (uvm_va_block_map: down_read -> compare -> up_read/down_write/store/downgrade_write). */
static struct rw_semaphore *nv_rs_uvm_vma_prot_read_lock(struct vm_area_struct *vma)
{
    struct nv_rs_uvm_handle *handle = vma->vm_file ? vma->vm_file->private_data : NULL;
    struct rw_semaphore *lock = handle ? &handle->vma_prot_lock : NULL;
    pgprot_t target_prot = vm_get_page_prot(vma->vm_flags);

    if (!lock)
        return NULL;
    down_read(lock);
    if (pgprot_val(vma->vm_page_prot) != pgprot_val(target_prot)) {
        up_read(lock);
        down_write(lock);
        if (pgprot_val(vma->vm_page_prot) != pgprot_val(target_prot))
            vma->vm_page_prot = target_prot;
        downgrade_write(lock);
    }
    return lock;
}

int nv_rs_uvm_insert_pages(void *vma_ptr, u64 window_va, void *chunk, bool array, u32 first, u32 count,
                           u64 upgrade_va)
{
    struct vm_area_struct *vma = vma_ptr;
    struct rw_semaphore *prot_lock;
    struct page *batch[64];
    u64 va0, va1;
    u32 cur_i, end_i;
    int ret = 0;

    if (!vma || !chunk || first > 512 || count > 512 - first)
        return -EINVAL;
    if (upgrade_va)
        unmap_mapping_range(vma->vm_file->f_mapping, upgrade_va, PAGE_SIZE, 1);
    va0 = max_t(u64, window_va + (u64)first * PAGE_SIZE, (u64)vma->vm_start);
    va1 = min_t(u64, window_va + (u64)(first + count) * PAGE_SIZE, (u64)vma->vm_end);
    if (va0 >= va1)
        return 0;
    cur_i = (u32)((va0 - window_va) >> PAGE_SHIFT);
    end_i = (u32)((va1 - window_va) >> PAGE_SHIFT);
    prot_lock = nv_rs_uvm_vma_prot_read_lock(vma);
    while (cur_i < end_i) {
        u32 run = 0;
        u32 run_start = cur_i;

        while (cur_i < end_i && run < ARRAY_SIZE(batch)) {
            void *kva = array ? ((void **)chunk)[cur_i] : (u8 *)chunk + (size_t)cur_i * PAGE_SIZE;

            if (!kva)
                break;
            batch[run++] = virt_to_page(kva);
            cur_i++;
        }
        if (run == 0) {
            cur_i++;
            continue;
        }
        if (run == 1) {
            int rc = vm_insert_page(vma, (unsigned long)(window_va + (u64)run_start * PAGE_SIZE),
                                    batch[0]);
            if (rc && rc != -EBUSY) {
                ret = rc;
                goto out;
            }
        } else {
            unsigned long nr = run;
            u64 run_addr = window_va + (u64)run_start * PAGE_SIZE;
            int rc = vm_insert_pages(vma, (unsigned long)run_addr, batch, &nr);

            if (rc == -EBUSY || rc == -EINVAL) {
                u32 done = (u32)(run - nr);
                u32 k;

                for (k = done; k < run; k++) {
                    int rc2 = vm_insert_page(vma,
                                             (unsigned long)(run_addr + (u64)k * PAGE_SIZE),
                                             batch[k]);
                    if (rc2 && rc2 != -EBUSY) {
                        ret = rc2;
                        goto out;
                    }
                }
            } else if (rc) {
                ret = rc;
                goto out;
            }
        }
    }
out:
    if (prot_lock)
        up_read(prot_lock);
    return ret;
}

static const struct vm_operations_struct nv_rs_uvm_vm_ops_managed;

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

void nv_rs_uvm_unmap_cpu_range(void *mapping_ptr, u64 offset, u64 len)
{
    struct address_space *mapping = mapping_ptr;

    if (!mapping || !len)
        return;
    unmap_mapping_range(mapping, (loff_t)offset, (loff_t)len, 1);
}

void nv_rs_uvm_retire_pci_dma(struct device *dev)
{
    nv_rs_uvm_lock_acquire();
    nv_rs_uvm_retire_gpu_page_trees(dev);
    nv_rs_uvm_unmap_gpu_dev(dev);
    mutex_unlock(&nv_rs_uvm_lock);
}

/* GA10x end (ga10x.rs) calls this under the RM API node lock, before the GPU's kernel-side video memory allocator
 * and its BAR1 window go: page trees with tables there stop using them (same rmapi -> uvm order as elsewhere). */
void nv_rs_uvm_vid_area_ending(u32 gpu_id)
{
    nv_rs_uvm_lock_acquire();
    nv_rs_uvm_vid_area_lost(gpu_id);
    mutex_unlock(&nv_rs_uvm_lock);
}

bool nv_rs_uvm_gpu_in_use(u32 gpu_id)
{
    bool in_use;

    nv_rs_uvm_lock_acquire();
    in_use = nv_rs_uvm_gpu_has_va_space(gpu_id);
    mutex_unlock(&nv_rs_uvm_lock);
    return in_use;
}

void nv_rs_uvm_write32(void *cpu_ptr, u32 offset, u32 val)
{
    if (cpu_ptr && offset <= PAGE_SIZE - sizeof(u32)) {
        smp_wmb();
        WRITE_ONCE(*(u32 *)((u8 *)cpu_ptr + offset), val);
    }
}

/* UVM kernel memory is charged to the caller's memory cgroup, as stock nvidia-uvm does
 * (uvm_mem.c NV_UVM_GFP_FLAGS_ACCOUNT). */
void *nv_rs_uvm_kvzalloc(size_t size)
{
    return kvzalloc(size, GFP_KERNEL_ACCOUNT);
}

/* Budget for eagerly allocated UVM kernel pages (semaphore pools, managed mmap ranges):
 * half of RAM, like the RM sysmem budget on a runtime engine. */
u64 nv_rs_uvm_eager_budget_bytes(void)
{
    return ((u64)totalram_pages() << PAGE_SHIFT) / 2;
}

void nv_rs_uvm_kvfree(void *ptr)
{
    kvfree(ptr);
}

void nv_rs_uvm_cond_resched(void)
{
    cond_resched();
}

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
    p = alloc_page(GFP_KERNEL_ACCOUNT | __GFP_ZERO);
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

void nv_rs_uvm_write64_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                               bool coherent, u32 offset, u64 val)
{
    struct device *dev = dev_ptr;

    if (!cpu_ptr || offset > PAGE_SIZE - sizeof(u64))
        return;
    if (dev && !coherent)
        dma_sync_single_for_cpu(dev, (dma_addr_t)(dma_addr + offset),
                                sizeof(u64), DMA_TO_DEVICE);
    smp_wmb();
    WRITE_ONCE(*(u64 *)((u8 *)cpu_ptr + offset), val);
    if (dev && !coherent)
        dma_sync_single_for_device(dev, (dma_addr_t)(dma_addr + offset),
                                   sizeof(u64), DMA_TO_DEVICE);
}

static void nv_rs_uvm_store64_batch_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                                            bool coherent, u32 first_offset,
                                            const u64 *vals, u32 count)
{
    struct device *dev = dev_ptr;
    size_t bytes;
    u64 *dst;
    u32 i;

    if (!cpu_ptr || count == 0 || count > PAGE_SIZE / sizeof(u64))
        return;
    bytes = (size_t)count * sizeof(u64);
    if (first_offset > PAGE_SIZE - bytes || (first_offset & (sizeof(u64) - 1)) != 0)
        return;
    if (dev && !coherent)
        dma_sync_single_for_cpu(dev, (dma_addr_t)(dma_addr + first_offset),
                                bytes, DMA_TO_DEVICE);
    smp_wmb();
    dst = (u64 *)((u8 *)cpu_ptr + first_offset);
    if (vals) {
        for (i = 0; i < count; i++)
            WRITE_ONCE(dst[i], vals[i]);
    } else {
        for (i = 0; i < count; i++)
            WRITE_ONCE(dst[i], 0);
    }
    smp_wmb();
    if (dev && !coherent)
        dma_sync_single_for_device(dev, (dma_addr_t)(dma_addr + first_offset),
                                   bytes, DMA_TO_DEVICE);
}

void nv_rs_uvm_write64_batch_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                                     bool coherent, u32 first_offset,
                                     const u64 *vals, u32 count)
{
    if (!vals)
        return;
    nv_rs_uvm_store64_batch_for_dev(dev_ptr, cpu_ptr, dma_addr, coherent,
                                    first_offset, vals, count);
}

void nv_rs_uvm_zero64_batch_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                                    bool coherent, u32 first_offset, u32 count)
{
    nv_rs_uvm_store64_batch_for_dev(dev_ptr, cpu_ptr, dma_addr, coherent,
                                    first_offset, NULL, count);
}

u64 nv_rs_uvm_read64(const void *cpu_ptr, u32 offset)
{
    if (cpu_ptr && offset <= PAGE_SIZE - sizeof(u64))
        return READ_ONCE(*(const u64 *)((const u8 *)cpu_ptr + offset));
    return 0;
}

int nv_rs_uvm_insert_page(void *vma_ptr, u64 addr, void *cpu_ptr)
{
    struct vm_area_struct *vma = vma_ptr;
    struct rw_semaphore *prot_lock;
    struct page *page;
    int rc;

    if (!vma || !cpu_ptr)
        return -EINVAL;
    page = virt_to_page(cpu_ptr);
    prot_lock = nv_rs_uvm_vma_prot_read_lock(vma);
    rc = vm_insert_page(vma, (unsigned long)addr, page);
    if (prot_lock)
        up_read(prot_lock);
    return rc;
}

static void nv_rs_uvm_migrate_work_fn(struct work_struct *work);
static void nv_rs_uvm_migrate_cancel(struct nv_rs_uvm_handle *handle, u64 start, u64 end, const u8 *destination);

static int nv_rs_uvm_open(struct inode *inode, struct file *file)
{
    struct nv_rs_uvm_handle *handle;
    int err;
    if (nv_rs_uvm_file_align() > ARCH_KMALLOC_MINALIGN ||
        nv_rs_uvm_file_size() > 4 * 1024 * 1024)
        return -EINVAL;
    handle = kzalloc(sizeof(*handle), GFP_KERNEL_ACCOUNT);
    if (!handle)
        return -ENOMEM;
    init_rwsem(&handle->vma_prot_lock);
    INIT_LIST_HEAD(&handle->migrate_jobs);
    INIT_WORK(&handle->migrate_work, nv_rs_uvm_migrate_work_fn);
    handle->state = kvmalloc(nv_rs_uvm_file_size(), GFP_KERNEL_ACCOUNT);
    if (!handle->state) {
        kfree(handle);
        return -ENOMEM;
    }
    handle->mapping = kzalloc(sizeof(*handle->mapping), GFP_KERNEL_ACCOUNT);
    if (!handle->mapping) {
        kvfree(handle->state);
        kfree(handle);
        return -ENOMEM;
    }
    address_space_init_once(handle->mapping);
    handle->mapping->host = inode;
    handle->mapping->a_ops = inode->i_mapping->a_ops;
    memcpy(handle->state, nv_rs_uvm_file_template(), nv_rs_uvm_file_size());
    nv_rs_rmapi_node_lock();
    err = nv_rs_uvm_file_init(handle->state);
    nv_rs_rmapi_node_unlock();
    if (err) {
        kfree(handle->mapping);
        kvfree(handle->state);
        kfree(handle);
        return err;
    }
    file->f_mapping = handle->mapping;
    file->private_data = handle;
    return 0;
}

static int nv_rs_uvm_release(struct inode *inode, struct file *file)
{
    struct nv_rs_uvm_handle *handle = file->private_data;
    (void)inode;
    if (!handle)
        return 0;
    /* No call can add a job anymore. The worker writes the semaphores of those that are left. It takes both locks, and
     * goes on with this handle after its last job, so it is waited for in any case, and without a lock. */
    if (!list_empty(&handle->migrate_jobs)) {
        nv_rs_uvm_lock_acquire();
        nv_rs_uvm_migrate_cancel(handle, 0, U64_MAX, NULL);
        mutex_unlock(&nv_rs_uvm_lock);
    }
    flush_work(&handle->migrate_work);
    nv_rs_uvm_lock_with_rm(TASK_UNINTERRUPTIBLE, false);
    nv_rs_uvm_file_release(handle->state);
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
    if (handle->mapping) {
        file->f_mapping = NULL;
        kfree(handle->mapping);
        if (uvm_managed) {
            u64 c[12] = { 0 };

            nv_rs_uvm_managed_counters(c, uvm_managed == 4 ? 12 : 6);
            pr_debug("nvidia_rs: uvm_managed: blocks_2m=%llu blocks_4k=%llu chunks_order9=%llu pages_order0=%llu "
                     "pde0_splits=%llu pde0_split_failures=%llu\n",
                     c[0], c[1], c[2], c[3], c[4], c[5]);
            if (uvm_managed == 4) {
                if (c[11]) {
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
    }
    kvfree(handle->state);
    kfree(handle);
    return 0;
}

/* nvidia_rs extension (not in NVIDIA's UVM ABI): export the video memory behind a CUDA device pointer as a
 * dma-buf fd. libcuda's own cuMemGetHandleForAddressRange(DMA_BUF_FD) refuses this GPU in user space
 * (CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED=0) before asking the kernel; this asks the kernel directly. Issued on
 * the process's own /dev/nvidia-uvm VA-space fd (the one libcuda opened): [va, va + size) must lie inside one
 * cuMemAlloc / cuMemMap external mapping of it, page aligned, and the memory's RM client must belong to rm_fd
 * (an RM file the caller holds, as for NV_ESC_EXPORT_TO_DMABUF_FD). status is the NV_STATUS (0 = fd is valid). */
#define NV_RS_UVM_EXPORT_DMABUF 0x4e520001u
struct nv_rs_uvm_export_dmabuf_params {
    u64 va;     /* IN: CUDA device pointer */
    u64 size;   /* IN: bytes */
    u32 flags;  /* IN: bit 0 = the dma-buf may be mmap()ed by the CPU (write-combined BAR1); others 0 */
    s32 fd;     /* OUT */
    u32 status; /* OUT */
    s32 rm_fd;  /* IN: the RM control (or device) fd whose client owns the memory, as UVM's rmCtrlFd */
};
extern int nv_rs_uvm_file_external_object(void *file, u64 va, u64 len, u32 *client, u32 *object,
                                          u64 *offset);
extern int nv_rs_rmapi_export_dmabuf_object(int rm_fd, u32 h_client, u32 h_memory, u64 offset,
                                            u64 size, bool allow_mmap, u32 *status_out,
                                            struct nv_rs_dmabuf_pending *pending);

static long nv_rs_uvm_export_dmabuf(struct nv_rs_uvm_handle *handle, unsigned long arg)
{
    struct nv_rs_uvm_export_dmabuf_params p;
    struct nv_rs_dmabuf_pending pending = { 0 };
    u32 client = 0, object = 0;
    u64 offset = 0;
    int rc;

    if (!handle)
        return -EBADFD;
    if (copy_from_user(&p, (void __user *)arg, sizeof(p)))
        return -EFAULT;
    p.fd = -1;
    p.status = 0;
    if (p.flags & ~1u) {
        p.status = 0x0000001fu; /* NV_ERR_INVALID_ARGUMENT */
        goto out;
    }
    /* the lookup only reads this file's VA space; the export resolves the memory again under
     * the RM API lock, so a mapping that changes in between exports memory the caller still
     * owns or fails */
    if (nv_rs_uvm_lock_acquire_state(TASK_INTERRUPTIBLE))
        return -ERESTARTSYS;
    rc = nv_rs_uvm_file_external_object(handle->state, p.va, p.size, &client, &object, &offset);
    mutex_unlock(&nv_rs_uvm_lock);
    if (rc != 0) {
        p.status = 0x0000001eu; /* NV_ERR_INVALID_ADDRESS: no external mapping covers [va, va + size) */
    } else {
        rc = nv_rs_rmapi_export_dmabuf_object(p.rm_fd, client, object, offset, p.size,
                                              p.flags & 1u, &p.status, &pending);
        if (rc == -ERESTARTSYS)
            return rc; /* a signal, not a bad argument: restart the call */
        if (rc >= 0)
            p.fd = rc;
    }
    if (p.status != 0)
        pr_info_ratelimited("nvidia_rs: UVM export dmabuf va=0x%llx size=0x%llx (client 0x%x memory 0x%x offset 0x%llx): status 0x%x\n",
                            p.va, p.size, client, object, offset, p.status);
out:
    /* the fd is installed only once the reply carrying it has arrived */
    if (copy_to_user((void __user *)arg, &p, sizeof(p))) {
        nv_rs_dmabuf_publish_fd(&pending, false);
        return -EFAULT;
    }
    nv_rs_dmabuf_publish_fd(&pending, true);
    return 0;
}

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
    samples->addresses =
        kvmalloc_array(samples->count, sizeof(*samples->addresses), GFP_KERNEL_ACCOUNT | __GFP_NOWARN);
    if (samples->addresses)
        samples->status =
            kvmalloc_array(samples->count, sizeof(*samples->status), GFP_KERNEL_ACCOUNT | __GFP_NOWARN);
    if (!samples->addresses || !samples->status)
        samples->result = 1;
    else if (copy_from_user(samples->addresses, u64_to_user_ptr(addresses),
                            samples->count * sizeof(*samples->addresses)) ||
             copy_from_user(samples->status, u64_to_user_ptr(status), samples->count * sizeof(*samples->status)))
        samples->result = 2;
}

/* Whether cmd moves managed memory to the CPU. A UVM_MIGRATE without a length only writes its semaphore. */
static bool nv_rs_uvm_migrate_is_cpu(unsigned int cmd, const u8 *buf, size_t size)
{
    if (cmd == NV_RS_UVM_MIGRATE && size >= 32) {
        u64 length;

        memcpy(&length, buf + 8, sizeof(length));
        return length != 0 && memcmp(buf + 16, nv_rs_uvm_cpu_uuid, sizeof(nv_rs_uvm_cpu_uuid)) == 0;
    }
    if (cmd == NV_RS_UVM_MIGRATE_RANGE_GROUP && size >= 24)
        return memcmp(buf + 8, nv_rs_uvm_cpu_uuid, sizeof(nv_rs_uvm_cpu_uuid)) == 0;
    return false;
}

/*
 * Returns false ONLY for UVM ioctls that either:
 * (a) are strictly host VA-space metadata/query operations and never touch RM
 *     handles, GSP-RM, GPU teardown, page tables, or rmapi_node state (protected
 *     by nv_rs_uvm_lock alone, while drain_deferred_tlb_or_escalate(false) skips
 *     ManagedWrite when nothing is pending, tries non-blocking
 *     flush_gpu_tlb_trylock otherwise, and returns 1 to escalate through the
 *     two-phase RM-lock path if TLB_FLUSH_PENDING or TRACKED_TLB_FLUSH_PENDING
 *     still could not be cleared so no UVM ioctl returns with stale GPU TLB
 *     entries from a prior mmap/munmap), or
 * (b) use the two-phase try_ioctl_without_rm() fast path (0x1f, 0x22, 0x42),
 *     which completes RM-free cases (empty UVM_FREE after UVM_UNMAP_EXTERNAL,
 *     no-op/invalid UVM_UNMAP_EXTERNAL, migratable UVM_SET_RANGE_GROUP) under
 *     nv_rs_uvm_lock alone and returns 1 with zero state mutation when RM lock
 *     is needed (so nv_rs_uvm_ioctl drops nv_rs_uvm_lock and takes both locks,
 *     nv_rs_uvm_lock_with_rm), or
 * (c) are a UVM_MIGRATE (0x33). It runs in passes. One without RM's lock copies and
 *     maps up to 32 blocks of 2 MiB to a GPU, or 8 to the CPU, under nv_rs_uvm_lock
 *     (to the CPU also mmap_lock), and fewer if another call waits for the UVM lock
 *     (nv_rs_uvm_call_waits). It returns 2 if blocks are left, or 1 where it
 *     needs RM (video memory, a page table, a TLB flush by the runtime worker). The
 *     next one then has RM's lock, gets that and returns 2. So RM calls of other
 *     processes do not wait for the copies. The blocks moved until then stay moved.
 *     The semaphore is written only by the last pass. To the CPU this needs an R620
 *     GPU and uvm_managed >= 3; otherwise one pass with RM's lock does it all. The
 *     call of an asynchronous one to a GPU makes only the first pass with copies
 *     (struct nv_rs_uvm_migrate_job).
 *
 * [S] 580.178.04 & 620.73.04 OGKM evidence (zero uvm_rm_locked_call /
 * uvm_va_space_down_read_rm / nvUvmInterface* calls; va_space lock only):
 * - 0x30000001 UVM_INITIALIZE / 0x4b UVM_MM_INITIALIZE: uvm.c:1003-1004
 * - 0x17/0x18/0x28/0x29 range-group metadata: uvm_range_group.c:88,140,470
 * - 0x27/0x46 pageable mem access: uvm.c:989, uvm_gpu.c:3848
 * - 0x2a..0x2d, 0x2f policy updates: uvm_policy.c:322-501, 692-697, 949-961
 * - 0x36/0x37 system-wide atomics: uvm_policy.c:963 (va_space.rs: gpu flag only)
 * - 0x45 clean up zombie resources: uvm_va_range.c:745 (va_space.rs: no-op)
 * - 0x47 populate pageable: uvm_populate_pageable.c:183 (va_space.rs: bounds check)
 * - 0x48 validate VA range: uvm_va_range.c:762-776
 * - 0x49 create external range: uvm_map_external.c:590-626 (va_space.rs: insert only)
 * - 0x4a map external sparse: uvm_map_external.c:1171 (va_space.rs: range/gpu check)
 * - 0x50 discard (flags != 1): uvm_policy.c:1059 (no GPU PTE unmap when flags != 1)
 * - 0x51 query residency: 620.73.04 uvm_va_range.c:1215 (va_space + ManagedRead only)
 * - 0x33 migrate: 620.73.04 uvm_migrate.c:881-882 (mmap_lock + va_space lock)
 * - 0x01..0x14, 0x23, 0x38..0x40, 0x43, 0x4c, 0x4d, 0x4f, 0x7ff: tools/MPS/legacy VA
 *
 * RM/GPU/page-table opcodes — 0x19..0x1e, 0x21, 0x25, 0x26, 0x2e, 0x33 (to the CPU with
 * uvm_managed < 3), 0x35, 0x41, 0x44, 0x4e (stock uvm_va_range_device_p2p.c:515 calls RM),
 * 0x50 (flags == 1), and 0x52..0x55 (dma-buf) — always acquire nv_rs_rmapi_node_lock up front.
 */
static bool nv_rs_uvm_cmd_needs_rm_lock(unsigned int cmd, const u8 *buf, size_t size)
{
    switch (cmd) {
    case NV_RS_UVM_INITIALIZE:
    case NV_RS_UVM_MM_INITIALIZE:
    case 0x01: /* UVM_RESERVE_VA */
    case 0x02: /* UVM_RELEASE_VA */
    case 0x03: /* UVM_REGION_COMMIT */
    case 0x04: /* UVM_REGION_DECOMMIT */
    case 0x05: /* UVM_REGION_SET_STREAM */
    case 0x06: /* UVM_SET_STREAM_RUNNING */
    case 0x07: /* UVM_SET_STREAM_STOPPED */
    case 0x09: /* UVM_RUN_TEST */
    case 0x0a: /* UVM_ADD_SESSION */
    case 0x0b: /* UVM_REMOVE_SESSION */
    case 0x0c: /* UVM_ENABLE_COUNTERS */
    case 0x0d: /* UVM_MAP_COUNTER */
    case 0x0e: /* UVM_CREATE_EVENT_QUEUE */
    case 0x0f: /* UVM_REMOVE_EVENT_QUEUE */
    case 0x10: /* UVM_MAP_EVENT_QUEUE */
    case 0x11: /* UVM_EVENT_CTRL */
    case 0x12: /* UVM_REGISTER_MPS_SERVER */
    case 0x13: /* UVM_REGISTER_MPS_CLIENT */
    case 0x14: /* UVM_GET_GPU_UUID_TABLE */
    case 0x17: /* UVM_CREATE_RANGE_GROUP */
    case 0x18: /* UVM_DESTROY_RANGE_GROUP */
    case 0x1f: /* UVM_SET_RANGE_GROUP (two-phase: escalates if non-migratable) */
    case 0x22: /* UVM_FREE (two-phase: escalates if active maps/sempool/sked) */
    case 0x23: /* UVM_MEM_MAP */
    case 0x27: /* UVM_PAGEABLE_MEM_ACCESS */
    case 0x28: /* UVM_PREVENT_MIGRATION_RANGE_GROUPS */
    case 0x29: /* UVM_ALLOW_MIGRATION_RANGE_GROUPS */
    case 0x2a: /* UVM_SET_PREFERRED_LOCATION */
    case 0x2b: /* UVM_UNSET_PREFERRED_LOCATION */
    case 0x2c: /* UVM_ENABLE_READ_DUPLICATION */
    case 0x2d: /* UVM_DISABLE_READ_DUPLICATION */
    case 0x2f: /* UVM_UNSET_ACCESSED_BY (never calls RM / managed_prefetch_gpu) */
    case 0x36: /* UVM_ENABLE_SYSTEM_WIDE_ATOMICS */
    case 0x37: /* UVM_DISABLE_SYSTEM_WIDE_ATOMICS */
    case 0x38: /* UVM_TOOLS_INIT_EVENT_TRACKER */
    case 0x39: /* UVM_TOOLS_SET_NOTIFICATION_THRESHOLD */
    case 0x3a: /* UVM_TOOLS_EVENT_QUEUE_ENABLE_EVENTS */
    case 0x3b: /* UVM_TOOLS_EVENT_QUEUE_DISABLE_EVENTS */
    case 0x3c: /* UVM_TOOLS_ENABLE_COUNTERS */
    case 0x3d: /* UVM_TOOLS_DISABLE_COUNTERS */
    case 0x3e: /* UVM_TOOLS_READ_PROCESS_MEMORY */
    case 0x3f: /* UVM_TOOLS_WRITE_PROCESS_MEMORY */
    case 0x40: /* UVM_TOOLS_GET_PROCESSOR_UUID_TABLE */
    case 0x42: /* UVM_UNMAP_EXTERNAL (two-phase: escalates if maps overlap) */
    case 0x43: /* UVM_TOOLS_FLUSH_EVENTS */
    case 0x45: /* UVM_CLEAN_UP_ZOMBIE_RESOURCES */
    case 0x46: /* UVM_PAGEABLE_MEM_ACCESS_ON_GPU */
    case 0x47: /* UVM_POPULATE_PAGEABLE */
    case 0x48: /* UVM_VALIDATE_VA_RANGE */
    case 0x49: /* UVM_CREATE_EXTERNAL_RANGE */
    case 0x4a: /* UVM_MAP_EXTERNAL_SPARSE */
    case 0x4c: /* UVM_TOOLS_INIT_EVENT_TRACKER_V2 */
    case 0x4d: /* UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2 */
    case 0x4f: /* UVM_CLEAR_ALL_ACCESS_COUNTERS */
    case NV_RS_UVM_QUERY_RESIDENCY:
    case 0x7ff: /* UVM_IS_8_SUPPORTED */
        return false;
    case NV_RS_UVM_MIGRATE: /* two-phase, escalates if it needs RM */
        return size < 32 || (uvm_managed < 3 && nv_rs_uvm_migrate_is_cpu(cmd, buf, size));
    case 0x50: /* UVM_DISCARD: only flags==1 (UVM_DISCARD_FLAGS_UNMAP) touches GPU PTEs */
        if (size >= 24) {
            u64 flags;
            memcpy(&flags, buf + 16, sizeof(flags));
            return flags == 1;
        }
        return true;
    default:
        return true;
    }
}

/* Takes nv_rs_uvm_lock for one pass of an ioctl, with rm also RM's lock, and mmap_lock of mm (may be NULL) for
 * reading. The holder of nv_rs_uvm_lock may be a long call of another program, so the wait for it is without mmap_lock:
 * every mmap and munmap of this program would wait too, and its page faults behind them. Only if a thread writes
 * mmap_lock or waits for that, perhaps in a munmap that needs nv_rs_uvm_lock, are both taken in the order of munmap.
 * RM's lock comes before both, so it stays held then. A signal ends the wait for nv_rs_uvm_lock as state allows; after
 * that no lock is held. migrate: a pass of a UVM_MIGRATE (nv_rs_uvm_lock_wait). */
static int nv_rs_uvm_ioctl_lock(struct mm_struct *mm, bool rm, unsigned int state, bool migrate)
{
    int err = rm ? nv_rs_uvm_lock_with_rm(state, migrate) : nv_rs_uvm_lock_wait(state, migrate);

    if (err || !mm || mmap_read_trylock(mm))
        return err;
    mutex_unlock(&nv_rs_uvm_lock);
    mmap_read_lock(mm);
    err = nv_rs_uvm_lock_wait(state, migrate && !rm);
    if (err) {
        mmap_read_unlock(mm);
        if (rm)
            nv_rs_rmapi_node_unlock();
    }
    return err;
}

static bool uvm_migrate_async;
module_param(uvm_migrate_async, bool, 0644);
MODULE_PARM_DESC(uvm_migrate_async, "Return from an asynchronous UVM_MIGRATE to a GPU after its first copies (default 0: when it is done)");

/* Freezable: a suspend waits until a running worker is done before it stops the GPU, as it does for a call. Unbound,
 * because a pass spins while it waits for a copy and must not do that on the CPU of the program that goes on. */
static struct workqueue_struct *nv_rs_uvm_migrate_wq;

/* The rest of an asynchronous UVM_MIGRATE to a GPU whose call has returned. The worker makes the passes that the call
 * would have made. Each one checks everything again, and none leaves a copy or an invalidate behind, so between two of
 * them there is only this struct. The API promises the semaphore whatever happens to the pages, and not how many of
 * them move (UvmMigrateAsync in uvm.h). So a job can end early (nv_rs_uvm_migrate_only_semaphore). */
struct nv_rs_uvm_migrate_job {
    struct list_head entry;
    struct nv_rs_uvm_migrate_params params;
    struct nv_rs_uvm_migrate_pass pass;
    struct mem_cgroup *memcg; /* the caller's: what the passes allocate is charged to it */
};

/* A job for what the call may leave to the worker, or NULL: the call does all of it. Up to 8 MiB it always does. */
static struct nv_rs_uvm_migrate_job *nv_rs_uvm_migrate_prepare(unsigned int cmd, const u8 *buf, size_t size)
{
    struct nv_rs_uvm_migrate_params params;
    struct nv_rs_uvm_migrate_job *job;

    if (cmd != NV_RS_UVM_MIGRATE || size != sizeof(params) || !READ_ONCE(uvm_migrate_async) || !nv_rs_uvm_migrate_wq)
        return NULL;
    memcpy(&params, buf, sizeof(params));
    if (!(params.flags & 1) || params.length <= SZ_8M || nv_rs_uvm_migrate_is_cpu(cmd, buf, size))
        return NULL;
    job = kzalloc(sizeof(*job), GFP_KERNEL_ACCOUNT);
    if (!job)
        return NULL;
    job->params = params;
    job->memcg = get_mem_cgroup_from_mm(current->mm);
    return job;
}

static void nv_rs_uvm_migrate_job_free(struct nv_rs_uvm_migrate_job *job)
{
    if (!job)
        return;
    mem_cgroup_put(job->memcg);
    kfree(job);
}

/* After a pass that has made copies and left blocks, under nv_rs_uvm_lock: the worker gets the rest, and the call returns
 * NV_OK. Until now no stream could begin to wait for a payload that was not there yet. One that waits on a GPU which may
 * cache the pool might never see the CPU write it (stock lets that GPU write it, uvm_migrate.c:779-781), so such a call
 * goes on itself. In the recorded trace of libcuda 580 the pool is mapped uncached. */
static bool nv_rs_uvm_migrate_hand_over(struct nv_rs_uvm_handle *handle, struct nv_rs_uvm_migrate_job *job,
                                        const struct nv_rs_uvm_migrate_pass *pass, u8 *buf)
{
    if (job->params.semaphore && !nv_rs_uvm_file_is_semaphore(handle->state, job->params.semaphore))
        return false;
    job->pass = *pass;
    job->pass.hand_over = false;
    list_add_tail(&job->entry, &handle->migrate_jobs);
    memset(buf + offsetof(struct nv_rs_uvm_migrate_params, status), 0, sizeof(job->params.status));
    /* it may have looked before the job was there */
    queue_work(nv_rs_uvm_migrate_wq, &handle->migrate_work);
    return true;
}

/* Nothing of the job moves anymore: its next pass only writes the semaphore. That needs a destination which is there,
 * and the GPU may be unregistered. */
static void nv_rs_uvm_migrate_only_semaphore(struct nv_rs_uvm_migrate_job *job)
{
    job->params.length = 0;
    job->params.cpu_node = -1;
    memcpy(job->params.destination, nv_rs_uvm_cpu_uuid, sizeof(nv_rs_uvm_cpu_uuid));
}

/* One pass of the job, as the call would make it. Under nv_rs_uvm_lock, with rm_lock also RM's lock. */
static int nv_rs_uvm_migrate_job_pass(struct nv_rs_uvm_handle *handle, struct nv_rs_uvm_migrate_job *job, bool rm_lock)
{
    struct mem_cgroup *outer = set_active_memcg(job->memcg);
    int rc = nv_rs_uvm_file_ioctl(handle->state, NV_RS_UVM_MIGRATE, (u8 *)&job->params, sizeof(job->params),
                                  false, NULL, NULL, NULL, false, rm_lock, &job->pass);

    set_active_memcg(outer);
    return rc;
}

/* Ends all jobs and writes their semaphores. For a caller with both locks that stops a channel next: GSP-RM waits
 * until the channel is idle (NVA06F_CTRL_CMD_STOP_CHANNEL without bImmediate), a channel whose stream waits for one of
 * these payloads is not, and the worker cannot write it while the caller has nv_rs_uvm_lock. On stock the GPU writes
 * it. */
static void nv_rs_uvm_migrate_settle(struct nv_rs_uvm_handle *handle)
{
    struct nv_rs_uvm_migrate_job *job, *next;

    list_for_each_entry_safe(job, next, &handle->migrate_jobs, entry) {
        nv_rs_uvm_migrate_only_semaphore(job);
        nv_rs_uvm_migrate_job_pass(handle, job, true);
        list_del(&job->entry);
        nv_rs_uvm_migrate_job_free(job);
    }
}

/* Whether cmd stops channels. All of these have RM's lock (nv_rs_uvm_cmd_needs_rm_lock). */
static bool nv_rs_uvm_cmd_stops_channels(unsigned int cmd)
{
    return cmd == NV_RS_UVM_UNREGISTER_GPU_VASPACE || cmd == NV_RS_UVM_UNREGISTER_CHANNEL ||
           cmd == NV_RS_UVM_UNREGISTER_GPU;
}

/* The pages in [start, end) are unmapped (destination NULL), or a later call moves them to destination. A job that has
 * some of them left does not touch them anymore: it ends before the first one, or at once if a page is unmapped, because
 * a pass is refused for a range with a hole. A job with the same destination goes on. The caller holds nv_rs_uvm_lock. */
static void nv_rs_uvm_migrate_cancel(struct nv_rs_uvm_handle *handle, u64 start, u64 end, const u8 *destination)
{
    struct nv_rs_uvm_migrate_job *job;

    list_for_each_entry(job, &handle->migrate_jobs, entry) {
        u64 from = job->params.base;

        if (destination && job->pass.at > from)
            from = job->pass.at;
        if (start >= job->params.base + job->params.length || from >= end ||
            (destination && !memcmp(destination, job->params.destination, sizeof(job->params.destination))))
            continue;
        if (destination && start > from)
            job->params.length = start - job->params.base;
        else
            nv_rs_uvm_migrate_only_semaphore(job);
    }
}

/* What a call, or a pass of it that returned rc, changes for the jobs of its file. Under nv_rs_uvm_lock. One that was
 * refused changes nothing. */
static void nv_rs_uvm_migrate_after(struct nv_rs_uvm_handle *handle, unsigned int cmd, const u8 *buf, size_t size,
                                    int rc, const struct nv_rs_uvm_migrate_pass *pass)
{
    struct nv_rs_uvm_migrate_params params;
    struct nv_rs_uvm_migrate_job *job;

    if (list_empty(&handle->migrate_jobs))
        return;
    if (cmd == NV_RS_UVM_FREE) {
        /* The next semaphore pool may get the address of one that is gone. */
        list_for_each_entry(job, &handle->migrate_jobs, entry) {
            if (!nv_rs_uvm_file_is_semaphore(handle->state, job->params.semaphore)) {
                job->params.semaphore = 0;
                job->params.payload = 0;
            }
        }
    } else if (cmd == NV_RS_UVM_MIGRATE && size == sizeof(params)) {
        memcpy(&params, buf, sizeof(params));
        /* It goes on (1 or 2), and its arguments were checked if a pass has begun; or it is done. */
        if (params.length && (rc > 0 ? pass->at != 0 : rc == 0 && params.status == 0))
            nv_rs_uvm_migrate_cancel(handle, params.base, params.base + params.length, params.destination);
    } else if (cmd == NV_RS_UVM_MIGRATE_RANGE_GROUP && size == NV_RS_UVM_MIGRATE_RANGE_GROUP_SIZE && rc == 0) {
        u32 status;

        /* Which ranges are in the group only Rust knows. A job for others may end early too. */
        memcpy(&status, buf + 24, sizeof(status));
        if (status == 0)
            nv_rs_uvm_migrate_cancel(handle, 0, U64_MAX, buf + 8);
    }
}

static void nv_rs_uvm_migrate_work_fn(struct work_struct *work)
{
    struct nv_rs_uvm_handle *handle = container_of(work, struct nv_rs_uvm_handle, migrate_work);
    bool rm_lock = false, more;

    do {
        struct nv_rs_uvm_migrate_job *job, *ended = NULL;
        int rc = 0;

        nv_rs_uvm_ioctl_lock(NULL, rm_lock, TASK_UNINTERRUPTIBLE, true);
        job = list_first_entry_or_null(&handle->migrate_jobs, struct nv_rs_uvm_migrate_job, entry);
        if (job) {
            rc = nv_rs_uvm_migrate_job_pass(handle, job, rm_lock);
            if (rc != 2 && (rc != 1 || rm_lock)) {
                if (!job->params.length || (!rc && !job->params.status)) {
                    list_del(&job->entry);
                    ended = job;
                } else {
                    nv_rs_uvm_migrate_only_semaphore(job); /* owed after an error too */
                }
                rc = 0;
            }
        }
        more = job != NULL;
        mutex_unlock(&nv_rs_uvm_lock);
        if (rm_lock)
            nv_rs_rmapi_node_unlock();
        rm_lock = rc == 1;
        nv_rs_uvm_migrate_job_free(ended);
        if (more)
            nv_rs_lock_yield(&nv_rs_uvm_lock, &nv_rs_uvm_lock_waiters);
    } while (more);
}

static long nv_rs_uvm_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
    struct nv_rs_uvm_handle *handle = file->private_data;
    struct nv_rs_uvm_residency_samples residency = { 0 };
    struct file *target_file = NULL;
    struct mm_struct *locked_mm = NULL;
    void *mm_other = NULL;
    bool mm_same = false;
    bool need_rm_lock;
    bool have_status_off = false;
    size_t status_off = 0;
    size_t size = 0;
    u8 stack_buf[128];
    u8 *buf = NULL;
    int route, rc, interrupted = -ERESTARTSYS;
    struct nv_rs_external_map_diagnostic diagnostic = { 0 };
    struct nv_rs_uvm_migrate_pass migrate = { 0 };
    struct nv_rs_uvm_migrate_job *job = NULL;

    if (!handle)
        return -EBADFD;
    if (cmd == NV_RS_UVM_EXPORT_DMABUF)
        return nv_rs_uvm_export_dmabuf(handle, arg);
    route = nv_rs_uvm_file_route_size(handle->state, cmd, &size);
    if (route < 0)
        return route;
    if (route == 1)
        return 0;
    buf = size <= sizeof(stack_buf) ? stack_buf : kvmalloc(size ? size : 1, GFP_KERNEL_ACCOUNT);
    if (!buf)
        return -ENOMEM;
    if (size && copy_from_user(buf, (void __user *)arg, size)) {
        if (buf != stack_buf)
            kvfree(buf);
        return -EFAULT;
    }
    if (unlikely(cmd == NV_RS_UVM_MM_INITIALIZE) && size >= 4) {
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
    if (unlikely(cmd == NV_RS_UVM_QUERY_RESIDENCY && size == NV_RS_UVM_QUERY_RESIDENCY_SIZE))
        nv_rs_uvm_residency_copy_in(buf, &residency);
    need_rm_lock = nv_rs_uvm_cmd_needs_rm_lock(cmd, buf, size);
    if (uvm_managed >= 3 && current->mm && nv_rs_uvm_migrate_is_cpu(cmd, buf, size))
        locked_mm = current->mm;
    job = nv_rs_uvm_migrate_prepare(cmd, buf, size);
    migrate.hand_over = job != NULL;
next_pass:
    /* A signal does not end a later pass: the restarted call would begin with the first block. */
    if (nv_rs_uvm_ioctl_lock(locked_mm, need_rm_lock, interrupted == -ERESTARTSYS ? TASK_INTERRUPTIBLE : TASK_KILLABLE,
                             cmd == NV_RS_UVM_MIGRATE)) {
        rc = interrupted;
        goto out_cleanup;
    }
    /* This may be the only pass of the call. The worker wakes up meanwhile and then waits for the lock, so the copy
     * engine has no pause at the change. In vain if there is nothing to move. */
    if (job && migrate.at <= job->params.base)
        queue_work(nv_rs_uvm_migrate_wq, &handle->migrate_work);
    if (nv_rs_uvm_cmd_stops_channels(cmd))
        nv_rs_uvm_migrate_settle(handle);
    rc = nv_rs_uvm_file_ioctl(handle->state, cmd, buf, size, mm_same, mm_other,
                              &diagnostic,
                              cmd == NV_RS_UVM_QUERY_RESIDENCY ? &residency : NULL,
                              locked_mm != NULL, need_rm_lock,
                              cmd == NV_RS_UVM_MIGRATE ? &migrate : NULL);
    nv_rs_uvm_migrate_after(handle, cmd, buf, size, rc, &migrate);
    if (rc == 2 && job && migrate.mapped && nv_rs_uvm_migrate_hand_over(handle, job, &migrate, buf)) {
        job = NULL;
        rc = 0;
    }
    if (rc == 2 || (rc == 1 && !need_rm_lock)) {
        /* Two-phase escalation (1) or the next pass of a migrate (1 or 2): drop
         * nv_rs_uvm_lock and mmap_lock before waiting for nv_rs_rmapi_node_lock to preserve
         * strict RM -> mmap -> UVM lock order. */
        mutex_unlock(&nv_rs_uvm_lock);
        if (locked_mm)
            mmap_read_unlock(locked_mm);
        if (need_rm_lock)
            nv_rs_rmapi_node_unlock();
        /* A migrate would take nv_rs_uvm_lock again before a call that waits for it. */
        nv_rs_lock_yield(&nv_rs_uvm_lock, &nv_rs_uvm_lock_waiters);
        need_rm_lock = rc == 1;
        /* Stock takes the locks of a migrate uninterruptibly (uvm_migrate.c:881-882),
         * so it never returns EINTR: after a signal always begin again. */
        interrupted = -ERESTARTNOINTR;
        goto next_pass;
    }
    if (nv_rs_runtime_engines())
        have_status_off =
            nv_rs_uvm_file_route_status_offset(handle->state, cmd, &status_off) == 0 &&
            status_off + 4 <= size;
    mutex_unlock(&nv_rs_uvm_lock);
    if (locked_mm)
        mmap_read_unlock(locked_mm);
    if (need_rm_lock)
        nv_rs_rmapi_node_unlock();
    if (nv_rs_runtime_engines()) {
        u32 rm_st = 0;
        if (have_status_off)
            memcpy(&rm_st, buf + status_off, sizeof(rm_st));
        /* Skip benign NV_WARN_* status codes (0x10000..=0x1ffff, e.g.
         * NV_WARN_NOTHING_TO_DO 0x10006 from UVM_MM_INITIALIZE when HMM is off)
         * when the ioctl itself succeeded. */
        if (rc != 0 || (rm_st != 0 && (rm_st < 0x10000u || rm_st > 0x1ffffu))) {
            u64 a0 = 0, a1 = 0;
            if (size >= 8)
                memcpy(&a0, buf, sizeof(a0));
            if (size >= 16)
                memcpy(&a1, buf + 8, sizeof(a1));
            if (cmd == NV_RS_UVM_MAP_EXTERNAL_ALLOCATION) {
                if (diagnostic.stage)
                    pr_info_ratelimited("nvidia_rs: rt UVM cmd=0x%x rc=%d rmStatus=0x%x stage=%s gpu_minor=%d mapped_bytes=%llu requested_bytes=%llu\n",
                                        cmd, rc, rm_st, diagnostic.stage, diagnostic.gpu_minor,
                                        diagnostic.mapped_bytes, a1);
                else
                    pr_info_ratelimited("nvidia_rs: rt UVM cmd=0x%x rc=%d rmStatus=0x%x requested_bytes=%llu\n",
                                        cmd, rc, rm_st, a1);
            } else
                pr_info_ratelimited("nvidia_rs: rt UVM cmd=0x%x rc=%d rmStatus=0x%x a0=0x%llx a1=0x%llx\n",
                    cmd, rc, rm_st, (unsigned long long)a0, (unsigned long long)a1);
        }
    }
out_cleanup:
    nv_rs_uvm_migrate_job_free(job);
    if (target_file)
        fput(target_file);
    if (unlikely(cmd == NV_RS_UVM_QUERY_RESIDENCY)) {
        kvfree(residency.addresses);
        kvfree(residency.status);
    }
    if (rc == 0 && size && copy_to_user((void __user *)arg, buf, size))
        rc = -EFAULT;
    if (buf != stack_buf)
        kvfree(buf);
    return rc;
}

#ifdef CONFIG_COMPAT
static long nv_rs_uvm_compat_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
    return nv_rs_uvm_ioctl(file, cmd, (unsigned long)compat_ptr(arg));
}
#endif

/* The managed mapping [start, end) is gone: another one can get the addresses as soon as nv_rs_uvm_lock is free. */
static void nv_rs_uvm_managed_closed(struct nv_rs_uvm_handle *handle, u64 start, u64 end, bool tracked)
{
    nv_rs_uvm_migrate_cancel(handle, start, end, NULL);
    nv_rs_uvm_file_vma_closed(handle->state, start, end, tracked);
}

static void nv_rs_uvm_vma_teardown_stop(struct nv_rs_uvm_handle *handle, struct vm_area_struct *vma)
{
    int again;

    if (current->mm)
        return;
    nv_rs_uvm_lock_acquire();
    again = nv_rs_uvm_file_teardown_stop(handle->state, (u64)vma->vm_start, false);
    mutex_unlock(&nv_rs_uvm_lock);
    if (again <= 0)
        return;
    nv_rs_uvm_lock_with_rm(TASK_UNINTERRUPTIBLE, false);
    nv_rs_uvm_migrate_settle(handle);
    nv_rs_uvm_file_teardown_stop(handle->state, (u64)vma->vm_start, true);
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
}

static vm_fault_t nv_rs_uvm_vm_fault_sigbus(struct vm_fault *vmf)
{
    (void)vmf;
    return VM_FAULT_SIGBUS;
}

static const struct vm_operations_struct nv_rs_uvm_vm_ops_disabled = {
    .fault = nv_rs_uvm_vm_fault_sigbus,
};

static void nv_rs_uvm_disable_vma(struct vm_area_struct *vma)
{
    if (vma->vm_file && vma->vm_file->f_mapping)
        unmap_mapping_range(vma->vm_file->f_mapping, (loff_t)vma->vm_pgoff << PAGE_SHIFT,
                            vma->vm_end - vma->vm_start, 1);
    vma->vm_ops = &nv_rs_uvm_vm_ops_disabled;
    vma->vm_private_data = NULL;
}

static void nv_rs_uvm_vma_open_managed_common(struct vm_area_struct *vma, bool tracked)
{
    struct vm_area_struct *original = vma->vm_private_data;
    struct nv_rs_uvm_handle *handle = vma->vm_file ? vma->vm_file->private_data : NULL;
    u64 boundary;
    int rc;

    vma->vm_private_data = NULL;
    if (!handle || !original || vma->vm_mm != original->vm_mm ||
        vma->vm_start < original->vm_start || vma->vm_end > original->vm_end ||
        (vma->vm_start == original->vm_start && vma->vm_end == original->vm_end) ||
        (vma->vm_start != original->vm_start && vma->vm_end != original->vm_end)) {
        nv_rs_uvm_disable_vma(vma);
        return;
    }
    boundary = vma->vm_start == original->vm_start ? (u64)vma->vm_end : (u64)vma->vm_start;
    vma->vm_private_data = vma;
    nv_rs_uvm_lock_acquire();
    rc = nv_rs_uvm_file_vma_split(handle->state, boundary);
    if (rc)
        nv_rs_uvm_managed_closed(handle, (u64)original->vm_start, (u64)original->vm_end, tracked);
    mutex_unlock(&nv_rs_uvm_lock);
    if (rc) {
        nv_rs_uvm_disable_vma(original);
        nv_rs_uvm_disable_vma(vma);
    }
}

static void nv_rs_uvm_vma_close_common(struct vm_area_struct *vma, bool tracked)
{
    struct nv_rs_uvm_handle *handle;

    if (!vma || !vma->vm_file)
        return;
    handle = vma->vm_file->private_data;
    if (!handle)
        return;
    /* Zap PTEs at this VMA's per-file offset so a moved mremap() VMA sharing vm_pgoff
     * cannot retain copied writable CPU PTEs after the old VMA closes (stock uvm.c:353-357). */
    if (vma->vm_file->f_mapping)
        unmap_mapping_range(vma->vm_file->f_mapping, (loff_t)vma->vm_pgoff << PAGE_SHIFT,
                            vma->vm_end - vma->vm_start, 1);
    nv_rs_uvm_vma_teardown_stop(handle, vma);
    nv_rs_uvm_lock_acquire();
    nv_rs_uvm_managed_closed(handle, (u64)vma->vm_start, (u64)vma->vm_end, tracked);
    mutex_unlock(&nv_rs_uvm_lock);
    vma->vm_private_data = NULL;
}

static void nv_rs_uvm_vma_open_semaphore(struct vm_area_struct *vma)
{
    struct vm_area_struct *original = vma->vm_private_data;
    struct nv_rs_uvm_handle *handle = vma->vm_file ? vma->vm_file->private_data : NULL;
    bool is_fork = !original || vma->vm_mm != original->vm_mm;

    vma->vm_private_data = NULL;
    nv_rs_uvm_disable_vma(vma);
    if (!is_fork && original) {
        if (handle) {
            nv_rs_uvm_lock_acquire();
            nv_rs_uvm_file_vma_closed(handle->state, (u64)original->vm_start,
                                      (u64)original->vm_end, false);
            mutex_unlock(&nv_rs_uvm_lock);
        }
        nv_rs_uvm_disable_vma(original);
    }
}

static void nv_rs_uvm_vma_close(struct vm_area_struct *vma)
{
    nv_rs_uvm_vma_close_common(vma, false);
}

static const struct vm_operations_struct nv_rs_uvm_vm_ops = {
    .open = nv_rs_uvm_vma_open_semaphore,
    .close = nv_rs_uvm_vma_close,
    .fault = nv_rs_uvm_vm_fault_sigbus,
};

static void nv_rs_uvm_vma_open_eager(struct vm_area_struct *vma)
{
    nv_rs_uvm_vma_open_managed_common(vma, false);
}

static const struct vm_operations_struct nv_rs_uvm_vm_ops_eager = {
    .open = nv_rs_uvm_vma_open_eager,
    .close = nv_rs_uvm_vma_close,
    .fault = nv_rs_uvm_vm_fault_sigbus,
};

static void nv_rs_uvm_vma_open_managed(struct vm_area_struct *vma)
{
    nv_rs_uvm_vma_open_managed_common(vma, true);
}

static void nv_rs_uvm_vma_close_managed(struct vm_area_struct *vma)
{
    nv_rs_uvm_vma_close_common(vma, true);
}

static vm_fault_t nv_rs_uvm_cpu_fault(struct vm_fault *vmf, bool mkwrite)
{
    struct vm_area_struct *vma = vmf->vma;
    struct nv_rs_uvm_handle *handle = vma->vm_file ? vma->vm_file->private_data : NULL;
    bool global = !nv_rs_uvm_cpu_fault_lock_free();
    int rc;

    if (!handle)
        return VM_FAULT_SIGBUS;
    if (global)
        nv_rs_uvm_lock_acquire();
    rc = nv_rs_uvm_file_cpu_fault(handle->state, vma, (u64)vmf->address,
                                  (vmf->flags & FAULT_FLAG_WRITE) != 0, mkwrite);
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
    u8 tracked = NV_RS_UVM_VMA_SEMAPHORE;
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
    vma->vm_private_data = vma;

    if (nv_rs_uvm_lock_acquire_state(TASK_INTERRUPTIBLE))
        return -ERESTARTSYS;
    rc = nv_rs_uvm_file_mmap(handle->state, vma, (u64)vma->vm_start,
                             (u64)vma->vm_end,
                             (u64)vma->vm_pgoff << PAGE_SHIFT,
                             shared_rw, true, &tracked);
    mutex_unlock(&nv_rs_uvm_lock);
    if (rc == 0) {
        if (tracked == NV_RS_UVM_VMA_TRACKED)
            vma->vm_ops = &nv_rs_uvm_vm_ops_managed;
        else if (tracked == NV_RS_UVM_VMA_EAGER)
            vma->vm_ops = &nv_rs_uvm_vm_ops_eager;
    } else {
        vma->vm_private_data = NULL;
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

/* Stock's device number (uvm_chardev_create in uvm.c, the minors in uvm_common.h). libnvidia-ml and libcuda look for
 * the major of "nvidia-uvm" in /proc/devices and compare it with /dev/nvidia-uvm. When that fails, every start of a
 * program runs the setuid nvidia-modprobe. Minor 1 (nvidia-uvm-tools) is reserved but not served: its open fails. */
#define NV_RS_UVM_MINORS 2
static dev_t nv_rs_uvm_devno;
static struct cdev nv_rs_uvm_cdev;
static struct device *nv_rs_uvm_chardev; /* NULL: nv_rs_uvm_device is registered instead */

static int nv_rs_uvm_chardev_create(void)
{
    struct class *class = nv_rs_devnode_class();
    int err = -ENOMEM;

    if (class)
        err = nv_rs_chrdev_add(&nv_rs_uvm_cdev, &nv_rs_uvm_fops, &nv_rs_uvm_devno, 1, NV_RS_UVM_MINORS, "nvidia-uvm");
    if (!err) {
        struct device *dev = device_create(class, NULL, nv_rs_uvm_devno, NULL, "%s", nv_rs_uvm_device.name);

        if (!IS_ERR(dev)) {
            nv_rs_uvm_chardev = dev;
            return 0;
        }
        err = PTR_ERR(dev);
        cdev_del(&nv_rs_uvm_cdev);
        unregister_chrdev_region(nv_rs_uvm_devno, NV_RS_UVM_MINORS);
    }
    pr_warn("nvidia_rs: no nvidia-uvm character device (%d); /dev/%s becomes a misc device\n", err,
            nv_rs_uvm_device.name);
    return err;
}

static void nv_rs_uvm_chardev_destroy(void)
{
    device_unregister(nv_rs_uvm_chardev);
    nv_rs_uvm_chardev = NULL;
    cdev_del(&nv_rs_uvm_cdev);
    unregister_chrdev_region(nv_rs_uvm_devno, NV_RS_UVM_MINORS);
}

/* Stock 580.178.04 nvidia-uvm option (uvm_mmu.c:70-97): unset = video memory with a system memory fallback,
 * sys = system memory. vid keeps the fallback here: tables made under .mmap cannot reach the video memory
 * allocator. Other values keep the default, as in stock. */
static char *uvm_page_table_location;
module_param(uvm_page_table_location, charp, 0444);
MODULE_PARM_DESC(uvm_page_table_location,
                 "Set the location for UVM-allocated page tables. Choices are: vid, sys.");

bool nv_rs_uvm_pt_location_vid(void);
bool nv_rs_uvm_pt_location_vid(void)
{
    return !uvm_page_table_location || strcmp(uvm_page_table_location, "sys") != 0;
}

static bool uvm_sysfs_compat;
module_param(uvm_sysfs_compat, bool, 0444);
MODULE_PARM_DESC(uvm_sysfs_compat,
                 "Expose /sys/module/nvidia_uvm and the nvidia-uvm device major for built-in UVM when nvidia_rs owns major 195 (default 0)");
static bool nv_rs_sysfs_nvidia_uvm_linked;

int nv_rs_uvm_node_init(void)
{
    struct kobject *module = &THIS_MODULE->mkobj.kobj;
    bool as_stock = uvm_sysfs_compat && nv_rs_rmapi_owns_standard_nodes();
    int err = nv_rs_uvm_set_client_abi(0);
    unsigned int i;
    int status = 0;

    if (err)
        return err;
    err = nv_rs_uvm_set_managed_mode(uvm_managed, uvm_managed_sys2m);
    if (err) {
        pr_err("nvidia_rs: uvm_managed=%u is not implemented (0, 1, 2, 3 or 4)\n", uvm_managed);
        return err;
    }
    for (i = 0; i < NV_RS_UVM_BLOCK_LOCKS; i++)
        mutex_init(&nv_rs_uvm_block_mutex[i]);
    nv_rs_uvm_r620_resolve_mode();
    nv_rs_uvm_migrate_wq = alloc_workqueue("nv_rs_uvm_migrate", WQ_UNBOUND | WQ_FREEZABLE, 0);
    if (!nv_rs_uvm_migrate_wq)
        pr_warn("nvidia_rs: no workqueue: every UVM_MIGRATE returns when it is done\n");
    if (!as_stock || nv_rs_uvm_chardev_create())
        status = misc_register(&nv_rs_uvm_device);
    if (status) {
        if (nv_rs_uvm_migrate_wq)
            destroy_workqueue(nv_rs_uvm_migrate_wq);
        nv_rs_uvm_migrate_wq = NULL;
        return status;
    }

    /* CUDA probes initstate before asking nvidia-modprobe to load stock UVM. */
    if (as_stock && module->parent)
        nv_rs_sysfs_nvidia_uvm_linked =
            sysfs_create_link_nowarn(module->parent, module, "nvidia_uvm") == 0;
    return 0;
}

static void nv_rs_uvm_drain_cpu_dma_ht(void)
{
    struct nv_rs_uvm_cpu_dma_record records[16] = {};

    for (;;) {
        u32 count, i;

        mutex_lock(&nv_rs_uvm_cpu_dma_lock);
        count = nv_rs_uvm_dma_pop_batch(records, ARRAY_SIZE(records));
        mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
        if (!count)
            break;
        for (i = 0; i < count; i++) {
            size_t sz = PAGE_SIZE << compound_order(records[i].page);
            dma_unmap_page(records[i].dev, (dma_addr_t)records[i].dma,
                           sz, DMA_BIDIRECTIONAL);
            put_page(records[i].page);
            put_device(records[i].dev);
        }
    }
    mutex_lock(&nv_rs_uvm_cpu_dma_lock);
    nv_rs_uvm_dma_release_storage();
    mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
}

void nv_rs_uvm_node_exit(void)
{
    if (nv_rs_sysfs_nvidia_uvm_linked) {
        sysfs_remove_link(THIS_MODULE->mkobj.kobj.parent, "nvidia_uvm");
        nv_rs_sysfs_nvidia_uvm_linked = false;
    }
    nv_rs_uvm_fault_poll_stop();
    nv_rs_uvm_r620_nr_work_stop();
    nv_rs_uvm_r620_fault_poll_stop();
    nv_rs_uvm_r620_vram_refill_stop();
    nv_rs_uvm_r620_kill_flush();
    if (nv_rs_uvm_chardev)
        nv_rs_uvm_chardev_destroy();
    else
        misc_deregister(&nv_rs_uvm_device);
    /* every file is released, and with it its jobs */
    if (nv_rs_uvm_migrate_wq)
        destroy_workqueue(nv_rs_uvm_migrate_wq);
    cancel_work_sync(&nv_rs_uvm_drain_work);
    nv_rs_rm_api_lock();
    nv_rs_rmapi_node_lock();
    nv_rs_uvm_lock_acquire();
    nv_rs_uvm_node_cleanup();
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
    nv_rs_rm_api_unlock();
    cancel_work_sync(&nv_rs_uvm_drain_work);
    nv_rs_uvm_drain_cpu_dma_ht();
}
