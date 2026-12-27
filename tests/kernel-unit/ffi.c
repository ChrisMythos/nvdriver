#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "linux/types.h"
#include "../../kernel-open/nvidia/thread_adapter.h"

struct nv_rs_irq_ops;
struct nv_rs_extent;

static pthread_mutex_t registry_lock = PTHREAD_MUTEX_INITIALIZER;

size_t nv_rs_gpu_registry_lock(void)
{
    if (pthread_mutex_lock(&registry_lock))
        abort();
    return 0;
}

void nv_rs_gpu_registry_unlock(size_t flags)
{
    if (flags || pthread_mutex_unlock(&registry_lock))
        abort();
}

/* A sleep takes no time. For a test that measures its waits, the clock of its thread goes on instead. */
static _Thread_local bool fixture_sleeps_count;
void fixture_sleeps_take_time(void);
void fixture_sleeps_take_time(void) { fixture_sleeps_count = true; }
static _Thread_local u64 fixture_waited_ns;
void fixture_clock_advance(u64 ns);
void fixture_clock_advance(u64 ns) { fixture_waited_ns += ns; }
u64 nv_rs_clock_monotonic_ns(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now))
        abort();
    return (u64)now.tv_sec * 1000000000 + (u64)now.tv_nsec + fixture_waited_ns;
}

static _Thread_local bool test_in_interrupt;
void nv_rs_test_in_interrupt(bool on) { test_in_interrupt = on; }

/* Each thread is a task. */
int nv_rs_thread_current(struct nv_rs_thread_context *out)
{
    static _Atomic u64 tasks;
    static _Thread_local u64 task;

    if (!task)
        task = ++tasks;
    *out = (struct nv_rs_thread_context){ .thread_id = test_in_interrupt ? 0 : task, .in_interrupt = test_in_interrupt };
    return 0;
}

int nv_rs_uvm_alloc_pt_page(uint64_t *phys, void **cpu)
{
    *cpu = calloc(1, 4096);
    *phys = (uintptr_t)*cpu;
    return *cpu ? 0 : -ENOMEM;
}
int nv_rs_uvm_alloc_pt_page_for_dev(void *dev, uint64_t *dma, void **cpu, bool *coherent)
{
    if (dev)
        abort();
    *coherent = false;
    return nv_rs_uvm_alloc_pt_page(dma, cpu);
}
void nv_rs_uvm_free_pt_page(void *cpu) { free(cpu); }
bool nv_rs_uvm_pt_location_vid(void) { return true; }
void nv_rs_uvm_write64_for_dev(void *dev, void *cpu, u64 dma, bool coherent, u32 offset, u64 val)
{
    if (dev || dma != (uintptr_t)cpu || coherent || offset > 4096 - sizeof(val))
        abort();
    *(u64 *)((unsigned char *)cpu + offset) = val;
}
static void nv_rs_uvm_store64_batch_for_dev(void *dev, void *cpu, u64 dma, bool coherent,
                                            u32 first_offset, const u64 *vals, u32 count)
{
    size_t bytes;
    u64 *dst;
    u32 i;
    if (dev || !cpu || dma != (uintptr_t)cpu || coherent ||
        count == 0 || count > 4096 / sizeof(u64))
        abort();
    bytes = (size_t)count * sizeof(u64);
    if (first_offset > 4096 - bytes || (first_offset & (sizeof(u64) - 1)) != 0)
        abort();
    dst = (u64 *)((unsigned char *)cpu + first_offset);
    for (i = 0; i < count; i++)
        dst[i] = vals ? vals[i] : 0;
}
void nv_rs_uvm_write64_batch_for_dev(void *dev, void *cpu, u64 dma, bool coherent,
                                     u32 first_offset, const u64 *vals, u32 count)
{
    if (!vals)
        abort();
    nv_rs_uvm_store64_batch_for_dev(dev, cpu, dma, coherent, first_offset, vals, count);
}
void nv_rs_uvm_zero64_batch_for_dev(void *dev, void *cpu, u64 dma, bool coherent,
                                    u32 first_offset, u32 count)
{
    nv_rs_uvm_store64_batch_for_dev(dev, cpu, dma, coherent, first_offset, NULL, count);
}
void nv_rs_uvm_free_pt_page_for_dev(void *dev, void *cpu, uint64_t dma, bool coherent)
{
    (void)dev;
    (void)dma;
    (void)coherent;
    nv_rs_uvm_free_pt_page(cpu);
}
void *nv_rs_rmapi_kvzalloc(size_t bytes) { return calloc(1, bytes); }
void nv_rs_rmapi_kvfree(void *ptr) { free(ptr); }

void nv_rs_acpi_invalidate_gpu(u32) {}
void nv_rs_uvm_vid_area_ending(u32) {}
void nv_rs_ga10x_error(void *, const uint8_t *, u64, u64, u64, u64) {}
bool nv_rs_ga10x_gsp_enabled(void) { return true; }
bool nv_rs_ga10x_events_enabled(void) { return false; }
void nv_rs_ga10x_note(void *, const uint8_t *, u64, u64, u64, u64) {}
bool nv_rs_ga10x_route_trace(void) { return false; }
/* Copies a recorded line out and forgets it. */
static u32 take_line(const uint8_t *line, u32 *line_len, uint8_t *out, u32 len)
{
    u32 n = *line_len < len ? *line_len : len;
    for (u32 i = 0; i < n; i++)
        out[i] = line[i];
    *line_len = 0;
    return n;
}
/* The ga10x_adapter.c dev_err text without the device prefix. */
static char last_text_line[512];
static u32 last_text_len;
void nv_rs_ga10x_text(void *, const uint8_t *what, u32 a, u32 b, u32 c, const uint8_t *text, u32 len)
{
    int n = snprintf(last_text_line, sizeof(last_text_line), "ga10x: %s %u %u %u: %.*s",
                     what ? (const char *)what : "", a, b, c, (int)(len < 256 ? len : 256),
                     text ? (const char *)text : "");
    last_text_len = n < 0 ? 0 : (u32)n < sizeof(last_text_line) ? (u32)n : (u32)sizeof(last_text_line) - 1;
}
u32 nv_rs_test_last_text_line(uint8_t *out, u32 len)
{
    return take_line((const uint8_t *)last_text_line, &last_text_len, out, len);
}
static uint8_t last_xid_line[384];
static u32 last_xid_len;
void nv_rs_ga10x_xid(const uint8_t *line, u32 len)
{
    last_xid_len = len < sizeof(last_xid_line) ? len : (u32)sizeof(last_xid_line);
    for (u32 i = 0; i < last_xid_len; i++)
        last_xid_line[i] = line[i];
}
u32 nv_rs_test_last_xid_line(uint8_t *out, u32 len)
{
    return take_line(last_xid_line, &last_xid_len, out, len);
}
u32 nv_rs_pci_gpu_id(void *) { return UINT32_MAX; }
void nv_rs_gsp_falcon_stop_error(void *, u32) {}
void nv_rs_nvlink_hshub_log(u32, u32, u32, u32, u32, u32) {}
bool nv_rs_os_capable_admin(void) { return false; }
bool nv_rs_os_capable_nice(void) { return false; }
void nv_rs_os_sleep_us(u32 us)
{
    if (fixture_sleeps_count)
        fixture_clock_advance((u64)us * 1000);
}
u32 nv_rs_os_tgid(void) { return (u32)getpid(); }
static u32 engine_events_calls, engine_events_busy;
/* The next `times` calls find the RM API node busy. */
void nv_rs_test_engine_events_busy(u32 times) { engine_events_busy = times; }
u32 nv_rs_test_engine_events_calls(void) { return engine_events_calls; }
/* During each of the next `times` posts another interrupt sets slot 0 in `slots`. */
static u32 *engine_events_slots, engine_events_during;
void nv_rs_test_engine_events_during(u32 *slots, u32 times)
{
    engine_events_slots = slots;
    engine_events_during = times;
}
int nv_rs_rmapi_engine_events(u32, u32)
{
    engine_events_calls++;
    if (!engine_events_busy) {
        if (engine_events_during) {
            engine_events_during--;
            __atomic_fetch_or(engine_events_slots, 1, __ATOMIC_ACQ_REL);
        }
        return 0;
    }
    engine_events_busy--;
    return -EBUSY;
}
static u32 engine_events_later_calls;
void nv_rs_rmapi_engine_events_later(void) { engine_events_later_calls++; }
u32 nv_rs_test_engine_events_later_calls(void) { return engine_events_later_calls; }
bool nv_rs_rmapi_lock_is_contended(void) { return false; }
void nv_rs_rusd_schedule(u32 ms) { (void)ms; }
u64 nv_rs_rmapi_reclaimable_pool_kib(void) { return 0x48c0; }

struct nv_rs_fast_nonstall_entry {
    u32 gpu_id;
    u32 slot_mask;
    u64 owner;
};

struct nv_rs_fast_nonstall_gpu {
    u32 gpu_id;
    u32 fallback_mask;
};

struct nv_rs_fast_nonstall_unposted {
    u32 gpu_id;
    u32 mask;
};

#define NV_RS_TEST_FAST_NONSTALL_MAX 64u
#define NV_RS_TEST_FAST_NONSTALL_MAX_GPUS 32u
#define NV_RS_TEST_POST_LOG_MAX 128u

static pthread_mutex_t fast_nonstall_lock = PTHREAD_MUTEX_INITIALIZER;
static struct nv_rs_fast_nonstall_entry fast_nonstall_entries[NV_RS_TEST_FAST_NONSTALL_MAX];
static struct nv_rs_fast_nonstall_gpu fast_nonstall_gpus[NV_RS_TEST_FAST_NONSTALL_MAX_GPUS];
static u32 fast_nonstall_count;
static u32 fast_nonstall_gpu_count;
static bool fast_nonstall_has_async;
static bool fast_nonstall_overflow;
static bool fast_nonstall_ready;
static struct nv_rs_fast_nonstall_unposted fast_nonstall_unposted[NV_RS_TEST_FAST_NONSTALL_MAX_GPUS];
static u32 fast_nonstall_unposted_count;
static u32 fast_nonstall_unposted_all;
static u64 fast_nonstall_posts[NV_RS_TEST_POST_LOG_MAX];
static u32 fast_nonstall_post_count;

static void fast_nonstall_mark_unposted_locked(u32 gpu_id, u32 mask)
{
    if (!mask)
        return;
    for (u32 i = 0; i < fast_nonstall_unposted_count; i++) {
        if (fast_nonstall_unposted[i].gpu_id == gpu_id) {
            fast_nonstall_unposted[i].mask |= mask;
            return;
        }
    }
    if (fast_nonstall_unposted_count < NV_RS_TEST_FAST_NONSTALL_MAX_GPUS) {
        fast_nonstall_unposted[fast_nonstall_unposted_count].gpu_id = gpu_id;
        fast_nonstall_unposted[fast_nonstall_unposted_count].mask = mask;
        fast_nonstall_unposted_count++;
    } else {
        fast_nonstall_unposted_all |= mask;
    }
}

void nv_rs_rmapi_file_post(u64 owner)
{
    if (fast_nonstall_post_count < NV_RS_TEST_POST_LOG_MAX)
        fast_nonstall_posts[fast_nonstall_post_count++] = owner;
}

bool nv_rs_rmapi_file_post_data(u64 owner, u32 h_object, u32 notify_index, u32 info32, uint16_t info16)
{
    (void)owner;
    (void)h_object;
    (void)notify_index;
    (void)info32;
    (void)info16;
    return true;
}

void nv_rs_rmapi_nonstall_fast_sync(const struct nv_rs_fast_nonstall_entry *entries,
                                    u32 count,
                                    const struct nv_rs_fast_nonstall_gpu *gpus,
                                    u32 gpu_count,
                                    bool has_async,
                                    bool overflow)
{
    u32 n_ent = count > NV_RS_TEST_FAST_NONSTALL_MAX ? NV_RS_TEST_FAST_NONSTALL_MAX : count;
    u32 n_gpu = gpu_count > NV_RS_TEST_FAST_NONSTALL_MAX_GPUS
                    ? NV_RS_TEST_FAST_NONSTALL_MAX_GPUS
                    : gpu_count;

    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    fast_nonstall_has_async = has_async;
    if (overflow || count > NV_RS_TEST_FAST_NONSTALL_MAX ||
        gpu_count > NV_RS_TEST_FAST_NONSTALL_MAX_GPUS) {
        fast_nonstall_overflow = true;
        fast_nonstall_count = 0;
        fast_nonstall_gpu_count = 0;
    } else {
        fast_nonstall_overflow = false;
        for (u32 i = 0; i < n_ent; i++)
            fast_nonstall_entries[i] = entries[i];
        for (u32 i = 0; i < n_gpu; i++)
            fast_nonstall_gpus[i] = gpus[i];
        fast_nonstall_count = n_ent;
        fast_nonstall_gpu_count = n_gpu;
    }
    fast_nonstall_ready = true;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
}

void nv_rs_rmapi_nonstall_fast_invalidate(bool off)
{
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    fast_nonstall_has_async = true;
    if (off)
        fast_nonstall_ready = false;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
}

u32 nv_rs_rmapi_fast_post_nonstall(u32 gpu_id, u32 mask)
{
    u32 remaining = 0;

    if (!mask)
        return 0;
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    if (!fast_nonstall_ready || fast_nonstall_overflow) {
        fast_nonstall_mark_unposted_locked(gpu_id, mask);
        if (pthread_mutex_unlock(&fast_nonstall_lock))
            abort();
        return mask;
    }
    for (u32 i = 0; i < fast_nonstall_count; i++) {
        if (fast_nonstall_entries[i].gpu_id == gpu_id &&
            (fast_nonstall_entries[i].slot_mask & mask) != 0) {
            nv_rs_rmapi_file_post(fast_nonstall_entries[i].owner);
        }
    }
    if (fast_nonstall_has_async) {
        remaining = mask;
    } else {
        for (u32 i = 0; i < fast_nonstall_gpu_count; i++) {
            if (fast_nonstall_gpus[i].gpu_id == gpu_id) {
                remaining = mask & fast_nonstall_gpus[i].fallback_mask;
                break;
            }
        }
    }
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
    return remaining;
}

u32 nv_rs_rmapi_nonstall_fast_take_unposted(u32 gpu_id, u32 mask)
{
    u32 unposted = 0;

    if (!mask)
        return 0;
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    if (fast_nonstall_unposted_all != 0) {
        unposted |= fast_nonstall_unposted_all & mask;
        fast_nonstall_unposted_all &= ~mask;
    }
    for (u32 i = 0; i < fast_nonstall_unposted_count; i++) {
        if (fast_nonstall_unposted[i].gpu_id == gpu_id) {
            unposted |= fast_nonstall_unposted[i].mask & mask;
            fast_nonstall_unposted[i].mask &= ~mask;
            if (fast_nonstall_unposted[i].mask == 0) {
                fast_nonstall_unposted[i] =
                    fast_nonstall_unposted[--fast_nonstall_unposted_count];
            }
            break;
        }
    }
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
    return unposted;
}

void nv_rs_test_fast_nonstall_reset(void)
{
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    fast_nonstall_count = 0;
    fast_nonstall_gpu_count = 0;
    fast_nonstall_has_async = false;
    fast_nonstall_overflow = false;
    fast_nonstall_ready = false;
    fast_nonstall_unposted_count = 0;
    fast_nonstall_unposted_all = 0;
    fast_nonstall_post_count = 0;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
}

void nv_rs_test_fast_nonstall_clear_posts(void)
{
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    fast_nonstall_post_count = 0;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
}

bool nv_rs_test_fast_nonstall_is_ready(void)
{
    bool ready;
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    ready = fast_nonstall_ready;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
    return ready;
}

u32 nv_rs_test_fast_nonstall_posted_count(u64 owner)
{
    u32 count = 0;
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    for (u32 i = 0; i < fast_nonstall_post_count; i++) {
        if (fast_nonstall_posts[i] == owner)
            count++;
    }
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
    return count;
}

u32 nv_rs_test_fast_nonstall_total_posts(void)
{
    u32 total;
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    total = fast_nonstall_post_count;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
    return total;
}
bool nv_rs_rmapi_gp104_ce_config(u32, u32 *) { return false; }
u64 nv_rs_rmapi_os_ctl_fd_owner(int) { return 0; }
u32 nv_rs_rmapi_os_ns_pid(u32 pid) { return pid; }
void nv_rs_rmapi_os_sleep_us(u32) {}
bool nv_rs_rmapi_userd_block_available(u32, u32, u64) { return false; }
void nv_rs_uvm_fault_poll_start(void) {}
void nv_rs_uvm_schedule_deferred_drain(void) {}

#define UNEXPECTED_KERNEL_CALL(result, name, ...) \
    result name(__VA_ARGS__) \
    { \
        fputs("unexpected kernel call: " #name "\n", stderr); \
        abort(); \
    }

static _Thread_local struct {
    bool active;
    u32 tgid;
    u64 start_time;
    u32 uid;
    int nice;
    bool has_desktop_cap;
} test_current_task;

void nv_rs_test_set_current_task(
    bool active, u32 tgid, u64 start_time, u32 uid, int nice, bool has_desktop_cap)
{
    test_current_task.active = active;
    test_current_task.tgid = tgid;
    test_current_task.start_time = start_time;
    test_current_task.uid = uid;
    test_current_task.nice = nice;
    test_current_task.has_desktop_cap = has_desktop_cap;
}

#define CURRENT_TASK_STUB(result, name, field) \
    result name(void) \
    { \
        if (test_current_task.active) \
            return test_current_task.field; \
        fputs("unexpected kernel call: " #name "\n", stderr); \
        abort(); \
    }

CURRENT_TASK_STUB(u32, nv_rs_current_tgid, tgid)
CURRENT_TASK_STUB(u64, nv_rs_current_start_time, start_time)
CURRENT_TASK_STUB(u32, nv_rs_current_uid, uid)
CURRENT_TASK_STUB(int, nv_rs_current_nice, nice)
CURRENT_TASK_STUB(bool, nv_rs_current_has_desktop_cap, has_desktop_cap)
void nv_rs_current_comm(uint8_t *out, size_t len) { if (len) out[0] = 0; }
void nv_rs_hwmon_set_limits(u32 gpu_id, u32 power_cap_mw, u32 temp_max_c, u32 temp_crit_c)
{
    (void)gpu_id;
    (void)power_cap_mw;
    (void)temp_max_c;
    (void)temp_crit_c;
}
void nv_rs_rmapi_set_power_cap_mw(u32 gpu_id, u32 power_cap_mw) { (void)gpu_id; (void)power_cap_mw; }
UNEXPECTED_KERNEL_CALL(int, nv_rs_ga10x_bar0_fill32, void *, u64, u32, u32)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_radix3_abandon_pci, void *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_radix3_free, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_gsp_radix3_alloc, void *, const uint8_t *, size_t, u64 *, void **)
UNEXPECTED_KERNEL_CALL(int, nv_rs_gsp_queue_alloc, void *, u32, u32, u64 *, uint8_t **, size_t *, u32 *, void **)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_sync_write, void *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_sync_write_range, void *, size_t, size_t)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_sync_page, void *, size_t)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_sync_read, void *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_sync_read_range, void *, size_t, size_t)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_free, void *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_abandon_pci, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_gsp_pci_info, void *, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_gsp_read_vbios, void *, uint8_t *, size_t, size_t *)
void nv_rs_gsp_log(void *, u32, u32, u32) {}
UNEXPECTED_KERNEL_CALL(int, nv_rs_runtime_request_gr_reset, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_ga10x_bar0_write_sysmem_ptes, void *, u64, const u64 *, u64, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_ga10x_bar0_write_vram_ptes, void *, u64, u64, u64, u64, u32)
UNEXPECTED_KERNEL_CALL(void, nv_rs_ga10x_link_caps, void *, u32 *, u32 *, u32 *, u32 *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_irq_arm, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_irq_bind, void *, const struct nv_rs_irq_ops *, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_irq_close, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_irq_close_lost, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_irq_quiesce, void *)
static _Atomic u32 irq_synchronize_calls;
void nv_rs_irq_synchronize(void *) { irq_synchronize_calls++; }
u32 nv_rs_test_irq_synchronize_calls(void) { return irq_synchronize_calls; }
u64 nv_rs_os_cpu_clock(u32) { return nv_rs_clock_monotonic_ns(); }
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_map, void *, u64, u64)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_read32, void *, u64, u32 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_pci_bar1_unmap, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_fill32, void *, u64, u32, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_write_words, void *, u64, const u32 *, u32)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_put_tgid, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_read64, void *, u64, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_pci_bar1_wc_unmap, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_write64, void *, u64, u64)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_write64_batch, void *, u64, const u64 *, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_zero64_batch, void *, u64, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_write_sysmem_ptes, void *, u64, const u64 *, u64, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_write_vram_ptes, void *, u64, u64, u64, u64, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_write32, void *, u64, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_zero, void *, u64, u64)
// GSP registers of the 615 status queue fixture (`fixture_gsp_regs(true)`): written values read back, unwritten
// ones read as zero. Off, no register is read and the 580 GSP queue fixture only rings the command doorbell.
#define NV_RS_TEST_GSP_REGS 64u
static bool gsp_regs_on;
static unsigned gsp_reg_count;
static u64 gsp_reg_offsets[NV_RS_TEST_GSP_REGS];
static u32 gsp_reg_values[NV_RS_TEST_GSP_REGS];
/* A PCI handle of the DMA fixture that reaches these registers too; access through any other one aborts. */
static void *gsp_regs_pci;
void fixture_gsp_regs(bool on)
{
    gsp_regs_on = on;
    gsp_reg_count = 0;
    gsp_regs_pci = NULL;
}
void fixture_gsp_regs_of(void *pci) { gsp_regs_pci = pci; }
static bool gsp_regs_refuse(void *pci) { return pci && pci != gsp_regs_pci; }
static u32 *gsp_reg(u64 offset)
{
    for (unsigned i = 0; i < gsp_reg_count; i++)
        if (gsp_reg_offsets[i] == offset)
            return &gsp_reg_values[i];
    if (gsp_reg_count == NV_RS_TEST_GSP_REGS)
        abort();
    gsp_reg_offsets[gsp_reg_count] = offset;
    gsp_reg_values[gsp_reg_count] = 0;
    return &gsp_reg_values[gsp_reg_count++];
}
int nv_rs_pci_read32_irq(void *pci, u64 offset, u32 *value)
{
    if (gsp_regs_refuse(pci) || !gsp_regs_on) {
        fputs("unexpected kernel call: nv_rs_pci_read32_irq\n", stderr);
        abort();
    }
    *value = *gsp_reg(offset);
    return 0;
}
int nv_rs_pci_write32_irq(void *pci, u64 offset, u32 value)
{
    if (gsp_regs_refuse(pci))
        abort();
    if (gsp_regs_on) {
        /* The fixture's FB flush finishes at once. */
        *gsp_reg(offset) = offset == 0x00070000u ? 0 : value;
        return 0;
    }
    if (offset != 0x110c00 || value)
        abort();
    return 0;
}
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_abandon_pages, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_acquire_cap, u32, int, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_engine_events_now, void)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_add_context, int, u32, u64, u64, u32)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_alloc_pages, u64, u64, bool, u32, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_alloc_rusd, u32, u64, u64 *, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_free_pages, u64)
UNEXPECTED_KERNEL_CALL(u64, nv_rs_rmapi_os_kernel_address, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_cmpxchg_u32, u32, u64, u64, u32, u32, u32 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_cmpxchg_u64, u32, u64, u64, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_map, u64, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_map_register, u32, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_map_va, u64, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_map_video, u32, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_read, u32, u64, u64, uint8_t *, size_t)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_read_u32_status, u32, u64, u64, u32 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_read_u64, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_read_u64_status, u32, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_kernel_unmap, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_kernel_unmap_io, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_kernel_unmap_video, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_video_phys, u32, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_write, u32, u64, u64, const uint8_t *, size_t)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_lock_user_pages, u64, u64, bool, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_doorbell, u32, u64, u64, int, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_pascal_userd, u32, u64, u64, int, u64, u32, u64 *, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_register, u32, u64, u64, bool, int, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_video, u32, u64, u64, int, u64 *, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_video_dyn, u32, const struct nv_rs_extent *, size_t, bool, u64, int, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_video_scatter, u32, u64, const struct nv_rs_extent *, size_t, int, u64 *, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_revoke_bar1_cookie, u32, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_dyn_bar1_ready, u32)
UNEXPECTED_KERNEL_CALL(bool, nv_rs_rmapi_dyn_bar1_is_live, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_rmapi_os_acquire_kms_pages, u64, u64, void **, u32 *, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_page_dma_batch, u32, u64, u64, u64, u64 *)
/* Every allocation is one contiguous DMA segment. */
u32 nv_rs_rmapi_os_dma_single_seg(u32, u64, u64 start_page, u64, u64 *dma_out)
{
    *dma_out = 0x900000000ull + start_page * 4096;
    return 0;
}
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_page_dma_peek_batch, u32, u64, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_match_offset, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_mem_check_atomic, u32, u64, u64, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_mem_pin_atomic, u32, u64, u64, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_mem_unpin_atomic, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_release_cap, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_release_retained, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_retain_pages, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_unlock_user_pages, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_unmap_pascal_userd, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_user_map, u64, u64, u32, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_retire_pci_dma, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_runtime_request_hshub_update, void *, u32, u32, u32, u32)
bool nv_rs_runtime_gr_reset_in_flight(void *pci) { (void)pci; return false; }
UNEXPECTED_KERNEL_CALL(void, nv_rs_uvm_free_fault_ring, void *, void *, u64)

static pthread_rwlock_t test_uvm_managed_sem = PTHREAD_RWLOCK_INITIALIZER;
static pthread_mutex_t test_uvm_block_mutex[64] = {
    [0 ... 63] = PTHREAD_MUTEX_INITIALIZER
};
static pthread_mutex_t test_uvm_pt_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t test_uvm_kchan_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t test_uvm_r620_fault_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t test_uvm_r620_intr_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t test_uvm_vram_pool_lock = PTHREAD_MUTEX_INITIALIZER;

static u32 test_uvm_managed_held;
u32 nv_rs_test_uvm_managed_held(void) { return __atomic_load_n(&test_uvm_managed_held, __ATOMIC_SEQ_CST); }

void nv_rs_uvm_managed_down_read(void)
{
    if (pthread_rwlock_rdlock(&test_uvm_managed_sem))
        abort();
    __atomic_add_fetch(&test_uvm_managed_held, 1, __ATOMIC_SEQ_CST);
}
void nv_rs_uvm_managed_up_read(void)
{
    __atomic_sub_fetch(&test_uvm_managed_held, 1, __ATOMIC_SEQ_CST);
    if (pthread_rwlock_unlock(&test_uvm_managed_sem))
        abort();
}
void nv_rs_uvm_managed_down_write(void)
{
    if (pthread_rwlock_wrlock(&test_uvm_managed_sem))
        abort();
    __atomic_add_fetch(&test_uvm_managed_held, 1, __ATOMIC_SEQ_CST);
}
void nv_rs_uvm_managed_up_write(void)
{
    __atomic_sub_fetch(&test_uvm_managed_held, 1, __ATOMIC_SEQ_CST);
    if (pthread_rwlock_unlock(&test_uvm_managed_sem))
        abort();
}
void nv_rs_uvm_block_lock(u32 index)
{
    if (pthread_mutex_lock(&test_uvm_block_mutex[index % 64u]))
        abort();
}
int nv_rs_uvm_block_trylock(u32 index)
{
    int rc = pthread_mutex_trylock(&test_uvm_block_mutex[index % 64u]);
    if (rc == 0)
        return 1;
    if (rc == EBUSY)
        return 0;
    abort();
}
void nv_rs_uvm_block_unlock(u32 index)
{
    if (pthread_mutex_unlock(&test_uvm_block_mutex[index % 64u]))
        abort();
}
void nv_rs_uvm_pt_lock(void)
{
    if (pthread_mutex_lock(&test_uvm_pt_mutex))
        abort();
}
void nv_rs_uvm_pt_unlock(void)
{
    if (pthread_mutex_unlock(&test_uvm_pt_mutex))
        abort();
}
void nv_rs_uvm_kchan_lock(void)
{
    if (pthread_mutex_lock(&test_uvm_kchan_mutex))
        abort();
}
void nv_rs_uvm_kchan_unlock(void)
{
    if (pthread_mutex_unlock(&test_uvm_kchan_mutex))
        abort();
}
void nv_rs_uvm_r620_fault_lock(void)
{
    if (pthread_mutex_lock(&test_uvm_r620_fault_mutex))
        abort();
}
void nv_rs_uvm_r620_fault_unlock(void)
{
    if (pthread_mutex_unlock(&test_uvm_r620_fault_mutex))
        abort();
}
unsigned long nv_rs_uvm_r620_intr_lock_irqsave(void)
{
    if (pthread_mutex_lock(&test_uvm_r620_intr_lock))
        abort();
    return 0;
}
void nv_rs_uvm_r620_intr_unlock_irqrestore(unsigned long flags)
{
    (void)flags;
    if (pthread_mutex_unlock(&test_uvm_r620_intr_lock))
        abort();
}
void nv_rs_uvm_vram_pool_lock_acquire(void)
{
    if (pthread_mutex_lock(&test_uvm_vram_pool_lock))
        abort();
}
void nv_rs_uvm_vram_pool_lock_release(void)
{
    if (pthread_mutex_unlock(&test_uvm_vram_pool_lock))
        abort();
}

/* Whether none of the UVM locks above is held. */
bool nv_rs_test_uvm_locks_free(void)
{
    pthread_mutex_t *const locks[] = { &test_uvm_pt_mutex, &test_uvm_kchan_mutex, &test_uvm_r620_fault_mutex,
                                       &test_uvm_r620_intr_lock, &test_uvm_vram_pool_lock };

    for (size_t i = 0; i < sizeof(locks) / sizeof(locks[0]); i++) {
        if (pthread_mutex_trylock(locks[i]))
            return false;
        pthread_mutex_unlock(locks[i]);
    }
    for (u32 i = 0; i < 64; i++) {
        if (!nv_rs_uvm_block_trylock(i))
            return false;
        nv_rs_uvm_block_unlock(i);
    }
    return nv_rs_test_uvm_managed_held() == 0;
}

void *nv_rs_uvm_dev_get(u32 gpu_id) { (void)gpu_id; return NULL; }
void nv_rs_uvm_dev_put(void *dev_ptr)
{
    if (dev_ptr)
        abort();
}
u64 nv_rs_uvm_cpu_to_dma(u32 gpu_id, void *cpu_ptr)
{
    (void)gpu_id;
    return (u64)(uintptr_t)cpu_ptr;
}
int nv_rs_uvm_cached_dma_prefix(u32 gpu_id, void *const *cpu_pages, u64 first_dma, u32 count)
{
    (void)gpu_id;
    (void)cpu_pages;
    (void)first_dma;
    (void)count;
    return -1;
}
void nv_rs_uvm_write32(void *cpu_ptr, u32 offset, u32 val)
{
    if (cpu_ptr && offset <= 4096u - sizeof(u32))
        *(u32 *)((unsigned char *)cpu_ptr + offset) = val;
}
u64 nv_rs_uvm_read64(const void *cpu_ptr, u32 offset)
{
    if (cpu_ptr && offset <= 4096u - sizeof(u64))
        return *(const u64 *)((const unsigned char *)cpu_ptr + offset);
    return 0;
}
int nv_rs_uvm_insert_page(void *vma_ptr, u64 addr, void *cpu_ptr)
{
    (void)vma_ptr;
    (void)addr;
    (void)cpu_ptr;
    return 0;
}
static u64 test_inserted_pages;
/* The pages nv_rs_uvm_insert_pages and nv_rs_uvm_insert_pages_mm have mapped since the last call. */
u64 nv_rs_test_take_inserted_pages(void)
{
    u64 pages = test_inserted_pages;

    test_inserted_pages = 0;
    return pages;
}
int nv_rs_uvm_insert_pages(void *vma_ptr, u64 window_va, void *chunk, bool array, u32 first, u32 count,
                           u64 upgrade_va)
{
    (void)vma_ptr;
    (void)window_va;
    (void)chunk;
    (void)array;
    (void)first;
    test_inserted_pages += count;
    (void)upgrade_va;
    return 0;
}
int nv_rs_uvm_insert_pages_mm(void *mapping_ptr, u64 window_va, void *chunk, bool array, u32 first, u32 count)
{
    (void)window_va;
    (void)array;
    if (!mapping_ptr || !chunk || first > 512u || count > 512u - first)
        abort();
    test_inserted_pages += count;
    return 0;
}
void *nv_rs_uvm_vma_mapping(void *vma_ptr) { return vma_ptr; }
void nv_rs_uvm_unmap_cpu_range(void *mapping_ptr, u64 offset, u64 len)
{
    (void)mapping_ptr;
    (void)offset;
    (void)len;
}
void *nv_rs_uvm_chunk_alloc_ex(u32 order, bool account, bool zero)
{
    size_t sz;
    void *kva;
    (void)account;
    if (order > 9u)
        return NULL;
    /* aligned to its size, as the buddy allocator's: a 64 KiB or 2 MiB PTE needs that */
    sz = (size_t)4096u << order;
    kva = aligned_alloc(sz, sz);
    return kva && zero ? memset(kva, 0, sz) : kva;
}
void *nv_rs_uvm_chunk_alloc_flags(u32 order, bool account)
{
    return nv_rs_uvm_chunk_alloc_ex(order, account, true);
}
void *nv_rs_uvm_chunk_alloc(u32 order)
{
    return nv_rs_uvm_chunk_alloc_ex(order, true, true);
}
void nv_rs_uvm_chunk_zero_pages(void *chunk, bool array, u32 first, u32 count)
{
    if (!chunk || first > 512u || count > 512u - first)
        return;
    if (!array) {
        memset((unsigned char *)chunk + (size_t)first * 4096u, 0, (size_t)count * 4096u);
        return;
    }
    for (u32 i = first; i < first + count; i++) {
        void *kva = ((void **)chunk)[i];
        if (kva)
            memset(kva, 0, 4096u);
    }
}
static u32 uvm_chunk_frees;
u32 nv_rs_test_uvm_chunk_frees(void) { return uvm_chunk_frees; }
void nv_rs_uvm_chunk_free(void *kva)
{
    uvm_chunk_frees++;
    free(kva);
}
int nv_rs_uvm_chunk_dma_map(void *dev_ptr, u32 gpu_id, void *kva, u64 size, u64 *dma_out)
{
    (void)dev_ptr;
    (void)gpu_id;
    (void)size;
    if (!kva || !dma_out)
        return -EINVAL;
    *dma_out = (u64)(uintptr_t)kva;
    return 0;
}
void nv_rs_uvm_cond_resched(void) {}
u64 nv_rs_uvm_eager_budget_bytes(void) { return 4ull * 1024ull * 1024ull * 1024ull; }
int nv_rs_uvm_page_nid(void *cpu_ptr) { (void)cpu_ptr; return 0; }
unsigned int nv_rs_uvm_nr_node_ids(void) { return 1; }
u32 nv_rs_uvm_cpu_va_bits(void) { return 48; }
u32 nv_rs_uvm_r620_vram_cap_mb(void) { return 4096; }
u32 nv_rs_uvm_r620_kchan(void) { return 2; }
u32 nv_rs_uvm_r620_kchan_hang(void) { return 0; }
u32 nv_rs_uvm_r620_faults(void) { return 3; }
u32 nv_rs_uvm_r620_fault_irq(void) { return 1; }
u32 nv_rs_uvm_r620_fault_look_us(void) { return 0; }
bool nv_rs_uvm_r620_fault_look_on(void) { return true; }
u32 nv_rs_uvm_managed_param(void) { return 2; }
u32 nv_rs_uvm_r620_test_revoke(void) { return 0; }
static u32 test_vram_refill_kick_now;
static u32 test_vram_refill_kick_deferred;
void nv_rs_test_vram_refill_kicks_reset(void)
{
    test_vram_refill_kick_now = 0;
    test_vram_refill_kick_deferred = 0;
}
u32 nv_rs_test_vram_refill_kicks_now(void) { return test_vram_refill_kick_now; }
u32 nv_rs_test_vram_refill_kicks_deferred(void) { return test_vram_refill_kick_deferred; }
void nv_rs_uvm_r620_vram_refill_arm_locked(void) {}
void nv_rs_uvm_r620_vram_refill_kick_locked(void) { test_vram_refill_kick_now++; }
void nv_rs_uvm_r620_vram_refill_kick_deferred_locked(void) { test_vram_refill_kick_deferred++; }
void nv_rs_uvm_r620_vram_refill_disarm_locked(void) {}
void nv_rs_uvm_r620_vram_refill_stop(void) {}
void nv_rs_uvm_r620_kill_schedule(void) {}
void nv_rs_uvm_r620_fault_poll_start(void) {}
void nv_rs_uvm_r620_fault_poll_stop(void) {}
void nv_rs_uvm_r620_nr_work_start(void) {}
void nv_rs_uvm_r620_nr_kick(void) {}
void nv_rs_uvm_r620_nr_work_disarm(void) {}
void nv_rs_uvm_r620_nr_work_stop(void) {}
UNEXPECTED_KERNEL_CALL(int, nv_rs_irq_cold_capabilities, void *, bool, u32 *, bool *, bool *)
/* The word read before a GPPut store in system memory; its value is never looked at. */
int nv_rs_pci_bar1_int_read32_irq(void *, u64, u32 *value)
{
    *value = 0;
    return 0;
}
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_int_write32_irq, void *, u64, u32)
void nv_rs_pci_context_wc_flush(void) {}

static u32 test_os_pages_uc_calls;
static u32 test_os_pages_wc_calls;
static u32 test_os_pages_wb_calls;
static bool test_os_pages_uc_ok = true;
static bool test_os_pages_wc_ok = true;
static bool test_os_pages_wb_ok = true;

void nv_rs_test_os_pages_reset(bool uc_ok, bool wc_ok, bool wb_ok)
{
    test_os_pages_uc_calls = 0;
    test_os_pages_wc_calls = 0;
    test_os_pages_wb_calls = 0;
    test_os_pages_uc_ok = uc_ok;
    test_os_pages_wc_ok = wc_ok;
    test_os_pages_wb_ok = wb_ok;
}

void nv_rs_test_os_pages_counts(u32 *uc, u32 *wc, u32 *wb)
{
    if (uc)
        *uc = test_os_pages_uc_calls;
    if (wc)
        *wc = test_os_pages_wc_calls;
    if (wb)
        *wb = test_os_pages_wb_calls;
}

bool nv_rs_rmapi_os_pages_uc(void *pages, u64 count)
{
    (void)pages;
    (void)count;
    test_os_pages_uc_calls++;
    return test_os_pages_uc_ok;
}

bool nv_rs_rmapi_os_pages_wc(void *pages, u64 count)
{
    (void)pages;
    (void)count;
    test_os_pages_wc_calls++;
    return test_os_pages_wc_ok;
}

bool nv_rs_rmapi_os_pages_wb(void *pages, u64 count)
{
    (void)pages;
    (void)count;
    test_os_pages_wb_calls++;
    return test_os_pages_wb_ok;
}
