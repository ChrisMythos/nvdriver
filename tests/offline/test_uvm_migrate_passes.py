"""nv_rs_uvm_ioctl (uvm_node.c): the locks of each pass of a UVM_MIGRATE, signals and other calls between two, and the
passes that a worker makes after an asynchronous call."""
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_rmapi_lock_yield import HELPERS
from test_s2idle_keep_gpu import ROOT, cc_cmd

PRELUDE = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint8_t u8;
typedef int32_t s32;
typedef uint32_t u32;
typedef unsigned long long u64;
typedef long long loff_t;
#define ERESTARTSYS 512
#define ERESTARTNOINTR 513
#define GFP_KERNEL_ACCOUNT 0
#define __user
#define likely(x) (x)
#define unlikely(x) (x)
#define ATOMIC_INIT(x) (x)
#define NSEC_PER_USEC 1000L
#define READ_ONCE(x) (x)
#define SZ_8M (8ull << 20)
#define U64_MAX (~0ull)
#define PAGE_SHIFT 12
#define TASK_INTERRUPTIBLE 1
#define TASK_UNINTERRUPTIBLE 2
#define TASK_KILLABLE 0x102
#define pr_info_ratelimited(...) ((void)snprintf(NULL, 0, __VA_ARGS__))
#define pr_info pr_info_ratelimited
#define pr_debug pr_info_ratelimited

struct mm_struct { int readers; };
static struct mm_struct mm;
static struct { struct mm_struct *mm; } task = { &mm }, *current = &task;
struct mutex { bool held; };
static struct mutex nv_rs_uvm_lock;
typedef int atomic_t;
static int atomic_read(const atomic_t *v) { return *v; }
static void atomic_inc(atomic_t *v) { ++*v; }
static void atomic_dec(atomic_t *v) { --*v; }
static bool rm_lock;
static unsigned uvm_managed;
struct address_space { int unused; };
struct file { const void *f_op; void *private_data; struct address_space *f_mapping; };
struct inode;
struct vm_area_struct { struct file *vm_file; unsigned long vm_start, vm_end, vm_pgoff; void *vm_private_data; };
struct list_head { struct list_head *next, *prev; };
struct work_struct { int queued; };
struct nv_rs_uvm_handle {
    void *state;
    struct address_space *mapping;
    struct list_head migrate_jobs;
    struct work_struct migrate_work;
};
static const int nv_rs_uvm_fops;

/* Somebody else holds the locks a call waits for from pass `busy` on, until a signal of the caller ends the wait. */
enum { NONE, INTERRUPT, KILL };
static int signal_pending, busy, passes;
/* What the passes return, and with which locks they ran: bit 0 RM's, bit 1 mmap_lock. */
static const int *results;
static unsigned ran_with[8];

static int wait_for(int ended_by)
{
    return passes >= busy && signal_pending >= ended_by ? -EINTR : 0;
}
static int nv_rs_rmapi_node_lock_interruptible(void)
{
    assert(!rm_lock && !mm.readers && !nv_rs_uvm_lock.held);
    if (wait_for(INTERRUPT))
        return -EINTR;
    rm_lock = true;
    return 0;
}
/* Only the worker, which gets no signals, release() and the end of a program wait for it like that. */
static bool in_worker, in_release;
static void nv_rs_rmapi_node_lock(void)
{
    assert((in_worker || in_release || !current->mm) && !rm_lock && !mm.readers && !nv_rs_uvm_lock.held);
    rm_lock = true;
}
static void nv_rs_rmapi_node_unlock(void) { assert(rm_lock && !nv_rs_uvm_lock.held); rm_lock = false; }
/* RM's lock is busy when a call that has the UVM lock tries for it. */
static bool rm_busy;
static bool nv_rs_rmapi_node_trylock_bounded(void)
{
    assert(!rm_lock && !mm.readers && nv_rs_uvm_lock.held);
    rm_lock = !rm_busy;
    return rm_lock;
}
/* Another thread of the program has mmap_lock for writing until the caller waits for it. The signal comes then. */
static bool writer;
static int signal_in_mmap;
static void mmap_read_lock(struct mm_struct *m)
{
    assert(m == &mm && !m->readers && !nv_rs_uvm_lock.held && writer);
    m->readers++;
    signal_pending |= signal_in_mmap;
}
static bool mmap_read_trylock(struct mm_struct *m)
{
    assert(m == &mm && !m->readers && nv_rs_uvm_lock.held);
    m->readers = !writer;
    return !writer;
}
static void mmap_read_unlock(struct mm_struct *m)
{
    assert(m == &mm && m->readers == 1 && !nv_rs_uvm_lock.held);
    m->readers--;
}
bool nv_rs_uvm_call_waits(bool also_migrates);
/* Whether a pass of a migrate that has the lock would end early for the last call that waited for it. */
static bool call_waits;
/* How many waits for it had RM's lock. */
static int waits_with_rm;
static int take(struct mutex *lock, int ended_by)
{
    assert(!lock->held);
    call_waits = nv_rs_uvm_call_waits(false);
    assert(nv_rs_uvm_call_waits(true));
    waits_with_rm += rm_lock;
    /* with mmap_lock held every mmap of the program waits for the holder of this lock too */
    assert(passes < busy || !mm.readers || writer);
    if (wait_for(ended_by))
        return -EINTR;
    lock->held = true;
    return 0;
}
static bool mutex_trylock(struct mutex *lock) { assert(!lock->held); return passes < busy && (lock->held = true); }
static bool mutex_is_locked(struct mutex *lock) { return lock->held; }
static void mutex_lock(struct mutex *lock) { take(lock, KILL + 1); }
static int mutex_lock_interruptible(struct mutex *lock) { return take(lock, INTERRUPT); }
static int mutex_lock_killable(struct mutex *lock) { return take(lock, KILL); }
static void mutex_unlock(struct mutex *lock) { assert(lock->held); lock->held = false; }

/* A migrate waits for a call that waits for its turn, and holds nothing meanwhile. */
static unsigned waited_us;
static void udelay(unsigned us)
{
    assert(!nv_rs_uvm_lock.held && !mm.readers && !rm_lock);
    waited_us += us;
}
static void usleep_range(unsigned min, unsigned max) { assert(min < max); udelay(max); }
static u64 ktime_get_ns(void) { return 0; }

/* The worker of a file runs when the test calls it. */
static void INIT_LIST_HEAD(struct list_head *list) { list->next = list->prev = list; }
static bool list_empty(const struct list_head *list) { return list->next == list; }
static void list_add_tail(struct list_head *entry, struct list_head *list)
{
    assert(nv_rs_uvm_lock.held);
    entry->next = list;
    entry->prev = list->prev;
    list->prev->next = entry;
    list->prev = entry;
}
static void list_del(struct list_head *entry)
{
    assert(nv_rs_uvm_lock.held);
    entry->prev->next = entry->next;
    entry->next->prev = entry->prev;
}
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define list_first_entry_or_null(list, type, member) \
    (list_empty(list) ? NULL : container_of((list)->next, type, member))
#define list_for_each_entry(pos, list, member) \
    for (pos = container_of((list)->next, typeof(*pos), member); &pos->member != (list); \
         pos = container_of(pos->member.next, typeof(*pos), member))
#define list_for_each_entry_safe(pos, next_pos, list, member) \
    for (pos = container_of((list)->next, typeof(*pos), member), next_pos = container_of(pos->member.next, typeof(*pos), member); \
         &pos->member != (list); pos = next_pos, next_pos = container_of(pos->member.next, typeof(*pos), member))
struct workqueue_struct;
/* How many passes there were when it was woken first. */
static int woken;
static bool queue_work(struct workqueue_struct *queue, struct work_struct *work)
{
    assert(queue && nv_rs_uvm_lock.held);
    if (!work->queued++)
        woken = passes;
    return true;
}
struct mem_cgroup { int refs; };
static struct mem_cgroup caller, *charged;
static struct mem_cgroup *get_mem_cgroup_from_mm(struct mm_struct *m) { assert(m == &mm); caller.refs++; return &caller; }
static void mem_cgroup_put(struct mem_cgroup *memcg) { memcg->refs--; }
static struct mem_cgroup *set_active_memcg(struct mem_cgroup *memcg)
{
    struct mem_cgroup *old = charged;
    charged = memcg;
    return old;
}
static int allocs;
static void *kzalloc(size_t size, int flags) { (void)flags; allocs++; return calloc(1, size); }
static void kfree(void *p) { free(p); }

static struct file *fget(int fd) { (void)fd; return NULL; }
static void fput(struct file *file) { (void)file; }
static void *kvmalloc(size_t size, int flags) { (void)flags; return malloc(size); }
static void kvfree(void *p) { free(p); }
static unsigned long copy_from_user(void *to, const void *from, size_t n) { memcpy(to, from, n); return 0; }
static unsigned long copy_to_user(void *to, const void *from, size_t n)
{
    assert(!nv_rs_uvm_lock.held && !mm.readers && !rm_lock);
    memcpy(to, from, n);
    return 0;
}
static bool nv_rs_runtime_engines(void) { return true; }
static int nv_rs_uvm_file_route_size(const void *state, u32 cmd, size_t *size)
{
    (void)state;
    *size = cmd == 0x35 ? 0x20 : 0x50;
    return 0;
}
static int nv_rs_uvm_file_route_status_offset(const void *state, u32 cmd, size_t *offset)
{
    (void)state;
    *offset = cmd == 0x35 ? 0x18 : 0x48;
    return 0;
}
"""
STUBS = r"""
#define nv_rs_uvm_export_dmabuf(handle, arg) (abort(), 0)
#define nv_rs_uvm_residency_copy_in(params, samples) abort()
/* From pass `maps` on there were copies, and pass `fails` ends with an error in its status. Pass `drains` asks for RM's
 * lock before it looks at its arguments. `others`: how many passes were not of the migrate at hand. */
static int maps = 99, fails = 99, drains = 99, others;
static u64 lengths[8], pool = 0x1000;
/* The payloads in the order they were written. */
static u32 written[8];
static int writes;
/* The call at hand stops channels: no stream may still wait for the semaphore of a job then. */
static bool settles;
static struct list_head *jobs;
static bool nv_rs_uvm_file_is_semaphore(const void *state, u64 addr)
{
    (void)state;
    assert(nv_rs_uvm_lock.held);
    return addr && addr == pool;
}
static int nv_rs_uvm_file_ioctl(void *file, u32 command, u8 *block, size_t length, bool mm_same, void *mm_other,
                                struct nv_rs_external_map_diagnostic *diagnostic,
                                const struct nv_rs_uvm_residency_samples *residency, bool mmap_locked,
                                bool rm_lock_held, struct nv_rs_uvm_migrate_pass *migrate)
{
    (void)file; (void)mm_same; (void)mm_other; (void)diagnostic; (void)residency;
    assert(nv_rs_uvm_lock.held && rm_lock_held == rm_lock && mmap_locked == (mm.readers == 1));
    /* what a pass of the worker allocates is charged to the program too */
    assert(charged == (in_worker || (settles && command == NV_RS_UVM_MIGRATE) ? &caller : NULL));
    assert(!settles || command == NV_RS_UVM_MIGRATE || (rm_lock && list_empty(jobs)));
    ran_with[passes] = rm_lock | mm.readers << 1;
    if (passes == drains) {
        others++;
        return results[passes++];
    }
    if (command == NV_RS_UVM_MIGRATE_RANGE_GROUP) {
        const u32 status = passes == fails ? 0x51 : 0;

        assert(length == 0x20);
        memcpy(block + 0x18, &status, sizeof(status));
    }
    if (command == NV_RS_UVM_MIGRATE) {
        struct nv_rs_uvm_migrate_params p;

        assert(length == sizeof(p));
        /* a pass goes on where the one before it stopped */
        assert(migrate->at++ == (u64)(passes - others));
        memcpy(&p, block, sizeof(p));
        /* only the first pass of a call that may leave the rest is short */
        assert(migrate->hand_over == (uvm_migrate_async && nv_rs_uvm_migrate_wq && !in_worker && (p.flags & 1) &&
                                      p.length > SZ_8M && memcmp(p.destination, nv_rs_uvm_cpu_uuid, 16)));
        /* what Rust refuses: a payload without a semaphore, and, for a job that only writes its semaphore, a GPU that may
         * be gone or a CPU node that nobody checked */
        assert(p.semaphore || !p.payload);
        assert(!charged || p.length || (!memcmp(p.destination, nv_rs_uvm_cpu_uuid, 16) && p.cpu_node == -1));
        lengths[passes] = p.length;
        migrate->mapped |= passes >= maps;
        p.status = results[passes] ? 0x59 : passes == fails ? 0x51 : 0;
        if (!results[passes] && !p.status && (p.flags & 1) && p.semaphore)
            written[writes++] = p.payload;
        /* the next job had one pass, in its call */
        if (charged && !results[passes] && !p.status)
            others = passes;
        memcpy(block, &p, sizeof(p));
    }
    return results[passes++];
}
/* What release() and the end of a mapping do in Rust. */
static int released, closed, flushed;
/* The program has channels, and how often they were stopped. */
static int channels, stopped;
static void nv_rs_uvm_file_release(void *state)
{
    assert(state && nv_rs_uvm_lock.held && rm_lock && list_empty(jobs));
    released++;
}
static void nv_rs_uvm_managed_counters(u64 *out, u32 n) { (void)out; (void)n; }
static int nv_rs_uvm_file_teardown_stop(void *state, u64 start, bool rm_held)
{
    (void)state; (void)start;
    assert(nv_rs_uvm_lock.held && rm_lock == rm_held);
    if (rm_held) {
        assert(channels && list_empty(jobs));
        stopped++;
    }
    return rm_held ? 0 : channels;
}
static void unmap_mapping_range(struct address_space *mapping, loff_t start, loff_t length, int even_cows)
{
    (void)start; (void)even_cows;
    assert(mapping && length && !nv_rs_uvm_lock.held);
}
static void nv_rs_uvm_file_vma_closed(void *state, u64 start, u64 end, bool tracked);
static bool flush_work(struct work_struct *work);
"""
MAIN = r"""
enum { TO_CPU, TO_GPU, NO_LENGTH, GROUP_TO_CPU };
#define RM 1
#define MMAP 2

static long migrate(int what, const int *rc)
{
    u8 block[0x50] = { 0 };
    int state;
    struct nv_rs_uvm_handle handle = { .state = &state };
    struct file file = { &nv_rs_uvm_fops, &handle, NULL };
    long ret;

    if (what == GROUP_TO_CPU)
        memcpy(block + 8, nv_rs_uvm_cpu_uuid, 16);
    else {
        block[8] = what == NO_LENGTH ? 0 : 0x40;
        memcpy(block + 16, nv_rs_uvm_cpu_uuid, 16);
        block[16] ^= what == TO_GPU;
    }
    INIT_LIST_HEAD(&handle.migrate_jobs);
    passes = 0;
    results = rc;
    ret = nv_rs_uvm_ioctl(&file, what == GROUP_TO_CPU ? NV_RS_UVM_MIGRATE_RANGE_GROUP : NV_RS_UVM_MIGRATE,
                          (unsigned long)block);
    assert(!nv_rs_uvm_lock.held && !mm.readers && !rm_lock);
    return ret;
}
#define RC(...) (const int[]){ __VA_ARGS__ }
#define RAN(...) do { \
    const unsigned with[] = { __VA_ARGS__ }; \
    assert(passes == sizeof(with) / sizeof(*with) && !memcmp(ran_with, with, sizeof(with))); \
} while (0)

static struct nv_rs_uvm_handle *async;
static struct nv_rs_uvm_migrate_params call;

static void nv_rs_uvm_file_vma_closed(void *state, u64 start, u64 end, bool tracked)
{
    struct nv_rs_uvm_migrate_job *job;

    assert(state == async->state && tracked && nv_rs_uvm_lock.held && !rm_lock);
    /* another mapping can get the addresses next */
    list_for_each_entry(job, &async->migrate_jobs, entry)
        assert(!job->params.length || job->params.base >= end || job->params.base + job->params.length <= start);
    closed++;
}
static void open_file(void)
{
    async = calloc(1, sizeof(*async));
    async->state = malloc(1);
    async->mapping = calloc(1, sizeof(*async->mapping));
    INIT_LIST_HEAD(&async->migrate_jobs);
    jobs = &async->migrate_jobs;
}
static long async_ioctl(u32 cmd, void *params)
{
    struct file file = { &nv_rs_uvm_fops, async, NULL };
    long ret = nv_rs_uvm_ioctl(&file, cmd, (unsigned long)params);

    assert(!nv_rs_uvm_lock.held && !mm.readers && !rm_lock);
    return ret;
}
/* An asynchronous call for 64 MiB, payload 7. rc has the results of its passes and then of the worker's. */
static void start(const int *rc)
{
    call = (struct nv_rs_uvm_migrate_params){
        .base = 1 << 26, .length = 1 << 26, .flags = 1, .semaphore = 0x1000, .payload = 7, .cpu_node = -5, .status = 0xff,
    };
    passes = writes = others = allocs = async->migrate_work.queued = 0;
    results = rc;
    assert(async_ioctl(NV_RS_UVM_MIGRATE, &call) == 0 && !call.status);
}
static void run(struct work_struct *item)
{
    assert(!nv_rs_uvm_lock.held && !mm.readers && !rm_lock && !charged);
    current->mm = NULL;
    in_worker = true;
    nv_rs_uvm_migrate_work_fn(item);
    in_worker = false;
    current->mm = &mm;
    assert(!nv_rs_uvm_lock.held && !mm.readers && !rm_lock && list_empty(jobs) && !charged);
    assert(!caller.refs);
}
static void work(void) { run(&async->migrate_work); }
/* The worker takes both locks, so nobody may wait for it with one of them. */
static bool flush_work(struct work_struct *item)
{
    assert(!nv_rs_uvm_lock.held && !mm.readers && !rm_lock);
    flushed++;
    if (!item->queued)
        return false;
    run(item);
    return true;
}
/* With the job at `at`. */
static void cancel(u64 at, u64 from, u64 to, const u8 *destination)
{
    struct nv_rs_uvm_migrate_job *job = list_first_entry_or_null(jobs, struct nv_rs_uvm_migrate_job, entry);
    const u64 next = job->pass.at;

    nv_rs_uvm_lock_acquire();
    job->pass.at = at;
    nv_rs_uvm_migrate_cancel(async, from, to, destination);
    job->pass.at = next;
    mutex_unlock(&nv_rs_uvm_lock);
}
/* A later call, whose first pass is number 1. */
static long later(u32 cmd, void *params)
{
    others = 1;
    return async_ioctl(cmd, params);
}

static void asynchronous(void)
{
    const u64 base = 1 << 26, end = 2 * base;
    const struct { u64 at, from, to, left; bool unmap; } ends[] = {
        { base, end - 4096, end, 0, true },                      /* any page of it */
        { base + 8192, base, base + 4096, 0, true },
        { base, base, base + 4096, 0, false },                   /* where it would go on */
        { base + 8192, base, base + 8192, base, false },         /* only what it has moved already */
        { base + 8192, end - 4096, end, base - 4096, false },    /* its end: what comes before still moves */
    };
    struct nv_rs_uvm_migrate_params other;
    struct { u64 group; u8 destination[16]; u32 status, unused; } group;

    nv_rs_uvm_migrate_wq = (void *)&caller;
    busy = 99;
    writer = false;
    signal_in_mmap = signal_pending = NONE;
    open_file();

    /* unless the parameter is set, nothing is new: the same passes, no memory, no worker */
    maps = 0;
    assert(!uvm_migrate_async);
    start(RC(2, 2, 1, 2, 0));
    RAN(0, 0, 0, RM, 0);
    assert(writes == 1 && list_empty(jobs) && !allocs && !async->migrate_work.queued);
    uvm_migrate_async = true;

    /* one pass in the call, while the worker wakes up; then every kind of pass without the call */
    start(RC(2, 2, 1, 2, 0));
    assert(passes == 1 && !writes && !list_empty(jobs) && async->migrate_work.queued == 2 && woken == 0);
    work();
    RAN(0, 0, 0, RM, 0);
    assert(writes == 1 && written[0] == 7);
    /* the first pass had to get chunks */
    maps = 1;
    start(RC(1, 2, 0));
    assert(passes == 2 && !writes);
    work();
    RAN(0, RM, 0);
    assert(writes == 1);
    maps = 0;

    /* The worker waits as a migrate does: no pass ends early for it, RM calls go on, and no signal ends the wait.
     * Between two passes a call that waits goes first. */
    start(RC(2, 2, 1, 2, 0));
    busy = 0;
    waits_with_rm = 0;
    signal_pending = KILL;
    work();
    RAN(0, 0, 0, RM, 0);
    assert(!call_waits && !waits_with_rm);
    busy = 99;
    signal_pending = NONE;
    start(RC(2, 2, 1, 2, 0));
    waited_us = 0;
    nv_rs_uvm_lock_waiters = 1;
    work();
    nv_rs_uvm_lock_waiters = 0;
    assert(passes == 5 && waited_us >= 4 * 200);

    /* the call does it all: one pass was enough, nothing had to move, a GPU may cache the pool, there is no queue */
    for (int i = 0; i < 4; i++) {
        maps = i == 1 ? 99 : 0;
        pool = i == 2 ? 0 : 0x1000;
        nv_rs_uvm_migrate_wq = i == 3 ? NULL : (void *)&caller;
        start(i ? RC(2, 2, 2, 0) : RC(0));
        assert(passes == (i ? 4 : 1) && writes == 1 && list_empty(jobs) && !caller.refs);
        assert((async->migrate_work.queued == 0) == (i == 3));
        work();
        assert(passes == (i ? 4 : 1) && writes == 1);
    }
    maps = 0;
    pool = 0x1000;
    nv_rs_uvm_migrate_wq = (void *)&caller;
    /* neither do these leave anything to it: up to 8 MiB, to the CPU, synchronous */
    for (int i = 0; i < 3; i++) {
        other = (struct nv_rs_uvm_migrate_params){ .base = base, .length = i ? 1 << 26 : 8 << 20, .flags = i != 2 };
        if (i == 1)
            memcpy(other.destination, nv_rs_uvm_cpu_uuid, sizeof(other.destination));
        passes = others = allocs = async->migrate_work.queued = 0;
        results = RC(2, 2, 0);
        assert(async_ioctl(NV_RS_UVM_MIGRATE, &other) == 0);
        assert(passes == 3 && !allocs && !async->migrate_work.queued && list_empty(jobs));
    }

    /* an unmapped page or a later call to another place ends the job, but not the semaphore */
    for (size_t i = 0; i < sizeof(ends) / sizeof(*ends); i++) {
        start(RC(2, 0));
        cancel(base, end, U64_MAX, NULL);
        cancel(base, 0, base, NULL);
        cancel(base, 0, U64_MAX, call.destination);
        cancel(ends[i].at, ends[i].from, ends[i].to, ends[i].unmap ? NULL : nv_rs_uvm_cpu_uuid);
        work();
        assert(passes == 2 && lengths[1] == ends[i].left && writes == 1 && written[0] == 7);
    }
    /* the ioctl does that, but not for a call that was refused */
    for (int refused = 0; refused < 2; refused++) {
        start(RC(2, 0, 0));
        other = (struct nv_rs_uvm_migrate_params){ .base = base, .length = 4096 };
        memcpy(other.destination, nv_rs_uvm_cpu_uuid, sizeof(other.destination));
        fails = refused ? 1 : 99;
        assert(later(NV_RS_UVM_MIGRATE, &other) == 0 && (other.status != 0) == refused);
        work();
        assert(passes == 3 && lengths[2] == (refused ? base : 0) && writes == 1);
        /* also if the first pass only wanted RM's lock, before it looked at the arguments */
        start(RC(2, 1, 0, 0));
        drains = 1;
        fails = refused ? 2 : 99;
        assert(later(NV_RS_UVM_MIGRATE, &other) == 0 && (other.status != 0) == refused);
        work();
        assert(passes == 4 && lengths[3] == (refused ? base : 0) && writes == 1);
        drains = 99;
        /* a range group, wherever its ranges are; to the same place the job goes on */
        for (int same = 0; same < 2; same++) {
            start(RC(2, 0, 0));
            memset(&group, 0, sizeof(group));
            group.group = 5;
            if (!same)
                memcpy(group.destination, nv_rs_uvm_cpu_uuid, sizeof(group.destination));
            fails = refused ? 1 : 99;
            assert(later(NV_RS_UVM_MIGRATE_RANGE_GROUP, &group) == 0 && (group.status != 0) == refused);
            work();
            assert(passes == 3 && lengths[2] == (refused || same ? base : 0) && writes == 1);
        }
        fails = 99;
    }
    /* also if it takes several passes and a later one fails: the worker may not move the pages back in between */
    start(RC(2, 2, 0, 0));
    fails = 2;
    assert(later(NV_RS_UVM_MIGRATE, &other) == 0 && other.status);
    others = 2;
    work();
    assert(passes == 4 && !lengths[3] && writes == 1);
    fails = 99;
    /* a later call without a length moves nothing, so it ends nothing */
    start(RC(2, 0, 0));
    other = (struct nv_rs_uvm_migrate_params){ .base = base + 8192, .flags = 1, .semaphore = 0x1000, .payload = 9 };
    memcpy(other.destination, nv_rs_uvm_cpu_uuid, sizeof(other.destination));
    assert(later(NV_RS_UVM_MIGRATE, &other) == 0);
    work();
    assert(passes == 3 && lengths[2] == base && writes == 2);
    /* nor does an error */
    fails = 2;
    start(RC(2, 2, 0, 0));
    work();
    assert(passes == 4 && lengths[2] == base && !lengths[3] && writes == 1);
    fails = 99;
    start(RC(2, -EINVAL, 0));
    work();
    assert(passes == 3 && !lengths[2] && writes == 1);

    /* the semaphore pool is freed; another one may have its address by the time the job is done */
    start(RC(2, 0, 0));
    pool = 0;
    other = (struct nv_rs_uvm_migrate_params){ 0 };
    assert(later(NV_RS_UVM_FREE, &other) == 0);
    pool = 0x1000;
    work();
    assert(passes == 3 && lengths[2] == base && !writes);

    /* jobs run in the order of their calls, also after the parameter was cleared */
    start(RC(2, 2, 0, 0));
    call.payload = 8;
    assert(later(NV_RS_UVM_MIGRATE, &call) == 0 && passes == 2 && !writes);
    uvm_migrate_async = false;
    work();
    assert(passes == 4 && writes == 2 && written[0] == 7 && written[1] == 8);
    uvm_migrate_async = true;

    /* the end of a mapping, also of a part of it, and of one that has nothing to do with the job */
    for (int part = 0; part < 3; part++) {
        struct file file = { &nv_rs_uvm_fops, async, async->mapping };
        struct vm_area_struct vma = { &file, end - (part == 1 ? 4096 : base), end, 0, &vma };

        if (part == 2)
            vma.vm_start = end, vma.vm_end = end + 4096;
        start(RC(2, 0));
        nv_rs_uvm_vma_close_common(&vma, true);
        assert(!nv_rs_uvm_lock.held && closed == part + 1 && passes == 1 && !writes);
        work();
        assert(passes == 2 && lengths[1] == (part == 2 ? base : 0) && writes == 1);
    }

    /* Channels are stopped, by a call or because the program is gone. One of them may wait for the semaphore of a job,
     * and the stop waits for the channel with both locks held: all semaphores are written before. */
    for (int i = 0; i < 4; i++) {
        const u32 cmd[] = { NV_RS_UVM_UNREGISTER_GPU_VASPACE, NV_RS_UVM_UNREGISTER_CHANNEL, NV_RS_UVM_UNREGISTER_GPU };
        struct file file = { &nv_rs_uvm_fops, async, async->mapping };
        struct vm_area_struct vma = { &file, base, base + 4096, 0, &vma };
        u8 block[0x50] = { 0 };

        start(RC(2, 2, 0, 0, 0));
        call.payload = 8;
        assert(later(NV_RS_UVM_MIGRATE, &call) == 0 && !writes);
        settles = true;
        if (i < 3) {
            assert(async_ioctl(cmd[i], block) == 0 && passes == 5);
        } else {
            current->mm = NULL;
            channels = 1;
            nv_rs_uvm_vma_close_common(&vma, true);
            channels = 0;
            current->mm = &mm;
            assert(stopped == 1 && passes == 4);
        }
        settles = false;
        assert(!nv_rs_uvm_lock.held && !rm_lock && list_empty(jobs) && !caller.refs);
        assert(!lengths[2] && !lengths[3] && writes == 2 && written[0] == 7 && written[1] == 8);
        /* nothing is left for the worker */
        work();
        assert(passes == (i < 3 ? 5 : 4) && writes == 2);
    }

    /* The file is closed: every semaphore is written before anything goes away. Without a job there is only the wait for
     * the worker, which may still be on its way out. */
    flushed = 0;
    for (int left = 0; left < 3; left++) {
        struct file file = { &nv_rs_uvm_fops, async, async->mapping };

        writes = 0;
        if (left)
            start(left == 1 ? RC(2, 0) : RC(2, 2, 0, 0));
        assert(left < 2 || later(NV_RS_UVM_MIGRATE, &call) == 0);
        in_release = true;
        assert(nv_rs_uvm_release(NULL, &file) == 0);
        in_release = false;
        assert(released == left + 1 && flushed == left + 1 && writes == left && !file.f_mapping);
        assert(!left || (passes == 2 * left && !lengths[left] && !lengths[2 * left - 1]));
        open_file();
    }
}

int main(void)
{
    for (uvm_managed = 2; uvm_managed <= 4; uvm_managed++) {
        const unsigned mmap = uvm_managed >= 3 ? MMAP : 0;

        assert(migrate(TO_GPU, RC(2, 1, 2, 0)) == 0);
        RAN(0, 0, RM, 0);
        assert(migrate(NO_LENGTH, RC(0)) == 0);
        RAN(0);
        /* always with RM's lock, and in one pass */
        assert(migrate(GROUP_TO_CPU, RC(0)) == 0);
        RAN(RM | mmap);
    }
    uvm_managed = 2;
    assert(migrate(TO_CPU, RC(0)) == 0);
    RAN(RM);

    uvm_managed = 4;
    /* an R620 GPU */
    assert(migrate(TO_CPU, RC(2, 2, 0)) == 0);
    RAN(MMAP, MMAP, MMAP);
    /* a deferred TLB flush before the second pass */
    assert(migrate(TO_CPU, RC(2, 1, 2, 0)) == 0);
    RAN(MMAP, MMAP, RM | MMAP, MMAP);
    /* another GPU */
    assert(migrate(TO_CPU, RC(1, 0)) == 0);
    RAN(MMAP, RM | MMAP);
    /* an error ends the call in any pass */
    assert(migrate(TO_CPU, RC(-EINVAL)) == -EINVAL);
    assert(migrate(TO_CPU, RC(2, 2, -EOPNOTSUPP)) == -EOPNOTSUPP);
    RAN(MMAP, MMAP, MMAP);
    assert(migrate(TO_CPU, RC(1, -EINVAL)) == -EINVAL);
    RAN(MMAP, RM | MMAP);
    current->mm = NULL;
    assert(migrate(TO_CPU, RC(2, 0)) == 0);
    RAN(0, 0);
    current->mm = &mm;

    /* a signal while the call waits for the thread that has mmap_lock */
    writer = true;
    busy = 0;
    signal_in_mmap = INTERRUPT;
    assert(migrate(TO_CPU, RC(2, 0)) == -ERESTARTSYS && passes == 0);
    signal_in_mmap = signal_pending = NONE;

    for (int run = 0; run < 4; run++) {
        const int what = run & 1 ? TO_GPU : TO_CPU;
        const unsigned mmap = what == TO_CPU ? MMAP : 0;

        writer = run & 2;

        /* nothing was done yet: the signal's handler runs first */
        signal_pending = INTERRUPT;
        busy = 0;
        assert(migrate(what, RC(2, 0)) == -ERESTARTSYS && passes == 0);
        /* later a signal does not throw the call back to the first block, but SIGKILL ends it */
        for (busy = 1; busy < 3; busy++) {
            signal_pending = INTERRUPT;
            assert(migrate(what, RC(2, 2, 2, 0)) == 0);
            RAN(mmap, mmap, mmap, mmap);
            signal_pending = KILL;
            assert(migrate(what, RC(2, 2, 2, 0)) == -ERESTARTNOINTR && passes == busy);
        }
        /* the wait for RM's lock does begin again, never with EINTR */
        signal_pending = INTERRUPT;
        busy = 1;
        assert(migrate(what, RC(1, 0)) == -ERESTARTNOINTR);
        RAN(mmap);
        signal_pending = NONE;

        /* a call that waits goes first after every pass, but one that gets no CPU does not hold up the migrate */
        busy = 9;
        waited_us = 0;
        assert(migrate(what, RC(2, 1, 0)) == 0 && waited_us == 0);
        nv_rs_uvm_lock_waiters = 1;
        assert(migrate(what, RC(0)) == 0 && waited_us == 0);
        assert(migrate(what, RC(2, 1, 0)) == 0 && waited_us >= 2 * 200 && waited_us <= 2 * 510);
        nv_rs_uvm_lock_waiters = 0;
    }

    /* a pass ends early for any call that waits, but not for another migrate, also not for its pass with RM's lock */
    busy = 0;
    writer = false;
    assert(migrate(TO_CPU, RC(2, 0)) == 0 && !call_waits);
    assert(migrate(TO_GPU, RC(2, 0)) == 0 && !call_waits);
    assert(migrate(TO_GPU, RC(1, 0)) == 0 && !call_waits);
    RAN(0, RM);
    assert(migrate(GROUP_TO_CPU, RC(0)) == 0 && call_waits);
    RAN(RM | MMAP);
    /* so far nobody waited with RM's lock, or every RM call would have waited too */
    assert(waits_with_rm == 0);
    /* it stays busy, so the normal order it is, and now the pass does end early */
    rm_busy = true;
    assert(migrate(TO_GPU, RC(1, 0)) == 0 && call_waits && waits_with_rm == 1);
    RAN(0, RM);
    assert(migrate(TO_GPU, RC(1, 2, 0)) == 0 && !call_waits && waits_with_rm == 2);
    rm_busy = false;
    /* a thread writes mmap_lock: that comes between the two locks, also if a signal comes then */
    writer = true;
    assert(migrate(GROUP_TO_CPU, RC(0)) == 0 && call_waits && waits_with_rm == 3);
    RAN(RM | MMAP);
    signal_in_mmap = INTERRUPT;
    assert(migrate(GROUP_TO_CPU, RC(0)) == -ERESTARTSYS && passes == 0);
    asynchronous();
    /* also after every signal above */
    assert(!nv_rs_uvm_lock_waiters && !nv_rs_uvm_migrate_waiters);
    return 0;
}
"""


class UvmMigratePasses(unittest.TestCase):
    def test_locks_and_signals_of_the_passes(self) -> None:
        source = (ROOT / "kernel-open/nvidia/uvm_node.c").read_text()

        def cut(pattern: str) -> str:
            return re.search(pattern, source, re.S | re.M).group(0)

        types = [
            *re.findall(r"^#define NV_RS_UVM_(?:\w*INITIALIZE|MAP_EXTERNAL_ALLOCATION|FREE|MIGRATE\w*|QUERY_RESIDENCY\w*"
                        r"|EXPORT_DMABUF|UNREGISTER_\w*) .*$", source, re.M),
            cut(r"^static const u8 nv_rs_uvm_cpu_uuid\[16\] = \{.*?^\};\n"),
            *(cut(rf"^struct {name} \{{.*?^\}};\n") for name in (
                "nv_rs_external_map_diagnostic", "nv_rs_uvm_residency_samples", "nv_rs_uvm_migrate_pass",
                "nv_rs_uvm_migrate_params", "nv_rs_uvm_migrate_job")),
            cut(r"^static bool uvm_migrate_async;\n"),
            cut(r"^static struct workqueue_struct \*nv_rs_uvm_migrate_wq;\n"),
        ]
        functions = [
            HELPERS,
            cut(r"^static atomic_t nv_rs_uvm_lock_waiters .*?;\n"),
            cut(r"^static atomic_t nv_rs_uvm_migrate_waiters .*?;\n"),
            cut(r"^bool nv_rs_uvm_call_waits\(bool also_migrates\)\n\{.*?^\}\n"),
        ] + [
            cut(rf"^static [\w ]+[ *]{name}\([^;{{]*\)\n{{.*?^}}\n")
            for name in ("nv_rs_uvm_lock_acquire_state", "nv_rs_uvm_lock_acquire", "nv_rs_uvm_lock_wait",
                         "nv_rs_uvm_rm_lock", "nv_rs_uvm_lock_with_rm", "nv_rs_uvm_migrate_is_cpu",
                         "nv_rs_uvm_cmd_needs_rm_lock", "nv_rs_uvm_ioctl_lock", "nv_rs_uvm_migrate_prepare",
                         "nv_rs_uvm_migrate_job_free", "nv_rs_uvm_migrate_hand_over",
                         "nv_rs_uvm_migrate_only_semaphore", "nv_rs_uvm_migrate_job_pass", "nv_rs_uvm_migrate_settle",
                         "nv_rs_uvm_cmd_stops_channels", "nv_rs_uvm_migrate_cancel", "nv_rs_uvm_migrate_after",
                         "nv_rs_uvm_migrate_work_fn", "nv_rs_uvm_ioctl", "nv_rs_uvm_release", "nv_rs_uvm_managed_closed",
                         "nv_rs_uvm_vma_teardown_stop", "nv_rs_uvm_vma_close_common")
        ]
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory, "test")
            Path(directory, "test.c").write_text("\n".join([PRELUDE, *types, STUBS, *functions, MAIN]))
            subprocess.run(
                [*cc_cmd(), "-std=c2x", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
                 f"{directory}/test.c", "-o", program], check=True)
            subprocess.run([program], check=True)

    def test_a_mapping_and_the_module_end_after_their_jobs(self) -> None:
        source = (ROOT / "kernel-open/nvidia/uvm_node.c").read_text()
        bodies = dict(re.findall(r"^(?:static )?\w+ (\w+)\([^;{]*\)\n(\{.*?^\})\n", source, re.S | re.M))

        # whatever ends a managed mapping ends the jobs for it too; the other one is a semaphore pool
        self.assertEqual({name for name, body in bodies.items() if "nv_rs_uvm_file_vma_closed(" in body},
                         {"nv_rs_uvm_managed_closed", "nv_rs_uvm_vma_open_semaphore"})
        # no file is open anymore, and no lock is held
        steps = [bodies["nv_rs_uvm_node_exit"].index(step) for step in (
            "misc_deregister(&nv_rs_uvm_device)", "destroy_workqueue(nv_rs_uvm_migrate_wq)", "nv_rs_rm_api_lock()",
            "nv_rs_uvm_node_cleanup()")]
        self.assertEqual(steps, sorted(steps))


if __name__ == "__main__":
    unittest.main()
