import os
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]


def function(file, name):
    source = (ROOT / "kernel-open/nvidia" / file).read_text()
    return re.search(rf"(?m)^(?:static )?void {name}\([^;\n]*\)\n\{{[\s\S]*?\n\}}", source).group()


FIXTURE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>

struct device { bool tree_backing, cpu_dma, rmapi_dma; };
struct nv_rs_pci { struct device dev; };
struct work_struct { int unused; };
struct delayed_work { struct work_struct work; };
struct nv_rs_gpu_owner { void *pci; void *gpu; struct delayed_work retry; bool retiring_dma; };

#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define to_delayed_work(ptr) container_of(ptr, struct delayed_work, work)
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define DECLARE_DELAYED_WORK(name, fn) struct delayed_work name
#define DEFINE_SPINLOCK(name) bool name
#define spin_lock_irqsave(lock, flags) do { (flags) = 0; assert(!*(lock)); *(lock) = true; } while (0)
#define spin_unlock_irqrestore(lock, flags) do { (void)(flags); assert(*(lock)); *(lock) = false; } while (0)
#define msecs_to_jiffies(ms) (ms)
#define atomic_read(x) (*(x))
#define wait_event(q, condition) assert(condition)

static bool drained, timer_pending, nv_rs_uvm_lock;
static struct nv_rs_pci pci;
static unsigned retries, released, callback_delay, pending_owners;
static void *cleanup_queue = (void *)1;
static struct nv_rs_gpu_owner owner;

static void destroy_workqueue(void *queue) { assert(queue && !timer_pending); }
static unsigned nv_rs_pci_gpu_id(void *lease) { assert(lease == &pci); return 7; }
static void mutex_lock(bool *lock) { assert(!*lock); *lock = true; }
static void mutex_unlock(bool *lock) { assert(*lock); *lock = false; }
static void nv_rs_uvm_lock_acquire(void) { mutex_lock(&nv_rs_uvm_lock); }
static struct device *nv_rs_pci_device(struct nv_rs_pci *lease) { return &lease->dev; }
static void nv_rs_rmapi_allocs_unmap_dev(struct device *dev)
{
    assert(drained && dev->rmapi_dma);
    dev->rmapi_dma = false;
}
static void nv_rs_uvm_retire_gpu_page_trees(struct device *dev)
{
    assert(nv_rs_uvm_lock && drained && dev->tree_backing && dev->cpu_dma);
    dev->tree_backing = false;
}
static void nv_rs_uvm_unmap_gpu_dev(struct device *dev)
{
    assert(nv_rs_uvm_lock && drained && !dev->tree_backing && dev->cpu_dma);
    dev->cpu_dma = false;
}
void nv_rs_uvm_retire_pci_dma(struct device *dev);
void nv_rs_rmapi_retire_pci_dma(struct nv_rs_pci *lease);

static bool nv_rs_gpu_pm_retry_dma_leases(unsigned gpu)
{
    assert(gpu == 7);
    if (!drained)
        return false;
    nv_rs_rmapi_retire_pci_dma(&pci);
    return true;
}

static void schedule_retry(void *item) { assert(item == &owner); retries++; timer_pending = true; }
static void nv_rs_gpu_release_driver(void *gpu) { assert(gpu && pending_owners == 1); pending_owners--; released++; }
static void nv_rs_gpu_retry_cleanup(void *gpu) { assert(gpu && !"unexpected cleanup"); }

static void schedule_delayed_work(struct delayed_work *work, unsigned delay)
{
    assert(work);
    timer_pending = true;
    callback_delay = delay;
}

static void cancel_delayed_work_sync(struct delayed_work *work) { assert(work); timer_pending = false; }
"""

CHECKS = r"""
static void run_timer(void)
{
    assert(timer_pending);
    timer_pending = false;
    retry_worker(&owner.retry.work);
}

int main(void)
{
    pci.dev = (struct device){ true, true, true };
    owner = (struct nv_rs_gpu_owner){ .pci = &pci, .gpu = &owner, .retiring_dma = true };
    pending_owners = 1;
    retry_worker(&owner.retry.work);
    assert(retries == 1 && released == 0 && timer_pending);
    run_timer();
    assert(retries == 2 && released == 0 && timer_pending && owner.retiring_dma);
    assert(pci.dev.tree_backing && pci.dev.cpu_dma && pci.dev.rmapi_dma);
    drained = true;
    run_timer();
    nv_rs_gpu_owner_queue_destroy();
    assert(!cleanup_queue && !timer_pending && pending_owners == 0 && released == 1);
    assert(!pci.dev.tree_backing && !pci.dev.cpu_dma && !pci.dev.rmapi_dma);

    nv_rs_uvm_queue_backing_reclaim(false);
    assert(timer_pending && callback_delay == 0);
    timer_pending = false;
    nv_rs_uvm_queue_backing_reclaim(true);
    assert(timer_pending && callback_delay > 0);
    nv_rs_rmapi_stop_backing_reclaim();
    assert(!timer_pending);
    nv_rs_uvm_queue_backing_reclaim(true);
    nv_rs_uvm_queue_backing_reclaim(false);
    assert(!timer_pending);
}
"""


# The retry of the RM events waits for the RM API node's lock itself, so that no IRQ thread has to.
EVENTS_FIXTURE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>

typedef unsigned int u32;
typedef unsigned long long u64;
struct work_struct { int unused; };
struct delayed_work { struct work_struct work; };
struct nv_rs_pending_modeset { u32 gpu_id; };
#define NV_RS_RMAPI_MAX_GPUS 2
#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define DECLARE_DELAYED_WORK(name, fn) struct delayed_work name
#define msecs_to_jiffies(ms) (ms)
#define READ_ONCE(x) (x)

struct workqueue_struct { int unused; } events_wq;
static struct workqueue_struct *nv_rs_rmapi_events_wq;
static int nv_rs_rmapi_lock, state;
static void *nv_rs_rmapi_state = &state;
static bool held, queued;
static unsigned busy, sleeps, waits, posts, delay;

static bool mutex_trylock(int *lock)
{
    (void)lock;
    assert(!held);
    if (busy) {
        busy--;
        return false;
    }
    return held = true;
}
static void mutex_unlock(int *lock) { (void)lock; assert(held); held = false; }
static void nv_rs_rmapi_lock_acquire(void) { assert(!held); held = true; waits++; }
static void nv_rs_rmapi_os_sleep_us(u32 us) { assert(us >= 50 && us <= 100 && !held); sleeps++; }
static void queue_delayed_work(struct workqueue_struct *wq, struct delayed_work *work, unsigned ms)
{
    assert(wq == &events_wq && work);
    queued = true;
    delay = ms;
}
static void mod_delayed_work(struct workqueue_struct *wq, struct delayed_work *work, unsigned ms) { queue_delayed_work(wq, work, ms); }
u32 nv_rs_gpu_events_retry(void *node, struct nv_rs_pending_modeset *out, u32 cap)
{
    assert(held && node && out && cap == NV_RS_RMAPI_MAX_GPUS);
    posts++;
    return 0;
}
void nv_rs_gpu_events_dispatch_modeset(const struct nv_rs_pending_modeset *items, u32 count) { (void)items; (void)count; assert(0); }
void nv_rs_gpu_dispatch_pending_kcbs(void) { assert(!held); }
void nv_rs_rmapi_engine_events_later(void);
"""

EVENTS_CHECKS = r"""
static void run(unsigned lock_is_busy)
{
    busy = lock_is_busy;
    sleeps = waits = posts = 0;
    queued = false;
    nv_rs_rmapi_events_retry_fn(&nv_rs_rmapi_events_retry.work);
    assert(!held && posts == 1 && !queued);
}

int main(void)
{
    nv_rs_rmapi_engine_events_now(); /* no node yet, or no longer */
    nv_rs_rmapi_engine_events_later();
    assert(!queued);
    nv_rs_rmapi_events_wq = &events_wq;
    nv_rs_rmapi_engine_events_now();
    assert(queued && delay == 0);
    run(0);
    assert(sleeps == 0 && waits == 0);
    run(10); /* a short call: it is not made slower by a waiter */
    assert(sleeps == 10 && waits == 0);
    run(1000000); /* the lock is never free when the work looks: it gets its turn all the same */
    assert(sleeps <= 40 && waits == 1);
}
"""


# The table from which the hard interrupt posts the events of the engines, while some call changes it.
NONSTALL_FIXTURE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>

typedef unsigned int u32;
typedef unsigned long long u64;
#define NV_RS_RMAPI_MAX_GPUS 2
#define DEFINE_SPINLOCK(name) int name
#define spin_lock_irqsave(lock, flags) ((void)(flags = 0), assert(!*(lock)), *(lock) = 1)
#define spin_unlock_irqrestore(lock, flags) ((void)flags, assert(*(lock)), *(lock) = 0)
#define rcu_read_lock() ((void)0)
#define rcu_read_unlock() ((void)0)
#define unlikely(x) (x)
static unsigned posts[8];
static void nv_rs_rmapi_file_post(u64 owner) { posts[owner]++; }
"""

NONSTALL_CHECKS = r"""
enum { GPU = 7, GR = 1, CE = 2, A = 1, B = 2, C = 3 };

static void sync(u32 n, bool has_async, bool overflow)
{
    static const struct nv_rs_fast_nonstall_entry entries[] = {{GPU, GR, A}, {GPU, GR | CE, B}, {GPU, GR, C}};

    nv_rs_rmapi_nonstall_fast_sync(entries, n, NULL, 0, has_async, overflow);
}

int main(void)
{
    /* before the first table nothing can be posted: the thread has to */
    assert(nv_rs_rmapi_fast_post_nonstall(GPU, GR) == GR && !posts[A]);
    assert(nv_rs_rmapi_nonstall_fast_take_unposted(GPU, GR) == GR);
    sync(2, false, false);
    assert(nv_rs_rmapi_fast_post_nonstall(GPU, GR) == 0 && posts[A] == 1 && posts[B] == 1);

    /* another program allocates: the files are posted as before, nothing is owed, and the thread runs as well */
    nv_rs_rmapi_nonstall_fast_invalidate(false);
    assert(nv_rs_rmapi_fast_post_nonstall(GPU, GR) == GR && posts[A] == 2 && posts[B] == 2);
    assert(nv_rs_rmapi_nonstall_fast_take_unposted(GPU, GR | CE) == 0);
    /* a file closes meanwhile: it is out before it is freed, the other one stays */
    nv_rs_rmapi_fast_nonstall_purge_owner(A);
    assert(nv_rs_rmapi_fast_post_nonstall(GPU, GR) == GR && posts[A] == 2 && posts[B] == 3);
    /* the call ends: its new event is in, and the thread is needed only if a waiter is there */
    sync(3, false, false);
    assert(nv_rs_rmapi_fast_post_nonstall(GPU, GR) == 0 && posts[C] == 1);
    sync(3, true, false);
    assert(nv_rs_rmapi_fast_post_nonstall(GPU, GR) == GR && posts[C] == 2);

    /* too many files: the thread posts, also for what came during a change */
    sync(0, false, true);
    nv_rs_rmapi_nonstall_fast_invalidate(false);
    assert(nv_rs_rmapi_fast_post_nonstall(GPU, CE) == CE && posts[B] == 5);
    sync(3, false, false);
    assert(nv_rs_rmapi_nonstall_fast_take_unposted(GPU, GR | CE) == CE);

    /* the node goes: off, and it stays off */
    nv_rs_rmapi_nonstall_fast_invalidate(true);
    nv_rs_rmapi_nonstall_fast_invalidate(false);
    assert(nv_rs_rmapi_fast_post_nonstall(GPU, GR) == GR && posts[C] == 2);
    nv_rs_rmapi_fast_nonstall_reset();
    assert(nv_rs_rmapi_nonstall_fast_take_unposted(GPU, GR) == 0);
}
"""


def run_c(name, text):
    out = ROOT / "target/pci-bridge"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory(dir=out) as work:
        src = Path(tmp) / f"{name}.c"
        binary = Path(work) / name
        src.write_text(text)
        subprocess.run(
            [os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Wno-unused-parameter", "-Werror", src, "-o", binary],
            check=True,
        )
        subprocess.run([binary], check=True, timeout=5)


if __name__ == "__main__":
    rmapi = (ROOT / "kernel-open/nvidia/rmapi_node.c").read_text()
    reclaim = re.search(r"static DECLARE_DELAYED_WORK\(nv_rs_uvm_backing_reclaim_work,.*?\n#endif", rmapi, re.S)
    run_c("rmapi-workqueues", "\n".join((
        FIXTURE,
        function("uvm_node.c", "nv_rs_uvm_retire_pci_dma"),
        function("rmapi_node.c", "nv_rs_rmapi_retire_pci_dma"),
        function("gpu_owner.c", "retry_worker"),
        function("gpu_owner.c", "nv_rs_gpu_owner_queue_destroy"),
        reclaim.group().removesuffix("\n#endif"),
        function("rmapi_node.c", "nv_rs_rmapi_stop_backing_reclaim"),
        CHECKS,
    )))
    events = re.search(r"static DECLARE_DELAYED_WORK\(nv_rs_rmapi_events_retry,.*?void nv_rs_rmapi_engine_events_now\(void\)\n\{.*?\n\}", rmapi, re.S)
    run_c("rmapi-events-retry", "\n".join((
        EVENTS_FIXTURE,
        "static void nv_rs_rmapi_events_retry_fn(struct work_struct *work);",
        events.group(),
        EVENTS_CHECKS,
    )))
    nonstall = re.search(r"#define NV_RS_FAST_NONSTALL_MAX .*?\nu32 nv_rs_rmapi_nonstall_fast_take_unposted\(u32 gpu_id, u32 mask\)\n\{.*?\n\}", rmapi, re.S)
    run_c("rmapi-fast-nonstall", "\n".join((NONSTALL_FIXTURE, nonstall.group(), NONSTALL_CHECKS)))
    print("DMA recovery, unconfirmed final drain, reclaim shutdown, the retry of RM events and their post from the hard interrupt passed")
