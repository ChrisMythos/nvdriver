"""Compiled-C regression tests for nvidia_rs_drm SEMSURF/PRIME fence & wait refcount lifetimes."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


DRM_SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-drm/nvidia_rs_drm.c"


def extract_function(source: str, signature_prefix: str) -> str:
    """Extract a complete C function definition starting with signature_prefix."""
    pos = 0
    while True:
        start = source.index(signature_prefix, pos)
        open_paren = source.index("(", start)
        depth = 0
        close_paren = -1
        for i in range(open_paren, len(source)):
            ch = source[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close_paren = i
                    break
        if close_paren < 0:
            raise ValueError(f"Unmatched '(' in {signature_prefix}")
        after = source[close_paren + 1 :].lstrip()
        if after.startswith("{"):
            end = source.index("\n}\n", close_paren) + 3
            return source[start:end]
        pos = close_paren + 1


def cc_cmd() -> str:
    return os.environ.get("CC", "cc")


class TestDrmSemsurfRefcount(unittest.TestCase):
    def test_drm_semsurf_wait_cb_fifo_and_atomic_safety(self) -> None:
        source = DRM_SOURCE.read_text(encoding="utf-8")
        funcs = "\n".join(
            [
                extract_function(source, "static void nv_rs_semsurf_put_wcb("),
                extract_function(source, "static void nv_rs_semsurf_drop_wait_list("),
                extract_function(source, "static void nv_rs_semsurf_drop_queued("),
                extract_function(source, "static int nv_rs_semsurf_signal_retry("),
                extract_function(source, "static void nv_rs_semsurf_drain_pending("),
                extract_function(source, "static void nv_rs_semsurf_wait_cb_work("),
                extract_function(source, "static void nv_rs_semsurf_wait_cb_fn("),
            ]
        )
        harness = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t u64;
typedef int atomic_t;
typedef int spinlock_t;
typedef struct { int refs; } refcount_t;
struct mutex { int dummy; };

#define THIS_MODULE ((void *)0x1)
#define pr_err_ratelimited(...) ((void)0)
#define usleep_range(lo, hi) ((void)(lo), (void)(hi))
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define READ_ONCE(x) (x)
#define lockdep_assert_held(m) ((void)(m))
#define mutex_lock(m) ((void)(m))
#define mutex_unlock(m) ((void)(m))
#define spin_lock_irqsave(l, f) do { (void)(l); (f) = 0; } while (0)
#define spin_unlock_irqrestore(l, f) do { (void)(l); (void)(f); } while (0)
#define atomic_cmpxchg(p, old, nv) ({ int _cur = *(p); if (_cur == (old)) *(p) = (nv); _cur; })
#define atomic_read(p) (*(p))

static inline void refcount_set(refcount_t *r, int n) { r->refs = n; }
static inline void refcount_inc(refcount_t *r) { assert(r->refs > 0); r->refs++; }
static inline void refcount_dec(refcount_t *r) { assert(r->refs > 1); r->refs--; }
static inline bool refcount_dec_and_test(refcount_t *r) {
    assert(r->refs > 0);
    return --r->refs == 0;
}

struct list_head { struct list_head *next, *prev; };
#define LIST_HEAD_INIT(name) { &(name), &(name) }
#define LIST_HEAD(name) struct list_head name = LIST_HEAD_INIT(name)
static inline void INIT_LIST_HEAD(struct list_head *h) { h->next = h; h->prev = h; }
static inline bool list_empty(const struct list_head *h) { return h->next == h; }
static inline void list_add_tail(struct list_head *n, struct list_head *h) {
    n->prev = h->prev; n->next = h; h->prev->next = n; h->prev = n;
}
static inline void list_del_init(struct list_head *e) {
    e->prev->next = e->next; e->next->prev = e->prev; INIT_LIST_HEAD(e);
}
static inline void list_splice_init(struct list_head *list, struct list_head *head) {
    if (!list_empty(list)) {
        struct list_head *first = list->next;
        struct list_head *last = list->prev;
        struct list_head *at = head->next;
        first->prev = head;
        head->next = first;
        last->next = at;
        at->prev = last;
        INIT_LIST_HEAD(list);
    }
}
#define list_first_entry(h, type, member) container_of((h)->next, type, member)
#define list_entry(ptr, type, member) container_of(ptr, type, member)
#define list_for_each_entry_safe(pos, n, head, member) \
    for (pos = list_entry((head)->next, typeof(*pos), member), \
         n = list_entry(pos->member.next, typeof(*pos), member); \
         &pos->member != (head); \
         pos = n, n = list_entry(n->member.next, typeof(*n), member))

struct dma_fence { int refs; };
struct dma_fence_cb { int dummy; };
struct work_struct { int dummy; };
struct workqueue_struct { int dummy; };
struct nv_rs_kms_semsurf { int id; };
struct drm_gem_object { int refs; };

struct nv_rs_gem_object {
    struct drm_gem_object base;
    struct nv_rs_kms_semsurf *semsurf;
    spinlock_t fence_signal_lock;
    struct list_head fence_signal_list;
    struct mutex fence_signal_mutex;
    atomic_t fence_signal_err;
    bool fence_ctx_closing;
};

struct nv_rs_semsurf_wait_cb {
    struct dma_fence_cb cb;
    struct list_head node;
    struct list_head pending_link;
    struct work_struct signal_work;
    struct dma_fence *in_fence;
    refcount_t refs;
    struct nv_rs_kms_semsurf *semsurf;
    struct nv_rs_gem_object *ctx_gem;
    u64 index;
    u64 post_wait_value;
    bool fired;
};

static spinlock_t nv_rs_pending_waits_lock;
static struct workqueue_struct dummy_wq;
static struct workqueue_struct *nv_rs_fence_wq = &dummy_wq;
static bool nv_rs_drm_exiting = false;
static bool in_atomic_ctx = false;
static bool mock_queue_fail = false;
static struct work_struct *queued_wq_work = NULL;
static struct work_struct *scheduled_sys_work = NULL;
static int mod_refs = 0;
static int live_allocs = 0;
static int mock_signal_calls = 0;
static int mock_eagain_budget = 0;
static int mock_signal_rc = 0;
static u64 signaled_log[8];
static int signaled_log_n = 0;

static void module_put(void *m) {
    (void)m;
    assert(!in_atomic_ctx);
    assert(mod_refs > 0);
    mod_refs--;
}
static void drm_gem_object_put(struct drm_gem_object *obj) {
    assert(!in_atomic_ctx);
    assert(obj->refs > 0);
    obj->refs--;
}
static void dma_fence_put(struct dma_fence *f) {
    assert(!in_atomic_ctx);
    assert(f && f->refs > 0);
    f->refs--;
}
static void kfree(void *p) {
    assert(!in_atomic_ctx);
    assert(live_allocs > 0);
    live_allocs--;
    free(p);
}
static bool queue_work(struct workqueue_struct *wq, struct work_struct *w) {
    assert(wq == &dummy_wq);
    if (mock_queue_fail) return false;
    queued_wq_work = w;
    return true;
}
static bool schedule_work(struct work_struct *w) {
    if (mock_queue_fail) return false;
    scheduled_sys_work = w;
    return true;
}

static int mock_semsurf_signal(struct nv_rs_kms_semsurf *ss, u64 idx, u64 val) {
    (void)ss; (void)idx;
    assert(!in_atomic_ctx);
    mock_signal_calls++;
    if (mock_eagain_budget > 0) {
        mock_eagain_budget--;
        return -EAGAIN;
    }
    if (mock_signal_rc != 0)
        return mock_signal_rc;
    assert(signaled_log_n < 8);
    signaled_log[signaled_log_n++] = val;
    return 0;
}

static struct {
    int (*semsurf_signal)(struct nv_rs_kms_semsurf *, u64, u64);
} nv_kms = { .semsurf_signal = mock_semsurf_signal };
"""
        cases = r"""
static struct nv_rs_semsurf_wait_cb *alloc_wcb(struct nv_rs_gem_object *gem,
                                               struct nv_rs_kms_semsurf *ss,
                                               struct dma_fence *fence,
                                               u64 val) {
    struct nv_rs_semsurf_wait_cb *wcb = calloc(1, sizeof(*wcb));
    assert(wcb);
    live_allocs++;
    INIT_LIST_HEAD(&wcb->node);
    INIT_LIST_HEAD(&wcb->pending_link);
    refcount_set(&wcb->refs, 1);
    wcb->in_fence = fence;
    fence->refs++;
    wcb->semsurf = ss;
    wcb->ctx_gem = gem;
    wcb->index = 3;
    wcb->post_wait_value = val;
    gem->base.refs++;
    mod_refs++;
    return wcb;
}

int main(void) {
    struct nv_rs_kms_semsurf ss = { .id = 7 };
    struct nv_rs_gem_object gem;
    struct dma_fence fence = { .refs = 0 };
    struct nv_rs_semsurf_wait_cb *wcb;

    memset(&gem, 0, sizeof(gem));
    gem.base.refs = 1;
    gem.semsurf = &ss;
    INIT_LIST_HEAD(&gem.fence_signal_list);

    /* 1. Atomic dma_fence_cb enqueues & schedules signal_work without signaling in atomic ctx. */
    wcb = alloc_wcb(&gem, &ss, &fence, 99);
    in_atomic_ctx = true;
    nv_rs_semsurf_wait_cb_fn(&fence, &wcb->cb);
    in_atomic_ctx = false;
    assert(wcb->fired && queued_wq_work == &wcb->signal_work);
    assert(mock_signal_calls == 0 && gem.base.refs == 2 && mod_refs == 1 && fence.refs == 1);

    /* 2. Transient -EAGAIN retries in worker and succeeds; all refs drop cleanly. */
    mock_eagain_budget = 2;
    nv_rs_semsurf_wait_cb_work(queued_wq_work);
    assert(mock_signal_calls == 3 && signaled_log_n == 1 && signaled_log[0] == 99);
    assert(list_empty(&gem.fence_signal_list));
    assert(gem.base.refs == 1 && mod_refs == 0 && fence.refs == 0 && live_allocs == 0);

    /* 3. Strict FIFO ordering: queued callback (val=5) drains BEFORE inline wait (val=1). */
    signaled_log_n = 0;
    queued_wq_work = NULL;
    wcb = alloc_wcb(&gem, &ss, &fence, 5);
    in_atomic_ctx = true;
    nv_rs_semsurf_wait_cb_fn(&fence, &wcb->cb);
    in_atomic_ctx = false;
    assert(queued_wq_work == &wcb->signal_work);
    /* Inline -ENOENT path drains pending first, then signals val=1. */
    nv_rs_semsurf_drain_pending(&gem);
    assert(nv_rs_semsurf_signal_retry(&gem, &ss, 3, 1) == 0);
    assert(signaled_log_n == 2 && signaled_log[0] == 5 && signaled_log[1] == 1);
    /* Deferred worker runs later on empty list and drops its worker ref cleanly. */
    nv_rs_semsurf_wait_cb_work(queued_wq_work);
    assert(gem.base.refs == 1 && mod_refs == 0 && fence.refs == 0 && live_allocs == 0);

    /* 4. Fallback to schedule_work when nv_rs_fence_wq == NULL, plus error propagation. */
    nv_rs_fence_wq = NULL;
    scheduled_sys_work = NULL;
    wcb = alloc_wcb(&gem, &ss, &fence, 123);
    in_atomic_ctx = true;
    nv_rs_semsurf_wait_cb_fn(&fence, &wcb->cb);
    in_atomic_ctx = false;
    assert(scheduled_sys_work == &wcb->signal_work);
    mock_signal_rc = -ERANGE;
    nv_rs_semsurf_wait_cb_work(scheduled_sys_work);
    mock_signal_rc = 0;
    assert(atomic_read(&gem.fence_signal_err) == -ERANGE);
    assert(gem.base.refs == 1 && mod_refs == 0 && fence.refs == 0 && live_allocs == 0);
    nv_rs_fence_wq = &dummy_wq;

    /* 5. Rejected queue_work leaves wcb on fence_signal_list without freeing in atomic ctx,
     *    and nv_rs_semsurf_drop_queued cleans it up safely in process context! */
    wcb = alloc_wcb(&gem, &ss, &fence, 201);
    mock_queue_fail = true;
    in_atomic_ctx = true;
    nv_rs_semsurf_wait_cb_fn(&fence, &wcb->cb);
    in_atomic_ctx = false;
    mock_queue_fail = false;
    assert(!list_empty(&gem.fence_signal_list) && wcb->refs.refs == 1);
    assert(gem.base.refs == 2 && mod_refs == 1 && fence.refs == 1 && live_allocs == 1);
    nv_rs_semsurf_drop_queued(&gem);
    assert(list_empty(&gem.fence_signal_list));
    assert(gem.base.refs == 1 && mod_refs == 0 && fence.refs == 0 && live_allocs == 0);

    /* 6. fence_ctx_closing stops -EAGAIN retry loop after 1 attempt (no 20-retry spin). */
    gem.fence_ctx_closing = true;
    mock_signal_calls = 0;
    mock_eagain_budget = 20;
    assert(nv_rs_semsurf_signal_retry(&gem, &ss, 3, 77) == -EAGAIN);
    assert(mock_signal_calls == 1);
    mock_eagain_budget = 0;
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "drm_semsurf_wait_cb_fifo_test"
            subprocess.run(
                [cc_cmd(), "-std=gnu11", "-Wall", "-Werror", "-x", "c", "-", "-o", str(exe)],
                input="\n".join([harness, funcs, cases]),
                text=True,
                check=True,
            )
            subprocess.run([str(exe)], check=True)

    def test_drm_module_refcount_zero_on_orphan_wait_and_fence_teardown_races(self) -> None:
        source = DRM_SOURCE.read_text(encoding="utf-8")
        funcs = "\n".join(
            [
                "static bool nv_rs_cancel_active_fences(struct nv_rs_gem_object *match_ctx);",
                "static bool nv_rs_cancel_pending_waits(struct nv_rs_gem_object *match_ctx);",
                "static void nv_rs_semsurf_drop_queued(struct nv_rs_gem_object *ctx_gem);",
                extract_function(source, "static void nv_rs_gem_close_object("),
                extract_function(source, "static void nv_rs_fence_release_work("),
                extract_function(source, "static void nv_rs_fence_release("),
                extract_function(source, "static void nv_rs_semsurf_waiter_fired("),
                extract_function(source, "static void nv_rs_semsurf_timeout_work("),
                extract_function(source, "static bool nv_rs_cancel_active_fences("),
                extract_function(source, "static bool nv_rs_prime_fence_read_sem("),
                extract_function(source, "static void nv_rs_prime_poll_work("),
                extract_function(source, "static struct dma_fence *nv_rs_create_prime_fence("),
                extract_function(source, "static struct dma_fence *nv_rs_create_semsurf_fence("),
                extract_function(source, "static void nv_rs_semsurf_put_wcb("),
                extract_function(source, "static bool nv_rs_cancel_pending_waits("),
                extract_function(source, "static void nv_rs_semsurf_drop_wait_list("),
                extract_function(source, "static void nv_rs_semsurf_drop_queued("),
                extract_function(source, "static int nv_rs_semsurf_signal_retry("),
                extract_function(source, "static void nv_rs_semsurf_drain_pending("),
                extract_function(source, "static void nv_rs_semsurf_wait_cb_work("),
                extract_function(source, "static void nv_rs_semsurf_wait_cb_fn("),
                extract_function(source, "static int nv_rs_ioctl_semsurf_fence_wait("),
            ]
        )
        harness = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t  u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t  s32;
typedef int atomic_t;
typedef long long atomic64_t;
typedef int spinlock_t;
typedef struct { int refs; } refcount_t;
struct mutex { int dummy; };

#define THIS_MODULE ((void *)0x1)
#define GFP_KERNEL 0
#define NV_RS_SEMSURF_FENCE_MAX_TIMEOUT_MS 5000U
#define ERR_PTR(e) ((void *)(intptr_t)(e))
#define IS_ERR(p) ((uintptr_t)(p) >= (uintptr_t)-4095L)
#define PTR_ERR(p) ((int)(intptr_t)(p))
#define msecs_to_jiffies(ms) ((unsigned long)(ms))
#define time_after_eq(a, b) ((long)((a) - (b)) >= 0)
#define pr_err_ratelimited(...) ((void)0)
#define usleep_range(lo, hi) ((void)(lo), (void)(hi))
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define READ_ONCE(x) (x)
#define __iomem
#define __force
#define readl(p) (*(const volatile u32 *)(p))
#define spin_lock_init(l) do { *(l) = 0; } while (0)
#define spin_lock_irqsave(l, f) do { (void)(l); (f) = 0; } while (0)
#define spin_unlock_irqrestore(l, f) do { (void)(l); (void)(f); } while (0)
#define lockdep_assert_held(m) ((void)(m))
#define mutex_lock(m) ((void)(m))
#define mutex_unlock(m) ((void)(m))
#define atomic_read(p) (*(p))
#define atomic_xchg(p, nv) ({ int _old = *(p); *(p) = (nv); _old; })
#define atomic_cmpxchg(p, old, nv) ({ int _cur = *(p); if (_cur == (old)) *(p) = (nv); _cur; })
#define atomic64_inc_return(p) (++(*(p)))

static inline void refcount_set(refcount_t *r, int n) { r->refs = n; }
static inline void refcount_inc(refcount_t *r) { assert(r->refs > 0); r->refs++; }
static inline void refcount_dec(refcount_t *r) { assert(r->refs > 1); r->refs--; }
static inline bool refcount_dec_and_test(refcount_t *r) {
    assert(r->refs > 0);
    return --r->refs == 0;
}

struct list_head { struct list_head *next, *prev; };
#define LIST_HEAD_INIT(name) { &(name), &(name) }
#define LIST_HEAD(name) struct list_head name = LIST_HEAD_INIT(name)
static inline void INIT_LIST_HEAD(struct list_head *h) { h->next = h; h->prev = h; }
static inline bool list_empty(const struct list_head *h) { return h->next == h; }
static inline void list_add_tail(struct list_head *n, struct list_head *h) {
    n->prev = h->prev; n->next = h; h->prev->next = n; h->prev = n;
}
static inline void list_del_init(struct list_head *e) {
    e->prev->next = e->next; e->next->prev = e->prev; INIT_LIST_HEAD(e);
}
static inline void list_splice_init(struct list_head *list, struct list_head *head) {
    if (!list_empty(list)) {
        struct list_head *first = list->next;
        struct list_head *last = list->prev;
        struct list_head *at = head->next;
        first->prev = head;
        head->next = first;
        last->next = at;
        at->prev = last;
        INIT_LIST_HEAD(list);
    }
}
#define list_first_entry(h, type, member) container_of((h)->next, type, member)
#define list_entry(ptr, type, member) container_of(ptr, type, member)
#define list_for_each_entry_safe(pos, n, head, member) \
    for (pos = list_entry((head)->next, typeof(*pos), member), \
         n = list_entry(pos->member.next, typeof(*pos), member); \
         &pos->member != (head); \
         pos = n, n = list_entry(n->member.next, typeof(*n), member))

enum nv_rs_gem_kind {
    NV_RS_GEM_NVKMS = 0,
    NV_RS_GEM_DMABUF = 1,
    NV_RS_GEM_USERMEMORY = 2,
    NV_RS_GEM_FENCE_CTX = 3,
    NV_RS_GEM_PRIME_FENCE_CTX = 4,
};

struct dma_fence;
struct dma_fence_cb;
typedef void (*dma_fence_func_t)(struct dma_fence *fence, struct dma_fence_cb *cb);
struct dma_fence_ops {
    void (*release)(struct dma_fence *fence);
};
struct dma_fence_cb {
    struct list_head node;
    dma_fence_func_t func;
};
struct dma_fence {
    const struct dma_fence_ops *ops;
    spinlock_t *lock;
    struct list_head cb_list;
    int refs;
    int error;
    bool signaled;
};

struct work_struct;
typedef void (*work_func_t)(struct work_struct *work);
struct work_struct {
    work_func_t func;
    bool queued;
};
struct delayed_work {
    struct work_struct work;
    bool pending;
};
struct workqueue_struct { int dummy; };

struct drm_device { void *dev_private; };
struct drm_file { int unused; };
struct nv_rs_kms_memory {
    void *kmap_addr;
    size_t size;
    bool is_vidmem;
    u64 bar1_cookie;
    struct mutex bar1_lock;
    bool bar1_revoked;
};
struct nv_rs_kms_semsurf { int id; };
struct nv_rs_kms_semsurf_waiter { int id; };
struct drm_gem_object {
    int refs;
    u32 handle_count;
};
struct nv_rs_gem_object {
    struct drm_gem_object base;
    enum nv_rs_gem_kind kind;
    struct nv_rs_kms_memory *kms_mem;
    void __iomem *prime_bar1_io;
    struct nv_rs_kms_semsurf *semsurf;
    u64 fence_ctx_id;
    u64 fence_sem_index;
    atomic64_t fence_seqno;
    spinlock_t fence_signal_lock;
    struct list_head fence_signal_list;
    struct mutex fence_signal_mutex;
    atomic_t fence_signal_err;
    bool fence_ctx_closing;
};
struct nv_rs_semsurf_fence {
    struct dma_fence base;
    spinlock_t lock;
    struct list_head active_link;
    struct nv_rs_gem_object *ctx_gem;
    struct nv_rs_kms_semsurf *semsurf;
    struct nv_rs_kms_semsurf_waiter *waiter;
    struct delayed_work timeout_work;
    struct work_struct release_work;
    u32 prime_thresh;
    unsigned long prime_deadline;
    bool done;
    bool timeout_armed;
};
struct nv_rs_semsurf_wait_cb {
    struct dma_fence_cb cb;
    struct list_head node;
    struct list_head pending_link;
    struct work_struct signal_work;
    struct dma_fence *in_fence;
    refcount_t refs;
    struct nv_rs_kms_semsurf *semsurf;
    struct nv_rs_gem_object *ctx_gem;
    u64 index;
    u64 post_wait_value;
    bool fired;
};
struct drm_nvidia_semsurf_fence_wait_params {
    u32 fence_context_handle;
    s32 fd;
    u64 pre_wait_value;
    u64 post_wait_value;
};

static bool nv_rs_drm_exiting = false;
static unsigned long jiffies = 1000UL;
static struct workqueue_struct dummy_wq;
static struct workqueue_struct *nv_rs_fence_wq = &dummy_wq;
static spinlock_t nv_rs_active_fences_lock;
static struct list_head nv_rs_active_fences = { &nv_rs_active_fences, &nv_rs_active_fences };
static spinlock_t nv_rs_pending_waits_lock;
static struct list_head nv_rs_pending_waits = { &nv_rs_pending_waits, &nv_rs_pending_waits };

static int g_mod_refs = 0;
static int g_mod_get_calls = 0;
static int g_mod_put_calls = 0;
static int g_live_allocs = 0;
static bool g_try_mod_fail = false;
static bool g_oom_fail = false;
static bool g_queue_w_fail = false;
static bool g_queue_dw_fail = false;
static int g_add_cb_mode = 0; /* 0=normal, 1=fire+drain immediately, 2=close ctx during add_cb, 3=return -EINVAL */
static bool g_fire_during_remove_cb = false;
static int g_reg_waiter_mode = 0; /* 0=pending, 1=already signaled, 2=error, 3=fire immediately, 4=close ctx during reg */
static struct nv_rs_kms_semsurf_waiter g_fake_waiter = { .id = 1 };
static bool g_waiter_live = false;
static int g_cancel_waiter_calls = 0;
static int g_signal_calls = 0;
static int g_signal_rc = 0;
static struct nv_rs_gem_object *g_lookup_gem = NULL;
static struct dma_fence *g_sync_fd_fence = NULL;
static struct work_struct *g_wq_items[64];
static int g_wq_count = 0;

static void nv_rs_fence_release(struct dma_fence *fence);
static const struct dma_fence_ops nv_rs_semsurf_fence_ops = {
    .release = nv_rs_fence_release,
};

static inline struct nv_rs_gem_object *to_nv_gem(struct drm_gem_object *o) {
    return (struct nv_rs_gem_object *)o;
}
static bool drm_dev_enter(struct drm_device *d, int *idx) { (void)d; *idx = 0; return true; }
static void drm_dev_exit(int idx) { (void)idx; }
static bool try_module_get(void *m) {
    (void)m;
    if (g_try_mod_fail) return false;
    g_mod_refs++;
    g_mod_get_calls++;
    return true;
}
static void module_put(void *m) {
    (void)m;
    assert(g_mod_refs > 0);
    g_mod_refs--;
    g_mod_put_calls++;
}
static void *kzalloc(size_t sz, int fl) {
    (void)fl;
    if (g_oom_fail) return NULL;
    void *p = calloc(1, sz);
    assert(p);
    g_live_allocs++;
    return p;
}
static void kfree(void *p) {
    if (!p) return;
    assert(g_live_allocs > 0);
    g_live_allocs--;
    free(p);
}
static void drm_gem_object_get(struct drm_gem_object *o) { o->refs++; }
static void drm_gem_object_put(struct drm_gem_object *o) { assert(o && o->refs > 0); o->refs--; }
static struct drm_gem_object *drm_gem_object_lookup(struct drm_file *fp, u32 h) {
    (void)fp; (void)h;
    if (!g_lookup_gem) return NULL;
    g_lookup_gem->base.refs++;
    return &g_lookup_gem->base;
}
static void INIT_WORK(struct work_struct *w, work_func_t fn) { w->func = fn; w->queued = false; }
static void INIT_DELAYED_WORK(struct delayed_work *dw, work_func_t fn) {
    dw->work.func = fn; dw->work.queued = false; dw->pending = false;
}
static bool queue_work(struct workqueue_struct *wq, struct work_struct *w) {
    (void)wq;
    if (g_queue_w_fail || w->queued) return false;
    w->queued = true;
    assert(g_wq_count < 64);
    g_wq_items[g_wq_count++] = w;
    return true;
}
static bool schedule_work(struct work_struct *w) { return queue_work(NULL, w); }
static bool queue_delayed_work(struct workqueue_struct *wq, struct delayed_work *dw, unsigned long d) {
    (void)wq; (void)d;
    if (g_queue_dw_fail || dw->pending) return false;
    dw->pending = true;
    return true;
}
static bool schedule_delayed_work(struct delayed_work *dw, unsigned long d) {
    return queue_delayed_work(NULL, dw, d);
}
static bool cancel_delayed_work(struct delayed_work *dw) {
    if (!dw->pending) return false;
    dw->pending = false;
    return true;
}
static bool cancel_delayed_work_sync(struct delayed_work *dw) {
    return cancel_delayed_work(dw);
}
static void flush_workqueue(struct workqueue_struct *wq) {
    (void)wq;
    while (g_wq_count > 0) {
        struct work_struct *w = g_wq_items[0];
        memmove(&g_wq_items[0], &g_wq_items[1], (size_t)(g_wq_count - 1) * sizeof(w));
        g_wq_count--;
        w->queued = false;
        w->func(w);
    }
}

static void dma_fence_init(struct dma_fence *f, const struct dma_fence_ops *ops,
                           spinlock_t *lock, u64 ctx, u64 seqno) {
    (void)ctx; (void)seqno;
    f->ops = ops;
    f->lock = lock;
    INIT_LIST_HEAD(&f->cb_list);
    f->refs = 1;
    f->error = 0;
    f->signaled = false;
}
static void dma_fence_get(struct dma_fence *f) { assert(f && f->refs > 0); f->refs++; }
static struct dma_fence *dma_fence_get_rcu(struct dma_fence *f) {
    if (!f || f->refs <= 0) return NULL;
    f->refs++;
    return f;
}
static void dma_fence_put(struct dma_fence *f) {
    assert(f && f->refs > 0);
    f->refs--;
    if (f->refs == 0 && f->ops && f->ops->release)
        f->ops->release(f);
}
static void dma_fence_free(struct dma_fence *f) { kfree(f); }
static void dma_fence_set_error(struct dma_fence *f, int err) { f->error = err; }
static void dma_fence_signal(struct dma_fence *f) {
    struct dma_fence_cb *cb, *tmp;
    if (f->signaled) return;
    f->signaled = true;
    list_for_each_entry_safe(cb, tmp, &f->cb_list, node) {
        list_del_init(&cb->node);
        cb->func(f, cb);
    }
}
static struct dma_fence *sync_file_get_fence(int fd) {
    (void)fd;
    if (!g_sync_fd_fence) return NULL;
    dma_fence_get(g_sync_fd_fence);
    return g_sync_fd_fence;
}
static int dma_fence_add_callback(struct dma_fence *f, struct dma_fence_cb *cb,
                                  dma_fence_func_t func) {
    if (g_add_cb_mode == 3) return -EINVAL;
    if (f->signaled) return -ENOENT;
    INIT_LIST_HEAD(&cb->node);
    cb->func = func;
    list_add_tail(&cb->node, &f->cb_list);
    if (g_add_cb_mode == 1) {
        /* Simulate immediate signal + full worker drain before ioctl resumes! */
        dma_fence_signal(f);
        flush_workqueue(nv_rs_fence_wq);
    } else if (g_add_cb_mode == 2) {
        /* Simulate concurrent close marking context closing while add_callback runs! */
        g_lookup_gem->fence_ctx_closing = true;
    }
    return 0;
}
static bool dma_fence_remove_callback(struct dma_fence *f, struct dma_fence_cb *cb) {
    if (g_fire_during_remove_cb && !f->signaled) {
        g_fire_during_remove_cb = false;
        dma_fence_signal(f);
        return false;
    }
    if (list_empty(&cb->node)) return false;
    list_del_init(&cb->node);
    return true;
}

static int mock_semsurf_register_waiter(struct nv_rs_kms_semsurf *ss, u64 idx, u64 wv,
                                        void (*cb)(void *), void *ctx,
                                        struct nv_rs_kms_semsurf_waiter **out_w) {
    (void)ss; (void)idx; (void)wv;
    *out_w = NULL;
    if (g_reg_waiter_mode == 1) return 1;
    if (g_reg_waiter_mode == 2) return -EAGAIN;
    if (g_reg_waiter_mode == 3) {
        /* Waiter fires synchronously BEFORE create arms timeout_work! */
        cb(ctx);
        return 0;
    }
    g_waiter_live = true;
    *out_w = &g_fake_waiter;
    if (g_reg_waiter_mode == 4)
        g_lookup_gem->fence_ctx_closing = true;
    return 0;
}
static bool mock_semsurf_cancel_waiter(struct nv_rs_kms_semsurf *ss,
                                       struct nv_rs_kms_semsurf_waiter *w) {
    (void)ss; (void)w;
    g_cancel_waiter_calls++;
    if (!g_waiter_live) return false;
    g_waiter_live = false;
    return true;
}
static int mock_semsurf_signal(struct nv_rs_kms_semsurf *ss, u64 idx, u64 val) {
    (void)ss; (void)idx; (void)val;
    g_signal_calls++;
    return g_signal_rc;
}
static struct {
    int (*semsurf_register_waiter)(struct nv_rs_kms_semsurf *, u64, u64,
                                   void (*)(void *), void *,
                                   struct nv_rs_kms_semsurf_waiter **);
    bool (*semsurf_cancel_waiter)(struct nv_rs_kms_semsurf *,
                                  struct nv_rs_kms_semsurf_waiter *);
    int (*semsurf_signal)(struct nv_rs_kms_semsurf *, u64, u64);
} nv_kms = {
    .semsurf_register_waiter = mock_semsurf_register_waiter,
    .semsurf_cancel_waiter = mock_semsurf_cancel_waiter,
    .semsurf_signal = mock_semsurf_signal,
};
"""
        cases = r"""
static void init_semsurf_ctx(struct nv_rs_gem_object *gem, struct nv_rs_kms_semsurf *ss) {
    memset(gem, 0, sizeof(*gem));
    gem->base.refs = 1;
    gem->base.handle_count = 1;
    gem->kind = NV_RS_GEM_FENCE_CTX;
    gem->semsurf = ss;
    gem->fence_ctx_id = 1;
    INIT_LIST_HEAD(&gem->fence_signal_list);
}

static void init_foreign_fence(struct dma_fence *f, bool signaled) {
    memset(f, 0, sizeof(*f));
    INIT_LIST_HEAD(&f->cb_list);
    f->refs = 1;
    f->signaled = signaled;
}

int main(void) {
    struct drm_device dev = { .dev_private = (void *)1 };
    struct drm_file fp = { 0 };
    struct nv_rs_kms_semsurf ss = { .id = 42 };
    struct nv_rs_gem_object gem, gem2;
    struct dma_fence foreign, foreign2;
    struct drm_nvidia_semsurf_fence_wait_params wp = {
        .fence_context_handle = 1, .fd = 7, .pre_wait_value = 1, .post_wait_value = 2,
    };

    /* 1. PRIMARY REFCOUNT LEAK REPRODUCER: orphaned unsignaled foreign in_fence in SEMSURF_FENCE_WAIT.
     * Caller drops sync_file immediately; driver MUST retain in_fence while armed and
     * cancel via dma_fence_remove_callback on nv_rs_gem_close_object -> mod_refs == 0! */
    init_semsurf_ctx(&gem, &ss);
    init_foreign_fence(&foreign, false);
    g_lookup_gem = &gem;
    g_sync_fd_fence = &foreign;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign); /* Userspace closes sync_file FD immediately. */
    assert(foreign.refs == 1); /* Driver retains in_fence ref while cb is armed! */
    assert(g_mod_refs == 1 && gem.base.refs == 2 && !list_empty(&nv_rs_pending_waits));

    nv_rs_gem_close_object(&gem.base, &fp); /* Client exits without foreign fence signaling. */
    assert(foreign.refs == 0);
    assert(list_empty(&foreign.cb_list) && list_empty(&nv_rs_pending_waits));
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 2. Fast-fire race: in_fence signals & signal_work drains BEFORE ioctl publishes wcb. */
    init_semsurf_ctx(&gem, &ss);
    init_foreign_fence(&foreign, false);
    g_add_cb_mode = 1;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    g_add_cb_mode = 0;
    dma_fence_put(&foreign);
    assert(foreign.refs == 0 && list_empty(&nv_rs_pending_waits));
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0 && g_signal_calls == 1);

    /* 3. Concurrent close race during dma_fence_add_callback in SEMSURF_FENCE_WAIT. */
    init_semsurf_ctx(&gem, &ss);
    init_foreign_fence(&foreign, false);
    g_add_cb_mode = 2;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    g_add_cb_mode = 0;
    dma_fence_put(&foreign);
    assert(foreign.refs == 0 && list_empty(&foreign.cb_list) && list_empty(&nv_rs_pending_waits));
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 4. Error & already-signaled paths of SEMSURF_FENCE_WAIT all balance mod_refs == 0. */
    init_semsurf_ctx(&gem, &ss);
    init_foreign_fence(&foreign, true); /* -ENOENT inline path */
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign);
    assert(foreign.refs == 0 && gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    init_foreign_fence(&foreign, false);
    g_add_cb_mode = 3; /* -EINVAL from dma_fence_add_callback */
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == -EINVAL);
    g_add_cb_mode = 0;
    dma_fence_put(&foreign);
    assert(foreign.refs == 0 && gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    init_foreign_fence(&foreign, false);
    g_oom_fail = true;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == -ENOMEM);
    g_oom_fail = false;
    dma_fence_put(&foreign);
    assert(foreign.refs == 0 && gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    init_foreign_fence(&foreign, false);
    g_try_mod_fail = true;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == -ENODEV);
    g_try_mod_fail = false;
    dma_fence_put(&foreign);
    assert(foreign.refs == 0 && gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 5. Concurrent signal right as nv_rs_cancel_pending_waits calls dma_fence_remove_callback. */
    init_semsurf_ctx(&gem, &ss);
    init_foreign_fence(&foreign, false);
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign);
    g_fire_during_remove_cb = true;
    nv_rs_gem_close_object(&gem.base, &fp);
    assert(foreign.refs == 0 && list_empty(&nv_rs_pending_waits));
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 6a. LEAK #2 REPRODUCER: nv_rs_prime_poll_work re-queue refused while cancel_delayed_work_sync
     * is canceling -> MUST fall back to nv_rs_semsurf_timeout_work and drop timeout_work ref! */
    u32 prime_sem[4] = { 0, 0, 0, 0 };
    struct nv_rs_kms_memory prime_mem = { .kmap_addr = prime_sem, .size = sizeof(prime_sem), .is_vidmem = false };
    struct nv_rs_gem_object pgem;
    memset(&pgem, 0, sizeof(pgem));
    pgem.base.refs = 1;
    pgem.base.handle_count = 1;
    pgem.kind = NV_RS_GEM_PRIME_FENCE_CTX;
    pgem.kms_mem = &prime_mem;
    pgem.fence_ctx_id = 2;
    struct dma_fence *pf = nv_rs_create_prime_fence(&pgem, 5U);
    assert(!IS_ERR(pf) && g_mod_refs == 1);
    struct nv_rs_semsurf_fence *pnf = container_of(pf, struct nv_rs_semsurf_fence, base);
    pnf->timeout_work.pending = false;
    g_queue_dw_fail = true;
    nv_rs_prime_poll_work(&pnf->timeout_work.work);
    g_queue_dw_fail = false;
    assert(pf->signaled && pf->error == -ETIMEDOUT);
    dma_fence_put(pf);
    flush_workqueue(nv_rs_fence_wq);
    assert(pgem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0 && list_empty(&nv_rs_active_fences));

    /* 6b. nv_rs_create_prime_fence on already-closing ctx or failed queue falls back cleanly. */
    pgem.fence_ctx_closing = true;
    pf = nv_rs_create_prime_fence(&pgem, 5U);
    assert(!IS_ERR(pf) && pf->signaled && pf->error == -ETIMEDOUT);
    dma_fence_put(pf);
    flush_workqueue(nv_rs_fence_wq);
    assert(pgem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0 && list_empty(&nv_rs_active_fences));
    pgem.fence_ctx_closing = false;

    /* 7a. LEAK #3a: waiter fires synchronously BEFORE timeout_work is armed -> no dangling timer! */
    init_semsurf_ctx(&gem, &ss);
    g_reg_waiter_mode = 3;
    struct dma_fence *sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    g_reg_waiter_mode = 0;
    assert(!IS_ERR(sf) && sf->signaled && g_mod_refs == 1);
    struct nv_rs_semsurf_fence *snf = container_of(sf, struct nv_rs_semsurf_fence, base);
    assert(!snf->timeout_work.pending && !snf->timeout_armed && list_empty(&nv_rs_active_fences));
    dma_fence_put(sf);
    flush_workqueue(nv_rs_fence_wq);
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 7b. LEAK #3b: concurrent close during semsurf_register_waiter cancels timeout & waiter! */
    init_semsurf_ctx(&gem, &ss);
    g_reg_waiter_mode = 4;
    sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    g_reg_waiter_mode = 0;
    assert(!IS_ERR(sf) && sf->signaled && sf->error == -ETIMEDOUT && !g_waiter_live);
    dma_fence_put(sf);
    flush_workqueue(nv_rs_fence_wq);
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 7c. Normal unsignaled semsurf fence canceled by nv_rs_gem_close_object -> mod_refs == 0! */
    init_semsurf_ctx(&gem, &ss);
    sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    assert(!IS_ERR(sf) && !sf->signaled && g_waiter_live && g_mod_refs == 1);
    dma_fence_put(sf); /* Caller already dropped its ref (e.g. sync_file closed). */
    nv_rs_gem_close_object(&gem.base, &fp);
    assert(!g_waiter_live && gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 7d. semsurf_register_waiter already-signaled (1), error (-EAGAIN), deferred err, and !queued. */
    init_semsurf_ctx(&gem, &ss);
    g_reg_waiter_mode = 1;
    sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    assert(!IS_ERR(sf) && sf->signaled);
    dma_fence_put(sf);
    flush_workqueue(nv_rs_fence_wq);
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    g_reg_waiter_mode = 2;
    sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    g_reg_waiter_mode = 0;
    assert(IS_ERR(sf) && PTR_ERR(sf) == -EAGAIN);
    flush_workqueue(nv_rs_fence_wq);
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    gem.fence_signal_err = -EIO;
    sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    assert(IS_ERR(sf) && PTR_ERR(sf) == -EIO && !g_waiter_live);
    flush_workqueue(nv_rs_fence_wq);
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    g_queue_dw_fail = true;
    sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    g_queue_dw_fail = false;
    assert(!IS_ERR(sf) && sf->signaled && sf->error == -ETIMEDOUT && !g_waiter_live);
    dma_fence_put(sf);
    flush_workqueue(nv_rs_fence_wq);
    assert(gem.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);

    /* 8. Stranded fence_signal_list on !queued in wait_cb_fn cleaned by nv_rs_gem_close_object! */
    init_semsurf_ctx(&gem, &ss);
    init_foreign_fence(&foreign, false);
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign);
    g_queue_w_fail = true;
    dma_fence_signal(&foreign); /* Enqueues wcb, queue_work fails -> stranded on fence_signal_list! */
    g_queue_w_fail = false;
    assert(!list_empty(&gem.fence_signal_list) && g_mod_refs == 1);
    nv_rs_gem_close_object(&gem.base, &fp); /* nv_rs_semsurf_drop_queued cleans up stranded wcb! */
    assert(list_empty(&gem.fence_signal_list) && foreign.refs == 0 && gem.base.refs == 1);
    assert(g_mod_refs == 0 && g_live_allocs == 0);

    /* 9. Module exit wildcard cancel (match_ctx == NULL) drains waits & fences across contexts. */
    init_semsurf_ctx(&gem, &ss);
    init_semsurf_ctx(&gem2, &ss);
    init_foreign_fence(&foreign, false);
    init_foreign_fence(&foreign2, false);
    g_lookup_gem = &gem;
    g_sync_fd_fence = &foreign;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign);
    g_lookup_gem = &gem2;
    g_sync_fd_fence = &foreign2;
    assert(nv_rs_ioctl_semsurf_fence_wait(&dev, &wp, &fp) == 0);
    dma_fence_put(&foreign2);
    sf = nv_rs_create_semsurf_fence(&gem, 10ULL, 5000U);
    assert(!IS_ERR(sf));
    dma_fence_put(sf);
    assert(g_mod_refs == 3);
    assert(nv_rs_cancel_pending_waits(NULL));
    assert(nv_rs_cancel_active_fences(NULL));
    flush_workqueue(nv_rs_fence_wq);
    assert(foreign.refs == 0 && foreign2.refs == 0 && !g_waiter_live);
    assert(gem.base.refs == 1 && gem2.base.refs == 1 && g_mod_refs == 0 && g_live_allocs == 0);
    assert(list_empty(&nv_rs_pending_waits) && list_empty(&nv_rs_active_fences));

    /* Final global invariant: exact conservation of module references across all paths. */
    assert(g_cancel_waiter_calls >= 5);
    assert(g_mod_get_calls > 0 && g_mod_get_calls == g_mod_put_calls && g_mod_refs == 0);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "drm_refleak_test"
            subprocess.run(
                [cc_cmd(), "-std=gnu11", "-Wall", "-Werror", "-x", "c", "-", "-o", str(exe)],
                input="\n".join([harness, funcs, cases]),
                text=True,
                check=True,
            )
            subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    unittest.main()
