"""Offline behavioral tests for the shared high-order WB/PAT page pool in rmapi_node.c.

Extracts the real high-order pool, reservation-credit accounting, trimming, and
rollback functions directly from `kernel-open/nvidia/rmapi_node.c`, compiles them
against an instrumented host harness mirroring `AllocLedger` invariants, and
verifies:
1. Mixed clean/dirty orders: unified largest-order-first selection between
   `nv_rs_ho_pool_can_reuse` and `nv_rs_ho_pool_pop_pages` (clean-order4 +
   dirty-order5 serves a 32-page request with zero shortfall; same-order tie
   prefers clean over dirty).
2. Concurrent scrub and claim transitions: background scrub taking a dirty
   chunk serializes with reservation credit and retires excess credit
   immediately, preventing `pool_credit > min(claims, avail)` violations and
   preventing double-debit on subsequent shortfall or post-scrub pop.
3. Cap reduction to zero with outstanding claims: unclaimed chunks trim
   immediately, claimed chunks are preserved with `cap_trim_pending = 1`, and
   releasing the claim triggers deferred trimming down to 0.
4. Deferred trimming after allocation rollback (`nv_rs_rmapi_unreserve_alloc_parts`).
5. Cross-pool `memory_max` enforcement & trim ordering (`order-0 WB -> WB_HO ->
   PAT`, preserving in-flight claims on pass 1 and draining cleanly without
   cross-pool double-debit on pass 2) plus cross-pool reuse isolation.
"""

from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "kernel-open/nvidia/rmapi_node.c"

HARNESS = r"""
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int64_t s64;
typedef unsigned int gfp_t;

#define PAGE_SHIFT 12U
#define PAGE_SIZE (1ULL << PAGE_SHIFT)
#define DEFAULT_SEEKS 2
#define GFP_KERNEL 0x01U
#define __GFP_NOWARN 0x02U
#define CONFIG_X86 1
#define NV_RS_HAVE_PAT_WC_POOL 1
#define KERNEL_VERSION(a, b, c) (((a) << 16) + ((b) << 8) + (c))
#define LINUX_VERSION_CODE KERNEL_VERSION(6, 12, 0)
#define NV_RS_SYSTEM_DFL_WQ ((void *)1)

#define READ_ONCE(x) (*(volatile typeof(x) *)&(x))
#define WRITE_ONCE(x, val) (*(volatile typeof(x) *)&(x) = (val))
#define smp_load_acquire(p) (*(volatile typeof(*(p)) *)(p))
#define smp_store_release(p, v) (*(volatile typeof(*(p)) *)(p) = (v))
#define min_t(type, x, y) ({ type _a = (x); type _b = (y); _a < _b ? _a : _b; })
#define IS_ALIGNED(x, a) (((x) & ((typeof(x))(a) - 1)) == 0)
#define WARN_ON_ONCE(cond) (!!(cond))
#define pr_warn_ratelimited(...) ((void)0)
#define container_of(ptr, type, member) \
    ((type *)((char *)(ptr) - offsetof(type, member)))

typedef struct { int counter; } atomic_t;
typedef struct { s64 counter; } atomic64_t;
#define ATOMIC_INIT(v) { (v) }
#define ATOMIC64_INIT(v) { (v) }
static inline int atomic_read(const atomic_t *v) { return v->counter; }
static inline void atomic_set(atomic_t *v, int i) { v->counter = i; }
static inline s64 atomic64_read(const atomic64_t *v) { return v->counter; }
static inline void atomic64_set(atomic64_t *v, s64 i) { v->counter = i; }
static inline void atomic64_add(s64 i, atomic64_t *v) { v->counter += i; }
static inline void atomic64_sub(s64 i, atomic64_t *v) { v->counter -= i; }

struct list_head {
    struct list_head *next, *prev;
};
#define LIST_HEAD_INIT(name) { &(name), &(name) }
#define LIST_HEAD(name) struct list_head name = LIST_HEAD_INIT(name)
static inline void INIT_LIST_HEAD(struct list_head *list)
{
    list->next = list;
    list->prev = list;
}
static inline bool list_empty(const struct list_head *head)
{
    return head->next == head;
}
static inline void __list_add(struct list_head *n, struct list_head *prev, struct list_head *next)
{
    next->prev = n;
    n->next = next;
    n->prev = prev;
    prev->next = n;
}
static inline void list_add(struct list_head *n, struct list_head *head)
{
    __list_add(n, head, head->next);
}
static inline void list_add_tail(struct list_head *n, struct list_head *head)
{
    __list_add(n, head->prev, head);
}
static inline void list_del(struct list_head *entry)
{
    entry->next->prev = entry->prev;
    entry->prev->next = entry->next;
}
static inline void list_del_init(struct list_head *entry)
{
    list_del(entry);
    INIT_LIST_HEAD(entry);
}
static inline void list_move_tail(struct list_head *list, struct list_head *head)
{
    list_del(list);
    list_add_tail(list, head);
}
#define list_entry(ptr, type, member) container_of(ptr, type, member)
#define list_first_entry(ptr, type, member) list_entry((ptr)->next, type, member)
#define list_next_entry(pos, member) list_entry((pos)->member.next, typeof(*(pos)), member)
#define list_for_each_entry_safe(pos, n, head, member)                         \
    for (pos = list_entry((head)->next, typeof(*pos), member),                 \
         n = list_next_entry(pos, member);                                     \
         &pos->member != (head);                                               \
         pos = n, n = list_next_entry(n, member))

typedef struct { bool locked; } spinlock_t;
typedef struct { bool locked; } mutex_t;
struct work_struct { void (*func)(struct work_struct *); };
struct shrinker { void *private_data; };

static mutex_t nv_rs_rmapi_alloc_lock;
static int g_spin_depth;
static bool g_lock_order_violation;

static void mutex_lock(mutex_t *m)
{
    if (g_spin_depth > 0 || m->locked)
        g_lock_order_violation = true;
    m->locked = true;
}
static void mutex_unlock(mutex_t *m)
{
    if (!m->locked)
        g_lock_order_violation = true;
    m->locked = false;
}
static void spin_lock(spinlock_t *s)
{
    if (s->locked)
        g_lock_order_violation = true;
    s->locked = true;
    g_spin_depth++;
}
static void (*g_on_spin_unlock)(spinlock_t *s);
static void spin_unlock(spinlock_t *s)
{
    void (*hook)(spinlock_t *) = g_on_spin_unlock;
    if (!s->locked || g_spin_depth <= 0)
        g_lock_order_violation = true;
    s->locked = false;
    g_spin_depth--;
    if (hook) {
        g_on_spin_unlock = NULL;
        hook(s);
    }
}

struct page {
    unsigned long pfn;
    int refcount;
    bool highmem;
    bool compound;
    u8 *vaddr;
};

static u8 g_backing_mem[1024 * PAGE_SIZE];
static struct page g_pages[1024];

static void *page_address(const struct page *p) { return p ? p->vaddr : NULL; }
static bool PageHighMem(const struct page *p) { return p->highmem; }
static bool PageCompound(const struct page *p) { return p->compound; }
static int page_count(const struct page *p) { return p->refcount; }
static unsigned long page_to_pfn(const struct page *p) { return p->pfn; }

static unsigned int g_clear_page_calls;
static unsigned int g_wc_mb_calls;
static unsigned int g_set_pages_wb_calls;
static unsigned int g_free_page_calls;
static unsigned int g_queue_work_calls;
static unsigned int g_flush_work_calls;
static int g_set_pages_wb_rc;

static void clear_page(void *addr)
{
    memset(addr, 0, PAGE_SIZE);
    g_clear_page_calls++;
}
static void mb(void) { g_wc_mb_calls++; }
static void cond_resched(void) {}
static bool pat_enabled(void) { return true; }
static int set_pages_wb(struct page *p, int nr)
{
    (void)p;
    (void)nr;
    g_set_pages_wb_calls++;
    return g_set_pages_wb_rc;
}
static void __free_page(struct page *p)
{
    (void)p;
    g_free_page_calls++;
}
static void *kmalloc(size_t sz, gfp_t gfp)
{
    (void)gfp;
    return malloc(sz);
}
static void kfree(const void *p) { free((void *)p); }
static bool queue_work(void *wq, struct work_struct *w)
{
    (void)wq;
    (void)w;
    g_queue_work_calls++;
    return true;
}
static void __attribute__((unused)) flush_work(struct work_struct *w)
{
    (void)w;
    if (nv_rs_rmapi_alloc_lock.locked)
        g_lock_order_violation = true;
    g_flush_work_calls++;
}

static unsigned int pat_page_pool_mb = 160;
static unsigned int wb_highorder_pool_mb = 512;

/* Mock AllocLedger mirroring pool_claim, reserved, and memory_max enforcement. */
static u64 g_ledger_reserved;
static u64 g_ledger_map_reserved;
static u64 g_ledger_pool_claim;
static u64 g_ledger_memory_max;
static bool g_ledger_underflow;

static void nv_rs_alloc_reg_pool_popped(u64 retire)
{
    if (!nv_rs_rmapi_alloc_lock.locked)
        g_lock_order_violation = true;
    if (retire > g_ledger_pool_claim) {
        g_ledger_underflow = true;
        g_ledger_pool_claim = 0;
        return;
    }
    g_ledger_pool_claim -= retire;
}

static void nv_rs_alloc_reg_unreserve(u64 pages, bool user_pinned)
{
    (void)user_pinned;
    if (pages > g_ledger_reserved) {
        g_ledger_underflow = true;
        g_ledger_reserved = 0;
        return;
    }
    g_ledger_reserved -= pages;
}

static void nv_rs_alloc_reg_unreserve_map(u64 pages, bool user_pinned)
{
    (void)user_pinned;
    if (pages > g_ledger_map_reserved) {
        g_ledger_underflow = true;
        g_ledger_map_reserved = 0;
        return;
    }
    g_ledger_map_reserved -= pages;
}

/* Mock order-0 WB pool interacting with nv_rs_pool_claims[NV_RS_POOL_WB]. */
static u64 g_wb_o0_pages;
static u64 nv_rs_sysmem_pool_len(void) { return g_wb_o0_pages; }
static void nv_rs_rmapi_trim_page_pools_impl(unsigned long target, bool preserve_claims);

/* SLICE_POOL */

static void nv_rs_rmapi_trim_page_pools_impl(unsigned long target, bool preserve_claims)
{
    u64 keep;

    mutex_lock(&nv_rs_rmapi_alloc_lock);
    keep = preserve_claims ? nv_rs_pool_claims[NV_RS_POOL_WB] : 0;
    if (target < keep)
        target = (unsigned long)keep;
    if (g_wb_o0_pages > (u64)target) {
        g_wb_o0_pages = (u64)target;
        nv_rs_pool_sync_credit_locked(NV_RS_POOL_WB, g_wb_o0_pages);
    }
    mutex_unlock(&nv_rs_rmapi_alloc_lock);
}

/* SLICE_TRIM */

/* SLICE_UNRESERVE */

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg));            \
            return 1;                                                          \
        }                                                                      \
    } while (0)
#define CHECK_VOID(cond)                                                       \
    do {                                                                       \
        if (!(cond))                                                           \
            g_lock_order_violation = true;                                     \
    } while (0)

static struct nv_rs_ho_chunk *g_race_scrub_chunk;
static bool g_race_hook_ran;
static void race_finish_scrub_on_unlock(spinlock_t *s)
{
    if (s == &nv_rs_wb_ho_pool.lock && g_race_scrub_chunk) {
        struct nv_rs_ho_chunk *c = g_race_scrub_chunk;
        g_race_scrub_chunk = NULL;
        g_race_hook_ran = true;
        CHECK_VOID(nv_rs_ho_pool_scrub_finish(&nv_rs_wb_ho_pool, c, true));
    }
}

static u64 ho_avail(const struct nv_rs_ho_pool *p)
{
    return p->pages > p->in_scrub_pages ? p->pages - p->in_scrub_pages : 0;
}

/* Asserts the exact credit-conservation invariant documented at rmapi_node.c:2351-2358. */
static int check_invariants(const char *where)
{
    u64 sum = nv_rs_pool_credit[NV_RS_POOL_WB] +
              nv_rs_pool_credit[NV_RS_POOL_PAT] +
              nv_rs_pool_credit[NV_RS_POOL_WB_HO];
    if (g_lock_order_violation) {
        fprintf(stderr, "FAIL (%s): lock ordering violation\n", where);
        return 1;
    }
    if (g_ledger_underflow) {
        fprintf(stderr, "FAIL (%s): ledger underflow / double-debit\n", where);
        return 1;
    }
    if (g_ledger_pool_claim != sum) {
        fprintf(stderr, "FAIL (%s): pool_claim=%llu != sum(credit)=%llu\n",
                where, (unsigned long long)g_ledger_pool_claim, (unsigned long long)sum);
        return 1;
    }
    if (nv_rs_pool_credit[NV_RS_POOL_WB] > min_t(u64, nv_rs_pool_claims[NV_RS_POOL_WB], g_wb_o0_pages)) {
        fprintf(stderr, "FAIL (%s): WB credit exceeds min(claim, avail)\n", where);
        return 1;
    }
    if (nv_rs_pool_credit[NV_RS_POOL_WB_HO] >
        min_t(u64, nv_rs_pool_claims[NV_RS_POOL_WB_HO], ho_avail(&nv_rs_wb_ho_pool))) {
        fprintf(stderr, "FAIL (%s): WB_HO credit=%llu exceeds min(claim=%llu, avail=%llu)\n",
                where,
                (unsigned long long)nv_rs_pool_credit[NV_RS_POOL_WB_HO],
                (unsigned long long)nv_rs_pool_claims[NV_RS_POOL_WB_HO],
                (unsigned long long)ho_avail(&nv_rs_wb_ho_pool));
        return 1;
    }
    if (nv_rs_pool_credit[NV_RS_POOL_PAT] >
        min_t(u64, nv_rs_pool_claims[NV_RS_POOL_PAT], ho_avail(&nv_rs_pat_pool))) {
        fprintf(stderr, "FAIL (%s): PAT credit exceeds min(claim, avail)\n", where);
        return 1;
    }
    return 0;
}

static void init_pool(struct nv_rs_ho_pool *pool)
{
    pool->lock.locked = false;
    for (unsigned int oi = 0; oi < pool->cfg->num_orders; oi++) {
        INIT_LIST_HEAD(&pool->clean_list[oi]);
        INIT_LIST_HEAD(&pool->dirty_list[oi]);
        pool->order_pages[oi] = 0;
    }
    pool->pages = 0;
    pool->in_scrub_pages = 0;
    atomic64_set(&pool->total, 0);
    atomic64_set(&pool->in_scrub_total, 0);
    atomic64_set(&pool->pending_free_total, 0);
    atomic64_set(&pool->leaked_total, 0);
    atomic_set(&pool->stopping, 0);
    atomic_set(&pool->cap_trim_pending, 0);
    smp_store_release(&pool->inited, true);
}

static void reset_all(void)
{
    memset(nv_rs_pool_claims, 0, sizeof(nv_rs_pool_claims));
    memset(nv_rs_pool_credit, 0, sizeof(nv_rs_pool_credit));
    nv_rs_rmapi_alloc_lock.locked = false;
    g_spin_depth = 0;
    g_lock_order_violation = false;
    g_ledger_reserved = 0;
    g_ledger_map_reserved = 0;
    g_ledger_pool_claim = 0;
    g_ledger_memory_max = 1024;
    g_ledger_underflow = false;
    g_wb_o0_pages = 0;
    g_clear_page_calls = 0;
    g_wc_mb_calls = 0;
    g_set_pages_wb_calls = 0;
    g_free_page_calls = 0;
    g_queue_work_calls = 0;
    g_flush_work_calls = 0;
    g_set_pages_wb_rc = 0;
    pat_page_pool_mb = 160;
    wb_highorder_pool_mb = 512;
    init_pool(&nv_rs_wb_ho_pool);
    init_pool(&nv_rs_pat_pool);
    for (size_t i = 0; i < 1024; i++) {
        g_pages[i].pfn = 512UL + i;
        g_pages[i].refcount = 1;
        g_pages[i].highmem = false;
        g_pages[i].compound = false;
        g_pages[i].vaddr = &g_backing_mem[i * PAGE_SIZE];
        memset(g_pages[i].vaddr, 0xA5, PAGE_SIZE);
    }
}

/* Simulates AllocLedger::reserve(..., can_reuse=true) against `kind`. */
static bool mock_reserve_reuse(enum nv_rs_pool_kind kind, u64 count, u64 *local_claim)
{
    u64 total_pool = nv_rs_rmapi_total_pool_pages();
    u64 unclaimed_pool = total_pool > g_ledger_pool_claim ? total_pool - g_ledger_pool_claim : 0;
    u64 credit = min_t(u64, count, unclaimed_pool);
    u64 new_reserved = g_ledger_reserved + count;
    u64 new_claim = g_ledger_pool_claim + credit;
    u64 effective_pool = total_pool > new_claim ? total_pool - new_claim : 0;

    if (new_reserved + effective_pool > g_ledger_memory_max)
        return false;
    g_ledger_reserved = new_reserved;
    g_ledger_pool_claim = new_claim;
    nv_rs_pool_claims[kind] += count;
    nv_rs_pool_credit[kind] += credit;
    *local_claim = count;
    return true;
}

static bool mock_can_fit_fresh(u64 need)
{
    u64 total_pool = nv_rs_rmapi_total_pool_pages();
    u64 effective_pool = total_pool > g_ledger_pool_claim ? total_pool - g_ledger_pool_claim : 0;
    return g_ledger_reserved + effective_pool + need <= g_ledger_memory_max;
}

static void push_chunk(struct nv_rs_ho_pool *pool, size_t page_base, u32 span)
{
    struct page *arr[512];
    for (u32 i = 0; i < span; i++)
        arr[i] = &g_pages[page_base + i];
    u64 leftover = nv_rs_ho_pool_push_pages(pool, arr, span);
    if (leftover != 0) {
        fprintf(stderr, "FAIL: push_chunk leftover=%llu\n", (unsigned long long)leftover);
        exit(1);
    }
}

int main(void)
{
    static struct page *out[512];
    struct shrinker dummy_shrinker = { .private_data = &nv_rs_wb_ho_pool };
    CHECK(nv_rs_ho_pool_from_shrinker(&dummy_shrinker) == &nv_rs_wb_ho_pool,
          "shrinker helper returns pool");

    /* =========================================================================
     * Scenario 1: Mixed clean/dirty orders — eligibility matches pop selection.
     * 1 clean order-4 (16p) + 1 dirty order-5 (32p), request 32p:
     * must qualify for reuse AND pop all 32p (dirty order-5, scrubbed inline),
     * leaving the clean order-4 intact with zero shortfall!
     * ========================================================================= */
    reset_all();
    push_chunk(&nv_rs_wb_ho_pool, 0, 16);   /* order-4 at pfn 512 (aligned to 16) */
    /* Background-scrub the order-4 chunk clean via the real work function. */
    nv_rs_ho_scrub_work_fn(&nv_rs_wb_ho_pool.scrub_work);
    CHECK(g_clear_page_calls == 16, "sc1: background scrubbed order-4 clean");
    CHECK(!list_empty(&nv_rs_wb_ho_pool.clean_list[0]), "sc1: order-4 is clean");

    push_chunk(&nv_rs_wb_ho_pool, 32, 32);  /* order-5 at pfn 544 (aligned to 32), stays dirty */
    CHECK(!list_empty(&nv_rs_wb_ho_pool.dirty_list[1]), "sc1: order-5 is dirty");

    {
        u64 local_claim = 0;
        mutex_lock(&nv_rs_rmapi_alloc_lock);
        CHECK(nv_rs_ho_pool_can_reuse(&nv_rs_wb_ho_pool, 32, 0),
              "sc1: 32p request qualifies for reuse");
        CHECK(mock_reserve_reuse(NV_RS_POOL_WB_HO, 32, &local_claim), "sc1: reserve");
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        CHECK(check_invariants("sc1 after reserve") == 0, "sc1 invariants");

        g_clear_page_calls = 0;
        u64 popped = nv_rs_ho_pool_pop_pages(&nv_rs_wb_ho_pool, out, 32,
                                             NV_RS_POOL_WB_HO, &local_claim);
        CHECK(popped == 32, "sc1: popped all 32 pages with zero shortfall");
        CHECK(local_claim == 0, "sc1: claim fully consumed");
        CHECK(g_clear_page_calls == 32, "sc1: dirty order-5 scrubbed inline");
        CHECK(out[0] == &g_pages[32], "sc1: returned exact-fit order-5 chunk");
        CHECK(out[0]->vaddr[0] == 0, "sc1: popped page zeroed");
        CHECK(!list_empty(&nv_rs_wb_ho_pool.clean_list[0]),
              "sc1: clean order-4 left intact in pool");
        CHECK(nv_rs_ho_pool_total_pages(&nv_rs_wb_ho_pool) == 16, "sc1: 16p remaining");
        CHECK(check_invariants("sc1 after pop") == 0, "sc1 invariants after pop");
    }

    /* Same-order tie: 1 clean order-4 + 1 dirty order-4, request 16 -> prefers clean! */
    push_chunk(&nv_rs_wb_ho_pool, 64, 16);  /* dirty order-4 */
    {
        u64 local_claim = 0;
        g_clear_page_calls = 0;
        u64 popped = nv_rs_ho_pool_pop_pages(&nv_rs_wb_ho_pool, out, 16,
                                             NV_RS_POOL_NONE, &local_claim);
        CHECK(popped == 16, "sc1b: popped 16p");
        CHECK(g_clear_page_calls == 0, "sc1b: preferred clean chunk (zero inline scrub)");
        CHECK(out[0] == &g_pages[0], "sc1b: popped the clean order-4 chunk");
        CHECK(!list_empty(&nv_rs_wb_ho_pool.dirty_list[0]), "sc1b: dirty order-4 still pooled");
        CHECK(check_invariants("sc1b") == 0, "sc1b invariants");
    }

    /* =========================================================================
     * Scenario 2: Concurrent scrub & claim transitions.
     * 16p WB_HO reservation outstanding against sole dirty order-4 chunk;
     * scrub worker takes the chunk -> credit must immediately drop 16 -> 0!
     * ========================================================================= */
    reset_all();
    push_chunk(&nv_rs_wb_ho_pool, 0, 16);
    {
        u64 local_claim = 0;
        struct nv_rs_ho_chunk *scrubbing;

        mutex_lock(&nv_rs_rmapi_alloc_lock);
        CHECK(nv_rs_ho_pool_can_reuse(&nv_rs_wb_ho_pool, 16, 0), "sc2a: can_reuse");
        CHECK(mock_reserve_reuse(NV_RS_POOL_WB_HO, 16, &local_claim), "sc2a: reserve");
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        CHECK(nv_rs_pool_credit[NV_RS_POOL_WB_HO] == 16 && g_ledger_pool_claim == 16,
              "sc2a: 16p credit active");

        /* Worker removes dirty chunk into scrub -> must retire credit to 0 immediately! */
        scrubbing = nv_rs_ho_pool_scrub_take(&nv_rs_wb_ho_pool);
        CHECK(scrubbing != NULL, "sc2a: scrub worker took chunk");
        CHECK(ho_avail(&nv_rs_wb_ho_pool) == 0, "sc2a: avail == 0 during scrub");
        CHECK(nv_rs_pool_credit[NV_RS_POOL_WB_HO] == 0, "sc2a: credit retired on scrub take");
        CHECK(g_ledger_pool_claim == 0, "sc2a: ledger pool_claim retired on scrub take");
        CHECK(check_invariants("sc2a during scrub") == 0, "sc2a invariant holds during scrub");

        /* Subcase 2a: Reserving thread pops while chunk is in scrub -> shortfall -> release. */
        u64 popped = nv_rs_ho_pool_pop_pages(&nv_rs_wb_ho_pool, out, 16,
                                             NV_RS_POOL_WB_HO, &local_claim);
        CHECK(popped == 0 && local_claim == 16, "sc2a: pop returns 0 while chunk in scrub");
        mutex_lock(&nv_rs_rmapi_alloc_lock);
        nv_rs_pool_claim_release_locked(NV_RS_POOL_WB_HO, &local_claim);
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        CHECK(local_claim == 0 && nv_rs_pool_claims[NV_RS_POOL_WB_HO] == 0,
              "sc2a: claim released cleanly");
        CHECK(check_invariants("sc2a after shortfall release") == 0,
              "sc2a zero double-debit on shortfall release");

        CHECK(nv_rs_ho_pool_scrub_chunk(&nv_rs_wb_ho_pool, scrubbing, true), "sc2a: scrub ok");
        CHECK(nv_rs_ho_pool_scrub_finish(&nv_rs_wb_ho_pool, scrubbing, true), "sc2a: finish ok");
        CHECK(ho_avail(&nv_rs_wb_ho_pool) == 16, "sc2a: chunk back as clean");
        CHECK(check_invariants("sc2a after scrub finish") == 0, "sc2a final invariants");
    }

    /* Subcase 2b: Worker takes chunk (retiring credit), finishes scrub BEFORE pop;
     * reserving thread then pops the now-clean chunk with zero double-debit. */
    reset_all();
    push_chunk(&nv_rs_wb_ho_pool, 0, 16);
    {
        u64 local_claim = 0;
        struct nv_rs_ho_chunk *scrubbing;

        mutex_lock(&nv_rs_rmapi_alloc_lock);
        CHECK(mock_reserve_reuse(NV_RS_POOL_WB_HO, 16, &local_claim), "sc2b: reserve");
        mutex_unlock(&nv_rs_rmapi_alloc_lock);

        scrubbing = nv_rs_ho_pool_scrub_take(&nv_rs_wb_ho_pool);
        CHECK(scrubbing != NULL && g_ledger_pool_claim == 0, "sc2b: credit retired on take");
        CHECK(check_invariants("sc2b during scrub") == 0, "sc2b during scrub");
        CHECK(nv_rs_ho_pool_scrub_chunk(&nv_rs_wb_ho_pool, scrubbing, true), "sc2b: scrub ok");
        CHECK(nv_rs_ho_pool_scrub_finish(&nv_rs_wb_ho_pool, scrubbing, true), "sc2b: finish ok");

        g_clear_page_calls = 0;
        u64 popped = nv_rs_ho_pool_pop_pages(&nv_rs_wb_ho_pool, out, 16,
                                             NV_RS_POOL_WB_HO, &local_claim);
        CHECK(popped == 16 && g_clear_page_calls == 0, "sc2b: popped clean chunk");
        CHECK(local_claim == 0 && nv_rs_pool_claims[NV_RS_POOL_WB_HO] == 0, "sc2b: claim cleared");
        CHECK(check_invariants("sc2b after pop") == 0, "sc2b zero double-debit");
    }

    /* =========================================================================
     * Scenario 3: Cap reduction to 0 with outstanding claims.
     * 2x order-4 (32p), 16p claimed -> lower cap to 0 -> 16p unclaimed trimmed
     * immediately, 16p claimed preserved with cap_trim_pending=1 -> claim release
     * triggers deferred trim down to 0.
     * ========================================================================= */
    reset_all();
    push_chunk(&nv_rs_wb_ho_pool, 0, 16);
    push_chunk(&nv_rs_wb_ho_pool, 16, 16);
    {
        u64 local_claim = 0;
        bool need_trim = false;

        mutex_lock(&nv_rs_rmapi_alloc_lock);
        CHECK(mock_reserve_reuse(NV_RS_POOL_WB_HO, 16, &local_claim), "sc3: reserve 16p");
        mutex_unlock(&nv_rs_rmapi_alloc_lock);

        WRITE_ONCE(wb_highorder_pool_mb, 0);
        nv_rs_ho_pool_trim_to(&nv_rs_wb_ho_pool, 0, true, true);
        CHECK(nv_rs_ho_pool_total_pages(&nv_rs_wb_ho_pool) == 16,
              "sc3: unclaimed 16p freed immediately, claimed 16p preserved");
        CHECK(atomic_read(&nv_rs_wb_ho_pool.cap_trim_pending) == 1,
              "sc3: cap_trim_pending latched");
        CHECK(check_invariants("sc3 after cap=0") == 0, "sc3 invariants");

        /* Pool disabled by cap==0 -> pop returns 0 -> shortfall releases claim & trims cap. */
        CHECK(nv_rs_ho_pool_pop_pages(&nv_rs_wb_ho_pool, out, 16,
                                      NV_RS_POOL_WB_HO, &local_claim) == 0,
              "sc3: pop returns 0 when cap==0");
        mutex_lock(&nv_rs_rmapi_alloc_lock);
        need_trim = nv_rs_pool_claim_needs_wb_ho_trim(NV_RS_POOL_WB_HO, local_claim);
        nv_rs_pool_claim_release_locked(NV_RS_POOL_WB_HO, &local_claim);
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        CHECK(need_trim, "sc3: shortfall detects cap_trim_pending");
        nv_rs_ho_pool_maybe_trim_cap(&nv_rs_wb_ho_pool);
        CHECK(nv_rs_ho_pool_total_pages(&nv_rs_wb_ho_pool) == 0,
              "sc3: deferred trim freed remaining 16p");
        CHECK(atomic_read(&nv_rs_wb_ho_pool.cap_trim_pending) == 0,
              "sc3: cap_trim_pending cleared");
        CHECK(check_invariants("sc3 done") == 0, "sc3 done invariants");
    }

    /* =========================================================================
     * Scenario 4: Deferred trimming after rollback (nv_rs_rmapi_unreserve_alloc_parts).
     * ========================================================================= */
    reset_all();
    push_chunk(&nv_rs_wb_ho_pool, 0, 16);
    {
        u64 local_claim = 0;

        mutex_lock(&nv_rs_rmapi_alloc_lock);
        CHECK(mock_reserve_reuse(NV_RS_POOL_WB_HO, 16, &local_claim), "sc4: reserve");
        g_ledger_map_reserved += 1;
        mutex_unlock(&nv_rs_rmapi_alloc_lock);

        WRITE_ONCE(wb_highorder_pool_mb, 0);
        nv_rs_ho_pool_trim_to(&nv_rs_wb_ho_pool, 0, true, true);
        CHECK(nv_rs_ho_pool_total_pages(&nv_rs_wb_ho_pool) == 16 &&
              atomic_read(&nv_rs_wb_ho_pool.cap_trim_pending) == 1,
              "sc4: pending cap trim held by claim");

        /* Allocation fails before pop -> rollback must release claim AND trim pool to 0. */
        nv_rs_rmapi_unreserve_alloc_parts(16, 1, NV_RS_POOL_WB_HO, &local_claim);
        CHECK(local_claim == 0 && g_ledger_reserved == 0 && g_ledger_map_reserved == 0,
              "sc4: rollback cleared reservations");
        CHECK(nv_rs_ho_pool_total_pages(&nv_rs_wb_ho_pool) == 0,
              "sc4: rollback triggered deferred cap trim to 0");
        CHECK(atomic_read(&nv_rs_wb_ho_pool.cap_trim_pending) == 0,
              "sc4: cap_trim_pending cleared after rollback");
        CHECK(check_invariants("sc4 done") == 0, "sc4 invariants");
    }

    /* =========================================================================
     * Scenario 5: Cross-pool memory_max enforcement, trim order, and isolation.
     * Order-0 WB (32p, 16p claimed) + WB_HO (32p, 16p claimed) + PAT (64p, 32p claimed)
     * = 128p total, memory_max = 128p.
     * ========================================================================= */
    reset_all();
    g_ledger_memory_max = 128;
    g_wb_o0_pages = 32;
    push_chunk(&nv_rs_wb_ho_pool, 0, 16);
    push_chunk(&nv_rs_wb_ho_pool, 16, 16);
    push_chunk(&nv_rs_pat_pool, 64, 32);
    push_chunk(&nv_rs_pat_pool, 96, 32);
    {
        u64 c_wb = 0, c_wbho = 0, c_pat = 0;

        CHECK(nv_rs_rmapi_total_pool_pages() == 128, "sc5: 128p across all 3 pools");
        mutex_lock(&nv_rs_rmapi_alloc_lock);
        CHECK(mock_reserve_reuse(NV_RS_POOL_WB, 16, &c_wb), "sc5: reserve WB o0");
        CHECK(mock_reserve_reuse(NV_RS_POOL_WB_HO, 16, &c_wbho), "sc5: reserve WB_HO");
        CHECK(mock_reserve_reuse(NV_RS_POOL_PAT, 32, &c_pat), "sc5: reserve PAT");
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        CHECK(check_invariants("sc5 initial claims") == 0, "sc5 initial invariants");

        /* With 64p reserved + 64p unclaimed pooled = 128p, a 48p fresh alloc cannot fit! */
        CHECK(!mock_can_fit_fresh(48), "sc5: fresh 48p blocked by memory_max before trim");

        /* Pass 1 trim to target=80 preserves all 3 in-flight claims while trimming idle
         * chunks across order-0 WB -> WB_HO -> PAT. */
        CHECK(nv_rs_rmapi_trim_pools_to(80, 128, true), "sc5: pass-1 trim made progress");
        CHECK(g_wb_o0_pages == 16, "sc5: order-0 WB preserved 16p claim");
        CHECK(nv_rs_ho_pool_total_pages(&nv_rs_wb_ho_pool) == 16,
              "sc5: WB_HO preserved 16p claim");
        CHECK(nv_rs_ho_pool_total_pages(&nv_rs_pat_pool) == 32,
              "sc5: PAT preserved 32p claim");
        CHECK(nv_rs_pool_credit[NV_RS_POOL_WB] == 16 &&
              nv_rs_pool_credit[NV_RS_POOL_WB_HO] == 16 &&
              nv_rs_pool_credit[NV_RS_POOL_PAT] == 32,
              "sc5: all 3 pools kept full claim credit");
        CHECK(nv_rs_rmapi_total_pool_pages() == 64, "sc5: combined pool reduced to 64 <= 80");
        CHECK(mock_can_fit_fresh(48), "sc5: fresh 48p now fits under memory_max=128");
        CHECK(check_invariants("sc5 after pass-1 trim") == 0, "sc5 pass-1 invariants");

        /* Strict trim to target=0 with preserve_claims=false drains all 3 pools cleanly
         * and retires every pool's credit exactly once without cross-pool double-debit. */
        CHECK(nv_rs_rmapi_trim_pools_to(0, 64, false), "sc5: pass-2 trim drained remaining");
        CHECK(nv_rs_rmapi_total_pool_pages() == 0, "sc5: all 3 pools empty");
        CHECK(g_set_pages_wb_calls == 2, "sc5: both PAT chunks restored to WB on trim");
        CHECK(g_free_page_calls == 96, "sc5: all 96 HO pages returned via __free_page");
        CHECK(g_queue_work_calls > 0 && g_flush_work_calls == 0, "sc5: work counters sane");
        CHECK(g_ledger_pool_claim == 0 &&
              nv_rs_pool_credit[NV_RS_POOL_WB] == 0 &&
              nv_rs_pool_credit[NV_RS_POOL_WB_HO] == 0 &&
              nv_rs_pool_credit[NV_RS_POOL_PAT] == 0,
              "sc5: all credits cleanly retired");
        CHECK(check_invariants("sc5 after full drain") == 0, "sc5 full drain invariants");

        /* Cross-pool reuse isolation + WC PAT scrub mb() check. */
        push_chunk(&nv_rs_wb_ho_pool, 32, 32);
        mutex_lock(&nv_rs_rmapi_alloc_lock);
        CHECK(nv_rs_ho_pool_can_reuse(&nv_rs_wb_ho_pool, 32, 0), "sc5: WB_HO can reuse");
        CHECK(!nv_rs_ho_pool_can_reuse(&nv_rs_pat_pool, 32, 0),
              "sc5: PAT cannot reuse WB_HO pages");
        mutex_unlock(&nv_rs_rmapi_alloc_lock);
        push_chunk(&nv_rs_pat_pool, 64, 32);
        nv_rs_ho_scrub_work_fn(&nv_rs_pat_pool.scrub_work);
        CHECK(g_wc_mb_calls == 1, "sc5: WC PAT scrub issued trailing mb()");
    }

    /* =========================================================================
     * Scenario 6: Cap lowered to 0 while the sole WB chunk is in scrub AND
     * scrub_finish returns the chunk to clean_list right after detach_locked's
     * spin_unlock(&pool->lock) (before trim_to checks in_scrub).
     * saw_in_scrub captured atomically under pool->lock must still flush/retry
     * and leave zero pages cached.
     * ========================================================================= */
    reset_all();
    push_chunk(&nv_rs_wb_ho_pool, 0, 16);
    {
        struct nv_rs_ho_chunk *taken = nv_rs_ho_pool_scrub_take(&nv_rs_wb_ho_pool);
        CHECK(taken != NULL && taken->nr_pages == 16, "sc6: took sole chunk for scrub");
        CHECK(atomic64_read(&nv_rs_wb_ho_pool.in_scrub_total) == 16, "sc6: in_scrub == 16");

        WRITE_ONCE(wb_highorder_pool_mb, 0);
        g_race_scrub_chunk = taken;
        g_race_hook_ran = false;
        g_on_spin_unlock = race_finish_scrub_on_unlock;
        nv_rs_ho_pool_trim_to(&nv_rs_wb_ho_pool, 0, true, true);
        g_on_spin_unlock = NULL;

        CHECK(g_race_hook_ran, "sc6: race hook ran scrub_finish right after detach spin_unlock");
        CHECK(g_flush_work_calls == 1, "sc6: trim_to flushed scrub work via saw_in_scrub");
        CHECK(nv_rs_ho_pool_total_pages(&nv_rs_wb_ho_pool) == 0,
              "sc6: sole WB chunk drained to 0 despite scrub_finish race");
        CHECK(g_free_page_calls == 16, "sc6: all 16 pages freed");
        CHECK(atomic_read(&nv_rs_wb_ho_pool.cap_trim_pending) == 0,
              "sc6: cap_trim_pending cleared");
        CHECK(check_invariants("sc6 done") == 0, "sc6 done invariants");
    }

    return 0;
}
"""


class RmapiWbHoPoolTests(unittest.TestCase):
    def _extract(self, text: str, pattern: str, label: str) -> str:
        match = re.search(pattern, text, re.M | re.S)
        self.assertIsNotNone(match, f"failed to extract {label}")
        return match.group(0)

    def test_wb_ho_pool_invariants_and_lifecycle(self):
        cc = shutil.which("cc") or shutil.which("gcc")
        if cc is None:
            self.skipTest("no C compiler")
        text = SOURCE.read_text(encoding="utf-8")
        slice_pool = self._extract(
            text,
            r"^enum nv_rs_pool_kind \{.*?^static void nv_rs_ho_pool_maybe_trim_cap\(struct nv_rs_ho_pool \*pool\)\n\{.*?^\}",
            "high-order pool core",
        )
        slice_trim = self._extract(
            text,
            r"^static void nv_rs_rmapi_trim_wb_order0_for_target\(.*?^static bool nv_rs_rmapi_trim_pools_to\(.*?^\}",
            "cross-pool trim helpers",
        )
        slice_unreserve = self._extract(
            text,
            r"^static void nv_rs_rmapi_unreserve_alloc_parts\(.*?^\}",
            "nv_rs_rmapi_unreserve_alloc_parts",
        )
        harness = (
            HARNESS.replace("/* SLICE_POOL */", slice_pool)
            .replace("/* SLICE_TRIM */", slice_trim)
            .replace("/* SLICE_UNRESERVE */", slice_unreserve)
        )
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "wb_ho_pool.c"
            binary = Path(directory) / "wb_ho_pool"
            source.write_text(harness, encoding="utf-8")
            subprocess.run(
                [cc, "-std=gnu11", "-Wall", "-Wextra", "-Werror", source, "-o", binary],
                check=True,
            )
            result = subprocess.run([binary], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr or result.stdout)


if __name__ == "__main__":
    unittest.main()
