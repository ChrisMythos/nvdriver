"""lock_waiters.h: the waits for a mutex are counted, and a worker that takes it again at once lets waiters go first
(nv_rs_rmapi_node_unlock_to_waiters in rmapi_node.c; test_uvm_migrate_passes.py has the passes of a migrate). A caller
that must not wait tries for a bounded time and counts too."""
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from test_s2idle_keep_gpu import ROOT, cc_cmd

# without its kernel headers
HELPERS = re.sub(r"^#include .*$", "", (ROOT / "kernel-open/nvidia/lock_waiters.h").read_text(), flags=re.M)
PRELUDE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#define EINTR 4
#define NSEC_PER_USEC 1000L
#define likely(x) (x)
#define noinline __attribute__((noinline))
#define TASK_INTERRUPTIBLE 1
#define TASK_UNINTERRUPTIBLE 2
#define TASK_KILLABLE 0x102
#define NEVER 1000000u

typedef unsigned long long u64;
struct mutex { bool worker, waiter; };
static struct mutex nv_rs_rmapi_lock;
typedef int atomic_t;
static atomic_t nv_rs_rmapi_lock_waiters;
static int atomic_read(const atomic_t *v) { return *v; }
static unsigned counted;
static void atomic_inc(atomic_t *v) { ++*v; counted++; }
static void atomic_dec(atomic_t *v) { --*v; }

/* The waiters see a free lock from `awake` on, and keep it for `hold` us. */
static struct waiter { unsigned awake, hold; bool waits; } waiter[2];
static unsigned now, slept;

static bool mutex_is_locked(struct mutex *lock) { return lock->worker || lock->waiter; }
static void mutex_unlock(struct mutex *lock) { assert(lock->worker); lock->worker = false; }
static bool mutex_trylock(struct mutex *lock) { return !mutex_is_locked(lock) && (lock->worker = true); }
/* A wait: the lock's holder sees it in the count. */
static int wait_result;
static unsigned waited_as;
static int wait_as(struct mutex *lock, unsigned state)
{
    assert(mutex_is_locked(lock) && nv_rs_rmapi_lock_waiters == 1);
    waited_as = state;
    return wait_result;
}
static void mutex_lock(struct mutex *lock) { wait_as(lock, TASK_UNINTERRUPTIBLE); }
static int mutex_lock_interruptible(struct mutex *lock) { return wait_as(lock, TASK_INTERRUPTIBLE); }
static int mutex_lock_killable(struct mutex *lock) { return wait_as(lock, TASK_KILLABLE); }

static unsigned free_at;
static void pass(unsigned us)
{
    /* nobody gets the lock while the worker waits with it */
    assert(!nv_rs_rmapi_lock.worker);
    for (; us; us--) {
        now++;
        if (nv_rs_rmapi_lock.waiter && now >= free_at)
            nv_rs_rmapi_lock.waiter = false;
        for (size_t i = 0; i < 2 && !nv_rs_rmapi_lock.waiter; i++) {
            if (!waiter[i].waits || now < waiter[i].awake)
                continue;
            waiter[i].waits = false;
            nv_rs_rmapi_lock_waiters--;
            nv_rs_rmapi_lock.waiter = true;
            free_at = now + waiter[i].hold;
        }
    }
}
static void udelay(unsigned us) { pass(us); }
/* On a busy machine the sleeper gets the CPU that much later. */
static unsigned late;
static void usleep_range(unsigned min, unsigned max) { assert(min < max); slept++; pass(max + late); }
static u64 ktime_get_ns(void) { return now * 1000ull; }

"""
MAIN = r"""
/* How long the worker let the others go first. */
static unsigned yield_to(struct waiter a, struct waiter b)
{
    now = slept = 0;
    waiter[0] = a;
    waiter[1] = b;
    nv_rs_rmapi_lock_waiters = a.waits + b.waits;
    nv_rs_rmapi_lock = (struct mutex){ .worker = true };
    nv_rs_rmapi_node_unlock_to_waiters();
    assert(!nv_rs_rmapi_lock.worker);
    return now;
}

static void waits_are_counted(void)
{
    const unsigned states[] = { TASK_UNINTERRUPTIBLE, TASK_INTERRUPTIBLE, TASK_KILLABLE };

    for (size_t i = 0; i < 3; i++) {
        nv_rs_rmapi_lock = (struct mutex){ 0 };
        counted = waited_as = 0;
        assert(nv_rs_lock_counted(&nv_rs_rmapi_lock, &nv_rs_rmapi_lock_waiters, states[i]) == 0);
        assert(nv_rs_rmapi_lock.worker && counted == 0 && waited_as == 0);
        for (wait_result = -EINTR; wait_result <= 0; wait_result += EINTR) {
            int err = nv_rs_lock_counted(&nv_rs_rmapi_lock, &nv_rs_rmapi_lock_waiters, states[i]);

            assert(err == (states[i] == TASK_UNINTERRUPTIBLE ? 0 : wait_result));
            assert(waited_as == states[i] && nv_rs_rmapi_lock_waiters == 0);
        }
        assert(counted == 2);
    }
}

/* Somebody holds the lock until `held`, and the tries go on until `now`. The caller holds another lock meanwhile, so
 * they end after 0.5 ms also if every sleep takes long. */
static void tries_are_counted_and_bounded(void)
{
    const struct { unsigned held, late, now; bool gets; } cases[] = {
        { 0, 0, 0, true }, { 5, 0, 5, true }, { 35, 0, 60, true }, { NEVER, 0, 510, false },
        { 35, 3000, 3060, true }, { NEVER, 3000, 3060, false },
    };

    waiter[0].waits = waiter[1].waits = false;
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
        now = counted = 0;
        late = cases[i].late;
        free_at = cases[i].held;
        nv_rs_rmapi_lock = (struct mutex){ .waiter = free_at > 0 };
        assert(nv_rs_lock_try_bounded(&nv_rs_rmapi_lock, &nv_rs_rmapi_lock_waiters) == cases[i].gets);
        assert(nv_rs_rmapi_lock.worker == cases[i].gets && now == cases[i].now);
        assert(counted == (cases[i].held > 0) && nv_rs_rmapi_lock_waiters == 0);
    }
}

int main(void)
{
    const struct waiter none = { 0 }, spins = { 1, 100, true }, sleeps = { 35, 100, true }, gone = { NEVER, 1, true };

    assert(yield_to(none, none) == 0);
    /* it spins, as the worker does, and has the lock at once: no sleep */
    assert(yield_to(spins, none) == 1 && nv_rs_rmapi_lock.waiter && slept == 0);
    /* it has to wake up first */
    assert(yield_to(sleeps, none) <= 35 + 50 && nv_rs_rmapi_lock.waiter);
    /* one has the lock and another waits: with busy callers that never ends, so the worker queues up behind them */
    assert(yield_to(spins, sleeps) == 1 && nv_rs_rmapi_lock_waiters == 1);
    /* a waiter that gets no CPU does not stop the worker */
    assert(yield_to(gone, none) >= 200 && now <= 510 && !nv_rs_rmapi_lock.waiter);
    nv_rs_rmapi_lock_waiters = 0;
    waits_are_counted();
    tries_are_counted_and_bounded();
    return 0;
}
"""


class RmapiLockYield(unittest.TestCase):
    def test_waiters_go_first_and_the_worker_goes_on(self) -> None:
        source = (ROOT / "kernel-open/nvidia/rmapi_node.c").read_text()
        functions = [HELPERS] + [
            re.search(rf"^[\w ]+ {name}\(void\);\n[\w ]+ {name}\(void\)\n{{.*?^}}\n", source, re.S | re.M).group(0)
            for name in ("nv_rs_rmapi_node_unlock", "nv_rs_rmapi_node_unlock_to_waiters")
        ]
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory, "test")
            Path(directory, "test.c").write_text(PRELUDE + "\n".join(functions) + MAIN)
            subprocess.run(
                [*cc_cmd(), "-std=c2x", "-Wall", "-Wextra", "-Werror",
                 f"{directory}/test.c", "-o", program], check=True)
            subprocess.run([program], check=True)


if __name__ == "__main__":
    unittest.main()
