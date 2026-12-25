"""nv_rs_rmapi_node_unlock_to_waiters (rmapi_node.c): a worker that takes the lock again at once lets waiters go first."""
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from test_s2idle_keep_gpu import ROOT, cc_cmd

PRELUDE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#define noinline __attribute__((noinline))
#define NEVER 1000000u

struct mutex { bool worker, waiter; };
static struct mutex nv_rs_rmapi_lock;
typedef int atomic_t;
static atomic_t nv_rs_rmapi_lock_waiters;
static int atomic_read(const atomic_t *v) { return *v; }

/* The waiters see a free lock from `awake` on, and keep it for `hold` us. */
static struct waiter { unsigned awake, hold; bool waits; } waiter[2];
static unsigned now, slept;

static bool mutex_is_locked(struct mutex *lock) { return lock->worker || lock->waiter; }
static void mutex_unlock(struct mutex *lock) { assert(lock->worker); lock->worker = false; }

static void pass(unsigned us)
{
    static unsigned free_at;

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
static void usleep_range(unsigned min, unsigned max) { assert(min < max); slept++; pass(max); }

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
    return 0;
}
"""


class RmapiLockYield(unittest.TestCase):
    def test_waiters_go_first_and_the_worker_goes_on(self) -> None:
        source = (ROOT / "kernel-open/nvidia/rmapi_node.c").read_text()
        functions = [
            re.search(rf"^[\w ]+ {name}\(void\);\n[\w ]+ {name}\(void\)\n{{.*?^}}\n", source, re.S | re.M).group(0)
            for name in (
                "nv_rs_rmapi_node_unlock", "nv_rs_rmapi_lock_is_contended", "nv_rs_rmapi_node_unlock_to_waiters")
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
