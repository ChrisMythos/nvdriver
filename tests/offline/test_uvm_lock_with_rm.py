"""nv_rs_uvm_lock_with_rm (uvm_node.c): whatever is busy and whenever a signal comes, it ends with both locks or none,
and waits for the UVM lock with RM's lock held only after that was busy at the try."""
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
#define likely(x) (x)
#define ATOMIC_INIT(x) (x)
#define NSEC_PER_USEC 1000L
#define TASK_INTERRUPTIBLE 1
#define TASK_UNINTERRUPTIBLE 2
#define TASK_KILLABLE 0x102

typedef unsigned long long u64;
struct mutex { bool held; };
static struct mutex nv_rs_uvm_lock;
typedef int atomic_t;
static int atomic_read(const atomic_t *v) { return *v; }
static void atomic_inc(atomic_t *v) { ++*v; }
static void atomic_dec(atomic_t *v) { --*v; }
static void udelay(unsigned us) { (void)us; }
static void usleep_range(unsigned min, unsigned max) { (void)min; (void)max; }
static u64 ktime_get_ns(void) { return 0; }
static bool mutex_is_locked(struct mutex *lock) { return lock->held; }

/* One bit per step at which a lock may be busy or a signal may come. */
enum { STEPS = 8 };
static unsigned script, step;
static bool happens(void) { assert(step < STEPS); return script >> step++ & 1; }

static unsigned state;
static bool migrate, rm, rm_was_busy;
static int rm_waits, uvm_waits, waits_with_rm;
static void nv_rs_rmapi_node_lock(void)
{
    assert(state == TASK_UNINTERRUPTIBLE && !rm && !nv_rs_uvm_lock.held);
    rm_waits++;
    rm = true;
}
static int nv_rs_rmapi_node_lock_interruptible(void)
{
    assert(state != TASK_UNINTERRUPTIBLE && !rm && !nv_rs_uvm_lock.held);
    rm_waits++;
    rm = !happens();
    return rm ? 0 : -EINTR;
}
static bool nv_rs_rmapi_node_trylock_bounded(void)
{
    assert(!rm && !rm_was_busy && nv_rs_uvm_lock.held);
    rm_was_busy = happens();
    rm = !rm_was_busy;
    return rm;
}
static void nv_rs_rmapi_node_unlock(void) { assert(rm && !nv_rs_uvm_lock.held); rm = false; }

static bool mutex_trylock(struct mutex *lock)
{
    assert(!lock->held);
    lock->held = !happens();
    return lock->held;
}
static void mutex_unlock(struct mutex *lock) { assert(lock->held); lock->held = false; }
bool nv_rs_uvm_call_waits(bool also_migrates);
static int wait_as(struct mutex *lock, unsigned as)
{
    assert(!lock->held && as == state && rm == rm_was_busy);
    /* a pass of a migrate ends early for it, but for another migrate only when RM calls wait too or the pass was long */
    assert(nv_rs_uvm_call_waits(false) == (rm || !migrate) && nv_rs_uvm_call_waits(true));
    uvm_waits++;
    waits_with_rm += rm;
    lock->held = as == TASK_UNINTERRUPTIBLE || !happens();
    return lock->held ? 0 : -EINTR;
}
static void mutex_lock(struct mutex *lock) { (void)wait_as(lock, TASK_UNINTERRUPTIBLE); }
static int mutex_lock_interruptible(struct mutex *lock) { return wait_as(lock, TASK_INTERRUPTIBLE); }
static int mutex_lock_killable(struct mutex *lock) { return wait_as(lock, TASK_KILLABLE); }
"""
MAIN = r"""
int main(void)
{
    const unsigned states[] = { TASK_UNINTERRUPTIBLE, TASK_INTERRUPTIBLE, TASK_KILLABLE };
    int got = 0, ended = 0, normal_order = 0;

    for (unsigned run = 0; run < 6u << STEPS; run++) {
        int err;

        script = run & ((1u << STEPS) - 1);
        state = states[(run >> STEPS) / 2];
        migrate = run >> STEPS & 1;
        nv_rs_uvm_lock.held = rm = rm_was_busy = false;
        step = 0;
        rm_waits = uvm_waits = waits_with_rm = 0;
        err = nv_rs_uvm_lock_with_rm(state, migrate);
        if (err)
            assert(err == -EINTR && state != TASK_UNINTERRUPTIBLE && !rm && !nv_rs_uvm_lock.held);
        else
            assert(rm && nv_rs_uvm_lock.held);
        assert(!nv_rs_uvm_lock_waiters && !nv_rs_uvm_migrate_waiters);
        /* it does not begin again and again */
        assert(rm_waits <= 2 && uvm_waits <= 2 && waits_with_rm <= 1);
        /* nothing busy: the two locks, one after the other */
        assert(script || (!err && rm_waits == 1 && !uvm_waits && !rm_was_busy));
        got += !err;
        ended += !!err;
        normal_order += waits_with_rm;
    }
    assert(got && ended && normal_order);
    return 0;
}
"""


class UvmLockWithRm(unittest.TestCase):
    def test_every_order_of_events(self) -> None:
        source = (ROOT / "kernel-open/nvidia/uvm_node.c").read_text()

        def cut(pattern: str) -> str:
            return re.search(pattern, source, re.S | re.M).group(0)

        functions = [
            HELPERS,
            cut(r"^static atomic_t nv_rs_uvm_lock_waiters .*?;\n"),
            cut(r"^static atomic_t nv_rs_uvm_migrate_waiters .*?;\n"),
            cut(r"^bool nv_rs_uvm_call_waits\(bool also_migrates\)\n\{.*?^\}\n"),
        ] + [
            cut(rf"^static int {name}\([^;{{]*\)\n{{.*?^}}\n")
            for name in ("nv_rs_uvm_lock_acquire_state", "nv_rs_uvm_lock_wait", "nv_rs_uvm_rm_lock",
                         "nv_rs_uvm_lock_with_rm")
        ]
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory, "test")
            Path(directory, "test.c").write_text("\n".join([PRELUDE, *functions, MAIN]))
            subprocess.run(
                [*cc_cmd(), "-std=c2x", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
                 f"{directory}/test.c", "-o", program], check=True)
            subprocess.run([program], check=True)


if __name__ == "__main__":
    unittest.main()
