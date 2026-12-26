"""nv_rs_uvm_ioctl (uvm_node.c): the locks of each pass of a UVM_MIGRATE, and signals and other calls between two."""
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
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint8_t u8;
typedef int32_t s32;
typedef uint32_t u32;
typedef unsigned long long u64;
#define ERESTARTSYS 512
#define ERESTARTNOINTR 513
#define GFP_KERNEL_ACCOUNT 0
#define __user
#define likely(x) (x)
#define unlikely(x) (x)
#define ATOMIC_INIT(x) (x)
#define NSEC_PER_USEC 1000L
#define TASK_INTERRUPTIBLE 1
#define TASK_UNINTERRUPTIBLE 2
#define TASK_KILLABLE 0x102
#define pr_info_ratelimited(...) ((void)snprintf(NULL, 0, __VA_ARGS__))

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
struct file { const void *f_op; void *private_data; };
struct nv_rs_uvm_handle { void *state; };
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
static void nv_rs_rmapi_node_lock(void) { abort(); }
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
bool nv_rs_uvm_short_call_waits(void);
/* Whether a pass of a migrate that has the lock would end early for the last call that waited for it. */
static bool call_waits;
/* How many waits for it had RM's lock. */
static int waits_with_rm;
static int take(struct mutex *lock, int ended_by)
{
    assert(!lock->held);
    call_waits = nv_rs_uvm_short_call_waits();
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
    (void)state; (void)cmd;
    *size = 0x50;
    return 0;
}
static int nv_rs_uvm_file_route_status_offset(const void *state, u32 cmd, size_t *offset)
{
    (void)state; (void)cmd;
    *offset = 0x48;
    return 0;
}
"""
STUBS = r"""
#define nv_rs_uvm_export_dmabuf(handle, arg) (abort(), 0)
#define nv_rs_uvm_residency_copy_in(params, samples) abort()
static int nv_rs_uvm_file_ioctl(void *file, u32 command, u8 *block, size_t length, bool mm_same, void *mm_other,
                                struct nv_rs_external_map_diagnostic *diagnostic,
                                const struct nv_rs_uvm_residency_samples *residency, bool mmap_locked,
                                bool rm_lock_held, struct nv_rs_uvm_migrate_pass *migrate)
{
    (void)file; (void)block; (void)length; (void)mm_same; (void)mm_other; (void)diagnostic; (void)residency;
    assert(nv_rs_uvm_lock.held && rm_lock_held == rm_lock && mmap_locked == (mm.readers == 1));
    /* a pass goes on where the one before it stopped */
    assert(command != NV_RS_UVM_MIGRATE || migrate->at++ == (u64)passes);
    ran_with[passes] = rm_lock | mm.readers << 1;
    return results[passes++];
}
"""
MAIN = r"""
enum { TO_CPU, TO_GPU, NO_LENGTH, GROUP_TO_CPU };
#define RM 1
#define MMAP 2

static long migrate(int what, const int *rc)
{
    u8 block[0x50] = { 0 };
    int state;
    struct nv_rs_uvm_handle handle = { &state };
    struct file file = { &nv_rs_uvm_fops, &handle };
    long ret;

    if (what == GROUP_TO_CPU)
        memcpy(block + 8, nv_rs_uvm_cpu_uuid, 16);
    else {
        block[8] = what == NO_LENGTH ? 0 : 0x40;
        memcpy(block + 16, nv_rs_uvm_cpu_uuid, 16);
        block[16] ^= what == TO_GPU;
    }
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
            *re.findall(r"^#define NV_RS_UVM_(?:\w*INITIALIZE|MAP_EXTERNAL_ALLOCATION|MIGRATE\w*|QUERY_RESIDENCY\w*"
                        r"|EXPORT_DMABUF) .*$", source, re.M),
            cut(r"^static const u8 nv_rs_uvm_cpu_uuid\[16\] = \{.*?^\};\n"),
            *(cut(rf"^struct {name} \{{.*?^\}};\n") for name in (
                "nv_rs_external_map_diagnostic", "nv_rs_uvm_residency_samples", "nv_rs_uvm_migrate_pass")),
        ]
        functions = [
            HELPERS,
            cut(r"^static atomic_t nv_rs_uvm_lock_waiters .*?;\n"),
            cut(r"^static atomic_t nv_rs_uvm_migrate_waiters .*?;\n"),
            cut(r"^bool nv_rs_uvm_short_call_waits\(void\)\n\{.*?^\}\n"),
        ] + [
            cut(rf"^static \w+ {name}\([^;{{]*\)\n{{.*?^}}\n")
            for name in ("nv_rs_uvm_lock_acquire_state", "nv_rs_uvm_lock_wait", "nv_rs_uvm_rm_lock",
                         "nv_rs_uvm_lock_with_rm", "nv_rs_uvm_migrate_is_cpu", "nv_rs_uvm_cmd_needs_rm_lock",
                         "nv_rs_uvm_ioctl_lock", "nv_rs_uvm_ioctl")
        ]
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory, "test")
            Path(directory, "test.c").write_text("\n".join([PRELUDE, *types, STUBS, *functions, MAIN]))
            subprocess.run(
                [*cc_cmd(), "-std=c2x", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
                 f"{directory}/test.c", "-o", program], check=True)
            subprocess.run([program], check=True)


if __name__ == "__main__":
    unittest.main()
