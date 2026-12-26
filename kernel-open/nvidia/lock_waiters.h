/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_LOCK_WAITERS_H
#define NV_RS_LOCK_WAITERS_H
#include <linux/atomic.h>
#include <linux/compiler.h>
#include <linux/delay.h>
#include <linux/mutex.h>
#include <linux/sched.h>

/* A mutex with a count of its waiters (works on all kernels 5.15-7.3+ and PREEMPT_RT without
 * reaching into struct mutex internals). The count is right only if every wait goes through here. */

/* Takes lock, or ends the wait with -EINTR as state allows (TASK_UNINTERRUPTIBLE,
 * TASK_INTERRUPTIBLE, TASK_KILLABLE). Without a wait it does not touch *waiters. */
static inline int nv_rs_lock_counted(struct mutex *lock, atomic_t *waiters, unsigned int state)
{
    int err = 0;

    if (likely(mutex_trylock(lock)))
        return 0;
    atomic_inc(waiters);
    if (state == TASK_INTERRUPTIBLE)
        err = mutex_lock_interruptible(lock);
    else if (state == TASK_KILLABLE)
        err = mutex_lock_killable(lock);
    else
        mutex_lock(lock);
    atomic_dec(waiters);
    return err;
}

/* For a caller that has just unlocked lock and takes it again at once: it would win every time
 * against a waiter that has yet to see the lock free or to wake up. Waits until one of the waiters
 * has the lock, at most about 0.5 ms. It does not wait for all of them: with several busy callers
 * there is always one, and this one has to get its turn too. The caller holds no other lock and
 * may sleep. */
static inline void nv_rs_lock_yield(struct mutex *lock, atomic_t *waiters)
{
    int i;

    for (i = 0; i < 20 && atomic_read(waiters) > 0 && !mutex_is_locked(lock); i++) {
        if (i < 10)
            udelay(1);
        else
            usleep_range(20, 50);
    }
}
#endif
