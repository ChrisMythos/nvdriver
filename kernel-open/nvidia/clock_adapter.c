// SPDX-License-Identifier: MIT
#include <linux/jiffies.h>
#include <linux/time64.h>
#include <linux/ktime.h>
#include "clock_adapter.h"
u64 nv_rs_clock_monotonic_ns(void)
{
    struct timespec64 now;
    jiffies_to_timespec64(jiffies, &now);
    return (u64)timespec64_to_ns(&now);
}
u64 nv_rs_clock_tick_resolution_ns(void)
{
    return (u64)jiffies_to_usecs(1) * NSEC_PER_USEC;
}
void nv_rs_clock_system_time(u32 *seconds, u32 *microseconds)
{
    struct timespec64 now;
    ktime_get_real_ts64(&now);
    *seconds = (u32)now.tv_sec;
    *microseconds = now.tv_nsec / NSEC_PER_USEC;
}
