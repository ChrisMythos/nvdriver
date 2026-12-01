/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_CLOCK_ADAPTER_H
#define NV_RS_CLOCK_ADAPTER_H
#include <linux/types.h>
/* Match original 580 timeout clock: coarse jiffies, not raw/high-res time. */
u64 nv_rs_clock_monotonic_ns(void);
u64 nv_rs_clock_tick_resolution_ns(void);
void nv_rs_clock_system_time(u32 *seconds, u32 *microseconds);
#endif
