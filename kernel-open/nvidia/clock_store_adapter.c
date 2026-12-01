/* SPDX-License-Identifier: MIT */
/* CPU software-object storage only. GPU/module ownership belongs to Rust. */
#include <linux/errno.h>
#include <linux/interrupt.h>
#include <linux/mm.h>
#include <linux/slab.h>
#include <linux/vmalloc.h>
#include "clock_store_adapter.h"
bool nv_rs_clock_store_process_context(void)
{ return !in_interrupt() && !irqs_disabled() && !in_atomic(); }
void *nv_rs_clock_store_alloc(size_t bytes)
{
    if (!bytes || !nv_rs_clock_store_process_context()) return NULL;
    return kvzalloc(bytes,GFP_KERNEL);
}
int nv_rs_clock_store_free(void *buffer)
{
    if (!nv_rs_clock_store_process_context()) return -EWOULDBLOCK;
    kvfree(buffer);return 0;
}
