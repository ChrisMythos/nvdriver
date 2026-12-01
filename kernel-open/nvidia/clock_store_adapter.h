/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_CLOCK_STORE_ADAPTER_H
#define NV_RS_CLOCK_STORE_ADAPTER_H
#include <linux/types.h>
bool nv_rs_clock_store_process_context(void);
/* Process-context allocation; returned storage is zero-filled and suitably
 * aligned. Rust firmware scratch initialization relies on this contract. */
void *nv_rs_clock_store_alloc(size_t bytes);
int nv_rs_clock_store_free(void *buffer);
#endif
