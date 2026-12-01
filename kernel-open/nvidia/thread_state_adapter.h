/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_THREAD_STATE_ADAPTER_H
#define NV_RS_THREAD_STATE_ADAPTER_H
#include <linux/types.h>
void *nv_rs_thread_storage_alloc(size_t bytes);
void nv_rs_thread_storage_free(void *allocation);
void *nv_rs_thread_lock_create(void);
void nv_rs_thread_lock_destroy(void *lock);
unsigned long nv_rs_thread_lock(void *lock);
void nv_rs_thread_unlock(void *lock, unsigned long flags);
void *nv_rs_thread_task_get(u32 *process_flags);
void nv_rs_thread_task_put(void *task);
bool nv_rs_thread_task_current(void *task);
bool nv_rs_thread_process_context(void);
#endif
