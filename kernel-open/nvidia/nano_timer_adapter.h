/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_NANO_TIMER_ADAPTER_H
#define NV_RS_NANO_TIMER_ADAPTER_H
#include <linux/types.h>
struct nv_rs_nano_timer;
typedef void (*nv_rs_nano_callback)(void *);
/* Callback payload/code must remain owned until successful destroy joins it.
 * Caller serializes owner teardown: there may be no other API waiter or future
 * start when destroy begins. The internal locks do not make free race-safe.
 * start supports IRQ context; cancel/destroy require process context and must
 * never be called synchronously from this timer's callback. */
void *nv_rs_nano_payload_alloc(size_t bytes);
void nv_rs_nano_payload_free(void *payload);
int nv_rs_nano_create(nv_rs_nano_callback callback, void *payload,
                      struct nv_rs_nano_timer **out);
int nv_rs_nano_create_jiffy(nv_rs_nano_callback callback, void *payload,
                      struct nv_rs_nano_timer **out);
int nv_rs_nano_start(struct nv_rs_nano_timer *,u64 ns);
int nv_rs_nano_cancel(struct nv_rs_nano_timer *,u32 *was_active);
int nv_rs_nano_destroy(struct nv_rs_nano_timer *);
#endif
