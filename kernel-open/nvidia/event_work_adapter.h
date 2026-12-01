/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_EVENT_WORK_ADAPTER_H
#define NV_RS_EVENT_WORK_ADAPTER_H
struct nv_rs_event_work;
int nv_rs_event_workqueue_init(void);
void nv_rs_event_workqueue_destroy(void);
/* Payload and module must remain owned until close stops enqueue and joins work.
 * Enqueue supports IRQ context; each successful enqueue is a distinct work item.
 * Close runs in process context outside this queue and callback-required locks. */
int nv_rs_event_work_create(void (*callback)(void *),void *payload,struct nv_rs_event_work **out);
int nv_rs_event_work_enqueue(struct nv_rs_event_work *);
int nv_rs_event_work_close(struct nv_rs_event_work *);
#endif
