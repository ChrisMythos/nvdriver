/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_SOFTWARE_MANAGER_ADAPTER_H
#define NV_RS_SOFTWARE_MANAGER_ADAPTER_H
/* One process-context mutex lives for the whole module lifetime. The caller
 * keeps module code alive and balances every successful lock with unlock.
 * Lock order: GPU operation -> software manager; never the reverse. No registry
 * spinlock may be held, no recursive manager entry, no borrow escapes unlock.
 * Parent must not unload on a failed retained-owner shutdown. */
int nv_rs_software_manager_lock(void);
void nv_rs_software_manager_unlock(void);
#endif
