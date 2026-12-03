//! Managed memory with `uvm_managed=1` (managed plan stage S1, `nvdriver-work/notes/managed-plan.json`). This first
//! step holds the module parameters; with `uvm_managed=1` the UVM file gets its own address_space
//! (`kernel-open/nvidia/uvm_node.c`), and the managed paths follow.
use core::sync::atomic::{AtomicU32, Ordering};

/// The `uvm_managed` module parameter (0 or 1) and `uvm_managed_sys2m`, set once by `nv_rs_uvm_node_init`.
static MANAGED_MODE: AtomicU32 = AtomicU32::new(0);
static SYS_2M: AtomicU32 = AtomicU32::new(1);

pub(super) fn set_mode(mode: u32, sys2m: u32) -> bool {
    if mode > 1 {
        return false;
    }
    MANAGED_MODE.store(mode, Ordering::Relaxed);
    SYS_2M.store(u32::from(sys2m != 0), Ordering::Relaxed);
    true
}
