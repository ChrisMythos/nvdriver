//! Managed plan S4a's guard-token check ("a Rust guard-token type makes every PAGE_TREES access require pt_lock; a grep
//! test finds no unguarded access"): in the kernel's UVM node (`kernel/uvm_node.rs`, `kernel/uvm_managed.rs`,
//! `kernel/uvm_r620.rs`) the page trees are reached only through `trees(&mut PtGuard)` and the managed ranges only
//! through `ranges(&ManagedRead | &ManagedWrite)` / `ranges_mut(&mut ManagedWrite)`; the guards are made only by their
//! `lock()`, which takes the C lock (uvm_node.c), and released by `Drop`. The lock order itself is modelled in
//! `nv_rs_core::uvm::lock_order` (its tests).
use std::path::Path;

fn source(rel: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The code of `text` without `//` comments (doc comments name the statics).
fn code(text: &str) -> Vec<(usize, String)> {
    text.lines()
        .enumerate()
        .map(|(i, l)| (i + 1, l.split("//").next().unwrap_or("").to_string()))
        .collect()
}

/// The name of the function whose body holds line `at` (the closest `fn name` at or above it).
fn enclosing_fn(lines: &[(usize, String)], at: usize) -> String {
    for (n, l) in lines.iter().rev() {
        if *n > at {
            continue;
        }
        if let Some(i) = l.find("fn ") {
            let rest = &l[i + 3..];
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                return name;
            }
        }
    }
    String::new()
}

#[test]
fn page_trees_and_managed_ranges_are_reached_only_through_their_guards() {
    let files = [
        "kernel/uvm_node.rs",
        "kernel/uvm_managed.rs",
        "kernel/uvm_r620.rs",
    ];
    let mut seen_trees = 0;
    let mut seen_ranges = 0;
    let mut seen_vram_pool = 0;
    for f in files {
        let lines = code(&source(f));
        for (n, l) in &lines {
            for (name, allowed) in [
                ("PAGE_TREES", &["trees"][..]),
                ("MANAGED_RANGES", &["ranges", "ranges_mut"][..]),
                ("VRAM_POOL", &["vram_pool"][..]),
            ] {
                if !l.contains(name) {
                    continue;
                }
                if l.contains(&format!("static mut {name}")) {
                    continue;
                }
                let func = enclosing_fn(&lines, *n);
                assert!(
                    allowed.contains(&func.as_str()),
                    "{f}:{n}: {name} reached in `{func}` without its guard: {l}"
                );
                if name == "PAGE_TREES" {
                    seen_trees += 1;
                } else if name == "MANAGED_RANGES" {
                    seen_ranges += 1;
                } else {
                    seen_vram_pool += 1;
                }
            }
        }
    }
    // the accessors exist and are the only users
    assert_eq!(seen_trees, 1, "one PAGE_TREES access (in `trees`)");
    assert_eq!(
        seen_ranges, 2,
        "two MANAGED_RANGES accesses (`ranges`, `ranges_mut`)"
    );
    assert_eq!(seen_vram_pool, 1, "one VRAM_POOL access (in `vram_pool`)");
}

#[test]
fn the_accessors_take_their_guards_and_the_guards_take_their_locks() {
    let node = source("kernel/uvm_node.rs");
    for sig in [
        "fn trees(_g: &mut PtGuard) -> &mut KernelVec<SysmemPageTree>",
        "fn ranges<H: ManagedHeld>(_h: &H) -> &KernelVec<ManagedRange>",
        "fn ranges_mut(_w: &mut ManagedWrite) -> &mut KernelVec<ManagedRange>",
    ] {
        assert!(node.contains(sig), "missing `{sig}`");
    }
    let managed = source("kernel/uvm_managed.rs");
    assert!(
        managed.contains("fn vram_pool(_g: &mut VramPoolGuard) -> &mut VramPoolState"),
        "missing `vram_pool` guard accessor"
    );
    // each guard: a private field (made only by `lock`), the C lock in `lock`, the unlock in `Drop`
    for (guard, take, give) in [
        ("PtGuard", "nv_rs_uvm_pt_lock()", "nv_rs_uvm_pt_unlock()"),
        (
            "ManagedWrite",
            "nv_rs_uvm_managed_down_write()",
            "nv_rs_uvm_managed_up_write()",
        ),
        (
            "ManagedRead",
            "nv_rs_uvm_managed_down_read()",
            "nv_rs_uvm_managed_up_read()",
        ),
        (
            "BlockGuard",
            "nv_rs_uvm_block_lock(index)",
            "nv_rs_uvm_block_unlock(self.0)",
        ),
        (
            "VramPoolGuard",
            "nv_rs_uvm_vram_pool_lock_acquire()",
            "nv_rs_uvm_vram_pool_lock_release()",
        ),
    ] {
        let imp = node
            .find(&format!("impl {guard} {{"))
            .unwrap_or_else(|| panic!("no impl {guard}"));
        let body = &node[imp..imp + 400.min(node.len() - imp)];
        assert!(body.contains(take), "{guard}::lock does not call {take}");
        let drop_at = node
            .find(&format!("impl Drop for {guard} {{"))
            .unwrap_or_else(|| panic!("no Drop for {guard}"));
        let body = &node[drop_at..drop_at + 200.min(node.len() - drop_at)];
        assert!(body.contains(give), "{guard}'s Drop does not call {give}");
    }
    // nobody builds a guard but its `lock` (`Self { _held: () }`, four of them, all in uvm_node.rs)
    for (f, text) in [
        ("kernel/uvm_node.rs", node.clone()),
        ("kernel/uvm_managed.rs", managed),
        ("kernel/uvm_r620.rs", source("kernel/uvm_r620.rs")),
    ] {
        for lit in [
            "PtGuard { _held",
            "ManagedWrite { _held",
            "ManagedRead { _held",
            "VramPoolGuard { _held",
        ] {
            let n = text.matches(lit).count();
            assert_eq!(n, 0, "{f}: `{lit}` built outside its `lock`");
        }
        // a child module may name the tuple constructor: only the definition may
        let n = text.matches("BlockGuard(").count() - text.matches("struct BlockGuard(").count();
        assert_eq!(n, 0, "{f}: `BlockGuard(..)` built outside its `lock`");
        let n = text.matches("Self { _held: () }").count();
        let expected = if f == "kernel/uvm_node.rs" { 4 } else { 0 };
        assert_eq!(n, expected, "{f}: guards built");
    }
    let imp = node.find("impl BlockGuard {").expect("no impl BlockGuard");
    let block_impl = &node[imp..imp + 700.min(node.len() - imp)];
    assert!(
        block_impl.contains("nv_rs_uvm_block_trylock(index)"),
        "BlockGuard::try_lock does not call nv_rs_uvm_block_trylock(index)"
    );
    // the C side defines the locks (including S5 VramPool spinlock + params + NV_RS_SYSTEM_DFL_WQ,
    // S6 block trylock, and S7 FaultIntr raw spinlock, NrWork spinlock, and default-1 param)
    let c = source("../../kernel-open/nvidia/uvm_node.c");
    for def in [
        "static DECLARE_RWSEM(nv_rs_uvm_managed_sem);",
        "static struct mutex nv_rs_uvm_block_mutex[NV_RS_UVM_BLOCK_LOCKS];",
        "int nv_rs_uvm_block_trylock(u32 index)",
        "static DEFINE_MUTEX(nv_rs_uvm_pt_mutex);",
        "static DEFINE_RAW_SPINLOCK(nv_rs_uvm_r620_intr_lock);",
        "static DEFINE_SPINLOCK(nv_rs_uvm_r620_nr_lock);",
        "static DEFINE_SPINLOCK(nv_rs_uvm_vram_pool_lock);",
        "static unsigned int uvm_managed = 2;",
        "static unsigned int uvm_r620_vram_cap_mb = 4096;",
        "static unsigned int uvm_r620_fault_irq = 1;",
        "static DECLARE_DELAYED_WORK(nv_rs_uvm_r620_vram_refill_work, nv_rs_uvm_r620_vram_refill_work_fn);",
        "mod_delayed_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_uvm_r620_vram_refill_work, 0);",
        "queue_delayed_work(NV_RS_SYSTEM_DFL_WQ,",
        "cancel_delayed_work_sync(&nv_rs_uvm_r620_vram_refill_work);",
    ] {
        assert!(c.contains(def), "uvm_node.c lacks `{def}`");
    }
}

#[test]
fn the_fault_servicer_takes_no_global_lock() {
    // the poller's pass (`uvm_r620::poll` and what it reaches in `uvm_r620.rs`) never names the RM API node's lock,
    // nv_rs_uvm_lock or a runtime-worker request; its block service (`uvm_managed::service_fault`, and since stage S4b
    // the population it may run) neither, nor `managed_sem` for writing
    let r620 = source("kernel/uvm_r620.rs");
    let managed = source("kernel/uvm_managed.rs");
    let body = |text: &str, name: &str| -> String {
        let at = text
            .find(&format!("fn {name}("))
            .unwrap_or_else(|| panic!("no fn {name}"));
        let rest = &text[at..];
        let end = rest.find("\n}\n").unwrap_or(rest.len());
        rest[..end].to_string()
    };
    for (text, name) in [
        (&r620, "poll"),
        (&r620, "run_one_service_pass"),
        (&r620, "nr_pass"),
        (&r620, "irq_top"),
        (&r620, "irq_thread"),
        (&r620, "nr_service_only"),
        (&r620, "nr_peek_pending"),
        (&managed, "service_fault"),
        (&managed, "service_fault_block"),
        (&managed, "finish_fault_batch_maps"),
        (&managed, "pushed_only_invalidate"),
        // stage S4b: a lazy block's population on a GPU's first touch
        (&managed, "populate_counted"),
        (&managed, "populate_lazily"),
        // stage S5/S6: VRAM residency servicer, LRU eviction, cross-owner scrub, and migration executors never take
        // RM or global UVM locks
        (&managed, "s5_service_fault"),
        (&managed, "s5_service_fault_mask"),
        (&managed, "execute_make_resident_gpu"),
        (&managed, "execute_make_resident_gpu_inner"),
        (&managed, "execute_policy_sysmem_fault"),
        (&managed, "execute_make_resident_cpu"),
        (&managed, "try_evict_for_gpu"),
        (&managed, "execute_evict_victim_block"),
        (&managed, "ce_zero_full_vram_chunk"),
    ] {
        let b = body(text, name);
        for forbidden in [
            "rmapi_node_lock",
            "nv_rs_uvm_lock",
            "rm_control",
            "flush_gpu_tlb",
            "flush_tree_tlb",
            "ManagedWrite",
            "r620_flush_tlb",
            "uvm_vram_grant_2m",
            "uvm_vram_release_2m",
            "uvm_vram_quarantine_2m",
        ] {
            assert!(!b.contains(forbidden), "`{name}` names `{forbidden}`");
        }
    }
    // Stage S5: dedicated refill/release work item takes RmapiNode + leaf VramPool only, NEVER any UVM lock.
    let refill_body = body(&managed, "vram_refill_run");
    for forbidden in [
        "nv_rs_uvm_lock",
        "ManagedRead",
        "ManagedWrite",
        "BlockGuard",
        "PtGuard",
        "Svc::lock",
        "nv_rs_uvm_r620_fault_lock",
        "Producer::lock",
    ] {
        assert!(
            !refill_body.contains(forbidden),
            "`vram_refill_run` names `{forbidden}`"
        );
    }
    // It lets waiting programs go first after every hold but the last (`Step::YieldRmapiNode`).
    for unlock in [
        "nv_rs_rmapi_node_unlock()",
        "nv_rs_rmapi_node_unlock_to_waiters()",
    ] {
        assert_eq!(refill_body.matches(unlock).count(), 1, "{unlock}");
    }
    // Stage S5: RM VRAM OOM drain hooks and the one for freed memory run under caller's RmapiNode lock and take ONLY leaf
    // VramPool spinlock — NEVER re-locking RmapiNode or taking any UVM lock.
    for oom_fn in [
        "drain_pending_for_oom",
        "take_free_for_oom",
        "note_video_free",
        "note_pending_released_for_oom",
    ] {
        let oom_body = body(&managed, oom_fn);
        for forbidden in [
            "rmapi_node_lock",
            "nv_rs_uvm_lock",
            "ManagedRead",
            "ManagedWrite",
            "BlockGuard",
            "PtGuard",
            "Svc::lock",
            "nv_rs_uvm_r620_fault_lock",
            "Producer::lock",
        ] {
            assert!(
                !oom_body.contains(forbidden),
                "`{oom_fn}` names `{forbidden}`"
            );
        }
    }
    // Stage S5: UvmCh::Invalid quarantine runs under Producer -> VramPool ONLY, never taking RM or UVM locks.
    let quarantine_body = body(&managed, "vram_pool_quarantine_all");
    for forbidden in [
        "rmapi_node_lock",
        "nv_rs_uvm_lock",
        "ManagedRead",
        "ManagedWrite",
        "BlockGuard",
        "PtGuard",
        "uvm_vram_release_2m",
        "uvm_vram_quarantine_2m",
    ] {
        assert!(
            !quarantine_body.contains(forbidden),
            "`vram_pool_quarantine_all` names `{forbidden}`"
        );
    }
    // Hardirq top half must NEVER take sleeping locks, NrWork, or workqueue APIs;
    // lockless NR peek must NEVER touch FAULTS or FaultService;
    // NR-only service must NEVER call service_pass or r620_poll;
    // irq_thread must NEVER call blocking nr_work_stop / fault_poll_stop.
    let top_body = body(&r620, "irq_top");
    for forbidden in [
        "Svc::lock",
        "FAULTS",
        "nv_rs_uvm_r620_fault_lock",
        "nv_rs_uvm_r620_nr_",
        "nv_rs_uvm_r620_fault_poll",
    ] {
        assert!(
            !top_body.contains(forbidden),
            "`irq_top` names `{forbidden}`"
        );
    }
    let peek_body = body(&r620, "nr_peek_pending");
    for forbidden in ["FAULTS", "Svc::lock", "nv_rs_pci_"] {
        assert!(
            !peek_body.contains(forbidden),
            "`nr_peek_pending` names `{forbidden}`"
        );
    }
    let nr_svc_body = body(&r620, "nr_service_only");
    for forbidden in ["service_pass", "after_pass", "IntrLock"] {
        assert!(
            !nr_svc_body.contains(forbidden),
            "`nr_service_only` names `{forbidden}`"
        );
    }
    let thread_body = body(&r620, "irq_thread");
    for forbidden in [
        "nv_rs_uvm_r620_nr_work_stop",
        "nv_rs_uvm_r620_fault_poll_stop",
    ] {
        assert!(
            !thread_body.contains(forbidden),
            "`irq_thread` names `{forbidden}`"
        );
    }
    // Stage S6 regression guard: kernel UVM paths must use `is_vram_mode(...)` / `2..=MANAGED_MODE_MAX` instead of
    // hardcoding `== 3` (which silently disables VRAM pool activation / lazy trees / eviction in mode 4).
    let node = source("kernel/uvm_node.rs");
    for (f, text) in [
        ("kernel/uvm_node.rs", &node),
        ("kernel/uvm_r620.rs", &r620),
        ("kernel/uvm_managed.rs", &managed),
    ] {
        for bad in [
            "managed_mode() == 3",
            "uvm_managed::mode() == 3",
            "uvm_managed::mode() == 2 || uvm_managed::mode() == 3",
        ] {
            assert!(
                !text.contains(bad),
                "{f}: hardcodes `{bad}`; use `is_vram_mode` / `2..=MANAGED_MODE_MAX`"
            );
        }
    }
}

#[test]
fn r620_managed_and_fault_servicer_hooks_are_wired() {
    // Regression guard (Run 108 Kink #4): ensure R620 UvmCh/fault-buffer/channel-instance hooks
    // are never silently dropped during rebases (which downgrades uvm_managed=2..4 to eager
    // mode 1 and breaks >= 1 GiB managed mmap with -ENOMEM).
    let node = source("kernel/uvm_node.rs");
    for call in [
        "ga10x_uvmch::gpu_retained(",
        "uvm_r620::gpu_retained(",
        "uvm_managed::evict_owner_gpu_to_cpu(",
        "ga10x_uvmch::gpu_released(",
        "uvm_r620::channel_entered(",
        "uvm_r620::channel_released(",
        "uvm_r620::test_revoke_active(",
        "uvm_managed::revoke(",
        "uvm_r620::revoked(",
    ] {
        assert!(node.contains(call), "kernel/uvm_node.rs missing `{call}`");
    }
    let route = source("kernel/gsp_route.rs");
    for call in ["objs::channel_instance(", "uvm_r620::channel_retained("] {
        assert!(route.contains(call), "kernel/gsp_route.rs missing `{call}`");
    }
    let objs = source("kernel/ga10x_objects.rs");
    for needle in ["pub(crate) fn channel_instance(", "c.share = h_ctxshare;"] {
        assert!(
            objs.contains(needle),
            "kernel/ga10x_objects.rs missing `{needle}`"
        );
    }
    // Both engines that grant video memory ask UVM for some when there is none left. Without it the trait's defaults
    // answer, and programs get NO_MEMORY beside memory UVM only keeps ready.
    for file in ["kernel/rmapi_engine.rs", "kernel/ga10x_objects.rs"] {
        let engine = source(file);
        for call in [
            "uvm_node::r620_drain_pending_vram_for_oom(",
            "uvm_node::r620_take_free_vram_for_oom(",
            "uvm_node::r620_note_video_free(",
            "uvm_node::r620_note_pending_vram_released(",
        ] {
            assert!(engine.contains(call), "{file} missing `{call}`");
        }
    }

    // Regression guard (Run 109 Kink #4 VIDMEM PDB blocker): pushed UVM TLB invalidates and VA
    // cancels must carry per-tree PDB aperture (never hardcode SYSMEM) and flush posted BAR1 WC
    // VIDMEM page-table writes to FB before submitting `tlb_invalidate_all`.
    let uvmch = source("kernel/ga10x_uvmch.rs");
    let svc = source("src/uvm/r620_service.rs");
    let uch = source("src/gpu/uvm_channel.rs");
    assert!(
        !svc.contains("PDB_APERTURE: PhysAperture = PhysAperture::Sys"),
        "r620_service.rs must not hardcode PDB_APERTURE = PhysAperture::Sys"
    );
    assert!(
        !uch.contains("aperture: uvm_push::Aperture::Sys"),
        "uvm_channel.rs invalidate_pdb must not hardcode Aperture::Sys"
    );
    assert!(
        !uvmch.contains("aperture: Aperture::Sys"),
        "ga10x_uvmch.rs must not hardcode Aperture::Sys for PDB invalidation"
    );
    assert!(
        uvmch.contains("push_after_vid_fb_flush(") && uvmch.contains("flush_vid_pt("),
        "ga10x_uvmch.rs must flush posted BAR1 WC VIDMEM page tables to FB before pushed invalidates"
    );
    assert!(
        uvmch.contains("if !g.mem.bar1_hw_live()"),
        "ga10x_uvmch.rs flush_vid_pt must fail closed on removed / null-regs / suspend-DMA-revoked GPUs"
    );
}
