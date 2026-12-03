//! Tests of `lock_order` (managed plan S4a's lock-order model): every modelled path of the kernel side keeps the order
//! and the RPC / worker / poller rules, the paths together make no cycle, and the checker catches each kind of
//! violation. The guard-token side (no unguarded `PAGE_TREES` or `MANAGED_RANGES` access) is
//! `tests/uvm_lock_guards.rs`.
extern crate std;

use super::lock_order::*;
use super::r620_service::{poller_safe, Lock as SvcLock};

#[test]
fn every_path_keeps_the_order_and_the_rules() {
    for p in PATHS {
        assert_eq!(check(p), None, "{}", p.name);
    }
}

#[test]
fn the_paths_make_no_cycle() {
    let mut e = [[false; 10]; 10];
    edges(&mut e);
    // an edge always goes up in rank, so a cycle is impossible; check it outright, and that no lock is taken under
    // itself (a second block mutex under one, a recursive rwsem)
    for (a, row) in e.iter().enumerate() {
        for (b, &on) in row.iter().enumerate() {
            if on {
                assert!(a < b, "edge {a} -> {b} goes down");
            }
        }
    }
    // the edges the plan names exist: managed_sem before a block, a block before the page-tree lock, a block before the
    // producer (the servicer's invalidate under the block), the fault service before managed_sem; the page-tree lock
    // is a leaf of the UVM node (only the DMA table's spinlock under it)
    assert!(e[Lock::ManagedRead.rank() as usize][Lock::Block.rank() as usize]);
    assert!(e[Lock::Block.rank() as usize][Lock::Pt.rank() as usize]);
    assert!(e[Lock::Block.rank() as usize][Lock::Producer.rank() as usize]);
    assert!(e[Lock::FaultService.rank() as usize][Lock::ManagedRead.rank() as usize]);
    for (b, &on) in e[Lock::Pt.rank() as usize].iter().enumerate() {
        if on {
            assert_eq!(b, Lock::CpuDma.rank() as usize);
        }
    }
}

#[test]
fn the_servicer_paths_take_only_what_the_poller_may() {
    for p in PATHS.iter().filter(|p| p.servicer) {
        for s in p.steps {
            match *s {
                Step::Take(l) => assert!(
                    matches!(
                        l,
                        Lock::FaultService
                            | Lock::ManagedRead
                            | Lock::Block
                            | Lock::Pt
                            | Lock::Producer
                            | Lock::CtxLock
                            | Lock::CpuDma
                    ),
                    "{}: {l:?}",
                    p.name
                ),
                Step::Rpc | Step::WorkerFallback | Step::StopPoller => panic!("{}: {s:?}", p.name),
                _ => {}
            }
        }
    }
    // the servicer's `ServiceIo::TAKES` vocabulary agrees: managed_sem for reading, a block, the page-tree lock and
    // the producer are poller-safe; managed_sem for writing, the node, UVM and the worker are not
    assert!(poller_safe(&[
        SvcLock::ManagedRead,
        SvcLock::Block,
        SvcLock::Pt,
        SvcLock::Producer
    ]));
    for l in [
        SvcLock::ManagedWrite,
        SvcLock::RmapiNode,
        SvcLock::Uvm,
        SvcLock::Worker,
        SvcLock::Service,
    ] {
        assert!(!poller_safe(&[l]), "{l:?}");
    }
}

#[test]
fn the_checker_catches_each_violation() {
    use Lock::*;
    use Step::*;
    let bad = |steps: &'static [Step], servicer: bool| {
        check(&Path {
            name: "bad",
            servicer,
            steps,
        })
    };
    assert_eq!(
        bad(&[Take(Pt), Take(Block), Drop(Block), Drop(Pt)], false),
        Some(Violation::OutOfOrder { at: 1 })
    );
    assert_eq!(
        bad(&[Take(Block), Take(Block)], false),
        Some(Violation::OutOfOrder { at: 1 })
    );
    assert_eq!(
        bad(&[Take(ManagedWrite), Rpc, Drop(ManagedWrite)], false),
        Some(Violation::RpcUnder {
            at: 1,
            lock: ManagedWrite
        })
    );
    assert_eq!(
        bad(&[Take(Block), Rpc, Drop(Block)], false),
        Some(Violation::RpcUnder { at: 1, lock: Block })
    );
    assert_eq!(
        bad(&[Take(Pt), WorkerFallback, Drop(Pt)], false),
        Some(Violation::WorkerUnder { at: 1, lock: Pt })
    );
    assert_eq!(
        bad(&[Take(FaultService), Take(Uvm)], true),
        Some(Violation::ServicerTakes { at: 1 })
    );
    assert_eq!(
        bad(&[Take(FaultService), Rpc, Drop(FaultService)], true),
        Some(Violation::ServicerTakes { at: 1 })
    );
    assert_eq!(
        bad(&[Take(FaultService), Take(ManagedWrite)], true),
        Some(Violation::ServicerTakes { at: 1 })
    );
    assert_eq!(
        bad(&[Take(ManagedRead), StopPoller, Drop(ManagedRead)], false),
        Some(Violation::StopUnder {
            at: 1,
            lock: ManagedRead
        })
    );
    assert_eq!(
        bad(&[Take(Producer), Push, Drop(Producer)], false),
        Some(Violation::OutOfOrder { at: 1 })
    );
    assert_eq!(bad(&[Drop(Pt)], false), Some(Violation::NotHeld { at: 0 }));
    assert_eq!(bad(&[Take(Pt)], false), Some(Violation::Leaked));
    // a runtime-worker fallback under managed_sem for writing or a block is allowed (mode 3 pushes; the fallback runs
    // only after the UVM kernel channel failed, when the servicer has stopped)
    assert_eq!(
        bad(
            &[
                Take(ManagedWrite),
                WorkerFallback,
                Take(Block),
                WorkerFallback,
                Drop(Block),
                Drop(ManagedWrite)
            ],
            false
        ),
        None
    );
}
