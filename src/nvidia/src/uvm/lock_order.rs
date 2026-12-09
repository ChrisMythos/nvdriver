//! The UVM node's lock order after the managed plan's stage S4a lock split (`nvdriver-work/notes/managed-plan.json`,
//! stage S4a "Lock split"), as data: every lock of the node and the R620 fault service with its rank, and every path of
//! the kernel side that takes more than one of them, step by step. The tests check the model: each path takes its
//! locks in rank order, the fault servicer never takes the RM API node's lock, `mmap_lock`, `nv_rs_uvm_lock` or the
//! runtime worker and never makes an RPC, no RPC is made under `managed_sem`, a block mutex, the page-tree lock, the
//! fault service mutex or the UVM channel's producer, and nothing that waits for the poller to stop holds a lock the
//! poller takes. The kernel side keeps to it by construction (`kernel/uvm_node.rs`'s guard types, `kernel/uvm_r620.rs`);
//! lockdep in the QEMU guest checks the real acquisitions where the guest kernel has it.
//!
//! The order (plan: "RM API, mmap_lock, nv_rs_uvm_lock, managed_sem, block mutex, then pt_lock, the UvmCh ring mutex and
//! the pool spinlock"), with the S3 fault service mutex where S3b put it (after `nv_rs_uvm_lock`):
//! RM API node lock -> `mmap_lock` -> `nv_rs_uvm_lock` -> fault service mutex -> `managed_sem` -> block mutex ->
//! `pt_lock` -> UVM channel producer -> DMA adapter `ctx->lock` -> CPU DMA table spinlock.
//!
//! Stock's order for the same objects (uvm_lock.h:30-470): `mmap_lock` (UVM_LOCK_ORDER_MMAP_LOCK) before the VA space
//! lock (UVM_LOCK_ORDER_VA_SPACE, `managed_sem` here), before a VA block's lock (UVM_LOCK_ORDER_VA_BLOCK), before the
//! page tree lock (UVM_LOCK_ORDER_PAGE_TREE), before a channel's pool lock (UVM_LOCK_ORDER_CHANNEL); the replayable
//! service lock (UVM_LOCK_ORDER_ISR) comes before the VA space lock, as the bottom half takes it first
//! (uvm_gpu_replayable_faults.c:2988-3000 then :2336).
#![forbid(unsafe_code)]

/// A lock of the UVM node, in rank order (`Lock as u8` is the rank).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Lock {
    /// `rmapi_node.c`'s node lock (the RM API lock).
    RmapiNode,
    /// The process's `mmap_lock` (`.mmap`, `vm_ops`, `.fault`).
    MmapLock,
    /// `nv_rs_uvm_lock` (uvm_node.c), every UVM ioctl, mmap and close.
    Uvm,
    /// `nv_rs_uvm_r620_fault_mutex`: the replayable and the non-replayable service (stock's two `service_lock`s, one
    /// mutex here).
    FaultService,
    /// `nv_rs_uvm_managed_sem` for reading (the servicer, CPU faults, migrate).
    ManagedRead,
    /// `nv_rs_uvm_managed_sem` for writing (mmap, close, page-tree create and destroy, release).
    ManagedWrite,
    /// One of the 64 hashed block mutexes.
    Block,
    /// `nv_rs_uvm_pt_mutex`: every reader and writer of `PAGE_TREES` and of a tree's pages.
    Pt,
    /// `nv_rs_uvm_kchan_mutex`: the UVM kernel channel's ring producer.
    Producer,
    /// The DMA adapter's per-GPU `ctx->lock` (the live work-submit token read).
    CtxLock,
    /// `nv_rs_uvm_cpu_dma_lock`, the CPU DMA table's spinlock.
    CpuDma,
    /// `nv_rs_uvm_r620_nr_lock` (normal `spinlock_t`, process/WQ only, NEVER hardirq): strict leaf lock
    /// gating `nr_work_armed` + `mod_delayed_work`/`queue_delayed_work` (managed plan S7, PREEMPT_RT-safe).
    NrWork,
    /// `nv_rs_uvm_r620_intr_lock` (`raw_spin_lock_irqsave`, hardirq + process/IRQ thread): strict leaf lock
    /// protecting R620 fault IRQ state and lock-free VF BAR0 interrupt accesses (managed plan S7).
    FaultIntr,
}

impl Lock {
    /// The rank: `managed_sem`'s two modes share one.
    pub const fn rank(self) -> u8 {
        match self {
            Lock::RmapiNode => 0,
            Lock::MmapLock => 1,
            Lock::Uvm => 2,
            Lock::FaultService => 3,
            Lock::ManagedRead | Lock::ManagedWrite => 4,
            Lock::Block => 5,
            Lock::Pt => 6,
            Lock::Producer => 7,
            Lock::CtxLock => 8,
            Lock::CpuDma => 9,
            Lock::NrWork => 10,
            Lock::FaultIntr => 11,
        }
    }
}

/// One step of a path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Take(Lock),
    Drop(Lock),
    /// An RPC to GSP-RM through the runtime worker (a control, an alloc, a free, the page-directory SET/UNSET).
    Rpc,
    /// A runtime-worker request that is not an RPC: the VF MMU invalidate the managed path falls back to when a pushed
    /// invalidate did not complete (`flush_tree_tlb_*` with `uvm_r620_kchan` below 2 or after a failed push). It waits
    /// on the RM request slot, which an RPC may hold.
    WorkerFallback,
    /// A push on the UVM kernel channel, waited for (takes and drops [`Lock::Producer`] itself).
    Push,
    /// `cancel_delayed_work_sync` of the fault poller: waits for a pass in progress.
    StopPoller,
    /// `nv_rs_irq_quiesce` / `nv_rs_irq_close`: disables the IRQ and calls `synchronize_irq`, waiting for
    /// `r620_irq_top` and `nv_rs_irq_thread` to drain (managed plan S7).
    QuiesceFaultIrq,
    /// `cancel_delayed_work_sync(&nv_rs_uvm_r620_nr_work)`: waits for an in-flight NR service pass (managed plan S7).
    StopNrWork,
}

/// A path of the kernel side and its steps.
#[derive(Clone, Copy, Debug)]
pub struct Path {
    pub name: &'static str,
    /// The fault servicer's own paths (the poller's passes, the kill work's packet hand-off).
    pub servicer: bool,
    pub steps: &'static [Step],
}

use Lock::*;
use Step::*;

/// Every path of the kernel side that takes more than one lock of [`Lock`] (`kernel/uvm_node.rs`, `uvm_managed.rs`,
/// `uvm_r620.rs`, `uvm_node.c`), in the order the code takes them.
pub const PATHS: &[Path] = &[
    Path {
        name: "replayable pass, mode 3 (nv_rs_uvm_r620_fault_work -> uvm_r620::poll -> service_fault)",
        servicer: true,
        steps: &[
            Take(FaultService),
            Push,
            Take(ManagedRead),
            Take(Pt),
            Drop(Pt),
            Take(Block),
            Take(Pt),
            Take(CpuDma),
            Drop(CpuDma),
            Drop(Pt),
            Push,
            Drop(Block),
            Drop(ManagedRead),
            Push,
            Drop(FaultService),
        ],
    },
    Path {
        name: "replayable pass, uvm_managed=2 (stage S4b: service_fault gives a lazy block its backing under the block \
               mutex, with the page-tree lock dropped, then maps it in the faulting tree)",
        servicer: true,
        steps: &[
            Take(FaultService),
            Push,
            Take(ManagedRead),
            Take(Pt),
            Drop(Pt),
            Take(Block),
            // the tree re-checked and the block's completeness read
            Take(Pt),
            Drop(Pt),
            // populate_lazily: zeroed chunks, no lock of this model taken
            Take(Pt),
            Take(CpuDma),
            Drop(CpuDma),
            Drop(Pt),
            Push,
            Drop(Block),
            Drop(ManagedRead),
            Push,
            Drop(FaultService),
        ],
    },
    Path {
        name: "non-replayable pass, mode 3 (uvm_r620::poll -> nr_pass -> service_fault, CHRAM clear)",
        servicer: true,
        steps: &[
            Take(FaultService),
            Take(ManagedRead),
            Take(Pt),
            Drop(Pt),
            Take(Block),
            Take(Pt),
            Drop(Pt),
            Push,
            Drop(Block),
            Drop(ManagedRead),
            Drop(FaultService),
        ],
    },
    Path {
        name: "kill work (nv_rs_uvm_r620_kill_work: REPORT_NON_REPLAYABLE_FAULT for a fatal non-replayable fault, the \
               channel checked in the instance table and RM's channel records under the service mutex first)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            Take(FaultService),
            Drop(FaultService),
            Rpc,
            Drop(RmapiNode),
        ],
    },
    Path {
        name: ".mmap of a managed range (nv_rs_uvm_mmap -> managed_map_cpu_gpu; a merge's invalidate mid-way)",
        servicer: false,
        steps: &[
            Take(MmapLock),
            Take(Uvm),
            Take(ManagedWrite),
            Take(Pt),
            Take(CpuDma),
            Drop(CpuDma),
            Drop(Pt),
            Push,
            WorkerFallback,
            Take(Pt),
            Drop(Pt),
            Push,
            WorkerFallback,
            Drop(ManagedWrite),
            Drop(Uvm),
            Drop(MmapLock),
        ],
    },
    Path {
        name: ".mmap of a managed range, uvm_managed=2 (stage S4b: the owner's GPUs asked whether they service faults \
               before managed_sem, uvm_r620::tree_service; a lazy range gets the block table only)",
        servicer: false,
        steps: &[
            Take(MmapLock),
            Take(Uvm),
            // eligible + owner_gpus
            Take(Pt),
            Drop(Pt),
            Take(Pt),
            Drop(Pt),
            // tree_service: the fault service mutex, then the UVM channel's producer
            Take(FaultService),
            Drop(FaultService),
            Take(Producer),
            Drop(Producer),
            Take(ManagedWrite),
            Take(Pt),
            Drop(Pt),
            Drop(ManagedWrite),
            Drop(Uvm),
            Drop(MmapLock),
        ],
    },
    Path {
        name: "vm_ops->close / ->open split failure (managed_unmap_range, managed_unmap)",
        servicer: false,
        steps: &[
            Take(MmapLock),
            Take(Uvm),
            Take(ManagedWrite),
            Take(Pt),
            Drop(Pt),
            Push,
            WorkerFallback,
            Take(CpuDma),
            Drop(CpuDma),
            Drop(ManagedWrite),
            Drop(Uvm),
            Drop(MmapLock),
        ],
    },
    Path {
        name: "CPU fault, mode 3 (.fault / .page_mkwrite without nv_rs_uvm_lock)",
        servicer: false,
        steps: &[
            Take(MmapLock),
            Take(ManagedRead),
            Take(Block),
            Drop(Block),
            Drop(ManagedRead),
            Drop(MmapLock),
        ],
    },
    Path {
        name: "CPU fault, modes 0-2 (.fault / .page_mkwrite under nv_rs_uvm_lock)",
        servicer: false,
        steps: &[
            Take(MmapLock),
            Take(Uvm),
            Take(ManagedRead),
            Take(Block),
            Drop(Block),
            Drop(ManagedRead),
            Drop(Uvm),
            Drop(MmapLock),
        ],
    },
    Path {
        name: "UVM_REGISTER_GPU_VASPACE (create_gpu_va_space: alloc_tree, H4 map_into_new_tree)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            Take(Uvm),
            Take(ManagedWrite),
            Take(Pt),
            Drop(Pt),
            Take(Pt),
            Take(CpuDma),
            Drop(CpuDma),
            Drop(Pt),
            Push,
            WorkerFallback,
            Take(Pt),
            Drop(Pt),
            Drop(ManagedWrite),
            Take(Pt),
            Drop(Pt),
            Rpc,
            Push,
            Drop(Uvm),
            Drop(RmapiNode),
        ],
    },
    Path {
        name: "UVM_REGISTER_GPU_VASPACE, uvm_managed=2 (stage S4b: the GPU asked first; lazy ranges populated and \
               mapped for a GPU that does not service faults, map_into_new_tree)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            Take(Uvm),
            Take(FaultService),
            Drop(FaultService),
            Take(Producer),
            Drop(Producer),
            Take(ManagedWrite),
            Take(Pt),
            Drop(Pt),
            // populate_lazily under managed_sem for writing, then map_range_into
            Take(Pt),
            Take(CpuDma),
            Drop(CpuDma),
            Drop(Pt),
            Push,
            WorkerFallback,
            Take(Pt),
            Drop(Pt),
            Drop(ManagedWrite),
            Take(Pt),
            Drop(Pt),
            Rpc,
            Push,
            Drop(Uvm),
            Drop(RmapiNode),
        ],
    },
    Path {
        name: "UVM_UNREGISTER_GPU_VASPACE (destroy_gpu_va_space: detach under write, flush, UNSET, free under write)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            Take(Uvm),
            Take(ManagedWrite),
            Take(Pt),
            Drop(Pt),
            Drop(ManagedWrite),
            // tree_destroyed: the channels leave the table, the non-replayable queue is drained (another VA space's
            // fault serviced as the poller would: managed_sem read, block, pt_lock, the MAP invalidate), then the
            // replayable flush (uvm_va_space.c:2049-2061)
            Take(FaultService),
            Take(ManagedRead),
            Take(Pt),
            Drop(Pt),
            Take(Block),
            Take(Pt),
            Drop(Pt),
            Push,
            Drop(Block),
            Drop(ManagedRead),
            Push,
            Drop(FaultService),
            Rpc,
            Push,
            WorkerFallback,
            Take(ManagedWrite),
            Take(Pt),
            Drop(Pt),
            Drop(ManagedWrite),
            Drop(Uvm),
            Drop(RmapiNode),
        ],
    },
    Path {
        name: "UVM_MIGRATE to a GPU, SET_ACCESSED_BY (managed_prefetch_gpu; a block's 2 MiB merge mid-way)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            Take(Uvm),
            Take(ManagedRead),
            Take(Block),
            Take(Pt),
            Take(CpuDma),
            Drop(CpuDma),
            Drop(Pt),
            Push,
            WorkerFallback,
            Take(Pt),
            Drop(Pt),
            Drop(Block),
            Take(Pt),
            Drop(Pt),
            Push,
            WorkerFallback,
            Drop(ManagedRead),
            Drop(Uvm),
            Drop(RmapiNode),
        ],
    },
    Path {
        name: "UVM_MIGRATE to the CPU, uvm_managed=2 (stage S4b, managed_populate_cpu: each lazy block populated under \
               its mutex)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            Take(Uvm),
            Take(ManagedRead),
            Take(Block),
            Drop(Block),
            Drop(ManagedRead),
            Drop(Uvm),
            Drop(RmapiNode),
        ],
    },
    Path {
        name: "UVM_MIGRATE to the CPU with uvm_r620_test_revoke=1 (managed_unmap_gpu: revoke, pushed only)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            Take(Uvm),
            Take(ManagedRead),
            Take(Block),
            Take(Pt),
            Drop(Pt),
            Push,
            Drop(Block),
            Drop(ManagedRead),
            Drop(Uvm),
            Drop(RmapiNode),
        ],
    },
    Path {
        name: "UVM_REGISTER_CHANNEL / channel release (the instance table; every channel's release drains the \
               non-replayable queue, a GR channel's also flushes the replayable buffer, uvm_va_space.c:2049-2061; a \
               registration runs the flush an RM free left owed first)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            Take(Uvm),
            Take(Pt),
            Drop(Pt),
            Take(FaultService),
            // the non-replayable drain (`nr_pass` until empty): what the poller's non-replayable pass takes
            Take(ManagedRead),
            Take(Pt),
            Drop(Pt),
            Take(Block),
            Take(Pt),
            Drop(Pt),
            Push,
            Drop(Block),
            Drop(ManagedRead),
            // the GR channel's replayable flush (a replay START pushed)
            Push,
            Drop(FaultService),
            Drop(Uvm),
            Drop(RmapiNode),
        ],
    },
    Path {
        name: "RM free of a channel or of its client (gsp_route / r620_freed -> ga10x_objects::obj_free / client_free \
               -> uvm_r620::rm_freed: the table entry and its kills go; the flush is left owed to the next \
               UVM_REGISTER_CHANNEL or channel release)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            // GSP-RM's free, confirmed before the kernel-side state goes
            Rpc,
            Take(FaultService),
            Drop(FaultService),
            Drop(RmapiNode),
        ],
    },
    Path {
        name: "external, channel-resource and semaphore-pool mappings (map_external, map_channel_resource, ...)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            Take(Uvm),
            Take(Pt),
            Take(CpuDma),
            Drop(CpuDma),
            Drop(Pt),
            WorkerFallback,
            Rpc,
            Drop(Uvm),
            Drop(RmapiNode),
        ],
    },
    Path {
        name: "UVM file release (free the owner's ranges, then the poller stop and UNREGISTERs at the GPU's last release)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            Take(Uvm),
            Take(ManagedWrite),
            Take(Pt),
            Drop(Pt),
            Push,
            WorkerFallback,
            Drop(ManagedWrite),
            StopPoller,
            Take(FaultService),
            Drop(FaultService),
            Rpc,
            Drop(Uvm),
            Drop(RmapiNode),
        ],
    },
    Path {
        name: "R620 session end on the runtime worker (r620_unpublish: poller stopped, UNREGISTERs owed)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            StopPoller,
            Take(FaultService),
            Drop(FaultService),
            Take(Producer),
            Drop(Producer),
            Drop(RmapiNode),
        ],
    },
    // ---- managed plan S7: hardware fault-buffer interrupt delivery (`uvm_r620_fault_irq=1`) ----
    Path {
        name: "r620_fault_top_half (hardirq top half: FaultIntr leaf only, zero sleeping locks)",
        servicer: true,
        steps: &[Take(FaultIntr), Drop(FaultIntr)],
    },
    Path {
        name: "r620_fault_irq_thread (threaded BH: FaultService -> service_pass/nr_pass -> FaultIntr unmask/rearm)",
        servicer: true,
        steps: &[
            Take(FaultService),
            Take(FaultIntr),
            Drop(FaultIntr),
            Push,
            Take(ManagedRead),
            Take(Pt),
            Drop(Pt),
            Take(Block),
            Take(Pt),
            Take(CpuDma),
            Drop(CpuDma),
            Drop(Pt),
            Push,
            Drop(Block),
            Drop(ManagedRead),
            Push,
            Take(FaultIntr),
            Drop(FaultIntr),
            Drop(FaultService),
        ],
    },
    Path {
        name: "r620_fault_irq_thread_storm_fallback (threaded BH storm trip: drops FaultIntr & FaultService, then non-blocking nr_work_disarm under NrWork)",
        servicer: true,
        steps: &[
            Take(FaultService),
            Take(FaultIntr),
            Drop(FaultIntr),
            Drop(FaultService),
            Take(NrWork),
            Drop(NrWork),
        ],
    },
    Path {
        name: "r620_nr_work_service (dedicated nv_rs_uvm_r620_nr_work: nr_service_only under FaultService, then requeue under NrWork)",
        servicer: true,
        steps: &[
            Take(FaultService),
            Take(ManagedRead),
            Take(Pt),
            Drop(Pt),
            Take(Block),
            Take(Pt),
            Take(CpuDma),
            Drop(CpuDma),
            Drop(Pt),
            Push,
            Drop(Block),
            Drop(ManagedRead),
            Drop(FaultService),
            Take(NrWork),
            Drop(NrWork),
        ],
    },
    Path {
        name: "r620_fault_irq_register (register_if_ready with uvm_r620_fault_irq=1: publish under FaultIntr, prepare/arm IRQ, start nr_work)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            Take(Uvm),
            Rpc,
            Take(FaultService),
            Drop(FaultService),
            Rpc,
            Take(FaultIntr),
            Drop(FaultIntr),
            Take(NrWork),
            Drop(NrWork),
            Drop(Uvm),
            Drop(RmapiNode),
        ],
    },
    Path {
        name: "r620_fault_irq_flush_locked (channel_entered / channel_released / tree_destroyed: FaultIrqMaskGuard pause/resume around buffer_flush)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            Take(Uvm),
            Take(FaultService),
            Take(FaultIntr),
            Drop(FaultIntr),
            Push,
            Take(FaultIntr),
            Drop(FaultIntr),
            Drop(FaultService),
            Drop(Uvm),
            Drop(RmapiNode),
        ],
    },
    Path {
        name: "r620_fault_irq_before_channel_destroy (last UVM release before UVM channel destroy: mask leaf, quiesce/close IRQ, stop nr_work & poller)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            Take(Uvm),
            Take(FaultIntr),
            Drop(FaultIntr),
            QuiesceFaultIrq,
            Take(NrWork),
            Drop(NrWork),
            StopNrWork,
            StopPoller,
            Drop(Uvm),
            Drop(RmapiNode),
        ],
    },
    Path {
        name: "r620_fault_irq_release_lost (release_buffer(g, 2) on lost UVM channel: idempotent IRQ quiesce/close + nr_work_stop before UNREGISTER RPCs)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            Take(Uvm),
            Take(FaultService),
            Drop(FaultService),
            Take(FaultIntr),
            Drop(FaultIntr),
            QuiesceFaultIrq,
            Take(NrWork),
            Drop(NrWork),
            StopNrWork,
            StopPoller,
            Take(FaultService),
            Drop(FaultService),
            Rpc,
            Rpc,
            Drop(Uvm),
            Drop(RmapiNode),
        ],
    },
    Path {
        name: "r620_fault_irq_session_end (r620_unpublish: mask leaf, quiesce/close IRQ, stop nr_work & poller, mark owed under FaultService)",
        servicer: false,
        steps: &[
            Take(RmapiNode),
            Take(FaultIntr),
            Drop(FaultIntr),
            QuiesceFaultIrq,
            Take(NrWork),
            Drop(NrWork),
            StopNrWork,
            StopPoller,
            Take(FaultService),
            Drop(FaultService),
            Drop(RmapiNode),
        ],
    },
    Path {
        name: "r620_gsp_nr_kick (gsp_bringup::log_r620_incoming on GMCAPI 0x80040001 / RPC 0x1005: NrWork leaf only, zero sleeping UVM locks)",
        servicer: false,
        steps: &[Take(NrWork), Drop(NrWork)],
    },
];

/// Why a path breaks the order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Violation {
    /// Step `at` takes a lock whose rank is not above every lock held.
    OutOfOrder { at: usize },
    /// Step `at` drops a lock the path does not hold.
    NotHeld { at: usize },
    /// The path ends holding locks.
    Leaked,
    /// Step `at` is an RPC under a lock that must not wait for one.
    RpcUnder { at: usize, lock: Lock },
    /// Step `at` is a runtime-worker request under a block mutex, the page-tree lock, the fault service mutex or the
    /// producer.
    WorkerUnder { at: usize, lock: Lock },
    /// Step `at` of a servicer path takes a lock the servicer must never take, or waits for an RPC or the worker.
    ServicerTakes { at: usize },
    /// Step `at` waits for the poller to stop while holding a lock the poller takes.
    StopUnder { at: usize, lock: Lock },
}

/// The locks no RPC may be made under (plan S4a: "No GSP-RM RPC is made under managed_sem or a block mutex"; the
/// page-tree lock, the service mutex and the producer are leaves or the servicer's own).
const fn no_rpc_under(l: Lock) -> bool {
    matches!(
        l,
        ManagedRead
            | ManagedWrite
            | Block
            | Pt
            | FaultService
            | Producer
            | CtxLock
            | CpuDma
            | NrWork
            | FaultIntr
    )
}

/// The locks a runtime-worker request may not be made under: the servicer waits for the page-tree lock on every fault
/// and holds the service mutex for its pass, so a worker stuck behind an RPC that waits for a faulting TSG would wait
/// for the servicer through them. `managed_sem` and a block mutex are allowed: in mode 3 the managed path's
/// invalidates are pushed (`uvm_r620_kchan=2` is required), so the fallback runs only after the UVM kernel channel
/// failed, when the servicer has stopped servicing (`lost`: it never waits for either again); in modes 0-2 there is
/// no servicer to wait.
const fn no_worker_under(l: Lock) -> bool {
    matches!(
        l,
        Pt | FaultService | Producer | CtxLock | CpuDma | NrWork | FaultIntr
    )
}

/// The locks the poller / IRQ servicer / NR worker take: nothing that waits for them to stop may hold one.
const fn poller_takes(l: Lock) -> bool {
    matches!(
        l,
        FaultService | ManagedRead | Block | Pt | Producer | CtxLock | CpuDma | NrWork | FaultIntr
    )
}

/// The first violation of `p`, if any.
pub fn check(p: &Path) -> Option<Violation> {
    let mut held: [Option<Lock>; 16] = [None; 16];
    let mut n = 0usize;
    for (at, s) in p.steps.iter().enumerate() {
        match *s {
            Take(l) => {
                if p.servicer && matches!(l, RmapiNode | MmapLock | Uvm | ManagedWrite) {
                    return Some(Violation::ServicerTakes { at });
                }
                if held[..n].iter().flatten().any(|h| h.rank() >= l.rank()) {
                    return Some(Violation::OutOfOrder { at });
                }
                held[n] = Some(l);
                n += 1;
            }
            Drop(l) => {
                let Some(i) = held[..n].iter().rposition(|h| *h == Some(l)) else {
                    return Some(Violation::NotHeld { at });
                };
                held.copy_within(i + 1..n, i);
                n -= 1;
                held[n] = None;
            }
            Rpc => {
                if p.servicer {
                    return Some(Violation::ServicerTakes { at });
                }
                if let Some(lock) = held[..n]
                    .iter()
                    .flatten()
                    .copied()
                    .find(|l| no_rpc_under(*l))
                {
                    return Some(Violation::RpcUnder { at, lock });
                }
            }
            WorkerFallback => {
                if p.servicer {
                    return Some(Violation::ServicerTakes { at });
                }
                if let Some(lock) = held[..n]
                    .iter()
                    .flatten()
                    .copied()
                    .find(|l| no_worker_under(*l))
                {
                    return Some(Violation::WorkerUnder { at, lock });
                }
            }
            Push => {
                if held[..n]
                    .iter()
                    .flatten()
                    .any(|h| h.rank() >= Producer.rank())
                {
                    return Some(Violation::OutOfOrder { at });
                }
            }
            StopPoller | QuiesceFaultIrq | StopNrWork => {
                if p.servicer {
                    return Some(Violation::ServicerTakes { at });
                }
                if let Some(lock) = held[..n]
                    .iter()
                    .flatten()
                    .copied()
                    .find(|l| poller_takes(*l))
                {
                    return Some(Violation::StopUnder { at, lock });
                }
            }
        }
    }
    if n != 0 {
        return Some(Violation::Leaked);
    }
    None
}

/// The pairs `(a, b)` some path takes `b` while holding `a`: the order graph the paths make, for the cycle check.
pub fn edges(out: &mut [[bool; 12]; 12]) {
    for p in PATHS {
        let mut held: [Option<Lock>; 16] = [None; 16];
        let mut n = 0usize;
        for s in p.steps {
            match *s {
                Take(l) => {
                    for h in held[..n].iter().flatten() {
                        out[h.rank() as usize][l.rank() as usize] = true;
                    }
                    if n < held.len() {
                        held[n] = Some(l);
                        n += 1;
                    }
                }
                Drop(l) => {
                    if let Some(i) = held[..n].iter().rposition(|h| *h == Some(l)) {
                        held.copy_within(i + 1..n, i);
                        n -= 1;
                        held[n] = None;
                    }
                }
                Push => {
                    for h in held[..n].iter().flatten() {
                        out[h.rank() as usize][Producer.rank() as usize] = true;
                    }
                }
                _ => {}
            }
        }
    }
}
