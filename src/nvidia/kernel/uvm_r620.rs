//! The R620 GPU's replayable MMU fault buffer, managed plan stage S3 (`nvdriver-work/notes/managed-plan.json`), behind
//! the module parameter `uvm_r620_faults` (uvm_node.c, default 0: nothing here runs, the module behaves as without it).
//! - Mode 1 (step S3a): a probe at the session's first UVM_REGISTER_GPU of the R620 GPU ([`gpu_retained`]), and klog
//!   notes of the instance fields every retained channel reports ([`channel_retained`]). Nothing is registered and the
//!   CPU writes no register.
//! - Mode 2 (step S3b): the probe as in mode 1, then, once the UVM kernel channel (`ga10x_uvmch`) is Ready, the buffer
//!   registered with GSP-RM and serviced cancel-only by a poller ([`poll`]), until the GPU's last UVM release or the
//!   session's end unregisters it.
//! - Mode 3 (managed plan stage S4a; needs `uvm_managed=1` and `uvm_r620_kchan=2`, else it runs as 2, [`resolve_mode`]):
//!   mode 2 plus servicing. A replayable fault inside a live managed block of the faulting VA space's owner gets that
//!   block mapped in that tree (`uvm_managed::service_fault`: `managed_sem` for reading, the block's mutex, the
//!   page-tree lock, a pushed MAP invalidate) and is replayed; everything else is cancelled as in mode 2. The
//!   non-replayable client shadow buffer is registered too ([`nr_register`], REGISTER_CLIENT_SHADOW_FAULT_BUFFER
//!   0x20800a9d) and polled in the same pass ([`nr_pass`]): a CE or PBDMA fault in a managed block is serviced the same
//!   way and its channel cleared through its CHRAM register and the runlist doorbell (lock-free BAR0); a fatal one is
//!   handed to RM from the kill work ([`kill_pending`], REPORT_NON_REPLAYABLE_FAULT), once per channel and only while
//!   the channel is still entered and RM still has it; one whose VA space is being destroyed is ignored. The debug hook
//!   `uvm_r620_test_revoke=1` makes UVM_MIGRATE to the CPU clear the GPU's PTEs ([`test_revoke_active`]).
//!
//! The probe (`nv_rs_core::uvm::r620_faults::probe`) sends what stock CPU-RM sends on GSP-RM's internal client and
//! subdevice before a replayable buffer exists: `NV2080_CTRL_CMD_INTERNAL_GMMU_GET_STATIC_INFO` (kern_gmmu.c:165-191;
//! the replayable buffer's size, unknown U3) and `NV2080_CTRL_CMD_INTERNAL_INTR_GET_KERNEL_TABLE` (intr.c:1089-1154,
//! 0x850 bytes, the 620 sizeof; the replayable fault engine's interrupt vector, U11). The first is not read-only on
//! the GPU: GSP-RM's handler (kern_gmmu.c:3171-3197) does the `_SET_DEFAULT` read-modify-write of both fault buffers'
//! `MMU_FAULT_BUFFER_SIZE` registers (kern_gmmu.c:3181-3186, kern_gmmu_tu102.c:548-566), the non-replayable buffer
//! GSP-RM owns and runs included. Stock CPU-RM triggers the same write once per GSP boot (kern_gmmu.c:165-191); R620
//! bring-up never sends this control, so here it happens once per R620 session, at the first UVM_REGISTER_GPU, with
//! the scrubber's and the UVM channel's CE channels already running. Then it reads the VF registers stock CPU-RM
//! hands to UVM for the replayable buffer (`kgmmuGetFaultRegisterMappings_TU102`, kern_gmmu_tu102.c:188-232, AD102's
//! mapping per g_kern_gmmu_nvoc.c:721-733): GET(1) 0xB83028, PUT(1) 0xB8302C, PAGE_FAULT_CTRL 0xB83070, and the leaf
//! register and its enable of that vector (tu102 dev_vm.h:54-113), with the lock-free BAR0 helper the poller uses
//! (U5). The GV100 PFB PRI fault registers (0x100e2c..) are never touched.
//!
//! Mode 2 (`nv_rs_core::uvm::r620_service`):
//! - Registration ([`register_if_ready`]), at a UVM_REGISTER_GPU once the UVM kernel channel is Ready, as stock's
//!   `nvUvmInterfaceInitFaultInfo` at UVM's GPU init: the buffer of the probe's size (at most 256 4 KiB pages,
//!   CPU-cached system memory with a DMA mapping per page, kern_gmmu.c:1033-1039, 1066-1124), REGISTER 0x20800a9b with
//!   its 2064-byte parameters on the heap and on GSP-RM's internal client and subdevice (kern_gmmu.c:1218-1318,
//!   ctrl2080internal.h:1811-1841; hClient the UVM kernel client, hObject a reserved handle: stock passes its
//!   MMU_FAULT_BUFFER object's handles as data and never sends that object to GSP-RM, mmu_fault_buffer.c:34-70), then
//!   UVM's `fault_buffer_reinit_replayable_faults` (GET, PUT, prefetch faults enabled; uvm_gpu_replayable_faults.c:
//!   120-136, 215-216) and the poller started.
//! - The poller (`nv_rs_uvm_r620_fault_work`, uvm_node.c): a delayed work for the registration's whole life, requeued
//!   at once while a pass fetched entries, after a 20-30 us sleep in the work item while the last pass that fetched any
//!   ended less than 2 ms ago, else after one jiffy (`nv_rs_core::uvm::r620_poll`, a bounded deviation); stock's bottom
//!   half runs when the interrupt's top half finds faults pending (uvm_gpu_isr.c:86-120), this driver owns no
//!   interrupt (U11). Each pass ([`poll`]) holds the fault service mutex (stock's replayable `service_lock`) and runs
//!   `r620_service::service_pass`: GET/PUT and PAGE_FAULT_CTRL through lock-free BAR0 accesses, the cancels and
//!   replays pushed on the UVM kernel channel (`ga10x_uvmch::push_live`). It takes no RM API node lock, no
//!   `nv_rs_uvm_lock` and no runtime-worker request.
//! - The instance table ([`channel_entered`] / [`channel_released`] / [`tree_destroyed`]): each retained channel with
//!   the PDB of its GPU VA space's tree, keyed by its token; a GR channel's release flushes the buffer before its entry
//!   is gone for good (`uvm_deferred_free_object_channel`, uvm_va_space.c:2043-2066); a VA space whose tree goes with
//!   channels still entered drops them and flushes first (stock's order at a GPU VA space's teardown: stop the
//!   channels, flush their faults, UNSET_PAGE_DIRECTORY, destroy the tree; `va_space::remove_gpu_va_space` keeps it).
//!   Mode 3 drains the non-replayable queue at every release too (all engines, uvm_va_space.c:2049-2054). A channel
//!   RM frees while it is still entered ([`rm_freed`]: no retainer here, and a process's RM file often closes before
//!   its UVM file) leaves the table at once, with its queued kills; the flush it owes runs before the next channel is
//!   entered.
//! - Unregistration: at the GPU's last UVM release ([`before_channel_destroy`], [`last_release`]: the poller stopped
//!   before the UVM channel goes, prefetch faults enabled again, UNREGISTER 0x20800a9c with no parameters after, as
//!   stock's `remove_gpu` -> `deinit_parent_gpu` -> the fault buffer's deinit, uvm_gpu.c:2886-2900, 1805-1814,
//!   kern_gmmu.c:1320-1380), or at the session's end ([`session_end`] stops the poller, the stopping runtime worker
//!   sends UNREGISTER in [`teardown`]). The pages go only after GSP-RM answered 0; otherwise they are kept for the
//!   module's life (plan: "If it fails, keep the pages").
//!
//! Locks: registration, the table's changes and unregistration run with the RM API node's lock and `nv_rs_uvm_lock`
//! held (UVM ioctls, the UVM file's release), or the node lock on the runtime worker (the session's end); they take the
//! fault service mutex after those, and no RPC is sent while they hold it. The poller holds only the service mutex and,
//! per push and poll, the UVM channel's producer. Order: RM API node lock -> `mmap_lock` -> `nv_rs_uvm_lock` -> fault
//! service mutex -> producer -> `ctx->lock`. The poller is stopped (`cancel_delayed_work_sync`) without the service
//! mutex held.
use core::ffi::{c_ulong, c_void};
use core::ptr;
use core::sync::atomic::{fence, AtomicPtr, AtomicU32, AtomicU64, Ordering};

use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp::{self, ENOMEM};
use crate::ga10x_kchan::errno_note;
use nv_rs_core::gpu::kchan;
use nv_rs_core::gpu::uvm_channel::ChState;
use nv_rs_core::uvm::r620_faults::{
    self as rf, Answer, Aperture, Fault, FaultHw, Geometry, InstanceEntry, ProbeIo, ProbeReport,
    Unfit,
};
use nv_rs_core::uvm::r620_irq::{self as ri, IrqRegs};
use nv_rs_core::uvm::r620_nonreplay as nr;
use nv_rs_core::uvm::r620_poll::{NextPoll, PollStats};
use nv_rs_core::uvm::r620_service::{
    self as rs, BlockPageMask, BufferIo, Cancel, CancelVaMode, Event, Hold, InstanceTable, Lock,
    Phys, RegisterFail, Replay, ServiceIo, ServiceLock, ServiceState, Unregistered, Work,
};
use nv_rs_core::uvm::va_space::{ChannelInfo, ChannelInstance};

unsafe extern "C" {
    /// The `uvm_r620_faults` module parameter (uvm_node.c).
    fn nv_rs_uvm_r620_faults() -> u32;
    /// The `uvm_r620_fault_irq` module parameter (uvm_node.c, managed plan S7; default 1).
    fn nv_rs_uvm_r620_fault_irq() -> u32;
    /// The `uvm_r620_fault_look_us` module parameter (uvm_node.c).
    fn nv_rs_uvm_r620_fault_look_us() -> u32;
    /// No call waits for the fault service mutex and no other task for this CPU (uvm_node.c).
    fn nv_rs_uvm_r620_fault_look_on() -> bool;
    /// The `uvm_managed`, `uvm_r620_test_revoke` (1 or 0), and `uvm_r620_vram_cap_mb` module parameters (uvm_node.c).
    fn nv_rs_uvm_managed_param() -> u32;
    fn nv_rs_uvm_r620_test_revoke() -> u32;
    fn nv_rs_uvm_r620_vram_cap_mb() -> u32;
    /// The kill work (uvm_node.c): schedules `nv_rs_uvm_r620_kill_pending` under the RM API node lock.
    fn nv_rs_uvm_r620_kill_schedule();
    fn nv_rs_pci_read32_irq(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32_irq(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_irq_cold_capabilities(
        pci: *mut c_void,
        query_msix: bool,
        msix_vectors: *mut u32,
        msi_capable: *mut bool,
        legacy_irq_present: *mut bool,
    ) -> i32;
    /// The fault service mutex (uvm_node.c).
    fn nv_rs_uvm_r620_fault_lock();
    fn nv_rs_uvm_r620_fault_unlock();
    /// The hardirq-safe raw spinlock for R620 fault IRQ state (uvm_node.c, rank 11 leaf lock).
    fn nv_rs_uvm_r620_intr_lock_irqsave() -> c_ulong;
    fn nv_rs_uvm_r620_intr_unlock_irqrestore(flags: c_ulong);
    /// The poller (uvm_node.c): started after a registration, stopped (synchronously) before an unregistration.
    fn nv_rs_uvm_r620_fault_poll_start();
    fn nv_rs_uvm_r620_fault_poll_stop();
    /// Separate non-replayable fault work item for `uvm_r620_fault_irq=1` mode (uvm_node.c).
    fn nv_rs_uvm_r620_nr_work_start();
    fn nv_rs_uvm_r620_nr_kick();
    fn nv_rs_uvm_r620_nr_work_disarm();
    fn nv_rs_uvm_r620_nr_work_stop();
    /// `uvm_cpu_num_va_bits()` (uvm_common.h:360-363) of the calling process.
    fn nv_rs_uvm_cpu_va_bits() -> u32;
    fn nv_rs_uvm_kvzalloc(size: usize) -> *mut c_void;
    fn nv_rs_uvm_kvfree(ptr: *mut c_void);
    fn nv_rs_rmapi_os_alloc_pages(
        count: u64,
        page: u64,
        contiguous: bool,
        cache: u32,
        token: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_os_free_pages(token: u64);
    fn nv_rs_rmapi_os_kernel_map(token: u64, size: u64) -> u32;
    fn nv_rs_rmapi_os_kernel_address(token: u64) -> u64;
    fn nv_rs_rmapi_os_page_dma(gpu_id: u32, token: u64, page_index: u64, dma_out: *mut u64) -> u32;
    fn nv_rs_rmapi_os_page_dma_batch(
        gpu_id: u32,
        token: u64,
        start_page: u64,
        count: u64,
        dmas_out: *mut u64,
    ) -> u32;
    fn nv_rs_ga10x_route_trace() -> bool;
}

fn route_trace_enabled() -> bool {
    unsafe { nv_rs_ga10x_route_trace() }
}

/// The mode in effect, `rf::service_mode` of the three parameters at load ([`resolve_mode`]); `u32::MAX` before.
static MODE: AtomicU32 = AtomicU32::new(u32::MAX);
/// `uvm_r620_fault_irq` in effect (`ri::fault_irq_param`, 0/1/2); `u32::MAX` before [`resolve_mode`].
static IRQ_PARAM: AtomicU32 = AtomicU32::new(u32::MAX);
/// Loads at which `uvm_r620_faults=3` ran as 2 (its prerequisites did not hold): the plan's fail-safe counter.
static MODE_FALLBACKS: AtomicU32 = AtomicU32::new(0);

/// `uvm_r620_fault_irq` in effect: 0 adaptive polling, 1 hardware IRQ + fallback (default), 2 read-only S7a probe.
pub(crate) fn irq_param() -> u32 {
    match IRQ_PARAM.load(Ordering::Relaxed) {
        u32::MAX => ri::fault_irq_param(unsafe { nv_rs_uvm_r620_fault_irq() }),
        m => m,
    }
}

fn compute_mode() -> (u32, Option<rf::ServiceFallback>) {
    rf::service_mode(
        unsafe { nv_rs_uvm_r620_faults() },
        unsafe { nv_rs_uvm_managed_param() },
        crate::ga10x_uvmch::mode(),
    )
}

/// `uvm_r620_faults` in effect: 0 never, 1 probe, 2 register and cancel-only, 3 service managed faults (managed plan
/// S4a; it needs `uvm_managed=1` and `uvm_r620_kchan=2`, else it is 2); anything else is 0.
pub(crate) fn mode() -> u32 {
    match MODE.load(Ordering::Relaxed) {
        u32::MAX => compute_mode().0,
        m => m,
    }
}

/// Modes 2 and 3 register the replayable buffer and keep the instance table.
pub(crate) fn registers() -> bool {
    mode() >= 2
}

/// `nv_rs_uvm_node_init`: the mode decided once; 3 without its prerequisites runs as 2, noted once and counted (plan
/// S4a: "Fail safe: anything not Ready falls back to the lower mode, with a klog line and a counter").
pub(crate) fn resolve_mode() {
    let (m, why) = compute_mode();
    MODE.store(m, Ordering::Relaxed);
    let irq_m = ri::fault_irq_param(unsafe { nv_rs_uvm_r620_fault_irq() });
    IRQ_PARAM.store(irq_m, Ordering::Relaxed);
    // stages S4b/S5/S6: `uvm_managed=2/3/4` needs mode 3 in effect, else it runs as 1 (plan: "Fail safe ... with a
    // klog line and a counter"); then `uvm_managed=3/4` with `uvm_r620_vram_cap_mb < 2` downgrades cleanly to mode 2.
    if let Some(nv_rs_core::uvm::managed::LazyFallback::FaultsMode(f)) = crate::uvm_node::resolve_lazy(m) {
        ga10x_gsp::error(
            ptr::null_mut(),
            b"uvm_managed: uvm_managed=2/3/4 runs as 1, managed memory is populated at mmap (uvm_r620_faults in effect, loads that fell back, 0, 0)\0",
            u64::from(f),
            crate::uvm_node::s4b_counters()[0],
            0,
            0,
        );
    }
    let cap_mb = unsafe { nv_rs_uvm_r620_vram_cap_mb() };
    if let Some(nv_rs_core::uvm::managed::VramModeFallback::PoolUnavailable) =
        crate::uvm_node::resolve_vram_cap(m, cap_mb)
    {
        ga10x_gsp::error(
            ptr::null_mut(),
            b"uvm_managed: uvm_managed=3/4 runs as 2 (lazy sysmem) because uvm_r620_vram_cap_mb allows 0 chunks (cap_mb, 0, 0, 0)\0",
            u64::from(cap_mb),
            0,
            0,
            0,
        );
    }
    match why {
        Some(w) => {
            let n = MODE_FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1;
            let (reason, value) = match w {
                rf::ServiceFallback::ManagedMode(v) => (1, v),
                rf::ServiceFallback::KchanMode(v) => (2, v),
            };
            ga10x_gsp::error(
                ptr::null_mut(),
                b"R620 faults: uvm_r620_faults=3 runs as 2, cancel-only (1 uvm_managed is not 1..4 | 2 uvm_r620_kchan is not 2, that parameter, fallbacks, 0)\0",
                reason,
                u64::from(value),
                u64::from(n),
                0,
            );
        }
        None if m == 3 => {
            ga10x_gsp::note(
                ptr::null_mut(),
                b"R620 faults: mode 3, managed faults are serviced once the buffers are registered (mode, test revoke, uvm_r620_fault_irq, uvm_managed)\0",
                3,
                u64::from(unsafe { nv_rs_uvm_r620_test_revoke() }),
                u64::from(irq_m),
                u64::from(crate::uvm_node::managed_mode()),
            );
            // stage S4b / S5 / S6
            let eff_managed = crate::uvm_node::managed_mode();
            if eff_managed == 2 {
                ga10x_gsp::note(
                    ptr::null_mut(),
                    b"uvm_managed: mode 2, managed memory is populated on first use and mapped per GPU fault, without the 256 MiB bound, where the GPU services faults (mode, 0, 0, 0)\0",
                    2,
                    0,
                    0,
                    0,
                );
            } else if eff_managed == 3 {
                ga10x_gsp::note(
                    ptr::null_mut(),
                    b"uvm_managed: mode 3 (S5), VRAM residency with UvmPmmPool + CE migration active (mode, uvm_r620_vram_cap_mb, 0, 0)\0",
                    3,
                    u64::from(cap_mb),
                    0,
                    0,
                );
            } else if eff_managed == 4 {
                ga10x_gsp::note(
                    ptr::null_mut(),
                    b"uvm_managed: mode 4 (S6), VRAM residency + LRU eviction & thrashing heuristics active (mode, uvm_r620_vram_cap_mb, 0, 0)\0",
                    4,
                    u64::from(cap_mb),
                    0,
                    0,
                );
            }
        }
        None => {}
    }
    if irq_m != 0 {
        ga10x_gsp::note(
            ptr::null_mut(),
            b"R620 faults: uvm_r620_fault_irq active (1 hardware IRQ + fallback | 2 read-only S7a probe, faults mode, 0, 0)\0",
            u64::from(irq_m),
            u64::from(m),
            0,
            0,
        );
    }
}

/// The fault buffer's per-session state in the R620 session's layer (`Ga10xGpu::faults`). Valid all-zero; a new
/// session's layer starts over.
pub(crate) struct R620Faults {
    /// The probe ran in this session.
    pub probed: bool,
    /// What the probe gave for the replayable buffer: 0 nothing (no answer), 1 [`Self::geo`] registrable, 2 not
    /// registrable.
    pub geo_state: u8,
    pub geo: Geometry,
    /// A registration failed in this session: mode 2 does not try again until the next.
    pub failed: bool,
    /// Why mode 2 did not register was noted in this session.
    pub hold_noted: bool,
    /// The probe's non-replayable buffer and shadow metadata sizes (mode 3's client shadow buffer), when answered.
    pub nr_known: bool,
    pub nr_size: u32,
    pub nr_metadata_size: u32,
    /// Probed replayable-fault `LeafBit` (`MC_ENGINE_IDX_REPLAYABLE_FAULT` stall vector), when valid
    /// and verified in `subtreeMap[NV2080_INTR_CATEGORY_UVM_OWNED]` (managed plan S7).
    pub leaf_valid: bool,
    pub leaf: rf::LeafBit,
}

/// The probe's view of the layer: controls on GSP-RM's internal client and subdevice (`g.mem.info`, the handles the
/// UVM channel's CE caps go to as well), lock-free BAR0 reads.
struct Io<'a> {
    g: &'a mut Ga10xGpu,
}

impl ProbeIo for Io<'_> {
    fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32> {
        let (client, subdevice) = (self.g.mem.info.client, self.g.mem.info.subdevice);
        self.g.rm_control(client, subdevice, cmd, params)
    }

    fn read32(&mut self, offset: u32) -> Option<u32> {
        let mut v = 0u32;
        let rc = unsafe { nv_rs_pci_read32_irq(self.g.pci, u64::from(offset), &mut v) };
        (rc == 0).then_some(v)
    }
}

/// The UVM node retained the R620 GPU `gpu_id` (UVM_REGISTER_GPU; the RM API node's lock and the UVM lock held, after
/// the UVM kernel channel's hook). With `uvm_r620_faults` >= 1 the session's first registration probes the fault
/// buffer, once per session; with 2 the buffer is registered when it is not yet and the UVM kernel channel is Ready.
#[inline(never)]
pub(crate) fn gpu_retained(gpu_id: u32) {
    let m = mode();
    if m == 0 {
        return;
    }
    let mut prefill = false;
    {
        let Some(g) = crate::ga10x::get(gpu_id).filter(|g| g.gmc()) else {
            return;
        };
        if !g.faults.probed {
            g.faults.probed = true;
            probe(g, m);
        }
        if m >= 2 {
            register_if_ready(g);
            prefill = m == 3
                && nv_rs_core::uvm::managed::is_vram_mode(crate::uvm_node::managed_mode());
        }
    }
    if prefill {
        crate::uvm_node::r620_vram_pool_prefill(gpu_id);
    }
}

const NONE: u64 = u64::MAX;

fn opt(v: Option<u32>) -> u64 {
    v.map_or(NONE, u64::from)
}

/// The S3a probe and its notes (every value in hex; `ffffffffffffffff`: not read or not known). Its replayable
/// geometry is kept for mode 2's registration.
#[inline(never)]
fn probe(g: &mut Ga10xGpu, m: u32) {
    let (start, pci) = (ga10x_gsp::now_ns(), g.pci);
    let verbose = m == 1 || route_trace_enabled();
    if verbose {
        ga10x_gsp::note(
            pci,
            b"R620 faults: probe at the session's first UVM registration, no CPU register write, nothing is registered (mode, 0, 0, 0)\0",
            u64::from(m),
            0,
            0,
            0,
        );
    }
    let s7a = irq_param() == 2;
    // the interrupt table's 0x850 bytes (620's sizeof) do not belong on the kernel stack
    let mut table = crate::ga10x_mem::params(rf::INTR_GET_KERNEL_TABLE_PARAMS).ok();
    let report = {
        let mut empty = [0u8; 0];
        let t: &mut [u8] = match table.as_mut() {
            Some(b) => b.get(),
            None => &mut empty,
        };
        rf::probe_with_irq_tree(&mut Io { g: &mut *g }, t, s7a)
    };
    drop(table);
    if let Answer::Ok(s) = report.static_info {
        g.faults.nr_known = true;
        g.faults.nr_size = s.non_replayable_size;
        g.faults.nr_metadata_size = s.non_replayable_shadow_metadata_size;
    }
    match report.geometry {
        Some(Ok(geo)) => {
            g.faults.geo = geo;
            g.faults.geo_state = 1;
        }
        Some(Err(_)) => g.faults.geo_state = 2,
        None => g.faults.geo_state = 0,
    }
    if let Some(lb) = report.leaf {
        if report.leaf_in_uvm_subtree() {
            g.faults.leaf = lb;
            g.faults.leaf_valid = true;
        }
    }
    notes(pci, &report, verbose);
    if s7a {
        notes_s7a(pci, &report);
    }
    if verbose {
        ga10x_gsp::note(
            pci,
            b"R620 faults: probe done (ns, GET index, PUT index, 0)\0",
            ga10x_gsp::now_ns().saturating_sub(start),
            opt(report.regs.get_index()),
            opt(report.regs.put_index()),
            0,
        );
    }
}

#[inline(never)]
fn notes(pci: *mut c_void, r: &ProbeReport, verbose: bool) {
    match r.static_info {
        Answer::Ok(s) => {
            if verbose {
                ga10x_gsp::note(
                    pci,
                    b"R620 faults: GMMU static info (replayable size, non-replayable size, replayable shadow metadata size, non-replayable shadow metadata size)\0",
                    u64::from(s.replayable_size),
                    u64::from(s.non_replayable_size),
                    u64::from(s.replayable_shadow_metadata_size),
                    u64::from(s.non_replayable_shadow_metadata_size),
                );
            }
        }
        a => answer_error(
            pci,
            b"R620 faults: GMMU_GET_STATIC_INFO not answered (command, status, errno, malformed)\0",
            rf::GMMU_GET_STATIC_INFO_CMD,
            a,
        ),
    }
    match r.geometry {
        Some(Ok(geo)) => {
            if verbose {
                ga10x_gsp::note(
                    pci,
                    b"R620 faults: replayable buffer CPU-RM would register (size, 4 KiB pages, fault packets, max pages)\0",
                    u64::from(geo.size),
                    u64::from(geo.pages),
                    u64::from(geo.max_faults),
                    u64::from(rf::FAULT_BUFFER_MAX_PAGES),
                );
            }
        }
        Some(Err(u)) => {
            let (reason, pages) = match u {
                Unfit::Empty => (1, 0),
                Unfit::NotEntryMultiple => (2, 0),
                Unfit::TooManyPages(p) => (3, p),
            };
            ga10x_gsp::error(
                pci,
                b"R620 faults: replayable buffer size not registrable (reason 1 empty | 2 not whole packets | 3 too many pages, pages, max pages, 0)\0",
                reason,
                u64::from(pages),
                u64::from(rf::FAULT_BUFFER_MAX_PAGES),
                0,
            );
        }
        None => {}
    }
    match r.intr {
        Answer::Ok(Some(e)) => {
            if verbose {
                ga10x_gsp::note(
                    pci,
                    b"R620 faults: replayable fault interrupt (stall vector, leaf register, bit, non-stall vector)\0",
                    u64::from(e.vector_stall),
                    r.leaf.map_or(NONE, |l| u64::from(l.leaf)),
                    r.leaf.map_or(NONE, |l| u64::from(l.bit)),
                    u64::from(e.vector_non_stall),
                );
            }
        }
        Answer::Ok(None) => ga10x_gsp::error(
            pci,
            b"R620 faults: the kernel interrupt table has no replayable fault engine (engine, 0, 0, 0)\0",
            u64::from(rf::MC_ENGINE_IDX_REPLAYABLE_FAULT),
            0,
            0,
            0,
        ),
        a => answer_error(
            pci,
            b"R620 faults: INTR_GET_KERNEL_TABLE not answered (command, status, errno, malformed)\0",
            rf::INTR_GET_KERNEL_TABLE_CMD,
            a,
        ),
    }
    if verbose {
        let refused = [r.regs.get, r.regs.put, r.regs.page_fault_ctrl]
            .iter()
            .filter(|v| v.is_none())
            .count() as u64;
        ga10x_gsp::note(
            pci,
            b"R620 faults: replayable buffer registers (GET, PUT, PAGE_FAULT_CTRL, refused reads)\0",
            opt(r.regs.get),
            opt(r.regs.put),
            opt(r.regs.page_fault_ctrl),
            refused,
        );
        if r.leaf.is_some() {
            let (pending, enabled) = r
                .leaf_bits()
                .map_or((NONE, NONE), |(p, e)| (u64::from(p), u64::from(e)));
            ga10x_gsp::note(
                pci,
                b"R620 faults: replayable leaf (CPU_INTR_LEAF, CPU_INTR_LEAF_EN_SET, pending, enabled)\0",
                opt(r.regs.leaf),
                opt(r.regs.leaf_en_set),
                pending,
                enabled,
            );
        }
    }
}

/// Stage S7a read-only diagnostic dump (`uvm_r620_fault_irq=2`): `CPU_INTR_TOP(0)`/`TOP_EN_SET(0)`,
/// `subtreeMap[0..7]`, `MC_ENGINE_IDX_GSP` (`50`), all 8 VF leaves/enables, and PCI MSI/MSI-X
/// capabilities. Zero register writes and zero PCI IRQ allocations.
#[inline(never)]
fn notes_s7a(pci: *mut c_void, r: &ProbeReport) {
    ga10x_gsp::note(
        pci,
        b"R620 faults S7a: CPU_INTR_TOP (TOP(0), TOP_EN_SET(0), subtreeMap[UVM_OWNED], leaf_in_uvm_subtree)\0",
        opt(r.regs.top),
        opt(r.regs.top_en_set),
        r.uvm_subtree_mask.unwrap_or(NONE),
        u64::from(r.leaf_in_uvm_subtree()),
    );
    if let Some(m) = r.subtree_map {
        ga10x_gsp::note(
            pci,
            b"R620 faults S7a: subtreeMap[0..3] (DEFAULT, ESCHED, ESCHED_NOTIFY, RUNLIST)\0",
            m[0],
            m[1],
            m[2],
            m[3],
        );
        ga10x_gsp::note(
            pci,
            b"R620 faults S7a: subtreeMap[4..7] (RUNLIST_NOTIFY, UVM_OWNED, UVM_SHARED, RUNLIST_PREEMPT)\0",
            m[4],
            m[5],
            m[6],
            m[7],
        );
    }
    match r.gsp_entry {
        Some(ge) => {
            let lb = rf::LeafBit::of(ge.vector_stall);
            ga10x_gsp::note(
                pci,
                b"R620 faults S7a: MC_ENGINE_IDX_GSP (stall vector, leaf, bit, non-stall vector)\0",
                u64::from(ge.vector_stall),
                lb.map_or(NONE, |l| u64::from(l.leaf)),
                lb.map_or(NONE, |l| u64::from(l.bit)),
                u64::from(ge.vector_non_stall),
            );
        }
        None => ga10x_gsp::note(
            pci,
            b"R620 faults S7a: MC_ENGINE_IDX_GSP absent from kernel interrupt table (engine, 0, 0, 0)\0",
            u64::from(rf::MC_ENGINE_IDX_GSP),
            0,
            0,
            0,
        ),
    }
    let pack = |i: usize| -> u64 {
        let l = r.regs.all_leaves[i].unwrap_or(u32::MAX);
        let e = r.regs.all_leaf_en[i].unwrap_or(u32::MAX);
        u64::from(l) | (u64::from(e) << 32)
    };
    ga10x_gsp::note(
        pci,
        b"R620 faults S7a: CPU_INTR_LEAF[0..3] (leaf | en_set << 32 for leaves 0, 1, 2, 3)\0",
        pack(0),
        pack(1),
        pack(2),
        pack(3),
    );
    ga10x_gsp::note(
        pci,
        b"R620 faults S7a: CPU_INTR_LEAF[4..7] (leaf | en_set << 32 for leaves 4, 5, 6, 7)\0",
        pack(4),
        pack(5),
        pack(6),
        pack(7),
    );
    let mut msix_vectors = 0u32;
    let mut msi_capable = false;
    let mut legacy_irq_present = false;
    let rc = unsafe {
        nv_rs_irq_cold_capabilities(
            pci,
            true,
            &mut msix_vectors,
            &mut msi_capable,
            &mut legacy_irq_present,
        )
    };
    ga10x_gsp::note(
        pci,
        b"R620 faults S7a: PCI IRQ capabilities (rc, msix_vectors, msi_capable, legacy_irq_present)\0",
        errno_note((rc != 0).then_some(rc)),
        u64::from(msix_vectors),
        u64::from(msi_capable),
        u64::from(legacy_irq_present),
    );
}

fn answer_error<T>(pci: *mut c_void, what: &'static [u8], cmd: u32, a: Answer<T>) {
    let (status, errno, malformed) = match a {
        Answer::Ok(_) => return,
        Answer::Status(st) => (u64::from(st), 0, 0),
        Answer::Errno(e) => (0, u64::from(e.unsigned_abs()), 0),
        Answer::Malformed => (0, 0, 1),
    };
    ga10x_gsp::error(pci, what, u64::from(cmd), status, errno, malformed);
}

/// UVM_REGISTER_CHANNEL retained an R620 channel (`gsp_route::r620_retain_into`; the RM API node's lock and the UVM
/// lock held): probe/cancel modes and explicit tracing log the instance fields. They must match the
/// instance pointer and VEID of the channel's fault packets, which mode 2's cancel notes show.
pub(crate) fn channel_retained(pci: *mut c_void, handle: u32, i: &ChannelInstance) {
    let m = mode();
    if m == 0 || !i.valid || (m == 3 && !route_trace_enabled()) {
        return;
    }
    ga10x_gsp::note(
        pci,
        b"R620 faults: channel instance (ChID | handle << 32, instance block | sysmem << 63, in subcontext << 32 | VEID, max subcontexts << 32 | token)\0",
        u64::from(i.chid) | u64::from(handle) << 32,
        i.base | u64::from(i.sysmem) << 63,
        u64::from(i.in_subctx) << 32 | u64::from(i.subctx_id),
        u64::from(i.tsg_max_subctx) << 32 | u64::from(i.work_submit_token),
    );
}

// ---- mode 2: the registered buffer ----

/// The registered buffer and its servicer, outside the session's layer so the poller, which holds neither the RM API
/// node's lock nor `nv_rs_uvm_lock`, never touches the layer. Used only under the fault service mutex ([`Svc`]; the
/// poller's caller, uvm_node.c, holds it around [`poll`]).
struct Faults {
    registered: bool,
    /// The session ended with the buffer registered: the stopping runtime worker owes GSP-RM its UNREGISTER
    /// ([`teardown`]).
    owed: bool,
    /// The UVM kernel channel stopped taking pushes while the buffer was registered: nothing can be cancelled or
    /// replayed, so the poller stops servicing and the next holder of the RM API node's lock that reaches this module
    /// (a UVM_REGISTER_GPU, the GPU's last UVM release) unregisters the buffer (fail-safe; stock stops all of UVM's
    /// work on a channel error, `uvm_global_set_fatal_error`).
    lost: bool,
    /// The session layer that registered it.
    layer: *mut Ga10xGpu,
    gpu_id: u32,
    pci: *mut c_void,
    /// The buffer's OS pages, their kernel mapping and count.
    token: u64,
    cpu: *mut u32,
    pages: u32,
    st: ServiceState,
    /// Heap: the batch's working set, the instance table, and the O8a CE/TLB batch state (kept for the module's life once allocated).
    work: *mut Work,
    table: *mut InstanceTable,
    batch_state: *mut crate::uvm_node::FaultBatchState,
    /// Notes so far in this registration (rate limits).
    noted_cancels: u32,
    noted_passes: u32,
    noted_errors: u32,
    /// The poller's interval and its counts in this registration (`r620_poll`; reported at the unregistration, never
    /// capped).
    poll: PollStats,
    /// Buffers kept because GSP-RM did not confirm their UNREGISTER (or REGISTER).
    kept: u32,
    // ---- mode 3 (managed plan S4a) ----
    noted_serviced: u32,
    /// The non-replayable client shadow buffer.
    nr: Nr,
    /// Fatal non-replayable faults for the kill work (`schedule_kill_channel`): each with its channel's identity (the
    /// instance table's token, the instance block, the ChID), so that a kill whose channel left the table or that RM
    /// freed is never reported ([`kill_pending`]).
    kq: nr::KillQueue,
    /// Kills the kill work dropped as stale and noted (rate limit).
    noted_stale: u32,
    /// Kills dropped because the kill queue was full and noted (rate limit).
    noted_kill_drops: u32,
    /// Channels RM freed while still in the instance table (their instance blocks free for reuse before UVM released
    /// them), and how many of those were noted; the buffers' flush that stock does at a channel's deferred free
    /// (uvm_va_space.c:2049-2061) is then owed before the next channel enters the table ([`rm_freed`],
    /// [`channel_entered`]): the non-replayable one always, the replayable one when one of them ran on GR.
    rm_freed: u64,
    noted_rm_freed: u32,
    flush_owed: bool,
    gr_flush_owed: bool,
    /// The deduplicated, non-zero runlist PRI bases from the device info table (table order), for the CHRAM clear.
    bases: [nr::RunlistBases; MAX_BASES],
    nbases: u32,
}

/// Distinct valid runlists stored for the CHRAM clear (deduplicated and zero-base filtered via [`nr::push_bases`]).
const MAX_BASES: usize = 64;

/// Mode 3's non-replayable client shadow buffer (kern_gmmu.c:1491-1676, 1713-1856): the queue header's page and the
/// buffer's pages, both CPU-cached system memory, and its service counts.
struct Nr {
    registered: bool,
    /// The session ended with it registered: the stopping runtime worker owes its UNREGISTER ([`teardown`]).
    owed: bool,
    geo: nr::ShadowGeometry,
    queue_token: u64,
    queue: *mut u64,
    token: u64,
    cpu: *mut u32,
    pops: u64,
    serviced: u64,
    killed: u64,
    ignored: u64,
    clear_failed: u64,
    corrupt: u64,
    noted: u32,
    /// Cumulative fatal kills dropped because `kq` was full (snapshotted at unregister).
    kill_dropped: u64,
}

const NR_EMPTY: Nr = Nr {
    registered: false,
    owed: false,
    geo: nr::ShadowGeometry {
        size: 0,
        metadata_size: 0,
        pages: 0,
        capacity: 0,
    },
    queue_token: 0,
    queue: ptr::null_mut(),
    token: 0,
    cpu: ptr::null_mut(),
    pops: 0,
    serviced: 0,
    killed: 0,
    ignored: 0,
    clear_failed: 0,
    corrupt: 0,
    noted: 0,
    kill_dropped: 0,
};

const NO_BASES: nr::RunlistBases = nr::RunlistBases {
    runlist: 0,
    runlist_pri_base: 0,
    chram_pri_base: 0,
};

static mut FAULTS: Faults = Faults {
    registered: false,
    owed: false,
    lost: false,
    layer: ptr::null_mut(),
    gpu_id: 0,
    pci: ptr::null_mut(),
    token: 0,
    cpu: ptr::null_mut(),
    pages: 0,
    st: ServiceState::EMPTY,
    work: ptr::null_mut(),
    table: ptr::null_mut(),
    batch_state: ptr::null_mut(),
    noted_cancels: 0,
    noted_passes: 0,
    noted_errors: 0,
    poll: PollStats::EMPTY,
    kept: 0,
    noted_serviced: 0,
    nr: NR_EMPTY,
    kq: nr::KillQueue::EMPTY,
    noted_stale: 0,
    noted_kill_drops: 0,
    rm_freed: 0,
    noted_rm_freed: 0,
    flush_owed: false,
    gr_flush_owed: false,
    bases: [NO_BASES; MAX_BASES],
    nbases: 0,
};

/// The fault service mutex (uvm_node.c `nv_rs_uvm_r620_fault_mutex`, stock's replayable `service_lock`), held while
/// this lives. Its takers hold the RM API node's lock and `nv_rs_uvm_lock` first (or nothing: the poller).
struct Svc;

impl Svc {
    fn lock() -> Self {
        unsafe { nv_rs_uvm_r620_fault_lock() };
        Svc
    }

    /// The state, for the holder of the mutex.
    fn faults(&self) -> &'static mut Faults {
        // only under the service mutex, which `self` holds
        unsafe { &mut *ptr::addr_of_mut!(FAULTS) }
    }
}

impl Drop for Svc {
    fn drop(&mut self) {
        unsafe { nv_rs_uvm_r620_fault_unlock() };
    }
}

/// How many packets' cancels and passes a registration notes (the rest is counted only).
const NOTED_CANCELS: u32 = 32;
const NOTED_PASSES: u32 = 64;
const NOTED_ERRORS: u32 = 16;
/// The most 1 us spins a pass spends waiting for VALID bits (deviation: stock's `UVM_SPIN_WHILE` spins until VALID or
/// a global error); the entry stays at GET for the next pass.
const SPIN_LIMIT_US: u32 = 10_000;

/// The servicer's view of the hardware and of the UVM kernel channel, for the holder of the service mutex: the
/// buffer's CPU mapping, lock-free BAR0 accesses of the VF registers, pushes through `ga10x_uvmch::push_live`.
struct Hw {
    pci: *mut c_void,
    cpu: *mut u32,
    max_faults: u32,
    gpu_id: u32,
    spins: u32,
    noted_cancels: u32,
    noted_serviced: u32,
    batch: *mut crate::uvm_node::FaultBatchState,
}

/// How many serviced faults a registration notes (the rest is counted only).
const NOTED_SERVICED: u32 = 32;

impl Hw {
    fn of(f: &Faults) -> Self {
        Self {
            pci: f.pci,
            cpu: f.cpu,
            max_faults: f.st.ring.max_faults,
            gpu_id: f.gpu_id,
            spins: 0,
            noted_cancels: f.noted_cancels,
            noted_serviced: f.noted_serviced,
            batch: f.batch_state,
        }
    }

    fn rd(&self, offset: u32) -> Option<u32> {
        let mut v = 0u32;
        let rc = unsafe { nv_rs_pci_read32_irq(self.pci, u64::from(offset), &mut v) };
        (rc == 0).then_some(v)
    }

    fn wr(&self, offset: u32, value: u32) -> bool {
        unsafe { nv_rs_pci_write32_irq(self.pci, u64::from(offset), value) == 0 }
    }

    /// Word `w` of entry `index` in the buffer's CPU mapping, `None` past the buffer.
    fn word(&self, index: u32, w: usize) -> Option<*mut u32> {
        if index >= self.max_faults || self.cpu.is_null() || w >= 8 {
            return None;
        }
        // inside the mapped pages: `index` < max_faults = size / 32 and `w` < 8
        Some(unsafe { self.cpu.add(index as usize * 8 + w) })
    }
}

impl FaultHw for Hw {
    /// A failed read gives every bit set: an index past the buffer (the ring keeps its cached PUT) with both flags.
    fn read_put(&mut self) -> u32 {
        self.rd(rf::VF_FAULT_BUFFER_PUT).unwrap_or(u32::MAX)
    }

    fn read_get(&mut self) -> u32 {
        self.rd(rf::VF_FAULT_BUFFER_GET).unwrap_or(u32::MAX)
    }

    fn write_get(&mut self, raw: u32) {
        let _ = self.wr(rf::VF_FAULT_BUFFER_GET, raw);
    }

    /// `uvm_hal_turing_fault_buffer_entry_is_valid` (uvm_turing_fault_buffer.c:451-466): the VALID bit of dword 7,
    /// read once.
    fn entry_is_valid(&mut self, index: u32) -> bool {
        match self.word(index, 7) {
            Some(p) => (unsafe { ptr::read_volatile(p) }) >> 31 != 0,
            None => false,
        }
    }

    /// The entry's eight dwords, read after its VALID bit was seen (`smp_mb__after_atomic`,
    /// uvm_gpu_replayable_faults.c:887-888).
    fn read_entry(&mut self, index: u32) -> [u32; 8] {
        fence(Ordering::Acquire);
        let mut out = [0u32; 8];
        for (w, v) in out.iter_mut().enumerate() {
            if let Some(p) = self.word(index, w) {
                *v = unsafe { ptr::read_volatile(p) };
            }
        }
        out
    }

    /// `uvm_hal_turing_fault_buffer_entry_clear_valid` (uvm_turing_fault_buffer.c:468-483).
    fn clear_valid(&mut self, index: u32) {
        if let Some(p) = self.word(index, 7) {
            unsafe { ptr::write_volatile(p, ptr::read_volatile(p) & !(1 << 31)) };
        }
    }

    fn relax(&mut self) -> bool {
        self.spins = self.spins.saturating_add(1);
        if self.spins > SPIN_LIMIT_US {
            return false;
        }
        ga10x_gsp::busy_us(1);
        true
    }
}

fn push_phys(p: Phys) -> nv_rs_core::gpu::uvm_push::Phys {
    nv_rs_core::gpu::uvm_push::Phys {
        address: p.address,
        aperture: match p.aperture {
            rs::PhysAperture::Vid => nv_rs_core::gpu::uvm_push::Aperture::Vid,
            rs::PhysAperture::Sys => nv_rs_core::gpu::uvm_push::Aperture::Sys,
        },
    }
}

fn push_replay(r: Replay) -> nv_rs_core::gpu::uvm_push::Replay {
    match r {
        Replay::Start => nv_rs_core::gpu::uvm_push::Replay::Start,
        Replay::StartAckAll => nv_rs_core::gpu::uvm_push::Replay::StartAckAll,
    }
}

impl ServiceIo for Hw {
    /// The producer per push and poll; with mode 3's block service (`uvm_managed::service_fault` /
    /// `uvm_managed::service_fault_block`) also `managed_sem` for reading, a block mutex, the page-tree lock, and the
    /// strict leaf `VramPool` spinlock, in that order (managed plan S4a/S5).
    const TAKES: &'static [Lock] = &[
        Lock::Producer,
        Lock::ManagedRead,
        Lock::Block,
        Lock::Pt,
        Lock::VramPool,
    ];

    fn service_fault(&mut self, pdb: u64, pdb_vid: bool, f: &Fault) -> rs::Serviced {
        crate::uvm_node::r620_service_fault(
            self.gpu_id,
            pdb,
            pdb_vid,
            f.fault_address,
            rs::fault_access_mask(f.access),
            nv_rs_core::uvm::managed::ServiceOperation::ReplayableFaults,
        )
    }

    fn service_fault_block(
        &mut self,
        pdb: u64,
        pdb_vid: bool,
        window: u64,
        faulted: &BlockPageMask,
        access_mask: u32,
    ) -> rs::BlockServiced {
        let mask = nv_rs_core::uvm::managed::PageMask {
            words: faulted.words,
        };
        crate::uvm_node::r620_service_fault_block(
            self.gpu_id,
            pdb,
            pdb_vid,
            window,
            &mask,
            access_mask,
            nv_rs_core::uvm::managed::ServiceOperation::ReplayableFaults,
            self.batch,
        )
    }

    #[inline(never)]
    fn finish_fault_batch(&mut self, flush_invalidates: bool) -> Result<(), i32> {
        let map_res = crate::uvm_node::r620_finish_fault_batch(self.gpu_id, self.batch);
        if flush_invalidates
            && let Some(bs) = unsafe { self.batch.as_mut() }
        {
            let inv_res = bs.push_invals(self.gpu_id, None);
            return map_res.and(inv_res.map(|_| ()));
        }
        map_res
    }

    fn cancel_global(&mut self, instance: Phys) -> Result<(), i32> {
        let instance = push_phys(instance);
        crate::ga10x_uvmch::push_live(self.gpu_id, |p| p.cancel_faults_global(instance))
    }

    fn cancel_va(
        &mut self,
        pdb: Phys,
        fault_address: u64,
        mmu_engine_id: u32,
        mode: CancelVaMode,
    ) -> Result<(), i32> {
        let pdb = push_phys(pdb);
        let mode = match mode {
            CancelVaMode::All => nv_rs_core::gpu::uvm_push::CancelVaMode::All,
            CancelVaMode::WriteAndAtomic => {
                nv_rs_core::gpu::uvm_push::CancelVaMode::WriteAndAtomic
            }
        };
        crate::ga10x_uvmch::push_live(self.gpu_id, |p| {
            p.cancel_faults_va(pdb, fault_address, mmu_engine_id, mode)
        })
    }

    #[inline(never)]
    fn replay(&mut self, replay: Replay) -> Result<(), i32> {
        let replay = push_replay(replay);
        // After an error the replay goes alone, or the accesses that wait for it would wait for ever. What still finds
        // no PTE faults again, and that fault brings the invalidate.
        if let Some(bs) = unsafe { self.batch.as_mut() }
            && bs.push_invals(self.gpu_id, Some(replay)) == Ok(true)
        {
            return Ok(());
        }
        crate::ga10x_uvmch::push_live(self.gpu_id, |p| p.replay_faults(replay))
    }

    fn read_prefetch_ctrl(&mut self) -> Option<u32> {
        self.rd(rf::VF_PAGE_FAULT_CTRL)
    }

    fn write_prefetch_ctrl(&mut self, value: u32) -> bool {
        self.wr(rf::VF_PAGE_FAULT_CTRL, value)
    }

    fn now_ns(&mut self) -> u64 {
        ga10x_gsp::now_ns()
    }

    fn event(&mut self, e: Event<'_>) {
        match e {
            Event::Cancelled(f, how) => {
                if self.noted_cancels >= NOTED_CANCELS {
                    return;
                }
                self.noted_cancels += 1;
                note_cancel(self.pci, f, how);
            }
            Event::Prefetch(enabled, invalid) => ga10x_gsp::note(
                self.pci,
                b"R620 faults: prefetch faults (1 enabled again | 0 filtered, invalid prefetch faults in the batch, PRF_FILTER, 0)\0",
                u64::from(enabled),
                u64::from(invalid),
                u64::from(if enabled {
                    rf::PRF_FILTER_SEND_ALL
                } else {
                    rf::PRF_FILTER_SEND_NONE
                }),
                0,
            ),
            Event::Serviced(f, pdb) => {
                if !route_trace_enabled() || self.noted_serviced >= NOTED_SERVICED
                {
                    return;
                }
                self.noted_serviced += 1;
                ga10x_gsp::note(
                    self.pci,
                    b"R620 faults: serviced into its managed block (instance | aperture << 62, address, client | GPC << 8 | uTLB << 16 | VEID << 32 | MMU engine << 40 | access << 52 | type << 56, PDB)\0",
                    f.inst_ptr | (f.inst_aperture as u64) << 62,
                    f.fault_address,
                    source_of(f),
                    pdb,
                );
            }
        }
    }
}

/// A fault's source for the notes: client, GPC, uTLB, VEID, MMU engine, access type, fault type.
fn source_of(f: &Fault) -> u64 {
    u64::from(f.client_id)
        | u64::from(f.gpc_id) << 8
        | u64::from(f.utlb_id) << 16
        | u64::from(f.ve_id) << 32
        | u64::from(f.mmu_engine_id) << 40
        | (f.access as u64) << 52
        | (f.fault_type as u64) << 56
}

// the poller takes nothing but the UVM channel's producer under the service mutex (managed plan S3)
const _: () = assert!(rs::poller_safe(<Hw as ServiceIo>::TAKES));

/// One cancel's note (unknowns U4 and U15): the instance pointer and aperture, the address, the source (client,
/// GPC, uTLB, VEID, MMU engine, access type, fault type) and how it was cancelled.
fn note_cancel(pci: *mut c_void, f: &Fault, how: Cancel) {
    let inst = f.inst_ptr | (f.inst_aperture as u64) << 62;
    let source = u64::from(f.client_id)
        | u64::from(f.gpc_id) << 8
        | u64::from(f.utlb_id) << 16
        | u64::from(f.ve_id) << 32
        | u64::from(f.mmu_engine_id) << 40
        | (f.access as u64) << 52
        | (f.fault_type as u64) << 56;
    match how {
        Cancel::Va(pdb) => ga10x_gsp::note(
            pci,
            b"R620 faults: cancelled by VA (instance | aperture << 62, address, client | GPC << 8 | uTLB << 16 | VEID << 32 | MMU engine << 40 | access << 52 | type << 56, PDB)\0",
            inst,
            f.fault_address,
            source,
            pdb,
        ),
        Cancel::Global(why) => ga10x_gsp::note(
            pci,
            b"R620 faults: cancelled globally, no VA space (instance | aperture << 62, address, client | GPC << 8 | uTLB << 16 | VEID << 32 | MMU engine << 40 | access << 52 | type << 56, 1 unknown instance | 2 no subcontext VA space)\0",
            inst,
            f.fault_address,
            source,
            match why {
                rf::Lookup::UnknownInstance => 1,
                _ => 2,
            },
        ),
    }
}

/// One pass of replayable + non-replayable fault servicing under `FaultService` (shared by `poll()`
/// and `irq_thread()`). Returns `(replayable_fetched, non_replayable_popped, replayable_lost)`.
fn run_one_service_pass(f: &mut Faults) -> (u32, u32, bool) {
    let lock = ServiceLock::taken();
    let mut hw = Hw::of(f);
    let table = unsafe { &*f.table };
    let w = unsafe { &mut *f.work };
    let pass = rs::service_pass(&mut hw, &lock, &mut f.st, w, table.entries());
    f.noted_cancels = hw.noted_cancels;
    f.noted_serviced = hw.noted_serviced;
    if pass.fetched > 0
        && route_trace_enabled()
        && f.noted_passes < NOTED_PASSES
    {
        f.noted_passes += 1;
        ga10x_gsp::note(
            f.pci,
            b"R620 faults: pass (entries fetched, batches, replays, spins | error << 32)\0",
            u64::from(pass.fetched),
            u64::from(pass.batches),
            u64::from(pass.replays),
            u64::from(hw.spins) | u64::from(pass.result.is_err()) << 32,
        );
    }
    if let Err(e) = pass.result {
        if matches!(e, rs::ServiceError::Push(_)) && !crate::ga10x_uvmch::takes_pushes(f.gpu_id) {
            // the UVM kernel channel is gone (Invalid, or Off): nothing can be cancelled or replayed any more
            f.lost = true;
            unpublish_nr_peek();
            ga10x_gsp::error(
                f.pci,
                b"R620 faults: the UVM kernel channel stopped taking pushes, servicing stops; the buffer is unregistered at the next UVM_REGISTER_GPU or the GPU's last UVM release (GET, PUT, 0, 0)\0",
                u64::from(f.st.ring.cached_get),
                u64::from(f.st.ring.cached_put),
                0,
                0,
            );
            return (pass.fetched, 0, true);
        }
        if f.noted_errors < NOTED_ERRORS {
            f.noted_errors += 1;
            let (kind, errno) = match e {
                rs::ServiceError::Push(errno) => (1, errno_note(Some(errno))),
                rs::ServiceError::SpinGaveUp => (2, 0),
            };
            ga10x_gsp::error(
                f.pci,
                b"R620 faults: pass ended early (1 a push did not complete | 2 VALID never seen, errno, GET, PUT)\0",
                kind,
                errno,
                u64::from(f.st.ring.cached_get),
                u64::from(f.st.ring.cached_put),
            );
        }
    }
    // mode 3: the non-replayable client shadow buffer after the replayable one (stock services them in separate bottom
    // halves of the same interrupt, uvm_gpu_isr.c:86-200; here one servicer pass and one service mutex). Once header
    // corruption is latched (`f.nr.corrupt > 0`), short-circuit so `nr_pass` is never re-entered on a corrupt queue.
    let popped = if nr::can_poll(f.nr.registered, f.nr.owed, f.lost, f.nr.corrupt) {
        nr_pass(f)
    } else {
        0
    };
    (pass.fetched, popped, false)
}

/// One pass of the poller (`nv_rs_uvm_r620_fault_work`, uvm_node.c, which holds the fault service mutex around it):
/// `r620_service::service_pass` over the registered buffer, then when the work runs again
/// (`r620_poll::PollStats::after_pass`): at once when entries were fetched, after a short sleep when the last pass that
/// fetched any ended less than `r620_poll::ACTIVE_WINDOW_NS` ago, else after a jiffy (also when nothing is
/// registered). Takes no lock beyond the UVM channel's producer (per push and poll).
#[inline(never)]
pub(crate) fn poll() -> NextPoll {
    // the caller holds the service mutex
    let f = unsafe { &mut *ptr::addr_of_mut!(FAULTS) };
    if !f.registered || f.owed || f.lost || f.work.is_null() || f.table.is_null() || f.cpu.is_null()
    {
        return NextPoll::Jiffy;
    }
    let start = ga10x_gsp::precise_ns();
    let (fetched_n, popped, pass_lost) = run_one_service_pass(f);
    if pass_lost {
        return NextPoll::Jiffy;
    }
    let fetched = fetched_n > 0 || popped > 0;
    f.poll.after_pass(start, ga10x_gsp::precise_ns(), fetched)
}

// ---- Managed Plan S7: hardware fault IRQ delivery & lockless NR peek ----

/// State protected solely by `FaultIntr` (`nv_rs_uvm_r620_intr_lock`, rank 11 leaf raw spinlock).
struct IntrState {
    pci: *mut c_void,
    st: ri::FaultIrqState,
}

static mut INTR: IntrState = IntrState {
    pci: ptr::null_mut(),
    st: ri::FaultIrqState::EMPTY,
};

/// `FaultIntr` guard (`raw_spin_lock_irqsave` / `raw_spin_unlock_irqrestore`, rank 11 strict leaf).
struct IntrLock {
    flags: c_ulong,
}

impl IntrLock {
    fn lock() -> Self {
        let flags = unsafe { nv_rs_uvm_r620_intr_lock_irqsave() };
        Self { flags }
    }

    fn state(&mut self) -> &'static mut IntrState {
        unsafe { &mut *ptr::addr_of_mut!(INTR) }
    }
}

impl Drop for IntrLock {
    fn drop(&mut self) {
        unsafe { nv_rs_uvm_r620_intr_unlock_irqrestore(self.flags) };
    }
}

/// Lock-free VF BAR0 register accessor used under `FaultIntr` (hardirq-safe, never sleeps).
struct IntrHw(*mut c_void);

impl IrqRegs for IntrHw {
    fn read32(&mut self, offset: u32) -> u32 {
        if self.0.is_null() {
            return u32::MAX;
        }
        let mut v = u32::MAX;
        let rc = unsafe { nv_rs_pci_read32_irq(self.0, u64::from(offset), &mut v) };
        if rc == 0 {
            v
        } else {
            u32::MAX
        }
    }

    fn write32(&mut self, offset: u32, value: u32) -> bool {
        !self.0.is_null() && unsafe { nv_rs_pci_write32_irq(self.0, u64::from(offset), value) } == 0
    }

    fn wmb(&mut self) {
        fence(Ordering::SeqCst);
    }
}

/// Lockless atomic publication of the non-replayable shadow queue header page for `nr_peek_pending()`.
/// Published in `nr_register` (after `0x20800a9d` succeeds, before `nr_work_start`), and unpublished
/// immediately if header corruption or channel loss latches (`f.nr.corrupt > 0` / `f.lost`) as well as
/// in `stop_delivery` AFTER `nv_rs_uvm_r620_nr_work_stop()` returns and BEFORE `nr_unregister` frees pages.
static NR_PEEK_QUEUE: AtomicPtr<u64> = AtomicPtr::new(ptr::null_mut());
static NR_PEEK_CAP: AtomicU32 = AtomicU32::new(0);
static NR_KICKS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn unpublish_nr_peek() {
    NR_PEEK_QUEUE.store(ptr::null_mut(), Ordering::Release);
    NR_PEEK_CAP.store(0, Ordering::Relaxed);
}

/// `R620_IRQ_OPS.mask` hardware masking step (`ga10x_events.rs`); caller always returns 0.
pub(crate) fn irq_mask_hw(mask_top: bool) {
    let mut guard = IntrLock::lock();
    let ir = guard.state();
    let mut hw = IntrHw(ir.pci);
    ir.st.mask_hw_step(&mut hw, mask_top);
}

/// `R620_IRQ_OPS.unmask` initial arming step (`ga10x_events.rs`).
pub(crate) fn irq_unmask_hw() {
    let mut guard = IntrLock::lock();
    let ir = guard.state();
    let mut hw = IntrHw(ir.pci);
    ir.st.unmask_hw_step(&mut hw);
}

/// Records the active PCI IRQ transport mode (`MSI` / `MSIX`) under `FaultIntr` before arming.
pub(crate) fn irq_set_transport_mode(irq_mode: u32) {
    let mut guard = IntrLock::lock();
    guard.state().st.irq_mode = irq_mode;
}

/// Hardirq top half (`R620_IRQ_OPS.top`): acquires `FaultIntr` ONLY (never `FaultService` or `NrWork`).
pub(crate) fn irq_top(_vector: u32) -> u32 {
    let mut guard = IntrLock::lock();
    let ir = guard.state();
    let mut hw = IntrHw(ir.pci);
    match ir.st.top_half_step(&mut hw) {
        ri::TopAction::WakeThread => crate::irq::WAKE_THREAD,
        ri::TopAction::None | ri::TopAction::LinkLost => crate::irq::NONE,
        ri::TopAction::WriteFailed { wake_thread, .. } => {
            if wake_thread {
                crate::irq::WAKE_THREAD
            } else {
                crate::irq::NONE
            }
        }
    }
}

/// `uvm_r620_fault_look_us` in ns: how long the fault thread looks for a next fault, 0 (the default) not at all.
fn look_ns() -> u64 {
    u64::from(unsafe { nv_rs_uvm_r620_fault_look_us() }.min(ri::MAX_LOOK_US)) * 1000
}

/// The passes of [`irq_thread`], for the holder of `FaultService`.
struct ThreadPasses<'a, W: Fn() -> bool> {
    f: &'a mut Faults,
    /// The interrupt's thread has something to do besides the faults.
    other_work: W,
}

impl<W: Fn() -> bool> ri::FaultPasses for ThreadPasses<'_, W> {
    fn pass(&mut self) -> ri::PassEnd {
        let (fetched, popped, _) = run_one_service_pass(self.f);
        ri::PassEnd {
            fetched,
            popped,
            lost: self.f.lost,
        }
    }

    fn pending(&mut self) -> bool {
        let mut hw = Hw::of(self.f);
        self.f.st.ring.pending(&mut hw)
    }

    fn arrived(&mut self) -> bool {
        let mut hw = Hw::of(self.f);
        self.f.st.ring.arrived(&mut hw)
    }

    fn wanted_elsewhere(&mut self) -> bool {
        (self.other_work)() || nr_peek_pending() != 0 || !unsafe { nv_rs_uvm_r620_fault_look_on() }
    }

    fn now_ns(&mut self) -> u64 {
        ga10x_gsp::precise_ns()
    }

    fn relax(&mut self) {
        core::hint::spin_loop();
    }
}

/// Threaded bottom half (`R620_IRQ_OPS.thread`, `nv_rs_irq_thread`): holds `FaultService`, runs the replayable+NR
/// service passes ([`ri::run_passes`]), then acquires `FaultIntr` to clear `bh_masked`, run flush-aware storm checks,
/// and unmask + two-step `write_get` (NO `retrigger_top` in BH). `other_work` tells whether the thread has something
/// else to serve, which ends a look for the next fault.
#[inline(never)]
pub(crate) fn irq_thread(_vector: u32, other_work: impl Fn() -> bool) {
    let mut fallback_diag: Option<(ri::StormReason, u64, u64, u64, *mut c_void, bool)> = None;
    {
        let svc = Svc::lock();
        let f = svc.faults();
        let snap_irq_flush_gen = {
            let mut guard = IntrLock::lock();
            guard.state().st.irq_flush_gen
        };
        let mut passes = ri::Passes::default();
        if f.registered
            && !f.owed
            && !f.lost
            && !f.work.is_null()
            && !f.table.is_null()
            && !f.cpu.is_null()
        {
            passes = ri::run_passes(&mut ThreadPasses { f, other_work }, look_ns());
        }
        let cached_get = f.st.ring.cached_get;
        let cached_put = f.st.ring.cached_put;
        let channel_lost = f.lost;
        let now_ns = ga10x_gsp::precise_ns();
        let mut guard = IntrLock::lock();
        let ir = guard.state();
        ir.st.stats.bh_loops = ir.st.stats.bh_loops.saturating_add(u64::from(passes.loops));
        let mut hw = IntrHw(ir.pci);
        if let ri::BhOutcome::FallbackToPoll {
            reason,
            start_poll,
            ..
        } = ir.st.bh_unmask_rearm_step(
            &mut hw,
            snap_irq_flush_gen,
            passes.serviced,
            channel_lost,
            now_ns,
            cached_get,
        ) {
            let leaf_val = if let Some(leaf) = ir.st.leaf() {
                hw.read32(leaf.leaf_reg())
            } else {
                u32::MAX
            };
            let top_val = hw.read32(rf::VF_CPU_INTR_TOP);
            fallback_diag = Some((
                reason,
                ir.st.stats.irqs | (ir.st.stats.empty_irqs << 32),
                u64::from(leaf_val) | (u64::from(top_val) << 32),
                u64::from(cached_get) | (u64::from(cached_put) << 32),
                ir.pci,
                start_poll,
            ));
        }
    }
    if let Some((reason, irqs_word, regs_word, ptrs_word, pci, start_poll)) = fallback_diag {
        if start_poll {
            // Non-blocking disarm of nr_work (acquires/drops NrWork only; NEVER StopNrWork from a servicer).
            unsafe { nv_rs_uvm_r620_nr_work_disarm() };
            unsafe { nv_rs_uvm_r620_fault_poll_start() };
        }
        ga10x_gsp::error(
            pci,
            b"R620 faults: IRQ storm breaker tripped, falling back to adaptive polling (reason 1 consecutive empty | 2 rate window | 3 link lost | 4 channel lost, irqs | empty << 32, leaf | top << 32, GET | PUT << 32)\0",
            reason as u64,
            irqs_word,
            regs_word,
            ptrs_word,
        );
    }
}

/// Lockless RAM-only atomic peek for `nv_rs_uvm_r620_nr_work_fn`: never touches `FAULTS.nr`,
/// never acquires `FaultService`, and performs zero BAR0 MMIO reads.
pub(crate) fn nr_peek_pending() -> u32 {
    let q = NR_PEEK_QUEUE.load(Ordering::Acquire);
    if q.is_null() {
        return 0;
    }
    let cap = NR_PEEK_CAP.load(Ordering::Relaxed);
    if cap == 0 {
        return 0;
    }
    if matches!(nr::pending(&mut NrQueue(q), cap), nr::PendingState::Empty) {
        0
    } else {
        1
    }
}

/// NR-only service pass for `nv_rs_uvm_r620_nr_work_fn` (caller holds `FaultService`).
/// Runs ONLY `nr_pass(f)` — never calls `rs::service_pass()` or `r620_poll`. Respects `nr::can_poll`
/// so latched header corruption (`f.nr.corrupt > 0`) or channel loss (`f.lost`) short-circuits.
#[inline(never)]
pub(crate) fn nr_service_only() -> u32 {
    let f = unsafe { &mut *ptr::addr_of_mut!(FAULTS) };
    if !f.registered
        || f.owed
        || !nr::can_poll(f.nr.registered, f.nr.owed, f.lost, f.nr.corrupt)
    {
        return 0;
    }
    nr_pass(f)
}

/// Immediate wakeup hook called from `gsp_bringup::log_r620_incoming` on GMCAPI `MMU_FAULT_QUEUED`
/// (`0x40001`, logged as `0x80040001`) or legacy vGPU RPC event `0x1005`. Takes ONLY `NrWork`
/// (normal spinlock, rank 10) — zero sleeping UVM locks.
pub(crate) fn kick_non_replayable() {
    if irq_param() != 1 {
        return;
    }
    NR_KICKS.fetch_add(1, Ordering::Relaxed);
    unsafe { nv_rs_uvm_r620_nr_kick() };
}

/// The most non-replayable faults one pass services (stock pops every entry, nv_gpu_ops.c:10055-10063); the rest wait
/// for the next pass (the poller runs again at once while a pass found any).
const NR_PER_PASS: u32 = 256;
/// How many non-replayable faults a registration notes.
const NR_NOTED: u32 = 32;
/// How many full-kill-queue drops a registration notes (rate limit).
const NOTED_KILL_DROPS: u32 = 16;
/// The most 1 us spins the CHRAM clear waits for the channel's FAULTED bit (stock's `UVM_SPIN_WHILE` spins until it is
/// set, uvm_ampere_host.c:128-130).
const FAULTED_SPIN_US: u32 = 10_000;

/// The non-replayable queue and the CHRAM clear for the servicer (under the fault service mutex): the queue header and
/// the packets through their CPU mappings, the block service of the replayable path, lock-free BAR0 accesses for the
/// clear, the kill queue.
struct NrHw<'a> {
    pci: *mut c_void,
    gpu_id: u32,
    queue: *mut u64,
    cpu: *mut u32,
    capacity: u32,
    bases: &'a [nr::RunlistBases],
    kq: &'a mut nr::KillQueue,
    noted_kill_drops: u32,
}

impl nr::QueueMem for NrHw<'_> {
    fn rd64(&mut self, offset: usize) -> u64 {
        if offset + 8 > nr::QUEUE_BYTES || self.queue.is_null() {
            return u64::MAX;
        }
        // inside the queue's page
        unsafe { ptr::read_volatile(self.queue.add(offset / 8)) }
    }

    fn wr64(&mut self, offset: usize, value: u64) {
        if offset + 8 <= nr::QUEUE_BYTES && !self.queue.is_null() {
            unsafe { ptr::write_volatile(self.queue.add(offset / 8), value) };
        }
    }

    fn packet(&mut self, index: u64) -> [u32; 8] {
        let mut out = [0u32; 8];
        if index < u64::from(self.capacity) && !self.cpu.is_null() {
            for (w, v) in out.iter_mut().enumerate() {
                // packet `index` at byte 32 * index of the mapped buffer pages (index < capacity = size / 32)
                *v = unsafe { ptr::read_volatile(self.cpu.add(index as usize * 8 + w)) };
            }
        }
        out
    }

    fn fence_load(&mut self) {
        fence(Ordering::Acquire);
    }
}

impl nr::NrIo for NrHw<'_> {
    fn service_fault(&mut self, pdb: u64, pdb_vid: bool, f: &Fault) -> rs::Serviced {
        crate::uvm_node::r620_service_fault(
            self.gpu_id,
            pdb,
            pdb_vid,
            f.fault_address,
            rs::fault_access_mask(f.access),
            nv_rs_core::uvm::managed::ServiceOperation::NonReplayableFaults,
        )
    }

    /// `uvm_hal_ampere_host_clear_faulted_channel_register` (uvm_ampere_host.c:108-142) with lock-free BAR0 accesses:
    /// the FAULTED bit of the channel's CHRAM register waited for (bounded), the RESET value written, a write barrier,
    /// the ChID to the runlist's internal doorbell. A runlist without both bases (zero) is never written.
    fn clear_faulted(&mut self, ch: &nr::NrChannel, engine: rf::EngineType) -> Result<(), nr::ClearError> {
        let (mask, value) = nr::clear_faulted(engine).ok_or(nr::ClearError::Engine)?;
        let b = nr::bases_of(self.bases, ch.runlist).ok_or(nr::ClearError::NoRunlist)?;
        if b.chram_pri_base == 0 || b.runlist_pri_base == 0 {
            return Err(nr::ClearError::NoRunlist);
        }
        let reg = u64::from(nr::chram_channel(b.chram_pri_base, ch.chid));
        let mut seen = false;
        for _ in 0..FAULTED_SPIN_US {
            let mut v = 0u32;
            if unsafe { nv_rs_pci_read32_irq(self.pci, reg, &mut v) } != 0 {
                return Err(nr::ClearError::Register);
            }
            if v & mask != 0 {
                seen = true;
                break;
            }
            ga10x_gsp::busy_us(1);
        }
        if !seen {
            return Err(nr::ClearError::NotFaulted);
        }
        if unsafe { nv_rs_pci_write32_irq(self.pci, reg, value) } != 0 {
            return Err(nr::ClearError::Register);
        }
        // wmb() (uvm_ampere_host.c:132)
        fence(Ordering::SeqCst);
        let doorbell = u64::from(b.runlist_pri_base) + u64::from(nr::RUNLIST_INTERNAL_DOORBELL);
        if unsafe { nv_rs_pci_write32_irq(self.pci, doorbell, nr::doorbell_token(ch.chid)) } != 0 {
            return Err(nr::ClearError::Register);
        }
        Ok(())
    }

    /// `schedule_kill_channel` (uvm_gpu_non_replayable_faults.c:572-603): the packet queued with its channel's
    /// identity ([`nr::KillQueue::push`]) and the kill work scheduled. If the queue is ever full, emit a bounded
    /// diagnostic immediately and still schedule the kill work so the queue drains promptly.
    fn kill(&mut self, ch: &nr::NrChannel, packet: &[u32; 8]) -> bool {
        if !self.kq.push(ch, packet) {
            if self.noted_kill_drops < NOTED_KILL_DROPS {
                self.noted_kill_drops += 1;
                ga10x_gsp::error(
                    self.pci,
                    b"R620 faults: non-replayable kill queue full, fatal fault dropped (ChID | runlist << 32, instance | aperture << 62, queued | capacity << 32, dropped total)\0",
                    u64::from(ch.chid) | u64::from(ch.runlist) << 32,
                    ch.inst_ptr | (ch.aperture as u64) << 62,
                    u64::from(self.kq.len) | (nr::KILL_QUEUE as u64) << 32,
                    self.kq.dropped_total,
                );
            }
            unsafe { nv_rs_uvm_r620_kill_schedule() };
            return false;
        }
        unsafe { nv_rs_uvm_r620_kill_schedule() };
        true
    }
}

/// Mode 3: one pass over the non-replayable client shadow buffer (`uvm_parent_gpu_service_non_replayable_fault_buffer`,
/// uvm_gpu_non_replayable_faults.c:858-893), under the fault service mutex: every queued packet popped and serviced
/// (`r620_nonreplay::service_one`, against the instance table, whose kill flags it sets), at most [`NR_PER_PASS`]; a
/// failed invalidate stops servicing (`lost`). How many were popped.
fn nr_pass(f: &mut Faults) -> u32 {
    if f.table.is_null() || !nr::can_poll(f.nr.registered, f.nr.owed, f.lost, f.nr.corrupt) {
        return 0;
    }
    if !f.nr.queue.is_null()
        && matches!(nr::pending(&mut NrQueue(f.nr.queue), f.nr.geo.capacity), nr::PendingState::Empty)
    {
        return 0;
    }
    // the table is on the heap, apart from `f` (kept for the module's life once allocated); the service mutex is held
    let table = unsafe { &mut *f.table };
    let ctx = f.st.ctx;
    let (pci, nbases) = (f.pci, (f.nbases as usize).min(MAX_BASES));
    let mut io = NrHw {
        pci,
        gpu_id: f.gpu_id,
        queue: f.nr.queue,
        cpu: f.nr.cpu,
        capacity: f.nr.geo.capacity,
        bases: &f.bases[..nbases],
        kq: &mut f.kq,
        noted_kill_drops: f.noted_kill_drops,
    };
    let cap = f.nr.geo.capacity;
    let mut popped = 0u32;
    let mut lost = false;
    while popped < NR_PER_PASS {
        let w = match nr::pop(&mut io, cap) {
            nr::Popped::Empty => break,
            nr::Popped::Corrupt => {
                f.nr.corrupt = f.nr.corrupt.saturating_add(1);
                unpublish_nr_peek();
                if f.nr.corrupt == 1 {
                    ga10x_gsp::error(
                        pci,
                        b"R620 faults: the non-replayable queue's header is not what was initialized, not read (capacity, 0, 0, 0)\0",
                        u64::from(cap),
                        0,
                        0,
                        0,
                    );
                }
                break;
            }
            nr::Popped::Packet(w) => w,
        };
        popped += 1;
        f.nr.pops = f.nr.pops.saturating_add(1);
        let (fault, out) = nr::service_one(&mut io, table, &ctx, &w);
        let (kind, chid, value) = match out {
            nr::NrOutcome::Serviced(ch) => {
                f.nr.serviced = f.nr.serviced.saturating_add(1);
                (1, ch.chid, ch.pdb)
            }
            nr::NrOutcome::Killed(ch)
            | nr::NrOutcome::KillAlreadyScheduled(ch)
            | nr::NrOutcome::KillRejected(ch) => {
                f.nr.killed = f.nr.killed.saturating_add(1);
                (2, ch.chid, ch.pdb)
            }
            nr::NrOutcome::Ignored(how) => {
                f.nr.ignored = f.nr.ignored.saturating_add(1);
                // 3: the channel's VA space is being destroyed (`Serviced::Gone`, stock's exit_no_channel)
                let why = match how {
                    rf::Lookup::UnknownInstance => 1,
                    rf::Lookup::NoSubcontextVaSpace => 2,
                    rf::Lookup::VaSpace(_) => 3,
                };
                (3, u32::MAX, why)
            }
            nr::NrOutcome::ClearFailed(ch, e, _) => {
                f.nr.clear_failed = f.nr.clear_failed.saturating_add(1);
                (4, ch.chid, e as u64)
            }
            nr::NrOutcome::Failed(ch, e, _) => {
                lost = true;
                (5, ch.chid, errno_note(Some(e)))
            }
        };
        if (kind != 1 || route_trace_enabled()) && f.nr.noted < NR_NOTED {
            f.nr.noted += 1;
            ga10x_gsp::note(
                pci,
                b"R620 faults: non-replayable (1 serviced, cleared | 2 killed | 3 ignored | 4 clear failed, killed | 5 invalidate failed, | ChID << 8, instance | aperture << 62, address, source for 1-2 | 1 unknown instance, 2 no subcontext VA space, 3 VA space being destroyed for 3 | clear error for 4 | errno for 5)\0",
                kind | u64::from(chid) << 8,
                fault.inst_ptr | (fault.inst_aperture as u64) << 62,
                fault.fault_address,
                if kind <= 2 { source_of(&fault) } else { value },
            );
        }
        if lost {
            break;
        }
    }
    let noted_kill_drops = io.noted_kill_drops;
    drop(io);
    f.noted_kill_drops = noted_kill_drops;
    if lost {
        f.lost = true;
        unpublish_nr_peek();
        ga10x_gsp::error(
            pci,
            b"R620 faults: a non-replayable fault's invalidate did not complete, servicing stops; the buffers are unregistered at the next UVM_REGISTER_GPU or the GPU's last UVM release (0, 0, 0, 0)\0",
            0,
            0,
            0,
            0,
        );
    }
    popped
}

/// `uvm_parent_gpu_non_replayable_buffer_flush` (uvm_gpu_non_replayable_faults.c:177-203) under the service mutex the
/// caller holds, after channels left the instance table (a channel's release, a VA space's teardown, RM's free of a
/// channel or its client): every packet queued now is popped and serviced as the poller would, so a released channel's
/// packets come back ignored (unknown instance) before its instance block can be reused and the next channel there
/// blamed for them (uvm_va_space.c:2049-2054: "All channels can generate non-replayable faults, so all must flush").
/// Bounded: the passes that cover a full queue, plus one. Nothing when the shadow buffer is not registered, owed,
/// corrupt, or servicing stopped (`lost`).
fn nr_drain_locked(f: &mut Faults) {
    if !nr::can_poll(f.nr.registered, f.nr.owed, f.lost, f.nr.corrupt) {
        return;
    }
    if !f.nr.queue.is_null()
        && matches!(nr::pending(&mut NrQueue(f.nr.queue), f.nr.geo.capacity), nr::PendingState::Empty)
    {
        return;
    }
    let passes = f.nr.geo.capacity.div_ceil(NR_PER_PASS).saturating_add(1);
    for _ in 0..passes {
        if f.lost || f.nr.corrupt != 0 || nr_pass(f) == 0 {
            break;
        }
    }
}

/// The queued kills whose channel left the instance table are dropped (under the service mutex the caller holds;
/// [`nr::KillQueue::purge`]).
fn purge_kills_locked(f: &mut Faults) {
    if f.table.is_null() || f.kq.is_empty() {
        return;
    }
    let table = unsafe { &*f.table };
    f.kq.purge(table);
}

/// The registration's buffer for `r620_service::register` / `unregister`: OS pages, CPU-cached (`kchan::MEMORY_CACHED`,
/// as the UVM channel's buffer), one DMA mapping per page for the GPU, a kernel mapping of them all; controls on
/// GSP-RM's internal client and subdevice through the runtime worker.
struct Buf<'a> {
    g: &'a mut Ga10xGpu,
    token: u64,
    cpu: *mut u32,
    pages: u32,
}

impl BufferIo for Buf<'_> {
    fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32> {
        let (client, subdevice) = (self.g.mem.info.client, self.g.mem.info.subdevice);
        self.g.rm_control(client, subdevice, cmd, params)
    }

    fn alloc_pages(&mut self, pages: u32) -> Result<(), i32> {
        let mut token = 0u64;
        let st = unsafe {
            nv_rs_rmapi_os_alloc_pages(
                u64::from(pages),
                0x1000,
                false,
                kchan::MEMORY_CACHED,
                &mut token,
            )
        };
        if st != 0 || token == 0 {
            return Err(ENOMEM);
        }
        let mapped = unsafe { nv_rs_rmapi_os_kernel_map(token, u64::from(pages) << 12) } == 0;
        let cpu = if mapped {
            (unsafe { nv_rs_rmapi_os_kernel_address(token) }) as usize as *mut u8
        } else {
            ptr::null_mut()
        };
        if cpu.is_null() {
            unsafe { nv_rs_rmapi_os_free_pages(token) };
            return Err(ENOMEM);
        }
        self.token = token;
        self.cpu = cpu.cast();
        self.pages = pages;
        Ok(())
    }

    fn page_dma(&mut self, index: u32) -> Option<u64> {
        let mut dma = 0u64;
        let st = unsafe {
            nv_rs_rmapi_os_page_dma(self.g.gpu_id, self.token, u64::from(index), &mut dma)
        };
        (st == 0).then_some(dma)
    }

    fn page_dma_batch(&mut self, start_page: u32, out: &mut [u64]) -> Result<(), u32> {
        if out.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            nv_rs_rmapi_os_page_dma_batch(
                self.g.gpu_id,
                self.token,
                u64::from(start_page),
                out.len() as u64,
                out.as_mut_ptr(),
            )
        };
        if st == 0 {
            Ok(())
        } else {
            Err(start_page)
        }
    }

    fn free_pages(&mut self) {
        if self.token != 0 {
            unsafe { nv_rs_rmapi_os_free_pages(self.token) };
        }
        self.token = 0;
        self.cpu = ptr::null_mut();
        self.pages = 0;
    }
}

/// The heap the servicer needs, allocated once (zeroed: valid all-zero) and kept for the module's life.
fn heap(f: &mut Faults) -> bool {
    if f.work.is_null() {
        f.work = unsafe { nv_rs_uvm_kvzalloc(core::mem::size_of::<Work>()) }.cast();
    }
    if f.table.is_null() {
        f.table = unsafe { nv_rs_uvm_kvzalloc(core::mem::size_of::<InstanceTable>()) }.cast();
    }
    if f.batch_state.is_null() {
        f.batch_state =
            unsafe { nv_rs_uvm_kvzalloc(core::mem::size_of::<crate::uvm_node::FaultBatchState>()) }
                .cast();
    }
    !f.work.is_null() && !f.table.is_null() && !f.batch_state.is_null()
}

/// A registration of an earlier session that no UNREGISTER answered (its stop could not send it): its pages are kept
/// for the module's life and the state starts over.
fn forget_stale(f: &mut Faults, g: *mut Ga10xGpu) {
    if !f.registered || f.layer == g {
        return;
    }
    ga10x_gsp::error(
        f.pci,
        b"R620 faults: a registration from an earlier session was never unregistered, its pages are kept (pages, owed, 0, 0)\0",
        u64::from(f.pages),
        u64::from(f.owed),
        0,
        0,
    );
    f.kept = f.kept.saturating_add(1);
    clear_registration(f);
}

fn clear_registration(f: &mut Faults) {
    unpublish_nr_peek();
    f.registered = false;
    f.owed = false;
    f.lost = false;
    // a registration from an earlier session forgotten with its non-replayable buffer: those pages are kept too
    f.nr = NR_EMPTY;
    f.kq.reset();
    f.noted_kill_drops = 0;
    f.nbases = 0;
    f.flush_owed = false;
    f.gr_flush_owed = false;
    f.layer = ptr::null_mut();
    f.token = 0;
    f.cpu = ptr::null_mut();
    f.pages = 0;
    if !f.table.is_null() {
        unsafe { (*f.table).clear() };
    }
    if !f.batch_state.is_null() {
        unsafe { (*f.batch_state).reset() };
    }
}

/// Mode 2's registration at a UVM_REGISTER_GPU (RM API node lock and `nv_rs_uvm_lock` held): when the buffer is not
/// registered, no registration failed in this session, the UVM kernel channel is Ready and the probe gave a
/// registrable size (`r620_service::may_register`), the buffer is allocated and registered (`r620_service::register`,
/// the REGISTER RPC sent without the service mutex), then, under it, UVM's reinit (GET, PUT, prefetch faults enabled)
/// and the poller started. Any failure is noted and leaves the buffer unregistered for the session; the managed paths
/// are untouched.
#[inline(never)]
fn register_if_ready(g: &mut Ga10xGpu) {
    let me: *mut Ga10xGpu = g;
    let (registered, lost) = {
        let svc = Svc::lock();
        let f = svc.faults();
        forget_stale(f, me);
        (f.registered, f.registered && f.lost && f.layer == me)
    };
    if lost {
        // the UVM kernel channel stopped taking pushes while registered: unregistered now, not again this session
        g.faults.failed = true;
        release_buffer(g, 2);
        return;
    }
    let geo = match g.faults.geo_state {
        1 => Some(Ok(g.faults.geo)),
        2 => Some(Err(Unfit::Empty)),
        _ => None,
    };
    let ready = g.uvmch.state == ChState::Ready;
    let geo = match rs::may_register(mode(), ready, registered, g.faults.failed, geo) {
        Ok(geo) => geo,
        Err(Hold::Registered) | Err(Hold::NotMode2) => return,
        Err(h) => {
            if !g.faults.hold_noted {
                g.faults.hold_noted = true;
                ga10x_gsp::error(
                    g.pci,
                    b"R620 faults: mode 2 does not register the buffer (1 the UVM kernel channel is not Ready | 2 a registration failed in this session | 3 no registrable size, UVM channel state, 0, 0)\0",
                    match h {
                        Hold::ChannelNotReady => 1,
                        Hold::FailedThisSession => 2,
                        _ => 3,
                    },
                    g.uvmch.state as u64,
                    0,
                    0,
                );
            }
            return;
        }
    };
    let heap_ok = {
        let svc = Svc::lock();
        heap(svc.faults())
    };
    let Ok(mut params) = crate::ga10x_mem::params(rf::GMMU_REGISTER_FAULT_BUFFER_PARAMS) else {
        register_failed(g, RegisterFail::Alloc(ENOMEM), 0);
        return;
    };
    if !heap_ok {
        register_failed(g, RegisterFail::Alloc(ENOMEM), 0);
        return;
    }
    let start = ga10x_gsp::now_ns();
    let (r, token, cpu, pages) = {
        let mut buf = Buf {
            g: &mut *g,
            token: 0,
            cpu: ptr::null_mut(),
            pages: 0,
        };
        let r = rs::register(&mut buf, &geo, params.get());
        (r, buf.token, buf.cpu, buf.pages)
    };
    drop(params);
    if let Err(e) = r {
        register_failed(g, e, if e.freed() { 0 } else { token });
        return;
    }
    let trace = route_trace_enabled();
    let first_dma = if trace {
        let mut dma = 0u64;
        unsafe { nv_rs_rmapi_os_page_dma(g.gpu_id, token, 0, &mut dma) };
        dma
    } else {
        0
    };
    let ctx = rs::decode_ctx(g.gr_litter_gpcs, g.gr_litter_tpc_per_gpc, unsafe {
        nv_rs_uvm_cpu_va_bits()
    });
    let (get, put, ctrl, enabled) = {
        let svc = Svc::lock();
        let f = svc.faults();
        f.registered = true;
        f.owed = false;
        f.layer = me;
        f.gpu_id = g.gpu_id;
        f.pci = g.pci;
        f.token = token;
        f.cpu = cpu;
        f.pages = pages;
        f.st = ServiceState::new(geo.max_faults, ctx);
        // mode 3 (managed plan S4a): faults inside the owner's managed blocks are serviced, not cancelled
        f.st.servicing = mode() == 3;
        f.noted_cancels = 0;
        f.noted_passes = 0;
        f.noted_errors = 0;
        f.noted_serviced = 0;
        f.poll = PollStats::EMPTY;
        f.kq.reset();
        f.noted_stale = 0;
        f.noted_kill_drops = 0;
        f.noted_rm_freed = 0;
        f.flush_owed = false;
        f.gr_flush_owed = false;
        unsafe { (*f.table).clear() };
        if !f.batch_state.is_null() {
            unsafe { (*f.batch_state).reset() };
        }
        let lock = ServiceLock::taken();
        let mut hw = Hw::of(f);
        let enabled = rs::start(&mut hw, &lock, &mut f.st);
        (
            f.st.ring.cached_get,
            f.st.ring.cached_put,
            hw.read_prefetch_ctrl(),
            enabled,
        )
    };
    if trace {
        ga10x_gsp::note(
            g.pci,
            b"R620 faults: replayable buffer registered (size, 4 KiB pages, first page DMA address, ns)\0",
            u64::from(geo.size),
            u64::from(pages),
            first_dma,
            ga10x_gsp::now_ns().saturating_sub(start),
        );
        ga10x_gsp::note(
            g.pci,
            b"R620 faults: cancel-only service starts (GET, PUT, PAGE_FAULT_CTRL, uTLBs per GPC | uTLBs << 16 | CPU VA bits << 32 | prefetch faults enabled << 40)\0",
            u64::from(get),
            u64::from(put),
            opt(ctrl),
            u64::from(ctx.utlb_per_gpc)
                | u64::from(ctx.utlb_count) << 16
                | u64::from(ctx.cpu_va_bits) << 32
                | u64::from(enabled) << 40,
        );
    }
    let nr_registered = if mode() == 3 { nr_register(g) } else { false };
    // Managed plan S5/S6: pre-warm the VRAM pool asynchronously at mode-3/4 fault-buffer registration.
    if nv_rs_core::uvm::managed::is_vram_mode(crate::uvm_node::managed_mode()) && nr_registered {
        crate::uvm_node::r620_vram_pool_activate(g.gpu_id);
    }
    if irq_param() == 1 {
        if g.faults.leaf_valid {
            NR_KICKS.store(0, Ordering::Relaxed);
            // Mandatory pre-prepare publish: nv_rs_irq_prepare synchronously calls R620_IRQ_OPS.mask (irq_adapter.c:116).
            {
                let mut guard = IntrLock::lock();
                let ir = guard.state();
                ir.pci = g.pci;
                ir.st.prepare(g.faults.leaf, get, crate::irq::MSI);
            }
            match crate::ga10x_events::r620_attach_fault_irq(g) {
                Ok(irq_mode) => {
                    if trace {
                        ga10x_gsp::note(
                            g.pci,
                            b"R620 faults: hardware IRQ delivery armed (vector, leaf | bit << 8 | top_bit << 16, irq_mode, initial GET)\0",
                            u64::from(g.faults.leaf.vector),
                            u64::from(g.faults.leaf.leaf)
                                | (u64::from(g.faults.leaf.bit) << 8)
                                | (u64::from(g.faults.leaf.top_bit()) << 16),
                            u64::from(irq_mode),
                            u64::from(get),
                        );
                    }
                    if nr_registered {
                        unsafe { nv_rs_uvm_r620_nr_work_start() };
                    }
                    return;
                }
                Err(rc) => {
                    {
                        let mut guard = IntrLock::lock();
                        let ir = guard.state();
                        ir.st.reset_to_poll(ri::IrqMode::FallbackPoll);
                        ir.st.stats.fallback = true;
                        ir.pci = ptr::null_mut();
                    }
                    ga10x_gsp::error(
                        g.pci,
                        b"R620 faults: hardware IRQ attach failed, falling back to adaptive polling (errno, vector, leaf, 0)\0",
                        errno_note(Some(rc)),
                        u64::from(g.faults.leaf.vector),
                        u64::from(g.faults.leaf.leaf),
                        0,
                    );
                }
            }
        } else {
            {
                let mut guard = IntrLock::lock();
                let ir = guard.state();
                ir.st.reset_to_poll(ri::IrqMode::FallbackPoll);
                ir.st.stats.fallback = true;
                ir.pci = ptr::null_mut();
            }
            ga10x_gsp::error(
                g.pci,
                b"R620 faults: uvm_r620_fault_irq=1 without verified UVM-owned fault LeafBit from probe, falling back to adaptive polling (0, 0, 0, 0)\0",
                0,
                0,
                0,
                0,
            );
        }
    }
    unsafe { nv_rs_uvm_r620_fault_poll_start() };
}

/// Mode 3: the non-replayable client shadow buffer allocated and registered as CPU-RM does for UVM's
/// `REGISTER_NON_REPLAY_BUF` on a GSP client (`kgmmuClientShadowFaultBufferAllocate_IMPL`, kern_gmmu.c:1916-1990): the
/// queue's page (contiguous, CPU-cached) initialized empty (`queueInitNonManaged`), the buffer's pages (CPU-cached,
/// 4 KiB: the documented fallback of `memdescSetPageSize(.., RM_PAGE_SIZE_HUGE)`, :1633-1643), then
/// `REGISTER_CLIENT_SHADOW_FAULT_BUFFER` with the queue's and every page's GPU address on GSP-RM's internal client and
/// subdevice, the RPC sent without the service mutex. The runlists' PRI bases are copied from the device info table
/// for the CHRAM clear. A failure is noted and leaves only the non-replayable path off: GSP-RM keeps servicing those
/// faults itself (an RC), as before. Returns true iff registration succeeded.
#[inline(never)]
fn nr_register(g: &mut Ga10xGpu) -> bool {
    let pci = g.pci;
    let geo = if g.faults.nr_known {
        nr::ShadowGeometry::new(g.faults.nr_size, g.faults.nr_metadata_size)
    } else {
        Err(nr::ShadowUnfit::Empty)
    };
    let geo = match geo {
        Ok(geo) => geo,
        Err(e) => {
            let (reason, pages) = match e {
                nr::ShadowUnfit::Empty => (1, 0),
                nr::ShadowUnfit::TooManyPages(p) => (2, p),
            };
            ga10x_gsp::error(
                pci,
                b"R620 faults: no non-replayable shadow buffer, CE and PBDMA faults stay with GSP-RM (1 no size | 2 too many pages, pages, size, metadata size)\0",
                reason,
                u64::from(pages),
                u64::from(g.faults.nr_size),
                u64::from(g.faults.nr_metadata_size),
            );
            return false;
        }
    };
    // the runlists' PRI bases come from the device info table (read once per session; the UVM channel's build read it)
    let _ = g.r620_devinfo();
    let start = ga10x_gsp::now_ns();
    let Some((queue_token, queue, queue_dma)) = nr_alloc_queue(g, &geo) else {
        nr_failed(pci, 1, 0);
        return false;
    };
    let mut buf = Buf {
        g: &mut *g,
        token: 0,
        cpu: ptr::null_mut(),
        pages: 0,
    };
    if buf.alloc_pages(geo.pages).is_err() {
        unsafe { nv_rs_rmapi_os_free_pages(queue_token) };
        nr_failed(pci, 2, u64::from(geo.pages));
        return false;
    }
    let Ok(mut params) = crate::ga10x_mem::params(nr::REGISTER_SHADOW_PARAMS) else {
        buf.free_pages();
        unsafe { nv_rs_rmapi_os_free_pages(queue_token) };
        nr_failed(pci, 1, 0);
        return false;
    };
    let p = params.get();
    let first_dma = if nr::register_header(p, queue_dma, &geo).is_some() {
        fill_nr_register_ptes(&mut buf, p, geo.pages)
    } else {
        None
    };
    let Some(first_dma) = first_dma else {
        drop(params);
        buf.free_pages();
        unsafe { nv_rs_rmapi_os_free_pages(queue_token) };
        nr_failed(pci, 3, 0);
        return false;
    };
    let r = buf.internal_control(nr::REGISTER_SHADOW_CMD, &mut p[..nr::REGISTER_SHADOW_PARAMS]);
    drop(params);
    let (token, cpu) = (buf.token, buf.cpu);
    match r {
        Ok(0) => {}
        Ok(st) => {
            buf.free_pages();
            unsafe { nv_rs_rmapi_os_free_pages(queue_token) };
            nr_failed(pci, 4, u64::from(st));
            return false;
        }
        Err(e) => {
            // GSP-RM may hold the pages: kept for the module's life
            let svc = Svc::lock();
            svc.faults().kept = svc.faults().kept.saturating_add(1);
            drop(svc);
            nr_failed(pci, 5, errno_note(Some(e)));
            return false;
        }
    }
    let mut collected_bases = [NO_BASES; MAX_BASES];
    let (nbases, bases_overflow) = collect_runlist_bases(g, &mut collected_bases, route_trace_enabled(), start);
    let n = g.num_engines.min(g.engines.len());
    {
        let svc = Svc::lock();
        let f = svc.faults();
        f.nr = Nr {
            registered: true,
            geo,
            queue_token,
            queue,
            token,
            cpu,
            ..NR_EMPTY
        };
        for i in 0..MAX_BASES {
            f.bases[i] = collected_bases[i];
        }
        f.nbases = nbases as u32;
    }
    if bases_overflow > 0 {
        ga10x_gsp::error(
            pci,
            b"R620 faults: runlist PRI base table full, some runlists omitted (stored, capacity, omitted, engines)\0",
            nbases as u64,
            MAX_BASES as u64,
            u64::from(bases_overflow),
            n as u64,
        );
    }
    // Publish lockless NR peek atomics (Relaxed cap, Release queue ptr) before nr_work_start.
    NR_PEEK_CAP.store(geo.capacity, Ordering::Relaxed);
    NR_PEEK_QUEUE.store(queue, Ordering::Release);
    // Gate routine informational registration notes behind gsp_route_trace (all error paths above stay unconditional).
    if route_trace_enabled() {
        ga10x_gsp::note(
            pci,
            b"R620 faults: non-replayable shadow buffer registered (size, metadata size, pages | capacity << 32, first page DMA address)\0",
            u64::from(geo.size),
            u64::from(geo.metadata_size),
            u64::from(geo.pages) | u64::from(geo.capacity) << 32,
            first_dma,
        );
    }
    true
}

#[inline(never)]
fn collect_runlist_bases(
    g: &mut Ga10xGpu,
    out: &mut [nr::RunlistBases; MAX_BASES],
    trace: bool,
    start: u64,
) -> (usize, u32) {
    use nv_rs_core::gpu::gsp_gmc::rm_layout;
    use nv_rs_core::gpu::gsp_objects::{
        device_info_entry, device_info_header, DEVICE_INFO_ENTRY_620, DEVICE_INFO_TABLE_CMD,
    };
    let len = rm_layout::device_info_table_bytes();
    let stride = rm_layout::device_info_entry_bytes();
    let mut nbases = 0usize;
    let mut overflow = 0u32;
    if stride < DEVICE_INFO_ENTRY_620 {
        return (0, 0);
    }
    let Ok(mut p) = crate::ga10x_mem::params(len) else {
        return (0, 0);
    };
    let mut base = 0u32;
    for _ in 0..4 {
        let b = p.get();
        nv_rs_core::gpu::ga10x_gsp::zero(b);
        if nv_rs_core::gpu::ga10x_gsp::wr32(b, 0, base).is_err() {
            break;
        }
        if g.internal_control(DEVICE_INFO_TABLE_CMD, &mut b[..len]).is_err() {
            break;
        }
        let Some((n, more)) = device_info_header(b) else {
            break;
        };
        for i in 0..n {
            if let Some(e) = device_info_entry(b, i) {
                let entry = nr::RunlistBases {
                    runlist: e.runlist,
                    runlist_pri_base: e.runlist_pri_base,
                    chram_pri_base: e.chram_pri_base,
                };
                if !nr::push_bases(out, &mut nbases, entry) {
                    overflow = overflow.saturating_add(1);
                }
                if trace {
                    ga10x_gsp::note(
                        g.pci,
                        b"R620 faults: runlist PRI bases for the CHRAM clear (runlist, RUNLIST_PRI_BASE, CHRAM_PRI_BASE, RM engine type | ns << 16)\0",
                        u64::from(e.runlist),
                        u64::from(e.runlist_pri_base),
                        u64::from(e.chram_pri_base),
                        u64::from(e.rm_engine_type) | ga10x_gsp::now_ns().saturating_sub(start) << 16,
                    );
                }
            }
        }
        if !more || n == 0 {
            break;
        }
        base += n as u32;
    }
    (nbases, overflow)
}

/// Fills `nr::REGISTER_SHADOW_PARAMS` PTE entries in 64-page chunks (512 B stack) using
/// `nv_rs_rmapi_os_page_dma_batch` (O6b), returning the first page's DMA address on success.
#[inline(never)]
fn fill_nr_register_ptes(buf: &mut Buf<'_>, p: &mut [u8], pages: u32) -> Option<u64> {
    let mut chunk = core::mem::MaybeUninit::<[u64; 64]>::uninit();
    let ptr = chunk.as_mut_ptr().cast::<u64>();
    let mut first_dma = 0u64;
    let mut start = 0u32;
    while start < pages {
        let n = (pages - start).min(64) as usize;
        let st = unsafe {
            nv_rs_rmapi_os_page_dma_batch(buf.g.gpu_id, buf.token, u64::from(start), n as u64, ptr)
        };
        if st != 0 {
            return None;
        }
        for i in 0..n {
            let dma = unsafe { ptr::read(ptr.add(i)) };
            let idx = start + i as u32;
            if idx == 0 {
                first_dma = dma;
            }
            if !nr::register_pte(p, idx, dma) {
                return None;
            }
        }
        start += n as u32;
    }
    Some(first_dma)
}

/// The queue's page: one contiguous CPU-cached page (`_kgmmuClientShadowFaultBufferQueueAllocate`, kern_gmmu.c:
/// 1523-1531), mapped, initialized empty for `geo.capacity` packets; its token, CPU address and GPU address.
fn nr_alloc_queue(g: &mut Ga10xGpu, geo: &nr::ShadowGeometry) -> Option<(u64, *mut u64, u64)> {
    let mut token = 0u64;
    let st = unsafe { nv_rs_rmapi_os_alloc_pages(1, 0x1000, true, kchan::MEMORY_CACHED, &mut token) };
    if st != 0 || token == 0 {
        return None;
    }
    let mapped = unsafe { nv_rs_rmapi_os_kernel_map(token, 0x1000) } == 0;
    let cpu = if mapped {
        (unsafe { nv_rs_rmapi_os_kernel_address(token) }) as usize as *mut u64
    } else {
        ptr::null_mut()
    };
    let mut dma = 0u64;
    if cpu.is_null() || unsafe { nv_rs_rmapi_os_page_dma(g.gpu_id, token, 0, &mut dma) } != 0 {
        unsafe { nv_rs_rmapi_os_free_pages(token) };
        return None;
    }
    let mut q = NrQueue(cpu);
    // the whole header zeroed word by word, then the stock init
    for off in (0..nr::QUEUE_BYTES).step_by(8) {
        nr::QueueMem::wr64(&mut q, off, 0);
    }
    nr::queue_init(&mut q, geo.capacity);
    Some((token, cpu, dma))
}

/// The queue header's page, for its initialization.
struct NrQueue(*mut u64);

impl nr::QueueMem for NrQueue {
    fn rd64(&mut self, offset: usize) -> u64 {
        unsafe { ptr::read_volatile(self.0.add(offset / 8)) }
    }
    fn wr64(&mut self, offset: usize, value: u64) {
        if offset + 8 <= nr::QUEUE_BYTES {
            unsafe { ptr::write_volatile(self.0.add(offset / 8), value) };
        }
    }
    fn packet(&mut self, _index: u64) -> [u32; 8] {
        [0; 8]
    }
    fn fence_load(&mut self) {
        fence(Ordering::Acquire);
    }
}

fn nr_failed(pci: *mut c_void, reason: u64, value: u64) {
    ga10x_gsp::error(
        pci,
        b"R620 faults: REGISTER_CLIENT_SHADOW_FAULT_BUFFER failed, CE and PBDMA faults stay with GSP-RM (1 no memory | 2 pages | 3 DMA address | 4 RM status | 5 no answer, value, 0, 0)\0",
        reason,
        value,
        0,
        0,
    );
}

/// The non-replayable buffer's UNREGISTER (`kgmmuClientShadowFaultBufferUnregister_IMPL`, kern_gmmu.c:1858-1909: the
/// type as parameters, then `queueDestroy`) through `control` (command, parameters); its pages freed only after a 0
/// (deviation: stock logs a failure and frees, :1895-1901; here they are kept for the module's life).
fn nr_unregister(
    pci: *mut c_void,
    n: &Nr,
    mut control: impl FnMut(u32, &mut [u8]) -> Result<u32, i32>,
    when: u64,
) {
    let mut params = nr::unregister_params();
    match control(nr::UNREGISTER_SHADOW_CMD, &mut params) {
        Ok(0) => {
            unsafe {
                nv_rs_rmapi_os_free_pages(n.token);
                nv_rs_rmapi_os_free_pages(n.queue_token);
            }
            if when != 0 || route_trace_enabled() {
                ga10x_gsp::note(
                    pci,
                    b"R620 faults: UNREGISTER_CLIENT_SHADOW_FAULT_BUFFER answered, pages freed (pages, 0 last UVM release | 1 session end | 2 the UVM channel was lost, popped, serviced | killed << 32)\0",
                    u64::from(n.geo.pages),
                    when,
                    n.pops,
                    n.serviced | n.killed << 32,
                );
            }
        }
        r => {
            {
                let svc = Svc::lock();
                svc.faults().kept = svc.faults().kept.saturating_add(1);
            }
            let (value, no_answer) = match r {
                Err(e) => (errno_note(Some(e)), 1),
                Ok(st) => (u64::from(st), 0),
            };
            ga10x_gsp::error(
                pci,
                b"R620 faults: UNREGISTER_CLIENT_SHADOW_FAULT_BUFFER not confirmed, its pages are kept (status or errno, 1 no answer, pages, when)\0",
                value,
                no_answer,
                u64::from(n.geo.pages),
                when,
            );
        }
    }
    if n.kill_dropped > 0 {
        ga10x_gsp::error(
            pci,
            b"R620 faults: fatal non-replayable kills dropped while kill queue was full during this registration (dropped total, queue capacity, killed, popped)\0",
            n.kill_dropped,
            nr::KILL_QUEUE as u64,
            n.killed,
            n.pops,
        );
    }
}

/// A registration that failed: noted, not tried again in this session; `kept` (non-zero): the token of pages GSP-RM
/// may hold (no answer), kept for the module's life.
fn register_failed(g: &mut Ga10xGpu, e: RegisterFail, kept: u64) {
    g.faults.failed = true;
    let (reason, value) = match e {
        RegisterFail::Alloc(errno) => (1, errno_note(Some(errno))),
        RegisterFail::TooManyPages(p) => (2, u64::from(p)),
        RegisterFail::Dma(i) => (3, u64::from(i)),
        RegisterFail::Params => (4, 0),
        RegisterFail::Status(st) => (5, u64::from(st)),
        RegisterFail::NoAnswer(errno) => (6, errno_note(Some(errno))),
    };
    if kept != 0 {
        let svc = Svc::lock();
        let f = svc.faults();
        f.kept = f.kept.saturating_add(1);
    }
    ga10x_gsp::error(
        g.pci,
        b"R620 faults: REGISTER_FAULT_BUFFER failed, nothing registered for this session (1 no memory | 2 too many pages | 3 no DMA address | 4 parameters | 5 RM status | 6 no answer, errno or status or page, pages kept, 0)\0",
        reason,
        value,
        u64::from(kept != 0),
        0,
    );
}

/// UVM_REGISTER_CHANNEL retained the R620 channel `info` in the GPU VA space whose tree is rooted at `pdb`
/// (`KernelUvmBackend::retain_channel_into`; the RM API node's lock and the UVM lock held, neither `managed_sem` nor a
/// block mutex): with the buffer registered, it enters the instance table (`uvm_parent_gpu_add_user_channel`,
/// uvm_user_channel.c:684), after the flush an RM free left owed ([`rm_freed`]); kills of an entry it replaces go.
pub(crate) fn channel_entered(pdb: nv_rs_core::gpu::uvm_push::Phys, info: &ChannelInfo) {
    if !registers() || !info.instance.valid || pdb.address == 0 {
        return;
    }
    let svc = Svc::lock();
    let f = svc.faults();
    if !f.registered || f.owed || f.table.is_null() {
        return;
    }
    let i = &info.instance;
    let e = InstanceEntry {
        aperture: if i.sysmem {
            Aperture::Sys
        } else {
            Aperture::Vid
        },
        inst_ptr: i.base,
        runlist: info.runlist_id,
        tsg_id: info.tsg.unwrap_or(u32::MAX),
        in_subctx: i.in_subctx,
        subctx_id: i.subctx_id,
        tsg_max_subctx: i.tsg_max_subctx,
        smc_ve_id_offset: i.smc_ve_id_offset,
        va_space: pdb.address,
        va_space_vid: pdb.aperture == nv_rs_core::gpu::uvm_push::Aperture::Vid,
        chid: i.chid,
    };
    // channels RM freed before UVM released them left the table without the flush stock does at a channel's deferred
    // free: it runs now, before a new channel (perhaps on one of their instance blocks) can be blamed for their packets
    flush_owed_locked(f);
    let entered = unsafe { (*f.table).insert(info.token, e, i.gr) };
    // an entry replaced for the same instance block (a channel that went without its release): its kills go
    purge_kills_locked(f);
    if !entered {
        ga10x_gsp::error(
            f.pci,
            b"R620 faults: instance table full, the channel's faults find no VA space (entries, ChID, 0, 0)\0",
            rs::INSTANCE_TABLE_ENTRIES as u64,
            u64::from(i.chid),
            0,
            0,
        );
    }
}

/// The deferred channel free of the channel `token` (`KernelUvmBackend::release_channel`; the RM API node's lock and
/// the UVM lock held; neither `managed_sem` nor a block mutex): its entry leaves the table and its queued kills go;
/// then `uvm_deferred_free_object_channel` (uvm_va_space.c:2043-2066): the non-replayable queue is drained for every
/// channel, whatever its engine ("All channels can generate non-replayable faults, so all must flush", :2049-2054;
/// [`nr_drain_locked`]), and for a GR channel the replayable buffer is flushed with a replay START (:2056-2061), so no
/// later fault packet of a reused instance pointer is attributed to it. Pushes only, no RPC.
pub(crate) fn channel_released(token: u64) {
    if !registers() {
        return;
    }
    let svc = Svc::lock();
    let f = svc.faults();
    if f.table.is_null() {
        return;
    }
    let gr = unsafe { (*f.table).remove(token) }.is_some_and(|(_, gr)| gr);
    purge_kills_locked(f);
    if !f.registered || f.owed || f.lost {
        return;
    }
    // the non-replayable queue first, then the replayable buffer, in stock's order (uvm_va_space.c:2052-2061); a flush
    // that RM's free of other channels left owed is covered by this one
    nr_drain_locked(f);
    if (gr || f.gr_flush_owed) && !f.lost {
        flush_locked(f);
    }
    f.flush_owed = false;
    f.gr_flush_owed = false;
}

/// The GPU VA space whose tree is rooted at `pdb` is destroyed (`KernelUvmBackend::destroy_gpu_va_space`, after the tree
/// was detached, before its UNSET_PAGE_DIRECTORY; the RM API node's lock and the UVM lock held, `managed_sem` not).
/// Its channels were released already (`remove_gpu_va_space`: stop, detach, release); any still entered leave now with
/// their queued kills, and the buffers are flushed before the tree can go (the non-replayable queue drained, then the
/// replayable buffer, as at a channel's release, uvm_va_space.c:2049-2061), as stock flushes a VA space's channels'
/// faults before its UNSET.
pub(crate) fn tree_destroyed(pdb: nv_rs_core::gpu::uvm_push::Phys) {
    if !registers() || pdb.address == 0 {
        return;
    }
    let svc = Svc::lock();
    let f = svc.faults();
    if f.table.is_null() {
        return;
    }
    let n = unsafe {
        (*f.table).remove_pdb_aperture(
            pdb.address,
            pdb.aperture == nv_rs_core::gpu::uvm_push::Aperture::Vid,
        )
    };
    purge_kills_locked(f);
    if n == 0 || !f.registered || f.owed || f.lost {
        return;
    }
    ga10x_gsp::note(
        f.pci,
        b"R620 faults: channels still entered when their VA space's tree goes, the buffers are flushed first (PDB, channels, 0, 0)\0",
        pdb.address,
        u64::from(n),
        0,
        0,
    );
    nr_drain_locked(f);
    if !f.lost {
        flush_locked(f);
    }
    f.flush_owed = false;
    f.gr_flush_owed = false;
}

/// How many RM frees of channels still in the instance table a registration notes.
const NOTED_RM_FREED: u32 = 8;

/// GSP-RM confirmed the free of the R620 GPU `gpu_id`'s channel `client`/`object` (`object` given), or of the client
/// `client` with its channels (`ga10x_objects::obj_free` / `client_free`, the RM API node's lock held, nothing of the UVM
/// node): channels UVM still has in the instance table leave it with their queued kills, since their instance blocks
/// and ChIDs can now be handed to the next channel. Stock cannot get here: UVM retains each registered channel
/// (`nvUvmInterfaceRetainChannel`, uvm_user_channel.c:141; released at its deferred free, :891), so RM keeps the
/// instance block until UVM has flushed the buffers (uvm_va_space.c:2049-2061); this driver has no retainer, and a
/// process's RM file often closes before its UVM file. The flush owed by that release runs before the next channel is
/// entered ([`channel_entered`]) or at the next release, under the UVM lock; nothing is pushed from here (the caller
/// holds the GPU's layer). Modes 2 and 3 only.
pub(crate) fn rm_freed(gpu_id: u32, client: u32, object: Option<u32>) {
    if !registers() {
        return;
    }
    let svc = Svc::lock();
    let f = svc.faults();
    if f.table.is_null() || !f.registered || f.owed || f.gpu_id != gpu_id {
        return;
    }
    let (n, gr) = match object {
        Some(o) => {
            let token = (u64::from(client) << 32) | u64::from(o);
            match unsafe { (*f.table).remove(token) } {
                Some((_, gr)) => (1, gr),
                None => (0, false),
            }
        }
        None => unsafe { (*f.table).remove_client(client) },
    };
    if n == 0 {
        return;
    }
    purge_kills_locked(f);
    f.rm_freed = f.rm_freed.saturating_add(u64::from(n));
    f.flush_owed = true;
    f.gr_flush_owed |= gr;
    if f.noted_rm_freed < NOTED_RM_FREED {
        f.noted_rm_freed += 1;
        ga10x_gsp::note(
            f.pci,
            b"R620 faults: RM freed channels still in the instance table, they leave it; the buffers are flushed before the next channel enters (client, object or ffffffff for the client, channels | GR << 32, since the registration)\0",
            u64::from(client),
            object.map_or(u64::from(u32::MAX), u64::from),
            u64::from(n) | u64::from(gr) << 32,
            f.rm_freed,
        );
    }
}

/// The flush [`rm_freed`] left owed, under the service mutex the caller holds (a UVM ioctl's, with the RM API node's
/// lock and the UVM lock): the non-replayable queue drained, the replayable buffer flushed when a GR channel went.
fn flush_owed_locked(f: &mut Faults) {
    if !f.flush_owed || !f.registered || f.owed || f.lost {
        return;
    }
    nr_drain_locked(f);
    if f.gr_flush_owed && !f.lost {
        flush_locked(f);
    }
    f.flush_owed = false;
    f.gr_flush_owed = false;
}

/// Brackets `rs::buffer_flush` under `FaultService` with `pause_step`/`resume_step` under `FaultIntr`
/// (stock `uvm_parent_gpu_replayable_faults_isr_lock`/`unlock`, S7 §1.5(e) & W5).
struct FaultIrqMaskGuard {
    active: bool,
}

impl FaultIrqMaskGuard {
    fn pause() -> Self {
        if irq_param() != 1 {
            return Self { active: false };
        }
        let mut guard = IntrLock::lock();
        let ir = guard.state();
        let mut hw = IntrHw(ir.pci);
        ir.st.pause_step(&mut hw);
        Self { active: true }
    }

    fn resume(self, cached_get: u32) {
        if !self.active {
            return;
        }
        let mut guard = IntrLock::lock();
        let ir = guard.state();
        let mut hw = IntrHw(ir.pci);
        ir.st.resume_step(&mut hw, cached_get);
    }
}

/// `uvm_gpu_replayable_buffer_flush` under the service mutex the caller holds.
fn flush_locked(f: &mut Faults) {
    if f.work.is_null() || f.cpu.is_null() {
        return;
    }
    let irq_guard = FaultIrqMaskGuard::pause();
    let lock = ServiceLock::taken();
    let mut hw = Hw::of(f);
    let w = unsafe { &mut *f.work };
    if let Err(e) = rs::buffer_flush(&mut hw, &lock, &mut f.st, w) {
        if f.noted_errors < NOTED_ERRORS {
            f.noted_errors += 1;
            ga10x_gsp::error(
                f.pci,
                b"R620 faults: buffer flush at a channel's release did not complete (1 push | 2 VALID never seen, errno, GET, PUT)\0",
                match e {
                    rs::ServiceError::Push(_) => 1,
                    rs::ServiceError::SpinGaveUp => 2,
                },
                match e {
                    rs::ServiceError::Push(errno) => errno_note(Some(errno)),
                    rs::ServiceError::SpinGaveUp => 0,
                },
                u64::from(f.st.ring.cached_get),
                u64::from(f.st.ring.cached_put),
            );
        }
    }
    irq_guard.resume(f.st.ring.cached_get);
}

/// Stops all fault delivery for `g` in strict teardown order (S7 §3.6):
/// mask leaf -> detach/quiesce/close `nv_rs_irq` (`synchronize_irq`, `module_put`) ->
/// stop `nr_work` -> unpublish `NR_PEEK_QUEUE` -> stop `fault_work`.
/// Idempotent; caller MUST NOT hold `FaultService` or `FaultIntr`.
#[inline(never)]
fn stop_delivery(g: &mut Ga10xGpu) {
    if irq_param() == 1 {
        {
            let mut guard = IntrLock::lock();
            let ir = guard.state();
            let mut hw = IntrHw(ir.pci);
            ir.st.disable_leaf_step(&mut hw);
        }
        crate::ga10x_events::r620_detach_fault_irq(g);
    }
    unsafe { nv_rs_uvm_r620_nr_work_stop() };
    unpublish_nr_peek();
    unsafe { nv_rs_uvm_r620_fault_poll_stop() };
}

/// Snapshots per-registration IRQ stats and clears `INTR` after delivery has stopped.
fn take_irq_stats() -> Option<ri::IrqStats> {
    if irq_param() != 1 {
        return None;
    }
    let kicks = NR_KICKS.swap(0, Ordering::Relaxed);
    let mut guard = IntrLock::lock();
    let ir = guard.state();
    let mut stats = ir.st.stats;
    stats.nr_kicks = kicks;
    ir.st.reset_to_poll(ri::IrqMode::PollOnly);
    ir.st.stats = ri::IrqStats::EMPTY;
    ir.pci = ptr::null_mut();
    Some(stats)
}

/// The GPU's last UVM release, before its UVM kernel channel is destroyed (`ga10x_uvmch::gpu_released`; the RM API
/// node's lock and the UVM lock held): the hardware IRQ / NR work / poller stop (`uvm_parent_gpu_disable_isr`,
/// uvm_gpu.c:2886-2889), waiting for any in-flight pass or IRQ thread to end; the service mutex is not held.
pub(crate) fn before_channel_destroy(g: &mut Ga10xGpu) {
    if !registers() {
        return;
    }
    stop_delivery(g);
}

/// The GPU's last UVM release, after its UVM kernel channel went (`ga10x_uvmch::gpu_released`; the RM API node's lock
/// and the UVM lock held): `fault_buffer_deinit_replayable_faults` (prefetch faults enabled again,
/// uvm_gpu_replayable_faults.c:223-245) under the service mutex, then UNREGISTER without it
/// (`r620_service::unregister`, kern_gmmu.c:1320-1380): the pages go only when GSP-RM answered 0.
#[inline(never)]
pub(crate) fn last_release(g: &mut Ga10xGpu) {
    if !registers() {
        return;
    }
    release_buffer(g, 0);
}

/// The registration of layer `g` ends with an UNREGISTER (`when`: 0 the GPU's last UVM release, 2 the UVM kernel
/// channel stopped taking pushes); the RM API node's lock and `nv_rs_uvm_lock` held, the service mutex not.
#[inline(never)]
fn release_buffer(g: &mut Ga10xGpu, when: u64) {
    let me: *mut Ga10xGpu = g;
    // stopped before the channel went; again here (idempotent) in case that hook did not run (e.g. when == 2)
    stop_delivery(g);
    let (token, cpu, pages, stats, left, nrs, polls) = {
        let svc = Svc::lock();
        let f = svc.faults();
        if !f.registered || f.owed || f.layer != me {
            return;
        }
        let lock = ServiceLock::taken();
        let mut hw = Hw::of(f);
        rs::stop(&mut hw, &lock, &mut f.st);
        let left = unsafe { (*f.table).len };
        let nrs = take_nr(f);
        let out = (f.token, f.cpu, f.pages, f.st.stats, left, nrs, f.poll);
        clear_registration(f);
        out
    };
    let irq_stats = take_irq_stats();
    if when != 0 || route_trace_enabled() {
        note_stats(g.pci, &stats, left);
        note_polls(g.pci, &polls);
        if let Some(s) = irq_stats {
            note_irq(g.pci, &s);
        }
        note_lazy(g.pci);
    }
    // the non-replayable shadow buffer first, as stock's `nvGpuOpsDestroyFaultInfo` unregisters it before the
    // MMU_FAULT_BUFFER object (and with it the replayable buffer) goes (nv_gpu_ops.c:9881-9893)
    if let Some(n) = nrs {
        let (client, subdevice) = (g.mem.info.client, g.mem.info.subdevice);
        let pci = g.pci;
        nr_unregister(
            pci,
            &n,
            |cmd, params| g.rm_control(client, subdevice, cmd, params),
            when,
        );
    }
    let r = {
        let mut buf = Buf {
            g: &mut *g,
            token,
            cpu,
            pages,
        };
        rs::unregister(&mut buf)
    };
    unregistered(g.pci, r, pages, when);
}

/// Stage S4b/S5 counters at a registration's end, with `uvm_managed` 2 or 3 in effect.
fn note_lazy(pci: *mut c_void) {
    let eff = crate::uvm_node::managed_mode();
    if eff < 2 {
        return;
    }
    let c = crate::uvm_node::s4b_counters();
    ga10x_gsp::note(
        pci,
        b"uvm_managed: lazy managed memory since load (lazy mmaps, mmaps run as mode 1 | trees filled << 32, blocks populated by CPU faults | by GPU faults << 32, by migrates and new trees | failed populations << 32)\0",
        c[1],
        c[2] | c[3] << 32,
        c[4] | c[5] << 32,
        c[6] | c[7] << 32,
    );
    if nv_rs_core::uvm::managed::is_vram_mode(eff) {
        let s = crate::uvm_node::s5_counters();
        ga10x_gsp::note(
            pci,
            b"uvm_managed: S5 VRAM residency since load (pool grants | pool-empty fallbacks << 32, GPU migrations | CPU migrations << 32, VID 2M maps | VID 4K maps << 32, quarantined chunks | failed refills << 32)\0",
            s[0] | s[1] << 32,
            s[2] | s[3] << 32,
            s[4] | s[5] << 32,
            s[6] | s[7] << 32,
        );
    }
    if nv_rs_core::uvm::managed::is_evict_mode(eff) {
        let s6 = crate::uvm_node::s6_counters();
        ga10x_gsp::note(
            pci,
            b"uvm_managed: S6 eviction & thrashing since load (evictions | evict_reuses << 32, evict_skipped, thrash_detected, thrash_remote_maps)\0",
            s6[0] | s6[1] << 32,
            s6[2],
            s6[3],
            s6[4],
        );
    }
}

fn note_stats(pci: *mut c_void, s: &rs::Stats, left: u32) {
    ga10x_gsp::note(
        pci,
        b"R620 faults: serviced since the registration (passes, entries fetched, cancels global | by VA << 32, replays | prefetch filter toggles << 32 | channels still entered << 48)\0",
        s.passes,
        s.fetched,
        s.cancels_global | s.cancels_va << 32,
        s.replays | (s.prefetch_disables + s.prefetch_enables) << 32 | u64::from(left) << 48,
    );
}

/// The poller's intervals over the registration (`r620_poll::PollStats::summary`; one line per registration, not
/// rate-limited).
fn note_polls(pci: *mut c_void, p: &PollStats) {
    let [a, b, c, d] = p.summary();
    ga10x_gsp::note(
        pci,
        b"R620 faults: poll intervals since the registration (empty passes, short re-polls | jiffy sleeps << 32, passes that found entries after a short re-poll | after a jiffy sleep << 32, longest wait before those in us | total wait before those after a short re-poll in us << 32)\0",
        a,
        b,
        c,
        d,
    );
}

/// Per-registration hardware IRQ summary (`r620_irq::IrqStats::summary`; one line per registration when
/// `uvm_r620_fault_irq=1`, not rate-limited).
fn note_irq(pci: *mut c_void, s: &ri::IrqStats) {
    let [a, b, c, d] = s.summary();
    ga10x_gsp::note(
        pci,
        b"R620 faults: IRQ delivery since the registration (irqs, empty_irqs | flush_raced_empty << 32, bh_runs | bh_loops << 32, storm_trips | fallback << 16 | nr_kicks << 32)\0",
        a,
        b,
        c,
        d,
    );
}

fn unregistered(pci: *mut c_void, r: Unregistered, pages: u32, at_session_end: u64) {
    match r {
        Unregistered::Freed => {
            if at_session_end != 0 || route_trace_enabled() {
                ga10x_gsp::note(
                    pci,
                    b"R620 faults: UNREGISTER_FAULT_BUFFER answered, pages freed (pages, 0 last UVM release | 1 session end | 2 the UVM channel was lost, 0, 0)\0",
                    u64::from(pages),
                    at_session_end,
                    0,
                    0,
                );
            }
        }
        Unregistered::Refused(_) | Unregistered::NoAnswer(_) => {
            let (value, no_answer) = match r {
                Unregistered::NoAnswer(e) => (errno_note(Some(e)), 1),
                Unregistered::Refused(st) => (u64::from(st), 0),
                Unregistered::Freed => (0, 0),
            };
            {
                let svc = Svc::lock();
                let f = svc.faults();
                f.kept = f.kept.saturating_add(1);
            }
            ga10x_gsp::error(
                pci,
                b"R620 faults: UNREGISTER_FAULT_BUFFER not confirmed, the buffer's pages are kept (status or errno, 1 no answer, pages, 0 last UVM release | 1 session end | 2 the UVM channel was lost)\0",
                value,
                no_answer,
                u64::from(pages),
                at_session_end,
            );
        }
    }
}

/// The R620 session ends (`gsp_client::r620_unpublish`, on the runtime worker, the RM API node's lock held, before the
/// UVM kernel channel stops taking pushes): the poller stops, prefetch faults are enabled again, and the buffer's
/// UNREGISTER is owed to the stopping worker ([`teardown`]), which owns GSP-RM's queues then.
pub(crate) fn session_end(g: &mut Ga10xGpu) {
    if !registers() {
        return;
    }
    let me: *mut Ga10xGpu = g;
    stop_delivery(g);
    let noted = {
        let svc = Svc::lock();
        let f = svc.faults();
        if !f.registered || f.owed || f.layer != me {
            return;
        }
        let lock = ServiceLock::taken();
        let mut hw = Hw::of(f);
        rs::stop(&mut hw, &lock, &mut f.st);
        let left = unsafe { (*f.table).len };
        unsafe { (*f.table).clear() };
        f.owed = true;
        if f.nr.registered {
            f.nr.owed = true;
        }
        // the kill work finds nothing more (the channels go with the session)
        f.kq.clear();
        (f.pci, f.st.stats, left, f.poll)
    };
    let irq_stats = take_irq_stats();
    note_stats(noted.0, &noted.1, noted.2);
    note_polls(noted.0, &noted.3);
    if let Some(s) = irq_stats {
        note_irq(noted.0, &s);
    }
}

/// The non-replayable buffer's state taken out of `f` (under the service mutex) when it is registered; the kill queue
/// emptied (its channels go with the GPU's last release or the session).
fn take_nr(f: &mut Faults) -> Option<Nr> {
    let kill_dropped = f.kq.dropped_total;
    f.kq.reset();
    if !f.nr.registered {
        return None;
    }
    let mut n = Nr { ..f.nr };
    n.kill_dropped = kill_dropped;
    f.nr = NR_EMPTY;
    Some(n)
}

/// The worker's side of an UNREGISTER at the session's end: the control through GSP-RM's internal subdevice, the pages freed after a 0.
struct Stopping<'a> {
    g: &'a mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    token: u64,
}

impl BufferIo for Stopping<'_> {
    fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32> {
        self.g.rm_control(self.client, self.subdevice, cmd, params)
    }

    fn alloc_pages(&mut self, _pages: u32) -> Result<(), i32> {
        Err(ENOMEM)
    }

    fn page_dma(&mut self, _index: u32) -> Option<u64> {
        None
    }

    fn free_pages(&mut self) {
        if self.token != 0 {
            unsafe { nv_rs_rmapi_os_free_pages(self.token) };
        }
        self.token = 0;
    }
}

/// The session's end on the runtime worker (`gsp_bringup::r620_scrub_teardown`, after the UVM kernel channel's client
/// free, before GSP-RM's unload): when the session ended with the buffer registered ([`session_end`]), its UNREGISTER
/// goes to GSP-RM's internal client and subdevice, and the pages after a 0 answer; otherwise they are kept. Mode 3's
/// non-replayable shadow buffer is unregistered first (its 4-byte parameters), as at the GPU's last release.
pub(crate) fn teardown(g: &mut Ga10xGpu) {
    if !registers() {
        return;
    }
    let me: *mut Ga10xGpu = g;
    let pci = g.pci;
    let (client, subdevice) = (g.mem.info.client, g.mem.info.subdevice);
    let (token, pages, nrs) = {
        let svc = Svc::lock();
        let f = svc.faults();
        if !f.registered || !f.owed || f.layer != me {
            return;
        }
        let nrs = take_nr(f);
        let out = (f.token, f.pages, nrs);
        clear_registration(f);
        out
    };
    if let Some(n) = nrs {
        nr_unregister(pci, &n, |cmd, params| g.rm_control(client, subdevice, cmd, params), 1);
    }
    let r = rs::unregister(&mut Stopping {
        g,
        client,
        subdevice,
        token,
    });
    unregistered(pci, r, pages, 1);
}

/// How many kills dropped as stale a registration notes.
const NOTED_STALE: u32 = 16;

/// The kill work (`nv_rs_uvm_r620_kill_work`, uvm_node.c, the RM API node lock held and nothing of the UVM node), stock's
/// `kill_channel_delayed` (uvm_gpu_non_replayable_faults.c:549-565): each queued fatal non-replayable fault reported
/// to RM with `NV2080_CTRL_CMD_GPU_REPORT_NON_REPLAYABLE_FAULT` (ROUTE_TO_PHYSICAL: GSP-RM's
/// `kgmmuHandleNonReplayableFaultPacket` RCs the channel the packet's instance pointer names) on GSP-RM's internal
/// client and subdevice. Stock reports only while the channel is attached to its VA space (`user_channel->gpu_va_space`,
/// :555) and retains it while the kill is queued (:594), so the instance pointer still names it. Here each packet is
/// taken under the fault service mutex only when its channel is still in the instance table with the instance block and
/// ChID it had ([`nr::KillQueue::pop_valid`]) and RM still has that channel (`ga10x_objects::channel_alive_620`); any
/// other is dropped and counted. The control is sent without the service mutex, but with the RM API node lock held
/// from the check to the reply: no RM free, channel release, VA space teardown or channel registration (each holds
/// that lock) can change the answer before GSP-RM has the report.
pub(crate) fn kill_pending() {
    let gpu_id = {
        let svc = Svc::lock();
        let f = svc.faults();
        if f.kq.is_empty() {
            return;
        }
        f.gpu_id
    };
    let Some(g) = crate::ga10x::get(gpu_id).filter(|g| g.gmc()) else {
        return;
    };
    let (client, subdevice, pci) = (g.mem.info.client, g.mem.info.subdevice, g.pci);
    loop {
        // one packet at a time, taken under the service mutex (the last queued first), checked against the instance
        // table and RM's channels
        let Some((w, dropped)) = ({
            let svc = Svc::lock();
            let f = svc.faults();
            if f.table.is_null() || f.kq.is_empty() {
                None
            } else {
                let table = unsafe { &*f.table };
                let before = f.kq.stale;
                let k = f.kq.pop_valid(table, |k| {
                    k.aperture == Aperture::Vid
                        && crate::ga10x_objects::channel_alive_620(
                            g,
                            (k.token >> 32) as u32,
                            k.token as u32,
                            k.inst_ptr,
                            k.chid,
                        )
                });
                let stale = f.kq.stale.saturating_sub(before);
                if stale > 0 && f.noted_stale < NOTED_STALE {
                    f.noted_stale += 1;
                    ga10x_gsp::note(
                        pci,
                        b"R620 faults: queued non-replayable kills dropped, their channel left the instance table or RM freed it (dropped now, dropped since the registration, 0, 0)\0",
                        stale,
                        f.kq.stale,
                        0,
                        0,
                    );
                }
                k.map(|k| (k.packet, core::mem::replace(&mut f.kq.dropped, 0)))
            }
        }) else {
            break;
        };
        let w = &w;
        let mut params = [0u8; nr::REPORT_NON_REPLAYABLE_PARAMS];
        for (k, word) in w.iter().enumerate() {
            params[4 * k..4 * k + 4].copy_from_slice(&word.to_le_bytes());
        }
        let r = g.rm_control(client, subdevice, nr::REPORT_NON_REPLAYABLE_CMD, &mut params);
        let (status, errno) = match r {
            Ok(st) => (u64::from(st), 0),
            Err(e) => (u64::MAX, errno_note(Some(e))),
        };
        let inst = (u64::from(w[1]) << 32) | u64::from(w[0] & !0xfff);
        let what: &'static [u8] = if status == 0 {
            b"R620 faults: fatal non-replayable fault reported to RM, its channel is RC'd (instance, address, status, dropped kills)\0"
        } else {
            b"R620 faults: REPORT_NON_REPLAYABLE_FAULT not accepted, the channel stays faulted until its process ends (instance, address, status or ffffffffffffffff, errno)\0"
        };
        let addr = (u64::from(w[3]) << 32) | u64::from(w[2] & !0xfff);
        if status == 0 {
            ga10x_gsp::note(pci, what, inst, addr, status, u64::from(dropped));
        } else {
            ga10x_gsp::error(pci, what, inst, addr, status, errno);
        }
    }
}

/// What mode 3 services for the R620 GPU `gpu_id` now, read under the service mutex the caller holds: (its replayable
/// faults: the buffer registered for it, not owed to a stopping worker, not lost, the servicer running; its
/// non-replayable faults: that, and the client shadow buffer registered, not owed, its queue header readable). Stock
/// has no GPU with only the first: `uvm_parent_gpu_fault_buffer_init` fails the whole GPU when the non-replayable init
/// fails (uvm_gpu_replayable_faults.c:247-282, :272-274). Here `nr_register` runs after the replayable registration
/// and its failure leaves the first on alone.
fn services(f: &Faults, gpu_id: u32) -> (bool, bool) {
    let replayable = f.registered && !f.owed && !f.lost && f.gpu_id == gpu_id && f.st.servicing;
    let non_replayable =
        replayable && nr::can_poll(f.nr.registered, f.nr.owed, f.lost, f.nr.corrupt);
    (replayable, non_replayable)
}

/// `uvm_r620_test_revoke=1` with mode 3 servicing the R620 GPU `gpu_id`'s faults, replayable and non-replayable
/// ([`services`]): UVM_MIGRATE to the CPU then really revokes (debug, managed plan S4a). Noted once when the parameter
/// is set but the servicer is not there (the revoke is skipped: nothing could map the block back, and a copy-engine
/// access to a revoked block would be a non-replayable fault).
pub(crate) fn test_revoke_active(gpu_id: u32) -> bool {
    if unsafe { nv_rs_uvm_r620_test_revoke() } == 0 {
        return false;
    }
    let active = mode() == 3 && {
        let svc = Svc::lock();
        services(svc.faults(), gpu_id) == (true, true)
    };
    if !active && !REVOKE_SKIP_NOTED.swap(true, Ordering::Relaxed) {
        ga10x_gsp::error(
            ptr::null_mut(),
            b"R620 faults: uvm_r620_test_revoke=1 but mode 3 is not servicing this GPU's faults, UVM_MIGRATE to the CPU keeps the GPU's mappings (mode, gpu, 0, 0)\0",
            u64::from(mode()),
            u64::from(gpu_id),
            0,
            0,
        );
    }
    active
}

static REVOKE_SKIP_NOTED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Stage S4b: what the fault servicer offers the R620 GPU `gpu_id` for lazy managed blocks (`managed::tree_ready`):
/// mode 3 servicing its replayable and its non-replayable faults ([`services`], one read under the service mutex), and
/// its UVM kernel channel taking pushes. Takes the fault service mutex, then the channel's producer, one after the
/// other; the caller holds nothing of `managed_sem` (both come before it).
pub(crate) fn tree_service(gpu_id: u32) -> nv_rs_core::uvm::managed::TreeService {
    let r620 = crate::ga10x::r620_gpu(gpu_id);
    let (servicing, non_replayable) = if r620 && mode() == 3 {
        let svc = Svc::lock();
        services(svc.faults(), gpu_id)
    } else {
        (false, false)
    };
    let channel = r620 && crate::ga10x_uvmch::takes_pushes(gpu_id);
    nv_rs_core::uvm::managed::TreeService {
        r620,
        servicing,
        non_replayable,
        channel,
    }
}

static LAZY_FALLBACK_NOTES: AtomicU32 = AtomicU32::new(0);

/// Stage S4b's fallback note (the first 16 since load): `uvm_managed=2` backed a mmap eagerly, as mode 1, because a
/// GPU of the process does not service faults (`what` 0), or populated and mapped a process's lazy ranges into a new
/// page tree for such a GPU (`what` 1). `why` is `managed::NotReady` (1 fault buffer, 2 UVM channel, 3 not the R620
/// GPU, 4 non-replayable shadow buffer); `count` the matching counter.
pub(crate) fn lazy_fallback_note(gpu_id: u32, why: u32, count: u64, what: u64) {
    if LAZY_FALLBACK_NOTES.fetch_add(1, Ordering::Relaxed) >= 16 {
        return;
    }
    // no device prefix: the caller may not hold the RM API node's lock the layer needs (`.mmap`)
    ga10x_gsp::error(
        ptr::null_mut(),
        b"uvm_managed: uvm_managed=2 runs as mode 1 for a GPU that does not service faults (0 mmap backed at mmap | 1 lazy ranges filled for a new tree, gpu, 1 fault buffer | 2 UVM channel | 3 not R620 | 4 non-replayable buffer, count)\0",
        what,
        u64::from(gpu_id),
        u64::from(why),
        count,
    );
}
static REVOKE_NOTES: AtomicU32 = AtomicU32::new(0);

/// A test revoke's note (the first 32): the range and the blocks revoked, and stage S4a's counters (blocks the servicer
/// mapped back, blocks revoked, revokes whose invalidate did not complete).
pub(crate) fn revoked(gpu_id: u32, base: u64, length: u64, blocks: u32) {
    if REVOKE_NOTES.fetch_add(1, Ordering::Relaxed) >= 32 {
        return;
    }
    let (serviced, revoked, not_invalidated) = crate::uvm_node::s4a_counters();
    let pci = crate::ga10x::get(gpu_id).map_or(ptr::null_mut(), |g| g.pci);
    ga10x_gsp::note(
        pci,
        b"R620 faults: test revoke, UVM_MIGRATE to the CPU cleared the GPU's PTEs (base, length, blocks, serviced blocks | revoked << 24 | not invalidated << 48)\0",
        base,
        length,
        u64::from(blocks),
        serviced | revoked << 24 | not_invalidated << 48,
    );
}

/// Module unload (`nv_rs_uvm_node_cleanup`, the poller stopped): the servicer's heap goes when no buffer is
/// registered; a buffer still registered keeps it (its session's stop did not run).
pub(crate) fn module_exit() {
    let svc = Svc::lock();
    let f = svc.faults();
    if f.registered {
        return;
    }
    unsafe {
        if !f.work.is_null() {
            nv_rs_uvm_kvfree(f.work.cast());
        }
        if !f.table.is_null() {
            nv_rs_uvm_kvfree(f.table.cast());
        }
        if !f.batch_state.is_null() {
            nv_rs_uvm_kvfree(f.batch_state.cast());
        }
    }
    f.work = ptr::null_mut();
    f.table = ptr::null_mut();
    f.batch_state = ptr::null_mut();
}
