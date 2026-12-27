//! RM events from the engines' non-stall interrupts, for GA10x GPUs and for nvdriver's GV100.
//!
//! libcuda waits for GPU work on RM events: an OS-event file it registered for a subdevice notifier (GR0, a copy
//! engine) gets a dataless event when the engine's non-stall interrupt fires (NVIDIA: `kgraphicsServiceNotification
//! Interrupt`, `kceNonstallIntrService` -> `engineNonStallIntrNotify` -> `nv_post_event`). Without it, blocking-sync
//! waits end only at libcuda's 100 ms fallback.
//!
//! GA10x: NVIDIA's kernel side clears the engine's LEAF bit (`intrClearLeafVector`:
//! `NV_VIRTUAL_FUNCTION_PRIV_CPU_INTR_LEAF(v / 32)` = bit v % 32, write 1 to clear), re-arms the top level
//! (`intrRetriggerTopLevel`: the subtree's TOP_EN cleared and set again, so whatever is still pending re-asserts),
//! and on Turing–Ada single-MSI writes `NV_PCFG + NV_XVE_CYA_2` (`0x0008_8704 = 0`, `kbifRearmMSI_GM107` /
//! `unix_intr.c:586-596`) to release the XVE MSI latch. The handler uses up to eight MSI-X vectors, falling back
//! to MSI and then INTx. The GR0 / CE non-stall vectors come from GSP-RM's kernel interrupt table.
//!
//! GV100: the engines' non-stall interrupts are the PMC non-stall tree (`NV_PMC_INTR(1)` 0x104, enables set 0x164 /
//! clear 0x184), one bit per engine as `NV_PTOP_DEVICE_INFO` gives it (nouveau `gk104_top_parse`). Sources: GR
//! 0x400120 bit 1, each copy engine's `CE_INTR_STATUS` 0x104410 + 0x80 i bit 1 (write 1 to clear). The MSI re-arms by
//! `NV_XVE` 0x88704 = 0 (nouveau `gp100_pci_msi_rearm`). The callbacks wrap nvdriver's own (`LIVE_IRQ_OPS`) on the
//! GPU's one MSI when `live_pci_irq` is on, or run alone on its cold IRQ owner when it is off.
//!
//! The top halves only read and clear interrupt registers; the posting runs in the IRQ thread, where it tries the
//! RM API node's lock (rmapi_node.c `nv_rs_rmapi_engine_events`) and never waits for it. When the node stays busy
//! past the thread's tries (GA10x: one, [`post_or_hand_over`]), a deferred work item (rmapi_node.c
//! `nv_rs_rmapi_events_retry`) posts what is still pending once the lock is free ([`retry`]), so delivery never waits
//! for another interrupt.
#[cfg_attr(any(test, feature = "host"), allow(unused_imports))]
use core::ffi::{c_ulong, c_void};
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};

use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp::{self, EINVAL, ENODEV};
use crate::irq::{IrqCallbacks, HANDLED, INTX, MSI, MSIX, NONE, WAKE_THREAD};
use nv_rs_core::gpu::chip_arch::{
    execute_ga10x_top, BootId, Ga10xTopBus, Ga10xTopConfig, GspSingleMsiPolicy, Leaf0Masks,
    PDISP_FE_INTR_RETRIGGER_LOW,
};
use nv_rs_core::gpu::display::display_channels::DispIrqEventKind;
use nv_rs_core::gpu::ga10x_gsp as fw;

unsafe extern "C" {
    fn nv_rs_irq_prepare(
        pci: *mut c_void,
        allowed: u32,
        max_vectors: u32,
        ops: *const IrqCallbacks,
        ctx: *mut c_void,
        out: *mut *mut c_void,
    ) -> i32;
    fn nv_rs_irq_bind(irq: *mut c_void, ops: *const IrqCallbacks, ctx: *mut c_void) -> i32;
    fn nv_rs_irq_arm(irq: *mut c_void) -> i32;
    fn nv_rs_irq_close(irq: *mut c_void) -> i32;
    fn nv_rs_irq_close_lost(irq: *mut c_void) -> i32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_irq_quiesce(irq: *mut c_void) -> i32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_irq_synchronize(irq: *mut c_void);
    fn nv_rs_irq_mode(irq: *const c_void) -> u32;
    fn nv_rs_pci_read32_irq(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32_irq(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_rmapi_engine_events(gpu: u32, mask: u32) -> i32;
    fn nv_rs_rmapi_engine_events_later();
    fn nv_rs_ga10x_events_enabled() -> bool;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_kcb_lock_acquire() -> c_ulong;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_kcb_lock_release(flags: c_ulong);
}

#[inline]
pub(crate) fn spin_then_sleep_pause(spins: &mut u32) {
    if *spins < 64 {
        *spins += 1;
        core::hint::spin_loop();
    } else {
        #[cfg(not(any(test, feature = "host", nv_rs_edu_guest)))]
        crate::ga10x_gsp::sleep_us(20);
        #[cfg(any(test, feature = "host", nv_rs_edu_guest))]
        core::hint::spin_loop();
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn fast_post_nonstall(gpu: u32, mask: u32) -> u32 {
    unsafe extern "C" {
        fn nv_rs_rmapi_fast_post_nonstall(gpu: u32, mask: u32) -> u32;
    }
    unsafe { nv_rs_rmapi_fast_post_nonstall(gpu, mask) }
}

#[cfg(nv_rs_edu_guest)]
pub(crate) fn fast_post_nonstall(_gpu: u32, mask: u32) -> u32 {
    mask
}

/// Event slots (fit in `u32` pending bitmask; REA-verified against 580.196.07 `nv-kernel.o_binary`
/// `gkflcnServiceNotificationInterrupt_IMPL` `0x1be430`, `ksec2ServiceNotificationInterrupt_IMPL` `0x2bd2d0`,
/// and `eventGetEngineTypeFromSubNotifyIndex` `0x329820`):
/// - `0` = GR0 (`MC_ENGINE_IDX_GR0` `0x54` / `NV2080_NOTIFIERS_GR0` `0x0c`)
/// - `1..=10` = CE0..9 (`MC_ENGINE_IDX_CE0..9` `0x0f..=0x18` / `NV2080_NOTIFIERS_CE0..9` `0x17..=0x20`)
/// - `11` = GSP stall (`MC_ENGINE_IDX_GSP` `0x32`, MSGQ async events)
/// - `12` = Display stall (`MC_ENGINE_IDX_DISP` `0x02` / `DISP_LOW` `0xb1` on R580, `0xb5` on GMCAPI/R620, head VBLANK timing)
/// - `13..=20` = NVDEC0..7 (`MC_ENGINE_IDX_NVDEC0..7` `0x41..=0x48` / `NV2080_NOTIFIERS_NVDEC0..7` `0x0e..=0x15`)
/// - `21..=24` = NVENC0..3 (`MC_ENGINE_IDX_MSENC0..3` `0x26..=0x29` / `NV2080_NOTIFIERS_MSENC0..2` `0x26..=0x28`, `MSENC3` `0xb7`)
/// - `25` = NVJPG0 (`MC_ENGINE_IDX_NVJPG0` `0x33` / `NV2080_NOTIFIERS_NVJPG0` `0x7e`)
/// - `26` = OFA0 (`MC_ENGINE_IDX_OFA0` `0x51` / `NV2080_NOTIFIERS_OFA0` `0x99`)
/// - `27` = SEC2 (`MC_ENGINE_IDX_SEC2` `0x2f` / `NV2080_NOTIFIERS_SEC2` `0x73`)
/// - `28` = FIFO/HOST (`MC_ENGINE_IDX_FIFO` `0x04` / `NV2080_NOTIFIERS_FIFO_EVENT_MTHD` `0x23`)
pub(crate) const SLOTS: usize = 29;
pub(crate) const SLOT_GSP: usize = 11;
pub(crate) const SLOT_DISP: usize = 12;
const SLOT_NVDEC0: usize = 13;
const SLOT_NVENC0: usize = 21;
const SLOT_NVJPG0: usize = 25;
const SLOT_OFA0: usize = 26;
const SLOT_SEC2: usize = 27;
const SLOT_FIFO: usize = 28;

/// Snapshot of deferred modeset IRQ work (vblank heads + hotplug masks) for one GPU,
/// collected under `nv_rs_rmapi_lock` and dispatched outside it.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct PendingModeset {
    pub gpu_id: u32,
    pub vblank_heads: u32,
    pub plug_mask: u32,
    pub unplug_mask: u32,
    pub vblank_seqs: [u64; MAX_DISP_HEADS as usize],
}

/// Deferred `NV01_EVENT_KERNEL_CALLBACK` (`0x78`) / `EX` (`0x7e`) invocation decoded from
/// GSP `EVENT_POST_EVENT` (`0x1003`) or GA10x display `AWAKEN`/`WIN_SEM`/`RG_SEM` interrupts
/// under `nv_rs_rmapi_lock` and invoked after lock release.
#[derive(Clone, Copy, Default)]
pub(crate) struct PendingKernelCb {
    pub gpu: u32,
    pub client: u32,
    pub class: u32,
    pub h_event: u32,
    pub data: u32,
    pub status: u32,
    pub callback_fn: u64,
    pub callback_arg: u64,
    pub ev_data: [u32; 2],
    pub ev_data_words: u8,
}

const KERNEL_CB_RING: usize = 512;
const SEMSURF_CB_RING: usize = 1024;

fn rd(pci: *mut c_void, a: u32) -> u32 {
    let mut v = u32::MAX;
    unsafe { nv_rs_pci_read32_irq(pci, u64::from(a), &mut v) };
    v
}

fn wr(pci: *mut c_void, a: u32, v: u32) {
    unsafe { nv_rs_pci_write32_irq(pci, u64::from(a), v) };
}

/// Posts the event slots in `pending` of nvdriver's GV100 `gpu` from the IRQ thread: the RM API node's lock is only
/// tried, about every 50-100 us while `on`, for up to about 200 ms (the thread also runs nvdriver's own stall service);
/// slots not posted stay pending, and the deferred retry ([`retry`]) is scheduled for them.
fn post(gpu: u32, pending: &AtomicU32, on: &AtomicBool, posts: &AtomicU64, busy: &AtomicU64) {
    let mut tries = 0u32;
    post_while(gpu, pending, on, posts, busy, |posted| {
        if posted {
            return true;
        }
        tries += 1;
        if tries > 2000 {
            unsafe { nv_rs_rmapi_engine_events_later() };
            return false;
        }
        ga10x_gsp::sleep_us(75);
        true
    });
}

/// [`post`] for a GA10x GPU, whose IRQ thread also serves the replayable faults and the display: while the node is busy
/// the deferred retry waits for its lock, not the thread. Who holds the lock may wait in GSP-RM for a channel to become
/// idle whose kernel has just faulted, and other programs' kernels fault meanwhile too. With this thread waiting, they
/// all stood still for up to 200 ms at a time, and with them everything else on the engine. (Stock has a thread of its
/// own for the faults, `uvm_parent_gpu_init_isr`.)
///
/// The retry is started once and then owes a pass ([`Events::handed_over`]): what comes meanwhile is posted by it or by
/// the thread's next try, whichever finds the lock free first. The thread also goes back to the faults as soon as one
/// waits. Nothing is lost by that: the interrupt that set a slot meanwhile has started the thread again.
fn post_or_hand_over(e: &Events) {
    let gpu = e.gpu.load(Ordering::Relaxed);
    post_while(gpu, &e.pending, &e.on, &e.posts, &e.busy, |posted| {
        if posted {
            return !e.r620_fault_wake.load(Ordering::Acquire);
        }
        if !e.handed_over.swap(true, Ordering::AcqRel) {
            crate::gsp_route::schedule_engine_events_now();
        }
        false
    });
}

/// Posts what is in `pending`. `go_on` is told whether a try has posted or found the node busy, and says whether to look
/// at `pending` again.
fn post_while(
    gpu: u32,
    pending: &AtomicU32,
    on: &AtomicBool,
    posts: &AtomicU64,
    busy: &AtomicU64,
    mut go_on: impl FnMut(bool) -> bool,
) {
    loop {
        let p = pending.swap(0, Ordering::AcqRel);
        if p == 0 {
            return;
        }
        // Pump lock-decoupled `0x00da` SemaphoreSurface waiters immediately BEFORE trying
        // `nv_rs_rmapi_lock` so GPU-signaled fences fire in <20 us even during RM lock storms.
        crate::gsp_route::pump_fast_semsurf_waiters(gpu);
        let n = unsafe { nv_rs_rmapi_engine_events(gpu, p) };
        if n >= 0 {
            posts.fetch_add(1, Ordering::Relaxed);
            if go_on(true) {
                continue;
            }
            return;
        }
        pending.fetch_or(p, Ordering::AcqRel);
        busy.fetch_add(1, Ordering::Relaxed);
        if !on.load(Ordering::Acquire) || !go_on(false) {
            return;
        }
    }
}

/// Runs the GA10x IRQ thread body in strict VBLANK-first order: lock-free modeset VBLANK/hotplug
/// dispatch runs BEFORE the RM-lock-acquiring posts, and again after them so GSP-decoded hotplug/KCB
/// events are delivered immediately.
#[inline]
fn run_ga10x_thread_dispatch(mut dispatch_modeset: impl FnMut(), post_events: impl FnOnce()) {
    dispatch_modeset();
    post_events();
    dispatch_modeset();
}

// ---- GA10x ----

/// A GA10x GPU's events. Valid all-zero.
pub(crate) struct Events {
    pci: *mut c_void,
    irq: AtomicPtr<c_void>,
    /// Interrupt vector of each slot (non-stall for 0..11, stall for GSP/DISP), `u32::MAX` = none.
    vec: [u32; SLOTS],
    leaf: [u32; SLOTS],
    nleaf: usize,
    /// TOP_EN bits of the subtrees holding our leaves.
    top: u32,
    /// Precomputed leaf-0 (`INTR_LEAF(0)`) masks for the hardirq fast path.
    leaf0: Leaf0Masks,
    /// Architecture-gated single-MSI XVE rearm (`0x0008_8704 = 0`) and GA100+ GSP retrigger policy.
    msi_policy: GspSingleMsiPolicy,
    gpu: AtomicU32,
    on: AtomicBool,
    armed: AtomicBool,
    pending: AtomicU32,
    /// Per-head pending hard-IRQ vblank capture sequence (`0` = no pending vblank for that head).
    /// Published in `ack_disp()` immediately after advancing `vblank_capture_seq[head]` and
    /// consumed atomically via `swap(0, AcqRel)` in `take_pending_modeset()` so pending state
    /// and sequence are claimed together in a single atomic operation.
    vblank_pending_seq: [AtomicU64; MAX_DISP_HEADS as usize],
    /// Monotonic per-head hardware vblank capture sequence incremented in the hard-IRQ
    /// top half (`ack_disp`) immediately after W1C-clearing `NV_PDISP_FE_EVT_STAT_HEAD_TIMING`.
    vblank_capture_seq: [AtomicU64; MAX_DISP_HEADS as usize],
    /// Bit `i` (0..32) set in hard IRQ from `NV_PDISP_FE_EVT_STAT_AWAKEN_WIN` (`0x611858`).
    awaken_win_pending: AtomicU32,
    /// Bit 0 set in hard IRQ from `NV_PDISP_FE_EVT_STAT_AWAKEN_OTHER` (`0x61185c`, Core channel).
    awaken_core_pending: AtomicU32,
    /// Bitmask set in hard IRQ from `NV_PDISP_FE_EVT_STAT_WIN_SEM` (`0x611868`).
    win_sem_pending: AtomicU32,
    /// Per-head RG_SEM[0..5] bitmask set in hard IRQ from `0x611c00 + 4*head` bits 16..21.
    rg_sem_pending: [AtomicU32; 4],
    /// Hotplug/unplug displayId masks queued from GSP `EVENT_POST_EVENT` (`0x1003`) under `nv_rs_rmapi_lock`.
    hotplug_plug_pending: AtomicU32,
    hotplug_unplug_pending: AtomicU32,
    /// Serialized ring of deferred `0x78`/`0x7e` kernel event callbacks (producer: `nv_rs_gpu_events`
    /// under `nv_rs_rmapi_lock`; consumer: `ga10x_thread` / deferred retry outside all RM locks).
    kcb: KcbQueue<KERNEL_CB_RING>,
    irqs: AtomicU64,
    seen: [AtomicU64; SLOTS],
    posts: AtomicU64,
    busy: AtomicU64,
    /// Consecutive level-triggered stall fires without hardware source ack; masks slot at 8 to prevent IRQ storms.
    unhandled_gsp: AtomicU32,
    unhandled_disp: AtomicU32,
    /// Shared R620 UVM replayable fault source attached to this GPU's IRQ handler.
    r620_fault_attached: AtomicBool,
    /// `CPU_INTR_TOP(0)` bitmask (`1 << subtree`) for the attached R620 fault leaf.
    r620_fault_top_bit: AtomicU32,
    /// Set by `ga10x_top` when `uvm_r620::irq_top` asked for `WAKE_THREAD`.
    r620_fault_wake: AtomicBool,
    /// Set by `EventsTopBus::fast_post_nonstall` when an engine non-stall IRQ fired while
    /// lock-decoupled `0x00da` fast SemSurf waiters were armed, upgrading `HANDLED` -> `WAKE_THREAD`.
    fast_semsurf_wake: AtomicBool,
    /// The deferred retry has been started for what is in `pending` and has not looked at it yet ([`retry`] clears this
    /// first, then takes `pending`).
    handed_over: AtomicBool,
}

const INTR: u32 = 0xb8_0000;
/// `DEVICE_BASE(NV_PCFG) + NV_XVE_CYA_2` (`0x88000 + 0x704 = 0x0008_8704`).
/// Single-MSI EOI/rearm register on Maxwell–Ada (`ogkm-580.178.04` `kernel_bif_gm107.c:136-151`,
/// `g_kernel_bif_nvoc.c:261-271, 597-599`, `unix_intr.c:586-596`).
const MSI_REARM: u32 = 0x0008_8704;
/// `NV_PGSP_FALCON_IRQSCLR` (`0x110004`), `IRQSTAT` (`0x110008`), `INTR_RETRIGGER` (`0x1103e8`).
/// `INTR_RETRIGGER` is GA100+ only (`ogkm-580.178.04` `g_kernel_falcon_nvoc.c:645-649`,
/// `kernel_falcon_ga100.c:37-45`; no-op stub `kflcnIntrRetrigger_b3696a` on `TU102..TU117`).
const GSP_IRQSCLR: u32 = 0x11_0004;
const GSP_IRQSTAT: u32 = 0x11_0008;
const GSP_INTR_RETRIGGER: u32 = 0x11_03e8;
/// NVDisplay v04_01..v05_04 low-latency interrupt registers (verified in `ogkm-620.85.02`
/// `v03_00`/`v04_01`/`v05_01`/`v05_02` `dev_disp.h` and `kern_disp*.c`/`kernel_head*.c`):
/// - `0x611800 + 4*head`: `NV_PDISP_FE_EVT_STAT_HEAD_TIMING(head)` (W1C clear; `kheadResetPendingLastData_v03_00`,
///   `kheadResetRgLineIntrMask_v03_00`, `kheadHandleRgSemIntr_v04_01`).
/// - `0x611858`: `NV_PDISP_FE_EVT_STAT_AWAKEN_WIN` (read + W1C; `kdispReadAwakenChannelNumMask_v03_00`).
/// - `0x61185c`: `NV_PDISP_FE_EVT_STAT_AWAKEN_OTHER` bit 0 = Core (read + W1C; `_kdispHandleAwakenChnMask`).
/// - `0x611868`: `NV_PDISP_FE_EVT_STAT_SEM_WIN` (read + W1C; `kdispHandleWinSemEvt_v04_01`).
/// - `0x611a00`: `NV_PDISP_FE_EVT_DISPATCH` bit 26 (`0x0400_0000`) = `SEM_WIN` pending.
/// - `0x611c00 + 4*head`: `NV_PDISP_FE_RM_INTR_STAT_HEAD_TIMING(head)` (read-only masked status;
///   bit 1 = `LAST_DATA` VBLANK, bit 2 = `RG_VBLANK`, bits 5..6 = `RG_LINE_A/B`, bits 16..21 = `RG_SEM[0..5]`).
/// - `0x611c30`: `NV_PDISP_FE_RM_INTR_STAT_CTRL_DISP` (bit 8 = `AWAKEN`, bit 9 = `WIN_SEM`).
/// - `0x611d80 + 4*head`: `NV_PDISP_FE_RM_INTR_EN_HEAD_TIMING(head)` (`v04_00..v05_01`,
///   `kheadWriteVblankIntrEnable_KERNEL_v04_00`).
/// - `0x611ef0 + 4*head`: `NV_PDISP_FE_RM_INTR_EN1_HEAD_TIMING(head)` (`v05_02+` Blackwell,
///   `kheadWriteVblankIntrEnable_KERNEL_v05_02`).
/// - `0x611f34`: `NV_PDISP_FE_INTR_RETRIGGER(1)` (`v05_01+` Blackwell `DISP_INTERRUPT_VECTOR_LOW_LATENCY`,
///   `kdispIntrRetrigger_v05_01`, `kern_disp.c:1309, 1882`).
const PDISP_HEAD_TIMING_EVT_STAT_BASE: u32 = 0x61_1800;
const PDISP_EVT_STAT_AWAKEN_WIN: u32 = 0x61_1858;
const PDISP_EVT_STAT_AWAKEN_OTHER: u32 = 0x61_185c;
const PDISP_EVT_STAT_WIN_SEM: u32 = 0x61_1868;
const PDISP_EVT_EN_OTHER: u32 = 0x61_1a00;
const PDISP_EVT_EN_OTHER_WIN_SEM_BIT: u32 = 0x0400_0000;
const PDISP_HEAD_TIMING_STAT_BASE: u32 = 0x61_1c00;
const PDISP_EVT_DISPATCH: u32 = 0x61_1c30;
const PDISP_EVT_DISPATCH_AWAKEN_BIT: u32 = 1 << 8;
const PDISP_EVT_DISPATCH_WIN_SEM_BIT: u32 = 1 << 9;
const PDISP_HEAD_TIMING_VBLANK_BIT: u32 = 0x2;
const PDISP_HEAD_TIMING_RG_VBLANK_BIT: u32 = 0x4;
const PDISP_HEAD_TIMING_RG_LINE_MASK: u32 = 0x60;
const PDISP_HEAD_TIMING_RG_SEM_MASK: u32 = 0x003f_0000;
const MAX_DISP_HEADS: u32 = 4;

/// Top bit of `vblank_pending_seq[head]`: set atomically when a consumer claims the
/// pending sequence, preserving the claimed sequence value in the low 63 bits so a
/// contended IRQ-thread retry can restore it via CAS iff no newer capture or `stop()`
/// has superseded it.
const VBLANK_PENDING_CLAIMED_BIT: u64 = 1u64 << 63;
const VBLANK_SEQ_MASK: u64 = u64::MAX >> 1;

impl Events {
    fn leaf_bits(&self, leaf: u32) -> u32 {
        let mut en = 0u32;
        for &v in self.vec.iter() {
            if v != u32::MAX && v / 32 == leaf {
                en |= 1 << (v % 32);
            }
        }
        en
    }

    fn mask_slot(&self, slot: usize) {
        let v = self.vec[slot];
        if v != u32::MAX {
            wr(self.pci, INTR + 0x1400 + 4 * (v / 32), 1 << (v % 32));
        }
    }

    fn unmask_slot(&self, slot: usize) {
        let v = self.vec[slot];
        if v != u32::MAX {
            wr(self.pci, INTR + 0x1000 + 4 * (v / 32), 1 << (v % 32));
            wr(self.pci, INTR + 0x1200 + 4 * (v / 32), 1 << (v % 32));
        }
    }

    /// Recomputes unique `leaf[..nleaf]`, `top` subtree mask, and `leaf0` fast-path masks from `vec`.
    fn recompute_leaves(&mut self) {
        self.nleaf = 0;
        for &v in self.vec.iter() {
            if v == u32::MAX {
                continue;
            }
            if !self.leaf[..self.nleaf].contains(&(v / 32)) {
                self.leaf[self.nleaf] = v / 32;
                self.nleaf += 1;
            }
        }
        self.top = 0;
        for &leaf in self.leaf[..self.nleaf].iter() {
            self.top |= 1 << (leaf / 2);
        }
        self.leaf0 = Leaf0Masks::from_vecs(&self.vec, SLOT_GSP, SLOT_DISP);
    }

    /// Queues display hotplug/unplug masks decoded from GSP `EVENT_POST_EVENT` (`0x1003`)
    /// so they are dispatched outside `nv_rs_rmapi_lock`.
    pub(crate) fn queue_hotplug(&self, plug_mask: u32, unplug_mask: u32) {
        if plug_mask != 0 {
            self.hotplug_plug_pending
                .fetch_or(plug_mask, Ordering::AcqRel);
        }
        if unplug_mask != 0 {
            self.hotplug_unplug_pending
                .fetch_or(unplug_mask, Ordering::AcqRel);
        }
    }

    /// Returns the latest hard-IRQ captured hardware vblank sequence for `head`.
    #[cfg(test)]
    pub(crate) fn vblank_capture_seq(&self, head: u32) -> u64 {
        let idx = head as usize;
        if idx < self.vblank_capture_seq.len() {
            self.vblank_capture_seq[idx].load(Ordering::Acquire)
        } else {
            0
        }
    }

    /// Records a hard-IRQ vblank capture on `head`, advancing the monotonic 63-bit capture
    /// sequence and publishing it atomically as the pending sequence for `head`.
    /// Skips `0` on wrap so `0` unambiguously means "no capture / cleared by stop()".
    pub(crate) fn record_vblank_capture(&self, head: usize) -> u64 {
        if head >= MAX_DISP_HEADS as usize {
            return 0;
        }
        let mut cur = self.vblank_capture_seq[head].load(Ordering::Acquire);
        let next = loop {
            let cand = match cur.wrapping_add(1) & VBLANK_SEQ_MASK {
                0 => 1,
                v => v,
            };
            match self.vblank_capture_seq[head].compare_exchange_weak(
                cur,
                cand,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break cand,
                Err(actual) => cur = actual,
            }
        };
        crate::ga10x::store_vblank_capture_seq(self.gpu.load(Ordering::Relaxed), head, next);
        self.vblank_pending_seq[head].store(next, Ordering::Release);
        next
    }

    /// Atomically steals pending modeset IRQ state for this GPU, claiming each
    /// pending head's bit and hard-IRQ vblank capture sequence together in one
    /// atomic operation by setting `VBLANK_PENDING_CLAIMED_BIT` while keeping the
    /// claimed sequence in the low 63 bits so a contended retry can only restore
    /// the exact unsuperseded capture.
    pub(crate) fn take_pending_modeset(&self) -> PendingModeset {
        let mut vblank_heads = 0u32;
        let mut vblank_seqs = [0u64; MAX_DISP_HEADS as usize];
        let mut head = 0usize;
        while head < MAX_DISP_HEADS as usize {
            let mut cur = self.vblank_pending_seq[head].load(Ordering::Acquire);
            while cur != 0 && (cur & VBLANK_PENDING_CLAIMED_BIT) == 0 {
                match self.vblank_pending_seq[head].compare_exchange_weak(
                    cur,
                    cur | VBLANK_PENDING_CLAIMED_BIT,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        vblank_heads |= 1u32 << head;
                        vblank_seqs[head] = cur;
                        break;
                    }
                    Err(actual) => cur = actual,
                }
            }
            head += 1;
        }
        PendingModeset {
            gpu_id: self.gpu.load(Ordering::Relaxed),
            vblank_heads,
            plug_mask: self.hotplug_plug_pending.swap(0, Ordering::AcqRel),
            unplug_mask: self.hotplug_unplug_pending.swap(0, Ordering::AcqRel),
            vblank_seqs,
        }
    }

    /// Re-publishes an undelivered claimed capture `seq` on `head` only if the slot still
    /// holds `seq | VBLANK_PENDING_CLAIMED_BIT` (meaning neither a newer capture nor
    /// `stop()` has superseded it). Returns `true` if `seq` was restored.
    fn restore_vblank_pending_if_current(&self, head: usize, seq: u64) -> bool {
        if head >= MAX_DISP_HEADS as usize || seq == 0 || (seq & VBLANK_PENDING_CLAIMED_BIT) != 0 {
            return false;
        }
        self.vblank_pending_seq[head]
            .compare_exchange(
                seq | VBLANK_PENDING_CLAIMED_BIT,
                seq,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    pub(crate) fn take_awaken_win(&self) -> u32 {
        self.awaken_win_pending.swap(0, Ordering::AcqRel)
    }

    pub(crate) fn requeue_awaken_win(&self, bits: u32) {
        if bits != 0 {
            self.awaken_win_pending.fetch_or(bits, Ordering::AcqRel);
        }
    }

    pub(crate) fn take_awaken_core(&self) -> u32 {
        self.awaken_core_pending.swap(0, Ordering::AcqRel)
    }

    pub(crate) fn requeue_awaken_core(&self, bits: u32) {
        if bits != 0 {
            self.awaken_core_pending.fetch_or(bits, Ordering::AcqRel);
        }
    }

    pub(crate) fn take_win_sem(&self) -> u32 {
        self.win_sem_pending.swap(0, Ordering::AcqRel)
    }

    pub(crate) fn requeue_win_sem(&self, bits: u32) {
        if bits != 0 {
            self.win_sem_pending.fetch_or(bits, Ordering::AcqRel);
        }
    }

    pub(crate) fn take_rg_sem(&self, head: usize) -> u32 {
        if head < self.rg_sem_pending.len() {
            self.rg_sem_pending[head].swap(0, Ordering::AcqRel)
        } else {
            0
        }
    }

    pub(crate) fn requeue_rg_sem(&self, head: usize, bits: u32) {
        if head < self.rg_sem_pending.len() && bits != 0 {
            self.rg_sem_pending[head].fetch_or(bits, Ordering::AcqRel);
        }
    }

    pub(crate) fn requeue_pending(&self, mask: u32) {
        if mask != 0 {
            self.pending.fetch_or(mask, Ordering::AcqRel);
        }
    }
}

/// Serialized ring of deferred `0x78`/`0x7e` kernel callbacks.
///
/// Reused both per-GPU inside [`Events`] (for GSP hardware event callbacks) and in the
/// GPU-independent [`SEMSURF_KCB`] queue (for host-side `0x00da` semaphore surface waiters across
/// all GPU generations, including GV100, and immune to per-GPU teardown drops).
pub(crate) struct KcbQueue<const N: usize> {
    ring: [core::cell::UnsafeCell<PendingKernelCb>; N],
    head: AtomicU32,
    tail: AtomicU32,
    reserved: AtomicU32,
    #[cfg(any(test, feature = "host"))]
    lock: AtomicBool,
    draining: AtomicBool,
    stopped: AtomicBool,
    exec_active: AtomicBool,
    exec_gpu: AtomicU32,
    exec_client: AtomicU32,
    exec_handle: AtomicU32,
}

unsafe impl<const N: usize> Sync for KcbQueue<N> {}

pub(crate) static SEMSURF_KCB: KcbQueue<SEMSURF_CB_RING> = KcbQueue::new();

struct KcbLockGuard<'a> {
    #[cfg(not(any(test, feature = "host")))]
    flags: c_ulong,
    #[cfg(any(test, feature = "host"))]
    lock: &'a AtomicBool,
    _marker: core::marker::PhantomData<&'a ()>,
}

impl Drop for KcbLockGuard<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        #[cfg(not(any(test, feature = "host")))]
        unsafe {
            nv_rs_kcb_lock_release(self.flags);
        }
        #[cfg(any(test, feature = "host"))]
        self.lock.store(false, Ordering::Release);
    }
}

impl<const N: usize> KcbQueue<N> {
    pub(crate) const fn new() -> Self {
        Self {
            ring: [const {
                core::cell::UnsafeCell::new(PendingKernelCb {
                    gpu: 0,
                    client: 0,
                    class: 0,
                    h_event: 0,
                    data: 0,
                    status: 0,
                    callback_fn: 0,
                    callback_arg: 0,
                    ev_data: [0; 2],
                    ev_data_words: 0,
                })
            }; N],
            head: AtomicU32::new(0),
            tail: AtomicU32::new(0),
            reserved: AtomicU32::new(0),
            #[cfg(any(test, feature = "host"))]
            lock: AtomicBool::new(false),
            draining: AtomicBool::new(false),
            stopped: AtomicBool::new(false),
            exec_active: AtomicBool::new(false),
            exec_gpu: AtomicU32::new(0),
            exec_client: AtomicU32::new(0),
            exec_handle: AtomicU32::new(0),
        }
    }

    #[inline(always)]
    fn lock_kcb(&self) -> KcbLockGuard<'_> {
        #[cfg(not(any(test, feature = "host")))]
        {
            let flags = unsafe { nv_rs_kcb_lock_acquire() };
            KcbLockGuard {
                flags,
                _marker: core::marker::PhantomData,
            }
        }
        #[cfg(any(test, feature = "host"))]
        {
            while self
                .lock
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
            {
                core::hint::spin_loop();
            }
            KcbLockGuard {
                lock: &self.lock,
                _marker: core::marker::PhantomData,
            }
        }
    }

    /// Remaining unreserved free slots in the deferred `0x78`/`0x7e` kernel callback ring.
    pub(crate) fn free_slots(&self) -> usize {
        if self.stopped.load(Ordering::Acquire) {
            return 0;
        }
        let guard = self.lock_kcb();
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Relaxed);
        let used = tail.wrapping_sub(head) as usize;
        let reserved = self.reserved.load(Ordering::Relaxed) as usize;
        drop(guard);
        N.saturating_sub(used.saturating_add(reserved))
    }

    /// True once kernel-callback delivery has been stopped for GPU teardown.
    pub(crate) fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    /// Reserves one slot for an armed callback waiter while leaving at least `headroom`
    /// unreserved slots for RM-serialized producers. Guarantees that [`Self::queue_reserved`]
    /// can never fail on normal completion or GPU teardown, even across repeated slot reuses.
    pub(crate) fn try_reserve(&self, headroom: usize) -> bool {
        let _guard = self.lock_kcb();
        if self.stopped.load(Ordering::Acquire) {
            return false;
        }
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Relaxed);
        let used = tail.wrapping_sub(head) as usize;
        let reserved = self.reserved.load(Ordering::Relaxed) as usize;
        if used
            .saturating_add(reserved)
            .saturating_add(1)
            .saturating_add(headroom)
            > N
        {
            return false;
        }
        self.reserved.store((reserved + 1) as u32, Ordering::Relaxed);
        true
    }

    /// Releases a previously reserved slot when a waiter retires without queueing to this ring.
    pub(crate) fn release_reserve(&self) {
        let _guard = self.lock_kcb();
        let reserved = self.reserved.load(Ordering::Relaxed);
        if reserved > 0 {
            self.reserved.store(reserved - 1, Ordering::Relaxed);
        }
    }

    /// Consumes a previously reserved slot and queues `cb` atomically (`reserved -= 1`, `used += 1`),
    /// preserving `used + reserved <= N` so delivery cannot fail on a full ring.
    pub(crate) fn queue_reserved(&self, cb: PendingKernelCb) -> bool {
        let _guard = self.lock_kcb();
        let reserved = self.reserved.load(Ordering::Relaxed);
        if reserved > 0 {
            self.reserved.store(reserved - 1, Ordering::Relaxed);
        }
        if self.stopped.load(Ordering::Acquire) {
            return false;
        }
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Relaxed);
        if tail.wrapping_sub(head) as usize >= N {
            return false;
        }
        unsafe {
            *self.ring[(tail as usize) % N].get() = cb;
        }
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        true
    }

    /// Queues a `0x78`/`0x7e` kernel callback for post-lock delivery into unreserved capacity.
    pub(crate) fn queue(&self, cb: PendingKernelCb) -> bool {
        self.queue_with_reserve(cb, 0)
    }

    /// Queues `cb` into unreserved capacity while leaving at least `reserve` unreserved slots.
    pub(crate) fn queue_with_reserve(&self, cb: PendingKernelCb, reserve: usize) -> bool {
        let _guard = self.lock_kcb();
        if self.stopped.load(Ordering::Acquire) {
            return false;
        }
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Relaxed);
        let used = tail.wrapping_sub(head) as usize;
        let reserved = self.reserved.load(Ordering::Relaxed) as usize;
        if used.saturating_add(reserved).saturating_add(reserve) >= N {
            return false;
        }
        unsafe {
            *self.ring[(tail as usize) % N].get() = cb;
        }
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        true
    }

    /// Cancels all queued `0x78`/`0x7e` callbacks for `(client, h_event)` (or all callbacks for
    /// `client` when `h_event == 0`) and waits until any currently executing matching callback
    /// returns so the caller can safely free callback state.
    pub(crate) fn cancel(&self, client: u32, h_event: u32) {
        self.cancel_scoped(client, h_event, None);
    }

    /// Like [`Self::cancel`], but when `gpus` is `Some(authorized)` only cancels and synchronizes
    /// entries whose `gpu` is in `authorized`, preventing cross-owner cancellation on client-ID reuse.
    #[inline(never)]
    pub(crate) fn cancel_scoped(&self, client: u32, h_event: u32, gpus: Option<&[u32]>) {
        let gpu_matches = |gpu: u32| -> bool {
            match gpus {
                None => true,
                Some(list) => list.iter().any(|&g| g == gpu),
            }
        };
        let guard = self.lock_kcb();
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Relaxed);
        let mut idx = head;
        while idx != tail {
            let entry = unsafe { &mut *self.ring[(idx as usize) % N].get() };
            if entry.client == client
                && (h_event == 0 || entry.h_event == h_event)
                && gpu_matches(entry.gpu)
            {
                entry.callback_fn = 0;
            }
            idx = idx.wrapping_add(1);
        }
        let mut wait = self.exec_active.load(Ordering::Acquire)
            && self.exec_client.load(Ordering::Relaxed) == client
            && (h_event == 0 || self.exec_handle.load(Ordering::Relaxed) == h_event)
            && gpu_matches(self.exec_gpu.load(Ordering::Relaxed));
        drop(guard);
        let mut spins = 0u32;
        while wait {
            spin_then_sleep_pause(&mut spins);
            let guard = self.lock_kcb();
            wait = self.exec_active.load(Ordering::Acquire)
                && self.exec_client.load(Ordering::Relaxed) == client
                && (h_event == 0 || self.exec_handle.load(Ordering::Relaxed) == h_event)
                && gpu_matches(self.exec_gpu.load(Ordering::Relaxed));
            drop(guard);
        }
    }

    pub(crate) fn has_pending(&self) -> bool {
        !self.stopped.load(Ordering::Acquire)
            && self.head.load(Ordering::Acquire) != self.tail.load(Ordering::Acquire)
    }

    /// Invokes any queued `0x78`/`0x7e` kernel callbacks strictly outside RM locks.
    /// Matches `osEventNotificationWithInfo` (`0x10d130`) in 580.178.04 `nv-kernel.o_binary`.
    #[inline(never)]
    pub(crate) fn dispatch(&self) {
        loop {
            if self.stopped.load(Ordering::Acquire) {
                return;
            }
            if self.draining.swap(true, Ordering::AcqRel) {
                return;
            }
            loop {
                let guard = self.lock_kcb();
                if self.stopped.load(Ordering::Acquire) {
                    let tail = self.tail.load(Ordering::Relaxed);
                    self.head.store(tail, Ordering::Release);
                    drop(guard);
                    break;
                }
                let head = self.head.load(Ordering::Relaxed);
                let tail = self.tail.load(Ordering::Relaxed);
                if head == tail {
                    drop(guard);
                    break;
                }
                let cb = unsafe { *self.ring[(head as usize) % N].get() };
                self.head.store(head.wrapping_add(1), Ordering::Release);
                if cb.callback_fn == 0 {
                    drop(guard);
                    continue;
                }
                self.exec_gpu.store(cb.gpu, Ordering::Relaxed);
                self.exec_client.store(cb.client, Ordering::Relaxed);
                self.exec_handle.store(cb.h_event, Ordering::Relaxed);
                self.exec_active.store(true, Ordering::Release);
                drop(guard);
                unsafe {
                    if cb.class == nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK {
                        let f: extern "C" fn(*mut c_void) =
                            core::mem::transmute(cb.callback_fn as usize);
                        f(cb.callback_arg as usize as *mut c_void);
                    } else if cb.class == nv_rs_core::rmapi::event::CLASS_KERNEL_CALLBACK_EX {
                        let f: extern "C" fn(*mut c_void, *mut c_void, u32, u32, u32) =
                            core::mem::transmute(cb.callback_fn as usize);
                        let mut ev_buf = cb.ev_data;
                        let ev_ptr = if cb.ev_data_words != 0 {
                            ev_buf.as_mut_ptr().cast::<c_void>()
                        } else {
                            core::ptr::null_mut()
                        };
                        f(
                            cb.callback_arg as usize as *mut c_void,
                            ev_ptr,
                            cb.h_event,
                            cb.data,
                            cb.status,
                        );
                    }
                }
                self.exec_active.store(false, Ordering::Release);
            }
            self.draining.store(false, Ordering::Release);
            // Re-check after releasing `draining` to eliminate the 2-CPU lost-wakeup race
            // when a producer queues into `ring` right before `draining` clears.
            if !self.has_pending() {
                return;
            }
        }
    }

    pub(crate) fn start(&self) {
        self.stopped.store(false, Ordering::Release);
    }

    pub(crate) fn stop_begin(&self) {
        self.stopped.store(true, Ordering::Release);
    }

    pub(crate) fn stop_drain(&self) {
        let guard = self.lock_kcb();
        let tail = self.tail.load(Ordering::Relaxed);
        self.head.store(tail, Ordering::Release);
        self.reserved.store(0, Ordering::Relaxed);
        drop(guard);
        let mut spins = 0u32;
        while self.draining.load(Ordering::Acquire) || self.exec_active.load(Ordering::Acquire) {
            spin_then_sleep_pause(&mut spins);
        }
    }
}

impl Events {
    /// Remaining free slots in the deferred `0x78`/`0x7e` kernel callback ring.
    #[allow(dead_code)]
    pub(crate) fn kcb_free_slots(&self) -> usize {
        self.kcb.free_slots()
    }

    /// True once kernel-callback delivery has been stopped for GPU teardown.
    pub(crate) fn kcb_is_stopped(&self) -> bool {
        self.kcb.is_stopped()
    }

    #[cfg(test)]
    pub(crate) fn new_stopped_for_test() -> Self {
        let ev = GSP_EVENT_EMPTY.into_inner();
        ev.kcb.stop_begin();
        ev
    }

    /// Queues a `0x78`/`0x7e` kernel callback from GSP `EVENT_POST_EVENT` for post-lock delivery.
    pub(crate) fn queue_kernel_cb(&self, cb: PendingKernelCb) -> bool {
        self.kcb.queue(cb)
    }

    /// Cancels all queued `0x78`/`0x7e` callbacks for `(client, h_event)` (or all callbacks for
    /// `client` when `h_event == 0`) and waits until any currently executing matching callback
    /// returns so the caller can safely free callback state.
    pub(crate) fn cancel_kernel_cb(&self, client: u32, h_event: u32) {
        self.kcb.cancel(client, h_event);
    }

    pub(crate) fn has_pending_kcb(&self) -> bool {
        self.kcb.has_pending()
    }

    /// Invokes any queued `0x78`/`0x7e` kernel callbacks strictly outside RM locks.
    pub(crate) fn dispatch_kernel_cbs(&self) {
        self.kcb.dispatch();
    }

    /// Something waits for the IRQ thread besides the replayable faults: what [`ga10x_thread`] dispatches after them.
    #[cfg(not(nv_rs_edu_guest))]
    fn has_thread_work(&self) -> bool {
        let handed_over = self.handed_over.load(Ordering::Acquire);
        (self.pending.load(Ordering::Acquire) != 0 && !handed_over)
            || self.fast_semsurf_wake.load(Ordering::Acquire)
            || self.has_modeset_work()
            || SEMSURF_KCB.has_pending()
    }

    /// There is something for [`Self::take_pending_modeset`] and the dispatch that follows it.
    fn has_modeset_work(&self) -> bool {
        self.vblank_pending_seq.iter().any(|seq| {
            let seq = seq.load(Ordering::Acquire);
            seq != 0 && seq & VBLANK_PENDING_CLAIMED_BIT == 0
        }) || self.hotplug_plug_pending.load(Ordering::Acquire) != 0
            || self.hotplug_unplug_pending.load(Ordering::Acquire) != 0
            || self.has_pending_kcb()
    }

    /// Dispatches pending display and kernel callbacks from the IRQ thread.
    ///
    /// # Safety
    /// Caller MUST NOT hold `nv_rs_rmapi_lock` or `nv_rs_rm_api_lock` (strict lock order).
    #[inline(never)]
    pub(crate) fn dispatch_modeset_pending(&self) {
        let pending = self.take_pending_modeset();
        let gpu_id = pending.gpu_id;
        let retry =
            dispatch_modeset_masks(pending, |kind, head_or_dpy, unplug_mask, capture_seq| {
                crate::modeset_ffi::try_dispatch_irq(
                    kind,
                    gpu_id,
                    head_or_dpy,
                    unplug_mask,
                    capture_seq,
                )
            });
        if retry.vblank_heads != 0 || retry.plug_mask != 0 || retry.unplug_mask != 0 {
            let mut restored_vblank = false;
            for head in 0..MAX_DISP_HEADS as usize {
                if retry.vblank_heads & (1 << head) != 0
                    && self.restore_vblank_pending_if_current(head, retry.vblank_seqs[head])
                {
                    restored_vblank = true;
                }
            }
            self.queue_hotplug(retry.plug_mask, retry.unplug_mask);
            if restored_vblank || retry.plug_mask != 0 || retry.unplug_mask != 0 {
                // The acknowledged IRQ may be the last one, so kick the RM event worker.
                unsafe { nv_rs_rmapi_engine_events_later() };
            }
        }
        self.dispatch_kernel_cbs();
        if SEMSURF_KCB.has_pending() {
            SEMSURF_KCB.dispatch();
        }
    }

    /// Pumps lock-decoupled `0x00da` fast SemSurf waiters outside `nv_rs_rmapi_lock` when
    /// the hard-IRQ top half observed armed fast waiters during a non-stall interrupt.
    #[inline(never)]
    pub(crate) fn dispatch_fast_semsurf_pending(&self, gpu: u32) {
        #[cfg(not(nv_rs_edu_guest))]
        if self.fast_semsurf_wake.swap(false, Ordering::AcqRel) {
            crate::gsp_route::pump_fast_semsurf_waiters(gpu);
            if SEMSURF_KCB.has_pending() {
                SEMSURF_KCB.dispatch();
            }
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = gpu;
    }
}

/// Returns the undelivered portion of the snapshot after the first busy event.
fn dispatch_modeset_masks(
    mut pm: PendingModeset,
    mut dispatch: impl FnMut(DispIrqEventKind, u32, u32, u64) -> bool,
) -> PendingModeset {
    for head in 0..MAX_DISP_HEADS {
        let bit = 1 << head;
        if pm.vblank_heads & bit == 0 {
            continue;
        }
        if !dispatch(
            DispIrqEventKind::Vblank,
            head,
            0,
            pm.vblank_seqs[head as usize],
        ) {
            return pm;
        }
        pm.vblank_heads &= !bit;
    }
    if (pm.plug_mask != 0 || pm.unplug_mask != 0)
        && dispatch(DispIrqEventKind::Hotplug, pm.plug_mask, pm.unplug_mask, 0)
    {
        pm.plug_mask = 0;
        pm.unplug_mask = 0;
    }
    pm
}

/// Delivers a snapshot from the RM event worker, which has released the node mutex.
/// IRQ teardown joins the IRQ thread only, so the worker can wait on `rm_api`.
#[inline(never)]
pub(crate) fn dispatch_one_modeset(pm: PendingModeset) {
    dispatch_modeset_masks(pm, |kind, head_or_dpy, unplug_mask, capture_seq| {
        unsafe {
            match kind {
                DispIrqEventKind::Vblank => {
                    crate::modeset_ffi::dispatch_vblank_irq(pm.gpu_id, head_or_dpy, capture_seq);
                }
                _ => {
                    crate::modeset_ffi::nv_rs_modeset_dispatch_irq(
                        kind as u32,
                        pm.gpu_id,
                        head_or_dpy,
                        unplug_mask,
                    );
                }
            }
        }
        true
    });
    if let Some(g) = crate::ga10x::get(pm.gpu_id) {
        g.ev.dispatch_kernel_cbs();
    }
    if SEMSURF_KCB.has_pending() {
        SEMSURF_KCB.dispatch();
    }
}

struct EventsTopBus<'a> {
    e: &'a Events,
    vector: u32,
}

impl Ga10xTopBus for EventsTopBus<'_> {
    #[inline(always)]
    fn rd32(&mut self, addr: u32) -> u32 {
        rd(self.e.pci, addr)
    }

    #[inline(always)]
    fn wr32(&mut self, addr: u32, val: u32) {
        wr(self.e.pci, addr, val);
    }

    #[inline(always)]
    fn record_seen(&mut self, slot: usize) {
        self.e.seen[slot].fetch_add(1, Ordering::Relaxed);
    }

    #[inline(always)]
    fn fast_post_nonstall(&mut self, engine_slots: u32) -> u32 {
        #[cfg(not(nv_rs_edu_guest))]
        if engine_slots != 0 && crate::gsp_route::has_fast_semsurf_waiters() {
            self.e.fast_semsurf_wake.store(true, Ordering::Release);
        }
        let rem = fast_post_nonstall(self.e.gpu.load(Ordering::Acquire), engine_slots);
        if rem != engine_slots {
            self.e.posts.fetch_add(1, Ordering::Relaxed);
        }
        rem
    }

    #[inline(always)]
    fn queue_pending(&mut self, rm_slots: u32) {
        self.e.pending.fetch_or(rm_slots, Ordering::AcqRel);
    }

    #[inline(always)]
    fn service_fault(&mut self) -> u32 {
        #[cfg(not(nv_rs_edu_guest))]
        {
            let rc = crate::uvm_r620::irq_top(self.vector);
            if rc == WAKE_THREAD {
                self.e.r620_fault_wake.store(true, Ordering::Release);
            }
            return rc;
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = self.vector;
            NONE
        }
    }

    #[inline(always)]
    fn ack_gsp(&mut self) {
        // Acknowledge GSP Falcon SWGEN0/HALT stall interrupt (`kgspService_TU102`;
        // `kflcnIntrRetrigger_GA100` on Ampere+, no-op on Turing per `g_kernel_falcon_nvoc.c:645-649`).
        let stat = rd(self.e.pci, GSP_IRQSTAT);
        if stat != u32::MAX {
            let ack = stat & 0x50; // SWGEN0 (0x40) | HALT (0x10)
            if ack != 0 {
                self.e.unhandled_gsp.store(0, Ordering::Relaxed);
                wr(self.e.pci, GSP_IRQSCLR, ack);
                if self.e.msi_policy.should_retrigger_gsp(ack) {
                    wr(self.e.pci, GSP_INTR_RETRIGGER, 1);
                }
            } else if self.e.unhandled_gsp.fetch_add(1, Ordering::Relaxed) >= 7 {
                self.e.mask_slot(SLOT_GSP);
            }
        }
    }

    #[inline(always)]
    fn ack_disp(&mut self) -> (bool, bool) {
        // Acknowledge NVDisplay low-latency interrupts (`kdispServiceLowLatencyIntrs_KERNEL`):
        // AWAKEN (flip completion), WIN_SEM, RG_LINE, RG_SEM, and HEAD_TIMING VBLANK.
        // Note: read masked status from `0x611c00 + 4*head`, W1C clear in `0x611800 + 4*head`.
        let mut vblank_heads = 0u32;
        let mut disp_rm_events = false;
        let mut handled_disp = false;
        let disp_evt = rd(self.e.pci, PDISP_EVT_DISPATCH);
        if disp_evt != u32::MAX {
            if (disp_evt & PDISP_EVT_DISPATCH_AWAKEN_BIT) != 0 {
                let win = rd(self.e.pci, PDISP_EVT_STAT_AWAKEN_WIN);
                if win != 0 && win != u32::MAX {
                    wr(self.e.pci, PDISP_EVT_STAT_AWAKEN_WIN, win);
                    self.e.awaken_win_pending.fetch_or(win, Ordering::AcqRel);
                    handled_disp = true;
                    disp_rm_events = true;
                }
                let other = rd(self.e.pci, PDISP_EVT_STAT_AWAKEN_OTHER);
                if other != u32::MAX && (other & 1) != 0 {
                    wr(self.e.pci, PDISP_EVT_STAT_AWAKEN_OTHER, 1);
                    self.e.awaken_core_pending.fetch_or(1, Ordering::AcqRel);
                    handled_disp = true;
                    disp_rm_events = true;
                }
            }
            if (disp_evt & PDISP_EVT_DISPATCH_WIN_SEM_BIT) != 0 {
                let en_other = rd(self.e.pci, PDISP_EVT_EN_OTHER);
                if en_other != u32::MAX && (en_other & PDISP_EVT_EN_OTHER_WIN_SEM_BIT) != 0 {
                    let wsem = rd(self.e.pci, PDISP_EVT_STAT_WIN_SEM);
                    if wsem != 0 && wsem != u32::MAX {
                        wr(self.e.pci, PDISP_EVT_STAT_WIN_SEM, wsem);
                        self.e.win_sem_pending.fetch_or(wsem, Ordering::AcqRel);
                        handled_disp = true;
                        disp_rm_events = true;
                    }
                }
            }
        }
        for head in 0..MAX_DISP_HEADS {
            let s = rd(self.e.pci, PDISP_HEAD_TIMING_STAT_BASE + 4 * head);
            if s == 0 || s == u32::MAX {
                continue;
            }
            let mut clr = 0u32;
            let vb_last = s & PDISP_HEAD_TIMING_VBLANK_BIT;
            if vb_last != 0 {
                clr |= vb_last;
                vblank_heads |= 1 << head;
            }
            let vb_rg = s & PDISP_HEAD_TIMING_RG_VBLANK_BIT;
            if vb_rg != 0 {
                clr |= vb_rg;
            }
            let rgl = s & PDISP_HEAD_TIMING_RG_LINE_MASK;
            if rgl != 0 {
                clr |= rgl;
            }
            let rgs = s & PDISP_HEAD_TIMING_RG_SEM_MASK;
            if rgs != 0 {
                clr |= rgs;
                self.e.rg_sem_pending[head as usize]
                    .fetch_or((rgs >> 16) & 0x3f, Ordering::AcqRel);
                disp_rm_events = true;
            }
            if clr != 0 {
                wr(self.e.pci, PDISP_HEAD_TIMING_EVT_STAT_BASE + 4 * head, clr);
                if vb_last != 0 {
                    self.e.record_vblank_capture(head as usize);
                }
                handled_disp = true;
            }
        }
        let mut masked_storm = false;
        if handled_disp {
            self.e.unhandled_disp.store(0, Ordering::Relaxed);
        } else if self.e.unhandled_disp.fetch_add(1, Ordering::Relaxed) >= 7 {
            // Unacknowledged display vector: mask its leaf bit so it cannot storm.
            self.e.mask_slot(SLOT_DISP);
            masked_storm = true;
        }
        if !masked_storm && self.e.msi_policy.should_retrigger_disp() {
            // Blackwell NVDisplay v05_01+ requires pulsing `NV_PDISP_FE_INTR_RETRIGGER(1)`
            // (`DISP_INTERRUPT_VECTOR_LOW_LATENCY`, `kern_disp_0501.c:420-431`, `kern_disp.c:1309, 1882`)
            // after servicing `DISP_LOW` so subsequent VBLANK/AWAKEN/WIN_SEM edges fire.
            wr(self.e.pci, PDISP_FE_INTR_RETRIGGER_LOW, 1);
        }
        (vblank_heads != 0, disp_rm_events)
    }
}

unsafe extern "C" fn ga10x_top(ctx: *mut c_void, vector: u32) -> u32 {
    let e = unsafe { &*ctx.cast::<Events>() };
    e.irqs.fetch_add(1, Ordering::Relaxed);
    // First few interrupts only: how many deliveries the single MSI really carried. A session that
    // never sees a display interrupt then differs from one whose MSI stopped after N deliveries.
    let n = e.irqs.load(Ordering::Relaxed);
    if n <= 8 {
        ga10x_gsp::note(
            e.pci,
            b"events: msi#, top, nleaf\0",
            n,
            u64::from(e.top),
            e.nleaf as u64,
            0,
        );
    }
    let fault_attached = e.r620_fault_attached.load(Ordering::Acquire);
    let cfg = Ga10xTopConfig {
        vecs: &e.vec,
        leaves: &e.leaf[..e.nleaf],
        top_mask: e.top,
        leaf0: e.leaf0,
        msi_policy: e.msi_policy,
        fault_attached,
        fault_top_bit: if fault_attached {
            e.r620_fault_top_bit.load(Ordering::Relaxed)
        } else {
            0
        },
        slot_gsp: SLOT_GSP,
        slot_disp: SLOT_DISP,
    };
    let mut bus = EventsTopBus { e, vector };
    let rc = execute_ga10x_top(&mut bus, &cfg);
    if rc == HANDLED && e.fast_semsurf_wake.load(Ordering::Acquire) {
        WAKE_THREAD
    } else {
        rc
    }
}

unsafe extern "C" fn ga10x_thread(ctx: *mut c_void, vector: u32) {
    unsafe {
        let e = &*ctx.cast::<Events>();
        #[cfg(not(nv_rs_edu_guest))]
        if e.r620_fault_wake.swap(false, Ordering::AcqRel) {
            crate::uvm_r620::irq_thread(vector, || e.has_thread_work());
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = vector;
        if e.on.load(Ordering::Acquire) {
            let gpu = e.gpu.load(Ordering::Relaxed);
            run_ga10x_thread_dispatch(
                || {
                    e.dispatch_modeset_pending();
                    e.dispatch_fast_semsurf_pending(gpu);
                },
                || post_or_hand_over(e),
            );
        }
    }
}

unsafe extern "C" fn ga10x_mask(ctx: *mut c_void) -> i32 {
    unsafe {
        let e = &*ctx.cast::<Events>();
        #[cfg(not(nv_rs_edu_guest))]
        if e.r620_fault_attached.load(Ordering::Acquire) {
            crate::uvm_r620::irq_mask_hw(true);
        }
        wr(e.pci, INTR + 0x1610, e.top); // TOP_EN_CLEAR
        for &leaf in e.leaf[..e.nleaf].iter() {
            wr(e.pci, INTR + 0x1400 + 4 * leaf, e.leaf_bits(leaf)); // LEAF_EN_CLEAR
        }
        0
    }
}

unsafe extern "C" fn ga10x_unmask(ctx: *mut c_void) -> i32 {
    unsafe {
        let e = &*ctx.cast::<Events>();
        #[cfg(not(nv_rs_edu_guest))]
        if e.r620_fault_attached.load(Ordering::Acquire) {
            crate::uvm_r620::irq_unmask_hw();
        }
        for &leaf in e.leaf[..e.nleaf].iter() {
            let en = e.leaf_bits(leaf);
            wr(e.pci, INTR + 0x1000 + 4 * leaf, en); // stale ones cleared
            wr(e.pci, INTR + 0x1200 + 4 * leaf, en); // LEAF_EN_SET
        }
        wr(e.pci, INTR + 0x1608, e.top); // TOP_EN_SET
        if e.msi_policy.should_retrigger_disp() && e.vec[SLOT_DISP] != u32::MAX {
            wr(e.pci, PDISP_FE_INTR_RETRIGGER_LOW, 1);
        }
        if e.msi_policy.should_rearm_msi_on_unmask() {
            wr(e.pci, MSI_REARM, 0);
        }
        0
    }
}

static GA10X_OPS: IrqCallbacks = IrqCallbacks {
    mask: ga10x_mask,
    unmask: ga10x_unmask,
    top: ga10x_top,
    thread: ga10x_thread,
};

/// At boot: GSP-RM's kernel interrupt table (`NV2080_CTRL_CMD_INTERNAL_INTR_GET_KERNEL_TABLE` 0x20800a5c, 0x840
/// bytes on R580/615 and 0x850 bytes on 620/621: tableLen, table[128] of { u16 engineIdx; u32 pmcIntrMask,
/// vectorStall, vectorNonStall }), the GR0 (`MC_ENGINE_IDX_GR0` 84) and CE0..9 (15..24) non-stall vectors,
/// then prepare the PCI IRQs for our handler. The IRQs are armed when the first event is registered ([`arm`]).
#[inline(never)]
pub(crate) fn setup(g: &mut Ga10xGpu) -> Result<(), i32> {
    let msi_policy = GspSingleMsiPolicy::for_boot_id(&g.boot_id());
    let e = &mut g.ev;
    e.pci = g.pci;
    e.msi_policy = GspSingleMsiPolicy::default();
    e.gpu.store(g.gpu_id, Ordering::Relaxed);
    e.pending.store(0, Ordering::Release);
    e.handed_over.store(false, Ordering::Release);
    for seq in e.vblank_pending_seq.iter() {
        seq.store(0, Ordering::Release);
    }
    for v in e.vec.iter_mut() {
        *v = u32::MAX;
    }
    if !unsafe { nv_rs_ga10x_events_enabled() } {
        return Ok(());
    }
    let gmc = g.gmc();
    let table_bytes = fw::intr_kernel_table_param_size(gmc);
    let mut p = crate::ga10x_mem::params(table_bytes)?;
    let (c, s) = (g.mem.info.client, g.mem.info.subdevice);
    let st = g.rm_control(
        c,
        s,
        fw::CMD_INTERNAL_INTR_GET_KERNEL_TABLE,
        &mut p.get()[..table_bytes],
    )?;
    if st != 0 {
        return Err(crate::ga10x::status_to_errno(st));
    }
    let b = &p.get()[..table_bytes];
    let e = &mut g.ev;
    let n = fw::rd32(b, 0).unwrap_or(0).min(128) as usize;
    for i in 0..n {
        let r = 4 + 16 * i;
        let idx = fw::rd16(b, r).unwrap_or(0);
        let stall = fw::rd32(b, r + 8).unwrap_or(u32::MAX);
        let nonstall = fw::rd32(b, r + 12).unwrap_or(u32::MAX);
        match idx {
            // GR0 & CE0..9 use non-stall vectors (+12).
            84 => {
                if nonstall != u32::MAX && nonstall < 32 * 64 {
                    e.vec[0] = nonstall;
                }
            }
            15..=24 => {
                if nonstall != u32::MAX && nonstall < 32 * 64 {
                    e.vec[1 + usize::from(idx - 15)] = nonstall;
                }
            }
            // NVDEC0..7 (`MC_ENGINE_IDX_NVDEC0..7` 0x41..=0x48), NVENC0..3 (0x26..=0x29),
            // NVJPG0 (0x33), OFA0 (0x51), SEC2 (0x2f) use non-stall vectors (+12).
            0x41..=0x48 => {
                if nonstall != u32::MAX && nonstall < 32 * 64 {
                    e.vec[SLOT_NVDEC0 + usize::from(idx - 0x41)] = nonstall;
                }
            }
            0x26..=0x29 => {
                if nonstall != u32::MAX && nonstall < 32 * 64 {
                    e.vec[SLOT_NVENC0 + usize::from(idx - 0x26)] = nonstall;
                }
            }
            0x33 => {
                if nonstall != u32::MAX && nonstall < 32 * 64 {
                    e.vec[SLOT_NVJPG0] = nonstall;
                }
            }
            0x51 => {
                if nonstall != u32::MAX && nonstall < 32 * 64 {
                    e.vec[SLOT_OFA0] = nonstall;
                }
            }
            0x2f => {
                if nonstall != u32::MAX && nonstall < 32 * 64 {
                    e.vec[SLOT_SEC2] = nonstall;
                }
            }
            // MC_ENGINE_IDX_FIFO (0x04) non-stall vector (`intrServiceNonStall_TU102` 0x22996c).
            0x04 => {
                if nonstall != u32::MAX && nonstall < 32 * 64 {
                    e.vec[SLOT_FIFO] = nonstall;
                }
            }
            // MC_ENGINE_IDX_GSP (0x32) uses stall vector (+8) for async MSGQ events.
            0x32 => {
                if stall != u32::MAX && stall < 32 * 64 {
                    e.vec[SLOT_GSP] = stall;
                }
            }
            _ => {}
        }
    }
    // MC_ENGINE_IDX_DISP (0x02) on Ampere/Turing and MC_ENGINE_IDX_DISP_LOW (0xb1 on R580,
    // 0xb5 on GMCAPI/R620+, engine_idx.h:163 / :168) on Ada/Hopper+.
    e.vec[SLOT_DISP] = fw::resolve_disp_stall_vector(b, gmc);
    e.recompute_leaves();
    ga10x_gsp::note(
        g.pci,
        b"events: GR0, CE2, CE3 non-stall vectors, leaf registers\0",
        u64::from(e.vec[0]),
        u64::from(e.vec[3]),
        u64::from(e.vec[4]),
        e.nleaf as u64,
    );
    ga10x_gsp::note(
        g.pci,
        b"events: GSP, DISP_LOW stall vectors\0",
        u64::from(e.vec[SLOT_GSP]),
        u64::from(e.vec[SLOT_DISP]),
        0,
        0,
    );
    if e.nleaf == 0 {
        return Err(ENODEV);
    }
    let mut irq = core::ptr::null_mut();
    let ctx = (e as *mut Events).cast::<c_void>();
    let rc = unsafe { nv_rs_irq_prepare(g.pci, MSIX | MSI | INTX, 8, &GA10X_OPS, ctx, &mut irq) };
    if rc != 0 {
        return Err(rc);
    }
    e.msi_policy = msi_policy.with_single_msi(unsafe { nv_rs_irq_mode(irq) } == MSI);
    e.irq.store(irq, Ordering::Release);
    Ok(())
}

/// A non-stall event was registered on a subdevice of the GPU: the interrupts go on (once).
#[inline(never)]
pub(crate) fn arm(g: &mut Ga10xGpu) {
    let e = &g.ev;
    let irq = e.irq.load(Ordering::Acquire);
    if irq.is_null() || e.armed.load(Ordering::Acquire) {
        return;
    }
    e.gpu.store(g.gpu_id, Ordering::Relaxed);
    e.kcb.start();
    e.on.store(true, Ordering::Release);
    let rc = unsafe { nv_rs_irq_arm(irq) };
    if rc == 0 {
        e.armed.store(true, Ordering::Release);
    } else {
        e.on.store(false, Ordering::Release);
    }
    ga10x_gsp::note(
        g.pci,
        b"events: on (rc, GPU, TOP_EN)\0",
        rc as u64,
        u64::from(g.gpu_id),
        u64::from(rd(g.pci, INTR + 0x1608)),
        0,
    );
}

/// Returns true once `arm()` has successfully armed the GA10x+ hardware IRQ handler.
pub(crate) fn is_armed(g: &Ga10xGpu) -> bool {
    g.ev.armed.load(Ordering::Acquire)
}

/// Attaches the R620 replayable-fault hardware interrupt source to `g.ev`'s shared PCI IRQ handler.
/// Caller (`uvm_r620::register_if_ready`) MUST publish `{ pci, leaf }` under `FaultIntr` before calling.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn r620_attach_fault_irq(g: &mut Ga10xGpu) -> Result<u32, i32> {
    let boot_id = g.boot_id();
    let fault_top_bit = g.faults.leaf.top_bit();
    let e = &mut g.ev;
    e.pci = g.pci;
    if e.irq.load(Ordering::Acquire).is_null() {
        let mut irq = core::ptr::null_mut();
        let ctx = (e as *mut Events).cast::<c_void>();
        let rc =
            unsafe { nv_rs_irq_prepare(g.pci, MSIX | MSI | INTX, 8, &GA10X_OPS, ctx, &mut irq) };
        if rc != 0 {
            return Err(rc);
        }
        let irq_mode = unsafe { nv_rs_irq_mode(irq) };
        let msi_policy = GspSingleMsiPolicy::for_boot_id(&boot_id).with_single_msi(irq_mode == MSI);
        e.msi_policy = msi_policy;
        crate::uvm_r620::irq_set_transport_mode(irq_mode);
        e.irq.store(irq, Ordering::Release);
        e.r620_fault_top_bit.store(fault_top_bit, Ordering::Release);
        e.r620_fault_attached.store(true, Ordering::Release);
        let rc = unsafe { nv_rs_irq_arm(irq) };
        if rc != 0 {
            e.r620_fault_attached.store(false, Ordering::Release);
            let old = e.irq.swap(core::ptr::null_mut(), Ordering::AcqRel);
            if !old.is_null() {
                unsafe { nv_rs_irq_close(old) };
            }
            e.armed.store(false, Ordering::Release);
            return Err(rc);
        }
        e.armed.store(true, Ordering::Release);
        return Ok(irq_mode);
    }
    let irq = e.irq.load(Ordering::Acquire);
    let irq_mode = unsafe { nv_rs_irq_mode(irq) };
    crate::uvm_r620::irq_set_transport_mode(irq_mode);
    e.r620_fault_top_bit.store(fault_top_bit, Ordering::Release);
    let was_attached = e.r620_fault_attached.swap(true, Ordering::AcqRel);
    if !e.armed.load(Ordering::Acquire) {
        arm(g);
    } else if !was_attached {
        crate::uvm_r620::irq_unmask_hw();
    }
    Ok(irq_mode)
}

/// Detaches the R620 replayable-fault hardware interrupt source from `g.ev`. The caller has disabled its leaf.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn r620_detach_fault_irq(g: &mut Ga10xGpu) {
    let e = &g.ev;
    let was_attached = e.r620_fault_attached.swap(false, Ordering::AcqRel);
    if !was_attached {
        return;
    }
    let irq = e.irq.load(Ordering::Acquire);
    if irq.is_null() {
        e.r620_fault_wake.store(false, Ordering::Release);
        return;
    }
    unsafe {
        if e.nleaf != 0 && e.armed.load(Ordering::Acquire) {
            // The display and the engines use this interrupt too. To quiesce and arm it again would lose what they
            // raise meanwhile: the arm clears the leaves.
            // Twice: with several vectors, a thread of the first round may have found that another one had taken the
            // flag, and that one may still be at work.
            nv_rs_irq_synchronize(irq);
            e.r620_fault_wake.store(false, Ordering::Release);
            nv_rs_irq_synchronize(irq);
            return;
        }
        let _ = nv_rs_irq_quiesce(irq);
        e.r620_fault_wake.store(false, Ordering::Release);
        if e.nleaf == 0 {
            let old = e.irq.swap(core::ptr::null_mut(), Ordering::AcqRel);
            if !old.is_null() {
                let _ = nv_rs_irq_close(old);
            }
            e.armed.store(false, Ordering::Release);
        }
    }
}

/// At teardown: the enables off, the handler and the vector freed.
#[inline(never)]
pub(crate) fn stop(g: &mut Ga10xGpu, hardware_live: bool) {
    let e = &g.ev;
    e.on.store(false, Ordering::Release);
    e.r620_fault_attached.store(false, Ordering::Release);
    e.r620_fault_wake.store(false, Ordering::Release);
    e.fast_semsurf_wake.store(false, Ordering::Release);
    e.kcb.stop_begin();
    e.pending.store(0, Ordering::Release);
    let mut closed = true;
    let irq = e.irq.swap(core::ptr::null_mut(), Ordering::AcqRel);
    if !irq.is_null() {
        let close_rc = unsafe {
            if hardware_live {
                nv_rs_irq_close(irq)
            } else {
                nv_rs_irq_close_lost(irq)
            }
        };
        if close_rc != 0 {
            // Preserve the handle so a subsequent stop/teardown can retry instead of leaking
            // a registered IRQ owner.
            e.irq.store(irq, Ordering::Release);
            closed = false;
            ga10x_gsp::note(
                g.pci,
                b"events: irq close failed (rc, GPU)\0",
                close_rc as u64,
                u64::from(g.gpu_id),
                0,
                0,
            );
        } else {
            ga10x_gsp::note(
                g.pci,
                b"events: stopped (interrupts, GR0 seen, posts, busy retries)\0",
                e.irqs.load(Ordering::Relaxed),
                e.seen[0].load(Ordering::Relaxed),
                e.posts.load(Ordering::Relaxed),
                e.busy.load(Ordering::Relaxed),
            );
            ga10x_gsp::note(
                g.pci,
                b"events: stopped (GSP seen, DISP seen, unhandled GSP, unhandled DISP)\0",
                e.seen[SLOT_GSP].load(Ordering::Relaxed),
                e.seen[SLOT_DISP].load(Ordering::Relaxed),
                u64::from(e.unhandled_gsp.load(Ordering::Relaxed)),
                u64::from(e.unhandled_disp.load(Ordering::Relaxed)),
            );
        }
    }
    e.kcb.stop_drain();
    if closed {
        // The IRQ thread can no longer restore undelivered modeset events.
        for seq in e.vblank_pending_seq.iter() {
            seq.store(0, Ordering::Release);
        }
        e.hotplug_plug_pending.store(0, Ordering::Release);
        e.hotplug_unplug_pending.store(0, Ordering::Release);
        e.armed.store(false, Ordering::Release);
    }
}

/// Enables or disables hardware head VBLANK timing interrupts for `head` (0..4) on a GA10x+ GPU:
/// `NV_PDISP_FE_RM_INTR_EN_HEAD_TIMING(head)` (`0x611d80 + 4*head`, `v04_00..v05_01`) or
/// `NV_PDISP_FE_RM_INTR_EN1_HEAD_TIMING(head)` (`0x611ef0 + 4*head`, `v05_02+` Blackwell).
#[inline(never)]
pub(crate) fn set_vblank_intr(g: &mut Ga10xGpu, head: u32, enable: bool) {
    if head >= MAX_DISP_HEADS || g.ev.pci.is_null() {
        return;
    }
    let en_reg = g.ev.msi_policy.vblank_intr_en_reg(head);
    let cur = rd(g.ev.pci, en_reg);
    if cur == u32::MAX {
        return;
    }
    if enable {
        // Clear stale VBLANK status in W1C `NV_PDISP_FE_EVT_STAT_HEAD_TIMING(head)` (`0x611800 + 4*head`,
        // matching `kheadWriteVblankIntrEnable_KERNEL_{v04_00,v05_02}` -> `kheadResetPendingLastData_v03_00`).
        wr(
            g.ev.pci,
            PDISP_HEAD_TIMING_EVT_STAT_BASE + 4 * head,
            PDISP_HEAD_TIMING_VBLANK_BIT,
        );
        wr(g.ev.pci, en_reg, cur | PDISP_HEAD_TIMING_VBLANK_BIT);
        g.ev.unhandled_disp.store(0, Ordering::Relaxed);
        if g.ev.armed.load(Ordering::Acquire) {
            g.ev.unmask_slot(SLOT_DISP);
            if g.ev.msi_policy.should_retrigger_disp() && g.ev.vec[SLOT_DISP] != u32::MAX {
                wr(g.ev.pci, PDISP_FE_INTR_RETRIGGER_LOW, 1);
            }
        }
    } else {
        wr(g.ev.pci, en_reg, cur & !PDISP_HEAD_TIMING_VBLANK_BIT);
    }
}

/// The deferred retry (rmapi_node.c's work item, under the RM API node's lock): every slot still pending on a GA10x
/// GPU or a V100 whose events are on is posted through `post_now(gpu, slots)`. Returns the number of GA10x GPUs
/// with snapshotted modeset IRQ work written into `modeset_out` for dispatch after `nv_rs_rmapi_lock` is released.
pub(crate) fn retry(
    mut post_now: impl FnMut(u32, u32),
    modeset_out: &mut [PendingModeset],
) -> usize {
    let mut modeset_n = 0usize;
    crate::ga10x::each_active(|g| {
        let e = &g.ev;
        // also when the events are off: whoever sets it next starts the retry again
        e.handed_over.swap(false, Ordering::AcqRel);
        if e.on.load(Ordering::Acquire) {
            let mut p = e.pending.swap(0, Ordering::AcqRel);
            if g.has_posted_events()
                || g.has_pending_gsp_msgq()
                || crate::gsp_route::has_deferred_kcbs(g.gpu_id)
            {
                p |= 1 << SLOT_GSP;
            }
            if p != 0 {
                post_now(e.gpu.load(Ordering::Relaxed), p);
                e.posts.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            if g.has_pending_gsp_msgq() || g.has_posted_events() {
                // Even when event IRQs are not armed (no event registrations or IRQ arming failed),
                // service unread GSP status records (e.g. deferred GMCAPI `EXEC_HS_BINARY`) and
                // drain software-posted events.
                post_now(g.gpu_id, 1 << SLOT_GSP);
            }
            if crate::gsp_route::has_deferred_kcbs(g.gpu_id)
                && !crate::gsp_route::flush_deferred_kcbs(g, g.gpu_id)
            {
                unsafe { nv_rs_rmapi_engine_events_later() };
            }
        }
        if !e.has_modeset_work() {
            return;
        }
        if modeset_n == modeset_out.len() {
            // no room, or a caller that dispatches nothing: the deferred retry takes it
            unsafe { nv_rs_rmapi_engine_events_later() };
            return;
        }
        let mut pm = e.take_pending_modeset();
        if pm.gpu_id == 0 {
            pm.gpu_id = g.gpu_id;
        }
        modeset_out[modeset_n] = pm;
        modeset_n += 1;
    });
    for (idx, cell) in GSP_EVENTS.0.iter().enumerate() {
        let mut cur = GSP_EVENT_STATE[idx].load(Ordering::Acquire);
        let entered = loop {
            if (cur >> GSP_SLOT_STATE_SHIFT) != GSP_SLOT_ACTIVE {
                break false;
            }
            if (cur & GSP_SLOT_READER_MASK) == GSP_SLOT_READER_MASK {
                break false;
            }
            match GSP_EVENT_STATE[idx].compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::Acquire,
                Ordering::Acquire,
            ) {
                Ok(_) => break true,
                Err(next) => cur = next,
            }
        };
        if !entered {
            continue;
        }
        let (gpu, p) = {
            let e = unsafe { &*cell.get() };
            e.handed_over.swap(false, Ordering::AcqRel);
            if e.on.load(Ordering::Acquire) {
                let gpu = e.gpu.load(Ordering::Relaxed);
                let p = e.pending.swap(0, Ordering::AcqRel);
                if p != 0 {
                    e.posts.fetch_add(1, Ordering::Relaxed);
                }
                (gpu, p)
            } else {
                (0, 0)
            }
        };
        // Release the reader refcount before `post_now` so `stop_gsp_slot` never blocks
        // waiting on a callback while the caller may hold RMAPI locks. If `stop_gsp_slot`
        // already closed the IRQ and handed off reclamation (`GSP_SLOT_STOPPING_IRQ_CLOSED`),
        // the last exiting reader owns resetting slot storage and freeing the slot.
        let prev = GSP_EVENT_STATE[idx].fetch_sub(1, Ordering::AcqRel);
        if (prev >> GSP_SLOT_STATE_SHIFT) == GSP_SLOT_STOPPING_IRQ_CLOSED
            && (prev & GSP_SLOT_READER_MASK) == 1
        {
            core::sync::atomic::fence(Ordering::Acquire);
            unsafe { clear_gsp_slot_storage(idx) };
            GSP_EVENT_STATE[idx].store(GSP_SLOT_FREE << GSP_SLOT_STATE_SHIFT, Ordering::Release);
        }
        if p != 0 {
            post_now(gpu, p);
        }
    }
    for cell in GV100.0.iter() {
        let e = unsafe { &*cell.get() };
        if e.pci.load(Ordering::Acquire).is_null() || !e.on.load(Ordering::Acquire) {
            continue;
        }
        let p = e.pending.swap(0, Ordering::AcqRel);
        if p != 0 {
            post_now(e.gpu.load(Ordering::Acquire), p);
            e.posts.fetch_add(1, Ordering::Relaxed);
        }
    }
    modeset_n
}

const MAX_GSP_EVENT_SLOTS: usize = 8;

struct GspEventsTable([core::cell::UnsafeCell<Events>; MAX_GSP_EVENT_SLOTS]);
unsafe impl Sync for GspEventsTable {}

#[allow(clippy::declare_interior_mutable_const)]
const GSP_EVENT_EMPTY: core::cell::UnsafeCell<Events> = core::cell::UnsafeCell::new(Events {
    pci: core::ptr::null_mut(),
    irq: AtomicPtr::new(core::ptr::null_mut()),
    vec: [u32::MAX; SLOTS],
    leaf: [0; SLOTS],
    nleaf: 0,
    top: 0,
    leaf0: Leaf0Masks {
        nonstall_bits: 0,
        other_bits: 0,
    },
    msi_policy: GspSingleMsiPolicy::ZERO,
    gpu: AtomicU32::new(0),
    on: AtomicBool::new(false),
    armed: AtomicBool::new(false),
    pending: AtomicU32::new(0),
    vblank_pending_seq: [const { AtomicU64::new(0) }; MAX_DISP_HEADS as usize],
    vblank_capture_seq: [const { AtomicU64::new(0) }; MAX_DISP_HEADS as usize],
    awaken_win_pending: AtomicU32::new(0),
    awaken_core_pending: AtomicU32::new(0),
    win_sem_pending: AtomicU32::new(0),
    rg_sem_pending: [const { AtomicU32::new(0) }; 4],
    hotplug_plug_pending: AtomicU32::new(0),
    hotplug_unplug_pending: AtomicU32::new(0),
    kcb: KcbQueue::new(),
    irqs: AtomicU64::new(0),
    seen: [const { AtomicU64::new(0) }; SLOTS],
    posts: AtomicU64::new(0),
    busy: AtomicU64::new(0),
    unhandled_gsp: AtomicU32::new(0),
    unhandled_disp: AtomicU32::new(0),
    r620_fault_attached: AtomicBool::new(false),
    r620_fault_top_bit: AtomicU32::new(0),
    r620_fault_wake: AtomicBool::new(false),
    fast_semsurf_wake: AtomicBool::new(false),
    handed_over: AtomicBool::new(false),
});
const GSP_SLOT_FREE: u32 = 0;
const GSP_SLOT_INIT: u32 = 1;
const GSP_SLOT_ACTIVE: u32 = 2;
const GSP_SLOT_STOPPING: u32 = 3;
const GSP_SLOT_STOPPING_IRQ_CLOSED: u32 = 4;
const GSP_SLOT_STATE_SHIFT: u32 = 28;
const GSP_SLOT_READER_MASK: u32 = (1u32 << GSP_SLOT_STATE_SHIFT) - 1;

static GSP_EVENTS: GspEventsTable = GspEventsTable([GSP_EVENT_EMPTY; MAX_GSP_EVENT_SLOTS]);
/// Packed `(state << GSP_SLOT_STATE_SHIFT) | retry_reader_count` per GSP event slot.
static GSP_EVENT_STATE: [AtomicU32; MAX_GSP_EVENT_SLOTS] =
    [const { AtomicU32::new(GSP_SLOT_FREE << GSP_SLOT_STATE_SHIFT) }; MAX_GSP_EVENT_SLOTS];

/// Clears a closed, reader-free GSP event slot's fields before transitioning it back to
/// `GSP_SLOT_FREE`.
///
/// # Safety
/// Caller must hold exclusive ownership of `slot_idx`: its IRQ handler is closed, its
/// state prevents concurrent `retry()` / `setup_and_arm_gsp()` / `stop_gsp_slot()` access,
/// and all prior `retry()` readers have exited with Acquire visibility.
unsafe fn clear_gsp_slot_storage(slot_idx: usize) {
    let e = unsafe { &mut *GSP_EVENTS.0[slot_idx].get() };
    e.armed.store(false, Ordering::Release);
    e.msi_policy = GspSingleMsiPolicy::default();
    e.pci = core::ptr::null_mut();
}

/// Prepares and arms non-stall GR0/CE interrupt delivery for a live `gsp_bringup` session
/// using the `NV2080_CTRL_CMD_INTERNAL_INTR_GET_KERNEL_TABLE` (`0x2080_0a5c`) reply.
/// Returns the allocated static slot index on success.
#[allow(dead_code)]
#[inline(never)]
pub(crate) fn setup_and_arm_gsp(
    pci: *mut c_void,
    gpu_id: u32,
    table_bytes: &[u8],
) -> Result<usize, i32> {
    if !unsafe { nv_rs_ga10x_events_enabled() } || pci.is_null() {
        return Err(ENODEV);
    }
    let mut slot_idx = None;
    for (idx, state) in GSP_EVENT_STATE.iter().enumerate() {
        if state
            .compare_exchange(
                GSP_SLOT_FREE << GSP_SLOT_STATE_SHIFT,
                GSP_SLOT_INIT << GSP_SLOT_STATE_SHIFT,
                Ordering::AcqRel,
                Ordering::Relaxed,
            )
            .is_ok()
        {
            slot_idx = Some(idx);
            break;
        }
    }
    let Some(idx) = slot_idx else {
        return Err(EINVAL);
    };
    let ptr = GSP_EVENTS.0[idx].get();
    let boot_id = BootId::from_pmc_boot(rd(pci, 0), rd(pci, 0xa00));
    let msi_policy = GspSingleMsiPolicy::for_boot_id(&boot_id);
    let nleaf = {
        // Exclusive access while slot is in `GSP_SLOT_INIT` (`FREE` guarantees 0 readers,
        // `retry` and `stop_gsp_slot` ignore non-ACTIVE slots, and no IRQ handler exists yet).
        let e = unsafe { &mut *ptr };
        e.pci = pci;
        e.msi_policy = GspSingleMsiPolicy::default();
        e.on.store(false, Ordering::Release);
        e.armed.store(false, Ordering::Release);
        e.pending.store(0, Ordering::Release);
        e.handed_over.store(false, Ordering::Release);
        for seq in e.vblank_pending_seq.iter() {
            seq.store(0, Ordering::Release);
        }
        for seq in e.vblank_capture_seq.iter() {
            seq.store(0, Ordering::Release);
        }
        e.irqs.store(0, Ordering::Relaxed);
        e.posts.store(0, Ordering::Relaxed);
        e.busy.store(0, Ordering::Relaxed);
        for s in e.seen.iter() {
            s.store(0, Ordering::Relaxed);
        }
        for v in e.vec.iter_mut() {
            *v = u32::MAX;
        }
        let n = fw::rd32(table_bytes, 0).unwrap_or(0).min(128) as usize;
        for i in 0..n {
            let r = 4 + 16 * i;
            if r + 16 > table_bytes.len() {
                break;
            }
            let idx_eng = fw::rd16(table_bytes, r).unwrap_or(0);
            let nonstall = fw::rd32(table_bytes, r + 12).unwrap_or(u32::MAX);
            let slot = match idx_eng {
                84 => 0,
                15..=24 => 1 + usize::from(idx_eng - 15),
                _ => continue,
            };
            if nonstall != u32::MAX && nonstall < 32 * 64 {
                e.vec[slot] = nonstall;
            }
        }
        e.nleaf = 0;
        for slot in 0..SLOTS {
            let v = e.vec[slot];
            if v == u32::MAX {
                continue;
            }
            if !e.leaf[..e.nleaf].contains(&(v / 32)) {
                e.leaf[e.nleaf] = v / 32;
                e.nleaf += 1;
            }
        }
        e.top = 0;
        for &leaf in e.leaf[..e.nleaf].iter() {
            e.top |= 1 << (leaf / 2);
        }
        ga10x_gsp::note(
            pci,
            b"events: GR0, CE2, CE3 non-stall vectors, leaf registers\0",
            u64::from(e.vec[0]),
            u64::from(e.vec[3]),
            u64::from(e.vec[4]),
            e.nleaf as u64,
        );
        if e.nleaf == 0 {
            e.pci = core::ptr::null_mut();
        }
        e.nleaf
    };
    if nleaf == 0 {
        GSP_EVENT_STATE[idx].store(GSP_SLOT_FREE << GSP_SLOT_STATE_SHIFT, Ordering::Release);
        return Err(ENODEV);
    }
    let mut irq = core::ptr::null_mut();
    let ctx = ptr.cast::<c_void>();
    let rc = unsafe { nv_rs_irq_prepare(pci, MSIX | MSI | INTX, 8, &GA10X_OPS, ctx, &mut irq) };
    if rc != 0 {
        unsafe { (*ptr).pci = core::ptr::null_mut() };
        GSP_EVENT_STATE[idx].store(GSP_SLOT_FREE << GSP_SLOT_STATE_SHIFT, Ordering::Release);
        return Err(rc);
    }
    {
        let e = unsafe { &mut *ptr };
        e.msi_policy = msi_policy.with_single_msi(unsafe { nv_rs_irq_mode(irq) } == MSI);
        e.irq.store(irq, Ordering::Release);
        e.gpu.store(gpu_id, Ordering::Release);
        e.on.store(true, Ordering::Release);
    }
    let arm_rc = unsafe { nv_rs_irq_arm(irq) };
    if arm_rc != 0 {
        let closed = {
            let e = unsafe { &*ptr };
            e.on.store(false, Ordering::Release);
            e.pending.store(0, Ordering::Release);
            let old = e.irq.swap(core::ptr::null_mut(), Ordering::AcqRel);
            if !old.is_null() && unsafe { nv_rs_irq_close(old) } != 0 {
                e.irq.store(old, Ordering::Release);
                false
            } else {
                true
            }
        };
        if closed {
            unsafe { clear_gsp_slot_storage(idx) };
            GSP_EVENT_STATE[idx].store(GSP_SLOT_FREE << GSP_SLOT_STATE_SHIFT, Ordering::Release);
        } else {
            GSP_EVENT_STATE[idx]
                .store(GSP_SLOT_STOPPING << GSP_SLOT_STATE_SHIFT, Ordering::Release);
        }
        return Err(arm_rc);
    }
    let e = unsafe { &*ptr };
    e.armed.store(true, Ordering::Release);
    GSP_EVENT_STATE[idx].store(GSP_SLOT_ACTIVE << GSP_SLOT_STATE_SHIFT, Ordering::Release);
    core::sync::atomic::fence(Ordering::SeqCst);
    if e.pending.load(Ordering::Relaxed) != 0 {
        unsafe { nv_rs_rmapi_engine_events_later() };
    }
    ga10x_gsp::note(
        pci,
        b"events: on (rc, GPU, TOP_EN)\0",
        arm_rc as u64,
        u64::from(gpu_id),
        u64::from(rd(pci, INTR + 0x1608)),
        0,
    );
    Ok(idx)
}

/// Stops and releases a `gsp_bringup` non-stall MSI slot during teardown.
#[allow(dead_code)]
#[inline(never)]
pub(crate) fn stop_gsp_slot(slot_idx: usize) {
    if slot_idx >= MAX_GSP_EVENT_SLOTS {
        return;
    }
    let mut cur = GSP_EVENT_STATE[slot_idx].load(Ordering::Acquire);
    loop {
        if (cur >> GSP_SLOT_STATE_SHIFT) != GSP_SLOT_ACTIVE {
            return;
        }
        let stopping = (GSP_SLOT_STOPPING << GSP_SLOT_STATE_SHIFT) | (cur & GSP_SLOT_READER_MASK);
        match GSP_EVENT_STATE[slot_idx].compare_exchange_weak(
            cur,
            stopping,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
    let ptr = GSP_EVENTS.0[slot_idx].get();
    let closed = {
        let e = unsafe { &*ptr };
        e.on.store(false, Ordering::Release);
        e.pending.store(0, Ordering::Release);
        let mut closed = true;
        let irq = e.irq.swap(core::ptr::null_mut(), Ordering::AcqRel);
        if !irq.is_null() {
            let close_rc = unsafe { nv_rs_irq_close(irq) };
            if close_rc != 0 {
                e.irq.store(irq, Ordering::Release);
                closed = false;
                if !e.pci.is_null() {
                    ga10x_gsp::note(
                        e.pci,
                        b"events: irq close failed (rc, GPU)\0",
                        close_rc as u64,
                        u64::from(e.gpu.load(Ordering::Relaxed)),
                        0,
                        0,
                    );
                }
            } else if !e.pci.is_null() {
                ga10x_gsp::note(
                    e.pci,
                    b"events: stopped (interrupts, GR0 seen, posts, busy retries)\0",
                    e.irqs.load(Ordering::Relaxed),
                    e.seen[0].load(Ordering::Relaxed),
                    e.posts.load(Ordering::Relaxed),
                    e.busy.load(Ordering::Relaxed),
                );
            }
        }
        closed
    };
    if !closed {
        // Keep the IRQ-active slot quarantined in `GSP_SLOT_STOPPING` (preserving any
        // reader bits) so neither `retry()` nor `setup_and_arm_gsp()` touches it.
        return;
    }
    let mut cur = GSP_EVENT_STATE[slot_idx].load(Ordering::Acquire);
    for _ in 0..1_000_000u32 {
        if (cur & GSP_SLOT_READER_MASK) == 0 {
            break;
        }
        core::hint::spin_loop();
        cur = GSP_EVENT_STATE[slot_idx].load(Ordering::Acquire);
    }
    loop {
        if (cur & GSP_SLOT_READER_MASK) == 0 {
            // IRQ handler is closed and all `retry()` readers have exited; exclusive access
            // is guaranteed.
            core::sync::atomic::fence(Ordering::Acquire);
            unsafe { clear_gsp_slot_storage(slot_idx) };
            GSP_EVENT_STATE[slot_idx]
                .store(GSP_SLOT_FREE << GSP_SLOT_STATE_SHIFT, Ordering::Release);
            return;
        }
        let handoff =
            (GSP_SLOT_STOPPING_IRQ_CLOSED << GSP_SLOT_STATE_SHIFT) | (cur & GSP_SLOT_READER_MASK);
        match GSP_EVENT_STATE[slot_idx].compare_exchange_weak(
            cur,
            handoff,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                // Readers remain active past the drain budget; the last exiting `retry()`
                // reader will clear slot storage and transition the slot back to `GSP_SLOT_FREE`.
                return;
            }
            Err(next) => cur = next,
        }
    }
}

/// The non-stall notifier index of an event slot's engine (subdevice notifiers), or None.
/// Matches `eventGetEngineTypeFromSubNotifyIndex` (`0x329820`) in 580.196.07 `nv-kernel.o_binary`.
pub(crate) fn slot_of_notifier(index: u32) -> Option<u32> {
    match index {
        0x0c => Some(0),                                        // GR0
        0x17..=0x20 => Some(1 + index - 0x17),                  // CE0..9
        0x0e..=0x15 => Some(SLOT_NVDEC0 as u32 + index - 0x0e), // NVDEC0..7
        0x26..=0x28 => Some(SLOT_NVENC0 as u32 + index - 0x26), // NVENC0..2
        0xb7 => Some(SLOT_NVENC0 as u32 + 3),                   // NVENC3
        0x7e => Some(SLOT_NVJPG0 as u32),                       // NVJPG0
        0x99 => Some(SLOT_OFA0 as u32),                         // OFA0
        0x73 => Some(SLOT_SEC2 as u32),                         // SEC2
        _ => None,
    }
}

// ---- GV100 ----

const MAX_GV100: usize = 8;

/// One V100's events. Valid all-zero.
struct Gv100 {
    pci: AtomicPtr<c_void>,
    owner: *mut c_void,
    /// nvdriver's own callbacks and their context (`live_pci_irq` on); `inner_ctx` null = ours alone.
    inner: Option<IrqCallbacks>,
    inner_ctx: *mut c_void,
    inner_woke: AtomicBool,
    gpu: AtomicU32,
    mask: AtomicU32,
    gr_bit: u32,
    ce_bit: [u32; 9],
    pending: AtomicU32,
    on: AtomicBool,
    stuck: AtomicU32,
    irqs: AtomicU64,
    posts: AtomicU64,
    busy: AtomicU64,
}

struct Gv100Table([core::cell::UnsafeCell<Gv100>; MAX_GV100]);
unsafe impl Sync for Gv100Table {}

#[allow(clippy::declare_interior_mutable_const)]
const GV100_EMPTY: core::cell::UnsafeCell<Gv100> = core::cell::UnsafeCell::new(Gv100 {
    pci: AtomicPtr::new(core::ptr::null_mut()),
    owner: core::ptr::null_mut(),
    inner: None,
    inner_ctx: core::ptr::null_mut(),
    inner_woke: AtomicBool::new(false),
    gpu: AtomicU32::new(0),
    mask: AtomicU32::new(0),
    gr_bit: u32::MAX,
    ce_bit: [u32::MAX; 9],
    pending: AtomicU32::new(0),
    on: AtomicBool::new(false),
    stuck: AtomicU32::new(0),
    irqs: AtomicU64::new(0),
    posts: AtomicU64::new(0),
    busy: AtomicU64::new(0),
});
static GV100: Gv100Table = Gv100Table([GV100_EMPTY; MAX_GV100]);

const PMC_INTR_NONSTALL: u32 = 0x104;
const PMC_INTR_EN_SET_NONSTALL: u32 = 0x164;
const PMC_INTR_EN_CLEAR_NONSTALL: u32 = 0x184;

impl Gv100 {
    /// `NV_PTOP_DEVICE_INFO`: the PMC non-stall bits of GR and the copy engines (LCE).
    fn ptop(&mut self) {
        let pci = self.pci.load(Ordering::Relaxed);
        self.gr_bit = u32::MAX;
        self.ce_bit = [u32::MAX; 9];
        let (mut kind, mut inst, mut intr) = (u32::MAX, 0u32, u32::MAX);
        for i in 0..64 {
            let d = rd(pci, 0x2_2700 + 4 * i);
            match d & 3 {
                0 => continue,
                1 => inst = (d >> 26) & 0xf,
                2 => {
                    if d & 8 != 0 {
                        intr = (d >> 15) & 0x1f;
                    }
                }
                _ => kind = (d >> 2) & 0x1fff_ffff,
            }
            if d & 0x8000_0000 != 0 {
                continue; // chained: the record goes on
            }
            if kind == 0 && intr < 32 {
                self.gr_bit = intr;
            } else if kind == 0x13 && inst < 9 && intr < 32 {
                self.ce_bit[inst as usize] = intr;
            }
            kind = u32::MAX;
            inst = 0;
            intr = u32::MAX;
        }
        let mut m = if self.gr_bit < 32 {
            1 << self.gr_bit
        } else {
            0
        };
        for &b in self.ce_bit.iter() {
            if b < 32 {
                m |= 1 << b;
            }
        }
        self.mask
            .store(m & !self.stuck.load(Ordering::Relaxed), Ordering::Release);
    }

    /// Hard IRQ: clears our sources, posts nothing; `got` slots into `pending`. A pending bit whose source we cannot
    /// find would send the MSI again at once: that engine's events stay off.
    fn top(&self) -> bool {
        let pci = self.pci.load(Ordering::Relaxed);
        self.irqs.fetch_add(1, Ordering::Relaxed);
        let raw = rd(pci, PMC_INTR_NONSTALL);
        let mask = self.mask.load(Ordering::Acquire);
        let p = raw & mask;
        if p == 0 || raw == u32::MAX {
            return false;
        }
        let (mut got, mut stuck) = (0u32, 0u32);
        if self.gr_bit < 32 && p & (1 << self.gr_bit) != 0 {
            let s = rd(pci, 0x40_0120);
            // Acknowledge every pending W1C bit in `NV_PGRAPH_INTR_NONSTALL` (`NOTIFY` bit 0,
            // `SEMAPHORE` bit 1, etc.) so a non-semaphore GR non-stall interrupt does not leave
            // a residual bit that permanently quarantines `gr_bit`.
            if s != 0 && s != u32::MAX {
                wr(pci, 0x40_0120, s);
                got |= 1;
            } else {
                stuck |= 1 << self.gr_bit;
            }
        }
        for (i, &b) in self.ce_bit.iter().enumerate() {
            if b >= 32 || p & (1 << b) == 0 {
                continue;
            }
            let r = 0x10_4410 + 0x80 * i as u32;
            let s = rd(pci, r);
            if s != u32::MAX && s & 2 != 0 {
                wr(pci, r, 2);
                got |= 1 << (1 + i);
            } else {
                stuck |= 1 << b;
            }
        }
        if stuck != 0 {
            wr(pci, PMC_INTR_EN_CLEAR_NONSTALL, stuck);
            self.mask.fetch_and(!stuck, Ordering::AcqRel);
            self.stuck.fetch_or(stuck, Ordering::AcqRel);
        }
        if got != 0 {
            let rem = fast_post_nonstall(self.gpu.load(Ordering::Acquire), got);
            if rem != got {
                self.posts.fetch_add(1, Ordering::Relaxed);
            }
            if rem != 0 {
                self.pending.fetch_or(rem, Ordering::AcqRel);
            }
        }
        true
    }

    fn mask_hw(&self) {
        self.on.store(false, Ordering::Release);
        let pci = self.pci.load(Ordering::Relaxed);
        wr(
            pci,
            PMC_INTR_EN_CLEAR_NONSTALL,
            self.mask.load(Ordering::Relaxed) | self.stuck.load(Ordering::Relaxed),
        );
    }

    fn unmask_hw(&self) -> i32 {
        let m = self.mask.load(Ordering::Acquire);
        if m == 0 {
            return ENODEV;
        }
        self.on.store(true, Ordering::Release);
        let pci = self.pci.load(Ordering::Relaxed);
        wr(pci, MSI_REARM, 0);
        wr(pci, PMC_INTR_EN_SET_NONSTALL, m);
        0
    }

    /// Enabled stall interrupts still pending (`NV_PMC_INTR(0)` & `NV_PMC_INTR_EN(0)`); 0 when the GPU is gone.
    fn stall_left(&self) -> u32 {
        let pci = self.pci.load(Ordering::Relaxed);
        let raw = rd(pci, 0x100);
        let en = rd(pci, 0x140);
        if raw == u32::MAX || en == u32::MAX {
            0
        } else {
            raw & en
        }
    }
}

unsafe extern "C" fn gv100_top(ctx: *mut c_void, _vector: u32) -> u32 {
    unsafe {
        let e = &*ctx.cast::<Gv100>();
        if !e.top() {
            return NONE;
        }
        wr(e.pci.load(Ordering::Relaxed), MSI_REARM, 0);
        if e.pending.load(Ordering::Acquire) != 0 {
            WAKE_THREAD
        } else {
            HANDLED
        }
    }
}

unsafe extern "C" fn gv100_thread(ctx: *mut c_void, _vector: u32) {
    unsafe {
        let e = &*ctx.cast::<Gv100>();
        if e.on.load(Ordering::Acquire) {
            post(
                e.gpu.load(Ordering::Acquire),
                &e.pending,
                &e.on,
                &e.posts,
                &e.busy,
            );
        }
    }
}

unsafe extern "C" fn gv100_mask(ctx: *mut c_void) -> i32 {
    unsafe {
        (*ctx.cast::<Gv100>()).mask_hw();
        0
    }
}

unsafe extern "C" fn gv100_unmask(ctx: *mut c_void) -> i32 {
    unsafe { (*ctx.cast::<Gv100>()).unmask_hw() }
}

static GV100_OPS: IrqCallbacks = IrqCallbacks {
    mask: gv100_mask,
    unmask: gv100_unmask,
    top: gv100_top,
    thread: gv100_thread,
};

// nvdriver's callbacks and ours on the one MSI. nvdriver's top half goes first: it masks its pending stall bits
// before ours re-arms the MSI. The GPU sends no MSI until the last one is re-armed (0x88704 = 0), and an MSI for a
// stall interrupt nvdriver's top half leaves alone ended with no re-arm (every later RM event of the GPU then
// waited for libcuda's poll). So the MSI is re-armed after nvdriver's thread, and at the end of each top half that
// does not wake it; an enabled stall interrupt still pending there gets a second look from nvdriver's top half and
// is masked if nvdriver leaves it again (it would send the MSI again at once; nvdriver's storm breaker masks such
// bits too, and its next unmask enables them again).

unsafe extern "C" fn chain_mask(ctx: *mut c_void) -> i32 {
    unsafe {
        let e = &*ctx.cast::<Gv100>();
        let r = match e.inner {
            Some(inner) => (inner.mask)(e.inner_ctx),
            None => 0,
        };
        e.mask_hw();
        r
    }
}

unsafe extern "C" fn chain_unmask(ctx: *mut c_void) -> i32 {
    unsafe {
        let e = &*ctx.cast::<Gv100>();
        let r = match e.inner {
            Some(inner) => (inner.unmask)(e.inner_ctx),
            None => 0,
        };
        if e.mask.load(Ordering::Acquire) != 0 {
            // Even when the inner stall servicer refuses unmask (e.g. PGRAPH is
            // quarantined by the storm breaker), restore and keep the shared Linux IRQ
            // line armed so healthy GV100 non-stall RM completion events keep firing.
            return e.unmask_hw();
        }
        r
    }
}

unsafe extern "C" fn chain_top(ctx: *mut c_void, vector: u32) -> u32 {
    unsafe {
        let e = &*ctx.cast::<Gv100>();
        let Some(inner) = e.inner else {
            return gv100_top(ctx, vector);
        };
        let mut a = (inner.top)(e.inner_ctx, vector);
        let ours = e.top();
        if a != WAKE_THREAD && e.stall_left() != 0 {
            a = (inner.top)(e.inner_ctx, vector);
        }
        let pending = e.pending.load(Ordering::Acquire) != 0;
        if a == WAKE_THREAD {
            e.inner_woke.store(true, Ordering::Release);
            return WAKE_THREAD; // re-armed after the thread
        }
        let pci = e.pci.load(Ordering::Relaxed);
        let left = e.stall_left();
        if left != 0 {
            wr(pci, 0x180, left);
        }
        wr(pci, MSI_REARM, 0);
        if pending {
            WAKE_THREAD
        } else if a == HANDLED || ours || left != 0 {
            HANDLED
        } else {
            NONE
        }
    }
}

unsafe extern "C" fn chain_thread(ctx: *mut c_void, vector: u32) {
    unsafe {
        let e = &*ctx.cast::<Gv100>();
        if e.inner_woke.swap(false, Ordering::AcqRel) {
            if let Some(inner) = e.inner {
                (inner.thread)(e.inner_ctx, vector);
            }
            wr(e.pci.load(Ordering::Relaxed), MSI_REARM, 0);
        }
        if e.on.load(Ordering::Acquire) {
            post(
                e.gpu.load(Ordering::Acquire),
                &e.pending,
                &e.on,
                &e.posts,
                &e.busy,
            );
        }
    }
}

static CHAIN_OPS: IrqCallbacks = IrqCallbacks {
    mask: chain_mask,
    unmask: chain_unmask,
    top: chain_top,
    thread: chain_thread,
};

/// The V100 at `pci`'s entry (made when new), its non-stall bits read again.
#[inline(never)]
fn gv100_entry(pci: *mut c_void, gpu: u32) -> Option<&'static mut Gv100> {
    for cell in GV100.0.iter() {
        let e = unsafe { &mut *cell.get() };
        if e.pci.load(Ordering::Acquire) == pci {
            e.gpu.store(gpu, Ordering::Release);
            e.ptop();
            return Some(e);
        }
    }
    for cell in GV100.0.iter() {
        let e = unsafe { &mut *cell.get() };
        if e.pci
            .compare_exchange(
                core::ptr::null_mut(),
                pci,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            e.gpu.store(gpu, Ordering::Release);
            e.ptop();
            return Some(e);
        }
    }
    None
}

/// The IRQ owner `owner` was closed: its handlers are freed, so nothing reaches the V100 entries bound to it any more,
/// and they are free again (a GPU removed and probed again gets a new owner and a new entry). Ordinary deactivation
/// only quiesces the owner and keeps the entry.
pub(crate) fn gv100_owner_closed(owner: *mut c_void) {
    if owner.is_null() {
        return;
    }
    for cell in GV100.0.iter() {
        let e = unsafe { &mut *cell.get() };
        let pci = e.pci.load(Ordering::Acquire);
        if e.owner != owner || pci.is_null() {
            continue;
        }
        e.on.store(false, Ordering::Release);
        e.pending.store(0, Ordering::Release);
        // no device name: the PCI token may be gone with the owner's reference
        ga10x_gsp::note(
            core::ptr::null_mut(),
            b"gv100 events: entry freed, its IRQ owner closed (GPU, interrupts, posts, busy retries)\0",
            u64::from(e.gpu.load(Ordering::Relaxed)),
            e.irqs.load(Ordering::Relaxed),
            e.posts.load(Ordering::Relaxed),
            e.busy.load(Ordering::Relaxed),
        );
        e.owner = core::ptr::null_mut();
        e.inner = None;
        e.inner_ctx = core::ptr::null_mut();
        e.inner_woke.store(false, Ordering::Relaxed);
        e.gpu.store(0, Ordering::Relaxed);
        e.mask.store(0, Ordering::Relaxed);
        e.stuck.store(0, Ordering::Relaxed);
        e.irqs.store(0, Ordering::Relaxed);
        e.posts.store(0, Ordering::Relaxed);
        e.busy.store(0, Ordering::Relaxed);
        e.gr_bit = u32::MAX;
        e.ce_bit = [u32::MAX; 9];
        e.pci.store(core::ptr::null_mut(), Ordering::Release);
    }
}

/// `LiveEngine::arm_pgraph_irq` with `live_pci_irq` on, in place of its `nv_rs_irq_bind(owner, inner, inner_ctx)`:
/// binds our callbacks around nvdriver's. Returns what `nv_rs_irq_bind` returns; the caller arms. Without events
/// nvdriver's callbacks are bound alone.
#[inline(never)]
pub(crate) unsafe fn gv100_chain(
    owner: *mut c_void,
    pci: *mut c_void,
    gpu: u32,
    inner: &'static IrqCallbacks,
    inner_ctx: *mut c_void,
) -> i32 {
    unsafe {
        if !nv_rs_ga10x_events_enabled() || pci.is_null() || owner.is_null() {
            return nv_rs_irq_bind(owner, inner, inner_ctx);
        }
        let Some(e) = gv100_entry(pci, gpu) else {
            return nv_rs_irq_bind(owner, inner, inner_ctx);
        };
        e.owner = owner;
        e.inner = Some(*inner);
        e.inner_ctx = inner_ctx;
        let rc = nv_rs_irq_bind(owner, &CHAIN_OPS, (e as *mut Gv100).cast());
        ga10x_gsp::note(
            pci,
            b"gv100 events: with nvdriver's interrupt service (rc, GPU, non-stall mask)\0",
            rc as u64,
            u64::from(gpu),
            u64::from(e.mask.load(Ordering::Relaxed)),
            0,
        );
        rc
    }
}

/// `LiveEngine::arm_pgraph_irq` with `live_pci_irq` off: our callbacks alone on the GPU's cold IRQ owner, armed.
#[inline(never)]
pub(crate) unsafe fn gv100_alone(owner: *mut c_void, pci: *mut c_void, gpu: u32) -> i32 {
    unsafe {
        if !nv_rs_ga10x_events_enabled() || pci.is_null() || owner.is_null() {
            return EINVAL;
        }
        let Some(e) = gv100_entry(pci, gpu) else {
            return EINVAL;
        };
        e.owner = owner;
        e.inner = None;
        e.inner_ctx = core::ptr::null_mut();
        let mut rc = nv_rs_irq_bind(owner, &GV100_OPS, (e as *mut Gv100).cast());
        if rc == 0 || rc == -16 {
            rc = nv_rs_irq_arm(owner);
        }
        ga10x_gsp::note(
            pci,
            b"gv100 events: alone (rc, GPU, non-stall mask)\0",
            rc as u64,
            u64::from(gpu),
            u64::from(e.mask.load(Ordering::Relaxed)),
            0,
        );
        rc
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::RefCell;

    #[test]
    fn take_pending_modeset_carries_hardirq_vblank_capture_seq() {
        let cell = GSP_EVENT_EMPTY;
        let e = unsafe { &*cell.get() };
        e.gpu.store(0x1234, Ordering::Relaxed);
        assert_eq!(e.vblank_capture_seq(0), 0);
        assert_eq!(e.vblank_capture_seq(MAX_DISP_HEADS), 0);

        // Simulate hard-IRQ capture on head 0 before threaded delivery.
        assert_eq!(e.record_vblank_capture(0), 1);
        // Post-submission reader observes capture seq 1 even before delivery.
        assert_eq!(e.vblank_capture_seq(0), 1);

        let pm = e.take_pending_modeset();
        assert_eq!(pm.gpu_id, 0x1234);
        assert_eq!(pm.vblank_heads, 1u32 << 0);
        assert_eq!(pm.vblank_seqs, [1, 0, 0, 0]);
        // Consuming pending state must not advance capture seq or leave head pending.
        assert_eq!(e.vblank_capture_seq(0), 1);
        let empty = e.take_pending_modeset();
        assert_eq!(empty.vblank_heads, 0);
        assert_eq!(empty.vblank_seqs, [0, 0, 0, 0]);

        // Coalesced two hard-IRQ captures on head 2 carry the latest capture seq (2) once.
        assert_eq!(e.record_vblank_capture(2), 1);
        assert_eq!(e.record_vblank_capture(2), 2);
        let pm2 = e.take_pending_modeset();
        assert_eq!(pm2.vblank_heads, 1u32 << 2);
        assert_eq!(pm2.vblank_seqs, [0, 0, 2, 0]);
        let pm2_after = e.take_pending_modeset();
        assert_eq!(pm2_after.vblank_heads, 0);
        assert_eq!(pm2_after.vblank_seqs, [0, 0, 0, 0]);
    }

    /// Whatever [`ga10x_thread`] serves after the faults ends a look for the next fault.
    #[test]
    fn has_thread_work_sees_what_the_irq_thread_serves_after_the_faults() {
        let cell = GSP_EVENT_EMPTY;
        let e = unsafe { &*cell.get() };
        assert!(!e.has_thread_work());
        for flag in [&e.pending, &e.hotplug_plug_pending, &e.hotplug_unplug_pending] {
            flag.store(1, Ordering::Release);
            assert!(e.has_thread_work());
            flag.store(0, Ordering::Release);
        }
        e.fast_semsurf_wake.store(true, Ordering::Release);
        assert!(e.has_thread_work());
        e.fast_semsurf_wake.store(false, Ordering::Release);
        assert_eq!(e.record_vblank_capture(1), 1);
        assert!(e.has_thread_work());
        // claimed by another dispatcher: nothing left for the thread
        let _ = e.take_pending_modeset();
        assert!(!e.has_thread_work());
    }

    #[test]
    fn take_pending_modeset_isolates_capture_between_claim_and_dispatch() {
        let cell = GSP_EVENT_EMPTY;
        let e = unsafe { &*cell.get() };
        e.gpu.store(0x5678, Ordering::Relaxed);

        // Hard IRQ captures sequence N (= 1) on head 0.
        assert_eq!(e.record_vblank_capture(0), 1);

        // Consumer (e.g. RM retry worker) atomically claims head 0's pending state + seq N.
        let claimed_n = e.take_pending_modeset();
        assert_eq!(claimed_n.gpu_id, 0x5678);
        assert_eq!(claimed_n.vblank_heads, 1u32 << 0);
        assert_eq!(claimed_n.vblank_seqs, [1, 0, 0, 0]);

        // Hard IRQ captures N+1 (= 2) after N was claimed, before N is dispatched.
        assert_eq!(e.record_vblank_capture(0), 2);
        // Submission sampler sees N+1 immediately while claimed_n stays pinned to N.
        assert_eq!(e.vblank_capture_seq(0), 2);
        assert_eq!(claimed_n.vblank_seqs, [1, 0, 0, 0]);

        // Next claim receives N+1 exactly once, followed by an empty claim.
        let claimed_n1 = e.take_pending_modeset();
        assert_eq!(claimed_n1.vblank_heads, 1u32 << 0);
        assert_eq!(claimed_n1.vblank_seqs, [2, 0, 0, 0]);
        let after = e.take_pending_modeset();
        assert_eq!(after.vblank_heads, 0);
        assert_eq!(after.vblank_seqs, [0, 0, 0, 0]);

        // Two captures before claim coalesce to one delivery of the latest seq (4), never twice.
        assert_eq!(e.record_vblank_capture(0), 3);
        assert_eq!(e.record_vblank_capture(0), 4);
        assert_eq!(e.record_vblank_capture(3), 1);
        let coalesced = e.take_pending_modeset();
        assert_eq!(coalesced.vblank_heads, (1u32 << 0) | (1u32 << 3));
        assert_eq!(coalesced.vblank_seqs, [4, 0, 0, 1]);
        let coalesced_after = e.take_pending_modeset();
        assert_eq!(coalesced_after.vblank_heads, 0);
        assert_eq!(coalesced_after.vblank_seqs, [0, 0, 0, 0]);

        // Wraparound skips 0 and keeps bit 63 free for `VBLANK_PENDING_CLAIMED_BIT`.
        e.vblank_capture_seq[1].store(VBLANK_SEQ_MASK, Ordering::Release);
        assert_eq!(e.record_vblank_capture(1), 1);
        assert_eq!(e.vblank_capture_seq(1), 1);
        let wrapped = e.take_pending_modeset();
        assert_eq!(wrapped.vblank_heads, 1u32 << 1);
        assert_eq!(wrapped.vblank_seqs, [0, 1, 0, 0]);
    }

    #[test]
    fn restore_vblank_pending_rejects_superseded_and_stopped_captures() {
        let cell = GSP_EVENT_EMPTY;
        let e = unsafe { &*cell.get() };
        e.gpu.store(0x9abc, Ordering::Relaxed);

        // 1. Unsuperseded claimed capture N can be restored once on contention and re-claimed.
        assert_eq!(e.record_vblank_capture(0), 1);
        let claimed = e.take_pending_modeset();
        assert_eq!(claimed.vblank_seqs[0], 1);
        assert!(e.restore_vblank_pending_if_current(0, 1));
        let retried = e.take_pending_modeset();
        assert_eq!(retried.vblank_heads, 1u32 << 0);
        assert_eq!(retried.vblank_seqs[0], 1);

        // 2. If N+1 is captured AND already claimed by the RM worker before N's retry
        //    attempts restoration, stale N MUST NOT be re-published.
        assert_eq!(e.record_vblank_capture(0), 2);
        let claimed_n1 = e.take_pending_modeset();
        assert_eq!(claimed_n1.vblank_seqs[0], 2);
        assert!(!e.restore_vblank_pending_if_current(0, 1));
        assert_eq!(e.take_pending_modeset().vblank_heads, 0);

        // 3. If stop() cleared the slot to 0, restoring N MUST fail.
        assert_eq!(e.record_vblank_capture(0), 3);
        let claimed_n2 = e.take_pending_modeset();
        assert_eq!(claimed_n2.vblank_seqs[0], 3);
        e.vblank_pending_seq[0].store(0, Ordering::Release);
        assert!(!e.restore_vblank_pending_if_current(0, 3));
        assert_eq!(e.take_pending_modeset().vblank_heads, 0);
    }

    #[test]
    fn ga10x_thread_dispatches_modeset_before_and_after_post() {
        let order: RefCell<std::vec::Vec<&'static str>> = RefCell::new(std::vec::Vec::new());
        run_ga10x_thread_dispatch(
            || order.borrow_mut().push("modeset"),
            || order.borrow_mut().push("post"),
        );
        assert_eq!(order.borrow().as_slice(), &["modeset", "post", "modeset"]);
    }

    /// The thread that serves the faults never waits for the RM API node: it starts the retry at the first busy answer,
    /// once, and nothing is lost. After a post it goes back to a fault that waits. A GV100's thread tries again.
    #[test]
    fn a_busy_node_does_not_hold_up_the_ga10x_irq_thread() {
        unsafe extern "C" {
            fn nv_rs_test_engine_events_busy(times: u32);
            fn nv_rs_test_engine_events_calls() -> u32;
            fn nv_rs_test_engine_events_during(slots: *const AtomicU32, times: u32);
        }
        const SLOTS: u32 = 0b101;
        let cell = GSP_EVENT_EMPTY;
        let e = unsafe { &*cell.get() };
        e.gpu.store(7, Ordering::Relaxed);
        let counts = || (e.posts.load(Ordering::Relaxed), e.busy.load(Ordering::Relaxed));
        let left = || e.pending.load(Ordering::Relaxed);
        let calls = || unsafe { nv_rs_test_engine_events_calls() };
        let kicks = || crate::gsp_route::TEST_RM_ENGINE_EVENTS_KICKS.load(Ordering::Relaxed);
        let (first_call, first_kick) = (calls(), kicks());
        let since = || (calls() - first_call, kicks() - first_kick);

        e.on.store(true, Ordering::Relaxed);
        e.pending.store(SLOTS, Ordering::Relaxed);
        assert!(e.has_thread_work());
        unsafe { nv_rs_test_engine_events_busy(5) };
        post_or_hand_over(e);
        assert_eq!((left(), counts(), since()), (SLOTS, (0, 1), (1, 1)));
        // the retry has them now: they do not end a look for the next fault
        assert!(!e.has_thread_work());
        // the next interrupt tries again, and does not start the retry a second time
        e.pending.fetch_or(0b1000, Ordering::Relaxed);
        post_or_hand_over(e);
        assert_eq!((left(), counts(), since()), (0b1101, (0, 2), (2, 1)));

        post(7, &e.pending, &e.on, &e.posts, &e.busy);
        assert_eq!((left(), counts(), since()), (0, (1, 5), (6, 1)));

        // slots that come during every post: the thread stays with them, but not while a fault waits
        e.pending.store(SLOTS, Ordering::Relaxed);
        unsafe { nv_rs_test_engine_events_during(&e.pending, 2) };
        post_or_hand_over(e);
        assert_eq!((left(), counts(), since()), (0, (4, 5), (9, 1)));
        e.pending.store(SLOTS, Ordering::Relaxed);
        e.r620_fault_wake.store(true, Ordering::Relaxed);
        unsafe { nv_rs_test_engine_events_during(&e.pending, 1) };
        post_or_hand_over(e);
        assert_eq!((left(), counts(), since()), (1, (5, 5), (10, 1)));

        // stopped meanwhile: neither a try nor the retry
        e.handed_over.store(false, Ordering::Relaxed);
        e.on.store(false, Ordering::Relaxed);
        unsafe { nv_rs_test_engine_events_busy(1) };
        post_or_hand_over(e);
        assert_eq!((left(), counts(), since()), (1, (5, 6), (11, 1)));
    }

    /// The last CUDA program ends while the display and the engines use the interrupt: it stays on.
    #[test]
    fn taking_the_faults_out_leaves_the_shared_interrupt_on() {
        unsafe extern "C" {
            fn nv_rs_test_irq_synchronize_calls() -> u32;
        }
        let gpu_id = 0x000c_0044u32;
        crate::ga10x_gsp::with_test_rm_replies(&[], |gsp| {
            crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let g = crate::ga10x::get(gpu_id).unwrap();
                let irq = core::ptr::dangling_mut::<c_void>();
                g.ev.irq.store(irq, Ordering::Relaxed);
                g.ev.nleaf = 1;
                for flag in [&g.ev.armed, &g.ev.r620_fault_attached, &g.ev.r620_fault_wake] {
                    flag.store(true, Ordering::Relaxed);
                }
                g.ev.pending.store(1, Ordering::Relaxed);
                let calls = || unsafe { nv_rs_test_irq_synchronize_calls() };
                let before = calls();
                r620_detach_fault_irq(g); // nv_rs_irq_quiesce would end the test
                r620_detach_fault_irq(g); // only the first one finds something to do
                assert_eq!(calls() - before, 2);
                assert!(!g.ev.r620_fault_attached.load(Ordering::Relaxed));
                assert!(!g.ev.r620_fault_wake.load(Ordering::Relaxed));
                assert!(g.ev.armed.load(Ordering::Relaxed));
                assert_eq!(g.ev.pending.load(Ordering::Relaxed), 1);
                assert_eq!(g.ev.irq.swap(core::ptr::null_mut(), Ordering::Relaxed), irq);
                g.ev.armed.store(false, Ordering::Relaxed);
                g.ev.pending.store(0, Ordering::Relaxed);
                g.ev.nleaf = 0;
            });
        });
    }

    /// The retry owes one pass for each start, also when it finds the events off.
    #[test]
    fn retry_takes_what_was_handed_over_and_can_be_started_again() {
        let gpu_id = 0x000c_0043u32;
        crate::ga10x_gsp::with_test_rm_replies(&[], |gsp| {
            crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let e = &crate::ga10x::get(gpu_id).unwrap().ev;
                e.gpu.store(gpu_id, Ordering::Relaxed);
                for (on, posted) in [(true, 0b1000), (false, 0)] {
                    e.on.store(on, Ordering::Relaxed);
                    e.pending.store(0b1000, Ordering::Relaxed);
                    e.handed_over.store(true, Ordering::Relaxed);
                    let mut got = 0;
                    retry(|gpu, slots| got |= if gpu == gpu_id { slots } else { 0 }, &mut []);
                    assert_eq!(got, posted);
                    assert!(!e.handed_over.load(Ordering::Relaxed));
                }
                e.pending.store(0, Ordering::Relaxed);

                // display work stays for a caller that can take it
                e.hotplug_plug_pending.store(2, Ordering::Relaxed);
                assert_eq!(retry(|_, _| {}, &mut []), 0);
                assert_eq!(e.hotplug_plug_pending.load(Ordering::Relaxed), 2);
                let mut out = [PendingModeset::default()];
                assert_eq!(retry(|_, _| {}, &mut out), 1);
                assert_eq!((out[0].gpu_id, out[0].plug_mask), (gpu_id, 2));
                assert_eq!(retry(|_, _| {}, &mut out), 0);
            });
        });
    }

    #[test]
    fn record_vblank_capture_publishes_to_active_ga10x_slot_and_stop_clears_fast_semsurf_wake() {
        let gpu_id = 0x000c_0042u32;
        crate::ga10x_gsp::with_test_rm_replies(&[], |gsp| {
            crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let g = crate::ga10x::get(gpu_id).unwrap();
                g.ev.gpu.store(gpu_id, Ordering::Relaxed);
                assert_eq!(crate::ga10x::vblank_capture_seq_lockfree(gpu_id, 2), 0);
                assert_eq!(g.ev.record_vblank_capture(2), 1);
                assert_eq!(crate::ga10x::vblank_capture_seq_lockfree(gpu_id, 2), 1);
                assert_eq!(g.ev.record_vblank_capture(2), 2);
                assert_eq!(crate::ga10x::vblank_capture_seq_lockfree(gpu_id, 2), 2);

                g.ev.fast_semsurf_wake.store(true, Ordering::Release);
                stop(g, false);
                assert!(!g.ev.fast_semsurf_wake.load(Ordering::Acquire));
            });
        });
    }

    #[test]
    fn fast_post_nonstall_arms_and_dispatches_fast_semsurf_wake_without_waiter_leak() {
        let cell = GSP_EVENT_EMPTY;
        let e = unsafe { &*cell.get() };
        e.gpu.store(0x000c_0099u32, Ordering::Relaxed);

        // No armed fast SemSurf waiters -> fast_post_nonstall keeps fast_semsurf_wake clear.
        assert!(!crate::gsp_route::has_fast_semsurf_waiters());
        {
            let mut bus = EventsTopBus { e, vector: 0 };
            let _ = bus.fast_post_nonstall(1);
        }
        assert!(!e.fast_semsurf_wake.load(Ordering::Acquire));

        // Explicit wake flag is consumed once by dispatch_fast_semsurf_pending.
        e.fast_semsurf_wake.store(true, Ordering::Release);
        e.dispatch_fast_semsurf_pending(0x000c_0099u32);
        assert!(!e.fast_semsurf_wake.load(Ordering::Acquire));
    }
}
