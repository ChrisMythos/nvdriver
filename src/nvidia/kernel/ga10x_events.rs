//! RM events from the engines' non-stall interrupts, for GA10x GPUs and for nvdriver's GV100.
//!
//! libcuda waits for GPU work on RM events: an OS-event file it registered for a subdevice notifier (GR0, a copy
//! engine) gets a dataless event when the engine's non-stall interrupt fires (NVIDIA: `kgraphicsServiceNotification
//! Interrupt`, `kceNonstallIntrService` -> `engineNonStallIntrNotify` -> `nv_post_event`). Without it, blocking-sync
//! waits end only at libcuda's 100 ms fallback.
//!
//! GA10x: NVIDIA's kernel side takes the GPU's MSI, clears the engine's LEAF bit (`intrClearLeafVector`:
//! `NV_VIRTUAL_FUNCTION_PRIV_CPU_INTR_LEAF(v / 32)` = bit v % 32, write 1 to clear) and re-arms the top level
//! (`intrRetriggerTopLevel`: the subtree's TOP_EN cleared and set again, so whatever is still pending sends a new
//! MSI). Here the same with one MSI vector of the GPU's own (nothing else in nvidia_rs takes interrupts on a GA10x)
//! and only the GR0 / CE non-stall vectors enabled. The vectors come from GSP-RM's kernel interrupt table.
//!
//! GV100: the engines' non-stall interrupts are the PMC non-stall tree (`NV_PMC_INTR(1)` 0x104, enables set 0x164 /
//! clear 0x184), one bit per engine as `NV_PTOP_DEVICE_INFO` gives it (nouveau `gk104_top_parse`). Sources: GR
//! 0x400120 bit 1, each copy engine's `CE_INTR_STATUS` 0x104410 + 0x80 i bit 1 (write 1 to clear). The MSI re-arms by
//! `NV_XVE` 0x88704 = 0 (nouveau `gp100_pci_msi_rearm`). The callbacks wrap nvdriver's own (`LIVE_IRQ_OPS`) on the
//! GPU's one MSI when `live_pci_irq` is on, or run alone on its cold IRQ owner when it is off.
//!
//! The top halves only read and clear interrupt registers; the posting runs in the IRQ thread, where it tries the
//! RM API node's lock (rmapi_node.c `nv_rs_rmapi_engine_events`) and never waits for it. When the node stays busy
//! past the thread's tries, a deferred work item (rmapi_node.c `nv_rs_rmapi_engine_events_later`) posts what is
//! still pending once the lock is free ([`retry`]), so delivery never waits for another interrupt.
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};

use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp::{self, EINVAL, ENODEV};
use crate::irq::{IrqCallbacks, HANDLED, MSI, NONE, WAKE_THREAD};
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
    fn nv_rs_irq_quiesce(irq: *mut c_void) -> i32;
    fn nv_rs_irq_close(irq: *mut c_void) -> i32;
    fn nv_rs_irq_mode(irq: *const c_void) -> u32;
    fn nv_rs_pci_read32_irq(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32_irq(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_rmapi_engine_events(gpu: u32, mask: u32) -> i32;
    fn nv_rs_rmapi_engine_events_later();
    fn nv_rs_ga10x_events_enabled() -> bool;
}

/// Event slots:
/// - `0`: GR0 (`MC_ENGINE_IDX_GR0` 84, `NV2080_NOTIFIERS_GR0` 12)
/// - `1..=10`: CE0..9 (`MC_ENGINE_IDX_CE0..CE9` 15..=24, `NV2080_NOTIFIERS_CE0..CE9` 23..=32)
/// - `11..=18`: NVDEC0..7 (`MC_ENGINE_IDX_NVDEC0..NVDEC7` 65..=72, `NV2080_NOTIFIERS_NVDEC0..NVDEC7` 14..=21)
/// - `19..=22`: NVENC0..3 (`MC_ENGINE_IDX_NVENC0..NVENC3` 38..=41, `NV2080_NOTIFIERS_NVENC0..NVENC2` 38..=40, `NVENC3` 183)
/// - `23`: NVJPG0 (`MC_ENGINE_IDX_NVJPG` 51, `NV2080_NOTIFIERS_NVJPEG0` 126)
/// - `24`: OFA0 (`MC_ENGINE_IDX_OFA0` 81, `NV2080_NOTIFIERS_OFA0` 153)
/// - `25`: SEC2 (`MC_ENGINE_IDX_SEC2` 47, `NV2080_NOTIFIERS_SEC2` 115)
/// - `26`: FIFO (`MC_ENGINE_IDX_FIFO` 4, `NV2080_NOTIFIERS_FIFO_EVENT_MTHD` 35)
pub(crate) const SLOTS: usize = 27;

/// Maps an `MC_ENGINE_IDX_*` (`engine_idx.h`) from `INTR_GET_KERNEL_TABLE` (`0x2080_0a5c`) to an event slot.
fn slot_of_engine_idx(idx: u16) -> Option<usize> {
    match idx {
        84 => Some(0),                         // GR0
        15..=24 => Some(1 + usize::from(idx - 15)), // CE0..9
        65..=72 => Some(11 + usize::from(idx - 65)), // NVDEC0..7
        38..=41 => Some(19 + usize::from(idx - 38)), // NVENC0..3
        51 => Some(23),                        // NVJPG0
        81 => Some(24),                        // OFA0
        47 => Some(25),                        // SEC2
        4 => Some(26),                         // FIFO
        _ => None,
    }
}

fn rd(pci: *mut c_void, a: u32) -> u32 {
    let mut v = u32::MAX;
    unsafe { nv_rs_pci_read32_irq(pci, u64::from(a), &mut v) };
    v
}

fn wr(pci: *mut c_void, a: u32, v: u32) {
    unsafe { nv_rs_pci_write32_irq(pci, u64::from(a), v) };
}

/// Posts the event slots in `pending` of nvdriver's GPU `gpu` from the IRQ thread: the RM API node's lock is only
/// tried, about every 50-100 us while `on`, for up to about 200 ms (the thread also runs nvdriver's own stall service
/// on a V100); slots not posted stay pending, and the deferred retry ([`retry`]) is scheduled for them.
fn post(gpu: u32, pending: &AtomicU32, on: &AtomicBool, posts: &AtomicU64, busy: &AtomicU64) {
    let mut tries = 0u32;
    loop {
        let p = pending.swap(0, Ordering::AcqRel);
        if p == 0 {
            return;
        }
        let n = unsafe { nv_rs_rmapi_engine_events(gpu, p) };
        if n >= 0 {
            posts.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        pending.fetch_or(p, Ordering::AcqRel);
        busy.fetch_add(1, Ordering::Relaxed);
        tries += 1;
        if !on.load(Ordering::Acquire) {
            return;
        }
        if tries > 2000 {
            unsafe { nv_rs_rmapi_engine_events_later() };
            return;
        }
        ga10x_gsp::sleep_us(75);
    }
}

// ---- GA10x ----

/// A GA10x GPU's events. Valid all-zero.
pub(crate) struct Events {
    pci: *mut c_void,
    irq: AtomicPtr<c_void>,
    /// Non-stall vector of each slot, `u32::MAX` = none.
    vec: [u32; SLOTS],
    leaf: [u32; SLOTS],
    nleaf: usize,
    /// TOP_EN bits of the subtrees holding our leaves.
    top: u32,
    gpu: AtomicU32,
    on: AtomicBool,
    armed: AtomicBool,
    pending: AtomicU32,
    irqs: AtomicU64,
    seen: [AtomicU64; SLOTS],
    posts: AtomicU64,
    busy: AtomicU64,
    /// R620 shared PCI IRQ owner: bitmask of attached R620 interrupt sources
    /// (bit 0 = replayable faults, bit 1 = non-stall engine events).
    r620_sources: AtomicU32,
    /// `nv_rs_irq_mode(irq)` recorded when the R620 shared PCI IRQ owner was prepared.
    r620_irq_mode: AtomicU32,
    /// Set by `r620_top` when `uvm_r620::irq_top` asked for `WAKE_THREAD`, consumed by `r620_thread`.
    r620_fault_wake: AtomicBool,
    /// True once `r620_attach_nonstall_irq` has queried `0x2080_0a5c` for this session.
    r620_nonstall_probed: bool,
}

const INTR: u32 = 0xb8_0000;
const PCFG_XVE_CYA_2: u32 = 0x0008_8704;
const IRQ_MODE_MSI: u32 = 2;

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

    /// Reads and clears the LEAF bits of our vectors; returns the slots found (hard IRQ).
    fn collect(&self) -> u32 {
        let mut got = 0u32;
        for &leaf in self.leaf[..self.nleaf].iter() {
            let v = rd(self.pci, INTR + 0x1000 + 4 * leaf);
            if v == 0 || v == u32::MAX {
                continue;
            }
            let mut clear = 0u32;
            for (slot, &vec) in self.vec.iter().enumerate() {
                if vec != u32::MAX && vec / 32 == leaf && v & (1 << (vec % 32)) != 0 {
                    clear |= 1 << (vec % 32);
                    got |= 1 << slot;
                    self.seen[slot].fetch_add(1, Ordering::Relaxed);
                }
            }
            if clear != 0 {
                wr(self.pci, INTR + 0x1000 + 4 * leaf, clear);
            }
        }
        got
    }
}

unsafe extern "C" fn ga10x_top(ctx: *mut c_void, _vector: u32) -> u32 {
    unsafe {
        let e = &*ctx.cast::<Events>();
        e.irqs.fetch_add(1, Ordering::Relaxed);
        let got = e.collect();
        if got == 0 {
            return NONE;
        }
        e.pending.fetch_or(got, Ordering::AcqRel);
        // TOP_EN_CLEAR, then TOP_EN_SET: whatever is still pending sends a new MSI
        wr(e.pci, INTR + 0x1610, e.top);
        wr(e.pci, INTR + 0x1608, e.top);
        WAKE_THREAD
    }
}

unsafe extern "C" fn ga10x_thread(ctx: *mut c_void, _vector: u32) {
    unsafe {
        let e = &*ctx.cast::<Events>();
        if e.on.load(Ordering::Acquire) {
            post(
                e.gpu.load(Ordering::Relaxed),
                &e.pending,
                &e.on,
                &e.posts,
                &e.busy,
            );
        }
    }
}

unsafe extern "C" fn ga10x_mask(ctx: *mut c_void) -> i32 {
    unsafe {
        let e = &*ctx.cast::<Events>();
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
        for &leaf in e.leaf[..e.nleaf].iter() {
            let en = e.leaf_bits(leaf);
            wr(e.pci, INTR + 0x1000 + 4 * leaf, en); // stale ones cleared
            wr(e.pci, INTR + 0x1200 + 4 * leaf, en); // LEAF_EN_SET
        }
        wr(e.pci, INTR + 0x1608, e.top); // TOP_EN_SET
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
/// bytes: tableLen, table[128] of { u16 engineIdx; u32 pmcIntrMask, vectorStall, vectorNonStall }; 580's sizeof,
/// this runs only in the GSP-RM 580 boot, `Ga10xGpu::boot_rm`, never in the R620 session, whose GSP-RM 620 takes
/// only 620's 0x850, `nv_rs_core::uvm::r620_faults::INTR_GET_KERNEL_TABLE_PARAMS`), the GR0
/// (`MC_ENGINE_IDX_GR0` 84) and CE0..9 (15..24) non-stall vectors, then one MSI vector with our handler, nothing
/// enabled until the first event is registered ([`arm`]).
#[inline(never)]
pub(crate) fn setup(g: &mut Ga10xGpu) -> Result<(), i32> {
    let e = &mut g.ev;
    e.pci = g.pci;
    for v in e.vec.iter_mut() {
        *v = u32::MAX;
    }
    if !unsafe { nv_rs_ga10x_events_enabled() } {
        return Ok(());
    }
    let mut p = crate::ga10x_mem::params(0x840)?;
    let (c, s) = (g.mem.info.client, g.mem.info.subdevice);
    let st = g.rm_control(c, s, 0x2080_0a5c, &mut p.get()[..0x840])?;
    if st != 0 {
        return Err(crate::ga10x::status_to_errno(st));
    }
    let b = p.get();
    let e = &mut g.ev;
    let n = fw::rd32(b, 0).unwrap_or(0).min(128) as usize;
    for i in 0..n {
        let r = 4 + 16 * i;
        let idx = fw::rd16(b, r).unwrap_or(0);
        let nonstall = fw::rd32(b, r + 12).unwrap_or(u32::MAX);
        let Some(slot) = slot_of_engine_idx(idx) else {
            continue;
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
        g.pci,
        b"events: GR0, CE2, CE3 non-stall vectors, leaf registers\0",
        u64::from(e.vec[0]),
        u64::from(e.vec[3]),
        u64::from(e.vec[4]),
        e.nleaf as u64,
    );
    if e.nleaf == 0 {
        return Err(ENODEV);
    }
    let mut irq = core::ptr::null_mut();
    let ctx = (e as *mut Events).cast::<c_void>();
    let rc = unsafe { nv_rs_irq_prepare(g.pci, MSI, 1, &GA10X_OPS, ctx, &mut irq) };
    if rc != 0 {
        return Err(rc);
    }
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

/// At teardown: the enables off, the handler and the vector freed.
#[inline(never)]
pub(crate) fn stop(g: &mut Ga10xGpu) {
    let e = &mut g.ev;
    e.on.store(false, Ordering::Release);
    e.r620_sources.store(0, Ordering::Release);
    e.r620_irq_mode.store(0, Ordering::Release);
    e.r620_fault_wake.store(false, Ordering::Release);
    let irq = e.irq.swap(core::ptr::null_mut(), Ordering::AcqRel);
    if !irq.is_null() {
        unsafe { nv_rs_irq_close(irq) };
        if g.r620 {
            ga10x_gsp::note(
                g.pci,
                b"R620 events: stopped shared PCI IRQ owner (irqs, posts, busy)\0",
                e.irqs.load(Ordering::Relaxed),
                e.posts.load(Ordering::Relaxed),
                e.busy.load(Ordering::Relaxed),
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
        }
    }
    e.armed.store(false, Ordering::Release);
    e.r620_nonstall_probed = false;
    e.nleaf = 0;
    e.top = 0;
}

// ---- R620 shared PCI IRQ owner (Managed Plan S7 + Non-stall Media/GR/CE Events) ----

const R620_SRC_REPLAYABLE_FAULT: u32 = 1 << 0;
const R620_SRC_NONSTALL: u32 = 1 << 1;

fn r620_nonstall_mask_hw(e: &Events) {
    if e.pci.is_null() || e.nleaf == 0 {
        return;
    }
    wr(e.pci, INTR + 0x1610, e.top); // TOP_EN_CLEAR
    for &leaf in e.leaf[..e.nleaf].iter() {
        let en = e.leaf_bits(leaf);
        wr(e.pci, INTR + 0x1400 + 4 * leaf, en); // LEAF_EN_CLEAR
        wr(e.pci, INTR + 0x1000 + 4 * leaf, en); // clear pending leaf bits
    }
}

fn r620_nonstall_unmask_hw(e: &Events) {
    if e.pci.is_null() || e.nleaf == 0 {
        return;
    }
    for &leaf in e.leaf[..e.nleaf].iter() {
        let en = e.leaf_bits(leaf);
        wr(e.pci, INTR + 0x1000 + 4 * leaf, en); // clear stale bits
        wr(e.pci, INTR + 0x1200 + 4 * leaf, en); // LEAF_EN_SET
    }
    core::sync::atomic::fence(Ordering::SeqCst);
    wr(e.pci, INTR + 0x1608, e.top); // TOP_EN_SET
    if e.r620_irq_mode.load(Ordering::Acquire) == IRQ_MODE_MSI {
        wr(e.pci, PCFG_XVE_CYA_2, 0);
    }
}

/// Hardware mask callback for the R620 shared IRQ owner (`irq_adapter.c:116, 294`).
/// MUST unconditionally return 0 so `nv_rs_irq_close()` never aborts cleanup or leaks `THIS_MODULE`.
unsafe extern "C" fn r620_mask(ctx: *mut c_void) -> i32 {
    unsafe {
        let e = &*ctx.cast::<Events>();
        crate::uvm_r620::irq_mask_hw(true);
        r620_nonstall_mask_hw(e);
    }
    0
}

unsafe extern "C" fn r620_unmask(ctx: *mut c_void) -> i32 {
    unsafe {
        let e = &*ctx.cast::<Events>();
        let src = e.r620_sources.load(Ordering::Acquire);
        if src & R620_SRC_REPLAYABLE_FAULT != 0 {
            crate::uvm_r620::irq_unmask_hw();
        }
        if src & R620_SRC_NONSTALL != 0 {
            r620_nonstall_unmask_hw(e);
        }
    }
    0
}

unsafe extern "C" fn r620_top(ctx: *mut c_void, vector: u32) -> u32 {
    unsafe {
        let e = &*ctx.cast::<Events>();
        let src = e.r620_sources.load(Ordering::Acquire);
        let fault_rc = if src & R620_SRC_REPLAYABLE_FAULT != 0 {
            let rc = crate::uvm_r620::irq_top(vector);
            if rc == WAKE_THREAD {
                e.r620_fault_wake.store(true, Ordering::Release);
            }
            rc
        } else {
            NONE
        };
        let mut nonstall_got = 0u32;
        if src & R620_SRC_NONSTALL != 0 {
            nonstall_got = e.collect();
            if nonstall_got != 0 {
                e.irqs.fetch_add(1, Ordering::Relaxed);
                e.pending.fetch_or(nonstall_got, Ordering::AcqRel);
                wr(e.pci, INTR + 0x1610, e.top);
                core::sync::atomic::fence(Ordering::SeqCst);
                wr(e.pci, INTR + 0x1608, e.top);
                if e.r620_irq_mode.load(Ordering::Relaxed) == IRQ_MODE_MSI {
                    wr(e.pci, PCFG_XVE_CYA_2, 0);
                }
            }
        }
        if fault_rc == WAKE_THREAD || nonstall_got != 0 {
            WAKE_THREAD
        } else if fault_rc == HANDLED {
            HANDLED
        } else {
            NONE
        }
    }
}

unsafe extern "C" fn r620_thread(ctx: *mut c_void, vector: u32) {
    unsafe {
        let e = &*ctx.cast::<Events>();
        if e.r620_fault_wake.swap(false, Ordering::AcqRel) {
            crate::uvm_r620::irq_thread(vector);
        }
        if e.on.load(Ordering::Acquire) && e.pending.load(Ordering::Acquire) != 0 {
            post(
                e.gpu.load(Ordering::Relaxed),
                &e.pending,
                &e.on,
                &e.posts,
                &e.busy,
            );
        }
    }
}

static R620_IRQ_OPS: IrqCallbacks = IrqCallbacks {
    mask: r620_mask,
    unmask: r620_unmask,
    top: r620_top,
    thread: r620_thread,
};

/// Attaches non-stall engine interrupt delivery (GR0, CE0..9, NVDEC0..7, NVENC0..3, NVJPG0, OFA0, SEC2, FIFO)
/// to `g.ev`'s shared R620 PCI IRQ owner on non-stall `0x79` event registration.
/// Queries 620's `0x850`-byte `INTR_GET_KERNEL_TABLE` (`0x2080_0a5c`) once per session and caches the vectors
/// across attach/detach cycles.
#[inline(never)]
pub(crate) fn r620_attach_nonstall_irq(g: &mut Ga10xGpu) {
    if !g.r620 {
        return;
    }
    if g.ev.r620_sources.load(Ordering::Acquire) & R620_SRC_NONSTALL != 0 {
        return;
    }
    if !g.ev.r620_nonstall_probed {
        if !unsafe { nv_rs_ga10x_events_enabled() } {
            g.ev.r620_nonstall_probed = true;
            return;
        }
        const LEN_620: usize = nv_rs_core::uvm::r620_faults::INTR_GET_KERNEL_TABLE_PARAMS;
        let Ok(mut p) = crate::ga10x_mem::params(LEN_620) else {
            return;
        };
        fw::zero(&mut p.get()[..LEN_620]);
        let (c, s) = (g.mem.info.client, g.mem.info.subdevice);
        let Ok(st) = g.rm_control(c, s, 0x2080_0a5c, &mut p.get()[..LEN_620]) else {
            return;
        };
        g.ev.r620_nonstall_probed = true;
        if st != 0 {
            ga10x_gsp::error(
                g.pci,
                b"R620 non-stall events: INTR_GET_KERNEL_TABLE failed (status)\0",
                u64::from(st),
                0,
                0,
                0,
            );
            return;
        }
        let b = p.get();
        let e = &mut g.ev;
        for v in e.vec.iter_mut() {
            *v = u32::MAX;
        }
        let n = fw::rd32(b, 0).unwrap_or(0).min(128) as usize;
        for i in 0..n {
            let r = 4 + 16 * i;
            let idx = fw::rd16(b, r).unwrap_or(0);
            let nonstall = fw::rd32(b, r + 12).unwrap_or(u32::MAX);
            let Some(slot) = slot_of_engine_idx(idx) else {
                continue;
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
    }
    let e = &mut g.ev;
    if e.nleaf == 0 {
        return;
    }
    e.pci = g.pci;
    e.gpu.store(g.gpu_id, Ordering::Relaxed);
    e.on.store(true, Ordering::Release);
    if e.irq.load(Ordering::Acquire).is_null() {
        let mut irq = core::ptr::null_mut();
        let ctx = (e as *mut Events).cast::<c_void>();
        let rc = unsafe { nv_rs_irq_prepare(g.pci, MSI, 1, &R620_IRQ_OPS, ctx, &mut irq) };
        if rc != 0 {
            e.on.store(false, Ordering::Release);
            ga10x_gsp::error(
                g.pci,
                b"R620 non-stall events: irq_prepare failed (rc)\0",
                rc as u64,
                0,
                0,
                0,
            );
            return;
        }
        let irq_mode = unsafe { nv_rs_irq_mode(irq) };
        e.r620_irq_mode.store(irq_mode, Ordering::Release);
        e.irq.store(irq, Ordering::Release);
        e.r620_sources
            .fetch_or(R620_SRC_NONSTALL, Ordering::AcqRel);
        let rc = unsafe { nv_rs_irq_arm(irq) };
        if rc != 0 {
            e.r620_sources
                .fetch_and(!R620_SRC_NONSTALL, Ordering::AcqRel);
            e.on.store(false, Ordering::Release);
            let old = e.irq.swap(core::ptr::null_mut(), Ordering::AcqRel);
            if !old.is_null() {
                unsafe { nv_rs_irq_close(old) };
            }
            e.r620_irq_mode.store(0, Ordering::Release);
            e.armed.store(false, Ordering::Release);
            ga10x_gsp::error(
                g.pci,
                b"R620 non-stall events: irq_arm failed (rc)\0",
                rc as u64,
                0,
                0,
                0,
            );
            return;
        }
        e.armed.store(true, Ordering::Release);
    } else {
        let prev = e
            .r620_sources
            .fetch_or(R620_SRC_NONSTALL, Ordering::AcqRel);
        if prev & R620_SRC_NONSTALL == 0 {
            r620_nonstall_unmask_hw(e);
        }
    }
    ga10x_gsp::note(
        g.pci,
        b"R620 non-stall events: on (GR0|NVDEC0<<32, CE2|NVENC0<<32, NVENC1|NVENC2<<32, leaves|top<<32)\0",
        u64::from(e.vec[0]) | (u64::from(e.vec[11]) << 32),
        u64::from(e.vec[3]) | (u64::from(e.vec[19]) << 32),
        u64::from(e.vec[20]) | (u64::from(e.vec[21]) << 32),
        (e.nleaf as u64) | (u64::from(e.top) << 32),
    );
}

/// Detaches the R620 non-stall engine event source from `g.ev` when no R620 event mirrors remain.
/// Keeps the cached `0x2080_0a5c` vectors (`r620_nonstall_probed`, `vec`, `leaf`, `nleaf`, `top`)
/// so subsequent `0x79` registrations re-attach without re-querying GSP-RM. Closes `e.irq` (releasing
/// `/proc/interrupts` and `THIS_MODULE`) when no other R620 source remains; otherwise quiesces
/// (`synchronize_irq`) and re-arms the remaining source(s).
#[inline(never)]
pub(crate) fn r620_detach_nonstall_irq(g: &mut Ga10xGpu) {
    let e = &g.ev;
    let prev = e
        .r620_sources
        .fetch_and(!R620_SRC_NONSTALL, Ordering::AcqRel);
    if prev & R620_SRC_NONSTALL == 0 {
        return;
    }
    // Wake/exit any in-flight `post()` loop before `synchronize_irq` waits for `r620_thread`.
    e.on.store(false, Ordering::Release);
    r620_nonstall_mask_hw(e);
    ga10x_gsp::note(
        g.pci,
        b"R620 non-stall events: off (irqs, posts, seen[NVENC1]|NVENC2<<32, seen[CE0]|CE2<<32)\0",
        e.irqs.load(Ordering::Relaxed),
        e.posts.load(Ordering::Relaxed),
        (e.seen[20].load(Ordering::Relaxed) & 0xffff_ffff)
            | (e.seen[21].load(Ordering::Relaxed) << 32),
        (e.seen[1].load(Ordering::Relaxed) & 0xffff_ffff)
            | (e.seen[3].load(Ordering::Relaxed) << 32),
    );
    let remaining = prev & !R620_SRC_NONSTALL;
    if remaining == 0 {
        let irq = e.irq.swap(core::ptr::null_mut(), Ordering::AcqRel);
        if !irq.is_null() {
            unsafe { nv_rs_irq_close(irq) };
        }
        e.pending.store(0, Ordering::Release);
        e.armed.store(false, Ordering::Release);
        e.r620_irq_mode.store(0, Ordering::Release);
    } else {
        let irq = e.irq.load(Ordering::Acquire);
        if !irq.is_null() {
            unsafe {
                let _ = nv_rs_irq_quiesce(irq);
                e.pending.store(0, Ordering::Release);
                let _ = nv_rs_irq_arm(irq);
            }
        }
    }
}

/// Attaches the R620 replayable-fault interrupt source to `g.ev`'s shared PCI IRQ owner.
/// Phase 1 requests single `MSI` only (`nv_rs_irq_prepare(g.pci, MSI, 1, ...)`) so every enabled
/// `CPU_INTR` subtree funnels into one MSI vector with zero MSI-X vector-routing hazard.
/// Caller (`uvm_r620::register_if_ready`) MUST publish `{ pci, leaf }` under `FaultIntr` before
/// calling this function because `nv_rs_irq_prepare()` synchronously invokes `R620_IRQ_OPS.mask`.
#[inline(never)]
pub(crate) fn r620_attach_fault_irq(g: &mut Ga10xGpu) -> Result<u32, i32> {
    let e = &mut g.ev;
    e.pci = g.pci;
    if e.irq.load(Ordering::Acquire).is_null() {
        let mut irq = core::ptr::null_mut();
        let ctx = (e as *mut Events).cast::<c_void>();
        let rc = unsafe { nv_rs_irq_prepare(g.pci, MSI, 1, &R620_IRQ_OPS, ctx, &mut irq) };
        if rc != 0 {
            return Err(rc);
        }
        let irq_mode = unsafe { nv_rs_irq_mode(irq) };
        // Publish transport mode and source bit before nv_rs_irq_arm invokes R620_IRQ_OPS.unmask.
        crate::uvm_r620::irq_set_transport_mode(irq_mode);
        e.r620_irq_mode.store(irq_mode, Ordering::Release);
        e.irq.store(irq, Ordering::Release);
        e.r620_sources
            .fetch_or(R620_SRC_REPLAYABLE_FAULT, Ordering::AcqRel);
        let rc = unsafe { nv_rs_irq_arm(irq) };
        if rc != 0 {
            e.r620_sources
                .fetch_and(!R620_SRC_REPLAYABLE_FAULT, Ordering::AcqRel);
            let old = e.irq.swap(core::ptr::null_mut(), Ordering::AcqRel);
            if !old.is_null() {
                unsafe { nv_rs_irq_close(old) };
            }
            e.r620_irq_mode.store(0, Ordering::Release);
            e.armed.store(false, Ordering::Release);
            return Err(rc);
        }
        e.armed.store(true, Ordering::Release);
        return Ok(irq_mode);
    }
    let irq_mode = e.r620_irq_mode.load(Ordering::Acquire);
    crate::uvm_r620::irq_set_transport_mode(irq_mode);
    let prev = e
        .r620_sources
        .fetch_or(R620_SRC_REPLAYABLE_FAULT, Ordering::AcqRel);
    if prev & R620_SRC_REPLAYABLE_FAULT == 0 {
        crate::uvm_r620::irq_unmask_hw();
    }
    Ok(irq_mode)
}

/// Detaches the R620 replayable-fault source from `g.ev`. When the last source detaches, closes
/// `nv_rs_irq` (`disable_irq` + `synchronize_irq` + `free_irq` + `pci_free_irq_vectors` +
/// `module_put(THIS_MODULE)`). When another source (e.g. non-stall events) remains active,
/// quiesces (`synchronize_irq`) so zero `r620_top`/`r620_thread` callbacks remain in flight,
/// clears `r620_fault_wake`, and re-arms the remaining source(s). Idempotent; caller MUST NOT
/// hold `FaultService` or `FaultIntr`.
#[inline(never)]
pub(crate) fn r620_detach_fault_irq(g: &mut Ga10xGpu) {
    let e = &g.ev;
    let prev = e
        .r620_sources
        .fetch_and(!R620_SRC_REPLAYABLE_FAULT, Ordering::AcqRel);
    let remaining = prev & !R620_SRC_REPLAYABLE_FAULT;
    if remaining == 0 {
        let irq = e.irq.swap(core::ptr::null_mut(), Ordering::AcqRel);
        if !irq.is_null() {
            unsafe { nv_rs_irq_close(irq) };
        }
        e.r620_fault_wake.store(false, Ordering::Release);
        e.armed.store(false, Ordering::Release);
        e.r620_irq_mode.store(0, Ordering::Release);
    } else if prev & R620_SRC_REPLAYABLE_FAULT != 0 {
        let irq = e.irq.load(Ordering::Acquire);
        if !irq.is_null() {
            unsafe {
                let _ = nv_rs_irq_quiesce(irq);
                e.r620_fault_wake.store(false, Ordering::Release);
                let _ = nv_rs_irq_arm(irq);
            }
        }
    }
}

/// The deferred retry (rmapi_node.c's work item, under the RM API node's lock): every slot still pending on a GA10x,
/// R620 Ada, or GV100 GPU whose events are on is posted through `post_now(gpu, slots)`.
pub(crate) fn retry(mut post_now: impl FnMut(u32, u32)) {
    crate::ga10x::each_active(|g| {
        let e = &g.ev;
        if e.on.load(Ordering::Acquire) {
            let p = e.pending.swap(0, Ordering::AcqRel);
            if p != 0 {
                post_now(e.gpu.load(Ordering::Relaxed), p);
                e.posts.fetch_add(1, Ordering::Relaxed);
            }
        }
    });
    if let Some(g) = crate::gsp_client::r620_any() {
        let e = &g.ev;
        if e.on.load(Ordering::Acquire) {
            let p = e.pending.swap(0, Ordering::AcqRel);
            if p != 0 {
                post_now(e.gpu.load(Ordering::Relaxed), p);
                e.posts.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    for cell in GV100.0.iter() {
        let e = unsafe { &*cell.get() };
        if e.pci.load(Ordering::Acquire).is_null() || !e.on.load(Ordering::Acquire) {
            continue;
        }
        let p = e.pending.swap(0, Ordering::AcqRel);
        if p != 0 {
            post_now(e.gpu, p);
            e.posts.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The event slot of a subdevice non-stall notifier index (`cl2080_notification.h`), or `None`.
pub(crate) fn slot_of_notifier(index: u32) -> Option<u32> {
    match index {
        12 => Some(0),                         // GR0
        23..=32 => Some(1 + index - 23),       // CE0..9
        14..=21 => Some(11 + index - 14),      // NVDEC0..7
        38..=40 => Some(19 + index - 38),      // NVENC0..2
        183 => Some(22),                       // NVENC3
        126 => Some(23),                       // NVJPG0
        153 => Some(24),                       // OFA0
        115 => Some(25),                       // SEC2
        35 => Some(26),                        // FIFO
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
    gpu: u32,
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
    gpu: 0,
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
const MSI_REARM: u32 = 0x8_8704;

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
            if s != u32::MAX && s & 2 != 0 {
                wr(pci, 0x40_0120, 2);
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
            self.pending.fetch_or(got, Ordering::AcqRel);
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
        let left = rd(pci, 0x100) & rd(pci, 0x140);
        if left == u32::MAX {
            0
        } else {
            left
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
            post(e.gpu, &e.pending, &e.on, &e.posts, &e.busy);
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
        if r == 0 && e.mask.load(Ordering::Acquire) != 0 {
            e.unmask_hw();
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
            post(e.gpu, &e.pending, &e.on, &e.posts, &e.busy);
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
            e.gpu = gpu;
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
            e.gpu = gpu;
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
        // no device name: the PCI token may be gone with the owner's reference
        ga10x_gsp::note(
            core::ptr::null_mut(),
            b"gv100 events: entry freed, its IRQ owner closed (GPU, interrupts, posts, busy retries)\0",
            u64::from(e.gpu),
            e.irqs.load(Ordering::Relaxed),
            e.posts.load(Ordering::Relaxed),
            e.busy.load(Ordering::Relaxed),
        );
        e.owner = core::ptr::null_mut();
        e.inner = None;
        e.inner_ctx = core::ptr::null_mut();
        e.inner_woke.store(false, Ordering::Relaxed);
        e.on.store(false, Ordering::Relaxed);
        e.pending.store(0, Ordering::Relaxed);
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
