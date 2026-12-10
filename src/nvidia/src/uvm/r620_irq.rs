//! Managed Plan S7: R620 hardware fault-buffer interrupt delivery (`uvm_r620_fault_irq=1`), as pure
//! `#![forbid(unsafe_code)]` state machine and register-operation planner.
//!
//! Stock references (`open-gpu-kernel-modules 620.73.04`):
//! - `uvm_turing_fault_buffer.c:47-134`: replayable fault enable (`LEAF_EN_SET` -> `LEAF` clear ->
//!   `wmb()` -> two-step `write_get`), disable (`LEAF_EN_CLEAR` -> `wmb()` -> `LEAF` clear), two-step
//!   `GET` write (`idx`, then `idx | GETPTR_CORRUPTED_CLEAR | OVERFLOW_CLEAR`) forcing HW pulse
//!   re-evaluation when `PUT != GET`.
//! - `uvm_gpu_isr.c:86-119, 218-280, 459-525, 732-815`: top-half mask+clear, bottom-half service and
//!   unlock/rearm (NO top-level retrigger in BH!), and `isr_lock`/`isr_unlock` coordination around
//!   `flush_locked()`.
//! - `unix_intr.c:504-510`, `kernel_bif.c:876-904`, `kernel_bif_gm107.c:134-149`, `intr_tu102.c:1167-1234`:
//!   top-half-only rearm (`TOP_EN_CLEAR` -> `wmb()` -> `TOP_EN_SET`, plus `NV_PCFG + NV_XVE_CYA_2`
//!   `0x0008_8704 = 0` in single-MSI mode on TU102..AD107 where
//!   `PDB_PROP_KBIF_USE_CONFIG_SPACE_TO_REARM_MSI == NV_TRUE`).
//! - `gmcapi_table.h:286-293` & `rpc_global_enums.h:261`: non-replayable fault notification from
//!   GSP-RM via GMCAPI `MMU_FAULT_QUEUED` (`0x40001`, logged as `0x80040001`) or legacy RPC `0x1005`.
//! - `0x2080170c` (`MC_CHANGE_REPLAYABLE_FAULT_OWNERSHIP`) is 100% CPU-RM-local (`flags = 0x4u`, no
//!   `ROUTE_TO_PHYSICAL`) and is NEVER sent to GSP-RM.
#![forbid(unsafe_code)]

use super::r620_faults::{
    LeafBit, PCFG_XVE_CYA_2, VF_CPU_INTR_TOP_EN_CLEAR, VF_CPU_INTR_TOP_EN_SET, VF_FAULT_BUFFER_GET,
};
use super::replayable_faults::{GET_GETPTR_CORRUPTED_CLEAR, GET_OVERFLOW_CLEAR, PTR_MASK};
use crate::gpu::gsp_gmc::StatusRecord;
use crate::gpu::gsp_rpc::event;

/// PCI IRQ mode values matching `kernel-open/nvidia/irq_adapter.h` (`NV_RS_IRQ_*`).
pub const IRQ_MODE_MSIX: u32 = 1;
pub const IRQ_MODE_MSI: u32 = 2;
pub const IRQ_MODE_INTX: u32 = 4;

/// Maximum consecutive `service_pass` iterations inside a single BH wakeup before unmasking and
/// yielding `FaultService` so `flush_locked()` / teardown never starve (S7 W4).
pub const MAX_BH_LOOPS: u32 = 4;

/// Storm-breaker threshold: consecutive unproductive IRQ wakeups (with `flush_gen == irq_flush_gen`).
pub const CONSECUTIVE_EMPTY_IRQS: u32 = 64;

/// Storm-breaker threshold: unproductive IRQ wakeups within a single [`STORM_WINDOW_NS`] window.
pub const EMPTY_IRQS_PER_100MS: u32 = 4096;

/// Storm-breaker sliding window length: 100 ms.
pub const STORM_WINDOW_NS: u64 = 100_000_000;

/// GMCAPI `MMU_FAULT_QUEUED` (`GMCAPI_ID(MEMORY_MGMT, 0x0001)`, `gmcapi_table.h:287-288`).
pub const GMCAPI_MMU_FAULT_QUEUED: u32 = 0x0004_0001;

/// Legacy vGPU RPC event `NV_VGPU_MSG_EVENT_MMU_FAULT_QUEUED` (`rpc_global_enums.h:261`).
pub const RPC_EVENT_MMU_FAULT_QUEUED: u32 = event::MMU_FAULT_QUEUED;

/// Normalizes the `uvm_r620_fault_irq` module parameter:
/// - `0` (default): adaptive delayed-work polling (`PollOnly`).
/// - `1`: hardware IRQ delivery (`IrqActive`, with automatic fallback to adaptive polling).
/// - `2`: read-only S7a diagnostic probe (`ProbeOnly`, zero BAR0 writes, polling active).
///
/// Any other value fails safe to `0`.
pub const fn fault_irq_param(param: u32) -> u32 {
    if param <= 2 {
        param
    } else {
        0
    }
}

/// Whether an unsolicited GSP status-queue event classified by
/// [`crate::gpu::gsp_gmc::classify_status_record`] signals a newly queued non-replayable MMU fault
/// packet in the client shadow buffer (`GMCAPI MMU_FAULT_QUEUED` `0x40001` or legacy
/// `NV_VGPU_MSG_EVENT_MMU_FAULT_QUEUED` `0x1005`).
pub const fn is_nr_fault_event(record: &StatusRecord) -> bool {
    match *record {
        StatusRecord::GmcEvent { command, .. } => command == GMCAPI_MMU_FAULT_QUEUED,
        StatusRecord::RpcEvent { function, .. } => function == RPC_EVENT_MMU_FAULT_QUEUED,
        StatusRecord::Awaited | StatusRecord::OversizedGmcEvent { .. } | StatusRecord::Ignored => {
            false
        }
    }
}

/// Operating mode of the R620 fault-delivery interrupt state machine.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IrqMode {
    /// `uvm_r620_fault_irq=0` (default): adaptive polling only, no IRQ owner.
    #[default]
    PollOnly = 0,
    /// `uvm_r620_fault_irq=1`: direct hardware IRQ delivery active.
    IrqActive = 1,
    /// `uvm_r620_fault_irq=1` fell back to adaptive polling (attach failure, storm trip, or link/channel lost).
    FallbackPoll = 2,
    /// `uvm_r620_fault_irq=2`: read-only S7a probe only, adaptive polling active.
    ProbeOnly = 3,
}

impl IrqMode {
    /// Legal lifecycle mode transitions.
    pub const fn can_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (
                Self::PollOnly,
                Self::PollOnly | Self::IrqActive | Self::FallbackPoll | Self::ProbeOnly
            ) | (Self::IrqActive, Self::PollOnly | Self::FallbackPoll)
                | (
                    Self::FallbackPoll,
                    Self::PollOnly | Self::IrqActive | Self::FallbackPoll
                )
                | (Self::ProbeOnly, Self::PollOnly | Self::ProbeOnly)
        )
    }

    /// Whether this mode represents a non-IRQ polling/probe state (valid target for `reset_to_poll`).
    pub const fn is_poll_mode(self) -> bool {
        !matches!(self, Self::IrqActive)
    }
}

/// Lock-free BAR0 interrupt register access + write barrier, testable without hardware.
pub trait IrqRegs {
    /// Lock-free 32-bit BAR0 read (`nv_rs_pci_read32_irq`). Returns `u32::MAX` (`0xFFFF_FFFF`) on error/removed.
    fn read32(&mut self, offset: u32) -> u32;
    /// Lock-free 32-bit BAR0 write (`nv_rs_pci_write32_irq`). Returns `true` when issued, `false` if rejected/failed.
    fn write32(&mut self, offset: u32, value: u32) -> bool;
    /// Write memory barrier (`wmb()` / `fence(SeqCst)`).
    fn wmb(&mut self);
}

/// Result of [`FaultIrqState::unmask_hw_step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmResult {
    /// All required leaf/GET/top/MSI register writes succeeded and `handling` is now `true`.
    Armed,
    /// Handler is already armed (`handling() == true`); no MMIO writes were issued.
    AlreadyArmed,
    /// State machine was not prepared in [`IrqMode::IrqActive`] with a valid leaf.
    Inactive,
    /// A BAR0 register write failed; `handling` remains `false`. If the leaf was already enabled before the failure,
    /// a best-effort mask+clear rollback was attempted and `rollback_ok` reports whether those rollback writes succeeded.
    Failed { rollback_ok: bool },
}

/// Top-half ISR decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopAction {
    /// Interrupt bit was not set or handler inactive (`NV_RS_IRQ_NONE`).
    None,
    /// Leaf bit was pending, masked+cleared, and top-level retriggered (`NV_RS_IRQ_WAKE_THREAD`).
    WakeThread,
    /// `CPU_INTR_LEAF` read returned `0xFFFF_FFFF` (PCIe link/GPU lost); handler disarmed (`NV_RS_IRQ_NONE`).
    LinkLost,
    /// A required top-half register write (XVE MSI latch clear, leaf mask+clear, or top-level retrigger) failed.
    /// Handler has disarmed into [`IrqMode::FallbackPoll`]; caller must initiate polling/recovery, and when
    /// `wake_thread` is `true` a pending fault leaf was observed so the bottom half should still drain/fallback.
    WriteFailed { wake_thread: bool },
}

/// Why the IRQ state machine exited `IrqActive` into `FallbackPoll`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StormReason {
    /// 64 consecutive empty wakeups without concurrent `flush_locked()`.
    ConsecutiveEmpty = 1,
    /// 4096 empty wakeups within 100 ms.
    RateWindow = 2,
    /// `CPU_INTR_LEAF` read `0xFFFF_FFFF` (PCIe link lost).
    LinkLost = 3,
    /// UVM kernel channel stopped taking pushes (`f.lost == true`).
    ChannelLost = 4,
}

/// Bottom-half unmask/rearm step result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BhOutcome {
    /// Leaf unmasked and two-step `write_get` issued (NO `retrigger_top` in BH).
    Rearmed,
    /// Leaf left masked because `pause_count > 0` (`flush_locked()` active).
    Paused,
    /// Handler is no longer active / tearing down; leaf left masked.
    Inactive,
    /// Transitioned to `FallbackPoll`; leaf mask+clear attempted (`leaf_masked` reports whether it succeeded —
    /// `false` means the hardware source may still be enabled and caller must independently establish hardware
    /// quiescence before retiring the IRQ owner). When `start_poll` is true, caller must drop `FaultIntr` and
    /// `FaultService`, disarm `nr_work`, and start `fault_work`.
    FallbackToPoll {
        reason: StormReason,
        start_poll: bool,
        leaf_masked: bool,
    },
}

/// Duration of each rolling sub-bucket (10 ms).
const STORM_BUCKET_NS: u64 = STORM_WINDOW_NS / 10;
/// Number of 10 ms sub-buckets retained in the rolling ring: 11 buckets (`cur - 10 ..= cur`) ensure
/// bucket `cur - 10` (which can still hold timestamps `>= now_ns - 100 ms` when `now_ns` is early in
/// bucket `cur`) is NEVER overwritten before every timestamp inside it is strictly older than 100 ms.
const STORM_SUBBUCKETS: usize = 11;

/// Pure storm-breaker state machine preventing interrupt storms from hanging the host.
///
/// Tracks consecutive unexplained empty wakeups (`CONSECUTIVE_EMPTY_IRQS`) and a bounded
/// 11-sub-bucket (`10 ms` per bucket, recording per-bucket max timestamp `bucket_max_ns`) rolling
/// count (`EMPTY_IRQS_PER_100MS`) so bursts straddling any 100 ms boundary — including when the
/// oldest retained bucket overlaps `now_ns - 100 ms` — are never prematurely dropped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StormBreaker {
    pub empty_streak: u32,
    pub window_start_ns: u64,
    pub window_empty: u32,
    bucket_idx: u64,
    bucket_init: bool,
    buckets: [u32; STORM_SUBBUCKETS],
    bucket_max_ns: [u64; STORM_SUBBUCKETS],
    pub trips: u32,
    pub last_reason: u8,
}

impl StormBreaker {
    pub const EMPTY: Self = Self {
        empty_streak: 0,
        window_start_ns: 0,
        window_empty: 0,
        bucket_idx: 0,
        bucket_init: false,
        buckets: [0; STORM_SUBBUCKETS],
        bucket_max_ns: [0; STORM_SUBBUCKETS],
        trips: 0,
        last_reason: 0,
    };

    /// Records a productive wakeup (at least one replayable or non-replayable fault serviced).
    pub fn on_productive(&mut self) {
        self.empty_streak = 0;
    }

    fn clear_buckets(&mut self) {
        let mut i = 0usize;
        while i < STORM_SUBBUCKETS {
            self.buckets[i] = 0;
            self.bucket_max_ns[i] = 0;
            i += 1;
        }
    }

    fn advance_rolling(&mut self, now_ns: u64) {
        let cur = now_ns / STORM_BUCKET_NS;
        if !self.bucket_init {
            self.bucket_init = true;
            self.bucket_idx = cur;
            self.window_start_ns = now_ns;
            self.clear_buckets();
            let slot = (cur % STORM_SUBBUCKETS as u64) as usize;
            self.buckets[slot] = 1;
            self.bucket_max_ns[slot] = now_ns;
            self.window_empty = 1;
            return;
        }
        if cur > self.bucket_idx {
            let step = cur - self.bucket_idx;
            if step >= STORM_SUBBUCKETS as u64 {
                self.clear_buckets();
                self.window_start_ns = now_ns;
            } else {
                let shift = step as usize;
                let mut k = 1usize;
                while k <= shift {
                    let slot = ((self.bucket_idx + k as u64) % STORM_SUBBUCKETS as u64) as usize;
                    self.buckets[slot] = 0;
                    self.bucket_max_ns[slot] = 0;
                    k += 1;
                }
            }
            self.bucket_idx = cur;
        }
        let slot = (self.bucket_idx % STORM_SUBBUCKETS as u64) as usize;
        self.buckets[slot] = self.buckets[slot].saturating_add(1);
        if now_ns > self.bucket_max_ns[slot] {
            self.bucket_max_ns[slot] = now_ns;
        }
        let cutoff = now_ns.saturating_sub(STORM_WINDOW_NS);
        let mut total = 0u32;
        let mut i = 0usize;
        while i < STORM_SUBBUCKETS {
            if self.buckets[i] > 0 && self.bucket_max_ns[i] >= cutoff {
                total = total.saturating_add(self.buckets[i]);
            }
            i += 1;
        }
        self.window_empty = total;
    }

    /// Records an unproductive wakeup that was NOT explained by a concurrent `flush_locked()`.
    /// Returns `Some(reason)` when the storm breaker trips.
    pub fn on_empty(&mut self, now_ns: u64) -> Option<StormReason> {
        self.empty_streak = self.empty_streak.saturating_add(1);
        self.advance_rolling(now_ns);
        if self.empty_streak >= CONSECUTIVE_EMPTY_IRQS {
            self.trips = self.trips.saturating_add(1);
            self.last_reason = StormReason::ConsecutiveEmpty as u8;
            return Some(StormReason::ConsecutiveEmpty);
        }
        if self.window_empty >= EMPTY_IRQS_PER_100MS {
            self.trips = self.trips.saturating_add(1);
            self.last_reason = StormReason::RateWindow as u8;
            return Some(StormReason::RateWindow);
        }
        None
    }
}

/// Per-registration interrupt statistics, formatted into 4 `u64` words for `note_irq()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IrqStats {
    pub irqs: u64,
    pub empty_irqs: u64,
    pub flush_raced_empty: u64,
    pub bh_runs: u64,
    pub bh_loops: u64,
    pub nr_kicks: u64,
    pub storm_trips: u32,
    pub fallback: bool,
}

impl IrqStats {
    pub const EMPTY: Self = Self {
        irqs: 0,
        empty_irqs: 0,
        flush_raced_empty: 0,
        bh_runs: 0,
        bh_loops: 0,
        nr_kicks: 0,
        storm_trips: 0,
        fallback: false,
    };

    /// Four `u64` words for `ga10x_gsp::note`:
    /// - `[0]`: `irqs`
    /// - `[1]`: `empty_irqs | (flush_raced_empty << 32)`
    /// - `[2]`: `bh_runs | (bh_loops << 32)`
    /// - `[3]`: `(storm_trips & 0xffff) | ((fallback as u64) << 16) | (nr_kicks << 32)`
    pub const fn summary(&self) -> [u64; 4] {
        [
            self.irqs,
            (self.empty_irqs & 0xffff_ffff) | (self.flush_raced_empty << 32),
            (self.bh_runs & 0xffff_ffff) | (self.bh_loops << 32),
            (self.storm_trips as u64 & 0xffff)
                | ((self.fallback as u64) << 16)
                | (self.nr_kicks << 32),
        ]
    }
}

/// Complete state protected by `FaultIntr` (`nv_rs_uvm_r620_intr_lock`, rank 11 leaf raw spinlock).
///
/// Lifecycle fields (`mode`, `handling`, `leaf`, `leaf_valid`) are private so callers always advance state through
/// checked transition methods (`prepare`, `reset_to_poll`, `mask_hw_step`, `unmask_hw_step`, `disable_leaf_step`,
/// `top_half_step`, `bh_unmask_rearm_step`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultIrqState {
    mode: IrqMode,
    handling: bool,
    leaf: LeafBit,
    leaf_valid: bool,
    /// Active PCI IRQ transport mode (`IRQ_MODE_MSI = 2`, `IRQ_MODE_MSIX = 1`, etc.).
    pub irq_mode: u32,
    /// `cached_get` snapshotted at registration, written by `unmask_hw_step` (W3).
    pub initial_get: u32,
    /// True from top-half mask until BH completes its unmask/rearm step (boolean, idempotent).
    pub bh_masked: bool,
    /// Active `flush_locked()` pause nesting count.
    pub pause_count: u32,
    /// Monotonic counter incremented on every `flush_locked()` pause and resume.
    pub flush_gen: u64,
    /// `flush_gen` snapshotted in top-half; compared in BH to avoid false storm trips (W5).
    pub irq_flush_gen: u64,
    pub storm: StormBreaker,
    pub stats: IrqStats,
}

impl FaultIrqState {
    pub const EMPTY: Self = Self {
        mode: IrqMode::PollOnly,
        handling: false,
        leaf: LeafBit {
            vector: 0,
            leaf: 0,
            bit: 0,
        },
        leaf_valid: false,
        irq_mode: 0,
        initial_get: 0,
        bh_masked: false,
        pause_count: 0,
        flush_gen: 0,
        irq_flush_gen: 0,
        storm: StormBreaker::EMPTY,
        stats: IrqStats::EMPTY,
    };

    pub const fn mode(&self) -> IrqMode {
        self.mode
    }

    pub const fn handling(&self) -> bool {
        self.handling
    }

    pub const fn leaf(&self) -> Option<LeafBit> {
        if self.leaf_valid {
            Some(self.leaf)
        } else {
            None
        }
    }

    pub const fn leaf_valid(&self) -> bool {
        self.leaf_valid
    }

    fn transition_mode(&mut self, next: IrqMode) -> bool {
        if !self.mode.can_transition_to(next) {
            return false;
        }
        self.mode = next;
        true
    }

    /// Publishes leaf/initial GET under `FaultIntr` BEFORE `nv_rs_irq_prepare()` (so the
    /// synchronous `ops->mask()` callback during prepare masks the real hardware leaf).
    /// Returns `false` without mutating state if the current mode cannot legally transition to
    /// [`IrqMode::IrqActive`] (for example while already `IrqActive` or in `ProbeOnly`).
    pub fn prepare(&mut self, leaf: LeafBit, initial_get: u32, irq_mode: u32) -> bool {
        if !self.transition_mode(IrqMode::IrqActive) {
            return false;
        }
        self.handling = false;
        self.leaf = leaf;
        self.leaf_valid = true;
        self.irq_mode = irq_mode;
        self.initial_get = initial_get & PTR_MASK;
        self.bh_masked = false;
        self.pause_count = 0;
        self.flush_gen = 0;
        self.irq_flush_gen = 0;
        self.storm = StormBreaker::EMPTY;
        self.stats = IrqStats::EMPTY;
        true
    }

    /// Resets state to a non-IRQ polling/probe mode (`PollOnly`, `FallbackPoll`, or `ProbeOnly`).
    /// Rejects `IrqMode::IrqActive` (returning `false` without mutating state); use [`Self::prepare`] to enter
    /// `IrqActive` with a valid leaf.
    pub fn reset_to_poll(&mut self, mode: IrqMode) -> bool {
        if !mode.is_poll_mode() || !self.transition_mode(mode) {
            return false;
        }
        self.handling = false;
        self.leaf_valid = false;
        self.irq_mode = 0;
        self.initial_get = 0;
        self.bh_masked = false;
        self.pause_count = 0;
        self.flush_gen = 0;
        self.irq_flush_gen = 0;
        true
    }

    /// Two-step `MMU_FAULT_BUFFER_GET(1)` write (`uvm_turing_fault_buffer.c:105-134`):
    /// forces AD102 MMU to re-evaluate `GET != PUT` and pulse `LEAF(leaf)` bit `bit`.
    fn write_get_two_step(regs: &mut impl IrqRegs, index: u32) -> bool {
        let get = index & PTR_MASK;
        if !regs.write32(VF_FAULT_BUFFER_GET, get) {
            return false;
        }
        regs.write32(
            VF_FAULT_BUFFER_GET,
            get | GET_GETPTR_CORRUPTED_CLEAR | GET_OVERFLOW_CLEAR,
        )
    }

    /// Masks and clears the replayable fault leaf bit (`uvm_turing_fault_buffer.c:69-85`).
    fn mask_and_clear_leaf(regs: &mut impl IrqRegs, leaf: LeafBit) -> bool {
        let mask = leaf.mask();
        let w1 = regs.write32(leaf.leaf_en_clear_reg(), mask);
        regs.wmb();
        let w2 = regs.write32(leaf.leaf_reg(), mask);
        w1 && w2
    }

    /// Unmasks the leaf bit, clears any stale pulse, issues `wmb()`, and executes two-step
    /// `write_get(cached_get)` (`uvm_turing_fault_buffer.c:47-67, 105-134`).
    /// CRITICAL: NEVER touches `CPU_INTR_TOP_EN_*` or `0x0008_8704` (BH-only rearm rule).
    /// Returns `(ok, leaf_enabled)` so callers know whether rollback masking is needed on failure.
    fn unmask_and_rearm_leaf(
        regs: &mut impl IrqRegs,
        leaf: LeafBit,
        cached_get: u32,
    ) -> (bool, bool) {
        let mask = leaf.mask();
        if !regs.write32(leaf.leaf_en_set_reg(), mask) {
            return (false, false);
        }
        if !regs.write32(leaf.leaf_reg(), mask) {
            return (false, true);
        }
        regs.wmb();
        (Self::write_get_two_step(regs, cached_get), true)
    }

    /// Top-half-only retrigger (`intr_tu102.c:1167-1234`, `kernel_bif_gm107.c:134-149`,
    /// `unix_intr.c:509`): `TOP_EN_CLEAR` -> `wmb()` -> `TOP_EN_SET`, plus `0x0008_8704 = 0`
    /// when single `MSI` is active on AD102. NEVER called in BH.
    fn retrigger_top(regs: &mut impl IrqRegs, irq_mode: u32, top_bit: u32) -> bool {
        let w1 = regs.write32(VF_CPU_INTR_TOP_EN_CLEAR, top_bit);
        regs.wmb();
        let w2 = regs.write32(VF_CPU_INTR_TOP_EN_SET, top_bit);
        let w3 = if irq_mode == IRQ_MODE_MSI {
            regs.write32(PCFG_XVE_CYA_2, 0)
        } else {
            true
        };
        w1 && w2 && w3
    }

    /// Disables the leaf bit only (`before_channel_destroy` / `session_end` prior to `nv_rs_irq_quiesce`).
    pub fn disable_leaf_step(&mut self, regs: &mut impl IrqRegs) -> bool {
        self.handling = false;
        if self.leaf_valid {
            Self::mask_and_clear_leaf(regs, self.leaf)
        } else {
            true
        }
    }

    /// `R620_IRQ_OPS.mask` hardware masking step (`irq_adapter.c:116, 294`).
    /// Masks & clears leaf, and when `mask_top` is true (no other subtree-1 source attached),
    /// clears `CPU_INTR_TOP_EN_CLEAR(0) = top_bit`. Caller MUST unconditionally return `0`.
    pub fn mask_hw_step(&mut self, regs: &mut impl IrqRegs, mask_top: bool) -> bool {
        self.handling = false;
        if self.leaf_valid {
            let leaf_ok = Self::mask_and_clear_leaf(regs, self.leaf);
            let top_ok = if mask_top {
                regs.write32(VF_CPU_INTR_TOP_EN_CLEAR, self.leaf.top_bit())
            } else {
                true
            };
            leaf_ok && top_ok
        } else {
            true
        }
    }

    /// `R620_IRQ_OPS.unmask` initial arming step (`nv_rs_irq_arm`, S7 §1.5(b) & W3):
    /// `LEAF_EN_SET` -> `LEAF` clear -> `wmb()` -> two-step `write_get(initial_get)` ->
    /// `TOP_EN_SET(0) = top_bit` -> (`0x0008_8704 = 0` iff `IRQ_MODE_MSI`), setting `handling = true`
    /// only after every required register write succeeds. If a later write fails after enabling the leaf,
    /// attempts to mask and clear the leaf and reports whether that rollback succeeded.
    pub fn unmask_hw_step(&mut self, regs: &mut impl IrqRegs) -> ArmResult {
        if !self.leaf_valid || self.mode != IrqMode::IrqActive {
            return ArmResult::Inactive;
        }
        if self.handling {
            return ArmResult::AlreadyArmed;
        }
        let mut leaf_enabled = false;
        if !self.bh_masked && self.pause_count == 0 {
            let (ok, enabled) = Self::unmask_and_rearm_leaf(regs, self.leaf, self.initial_get);
            leaf_enabled = enabled;
            if !ok {
                let rollback_ok = if leaf_enabled {
                    Self::mask_and_clear_leaf(regs, self.leaf)
                } else {
                    true
                };
                return ArmResult::Failed { rollback_ok };
            }
        }
        if !regs.write32(VF_CPU_INTR_TOP_EN_SET, self.leaf.top_bit()) {
            let rollback_ok = if leaf_enabled {
                Self::mask_and_clear_leaf(regs, self.leaf)
            } else {
                true
            };
            return ArmResult::Failed { rollback_ok };
        }
        if self.irq_mode == IRQ_MODE_MSI && !regs.write32(PCFG_XVE_CYA_2, 0) {
            let rollback_ok = if leaf_enabled {
                Self::mask_and_clear_leaf(regs, self.leaf)
            } else {
                true
            };
            return ArmResult::Failed { rollback_ok };
        }
        self.handling = true;
        ArmResult::Armed
    }

    /// Hardirq top-half step (`r620_irq_top`, S7 §1.5(c)): runs under `FaultIntr` ONLY.
    pub fn top_half_step(&mut self, regs: &mut impl IrqRegs) -> TopAction {
        if !self.handling || self.mode != IrqMode::IrqActive || !self.leaf_valid {
            return TopAction::None;
        }
        let leaf_val = regs.read32(self.leaf.leaf_reg());
        if leaf_val == u32::MAX {
            let _ = self.transition_mode(IrqMode::FallbackPoll);
            self.handling = false;
            self.storm.trips = self.storm.trips.saturating_add(1);
            self.storm.last_reason = StormReason::LinkLost as u8;
            self.stats.storm_trips = self.storm.trips;
            self.stats.fallback = true;
            return TopAction::LinkLost;
        }
        if (leaf_val & self.leaf.mask()) == 0 {
            // Stock `unix_intr.c:509` -> `kbifCheckAndRearmMSI` (`kernel_bif.c:890-892`):
            // on AD102 single-MSI, XVE latches MSI on TLP transmit; if `flush_locked()` cleared
            // the leaf while an MSI was already in flight, returning without `PCFG_XVE_CYA_2 = 0`
            // would leave XVE permanently latched and block all subsequent fault MSIs.
            if self.irq_mode == IRQ_MODE_MSI && !regs.write32(PCFG_XVE_CYA_2, 0) {
                let _ = self.transition_mode(IrqMode::FallbackPoll);
                self.handling = false;
                self.storm.trips = self.storm.trips.saturating_add(1);
                self.storm.last_reason = StormReason::LinkLost as u8;
                self.stats.storm_trips = self.storm.trips;
                self.stats.fallback = true;
                return TopAction::WriteFailed { wake_thread: false };
            }
            return TopAction::None;
        }
        let mask_ok = Self::mask_and_clear_leaf(regs, self.leaf);
        self.bh_masked = true;
        self.irq_flush_gen = self.flush_gen;
        self.stats.irqs = self.stats.irqs.saturating_add(1);
        let retrigger_ok = Self::retrigger_top(regs, self.irq_mode, self.leaf.top_bit());
        if !mask_ok || !retrigger_ok {
            let _ = self.transition_mode(IrqMode::FallbackPoll);
            self.handling = false;
            self.storm.trips = self.storm.trips.saturating_add(1);
            self.storm.last_reason = StormReason::LinkLost as u8;
            self.stats.storm_trips = self.storm.trips;
            self.stats.fallback = true;
            return TopAction::WriteFailed { wake_thread: true };
        }
        TopAction::WakeThread
    }

    /// Threaded bottom-half unmask & pulse rearm step (`r620_irq_thread`, S7 §1.5(d) & §3.5):
    /// runs under `FaultService` -> `FaultIntr`. NEVER calls `retrigger_top`.
    pub fn bh_unmask_rearm_step(
        &mut self,
        regs: &mut impl IrqRegs,
        snap_irq_flush_gen: u64,
        total_serviced: u32,
        channel_lost: bool,
        now_ns: u64,
        cached_get: u32,
    ) -> BhOutcome {
        self.bh_masked = false;
        self.stats.bh_runs = self.stats.bh_runs.saturating_add(1);
        if !self.leaf_valid || self.mode != IrqMode::IrqActive || !self.handling {
            return BhOutcome::Inactive;
        }
        if channel_lost {
            let leaf_masked = Self::mask_and_clear_leaf(regs, self.leaf);
            self.handling = false;
            let _ = self.transition_mode(IrqMode::FallbackPoll);
            self.storm.last_reason = StormReason::ChannelLost as u8;
            self.stats.fallback = true;
            return BhOutcome::FallbackToPoll {
                reason: StormReason::ChannelLost,
                start_poll: false,
                leaf_masked,
            };
        }
        if total_serviced > 0 {
            self.storm.on_productive();
        } else if self.flush_gen != snap_irq_flush_gen || self.pause_count > 0 {
            self.stats.flush_raced_empty = self.stats.flush_raced_empty.saturating_add(1);
        } else {
            self.stats.empty_irqs = self.stats.empty_irqs.saturating_add(1);
            if let Some(reason) = self.storm.on_empty(now_ns) {
                let leaf_masked = Self::mask_and_clear_leaf(regs, self.leaf);
                self.handling = false;
                let _ = self.transition_mode(IrqMode::FallbackPoll);
                self.stats.storm_trips = self.storm.trips;
                self.stats.fallback = true;
                return BhOutcome::FallbackToPoll {
                    reason,
                    start_poll: true,
                    leaf_masked,
                };
            }
        }
        if self.pause_count > 0 {
            return BhOutcome::Paused;
        }
        let (ok, enabled) = Self::unmask_and_rearm_leaf(regs, self.leaf, cached_get);
        if !ok {
            let leaf_masked = if enabled {
                Self::mask_and_clear_leaf(regs, self.leaf)
            } else {
                true
            };
            self.handling = false;
            let _ = self.transition_mode(IrqMode::FallbackPoll);
            self.storm.trips = self.storm.trips.saturating_add(1);
            self.storm.last_reason = StormReason::LinkLost as u8;
            self.stats.storm_trips = self.storm.trips;
            self.stats.fallback = true;
            return BhOutcome::FallbackToPoll {
                reason: StormReason::LinkLost,
                start_poll: true,
                leaf_masked,
            };
        }
        BhOutcome::Rearmed
    }

    /// `flush_locked()` pause step (S7 §1.5(e) & W5): runs under `FaultService` -> `FaultIntr`.
    /// Commits `pause_count` and `flush_gen` only after the first required mask+clear succeeds; if the
    /// mask write fails, returns `false` without recording a pause so a retry re-attempts masking.
    pub fn pause_step(&mut self, regs: &mut impl IrqRegs) -> bool {
        if !self.bh_masked
            && self.pause_count == 0
            && self.handling
            && self.mode == IrqMode::IrqActive
            && self.leaf_valid
            && !Self::mask_and_clear_leaf(regs, self.leaf)
        {
            return false;
        }
        self.pause_count = self.pause_count.saturating_add(1);
        self.flush_gen = self.flush_gen.wrapping_add(1);
        true
    }

    /// `flush_locked()` resume step (S7 §1.5(e) & W5): runs under `FaultService` -> `FaultIntr`.
    /// Increments `flush_gen` while unwinding an active pause (so a top-half that ran during the pause is still
    /// classified as `flush_raced_empty`), and unmasks + two-step `write_get(cached_get)` iff
    /// `!bh_masked && pause_count == 0 && handling && IrqActive`. NEVER calls `retrigger_top`.
    pub fn resume_step(&mut self, regs: &mut impl IrqRegs, cached_get: u32) -> bool {
        if self.pause_count > 0 {
            self.pause_count -= 1;
            self.flush_gen = self.flush_gen.wrapping_add(1);
        }
        if !self.bh_masked
            && self.pause_count == 0
            && self.handling
            && self.mode == IrqMode::IrqActive
            && self.leaf_valid
        {
            let (ok, enabled) = Self::unmask_and_rearm_leaf(regs, self.leaf, cached_get);
            if !ok && enabled {
                let _ = Self::mask_and_clear_leaf(regs, self.leaf);
            }
            return ok;
        }
        true
    }
}
