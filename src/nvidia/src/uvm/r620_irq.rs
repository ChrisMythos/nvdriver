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
    /// `uvm_r620_fault_irq=0`: adaptive polling only, no IRQ owner.
    #[default]
    PollOnly = 0,
    /// `uvm_r620_fault_irq=1` (default): direct hardware IRQ delivery active.
    IrqActive = 1,
    /// `uvm_r620_fault_irq=1` fell back to adaptive polling (attach failure, storm trip, or link/channel lost).
    FallbackPoll = 2,
    /// `uvm_r620_fault_irq=2`: read-only S7a probe only, adaptive polling active.
    ProbeOnly = 3,
}

/// Lock-free BAR0 interrupt register access + write barrier, testable without hardware.
pub trait IrqRegs {
    /// Lock-free 32-bit BAR0 read (`nv_rs_pci_read32_irq`). Returns `u32::MAX` (`0xFFFF_FFFF`) on error/removed.
    fn read32(&mut self, offset: u32) -> u32;
    /// Lock-free 32-bit BAR0 write (`nv_rs_pci_write32_irq`).
    fn write32(&mut self, offset: u32, value: u32);
    /// Write memory barrier (`wmb()` / `fence(SeqCst)`).
    fn wmb(&mut self);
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
    /// Transitioned to `FallbackPoll`; leaf masked & cleared. When `start_poll` is true, caller
    /// must drop `FaultIntr` and `FaultService`, disarm `nr_work`, and start `fault_work`.
    FallbackToPoll {
        reason: StormReason,
        start_poll: bool,
    },
}

/// Pure storm-breaker state machine preventing interrupt storms from hanging the host.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StormBreaker {
    pub empty_streak: u32,
    pub window_start_ns: u64,
    pub window_empty: u32,
    pub trips: u32,
    pub last_reason: u8,
}

impl StormBreaker {
    pub const EMPTY: Self = Self {
        empty_streak: 0,
        window_start_ns: 0,
        window_empty: 0,
        trips: 0,
        last_reason: 0,
    };

    /// Records a productive wakeup (at least one replayable or non-replayable fault serviced).
    pub fn on_productive(&mut self) {
        self.empty_streak = 0;
    }

    /// Records an unproductive wakeup that was NOT explained by a concurrent `flush_locked()`.
    /// Returns `Some(reason)` when the storm breaker trips.
    pub fn on_empty(&mut self, now_ns: u64) -> Option<StormReason> {
        self.empty_streak = self.empty_streak.saturating_add(1);
        if self.window_empty == 0 || now_ns.saturating_sub(self.window_start_ns) >= STORM_WINDOW_NS
        {
            self.window_start_ns = now_ns;
            self.window_empty = 1;
        } else {
            self.window_empty = self.window_empty.saturating_add(1);
        }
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultIrqState {
    pub mode: IrqMode,
    pub handling: bool,
    pub leaf: LeafBit,
    pub leaf_valid: bool,
    /// Active PCI IRQ transport mode (`IRQ_MODE_MSI = 2`, `IRQ_MODE_MSIX = 1`, etc.).
    pub irq_mode: u32,
    /// `cached_get` snapshotted at registration, written by `unmask_hw_step` (W3).
    pub initial_get: u32,
    /// True from top-half mask until BH completes its unmask/rearm step (boolean, idempotent).
    pub bh_masked: bool,
    /// Active `flush_locked()` pause nesting count.
    pub pause_count: u32,
    /// Monotonic counter incremented on every `flush_locked()` pause.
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

    /// Publishes leaf/initial GET under `FaultIntr` BEFORE `nv_rs_irq_prepare()` (so the
    /// synchronous `ops->mask()` callback during prepare masks the real hardware leaf).
    pub fn prepare(&mut self, leaf: LeafBit, initial_get: u32, irq_mode: u32) {
        self.mode = IrqMode::IrqActive;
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
    }

    /// Resets state to non-IRQ mode (preserving `stats` only if caller already snapshotted it).
    pub fn reset_to_poll(&mut self, mode: IrqMode) {
        self.mode = mode;
        self.handling = false;
        self.leaf_valid = false;
        self.irq_mode = 0;
        self.initial_get = 0;
        self.bh_masked = false;
        self.pause_count = 0;
        self.flush_gen = 0;
        self.irq_flush_gen = 0;
    }

    /// Two-step `MMU_FAULT_BUFFER_GET(1)` write (`uvm_turing_fault_buffer.c:105-134`):
    /// forces AD102 MMU to re-evaluate `GET != PUT` and pulse `LEAF(leaf)` bit `bit`.
    fn write_get_two_step(regs: &mut impl IrqRegs, index: u32) {
        let get = index & PTR_MASK;
        regs.write32(VF_FAULT_BUFFER_GET, get);
        regs.write32(
            VF_FAULT_BUFFER_GET,
            get | GET_GETPTR_CORRUPTED_CLEAR | GET_OVERFLOW_CLEAR,
        );
    }

    /// Masks and clears the replayable fault leaf bit (`uvm_turing_fault_buffer.c:69-85`).
    fn mask_and_clear_leaf(regs: &mut impl IrqRegs, leaf: LeafBit) {
        let mask = leaf.mask();
        regs.write32(leaf.leaf_en_clear_reg(), mask);
        regs.wmb();
        regs.write32(leaf.leaf_reg(), mask);
    }

    /// Unmasks the leaf bit, clears any stale pulse, issues `wmb()`, and executes two-step
    /// `write_get(cached_get)` (`uvm_turing_fault_buffer.c:47-67, 105-134`).
    /// CRITICAL: NEVER touches `CPU_INTR_TOP_EN_*` or `0x0008_8704` (BH-only rearm rule).
    fn unmask_and_rearm_leaf(regs: &mut impl IrqRegs, leaf: LeafBit, cached_get: u32) {
        let mask = leaf.mask();
        regs.write32(leaf.leaf_en_set_reg(), mask);
        regs.write32(leaf.leaf_reg(), mask);
        regs.wmb();
        Self::write_get_two_step(regs, cached_get);
    }

    /// Top-half-only retrigger (`intr_tu102.c:1167-1234`, `kernel_bif_gm107.c:134-149`,
    /// `unix_intr.c:509`): `TOP_EN_CLEAR` -> `wmb()` -> `TOP_EN_SET`, plus `0x0008_8704 = 0`
    /// when single `MSI` is active on AD102. NEVER called in BH.
    fn retrigger_top(regs: &mut impl IrqRegs, irq_mode: u32, top_bit: u32) {
        regs.write32(VF_CPU_INTR_TOP_EN_CLEAR, top_bit);
        regs.wmb();
        regs.write32(VF_CPU_INTR_TOP_EN_SET, top_bit);
        if irq_mode == IRQ_MODE_MSI {
            regs.write32(PCFG_XVE_CYA_2, 0);
        }
    }

    /// Disables the leaf bit only (`before_channel_destroy` / `session_end` prior to `nv_rs_irq_quiesce`).
    pub fn disable_leaf_step(&mut self, regs: &mut impl IrqRegs) {
        self.handling = false;
        if self.leaf_valid {
            Self::mask_and_clear_leaf(regs, self.leaf);
        }
    }

    /// `R620_IRQ_OPS.mask` hardware masking step (`irq_adapter.c:116, 294`).
    /// Masks & clears leaf, and when `mask_top` is true (no other subtree-1 source attached),
    /// clears `CPU_INTR_TOP_EN_CLEAR(0) = top_bit`. Caller MUST unconditionally return `0`.
    pub fn mask_hw_step(&mut self, regs: &mut impl IrqRegs, mask_top: bool) {
        self.handling = false;
        if self.leaf_valid {
            Self::mask_and_clear_leaf(regs, self.leaf);
            if mask_top {
                regs.write32(VF_CPU_INTR_TOP_EN_CLEAR, self.leaf.top_bit());
            }
        }
    }

    /// `R620_IRQ_OPS.unmask` initial arming step (`nv_rs_irq_arm`, S7 §1.5(b) & W3):
    /// `handling = true`, `LEAF_EN_SET` -> `LEAF` clear -> `wmb()` -> two-step `write_get(initial_get)`
    /// -> `TOP_EN_SET(0) = top_bit` -> (`0x0008_8704 = 0` iff `IRQ_MODE_MSI`).
    pub fn unmask_hw_step(&mut self, regs: &mut impl IrqRegs) -> bool {
        if !self.leaf_valid || self.mode != IrqMode::IrqActive {
            return false;
        }
        self.handling = true;
        if !self.bh_masked && self.pause_count == 0 {
            Self::unmask_and_rearm_leaf(regs, self.leaf, self.initial_get);
        }
        regs.write32(VF_CPU_INTR_TOP_EN_SET, self.leaf.top_bit());
        if self.irq_mode == IRQ_MODE_MSI {
            regs.write32(PCFG_XVE_CYA_2, 0);
        }
        true
    }

    /// Hardirq top-half step (`r620_irq_top`, S7 §1.5(c)): runs under `FaultIntr` ONLY.
    pub fn top_half_step(&mut self, regs: &mut impl IrqRegs) -> TopAction {
        if !self.handling || self.mode != IrqMode::IrqActive || !self.leaf_valid {
            return TopAction::None;
        }
        let leaf_val = regs.read32(self.leaf.leaf_reg());
        if leaf_val == u32::MAX {
            self.mode = IrqMode::FallbackPoll;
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
            if self.irq_mode == IRQ_MODE_MSI {
                regs.write32(PCFG_XVE_CYA_2, 0);
            }
            return TopAction::None;
        }
        Self::mask_and_clear_leaf(regs, self.leaf);
        self.bh_masked = true;
        self.irq_flush_gen = self.flush_gen;
        self.stats.irqs = self.stats.irqs.saturating_add(1);
        Self::retrigger_top(regs, self.irq_mode, self.leaf.top_bit());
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
        if !self.leaf_valid || self.mode != IrqMode::IrqActive {
            return BhOutcome::Inactive;
        }
        if channel_lost {
            Self::mask_and_clear_leaf(regs, self.leaf);
            self.handling = false;
            self.mode = IrqMode::FallbackPoll;
            self.storm.last_reason = StormReason::ChannelLost as u8;
            self.stats.fallback = true;
            return BhOutcome::FallbackToPoll {
                reason: StormReason::ChannelLost,
                start_poll: false,
            };
        }
        if !self.handling {
            return BhOutcome::Inactive;
        }
        if total_serviced > 0 {
            self.storm.on_productive();
        } else if self.flush_gen != snap_irq_flush_gen {
            self.stats.flush_raced_empty = self.stats.flush_raced_empty.saturating_add(1);
        } else {
            self.stats.empty_irqs = self.stats.empty_irqs.saturating_add(1);
            if let Some(reason) = self.storm.on_empty(now_ns) {
                Self::mask_and_clear_leaf(regs, self.leaf);
                self.handling = false;
                self.mode = IrqMode::FallbackPoll;
                self.stats.storm_trips = self.storm.trips;
                self.stats.fallback = true;
                return BhOutcome::FallbackToPoll {
                    reason,
                    start_poll: true,
                };
            }
        }
        if self.pause_count > 0 {
            return BhOutcome::Paused;
        }
        Self::unmask_and_rearm_leaf(regs, self.leaf, cached_get);
        BhOutcome::Rearmed
    }

    /// `flush_locked()` pause step (S7 §1.5(e) & W5): runs under `FaultService` -> `FaultIntr`.
    pub fn pause_step(&mut self, regs: &mut impl IrqRegs) {
        if !self.bh_masked
            && self.pause_count == 0
            && self.handling
            && self.mode == IrqMode::IrqActive
            && self.leaf_valid
        {
            Self::mask_and_clear_leaf(regs, self.leaf);
        }
        self.pause_count = self.pause_count.saturating_add(1);
        self.flush_gen = self.flush_gen.wrapping_add(1);
    }

    /// `flush_locked()` resume step (S7 §1.5(e) & W5): runs under `FaultService` -> `FaultIntr`.
    /// Unmasks + two-step `write_get(cached_get)` iff `!bh_masked && pause_count == 0 && handling && IrqActive`.
    /// NEVER calls `retrigger_top`.
    pub fn resume_step(&mut self, regs: &mut impl IrqRegs, cached_get: u32) {
        self.pause_count = self.pause_count.saturating_sub(1);
        if !self.bh_masked
            && self.pause_count == 0
            && self.handling
            && self.mode == IrqMode::IrqActive
            && self.leaf_valid
        {
            Self::unmask_and_rearm_leaf(regs, self.leaf, cached_get);
        }
    }
}
