//! Proprietary580 selected GV100 PF time programming and StateInitLocked.
//! Static timer vtable+168=059663; selected HAL+190=059661. The latter is
//! not the empty public-source counterpart. StateLoad/event restoration is a
//! separate required operation and is not implemented by this module.
use super::{super::registers::RegisterIo, ExecutedStatus};
use core::sync::atomic::{AtomicU32, Ordering};
use nv_rs_abi::NvStatus;

pub const CONTROL: u32 = 0x9430;
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemTime {
    pub seconds: u32,
    pub microseconds: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Diagnostic {
    ControlMessage4e,
    ControlMessage50,
    Assertion50,
}
pub trait Io: RegisterIo {
    /// Actual os_get_system_time: wall-clock seconds/useconds, each u32.
    fn system_time(&mut self) -> Result<SystemTime, NvStatus>;
    fn diagnostic(&mut self, diagnostic: Diagnostic) -> Result<(), NvStatus>;
}
/// Live fields of the same locked GPU/timer owner, not PCI-derived defaults.
pub struct Selection {
    pub gpu_90b: bool,
    pub timer_24e: bool,
    pub gpu_998: bool,
    pub gpu_69e4: u32,
    pub gpu_e01: bool,
}
pub struct InitState {
    busy_2518: AtomicU32,
    unavailable: Option<NvStatus>,
}
impl InitState {
    /// Seed from the actual owned timer. The original zeroed constructor has
    /// busy=0; this does not construct its lock, events, methods or GPU state.
    pub const fn from_owner(busy_2518: u32) -> Self {
        Self {
            busy_2518: AtomicU32::new(busy_2518),
            unavailable: None,
        }
    }
    pub fn busy(&self) -> u32 {
        self.busy_2518.load(Ordering::SeqCst)
    }
    pub fn unavailable(&self) -> Option<NvStatus> {
        self.unavailable
    }
}
/// 059661: check control, take wall-clock sample, then write HI before LO.
/// Inner NVstatus is an executed helper result; outer errors mean unavailable
/// primitives/diagnostics and must never be normalized to executed success.
pub fn program_time<I: Io>(io: &mut I) -> Result<ExecutedStatus, NvStatus> {
    if io.read32(CONTROL)? & 0x10 == 0 {
        io.diagnostic(Diagnostic::ControlMessage4e)?;
        io.diagnostic(Diagnostic::ControlMessage50)?;
        io.diagnostic(Diagnostic::Assertion50)?;
        return Ok(ExecutedStatus::completed(NvStatus(0x6b)));
    }
    let time = io.system_time()?;
    // Both original inputs are widened before multiplication. A scripted
    // noncanonical useconds input is not silently normalized or truncated.
    let ns = (u64::from(time.seconds) * 1_000_000 + u64::from(time.microseconds)) * 1000;
    io.write32(super::TIME_HI, (ns >> 32) as u32)?;
    io.write32(super::TIME_LO, ns as u32)?;
    Ok(ExecutedStatus::completed(NvStatus::OK))
}
/// 059663: the atomic field is a busy marker, not a mutual-exclusion lock.
/// Original CAS loops set it even when already1. The owning lock is required
/// independently. Executed helper failures are ignored exactly as original.
pub fn initialize_locked<I: Io>(
    io: &mut I,
    state: &mut InitState,
    selection: &Selection,
) -> Result<ExecutedStatus, NvStatus> {
    if let Some(error) = state.unavailable {
        return Err(error);
    }
    if !selection.gpu_90b && selection.timer_24e {
        return Ok(ExecutedStatus::completed(NvStatus::OK));
    }
    state.busy_2518.swap(1, Ordering::SeqCst);
    if !(selection.gpu_998 && selection.gpu_69e4 == 4)
        && !selection.gpu_e01
        && let Err(error) = program_time(io)
    {
        // Replacement-only unavailable state: preserve partial side effects
        // and quarantine retries instead of falsely completing recovery.
        state.unavailable = Some(error);
        return Err(error);
    }
    state.busy_2518.swap(0, Ordering::SeqCst);
    Ok(ExecutedStatus::completed(NvStatus::OK))
}
#[cfg(test)]
#[path = "init_tests.rs"]
mod tests;
