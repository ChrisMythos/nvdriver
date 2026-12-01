//! Selected GV100 PF callback interrupt HALs. Caller holds the actual timer
//! owner and register-policy locks. Callback scheduling and StateLoad belong
//! to the enclosing timer paths.
use super::{super::registers::RegisterIo, ExecutedStatus};
use nv_rs_abi::NvStatus;

pub const PENDING: u32 = 0x9100;
pub const ENABLE: u32 = 0x9140;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Alarm,
    Countdown,
}
impl Kind {
    fn mask(self) -> u32 {
        match self {
            Self::Alarm => 1,
            Self::Countdown => 2,
        }
    }
}

/// The live timer+251d byte. Preserve raw noncanonical values until the
/// original alarm-enable body writes1; countdown enable leaves it untouched.
pub struct State {
    alarm_enabled_251d: u8,
}
impl State {
    pub const fn from_owner(alarm_enabled_251d: u8) -> Self {
        Self { alarm_enabled_251d }
    }
    pub fn alarm_enabled_byte(&self) -> u8 {
        self.alarm_enabled_251d
    }
}

/// Actual059571/059576: read pending with original flags0 and select one bit.
pub fn pending<I: RegisterIo>(io: &mut I, kind: Kind) -> Result<bool, NvStatus> {
    Ok(io.read32(PENDING)? & kind.mask() != 0)
}

/// Physical GV100 _nv059639rm/_nv059651rm write exactly the selected W1C bit.
/// The caller serializes the pending check and acknowledgment under the timer
/// IRQ lock.
pub fn acknowledge_pending<I: RegisterIo>(io: &mut I, kind: Kind) -> Result<bool, NvStatus> {
    if !pending(io, kind)? {
        return Ok(false);
    }
    io.write32(PENDING, kind.mask())?;
    Ok(true)
}

pub trait IrqLock {
    type Registers: RegisterIo;

    /// Run the operation with the timer IRQ lock held and release it before returning.
    fn with_lock<T>(&mut self, operation: impl FnOnce(&mut Self::Registers) -> T) -> T;
}

/// GV100 PF legacy timer service (_nv059625rm). The configured kind is
/// selected before locking. A handled interrupt invokes the registered
/// callback in the caller's context; its status does not change the claim.
pub fn service_legacy(
    timer: &mut impl IrqLock,
    kind: Kind,
    callback: Option<impl FnOnce()>,
) -> Result<bool, NvStatus> {
    let handled = timer.with_lock(|io| acknowledge_pending(io, kind))?;
    if handled && let Some(callback) = callback {
        callback();
    }
    Ok(handled)
}

/// Actual059635/059648: preserve other enable bits, write the selected bit,
/// then (alarm only) mark the timer byte. A failed replacement primitive is
/// unavailable execution, not the original body's unconditional NV_OK.
pub fn enable<I: RegisterIo>(
    io: &mut I,
    state: &mut State,
    kind: Kind,
) -> Result<ExecutedStatus, NvStatus> {
    let old = io.read32(ENABLE)?;
    io.write32(ENABLE, old | kind.mask())?;
    if kind == Kind::Alarm {
        state.alarm_enabled_251d = 1;
    }
    Ok(ExecutedStatus::completed(NvStatus::OK))
}

#[cfg(test)]
#[path = "interrupt_tests.rs"]
mod tests;
