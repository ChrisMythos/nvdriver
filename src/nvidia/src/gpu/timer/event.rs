//! Owned event service for580 `_nv059566rm`. The caller must already have
//! removed the event from the actual OS-timer active list under its owner lock.
//! This leaf does not provide that list, scheduling, or RM deferred dispatch.
use super::ExecutedStatus;
use nv_rs_abi::NvStatus;

pub const OS_TIMER_QUEUED: u32 = 4;
pub type Callback<C, P> = fn(&mut C, &mut Event<C, P>);

/// Context owns the actual GPU/timer services. No diagnostic success default.
pub trait Diagnostics {
    fn missing_event_callback(&mut self) -> Result<(), NvStatus>;
}

/// Callback and payload remain borrowed and alive through service completion.
/// Unlike a raw C event pointer, safe callers cannot free this storage during
/// the callback. Any outer registry removal must defer release until this
/// exclusive event borrow ends. Callback changes to other flags are preserved.
pub struct Event<C, P> {
    flags: u32,
    callback: Option<Callback<C, P>>,
    payload: P,
}
impl<C, P> Event<C, P> {
    pub fn from_owner(flags: u32, callback: Option<Callback<C, P>>, payload: P) -> Self {
        Self {
            flags,
            callback,
            payload,
        }
    }
    pub fn flags(&self) -> u32 {
        self.flags
    }
    pub fn set_flags(&mut self, flags: u32) {
        self.flags = flags;
    }
    pub fn payload(&self) -> &P {
        &self.payload
    }
    pub fn payload_mut(&mut self) -> &mut P {
        &mut self.payload
    }
}

/// Invoke first, then clear bit2 of the callback's resulting flags. This is
/// deliberately580 ordering, corroborated by the actual CALL at6c03ac5 and
/// AND at6c03aca; newer public source clears before calling instead.
pub fn service_os_timer<C: Diagnostics, P>(
    context: &mut C,
    event: Option<&mut Event<C, P>>,
) -> Result<ExecutedStatus, NvStatus> {
    if let Some(event) = event
        && let Some(callback) = event.callback
    {
        callback(context, event);
        event.flags &= !OS_TIMER_QUEUED;
        return Ok(ExecutedStatus::completed(NvStatus::OK));
    }
    context.missing_event_callback()?;
    Ok(ExecutedStatus::completed(NvStatus(0x3f)))
}

#[cfg(test)]
#[path = "event_tests.rs"]
mod tests;
