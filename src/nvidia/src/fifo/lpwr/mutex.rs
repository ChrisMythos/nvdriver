//! GV100 PMU mutex 8, selected for logical LPWR slot 6 in both maps.
use super::Attempt;
use crate::gpu::{bringup::ExecutedStatus, registers::RegisterIo};
use nv_rs_abi::NvStatus;

pub const OWNER: u32 = 0x10a5a0;
pub const ALLOCATE_ID: u32 = 0x10a488;
pub const RETURN_ID: u32 = 0x10a48c;
const STATE: NvStatus = NvStatus(0x40);

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Phase {
    #[default]
    Idle,
    AllocationUncertain,
    ClaimUncertain(u8),
    Held {
        token: u8,
        references: u32,
    },
    UnlockUncertain(u8),
    ReturnPending(u8),
    ReturnUncertain(u8),
}

/// One retained physical mutex owner per GPU. Serialize this instance with
/// all host use of the hardware mutex and token allocator.
#[derive(Default)]
pub struct Mutex {
    phase: Phase,
}

impl Mutex {
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// No-timeout _nv031518rm path over selected _nv052350rm / _nv052357rm.
    /// Executed contention returns STATE_IN_USE. Transport failure records
    /// the stage separately and does not replay a possibly visible operation.
    pub fn try_acquire(
        &mut self,
        io: &mut impl RegisterIo,
        incoming: u32,
    ) -> Result<Attempt, NvStatus> {
        match self.phase {
            Phase::Held { token, references } => {
                if incoming != u32::from(token) || io.read32(OWNER)? as u8 != token {
                    return Err(STATE);
                }
                self.phase = Phase::Held {
                    token,
                    references: references.checked_add(1).ok_or(STATE)?,
                };
                return Ok(attempt(NvStatus::OK, incoming));
            }
            Phase::Idle => {}
            _ => return Err(STATE),
        }
        let owner = io.read32(OWNER)? as u8;
        if incoming != 0 && incoming == u32::from(owner) {
            // A matching live token alone does not establish local ownership.
            return Err(STATE);
        }
        self.phase = Phase::AllocationUncertain;
        let token = io.read32(ALLOCATE_ID)? as u8;
        if matches!(token, 0 | 0xff) {
            self.phase = Phase::Idle;
            return Ok(attempt(NvStatus::STATE_IN_USE, incoming));
        }
        self.phase = Phase::ClaimUncertain(token);
        io.write32(OWNER, u32::from(token))?;
        if io.read32(OWNER)? as u8 != token {
            self.phase = Phase::ReturnPending(token);
            self.return_token(io, token)?;
            return Ok(attempt(NvStatus::STATE_IN_USE, incoming));
        }
        self.phase = Phase::Held {
            token,
            references: 1,
        };
        Ok(attempt(NvStatus::OK, u32::from(token)))
    }

    /// _nv031522rm checks the live owner before selected _nv052361rm
    /// clears the lock and returns the ID. Retry only a known pending return.
    pub fn release(&mut self, io: &mut impl RegisterIo, incoming: u32) -> Result<(), NvStatus> {
        if let Phase::ReturnPending(token) = self.phase
            && u32::from(token) == incoming
        {
            return self.return_token(io, token);
        }
        let Phase::Held { token, references } = self.phase else {
            return Err(STATE);
        };
        if u32::from(token) != incoming || io.read32(OWNER)? as u8 != token {
            return Err(STATE);
        }
        if references > 1 {
            self.phase = Phase::Held {
                token,
                references: references - 1,
            };
            return Ok(());
        }
        self.phase = Phase::UnlockUncertain(token);
        io.write32(OWNER, 0)?;
        self.phase = Phase::ReturnPending(token);
        self.return_token(io, token)
    }

    fn return_token(&mut self, io: &mut impl RegisterIo, token: u8) -> Result<(), NvStatus> {
        let old = io.read32(RETURN_ID)?;
        self.phase = Phase::ReturnUncertain(token);
        io.write32(RETURN_ID, (old & !0xff) | u32::from(token))?;
        self.phase = Phase::Idle;
        Ok(())
    }
}

fn attempt(status: NvStatus, token: u32) -> Attempt {
    Attempt {
        status: ExecutedStatus::completed(status),
        token,
    }
}

#[cfg(test)]
#[path = "mutex_tests.rs"]
mod tests;
