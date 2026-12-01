//! Recovered GPU StateInit engine pass, not a complete hardware boot backend.
//! Source: original _nv031215rm/_nv026844rm and exact580 gpuStateInit_IMPL.
use nv_rs_abi::NvStatus;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InitFailure {
    pub engine: Option<u32>,
    pub status: NvStatus,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InitReport {
    pub initialized: usize,
    pub unsupported: usize,
    pub absent: usize,
}
/// Explicit evidence that an original callback was actually executed. Backend
/// availability/access failures belong in the outer Err, even NOT_SUPPORTED.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutedStatus {
    status: NvStatus,
}
impl ExecutedStatus {
    pub const fn completed(status: NvStatus) -> Self {
        Self { status }
    }
    pub const fn status(self) -> NvStatus {
        self.status
    }
}
/// The backend supplies the HAL's ordered engine descriptors and lock ownership.
/// An unlocked callback must not retain references into movable/mutable engine
/// storage across other threads. A failed relock prevents later locked init.
/// Transition logging must tolerate an unlocked/error path.
/// `mark_initialized` is software StateInit completion, not StateLoad/readiness.
pub trait EngineBackend {
    fn gpu_lock_owned(&self) -> bool;
    fn satisfy_init_prerequisite(&mut self) -> Result<(), NvStatus>;
    fn engine_present(&self, descriptor: u32) -> bool;
    fn has_unlocked_init(&self, descriptor: u32) -> bool;
    fn transition_pre(&mut self, descriptor: u32);
    fn transition_post(&mut self, descriptor: u32, status: NvStatus);
    fn release_gpu_lock(&mut self);
    fn acquire_gpu_lock(&mut self) -> Result<(), NvStatus>;
    fn init_unlocked(&mut self, descriptor: u32) -> Result<ExecutedStatus, NvStatus>;
    fn init_locked(&mut self, descriptor: u32) -> Result<ExecutedStatus, NvStatus>;
    fn finish_init_policy(&mut self) -> Result<(), NvStatus>;
    fn mark_initialized(&mut self);
}
fn fail(engine: Option<u32>, status: NvStatus) -> InitFailure {
    InitFailure { engine, status }
}
/// Executes the exact Init-stage skip/error semantics. PreInit and Load have
/// different policies and cannot be substituted with this pass.
pub fn initialize_engines<B: EngineBackend>(
    backend: &mut B,
    ordered_descriptors: &[u32],
) -> Result<InitReport, InitFailure> {
    if !backend.gpu_lock_owned() {
        return Err(fail(None, NvStatus::INVALID_LOCK_STATE));
    }
    backend
        .satisfy_init_prerequisite()
        .map_err(|s| fail(None, s))?;
    let mut report = InitReport::default();
    for &descriptor in ordered_descriptors {
        if !backend.engine_present(descriptor) {
            report.absent += 1;
            continue;
        }
        backend.transition_pre(descriptor);
        let outcome = if backend.has_unlocked_init(descriptor) {
            backend.release_gpu_lock();
            let unlocked = backend.init_unlocked(descriptor);
            let relock = backend.acquire_gpu_lock();
            // Preserve executed unlocked callback error priority, but never
            // normalize an unavailable/unimplemented callback into a skip.
            match (unlocked, relock) {
                (Err(s), _) => Err(s),
                (Ok(executed), _) if executed.status != NvStatus::OK => Ok(executed),
                (_, Err(s)) => Err(s),
                (Ok(_), Ok(())) => backend.init_locked(descriptor),
            }
        } else {
            backend.init_locked(descriptor)
        };
        let status = match outcome {
            Ok(executed) => executed.status,
            Err(unavailable) => {
                backend.transition_post(descriptor, unavailable);
                return Err(fail(Some(descriptor), unavailable));
            }
        };
        backend.transition_post(descriptor, status);
        if status == NvStatus::NOT_SUPPORTED {
            report.unsupported += 1;
        } else if status != NvStatus::OK {
            return Err(fail(Some(descriptor), status));
        } else {
            report.initialized += 1;
        }
        // Even a NOT_SUPPORTED callback must not allow the pass to continue
        // after a failed relock. This is an explicit internal safety boundary.
        if !backend.gpu_lock_owned() {
            return Err(fail(Some(descriptor), NvStatus::INVALID_LOCK_STATE));
        }
    }
    backend.finish_init_policy().map_err(|s| fail(None, s))?;
    backend.mark_initialized();
    Ok(report)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;
    struct Test {
        locked: bool,
        marked: bool,
        trace: Vec<(u32, &'static str)>,
        fail: Option<(u32, NvStatus)>,
        relock: bool,
        unavailable: Option<u32>,
    }
    impl Default for Test {
        fn default() -> Self {
            Self {
                locked: true,
                marked: false,
                trace: Vec::new(),
                fail: None,
                relock: true,
                unavailable: None,
            }
        }
    }
    impl EngineBackend for Test {
        fn gpu_lock_owned(&self) -> bool {
            self.locked
        }
        fn satisfy_init_prerequisite(&mut self) -> Result<(), NvStatus> {
            self.trace.push((0, "prereq"));
            Ok(())
        }
        fn engine_present(&self, d: u32) -> bool {
            d != 0
        }
        fn has_unlocked_init(&self, d: u32) -> bool {
            d == 2
        }
        fn transition_pre(&mut self, d: u32) {
            self.trace.push((d, "pre"));
        }
        fn transition_post(&mut self, d: u32, _: NvStatus) {
            self.trace.push((d, "post"));
        }
        fn release_gpu_lock(&mut self) {
            self.locked = false;
            self.trace.push((0, "unlock"));
        }
        fn acquire_gpu_lock(&mut self) -> Result<(), NvStatus> {
            self.trace.push((0, "lock"));
            self.locked = self.relock;
            if self.relock {
                Ok(())
            } else {
                Err(NvStatus::INVALID_LOCK_STATE)
            }
        }
        fn init_unlocked(&mut self, d: u32) -> Result<ExecutedStatus, NvStatus> {
            assert!(!self.locked);
            self.trace.push((d, "unlocked"));
            if self.unavailable == Some(d) {
                return Err(NvStatus::NOT_SUPPORTED);
            }
            if let Some((n, s)) = self.fail
                && n == d
            {
                return Ok(ExecutedStatus::completed(s));
            }
            Ok(ExecutedStatus::completed(NvStatus::OK))
        }
        fn init_locked(&mut self, d: u32) -> Result<ExecutedStatus, NvStatus> {
            assert!(self.locked);
            self.trace.push((d, "locked"));
            if self.unavailable == Some(d) {
                return Err(NvStatus::NOT_SUPPORTED);
            }
            if let Some((n, s)) = self.fail
                && n == d
            {
                return Ok(ExecutedStatus::completed(s));
            }
            Ok(ExecutedStatus::completed(NvStatus::OK))
        }
        fn finish_init_policy(&mut self) -> Result<(), NvStatus> {
            self.trace.push((0, "policy"));
            Ok(())
        }
        fn mark_initialized(&mut self) {
            self.marked = true;
        }
    }
    #[test]
    fn hal_order_and_optional_engines() {
        let mut b = Test {
            fail: Some((3, NvStatus::NOT_SUPPORTED)),
            ..Default::default()
        };
        assert_eq!(
            initialize_engines(&mut b, &[3, 0, 2, 1]),
            Ok(InitReport {
                initialized: 2,
                unsupported: 1,
                absent: 1
            })
        );
        assert!(b.marked);
        let unlocked = b.trace.iter().position(|x| *x == (2, "unlocked")).unwrap();
        assert_eq!(
            &b.trace[unlocked - 1..unlocked + 3],
            &[(0, "unlock"), (2, "unlocked"), (0, "lock"), (2, "locked")]
        );
    }
    #[test]
    fn fatal_failure_stops_later_engines() {
        let mut b = Test {
            fail: Some((2, NvStatus(0x51))),
            ..Default::default()
        };
        assert_eq!(
            initialize_engines(&mut b, &[1, 2, 3]),
            Err(InitFailure {
                engine: Some(2),
                status: NvStatus(0x51)
            })
        );
        assert!(!b.marked);
        assert!(b.locked);
        assert!(!b.trace.contains(&(2, "locked")));
        assert!(!b.trace.contains(&(3, "pre")));
        assert_eq!(b.trace.last(), Some(&(2, "post")));
    }
    #[test]
    fn lock_failures_cannot_publish() {
        let mut b = Test {
            locked: false,
            ..Default::default()
        };
        assert!(initialize_engines(&mut b, &[1]).is_err());
        assert!(b.trace.is_empty());
        let mut b = Test {
            relock: false,
            ..Default::default()
        };
        assert!(initialize_engines(&mut b, &[2, 3]).is_err());
        assert!(!b.marked);
        assert!(!b.trace.contains(&(2, "locked")));
    }
    #[test]
    fn unavailable_locked_or_unlocked_callback_is_never_optional_skip() {
        for descriptor in [1, 2] {
            let mut b = Test {
                unavailable: Some(descriptor),
                ..Default::default()
            };
            assert_eq!(
                initialize_engines(&mut b, &[descriptor, 3]),
                Err(InitFailure {
                    engine: Some(descriptor),
                    status: NvStatus::NOT_SUPPORTED
                })
            );
            assert!(!b.marked);
            assert!(b.locked);
            assert!(!b.trace.contains(&(3, "pre")));
            assert_eq!(b.trace.last(), Some(&(descriptor, "post")));
        }
    }
}
