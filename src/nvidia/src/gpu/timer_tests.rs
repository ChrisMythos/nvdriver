extern crate std;
use super::*;
use std::vec::Vec;

struct Vector {
    usermode: bool,
    retry: u32,
    initial_error: u32,
    reads: &'static [(u32, u32)],
    value: u64,
    final_error: u32,
    recovery: bool,
    diagnostic: Option<u32>,
}
include!("timer_oracle_vectors.rs");
struct Backend {
    reads: Vec<(u32, u32)>,
    consumed: usize,
    calls: Vec<(u8, u32)>,
    read_error_at: Option<usize>,
    missing_recovery: Option<u8>,
}
impl Backend {
    fn new(reads: &[(u32, u32)]) -> Self {
        Self {
            reads: reads.to_vec(),
            consumed: 0,
            calls: Vec::new(),
            read_error_at: None,
            missing_recovery: None,
        }
    }
}
impl RegisterIo for Backend {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        if self.read_error_at == Some(self.consumed) {
            return Err(NvStatus(0xffff));
        }
        let (expected, value) = self.reads[self.consumed];
        assert_eq!(offset, expected);
        self.consumed += 1;
        Ok(value)
    }
    fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
        panic!("timer sample must not directly write registers")
    }
}

#[test]
fn ada_pf_time_retries_low_bits_and_high_rollover() {
    let reads = [
        (ADA_PF_TIME_HI, 1),
        (ADA_PF_TIME_LO, u32::MAX),
        (ADA_PF_TIME_LO, 0xffff_ffe0),
        (ADA_PF_TIME_HI, 2),
        (ADA_PF_TIME_HI, 2),
        (ADA_PF_TIME_LO, 0x40),
        (ADA_PF_TIME_HI, 2),
    ];
    let mut backend = Backend::new(&reads);
    assert_eq!(read_ada_pf_time_ns(&mut backend), Ok(0x2_0000_0040));
    assert_eq!(backend.consumed, reads.len());

    let reads = [
        (ADA_PF_TIME_HI, 2),
        (ADA_PF_TIME_LO, 1),
        (ADA_PF_TIME_LO, 2),
        (ADA_PF_TIME_LO, 4),
    ];
    let mut backend = Backend::new(&reads);
    assert_eq!(read_ada_pf_time_ns(&mut backend), Err(NvStatus(0x55)));
    assert_eq!(backend.consumed, reads.len());
}

impl Io for Backend {
    fn bad_low_diagnostic(&mut self, low: u32) {
        self.calls.push((0, low));
    }
    fn unstable_low_diagnostic(&mut self, low: u32) {
        self.calls.push((3, low));
    }
    fn state_init_locked(&mut self, _: &mut State) -> Result<ExecutedStatus, NvStatus> {
        self.calls.push((1, 0));
        if self.missing_recovery == Some(1) {
            Err(NvStatus::NOT_SUPPORTED)
        } else {
            Ok(ExecutedStatus::completed(NvStatus(0xf)))
        }
    }
    fn state_load(&mut self, _: &mut State, flags: u32) -> Result<ExecutedStatus, NvStatus> {
        self.calls.push((2, flags));
        if self.missing_recovery == Some(2) {
            Err(NvStatus::NOT_SUPPORTED)
        } else {
            Ok(ExecutedStatus::completed(NvStatus(0x56)))
        }
    }
}
fn state() -> State {
    State {
        runtime: RuntimeVariant::PfMonolithic,
        usermode_enabled_96c: false,
        retry_times_2510: 2,
        error_count_2514: 0,
    }
}
fn limit(value: u32) -> NonZeroU32 {
    NonZeroU32::new(value).unwrap()
}
#[test]
fn original_instruction_vectors_preserve_reads_values_recovery_and_wrapping() {
    for vector in VECTORS {
        let mut state = State {
            usermode_enabled_96c: vector.usermode,
            retry_times_2510: vector.retry,
            error_count_2514: vector.initial_error,
            ..state()
        };
        let mut backend = Backend::new(vector.reads);
        let sample = read_time_ns(&mut backend, &mut state, limit(100)).unwrap();
        assert_eq!(sample.original_value(), vector.value);
        assert_eq!(state.error_count_2514, vector.final_error);
        assert_eq!(backend.consumed, vector.reads.len());
        assert_eq!(
            matches!(sample, Sample::RecoveryExecuted { .. }),
            vector.recovery
        );
        match vector.diagnostic {
            None => assert!(backend.calls.is_empty()),
            Some(value) => {
                assert_eq!(backend.calls, [(0, value), (1, 0), (2, 0)]);
                assert_eq!(
                    sample,
                    Sample::RecoveryExecuted {
                        init_status: NvStatus(0xf),
                        load_status: NvStatus(0x56)
                    }
                );
            }
        }
    }
}
#[test]
fn failed_access_and_safety_limit_never_become_zero_samples_or_recovery() {
    let reads = [(TIME_HI, 2), (TIME_LO, 0), (TIME_HI, 3)];
    for failed in 0..reads.len() {
        let mut backend = Backend::new(&reads);
        backend.read_error_at = Some(failed);
        let mut state = state();
        assert_eq!(
            read_time_ns(&mut backend, &mut state, limit(20)),
            Err(Error::Unavailable(NvStatus(0xffff)))
        );
        assert_eq!(state.error_count_2514, 0);
        assert!(backend.calls.is_empty());
    }
    let mut backend = Backend::new(&reads);
    let mut state = state();
    assert_eq!(
        read_time_ns(&mut backend, &mut state, limit(3)),
        Err(Error::SafetyLimit)
    );
    assert_eq!(backend.consumed, 3);
    assert!(backend.calls.is_empty());
    state.runtime = RuntimeVariant::Vf;
    assert_eq!(
        read_time_ns(&mut backend, &mut state, limit(3)),
        Err(Error::Unavailable(NvStatus::NOT_SUPPORTED))
    );
    assert_eq!(backend.consumed, 3);
}
#[test]
fn unavailable_recovery_retains_error_count_and_does_not_claim_execution() {
    for missing in [1, 2] {
        let mut backend = Backend::new(&[(TIME_HI, 7)]);
        backend.missing_recovery = Some(missing);
        let mut state = state();
        state.retry_times_2510 = 0;
        assert_eq!(
            read_time_ns(&mut backend, &mut state, limit(1)),
            Err(Error::Unavailable(NvStatus::NOT_SUPPORTED))
        );
        assert_eq!(state.error_count_2514, 1);
        assert_eq!(backend.calls.len(), usize::from(missing) + 1);
    }
}

struct LowVector {
    usermode: bool,
    retry: u32,
    initial_error: u32,
    reads: &'static [(u32, u32)],
    value: u32,
    final_error: u32,
    recovery: bool,
    warning: Option<u32>,
}
include!("timer_low_oracle_vectors.rs");
#[test]
fn original_low_reader_vectors_fall_back_without_masking_invalid_time() {
    for vector in LOW_VECTORS {
        let mut state = State {
            usermode_enabled_96c: vector.usermode,
            retry_times_2510: vector.retry,
            error_count_2514: vector.initial_error,
            ..state()
        };
        let mut backend = Backend::new(vector.reads);
        let result = read_time_lo_ns(&mut backend, &mut state, limit(100)).unwrap();
        assert_eq!(result.original_value(), vector.value);
        assert_eq!(state.error_count_2514, vector.final_error);
        assert_eq!(backend.consumed, vector.reads.len());
        assert_eq!(
            matches!(result, LowSample::Fallback(_)),
            vector.warning.is_some()
        );
        assert_eq!(
            matches!(result, LowSample::Fallback(Sample::RecoveryExecuted { .. })),
            vector.recovery
        );
        match vector.warning {
            None => assert!(backend.calls.is_empty()),
            Some(value) => assert_eq!(backend.calls[0], (3, value)),
        }
    }
    let mut backend = Backend::new(&[(TIME_LO, 1)]);
    assert_eq!(
        read_time_lo_ns(&mut backend, &mut state(), limit(1)),
        Err(Error::SafetyLimit)
    );
    assert_eq!(backend.calls, [(3, 1)]);
    assert_eq!(backend.consumed, 1);
}

impl delay::OwnerIo for Backend {
    fn delay_gpu_state(&mut self) -> Result<Option<delay::GpuState>, NvStatus> {
        Ok(Some(delay::GpuState {
            attached_915: true,
            reset_917: false,
            reset_918: 0,
            reset_926: false,
            trace_4de0: false,
            simulation_4de2: false,
        }))
    }
    fn delay_attached_now(&mut self) -> Result<bool, NvStatus> {
        Ok(true)
    }
    fn delay_trace_enabled_now(&mut self) -> Result<bool, NvStatus> {
        Ok(false)
    }
    fn delay_diagnostic(&mut self, event: delay::Diagnostic) {
        panic!("unexpected delay diagnostic {event:?}")
    }
}
#[test]
fn owned_delay_service_uses_actual_low_fallback_and_full_register_sampling() {
    let short = [
        (TIME_LO, 1),
        (TIME_HI, 0),
        (TIME_LO, 0),
        (TIME_HI, 0),
        (TIME_LO, 32),
    ];
    let mut backend = Backend::new(&short);
    let mut state = state();
    {
        let mut service = delay::Service::new(&mut backend, &mut state, limit(10)).unwrap();
        assert_eq!(service.delay_ns(1, limit(2)), Ok(NvStatus::OK));
    }
    assert_eq!(backend.consumed, short.len());
    assert_eq!(backend.calls, [(3, 1)]);
    let full = [
        (TIME_HI, 1),
        (TIME_LO, 0),
        (TIME_HI, 1),
        (TIME_HI, 1),
        (TIME_LO, 12000),
        (TIME_HI, 1),
    ];
    let mut backend = Backend::new(&full);
    {
        let mut service = delay::Service::new(&mut backend, &mut state, limit(10)).unwrap();
        assert_eq!(service.delay_ns(12000, limit(2)), Ok(NvStatus::OK));
    }
    assert_eq!(backend.consumed, full.len());
    assert!(backend.calls.is_empty());
    state.runtime = RuntimeVariant::Vf;
    assert!(matches!(
        delay::Service::new(&mut backend, &mut state, limit(1)),
        Err(NvStatus::NOT_SUPPORTED)
    ));
}
