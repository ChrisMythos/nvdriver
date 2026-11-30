//! GV100 OBJMC stage bodies before StateLoad: ConstructEngine _nv043560rm,
//! StatePreInitUnlocked _nv043631rm, StateInitLocked _nv043628rm with its
//! tail call _nv043627rm, and StateInitUnlocked _nv043629rm.
use super::bringup::ExecutedStatus;
use nv_rs_abi::NvStatus;

/// Status returned by both Init bodies when the lock query disagrees.
pub const INVALID_LOCK_STATE: NvStatus = NvStatus(0x2f);
/// First argument of every _nv047869rm call in these bodies.
pub const LOG_MODULE: u32 = 0x0ecd_faa5;
/// Second and third arguments of _nv031034rm and _nv031133rm.
pub const GR_AUTO_INDEX: u32 = 5;
pub const GR_AUTO_KEY: u32 = 0xd334_df00;

/// OBJMC and GPU bytes written by these bodies, named by original offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State {
    /// OBJMC+1b8: set when the idle slowdown override enables either flag.
    pub mc_1b8: u8,
    /// OBJMC+1b9: set when DisableGrAuto is non-zero.
    pub mc_1b9: u8,
    /// OBJMC+1bb: set when GPU+2120 exists and OBJMC+1b8 is non-zero.
    pub mc_1bb: u8,
    /// OBJMC+1c4: bit 7 of the idle slowdown override.
    pub mc_1c4: u8,
    /// OBJMC+1c5: bit 15 of the idle slowdown override.
    pub mc_1c5: u8,
    /// OBJMC+1c6: bits 5:0 of the idle slowdown override.
    pub mc_1c6: u8,
    /// OBJMC+1c7: bits 13:8 of the idle slowdown override.
    pub mc_1c7: u8,
    /// GPU+98d: copy of GPU+90f through _nv049734rm.
    pub gpu_98d: u8,
    /// GPU+99c: RMSkipRCOnExceptions equals 1.
    pub gpu_99c: u8,
    /// GPU+99e: set when RmEnablePreException is non-zero.
    pub gpu_99e: u8,
    /// Byte 337 of the GPU+2068 object, which the original dereferences
    /// without a null check.
    pub gpu_2068_337: u8,
}

pub trait Diagnostics {
    /// _nv047869rm(module, location).
    fn log(&mut self, module: u32, location: u32) -> Result<(), NvStatus>;
    /// _nv046745rm(line).
    fn assert_failed(&mut self, line: u32) -> Result<(), NvStatus>;
}

/// _nv043560rm: _nv043561rm and the GV100 function at OBJMC+120,
/// _nv043558rm, both only return success.
pub const fn construct_engine() -> NvStatus {
    NvStatus::OK
}

pub trait PreInitServices {
    /// _nv031034rm(GPU, index, key): the executed status.
    fn nv031034(&mut self, index: u32, key: u32) -> Result<ExecutedStatus, NvStatus>;
    /// _nv049786rm(GPU, "DisableGrAuto"): the executed status and, on
    /// success, the value.
    fn disable_gr_auto(&mut self) -> Result<Result<u32, NvStatus>, NvStatus>;
    /// _nv031133rm(GPU, index, key, value). The original ignores its result.
    fn nv031133(&mut self, index: u32, key: u32, value: u32) -> Result<ExecutedStatus, NvStatus>;
}

/// _nv043631rm. The executed status is always success.
pub fn pre_init_unlocked<S: PreInitServices>(
    services: &mut S,
    mut state: State,
) -> Result<(State, NvStatus), NvStatus> {
    if services.nv031034(GR_AUTO_INDEX, GR_AUTO_KEY)?.status() == NvStatus::OK
        && let Ok(value) = services.disable_gr_auto()?
        && value != 0
    {
        state.mc_1b9 = 1;
        services.nv031133(GR_AUTO_INDEX, GR_AUTO_KEY, 0)?;
    }
    Ok((state, NvStatus::OK))
}

pub trait InitLockedServices: Diagnostics {
    /// _nv054113rm(): the low result byte is non-zero.
    fn nv054113(&mut self) -> Result<bool, NvStatus>;
    /// Whether the GPU+1ec0 object exists.
    fn gpu_1ec0_present(&mut self) -> Result<bool, NvStatus>;
    /// _nv044918rm(GPU, GPU+1ec0). The original ignores its result.
    fn nv044918(&mut self) -> Result<ExecutedStatus, NvStatus>;
    /// Whether the GPU+20e8 object exists.
    fn gpu_20e8_present(&mut self) -> Result<bool, NvStatus>;
    /// Function at offset 1b0 of the GPU+20e8 object, called with (GPU,
    /// object). The original ignores its result.
    fn gpu_20e8_slot_1b0(&mut self) -> Result<ExecutedStatus, NvStatus>;
    /// Whether the GPU+2120 object exists.
    fn gpu_2120_present(&mut self) -> Result<bool, NvStatus>;
}

/// _nv043628rm followed by _nv043627rm.
pub fn init_locked<S: InitLockedServices>(
    services: &mut S,
    mut state: State,
) -> Result<(State, NvStatus), NvStatus> {
    if !services.nv054113()? {
        services.log(LOG_MODULE, 0x4e_0000)?;
        services.assert_failed(0x4e)?;
        return Ok((state, INVALID_LOCK_STATE));
    }
    if services.gpu_1ec0_present()? {
        services.nv044918()?;
    }
    if services.gpu_20e8_present()? {
        services.gpu_20e8_slot_1b0()?;
    }
    if services.gpu_2120_present()? && state.mc_1b8 != 0 {
        state.mc_1bb = 1;
    }
    Ok((state, NvStatus::OK))
}

pub trait InitUnlockedServices: Diagnostics {
    /// _nv054113rm(): the low result byte is non-zero.
    fn nv054113(&mut self) -> Result<bool, NvStatus>;
    /// _nv049786rm(GPU, "EnableCoreVoltage"): the executed status and, on
    /// success, the value. The three reads below have the same shape.
    fn enable_core_voltage(&mut self) -> Result<Result<u32, NvStatus>, NvStatus>;
    /// _nv049786rm(GPU, "RmOverrideIdleSlowdownSettings").
    fn override_idle_slowdown_settings(&mut self) -> Result<Result<u32, NvStatus>, NvStatus>;
    /// _nv049786rm(GPU, "RmEnablePreException").
    fn enable_pre_exception(&mut self) -> Result<Result<u32, NvStatus>, NvStatus>;
    /// _nv049786rm(GPU, "RMSkipRCOnExceptions").
    fn skip_rc_on_exceptions(&mut self) -> Result<Result<u32, NvStatus>, NvStatus>;
}

/// _nv043629rm. `gpu_90f` is byte GPU+90f.
pub fn init_unlocked<S: InitUnlockedServices>(
    services: &mut S,
    mut state: State,
    gpu_90f: u8,
) -> Result<(State, NvStatus), NvStatus> {
    if services.nv054113()? {
        services.log(LOG_MODULE, 0x72_0000)?;
        services.assert_failed(0x72)?;
        return Ok((state, INVALID_LOCK_STATE));
    }
    // _nv049734rm(GPU+9d8, GPU+90f) returns its second argument.
    state.gpu_98d = gpu_90f;
    match services.enable_core_voltage()? {
        Ok(0) => state.gpu_2068_337 = 0,
        Ok(1) => state.gpu_2068_337 = 1,
        _ => {}
    }
    if let Ok(value) = services.override_idle_slowdown_settings()? {
        state.mc_1c4 = ((value >> 7) & 1) as u8;
        state.mc_1c5 = ((value >> 15) & 1) as u8;
        state.mc_1c6 = (value & 0x3f) as u8;
        state.mc_1c7 = ((value >> 8) & 0x3f) as u8;
        if state.mc_1c4 != 0 || state.mc_1c5 != 0 {
            state.mc_1b8 = 1;
        }
    }
    if let Ok(value) = services.enable_pre_exception()?
        && value != 0
    {
        services.log(LOG_MODULE, 0xc3_0000)?;
        state.gpu_99e = 1;
    }
    state.gpu_99c = u8::from(services.skip_rc_on_exceptions()? == Ok(1));
    Ok((state, NvStatus::OK))
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{format, string::String, vec::Vec};

    const FILL: State = State {
        mc_1b8: 0x77,
        mc_1b9: 0x77,
        mc_1bb: 0x77,
        mc_1c4: 0x77,
        mc_1c5: 0x77,
        mc_1c6: 0x77,
        mc_1c7: 0x77,
        gpu_98d: 0x77,
        gpu_99c: 0x77,
        gpu_99e: 0x77,
        gpu_2068_337: 0x77,
    };
    const ABSENT: Result<u32, NvStatus> = Err(NvStatus(0x57));

    struct Model {
        lock: bool,
        nv031034: u32,
        gr_auto: Result<u32, NvStatus>,
        voltage: Result<u32, NvStatus>,
        slowdown: Result<u32, NvStatus>,
        pre_exception: Result<u32, NvStatus>,
        skip_rc: Result<u32, NvStatus>,
        gpu_1ec0: bool,
        gpu_20e8: bool,
        gpu_2120: bool,
        unavailable: bool,
        trace: Vec<String>,
    }
    impl Default for Model {
        fn default() -> Self {
            Self {
                lock: false,
                nv031034: 0,
                gr_auto: ABSENT,
                voltage: ABSENT,
                slowdown: ABSENT,
                pre_exception: ABSENT,
                skip_rc: ABSENT,
                gpu_1ec0: false,
                gpu_20e8: false,
                gpu_2120: false,
                unavailable: false,
                trace: Vec::new(),
            }
        }
    }
    impl Model {
        fn registry(
            &mut self,
            name: &str,
            value: Result<u32, NvStatus>,
        ) -> Result<Result<u32, NvStatus>, NvStatus> {
            self.trace.push(format!("reg:{name}"));
            Ok(value)
        }
        fn lock(&mut self) -> Result<bool, NvStatus> {
            self.trace.push("lock".into());
            Ok(self.lock)
        }
    }
    impl Diagnostics for Model {
        fn log(&mut self, module: u32, location: u32) -> Result<(), NvStatus> {
            self.trace.push(format!("log:{module:x}:{location:x}"));
            Ok(())
        }
        fn assert_failed(&mut self, line: u32) -> Result<(), NvStatus> {
            self.trace.push(format!("assert:{line:x}"));
            Ok(())
        }
    }
    impl PreInitServices for Model {
        fn nv031034(&mut self, index: u32, key: u32) -> Result<ExecutedStatus, NvStatus> {
            self.trace.push(format!("nv031034:{index:x}:{key:x}"));
            Ok(ExecutedStatus::completed(NvStatus(self.nv031034)))
        }
        fn disable_gr_auto(&mut self) -> Result<Result<u32, NvStatus>, NvStatus> {
            self.registry("DisableGrAuto", self.gr_auto)
        }
        fn nv031133(
            &mut self,
            index: u32,
            key: u32,
            value: u32,
        ) -> Result<ExecutedStatus, NvStatus> {
            if self.unavailable {
                return Err(NvStatus::NOT_SUPPORTED);
            }
            self.trace
                .push(format!("nv031133:{index:x}:{key:x}:{value:x}"));
            Ok(ExecutedStatus::completed(NvStatus(0x33)))
        }
    }
    impl InitLockedServices for Model {
        fn nv054113(&mut self) -> Result<bool, NvStatus> {
            self.lock()
        }
        fn gpu_1ec0_present(&mut self) -> Result<bool, NvStatus> {
            Ok(self.gpu_1ec0)
        }
        fn nv044918(&mut self) -> Result<ExecutedStatus, NvStatus> {
            if self.unavailable {
                return Err(NvStatus::NOT_SUPPORTED);
            }
            self.trace.push("nv044918".into());
            Ok(ExecutedStatus::completed(NvStatus(0xffff)))
        }
        fn gpu_20e8_present(&mut self) -> Result<bool, NvStatus> {
            Ok(self.gpu_20e8)
        }
        fn gpu_20e8_slot_1b0(&mut self) -> Result<ExecutedStatus, NvStatus> {
            self.trace.push("gpu_20e8_1b0".into());
            Ok(ExecutedStatus::completed(NvStatus(0x33)))
        }
        fn gpu_2120_present(&mut self) -> Result<bool, NvStatus> {
            Ok(self.gpu_2120)
        }
    }
    impl InitUnlockedServices for Model {
        fn nv054113(&mut self) -> Result<bool, NvStatus> {
            self.lock()
        }
        fn enable_core_voltage(&mut self) -> Result<Result<u32, NvStatus>, NvStatus> {
            self.registry("EnableCoreVoltage", self.voltage)
        }
        fn override_idle_slowdown_settings(&mut self) -> Result<Result<u32, NvStatus>, NvStatus> {
            self.registry("RmOverrideIdleSlowdownSettings", self.slowdown)
        }
        fn enable_pre_exception(&mut self) -> Result<Result<u32, NvStatus>, NvStatus> {
            self.registry("RmEnablePreException", self.pre_exception)
        }
        fn skip_rc_on_exceptions(&mut self) -> Result<Result<u32, NvStatus>, NvStatus> {
            self.registry("RMSkipRCOnExceptions", self.skip_rc)
        }
    }

    #[test]
    fn empty_registry_only_copies_90f_and_clears_99c() {
        let mut model = Model::default();
        let (state, status) = init_unlocked(&mut model, FILL, 0xa5).unwrap();
        assert_eq!(status, NvStatus::OK);
        assert_eq!(
            state,
            State {
                gpu_98d: 0xa5,
                gpu_99c: 0,
                ..FILL
            }
        );
    }

    #[test]
    fn idle_slowdown_override_feeds_the_locked_init_flag() {
        let mut model = Model {
            slowdown: Ok(0x8000),
            ..Model::default()
        };
        let (state, _) = init_unlocked(&mut model, FILL, 0).unwrap();
        assert_eq!(
            (state.mc_1b8, state.mc_1c4, state.mc_1c5, state.mc_1c6),
            (1, 0, 1, 0)
        );
        model.lock = true;
        model.gpu_2120 = true;
        let (state, status) = init_locked(&mut model, state).unwrap();
        assert_eq!((state.mc_1bb, status), (1, NvStatus::OK));
    }

    #[test]
    fn wrong_lock_state_changes_nothing() {
        let mut model = Model::default();
        assert_eq!(
            init_locked(&mut model, FILL),
            Ok((FILL, INVALID_LOCK_STATE))
        );
        model.lock = true;
        assert_eq!(
            init_unlocked(&mut model, FILL, 1),
            Ok((FILL, INVALID_LOCK_STATE))
        );
    }

    #[test]
    fn unavailable_callee_is_not_a_success() {
        let mut model = Model {
            lock: true,
            gpu_1ec0: true,
            gr_auto: Ok(1),
            unavailable: true,
            ..Model::default()
        };
        assert_eq!(init_locked(&mut model, FILL), Err(NvStatus::NOT_SUPPORTED));
        assert_eq!(
            pre_init_unlocked(&mut model, FILL),
            Err(NvStatus::NOT_SUPPORTED)
        );
    }

    fn registry(status: u32, value: u32) -> Result<u32, NvStatus> {
        if status == 0 {
            Ok(value)
        } else {
            Err(NvStatus(status))
        }
    }

    #[test]
    #[ignore = "requires the hash-pinned original MC init oracle"]
    fn compare_original_mc_init() {
        let path = std::env::var_os("NV_RS_MC_INIT_ORACLE").expect("generate the oracle first");
        let fixture = std::fs::read_to_string(path).unwrap();
        let mut count = 0;
        for line in fixture.lines() {
            let mut parts = line.split(';');
            let mut inputs = parts.next().unwrap().split_whitespace();
            let body = inputs.next().unwrap();
            let words: Vec<u32> = inputs
                .map(|word| u32::from_str_radix(word, 16).unwrap())
                .collect();
            let outputs: Vec<u32> = parts
                .next()
                .unwrap()
                .split_whitespace()
                .map(|word| u32::from_str_radix(word, 16).unwrap())
                .collect();
            let expected = parts.next().unwrap();
            let mut model = Model::default();
            let actual: Vec<u32> = match (body, words.as_slice()) {
                ("c", []) => std::vec![construct_engine().0],
                ("p", [nv031034, status, value]) => {
                    model.nv031034 = *nv031034;
                    model.gr_auto = registry(*status, *value);
                    let (state, status) = pre_init_unlocked(&mut model, FILL).unwrap();
                    std::vec![status.0, state.mc_1b9.into()]
                }
                ("l", [lock, gpu_1ec0, gpu_20e8, gpu_2120, mc_1b8]) => {
                    model.lock = *lock != 0;
                    model.gpu_1ec0 = *gpu_1ec0 != 0;
                    model.gpu_20e8 = *gpu_20e8 != 0;
                    model.gpu_2120 = *gpu_2120 != 0;
                    let state = State {
                        mc_1b8: *mc_1b8 as u8,
                        ..FILL
                    };
                    let (state, status) = init_locked(&mut model, state).unwrap();
                    std::vec![status.0, state.mc_1bb.into()]
                }
                ("u", [lock, gpu_90f, vs, vv, ss, sv, ps, pv, rs, rv]) => {
                    model.lock = *lock != 0;
                    model.voltage = registry(*vs, *vv);
                    model.slowdown = registry(*ss, *sv);
                    model.pre_exception = registry(*ps, *pv);
                    model.skip_rc = registry(*rs, *rv);
                    let (state, status) = init_unlocked(&mut model, FILL, *gpu_90f as u8).unwrap();
                    [
                        state.gpu_98d,
                        state.gpu_99c,
                        state.gpu_99e,
                        state.gpu_2068_337,
                        state.mc_1b8,
                        state.mc_1c4,
                        state.mc_1c5,
                        state.mc_1c6,
                        state.mc_1c7,
                    ]
                    .iter()
                    .fold(std::vec![status.0], |mut all, byte| {
                        all.push(u32::from(*byte));
                        all
                    })
                }
                _ => panic!("malformed MC init oracle: {line}"),
            };
            assert_eq!(actual, outputs, "{line}");
            assert_eq!(model.trace.join(" "), expected, "{line}");
            count += 1;
        }
        assert_eq!(count, 3066);
    }
}
