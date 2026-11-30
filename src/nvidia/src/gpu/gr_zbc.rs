//! The Graphics side of the GV100 ZBC tables: the three format-register
//! functions the MemorySystem service (`memsys_zbc`) calls for every entry,
//! and the Graphics StateLoad with that service inside it.
//!
//! `load` is `gr_load_sequence::load` with `Io::zbc_tables` answered by
//! `memsys_zbc::run` on the same register provider, so the whole StateLoad
//! `_nv033665rm` runs in Rust except for the FIFO engine status query, the two
//! Falcon functions and the clock-gating pass, which stay methods of the
//! caller's provider. Compared with the original instructions by
//! `tools/check_gpu_graphics_zbc_binary.py` (rows `L`).
use super::gr_load_sequence::{self as load, Error, Inputs, Io, LoadIo, Loaded, Overrides};
use super::memsys_zbc::{self, Config, Tables};
use nv_rs_abi::NvStatus;

const GPC_BROADCAST: u32 = 0x418000;

/// The register of a format field: four indexes per register, index 0 with
/// the first; an index past the table falls back to the first register.
fn format_register(base: u32, index: u32) -> u32 {
    let step = match index {
        0..=4 => 0,
        5..=8 => 4,
        9..=12 => 8,
        13..=15 => 0xc,
        _ => 0,
    };
    GPC_BROADCAST + base + step
}

/// `_nv013328rm(gpu, index, clear, format)`: the 7-bit colour format field of
/// the entry in GPC+100..+10c. Nothing without Graphics+160c.
pub fn colour_format<I: Io>(
    io: &mut I,
    three_d: bool,
    index: u32,
    clear: bool,
    format: u32,
) -> Result<(), Error<I::Unavailable>> {
    if !three_d {
        return Ok(());
    }
    let value = if clear { 0 } else { format } & 0x7f;
    let register = format_register(0x100, index);
    let word = io.read(register).map_err(Error::Unavailable)?;
    let word = match index & 3 {
        1 => word & 0xffff_ff80 | value,
        2 => word & 0xffff_c07f | value << 7,
        3 => word & 0xffe0_3fff | value << 14,
        _ => word & 0xf01f_ffff | value << 21,
    };
    io.write(register, word).map_err(Error::Unavailable)
}

fn bit_format<I: Io>(
    io: &mut I,
    three_d: bool,
    base: u32,
    index: u32,
    clear: bool,
    format: u32,
) -> Result<(), Error<I::Unavailable>> {
    if !three_d {
        return Ok(());
    }
    let value = if clear { 0 } else { format } & 1;
    let register = format_register(base, index);
    let word = io.read(register).map_err(Error::Unavailable)?;
    let word = match index & 3 {
        1 => word & 0xffff_fffe | value,
        2 => word & 0xffff_ff7f | value << 7,
        3 => word & 0xffff_bfff | value << 14,
        _ => word & 0xffdf_ffff | value << 21,
    };
    io.write(register, word).map_err(Error::Unavailable)
}

/// `_nv013332rm(gpu, index, clear, format)`: the depth format bit in GPC+14c..+158.
pub fn depth_format<I: Io>(
    io: &mut I,
    three_d: bool,
    index: u32,
    clear: bool,
    format: u32,
) -> Result<(), Error<I::Unavailable>> {
    bit_format(io, three_d, 0x14c, index, clear, format)
}

/// `_nv013330rm(gpu, index, clear, format)`: the stencil format bit in GPC+198..+1a4.
pub fn stencil_format<I: Io>(
    io: &mut I,
    three_d: bool,
    index: u32,
    clear: bool,
    format: u32,
) -> Result<(), Error<I::Unavailable>> {
    bit_format(io, three_d, 0x198, index, clear, format)
}

/// MemorySystem and OBJRC state of the ZBC service that the load's own
/// `Inputs` do not carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Zbc {
    /// MemorySystem+8cb1 (registry `RMDisableZBCDefaultLoad`).
    pub disable_default_load: bool,
    /// MemorySystem+8cb2.
    pub supported: bool,
    /// Dwords +164 and +168 of the GPU+2100 object.
    pub rc_164: u32,
    pub rc_168: u32,
    pub refused: memsys_zbc::Refused,
}

impl Zbc {
    /// The service's configuration inside `_nv033298rm`, which sets Graphics+1593.
    pub fn config(&self, inputs: &Inputs<'_>) -> Config {
        Config {
            disable_default_load: self.disable_default_load,
            supported: self.supported,
            rc_164: self.rc_164,
            rc_168: self.rc_168,
            three_d: inputs.three_d,
            gr_1593: true,
            idle: inputs.idle(),
            lpwr: inputs.lpwr(),
            refused: self.refused,
        }
    }
}

/// Why a call through [`Provider`] did not complete.
#[derive(Debug, PartialEq, Eq)]
pub enum Failure<E> {
    Unsupported(&'static str),
    Unavailable(E),
}

/// The caller's provider with `zbc_tables` answered by `memsys_zbc::run`.
struct Provider<'a, I: LoadIo> {
    io: &'a mut I,
    config: Config,
    tables: &'a mut Tables,
    /// What the service returned; the load does not use it.
    status: Option<NvStatus>,
}

impl<I: LoadIo> Provider<'_, I> {
    fn pass<T>(result: Result<T, I::Unavailable>) -> Result<T, Failure<I::Unavailable>> {
        result.map_err(Failure::Unavailable)
    }
}

impl<I: LoadIo> Io for Provider<'_, I> {
    type Unavailable = Failure<I::Unavailable>;
    fn read(&mut self, offset: u32) -> Result<u32, Self::Unavailable> {
        Self::pass(self.io.read(offset))
    }
    fn write(&mut self, offset: u32, value: u32) -> Result<(), Self::Unavailable> {
        Self::pass(self.io.write(offset, value))
    }
    fn timeout_start(&mut self) -> Result<(), Self::Unavailable> {
        Self::pass(self.io.timeout_start())
    }
    fn timeout_check(&mut self, line: u32) -> Result<NvStatus, Self::Unavailable> {
        Self::pass(self.io.timeout_check(line))
    }
    fn yield_now(&mut self) -> Result<(), Self::Unavailable> {
        Self::pass(self.io.yield_now())
    }
    fn engine_busy(&mut self) -> Result<Result<bool, NvStatus>, Self::Unavailable> {
        Self::pass(self.io.engine_busy())
    }
    fn idle_wait_trace(&mut self) -> Result<(), Self::Unavailable> {
        Self::pass(self.io.idle_wait_trace())
    }
    fn idle_timeout_dump(&mut self) -> Result<(), Self::Unavailable> {
        Self::pass(self.io.idle_timeout_dump())
    }
    fn vbios_overrides(&mut self) -> Result<Result<Overrides, NvStatus>, Self::Unavailable> {
        Self::pass(self.io.vbios_overrides())
    }
    fn zbc_tables(&mut self, argument: u32) -> Result<(), Self::Unavailable> {
        match memsys_zbc::run(self.io, &self.config, self.tables, argument) {
            Ok(status) => {
                self.status = Some(status);
                Ok(())
            }
            Err(Error::Unsupported(text)) => Err(Failure::Unsupported(text)),
            Err(Error::Unavailable(error)) => Err(Failure::Unavailable(error)),
        }
    }
    fn lpwr_feature_supported(&mut self) -> Result<bool, Self::Unavailable> {
        Self::pass(self.io.lpwr_feature_supported())
    }
}

impl<I: LoadIo> LoadIo for Provider<'_, I> {
    fn report_init_error(&mut self, status: NvStatus) -> Result<(), Self::Unavailable> {
        Self::pass(self.io.report_init_error(status))
    }
    fn fecs_027641(&mut self) -> Result<(), Self::Unavailable> {
        Self::pass(self.io.fecs_027641())
    }
    fn gpccs_method_80(&mut self) -> Result<(), Self::Unavailable> {
        Self::pass(self.io.gpccs_method_80())
    }
    fn clock_gating_033505(&mut self) -> Result<(), Self::Unavailable> {
        Self::pass(self.io.clock_gating_033505())
    }
}

/// What [`load`] leaves besides the registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Completed {
    pub loaded: Loaded,
    /// Status of the ZBC service when the load reached it.
    pub zbc_status: Option<NvStatus>,
}

/// `_nv033665rm(gpu, graphics, flags)` with the ZBC service in Rust.
///
/// `io.zbc_tables` is never called. Everything `gr_load_sequence::load` and
/// `memsys_zbc::run` refuse is refused here before the first access, except
/// the two answers that only appear during the sequence (see
/// `gr_load_sequence`).
pub fn load<I: LoadIo>(
    io: &mut I,
    inputs: &Inputs<'_>,
    zbc: &Zbc,
    tables: &mut Tables,
    flags: u32,
    done: bool,
) -> Result<Option<Completed>, Error<I::Unavailable>> {
    let config = zbc.config(inputs);
    if !done
        && inputs.three_d
        && let Some(text) = memsys_zbc::refusal(&config, tables, 0)
    {
        return Err(Error::Unsupported(text));
    }
    let mut provider = Provider {
        io,
        config,
        tables,
        status: None,
    };
    match load::load(&mut provider, inputs, flags, done) {
        Ok(loaded) => Ok(loaded.map(|loaded| Completed {
            loaded,
            zbc_status: provider.status,
        })),
        Err(Error::Unsupported(text)) | Err(Error::Unavailable(Failure::Unsupported(text))) => {
            Err(Error::Unsupported(text))
        }
        Err(Error::Unavailable(Failure::Unavailable(error))) => Err(Error::Unavailable(error)),
    }
}

#[cfg(test)]
#[path = "gr_zbc_tests.rs"]
mod tests;
