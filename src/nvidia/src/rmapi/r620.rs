//! What CPU-RM of the R620 ABI (GSP-RM 620.70.06 under 620.73.04 userspace) does with a control
//! before or instead of GSP-RM: the GSS-legacy rule, the controls that never go to GSP-RM flat,
//! and the route of a control after the local server answered it. Pure decisions; the kernel's
//! forwarder (`gsp_bringup::r620_post_execute`) acts on them.
//!
//! Sources are NVIDIA's open-gpu-kernel-modules 620.73.04 (`src/nvidia/...`); the files cited are
//! identical in 620.70.06, the GSP-RM version that runs.
use crate::gpu::gsp_objects::{object_control, ObjectControl};
use crate::gpu::gsp_rpc::{RM_CONTROL_HEADER_BYTES, RPC_HEADER_BYTES, RPC_MAX_LENGTH};
use crate::rmapi::status;

/// `RM_GSS_LEGACY_MASK` (interface/deprecated/rmapi_deprecated.h:41).
pub const RM_GSS_LEGACY_MASK: u32 = 0x8000;
/// `RM_GSS_LEGACY_MASK_PRIVILEGED` (rmapi_deprecated.h:43).
pub const RM_GSS_LEGACY_MASK_PRIVILEGED: u32 = 0xc000;
/// `RMAPI_PARAM_COPY_MAX_PARAMS_SIZE` (inc/kernel/rmapi/param_copy.h:65).
pub const PARAM_COPY_MAX_PARAMS_SIZE: u32 = 2 * 1024 * 1024;
/// `RMAPI_PARAM_COPY_MAX_PARAMS_SIZE_PRIVILEGED` (param_copy.h:69).
pub const PARAM_COPY_MAX_PARAMS_SIZE_PRIVILEGED: u32 = 32 * 1024 * 1024;

/// A GSS-legacy command (THERMAL/PERF/PMGR/CLK and the like, command bit 15). `IsGssLegacyCall`
/// (rmapi_deprecated_control.c:92-95): `RmDeprecatedGetControlHandler` hands every such command
/// to `RmGssLegacyRpcCmd` before any export table is searched (:114-122), and
/// `_nv04ControlWithSecInfo` asks it first (entry_points.c:497-504).
pub const fn is_gss_legacy(cmd: u32) -> bool {
    cmd & RM_GSS_LEGACY_MASK != 0
}

/// A GSS-legacy command only an administrator may send (rmapi_gss_legacy_control.c:57-61).
pub const fn is_gss_legacy_privileged(cmd: u32) -> bool {
    cmd & RM_GSS_LEGACY_MASK_PRIVILEGED == RM_GSS_LEGACY_MASK_PRIVILEGED
}

/// The largest parameter block `RmGssLegacyRpcCmd` copies in for `cmd` (:83-95).
pub const fn gss_legacy_max_params(cmd: u32) -> u32 {
    if is_gss_legacy_privileged(cmd) {
        PARAM_COPY_MAX_PARAMS_SIZE_PRIVILEGED
    } else {
        PARAM_COPY_MAX_PARAMS_SIZE
    }
}

/// The largest parameter block one `GSP_RM_CONTROL` RPC carries without continuation records:
/// `RPC_MAX_LENGTH` less the RPC header and the `rpc_gsp_rm_control_v` header (65416 bytes).
/// Stock sends larger blocks as continuation records (`_issueRpcAndWaitLarge`, rpc.c:2350-2410);
/// nvdriver's queue does not, so such a control is refused with NOT_SUPPORTED for now.
pub const MAX_FLAT_PARAMS: usize = RPC_MAX_LENGTH - RPC_HEADER_BYTES - RM_CONTROL_HEADER_BYTES;

/// Controls whose local (V100-oriented) answer GSP-RM gives instead on Ada: forwarded whatever
/// the local status, to a recorded target.
pub const fn gsp_owned(cmd: u32) -> bool {
    matches!(
        cmd,
        0x0080_0289
            | 0x2080_014a
            | 0x2080_1701
            | 0x2080_1801
            | 0x2080_1803
            | 0x2080_1823
            | 0x2080_182a
            | 0x2080_012f
            | 0x2080_0102
    )
}

/// What the forwarder does with a control the local server answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// The local answer stands.
    Local,
    /// Sent to GSP-RM flat; its status and parameters replace the local ones.
    Gsp,
    /// Not sent; the control ends with this status.
    Refuse(u32),
}

/// The route of `cmd` on a target the forwarder recorded with `target_class` (`None`: an object
/// GSP-RM does not know), after the local server answered `local_status`.
///
/// - A control whose parameters hold a user pointer, and one CPU-RM answers alone, never goes
///   flat (`gsp_objects::object_control`): stock converts the deprecated ones in CPU-RM
///   (rmapi_deprecated_control.c:78-87) and FINN-serializes the others (rpc.c:11500-11508).
/// - A GSS-legacy command that passed `RmGssLegacyRpcCmd`'s checks (the local server answers
///   them NOT_SUPPORTED and nothing else, `Server::control`) goes to GSP-RM on its device or
///   subdevice (`gpuGetByHandle`, rmapi_gss_legacy_control.c:120-154).
/// - Any other control goes when the local server does not support it, or when GSP-RM owns the
///   answer on Ada ([`gsp_owned`]).
/// - A block larger than one RPC is refused with NOT_SUPPORTED (no continuation records yet).
pub fn control_route(
    cmd: u32,
    local_status: u32,
    target_class: Option<u32>,
    params_len: usize,
) -> Route {
    if object_control(cmd) != ObjectControl::Forward {
        return Route::Local;
    }
    let not_supported = local_status == status::NOT_SUPPORTED.0;
    let forward = match target_class {
        None => false,
        Some(class) if is_gss_legacy(cmd) => {
            not_supported
                && matches!(
                    class,
                    crate::rmapi::gpu::CLASS_DEVICE | crate::rmapi::gpu::CLASS_SUBDEVICE
                )
        }
        Some(_) => not_supported || gsp_owned(cmd),
    };
    if !forward {
        Route::Local
    } else if params_len > MAX_FLAT_PARAMS {
        Route::Refuse(status::NOT_SUPPORTED.0)
    } else {
        Route::Gsp
    }
}

#[cfg(test)]
#[path = "r620_tests.rs"]
mod tests;
