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
            | 0x0080_1c02
            | 0x2080_014a
            | 0x2080_1701
            | 0x2080_1801
            | 0x2080_1803
            | 0x2080_182a
            | 0x2080_012f
            | 0x2080_0102
    )
}

/// Controls stock CPU-RM answers itself (no ROUTE_TO_PHYSICAL) and nvdriver's core answers on
/// Ada as it does, so whatever status they end with is final: BUS_GET_INFO_V2 (flags 0x10118,
/// g_subdevice_nvoc.c:11002-11005; [`bus_info_source`]), GET_GPU_FABRIC_PROBE_INFO (0x118,
/// :5256-5260) and RUSD REQUEST_DATA_POLL (0x8, g_gpu_user_shared_data_nvoc.c:101-103).
pub const fn cpu_rm_answers(cmd: u32) -> bool {
    matches!(cmd, CMD_BUS_GET_INFO_V2 | 0x2080_01a3 | 0x00de_0001)
}

/// `NV2080_CTRL_CMD_BUS_GET_INFO_V2` (ctrl2080bus.h).
pub const CMD_BUS_GET_INFO_V2: u32 = 0x2080_1823;
/// `sizeof(NV2080_CTRL_BUS_GET_INFO_V2_PARAMS)` (620.73.04): the count and 0x34 `{ index, data }`.
pub const BUS_GET_INFO_V2_PARAMS: usize = 420;
/// `NV2080_CTRL_BUS_INFO_MAX_LIST_SIZE` (ctrl2080bus.h:390).
pub const BUS_INFO_MAX_LIST_SIZE: usize = 0x34;
/// `NV2080_CTRL_BUS_INFO_INDEX_PCIE_GEN_INFO` (ctrl2080bus.h:378).
pub const BUS_INFO_INDEX_PCIE_GEN_INFO: u32 = 0x2d;

/// The PCIe link registers [`BusInfoSource::Link`] names, as `OsMemory::ada_pcie_link_regs`
/// returns them.
pub const LINK_GPU_CAPS: usize = 0;
pub const LINK_GPU_CTRL_STATUS: usize = 1;
pub const LINK_ROOT_CAPS: usize = 2;
pub const LINK_ROOT_CTRL_STATUS: usize = 3;

/// Where stock CPU-RM takes the data of one `NV2080_CTRL_BUS_INFO` index from on a GSP client
/// (`getBusInfos`, gpu/bus/kern_bus_ctrl.c:263-578), for a PCIe GPU alone on its board (no
/// switch, no BR03/BR04: `_doesBoardHaveMultipleGpusAndSwitch` false, kernel_bif.c:1411-1425).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BusInfoSource {
    /// A constant of the GPU and platform.
    Value(u32),
    /// One of the PCIe link registers (`LINK_*`), read from config space in CPU-RM.
    Link(usize),
    /// BUS_NUMBER, DEVICE_NUMBER or DOMAIN_NUMBER of the GPU.
    Address,
    /// GSP-RM answers it: BUS_GET_INFO_V2 with this one index on the subdevice
    /// (`kbusSendBusInfo`, kern_bus.c:1067-1103); its error ends the list.
    Gsp,
    /// PCIE_GEN_INFO from GSP-RM, an error read as 0 (kernel_bif.c:1563-1580).
    GspGenInfo,
    /// Not an index: INVALID_ARGUMENT ends the list (kern_bus_ctrl.c:563-568).
    Invalid,
}

/// The source of bus-info `index` (ctrl2080bus.h:307-388).
pub const fn bus_info_source(index: u32) -> BusInfoSource {
    use BusInfoSource::*;
    match index {
        // bSendRpc for IS_GSP_CLIENT (kern_bus_ctrl.c:279-310): GEN2_INFO, ASLM_STATUS, the
        // switch error counts, CYA_ASPM, the link error counters and their CLEARs, GEN_INFO
        0x14 | 0x18..=0x2b | 0x2d => Gsp,
        // TYPE, INTERFACE_TYPE, GPU_INTERFACE_TYPE: gpuGetBusIntfType_HAL, PCI_EXPRESS (:321-325,
        // :532-541)
        0x00 | 0x13 | 0x2e => Value(3),
        // CAPS: kbusControlGetCaps, nothing for a discrete GPU (:45-59)
        0x02 => Value(0),
        // COHERENT_DMA_FLAGS: CTXDMA | GPUGART (:402-441), snooping as the chipset is IO coherent,
        // which clConstruct_IMPL sets for everything but Tegra (platform/chipset/chipset.c:53-59;
        // kbifInitDmaCaps kernel_bif.c:742-759, dmaInitGart_GM107 virt_mem_allocator_gm107.c:2908-2919)
        0x0b => Value(5),
        // GPU / UPSTREAM / BOARD LINK_CAPS: the GPU's (kernel_bif.c:1449-1471)
        0x03 | 0x05 | 0x16 => Link(LINK_GPU_CAPS),
        // GPU / UPSTREAM / BOARD LINK_CTRL_STATUS (:1617-1639)
        0x07 | 0x09 | 0x17 => Link(LINK_GPU_CTRL_STATUS),
        // ROOT / DOWNSTREAM LINK_CAPS: the root port's, no BR03/BR04 (:1583-1616)
        0x04 | 0x06 => Link(LINK_ROOT_CAPS),
        // ROOT / DOWNSTREAM LINK_CTRL_STATUS (:1640-1675)
        0x08 | 0x0a => Link(LINK_ROOT_CTRL_STATUS),
        // BUS_NUMBER, DEVICE_NUMBER, DOMAIN_NUMBER (kern_bus_ctrl.c:508-531, :542-546)
        0x0f | 0x10 | 0x2c => Address,
        // UPSTREAM / BOARD GEN_INFO: GSP-RM's GEN_INFO, squashed to 0 on error
        0x2f | 0x30 => GspGenInfo,
        // INTLINE, NONCOHERENT_DMA_FLAGS, GART size and flags, GPU / ROOT LINK_ERRORS, LINK_AER,
        // MSI_INFO, SYSMEM_CONNECTION_TYPE: CPU-RM's own in stock; GSP-RM runs the same
        // getBusInfos physically, and nvdriver has sent them there since the first CUDA run on
        // Ada, so libcuda's view of them does not change.
        0x01 | 0x0c | 0x0d | 0x0e | 0x11 | 0x12 | 0x15 | 0x31 | 0x32 | 0x33 => Gsp,
        _ => Invalid,
    }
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

/// Whether [`control_route`] can send `cmd` to GSP-RM after the local server answered
/// `local_status`, for some target: a flat-forwardable control CPU-RM does not answer alone that
/// the local server does not support or GSP-RM owns. When this is false the route is
/// [`Route::Local`] whatever the target, so the forwarder skips looking the target up.
pub fn may_forward(cmd: u32, local_status: u32) -> bool {
    matches!(object_control(cmd), ObjectControl::Forward)
        && !cpu_rm_answers(cmd)
        && (local_status == status::NOT_SUPPORTED.0 || gsp_owned(cmd))
}

/// The route of `cmd` on a target the forwarder recorded with `target_class` (`None`: an object
/// GSP-RM does not know), after the local server answered `local_status`.
///
/// - A control whose parameters hold a user pointer, and one CPU-RM answers alone, never goes
///   flat (`gsp_objects::object_control`, [`cpu_rm_answers`]): stock converts the deprecated
///   ones in CPU-RM (rmapi_deprecated_control.c:78-87) and FINN-serializes the others
///   (rpc.c:11500-11508).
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
    if !may_forward(cmd, local_status) {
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
