//! The GSP-client object layer's encoders for a GPU run by GSP-RM 620 (the R620 Ada session):
//! what NVIDIA's CPU-RM builds itself for the objects only GSP-RM runs (channel groups, context
//! shares, channels, GR and copy objects) and the controls it answers without asking GSP-RM. The
//! kernel-side layer that uses them is `kernel/ga10x_objects.rs` routed by `kernel/gsp_route.rs`;
//! on a GA10x (GSP-RM 580) that layer keeps its 580 encodings.
//!
//! Every value is derived from NVIDIA's open-gpu-kernel-modules 620.73.04, and the structure
//! offsets were checked by compiling the 620 SDK headers (`sizeof`/`offsetof`); file:line
//! citations are to that tree. Where 620.70.06 (the GSP-RM firmware this driver runs) differs,
//! it says so; the flag layouts used here are identical in both.
use nv_rs_abi::NvStatus;

use super::ga10x_gsp::{align_up, rd32, wr16, wr32, wr64, wr8, Error, Result};
use super::gsp_rpc::MemDescParams;

/// `NV_ERR_NO_MEMORY`: what a full eheap returns (eheap_old.c:378).
const NO_MEMORY: NvStatus = NvStatus(0x51);

// ---- channel groups (KEPLER_CHANNEL_GROUP_A) ----

/// `sizeof(NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS)` in 620 (nvos.h:2912-2923): hObjectError 0,
/// hObjectEccError 4, hVASpace 8, engineType 12, bIsCallingContextVgpuPlugin 16, reserved 20,
/// reserved2 24, internalFlags 28. 580 ended after bIsCallingContextVgpuPlugin (20 bytes); the
/// first 20 bytes are laid out the same.
pub const TSG_ALLOC_PARAMS_620: usize = 32;
pub const TSG_ENGINE_TYPE_OFFSET: usize = 12;
pub const TSG_INTERNAL_FLAGS_OFFSET: usize = 28;
/// `NV_KERNELCHANNELGROUP_ALLOC_INTERNALFLAGS_TSG_ID` (15:0) and `_TSG_ID_VALID` (16:16)
/// (g_kernel_channel_group_nvoc.h:128-131, the same in 620.70.06).
pub const TSG_INTERNAL_FLAGS_TSG_ID_VALID: u32 = 1 << 16;
/// `KFIFO_NUM_GSP_RESERVED_TSGS` (kernel_fifo.c:80): a GSP client takes TSG ids from 1
/// (`kfifoChidMgrAllocChannelGroupHwID`, kernel_fifo.c:1443-1455).
pub const GSP_RESERVED_TSGS: u32 = 1;
/// `KFIFO_NUM_GSP_RESERVED_CHANNELS` (kernel_fifo.c:74): ChID 0 of every runlist is GSP-RM's
/// (kernel_fifo.c:819-832).
pub const GSP_RESERVED_CHANNELS: u32 = 1;

/// The parameters CPU-RM forwards for a channel group (`kchangrpapiConstruct`,
/// kernel_channel_group_api.c:119-120 and 437-453): the client's fields as given, `internalFlags`
/// cleared and then set to the TSG id CPU-RM chose with TSG_ID_VALID, so GSP-RM allocates the
/// same id (`kchangrpInit` with bFixedGrpID, kernel_channel_group_api.c:270-285). `request` is the
/// client's block (20 bytes on the 580-sized copy-in, 32 on the 620 one).
pub fn encode_tsg_alloc_620(out: &mut [u8], request: &[u8], tsg_id: u32) -> Result<()> {
    let out = out
        .get_mut(..TSG_ALLOC_PARAMS_620)
        .ok_or(Error::Truncated)?;
    if !(GSP_RESERVED_TSGS..=0xffff).contains(&tsg_id) {
        return Err(Error::BadLayout);
    }
    super::ga10x_gsp::zero(out);
    let n = request.len().min(TSG_INTERNAL_FLAGS_OFFSET);
    super::ga10x_gsp::copy(&mut out[..n], &request[..n]);
    wr32(
        out,
        TSG_INTERNAL_FLAGS_OFFSET,
        tsg_id | TSG_INTERNAL_FLAGS_TSG_ID_VALID,
    )
}

/// `engineType` of a channel-group request (an `NV2080_ENGINE_TYPE`); 0 (NULL) when absent.
pub fn tsg_engine_type(request: &[u8]) -> u32 {
    rd32(request, TSG_ENGINE_TYPE_OFFSET).unwrap_or(0)
}

/// The lowest TSG id at or above [`GSP_RESERVED_TSGS`] that `in_use` says is free
/// (`_kfifoFindFirstFreeBitInRange`, kernel_fifo.c:1468-1471), below `limit`.
pub fn first_free_id(in_use: impl Fn(u32) -> bool, from: u32, limit: u32) -> Option<u32> {
    (from..limit).find(|&id| !in_use(id))
}

/// The first ChID the GSP-client layer gives a client's channel (`ga10x_objects` `CHID_MIN`). The ChIDs below it,
/// from [`GSP_RESERVED_CHANNELS`] on, are for the channels the kernel side makes for itself: the golden context's
/// and the VRAM scrubber's. Not a stock value: the layer keeps one ChID space across runlists and splits it so.
pub const KERNEL_CHID_LIMIT: u32 = 8;

/// The ChID of a channel the kernel side makes for itself: the lowest one at or above [`GSP_RESERVED_CHANNELS`]
/// and below [`KERNEL_CHID_LIMIT`] that `in_use` says is free, as a GSP client's `kfifoChidMgrAllocChid` takes the
/// first free ChID past the reserved one (kernel_fifo.c:819-832). The caller marks it in use before the channel's
/// allocation (stock allocates the ChID first, `kchannelAllocHwID_HAL`, kernel_channel.c:884-900) and clears it once
/// GSP-RM confirmed the channel's free (kernel_channel.c:1353): a ChID another kernel channel holds, live or kept
/// after a free GSP-RM did not confirm, is never handed out twice.
pub fn kernel_chid(in_use: impl Fn(u32) -> bool) -> Option<u32> {
    first_free_id(in_use, GSP_RESERVED_CHANNELS, KERNEL_CHID_LIMIT)
}

/// The client handles of the clients the R620 kernel side makes for itself in GSP-RM, one per kernel channel. Not
/// stock values: stock CPU-RM generates its internal clients' handles (`serverAllocClient`; CeUtils through
/// `channelSetupIDs`, channel_utils.c:51-94), which GSP-RM receives as given (rpc.h:55-73). The layer fixes them in
/// `0xc1e0_f000..=0xc1e0_f0ff`, apart from the RM API clients' `0xc1d0_xxxx` (`rmapi::client`), so a kernel client
/// never meets a user client's handle. Each instance keeps its object handles in its own block too (golden
/// `0xcaf0_000x`/`0xbaba_004x`, scrubber `0xcaf0_001x`/`0xbaba_005x`).
pub mod kernel_client {
    /// The first and last handle of the range.
    pub const FIRST: u32 = 0xc1e0_f000;
    pub const LAST: u32 = 0xc1e0_f0ff;
    /// The golden context's client (`ga10x_objects` `GOLD_CLIENT`).
    pub const GOLDEN: u32 = 0xc1e0_f001;
    /// The VRAM scrubber's (`scrub_channel::handle::CLIENT`, scrub plan S10; hardware-accepted in runs 039-041).
    pub const SCRUB: u32 = 0xc1e0_f002;
    /// Reserved for the UVM kernel copy-engine channel (managed plan S2 step B, `UvmCh`); nothing uses it yet.
    pub const UVM: u32 = 0xc1e0_f003;

    /// Whether `handle` is in the kernel side's client range.
    pub const fn contains(handle: u32) -> bool {
        FIRST <= handle && handle <= LAST
    }
}

// ---- context shares (FERMI_CONTEXT_SHARE_A) ----

/// `sizeof(NV_CTXSHARE_ALLOCATION_PARAMETERS)` in 620: hVASpace 0, flags 4, subctxId 8, reserved
/// 12 (nvos.h:3237-3243). 580 had no `reserved` (12 bytes).
pub const CTXSHARE_ALLOC_PARAMS_620: usize = 16;
pub const CTXSHARE_FLAGS_OFFSET: usize = 4;
pub const CTXSHARE_SUBCTX_ID_OFFSET: usize = 8;
/// `NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT` values (nvos.h:3245-3249).
pub const SUBCTX_SYNC: u32 = 0;
pub const SUBCTX_ASYNC: u32 = 1;
pub const SUBCTX_SPECIFIED: u32 = 2;
pub const SUBCTX_ASYNC_PREFER_LOWER: u32 = 3;
/// `NV_CTXSHARE_ALLOCATION_SUBCTXID_ASYNC_PREFER_LOWER_ALLOCATION_SUCCESS` (31:31,
/// nvos.h:3256-3258).
pub const SUBCTX_ID_PREFER_LOWER_SUCCESS: u32 = 1 << 31;
/// The VEIDs a channel group has: `kfifoChannelGroupGetLocalMaxSubcontext_GA100` -> the GR
/// manager's maximum (kernel_fifo_ga100.c:121-143, kernel_fifo_gv100.c:181-208), 64 on Ampere
/// and Ada; the 64-bit use mask holds them all.
pub const MAX_SUBCONTEXTS: u32 = 64;

/// The VEID `kctxshareInitCommon` gives a new context share (kernel_ctxshare.c:413-489), from
/// `used` (bit i: VEID i taken) of a channel group with `max` VEIDs: SYNC takes VEID 0; ASYNC
/// the highest free one (the heap grows down, so VEID 0 only when 1.. are taken);
/// ASYNC_PREFER_LOWER the lowest free one above 0, then 0; SPECIFIED the one asked for. The value
/// returned is what goes back in `subctxId`: for ASYNC_PREFER_LOWER with the SUCCESS bit when the
/// VEID is below `kfifoGetMaxLowerSubcontext` (the maximum on Ada, g_kernel_fifo_nvoc.h:2670), i.e.
/// always (kernel_ctxshare.c:567-573). Err: the status stock returns (an unknown flag:
/// INVALID_ARGUMENT; no free VEID: the eheap's NO_MEMORY).
pub fn choose_subctx(
    used: u64,
    max: u32,
    flags: u32,
    requested: u32,
) -> core::result::Result<(u32, u32), NvStatus> {
    let max = max.min(MAX_SUBCONTEXTS);
    let free = |id: u32| id < max && used >> id & 1 == 0;
    let veid = match flags {
        SUBCTX_SYNC => free(0).then_some(0),
        SUBCTX_ASYNC => (0..max).rev().find(|&id| free(id)),
        SUBCTX_ASYNC_PREFER_LOWER => (1..max).find(|&id| free(id)).or(free(0).then_some(0)),
        SUBCTX_SPECIFIED => free(requested).then_some(requested),
        _ => return Err(NvStatus::INVALID_ARGUMENT),
    };
    let veid = veid.ok_or(NO_MEMORY)?;
    let field = if flags == SUBCTX_ASYNC_PREFER_LOWER {
        veid | SUBCTX_ID_PREFER_LOWER_SUCCESS
    } else {
        veid
    };
    Ok((veid, field))
}

/// The context share GSP-RM gets: the client's parameters after `kctxshareapiConstruct` wrote the
/// chosen id into them (the post-construct `RPC_TO_ALL` alloc sends the user block,
/// kernel_ctxshare.c:140-150 and rmapi/alloc_free.c:880-935).
pub fn encode_ctxshare_alloc_620(out: &mut [u8], request: &[u8], subctx_field: u32) -> Result<()> {
    let out = out
        .get_mut(..CTXSHARE_ALLOC_PARAMS_620)
        .ok_or(Error::Truncated)?;
    super::ga10x_gsp::zero(out);
    let n = request.len().min(CTXSHARE_ALLOC_PARAMS_620);
    super::ga10x_gsp::copy(&mut out[..n], &request[..n]);
    wr32(out, CTXSHARE_SUBCTX_ID_OFFSET, subctx_field)
}

// ---- channels (AMPERE_CHANNEL_GPFIFO_A) ----

/// `NV_CHANNEL_ALLOC_PARAMS` in 620 (alloc/alloc_channel.h:296-347, compiled): 376 bytes.
/// 620 added `hHandleVASpace` at +32, which moved every later field by 4 (8 after `userdOffset`'s
/// alignment) relative to 580.
pub mod channel_620 {
    pub const SIZE: usize = 376;
    pub const H_OBJECT_ERROR: usize = 0;
    pub const H_OBJECT_BUFFER: usize = 4;
    pub const GPFIFO_OFFSET: usize = 8;
    pub const GPFIFO_ENTRIES: usize = 16;
    pub const FLAGS: usize = 20;
    pub const H_CONTEXT_SHARE: usize = 24;
    pub const H_VA_SPACE: usize = 28;
    pub const H_HANDLE_VA_SPACE: usize = 32;
    pub const H_USERD_MEMORY: usize = 36;
    pub const USERD_OFFSET: usize = 72;
    pub const ENGINE_TYPE: usize = 136;
    pub const CID: usize = 140;
    pub const SUBDEVICE_ID: usize = 144;
    pub const H_OBJECT_ECC_ERROR: usize = 148;
    pub const INSTANCE_MEM: usize = 152;
    pub const USERD_MEM: usize = 176;
    pub const RAMFC_MEM: usize = 200;
    pub const MTHDBUF_MEM: usize = 224;
    pub const H_PHYS_CHANNEL_GROUP: usize = 248;
    pub const INTERNAL_FLAGS: usize = 252;
    pub const ERROR_NOTIFIER_MEM: usize = 256;
    pub const ECC_ERROR_NOTIFIER_MEM: usize = 280;
    pub const PROCESS_ID: usize = 304;
    pub const SUB_PROCESS_ID: usize = 308;
    /// The prefix the kernel side reads: everything up to `hObjectEccError` inclusive.
    pub const REQUEST_MIN: usize = 152;
}

/// `NVOS04_FLAGS` bits CPU-RM sets on a channel (alloc_channel.h:130-203).
pub const OS04_FLAGS_GROUP_CHANNEL_RUNQUEUE_SHIFT: u32 = 4;
pub const OS04_FLAGS_PRIVILEGED_CHANNEL: u32 = 1 << 5;
pub const OS04_FLAGS_USERD_INDEX_VALUE_SHIFT: u32 = 8;
pub const OS04_FLAGS_USERD_INDEX_FIXED: u32 = 1 << 11;
pub const OS04_FLAGS_USERD_INDEX_PAGE_VALUE_SHIFT: u32 = 12;
pub const OS04_FLAGS_USERD_INDEX_PAGE_FIXED: u32 = 1 << 21;

/// `NV_KERNELCHANNEL_ALLOC_INTERNALFLAGS` (g_kernel_channel_nvoc.h:173-202, the same in
/// 620.70.06): PRIVILEGE 1:0, ERROR_NOTIFIER_TYPE 3:2, ECC_ERROR_NOTIFIER_TYPE 5:4, GSP_OWNED 6,
/// UVM_OWNED 7, INTERNAL_TSG_ID 23:8, INTERNAL_TSG_ID_VALID 24.
pub const PRIVILEGE_USER: u32 = 0;
pub const PRIVILEGE_ADMIN: u32 = 1;
pub const PRIVILEGE_KERNEL: u32 = 2;
/// `ErrorNotifierType` (g_kernel_channel_nvoc.h:95-111).
pub const ERROR_NOTIFIER_NONE: u32 = 1;
/// A GPU-VA error context (`kchannelGetNotifierInfo`: a memory object in `ADDR_VIRTUAL` is taken
/// through its DMA mapping and typed CTXDMA, kernel_channel.c:1997-2043).
pub const ERROR_NOTIFIER_CTXDMA: u32 = 2;
pub const ERROR_NOTIFIER_MEMORY: u32 = 3;
pub const INTERNAL_TSG_ID_SHIFT: u32 = 8;
pub const INTERNAL_TSG_ID_VALID: u32 = 1 << 24;

/// What CPU-RM adds to a client's channel request before the GSP_RM_ALLOC
/// (`kchannelConstruct` + `_kchannelSendChannelAllocRpc`, kernel_channel.c:228-330, 605-650,
/// 2639-2850).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChannelInputs {
    pub chid: u32,
    pub instance: MemDescParams,
    pub ramfc: MemDescParams,
    pub userd: MemDescParams,
    pub mthdbuf: MemDescParams,
    pub error_notifier: Option<MemDescParams>,
    /// The error context is a GPU-VA object (a virtual memory handle mapped onto the notifier
    /// memory, as stock's CeUtils channel gives `hObjectError`, mem_utils_gm107.c:740-752 and
    /// 1142): its type is CTXDMA rather than MEMORY (`kchannelGetNotifierInfo`,
    /// kernel_channel.c:1997-2043; forwarded in internalFlags, :648-650).
    pub error_notifier_ctxdma: bool,
    pub ecc_error_notifier: Option<MemDescParams>,
    /// [`PRIVILEGE_USER`], [`PRIVILEGE_ADMIN`] or [`PRIVILEGE_KERNEL`].
    pub privilege: u32,
    pub process_id: u32,
    /// A channel without a channel group of its own (allocated under the device): CPU-RM wraps
    /// it in an internal TSG and tells GSP-RM its handle and id (kernel_channel.c:375-428,
    /// 2818-2828).
    pub internal_tsg: Option<(u32, u32)>,
}

fn put_memdesc(out: &mut [u8], at: usize, mem: &MemDescParams) -> Result<()> {
    wr64(out, at, mem.base)?;
    wr64(out, at + 8, mem.size)?;
    wr32(out, at + 16, mem.address_space)?;
    wr32(out, at + 20, mem.cache_attrib)
}

/// `NV_CHANNEL_ALLOC_PARAMS` as `_kchannelSendChannelAllocRpc` builds it for GSP-RM
/// (kernel_channel.c:2655-2832): from the request hObjectError, gpFifoOffset/Entries, flags,
/// hContextShare, hVASpace, engineType, subDeviceId, hObjectEccError, hUserdMemory[] and
/// userdOffset[] (not hObjectBuffer, cid, hHandleVASpace or the CC fields); the flags with
/// PRIVILEGED_CHANNEL for an admin / kernel channel (kernel_channel.c:300-315) and the ChID in
/// the USERD index fields (USERD_INDEX_FIXED 0, PAGE_FIXED 1, INDEX = ChID % 8, PAGE = ChID / 8);
/// the instance block, RAMFC, USERD, method buffer and notifier descriptors; internalFlags with
/// the notifier types (kernel_channel.c:645-653), the privilege and an internal TSG; ProcessID.
pub fn encode_channel_alloc_620(
    out: &mut [u8],
    request: &[u8],
    inputs: &ChannelInputs,
) -> Result<()> {
    use channel_620 as c;
    let out = out.get_mut(..c::SIZE).ok_or(Error::Truncated)?;
    if request.len() < c::REQUEST_MIN || inputs.chid >= 1 << 12 {
        return Err(Error::Truncated);
    }
    super::ga10x_gsp::zero(out);
    // hUserdMemory[8] ends at 68; userdOffset[] starts 8-aligned at 72 (the padding stays 0)
    for (start, end) in [
        (c::H_OBJECT_ERROR, c::H_OBJECT_BUFFER),
        (c::GPFIFO_OFFSET, c::H_HANDLE_VA_SPACE),
        (c::H_USERD_MEMORY, c::H_USERD_MEMORY + 32),
        (c::USERD_OFFSET, c::CID),
        (c::SUBDEVICE_ID, c::INSTANCE_MEM),
    ] {
        super::ga10x_gsp::copy(&mut out[start..end], &request[start..end]);
    }
    let mut flags = rd32(request, c::FLAGS)?;
    if inputs.privilege != PRIVILEGE_USER {
        flags |= OS04_FLAGS_PRIVILEGED_CHANNEL;
    }
    flags &= !(OS04_FLAGS_USERD_INDEX_FIXED
        | 7 << OS04_FLAGS_USERD_INDEX_VALUE_SHIFT
        | 0x1ff << OS04_FLAGS_USERD_INDEX_PAGE_VALUE_SHIFT);
    flags |= OS04_FLAGS_USERD_INDEX_PAGE_FIXED
        | (inputs.chid % 8) << OS04_FLAGS_USERD_INDEX_VALUE_SHIFT
        | (inputs.chid / 8) << OS04_FLAGS_USERD_INDEX_PAGE_VALUE_SHIFT;
    wr32(out, c::FLAGS, flags)?;
    put_memdesc(out, c::INSTANCE_MEM, &inputs.instance)?;
    put_memdesc(out, c::USERD_MEM, &inputs.userd)?;
    put_memdesc(out, c::RAMFC_MEM, &inputs.ramfc)?;
    put_memdesc(out, c::MTHDBUF_MEM, &inputs.mthdbuf)?;
    let notifier_type = |mem: &Option<MemDescParams>, ctxdma: bool| match (mem, ctxdma) {
        (None, _) => ERROR_NOTIFIER_NONE,
        (Some(_), true) => ERROR_NOTIFIER_CTXDMA,
        (Some(_), false) => ERROR_NOTIFIER_MEMORY,
    };
    let mut internal = (inputs.privilege & 3)
        | notifier_type(&inputs.error_notifier, inputs.error_notifier_ctxdma) << 2
        | notifier_type(&inputs.ecc_error_notifier, false) << 4;
    if let Some((handle, tsg_id)) = inputs.internal_tsg {
        if tsg_id > 0xffff {
            return Err(Error::BadLayout);
        }
        wr32(out, c::H_PHYS_CHANNEL_GROUP, handle)?;
        internal |= tsg_id << INTERNAL_TSG_ID_SHIFT | INTERNAL_TSG_ID_VALID;
    }
    wr32(out, c::INTERNAL_FLAGS, internal)?;
    if let Some(mem) = inputs.error_notifier {
        put_memdesc(out, c::ERROR_NOTIFIER_MEM, &mem)?;
    }
    if let Some(mem) = inputs.ecc_error_notifier {
        put_memdesc(out, c::ECC_ERROR_NOTIFIER_MEM, &mem)?;
    }
    wr32(out, c::PROCESS_ID, inputs.process_id)
}

/// The channel's runqueue (`NVOS04_FLAGS_GROUP_CHANNEL_RUNQUEUE`, 4:4) from its request flags.
pub fn channel_runqueue(request: &[u8]) -> u32 {
    rd32(request, channel_620::FLAGS)
        .map_or(0, |f| f >> OS04_FLAGS_GROUP_CHANNEL_RUNQUEUE_SHIFT & 1)
}

// ---- GR contexts ----

/// `NV2080_CTRL_CMD_GPU_PROMOTE_CTX` (ctrl2080gpu.h:906-955, compiled): engineType 0, hClient 4,
/// ChID 8, hChanClient 12, hObject 16, hVirtMemory 20, virtAddress 24, size 32, entryCount 40,
/// promoteEntry[16] at 48 of { gpuPhysAddr 0, gpuVirtAddr 8, size 16, physAttr 24, bufferId 28
/// (u16), bInitialize 30, bNonmapped 31 }; 560 bytes. ROUTE_TO_PHYSICAL.
pub const PROMOTE_CTX_CMD: u32 = 0x2080_012b;
pub const PROMOTE_CTX_PARAMS: usize = 560;
pub const PROMOTE_CTX_MAX_ENTRIES: usize = 16;
/// `NV2080_CTRL_CMD_GPU_EVICT_CTX` (20 bytes: engineType, hClient, ChID, hChanClient, hObject).
pub const EVICT_CTX_CMD: u32 = 0x2080_012c;
pub const EVICT_CTX_PARAMS: usize = 20;
/// `NVA06F_CTRL_CMD_STOP_CHANNEL` (1 byte: bImmediate).
pub const STOP_CHANNEL_CMD: u32 = 0xa06f_0112;
/// `NV2080_ENGINE_TYPE_GR0`.
pub const ENGINE_GR0: u32 = 1;

/// `NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_*` (ctrl2080gpu.h:884-897).
pub mod buffer_id {
    pub const MAIN: u16 = 0;
    pub const PM: u16 = 1;
    pub const PATCH: u16 = 2;
    pub const BUNDLE_CB: u16 = 3;
    pub const PAGEPOOL: u16 = 4;
    pub const ATTRIBUTE_CB: u16 = 5;
    pub const RTV_CB_GLOBAL: u16 = 6;
    pub const GFXP_POOL: u16 = 7;
    pub const GFXP_CTRL_BLK: u16 = 8;
    pub const FECS_EVENT: u16 = 9;
    pub const PRIV_ACCESS_MAP: u16 = 10;
    pub const UNRESTRICTED_PRIV_ACCESS_MAP: u16 = 11;
}

/// `NV2080_CTRL_GPU_INITIALIZE_CTX_*` physAttr as `kgrctxPrepareInitializeCtxBuffer` builds it
/// (kernel_graphics_context.c:1842-1871; ctrl2080gpu.h:1048-1055): APERTURE (1:0) VIDMEM 0 /
/// COH_SYS 1 (cached system memory) / NCOH_SYS 2, GPU_CACHEABLE (2:2) NO.
pub const PHYS_ATTR_VIDMEM: u32 = 1 << 2;
pub const PHYS_ATTR_COH_SYS: u32 = 1 | 1 << 2;

/// One `NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ENTRY`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PromoteEntry {
    pub phys: u64,
    pub virt: u64,
    pub size: u64,
    pub phys_attr: u32,
    pub buffer_id: u16,
    pub initialize: bool,
    pub nonmapped: bool,
}

impl PromoteEntry {
    /// An entry that only initializes a buffer's physical copy (`kgrctxPrepareInitializeCtxBuffer`:
    /// gpuPhysAddr, size, physAttr, bufferId, bInitialize, bNonmapped).
    pub const fn initialize(buffer_id: u16, phys: u64, size: u64, sysmem: bool) -> Self {
        Self {
            phys,
            virt: 0,
            size,
            phys_attr: if sysmem {
                PHYS_ATTR_COH_SYS
            } else {
                PHYS_ATTR_VIDMEM
            },
            buffer_id,
            initialize: true,
            nonmapped: true,
        }
    }
}

/// `NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS` as `kgrobjPromoteContext` sends it
/// (kernel_graphics_object.c:120-133): engineType, hChanClient = the object's client, hObject =
/// its channel (hClient and ChID stay 0), the entries.
pub fn encode_promote_ctx(
    out: &mut [u8],
    engine_type: u32,
    chan_client: u32,
    channel: u32,
    entries: &[PromoteEntry],
) -> Result<()> {
    let out = out.get_mut(..PROMOTE_CTX_PARAMS).ok_or(Error::Truncated)?;
    if entries.len() > PROMOTE_CTX_MAX_ENTRIES {
        return Err(Error::Truncated);
    }
    super::ga10x_gsp::zero(out);
    for (i, e) in entries.iter().enumerate() {
        encode_promote_entry(out, i, e)?;
    }
    encode_promote_header(out, engine_type, chan_client, channel, entries.len())
}

/// The fixed part of `NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS` (engineType 0, hChanClient 12, hObject 16, entryCount 40),
/// for a block whose entries [`encode_promote_entry`] wrote (the rest zero).
pub fn encode_promote_header(
    out: &mut [u8],
    engine_type: u32,
    chan_client: u32,
    channel: u32,
    count: usize,
) -> Result<()> {
    if count > PROMOTE_CTX_MAX_ENTRIES || out.len() < PROMOTE_CTX_PARAMS {
        return Err(Error::Truncated);
    }
    wr32(out, 0, engine_type)?;
    wr32(out, 12, chan_client)?;
    wr32(out, 16, channel)?;
    wr32(out, 40, count as u32)
}

/// Entry `index` of `NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS` (`promoteEntry[]` at 48, 32 bytes each: gpuPhysAddr,
/// gpuVirtAddr, size, physAttr, bufferId, bInitialize, bNonmapped).
pub fn encode_promote_entry(out: &mut [u8], index: usize, e: &PromoteEntry) -> Result<()> {
    if index >= PROMOTE_CTX_MAX_ENTRIES || out.len() < PROMOTE_CTX_PARAMS {
        return Err(Error::Truncated);
    }
    let at = 48 + 32 * index;
    wr64(out, at, e.phys)?;
    wr64(out, at + 8, e.virt)?;
    wr64(out, at + 16, e.size)?;
    wr32(out, at + 24, e.phys_attr)?;
    wr16(out, at + 28, e.buffer_id)?;
    wr8(out, at + 30, u8::from(e.initialize))?;
    wr8(out, at + 31, u8::from(e.nonmapped))
}

/// `NV2080_CTRL_CMD_GPU_GET_CONSTRUCTED_FALCON_INFO` (ctrl2080gpu.h:2044-2085, 620.73.04):
/// `numConstructedFalcons` (u32 @ 0) + `constructedFalconsList[64]` (20 bytes each: `engDesc` 0,
/// `ctxAttr` 4, `ctxBufferSize` 8, `addrSpaceList` 12, `registerBase` 16) = 1284 (`0x504`) bytes.
pub const GET_CONSTRUCTED_FALCON_INFO_CMD: u32 = 0x2080_01b0;
pub const GET_CONSTRUCTED_FALCON_INFO_PARAMS: usize = 0x504;
pub const MAX_CONSTRUCTED_FALCONS: usize = 64;

/// Dedicated high GPU VA region for kernel-mapped falcon context buffers (`kflcnAllocContext_IMPL`,
/// `kernel_falcon.c:218-295`), well clear of user/CUDA/UVM VAs and the 512 MiB split-VAS server window.
pub const FLCN_CTX_VA_BASE: u64 = 0xf8_0000_0000;
pub const FLCN_CTX_VA_STRIDE: u64 = 0x10_0000;

/// `NV0080_CTRL_CMD_GPU_GET_CLASSLIST` (v1, 16 B + user pointer) and its flat V2 counterpart
/// `NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2` (`0x0080_0292`, 804 B = `numClasses` + `classList[200]`,
/// `ctrl0080gpu.h:504-518`).
pub const CLASS_LIST_V1_CMD: u32 = 0x0080_0201;
pub const CLASS_LIST_V2_CMD: u32 = 0x0080_0292;
pub const CLASS_LIST_MAX: usize = 200;
pub const CLASS_LIST_V2_PARAMS: usize = 4 + 4 * CLASS_LIST_MAX;

/// `NV0080_CTRL_CMD_NVENC_GET_CAPS` / `_V2` (`ctrl0080nvenc.h:59-93`, `NV0080_CTRL_NVENC_CAPS_TBL_SIZE = 6`).
pub const NVENC_GET_CAPS_CMD: u32 = 0x0080_1b01;
pub const NVENC_GET_CAPS_V2_CMD: u32 = 0x0080_1b02;
pub const NVENC_CAPS_TBL_SIZE: usize = 6;
pub const NVENC_GET_CAPS_V2_PARAMS: usize = 12;

/// `NV0080_CTRL_CMD_BSP_GET_CAPS` / `_V2` (`ctrl0080nvdec.h:62-115`, `NV0080_CTRL_BSP_CAPS_TBL_SIZE = 8`).
pub const BSP_GET_CAPS_CMD: u32 = 0x0080_1c01;
pub const BSP_GET_CAPS_V2_CMD: u32 = 0x0080_1c02;
pub const BSP_CAPS_TBL_SIZE: usize = 8;
pub const BSP_GET_CAPS_V2_PARAMS: usize = 12;

/// `NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS` for a kernel-mapped falcon context buffer
/// (`kflcnAllocContext_IMPL`, `kernel_falcon.c:258-295`): `entryCount = 0`, `virtAddress = va`,
/// `size = ctx_size`.
pub fn encode_falcon_promote_ctx_mapped(
    out: &mut [u8],
    engine_type: u32,
    client: u32,
    chid: u32,
    channel: u32,
    va: u64,
    ctx_size: u64,
) -> Result<()> {
    let out = out.get_mut(..PROMOTE_CTX_PARAMS).ok_or(Error::Truncated)?;
    super::ga10x_gsp::zero(out);
    wr32(out, 0, engine_type)?;
    wr32(out, 4, client)?;
    wr32(out, 8, chid)?;
    wr32(out, 12, client)?;
    wr32(out, 16, channel)?;
    wr64(out, 24, va)?;
    wr64(out, 32, ctx_size)?;
    wr32(out, 40, 0)
}

/// `NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS` for an externally-owned VA space falcon context buffer
/// (non-mapped VRAM entry, `entryCount = 1`).
#[allow(clippy::too_many_arguments)]
pub fn encode_falcon_promote_ctx_nonmapped(
    out: &mut [u8],
    engine_type: u32,
    client: u32,
    chid: u32,
    channel: u32,
    pa: u64,
    alloc_size: u64,
    ctx_size: u64,
) -> Result<()> {
    let entry = PromoteEntry::initialize(buffer_id::MAIN, pa, alloc_size, false);
    encode_promote_ctx(out, engine_type, client, channel, &[entry])?;
    wr32(out, 4, client)?;
    wr32(out, 8, chid)?;
    wr64(out, 32, ctx_size)
}

/// Translates a `GET_CLASSLIST_V2` (`0x0080_0292`) reply into a v1 `GET_CLASSLIST` (`0x0080_0201`)
/// parameter block and nested class-ID array matching `gpuGetClassList_IMPL`
/// (`gpu_resource_desc.c:314-334`):
/// - `classList == 0`: writes `numClasses = total` and returns `Ok(0)`.
/// - `classList != 0`: copies `min(cap, total)` u32 class IDs into `nested`; if `cap < total`,
///   returns `Ok(NV_ERR_INVALID_PARAM_STRUCT)` (`0x3a`) without overwriting `numClasses`, else
///   writes `numClasses = total` and returns `Ok(0)`.
pub fn translate_class_list_v1(
    v1_params: &mut [u8],
    nested: &mut [u8],
    v2_reply: &[u8],
) -> Result<u32> {
    const ST_INVALID_PARAM_STRUCT: u32 = 0x3a;
    if v1_params.len() < 16 || v2_reply.len() < CLASS_LIST_V2_PARAMS {
        return Err(Error::Truncated);
    }
    let total = (rd32(v2_reply, 0)? as usize).min(CLASS_LIST_MAX);
    let ptr_lo = rd32(v1_params, 8)?;
    let ptr_hi = rd32(v1_params, 12)?;
    if ptr_lo == 0 && ptr_hi == 0 {
        wr32(v1_params, 0, total as u32)?;
        return Ok(0);
    }
    let cap = rd32(v1_params, 0)? as usize;
    let copy_n = total.min(cap).min(nested.len() / 4);
    for i in 0..copy_n {
        let cls = rd32(v2_reply, 4 + i * 4)?;
        wr32(nested, i * 4, cls)?;
    }
    if cap < total || nested.len() < total * 4 {
        return Ok(ST_INVALID_PARAM_STRUCT);
    }
    wr32(v1_params, 0, total as u32)?;
    Ok(0)
}

/// `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO` (ctrl2080internal.h:539-558):
/// for each of 8 GR engines, `engine[0x1a]` of { size, alignment } (8 bytes each), 1664 bytes.
pub const CTX_BUFFERS_INFO_CMD: u32 = 0x2080_0a32;
pub const CTX_BUFFERS_INFO_PARAMS: usize = 1664;
/// `NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID_*` (ctrl0080fifo.h:122-148).
pub mod ctx_engine {
    pub const GRAPHICS: usize = 0x00;
    pub const GRAPHICS_PM: usize = 0x09;
    pub const GRAPHICS_PATCH: usize = 0x10;
    pub const GRAPHICS_BUNDLE_CB: usize = 0x11;
    pub const GRAPHICS_PAGEPOOL_GLOBAL: usize = 0x12;
    pub const GRAPHICS_ATTRIBUTE_CB: usize = 0x13;
    pub const GRAPHICS_RTV_CB_GLOBAL: usize = 0x14;
    pub const GRAPHICS_FECS_EVENT: usize = 0x17;
    pub const GRAPHICS_PRIV_ACCESS_MAP: usize = 0x18;
    pub const COUNT: usize = 0x1a;
}

/// `NV2080_CTRL_GR_INFO_INDEX_MAX_SUBCONTEXT_COUNT` (ctrl0080gr.h:146).
pub const GR_INFO_INDEX_MAX_SUBCONTEXT_COUNT: usize = 0x2c;
/// `NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_GPCS` (ctrl0080gr.h:122 of 620.73.04; ctrl2080gr.h:224).
pub const GR_INFO_INDEX_LITTER_NUM_GPCS: usize = 0x14;
/// `NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_TPC_PER_GPC` (ctrl0080gr.h:125 of 620.73.04; ctrl2080gr.h:227).
pub const GR_INFO_INDEX_LITTER_NUM_TPC_PER_GPC: usize = 0x17;

/// The main context buffer of a channel group: `kgraphicsGetMainCtxBufferSize` with the
/// per-subcontext headers (kernel_graphics.c:1749-1781): the GRAPHICS size rounded up to 4 KiB,
/// then one 4 KiB header per subcontext (AD102 supports them: g_kernel_graphics_nvoc.c:256-261).
pub const fn main_ctx_buffer_size(graphics: u32, max_subctx: u32) -> u64 {
    align_up(graphics as u64, 0x1000) + 0x1000 * max_subctx as u64
}

/// One context buffer as `kgrctxFillCtxBufferInfo` describes it (kernel_graphics_context.c:
/// 389-450): its PROMOTE_CTX id, size and alignment (at least the 4 KiB page the kernel side maps
/// it with).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CtxBuffer {
    pub id: u16,
    pub size: u64,
    pub alignment: u64,
}

/// `NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_SIZE` (`subdeviceCtrlCmdKGrGetCtxBufferSize`,
/// kernel_graphics.c:4198-4296): the buffers sorted by descending alignment, as
/// `kgrctxGetCtxBufferInfo` leaves them (a stable exchange sort, kernel_graphics_context.c:
/// 972-990), then summed with each buffer rounded up to its alignment and one alignment added
/// whenever it changes, so a window of that size at any base fits every buffer placed in order.
pub fn ctx_buffer_total(buffers: &mut [CtxBuffer]) -> Option<u64> {
    // insertion sort: stable, like the exchange sort (no allocation, no recursion)
    for i in 1..buffers.len() {
        let mut j = i;
        while j > 0 && buffers[j - 1].alignment < buffers[j].alignment {
            buffers.swap(j - 1, j);
            j -= 1;
        }
    }
    let mut total = 0u64;
    let mut previous = 0u64;
    for b in buffers.iter() {
        if b.alignment != previous {
            total = total.checked_add(b.alignment)?;
            previous = b.alignment;
        }
        let size = if b.alignment != 0 {
            b.size.checked_next_multiple_of(b.alignment)?
        } else {
            b.size
        };
        total = total.checked_add(size)?;
    }
    Some(total)
}

/// `NV2080_CTRL_GR_GET_CTX_BUFFER_SIZE_PARAMS`: hChannel 0, totalBufferSize 8 (16 bytes).
pub const CTX_BUFFER_SIZE_CMD: u32 = 0x2080_1218;
pub const CTX_BUFFER_SIZE_PARAMS: usize = 16;

// ---- controls CPU-RM answers ----

/// `NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN` (4 bytes: workSubmitToken).
pub const WORK_SUBMIT_TOKEN_CMD: u32 = 0xc36f_0108;
/// `kfifoGenerateWorkSubmitTokenHal_GA100` (kernel_fifo_ga100.c:157-215): `NV_CTRL_VF_DOORBELL`
/// RUNLIST_ID (22:16) | VECTOR (11:0) = ChID (ampere/ga100/dev_ctrl.h:26-27).
pub const fn work_submit_token(runlist: u32, chid: u32) -> u32 {
    (runlist & 0x7f) << 16 | (chid & 0xfff)
}
/// `NV_CHANNELGPFIFO_NOTIFICATION_TYPE_ERROR` / `_WORK_SUBMIT_TOKEN` (nvos.h:2867-2868): the
/// `NvNotification` slots of a channel's error notifier.
pub const NOTIFICATION_ERROR: u64 = 0;
pub const NOTIFICATION_WORK_SUBMIT_TOKEN: u64 = 1;
/// `NvNotification` (nvgputypes.h, compiled): timeStamp.nanoseconds[2] 0, info32 8, info16 12,
/// status 14.
pub const NV_NOTIFICATION_BYTES: usize = 16;
/// `kchannelNotifyWorkSubmitToken` status (kernel_channel.c:4306-4313): IN_PROGRESS (15:15) and
/// VALUE (14:0) all ones.
pub const WORK_SUBMIT_TOKEN_STATUS: u16 = 0xffff;
/// `krcErrorSetNotifier` status (kernel_rc_notification.c:330-336).
pub const RC_NOTIFIER_STATUS: u16 = 0xffff;

/// One `NvNotification` as `notifyFillNvNotification` writes it (method_notification.c:158-190):
/// timeStamp.nanoseconds[0] = the time's high word, [1] = its low word, info32, info16, status.
/// The caller writes it with `status` last (it is what a waiter polls).
pub fn nv_notification(
    time: u64,
    info32: u32,
    info16: u16,
    status: u16,
) -> [u8; NV_NOTIFICATION_BYTES] {
    let mut n = [0u8; NV_NOTIFICATION_BYTES];
    // in bounds by construction
    let _ = wr32(&mut n, 0, (time >> 32) as u32);
    let _ = wr32(&mut n, 4, time as u32);
    let _ = wr32(&mut n, 8, info32);
    let _ = wr16(&mut n, 12, info16);
    let _ = wr16(&mut n, 14, status);
    n
}

/// `NV906F_CTRL_CMD_GET_CLASS_ENGINEID` (16 bytes: hObject, classEngineID, classID, engineID).
pub const CLASS_ENGINEID_CMD: u32 = 0x906f_0101;
pub const CLASS_ENGINEID_PARAMS: usize = 16;

/// `kchannelCtrlCmdGetClassEngineid` (kernel_channel.c:2946-3010) with
/// `kchannelGetClassEngineID_GM107` (kernel_channel_gm107.c:51-88): classEngineID =
/// `NV906F_SET_OBJECT_NVCLASS` (15:0) of the class, classID = the class, engineID = the object's
/// `NV2080_ENGINE_TYPE`.
pub fn encode_class_engine_id(out: &mut [u8], object: u32, class: u32, engine: u32) -> Result<()> {
    let out = out
        .get_mut(..CLASS_ENGINEID_PARAMS)
        .ok_or(Error::Truncated)?;
    wr32(out, 0, object)?;
    wr32(out, 4, class & 0xffff)?;
    wr32(out, 8, class)?;
    wr32(out, 12, engine)
}

/// `NV0080_CTRL_CMD_FIFO_GET_CHANNELLIST` (24 bytes: numChannels, pChannelHandleList,
/// pChannelList): its lists are behind user pointers.
pub const CHANNEL_LIST_CMD: u32 = 0x0080_170d;

/// `NVA06F_CTRL_CMD_GET_CONTEXT_ID` (ctrla06fgpfifo.h:254-260; 4 bytes: contextId):
/// `kchannelCtrlCmdGetContextId` answers CPU-RM's own cid of the channel (kernel_channel.c:
/// 2935-2943), the one the allocation returned (`kchannelConstruct`, 226-229).
pub const GET_CONTEXT_ID_CMD: u32 = 0xa06f_0113;
/// `NVA06F_CTRL_CMD_SET_ERROR_NOTIFIER` (ctrla06fgpfifo.h:115-121; 1 byte:
/// bNotifyEachChannelInTSG): `kchannelCtrlCmdSetErrorNotifier` (kernel_channel.c:3161-3186) writes
/// the notifiers itself (`krcErrorSetNotifier` with ROBUST_CHANNEL_GR_EXCEPTION and the
/// channel's engine; every channel of the group with the flag set, as subcontexts exist).
pub const SET_ERROR_NOTIFIER_CMD: u32 = 0xa06f_0108;
/// `ROBUST_CHANNEL_GR_EXCEPTION` (nverror.h:37).
pub const ROBUST_CHANNEL_GR_EXCEPTION: u32 = 13;
/// `NVC36F_CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX` (ctrlc36f.h:132-138; 4 bytes:
/// index): "Notification is done in CPU-RM, so RPC is not made to FW-RM" (kernel_channel.c:
/// 3388-3413); the work-submit token then goes to that `NvNotification` of the error notifier.
pub const SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX_CMD: u32 = 0xc36f_010a;

/// `kchannelUpdateWorkSubmitTokenNotifIndex` (kernel_channel.c:4198-4284) for an error notifier
/// that is a memory object of `notifier_length` bytes (`None`: the channel has none): the new
/// work-submit slot, or the status stock fails with. The error slot is refused, then an index whose
/// `NvNotification` would end past the memory (OUT_OF_RANGE), then a missing notifier
/// (OBJECT_NOT_FOUND from `memGetByHandleAndDevice` and `ctxdmaGetByHandle`).
pub fn work_submit_notif_index(
    index: u32,
    notifier_length: Option<u64>,
) -> core::result::Result<u32, u32> {
    const INVALID_ARGUMENT: u32 = 0x1f;
    const OBJECT_NOT_FOUND: u32 = 0x57;
    const OUT_OF_RANGE: u32 = 0x5b;
    if u64::from(index) == NOTIFICATION_ERROR {
        return Err(INVALID_ARGUMENT);
    }
    // (index + 1) < index: the NvU32 sum wraps
    let Some(slots) = index.checked_add(1) else {
        return Err(OUT_OF_RANGE);
    };
    let needed = u64::from(slots) * NV_NOTIFICATION_BYTES as u64;
    match notifier_length {
        None => Err(OBJECT_NOT_FOUND),
        Some(length) if length < needed => Err(OUT_OF_RANGE),
        Some(_) => Ok(index),
    }
}

// ---- the device info table ----

/// `NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE` in 620 (ctrl2080fifo.h:515-556, compiled):
/// baseIndex 0, numEntries 4, bMore 8, entries[32] at 12 of 108 bytes { engineData[18] 0,
/// pbdmaIds[2] 72, pbdmaFaultIds[2] 80, numPbdmas 88, engineName[16] 92 }: 3468 bytes. 580 had
/// engineData[16] (100-byte entries).
pub const DEVICE_INFO_TABLE_CMD: u32 = 0x2080_1112;
pub const DEVICE_INFO_TABLE_PARAMS_620: usize = 3468;
pub const DEVICE_INFO_ENTRY_620: usize = 108;
pub const DEVICE_INFO_ENTRIES: usize = 32;
/// `ENGINE_INFO_TYPE_RM_ENGINE_TYPE` / `_RUNLIST` (engine_info.h:43-49).
const ENGINE_DATA_RM_ENGINE_TYPE: usize = 2;
const ENGINE_DATA_RUNLIST: usize = 3;

/// `ENGINE_INFO_TYPE_RUNLIST_PRI_BASE` / `_CHRAM_PRI_BASE` (engine_info.h:76, 96: indices 11 and 14 of `engineData`).
const ENGINE_DATA_RUNLIST_PRI_BASE: usize = 11;
const ENGINE_DATA_CHRAM_PRI_BASE: usize = 14;

/// One engine of the device info table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceInfoEngine {
    pub rm_engine_type: u32,
    pub runlist: u32,
    pub pbdma: [u32; 2],
    pub num_pbdmas: u32,
    /// The engine's runlist registers and channel RAM (Ampere+), read for the non-replayable fault path's CHRAM
    /// clear and doorbell (managed plan S4a; nv_gpu_ops.c:10618-10660).
    pub runlist_pri_base: u32,
    pub chram_pri_base: u32,
}

/// (numEntries, bMore) of a 620 device-info answer.
pub fn device_info_header(params: &[u8]) -> Option<(usize, bool)> {
    let n = rd32(params, 4).ok()? as usize;
    let more = super::ga10x_gsp::rd8(params, 8).ok()? != 0;
    Some((n.min(DEVICE_INFO_ENTRIES), more))
}

/// Entry `index` of a 620 device-info answer.
pub fn device_info_entry(params: &[u8], index: usize) -> Option<DeviceInfoEngine> {
    if index >= DEVICE_INFO_ENTRIES {
        return None;
    }
    let at = 12 + DEVICE_INFO_ENTRY_620 * index;
    Some(DeviceInfoEngine {
        rm_engine_type: rd32(params, at + 4 * ENGINE_DATA_RM_ENGINE_TYPE).ok()?,
        runlist: rd32(params, at + 4 * ENGINE_DATA_RUNLIST).ok()?,
        pbdma: [rd32(params, at + 72).ok()?, rd32(params, at + 76).ok()?],
        num_pbdmas: rd32(params, at + 88).ok()?,
        runlist_pri_base: rd32(params, at + 4 * ENGINE_DATA_RUNLIST_PRI_BASE).ok()?,
        chram_pri_base: rd32(params, at + 4 * ENGINE_DATA_CHRAM_PRI_BASE).ok()?,
    })
}

/// `RM_ENGINE_TYPE_COPY0..COPY19` (gpu_engine_type.h:43-62); the same numbers as
/// `NV2080_ENGINE_TYPE_COPY0..9`.
pub const fn is_copy_engine(rm_engine_type: u32) -> bool {
    rm_engine_type >= 0x09 && rm_engine_type <= 0x1c
}

/// The copy engine a copy object on a GR channel runs on (`chandesConstruct`'s GRCE case,
/// channel_descendant.c:131-145): the partner of `gr` for the channel's runqueue,
/// `kfifoGetEnginePartnerList_GM107` (kernel_fifo_gm107.c:940-1038): the engine on `gr`'s
/// runlist, other than `gr`, whose PBDMAs include `gr`'s PBDMA of that runqueue. Only copy
/// engines are considered (the GRCE case needs one). `None` unless exactly one engine
/// qualifies: stock fails the allocation with INVALID_STATE otherwise
/// (`NV_ASSERT_OR_RETURN(partnerParams.numPartners == 1, ...)`, channel_descendant.c:143).
pub fn grce_partner(engines: &[DeviceInfoEngine], gr: u32, runqueue: u32) -> Option<u32> {
    let src = engines.iter().find(|e| e.rm_engine_type == gr)?;
    if runqueue >= 2 || runqueue >= src.num_pbdmas {
        return None;
    }
    let pbdma = src.pbdma[runqueue as usize];
    let mut partners = engines.iter().filter(|e| {
        e.rm_engine_type != gr
            && is_copy_engine(e.rm_engine_type)
            && e.runlist == src.runlist
            && e.pbdma[..(e.num_pbdmas.min(2) as usize)].contains(&pbdma)
    });
    let first = partners.next()?;
    if partners.next().is_some() {
        return None;
    }
    Some(first.rm_engine_type)
}

/// `RM_ENGINE_TYPE_IS_GR` (gpu_engine_type.h:164-165, GR0..GR7 = 1..8); `NV2080_ENGINE_TYPE_IS_GR`
/// (cl2080_notification.h:288-296, 423) uses the same numbers.
pub const fn is_gr_engine(rm_engine_type: u32) -> bool {
    rm_engine_type >= 0x01 && rm_engine_type <= 0x08
}

/// `ceIsCeGrce` (kernel_ce_shared.c:38-136) on a GPU without a GRCE mask register: AD102's
/// `kceGetGrceMaskReg` is the NOT_SUPPORTED stub (g_kernel_ce_nvoc.c:862-871,
/// g_kernel_ce_nvoc.h:1110-1112), so stock asks `kfifoGetEnginePartnerList_GM107`
/// (g_kernel_fifo_nvoc.c:663-671; kernel_fifo_gm107.c:940-1038) for the partners of `ce` at
/// runqueue 0 (the zeroed params, kernel_ce_shared.c:40, 85-89): the engines on `ce`'s runlist
/// whose PBDMA list contains `ce`'s first PBDMA, other than `ce`. `ce` is a GRCE iff a partner is
/// a GR engine (kernel_ce_shared.c:126-133). When that lookup fails (`ce` missing from the table
/// or without a PBDMA, kernel_fifo_gm107.c:963-981) stock falls back to every engine of the
/// engine table except `ce` (kernel_ce_shared.c:90-124), which is a GRCE answer whenever a GR
/// engine exists. Stock lists only engines with classes (kernel_fifo_gm107.c:994-1001); a GR
/// engine always has some, so the device info table stands in for both lists. Not a copy engine:
/// false (kernel_ce_shared.c:46).
pub fn ce_is_grce(engines: &[DeviceInfoEngine], ce: u32) -> bool {
    if !is_copy_engine(ce) {
        return false;
    }
    let src = engines
        .iter()
        .find(|e| e.rm_engine_type == ce)
        .filter(|e| e.num_pbdmas >= 1);
    match src {
        Some(src) => {
            let pbdma = src.pbdma[0];
            engines.iter().any(|e| {
                e.rm_engine_type != ce
                    && is_gr_engine(e.rm_engine_type)
                    && e.runlist == src.runlist
                    && e.pbdma[..(e.num_pbdmas.min(2) as usize)].contains(&pbdma)
            })
        }
        None => engines
            .iter()
            .any(|e| e.rm_engine_type != ce && is_gr_engine(e.rm_engine_type)),
    }
}

// ---- events ----

/// `NV01_EVENT_CLIENT_RM` (nvos.h:445): set on the notify index of an event CPU-RM forwards
/// (`NV_RM_RPC_ALLOC_EVENT`, rpc.h:332-360), so GSP-RM posts it back as `POST_EVENT`.
pub const EVENT_CLIENT_RM: u32 = 0x0400_0000;
/// `NV0005_ALLOC_PARAMETERS` (cl0005.h:40-47, compiled): hParentClient 0, hSrcResource 4,
/// hClass 8, notifyIndex 12, data 16 (NvP64); 24 bytes.
pub const EVENT_ALLOC_PARAMS: usize = 24;

/// The event GSP-RM gets (`NV_RM_RPC_ALLOC_EVENT` on a firmware client, rpc.h:340-352):
/// hParentClient, hClass, notifyIndex | CLIENT_RM, data 0. hSrcResource is left 0; GSP-RM's
/// `rmapiFixupAllocParams` sets it to the parent (rmapi_specific.c:68).
pub fn encode_event_alloc(
    out: &mut [u8],
    parent_client: u32,
    class: u32,
    notify_index: u32,
) -> Result<()> {
    let out = out.get_mut(..EVENT_ALLOC_PARAMS).ok_or(Error::Truncated)?;
    super::ga10x_gsp::zero(out);
    wr32(out, 0, parent_client)?;
    wr32(out, 8, class)?;
    wr32(out, 12, notify_index | EVENT_CLIENT_RM)
}

/// `rpc_post_event_v17_00` (g_rpc-structures.h:1584-1595, compiled): hClient 0, hEvent 4,
/// notifyIndex 8, data 12, info16 16, status 20, eventDataSize 24, bNotifyList 28, eventData 29.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PostEvent {
    pub client: u32,
    pub event: u32,
    pub notify_index: u32,
    pub data: u32,
    pub info16: u16,
    pub status: u32,
    pub event_data_size: u32,
    pub notify_list: bool,
}

pub fn decode_post_event(payload: &[u8]) -> Option<PostEvent> {
    Some(PostEvent {
        client: rd32(payload, 0).ok()?,
        event: rd32(payload, 4).ok()?,
        notify_index: rd32(payload, 8).ok()?,
        data: rd32(payload, 12).ok()?,
        info16: super::ga10x_gsp::rd16(payload, 16).ok()?,
        status: rd32(payload, 20).ok()?,
        event_data_size: rd32(payload, 24).ok()?,
        notify_list: super::ga10x_gsp::rd8(payload, 28).ok()? != 0,
    })
}

/// `rpc_rc_triggered_v17_02` (g_rpc-structures.h:1599-1619, compiled): nv2080EngineType 0,
/// chid 4, gfid 8, exceptLevel 12, exceptType 16, scope 20, partitionAttributionId 24,
/// mmuFaultAddrLo 28, rcChannelInfoType 44, instblkAddrLo 48, instblkAddrHi 52, instblkAperture
/// 56, bHangDebugDumpStaged 60, rcJournalBufferSize 64; 68 bytes before the journal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RcTriggered {
    pub engine: u32,
    pub chid: u32,
    pub gfid: u32,
    pub except_level: u32,
    pub except_type: u32,
    /// `RC_NOTIFIER_SCOPE_CHANNEL` 0 / `_TSG` 1 (g_kernel_rc_nvoc.h:71-72).
    pub scope: u32,
    /// `RC_CHANNEL_INFO_TYPE_CHANNEL_INFO` 0: `chid` names the channel; else the instance block.
    pub info_type: u32,
    pub instblk: u64,
}

pub const RC_SCOPE_TSG: u32 = 1;
/// `RC_CHANNEL_INFO_TYPE_CHANNEL_INFO` (rc_channel_info.h:28-32): the RC names its channel by ChID; any
/// other value (`_INSTBLK`) by instance block.
pub const RC_CHANNEL_INFO_TYPE_CHANNEL_INFO: u32 = 0;

impl RcTriggered {
    /// Whether the RC names the channel with ChID `chid` and instance block `inst`, as `_kgspRpcRCTriggered`
    /// finds its channel (kernel_gsp.c:847-866): by ChID (`kfifoChidMgrGetKernelChannel`) for
    /// RC_CHANNEL_INFO_TYPE_CHANNEL_INFO, else by instance-block address
    /// (`kfifoConvertInstToKernelChannel_HAL`). 0 stands for none in either: ChID 0 is GSP-RM's and no
    /// instance block is at 0, so a kernel channel that has neither yet is never named.
    pub fn names(&self, chid: u32, inst: u64) -> bool {
        if self.info_type == RC_CHANNEL_INFO_TYPE_CHANNEL_INFO {
            chid != 0 && self.chid == chid
        } else {
            inst != 0 && self.instblk == inst
        }
    }
}

pub fn decode_rc_triggered(payload: &[u8]) -> Option<RcTriggered> {
    if payload.len() < 68 {
        return None;
    }
    Some(RcTriggered {
        engine: rd32(payload, 0).ok()?,
        chid: rd32(payload, 4).ok()?,
        gfid: rd32(payload, 8).ok()?,
        except_level: rd32(payload, 12).ok()?,
        except_type: rd32(payload, 16).ok()?,
        scope: rd32(payload, 20).ok()?,
        info_type: rd32(payload, 44).ok()?,
        instblk: u64::from(rd32(payload, 48).ok()?) | u64::from(rd32(payload, 52).ok()?) << 32,
    })
}

/// `NV2080_NOTIFIERS_RC_ERROR` (cl2080_notification.h:74): the subdevice notifier
/// `krcErrorNotifyClients_KERNEL` posts on a channel error (kernel_rc_notification.c:533-561).
pub const NV2080_NOTIFIERS_RC_ERROR: u32 = 37;

// ---- a subdevice's notification actions ----

/// `NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION` (ctrl2080event.h:83-95; 20 bytes: event, action,
/// bNotifyState, info32, info16).
pub const SET_NOTIFICATION_CMD: u32 = 0x2080_0301;
pub const SET_NOTIFICATION_PARAMS: usize = 20;
/// `NV2080_NOTIFIERS_MAXCOUNT` and `NV2080_NOTIFIERS_TIMER` (cl2080_notification.h:245, 47).
pub const NOTIFIERS_MAXCOUNT: u32 = 204;
pub const NOTIFIERS_TIMER: u32 = 11;
/// `NV2080_CTRL_EVENT_SET_NOTIFICATION_ACTION_*` (ctrl2080event.h:92-94).
pub const NOTIFY_ACTION_DISABLE: u32 = 0;
pub const NOTIFY_ACTION_SINGLE: u32 = 1;
pub const NOTIFY_ACTION_REPEAT: u32 = 2;

/// `Subdevice::notifyActions[NV2080_NOTIFIERS_MAXCOUNT]`: DISABLE (the default), SINGLE or
/// REPEAT per notifier, as bits. `gpuNotifySubDeviceEvent` posts a subdevice's events of a
/// notifier only when its action is not DISABLE, and a SINGLE one goes back to DISABLE once it
/// fired (gpu_rmapi.c:703-727).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NotifyActions {
    single: [u64; 4],
    repeat: [u64; 4],
}

impl NotifyActions {
    pub const NONE: Self = Self {
        single: [0; 4],
        repeat: [0; 4],
    };

    fn bit(index: u32) -> Option<(usize, u64)> {
        (index < NOTIFIERS_MAXCOUNT).then(|| ((index / 64) as usize, 1u64 << (index % 64)))
    }

    /// The action of notifier `index` (DISABLE for one that does not exist).
    pub fn get(&self, index: u32) -> u32 {
        match Self::bit(index) {
            Some((w, b)) if self.single[w] & b != 0 => NOTIFY_ACTION_SINGLE,
            Some((w, b)) if self.repeat[w] & b != 0 => NOTIFY_ACTION_REPEAT,
            _ => NOTIFY_ACTION_DISABLE,
        }
    }

    /// Notifier `index` gets `action` (SINGLE or REPEAT; anything else disables it).
    pub fn put(&mut self, index: u32, action: u32) {
        if let Some((w, b)) = Self::bit(index) {
            self.single[w] &= !b;
            self.repeat[w] &= !b;
            match action {
                NOTIFY_ACTION_SINGLE => self.single[w] |= b,
                NOTIFY_ACTION_REPEAT => self.repeat[w] |= b,
                _ => {}
            }
        }
    }

    /// Every notifier is DISABLE.
    pub fn is_empty(&self) -> bool {
        self.single
            .iter()
            .chain(self.repeat.iter())
            .all(|w| *w == 0)
    }

    /// The action switch of `subdeviceCtrlCmdEventSetNotification` (subdevice_ctrl_event_kernel.c:
    /// 124-150), after its checks ([`set_notification_check`]) and GSP-RM's acceptance: SINGLE or
    /// REPEAT only from DISABLE (else INVALID_STATE), DISABLE always, anything else
    /// INVALID_ARGUMENT. `Err(status)`: nothing changed.
    pub fn transition(&mut self, event: u32, action: u32) -> core::result::Result<(), u32> {
        const INVALID_ARGUMENT: u32 = 0x1f;
        const INVALID_STATE: u32 = 0x40;
        match action {
            NOTIFY_ACTION_SINGLE | NOTIFY_ACTION_REPEAT => {
                if self.get(event) != NOTIFY_ACTION_DISABLE {
                    return Err(INVALID_STATE);
                }
                self.put(event, action);
                Ok(())
            }
            NOTIFY_ACTION_DISABLE => {
                self.put(event, action);
                Ok(())
            }
            _ => Err(INVALID_ARGUMENT),
        }
    }
}

/// The checks `subdeviceCtrlCmdEventSetNotification` makes before anything else
/// (subdevice_ctrl_event_kernel.c:93-110): an event must be on the subdevice (`listed`, else
/// INVALID_STATE), and the notifier must exist and not be the timer's (else INVALID_ARGUMENT).
pub fn set_notification_check(listed: bool, event: u32) -> core::result::Result<(), u32> {
    if !listed {
        return Err(0x40);
    }
    if event >= NOTIFIERS_MAXCOUNT || event == NOTIFIERS_TIMER {
        return Err(0x1f);
    }
    Ok(())
}

// ---- which controls on the GSP-client layer's objects go to GSP-RM ----

/// How a control aimed at an object the GSP-client layer runs (a channel group, channel,
/// engine object or debugger in GSP-RM) is handled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectControl {
    /// NVIDIA's CPU-RM answers it itself, from its own object state (no ROUTE_TO_PHYSICAL, no
    /// RPC of the same command): the kernel side answers.
    CpuRm,
    /// Its parameters carry user pointers (CPU-RM FINN-serializes such controls before an RPC,
    /// rpc.c:11500-11508 -> rmapi_finn.c:63-120; or the driver copies a nested buffer): it is
    /// never forwarded flat; nvdriver's own answer stands.
    NeverForward,
    /// Forwarded as `GSP_RM_CONTROL` after CPU-RM's checks.
    Forward,
}

/// The controls of [`ObjectControl::CpuRm`]: work-submit token (kernel_channel.c:3307-3369),
/// class/engine id (2946-3010), channel list (`deviceCtrlCmdFifoGetChannelList`, flags 0x109),
/// context buffer size (kernel_graphics.c:4198-4296, flags 0x18), and the KernelChannel methods
/// without ROUTE_TO_PHYSICAL whose CPU-RM implementations send no RPC: GET_CONTEXT_ID (flags
/// 0x109, g_kernel_channel_nvoc.c:566-568), SET_ERROR_NOTIFIER (0x8, 506-508) and
/// SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX (0x8, 731-733).
pub const CPU_RM_CONTROLS: [u32; 7] = [
    WORK_SUBMIT_TOKEN_CMD,
    CLASS_ENGINEID_CMD,
    CHANNEL_LIST_CMD,
    CTX_BUFFER_SIZE_CMD,
    GET_CONTEXT_ID_CMD,
    SET_ERROR_NOTIFIER_CMD,
    SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX_CMD,
];

/// Every control the RM of 620.73.04 exports (the NVOC method tables, `generated/g_*_nvoc.c`)
/// whose parameter struct holds an `NvP64`, directly or in a nested struct or union: 56
/// commands, the same in 620.70.06, sorted. Stock never hands such a block to GSP-RM flat: rmapi
/// copies the embedded buffers in (embedded_param_copy.c) and CPU-RM either FINN-serializes the
/// control (rpc.c:11500-11508), sends a dedicated RPC (`NV2080_CTRL_CMD_GPU_EXEC_REG_OPS` as
/// `NV_RM_RPC_GPU_EXEC_REG_OPS` with the ops inline, subdevice_ctrl_gpu_regops.c:204-231) or
/// answers it alone (`NV2080_CTRL_CMD_FB_GET_BAR1_OFFSET` from its own CPU mappings,
/// mem_mgr_ctrl.c:312-318). GSP-RM's handler of a flat block dereferences the client's pointer
/// (EXEC_REG_OPS: `initRegStatus` / `gpuValidateRegOps`, subdevice_ctrl_gpu_regops.c:187-196);
/// GR_GET_INFO forwarded flat made GSP-RM stop answering (HANDOFF.md). Recomputed from the 620
/// tree by `tools/check_pointer_controls_620.py`.
pub const NVP64_CONTROLS_620: [u32; 56] = [
    0x0000_0127, // NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS
    0x0000_0130, // NV0000_CTRL_CMD_SYSTEM_EXECUTE_ACPI_METHOD
    0x0000_013b, // NV0000_CTRL_CMD_SYSTEM_NVPCF_GET_POWER_MODE_INFO
    0x0000_0202, // NV0000_CTRL_CMD_GPU_GET_ID_INFO
    0x0000_0283, // NV0000_CTRL_CMD_IDLE_CHANNELS
    0x0000_0285, // NV0000_CTRL_CMD_PUSH_UCODE_IMAGE
    0x0000_0602, // NV0000_CTRL_CMD_NVD_GET_DUMP
    0x003e_0103, // NV003E_CTRL_CMD_GET_SURFACE_PHYS_PAGES
    0x0041_0110, // NV0041_CTRL_CMD_GET_SURFACE_INFO
    0x0073_0120, // NV0073_CTRL_CMD_SYSTEM_EXECUTE_ACPI_METHOD
    0x0080_0201, // NV0080_CTRL_CMD_GPU_GET_CLASSLIST
    0x0080_1102, // NV0080_CTRL_CMD_GR_GET_CAPS
    0x0080_1104, // NV0080_CTRL_CMD_GR_GET_INFO
    0x0080_1301, // NV0080_CTRL_CMD_FB_GET_CAPS
    0x0080_1401, // NV0080_CTRL_CMD_HOST_GET_CAPS
    0x0080_1701, // NV0080_CTRL_CMD_FIFO_GET_CAPS
    0x0080_170d, // NV0080_CTRL_CMD_FIFO_GET_CHANNELLIST
    0x0080_180f, // NV0080_CTRL_CMD_DMA_UPDATE_PDE_2
    0x00fd_0103, // NV00FD_CTRL_CMD_REGISTER_EVENT
    0x2080_0122, // NV2080_CTRL_CMD_GPU_EXEC_REG_OPS
    0x2080_0123, // NV2080_CTRL_CMD_GPU_GET_ENGINES
    0x2080_0124, // NV2080_CTRL_CMD_GPU_GET_ENGINE_CLASSLIST
    0x2080_016e, // NV2080_CTRL_GPU_GET_NVENC_SW_SESSION_INFO
    0x2080_01e8, // NV2080_CTRL_CMD_GPU_RPC_GSP_TEST
    0x2080_01f2, // NV2080_CTRL_CMD_GSP_CRYPTO_CONTROL
    0x2080_110b, // NV2080_CTRL_CMD_FIFO_DISABLE_CHANNELS
    0x2080_1201, // NV2080_CTRL_CMD_GR_GET_INFO
    0x2080_1219, // NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_INFO (in NV2080_CTRL_GR_CTX_BUFFER_INFO)
    0x2080_1310, // NV2080_CTRL_CMD_FB_GET_BAR1_OFFSET
    0x2080_2204, // NV2080_CTRL_CMD_RC_READ_VIRTUAL_MEM
    0x2080_2402, // NV2080_CTRL_CMD_NVD_GET_DUMP
    0x2080_2a01, // NV2080_CTRL_CMD_CE_GET_CAPS
    0x2080_3124, // NV2080_CTRL_CMD_FLCN_GET_CTX_BUFFER_INFO
    0x402c_0102, // NV402C_CTRL_CMD_I2C_INDEXED
    0x402c_0105, // NV402C_CTRL_CMD_I2C_TRANSACTION (in NV402C_CTRL_I2C_TRANSACTION_DATA)
    0x5080_0101, // NV5080_CTRL_CMD_DEFERRED_API (in NV0080_CTRL_DMA_FILL_PTE_MEM_PARAMS)
    0x5080_0103, // NV5080_CTRL_CMD_DEFERRED_API_V2 (in NV2080_CTRL_FIFO_DISABLE_CHANNELS_PARAMS)
    0x5080_0104, // NV5080_CTRL_CMD_DEFERRED_API_INTERNAL (the same)
    0x83de_0315, // NV83DE_CTRL_CMD_DEBUG_READ_MEMORY
    0x83de_0316, // NV83DE_CTRL_CMD_DEBUG_WRITE_MEMORY
    0x83de_031a, // NV83DE_CTRL_CMD_READ_SURFACE (in NV83DE_CTRL_DEBUG_ACCESS_OP)
    0x83de_031b, // NV83DE_CTRL_CMD_WRITE_SURFACE (in NV83DE_CTRL_DEBUG_ACCESS_OP)
    0x83de_0326, // NV83DE_CTRL_CMD_DEBUG_READ_BATCH_MEMORY
    0x83de_0327, // NV83DE_CTRL_CMD_DEBUG_WRITE_BATCH_MEMORY
    0x90f1_0101, // NV90F1_CTRL_CMD_VASPACE_GET_GMMU_FORMAT
    0xa080_0301, // NVA080_CTRL_CMD_VGPU_GET_CONFIG
    0xa083_0103, // NVA083_CTRL_CMD_VIRTUAL_DISPLAY_GET_DEFAULT_EDID
    0xa0bc_0101, // NVA0BC_CTRL_CMD_NVENC_SW_SESSION_UPDATE_INFO
    0xb069_0106, // NVB069_CTRL_CMD_FAULTBUFFER_GET_REGISTER_MAPPINGS
    0xb06f_010c, // NVB06F_CTRL_CMD_GET_ENGINE_CTX_DATA
    0xb06f_010d, // NVB06F_CTRL_CMD_MIGRATE_ENGINE_CTX_DATA
    0xc365_0106, // NVC365_CTRL_CMD_ACCESS_CNTR_BUFFER_GET_REGISTER_MAPPINGS
    0xc369_0101, // NVC369_CTRL_CMD_MMU_FAULT_BUFFER_REGISTER_NON_REPLAY_BUF
    0xc369_0102, // NVC369_CTRL_CMD_MMU_FAULT_BUFFER_UNREGISTER_NON_REPLAY_BUF
    0xc369_0103, // NVC369_CTRL_CMD_MMU_FAULT_BUFFER_REGISTER_REPLAY_BUF
    0xc369_0104, // NVC369_CTRL_CMD_MMU_FAULT_BUFFER_UNREGISTER_REPLAY_BUF
];

/// The other controls that never go to GSP-RM flat: the rest of the 620 FINN serializer's list
/// (`finnUnserializedInterfaceSize_*`, interface/rmapi/src/g_finn_rm_api.c), whose commands 620's
/// RM no longer exports or whose buffer is inline (SAVE / RESTORE_ENGINE_CTX_DATA), and the
/// deprecated v1 controls with an embedded list pointer that stock CPU-RM converts to their V2
/// form before anything reaches GSP-RM (`rmDeprecatedControlTable`,
/// interface/deprecated/rmapi_deprecated_control.c:78-87), some of which nvdriver copies a nested
/// buffer for (`rmapi::node::Node::nested_plan`).
pub const POINTER_CONTROLS: [u32; 13] = [
    // FINN-serialized (620.73.04)
    0x0080_1b01, // NV0080_CTRL_CMD_NVENC_GET_CAPS (also deprecated, MSENC_GET_CAPS, and a nested buffer)
    0x2080_0610, // NV2080_CTRL_CMD_I2C_ACCESS
    0x2080_0806, // NV2080_CTRL_CMD_BIOS_GET_NBSI_OBJ
    0x2080_2083, // NV2080_CTRL_PERF_GET_GPUMON_PERFMON_UTIL_SAMPLES_PARAM (message 0x83, ctrl2080perf.h:524-526)
    0xb06f_0111, // NVB06F_CTRL_CMD_SAVE_ENGINE_CTX_DATA
    0xb06f_0112, // NVB06F_CTRL_CMD_RESTORE_ENGINE_CTX_DATA
    // the deprecated converter table (nested buffers in nvdriver: BIOS_GET_INFO, BUS_GET_INFO)
    0x0000_0101, // NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION
    0x0073_136a, // NV0073_CTRL_CMD_DP_SET_MSA_PROPERTIES
    0x0080_1c01, // NV0080_CTRL_CMD_BSP_GET_CAPS
    0x2080_0101, // NV2080_CTRL_CMD_GPU_GET_INFO
    0x2080_0802, // NV2080_CTRL_CMD_BIOS_GET_INFO
    0x2080_1301, // NV2080_CTRL_CMD_FB_GET_INFO
    0x2080_1802, // NV2080_CTRL_CMD_BUS_GET_INFO
];

/// The route of `cmd` on a GSP-client object: CPU-RM's own first, then the pointer deny-lists,
/// everything else forwarded (after the caller's privilege and size checks).
pub fn object_control(cmd: u32) -> ObjectControl {
    if CPU_RM_CONTROLS.contains(&cmd) {
        ObjectControl::CpuRm
    } else if NVP64_CONTROLS_620.binary_search(&cmd).is_ok() || POINTER_CONTROLS.contains(&cmd) {
        ObjectControl::NeverForward
    } else {
        ObjectControl::Forward
    }
}

// ---- answers the kernel side reads ----

/// `size` / `alignment` of entry `engine` of GR0's context-buffer info (engine 0 of
/// `CTX_BUFFERS_INFO`).
pub fn ctx_buffer_info(params: &[u8], engine: usize) -> Option<(u32, u32)> {
    if engine >= ctx_engine::COUNT {
        return None;
    }
    Some((
        rd32(params, 8 * engine).ok()?,
        rd32(params, 8 * engine + 4).ok()?,
    ))
}

/// `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_INFO` (ctrl2080internal.h): engine 0's
/// `infoList[index]` of { index, data } is at `8 * index`; the value of `index`.
pub fn gr_info_value(params: &[u8], index: usize) -> Option<u32> {
    rd32(params, 8 * index + 4).ok()
}

#[cfg(test)]
#[path = "gsp_objects_tests.rs"]
mod tests;
