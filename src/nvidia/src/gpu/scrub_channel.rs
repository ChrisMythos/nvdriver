//! The R620 VRAM scrubber's copy-engine channel as stock builds the CeUtils channel of its PMA
//! scrubber (scrub plan S10): the RM objects and their order, their parameters, the channel's
//! memory and VAs, the work-submit token, and what a failed build may release. Pure encoders and
//! decisions; the kernel layer (`ga10x_scrub.rs`) allocates the memory, maps it, sends the RPCs
//! and runs the self-test.
//!
//! Stock (open-gpu-kernel-modules 620.73.04): the scrubber is built at state load
//! (`memmgrScrubHandlePostSchedulingEnable_GP100` -> `scrubberConstruct`,
//! mem_mgr_scrub_gp100.c:41-66; a CeUtils without flags, mem_scrub.c:150-155 and 181) by
//! `ceutilsConstruct_IMPL` (ce_utils.c:248-404):
//! - a client (ce_utils.c:282-288), then device and subdevice (`channelAllocSubdevice`,
//!   channel_utils.c:96-180: the device with `hClientShare` = the client, :150-151). On a GSP
//!   client the client reaches GSP-RM with the first device, `NV0000_ALLOC_PARAMETERS` with
//!   processID KERNEL_PID for a kernel client, the device with `hClientShare`
//!   (`NV_RM_RPC_ALLOC_SHARE_DEVICE_FWCLIENT`, rpc.h:50-112; device.c:181-191);
//! - the CE: `ceutilsGetFirstCe` (ce_utils.c:365; `ce_utils::select_scrub_ce`);
//! - `memmgrMemUtilsChannelInitialize_GM107` (mem_utils_gm107.c:406-839): no VA space of its own
//!   without MIG or VAS copies (:477-478: the channel takes the device's default one,
//!   vaspace.c:229-239), the channel buffer in PCI UNCACHED system memory and the notifier in PCI
//!   CACHED system memory (`_memUtilsChannelAllocatePB_GM107`, :141-155, 238), both mapped into
//!   that space (:724-746), USERD from the reserved heap (`_memUtilsAllocateUserD`, :1017-1084),
//!   then the channel (`_memUtilsAllocateChannel`, :1086-1234);
//! - `memmgrMemUtilsCopyEngineInitialize_GM107` (mem_utils_gm107.c:888-922): the copy object
//!   (`_memUtilsAllocCe_GM107`, :924-961), then `memmgrMemUtilsChannelSchedulingSetup_IMPL`
//!   (mem_utils.c:2034-2078): GPFIFO_SCHEDULE (:1984-2031), the nonstall event (:1889-1978),
//!   the work-submit token (:2065-2069), host semaphore 0 (:2073-2076).
//!
//! Deviations, all documented in HANDOFF.md section 0-scrub:
//! - (a) an explicit `FERMI_VASPACE_A` with the golden context's flags (PTETABLE_HEAP_MANAGED) and
//!   its directories from the kernel side (`COPY_SERVER_RESERVED_PDES`): the GSP-client layer does
//!   not manage a device's default VA space;
//! - (c) no `NV01_EVENT_KERNEL_CALLBACK_EX` / `EVENT_SET_NOTIFICATION` yet: completion is polled
//!   on the finish semaphore, as stock's synchronous paths do;
//! - (d) built at the session's first device open, not at state load;
//! - (e) a self-test, modelled on `memmgrTestCeUtils` (mem_mgr.c:456-520), which stock runs only
//!   for its global CeUtils.
#![forbid(unsafe_code)]

use super::ce_utils;
use super::ga10x_gsp::{wr32, wr64, zero, Error, Result};
use super::gsp_objects::{self, channel_620, ChannelInputs};
use super::gsp_rpc::{MemDescParams, ADDR_FBMEM, ADDR_SYSMEM};

/// The scrubber client's handles. Stock generates them (`channelSetupIDs`, channel_utils.c:51-94);
/// here they are fixed, beside the golden context's client (0xc1e0_f001; RM API clients are
/// 0xc1d0_xxxx), so they never meet a client's.
pub mod handle {
    pub const CLIENT: u32 = 0xc1e0_f002;
    pub const DEVICE: u32 = 0xcaf0_0010;
    pub const SUBDEVICE: u32 = 0xcaf0_0011;
    /// The channel's internal channel group (kernel_channel.c:375-428, 2818-2828).
    pub const GROUP: u32 = 0xcaf0_0012;
    pub const VASPACE: u32 = 0xbaba_0050;
    pub const CHANNEL: u32 = 0xbaba_0051;
    pub const COPY: u32 = 0xbaba_0052;
    /// `hObjectError` (the notifier's virtual memory object, `errNotifierIdVirt`) and
    /// `hUserdMemory[0]` (`hUserD`): named in the channel request only. Stock's are CPU-RM memory
    /// objects GSP-RM never gets, as the layer's request-only handles of client channels.
    pub const ERROR_NOTIFIER: u32 = 0xbaba_0053;
    pub const USERD: u32 = 0xbaba_0054;
}

/// `NV01_ROOT`, `NV01_DEVICE_0`, `NV20_SUBDEVICE_0`, `FERMI_VASPACE_A`, and the channel class
/// `kfifoGetChannelClassId` gives AD10x, `AMPERE_CHANNEL_GPFIFO_A` (mem_utils_gm107.c:1187).
pub const CLASS_ROOT: u32 = 0x0;
pub const CLASS_DEVICE: u32 = 0x80;
pub const CLASS_SUBDEVICE: u32 = 0x2080;
pub const CLASS_VASPACE: u32 = 0x90f1;
pub const CLASS_CHANNEL: u32 = 0xc56f;

/// `sizeof(NV0000_ALLOC_PARAMETERS)` (cl0000.h:47-52, rpc.c:11760-11763): hClient 0, processID 4.
pub const CLIENT_PARAMS: usize = 120;
/// `KERNEL_PID` (g_kernel_fifo_nvoc.h:119), the processID a kernel client's root carries
/// (rpc.h:69-73).
pub const KERNEL_PID: u32 = 0xffff_ffff;
/// `sizeof(NV0080_ALLOC_PARAMETERS)` (cl0080.h:54-64): deviceId 0, hClientShare 4.
pub const DEVICE_PARAMS: usize = 0x38;
/// `sizeof(NV2080_ALLOC_PARAMETERS)` (cl2080.h:43-45): subDeviceId.
pub const SUBDEVICE_PARAMS: usize = 4;
/// `sizeof(NV_VASPACE_ALLOCATION_PARAMETERS)` (nvos.h:3162-3172): index 0, flags 4.
pub const VASPACE_PARAMS: usize = 0x38;
/// `NV_VASPACE_ALLOCATION_FLAGS_PTETABLE_HEAP_MANAGED` (nvos.h:3186): the golden context's flags
/// (deviation (a)).
pub const VASPACE_FLAGS: u32 = 1 << 13;
/// `NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES` and its 0xb8-byte parameters
/// (`gsp_client::encode_copy_server_reserved_pdes`).
pub const SERVER_PDES_CMD: u32 = 0x90f1_0106;
pub const SERVER_PDES_PARAMS: usize = 0xb8;
/// `sizeof(NVC0B5_ALLOCATION_PARAMETERS)` (clc0b5sw.h:50-53): version, engineType.
pub const COPY_PARAMS: usize = 8;
/// `NVC0B5_ALLOCATION_PARAMETERS_VERSION_1` (clc0b5sw.h:46): engineType is an NV2080 engine.
pub const COPY_PARAMS_VERSION_1: u32 = 1;
/// `NVOS04_FLAGS_CHANNEL_SKIP_SCRUBBER` TRUE (alloc_channel.h:223-225): the only flag
/// `_memUtilsAllocateChannel` sets without a fixed ChID or CC (mem_utils_gm107.c:1105).
pub const OS04_FLAGS_CHANNEL_SKIP_SCRUBBER: u32 = 1 << 23;
/// `NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE` on the internal subdevice
/// (`kceGetFaultMethodBufferSize_IMPL`, kernel_ce.c:843-863), the size of the internal channel
/// group's method buffer.
pub const FAULT_METHOD_BUFFER_SIZE_CMD: u32 = 0x2080_2a08;

/// `NV_MEMORY_CACHED` / `NV_MEMORY_UNCACHED` (nv_memory_type.h:30-31): the CPU cache attribute of
/// a memory descriptor, and the cache type of an OS page allocation.
pub const MEMORY_CACHED: u32 = 0;
pub const MEMORY_UNCACHED: u32 = 1;

/// Where the channel buffer (pushbuffer, GPFIFO, semaphores; `ce_utils::CHANNEL_PAGES` pages)
/// and the notifier are mapped in the scrubber's VA space: above GSP-RM's server range
/// ([4 GiB, 4.5 GiB)), where the golden context maps its buffers in its own space. Stock lets
/// `dmaAllocMap` choose (mem_utils_gm107.c:724-746).
pub const PB_VA: u64 = 0x1_2000_0000;
pub const NOTIFIER_VA: u64 = 0x1_2010_0000;
/// `kfifoGetUserdSizeAlign_HAL`: 512 bytes of USERD (`_memUtilsAllocateUserD`, mem_utils_gm107.c:1038), in a
/// page of its own.
pub const USERD_BYTES: u64 = 0x200;
/// The instance block (one page) and its RAMFC (the first 512 bytes), as for every channel of
/// the layer (`ga10x_objects::channel_alloc_620`).
pub const INSTANCE_BYTES: u64 = 0x1000;
pub const RAMFC_BYTES: u64 = 0x200;

/// `NV_GPU_DEFAULT_TIMEOUT_US_GRAPHICS_MODE` (g_gpu_nvoc.h:907), the `GPU_TIMEOUT_DEFAULT` of
/// `channelWaitForFreeEntry` and `channelWaitForFinishPayload` (channel_utils.c:353, 405).
pub const WAIT_TIMEOUT_US: u64 = 4_000_000;
/// `memmgrTestCeUtils`' video-memory word (mem_mgr.c:466): written before the self-test memset,
/// which must leave 0 (`MEMSET_PATTERN`).
pub const SELF_TEST_PATTERN: u32 = 0xaabb_ccdd;
/// The self-test zeroes one kernel-area page.
pub const SELF_TEST_BYTES: u64 = 0x1000;

/// The scrubber's state (`ga10x_scrub::ScrubCe`). All-zero is Off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ScrubState {
    /// Not built (`r620_scrub_ce=0`, the default), or not yet.
    Off = 0,
    /// Built and self-tested.
    Ready = 1,
    /// Unusable for the rest of the session: Stage 1's zero on allocation stays the scrub.
    Invalid = 2,
}

/// The `r620_scrub_ce` module parameter: 0 never builds the scrubber; 1 builds it and runs its
/// self-test and the S11 loop ([`LOOP_MEMSETS`]), nothing else uses it; 2 builds and self-tests it
/// (no loop) and lets the memory objects use it (S11: the zero of a client grant; S12:
/// scrub-on-free). Anything else is 0.
pub const fn scrub_mode(param: u32) -> u32 {
    if param <= 2 {
        param
    } else {
        0
    }
}

/// A step of the build, for the notes and the error of a failed one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Step {
    /// The device info table and `ceutilsGetFirstCe`.
    CopyEngine = 1,
    /// A kernel ChID and a TSG id for the internal channel group.
    Ids = 2,
    /// Instance block and USERD in the kernel-side video memory.
    KernelMemory = 3,
    MethodBuffer = 4,
    Notifier = 5,
    /// The channel buffer's uncached pages, their kernel mapping and DMA addresses.
    ChannelBuffer = 6,
    Client = 7,
    Device = 8,
    Subdevice = 9,
    VaSpace = 10,
    ServerPdes = 11,
    /// The channel buffer and the notifier in the space's page tables, the TLB invalidate.
    Map = 12,
    Channel = 13,
    Copy = 14,
    Schedule = 15,
    /// The work-submit token in the notifier.
    Token = 16,
    SelfTest = 17,
}

/// The RPCs of the build, in stock's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rpc {
    Client,
    Device,
    Subdevice,
    VaSpace,
    ServerPdes,
    Channel,
    Copy,
    Schedule,
}

impl Rpc {
    pub const ORDER: [Rpc; 8] = [
        Rpc::Client,
        Rpc::Device,
        Rpc::Subdevice,
        Rpc::VaSpace,
        Rpc::ServerPdes,
        Rpc::Channel,
        Rpc::Copy,
        Rpc::Schedule,
    ];

    /// A `GSP_RM_CONTROL` (else a `GSP_RM_ALLOC`).
    pub const fn control(self) -> bool {
        matches!(self, Rpc::ServerPdes | Rpc::Schedule)
    }

    /// `(hClient, hParent, hObject, hClass)` of an alloc, `(hClient, hObject, cmd, 0)` of a
    /// control. Known difference from stock: the client's root alloc carries hObject = the client,
    /// as every root alloc the R620 layer sends (`gsp_route`, the golden context), which GSP-RM
    /// has accepted on hardware. Stock sends hParent = hObject = NV01_NULL_OBJECT (rpc.h:87-88,
    /// forwarded as given by `rpcRmApiAlloc_GSP`, rpc.c:11778-11780).
    pub const fn header(self, copy_class: u32) -> (u32, u32, u32, u32) {
        use handle::*;
        match self {
            Rpc::Client => (CLIENT, 0, CLIENT, CLASS_ROOT),
            Rpc::Device => (CLIENT, CLIENT, DEVICE, CLASS_DEVICE),
            Rpc::Subdevice => (CLIENT, DEVICE, SUBDEVICE, CLASS_SUBDEVICE),
            Rpc::VaSpace => (CLIENT, DEVICE, VASPACE, CLASS_VASPACE),
            Rpc::ServerPdes => (CLIENT, VASPACE, SERVER_PDES_CMD, 0),
            Rpc::Channel => (CLIENT, DEVICE, CHANNEL, CLASS_CHANNEL),
            Rpc::Copy => (CLIENT, CHANNEL, COPY, copy_class),
            Rpc::Schedule => (CLIENT, CHANNEL, ce_utils::GPFIFO_SCHEDULE_CMD, 0),
        }
    }

    /// The parameter bytes it carries.
    pub const fn params_len(self) -> usize {
        match self {
            Rpc::Client => CLIENT_PARAMS,
            Rpc::Device => DEVICE_PARAMS,
            Rpc::Subdevice => SUBDEVICE_PARAMS,
            Rpc::VaSpace => VASPACE_PARAMS,
            Rpc::ServerPdes => SERVER_PDES_PARAMS,
            Rpc::Channel => channel_620::SIZE,
            Rpc::Copy => COPY_PARAMS,
            Rpc::Schedule => ce_utils::GPFIFO_SCHEDULE_PARAMS.len(),
        }
    }

    /// The build step it is.
    pub const fn step(self) -> Step {
        match self {
            Rpc::Client => Step::Client,
            Rpc::Device => Step::Device,
            Rpc::Subdevice => Step::Subdevice,
            Rpc::VaSpace => Step::VaSpace,
            Rpc::ServerPdes => Step::ServerPdes,
            Rpc::Channel => Step::Channel,
            Rpc::Copy => Step::Copy,
            Rpc::Schedule => Step::Schedule,
        }
    }
}

/// The NV0000 parameters of the scrubber's client: hClient, processID KERNEL_PID (rpc.h:55-73),
/// the rest zero, as the golden context's client.
pub fn encode_client(out: &mut [u8]) -> Result<()> {
    let out = out.get_mut(..CLIENT_PARAMS).ok_or(Error::Truncated)?;
    zero(out);
    wr32(out, 0, handle::CLIENT)?;
    wr32(out, 4, KERNEL_PID)
}

/// `NV0080_ALLOC_PARAMETERS` as GSP-RM gets them for the CeUtils device: deviceId 0 (not
/// forwarded; the GPU's instance is 0 anyway, channel_utils.c:150), `hClientShare` = the client
/// (channel_utils.c:151, device_share.c:70, rpc.h:96-108), no target, flags 0, vaSpaceSize 0.
pub fn encode_device(out: &mut [u8]) -> Result<()> {
    let out = out.get_mut(..DEVICE_PARAMS).ok_or(Error::Truncated)?;
    zero(out);
    wr32(out, 4, handle::CLIENT)
}

/// `NV2080_ALLOC_PARAMETERS`: subDeviceId 0 (`gpumgrGetSubDeviceInstanceFromGpu`,
/// channel_utils.c:170).
pub fn encode_subdevice(out: &mut [u8]) -> Result<()> {
    let out = out.get_mut(..SUBDEVICE_PARAMS).ok_or(Error::Truncated)?;
    zero(out);
    Ok(())
}

/// `NV_VASPACE_ALLOCATION_PARAMETERS` of the scrubber's own space (deviation (a)): index 0
/// (GPU_NEW), flags [`VASPACE_FLAGS`], the rest 0.
pub fn encode_vaspace(out: &mut [u8]) -> Result<()> {
    let out = out.get_mut(..VASPACE_PARAMS).ok_or(Error::Truncated)?;
    zero(out);
    wr32(out, 4, VASPACE_FLAGS)
}

/// The channel request `_memUtilsAllocateChannel` builds (mem_utils_gm107.c:1141-1149,
/// 1184, 1206-1210) for copy engine `ce`, in the layer's 620 layout (`channel_620`, the first
/// REQUEST_MIN bytes): hObjectError the notifier's virtual object, gpFifoOffset the GPFIFO after
/// the pushbuffer (`pbGpuVA + channelPbSize`), 4096 entries, flags SKIP_SCRUBBER, no context
/// share, the VA space, hUserdMemory[0] with offset 0, engineType `NV2080_ENGINE_TYPE_COPY(ce)`.
/// (hObjectBuffer is not forwarded to GSP-RM, kernel_channel.c:2655-2832.)
pub fn encode_channel_request(out: &mut [u8], ce: u32) -> Result<()> {
    use channel_620 as c;
    let out = out.get_mut(..c::REQUEST_MIN).ok_or(Error::Truncated)?;
    zero(out);
    wr32(out, c::H_OBJECT_ERROR, handle::ERROR_NOTIFIER)?;
    wr64(
        out,
        c::GPFIFO_OFFSET,
        PB_VA.wrapping_add(ce_utils::GPFIFO_OFFSET as u64),
    )?;
    wr32(out, c::GPFIFO_ENTRIES, ce_utils::NUM_COPY_BLOCKS)?;
    wr32(out, c::FLAGS, OS04_FLAGS_CHANNEL_SKIP_SCRUBBER)?;
    wr32(out, c::H_VA_SPACE, handle::VASPACE)?;
    wr32(out, c::H_USERD_MEMORY, handle::USERD)?;
    wr64(out, c::USERD_OFFSET, 0)?;
    wr32(out, c::ENGINE_TYPE, ce_utils::copy_engine_type(ce))
}

/// The memory the kernel side gave the scrubber's channel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChannelMemory {
    pub chid: u32,
    /// The internal channel group's TSG id.
    pub tsg: u32,
    /// Instance block (RAMFC at its start) and USERD: kernel-side video memory.
    pub inst: u64,
    pub userd: u64,
    /// The internal group's method buffer: cached system memory (its device address).
    pub mthd: u64,
    pub mthd_size: u64,
    /// The notifier's device address (cached system memory).
    pub notifier: u64,
    pub process_id: u32,
}

/// What CPU-RM adds to the request (`kchannelConstruct` + `_kchannelSendChannelAllocRpc`) for the
/// scrubber's channel: the instance block, RAMFC and USERD as FBMEM UNCACHED, the method buffer
/// as cached system memory, the notifier as the error context, a GPU-VA one
/// (`kchannelGetNotifierInfo`'s DMA-mapping case: type CTXDMA, the mapped memdesc at offset 0,
/// `CHANNEL_NOTIFIER_SIZE` bytes, SYSMEM, CACHED; kernel_channel.c:1997-2043, 608-627), no ECC
/// context, kernel privilege (a kernel client, kernel_channel.c:299-302) and the internal TSG.
pub fn channel_inputs(m: &ChannelMemory) -> ChannelInputs {
    let video = |base: u64, size: u64| MemDescParams {
        base,
        size,
        address_space: ADDR_FBMEM,
        cache_attrib: MEMORY_UNCACHED,
    };
    let system = |base: u64, size: u64| MemDescParams {
        base,
        size,
        address_space: ADDR_SYSMEM,
        cache_attrib: MEMORY_CACHED,
    };
    ChannelInputs {
        chid: m.chid,
        instance: video(m.inst, INSTANCE_BYTES),
        ramfc: video(m.inst, RAMFC_BYTES),
        userd: video(m.userd, USERD_BYTES),
        mthdbuf: system(m.mthd, m.mthd_size),
        error_notifier: Some(system(
            m.notifier,
            u64::from(ce_utils::CHANNEL_NOTIFIER_SIZE),
        )),
        error_notifier_ctxdma: true,
        ecc_error_notifier: None,
        privilege: gsp_objects::PRIVILEGE_KERNEL,
        process_id: m.process_id,
        internal_tsg: Some((handle::GROUP, m.tsg)),
    }
}

/// The channel's GSP_RM_ALLOC parameters: [`encode_channel_request`] into `request`
/// (REQUEST_MIN bytes), then `gsp_objects::encode_channel_alloc_620` with [`channel_inputs`]
/// into `out` (`channel_620::SIZE` bytes).
pub fn encode_channel(
    out: &mut [u8],
    request: &mut [u8],
    ce: u32,
    m: &ChannelMemory,
) -> Result<()> {
    encode_channel_request(request, ce)?;
    gsp_objects::encode_channel_alloc_620(out, request, &channel_inputs(m))
}

/// `NVC0B5_ALLOCATION_PARAMETERS` of the copy object: VERSION_1, `NV2080_ENGINE_TYPE_COPY(ce)`
/// (mem_utils_gm107.c:939-940).
pub fn encode_copy(out: &mut [u8], ce: u32) -> Result<()> {
    let out = out.get_mut(..COPY_PARAMS).ok_or(Error::Truncated)?;
    wr32(out, 0, COPY_PARAMS_VERSION_1)?;
    wr32(out, 4, ce_utils::copy_engine_type(ce))
}

/// The work-submit token of the channel and the notifier record that carries it, as
/// `kchannelCtrlCmdGpfifoGetWorkSubmitToken_IMPL` makes them for the CeUtils channel
/// (`kfifoRmctrlGetWorkSubmitToken_HAL`, mem_utils.c:2065-2069; kernel_channel.c:3360-3368):
/// `kfifoGenerateWorkSubmitTokenHal_GA100` (kernel_fifo_ga100.c:157-215, RUNLIST_ID | ChID), then
/// `kchannelNotifyWorkSubmitToken` (kernel_channel.c:4300-4315) into slot
/// NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN: info32 the token, info16 0, status 0xffff, the time the
/// PTIMER read. Its info32 is where `channelFillGpFifo` reads the token from for each doorbell
/// (channel_utils.c:566-567; `ce_utils::WORK_SUBMIT_TOKEN_INFO32`). `(token, offset of the record
/// in the notifier, the record)`.
pub fn work_submit_token(
    runlist: u32,
    chid: u32,
    time: u64,
) -> (u32, u64, [u8; gsp_objects::NV_NOTIFICATION_BYTES]) {
    let token = gsp_objects::work_submit_token(runlist, chid);
    let at =
        gsp_objects::NOTIFICATION_WORK_SUBMIT_TOKEN * gsp_objects::NV_NOTIFICATION_BYTES as u64;
    let rec = gsp_objects::nv_notification(time, token, 0, gsp_objects::WORK_SUBMIT_TOKEN_STATUS);
    (token, at, rec)
}

/// Where the build stands with GSP-RM: whether it may hold the scrubber's client, and its
/// channel. Set before each RPC, cleared only by a refusal: a transport error leaves it open, as
/// for the golden context (`ga10x_objects::golden_run_620`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Build {
    pub client: bool,
    pub channel: bool,
}

impl Build {
    /// `rpc` is about to be sent.
    pub fn sending(&mut self, rpc: Rpc) {
        match rpc {
            Rpc::Client => self.client = true,
            Rpc::Channel => self.channel = true,
            _ => {}
        }
    }

    /// GSP-RM's answer to `rpc`: the RM status, or the errno of the transport. Whether the build
    /// goes on (status 0). A refused client or channel does not exist.
    pub fn answered(&mut self, rpc: Rpc, answer: core::result::Result<u32, i32>) -> bool {
        match (rpc, answer) {
            (_, Ok(0)) => true,
            (Rpc::Client, Ok(_)) => {
                self.client = false;
                false
            }
            (Rpc::Channel, Ok(_)) => {
                self.channel = false;
                false
            }
            _ => false,
        }
    }

    /// What may go back after a failed build, or at a teardown, given whether the free of the
    /// client GSP-RM confirmed (`freed`; asked only when [`Self::client`]).
    pub fn release(&self, freed: bool) -> Release {
        release(self.client, self.channel, freed)
    }

    /// The session ends (scrub plan S13(a)): whether the client's free is sent first. Stock frees
    /// its scrubber's client after the waits (`ceutilsDestruct_IMPL`, ce_utils.c:487-488), from
    /// `scrubberDestruct` (mem_scrub.c:312) in the pre-scheduling-disable callback of
    /// `gpuStateUnload` (kernel_fifo_gm107.c:258-259 -> mem_mgr.c:590 ->
    /// mem_mgr_scrub_gp100.c:117), before `gpuStateDestroy` unloads GSP-RM (`kgspUnloadRm`,
    /// gpu.c:4298-4302): only while GSP-RM may hold the client.
    pub const fn teardown_free(&self) -> bool {
        self.client
    }

    /// What GSP-RM may hold after the session end's free got `answer` (the RM status, or the
    /// errno of the transport): nothing once it confirmed the free (status 0); otherwise the
    /// client and its channel stay as they were, for GSP-RM's unload to end.
    pub const fn teardown_freed(self, answer: core::result::Result<u32, i32>) -> Self {
        match answer {
            Ok(0) => Self {
                client: false,
                channel: false,
            },
            _ => self,
        }
    }
}

/// What the kernel side may release of the scrubber ([`release`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Release {
    /// The free of the client must be sent first.
    pub free_client: bool,
    /// The channel buffer, notifier, method buffer, USERD, the VA space's tables, the self-test
    /// page.
    pub buffers: bool,
    /// The ChID, TSG id and instance block: once GSP-RM may have had a channel on them they stay
    /// reserved for the session (a late `RC_TRIGGERED` names them; `ga10x_scrub::rc_triggered`
    /// then still finds the scrubber, never a channel that reused them).
    pub channel_ids: bool,
}

/// The release policy of a failed build (stock `ceutilsConstruct_IMPL` frees its client on any
/// failure, ce_utils.c:399-413; the layer frees the memory below it only once GSP-RM confirmed
/// that free, the golden context's `golden_held` pattern): without a client nothing was given to
/// GSP-RM and everything goes; with one, nothing goes before a confirmed free; after it the
/// buffers go, and the channel's ids too unless GSP-RM may have had the channel.
pub const fn release(client: bool, channel: bool, freed: bool) -> Release {
    if !client {
        return Release {
            free_client: false,
            buffers: true,
            channel_ids: !channel,
        };
    }
    Release {
        free_client: true,
        buffers: freed,
        channel_ids: freed && !channel,
    }
}

/// The submission state of the scrubber's channel (scrub plan S11), as CeUtils and its OBJCHANNEL keep
/// it: `lastSubmittedEntry` (the GPFIFO entry of the block last kicked), `lastSubmittedPayload` and
/// `lastCompletedPayload`. All-zero is a fresh channel: the host semaphore and the finish payload start at
/// 0 (mem_utils.c:2073-2076), entry 0 counts as the last kicked, so the first block goes at put index 1.
/// Every step wraps instead of trapping (overflow checks are on in the kernel object).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ring {
    pub last_entry: u32,
    pub last_payload: u64,
    pub last_done: u64,
}

impl Ring {
    /// A memset's payload, taken before its blocks are pushed: `lastSubmittedPayload + 1`
    /// (`ceutilsMemset_IMPL`, ce_utils.c:703-704). Kept 64-bit: stock stores the 32-bit
    /// `CHANNEL_PB_INFO.payload` back, so its ids restart at 0 after 2^32 memsets
    /// (`ce_utils::memset_payload`); here they stay monotonic, the copy engine releases their low word
    /// (`MemsetBlock::finish`) and [`Self::progress`] extends it again, as `ceutilsUpdateProgress_IMPL`
    /// does. Wraps at 2^64.
    pub fn next_payload(&mut self) -> u64 {
        self.last_payload = self.last_payload.wrapping_add(1);
        self.last_payload
    }

    /// The put index of the next block and the byte offset in the channel buffer of the GPFIFO entry
    /// that starts it: one past `lastSubmittedEntry`, modulo the entries (`channelWaitForFreeEntry`,
    /// channel_utils.c:403), and the entry in slot `lastSubmittedEntry` (`channelFillGpFifo`,
    /// channel_utils.c:494-495).
    pub const fn next_block(&self) -> (u32, u32) {
        (
            ce_utils::next_put(self.last_entry),
            ce_utils::gp_entry_offset(self.last_entry),
        )
    }

    /// The block at `put` was kicked: `lastSubmittedEntry = putIndex` (`_ceutilsSubmitPushBuffer`,
    /// ce_utils.c:643).
    pub fn kicked(&mut self, put: u32) {
        self.last_entry = put % ce_utils::NUM_COPY_BLOCKS;
    }

    /// `ceutilsUpdateProgress_IMPL` (ce_utils.c:916-951, `ce_utils::extend_progress`) with the
    /// finish semaphore's value `hw`: the payload last completed. `None`, with `last_done`
    /// unchanged, when the extended value would pass `lastSubmittedPayload`: the copy engine releases
    /// payloads in order and never one not yet submitted, so only a corrupted semaphore reads so.
    /// Stock has no such check; the layer's scrubber goes Invalid on it (fail-safe: progress past
    /// the work would let frames out before their memset).
    pub fn progress(&mut self, hw: u32) -> Option<u64> {
        let done = ce_utils::extend_progress(self.last_done, hw);
        if done > self.last_payload {
            return None;
        }
        self.last_done = done;
        Some(done)
    }

    /// Whether payload `id` has completed, as `channelWaitForFinishPayload` and `_waitForPayload`
    /// test it (channel_utils.c:356, mem_scrub.c:933), on the 64-bit progress.
    pub const fn completed(&self, id: u64) -> bool {
        self.last_done >= id
    }
}

/// The longest run `_scrubCombinePages` joins pages into: `SCRUB_MAX_BYTES_PER_LINE`
/// (mem_scrub.h:55), which is also `CE_MAX_BYTES_PER_LINE`: one pushbuffer block
/// (`ceutilsMemset_IMPL`, ce_utils.c:723). The zero of a grant cuts its runs to it
/// (`memory::zero_grant`). A single page larger than this stays one item (mem_scrub.c:1110-1126):
/// stock frees a contiguous allocation as one page of its whole size (video_mem.c:394-398), so a
/// scrub-on-free item can be larger, its memset taking several blocks of one payload (scrub plan S12).
pub const ITEM_MAX_BYTES: u64 = ce_utils::SCRUB_MAX_BYTES_PER_LINE;

/// The self-test loop of `r620_scrub_ce=1` (scrub plan S11, hardware unknown H12): synchronous memsets
/// of the self-test page, more than the GPFIFO's entries, so the put index wraps and the host
/// semaphore's free-entry wait runs past the wrap.
pub const LOOP_MEMSETS: u32 = 5000;

/// The whole self-test loop's time limit (S11 review; not stock: stock has no such loop). It runs at
/// the session's first device open with the RM API node's lock held, in sleeps that cannot be
/// interrupted, so it must stay short even when every memset completes, only late (a GPPut or
/// doorbell that only partly restarts the channel, unknown H12). 5 s is about ten times the
/// expected 0.25-0.5 s of 5000 hand-offs and 20 us poll sleeps.
pub const LOOP_BUDGET_NS: u64 = 5_000_000_000;

/// One memset of the self-test loop (submit to its seen completion) taking longer than this stops
/// the loop at once (S11 review): about a thousand times the expected tens of microseconds, so a
/// doorbell that the channel notices only late shows on the first such memset, not after the budget.
pub const LOOP_SLOW_MEMSET_NS: u64 = 50_000_000;

/// Why the self-test loop stopped early, after a memset it saw complete ([`loop_stop`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopStop {
    /// The memset took longer than [`LOOP_SLOW_MEMSET_NS`].
    SlowMemset,
    /// The loop has run longer than [`LOOP_BUDGET_NS`].
    Budget,
}

/// The self-test loop's check after each completed memset (nothing in flight then, so stopping is
/// safe): `elapsed_ns` since the loop started, `memset_ns` the memset's submit to its seen completion.
/// A slow memset is reported before the budget.
pub const fn loop_stop(elapsed_ns: u64, memset_ns: u64) -> Option<LoopStop> {
    if memset_ns > LOOP_SLOW_MEMSET_NS {
        Some(LoopStop::SlowMemset)
    } else if elapsed_ns > LOOP_BUDGET_NS {
        Some(LoopStop::Budget)
    } else {
        None
    }
}

/// The deadline of the session end's wait for the pending memsets (`ga10x_scrub::drain`, scrub plan
/// S13(a)), for a teardown that started at `start_ns` and whose sweep must end by `deadline_ns`
/// (`gsp_client::R620_SWEEP_BUDGET_NS`): the first half of that budget.
///
/// Stock waits up to `GPU_TIMEOUT_DEFAULT` for its pending scrub work (`scrubberDestruct`,
/// mem_scrub.c:273-293) and then once more for the last payload (`ceutilsDestruct_IMPL`,
/// ce_utils.c:431-432), with no sweep after it. Here the whole session end has to fit in the
/// runtime stop's 10 s (`nv_rs_gpu_owner_runtime_stop`, gpu_owner.c) with GSP-RM's unload after it,
/// so the wait shares the sweep's budget. Deviation (S12 review): it takes at most half of it, so a
/// copy engine that stopped still leaves the sweep, which zeroes every frame not seen scrubbed, the
/// other half; before, the wait could use the whole budget and leave the sweep none.
pub const fn drain_deadline(start_ns: u64, deadline_ns: u64) -> u64 {
    start_ns.saturating_add(deadline_ns.saturating_sub(start_ns) / 2)
}

/// Contiguous runs of the channel buffer's pages for its mapping: page `i` at
/// `va + i * 4 KiB` goes to `dma[i]`; consecutive pages whose DMA addresses follow each other
/// are one `(va, pa, bytes)` run (one PTE run per table, `Ga10xMem::map4k_range`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageRuns {
    va: u64,
    pa: u64,
    bytes: u64,
}

impl PageRuns {
    pub const fn new(va: u64) -> Self {
        Self {
            va,
            pa: 0,
            bytes: 0,
        }
    }

    /// The next page's DMA address: the run that ends here, if this page does not extend it.
    pub fn push(&mut self, dma: u64) -> Option<(u64, u64, u64)> {
        if self.bytes != 0 && self.pa.wrapping_add(self.bytes) == dma {
            self.bytes = self.bytes.wrapping_add(0x1000);
            return None;
        }
        let done = self.finish();
        self.pa = dma;
        self.bytes = 0x1000;
        done
    }

    /// The last run, and the VA after it; the runs start again there.
    pub fn finish(&mut self) -> Option<(u64, u64, u64)> {
        if self.bytes == 0 {
            return None;
        }
        let run = (self.va, self.pa, self.bytes);
        self.va = self.va.wrapping_add(self.bytes);
        self.bytes = 0;
        Some(run)
    }
}

#[cfg(test)]
#[path = "scrub_channel_tests.rs"]
mod tests;
