//! A copy-engine channel the R620 kernel side builds for itself (managed plan S2, step A): the RM objects, their
//! order and parameters, the channel's memory and VAs, the work-submit token, and what a failed build may release.
//! Pure encoders and decisions, parameterized by a [`Spec`]; the kernel layer (`ga10x_kchan.rs`) allocates the
//! memory, maps it and sends the RPCs.
//!
//! The sequence is the one the VRAM scrubber's channel (scrub plan S10, `scrub_channel`, hardware-validated in runs
//! 039-041) sends, which is `ceutilsConstruct_IMPL`'s (ce_utils.c:248-404): client, device, subdevice, VA space and
//! its server PDEs, channel (`_memUtilsAllocateChannel`, mem_utils_gm107.c:1086-1234), copy object
//! (`_memUtilsAllocCe_GM107`, :924-961), GPFIFO_SCHEDULE (`memmgrMemUtilsChannelSchedulingSetup_IMPL`,
//! mem_utils.c:1984-2078). A [`Spec`] chooses what a second instance changes (stock 620.73.04 citations at each
//! field): its handles (its own client from `gsp_objects::kernel_client`), the channel request's flags, the
//! `UVM_OWNED` internal flag, an optional object under the channel allocated right after it (stock UVM's
//! `GP100_UVM_SW`), and the channel buffer's geometry. The copy engine a channel runs on is chosen by the kernel
//! layer's picker (`ga10x_kchan::KchanConfig::pick_ce`).
//!
//! [`SCRUB`](super::scrub_channel::SPEC) is the scrubber's spec; with it every function here produces the bytes the
//! scrubber sent before this module existed (`scrub_channel_tests::scrub_build_wire_is_pinned_byte_for_byte`).
#![forbid(unsafe_code)]

use super::ce_utils;
use super::ga10x_gsp::{rd32, wr32, wr64, zero, Error, Result};
use super::gsp_objects::{self, channel_620, ChannelInputs};
use super::gsp_rpc::{MemDescParams, ADDR_FBMEM, ADDR_SYSMEM};

/// `NV01_ROOT`, `NV01_DEVICE_0`, `NV20_SUBDEVICE_0`, `FERMI_VASPACE_A`, and the channel class
/// `kfifoGetChannelClassId` gives AD10x, `AMPERE_CHANNEL_GPFIFO_A` (mem_utils_gm107.c:1187).
pub const CLASS_ROOT: u32 = 0x0;
pub const CLASS_DEVICE: u32 = 0x80;
pub const CLASS_SUBDEVICE: u32 = 0x2080;
pub const CLASS_VASPACE: u32 = 0x90f1;
pub const CLASS_CHANNEL: u32 = 0xc56f;
/// `GP100_UVM_SW` (g_allclasses.h:1225-1226, clc076.h): the software object stock UVM allocates on every UVM channel
/// but SEC2 ones (`channelAllocate`, nv_gpu_ops.c:6279-6290), for its FAULT_CANCEL and CLEAR_FAULTED methods.
pub const CLASS_UVM_SW: u32 = 0xc076;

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
/// (scrub deviation (a)).
pub const VASPACE_FLAGS: u32 = 1 << 13;
/// `NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES` and its 0xb8-byte parameters
/// (`gsp_client::encode_copy_server_reserved_pdes`).
pub const SERVER_PDES_CMD: u32 = 0x90f1_0106;
pub const SERVER_PDES_PARAMS: usize = 0xb8;
/// `sizeof(NVC0B5_ALLOCATION_PARAMETERS)` (clc0b5sw.h:50-53): version, engineType. Stock UVM's
/// `NVB0B5_ALLOCATION_PARAMETERS` (nv_gpu_ops.c:6365-6367) has the same two words.
pub const COPY_PARAMS: usize = 8;
/// `NVC0B5_ALLOCATION_PARAMETERS_VERSION_1` (clc0b5sw.h:46): engineType is an NV2080 engine.
pub const COPY_PARAMS_VERSION_1: u32 = 1;
/// `NVOS04_FLAGS_CHANNEL_SKIP_SCRUBBER` TRUE (alloc_channel.h:223-225): the only flag
/// `_memUtilsAllocateChannel` sets without a fixed ChID or CC (mem_utils_gm107.c:1105).
pub const OS04_FLAGS_CHANNEL_SKIP_SCRUBBER: u32 = 1 << 23;
/// `NV_KERNELCHANNEL_ALLOC_INTERNALFLAGS_UVM_OWNED` 7:7 (g_kernel_channel_nvoc.h:194-196).
pub const INTERNAL_FLAGS_UVM_OWNED: u32 = 1 << 7;
/// `NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE` on the internal subdevice
/// (`kceGetFaultMethodBufferSize_IMPL`, kernel_ce.c:843-863), the size of the internal channel
/// group's method buffer.
pub const FAULT_METHOD_BUFFER_SIZE_CMD: u32 = 0x2080_2a08;

/// `NV_MEMORY_CACHED` / `NV_MEMORY_UNCACHED` (nv_memory_type.h:30-31): the CPU cache attribute of
/// a memory descriptor, and the cache type of an OS page allocation.
pub const MEMORY_CACHED: u32 = 0;
pub const MEMORY_UNCACHED: u32 = 1;

/// `kfifoGetUserdSizeAlign_HAL`: 512 bytes of USERD (`_memUtilsAllocateUserD`, mem_utils_gm107.c:1038), in a
/// page of its own.
pub const USERD_BYTES: u64 = 0x200;
/// The instance block (one page) and its RAMFC (the first 512 bytes), as for every channel of
/// the layer (`ga10x_objects::channel_alloc_620`).
pub const INSTANCE_BYTES: u64 = 0x1000;
pub const RAMFC_BYTES: u64 = 0x200;

/// The handles of one kernel channel's client and objects. Stock generates them (`channelSetupIDs`,
/// channel_utils.c:51-94); here each instance has fixed ones, its client from the kernel side's reserved range
/// (`gsp_objects::kernel_client`), so they never meet a client's or another instance's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handles {
    pub client: u32,
    pub device: u32,
    pub subdevice: u32,
    /// The channel's internal channel group (kernel_channel.c:375-428, 2818-2828).
    pub group: u32,
    pub vaspace: u32,
    pub channel: u32,
    pub copy: u32,
    /// `hObjectError` (the notifier's virtual memory object, `errNotifierIdVirt`) and
    /// `hUserdMemory[0]` (`hUserD`): named in the channel request only. Stock's are CPU-RM memory
    /// objects GSP-RM never gets, as the layer's request-only handles of client channels.
    pub error_notifier: u32,
    pub userd: u32,
}

/// An object allocated under the channel right after it, with no parameters: stock UVM's `GP100_UVM_SW`
/// (`channelAllocate`, nv_gpu_ops.c:6279-6290: `pRmApi->Alloc(.., channelHandle, .., GP100_UVM_SW, NULL, 0)`, after
/// the channel at :6198-6205 and before `engineAllocate`'s copy object, :6443-6447, 6378-6384). On a GSP client CPU-RM
/// forwards it to GSP-RM as an RPC alloc with no parameters (`RS_FLAGS_CHANNEL_DESCENDANT_COMMON`,
/// resource_list.h:1668-1677 and resource_desc_flags.h:41-45; alloc_free.c:883-937).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extra {
    pub handle: u32,
    pub class: u32,
}

/// Where the channel buffer (pushbuffer, GPFIFO, semaphores) and the notifier are mapped in the channel's VA space,
/// and its sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    /// The channel buffer's first VA and the notifier's VA (4 KiB aligned, the notifier past the buffer).
    pub pb_va: u64,
    pub notifier_va: u64,
    /// The channel buffer's pages (UNCACHED OS pages) and the bytes the CPU may write in it.
    pub channel_pages: u32,
    pub channel_size: u32,
    /// The GPFIFO's offset in the channel buffer and its entries (gpFifoOffset = `pb_va` + this, gpFifoEntries).
    pub gpfifo_offset: u32,
    pub gpfifo_entries: u32,
    /// The notifier bytes the error context covers.
    pub notifier_size: u32,
    /// A channel-buffer word zeroed after the token, if the channel has one (CeUtils' host semaphore,
    /// mem_utils.c:2073-2076).
    pub zero_word: Option<u32>,
    /// The CPU cache type of the channel buffer's OS pages ([`MEMORY_UNCACHED`] or [`MEMORY_CACHED`]): CeUtils
    /// allocates its pushbuffer PCI UNCACHED (mem_utils_gm107.c:141-147); stock UVM's system memory is PCI CACHED
    /// (`nvGpuOpsAllocPhysical`, nv_gpu_ops.c:5085-5090: "all the currently supported platforms are IO coherent").
    /// The GPU maps the buffer SYS_COH either way (`ga10x_kchan::map`).
    pub channel_cache: u32,
    /// The channel-buffer page USERD takes when the instance puts it in system memory
    /// (`ChannelMemory::userd_sysmem`; stock UVM's `uvm_channel_gpput_loc=sys`, nv_gpu_ops.c:6141-6157). `None`: USERD
    /// is always kernel-side video memory (CeUtils' `_memUtilsAllocateUserD`, mem_utils_gm107.c:1017-1084).
    pub userd_page: Option<u32>,
}

impl Geometry {
    /// Whether the geometry fits its own pages: the bytes the CPU may write and the GPFIFO lie inside the
    /// `channel_pages` pages (`KernelCeChannel::pb_write` addresses them through the pages' kernel mapping), and the
    /// notifier holds the error notifications. Each spec asserts it at compile time.
    pub const fn fits(&self) -> bool {
        let bytes = (self.channel_pages as u64) << 12;
        let gpfifo_end = self.gpfifo_offset as u64 + self.gpfifo_entries as u64 * 8;
        self.channel_pages != 0
            && self.channel_size as u64 <= bytes
            && gpfifo_end <= self.channel_size as u64
            && self.gpfifo_entries != 0
            && self.pb_va.is_multiple_of(0x1000)
            && self.notifier_va.is_multiple_of(0x1000)
            && (self.notifier_va >= self.pb_va + bytes || self.notifier_va + 0x1000 <= self.pb_va)
            && self.notifier_size != 0
            && self.notifier_size <= 0x1000
            && match self.userd_page {
                // USERD's page lies in the CPU-writable part and holds no GPFIFO entry
                Some(p) => {
                    (p as u64 + 1) << 12 <= self.channel_size as u64
                        && ((p as u64) << 12 >= gpfifo_end
                            || ((p as u64 + 1) << 12) <= self.gpfifo_offset as u64)
                }
                None => true,
            }
    }
}

/// What one kernel channel instance makes of the shared sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    pub handles: Handles,
    /// `NVOS04_FLAGS` of the channel request (the scrubber's: [`OS04_FLAGS_CHANNEL_SKIP_SCRUBBER`],
    /// mem_utils_gm107.c:1105).
    pub request_flags: u32,
    /// `NV_KERNELCHANNEL_ALLOC_INTERNALFLAGS_UVM_OWNED`: stock UVM marks its channels so (nv_gpu_ops.c:6193-6196);
    /// CPU-RM keeps it only on a kernel-privileged channel (kernel_channel.c:235-236, 316-323) and forwards it in
    /// the RPC's internalFlags (kernel_channel.c:2802-2806). Every channel of this module is kernel-privileged.
    pub uvm_owned: bool,
    /// An object under the channel, allocated right after it ([`Extra`]).
    pub extra: Option<Extra>,
    pub geometry: Geometry,
}

/// A step of the build, for the notes and the error of a failed one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Step {
    /// The device info table and the copy engine choice.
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
    /// The scrubber's self-test (`ga10x_scrub`).
    SelfTest = 17,
    /// The [`Extra`] object under the channel. Numbered after the scrubber's steps, so their numbers in its notes stay.
    Extra = 18,
}

/// The RPCs of the build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rpc {
    Client,
    Device,
    Subdevice,
    VaSpace,
    ServerPdes,
    Channel,
    /// The [`Extra`] object, only for a spec that has one.
    Extra,
    Copy,
    Schedule,
}

impl Rpc {
    /// The scrubber's RPCs in stock's order (no [`Rpc::Extra`]).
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

    /// Every RPC a spec may send, in order: [`Rpc::Extra`] right after the channel and before the copy object, as
    /// stock UVM allocates `GP100_UVM_SW` inside `channelAllocate` before `engineAllocate`'s copy object
    /// (nv_gpu_ops.c:6279-6290, 6443-6447).
    pub const ALL: [Rpc; 9] = [
        Rpc::Client,
        Rpc::Device,
        Rpc::Subdevice,
        Rpc::VaSpace,
        Rpc::ServerPdes,
        Rpc::Channel,
        Rpc::Extra,
        Rpc::Copy,
        Rpc::Schedule,
    ];

    /// The RPCs `spec` sends, in order: [`Rpc::ALL`] without [`Rpc::Extra`] unless the spec has one.
    pub fn order(spec: &Spec) -> impl Iterator<Item = Rpc> {
        let extra = spec.extra.is_some();
        Rpc::ALL
            .into_iter()
            .filter(move |&r| r != Rpc::Extra || extra)
    }

    /// A `GSP_RM_CONTROL` (else a `GSP_RM_ALLOC`).
    pub const fn control(self) -> bool {
        matches!(self, Rpc::ServerPdes | Rpc::Schedule)
    }

    /// `(hClient, hParent, hObject, hClass)` of an alloc, `(hClient, hObject, cmd, 0)` of a
    /// control, with `spec`'s handles. Known difference from stock: the client's root alloc carries hObject = the
    /// client, as every root alloc the R620 layer sends (`gsp_route`, the golden context), which GSP-RM has accepted
    /// on hardware. Stock sends hParent = hObject = NV01_NULL_OBJECT (rpc.h:87-88, forwarded as given by
    /// `rpcRmApiAlloc_GSP`, rpc.c:11778-11780). [`Rpc::Extra`] of a spec without one is `(client, channel, 0, 0)`;
    /// [`Rpc::order`] never yields it.
    pub const fn header_of(self, spec: &Spec, copy_class: u32) -> (u32, u32, u32, u32) {
        let h = &spec.handles;
        match self {
            Rpc::Client => (h.client, 0, h.client, CLASS_ROOT),
            Rpc::Device => (h.client, h.client, h.device, CLASS_DEVICE),
            Rpc::Subdevice => (h.client, h.device, h.subdevice, CLASS_SUBDEVICE),
            Rpc::VaSpace => (h.client, h.device, h.vaspace, CLASS_VASPACE),
            Rpc::ServerPdes => (h.client, h.vaspace, SERVER_PDES_CMD, 0),
            Rpc::Channel => (h.client, h.device, h.channel, CLASS_CHANNEL),
            Rpc::Extra => match spec.extra {
                Some(e) => (h.client, h.channel, e.handle, e.class),
                None => (h.client, h.channel, 0, 0),
            },
            Rpc::Copy => (h.client, h.channel, h.copy, copy_class),
            Rpc::Schedule => (h.client, h.channel, ce_utils::GPFIFO_SCHEDULE_CMD, 0),
        }
    }

    /// The parameter bytes it carries ([`Rpc::Extra`]: none).
    pub const fn params_len(self) -> usize {
        match self {
            Rpc::Client => CLIENT_PARAMS,
            Rpc::Device => DEVICE_PARAMS,
            Rpc::Subdevice => SUBDEVICE_PARAMS,
            Rpc::VaSpace => VASPACE_PARAMS,
            Rpc::ServerPdes => SERVER_PDES_PARAMS,
            Rpc::Channel => channel_620::SIZE,
            Rpc::Extra => 0,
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
            Rpc::Extra => Step::Extra,
            Rpc::Copy => Step::Copy,
            Rpc::Schedule => Step::Schedule,
        }
    }
}

/// The NV0000 parameters of the channel's client: hClient, processID KERNEL_PID (rpc.h:55-73),
/// the rest zero, as the golden context's client.
pub fn client_params(out: &mut [u8], spec: &Spec) -> Result<()> {
    let out = out.get_mut(..CLIENT_PARAMS).ok_or(Error::Truncated)?;
    zero(out);
    wr32(out, 0, spec.handles.client)?;
    wr32(out, 4, KERNEL_PID)
}

/// `NV0080_ALLOC_PARAMETERS` as GSP-RM gets them for the CeUtils device: deviceId 0 (not
/// forwarded; the GPU's instance is 0 anyway, channel_utils.c:150), `hClientShare` = the client
/// (channel_utils.c:151, device_share.c:70, rpc.h:96-108), no target, flags 0, vaSpaceSize 0.
pub fn device_params(out: &mut [u8], spec: &Spec) -> Result<()> {
    let out = out.get_mut(..DEVICE_PARAMS).ok_or(Error::Truncated)?;
    zero(out);
    wr32(out, 4, spec.handles.client)
}

/// `NV2080_ALLOC_PARAMETERS`: subDeviceId 0 (`gpumgrGetSubDeviceInstanceFromGpu`,
/// channel_utils.c:170).
pub fn subdevice_params(out: &mut [u8]) -> Result<()> {
    let out = out.get_mut(..SUBDEVICE_PARAMS).ok_or(Error::Truncated)?;
    zero(out);
    Ok(())
}

/// `NV_VASPACE_ALLOCATION_PARAMETERS` of the channel's own space (scrub deviation (a)): index 0
/// (GPU_NEW), flags [`VASPACE_FLAGS`], the rest 0.
pub fn vaspace_params(out: &mut [u8]) -> Result<()> {
    let out = out.get_mut(..VASPACE_PARAMS).ok_or(Error::Truncated)?;
    zero(out);
    wr32(out, 4, VASPACE_FLAGS)
}

/// The channel request `_memUtilsAllocateChannel` builds (mem_utils_gm107.c:1141-1149,
/// 1184, 1206-1210) for copy engine `ce`, in the layer's 620 layout (`channel_620`, the first
/// REQUEST_MIN bytes): hObjectError the notifier's virtual object, gpFifoOffset the GPFIFO after
/// the pushbuffer (`pbGpuVA + channelPbSize`), the spec's entries and flags, no context
/// share, the VA space, hUserdMemory[0] with offset 0, engineType `NV2080_ENGINE_TYPE_COPY(ce)`.
/// (hObjectBuffer is not forwarded to GSP-RM, kernel_channel.c:2655-2832.)
pub fn channel_request(out: &mut [u8], ce: u32, spec: &Spec) -> Result<()> {
    use channel_620 as c;
    let (h, geo) = (&spec.handles, &spec.geometry);
    let out = out.get_mut(..c::REQUEST_MIN).ok_or(Error::Truncated)?;
    zero(out);
    wr32(out, c::H_OBJECT_ERROR, h.error_notifier)?;
    wr64(
        out,
        c::GPFIFO_OFFSET,
        geo.pb_va.wrapping_add(u64::from(geo.gpfifo_offset)),
    )?;
    wr32(out, c::GPFIFO_ENTRIES, geo.gpfifo_entries)?;
    wr32(out, c::FLAGS, spec.request_flags)?;
    wr32(out, c::H_VA_SPACE, h.vaspace)?;
    wr32(out, c::H_USERD_MEMORY, h.userd)?;
    wr64(out, c::USERD_OFFSET, 0)?;
    wr32(out, c::ENGINE_TYPE, ce_utils::copy_engine_type(ce))
}

/// The memory the kernel side gave the channel.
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
    /// USERD is a page of cached system memory (its DMA address in `userd`), not kernel-side video memory: stock
    /// UVM's USERD with `uvm_channel_gpput_loc=sys`, allocated PCI CACHED by `nvGpuOpsGpuMalloc` (nv_gpu_ops.c:
    /// 6141-6157, 5081-5090) and sent to GSP-RM as CPU-RM describes its memdesc (address space SYSMEM, cache
    /// attribute CACHED; kernel_channel.c:2740-2750), which GSP-RM describes back from the RPC (:2430-2446).
    pub userd_sysmem: bool,
}

/// Whether a system-memory USERD at DMA address `dma` is one the host can reach: page-aligned and below 2^40. GPUs
/// before Hopper have a 40-bit host VA and, stock says, the same PA limit for USERD/GPPut, which is why stock puts
/// GPPut in video memory on them even on coherent platforms (uvm_channel.c:3381-3390: `max_host_va == 1ull << 40`).
pub const fn userd_sysmem_reachable(dma: u64) -> bool {
    dma.is_multiple_of(0x1000) && dma < 1 << 40
}

/// What CPU-RM adds to the request (`kchannelConstruct` + `_kchannelSendChannelAllocRpc`) for the
/// channel: the instance block, RAMFC and USERD as FBMEM UNCACHED (USERD as SYSMEM CACHED when
/// [`ChannelMemory::userd_sysmem`]), the method buffer
/// as cached system memory, the notifier as the error context, a GPU-VA one
/// (`kchannelGetNotifierInfo`'s DMA-mapping case: type CTXDMA, the mapped memdesc at offset 0,
/// the spec's notifier bytes, SYSMEM, CACHED; kernel_channel.c:1997-2043, 608-627), no ECC
/// context, kernel privilege (a kernel client, kernel_channel.c:299-302) and the internal TSG.
pub fn channel_inputs(m: &ChannelMemory, spec: &Spec) -> ChannelInputs {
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
        userd: if m.userd_sysmem {
            system(m.userd, USERD_BYTES)
        } else {
            video(m.userd, USERD_BYTES)
        },
        mthdbuf: system(m.mthd, m.mthd_size),
        error_notifier: Some(system(m.notifier, u64::from(spec.geometry.notifier_size))),
        error_notifier_ctxdma: true,
        ecc_error_notifier: None,
        privilege: gsp_objects::PRIVILEGE_KERNEL,
        process_id: m.process_id,
        internal_tsg: Some((spec.handles.group, m.tsg)),
    }
}

/// The channel's GSP_RM_ALLOC parameters: [`channel_request`] into `request` (REQUEST_MIN bytes), then
/// `gsp_objects::encode_channel_alloc_620` with [`channel_inputs`] into `out` (`channel_620::SIZE` bytes), then
/// `UVM_OWNED` into internalFlags when the spec asks for it: CPU-RM keeps the flag for a kernel-privileged channel
/// (kernel_channel.c:316-323; this one always is) and sets it in the RPC (kernel_channel.c:2802-2806).
pub fn channel_params(
    out: &mut [u8],
    request: &mut [u8],
    ce: u32,
    m: &ChannelMemory,
    spec: &Spec,
) -> Result<()> {
    channel_request(request, ce, spec)?;
    gsp_objects::encode_channel_alloc_620(out, request, &channel_inputs(m, spec))?;
    if spec.uvm_owned {
        let internal = rd32(out, channel_620::INTERNAL_FLAGS)?;
        wr32(
            out,
            channel_620::INTERNAL_FLAGS,
            internal | INTERNAL_FLAGS_UVM_OWNED,
        )?;
    }
    Ok(())
}

/// `NVC0B5_ALLOCATION_PARAMETERS` of the copy object: VERSION_1, `NV2080_ENGINE_TYPE_COPY(ce)`
/// (mem_utils_gm107.c:939-940; stock UVM the same, nv_gpu_ops.c:6365-6367).
pub fn copy_params(out: &mut [u8], ce: u32) -> Result<()> {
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

/// Where the build stands with GSP-RM: whether it may hold the channel's client, and its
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

    /// What may go back when an idle channel is destroyed ([`release_idle`]).
    pub fn release_idle(&self, freed: bool) -> Release {
        release_idle(self.client, freed)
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

/// What the kernel side may release of the channel ([`release`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Release {
    /// The free of the client must be sent first.
    pub free_client: bool,
    /// The channel buffer, notifier, method buffer, USERD, the VA space's tables (and the scrubber's self-test page).
    pub buffers: bool,
    /// The ChID, TSG id and instance block: once GSP-RM may have had a channel on them they stay
    /// reserved for the session (a late `RC_TRIGGERED` names them; the RC check then still finds the kernel channel,
    /// never a channel that reused them).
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

/// The release policy of an idle channel's destroy (managed plan S2 step B: the UVM channel at its GPU's last
/// release, when every push it was given has completed and no RC named it): as [`release`], except that once GSP-RM
/// confirmed the client's free the ChID, TSG id and instance block go too, as stock frees a channel's ChID with the
/// channel (`kchannelFreeHwID_HAL`, kernel_channel.c:1353) and UVM frees its channels with its GPU
/// (`uvm_channel_manager_destroy`, uvm_channel.c). Nothing the channel was given can still be in flight then, so a
/// late `RC_TRIGGERED` cannot name it, and a channel built again later may take the same ids. A channel that was not
/// idle (a timeout, an RC) takes [`release`] instead.
pub const fn release_idle(client: bool, freed: bool) -> Release {
    if !client {
        return Release {
            free_client: false,
            buffers: true,
            channel_ids: true,
        };
    }
    Release {
        free_client: true,
        buffers: freed,
        channel_ids: freed,
    }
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
#[path = "kchan_tests.rs"]
mod tests;
