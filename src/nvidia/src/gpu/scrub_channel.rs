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
//!
//! Since managed plan S2 step A the sequence itself is `kchan`'s, shared with the UVM kernel channel to come; this
//! module keeps the scrubber's [`SPEC`] (its handles, flags and channel geometry), its state, its submission ring and
//! its limits, and re-exports the rest under the names it always had.
#![forbid(unsafe_code)]

use super::ce_utils;
use super::ga10x_gsp::Result;
use super::gsp_objects::ChannelInputs;
use super::kchan::{self, Geometry, Handles, Spec};

pub use super::kchan::{
    release, Build, ChannelMemory, PageRuns, Release, Rpc, Step, CLASS_CHANNEL, CLASS_DEVICE,
    CLASS_ROOT, CLASS_SUBDEVICE, CLASS_VASPACE, CLIENT_PARAMS, COPY_PARAMS, COPY_PARAMS_VERSION_1,
    DEVICE_PARAMS, FAULT_METHOD_BUFFER_SIZE_CMD, INSTANCE_BYTES, KERNEL_PID, MEMORY_CACHED,
    MEMORY_UNCACHED, OS04_FLAGS_CHANNEL_SKIP_SCRUBBER, RAMFC_BYTES, SERVER_PDES_CMD,
    SERVER_PDES_PARAMS, SUBDEVICE_PARAMS, USERD_BYTES, VASPACE_FLAGS, VASPACE_PARAMS,
};

/// The scrubber client's handles. Stock generates them (`channelSetupIDs`, channel_utils.c:51-94);
/// here they are fixed, beside the golden context's client (0xc1e0_f001; RM API clients are
/// 0xc1d0_xxxx), so they never meet a client's. The client is `gsp_objects::kernel_client::SCRUB`.
pub mod handle {
    pub const CLIENT: u32 = super::super::gsp_objects::kernel_client::SCRUB;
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

/// Where the channel buffer (pushbuffer, GPFIFO, semaphores; `ce_utils::CHANNEL_PAGES` pages)
/// and the notifier are mapped in the scrubber's VA space: above GSP-RM's server range
/// ([4 GiB, 4.5 GiB)), where the golden context maps its buffers in its own space. Stock lets
/// `dmaAllocMap` choose (mem_utils_gm107.c:724-746).
pub const PB_VA: u64 = 0x1_2000_0000;
pub const NOTIFIER_VA: u64 = 0x1_2010_0000;

/// The scrubber's channel as `kchan` builds it: the CeUtils channel of stock's PMA scrubber. Its handles
/// ([`handle`]); the request's flags SKIP_SCRUBBER only (mem_utils_gm107.c:1105); not UVM-owned (CeUtils sets no
/// internal flag) and no object under the channel but the copy object (mem_utils_gm107.c:888-961); the CeUtils
/// channel buffer (`ce_utils`: `CHANNEL_PAGES` pages, the GPFIFO after the pushbuffer with `NUM_COPY_BLOCKS` entries,
/// `channelSetupChannelBufferSizes`) at [`PB_VA`], the `CHANNEL_NOTIFIER_SIZE` notifier at [`NOTIFIER_VA`], and the
/// host semaphore zeroed after the token (mem_utils.c:2073-2076).
pub const SPEC: Spec = Spec {
    handles: Handles {
        client: handle::CLIENT,
        device: handle::DEVICE,
        subdevice: handle::SUBDEVICE,
        group: handle::GROUP,
        vaspace: handle::VASPACE,
        channel: handle::CHANNEL,
        copy: handle::COPY,
        error_notifier: handle::ERROR_NOTIFIER,
        userd: handle::USERD,
    },
    request_flags: OS04_FLAGS_CHANNEL_SKIP_SCRUBBER,
    uvm_owned: false,
    extra: None,
    geometry: Geometry {
        pb_va: PB_VA,
        notifier_va: NOTIFIER_VA,
        channel_pages: ce_utils::CHANNEL_PAGES,
        channel_size: ce_utils::CHANNEL_SIZE,
        gpfifo_offset: ce_utils::GPFIFO_OFFSET,
        gpfifo_entries: ce_utils::NUM_COPY_BLOCKS,
        notifier_size: ce_utils::CHANNEL_NOTIFIER_SIZE,
        zero_word: Some(ce_utils::SEMA_OFFSET),
        channel_cache: MEMORY_UNCACHED,
        userd_page: None,
    },
};

const _: () = assert!(SPEC.geometry.fits());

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

impl Rpc {
    /// `Rpc::header_of` with the scrubber's [`SPEC`]: `(hClient, hParent, hObject, hClass)` of an alloc,
    /// `(hClient, hObject, cmd, 0)` of a control.
    pub const fn header(self, copy_class: u32) -> (u32, u32, u32, u32) {
        self.header_of(&SPEC, copy_class)
    }
}

/// The NV0000 parameters of the scrubber's client: hClient, processID KERNEL_PID (rpc.h:55-73),
/// the rest zero, as the golden context's client (`kchan::client_params`).
pub fn encode_client(out: &mut [u8]) -> Result<()> {
    kchan::client_params(out, &SPEC)
}

/// `NV0080_ALLOC_PARAMETERS` of the CeUtils device, `hClientShare` = the client (`kchan::device_params`).
pub fn encode_device(out: &mut [u8]) -> Result<()> {
    kchan::device_params(out, &SPEC)
}

/// `NV2080_ALLOC_PARAMETERS`: subDeviceId 0 (`kchan::subdevice_params`).
pub fn encode_subdevice(out: &mut [u8]) -> Result<()> {
    kchan::subdevice_params(out)
}

/// `NV_VASPACE_ALLOCATION_PARAMETERS` of the scrubber's own space (deviation (a); `kchan::vaspace_params`).
pub fn encode_vaspace(out: &mut [u8]) -> Result<()> {
    kchan::vaspace_params(out)
}

/// The channel request `_memUtilsAllocateChannel` builds (mem_utils_gm107.c:1141-1149, 1184, 1206-1210) for copy
/// engine `ce` (`kchan::channel_request` with [`SPEC`]).
pub fn encode_channel_request(out: &mut [u8], ce: u32) -> Result<()> {
    kchan::channel_request(out, ce, &SPEC)
}

/// What CPU-RM adds to the request for the scrubber's channel (`kchan::channel_inputs` with [`SPEC`]).
pub fn channel_inputs(m: &ChannelMemory) -> ChannelInputs {
    kchan::channel_inputs(m, &SPEC)
}

/// The channel's GSP_RM_ALLOC parameters (`kchan::channel_params` with [`SPEC`]).
pub fn encode_channel(
    out: &mut [u8],
    request: &mut [u8],
    ce: u32,
    m: &ChannelMemory,
) -> Result<()> {
    kchan::channel_params(out, request, ce, m, &SPEC)
}

/// `NVC0B5_ALLOCATION_PARAMETERS` of the copy object (`kchan::copy_params`).
pub fn encode_copy(out: &mut [u8], ce: u32) -> Result<()> {
    kchan::copy_params(out, ce)
}

/// The work-submit token of the channel and the notifier record that carries it (`kchan::work_submit_token`).
pub fn work_submit_token(
    runlist: u32,
    chid: u32,
    time: u64,
) -> (u32, u64, [u8; super::gsp_objects::NV_NOTIFICATION_BYTES]) {
    kchan::work_submit_token(runlist, chid, time)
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

#[cfg(test)]
#[path = "scrub_channel_tests.rs"]
mod tests;
