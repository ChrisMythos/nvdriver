//! The R620 session's UVM kernel copy-engine channel (`UvmCh`, managed plan S2 steps B and C,
//! `nvdriver-work/notes/managed-plan.json`): a kernel channel stock nvidia-uvm would have as its MEMOPS channel, built
//! with the shared constructor (`ga10x_kchan::build` with [`UVM_KCHAN`], `uvm_channel::SPEC`) behind the module
//! parameter `uvm_r620_kchan` (uvm_node.c; 0, the default, never builds it). With 1 it is built and self-tested
//! (step B); with 2 the managed path's TLB invalidates are also pushed on it ([`tlb_invalidate`], step C).
//!
//! Stock (open-gpu-kernel-modules 620.73.04, kernel-open/nvidia-uvm and src/nvidia/src/kernel/rmapi/nv_gpu_ops.c):
//! - lifetime: a GPU's channel manager is made at its first retain and destroyed at its last release (`uvm_gpu_retain`
//!   -> `init_gpu` -> `uvm_channel_manager_create`; `uvm_gpu_release` -> `deinit_gpu`): here [`gpu_retained`] and
//!   [`gpu_released`] from the UVM node's `retain_gpu` / `release_gpu` (UVM_REGISTER_GPU / UNREGISTER and file
//!   release; the RM API node's lock and the UVM lock held, so the build's RPCs may go through the runtime worker);
//! - the channel's first push: `channel_init` (uvm_channel.c:2521-2575): CE SET_OBJECT, then GP100_UVM_SW SET_OBJECT
//!   (`uvm_hal_turing_host_init`), ended and waited for;
//! - a push: `uvm_push_begin` (a GPFIFO entry and pushbuffer room reserved), its methods, `uvm_channel_end_push`
//!   (uvm_channel.c:1495-1601: the tracking semaphore release with a SYS membar, the GPFIFO entry, `mb()`, then
//!   `write_gpu_put`); `uvm_hal_turing_host_write_gpu_put` (uvm_turing_host.c:223-239): the dummy BAR1 read when the
//!   channel has one, the GPPut store, `wmb()`, the work-submit token to the usermode doorbell;
//! - a wait: `uvm_push_wait` polls the tracking semaphore (`uvm_gpu_tracking_semaphore_is_completed`), spinning and
//!   yielding (`uvm_spin_loop`, uvm_common.c:249-275).
//!
//! The submit path never asks the runtime worker for anything (no `MemOp`, no `ScrubKick`, no `RmRequestSlot`): GPPut is
//! a CPU store into the channel's system-memory USERD (or through the write-combined BAR1 mapping into a video-memory
//! USERD), the doorbell a lock-free BAR0 write (`nv_rs_pci_write32_irq`). A ring-producer mutex (`nv_rs_uvm_kchan_lock`,
//! uvm_node.c) serializes the pushes and the progress updates; it is never held across a sleep, an RPC or a worker
//! request. Callers that hold the RM API node's lock (step B's build, self-test and probe) read the live work-submit
//! token from the notifier before the doorbell, as stock does before every doorbell
//! (`uvm_channel_read_work_submit_token`, uvm_channel.h:776-792), through the DMA adapter's shared-word path, which
//! takes its context mutex (`ctx->lock`, dma_adapter.c `shared_word`), a leaf lock (nothing is taken under it). Step C's
//! callers do not hold that lock: they ring with the build's token ([`Token::Built`]) and take no lock but the producer.
//! Every caller is in process context, whatever the `_irq` suffix of the BAR helpers.
//!
//! Lock order, every holder (step C): RM API node lock -> `mmap_lock` -> `nv_rs_uvm_lock` -> producer -> `ctx->lock`.
//! - build, self-test, destroy and the VA-space probe: node lock and `nv_rs_uvm_lock` (UVM ioctls, the UVM file's
//!   release), then the producer per push or poll, then (live token) `ctx->lock`;
//! - step C's managed invalidates ([`tlb_invalidate`]): `nv_rs_uvm_lock` with `mmap_lock` (`.mmap`, `vm_ops->open` /
//!   `->close`, an mm's teardown), or with the node lock (UVM ioctls, the file's release), or alone (module unload);
//!   then the producer, per push and per poll, and nothing under it;
//! - [`session_end`] (`r620_unpublish`, on the runtime worker) and [`rc_triggered`] (the deferred event work): the node
//!   lock, then the producer.
//!
//! No holder of the producer takes another of these locks, an RPC, the RM request slot or the runtime worker, or
//! sleeps; so no cycle runs through it. Without the node lock the layer is proven alive only by [`LIVE`], read under
//! the producer, which [`session_end`] withdraws under the producer before the layer, its BAR1 mapping and the channel
//! buffer can go. All the users of the channel's ring and state other than [`rc_triggered`] and [`session_end`] hold
//! `nv_rs_uvm_lock`, so a build or destroy never runs while a step C invalidate waits.
//!
//! Failure (fail-safe, not stock): a refused RPC, a push the channel does not complete within 4 s, a tracking semaphore
//! that cannot be trusted, or an RC naming the channel makes it Invalid for the rest of the session. Its client is
//! freed as the scrubber's is; the channel buffer and every buffer a push may still have written are quarantined (kept
//! until GSP-RM's unload is confirmed, [`end`]), the ChID, TSG id and instance block stay reserved, and it is not built
//! again in that session. Everything that uses the channel falls back to what it did before. The one designed
//! exception, a first push that does not complete with USERD in system memory, builds the channel once more with USERD
//! in video memory, and from then on every build of the session places USERD there at once ([`UvmCh::userd_vid_only`]),
//! so the 4 s first-push timeout and the ChID, TSG id and instance block it keeps happen at most once per session.
//!
//! The deviations from stock (`uvm_channel` deviations (a)-(f): the internal channel group, its own VA space, system
//! memory GPFIFO and USERD, one pushbuffer chunk, the CE away from the scrubber's, the self-test) and the hardware
//! unknowns it answers (U7, U9, U10) are listed in HANDOFF.md section 0-managed.
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{fence, AtomicPtr, AtomicU64, Ordering};

use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp::{self, EINVAL, EIO, ENOMEM, ETIMEDOUT};
use crate::ga10x_kchan::{self as kc, errno_note, Fail, KchanConfig, KchanNotes, KernelCeChannel};
use nv_rs_core::gpu::ce_utils;
use nv_rs_core::gpu::gsp_client::PteUpdate;
use nv_rs_core::gpu::gsp_objects::{self as objabi, RcTriggered};
use nv_rs_core::gpu::kchan::Step;
use nv_rs_core::gpu::uvm_channel::{self as uc, CeCaps, ChState, Ring};
use nv_rs_core::gpu::uvm_push::{
    self, Address, Aperture, GpfifoSync, Membar, Phys, Push, PushError, Sink,
};

unsafe extern "C" {
    /// The `uvm_r620_kchan` module parameter (uvm_node.c).
    fn nv_rs_uvm_r620_kchan() -> u32;
    /// The `uvm_r620_kchan_hang` module parameter (uvm_node.c; debug only, [`injected_hang`]).
    fn nv_rs_uvm_r620_kchan_hang() -> u32;
    /// The ring-producer mutex (uvm_node.c).
    fn nv_rs_uvm_kchan_lock();
    fn nv_rs_uvm_kchan_unlock();
    fn nv_rs_pci_write32_irq(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_bar1_int_read32_irq(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_bar1_int_write32_irq(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_context_wc_flush();
    fn nv_rs_rmapi_os_alloc_pages(
        count: u64,
        page: u64,
        contiguous: bool,
        cache: u32,
        token: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_os_free_pages(token: u64);
    fn nv_rs_rmapi_os_kernel_map(token: u64, size: u64) -> u32;
    fn nv_rs_rmapi_os_kernel_address(token: u64) -> u64;
    fn nv_rs_rmapi_os_page_dma(gpu_id: u32, token: u64, page_index: u64, dma_out: *mut u64) -> u32;
    fn nv_rs_uvm_dev_get(gpu_id: u32) -> *mut c_void;
    fn nv_rs_uvm_dev_put(dev: *mut c_void);
    fn nv_rs_uvm_chunk_alloc_flags(order: u32, account: bool) -> *mut c_void;
    fn nv_rs_uvm_chunk_free(kva: *mut c_void);
    fn nv_rs_uvm_chunk_dma_map(
        dev: *mut c_void,
        gpu_id: u32,
        kva: *mut c_void,
        size: u64,
        dma_out: *mut u64,
    ) -> i32;
}

/// `NV_ERR_NOT_SUPPORTED`: `ces_validate` found no usable CE, or one without system memory or P2P
/// (uvm_channel.c:2928-2958).
const ST_NOT_SUPPORTED: u32 = 0x56;

/// The buffers the build's self-test copies between (deviation (f)): kernel-side video memory (2 MiB, or 256 KiB when
/// host chunks fell back below order 9), two contiguous system-memory chunks allocated through stock's chunk-size
/// ladder (`uvm_channel::SELF_TEST_CHUNK_ORDERS`: order 9 -> 4 -> 0) with one DMA mapping each (as `uvm_managed` maps
/// its chunks, managed plan U9), and [`uc::SCATTER_PAGES`] OS pages with a DMA mapping each. Valid all-zero (none).
pub(crate) struct TestBufs {
    pub vram: u64,
    pub vram_bytes: u32,
    pub copy_bytes: u32,
    pub dev: *mut c_void,
    pub src: *mut c_void,
    pub src_dma: u64,
    pub dst: *mut c_void,
    pub dst_dma: u64,
    pub scatter: u64,
    pub scatter_cpu: *mut u32,
    pub scatter_dma: [u64; uc::SCATTER_PAGES as usize],
}

/// What a quarantine keeps of the self-test's buffers ([`TestBufs`] without the addresses only pushes need). Valid
/// all-zero.
pub(crate) struct Held {
    pub vram: u64,
    pub vram_bytes: u32,
    pub dev: *mut c_void,
    pub src: *mut c_void,
    pub dst: *mut c_void,
    pub scatter: u64,
}

/// The UVM channel of the R620 GPU (`Ga10xGpu::uvmch`). Valid all-zero (Off, nothing allocated); a new session's layer
/// starts all-zero, so a session restart clears every bit of it.
pub(crate) struct UvmCh {
    pub state: ChState,
    /// The channel failed in this session (a build, a push, an RC): it is not built again until the next session.
    pub failed: bool,
    /// USERD goes into kernel-side video memory for every later build of this session: a build found system-memory
    /// USERD unusable (its first push did not complete with it, the page was out of the host's 40-bit reach, or GSP-RM
    /// refused the channel with it). Session-scoped like `failed`: [`reset`] leaves it, the next session's zeroed layer
    /// clears it. Without it every later CUDA process would pay the 4 s first-push timeout under the RM API node lock
    /// and keep another ChID, TSG id and instance block (step B review, blocking finding).
    pub userd_vid_only: bool,
    /// The UVM registrations of the R620 GPU that hold it (`uvm_gpu_retain` / `uvm_gpu_release`'s count), each
    /// counted only in the session it was made in ([`REGS`]).
    pub users: u32,
    /// This layer's session tag (0 until its first UVM registration; `SESSION_TAGS`): the session a registration
    /// counted in ([`gpu_released`] decrements `users` only for one of this session).
    pub session: u64,
    /// The full registration table was noted in this session.
    pub regs_full_noted: bool,
    /// Its kernel copy-engine channel (`ga10x_kchan`): what GSP-RM may hold of it, CE, ChID, instance block, TSG id,
    /// token, VA space, USERD and the channel buffer (pushbuffer, GPFIFO, tracking semaphore, system-memory USERD).
    pub ch: KernelCeChannel,
    /// GPFIFO entries, pushbuffer room and the tracking semaphore (`uvm_channel::Ring`).
    pub ring: Ring,
    /// The CEs' caps as GSP-RM gave them (`queryCopyEngines`), by CE index.
    pub caps: [CeCaps; uc::COPY_ENGINE_COUNT_MAX],
    /// The kernel-side video memory page whose BAR1 word is read before each GPPut store when USERD is in system
    /// memory (stock's dummy BAR1 mapping, `nvGpuOpsVaSpaceRetainDummyAlloc`, nv_gpu_ops.c:986-1032); 0: none.
    pub dummy_bar1: u64,
    /// The self-test's buffers while a push may target them.
    pub test: TestBufs,
    /// Quarantined after a failure: channel buffers (their OS pages) and the self-test's buffers, kept until GSP-RM's
    /// unload is confirmed ([`end`]). Two channel buffers at most per session: the system-memory-USERD channel whose
    /// first push did not complete, and one channel that failed for good (nothing is built after that).
    pub q_pb_tokens: [u64; 2],
    pub q_test: Held,
    /// The ChID and instance block of the session's first channel whose ids stay reserved after a failure: an RC
    /// naming them is the UVM channel's too ([`rc_triggered`]). A second such channel (one that failed for good after
    /// the system-memory-USERD rebuild) keeps its ids in `ch`, which nothing resets once the channel failed; with
    /// [`Self::userd_vid_only`] no third one is ever built in a session, so every kept kernel ChID is named.
    pub q_chid: u32,
    pub q_inst: u64,
    /// The GPPut + doorbell hand-offs since the build, their summed and longest time (precise clock; unknown U10).
    pub kicks: u64,
    pub kick_ns: u64,
    pub kick_max_ns: u64,
    /// The TLB invalidate probe of a UVM page tree's PDB ran (once per build; unknown U7).
    pub inval_probed: bool,
    /// `uvm_node::vid_pt_stores` at the last [`flush_new_vid_pt`] that was completed, under the producer.
    pub pt_flushed: u64,
}

fn uvm_slot(g: &mut Ga10xGpu) -> &mut KernelCeChannel {
    &mut g.uvmch.ch
}

/// `channel_manager_pick_ces` (uvm_channel.c:3181-3209) for the UVM channel: `queryCopyEngines` (nv_gpu_ops.c:
/// 8745-8838) over the device info table's copy engines the GPU exposes (CPU-RM's engine list,
/// `Ga10xMem::engine_exposed`): per CE `NV2080_CTRL_CMD_CE_GET_PHYSICAL_CAPS` on GSP-RM's internal client and subdevice,
/// as `kceGetDeviceCaps_IMPL` asks it (kernel_ce.c:557-574), and `NV2080_CTRL_CMD_CE_GET_CE_PCE_MASK`, which CPU-RM
/// routes to GSP-RM (here on the internal client too: deviation, the answer is the GPU's); `ces_validate`; `pick_ces`;
/// then stock's MEMOPS CE, away from the VRAM scrubber's (`ce_utils::select_scrub_ce`, built or not) when another CE
/// is usable (`uvm_channel::uvm_channel_ce`). Each CE's caps and PCE mask are noted.
#[inline(never)]
fn uvm_pick_ce(g: &mut Ga10xGpu) -> Result<u32, Fail> {
    let err = |e: i32| Fail::errno(Step::CopyEngine, e);
    // only the queried CEs are supported; the other entries' remaining fields are never read (a whole-table store
    // would emit a memset)
    for c in g.uvmch.caps.iter_mut() {
        c.supported = false;
    }
    let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
    for i in 0..g.num_engines {
        let t = g.engines[i].rm_engine_type;
        if !objabi::is_copy_engine(t) || !g.mem.exposed_engines().contains(t) {
            continue;
        }
        let ce = (t - ce_utils::copy_engine_type(0)) as usize;
        if ce >= uc::COPY_ENGINE_COUNT_MAX {
            continue;
        }
        let mut p = [0u8; uc::CE_GET_PHYSICAL_CAPS_PARAMS];
        nv_rs_core::le::idx::put_u32(&mut p, 0, t);
        match g.rm_control(ic, is, uc::CE_GET_PHYSICAL_CAPS_CMD, &mut p) {
            Ok(0) => {}
            Ok(st) => return Err(Fail::status(Step::CopyEngine, st)),
            Err(e) => return Err(err(e)),
        }
        let tbl = [p[4], p[5]];
        let mut m = [0u8; uc::CE_GET_CE_PCE_MASK_PARAMS];
        nv_rs_core::le::idx::put_u32(&mut m, 0, t);
        match g.rm_control(ic, is, uc::CE_GET_CE_PCE_MASK_CMD, &mut m) {
            Ok(0) => {}
            Ok(st) => return Err(Fail::status(Step::CopyEngine, st)),
            Err(e) => return Err(err(e)),
        }
        let pce = nv_rs_core::le::idx::u32(&m, 4);
        let caps = CeCaps::from_rm(tbl, pce);
        g.uvmch.caps[ce] = caps;
        if mode() == KCHAN_MODE_SELF_TEST {
            ga10x_gsp::note(
                g.pci,
                b"R620 UVM channel: copy engine caps (CE, caps table and supported, PCE mask, usable)\0",
                ce as u64,
                caps.note(),
                u64::from(pce),
                u64::from(uc::ce_is_usable(&caps)),
            );
        }
    }
    if !uc::ces_validate(&g.uvmch.caps) {
        return Err(Fail::status(Step::CopyEngine, ST_NOT_SUPPORTED));
    }
    let preferred = uc::pick_ces(&g.uvmch.caps);
    let exposed = g.mem.exposed_engines();
    let scrub = ce_utils::select_scrub_ce(&g.engines[..g.num_engines], |t| exposed.contains(t));
    let ce = uc::uvm_channel_ce(&g.uvmch.caps, &preferred, scrub).ok_or(Fail::status(
        Step::CopyEngine,
        kc::ST_INSUFFICIENT_RESOURCES,
    ))?;
    if mode() == KCHAN_MODE_SELF_TEST {
        ga10x_gsp::note(
            g.pci,
            b"R620 UVM channel: stock's CE picks (CPU_TO_GPU | GPU_TO_CPU << 8 | GPU_INTERNAL << 16 | GPU_TO_GPU << 24, MEMOPS, scrubber's CE, chosen)\0",
            u64::from(preferred[uc::ChannelType::CpuToGpu as usize])
                | u64::from(preferred[uc::ChannelType::GpuToCpu as usize]) << 8
                | u64::from(preferred[uc::ChannelType::GpuInternal as usize]) << 16
                | u64::from(preferred[uc::ChannelType::GpuToGpu as usize]) << 24,
            u64::from(preferred[uc::ChannelType::MemOps as usize]),
            scrub.map_or(u64::MAX, u64::from),
            u64::from(ce),
        );
    }
    Ok(ce)
}

/// The UVM channel as the shared kernel-channel constructor builds it (`ga10x_kchan`, `uvm_channel::SPEC`).
const fn uvm_kchan(request_userd_sysmem: bool) -> KchanConfig {
    KchanConfig {
        spec: uc::SPEC,
        request_userd_sysmem,
        slot: uvm_slot,
        pick_ce: uvm_pick_ce,
        notes: KchanNotes {
            copy_engine: b"R620 UVM channel: copy engine (engine type, runlist, PBDMA, GRCE)\0",
            chosen: b"R620 UVM channel: copy engine chosen (CE, runlist, PBDMA, engine type)\0",
            rpc: b"R620 UVM channel: RPC (step, object or command, status, errno)\0",
            mapped: b"R620 UVM channel: channel buffer mapped (first DMA address, runs, PTE aperture, uncached)\0",
            built: b"R620 UVM channel: built (ChID, TSG id, token, VA space root)\0",
            userd: b"R620 UVM channel: USERD (in system memory, address, 0 placed / 1 out of the host's 40-bit reach / 2 channel refused with it)\0",
            client_free: b"R620 UVM channel: client free (status, errno)\0",
            free_unconfirmed: b"R620 UVM channel: client free not confirmed, its memory is kept for the session (ChID, TSG id)\0",
            tlb_failed: b"R620 UVM channel: TLB invalidate after the client free failed, its memory is kept for the session (ChID, TSG id)\0",
            ids_kept: b"R620 UVM channel: ChID, TSG id, instance block stay reserved (ChID, TSG id, instance)\0",
        },
    }
}

pub(crate) static UVM_KCHAN: KchanConfig = uvm_kchan(true);
static UVM_KCHAN_VID: KchanConfig = uvm_kchan(false);

/// `uvm_r620_kchan=1`: full diagnostic self-test + verbose per-step notes.
const KCHAN_MODE_SELF_TEST: u32 = 1;

/// `uvm_r620_kchan`: 0 never, 1 build and self-test, 2 the same and (plan step C) the managed invalidates. Anything
/// else is 0.
pub(crate) fn mode() -> u32 {
    uc::kchan_mode(unsafe { nv_rs_uvm_r620_kchan() })
}

/// The channel that takes pushes from a caller without the RM API node's lock (plan step C: the managed path's
/// invalidates under `mmap_lock` and `nv_rs_uvm_lock` only, [`tlb_invalidate`]): the layer whose channel is Ready, and
/// that build's number. Both change only under the producer mutex, with every change of `state` to or from Ready
/// ([`set_state`]). The layer, its write-combined BAR1 mapping and the channel buffer go only after
/// `gsp_client::r620_unpublish` ran [`session_end`], which leaves Ready under the producer: so a holder of the producer
/// that finds the channel here has a live layer and a Ready channel until it drops the producer. Without the node lock
/// nothing else proves the layer alive (`gsp_client::r620_get` only reads the published pointer).
static LIVE: AtomicPtr<Ga10xGpu> = AtomicPtr::new(ptr::null_mut());
static LIVE_BUILD: AtomicU64 = AtomicU64::new(0);
/// Managed plan S5: builds that became `Invalid` or ended with pending pushes (protected by `Producer`).
/// Used by [`ce_tracker_status`] and [`wait_tracker`] so a cleanly destroyed/rebuilt channel never hangs 4 s or leaks
/// CPU chunks, while an `Invalid`/dirty build NEVER allows freeing CPU chunks whose CE DMA may still be in flight.
static mut INVALID_BUILDS: [u64; 16] = [0; 16];
static mut INVALID_BUILDS_NEXT: usize = 0;
static mut INVALID_BUILDS_OVERFLOW: bool = false;

/// Records `build` as dirty/Invalid; caller holds `Producer`.
fn record_invalid_build(build: u64) {
    if build == 0 {
        return;
    }
    unsafe {
        let slots = &mut *ptr::addr_of_mut!(INVALID_BUILDS);
        let count = (*ptr::addr_of!(INVALID_BUILDS_NEXT)).min(slots.len());
        for slot in slots.iter().take(count) {
            if *slot == build {
                return;
            }
        }
        let next = *ptr::addr_of!(INVALID_BUILDS_NEXT);
        if next >= slots.len() {
            *ptr::addr_of_mut!(INVALID_BUILDS_OVERFLOW) = true;
            slots[next % slots.len()] = build;
        } else {
            slots[next] = build;
        }
        *ptr::addr_of_mut!(INVALID_BUILDS_NEXT) = next.saturating_add(1);
    }
}

/// Whether `build` ever became `Invalid` or ended with pending pushes; caller holds `Producer`.
fn is_invalid_build(build: u64) -> bool {
    if build == 0 {
        return true;
    }
    unsafe {
        if *ptr::addr_of!(INVALID_BUILDS_OVERFLOW) {
            return true;
        }
        let slots = &*ptr::addr_of!(INVALID_BUILDS);
        let count = (*ptr::addr_of!(INVALID_BUILDS_NEXT)).min(slots.len());
        for slot in slots.iter().take(count) {
            if *slot == build {
                return true;
            }
        }
        false
    }
}

/// Failure from [`push_live_tracked`]: carries `submitted = Some((build, payload))` whenever the GPFIFO entry was
/// committed before the failure (doorbell EIO or `wait_live` timeout/EIO), so S5 callers record the in-flight CE
/// tracker and set `BLOCK_LEAKED` to prevent DMA UAF on teardown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TrackedPushErr {
    pub errno: i32,
    pub submitted: Option<(u64, u64)>,
}

/// Status of an S5 block's recorded `(build, target_payload)` CE tracker on `UvmCh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CeTracker {
    /// No CE push pending, or `build` drained cleanly to idle before destroy/session stop.
    Done,
    /// `build` is still the live `Ready` channel; carries its current completed payload.
    Live(u64),
    /// `build` became `Invalid` or ended with pending pushes (CE DMA completion unknown).
    Invalid,
}

/// The channel's state becomes `s`; the caller holds the producer mutex. [`LIVE`] follows: published when it becomes
/// Ready (a new build number), withdrawn when it leaves Ready.
fn set_state(g: &mut Ga10xGpu, s: ChState) {
    g.uvmch.state = s;
    let me: *mut Ga10xGpu = g;
    if s == ChState::Ready {
        LIVE_BUILD.store(
            LIVE_BUILD.load(Ordering::Relaxed).wrapping_add(1),
            Ordering::Release,
        );
        LIVE.store(me, Ordering::Release);
    } else if LIVE.load(Ordering::Acquire) == me {
        LIVE.store(ptr::null_mut(), Ordering::Release);
    }
}

/// The Ready channel of the R620 GPU `gpu_id` as [`LIVE`] publishes it (with `build`, only that build of it), for a
/// caller that holds the producer mutex: the layer stays alive while it does.
fn live(gpu_id: u32, build: Option<u64>) -> Option<&'static mut Ga10xGpu> {
    let p = LIVE.load(Ordering::Acquire);
    if p.is_null() || build.is_some_and(|b| b != LIVE_BUILD.load(Ordering::Acquire)) {
        return None;
    }
    // published under the producer the caller holds, withdrawn under it before the layer can go (`session_end`)
    let g = unsafe { &mut *p };
    (g.gpu_id == gpu_id && g.uvmch.state == ChState::Ready).then_some(g)
}

/// The ring producer, held for one push or one progress update (never across a sleep, an RPC or a worker request).
struct Producer;

impl Producer {
    fn lock() -> Self {
        unsafe { nv_rs_uvm_kchan_lock() };
        Producer
    }
}

impl Drop for Producer {
    fn drop(&mut self) {
        unsafe { nv_rs_uvm_kchan_unlock() };
    }
}

/// The producer, taken while the ring has room for one more push. While it has none, the oldest pending push is waited
/// for with the producer dropped, as stock waits for room instead of failing the push (`claim_chunk`,
/// uvm_pushbuffer.c:286-305). `oldest_if_full` says under the producer which payload that is ([`oldest_if_full`]).
fn producer_with_room<C>(
    c: &mut C,
    oldest_if_full: impl Fn(&mut C) -> Result<Option<u64>, i32>,
    wait: impl Fn(&mut C, u64) -> Result<(), i32>,
) -> Result<Producer, i32> {
    loop {
        let producer = Producer::lock();
        let Some(oldest) = oldest_if_full(c)? else {
            return Ok(producer);
        };
        drop(producer);
        wait(c, oldest)?;
    }
}

/// The payload to wait for before `g`'s ring takes another push, after its progress is read; `None`: there is room.
/// Under the producer. EIO: the channel is not Ready.
fn oldest_if_full(g: &mut Ga10xGpu) -> Result<Option<u64>, i32> {
    if g.uvmch.state != ChState::Ready {
        return Err(EIO);
    }
    poll(g).ok_or(EIO)?;
    Ok(g.uvmch.ring.oldest_if_full())
}

/// [`producer_with_room`] for a caller without the RM API node's lock: the channel is found again after every wait.
fn live_producer_with_room(gpu_id: u32) -> Result<Producer, i32> {
    producer_with_room(
        &mut 0u64,
        |build| {
            let g = live(gpu_id, None).ok_or(EIO)?;
            *build = LIVE_BUILD.load(Ordering::Acquire);
            oldest_if_full(g)
        },
        |build, oldest| wait_live(gpu_id, *build, oldest),
    )
}

/// A push's words, stored one at a time with a volatile write into the pushbuffer region the push reserved
/// (`uvm_push::Sink`). The region is the push's alone and no GPFIFO entry covers it until the push is submitted, so a
/// method an encoder refuses halfway (Full) leaves words the GPU never fetches (step A review d); `cap` keeps every
/// write inside the region.
pub(crate) struct PbSink {
    base: *mut u32,
    cap: u32,
}

impl Sink for PbSink {
    fn put(&mut self, index: u32, value: u32) -> uvm_push::Result<()> {
        if index >= self.cap || self.base.is_null() {
            return Err(PushError::Full);
        }
        // inside the reserved region of the channel buffer's kernel mapping (`reserve` checked it lies in the
        // pushbuffer, below `pb_bytes`), which stays mapped while the producer mutex is held and the channel Ready
        unsafe { ptr::write_volatile(self.base.add(index as usize), value) };
        Ok(())
    }
}

/// The tracking semaphore's progress (`uvm_channel_update_progress`, uvm_channel.c:212-276; `Ring::progress`), under
/// the producer mutex. A semaphore that cannot be trusted makes the channel Invalid.
fn poll(g: &mut Ga10xGpu) -> Option<u64> {
    let sem = g.uvmch.ch.pb_read(uc::SEMAPHORE_OFFSET);
    if let Some(done) = g.uvmch.ring.progress(sem) {
        return Some(done);
    }
    if g.uvmch.state == ChState::Ready {
        ga10x_gsp::error(
            g.pci,
            b"R620 UVM channel: tracking semaphore past the work or jumping, Invalid (read, completed, queued)\0",
            u64::from(sem),
            g.uvmch.ring.completed,
            g.uvmch.ring.queued,
            0,
        );
    }
    invalid(g);
    None
}

/// Invalid for the rest of the session; the caller holds the producer mutex ([`set_state`]).
/// Managed plan S5 (`lock_order::uvmch_invalid_quarantine`): also quarantines `UvmPmmPool` under the strict leaf
/// `VramPool` spinlock (`Producer -> VramPool`) so no chunk touched by this channel ever returns to RM's allocator.
fn invalid(g: &mut Ga10xGpu) {
    let me: *mut Ga10xGpu = g;
    if LIVE.load(Ordering::Acquire) == me {
        record_invalid_build(LIVE_BUILD.load(Ordering::Acquire));
    }
    set_state(g, ChState::Invalid);
    g.uvmch.failed = true;
    crate::uvm_node::r620_vram_pool_quarantine_all(g.gpu_id);
}

/// A push begun on the channel ([`begin_push`]): its methods go into [`Self::push`]; [`end_push`] submits it. It holds the ring
/// producer, so between `begin` and `end` the caller must not sleep, send an RPC or ask the runtime worker for
/// anything. Dropped without `end`, nothing is submitted and its pushbuffer room is free again.
pub(crate) struct Pushing {
    pub push: Push<PbSink>,
    offset: u32,
    _producer: Producer,
}

/// `uvm_push_begin` (uvm_push.c): the ring producer, a GPFIFO entry and `uvm_channel::MAX_PUSH_BYTES` of pushbuffer
/// reserved (`Ring::reserve`), after the progress is read. The push takes at most `uvm_channel::BODY_DWORDS` of methods,
/// so its end always fits. A full ring is waited for ([`producer_with_room`]). EIO: the channel is not Ready, or left
/// Ready meanwhile; ETIMEDOUT: the push waited for did not complete.
pub(crate) fn begin_push(g: &mut Ga10xGpu) -> Result<Pushing, i32> {
    let producer = producer_with_room(g, oldest_if_full, |g, oldest| {
        wait(g, oldest, uc::WAIT_SPIN_US).map(|_| ())
    })?;
    begin_push_held(g, producer)
}

/// [`begin_push`] under the producer `producer` the caller took with room in the ring ([`live_producer_with_room`]; it
/// looked the channel up under it, [`live`]).
fn begin_push_held(g: &mut Ga10xGpu, producer: Producer) -> Result<Pushing, i32> {
    if g.uvmch.state != ChState::Ready || g.uvmch.ch.pb_cpu.is_null() {
        return Err(EIO);
    }
    let offset = g.uvmch.ring.reserve().map_err(|_| ga10x_gsp::EBUSY)?;
    // `reserve` keeps the region inside the pushbuffer, which lies inside the mapped channel buffer
    let base = unsafe { g.uvmch.ch.pb_cpu.add((offset / 4) as usize) };
    Ok(Pushing {
        push: Push::new(
            PbSink {
                base,
                cap: uc::MAX_PUSH_BYTES / 4,
            },
            uc::BODY_DWORDS,
        ),
        offset,
        _producer: producer,
    })
}

/// `uvm_push_end` -> `uvm_channel_end_push` (uvm_channel.c:1495-1601): the tracking semaphore release with a SYS membar
/// (`uvm_channel_tracking_semaphore_release`, :1053-1063) and its payload `++queued_value`, the GPFIFO entry
/// (`set_gpfifo_entry`, SYNC PROCEED, :1006), `mb()` (:1008-1012), and [`write_gpu_put`]. Returns the push's tracking
/// payload; wait for it with [`wait`]. EINVAL: the end could not be encoded (nothing committed, the channel stays as it
/// was). Any error once the GPFIFO entry is committed leaves the channel Invalid and is EIO: the entry may or may not
/// reach the GPU. The doorbell carries the live token ([`Token::Live`]): for callers that hold the RM API node's lock.
pub(crate) fn end_push(g: &mut Ga10xGpu, pushing: Pushing) -> Result<u64, i32> {
    end_push_with(g, pushing, Token::Live)
}

/// Which work-submit token a submit rings the doorbell with.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Token {
    /// Read from the notifier before each doorbell, as stock reads it (`uvm_channel_read_work_submit_token`,
    /// uvm_channel.h:776-792), and refused unless it is the build's: for callers that hold the RM API node's lock, whose
    /// read through the layer's system-memory accessor (`g.sys`, the DMA adapter's context mutex) is serialized with
    /// every other user of that accessor.
    Live,
    /// The build's, read from the same notifier word when the channel was built (`ga10x_kchan` token step) and checked
    /// against the notifier at every step B push since: for callers without the node lock (the managed invalidates of
    /// plan step C, under `mmap_lock` and `nv_rs_uvm_lock`), which must not touch `g.sys` (step B review). Deviation
    /// from stock's per-doorbell read: were GSP-RM to rewrite the token (a runlist rebind), the doorbell would carry the
    /// old one, the push would not complete, and the 4 s wait makes the channel Invalid (fail-safe, as a differing live
    /// token makes it at once).
    Built,
}

/// [`end_push`], ringing the doorbell with `token`.
fn end_push_with(g: &mut Ga10xGpu, pushing: Pushing, token: Token) -> Result<u64, i32> {
    let Pushing {
        mut push,
        offset,
        _producer,
    } = pushing;
    push.set_limit(uc::MAX_PUSH_BYTES / 4);
    let payload = uvm_push::next_payload(g.uvmch.ring.queued);
    push.end_semaphore_release(uc::PB_VA + u64::from(uc::SEMAPHORE_OFFSET), payload as u32)
        .map_err(|_| EINVAL)?;
    let bytes = push.dwords() * 4;
    let entry = uvm_push::gpfifo_entry(uc::PB_VA + u64::from(offset), bytes, GpfifoSync::Proceed)
        .ok_or(EINVAL)?;
    let (slot, _, put) = g.uvmch.ring.commit(offset, bytes);
    let at = Ring::gp_entry_offset(slot);
    let ch = &g.uvmch.ch;
    if ch.pb_write(at, entry as u32).is_err() || ch.pb_write(at + 4, (entry >> 32) as u32).is_err()
    {
        // committed: not EINVAL (which callers read as "nothing submitted"), so they fail and quarantine the channel
        invalid(g);
        return Err(EIO);
    }
    // "make sure all the pushbuffer and the GPFIFO entries writes complete before updating GPPUT"
    // (internal_channel_submit_work, uvm_channel.c:1008-1012)
    fence(Ordering::SeqCst);
    write_gpu_put(g, put, token).map(|()| payload)
}

/// One push ([`begin_push`], `body`'s methods, [`end_push`]). Errors: those of both, EINVAL when an encoder refused
/// its inputs and E2BIG when the methods do not fit (nothing submitted in either case).
pub(crate) fn push(
    g: &mut Ga10xGpu,
    body: impl FnOnce(&mut Push<PbSink>) -> uvm_push::Result<()>,
) -> Result<u64, i32> {
    let mut pushing = begin_push(g)?;
    body(&mut pushing.push).map_err(push_errno)?;
    end_push(g, pushing)
}

/// An encoder's refusal as an errno: E2BIG (no room), EINVAL (inputs stock only asserts on).
fn push_errno(e: PushError) -> i32 {
    match e {
        PushError::Full => ga10x_gsp::E2BIG,
        PushError::Invalid => EINVAL,
    }
}

/// `uvm_hal_turing_host_write_gpu_put` (uvm_turing_host.c:223-239), timed (unknown U10):
/// 1. with USERD in system memory, a read of the dummy BAR1 word, so the CPU's earlier BAR1 writes reach the GPU
///    before it reads GPPut (`channelNeedsDummyAlloc`, nv_gpu_ops.c:5858-5868: a GPPut in system memory before Hopper
///    on a non-NVLink system link);
/// 2. GPPut = `put` (USERD +0x8c), a CPU store into the system-memory page, or through the write-combined BAR1 mapping
///    into the video-memory one (no dummy read then, as stock);
/// 3. `wmb()` (`nv_rs_pci_context_wc_flush`: sfence on x86-64, dsb st on arm64);
/// 4. the work-submit token ([`Token`]: with `Live` read from the notifier as `uvm_channel_read_work_submit_token`
///    reads it, uvm_channel.h:787-792, nv_gpu_ops.c:5812-5815, and refused unless it is the channel's; with `Built`
///    the build's), to the usermode doorbell `NVC361_NOTIFY_CHANNEL_PENDING` (the VF window kernel channels ring,
///    `ce_utils::doorbell_register`), a lock-free BAR0 write.
///
/// A failed register access leaves the channel Invalid (the push may or may not have started) and is EIO, its own
/// errno in the klog line: the GPFIFO entry is committed, so no caller may read the error as "nothing submitted"
/// (EINVAL, step B review). Everything here is the channel's own (its buffer, USERD, the layer's BAR1 mapping, BAR0)
/// or, with `Live`, `g.sys`; no lock is taken but, with `Live`, the DMA adapter's leaf context mutex.
fn write_gpu_put(g: &mut Ga10xGpu, put: u32, which: Token) -> Result<(), i32> {
    let pci = g.pci;
    // the entry is committed: no doorbell register (not reachable with the constant usermode base) is a failure of
    // the channel, as every other error from here on
    let Some(doorbell) = ce_utils::doorbell_register(ce_utils::R620_USERMODE_BASE)
    else {
        invalid(g);
        return Err(EIO);
    };
    let token = match which {
        Token::Live => g
            .sys
            .read_u32(g.uvmch.ch.notifier + u64::from(ce_utils::WORK_SUBMIT_TOKEN_INFO32))
            .unwrap_or(0),
        Token::Built => g.uvmch.ch.token,
    };
    if token != g.uvmch.ch.token || token == 0 {
        ga10x_gsp::error(
            pci,
            b"R620 UVM channel: notifier token differs, no doorbell, Invalid (read, expected)\0",
            u64::from(token),
            u64::from(g.uvmch.ch.token),
            0,
            0,
        );
        invalid(g);
        return Err(EIO);
    }
    let start = ga10x_gsp::precise_ns();
    let r = (|| {
        let u = &g.uvmch;
        if u.ch.userd_sysmem {
            let mut dummy = 0u32;
            let rc = unsafe { nv_rs_pci_bar1_int_read32_irq(pci, u.dummy_bar1, &mut dummy) };
            if rc != 0 {
                return Err(rc);
            }
            u.ch.pb_write(uc::USERD_OFFSET + uc::USERD_GP_PUT, put)?;
        } else {
            let rc = unsafe {
                nv_rs_pci_bar1_int_write32_irq(pci, u.ch.userd + u64::from(uc::USERD_GP_PUT), put)
            };
            if rc != 0 {
                return Err(rc);
            }
        }
        unsafe { nv_rs_pci_context_wc_flush() };
        let rc = unsafe { nv_rs_pci_write32_irq(pci, u64::from(doorbell), token) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    })();
    let ns = ga10x_gsp::precise_ns().saturating_sub(start);
    let u = &mut g.uvmch;
    u.kicks = u.kicks.wrapping_add(1);
    u.kick_ns = u.kick_ns.saturating_add(ns);
    u.kick_max_ns = u.kick_max_ns.max(ns);
    if let Err(e) = r {
        ga10x_gsp::error(
            pci,
            b"R620 UVM channel: GPPut or doorbell access failed, Invalid (errno, put, USERD in system memory)\0",
            errno_note(Some(e)),
            u64::from(put),
            u64::from(g.uvmch.ch.userd_sysmem),
            0,
        );
        invalid(g);
        return Err(EIO);
    }
    Ok(())
}

/// `uvm_push_wait` for `payload` (the tracking semaphore reaching it): polls without sleeping for `spin_us`
/// microseconds (stock spins first, `uvm_spin_loop`, uvm_common.c:249-275), then sleeps between polls, for at most
/// `uvm_channel::WAIT_TIMEOUT_US` (4 s, `GPU_TIMEOUT_DEFAULT`). The producer mutex is taken for each poll only.
/// `Ok(ns)`: the precise time from the call to the poll that saw it complete. A timeout leaves the channel Invalid
/// (ETIMEDOUT); an Invalid channel is EIO at once (no 4 s stall per caller once it failed).
pub(crate) fn wait(g: &mut Ga10xGpu, payload: u64, spin_us: u64) -> Result<u64, i32> {
    let (start, pstart) = (ga10x_gsp::now_ns(), ga10x_gsp::precise_ns());
    loop {
        let (done, state) = {
            let _p = Producer::lock();
            let state = if poll(g).is_some() {
                g.uvmch.state
            } else {
                ChState::Invalid
            };
            (g.uvmch.ring.completed(payload), state)
        };
        if done {
            return Ok(ga10x_gsp::precise_ns().saturating_sub(pstart));
        }
        if state != ChState::Ready {
            return Err(EIO);
        }
        let pause = uc::wait_pause(ga10x_gsp::precise_ns().saturating_sub(pstart), spin_us);
        if pause != uc::WaitPause::Sleep {
            pause_wait(pause);
            continue;
        }
        if ga10x_gsp::now_ns().saturating_sub(start) > uc::WAIT_TIMEOUT_US * 1000 {
            let _p = Producer::lock();
            ga10x_gsp::error(
                g.pci,
                b"R620 UVM channel: wait timed out, Invalid (payload, completed, queued, GPFIFO put)\0",
                payload,
                g.uvmch.ring.completed,
                g.uvmch.ring.queued,
                u64::from(g.uvmch.ring.cpu_put),
            );
            invalid(g);
            return Err(ETIMEDOUT);
        }
        pause_wait(pause);
    }
}

/// The pause between two looks of [`wait`] and [`wait_live`], which hold no lock of the channel meanwhile.
fn pause_wait(pause: uc::WaitPause) {
    match pause {
        uc::WaitPause::Relax => (0..uc::WAIT_RELAX_HINTS).for_each(|_| core::hint::spin_loop()),
        uc::WaitPause::Step => ga10x_gsp::busy_us(1),
        uc::WaitPause::Sleep => ga10x_gsp::sleep_us(20),
    }
}

/// [`push`] then [`wait`] with the self-test's spin, for the self-test: `(payload, ns from submit to completion)`.
fn push_wait(
    g: &mut Ga10xGpu,
    body: impl FnOnce(&mut Push<PbSink>) -> uvm_push::Result<()>,
) -> Result<u64, i32> {
    let payload = push(g, body)?;
    wait(g, payload, uc::WAIT_SPIN_US)
}

/// One UVM registration of the R620 GPU counted towards the channel's users: its UVM file (`owner`, 0 a free slot) and
/// GPU, the session it counted in (`UvmCh::session`) and when it was made (`seq`, so a release takes the file's latest).
#[derive(Clone, Copy)]
struct Registration {
    owner: usize,
    gpu_id: u32,
    session: u64,
    seq: u64,
}

/// How many registrations are counted at once. A registration past them is not counted (noted once per session): the
/// channel then goes with the last counted one, and callers fall back to the worker's invalidates.
const REGISTRATIONS: usize = 256;

/// The counted registrations ([`Registration`]), used only under `nv_rs_uvm_lock` (every retain and release holds it).
/// Outside the per-session layer, so a registration made before a session restart is recognized at its release and
/// does not decrement the new session's count (step B review).
static mut REGS: [Registration; REGISTRATIONS] = [Registration {
    owner: 0,
    gpu_id: 0,
    session: 0,
    seq: 0,
}; REGISTRATIONS];
static REG_SEQ: AtomicU64 = AtomicU64::new(0);
/// The last session tag handed to a layer ([`UvmCh::session`]); 0 is none.
static SESSION_TAGS: AtomicU64 = AtomicU64::new(0);

fn regs() -> &'static mut [Registration; REGISTRATIONS] {
    // only under nv_rs_uvm_lock ([`REGS`])
    unsafe { &mut *ptr::addr_of_mut!(REGS) }
}

/// The UVM node retained the R620 GPU `gpu_id` for the UVM file `owner` (`KernelUvmBackend::retain_gpu`,
/// UVM_REGISTER_GPU; the RM API node's lock and the UVM lock held). The registration is counted in this session; the
/// first one with `uvm_r620_kchan` >= 1 builds and self-tests the channel, as stock's first `uvm_gpu_retain` makes the
/// GPU's channel manager; a channel that failed in this session is not built again.
#[inline(never)]
pub(crate) fn gpu_retained(gpu_id: u32, owner: usize) {
    if mode() == 0 || owner == 0 {
        return;
    }
    let Some(g) = crate::ga10x::get(gpu_id).filter(|g| g.gmc()) else {
        return;
    };
    if g.uvmch.session == 0 {
        g.uvmch.session = SESSION_TAGS.load(Ordering::Relaxed).wrapping_add(1).max(1);
        SESSION_TAGS.store(g.uvmch.session, Ordering::Relaxed);
    }
    let Some(slot) = regs().iter_mut().find(|r| r.owner == 0) else {
        if !g.uvmch.regs_full_noted {
            g.uvmch.regs_full_noted = true;
            ga10x_gsp::error(
                g.pci,
                b"R620 UVM channel: registration table full, this registration is not counted (users, slots)\0",
                u64::from(g.uvmch.users),
                REGISTRATIONS as u64,
                0,
                0,
            );
        }
        return;
    };
    let seq = REG_SEQ.load(Ordering::Relaxed).wrapping_add(1);
    REG_SEQ.store(seq, Ordering::Relaxed);
    *slot = Registration {
        owner,
        gpu_id,
        session: g.uvmch.session,
        seq,
    };
    g.uvmch.users = g.uvmch.users.saturating_add(1);
    if g.uvmch.users == 1 && g.uvmch.state == ChState::Off && !g.uvmch.failed {
        build_and_test(g);
    }
}

/// The UVM node released the R620 GPU `gpu_id` for the UVM file `owner` (`release_gpu`: UVM_UNREGISTER_GPU, a failed
/// registration, a file's release; the RM API node's lock and the UVM lock held). The file's latest counted
/// registration goes; it lowers the count only in the session it was counted in (`uvm_channel::registration_counts`),
/// and the last one destroys the channel ([`destroy`]), as stock's last `uvm_gpu_release` destroys the GPU's channel
/// manager.
#[inline(never)]
pub(crate) fn gpu_released(gpu_id: u32, owner: usize) {
    if mode() == 0 || owner == 0 {
        return;
    }
    let Some(reg) = regs()
        .iter_mut()
        .filter(|r| r.owner == owner && r.gpu_id == gpu_id)
        .max_by_key(|r| r.seq)
    else {
        // never counted (no layer at its retain, or the table was full)
        return;
    };
    let session = reg.session;
    reg.owner = 0;
    let Some(g) = crate::ga10x::get(gpu_id).filter(|g| g.gmc()) else {
        return;
    };
    if !uc::registration_counts(session, g.uvmch.session) {
        ga10x_gsp::note(
            g.pci,
            b"R620 UVM channel: release of a registration from an earlier session, not counted (its session, this session, users)\0",
            session,
            g.uvmch.session,
            u64::from(g.uvmch.users),
            0,
        );
        return;
    }
    if g.uvmch.users == 0 {
        return;
    }
    g.uvmch.users -= 1;
    if g.uvmch.users == 0 {
        // the replayable fault buffer's IRQ / poller stops before the channel goes, its UNREGISTER after (managed plan
        // S3b / S7; stock's `remove_gpu`: `uvm_parent_gpu_disable_isr`, then `deinit_gpu`, then `deinit_parent_gpu` ->
        // the fault buffer's deinit, uvm_gpu.c:2886-2900, 1805-1814); nothing with 0 or 1
        crate::uvm_r620::before_channel_destroy(g);
        // managed plan S5: disarm refill and release/quarantine buffered VRAM pool chunks under RmapiNode before
        // destroying UvmCh
        crate::uvm_node::r620_vram_pool_last_release(g.gpu_id);
        destroy(g);
        crate::uvm_r620::last_release(g);
    }
}

/// How one build ended.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Built {
    /// Built, its first push completed: Ready.
    Ready,
    /// With USERD in system memory the first push did not complete: quarantined, build it again with USERD in video
    /// memory.
    RetryVideo,
    /// Invalid (logged and released by [`fail`]).
    Failed,
}

/// Builds the channel and runs its self-test (deviation (f)). USERD goes into system memory first (deviation (c)); if
/// the channel's first push, `channel_init`'s, does not complete there (the host cannot read that GPPut), the channel
/// is quarantined and built once more with USERD in kernel-side video memory, through the write-combined BAR1
/// mapping, stock's default (uvm_channel.c:3393-3398). Any other failure leaves it Invalid. Self-test buffers fall
/// back from order 9 through `uvm_channel::SELF_TEST_CHUNK_ORDERS` down to order 0 under host memory fragmentation;
/// only when allocation still fails completely does the build end cleanly as Off, not failed, built again at a later
/// first registration (preserving S4b fix 1's eager fallback while the channel is Off).
///
/// Once a build of the session found system-memory USERD unusable ([`UvmCh::userd_vid_only`]), every later build of
/// the session (the next CUDA process's, after a clean destroy) goes straight to video-memory USERD: system memory is
/// tried, and its 4 s first-push timeout paid, at most once per session.
#[inline(never)]
fn build_and_test(g: &mut Ga10xGpu) {
    let (start, pstart) = (ga10x_gsp::now_ns(), ga10x_gsp::precise_ns());
    // `build_once` returns RetryVideo only for a system-memory USERD build, so only while `userd_vid_only` was still
    // false, and it sets the flag with it: the second build below is the session's only rebuild
    let built = match build_once(g, !g.uvmch.userd_vid_only) {
        Built::RetryVideo if !g.uvmch.ch.held => {
            g.uvmch.failed = false;
            build_once(g, false)
        }
        b => b,
    };
    if built != Built::Ready {
        return;
    }
    if mode() >= uc::KCHAN_MODE_INVALIDATES && unsafe { nv_rs_uvm_r620_kchan_hang() } != 1 {
        // Production retain (`uvm_r620_kchan >= 2`): finish `channel_init` (`GP100_UVM_SW`
        // `SET_OBJECT` on subchannel 5 after `build_once`'s `ce_init`) without allocating or
        // running the ~15 ms diagnostic copy benchmark suite (`uvm_r620_kchan == 1` only).
        match push_wait(g, |p| p.host_init()) {
            Ok(_) => {
                if crate::gsp_route::route_trace() {
                    let u = &g.uvmch;
                    ga10x_gsp::note(
                        g.pci,
                        b"R620 UVM channel: Ready (ChID, TSG id, CE, build and init ns)\0",
                        u64::from(u.ch.chid),
                        u64::from(u.ch.tsg),
                        u64::from(u.ch.ce),
                        ga10x_gsp::now_ns().saturating_sub(start),
                    );
                }
            }
            Err(e) => fail(g, Fail::errno(Step::SelfTest, e), true),
        }
        return;
    }
    if let Err(e) = alloc_test(g) {
        ga10x_gsp::error(
            g.pci,
            b"R620 UVM channel: self-test buffers unavailable, channel destroyed unused, built again at a later first registration (errno)\0",
            errno_note(Some(e)),
            0,
            0,
            0,
        );
        free_test(g);
        destroy(g);
        return;
    }
    match self_test(g) {
        Ok(()) => {
            let u = &g.uvmch;
            ga10x_gsp::note(
                g.pci,
                b"R620 UVM channel: self-test pass, Ready (ChID, CE, build and self-test ns, precise ns)\0",
                u64::from(u.ch.chid),
                u64::from(u.ch.ce),
                ga10x_gsp::now_ns().saturating_sub(start),
                ga10x_gsp::precise_ns().saturating_sub(pstart),
            );
            if unsafe { nv_rs_uvm_r620_kchan_hang() } == 1 {
                injected_hang(g);
            }
        }
        Err(f) => fail(g, f, true),
    }
}

/// The injected hang (`uvm_r620_kchan_hang=1`, debug only; managed plan S2 hardware validation "Injected fault"), after
/// a passed self-test: one push of a host semaphore acquire that nothing satisfies (`uvm_channel::HANG_SEMAPHORE_OFFSET`,
/// `HANG_PAYLOAD`; `uvm_hal_turing_host_semaphore_acquire`, uvm_turing_host.c:109-127, whose ACQUIRE_SWITCH_TSG lets
/// the TSG switch away while it waits), waited for as every self-test push. The 4 s wait times out and [`fail`] takes
/// the failure path a real hang would: Invalid for the session, the channel buffer quarantined, the client freed (GSP-RM
/// tears down a channel waiting in the acquire), the ids kept. Every later use falls back (with `uvm_r620_kchan=2` the
/// managed invalidates go to the runtime worker). Not stock.
#[inline(never)]
fn injected_hang(g: &mut Ga10xGpu) {
    let va = uc::PB_VA + u64::from(uc::HANG_SEMAPHORE_OFFSET);
    ga10x_gsp::note(
        g.pci,
        b"R620 UVM channel: injected hang, a semaphore acquire nothing satisfies is pushed (VA, payload, ChID, 0)\0",
        va,
        u64::from(uc::HANG_PAYLOAD),
        u64::from(g.uvmch.ch.chid),
        0,
    );
    match push_wait(g, |p| p.host_semaphore_acquire(va, uc::HANG_PAYLOAD)) {
        Ok(ns) => {
            ga10x_gsp::error(
                g.pci,
                b"R620 UVM channel: injected hang completed, Invalid all the same (round trip ns, semaphore word)\0",
                ns,
                u64::from(g.uvmch.ch.pb_read(uc::HANG_SEMAPHORE_OFFSET)),
                0,
                0,
            );
            fail(g, Fail::errno(Step::SelfTest, EIO), true);
        }
        Err(e) => fail(g, Fail::errno(Step::SelfTest, e), true),
    }
}

/// One build of the channel with USERD in system memory (`sysmem`) or video memory, its submit path checked, and
/// `channel_init`'s first push: the CE's SET_OBJECT (uvm_channel.c:2559-2560, `uvm_hal_turing_ce_init`); its second
/// half, GP100_UVM_SW's SET_OBJECT, is the self-test's last step.
#[inline(never)]
fn build_once(g: &mut Ga10xGpu, sysmem: bool) -> Built {
    reset(g);
    let cfg = if sysmem { &UVM_KCHAN } else { &UVM_KCHAN_VID };
    if let Err(f) = kc::build(g, cfg) {
        fail(g, f, false);
        return Built::Failed;
    }
    if sysmem && !g.uvmch.ch.userd_sysmem {
        // the build moved USERD to video memory (its page out of the host's reach, `USERD (1, ..., 1)`, or GSP-RM
        // refused the channel with it, `USERD (0, ..., 2)`): later builds of the session do not try system memory
        g.uvmch.userd_vid_only = true;
    }
    if let Err(f) = prepare_submit(g) {
        fail(g, f, false);
        return Built::Failed;
    }
    {
        let _p = Producer::lock();
        set_state(g, ChState::Ready);
    }
    let u = &g.uvmch;
    if mode() == KCHAN_MODE_SELF_TEST {
        ga10x_gsp::note(
            g.pci,
            b"R620 UVM channel: submit path (USERD in system memory, USERD, dummy BAR1 word, doorbell)\0",
            u64::from(u.ch.userd_sysmem),
            u.ch.userd,
            u.dummy_bar1,
            u64::from(ce_utils::doorbell_register(ce_utils::R620_USERMODE_BASE).unwrap_or(0)),
        );
    }
    match push_wait(g, |p| p.ce_init(ce_utils::AMPERE_DMA_COPY_B)) {
        Ok(_) => Built::Ready,
        Err(ETIMEDOUT) if g.uvmch.ch.userd_sysmem => {
            // once per session: every later build places USERD in video memory at once
            g.uvmch.userd_vid_only = true;
            ga10x_gsp::error(
                g.pci,
                b"R620 UVM channel: first push did not complete with USERD in system memory, building again with video-memory USERD (ChID, USERD, put)\0",
                u64::from(g.uvmch.ch.chid),
                g.uvmch.ch.userd,
                u64::from(g.uvmch.ring.cpu_put),
                0,
            );
            fail(g, Fail::errno(Step::SelfTest, ETIMEDOUT), true);
            Built::RetryVideo
        }
        Err(e) => {
            fail(g, Fail::errno(Step::SelfTest, e), true);
            Built::Failed
        }
    }
}

/// A fresh channel's state (a clean destroy, or before the second build): everything but the session's failure flag,
/// its USERD placement decision (`userd_vid_only`), the registration count and session tag, and the quarantine.
fn reset(g: &mut Ga10xGpu) {
    {
        let _p = Producer::lock();
        set_state(g, ChState::Off);
    }
    for c in [&INVAL_DONE, &INVAL_NS, &INVAL_MAX_NS, &INVAL_FELL_BACK] {
        c.store(0, Ordering::Relaxed);
    }
    let u = &mut g.uvmch;
    u.ring.restart();
    u.ch.build = Default::default();
    u.ch.held = false;
    u.ch.chid = 0;
    u.ch.tsg = 0;
    u.ch.inst = 0;
    u.ch.token = 0;
    u.ch.userd = 0;
    u.ch.userd_sysmem = false;
    u.ch.pb_forget();
    u.dummy_bar1 = 0;
    u.kicks = 0;
    u.kick_ns = 0;
    u.kick_max_ns = 0;
    u.inval_probed = false;
}

/// What the submit path needs past the build: with USERD in system memory, the dummy BAR1 word (a kernel-side video
/// memory page; stock allocates one 4 KiB video page per VA space and CPU-maps it through BAR1,
/// `nvGpuOpsVaSpaceRetainDummyAlloc`, nv_gpu_ops.c:986-1032), read once here; with USERD in video memory, a read of
/// its GPPut through the write-combined BAR1 mapping. Either needs the layer's BAR1 mapping (`Ga10xMem::map_bar1_wc`):
/// without it the channel cannot be rung (ENOENT).
fn prepare_submit(g: &mut Ga10xGpu) -> Result<(), Fail> {
    let err = |e: i32| Fail::errno(Step::SelfTest, e);
    let pci = g.pci;
    let mut v = 0u32;
    if g.uvmch.ch.userd_sysmem {
        let page = g.mem.alloc(0x1000, 0x1000).ok_or(err(ENOMEM))?;
        g.uvmch.dummy_bar1 = page;
        let rc = unsafe { nv_rs_pci_bar1_int_read32_irq(pci, page, &mut v) };
        if rc != 0 {
            return Err(err(rc));
        }
    } else {
        let rc = unsafe {
            nv_rs_pci_bar1_int_read32_irq(
                pci,
                g.uvmch.ch.userd + u64::from(uc::USERD_GP_PUT),
                &mut v,
            )
        };
        if rc != 0 {
            return Err(err(rc));
        }
    }
    Ok(())
}

/// A failed build or push: Invalid for the session, the failure logged, and what may go released (`ga10x_kchan::release`
/// with the failure policy: the client freed, nothing below it before GSP-RM confirmed that free, the ChID, TSG id and
/// instance block kept once GSP-RM had the channel). With `submitted` a push may still be in flight, so the channel
/// buffer's pages and the self-test's buffers are quarantined first (kept until GSP-RM's unload is confirmed, [`end`]).
#[inline(never)]
fn fail(g: &mut Ga10xGpu, f: Fail, submitted: bool) {
    let b = g.uvmch.ch.build;
    ga10x_gsp::error(
        g.pci,
        b"R620 UVM channel: Invalid, the managed path keeps its own invalidates (step, RM status, errno, client | channel << 1 | pushes submitted << 2)\0",
        f.step as u64,
        u64::from(f.status),
        errno_note(Some(f.errno)),
        u64::from(b.client) | u64::from(b.channel) << 1 | u64::from(submitted) << 2,
    );
    {
        let _p = Producer::lock();
        invalid(g);
    }
    if submitted {
        quarantine(g);
    } else {
        free_test(g);
    }
    release_failed(g);
}

/// The release of a failed channel (`ga10x_kchan::release`, the failure policy), its pages already quarantined when a
/// push may still be in flight: the client freed, the ChID and instance block remembered for the RC check while they
/// stay reserved, the dummy BAR1 page freed (no push writes it) unless GSP-RM may still hold the client.
fn release_failed(g: &mut Ga10xGpu) {
    let (chid, inst) = (g.uvmch.ch.chid, g.uvmch.ch.inst);
    if !kc::release(g, &UVM_KCHAN) && chid != 0 && g.uvmch.q_chid == 0 {
        // the ids stay reserved: an RC naming them later is still this channel's
        (g.uvmch.q_chid, g.uvmch.q_inst) = (chid, inst);
    }
    let dummy = g.uvmch.dummy_bar1;
    if dummy != 0 && !g.uvmch.ch.held {
        g.mem.free(dummy, 0x1000);
        g.uvmch.dummy_bar1 = 0;
    }
}

/// The channel buffer's pages and the self-test's buffers move to the quarantine: no release frees them, [`end`] does
/// once GSP-RM's unload is confirmed (the self-test's video memory goes with the layer). Two channel buffers at most
/// are quarantined per session, each in its own slot: the system-memory-USERD channel whose first push did not
/// complete (the session's only rebuild follows it, [`UvmCh::userd_vid_only`]), and one channel that failed for good
/// (nothing is built after it). The self-test's buffers exist only during a Ready channel's self-test, so one set at
/// most is quarantined. Were both slots taken (not reachable), the pages are never freed rather than freed early.
fn quarantine(g: &mut Ga10xGpu) {
    let pci = g.pci;
    let u = &mut g.uvmch;
    let pb = u.ch.pb_token;
    if pb != 0 {
        match u.q_pb_tokens.iter_mut().find(|t| **t == 0) {
            Some(slot) => *slot = pb,
            None => ga10x_gsp::error(
                pci,
                b"R620 UVM channel: quarantine full, a channel buffer is kept for the module's life (pages token, ChID)\0",
                pb,
                u64::from(u.ch.chid),
                0,
                0,
            ),
        }
        u.ch.pb_forget();
        // a system-memory USERD is a page of that buffer
        if u.ch.userd_sysmem {
            u.ch.userd = 0;
            u.ch.userd_sysmem = false;
        }
    }
    let (t, q) = (&mut u.test, &mut u.q_test);
    if q.vram == 0 && q.src.is_null() && q.dst.is_null() && q.scatter == 0 {
        (q.vram, q.vram_bytes, q.dev, q.src, q.dst, q.scatter) =
            (t.vram, t.vram_bytes, t.dev, t.src, t.dst, t.scatter);
        (
            t.vram,
            t.vram_bytes,
            t.copy_bytes,
            t.dev,
            t.src,
            t.dst,
            t.scatter,
        ) = (0, 0, 0, ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), 0);
        (t.src_dma, t.dst_dma) = (0, 0);
        t.scatter_cpu = ptr::null_mut();
    }
}

/// The self-test's buffers go (no push targets them any more). The system-memory chunks' DMA mappings go with them
/// (`nv_rs_uvm_chunk_free`).
fn free_test(g: &mut Ga10xGpu) {
    let t = &mut g.uvmch.test;
    let held = Held {
        vram: t.vram,
        vram_bytes: t.vram_bytes,
        dev: t.dev,
        src: t.src,
        dst: t.dst,
        scatter: t.scatter,
    };
    (
        t.vram,
        t.vram_bytes,
        t.copy_bytes,
        t.dev,
        t.src,
        t.dst,
        t.scatter,
    ) = (0, 0, 0, ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), 0);
    (t.src_dma, t.dst_dma) = (0, 0);
    t.scatter_cpu = ptr::null_mut();
    free_held(g, &held, true);
}

/// Frees `h`: its video memory when `vram` (else it goes with the layer), its chunks with their DMA mappings, its
/// pages, and the device reference.
fn free_held(g: &mut Ga10xGpu, h: &Held, vram: bool) {
    if vram && h.vram != 0 && h.vram_bytes != 0 {
        g.mem.free(h.vram, u64::from(h.vram_bytes));
    }
    unsafe {
        if !h.src.is_null() {
            nv_rs_uvm_chunk_free(h.src);
        }
        if !h.dst.is_null() {
            nv_rs_uvm_chunk_free(h.dst);
        }
        if h.scatter != 0 {
            nv_rs_rmapi_os_free_pages(h.scatter);
        }
        if !h.dev.is_null() {
            nv_rs_uvm_dev_put(h.dev);
        }
    }
}

/// The self-test's buffers: two contiguous system-memory chunks allocated through stock's chunk-size ladder
/// (`uvm_channel::SELF_TEST_CHUNK_ORDERS`: order 9 -> 4 -> 0, `account = false` since these are driver-internal
/// scratch buffers, not user VA-block pages) with one DMA mapping each, kernel-side video memory sized for both
/// contiguous and scattered copies, and the scattered 4 KiB pages with one DMA mapping each.
#[inline(never)]
fn alloc_test(g: &mut Ga10xGpu) -> Result<(), i32> {
    let dev = unsafe { nv_rs_uvm_dev_get(g.gpu_id) };
    if dev.is_null() {
        // without the GPU's device `nv_rs_uvm_chunk_dma_map` gives the CPU physical address, not an IOVA
        // (uvm_node.c, the `!dev` branch), which a translating IOMMU would fault on: no self-test (the clean Off path)
        return Err(ga10x_gsp::ENODEV);
    }
    g.uvmch.test.dev = dev;
    let gpu_id = g.gpu_id;
    let pair = uc::alloc_self_test_pair(
        |order, bytes| {
            let kva = unsafe { nv_rs_uvm_chunk_alloc_flags(order, false) };
            if kva.is_null() {
                return Err(uc::ChunkTryErr::NoMemory);
            }
            let mut dma = 0u64;
            let rc =
                unsafe { nv_rs_uvm_chunk_dma_map(dev, gpu_id, kva, u64::from(bytes), &mut dma) };
            if rc == 0 {
                Ok((kva, dma))
            } else {
                unsafe { nv_rs_uvm_chunk_free(kva) };
                if rc == ENOMEM {
                    Err(uc::ChunkTryErr::NoMemory)
                } else {
                    Err(uc::ChunkTryErr::Fatal(rc))
                }
            }
        },
        |(kva, _)| unsafe { nv_rs_uvm_chunk_free(kva) },
    )
    .map_err(|e| match e {
        uc::ChunkTryErr::NoMemory => ENOMEM,
        uc::ChunkTryErr::Fatal(rc) => rc,
    })?;
    {
        let t = &mut g.uvmch.test;
        (t.src, t.src_dma) = pair.src;
        (t.dst, t.dst_dma) = pair.dst;
        t.copy_bytes = pair.copy_bytes;
    }
    g.uvmch.test.vram = g
        .mem
        .alloc(u64::from(pair.vram_bytes), 0x1000)
        .ok_or(ENOMEM)?;
    g.uvmch.test.vram_bytes = pair.vram_bytes;
    let n = u64::from(uc::SCATTER_PAGES);
    let mut token = 0u64;
    let st = unsafe {
        nv_rs_rmapi_os_alloc_pages(
            n,
            0x1000,
            false,
            nv_rs_core::gpu::kchan::MEMORY_CACHED,
            &mut token,
        )
    };
    if st != 0 {
        return Err(ENOMEM);
    }
    g.uvmch.test.scatter = token;
    if unsafe { nv_rs_rmapi_os_kernel_map(token, n << 12) } != 0 {
        return Err(ENOMEM);
    }
    let cpu = (unsafe { nv_rs_rmapi_os_kernel_address(token) }) as usize as *mut u8;
    if cpu.is_null() {
        return Err(ENOMEM);
    }
    g.uvmch.test.scatter_cpu = cpu.cast();
    for i in 0..uc::SCATTER_PAGES as usize {
        let mut dma = 0u64;
        if unsafe { nv_rs_rmapi_os_page_dma(g.gpu_id, token, i as u64, &mut dma) } != 0 {
            return Err(ENOMEM);
        }
        g.uvmch.test.scatter_dma[i] = dma;
    }
    if pair.fell_back {
        ga10x_gsp::note(
            g.pci,
            b"R620 UVM channel: self-test chunks fell back below order 9 (src order, dst order, copy bytes, vram bytes)\0",
            u64::from(pair.src_order),
            u64::from(pair.dst_order),
            u64::from(pair.copy_bytes),
            u64::from(pair.vram_bytes),
        );
    }
    Ok(())
}

/// A word of a CPU buffer the self-test owns.
fn rd(base: *mut c_void, word: u32) -> u32 {
    unsafe { ptr::read_volatile(base.cast::<u32>().add(word as usize)) }
}

fn wr(base: *mut c_void, word: u32, v: u32) {
    unsafe { ptr::write_volatile(base.cast::<u32>().add(word as usize), v) }
}

fn checksum(base: *mut c_void, words: u32) -> u64 {
    let mut c = uc::Checksum::new();
    for i in 0..words {
        c.add(rd(base, i));
    }
    c.value()
}

/// The self-test's budget (`uvm_channel::SELF_TEST_BUDGET_NS`), checked between its steps.
fn over_budget(start: u64) -> Result<(), Fail> {
    if ga10x_gsp::now_ns().saturating_sub(start) > uc::SELF_TEST_BUDGET_NS {
        return Err(Fail::errno(Step::SelfTest, ETIMEDOUT));
    }
    Ok(())
}

/// The build's self-test (deviation (f); managed plan hardware unknowns U7, U9, U10), after `channel_init`'s first
/// push completed:
/// 1. memset_8 of a kernel-side video memory page (`uvm_hal_turing_ce_memset_8`, physical LOCAL_FB), checked through
///    the PRAMIN window at its first, middle and last word, then copied to system memory and checked whole;
/// 2. copies system -> video -> system for every power-of-two size from 4 KiB up to the allocated contiguous chunk
///    size (2 MiB at order 9, or 64 KiB / 4 KiB after fallback), each with one DMA mapping (COHERENT_SYSMEM physical),
///    each checked with a checksum of the whole size;
/// 3. bandwidth: eight copies of that contiguous chunk size in one push, each way (the CE's MB/s, unknown U9), then
///    [`queued_copies`];
/// 4. [`uc::SCATTER_PAGES`] scattered 4 KiB system pages through the IOMMU, one copy each, into video memory and back
///    in reverse page order, every page checked;
/// 5. 64 empty pushes (only the tracking semaphore release), their submit-to-completion round trip (unknown U10);
/// 6. the GP100_UVM_SW SET_OBJECT on subchannel 5, the second half of `channel_init` (`uvm_hal_turing_host_init`,
///    uvm_turing_host.c:31-35), last, so a GSP-RM that does not service it (unknown U7) leaves the numbers above in
///    the log first.
///
/// Every push is waited for; the whole is bounded by `uvm_channel::SELF_TEST_BUDGET_NS` between steps and 4 s per
/// wait. Notes give the numbers; any error is a failure of the build.
#[inline(never)]
fn self_test(g: &mut Ga10xGpu) -> Result<(), Fail> {
    let err = |e: i32| Fail::errno(Step::SelfTest, e);
    let start = ga10x_gsp::now_ns();
    let t = &g.uvmch.test;
    let (vram, src, src_dma, dst, dst_dma, copy_bytes) =
        (t.vram, t.src, t.src_dma, t.dst, t.dst_dma, t.copy_bytes);
    if copy_bytes < 0x1000 {
        return Err(err(EINVAL));
    }
    let words = |bytes: u32| bytes / 4;
    // 1. memset_8 of a video page, checked through PRAMIN and through a copy to system memory
    for w in [0u64, 0x800, 0xffc] {
        g.mem.wr32(vram + w, uc::PRE_PATTERN);
    }
    // the PRAMIN writes are posted from the runtime worker, the doorbell from this thread: a read on the worker after
    // them makes sure they landed before the CE's memset is kicked (no false "reads otherwise" from a late write)
    let _ = g.mem.rd32(vram + 0xffc);
    let ns = push_wait(g, |p| {
        p.memset_8(
            Address::Physical(Aperture::Vid, vram),
            uc::MEMSET_VALUE,
            0x1000,
        )
    })
    .map_err(err)?;
    let (lo, hi) = (uc::MEMSET_VALUE as u32, (uc::MEMSET_VALUE >> 32) as u32);
    let seen = [
        g.mem.rd32(vram),
        g.mem.rd32(vram + 0x800),
        g.mem.rd32(vram + 0xffc),
    ];
    if seen != [lo, lo, hi] {
        ga10x_gsp::error(
            g.pci,
            b"R620 UVM channel: memset_8 completed but the page reads otherwise (first, middle, last word, expected low)\0",
            u64::from(seen[0]),
            u64::from(seen[1]),
            u64::from(seen[2]),
            u64::from(lo),
        );
        return Err(err(EIO));
    }
    for i in 0..words(0x1000) {
        wr(dst, i, 0);
    }
    push_wait(g, |p| {
        p.memcopy(
            Address::Physical(Aperture::Sys, dst_dma),
            Address::Physical(Aperture::Vid, vram),
            0x1000,
        )
    })
    .map_err(err)?;
    if let Some(i) = (0..words(0x1000)).find(|&i| rd(dst, i) != if i % 2 == 0 { lo } else { hi }) {
        ga10x_gsp::error(
            g.pci,
            b"R620 UVM channel: the memset page copied to system memory differs (word, read, memset ns)\0",
            u64::from(i),
            u64::from(rd(dst, i)),
            ns,
            0,
        );
        return Err(err(EIO));
    }
    over_budget(start)?;
    // 2. every size up to `copy_bytes`, system -> video -> system, checked whole
    let sizes = uc::self_test_sizes(copy_bytes);
    let (mut h2d_ns, mut d2h_ns) = (0u64, 0u64);
    for (k, &size) in sizes.iter().enumerate() {
        let seed = 0x5e1f_0000 | k as u32;
        for i in 0..words(size) {
            wr(src, i, uc::pattern(seed, i));
            wr(dst, i, !uc::pattern(seed, i));
        }
        let size64 = u64::from(size);
        h2d_ns = push_wait(g, |p| {
            p.memcopy(
                Address::Physical(Aperture::Vid, vram),
                Address::Physical(Aperture::Sys, src_dma),
                size64,
            )
        })
        .map_err(err)?;
        d2h_ns = push_wait(g, |p| {
            p.memcopy(
                Address::Physical(Aperture::Sys, dst_dma),
                Address::Physical(Aperture::Vid, vram),
                size64,
            )
        })
        .map_err(err)?;
        let (a, b) = (checksum(src, words(size)), checksum(dst, words(size)));
        if a != b {
            ga10x_gsp::error(
                g.pci,
                b"R620 UVM channel: copy round trip differs (bytes, source checksum, result checksum)\0",
                size64,
                a,
                b,
                0,
            );
            return Err(err(EIO));
        }
        over_budget(start)?;
    }
    if copy_bytes == uc::SELF_TEST_BYTES {
        ga10x_gsp::note(
            g.pci,
            b"R620 UVM channel: copies 4 KiB to 2 MiB checked (sizes, last H2D ns, last D2H ns, chunk DMA 2 MiB-aligned)\0",
            sizes.len() as u64,
            h2d_ns,
            d2h_ns,
            u64::from(src_dma % (2 << 20) == 0) | u64::from(dst_dma % (2 << 20) == 0) << 1,
        );
    } else {
        ga10x_gsp::note(
            g.pci,
            b"R620 UVM channel: fallback copies checked (sizes, last H2D ns, last D2H ns, max copy bytes)\0",
            sizes.len() as u64,
            h2d_ns,
            d2h_ns,
            u64::from(copy_bytes),
        );
    }
    // 3. bandwidth both ways: eight `copy_bytes` copies per push
    let total = u64::from(uc::BANDWIDTH_COPIES) * u64::from(copy_bytes);
    let copies = |p: &mut Push<PbSink>, to_vid: bool| -> uvm_push::Result<()> {
        for _ in 0..uc::BANDWIDTH_COPIES {
            let (d, s) = if to_vid {
                (
                    Address::Physical(Aperture::Vid, vram),
                    Address::Physical(Aperture::Sys, src_dma),
                )
            } else {
                (
                    Address::Physical(Aperture::Sys, dst_dma),
                    Address::Physical(Aperture::Vid, vram),
                )
            };
            p.memcopy(d, s, u64::from(copy_bytes))?;
        }
        Ok(())
    };
    let h2d = push_wait(g, |p| copies(p, true)).map_err(err)?;
    let d2h = push_wait(g, |p| copies(p, false)).map_err(err)?;
    over_budget(start)?;
    let (first, all) = queued_copies(g).map_err(err)?;
    ga10x_gsp::note(
        g.pci,
        b"R620 UVM channel: queued copies, one push each (pushes, bytes each, first done ns, all done ns)\0",
        u64::from(uc::QUEUED_COPIES),
        u64::from(copy_bytes),
        first,
        all,
    );
    over_budget(start)?;
    // 4. scattered pages through the IOMMU, one copy each, into video memory and back in reverse page order
    let (n, nruns, sh2d, sd2h) = scatter_test(g, vram)?;
    ga10x_gsp::note(
        g.pci,
        b"R620 UVM channel: CE bandwidth (bytes each way, H2D MB/s, D2H MB/s, 0)\0",
        total,
        uc::mb_per_s(total, h2d),
        uc::mb_per_s(total, d2h),
        0,
    );
    ga10x_gsp::note(
        g.pci,
        b"R620 UVM channel: scattered 4 KiB system pages checked (pages, DMA runs, H2D MB/s, D2H MB/s)\0",
        u64::from(n),
        nruns,
        uc::mb_per_s(u64::from(n) << 12, sh2d),
        uc::mb_per_s(u64::from(n) << 12, sd2h),
    );
    over_budget(start)?;
    // 5. empty pushes: submit-to-completion round trips
    let (mut min, mut max, mut sum) = (u64::MAX, 0u64, 0u64);
    for _ in 0..64 {
        let ns = push_wait(g, |_| Ok(())).map_err(err)?;
        min = min.min(ns);
        max = max.max(ns);
        sum = sum.saturating_add(ns);
    }
    let u = &g.uvmch;
    ga10x_gsp::note(
        g.pci,
        b"R620 UVM channel: empty push round trips (pushes, min ns, mean ns, max ns)\0",
        64,
        min,
        sum / 64,
        max,
    );
    ga10x_gsp::note(
        g.pci,
        b"R620 UVM channel: GPPut and doorbell hand-offs (hand-offs, mean ns, max ns, USERD in system memory)\0",
        u.kicks,
        u.kick_ns.checked_div(u.kicks).unwrap_or(0),
        u.kick_max_ns,
        u64::from(u.ch.userd_sysmem),
    );
    over_budget(start)?;
    // the copies are done: the buffers go before the last step (no push of it targets them)
    free_test(g);
    // 6. GP100_UVM_SW SET_OBJECT on subchannel 5 (unknown U7)
    let ns = push_wait(g, |p| p.host_init()).map_err(err)?;
    ga10x_gsp::note(
        g.pci,
        b"R620 UVM channel: GP100_UVM_SW SET_OBJECT on subchannel 5 executed (round trip ns, payload, 0, 0)\0",
        ns,
        g.uvmch.ring.completed,
        0,
        0,
    );
    Ok(())
}

/// [`uc::QUEUED_COPIES`] copies to video memory, each in a push of its own as a migrate makes them
/// (`uvm_managed::ce_populate_vram_async`), queued without a wait between them. The nanoseconds from the first doorbell
/// until the first one and until all are done: what a block costs once the engine does not run dry.
#[inline(never)]
fn queued_copies(g: &mut Ga10xGpu) -> Result<(u64, u64), i32> {
    let t = &g.uvmch.test;
    let (vram, src_dma, bytes) = (t.vram, t.src_dma, u64::from(t.copy_bytes));
    let start = ga10x_gsp::precise_ns();
    let mut last = 0;
    for _ in 0..uc::QUEUED_COPIES {
        last = push(g, |p| {
            p.set_flag(uvm_push::flag::CE_NEXT_PIPELINED);
            p.set_membar(Membar::None);
            p.memcopy(
                Address::Physical(Aperture::Vid, vram),
                Address::Physical(Aperture::Sys, src_dma),
                bytes,
            )
        })?;
    }
    wait(g, last + 1 - u64::from(uc::QUEUED_COPIES), uc::WAIT_SPIN_US)?;
    let first = ga10x_gsp::precise_ns().saturating_sub(start);
    wait(g, last, u64::from(uc::QUEUED_COPIES) * uc::WAIT_SPIN_US)?;
    Ok((first, ga10x_gsp::precise_ns().saturating_sub(start)))
}

/// The self-test's scattered pages (step 4): each 4 KiB system page, with a DMA mapping of its own through the
/// IOMMU, copied into video memory at `vram` + its index, then copied back in reverse page order, every page checked.
/// `(pages, DMA runs among them, H2D ns, D2H ns)`.
#[inline(never)]
fn scatter_test(g: &mut Ga10xGpu, vram: u64) -> Result<(u32, u64, u64, u64), Fail> {
    let err = |e: i32| Fail::errno(Step::SelfTest, e);
    let n = uc::SCATTER_PAGES;
    let scatter = g.uvmch.test.scatter_cpu.cast::<c_void>();
    let mut runs = nv_rs_core::gpu::kchan::PageRuns::new(0);
    let mut nruns = 0u64;
    for i in 0..n {
        nruns += u64::from(runs.push(g.uvmch.test.scatter_dma[i as usize]).is_some());
        for w in 0..1024u32 {
            wr(scatter, i * 1024 + w, uc::pattern(0x5ca7_0000 | i, w));
        }
    }
    nruns += u64::from(runs.finish().is_some());
    // one push of a copy per page each way; the DMA addresses are read from the layer between `begin` and `end`
    // (no RPC, no worker request, no sleep)
    let mut pushing = begin_push(g).map_err(err)?;
    for i in 0..n {
        let dma = g.uvmch.test.scatter_dma[i as usize];
        pushing
            .push
            .memcopy(
                Address::Physical(Aperture::Vid, vram + (u64::from(i) << 12)),
                Address::Physical(Aperture::Sys, dma),
                0x1000,
            )
            .map_err(|e| err(push_errno(e)))?;
    }
    let payload = end_push(g, pushing).map_err(err)?;
    let h2d = wait(g, payload, uc::WAIT_SPIN_US).map_err(err)?;
    for w in 0..n * 1024 {
        wr(scatter, w, 0);
    }
    let mut pushing = begin_push(g).map_err(err)?;
    for i in 0..n {
        let dma = g.uvmch.test.scatter_dma[i as usize];
        let from = u64::from(n - 1 - i);
        pushing
            .push
            .memcopy(
                Address::Physical(Aperture::Sys, dma),
                Address::Physical(Aperture::Vid, vram + (from << 12)),
                0x1000,
            )
            .map_err(|e| err(push_errno(e)))?;
    }
    let payload = end_push(g, pushing).map_err(err)?;
    let d2h = wait(g, payload, uc::WAIT_SPIN_US).map_err(err)?;
    for i in 0..n {
        let want = n - 1 - i;
        if let Some(w) =
            (0..1024u32).find(|&w| rd(scatter, i * 1024 + w) != uc::pattern(0x5ca7_0000 | want, w))
        {
            ga10x_gsp::error(
                g.pci,
                b"R620 UVM channel: scattered page copied back differs (page, word, read)\0",
                u64::from(i),
                u64::from(w),
                u64::from(rd(scatter, i * 1024 + w)),
                0,
            );
            return Err(err(EIO));
        }
    }
    Ok((n, nruns, h2d, d2h))
}

/// Flushes posted BAR1 write-combining page-table writes down to FB before pushing a TLB
/// invalidate (`MEM_OP_D_OPERATION_MMU_TLB_INVALIDATE`) on the UVM channel.
///
/// Uses only lock-free BAR1 WC readback + direct-MMIO `NV_UFLUSH_FB_FLUSH` /
/// `NV_XAL_EP_ZB_UFLUSH_FB_FLUSH` (`Ga10xMem::fb_flush_until`), safe while holding `Producer`
/// without `RmapiNode` (`session_end` withdraws `LIVE` under `Producer` before `Ga10xMem::fini`
/// unmaps `bar1_wc`). On `SysmembarFlush::GspControl` chips (where an RPC is forbidden under
/// `Producer`), drains posted BAR1 WC writes via the BAR1 readback (`kbusFlushSingle_GV100`).
fn flush_vid_pt(g: &Ga10xGpu) -> Result<(), i32> {
    if !g.mem.bar1_hw_live() {
        return Err(EIO);
    }
    if g.mem.flush_mode == nv_rs_core::gpu::ga10x_gsp::SysmembarFlush::GspControl {
        g.mem.drain_bar1_wc();
        return Ok(());
    }
    g.mem.fb_flush_until(None)
}

/// [`flush_vid_pt`] for a push that invalidates, if a page table in video memory was stored to since the last one. The
/// caller holds the producer, so no push goes past a flush that still runs.
///
/// Its reads over PCIe take about 0.6 us each, and a GPU fault waits for them. Most faults store only into a 4 KiB
/// table in system memory, which needs no flush.
fn flush_new_vid_pt(g: &mut Ga10xGpu) -> Result<(), i32> {
    // also without a flush no push goes to a GPU that is gone or may do no DMA now
    if !g.mem.bar1_hw_live() {
        return Err(EIO);
    }
    let mut flushed = g.uvmch.pt_flushed;
    let res = uc::flush_new_stores(&mut flushed, crate::uvm_node::vid_pt_stores(), || flush_vid_pt(g));
    g.uvmch.pt_flushed = flushed;
    res
}

/// A GPU VA space of the R620 GPU got its page directory (`KernelUvmBackend::set_page_directory`, UVM_REGISTER_GPU_VASPACE;
/// the RM API node's lock and the UVM lock held): the first one after a build gets one pushed MEM_OP TLB invalidate of
/// its PDB (`uvm_hal_ampere_host_tlb_invalidate_all`, uvm_ampere_host.c:209-267: all levels, depth 0, SYS membar,
/// with the tree's true PDB aperture `Aperture::Vid` or `Aperture::Sys`), waited for, its round trip noted.
/// A failure makes the channel Invalid; with `uvm_r620_kchan=2` the managed path's invalidates then go to the runtime
/// worker again (plan step C).
#[inline(never)]
pub(crate) fn vaspace_registered(gpu_id: u32, pdb: Phys) {
    if mode() == 0 {
        return;
    }
    let Some(phys) = uc::invalidate_pdb(pdb.address, pdb.aperture) else {
        return;
    };
    let Some(g) = crate::ga10x::get(gpu_id).filter(|g| g.gmc()) else {
        return;
    };
    if g.uvmch.state != ChState::Ready || g.uvmch.inval_probed {
        return;
    }
    g.uvmch.inval_probed = true;
    let force_fb = g.mem.pt_window().is_some();
    let res = uc::push_after_vid_fb_flush(
        g,
        &[phys],
        force_fb,
        |gpu| flush_vid_pt(gpu),
        |gpu| push_wait(gpu, |p| p.tlb_invalidate_all(phys, 0, Membar::Sys)),
    );
    match res {
        Ok(ns) => {
            if mode() == KCHAN_MODE_SELF_TEST {
                let ap = match phys.aperture {
                    Aperture::Vid => 0u64,
                    Aperture::Sys => 2u64,
                };
                ga10x_gsp::note(
                    g.pci,
                    b"R620 UVM channel: pushed TLB invalidate of a UVM page directory (PDB, aperture 0 VID | 2 SYS_COH, round trip ns, payload)\0",
                    phys.address,
                    ap,
                    ns,
                    g.uvmch.ring.completed,
                );
            }
        }
        Err(e) => {
            ga10x_gsp::error(
                g.pci,
                b"R620 UVM channel: pushed TLB invalidate failed (PDB, errno, 0, 0)\0",
                phys.address,
                errno_note(Some(e)),
                0,
                0,
            );
            if e != EINVAL {
                fail(g, Fail::errno(Step::SelfTest, e), true);
            }
        }
    }
}

/// The managed invalidates of the current build (plan step C, `uvm_r620_kchan=2`): how many were pushed and completed,
/// their summed and longest round trip (precise clock, from the producer's first take to the poll that saw them
/// complete), and how many went to the runtime worker instead (the channel not Ready, or the push not completed).
/// Reset at each build, noted at each destroy and at the session's end ([`note_invalidates`]).
static INVAL_DONE: AtomicU64 = AtomicU64::new(0);
static INVAL_NS: AtomicU64 = AtomicU64::new(0);
static INVAL_MAX_NS: AtomicU64 = AtomicU64::new(0);
static INVAL_FELL_BACK: AtomicU64 = AtomicU64::new(0);
/// The build whose first completed invalidate was noted.
static INVAL_NOTED_BUILD: AtomicU64 = AtomicU64::new(0);

/// Managed plan S2 step C, `uvm_r620_kchan=2`: the managed path's TLB invalidate of the GPU page tree rooted at `pdb`
/// on the R620 GPU `gpu_id` after page-table changes of kind `update`, as a pushed MEM_OP, as stock UVM invalidates a
/// GPU VA space's page tree from its MEMOPS channel (`uvm_tlb_batch_end` -> `tlb_batch_flush_invalidate_all`,
/// uvm_tlb_batch.c:80-108): `tlb_invalidate_all` (uvm_ampere_host.c:209-267) of the PDB in coherent system memory
/// (`uvm_channel::invalidate_pdb`) at depth 0 (`INVALIDATE_DEPTH`) with the membar of a MAP (none) or of a revocation
/// of system memory (SYS: ACK GLOBALLY and SYSMEMBAR, `uvm_channel::invalidate_membar`), the push's tracking semaphore
/// release after it (`uvm_channel_end_push`), waited for. `Completed` means the GPU executed the MEM_OP before that
/// release, so after a downgrade every TLB dropped the translations and the accesses made through them reached memory
/// (uvm_ampere_host.c:239-244): the caller may free what the change removed. Anything else and the caller runs the
/// runtime worker's invalidate as before (`uvm_channel::route_invalidate`), which keeps `R620_TLB_STALE`'s policy; a
/// completed push leaves that flag as it is (it covers one PDB, the worker's covers all).
///
/// Never through the runtime worker or the RM request slot, so a busy GSP-RM RPC no longer stalls the caller (the up
/// to 20 s `RmRequestSlot` wait of `gsp_client::r620_flush_tlb`). Locks (managed plan step C): the caller holds
/// `nv_rs_uvm_lock`, and either `mmap_lock` (`.mmap`, `vm_ops->open`/`->close` of a managed VMA, also at an mm's
/// teardown) or the RM API node's lock (UVM ioctls, the UVM file's release), or neither (module unload); it holds
/// neither the producer mutex nor anything ordered after it. Here the producer is taken first and is the only lock taken:
/// the channel is found under it ([`live`]: without the node lock nothing else proves the layer alive), and the push is
/// begun, encoded, ended and rung under that one hold, with the build's token ([`Token::Built`], no `g.sys`). The wait
/// takes it again per poll and finds the channel again each time ([`wait_live`]), sleeping without it. No holder of the
/// producer takes `mmap_lock`, `nv_rs_uvm_lock`, the node lock, the request slot or waits for the worker; the node lock's
/// holders that take it (`session_end`, `rc_triggered`, every step B push) take it last. So nothing orders before the
/// producer what this caller holds, and no cycle can close through it. A failure makes the channel Invalid only (no
/// RPC here: its client and pages go at the GPU's last UVM release, [`destroy`], or with the session).
#[inline(never)]
pub(crate) fn tlb_invalidate(gpu_id: u32, pdb: Phys, update: PteUpdate) -> uc::Pushed {
    let r = push_invalidate(gpu_id, pdb, update);
    if r != uc::Pushed::Completed {
        INVAL_FELL_BACK.fetch_add(1, Ordering::Relaxed);
    }
    r
}

fn push_invalidate(gpu_id: u32, pdb: Phys, update: PteUpdate) -> uc::Pushed {
    let Some(phys) = uc::invalidate_pdb(pdb.address, pdb.aperture) else {
        return uc::Pushed::NotSubmitted;
    };
    let membar = uc::invalidate_membar(update);
    let down = u64::from(update == PteUpdate::Downgrade);
    let start = ga10x_gsp::precise_ns();
    // the channel found, BAR1 WC VIDMEM page tables flushed to FB, and the push begun, encoded,
    // ended and rung under one hold of the producer
    let (pci, build, payload) = {
        let Ok(producer) = live_producer_with_room(gpu_id) else {
            return uc::Pushed::NotSubmitted;
        };
        let Some(g) = live(gpu_id, None) else {
            return uc::Pushed::NotSubmitted;
        };
        let (pci, build) = (g.pci, LIVE_BUILD.load(Ordering::Acquire));
        let force_fb = g.mem.pt_window().is_some();
        let res = uc::push_after_vid_fb_flush(
            g,
            &[phys],
            force_fb,
            flush_new_vid_pt,
            |gpu| {
                let mut pushing = begin_push_held(gpu, producer).map_err(|_| EINVAL)?;
                pushing
                    .push
                    .tlb_invalidate_all(phys, uc::INVALIDATE_DEPTH, membar)
                    .map_err(|_| EINVAL)?;
                end_push_with(gpu, pushing, Token::Built)
            },
        );
        match res {
            Ok(payload) => (pci, build, payload),
            Err(EINVAL) => return uc::Pushed::NotSubmitted,
            Err(e) => {
                // committed (or FB flush failed before commit): fall back to worker invalidate
                ga10x_gsp::error(
                    pci,
                    b"R620 UVM channel: pushed managed invalidate not submitted, the runtime worker's invalidate follows (PDB, downgrade, errno, 0)\0",
                    phys.address,
                    down,
                    errno_note(Some(e)),
                    0,
                );
                return uc::Pushed::Failed(e);
            }
        }
    };
    match wait_live(gpu_id, build, payload) {
        Ok(()) => {
            let ns = ga10x_gsp::precise_ns().saturating_sub(start);
            INVAL_DONE.fetch_add(1, Ordering::Relaxed);
            INVAL_NS.fetch_add(ns, Ordering::Relaxed);
            INVAL_MAX_NS.fetch_max(ns, Ordering::Relaxed);
            if INVAL_NOTED_BUILD.swap(build, Ordering::Relaxed) != build
                && mode() == KCHAN_MODE_SELF_TEST
            {
                ga10x_gsp::note(
                    pci,
                    b"R620 UVM channel: managed invalidates are pushed (first: PDB, downgrade, round trip ns, payload)\0",
                    phys.address,
                    down,
                    ns,
                    payload,
                );
            }
            uc::Pushed::Completed
        }
        Err(e) => {
            ga10x_gsp::error(
                pci,
                b"R620 UVM channel: pushed managed invalidate did not complete, the runtime worker's invalidate follows (PDB, downgrade, errno, payload)\0",
                phys.address,
                down,
                errno_note(Some(e)),
                payload,
            );
            uc::Pushed::Failed(e)
        }
    }
}

/// Records `count` TLB invalidates that completed fused into a CE or replay push.
pub(crate) fn record_fused_invalidates(count: u64, ns: u64) {
    if count > 0 {
        INVAL_DONE.fetch_add(count, Ordering::Relaxed);
        INVAL_NS.fetch_add(ns, Ordering::Relaxed);
        INVAL_MAX_NS.fetch_max(ns, Ordering::Relaxed);
    }
}

/// Pushes the TLB invalidates of `inval` (no membar) and an optional `replay_faults(replay)` in ONE `UvmCh`
/// push, flushing any new BAR1 WC VIDMEM page-table writes to FB first ([`flush_new_vid_pt`]) and waiting once for
/// completion (O8a).
#[inline(never)]
pub(crate) fn push_inval_and_replay(
    gpu_id: u32,
    inval: &uc::UpgradeInval<'_>,
    replay: Option<uvm_push::Replay>,
) -> Result<(), i32> {
    let start = ga10x_gsp::precise_ns();
    push_live_for_inval(gpu_id, inval.pdbs, |p| {
        inval.encode(p)?;
        if let Some(r) = replay {
            p.replay_faults(r)?;
        }
        Ok(())
    })?;
    let ns = ga10x_gsp::precise_ns().saturating_sub(start);
    record_fused_invalidates(inval.pdbs.len() as u64, ns);
    Ok(())
}

/// One push of `body`'s methods for a caller that may hold neither the RM API node's lock nor `nv_rs_uvm_lock`: the
/// R620 replayable fault buffer's poller (managed plan S3 step b, `uvm_r620`: its cancels and replays, under the fault
/// service lock only) and the flushes the channel and VA-space releases make under that lock. As [`push_invalidate`]
/// makes its push: the channel found under the producer ([`live`]), the push begun, encoded, ended and rung under that
/// one hold with the build's token ([`Token::Built`], no `g.sys`), then waited for with [`wait_live`], which takes the
/// producer per poll only. Nothing but the producer is taken. Ok: the GPU executed the methods before the push's
/// tracking semaphore release. A full ring is waited for first ([`producer_with_room`]). Errors: EIO the channel is not
/// Ready or left Ready meanwhile, EINVAL / E2BIG an encoder refused (nothing submitted in these two), ETIMEDOUT not
/// completed within 4 s (the channel Invalid), or the doorbell's EIO (the channel Invalid).
#[inline(never)]
pub(crate) fn push_live(
    gpu_id: u32,
    body: impl FnOnce(&mut Push<PbSink>) -> uvm_push::Result<()>,
) -> Result<(), i32> {
    push_live_tracked(gpu_id, body)
        .map(|_| ())
        .map_err(|e| e.errno)
}

/// Like [`push_live`], flushing posted BAR1 WC VIDMEM page-table writes to FB strictly before
/// submitting `body` when `inval_pdbs` targets any VIDMEM tree (or the GPU's BAR1 WC PT pool is
/// active).
#[inline(never)]
pub(crate) fn push_live_for_inval(
    gpu_id: u32,
    inval_pdbs: &[Phys],
    body: impl FnOnce(&mut Push<PbSink>) -> uvm_push::Result<()>,
) -> Result<(), i32> {
    push_live_tracked_for_inval(gpu_id, inval_pdbs, body)
        .map(|_| ())
        .map_err(|e| e.errno)
}

fn push_live_async_inner(
    gpu_id: u32,
    inval_pdbs: &[Phys],
    body: impl FnOnce(&mut Push<PbSink>) -> uvm_push::Result<()>,
) -> Result<(u64, u64), TrackedPushErr> {
    let not_submitted = |errno: i32| TrackedPushErr {
        errno,
        submitted: None,
    };
    let producer = live_producer_with_room(gpu_id).map_err(not_submitted)?;
    let Some(g) = live(gpu_id, None) else {
        return Err(not_submitted(EIO));
    };
    let force_fb = !inval_pdbs.is_empty() && g.mem.pt_window().is_some();
    uc::push_after_vid_fb_flush(
        g,
        inval_pdbs,
        force_fb,
        |gpu| flush_new_vid_pt(gpu).map_err(not_submitted),
        |gpu| {
            let build = LIVE_BUILD.load(Ordering::Acquire);
            let mut pushing = begin_push_held(gpu, producer).map_err(not_submitted)?;
            // a refusal drops `pushing`: its reservation and the producer go with it, nothing is committed
            body(&mut pushing.push).map_err(|e| not_submitted(push_errno(e)))?;
            let pending_payload = uvm_push::next_payload(gpu.uvmch.ring.queued);
            match end_push_with(gpu, pushing, Token::Built) {
                Ok(payload) => Ok((build, payload)),
                // EINVAL from end_push_with happens before ring.commit (nothing committed); EIO happens after commit
                Err(EINVAL) => Err(not_submitted(EINVAL)),
                Err(errno) => Err(TrackedPushErr {
                    errno,
                    submitted: Some((build, pending_payload)),
                }),
            }
        },
    )
}

/// Submits `body` on `gpu_id`'s live UVM kernel channel and rings its doorbell, returning `(build, payload)`
/// immediately without waiting for completion (caller MUST wait via [`wait_live_tracked`] or [`wait_tracker`]).
#[inline(never)]
pub(crate) fn push_live_async(
    gpu_id: u32,
    body: impl FnOnce(&mut Push<PbSink>) -> uvm_push::Result<()>,
) -> Result<(u64, u64), TrackedPushErr> {
    push_live_async_inner(gpu_id, &[], body)
}

/// Waits for a previously submitted `(build, payload)` ticket from [`push_live_async`].
#[inline(never)]
pub(crate) fn wait_live_tracked(
    gpu_id: u32,
    build: u64,
    payload: u64,
) -> Result<(u64, u64), TrackedPushErr> {
    if let Err(errno) = wait_live(gpu_id, build, payload) {
        return Err(TrackedPushErr {
            errno,
            submitted: Some((build, payload)),
        });
    }
    Ok((build, payload))
}

/// [`push_live`] returning `(build, payload)` on confirmed completion, or [`TrackedPushErr`] carrying
/// `submitted = Some((build, payload))` whenever GPFIFO was committed before failure (doorbell EIO or `wait_live`
/// timeout/EIO), so S5 callers can record the unconfirmed CE DMA and prevent teardown UAF.
#[inline(never)]
pub(crate) fn push_live_tracked(
    gpu_id: u32,
    body: impl FnOnce(&mut Push<PbSink>) -> uvm_push::Result<()>,
) -> Result<(u64, u64), TrackedPushErr> {
    let (build, payload) = push_live_async(gpu_id, body)?;
    wait_live_tracked(gpu_id, build, payload)
}

/// Like [`push_live_tracked`], flushing posted BAR1 WC VIDMEM page-table writes to FB strictly
/// before submitting `body` when `inval_pdbs` is non-empty and targets a VIDMEM tree (or the GPU's
/// BAR1 WC PT pool is active).
#[inline(never)]
pub(crate) fn push_live_tracked_for_inval(
    gpu_id: u32,
    inval_pdbs: &[Phys],
    body: impl FnOnce(&mut Push<PbSink>) -> uvm_push::Result<()>,
) -> Result<(u64, u64), TrackedPushErr> {
    let (build, payload) = push_live_async_inner(gpu_id, inval_pdbs, body)?;
    wait_live_tracked(gpu_id, build, payload)
}

/// Queries the CE tracker status for a recorded `(ce_build, target_payload)` on `gpu_id` (managed plan S5 teardown).
/// Distinguishes a cleanly drained/destroyed earlier build (`CeTracker::Done`) from an `Invalid`/dirty build
/// (`CeTracker::Invalid`) and a still-live matching build (`CeTracker::Live(completed)`), so rebuilding `UvmCh`
/// never triggers a false 4 s timeout on a newer channel's ring sequence. Takes only the producer mutex.
pub(crate) fn ce_tracker_status(gpu_id: u32, ce_build: u64, target_payload: u64) -> CeTracker {
    if target_payload == 0 {
        return CeTracker::Done;
    }
    let _p = Producer::lock();
    if let Some(g) = live(gpu_id, Some(ce_build)) {
        match poll(g) {
            Some(done) => CeTracker::Live(done),
            None => CeTracker::Invalid,
        }
    } else if is_invalid_build(ce_build) {
        CeTracker::Invalid
    } else {
        CeTracker::Done
    }
}

/// Waits until `expected_build` of `gpu_id`'s `UvmCh` reaches `target_payload` (managed plan S5
/// `PlanStep::WaitUvmChTracker`). Never polls or times out a newer build's channel. Takes only `Producer` per poll.
#[inline(never)]
pub(crate) fn wait_tracker(gpu_id: u32, expected_build: u64, target_payload: u64) -> Result<(), i32> {
    if target_payload == 0 {
        return Ok(());
    }
    {
        let _p = Producer::lock();
        if let Some(g) = live(gpu_id, Some(expected_build)) {
            if poll(g).is_none() {
                return Err(EIO);
            }
            if g.uvmch.ring.completed(target_payload) {
                return Ok(());
            }
        } else {
            return if is_invalid_build(expected_build) {
                Err(EIO)
            } else {
                Ok(())
            };
        }
    }
    wait_live(gpu_id, expected_build, target_payload)
}

/// Whether the channel of the R620 GPU `gpu_id` is Ready and takes pushes, for a caller without the RM API node's lock
/// (the fault poller, after a push that did not complete): looked up under the producer, as [`push_live`] does.
pub(crate) fn takes_pushes(gpu_id: u32) -> bool {
    let _p = Producer::lock();
    live(gpu_id, None).is_some()
}

/// [`wait`] for the push `payload` of build `build` of the channel, for a caller without the RM API node's lock: each
/// poll takes the producer and finds the channel again ([`live`]), so nothing of the layer is touched once it may have
/// gone; between polls it spins (`uvm_channel::wait_pause`), then sleeps 20 us, holding no lock of its own. EIO: the
/// channel left Ready meanwhile (an RC, another caller's failed push, the session's end), so this push's completion
/// is unknown; ETIMEDOUT: not complete within `uvm_channel::WAIT_TIMEOUT_US` (4 s), the channel made Invalid.
fn wait_live(gpu_id: u32, build: u64, payload: u64) -> Result<(), i32> {
    let (start, pstart) = (ga10x_gsp::now_ns(), ga10x_gsp::precise_ns());
    loop {
        {
            let _p = Producer::lock();
            let Some(g) = live(gpu_id, Some(build)) else {
                return Err(EIO);
            };
            if poll(g).is_none() {
                return Err(EIO);
            }
            if g.uvmch.ring.completed(payload) {
                return Ok(());
            }
            if ga10x_gsp::now_ns().saturating_sub(start) > uc::WAIT_TIMEOUT_US * 1000 {
                ga10x_gsp::error(
                    g.pci,
                    b"R620 UVM channel: wait timed out, Invalid (payload, completed, queued, GPFIFO put)\0",
                    payload,
                    g.uvmch.ring.completed,
                    g.uvmch.ring.queued,
                    u64::from(g.uvmch.ring.cpu_put),
                );
                invalid(g);
                return Err(ETIMEDOUT);
            }
        }
        let waited = ga10x_gsp::precise_ns().saturating_sub(pstart);
        pause_wait(uc::wait_pause(waited, uc::WAIT_SPIN_US));
    }
}

/// The managed invalidates of the build so far (`uvm_r620_kchan=2`), noted with `when` (0 the GPU's last UVM release,
/// 1 the session's end); nothing when none was asked for.
fn note_invalidates(pci: *mut c_void, when: u64) {
    let (done, ns, max, fell) = (
        INVAL_DONE.load(Ordering::Relaxed),
        INVAL_NS.load(Ordering::Relaxed),
        INVAL_MAX_NS.load(Ordering::Relaxed),
        INVAL_FELL_BACK.load(Ordering::Relaxed),
    );
    if mode() != uc::KCHAN_MODE_INVALIDATES || fell == 0 {
        return;
    }
    ga10x_gsp::note(
        pci,
        b"R620 UVM channel: managed invalidates since the build (pushed and completed, mean round trip ns, max ns, went to the runtime worker | at session end << 63)\0",
        done,
        ns.checked_div(done).unwrap_or(0),
        max,
        fell | when << 63,
    );
}

/// The last UVM release of the GPU: the channel goes, as `uvm_channel_manager_destroy` ends a GPU's channels. A Ready
/// channel's pushes are waited for (4 s); then, idle, its client is freed and everything goes once GSP-RM confirmed
/// that free (`ga10x_kchan::release_idle`: buffers, ChID, TSG id, instance block), so the next registration builds a
/// fresh one. A channel that is not idle or failed keeps the failure policy ([`fail`]): quarantined, not built again.
#[inline(never)]
fn destroy(g: &mut Ga10xGpu) {
    if g.uvmch.state != ChState::Off {
        note_invalidates(g.pci, 0);
    }
    match g.uvmch.state {
        ChState::Off => return,
        ChState::Invalid => {
            // a failure released what it could already; after an RC, or a step C invalidate that did not complete
            // (whose caller sends no RPC, `tlb_invalidate`), the client goes here, its channel's pages quarantined
            if g.uvmch.ch.build.client {
                ga10x_gsp::note(
                    g.pci,
                    b"R620 UVM channel: last UVM release of an Invalid channel, its client is freed and its pages stay quarantined (ChID)\0",
                    u64::from(g.uvmch.ch.chid),
                    0,
                    0,
                    0,
                );
                quarantine(g);
                release_failed(g);
            }
            return;
        }
        ChState::Ready => {}
    }
    let last = g.uvmch.ring.queued;
    if let Err(e) = wait(g, last, 0) {
        fail(g, Fail::errno(Step::SelfTest, e), true);
        return;
    }
    {
        let _p = Producer::lock();
        set_state(g, ChState::Off);
    }
    free_test(g);
    // the events GSP-RM queued before it answered the client free (an RC naming this channel among them) are delivered
    // while the ChID and instance block still name it, before they go (step B review: a late RC for a freed ChID)
    let ids = kc::release_idle(g, &UVM_KCHAN, crate::rmapi_node::deliver_events_now);
    if g.uvmch.ch.held {
        // GSP-RM did not confirm the free: its memory stays (`release_idle`'s note), and it is not built again
        g.uvmch.failed = true;
        return;
    }
    let dummy = g.uvmch.dummy_bar1;
    if dummy != 0 {
        g.mem.free(dummy, 0x1000);
    }
    if mode() == KCHAN_MODE_SELF_TEST {
        ga10x_gsp::note(
            g.pci,
            b"R620 UVM channel: destroyed at the GPU's last UVM release (pushes, ids freed, GPPut hand-offs, 0)\0",
            g.uvmch.ring.queued,
            u64::from(ids),
            g.uvmch.kicks,
            0,
        );
    }
    reset(g);
}

/// The R620 session ends (`gsp_client::r620_unpublish`, on the runtime worker, the RM API node's lock held, before the
/// teardown sweep and the BAR1 mapping's unmap): a Ready channel's pending pushes are waited for (1 s, sleeping
/// polls, system memory only) and it stops taking pushes (Off), so nothing reaches the BAR1 mapping or the doorbell
/// after this. Its client is freed by the worker's stop ([`teardown`]) and its pages after GSP-RM's unload ([`end`]).
/// Returns `true` iff the channel had no pending/unconfirmed pushes (clean idle drain or already Off), and `false`
/// if it was `Invalid` or ended with pushes still pending (recording its build in [`INVALID_BUILDS`]).
pub(crate) fn session_end(g: &mut Ga10xGpu) -> bool {
    // never built (`uvm_r620_kchan=0`), destroyed, or failed: nothing takes pushes
    match g.uvmch.state {
        ChState::Off => return true,
        ChState::Invalid => return false,
        ChState::Ready => {}
    }
    note_invalidates(g.pci, 1);
    let start = ga10x_gsp::now_ns();
    loop {
        let (idle, state) = {
            let _p = Producer::lock();
            if g.uvmch.state == ChState::Ready {
                poll(g);
            }
            (g.uvmch.ring.idle(), g.uvmch.state)
        };
        if state != ChState::Ready
            || idle
            || ga10x_gsp::now_ns().saturating_sub(start) > 1_000_000_000
        {
            break;
        }
        ga10x_gsp::sleep_us(20);
    }
    let _p = Producer::lock();
    if g.uvmch.state == ChState::Ready {
        let idle = g.uvmch.ring.idle();
        if !idle {
            record_invalid_build(LIVE_BUILD.load(Ordering::Acquire));
            ga10x_gsp::error(
                g.pci,
                b"R620 UVM channel: session end with pushes pending, its pages wait for GSP-RM's unload (queued, completed)\0",
                g.uvmch.ring.queued,
                g.uvmch.ring.completed,
                0,
                0,
            );
        }
        // withdrawn from [`LIVE`] here, under the producer: no caller without the node lock reaches the layer after
        set_state(g, ChState::Off);
        return idle;
    }
    false
}

/// The session's end on the runtime worker, as the scrubber's (`ga10x_scrub::teardown`; stock frees UVM's session
/// client when the GPU's last UVM user goes, before GSP-RM's unload): the client GSP-RM may still hold is freed,
/// its answer noted. Nothing is sent without one.
pub(crate) fn teardown(g: &mut Ga10xGpu) {
    let b = g.uvmch.ch.build;
    if !b.teardown_free() {
        return;
    }
    let start = ga10x_gsp::now_ns();
    let r = g.rm_free(uc::handle::CLIENT, 0, uc::handle::CLIENT);
    let ns = ga10x_gsp::now_ns().saturating_sub(start);
    g.uvmch.ch.build = b.teardown_freed(r);
    let (status, errno) = (u64::from(r.unwrap_or(0)), errno_note(r.err()));
    if r == Ok(0) {
        if crate::gsp_route::route_trace() {
            ga10x_gsp::note(
                g.pci,
                b"R620 UVM channel: teardown client free (status, errno, ns, state)\0",
                status,
                errno,
                ns,
                g.uvmch.state as u64,
            );
        }
    } else {
        ga10x_gsp::error(
            g.pci,
            b"R620 UVM channel: teardown client free not confirmed, GSP-RM's unload ends it (status, errno, ns, state)\0",
            status,
            errno,
            ns,
            g.uvmch.state as u64,
        );
    }
}

/// The layer goes after GSP-RM's unload (`ga10x::end_r620`): the channel buffer's pages, the quarantined ones and the
/// self-test's system memory are freed when GSP-RM confirmed the stop, else kept (as the layer's other system memory).
/// The video memory goes with the layer.
pub(crate) fn end(g: &mut Ga10xGpu, gsp_stopped: bool) {
    let u = &g.uvmch;
    let held = u.ch.pb_token != 0
        || u.q_pb_tokens.iter().any(|&t| t != 0)
        || !u.test.src.is_null()
        || !u.test.dst.is_null()
        || u.test.scatter != 0
        || !u.q_test.src.is_null()
        || !u.q_test.dst.is_null()
        || u.q_test.scatter != 0;
    if gsp_stopped {
        let (pb, q_pb) = (u.ch.pb_token, u.q_pb_tokens);
        unsafe {
            for t in [pb, q_pb[0], q_pb[1]] {
                if t != 0 {
                    nv_rs_rmapi_os_free_pages(t);
                }
            }
        }
        g.uvmch.q_pb_tokens = [0; 2];
        // the video memory goes with the layer
        let t = &mut g.uvmch.test;
        let test = Held {
            vram: 0,
            vram_bytes: 0,
            dev: t.dev,
            src: t.src,
            dst: t.dst,
            scatter: t.scatter,
        };
        (
            t.vram,
            t.vram_bytes,
            t.copy_bytes,
            t.dev,
            t.src,
            t.dst,
            t.scatter,
        ) = (0, 0, 0, ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), 0);
        (t.src_dma, t.dst_dma) = (0, 0);
        t.scatter_cpu = ptr::null_mut();
        let q = &mut g.uvmch.q_test;
        let quarantined = Held {
            vram: 0,
            vram_bytes: 0,
            dev: q.dev,
            src: q.src,
            dst: q.dst,
            scatter: q.scatter,
        };
        (q.vram, q.vram_bytes, q.dev, q.src, q.dst, q.scatter) =
            (0, 0, ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), 0);
        free_held(g, &test, false);
        free_held(g, &quarantined, false);
    } else if held {
        ga10x_gsp::error(
            g.pci,
            b"R620 UVM channel: GSP-RM not confirmed stopped, its pages are kept\0",
            0,
            0,
            0,
            0,
        );
    }
    g.uvmch.ch.pb_forget();
    let _p = Producer::lock();
    set_state(g, ChState::Off);
}

/// GSP-RM reported an RC (`RC_TRIGGERED` of the PF): whether it names the UVM channel (`RcTriggered::names`, by ChID
/// or instance block, as `_kgspRpcRCTriggered` finds a kernel channel, kernel_gsp.c:847-866). If it does, the channel
/// is kernel-owned: the RC is logged, the channel is Invalid from here on (its pages and ids stay quarantined), and the
/// caller hands it to no client channel. Deviation (fail-safe, as the scrubber's): stock UVM sees a channel error on
/// its next wait (`uvm_channel_check_errors`) and stops the GPU's work.
pub(crate) fn rc_triggered(g: &mut Ga10xGpu, rc: &RcTriggered) -> bool {
    let (chid, inst) = (g.uvmch.ch.chid, g.uvmch.ch.inst);
    let (q_chid, q_inst) = (g.uvmch.q_chid, g.uvmch.q_inst);
    if !rc.names(chid, inst) {
        if !rc.names(q_chid, q_inst) {
            return false;
        }
        // the quarantined channel: kernel-owned, nothing to change
        ga10x_gsp::error(
            g.pci,
            b"R620 UVM channel RC on its quarantined channel (ChID, exception, engine, 0)\0",
            u64::from(q_chid),
            u64::from(rc.except_type),
            u64::from(rc.engine),
            0,
        );
        return true;
    }
    let _p = Producer::lock();
    let before = g.uvmch.state;
    invalid(g);
    ga10x_gsp::error(
        g.pci,
        b"R620 UVM channel RC: channel invalid (ChID, exception, engine, state before)\0",
        u64::from(chid),
        u64::from(rc.except_type),
        u64::from(rc.engine),
        before as u64,
    );
    true
}

/// The GPU's side of the channel, for host tests.
#[cfg(test)]
pub(crate) mod test_gpu {
    use super::*;
    use core::mem::MaybeUninit;
    use core::sync::atomic::AtomicBool;
    use nv_rs_core::gpu::uvm_push::{ce, host};
    use std::sync::{Arc, Mutex};
    use std::thread;

    /// What one method group of a push makes the GPU do.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Op {
        Copy { dst: u64, src: u64, bytes: u32, pipelined: bool },
        Fill { dst: u64, elements: u32 },
        WaitForIdle,
        /// Of a whole VA space.
        Invalidate,
        /// Of the `bytes` around `at`.
        InvalidateAt { at: u64, bytes: u64 },
        /// The tracking semaphore's payload.
        Release(u32),
    }

    /// The operations of a push's `words`, in order.
    pub(crate) fn decode(words: &[u32]) -> Vec<Op> {
        let mut ops = Vec::new();
        let mut regs = vec![0u32; 0x1000];
        let mut at = 0usize;
        while at < words.len() {
            let (header, count) = (words[at], (words[at] >> 16 & 0x1fff) as usize);
            for (i, &word) in words[at + 1..][..count].iter().enumerate() {
                let method = ((header & 0xfff) + i as u32) << 2;
                regs[method as usize >> 2] = word;
                let reg = |m: u32| regs[m as usize >> 2];
                let pair = |m: u32| u64::from(reg(m)) << 32 | u64::from(reg(m + 4));
                match method {
                    host::WFI => ops.push(Op::WaitForIdle),
                    host::MEM_OP_D if word >> 27 == host::MEM_OP_D_OPERATION_MMU_TLB_INVALIDATE >> 27 => {
                        ops.push(Op::Invalidate);
                    }
                    // a replay or a cancel has the same operation, and says so in its REPLAY field
                    host::MEM_OP_D
                        if word >> 27 == host::MEM_OP_D_OPERATION_MMU_TLB_INVALIDATE_TARGETED >> 27
                            && reg(host::MEM_OP_C) >> 2 & 7 == 0 =>
                    {
                        ops.push(Op::InvalidateAt {
                            at: u64::from(reg(host::MEM_OP_B)) << 32 | u64::from(reg(host::MEM_OP_A) & !0xfff),
                            bytes: 0x1000 << (reg(host::MEM_OP_A) & 0x3f),
                        });
                    }
                    ce::LAUNCH_DMA if word & ce::LAUNCH_DMA_SEMAPHORE_TYPE_RELEASE_ONE_WORD != 0 => {
                        ops.push(Op::Release(reg(ce::SET_SEMAPHORE_PAYLOAD)));
                    }
                    ce::LAUNCH_DMA if word & ce::LAUNCH_DMA_REMAP_ENABLE != 0 => ops.push(Op::Fill {
                        dst: pair(ce::OFFSET_OUT_UPPER),
                        elements: reg(ce::LINE_LENGTH_IN),
                    }),
                    ce::LAUNCH_DMA => ops.push(Op::Copy {
                        dst: pair(ce::OFFSET_OUT_UPPER),
                        src: pair(ce::OFFSET_IN_UPPER),
                        bytes: reg(ce::LINE_LENGTH_IN),
                        pipelined: word & 3 == ce::LAUNCH_DMA_DATA_TRANSFER_TYPE_PIPELINED,
                    }),
                    _ => {}
                }
            }
            at += 1 + count;
        }
        ops
    }

    /// A Ready channel with a thread as its GPU: it fetches the pushes behind GPPut, records what they do and releases
    /// the tracking semaphore. It moves no memory.
    pub(crate) struct Channel {
        layer: *mut Ga10xGpu,
        _buffer: Vec<u32>,
        limit: Arc<AtomicU64>,
        stop: Arc<AtomicBool>,
        ops: Arc<Mutex<Vec<Op>>>,
        gpu: Option<thread::JoinHandle<()>>,
        /// The doorbell's register.
        _regs: ga10x_gsp::RegsFixture,
    }

    impl Channel {
        pub(crate) fn up(gpu_id: u32) -> Self {
            let regs = ga10x_gsp::RegsFixture::on();
            let mut buffer = vec![0u32; uc::CHANNEL_SIZE as usize / 4];
            // all-zero is a valid layer with nothing allocated ([`UvmCh`])
            let layer = Box::into_raw(Box::<Ga10xGpu>::new_zeroed()).cast::<Ga10xGpu>();
            let g = unsafe { &mut *layer };
            g.gpu_id = gpu_id;
            let ch = &mut g.uvmch.ch;
            (ch.pb_cpu, ch.pb_bytes) = (buffer.as_mut_ptr(), uc::CHANNEL_SIZE);
            (ch.token, ch.userd_sysmem) = (1, true);
            {
                let _p = Producer::lock();
                set_state(g, ChState::Ready);
            }
            let (limit, stop) = (Arc::new(AtomicU64::new(u64::MAX)), Arc::new(AtomicBool::new(false)));
            let ops = Arc::new(Mutex::new(Vec::new()));
            let gpu = {
                let (limit, stop, ops) = (limit.clone(), stop.clone(), ops.clone());
                let base = buffer.as_mut_ptr() as usize;
                thread::spawn(move || run(base, &limit, &stop, &ops))
            };
            Self {
                layer,
                _buffer: buffer,
                limit,
                stop,
                ops,
                gpu: Some(gpu),
                _regs: regs,
            }
        }

        /// The payload of the last push the GPU fetches; `u64::MAX` at first.
        pub(crate) fn limit(&self) -> Arc<AtomicU64> {
            self.limit.clone()
        }

        pub(crate) fn take_ops(&self) -> Vec<Op> {
            core::mem::take(&mut *self.ops.lock().unwrap())
        }
    }

    impl Drop for Channel {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            self.gpu.take().unwrap().join().unwrap();
            {
                let _p = Producer::lock();
                set_state(unsafe { &mut *self.layer }, ChState::Off);
            }
            drop(unsafe { Box::from_raw(self.layer.cast::<MaybeUninit<Ga10xGpu>>()) });
        }
    }

    /// The payload of the newest push on the live channel of `gpu_id`.
    pub(crate) fn queued(gpu_id: u32) -> u64 {
        let _p = Producer::lock();
        live(gpu_id, None).unwrap().uvmch.ring.queued
    }

    /// The live channel of `gpu_id` fails, as after a wait that timed out.
    pub(crate) fn lose(gpu_id: u32) {
        let _p = Producer::lock();
        invalid(live(gpu_id, None).unwrap());
    }

    fn run(base: usize, limit: &AtomicU64, stop: &AtomicBool, ops: &Mutex<Vec<Op>>) {
        let word = |offset: u32| unsafe { (base as *mut u32).add(offset as usize / 4) };
        let read = |offset: u32| unsafe { ptr::read_volatile(word(offset)) };
        let (mut get, mut fetched) = (0u32, 0u64);
        while !stop.load(Ordering::SeqCst) {
            if fetched >= limit.load(Ordering::SeqCst) || get == read(uc::USERD_OFFSET + uc::USERD_GP_PUT) {
                thread::sleep(core::time::Duration::from_micros(5));
                continue;
            }
            fence(Ordering::SeqCst);
            let entry = Ring::gp_entry_offset(get);
            let (lo, hi) = (read(entry), read(entry + 4));
            let start = (u64::from(hi & 0xff) << 32 | u64::from(lo & !3)) - uc::PB_VA;
            let dwords = hi >> host::GP_ENTRY1_LENGTH_SHIFT & host::GP_ENTRY1_LENGTH_MAX;
            let words: Vec<u32> = (0..dwords).map(|i| read(start as u32 + i * 4)).collect();
            for op in decode(&words) {
                ops.lock().unwrap().push(op);
                if let Op::Release(payload) = op {
                    fence(Ordering::SeqCst);
                    unsafe { ptr::write_volatile(word(uc::SEMAPHORE_OFFSET), payload) };
                }
            }
            get = (get + 1) % uc::GPFIFO_ENTRIES;
            fetched += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A push per copy, all of them queued before the first one is waited for.
    #[test]
    fn the_queue_measurement_makes_one_push_per_copy() {
        use test_gpu::Op;
        unsafe extern "C" {
            fn fixture_pci_create() -> *mut c_void;
            fn fixture_pci_close(pci: *mut c_void) -> i32;
        }
        const GPU: u32 = 0x00f2;
        let gpu = test_gpu::Channel::up(GPU);
        let g = live(GPU, None).unwrap();
        // the self-test's pushes read the work-submit token from the notifier
        let pci = unsafe { fixture_pci_create() };
        g.sys.open(pci).unwrap();
        g.uvmch.ch.notifier = g.sys.alloc(0x1000).unwrap();
        let token = g.uvmch.ch.notifier + u64::from(ce_utils::WORK_SUBMIT_TOKEN_INFO32);
        g.sys.write(token, &g.uvmch.ch.token.to_le_bytes()).unwrap();
        let t = &mut g.uvmch.test;
        (t.vram, t.src_dma, t.copy_bytes) = (0x4000_0000, 0x20_0000, uc::SELF_TEST_BYTES);
        let limit = gpu.limit();
        limit.store(0, Ordering::SeqCst);
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(core::time::Duration::from_millis(50));
                let before_the_first_is_done = test_gpu::queued(GPU);
                limit.store(u64::MAX, Ordering::SeqCst);
                assert_eq!(before_the_first_is_done, u64::from(uc::QUEUED_COPIES));
            });
            let (first, all) = queued_copies(g).unwrap();
            assert!(0 < first && first <= all);
        });
        let copy = Op::Copy {
            dst: 0x4000_0000,
            src: 0x20_0000,
            bytes: uc::SELF_TEST_BYTES,
            pipelined: true,
        };
        let expected: Vec<Op> = (1..=uc::QUEUED_COPIES).flat_map(|n| [copy, Op::Release(n)]).collect();
        assert_eq!(gpu.take_ops(), expected);
        assert!(g.sys.close());
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    /// 512 copies of 4 KiB, what a block of scattered pages takes: some 36 of them fill the pushbuffer.
    #[test]
    fn a_push_waits_for_room_in_a_full_ring() {
        const GPU: u32 = 0x00f1;
        let gpu = test_gpu::Channel::up(GPU);
        let limit = gpu.limit();
        limit.store(0, Ordering::SeqCst);
        let full = || {
            let _p = Producer::lock();
            live(GPU, None).unwrap().uvmch.ring.oldest_if_full().is_some()
        };
        let mut pushes = 0u64;
        while !full() {
            push_live_async(GPU, |p| {
                for page in 0..512u64 {
                    p.memcopy(
                        Address::Physical(Aperture::Vid, page << 12),
                        Address::Physical(Aperture::Sys, page << 13),
                        0x1000,
                    )?;
                }
                Ok(())
            })
            .unwrap();
            pushes += 1;
        }
        assert!(pushes > 8, "{pushes}");
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(core::time::Duration::from_millis(20));
                limit.store(u64::MAX, Ordering::SeqCst);
            });
            let (_, payload) = push_live_async(GPU, |p| p.membar_sys()).unwrap();
            assert_eq!(payload, pushes + 1);
        });
        let pdb = Phys {
            address: 0x2000_0000,
            aperture: uc::pdb_aperture(false),
        };
        assert_eq!(tlb_invalidate(GPU, pdb, PteUpdate::Upgrade), uc::Pushed::Completed);
        assert_eq!(gpu.take_ops().last(), Some(&test_gpu::Op::Release(pushes as u32 + 2)));
    }
}
