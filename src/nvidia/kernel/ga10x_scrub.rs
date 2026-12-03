//! The R620 session's VRAM scrubber (VRAM scrub Stage 2, `nvdriver-work/notes/scrub-plan.json` S9-S13): a copy-engine
//! channel of the kernel side's own that zeroes freed client video memory, as stock's PMA scrubber does through its
//! CeUtils channel (mem_scrub.c, ce_utils.c, channel_utils.c). It is built only behind the module parameter
//! `r620_scrub_ce` (rmapi_node.c; default 2, 0: never); until it is Ready, Stage 1's zero on allocation is the only scrub,
//! and it stays the scrub whenever the scrubber is not Ready.
//!
//! S10 builds it at the session's first device open and self-tests it on a kernel-side page ([`device_opened`]). S11
//! submits, follows and waits for its memsets ([`submit`], [`progress`], [`wait`]) and offers them to the core's
//! memory objects (`OsMemory::vidmem_scrub_*` through `KernelOs`: [`scrubber`], [`client_submit`],
//! [`client_progress`], [`client_wait`], [`invalidate`]) once `r620_scrub_ce=2`; with 1 a 5000-memset loop on the
//! self-test page follows the self-test ([`self_test_loop`]). From S12 the core's scrub-on-free state machine
//! (`memory::ScrubList`) submits every client free through [`client_submit`] and reaps and waits through
//! [`client_progress`] and [`client_wait`]; the session's end waits for what is pending ([`drain`]) before the teardown
//! sweep, and S13 frees the scrubber's client before GSP-RM's unload ([`teardown`], on the runtime worker), as stock's
//! `ceutilsDestruct_IMPL` does. The objects, their parameters, the release policy and
//! the submission ring are `nv_rs_core::gpu::scrub_channel`; the memset stream is `ce_utils`. Everything here but the
//! session's end runs under the RM API node's lock, on a requester's thread: the RPCs and the register work go through
//! the runtime worker (`gsp_bringup::r620_rpc`, `r620_mem_op`), which refuses them on itself. The session's end runs on
//! the worker: [`drain`] only reads system memory, and [`teardown`]'s RPC is sent by the worker's own stop path.
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{fence, Ordering};

use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp::{self, EINVAL, EIO, ENOMEM, ETIMEDOUT};
use crate::ga10x_objects as objs;
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::ce_utils::{self, MemsetBlock, MemsetChunk, BLOCK_DWORDS};
use nv_rs_core::gpu::gsp_client::{self as client, Aperture, PteUpdate};
use nv_rs_core::gpu::gsp_objects::{self as objabi, RcTriggered};
pub(crate) use nv_rs_core::gpu::scrub_channel::ScrubState;
use nv_rs_core::gpu::scrub_channel::{
    self as sc, handle, Build, ChannelMemory, PageRuns, Ring, Rpc, Step,
};
use nv_rs_core::rmapi::memory::{ScrubFailure, ScrubberState};
use nv_rs_core::rmapi::status;

unsafe extern "C" {
    /// The `r620_scrub_ce` module parameter (rmapi_node.c).
    fn nv_rs_rmapi_r620_scrub_ce() -> u32;
    fn nv_rs_rmapi_os_alloc_pages(
        count: u64,
        page: u64,
        contiguous: bool,
        cache: u32,
        token: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_os_free_pages(token: u64);
    fn nv_rs_rmapi_os_kernel_map(token: u64, size: u64) -> u32;
    fn nv_rs_rmapi_os_kernel_addr(token: u64) -> *mut c_void;
    fn nv_rs_rmapi_os_pages_uc(token: u64, uc: *mut bool) -> u32;
    fn nv_rs_rmapi_os_page_dma(gpu_id: u32, token: u64, page_index: u64, dma_out: *mut u64) -> u32;
    fn nv_rs_os_tgid() -> u32;
}

/// `NV_ERR_INSUFFICIENT_RESOURCES`: no copy engine qualifies (`ceutilsGetFirstCe_IMPL`, ce_utils.c:85-88).
const ST_INSUFFICIENT_RESOURCES: u32 = 0x1a;
/// `NV_ERR_NO_FREE_FIFOS`: no kernel ChID or TSG id left.
const ST_NO_FREE_FIFOS: u32 = 0x4f;

/// The R620 VRAM scrubber of one GPU (`Ga10xGpu::scrub`). Valid all-zero (Off, nothing allocated).
pub(crate) struct ScrubCe {
    pub state: ScrubState,
    /// The build ran in this session (once, at the first device open with `r620_scrub_ce` >= 1).
    pub tried: bool,
    /// Whether GSP-RM may hold the scrubber's client and channel (`scrub_channel::Build`).
    pub build: Build,
    /// A failed build whose client free GSP-RM did not confirm: everything below the client stays for the session
    /// (the golden context's `golden_held` pattern; the session's end frees it).
    pub held: bool,
    /// The copy engine (`COPY(ce)`) and its runlist.
    pub ce: u32,
    pub runlist: u32,
    /// Its channel's ChID (0: none; ChID 0 is GSP-RM's) and instance block in the kernel-side video memory (0: none):
    /// marked from their choice until GSP-RM confirmed the client's free, and only if GSP-RM never had the channel;
    /// `rc_triggered` names the scrubber by them.
    pub chid: u32,
    pub inst: u64,
    /// The internal channel group's TSG id (0: none).
    pub tsg: u32,
    /// The work-submit token (RUNLIST_ID | ChID) written to the notifier.
    pub token: u32,
    /// The VA space's root (its tables are the kernel side's).
    pub vas_root: u64,
    /// USERD (kernel-side video memory).
    pub userd: u64,
    /// The internal group's method buffer and the notifier (the layer's cached system memory, `SysPool`).
    pub mthd: u64,
    pub mthd_size: u64,
    pub notifier: u64,
    /// The channel buffer: `ce_utils::CHANNEL_PAGES` uncached pages (OS token), its kernel mapping, and whether the
    /// uncached conversion took. That answer is only noted: the GPU maps the buffer SYS_COH either way, as stock does
    /// (`map`).
    pub pb_token: u64,
    pub pb_cpu: *mut u32,
    pub pb_uc: bool,
    /// The self-test's kernel-side page while the copy engine may write it.
    pub test_page: u64,
    /// `lastSubmittedEntry`, `lastSubmittedPayload`, `lastCompletedPayload` (CeUtils / OBJCHANNEL;
    /// `scrub_channel::Ring`).
    pub ring: Ring,
    /// The doorbell hand-offs (`Ga10xMem::scrub_kick`, one worker request each) since the last reset, their summed and
    /// their longest time: the cost scrub plan unknown H12 asks for.
    pub kicks: u64,
    pub kick_ns: u64,
    pub kick_max_ns: u64,
    /// The first client memset of [`TIMED_BYTES`] or more, timed once per session from its submit to the return of the
    /// wait that saw it complete, poll granularity included (scrub plan unknown H13, the copy engine's fill rate): its
    /// payload (0: none in flight), bytes and submit time; `timed_done` once noted.
    pub timed: u64,
    pub timed_bytes: u64,
    pub timed_start: u64,
    pub timed_done: bool,
    /// A client memset of a kind other than GENERIC_MEMORY or PITCH was noted (once per session, scrub plan unknown
    /// H6), as Stage 1 notes its CPU zero of one (`gsp_client::r620_zero_client_video`).
    pub kind_noted: bool,
    /// The first client wait that waited for more than one memset (the scrub-on-free list's full-list or out-of-memory
    /// wait, or a grant's memset queued behind freed memory; scrub plan S12) was noted, once per session.
    pub queue_wait_noted: bool,
}

/// A client memset this large is timed once per session ([`ScrubCe::timed`]), as Stage 1 times its first CPU zero of
/// 64 MiB or more (`gsp_client::r620_zero_client_video`).
const TIMED_BYTES: u64 = 64 << 20;

/// A memset the channel did not complete or did not confirm: its errno, and whether the copy engine may still write its
/// range (a kick of it was handed to the runtime worker, or its wait ran out).
#[derive(Clone, Copy)]
pub(crate) struct Unconfirmed {
    pub errno: i32,
    pub may_write: bool,
}

impl Unconfirmed {
    /// Nothing of the memset reached the worker.
    const fn unsent(errno: i32) -> Self {
        Self {
            errno,
            may_write: false,
        }
    }
}

/// The NV_STATUS the memory objects get for a scrubber errno: TIMEOUT for a wait that ran out (`channelWaitForFreeEntry`
/// and `channelWaitForFinishPayload` return NV_ERR_TIMEOUT, channel_utils.c:341-447), INVALID_ARGUMENT for a request
/// the scrubber refuses (as `ceutilsMemset_IMPL`'s checks, ce_utils.c:670-700), INVALID_STATE otherwise (the worker or
/// the GPU failed; stock's status while its scrubber is invalid, phys_mem_allocator.c:777-788).
fn status_of(errno: i32) -> NvStatus {
    match errno {
        ETIMEDOUT => status::TIMEOUT,
        EINVAL => status::INVALID_ARGUMENT,
        _ => status::INVALID_STATE,
    }
}

/// A failed build step: its RM status or errno.
#[derive(Clone, Copy)]
struct Fail {
    step: Step,
    status: u32,
    errno: i32,
}

impl Fail {
    const fn errno(step: Step, errno: i32) -> Self {
        Self {
            step,
            status: 0,
            errno,
        }
    }

    const fn status(step: Step, status: u32) -> Self {
        Self {
            step,
            status,
            errno: 0,
        }
    }
}

/// An errno for a note: its magnitude (the layer's errnos are negative: `ga10x_gsp::EIO`, -5, is noted as 5); 0 for
/// none.
fn errno_note(e: Option<i32>) -> u64 {
    e.map_or(0, |e| u64::from(e.unsigned_abs()))
}

/// `r620_scrub_ce`: 0 (never build), 1 (build and self-test, plus the self-test loop; the memory objects never see the
/// scrubber), 2 (build and self-test; the memory objects use it: since S11 for the zero of a client grant, from S12 for
/// scrub-on-free). Any other value is 0.
pub(crate) fn mode() -> u32 {
    sc::scrub_mode(unsafe { nv_rs_rmapi_r620_scrub_ce() })
}

/// A device file of `gpu_id` was opened (`nv_rs_rmapi_gpu_open`, the RM API node's lock held, the opener's thread).
/// With `r620_scrub_ce` >= 1, the first open of an R620 session builds the scrubber and self-tests it, once per session:
/// stock builds it at state load (`memmgrScrubHandlePostSchedulingEnable_GP100` -> `scrubberConstruct`,
/// mem_mgr_scrub_gp100.c:41-66); the layer's first point with the runtime up and a requester thread is the first open
/// (deviation (d)). A failure leaves it Invalid for the session; nothing else changes (Stage 1 stays the scrub).
#[inline(never)]
pub(crate) fn device_opened(gpu_id: u32) {
    if mode() == 0 {
        return;
    }
    let Some(g) = crate::gsp_client::r620_get(gpu_id) else {
        return;
    };
    if g.scrub.tried {
        return;
    }
    g.scrub.tried = true;
    let start = ga10x_gsp::now_ns();
    let built = construct(g).and_then(|()| self_test(g, mode() == 1));
    match built {
        Ok(memset_ns) => {
            g.scrub.state = ScrubState::Ready;
            ga10x_gsp::note(
                g.pci,
                b"R620 scrubber: self-test pass, Ready (ChID, token, memset ns, build ns)\0",
                u64::from(g.scrub.chid),
                u64::from(g.scrub.token),
                memset_ns,
                ga10x_gsp::now_ns().saturating_sub(start),
            );
        }
        Err(f) => fail(g, f),
    }
}

/// Builds the scrubber's channel as `ceutilsConstruct_IMPL` does (ce_utils.c:248-404; `scrub_channel` has the objects
/// and their parameters): the copy engine, the channel's ids and memory, then the RPCs in stock's order with the
/// mappings before the channel, and the work-submit token. Every step's outcome is noted (scrub plan unknowns H9-H11,
/// H16, H17). On an error the caller releases what may go ([`fail`]).
#[inline(never)]
fn construct(g: &mut Ga10xGpu) -> Result<(), Fail> {
    choose_ce(g)?;
    take_ids(g)?;
    alloc_memory(g)?;
    let mut pb = crate::ga10x_mem::params(objabi::channel_620::SIZE)
        .map_err(|e| Fail::errno(Step::Client, e))?;
    for rpc in [Rpc::Client, Rpc::Device, Rpc::Subdevice, Rpc::VaSpace] {
        let p = &mut pb.get()[..rpc.params_len()];
        let encoded = match rpc {
            Rpc::Client => sc::encode_client(p),
            Rpc::Device => sc::encode_device(p),
            Rpc::Subdevice => sc::encode_subdevice(p),
            _ => sc::encode_vaspace(p),
        };
        encoded.map_err(|_| Fail::errno(rpc.step(), EINVAL))?;
        send(g, rpc, p)?;
    }
    server_pdes(g)?;
    map(g)?;
    {
        let mut rq = crate::ga10x_mem::params(objabi::channel_620::REQUEST_MIN)
            .map_err(|e| Fail::errno(Step::Channel, e))?;
        let s = &g.scrub;
        let m = ChannelMemory {
            chid: s.chid,
            tsg: s.tsg,
            inst: s.inst,
            userd: s.userd,
            mthd: s.mthd,
            mthd_size: s.mthd_size,
            notifier: s.notifier,
            process_id: unsafe { nv_rs_os_tgid() },
        };
        let p = &mut pb.get()[..Rpc::Channel.params_len()];
        let request = &mut rq.get()[..objabi::channel_620::REQUEST_MIN];
        sc::encode_channel(p, request, s.ce, &m).map_err(|_| Fail::errno(Step::Channel, EINVAL))?;
        send(g, Rpc::Channel, p)?;
    }
    {
        let p = &mut pb.get()[..Rpc::Copy.params_len()];
        sc::encode_copy(p, g.scrub.ce).map_err(|_| Fail::errno(Step::Copy, EINVAL))?;
        send(g, Rpc::Copy, p)?;
    }
    {
        let p = &mut pb.get()[..Rpc::Schedule.params_len()];
        fw_copy(p, &ce_utils::GPFIFO_SCHEDULE_PARAMS);
        send(g, Rpc::Schedule, p)?;
    }
    token(g)?;
    let s = &g.scrub;
    ga10x_gsp::note(
        g.pci,
        b"R620 scrubber: built (ChID, TSG id, token, VA space root)\0",
        u64::from(s.chid),
        u64::from(s.tsg),
        u64::from(s.token),
        s.vas_root,
    );
    Ok(())
}

fn fw_copy(dst: &mut [u8], src: &[u8]) {
    nv_rs_core::gpu::ga10x_gsp::copy(dst, src);
}

/// The copy engine `ceutilsGetFirstCe_IMPL` picks (ce_utils.c:49-88, called at :365; `ce_utils::select_scrub_ce`) from
/// GSP-RM's device info table (`r620_devinfo`, without the GR buffer info). Every copy engine of the table is noted
/// with its runlist and PBDMA (unknown H10), then the choice.
#[inline(never)]
fn choose_ce(g: &mut Ga10xGpu) -> Result<(), Fail> {
    g.r620_devinfo()
        .map_err(|e| Fail::errno(Step::CopyEngine, e))?;
    let engines = &g.engines[..g.num_engines];
    for e in engines
        .iter()
        .filter(|e| objabi::is_copy_engine(e.rm_engine_type))
    {
        ga10x_gsp::note(
            g.pci,
            b"R620 scrubber: copy engine (engine type, runlist, PBDMA, GRCE)\0",
            u64::from(e.rm_engine_type),
            u64::from(e.runlist),
            u64::from(e.pbdma[0]),
            u64::from(objabi::ce_is_grce(engines, e.rm_engine_type)),
        );
    }
    let mem = &g.mem;
    let ce = ce_utils::select_scrub_ce(engines, |t| mem.engine_exposed(t))
        .ok_or(Fail::status(Step::CopyEngine, ST_INSUFFICIENT_RESOURCES))?;
    let t = ce_utils::copy_engine_type(ce);
    let e = engines
        .iter()
        .find(|e| e.rm_engine_type == t)
        .copied()
        .ok_or(Fail::status(Step::CopyEngine, ST_INSUFFICIENT_RESOURCES))?;
    ga10x_gsp::note(
        g.pci,
        b"R620 scrubber: copy engine chosen (CE, runlist, PBDMA, engine type)\0",
        u64::from(ce),
        u64::from(e.runlist),
        u64::from(e.pbdma[0]),
        u64::from(t),
    );
    g.scrub.ce = ce;
    g.scrub.runlist = e.runlist;
    Ok(())
}

/// A kernel ChID (`gsp_objects::kernel_chid`, below the clients' first; another than the golden context's, which marks
/// its own) and a TSG id for the internal channel group, marked in use at once: stock allocates the ChID before the
/// channel (`kchannelAllocHwID_HAL`, kernel_channel.c:884-900).
fn take_ids(g: &mut Ga10xGpu) -> Result<(), Fail> {
    let chid = objabi::kernel_chid(|c| g.objs.chid_used(c as usize))
        .ok_or(Fail::status(Step::Ids, ST_NO_FREE_FIFOS))?;
    g.objs.chid_set(chid as usize, true);
    g.scrub.chid = chid;
    let tsg = g
        .objs
        .free_tsg_id()
        .ok_or(Fail::status(Step::Ids, ST_NO_FREE_FIFOS))?;
    g.objs.tsg_id_set(tsg, true);
    g.scrub.tsg = tsg;
    Ok(())
}

/// The channel's memory: instance block and USERD in the kernel-side video memory, zeroed (stock's reserved heap,
/// `_memUtilsAllocateUserD`, mem_utils_gm107.c:1017-1084); the internal group's method buffer (size from
/// `CE_GET_FAULT_METHOD_BUFFER_SIZE` on the internal subdevice, `kceGetFaultMethodBufferSize_IMPL`, kernel_ce.c:
/// 843-863) and the notifier (PCI CACHED, mem_utils_gm107.c:154-155, 238) in the layer's cached system memory; the
/// channel buffer in `CHANNEL_PAGES` PCI UNCACHED pages (mem_utils_gm107.c:141-147), mapped for the CPU. The pages come
/// zeroed, so both semaphores start at 0.
#[inline(never)]
fn alloc_memory(g: &mut Ga10xGpu) -> Result<(), Fail> {
    let kernel = |g: &mut Ga10xGpu| {
        g.mem
            .alloc(0x1000, 0x1000)
            .ok_or(Fail::errno(Step::KernelMemory, ENOMEM))
    };
    g.scrub.inst = kernel(g)?;
    g.scrub.userd = kernel(g)?;
    if !g.sys.is_open() {
        g.sys
            .open(g.pci)
            .map_err(|e| Fail::errno(Step::MethodBuffer, e))?;
    }
    let mut size = [0u8; 4];
    let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
    match g.rm_control(ic, is, sc::FAULT_METHOD_BUFFER_SIZE_CMD, &mut size) {
        Ok(0) => {}
        Ok(st) => return Err(Fail::status(Step::MethodBuffer, st)),
        Err(e) => return Err(Fail::errno(Step::MethodBuffer, e)),
    }
    let size = u64::from(u32::from_le_bytes(size));
    if size == 0 {
        return Err(Fail::errno(Step::MethodBuffer, EINVAL));
    }
    g.scrub.mthd = g
        .sys
        .alloc(size)
        .map_err(|e| Fail::errno(Step::MethodBuffer, e))?;
    g.scrub.mthd_size = size;
    g.scrub.notifier = g
        .sys
        .alloc(0x1000)
        .map_err(|e| Fail::errno(Step::Notifier, e))?;
    let pages = u64::from(ce_utils::CHANNEL_PAGES);
    let mut token = 0u64;
    let st = unsafe {
        nv_rs_rmapi_os_alloc_pages(pages, 0x1000, false, sc::MEMORY_UNCACHED, &mut token)
    };
    if st != 0 {
        return Err(Fail::status(Step::ChannelBuffer, st));
    }
    g.scrub.pb_token = token;
    let st = unsafe { nv_rs_rmapi_os_kernel_map(token, pages << 12) };
    if st != 0 {
        return Err(Fail::status(Step::ChannelBuffer, st));
    }
    let cpu = unsafe { nv_rs_rmapi_os_kernel_addr(token) };
    if cpu.is_null() {
        return Err(Fail::errno(Step::ChannelBuffer, ENOMEM));
    }
    g.scrub.pb_cpu = cpu.cast();
    let mut uc = false;
    let st = unsafe { nv_rs_rmapi_os_pages_uc(token, &mut uc) };
    if st != 0 {
        return Err(Fail::status(Step::ChannelBuffer, st));
    }
    g.scrub.pb_uc = uc;
    Ok(())
}

/// One RPC of the build (`Rpc::header`), sent through the layer, with GSP-RM's answer noted and recorded in `build`.
#[inline(never)]
fn send(g: &mut Ga10xGpu, rpc: Rpc, p: &mut [u8]) -> Result<(), Fail> {
    let (client, a, b, class) = rpc.header(ce_utils::AMPERE_DMA_COPY_B);
    g.scrub.build.sending(rpc);
    let answer = if rpc.control() {
        g.rm_control(client, a, b, p)
    } else {
        g.rm_alloc(client, a, b, class, p)
    };
    let go = g.scrub.build.answered(rpc, answer);
    ga10x_gsp::note(
        g.pci,
        b"R620 scrubber: RPC (step, object or command, status, errno)\0",
        rpc.step() as u64,
        u64::from(b),
        u64::from(answer.unwrap_or(0)),
        errno_note(answer.err()),
    );
    if go {
        Ok(())
    } else {
        Err(Fail {
            step: rpc.step(),
            status: answer.unwrap_or(0),
            errno: answer.err().unwrap_or(0),
        })
    }
}

/// The VA space's directories down to GSP-RM's reserved range and `COPY_SERVER_RESERVED_PDES`
/// (`ga10x_objects::vas_kernel_side`, which records the space), then marked for a full walk at its release: the
/// channel buffer and the notifier get page tables below them.
fn server_pdes(g: &mut Ga10xGpu) -> Result<(), Fail> {
    g.scrub.build.sending(Rpc::ServerPdes);
    let r = objs::vas_kernel_side(g, handle::CLIENT, handle::VASPACE);
    let answer = r.map(|(st, _)| st);
    let go = g.scrub.build.answered(Rpc::ServerPdes, answer);
    let root = r.map_or(0, |(_, root)| root);
    ga10x_gsp::note(
        g.pci,
        b"R620 scrubber: RPC (step, object or command, status, errno)\0",
        Rpc::ServerPdes as u64,
        u64::from(sc::SERVER_PDES_CMD),
        u64::from(answer.unwrap_or(0)),
        errno_note(answer.err()),
    );
    if !go {
        return Err(Fail {
            step: Step::ServerPdes,
            status: answer.unwrap_or(0),
            errno: answer.err().unwrap_or(0),
        });
    }
    g.scrub.vas_root = root;
    objs::vas_mark_walk(g, handle::CLIENT, handle::VASPACE);
    Ok(())
}

/// The channel buffer at `PB_VA` and the notifier at `NOTIFIER_VA`, 4 KiB PTEs in the scrubber's space, then the TLB
/// invalidate: as `pRmApi->Map` maps them (mem_utils_gm107.c:723-746). Both are SYS_COH + VOL. Stock maps both with
/// OS46 `CACHE_SNOOP_ENABLE` (`cacheSnoopFlag`, mem_utils_gm107.c:452-455, 730, 743), because
/// `PDB_PROP_CL_IS_CHIPSET_IO_COHERENT` is set by default and only Tegra clears it (chipset.c:54-59). The memdesc's
/// cpuCacheSnoop stays `MEMDESC_CACHE_SNOOP_DEFER_TO_MAP` (g_mem_desc_nvoc.h:639), so `dmaAllocMapping_GM107` takes
/// the snoop from the map flag (virt_mem_allocator_gm107.c:428-438). On a platform that is not fully coherent it then
/// picks SYS_COH (:1216-1228), with VOL from the memory's GPU-uncached attribute (:1323-1324,
/// `dmaIsDefaultGpuUncached_GM107` :270-293). This holds whether or not the channel buffer's uncached conversion took.
/// The PTE aperture and `pb_uc` are noted (unknown H11).
#[inline(never)]
fn map(g: &mut Ga10xGpu) -> Result<(), Fail> {
    let err = |e: i32| Fail::errno(Step::Map, e);
    let (root, token, uc) = (g.scrub.vas_root, g.scrub.pb_token, g.scrub.pb_uc);
    let aperture = Aperture::SysCoh;
    let mut runs = PageRuns::new(sc::PB_VA);
    let (mut first, mut count) = (0u64, 0u64);
    for i in 0..u64::from(ce_utils::CHANNEL_PAGES) {
        let mut dma = 0u64;
        let st = unsafe { nv_rs_rmapi_os_page_dma(g.gpu_id, token, i, &mut dma) };
        if st != 0 {
            return Err(Fail::status(Step::Map, st));
        }
        if i == 0 {
            first = dma;
        }
        if let Some((va, pa, bytes)) = runs.push(dma) {
            g.mem.map4k_range(root, va, pa, bytes, aperture).map_err(err)?;
            count += 1;
        }
    }
    if let Some((va, pa, bytes)) = runs.finish() {
        g.mem.map4k_range(root, va, pa, bytes, aperture).map_err(err)?;
        count += 1;
    }
    let notifier = (g.scrub.notifier, u64::from(ce_utils::CHANNEL_NOTIFIER_SIZE));
    g.mem
        .map4k_range(root, sc::NOTIFIER_VA, notifier.0, notifier.1, Aperture::SysCoh)
        .map_err(err)?;
    g.mem.tlb_invalidate(0).map_err(err)?;
    ga10x_gsp::note(
        g.pci,
        b"R620 scrubber: channel buffer mapped (first DMA address, runs, PTE aperture, uncached)\0",
        first,
        count,
        aperture.pte_field(),
        u64::from(uc),
    );
    Ok(())
}

/// The work-submit token (RUNLIST_ID | ChID) into the notifier's work-submit slot, time first and the status last, as
/// `kchannelNotifyWorkSubmitToken` writes it (`scrub_channel::work_submit_token`); then the host semaphore 0
/// (mem_utils.c:2073-2076; the page is zeroed already).
fn token(g: &mut Ga10xGpu) -> Result<(), Fail> {
    let (token, at, rec) = sc::work_submit_token(g.scrub.runlist, g.scrub.chid, objs::ptimer(g));
    let addr = g.scrub.notifier + at;
    let err = |e: i32| Fail::errno(Step::Token, e);
    g.sys.write(addr, &rec[..14]).map_err(err)?;
    fence(Ordering::Release);
    g.sys.write(addr + 14, &rec[14..]).map_err(err)?;
    g.scrub.token = token;
    pb_write(&g.scrub, ce_utils::SEMA_OFFSET, 0).map_err(err)?;
    Ok(())
}

/// A word of the channel buffer (offset `off` < `ce_utils::CHANNEL_SIZE`, 4-byte aligned) through its kernel mapping.
/// `EINVAL` for any other offset or no mapping, so an encoder offset error stops the submit at once instead of
/// surfacing as a wait timeout.
fn pb_write(s: &ScrubCe, off: u32, v: u32) -> Result<(), i32> {
    if s.pb_cpu.is_null() || off >= ce_utils::CHANNEL_SIZE || off % 4 != 0 {
        return Err(EINVAL);
    }
    // inside the CHANNEL_PAGES pages mapped in `alloc_memory`, which stay until `release` / `end`
    unsafe { ptr::write_volatile(s.pb_cpu.add((off / 4) as usize), v) };
    Ok(())
}

/// A word of the channel buffer, as [`pb_write`] addresses it (0 for any other offset). Only read at the fixed offsets
/// of the host semaphore and the finish payload, which are inside the buffer.
fn pb_read(s: &ScrubCe, off: u32) -> u32 {
    if s.pb_cpu.is_null() || off >= ce_utils::CHANNEL_SIZE || off % 4 != 0 {
        return 0;
    }
    unsafe { ptr::read_volatile(s.pb_cpu.add((off / 4) as usize)) }
}

/// The words of the self-test page the self-test writes and reads back: its first, middle and last.
const TEST_WORDS: [u64; 3] = [0, sc::SELF_TEST_BYTES / 2, sc::SELF_TEST_BYTES - 4];

/// The self-test (deviation (e), modelled on `memmgrTestCeUtils`, mem_mgr.c:456-520, which stock runs only for its
/// global CeUtils): a fresh kernel-side page, never client memory, gets `SELF_TEST_PATTERN` at its first, middle and
/// last word through the PRAMIN window; one synchronous memset of the page through the channel; then those words must
/// read 0. With `looped` (`r620_scrub_ce=1`) the loop of [`self_test_loop`] follows on the same page. `Ok(ns)`: the
/// first memset's submit-to-completion time.
#[inline(never)]
fn self_test(g: &mut Ga10xGpu, looped: bool) -> Result<u64, Fail> {
    let err = |e: i32| Fail::errno(Step::SelfTest, e);
    let page = g
        .mem
        .alloc(sc::SELF_TEST_BYTES, 0x1000)
        .ok_or(err(ENOMEM))?;
    g.scrub.test_page = page;
    write_pattern(g, page).map_err(err)?;
    let start = ga10x_gsp::now_ns();
    let id = submit(g, page, sc::SELF_TEST_BYTES).map_err(|u| err(u.errno))?;
    wait(g, id).map_err(err)?;
    let ns = ga10x_gsp::now_ns().saturating_sub(start);
    pattern_cleared(g, page, id)?;
    if looped {
        // the first memset's time, before the loop (S11 review): a loop that stops leaves it in the log too
        ga10x_gsp::note(
            g.pci,
            b"R620 scrubber: self-test memset pass, loop follows (memset ns, payload, loop memsets, loop budget ns)\0",
            ns,
            id,
            u64::from(sc::LOOP_MEMSETS),
            sc::LOOP_BUDGET_NS,
        );
        self_test_loop(g, page)?;
    }
    // the copy engine finished with the page (its payload released after the flush)
    g.mem.free(page, sc::SELF_TEST_BYTES);
    g.scrub.test_page = 0;
    Ok(ns)
}

/// `SELF_TEST_PATTERN` into the self-test page's [`TEST_WORDS`] through the PRAMIN window, read back: EIO when the page
/// cannot show what a memset does.
fn write_pattern(g: &mut Ga10xGpu, page: u64) -> Result<(), i32> {
    for w in TEST_WORDS {
        g.mem.wr32(page + w, sc::SELF_TEST_PATTERN);
    }
    if TEST_WORDS
        .iter()
        .any(|&w| g.mem.rd32(page + w) != sc::SELF_TEST_PATTERN)
    {
        return Err(EIO);
    }
    Ok(())
}

/// After memset `id` of the self-test page completed: its [`TEST_WORDS`] must read `MEMSET_PATTERN`.
fn pattern_cleared(g: &mut Ga10xGpu, page: u64, id: u64) -> Result<(), Fail> {
    let left = [
        g.mem.rd32(page + TEST_WORDS[0]),
        g.mem.rd32(page + TEST_WORDS[1]),
        g.mem.rd32(page + TEST_WORDS[2]),
    ];
    if left == [ce_utils::MEMSET_PATTERN; 3] {
        return Ok(());
    }
    ga10x_gsp::error(
        g.pci,
        b"R620 scrubber: self-test memset completed but left data (first, middle, last word, payload)\0",
        u64::from(left[0]),
        u64::from(left[1]),
        u64::from(left[2]),
        id,
    );
    Err(Fail::status(Step::SelfTest, left[0]))
}

/// The self-test loop of `r620_scrub_ce=1` (scrub plan S11, hardware unknowns H12/H13): `scrub_channel::LOOP_MEMSETS`
/// synchronous memsets of the self-test page, more than the GPFIFO's 4096 entries, so the put index wraps and the
/// host semaphore's free-entry wait (`channelWaitForFreeEntry`, channel_utils.c:388-447) runs across the wrap. One
/// memset is in flight at a time and `Ring::progress` refuses a finish semaphore past the last submitted payload, so a
/// passed wait has completed exactly that memset's payload (the semaphore advances by one each time; the check after
/// the wait only restates what the guard enforces). The pattern goes into the page before the last memset, which must
/// clear it. Notes the submit-to-completion times and the doorbell hand-offs (`Ga10xMem::scrub_kick`, one worker
/// request each).
///
/// It runs at the session's first device open with the RM API node's lock held, in sleeps that cannot be interrupted:
/// about 5000 worker requests and 20 us poll sleeps, expected to take a few hundred milliseconds. So it has limits of
/// its own (S11 review; `scrub_channel::loop_stop`), checked after each memset was seen complete, when nothing is in
/// flight: a memset over `LOOP_SLOW_MEMSET_NS` (50 ms) or a loop over `LOOP_BUDGET_NS` (5 s) stops it with ETIMEDOUT,
/// noting the iteration, the time and min / max, and the usual failed-build path follows (Invalid, client freed, test
/// page kept reserved). The loop then takes at most the 5 s budget plus the one memset that crossed a limit, which its
/// free-entry poll and its wait bound at 4 s each.
#[inline(never)]
fn self_test_loop(g: &mut Ga10xGpu, page: u64) -> Result<(), Fail> {
    let err = |e: i32| Fail::errno(Step::SelfTest, e);
    g.scrub.kicks = 0;
    g.scrub.kick_ns = 0;
    g.scrub.kick_max_ns = 0;
    let (mut min, mut max, mut sum, mut wraps) = (u64::MAX, 0u64, 0u64, 0u64);
    let mut id = 0;
    let loop_start = ga10x_gsp::now_ns();
    for i in 0..sc::LOOP_MEMSETS {
        if i + 1 == sc::LOOP_MEMSETS {
            write_pattern(g, page).map_err(err)?;
        }
        let start = ga10x_gsp::now_ns();
        id = submit(g, page, sc::SELF_TEST_BYTES).map_err(|u| err(u.errno))?;
        wait(g, id).map_err(err)?;
        let now = ga10x_gsp::now_ns();
        let ns = now.saturating_sub(start);
        if g.scrub.ring.last_done != id {
            ga10x_gsp::error(
                g.pci,
                b"R620 scrubber: self-test loop completed another payload than its memset's (iteration, payload, completed)\0",
                u64::from(i),
                id,
                g.scrub.ring.last_done,
                0,
            );
            return Err(err(EIO));
        }
        if g.scrub.ring.last_entry == 0 {
            wraps += 1;
        }
        min = min.min(ns);
        max = max.max(ns);
        sum = sum.saturating_add(ns);
        let elapsed = now.saturating_sub(loop_start);
        if let Some(stop) = sc::loop_stop(elapsed, ns) {
            let what: &'static [u8] = match stop {
                sc::LoopStop::SlowMemset => {
                    b"R620 scrubber: self-test loop stopped, a memset took over 50 ms (memsets done, loop ns, min ns, max ns)\0"
                }
                sc::LoopStop::Budget => {
                    b"R620 scrubber: self-test loop stopped, over its 5 s budget (memsets done, loop ns, min ns, max ns)\0"
                }
            };
            ga10x_gsp::error(g.pci, what, u64::from(i) + 1, elapsed, min, max);
            return Err(err(ETIMEDOUT));
        }
    }
    pattern_cleared(g, page, id)?;
    let s = &g.scrub;
    ga10x_gsp::note(
        g.pci,
        b"R620 scrubber: self-test loop pass (memsets, min ns, mean ns, max ns)\0",
        u64::from(sc::LOOP_MEMSETS),
        min,
        sum / u64::from(sc::LOOP_MEMSETS),
        max,
    );
    ga10x_gsp::note(
        g.pci,
        b"R620 scrubber: self-test loop doorbells (hand-offs, mean ns, max ns, GPFIFO wraps)\0",
        s.kicks,
        s.kick_ns.checked_div(s.kicks).unwrap_or(0),
        s.kick_max_ns,
        wraps,
    );
    Ok(())
}

/// A memset of `bytes` of video memory at `dst` to 0 through the channel, as `ceutilsMemset_IMPL` submits it
/// (ce_utils.c:650-773): one payload, `lastSubmittedPayload + 1` (:703-704, `Ring::next_payload`), its blocks
/// (`ce_utils::memset_chunks`, pipelined as the scrubber asks, mem_scrub.c:1084), the last one releasing the payload.
/// `Ok(payload)`; wait for it with [`wait`]. Any error leaves the scrubber Invalid; it says whether a block of this
/// memset reached the worker (a later block failing after an earlier one was kicked: the copy engine may still write).
#[inline(never)]
fn submit(g: &mut Ga10xGpu, dst: u64, bytes: u64) -> Result<u64, Unconfirmed> {
    let r = (|| {
        if g.scrub.pb_cpu.is_null() || g.scrub.token == 0 {
            return Err(Unconfirmed::unsent(EINVAL));
        }
        let chunks =
            ce_utils::memset_chunks(dst, bytes, true).ok_or(Unconfirmed::unsent(EINVAL))?;
        let payload = g.scrub.ring.next_payload();
        let mut kicked = false;
        for chunk in chunks {
            push_block(g, &chunk, payload).map_err(|u| Unconfirmed {
                may_write: u.may_write || kicked,
                ..u
            })?;
            kicked = true;
        }
        Ok(payload)
    })();
    if r.is_err() {
        g.scrub.state = ScrubState::Invalid;
    }
    r
}

/// One block of a memset, as `_ceutilsSubmitPushBuffer` pushes it (ce_utils.c:558-645):
/// - `channelWaitForFreeEntry` (channel_utils.c:388-447): the put index one past `lastSubmittedEntry`
///   (`Ring::next_block`), once host's semaphore shows another index, polled for up to `GPU_TIMEOUT_DEFAULT`;
/// - `channelFillCePb` (`ce_utils::encode_memset_block`) into a local array of `BLOCK_DWORDS` (25) words, then word
///   by word at the block's place in the pushbuffer;
/// - `channelFillGpFifo` (channel_utils.c:451-571): the GP entry in slot `lastSubmittedEntry`, a full fence for the
///   write-combine flush (:507), then GPPut and the doorbell with the token read from the notifier (:519, 566-567) in
///   one worker request (`Ga10xMem::scrub_kick`), timed for the notes;
/// - `lastSubmittedEntry` = put (ce_utils.c:643, `Ring::kicked`).
///
/// A failure before the kick sends nothing; a kick that failed may still have reached the GPU, unless it was refused
/// before any register write (EINVAL: `scrub_kick`'s checks, on this thread or on the worker).
#[inline(never)]
fn push_block(g: &mut Ga10xGpu, chunk: &MemsetChunk, payload: u64) -> Result<(), Unconfirmed> {
    let (put, slot) = g.scrub.ring.next_block();
    let free = ga10x_gsp::poll_sleep(sc::WAIT_TIMEOUT_US, || {
        ce_utils::entry_free(pb_read(&g.scrub, ce_utils::SEMA_OFFSET), put)
    });
    if !free {
        return Err(Unconfirmed::unsent(ETIMEDOUT));
    }
    let block = MemsetBlock {
        class: ce_utils::AMPERE_DMA_COPY_B,
        pb_va: sc::PB_VA,
        put,
        dst: chunk.dst,
        len: chunk.len,
        pattern: ce_utils::MEMSET_PATTERN,
        pipelined: chunk.pipelined,
        // the copy engine releases the payload's low word; `Ring::progress` extends it
        finish: chunk.last.then_some(payload as u32),
    };
    let mut words = [0u32; BLOCK_DWORDS];
    let n = ce_utils::encode_memset_block(&block, &mut words);
    let at = ce_utils::block_offset(put);
    for (i, &w) in words[..n].iter().enumerate() {
        pb_write(&g.scrub, at.wrapping_add(4 * i as u32), w).map_err(Unconfirmed::unsent)?;
    }
    let gp = ce_utils::gp_entry(sc::PB_VA, put, 4 * n as u32);
    pb_write(&g.scrub, slot, gp[0]).map_err(Unconfirmed::unsent)?;
    pb_write(&g.scrub, slot.wrapping_add(4), gp[1]).map_err(Unconfirmed::unsent)?;
    fence(Ordering::SeqCst);
    let token = g
        .sys
        .rd32(g.scrub.notifier + u64::from(ce_utils::WORK_SUBMIT_TOKEN_INFO32));
    // only the token this channel was given: a notifier that reads otherwise (a failed read is 0, which would ring
    // GSP-RM's own ChID 0 on runlist 0) stops the scrubber before the doorbell
    if token != g.scrub.token {
        ga10x_gsp::error(
            g.pci,
            b"R620 scrubber: notifier token differs, no doorbell (read, expected)\0",
            u64::from(token),
            u64::from(g.scrub.token),
            0,
            0,
        );
        return Err(Unconfirmed::unsent(EIO));
    }
    let start = ga10x_gsp::now_ns();
    let kicked = g.mem.scrub_kick(g.scrub.userd, put, token);
    let ns = ga10x_gsp::now_ns().saturating_sub(start);
    let s = &mut g.scrub;
    s.kicks = s.kicks.wrapping_add(1);
    s.kick_ns = s.kick_ns.saturating_add(ns);
    s.kick_max_ns = s.kick_max_ns.max(ns);
    kicked.map_err(|e| Unconfirmed {
        errno: e,
        may_write: e != EINVAL,
    })?;
    s.ring.kicked(put);
    Ok(())
}

/// `ceutilsUpdateProgress_IMPL` (ce_utils.c:916-951, `Ring::progress`): the payload last completed, from the finish
/// semaphore. `None` when the semaphore would count past the last submitted payload: the scrubber is then Invalid
/// (fail-safe, see `Ring::progress`) and the progress stays where it was.
fn poll(s: &mut ScrubCe, pci: *mut c_void) -> Option<u64> {
    let hw = pb_read(s, ce_utils::FINISH_PAYLOAD_OFFSET);
    if let Some(done) = s.ring.progress(hw) {
        return Some(done);
    }
    if s.state != ScrubState::Invalid {
        ga10x_gsp::error(
            pci,
            b"R620 scrubber: finish semaphore past the last submitted payload, Invalid (read, completed, submitted)\0",
            u64::from(hw),
            s.ring.last_done,
            s.ring.last_payload,
            0,
        );
    }
    s.state = ScrubState::Invalid;
    None
}

/// [`poll`], the progress as it stands when the semaphore is refused.
fn progress(s: &mut ScrubCe, pci: *mut c_void) -> u64 {
    poll(s, pci).unwrap_or(s.ring.last_done)
}

/// `channelWaitForFinishPayload` (channel_utils.c:341-381) as `_waitForPayload` runs it (mem_scrub.c:908-962): progress
/// reaches `id` within `GPU_TIMEOUT_DEFAULT` (4 s, g_gpu_nvoc.h:907). Reads system memory only (no worker request, so
/// neither the worker's request slot nor its 15 s limit is involved), sleeping between polls as stock yields
/// (`osSchedule`). A timeout (ETIMEDOUT) or a refused semaphore (EIO) leaves the scrubber Invalid; whatever was not
/// seen to complete may still be written.
fn wait(g: &mut Ga10xGpu, id: u64) -> Result<(), i32> {
    let pci = g.pci;
    let s = &mut g.scrub;
    let mut refused = false;
    ga10x_gsp::poll_sleep(sc::WAIT_TIMEOUT_US, || match poll(s, pci) {
        Some(_) => s.ring.completed(id),
        None => {
            refused = true;
            true
        }
    });
    if refused {
        return Err(EIO);
    }
    if s.ring.completed(id) {
        return Ok(());
    }
    s.state = ScrubState::Invalid;
    ga10x_gsp::error(
        pci,
        b"R620 scrubber: wait timed out (payload, completed, host semaphore, put)\0",
        id,
        s.ring.last_done,
        u64::from(pb_read(s, ce_utils::SEMA_OFFSET)),
        u64::from(s.ring.last_entry),
    );
    Err(ETIMEDOUT)
}

/// The session ends (`gsp_client::r620_unpublish`, the RM API node's lock held, before the teardown sweep): the memsets
/// submitted so far are waited for, as `scrubberDestruct` waits until no scrub work is pending (mem_scrub.c:273-293,
/// `_isScrubWorkPending` :205-232, under `GPU_TIMEOUT_DEFAULT`), here until `deadline_ns`, the first half of the
/// sweep's budget (`scrub_channel::drain_deadline`, scrub plan S13(a)), so the stop takes no longer than before and the
/// sweep keeps the other half. A timeout leaves the state as it was (the session is ending; [`teardown`] ends it); only
/// a refused semaphore makes a Ready scrubber Invalid, as every [`poll`] does, so `teardown`'s note can then read
/// state before 2 after the drain's own error note. Returns the progress (0 without a built scrubber); what was not
/// seen to complete is the sweep's to zero.
///
/// Deviation (scrub S13 review): only a Ready scrubber is waited for. Stock's `ceutilsDestruct_IMPL` always waits for
/// `lastSubmittedPayload` first (ce_utils.c:429-432), whatever PMA's scrubber validity. An Invalid scrubber that may
/// still have memsets in flight (a failed submit, [`invalidate`], a wait's timeout; an RC already means GSP-RM tore the
/// channel down) gets no wait here, so the client free that follows makes GSP-RM preempt a channel that may be busy, as
/// it does a busy user channel at a process kill. Its frames are the sweep's to zero either way (a pending item is
/// never skipped), and an Invalid scrubber is already a stop signal of the hardware run.
pub(crate) fn drain(g: &mut Ga10xGpu, deadline_ns: u64) -> u64 {
    let pci = g.pci;
    let s = &mut g.scrub;
    if s.pb_cpu.is_null() {
        return 0;
    }
    let last = s.ring.last_payload;
    if s.state == ScrubState::Ready && !s.ring.completed(last) {
        let start = ga10x_gsp::now_ns();
        let us = deadline_ns.saturating_sub(start) / 1000;
        let refused_or_done =
            ga10x_gsp::poll_sleep(us, || poll(s, pci).is_none_or(|_| s.ring.completed(last)));
        let ns = ga10x_gsp::now_ns().saturating_sub(start);
        if refused_or_done && s.ring.completed(last) {
            ga10x_gsp::note(
                pci,
                b"R620 scrubber: teardown waited for the pending memsets (submitted, completed, ns)\0",
                last,
                s.ring.last_done,
                ns,
                0,
            );
        } else {
            ga10x_gsp::error(
                pci,
                b"R620 scrubber: teardown wait ended with memsets pending, their frames are left to the teardown sweep (submitted, completed, ns)\0",
                last,
                s.ring.last_done,
                ns,
                0,
            );
        }
    }
    progress(s, pci)
}

/// Whether the core's memory objects may use the scrubber of `gpu_id` at all: `r620_scrub_ce=2` and an R620 layer.
fn client_layer(gpu_id: u32) -> Option<&'static mut Ga10xGpu> {
    if mode() < 2 {
        return None;
    }
    crate::gsp_client::r620_get(gpu_id)
}

/// `OsMemory::vidmem_scrubber` of the R620 GPU (`KernelOs`, the RM API node's lock held): Off unless `r620_scrub_ce=2`
/// and the scrubber was built (Ready: Valid; Invalid after a failure), so with 0 or 1, and on every other GPU, the
/// memory objects keep Stage 1's zero on allocation.
pub(crate) fn scrubber(gpu_id: u32) -> ScrubberState {
    match client_layer(gpu_id).map(|g| g.scrub.state) {
        Some(ScrubState::Ready) => ScrubberState::Valid,
        Some(ScrubState::Invalid) => ScrubberState::Invalid,
        Some(ScrubState::Off) | None => ScrubberState::Off,
    }
}

/// `OsMemory::vidmem_scrub_submit` (`_scrubMemory` with ASYNC | PIPELINED, mem_scrub.c:1047-1093): a memset to 0 of
/// the client video memory `[base, base + size)`, not waited for. Only a Ready scrubber takes one (INVALID_STATE
/// otherwise, as PMA refuses while its scrubber is invalid, phys_mem_allocator.c:777-788); the range inside the client
/// heap (`gsp_client::client_heap_range_ok`: the kernel-side area and GSP-RM's memory are never a target), else
/// INVALID_ARGUMENT. Neither refusal sends anything or changes the scrubber; the caller invalidates it if it should
/// (`memory::zero_grant` and the scrub-on-free path do on every failure). The size is not capped at one copy-engine
/// block: a grant's zero submits runs of at most `scrub_channel::ITEM_MAX_BYTES`, but a free is one item of the whole
/// contiguous allocation, as stock frees it (`pmaFreePages(pageArray, 1, allocSize)`, video_mem.c:394-398, and
/// `_scrubCombinePages` keeps that one page whole, mem_scrub.c:1096-1132); [`submit`] splits its memset into blocks of
/// one payload, as `ceutilsMemset_IMPL` does (ce_utils.c:717-770).
/// The range's granules are marked touched (`Ga10xMem::mark_client`): a client owns them next, the session's end
/// sweeps them. A failed submit leaves the scrubber Invalid and says whether the copy engine may still write the range.
/// `kind` (the grant's PTE kind) is only noted, once per session when it is neither GENERIC_MEMORY nor PITCH: the copy
/// engine writes physically with DISABLE_PLC whatever the kind, as stock's scrubber (unknown H6).
pub(crate) fn client_submit(
    gpu_id: u32,
    base: u64,
    size: u64,
    kind: u8,
) -> Result<u64, ScrubFailure> {
    let Some(g) = client_layer(gpu_id) else {
        return Err(ScrubFailure::unsent(if mode() < 2 {
            status::NOT_SUPPORTED
        } else {
            status::INVALID_STATE
        }));
    };
    if g.scrub.state != ScrubState::Ready {
        return Err(ScrubFailure::unsent(status::INVALID_STATE));
    }
    let heap = (g.mem.info.heap_base, g.mem.client_last);
    if !client::client_heap_range_ok(heap.0, heap.1, base, size) {
        return Err(ScrubFailure::unsent(status::INVALID_ARGUMENT));
    }
    g.mem.mark_client(base, size);
    let start = ga10x_gsp::now_ns();
    match submit(g, base, size) {
        Ok(id) => {
            let s = &mut g.scrub;
            if !s.timed_done && s.timed == 0 && size >= TIMED_BYTES {
                (s.timed, s.timed_bytes, s.timed_start) = (id, size, start);
            }
            if kind != client::PTE_KIND_GENERIC_MEMORY
                && kind != client::PTE_KIND_PITCH
                && !s.kind_noted
            {
                s.kind_noted = true;
                // a compressible kind would carry comptag state a physical memset does not clear (unknown H6)
                ga10x_gsp::note(
                    g.pci,
                    b"R620 scrubber: client memset of a kind other than GENERIC_MEMORY or PITCH (base, size, kind, payload)\0",
                    base,
                    size,
                    u64::from(kind),
                    id,
                );
            }
            Ok(id)
        }
        Err(u) => {
            ga10x_gsp::error(
                g.pci,
                b"R620 scrubber: client memset not submitted, Invalid (base, size, errno, copy engine may still write)\0",
                base,
                size,
                errno_note(Some(u.errno)),
                u64::from(u.may_write),
            );
            Err(ScrubFailure {
                status: status_of(u.errno),
                may_write: u.may_write,
            })
        }
    }
}

/// `OsMemory::vidmem_scrub_progress`: the payload last completed (0 without a built scrubber). A timed memset (H13
/// note) that completed without a wait for it (a scrub-on-free item, S12) is dropped, so the next one is timed.
pub(crate) fn client_progress(gpu_id: u32) -> u64 {
    match client_layer(gpu_id) {
        Some(g) if !g.scrub.pb_cpu.is_null() => {
            let done = progress(&mut g.scrub, g.pci);
            let s = &mut g.scrub;
            if s.timed != 0 && s.ring.completed(s.timed) {
                s.timed = 0;
            }
            done
        }
        _ => 0,
    }
}

/// `OsMemory::vidmem_scrub_wait` (`_waitForPayload`, mem_scrub.c:908-962): `Ok(progress)` once payload `id` completed.
/// A Ready scrubber is polled for up to 4 s ([`wait`]; TIMEOUT leaves it Invalid). An Invalid one is read once and not
/// polled (no 4 s stall per caller once it failed): INVALID_STATE unless `id` already completed. An id never
/// submitted is INVALID_ARGUMENT (a wait for it could only time out).
pub(crate) fn client_wait(gpu_id: u32, id: u64) -> Result<u64, NvStatus> {
    let Some(g) = client_layer(gpu_id) else {
        return Err(if mode() < 2 {
            status::NOT_SUPPORTED
        } else {
            status::INVALID_STATE
        });
    };
    if g.scrub.pb_cpu.is_null() {
        return Err(status::INVALID_STATE);
    }
    if id > g.scrub.ring.last_payload {
        return Err(status::INVALID_ARGUMENT);
    }
    if g.scrub.state == ScrubState::Ready {
        let (start, before) = (ga10x_gsp::now_ns(), g.scrub.ring.last_done);
        wait(g, id).map_err(status_of)?;
        let s = &mut g.scrub;
        if !s.queue_wait_noted && id.saturating_sub(before) > 1 {
            s.queue_wait_noted = true;
            // how long a wait across queued memsets takes (unknown H13; plan S12's fill-to-OOM check)
            ga10x_gsp::note(
                g.pci,
                b"R620 scrubber: first client wait across queued memsets (payload, completed before, ns, submitted)\0",
                id,
                before,
                ga10x_gsp::now_ns().saturating_sub(start),
                s.ring.last_payload,
            );
        }
        // noted only for a wait for that memset itself: a scrub-on-free item (S12) is not waited for when it is
        // submitted, so a later wait that covers it says nothing about its own time; the next one is timed instead
        if s.timed != 0 && s.ring.completed(s.timed) {
            if id == s.timed {
                ga10x_gsp::note(
                    g.pci,
                    b"R620 scrubber: first client memset of 64 MiB or more (bytes, ns from submit to its wait's return, payload)\0",
                    s.timed_bytes,
                    ga10x_gsp::now_ns().saturating_sub(s.timed_start),
                    s.timed,
                    0,
                );
                s.timed_done = true;
            }
            s.timed = 0;
        }
        return Ok(s.ring.last_done);
    }
    // a memset that completed before the scrubber failed is done
    let done = progress(&mut g.scrub, g.pci);
    if g.scrub.ring.completed(id) {
        Ok(done)
    } else {
        Err(status::INVALID_STATE)
    }
}

/// `OsMemory::vidmem_scrub_invalidate`: a Ready scrubber becomes Invalid for the rest of the session (PMA's
/// `scrubberValid` = PMA_SCRUBBER_INVALID after a failed submit, phys_mem_allocator.c:1537).
pub(crate) fn invalidate(gpu_id: u32) {
    let Some(g) = client_layer(gpu_id) else {
        return;
    };
    if g.scrub.state != ScrubState::Ready {
        return;
    }
    g.scrub.state = ScrubState::Invalid;
    ga10x_gsp::error(
        g.pci,
        b"R620 scrubber: invalidated by the memory objects, Stage 1 zero on allocation stays the scrub (submitted, completed)\0",
        g.scrub.ring.last_payload,
        g.scrub.ring.last_done,
        0,
        0,
    );
}

/// A failed build (or self-test): the scrubber is Invalid for the session, the failure is logged, and what GSP-RM can no
/// longer reach goes ([`release`]). Stage 1's zero on allocation stays the scrub.
#[inline(never)]
fn fail(g: &mut Ga10xGpu, f: Fail) {
    g.scrub.state = ScrubState::Invalid;
    let b = g.scrub.build;
    ga10x_gsp::error(
        g.pci,
        b"R620 scrubber: Invalid, Stage 1 zero on allocation stays the scrub (step, RM status, errno, client | channel << 1)\0",
        f.step as u64,
        u64::from(f.status),
        errno_note(Some(f.errno)),
        u64::from(b.client) | u64::from(b.channel) << 1,
    );
    release(g);
}

/// What a failed build releases (`scrub_channel::release`; stock frees its client on any failure, ce_utils.c:
/// 399-413), in this order:
/// - the client, when GSP-RM may have it. Nothing below it goes before GSP-RM confirmed that free; otherwise the
///   scrubber is held and everything stays for the session, as the golden context's `golden_held`;
/// - when GSP-RM had the client, a downgrade TLB invalidate of every PDB (`gsp_client::r620_flush_tlb`), so no GPU TLB
///   still translates the scrubber's mappings when its pages and tables go back (the layer's free rule,
///   `r620_tlb_stale`). A failed invalidate holds everything too;
/// - the channel buffer, notifier, method buffer, USERD and the VA space's tables. USERD goes with these, not with the
///   instance block: GSP-RM no longer reaches it once it confirmed the client free;
/// - the ChID, TSG id, instance block and the self-test page, only if GSP-RM never had the channel, so a late RC or
///   copy-engine write never reaches something reused.
#[inline(never)]
fn release(g: &mut Ga10xGpu) {
    let b = g.scrub.build;
    let mut freed = false;
    if b.client {
        let r = g.rm_free(handle::CLIENT, 0, handle::CLIENT);
        freed = r == Ok(0);
        ga10x_gsp::note(
            g.pci,
            b"R620 scrubber: client free (status, errno)\0",
            u64::from(r.unwrap_or(0)),
            errno_note(r.err()),
            0,
            0,
        );
    }
    let rel = b.release(freed);
    if !rel.buffers {
        g.scrub.held = true;
        ga10x_gsp::error(
            g.pci,
            b"R620 scrubber: client free not confirmed, its memory is kept for the session (ChID, TSG id)\0",
            u64::from(g.scrub.chid),
            u64::from(g.scrub.tsg),
            0,
            0,
        );
        return;
    }
    // GSP-RM holds no scrubber client from here on
    g.scrub.build = Build::default();
    if b.client && crate::gsp_client::r620_flush_tlb(g.gpu_id, PteUpdate::Downgrade) != Some(true) {
        g.scrub.held = true;
        ga10x_gsp::error(
            g.pci,
            b"R620 scrubber: TLB invalidate after the client free failed, its memory is kept for the session (ChID, TSG id)\0",
            u64::from(g.scrub.chid),
            u64::from(g.scrub.tsg),
            0,
            0,
        );
        return;
    }
    objs::release_kernel_vas(g, handle::CLIENT, handle::VASPACE);
    let s = &mut g.scrub;
    s.vas_root = 0;
    if s.pb_token != 0 {
        // pages GSP-RM's TLBs may still reach stay (KernelOs::free_pages' rule)
        if !crate::gsp_client::r620_tlb_stale(g.gpu_id) {
            unsafe { nv_rs_rmapi_os_free_pages(s.pb_token) };
        }
        s.pb_token = 0;
        s.pb_cpu = ptr::null_mut();
    }
    g.sys.free(s.notifier, 0x1000);
    g.sys.free(s.mthd, s.mthd_size);
    s.notifier = 0;
    s.mthd = 0;
    g.mem.free(s.userd, 0x1000);
    s.userd = 0;
    if !rel.channel_ids {
        ga10x_gsp::note(
            g.pci,
            b"R620 scrubber: ChID, TSG id, instance block, self-test page stay reserved (ChID, TSG id, instance)\0",
            u64::from(s.chid),
            u64::from(s.tsg),
            s.inst,
            0,
        );
        return;
    }
    // ChID 0 and TSG id 0 are GSP-RM's, never ours
    if s.chid != 0 {
        g.objs.chid_set(s.chid as usize, false);
    }
    g.objs.tsg_id_set(s.tsg, false);
    g.mem.free(s.inst, 0x1000);
    g.mem.free(s.test_page, sc::SELF_TEST_BYTES);
    s.chid = 0;
    s.tsg = 0;
    s.inst = 0;
    s.test_page = 0;
}

/// The session ends, after [`drain`] and the teardown sweep (scrub plan S13(a); the R620 stop in `gsp_bringup`, on the
/// runtime worker with the GPU's register lock held, the layer already unpublished, before its kernel-side objects go
/// and before GSP-RM's unload): the scrubber's client is freed, as stock destroys its scrubber. `scrubberDestruct` waits
/// for the pending work (mem_scrub.c:273-293), then `objDelete(pCeUtils)` (:312) -> `ceutilsDestruct_IMPL` waits for
/// the last payload (ce_utils.c:431-432) and frees the client with its channel and everything under it
/// (`pRmApi->Free(hClient, hClient)`, ce_utils.c:487-488). Stock does that in the pre-scheduling-disable callback of
/// `gpuStateUnload` (kernel_fifo_gm107.c:258-259 -> mem_mgr.c:590 -> mem_mgr_scrub_gp100.c:117), before
/// `gpuStateDestroy` unloads GSP-RM (gpu.c:4298-4302). Here the waits are [`drain`]'s, and `free` sends `FREE`
/// (`client`, no parent, `client`) from the worker within its own time limit, returning GSP-RM's status or the
/// transport's errno.
///
/// Deviation (scrub S13 review): one FREE of the client instead of stock's per-object FREEs. Stock's free is CPU-RM's
/// (`rmapiGetInterface(RMAPI_GPU_LOCK_INTERNAL)`, ce_utils.c:427), not `rpcRmApiFree_GSP`, which is only the Free of
/// `GPU_GET_PHYSICAL_RMAPI` (rpc_common.c:78). As CPU-RM's resource server destroys the client's tree, on a GSP client
/// each destructor sends its own `NV_RM_RPC_FREE` (rpc.h:290-304): the channel (kernel_channel.c:1303), the memory
/// objects (mem.c:171, 552), the VA space (vaspace_api.c:527), the subdevice (subdevice.c:252), the device
/// (device.c:280; any other RPC-freed resource through `serverFreeResourceRpcUnderLock`, alloc_free.c:1003), and last,
/// with no device left, FREE(hClient, NV01_NULL_OBJECT, hClient) (device.c:322). Only that last message is sent here;
/// GSP-RM's resource server frees the subtree with the client, as it does for the layer's other client frees
/// (`gsp_route`, S10's `release`).
///
/// Scrub plan unknown H15 (does GSP-RM need this free before its unload?): the plan's S13(a) left the client to GSP-RM's
/// unload; stock frees it, so it is freed here and the answer is noted for the hardware run. A refusal or a transport
/// error is only noted (fail-safe): GSP-RM's unload follows and ends the client either way, which was the plan's course,
/// and the system memory GSP-RM was given stays until that unload is confirmed ([`end`]). Without a client GSP-RM may
/// hold (never built, as with `r620_scrub_ce=0`; or a failed build whose free GSP-RM confirmed) nothing is sent. The
/// scrubber is Off afterwards in every case.
pub(crate) fn teardown(g: &mut Ga10xGpu, free: impl FnOnce(u32) -> Result<u32, i32>) {
    let before = g.scrub.state;
    g.scrub.state = ScrubState::Off;
    let b = g.scrub.build;
    if !b.teardown_free() {
        return;
    }
    let start = ga10x_gsp::now_ns();
    let r = free(handle::CLIENT);
    let ns = ga10x_gsp::now_ns().saturating_sub(start);
    g.scrub.build = b.teardown_freed(r);
    let (status, errno) = (u64::from(r.unwrap_or(0)), errno_note(r.err()));
    if r == Ok(0) {
        ga10x_gsp::note(
            g.pci,
            b"R620 scrubber: teardown client free (status, errno, ns, state before)\0",
            status,
            errno,
            ns,
            before as u64,
        );
    } else {
        ga10x_gsp::error(
            g.pci,
            b"R620 scrubber: teardown client free not confirmed, GSP-RM's unload ends it (status, errno, ns, state before)\0",
            status,
            errno,
            ns,
            before as u64,
        );
    }
}

/// The R620 layer goes, after GSP-RM's unload (`ga10x::end_r620`): the channel buffer's pages are freed when GSP-RM
/// confirmed the stop (the copy engine can no longer read them), else kept, as the layer's other system memory. The
/// rest goes with the layer (the kernel-side area, the system memory pool, the object tables).
pub(crate) fn end(g: &mut Ga10xGpu, gsp_stopped: bool) {
    let s = &mut g.scrub;
    if s.pb_token != 0 {
        if gsp_stopped {
            unsafe { nv_rs_rmapi_os_free_pages(s.pb_token) };
        } else {
            ga10x_gsp::error(
                g.pci,
                b"R620 scrubber: GSP-RM not confirmed stopped, its channel buffer is kept\0",
                0,
                0,
                0,
                0,
            );
        }
        s.pb_token = 0;
        s.pb_cpu = ptr::null_mut();
    }
    s.state = ScrubState::Off;
}

/// GSP-RM reported an RC (`RC_TRIGGERED` of the PF): whether it names the scrubber's channel
/// (`RcTriggered::names`, by ChID or by instance block). If it does, the scrubber is Invalid from here on and the RC
/// is logged; the caller hands it to no client channel. Stock finds the scrubber's channel as one of its kernel
/// channels (`_kgspRpcRCTriggered`, kernel_gsp.c:847-866), writes that channel's own error notifier
/// (`krcErrorSetNotifier`) and notifies the subdevices (`krcErrorNotifyClients_KERNEL`, kernel_rc_notification.c:
/// 533-560); its scrubber then fails on its next wait's timeout. Deviation (fail-safe): this scrubber goes Invalid at
/// once, so no later free waits on a channel GSP-RM tore down, and its own notifier is not written (nothing reads it).
pub(crate) fn rc_triggered(g: &mut Ga10xGpu, rc: &RcTriggered) -> bool {
    let s = &mut g.scrub;
    if !rc.names(s.chid, s.inst) {
        return false;
    }
    let (before, chid) = (s.state, s.chid);
    s.state = ScrubState::Invalid;
    ga10x_gsp::error(
        g.pci,
        b"R620 scrubber channel RC: scrubber invalid (ChID, exception, engine, state before)\0",
        u64::from(chid),
        u64::from(rc.except_type),
        u64::from(rc.engine),
        before as u64,
    );
    true
}
