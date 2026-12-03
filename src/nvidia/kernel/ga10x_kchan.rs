//! A copy-engine channel the R620 kernel side builds for itself (managed plan S2 step A,
//! `nvdriver-work/notes/managed-plan.json`): the shared constructor [`build`] and its failure policy [`release`]. The
//! VRAM scrubber (`ga10x_scrub`, scrub plan S10) is its first user, with `scrub_channel::SPEC`; the UVM channel of plan
//! S2 step B (`ga10x_uvmch`) is the second, with `uvm_channel::SPEC` (its client from `gsp_objects::kernel_client`,
//! UVM_OWNED, the `GP100_UVM_SW` object, cached channel pages, USERD in system memory when the host can reach it, and
//! stock UVM's copy-engine choice).
//!
//! The sequence is the scrubber's, factored without a change on the wire or in the notes (the scrubber's RPCs, their
//! order, handles and bytes are pinned in `scrub_channel_tests::scrub_build_wire_is_pinned_byte_for_byte`; runs
//! 039-041 had GSP-RM accept them on the RTX 4090). It is stock's `ceutilsConstruct_IMPL` (ce_utils.c:248-404):
//! the copy engine; the channel's ids and memory; the client, device, subdevice, the VA space and its server PDEs;
//! the mappings; the channel (`_memUtilsAllocateChannel`, mem_utils_gm107.c:1086-1234); the spec's object under the
//! channel, if any (stock UVM's `GP100_UVM_SW`, nv_gpu_ops.c:6279-6290); the copy object (`_memUtilsAllocCe_GM107`,
//! :924-961); GPFIFO_SCHEDULE (mem_utils.c:1984-2031); the work-submit token (:2065-2069). The objects and their
//! parameters are `nv_rs_core::gpu::kchan`. Everything here runs under the RM API node's lock, on a requester's thread:
//! the RPCs and the register work go through the runtime worker (`gsp_bringup::r620_rpc`, `r620_mem_op`), which refuses
//! them on itself.
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{fence, Ordering};

use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp::{self, EINVAL, ENOMEM};
use crate::ga10x_objects as objs;
use nv_rs_core::gpu::ce_utils;
use nv_rs_core::gpu::gsp_client::{Aperture, PteUpdate};
use nv_rs_core::gpu::gsp_objects as objabi;
use nv_rs_core::gpu::kchan::{self, Build, ChannelMemory, PageRuns, Rpc, Spec, Step};

unsafe extern "C" {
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
pub(crate) const ST_INSUFFICIENT_RESOURCES: u32 = 0x1a;
/// `NV_ERR_NO_FREE_FIFOS`: no kernel ChID or TSG id left.
const ST_NO_FREE_FIFOS: u32 = 0x4f;

/// One kernel copy-engine channel of an R620 GPU (in `Ga10xGpu`, e.g. `ScrubCe::ch`). Valid all-zero (nothing
/// allocated, nothing in GSP-RM).
pub(crate) struct KernelCeChannel {
    /// Whether GSP-RM may hold the channel's client and channel (`kchan::Build`).
    pub build: Build,
    /// A failed build whose client free GSP-RM did not confirm: everything below the client stays for the session
    /// (the golden context's `golden_held` pattern; the session's end frees it).
    pub held: bool,
    /// The copy engine (`COPY(ce)`) and its runlist.
    pub ce: u32,
    pub runlist: u32,
    /// The channel's ChID (0: none; ChID 0 is GSP-RM's) and instance block in the kernel-side video memory (0: none):
    /// marked from their choice until GSP-RM confirmed the client's free, and only if GSP-RM never had the channel;
    /// an `RC_TRIGGERED` names the channel by them.
    pub chid: u32,
    pub inst: u64,
    /// The internal channel group's TSG id (0: none).
    pub tsg: u32,
    /// The work-submit token (RUNLIST_ID | ChID) written to the notifier.
    pub token: u32,
    /// The VA space's root (its tables are the kernel side's).
    pub vas_root: u64,
    /// USERD: kernel-side video memory, or (`userd_sysmem`) the DMA address of the channel buffer's page
    /// `Geometry::userd_page`.
    pub userd: u64,
    /// USERD is in system memory. The instance asks for it before [`build`] (only a spec with a `userd_page` can have
    /// it); the build falls back to kernel-side video memory when the page's DMA address is out of the host's reach
    /// (`kchan::userd_sysmem_reachable`) or GSP-RM refuses the channel with it, and clears it then.
    pub userd_sysmem: bool,
    /// The internal group's method buffer and the notifier (the layer's cached system memory, `SysPool`).
    pub mthd: u64,
    pub mthd_size: u64,
    pub notifier: u64,
    /// The channel buffer: the spec's uncached pages (OS token), its kernel mapping, the bytes the CPU may write in it
    /// (`Geometry::channel_size`), and whether the uncached conversion took. That answer is only noted: the GPU maps
    /// the buffer SYS_COH either way, as stock does ([`map`]).
    pub pb_token: u64,
    pub pb_cpu: *mut u32,
    pub pb_bytes: u32,
    pub pb_uc: bool,
}

impl KernelCeChannel {
    /// A word of the channel buffer (offset `off` below `pb_bytes`, 4-byte aligned) through its kernel mapping.
    /// `EINVAL` for any other offset or no mapping, so an encoder offset error stops a submit at once instead of
    /// surfacing as a wait timeout.
    pub(crate) fn pb_write(&self, off: u32, v: u32) -> Result<(), i32> {
        if self.pb_cpu.is_null() || off >= self.pb_bytes || off % 4 != 0 {
            return Err(EINVAL);
        }
        // inside the channel buffer's pages mapped in `alloc_memory`, which stay until `release` / the user's end
        unsafe { ptr::write_volatile(self.pb_cpu.add((off / 4) as usize), v) };
        Ok(())
    }

    /// A word of the channel buffer, as [`Self::pb_write`] addresses it (0 for any other offset).
    pub(crate) fn pb_read(&self, off: u32) -> u32 {
        if self.pb_cpu.is_null() || off >= self.pb_bytes || off % 4 != 0 {
            return 0;
        }
        unsafe { ptr::read_volatile(self.pb_cpu.add((off / 4) as usize)) }
    }

    /// The channel buffer's mapping is gone (its pages freed or kept by the caller): no word is reachable any more.
    pub(crate) fn pb_forget(&mut self) {
        self.pb_token = 0;
        self.pb_cpu = ptr::null_mut();
        self.pb_bytes = 0;
    }
}

/// The klog notes of one instance (each a NUL-terminated format with four values, `ga10x_gsp::note`), so every
/// instance keeps its own names: the scrubber's are exactly the ones it wrote before the constructor was shared.
pub(crate) struct KchanNotes {
    /// Every copy engine of the device info table (engine type, runlist, PBDMA, GRCE).
    pub copy_engine: &'static [u8],
    /// The choice (CE, runlist, PBDMA, engine type).
    pub chosen: &'static [u8],
    /// Each RPC (step, object or command, status, errno).
    pub rpc: &'static [u8],
    /// The mapping (first DMA address, runs, PTE aperture, uncached).
    pub mapped: &'static [u8],
    /// The end of the build (ChID, TSG id, token, VA space root).
    pub built: &'static [u8],
    /// USERD's placement when the instance asked for system memory (in system memory, address, reason: 0 placed,
    /// 1 the page is out of the host's reach, 2 GSP-RM refused the channel with it). Never written for a spec
    /// without a `userd_page`.
    pub userd: &'static [u8],
    /// [`release`]: the client free (status, errno); an error: not confirmed (ChID, TSG id); an error: the TLB
    /// invalidate after it failed (ChID, TSG id); the ids kept reserved (ChID, TSG id, instance).
    pub client_free: &'static [u8],
    pub free_unconfirmed: &'static [u8],
    pub tlb_failed: &'static [u8],
    pub ids_kept: &'static [u8],
}

/// How one instance uses the shared constructor.
pub(crate) struct KchanConfig {
    /// Its objects, parameters and channel geometry (`kchan::Spec`).
    pub spec: Spec,
    /// Where its channel lives in the GPU's state.
    pub slot: fn(&mut Ga10xGpu) -> &mut KernelCeChannel,
    /// Its copy-engine choice: the CE (`COPY(n)`'s n) to use, once GSP-RM's device info table is in `Ga10xGpu::engines`
    /// (the picker may ask GSP-RM more, as the UVM channel's asks the CEs' caps). An error fails the build at
    /// `Step::CopyEngine` (the scrubber's: INSUFFICIENT_RESOURCES when no CE qualifies, ce_utils.c:85-88).
    pub pick_ce: fn(&mut Ga10xGpu) -> Result<u32, Fail>,
    pub notes: KchanNotes,
}

/// A failed build step: its RM status or errno.
#[derive(Clone, Copy)]
pub(crate) struct Fail {
    pub step: Step,
    pub status: u32,
    pub errno: i32,
}

impl Fail {
    pub(crate) const fn errno(step: Step, errno: i32) -> Self {
        Self {
            step,
            status: 0,
            errno,
        }
    }

    pub(crate) const fn status(step: Step, status: u32) -> Self {
        Self {
            step,
            status,
            errno: 0,
        }
    }
}

/// An errno for a note: its magnitude (the layer's errnos are negative: `ga10x_gsp::EIO`, -5, is noted as 5); 0 for
/// none.
pub(crate) fn errno_note(e: Option<i32>) -> u64 {
    e.map_or(0, |e| u64::from(e.unsigned_abs()))
}

fn ch<'a>(g: &'a mut Ga10xGpu, cfg: &KchanConfig) -> &'a mut KernelCeChannel {
    (cfg.slot)(g)
}

/// Builds the channel as `ceutilsConstruct_IMPL` does (ce_utils.c:248-404; `kchan` has the objects and their
/// parameters): the copy engine, the channel's ids and memory, then the RPCs in stock's order with the mappings before
/// the channel, and the work-submit token. Every step's outcome is noted (scrub plan unknowns H9-H11, H16, H17). On an
/// error the caller releases what may go ([`release`]).
#[inline(never)]
pub(crate) fn build(g: &mut Ga10xGpu, cfg: &KchanConfig) -> Result<(), Fail> {
    let spec = &cfg.spec;
    choose_ce(g, cfg)?;
    take_ids(g, cfg)?;
    alloc_memory(g, cfg)?;
    let mut pb = crate::ga10x_mem::params(objabi::channel_620::SIZE)
        .map_err(|e| Fail::errno(Step::Client, e))?;
    // the RPCs `Rpc::order` gives the spec (step A review: the kernel loop and the tests' order are the same list)
    for rpc in Rpc::order(spec) {
        match rpc {
            // the VA space's directories, then the channel buffer and the notifier mapped before the channel
            Rpc::ServerPdes => {
                server_pdes(g, cfg)?;
                map(g, cfg)?;
            }
            Rpc::Channel => channel(g, cfg, pb.get())?,
            _ => {
                let p = &mut pb.get()[..rpc.params_len()];
                let encoded = match rpc {
                    Rpc::Client => kchan::client_params(p, spec),
                    Rpc::Device => kchan::device_params(p, spec),
                    Rpc::Subdevice => kchan::subdevice_params(p),
                    Rpc::VaSpace => kchan::vaspace_params(p),
                    // no parameters (nv_gpu_ops.c:6285-6286: NULL, 0)
                    Rpc::Extra => Ok(()),
                    Rpc::Copy => kchan::copy_params(p, ch(g, cfg).ce),
                    Rpc::Schedule => {
                        nv_rs_core::gpu::ga10x_gsp::copy(p, &ce_utils::GPFIFO_SCHEDULE_PARAMS);
                        Ok(())
                    }
                    Rpc::ServerPdes | Rpc::Channel => Ok(()),
                };
                encoded.map_err(|_| Fail::errno(rpc.step(), EINVAL))?;
                send(g, cfg, rpc, p)?;
            }
        }
    }
    token(g, cfg)?;
    let pci = g.pci;
    let s = ch(g, cfg);
    ga10x_gsp::note(
        pci,
        cfg.notes.built,
        u64::from(s.chid),
        u64::from(s.tsg),
        u64::from(s.token),
        s.vas_root,
    );
    Ok(())
}

/// The channel's `GSP_RM_ALLOC` (`_memUtilsAllocateChannel` / stock UVM's `channelAllocate`; `kchan::channel_params`).
/// When GSP-RM refuses it with USERD in system memory, USERD moves to kernel-side video memory and the alloc is sent
/// once more (managed plan S2: "if GSP-RM refuses sysmem USERD, fall back to kernel-area VRAM USERD"): a refused alloc
/// leaves no channel in GSP-RM, so the same handle is free again. Not stock, which fails the channel
/// (nv_gpu_ops.c:6208-6211); the scrubber's USERD is always video memory, so it never takes the second send.
#[inline(never)]
fn channel(g: &mut Ga10xGpu, cfg: &KchanConfig, pb: &mut [u8]) -> Result<(), Fail> {
    let mut rq = crate::ga10x_mem::params(objabi::channel_620::REQUEST_MIN)
        .map_err(|e| Fail::errno(Step::Channel, e))?;
    loop {
        let s = ch(g, cfg);
        let m = ChannelMemory {
            chid: s.chid,
            tsg: s.tsg,
            inst: s.inst,
            userd: s.userd,
            mthd: s.mthd,
            mthd_size: s.mthd_size,
            notifier: s.notifier,
            process_id: unsafe { nv_rs_os_tgid() },
            userd_sysmem: s.userd_sysmem,
        };
        let ce = s.ce;
        let p = &mut pb[..Rpc::Channel.params_len()];
        let request = &mut rq.get()[..objabi::channel_620::REQUEST_MIN];
        kchan::channel_params(p, request, ce, &m, &cfg.spec)
            .map_err(|_| Fail::errno(Step::Channel, EINVAL))?;
        match send(g, cfg, Rpc::Channel, p) {
            Err(f) if f.status != 0 && ch(g, cfg).userd_sysmem => userd_to_video(g, cfg, 2)?,
            r => return r,
        }
    }
}

/// USERD moves to a kernel-side video memory page, zeroed (`_memUtilsAllocateUserD`'s placement,
/// mem_utils_gm107.c:1017-1084; stock UVM's default `gpput_loc` VID, uvm_channel.c:3393-3398), noted with `reason`
/// (`KchanNotes::userd`).
fn userd_to_video(g: &mut Ga10xGpu, cfg: &KchanConfig, reason: u64) -> Result<(), Fail> {
    let page = g
        .mem
        .alloc(0x1000, 0x1000)
        .ok_or(Fail::errno(Step::KernelMemory, ENOMEM))?;
    let pci = g.pci;
    let s = ch(g, cfg);
    s.userd = page;
    s.userd_sysmem = false;
    ga10x_gsp::note(pci, cfg.notes.userd, 0, page, reason, 0);
    Ok(())
}

/// The copy engine the instance's picker chooses (`KchanConfig::pick_ce`; the scrubber's is `ceutilsGetFirstCe_IMPL`,
/// ce_utils.c:49-88, called at :365, `ce_utils::select_scrub_ce`) from GSP-RM's device info table (`r620_devinfo`,
/// without the GR buffer info). Every copy engine of the table is noted with its runlist and PBDMA (unknown H10), then
/// the choice.
#[inline(never)]
fn choose_ce(g: &mut Ga10xGpu, cfg: &KchanConfig) -> Result<(), Fail> {
    g.r620_devinfo()
        .map_err(|e| Fail::errno(Step::CopyEngine, e))?;
    let engines = &g.engines[..g.num_engines];
    for e in engines
        .iter()
        .filter(|e| objabi::is_copy_engine(e.rm_engine_type))
    {
        ga10x_gsp::note(
            g.pci,
            cfg.notes.copy_engine,
            u64::from(e.rm_engine_type),
            u64::from(e.runlist),
            u64::from(e.pbdma[0]),
            u64::from(objabi::ce_is_grce(engines, e.rm_engine_type)),
        );
    }
    let ce = (cfg.pick_ce)(g)?;
    let t = ce_utils::copy_engine_type(ce);
    let e = g.engines[..g.num_engines]
        .iter()
        .find(|e| e.rm_engine_type == t)
        .copied()
        .ok_or(Fail::status(Step::CopyEngine, ST_INSUFFICIENT_RESOURCES))?;
    ga10x_gsp::note(
        g.pci,
        cfg.notes.chosen,
        u64::from(ce),
        u64::from(e.runlist),
        u64::from(e.pbdma[0]),
        u64::from(t),
    );
    let s = ch(g, cfg);
    s.ce = ce;
    s.runlist = e.runlist;
    Ok(())
}

/// A kernel ChID (`gsp_objects::kernel_chid`, below the clients' first; another than the golden context's or another
/// kernel channel's, which mark their own) and a TSG id for the internal channel group, marked in use at once: stock
/// allocates the ChID before the channel (`kchannelAllocHwID_HAL`, kernel_channel.c:884-900).
fn take_ids(g: &mut Ga10xGpu, cfg: &KchanConfig) -> Result<(), Fail> {
    let chid = objabi::kernel_chid(|c| g.objs.chid_used(c as usize))
        .ok_or(Fail::status(Step::Ids, ST_NO_FREE_FIFOS))?;
    g.objs.chid_set(chid as usize, true);
    ch(g, cfg).chid = chid;
    let tsg = g
        .objs
        .free_tsg_id()
        .ok_or(Fail::status(Step::Ids, ST_NO_FREE_FIFOS))?;
    g.objs.tsg_id_set(tsg, true);
    ch(g, cfg).tsg = tsg;
    Ok(())
}

/// The channel's memory: instance block and USERD in the kernel-side video memory, zeroed (stock's reserved heap,
/// `_memUtilsAllocateUserD`, mem_utils_gm107.c:1017-1084); the internal group's method buffer (size from
/// `CE_GET_FAULT_METHOD_BUFFER_SIZE` on the internal subdevice, `kceGetFaultMethodBufferSize_IMPL`, kernel_ce.c:
/// 843-863) and the notifier (PCI CACHED, mem_utils_gm107.c:154-155, 238) in the layer's cached system memory; the
/// channel buffer in OS pages of the spec's cache type (CeUtils' PCI UNCACHED, mem_utils_gm107.c:141-147; stock UVM's
/// PCI CACHED, nv_gpu_ops.c:5085-5090), mapped for the CPU. The pages come zeroed, so the semaphores in them start
/// at 0. With `KernelCeChannel::userd_sysmem` asked for (a spec with a `userd_page` only), USERD is that page of the
/// channel buffer when its DMA address is in the host's reach (`kchan::userd_sysmem_reachable`), else a kernel-side
/// video memory page.
#[inline(never)]
fn alloc_memory(g: &mut Ga10xGpu, cfg: &KchanConfig) -> Result<(), Fail> {
    let kernel = |g: &mut Ga10xGpu| {
        g.mem
            .alloc(0x1000, 0x1000)
            .ok_or(Fail::errno(Step::KernelMemory, ENOMEM))
    };
    ch(g, cfg).inst = kernel(g)?;
    let geo = &cfg.spec.geometry;
    if geo.userd_page.is_none() {
        ch(g, cfg).userd_sysmem = false;
    }
    if !ch(g, cfg).userd_sysmem {
        ch(g, cfg).userd = kernel(g)?;
    }
    if !g.sys.is_open() {
        g.sys
            .open(g.pci)
            .map_err(|e| Fail::errno(Step::MethodBuffer, e))?;
    }
    let mut size = [0u8; 4];
    let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
    match g.rm_control(ic, is, kchan::FAULT_METHOD_BUFFER_SIZE_CMD, &mut size) {
        Ok(0) => {}
        Ok(st) => return Err(Fail::status(Step::MethodBuffer, st)),
        Err(e) => return Err(Fail::errno(Step::MethodBuffer, e)),
    }
    let size = u64::from(u32::from_le_bytes(size));
    if size == 0 {
        return Err(Fail::errno(Step::MethodBuffer, EINVAL));
    }
    let mthd = g
        .sys
        .alloc(size)
        .map_err(|e| Fail::errno(Step::MethodBuffer, e))?;
    let s = ch(g, cfg);
    s.mthd = mthd;
    s.mthd_size = size;
    let notifier = g
        .sys
        .alloc(0x1000)
        .map_err(|e| Fail::errno(Step::Notifier, e))?;
    ch(g, cfg).notifier = notifier;
    let pages = u64::from(geo.channel_pages);
    let mut token = 0u64;
    let st =
        unsafe { nv_rs_rmapi_os_alloc_pages(pages, 0x1000, false, geo.channel_cache, &mut token) };
    if st != 0 {
        return Err(Fail::status(Step::ChannelBuffer, st));
    }
    let s = ch(g, cfg);
    s.pb_token = token;
    let st = unsafe { nv_rs_rmapi_os_kernel_map(token, pages << 12) };
    if st != 0 {
        return Err(Fail::status(Step::ChannelBuffer, st));
    }
    let cpu = unsafe { nv_rs_rmapi_os_kernel_addr(token) };
    if cpu.is_null() {
        return Err(Fail::errno(Step::ChannelBuffer, ENOMEM));
    }
    s.pb_cpu = cpu.cast();
    // never past the pages mapped above, whatever the spec says (step A review; each spec also asserts
    // `Geometry::fits` at compile time)
    s.pb_bytes = u32::try_from(pages << 12)
        .unwrap_or(u32::MAX)
        .min(geo.channel_size);
    let mut uc = false;
    let st = unsafe { nv_rs_rmapi_os_pages_uc(token, &mut uc) };
    if st != 0 {
        return Err(Fail::status(Step::ChannelBuffer, st));
    }
    s.pb_uc = uc;
    if let (true, Some(page)) = (s.userd_sysmem, geo.userd_page) {
        let mut dma = 0u64;
        let st = unsafe { nv_rs_rmapi_os_page_dma(g.gpu_id, token, u64::from(page), &mut dma) };
        if st != 0 {
            return Err(Fail::status(Step::ChannelBuffer, st));
        }
        if kchan::userd_sysmem_reachable(dma) {
            ch(g, cfg).userd = dma;
            ga10x_gsp::note(g.pci, cfg.notes.userd, 1, dma, 0, 0);
        } else {
            // stock's reason for GPPut in video memory before Hopper (uvm_channel.c:3381-3390)
            ga10x_gsp::note(g.pci, cfg.notes.userd, 1, dma, 1, 0);
            userd_to_video(g, cfg, 1)?;
        }
    }
    Ok(())
}

/// One RPC of the build (`Rpc::header_of` with the instance's spec), sent through the layer, with GSP-RM's answer noted
/// and recorded in `build`.
#[inline(never)]
fn send(g: &mut Ga10xGpu, cfg: &KchanConfig, rpc: Rpc, p: &mut [u8]) -> Result<(), Fail> {
    let (client, a, b, class) = rpc.header_of(&cfg.spec, ce_utils::AMPERE_DMA_COPY_B);
    ch(g, cfg).build.sending(rpc);
    let answer = if rpc.control() {
        g.rm_control(client, a, b, p)
    } else {
        g.rm_alloc(client, a, b, class, p)
    };
    let go = ch(g, cfg).build.answered(rpc, answer);
    ga10x_gsp::note(
        g.pci,
        cfg.notes.rpc,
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
/// channel buffer and the notifier get page tables below them. Its note's first value is `Rpc::ServerPdes as u64`, as
/// the scrubber always noted it.
fn server_pdes(g: &mut Ga10xGpu, cfg: &KchanConfig) -> Result<(), Fail> {
    let h = cfg.spec.handles;
    ch(g, cfg).build.sending(Rpc::ServerPdes);
    let r = objs::vas_kernel_side(g, h.client, h.vaspace);
    let answer = r.map(|(st, _)| st);
    let go = ch(g, cfg).build.answered(Rpc::ServerPdes, answer);
    let root = r.map_or(0, |(_, root)| root);
    ga10x_gsp::note(
        g.pci,
        cfg.notes.rpc,
        Rpc::ServerPdes as u64,
        u64::from(kchan::SERVER_PDES_CMD),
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
    ch(g, cfg).vas_root = root;
    objs::vas_mark_walk(g, h.client, h.vaspace);
    Ok(())
}

/// The channel buffer at `Geometry::pb_va` and the notifier at `Geometry::notifier_va`, 4 KiB PTEs in the channel's
/// space, then the TLB invalidate: as `pRmApi->Map` maps them (mem_utils_gm107.c:723-746). Both are SYS_COH + VOL.
/// Stock maps both with OS46 `CACHE_SNOOP_ENABLE` (`cacheSnoopFlag`, mem_utils_gm107.c:452-455, 730, 743), because
/// `PDB_PROP_CL_IS_CHIPSET_IO_COHERENT` is set by default and only Tegra clears it (chipset.c:54-59). The memdesc's
/// cpuCacheSnoop stays `MEMDESC_CACHE_SNOOP_DEFER_TO_MAP` (g_mem_desc_nvoc.h:639), so `dmaAllocMapping_GM107` takes
/// the snoop from the map flag (virt_mem_allocator_gm107.c:428-438). On a platform that is not fully coherent it then
/// picks SYS_COH (:1216-1228), with VOL from the memory's GPU-uncached attribute (:1323-1324,
/// `dmaIsDefaultGpuUncached_GM107` :270-293). This holds whether or not the channel buffer's uncached conversion took.
/// The PTE aperture and `pb_uc` are noted (unknown H11).
#[inline(never)]
fn map(g: &mut Ga10xGpu, cfg: &KchanConfig) -> Result<(), Fail> {
    let err = |e: i32| Fail::errno(Step::Map, e);
    let geo = &cfg.spec.geometry;
    let s = ch(g, cfg);
    let (root, token, uc, notifier) = (s.vas_root, s.pb_token, s.pb_uc, s.notifier);
    let aperture = Aperture::SysCoh;
    let mut runs = PageRuns::new(geo.pb_va);
    let (mut first, mut count) = (0u64, 0u64);
    for i in 0..u64::from(geo.channel_pages) {
        let mut dma = 0u64;
        let st = unsafe { nv_rs_rmapi_os_page_dma(g.gpu_id, token, i, &mut dma) };
        if st != 0 {
            return Err(Fail::status(Step::Map, st));
        }
        if i == 0 {
            first = dma;
        }
        if let Some((va, pa, bytes)) = runs.push(dma) {
            g.mem
                .map4k_range(root, va, pa, bytes, aperture)
                .map_err(err)?;
            count += 1;
        }
    }
    if let Some((va, pa, bytes)) = runs.finish() {
        g.mem
            .map4k_range(root, va, pa, bytes, aperture)
            .map_err(err)?;
        count += 1;
    }
    let notifier = (notifier, u64::from(geo.notifier_size));
    g.mem
        .map4k_range(
            root,
            geo.notifier_va,
            notifier.0,
            notifier.1,
            Aperture::SysCoh,
        )
        .map_err(err)?;
    g.mem.tlb_invalidate(0).map_err(err)?;
    ga10x_gsp::note(
        g.pci,
        cfg.notes.mapped,
        first,
        count,
        aperture.pte_field(),
        u64::from(uc),
    );
    Ok(())
}

/// The work-submit token (RUNLIST_ID | ChID) into the notifier's work-submit slot, time first and the status last, as
/// `kchannelNotifyWorkSubmitToken` writes it (`kchan::work_submit_token`); then the spec's channel-buffer word, if
/// any (CeUtils' host semaphore 0, mem_utils.c:2073-2076; the page is zeroed already).
fn token(g: &mut Ga10xGpu, cfg: &KchanConfig) -> Result<(), Fail> {
    let (runlist, chid, notifier) = {
        let s = ch(g, cfg);
        (s.runlist, s.chid, s.notifier)
    };
    let (token, at, rec) = kchan::work_submit_token(runlist, chid, objs::ptimer(g));
    let addr = notifier + at;
    let err = |e: i32| Fail::errno(Step::Token, e);
    g.sys.write(addr, &rec[..14]).map_err(err)?;
    fence(Ordering::Release);
    g.sys.write(addr + 14, &rec[14..]).map_err(err)?;
    let s = ch(g, cfg);
    s.token = token;
    if let Some(word) = cfg.spec.geometry.zero_word {
        s.pb_write(word, 0).map_err(err)?;
    }
    Ok(())
}

/// What a failed build releases (`kchan::release`; stock frees its client on any failure, ce_utils.c:
/// 399-413), in this order:
/// - the client, when GSP-RM may have it. Nothing below it goes before GSP-RM confirmed that free; otherwise the
///   channel is held and everything stays for the session, as the golden context's `golden_held`;
/// - when GSP-RM had the client, a downgrade TLB invalidate of every PDB (`gsp_client::r620_flush_tlb`), so no GPU TLB
///   still translates the channel's mappings when its pages and tables go back (the layer's free rule,
///   `r620_tlb_stale`). A failed invalidate holds everything too;
/// - the channel buffer, notifier, method buffer, USERD and the VA space's tables. USERD goes with these, not with the
///   instance block: GSP-RM no longer reaches it once it confirmed the client free;
/// - the ChID, TSG id and instance block, only if GSP-RM never had the channel, so a late RC or copy-engine write never
///   reaches something reused.
///
/// Returns whether the ChID, TSG id and instance block went; the caller frees what it reserved beside them (the
/// scrubber's self-test page) in that case only.
#[inline(never)]
pub(crate) fn release(g: &mut Ga10xGpu, cfg: &KchanConfig) -> bool {
    release_with(g, cfg, false, None)
}

/// What an idle channel's destroy releases (`kchan::release_idle`): as [`release`], and once GSP-RM confirmed the
/// client's free, the ChID, TSG id and instance block too (stock frees a channel's ChID with it, kernel_channel.c:1353).
/// The caller has seen every push it gave the channel complete and no RC name it. Returns whether the ids went.
///
/// `drain` runs once GSP-RM confirmed the free and before the ids go: GSP-RM sent every event about the channel (an
/// RC_TRIGGERED naming it) before its answer to that free, and the runtime worker queued them as they came, so `drain`
/// (the deferred event work's delivery, run now) hands them on while the ids still name this channel. Stock handles
/// every event GSP-RM queued before an RPC's reply while it polls for that reply (`_kgspRpcRecvPoll` ->
/// `_kgspRpcDrainOneEvent`, kernel_gsp.c:2062-2093, 3914), so an RC of a channel is handled before the channel's free
/// returns and its ChID goes with it (kernel_channel.c:1353). The caller holds the RM API node's lock. Only the UVM
/// channel's destroy releases idle (managed plan S2 step B review); the scrubber's release is unchanged.
#[inline(never)]
pub(crate) fn release_idle(g: &mut Ga10xGpu, cfg: &KchanConfig, drain: fn()) -> bool {
    release_with(g, cfg, true, Some(drain))
}

fn release_with(g: &mut Ga10xGpu, cfg: &KchanConfig, idle: bool, drain: Option<fn()>) -> bool {
    let client = cfg.spec.handles.client;
    let b = ch(g, cfg).build;
    let mut freed = false;
    if b.client {
        let r = g.rm_free(client, 0, client);
        freed = r == Ok(0);
        ga10x_gsp::note(
            g.pci,
            cfg.notes.client_free,
            u64::from(r.unwrap_or(0)),
            errno_note(r.err()),
            0,
            0,
        );
    }
    let rel = if idle {
        b.release_idle(freed)
    } else {
        b.release(freed)
    };
    if !rel.buffers {
        let pci = g.pci;
        let s = ch(g, cfg);
        s.held = true;
        ga10x_gsp::error(
            pci,
            cfg.notes.free_unconfirmed,
            u64::from(s.chid),
            u64::from(s.tsg),
            0,
            0,
        );
        return false;
    }
    // GSP-RM holds no client of this channel from here on
    ch(g, cfg).build = Build::default();
    if b.client && crate::gsp_client::r620_flush_tlb(g.gpu_id, PteUpdate::Downgrade) != Some(true) {
        let pci = g.pci;
        let s = ch(g, cfg);
        s.held = true;
        ga10x_gsp::error(
            pci,
            cfg.notes.tlb_failed,
            u64::from(s.chid),
            u64::from(s.tsg),
            0,
            0,
        );
        return false;
    }
    let h = cfg.spec.handles;
    objs::release_kernel_vas(g, h.client, h.vaspace);
    let s = ch(g, cfg);
    s.vas_root = 0;
    let (pb_token, notifier, mthd, mthd_size, userd, userd_sysmem) = (
        s.pb_token,
        s.notifier,
        s.mthd,
        s.mthd_size,
        s.userd,
        s.userd_sysmem,
    );
    if pb_token != 0 {
        // pages GSP-RM's TLBs may still reach stay (KernelOs::free_pages' rule)
        if !crate::gsp_client::r620_tlb_stale(g.gpu_id) {
            unsafe { nv_rs_rmapi_os_free_pages(pb_token) };
        }
        ch(g, cfg).pb_forget();
    }
    g.sys.free(notifier, 0x1000);
    g.sys.free(mthd, mthd_size);
    let s = ch(g, cfg);
    s.notifier = 0;
    s.mthd = 0;
    // a system-memory USERD is a page of the channel buffer, which went above
    if !userd_sysmem {
        g.mem.free(userd, 0x1000);
    }
    let pci = g.pci;
    let s = ch(g, cfg);
    s.userd = 0;
    s.userd_sysmem = false;
    if !rel.channel_ids {
        ga10x_gsp::note(
            pci,
            cfg.notes.ids_kept,
            u64::from(s.chid),
            u64::from(s.tsg),
            s.inst,
            0,
        );
        return false;
    }
    // what GSP-RM queued about the channel before it confirmed the free, delivered while the ids still name it
    if let Some(drain) = drain {
        drain();
    }
    let s = ch(g, cfg);
    let (chid, tsg, inst) = (s.chid, s.tsg, s.inst);
    // ChID 0 and TSG id 0 are GSP-RM's, never ours
    if chid != 0 {
        g.objs.chid_set(chid as usize, false);
    }
    g.objs.tsg_id_set(tsg, false);
    g.mem.free(inst, 0x1000);
    let s = ch(g, cfg);
    s.chid = 0;
    s.tsg = 0;
    s.inst = 0;
    true
}
