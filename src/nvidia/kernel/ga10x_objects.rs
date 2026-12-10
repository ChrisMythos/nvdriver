//! GA10x kernel-side RM objects: what NVIDIA's kernel side does itself for channel groups, context shares,
//! channels, GR objects and VA spaces on a GPU run by GSP-RM (open-gpu-kernel-modules 580.178.04:
//! `kernel_channel_group_api.c`, `kernel_channel_group_gv100.c`, `kernel_ctxshare.c`, `kernel_channel.c`,
//! `kernel_graphics_object.c`, `kernel_graphics_context.c`, `vaspace_api.c`, `subdevice_ctrl_timer_kernel.c`), checked
//! call by call against NVIDIA's open 580.178.04 modules running the same CUDA programs on an RTX 3090. GSP-RM gets
//! the objects; the kernel side gives them their memory (instance blocks, method buffers, GR context buffers, page
//! directories) and answers the controls that are its own.
//!
//! All entry points run under the RM API node's lock.
use core::ffi::c_void;

use crate::dma::LinuxDma;
use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp::{self, DmaBuf, EINVAL, ENOMEM, ENOSPC};
use nv_rs_core::gpu::ga10x_gsp as fw;
use nv_rs_core::gpu::gsp_client::Aperture;
use nv_rs_core::gpu::gsp_objects::{self as objabi, buffer_id, CtxBuffer, PromoteEntry};
use nv_rs_core::gpu::gsp_rpc::{MemDescParams, ADDR_FBMEM, ADDR_SYSMEM};

unsafe extern "C" {
    fn nv_rs_rmapi_os_kernel_write(token: u64, offset: u64, bytes: *const u8, length: usize)
        -> u32;
    fn nv_rs_rmapi_os_get_pages(token: u64) -> u32;
    fn nv_rs_rmapi_os_free_pages(token: u64);
    fn nv_rs_os_capable_admin() -> bool;
    fn nv_rs_os_tgid() -> u32;
    fn nv_rs_os_cpu_clock(which: u32) -> u64;
    fn nv_rs_ga10x_route_trace() -> bool;
}

/// Whether the GSP-RM routing trace is on (`gsp_route_trace`, runtime-switchable): the layer's success notes on the
/// object paths are trace lines; failures are always noted.
fn route_trace() -> bool {
    unsafe { nv_rs_ga10x_route_trace() }
}

const MAX_TSG: usize = 128;
const MAX_CHAN: usize = 512;
const MAX_SHARE: usize = 256;
const MAX_VAS: usize = 64;
const MAX_OBJ: usize = 1024;
const CHIDS: usize = 2048;
/// A client's channel gets a ChID from here on; the ones below are the kernel side's own channels
/// (`gsp_objects::kernel_chid`).
const CHID_MIN: usize = objabi::KERNEL_CHID_LIMIT as usize;
/// TSG ids the R620 session hands out (`kfifoChidMgrAllocChannelGroupHwID`, from `GSP_RESERVED_TSGS`); one per
/// channel group table entry is enough.
const TSG_IDS: usize = 256;

/// GR context buffers a channel group gets at its first GR object (PROMOTE_CTX MAIN, PM, PATCH).
/// Ampere/Ada default `[0x19_6000, 0x1_1b00, 0x5000]`; scaled cleanly for Hopper/Blackwell.
const CTX_SIZE: [u64; 3] = [0x19_6000, 0x1_1b00, 0x5000];

/// Returns the GPFIFO channel class for the active GSP-RM architecture family.
#[allow(dead_code)]
pub(crate) const fn channel_class_for_family(
    family: nv_rs_core::gpu::chip_arch::ArchFamily,
) -> u32 {
    use nv_rs_core::gpu::chip_arch::ArchFamily;
    match family {
        ArchFamily::Turing => 0xc46f,
        ArchFamily::Ampere | ArchFamily::Ada => 0xc56f,
        ArchFamily::Hopper => 0xc86f,
        ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin => 0xc96f,
        _ => 0xc56f,
    }
}

/// Returns `(main, pm, patch)` GR context buffer sizes for a GSP-RM architecture family.
#[allow(dead_code)]
pub(crate) const fn ctx_sizes_for_family(
    family: nv_rs_core::gpu::chip_arch::ArchFamily,
) -> [u64; 3] {
    use nv_rs_core::gpu::chip_arch::ArchFamily;
    match family {
        ArchFamily::Turing => [0x18_0000, 0x1_0000, 0x5000],
        ArchFamily::Ampere | ArchFamily::Ada => CTX_SIZE,
        ArchFamily::Hopper => [0x24_0000, 0x2_0000, 0x8000],
        ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin => {
            [0x28_0000, 0x2_0000, 0x8000]
        }
        _ => CTX_SIZE,
    }
}

const ST_NO_MEMORY: u32 = 0x51;
const ST_INSUFFICIENT_RESOURCES: u32 = 0x1a;
const ST_INVALID_ARGUMENT: u32 = 0x1f;
const ST_INVALID_STATE: u32 = 0x40;
const ST_NOT_SUPPORTED: u32 = 0x56;
const ST_NO_FREE_FIFOS: u32 = 0x4f;
const ST_OBJECT_NOT_FOUND: u32 = 0x57;

#[derive(Clone, Copy)]
struct Tsg {
    client: u32,
    handle: u32,
    engine: u32,
    vas: u32,
    mthd_size: u32,
    mthd: [u64; 2],
    ctx_promoted: bool,
    ctx: [u64; 3],
    /// Sizes of `ctx` (MAIN, PM, PATCH; 0 = not allocated).
    ctx_size: [u64; 3],
    /// The 64 subcontext ids in use.
    subctx: u64,
    /// The R620 session's TSG id (0: the GA10x layer, which lets GSP-RM 580 choose).
    grp_id: u32,
}

#[derive(Clone, Copy)]
struct Chan {
    client: u32,
    handle: u32,
    /// Actual RM parent: TSG handle (`0xa06c`) or Device handle (`0x80`) for standalone channels.
    parent: u32,
    /// Client TSG handle (`0` for standalone Device-parented channels).
    tsg: u32,
    /// `NV2080_ENGINE_TYPE` for standalone channels (or copied from TSG).
    engine: u32,
    /// Client VA-space key (`0x90f1` handle, or Device handle when `hVASpace == 0`).
    vas: u32,
    chid: u32,
    inst: u64,
    /// Own fault method buffer (sysmem DMA addr + size) for standalone Device-parented channels.
    own_mthd: u64,
    own_mthd_size: u32,
    /// Own internal TSG hardware ID for standalone Device-parented R620 channels (`0` when TSG-parented).
    own_tsg_id: u32,
    /// Falcon engine context buffer (NVDEC/NVENC/NVJPG/OFA) allocated and promoted for this channel.
    flcn_ctx_pa: u64,
    flcn_ctx_va: u64,
    flcn_ctx_size: u64,
    /// The error notifier's system-memory allocation (nvdriver's OS token), 0 = none.
    err: u64,
    /// Physical address of the error notifier when backed by VRAM (`err_vram == true`).
    err_pa: u64,
    err_vram: bool,
    /// The client's memory objects GSP-RM has the addresses of: USERD (`hUserdMemory[0]`), the error notifier
    /// (`hObjectError`) and, on the R620 session, the ECC error notifier (`hObjectEccError`); 0 = none. The channel
    /// goes before any of them (`channel_using_memory`), as stock makes the channel a dependant of its error and ECC
    /// contexts (`refAddDependant`, kernel_channel.c:565-600).
    userd_mem: u32,
    err_mem: u32,
    ecc_mem: u32,
    /// R620: the system-memory allocations (nvdriver's OS tokens) of USERD, the error notifier and the ECC notifier, on
    /// each of which the channel holds a use of its own (`nv_rs_rmapi_os_get_pages`) from its creation until GSP-RM
    /// confirmed its free: the pages and their DMA mapping outlive the memory objects whatever order the frees come
    /// in, and stay for good when GSP-RM never let the channel go. 0 = none.
    pins: [u64; 3],
    /// R620: CPU-RM's channel id, as the allocation returned it (`NVA06F_CTRL_CMD_GET_CONTEXT_ID`).
    cid: u32,
    /// R620: the length of the error notifier's memory object (0: none), and the `NvNotification` slot of it the
    /// work-submit token goes to (`notifyIndex[NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN]`, 1 until
    /// `NVC36F_CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX` moves it; kernel_channel.c:525-528).
    err_size: u64,
    notif_index: u32,
    /// `NVOS04_FLAGS_GROUP_CHANNEL_RUNQUEUE` of the channel (R620: its method buffer and GRCE partner).
    runqueue: u8,
    /// R620: the client's `hContextShare` (0: none, the group's legacy context share; kernel_channel.c:687-737), for the
    /// subcontext UVM's fault handler keys the channel by ([`channel_instance_620`]).
    share: u32,
}

/// An R620 engine object (GR / copy / media) under a channel: what `NV906F_CTRL_CMD_GET_CLASS_ENGINEID` reports.
#[derive(Clone, Copy)]
struct EngObj {
    client: u32,
    handle: u32,
    channel: u32,
    class: u32,
    /// `NV2080_ENGINE_TYPE` the object runs on.
    engine: u32,
}

#[derive(Clone, Copy)]
struct Share {
    client: u32,
    handle: u32,
    tsg: u32,
    id: u32,
    vas: u32,
}

/// Synthetic GSP-RM `0x90f1` handle base for kernel-managed Device-default VA spaces (`hVASpace == 0`).
const DEV_DEFAULT_VAS_BASE: u32 = 0x5c00_e000;

/// A kernel-managed VA space: its directories are the [`crate::ga10x_mem::SERVER_PDE_TABLES`] block at `root`
/// (`Ga10xMem::vas_server_pdes`). `walk`: tables were added below them (`map4k_range`), so its release walks the
/// tree ([`free_tree`]); otherwise the block goes without a read. For a Device's default VA space (`hVASpace == 0`),
/// `handle` is the Device handle and `gsp_handle` is the synthetic `0x90f1` handle allocated in GSP-RM.
#[derive(Clone, Copy)]
struct Vas {
    client: u32,
    handle: u32,
    gsp_handle: u32,
    root: u64,
    walk: bool,
    space_id: u64,
}

/// An empty VA-space slot.
const VAS_FREE: Vas = Vas {
    client: 0,
    handle: 0,
    gsp_handle: 0,
    root: 0,
    walk: false,
    space_id: 0,
};

/// The kernel-side object tables of one GA10x GPU. Valid all-zero.
pub(crate) struct Objects {
    tsg: [Tsg; MAX_TSG],
    chan: [Chan; MAX_CHAN],
    share: [Share; MAX_SHARE],
    vas: [Vas; MAX_VAS],
    chids: [u64; CHIDS / 64],
    obj: [EngObj; MAX_OBJ],
    tsg_ids: [u64; TSG_IDS / 64],
    /// Cached `NV2080_CTRL_CMD_GPU_GET_CONSTRUCTED_FALCON_INFO` (`0x2080_01b0`) entries:
    /// NVOC `engDesc` and `ctxBufferSize` for media engines (NVDEC/NVENC/NVJPG/OFA).
    flcn_loaded: bool,
    flcn_count: usize,
    flcn_desc: [u32; objabi::MAX_CONSTRUCTED_FALCONS],
    flcn_ctx_size: [u32; objabi::MAX_CONSTRUCTED_FALCONS],
}

impl Objects {
    fn tsg(&mut self, client: u32, handle: u32) -> Option<usize> {
        self.tsg
            .iter()
            .position(|t| t.handle != 0 && t.client == client && t.handle == handle)
    }

    fn chan(&mut self, client: u32, handle: u32) -> Option<usize> {
        self.chan
            .iter()
            .position(|c| c.handle != 0 && c.client == client && c.handle == handle)
    }

    pub(crate) fn chid_used(&self, i: usize) -> bool {
        self.chids[i / 64] >> (i % 64) & 1 != 0
    }

    pub(crate) fn chid_set(&mut self, i: usize, on: bool) {
        if on {
            self.chids[i / 64] |= 1 << (i % 64);
        } else {
            self.chids[i / 64] &= !(1 << (i % 64));
        }
    }

    fn free_chid(&self, from: usize) -> Option<usize> {
        (from..CHIDS).find(|&i| !self.chid_used(i))
    }

    fn tsg_id_used(&self, i: u32) -> bool {
        let i = i as usize;
        i < TSG_IDS && self.tsg_ids[i / 64] >> (i % 64) & 1 != 0
    }

    pub(crate) fn tsg_id_set(&mut self, i: u32, on: bool) {
        let i = i as usize;
        if i == 0 || i >= TSG_IDS {
            return;
        }
        if on {
            self.tsg_ids[i / 64] |= 1 << (i % 64);
        } else {
            self.tsg_ids[i / 64] &= !(1 << (i % 64));
        }
    }

    /// The lowest free TSG id from `GSP_RESERVED_TSGS` (TSG 0 is GSP-RM's).
    pub(crate) fn free_tsg_id(&self) -> Option<u32> {
        objabi::first_free_id(
            |i| self.tsg_id_used(i),
            objabi::GSP_RESERVED_TSGS,
            TSG_IDS as u32,
        )
    }

    fn eng_obj(&self, client: u32, handle: u32) -> Option<usize> {
        self.obj
            .iter()
            .position(|o| o.handle != 0 && o.client == client && o.handle == handle)
    }
}

// ---- system memory for GPU objects (method buffers, the FECS event buffer) ----

const POOL_CHUNK: u64 = 0x20_0000;
const POOL_CHUNKS: usize = 16;
const POOL_PAGES: usize = (POOL_CHUNK >> 12) as usize;

/// Coherent system memory handed to GSP-RM for objects: 2 MiB chunks (one DMA context, allocated as needed), 4 KiB
/// pages, first fit. Valid all-zero.
pub(crate) struct SysPool {
    pci: *mut c_void,
    dma: LinuxDma,
    open: bool,
    chunks: [DmaBuf; POOL_CHUNKS],
    map: [[u64; POOL_PAGES / 64]; POOL_CHUNKS],
}

static ZERO_PAGE: [u8; 4096] = [0; 4096];

impl SysPool {
    #[inline(never)]
    pub fn open(&mut self, pci: *mut c_void) -> Result<(), i32> {
        self.pci = pci;
        let dma = match unsafe { LinuxDma::from_owned_pci(pci, 47) } {
            Ok(d) => Ok(d),
            Err(e) if e.0 == ga10x_gsp::EBUSY => unsafe { LinuxDma::from_owned_pci(pci, 32) },
            Err(e) => Err(e),
        };
        self.dma = dma.map_err(|e| e.0)?;
        self.open = true;
        Ok(())
    }

    pub fn is_open(&self) -> bool {
        self.open
    }

    fn used(&self, c: usize, i: usize) -> bool {
        self.map[c][i / 64] >> (i % 64) & 1 != 0
    }

    fn mark(&mut self, c: usize, start: usize, n: usize, on: bool) {
        for i in start..start + n {
            if on {
                self.map[c][i / 64] |= 1 << (i % 64);
            } else {
                self.map[c][i / 64] &= !(1 << (i % 64));
            }
        }
    }

    /// `bytes` (up to 2 MiB) of zeroed system memory; its device address.
    #[inline(never)]
    pub fn alloc(&mut self, bytes: u64) -> Result<u64, i32> {
        if !self.open || bytes == 0 || bytes > POOL_CHUNK {
            return Err(EINVAL);
        }
        let n = (fw::align_up(bytes, 0x1000) >> 12) as usize;
        for c in 0..POOL_CHUNKS {
            if !self.chunks[c].live {
                self.chunks[c].alloc_into(&mut self.dma, POOL_CHUNK)?;
            }
            let mut i = 0usize;
            while i + n <= POOL_PAGES {
                match (i..i + n).find(|&k| self.used(c, k)) {
                    Some(k) => i = k + 1,
                    None => {
                        self.mark(c, i, n, true);
                        for p in i..i + n {
                            self.chunks[c].write(&mut self.dma, (p as u64) << 12, &ZERO_PAGE)?;
                        }
                        return Ok(self.chunks[c].addr() + ((i as u64) << 12));
                    }
                }
            }
        }
        Err(ENOMEM)
    }
    #[inline(never)]
    pub fn free(&mut self, addr: u64, bytes: u64) {
        if addr == 0 || bytes == 0 {
            return;
        }
        let n = (fw::align_up(bytes, 0x1000) >> 12) as usize;
        for c in 0..POOL_CHUNKS {
            let (live, base) = (self.chunks[c].live, self.chunks[c].addr());
            if live && addr >= base && addr + bytes <= base + POOL_CHUNK {
                let start = ((addr - base) >> 12) as usize;
                self.mark(c, start, n, false);
                return;
            }
        }
        ga10x_gsp::error(
            self.pci,
            b"system memory free outside the pool (address, bytes)\0",
            addr,
            bytes,
            0,
            0,
        );
    }
    /// The live chunk holding `bytes` at device address `addr`, and the offset there.
    fn chunk_of(&self, addr: u64, bytes: u64) -> Option<(usize, u64)> {
        let end = addr.checked_add(bytes)?;
        (0..POOL_CHUNKS).find_map(|c| {
            let (live, base) = (self.chunks[c].live, self.chunks[c].addr());
            (live && addr >= base && end <= base + POOL_CHUNK).then_some((c, addr - base))
        })
    }

    /// The CPU writes `src` at device address `addr` of an allocation (the VRAM scrubber's notifier record).
    #[inline(never)]
    pub fn write(&mut self, addr: u64, src: &[u8]) -> Result<(), i32> {
        let (c, off) = self.chunk_of(addr, src.len() as u64).ok_or(EINVAL)?;
        self.chunks[c].write(&mut self.dma, off, src)
    }

    /// The CPU reads the word at device address `addr` of an allocation (the scrubber's work-submit token, as
    /// `channelFillGpFifo` reads it from its notifier, channel_utils.c:566-567); 0 outside the pool.
    #[inline(never)]
    pub fn rd32(&self, addr: u64) -> u32 {
        match self.chunk_of(addr, 4) {
            Some((c, off)) => self.chunks[c].rd32(&self.dma, off),
            None => 0,
        }
    }

    #[inline(never)]
    pub fn close(&mut self) {
        if !self.open {
            return;
        }
        let (chunks, dma) = (&mut self.chunks, &mut self.dma);
        for c in chunks.iter_mut() {
            c.free(dma);
        }
        if self.dma.close_in_place().is_ok() {
            self.open = false;
        }
    }
}

// ---- VA spaces ----

/// `FERMI_VASPACE_A` the kernel side manages: page directories down to GSP-RM's reserved range, then
/// `NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES` on the object. `(RM status, root)`.
#[inline(never)]
pub(crate) fn vas_kernel_side(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
) -> Result<(u32, u64), i32> {
    let slot = g
        .objs
        .vas
        .iter()
        .position(|v| v.handle == 0)
        .ok_or(ENOSPC)?;
    let mut p = crate::ga10x_mem::params(0xb8)?;
    let mut pd = [0u64; 4];
    g.mem.vas_server_pdes(&mut p.get()[..0xb8], &mut pd)?;
    let st = match g.rm_control(client, object, 0x90f1_0106, &mut p.get()[..0xb8]) {
        Ok(st) => st,
        Err(e) => {
            free_server_pde_tables(g, pd[0]);
            return Err(e);
        }
    };
    if st != 0 {
        free_server_pde_tables(g, pd[0]);
        return Ok((st, 0));
    }
    g.objs.vas[slot] = Vas {
        client,
        handle: object,
        gsp_handle: object,
        root: pd[0],
        walk: false,
        space_id: 0,
    };
    Ok((0, pd[0]))
}

/// Returns the PD3 root of a kernel-managed VA space `(client, handle)` (either an explicit `0x90f1`
/// handle or a Device handle for the Device-default VA space), or `None` if externally owned / unknown.
pub(crate) fn vas_root(g: &Ga10xGpu, client: u32, handle: u32) -> Option<u64> {
    if handle == 0 {
        return None;
    }
    g.objs
        .vas
        .iter()
        .find(|v| v.handle == handle && v.client == client && v.root != 0)
        .map(|v| v.root)
}

/// Records a duplicated kernel-managed `0x90f1` VA space sharing the source's PD3 `root` (reference-counted
/// in [`vas_release`] so the page tables stay alive until the last handle referencing `root` is freed).
#[inline(never)]
pub(crate) fn vas_dup(
    g: &mut Ga10xGpu,
    src_client: u32,
    src_handle: u32,
    dst_client: u32,
    dst_handle: u32,
) {
    let Some((root, walk, space_id)) = g
        .objs
        .vas
        .iter()
        .find(|v| v.client == src_client && v.handle == src_handle && v.root != 0)
        .map(|v| (v.root, v.walk, v.space_id))
    else {
        return;
    };
    if g.objs
        .vas
        .iter()
        .any(|v| v.client == dst_client && v.handle == dst_handle)
    {
        return;
    }
    if let Some(slot) = g.objs.vas.iter().position(|v| v.handle == 0 && v.root == 0) {
        g.objs.vas[slot] = Vas {
            client: dst_client,
            handle: dst_handle,
            gsp_handle: dst_handle,
            root,
            walk,
            space_id,
        };
    }
}

/// Ensures `(client, device)` has a kernel-managed Device-default `0x90f1` VA space registered in GSP-RM
/// (used when a standalone Device-parented channel or `MAP_MEMORY_DMA` passes `hVASpace == 0`).
/// Devices sharing `space_id != 0` (`hClientShare`) duplicate the GSP-RM `0x90f1` handle and share one PD3 root.
/// Returns `(rm_status, gsp_vas_handle)`.
#[inline(never)]
pub(crate) fn ensure_device_vas_kernel_side(
    g: &mut Ga10xGpu,
    client: u32,
    device: u32,
    space_id: u64,
) -> Result<(u32, u32), i32> {
    if let Some(v) = g
        .objs
        .vas
        .iter_mut()
        .find(|v| v.client == client && v.handle == device && v.root != 0)
    {
        if v.space_id == 0 && space_id != 0 {
            v.space_id = space_id;
        }
        return Ok((0, v.gsp_handle));
    }
    let slot = g
        .objs
        .vas
        .iter()
        .position(|v| v.handle == 0 && v.root == 0)
        .ok_or(ENOSPC)?;
    let gsp_handle = DEV_DEFAULT_VAS_BASE | ((slot as u32) + 1);
    if space_id != 0 {
        if let Some((src_client, src_gsp_handle, existing_root, existing_walk)) = g
            .objs
            .vas
            .iter()
            .find(|v| v.handle != 0 && v.root != 0 && v.space_id == space_id)
            .map(|v| (v.client, v.gsp_handle, v.root, v.walk))
        {
            let st = g.rm_dup_object(client, device, gsp_handle, src_client, src_gsp_handle, 0)?;
            if st != 0 {
                return Ok((st, 0));
            }
            g.objs.vas[slot] = Vas {
                client,
                handle: device,
                gsp_handle,
                root: existing_root,
                walk: existing_walk,
                space_id,
            };
            return Ok((0, gsp_handle));
        }
    }
    let mut pb = crate::ga10x_mem::params(0x38)?;
    let va = &mut pb.get()[..0x38];
    fw::zero(va);
    if g.r620 {
        // Match `golden_620` and `ga10x_kchan` (`vaspace_api.c:145`): keep kernel-managed
        // VA spaces heap-managed rather than PMA-managed on GSP-RM 620.
        let _ = fw::wr32(va, 4, GOLD_VAS_FLAGS_620);
    }
    let st = g.rm_alloc(client, device, gsp_handle, 0x90f1, va)?;
    if st != 0 {
        return Ok((st, 0));
    }
    match vas_kernel_side(g, client, gsp_handle) {
        Ok((0, _root)) => {
            if let Some(v) = g
                .objs
                .vas
                .iter_mut()
                .find(|v| v.client == client && v.handle == gsp_handle)
            {
                v.handle = device;
                v.gsp_handle = gsp_handle;
                v.space_id = space_id;
            }
            Ok((0, gsp_handle))
        }
        Ok((st, _)) => {
            let _ = g.rm_free(client, device, gsp_handle);
            Ok((st, 0))
        }
        Err(e) => {
            let _ = g.rm_free(client, device, gsp_handle);
            Err(e)
        }
    }
}

/// A kernel-side VA space (`vas_kernel_side`: the golden context's, the VRAM scrubber's, media/DMA mappings)
/// is about to get mappings (`map4k_range` adds tables below its directories): its release (and any sibling
/// `Vas` sharing its PD3 root) walks the tree from now on.
pub(crate) fn vas_mark_walk(g: &mut Ga10xGpu, client: u32, object: u32) {
    let root = g
        .objs
        .vas
        .iter()
        .find(|v| v.handle == object && v.client == client && v.root != 0)
        .map(|v| v.root)
        .unwrap_or(0);
    for v in g.objs.vas.iter_mut() {
        if (v.handle == object && v.client == client) || (root != 0 && v.root == root) {
            v.walk = true;
        }
    }
}

/// A kernel-managed VA space whose directories `vas_server_pdes` built and GSP-RM accepted outside
/// [`vas_kernel_side`] (the R620 runtime sends the control on its worker, `gsp_bringup.rs`): recorded the same way, so
/// [`obj_free`] / [`client_free`] free them once GSP-RM freed the space. `false`: no free slot (the tables stay: GSP-RM
/// has their addresses).
pub(crate) fn record_kernel_vas(g: &mut Ga10xGpu, client: u32, object: u32, root: u64) -> bool {
    let Some(slot) = g.objs.vas.iter().position(|v| v.handle == 0) else {
        return false;
    };
    g.objs.vas[slot] = Vas {
        client,
        handle: object,
        gsp_handle: object,
        root,
        walk: false,
        space_id: 0,
    };
    true
}

/// The VA space `object` of the kernel side's own `client` (`vas_kernel_side`) goes, with its tables: GSP-RM confirmed
/// the free of that client. Nothing when the space is not recorded.
pub(crate) fn release_kernel_vas(g: &mut Ga10xGpu, client: u32, object: u32) {
    if let Some(i) = g
        .objs
        .vas
        .iter()
        .position(|v| v.handle == object && v.client == client)
    {
        vas_release(g, i);
    }
}

/// Directories `vas_server_pdes` built for a VA space GSP-RM refused them for: freed.
pub(crate) fn drop_kernel_vas_tables(g: &mut Ga10xGpu, root: u64) {
    free_server_pde_tables(g, root);
}

/// The directory block `vas_server_pdes` allocated at `root` goes back without a read of its entries: only that
/// function wrote them (PD3 -> PD2 -> PD1 -> PD0; PD0's entries are GSP-RM's own tables), so they hold nothing else of
/// the kernel side. As stock releases GSP-RM's reserved range from its walker state, never reading the tables back
/// (`_gvaspaceReleaseVaForServerRm` -> `mmuWalkReleaseEntries`, gpu_vaspace.c:787-807 and :856;
/// mmu_walk_reserve.c:172-206).
fn free_server_pde_tables(g: &mut Ga10xGpu, root: u64) {
    g.mem.free(root, crate::ga10x_mem::SERVER_PDE_TABLES);
}

/// Frees a kernel-managed space's tables: every directory and page table reached from `table` that is in the
/// kernel-side area (GSP-RM's own tables below its reserved range are not ours and stay). `level` 0 = PD3.
#[inline(never)]
fn free_tree(g: &mut Ga10xGpu, table: u64, level: u32) {
    if table < g.mem.int_floor || table >= g.mem.int_top {
        return;
    }
    let (entries, stride) = match level {
        0 => (4u64, 8u64),
        1 | 2 => (512, 8),
        3 => (256, 16),
        _ => (0, 0),
    };
    for i in 0..entries {
        let off = i * stride;
        // PD0: the small-page table pointer is the upper half; the lower half is a big-page table or a 2 MiB PTE
        let halves: &[u64] = if level == 3 { &[0, 8] } else { &[0] };
        for &h in halves {
            let e = g.mem.rd64(table + off + h);
            if e & 1 != 0 || (e >> 1) & 3 == 0 {
                continue; // a PTE, or nothing
            }
            let child = ((e >> 8) & ((1 << 46) - 1)) << 12;
            if level < 3 {
                free_tree(g, child, level + 1);
            } else if child >= g.mem.int_floor && child < g.mem.int_top {
                g.mem.free(child, 0x1000);
            }
        }
    }
    g.mem.free(table, 0x1000);
}
/// VA space `i` goes, once GSP-RM confirmed its free: only frees the page tables once no sibling
/// `Vas` (`hClientShare`) still references the same PD3 `root`.
#[inline(never)]
fn vas_release(g: &mut Ga10xGpu, i: usize) {
    let Vas { root, walk, .. } = g.objs.vas[i];
    g.objs.vas[i] = VAS_FREE;
    if root == 0 || g.objs.vas.iter().any(|v| v.handle != 0 && v.root == root) {
        return;
    }
    if walk {
        free_tree(g, root, 0);
    } else {
        free_server_pde_tables(g, root);
    }
}

// ---- channel groups, context shares, channels ----
/// GSP-RM confirmed the free of channel `i` (alone, or with its client): the uses it held on the system memory of its
/// USERD and notifiers go (`Chan::pins`), the last one frees the pages. Before [`chan_release`].
fn chan_unpin(g: &mut Ga10xGpu, i: usize) {
    for pin in g.objs.chan[i].pins.iter_mut() {
        if *pin != 0 {
            unsafe { nv_rs_rmapi_os_free_pages(*pin) };
            *pin = 0;
        }
    }
}

/// Channel `i`'s kernel-side state goes. Uses it still holds on client memory (`Chan::pins`) are left behind for good:
/// without [`chan_unpin`] first, GSP-RM never confirmed the channel's free.
#[inline(never)]
fn chan_release(g: &mut Ga10xGpu, i: usize) {
    let old = g.objs.chan[i];
    g.objs.chid_set(old.chid as usize, false);
    if old.own_tsg_id != 0 {
        g.objs.tsg_id_set(old.own_tsg_id, false);
    }
    let c = &mut g.objs.chan[i];
    c.handle = 0;
    c.client = 0;
    c.parent = 0;
    c.tsg = 0;
    c.engine = 0;
    c.vas = 0;
    c.own_mthd = 0;
    c.own_mthd_size = 0;
    c.own_tsg_id = 0;
    c.flcn_ctx_pa = 0;
    c.flcn_ctx_va = 0;
    c.flcn_ctx_size = 0;
    c.err = 0;
    c.err_pa = 0;
    c.err_vram = false;
    c.userd_mem = 0;
    c.err_mem = 0;
    c.ecc_mem = 0;
    c.pins = [0; 3];
    c.cid = 0;
    c.err_size = 0;
    c.notif_index = 0;
    c.runqueue = 0;
    c.share = 0;
    g.mem.free(old.inst, 0x1000);
    if old.own_mthd != 0 && old.own_mthd_size != 0 {
        g.sys.free(old.own_mthd, u64::from(old.own_mthd_size));
    }
    if old.flcn_ctx_pa != 0 && old.flcn_ctx_size != 0 {
        if old.flcn_ctx_va != 0
            && let Some(root) = vas_root(g, old.client, old.vas)
        {
            let _ = g.mem.unmap4k_range(root, old.flcn_ctx_va, old.flcn_ctx_size);
            let _ = g.mem.tlb_invalidate_downgrade(root);
        }
        g.mem.free(old.flcn_ctx_pa, old.flcn_ctx_size);
    }
    // the engine objects below it went with it in GSP-RM
    for o in g.objs.obj.iter_mut() {
        if o.handle != 0 && o.client == old.client && o.channel == old.handle {
            o.handle = 0;
        }
    }
}
#[inline(never)]
fn tsg_release(g: &mut Ga10xGpu, i: usize) {
    let t = g.objs.tsg[i];
    for &m in t.mthd.iter() {
        g.sys.free(m, u64::from(t.mthd_size));
    }
    if t.ctx_promoted {
        for k in 0..3 {
            if t.ctx[k] != 0 && t.ctx_size[k] != 0 {
                g.mem.free(t.ctx[k], t.ctx_size[k]);
            }
        }
    }
    g.objs.tsg_id_set(t.grp_id, false);
    let t = &mut g.objs.tsg[i];
    t.handle = 0;
    t.client = 0;
    t.ctx_promoted = false;
    t.ctx = [0; 3];
    t.ctx_size = [0; 3];
    t.subctx = 0;
    t.mthd = [0; 2];
    t.grp_id = 0;
}
#[inline(never)]
fn share_release(g: &mut Ga10xGpu, i: usize) {
    let s = g.objs.share[i];
    if let Some(t) = g.objs.tsg(s.client, s.tsg) {
        g.objs.tsg[t].subctx &= !(1u64 << (s.id & 63));
    }
    g.objs.share[i] = Share {
        client: 0,
        handle: 0,
        tsg: 0,
        id: 0,
        vas: 0,
    };
}

fn put_memdesc(
    p: &mut [u8],
    off: usize,
    base: u64,
    size: u64,
    aperture: u32,
    cache: u32,
) -> Result<(), i32> {
    let e = |_| EINVAL;
    fw::wr64(p, off, base).map_err(e)?;
    fw::wr64(p, off + 8, size).map_err(e)?;
    fw::wr32(p, off + 16, aperture).map_err(e)?;
    fw::wr32(p, off + 20, cache).map_err(e)
}

/// `KEPLER_CHANNEL_GROUP_A`: `NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE` (0x20802a08) on GSP-RM's internal
/// subdevice, the alloc with the user's parameters, then the two method buffers (system memory, zeroed) through
/// `NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS` (0xa06c010a: `methodBufferMemdesc[2]` of { base, size,
/// alignment, addressSpace 1 = system, cpuCacheAttrib 0 }, `bar2Addr[2]` = 0, `numValidEntries` = 2; 0x58 bytes).
#[inline(never)]
pub(crate) fn tsg_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    let slot = g
        .objs
        .tsg
        .iter()
        .position(|t| t.handle == 0)
        .ok_or(ENOSPC)?;
    let mut size = [0u8; 4];
    let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
    let st = g.rm_control(ic, is, 0x2080_2a08, &mut size)?;
    let size = u32::from_le_bytes(size);
    if st != 0 || size == 0 || size > 0x4_0000 {
        return Ok(if st != 0 { st } else { ST_INVALID_STATE });
    }
    let st = g.rm_alloc(client, parent, object, 0xa06c, params)?;
    if st != 0 {
        return Ok(st);
    }
    let engine = if params.len() >= 16 {
        fw::rd32(params, 12).unwrap_or(0)
    } else {
        0
    };
    {
        let t = &mut g.objs.tsg[slot];
        t.client = client;
        t.handle = object;
        t.engine = engine;
        t.vas = if params.len() >= 12 {
            fw::rd32(params, 8).unwrap_or(0)
        } else {
            0
        };
        t.mthd_size = size;
        t.mthd = [0; 2];
        t.ctx_promoted = false;
        t.ctx = [0; 3];
        t.ctx_size = [0; 3];
        t.subctx = 0;
        t.grp_id = 0;
    }
    let mut p = [0u8; 0x58];
    let mut r = Ok(0u32);
    for i in 0..2 {
        match g.sys.alloc(u64::from(size)) {
            Ok(a) => g.objs.tsg[slot].mthd[i] = a,
            Err(_) => r = Ok(ST_NO_MEMORY),
        }
    }
    if r == Ok(0) {
        // methodBufferMemdesc: base +0, size +8, alignment +16 (u64), addressSpace +24 (1 = system), cpuCacheAttrib +28
        let e = |_| EINVAL;
        for i in 0..2 {
            let m = g.objs.tsg[slot].mthd[i];
            fw::wr64(&mut p, 32 * i, m).map_err(e)?;
            fw::wr64(&mut p, 32 * i + 8, u64::from(size)).map_err(e)?;
            fw::wr64(&mut p, 32 * i + 16, 1).map_err(e)?;
            fw::wr32(&mut p, 32 * i + 24, 1).map_err(e)?;
            fw::wr32(&mut p, 32 * i + 28, 0).map_err(e)?;
        }
        fw::wr32(&mut p, 0x50, 2).map_err(e)?;
        r = g.rm_control(client, object, 0xa06c_010a, &mut p);
    }
    match r {
        Ok(0) => Ok(0),
        other => {
            // undo: GSP-RM's group goes, and its kernel-side memory only once GSP-RM freed it
            let freed = g.rm_free(client, parent, object);
            if freed == Ok(0) {
                tsg_release(g, slot);
            }
            match other {
                Ok(st) => Ok(st),
                Err(e) => Err(e),
            }
        }
    }
}

/// `FERMI_CONTEXT_SHARE_A`: the kernel side picks the subcontext id (params: hVASpace, flags, subctxId): ASYNC
/// (flags 1) the highest free one, SYNC the lowest (`kctxshareInitCommon`); the id stays taken until the share is
/// freed.
#[inline(never)]
pub(crate) fn ctxshare_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    let t = g.objs.tsg(client, parent).ok_or(EINVAL)?;
    let slot = g
        .objs
        .share
        .iter()
        .position(|s| s.handle == 0)
        .ok_or(ENOSPC)?;
    if params.len() < 12 {
        return Err(EINVAL);
    }
    let used = g.objs.tsg[t].subctx;
    let async_ = fw::rd32(params, 4).unwrap_or(0) & 1 != 0;
    let id = if async_ {
        (0..64).rev().find(|&i| used & (1 << i) == 0)
    } else {
        (0..64).find(|&i| used & (1 << i) == 0)
    };
    let Some(id) = id else {
        return Ok(ST_INSUFFICIENT_RESOURCES);
    };
    fw::wr32(params, 8, id).map_err(|_| EINVAL)?;
    let st = g.rm_alloc(client, parent, object, 0x9067, params)?;
    if st == 0 {
        g.objs.tsg[t].subctx |= 1 << id;
        g.objs.share[slot] = Share {
            client,
            handle: object,
            tsg: parent,
            id,
            vas: fw::rd32(params, 0).unwrap_or(0),
        };
    }
    Ok(st)
}

/// Returns the `NV2080_ENGINE_TYPE` of channel `ch` (from its TSG when TSG-parented, else its own `engine`, defaulting to GR0).
fn chan_nv2080_engine(g: &Ga10xGpu, ch: &Chan) -> u32 {
    if ch.tsg != 0
        && let Some(t) = g
            .objs
            .tsg
            .iter()
            .find(|t| t.handle != 0 && t.client == ch.client && t.handle == ch.tsg)
        && t.engine != 0
    {
        return t.engine;
    }
    if ch.engine != 0 {
        ch.engine
    } else {
        1
    }
}

/// Returns the client VA-space key of channel `ch` (context share's `hVASpace`, channel's `hVASpace` / Device handle, or TSG's `hVASpace`).
fn chan_effective_vas(g: &Ga10xGpu, ch: &Chan) -> u32 {
    if ch.share != 0
        && let Some(s) = g
            .objs
            .share
            .iter()
            .find(|s| s.handle != 0 && s.client == ch.client && s.handle == ch.share)
        && s.vas != 0
    {
        return s.vas;
    }
    if ch.vas != 0 {
        return ch.vas;
    }
    if ch.tsg != 0
        && let Some(t) = g
            .objs
            .tsg
            .iter()
            .find(|t| t.handle != 0 && t.client == ch.client && t.handle == ch.tsg)
        && t.vas != 0
    {
        return t.vas;
    }
    0
}

/// Fallback `NV2080_ENGINE_TYPE` from a media class + allocation parameters (`engineInstance` at `+8`).
fn media_class_fallback_engine(class: u32, params: &[u8]) -> u32 {
    let inst = if params.len() >= 12 {
        fw::rd32(params, 8).unwrap_or(0)
    } else {
        0
    };
    match class & 0xff {
        // NVDEC: NV2080_ENGINE_TYPE_NVDEC0..7 (0x13..=0x1a)
        0xb0 => 0x13 + inst.min(7),
        // NVENC: NV2080_ENGINE_TYPE_NVENC0..2 (0x1b..=0x1d), NVENC3 (0x3f)
        0xb7 => match inst {
            0..=2 => 0x1b + inst,
            3 => 0x3f,
            _ => 0x1b,
        },
        // NVJPG: NV2080_ENGINE_TYPE_NVJPEG0..7 (0x2b..=0x32)
        0xd1 => 0x2b + inst.min(7),
        // OFA: NV2080_ENGINE_TYPE_OFA0 (0x33), OFA1 (0x3e)
        0xfa => {
            if inst == 1 {
                0x3e
            } else {
                0x33
            }
        }
        _ => 0,
    }
}

/// Queries GSP-RM once for `NV2080_CTRL_CMD_GPU_GET_CONSTRUCTED_FALCON_INFO` (`0x2080_01b0`, 0x504 B)
/// and returns `ctxBufferSize` for `nv2080_eng` (`kflcnAllocContext_IMPL`, `kernel_falcon.c`).
#[inline(never)]
fn falcon_ctx_buffer_size(g: &mut Ga10xGpu, nv2080_eng: u32) -> Result<u64, i32> {
    if !g.objs.flcn_loaded {
        let mut pb = crate::ga10x_mem::params(objabi::GET_CONSTRUCTED_FALCON_INFO_PARAMS)?;
        let p = &mut pb.get()[..objabi::GET_CONSTRUCTED_FALCON_INFO_PARAMS];
        fw::zero(p);
        let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
        let st = g.rm_control(ic, is, objabi::GET_CONSTRUCTED_FALCON_INFO_CMD, p)?;
        if st == 0 {
            let count = (fw::rd32(p, 0).unwrap_or(0) as usize).min(objabi::MAX_CONSTRUCTED_FALCONS);
            for i in 0..count {
                let off = 4 + i * 20;
                g.objs.flcn_desc[i] = fw::rd32(p, off).unwrap_or(0);
                g.objs.flcn_ctx_size[i] = fw::rd32(p, off + 8).unwrap_or(0);
            }
            g.objs.flcn_count = count;
            g.objs.flcn_loaded = true;
            if route_trace() {
                ga10x_gsp::note(
                    g.pci,
                    b"falcon info loaded (count)\0",
                    count as u64,
                    0,
                    0,
                    0,
                );
            }
        } else {
            ga10x_gsp::error(
                g.pci,
                b"GET_CONSTRUCTED_FALCON_INFO failed (status)\0",
                u64::from(st),
                0,
                0,
                0,
            );
            return Ok(0);
        }
    }
    let Some(want) = fw::media_eng_desc(nv2080_eng) else {
        return Ok(0);
    };
    for i in 0..g.objs.flcn_count {
        if g.objs.flcn_desc[i] == want {
            return Ok(u64::from(g.objs.flcn_ctx_size[i]));
        }
    }
    Ok(0)
}

/// Allocates, maps (when the channel's VA space is kernel-managed), and promotes a falcon engine context buffer
/// (`kflcnAllocContext_IMPL`, `kernel_falcon.c:210-303`) for channel slot `c` before GSP-RM allocates the media object.
#[inline(never)]
fn promote_falcon_ctx(
    g: &mut Ga10xGpu,
    c: usize,
    client: u32,
    subdevice: u32,
    channel: u32,
    eng_type: u32,
) -> Result<u32, i32> {
    if g.objs.chan[c].flcn_ctx_pa != 0 {
        return Ok(0);
    }
    let ctx_size = falcon_ctx_buffer_size(g, eng_type)?;
    if ctx_size == 0 {
        return Ok(0);
    }
    let ch = g.objs.chan[c];
    let alloc_size = fw::align_up(ctx_size, 0x1000);
    let Some(pa) = g.mem.alloc(alloc_size, 0x1000) else {
        return Ok(ST_NO_MEMORY);
    };
    let eff_vas = chan_effective_vas(g, &ch);
    let root = vas_root(g, client, eff_vas);
    let mut pb = match crate::ga10x_mem::params(objabi::PROMOTE_CTX_PARAMS) {
        Ok(pb) => pb,
        Err(e) => {
            g.mem.free(pa, alloc_size);
            return Err(e);
        }
    };
    let p = &mut pb.get()[..objabi::PROMOTE_CTX_PARAMS];
    let mut mapped_va = 0u64;
    if let Some(root) = root {
        let va = objabi::FLCN_CTX_VA_BASE + u64::from(ch.chid) * objabi::FLCN_CTX_VA_STRIDE;
        if let Err(e) = g.mem.map4k_range(root, va, pa, alloc_size, Aperture::Video) {
            g.mem.free(pa, alloc_size);
            return Err(e);
        }
        vas_mark_walk(g, client, eff_vas);
        if let Err(e) = g.mem.tlb_invalidate(root) {
            let _ = g.mem.unmap4k_range(root, va, alloc_size);
            let _ = g.mem.tlb_invalidate_downgrade(root);
            g.mem.free(pa, alloc_size);
            return Err(e);
        }
        mapped_va = va;
        if objabi::encode_falcon_promote_ctx_mapped(p, eng_type, client, ch.chid, channel, va, ctx_size)
            .is_err()
        {
            let _ = g.mem.unmap4k_range(root, va, alloc_size);
            let _ = g.mem.tlb_invalidate_downgrade(root);
            g.mem.free(pa, alloc_size);
            return Ok(ST_INVALID_ARGUMENT);
        }
    } else if objabi::encode_falcon_promote_ctx_nonmapped(
        p, eng_type, client, ch.chid, channel, pa, alloc_size, ctx_size,
    )
    .is_err()
    {
        g.mem.free(pa, alloc_size);
        return Ok(ST_INVALID_ARGUMENT);
    }
    let st = if subdevice != 0 {
        g.rm_control(client, subdevice, objabi::PROMOTE_CTX_CMD, p)
    } else {
        let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
        g.rm_control(ic, is, objabi::PROMOTE_CTX_CMD, p)
    };
    if st != Ok(0) || route_trace() {
        ga10x_gsp::note(
            g.pci,
            b"falcon PROMOTE_CTX (channel, engine, ctx_size, status)\0",
            u64::from(channel),
            u64::from(eng_type),
            ctx_size,
            u64::from(*st.as_ref().unwrap_or(&u32::MAX)),
        );
    }
    if st != Ok(0) {
        if mapped_va != 0
            && let Some(root) = root
        {
            let _ = g.mem.unmap4k_range(root, mapped_va, alloc_size);
            let _ = g.mem.tlb_invalidate_downgrade(root);
        }
        g.mem.free(pa, alloc_size);
        return st;
    }
    let ch = &mut g.objs.chan[c];
    ch.flcn_ctx_pa = pa;
    ch.flcn_ctx_va = mapped_va;
    ch.flcn_ctx_size = alloc_size;
    if ch.vas == 0 && eff_vas != 0 {
        ch.vas = eff_vas;
    }
    Ok(0)
}

/// Media object allocation (NVDEC / NVENC / NVJPG / OFA) on GSP-RM 580 (`GA10x`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn media_object_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    let c = g.objs.chan(client, parent).ok_or(EINVAL)?;
    let ch = g.objs.chan[c];
    let mut eng_type = chan_nv2080_engine(g, &ch);
    if eng_type == 1 {
        let fb = media_class_fallback_engine(class, params);
        if fb != 0 {
            eng_type = fb;
        }
    }
    let st = promote_falcon_ctx(g, c, client, subdevice, parent, eng_type)?;
    if st != 0 {
        return Ok(st);
    }
    g.rm_alloc(client, parent, object, class, params)
}

/// `AMPERE_CHANNEL_GPFIFO_A` (`NV_CHANNEL_ALLOC_PARAMS`, 0x170 bytes) on GSP-RM 580: supports both
/// TSG-parented channels and standalone Device-parented channels (`internal_tsg` + `ensure_device_vas_kernel_side`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn channel_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    user: &mut [u8],
    userd_pa: u64,
    err_pa: u64,
    err_token: u64,
    err_vram: bool,
    dev_space_id: u64,
) -> Result<u32, i32> {
    let tsg_idx = g.objs.tsg(client, parent);
    let slot = g
        .objs
        .chan
        .iter()
        .position(|c| c.handle == 0)
        .ok_or(ENOSPC)?;
    let chid = g.objs.free_chid(CHID_MIN).ok_or(ENOSPC)? as u32;
    let mut pb = crate::ga10x_mem::params(0x170)?;
    let p = &mut pb.get()[..0x170];
    let copy_n = user.len().min(0x90);
    fw::copy(&mut p[..copy_n], &user[..copy_n]);
    let admin = unsafe { nv_rs_os_capable_admin() };
    let mut flags = fw::rd32(p, 0x14).unwrap_or(0);
    let rq = (flags >> 4) & 1;
    let h_ctxshare = fw::rd32(p, 0x18).unwrap_or(0);
    let h_vaspace = fw::rd32(p, 0x1c).unwrap_or(0);
    if tsg_idx.is_none() && h_ctxshare != 0 {
        return Ok(ST_INVALID_ARGUMENT);
    }
    let mut chan_vas = h_vaspace;
    if tsg_idx.is_none() && h_vaspace == 0 {
        let (st, gsp_vas) = ensure_device_vas_kernel_side(g, client, parent, dev_space_id)?;
        if st != 0 {
            return Ok(st);
        }
        fw::wr32(p, 0x1c, gsp_vas).map_err(|_| EINVAL)?;
        chan_vas = parent;
    }
    let (mthd_pa, mthd_size, own_mthd, phys_tsg, chan_engine) = match tsg_idx {
        Some(t) => {
            let tsg = g.objs.tsg[t];
            (tsg.mthd[rq as usize], tsg.mthd_size, 0u64, 0u32, tsg.engine)
        }
        None => {
            let mut sz_bytes = [0u8; 4];
            let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
            let st = g.rm_control(ic, is, 0x2080_2a08, &mut sz_bytes)?;
            let sz = u32::from_le_bytes(sz_bytes);
            if st != 0 || sz == 0 || sz > 0x4_0000 {
                return Ok(if st != 0 { st } else { ST_INVALID_STATE });
            }
            let m = g.sys.alloc(u64::from(sz))?;
            let eng = fw::rd32(p, 0x80).unwrap_or(0);
            (m, sz, m, 0x5a00_0000u32 | (chid & 0xfff), eng)
        }
    };
    let inst = match g.mem.alloc(0x1000, 0x1000) {
        Some(a) => a,
        None => {
            if own_mthd != 0 {
                g.sys.free(own_mthd, u64::from(mthd_size));
            }
            return Err(ENOMEM);
        }
    };
    flags &= !((0x3ff << 12) | (0x7 << 8) | (1 << 5));
    flags |= (1 << 21) | (chid / 8) << 12 | (chid % 8) << 8;
    if admin {
        flags |= 1 << 5;
    }
    let e = |_| EINVAL;
    fw::wr32(p, 0x14, flags).map_err(e)?;
    fw::wr32(p, 0x84, 0).map_err(e)?;
    put_memdesc(p, 0x90, inst, 0x1000, 2, 1)?; // instanceMem
    put_memdesc(p, 0xa8, userd_pa, 0x200, 2, 1)?; // userdMem
    put_memdesc(p, 0xc0, inst, 0x200, 2, 1)?; // ramfcMem
    put_memdesc(p, 0xd8, mthd_pa, u64::from(mthd_size), 1, 0)?; // mthdbufMem
    if phys_tsg != 0 {
        fw::wr32(p, 0xf0, phys_tsg).map_err(e)?;
    }
    if err_pa != 0 {
        let (ap, cache) = if err_vram { (2, 1) } else { (1, 0) };
        put_memdesc(p, 0xf8, err_pa, 0x1000, ap, cache)?; // errorNotifierMem
    }
    let notifier = if err_pa != 0 { 3u32 } else { 1 };
    fw::wr32(p, 0xf4, u32::from(admin) | notifier << 2 | 1 << 4).map_err(e)?;
    fw::wr32(p, 0x128, unsafe { nv_rs_os_tgid() }).map_err(e)?;
    let st = match g.rm_alloc(client, parent, object, class, p) {
        Ok(st) => st,
        Err(err) => {
            g.mem.free(inst, 0x1000);
            if own_mthd != 0 {
                g.sys.free(own_mthd, u64::from(mthd_size));
            }
            return Err(err);
        }
    };
    if st != 0 {
        g.mem.free(inst, 0x1000);
        if own_mthd != 0 {
            g.sys.free(own_mthd, u64::from(mthd_size));
        }
        return Ok(st);
    }
    {
        let c = &mut g.objs.chan[slot];
        c.client = client;
        c.handle = object;
        c.parent = parent;
        c.tsg = if tsg_idx.is_some() { parent } else { 0 };
        c.engine = chan_engine;
        c.vas = chan_vas;
        c.chid = chid;
        c.inst = inst;
        c.own_mthd = own_mthd;
        c.own_mthd_size = if own_mthd != 0 { mthd_size } else { 0 };
        c.own_tsg_id = 0;
        c.flcn_ctx_pa = 0;
        c.flcn_ctx_va = 0;
        c.flcn_ctx_size = 0;
        c.err = if err_pa != 0 && !err_vram { err_token } else { 0 };
        c.err_pa = if err_pa != 0 && err_vram { err_pa } else { 0 };
        c.err_vram = err_pa != 0 && err_vram;
        c.userd_mem = fw::rd32(user, 0x20).unwrap_or(0);
        c.err_mem = if err_pa != 0 {
            fw::rd32(user, 0).unwrap_or(0)
        } else {
            0
        };
        c.ecc_mem = 0;
        c.pins = [0; 3];
        c.cid = 0;
        c.err_size = 0;
        c.notif_index = 0;
        c.runqueue = rq as u8;
        c.share = h_ctxshare;
    }
    g.objs.chid_set(chid as usize, true);
    if user.len() >= 0x88 {
        fw::wr32(user, 0x84, chid).map_err(e)?;
    }
    Ok(0)
}

// ---- GR contexts ----

const GOLD_CLIENT: u32 = 0xc1e0_f001;
const GOLD_DEVICE: u32 = 0xcaf0_0000;
const GOLD_SUBDEV: u32 = 0xcaf0_0001;
const GOLD_GROUP: u32 = 0xcaf0_0002;
const GOLD_VAS: u32 = 0xbaba_0042;
const GOLD_CHAN: u32 = 0xbaba_0045;
const GOLD_GR: u32 = 0xbaba_0046;

/// A golden attempt's temporaries (0: none): main, patch, instance block and USERD in video memory, the method buffer
/// in system memory. `held`: the free of that attempt's golden client failed, so GSP-RM may still have the client, its
/// VA space (with our tables) and these buffers.
#[derive(Clone, Copy)]
pub(crate) struct GoldenTemps {
    held: bool,
    vid: [u64; 4],
    /// Sizes of `vid` (main / patch from `Ga10xGpu::ctx_sizes`, then two pages).
    vid_size: [u64; 4],
    mthd: u64,
    mthd_size: u64,
    /// The R620 golden channel's internal TSG id (0: none).
    tsg_id: u32,
    /// The R620 golden channel's ChID, marked in use from its choice until GSP-RM confirmed the golden client's
    /// free (0: none; the GA10x golden channel does not mark its ChID).
    chid: u32,
}

/// The golden context. Before any client's GR context, NVIDIA's kernel side makes one GR channel of its own during
/// init: an internal client with device, subdevice and a kernel-managed VA space, a channel under the device (engine
/// GR0, no subcontexts, privileged, internalFlags 0x16, hPhysChannelGroup naming its internal group), PROMOTE_CTX of
/// the main, patch, global and FECS / priv-access buffers at VAs it mapped itself, and a 3D object (AMPERE_B 0xc797,
/// no parameters); GSP-RM captures the golden context image there. Then all of it is freed: in GSP-RM, and here the
/// VA space's tables and the temporary buffers. Without it the first client context GSP-RM builds faults
/// (INJECTED_BUNDLE_ERROR through subcontext 0's empty PDB).
#[inline(never)]
fn golden(g: &mut Ga10xGpu) -> Result<(), i32> {
    // an earlier attempt whose client free failed: that free again first. Until GSP-RM confirms it, nothing of that
    // attempt is freed and no new attempt starts (it would ask GSP-RM for the same handles). When that attempt made
    // the golden context, only this cleanup is left, and each GR allocation tries it again
    if g.golden_held.held {
        if g.rm_free(GOLD_CLIENT, 0, GOLD_CLIENT) != Ok(0) {
            return if g.golden_done {
                Ok(())
            } else {
                Err(ga10x_gsp::EBUSY)
            };
        }
        ga10x_gsp::note(
            g.pci,
            b"golden: earlier client freed, its memory released\0",
            0,
            0,
            0,
            0,
        );
        let t = g.golden_held;
        g.golden_held.held = false;
        golden_release(g, t);
    }
    if g.golden_done {
        return Ok(());
    }
    let ctx = g.ctx_sizes();
    let main = g.mem.alloc(ctx[0], 0x1000);
    let patch = g.mem.alloc(ctx[2], 0x1000);
    let inst = g.mem.alloc(0x1000, 0x1000);
    let userd = g.mem.alloc(0x1000, 0x1000);
    let chid = g.objs.free_chid(1).filter(|&c| c < CHID_MIN);
    let mut size = [0u8; 4];
    let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
    let st = g.rm_control(ic, is, 0x2080_2a08, &mut size);
    let size = u64::from(u32::from_le_bytes(size));
    let mthd = if size != 0 {
        g.sys.alloc(size).ok()
    } else {
        None
    };
    // whether GSP-RM may hold the golden client (and so the buffers below it)
    let mut client = false;
    let r = match (main, patch, inst, userd, chid, st, mthd) {
        (Some(main), Some(patch), Some(inst), Some(userd), Some(chid), Ok(0), Some(mthd)) => {
            golden_run(
                g,
                main,
                patch,
                ctx,
                inst,
                userd,
                chid as u32,
                mthd,
                size,
                &mut client,
            )
        }
        _ => {
            ga10x_gsp::error(
                g.pci,
                b"golden: setup (chid, method buffer size)\0",
                chid.unwrap_or(usize::MAX) as u64,
                size,
                0,
                0,
            );
            Err(ENOMEM)
        }
    };
    let t = GoldenTemps {
        held: false,
        vid: [
            main.unwrap_or(0),
            patch.unwrap_or(0),
            inst.unwrap_or(0),
            userd.unwrap_or(0),
        ],
        vid_size: [ctx[0], ctx[2], 0x1000, 0x1000],
        mthd: mthd.unwrap_or(0),
        mthd_size: size,
        tsg_id: 0,
        chid: 0,
    };
    // all of it was GSP-RM's to keep only until the free of its client; without a client GSP-RM never had any of it.
    // A failed free keeps it all, and the next attempt frees that client first
    if !client {
        golden_release(g, t);
    } else {
        let freed = g.rm_free(GOLD_CLIENT, 0, GOLD_CLIENT);
        if freed == Ok(0) {
            golden_release(g, t);
        } else {
            ga10x_gsp::error(
                g.pci,
                b"golden: client free (status, error), its memory kept\0",
                u64::from(freed.unwrap_or(u32::MAX)),
                freed.err().unwrap_or(0) as u64,
                0,
                0,
            );
            g.golden_held = GoldenTemps { held: true, ..t };
        }
    }
    r
}

/// The aperture a golden buffer is mapped with ([`crate::ga10x_mem::Ga10xMem::map4k_range`]): the FECS event buffer
/// (`sys`) is the layer's cached system memory ([`SysPool`]), coherent (`GMMU_APERTURE_SYS_COH`, as stock maps a
/// cached global context buffer: `kgraphicsMapCtxBuffer`, kernel_graphics_context.c:1531, kernel_graphics.c:1957, and
/// `dmaMapBuffer_GM107`, virt_mem_allocator_gm107.c:2686-2697), every other one video memory.
fn sys_aperture(sys: bool) -> Aperture {
    if sys {
        Aperture::SysCoh
    } else {
        Aperture::Video
    }
}

/// Frees a golden attempt's temporaries: the VA space's tables and the buffers. Only once GSP-RM has no golden client.
#[inline(never)]
fn golden_release(g: &mut Ga10xGpu, t: GoldenTemps) {
    if let Some(i) = g
        .objs
        .vas
        .iter()
        .position(|v| v.handle == GOLD_VAS && v.client == GOLD_CLIENT)
    {
        vas_release(g, i);
    }
    for (pa, sz) in t.vid.into_iter().zip(t.vid_size) {
        if pa != 0 && sz != 0 {
            g.mem.free(pa, sz);
        }
    }
    if t.mthd != 0 {
        g.sys.free(t.mthd, t.mthd_size);
    }
    g.objs.tsg_id_set(t.tsg_id, false);
    // ChID 0 is GSP-RM's, never one of ours
    if t.chid != 0 {
        g.objs.chid_set(t.chid as usize, false);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn golden_run(
    g: &mut Ga10xGpu,
    main: u64,
    patch: u64,
    ctx: [u64; 3],
    inst: u64,
    userd: u64,
    chid: u32,
    mthd: u64,
    mthd_size: u64,
    client: &mut bool,
) -> Result<(), i32> {
    let (chan_class, gr_class) = g.golden_classes();
    // VAs as NVIDIA's kernel side used: main, patch, bundle CB, pagepool, attribute CB, RTV, FECS event, priv access
    // map (not mapped), unrestricted priv access map
    const GID: [u16; 9] = [0, 2, 3, 4, 5, 6, 9, 10, 11];
    const GVA: [u64; 9] = [
        0x1_2002_0000,
        0x1_201b_6000,
        0x1_201b_b000,
        0x1_2024_0000,
        0x1_2100_0000,
        0x1_2026_0000,
        0x1_2001_0000,
        0,
        0x1_201c_0000,
    ];
    let mut gva = GVA;
    if ctx[0] > GVA[1] - GVA[0] {
        gva[0] = 0x1_2400_0000;
    }
    if ctx[2] > GVA[2] - GVA[1] {
        gva[1] = 0x1_2500_0000;
    }
    let mut pb = crate::ga10x_mem::params(0x230)?;
    let fail = |g: &Ga10xGpu, what: &'static [u8], st: u32| {
        ga10x_gsp::error(g.pci, what, u64::from(st), 0, 0, 0);
        Err(ga10x_gsp::EIO)
    };
    // client (NV0000_ALLOC_PARAMETERS: hClient, processID), device, subdevice, VA space
    {
        let p = &mut pb.get()[..120];
        fw::wr32(p, 0, GOLD_CLIENT).map_err(|_| EINVAL)?;
        fw::wr32(p, 4, u32::MAX).map_err(|_| EINVAL)?;
        // from here GSP-RM may have the client (a transport error leaves that open); a refusal says it has not
        *client = true;
        let st = g.rm_alloc(GOLD_CLIENT, 0, GOLD_CLIENT, 0, p)?;
        if st != 0 {
            *client = false;
            return fail(g, b"golden: client (status)\0", st);
        }
    }
    for (parent, object, class, len) in [
        (GOLD_CLIENT, GOLD_DEVICE, 0x80u32, 0x38usize),
        (GOLD_DEVICE, GOLD_SUBDEV, 0x2080, 4),
        (GOLD_DEVICE, GOLD_VAS, 0x90f1, 0x38),
    ] {
        let p = &mut pb.get()[..len];
        fw::zero(p);
        let st = g.rm_alloc(GOLD_CLIENT, parent, object, class, p)?;
        if st != 0 {
            return fail(g, b"golden: device / subdevice / VA space (status)\0", st);
        }
    }
    let (st, root) = vas_kernel_side(g, GOLD_CLIENT, GOLD_VAS)?;
    if st != 0 {
        return fail(g, b"golden: VA space directories (status)\0", st);
    }
    vas_mark_walk(g, GOLD_CLIENT, GOLD_VAS);
    // the buffers at their VAs, 4 KiB pages in the space's tables
    for i in 0..9 {
        if gva[i] == 0 {
            continue;
        }
        let (pa, sz, sys) = match GID[i] {
            0 => (main, ctx[0], false),
            2 => (patch, ctx[2], false),
            id => (
                g.gr_global_pa[id as usize],
                g.gr_global_size[id as usize],
                id == 9,
            ),
        };
        if pa != 0 {
            g.mem.map4k_range(root, gva[i], pa, sz, sys_aperture(sys))?;
        }
    }
    g.mem.tlb_invalidate(0)?;
    // the channel (as NVIDIA's: GPFIFO none, 0x20 entries, flags PAGE_FIXED + ChID, PRIVILEGED; engine GR0)
    {
        let p = &mut pb.get()[..0x170];
        fw::zero(p);
        let e = |_| EINVAL;
        fw::wr32(p, 0x10, 0x20).map_err(e)?;
        fw::wr32(
            p,
            0x14,
            (1 << 21) | (chid / 8) << 12 | (chid % 8) << 8 | (1 << 5),
        )
        .map_err(e)?;
        fw::wr32(p, 0x1c, GOLD_VAS).map_err(e)?;
        fw::wr32(p, 0x80, 1).map_err(e)?;
        put_memdesc(p, 0x90, inst, 0x1000, 2, 1)?;
        put_memdesc(p, 0xa8, userd, 0x200, 2, 1)?;
        put_memdesc(p, 0xc0, inst, 0x200, 2, 1)?;
        put_memdesc(p, 0xd8, mthd, mthd_size, 1, 0)?;
        fw::wr32(p, 0xf0, GOLD_GROUP).map_err(e)?;
        fw::wr32(p, 0xf4, 0x16).map_err(e)?; // PRIVILEGE KERNEL, notifiers NONE
        fw::wr32(p, 0x128, unsafe { nv_rs_os_tgid() }).map_err(e)?;
        let st = g.rm_alloc(GOLD_CLIENT, GOLD_DEVICE, GOLD_CHAN, chan_class, p)?;
        ga10x_gsp::note(
            g.pci,
            b"golden: channel (chid, instance, root, status)\0",
            u64::from(chid),
            inst,
            root,
            u64::from(st),
        );
        if st != 0 {
            return fail(g, b"golden: channel (status)\0", st);
        }
    }
    // PROMOTE_CTX on the subdevice: hChanClient, hObject = the channel; entries with VAs
    {
        let p = &mut pb.get()[..0x230];
        fw::zero(p);
        let e = |_| EINVAL;
        fw::wr32(p, 0x00, 1).map_err(e)?;
        fw::wr32(p, 0x0c, GOLD_CLIENT).map_err(e)?;
        fw::wr32(p, 0x10, GOLD_CHAN).map_err(e)?;
        let mut n = 0usize;
        for i in 0..9 {
            let id = GID[i];
            let (pa, sz) = match id {
                0 => (main, ctx[0]),
                2 => (patch, ctx[2]),
                id => (g.gr_global_pa[id as usize], g.gr_global_size[id as usize]),
            };
            if pa == 0 {
                continue;
            }
            let o = 0x30 + 0x20 * n;
            if matches!(id, 0 | 2 | 9 | 10 | 11) {
                fw::wr64(p, o, pa).map_err(e)?;
                fw::wr64(p, o + 0x10, sz).map_err(e)?;
                fw::wr32(p, o + 0x18, if id == 9 { 5 } else { 4 }).map_err(e)?;
                fw::wr8(p, o + 0x1e, 1).map_err(e)?;
            }
            fw::wr64(p, o + 0x08, gva[i]).map_err(e)?;
            fw::wr16(p, o + 0x1c, id).map_err(e)?;
            fw::wr8(p, o + 0x1f, u8::from(gva[i] == 0)).map_err(e)?;
            n += 1;
        }
        fw::wr32(p, 0x28, n as u32).map_err(e)?;
        let st = g.rm_control(GOLD_CLIENT, GOLD_SUBDEV, 0x2080_012b, p)?;
        ga10x_gsp::note(
            g.pci,
            b"golden: promote (buffers, status)\0",
            n as u64,
            u64::from(st),
            0,
            0,
        );
        if st != 0 {
            return fail(g, b"golden: promote (status)\0", st);
        }
    }
    // the 3D object: GSP-RM captures the golden context
    let st = g.rm_alloc(GOLD_CLIENT, GOLD_CHAN, GOLD_GR, gr_class, &mut [])?;
    ga10x_gsp::note(
        g.pci,
        b"golden: 3D class (class, status)\0",
        u64::from(gr_class),
        u64::from(st),
        0,
        0,
    );
    if st != 0 {
        return fail(g, b"golden: 3D class (status)\0", st);
    }
    g.golden_done = true;
    g.gr_global_init = true;
    Ok(())
}

/// A compute object under a channel: the group's GR context buffers (main, PM, patch: video memory from the
/// kernel-side area) promoted with bInitialize + bNonmapped before the group's first compute object
/// (`NV2080_CTRL_CMD_GPU_PROMOTE_CTX` 0x2080012b on the client's subdevice); the GPU's first also gets the FECS event
/// buffer and the two priv access maps initialized. The golden context first, once per GPU: without it the allocation
/// fails (the first client context GSP-RM would build without one faults).
#[inline(never)]
pub(crate) fn gr_object_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    let c = g.objs.chan(client, parent).ok_or(EINVAL)?;
    let tsg_handle = g.objs.chan[c].tsg;
    let t = g.objs.tsg(client, tsg_handle).ok_or(EINVAL)?;
    // Ok also when the golden context is in place and only the cleanup of its attempt is pending
    if !g.golden_done || g.golden_held.held {
        if let Err(e) = golden(g) {
            ga10x_gsp::error(g.pci, b"golden context (error)\0", e as u64, 0, 0, 0);
            return Ok(if e == ENOMEM {
                ST_NO_MEMORY
            } else {
                ST_INVALID_STATE
            });
        }
    }
    if !g.objs.tsg[t].ctx_promoted {
        // the parameter block is filled before the buffers are allocated, all but their addresses: after that the
        // only early returns free them
        let mut pb = crate::ga10x_mem::params(0x230)?;
        let p = &mut pb.get()[..0x230];
        let e = |_| EINVAL;
        fw::wr32(p, 0x00, 1).map_err(e)?; // engineType GR0
        fw::wr32(p, 0x0c, client).map_err(e)?; // hChanClient
        fw::wr32(p, 0x10, parent).map_err(e)?; // hObject: the channel
        let mut n = 3usize;
        if !g.gr_global_init {
            for id in [9u16, 10, 11] {
                let pa = g.gr_global_pa[id as usize];
                if pa == 0 {
                    continue;
                }
                let o = 0x30 + 0x20 * n;
                fw::wr64(p, o, pa).map_err(e)?;
                fw::wr64(p, o + 0x10, g.gr_global_size[id as usize]).map_err(e)?;
                fw::wr32(p, o + 0x18, if id == 9 { 5 } else { 4 }).map_err(e)?;
                fw::wr16(p, o + 0x1c, id).map_err(e)?;
                fw::wr8(p, o + 0x1e, 1).map_err(e)?;
                fw::wr8(p, o + 0x1f, 1).map_err(e)?;
                n += 1;
            }
        }
        let ctx = g.ctx_sizes();
        fw::wr32(p, 0x28, n as u32).map_err(e)?;
        for k in 0..3 {
            let o = 0x30 + 0x20 * k;
            fw::wr64(p, o + 0x10, ctx[k]).map_err(e)?;
            fw::wr32(p, o + 0x18, 4).map_err(e)?; // physAttr as NVIDIA's kernel side sent it
            fw::wr16(p, o + 0x1c, k as u16).map_err(e)?; // MAIN, PM, PATCH
            fw::wr8(p, o + 0x1e, 1).map_err(e)?; // bInitialize
            fw::wr8(p, o + 0x1f, 1).map_err(e)?; // bNonmapped
        }
        let mut pa = [0u64; 3];
        for k in 0..3 {
            let a = g.mem.alloc(ctx[k], 0x1000);
            let placed = a.is_some_and(|a| fw::wr64(p, 0x30 + 0x20 * k, a).is_ok());
            if let Some(a) = a {
                pa[k] = a;
            }
            if !placed {
                for (a, sz) in pa.into_iter().zip(ctx) {
                    if a != 0 {
                        g.mem.free(a, sz);
                    }
                }
                return Ok(ST_NO_MEMORY);
            }
        }
        let st = g.rm_control(client, subdevice, 0x2080_012b, p);
        if st != Ok(0) {
            for k in 0..3 {
                g.mem.free(pa[k], ctx[k]);
            }
            return st;
        }
        g.gr_global_init = true;
        g.objs.tsg[t].ctx_promoted = true;
        g.objs.tsg[t].ctx = pa;
        g.objs.tsg[t].ctx_size = ctx;
    }
    g.rm_alloc(client, parent, object, class, params)
}

// ---- channel queries and controls the kernel side answers ----
/// A channel of `client` whose USERD, error notifier or ECC error notifier is the client's memory object `memory`:
/// `(channel, parent)` (parent is the TSG handle or the Device handle for standalone channels).
pub(crate) fn channel_using_memory(g: &Ga10xGpu, client: u32, memory: u32) -> Option<(u32, u32)> {
    if memory == 0 {
        return None;
    }
    g.objs
        .chan
        .iter()
        .find(|c| {
            c.handle != 0
                && c.client == client
                && (c.userd_mem == memory || c.err_mem == memory || c.ecc_mem == memory)
        })
        .map(|c| (c.handle, c.parent))
}

/// The client memory objects (USERD, error notifier, ECC error notifier) of `client`'s channels in the layer, one per
/// call of `each`: what GSP-RM still has the addresses of while those channels live.
pub(crate) fn channel_memory(g: &Ga10xGpu, client: u32, mut each: impl FnMut(u32)) {
    for c in g.objs.chan.iter().filter(|c| c.handle != 0 && c.client == client) {
        for memory in [c.userd_mem, c.err_mem, c.ecc_mem] {
            if memory != 0 {
                each(memory);
            }
        }
    }
}

#[inline(never)]
pub(crate) fn channel_chid(g: &mut Ga10xGpu, client: u32, object: u32) -> Option<u32> {
    let c = g.objs.chan(client, object)?;
    Some(g.objs.chan[c].chid)
}

/// PTIMER (ns), as `tmrGetCurrentTime` reads it for a notifier's time stamp.
pub(crate) fn ptimer(g: &Ga10xGpu) -> u64 {
    let r = g.mem.regs;
    loop {
        let hi = r.rd(0x9410);
        let lo = r.rd(0x9400);
        if r.rd(0x9410) == hi {
            return u64::from(hi) << 32 | u64::from(lo);
        }
    }
}

/// `NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN`: `NV_CTRL_VF_DOORBELL` RUNLIST_ID (22:16) | VECTOR (11:0) = ChID
/// (`kfifoGenerateWorkSubmitTokenHal_GA100`). As `kchannelNotifyWorkSubmitToken`, the token also goes into the
/// channel's error notifier, `NvNotification` slot `NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN` (1):
/// timeStamp (PTIMER ns), info32 = token, info16 = 0, status = IN_PROGRESS | 0x7fff, the status written last. libcuda
/// reads the token there and rings the doorbell only once it has it.
#[inline(never)]
pub(crate) fn work_submit_token(g: &mut Ga10xGpu, client: u32, object: u32) -> Option<u32> {
    let c = g.objs.chan(client, object)?;
    let ch = g.objs.chan[c];
    let engine = fw::nv2080_to_rm_engine_type(chan_nv2080_engine(g, &ch)) as usize;
    if engine >= g.runlist.len() || !g.runlist_valid[engine] {
        return None;
    }
    let token = u32::from(g.runlist[engine]) << 16 | (ch.chid & 0xfff);
    if ch.err != 0 {
        // NvNotification slot 1: timeStamp, info32, then info16 + status (written last)
        let ns = ptimer(g);
        let mut rec = [0u8; 12];
        let _ = fw::wr64(&mut rec, 0, ns);
        let _ = fw::wr32(&mut rec, 8, token);
        let tail = 0xffff_0000u32.to_le_bytes();
        unsafe {
            nv_rs_rmapi_os_kernel_write(ch.err, 16, rec.as_ptr(), rec.len());
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            nv_rs_rmapi_os_kernel_write(ch.err, 28, tail.as_ptr(), tail.len());
        }
    } else if ch.err_vram
        && ch.err_pa != 0
        && ch.err_pa & 3 == 0
        && ch.err_pa.checked_add(32).is_some()
    {
        let ns = ptimer(g);
        g.mem.wr32(ch.err_pa + 16, (ns >> 32) as u32);
        g.mem.wr32(ch.err_pa + 20, ns as u32);
        g.mem.wr32(ch.err_pa + 24, token);
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        g.mem.wr32(ch.err_pa + 28, 0xffff_0000);
    }
    Some(token)
}

/// UVM stops a channel before it unmaps the channel's context buffers (`uvm_va_space_destroy` ->
/// `remove_gpu_va_space`, and at mm teardown before a managed range goes). NVIDIA's UVM (`nvGpuOpsStopChannel`,
/// nv_gpu_ops.c:11299-11365) sends `NVA06F_CTRL_CMD_STOP_CHANNEL` (0xa06f0112, `NVA06F_CTRL_STOP_CHANNEL_PARAMS`: one
/// NvBool, ctrla06fgpfifo.h:242-244) with the caller's `bImmediate` on the channel, then for a GR channel
/// `NV2080_CTRL_CMD_GPU_EVICT_CTX` (0x2080012c: engineType GR0, hClient, ChID 0, hChanClient, hObject; 20 bytes) on its
/// session's subdevice, so the engine saves the context while the buffers are still mapped. Here on the channel's own
/// client and subdevice. UVM's caller passes `va_space->user_channel_stops_are_immediate` (uvm_user_channel.c:789-790),
/// which is 0 unless the UVM_TEST_MAKE_CHANNEL_STOPS_IMMEDIATE test ioctl set it (uvm_test.c:93). With 0 RM waits up
/// to its default timeout for the channel to idle; with 1 it does not wait, forcefully preempts a busy channel and RCs
/// it if the preempt times out (ctrla06fgpfifo.h:218-236). A GSP client forwards the parameters to GSP-RM unchanged
/// (`kchannelCtrlCmdStopChannel`, kernel_channel.c:1933-1941). Returns the first RM error. A control that got no RM
/// status (the transport's errno, e.g. the R620 runtime's 10 s reply deadline in `R620PreparedDma::rm_rpc_reached`,
/// which logs nothing itself) is logged here and returned.
#[inline(never)]
pub(crate) fn stop_channel(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    handle: u32,
    immediate: bool,
) -> Result<u32, i32> {
    let c = g.objs.chan(client, handle).ok_or(EINVAL)?;
    let ch = g.objs.chan[c];
    let engine = chan_nv2080_engine(g, &ch);
    let no_reply = |g: &Ga10xGpu, cmd: u32, e: i32| {
        ga10x_gsp::error(
            g.pci,
            b"stop channel: no answer (control, errno, handle)\0",
            u64::from(cmd),
            e as u64,
            u64::from(handle),
            0,
        );
        e
    };
    let mut p = [u8::from(immediate)];
    let st = g
        .rm_control(client, handle, 0xa06f_0112, &mut p)
        .map_err(|e| no_reply(g, 0xa06f_0112, e))?;
    let mut st2 = 0u32;
    if engine == 1 && subdevice != 0 {
        let mut e = [0u8; 20];
        for (o, v) in [(0usize, 1u32), (4, client), (12, client), (16, handle)] {
            fw::wr32(&mut e, o, v).map_err(|_| EINVAL)?;
        }
        st2 = g
            .rm_control(client, subdevice, 0x2080_012c, &mut e)
            .map_err(|e| no_reply(g, 0x2080_012c, e))?;
    }
    if st != 0 || st2 != 0 {
        ga10x_gsp::error(
            g.pci,
            b"stop channel: STOP_CHANNEL, EVICT_CTX status (handle)\0",
            u64::from(st),
            u64::from(st2),
            u64::from(handle),
            0,
        );
    }
    Ok(if st != 0 { st } else { st2 })
}

/// UVM_REGISTER_CHANNEL: runlist, group index, and the context buffers UVM maps into the VA space, by PROMOTE_CTX
/// id (as NVIDIA's UVM bound them on this card: MAIN 0, PM 1, PATCH 2 of the group; BUNDLE_CB 3, PAGEPOOL 4,
/// ATTRIBUTE_CB 5, RTV_CB 6, FECS_EVENT 9 (system memory: bit 63 of the address), PRIV_ACCESS_MAP 10,
/// UNRESTRICTED_PRIV_ACCESS_MAP 11 of the GPU).
#[inline(never)]
pub(crate) fn channel_info(
    g: &mut Ga10xGpu,
    client: u32,
    handle: u32,
    ids: &mut [u32; 12],
    pa: &mut [u64; 12],
    size: &mut [u64; 12],
) -> Option<(u32, u32, usize)> {
    let c = g.objs.chan(client, handle)?;
    let ch = g.objs.chan[c];
    let tsg_opt = (ch.tsg != 0).then(|| g.objs.tsg(client, ch.tsg)).flatten();
    let engine = fw::nv2080_to_rm_engine_type(chan_nv2080_engine(g, &ch)) as usize;
    let runlist = if engine < g.runlist.len() {
        u32::from(g.runlist[engine])
    } else {
        0
    };
    let mut k = 0usize;
    let group_id = tsg_opt.map_or(ch.chid, |t| t as u32);
    if let Some(t) = tsg_opt {
        let tsg = g.objs.tsg[t];
        if tsg.ctx_promoted {
            for (id, sz) in [
                (0u32, fw::align_up(tsg.ctx_size[0], 0x1000)),
                (1, fw::align_up(tsg.ctx_size[1], 0x1000)),
                (2, fw::align_up(tsg.ctx_size[2], 0x1000)),
            ] {
                ids[k] = id;
                pa[k] = tsg.ctx[id as usize];
                size[k] = sz;
                k += 1;
            }
            for id in [3usize, 4, 5, 6, 9, 10, 11] {
                if g.gr_global_pa[id] == 0 {
                    continue;
                }
                ids[k] = id as u32;
                pa[k] = g.gr_global_pa[id] | if id == 9 { 1 << 63 } else { 0 };
                size[k] = g.gr_global_size[id];
                k += 1;
            }
        }
    }
    Some((runlist, group_id, k))
}

/// The binding: PROMOTE_CTX with each buffer's GPU VA (bInitialize 0, bNonmapped 0) on the client's subdevice, as
/// NVIDIA's UVM `BindChannelResources` did (hChanClient = the channel's client, hObject = the channel).
#[inline(never)]
pub(crate) fn bind_channel(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    handle: u32,
    ids: &[u32],
    vas: &[u64],
) -> Result<u32, i32> {
    let n = ids.len().min(vas.len());
    if n > 16 {
        return Err(EINVAL);
    }
    let mut pb = crate::ga10x_mem::params(0x230)?;
    let p = &mut pb.get()[..0x230];
    let e = |_| EINVAL;
    fw::wr32(p, 0x00, 1).map_err(e)?;
    fw::wr32(p, 0x0c, client).map_err(e)?;
    fw::wr32(p, 0x10, handle).map_err(e)?;
    fw::wr32(p, 0x28, n as u32).map_err(e)?;
    for i in 0..n {
        fw::wr64(p, 0x30 + 0x20 * i + 0x08, vas[i]).map_err(e)?;
        fw::wr16(p, 0x30 + 0x20 * i + 0x1c, ids[i] as u16).map_err(e)?;
    }
    g.rm_control(client, subdevice, 0x2080_012b, p)
}

/// Controls whose answer NVIDIA's kernel side shapes from GSP-RM's: `NV2080_CTRL_CMD_GPU_GET_ENGINES_V2`
/// (0x20800170: only the engines it exposes) and `NV2080_CTRL_CMD_CE_GET_ALL_CAPS` (0x20802a0a: the exposed CEs
/// present, the first two non-GR CEs given SYSMEM_READ and SYSMEM_WRITE).
///
/// R620 (Ada): GSP-RM runs no KernelCE, so its own CE_GET_ALL_CAPS answer has `present` 0; CPU-RM sets it from its
/// non-stubbed KernelCEs (`subdeviceCtrlCmdCeGetAllCaps_IMPL`, kernel_ce_shared.c:283-326). Its per-CE
/// `kceAssignCeCaps_HAL` on AD10x is `kceAssignCeCaps_GP100` (g_kernel_ce_nvoc.c:386-389), which adds only NVLink
/// caps, and the stock AD102 answer carries no SYSMEM_READ/WRITE (captures/stock-ad102): GSP-RM's caps stand.
#[inline(never)]
pub(crate) fn kernel_view(g: &mut Ga10xGpu, cmd: u32, p: &mut [u8]) {
    if !g.r620 && g.mem.info.engine_caps[0] == 0 {
        return;
    }
    if cmd == 0x2080_0170 && p.len() >= 4 {
        let n = (fw::rd32(p, 0).unwrap_or(0) as usize).min((p.len() - 4) / 4);
        let mut k = 0usize;
        for i in 0..n {
            let t = fw::rd32(p, 4 + 4 * i).unwrap_or(0);
            if g.mem.engine_exposed(t) {
                let _ = fw::wr32(p, 4 + 4 * k, t);
                k += 1;
            }
        }
        for i in k..n {
            let _ = fw::wr32(p, 4 + 4 * i, 0);
        }
        let _ = fw::wr32(p, 0, k as u32);
    } else if cmd == 0x2080_2a0a && p.len() >= 0x88 {
        let (mut present, mut rd, mut wr) = (0u64, None, None);
        for i in 0..64usize {
            if i >= 10 || !g.mem.engine_exposed(9 + i as u32) {
                p[2 * i] = 0;
                p[2 * i + 1] = 0;
                continue;
            }
            if p[2 * i] == 0 && p[2 * i + 1] == 0 {
                continue;
            }
            present |= 1 << i;
            if !g.r620 && p[2 * i] & 0x01 == 0 {
                if rd.is_none() {
                    rd = Some(i);
                } else if wr.is_none() {
                    wr = Some(i);
                }
            }
        }
        if let Some(i) = rd {
            p[2 * i] |= 0x04; // SYSMEM_READ
        }
        if let Some(i) = wr {
            p[2 * i] |= 0x08; // SYSMEM_WRITE
        }
        let _ = fw::wr64(p, 0x80, present);
    }
}

/// `NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY` (0x00801813 on the device: physAddress, numEntries, flags (APERTURE 1:0
/// 0 = video memory, 1 = coherent system; ALL_CHANNELS 3), hVASpace, chId, subDeviceId (instance + 1), pasid; 0x20
/// bytes; as NVIDIA's UVM: 4 entries, flags 8, subDeviceId 1, pasid 0xffffffff).
#[inline(never)]
pub(crate) fn set_page_directory(
    g: &mut Ga10xGpu,
    client: u32,
    device: u32,
    vas: u32,
    root: u64,
    sysmem: bool,
) -> Result<u32, i32> {
    let mut p = [0u8; 0x20];
    let e = |_| EINVAL;
    fw::wr64(&mut p, 0, root).map_err(e)?;
    fw::wr32(&mut p, 0x08, 4).map_err(e)?;
    fw::wr32(&mut p, 0x0c, (1 << 3) | u32::from(sysmem)).map_err(e)?;
    fw::wr32(&mut p, 0x10, vas).map_err(e)?;
    fw::wr32(&mut p, 0x18, 1).map_err(e)?;
    fw::wr32(&mut p, 0x1c, u32::MAX).map_err(e)?;
    g.rm_control(client, device, 0x0080_1813, &mut p)
}

/// `NV0080_CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY` (0x00801814: hVASpace, subDeviceId).
#[inline(never)]
pub(crate) fn unset_page_directory(
    g: &mut Ga10xGpu,
    client: u32,
    device: u32,
    vas: u32,
) -> Result<u32, i32> {
    let mut p = [0u8; 8];
    fw::wr32(&mut p, 0, vas).map_err(|_| EINVAL)?;
    fw::wr32(&mut p, 4, 1).map_err(|_| EINVAL)?;
    g.rm_control(client, device, 0x0080_1814, &mut p)
}

/// `NV2080_CTRL_CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO` for the CPU clocks, as NVIDIA's kernel side
/// (`subdevice_ctrl_timer_kernel.c`): GSP-RM cannot read them. Params (264 B): cpuClkId u8, sampleCount u8,
/// samples[16] { u64 cpuTime, u64 gpuTime } at +8. `None`: the GSP's own clock, GSP-RM answers.
#[inline(never)]
pub(crate) fn time_correlation(g: &mut Ga10xGpu, p: &mut [u8]) -> Option<u32> {
    if p.len() < 264 {
        return Some(ST_INVALID_ARGUMENT);
    }
    let (id, n) = (p[0], usize::from(p[1]));
    if id >> 4 == 1 {
        return None;
    }
    if id >> 4 != 0 || n > 16 {
        return Some(ST_INVALID_ARGUMENT);
    }
    let clock = match id & 0xf {
        1 => 1, // OSTIME: microseconds since the epoch
        2 => 2, // TSC
        3 => 3, // PLATFORM_API: CLOCK_MONOTONIC_RAW, ns
        _ => return Some(ST_NOT_SUPPORTED),
    };
    for i in 0..n {
        let o = 8 + 16 * i;
        if clock == 3 {
            // the GPU time between two CPU reads, the pair with the shortest gap of three
            let r = g.mem.regs;
            let (mut best, mut cpu, mut gpu) = (u64::MAX, 0u64, 0u64);
            for _ in 0..3 {
                let hi = r.rd(0x9410);
                let a = unsafe { nv_rs_os_cpu_clock(3) };
                let lo = r.rd(0x9400);
                let b = unsafe { nv_rs_os_cpu_clock(3) };
                if r.rd(0x9410) != hi || b < a {
                    continue;
                }
                if b - a < best {
                    best = b - a;
                    cpu = a + (b - a) / 2;
                    gpu = u64::from(hi) << 32 | u64::from(lo);
                }
            }
            if best == u64::MAX {
                cpu = unsafe { nv_rs_os_cpu_clock(3) };
                gpu = ptimer(g);
            }
            let _ = fw::wr64(p, o, cpu);
            let _ = fw::wr64(p, o + 8, gpu);
        } else {
            let _ = fw::wr64(p, o, unsafe { nv_rs_os_cpu_clock(clock) });
            let _ = fw::wr64(p, o + 8, ptimer(g));
        }
    }
    Some(0)
}

// ---- the R620 session (GSP-RM 620, Ada) ----
//
// The same objects with 620's parameter blocks (`nv_rs_core::gpu::gsp_objects`): channel groups with CPU-RM's TSG id,
// context shares with `kctxshareInitCommon`'s VEID choice, 376-byte channels, context buffers sized from GSP-RM's
// context-buffer info and the subcontext headers, the golden context on ADA_A, and the controls CPU-RM answers. The
// caller ran `Ga10xGpu::r620_prepare` first.

/// `NV_VASPACE_ALLOCATION_FLAGS_PTETABLE_HEAP_MANAGED` (nvos.h:3186): the golden channel's VA space
/// (kernel_graphics.c:2325-2330).
const GOLD_VAS_FLAGS_620: u32 = 1 << 13;
/// Where the golden VA space's buffers start: above GSP-RM's server range ([4 GiB, 4.5 GiB)), as the GA10x layer saw
/// NVIDIA's kernel side place them.
const GOLD_VA_BASE: u64 = 0x1_2002_0000;
/// `ADA_A`, the 3D class `kgraphicsCreateGoldenImageChannel` allocates on AD10x (kernel_graphics.c:2142-2595).
const GOLD_3D_CLASS_620: u32 = 0xc997;
/// `AMPERE_CHANNEL_GPFIFO_A`, `kfifoGetChannelClassId` on AD10x.
const GOLD_CHANNEL_CLASS_620: u32 = 0xc56f;

/// MAIN (with the per-subcontext headers), PM and PATCH of one R620 channel group, from GSP-RM's context-buffer info
/// (`kgrctxAllocMainCtxBuffer` / `kgrctxAllocPmBuffer` / `kgrctxAllocPatchBuffer`, kernel_graphics_context.c:
/// 1119-1380): never GA102's sizes on an AD102.
fn r620_ctx_sizes(g: &Ga10xGpu) -> [u64; 3] {
    [
        objabi::main_ctx_buffer_size(g.gr_size[objabi::ctx_engine::GRAPHICS], g.max_subctx),
        fw::align_up(
            u64::from(g.gr_size[objabi::ctx_engine::GRAPHICS_PM]),
            0x1000,
        ),
        fw::align_up(
            u64::from(g.gr_size[objabi::ctx_engine::GRAPHICS_PATCH]),
            0x1000,
        ),
    ]
}

/// The context-buffer info entry of a global buffer by PROMOTE_CTX id (`GR_ENGINE_IDS` index).
fn global_engine(id: usize) -> usize {
    match id {
        3 => objabi::ctx_engine::GRAPHICS_BUNDLE_CB,
        4 => objabi::ctx_engine::GRAPHICS_PAGEPOOL_GLOBAL,
        5 => objabi::ctx_engine::GRAPHICS_ATTRIBUTE_CB,
        6 => objabi::ctx_engine::GRAPHICS_RTV_CB_GLOBAL,
        9 => objabi::ctx_engine::GRAPHICS_FECS_EVENT,
        _ => objabi::ctx_engine::GRAPHICS_PRIV_ACCESS_MAP,
    }
}

/// The alignment a global buffer is allocated and mapped with: GSP-RM's, at least the 4 KiB page
/// (`kgrctxFillCtxBufferInfo`, kernel_graphics_context.c:437-442).
fn global_align(g: &Ga10xGpu, id: usize) -> u64 {
    u64::from(g.gr_align[global_engine(id)]).max(0x1000)
}

/// `KEPLER_CHANNEL_GROUP_A` on GSP-RM 620 (`kchangrpapiConstruct`, kernel_channel_group_api.c:50-560): the method
/// buffer size from `CE_GET_FAULT_METHOD_BUFFER_SIZE`, a TSG id from 1, the 32-byte parameters with
/// TSG_ID | TSG_ID_VALID, the alloc, then two method buffers in cached system memory promoted with
/// `NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS` (alignment 1, the GPU's view of the pages).
#[inline(never)]
pub(crate) fn tsg_alloc_620(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    params: &[u8],
) -> Result<u32, i32> {
    let slot = g
        .objs
        .tsg
        .iter()
        .position(|t| t.handle == 0)
        .ok_or(ENOSPC)?;
    let mut size = [0u8; 4];
    let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
    let st = g.rm_control(ic, is, 0x2080_2a08, &mut size)?;
    let size = u32::from_le_bytes(size);
    if st != 0 || size == 0 || size > 0x4_0000 {
        return Ok(if st != 0 { st } else { ST_INVALID_STATE });
    }
    let Some(grp) = g.objs.free_tsg_id() else {
        return Ok(ST_NO_FREE_FIFOS);
    };
    let mut p = [0u8; objabi::TSG_ALLOC_PARAMS_620];
    objabi::encode_tsg_alloc_620(&mut p, params, grp).map_err(|_| EINVAL)?;
    let st = g.rm_alloc(client, parent, object, 0xa06c, &mut p)?;
    if st != 0 || route_trace() {
        ga10x_gsp::note(
            g.pci,
            b"R620 channel group (handle, TSG id, engine, status)\0",
            u64::from(object),
            u64::from(grp),
            u64::from(objabi::tsg_engine_type(params)),
            u64::from(st),
        );
    }
    if st != 0 {
        return Ok(st);
    }
    g.objs.tsg_id_set(grp, true);
    {
        let t = &mut g.objs.tsg[slot];
        t.client = client;
        t.handle = object;
        t.engine = objabi::tsg_engine_type(params);
        t.vas = if params.len() >= 12 {
            fw::rd32(params, 8).unwrap_or(0)
        } else {
            0
        };
        t.mthd_size = size;
        t.mthd = [0; 2];
        t.ctx_promoted = false;
        t.ctx = [0; 3];
        t.ctx_size = [0; 3];
        t.subctx = 0;
        t.grp_id = grp;
    }
    let mut r = Ok(0u32);
    for i in 0..2 {
        match g.sys.alloc(u64::from(size)) {
            Ok(a) => g.objs.tsg[slot].mthd[i] = a,
            Err(_) => r = Ok(ST_NO_MEMORY),
        }
    }
    if r == Ok(0) {
        let t = g.objs.tsg[slot];
        let buffers = [0, 1].map(|i| MemDescParams {
            base: t.mthd[i],
            size: u64::from(size),
            address_space: ADDR_SYSMEM,
            cache_attrib: 0, // NV_MEMORY_CACHED
        });
        let mut p = nv_rs_core::gpu::gsp_rpc::promote_fault_method_buffers_params(&buffers);
        r = g.rm_control(client, object, 0xa06c_010a, &mut p);
    }
    match r {
        Ok(0) => Ok(0),
        other => {
            let freed = g.rm_free(client, parent, object);
            if freed == Ok(0) {
                tsg_release(g, slot);
            }
            other
        }
    }
}

/// `FERMI_CONTEXT_SHARE_A` on GSP-RM 620: the VEID `kctxshareInitCommon` picks (every flag value as stock handles it,
/// `gsp_objects::choose_subctx`), written into the client's parameters, then the 16-byte alloc. The client gets the
/// subctxId back (with the ASYNC_PREFER_LOWER success bit when it asked for that).
#[inline(never)]
pub(crate) fn ctxshare_alloc_620(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    let t = g.objs.tsg(client, parent).ok_or(EINVAL)?;
    let slot = g
        .objs
        .share
        .iter()
        .position(|s| s.handle == 0)
        .ok_or(ENOSPC)?;
    if params.len() < 12 {
        return Err(EINVAL);
    }
    let flags = fw::rd32(params, objabi::CTXSHARE_FLAGS_OFFSET).unwrap_or(0);
    let requested = fw::rd32(params, objabi::CTXSHARE_SUBCTX_ID_OFFSET).unwrap_or(0);
    let max = if g.max_subctx != 0 {
        g.max_subctx
    } else {
        objabi::MAX_SUBCONTEXTS
    };
    let (veid, field) = match objabi::choose_subctx(g.objs.tsg[t].subctx, max, flags, requested) {
        Ok(v) => v,
        Err(st) => return Ok(st.0),
    };
    let mut p = [0u8; objabi::CTXSHARE_ALLOC_PARAMS_620];
    objabi::encode_ctxshare_alloc_620(&mut p, params, field).map_err(|_| EINVAL)?;
    let st = g.rm_alloc(client, parent, object, 0x9067, &mut p)?;
    if st == 0 {
        g.objs.tsg[t].subctx |= 1 << veid;
        g.objs.share[slot] = Share {
            client,
            handle: object,
            tsg: parent,
            id: veid,
            vas: fw::rd32(params, 0).unwrap_or(0),
        };
        fw::wr32(params, objabi::CTXSHARE_SUBCTX_ID_OFFSET, field).map_err(|_| EINVAL)?;
    }
    Ok(st)
}

/// A channel on GSP-RM 620 (`kchannelConstruct` + `_kchannelSendChannelAllocRpc`): supports both TSG-parented
/// channels and standalone Device-parented channels (NVDEC/NVENC/NVJPG/OFA/non-TSG, wrapped in an `internal_tsg`
/// per `kernel_channel.c:375-428, 2818-2828` with their own fault method buffer and Device-default VA space when
/// `hVASpace == 0`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn channel_alloc_620(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    user: &mut [u8],
    (userd, userd_token): (MemDescParams, u64),
    err: Option<(MemDescParams, u64, bool)>,
    err_mem_handle: u32,
    err_size: u64,
    ecc: Option<(MemDescParams, u64)>,
    dev_space_id: u64,
) -> Result<u32, i32> {
    use objabi::channel_620 as c;
    let tsg_idx = g.objs.tsg(client, parent);
    let slot = g
        .objs
        .chan
        .iter()
        .position(|c| c.handle == 0)
        .ok_or(ENOSPC)?;
    let Some(chid) = g.objs.free_chid(CHID_MIN) else {
        return Ok(ST_NO_FREE_FIFOS);
    };
    let chid = chid as u32;
    let runqueue = objabi::channel_runqueue(user) as usize;
    let h_ctxshare = fw::rd32(user, c::H_CONTEXT_SHARE).unwrap_or(0);
    let h_vaspace = fw::rd32(user, c::H_VA_SPACE).unwrap_or(0);
    if tsg_idx.is_none() && h_ctxshare != 0 {
        // Non-TSG channels cannot use a context share (`kernel_channel.c:385-388`)
        return Ok(ST_INVALID_ARGUMENT);
    }
    let mut chan_vas = h_vaspace;
    let mut override_vas = 0u32;
    if tsg_idx.is_none() && h_vaspace == 0 {
        let (st, gsp_vas) = ensure_device_vas_kernel_side(g, client, parent, dev_space_id)?;
        if st != 0 {
            return Ok(st);
        }
        override_vas = gsp_vas;
        chan_vas = parent;
    }
    let (mthd_pa, mthd_size, own_mthd, own_tsg_id, internal_tsg, chan_engine) = match tsg_idx {
        Some(t) => {
            let tsg = g.objs.tsg[t];
            if tsg.mthd[runqueue] == 0 {
                return Ok(ST_INVALID_STATE);
            }
            (
                tsg.mthd[runqueue],
                tsg.mthd_size,
                0u64,
                0u32,
                None,
                tsg.engine,
            )
        }
        None => {
            let mut sz_bytes = [0u8; 4];
            let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
            let st = g.rm_control(ic, is, 0x2080_2a08, &mut sz_bytes)?;
            let sz = u32::from_le_bytes(sz_bytes);
            if st != 0 || sz == 0 || sz > 0x4_0000 {
                return Ok(if st != 0 { st } else { ST_INVALID_STATE });
            }
            let Some(grp) = g.objs.free_tsg_id() else {
                return Ok(ST_NO_FREE_FIFOS);
            };
            let m = g.sys.alloc(u64::from(sz))?;
            let eng = fw::rd32(user, c::ENGINE_TYPE).unwrap_or(0);
            let tsg_handle = 0x5a00_0000u32 | (chid & 0xfff);
            (m, sz, m, grp, Some((tsg_handle, grp)), eng)
        }
    };
    let inst = match g.mem.alloc(0x1000, 0x1000) {
        Some(a) => a,
        None => {
            if own_mthd != 0 {
                g.sys.free(own_mthd, u64::from(mthd_size));
            }
            return Err(ENOMEM);
        }
    };
    let instance = MemDescParams {
        base: inst,
        size: 0x1000,
        address_space: ADDR_FBMEM,
        cache_attrib: 1, // NV_MEMORY_UNCACHED
    };
    let admin = unsafe { nv_rs_os_capable_admin() };
    let inputs = objabi::ChannelInputs {
        chid,
        instance,
        ramfc: MemDescParams {
            size: 0x200,
            ..instance
        },
        userd,
        mthdbuf: MemDescParams {
            base: mthd_pa,
            size: u64::from(mthd_size),
            address_space: ADDR_SYSMEM,
            cache_attrib: 0,
        },
        error_notifier: err.map(|(m, _, _)| m),
        error_notifier_ctxdma: err.is_some_and(|(_, _, ctxdma)| ctxdma),
        ecc_error_notifier: ecc.map(|(m, _)| m),
        privilege: if admin {
            objabi::PRIVILEGE_ADMIN
        } else {
            objabi::PRIVILEGE_USER
        },
        process_id: unsafe { nv_rs_os_tgid() },
        internal_tsg,
    };
    let mut pb = match crate::ga10x_mem::params(c::SIZE) {
        Ok(pb) => pb,
        Err(e) => {
            g.mem.free(inst, 0x1000);
            if own_mthd != 0 {
                g.sys.free(own_mthd, u64::from(mthd_size));
            }
            return Err(e);
        }
    };
    let p = &mut pb.get()[..c::SIZE];
    if objabi::encode_channel_alloc_620(p, user, &inputs).is_err() {
        g.mem.free(inst, 0x1000);
        if own_mthd != 0 {
            g.sys.free(own_mthd, u64::from(mthd_size));
        }
        return Ok(ST_INVALID_ARGUMENT);
    }
    if override_vas != 0 && fw::wr32(p, c::H_VA_SPACE, override_vas).is_err() {
        g.mem.free(inst, 0x1000);
        if own_mthd != 0 {
            g.sys.free(own_mthd, u64::from(mthd_size));
        }
        return Ok(ST_INVALID_ARGUMENT);
    }
    let st = match g.rm_alloc(client, parent, object, class, p) {
        Ok(st) => st,
        Err(err) => {
            g.mem.free(inst, 0x1000);
            if own_mthd != 0 {
                g.sys.free(own_mthd, u64::from(mthd_size));
            }
            return Err(err);
        }
    };
    if st != 0 || route_trace() {
        ga10x_gsp::note(
            g.pci,
            b"R620 channel (handle, ChID, runqueue, status)\0",
            u64::from(object),
            u64::from(chid),
            runqueue as u64,
            u64::from(st),
        );
    }
    if st != 0 {
        g.mem.free(inst, 0x1000);
        if own_mthd != 0 {
            g.sys.free(own_mthd, u64::from(mthd_size));
        }
        return Ok(st);
    }
    if own_tsg_id != 0 {
        g.objs.tsg_id_set(own_tsg_id, true);
    }
    {
        let ch = &mut g.objs.chan[slot];
        ch.client = client;
        ch.handle = object;
        ch.parent = parent;
        ch.tsg = if tsg_idx.is_some() { parent } else { 0 };
        ch.engine = chan_engine;
        ch.vas = chan_vas;
        ch.chid = chid;
        ch.inst = inst;
        ch.own_mthd = own_mthd;
        ch.own_mthd_size = if own_mthd != 0 { mthd_size } else { 0 };
        ch.own_tsg_id = own_tsg_id;
        ch.flcn_ctx_pa = 0;
        ch.flcn_ctx_va = 0;
        ch.flcn_ctx_size = 0;
        ch.err = err.map_or(0, |(_, token, _)| token);
        ch.err_vram = err.is_some_and(|(m, token, _)| token == 0 && m.address_space == ADDR_FBMEM);
        ch.err_pa = if ch.err_vram {
            err.map_or(0, |(m, _, _)| m.base)
        } else {
            0
        };
        ch.userd_mem = fw::rd32(user, c::H_USERD_MEMORY).unwrap_or(0);
        ch.err_mem = if err.is_some() { err_mem_handle } else { 0 };
        // `kchannelConstruct` makes the channel a dependant of its error and ECC contexts (kernel_channel.c:565-600):
        // the memory cannot go before the channel. Here the channel holds a use of each system-memory allocation
        // instead, so that the pages GSP-RM writes outlive every order of frees (dropped by `chan_unpin`).
        ch.ecc_mem = if ecc.is_some() {
            fw::rd32(user, c::H_OBJECT_ECC_ERROR).unwrap_or(0)
        } else {
            0
        };
        let tokens = [
            userd_token,
            err.map_or(0, |(_, token, _)| token),
            ecc.map_or(0, |(_, token)| token),
        ];
        for (pin, token) in ch.pins.iter_mut().zip(tokens) {
            *pin = if token != 0 && unsafe { nv_rs_rmapi_os_get_pages(token) } == 0 {
                token
            } else {
                0
            };
        }
        ch.runqueue = runqueue as u8;
        ch.share = h_ctxshare;
        ch.err_size = if err.is_some() { err_size } else { 0 };
        ch.notif_index = objabi::NOTIFICATION_WORK_SUBMIT_TOKEN as u32;
    }
    g.objs.chid_set(chid as usize, true);
    g.next_cid = g.next_cid.wrapping_add(1).max(1);
    g.objs.chan[slot].cid = g.next_cid;
    let _ = fw::wr32(user, c::CID, g.next_cid);
    Ok(0)
}

/// A GR (compute / 3D) object on GSP-RM 620 (`_kgrAlloc`, kernel_graphics_object.c:173-240): the golden context once
/// per session, then at the channel group's first GR object its context buffers (MAIN with the subcontext headers,
/// PM, PATCH; zeroed video memory) and PROMOTE_CTX of their physical copies with bInitialize | bNonmapped
/// (`kgrobjGetPromoteIds_FWCLIENT`'s non-3D list, kernel_graphics_object.c:595-602; the GPU's FECS event buffer and
/// priv access maps the first time), the VAs being UVM's (`bind_channel`); only then the GSP_RM_ALLOC of the object.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gr_object_alloc_620(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    let c = g.objs.chan(client, parent).ok_or(EINVAL)?;
    let tsg_handle = g.objs.chan[c].tsg;
    let t = g.objs.tsg(client, tsg_handle).ok_or(EINVAL)?;
    let slot = g
        .objs
        .obj
        .iter()
        .position(|o| o.handle == 0)
        .ok_or(ENOSPC)?;
    if !g.golden_done || g.golden_held.held {
        if let Err(e) = golden_620(g) {
            ga10x_gsp::error(g.pci, b"R620 golden context (error)\0", e as u64, 0, 0, 0);
            return Ok(if e == ENOMEM {
                ST_NO_MEMORY
            } else {
                ST_INVALID_STATE
            });
        }
    }
    if !g.objs.tsg[t].ctx_promoted {
        let sizes = r620_ctx_sizes(g);
        let mut pa = [0u64; 3];
        for k in 0..3 {
            if sizes[k] == 0 {
                continue;
            }
            match g.mem.alloc(sizes[k], 0x1000) {
                Some(a) => pa[k] = a,
                None => {
                    for (a, sz) in pa.into_iter().zip(sizes) {
                        if a != 0 {
                            g.mem.free(a, sz);
                        }
                    }
                    return Ok(ST_NO_MEMORY);
                }
            }
        }
        // the entries go straight into the (heap) parameter block: no entry array on the stack
        let mut pb = match crate::ga10x_mem::params(objabi::PROMOTE_CTX_PARAMS) {
            Ok(pb) => pb,
            Err(e) => {
                for (a, sz) in pa.into_iter().zip(sizes) {
                    if a != 0 {
                        g.mem.free(a, sz);
                    }
                }
                return Err(e);
            }
        };
        let p = &mut pb.get()[..objabi::PROMOTE_CTX_PARAMS];
        fw::zero(p);
        let mut n = 0usize;
        let mut enc = Ok(());
        for (k, id) in [buffer_id::MAIN, buffer_id::PM, buffer_id::PATCH]
            .into_iter()
            .enumerate()
        {
            if pa[k] != 0 {
                enc = enc.and(objabi::encode_promote_entry(
                    p,
                    n,
                    &PromoteEntry::initialize(id, pa[k], sizes[k], false),
                ));
                n += 1;
            }
        }
        if !g.gr_global_init {
            for id in [
                buffer_id::FECS_EVENT,
                buffer_id::PRIV_ACCESS_MAP,
                buffer_id::UNRESTRICTED_PRIV_ACCESS_MAP,
            ] {
                let (gpa, gsz) = (g.gr_global_pa[id as usize], g.gr_global_size[id as usize]);
                if gpa != 0 {
                    let e = PromoteEntry::initialize(id, gpa, gsz, id == buffer_id::FECS_EVENT);
                    enc = enc.and(objabi::encode_promote_entry(p, n, &e));
                    n += 1;
                }
            }
        }
        let st = match enc.and(objabi::encode_promote_header(
            p,
            objabi::ENGINE_GR0,
            client,
            parent,
            n,
        )) {
            Ok(()) => g.rm_control(client, subdevice, objabi::PROMOTE_CTX_CMD, p),
            Err(_) => Ok(ST_INVALID_ARGUMENT),
        };
        if st != Ok(0) || route_trace() {
            ga10x_gsp::note(
                g.pci,
                b"R620 GR context promote (channel, MAIN bytes, entries, status)\0",
                u64::from(parent),
                sizes[0],
                n as u64,
                u64::from(*st.as_ref().unwrap_or(&u32::MAX)),
            );
        }
        if st != Ok(0) {
            for (a, sz) in pa.into_iter().zip(sizes) {
                if a != 0 {
                    g.mem.free(a, sz);
                }
            }
            return st;
        }
        g.gr_global_init = true;
        let tg = &mut g.objs.tsg[t];
        tg.ctx_promoted = true;
        tg.ctx = pa;
        tg.ctx_size = sizes;
    }
    let st = g.rm_alloc(client, parent, object, class, params)?;
    if st == 0 {
        g.objs.obj[slot] = EngObj {
            client,
            handle: object,
            channel: parent,
            class,
            engine: objabi::ENGINE_GR0,
        };
    }
    Ok(st)
}

/// A media engine object (AD102 NVDEC `0xc9b0`, NVENC `0xc9b7`, NVJPG `0xc9d1`, OFA `0xc9fa`)
/// on GSP-RM 620 (`nvdecctxConstructHal_KERNEL` / `msencctxConstructHal_KERNEL` -> `kflcnAllocContext_IMPL`,
/// `kernel_falcon.c:210-303`): promotes the falcon context buffer, allocates the object in GSP-RM, and records
/// it in `g.objs.obj` so `NV906F_CTRL_CMD_GET_CLASS_ENGINEID` (`0x906f_0101`) answers `(class, eng_type)`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn media_object_alloc_620(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    let c = g.objs.chan(client, parent).ok_or(EINVAL)?;
    let slot = g
        .objs
        .obj
        .iter()
        .position(|o| o.handle == 0)
        .ok_or(ENOSPC)?;
    let ch = g.objs.chan[c];
    let mut eng_type = chan_nv2080_engine(g, &ch);
    if eng_type == 1 {
        let fb = media_class_fallback_engine(class, params);
        if fb != 0 {
            eng_type = fb;
        }
    }
    let st = promote_falcon_ctx(g, c, client, subdevice, parent, eng_type)?;
    if st != 0 {
        return Ok(st);
    }
    let st = g.rm_alloc(client, parent, object, class, params)?;
    if st != 0 || route_trace() {
        ga10x_gsp::note(
            g.pci,
            b"R620 media object (handle, class, engine, status)\0",
            u64::from(object),
            u64::from(class),
            u64::from(eng_type),
            u64::from(st),
        );
    }
    if st == 0 {
        g.objs.obj[slot] = EngObj {
            client,
            handle: object,
            channel: parent,
            class,
            engine: eng_type,
        };
    }
    Ok(st)
}

/// A copy object on GSP-RM 620. Its engine, for `GET_CLASS_ENGINEID`: on a GR channel the GR engine's partner for the
/// channel's runqueue (`chandesConstruct`, channel_descendant.c:131-145), else the channel/group's engine.
#[inline(never)]
pub(crate) fn ce_object_alloc_620(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    let c = g.objs.chan(client, parent).ok_or(EINVAL)?;
    let ch = g.objs.chan[c];
    let slot = g
        .objs
        .obj
        .iter()
        .position(|o| o.handle == 0)
        .ok_or(ENOSPC)?;
    let tsg_engine = chan_nv2080_engine(g, &ch);
    let engine = if (1..=8).contains(&tsg_engine) {
        // A copy object on a GR channel needs exactly one GRCE partner (channel_descendant.c:142-143); stock fails
        // before GSP-RM sees the object.
        match objabi::grce_partner(&g.engines[..g.num_engines], tsg_engine, u32::from(ch.runqueue)) {
            Some(engine) => engine,
            None => return Ok(ST_INVALID_STATE),
        }
    } else {
        tsg_engine
    };
    let st = g.rm_alloc(client, parent, object, class, params)?;
    if st == 0 {
        g.objs.obj[slot] = EngObj {
            client,
            handle: object,
            channel: parent,
            class,
            engine,
        };
    }
    Ok(st)
}

/// `NV906F_CTRL_CMD_GET_CLASS_ENGINEID` on an R620 channel (`kchannelCtrlCmdGetClassEngineid`,
/// kernel_channel.c:2946-3010): `Err(status)` as stock fails it (hObject 0 or not a child of the channel:
/// OBJECT_NOT_FOUND; the client handle: INVALID_ARGUMENT).
#[inline(never)]
pub(crate) fn class_engine_id_620(
    g: &mut Ga10xGpu,
    client: u32,
    channel: u32,
    object: u32,
) -> Result<(u32, u32), u32> {
    if object == 0 {
        return Err(ST_OBJECT_NOT_FOUND);
    }
    if object == client {
        return Err(ST_INVALID_ARGUMENT);
    }
    let o = g.objs.eng_obj(client, object).ok_or(ST_OBJECT_NOT_FOUND)?;
    let o = g.objs.obj[o];
    if o.channel != channel {
        return Err(ST_OBJECT_NOT_FOUND);
    }
    Ok((o.class, o.engine))
}

/// `NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN` on GSP-RM 620 (`kfifoGenerateWorkSubmitTokenHal_GA100`, then
/// `kchannelNotifyWorkSubmitToken`): RUNLIST_ID of the channel group's engine | ChID; the token also goes into the
/// error notifier's work-submit `NvNotification` (slot 1 unless SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX moved it) as
/// `notifyFillNvNotification` writes it (time high word first), the status last. `Err`: the runlist is unknown
/// (stock: INVALID_STATE).
#[inline(never)]
pub(crate) fn work_submit_token_620(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
) -> Result<u32, u32> {
    let c = g.objs.chan(client, object).ok_or(ST_INVALID_STATE)?;
    let ch = g.objs.chan[c];
    let nv2080_eng = chan_nv2080_engine(g, &ch);
    let engine = fw::nv2080_to_rm_engine_type(nv2080_eng) as usize;
    if engine >= g.runlist.len() || !g.runlist_valid[engine] {
        return Err(ST_INVALID_STATE);
    }
    let token = objabi::work_submit_token(u32::from(g.runlist[engine]), ch.chid);
    // `kchannelUpdateNotifierMem` (kernel_channel.c:1827-1863): the channel's work-submit slot, left alone when the
    // notifier is too small for it ("so as not to regress older clients")
    let at = u64::from(ch.notif_index) * objabi::NV_NOTIFICATION_BYTES as u64;
    if ch.err_size >= at + objabi::NV_NOTIFICATION_BYTES as u64 {
        if ch.err != 0 {
            let rec = objabi::nv_notification(ptimer(g), token, 0, objabi::WORK_SUBMIT_TOKEN_STATUS);
            unsafe {
                nv_rs_rmapi_os_kernel_write(ch.err, at, rec.as_ptr(), 14);
                core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
                nv_rs_rmapi_os_kernel_write(ch.err, at + 14, rec.as_ptr().add(14), 2);
            }
        } else if ch.err_vram
            && ch.err_pa != 0
            && ch.err_pa & 3 == 0
            && let Some(base) = ch.err_pa.checked_add(at)
            && base.checked_add(16).is_some()
        {
            let rec = objabi::nv_notification(ptimer(g), token, 0, objabi::WORK_SUBMIT_TOKEN_STATUS);
            g.mem.wr32(base, fw::rd32(&rec, 0).unwrap_or(0));
            g.mem.wr32(base + 4, fw::rd32(&rec, 4).unwrap_or(0));
            g.mem.wr32(base + 8, fw::rd32(&rec, 8).unwrap_or(0));
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            g.mem.wr32(base + 12, fw::rd32(&rec, 12).unwrap_or(0));
        }
    }
    Ok(token)
}

/// Records the bound `NV2080_ENGINE_TYPE` on a standalone channel after `NVA06F_CTRL_CMD_BIND`
/// (`0xa06f_0104`) succeeds (`kchannelBindToRunlist_IMPL`, `kernel_channel.c:2871-2914`).
pub(crate) fn channel_bind_engine(
    g: &mut Ga10xGpu,
    client: u32,
    channel: u32,
    nv2080_eng: u32,
) {
    if nv2080_eng == 0 {
        return;
    }
    if let Some(c) = g.objs.chan(client, channel)
        && g.objs.chan[c].engine == 0
    {
        g.objs.chan[c].engine = nv2080_eng;
    }
}

/// `NVA06F_CTRL_CMD_GET_CONTEXT_ID` on an R620 channel: CPU-RM's cid of it, the one its allocation returned
/// (`kchannelCtrlCmdGetContextId`, kernel_channel.c:2935-2943). GSP-RM's own channel has a cid of GSP-RM's counter.
pub(crate) fn context_id_620(g: &mut Ga10xGpu, client: u32, channel: u32) -> Result<u32, u32> {
    let c = g.objs.chan(client, channel).ok_or(ST_INVALID_STATE)?;
    Ok(g.objs.chan[c].cid)
}

/// `NVC36F_CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX` on an R620 channel: CPU-RM keeps the slot itself, no RPC
/// (kernel_channel.c:3388-3413), after `kchannelUpdateWorkSubmitTokenNotifIndex`'s checks against the error notifier
/// (`gsp_objects::work_submit_notif_index`); [`work_submit_token_620`] writes the token there from now on.
pub(crate) fn set_work_submit_notif_index_620(
    g: &mut Ga10xGpu,
    client: u32,
    channel: u32,
    index: u32,
) -> Result<(), u32> {
    let c = g.objs.chan(client, channel).ok_or(ST_INVALID_STATE)?;
    let ch = &mut g.objs.chan[c];
    let length = (ch.err_mem != 0).then_some(ch.err_size);
    ch.notif_index = objabi::work_submit_notif_index(index, length)?;
    Ok(())
}

/// `NVA06F_CTRL_CMD_SET_ERROR_NOTIFIER` on an R620 channel (`kchannelCtrlCmdSetErrorNotifier`, kernel_channel.c:
/// 3161-3186 -> `krcErrorSetNotifier`, kernel_rc_notification.c:235-345): slot 0 of the error notifier of the channel,
/// or with `each_in_group` of every channel of its group (Ada has subcontexts), gets ROBUST_CHANNEL_GR_EXCEPTION, the
/// channel's engine (its group's, kernel_channel.c:805) and status 0xffff, written by CPU-RM, no RPC. A listed
/// channel without an error notifier ends it with OBJECT_NOT_FOUND (`memGetByHandleAndDevice` of handle 0), as stock
/// stops at the first channel that fails. A notifier in video memory is not written, as on an RC
/// ([`write_rc_notifier_620`] writes system memory only).
pub(crate) fn set_error_notifier_620(
    g: &mut Ga10xGpu,
    client: u32,
    channel: u32,
    each_in_group: bool,
) -> Result<(), u32> {
    let c = g.objs.chan(client, channel).ok_or(ST_INVALID_STATE)?;
    let ch = g.objs.chan[c];
    let engine = chan_nv2080_engine(g, &ch);
    for i in 0..MAX_CHAN {
        let o = g.objs.chan[i];
        let listed = o.handle != 0
            && o.client == ch.client
            && if each_in_group && ch.tsg != 0 {
                o.tsg == ch.tsg
            } else {
                o.handle == ch.handle
            };
        if !listed {
            continue;
        }
        if o.err_mem == 0 {
            return Err(ST_OBJECT_NOT_FOUND);
        }
        write_rc_notifier_620(g, o.err, objabi::ROBUST_CHANNEL_GR_EXCEPTION, engine);
    }
    Ok(())
}

/// What `nvGpuOpsRetainChannel` reports of an R620 channel for UVM's fault handler (managed plan S3a; nothing reads it
/// yet): the instance block and its aperture (`nvGpuOpsGetChannelInstanceMemInfo`, nv_gpu_ops.c:10199-10233: the
/// channel's 4 KiB instance block, kernel-side video memory as [`channel_alloc_620`] gave it to GSP-RM, ADDR_FBMEM); the
/// ChID (:10510); the subcontext (`nvGpuOpsGetChannelSubctxInfo`, :10345-10404: a GR channel of a group that is not in
/// legacy mode, i.e. whose channels name a context share, kernel_channel.c:667-737, is in the subcontext of that share,
/// its VEID); the group's subcontext count (`kfifoChannelGroupGetLocalMaxSubcontext_GA100` -> `_GM107` ->
/// `kfifoGetMaxSubcontext_GV100`, kernel_fifo_ga100.c:121-144, kernel_fifo_gv100.c:181-208: 2 in legacy mode, else GR's
/// MAX_SUBCONTEXT_COUNT, kernel_fifo.c:2996-3009); the SMC VEID offset (`nvGpuOpsGetChannelSmcInfo`, :10305-10342: 0
/// without MIG); and the work-submit token (:10560-10572, `kfifoGenerateWorkSubmitTokenHal_GA100`: the channel group's
/// runlist | ChID, as [`work_submit_token_620`] computes it, without the notifier write that control also does; 0 when
/// the runlist is not known). `None`: not an R620 channel of a known group.
#[inline(never)]
pub(crate) fn channel_instance_620(
    g: &mut Ga10xGpu,
    client: u32,
    handle: u32,
) -> Option<nv_rs_core::uvm::va_space::ChannelInstance> {
    let c = g.objs.chan(client, handle)?;
    let ch = g.objs.chan[c];
    let engine = chan_nv2080_engine(g, &ch);
    let e = fw::nv2080_to_rm_engine_type(engine) as usize;
    let token = if e < g.runlist.len() && g.runlist_valid[e] {
        objabi::work_submit_token(u32::from(g.runlist[e]), ch.chid)
    } else {
        0
    };
    let legacy = ch.share == 0;
    let veid = if legacy || ch.tsg == 0 {
        None
    } else {
        g.objs
            .share
            .iter()
            .find(|s| {
                s.handle != 0 && s.client == client && s.handle == ch.share && s.tsg == ch.tsg
            })
            .map(|s| s.id)
    };
    let in_subctx = objabi::is_gr_engine(engine) && veid.is_some();
    Some(nv_rs_core::uvm::va_space::ChannelInstance {
        valid: true,
        base: ch.inst,
        sysmem: false,
        chid: ch.chid,
        in_subctx,
        subctx_id: if in_subctx { veid.unwrap_or(0) } else { 0 },
        tsg_max_subctx: if legacy { 2 } else { g.max_subctx },
        smc_ve_id_offset: 0,
        work_submit_token: token,
        gr: objabi::is_gr_engine(engine),
    })
}

/// The context buffers of an R620 channel for UVM and `GR_GET_CTX_BUFFER_SIZE`: MAIN, PM, PATCH of its group (4 KiB
/// alignment, `kgrctxAllocMainCtxBuffer` & co.) and the GPU's global buffers (GSP-RM's alignment) in `bufs`, with
/// their addresses in `pa` when given (bit 63: system memory). `(runlist, TSG id, count)`; count 0 before the group's
/// GR context exists (stock: `kgrctxFromKernelChannel` fails). `None`: not an R620 channel.
#[inline(never)]
pub(crate) fn channel_buffers_620(
    g: &mut Ga10xGpu,
    client: u32,
    handle: u32,
    bufs: &mut [CtxBuffer; 12],
    mut pa: Option<&mut [u64; 12]>,
) -> Option<(u32, u32, usize)> {
    let c = g.objs.chan(client, handle)?;
    let ch = g.objs.chan[c];
    let engine = fw::nv2080_to_rm_engine_type(chan_nv2080_engine(g, &ch)) as usize;
    let runlist = if engine < g.runlist.len() {
        u32::from(g.runlist[engine])
    } else {
        0
    };
    let Some(t) = (ch.tsg != 0).then(|| g.objs.tsg(client, ch.tsg)).flatten() else {
        return Some((runlist, ch.own_tsg_id, 0));
    };
    let tsg = g.objs.tsg[t];
    if !tsg.ctx_promoted {
        return Some((runlist, tsg.grp_id, 0));
    }
    let mut k = 0usize;
    for (i, id) in [buffer_id::MAIN, buffer_id::PM, buffer_id::PATCH]
        .into_iter()
        .enumerate()
    {
        if tsg.ctx[i] == 0 {
            continue;
        }
        bufs[k] = CtxBuffer {
            id,
            size: tsg.ctx_size[i],
            alignment: 0x1000,
        };
        if let Some(pa) = pa.as_deref_mut() {
            pa[k] = tsg.ctx[i];
        }
        k += 1;
    }
    for id in [3usize, 4, 5, 6, 9, 10, 11] {
        let addr = g.gr_global_pa[id];
        if addr == 0 || k >= bufs.len() {
            continue;
        }
        bufs[k] = CtxBuffer {
            id: id as u16,
            size: g.gr_global_size[id],
            alignment: global_align(g, id),
        };
        if let Some(pa) = pa.as_deref_mut() {
            pa[k] = addr | if id == 9 { 1 << 63 } else { 0 };
        }
        k += 1;
    }
    Some((runlist, tsg.grp_id, k))
}

/// The golden context on GSP-RM 620 (`kgraphicsCreateGoldenImageChannel`, kernel_graphics.c:2142-2595), as the GA10x
/// layer makes it ([`golden`]) with 620's channel parameters, the PTETABLE_HEAP_MANAGED VA space, an internal TSG id
/// for the bare channel (kernel_channel.c:375-428, 2818-2828), buffers sized from GSP-RM and laid out one after
/// another, and ADA_A.
#[inline(never)]
fn golden_620(g: &mut Ga10xGpu) -> Result<(), i32> {
    if g.golden_held.held {
        if g.rm_free(GOLD_CLIENT, 0, GOLD_CLIENT) != Ok(0) {
            return if g.golden_done {
                Ok(())
            } else {
                Err(ga10x_gsp::EBUSY)
            };
        }
        ga10x_gsp::note(
            g.pci,
            b"R620 golden: earlier client freed, its memory released\0",
            0,
            0,
            0,
            0,
        );
        let t = g.golden_held;
        g.golden_held.held = false;
        golden_release(g, t);
    }
    if g.golden_done {
        return Ok(());
    }
    let sizes = r620_ctx_sizes(g);
    let main = g.mem.alloc(sizes[0], 0x1000);
    let patch = g.mem.alloc(sizes[2], 0x1000);
    let inst = g.mem.alloc(0x1000, 0x1000);
    let userd = g.mem.alloc(0x1000, 0x1000);
    // the ChID is the golden channel's from here until GSP-RM confirmed its client's free (golden_release): stock
    // allocates a channel's ChID before the channel (kchannelAllocHwID_HAL, kernel_channel.c:884-900) and frees it
    // with the channel (kernel_channel.c:1353), so no other kernel channel (the VRAM scrubber's) can take it meanwhile
    let chid = objabi::kernel_chid(|c| g.objs.chid_used(c as usize));
    if let Some(chid) = chid {
        g.objs.chid_set(chid as usize, true);
    }
    let grp = g.objs.free_tsg_id();
    if let Some(grp) = grp {
        g.objs.tsg_id_set(grp, true);
    }
    if route_trace() {
        ga10x_gsp::note(
            g.pci,
            b"R620 golden: ChID and TSG id marked in use (ChID, TSG id)\0",
            u64::from(chid.unwrap_or(u32::MAX)),
            u64::from(grp.unwrap_or(u32::MAX)),
            0,
            0,
        );
    }
    let mut size = [0u8; 4];
    let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
    let st = g.rm_control(ic, is, 0x2080_2a08, &mut size);
    let size = u64::from(u32::from_le_bytes(size));
    let mthd = if size != 0 {
        g.sys.alloc(size).ok()
    } else {
        None
    };
    let mut client = false;
    let r = match (main, patch, inst, userd, chid, grp, st, mthd) {
        (
            Some(main),
            Some(patch),
            Some(inst),
            Some(userd),
            Some(chid),
            Some(grp),
            Ok(0),
            Some(mthd),
        ) => {
            let temps = GoldenBuffers {
                main,
                patch,
                inst,
                userd,
                mthd,
                mthd_size: size,
                sizes,
            };
            golden_run_620(g, &temps, chid, grp, &mut client)
        }
        _ => {
            ga10x_gsp::error(
                g.pci,
                b"R620 golden: setup (chid, TSG id, method buffer size)\0",
                u64::from(chid.unwrap_or(u32::MAX)),
                u64::from(grp.unwrap_or(u32::MAX)),
                size,
                0,
            );
            Err(ENOMEM)
        }
    };
    let t = GoldenTemps {
        held: false,
        vid: [
            main.unwrap_or(0),
            patch.unwrap_or(0),
            inst.unwrap_or(0),
            userd.unwrap_or(0),
        ],
        vid_size: [sizes[0], sizes[2], 0x1000, 0x1000],
        mthd: mthd.unwrap_or(0),
        mthd_size: size,
        tsg_id: grp.unwrap_or(0),
        chid: chid.unwrap_or(0),
    };
    if !client {
        golden_release(g, t);
    } else {
        let freed = g.rm_free(GOLD_CLIENT, 0, GOLD_CLIENT);
        if freed == Ok(0) {
            golden_release(g, t);
        } else {
            ga10x_gsp::error(
                g.pci,
                b"R620 golden: client free (status, error), its memory kept\0",
                u64::from(freed.unwrap_or(u32::MAX)),
                freed.err().unwrap_or(0) as u64,
                0,
                0,
            );
            g.golden_held = GoldenTemps { held: true, ..t };
        }
    }
    r
}

/// The golden attempt's own buffers.
struct GoldenBuffers {
    main: u64,
    patch: u64,
    inst: u64,
    userd: u64,
    mthd: u64,
    mthd_size: u64,
    sizes: [u64; 3],
}

#[inline(never)]
fn golden_run_620(
    g: &mut Ga10xGpu,
    b: &GoldenBuffers,
    chid: u32,
    grp: u32,
    client: &mut bool,
) -> Result<(), i32> {
    use objabi::channel_620 as c;
    let mut pb = crate::ga10x_mem::params(c::SIZE)?;
    let fail = |g: &Ga10xGpu, what: &'static [u8], st: u32| {
        ga10x_gsp::error(g.pci, what, u64::from(st), 0, 0, 0);
        Err(ga10x_gsp::EIO)
    };
    {
        // NV0000_ALLOC_PARAMETERS: hClient, processID (120 bytes)
        let p = &mut pb.get()[..120];
        fw::zero(p);
        fw::wr32(p, 0, GOLD_CLIENT).map_err(|_| EINVAL)?;
        fw::wr32(p, 4, u32::MAX).map_err(|_| EINVAL)?;
        *client = true;
        let st = g.rm_alloc(GOLD_CLIENT, 0, GOLD_CLIENT, 0, p)?;
        if st != 0 {
            *client = false;
            return fail(g, b"R620 golden: client (status)\0", st);
        }
    }
    for (parent, object, class, len, flags) in [
        (GOLD_CLIENT, GOLD_DEVICE, 0x80u32, 0x38usize, 0u32),
        (GOLD_DEVICE, GOLD_SUBDEV, 0x2080, 4, 0),
        (GOLD_DEVICE, GOLD_VAS, 0x90f1, 0x38, GOLD_VAS_FLAGS_620),
    ] {
        let p = &mut pb.get()[..len];
        fw::zero(p);
        if class == 0x90f1 {
            fw::wr32(p, 4, flags).map_err(|_| EINVAL)?;
        }
        let st = g.rm_alloc(GOLD_CLIENT, parent, object, class, p)?;
        if st != 0 {
            return fail(
                g,
                b"R620 golden: device / subdevice / VA space (status)\0",
                st,
            );
        }
    }
    let (st, root) = vas_kernel_side(g, GOLD_CLIENT, GOLD_VAS)?;
    if st != 0 {
        return fail(g, b"R620 golden: VA space directories (status)\0", st);
    }
    vas_mark_walk(g, GOLD_CLIENT, GOLD_VAS);
    // the buffers one after another above GSP-RM's range, each at its alignment (64 KiB at least); the priv access
    // map is promoted unmapped, as NVIDIA's kernel side sent it on GA102
    const IDS: [u16; 9] = [buffer_id::MAIN, buffer_id::PATCH, 3, 4, 5, 6, 9, 10, 11];
    // the PROMOTE_CTX entries go straight into their own (heap) parameter block
    let mut promote = crate::ga10x_mem::params(objabi::PROMOTE_CTX_PARAMS)?;
    let pp = &mut promote.get()[..objabi::PROMOTE_CTX_PARAMS];
    fw::zero(pp);
    let mut n = 0usize;
    let mut va = GOLD_VA_BASE;
    // the mapping loop's bracket (with the kernel log's timestamps): how long it takes, and how much it maps
    if route_trace() {
        ga10x_gsp::note(
            g.pci,
            b"R620 golden: mapping the buffers (VA from, root)\0",
            va,
            root,
            0,
            0,
        );
    }
    let mut mapped = 0u64;
    for &id in IDS.iter() {
        let (pa, size, sys, align) = match id {
            buffer_id::MAIN => (b.main, b.sizes[0], false, 0x1000),
            buffer_id::PATCH => (b.patch, b.sizes[2], false, 0x1000),
            buffer_id::PRIV_ACCESS_MAP => (g.gr_global_pa[10], g.gr_global_size[10], false, 0),
            id => {
                let i = id as usize;
                (
                    g.gr_global_pa[i],
                    g.gr_global_size[i],
                    id == buffer_id::FECS_EVENT,
                    global_align(g, i),
                )
            }
        };
        if pa == 0 || size == 0 {
            continue;
        }
        // CPU-RM initializes MAIN, PATCH, FECS and the priv maps; the circular buffers are physical RM's
        // (kgrctxPrepareInitializeCtxBuffer, kernel_graphics_context.c:1776-1786)
        let mut e = if matches!(id, 0 | 2 | 9 | 10 | 11) {
            PromoteEntry::initialize(id, pa, size, sys)
        } else {
            PromoteEntry {
                buffer_id: id,
                ..PromoteEntry::default()
            }
        };
        if align != 0 {
            va = fw::align_up(va, align.max(0x1_0000));
            g.mem.map4k_range(root, va, pa, size, sys_aperture(sys))?;
            e.virt = va;
            e.nonmapped = false;
            va += fw::align_up(size, 0x1000);
            mapped += fw::align_up(size, 0x1000);
        } else {
            e.nonmapped = true;
        }
        objabi::encode_promote_entry(pp, n, &e).map_err(|_| EINVAL)?;
        n += 1;
    }
    if route_trace() {
        ga10x_gsp::note(
            g.pci,
            b"R620 golden: buffers mapped (VA to, bytes mapped, entries)\0",
            va,
            mapped,
            n as u64,
            0,
        );
    }
    g.mem.tlb_invalidate(0)?;
    // the bare channel: GPFIFO none, 32 entries, the VA space, engine GR0, kernel privilege, no notifiers; its
    // internal TSG named by handle and id
    {
        let mut rq = crate::ga10x_mem::params(c::REQUEST_MIN)?;
        let req = &mut rq.get()[..c::REQUEST_MIN];
        fw::zero(req);
        fw::wr32(req, c::GPFIFO_ENTRIES, 0x20).map_err(|_| EINVAL)?;
        fw::wr32(req, c::H_VA_SPACE, GOLD_VAS).map_err(|_| EINVAL)?;
        fw::wr32(req, c::ENGINE_TYPE, objabi::ENGINE_GR0).map_err(|_| EINVAL)?;
        let p = &mut pb.get()[..c::SIZE];
        let instance = MemDescParams {
            base: b.inst,
            size: 0x1000,
            address_space: ADDR_FBMEM,
            cache_attrib: 1,
        };
        let inputs = objabi::ChannelInputs {
            chid,
            instance,
            ramfc: MemDescParams {
                size: 0x200,
                ..instance
            },
            userd: MemDescParams {
                base: b.userd,
                size: 0x200,
                address_space: ADDR_FBMEM,
                cache_attrib: 1,
            },
            mthdbuf: MemDescParams {
                base: b.mthd,
                size: b.mthd_size,
                address_space: ADDR_SYSMEM,
                cache_attrib: 0,
            },
            error_notifier: None,
            error_notifier_ctxdma: false,
            ecc_error_notifier: None,
            privilege: objabi::PRIVILEGE_KERNEL,
            process_id: unsafe { nv_rs_os_tgid() },
            internal_tsg: Some((GOLD_GROUP, grp)),
        };
        objabi::encode_channel_alloc_620(p, req, &inputs).map_err(|_| EINVAL)?;
        let st = g.rm_alloc(
            GOLD_CLIENT,
            GOLD_DEVICE,
            GOLD_CHAN,
            GOLD_CHANNEL_CLASS_620,
            p,
        )?;
        ga10x_gsp::note(
            g.pci,
            b"R620 golden: channel (chid, TSG id, root, status)\0",
            u64::from(chid),
            u64::from(grp),
            root,
            u64::from(st),
        );
        if st != 0 {
            return fail(g, b"R620 golden: channel (status)\0", st);
        }
    }
    {
        let p = &mut promote.get()[..objabi::PROMOTE_CTX_PARAMS];
        objabi::encode_promote_header(p, objabi::ENGINE_GR0, GOLD_CLIENT, GOLD_CHAN, n)
            .map_err(|_| EINVAL)?;
        let st = g.rm_control(GOLD_CLIENT, GOLD_SUBDEV, objabi::PROMOTE_CTX_CMD, p)?;
        ga10x_gsp::note(
            g.pci,
            b"R620 golden: promote (buffers, status)\0",
            n as u64,
            u64::from(st),
            0,
            0,
        );
        if st != 0 {
            return fail(g, b"R620 golden: promote (status)\0", st);
        }
    }
    let st = g.rm_alloc(GOLD_CLIENT, GOLD_CHAN, GOLD_GR, GOLD_3D_CLASS_620, &mut [])?;
    ga10x_gsp::note(
        g.pci,
        b"R620 golden: ADA_A (status)\0",
        u64::from(st),
        0,
        0,
        0,
    );
    if st != 0 {
        return fail(g, b"R620 golden: ADA_A (status)\0", st);
    }
    g.golden_done = true;
    g.gr_global_init = true;
    Ok(())
}

/// GSP-RM reported an RC on `chid` (`RC_TRIGGERED`): the `k`-th R620 channel CPU-RM notifies (`krcErrorSetNotifier`
/// and `_krcErrorSendChannelEventNotifications`, kernel_rc_notification.c:235-345 and 385-470: the channel, or with
/// scope TSG every channel of its group), as (client, handle, OS token of the error notifier or 0). ChIDs are unique
/// across runlists here, so the ChID names the channel.
pub(crate) fn rc_channel_620(
    g: &mut Ga10xGpu,
    chid: u32,
    tsg_scope: bool,
    k: usize,
) -> Option<(u32, u32, u64)> {
    let c = g
        .objs
        .chan
        .iter()
        .position(|c| c.handle != 0 && c.chid == chid)?;
    let ch = g.objs.chan[c];
    g.objs
        .chan
        .iter()
        .filter(|o| {
            o.handle != 0
                && o.client == ch.client
                && if tsg_scope && ch.tsg != 0 {
                    o.tsg == ch.tsg
                } else {
                    o.handle == ch.handle
                }
        })
        .nth(k)
        .map(|o| (o.client, o.handle, o.err))
}

/// Slot 0 of an R620 channel's error notifier (OS token `token`) as CPU-RM writes it after an RC
/// (`_krcErrorWriteNotifierCpuMemHelper` -> `notifyFillNotifierMemory`, kernel_rc_notification.c:43-83, index 0):
/// info32 the exception type, info16 the NV2080 engine type, status 0xffff written last.
pub(crate) fn write_rc_notifier_620(g: &Ga10xGpu, token: u64, except_type: u32, engine: u32) {
    if token == 0 {
        return;
    }
    let rec = objabi::nv_notification(
        ptimer(g),
        except_type,
        engine as u16,
        objabi::RC_NOTIFIER_STATUS,
    );
    let at = objabi::NOTIFICATION_ERROR * objabi::NV_NOTIFICATION_BYTES as u64;
    unsafe {
        nv_rs_rmapi_os_kernel_write(token, at, rec.as_ptr(), 14);
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        nv_rs_rmapi_os_kernel_write(token, at + 14, rec.as_ptr().add(14), 2);
    }
}

/// The ChID of the R620 channel whose instance block is at `inst` (video memory): `RC_TRIGGERED` with an instance
/// block instead of a ChID (`kfifoConvertInstToKernelChannel_HAL`).
pub(crate) fn chid_of_instance_620(g: &mut Ga10xGpu, inst: u64) -> Option<u32> {
    g.objs
        .chan
        .iter()
        .find(|c| c.handle != 0 && c.inst == inst)
        .map(|c| c.chid)
}

/// Whether the R620 channel `client`/`handle` still exists with its instance block at `inst` (video memory) and the
/// ChID `chid`: the kill work's check before it reports a fatal non-replayable fault of that channel to RM (managed
/// plan S4a; stock retains the channel while its kill is queued, uvm_gpu_non_replayable_faults.c:594). The caller holds
/// the RM API node's lock, so no free changes the answer before the report.
pub(crate) fn channel_alive_620(g: &Ga10xGpu, client: u32, handle: u32, inst: u64, chid: u32) -> bool {
    handle != 0
        && g
            .objs
            .chan
            .iter()
            .any(|c| c.handle == handle && c.client == client && c.inst == inst && c.chid == chid)
}

// ---- object lifetime ----

/// An object of the GPU went away in GSP-RM: its kernel-side state and memory go.
#[inline(never)]
pub(crate) fn obj_free(g: &mut Ga10xGpu, client: u32, object: u32) {
    if let Some(o) = g.objs.eng_obj(client, object) {
        g.objs.obj[o].handle = 0;
    }
    if let Some(c) = g.objs.chan(client, object) {
        chan_unpin(g, c);
        chan_release(g, c);
        // `uvm_r620_faults` 2 or 3: a channel UVM still has in the fault handler's instance table leaves it now that
        // its instance block can be reused (nothing in modes 0 and 1)
        crate::uvm_r620::rm_freed(g.gpu_id, client, Some(object));
    }
    if let Some(i) = g
        .objs
        .share
        .iter()
        .position(|s| s.handle == object && s.client == client)
    {
        share_release(g, i);
    }
    if let Some(t) = g.objs.tsg(client, object) {
        tsg_release(g, t);
    }
    if let Some(i) = g
        .objs
        .vas
        .iter()
        .position(|v| v.handle == object && v.client == client)
    {
        vas_release(g, i);
    }
}

/// A client went away in GSP-RM (with everything below it).
#[inline(never)]
pub(crate) fn client_free(g: &mut Ga10xGpu, client: u32) {
    for i in 0..MAX_OBJ {
        if g.objs.obj[i].handle != 0 && g.objs.obj[i].client == client {
            g.objs.obj[i].handle = 0;
        }
    }
    let mut channels = false;
    for i in 0..MAX_CHAN {
        if g.objs.chan[i].handle != 0 && g.objs.chan[i].client == client {
            chan_unpin(g, i);
            chan_release(g, i);
            channels = true;
        }
    }
    // `uvm_r620_faults` 2 or 3: the client's channels UVM still has in the fault handler's instance table leave it (a
    // process whose RM file closed before its UVM file; nothing in modes 0 and 1)
    if channels {
        crate::uvm_r620::rm_freed(g.gpu_id, client, None);
    }
    for i in 0..MAX_SHARE {
        if g.objs.share[i].handle != 0 && g.objs.share[i].client == client {
            share_release(g, i);
        }
    }
    for i in 0..MAX_TSG {
        if g.objs.tsg[i].handle != 0 && g.objs.tsg[i].client == client {
            tsg_release(g, i);
        }
    }
    for i in 0..MAX_VAS {
        if g.objs.vas[i].handle != 0 && g.objs.vas[i].client == client {
            vas_release(g, i);
        }
    }
}

/// The GPU's GSP-RM session ends: all kernel-side object state goes. This runs before GSP-RM unloads, and a channel
/// still here is one whose free GSP-RM never confirmed (or whose client outlives the session: suspend, removal): the
/// uses such a channel holds on client memory (`Chan::pins`) stay behind in its free slot until [`drop_stale_pins`]
/// once GSP-RM confirmed its unload, for good otherwise.
#[inline(never)]
pub(crate) fn release_all(g: &mut Ga10xGpu) {
    for i in 0..MAX_OBJ {
        g.objs.obj[i].handle = 0;
    }
    for i in 0..MAX_CHAN {
        if g.objs.chan[i].handle != 0 {
            let pins = g.objs.chan[i].pins;
            chan_release(g, i);
            g.objs.chan[i].pins = pins;
        }
    }
    for i in 0..MAX_TSG {
        if g.objs.tsg[i].handle != 0 {
            tsg_release(g, i);
        }
    }
    for i in 0..MAX_SHARE {
        if g.objs.share[i].handle != 0 {
            g.objs.share[i].handle = 0;
        }
    }
    for i in 0..MAX_VAS {
        if g.objs.vas[i].handle != 0 {
            vas_release(g, i);
        }
    }
    let fecs = g.gr_global_pa[9];
    g.sys.free(fecs, g.gr_global_size[9]);
    g.gr_global_pa[9] = 0;
    g.objs.flcn_loaded = false;
    g.objs.flcn_count = 0;
}

/// GSP-RM confirmed its unload: the uses the session's last channels held on client memory (left by [`release_all`])
/// go, as stock frees what a channel used once GSP-RM is gone. Nothing allocates channels any more.
#[inline(never)]
pub(crate) fn drop_stale_pins(g: &mut Ga10xGpu) {
    for i in 0..MAX_CHAN {
        if g.objs.chan[i].handle == 0 {
            chan_unpin(g, i);
        }
    }
}
