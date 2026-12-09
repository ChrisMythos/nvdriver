//! The transport abstraction of the GSP-client layer, and the R620 Ada session's instance of that layer.
//!
//! On a GPU run by GSP-RM, NVIDIA's kernel side (CPU-RM) keeps client video memory, page tables, CPU mappings and the
//! memory of the objects GSP-RM runs; GSP-RM runs the engines. This driver's hardware-proven version of that kernel
//! side is the GA10x one (`ga10x.rs`, `ga10x_mem.rs`, `ga10x_objects.rs`, `gsp_route.rs`; GSP-RM 580 on an RTX 3090).
//! [`GspClient`] is what that layer needs from the GSP-RM session under it: the RM RPCs (`GSP_RM_ALLOC`,
//! `GSP_RM_CONTROL`, `FREE`, controls on GSP-RM's internal subdevice) and the register services (BAR0, video memory
//! through the PRAMIN window, the VF MMU TLB invalidate). Both sessions provide it through the layer's state,
//! `Ga10xGpu`:
//!  - GA10x: the GSP-RM 580 queue this driver boots (`ga10x_gsp.rs`) and BAR0 directly, serialized by the RM API
//!    node's lock;
//!  - R620 Ada (`r620_start`): the runtime worker owns the GSP-RM queues and, while it serves a request, the GPU's
//!    register lock. The RPCs and the register primitives are runtime requests (`gsp_bringup::r620_rpc`,
//!    `gsp_bringup::r620_mem_op`) the worker runs under that lock, so the PRAMIN window, BAR0 and the queues stay
//!    serialized with everything else the runtime does. On the worker itself the primitives run directly.
//!
//! The R620 runtime runs one GPU; its layer instance is published here with the GA10x slot protocol (reserved, filled,
//! then marked active with release ordering) and read under the RM API node's lock, which the runtime stop also takes
//! before it frees the instance. This file also answers, for the RM API and UVM nodes, the questions that depend on
//! it: which GPUs are GSP clients (Turing+ PTE kinds, TLB invalidates), the BAR1 window, the kernel-side video memory.
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};

use crate::ga10x::{self, Ga10xGpu};
use crate::ga10x_gsp::{self, PciInfo, EBUSY, ENODEV};
use crate::ga10x_mem::MemOp;
use crate::ga10x_objects as objs;
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::ga10x_gsp as fw;
use nv_rs_core::gpu::gsp_client::{self as client, mmu_v2_pde_target, PteUpdate};
use nv_rs_core::rmapi::status;

unsafe extern "C" {
    fn nv_rs_ga10x_pci_info(pci: *mut c_void, info: *mut PciInfo) -> i32;
    fn nv_rs_rmapi_node_lock();
    fn nv_rs_rmapi_node_unlock();
    fn nv_rs_ga10x_route_trace() -> bool;
}

/// What the GSP-client layer needs from the GSP-RM session under it. Status results: `Ok(RM status)`, `Err(errno)`
/// for a transport failure. Video-memory addresses are FB offsets.
#[allow(dead_code)] // the object layer moves onto the trait as the R620 objects are routed through it
pub(crate) trait GspClient {
    /// The GPU, for logging.
    fn pci(&self) -> *mut c_void;
    /// `GSP_RM_ALLOC` (`rpc_gsp_rm_alloc_v03_00`); GSP-RM's parameters come back in `params`.
    fn rm_alloc(
        &mut self,
        client: u32,
        parent: u32,
        object: u32,
        class: u32,
        params: &mut [u8],
    ) -> Result<u32, i32>;
    /// `GSP_RM_CONTROL` (`rpc_gsp_rm_control_v03_00`); the parameters come back only on success.
    fn rm_control(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<u32, i32>;
    /// `FREE` (`rpc_free_v03_00`).
    fn rm_free(&mut self, client: u32, parent: u32, object: u32) -> Result<u32, i32>;
    /// A control on GSP-RM's internal client and subdevice (the static info's handles); an RM error is `EREMOTEIO`.
    fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<(), i32>;
    /// BAR0 registers.
    fn bar0_rd32(&mut self, offset: u32) -> u32;
    fn bar0_wr32(&mut self, offset: u32, value: u32);
    /// Video memory through the PRAMIN window.
    fn fb_rd32(&mut self, fb: u64) -> u32;
    fn fb_wr32(&mut self, fb: u64, value: u32);
    fn fb_rd64(&mut self, fb: u64) -> u64;
    fn fb_wr64(&mut self, fb: u64, value: u64);
    fn fb_fill(&mut self, fb: u64, value: u32, bytes: u64) -> Result<(), i32>;
    /// VF MMU TLB invalidate of the page directory at `pdb` in video memory (0: every PDB).
    fn tlb_invalidate(&mut self, pdb: u64) -> Result<(), i32>;
}

/// The layer's state is its own client: its RPC methods already pick the transport (`Ga10xGpu::rpc_scratch`), and
/// its memory side the register path (`Ga10xMem::r620`).
impl GspClient for Ga10xGpu {
    fn pci(&self) -> *mut c_void {
        self.pci
    }
    fn rm_alloc(
        &mut self,
        client: u32,
        parent: u32,
        object: u32,
        class: u32,
        params: &mut [u8],
    ) -> Result<u32, i32> {
        Ga10xGpu::rm_alloc(self, client, parent, object, class, params)
    }
    fn rm_control(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<u32, i32> {
        Ga10xGpu::rm_control(self, client, object, cmd, params)
    }
    fn rm_free(&mut self, client: u32, parent: u32, object: u32) -> Result<u32, i32> {
        Ga10xGpu::rm_free(self, client, parent, object)
    }
    fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<(), i32> {
        Ga10xGpu::internal_control(self, cmd, params)
    }
    fn bar0_rd32(&mut self, offset: u32) -> u32 {
        self.mem.reg_rd(offset)
    }
    fn bar0_wr32(&mut self, offset: u32, value: u32) {
        self.mem.reg_wr(offset, value)
    }
    fn fb_rd32(&mut self, fb: u64) -> u32 {
        self.mem.rd32(fb)
    }
    fn fb_wr32(&mut self, fb: u64, value: u32) {
        self.mem.wr32(fb, value)
    }
    fn fb_rd64(&mut self, fb: u64) -> u64 {
        self.mem.rd64(fb)
    }
    fn fb_wr64(&mut self, fb: u64, value: u64) {
        self.mem.wr64(fb, value)
    }
    fn fb_fill(&mut self, fb: u64, value: u32, bytes: u64) -> Result<(), i32> {
        self.mem.fill(fb, value, bytes)
    }
    fn tlb_invalidate(&mut self, pdb: u64) -> Result<(), i32> {
        self.mem.tlb_invalidate(pdb)
    }
}

// ---- the R620 session's layer ----

const FREE: u32 = 0;
const BOOTING: u32 = 1;
const ACTIVE: u32 = 2;
const ENDING: u32 = 3;

struct R620Slot {
    state: AtomicU32,
    gpu_id: AtomicU32,
    pci: AtomicPtr<c_void>,
    /// Null when the layer could not be set up; the GPU is still an R620 GSP client.
    gpu: AtomicPtr<Ga10xGpu>,
}

static R620: R620Slot = R620Slot {
    state: AtomicU32::new(FREE),
    gpu_id: AtomicU32::new(0),
    pci: AtomicPtr::new(ptr::null_mut()),
    gpu: AtomicPtr::new(ptr::null_mut()),
};

fn active(gpu_id: u32) -> bool {
    R620.state.load(Ordering::Acquire) == ACTIVE && R620.gpu_id.load(Ordering::Relaxed) == gpu_id
}

/// Whether `gpu_id` is the GPU of the running R620 session (from its start to its stop, whether or not its layer could
/// be set up).
pub(crate) fn r620_gpu(gpu_id: u32) -> bool {
    active(gpu_id)
}

/// Whether an R620 session runs (its GPU may have a GSP-client layer).
pub(crate) fn r620_running() -> bool {
    R620.state.load(Ordering::Acquire) == ACTIVE
}

/// The layer of the R620 GPU `gpu_id`. The caller holds the RM API node's lock (the stop unpublishes under it), or is
/// the runtime worker (the start, or a request of a caller that holds the lock).
pub(crate) fn r620_get(gpu_id: u32) -> Option<&'static mut Ga10xGpu> {
    if !active(gpu_id) {
        return None;
    }
    let p = R620.gpu.load(Ordering::Relaxed);
    if p.is_null() {
        None
    } else {
        Some(unsafe { &mut *p })
    }
}

/// The layer of the running R620 session, whichever GPU it runs.
pub(crate) fn r620_any() -> Option<&'static mut Ga10xGpu> {
    if R620.state.load(Ordering::Acquire) != ACTIVE {
        return None;
    }
    r620_get(R620.gpu_id.load(Ordering::Relaxed))
}

/// Any GPU a GSP-client layer runs: GA10x on GSP-RM 580, and the R620 Ada session. These are Turing+ GPUs: their PTE
/// kinds and TLB invalidates follow Turing (`gsp_client::turing_pte_kind`, `vf_tlb_invalidate`).
pub(crate) fn is_gsp_client(gpu_id: u32) -> bool {
    ga10x::is_ga10x(gpu_id) || r620_gpu(gpu_id)
}

/// The BAR1 window of an R620 GPU: `Some(bytes of video memory from 0 that BAR1 maps 1:1)`, 0 when there is none.
/// `None`: not the R620 GPU.
pub(crate) fn r620_bar1_window(gpu_id: u32) -> Option<u64> {
    if !r620_gpu(gpu_id) {
        return None;
    }
    Some(r620_get(gpu_id).map_or(0, |g| g.mem.bar1_mapped))
}

/// A downgrade invalidate of the R620 GPU failed and none has succeeded since: a GPU TLB may still translate to memory
/// that an unmap released ([`r620_tlb_stale`]). Cleared by the next session's start.
static R620_TLB_STALE: AtomicBool = AtomicBool::new(false);

/// TLB invalidate of every PDB of the R620 GPU `gpu_id`, after page-table changes of kind `update`
/// (`kgmmuInvalidateTlb_GM107` with no root, committed as `kgmmuCommitTlbInvalidate_TU102`; a downgrade with the
/// membar WAR, `gsp_client::vf_tlb_invalidate`). `None`: not the R620 GPU; `Some(false)`: it failed. A failed
/// downgrade leaves the GPU's TLBs stale until a later downgrade invalidate succeeds; meanwhile RM keeps the system
/// memory it would free on this GPU ([`r620_tlb_stale`]).
pub(crate) fn r620_flush_tlb(gpu_id: u32, update: PteUpdate) -> Option<bool> {
    if !r620_gpu(gpu_id) {
        return None;
    }
    let pci = R620.pci.load(Ordering::Relaxed);
    // stateless: needs no layer, only the worker (or, on the worker, the register lock it holds)
    let r = match crate::gsp_bringup::r620_mem_op(pci, MemOp::TlbInvalidate(0, update)) {
        Some(r) => r.map(|_| ()),
        None => crate::ga10x_mem::tlb_invalidate(ga10x_gsp::Regs(pci), 0, update),
    };
    match r {
        Err(e) => {
            let downgrade = update == PteUpdate::Downgrade;
            let newly_stale = downgrade && !R620_TLB_STALE.swap(true, Ordering::AcqRel);
            ga10x_gsp::error(
                pci,
                b"R620 TLB invalidate failed (error, downgrade, TLBs now stale)\0",
                e as u64,
                u64::from(downgrade),
                u64::from(newly_stale),
                0,
            );
        }
        Ok(()) if update == PteUpdate::Downgrade => {
            if R620_TLB_STALE.swap(false, Ordering::AcqRel) {
                ga10x_gsp::note(pci, b"R620 TLB invalidate succeeded again: TLBs clean\0", 0, 0, 0, 0);
            }
        }
        Ok(()) => {}
    }
    Some(r.is_ok())
}

/// Whether memory of the R620 GPU `gpu_id` must be kept rather than freed: a downgrade invalidate failed and none
/// succeeded since, so a GPU TLB may still reach it (the GPU keeps DMAing through a translation the unmap removed).
pub(crate) fn r620_tlb_stale(gpu_id: u32) -> bool {
    r620_gpu(gpu_id) && R620_TLB_STALE.load(Ordering::Acquire)
}

/// The R620 layer's kernel-side video memory `[from, to)` (`Ga10xMem::init`): never a client's to map, its BAR1 range is
/// part of the layer's write-combined mapping (`Ga10xMem::map_bar1_wc`). `None`: not the R620 GPU, or no layer.
pub(crate) fn r620_kernel_area(gpu_id: u32) -> Option<(u64, u64)> {
    let g = r620_get(gpu_id)?;
    Some((g.mem.int_floor, g.mem.int_top))
}

/// The part of the R620 heap clients allocate from (`0x40`), once the layer split its kernel-side memory off the top.
pub(crate) fn r620_client_heap(gpu_id: u32) -> Option<(u64, u64)> {
    let g = r620_get(gpu_id)?;
    Some((g.mem.info.heap_base, g.mem.client_last))
}

/// One-time notes of the client VRAM zero, once per session ([`r620_start`] clears them): the first zero of 64 MiB or
/// more (throughput), the first piece that read back non-zero, the first grant of an unexpected kind.
static R620_ZERO_TIMED: AtomicBool = AtomicBool::new(false);
static R620_ZERO_RACE_NOTED: AtomicBool = AtomicBool::new(false);
static R620_ZERO_KIND_NOTED: AtomicBool = AtomicBool::new(false);

/// Zeroes the client video memory grant `[offset, offset + bytes)` of the R620 GPU `gpu_id` before it becomes a
/// client's `0x40` object (`KernelOs::zero_video`; VRAM scrub plan Stage 1), through the layer's write-combined BAR1
/// mapping, on the caller's thread. The caller holds the RM API node's lock. Fails closed with INVALID_STATE, stock's
/// status while its scrubber is invalid (phys_mem_allocator.c:777-788): without a layer (the core's R620 fact
/// outlives it until `deactivate_runtime`), without the mapping (no BAR1 window), for a range outside the client heap
/// or the window, or when the GPU stopped answering. Stock zeroes on free instead and never at allocation
/// (`PMA_ALLOCATE_RESULT_IS_ZERO`, phys_mem_allocator.c:686-693): this is the documented interim deviation. A zeroed
/// grant marks its granules touched (`Ga10xMem::zero_client`): the session's end zeroes them again unless a row still
/// holds them ([`r620_teardown_sweep`]).
#[inline(never)]
pub(crate) fn r620_zero_client_video(gpu_id: u32, offset: u64, bytes: u64, kind: u8) -> NvStatus {
    if bytes == 0 {
        return status::OK;
    }
    let Some(g) = r620_get(gpu_id) else {
        return status::INVALID_STATE;
    };
    let start = ga10x_gsp::now_ns();
    let nonzero = match g.mem.zero_client(offset, bytes) {
        Ok(nonzero) => nonzero,
        Err(e) => {
            ga10x_gsp::error(
                g.pci,
                b"R620 client VRAM zero failed: allocation refused (offset, bytes, errno)\0",
                offset,
                bytes,
                e as u64,
                0,
            );
            return status::INVALID_STATE;
        }
    };
    let ns = ga10x_gsp::now_ns().saturating_sub(start);
    if bytes >= 64 << 20 && !R620_ZERO_TIMED.swap(true, Ordering::Relaxed) {
        ga10x_gsp::note(
            g.pci,
            b"R620 client VRAM zero through BAR1 write-combined, first of 64 MiB or more (bytes, ns, pieces read back non-zero)\0",
            bytes,
            ns,
            nonzero,
            0,
        );
    }
    if nonzero != 0 && !R620_ZERO_RACE_NOTED.swap(true, Ordering::Relaxed) {
        // a GPU writer still reaching the frames through a stale translation: the zero completed, the frames are
        // handed out (refusing would only turn the race into a denial of service)
        ga10x_gsp::note(
            g.pci,
            b"R620 client VRAM zero: a piece read back non-zero after its flush (offset, bytes, pieces)\0",
            offset,
            bytes,
            nonzero,
            0,
        );
    }
    if kind != client::PTE_KIND_GENERIC_MEMORY
        && kind != client::PTE_KIND_PITCH
        && !R620_ZERO_KIND_NOTED.swap(true, Ordering::Relaxed)
    {
        // a compressible kind would carry comptag state the BAR1 kind-0 zero does not clear (scrub plan unknown H6)
        ga10x_gsp::note(
            g.pci,
            b"R620 client VRAM zero of a kind other than GENERIC_MEMORY or PITCH (offset, bytes, kind)\0",
            offset,
            bytes,
            u64::from(kind),
            0,
        );
    }
    if unsafe { nv_rs_ga10x_route_trace() } {
        ga10x_gsp::note(
            g.pci,
            b"R620 client VRAM zero (offset, bytes, ns, pieces read back non-zero)\0",
            offset,
            bytes,
            ns,
            nonzero,
        );
    }
    status::OK
}

/// Zeroes the frames of a `0x40` allocation GSP-RM made for a client (`gsp_bringup::r620_post_execute` forwards one
/// when the GPU has no client heap of its own) before they are recorded as the client's: the running session's GPU,
/// the same bounds and the same write-combined path as a local grant ([`r620_zero_client_video`]). GSP-RM never
/// scrubs; its scrub-on-free is off because CPU-RM scrubs (mem_mgr_ga100.c:119-133), and stock bare metal never
/// forwards a `0x40` (video_mem.c:900-920 only for `memNeedRpcAlloc`, i.e. a virtual GPU, mem.c:1173-1179). The path
/// runs only without a client heap, so in practice it fails closed: without a layer nothing can be zeroed. Requester
/// context, the RM API node's lock held.
pub(crate) fn r620_zero_forwarded_video(offset: u64, bytes: u64, kind: u8) -> NvStatus {
    if R620.state.load(Ordering::Acquire) != ACTIVE {
        return status::INVALID_STATE;
    }
    r620_zero_client_video(R620.gpu_id.load(Ordering::Relaxed), offset, bytes, kind)
}

/// The R620 runtime started (its static info is in, no client exists yet): the layer for `gpu_id` is set up and
/// published. Its kernel-side video memory is split off the top of the heap (`Ga10xMem::init`), then BAR1 maps video
/// memory 1:1 (`bar1`). Runs on the runtime worker, which holds the GPU's register lock. The GPU counts as an R620 GSP
/// client from here on even when the layer could not be set up (`Err`): its kinds and TLB invalidates need no layer.
#[inline(never)]
pub(crate) fn r620_start(
    pci: *mut c_void,
    gpu_id: u32,
    info: fw::StaticInfo,
    bar1_root: bool,
) -> Result<(), i32> {
    if R620
        .state
        .compare_exchange(FREE, BOOTING, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return Err(EBUSY);
    }
    R620.gpu_id.store(gpu_id, Ordering::Relaxed);
    R620.pci.store(pci, Ordering::Relaxed);
    R620_TLB_STALE.store(false, Ordering::Release);
    R620_ZERO_TIMED.store(false, Ordering::Relaxed);
    R620_ZERO_RACE_NOTED.store(false, Ordering::Relaxed);
    R620_ZERO_KIND_NOTED.store(false, Ordering::Relaxed);
    ga10x_gsp::note(
        pci,
        b"R620 static info: internal client, device, subdevice, BAR1 root\0",
        u64::from(info.client),
        u64::from(info.device),
        u64::from(info.subdevice),
        info.bar1_pde,
    );
    ga10x_gsp::note(
        pci,
        b"R620 static info: BAR2 root, split VAS, engineCaps[0], engineCaps[1]\0",
        info.bar2_pde,
        u64::from(info.split_vas),
        u64::from(info.engine_caps[0]),
        u64::from(info.engine_caps[1]),
    );
    // The heap the layer splits its kernel-side area off (`Ga10xMem::init`); the note after the split gives the client
    // part's last byte and the kernel-side area. Read only: the region table it comes from is logged by
    // `gsp_bringup::r620_log_fb_regions`.
    ga10x_gsp::note(
        pci,
        b"R620 static info: heap base, heap limit, FB length\0",
        info.heap_base,
        info.heap_limit,
        info.fb_length,
        0,
    );
    let made = (|| {
        let mut pci_info = PciInfo::default();
        if unsafe { nv_rs_ga10x_pci_info(pci, &mut pci_info) } != 0 {
            return Err(ENODEV);
        }
        ga10x::new_r620(pci, gpu_id, info, pci_info.bar[1], pci_info.bar_len[1])
    })();
    if let Ok(p) = made {
        let g = unsafe { &mut *p };
        ga10x_gsp::note(
            pci,
            b"R620 GSP-client layer: client heap to, kernel-side from, to, BAR1 size\0",
            g.mem.client_last,
            g.mem.int_floor,
            g.mem.int_top,
            g.mem.bar1_size,
        );
        bar1(g, bar1_root);
        R620.gpu.store(p, Ordering::Relaxed);
    }
    R620.state.store(ACTIVE, Ordering::Release);
    made.map(|_| ())
}

/// Logs what GSP-RM's BAR1 root maps before the layer rewrites it: its four PD3 entries, and the walk to the entry of
/// BAR1 offset 0 (a console mapping would be there). Only video-memory directories inside the framebuffer are followed.
fn log_bar1_root(g: &Ga10xGpu) {
    let m = &g.mem;
    let root = m.info.bar1_pde;
    let pd3 = [
        m.rd64(root),
        m.rd64(root + 8),
        m.rd64(root + 16),
        m.rd64(root + 24),
    ];
    ga10x_gsp::note(
        g.pci,
        b"R620 BAR1 root before: PD3[0..3]\0",
        pd3[0],
        pd3[1],
        pd3[2],
        pd3[3],
    );
    let fb = m.info.fb_length;
    let next = |entry: u64| match mmu_v2_pde_target(entry) {
        Some((1, table)) if table < fb => Some(table),
        _ => None,
    };
    let mut walk = [0u64; 4];
    if let Some(pd2) = next(pd3[0]) {
        walk[0] = m.rd64(pd2);
        if let Some(pd1) = next(walk[0]) {
            walk[1] = m.rd64(pd1);
            if let Some(pd0) = next(walk[1]) {
                walk[2] = m.rd64(pd0);
                walk[3] = m.rd64(pd0 + 8);
            }
        }
    }
    ga10x_gsp::note(
        g.pci,
        b"R620 BAR1 offset 0 before: PD2[0], PD1[0], PD0[0] big/2M, PD0[0] small\0",
        walk[0],
        walk[1],
        walk[2],
        walk[3],
    );
}

/// The BAR1 window, as the GA10x layer makes it (`Ga10xMem::bar1_identity`): video memory 1:1 under GSP-RM's BAR1 root
/// (`NVGMC_SC_BAR1_PDE_BASE`) with 2 MiB pages, the TLB invalidated, then a word checked both ways (window->BAR1,
/// BAR1->window). Stock CPU-RM likewise takes over GSP-RM's BAR1 root (`kbusPatchBar1Pdb_GSPCLIENT`, kern_bus.c:769-829)
/// and maps all client video memory with 2 MiB pages when BAR1 can hold it (`kbusEnableStaticBar1Mapping_TU102`,
/// kern_bus_tu102.c:525-615); this window keeps BAR1 offset = FB offset. Without a root, or when BAR1 cannot hold one
/// whole PD0 (512 MiB), there is no window and video memory is not CPU-mapped (`rmapi_memory.rs`).
#[inline(never)]
fn bar1(g: &mut Ga10xGpu, bar1_root: bool) {
    let pci = g.pci;
    if !bar1_root {
        ga10x_gsp::error(
            pci,
            b"R620 BAR1: GSP-RM reported no BAR1 root, no window\0",
            0,
            0,
            0,
            0,
        );
        return;
    }
    let fb = g.mem.info.fb_length;
    // nothing is read or written through a root that is not GSP-RM's video memory
    let (root, heap_base, heap_limit) = (
        g.mem.info.bar1_pde,
        g.mem.info.heap_base,
        g.mem.info.heap_limit,
    );
    if !client::bar1_root_usable(root, fb, heap_base, heap_limit) {
        ga10x_gsp::error(
            pci,
            b"R620 BAR1: root not GSP-RM video memory, no window (root, FB, heap base, heap limit)\0",
            root,
            fb,
            heap_base,
            heap_limit,
        );
        return;
    }
    let Some((bytes, pd0)) = client::bar1_identity_extent(g.mem.bar1_size, fb) else {
        ga10x_gsp::error(
            pci,
            b"R620 BAR1: too small for a window (BAR1, FB)\0",
            g.mem.bar1_size,
            fb,
            0,
            0,
        );
        return;
    };
    // `bar1_identity` maps BAR1 or all of VRAM rounded up to 512 MiB, whichever is smaller; it allocates whole PD0s, so
    // that must be whole PD0s too
    if bytes != g.mem.bar1_size.min(fw::align_up(fb, 512 << 20)) {
        ga10x_gsp::error(
            pci,
            b"R620 BAR1: not a whole number of PD0s (BAR1, FB)\0",
            g.mem.bar1_size,
            fb,
            0,
            0,
        );
        return;
    }
    log_bar1_root(g);
    match g.mem.bar1_identity() {
        Ok(()) => {
            ga10x_gsp::note(
                pci,
                b"R620 BAR1 window: bytes, PD0 tables\0",
                g.mem.bar1_mapped,
                pd0,
                0,
                0,
            );
            // The client heap and the kernel-side area through the window, write-combined: the area's zero fills
            // (`Ga10xMem::fill`) and the zero of every client grant (`Ga10xMem::zero_client`, VRAM scrub Stage 1).
            // Stock CPU-RM writes video memory from the CPU through a write-combined BAR (kern_bus_gm107.c:1550-1554,
            // mem_utils.c:714-720). The window's own tables above were zeroed through PRAMIN; without this mapping
            // every fill stays there and no client grant can be zeroed, so every 0x40 allocation is refused.
            let wc = g.mem.map_bar1_wc();
            ga10x_gsp::note(
                pci,
                b"R620 client heap and kernel-side video memory through BAR1 write-combined (from, to, error)\0",
                g.mem.info.heap_base & !0xfff,
                g.mem.int_top,
                wc.err().unwrap_or(0) as u64,
                0,
            );
        }
        Err(e) => ga10x_gsp::error(pci, b"R620 BAR1 window failed (error)\0", e as u64, 0, 0, 0),
    }
}

/// The longest the teardown sweep may take: it runs inside the runtime's stop, which `nv_rs_gpu_owner_runtime_stop`
/// waits for only 10 s (gpu_owner.c) before teardown goes on without the worker, and GSP-RM's unload after it has 4 s
/// deadlines of its own (`r620_poll_before`). 4 s zero about 20-60 GiB at the expected 5-15 GB/s write-combined rate
/// (scrub plan unknown H1); a slower rate leaves the rest unswept, with an error note.
const R620_SWEEP_BUDGET_NS: u64 = 4_000_000_000;

/// The R620 session's end, VRAM scrub Stage 1 (its teardown sweep): every 2 MiB granule of the client heap a grant was
/// zeroed in this session ([`r620_zero_client_video`], the forwarded `0x40` included) is zeroed again unless a memory
/// row or pin still holds it, through the same write-combined BAR1 path and bounds, so freed client data does not stay
/// in video memory for the next driver. Stock leaves every freed frame scrubbed: PMA scrubs on free and reports
/// `PMA_ALLOCATE_RESULT_IS_ZERO` (phys_mem_allocator.c:686-693), its unload waits for pending scrubs (scrubberDestruct,
/// mem_scrub.c:247-320), and it does no boot scrub without ECC (mem_mgr.c:3638-3647), so a stock load after nvidia_rs
/// would hand that data out. Runs on the runtime worker with the RM API node's lock held (rows cannot change, the
/// mapping cannot go); CPU stores need no register lock. Frames still held (kept channel memory, quarantined rows,
/// outstanding pins) are left alone and counted. Bounded by [`R620_SWEEP_BUDGET_NS`]: what is left then stays, and is
/// reported.
///
/// With scrub-on-free in use (scrub plan S12(i), `r620_scrub_ce=2`): first the copy engine's pending memsets are waited
/// for (`ga10x_scrub::drain`, as `scrubberDestruct` waits) within the first half of the same budget
/// (`scrub_channel::drain_deadline`, scrub plan S13(a): a copy engine that stopped leaves the sweep the other half),
/// then only the touched frames that are dirty (freed while the scrubber was not Valid, or never zeroed), still pending
/// or outside the armed region are zeroed; the frames the copy engine scrubbed on free are skipped with the live rows
/// (`Table::sweep_skip`), and counted with them. When that list cannot be built, Stage 1's list of live rows is used
/// (every touched frame no row holds is zeroed; S13(a)).
#[inline(never)]
fn r620_teardown_sweep(g: &mut Ga10xGpu) {
    use nv_rs_core::rmapi::memory::SweepSkip;
    let start = ga10x_gsp::now_ns();
    let deadline = start.saturating_add(R620_SWEEP_BUDGET_NS);
    let drain_deadline = nv_rs_core::gpu::scrub_channel::drain_deadline(start, deadline);
    let completed = crate::ga10x_scrub::drain(g, drain_deadline);
    let mem = &g.mem;
    let swept = unsafe {
        crate::rmapi_node::with_sweep_skip(g.gpu_id, completed, |skip| mem.sweep_touched(skip, deadline))
    };
    let ns = ga10x_gsp::now_ns().saturating_sub(start);
    match swept {
        Some((SweepSkip::Live, s)) if s.error == 0 => ga10x_gsp::note(
            g.pci,
            b"R620 teardown sweep (bytes zeroed, bytes skipped for live rows, ns, error)\0",
            s.zeroed,
            s.live,
            ns,
            0,
        ),
        Some((SweepSkip::ScrubbedOnFree, s)) if s.error == 0 => ga10x_gsp::note(
            g.pci,
            b"R620 teardown sweep after scrub-on-free (bytes zeroed, bytes skipped for live rows or scrubbed on free, ns, error)\0",
            s.zeroed,
            s.live,
            ns,
            0,
        ),
        Some((SweepSkip::LiveFallback, s)) if s.error == 0 => ga10x_gsp::error(
            g.pci,
            b"R620 teardown sweep after scrub-on-free could not list the frames scrubbed on free: every touched frame no row holds was zeroed (bytes zeroed, bytes skipped for live rows, ns, error)\0",
            s.zeroed,
            s.live,
            ns,
            0,
        ),
        Some((SweepSkip::Live, s)) => ga10x_gsp::error(
            g.pci,
            b"R620 teardown sweep incomplete: freed client data may stay in video memory (bytes zeroed, bytes skipped for live rows, ns, errno)\0",
            s.zeroed,
            s.live,
            ns,
            s.error as u64,
        ),
        Some((_, s)) => ga10x_gsp::error(
            g.pci,
            b"R620 teardown sweep after scrub-on-free incomplete: freed client data may stay in video memory (bytes zeroed, bytes skipped for live rows or scrubbed on free, ns, errno)\0",
            s.zeroed,
            s.live,
            ns,
            s.error as u64,
        ),
        None => ga10x_gsp::error(
            g.pci,
            b"R620 teardown sweep not run: the live video memory rows could not be listed\0",
            0,
            0,
            0,
            0,
        ),
    }
}

/// The R620 runtime stops: the layer is unpublished under the RM API node's lock (every user holds it), and returned
/// for [`ga10x::end_r620`], which the runtime worker runs with the GPU's register lock held. Null: there was none.
/// First, while everything is still up, the teardown sweep zeroes the client frames no row still holds
/// ([`r620_teardown_sweep`]).
#[inline(never)]
pub(crate) fn r620_unpublish() -> *mut Ga10xGpu {
    unsafe { nv_rs_rmapi_node_lock() };
    let mut p = ptr::null_mut();
    if R620.state.load(Ordering::Acquire) == ACTIVE {
        // each UVM external mapping holds a reference on its RM memory (stock's DupMemory, uvm_map_external.c:896-922),
        // dropped with its last piece: none should be left once the session's files are closed
        let gpu_id = R620.gpu_id.load(Ordering::Relaxed);
        let pins = unsafe { crate::rmapi_node::uvm_pin_count(gpu_id) };
        ga10x_gsp::note(
            R620.pci.load(Ordering::Relaxed),
            b"R620 teardown: UVM external mapping pins outstanding (count)\0",
            pins as u64,
            0,
            0,
            0,
        );
        // while the BAR1 window, the write-combined mapping and GSP-RM are all still up
        if let Some(g) = r620_get(gpu_id) {
            // the replayable fault buffer's poller stops while the UVM kernel channel still takes its pushes (managed
            // plan S3b, `uvm_r620_faults=2`); its UNREGISTER goes with the worker's stop (`uvm_r620::teardown`)
            crate::uvm_r620::session_end(g);
            // the UVM kernel channel stops taking pushes (managed plan S2): nothing reaches the BAR1 mapping or its
            // doorbell after this; its client goes with the worker's stop, its pages after GSP-RM's unload
            let uvmch_drained_clean = crate::ga10x_uvmch::session_end(g);
            // managed plan S5: disarm refill, mark VRAM-resident blocks lost & zap per-file CPU mappings under
            // ManagedWrite, drain UvmPmmPool & pending queues, and drop RM Table uvm_chunks before teardown sweep
            // and BAR1 unmap
            crate::uvm_node::r620_s5_session_stop(gpu_id, uvmch_drained_clean);
            r620_teardown_sweep(g);
        }
        // the core's scrub-on-free list ends with the session (scrub plan S12); unarmed (`r620_scrub_ce` 0 or 1) it
        // holds nothing
        unsafe { crate::rmapi_node::scrub_session_end(gpu_id) };
    }
    if R620
        .state
        .compare_exchange(ACTIVE, ENDING, Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
    {
        p = R620.gpu.swap(ptr::null_mut(), Ordering::AcqRel);
        R620.pci.store(ptr::null_mut(), Ordering::Relaxed);
        // the session's GSP-RM objects end with it: the routing layer forgets their mirrors
        crate::gsp_route::forget_gpu(R620.gpu_id.load(Ordering::Relaxed));
        R620.state.store(FREE, Ordering::Release);
    }
    unsafe { nv_rs_rmapi_node_unlock() };
    // Managed plan S5 (`lock_order::uvm_s5_refill_stop`): cancel_work_sync on the refill work item strictly
    // outside RmapiNode & VramPool, before caller (`ga10x::end_r620`) unmaps BAR1.
    crate::uvm_node::r620_s5_refill_stop_unlocked();
    p
}

/// GSP-RM confirmed the free of `client`'s `object`, or of the whole client (`object == client`): the layer's
/// kernel-side state for it goes (a kernel-managed VA space's directories). The caller holds the RM API node's lock.
pub(crate) fn r620_freed(client: u32, object: u32) {
    let Some(g) = r620_any() else { return };
    if object == client {
        objs::client_free(g, client);
    } else {
        objs::obj_free(g, client, object);
    }
}

/// The directories of a VA space GSP-RM just allocated that UVM does not own, from the layer's kernel-side memory
/// (`Ga10xMem::vas_server_pdes`: PD3 down to the PD0 of GSP-RM's range), and their
/// `NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS` in `params`. `None`: no layer or no memory. Runs on the runtime
/// worker, which sends the control and then calls [`r620_vas_server_pdes_done`].
pub(crate) fn r620_vas_server_pdes(params: &mut [u8]) -> Option<u64> {
    let g = r620_any()?;
    let mut pd = [0u64; 4];
    match g.mem.vas_server_pdes(params, &mut pd) {
        Ok(()) => Some(pd[0]),
        Err(e) => {
            ga10x_gsp::error(
                g.pci,
                b"R620 VA space directories (error)\0",
                e as u64,
                0,
                0,
                0,
            );
            None
        }
    }
}

/// GSP-RM answered `COPY_SERVER_RESERVED_PDES` for the directories under `root`: accepted, they belong to the VA space
/// until GSP-RM frees it ([`r620_freed`]); refused, they go now.
pub(crate) fn r620_vas_server_pdes_done(client: u32, vas: u32, root: u64, accepted: bool) {
    let Some(g) = r620_any() else { return };
    if !accepted {
        objs::drop_kernel_vas_tables(g, root);
    } else if !objs::record_kernel_vas(g, client, vas, root) {
        ga10x_gsp::error(
            g.pci,
            b"R620 VA space table full: directories kept (client, VA space)\0",
            u64::from(client),
            u64::from(vas),
            0,
            0,
        );
    }
}
