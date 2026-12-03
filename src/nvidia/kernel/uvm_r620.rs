//! The R620 GPU's replayable MMU fault buffer, managed plan stage S3 (`nvdriver-work/notes/managed-plan.json`), behind
//! the module parameter `uvm_r620_faults` (uvm_node.c, default 0: nothing here runs, the module behaves as without it).
//! - Mode 1 (step S3a): a probe at the session's first UVM_REGISTER_GPU of the R620 GPU ([`gpu_retained`]), and klog
//!   notes of the instance fields every retained channel reports ([`channel_retained`]). Nothing is registered and the
//!   CPU writes no register.
//! - Mode 2 (step S3b): the probe as in mode 1, then, once the UVM kernel channel (`ga10x_uvmch`) is Ready, the buffer
//!   registered with GSP-RM and serviced cancel-only by a poller ([`poll`]), until the GPU's last UVM release or the
//!   session's end unregisters it.
//!
//! The probe (`nv_rs_core::uvm::r620_faults::probe`) sends what stock CPU-RM sends on GSP-RM's internal client and
//! subdevice before a replayable buffer exists: `NV2080_CTRL_CMD_INTERNAL_GMMU_GET_STATIC_INFO` (kern_gmmu.c:165-191;
//! the replayable buffer's size, unknown U3) and `NV2080_CTRL_CMD_INTERNAL_INTR_GET_KERNEL_TABLE` (intr.c:1089-1154,
//! 0x850 bytes, the 620 sizeof; the replayable fault engine's interrupt vector, U11). The first is not read-only on
//! the GPU: GSP-RM's handler (kern_gmmu.c:3171-3197) does the `_SET_DEFAULT` read-modify-write of both fault buffers'
//! `MMU_FAULT_BUFFER_SIZE` registers (kern_gmmu.c:3181-3186, kern_gmmu_tu102.c:548-566), the non-replayable buffer
//! GSP-RM owns and runs included. Stock CPU-RM triggers the same write once per GSP boot (kern_gmmu.c:165-191); R620
//! bring-up never sends this control, so here it happens once per R620 session, at the first UVM_REGISTER_GPU, with
//! the scrubber's and the UVM channel's CE channels already running. Then it reads the VF registers stock CPU-RM
//! hands to UVM for the replayable buffer (`kgmmuGetFaultRegisterMappings_TU102`, kern_gmmu_tu102.c:188-232, AD102's
//! mapping per g_kern_gmmu_nvoc.c:721-733): GET(1) 0xB83028, PUT(1) 0xB8302C, PAGE_FAULT_CTRL 0xB83070, and the leaf
//! register and its enable of that vector (tu102 dev_vm.h:54-113), with the lock-free BAR0 helper the poller uses
//! (U5). The GV100 PFB PRI fault registers (0x100e2c..) are never touched.
//!
//! Mode 2 (`nv_rs_core::uvm::r620_service`):
//! - Registration ([`register_if_ready`]), at a UVM_REGISTER_GPU once the UVM kernel channel is Ready, as stock's
//!   `nvUvmInterfaceInitFaultInfo` at UVM's GPU init: the buffer of the probe's size (at most 256 4 KiB pages,
//!   CPU-cached system memory with a DMA mapping per page, kern_gmmu.c:1033-1039, 1066-1124), REGISTER 0x20800a9b with
//!   its 2064-byte parameters on the heap and on GSP-RM's internal client and subdevice (kern_gmmu.c:1218-1318,
//!   ctrl2080internal.h:1811-1841; hClient the UVM kernel client, hObject a reserved handle: stock passes its
//!   MMU_FAULT_BUFFER object's handles as data and never sends that object to GSP-RM, mmu_fault_buffer.c:34-70), then
//!   UVM's `fault_buffer_reinit_replayable_faults` (GET, PUT, prefetch faults enabled; uvm_gpu_replayable_faults.c:
//!   120-136, 215-216) and the poller started.
//! - The poller (`nv_rs_uvm_r620_fault_work`, uvm_node.c): a delayed work for the registration's whole life, requeued
//!   at once while a pass fetched entries, else after one jiffy; stock's bottom half runs when the interrupt's top half
//!   finds faults pending (uvm_gpu_isr.c:86-120), this driver owns no interrupt (U11). Each pass ([`poll`]) holds the
//!   fault service mutex (stock's replayable `service_lock`) and runs `r620_service::service_pass`: GET/PUT and
//!   PAGE_FAULT_CTRL through lock-free BAR0 accesses, the cancels and replays pushed on the UVM kernel channel
//!   (`ga10x_uvmch::push_live`). It takes no RM API node lock, no `nv_rs_uvm_lock` and no runtime-worker request.
//! - The instance table ([`channel_entered`] / [`channel_released`] / [`tree_destroyed`]): each retained channel with
//!   the PDB of its GPU VA space's tree, keyed by its token; a GR channel's release flushes the buffer before its entry
//!   is gone for good (`uvm_deferred_free_object_channel`, uvm_va_space.c:2043-2066); a VA space whose tree goes with
//!   channels still entered drops them and flushes first (stock's order at a GPU VA space's teardown: stop the
//!   channels, flush their faults, UNSET_PAGE_DIRECTORY, destroy the tree; `va_space::remove_gpu_va_space` keeps it).
//! - Unregistration: at the GPU's last UVM release ([`before_channel_destroy`], [`last_release`]: the poller stopped
//!   before the UVM channel goes, prefetch faults enabled again, UNREGISTER 0x20800a9c with no parameters after, as
//!   stock's `remove_gpu` -> `deinit_parent_gpu` -> the fault buffer's deinit, uvm_gpu.c:2886-2900, 1805-1814,
//!   kern_gmmu.c:1320-1380), or at the session's end ([`session_end`] stops the poller, the stopping runtime worker
//!   sends UNREGISTER in [`teardown`]). The pages go only after GSP-RM answered 0; otherwise they are kept for the
//!   module's life (plan: "If it fails, keep the pages").
//!
//! Locks: registration, the table's changes and unregistration run with the RM API node's lock and `nv_rs_uvm_lock`
//! held (UVM ioctls, the UVM file's release), or the node lock on the runtime worker (the session's end); they take the
//! fault service mutex after those, and no RPC is sent while they hold it. The poller holds only the service mutex and,
//! per push and poll, the UVM channel's producer. Order: RM API node lock -> `mmap_lock` -> `nv_rs_uvm_lock` -> fault
//! service mutex -> producer -> `ctx->lock`. The poller is stopped (`cancel_delayed_work_sync`) without the service
//! mutex held.
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{fence, Ordering};

use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp::{self, ENOMEM};
use crate::ga10x_kchan::errno_note;
use nv_rs_core::gpu::kchan;
use nv_rs_core::gpu::uvm_channel::ChState;
use nv_rs_core::gpu::uvm_push::{CancelVaMode, Phys, Replay};
use nv_rs_core::uvm::r620_faults::{
    self as rf, Answer, Aperture, Fault, FaultHw, Geometry, InstanceEntry, ProbeIo, ProbeReport,
    Unfit,
};
use nv_rs_core::uvm::r620_service::{
    self as rs, BufferIo, Cancel, Event, Hold, InstanceTable, Lock, RegisterFail, ServiceIo,
    ServiceLock, ServiceState, Unregistered, Work,
};
use nv_rs_core::uvm::va_space::{ChannelInfo, ChannelInstance};

unsafe extern "C" {
    /// The `uvm_r620_faults` module parameter (uvm_node.c).
    fn nv_rs_uvm_r620_faults() -> u32;
    fn nv_rs_pci_read32_irq(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32_irq(pci: *mut c_void, offset: u64, value: u32) -> i32;
    /// The fault service mutex (uvm_node.c).
    fn nv_rs_uvm_r620_fault_lock();
    fn nv_rs_uvm_r620_fault_unlock();
    /// The poller (uvm_node.c): started after a registration, stopped (synchronously) before an unregistration.
    fn nv_rs_uvm_r620_fault_poll_start();
    fn nv_rs_uvm_r620_fault_poll_stop();
    /// `uvm_cpu_num_va_bits()` (uvm_common.h:360-363) of the calling process.
    fn nv_rs_uvm_cpu_va_bits() -> u32;
    fn nv_rs_uvm_kvzalloc(size: usize) -> *mut c_void;
    fn nv_rs_uvm_kvfree(ptr: *mut c_void);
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
    fn nv_rs_rmapi_os_page_dma(gpu_id: u32, token: u64, page_index: u64, dma_out: *mut u64) -> u32;
}

/// `uvm_r620_faults`: 0 never, 1 probe, 2 register and cancel-only; anything else is 0.
pub(crate) fn mode() -> u32 {
    rf::faults_mode(unsafe { nv_rs_uvm_r620_faults() })
}

/// The fault buffer's per-session state in the R620 session's layer (`Ga10xGpu::faults`). Valid all-zero; a new
/// session's layer starts over.
pub(crate) struct R620Faults {
    /// The probe ran in this session.
    pub probed: bool,
    /// What the probe gave for the replayable buffer: 0 nothing (no answer), 1 [`Self::geo`] registrable, 2 not
    /// registrable.
    pub geo_state: u8,
    pub geo: Geometry,
    /// A registration failed in this session: mode 2 does not try again until the next.
    pub failed: bool,
    /// Why mode 2 did not register was noted in this session.
    pub hold_noted: bool,
}

/// The probe's view of the layer: controls on GSP-RM's internal client and subdevice (`g.mem.info`, the handles the
/// UVM channel's CE caps go to as well), lock-free BAR0 reads.
struct Io<'a> {
    g: &'a mut Ga10xGpu,
}

impl ProbeIo for Io<'_> {
    fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32> {
        let (client, subdevice) = (self.g.mem.info.client, self.g.mem.info.subdevice);
        self.g.rm_control(client, subdevice, cmd, params)
    }

    fn read32(&mut self, offset: u32) -> Option<u32> {
        let mut v = 0u32;
        let rc = unsafe { nv_rs_pci_read32_irq(self.g.pci, u64::from(offset), &mut v) };
        (rc == 0).then_some(v)
    }
}

/// The UVM node retained the R620 GPU `gpu_id` (UVM_REGISTER_GPU; the RM API node's lock and the UVM lock held, after
/// the UVM kernel channel's hook). With `uvm_r620_faults` >= 1 the session's first registration probes the fault
/// buffer, once per session; with 2 the buffer is registered when it is not yet and the UVM kernel channel is Ready.
#[inline(never)]
pub(crate) fn gpu_retained(gpu_id: u32) {
    let m = mode();
    if m == 0 {
        return;
    }
    let Some(g) = crate::gsp_client::r620_get(gpu_id) else {
        return;
    };
    if !g.faults.probed {
        g.faults.probed = true;
        probe(g, m);
    }
    if m == 2 {
        register_if_ready(g);
    }
}

const NONE: u64 = u64::MAX;

fn opt(v: Option<u32>) -> u64 {
    v.map_or(NONE, u64::from)
}

/// The S3a probe and its notes (every value in hex; `ffffffffffffffff`: not read or not known). Its replayable
/// geometry is kept for mode 2's registration.
#[inline(never)]
fn probe(g: &mut Ga10xGpu, m: u32) {
    let (start, pci) = (ga10x_gsp::now_ns(), g.pci);
    ga10x_gsp::note(
        pci,
        b"R620 faults: probe at the session's first UVM registration, no CPU register write, nothing is registered (mode, 0, 0, 0)\0",
        u64::from(m),
        0,
        0,
        0,
    );
    // the interrupt table's 0x850 bytes (620's sizeof) do not belong on the kernel stack
    let mut table = crate::ga10x_mem::params(rf::INTR_GET_KERNEL_TABLE_PARAMS).ok();
    let report = {
        let mut empty = [0u8; 0];
        let t: &mut [u8] = match table.as_mut() {
            Some(b) => b.get(),
            None => &mut empty,
        };
        rf::probe(&mut Io { g: &mut *g }, t)
    };
    drop(table);
    match report.geometry {
        Some(Ok(geo)) => {
            g.faults.geo = geo;
            g.faults.geo_state = 1;
        }
        Some(Err(_)) => g.faults.geo_state = 2,
        None => g.faults.geo_state = 0,
    }
    notes(pci, &report);
    ga10x_gsp::note(
        pci,
        b"R620 faults: probe done (ns, GET index, PUT index, 0)\0",
        ga10x_gsp::now_ns().saturating_sub(start),
        opt(report.regs.get_index()),
        opt(report.regs.put_index()),
        0,
    );
}

#[inline(never)]
fn notes(pci: *mut c_void, r: &ProbeReport) {
    match r.static_info {
        Answer::Ok(s) => ga10x_gsp::note(
            pci,
            b"R620 faults: GMMU static info (replayable size, non-replayable size, replayable shadow metadata size, non-replayable shadow metadata size)\0",
            u64::from(s.replayable_size),
            u64::from(s.non_replayable_size),
            u64::from(s.replayable_shadow_metadata_size),
            u64::from(s.non_replayable_shadow_metadata_size),
        ),
        a => answer_error(
            pci,
            b"R620 faults: GMMU_GET_STATIC_INFO not answered (command, status, errno, malformed)\0",
            rf::GMMU_GET_STATIC_INFO_CMD,
            a,
        ),
    }
    match r.geometry {
        Some(Ok(geo)) => ga10x_gsp::note(
            pci,
            b"R620 faults: replayable buffer CPU-RM would register (size, 4 KiB pages, fault packets, max pages)\0",
            u64::from(geo.size),
            u64::from(geo.pages),
            u64::from(geo.max_faults),
            u64::from(rf::FAULT_BUFFER_MAX_PAGES),
        ),
        Some(Err(u)) => {
            let (reason, pages) = match u {
                Unfit::Empty => (1, 0),
                Unfit::NotEntryMultiple => (2, 0),
                Unfit::TooManyPages(p) => (3, p),
            };
            ga10x_gsp::error(
                pci,
                b"R620 faults: replayable buffer size not registrable (reason 1 empty | 2 not whole packets | 3 too many pages, pages, max pages, 0)\0",
                reason,
                u64::from(pages),
                u64::from(rf::FAULT_BUFFER_MAX_PAGES),
                0,
            );
        }
        None => {}
    }
    match r.intr {
        Answer::Ok(Some(e)) => ga10x_gsp::note(
            pci,
            b"R620 faults: replayable fault interrupt (stall vector, leaf register, bit, non-stall vector)\0",
            u64::from(e.vector_stall),
            r.leaf.map_or(NONE, |l| u64::from(l.leaf)),
            r.leaf.map_or(NONE, |l| u64::from(l.bit)),
            u64::from(e.vector_non_stall),
        ),
        Answer::Ok(None) => ga10x_gsp::error(
            pci,
            b"R620 faults: the kernel interrupt table has no replayable fault engine (engine, 0, 0, 0)\0",
            u64::from(rf::MC_ENGINE_IDX_REPLAYABLE_FAULT),
            0,
            0,
            0,
        ),
        a => answer_error(
            pci,
            b"R620 faults: INTR_GET_KERNEL_TABLE not answered (command, status, errno, malformed)\0",
            rf::INTR_GET_KERNEL_TABLE_CMD,
            a,
        ),
    }
    let refused = [r.regs.get, r.regs.put, r.regs.page_fault_ctrl]
        .iter()
        .filter(|v| v.is_none())
        .count() as u64;
    ga10x_gsp::note(
        pci,
        b"R620 faults: replayable buffer registers (GET, PUT, PAGE_FAULT_CTRL, refused reads)\0",
        opt(r.regs.get),
        opt(r.regs.put),
        opt(r.regs.page_fault_ctrl),
        refused,
    );
    if r.leaf.is_some() {
        let (pending, enabled) = r
            .leaf_bits()
            .map_or((NONE, NONE), |(p, e)| (u64::from(p), u64::from(e)));
        ga10x_gsp::note(
            pci,
            b"R620 faults: replayable leaf (CPU_INTR_LEAF, CPU_INTR_LEAF_EN_SET, pending, enabled)\0",
            opt(r.regs.leaf),
            opt(r.regs.leaf_en_set),
            pending,
            enabled,
        );
    }
}

fn answer_error<T>(pci: *mut c_void, what: &'static [u8], cmd: u32, a: Answer<T>) {
    let (status, errno, malformed) = match a {
        Answer::Ok(_) => return,
        Answer::Status(st) => (u64::from(st), 0, 0),
        Answer::Errno(e) => (0, u64::from(e.unsigned_abs()), 0),
        Answer::Malformed => (0, 0, 1),
    };
    ga10x_gsp::error(pci, what, u64::from(cmd), status, errno, malformed);
}

/// UVM_REGISTER_CHANNEL retained an R620 channel (`gsp_route::r620_retain_into`; the RM API node's lock and the UVM
/// lock held): with `uvm_r620_faults` >= 1 its instance-table fields are noted (unknown U15: they must match the
/// instance pointer and VEID of the channel's fault packets, which mode 2's cancel notes show).
pub(crate) fn channel_retained(pci: *mut c_void, handle: u32, i: &ChannelInstance) {
    if mode() == 0 || !i.valid {
        return;
    }
    ga10x_gsp::note(
        pci,
        b"R620 faults: channel instance (ChID | handle << 32, instance block | sysmem << 63, in subcontext << 32 | VEID, max subcontexts << 32 | token)\0",
        u64::from(i.chid) | u64::from(handle) << 32,
        i.base | u64::from(i.sysmem) << 63,
        u64::from(i.in_subctx) << 32 | u64::from(i.subctx_id),
        u64::from(i.tsg_max_subctx) << 32 | u64::from(i.work_submit_token),
    );
}

// ---- mode 2: the registered buffer ----

/// The registered buffer and its servicer, outside the session's layer so the poller, which holds neither the RM API
/// node's lock nor `nv_rs_uvm_lock`, never touches the layer. Used only under the fault service mutex ([`Svc`]; the
/// poller's caller, uvm_node.c, holds it around [`poll`]).
struct Faults {
    registered: bool,
    /// The session ended with the buffer registered: the stopping runtime worker owes GSP-RM its UNREGISTER
    /// ([`teardown`]).
    owed: bool,
    /// The UVM kernel channel stopped taking pushes while the buffer was registered: nothing can be cancelled or
    /// replayed, so the poller stops servicing and the next holder of the RM API node's lock that reaches this module
    /// (a UVM_REGISTER_GPU, the GPU's last UVM release) unregisters the buffer (fail-safe; stock stops all of UVM's
    /// work on a channel error, `uvm_global_set_fatal_error`).
    lost: bool,
    /// The session layer that registered it.
    layer: *mut Ga10xGpu,
    gpu_id: u32,
    pci: *mut c_void,
    /// The buffer's OS pages, their kernel mapping and count.
    token: u64,
    cpu: *mut u32,
    pages: u32,
    st: ServiceState,
    /// Heap: the batch's working set and the instance table (kept for the module's life once allocated).
    work: *mut Work,
    table: *mut InstanceTable,
    /// Notes so far in this registration (rate limits).
    noted_cancels: u32,
    noted_passes: u32,
    noted_errors: u32,
    /// Buffers kept because GSP-RM did not confirm their UNREGISTER (or REGISTER).
    kept: u32,
}

static mut FAULTS: Faults = Faults {
    registered: false,
    owed: false,
    lost: false,
    layer: ptr::null_mut(),
    gpu_id: 0,
    pci: ptr::null_mut(),
    token: 0,
    cpu: ptr::null_mut(),
    pages: 0,
    st: ServiceState::EMPTY,
    work: ptr::null_mut(),
    table: ptr::null_mut(),
    noted_cancels: 0,
    noted_passes: 0,
    noted_errors: 0,
    kept: 0,
};

/// The fault service mutex (uvm_node.c `nv_rs_uvm_r620_fault_mutex`, stock's replayable `service_lock`), held while
/// this lives. Its takers hold the RM API node's lock and `nv_rs_uvm_lock` first (or nothing: the poller).
struct Svc;

impl Svc {
    fn lock() -> Self {
        unsafe { nv_rs_uvm_r620_fault_lock() };
        Svc
    }

    /// The state, for the holder of the mutex.
    fn faults(&self) -> &'static mut Faults {
        // only under the service mutex, which `self` holds
        unsafe { &mut *ptr::addr_of_mut!(FAULTS) }
    }
}

impl Drop for Svc {
    fn drop(&mut self) {
        unsafe { nv_rs_uvm_r620_fault_unlock() };
    }
}

/// How many packets' cancels and passes a registration notes (the rest is counted only).
const NOTED_CANCELS: u32 = 32;
const NOTED_PASSES: u32 = 64;
const NOTED_ERRORS: u32 = 16;
/// The most 1 us spins a pass spends waiting for VALID bits (deviation: stock's `UVM_SPIN_WHILE` spins until VALID or
/// a global error); the entry stays at GET for the next pass.
const SPIN_LIMIT_US: u32 = 10_000;

/// The servicer's view of the hardware and of the UVM kernel channel, for the holder of the service mutex: the
/// buffer's CPU mapping, lock-free BAR0 accesses of the VF registers, pushes through `ga10x_uvmch::push_live`.
struct Hw {
    pci: *mut c_void,
    cpu: *mut u32,
    max_faults: u32,
    gpu_id: u32,
    spins: u32,
    noted_cancels: u32,
}

impl Hw {
    fn of(f: &Faults) -> Self {
        Self {
            pci: f.pci,
            cpu: f.cpu,
            max_faults: f.st.ring.max_faults,
            gpu_id: f.gpu_id,
            spins: 0,
            noted_cancels: f.noted_cancels,
        }
    }

    fn rd(&self, offset: u32) -> Option<u32> {
        let mut v = 0u32;
        let rc = unsafe { nv_rs_pci_read32_irq(self.pci, u64::from(offset), &mut v) };
        (rc == 0).then_some(v)
    }

    fn wr(&self, offset: u32, value: u32) -> bool {
        unsafe { nv_rs_pci_write32_irq(self.pci, u64::from(offset), value) == 0 }
    }

    /// Word `w` of entry `index` in the buffer's CPU mapping, `None` past the buffer.
    fn word(&self, index: u32, w: usize) -> Option<*mut u32> {
        if index >= self.max_faults || self.cpu.is_null() || w >= 8 {
            return None;
        }
        // inside the mapped pages: `index` < max_faults = size / 32 and `w` < 8
        Some(unsafe { self.cpu.add(index as usize * 8 + w) })
    }
}

impl FaultHw for Hw {
    /// A failed read gives every bit set: an index past the buffer (the ring keeps its cached PUT) with both flags.
    fn read_put(&mut self) -> u32 {
        self.rd(rf::VF_FAULT_BUFFER_PUT).unwrap_or(u32::MAX)
    }

    fn read_get(&mut self) -> u32 {
        self.rd(rf::VF_FAULT_BUFFER_GET).unwrap_or(u32::MAX)
    }

    fn write_get(&mut self, raw: u32) {
        let _ = self.wr(rf::VF_FAULT_BUFFER_GET, raw);
    }

    /// `uvm_hal_turing_fault_buffer_entry_is_valid` (uvm_turing_fault_buffer.c:451-466): the VALID bit of dword 7,
    /// read once.
    fn entry_is_valid(&mut self, index: u32) -> bool {
        match self.word(index, 7) {
            Some(p) => (unsafe { ptr::read_volatile(p) }) >> 31 != 0,
            None => false,
        }
    }

    /// The entry's eight dwords, read after its VALID bit was seen (`smp_mb__after_atomic`,
    /// uvm_gpu_replayable_faults.c:887-888).
    fn read_entry(&mut self, index: u32) -> [u32; 8] {
        fence(Ordering::Acquire);
        let mut out = [0u32; 8];
        for (w, v) in out.iter_mut().enumerate() {
            if let Some(p) = self.word(index, w) {
                *v = unsafe { ptr::read_volatile(p) };
            }
        }
        out
    }

    /// `uvm_hal_turing_fault_buffer_entry_clear_valid` (uvm_turing_fault_buffer.c:468-483).
    fn clear_valid(&mut self, index: u32) {
        if let Some(p) = self.word(index, 7) {
            unsafe { ptr::write_volatile(p, ptr::read_volatile(p) & !(1 << 31)) };
        }
    }

    fn relax(&mut self) -> bool {
        self.spins = self.spins.saturating_add(1);
        if self.spins > SPIN_LIMIT_US {
            return false;
        }
        ga10x_gsp::busy_us(1);
        true
    }
}

impl ServiceIo for Hw {
    const TAKES: &'static [Lock] = &[Lock::Producer];

    fn cancel_global(&mut self, instance: Phys) -> Result<(), i32> {
        crate::ga10x_uvmch::push_live(self.gpu_id, |p| p.cancel_faults_global(instance))
    }

    fn cancel_va(
        &mut self,
        pdb: Phys,
        fault_address: u64,
        mmu_engine_id: u32,
        mode: CancelVaMode,
    ) -> Result<(), i32> {
        crate::ga10x_uvmch::push_live(self.gpu_id, |p| {
            p.cancel_faults_va(pdb, fault_address, mmu_engine_id, mode)
        })
    }

    fn replay(&mut self, replay: Replay) -> Result<(), i32> {
        crate::ga10x_uvmch::push_live(self.gpu_id, |p| p.replay_faults(replay))
    }

    fn read_prefetch_ctrl(&mut self) -> Option<u32> {
        self.rd(rf::VF_PAGE_FAULT_CTRL)
    }

    fn write_prefetch_ctrl(&mut self, value: u32) -> bool {
        self.wr(rf::VF_PAGE_FAULT_CTRL, value)
    }

    fn now_ns(&mut self) -> u64 {
        ga10x_gsp::now_ns()
    }

    fn event(&mut self, e: Event<'_>) {
        match e {
            Event::Cancelled(f, how) => {
                if self.noted_cancels >= NOTED_CANCELS {
                    return;
                }
                self.noted_cancels += 1;
                note_cancel(self.pci, f, how);
            }
            Event::Prefetch(enabled, invalid) => ga10x_gsp::note(
                self.pci,
                b"R620 faults: prefetch faults (1 enabled again | 0 filtered, invalid prefetch faults in the batch, PRF_FILTER, 0)\0",
                u64::from(enabled),
                u64::from(invalid),
                u64::from(if enabled {
                    rf::PRF_FILTER_SEND_ALL
                } else {
                    rf::PRF_FILTER_SEND_NONE
                }),
                0,
            ),
        }
    }
}

// the poller takes nothing but the UVM channel's producer under the service mutex (managed plan S3)
const _: () = assert!(rs::poller_safe(<Hw as ServiceIo>::TAKES));

/// One cancel's note (unknowns U4 and U15): the instance pointer and aperture, the address, the source (client,
/// GPC, uTLB, VEID, MMU engine, access type, fault type) and how it was cancelled.
fn note_cancel(pci: *mut c_void, f: &Fault, how: Cancel) {
    let inst = f.inst_ptr | (f.inst_aperture as u64) << 62;
    let source = u64::from(f.client_id)
        | u64::from(f.gpc_id) << 8
        | u64::from(f.utlb_id) << 16
        | u64::from(f.ve_id) << 32
        | u64::from(f.mmu_engine_id) << 40
        | (f.access as u64) << 52
        | (f.fault_type as u64) << 56;
    match how {
        Cancel::Va(pdb) => ga10x_gsp::note(
            pci,
            b"R620 faults: cancelled by VA (instance | aperture << 62, address, client | GPC << 8 | uTLB << 16 | VEID << 32 | MMU engine << 40 | access << 52 | type << 56, PDB)\0",
            inst,
            f.fault_address,
            source,
            pdb,
        ),
        Cancel::Global(why) => ga10x_gsp::note(
            pci,
            b"R620 faults: cancelled globally, no VA space (instance | aperture << 62, address, client | GPC << 8 | uTLB << 16 | VEID << 32 | MMU engine << 40 | access << 52 | type << 56, 1 unknown instance | 2 no subcontext VA space)\0",
            inst,
            f.fault_address,
            source,
            match why {
                rf::Lookup::UnknownInstance => 1,
                _ => 2,
            },
        ),
    }
}

/// One pass of the poller (`nv_rs_uvm_r620_fault_work`, uvm_node.c, which holds the fault service mutex around it):
/// `r620_service::service_pass` over the registered buffer. 1: entries were fetched (the work runs again at once),
/// 0: idle or nothing registered. Takes no lock beyond the UVM channel's producer (per push and poll).
#[inline(never)]
pub(crate) fn poll() -> u32 {
    // the caller holds the service mutex
    let f = unsafe { &mut *ptr::addr_of_mut!(FAULTS) };
    if !f.registered || f.owed || f.lost || f.work.is_null() || f.table.is_null() || f.cpu.is_null()
    {
        return 0;
    }
    let lock = ServiceLock::taken();
    let mut hw = Hw::of(f);
    let table = unsafe { &*f.table };
    let w = unsafe { &mut *f.work };
    let pass = rs::service_pass(&mut hw, &lock, &mut f.st, w, table.entries());
    f.noted_cancels = hw.noted_cancels;
    if pass.fetched > 0 && f.noted_passes < NOTED_PASSES {
        f.noted_passes += 1;
        ga10x_gsp::note(
            f.pci,
            b"R620 faults: pass (entries fetched, batches, replays, spins | error << 32)\0",
            u64::from(pass.fetched),
            u64::from(pass.batches),
            u64::from(pass.replays),
            u64::from(hw.spins) | u64::from(pass.result.is_err()) << 32,
        );
    }
    if let Err(e) = pass.result {
        if matches!(e, rs::ServiceError::Push(_)) && !crate::ga10x_uvmch::takes_pushes(f.gpu_id) {
            // the UVM kernel channel is gone (Invalid, or Off): nothing can be cancelled or replayed any more
            f.lost = true;
            ga10x_gsp::error(
                f.pci,
                b"R620 faults: the UVM kernel channel stopped taking pushes, servicing stops; the buffer is unregistered at the next UVM_REGISTER_GPU or the GPU's last UVM release (GET, PUT, 0, 0)\0",
                u64::from(f.st.ring.cached_get),
                u64::from(f.st.ring.cached_put),
                0,
                0,
            );
            return 0;
        }
        if f.noted_errors < NOTED_ERRORS {
            f.noted_errors += 1;
            let (kind, errno) = match e {
                rs::ServiceError::Push(errno) => (1, errno_note(Some(errno))),
                rs::ServiceError::SpinGaveUp => (2, 0),
            };
            ga10x_gsp::error(
                f.pci,
                b"R620 faults: pass ended early (1 a push did not complete | 2 VALID never seen, errno, GET, PUT)\0",
                kind,
                errno,
                u64::from(f.st.ring.cached_get),
                u64::from(f.st.ring.cached_put),
            );
        }
    }
    u32::from(pass.fetched > 0)
}

/// The registration's buffer for `r620_service::register` / `unregister`: OS pages, CPU-cached (`kchan::MEMORY_CACHED`,
/// as the UVM channel's buffer), one DMA mapping per page for the GPU, a kernel mapping of them all; controls on
/// GSP-RM's internal client and subdevice through the runtime worker.
struct Buf<'a> {
    g: &'a mut Ga10xGpu,
    token: u64,
    cpu: *mut u32,
    pages: u32,
}

impl BufferIo for Buf<'_> {
    fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32> {
        let (client, subdevice) = (self.g.mem.info.client, self.g.mem.info.subdevice);
        self.g.rm_control(client, subdevice, cmd, params)
    }

    fn alloc_pages(&mut self, pages: u32) -> Result<(), i32> {
        let mut token = 0u64;
        let st = unsafe {
            nv_rs_rmapi_os_alloc_pages(
                u64::from(pages),
                0x1000,
                false,
                kchan::MEMORY_CACHED,
                &mut token,
            )
        };
        if st != 0 || token == 0 {
            return Err(ENOMEM);
        }
        let mapped = unsafe { nv_rs_rmapi_os_kernel_map(token, u64::from(pages) << 12) } == 0;
        let cpu = if mapped {
            unsafe { nv_rs_rmapi_os_kernel_addr(token) }
        } else {
            ptr::null_mut()
        };
        if cpu.is_null() {
            unsafe { nv_rs_rmapi_os_free_pages(token) };
            return Err(ENOMEM);
        }
        self.token = token;
        self.cpu = cpu.cast();
        self.pages = pages;
        Ok(())
    }

    fn page_dma(&mut self, index: u32) -> Option<u64> {
        let mut dma = 0u64;
        let st = unsafe {
            nv_rs_rmapi_os_page_dma(self.g.gpu_id, self.token, u64::from(index), &mut dma)
        };
        (st == 0).then_some(dma)
    }

    fn free_pages(&mut self) {
        if self.token != 0 {
            unsafe { nv_rs_rmapi_os_free_pages(self.token) };
        }
        self.token = 0;
        self.cpu = ptr::null_mut();
        self.pages = 0;
    }
}

/// The heap the servicer needs, allocated once (zeroed: both are valid all-zero) and kept for the module's life.
fn heap(f: &mut Faults) -> bool {
    if f.work.is_null() {
        f.work = unsafe { nv_rs_uvm_kvzalloc(core::mem::size_of::<Work>()) }.cast();
    }
    if f.table.is_null() {
        f.table = unsafe { nv_rs_uvm_kvzalloc(core::mem::size_of::<InstanceTable>()) }.cast();
    }
    !f.work.is_null() && !f.table.is_null()
}

/// A registration of an earlier session that no UNREGISTER answered (its stop could not send it): its pages are kept
/// for the module's life and the state starts over.
fn forget_stale(f: &mut Faults, g: *mut Ga10xGpu) {
    if !f.registered || f.layer == g {
        return;
    }
    ga10x_gsp::error(
        f.pci,
        b"R620 faults: a registration from an earlier session was never unregistered, its pages are kept (pages, owed, 0, 0)\0",
        u64::from(f.pages),
        u64::from(f.owed),
        0,
        0,
    );
    f.kept = f.kept.saturating_add(1);
    clear_registration(f);
}

fn clear_registration(f: &mut Faults) {
    f.registered = false;
    f.owed = false;
    f.lost = false;
    f.layer = ptr::null_mut();
    f.token = 0;
    f.cpu = ptr::null_mut();
    f.pages = 0;
    if !f.table.is_null() {
        unsafe { (*f.table).clear() };
    }
}

/// Mode 2's registration at a UVM_REGISTER_GPU (RM API node lock and `nv_rs_uvm_lock` held): when the buffer is not
/// registered, no registration failed in this session, the UVM kernel channel is Ready and the probe gave a
/// registrable size (`r620_service::may_register`), the buffer is allocated and registered (`r620_service::register`,
/// the REGISTER RPC sent without the service mutex), then, under it, UVM's reinit (GET, PUT, prefetch faults enabled)
/// and the poller started. Any failure is noted and leaves the buffer unregistered for the session; the managed paths
/// are untouched.
#[inline(never)]
fn register_if_ready(g: &mut Ga10xGpu) {
    let me: *mut Ga10xGpu = g;
    let (registered, lost) = {
        let svc = Svc::lock();
        let f = svc.faults();
        forget_stale(f, me);
        (f.registered, f.registered && f.lost && f.layer == me)
    };
    if lost {
        // the UVM kernel channel stopped taking pushes while registered: unregistered now, not again this session
        g.faults.failed = true;
        release_buffer(g, 2);
        return;
    }
    let geo = match g.faults.geo_state {
        1 => Some(Ok(g.faults.geo)),
        2 => Some(Err(Unfit::Empty)),
        _ => None,
    };
    let ready = g.uvmch.state == ChState::Ready;
    let geo = match rs::may_register(2, ready, registered, g.faults.failed, geo) {
        Ok(geo) => geo,
        Err(Hold::Registered) | Err(Hold::NotMode2) => return,
        Err(h) => {
            if !g.faults.hold_noted {
                g.faults.hold_noted = true;
                ga10x_gsp::error(
                    g.pci,
                    b"R620 faults: mode 2 does not register the buffer (1 the UVM kernel channel is not Ready | 2 a registration failed in this session | 3 no registrable size, UVM channel state, 0, 0)\0",
                    match h {
                        Hold::ChannelNotReady => 1,
                        Hold::FailedThisSession => 2,
                        _ => 3,
                    },
                    g.uvmch.state as u64,
                    0,
                    0,
                );
            }
            return;
        }
    };
    let heap_ok = {
        let svc = Svc::lock();
        heap(svc.faults())
    };
    let Ok(mut params) = crate::ga10x_mem::params(rf::GMMU_REGISTER_FAULT_BUFFER_PARAMS) else {
        register_failed(g, RegisterFail::Alloc(ENOMEM), 0);
        return;
    };
    if !heap_ok {
        register_failed(g, RegisterFail::Alloc(ENOMEM), 0);
        return;
    }
    let start = ga10x_gsp::now_ns();
    let (r, token, cpu, pages) = {
        let mut buf = Buf {
            g: &mut *g,
            token: 0,
            cpu: ptr::null_mut(),
            pages: 0,
        };
        let r = rs::register(&mut buf, &geo, params.get());
        (r, buf.token, buf.cpu, buf.pages)
    };
    drop(params);
    if let Err(e) = r {
        register_failed(g, e, if e.freed() { 0 } else { token });
        return;
    }
    let first_dma = {
        let mut dma = 0u64;
        unsafe { nv_rs_rmapi_os_page_dma(g.gpu_id, token, 0, &mut dma) };
        dma
    };
    let ctx = rs::decode_ctx(g.gr_litter_gpcs, g.gr_litter_tpc_per_gpc, unsafe {
        nv_rs_uvm_cpu_va_bits()
    });
    let (get, put, ctrl, enabled) = {
        let svc = Svc::lock();
        let f = svc.faults();
        f.registered = true;
        f.owed = false;
        f.layer = me;
        f.gpu_id = g.gpu_id;
        f.pci = g.pci;
        f.token = token;
        f.cpu = cpu;
        f.pages = pages;
        f.st = ServiceState::new(geo.max_faults, ctx);
        f.noted_cancels = 0;
        f.noted_passes = 0;
        f.noted_errors = 0;
        unsafe { (*f.table).clear() };
        let lock = ServiceLock::taken();
        let mut hw = Hw::of(f);
        let enabled = rs::start(&mut hw, &lock, &mut f.st);
        (
            f.st.ring.cached_get,
            f.st.ring.cached_put,
            hw.read_prefetch_ctrl(),
            enabled,
        )
    };
    ga10x_gsp::note(
        g.pci,
        b"R620 faults: replayable buffer registered (size, 4 KiB pages, first page DMA address, ns)\0",
        u64::from(geo.size),
        u64::from(pages),
        first_dma,
        ga10x_gsp::now_ns().saturating_sub(start),
    );
    ga10x_gsp::note(
        g.pci,
        b"R620 faults: cancel-only service starts (GET, PUT, PAGE_FAULT_CTRL, uTLBs per GPC | uTLBs << 16 | CPU VA bits << 32 | prefetch faults enabled << 40)\0",
        u64::from(get),
        u64::from(put),
        opt(ctrl),
        u64::from(ctx.utlb_per_gpc)
            | u64::from(ctx.utlb_count) << 16
            | u64::from(ctx.cpu_va_bits) << 32
            | u64::from(enabled) << 40,
    );
    unsafe { nv_rs_uvm_r620_fault_poll_start() };
}

/// A registration that failed: noted, not tried again in this session; `kept` (non-zero): the token of pages GSP-RM
/// may hold (no answer), kept for the module's life.
fn register_failed(g: &mut Ga10xGpu, e: RegisterFail, kept: u64) {
    g.faults.failed = true;
    let (reason, value) = match e {
        RegisterFail::Alloc(errno) => (1, errno_note(Some(errno))),
        RegisterFail::TooManyPages(p) => (2, u64::from(p)),
        RegisterFail::Dma(i) => (3, u64::from(i)),
        RegisterFail::Params => (4, 0),
        RegisterFail::Status(st) => (5, u64::from(st)),
        RegisterFail::NoAnswer(errno) => (6, errno_note(Some(errno))),
    };
    if kept != 0 {
        let svc = Svc::lock();
        let f = svc.faults();
        f.kept = f.kept.saturating_add(1);
    }
    ga10x_gsp::error(
        g.pci,
        b"R620 faults: REGISTER_FAULT_BUFFER failed, nothing registered for this session (1 no memory | 2 too many pages | 3 no DMA address | 4 parameters | 5 RM status | 6 no answer, errno or status or page, pages kept, 0)\0",
        reason,
        value,
        u64::from(kept != 0),
        0,
    );
}

/// UVM_REGISTER_CHANNEL retained the R620 channel `info` in the GPU VA space whose tree is rooted at `pdb`
/// (`KernelUvmBackend::retain_channel_into`; the RM API node's lock and the UVM lock held): with the buffer
/// registered, it enters the instance table (`uvm_parent_gpu_add_user_channel`, uvm_user_channel.c:684).
pub(crate) fn channel_entered(pdb: u64, info: &ChannelInfo) {
    if mode() != 2 || !info.instance.valid || pdb == 0 {
        return;
    }
    let svc = Svc::lock();
    let f = svc.faults();
    if !f.registered || f.owed || f.table.is_null() {
        return;
    }
    let i = &info.instance;
    let e = InstanceEntry {
        aperture: if i.sysmem {
            Aperture::Sys
        } else {
            Aperture::Vid
        },
        inst_ptr: i.base,
        runlist: info.runlist_id,
        tsg_id: info.tsg.unwrap_or(u32::MAX),
        in_subctx: i.in_subctx,
        subctx_id: i.subctx_id,
        tsg_max_subctx: i.tsg_max_subctx,
        smc_ve_id_offset: i.smc_ve_id_offset,
        va_space: pdb,
    };
    if !unsafe { (*f.table).insert(info.token, e, i.gr) } {
        ga10x_gsp::error(
            f.pci,
            b"R620 faults: instance table full, the channel's faults find no VA space (entries, ChID, 0, 0)\0",
            rs::INSTANCE_TABLE_ENTRIES as u64,
            u64::from(i.chid),
            0,
            0,
        );
    }
}

/// The deferred channel free of the channel `token` (`KernelUvmBackend::release_channel`; the RM API node's lock and
/// the UVM lock held): its entry leaves the table and, for a GR channel, the buffer is flushed with a replay START
/// (`uvm_deferred_free_object_channel`, uvm_va_space.c:2043-2066), so no later fault packet of a reused instance pointer
/// is attributed to it. Pushes only, no RPC.
pub(crate) fn channel_released(token: u64) {
    if mode() != 2 {
        return;
    }
    let svc = Svc::lock();
    let f = svc.faults();
    if f.table.is_null() {
        return;
    }
    let Some((_, gr)) = (unsafe { (*f.table).remove(token) }) else {
        return;
    };
    if gr && f.registered && !f.owed && !f.lost {
        flush_locked(f);
    }
}

/// The GPU VA space whose tree is rooted at `pdb` is destroyed (`KernelUvmBackend::destroy_gpu_va_space`, before its
/// UNSET_PAGE_DIRECTORY; the RM API node's lock and the UVM lock held). Its channels were released already
/// (`remove_gpu_va_space`: stop, detach, release); any still entered leave now and the buffer is flushed before the
/// tree can go, as stock flushes a VA space's channels' faults before its UNSET.
pub(crate) fn tree_destroyed(pdb: u64) {
    if mode() != 2 || pdb == 0 {
        return;
    }
    let svc = Svc::lock();
    let f = svc.faults();
    if f.table.is_null() {
        return;
    }
    let n = unsafe { (*f.table).remove_pdb(pdb) };
    if n == 0 || !f.registered || f.owed || f.lost {
        return;
    }
    ga10x_gsp::note(
        f.pci,
        b"R620 faults: channels still entered when their VA space's tree goes, the buffer is flushed first (PDB, channels, 0, 0)\0",
        pdb,
        u64::from(n),
        0,
        0,
    );
    flush_locked(f);
}

/// `uvm_gpu_replayable_buffer_flush` under the service mutex the caller holds.
fn flush_locked(f: &mut Faults) {
    if f.work.is_null() || f.cpu.is_null() {
        return;
    }
    let lock = ServiceLock::taken();
    let mut hw = Hw::of(f);
    let w = unsafe { &mut *f.work };
    if let Err(e) = rs::buffer_flush(&mut hw, &lock, &mut f.st, w) {
        if f.noted_errors < NOTED_ERRORS {
            f.noted_errors += 1;
            ga10x_gsp::error(
                f.pci,
                b"R620 faults: buffer flush at a channel's release did not complete (1 push | 2 VALID never seen, errno, GET, PUT)\0",
                match e {
                    rs::ServiceError::Push(_) => 1,
                    rs::ServiceError::SpinGaveUp => 2,
                },
                match e {
                    rs::ServiceError::Push(errno) => errno_note(Some(errno)),
                    rs::ServiceError::SpinGaveUp => 0,
                },
                u64::from(f.st.ring.cached_get),
                u64::from(f.st.ring.cached_put),
            );
        }
    }
}

/// The GPU's last UVM release, before its UVM kernel channel is destroyed (`ga10x_uvmch::gpu_released`; the RM API
/// node's lock and the UVM lock held): the poller stops (`uvm_parent_gpu_disable_isr`, uvm_gpu.c:2886-2889), waiting
/// for a pass in progress to end; the service mutex is not held.
pub(crate) fn before_channel_destroy() {
    if mode() != 2 {
        return;
    }
    unsafe { nv_rs_uvm_r620_fault_poll_stop() };
}

/// The GPU's last UVM release, after its UVM kernel channel went (`ga10x_uvmch::gpu_released`; the RM API node's lock
/// and the UVM lock held): `fault_buffer_deinit_replayable_faults` (prefetch faults enabled again,
/// uvm_gpu_replayable_faults.c:223-245) under the service mutex, then UNREGISTER without it
/// (`r620_service::unregister`, kern_gmmu.c:1320-1380): the pages go only when GSP-RM answered 0.
#[inline(never)]
pub(crate) fn last_release(g: &mut Ga10xGpu) {
    if mode() != 2 {
        return;
    }
    release_buffer(g, 0);
}

/// The registration of layer `g` ends with an UNREGISTER (`when`: 0 the GPU's last UVM release, 2 the UVM kernel
/// channel stopped taking pushes); the RM API node's lock and `nv_rs_uvm_lock` held, the service mutex not.
#[inline(never)]
fn release_buffer(g: &mut Ga10xGpu, when: u64) {
    let me: *mut Ga10xGpu = g;
    // stopped before the channel went; again here (idempotent) in case that hook did not run
    unsafe { nv_rs_uvm_r620_fault_poll_stop() };
    let (token, cpu, pages, stats, left) = {
        let svc = Svc::lock();
        let f = svc.faults();
        if !f.registered || f.owed || f.layer != me {
            return;
        }
        let lock = ServiceLock::taken();
        let mut hw = Hw::of(f);
        rs::stop(&mut hw, &lock, &mut f.st);
        let left = unsafe { (*f.table).len };
        let out = (f.token, f.cpu, f.pages, f.st.stats, left);
        clear_registration(f);
        out
    };
    note_stats(g.pci, &stats, left);
    let r = {
        let mut buf = Buf {
            g: &mut *g,
            token,
            cpu,
            pages,
        };
        rs::unregister(&mut buf)
    };
    unregistered(g.pci, r, pages, when);
}

fn note_stats(pci: *mut c_void, s: &rs::Stats, left: u32) {
    ga10x_gsp::note(
        pci,
        b"R620 faults: serviced since the registration (passes, entries fetched, cancels global | by VA << 32, replays | prefetch filter toggles << 32 | channels still entered << 48)\0",
        s.passes,
        s.fetched,
        s.cancels_global | s.cancels_va << 32,
        s.replays | (s.prefetch_disables + s.prefetch_enables) << 32 | u64::from(left) << 48,
    );
}

fn unregistered(pci: *mut c_void, r: Unregistered, pages: u32, at_session_end: u64) {
    match r {
        Unregistered::Freed => ga10x_gsp::note(
            pci,
            b"R620 faults: UNREGISTER_FAULT_BUFFER answered, pages freed (pages, 0 last UVM release | 1 session end | 2 the UVM channel was lost, 0, 0)\0",
            u64::from(pages),
            at_session_end,
            0,
            0,
        ),
        Unregistered::Refused(_) | Unregistered::NoAnswer(_) => {
            let (value, no_answer) = match r {
                Unregistered::NoAnswer(e) => (errno_note(Some(e)), 1),
                Unregistered::Refused(st) => (u64::from(st), 0),
                Unregistered::Freed => (0, 0),
            };
            {
                let svc = Svc::lock();
                let f = svc.faults();
                f.kept = f.kept.saturating_add(1);
            }
            ga10x_gsp::error(
                pci,
                b"R620 faults: UNREGISTER_FAULT_BUFFER not confirmed, the buffer's pages are kept (status or errno, 1 no answer, pages, 0 last UVM release | 1 session end | 2 the UVM channel was lost)\0",
                value,
                no_answer,
                u64::from(pages),
                at_session_end,
            );
        }
    }
}

/// The R620 session ends (`gsp_client::r620_unpublish`, on the runtime worker, the RM API node's lock held, before the
/// UVM kernel channel stops taking pushes): the poller stops, prefetch faults are enabled again, and the buffer's
/// UNREGISTER is owed to the stopping worker ([`teardown`]), which owns GSP-RM's queues then.
pub(crate) fn session_end(g: &mut Ga10xGpu) {
    if mode() != 2 {
        return;
    }
    let me: *mut Ga10xGpu = g;
    unsafe { nv_rs_uvm_r620_fault_poll_stop() };
    let svc = Svc::lock();
    let f = svc.faults();
    if !f.registered || f.owed || f.layer != me {
        return;
    }
    let lock = ServiceLock::taken();
    let mut hw = Hw::of(f);
    rs::stop(&mut hw, &lock, &mut f.st);
    let left = unsafe { (*f.table).len };
    unsafe { (*f.table).clear() };
    f.owed = true;
    note_stats(f.pci, &f.st.stats, left);
}

/// The worker's side of an UNREGISTER at the session's end: the control through `control`, the pages freed after a 0.
struct Stopping<F: FnMut(u32) -> Result<u32, i32>> {
    control: F,
    token: u64,
}

impl<F: FnMut(u32) -> Result<u32, i32>> BufferIo for Stopping<F> {
    fn internal_control(&mut self, cmd: u32, _params: &mut [u8]) -> Result<u32, i32> {
        (self.control)(cmd)
    }

    fn alloc_pages(&mut self, _pages: u32) -> Result<(), i32> {
        Err(ENOMEM)
    }

    fn page_dma(&mut self, _index: u32) -> Option<u64> {
        None
    }

    fn free_pages(&mut self) {
        if self.token != 0 {
            unsafe { nv_rs_rmapi_os_free_pages(self.token) };
        }
        self.token = 0;
    }
}

/// The session's end on the runtime worker (`gsp_bringup::r620_scrub_teardown`, after the UVM kernel channel's client
/// free, before GSP-RM's unload): when the session ended with the buffer registered ([`session_end`]), its UNREGISTER
/// goes through `control` (a GSP_RM_CONTROL from the stopping worker on GSP-RM's internal client and subdevice with
/// no parameters, `(command) -> status or errno`), and the pages after a 0 answer; otherwise they are kept.
pub(crate) fn teardown(g: &mut Ga10xGpu, control: impl FnMut(u32) -> Result<u32, i32>) {
    if mode() != 2 {
        return;
    }
    let me: *mut Ga10xGpu = g;
    let (token, pages) = {
        let svc = Svc::lock();
        let f = svc.faults();
        if !f.registered || !f.owed || f.layer != me {
            return;
        }
        let out = (f.token, f.pages);
        clear_registration(f);
        out
    };
    let r = rs::unregister(&mut Stopping { control, token });
    unregistered(g.pci, r, pages, 1);
}

/// Module unload (`nv_rs_uvm_node_cleanup`, the poller stopped): the servicer's heap goes when no buffer is
/// registered; a buffer still registered keeps it (its session's stop did not run).
pub(crate) fn module_exit() {
    let svc = Svc::lock();
    let f = svc.faults();
    if f.registered {
        return;
    }
    unsafe {
        if !f.work.is_null() {
            nv_rs_uvm_kvfree(f.work.cast());
        }
        if !f.table.is_null() {
            nv_rs_uvm_kvfree(f.table.cast());
        }
    }
    f.work = ptr::null_mut();
    f.table = ptr::null_mut();
}
