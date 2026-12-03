//! The R620 GPU's replayable MMU fault buffer, managed plan stage S3 (`nvdriver-work/notes/managed-plan.json`), behind
//! the module parameter `uvm_r620_faults` (uvm_node.c, default 0: nothing here runs, the module behaves as without it).
//! Step S3a, mode 1: a probe at the session's first UVM_REGISTER_GPU of the R620 GPU ([`gpu_retained`]), and klog
//! notes of the instance fields every retained channel reports ([`channel_retained`]). Nothing is registered and the
//! CPU writes no register. Mode 2 (register the buffer, poll it and service it cancel-only) is step S3b; in this build
//! it probes as mode 1 does.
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
//! register and its enable of that vector (tu102 dev_vm.h:54-113), with the lock-free BAR0 helper the S3b poller will
//! use (U5). The GV100 PFB PRI fault registers (0x100e2c..) are never touched.
//!
//! Locks: [`gpu_retained`] runs in `KernelUvmBackend::retain_gpu` (UVM_REGISTER_GPU) with the RM API node's lock and
//! `nv_rs_uvm_lock` held, after the UVM kernel channel's hook; its two controls go through the R620 runtime worker as
//! the UVM channel's build RPCs do, and no managed lock (`mmap_lock`) is held. The register reads take no lock
//! (`nv_rs_pci_read32_irq`, pci_adapter.c:866-877).
use core::ffi::c_void;

use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp;
use nv_rs_core::uvm::r620_faults::{self as rf, Answer, ProbeIo, ProbeReport, Unfit};
use nv_rs_core::uvm::va_space::ChannelInstance;

unsafe extern "C" {
    /// The `uvm_r620_faults` module parameter (uvm_node.c).
    fn nv_rs_uvm_r620_faults() -> u32;
    fn nv_rs_pci_read32_irq(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
}

/// `uvm_r620_faults`: 0 never, 1 probe, 2 (step S3b) register and cancel-only; anything else is 0.
pub(crate) fn mode() -> u32 {
    rf::faults_mode(unsafe { nv_rs_uvm_r620_faults() })
}

/// The fault buffer's state in the R620 session's layer (`Ga10xGpu::faults`). Valid all-zero; a new session's layer
/// starts over.
pub(crate) struct R620Faults {
    /// The probe ran in this session.
    pub probed: bool,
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

/// The UVM node retained the R620 GPU `gpu_id` (UVM_REGISTER_GPU; the RM API node's lock and the UVM lock held). With
/// `uvm_r620_faults` >= 1 the session's first registration probes the fault buffer, once per session.
#[inline(never)]
pub(crate) fn gpu_retained(gpu_id: u32) {
    let m = mode();
    if m == 0 {
        return;
    }
    let Some(g) = crate::gsp_client::r620_get(gpu_id) else {
        return;
    };
    if g.faults.probed {
        return;
    }
    g.faults.probed = true;
    probe(g, m);
}

const NONE: u64 = u64::MAX;

fn opt(v: Option<u32>) -> u64 {
    v.map_or(NONE, u64::from)
}

/// The S3a probe and its notes (every value in hex; `ffffffffffffffff`: not read or not known).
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
    if m == 2 {
        ga10x_gsp::note(
            pci,
            b"R620 faults: mode 2 (register, cancel-only) is not in this build, probe only (mode, 0, 0, 0)\0",
            u64::from(m),
            0,
            0,
            0,
        );
    }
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
/// instance pointer and VEID of the channel's fault packets in step S3b).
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
