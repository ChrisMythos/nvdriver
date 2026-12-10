//! GA10x kernel-side memory for a GPU run by GSP-RM 580.178.04.
//!
//! With GSP-RM, NVIDIA's kernel side keeps client video memory, page tables and CPU mappings; GSP-RM keeps the
//! engines. This is that memory side (NVIDIA: `gpu_gspclient.c`, `kern_bus_gm107.c`, `kern_gmmu_tu102.c`; nouveau
//! `r535_bar_bar1_init`, `r535_mmu_vaspace_new`):
//!  - facts from `GET_GSP_STATIC_INFO`: the FB regions, GSP-RM's BAR1 / BAR2 root page directories, its internal
//!    client / device / subdevice, the GPU UUID, the engines exposed;
//!  - video memory reached through the BAR0 window (`NV_PBUS_BAR0_WINDOW` 0x1700, 1 MiB at BAR0 0x700000;
//!    `kbusSetBAR0WindowVidOffset_GM107` is still the GA102 path);
//!  - an allocator for kernel-side objects at the top of the client heap (page tables, instance blocks, context
//!    buffers): 4 KiB pages, first fit in a bitmap, returned with their objects;
//!  - the BAR1 window: video memory 1:1 under GSP-RM's BAR1 root, 2 MiB pages (MMU format version 2: PDE =
//!    address >> 4 | aperture << 1, a 2 MiB PTE in the low half of a 16-byte PDE0 entry = address >> 4 | valid);
//!  - TLB invalidates through `NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE` (`kgmmuCommitTlbInvalidate_TU102`);
//!  - VA spaces whose page tables the kernel side owns, with GSP-RM's server-reserved range.
//!
//! Callers hold the RM API node's lock, or are the boot before the GPU is published.
//!
//! The same layer serves the R620 Ada session (`gsp_client.rs`): there the runtime worker owns the GPU's registers
//! between requests, so the PRAMIN window and the TLB invalidate (`Ga10xMem::r620`) run on that worker, under the
//! register lock it holds while it serves one (`gsp_bringup::r620_mem_op`). The bookkeeping stays with the caller.
//! Its zero fills of the kernel-side area go through a write-combined BAR1 mapping of the client heap and the area
//! once the BAR1 window covers it ([`fb_zero`]), as stock CPU-RM writes video memory from the CPU through a
//! write-combined BAR; the same mapping zeroes every client grant before it is handed out ([`Ga10xMem::zero_client`]).
use core::ffi::c_void;

use crate::ga10x_gsp::{Bytes, Regs, EINVAL, EIO, ENOMEM, ENOSPC, ETIMEDOUT};
use nv_rs_core::gpu::ce_utils;
use nv_rs_core::gpu::ga10x_gsp as fw;
use nv_rs_core::gpu::gsp_client::{
    self as client, Aperture, InvalidateScope, PteUpdate, ServerPdeLevel,
};

unsafe extern "C" {
    fn nv_rs_ga10x_bar0_fill32(pci: *mut c_void, offset: u64, value: u32, count: u32) -> i32;
    fn nv_rs_pci_bar1_map(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_unmap(pci: *mut c_void);
    fn nv_rs_pci_bar1_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_bar1_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_bar1_int_map(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_int_unmap(pci: *mut c_void);
    fn nv_rs_pci_bar1_int_zero(pci: *mut c_void, offset: u64, bytes: u64, bar0_flush: u64) -> i32;
    fn nv_rs_pci_bar1_int_zero_client(
        pci: *mut c_void,
        offset: u64,
        bytes: u64,
        nonzero: *mut u64,
    ) -> i32;
    fn nv_rs_pci_read32_irq(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32_irq(pci: *mut c_void, offset: u64, value: u32) -> i32;
}

const PBUS_BAR0_WINDOW: u32 = 0x1700;
const PRAMIN: u32 = 0x70_0000;
/// `nv_rs_pci_bar1_int_zero`: the range is not in the write-combined BAR1 mapping (nothing was written).
const ENOENT: i32 = -2;
/// Fills from this size on go through BAR1 ([`Ga10xMem::bar1_zero`]); smaller ones (instance blocks, page
/// directories, USERD) stay on the PRAMIN window.
const BAR1_ZERO_MIN: u64 = 0x1_0000;
/// The most one call writes through BAR1: bounds how long it holds the PCI adapter's access mutex, as the PRAMIN path's
/// 1 MiB pieces do.
const BAR1_ZERO_PIECE: u64 = 0x40_0000;
const VF_MMU_INVALIDATE_PDB: u32 = client::VF_MMU_INVALIDATE_PDB;
const VF_MMU_INVALIDATE_UPDB: u32 = client::VF_MMU_INVALIDATE_UPPER_PDB;
const VF_MMU_INVALIDATE: u32 = client::VF_MMU_INVALIDATE;

/// Kernel-side video memory: 512 MiB at the top of the client heap.
pub(crate) const INTERNAL_BYTES: u64 = client::KERNEL_AREA_BYTES;
const INTERNAL_PAGES: usize = (INTERNAL_BYTES >> 12) as usize;

/// `SPLIT_VAS_SERVER_RM_MANAGED_VA_START`: GSP-RM's range in a kernel-managed VA space starts here (its size is
/// `gsp_client::SPLIT_VAS_SERVER_RM_MANAGED_VA_SIZE`).
pub(crate) const SPLIT_VAS_START: u64 = client::SPLIT_VAS_SERVER_RM_MANAGED_VA_START;

/// The directories [`Ga10xMem::vas_server_pdes`] builds for one kernel-managed VA space: PD3, PD2, PD1 and PD0, one
/// 4 KiB page each, allocated as one block from the root.
pub(crate) const SERVER_PDE_TABLES: u64 = 4 << 12;

/// MMU v2 PDE to video memory: address 53:8 = pa >> 12 (pa >> 4), aperture 2:1 = 1.
pub(crate) const fn pde_vid(pa: u64) -> u64 {
    (pa >> 4) | 0x2
}

/// MMU v2 PTE to video memory: valid, aperture 0, kind 0 (pitch).
pub(crate) const fn pte_vid(pa: u64) -> u64 {
    (pa >> 4) | 0x1
}

/// The memory side of one GA10x GPU. Valid all-zero.
pub(crate) struct Ga10xMem {
    pub regs: Regs,
    pub info: fw::StaticInfo,
    pub bar1_phys: u64,
    pub bar1_size: u64,
    /// User video memory nvdriver's allocator hands out: [heap_base, client_last].
    pub client_last: u64,
    pub int_floor: u64,
    pub int_top: u64,
    map: *mut u64,
    pub int_used: u64,
    pub int_peak: u64,
    /// VRAM [0, bar1_mapped) is at BAR1 [0, bar1_mapped).
    pub bar1_mapped: u64,
    /// The client heap and the kernel-side area, [heap_base & !0xfff, int_top), are mapped write-combined through
    /// BAR1 (R620 only: [`Self::map_bar1_wc`]): the kernel-side area's zero fills ([`fb_zero`]) and the zero of every
    /// client grant ([`Self::zero_client`]) go that way.
    pub bar1_wc: bool,
    /// The R620 Ada session's memory side (`gsp_client.rs`): the register primitives below go to the runtime worker
    /// unless the caller is that worker. False (all-zero) on a GA10x.
    pub r620: bool,
    /// R620 only: one bit per 2 MiB granule of the client heap [heap_base, client_last] that a client grant zeroed
    /// ([`Self::zero_client`]) touched, `touched_words` words on the heap (`gsp_client::touched_words`); the session's
    /// end zeroes what no row still holds ([`Self::sweep_touched`]).
    touched: *mut u64,
    touched_words: usize,
}

/// The teardown sweep zeroes at most this much per call of the BAR1 zero, then checks its deadline
/// ([`Ga10xMem::sweep_touched`]): 256 MiB, tens of milliseconds at the expected write-combined rate.
pub(crate) const SWEEP_CHUNK: u64 = 256 << 20;

/// What the R620 teardown sweep did ([`Ga10xMem::sweep_touched`]).
pub(crate) struct Sweep {
    /// Bytes zeroed.
    pub zeroed: u64,
    /// Bytes of touched granules a row or pin still holds: not zeroed.
    pub live: u64,
    /// The errno that stopped the sweep (or of the last range it skipped), 0 when none.
    pub error: i32,
}

// ---- the register primitives: the PRAMIN window and the TLB invalidate ----
//
// Direct BAR0 accesses. Every caller serializes them: a GA10x through the RM API node's lock (or the boot), the R620
// runtime worker by holding the GPU's register lock.

/// Points the 1 MiB window at `fb` (64 KiB steps); returns the BAR0 offset of `fb`.
fn window(regs: Regs, fb: u64) -> u32 {
    let want = (fb >> 16) as u32; // TARGET (25:24) 0: video memory
    if regs.rd(PBUS_BAR0_WINDOW) != want {
        regs.wr(PBUS_BAR0_WINDOW, want);
        let _ = regs.rd(PBUS_BAR0_WINDOW);
    }
    PRAMIN + (fb & 0xffff) as u32
}

pub(crate) fn fb_rd32(regs: Regs, fb: u64) -> u32 {
    let a = window(regs, fb);
    regs.rd(a)
}

pub(crate) fn fb_wr32(regs: Regs, fb: u64, v: u32) {
    let a = window(regs, fb);
    regs.wr(a, v);
}

pub(crate) fn fb_rd64(regs: Regs, fb: u64) -> u64 {
    let a = window(regs, fb);
    u64::from(regs.rd(a)) | u64::from(regs.rd(a + 4)) << 32
}

/// A BAR0 register read that reports a read the PCI adapter refused (`nv_rs_pci_read32_irq`'s status: the GPU was
/// removed or disconnected). All ones from a GPU the adapter still reads is a value, not a failure: a read that
/// fails on the bus without the adapter knowing it is not detected here.
fn try_reg_rd(regs: Regs, offset: u32) -> Result<u32, i32> {
    let mut v = u32::MAX;
    match unsafe { nv_rs_pci_read32_irq(regs.0, u64::from(offset), &mut v) } {
        0 => Ok(v),
        e => Err(e),
    }
}

/// A BAR0 register write that reports a write the PCI adapter refused ([`try_reg_rd`]'s write side).
fn try_reg_wr(regs: Regs, offset: u32, v: u32) -> Result<(), i32> {
    match unsafe { nv_rs_pci_write32_irq(regs.0, u64::from(offset), v) } {
        0 => Ok(()),
        e => Err(e),
    }
}

fn fb_try_rd32(regs: Regs, fb: u64) -> Result<u32, i32> {
    let a = window(regs, fb);
    try_reg_rd(regs, a)
}

/// [`fb_rd64`] with [`try_reg_rd`]'s failure.
fn fb_try_rd64(regs: Regs, fb: u64) -> Result<u64, i32> {
    let a = window(regs, fb);
    let low = try_reg_rd(regs, a)?;
    let high = try_reg_rd(regs, a + 4)?;
    Ok(u64::from(low) | u64::from(high) << 32)
}

pub(crate) fn fb_wr64(regs: Regs, fb: u64, v: u64) {
    let a = window(regs, fb);
    regs.wr(a, v as u32);
    regs.wr(a + 4, (v >> 32) as u32);
}

/// `bytes` (4-byte multiple) of `v` from `fb` through the PRAMIN window.
#[inline(never)]
pub(crate) fn fb_fill(regs: Regs, mut fb: u64, v: u32, mut bytes: u64) -> Result<(), i32> {
    while bytes > 0 {
        let a = window(regs, fb);
        let n = bytes.min(0x10_0000 - (fb & 0xffff));
        let rc = unsafe { nv_rs_ga10x_bar0_fill32(regs.0, u64::from(a), v, (n / 4) as u32) };
        if rc != 0 {
            return Err(rc);
        }
        fb += n;
        bytes -= n;
    }
    Ok(())
}

/// `bytes` (4-byte multiple) of zeros from `fb` through the kernel-side area's write-combined BAR1 mapping
/// (`nv_rs_pci_bar1_int_zero`; the 1:1 window makes the BAR1 offset the FB offset), in pieces that each end with the
/// write-combine flush and a read back through BAR1, after a PRAMIN read that flushes earlier window writes. That is
/// how stock CPU-RM sets video memory from the CPU (`memmgrMemSet` with `TRANSFER_TYPE_PROCESSOR`, mem_utils.c:714-720,
/// through the write-combined BAR mapping, kern_bus_gm107.c:1550-1554; flushed by `osFlushCpuWriteCombineBuffer` and
/// `kbusFlushSingle_GV100`'s read-to-flush, kern_bus_gm107.c:2778-2784, kern_bus_gv100.c:246-249 and :261-272). What
/// the mapping does not cover goes through the PRAMIN window ([`fb_fill`]). Run where [`fb_fill`] runs: the PRAMIN
/// read needs the window the register lock keeps.
#[inline(never)]
pub(crate) fn fb_zero(regs: Regs, mut fb: u64, mut bytes: u64) -> Result<(), i32> {
    while bytes > 0 {
        let n = bytes.min(BAR1_ZERO_PIECE);
        match unsafe { nv_rs_pci_bar1_int_zero(regs.0, fb, n, u64::from(PRAMIN)) } {
            0 => {
                fb += n;
                bytes -= n;
            }
            ENOENT => return fb_fill(regs, fb, 0, bytes),
            e => return Err(e),
        }
    }
    Ok(())
}

/// The run of `count` 4 KiB PTEs from entry `index` of the page table at `pt`: page `k` maps `pa + k * 4 KiB` in
/// `aperture` (`gsp_client::mmu_v2_pte_4k`), written through the PRAMIN window in entry order. The run stays inside
/// the table (`index + count <= 512`), so inside one 64 KiB window step. Stock writes the entries of one level
/// instance per transfer the same way (`_gmmuWalkCBMapNextEntries_RmAperture`, virt_mem_allocator_gm107.c:1894-1944,
/// called once per level instance by mmu_walk_map.c:163-169).
#[inline(never)]
fn fb_pte_run(
    regs: Regs,
    pt: u64,
    index: u64,
    count: u64,
    pa: u64,
    aperture: Aperture,
    kind: u8,
) -> Result<(), i32> {
    let end = index.checked_add(count).ok_or(EINVAL)?;
    if end > client::MMU_V2_PT_ENTRIES || pt & 0xfff != 0 {
        return Err(EINVAL);
    }
    // the last page's address must not wrap
    pa.checked_add(count << 12).ok_or(EINVAL)?;
    for k in 0..count {
        fb_wr64(
            regs,
            pt + (index + k) * 8,
            client::mmu_v2_pte_4k_kind(pa + (k << 12), aperture, kind),
        );
    }
    Ok(())
}

#[inline(never)]
fn fb_pte_clear(regs: Regs, pt: u64, index: u64, count: u64) -> Result<(), i32> {
    let end = index.checked_add(count).ok_or(EINVAL)?;
    if end > client::MMU_V2_PT_ENTRIES || pt & 0xfff != 0 {
        return Err(EINVAL);
    }
    for k in 0..count {
        fb_wr64(regs, pt + (index + k) * 8, 0);
    }
    Ok(())
}

/// The doorbell of a kernel channel: `NVC361_NOTIFY_CHANNEL_PENDING` at `vfPageOffset`, the VF registers
/// (`GPU_GET_VREG_OFFSET(DRF_BASE(NV_VIRTUAL_FUNCTION))`, 0xbb0000 on AD102: kern_gpu_tu102.c:287-299,
/// kernel_fifo_tu102.c:1311-1318), whatever window clients map (`r620_usermode_legacy` moves only theirs).
fn scrub_doorbell() -> Option<u32> {
    ce_utils::doorbell_register(nv_rs_core::rmapi::gpu::R620_USERMODE_BASE)
}

/// Whether `reg` is the kernel channels' doorbell ([`scrub_doorbell`]): the only register a [`MemOp::ScrubKick`]
/// writes besides the PRAMIN window.
fn scrub_doorbell_ok(reg: u32) -> bool {
    scrub_doorbell() == Some(reg)
}

/// Starts the R620 VRAM scrubber's copy-engine channel on its GPFIFO entries up to `put` (scrub plan S9-S11): what
/// stock's `channelFillGpFifo` does once the GP entry is written (channel_utils.c:507-567), with the channel's USERD
/// in the kernel-side video memory written through the PRAMIN window where stock writes it through a BAR1 mapping:
///  1. GPPut (`ce_utils::gp_put_address`) = `put` (channel_utils.c:519), after the flush that ends the GP entry's
///     writes (`osFlushCpuWriteCombineBuffer`, :507; here a full fence: the entry is in system memory the caller
///     wrote);
///  2. a read of the PRAMIN window, so the window write is in video memory before the doorbell can make host read
///     GPPut (`kbusFlushSingle_GV100` with BUS_FLUSH_VIDEO_MEMORY_VIA_PRAMIN_WINDOW, kern_bus_gv100.c:261-272: a
///     window write is snooped and redirected, not ordered with register writes). Stock's BAR1 store needs only the
///     write-combine flush (:527); this read is the layer's, for its PRAMIN write;
///  3. the work-submit `token` to the usermode `doorbell` (`kfifoUpdateUsermodeDoorbell_IMPL`,
///     kernel_fifo.c:4180-4209: a write-combine flush, then GPU_REG_WR32 of NVC361_NOTIFY_CHANNEL_PENDING +
///     vfPageOffset).
/// Plain values only, so a worker that serves it after its caller gave up touches no caller memory. `put` must be a
/// GPFIFO index (channel_utils.c:474) and `doorbell` a usermode doorbell ([`scrub_doorbell_ok`]); a write or read the
/// PCI adapter refused is the error, and nothing after it happens.
#[inline(never)]
fn scrub_kick(regs: Regs, userd: u64, put: u32, token: u32, doorbell: u32) -> Result<(), i32> {
    let gp_put = ce_utils::gp_put_address(userd).ok_or(EINVAL)?;
    if put >= ce_utils::NUM_COPY_BLOCKS || gp_put & 3 != 0 || !scrub_doorbell_ok(doorbell) {
        return Err(EINVAL);
    }
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    let a = window(regs, gp_put);
    try_reg_wr(regs, a, put)?;
    try_reg_rd(regs, PRAMIN)?;
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    try_reg_wr(regs, doorbell, token)
}

fn invalidate_wait(regs: Regs) -> Result<(), i32> {
    if crate::ga10x_gsp::poll_busy(200_000, || {
        regs.rd(VF_MMU_INVALIDATE) & client::VF_MMU_INVALIDATE_TRIGGER == 0
    }) {
        Ok(())
    } else {
        Err(ETIMEDOUT)
    }
}

/// TLB invalidate of `pdb` (0 = every PDB; else a page directory in video memory) after a page-table change of kind
/// `update`: `kgmmuInvalidateTlb_GM107` as `kgmmuCommitTlbInvalidate_TU102` commits it (`gsp_client::vf_tlb_invalidate`).
#[inline(never)]
pub(crate) fn tlb_invalidate(regs: Regs, pdb: u64, update: PteUpdate) -> Result<(), i32> {
    let scope = if pdb != 0 {
        InvalidateScope::Pdb {
            address: pdb,
            sysmem: false,
        }
    } else {
        InvalidateScope::AllPdbs
    };
    // `kbusFlushSingle_GV100` (kern_bus_gv100.c:261-272): BAR0 PRAMIN window writes (page
    // directory / page table updates) are snooped and redirected, not ordered with other BAR0
    // register writes (`VF_MMU_INVALIDATE_*`) unless a PRAMIN read precedes them.
    let _ = try_reg_rd(regs, PRAMIN);
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    let op = client::vf_tlb_invalidate(scope, update);
    invalidate_wait(regs)?;
    if let Some((low, high)) = op.pdb {
        regs.wr(VF_MMU_INVALIDATE_PDB, low);
        regs.wr(VF_MMU_INVALIDATE_UPDB, high);
    }
    regs.wr(VF_MMU_INVALIDATE, op.invalidate);
    invalidate_wait(regs)
}

/// One register primitive of the memory side, as the R620 runtime worker runs it for a caller on another thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemOp {
    /// A BAR0 register.
    RegRd(u32),
    RegWr(u32, u32),
    /// Video memory through the PRAMIN window.
    Rd32(u64),
    Wr32(u64, u32),
    Rd64(u64),
    Wr64(u64, u64),
    /// `bar1`: zeros the caller found inside the write-combined BAR1 mapping ([`Ga10xMem::bar1_zero`], [`fb_zero`]);
    /// otherwise the PRAMIN window ([`fb_fill`]).
    Fill {
        fb: u64,
        value: u32,
        bytes: u64,
        bar1: bool,
    },
    /// The page directory (0: every one) and what the page-table change did.
    TlbInvalidate(u64, PteUpdate),
    /// A run of 4 KiB PTEs in one page table ([`fb_pte_run`]): plain values only, so a worker that serves it after
    /// its caller gave up touches no caller memory.
    PteRun {
        pt: u64,
        index: u64,
        count: u64,
        pa: u64,
        aperture: Aperture,
        kind: u8,
    },
    /// Clears a run of 4 KiB PTEs in one page table ([`fb_pte_clear`]).
    PteClear {
        pt: u64,
        index: u64,
        count: u64,
    },
    /// The R620 VRAM scrubber's submission ([`scrub_kick`]): GPPut of the USERD at `userd` = `put`, the PRAMIN read
    /// flush, then `token` to the usermode `doorbell` register.
    ScrubKick {
        userd: u64,
        put: u32,
        token: u32,
        doorbell: u32,
    },
}

impl MemOp {
    /// Runs the primitive directly; the caller holds the GPU's register lock. Reads return the value read, or the
    /// PCI adapter's error when it refused the read ([`try_reg_rd`]).
    #[inline(never)]
    pub(crate) fn run(self, regs: Regs) -> Result<u64, i32> {
        match self {
            Self::RegRd(offset) => try_reg_rd(regs, offset).map(u64::from),
            Self::RegWr(offset, v) => {
                regs.wr(offset, v);
                Ok(0)
            }
            Self::Rd32(fb) => fb_try_rd32(regs, fb).map(u64::from),
            Self::Wr32(fb, v) => {
                fb_wr32(regs, fb, v);
                Ok(0)
            }
            Self::Rd64(fb) => fb_try_rd64(regs, fb),
            Self::Wr64(fb, v) => {
                fb_wr64(regs, fb, v);
                Ok(0)
            }
            Self::Fill {
                fb,
                value: 0,
                bytes,
                bar1: true,
            } => fb_zero(regs, fb, bytes).map(|()| 0),
            Self::Fill {
                fb, value, bytes, ..
            } => fb_fill(regs, fb, value, bytes).map(|()| 0),
            Self::TlbInvalidate(pdb, update) => tlb_invalidate(regs, pdb, update).map(|()| 0),
            Self::PteRun {
                pt,
                index,
                count,
                pa,
                aperture,
                kind,
            } => fb_pte_run(regs, pt, index, count, pa, aperture, kind).map(|()| 0),
            Self::PteClear { pt, index, count } => fb_pte_clear(regs, pt, index, count).map(|()| 0),
            Self::ScrubKick {
                userd,
                put,
                token,
                doorbell,
            } => scrub_kick(regs, userd, put, token, doorbell).map(|()| 0),
        }
    }
}

impl Ga10xMem {
    #[inline(never)]
    pub fn init(
        &mut self,
        pci: *mut c_void,
        info: fw::StaticInfo,
        bar1_phys: u64,
        bar1_size: u64,
    ) -> Result<(), i32> {
        self.regs = Regs(pci);
        self.info = info;
        self.bar1_phys = bar1_phys;
        self.bar1_size = bar1_size;
        let Some(area) = client::kernel_area(info.heap_base, info.heap_limit, INTERNAL_BYTES)
        else {
            return Err(ENOSPC);
        };
        self.int_top = area.top;
        self.int_floor = area.floor;
        self.client_last = area.client_last;
        let p = crate::ga10x_gsp::alloc_zeroed(INTERNAL_PAGES / 8).cast::<u64>();
        if p.is_null() {
            return Err(ENOMEM);
        }
        self.map = p;
        // R620: the granules of the client heap that grants touch, for the teardown sweep. Without it no grant could
        // be swept at the session's end, so the layer is not set up and every 0x40 allocation is refused (fail closed)
        if self.r620 {
            let words = client::touched_words(info.heap_base, self.client_last).ok_or(ENOSPC)?;
            let t = crate::ga10x_gsp::alloc_zeroed(words.checked_mul(8).ok_or(ENOSPC)?).cast::<u64>();
            if t.is_null() {
                return Err(ENOMEM);
            }
            self.touched = t;
            self.touched_words = words;
        }
        Ok(())
    }

    /// The memory side ends: the write-combined BAR1 mapping goes first (before the window under it can), then the
    /// allocator.
    pub fn fini(&mut self) {
        self.unmap_bar1_wc();
        if !self.map.is_null() {
            crate::ga10x_gsp::free(self.map.cast());
            self.map = core::ptr::null_mut();
        }
        if !self.touched.is_null() {
            crate::ga10x_gsp::free(self.touched.cast());
            self.touched = core::ptr::null_mut();
            self.touched_words = 0;
        }
    }

    /// The touched bitmap, empty when there is none.
    fn touched(&self) -> &[u64] {
        if self.touched.is_null() {
            return &[];
        }
        // `touched_words` words allocated in `init`, freed only in `fini`
        unsafe { core::slice::from_raw_parts(self.touched, self.touched_words) }
    }

    fn touched_mut(&mut self) -> &mut [u64] {
        if self.touched.is_null() {
            return &mut [];
        }
        unsafe { core::slice::from_raw_parts_mut(self.touched, self.touched_words) }
    }

    // ---- video memory through the BAR0 window ----

    /// An R620 session's primitive, run by its runtime worker: `None` on a GA10x and on the worker itself (direct).
    fn remote(&self, op: MemOp) -> Option<Result<u64, i32>> {
        if !self.r620 {
            return None;
        }
        crate::gsp_bringup::r620_mem_op(self.regs.0, op)
    }

    /// A BAR0 register of the GPU (all ones when a remote read failed).
    pub fn reg_rd(&self, offset: u32) -> u32 {
        if let Some(r) = self.remote(MemOp::RegRd(offset)) {
            return r.map_or(u32::MAX, |v| v as u32);
        }
        self.regs.rd(offset)
    }

    pub fn reg_wr(&self, offset: u32, v: u32) {
        if self.remote(MemOp::RegWr(offset, v)).is_some() {
            return;
        }
        self.regs.wr(offset, v)
    }

    /// A failed remote read reads as all ones, as a read of a GPU that fell off the bus.
    pub fn rd32(&self, fb: u64) -> u32 {
        if let Some(r) = self.remote(MemOp::Rd32(fb)) {
            return r.map_or(u32::MAX, |v| v as u32);
        }
        fb_rd32(self.regs, fb)
    }

    pub fn wr32(&self, fb: u64, v: u32) {
        if self.remote(MemOp::Wr32(fb, v)).is_some() {
            return;
        }
        fb_wr32(self.regs, fb, v)
    }

    pub fn rd64(&self, fb: u64) -> u64 {
        if let Some(r) = self.remote(MemOp::Rd64(fb)) {
            return r.unwrap_or(u64::MAX);
        }
        fb_rd64(self.regs, fb)
    }

    pub fn wr64(&self, fb: u64, v: u64) {
        if self.remote(MemOp::Wr64(fb, v)).is_some() {
            return;
        }
        fb_wr64(self.regs, fb, v)
    }

    /// [`Self::rd64`] for a page-table walk: a failed read (remote, or one the PCI adapter refused) is an error,
    /// never a value to decode as an entry (all ones reads as a present PDE).
    fn try_rd64(&self, fb: u64) -> Result<u64, i32> {
        if let Some(r) = self.remote(MemOp::Rd64(fb)) {
            return r;
        }
        fb_try_rd64(self.regs, fb)
    }

    /// [`Self::wr64`] for a page-table entry: a write the runtime worker did not confirm is an error. Direct access
    /// only when there is no worker to ask (a GA10x, or the worker itself).
    fn try_wr64(&self, fb: u64, v: u64) -> Result<(), i32> {
        if let Some(r) = self.remote(MemOp::Wr64(fb, v)) {
            return r.map(|_| ());
        }
        fb_wr64(self.regs, fb, v);
        Ok(())
    }

    /// `bytes` (4-byte multiple) of `v` from `fb`. Callers write the same pages through the PRAMIN window next: a fill
    /// through BAR1 is written and flushed when this returns ([`fb_zero`]); one through the PRAMIN window is ordered
    /// before those writes by taking the same path.
    #[inline(never)]
    pub fn fill(&self, fb: u64, v: u32, bytes: u64) -> Result<(), i32> {
        let op = MemOp::Fill {
            fb,
            value: v,
            bytes,
            bar1: self.bar1_zero(fb, v, bytes),
        };
        if let Some(r) = self.remote(op) {
            return r.map(|_| ());
        }
        op.run(self.regs).map(|_| ())
    }

    /// Whether a fill goes through the write-combined BAR1 mapping ([`fb_zero`]): zeros of at least
    /// [`BAR1_ZERO_MIN`] bytes, all inside both the mapped kernel-side area and the BAR1 window. An R620 session
    /// only (it alone maps the area); every other fill keeps the PRAMIN window, as does each fill before the mapping
    /// exists (the BAR1 window's own tables).
    fn bar1_zero(&self, fb: u64, v: u32, bytes: u64) -> bool {
        self.r620
            && self.bar1_wc
            && v == 0
            && bytes >= BAR1_ZERO_MIN
            && fb >= self.int_floor
            && fb
                .checked_add(bytes)
                .is_some_and(|end| end <= self.int_top && end <= self.bar1_mapped)
    }

    /// Maps the client heap and the kernel-side area, [heap_base & !0xfff, int_top) (contiguous: the area is split off
    /// the heap's top, `gsp_client::kernel_area`), through BAR1 write-combined: the area's zero fills ([`fb_zero`])
    /// and the zero of every client grant ([`Self::zero_client`]). Only once the BAR1 window maps all of it
    /// (`bar1_identity`: BAR1 offset = FB offset), and only for an R620 session. One mapping, so one PAT reservation
    /// (write-combining), made before any client exists; the client mappings of the heap that `map_video` hands out
    /// are write-combined too (rmapi_node.c), so none conflicts with it. The UC- probe of `bar1_check` is unmapped
    /// before this runs. Undone by [`Self::fini`], or with the PCI lease (`nv_rs_pci_release`).
    #[inline(never)]
    pub fn map_bar1_wc(&mut self) -> Result<(), i32> {
        let from = self.info.heap_base & !0xfff;
        if !self.r620 || self.bar1_wc || from >= self.int_top || self.int_top > self.bar1_mapped {
            return Err(EINVAL);
        }
        let bytes = self.int_top - from;
        match unsafe { nv_rs_pci_bar1_int_map(self.regs.0, from, bytes) } {
            0 => {
                self.bar1_wc = true;
                Ok(())
            }
            e => Err(e),
        }
    }

    /// Zeroes `bytes` of client video memory at `fb` through the write-combined BAR1 mapping before the frames
    /// become a client's (the R620 VRAM scrub, Stage 1: `KernelOs::zero_video`). Runs on the requester's thread:
    /// CPU stores through BAR1 need neither the runtime worker nor the GPU's register lock, and the caller holds the
    /// RM API node's lock, which keeps the mapping alive (`nv_rs_pci_bar1_int_zero_client`). `Ok(pieces)`: how many
    /// 16 MiB pieces read back non-zero after their flush (a GPU writer racing through a stale translation; the
    /// zero itself completed). ENOENT: no mapping; EINVAL: not a client-heap range inside the window
    /// (`gsp_client::client_zero_ok`), so the kernel-side area and GSP-RM's memory above it are never written here.
    /// A zeroed range marks its granules touched: a client owns them next, and the session's end sweeps them
    /// ([`Self::sweep_touched`]).
    #[inline(never)]
    pub fn zero_client(&mut self, fb: u64, bytes: u64) -> Result<u64, i32> {
        let nonzero = self.zero_range(fb, bytes)?;
        let (base, last) = (self.info.heap_base, self.client_last);
        // inside the heap and the bitmap: client_zero_ok held, and the bitmap spans the heap
        let _ = client::touched_mark(self.touched_mut(), base, last, fb, bytes);
        Ok(nonzero)
    }

    /// Marks client video memory `[fb, fb + bytes)` touched, as [`Self::zero_client`] does, for a range the R620 VRAM
    /// scrubber's copy engine zeroes instead (`ga10x_scrub::client_submit`, scrub plan S11): a client owns it next,
    /// and the session's end sweeps it ([`Self::sweep_touched`]). A range outside the client heap marks nothing.
    pub fn mark_client(&mut self, fb: u64, bytes: u64) {
        let (base, last) = (self.info.heap_base, self.client_last);
        let _ = client::touched_mark(self.touched_mut(), base, last, fb, bytes);
    }

    /// The bounds check and the zero of [`Self::zero_client`], without the mark.
    fn zero_range(&self, fb: u64, bytes: u64) -> Result<u64, i32> {
        if !self.bar1_wc {
            return Err(ENOENT);
        }
        if !client::client_zero_ok(
            self.info.heap_base,
            self.client_last,
            self.bar1_mapped,
            fb,
            bytes,
        ) {
            return Err(EINVAL);
        }
        let mut nonzero = 0u64;
        match unsafe { nv_rs_pci_bar1_int_zero_client(self.regs.0, fb, bytes, &mut nonzero) } {
            0 => Ok(nonzero),
            e => Err(e),
        }
    }

    /// The R620 session ends (`gsp_client::r620_unpublish`, VRAM scrub Stage 1): zeroes every granule a client grant
    /// touched ([`Self::zero_client`]) that no row or pin in `live` (sorted by base) still holds, so freed client data
    /// does not outlive the session in video memory (`gsp_client::sweep_run`). Same path and bounds as a grant's zero,
    /// on the caller's thread, which holds the RM API node's lock (the mapping stays). A range the bounds refuse
    /// (EINVAL) is skipped; any other error (the GPU stopped answering: ENODEV, EIO) ends the sweep, and so does
    /// `deadline_ns` (monotonic; ETIMEDOUT), checked every [`SWEEP_CHUNK`] bytes: the sweep runs inside the runtime's
    /// stop, which its caller waits for only a bounded time.
    #[inline(never)]
    pub fn sweep_touched(&self, live: &[nv_rs_core::rmapi::memory::Extent], deadline_ns: u64) -> Sweep {
        let (base, last) = (self.info.heap_base, self.client_last);
        let bits = self.touched();
        let mut sweep = Sweep {
            zeroed: 0,
            live: client::touched_bytes(bits, base, last),
            error: 0,
        };
        let mut from = base;
        while let Some((first, run_last)) = client::sweep_run(bits, base, last, live, from) {
            sweep.live = sweep.live.saturating_sub(run_last - first + 1);
            // the zero takes 4-byte aligned ranges (the edges a live extent cuts are page aligned anyway)
            let stop = run_last.checked_add(1).map_or(u64::MAX & !3, |stop| stop & !3);
            let mut at = first.checked_next_multiple_of(4).unwrap_or(stop);
            while at < stop {
                if crate::ga10x_gsp::now_ns() >= deadline_ns {
                    sweep.error = ETIMEDOUT;
                    return sweep;
                }
                let n = (stop - at).min(SWEEP_CHUNK);
                match self.zero_range(at, n) {
                    Ok(_) => sweep.zeroed = sweep.zeroed.saturating_add(n),
                    Err(EINVAL) => {
                        // the rest of this run is skipped
                        sweep.error = EINVAL;
                        break;
                    }
                    Err(e) => {
                        sweep.error = e;
                        return sweep;
                    }
                }
                at += n;
            }
            match run_last.checked_add(1) {
                Some(next) => from = next,
                None => break,
            }
        }
        sweep
    }

    fn unmap_bar1_wc(&mut self) {
        if self.bar1_wc {
            unsafe { nv_rs_pci_bar1_int_unmap(self.regs.0) };
            self.bar1_wc = false;
        }
    }

    // ---- kernel-side video memory: 4 KiB pages, first fit ----

    fn bit(&self, i: usize) -> bool {
        unsafe { *self.map.add(i / 64) >> (i % 64) & 1 != 0 }
    }

    fn set_bits(&mut self, start: usize, n: usize, on: bool) {
        for i in start..start + n {
            let w = unsafe { &mut *self.map.add(i / 64) };
            if on {
                *w |= 1 << (i % 64);
            } else {
                *w &= !(1 << (i % 64));
            }
        }
    }

    /// `size` bytes at an address aligned to `align` (a power of two), zeroed; `None` when the area is full.
    #[inline(never)]
    pub fn alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        if self.map.is_null() || size == 0 {
            return None;
        }
        let n = (fw::align_up(size, 0x1000) >> 12) as usize;
        let step = (align.max(0x1000).next_power_of_two() >> 12) as usize;
        // the first page index whose address is aligned
        let floor_page = (self.int_floor >> 12) as usize;
        let r = (step - floor_page % step) % step;
        let mut i = r;
        while i + n <= INTERNAL_PAGES {
            match (i..i + n).find(|&k| self.bit(k)) {
                None => {
                    self.set_bits(i, n, true);
                    self.int_used += (n as u64) << 12;
                    self.int_peak = self.int_peak.max(self.int_used);
                    let pa = self.int_floor + ((i as u64) << 12);
                    if self.fill(pa, 0, (n as u64) << 12).is_err() {
                        self.free(pa, size);
                        return None;
                    }
                    return Some(pa);
                }
                Some(used) => {
                    // the first aligned index past the used page
                    let next = used + 1;
                    i = next + (r + step - next % step) % step;
                }
            }
        }
        crate::ga10x_gsp::error(
            self.regs.0,
            b"kernel-side video memory full (in use, wanted)\0",
            self.int_used,
            size,
            0,
            0,
        );
        None
    }

    /// Returns pages to the area; a range outside it or with free pages in it is refused (logged).
    #[inline(never)]
    pub fn free(&mut self, pa: u64, size: u64) {
        if pa == 0 || size == 0 || self.map.is_null() {
            return;
        }
        let size = fw::align_up(size, 0x1000);
        if pa < self.int_floor || pa + size > self.int_top || pa & 0xfff != 0 {
            crate::ga10x_gsp::error(
                self.regs.0,
                b"kernel-side free outside the area (pa, size)\0",
                pa,
                size,
                0,
                0,
            );
            return;
        }
        let start = ((pa - self.int_floor) >> 12) as usize;
        let n = (size >> 12) as usize;
        if (start..start + n).any(|k| !self.bit(k)) {
            crate::ga10x_gsp::error(
                self.regs.0,
                b"kernel-side free of pages not allocated (pa, size)\0",
                pa,
                size,
                0,
                0,
            );
            return;
        }
        self.set_bits(start, n, false);
        self.int_used -= size;
    }

    // ---- TLB ----

    /// TLB invalidate of `pdb` (0 = every PDB) after the layer's own mappings (BAR1, kernel-side contexts and
    /// directories), which only add translations.
    #[inline(never)]
    pub fn tlb_invalidate(&self, pdb: u64) -> Result<(), i32> {
        self.tlb_invalidate_after(pdb, PteUpdate::Upgrade)
    }

    /// TLB invalidate of `pdb` after unmapping / clearing PTEs (`PteUpdate::Downgrade`, including membar WAR).
    #[inline(never)]
    pub fn tlb_invalidate_downgrade(&self, pdb: u64) -> Result<(), i32> {
        self.tlb_invalidate_after(pdb, PteUpdate::Downgrade)
    }

    /// TLB invalidate of `pdb` (0 = every PDB) after a page-table change of kind `update`.
    fn tlb_invalidate_after(&self, pdb: u64, update: PteUpdate) -> Result<(), i32> {
        if let Some(r) = self.remote(MemOp::TlbInvalidate(pdb, update)) {
            return r.map(|_| ());
        }
        tlb_invalidate(self.regs, pdb, update)
    }

    // ---- BAR1 ----

    /// Maps video memory 1:1 into BAR1 under GSP-RM's BAR1 root (2 MiB pages), then checks a word both ways. The
    /// extent is published (`bar1_mapped`) only once the invalidate and the check succeeded; on any failure the
    /// tables go back.
    #[inline(never)]
    pub fn bar1_identity(&mut self) -> Result<(), i32> {
        let len = self
            .bar1_size
            .min(fw::align_up(self.info.fb_length, 512 << 20));
        let n_pd0 = (len >> 29) as usize; // one PD0 (256 x 2 MiB) per 512 MiB
        if n_pd0 == 0 || len > (512 << 30) {
            return Err(EINVAL);
        }
        let root = self.info.bar1_pde;
        // the entry a rollback restores: a read that failed gives nothing to restore
        let old = self.try_rd64(root)?;
        let pd2 = self.alloc(0x1000, 0x1000);
        let pd1 = self.alloc(0x1000, 0x1000);
        let pd0 = self.alloc((n_pd0 as u64) << 12, 0x1000);
        let (Some(pd2), Some(pd1), Some(pd0)) = (pd2, pd1, pd0) else {
            for p in [pd2, pd1].into_iter().flatten() {
                self.free(p, 0x1000);
            }
            if let Some(p) = pd0 {
                self.free(p, (n_pd0 as u64) << 12);
            }
            return Err(ENOMEM);
        };
        let mut va = 0u64;
        while va < len {
            self.wr64(pd0 + (va >> 21) * 16, pte_vid(va));
            va += 2 << 20;
        }
        for i in 0..n_pd0 as u64 {
            self.wr64(pd1 + 8 * i, pde_vid(pd0 + (i << 12)));
        }
        self.wr64(pd2, pde_vid(pd1));
        self.wr64(root, pde_vid(pd2));
        let _ = self.rd32(root);
        let r = self.tlb_invalidate(0).and_then(|()| self.bar1_check());
        if let Err(e) = r {
            // The old root goes back, which removes the new translations: a downgrade
            // (`kgmmuInvalidateTlb_GM107` gives a non-BAR2 PTE downgrade the membar WAR,
            // kern_gmmu_gm107.c:231-236). The tables are reused only once the root no longer
            // points at them and the TLBs dropped them; when the write is not confirmed or that
            // invalidate fails they stay allocated (a leak, not a reuse).
            let restored = self
                .try_wr64(root, old)
                .and_then(|()| self.tlb_invalidate_after(0, PteUpdate::Downgrade));
            if restored.is_ok() {
                self.free(pd0, (n_pd0 as u64) << 12);
                self.free(pd1, 0x1000);
                self.free(pd2, 0x1000);
            }
            crate::ga10x_gsp::error(
                self.regs.0,
                b"BAR1 window: check failed, taken back (error)\0",
                e as u64,
                0,
                0,
                0,
            );
            return Err(e);
        }
        self.bar1_mapped = len;
        crate::ga10x_gsp::note(
            self.regs.0,
            b"BAR1 window: VRAM 1:1 (bytes, PD2, PD1, PD0)\0",
            len,
            pd2,
            pd1,
            pd0,
        );
        Ok(())
    }

    /// A word written through the BAR0 window reads back through BAR1, and the other way round.
    #[inline(never)]
    fn bar1_check(&self) -> Result<(), i32> {
        let va = self.info.heap_base + 0x1000;
        let pci = self.regs.0;
        if unsafe { nv_rs_pci_bar1_map(pci, va, 0x1000) } != 0 {
            return Err(EIO);
        }
        self.wr32(va, 0x6a10_2b1a);
        let (mut got, mut flush) = (0u32, 0u32);
        unsafe {
            nv_rs_pci_bar1_read32(pci, 0, &mut got);
            nv_rs_pci_bar1_write32(pci, 4, 0x51de_0ba1);
            nv_rs_pci_bar1_read32(pci, 4, &mut flush);
            nv_rs_pci_bar1_unmap(pci);
        }
        let back = self.rd32(va + 4);
        self.wr32(va, 0);
        self.wr32(va + 4, 0);
        crate::ga10x_gsp::note(
            pci,
            b"BAR1 check: window->BAR1, BAR1->window (want 6a102b1a, 51de0ba1)\0",
            u64::from(got),
            u64::from(back),
            0,
            0,
        );
        if got == 0x6a10_2b1a && back == 0x51de_0ba1 {
            Ok(())
        } else {
            Err(EIO)
        }
    }

    // ---- VA spaces the kernel side manages ----

    /// The page directories of a new kernel-managed VA space down to the PD0 that covers GSP-RM's reserved range,
    /// and `NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS` (0xb8 bytes) for them: levels PD3 0x20 bytes
    /// (shift 47), PD2 / PD1 / PD0 0x1000 bytes (38 / 29 / 21), video memory, 2 MiB pages, as NVIDIA's kernel side
    /// sent them on this card. `pd[0]` is the root. The four are one [`SERVER_PDE_TABLES`] block from the root
    /// (`pd[i] = pd[0] + i * 0x1000`), so a space that nothing else extends goes back with one free of the root
    /// and no read of its entries (`ga10x_objects::vas_release`). On an error nothing is left.
    #[inline(never)]
    pub fn vas_server_pdes(&mut self, params: &mut [u8], pd: &mut [u64; 4]) -> Result<(), i32> {
        const SHIFT: [u32; 4] = [47, 38, 29, 21];
        const SIZE: [u64; 4] = [0x20, 0x1000, 0x1000, 0x1000];
        let va = SPLIT_VAS_START;
        if params.len() < 0xb8 {
            return Err(EINVAL);
        }
        let root = self.alloc(SERVER_PDE_TABLES, 0x1000).ok_or(ENOMEM)?;
        for (i, p) in pd.iter_mut().enumerate() {
            *p = root + ((i as u64) << 12);
        }
        // PD3[48:47] -> PD2, PD2[46:38] -> PD1, PD1[37:29] -> PD0 (PD0's entries are GSP-RM's)
        for i in 0..3 {
            let index = (va >> SHIFT[i]) & if i == 0 { 0x3 } else { 0x1ff };
            self.wr64(pd[i] + 8 * index, pde_vid(pd[i + 1]));
        }
        let level = |i: usize| ServerPdeLevel {
            address: pd[i],
            size: SIZE[i],
            aperture: client::GMMU_APERTURE_VIDEO,
            page_shift: SHIFT[i] as u8,
        };
        let r = client::encode_copy_server_reserved_pdes(
            params,
            va,
            &[level(0), level(1), level(2), level(3)],
        );
        if r.is_err() {
            // nobody got the addresses
            self.free(root, SERVER_PDE_TABLES);
            return Err(EINVAL);
        }
        Ok(())
    }

    /// The child table an MMU v2 directory entry points to, made (zeroed, from the kernel-side area) when absent.
    /// A failed read or write of the entry is the error: nothing is decoded from a read that did not happen. A new
    /// child whose entry write failed stays allocated (the worker may still have written it: a leak, not a reuse).
    #[inline(never)]
    fn pde_child(&mut self, table: u64, off: u64) -> Result<u64, i32> {
        let e = self.try_rd64(table + off)?;
        if (e >> 1) & 3 != 0 {
            return Ok(((e >> 8) & ((1 << 46) - 1)) << 12);
        }
        let child = self.alloc(0x1000, 0x1000).ok_or(ENOMEM)?;
        self.try_wr64(table + off, pde_vid(child))?;
        Ok(child)
    }

    #[inline(never)]
    fn pde_child_ro(&self, table: u64, off: u64) -> Result<Option<u64>, i32> {
        let e = self.try_rd64(table + off)?;
        if (e >> 1) & 3 != 0 {
            Ok(Some(((e >> 8) & ((1 << 46) - 1)) << 12))
        } else {
            Ok(None)
        }
    }

    /// Maps `bytes` (whole 4 KiB pages, the last one partial) from `va` to `pa` in the kernel-managed space with root
    /// `root` (PD3) using PTE kind 0.
    #[inline(never)]
    pub fn map4k_range(
        &mut self,
        root: u64,
        va: u64,
        pa: u64,
        bytes: u64,
        aperture: Aperture,
    ) -> Result<(), i32> {
        self.map4k_range_kind(root, va, pa, bytes, aperture, 0)
    }

    /// Like [`Self::map4k_range`], with explicit `NV_MMU_VER2_PTE_KIND` (`kind`).
    #[inline(never)]
    pub fn map4k_range_kind(
        &mut self,
        root: u64,
        va: u64,
        pa: u64,
        bytes: u64,
        aperture: Aperture,
        kind: u8,
    ) -> Result<(), i32> {
        let pages = bytes.div_ceil(0x1000);
        // PD2, PD1, PD0, PT of the last table walked, and a VA it maps
        let mut walked: Option<(u64, [u64; 4])> = None;
        let mut done = 0u64;
        while done < pages {
            let off = done << 12;
            let v = va.checked_add(off).ok_or(EINVAL)?;
            let p = pa.checked_add(off).ok_or(EINVAL)?;
            let (keep, mut t) = match walked {
                Some((prev, t)) => (client::mmu_v2_walk_shared(prev, v), t),
                None => (0, [0; 4]),
            };
            if keep < 1 {
                t[0] = self.pde_child(root, ((v >> 47) & 3) * 8)?;
            }
            if keep < 2 {
                t[1] = self.pde_child(t[0], ((v >> 38) & 0x1ff) * 8)?;
            }
            if keep < 3 {
                t[2] = self.pde_child(t[1], ((v >> 29) & 0x1ff) * 8)?;
            }
            if keep < 4 {
                t[3] = self.pde_child(t[2], ((v >> 21) & 0xff) * 16 + 8)?;
            }
            walked = Some((v, t));
            let count = client::mmu_v2_pte_run(v, pages - done);
            self.pte_run(t[3], (v >> 12) & 0x1ff, count, p, aperture, kind)?;
            done += count;
        }
        Ok(())
    }

    /// Clears `bytes` (whole 4 KiB pages) of 4 KiB PTEs from `va` in the kernel-managed space `root`, skipping
    /// absent page directories/tables without allocating.
    #[inline(never)]
    pub fn unmap4k_range(&self, root: u64, va: u64, bytes: u64) -> Result<(), i32> {
        let pages = bytes.div_ceil(0x1000);
        let mut done = 0u64;
        while done < pages {
            let off = done << 12;
            let v = va.checked_add(off).ok_or(EINVAL)?;
            let count = client::mmu_v2_pte_run(v, pages - done);
            if let Some(pd2) = self.pde_child_ro(root, ((v >> 47) & 3) * 8)?
                && let Some(pd1) = self.pde_child_ro(pd2, ((v >> 38) & 0x1ff) * 8)?
                && let Some(pd0) = self.pde_child_ro(pd1, ((v >> 29) & 0x1ff) * 8)?
                && let Some(pt) = self.pde_child_ro(pd0, ((v >> 21) & 0xff) * 16 + 8)?
            {
                self.pte_clear(pt, (v >> 12) & 0x1ff, count)?;
            }
            done += count;
        }
        Ok(())
    }

    /// One page table's run of PTEs ([`fb_pte_run`]); on an R620 session from another thread, one request to the
    /// runtime worker. A run the worker did not confirm is an error.
    fn pte_run(
        &self,
        pt: u64,
        index: u64,
        count: u64,
        pa: u64,
        aperture: Aperture,
        kind: u8,
    ) -> Result<(), i32> {
        let op = MemOp::PteRun {
            pt,
            index,
            count,
            pa,
            aperture,
            kind,
        };
        if let Some(r) = self.remote(op) {
            return r.map(|_| ());
        }
        op.run(self.regs).map(|_| ())
    }

    fn pte_clear(&self, pt: u64, index: u64, count: u64) -> Result<(), i32> {
        let op = MemOp::PteClear { pt, index, count };
        if let Some(r) = self.remote(op) {
            return r.map(|_| ());
        }
        op.run(self.regs).map(|_| ())
    }

    /// Rings the R620 VRAM scrubber's channel (`ga10x_scrub`): GPPut of its USERD at `userd` (kernel-side video
    /// memory) = `put`, then its work-submit `token` to the kernel channels' doorbell ([`scrub_doorbell`],
    /// [`scrub_kick`]); from another thread one request to the runtime worker, which owns the registers and the PRAMIN
    /// window, directly on the worker. A kick the worker did not confirm is an error. R620 only.
    pub fn scrub_kick(&self, userd: u64, put: u32, token: u32) -> Result<(), i32> {
        // the USERD is one of the layer's own pages: a wrong address never becomes a PRAMIN write elsewhere
        let in_area = userd >= self.int_floor
            && userd
                .checked_add(ce_utils::USERD_GP_PUT as u64 + 4)
                .is_some_and(|end| end <= self.int_top);
        if !self.r620 || !in_area {
            return Err(EINVAL);
        }
        let doorbell = scrub_doorbell().ok_or(EINVAL)?;
        let op = MemOp::ScrubKick {
            userd,
            put,
            token,
            doorbell,
        };
        if let Some(r) = self.remote(op) {
            return r.map(|_| ());
        }
        op.run(self.regs).map(|_| ())
    }

    /// `GspStaticConfigInfo.engineCaps` by `NV2080_ENGINE_TYPE` (on an RTX 3090: GR0 1, COPY0..4 9..0xd, NVDEC0
    /// 0x13, NVENC0 0x1b, SW 0x22, SEC2 0x26, OFA 0x33). NVIDIA's kernel side exposes all but SEC2 and COPY4 (its
    /// GET_ENGINES_V2 and CE_GET_ALL_CAPS answers on this card; CE4 work faults with RC 71 when a client uses it).
    /// The stock 620.73.04 answers on an RTX 4090 (AD102) leave out the same two (captures/stock-ad102). On the R620
    /// session the lists being shaped are GSP-RM's own (GET_ENGINES_V2, CE_GET_ALL_CAPS), so only those two
    /// exclusions apply: the decoded static-info caps are not consulted. On the RTX 4090 they read 0x30083e02 /
    /// 0x80044, which is GSP-RM's engine list in NV2080 numbering rather than the RM numbering
    /// `gpuGetRmEngineTypeCapsFromGMCEngineIdMasks` should give (0x20003e02 / 0x400220c0); until that decode is
    /// understood they must not gate what clients see.
    pub fn engine_exposed(&self, t: u32) -> bool {
        if t == 0x26 || t == 0xd || t >= 96 {
            return false;
        }
        if self.r620 {
            return true;
        }
        self.info.engine_caps[(t / 32) as usize] & (1 << (t % 32)) != 0
    }
}

/// A heap buffer for one GSP-RM parameter block (kept off the stack).
pub(crate) fn params(len: usize) -> Result<Bytes, i32> {
    Bytes::zeroed(len.max(16))
}
