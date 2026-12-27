//! Internal hardware Copy Engine (CE) physical-VRAM zero-scrubber for GSP-RM GPUs
//! (Turing through Blackwell, `0xc5b5..=0xcab5`).
//!
//! Allocates a private GSP-RM client, device, subdevice, small kernel-managed VA space
//! (`0x90f1`), kernel-privileged channel on an exposed async CE runlist, and CE object.
//! GPFIFO, one pushbuffer slot per GPFIFO entry, and a 1-word completion semaphore live in
//! coherent sysmem mapped into the scrubber's VA space. A slot is not rewritten until that
//! GPFIFO entry has completed. `LAUNCH_DMA` zeroes arbitrary physical VRAM offsets
//! (`SET_DST_PHYS_MODE = LOCAL_FB`, `DST_TYPE_PHYSICAL | REMAP_ENABLE | DISABLE_PLC`)
//! independent of BAR1 aperture size and with zero VRAM page-table churn.
//!
//! All entry points run under the RM API node's lock.

use core::sync::atomic::{fence, Ordering};

use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp::{self, DmaBuf, EINVAL, EIO, ENOMEM, ENOSPC, ETIMEDOUT};
use crate::ga10x_objects::{self as objs, SysPool};
use nv_rs_core::gpu::ga10x_gsp as fw;
use nv_rs_core::gpu::gv100_ce_scrub as ce;

const STATE_UNINIT: u8 = 0;
const STATE_ACTIVE: u8 = 1;
const STATE_FAILED: u8 = 2;

const SCRUB_CLIENT: u32 = 0xc1e0_f002;
const SCRUB_DEVICE: u32 = 0xcaf0_0100;
const SCRUB_SUBDEV: u32 = 0xcaf0_0101;
const SCRUB_GROUP: u32 = 0xcaf0_0102;
const SCRUB_VAS: u32 = 0xbaba_0142;
const SCRUB_CHAN: u32 = 0xbaba_0145;
const SCRUB_CE: u32 = 0xbaba_0146;

/// GPU VA layout above GSP-RM's server-reserved range (`0x1_0000_0000..0x1_2000_0000`)
/// and below `2^40` so 8-bit `GP_ENTRY1_GET_HI` (bits 39:32) holds the address directly.
/// One pushbuffer slot per GPFIFO entry. The synchronous scrubber waited out each push
/// before writing the single page again; async submission must not do that.
const SCRUB_GPFIFO_VA: u64 = 0x0000_0002_0000_0000;
const GPFIFO_OFF: u64 = 0x0000;
/// Stock's ring: `NUM_COPY_BLOCKS` (580.178.04 `ce_utils_sizes.h:27`), as many as its scrub list holds
/// (`MAX_SCRUB_ITEMS`, `mem_scrub.h:56`).
const GPFIFO_ENTRIES: u32 = 4096;
const PB_OFF: u64 = GPFIFO_OFF + (GPFIFO_ENTRIES as u64) * 8;
/// A slot holds the longest push this file encodes. The scratch has the same size, so an encoder cannot write more.
const PB_SLOT_DWORDS: usize = ce::LONGEST_PIPELINED_PUSH_DWORDS;
const PB_SLOT_BYTES: u64 = (PB_SLOT_DWORDS * 4) as u64;
const PB_BYTES: u64 = PB_SLOT_BYTES * (GPFIFO_ENTRIES as u64);
const SEM_OFF: u64 = PB_OFF + PB_BYTES;
const RING_BYTES: u64 = SEM_OFF + 0x1000;
const SCRUB_PB_VA: u64 = SCRUB_GPFIFO_VA + PB_OFF;
const SCRUB_SEM_VA: u64 = SCRUB_GPFIFO_VA + SEM_OFF;

/// `NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET + NV_VIRTUAL_FUNCTION_DOORBELL` (`0x00b8_0000 + 0x3_0090`),
/// shared across Turing through Blackwell (`kfifoUpdateUsermodeDoorbell_{TU102,GA100}`).
const VF_DOORBELL: u32 = 0x00bb_0090;
/// `GPPut` dword offset inside `USERD` (`Nv*Control.GPPut`).
const USERD_GPPUT_OFF: u64 = 0x8c;

const INIT_TIMEOUT_US: u64 = 500_000;
/// For a wait on the queue, up to all of it. The length of the ring does not add to that: a queued frame is SCRUBBING
/// (or a managed memory chunk whose recycling waits here), so it is not granted and freed again before its push has
/// ended, and a full ring is at most one zero of the video memory, which every load queues. Stock's waits end after
/// `GPU_TIMEOUT_DEFAULT` (`_scrubWaitAndSave`, `scrubberDestruct`): 4 s, or 30 s in compute mode (`osGetTimeoutParams`,
/// `os.c:2005`; 1.8 s on a vGPU host).
pub(crate) const SCRUB_TIMEOUT_US: u64 = 2_000_000;

/// Off-stack pushbuffer scratch (all callers hold `nv_rs_rmapi_node_lock`).
static mut SCRUB_PB_WORDS: [u32; PB_SLOT_DWORDS] = [0; PB_SLOT_DWORDS];
static mut SCRUB_PB_BYTES: [u8; PB_SLOT_DWORDS * 4] = [0; PB_SLOT_DWORDS * 4];

/// Chunks of the last successful [`submit_range`]. Consumed by the caller before the next
/// submit. 128 entries is 128 GiB at [`ce::MAX_PUSH_BYTES`]. Heaps above that fail the submit
/// before any push. The PMA spec does not mention this channel limit.
const NOTED_MAX: usize = 128;
/// Leave GPFIFO entries free: drain before a submit would pass this many in flight.
/// A slot is reused only after a full lap, which is already complete when fewer
/// than `GPFIFO_ENTRIES` pushes are outstanding. Not a PMA rule.
const GPFIFO_ROOM: u32 = GPFIFO_ENTRIES - 32;

const _: () = assert!(PB_OFF % 0x1000 == 0 && RING_BYTES % 0x1000 == 0);
const _: () = assert!(GPFIFO_ENTRIES.is_power_of_two() && NOTED_MAX < GPFIFO_ROOM as usize);

#[derive(Clone, Copy)]
struct NotedChunk {
    base: u64,
    len: u64,
    seq: u32,
}

static mut NOTED: [NotedChunk; NOTED_MAX] = [NotedChunk {
    base: 0,
    len: 0,
    seq: 0,
}; NOTED_MAX];
static mut NOTED_LEN: usize = 0;

/// Per-GPU internal CE scrubber state. Valid all-zero (`STATE_UNINIT`).
pub(crate) struct CeScrubber {
    state: u8,
    client_live: bool,
    chan_live: bool,
    engine: u32,
    copy_class: u32,
    work_token: u32,
    chid: u32,
    inst_pa: u64,
    userd_pa: u64,
    mthd_pa: u64,
    mthd_size: u64,
    ring: DmaBuf,
    gp_put: u32,
    seq: u32,
    /// Last seq submitted to the CE. `0` means nothing has been submitted. The next seq is
    /// `last_submit.wrapping_add(1).max(1)` so seq 0 is never a fence target
    /// (`scrub_seq_reached(0, 0)` is true).
    last_submit: u32,
    /// How many channels this GPU has had. The seqs of each begin at 1.
    pub(crate) channel: u32,
    /// `retire` stopped `SCRUB_CLIENT`. False when the client is still live.
    retire_clean: bool,
    /// `retire` ran and the RM node has not yet disarmed or held this gpu.
    needs_release: bool,
}

impl CeScrubber {
    /// Releases the coherent ring DMA buffer after `gsp.fini()` confirms GSP-RM and falcons
    /// are stopped (covers the rare case where an earlier `rm_free` failed during runtime).
    #[inline(never)]
    pub(crate) fn free_ring_after_gsp_stop(&mut self, sys: &mut SysPool) {
        if self.ring.live {
            sys.free_dma_buf(&mut self.ring);
        }
    }
}

/// Releases all kernel-side resources once GSP-RM no longer holds `SCRUB_CLIENT`.
#[inline(never)]
fn release_resources(g: &mut Ga10xGpu) {
    objs::release_kernel_vas(g, SCRUB_CLIENT, SCRUB_VAS);
    if g.scrub.inst_pa != 0 {
        g.mem.free(g.scrub.inst_pa, 0x1000);
        g.scrub.inst_pa = 0;
    }
    if g.scrub.userd_pa != 0 {
        g.mem.free(g.scrub.userd_pa, 0x1000);
        g.scrub.userd_pa = 0;
    }
    if g.scrub.mthd_pa != 0 {
        let (pa, sz) = (g.scrub.mthd_pa, g.scrub.mthd_size);
        g.scrub.mthd_pa = 0;
        g.scrub.mthd_size = 0;
        g.sys.free(pa, sz);
    }
    if g.scrub.ring.live {
        g.sys.free_dma_buf(&mut g.scrub.ring);
    }
    if g.scrub.chid != 0 {
        let chid = g.scrub.chid;
        g.scrub.chid = 0;
        g.objs.free_internal_chid(chid);
    }
}

/// Retires the CE scrubber channel: stops and frees `SCRUB_CLIENT` in GSP-RM and releases
/// kernel-side backing only once GSP-RM confirms the free. Returns `true` when retired cleanly.
/// Sets `needs_release` so the next alloc disarms or holds this gpu. Does not clear `scrub_rc`:
/// an RC delivered while `rm_free` drains the queue stays for [`take_fault`].
#[inline(never)]
fn retire(g: &mut Ga10xGpu) -> bool {
    g.scrub.state = STATE_FAILED;
    g.scrub.needs_release = true;
    g.scrub.retire_clean = false;
    if g.scrub.client_live {
        if g.scrub.chan_live {
            let mut stop_p = [1u8]; // NVA06F_CTRL_CMD_STOP_CHANNEL (bImmediate = 1)
            let _ = g.rm_control(SCRUB_CLIENT, SCRUB_CHAN, 0xa06f_0112, &mut stop_p);
        }
        let freed = g.rm_free(SCRUB_CLIENT, 0, SCRUB_CLIENT);
        // Accept OK and already-gone client/object statuses (0x23 INVALID_CLIENT,
        // 0x33 INVALID_OBJECT_HANDLE, 0x57 OBJECT_NOT_FOUND) so an ambiguous first
        // free followed by a confirmed-absent retry does not wedge video allocations.
        if !matches!(freed, Ok(0 | 0x23 | 0x33 | 0x57)) {
            ga10x_gsp::error(
                g.pci,
                b"CE scrubber: client free failed (status, errno), retaining buffers\0",
                u64::from(freed.unwrap_or(u32::MAX)),
                freed.err().unwrap_or(0) as u64,
                0,
                0,
            );
            return false;
        }
        g.scrub.client_live = false;
        g.scrub.chan_live = false;
    }
    release_resources(g);
    g.clear_scrub_watch();
    g.scrub.retire_clean = true;
    true
}

/// Stages `dwords` from `SCRUB_PB_WORDS` into pushbuffer slot `slot_gp_put` and populates
/// the matching GPFIFO entry in the coherent DMA ring. Does not touch `USERD_GPPUT`,
/// `VF_DOORBELL`, `g.scrub.gp_put`, or `g.scrub.last_submit`.
#[inline(never)]
fn stage_push(g: &mut Ga10xGpu, dwords: usize, slot_gp_put: u32) -> Result<(), i32> {
    if dwords == 0 || dwords > PB_SLOT_DWORDS || !g.scrub.ring.live {
        return Err(EINVAL);
    }
    let pb_bytes = dwords * 4;
    let slot = u64::from(slot_gp_put & (GPFIFO_ENTRIES - 1));
    let pb_off = PB_OFF + slot * PB_SLOT_BYTES;
    let pb_va = SCRUB_PB_VA + slot * PB_SLOT_BYTES;
    unsafe {
        let words = &*core::ptr::addr_of!(SCRUB_PB_WORDS);
        let bytes = &mut *core::ptr::addr_of_mut!(SCRUB_PB_BYTES);
        let mut i = 0;
        while i < dwords {
            let w = words[i];
            let o = i * 4;
            bytes[o] = w as u8;
            bytes[o + 1] = (w >> 8) as u8;
            bytes[o + 2] = (w >> 16) as u8;
            bytes[o + 3] = (w >> 24) as u8;
            i += 1;
        }
        g.scrub
            .ring
            .write(g.sys.dma_mut(), pb_off, &bytes[..pb_bytes])?;
    }
    let gp = ce::encode_gpfifo_entry_user(pb_va, dwords as u32);
    let mut gp_bytes = [0u8; 8];
    let _ = fw::wr32(&mut gp_bytes, 0, gp[0]);
    let _ = fw::wr32(&mut gp_bytes, 4, gp[1]);
    g.scrub
        .ring
        .write(g.sys.dma_mut(), GPFIFO_OFF + slot * 8, &gp_bytes)
}

/// Publishes staged GPFIFO entries up to `next_put` with a single `USERD_GPPUT` write,
/// readback, `fb_flush`, and `VF_DOORBELL` kick, then updates `gp_put`/`last_submit`.
#[inline(never)]
fn commit_pushes(g: &mut Ga10xGpu, next_put: u32, last_seq: u32) -> Result<(), i32> {
    fence(Ordering::SeqCst);
    let masked_put = next_put & (GPFIFO_ENTRIES - 1);
    g.mem
        .try_wr32(g.scrub.userd_pa + USERD_GPPUT_OFF, masked_put)?;
    let _ = g.mem.try_rd32(g.scrub.userd_pa + USERD_GPPUT_OFF)?;
    g.fb_flush()?;
    g.mem.regs.try_wr(VF_DOORBELL, g.scrub.work_token)?;
    g.scrub.gp_put = masked_put;
    g.scrub.last_submit = last_seq;
    Ok(())
}

/// Submits `dwords` already encoded in `SCRUB_PB_WORDS` and rings `VF_DOORBELL`.
/// Does not wait. Records `seq` as [`CeScrubber::last_submit`] after the doorbell.
#[inline(never)]
fn submit_push(g: &mut Ga10xGpu, dwords: usize, seq: u32) -> Result<(), i32> {
    let _ = g.drain_gsp_msgq();
    if g.scrub_rc_pending() {
        return Err(EIO);
    }
    let cur_put = g.scrub.gp_put;
    stage_push(g, dwords, cur_put)?;
    let next_put = (cur_put + 1) & (GPFIFO_ENTRIES - 1);
    commit_pushes(g, next_put, seq)
}

/// `None`: the ring is dead, an RC is pending, or the DMA read failed. A failed read is not 0.
/// Seq 0 is a real semaphore value (`scrub_seq_reached(0, u32::MAX)` is true); coercing a
/// failed read to 0 would grant unzeroed VRAM. Does not require `STATE_ACTIVE` (the init
/// self-test waits before the state is published).
fn read_sem(g: &Ga10xGpu) -> Option<u32> {
    if g.scrub_rc_pending() || !g.scrub.ring.live {
        return None;
    }
    let v = g.scrub.ring.try_rd32(g.sys.dma(), SEM_OFF).ok()?;
    let ring = &g.scrub.ring;
    // After the load. A failed `dma_rmb` is not a completed fence.
    g.sys
        .dma()
        .sync_cpu_shared(&ring.backing, &ring.mapping, SEM_OFF, 4)
        .ok()?;
    Some(v)
}

/// Waits until the semaphore has reached `seq` (wrap-safe). Does not retire on timeout.
/// A pending RC or a failed read is not completion.
#[inline(never)]
fn wait_seq(g: &mut Ga10xGpu, seq: u32, timeout_us: u64) -> Result<(), i32> {
    let _ = g.drain_gsp_msgq();
    if g.scrub_rc_pending() {
        return Err(EIO);
    }
    if ga10x_gsp::poll_sleep(timeout_us, || {
        // An RC posted during the wait is invisible until the msgq is drained, and
        // this caller holds the RM node lock so nobody else can drain it.
        if g.has_pending_gsp_msgq() {
            let _ = g.drain_gsp_msgq();
        }
        if g.scrub_rc_pending() {
            return true;
        }
        read_sem(g).is_some_and(|done| ce::scrub_seq_reached(done, seq))
    }) {
        if g.scrub_rc_pending() {
            return Err(EIO);
        }
        if ce::scrub_seq_reached(seq, g.scrub.seq) {
            g.scrub.seq = seq;
        }
        Ok(())
    } else {
        Err(ETIMEDOUT)
    }
}

/// Submits one push and waits until `seq` has completed.
#[inline(never)]
fn submit_and_wait(g: &mut Ga10xGpu, dwords: usize, seq: u32, timeout_us: u64) -> Result<(), i32> {
    submit_push(g, dwords, seq)?;
    wait_seq(g, seq, timeout_us)
}

fn inflight(g: &Ga10xGpu) -> Result<u32, i32> {
    let done = read_sem(g).ok_or(EIO)?;
    Ok(g.scrub.last_submit.wrapping_sub(done))
}

/// Waits until `chunks` more pushes fit under [`GPFIFO_ROOM`]. A failed semaphore read fails closed.
fn drain_for(g: &mut Ga10xGpu, chunks: u32) -> Result<(), i32> {
    let room = GPFIFO_ROOM.saturating_sub(chunks);
    if inflight(g)? <= room {
        return Ok(());
    }
    let target = g.scrub.last_submit.wrapping_sub(room);
    wait_seq(g, target, SCRUB_TIMEOUT_US)
}

#[inline(never)]
fn init_inner(g: &mut Ga10xGpu) -> Result<(), i32> {
    let (chan_class, copy_class) = g.scrub_ce_classes().ok_or(EINVAL)?;
    let exposed = g.mem.exposed_engines();
    let (engine, runlist) =
        ce::select_async_ce_engine(&g.runlist, &g.runlist_valid, |e| exposed.contains(e))
            .ok_or(ENOSPC)?;

    let mut mthd_sz_b = [0u8; 4];
    let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
    let st = g.rm_control(ic, is, 0x2080_2a08, &mut mthd_sz_b)?;
    let mthd_size = u64::from(nv_rs_core::le::idx::u32(&mthd_sz_b, 0));
    if st != 0 || mthd_size == 0 || mthd_size > 0x4_0000 {
        return Err(EIO);
    }

    let chid = g.objs.alloc_internal_chid().ok_or(ENOSPC)?;
    g.scrub.chid = chid;
    g.arm_scrub_watch(chid);
    g.scrub.engine = engine;
    g.scrub.copy_class = copy_class;
    g.scrub.work_token = objs::work_submit_token_for(g, runlist, chid);

    g.scrub.inst_pa = g.mem.alloc(0x1000, 0x1000).ok_or(ENOMEM)?;
    g.scrub.userd_pa = g.mem.alloc(0x1000, 0x1000).ok_or(ENOMEM)?;
    g.scrub.mthd_pa = g.sys.alloc(mthd_size)?;
    g.scrub.mthd_size = mthd_size;

    g.sys.alloc_dma_buf(&mut g.scrub.ring, RING_BYTES)?;
    let ring_dma = g.scrub.ring.addr();

    let l = objs::channel_layout(g);
    let mut pb = crate::ga10x_mem::params(l.bytes.max(120))?;

    // 1. Private internal GSP-RM client, device, subdevice, and kernel-managed VA space.
    {
        let p = &mut pb.get()[..120];
        fw::zero(p);
        fw::wr32(p, 0, SCRUB_CLIENT).map_err(|_| EINVAL)?;
        fw::wr32(p, 4, u32::MAX).map_err(|_| EINVAL)?;
        fw::copy(&mut p[8..17], b"nvidia_rs");
        g.scrub.client_live = true;
        let st = g.rm_alloc(SCRUB_CLIENT, 0, SCRUB_CLIENT, 0, p)?;
        if st != 0 {
            g.scrub.client_live = false;
            return Err(EIO);
        }
    }
    for (parent, object, class, len) in [
        (SCRUB_CLIENT, SCRUB_DEVICE, 0x80u32, 0x38usize),
        (SCRUB_DEVICE, SCRUB_SUBDEV, 0x2080, 4),
        (SCRUB_DEVICE, SCRUB_VAS, 0x90f1, 0x38),
    ] {
        let p = &mut pb.get()[..len];
        fw::zero(p);
        let st = g.rm_alloc(SCRUB_CLIENT, parent, object, class, p)?;
        if st != 0 {
            return Err(EIO);
        }
    }

    let (st, root) = objs::vas_kernel_side(g, SCRUB_CLIENT, SCRUB_DEVICE, SCRUB_VAS, 0)?;
    if st != 0 {
        return Err(EIO);
    }

    // The GPFIFO, one pushbuffer slot per GPFIFO entry, and the semaphore page.
    let pages = RING_BYTES / 0x1000;
    for page in 0..pages {
        g.mem.map4k(
            root,
            SCRUB_GPFIFO_VA + page * 0x1000,
            ring_dma + page * 0x1000,
            true,
        )?;
    }
    g.fb_flush()?;
    g.mem.tlb_invalidate(root)?;

    // 3. Kernel-privileged CE channel under SCRUB_DEVICE with implicit physical TSG.
    {
        let p = &mut pb.get()[..l.bytes];
        fw::zero(p);
        let e = |_| EINVAL;
        fw::wr64(p, 0x08, SCRUB_GPFIFO_VA).map_err(e)?;
        fw::wr32(p, 0x10, GPFIFO_ENTRIES).map_err(e)?;
        let flags = (1u32 << 21) | ((chid / 8) << 12) | ((chid % 8) << 8) | (1 << 5);
        fw::wr32(p, 0x14, flags).map_err(e)?;
        fw::wr32(p, 0x1c, SCRUB_VAS).map_err(e)?;
        fw::wr32(p, l.engine_type, engine).map_err(e)?;
        objs::put_memdesc(p, l.instance_mem, g.scrub.inst_pa, 0x1000, 2, 1)?;
        objs::put_memdesc(p, l.userd_mem, g.scrub.userd_pa, 0x200, 2, 1)?;
        objs::put_memdesc(p, l.ramfc_mem, g.scrub.inst_pa, 0x200, 2, 1)?;
        objs::put_memdesc(p, l.mthdbuf_mem, g.scrub.mthd_pa, mthd_size, 1, 0)?;
        fw::wr32(p, l.h_phys_channel_group, SCRUB_GROUP).map_err(e)?;
        fw::wr32(p, l.internal_flags, 0x16).map_err(e)?; // PRIVILEGE KERNEL, notifiers NONE
        fw::wr32(p, l.process_id, unsafe { objs::nv_rs_os_tgid() }).map_err(e)?;
        let st = g.rm_alloc(SCRUB_CLIENT, SCRUB_DEVICE, SCRUB_CHAN, chan_class, p)?;
        if st != 0 {
            return Err(EIO);
        }
        g.scrub.chan_live = true;
    }

    // 4. Allocate CE class object (`NVC0B5_ALLOCATION_PARAMETERS`: version=1, engineType=engine).
    {
        let mut ce_p = [0u8; 8];
        fw::wr32(&mut ce_p, 0, 1).map_err(|_| EINVAL)?;
        fw::wr32(&mut ce_p, 4, engine).map_err(|_| EINVAL)?;
        let st = g.rm_alloc(SCRUB_CLIENT, SCRUB_CHAN, SCRUB_CE, copy_class, &mut ce_p)?;
        if st != 0 {
            return Err(EIO);
        }
    }

    // 5. Schedule channel (`NVA06F_CTRL_CMD_GPFIFO_SCHEDULE`: bEnable = 1).
    {
        let mut sched_p = [1u8, 0, 0];
        let st = g.rm_control(SCRUB_CLIENT, SCRUB_CHAN, 0xa06f_0103, &mut sched_p)?;
        if st != 0 {
            return Err(EIO);
        }
    }

    // 6. Self-test: SET_OBJECT(copy_class) on subchannel 4 + 1-word semaphore release (seq = 1).
    let dwords = unsafe {
        let words = &mut *core::ptr::addr_of_mut!(SCRUB_PB_WORDS);
        ce::encode_init_push_class(copy_class, SCRUB_SEM_VA, 1, words)
    }
    .ok_or(EINVAL)?;
    submit_and_wait(g, dwords, 1, INIT_TIMEOUT_US)?;

    g.scrub.channel = g.scrub.channel.wrapping_add(1);
    g.scrub.state = STATE_ACTIVE;
    ga10x_gsp::note(
        g.pci,
        b"CE scrubber active (engine, class, chid, token)\0",
        u64::from(engine),
        u64::from(copy_class),
        u64::from(chid),
        u64::from(g.scrub.work_token),
    );
    Ok(())
}

#[inline(never)]
fn ensure_init(g: &mut Ga10xGpu) {
    if g.scrub.state != STATE_UNINIT {
        return;
    }
    if let Err(e) = init_inner(g) {
        ga10x_gsp::note(
            g.pci,
            b"CE scrubber disabled, falling back to CPU zero (errno, engine, class)\0",
            e as u64,
            u64::from(g.scrub.engine),
            u64::from(g.scrub.copy_class),
            0,
        );
        let _ = retire(g);
    }
}

/// Zeroes `[phys, phys + bytes)` of physical VRAM using the hardware CE scrubber when available,
/// falling back to `Ga10xMem::zero` (BAR1 / PRAMIN) if the CE scrubber is unavailable or cleanly
/// retired. Fails closed (`Err(ETIMEDOUT)`) if a timed-out CE submission cannot be retired.
#[inline(never)]
pub(crate) fn zero_vram(g: &mut Ga10xGpu, phys: u64, bytes: u64) -> Result<(), i32> {
    if bytes == 0 {
        return Ok(());
    }
    if g.scrub.state == STATE_UNINIT {
        ensure_init(g);
    }
    if g.scrub.state != STATE_ACTIVE {
        // A timed-out physical write can still target a range returned by a
        // later allocation. Retry retirement before exposing any new VRAM.
        if g.scrub.client_live && !retire(g) {
            return Err(ETIMEDOUT);
        }
        return g.mem.zero(phys, bytes);
    }

    let mut cur = phys;
    let mut rem = bytes;
    while rem > 0 {
        let seq = g.scrub.last_submit.wrapping_add(1).max(1);
        let encoded = unsafe {
            let words = &mut *core::ptr::addr_of_mut!(SCRUB_PB_WORDS);
            ce::encode_phys_memset_zero_push_pipelined(
                cur,
                rem,
                SCRUB_SEM_VA,
                seq,
                true,
                true,
                words,
            )
        };
        let Some((dwords, covered)) = encoded else {
            return g.mem.zero(cur, rem);
        };
        if dwords == 0 || covered == 0 {
            return g.mem.zero(cur, rem);
        }
        if let Err(e) = drain_for(g, 1) {
            return if retire(g) {
                g.mem.zero(cur, rem)
            } else {
                Err(e)
            };
        }
        if let Err(e) = submit_and_wait(g, dwords, seq, SCRUB_TIMEOUT_US) {
            ga10x_gsp::error(
                g.pci,
                b"CE scrubber timeout/error, retiring (errno, phys, bytes, seq)\0",
                e as u64,
                cur,
                covered,
                u64::from(seq),
            );
            return if retire(g) {
                g.mem.zero(cur, rem)
            } else {
                Err(ETIMEDOUT)
            };
        }
        cur = cur.wrapping_add(covered);
        rem -= covered;
    }
    Ok(())
}

/// Brings the CE scrubber up. False when it cannot be used (init failed, or a previous
/// retire left it failed). Does not submit the heap scrub.
#[inline(never)]
pub(crate) fn activate(g: &mut Ga10xGpu) -> bool {
    if g.scrub.state == STATE_UNINIT {
        ensure_init(g);
    }
    g.scrub.state == STATE_ACTIVE && g.scrub.ring.live
}

pub(crate) fn is_active(g: &Ga10xGpu) -> bool {
    g.scrub.state == STATE_ACTIVE && g.scrub.ring.live
}

/// This `Ga10xGpu` has not started a scrub channel, so a still-armed memory table
/// belongs to the previous channel. Fresh VRAM is not assumed zero: the first arm
/// of a load zeros the free client heap (`channel::zero_client_heap`).
pub(crate) fn is_fresh(g: &Ga10xGpu) -> bool {
    g.scrub.state == STATE_UNINIT && !g.scrub.client_live
}

/// Drains the GSP queue, then reads the semaphore. `None` when the channel is not
/// active, an RC is already in the queue, or the read fails. The init self-test
/// waits through [`read_sem`] before the state is published; this does not.
pub(crate) fn sample(g: &mut Ga10xGpu) -> Option<u32> {
    let _ = g.drain_gsp_msgq();
    if !is_active(g) {
        return None;
    }
    read_sem(g)
}

/// Whether nothing is left to wait for: scrub `seq` of the channel with the number `channel` has ended, or that channel
/// has stopped or was made anew.
pub(crate) fn wait_over(g: &mut Ga10xGpu, channel: u32, seq: u32) -> bool {
    g.scrub.channel != channel || sample(g).is_none_or(|done| ce::scrub_seq_reached(done, seq))
}

/// Consumes a scrub-channel RC or a retire the RM node has not handled yet.
/// `Some(true)`: the client is stopped. `Some(false)`: it may still be writing.
/// `None`: nothing to retire. Clears `needs_release` when it returns `Some`.
pub(crate) fn take_fault(g: &mut Ga10xGpu) -> Option<bool> {
    let _ = g.drain_gsp_msgq();
    if g.scrub_rc_pending() {
        g.clear_scrub_rc();
        let clean = retire(g);
        g.scrub.needs_release = false;
        return Some(clean);
    }
    if g.scrub.needs_release {
        let clean = g.scrub.retire_clean;
        g.scrub.needs_release = false;
        return Some(clean);
    }
    // A failed rm_free left the client live. Try again. One timeout must not hold
    // every alloc until reboot once the client can be stopped.
    if unclean(g) {
        let clean = retire(g);
        g.scrub.needs_release = false;
        return Some(clean);
    }
    None
}

pub(crate) fn retired_clean(g: &Ga10xGpu) -> bool {
    g.scrub.retire_clean
}

/// Retire ran and `SCRUB_CLIENT` is still live. The CE may still write VRAM.
pub(crate) fn unclean(g: &Ga10xGpu) -> bool {
    g.scrub.state == STATE_FAILED && g.scrub.client_live
}

/// Waits for `seq`. A timeout leaves the channel and its spans to the CE, as stock
/// `_waitForPayload` returns `NV_ERR_TIMEOUT` without tearing the scrubber down. An RC
/// or a failed semaphore read retires it.
#[inline(never)]
pub(crate) fn wait(g: &mut Ga10xGpu, seq: u32) -> Result<(), i32> {
    if g.scrub.state != STATE_ACTIVE || !g.scrub.ring.live {
        return Err(EINVAL);
    }
    match wait_seq(g, seq, SCRUB_TIMEOUT_US) {
        Ok(()) => Ok(()),
        Err(ETIMEDOUT) => Err(ETIMEDOUT),
        Err(e) => {
            let _ = retire(g);
            Err(e)
        }
    }
}

/// Stops the channel. Later allocs use the CPU zero path.
pub(crate) fn fail(g: &mut Ga10xGpu) {
    let _ = retire(g);
}

pub(crate) fn noted_len() -> usize {
    unsafe { *core::ptr::addr_of!(NOTED_LEN) }
}

pub(crate) fn noted_chunk(i: usize) -> (u64, u64, u32) {
    unsafe {
        if i >= *core::ptr::addr_of!(NOTED_LEN) {
            return (0, 0, 0);
        }
        let chunk = (*core::ptr::addr_of!(NOTED))[i];
        (chunk.base, chunk.len, chunk.seq)
    }
}

/// Submits an async zero of every `(base, bytes)` range in `ranges` as one seq per
/// [`ce::MAX_PUSH_BYTES`] chunk, staging all GPFIFO entries first and issuing a single
/// trailing `USERD_GPPUT` + `fb_flush` + `VF_DOORBELL`.
///
/// The chunk list is visible through [`noted_len`] / [`noted_chunk`] only after the single
/// commit succeeds. A batch the chunk log cannot name (`total_pushes > NOTED_MAX`) returns
/// `ENOMEM`, and a full GPFIFO that does not drain before anything is staged returns
/// `ETIMEDOUT`; both leave the channel up (stock `scrubSubmitPages` does not tear down on
/// a full queue). Any other failure retires the channel and leaves the list empty.
#[inline(never)]
pub(crate) fn submit_ranges(g: &mut Ga10xGpu, ranges: &[(u64, u64)]) -> Result<(), i32> {
    unsafe {
        *core::ptr::addr_of_mut!(NOTED_LEN) = 0;
    }
    let mut total_pushes = 0usize;
    let mut oversized = false;
    let mut ri = 0usize;
    while ri < ranges.len() {
        let bytes = ranges[ri].1;
        ri += 1;
        if bytes == 0 {
            continue;
        }
        let chunks = ((bytes - 1) / ce::MAX_PUSH_BYTES) + 1;
        if chunks > (NOTED_MAX as u64) {
            oversized = true;
            total_pushes = NOTED_MAX + 1;
        } else {
            total_pushes = total_pushes.saturating_add(chunks as usize);
        }
    }
    if total_pushes == 0 {
        return Ok(());
    }
    if g.scrub.state != STATE_ACTIVE || !g.scrub.ring.live {
        return Err(EINVAL);
    }
    // The chunk log cannot name this batch. Leave the channel up. The caller
    // sync-zeros this batch; later frees still go through the CE.
    if oversized || total_pushes > NOTED_MAX {
        return Err(ENOMEM);
    }
    let _ = g.drain_gsp_msgq();
    if g.scrub_rc_pending() {
        let _ = retire(g);
        return Err(EIO);
    }
    // Nothing of this batch is staged or pushed yet, so on ETIMEDOUT the caller
    // sync-zeros it and the CE keeps the earlier spans.
    if let Err(e) = drain_for(g, total_pushes as u32) {
        if e != ETIMEDOUT {
            let _ = retire(g);
        }
        return Err(e);
    }
    let mut staged_put = g.scrub.gp_put;
    let mut staged_seq = g.scrub.last_submit;
    let mut n = 0usize;
    let mut idx = 0usize;
    while idx < ranges.len() {
        let (base, bytes) = ranges[idx];
        idx += 1;
        if bytes == 0 {
            continue;
        }
        let mut cur = base;
        let mut rem = bytes;
        while rem > 0 {
            let seq = staged_seq.wrapping_add(1).max(1);
            let encoded = unsafe {
                let words = &mut *core::ptr::addr_of_mut!(SCRUB_PB_WORDS);
                ce::encode_phys_memset_zero_push_pipelined(
                    cur,
                    rem,
                    SCRUB_SEM_VA,
                    seq,
                    true,
                    true,
                    words,
                )
            };
            let Some((dwords, covered)) = encoded else {
                unsafe { *core::ptr::addr_of_mut!(NOTED_LEN) = 0 };
                let _ = retire(g);
                return Err(EINVAL);
            };
            if dwords == 0 || covered == 0 || covered > rem || n >= NOTED_MAX || n >= total_pushes
            {
                unsafe { *core::ptr::addr_of_mut!(NOTED_LEN) = 0 };
                let _ = retire(g);
                return Err(EINVAL);
            }
            if let Err(e) = stage_push(g, dwords, staged_put) {
                unsafe { *core::ptr::addr_of_mut!(NOTED_LEN) = 0 };
                let _ = retire(g);
                return Err(e);
            }
            unsafe {
                (*core::ptr::addr_of_mut!(NOTED))[n] = NotedChunk {
                    base: cur,
                    len: covered,
                    seq,
                };
            }
            staged_put = (staged_put + 1) & (GPFIFO_ENTRIES - 1);
            staged_seq = seq;
            n += 1;
            cur = cur.wrapping_add(covered);
            rem -= covered;
        }
    }
    if let Err(e) = commit_pushes(g, staged_put, staged_seq) {
        unsafe { *core::ptr::addr_of_mut!(NOTED_LEN) = 0 };
        let _ = retire(g);
        return Err(e);
    }
    unsafe {
        *core::ptr::addr_of_mut!(NOTED_LEN) = n;
    }
    Ok(())
}

/// Submits an async zero of `[base, base + bytes)` as one seq per [`ce::MAX_PUSH_BYTES`] chunk.
#[inline(never)]
pub(crate) fn submit_range(g: &mut Ga10xGpu, base: u64, bytes: u64) -> Result<(), i32> {
    submit_ranges(g, &[(base, bytes)])
}

/// [`submit_range`] in pieces the chunk log can name, passing every chunk to `note`.
/// False: a submit or a note failed. The caller retires the channel.
#[inline(never)]
pub(crate) fn submit_noted(
    g: &mut Ga10xGpu,
    base: u64,
    bytes: u64,
    note: &mut dyn FnMut(u64, u64, u32) -> bool,
) -> bool {
    let piece_max = (NOTED_MAX as u64).saturating_mul(ce::MAX_PUSH_BYTES);
    let mut cur = base;
    let mut rem = bytes;
    while rem > 0 {
        let piece = rem.min(piece_max);
        if submit_range(g, cur, piece).is_err() {
            return false;
        }
        let mut i = 0;
        while i < noted_len() {
            let (chunk_base, chunk_len, seq) = noted_chunk(i);
            if !note(chunk_base, chunk_len, seq) {
                return false;
            }
            i += 1;
        }
        cur = cur.wrapping_add(piece);
        rem -= piece;
    }
    true
}

/// CPU-zero `[phys, phys + bytes)`. Does not start or use the copy engine: a timed-out
/// CE is the reason this path exists, and waiting on it again is how one timeout used
/// to stick for the rest of the boot.
#[inline(never)]
pub(crate) fn sync_zero_vram(g: &mut Ga10xGpu, phys: u64, bytes: u64) -> Result<(), i32> {
    if bytes == 0 {
        return Ok(());
    }
    g.mem.zero(phys, bytes)
}

/// After a clean stop, build a new scrub channel. False when the old client is still
/// live or the new channel does not come up. `gp_put` is reset: the new GPFIFO starts
/// at 0, and a stale put would skip the first entries.
#[inline(never)]
pub(crate) fn rearm(g: &mut Ga10xGpu) -> bool {
    if g.scrub.client_live {
        return false;
    }
    if g.scrub.state == STATE_FAILED {
        g.scrub.state = STATE_UNINIT;
        g.scrub.needs_release = false;
        g.scrub.retire_clean = false;
        g.scrub.gp_put = 0;
        g.scrub.seq = 0;
        g.scrub.last_submit = 0;
    }
    activate(g)
}

/// Result of [`teardown`]. `waited` is the destruct wait. `client_stopped` is retire.
/// `reached` is the semaphore after that wait and before retire. `None`: not sampled.
pub(crate) struct ScrubDown {
    pub client_stopped: bool,
    pub waited: bool,
    pub reached: Option<u32>,
}

/// `waited` is true only when this teardown waited out an active submit, or when
/// nothing was submitted. A channel already in [`STATE_FAILED`] was not waited on.
#[inline(never)]
fn destruct_wait(g: &mut Ga10xGpu) -> (bool, Option<u32>) {
    let failed = g.scrub.state == STATE_FAILED;
    let can_wait = g.scrub.state == STATE_ACTIVE && g.scrub.ring.live && g.scrub.last_submit != 0;
    let wait_ok = if can_wait {
        wait_seq(g, g.scrub.last_submit, SCRUB_TIMEOUT_US).is_ok()
    } else {
        false
    };
    // After the wait, before retire. Retire would make [`sample`] return None.
    let reached = sample(g);
    (
        nv_rs_core::rmapi::channel::scrub_destruct_waited(failed, can_wait, wait_ok),
        reached,
    )
}

/// Tears down the CE scrubber channel and frees its GSP-RM client, VA space, VRAM, and DMA pages.
/// Stock `scrubberDestruct` waits out pending work, then the next load constructs again.
/// A failed wait still retires. The caller closes only when that wait did not finish.
#[inline(never)]
pub(crate) fn teardown(g: &mut Ga10xGpu) -> ScrubDown {
    let (waited, reached) = destruct_wait(g);
    let client_stopped = if g.scrub.state != STATE_UNINIT || g.scrub.client_live || g.scrub.ring.live
    {
        retire(g)
    } else {
        true
    };
    ScrubDown {
        client_stopped,
        waited,
        reached,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use core::ffi::c_void;
    use nv_rs_core::rmapi::memory::{Backing, Object};
    use nv_rs_core::rmapi::server::INTERNAL_CLIENT_UVM_VRAM;

    unsafe extern "C" {
        fn fixture_pci_create() -> *mut c_void;
        fn fixture_pci_close(pci: *mut c_void) -> i32;
        fn fixture_gsp_regs_of(pci: *mut c_void);
    }

    /// Frees queue without a wait for as many scrubs as stock's list holds (`MAX_SCRUB_ITEMS`, less the entries that
    /// stay free), each push in a slot of its own, and later ones go round the ring as scrubs end.
    #[test]
    fn a_burst_of_frees_fills_the_ring_before_one_waits() {
        const BURST: u32 = 4096 - 32;
        const BYTES: u64 = 0x1_0000;
        with_test_ring(0x7777_00f6, |g| {
            // no scrub ends: the semaphore stays 0
            for i in 0..BURST {
                let base = u64::from(i) * BYTES;
                assert_eq!(submit_range(g, base, BYTES), Ok(()), "free {i}");
                assert_eq!((noted_len(), noted_chunk(0)), (1, (base, BYTES, i + 1)));
            }
            check_pushes(g, BURST);
            for i in BURST..3 * GPFIFO_ENTRIES {
                scrubs_end(g, i + 1 - BURST);
                assert_eq!(submit_range(g, 0, BYTES), Ok(()), "free {i}");
                assert_eq!(word(g, SEM_OFF), i + 1 - BURST, "a push over the semaphore");
            }
            assert_eq!((g.scrub.gp_put, g.scrub.last_submit), (0, 3 * GPFIFO_ENTRIES));
        });
    }

    /// The batches of managed memory (64 chunks of 2 MiB) go into the same ring: they fill it to the same limit, and
    /// one that does not fit any more leaves the channel and the pushes in flight alone.
    #[test]
    fn batches_of_managed_chunks_fill_the_ring_to_the_same_limit() {
        const CHUNK: u64 = 2 << 20;
        const BATCH: u32 = crate::rmapi_node::UVM_VRAM_BATCH_CAP as u32;
        with_test_ring(0x7777_00f7, |g| {
            let mut extents = [(0u64, CHUNK); BATCH as usize];
            for batch in 0..GPFIFO_ROOM / BATCH {
                for (i, extent) in extents.iter_mut().enumerate() {
                    extent.0 = (u64::from(batch * BATCH) + i as u64) * 2 * CHUNK;
                }
                assert_eq!(submit_ranges(g, &extents), Ok(()), "batch {batch}");
                assert_eq!(noted_len(), extents.len());
            }
            let queued = GPFIFO_ROOM / BATCH * BATCH;
            check_pushes(g, queued);
            assert_eq!(submit_ranges(g, &extents), Err(ETIMEDOUT));
            assert_eq!((g.scrub.last_submit, noted_len(), is_active(g)), (queued, 0, true));
            // room for exactly this batch
            let ended = queued + BATCH - GPFIFO_ROOM;
            scrubs_end(g, ended);
            assert_eq!(submit_ranges(g, &extents), Ok(()));
            assert_eq!(inflight(g), Ok(GPFIFO_ROOM));
        });
    }

    /// The refill worker of managed memory zeroes chunks and uses them again only when little is queued before them,
    /// because it waits under the RM API lock. Behind more they are freed like other memory, without a wait.
    #[test]
    fn managed_chunks_are_freed_not_recycled_behind_a_backlog() {
        use crate::rmapi_node::{self, UVM_VRAM_RECYCLE_BACKLOG};
        const GPU: u32 = 0x7777_00f8;
        const CHUNK: u64 = 2 << 20;
        const FRAME: u64 = 0x1_0000;
        let _engines = rmapi_node::lock_test_engine_pool();
        let rm = rmapi_node::test_rmapi_node();
        with_test_ring(GPU, |g| {
            // the batches' own scrubs (the first pushes of the ring) end at once, the queue before them does not move
            scrubs_end(g, 100);
            // SAFETY: the node lives until the end of the test, which alone uses it, never during a call below.
            let memory = || unsafe { &mut (*rm.node).classes.memory };
            assert!(memory().arm_scrub(GPU));
            let recycle = |slabs: [u32; 2]| {
                for slab in slabs {
                    memory().insert(managed_chunk(GPU, slab)).expect("chunk");
                }
                let mut out = [(0, 0); 2];
                // SAFETY: the node is only used in here now.
                let n = unsafe {
                    rmapi_node::uvm_vram_zero_for_recycle_2m_batch_locked(GPU, &slabs, &mut out)
                };
                let kept = slabs.map(|slab| memory().find(INTERNAL_CLIENT_UVM_VRAM, slab).is_some());
                (n, out, kept)
            };

            assert!(memory().mark_scrubbing(GPU, 1 << 32, UVM_VRAM_RECYCLE_BACKLOG, 1000));
            assert_eq!(recycle([1, 2]), (2, [(1, CHUNK), (2, 2 * CHUNK)], [true; 2]));
            assert_eq!(memory().scrub_queued_bytes(GPU), UVM_VRAM_RECYCLE_BACKLOG);

            assert!(memory().mark_scrubbing(GPU, 2 << 32, FRAME, 1001));
            assert_eq!(recycle([3, 4]), (0, [(0, 0); 2], [false; 2]));
            let queued = UVM_VRAM_RECYCLE_BACKLOG + FRAME + 2 * CHUNK;
            assert_eq!(memory().scrub_queued_bytes(GPU), queued);
        });
    }

    /// RM's object of a 2 MiB chunk of managed memory, at the address that `slab` counts.
    pub(crate) fn managed_chunk(gpu: u32, slab: u32) -> Object {
        const CHUNK: u64 = 2 << 20;
        Object {
            client: INTERNAL_CLIENT_UVM_VRAM,
            handle: slab,
            gpu,
            size: CHUNK,
            backing: Backing::Video {
                offset: u64::from(slab) * CHUNK,
                bytes: CHUNK,
                page: CHUNK,
                pte_kind: 0,
                scatter_id: 0,
            },
            p2p: 0,
            device_read_only: false,
            duped: false,
        }
    }

    /// The copy engine has done the scrubs up to `seq`.
    pub(crate) fn scrubs_end(g: &mut Ga10xGpu, seq: u32) {
        g.scrub.ring.wr32(g.sys.dma(), SEM_OFF, seq).expect("semaphore");
    }

    /// Entry `i` of the GPFIFO names slot `i` of the pushbuffer, whose push releases the semaphore with `i + 1`.
    fn check_pushes(g: &Ga10xGpu, count: u32) {
        for i in 0..count {
            let entry = GPFIFO_OFF + u64::from(i) * 8;
            let (low, high) = (word(g, entry), word(g, entry + 4));
            let push = (u64::from(high & 0xff) << 32 | u64::from(low)) - SCRUB_GPFIFO_VA;
            assert_eq!(push, PB_OFF + u64::from(i) * PB_SLOT_BYTES);
            // the payload is the third word from the end
            assert_eq!(word(g, push + u64::from((high >> 10) - 3) * 4), i + 1, "push {i}");
        }
    }

    fn word(g: &Ga10xGpu, at: u64) -> u32 {
        g.scrub.ring.try_rd32(g.sys.dma(), at).expect("ring word")
    }

    /// Runs `test` on a GPU with an active scrubber: its ring is system memory, its USERD is reached through the BAR0
    /// window of the register fixture.
    pub(crate) fn with_test_ring(gpu: u32, test: impl FnOnce(&mut Ga10xGpu)) {
        // SAFETY: a fresh fixture PCI handle, closed at the end of the test.
        let dma_pci = unsafe { fixture_pci_create() };
        assert!(!dma_pci.is_null());
        let _regs = ga10x_gsp::RegsFixture::on();
        // SAFETY: a fixture switch; `dma_pci` stays open until after the test.
        unsafe { fixture_gsp_regs_of(dma_pci) };
        crate::ga10x_gsp::with_test_running_no_send_transport(|gsp| {
            crate::ga10x::with_test_control_gpu(gpu, gsp, || {
                let g = crate::ga10x::get(gpu).expect("test gpu");
                g.sys.open(dma_pci).expect("open test syspool");
                g.sys
                    .alloc_dma_buf(&mut g.scrub.ring, RING_BYTES)
                    .expect("alloc test scrub ring");
                g.scrub.userd_pa = 0x0100_3000;
                g.scrub.work_token = 0x0002_0005;
                g.scrub.state = STATE_ACTIVE;
                g.mem.flush_mode = fw::SysmembarFlush::LegacyUflush;
                g.mem.regs = ga10x_gsp::Regs(dma_pci);
                test(g);
                g.sys.free_dma_buf(&mut g.scrub.ring);
                assert!(g.sys.close());
            });
        });
        // SAFETY: `dma_pci` came from `fixture_pci_create` above and is closed once.
        assert_eq!(unsafe { fixture_pci_close(dma_pci) }, 0);
    }

    /// The channel is up, and `last` is the last scrub that has ended.
    pub(crate) fn scrubs_ended(g: &mut Ga10xGpu, last: u32) {
        g.scrub.state = STATE_ACTIVE;
        g.scrub.ring.wr32(g.sys.dma(), SEM_OFF, last).expect("semaphore");
    }

    /// A new channel in place of the old one, after `submitted` pushes. Only the one of [`init_inner`] has ended.
    pub(crate) fn channel_made_anew(g: &mut Ga10xGpu, submitted: u32) {
        (g.scrub.gp_put, g.scrub.last_submit) = (submitted, submitted);
        g.scrub.channel += 1;
        scrubs_ended(g, 1);
    }

    /// A wait ends with its scrub, and also when that scrub cannot end any more: the channel has stopped, the GPU is
    /// gone, or the channel was made anew, whatever the new one has to do.
    #[test]
    fn a_wait_is_over_when_its_scrub_cannot_end_any_more() {
        const GPU: u32 = 0x7777_00fa;
        with_test_ring(GPU, |g| {
            scrubs_ended(g, 0);
            for i in 0..3 {
                assert_eq!(submit_range(g, i * 0x1_0000, 0x1_0000), Ok(()));
            }
            let over = |g: &mut Ga10xGpu, channel| [1, 2, 3].map(|seq| wait_over(g, channel, seq));
            let old = g.scrub.channel;
            assert_eq!(over(g, old), [false; 3]);
            scrubs_ended(g, 2);
            assert_eq!(over(g, old), [true, true, false]);
            channel_made_anew(g, 3);
            assert_eq!(over(g, old), [true; 3]);
            assert_eq!(over(g, old + 1), [true, false, false], "its own scrubs");
            g.scrub.state = STATE_FAILED;
            assert_eq!(over(g, old + 1), [true; 3]);
        });
        assert!(crate::gsp_route::scrub_wait_over(GPU, 3)());
    }

}
