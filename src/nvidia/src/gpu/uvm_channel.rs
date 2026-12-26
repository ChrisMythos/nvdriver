//! The UVM kernel copy-engine channel of the R620 session (managed plan S2 step B, `UvmCh`,
//! `nvdriver-work/notes/managed-plan.json`): the second instance of the shared kernel-channel constructor (`kchan`),
//! built as stock nvidia-uvm builds a channel of its MEMOPS pool, and the pure parts of its use. The kernel layer
//! (`ga10x_uvmch.rs`) allocates, builds, submits and waits; nothing here touches memory or the GPU.
//!
//! Stock (open-gpu-kernel-modules 620.73.04; file:line citations are to that tree):
//! - the channel: `nvGpuOpsChannelAllocate` -> `channelAllocate` (nv_gpu_ops.c:5907-6337) and `engineAllocate`
//!   (:6339-6427): the error notifier of NV_CHANNELGPFIFO_NOTIFICATION_TYPE__SIZE_1 notifications (:6031-6035,
//!   nvos.h:2870), no request flag outside confidential computing (:6122-6130), internalFlags UVM_OWNED
//!   (:6192-6196), `GP100_UVM_SW` under the channel (:6279-6290), then the copy object on the TSG's CE (:6365-6384);
//! - its CE: `channel_manager_pick_ces` (uvm_channel.c:3181-3209) over `nvGpuOpsQueryCesCaps` -> `queryCopyEngines`
//!   (nv_gpu_ops.c:8745-8838, `setCeCaps` :8732-8743): [`pick_ces`], [`compare_ce_for_channel_type`];
//! - its GPFIFO and pushbuffer: `UVM_CHANNEL_NUM_GPFIFO_ENTRIES_DEFAULT` entries (uvm_channel.h:49,
//!   `init_channel_manager_conf` uvm_channel.c:3286-3300), pushes of at most `UVM_MAX_PUSH_SIZE` in a pushbuffer
//!   chunk of `UVM_PUSHBUFFER_CHUNK_SIZE` (uvm_pushbuffer.h:146-151), one GPFIFO entry per push, completion through
//!   the channel's tracking semaphore (`uvm_channel_end_push`, uvm_channel.c:1495-1601): [`Ring`].
//!
//! Deviations, each fail-safe and documented in HANDOFF.md section 0-managed:
//! - (a) the constructor's internal channel group (`kchan::channel_inputs`, the CeUtils shape the scrubber runs on,
//!   hardware-accepted in runs 039-041), not stock UVM's explicit `KEPLER_CHANNEL_GROUP_A` (nv_gpu_ops.c:6562-6585;
//!   the channel under it, :6177-6191). The internal-group shape is stock UVM's own pre-Volta branch (`isFakeTsg`:
//!   the channel under the device with the VA space, :6177-6185);
//! - (b) its own `FERMI_VASPACE_A` with the kernel side's directories (scrub deviation (a)), not the UVM VA space's;
//! - (c) pushbuffer, GPFIFO and (when GSP-RM and the host's 40-bit reach allow) USERD in system memory: stock's
//!   legal `uvm_channel_pushbuffer_loc`, `uvm_channel_gpfifo_loc` and `uvm_channel_gpput_loc` = "sys"
//!   (uvm_channel.c:69-86, 3335-3405; nv_gpu_ops.c:5944-5958) where stock's default on a discrete GPU puts GPFIFO and
//!   GPPut in video memory (uvm_channel.c:3376-3396). See [`UserdLoc`];
//! - (d) one pushbuffer chunk of its own instead of stock's 32 MiB pushbuffer shared by all of a GPU's channels;
//! - (e) the CE: stock's MEMOPS choice, unless that is the VRAM scrubber's CE (`ce_utils::select_scrub_ce`) and
//!   another usable CE exists ([`uvm_channel_ce`]); stock keeps its UVM channels apart from the CeUtils channel only
//!   by being other channels;
//! - (f) the build's self-test and its numbers (managed plan hardware unknowns U7, U9, U10): not stock.
#![forbid(unsafe_code)]

use super::gsp_objects::kernel_client;
use super::kchan::{Extra, Geometry, Handles, Spec, CLASS_UVM_SW, MEMORY_CACHED};
use super::uvm_push;

/// The UVM channel client's handles: its client from the kernel side's reserved range (`kernel_client::UVM`) and its
/// object block `0xcaf0_002x` / `0xbaba_006x`, beside the golden context's (`0xcaf0_000x` / `0xbaba_004x`) and the
/// scrubber's (`0xcaf0_001x` / `0xbaba_005x`). Stock UVM gets RM-generated handles for its session's objects
/// (`pRmApi->Alloc` with `NV01_NULL_OBJECT`, nv_gpu_ops.c:6198-6205, 6279-6290).
pub mod handle {
    pub const CLIENT: u32 = super::kernel_client::UVM;
    pub const DEVICE: u32 = 0xcaf0_0020;
    pub const SUBDEVICE: u32 = 0xcaf0_0021;
    /// The channel's internal channel group (deviation (a)).
    pub const GROUP: u32 = 0xcaf0_0022;
    pub const VASPACE: u32 = 0xbaba_0060;
    pub const CHANNEL: u32 = 0xbaba_0061;
    pub const COPY: u32 = 0xbaba_0062;
    /// `hObjectError` and `hUserdMemory[0]`, named in the channel request only (as the scrubber's).
    pub const ERROR_NOTIFIER: u32 = 0xbaba_0063;
    pub const USERD: u32 = 0xbaba_0064;
    /// The `GP100_UVM_SW` object (`hFaultCancelSwMethodClass`, nv_gpu_ops.c:6279-6290).
    pub const UVM_SW: u32 = 0xbaba_0065;
}

/// `UVM_MAX_PUSH_SIZE` (uvm_pushbuffer.h:146): one push's most bytes.
pub const MAX_PUSH_BYTES: u32 = 128 * 1024;
/// `UVM_PUSHBUFFER_CHUNK_SIZE` = 8 * `UVM_MAX_PUSH_SIZE` (uvm_pushbuffer.h:147): the channel's pushbuffer, one chunk
/// of stock's pushbuffer (deviation (d)).
pub const PUSHBUFFER_BYTES: u32 = 8 * MAX_PUSH_BYTES;
/// `UVM_CHANNEL_NUM_GPFIFO_ENTRIES_DEFAULT` (uvm_channel.h:49), stock's default `uvm_channel_num_gpfifo_entries`
/// (uvm_channel.c:69, 3286-3300); a power of two, as the hardware stores its log2.
pub const GPFIFO_ENTRIES: u32 = 1024;
/// `NVA06F_GP_ENTRY__SIZE`.
pub const GP_ENTRY_BYTES: u32 = 8;

/// The channel buffer: the pushbuffer, the GPFIFO after it, then a page holding the tracking semaphore and a page
/// for USERD when it is in system memory ([`UserdLoc::Sys`]). All of it cached system memory (stock UVM's system
/// memory is PCI CACHED, nv_gpu_ops.c:5085-5090), mapped SYS_COH in the channel's VA space at [`PB_VA`].
pub const PUSHBUFFER_OFFSET: u32 = 0;
pub const GPFIFO_OFFSET: u32 = PUSHBUFFER_OFFSET + PUSHBUFFER_BYTES;
pub const SEMAPHORE_OFFSET: u32 = GPFIFO_OFFSET + GPFIFO_ENTRIES * GP_ENTRY_BYTES;
pub const USERD_OFFSET: u32 = SEMAPHORE_OFFSET + 0x1000;
pub const CHANNEL_SIZE: u32 = USERD_OFFSET + 0x1000;
pub const CHANNEL_PAGES: u32 = CHANNEL_SIZE / 0x1000;

/// Where the channel buffer and the notifier are mapped in the channel's own VA space (above GSP-RM's server range,
/// as the scrubber's in its space; stock lets `nvGpuOpsGpuMalloc` choose, nv_gpu_ops.c:5333-5376). Both lie in one
/// 2 MiB region, so one page table holds all their PTEs, as the scrubber's do.
pub const PB_VA: u64 = 0x1_3000_0000;
pub const NOTIFIER_VA: u64 = 0x1_3018_0000;
const _: () = assert!(PB_VA >> 21 == NOTIFIER_VA >> 21 && PB_VA.is_multiple_of(1 << 21));
/// `sizeof(NvNotification) * NV_CHANNELGPFIFO_NOTIFICATION_TYPE__SIZE_1` (nv_gpu_ops.c:6031-6035, nvos.h:2870).
pub const NOTIFIER_SIZE: u32 = 16 * 3;

/// The UVM channel as `kchan` builds it: its [`handle`]s, no request flag (stock sets only CC_SECURE, under
/// confidential computing, nv_gpu_ops.c:6122-6130), UVM_OWNED (:6192-6196), `GP100_UVM_SW` under the channel
/// (:6279-6290), and the channel buffer above (cached pages, no word zeroed after the token: the tracking semaphore
/// starts at 0 in zeroed pages).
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
    request_flags: 0,
    uvm_owned: true,
    extra: Some(Extra {
        handle: handle::UVM_SW,
        class: CLASS_UVM_SW,
    }),
    geometry: Geometry {
        pb_va: PB_VA,
        notifier_va: NOTIFIER_VA,
        channel_pages: CHANNEL_PAGES,
        channel_size: CHANNEL_SIZE,
        gpfifo_offset: GPFIFO_OFFSET,
        gpfifo_entries: GPFIFO_ENTRIES,
        notifier_size: NOTIFIER_SIZE,
        zero_word: None,
        channel_cache: MEMORY_CACHED,
        userd_page: Some(USERD_OFFSET / 0x1000),
    },
};

const _: () = assert!(SPEC.geometry.fits());
const _: () =
    assert!(CHANNEL_SIZE.is_multiple_of(0x1000) && SEMAPHORE_OFFSET.is_multiple_of(0x1000));
const _: () = assert!(GPFIFO_ENTRIES.is_power_of_two());

/// `uvm_r620_kchan` (uvm_node.c): 0 never builds the channel; 1 builds and self-tests it at the R620 GPU's first UVM
/// registration; 2 the same, and (managed plan S2 step C) routes the managed path's TLB invalidates through it.
/// Anything else is 0.
pub const fn kchan_mode(param: u32) -> u32 {
    if param <= 2 {
        param
    } else {
        0
    }
}

/// The channel's state (`ga10x_uvmch::UvmCh`). All-zero is Off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ChState {
    /// Not built (`uvm_r620_kchan=0`, no UVM registration of the R620 GPU yet, or destroyed at its last release).
    #[default]
    Off = 0,
    /// Built and self-tested: pushes are taken.
    Ready = 1,
    /// A build, a push, a wait or an RC failed: no push is taken for the rest of the session, and whatever the channel
    /// may still write stays allocated until GSP-RM's unload.
    Invalid = 2,
}

/// Where USERD (the GPPut the host reads, `KeplerAControlGPFifo`) lives (deviation (c)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UserdLoc {
    /// A cached system-memory page of the channel buffer ([`USERD_OFFSET`]): `uvm_channel_gpput_loc=sys`
    /// (nv_gpu_ops.c:5944-5958, 6141-6157). Before each GPPut store a dummy BAR1 read flushes the CPU's earlier
    /// BAR1 writes, as stock does for a GPPut in system memory on a GPU before Hopper whose system memory link is not
    /// NVLink 2 (`channelNeedsDummyAlloc`, nv_gpu_ops.c:5858-5868; `uvm_hal_turing_host_write_gpu_put`,
    /// uvm_turing_host.c:223-239).
    Sys,
    /// A kernel-side video memory page, its GPPut stored through the layer's write-combined BAR1 mapping: stock's
    /// default on a discrete GPU (`gpput_loc` VID, uvm_channel.c:3393-3398), the CPU writing it through a BAR1
    /// mapping (`nvGpuOpsMemoryCpuMap`, nv_gpu_ops.c:6158-6171); no dummy read (`channelNeedsDummyAlloc` is false).
    Vid,
}

/// Whether a system-memory USERD at DMA address `dma` is one the host can reach (`kchan::userd_sysmem_reachable`:
/// page-aligned and below 2^40, uvm_channel.c:3381-3390). A USERD page above it takes [`UserdLoc::Vid`].
pub const fn userd_sys_ok(dma: u64) -> bool {
    super::kchan::userd_sysmem_reachable(dma)
}

/// The byte offset of USERD's GPPut (`KeplerAControlGPFifo.GPPut`, cla06f.h:49-67; `ce_utils::USERD_GP_PUT`).
pub const USERD_GP_PUT: u32 = 0x8c;

// ---- the copy engine: `channel_manager_pick_ces` ----

/// `UVM_COPY_ENGINE_COUNT_MAX` (nv_uvm_types.h:345).
pub const COPY_ENGINE_COUNT_MAX: usize = 64;

/// `NV2080_CTRL_CMD_CE_GET_PHYSICAL_CAPS` (ctrl2080ce.h:283): what `kceGetDeviceCaps_IMPL` asks GSP-RM for one CE on
/// the internal client and subdevice (kernel_ce.c:557-574), with `NV2080_CTRL_CE_GET_CAPS_V2_PARAMS` (ctrl2080ce.h:
/// 82-85: ceEngineType, capsTbl[2]; 8 bytes). On AD10x CPU-RM then runs `kceAssignCeCaps_GP100`
/// (kernel_ce_gp100.c:315-326), which calls `kceGetNvlinkCaps` (kernel_ce.c:512-533) because AD102 has a KernelNvlink
/// (kern_gpu_ad102.c:73). That may add SYSMEM_READ, SYSMEM_WRITE, NVLINK_P2P, SCRUB and CC_WORK_SUBMIT, but on a
/// PCIe-only GPU it adds none of them: SYSMEM_READ and SYSMEM_WRITE need NVLink SYSMEM_ACCESS and NVLINK_P2P NVLink
/// P2P (`kceGetCeFromNvlinkConfig`, kernel_ce.c:592-630; kernel_ce_gp100.c:127-203), AD10x's `kceIsScrubLce` is the
/// false `_d69453` and `kceIsCCWorkSubmitLce` too (g_kernel_ce_nvoc.c:344-383, g_kernel_ce_nvoc.h:982-992), and CC
/// is off. So on a PCIe-only 4090 GSP-RM's table is the caps UVM gets through `NV2080_CTRL_CMD_CE_GET_CAPS`
/// (kernel_ce_ctrl.c:46-87).
pub const CE_GET_PHYSICAL_CAPS_CMD: u32 = 0x2080_2a07;
pub const CE_GET_PHYSICAL_CAPS_PARAMS: usize = 8;
/// `NV2080_CTRL_CMD_CE_GET_CE_PCE_MASK` (ctrl2080ce.h:171-178: ceEngineType, pceMask; 8 bytes), routed to GSP-RM
/// (`RMCTRL_FLAGS_ROUTE_TO_PHYSICAL` in its flags 0x30349, g_subdevice_nvoc.c:12096-12104; control.h:230).
pub const CE_GET_CE_PCE_MASK_CMD: u32 = 0x2080_2a02;
pub const CE_GET_CE_PCE_MASK_PARAMS: usize = 8;

/// `NV2080_CTRL_CE_CAPS_*` (ctrl2080ce.h:91-104): (table byte, mask).
pub mod cap {
    pub const GRCE: (usize, u8) = (0, 0x01);
    pub const SHARED: (usize, u8) = (0, 0x02);
    pub const SYSMEM_READ: (usize, u8) = (0, 0x04);
    pub const SYSMEM_WRITE: (usize, u8) = (0, 0x08);
    pub const NVLINK_P2P: (usize, u8) = (0, 0x10);
    pub const SYSMEM: (usize, u8) = (0, 0x20);
    pub const P2P: (usize, u8) = (0, 0x40);
    pub const CC_SECURE: (usize, u8) = (1, 0x04);
    pub const SCRUB: (usize, u8) = (1, 0x40);
}

/// `UvmGpuCopyEngineCaps` (nv_uvm_types.h:347-390).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CeCaps {
    pub supported: bool,
    pub grce: bool,
    pub shared: bool,
    pub sysmem_read: bool,
    pub sysmem_write: bool,
    pub sysmem: bool,
    pub nvlink_p2p: bool,
    pub p2p: bool,
    pub secure: bool,
    pub scrub: bool,
    pub pce_mask: u32,
}

impl CeCaps {
    /// `queryCopyEngines` for one CE (nv_gpu_ops.c:8790-8833): `setCeCaps` of the RM caps table (:8732-8743), the PCE
    /// mask, and `supported`.
    pub const fn from_rm(tbl: [u8; 2], pce_mask: u32) -> Self {
        const fn get(tbl: [u8; 2], c: (usize, u8)) -> bool {
            tbl[c.0] & c.1 != 0
        }
        Self {
            supported: true,
            grce: get(tbl, cap::GRCE),
            shared: get(tbl, cap::SHARED),
            sysmem_read: get(tbl, cap::SYSMEM_READ),
            sysmem_write: get(tbl, cap::SYSMEM_WRITE),
            sysmem: get(tbl, cap::SYSMEM),
            nvlink_p2p: get(tbl, cap::NVLINK_P2P),
            p2p: get(tbl, cap::P2P),
            secure: get(tbl, cap::CC_SECURE),
            scrub: get(tbl, cap::SCRUB),
            pce_mask,
        }
    }

    /// The caps as one value for a log note: the RM table's two bytes (bits 0-15, as `from_rm` read them) and
    /// `supported` (bit 16).
    pub const fn note(&self) -> u64 {
        let b0 = self.grce as u64
            | (self.shared as u64) << 1
            | (self.sysmem_read as u64) << 2
            | (self.sysmem_write as u64) << 3
            | (self.nvlink_p2p as u64) << 4
            | (self.sysmem as u64) << 5
            | (self.p2p as u64) << 6;
        let b1 = (self.secure as u64) << 2 | (self.scrub as u64) << 6;
        b0 | b1 << 8 | (self.supported as u64) << 16
    }
}

/// `ce_is_usable` (uvm_channel.c:2916-2926) without confidential computing: supported and not a GRCE.
pub const fn ce_is_usable(c: &CeCaps) -> bool {
    c.supported && !c.grce
}

/// `ces_validate` (uvm_channel.c:2928-2958): every usable CE can reach system memory and peers, and there is one.
/// `false` is stock's NV_ERR_NOT_SUPPORTED.
pub fn ces_validate(caps: &[CeCaps; COPY_ENGINE_COUNT_MAX]) -> bool {
    let mut found = false;
    for c in caps.iter().filter(|c| ce_is_usable(c)) {
        found = true;
        if !c.sysmem || !c.p2p {
            return false;
        }
    }
    found
}

/// `uvm_channel_type_t`'s CE-backed types (uvm_channel.h:76-93), in its order: the index of `preferred_ce`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum ChannelType {
    CpuToGpu = 0,
    GpuToCpu = 1,
    GpuInternal = 2,
    MemOps = 3,
    GpuToGpu = 4,
}

/// `UVM_CHANNEL_TYPE_CE_COUNT`.
pub const CE_TYPES: usize = 5;
/// `preferred_ce`'s value for a type not picked yet (`channel_manager_pick_ces`, uvm_channel.c:3188-3189).
pub const CE_UNSET: u32 = COPY_ENGINE_COUNT_MAX as u32;

/// `ce_usage_count` (uvm_channel.c:2960-2973): how many CE-backed types prefer `ce`.
pub fn ce_usage_count(ce: u32, preferred: &[u32; CE_TYPES]) -> u32 {
    preferred.iter().filter(|&&p| p == ce).count() as u32
}

/// `compare_ce_for_channel_type` (uvm_channel.c:2975-3077): negative when CE `ce0` is the better one for `ty`. The C
/// subtractions of 1-bit fields, unsigned counts and indices, converted to `int`, are signed here.
pub fn compare_ce_for_channel_type(
    caps: &[CeCaps; COPY_ENGINE_COUNT_MAX],
    ty: ChannelType,
    ce0: u32,
    ce1: u32,
    preferred: &[u32; CE_TYPES],
) -> i64 {
    let (c0, c1) = (&caps[ce0 as usize], &caps[ce1 as usize]);
    let b = |x: bool| i64::from(x);
    let pces = |c: &CeCaps| i64::from(c.pce_mask.count_ones());
    match ty {
        // for CPU to GPU fast sysmem read is the most important
        ChannelType::CpuToGpu => {
            if c0.sysmem_read != c1.sysmem_read {
                return b(c1.sysmem_read) - b(c0.sysmem_read);
            }
            if c0.nvlink_p2p != c1.nvlink_p2p {
                return b(c0.nvlink_p2p) - b(c1.nvlink_p2p);
            }
        }
        // for GPU to CPU fast sysmem write is the most important
        ChannelType::GpuToCpu => {
            if c0.sysmem_write != c1.sysmem_write {
                return b(c1.sysmem_write) - b(c0.sysmem_write);
            }
            if c0.nvlink_p2p != c1.nvlink_p2p {
                return b(c0.nvlink_p2p) - b(c1.nvlink_p2p);
            }
        }
        // for GPU to GPU the LCE with the most PCEs
        ChannelType::GpuToGpu => {
            let d = pces(c1) - pces(c0);
            if d != 0 {
                return d;
            }
        }
        // a scrub-optimized LCE, then the most PCEs, then leave NVLink P2P CEs to GPU_TO_GPU
        ChannelType::GpuInternal => {
            if c0.scrub != c1.scrub {
                return b(c1.scrub) - b(c0.scrub);
            }
            let d = pces(c1) - pces(c0);
            if d != 0 {
                return d;
            }
            if c0.nvlink_p2p != c1.nvlink_p2p {
                return b(c0.nvlink_p2p) - b(c1.nvlink_p2p);
            }
        }
        // latency: the default ordering, which prefers less used CEs
        ChannelType::MemOps => {}
    }
    let (u0, u1) = (
        ce_usage_count(ce0, preferred),
        ce_usage_count(ce1, preferred),
    );
    if u0 != u1 {
        return i64::from(u0) - i64::from(u1);
    }
    if c0.shared != c1.shared {
        return b(c0.shared) - b(c1.shared);
    }
    i64::from(ce0) - i64::from(ce1)
}

/// The best usable CE for `ty` (`pick_ces_for_channel_types`' inner loop, uvm_channel.c:3080-3120), skipping
/// `skip`; `None` when none qualifies.
fn best_ce(
    caps: &[CeCaps; COPY_ENGINE_COUNT_MAX],
    ty: ChannelType,
    preferred: &[u32; CE_TYPES],
    skip: Option<u32>,
) -> Option<u32> {
    let mut best: Option<u32> = None;
    for ce in 0..COPY_ENGINE_COUNT_MAX as u32 {
        if !ce_is_usable(&caps[ce as usize]) || Some(ce) == skip {
            continue;
        }
        best = match best {
            Some(b) if compare_ce_for_channel_type(caps, ty, ce, b, preferred) >= 0 => Some(b),
            _ => Some(ce),
        };
    }
    best
}

/// `pick_ces` (uvm_channel.c:3122-3137): each CE-backed type's preferred CE, picked in stock's order (CPU_TO_GPU,
/// GPU_TO_CPU, GPU_INTERNAL, GPU_TO_GPU, MEMOPS: the usage counts of the earlier picks steer the later ones).
/// [`CE_UNSET`] where no CE is usable (stock asserts there is one, `ces_validate` having passed).
pub fn pick_ces(caps: &[CeCaps; COPY_ENGINE_COUNT_MAX]) -> [u32; CE_TYPES] {
    const ORDER: [ChannelType; CE_TYPES] = [
        ChannelType::CpuToGpu,
        ChannelType::GpuToCpu,
        ChannelType::GpuInternal,
        ChannelType::GpuToGpu,
        ChannelType::MemOps,
    ];
    let mut preferred = [CE_UNSET; CE_TYPES];
    for ty in ORDER {
        preferred[ty as usize] = best_ce(caps, ty, &preferred, None).unwrap_or(CE_UNSET);
    }
    preferred
}

/// The UVM channel's CE (deviation (e)): stock's MEMOPS pick (the type of page-tree work, TLB invalidates and fault
/// cancels: uvm_mmu.c:48-62, uvm_gpu_replayable_faults.c:363-372, 449, 502), unless it is `avoid` (the VRAM
/// scrubber's CE); then the best other usable CE for MEMOPS, compared as stock compared MEMOPS (with MEMOPS itself not
/// picked yet). `avoid` stays the answer when it is the only usable CE. `None`: no usable CE.
pub fn uvm_channel_ce(
    caps: &[CeCaps; COPY_ENGINE_COUNT_MAX],
    preferred: &[u32; CE_TYPES],
    avoid: Option<u32>,
) -> Option<u32> {
    let memops = preferred[ChannelType::MemOps as usize];
    if memops == CE_UNSET {
        return None;
    }
    if Some(memops) != avoid {
        return Some(memops);
    }
    let mut before = *preferred;
    before[ChannelType::MemOps as usize] = CE_UNSET;
    best_ce(caps, ChannelType::MemOps, &before, avoid).or(Some(memops))
}

// ---- the ring: GPFIFO entries, pushbuffer space and the tracking semaphore ----

/// One submitted push (`uvm_gpfifo_entry_t`'s tracking value, pushbuffer offset and size, uvm_channel.c:1560-1563).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Entry {
    pub payload: u64,
    pub pb_offset: u32,
    pub pb_bytes: u32,
}

impl Entry {
    pub const ZERO: Self = Self {
        payload: 0,
        pb_offset: 0,
        pb_bytes: 0,
    };
}

/// The channel's producer state, as stock keeps it per channel: `cpu_put`, `gpu_get` (the first entry not seen
/// completed), `tracking_sem.queued_value` and its completed value, and per GPFIFO entry the push it holds
/// (uvm_channel.h, `uvm_channel_t`). The pushbuffer is one chunk used as a ring ([`Ring::reserve`]). All-zero is a
/// fresh channel: the tracking semaphore starts at 0 in zeroed pages. Every step wraps instead of trapping (overflow
/// checks are on in the kernel object).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring {
    pub cpu_put: u32,
    pub gpu_get: u32,
    pub queued: u64,
    pub completed: u64,
    /// The pushbuffer offset the last push ended at.
    pub pb_head: u32,
    pub entries: [Entry; GPFIFO_ENTRIES as usize],
}

impl Default for Ring {
    fn default() -> Self {
        Self::FRESH
    }
}

/// Why a push could not begin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Busy {
    /// No GPFIFO entry is free (`channel_get_available_gpfifo_entries` is 0).
    Gpfifo,
    /// No `MAX_PUSH_BYTES` of the pushbuffer are free.
    Pushbuffer,
}

impl Ring {
    pub const FRESH: Self = Self {
        cpu_put: 0,
        gpu_get: 0,
        queued: 0,
        completed: 0,
        pb_head: 0,
        entries: [Entry::ZERO; GPFIFO_ENTRIES as usize],
    };

    /// A fresh channel's ring, in place: the counters and the pushbuffer head back to 0. The entries are left as they
    /// are: only those from `gpu_get` to `cpu_put` are ever read, and each is written by [`Self::commit`] first (the
    /// kernel object must not copy or zero the 16 KiB table, which would emit a memset).
    pub fn restart(&mut self) {
        self.cpu_put = 0;
        self.gpu_get = 0;
        self.queued = 0;
        self.completed = 0;
        self.pb_head = 0;
    }

    /// No submitted push is still pending.
    pub const fn idle(&self) -> bool {
        self.cpu_put == self.gpu_get
    }

    /// Where a new push may write up to [`MAX_PUSH_BYTES`]: an offset in the pushbuffer, if a GPFIFO entry is free
    /// (`channel_get_available_gpfifo_entries`, uvm_channel.c:278-299, with the sentinel entry: at most entries - 1
    /// are in use) and the pushbuffer has that many contiguous bytes no pending push holds. The pending pushes lie
    /// from the oldest one's offset to `pb_head`, wrapping at most once; a push never wraps itself, so when the room
    /// at the end is short it starts at 0 (stock's pushbuffer likewise never splits a push, uvm_pushbuffer.c). A new
    /// push never ends where the oldest pending one starts, so `pb_head` = that start means "nothing pending" only.
    pub fn reserve(&self) -> Result<u32, Busy> {
        match uvm_push::available_gpfifo_entries(GPFIFO_ENTRIES, 0, self.cpu_put, self.gpu_get) {
            Some(n) if n > 0 => {}
            _ => return Err(Busy::Gpfifo),
        }
        let (need, end, head) = (MAX_PUSH_BYTES, PUSHBUFFER_BYTES, self.pb_head);
        if self.idle() {
            return Ok(if end - head.min(end) >= need { head } else { 0 });
        }
        let tail = self.entries[self.gpu_get as usize].pb_offset;
        if head >= tail {
            if end.saturating_sub(head) >= need {
                Ok(head)
            } else if tail > need {
                Ok(0)
            } else {
                Err(Busy::Pushbuffer)
            }
        } else if tail - head > need {
            Ok(head)
        } else {
            Err(Busy::Pushbuffer)
        }
    }

    /// The payload of the oldest pending push while [`Self::reserve`] has no room for a new one. Its completion frees
    /// its GPFIFO entry and its pushbuffer bytes.
    pub fn oldest_if_full(&self) -> Option<u64> {
        self.reserve()
            .is_err()
            .then(|| self.entries[self.gpu_get as usize].payload)
    }

    /// A push of `bytes` (> 0, at most [`MAX_PUSH_BYTES`]) written at `offset` (from [`Self::reserve`]) is submitted:
    /// `++tracking_sem.queued_value` is its payload, its GPFIFO entry is `cpu_put`, and `cpu_put` moves on
    /// (`uvm_channel_end_push`, uvm_channel.c:1513-1563). Returns (the GPFIFO slot, the payload, the new put).
    pub fn commit(&mut self, offset: u32, bytes: u32) -> (u32, u64, u32) {
        let payload = uvm_push::next_payload(self.queued);
        let slot = self.cpu_put % GPFIFO_ENTRIES;
        self.entries[slot as usize] = Entry {
            payload,
            pb_offset: offset,
            pb_bytes: bytes,
        };
        self.queued = payload;
        let put = uvm_push::next_put(slot, GPFIFO_ENTRIES).unwrap_or(0);
        self.cpu_put = put;
        self.pb_head = offset.wrapping_add(bytes);
        (slot, payload, put)
    }

    /// The tracking semaphore read `sem`: the completed value (`update_completed_value_locked`,
    /// uvm_gpu_semaphore.c:726-820, `uvm_push::tracking_completed`), and the entries it completed retired
    /// (`uvm_channel_update_progress_with_max`, uvm_channel.c:212-276). `None`, nothing changed, when the semaphore
    /// cannot be trusted: a jump stock asserts against, or a value past the last payload submitted (fail-safe, not
    /// stock: progress past the work would free a pushbuffer region, or report a copy done, too early).
    pub fn progress(&mut self, sem: u32) -> Option<u64> {
        let done = uvm_push::tracking_completed(self.completed, sem)?;
        if done > self.queued {
            return None;
        }
        self.completed = done;
        while self.gpu_get != self.cpu_put && self.entries[self.gpu_get as usize].payload <= done {
            self.gpu_get = uvm_push::next_put(self.gpu_get, GPFIFO_ENTRIES).unwrap_or(0);
        }
        Some(done)
    }

    /// Whether payload `id` has completed (`uvm_gpu_tracking_semaphore_is_value_completed`).
    pub const fn completed(&self, id: u64) -> bool {
        self.completed >= id
    }

    /// The byte offset in the channel buffer of GPFIFO entry `slot`.
    pub const fn gp_entry_offset(slot: u32) -> u32 {
        GPFIFO_OFFSET + (slot % GPFIFO_ENTRIES) * GP_ENTRY_BYTES
    }
}

/// The dwords a push keeps in reserve for its end: the tracking semaphore release
/// (`uvm_push::Push::end_semaphore_release`: SET_SEMAPHORE_A..PAYLOAD and LAUNCH_DMA, each with its header).
pub const END_DWORDS: u32 = 6;
/// The dwords a push's body may use.
pub const BODY_DWORDS: u32 = MAX_PUSH_BYTES / 4 - END_DWORDS;

// ---- the build's self-test (deviation (f)) ----

/// The self-test's copy sizes: 4 KiB to 2 MiB in powers of two.
pub const SELF_TEST_SIZES: [u32; 10] = [
    0x1000, 0x2000, 0x4000, 0x8000, 0x1_0000, 0x2_0000, 0x4_0000, 0x8_0000, 0x10_0000, 0x20_0000,
];
/// The largest copy (one 2 MiB system-memory chunk and 2 MiB of kernel-side video memory).
pub const SELF_TEST_BYTES: u32 = 0x20_0000;
/// The system-memory chunk orders the self-test tries for its contiguous source and destination buffers, largest
/// first: stock's `UVM_CPU_CHUNK_SIZES` (`UVM_PAGE_SIZE_2M | UVM_PAGE_SIZE_64K | PAGE_SIZE`, uvm_pmm_sysmem.h:40,
/// iterated largest-first by `block_alloc_cpu_chunk`, uvm_va_block.c:1545-1557). `uvm_cpu_chunk_alloc_page`
/// (uvm_pmm_sysmem.c:559-565) passes `__GFP_NORETRY | __GFP_NOWARN` above order 0 so fragmented host memory fails
/// high-order requests immediately without compaction stalls and lets the caller fall back to smaller orders, down to
/// order 0 (4 KiB, regular reclaim).
pub const SELF_TEST_CHUNK_ORDERS: [u32; 3] = [9, 4, 0];
/// Scattered 4 KiB system pages copied one by one through the IOMMU.
pub const SCATTER_PAGES: u32 = 64;
const _: () = assert!(
    (0x1000u32 << SELF_TEST_CHUNK_ORDERS[0]) == SELF_TEST_BYTES
        && SELF_TEST_CHUNK_ORDERS[SELF_TEST_CHUNK_ORDERS.len() - 1] == 0
);

/// Byte size of one contiguous self-test chunk of `order` (`4 KiB << order`); `None` past order 9
/// ([`SELF_TEST_BYTES`]).
pub const fn self_test_chunk_bytes(order: u32) -> Option<u32> {
    if order > 9 {
        return None;
    }
    Some(0x1000u32 << order)
}

/// Minimum kernel-side video memory needed by the self-test for contiguous copies up to `copy_bytes` and
/// [`SCATTER_PAGES`] 4 KiB scattered pages.
pub const fn self_test_vram_bytes(copy_bytes: u32) -> u32 {
    let scatter = SCATTER_PAGES * 0x1000;
    if copy_bytes > scatter {
        copy_bytes
    } else {
        scatter
    }
}

/// The prefix of [`SELF_TEST_SIZES`] that fits in a contiguous self-test buffer of `copy_bytes` bytes: all 10 sizes
/// (4 KiB..=2 MiB) for order 9, 5 sizes (4 KiB..=64 KiB) for order 4, 1 size (4 KiB) for order 0.
pub fn self_test_sizes(copy_bytes: u32) -> &'static [u32] {
    let mut n = 0;
    while n < SELF_TEST_SIZES.len() && SELF_TEST_SIZES[n] <= copy_bytes {
        n += 1;
    }
    &SELF_TEST_SIZES[..n]
}

/// Outcome of one attempt to allocate and DMA-map a contiguous self-test chunk at a single order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkTryErr {
    /// The requested order (or its contiguous DMA mapping) is unavailable under current memory or IOVA pressure:
    /// try the next smaller order in [`SELF_TEST_CHUNK_ORDERS`].
    NoMemory,
    /// A non-memory error (errno) that a smaller order will not cure: stop immediately.
    Fatal(i32),
}

/// Allocates one contiguous self-test chunk by walking [`SELF_TEST_CHUNK_ORDERS`] from the largest order
/// `<= max_order` down to order 0 (stock's `block_alloc_cpu_chunk`, uvm_va_block.c:1545-1557).
///
/// `try_order(order, bytes)` tries to allocate and DMA-map a chunk of `bytes` (`4 KiB << order`); on any failure it
/// must leave nothing allocated. On [`ChunkTryErr::NoMemory`] the next smaller order is tried; [`ChunkTryErr::Fatal`]
/// stops at once. Returns `(value, order, bytes)` on success, or the error when even order 0 fails.
pub fn alloc_chunk_with_fallback<T>(
    max_order: u32,
    mut try_order: impl FnMut(u32, u32) -> Result<T, ChunkTryErr>,
) -> Result<(T, u32, u32), ChunkTryErr> {
    let mut last = ChunkTryErr::NoMemory;
    for &order in &SELF_TEST_CHUNK_ORDERS {
        if order > max_order {
            continue;
        }
        let Some(bytes) = self_test_chunk_bytes(order) else {
            continue;
        };
        match try_order(order, bytes) {
            Ok(v) => return Ok((v, order, bytes)),
            Err(ChunkTryErr::NoMemory) => last = ChunkTryErr::NoMemory,
            Err(e @ ChunkTryErr::Fatal(_)) => return Err(e),
        }
    }
    Err(last)
}

/// The self-test's contiguous source and destination system-memory chunks after order fallback
/// ([`alloc_self_test_pair`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelfTestChunks<T> {
    pub src: T,
    pub dst: T,
    pub src_order: u32,
    pub dst_order: u32,
    /// Usable contiguous copy size (`min(src_bytes, dst_bytes)`, always `>= 4 KiB` and `<= SELF_TEST_BYTES`).
    pub copy_bytes: u32,
    /// Kernel-side video memory size needed for both contiguous and scattered self-test copies.
    pub vram_bytes: u32,
    /// Whether either chunk fell back below the preferred order 9 (`SELF_TEST_CHUNK_ORDERS[0]`).
    pub fell_back: bool,
}

/// Allocates both contiguous self-test chunks (`src`, then `dst`) using [`alloc_chunk_with_fallback`].
///
/// `src` starts at the largest order in [`SELF_TEST_CHUNK_ORDERS`] (order 9, 2 MiB); `dst` starts at `src`'s achieved
/// order (no need to request a larger order than `src` already got). If `dst` fails, `free(src)` is called before
/// returning the error so nothing leaks.
pub fn alloc_self_test_pair<T>(
    mut try_order: impl FnMut(u32, u32) -> Result<T, ChunkTryErr>,
    free: impl FnOnce(T),
) -> Result<SelfTestChunks<T>, ChunkTryErr> {
    let max = SELF_TEST_CHUNK_ORDERS[0];
    let (src, src_order, src_bytes) = alloc_chunk_with_fallback(max, &mut try_order)?;
    let (dst, dst_order, dst_bytes) = match alloc_chunk_with_fallback(src_order, &mut try_order) {
        Ok(d) => d,
        Err(e) => {
            free(src);
            return Err(e);
        }
    };
    let copy_bytes = if src_bytes < dst_bytes {
        src_bytes
    } else {
        dst_bytes
    };
    Ok(SelfTestChunks {
        src,
        dst,
        src_order,
        dst_order,
        copy_bytes,
        vram_bytes: self_test_vram_bytes(copy_bytes),
        fell_back: src_order < max || dst_order < max,
    })
}
/// How many contiguous-chunk copies the bandwidth pushes hold each way (2 MiB at order 9, or the fallback chunk size).
pub const BANDWIDTH_COPIES: u32 = 8;
/// Pushes of one copy each that the self-test queues to time a migrate's blocks without a wait between them.
pub const QUEUED_COPIES: u32 = 32;
/// The memset_8 value (`memset_8`'s two components, CONST_A the low word).
pub const MEMSET_VALUE: u64 = 0xa5a5_5a5a_c3c3_3c3c;
/// What the PRAMIN window writes into the memset page first, so the memset must change it.
pub const PRE_PATTERN: u32 = 0xaabb_ccdd;
/// The self-test's limit (not stock): it runs at the R620 GPU's first UVM registration, under the RM API node's
/// lock, so it stops (and the channel goes Invalid) once it has taken this long; each wait also has its own 4 s.
pub const SELF_TEST_BUDGET_NS: u64 = 1_000_000_000;
/// The wait limit of a push, `GPU_TIMEOUT_DEFAULT` (g_gpu_nvoc.h:907), as the scrubber's.
pub const WAIT_TIMEOUT_US: u64 = 4_000_000;
/// How long a wait polls without sleeping first (stock UVM spins with `cpu_relax`, scheduling only after 10 us,
/// uvm_common.c:25, 249-275), so the self-test's round trips are not rounded up to a sleep.
pub const WAIT_SPIN_US: u64 = 2_000;
/// How long a wait polls with only [`WAIT_RELAX_HINTS`] between two looks. A copy of one page or an invalidate is done
/// within a few microseconds, and a fault waits for it, so a pause of a microsecond would show in every fault.
pub const WAIT_RELAX_US: u64 = 50;
/// The spin hints between two such looks, about 0.2 us. Stock has one `cpu_relax` there, but its look takes no lock,
/// while ours holds the producer mutex, which other threads need for their pushes.
pub const WAIT_RELAX_HINTS: u32 = 16;

/// What a wait for a push does between two looks at the tracking semaphore.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitPause {
    /// [`WAIT_RELAX_HINTS`] spin hints.
    Relax,
    /// One microsecond without sleeping.
    Step,
    /// A sleep.
    Sleep,
}

/// The pause of a wait that has taken `waited_ns` and may poll for `spin_us` microseconds before it sleeps.
pub const fn wait_pause(waited_ns: u64, spin_us: u64) -> WaitPause {
    if waited_ns >= spin_us.saturating_mul(1000) {
        WaitPause::Sleep
    } else if waited_ns < WAIT_RELAX_US * 1000 {
        WaitPause::Relax
    } else {
        WaitPause::Step
    }
}

/// The self-test's pattern word `index` of buffer `seed`: distinct per seed and index, so a copy that moved nothing,
/// or moved another buffer's words, does not pass.
pub const fn pattern(seed: u32, index: u32) -> u32 {
    let mut x = seed.wrapping_mul(0x9e37_79b9) ^ index.wrapping_mul(0x85eb_ca6b) ^ 0x6a09_e667;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// A 64-bit FNV-1a checksum of 32-bit words, fed one word at a time (the kernel reads them volatile).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Checksum(u64);

impl Default for Checksum {
    fn default() -> Self {
        Self::new()
    }
}

impl Checksum {
    pub const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    pub fn add(&mut self, word: u32) {
        let mut i = 0;
        while i < 4 {
            self.0 ^= u64::from(((word >> (i * 8)) & 0xff) as u8);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
            i += 1;
        }
    }

    pub const fn value(&self) -> u64 {
        self.0
    }
}

/// The injected hang (`uvm_r620_kchan_hang=1`, debug only; managed plan S2 hardware validation "Injected fault"): a
/// host semaphore acquire (`uvm_hal_turing_host_semaphore_acquire`, uvm_turing_host.c:109-127: 32-bit circular >=,
/// the TSG may switch away while it waits) of this word of the tracking semaphore's page, which starts 0 in the
/// zeroed channel buffer and which nothing ever writes, for [`HANG_PAYLOAD`]: never satisfied.
pub const HANG_SEMAPHORE_OFFSET: u32 = SEMAPHORE_OFFSET + 0x100;
/// The injected hang's acquire payload: `(0 - 1) as i32 < 0`, so the circular >= never holds against the 0 word.
pub const HANG_PAYLOAD: u32 = 1;
const _: () = assert!(
    HANG_SEMAPHORE_OFFSET.is_multiple_of(4)
        && HANG_SEMAPHORE_OFFSET > SEMAPHORE_OFFSET + 8
        && HANG_SEMAPHORE_OFFSET + 4 <= USERD_OFFSET
);

// ---- the managed path's TLB invalidates (`uvm_r620_kchan=2`, managed plan S2 step C) ----

/// `uvm_r620_kchan=2`: the managed path's TLB invalidates of the R620 GPU's page trees are pushed MEM_OPs on the
/// channel ([`invalidate_route`]).
pub const KCHAN_MODE_INVALIDATES: u32 = 2;

/// Where a managed-path TLB invalidate of one GPU page tree goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidateRoute {
    /// A MEM_OP pushed on the UVM channel and waited for, as stock UVM invalidates a GPU VA space's page tree from
    /// its MEMOPS channel (`uvm_tlb_batch_end` -> `tlb_invalidate_all`, uvm_tlb_batch.c:80-108); the worker's
    /// invalidate only when the push does not complete ([`route_invalidate`]).
    Push,
    /// The path the module had before: on the R620 GPU the VF MMU invalidate of every PDB on its runtime worker
    /// (`MemOp::TlbInvalidate` through the RM request slot), on another GPU its own invalidate.
    Worker,
}

/// The route of a managed-path invalidate: pushed only with `uvm_r620_kchan=2` (`kchan_mode`) and a page tree of the
/// R620 GPU (the channel exists on no other); every other mode and GPU keeps the worker's path unchanged.
pub const fn invalidate_route(kchan_param: u32, r620_tree: bool) -> InvalidateRoute {
    if kchan_mode(kchan_param) == KCHAN_MODE_INVALIDATES && r620_tree {
        InvalidateRoute::Push
    } else {
        InvalidateRoute::Worker
    }
}

/// The membar of a managed-path invalidate after page-table changes of kind `update`, as stock picks it for a VA
/// block's PTE changes (`block_pte_op_membar`, uvm_va_block.c:6549-6559): a permission upgrade (MAP) none; a
/// revocation (an unmap, a split or merge that clears entries) `uvm_hal_downgrade_membar_type` (uvm_hal.c:780-795),
/// which is SYS for memory that is not this GPU's own video memory, and managed memory on the R620 path is always in
/// system memory. `tlb_invalidate_all` turns any membar into ACK_TYPE GLOBALLY and a SYS one into SYSMEMBAR EN
/// (uvm_ampere_host.c:239-249): the same fields the worker's VF invalidate sets for a downgrade and leaves clear for an
/// upgrade (`gsp_client::vf_tlb_invalidate`).
pub const fn invalidate_membar(update: super::gsp_client::PteUpdate) -> uvm_push::Membar {
    match update {
        super::gsp_client::PteUpdate::Upgrade => uvm_push::Membar::None,
        super::gsp_client::PteUpdate::Downgrade => uvm_push::Membar::Sys,
    }
}

/// The depth of every managed-path invalidate: 0, `TLB_INVALIDATE_PAGE_TABLE_LEVEL` UP_TO_PDE3, every level of the
/// tree (uvm_ampere_host.c:234-237), the depth stock's page-tree teardown passes (uvm_mmu.c:1225). Deviation: stock's
/// batch passes the depth of the biggest page size it changed (`tlb_batch_flush_invalidate_all`, uvm_tlb_batch.c:
/// 80-87; `page_table_depth_ampere`, uvm_ampere_mmu.c:39-48: 3 for 2 MiB, 4 for 4 KiB and 64 KiB), which never names
/// a higher level than this; the managed path does not record which levels a change touched (PDE0 splits and merges,
/// new directories), so the widest is invalidated, as the worker's VF invalidate does (no level field). In an
/// invalidate of one window ([`UpgradeInval`]) it takes the directory entries above that window along.
pub const INVALIDATE_DEPTH: u32 = 0;

/// The TLB invalidates after PTEs were written that allow more than the ones they replaced. One that is missing makes
/// the GPU fault again; it cannot reach freed memory. The GPU keeps the entries of all other addresses.
///
/// Stock invalidates each block's PTEs by themselves in the push that writes them (`tlb_batch_flush_invalidate_per_va`,
/// uvm_tlb_batch.c:47-78), and a whole VA space only for more than 4 parts of one block (uvm_tlb_batch.h:36) or for new
/// directories (uvm_mmu.c:741, 825). Not for the page tables of Hopper and Blackwell, which have one level more.
pub struct UpgradeInval<'a> {
    /// The VA spaces; at most 16.
    pub pdbs: &'a [uvm_push::Phys],
    /// Bit i: `pdbs[i]` is invalidated whole.
    pub whole: u16,
    /// Else only these 2 MiB windows of it: the address, and in the low bits the index in `pdbs`.
    pub windows: &'a [u64],
}

impl UpgradeInval<'_> {
    const WINDOW: u64 = 2 << 20;

    /// A window goes with [`INVALIDATE_DEPTH`], where stock names depth 3 (UP_TO_PDE0). "The PDE caches covering the
    /// specified VA range" go from the depth down (uvm_hal.h:118-144), so an old entry for a directory above the window
    /// goes too. Whoever linked that directory may not have invalidated yet, or never will, because there was no memory
    /// for the page table below it. With depth 3 the GPU could then fault on the window without end.
    pub fn encode<S: uvm_push::Sink>(&self, p: &mut uvm_push::Push<S>) -> uvm_push::Result<()> {
        use uvm_push::{Membar, PushError};
        let is_whole = |i: usize| {
            let bit = 1u16.checked_shl(i as u32);
            bit.is_some_and(|bit| self.whole & bit != 0)
        };
        let root = |i: usize| {
            let pdb = self.pdbs.get(i);
            pdb.and_then(|pdb| invalidate_pdb(pdb.address, pdb.aperture))
                .ok_or(PushError::Invalid)
        };
        for i in (0..self.pdbs.len()).filter(|&i| is_whole(i)) {
            p.tlb_invalidate_all(root(i)?, INVALIDATE_DEPTH, Membar::None)?;
        }
        for &window in self.windows {
            let i = (window % Self::WINDOW) as usize;
            let at = window & !(Self::WINDOW - 1);
            if !is_whole(i) {
                let (depth, bytes) = (INVALIDATE_DEPTH, Self::WINDOW);
                p.tlb_invalidate_va(root(i)?, depth, at, bytes, bytes, Membar::None)?;
            }
        }
        Ok(())
    }
}

/// The PDB aperture of a UVM page tree matching `SET_PAGE_DIRECTORY` (`!root_vid` = sysmem):
/// [`uvm_push::Aperture::Vid`] (`MEM_OP_C_TLB_INVALIDATE_PDB_APERTURE_VID_MEM = 0`) when the root page
/// lives in video memory, and [`uvm_push::Aperture::Sys`] (`SYS_MEM_COHERENT = 2 << 10`) when it lives
/// in coherent system memory (`uvm_page_tree_pdb_address`, uvm_mmu.h:474-480;
/// `uvm_hal_ampere_host_tlb_invalidate_all`, uvm_ampere_host.c:221-226).
pub const fn pdb_aperture(root_vid: bool) -> uvm_push::Aperture {
    if root_vid {
        uvm_push::Aperture::Vid
    } else {
        uvm_push::Aperture::Sys
    }
}

/// The PDB a managed-path invalidate names: the page tree's root page and its true aperture
/// (`uvm_push::Aperture::Vid` when `root_vid == true`, `uvm_push::Aperture::Sys` when `root_vid == false`,
/// matching `SET_PAGE_DIRECTORY` and stock `uvm_page_tree_pdb_address`, uvm_mmu.h:474-480). `None`: no root,
/// or one the MEM_OP cannot name (not 4 KiB-aligned or past its 59 address bits,
/// `uvm_push::Push::tlb_invalidate_all`): such a tree keeps the worker's invalidate.
pub const fn invalidate_pdb(root: u64, aperture: uvm_push::Aperture) -> Option<uvm_push::Phys> {
    if root == 0 || root & 0xfff != 0 || (root >> 32) > (1 << 27) - 1 {
        return None;
    }
    Some(uvm_push::Phys {
        address: root,
        aperture,
    })
}

/// Whether a pushed TLB invalidate targeting `pdbs` touches any video-memory page directory whose CPU
/// page-table writes go through the BAR1 write-combining window (`PtWindow::wr64`) and must therefore
/// be flushed to FB (`drain_bar1_wc` + `NV_UFLUSH_FB_FLUSH` / `NV_XAL_EP_ZB_UFLUSH_FB_FLUSH`) before
/// submitting `MEM_OP_D_OPERATION_MMU_TLB_INVALIDATE`.
pub fn needs_vid_pt_fb_flush(pdbs: &[uvm_push::Phys]) -> bool {
    pdbs.iter().any(|p| p.aperture == uvm_push::Aperture::Vid)
}

/// Orders a BAR1 WC -> FB flush strictly before submitting a pushed TLB invalidate whenever any
/// target PDB lives in video memory ([`needs_vid_pt_fb_flush`]) or `force_fb_flush` is set (a GPU
/// with an active BAR1 WC page-table pool where even a sysmem-rooted tree may hold VIDMEM child
/// tables). If `fb_flush` fails, `push` is not invoked and its error propagates.
pub fn push_after_vid_fb_flush<C, T, E>(
    ctx: &mut C,
    pdbs: &[uvm_push::Phys],
    force_fb_flush: bool,
    fb_flush: impl FnOnce(&mut C) -> Result<(), E>,
    push: impl FnOnce(&mut C) -> Result<T, E>,
) -> Result<T, E> {
    if force_fb_flush || needs_vid_pt_fb_flush(pdbs) {
        fb_flush(ctx)?;
    }
    push(ctx)
}

/// Runs the flush of [`push_after_vid_fb_flush`] unless there was no store into a page table in video memory since the
/// last one. `stores`: their number, read by the caller before the flush, so that a store beside it makes the next one
/// run. `flushed`: that number at the last flush that was completed.
pub fn flush_new_stores<E>(
    flushed: &mut u64,
    stores: u64,
    fb_flush: impl FnOnce() -> Result<(), E>,
) -> Result<(), E> {
    if *flushed != stores {
        fb_flush()?;
        *flushed = stores;
    }
    Ok(())
}

/// What a pushed invalidate came to (`ga10x_uvmch::tlb_invalidate`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pushed {
    /// The push completed: the channel executed the MEM_OP before its tracking semaphore release (with a downgrade's
    /// ACK GLOBALLY and SYSMEMBAR, only once every TLB dropped the old translations and the accesses made through them
    /// reached memory, uvm_ampere_host.c:239-244).
    Completed,
    /// Nothing was submitted: the channel is not Ready (never built, destroyed, Invalid, or its session ended), the
    /// ring had no room, or the PDB cannot be named. The channel is as it was.
    NotSubmitted,
    /// Submitted, not seen complete (errno): a wait timeout, an RC, the session's end, or a register access that
    /// failed after the GPFIFO entry was committed. The channel is Invalid for the rest of the session.
    Failed(i32),
}

/// One managed-path invalidate along `route`: with [`InvalidateRoute::Push`], `push` first, and `done` when it
/// completed; otherwise (`Worker`, or a push that did not complete) `worker`, which gets what the push came to (None:
/// not routed). Nothing the push left undone is ever taken as done: a downgrade's pages are freed only after one of
/// the two invalidates completed, and a failed worker invalidate keeps the module's policy (`R620_TLB_STALE`, the
/// pages kept).
pub fn route_invalidate<T>(
    route: InvalidateRoute,
    done: T,
    push: impl FnOnce() -> Pushed,
    worker: impl FnOnce(Option<Pushed>) -> T,
) -> T {
    match route {
        InvalidateRoute::Push => match push() {
            Pushed::Completed => done,
            other => worker(Some(other)),
        },
        InvalidateRoute::Worker => worker(None),
    }
}

/// Whether a UVM registration of the R620 GPU counted in the session tagged `registered` still counts towards the
/// channel's users of the session tagged `current` (`ga10x_uvmch::gpu_released`): only in the session it was made in.
/// A registration made before a session restart is released against the new session's layer, whose count it never
/// raised (step B review). Tag 0 is never a session's.
pub const fn registration_counts(registered: u64, current: u64) -> bool {
    registered != 0 && registered == current
}

/// MB/s (10^6 bytes per second) of `bytes` moved in `ns`; 0 for no time. Integer only (no floating point in the
/// kernel object).
pub const fn mb_per_s(bytes: u64, ns: u64) -> u64 {
    if ns == 0 {
        return 0;
    }
    match bytes.checked_mul(1000) {
        Some(b) => b / ns,
        None => u64::MAX,
    }
}

#[cfg(test)]
#[path = "uvm_channel_tests.rs"]
mod tests;
