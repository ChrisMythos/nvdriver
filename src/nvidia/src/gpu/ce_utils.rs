//! The copy-engine memset stream of NVIDIA's CeUtils, the kernel channel stock's PMA scrubber uses
//! to zero freed video memory (scrub-on-free), for the R620 Ada session (AD102, copy class
//! `AMPERE_DMA_COPY_B`). Pure encoders and arithmetic only. Building the channel, writing the
//! pushbuffer and ringing the doorbell belong to the kernel layer (scrub plan S9-S11), and the
//! scrub state machine to the core allocator (S12): nothing here is wired into a runtime path yet.
//!
//! Every method, value and order is derived from NVIDIA's open-gpu-kernel-modules 620.73.04
//! (file:line citations are to that tree). `ce_memset_vectors.rs` holds what the stock functions
//! themselves compute: `tools/gen_ce_memset_vectors.py` extracts `channelFillCePb` and its helpers,
//! the GPFIFO entry of `channelFillGpFifo`, `ceutilsMemset_IMPL`, `ceutilsUpdateProgress_IMPL`,
//! `_scrubCombinePages` and `scrubCheckAndWaitForSize` verbatim from that tree, compiles them over
//! the SDK class headers on stub objects (`tools/gen_ce_memset_vectors.c`) and records their
//! output; `ce_utils_tests.rs` checks every dword against it.
//!
//! The encoders store one word at a time and never fill or copy slices, so a kernel caller emits
//! no `memset`/`memcpy` (tools/check_kernel_module.py). Address arithmetic wraps like the stock
//! `NvU64`/`NvU32` arithmetic it mirrors, so no input can trip an overflow check.
#![forbid(unsafe_code)]

use super::kchan::{ce_is_grce, DeviceInfoEngine};

/// `NV_USERMODE` (`dev_usermode.h`, NVC361 `0x810000`).
pub const LEGACY_USERMODE_BASE: u64 = 0x81_0000;
/// The usermode window of a Turing–Blackwell GSP-RM GPU (`NV_VIRTUAL_FUNCTION + 0x30000`).
pub const R620_USERMODE_BASE: u64 = 0xbb_0000;

/// Usermode (doorbell) window BAR0 offset: `NV_VIRTUAL_FUNCTION + 0x30000` (`0xbb_0000`) or legacy
/// `NV_USERMODE` (`0x81_0000`).
pub const fn r620_usermode_base(legacy: bool) -> u64 {
    if legacy {
        LEGACY_USERMODE_BASE
    } else {
        R620_USERMODE_BASE
    }
}

// ---- the channel buffer (channelSetupChannelBufferSizes, channel_utils.c:214-249) ----

/// `NUM_COPY_BLOCKS` (ce_utils_sizes.h:27): pushbuffer blocks and GPFIFO entries of the channel
/// (`channelNumGpFifioEntries`, channel_utils.c:236).
pub const NUM_COPY_BLOCKS: u32 = 4096;
/// `CE_METHOD_SIZE_PER_BLOCK` (ce_utils_sizes.h:35): the bytes reserved for one memset block, the
/// `methodSizePerBlock` of a `CE_SCRUBBER_CHANNEL` (channel_utils.c:229).
pub const METHOD_SIZE_PER_BLOCK: u32 = 0x64;
/// One block in dwords: the encoder's output array.
pub const BLOCK_DWORDS: usize = (METHOD_SIZE_PER_BLOCK / 4) as usize;
/// `NV906F_GP_ENTRY__SIZE` (cl906f.h:135).
pub const GP_ENTRY_SIZE: u32 = 8;
/// `channelPbSize` = METHOD_SIZE_PER_BLOCK * NUM_COPY_BLOCKS (channel_utils.c:239). The pushbuffer
/// starts the channel buffer; block `put` is at `put * METHOD_SIZE_PER_BLOCK` (channel_utils.c:812).
pub const PB_SIZE: u32 = METHOD_SIZE_PER_BLOCK * NUM_COPY_BLOCKS;
/// The GPFIFO follows the pushbuffer (channel_utils.c:494-495): `GPFIFO_SIZE` =
/// NV906F_GP_ENTRY__SIZE * NUM_COPY_BLOCKS (ce_utils_sizes.h:30).
pub const GPFIFO_OFFSET: u32 = PB_SIZE;
pub const GPFIFO_SIZE: u32 = GP_ENTRY_SIZE * NUM_COPY_BLOCKS;
/// `semaOffset` (channel_utils.c:246): the host semaphore, released with each block's put index
/// once host has read the block (`channelAddHostSema`, channel_utils.c:716-746).
pub const SEMA_OFFSET: u32 = PB_SIZE + GPFIFO_SIZE;
/// `finishPayloadOffset` (channel_utils.c:247; CHANNEL_HOST_SEMAPHORE_SIZE 4, ce_utils_sizes.h:28):
/// the CE semaphore, released with the payload by a memset's last block (channel_utils.c:828-852).
pub const FINISH_PAYLOAD_OFFSET: u32 = SEMA_OFFSET + 4;
/// `channelSize` (channel_utils.c:240-241; CHANNEL_ENGINE_SEMAPHORE_SIZE 4, ce_utils_sizes.h:29).
pub const CHANNEL_SIZE: u32 = FINISH_PAYLOAD_OFFSET + 4;
/// CHANNEL_SIZE in 4 KiB pages, rounded up.
pub const CHANNEL_PAGES: u32 = CHANNEL_SIZE.div_ceil(0x1000);
/// `CHANNEL_NOTIFIER_SIZE` (ce_utils_sizes.h:31-32): sizeof(NvNotification) 16
/// (nvgputypes.h:56-64) * NV_CHANNELGPFIFO_NOTIFICATION_TYPE__SIZE_1 3 (nvos.h:2870); the
/// `channelNotifierSize` (channel_utils.c:235).
pub const CHANNEL_NOTIFIER_SIZE: u32 = 0x30;
/// `info32` (+8, nvgputypes.h:61) of notifier entry NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN
/// (1, nvos.h:2868): where a CPU-RM channel reads its doorbell token (channel_utils.c:548-567).
pub const WORK_SUBMIT_TOKEN_INFO32: u32 = 0x18;
/// `GPGet` / `GPPut` of the channel's USERD (`Nvc56fControl`, clc56f.h:48-64). Stock writes the
/// put index to GPPut (channel_utils.c:519).
pub const USERD_GP_GET: u32 = 0x88;
pub const USERD_GP_PUT: u32 = 0x8C;
/// `NVC361_NOTIFY_CHANNEL_PENDING` (clc361.h:33): the usermode doorbell register
/// `kfifoUpdateUsermodeDoorbell` writes the token to (channel_utils.c:566-567).
pub const NOTIFY_CHANNEL_PENDING: u32 = 0x90;

/// Where GPPut of the channel's USERD at `userd` is: the word stock writes the put index to
/// (`pControlGPFifo->GPPut`, channel_utils.c:519; +0x8C, clc56f.h:62). `None` past the address
/// space.
pub const fn gp_put_address(userd: u64) -> Option<u64> {
    userd.checked_add(USERD_GP_PUT as u64)
}

/// The BAR0 register a kernel channel's doorbell is rung at: `NVC361_NOTIFY_CHANNEL_PENDING` +
/// `vfPageOffset` (`kfifoUpdateUsermodeDoorbell_IMPL`, kernel_fifo.c:4187 and 4204; Ada has no BAR1
/// doorbell, so the GPU_REG_WR32 branch), `vfPageOffset` being the usermode window
/// `usermode_base` (`kfifoConstructUsermodeMemdescs_TU102`, kernel_fifo_tu102.c:1311-1318;
/// `rmapi::gpu::r620_usermode_base`). `None` when that is not a 32-bit BAR0 offset.
pub const fn doorbell_register(usermode_base: u64) -> Option<u32> {
    match usermode_base.checked_add(NOTIFY_CHANNEL_PENDING as u64) {
        Some(reg) if reg <= u32::MAX as u64 => Some(reg as u32),
        _ => None,
    }
}

// ---- the scrubber (mem_scrub.h) and CeUtils limits ----

/// `MAX_SCRUB_ITEMS` (mem_scrub.h:56): the scrub list's ring of outstanding work items.
pub const MAX_SCRUB_ITEMS: u64 = 4096;
/// `SCRUB_MAX_BYTES_PER_LINE` (mem_scrub.h:55): the largest run `_scrubCombinePages` builds.
pub const SCRUB_MAX_BYTES_PER_LINE: u64 = 0xFFFF_FFFF;
/// `CE_MAX_BYTES_PER_LINE` (ce_utils_sizes.h:34): the largest block `ceutilsMemset` pushes.
pub const CE_MAX_BYTES_PER_LINE: u64 = 0xFFFF_FFFF;
/// `MEMSET_PATTERN` (mem_scrub.h:46). `_scrubMemory` leaves the pattern zeroed
/// (mem_scrub.c:1081-1084).
pub const MEMSET_PATTERN: u32 = 0;

// ---- classes and methods ----

/// `AMPERE_DMA_COPY_B` (clc7b5.h:33): AD102's copy class, the largest CE class
/// (`memmgrMemUtilsGetCopyEngineClass_GM107`, mem_utils_gm107.c:1243-1291) and so the channel's
/// `hTdCopyClass` (mem_utils_gm107.c:941) and its copy object's class.
pub const AMPERE_DMA_COPY_B: u32 = 0xC7B5;
/// The classes `channelPushMethod` leaves DISABLE_PLC off for (channel_utils.c:1153-1160):
/// MAXWELL_DMA_COPY_A (clb0b5.h:33), PASCAL_DMA_COPY_A (clc0b5.h:33), PASCAL_DMA_COPY_B
/// (clc1b5.h:33), VOLTA_DMA_COPY_A (clc3b5.h:33).
const PRE_PLC_CLASSES: [u32; 4] = [0xB0B5, 0xC0B5, 0xC1B5, 0xC3B5];

/// `RM_SUBCHANNEL` (channel_utils.h:61).
pub const RM_SUBCHANNEL: u32 = 0;
/// `NV906F_SET_OBJECT` (cl906f.h:70) and `NV906F_SEMAPHOREA` (cl906f.h:78; B, C, D follow at +4).
pub const NV906F_SET_OBJECT: u32 = 0x0000;
pub const NV906F_SEMAPHOREA: u32 = 0x0010;
/// `NVB0B5_SET_SEMAPHORE_A` (clb0b5.h:39; B 0x244, PAYLOAD 0x248 follow).
pub const NVB0B5_SET_SEMAPHORE_A: u32 = 0x0240;
/// `NVB0B5_SET_DST_PHYS_MODE` (clb0b5.h:61).
pub const NVB0B5_SET_DST_PHYS_MODE: u32 = 0x0264;
/// `NVB0B5_LAUNCH_DMA` (clb0b5.h:66).
pub const NVB0B5_LAUNCH_DMA: u32 = 0x0300;
/// `NVB0B5_OFFSET_OUT_UPPER` (clb0b5.h:126; LOWER 0x40C follows).
pub const NVB0B5_OFFSET_OUT_UPPER: u32 = 0x0408;
/// `NVB0B5_LINE_LENGTH_IN` (clb0b5.h:134).
pub const NVB0B5_LINE_LENGTH_IN: u32 = 0x0418;
/// `NVB0B5_SET_REMAP_CONST_A` (clb0b5.h:138).
pub const NVB0B5_SET_REMAP_CONST_A: u32 = 0x0700;
/// `NVB0B5_SET_REMAP_COMPONENTS` (clb0b5.h:142).
pub const NVB0B5_SET_REMAP_COMPONENTS: u32 = 0x0708;

/// `SET_REMAP_COMPONENTS` of a memset (channel_utils.c:1042-1045): DST_X CONST_A (4, 2:0) |
/// COMPONENT_SIZE ONE (0, 17:16) | NUM_DST_COMPONENTS ONE (0, 25:24) (clb0b5.h:143-186): one-byte
/// components, so any length is exact.
pub const REMAP_COMPONENTS_MEMSET: u32 = 4;
/// `SET_DST_PHYS_MODE_TARGET_LOCAL_FB` (clb0b5.h:62-63): a scrub target is ADDR_FBMEM
/// (`_scrubMemory`, mem_scrub.c:1059-1062; channel_utils.c:1081-1083).
pub const DST_PHYS_MODE_LOCAL_FB: u32 = 0;

/// `LAUNCH_DMA` fields (clb0b5.h:66-102, clc5b5.h:135-137, clc8b5.h:83-85).
pub const LAUNCH_DMA_PIPELINED: u32 = 1;
pub const LAUNCH_DMA_NON_PIPELINED: u32 = 2;
pub const LAUNCH_DMA_FLUSH_ENABLE: u32 = 1 << 2;
pub const LAUNCH_DMA_SEMAPHORE_ONE_WORD: u32 = 1 << 3;
pub const LAUNCH_DMA_SRC_PITCH: u32 = 1 << 7;
pub const LAUNCH_DMA_DST_PITCH: u32 = 1 << 8;
pub const LAUNCH_DMA_REMAP_ENABLE: u32 = 1 << 10;
pub const LAUNCH_DMA_DST_PHYSICAL: u32 = 1 << 13;
pub const LAUNCH_DMA_DISABLE_PLC: u32 = 1 << 26;
/// `COPY_TYPE_DEFAULT` (clc8b5.h:83-85), what a non-secure copy sets (channel_utils.c:759-762).
pub const LAUNCH_DMA_COPY_TYPE_DEFAULT: u32 = 0;

/// `SEMAPHORED` of the host semaphore release (channel_utils.c:729-731): OPERATION RELEASE (2,
/// 3:0) | RELEASE_WFI DIS (1, 20:20) | RELEASE_SIZE 4BYTE (1, 24:24) (cl906f.h:84-98).
pub const HOST_SEMAPHORED_RELEASE: u32 = 2 | (1 << 20) | (1 << 24);

/// `NV_PUSH_METHOD(_INC_METHOD, RM_SUBCHANNEL, method, count)` (channel_utils.h:63-67;
/// cl906f.h:163-177): SEC_OP INC_METHOD (1, 31:29), METHOD_COUNT (28:16), METHOD_SUBCHANNEL
/// (15:13, RM_SUBCHANNEL 0) and METHOD_ADDRESS (`method >> 2`, 11:0), each masked to its field as
/// `DRF_NUM` does.
pub const fn push_method(method: u32, count: u32) -> u32 {
    (1 << 29) | ((count & 0x1fff) << 16) | ((RM_SUBCHANNEL & 0x7) << 13) | ((method >> 2) & 0xfff)
}

/// The `LAUNCH_DMA` data of a memset block (`channelPushMethod`, channel_utils.c:1114-1180, after
/// `channelPushMemoryProperties` returned DST_TYPE PHYSICAL, channel_utils.c:1101-1104): REMAP and,
/// past Volta, DISABLE_PLC; pitch layouts, single line; PIPELINED or NON_PIPELINED; on a memset's
/// last block (`bInsertFinishPayload`) also FLUSH and the one-word semaphore release
/// (channel_utils.c:843). `AMPERE_DMA_COPY_B`: 0x0400258D last pipelined, 0x0400258E last
/// non-pipelined, 0x04002581 a pipelined block before the last.
pub const fn launch_dma_memset(class: u32, pipelined: bool, finish: bool) -> u32 {
    let mut disable_plc = LAUNCH_DMA_DISABLE_PLC;
    let mut i = 0;
    while i < PRE_PLC_CLASSES.len() {
        if PRE_PLC_CLASSES[i] == class {
            disable_plc = 0;
        }
        i += 1;
    }
    let transfer = if pipelined {
        LAUNCH_DMA_PIPELINED
    } else {
        LAUNCH_DMA_NON_PIPELINED
    };
    let (flush, sema) = if finish {
        (LAUNCH_DMA_FLUSH_ENABLE, LAUNCH_DMA_SEMAPHORE_ONE_WORD)
    } else {
        (0, 0)
    };
    LAUNCH_DMA_REMAP_ENABLE
        | disable_plc
        | LAUNCH_DMA_SRC_PITCH
        | LAUNCH_DMA_DST_PITCH
        | LAUNCH_DMA_DST_PHYSICAL
        | transfer
        | flush
        | sema
        | LAUNCH_DMA_COPY_TYPE_DEFAULT
}

/// One memset block of the pushbuffer (`CHANNEL_PB_INFO` of a non-secure memset to ADDR_FBMEM,
/// as `ceutilsMemset_IMPL` fills it, ce_utils.c:702-743, plus the channel fields
/// `channelFillCePb` reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemsetBlock {
    /// The copy class: SET_OBJECT's data (`classEngineID` = DRF_NUM(906F, _SET_OBJECT, _NVCLASS,
    /// class), kernel_channel_gm107.c:82) and `hTdCopyClass` for DISABLE_PLC.
    pub class: u32,
    /// GPU VA of the channel buffer (`pbGpuVA`): the host semaphore is at `+SEMA_OFFSET`, the
    /// finish semaphore at `+FINISH_PAYLOAD_OFFSET` (channel_utils.c:733, 840).
    pub pb_va: u64,
    /// The block's put index (channel_utils.c:403), released on the host semaphore.
    pub put: u32,
    /// Physical video-memory address (`memdescGetPtePhysAddr`, ce_utils.c:742).
    pub dst: u64,
    /// Bytes (`memsetSizeContig`, ce_utils.c:725).
    pub len: u32,
    /// `REMAP_CONST_A`: the byte value written (MEMSET_PATTERN for a scrub).
    pub pattern: u32,
    pub pipelined: bool,
    /// `Some(payload)` on the last block of a memset (`bInsertFinishPayload`, ce_utils.c:744).
    pub finish: Option<u32>,
}

struct Push<'a> {
    out: &'a mut [u32; BLOCK_DWORDS],
    n: usize,
}

impl Push<'_> {
    /// `NV_PUSH_DATA` (channel_utils.h:71). A block never exceeds BLOCK_DWORDS (24 at most).
    fn data(&mut self, word: u32) {
        if let Some(slot) = self.out.get_mut(self.n) {
            *slot = word;
            self.n += 1;
        }
    }

    fn method(&mut self, method: u32, data: &[u32]) {
        self.data(push_method(method, data.len() as u32));
        for &word in data {
            self.data(word);
        }
    }
}

const fn hi32(v: u64) -> u32 {
    (v >> 32) as u32
}

const fn lo32(v: u64) -> u32 {
    v as u32
}

/// `channelFillCePb` (channel_utils.c:800-865) for a non-secure memset of local video memory with
/// the finish semaphore in the channel buffer (the scrubber's CeUtils is built without
/// EXPOSE_FINISH_SEMA, mem_scrub.c:150-155 and ce_utils.c:377-380), writing dword by dword:
/// - SET_OBJECT class (channel_utils.c:818)
/// - SET_REMAP_CONST_A pattern, SET_REMAP_COMPONENTS (channel_utils.c:1041-1045)
/// - SET_DST_PHYS_MODE LOCAL_FB (channel_utils.c:1081-1094)
/// - OFFSET_OUT_UPPER/LOWER hi(dst), lo(dst) (channel_utils.c:1106-1108)
/// - LINE_LENGTH_IN len (channel_utils.c:826)
/// - last block only: SET_SEMAPHORE_A/B/PAYLOAD hi, lo of the finish semaphore, payload
///   (channel_utils.c:828-852)
/// - LAUNCH_DMA [`launch_dma_memset`] (channel_utils.c:1169-1178)
/// - SEMAPHOREA..D hi, lo of the host semaphore, put, [`HOST_SEMAPHORED_RELEASE`]
///   (channel_utils.c:740-744)
///
/// Returns the dwords written: 24 (0x60 bytes) for a last block, 20 otherwise; both fit the 0x64
/// bytes stock asserts (channel_utils.c:862-864).
pub fn encode_memset_block(b: &MemsetBlock, out: &mut [u32; BLOCK_DWORDS]) -> usize {
    let mut p = Push { out, n: 0 };
    p.method(NV906F_SET_OBJECT, &[b.class & 0xffff]);
    p.method(NVB0B5_SET_REMAP_CONST_A, &[b.pattern]);
    p.method(NVB0B5_SET_REMAP_COMPONENTS, &[REMAP_COMPONENTS_MEMSET]);
    p.method(NVB0B5_SET_DST_PHYS_MODE, &[DST_PHYS_MODE_LOCAL_FB]);
    p.method(NVB0B5_OFFSET_OUT_UPPER, &[hi32(b.dst), lo32(b.dst)]);
    p.method(NVB0B5_LINE_LENGTH_IN, &[b.len]);
    if let Some(payload) = b.finish {
        let sema = b.pb_va.wrapping_add(FINISH_PAYLOAD_OFFSET as u64);
        p.method(NVB0B5_SET_SEMAPHORE_A, &[hi32(sema), lo32(sema), payload]);
    }
    p.method(
        NVB0B5_LAUNCH_DMA,
        &[launch_dma_memset(b.class, b.pipelined, b.finish.is_some())],
    );
    let host = b.pb_va.wrapping_add(SEMA_OFFSET as u64);
    p.method(
        NV906F_SEMAPHOREA,
        &[hi32(host), lo32(host), b.put, HOST_SEMAPHORED_RELEASE],
    );
    p.n
}

// ---- submission bookkeeping (channelWaitForFreeEntry, channelFillGpFifo) ----

/// The put index of the next block (channel_utils.c:403): one past `lastSubmittedEntry`.
pub const fn next_put(last_submitted: u32) -> u32 {
    last_submitted.wrapping_add(1) % NUM_COPY_BLOCKS
}

/// Whether the block at `put` may be written: host has released a different index on the host
/// semaphore (`channelWaitForFreeEntry`, channel_utils.c:406-416).
pub const fn entry_free(host_sema: u32, put: u32) -> bool {
    host_sema != put
}

/// Byte offset of block `put` in the channel buffer (channel_utils.c:485, 812).
pub const fn block_offset(put: u32) -> u32 {
    put.wrapping_mul(METHOD_SIZE_PER_BLOCK)
}

/// Byte offset in the channel buffer of the GPFIFO entry a submission writes. Stock writes slot
/// `lastSubmittedEntry`, one before the put index it then writes to GPPut (channel_utils.c:494-498,
/// 519), and only afterwards sets `lastSubmittedEntry` to put (ce_utils.c:643).
pub const fn gp_entry_offset(last_submitted: u32) -> u32 {
    GPFIFO_OFFSET.wrapping_add(last_submitted.wrapping_mul(GP_ENTRY_SIZE))
}

/// The GPFIFO entry for block `put` of `methods_len` bytes (channel_utils.c:485-492; cl906f.h:136-154):
/// entry 0 is NO_CONTEXT_SWITCH FALSE with GET (31:2) the low word of the block's VA >> 2, entry 1
/// GET_HI (7:0) the high word, LENGTH (30:10) the dword count, LEVEL MAIN. The block offset is the
/// 32-bit product stock computes before widening.
pub const fn gp_entry(pb_va: u64, put: u32, methods_len: u32) -> [u32; 2] {
    let va = pb_va.wrapping_add(block_offset(put) as u64);
    let entry0 = ((lo32(va) >> 2) & 0x3fff_ffff) << 2;
    let entry1 = (hi32(va) & 0xff) | (((methods_len >> 2) & 0x1f_ffff) << 10);
    [entry0, entry1]
}

/// `NVA06F_CTRL_CMD_GPFIFO_SCHEDULE` (ctrla06fgpfifo.h:66).
pub const GPFIFO_SCHEDULE_CMD: u32 = 0xa06f_0103;
/// `NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS` { bEnable, bSkipSubmit, bSkipEnable }, three NvBool bytes
/// (ctrla06fgpfifo.h:69-73), as `_memmgrMemUtilsScrubInitScheduleChannel` sends it: zeroed, then
/// bEnable TRUE (mem_utils.c:2014-2021).
pub const GPFIFO_SCHEDULE_PARAMS: [u8; 3] = [1, 0, 0];

// ---- progress ----

/// `ceutilsUpdateProgress_IMPL` (ce_utils.c:916-951): the 64-bit payload last completed, from the
/// previous one and the 32-bit value the CE released. Equal low words: unchanged; a smaller one:
/// the high word steps (one wrap per call at most, as in stock).
pub const fn extend_progress(last: u64, hw: u32) -> u64 {
    if hw == last as u32 {
        return last;
    }
    let mut v = last;
    if hw < last as u32 {
        v = v.wrapping_add(1 << 32);
    }
    (v & 0xFFFF_FFFF_0000_0000) | hw as u64
}

// ---- splitting the work ----

/// The payload of the next memset (ce_utils.c:703-704): `lastSubmittedPayload + 1` stored in the
/// 32-bit `CHANNEL_PB_INFO.payload`. Stock then writes that truncated value back to its 64-bit
/// `lastSubmittedPayload`, so its counter restarts at 0 after 2^32 memsets rather than growing
/// past 32 bits (the vectors record this); a caller keeping 64-bit ids gives the CE their low word.
pub const fn memset_payload(last_submitted: u64) -> u32 {
    last_submitted.wrapping_add(1) as u32
}

/// One block of a memset of contiguous video memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemsetChunk {
    pub dst: u64,
    pub len: u32,
    pub pipelined: bool,
    /// `bInsertFinishPayload`: the block that releases the memset's payload.
    pub last: bool,
}

/// The blocks of [`memset_chunks`].
#[derive(Clone, Debug)]
pub struct MemsetChunks {
    dst: u64,
    left: u64,
    pipelined: bool,
}

/// `ceutilsMemset_IMPL`'s loop (ce_utils.c:717-756) on a contiguous ADDR_FBMEM descriptor (the
/// scrubber's, mem_scrub.c:1059-1062): blocks of at most CE_MAX_BYTES_PER_LINE; the first is
/// pipelined as the caller asks (the scrubber always does, mem_scrub.c:1084), every later one is;
/// only the last releases the payload. All blocks of one memset share one payload
/// (ce_utils.c:703-704). `None` for an empty memset, which stock refuses with INVALID_ARGUMENT
/// (ce_utils.c:696-700).
pub fn memset_chunks(dst: u64, len: u64, pipelined: bool) -> Option<MemsetChunks> {
    if len == 0 {
        return None;
    }
    Some(MemsetChunks {
        dst,
        left: len,
        pipelined,
    })
}

impl Iterator for MemsetChunks {
    type Item = MemsetChunk;

    fn next(&mut self) -> Option<MemsetChunk> {
        if self.left == 0 {
            return None;
        }
        let len = self.left.min(CE_MAX_BYTES_PER_LINE);
        let chunk = MemsetChunk {
            dst: self.dst,
            len: len as u32,
            pipelined: self.pipelined,
            last: len == self.left,
        };
        self.pipelined = true;
        self.left -= len;
        self.dst = self.dst.wrapping_add(len);
        Some(chunk)
    }
}

/// The longest run `_scrubCombinePages` builds from pages of `page` bytes: pages join a run while
/// the run stays within SCRUB_MAX_BYTES_PER_LINE (mem_scrub.c:1114-1126), so
/// floor(0xFFFFFFFF / page) pages, or a single page when one page is already larger.
pub const fn scrub_run_limit(page: u64) -> u64 {
    if page > SCRUB_MAX_BYTES_PER_LINE {
        page
    } else {
        (SCRUB_MAX_BYTES_PER_LINE / page) * page
    }
}

/// The runs of [`scrub_runs`].
#[derive(Clone, Debug)]
pub struct ScrubRuns {
    next: u64,
    end: u64,
    limit: u64,
}

/// `_scrubCombinePages` (mem_scrub.c:1095-1132) on the pages of one contiguous extent: the scrub
/// items `scrubSubmitPages` submits for a free of `size` bytes at `base` in pages of `page` bytes
/// (the frame size the allocation was made with, `pmaFreePages`' size, phys_mem_allocator.c:1385-1391,
/// 1527). `None` when `page` is 0, `size` is not a whole number of pages or the extent wraps; an
/// empty free yields no runs (scrubSubmitPages, mem_scrub.c:431).
pub fn scrub_runs(base: u64, size: u64, page: u64) -> Option<ScrubRuns> {
    if page == 0 || !size.is_multiple_of(page) {
        return None;
    }
    let end = base.checked_add(size)?;
    Some(ScrubRuns {
        next: base,
        end,
        limit: scrub_run_limit(page),
    })
}

impl Iterator for ScrubRuns {
    /// (base, size)
    type Item = (u64, u64);

    fn next(&mut self) -> Option<(u64, u64)> {
        if self.next >= self.end {
            return None;
        }
        let size = (self.end - self.next).min(self.limit);
        let run = (self.next, size);
        self.next += size;
        Some(run)
    }
}

/// `scrubCheckAndWaitForSize` (mem_scrub.c:592-650), called when an allocation of `num_pages`
/// pages of `page` bytes ran out of memory (phys_mem_allocator.c:1057-1066): walks the pending
/// items `(id, size)` oldest first, taking items while the pages taken so far are `<=`
/// `num_pages` (mem_scrub.c:614-616; an item counts `size / page` whole pages, and the `<=` takes
/// one more item when the total lands exactly on `num_pages`). Returns the id of the last item
/// taken, the progress to wait for (`_scrubWaitAndSave` waits for lastSeenIdByClient + the items
/// taken, mem_scrub.c:875; ids are consecutive from lastSeenIdByClient + 1, mem_scrub.c:750,
/// 972-984), or `None` when nothing is pending, which stock answers with NO_MEMORY
/// (mem_scrub.c:633-636). `page` 0 (a division by zero in stock) also gives `None`.
pub fn target_for<I: IntoIterator<Item = (u64, u64)>>(
    pending: I,
    num_pages: u64,
    page: u64,
) -> Option<u64> {
    if page == 0 {
        return None;
    }
    let mut pages = 0u64;
    let mut target = None;
    for (id, size) in pending {
        if pages > num_pages {
            break;
        }
        pages = pages.saturating_add(size / page);
        target = Some(id);
    }
    target
}

// ---- choosing the copy engine ----

/// `GPU_MAX_CES` (g_gpu_nvoc.h:868) = ENG_CE__SIZE_1 (g_eng_desc_nvoc.h:1274).
pub const MAX_CES: u32 = 20;

/// `RM_ENGINE_TYPE_COPY(n)` (gpu_engine_type.h:43, 139).
pub const fn copy_engine_type(n: u32) -> u32 {
    0x09 + n
}

/// `ceutilsGetFirstCe_IMPL` with bAsync TRUE and no MIG (ce_utils.c:49-88), as the scrubber's
/// CeUtils calls it (ce_utils.c:365): the lowest CE `n`, in KCE order (g_kernel_ce_nvoc.h:1129-1139),
/// that is present (`gpuCheckEngine_HAL`: COPY(n) in the device info table), not a GRCE
/// ([`ce_is_grce`]) and in the engine table (`gpuCheckEngineTable`: `exposed`, which on the R620
/// session leaves out COPY4, the engine stock's table lacks, captures/stock-ad102 and
/// `ga10x_mem.rs` `engine_exposed`). `None` where stock returns INSUFFICIENT_RESOURCES.
pub fn select_scrub_ce(engines: &[DeviceInfoEngine], exposed: impl Fn(u32) -> bool) -> Option<u32> {
    (0..MAX_CES).find(|&n| {
        let ce = copy_engine_type(n);
        engines.iter().any(|e| e.rm_engine_type == ce) && !ce_is_grce(engines, ce) && exposed(ce)
    })
}

#[cfg(test)]
#[path = "ce_utils_tests.rs"]
mod tests;
