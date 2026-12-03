use super::*;
extern crate std;
use std::vec::Vec;

/// One block `channelFillCePb` wrote (ce_memset_vectors.rs).
struct MemsetVector {
    class: u32,
    pb_va: u64,
    put: u32,
    dst: u64,
    len: u32,
    pattern: u32,
    pipelined: bool,
    finish: bool,
    payload: u32,
    words: &'static [u32],
}

/// The blocks `ceutilsMemset_IMPL` submitted for one memset: (dst, size, pipelined,
/// bInsertFinishPayload, payload).
struct ChunkVector {
    dst: u64,
    len: u64,
    pipelined: bool,
    last_payload: u64,
    ok: bool,
    submitted: u64,
    chunks: &'static [(u64, u32, bool, bool, u32)],
}

/// The runs `_scrubCombinePages` built for the pages of one extent.
struct RunVector {
    base: u64,
    size: u64,
    page: u64,
    runs: &'static [(u64, u64)],
}

/// What `scrubCheckAndWaitForSize` waited for, given the pending items' sizes from
/// lastSeenIdByClient + 1 on.
struct WaitVector {
    last_seen: u64,
    num_pages: u64,
    page: u64,
    sizes: &'static [u64],
    target: Option<u64>,
}

include!("ce_memset_vectors.rs");

#[test]
fn constants_match_the_stock_headers_and_channel_layout() {
    for &(name, value) in STOCK_CONSTANTS {
        let ours = match name {
            "methodSizePerBlock" => METHOD_SIZE_PER_BLOCK as u64,
            "channelNumGpFifioEntries" => NUM_COPY_BLOCKS as u64,
            "channelPbSize" => PB_SIZE as u64,
            "GPFIFO_SIZE" => GPFIFO_SIZE as u64,
            "semaOffset" => SEMA_OFFSET as u64,
            "finishPayloadOffset" => FINISH_PAYLOAD_OFFSET as u64,
            "channelSize" => CHANNEL_SIZE as u64,
            "channelNotifierSize" => CHANNEL_NOTIFIER_SIZE as u64,
            "NV906F_GP_ENTRY__SIZE" => GP_ENTRY_SIZE as u64,
            "WORK_SUBMIT_TOKEN.info32" => WORK_SUBMIT_TOKEN_INFO32 as u64,
            "Nvc56fControl.GPGet" => USERD_GP_GET as u64,
            "Nvc56fControl.GPPut" => USERD_GP_PUT as u64,
            "NVC361_NOTIFY_CHANNEL_PENDING" => NOTIFY_CHANNEL_PENDING as u64,
            "CE_MAX_BYTES_PER_LINE" => CE_MAX_BYTES_PER_LINE,
            "MAX_SCRUB_ITEMS" => MAX_SCRUB_ITEMS,
            "SCRUB_MAX_BYTES_PER_LINE" => SCRUB_MAX_BYTES_PER_LINE,
            "MEMSET_PATTERN" => MEMSET_PATTERN as u64,
            "AMPERE_DMA_COPY_B" => AMPERE_DMA_COPY_B as u64,
            "NVA06F_CTRL_CMD_GPFIFO_SCHEDULE" => GPFIFO_SCHEDULE_CMD as u64,
            "sizeof(NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS)" => GPFIFO_SCHEDULE_PARAMS.len() as u64,
            // _memmgrMemUtilsScrubInitScheduleChannel: bEnable TRUE, the other two zero
            "offsetof(bEnable)" => {
                assert_eq!(GPFIFO_SCHEDULE_PARAMS[value as usize], 1);
                value
            }
            "offsetof(bSkipSubmit)" | "offsetof(bSkipEnable)" => {
                assert_eq!(GPFIFO_SCHEDULE_PARAMS[value as usize], 0);
                value
            }
            other => panic!("no Rust constant for {other}"),
        };
        assert_eq!(ours, value, "{name}");
    }
    assert_eq!(STOCK_CONSTANTS.len(), 23);
    // the plan's layout: 0x6D pages, the GPFIFO right after the pushbuffer
    assert_eq!(CHANNEL_PAGES, 0x6D);
    assert_eq!(GPFIFO_OFFSET, 0x6_4000);
    assert_eq!(BLOCK_DWORDS, 25);
}

#[test]
fn memset_blocks_match_channel_fill_ce_pb_dword_for_dword() {
    let mut seen = [false; 4];
    for v in MEMSET_BLOCKS {
        let b = MemsetBlock {
            class: v.class,
            pb_va: v.pb_va,
            put: v.put,
            dst: v.dst,
            len: v.len,
            pattern: v.pattern,
            pipelined: v.pipelined,
            finish: v.finish.then_some(v.payload),
        };
        let mut out = [0xdead_beefu32; BLOCK_DWORDS];
        let n = encode_memset_block(&b, &mut out);
        assert_eq!(&out[..n], v.words, "{b:?}");
        assert_eq!(n, if v.finish { 24 } else { 20 });
        assert!(
            out[n..].iter().all(|&w| w == 0xdead_beef),
            "wrote past the block"
        );
        if v.class == AMPERE_DMA_COPY_B {
            seen[(v.pipelined as usize) | ((v.finish as usize) << 1)] = true;
        }
    }
    assert_eq!(
        seen, [true; 4],
        "every pipelined/finish combination on AD102"
    );
    assert!(MEMSET_BLOCKS.iter().any(|v| v.dst > 0xFFFF_FFFF));
    assert!(MEMSET_BLOCKS
        .iter()
        .any(|v| v.finish && v.payload == u32::MAX));
    for put in [0, 1, NUM_COPY_BLOCKS - 1] {
        assert!(MEMSET_BLOCKS.iter().any(|v| v.put == put));
    }
}

#[test]
fn launch_dma_values_of_the_scrubber_stream() {
    // channel_utils.c:1114-1180 on AMPERE_DMA_COPY_B
    assert_eq!(
        launch_dma_memset(AMPERE_DMA_COPY_B, true, true),
        0x0400_258D
    );
    assert_eq!(
        launch_dma_memset(AMPERE_DMA_COPY_B, false, true),
        0x0400_258E
    );
    assert_eq!(
        launch_dma_memset(AMPERE_DMA_COPY_B, true, false),
        0x0400_2581
    );
    assert_eq!(
        launch_dma_memset(AMPERE_DMA_COPY_B, false, false),
        0x0400_2582
    );
    // the classes before Turing keep PLC
    assert_eq!(launch_dma_memset(0xC3B5, true, true), 0x0000_258D);
    assert_eq!(push_method(NV906F_SET_OBJECT, 1), 0x2001_0000);
    assert_eq!(push_method(NV906F_SEMAPHOREA, 4), 0x2004_0004);
    assert_eq!(push_method(NVB0B5_SET_SEMAPHORE_A, 3), 0x2003_0090);
    assert_eq!(push_method(NVB0B5_LAUNCH_DMA, 1), 0x2001_00C0);
    assert_eq!(HOST_SEMAPHORED_RELEASE, 0x0110_0002);
}

#[test]
fn encoder_wraps_like_stock_on_any_input() {
    let b = MemsetBlock {
        class: u32::MAX,
        pb_va: u64::MAX,
        put: u32::MAX,
        dst: u64::MAX,
        len: u32::MAX,
        pattern: u32::MAX,
        pipelined: true,
        finish: Some(u32::MAX),
    };
    let mut out = [0u32; BLOCK_DWORDS];
    assert_eq!(encode_memset_block(&b, &mut out), 24);
    // the finish semaphore VA wraps: u64::MAX + 0x6C004
    assert_eq!((out[14], out[15]), (0, 0x6C003));
    assert_eq!(out[1], 0xffff, "SET_OBJECT keeps NVCLASS (15:0)");
    let _ = gp_entry(u64::MAX, u32::MAX, u32::MAX);
    let _ = gp_entry_offset(u32::MAX);
    assert_eq!(next_put(u32::MAX), 0);
    assert_eq!(block_offset(u32::MAX), u32::MAX.wrapping_mul(0x64));
}

#[test]
fn gp_entries_match_channel_fill_gp_fifo() {
    for &(pb_va, put, last, len, e0, e1, slot) in GP_ENTRIES {
        assert_eq!(
            gp_entry(pb_va, put, len),
            [e0, e1],
            "pb_va {pb_va:#x} put {put}"
        );
        assert_eq!(gp_entry_offset(last), slot);
        // channelWaitForFreeEntry hands out the slot after lastSubmittedEntry
        assert_eq!(next_put(last), put);
    }
    assert_eq!(GP_ENTRIES.len(), 24);
    assert_eq!(next_put(NUM_COPY_BLOCKS - 1), 0);
    assert_eq!(block_offset(4095), 0x6_3F9C);
    assert!(entry_free(3, 4) && !entry_free(4, 4));
}

#[test]
fn kick_writes_gp_put_then_rings_the_usermode_doorbell() {
    use crate::rmapi::gpu::{r620_usermode_base, LEGACY_USERMODE_BASE, R620_USERMODE_BASE};
    // GPPut of Nvc56fControl (clc56f.h:62), in a USERD page of the kernel-side area
    assert_eq!(gp_put_address(0x5_d040_0000), Some(0x5_d040_008c));
    assert_eq!(gp_put_address(u64::MAX - 0x8b), None);
    // NVC361_NOTIFY_CHANNEL_PENDING + vfPageOffset: the VF registers stock maps on the R620 Ada session,
    // or NV_USERMODE with r620_usermode_legacy
    assert_eq!(r620_usermode_base(false), R620_USERMODE_BASE);
    assert_eq!(r620_usermode_base(true), LEGACY_USERMODE_BASE);
    assert_eq!(
        doorbell_register(r620_usermode_base(false)),
        Some(0xbb_0090)
    );
    assert_eq!(doorbell_register(r620_usermode_base(true)), Some(0x81_0090));
    assert_eq!(doorbell_register(u64::from(u32::MAX)), None);
    assert_eq!(doorbell_register(u64::MAX), None);
}

#[test]
fn progress_extends_like_ceutils_update_progress() {
    for &(last, hw, want) in PROGRESS {
        assert_eq!(extend_progress(last, hw), want, "last {last:#x} hw {hw:#x}");
    }
    let mut last = 0;
    for &(hw, want) in PROGRESS_RUN {
        last = extend_progress(last, hw);
        assert_eq!(last, want, "hw {hw:#x}");
    }
    // the run crosses several wraps
    assert_eq!(PROGRESS_RUN.last().map(|r| r.1 >> 32), Some(3));
}

#[test]
fn memset_chunks_match_ceutils_memset() {
    for v in MEMSET_CHUNKS {
        let Some(chunks) = memset_chunks(v.dst, v.len, v.pipelined) else {
            assert!(!v.ok && v.chunks.is_empty() && v.len == 0);
            assert_eq!(v.submitted, v.last_payload);
            continue;
        };
        assert!(v.ok);
        // one payload per memset, and stock keeps only its 32 bits as lastSubmittedPayload
        let payload = memset_payload(v.last_payload);
        assert_eq!(v.submitted, payload as u64);
        let got: Vec<_> = chunks
            .map(|c| (c.dst, c.len, c.pipelined, c.last, payload))
            .collect();
        assert_eq!(
            got.as_slice(),
            v.chunks,
            "dst {:#x} len {:#x}",
            v.dst,
            v.len
        );
    }
    assert!(MEMSET_CHUNKS.iter().any(|v| v.chunks.len() == 3));
    assert!(MEMSET_CHUNKS
        .iter()
        .any(|v| v.ok && v.submitted < v.last_payload));
}

#[test]
fn scrub_runs_match_scrub_combine_pages() {
    for v in SCRUB_RUNS {
        let runs: Vec<_> = scrub_runs(v.base, v.size, v.page).unwrap().collect();
        assert_eq!(
            runs.as_slice(),
            v.runs,
            "base {:#x} size {:#x} page {:#x}",
            v.base,
            v.size,
            v.page
        );
    }
    for page in [0x1000, 0x1_0000, 0x20_0000] {
        assert!(SCRUB_RUNS
            .iter()
            .any(|v| v.page == page && v.runs.len() > 1));
    }
    assert!(SCRUB_RUNS.iter().any(|v| v.base >= 0x1_0000_0000));
    assert_eq!(scrub_run_limit(0x1000), 0xFFFF_F000);
    assert_eq!(scrub_run_limit(0x1_0000), 0xFFFF_0000);
    assert_eq!(scrub_run_limit(0x20_0000), 0xFFE0_0000);
    assert_eq!(scrub_run_limit(0x1_8000_0000), 0x1_8000_0000);
    // inputs stock never sees: refused rather than looping or splitting a page
    assert!(scrub_runs(0, 0x1000, 0).is_none());
    assert!(scrub_runs(0, 0x1800, 0x1000).is_none());
    assert!(scrub_runs(u64::MAX - 0xfff, 0x2000, 0x1000).is_none());
    assert_eq!(scrub_runs(0x1000, 0, 0x1000).unwrap().count(), 0);
}

#[test]
fn wait_targets_match_scrub_check_and_wait_for_size() {
    for v in WAIT_TARGETS {
        let pending = v
            .sizes
            .iter()
            .enumerate()
            .map(|(k, &size)| (v.last_seen + 1 + k as u64, size));
        assert_eq!(
            target_for(pending, v.num_pages, v.page),
            v.target,
            "last_seen {} num_pages {} page {:#x} sizes {:x?}",
            v.last_seen,
            v.num_pages,
            v.page,
            v.sizes
        );
    }
    // the `<=` boundary: landing exactly on the need takes one more item
    assert_eq!(
        target_for(
            [(1, 0x10_0000), (2, 0x10_0000), (3, 0x10_0000)],
            32,
            0x1_0000
        ),
        Some(3)
    );
    assert_eq!(
        target_for(
            [(1, 0x10_0000), (2, 0x10_0000), (3, 0x10_0000)],
            31,
            0x1_0000
        ),
        Some(2)
    );
    assert_eq!(target_for([(1, 0x1000)], 1, 0), None);
    assert_eq!(
        target_for([(1, u64::MAX), (2, u64::MAX)], u64::MAX, 1),
        Some(2)
    );
}

const GR0: u32 = 1;
const COPY: [u32; 6] = [0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e];

fn engine(rm_engine_type: u32, runlist: u32, pbdma: &[u32]) -> DeviceInfoEngine {
    let mut e = DeviceInfoEngine {
        rm_engine_type,
        runlist,
        pbdma: [0; 2],
        num_pbdmas: pbdma.len() as u32,
        ..DeviceInfoEngine::default()
    };
    for (slot, &id) in e.pbdma.iter_mut().zip(pbdma) {
        *slot = id;
    }
    e
}

/// The R620 session's exposure rule (ga10x_mem.rs `engine_exposed`): no SEC2, no COPY4.
fn exposed(t: u32) -> bool {
    t != 0x26 && t != 0x0d
}

#[test]
fn scrub_ce_is_the_first_exposed_async_ce() {
    // GR0 with two GRCEs sharing its runlist and PBDMAs (CE0, CE1), async CEs on their own
    // runlists (CE2, CE3), CE4 hidden like stock's engine table
    let ad102 = [
        engine(GR0, 0, &[0, 1]),
        engine(COPY[0], 0, &[0]),
        engine(COPY[1], 0, &[1]),
        engine(COPY[2], 1, &[2]),
        engine(COPY[3], 2, &[3]),
        engine(COPY[4], 3, &[4]),
        engine(0x26, 4, &[5]),
    ];
    assert!(ce_is_grce(&ad102, COPY[0]) && ce_is_grce(&ad102, COPY[1]));
    assert!(!ce_is_grce(&ad102, COPY[2]) && !ce_is_grce(&ad102, COPY[4]));
    assert!(!ce_is_grce(&ad102, GR0), "not a copy engine");
    assert_eq!(select_scrub_ce(&ad102, exposed), Some(2));
    assert_eq!(copy_engine_type(2), 0x0b);

    // only GRCEs and the hidden CE4 left: stock's INSUFFICIENT_RESOURCES
    let grce_only = [ad102[0], ad102[1], ad102[2], ad102[5]];
    assert_eq!(select_scrub_ce(&grce_only, exposed), None);
    assert_eq!(select_scrub_ce(&grce_only, |_| true), Some(4));

    // on GR's runlist but on a PBDMA GR does not use: no GR partner, so not a GRCE
    let own_pbdma = [engine(GR0, 0, &[0, 1]), engine(COPY[0], 0, &[7])];
    assert!(!ce_is_grce(&own_pbdma, COPY[0]));
    assert_eq!(select_scrub_ce(&own_pbdma, exposed), Some(0));

    // a GR on another runlist sharing the PBDMA id is not a partner either
    let other_runlist = [engine(GR0, 1, &[0]), engine(COPY[0], 0, &[0])];
    assert!(!ce_is_grce(&other_runlist, COPY[0]));

    // no PBDMA: the partner lookup fails and stock's fallback lists every engine, GR included
    let no_pbdma = [
        engine(GR0, 0, &[0]),
        engine(COPY[0], 5, &[]),
        engine(COPY[1], 6, &[6]),
    ];
    assert!(ce_is_grce(&no_pbdma, COPY[0]));
    assert_eq!(select_scrub_ce(&no_pbdma, exposed), Some(1));
    // ... and without a GR engine that fallback finds none
    assert!(!ce_is_grce(&[engine(COPY[0], 5, &[])], COPY[0]));

    // absent CEs are skipped; nothing at all gives None
    assert_eq!(
        select_scrub_ce(&[engine(COPY[5], 9, &[9])], exposed),
        Some(5)
    );
    assert_eq!(select_scrub_ce(&[], exposed), None);
    assert_eq!(select_scrub_ce(&[engine(GR0, 0, &[0])], exposed), None);
}
