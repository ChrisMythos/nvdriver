use super::*;
extern crate std;
use crate::gpu::fake_gsp::{FakeGsp, Fault, Host};
use crate::gpu::gsp_client::{
    encode_copy_server_reserved_pdes, ServerPdeLevel, GMMU_APERTURE_VIDEO,
    SPLIT_VAS_SERVER_RM_MANAGED_VA_START,
};
use crate::gpu::gsp_objects::{
    channel_620, ERROR_NOTIFIER_CTXDMA, ERROR_NOTIFIER_NONE, INTERNAL_TSG_ID_VALID,
    OS04_FLAGS_PRIVILEGED_CHANNEL, OS04_FLAGS_USERD_INDEX_PAGE_FIXED, PRIVILEGE_KERNEL,
};
use crate::gpu::gsp_rpc::{
    func, RmAllocHeader, RmControlHeader, FREE_PAYLOAD_BYTES, RM_ALLOC_HEADER_BYTES,
    RM_CONTROL_HEADER_BYTES,
};
use std::vec;
use std::vec::Vec;

fn rd(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn rd64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

/// The scrubber of an AD102 as the hardware run would build it: CE2 on runlist 1 (run 030: CE2 is the
/// first async CE, `ce_utils::select_scrub_ce`), ChID 1 and TSG id 1 (the first kernel ids, taken
/// before the golden context's), its memory at plausible addresses.
const CE: u32 = 2;
const MEMORY: ChannelMemory = ChannelMemory {
    chid: 1,
    tsg: 1,
    inst: 0x5_ff20_0000,
    userd: 0x5_ff20_1000,
    mthd: 0x1_2345_0000,
    mthd_size: 0x3000,
    notifier: 0x1_2346_0000,
    process_id: 4242,
    userd_sysmem: false,
};

#[test]
fn handles_classes_and_order_are_stocks() {
    // the client and its objects, in ceutilsConstruct's order; controls on the VA space and the channel. The root
    // alloc's hObject is the layer's (the client, as every R620 root alloc), not stock's NV01_NULL_OBJECT
    // (rpc.h:87-88; `Rpc::header`)
    let headers: Vec<_> = Rpc::ORDER
        .iter()
        .map(|r| {
            (
                r.control(),
                r.header(ce_utils::AMPERE_DMA_COPY_B),
                r.params_len(),
            )
        })
        .collect();
    assert_eq!(
        headers,
        [
            (false, (0xc1e0_f002, 0, 0xc1e0_f002, 0), 120),
            (false, (0xc1e0_f002, 0xc1e0_f002, 0xcaf0_0010, 0x80), 0x38),
            (false, (0xc1e0_f002, 0xcaf0_0010, 0xcaf0_0011, 0x2080), 4),
            (false, (0xc1e0_f002, 0xcaf0_0010, 0xbaba_0050, 0x90f1), 0x38),
            (true, (0xc1e0_f002, 0xbaba_0050, 0x90f1_0106, 0), 0xb8),
            (false, (0xc1e0_f002, 0xcaf0_0010, 0xbaba_0051, 0xc56f), 376),
            (false, (0xc1e0_f002, 0xbaba_0051, 0xbaba_0052, 0xc7b5), 8),
            (true, (0xc1e0_f002, 0xbaba_0051, 0xa06f_0103, 0), 3),
        ]
    );
    // the scrubber's handles stay out of the golden context's and every RM API client's
    assert_ne!(handle::CLIENT, 0xc1e0_f001);
    assert_ne!(handle::CLIENT >> 16, 0xc1d0);
    let steps: Vec<u32> = Rpc::ORDER.iter().map(|r| r.step() as u32).collect();
    assert_eq!(steps, [7, 8, 9, 10, 11, 13, 14, 15]);
    // the VAs: above GSP-RM's server range, the channel buffer and the notifier apart
    const {
        assert!(PB_VA >= SPLIT_VAS_SERVER_RM_MANAGED_VA_START + 0x2000_0000);
        assert!(PB_VA + ((ce_utils::CHANNEL_PAGES as u64) << 12) <= NOTIFIER_VA);
    }
    assert_eq!(PB_VA & 0xfff, 0);
    assert_eq!(NOTIFIER_VA & 0xfff, 0);
}

#[test]
fn object_parameters_are_the_ones_stock_forwards() {
    let mut p = [0xa5u8; 0x100];
    encode_client(&mut p).unwrap();
    assert_eq!((rd(&p, 0), rd(&p, 4)), (0xc1e0_f002, 0xffff_ffff));
    assert!(p[8..120].iter().all(|&b| b == 0));
    assert_eq!(p[120], 0xa5, "nothing past NV0000_ALLOC_PARAMETERS");

    let mut p = [0xa5u8; 0x40];
    encode_device(&mut p).unwrap();
    // deviceId 0, hClientShare the client, no target, flags 0, vaSpaceSize 0, vaMode 0
    assert_eq!((rd(&p, 0), rd(&p, 4)), (0, 0xc1e0_f002));
    assert!(p[8..0x38].iter().all(|&b| b == 0));

    let mut p = [0xa5u8; 8];
    encode_subdevice(&mut p).unwrap();
    assert_eq!(rd(&p, 0), 0);

    let mut p = [0xa5u8; 0x38];
    encode_vaspace(&mut p).unwrap();
    assert_eq!((rd(&p, 0), rd(&p, 4)), (0, 0x2000));
    assert!(p[8..].iter().all(|&b| b == 0));

    let mut p = [0u8; 8];
    encode_copy(&mut p, CE).unwrap();
    assert_eq!(
        (rd(&p, 0), rd(&p, 4)),
        (1, 0x0b),
        "VERSION_1, NV2080_ENGINE_TYPE_COPY2"
    );
    assert_eq!(ce_utils::GPFIFO_SCHEDULE_PARAMS, [1, 0, 0]);

    // short buffers are refused, never written past
    assert!(encode_client(&mut [0u8; 119]).is_err());
    assert!(encode_device(&mut [0u8; 0x37]).is_err());
    assert!(encode_vaspace(&mut [0u8; 0x37]).is_err());
    assert!(encode_copy(&mut [0u8; 7], CE).is_err());
    assert_eq!(scrub_mode(0), 0);
    assert_eq!(scrub_mode(1), 1);
    assert_eq!(scrub_mode(2), 2);
    assert_eq!(scrub_mode(3), 0);
    assert_eq!(scrub_mode(u32::MAX), 0);
}

#[test]
fn channel_parameters_follow_mem_utils_allocate_channel() {
    use channel_620 as c;
    let mut out = [0xa5u8; c::SIZE];
    let mut request = [0xa5u8; c::REQUEST_MIN];
    encode_channel(&mut out, &mut request, CE, &MEMORY).unwrap();
    assert_eq!(rd(&out, c::H_OBJECT_ERROR), handle::ERROR_NOTIFIER);
    assert_eq!(rd(&out, c::H_OBJECT_BUFFER), 0, "not forwarded");
    assert_eq!(rd64(&out, c::GPFIFO_OFFSET), 0x1_2006_4000);
    assert_eq!(rd(&out, c::GPFIFO_ENTRIES), 4096);
    // SKIP_SCRUBBER, PRIVILEGED (kernel), USERD index of ChID 1: INDEX 1, PAGE 0 FIXED
    assert_eq!(
        rd(&out, c::FLAGS),
        OS04_FLAGS_CHANNEL_SKIP_SCRUBBER
            | OS04_FLAGS_PRIVILEGED_CHANNEL
            | 1 << 8
            | OS04_FLAGS_USERD_INDEX_PAGE_FIXED
    );
    assert_eq!(rd(&out, c::H_CONTEXT_SHARE), 0);
    assert_eq!(rd(&out, c::H_VA_SPACE), handle::VASPACE);
    assert_eq!(rd(&out, c::H_USERD_MEMORY), handle::USERD);
    assert_eq!(rd64(&out, c::USERD_OFFSET), 0);
    assert_eq!(rd(&out, c::ENGINE_TYPE), 0x0b);
    assert_eq!(rd(&out, c::SUBDEVICE_ID), 0);
    assert_eq!(rd(&out, c::H_OBJECT_ECC_ERROR), 0);
    let memdesc = |at: usize| {
        (
            rd64(&out, at),
            rd64(&out, at + 8),
            rd(&out, at + 16),
            rd(&out, at + 20),
        )
    };
    assert_eq!(memdesc(c::INSTANCE_MEM), (MEMORY.inst, 0x1000, 2, 1));
    assert_eq!(memdesc(c::RAMFC_MEM), (MEMORY.inst, 0x200, 2, 1));
    assert_eq!(memdesc(c::USERD_MEM), (MEMORY.userd, 0x200, 2, 1));
    assert_eq!(memdesc(c::MTHDBUF_MEM), (MEMORY.mthd, 0x3000, 1, 0));
    // the notifier: a GPU-VA error context, CHANNEL_NOTIFIER_SIZE bytes of cached system memory
    assert_eq!(
        memdesc(c::ERROR_NOTIFIER_MEM),
        (MEMORY.notifier, 0x30, 1, 0)
    );
    assert_eq!(memdesc(c::ECC_ERROR_NOTIFIER_MEM), (0, 0, 0, 0));
    assert_eq!(rd(&out, c::H_PHYS_CHANNEL_GROUP), handle::GROUP);
    assert_eq!(
        rd(&out, c::INTERNAL_FLAGS),
        PRIVILEGE_KERNEL
            | ERROR_NOTIFIER_CTXDMA << 2
            | ERROR_NOTIFIER_NONE << 4
            | 1 << 8
            | INTERNAL_TSG_ID_VALID
    );
    assert_eq!(rd(&out, c::PROCESS_ID), 4242);
    assert_eq!(rd(&out, c::SUB_PROCESS_ID), 0);
    // the request alone, as `_memUtilsAllocateChannel` fills it
    assert_eq!(rd(&request, c::FLAGS), 1 << 23);
    assert_eq!(rd(&request, c::H_OBJECT_ERROR), handle::ERROR_NOTIFIER);
    assert!(request[c::H_USERD_MEMORY + 4..c::USERD_OFFSET]
        .iter()
        .all(|&b| b == 0));
    // a ChID past the USERD index range is refused (encode_channel_alloc_620)
    let big = ChannelMemory {
        chid: 4096,
        ..MEMORY
    };
    assert!(encode_channel(&mut out, &mut request, CE, &big).is_err());
}

#[test]
fn token_goes_into_the_work_submit_slot_of_the_notifier() {
    let (token, at, rec) = work_submit_token(1, 1, 0x1122_3344_5566_7788);
    assert_eq!(token, 1 << 16 | 1);
    assert_eq!(at, 0x10);
    assert_eq!(at + 8, u64::from(ce_utils::WORK_SUBMIT_TOKEN_INFO32));
    assert_eq!((rd(&rec, 0), rd(&rec, 4)), (0x1122_3344, 0x5566_7788));
    assert_eq!(rd(&rec, 8), token);
    assert_eq!(u16::from_le_bytes([rec[12], rec[13]]), 0);
    assert_eq!(u16::from_le_bytes([rec[14], rec[15]]), 0xffff);
    // it fits the notifier stock allocates (CHANNEL_NOTIFIER_SIZE, three slots)
    assert!(at + 16 <= u64::from(ce_utils::CHANNEL_NOTIFIER_SIZE));
    // the runlist field is 7 bits, the ChID 12 (NV_CTRL_VF_DOORBELL)
    assert_eq!(work_submit_token(0x81, 0x1001, 0).0, 1 << 16 | 1);
}

#[test]
fn release_frees_only_what_gsp_rm_cannot_reach() {
    // no client: GSP-RM never had anything
    assert_eq!(
        release(false, false, false),
        Release {
            free_client: false,
            buffers: true,
            channel_ids: true
        }
    );
    // a client whose free GSP-RM did not confirm: everything is held (the golden_held pattern)
    for channel in [false, true] {
        assert_eq!(
            release(true, channel, false),
            Release {
                free_client: true,
                buffers: false,
                channel_ids: false
            }
        );
    }
    // a confirmed free: the buffers go; the channel's ids only if GSP-RM never had the channel
    assert_eq!(
        release(true, false, true),
        Release {
            free_client: true,
            buffers: true,
            channel_ids: true
        }
    );
    assert_eq!(
        release(true, true, true),
        Release {
            free_client: true,
            buffers: true,
            channel_ids: false
        }
    );
}

#[test]
fn build_tracks_what_gsp_rm_may_hold() {
    // a refused client or channel does not exist; a transport error leaves it open
    for (rpc, answer, client, channel) in [
        (Rpc::Client, Ok(0x1f), false, false),
        (Rpc::Client, Err(-110), true, false),
        (Rpc::Channel, Ok(0x1f), true, false),
        (Rpc::Channel, Err(-5), true, true),
        (Rpc::Copy, Ok(0x56), true, true),
        (Rpc::Schedule, Err(-110), true, true),
    ] {
        let mut b = Build::default();
        for &r in Rpc::ORDER.iter() {
            b.sending(r);
            if r == rpc {
                assert!(!b.answered(r, answer));
                break;
            }
            assert!(b.answered(r, Ok(0)));
        }
        assert_eq!(
            (b.client, b.channel),
            (client, channel),
            "{rpc:?} {answer:?}"
        );
    }
}

#[test]
fn page_runs_merge_contiguous_dma() {
    let mut runs = PageRuns::new(PB_VA);
    let mut out = Vec::new();
    // pages 0-2 contiguous, 3 elsewhere, 4-5 contiguous after it
    for dma in [
        0x10_0000u64,
        0x10_1000,
        0x10_2000,
        0x40_0000,
        0x7_0000,
        0x7_1000,
    ] {
        out.extend(runs.push(dma));
    }
    out.extend(runs.finish());
    assert_eq!(
        out,
        [
            (PB_VA, 0x10_0000, 0x3000),
            (PB_VA + 0x3000, 0x40_0000, 0x1000),
            (PB_VA + 0x4000, 0x7_0000, 0x2000),
        ]
    );
    assert_eq!(runs.finish(), None);
    // every page of the channel buffer once, in VA order
    let mut runs = PageRuns::new(PB_VA);
    let mut mapped = 0u64;
    for i in 0..u64::from(ce_utils::CHANNEL_PAGES) {
        if let Some((va, _, bytes)) = runs.push(0x1_0000_0000 + i * 0x2000) {
            assert_eq!(va, PB_VA + mapped);
            mapped += bytes;
        }
    }
    mapped += runs.finish().map_or(0, |(_, _, bytes)| bytes);
    assert_eq!(mapped, u64::from(ce_utils::CHANNEL_PAGES) << 12);
}

/// The parameters of `rpc` as the kernel layer sends them.
fn params_of(rpc: Rpc) -> Vec<u8> {
    let mut p = vec![0u8; rpc.params_len()];
    match rpc {
        Rpc::Client => encode_client(&mut p).unwrap(),
        Rpc::Device => encode_device(&mut p).unwrap(),
        Rpc::Subdevice => encode_subdevice(&mut p).unwrap(),
        Rpc::VaSpace => encode_vaspace(&mut p).unwrap(),
        Rpc::ServerPdes => {
            let root = 0x5_ff21_0000u64;
            let level = |i: u64, size: u64, shift: u8| ServerPdeLevel {
                address: root + (i << 12),
                size,
                aperture: GMMU_APERTURE_VIDEO,
                page_shift: shift,
            };
            let levels = [
                level(0, 0x20, 47),
                level(1, 0x1000, 38),
                level(2, 0x1000, 29),
                level(3, 0x1000, 21),
            ];
            encode_copy_server_reserved_pdes(&mut p, SPLIT_VAS_SERVER_RM_MANAGED_VA_START, &levels)
                .unwrap();
        }
        Rpc::Channel => {
            let mut request = vec![0u8; channel_620::REQUEST_MIN];
            encode_channel(&mut p, &mut request, CE, &MEMORY).unwrap();
        }
        Rpc::Copy => encode_copy(&mut p, CE).unwrap(),
        Rpc::Schedule => p.copy_from_slice(&ce_utils::GPFIFO_SCHEDULE_PARAMS),
        // the scrubber has none (`SPEC.extra`); `Rpc::ORDER` never yields it
        Rpc::Extra => unreachable!("the scrubber allocates no object under its channel"),
    }
    p
}

/// `rpc` on the wire: (function, payload).
fn wire(rpc: Rpc) -> (u32, Vec<u8>) {
    let params = params_of(rpc);
    let (client, a, b, class) = rpc.header(ce_utils::AMPERE_DMA_COPY_B);
    if rpc.control() {
        let mut out = vec![0u8; RM_CONTROL_HEADER_BYTES + params.len()];
        RmControlHeader {
            client,
            object: a,
            cmd: b,
            status: 0,
            params_size: params.len() as u32,
        }
        .encode(&params, &mut out)
        .unwrap();
        (func::GSP_RM_CONTROL, out)
    } else {
        let mut out = vec![0u8; RM_ALLOC_HEADER_BYTES + params.len()];
        RmAllocHeader {
            client,
            parent: a,
            object: b,
            class,
            status: 0,
            params_size: params.len() as u32,
        }
        .encode(&params, &mut out)
        .unwrap();
        (func::GSP_RM_ALLOC, out)
    }
}

/// The layer's RM status of an answer (`Ga10xGpu::rm_alloc` / `rm_control` / `rm_free`): the RPC result, else
/// the embedded status.
fn status(host: &Host, function: u32, rpc_result: u32, bytes: usize) -> u32 {
    if rpc_result != 0 {
        return rpc_result;
    }
    let reply = host.reply_payload(bytes);
    match function {
        func::GSP_RM_ALLOC => rd(reply, 0x10),
        func::GSP_RM_CONTROL => rd(reply, 0x0c),
        _ => 0,
    }
}

/// The kernel layer's build loop over the fake GSP-RM, `refuse` naming the RPC GSP-RM refuses (with 0x1f) and
/// `free_refused` whether it also refuses the client's free. What GSP-RM got, the build's flags and the release.
fn build_over_fake_gsp(
    refuse: Option<Rpc>,
    free_refused: bool,
) -> (Vec<(u32, Vec<u8>)>, Build, Release) {
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    let mut b = Build::default();
    let mut failed = false;
    for &rpc in Rpc::ORDER.iter() {
        if Some(rpc) == refuse {
            gsp.script(Fault::EmbeddedStatus(0x1f));
        }
        let (function, payload) = wire(rpc);
        b.sending(rpc);
        let (h, bytes) = host.rpc(function, &payload, 8).unwrap();
        let st = status(&host, function, h.rpc_result, bytes);
        if !b.answered(rpc, Ok(st)) {
            assert_eq!(st, 0x1f);
            failed = true;
            break;
        }
    }
    assert_eq!(failed, refuse.is_some());
    let mut freed = false;
    if failed && b.client {
        if free_refused {
            gsp.script(Fault::RpcResult(0x1f));
        }
        let mut free = [0u8; FREE_PAYLOAD_BYTES];
        free[0..4].copy_from_slice(&handle::CLIENT.to_le_bytes());
        free[8..12].copy_from_slice(&handle::CLIENT.to_le_bytes());
        let (h, bytes) = host.rpc(func::FREE, &free, 8).unwrap();
        freed = status(&host, func::FREE, h.rpc_result, bytes) == 0;
    }
    gsp.assert_balanced();
    let sent = gsp
        .requests()
        .into_iter()
        .map(|r| (r.function, r.payload))
        .collect();
    (sent, b, b.release(freed))
}

/// The build's RPCs over the R620 linked queues of the fake GSP-RM, byte for byte: client, device with
/// hClientShare, subdevice, the PTETABLE_HEAP_MANAGED VA space, its server PDEs, the channel, the copy object, the
/// 3-byte schedule.
#[test]
fn build_sends_stocks_rpcs_in_order_over_the_linked_queues() {
    let (sent, b, _) = build_over_fake_gsp(None, false);
    let expected: Vec<_> = Rpc::ORDER.iter().map(|&r| wire(r)).collect();
    assert_eq!(sent, expected);
    assert_eq!((b.client, b.channel), (true, true));
    let at = |i: usize, off: usize| rd(&sent[i].1, off);
    let a = RM_ALLOC_HEADER_BYTES;
    let c = RM_CONTROL_HEADER_BYTES;
    assert_eq!((at(0, a), at(0, a + 4)), (handle::CLIENT, KERNEL_PID));
    assert_eq!(at(1, a + 4), handle::CLIENT, "hClientShare");
    assert_eq!(at(3, a + 4), 0x2000, "PTETABLE_HEAP_MANAGED");
    assert_eq!(at(4, 0x10), 0xb8);
    assert_eq!(at(5, 0x14), 376);
    assert_eq!(
        at(5, a + channel_620::FLAGS) & 1 << 23,
        1 << 23,
        "SKIP_SCRUBBER"
    );
    assert_eq!(at(5, a + channel_620::ENGINE_TYPE), 0x0b);
    assert_eq!((at(6, a), at(6, a + 4)), (1, 0x0b));
    assert_eq!(at(7, 0x10), 3, "GPFIFO_SCHEDULE_PARAMS is 3 bytes");
    assert_eq!(&sent[7].1[c..], &[1, 0, 0]);
}

/// A refusal at every step: the build stops there; the client is freed iff GSP-RM got it; the buffers go only
/// once no client is left; the ChID, TSG id and instance block go only if GSP-RM never had the channel.
#[test]
fn a_refusal_at_any_step_releases_only_what_gsp_rm_cannot_reach() {
    for (k, &refused) in Rpc::ORDER.iter().enumerate() {
        for free_refused in [false, true] {
            let (sent, b, rel) = build_over_fake_gsp(Some(refused), free_refused);
            let frees = sent.iter().filter(|(f, _)| *f == func::FREE).count();
            let rpcs = sent.len() - frees;
            assert_eq!(rpcs, k + 1, "{refused:?}: stops at the refused RPC");
            let client = refused != Rpc::Client;
            let channel = matches!(refused, Rpc::Copy | Rpc::Schedule);
            assert_eq!((b.client, b.channel), (client, channel), "{refused:?}");
            assert_eq!(frees, usize::from(client), "{refused:?}");
            if client {
                let free = &sent.last().unwrap().1;
                assert_eq!((rd(free, 0), rd(free, 8)), (handle::CLIENT, handle::CLIENT));
            }
            let freed = !client || !free_refused;
            assert_eq!(
                rel,
                Release {
                    free_client: client,
                    buffers: freed,
                    channel_ids: freed && !channel,
                },
                "{refused:?} free refused {free_refused}"
            );
        }
    }
}

// ---- the submission ring (scrub plan S11) ----

/// A fresh ring puts its first block at index 1 with the GPFIFO entry in slot 0 (stock writes slot
/// `lastSubmittedEntry`, channel_utils.c:494-495, then kicks put = that + 1); the put index wraps from 4095 to 0
/// and the entry slot is always the previous put.
#[test]
fn ring_puts_wrap_and_the_gp_slot_is_the_previous_entry() {
    let mut ring = Ring::default();
    assert_eq!(ring.next_block(), (1, ce_utils::GPFIFO_OFFSET));
    ring.kicked(1);
    assert_eq!(ring.next_block(), (2, ce_utils::GPFIFO_OFFSET + 8));
    ring.kicked(4095);
    assert_eq!(
        ring.next_block(),
        (0, ce_utils::GPFIFO_OFFSET + 4095 * ce_utils::GP_ENTRY_SIZE)
    );
    ring.kicked(0);
    assert_eq!(ring.next_block(), (1, ce_utils::GPFIFO_OFFSET));
    // every entry slot lies in the GPFIFO, past the pushbuffer and before the semaphores
    for entry in 0..ce_utils::NUM_COPY_BLOCKS {
        let r = Ring {
            last_entry: entry,
            ..Ring::default()
        };
        let (put, slot) = r.next_block();
        assert!(put < ce_utils::NUM_COPY_BLOCKS);
        assert!(slot >= ce_utils::GPFIFO_OFFSET && slot + 8 <= ce_utils::SEMA_OFFSET);
    }
    // a put index out of range is folded back, never stored as is
    ring.kicked(ce_utils::NUM_COPY_BLOCKS + 3);
    assert_eq!(ring.last_entry, 3);
}

/// Payloads stay monotonic past 2^32: the copy engine releases the low word, which progress extends again
/// (`ceutilsUpdateProgress_IMPL`, ce_utils.c:916-951). At 2^64 the counter wraps instead of trapping.
#[test]
fn ring_payloads_stay_monotonic_past_2_to_the_32() {
    let mut ring = Ring {
        last_entry: 0,
        last_payload: 0xffff_fffe,
        last_done: 0xffff_fffe,
    };
    let a = ring.next_payload();
    assert_eq!(a, 0xffff_ffff);
    assert_eq!(ring.progress(a as u32), Some(a));
    let b = ring.next_payload();
    assert_eq!(b, 0x1_0000_0000);
    assert_eq!(b as u32, 0, "the finish semaphore gets the low word");
    assert!(!ring.completed(b));
    assert_eq!(ring.progress(0), Some(b));
    assert!(ring.completed(b) && ring.completed(a));
    // nothing new completed: unchanged
    assert_eq!(ring.progress(0), Some(b));
    let mut end = Ring {
        last_payload: u64::MAX,
        ..Ring::default()
    };
    assert_eq!(end.next_payload(), 0);
}

/// The finish semaphore never counts past the last submitted payload: a value that would (a payload not yet
/// submitted, or one lower than the last seen, which extends past a wrap) is refused and progress stays.
#[test]
fn ring_progress_never_passes_the_last_submitted_payload() {
    let mut ring = Ring {
        last_entry: 0,
        last_payload: 5,
        last_done: 3,
    };
    assert_eq!(ring.progress(7), None);
    assert_eq!(ring.last_done, 3);
    assert_eq!(ring.progress(3), Some(3));
    assert_eq!(ring.progress(5), Some(5));
    // lower than the last seen: extends to 2^32 + 4, past the work
    assert_eq!(ring.progress(4), None);
    assert_eq!(ring.last_done, 5);
    // a fresh channel's semaphore is 0
    let mut fresh = Ring::default();
    assert_eq!(fresh.progress(0), Some(0));
    assert!(fresh.completed(0));
}

/// The self-test loop of `r620_scrub_ce=1` modelled on the ring: each memset takes the next payload and the next
/// block, its completion advances progress to exactly that payload, and the put index wraps (the loop outlasts the
/// GPFIFO).
#[test]
fn ring_self_test_loop_wraps_and_advances_by_one() {
    const {
        assert!(LOOP_MEMSETS > ce_utils::NUM_COPY_BLOCKS);
        assert!(ITEM_MAX_BYTES == 0xffff_ffff);
    }
    let mut ring = Ring::default();
    let mut wraps = 0;
    for i in 1..=u64::from(LOOP_MEMSETS) {
        let payload = ring.next_payload();
        assert_eq!(payload, i);
        let previous = ring.last_entry;
        let (put, slot) = ring.next_block();
        assert_eq!(slot, ce_utils::gp_entry_offset(previous));
        if put == 0 {
            wraps += 1;
        }
        ring.kicked(put);
        assert_eq!(ring.progress(payload as u32), Some(payload));
        assert!(ring.completed(payload));
    }
    assert_eq!(wraps, 1);
    assert_eq!(ring.last_entry, LOOP_MEMSETS % ce_utils::NUM_COPY_BLOCKS);
}

/// The self-test loop's limits (S11 review): a memset over 50 ms stops it at once, a loop over 5 s
/// stops it after the memset that crossed the limit, the boundaries themselves pass, and a slow
/// memset is the reason reported when both hold. The expected loop (5000 memsets of about 100 us)
/// stays far inside both, and the worst case the budget leaves is bounded: under 5 s of memsets
/// that each passed, plus the one that crossed it.
#[test]
fn self_test_loop_stops_on_a_slow_memset_or_its_budget() {
    const {
        assert!(LOOP_SLOW_MEMSET_NS < LOOP_BUDGET_NS);
        // a memset that completes before its wait runs out can still be too slow
        assert!(LOOP_SLOW_MEMSET_NS < WAIT_TIMEOUT_US * 1000);
    }
    assert_eq!(loop_stop(0, 0), None);
    assert_eq!(loop_stop(LOOP_BUDGET_NS, LOOP_SLOW_MEMSET_NS), None);
    assert_eq!(
        loop_stop(0, LOOP_SLOW_MEMSET_NS + 1),
        Some(LoopStop::SlowMemset)
    );
    assert_eq!(
        loop_stop(LOOP_BUDGET_NS + 1, 100_000),
        Some(LoopStop::Budget)
    );
    assert_eq!(loop_stop(u64::MAX, u64::MAX), Some(LoopStop::SlowMemset));
    // the expected loop: 5000 memsets of 100 us each never stop
    let mut elapsed = 0u64;
    for _ in 0..LOOP_MEMSETS {
        elapsed += 100_000;
        assert_eq!(loop_stop(elapsed, 100_000), None);
    }
    // memsets that each complete just under the slow limit (a doorbell noticed late): the budget
    // stops the loop after about a hundred of them, not after 5000
    let mut elapsed = 0u64;
    let mut stopped = None;
    for i in 1..=LOOP_MEMSETS {
        elapsed += LOOP_SLOW_MEMSET_NS;
        if let Some(stop) = loop_stop(elapsed, LOOP_SLOW_MEMSET_NS) {
            stopped = Some((i, stop));
            break;
        }
    }
    assert_eq!(
        stopped,
        Some((
            (LOOP_BUDGET_NS / LOOP_SLOW_MEMSET_NS) as u32 + 1,
            LoopStop::Budget
        ))
    );
}

/// The session end's wait for the pending memsets takes the first half of the teardown sweep's
/// budget (scrub plan S13(a)), so a copy engine that stopped leaves the sweep the other half; it
/// never passes the sweep's deadline and never overflows, wherever the clock stands.
#[test]
fn drain_takes_the_first_half_of_the_teardown_budget() {
    const BUDGET: u64 = 4_000_000_000;
    assert_eq!(drain_deadline(0, BUDGET), BUDGET / 2);
    assert_eq!(drain_deadline(1_000, 1_000 + BUDGET), 1_000 + BUDGET / 2);
    for start in [0, 1, 123_456_789, u64::MAX - BUDGET, u64::MAX - 1, u64::MAX] {
        let deadline = start.saturating_add(BUDGET);
        let drain = drain_deadline(start, deadline);
        assert!(start <= drain && drain <= deadline, "{start:#x}");
        // the sweep keeps at least half
        assert!(deadline - drain >= (deadline - start) / 2, "{start:#x}");
    }
    // a deadline already behind the start (a clock read late) leaves the wait nothing
    assert_eq!(drain_deadline(10, 5), 10);
}

/// The session end frees the scrubber's client when GSP-RM may hold it (`ceutilsDestruct_IMPL`,
/// ce_utils.c:487-488); only a confirmed free (status 0) means GSP-RM holds nothing any more. A
/// refusal or a transport error leaves the client to GSP-RM's unload.
#[test]
fn teardown_free_ends_the_build_only_when_confirmed() {
    let none = Build::default();
    assert!(!none.teardown_free());
    let client = Build {
        client: true,
        channel: false,
    };
    let both = Build {
        client: true,
        channel: true,
    };
    // a channel without a client cannot be freed by itself: GSP-RM never had a client for it
    let channel_only = Build {
        client: false,
        channel: true,
    };
    assert!(client.teardown_free() && both.teardown_free());
    assert!(!channel_only.teardown_free());
    for b in [client, both] {
        assert_eq!(b.teardown_freed(Ok(0)), Build::default());
        for answer in [Ok(0x57), Ok(0x40), Err(-110), Err(-5)] {
            assert_eq!(b.teardown_freed(answer), b, "{answer:?}");
        }
    }
}

/// The scrubber's whole build on the wire, pinned byte for byte as `ga10x_scrub` sent it before the shared
/// constructor (`ga10x_kchan`, managed plan S2 step A) existed, and as runs 039-041 had GSP-RM accept it on the RTX
/// 4090: client, device, subdevice, VA space, server PDEs, channel, copy object, schedule. Every byte of every message
/// (RPC function, length, header and parameters) is fixed here independently of the encoders, so a refactoring that
/// changes any of them, for any `r620_scrub_ce` value, fails this test. The server-PDE levels and the channel memory
/// are the fixed test inputs of [`params_of`].
#[test]
fn scrub_build_wire_is_pinned_byte_for_byte() {
    const PINNED: [(u32, usize, &str); 8] = [
        (
            103,
            152,
            concat!(
                "02f0e0c10000000002f0e0c1000000000000000078000000000000000000000002f0e0c1ffffffff0000000000000000",
                "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                "0000000000000000",
            ),
        ),
        (
            103,
            88,
            concat!(
                "02f0e0c102f0e0c11000f0ca80000000000000003800000000000000000000000000000002f0e0c10000000000000000",
                "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
            ),
        ),
        (
            103,
            36,
            "02f0e0c11000f0ca1100f0ca802000000000000004000000000000000000000000000000",
        ),
        (
            103,
            88,
            concat!(
                "02f0e0c11000f0ca5000babaf19000000000000038000000000000000000000000000000002000000000000000000000",
                "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
            ),
        ),
        (
            76,
            224,
            concat!(
                "02f0e0c15000baba0601f19000000000b800000000000000000000000000000000000000000000000000000000000000",
                "00002000000000000000000001000000ffffff1f010000000400000000000000000021ff050000002000000000000000",
                "010000002f000000001021ff0500000000100000000000000100000026000000002021ff050000000010000000000000",
                "010000001d000000003021ff050000000010000000000000010000001500000000000000000000000000000000000000",
                "0000000000000000000000000000000000000000000000000000000000000000",
            ),
        ),
        (
            103,
            408,
            concat!(
                "02f0e0c11000f0ca5100baba6fc50000000000007801000000000000000000005300baba000000000040062001000000",
                "001000002001a000000000005000baba000000005400baba000000000000000000000000000000000000000000000000",
                "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                "0000000000000000000000000000000000000000000000000b000000000000000000000000000000000020ff05000000",
                "00100000000000000200000001000000001020ff0500000000020000000000000200000001000000000020ff05000000",
                "000200000000000002000000010000000000452301000000003000000000000001000000000000001200f0ca1a010001",
                "000046230100000030000000000000000100000000000000000000000000000000000000000000000000000000000000",
                "921000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                "000000000000000000000000000000000000000000000000",
            ),
        ),
        (
            103,
            40,
            "02f0e0c15100baba5200babab5c7000000000000080000000000000000000000010000000b000000",
        ),
        (
            76,
            43,
            "02f0e0c15100baba03016fa000000000030000000000000000000000000000000000000000000000010000",
        ),
    ];
    assert_eq!(func::GSP_RM_ALLOC, 103);
    assert_eq!(func::GSP_RM_CONTROL, 76);
    let (sent, b, _) = build_over_fake_gsp(None, false);
    assert_eq!(sent.len(), PINNED.len());
    for (i, ((function, payload), (f, n, hex))) in sent.iter().zip(PINNED.iter()).enumerate() {
        assert_eq!((*function, payload.len()), (*f, *n), "message {i}");
        let bytes: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|k| u8::from_str_radix(&hex[k..k + 2], 16).unwrap())
            .collect();
        assert_eq!(payload, &bytes, "message {i}");
    }
    assert_eq!((b.client, b.channel), (true, true));
}
