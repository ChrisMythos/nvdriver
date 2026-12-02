use super::*;
use crate::gpu::gsp_rpc::{event, func, ContinuationSplitter, RM_CONTROL_HEADER_BYTES};
use crate::gpu::gsp_transport::{
    recv_rpc, recv_rpc_reassembled, send_rpc, send_rpc_fragmented, wait_for_rm_init_done,
    RingIndices, NV_ERR_RESET_REQUIRED,
};
use crate::rmapi::r620::MAX_FLAT_PARAMS;

const CTRL_CMD: u32 = 0x2080_0101;

fn control_payload(params: usize) -> Vec<u8> {
    let mut p = vec![0u8; RM_CONTROL_HEADER_BYTES + params];
    p[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    p[4..8].copy_from_slice(&0xc1d0_0002u32.to_le_bytes());
    p[8..12].copy_from_slice(&CTRL_CMD.to_le_bytes());
    p[0x10..0x14].copy_from_slice(&(params as u32).to_le_bytes());
    for (i, b) in p[RM_CONTROL_HEADER_BYTES..].iter_mut().enumerate() {
        *b = i as u8;
    }
    p
}

fn embedded_status(host: &Host, bytes: usize) -> u32 {
    assert!(bytes >= RM_CONTROL_HEADER_BYTES);
    rd32(host.reply_payload(bytes), 0x0c)
}

#[test]
fn control_roundtrip_echoes_params_and_balances_queues() {
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    let payload = control_payload(64);
    let (header, bytes) = host.rpc(func::GSP_RM_CONTROL, &payload, 4).unwrap();
    assert_eq!(
        (header.function, header.rpc_result),
        (func::GSP_RM_CONTROL, 0)
    );
    assert_eq!(bytes, payload.len());
    assert_eq!(
        host.reply_payload(bytes)[RM_CONTROL_HEADER_BYTES..],
        payload[RM_CONTROL_HEADER_BYTES..]
    );
    let requests = gsp.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].payload, payload);
    assert_eq!(requests[0].sequence, host.sequence);
    gsp.assert_balanced();
}

#[test]
fn alloc_and_free_roundtrip() {
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    let mut alloc = vec![0u8; 0x20 + 8];
    alloc[0..4].copy_from_slice(&1u32.to_le_bytes());
    let (h, bytes) = host.rpc(func::GSP_RM_ALLOC, &alloc, 4).unwrap();
    assert_eq!((h.rpc_result, bytes), (0, alloc.len()));
    assert_eq!(rd32(host.reply_payload(bytes), 0x10), 0);
    let (h, bytes) = host.rpc(func::FREE, &[0; 16], 4).unwrap();
    assert_eq!((h.rpc_result, bytes), (0, 0));
    gsp.assert_balanced();
}

#[test]
fn embedded_rm_status_codes_surface_unchanged() {
    for status in [0x1f, 0x56, 0x57, 0x51] {
        let gsp = FakeGsp::new();
        let mut host = Host::new(&gsp);
        gsp.script(Fault::EmbeddedStatus(status));
        let payload = control_payload(8);
        let (h, bytes) = host.rpc(func::GSP_RM_CONTROL, &payload, 4).unwrap();
        assert_eq!(h.rpc_result, 0);
        assert_eq!(embedded_status(&host, bytes), status);
        gsp.assert_balanced();
    }
}

#[test]
fn rpc_result_codes_are_returned_in_the_header() {
    for status in [0x1f, 0x56, 0x57, 0x51] {
        let gsp = FakeGsp::new();
        let mut host = Host::new(&gsp);
        gsp.script(Fault::RpcResult(status));
        let (h, _) = host.rpc(func::SET_PAGE_DIRECTORY, &[0; 48], 4).unwrap();
        assert_eq!(h.rpc_result, status);
        gsp.assert_balanced();
    }
}

#[test]
fn silent_gsp_times_out_with_bounded_polls() {
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    gsp.script(Fault::Silent);
    let mut polls = 0;
    let result = host.rpc_with(func::GSP_RM_CONTROL, &control_payload(8), || {
        polls += 1;
        polls <= 50
    });
    assert_eq!(result.unwrap_err(), NV_ERR_TIMEOUT);
    assert_eq!(polls, 51);
    let (head, tail, msg_head, msg_tail) = gsp.cursors();
    assert_eq!((head, tail, msg_head, msg_tail), (1, 1, 0, 0));
}

#[test]
fn an_unanswered_rpc_counts_as_reached_and_a_refused_one_as_answered() {
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    gsp.script(Fault::Silent);
    let payload = [0u8; 48];
    assert_eq!(
        host.rpc_reached(func::SET_PAGE_DIRECTORY, &payload, 5)
            .unwrap_err(),
        (NV_ERR_TIMEOUT, true)
    );
    gsp.script(Fault::RpcResult(0x56));
    let (h, _) = host
        .rpc_reached(func::SET_PAGE_DIRECTORY, &payload, 5)
        .unwrap();
    assert_eq!(h.rpc_result, 0x56);
}

#[test]
fn an_rpc_that_never_went_out_counts_as_not_reached() {
    let gsp = FakeGsp::new();
    // too small for the element: refused before anything is published
    let mut host = Host::with_frame(&gsp, 64);
    assert_eq!(
        host.rpc_reached(func::SET_PAGE_DIRECTORY, &[0u8; 48], 5)
            .unwrap_err(),
        (NvStatus::INVALID_ARGUMENT, false)
    );
    assert!(gsp.requests().is_empty());
}

#[test]
fn late_reply_after_timeout_is_skipped_by_the_next_rpc() {
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    gsp.script(Fault::Late);
    assert_eq!(
        host.rpc(func::GSP_RM_CONTROL, &control_payload(8), 3)
            .unwrap_err(),
        NV_ERR_TIMEOUT
    );
    gsp.deliver_late();
    let stale_sequence = host.sequence;
    let (h, bytes) = host
        .rpc(func::GSP_RM_CONTROL, &control_payload(8), 3)
        .unwrap();
    assert_eq!(h.sequence, stale_sequence + 1);
    assert_eq!(embedded_status(&host, bytes), 0);
    // The stale reply went to the event dispatcher, not to the new caller.
    assert_eq!(host.events, [func::GSP_RM_CONTROL]);
    gsp.assert_balanced();
}

#[test]
fn reply_with_wrong_sequence_or_function_is_not_accepted() {
    for fault in [Fault::BadSequence(0x40), Fault::WrongFunction(func::FREE)] {
        let gsp = FakeGsp::new();
        let mut host = Host::new(&gsp);
        gsp.script(fault.clone());
        let r = host.rpc(func::GSP_RM_CONTROL, &control_payload(8), 5);
        assert_eq!(r.unwrap_err(), NV_ERR_TIMEOUT, "{fault:?}");
        assert_eq!(host.events.len(), 1);
        gsp.assert_balanced();
    }
}

#[test]
fn corrupt_magic_blocks_further_rpcs_until_the_queues_are_relinked() {
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    gsp.script(Fault::BadMagic);
    assert_eq!(
        host.rpc(func::GSP_RM_CONTROL, &control_payload(8), 3)
            .unwrap_err(),
        NvStatus::INVALID_ARGUMENT
    );
    assert!(host.queues.status_broken());
    // The bad element's length is unknown, so it is never consumed and no reply behind it can
    // be read: later RPCs fail before anything is published, until a new session links again.
    assert_eq!(
        host.rpc(func::GSP_RM_CONTROL, &control_payload(8), 3)
            .unwrap_err(),
        NV_ERR_RESET_REQUIRED
    );
    assert_eq!(gsp.requests().len(), 1);
    assert_eq!(gsp.cursors(), (1, 1, 1, 0));
    assert!(host.events.is_empty());
}

#[test]
fn truncated_reply_times_out_without_consuming() {
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    gsp.script(Fault::Truncated);
    assert_eq!(
        host.rpc(func::GSP_RM_CONTROL, &control_payload(8), 5)
            .unwrap_err(),
        NV_ERR_TIMEOUT
    );
    let (_, _, msg_head, msg_tail) = gsp.cursors();
    assert_eq!((msg_head, msg_tail), (1, 0));
}

#[test]
fn largest_encodable_reply_fits_the_128k_frame() {
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    // RPC_MAX_LENGTH (0xffd0) bounds the RPC, tighter than the 16-page element limit.
    let max = 0xffd0 - RPC_HEADER_BYTES;
    gsp.script(Fault::Payload(max));
    let (_, bytes) = host
        .rpc(func::GSP_RM_CONTROL, &control_payload(8), 4)
        .unwrap();
    assert_eq!(bytes, max);
    assert!(host
        .reply_payload(bytes)
        .iter()
        .skip(0x10)
        .all(|&b| b == 0xa5));
    gsp.assert_balanced();
}

#[test]
fn reply_bigger_than_the_link_limit_or_the_frame_is_an_error() {
    // Larger than the 16-page element limit: rejected as invalid.
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    gsp.script(Fault::Payload(128 * 1024 - 64));
    assert_eq!(
        host.rpc(func::GSP_RM_CONTROL, &control_payload(8), 4)
            .unwrap_err(),
        NvStatus::INVALID_ARGUMENT
    );
    // Its length cannot be trusted: the queue stays blocked.
    assert!(host.queues.status_broken());
    // One byte over RPC_MAX_LENGTH, still within 16 pages: the element's length is valid, so
    // the malformed message is consumed and the next RPC gets its own reply.
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    gsp.script(Fault::Payload(0xffd0 - RPC_HEADER_BYTES + 1));
    assert_eq!(
        host.rpc(func::GSP_RM_CONTROL, &control_payload(8), 4)
            .unwrap_err(),
        NvStatus::INVALID_ARGUMENT
    );
    assert!(!host.queues.status_broken());
    let (_, bytes) = host
        .rpc(func::GSP_RM_CONTROL, &control_payload(8), 4)
        .unwrap();
    assert_eq!(bytes, control_payload(8).len());
    assert!(host.events.is_empty());
    gsp.assert_balanced();
    // Valid element, caller frame too small.
    let gsp = FakeGsp::new();
    let mut host = Host::with_frame(&gsp, 16 * 1024);
    gsp.script(Fault::Payload(40 * 1024));
    assert_eq!(
        host.rpc(func::GSP_RM_CONTROL, &control_payload(8), 4)
            .unwrap_err(),
        NvStatus::INSUFFICIENT_RESOURCES
    );
    assert!(!host.queues.status_broken());
}

#[test]
fn largest_forwarded_control_roundtrips_and_a_larger_one_is_refused_unsent() {
    // The R620 forwarder sends a control flat, in one element, up to `MAX_FLAT_PARAMS` of
    // parameters (`rmapi::r620::control_route`); the request and the echoed reply then fill
    // RPC_MAX_LENGTH exactly.
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    let payload = control_payload(MAX_FLAT_PARAMS);
    assert_eq!(RPC_HEADER_BYTES + payload.len(), 0xffd0);
    let (header, bytes) = host.rpc(func::GSP_RM_CONTROL, &payload, 4).unwrap();
    assert_eq!((header.rpc_result, bytes), (0, payload.len()));
    assert_eq!(
        host.reply_payload(bytes)[RM_CONTROL_HEADER_BYTES..],
        payload[RM_CONTROL_HEADER_BYTES..]
    );
    assert_eq!(gsp.requests()[0].payload, payload);
    assert_eq!(gsp.requests()[0].pages, 16);
    gsp.assert_balanced();

    // One byte more, or the 79,936-byte NVML power/thermal block (which needs continuation
    // records, not sent yet): refused before anything reaches the queue.
    for params in [MAX_FLAT_PARAMS + 1, 79_936] {
        let gsp = FakeGsp::new();
        let mut host = Host::new(&gsp);
        assert_eq!(
            host.rpc(func::GSP_RM_CONTROL, &control_payload(params), 4)
                .unwrap_err(),
            NvStatus::INVALID_ARGUMENT,
            "{params}"
        );
        assert_eq!(gsp.cursors(), (0, 0, 0, 0), "{params}");
        assert!(!host.queues.status_broken());
    }
}

#[test]
fn continuation_reply_returns_primary_and_leaves_the_record_queued() {
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    gsp.script(Fault::Continuation(RM_CONTROL_HEADER_BYTES + 8));
    let (_, bytes) = host
        .rpc(func::GSP_RM_CONTROL, &control_payload(64), 4)
        .unwrap();
    // The R620 forward path does not reassemble: the caller sees only the primary.
    assert_eq!(bytes, RM_CONTROL_HEADER_BYTES + 8);
    assert_eq!(gsp.cursors().2, gsp.cursors().3 + 1);
    host.rpc(func::GSP_RM_CONTROL, &control_payload(8), 4)
        .unwrap();
    assert_eq!(host.events, [func::CONTINUATION_RECORD]);
    gsp.assert_balanced();
}

#[test]
fn flipped_reply_payload_bit_is_not_detected_on_r620() {
    // [seen gsp_rpc.rs unpack_message_620] the R620 element has no checksum.
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    gsp.script(Fault::FlipPayloadBit);
    let (_, bytes) = host
        .rpc(func::GSP_RM_CONTROL, &control_payload(16), 4)
        .unwrap();
    let sent = control_payload(16);
    assert_ne!(host.reply_payload(bytes)[bytes - 1], sent[bytes - 1]);
}

#[test]
fn queues_wrap_around_with_multi_page_elements() {
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    for i in 0..300u32 {
        let params = [8usize, 5000, 9000][(i % 3) as usize];
        let payload = control_payload(params);
        let (_, bytes) = host.rpc(func::GSP_RM_CONTROL, &payload, 4).unwrap();
        assert_eq!(bytes, payload.len());
        assert_eq!(
            host.reply_payload(bytes)[RM_CONTROL_HEADER_BYTES..],
            payload[RM_CONTROL_HEADER_BYTES..]
        );
    }
    let (head, _, msg_head, _) = gsp.cursors();
    assert!(head > 2 * TX_SLOTS && msg_head > 2 * RX_SLOTS);
    assert!(host.events.is_empty());
    gsp.assert_balanced();
}

#[test]
fn oversized_request_is_rejected_before_anything_is_sent() {
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    let err = host
        .rpc(func::GSP_RM_CONTROL, &vec![0u8; 70_000], 4)
        .unwrap_err();
    assert_eq!(err, NvStatus::INVALID_ARGUMENT);
    assert_eq!(gsp.cursors(), (0, 0, 0, 0));
}

#[test]
fn dma_write_failure_at_every_point_sends_nothing_and_recovers() {
    let payload = control_payload(5000);
    for point in 0..2 {
        let gsp = FakeGsp::new();
        let mut host = Host::new(&gsp);
        gsp.fail_dma_write_after(point);
        assert_eq!(
            host.rpc(func::GSP_RM_CONTROL, &payload, 4).unwrap_err(),
            NvStatus(0xffff)
        );
        assert_eq!(
            gsp.cursors(),
            (0, 0, 0, 0),
            "doorbell rang after failed write {point}"
        );
        host.rpc(func::GSP_RM_CONTROL, &payload, 4).unwrap();
        gsp.assert_balanced();
    }
}

#[test]
fn dma_read_failure_at_every_point_is_an_error_not_a_panic() {
    let payload = control_payload(5000);
    let reads = {
        let gsp = FakeGsp::new();
        let mut host = Host::new(&gsp);
        let before = gsp.0.borrow().reads;
        host.rpc(func::GSP_RM_CONTROL, &payload, 4).unwrap();
        gsp.0.borrow().reads - before
    };
    assert!(reads >= 3);
    for point in 0..reads {
        let gsp = FakeGsp::new();
        let mut host = Host::new(&gsp);
        gsp.fail_dma_read_after(point);
        assert_eq!(
            host.rpc(func::GSP_RM_CONTROL, &payload, 4).unwrap_err(),
            NvStatus(0xffff),
            "read {point}"
        );
        // Nothing was acknowledged, so the reply is still found by the next call.
        host.rpc(func::GSP_RM_CONTROL, &payload, 4).unwrap();
        assert!(gsp.violations().is_empty());
    }
}

#[test]
fn doorbell_and_ack_register_failures_do_not_advance_driver_cursors() {
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    gsp.fail_register_write(NV_PGSP_QUEUE_HEAD_0);
    assert_eq!(
        host.rpc(func::GSP_RM_CONTROL, &control_payload(8), 4)
            .unwrap_err(),
        NvStatus(0xffff)
    );
    assert!(gsp.requests().is_empty());
    gsp.0.borrow_mut().fail_reg_write = None;
    host.rpc(func::GSP_RM_CONTROL, &control_payload(8), 4)
        .unwrap();
    assert_eq!(gsp.requests().len(), 1);

    gsp.fail_register_write(NV_PGSP_MSGQ_TAIL_0);
    assert_eq!(
        host.rpc(func::GSP_RM_CONTROL, &control_payload(8), 4)
            .unwrap_err(),
        NvStatus(0xffff)
    );
    gsp.0.borrow_mut().fail_reg_write = None;
    // The unacknowledged page is marked seen, so it is skipped, not replayed: it never reaches
    // the dispatcher as a stale reply.
    host.rpc(func::GSP_RM_CONTROL, &control_payload(8), 4)
        .unwrap();
    assert!(host.events.is_empty());
    gsp.assert_balanced();
}

#[test]
fn link_waits_for_the_firmware_header_and_times_out_without_it() {
    let gsp = FakeGsp::new();
    gsp.withhold_status_header();
    let mut polls = 0;
    // The model publishes the header on first read; withheld means all zeroes.
    let err = gsp
        .link(|| {
            polls += 1;
            polls < 5
        })
        .err();
    assert_eq!(err, Some(NV_ERR_TIMEOUT));
    assert_eq!(polls, 5);
    assert!(FakeGsp::new().link(|| false).is_ok());
}

#[test]
fn gsp_init_handshake_drains_boot_events_and_reports_status() {
    let system = [0x42u8; 16];
    let run = |gsp: &FakeGsp, budget: u32| {
        let mut queues = gsp.link(|| false).unwrap();
        let (mut regs, mut dma) = (gsp.regs(), gsp.dma());
        let mut frame = vec![0u8; FRAME_BYTES];
        let mut left = budget;
        let mut unhandled = Vec::new();
        let r = queues.init_rpc(
            &mut regs,
            &mut dma,
            &mut frame,
            &system,
            0x77,
            || {
                left = left.saturating_sub(1);
                left > 0
            },
            |kind, id| unhandled.push((kind, id)),
            |_, _| panic!("no hs binary"),
        );
        (r, unhandled)
    };
    let gsp = FakeGsp::new();
    gsp.set_gmc_init_payload(&[7; 32]);
    gsp.push_event(event::UCODE_LIBOS_PRINT, &[0; 8]);
    let (r, unhandled) = run(&gsp, 10);
    assert_eq!(r, Ok(32));
    assert!(unhandled.is_empty());
    assert_eq!(gsp.requests()[0].payload, system);
    gsp.assert_balanced();

    let gsp = FakeGsp::new();
    gsp.script(Fault::Silent);
    assert_eq!(run(&gsp, 10).0, Err(NV_ERR_TIMEOUT));

    let gsp = FakeGsp::new();
    gsp.script(Fault::RpcResult(0x56));
    assert_eq!(run(&gsp, 10).0, Err(NvStatus(0x56)));

    // An unexpected RM event before the reply is reported and fails.
    let gsp = FakeGsp::new();
    gsp.push_event(event::POST_EVENT, &[0; 8]);
    let (r, unhandled) = run(&gsp, 10);
    assert_eq!(r, Err(NvStatus::NOT_SUPPORTED));
    assert_eq!(unhandled.len(), 1);
}

fn legacy_rpc(function: u32, seq: u32, payload: &[u8]) -> RpcHeader {
    RpcHeader {
        rpc_result: 0,
        rpc_result_private: 0,
        ..RpcHeader::request(function, payload.len() as u32, seq, 0)
    }
}

#[test]
fn legacy_ring_send_recv_wraps_and_validates_checksum_and_sequence() {
    const PAGES: u32 = 8;
    let mut gsp = LegacyGsp::new(PAGES);
    let mut idx = RingIndices::new(PAGES);
    let mut cmdq = vec![0u8; PAGES as usize * MSG_PAGE_BYTES];
    let mut msgq = vec![0u8; PAGES as usize * MSG_PAGE_BYTES];
    let mut scratch = vec![0u8; 4 * MSG_PAGE_BYTES];
    for i in 0..40u32 {
        let payload = vec![i as u8; [16usize, 5000][(i % 2) as usize]];
        let seq = send_rpc(
            &mut gsp,
            &mut idx,
            0,
            &mut cmdq,
            &mut scratch,
            func::GSP_RM_CONTROL,
            &payload,
            0,
        )
        .unwrap();
        gsp.process(&cmdq);
        gsp.cmd_tail = gsp.cmd_head;
        gsp.reply(
            &mut msgq,
            seq,
            &legacy_rpc(func::GSP_RM_CONTROL, seq, &payload),
            &payload,
        );
        let (rseq, rpc, len) = recv_rpc(&mut gsp, &mut idx, 0, &mut msgq, &mut scratch)
            .unwrap()
            .unwrap();
        assert_eq!((rseq, rpc.sequence, len), (seq, seq, payload.len()));
        assert!(recv_rpc(&mut gsp, &mut idx, 0, &mut msgq, &mut scratch)
            .unwrap()
            .is_none());
    }
    assert!(gsp.violations.is_empty(), "{:?}", gsp.violations);
    assert_eq!(gsp.requests.len(), 40);
    assert_eq!(gsp.msg_tail, gsp.msg_head);
}

#[test]
fn legacy_ring_bad_checksum_is_rejected_without_consuming() {
    const PAGES: u32 = 4;
    let mut gsp = LegacyGsp::new(PAGES);
    let mut idx = RingIndices::new(PAGES);
    let mut msgq = vec![0u8; PAGES as usize * MSG_PAGE_BYTES];
    let mut scratch = vec![0u8; 2 * MSG_PAGE_BYTES];
    let mut frame = vec![0u8; MSG_PAGE_BYTES];
    let rpc = legacy_rpc(func::GSP_RM_CONTROL, 0, &[1; 16]);
    let (total, _) = pack_message(&mut frame, 0, &rpc, &[1; 16]).unwrap();
    frame[0x34] ^= 0x10;
    gsp.write_raw(&mut msgq, &frame[..total]);
    assert_eq!(
        recv_rpc(&mut gsp, &mut idx, 0, &mut msgq, &mut scratch).unwrap_err(),
        NvStatus(0x2f)
    );
    assert_eq!(gsp.msg_tail, 0);
}

#[test]
fn legacy_ring_full_returns_insufficient_resources() {
    const PAGES: u32 = 4;
    let mut gsp = LegacyGsp::new(PAGES);
    let mut idx = RingIndices::new(PAGES);
    let mut cmdq = vec![0u8; PAGES as usize * MSG_PAGE_BYTES];
    let mut scratch = vec![0u8; 4 * MSG_PAGE_BYTES];
    for _ in 0..3 {
        send_rpc(
            &mut gsp,
            &mut idx,
            0,
            &mut cmdq,
            &mut scratch,
            func::NOP,
            &[0; 8],
            0,
        )
        .unwrap();
    }
    assert_eq!(
        send_rpc(
            &mut gsp,
            &mut idx,
            0,
            &mut cmdq,
            &mut scratch,
            func::NOP,
            &[0; 8],
            0
        )
        .unwrap_err(),
        NvStatus(0x1a)
    );
    assert_eq!(idx.next_seq, 3);
}

#[test]
fn legacy_fragmented_send_and_reassembled_reply_with_faults() {
    const PAGES: u32 = 16;
    let mut gsp = LegacyGsp::new(PAGES);
    let mut idx = RingIndices::new(PAGES);
    let mut cmdq = vec![0u8; PAGES as usize * MSG_PAGE_BYTES];
    let mut msgq = vec![0u8; PAGES as usize * MSG_PAGE_BYTES];
    let mut scratch = vec![0u8; 4 * MSG_PAGE_BYTES];
    let payload: Vec<u8> = (0..9000u32).map(|i| i as u8).collect();
    let max_rpc = RPC_HEADER_BYTES + 3000;
    let (start, packets) = send_rpc_fragmented(
        &mut gsp,
        &mut idx,
        0,
        &mut cmdq,
        &mut scratch,
        func::GSP_RM_CONTROL,
        &payload,
        0,
        max_rpc,
    )
    .unwrap();
    assert_eq!((start, packets), (0, 3));
    gsp.cmd_head = idx.tx_head;
    gsp.process(&cmdq);
    assert!(gsp.violations.is_empty(), "{:?}", gsp.violations);
    let seen: Vec<u32> = gsp.requests.iter().map(|r| r.function).collect();
    assert_eq!(
        seen,
        [
            func::GSP_RM_CONTROL,
            func::CONTINUATION_RECORD,
            func::CONTINUATION_RECORD
        ]
    );

    // Reply split into primary + continuation records, reassembled by the driver.
    let mut gsp = LegacyGsp::new(PAGES);
    let mut idx = RingIndices::new(PAGES);
    let mut splitter =
        ContinuationSplitter::new(func::GSP_RM_CONTROL, &payload, 100, 0, max_rpc).unwrap();
    let mut seq = 100;
    let mut reply_pages = Vec::new();
    while let Some((hdr, chunk)) = splitter.next_chunk() {
        let hdr = RpcHeader {
            rpc_result: 0,
            rpc_result_private: 0,
            ..hdr
        };
        reply_pages.push((seq, hdr, chunk.to_vec()));
        seq += 1;
    }
    for (s, hdr, chunk) in &reply_pages {
        gsp.reply(&mut msgq, *s, hdr, chunk);
    }
    let mut out = vec![0u8; payload.len()];
    let (status, got) = recv_rpc_reassembled(
        &mut gsp,
        &mut idx,
        0,
        &mut msgq,
        &mut scratch,
        func::GSP_RM_CONTROL,
        100,
        &mut out,
    )
    .unwrap();
    assert_eq!((status, got), (NvStatus(0), payload.len()));
    assert_eq!(out, payload);

    // Skipped continuation sequence: rejected as 0x25.
    let mut gsp = LegacyGsp::new(PAGES);
    let mut idx = RingIndices::new(PAGES);
    for (i, (s, hdr, chunk)) in reply_pages.iter().enumerate() {
        let s = if i == 1 { *s + 5 } else { *s };
        let hdr = RpcHeader {
            sequence: s,
            ..*hdr
        };
        gsp.reply(&mut msgq, s, &hdr, chunk);
    }
    assert_eq!(
        recv_rpc_reassembled(
            &mut gsp,
            &mut idx,
            0,
            &mut msgq,
            &mut scratch,
            func::GSP_RM_CONTROL,
            100,
            &mut out
        )
        .unwrap_err(),
        NvStatus(0x25)
    );

    // Reply cut short after the primary: timeout.
    let mut gsp = LegacyGsp::new(PAGES);
    let mut idx = RingIndices::new(PAGES);
    gsp.reply(&mut msgq, 100, &reply_pages[0].1, &reply_pages[0].2);
    assert_eq!(
        recv_rpc_reassembled(
            &mut gsp,
            &mut idx,
            0,
            &mut msgq,
            &mut scratch,
            func::GSP_RM_CONTROL,
            100,
            &mut out
        )
        .unwrap_err(),
        NV_ERR_TIMEOUT
    );
}

#[test]
fn legacy_init_done_wait_times_out_and_reports_failure() {
    const PAGES: u32 = 4;
    let mut msgq = vec![0u8; PAGES as usize * MSG_PAGE_BYTES];
    let mut scratch = vec![0u8; 2 * MSG_PAGE_BYTES];

    let mut gsp = LegacyGsp::new(PAGES);
    let mut idx = RingIndices::new(PAGES);
    assert_eq!(
        wait_for_rm_init_done(&mut gsp, &mut idx, 0, &mut msgq, &mut scratch, 8).unwrap_err(),
        NV_ERR_TIMEOUT
    );

    let mut gsp = LegacyGsp::new(PAGES);
    let mut idx = RingIndices::new(PAGES);
    let hdr = legacy_rpc(event::GSP_INIT_DONE, 0, &[0; 8]);
    gsp.reply(&mut msgq, 0, &hdr, &[0; 8]);
    wait_for_rm_init_done(&mut gsp, &mut idx, 0, &mut msgq, &mut scratch, 8).unwrap();

    let mut gsp = LegacyGsp::new(PAGES);
    let mut idx = RingIndices::new(PAGES);
    let hdr = RpcHeader {
        rpc_result: 0x57,
        ..legacy_rpc(event::GSP_INIT_DONE, 0, &[0; 8])
    };
    gsp.reply(&mut msgq, 0, &hdr, &[0; 8]);
    assert_eq!(
        wait_for_rm_init_done(&mut gsp, &mut idx, 0, &mut msgq, &mut scratch, 8).unwrap_err(),
        NvStatus(0x57)
    );
}
