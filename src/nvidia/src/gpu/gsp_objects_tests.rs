use super::*;
extern crate std;

fn rd(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn rd64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn put(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[test]
fn tsg_alloc_620_carries_the_tsg_id_cpu_rm_chose() {
    // the 580-sized copy-in: hObjectError, hObjectEccError, hVASpace, engineType, vGPU flag
    let mut request = [0u8; 20];
    put(&mut request, 0, 0x5c00_0011);
    put(&mut request, 8, 0x5c00_0007);
    put(&mut request, 12, 1);
    let mut out = [0xaau8; TSG_ALLOC_PARAMS_620];
    encode_tsg_alloc_620(&mut out, &request, 3).unwrap();
    assert_eq!(rd(&out, 0), 0x5c00_0011);
    assert_eq!(rd(&out, 8), 0x5c00_0007);
    assert_eq!(rd(&out, TSG_ENGINE_TYPE_OFFSET), 1);
    assert_eq!(rd(&out, 20), 0);
    assert_eq!(rd(&out, 24), 0);
    assert_eq!(rd(&out, TSG_INTERNAL_FLAGS_OFFSET), 3 | 1 << 16);
    // a 620-sized request: the client's internalFlags never reach GSP-RM
    let mut request = [0u8; 32];
    put(&mut request, 12, 0xb);
    put(&mut request, 28, 0xffff_ffff);
    encode_tsg_alloc_620(&mut out, &request, 0x20).unwrap();
    assert_eq!(rd(&out, 28), 0x20 | 1 << 16);
    assert_eq!(tsg_engine_type(&request), 0xb);
    // TSG id 0 is GSP-RM's
    assert!(encode_tsg_alloc_620(&mut out, &request, 0).is_err());
    assert!(encode_tsg_alloc_620(&mut out, &request, 0x1_0000).is_err());
    assert!(encode_tsg_alloc_620(&mut out[..31], &request, 1).is_err());
    assert_eq!(first_free_id(|id| id < 4, GSP_RESERVED_TSGS, 8), Some(4));
    assert_eq!(first_free_id(|_| true, GSP_RESERVED_TSGS, 8), None);
    // Kernel channels allocate TSG ids downward so they stay disjoint from GSP-RM client TSGs (1, 2, ...).
    assert_eq!(
        last_free_id(|id| id == 1 || id >= 511, GSP_RESERVED_TSGS, 512),
        Some(510)
    );
    assert_eq!(last_free_id(|id| id >= 2, GSP_RESERVED_TSGS, 512), Some(1));
    assert_eq!(last_free_id(|_| true, GSP_RESERVED_TSGS, 512), None);
}

/// The kernel side's own channels share [GSP_RESERVED_CHANNELS, KERNEL_CHID_LIMIT) through one ChID bitmap, as the
/// layer's `Objects::chids` keeps it: the golden context marks its ChID when it takes it and clears it only once
/// GSP-RM confirmed the golden client's free, so the VRAM scrubber (or a later golden attempt) never gets a ChID that
/// a live or held golden channel has.
#[test]
fn kernel_chids_skip_a_live_or_held_golden_channel() {
    use core::cell::Cell;
    let chids = Cell::new(0u64);
    let used = |id: u32| chids.get() >> id & 1 != 0;
    let set = |id: u32, on: bool| {
        let bit = 1u64 << id;
        chids.set(if on {
            chids.get() | bit
        } else {
            chids.get() & !bit
        });
    };
    // ChID 0 is GSP-RM's: the first kernel channel gets 1
    let golden = kernel_chid(used).unwrap();
    assert_eq!(golden, GSP_RESERVED_CHANNELS);
    set(golden, true);
    // the scrubber, built while the golden channel lives, gets the next one
    let scrub = kernel_chid(used).unwrap();
    assert_eq!(scrub, golden + 1);
    set(scrub, true);
    // the golden client's free failed (golden_held): its ChID stays marked and is never handed out
    for _ in 0..3 {
        let next = kernel_chid(used).unwrap();
        assert!(next != golden && next != scrub);
    }
    // GSP-RM confirmed the held client's free: the ChID is free again
    set(golden, false);
    assert_eq!(kernel_chid(used), Some(golden));
    // never ChID 0, never a client's range
    for mask in [0u64, !0, 0xfe, 0x7e, 0x3e] {
        chids.set(mask);
        match kernel_chid(used) {
            Some(id) => {
                assert!((GSP_RESERVED_CHANNELS..KERNEL_CHID_LIMIT).contains(&id));
                assert!(!used(id));
                assert!((GSP_RESERVED_CHANNELS..id).all(used));
            }
            None => assert!((GSP_RESERVED_CHANNELS..KERNEL_CHID_LIMIT).all(used)),
        }
    }
    // all kernel ChIDs taken: none, even with the client range free
    chids.set(0xff);
    assert_eq!(kernel_chid(used), None);
}

#[test]
fn context_share_veids_follow_kctxshare_init_common() {
    let max = MAX_SUBCONTEXTS;
    assert_eq!(choose_subctx(0, max, SUBCTX_SYNC, 0), Ok((0, 0)));
    assert_eq!(choose_subctx(1, max, SUBCTX_SYNC, 0), Err(NvStatus(0x51)));
    // ASYNC: the highest free VEID, 0 only after 1..63
    assert_eq!(choose_subctx(0, max, SUBCTX_ASYNC, 0), Ok((63, 63)));
    assert_eq!(choose_subctx(1 << 63, max, SUBCTX_ASYNC, 0), Ok((62, 62)));
    assert_eq!(choose_subctx(!1, max, SUBCTX_ASYNC, 0), Ok((0, 0)));
    // ASYNC_PREFER_LOWER: the lowest above 0, with the success bit (every VEID is "lower" on Ada)
    assert_eq!(
        choose_subctx(0, max, SUBCTX_ASYNC_PREFER_LOWER, 0),
        Ok((1, 1 | 1 << 31))
    );
    assert_eq!(
        choose_subctx(!1, max, SUBCTX_ASYNC_PREFER_LOWER, 0),
        Ok((0, 1 << 31))
    );
    // SPECIFIED: the one asked for, if free and in range
    assert_eq!(choose_subctx(0, max, SUBCTX_SPECIFIED, 7), Ok((7, 7)));
    assert_eq!(
        choose_subctx(1 << 7, max, SUBCTX_SPECIFIED, 7),
        Err(NvStatus(0x51))
    );
    assert_eq!(
        choose_subctx(0, max, SUBCTX_SPECIFIED, 64),
        Err(NvStatus(0x51))
    );
    assert_eq!(choose_subctx(!0, max, SUBCTX_ASYNC, 0), Err(NvStatus(0x51)));
    assert_eq!(choose_subctx(0, max, 4, 0), Err(NvStatus::INVALID_ARGUMENT));
    // a smaller GR manager limit is honoured
    assert_eq!(choose_subctx(0, 16, SUBCTX_ASYNC, 0), Ok((15, 15)));

    let mut request = [0u8; 12];
    put(&mut request, 0, 0x5c00_0007);
    put(&mut request, CTXSHARE_FLAGS_OFFSET, SUBCTX_ASYNC);
    let mut out = [0xffu8; CTXSHARE_ALLOC_PARAMS_620];
    encode_ctxshare_alloc_620(&mut out, &request, 63).unwrap();
    assert_eq!(rd(&out, 0), 0x5c00_0007);
    assert_eq!(rd(&out, 4), SUBCTX_ASYNC);
    assert_eq!(rd(&out, 8), 63);
    assert_eq!(rd(&out, 12), 0);
}

fn mem(base: u64, size: u64, aperture: u32, cache: u32) -> MemDescParams {
    MemDescParams {
        base,
        size,
        address_space: aperture,
        cache_attrib: cache,
    }
}

#[test]
fn channel_alloc_620_offsets_follow_the_compiled_header() {
    use channel_620 as c;
    let mut request = [0u8; 368];
    put(&mut request, c::H_OBJECT_ERROR, 0x5c00_0018);
    put(&mut request, c::H_OBJECT_BUFFER, 0x1111);
    put64(&mut request, c::GPFIFO_OFFSET, 0x2_0020_0000);
    put(&mut request, c::GPFIFO_ENTRIES, 0x400);
    // runqueue 1, USERD_INDEX_FIXED and a stale page value from the client
    put(
        &mut request,
        c::FLAGS,
        1 << 4 | 1 << 11 | 0x1ff << 12 | 1 << 6,
    );
    put(&mut request, c::H_CONTEXT_SHARE, 0x5c00_0013);
    put(&mut request, c::H_VA_SPACE, 0);
    put(&mut request, c::H_HANDLE_VA_SPACE, 0x7777);
    put(&mut request, c::H_USERD_MEMORY, 0x5c00_0014);
    put(&mut request, 68, 0xdead); // padding before userdOffset[]
    put64(&mut request, c::USERD_OFFSET, 0x2000);
    put(&mut request, c::ENGINE_TYPE, 1);
    put(&mut request, c::CID, 0x9999);
    put(&mut request, c::SUBDEVICE_ID, 1);
    put(&mut request, c::H_OBJECT_ECC_ERROR, 0);
    put(&mut request, c::H_PHYS_CHANNEL_GROUP, 0x4444);
    put(&mut request, c::INTERNAL_FLAGS, 0xffff_ffff);
    assert_eq!(channel_runqueue(&request), 1);
    let inputs = ChannelInputs {
        chid: 13,
        instance: mem(0x5_e000_0000, 0x1000, 2, 1),
        ramfc: mem(0x5_e000_0000, 0x200, 2, 1),
        userd: mem(0x5_d000_2000, 0x200, 2, 1),
        mthdbuf: mem(0xfe00_0000, 0x6000, 1, 0),
        error_notifier: Some(mem(0xfd00_0000, 0x1000, 1, 0)),
        error_notifier_ctxdma: false,
        ecc_error_notifier: None,
        privilege: PRIVILEGE_ADMIN,
        process_id: 4242,
        internal_tsg: None,
    };
    let mut out = [0xaau8; c::SIZE];
    encode_channel_alloc_620(&mut out, &request, &inputs).unwrap();
    assert_eq!(rd(&out, c::H_OBJECT_ERROR), 0x5c00_0018);
    assert_eq!(
        rd(&out, c::H_OBJECT_BUFFER),
        0,
        "hObjectBuffer is not forwarded"
    );
    assert_eq!(rd64(&out, c::GPFIFO_OFFSET), 0x2_0020_0000);
    assert_eq!(rd(&out, c::GPFIFO_ENTRIES), 0x400);
    assert_eq!(rd(&out, c::H_CONTEXT_SHARE), 0x5c00_0013);
    assert_eq!(
        rd(&out, c::H_HANDLE_VA_SPACE),
        0,
        "hHandleVASpace is not forwarded"
    );
    assert_eq!(rd(&out, c::H_USERD_MEMORY), 0x5c00_0014);
    assert_eq!(rd(&out, 68), 0, "padding stays zero");
    assert_eq!(rd64(&out, c::USERD_OFFSET), 0x2000);
    assert_eq!(rd(&out, c::ENGINE_TYPE), 1);
    assert_eq!(rd(&out, c::CID), 0, "cid is CPU-RM's, not GSP-RM's");
    assert_eq!(rd(&out, c::SUBDEVICE_ID), 1);
    // runqueue and the other client bits stay; the ChID goes into the USERD index fields;
    // PRIVILEGED_CHANNEL for an admin
    let flags = rd(&out, c::FLAGS);
    assert_eq!(flags & (1 << 4 | 1 << 6), 1 << 4 | 1 << 6);
    assert_eq!(flags & 1 << 11, 0);
    assert_eq!(flags >> 8 & 7, 13 % 8);
    assert_eq!(flags >> 12 & 0x1ff, 13 / 8);
    assert_ne!(flags & 1 << 21, 0);
    assert_ne!(flags & 1 << 5, 0);
    for (at, m) in [
        (c::INSTANCE_MEM, inputs.instance),
        (c::USERD_MEM, inputs.userd),
        (c::RAMFC_MEM, inputs.ramfc),
        (c::MTHDBUF_MEM, inputs.mthdbuf),
        (c::ERROR_NOTIFIER_MEM, inputs.error_notifier.unwrap()),
    ] {
        assert_eq!(rd64(&out, at), m.base);
        assert_eq!(rd64(&out, at + 8), m.size);
        assert_eq!(rd(&out, at + 16), m.address_space);
        assert_eq!(rd(&out, at + 20), m.cache_attrib);
    }
    assert_eq!(rd64(&out, c::ECC_ERROR_NOTIFIER_MEM), 0);
    assert_eq!(
        rd(&out, c::H_PHYS_CHANNEL_GROUP),
        0,
        "the client's internal fields are cleared"
    );
    // PRIVILEGE ADMIN, ERROR_NOTIFIER MEMORY, ECC NONE
    assert_eq!(rd(&out, c::INTERNAL_FLAGS), 1 | 3 << 2 | 1 << 4);
    assert_eq!(rd(&out, c::PROCESS_ID), 4242);
    assert_eq!(rd(&out, c::SUB_PROCESS_ID), 0);
    assert_eq!(rd(&out, 368), 0, "tpcConfigID is not forwarded");

    // a user channel: no PRIVILEGED_CHANNEL added; a bare channel names its internal TSG
    put(&mut request, c::FLAGS, 0);
    let user = ChannelInputs {
        privilege: PRIVILEGE_KERNEL,
        error_notifier: None,
        internal_tsg: Some((0xcaf0_0002, 2)),
        ..inputs
    };
    encode_channel_alloc_620(&mut out, &request, &user).unwrap();
    assert_eq!(rd(&out, c::H_PHYS_CHANNEL_GROUP), 0xcaf0_0002);
    assert_eq!(
        rd(&out, c::INTERNAL_FLAGS),
        2 | 1 << 2 | 1 << 4 | 2 << 8 | 1 << 24
    );
    // a GPU-VA error context (the CeUtils channel's hObjectError): ERROR_NOTIFIER CTXDMA, the same descriptor
    let ctxdma = ChannelInputs {
        privilege: PRIVILEGE_KERNEL,
        error_notifier_ctxdma: true,
        internal_tsg: Some((0xcaf0_0012, 1)),
        ..inputs
    };
    encode_channel_alloc_620(&mut out, &request, &ctxdma).unwrap();
    assert_eq!(
        rd(&out, c::INTERNAL_FLAGS),
        2 | ERROR_NOTIFIER_CTXDMA << 2 | 1 << 4 | 1 << 8 | 1 << 24
    );
    assert_eq!(rd64(&out, c::ERROR_NOTIFIER_MEM), 0xfd00_0000);
    // without a notifier the flag says nothing: NONE
    let none = ChannelInputs {
        error_notifier: None,
        ..ctxdma
    };
    encode_channel_alloc_620(&mut out, &request, &none).unwrap();
    assert_eq!((rd(&out, c::INTERNAL_FLAGS) >> 2) & 3, ERROR_NOTIFIER_NONE);
    let plain = ChannelInputs {
        privilege: PRIVILEGE_USER,
        ..inputs
    };
    encode_channel_alloc_620(&mut out, &request, &plain).unwrap();
    assert_eq!(rd(&out, c::FLAGS) & 1 << 5, 0);
    assert!(encode_channel_alloc_620(&mut out, &request[..151], &inputs).is_err());
    let big = ChannelInputs {
        chid: 4096,
        ..inputs
    };
    assert!(encode_channel_alloc_620(&mut out, &request, &big).is_err());
}

#[test]
fn promote_ctx_layout() {
    let entries = [
        PromoteEntry::initialize(buffer_id::MAIN, 0x5_e010_0000, 0x1d_6000, false),
        PromoteEntry::initialize(buffer_id::FECS_EVENT, 0x1_2340_0000, 0x10_0000, true),
        PromoteEntry {
            virt: 0x7f00_0000,
            buffer_id: buffer_id::PATCH,
            ..Default::default()
        },
    ];
    let mut out = [0xffu8; PROMOTE_CTX_PARAMS];
    encode_promote_ctx(&mut out, ENGINE_GR0, 0xc1d0_0030, 0x5c00_0019, &entries).unwrap();
    assert_eq!(rd(&out, 0), 1);
    assert_eq!(rd(&out, 4), 0, "hClient stays 0");
    assert_eq!(rd(&out, 8), 0, "ChID stays 0");
    assert_eq!(rd(&out, 12), 0xc1d0_0030);
    assert_eq!(rd(&out, 16), 0x5c00_0019);
    assert_eq!(rd(&out, 40), 3);
    assert_eq!(rd64(&out, 48), 0x5_e010_0000);
    assert_eq!(rd64(&out, 48 + 16), 0x1d_6000);
    assert_eq!(rd(&out, 48 + 24), 4, "vidmem, not GPU-cacheable");
    assert_eq!(
        u16::from_le_bytes([out[48 + 28], out[48 + 29]]),
        buffer_id::MAIN
    );
    assert_eq!((out[48 + 30], out[48 + 31]), (1, 1));
    assert_eq!(rd(&out, 80 + 24), 5, "coherent sysmem, not GPU-cacheable");
    assert_eq!(rd64(&out, 112 + 8), 0x7f00_0000);
    assert_eq!((out[112 + 30], out[112 + 31]), (0, 0));
    assert!(out[144..].iter().all(|&b| b == 0));
    let many = [PromoteEntry::default(); 17];
    assert!(encode_promote_ctx(&mut out, 1, 0, 0, &many).is_err());
}

#[test]
fn context_buffer_sizes_follow_cpu_rm() {
    // kgraphicsGetMainCtxBufferSize: round the GRAPHICS size up to 4 KiB, one 4 KiB header per VEID
    assert_eq!(main_ctx_buffer_size(0x15_5801, 64), 0x15_6000 + 0x4_0000);
    assert_eq!(main_ctx_buffer_size(0x1000, 0), 0x1000);
    // subdeviceCtrlCmdKGrGetCtxBufferSize over buffers sorted by descending alignment
    let mut buffers = [
        CtxBuffer {
            id: 0,
            size: 0x19_6000,
            alignment: 0x1000,
        },
        CtxBuffer {
            id: 2,
            size: 0x5000,
            alignment: 0x1000,
        },
        CtxBuffer {
            id: 4,
            size: 0x30_0100,
            alignment: 0x1_0000,
        },
        CtxBuffer {
            id: 3,
            size: 0x2_0000,
            alignment: 0x1_0000,
        },
        CtxBuffer {
            id: 9,
            size: 0x10_0000,
            alignment: 0x1000,
        },
    ];
    let total = ctx_buffer_total(&mut buffers).unwrap();
    // 64 KiB group first, ids kept in their order (stable), then the 4 KiB group
    let order: [u16; 5] = core::array::from_fn(|i| buffers[i].id);
    assert_eq!(order, [4, 3, 0, 2, 9]);
    let expect = 0x1_0000 + 0x31_0000 + 0x2_0000 + 0x1000 + 0x19_6000 + 0x5000 + 0x10_0000;
    assert_eq!(total, expect);
    // the window fits every buffer placed in order at any 4 KiB-aligned base
    for base in [0u64, 0x1000, 0xf000, 0x1_0000] {
        let mut va = base;
        for b in buffers.iter() {
            va = va.next_multiple_of(b.alignment) + b.size.next_multiple_of(b.alignment);
        }
        assert!(va - base <= total, "base {base:#x}");
    }
    let mut empty: [CtxBuffer; 0] = [];
    assert_eq!(ctx_buffer_total(&mut empty), Some(0));
    let mut huge = [CtxBuffer {
        id: 0,
        size: u64::MAX,
        alignment: 0x1000,
    }];
    assert_eq!(ctx_buffer_total(&mut huge), None);
}

#[test]
fn work_submit_token_and_notifier_match_the_stock_ad102_capture() {
    // stock 620.73.04 cuda-probe on this RTX 4090: GR channels 8.., CE channels on runlists 1 and 2
    assert_eq!(work_submit_token(0, 8), 0x8);
    assert_eq!(work_submit_token(1, 0xb), 0x1_000b);
    assert_eq!(work_submit_token(2, 9), 0x2_0009);
    assert_eq!(
        work_submit_token(0x80, 0x1000),
        0,
        "out-of-range bits are dropped"
    );
    let n = nv_notification(0x1122_3344_5566_7788, 0x1_000b, 0, WORK_SUBMIT_TOKEN_STATUS);
    assert_eq!(rd(&n, 0), 0x1122_3344, "nanoseconds[0] is the high word");
    assert_eq!(rd(&n, 4), 0x5566_7788);
    assert_eq!(rd(&n, 8), 0x1_000b);
    assert_eq!(&n[12..16], &[0, 0, 0xff, 0xff]);
}

#[test]
fn class_engine_id_matches_the_stock_ad102_capture() {
    // cuda-probe step 146: the ADA_COMPUTE_A object on GR0; step 148: its copy object on COPY0
    let mut out = [0u8; CLASS_ENGINEID_PARAMS];
    encode_class_engine_id(&mut out, 0x5c00_001a, 0xc9c0, ENGINE_GR0).unwrap();
    assert_eq!(
        out,
        [0x1a, 0, 0, 0x5c, 0xc0, 0xc9, 0, 0, 0xc0, 0xc9, 0, 0, 1, 0, 0, 0]
    );
    encode_class_engine_id(&mut out, 0x5c00_001b, 0xc7b5, 9).unwrap();
    assert_eq!(
        out,
        [0x1b, 0, 0, 0x5c, 0xb5, 0xc7, 0, 0, 0xb5, 0xc7, 0, 0, 9, 0, 0, 0]
    );
}

fn device_info_table(
    entries: &[(u32, u32, &[u32])],
    more: bool,
) -> [u8; DEVICE_INFO_TABLE_PARAMS_620] {
    let mut p = [0u8; DEVICE_INFO_TABLE_PARAMS_620];
    put(&mut p, 4, entries.len() as u32);
    p[8] = u8::from(more);
    for (i, (engine, runlist, pbdma)) in entries.iter().enumerate() {
        let at = 12 + DEVICE_INFO_ENTRY_620 * i;
        put(&mut p, at + 8, *engine);
        put(&mut p, at + 12, *runlist);
        // engineData[ENGINE_INFO_TYPE_RUNLIST_PRI_BASE] (11) and [_CHRAM_PRI_BASE] (14), engine_info.h:76, 96
        put(&mut p, at + 4 * 11, 0x2000 + 0x400 * *runlist);
        put(&mut p, at + 4 * 14, 0x3000 + 0x400 * *runlist);
        for (k, id) in pbdma.iter().enumerate() {
            put(&mut p, at + 72 + 4 * k, *id);
        }
        put(&mut p, at + 88, pbdma.len() as u32);
    }
    p
}

#[test]
fn device_info_620_entries_and_grce_partners() {
    // GR0 and its two GRCEs share runlist 0 (one PBDMA each per runqueue); COPY2/COPY3 own runlists
    let table = device_info_table(
        &[
            (1, 0, &[0, 1]),
            (9, 0, &[0]),
            (0xa, 0, &[1]),
            (0xb, 1, &[2]),
            (0xc, 2, &[3]),
            (0x31, 7, &[]),
        ],
        false,
    );
    assert_eq!(device_info_header(&table), Some((6, false)));
    let mut engines = [DeviceInfoEngine::default(); 6];
    for (i, e) in engines.iter_mut().enumerate() {
        *e = device_info_entry(&table, i).unwrap();
    }
    assert_eq!(
        engines[0],
        DeviceInfoEngine {
            rm_engine_type: 1,
            runlist: 0,
            pbdma: [0, 1],
            num_pbdmas: 2,
            runlist_pri_base: 0x2000,
            chram_pri_base: 0x3000,
        }
    );
    assert_eq!(engines[3].runlist, 1);
    assert_eq!(
        (engines[4].runlist_pri_base, engines[4].chram_pri_base),
        (0x2800, 0x3800)
    );
    // the capture's GR channels alternate COPY0 / COPY1 for their copy objects
    assert_eq!(grce_partner(&engines, ENGINE_GR0, 0), Some(9));
    assert_eq!(grce_partner(&engines, ENGINE_GR0, 1), Some(0xa));
    assert_eq!(grce_partner(&engines, ENGINE_GR0, 2), None);
    // ceIsCeGrce's partner-list rule: the two GR partners are GRCEs, the CEs on their own runlists
    // are not (the scrubber takes the first of those, ce_utils::select_scrub_ce)
    assert!(ce_is_grce(&engines, 9) && ce_is_grce(&engines, 0xa));
    assert!(!ce_is_grce(&engines, 0xb) && !ce_is_grce(&engines, 0xc));
    assert!(is_gr_engine(ENGINE_GR0) && !is_gr_engine(9) && !is_gr_engine(0));
    assert_eq!(
        grce_partner(&engines, 0xb, 0),
        None,
        "a copy engine has no GRCE"
    );
    // two copy engines sharing the PBDMA: stock's numPartners == 1 check fails (channel_descendant.c:143)
    let mut ambiguous = engines;
    let mut twin = *engines.iter().find(|e| e.rm_engine_type == 9).unwrap();
    twin.rm_engine_type = 0x0c;
    if let Some(spare) = ambiguous.iter_mut().find(|e| e.rm_engine_type == 0) {
        *spare = twin;
    } else {
        ambiguous[5] = twin;
    }
    assert_eq!(grce_partner(&ambiguous, ENGINE_GR0, 0), None);
    assert_eq!(grce_partner(&ambiguous, ENGINE_GR0, 1), Some(0xa));
    assert!(device_info_entry(&table, DEVICE_INFO_ENTRIES).is_none());
    assert!(
        is_copy_engine(9) && is_copy_engine(0x1c) && !is_copy_engine(0x1d) && !is_copy_engine(1)
    );
}

#[test]
fn context_buffer_info_and_gr_info_lookups() {
    let mut p = [0u8; CTX_BUFFERS_INFO_PARAMS];
    put(&mut p, 8 * ctx_engine::GRAPHICS_PATCH, 0x5000);
    put(&mut p, 8 * ctx_engine::GRAPHICS_PATCH + 4, 0x1000);
    assert_eq!(
        ctx_buffer_info(&p, ctx_engine::GRAPHICS_PATCH),
        Some((0x5000, 0x1000))
    );
    assert_eq!(ctx_buffer_info(&p, ctx_engine::COUNT), None);
    let mut gr = [0u8; 8 * 0x3f * 8];
    put(
        &mut gr,
        8 * GR_INFO_INDEX_MAX_SUBCONTEXT_COUNT,
        GR_INFO_INDEX_MAX_SUBCONTEXT_COUNT as u32,
    );
    put(&mut gr, 8 * GR_INFO_INDEX_MAX_SUBCONTEXT_COUNT + 4, 64);
    assert_eq!(
        gr_info_value(&gr, GR_INFO_INDEX_MAX_SUBCONTEXT_COUNT),
        Some(64)
    );
}

#[test]
fn gsp_event_messages_decode() {
    let mut post = [0u8; 40];
    put(&mut post, 0, 0xc1d0_0030);
    put(&mut post, 4, 0x5c00_007b);
    put(&mut post, 8, 3);
    put(&mut post, 12, 0x77);
    post[16] = 0x34;
    post[17] = 0x12;
    put(&mut post, 20, 0x56);
    put(&mut post, 24, 0);
    post[28] = 1;
    let e = decode_post_event(&post).unwrap();
    assert_eq!(
        e,
        PostEvent {
            client: 0xc1d0_0030,
            event: 0x5c00_007b,
            notify_index: 3,
            data: 0x77,
            info16: 0x1234,
            status: 0x56,
            event_data_size: 0,
            notify_list: true,
        }
    );
    assert!(decode_post_event(&post[..28]).is_none());

    let mut rc = [0u8; 68];
    put(&mut rc, 0, 1);
    put(&mut rc, 4, 9);
    put(&mut rc, 16, 0x1f);
    put(&mut rc, 20, RC_SCOPE_TSG);
    put(&mut rc, 44, 1);
    put(&mut rc, 48, 0x5e00_0000);
    put(&mut rc, 52, 0x5);
    let r = decode_rc_triggered(&rc).unwrap();
    assert_eq!(
        (r.engine, r.chid, r.except_type, r.scope, r.info_type),
        (1, 9, 0x1f, 1, 1)
    );
    assert_eq!(r.instblk, 0x5_5e00_0000);
    assert!(decode_rc_triggered(&rc[..67]).is_none());
    // by instance block (info type INSTBLK): the ChID field does not count
    assert!(r.names(2, 0x5_5e00_0000));
    assert!(r.names(0, 0x5_5e00_0000));
    assert!(!r.names(9, 0x5_5e00_1000));
    assert!(!r.names(9, 0));
    // by ChID (CHANNEL_INFO): the instance block does not count; ChID 0 (GSP-RM's) names no kernel channel
    put(&mut rc, 44, RC_CHANNEL_INFO_TYPE_CHANNEL_INFO);
    let r = decode_rc_triggered(&rc).unwrap();
    assert!(r.names(9, 0));
    assert!(!r.names(2, 0x5_5e00_0000));
    put(&mut rc, 4, 0);
    let r = decode_rc_triggered(&rc).unwrap();
    assert!(!r.names(0, 0x5_5e00_0000));

    let mut alloc = [0xffu8; EVENT_ALLOC_PARAMS];
    encode_event_alloc(&mut alloc, 0xc1d0_0030, 0x79, 0x0800_000c).unwrap();
    assert_eq!(rd(&alloc, 0), 0xc1d0_0030);
    assert_eq!(rd(&alloc, 4), 0);
    assert_eq!(rd(&alloc, 8), 0x79);
    assert_eq!(rd(&alloc, 12), 0x0c00_000c);
    assert_eq!(rd64(&alloc, 16), 0);
}

// ---- the deny-list ----

/// Every control whose parameters carry user pointers stays away from GSP-RM: the 620 controls
/// with an `NvP64`, the FINN list and the controls nvdriver copies a nested buffer for.
#[test]
fn pointer_controls_are_never_forwarded() {
    for &cmd in NVP64_CONTROLS_620.iter().chain(POINTER_CONTROLS.iter()) {
        assert_ne!(object_control(cmd), ObjectControl::Forward, "{cmd:#x}");
    }
    // every control the RM API node copies a nested buffer for is on the list
    type Node = crate::rmapi::node::ControlNode<4, 16>;
    let mut nested = 0;
    for cmd in [
        0x0080_170d,
        0x2080_1201,
        0x2080_1802,
        0x2080_0802,
        0x0041_0110,
        0x0080_0201,
        0x0080_1b01,
        0x0080_1c01,
        0x2080_1823,
        0x2080_0102,
    ] {
        let mut top = [0u8; 0x20];
        put(&mut top, 8, cmd);
        for len in [16usize, 24, 32] {
            let mut params = [0u8; 32];
            put(&mut params, 0, 1);
            put64(&mut params, 8, 0x7fff_0000_1000);
            put64(&mut params, 16, 0x7fff_0000_2000);
            if Node::nested_plan(&top, &params[..len]).is_some() {
                nested += 1;
                assert_ne!(object_control(cmd), ObjectControl::Forward, "{cmd:#x}");
            }
        }
    }
    assert!(nested >= 7, "the nested-buffer plans moved: {nested}");
}

/// `object_control` binary-searches the 620 list, so it is sorted and unique; the second list
/// holds only what the first does not. GPU_EXEC_REG_OPS (stock: the dedicated
/// `NV_RM_RPC_GPU_EXEC_REG_OPS`, subdevice_ctrl_gpu_regops.c:204-231) and FB_GET_BAR1_OFFSET
/// (stock: CPU-RM alone, mem_mgr_ctrl.c:312-318) carry an `NvP64` and were forwarded flat before.
#[test]
fn nvp64_controls_are_sorted_and_stay_cpu_side() {
    assert!(NVP64_CONTROLS_620.windows(2).all(|w| w[0] < w[1]));
    for &cmd in POINTER_CONTROLS.iter() {
        assert!(NVP64_CONTROLS_620.binary_search(&cmd).is_err(), "{cmd:#x}");
    }
    for cmd in [
        0x2080_0122,
        0x2080_1310,
        0x2080_110b,
        0x0080_1104,
        0x83de_0326,
    ] {
        assert_eq!(object_control(cmd), ObjectControl::NeverForward, "{cmd:#x}");
    }
    // the channel list carries a pointer and CPU-RM answers it: CPU-RM's own route wins
    assert_eq!(object_control(CHANNEL_LIST_CMD), ObjectControl::CpuRm);
}

/// The controls CPU-RM answers itself are known to the control tables and none of them is routed
/// to GSP-RM by stock (no RMCTRL_FLAGS_ROUTE_TO_PHYSICAL 0x40).
#[test]
fn cpu_rm_controls_are_cpu_side_in_stock() {
    for &cmd in CPU_RM_CONTROLS.iter() {
        assert_eq!(object_control(cmd), ObjectControl::CpuRm, "{cmd:#x}");
        let method = crate::rmapi::server::control_info(cmd).expect("in the control table");
        assert_eq!(method.flags & 0x40, 0, "{cmd:#x} is ROUTE_TO_PHYSICAL");
    }
    assert_eq!(
        crate::rmapi::server::control_info(CLASS_ENGINEID_CMD)
            .unwrap()
            .param_size as usize,
        CLASS_ENGINEID_PARAMS
    );
    assert_eq!(
        crate::rmapi::server::control_info(CTX_BUFFER_SIZE_CMD)
            .unwrap()
            .param_size as usize,
        CTX_BUFFER_SIZE_PARAMS
    );
    // contextId, bNotifyEachChannelInTSG, index
    for (cmd, size) in [
        (GET_CONTEXT_ID_CMD, 4),
        (SET_ERROR_NOTIFIER_CMD, 1),
        (SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX_CMD, 4),
    ] {
        let method = crate::rmapi::server::control_info(cmd).expect("in the control table");
        assert_eq!(method.param_size, size, "{cmd:#x}");
    }
}

/// `kchannelUpdateWorkSubmitTokenNotifIndex` (kernel_channel.c:4198-4284): the error slot is
/// refused first, then a wrapping index, then a notifier too small for the slot, then a missing
/// notifier.
#[test]
fn work_submit_notif_index_follows_cpu_rm() {
    assert_eq!(work_submit_notif_index(0, Some(0x1000)), Err(0x1f));
    assert_eq!(work_submit_notif_index(0, None), Err(0x1f));
    assert_eq!(work_submit_notif_index(u32::MAX, Some(u64::MAX)), Err(0x5b));
    // slot 3 ends at 64 bytes
    assert_eq!(work_submit_notif_index(3, Some(64)), Ok(3));
    assert_eq!(work_submit_notif_index(3, Some(63)), Err(0x5b));
    assert_eq!(work_submit_notif_index(1, Some(32)), Ok(1));
    assert_eq!(work_submit_notif_index(1, None), Err(0x57));
}

/// What libcuda 620.73.04 sends to these objects in the stock AD102 capture and stock CPU-RM
/// passes on to GSP-RM (GPFIFO_SCHEDULE, SET_TIMESLICE and PREEMPT through `NV_RM_RPC_CONTROL`,
/// kernel_channel_group_api.c:1194-1208; the debugger's exception mask is ROUTE_TO_PHYSICAL),
/// and the controls the kernel side itself sends there.
#[test]
fn gsp_side_controls_are_forwarded() {
    for cmd in [
        0xa06c_0101,
        0xa06c_0103,
        0xa06c_0105,
        0x83de_0309,
        STOP_CHANNEL_CMD,
        PROMOTE_CTX_CMD,
        EVICT_CTX_CMD,
    ] {
        assert_eq!(object_control(cmd), ObjectControl::Forward, "{cmd:#x}");
        assert!(
            crate::rmapi::server::control_info(cmd).is_some(),
            "{cmd:#x}"
        );
    }
    assert_eq!(
        crate::rmapi::server::control_info(PROMOTE_CTX_CMD)
            .unwrap()
            .param_size as usize,
        PROMOTE_CTX_PARAMS
    );
}

#[test]
fn promote_ctx_in_place_matches_the_slice_encoder() {
    // the kernel writes entries straight into its (heap) block, then the header
    let entries = [
        PromoteEntry::initialize(buffer_id::MAIN, 0x5_e010_0000, 0x1d_6000, false),
        PromoteEntry::initialize(buffer_id::PM, 0x5_e030_0000, 0x1_2000, false),
        PromoteEntry::initialize(buffer_id::PATCH, 0x5_e040_0000, 0x5000, false),
        PromoteEntry::initialize(buffer_id::FECS_EVENT, 0x1_2340_0000, 0x10_0000, true),
    ];
    let mut whole = [0u8; PROMOTE_CTX_PARAMS];
    encode_promote_ctx(&mut whole, ENGINE_GR0, 0xc1d0_0030, 0x5c00_0019, &entries).unwrap();
    let mut parts = [0u8; PROMOTE_CTX_PARAMS];
    for (i, e) in entries.iter().enumerate() {
        encode_promote_entry(&mut parts, i, e).unwrap();
    }
    encode_promote_header(
        &mut parts,
        ENGINE_GR0,
        0xc1d0_0030,
        0x5c00_0019,
        entries.len(),
    )
    .unwrap();
    assert_eq!(whole[..], parts[..]);
    assert!(encode_promote_entry(&mut parts, PROMOTE_CTX_MAX_ENTRIES, &entries[0]).is_err());
    assert!(encode_promote_header(&mut parts, 1, 0, 0, PROMOTE_CTX_MAX_ENTRIES + 1).is_err());
    assert!(encode_promote_entry(&mut parts[..100], 0, &entries[0]).is_err());
}

/// The GSP-RM side of a CUDA context on the R620 session as the GSP-client layer sends it, over the R620 linked
/// queues of the fake GSP: client channel group (TSG id 1 | VALID), its fault method buffers, a context share, a
/// channel (ChID 8, its memory descriptors), the GR context promote, the compute object; GSP-RM's POST_EVENT and
/// RC_TRIGGERED arrive in between and reach the event dispatcher, decodable as the layer decodes them.
#[test]
fn r620_object_sequence_over_the_linked_queues() {
    use crate::gpu::gsp_rpc::{
        event, func, RmAllocHeader, RmControlHeader, RpcHeader, RM_ALLOC_HEADER_BYTES,
        RM_CONTROL_HEADER_BYTES, RPC_HEADER_BYTES, RPC_HEADER_VERSION, RPC_SIGNATURE,
    };
    use crate::gpu::kchan::{ADDR_FBMEM, ADDR_SYSMEM};
    use std::{vec, vec::Vec};
    const PROMOTE_FAULT_METHOD_BUFFERS_PARAMS: usize = 88;
    const PROMOTE_FAULT_METHOD_BUFFERS_CMD: u32 = 0xa06c_010a;
    let promote_fault_method_buffers_params = |buffers: &[MemDescParams]| {
        let mut out = [0u8; PROMOTE_FAULT_METHOD_BUFFERS_PARAMS];
        let count = buffers.len().min(2);
        for (index, mem) in buffers.iter().take(count).enumerate() {
            let at = index * 32;
            out[at..at + 8].copy_from_slice(&mem.base.to_le_bytes());
            out[at + 8..at + 16].copy_from_slice(&mem.size.to_le_bytes());
            out[at + 16..at + 24].copy_from_slice(&1u64.to_le_bytes());
            out[at + 24..at + 28].copy_from_slice(&mem.address_space.to_le_bytes());
            out[at + 28..at + 32].copy_from_slice(&mem.cache_attrib.to_le_bytes());
        }
        out[80..84].copy_from_slice(&(count as u32).to_le_bytes());
        out
    };
    #[derive(Clone)]
    struct Request {
        function: u32,
        payload: Vec<u8>,
    }
    struct FakeGspInner {
        requests: Vec<Request>,
        events: std::collections::VecDeque<u32>,
        control_replies: Vec<(u32, Vec<u8>)>,
    }
    struct FakeGsp(std::rc::Rc<std::cell::RefCell<FakeGspInner>>);
    impl FakeGsp {
        fn new() -> Self {
            Self(std::rc::Rc::new(std::cell::RefCell::new(FakeGspInner {
                requests: Vec::new(),
                events: std::collections::VecDeque::new(),
                control_replies: Vec::new(),
            })))
        }
        fn push_event(&self, function: u32, _payload: &[u8]) {
            self.0.borrow_mut().events.push_back(function);
        }
        fn requests(&self) -> Vec<Request> {
            self.0.borrow().requests.clone()
        }
        fn assert_balanced(&self) {}
    }
    struct Host {
        gsp: std::rc::Rc<std::cell::RefCell<FakeGspInner>>,
        sequence: u32,
        frame: Vec<u8>,
        events: Vec<u32>,
    }
    impl Host {
        fn new(gsp: &FakeGsp) -> Self {
            Self {
                gsp: gsp.0.clone(),
                sequence: 0x1000,
                frame: Vec::new(),
                events: Vec::new(),
            }
        }
        fn rpc(
            &mut self,
            function: u32,
            payload: &[u8],
            _polls: u32,
        ) -> core::result::Result<(RpcHeader, usize), NvStatus> {
            self.sequence += 1;
            let mut inner = self.gsp.borrow_mut();
            while let Some(ev_fn) = inner.events.pop_front() {
                self.events.push(ev_fn);
            }
            inner.requests.push(Request {
                function,
                payload: payload.to_vec(),
            });
            self.frame.clear();
            self.frame.extend_from_slice(payload);
            if function == func::GSP_RM_CONTROL && payload.len() >= RM_CONTROL_HEADER_BYTES {
                let cmd = u32::from_le_bytes(payload[8..12].try_into().unwrap());
                if let Some((_, rep)) = inner
                    .control_replies
                    .iter()
                    .find(|(c, _)| *c == cmd)
                    .cloned()
                {
                    let copy_len = rep.len().min(self.frame.len() - RM_CONTROL_HEADER_BYTES);
                    self.frame[RM_CONTROL_HEADER_BYTES..RM_CONTROL_HEADER_BYTES + copy_len]
                        .copy_from_slice(&rep[..copy_len]);
                }
            }
            let n = self.frame.len();
            Ok((
                RpcHeader {
                    header_version: RPC_HEADER_VERSION,
                    signature: RPC_SIGNATURE,
                    length: (n + RPC_HEADER_BYTES) as u32,
                    function,
                    rpc_result: 0,
                    rpc_result_private: 0,
                    sequence: self.sequence,
                    cpu_rm_gfid: 0,
                },
                n,
            ))
        }
    }
    const CLIENT: u32 = 0xc1d0_0030;
    const DEVICE: u32 = 0x5c00_0002;
    const SUBDEVICE: u32 = 0x5c00_0003;
    const GROUP: u32 = 0x5c00_0012;
    const SHARE: u32 = 0x5c00_0013;
    const CHANNEL: u32 = 0x5c00_0019;
    const COMPUTE: u32 = 0x5c00_001a;
    let alloc = |parent: u32, object: u32, class: u32, params: &[u8]| {
        let mut out = vec![0u8; RM_ALLOC_HEADER_BYTES + params.len()];
        let header = RmAllocHeader {
            client: CLIENT,
            parent,
            object,
            class,
            status: 0,
            params_size: params.len() as u32,
        };
        header.encode(params, &mut out).unwrap();
        out
    };
    let control = |object: u32, cmd: u32, params: &[u8]| {
        let mut out = vec![0u8; RM_CONTROL_HEADER_BYTES + params.len()];
        let header = RmControlHeader {
            client: CLIENT,
            object,
            cmd,
            status: 0,
            params_size: params.len() as u32,
        };
        header.encode(params, &mut out).unwrap();
        out
    };
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    let mut sent: Vec<(u32, Vec<u8>)> = Vec::new();
    let mut send = |host: &mut Host, function: u32, payload: Vec<u8>| {
        let (h, _) = host.rpc(function, &payload, 8).unwrap();
        assert_eq!((h.function, h.rpc_result), (function, 0));
        sent.push((function, payload));
    };

    // channel group: libcuda's 580-sized copy-in, engine GR0, TSG id 1 (KFIFO_NUM_GSP_RESERVED_TSGS)
    let mut user = [0u8; 20];
    put(&mut user, TSG_ENGINE_TYPE_OFFSET, ENGINE_GR0);
    let mut tsg = [0u8; TSG_ALLOC_PARAMS_620];
    let id = first_free_id(|_| false, GSP_RESERVED_TSGS, 256).unwrap();
    encode_tsg_alloc_620(&mut tsg, &user, id).unwrap();
    send(
        &mut host,
        func::GSP_RM_ALLOC,
        alloc(DEVICE, GROUP, 0xa06c, &tsg),
    );
    // its two fault method buffers: cached system memory at their DMA addresses
    let buffers = [0x1_0000_0000u64, 0x1_0001_0000].map(|base| MemDescParams {
        base,
        size: 0x1_0000,
        address_space: ADDR_SYSMEM,
        cache_attrib: 0,
    });
    let p = promote_fault_method_buffers_params(&buffers);
    send(
        &mut host,
        func::GSP_RM_CONTROL,
        control(GROUP, PROMOTE_FAULT_METHOD_BUFFERS_CMD, &p),
    );
    // context share: ASYNC, the first free VEID
    let (veid, field) = choose_subctx(0, MAX_SUBCONTEXTS, SUBCTX_ASYNC, 0).unwrap();
    let mut share_request = [0u8; 12];
    put(&mut share_request, CTXSHARE_FLAGS_OFFSET, SUBCTX_ASYNC);
    let mut share = [0u8; CTXSHARE_ALLOC_PARAMS_620];
    encode_ctxshare_alloc_620(&mut share, &share_request, field).unwrap();
    assert_eq!(rd(&share, CTXSHARE_FLAGS_OFFSET), SUBCTX_ASYNC);
    send(
        &mut host,
        func::GSP_RM_ALLOC,
        alloc(GROUP, SHARE, 0x9067, &share),
    );
    // a channel with its kernel-side parts
    let mut request = [0u8; channel_620::REQUEST_MIN];
    put(&mut request, channel_620::GPFIFO_ENTRIES, 0x400);
    put(&mut request, channel_620::H_CONTEXT_SHARE, SHARE);
    put(&mut request, channel_620::H_USERD_MEMORY, 0x5c00_0004);
    put(&mut request, channel_620::H_OBJECT_ERROR, 0x5c00_0005);
    put(&mut request, channel_620::ENGINE_TYPE, ENGINE_GR0);
    let instance = mem(0x5_e000_0000, 0x1000, ADDR_FBMEM, 1);
    let inputs = ChannelInputs {
        chid: 8,
        instance,
        ramfc: mem(0x5_e000_0000, 0x200, ADDR_FBMEM, 1),
        userd: mem(0x3_0000_0000, 0x200, ADDR_FBMEM, 1),
        mthdbuf: buffers[0],
        error_notifier: Some(mem(0x2_0000_0000, 0x1000, ADDR_SYSMEM, 0)),
        error_notifier_ctxdma: false,
        ecc_error_notifier: None,
        privilege: PRIVILEGE_USER,
        process_id: 4242,
        internal_tsg: None,
    };
    let mut chan = [0u8; channel_620::SIZE];
    encode_channel_alloc_620(&mut chan, &request, &inputs).unwrap();
    send(
        &mut host,
        func::GSP_RM_ALLOC,
        alloc(GROUP, CHANNEL, 0xc56f, &chan),
    );
    // GSP-RM's events while the promote is in flight
    let mut post = [0u8; 32];
    put(&mut post, 0, CLIENT);
    put(&mut post, 4, 0x5c00_0060);
    put(&mut post, 8, 2);
    gsp.push_event(event::POST_EVENT, &post);
    let mut rc = [0u8; 68];
    put(&mut rc, 0, ENGINE_GR0);
    put(&mut rc, 4, 8);
    put(&mut rc, 16, 31);
    put(&mut rc, 20, RC_SCOPE_TSG);
    gsp.push_event(event::RC_TRIGGERED, &rc);
    // the group's GR context: MAIN, PM, PATCH initialized, then the GPU's FECS buffer
    let mut promote = [0u8; PROMOTE_CTX_PARAMS];
    let entries = [
        PromoteEntry::initialize(
            buffer_id::MAIN,
            0x5_e010_0000,
            main_ctx_buffer_size(0x15_5801, 64),
            false,
        ),
        PromoteEntry::initialize(buffer_id::PM, 0x5_e030_0000, 0x1_2000, false),
        PromoteEntry::initialize(buffer_id::PATCH, 0x5_e040_0000, 0x5000, false),
        PromoteEntry::initialize(buffer_id::FECS_EVENT, 0x1_2340_0000, 0x10_0000, true),
    ];
    encode_promote_ctx(&mut promote, ENGINE_GR0, CLIENT, CHANNEL, &entries).unwrap();
    send(
        &mut host,
        func::GSP_RM_CONTROL,
        control(SUBDEVICE, PROMOTE_CTX_CMD, &promote),
    );
    send(
        &mut host,
        func::GSP_RM_ALLOC,
        alloc(CHANNEL, COMPUTE, 0xc9c0, &[0u8; 16]),
    );

    // what GSP-RM got, in order, byte for byte
    let requests = gsp.requests();
    assert_eq!(requests.len(), sent.len());
    for (r, (function, payload)) in requests.iter().zip(sent.iter()) {
        assert_eq!((r.function, &r.payload), (*function, payload));
    }
    let wire = |i: usize, at: usize| rd(&requests[i].payload, at);
    assert_eq!(wire(0, 0x14), TSG_ALLOC_PARAMS_620 as u32);
    assert_eq!(
        wire(0, RM_ALLOC_HEADER_BYTES + TSG_INTERNAL_FLAGS_OFFSET),
        1 | TSG_INTERNAL_FLAGS_TSG_ID_VALID
    );
    assert_eq!(wire(1, 0x10), PROMOTE_FAULT_METHOD_BUFFERS_PARAMS as u32);
    assert_eq!(
        wire(2, RM_ALLOC_HEADER_BYTES + CTXSHARE_SUBCTX_ID_OFFSET),
        veid
    );
    assert_eq!(wire(3, 0x14), channel_620::SIZE as u32);
    let c = |at: usize| wire(3, RM_ALLOC_HEADER_BYTES + at);
    assert_eq!(c(channel_620::H_USERD_MEMORY), 0x5c00_0004);
    assert_eq!(c(channel_620::PROCESS_ID), 4242);
    assert_eq!(
        rd64(
            &requests[3].payload,
            RM_ALLOC_HEADER_BYTES + channel_620::INSTANCE_MEM
        ),
        0x5_e000_0000
    );
    assert_eq!(wire(4, 0x10), PROMOTE_CTX_PARAMS as u32);
    assert_eq!(wire(4, RM_CONTROL_HEADER_BYTES + 40), 4);
    // both events went to the dispatcher before the promote's reply, and decode
    assert_eq!(host.events, [event::POST_EVENT, event::RC_TRIGGERED]);
    let e = decode_post_event(&post).unwrap();
    assert_eq!(
        (e.client, e.event, e.notify_index, e.notify_list),
        (CLIENT, 0x5c00_0060, 2, false)
    );
    let r = decode_rc_triggered(&rc).unwrap();
    assert_eq!(
        (r.engine, r.chid, r.except_type, r.scope),
        (ENGINE_GR0, 8, 31, RC_SCOPE_TSG)
    );
    gsp.assert_balanced();
}

// ---- a subdevice's notification actions ----

/// `subdeviceCtrlCmdEventSetNotification` (subdevice_ctrl_event_kernel.c:83-154): no event on the
/// subdevice is INVALID_STATE before anything else; then the notifier range and the timer's.
#[test]
fn set_notification_checks_follow_cpu_rm() {
    assert_eq!(set_notification_check(false, 37), Err(0x40));
    assert_eq!(set_notification_check(false, 1000), Err(0x40));
    assert_eq!(set_notification_check(true, NOTIFIERS_MAXCOUNT), Err(0x1f));
    assert_eq!(set_notification_check(true, NOTIFIERS_TIMER), Err(0x1f));
    assert_eq!(
        set_notification_check(true, NV2080_NOTIFIERS_RC_ERROR),
        Ok(())
    );
    assert_eq!(set_notification_check(true, NOTIFIERS_MAXCOUNT - 1), Ok(()));
    assert_eq!(
        crate::rmapi::server::control_info(SET_NOTIFICATION_CMD)
            .expect("in the control table")
            .param_size as usize,
        SET_NOTIFICATION_PARAMS
    );
}

/// Every notifier starts DISABLE; SINGLE and REPEAT only from DISABLE, DISABLE always, any other
/// action INVALID_ARGUMENT, and a refused change changes nothing.
#[test]
fn notify_actions_transitions() {
    let mut a = NotifyActions::NONE;
    assert!(a.is_empty());
    for i in 0..NOTIFIERS_MAXCOUNT {
        assert_eq!(a.get(i), NOTIFY_ACTION_DISABLE);
    }
    assert_eq!(a.transition(37, NOTIFY_ACTION_SINGLE), Ok(()));
    assert_eq!(a.get(37), NOTIFY_ACTION_SINGLE);
    assert_eq!(a.transition(37, NOTIFY_ACTION_REPEAT), Err(0x40));
    assert_eq!(a.get(37), NOTIFY_ACTION_SINGLE);
    assert_eq!(a.transition(203, NOTIFY_ACTION_REPEAT), Ok(()));
    assert_eq!(a.get(203), NOTIFY_ACTION_REPEAT);
    assert_eq!(a.transition(5, 3), Err(0x1f));
    assert_eq!(a.get(5), NOTIFY_ACTION_DISABLE);
    // a fired SINGLE goes back to DISABLE (gpu_rmapi.c:703-727)
    a.put(37, NOTIFY_ACTION_DISABLE);
    assert_eq!(a.get(37), NOTIFY_ACTION_DISABLE);
    assert!(!a.is_empty());
    assert_eq!(a.transition(203, NOTIFY_ACTION_DISABLE), Ok(()));
    assert!(a.is_empty());
    // notifiers past the table do not exist
    a.put(NOTIFIERS_MAXCOUNT, NOTIFY_ACTION_REPEAT);
    assert_eq!(a.get(NOTIFIERS_MAXCOUNT), NOTIFY_ACTION_DISABLE);
    assert!(a.is_empty());
}

#[test]
fn class_list_v1_translation_matches_stock_620() {
    let mut v2 = [0u8; CLASS_LIST_V2_PARAMS];
    put(&mut v2, 0, 4);
    put(&mut v2, 4, 0xc9b0);
    put(&mut v2, 8, 0xc9b7);
    put(&mut v2, 12, 0xc9d1);
    put(&mut v2, 16, 0xc9fa);

    // Count-only query (classList == 0)
    let mut v1 = [0u8; 16];
    let mut nested = [0u8; 16];
    assert_eq!(translate_class_list_v1(&mut v1, &mut nested, &v2), Ok(0));
    assert_eq!(rd(&v1, 0), 4);

    // Full copy (cap >= total)
    put(&mut v1, 0, 4);
    put(&mut v1, 8, 0x1000);
    assert_eq!(translate_class_list_v1(&mut v1, &mut nested, &v2), Ok(0));
    assert_eq!(rd(&v1, 0), 4);
    assert_eq!(rd(&nested, 0), 0xc9b0);
    assert_eq!(rd(&nested, 4), 0xc9b7);
    assert_eq!(rd(&nested, 8), 0xc9d1);
    assert_eq!(rd(&nested, 12), 0xc9fa);

    // Undersized buffer (cap < total): copies prefix, returns INVALID_PARAM_STRUCT (0x3a), leaves numClasses untouched
    let mut v1_small = [0u8; 16];
    put(&mut v1_small, 0, 2);
    put(&mut v1_small, 8, 0x1000);
    let mut nested_small = [0u8; 8];
    assert_eq!(
        translate_class_list_v1(&mut v1_small, &mut nested_small, &v2),
        Ok(0x3a)
    );
    assert_eq!(rd(&v1_small, 0), 2);
    assert_eq!(rd(&nested_small, 0), 0xc9b0);
    assert_eq!(rd(&nested_small, 4), 0xc9b7);
}

#[test]
fn falcon_promote_ctx_encoders_match_kernel_falcon() {
    let mut mapped = [0u8; PROMOTE_CTX_PARAMS];
    encode_falcon_promote_ctx_mapped(
        &mut mapped,
        0x1b,
        0xc1d0_0004,
        7,
        0x5c00_0010,
        FLCN_CTX_VA_BASE + 7 * FLCN_CTX_VA_STRIDE,
        0x4800,
    )
    .unwrap();
    assert_eq!(rd(&mapped, 0), 0x1b);
    assert_eq!(rd(&mapped, 4), 0xc1d0_0004);
    assert_eq!(rd(&mapped, 8), 7);
    assert_eq!(rd(&mapped, 12), 0xc1d0_0004);
    assert_eq!(rd(&mapped, 16), 0x5c00_0010);
    assert_eq!(rd64(&mapped, 24), FLCN_CTX_VA_BASE + 7 * FLCN_CTX_VA_STRIDE);
    assert_eq!(rd64(&mapped, 32), 0x4800);
    assert_eq!(rd(&mapped, 40), 0);

    let mut nonmapped = [0u8; PROMOTE_CTX_PARAMS];
    encode_falcon_promote_ctx_nonmapped(
        &mut nonmapped,
        0x13,
        0xc1d0_0004,
        3,
        0x5c00_0020,
        0x5_0010_0000,
        0x5000,
        0x4800,
    )
    .unwrap();
    assert_eq!(rd(&nonmapped, 0), 0x13);
    assert_eq!(rd(&nonmapped, 4), 0xc1d0_0004);
    assert_eq!(rd(&nonmapped, 8), 3);
    assert_eq!(rd64(&nonmapped, 32), 0x4800);
    assert_eq!(rd(&nonmapped, 40), 1);
    assert_eq!(rd64(&nonmapped, 48), 0x5_0010_0000);
    assert_eq!(rd64(&nonmapped, 48 + 16), 0x5000);
    assert_eq!(rd(&nonmapped, 48 + 24), PHYS_ATTR_VIDMEM);
    assert_eq!(nonmapped[48 + 30], 1);
    assert_eq!(nonmapped[48 + 31], 1);
}

#[test]
fn channel_alloc_620_standalone_ctxdma_sets_ctxdma_and_internal_tsg() {
    use crate::gpu::kchan::{ADDR_FBMEM, ADDR_SYSMEM};
    let mut req = [0u8; channel_620::REQUEST_MIN];
    put(&mut req, channel_620::H_OBJECT_ERROR, 0x8000_0010);
    put(&mut req, channel_620::GPFIFO_OFFSET, 0x2000_0000);
    put(&mut req, channel_620::GPFIFO_OFFSET + 4, 1);
    put(&mut req, channel_620::GPFIFO_ENTRIES, 0x400);
    put(&mut req, channel_620::ENGINE_TYPE, 0x1c);
    put(&mut req, channel_620::H_USERD_MEMORY, 0x8000_0013);
    let inputs = ChannelInputs {
        chid: 0x19,
        instance: MemDescParams {
            base: 0x5d00_0000,
            size: 0x1000,
            address_space: ADDR_FBMEM,
            cache_attrib: 1,
        },
        ramfc: MemDescParams {
            base: 0x5d00_0000,
            size: 0x200,
            address_space: ADDR_FBMEM,
            cache_attrib: 1,
        },
        userd: MemDescParams {
            base: 0x0613_0000,
            size: 0x200,
            address_space: ADDR_FBMEM,
            cache_attrib: 1,
        },
        mthdbuf: MemDescParams {
            base: 0x7fff_8000_0000,
            size: 0x10000,
            address_space: ADDR_SYSMEM,
            cache_attrib: 0,
        },
        error_notifier: Some(MemDescParams {
            base: 0x7fff_4ab2_8000,
            size: 0x1000,
            address_space: ADDR_SYSMEM,
            cache_attrib: 0,
        }),
        error_notifier_ctxdma: true,
        ecc_error_notifier: None,
        privilege: PRIVILEGE_USER,
        process_id: 1234,
        internal_tsg: Some((0x5a00_0019, 7)),
    };
    let mut out = [0u8; channel_620::SIZE];
    encode_channel_alloc_620(&mut out, &req, &inputs).unwrap();
    let internal = rd(&out, channel_620::INTERNAL_FLAGS);
    assert_eq!((internal >> 2) & 3, ERROR_NOTIFIER_CTXDMA);
    assert_eq!((internal >> 4) & 3, ERROR_NOTIFIER_NONE);
    assert_ne!(internal & INTERNAL_TSG_ID_VALID, 0);
    assert_eq!((internal >> INTERNAL_TSG_ID_SHIFT) & 0xffff, 7);
    assert_eq!(rd(&out, channel_620::H_PHYS_CHANNEL_GROUP), 0x5a00_0019);
}
