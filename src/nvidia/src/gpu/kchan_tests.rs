use super::*;
extern crate std;
use crate::gpu::fake_gsp::{FakeGsp, Host};
use crate::gpu::gsp_client::{
    encode_copy_server_reserved_pdes, ServerPdeLevel, GMMU_APERTURE_VIDEO,
    SPLIT_VAS_SERVER_RM_MANAGED_VA_START,
};
use crate::gpu::gsp_objects::kernel_client;
use crate::gpu::gsp_rpc::{func, RmAllocHeader, RmControlHeader, RM_ALLOC_HEADER_BYTES};
use crate::gpu::scrub_channel::{self, SPEC as SCRUB};
use std::vec;
use std::vec::Vec;

fn rd(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

/// A second kernel channel as step B's UVM channel would differ from the scrubber's (test values only; the real
/// spec lands with step B): its own client from the reserved range and its own object handles, a request without
/// SKIP_SCRUBBER (stock UVM's request sets no flag but CC_SECURE, nv_gpu_ops.c:6122-6130), `UVM_OWNED`
/// (nv_gpu_ops.c:6193-6196), `GP100_UVM_SW` under the channel (:6279-6290), and a channel buffer of its own.
const SECOND: Spec = Spec {
    handles: Handles {
        client: kernel_client::UVM,
        device: 0xcaf0_0020,
        subdevice: 0xcaf0_0021,
        group: 0xcaf0_0022,
        vaspace: 0xbaba_0060,
        channel: 0xbaba_0061,
        copy: 0xbaba_0062,
        error_notifier: 0xbaba_0063,
        userd: 0xbaba_0064,
    },
    request_flags: 0,
    uvm_owned: true,
    extra: Some(Extra {
        handle: 0xbaba_0065,
        class: CLASS_UVM_SW,
    }),
    geometry: Geometry {
        pb_va: 0x1_3000_0000,
        notifier_va: 0x1_3040_0000,
        channel_pages: 0x200,
        channel_size: 0x20_0000,
        gpfifo_offset: 0x1f_0000,
        gpfifo_entries: 1024,
        notifier_size: 0x30,
        zero_word: None,
    },
};

const CE: u32 = 3;
const MEMORY: ChannelMemory = ChannelMemory {
    chid: 2,
    tsg: 2,
    inst: 0x5_ff30_0000,
    userd: 0x5_ff30_1000,
    mthd: 0x1_2347_0000,
    mthd_size: 0x3000,
    notifier: 0x1_2348_0000,
    process_id: 4242,
};

/// The parameters of `rpc` for `spec`, as the kernel layer encodes them.
fn params_of(spec: &Spec, rpc: Rpc) -> Vec<u8> {
    let mut p = vec![0u8; rpc.params_len()];
    match rpc {
        Rpc::Client => client_params(&mut p, spec).unwrap(),
        Rpc::Device => device_params(&mut p, spec).unwrap(),
        Rpc::Subdevice => subdevice_params(&mut p).unwrap(),
        Rpc::VaSpace => vaspace_params(&mut p).unwrap(),
        Rpc::ServerPdes => {
            let root = 0x5_ff31_0000u64;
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
            channel_params(&mut p, &mut request, CE, &MEMORY, spec).unwrap();
        }
        Rpc::Extra => {}
        Rpc::Copy => copy_params(&mut p, CE).unwrap(),
        Rpc::Schedule => p.copy_from_slice(&ce_utils::GPFIFO_SCHEDULE_PARAMS),
    }
    p
}

/// `rpc` of `spec` on the wire: (function, payload).
fn wire(spec: &Spec, rpc: Rpc) -> (u32, Vec<u8>) {
    let params = params_of(spec, rpc);
    let (client, a, b, class) = rpc.header_of(spec, ce_utils::AMPERE_DMA_COPY_B);
    let mut out = vec![0u8; RM_ALLOC_HEADER_BYTES.max(32) + params.len() + 32];
    if rpc.control() {
        let n = RmControlHeader {
            client,
            object: a,
            cmd: b,
            status: 0,
            params_size: params.len() as u32,
        }
        .encode(&params, &mut out)
        .unwrap();
        out.truncate(n);
        (func::GSP_RM_CONTROL, out)
    } else {
        let n = RmAllocHeader {
            client,
            parent: a,
            object: b,
            class,
            status: 0,
            params_size: params.len() as u32,
        }
        .encode(&params, &mut out)
        .unwrap();
        out.truncate(n);
        (func::GSP_RM_ALLOC, out)
    }
}

/// Every RPC of `spec` through the fake GSP-RM's linked queues, all accepted: what GSP-RM got, and the build's flags.
fn build_over_fake_gsp(spec: &Spec) -> (Vec<(u32, Vec<u8>)>, Build) {
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    let mut b = Build::default();
    for rpc in Rpc::order(spec) {
        let (function, payload) = wire(spec, rpc);
        b.sending(rpc);
        let (h, bytes) = host.rpc(function, &payload, 8).unwrap();
        // the layer's RM status: the RPC result, else the status embedded in the reply
        let reply = host.reply_payload(bytes);
        let st = match (h.rpc_result, function) {
            (0, func::GSP_RM_ALLOC) => rd(reply, 0x10),
            (0, _) => rd(reply, 0x0c),
            (r, _) => r,
        };
        assert!(b.answered(rpc, Ok(st)), "{rpc:?} {st:#x}");
    }
    gsp.assert_balanced();
    let sent = gsp
        .requests()
        .into_iter()
        .map(|r| (r.function, r.payload))
        .collect();
    (sent, b)
}

/// The scrubber's spec yields exactly its old order, handles and step numbers: no object under the channel.
#[test]
fn the_scrub_spec_is_the_old_sequence() {
    let order: Vec<Rpc> = Rpc::order(&SCRUB).collect();
    assert_eq!(order, Rpc::ORDER);
    for rpc in Rpc::ORDER {
        assert_eq!(
            rpc.header_of(&SCRUB, ce_utils::AMPERE_DMA_COPY_B),
            rpc.header(ce_utils::AMPERE_DMA_COPY_B)
        );
    }
    let steps: Vec<u32> = order.iter().map(|r| r.step() as u32).collect();
    assert_eq!(steps, [7, 8, 9, 10, 11, 13, 14, 15]);
    assert_eq!(Step::SelfTest as u32, 17);
    assert_eq!(
        Step::Extra as u32,
        18,
        "a new step number, after the scrubber's"
    );
    assert!(!SCRUB.uvm_owned && SCRUB.extra.is_none());
    assert_eq!(SCRUB.request_flags, OS04_FLAGS_CHANNEL_SKIP_SCRUBBER);
    assert_eq!(SCRUB.geometry.zero_word, Some(ce_utils::SEMA_OFFSET));
    assert_eq!(SCRUB.geometry.channel_size, ce_utils::CHANNEL_SIZE);
    // the generic encoders give the scrubber's wrappers byte for byte
    let mut a = [0xa5u8; channel_620::SIZE];
    let mut b = [0x5au8; channel_620::SIZE];
    let (mut ra, mut rb) = (
        [0u8; channel_620::REQUEST_MIN],
        [0u8; channel_620::REQUEST_MIN],
    );
    scrub_channel::encode_channel(&mut a, &mut ra, 2, &MEMORY).unwrap();
    channel_params(&mut b, &mut rb, 2, &MEMORY, &SCRUB).unwrap();
    assert_eq!((a, ra), (b, rb));
}

/// A second spec sends the same sequence with its own handles, plus its object under the channel between the
/// channel and the copy object, with no parameters, and its channel marked UVM_OWNED.
#[test]
fn a_second_spec_sends_its_own_handles_and_the_object_under_its_channel() {
    let order: Vec<Rpc> = Rpc::order(&SECOND).collect();
    assert_eq!(order, Rpc::ALL);
    let headers: Vec<_> = order
        .iter()
        .map(|r| (r.control(), r.header_of(&SECOND, 0xc7b5), r.params_len()))
        .collect();
    assert_eq!(
        headers,
        [
            (false, (0xc1e0_f003, 0, 0xc1e0_f003, 0), 120),
            (false, (0xc1e0_f003, 0xc1e0_f003, 0xcaf0_0020, 0x80), 0x38),
            (false, (0xc1e0_f003, 0xcaf0_0020, 0xcaf0_0021, 0x2080), 4),
            (false, (0xc1e0_f003, 0xcaf0_0020, 0xbaba_0060, 0x90f1), 0x38),
            (true, (0xc1e0_f003, 0xbaba_0060, 0x90f1_0106, 0), 0xb8),
            (false, (0xc1e0_f003, 0xcaf0_0020, 0xbaba_0061, 0xc56f), 376),
            (false, (0xc1e0_f003, 0xbaba_0061, 0xbaba_0065, 0xc076), 0),
            (false, (0xc1e0_f003, 0xbaba_0061, 0xbaba_0062, 0xc7b5), 8),
            (true, (0xc1e0_f003, 0xbaba_0061, 0xa06f_0103, 0), 3),
        ]
    );
    let (sent, b) = build_over_fake_gsp(&SECOND);
    let expected: Vec<_> = Rpc::order(&SECOND).map(|r| wire(&SECOND, r)).collect();
    assert_eq!(sent, expected);
    assert_eq!((b.client, b.channel), (true, true));
    let a = RM_ALLOC_HEADER_BYTES;
    // the client and the device share
    assert_eq!(
        (rd(&sent[0].1, a), rd(&sent[0].1, a + 4)),
        (kernel_client::UVM, KERNEL_PID)
    );
    assert_eq!(rd(&sent[1].1, a + 4), kernel_client::UVM, "hClientShare");
    // the channel: its handles, entries, flags and geometry; UVM_OWNED with kernel privilege
    let ch = &sent[5].1[a..];
    assert_eq!(rd(ch, channel_620::H_OBJECT_ERROR), 0xbaba_0063);
    assert_eq!(rd(ch, channel_620::H_VA_SPACE), 0xbaba_0060);
    assert_eq!(rd(ch, channel_620::H_USERD_MEMORY), 0xbaba_0064);
    assert_eq!(rd(ch, channel_620::H_PHYS_CHANNEL_GROUP), 0xcaf0_0022);
    assert_eq!(rd(ch, channel_620::GPFIFO_ENTRIES), 1024);
    assert_eq!(
        u64::from(rd(ch, channel_620::GPFIFO_OFFSET))
            | u64::from(rd(ch, channel_620::GPFIFO_OFFSET + 4)) << 32,
        0x1_301f_0000
    );
    assert_eq!(
        rd(ch, channel_620::FLAGS) & OS04_FLAGS_CHANNEL_SKIP_SCRUBBER,
        0
    );
    let internal = rd(ch, channel_620::INTERNAL_FLAGS);
    assert_eq!(internal & 3, gsp_objects::PRIVILEGE_KERNEL);
    assert_eq!(
        internal & INTERNAL_FLAGS_UVM_OWNED,
        INTERNAL_FLAGS_UVM_OWNED
    );
    assert_eq!(rd(ch, channel_620::ERROR_NOTIFIER_MEM + 8), 0x30);
    // the object under the channel: an alloc with no parameters
    assert_eq!(sent[6].0, func::GSP_RM_ALLOC);
    assert_eq!(sent[6].1.len(), a, "header only");
    assert_eq!(rd(&sent[6].1, 0x14), 0, "paramsSize 0");
    assert_eq!(rd(&sent[6].1, 0x0c), CLASS_UVM_SW);
    // the copy object on the second spec's CE
    assert_eq!((rd(&sent[7].1, a), rd(&sent[7].1, a + 4)), (1, 0x0c));
}

/// UVM_OWNED changes the channel's internalFlags bit 7 and nothing else.
#[test]
fn uvm_owned_sets_only_its_internal_flag() {
    let owned = SECOND;
    let plain = Spec {
        uvm_owned: false,
        ..SECOND
    };
    let (mut a, mut b) = ([0u8; channel_620::SIZE], [0u8; channel_620::SIZE]);
    let (mut ra, mut rb) = (
        [0u8; channel_620::REQUEST_MIN],
        [0u8; channel_620::REQUEST_MIN],
    );
    channel_params(&mut a, &mut ra, CE, &MEMORY, &owned).unwrap();
    channel_params(&mut b, &mut rb, CE, &MEMORY, &plain).unwrap();
    assert_eq!(
        ra, rb,
        "the request is the client's and carries no internal flag"
    );
    let at = channel_620::INTERNAL_FLAGS;
    assert_eq!(rd(&a, at), rd(&b, at) | INTERNAL_FLAGS_UVM_OWNED);
    assert_eq!(rd(&b, at) & INTERNAL_FLAGS_UVM_OWNED, 0);
    a[at..at + 4].copy_from_slice(&rd(&b, at).to_le_bytes());
    assert_eq!(a, b);
}

/// A spec without an object under its channel never sends [`Rpc::Extra`]; its header is the empty one.
#[test]
fn no_extra_means_no_extra_rpc() {
    assert!(Rpc::order(&SCRUB).all(|r| r != Rpc::Extra));
    assert_eq!(
        Rpc::Extra.header_of(&SCRUB, 0xc7b5),
        (
            scrub_channel::handle::CLIENT,
            scrub_channel::handle::CHANNEL,
            0,
            0
        )
    );
    assert_eq!(Rpc::Extra.params_len(), 0);
    assert!(!Rpc::Extra.control());
}

/// The kernel side's client range holds every kernel client, each once, and never an RM API client's handle.
#[test]
fn kernel_clients_are_distinct_and_reserved() {
    let all = [
        kernel_client::GOLDEN,
        kernel_client::SCRUB,
        kernel_client::UVM,
    ];
    for (i, &h) in all.iter().enumerate() {
        assert!(kernel_client::contains(h), "{h:#x}");
        assert!(all[i + 1..].iter().all(|&o| o != h), "{h:#x} twice");
        assert_ne!(h >> 16, 0xc1d0, "an RM API client's range");
    }
    assert_eq!(scrub_channel::handle::CLIENT, kernel_client::SCRUB);
    assert!(!kernel_client::contains(0xc1d0_0001));
    assert!(!kernel_client::contains(0xc1e0_0002));
    assert!(!kernel_client::contains(kernel_client::LAST + 1));
    // the second spec's objects stay out of the scrubber's
    let h = SCRUB.handles;
    let s = SECOND.handles;
    let ours = [
        h.device,
        h.subdevice,
        h.group,
        h.vaspace,
        h.channel,
        h.copy,
        h.error_notifier,
        h.userd,
    ];
    for x in [
        s.device,
        s.subdevice,
        s.group,
        s.vaspace,
        s.channel,
        s.copy,
        s.error_notifier,
        s.userd,
    ] {
        assert!(!ours.contains(&x), "{x:#x}");
    }
}
