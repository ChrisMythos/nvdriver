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

/// The second kernel channel: the UVM channel of managed plan S2 step B (`uvm_channel::SPEC`): its own client from
/// the reserved range and its own object handles, a request without SKIP_SCRUBBER (stock UVM's request sets no flag
/// but CC_SECURE, nv_gpu_ops.c:6122-6130), `UVM_OWNED` (nv_gpu_ops.c:6192-6196), `GP100_UVM_SW` under the channel
/// (:6279-6290), and a channel buffer of its own.
const SECOND: Spec = crate::gpu::uvm_channel::SPEC;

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
    userd_sysmem: false,
};

/// The parameters of `rpc` for `spec` on copy engine `ce` with the channel memory `m`, as the kernel layer encodes
/// them.
fn params_with(spec: &Spec, rpc: Rpc, ce: u32, m: &ChannelMemory) -> Vec<u8> {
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
            channel_params(&mut p, &mut request, ce, m, spec).unwrap();
        }
        Rpc::Extra => {}
        Rpc::Copy => copy_params(&mut p, ce).unwrap(),
        Rpc::Schedule => p.copy_from_slice(&ce_utils::GPFIFO_SCHEDULE_PARAMS),
    }
    p
}

/// `rpc` of `spec` on the wire: (function, payload).
fn wire(spec: &Spec, rpc: Rpc) -> (u32, Vec<u8>) {
    wire_with(spec, rpc, CE, &MEMORY)
}

/// [`wire`] on copy engine `ce` with the channel memory `m`.
fn wire_with(spec: &Spec, rpc: Rpc, ce: u32, m: &ChannelMemory) -> (u32, Vec<u8>) {
    let params = params_with(spec, rpc, ce, m);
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
    let b = send_all(&mut host, spec, CE, &MEMORY);
    gsp.assert_balanced();
    let sent = gsp
        .requests()
        .into_iter()
        .map(|r| (r.function, r.payload))
        .collect();
    (sent, b)
}

/// Every RPC of `spec` on copy engine `ce` with memory `m` through `host`, each accepted; the build's flags.
fn send_all(host: &mut Host, spec: &Spec, ce: u32, m: &ChannelMemory) -> Build {
    let mut b = Build::default();
    for rpc in Rpc::order(spec) {
        let (function, payload) = wire_with(spec, rpc, ce, m);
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
    b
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
        0x1_3010_0000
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

/// The scrubber's and the UVM channel's RPCs sent one after the other on one fake GSP-RM, as a session with
/// `r620_scrub_ce` >= 1 and `uvm_r620_kchan` >= 1 would send them.
///
/// What it checks, independently of the encoders: the CE picks (`select_scrub_ce` gives CE2, the UVM channel's pick
/// away from it CE3) and, decoded from the wire, every message's client, the two channels' ChIDs, engine types,
/// channel groups, USERD placement (FBMEM UNCACHED, SYSMEM CACHED), SKIP_SCRUBBER, PRIVILEGED, UVM_OWNED and the C076
/// class. What it does not prove: the fake GSP-RM accepts every RPC and has no handle or ChID semantics (so the
/// accepted-build flags and the wire-for-wire comparison only pin the sequence `wire_with` encodes); the ChIDs come
/// from `kernel_chid` over a local table in an assumed build order (scrubber at the first device open, UVM channel at
/// the first UVM registration, then the golden context), and the TSG ids are literals. Which ChIDs the kernel really
/// takes, and that a rebuild gets the same one, are hardware expectations.
#[test]
fn scrubber_and_uvm_channel_coexist() {
    use crate::gpu::ce_utils::select_scrub_ce;
    use crate::gpu::gsp_objects::{kernel_chid, DeviceInfoEngine};
    use crate::gpu::uvm_channel::{self as uc, CeCaps};
    let engine = |t: u32, runlist: u32, pbdma: u32| DeviceInfoEngine {
        rm_engine_type: t,
        runlist,
        pbdma: [pbdma, 0],
        num_pbdmas: 1,
        ..DeviceInfoEngine::default()
    };
    // AD102: GR0 with its GRCEs CE0/CE1 on runlist 0, CE2 and CE3 async, CE4 hidden (`engine_exposed`)
    let gr0 = DeviceInfoEngine {
        rm_engine_type: 1,
        runlist: 0,
        pbdma: [0, 1],
        num_pbdmas: 2,
        ..DeviceInfoEngine::default()
    };
    let engines = [
        gr0,
        engine(0x09, 0, 0),
        engine(0x0a, 0, 1),
        engine(0x0b, 1, 6),
        engine(0x0c, 2, 7),
        engine(0x0d, 3, 8),
    ];
    let exposed = |t: u32| t != 0x26 && t != 0x0d;
    let scrub_ce = select_scrub_ce(&engines, exposed).unwrap();
    assert_eq!(scrub_ce, 2);
    // GSP-RM's caps of the exposed CEs (test values): the GRCEs flagged, every CE with system memory and P2P
    let mut caps = [CeCaps::default(); uc::COPY_ENGINE_COUNT_MAX];
    for e in engines
        .iter()
        .filter(|e| gsp_objects::is_copy_engine(e.rm_engine_type) && exposed(e.rm_engine_type))
    {
        let i = (e.rm_engine_type - 9) as usize;
        let grce = gsp_objects::ce_is_grce(&engines, e.rm_engine_type);
        caps[i] = CeCaps::from_rm([0x60 | u8::from(grce), 0], 1 << i);
    }
    assert!(uc::ces_validate(&caps));
    let uvm_ce = uc::uvm_channel_ce(&caps, &uc::pick_ces(&caps), Some(scrub_ce)).unwrap();
    assert_eq!(uvm_ce, 3);
    // kernel ChIDs in build order: the scrubber, the UVM channel, then the golden context
    let mut used = [false; 8];
    let take = |used: &mut [bool; 8]| {
        let c = kernel_chid(|c| used[c as usize]).unwrap();
        used[c as usize] = true;
        c
    };
    let (scrub_chid, uvm_chid, golden_chid) = (take(&mut used), take(&mut used), take(&mut used));
    assert_eq!((scrub_chid, uvm_chid, golden_chid), (1, 2, 3));
    let scrub_mem = ChannelMemory {
        chid: scrub_chid,
        tsg: 1,
        ..MEMORY
    };
    let uvm_mem = ChannelMemory {
        chid: uvm_chid,
        tsg: 2,
        inst: 0x5_ff30_0000,
        userd: 0x7_f000,
        userd_sysmem: true,
        notifier: 0x1_2349_0000,
        ..MEMORY
    };
    let gsp = FakeGsp::new();
    let mut host = Host::new(&gsp);
    let sb = send_all(&mut host, &SCRUB, scrub_ce, &scrub_mem);
    let ub = send_all(&mut host, &SECOND, uvm_ce, &uvm_mem);
    gsp.assert_balanced();
    assert!(sb.client && sb.channel && ub.client && ub.channel);
    let sent: Vec<(u32, Vec<u8>)> = gsp
        .requests()
        .into_iter()
        .map(|r| (r.function, r.payload))
        .collect();
    let expected: Vec<_> = Rpc::order(&SCRUB)
        .map(|r| wire_with(&SCRUB, r, scrub_ce, &scrub_mem))
        .chain(Rpc::order(&SECOND).map(|r| wire_with(&SECOND, r, uvm_ce, &uvm_mem)))
        .collect();
    assert_eq!(sent, expected);
    assert_eq!(sent.len(), 8 + 9);
    // every message names its own client
    for (i, (_, p)) in sent.iter().enumerate() {
        let want = if i < 8 {
            kernel_client::SCRUB
        } else {
            kernel_client::UVM
        };
        assert_eq!(rd(p, 0), want, "message {i}");
    }
    // the channels: their ChIDs, CEs, groups, USERD placement, flags
    let a = RM_ALLOC_HEADER_BYTES;
    let (sc, uc_) = (&sent[5].1[a..], &sent[8 + 5].1[a..]);
    // the ChID rides in the flags' USERD index (encode_channel_alloc_620)
    let chid = |c: &[u8]| {
        let f = rd(c, channel_620::FLAGS);
        (f >> 8 & 7) + 8 * (f >> 12 & 0x1ff)
    };
    assert_eq!((chid(sc), chid(uc_)), (1, 2));
    assert_eq!(
        (
            rd(sc, channel_620::ENGINE_TYPE),
            rd(uc_, channel_620::ENGINE_TYPE)
        ),
        (0x0b, 0x0c)
    );
    assert_eq!(
        (
            rd(sc, channel_620::H_PHYS_CHANNEL_GROUP),
            rd(uc_, channel_620::H_PHYS_CHANNEL_GROUP)
        ),
        (0xcaf0_0012, 0xcaf0_0022)
    );
    // USERD: the scrubber's FBMEM UNCACHED, the UVM channel's SYSMEM CACHED at its DMA address
    let userd = |c: &[u8]| {
        (
            u64::from(rd(c, channel_620::USERD_MEM))
                | u64::from(rd(c, channel_620::USERD_MEM + 4)) << 32,
            rd(c, channel_620::USERD_MEM + 8),
            rd(c, channel_620::USERD_MEM + 16),
            rd(c, channel_620::USERD_MEM + 20),
        )
    };
    assert_eq!(
        userd(sc),
        (
            MEMORY.userd,
            USERD_BYTES as u32,
            ADDR_FBMEM,
            MEMORY_UNCACHED
        )
    );
    assert_eq!(
        userd(uc_),
        (0x7_f000, USERD_BYTES as u32, ADDR_SYSMEM, MEMORY_CACHED)
    );
    assert_ne!(
        rd(sc, channel_620::FLAGS) & OS04_FLAGS_CHANNEL_SKIP_SCRUBBER,
        0
    );
    assert_eq!(
        rd(uc_, channel_620::FLAGS) & OS04_FLAGS_CHANNEL_SKIP_SCRUBBER,
        0
    );
    let privileged = gsp_objects::OS04_FLAGS_PRIVILEGED_CHANNEL;
    assert_eq!(rd(uc_, channel_620::FLAGS) & privileged, privileged);
    let internal = |c: &[u8]| rd(c, channel_620::INTERNAL_FLAGS);
    assert_eq!(internal(sc) & INTERNAL_FLAGS_UVM_OWNED, 0);
    assert_eq!(
        internal(uc_) & INTERNAL_FLAGS_UVM_OWNED,
        INTERNAL_FLAGS_UVM_OWNED
    );
    // the copy objects on their CEs, the GP100_UVM_SW object only under the UVM channel
    assert_eq!(rd(&sent[6].1, a + 4), 0x0b);
    assert_eq!(rd(&sent[8 + 7].1, a + 4), 0x0c);
    assert_eq!(rd(&sent[8 + 6].1, 0x0c), CLASS_UVM_SW);
    assert!(sent[..8].iter().all(|(_, p)| rd(p, 0x0c) != CLASS_UVM_SW));
}

/// The USERD memory descriptor follows `userd_sysmem` and nothing else changes in the channel's parameters.
#[test]
fn sysmem_userd_changes_only_the_userd_descriptor() {
    let vid = MEMORY;
    let sys = ChannelMemory {
        userd_sysmem: true,
        ..MEMORY
    };
    let (mut a, mut b) = ([0u8; channel_620::SIZE], [0u8; channel_620::SIZE]);
    let (mut ra, mut rb) = (
        [0u8; channel_620::REQUEST_MIN],
        [0u8; channel_620::REQUEST_MIN],
    );
    channel_params(&mut a, &mut ra, CE, &vid, &SECOND).unwrap();
    channel_params(&mut b, &mut rb, CE, &sys, &SECOND).unwrap();
    assert_eq!(ra, rb);
    let at = channel_620::USERD_MEM;
    assert_eq!(rd(&a, at + 16), ADDR_FBMEM);
    assert_eq!(rd(&b, at + 16), ADDR_SYSMEM);
    assert_eq!(rd(&a, at + 20), MEMORY_UNCACHED);
    assert_eq!(rd(&b, at + 20), MEMORY_CACHED);
    let mut patched = a;
    patched[at + 16..at + 24].copy_from_slice(&b[at + 16..at + 24]);
    assert_eq!(patched, b);
}

/// An idle channel's destroy frees its ids with the client once GSP-RM confirmed the free; a failed build keeps them
/// whenever GSP-RM may have had the channel.
#[test]
fn idle_release_frees_the_ids_after_a_confirmed_free() {
    let built = Build {
        client: true,
        channel: true,
    };
    assert_eq!(
        built.release_idle(true),
        Release {
            free_client: true,
            buffers: true,
            channel_ids: true
        }
    );
    assert_eq!(
        built.release_idle(false),
        Release {
            free_client: true,
            buffers: false,
            channel_ids: false
        }
    );
    assert!(
        !built.release(true).channel_ids,
        "the failure policy keeps them"
    );
    assert_eq!(
        Build::default().release_idle(false),
        Release {
            free_client: false,
            buffers: true,
            channel_ids: true
        }
    );
}
