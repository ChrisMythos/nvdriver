//! Offline robustness harness for the RM control surface (no GPU, no module).
//!
//! Drives `NV_ESC_RM_CONTROL` through the real node (`prepare` + `execute`, the way the OS
//! adapter does) for every exported control method on a client, a device, a subdevice and
//! a BinaryApi object of a modelled GV100, with boundary and random parameter blocks.
//! Checks: no panic, a defined NV_STATUS, deterministic transcript for the same seed.
//! Iterations: `NV_RS_FUZZ_ITERS` (random payloads per case, default 2).
use super::client::UserWrites;
use super::control_table::METHODS;
use super::escape;
use super::gpu::*;
use super::node::{Call, ControlNode, Step, MAX_PARAMS};
use super::server::Caller;
use super::status;
use super::system::Gpu;
use nv_rs_abi::{CardInfo, PciInfo};
extern crate std;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::{boxed::Box, format, string::String, vec, vec::Vec};

type Node = ControlNode<8, 64>;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn fill(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let bytes = self.next().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}

fn iters() -> usize {
    std::env::var("NV_RS_FUZZ_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn v100() -> Gpu {
    Gpu {
        card: CardInfo {
            valid: 0,
            pci_info: PciInfo {
                domain: 0,
                bus: 0xb3,
                slot: 0,
                function: 0,
                vendor_id: 0x10de,
                device_id: 0x1db5,
            },
            gpu_id: 0xb300,
            interrupt_line: 0xd3,
            reg_address: 0xa900_0000,
            reg_size: 0x100_0000,
            fb_address: 0x3870_0000_0000,
            fb_size: 0x4_0000_0000,
            minor_number: 0,
            dev_name: [0; 10],
        },
        extra: 0,
        excluded: false,
        attached: None,
        facts: Some(GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0x1249_10de, 0xa1)),
        opens: 0,
    }
}

fn who() -> Caller {
    Caller {
        owner: 0x1000,
        pid: 0,
        admin: true,
        gpu_access: 1,
        pinned: false,
    }
}

fn alloc(node: &mut Node, parent: u32, class: u32, params: &[u8]) -> u32 {
    let mut request = [0u8; 0x30];
    request[0..4].copy_from_slice(&0xc1d0_0000u32.to_le_bytes());
    request[4..8].copy_from_slice(&parent.to_le_bytes());
    request[12..16].copy_from_slice(&class.to_le_bytes());
    request[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    let call = Call {
        caller: who(),
        escape: escape::RM_ALLOC,
        control_node: true,
    };
    let mut params = params.to_vec();
    if let Step::Copy { len, .. } = node.prepare(&call, &mut request) {
        params.resize(params.len().max(len), 0);
        node.execute(
            &call,
            &mut request,
            &mut params[..len],
            &mut UserWrites::default(),
        );
    }
    assert_eq!(word(&request, 40), 0, "alloc class {class:#x}");
    word(&request, 8)
}

/// A node with a client, a device, a subdevice and a BinaryApi object; returns the handles.
fn setup() -> (Box<Node>, [u32; 4]) {
    let mut node = Box::new(Node::new());
    node.gpus.add(v100()).unwrap();
    node.gpu_open(0).unwrap();
    let client = alloc(&mut node, 0, 0x41, &[]);
    let mut block = [0u8; 56];
    block[4..8].copy_from_slice(&client.to_le_bytes());
    block[48] = 2;
    let device = alloc(&mut node, client, CLASS_DEVICE, &block);
    let sub = alloc(&mut node, device, CLASS_SUBDEVICE, &[0; 4]);
    let bin = alloc(&mut node, sub, CLASS_BINARY_API, &[0; 4]);
    (node, [client, device, sub, bin])
}

/// One RM_CONTROL escape. Returns (escape result, status, params after).
#[allow(clippy::too_many_arguments)]
fn control(
    node: &mut Node,
    client: u32,
    object: u32,
    cmd: u32,
    flags: u32,
    size: u32,
    nonnull: bool,
    payload: &[u8],
) -> (i32, u32, Vec<u8>) {
    let mut top = [0u8; 0x20];
    top[0..4].copy_from_slice(&client.to_le_bytes());
    top[4..8].copy_from_slice(&object.to_le_bytes());
    top[8..12].copy_from_slice(&cmd.to_le_bytes());
    top[12..16].copy_from_slice(&flags.to_le_bytes());
    top[16..24].copy_from_slice(
        &u64::from(nonnull)
            .wrapping_mul(0x7000_0000_1000)
            .to_le_bytes(),
    );
    top[24..28].copy_from_slice(&size.to_le_bytes());
    let call = Call {
        caller: who(),
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    let mut params = Vec::new();
    let result = match node.prepare(&call, &mut top) {
        Step::Finish(r) => r,
        Step::Copy { len, .. } => {
            assert!(len <= MAX_PARAMS, "copy plan {len:#x} above the cap");
            params = payload.to_vec();
            params.resize(len, 0);
            let mut writes = UserWrites::default();
            let r = node.execute(&call, &mut top, &mut params[..len], &mut writes);
            assert!(writes.count <= writes.writes.len());
            r
        }
    };
    (result, word(&top, 28), params)
}

fn defined(status: u32) -> bool {
    status < 0x80 || (0x1_0000..0x2_0000).contains(&status) || status == status::UNKNOWN_ESCAPE.0
}

fn fnv(hash: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *hash = (*hash ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3);
    }
}

/// Runs every case once; returns (transcript hash, failures).
fn sweep(seed: u64, iterations: usize) -> (u64, Vec<String>) {
    let (mut node, objects) = setup();
    let mut rng = Rng(seed);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut failures = Vec::new();
    let mut commands: Vec<(u32, u32)> = METHODS.iter().map(|m| (m.id, m.param_size)).collect();
    commands.dedup();
    // Commands outside the table too (unknown, null, deprecated converters).
    commands.extend([
        (0, 0),
        (0x101, 40),
        (0x80_1b01, 16),
        (0x2080_1802, 16),
        (0xdead_beef, 8),
    ]);
    for (cmd, declared) in commands {
        for (index, &object) in objects.iter().enumerate() {
            let declared = declared as usize;
            let mut sizes = vec![declared, 0, declared.saturating_sub(1), declared + 1];
            sizes.push(MAX_PARAMS + 1);
            sizes.dedup();
            for size in sizes {
                for round in 0..=iterations {
                    let mut payload = vec![0u8; size.min(MAX_PARAMS)];
                    match round {
                        0 => {}
                        1 => payload.fill(0xff),
                        _ => rng.fill(&mut payload),
                    }
                    let nonnull = size != 0 || rng.next().is_multiple_of(8);
                    let flags = if rng.next().is_multiple_of(16) {
                        rng.next() as u32
                    } else {
                        0
                    };
                    let outcome = catch_unwind(AssertUnwindSafe(|| {
                        control(
                            &mut node,
                            objects[0],
                            object,
                            cmd,
                            flags,
                            size as u32,
                            nonnull,
                            &payload,
                        )
                    }));
                    match outcome {
                        Ok((result, st, out)) => {
                            if !defined(st) {
                                failures.push(format!(
                                    "{cmd:#x} obj{index} size {size}: status {st:#x}"
                                ));
                            }
                            fnv(&mut hash, &result.to_le_bytes());
                            fnv(&mut hash, &st.to_le_bytes());
                            fnv(&mut hash, &out);
                        }
                        Err(_) => failures.push(format!(
                            "{cmd:#x} obj{index} size {size} round {round} flags {flags:#x}: PANIC"
                        )),
                    }
                }
            }
        }
    }
    (hash, failures)
}

#[test]
fn fuzz_control_never_panics_and_is_deterministic() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let first = sweep(0x9e37_79b9_7f4a_7c15, iters());
    let second = sweep(0x9e37_79b9_7f4a_7c15, iters());
    std::panic::set_hook(prev);
    assert!(
        first.1.is_empty(),
        "{} failures:\n{}",
        first.1.len(),
        first.1.join("\n")
    );
    assert_eq!(first.0, second.0, "same seed, different transcript");
}

#[test]
fn fuzz_wrong_buffer_length_is_rejected() {
    // The adapter always copies what `prepare` asked for; a block of another length must
    // end in INVALID_ARGUMENT, never an out-of-range slice.
    let (mut node, objects) = setup();
    let call = Call {
        caller: who(),
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    let mut rng = Rng(7);
    for m in METHODS
        .iter()
        .filter(|m| m.param_size > 0 && (m.param_size as usize) < 4096)
    {
        for len in [
            0usize,
            1,
            m.param_size as usize - 1,
            m.param_size as usize + 1,
        ] {
            if len == m.param_size as usize {
                continue; // a 1-byte method: length 1 is the right one
            }
            let mut top = [0u8; 0x20];
            top[0..4].copy_from_slice(&objects[0].to_le_bytes());
            top[4..8].copy_from_slice(&objects[2].to_le_bytes());
            top[8..12].copy_from_slice(&m.id.to_le_bytes());
            top[16..24].copy_from_slice(&0x7000_0000_1000u64.to_le_bytes());
            top[24..28].copy_from_slice(&m.param_size.to_le_bytes());
            let mut params = vec![0u8; len];
            rng.fill(&mut params);
            let r = catch_unwind(AssertUnwindSafe(|| {
                node.execute(&call, &mut top, &mut params, &mut UserWrites::default())
            }));
            assert!(r.is_ok(), "{:#x} len {len} panicked", m.id);
            assert_eq!(
                word(&top, 28),
                status::INVALID_ARGUMENT.0,
                "{:#x} len {len}",
                m.id
            );
        }
    }
}

#[test]
fn fuzz_repeated_calls_are_stable() {
    let (mut node, objects) = setup();
    let mut rng = Rng(99);
    for m in METHODS
        .iter()
        .filter(|m| (m.param_size as usize) < 512)
        .take(400)
    {
        let mut payload = vec![0u8; m.param_size as usize];
        rng.fill(&mut payload);
        let mut seen = Vec::new();
        for _ in 0..3 {
            seen.push(control(
                &mut node,
                objects[0],
                objects[2],
                m.id,
                0,
                m.param_size,
                m.param_size != 0,
                &payload,
            ));
        }
        // Statuses never flip between repeats of a read-only query (state-changing
        // commands may legitimately move from OK to a refusal, but not back).
        if seen[1] == seen[2] {
            continue;
        }
        assert!(
            seen[1].1 == 0 || seen[2].1 != 0,
            "{:#x}: status regained OK after refusal",
            m.id
        );
    }
}

#[test]
fn fuzz_oversized_plan_is_capped() {
    let (mut node, objects) = setup();
    for size in [
        MAX_PARAMS as u32,
        MAX_PARAMS as u32 + 1,
        u32::MAX,
        0x8000_0000,
    ] {
        let (_, st, params) = control(
            &mut node,
            objects[0],
            objects[2],
            0xdead_beef,
            0,
            size,
            true,
            &[],
        );
        assert!(defined(st));
        assert!(params.len() <= MAX_PARAMS);
    }
}

/// The video memory table under random grants, dups, export pins, unpins, UVM mapping pins (taken, shared, put) and
/// frees (with and without the stale-TLB quarantine), on two GPUs: a granted extent never overlaps a live object, an
/// export pin or a UVM pin of its GPU (VRAM scrub plan S1: an export pin keeps its frames, `Table::release_backing`
/// is the one release path; S5: a UVM external mapping keeps its frames until its last piece goes).
mod video_table {
    use super::super::memory::{self, Backing, Extent, MappingContext, Object, OsMemory, OsToken};
    use super::{iters, Rng};
    use nv_rs_abi::NvStatus;
    extern crate std;
    use std::{vec, vec::Vec};

    /// No OS behind it; `video_reuse_blocked` answers `blocked`.
    struct FuzzOs {
        blocked: bool,
    }
    impl OsMemory for FuzzOs {
        fn alloc_pages(
            &mut self,
            _: u32,
            _: u64,
            _: u64,
            _: bool,
            _: u32,
            _: i32,
        ) -> Result<OsToken, NvStatus> {
            Err(super::status::NOT_SUPPORTED)
        }
        fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {}
        fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
            Err(super::status::NOT_SUPPORTED)
        }
        fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
        fn user_map(
            &mut self,
            _: OsToken,
            _: u64,
            _: u32,
            _: u64,
            _: u32,
        ) -> Result<u64, NvStatus> {
            Err(super::status::NOT_SUPPORTED)
        }
        fn user_unmap(&mut self, _: OsToken, _: u64) {}
        fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
            None
        }
        fn add_context(&mut self, _: &MappingContext) -> NvStatus {
            super::status::NOT_SUPPORTED
        }
        fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
            Err(super::status::NOT_SUPPORTED)
        }
        fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
        fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
            super::status::NOT_SUPPORTED
        }
        fn register_user_pages(
            &mut self,
            _: u32,
            _: OsToken,
            _: u64,
            _: bool,
        ) -> Result<OsToken, NvStatus> {
            Err(super::status::NOT_SUPPORTED)
        }
        fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
        fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
            super::status::NOT_SUPPORTED
        }
        fn flush_gpu_cache(&mut self, _: u32) {}
        fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
            Err(super::status::NOT_SUPPORTED)
        }
        fn unmap_video(&mut self, _: u32, _: u64) {}
        fn video_reuse_blocked(&mut self, _: u32) -> bool {
            self.blocked
        }
    }

    fn extent(backing: Backing) -> Option<Extent> {
        match backing {
            Backing::Video { offset, bytes, .. } => Some(Extent {
                base: offset,
                last: offset + bytes - 1,
            }),
            _ => None,
        }
    }

    fn overlaps(a: Extent, b: Extent) -> bool {
        a.base <= b.last && b.base <= a.last
    }

    #[test]
    fn fuzz_video_grants_never_overlap_live_objects_or_pins() {
        let region = memory::VideoRegion {
            base: 0x20_0000,
            last: 0x1000_0000 - 1,
        };
        for seed in 1..=(8 * iters() as u64) {
            let mut rng = Rng(0x5eed_0000_0000 ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let mut table: memory::Table = memory::Table::new();
            let mut os = FuzzOs { blocked: false };
            let mut pins: Vec<(u32, Backing)> = Vec::new();
            // UVM external mapping pins (scrub plan S5): pin, GPU, backing, references
            let mut uvm: Vec<(u32, u32, Backing, u32)> = Vec::new();
            let mut handle = 1u32;
            let mut grants = 0usize;
            for _ in 0..400 {
                let live: Vec<Object> = table.objects.iter().flatten().copied().collect();
                match rng.next() % 8 {
                    0 | 1 => {
                        // a grant of 4 KiB to 32 MiB at 64 KiB or 2 MiB alignment on GPU 1 or 2
                        let gpu = 1 + (rng.next() % 2) as u32;
                        let size = 0x1000 + rng.next() % 0x200_0000;
                        let align = if rng.next().is_multiple_of(2) {
                            0x1_0000u64
                        } else {
                            0x20_0000
                        };
                        let mut block = [0u8; memory::PARAMS];
                        block[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
                        block[8..12].copy_from_slice(&0x1_c101u32.to_le_bytes());
                        block[24..28].copy_from_slice(&0x1800_0000u32.to_le_bytes());
                        block[64..72].copy_from_slice(&size.to_le_bytes());
                        block[72..80].copy_from_slice(&align.to_le_bytes());
                        let Ok(granted) = table.video_alloc(gpu, &mut block, &region) else {
                            continue;
                        };
                        let new = Extent {
                            base: granted.offset,
                            last: granted.offset + granted.size - 1,
                        };
                        assert!(new.base >= region.base && new.last <= region.last);
                        for object in live.iter().filter(|o| o.gpu == gpu) {
                            if let Some(held) = extent(object.backing) {
                                assert!(
                                    !overlaps(new, held),
                                    "seed {seed}: {new:x?} overlaps object {object:x?}"
                                );
                            }
                        }
                        for &(pin_gpu, backing) in pins.iter().filter(|(g, _)| *g == gpu) {
                            if let Some(held) = extent(backing) {
                                assert!(
                                    !overlaps(new, held),
                                    "seed {seed}: {new:x?} overlaps pin {backing:x?}"
                                );
                            }
                            assert_eq!(pin_gpu, gpu);
                        }
                        for &(_, _, backing, _) in uvm.iter().filter(|entry| entry.1 == gpu) {
                            if let Some(held) = extent(backing) {
                                assert!(
                                    !overlaps(new, held),
                                    "seed {seed}: {new:x?} overlaps UVM pin {backing:x?}"
                                );
                            }
                        }
                        grants += 1;
                        handle += 1;
                        table
                            .insert(Object {
                                client: 1,
                                handle,
                                gpu,
                                size: granted.size,
                                backing: Backing::Video {
                                    offset: granted.offset,
                                    bytes: granted.size,
                                    page: granted.page,
                                    pte_kind: granted.pte_kind,
                                },
                                p2p: 0,
                                duped: false,
                            })
                            .unwrap();
                    }
                    2 if !live.is_empty() => {
                        // a dup or an import of a live object
                        let source = live[(rng.next() % live.len() as u64) as usize];
                        handle += 1;
                        table
                            .insert(Object {
                                client: 2,
                                handle,
                                duped: true,
                                ..source
                            })
                            .unwrap();
                    }
                    3 if !live.is_empty() => {
                        // an export pins a live object
                        let source = live[(rng.next() % live.len() as u64) as usize];
                        if table.pin_export(source.gpu, source.backing) {
                            pins.push((source.gpu, source.backing));
                        }
                    }
                    4 if !pins.is_empty() => {
                        // an export goes
                        let at = (rng.next() % pins.len() as u64) as usize;
                        let (gpu, backing) = pins.swap_remove(at);
                        table.unpin_export(gpu, backing);
                        os.blocked = rng.next().is_multiple_of(4);
                        let copy = Object {
                            client: 1,
                            handle: 0,
                            gpu,
                            size: extent(backing).map_or(0, |e| e.last - e.base + 1),
                            backing,
                            p2p: 0,
                            duped: false,
                        };
                        table.release_backing(&copy, &mut os);
                    }
                    5 if !live.is_empty() => {
                        // a handle is freed (rows no client owns, the quarantined ones, stay)
                        let victim = live[(rng.next() % live.len() as u64) as usize];
                        if victim.client == 0 {
                            continue;
                        }
                        let removed = table.remove(victim.client, victim.handle).unwrap();
                        os.blocked = rng.next().is_multiple_of(4);
                        table.release_backing(&removed, &mut os);
                    }
                    6 if !live.is_empty() => {
                        // UVM maps a live object (the dup of uvm_map_external.c:896-922); quarantined rows (client 0,
                        // handle 0, not unique) have no handle a client could name
                        let source = live[(rng.next() % live.len() as u64) as usize];
                        if source.client == 0 {
                            continue;
                        }
                        if let Some(pin) = table.uvm_pin(source.client, source.handle) {
                            assert!(
                                uvm.iter().all(|entry| entry.0 != pin),
                                "seed {seed}: pin reused"
                            );
                            uvm.push((pin, source.gpu, source.backing, 1));
                        }
                    }
                    7 if !uvm.is_empty() => {
                        // a hole punch shares a pin, or a mapping piece goes
                        let at = (rng.next() % uvm.len() as u64) as usize;
                        if rng.next().is_multiple_of(3) {
                            assert!(table.uvm_pin_get(uvm[at].0));
                            uvm[at].3 += 1;
                        } else {
                            os.blocked = rng.next().is_multiple_of(4);
                            assert!(table.uvm_pin_put(uvm[at].0, &mut os));
                            uvm[at].3 -= 1;
                            if uvm[at].3 == 0 {
                                uvm.swap_remove(at);
                            }
                        }
                    }
                    _ => {}
                }
                for gpu in [1, 2] {
                    assert_eq!(
                        table.uvm_pin_count(gpu),
                        uvm.iter().filter(|entry| entry.1 == gpu).count(),
                        "seed {seed}"
                    );
                }
            }
            assert!(grants > 10, "seed {seed}: only {grants} grants");
        }
    }

    use super::super::memory::{GrantZero, ScrubFailure, ScrubberState, Video, SCRUB_ITEMS};

    const FRAME: u64 = 0x1_0000;

    /// A copy-engine scrubber model for scrub-on-free (scrub plan S12), with the content of every 64 KiB frame of the
    /// region: zero, or data of an earlier owner (the session starts with data everywhere, unknown H18). A memset makes
    /// its range zero when its id completes; the CPU path at once; a client grant gets data. Failures are injected by
    /// the test.
    struct ScrubOs {
        base: u64,
        zero: Vec<bool>,
        state: ScrubberState,
        next_id: u64,
        done: u64,
        /// Submitted memsets not completed yet, and ranges a failed kick may still write at any time.
        in_flight: Vec<(u64, Extent)>,
        stuck: Vec<Extent>,
        submits: u64,
        fail_submit: Option<ScrubFailure>,
        fail_wait: bool,
    }
    impl ScrubOs {
        fn mark(&mut self, range: Extent, zero: bool) {
            let mut at = range.base;
            while at <= range.last {
                if let Some(frame) = self.zero.get_mut(((at - self.base) / FRAME) as usize) {
                    *frame = zero;
                }
                at += FRAME;
            }
        }
        fn complete(&mut self, upto: u64) {
            self.done = self.done.max(upto);
            let done = self.done;
            let (finished, left): (Vec<_>, Vec<_>) = self
                .in_flight
                .iter()
                .copied()
                .partition(|&(id, _)| id <= done);
            self.in_flight = left;
            for (_, range) in finished {
                self.mark(range, true);
            }
        }
    }
    impl OsMemory for ScrubOs {
        fn alloc_pages(
            &mut self,
            _: u32,
            _: u64,
            _: u64,
            _: bool,
            _: u32,
            _: i32,
        ) -> Result<OsToken, NvStatus> {
            Err(super::status::NOT_SUPPORTED)
        }
        fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {}
        fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
            Err(super::status::NOT_SUPPORTED)
        }
        fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
        fn user_map(
            &mut self,
            _: OsToken,
            _: u64,
            _: u32,
            _: u64,
            _: u32,
        ) -> Result<u64, NvStatus> {
            Err(super::status::NOT_SUPPORTED)
        }
        fn user_unmap(&mut self, _: OsToken, _: u64) {}
        fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
            None
        }
        fn add_context(&mut self, _: &MappingContext) -> NvStatus {
            super::status::NOT_SUPPORTED
        }
        fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
            Err(super::status::NOT_SUPPORTED)
        }
        fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
        fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
            super::status::NOT_SUPPORTED
        }
        fn register_user_pages(
            &mut self,
            _: u32,
            _: OsToken,
            _: u64,
            _: bool,
        ) -> Result<OsToken, NvStatus> {
            Err(super::status::NOT_SUPPORTED)
        }
        fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
        fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
            super::status::NOT_SUPPORTED
        }
        fn flush_gpu_cache(&mut self, _: u32) {}
        fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
            Err(super::status::NOT_SUPPORTED)
        }
        fn unmap_video(&mut self, _: u32, _: u64) {}
        fn zero_video(&mut self, _: u32, offset: u64, bytes: u64, _: u8) -> NvStatus {
            self.mark(
                Extent {
                    base: offset,
                    last: offset + bytes - 1,
                },
                true,
            );
            super::status::OK
        }
        fn vidmem_scrubber(&mut self, _: u32) -> ScrubberState {
            self.state
        }
        fn vidmem_scrub_submit(
            &mut self,
            _: u32,
            base: u64,
            size: u64,
            _: u8,
        ) -> Result<u64, ScrubFailure> {
            if self.state != ScrubberState::Valid {
                return Err(ScrubFailure::unsent(super::status::INVALID_STATE));
            }
            let range = Extent {
                base,
                last: base + size - 1,
            };
            if let Some(failure) = self.fail_submit.take() {
                self.state = ScrubberState::Invalid;
                if failure.may_write {
                    self.stuck.push(range);
                }
                return Err(failure);
            }
            self.next_id += 1;
            self.submits += 1;
            self.in_flight.push((self.next_id, range));
            Ok(self.next_id)
        }
        fn vidmem_scrub_progress(&mut self, _: u32) -> u64 {
            self.done
        }
        fn vidmem_scrub_wait(&mut self, _: u32, id: u64) -> Result<u64, NvStatus> {
            if self.fail_wait || self.state != ScrubberState::Valid {
                self.state = ScrubberState::Invalid;
                return Err(super::status::TIMEOUT);
            }
            self.complete(id);
            Ok(self.done)
        }
        fn vidmem_scrub_invalidate(&mut self, _: u32) {
            self.state = ScrubberState::Invalid;
        }
    }

    /// Scrub-on-free (scrub plan S12) under random grants, dups, frees, copy-engine progress and injected submit and
    /// wait failures (the scrubber then stays Invalid, as in the kernel): every frame a grant hands out is zero, a grant
    /// never overlaps a live object, a memset in flight or a range a failed kick may still write, every last release
    /// while the scrubber is Valid submits exactly one item, ids only grow, and the list never holds more than
    /// `MAX_SCRUB_ITEMS`.
    #[test]
    fn fuzz_scrub_on_free_hands_out_only_zeroed_frames() {
        let region = memory::VideoRegion {
            base: 0x20_0000,
            last: 0x20_0000 + 0x1000_0000 - 1,
        };
        let frames = ((region.last - region.base + 1) / FRAME) as usize;
        const GPU: u32 = 1;
        for seed in 1..=(4 * iters() as u64) {
            let mut rng = Rng(0x5c2b_0000_0000 ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let mut table: memory::Table = memory::Table::new();
            assert!(table.scrub_arm(GPU, &region));
            let mut os = ScrubOs {
                base: region.base,
                zero: vec![false; frames],
                state: ScrubberState::Valid,
                next_id: 0,
                done: 0,
                in_flight: Vec::new(),
                stuck: Vec::new(),
                submits: 0,
                fail_submit: None,
                fail_wait: false,
            };
            let mut handle = 1u32;
            let (mut grants, mut scrubbed) = (0usize, 0usize);
            for _ in 0..600 {
                let live: Vec<Object> = table.objects.iter().flatten().copied().collect();
                // rare failures; once Invalid the scrubber stays so
                os.fail_submit = rng.next().is_multiple_of(97).then(|| ScrubFailure {
                    status: super::status::TIMEOUT,
                    may_write: rng.next().is_multiple_of(2),
                });
                os.fail_wait = rng.next().is_multiple_of(89);
                match rng.next() % 6 {
                    0..=2 => {
                        let size = FRAME + rng.next() % 0x80_0000;
                        let align = if rng.next().is_multiple_of(2) {
                            FRAME
                        } else {
                            0x20_0000
                        };
                        let mut block = [0u8; memory::PARAMS];
                        block[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
                        block[8..12].copy_from_slice(&0x1_c101u32.to_le_bytes());
                        block[24..28].copy_from_slice(&0x1800_0000u32.to_le_bytes());
                        block[64..72].copy_from_slice(&size.to_le_bytes());
                        block[72..80].copy_from_slice(&align.to_le_bytes());
                        table.scrub_reap(GPU, &mut os);
                        let mut need = None;
                        let granted =
                            match table.video_alloc_need(GPU, &mut block, &region, &mut need) {
                                Ok(granted) => granted,
                                Err(super::status::NO_MEMORY) => {
                                    let Some((pages, page)) = need else {
                                        continue;
                                    };
                                    if !table.scrub_wait_for(GPU, pages, page, &mut os) {
                                        continue;
                                    }
                                    match table.video_alloc(GPU, &mut block, &region) {
                                        Ok(granted) => granted,
                                        Err(_) => continue,
                                    }
                                }
                                Err(_) => continue,
                            };
                        let new = Extent {
                            base: granted.offset,
                            last: granted.offset + granted.size - 1,
                        };
                        for object in &live {
                            if let Some(held) = extent(object.backing) {
                                assert!(
                                    !overlaps(new, held),
                                    "seed {seed}: {new:x?} over {object:x?}"
                                );
                            }
                        }
                        for &(id, range) in &os.in_flight {
                            assert!(
                                !overlaps(new, range),
                                "seed {seed}: {new:x?} over memset {id} {range:x?} in flight"
                            );
                        }
                        for &range in &os.stuck {
                            assert!(
                                !overlaps(new, range),
                                "seed {seed}: {new:x?} over {range:x?}"
                            );
                        }
                        assert!(table.reserve_slot());
                        let video = Video {
                            offset: granted.offset,
                            size: granted.size,
                            page: granted.page,
                            pte_kind: granted.pte_kind,
                        };
                        handle += 1;
                        let object = Object {
                            client: 1,
                            handle,
                            gpu: GPU,
                            size: granted.size,
                            backing: Backing::Video {
                                offset: granted.offset,
                                bytes: granted.size,
                                page: granted.page,
                                pte_kind: granted.pte_kind,
                            },
                            p2p: 0,
                            duped: false,
                        };
                        match table.zero_grant_dirty(&mut os, GPU, &video) {
                            GrantZero::Zeroed => {
                                let first = ((new.base - region.base) / FRAME) as usize;
                                let n = (granted.size / FRAME) as usize;
                                assert!(
                                    os.zero[first..first + n].iter().all(|&z| z),
                                    "seed {seed}: {new:x?} handed out with data in it"
                                );
                                table.insert(object).unwrap();
                                // the client writes its data
                                os.mark(new, false);
                                grants += 1;
                            }
                            GrantZero::Kept(_) => assert!(table.keep_video(&object)),
                            GrantZero::Refused(_) => {}
                        }
                    }
                    3 if !live.is_empty() => {
                        // a dup of a live client object
                        let source = live[(rng.next() % live.len() as u64) as usize];
                        if source.client != 0 {
                            handle += 1;
                            table
                                .insert(Object {
                                    client: 2,
                                    handle,
                                    duped: true,
                                    ..source
                                })
                                .unwrap();
                        }
                    }
                    4 if !live.is_empty() => {
                        let victim = live[(rng.next() % live.len() as u64) as usize];
                        if victim.client == 0 {
                            continue;
                        }
                        let removed = table.remove(victim.client, victim.handle).unwrap();
                        let last = !table.has_backing_ref(removed.gpu, removed.backing);
                        let (valid, full) = (os.state == ScrubberState::Valid, table.scrub.full());
                        let (failing, wait_failing) = (os.fail_submit.is_some(), os.fail_wait);
                        let before = os.submits;
                        table.release_backing(&removed, &mut os);
                        let submitted = os.submits - before;
                        assert!(submitted <= 1, "seed {seed}");
                        if last && valid && !failing && !(full && wait_failing) {
                            assert_eq!(submitted, 1, "seed {seed}: a last release is scrubbed");
                            let (_, range) = *os.in_flight.last().unwrap();
                            assert_eq!(Some(range), extent(removed.backing));
                            scrubbed += 1;
                        }
                        if !last {
                            assert_eq!(submitted, 0, "seed {seed}: an alias holds it");
                        }
                    }
                    _ => {
                        // the copy engine gets on with it
                        let upto = os.done + rng.next() % 4;
                        if upto <= os.next_id {
                            os.complete(upto);
                        }
                    }
                }
                assert!(table.scrub.pending() <= SCRUB_ITEMS);
                let (seen, submitted) = table.scrub.ids();
                assert!(seen <= submitted && submitted <= os.next_id, "seed {seed}");
                // pending items in submit order, ids growing (a kept failure, never completing, only last)
                for i in 1..table.scrub.pending() {
                    let (a, b) = (
                        table.scrub.item(i - 1).unwrap(),
                        table.scrub.item(i).unwrap(),
                    );
                    assert!(a.id < b.id, "seed {seed}: ids {} then {}", a.id, b.id);
                }
            }
            assert!(grants > 20, "seed {seed}: only {grants} grants");
            let _ = scrubbed;
        }
    }
}

mod codec {
    use super::{iters, Rng};
    use crate::gpu::gsp_rpc::*;
    use crate::mmu::*;
    extern crate std;
    use std::{vec, vec::Vec};

    const ARCHS: [Architecture; 8] = [
        Architecture::Maxwell,
        Architecture::Pascal,
        Architecture::Volta,
        Architecture::Turing,
        Architecture::Ampere,
        Architecture::Hopper,
        Architecture::Blackwell,
        Architecture::BlackwellIntegrated,
    ];

    fn rounds() -> usize {
        500 * iters()
    }

    fn random_pte(rng: &mut Rng, page: u64) -> Pte {
        let aperture = match rng.next() % 5 {
            0 => Aperture::Video,
            1 => Aperture::SystemCoherent,
            2 => Aperture::SystemNonCoherent,
            3 => Aperture::Peer((rng.next() % 8) as u8),
            _ => Aperture::Peer((rng.next() % 256) as u8),
        };
        let width = 20 + rng.next() % 40;
        Pte {
            address: (rng.next() & ((1u64 << width) - 1)) & !(page - 1),
            aperture,
            protection: match rng.next() % 3 {
                0 => Protection::ReadOnly,
                1 => Protection::ReadWrite,
                _ => Protection::ReadWriteAtomic,
            },
            cached: rng.next() & 1 == 0,
            access_counters_disabled: rng.next() & 1 == 0,
        }
    }

    #[test]
    fn fuzz_pte_encode_decode_round_trip() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for arch in ARCHS {
            for &page in arch.capability().page_sizes {
                for _ in 0..rounds() {
                    let pte = random_pte(&mut rng, page);
                    if let Ok(bits) = encode_pte(arch, pte, page) {
                        // Peer ids and flags the format cannot carry are rejected at encode
                        // time, so what encodes must decode to the same entry.
                        let back = decode_pte(arch, bits, page).expect("encoded entry decodes");
                        // Maxwell has one writable encoding: ReadWrite decodes as atomic.
                        if arch != Architecture::Maxwell {
                            assert_eq!(back, pte, "{arch:?} {page:#x}");
                        }
                        assert_eq!(
                            encode_pte(arch, back, page),
                            Ok(bits),
                            "{arch:?} {page:#x} {pte:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fuzz_pte_decode_random_bits_is_canonical() {
        let mut rng = Rng(42);
        for arch in ARCHS {
            for &page in arch.capability().page_sizes {
                for _ in 0..rounds() {
                    let bits = rng.next() | 1;
                    if let Ok(pte) = decode_pte(arch, bits, page) {
                        assert_eq!(encode_pte(arch, pte, page), Ok(bits));
                    }
                    let _ = decode_pte(arch, rng.next(), page);
                }
            }
        }
    }

    #[test]
    fn fuzz_pde_and_leaf_plan_never_panic() {
        let mut rng = Rng(5);
        for _ in 0..rounds() {
            let _ = encode_volta_pde(
                rng.next(),
                Aperture::Video,
                (rng.next() % 8) as u8,
                rng.next() & 1 == 0,
            );
            let _ = encode_volta_pde(
                rng.next(),
                Aperture::SystemCoherent,
                (rng.next() % 8) as u8,
                true,
            );
            let arch = ARCHS[(rng.next() % 8) as usize];
            let pages = arch.capability().page_sizes;
            let page = if rng.next().is_multiple_of(8) {
                rng.next()
            } else {
                pages[(rng.next() as usize) % pages.len()]
            };
            if page == 0 {
                continue;
            }
            let entries: Vec<u64> = (0..(rng.next() % 8)).map(|_| rng.next()).collect();
            let mut journal = vec![
                PageWrite {
                    va: 0,
                    old: 0,
                    new: 0
                };
                (rng.next() % 10) as usize
            ];
            let mapping = (rng.next() & 1 == 0).then(|| random_pte(&mut rng, 4096));
            let _ = plan_leaf_update(
                arch,
                &entries,
                rng.next(),
                (rng.next() % 12) as usize,
                page,
                mapping,
                &mut journal,
            );
        }
    }

    #[test]
    fn fuzz_gsp_message_round_trip_and_corruption() {
        let mut rng = Rng(77);
        for _ in 0..rounds() / 4 {
            let n = (rng.next() % 300) as usize;
            let mut payload = vec![0u8; n];
            rng.fill(&mut payload);
            let seq = rng.next() as u32;
            let rpc = RpcHeader::request(rng.next() as u32, n as u32, seq, 0);
            let mut frame =
                vec![
                    0u8;
                    MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES + n + (rng.next() % 16) as usize
                ];
            let (total, count) = pack_message(&mut frame, seq, &rpc, &payload).unwrap();
            assert_eq!(total, MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES + n);
            assert_eq!(count as usize, total.div_ceil(MSG_PAGE_BYTES));
            let (s, hdr, body) = unpack_message(&frame[..total]).unwrap();
            assert_eq!((s, hdr, body), (seq, rpc, &payload[..]));
            // One flipped bit anywhere in the checked range breaks the fold or a field.
            let at = (rng.next() as usize) % total;
            frame[at] ^= 1 << (rng.next() % 8);
            assert!(unpack_message(&frame[..total]).is_err(), "flip at {at}");
            // Random frames and truncations never panic.
            let mut junk = vec![0u8; (rng.next() % 200) as usize];
            rng.fill(&mut junk);
            let _ = unpack_message(&junk);
            let _ = unpack_message(&frame[..at]);
            let _ = RpcHeader::decode(&junk);
        }
    }

    #[test]
    fn fuzz_rm_headers_round_trip() {
        let mut rng = Rng(11);
        for _ in 0..rounds() / 4 {
            let n = (rng.next() % 200) as usize;
            let mut params = vec![0u8; n];
            rng.fill(&mut params);
            let mut out = vec![0xaa; RM_CONTROL_HEADER_BYTES + n + 3];
            let ctl = RmControlHeader {
                client: rng.next() as u32,
                object: rng.next() as u32,
                cmd: rng.next() as u32,
                status: rng.next() as u32,
                params_size: n as u32,
            };
            let total = ctl.encode(&params, &mut out).unwrap();
            assert_eq!(
                RmControlHeader::decode(&out[..total]),
                Ok((ctl, &params[..]))
            );
            assert!(
                RmControlHeader::decode(&out[..total - n.max(1).min(total)]).is_err() || n == 0
            );
            let mut out = vec![0xaa; RM_ALLOC_HEADER_BYTES + n];
            let alloc = RmAllocHeader {
                client: rng.next() as u32,
                parent: rng.next() as u32,
                object: rng.next() as u32,
                class: rng.next() as u32,
                status: rng.next() as u32,
                params_size: n as u32,
            };
            let total = alloc.encode(&params, &mut out).unwrap();
            assert_eq!(
                RmAllocHeader::decode(&out[..total]),
                Ok((alloc, &params[..]))
            );
            let mut junk = vec![0u8; (rng.next() % 100) as usize];
            rng.fill(&mut junk);
            let _ = RmControlHeader::decode(&junk);
            let _ = RmAllocHeader::decode(&junk);
        }
    }

    #[test]
    fn fuzz_firmware_and_nvml_decoders_never_panic() {
        use crate::gpu::{crashcat, gsp_boot, gsp_info};
        let mut rng = Rng(2024);
        for _ in 0..rounds() {
            let mut junk = vec![0u8; (rng.next() % 600) as usize];
            rng.fill(&mut junk);
            let _ = crashcat::decode_crashcat_packet(&junk);
            let _ = gsp_info::R620StaticInfo::decode(&junk);
            let _ = gsp_info::decode_nvkv(&junk, |_, _, _| Ok(()));
            let mut exact = [0u8; gsp_boot::GspHsBinaryParams::BYTES];
            rng.fill(&mut exact);
            let _ = gsp_boot::GspHsBinaryParams::decode(&exact);
            let _ = gsp_boot::GspHsBinaryParams::decode(&junk);
        }
    }
}
