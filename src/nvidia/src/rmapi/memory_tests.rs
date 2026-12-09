//! Replays the record of the original's memory-object paths
//! (`tools/check_rmapi_memory_binary.py`, `target/rmapi/original-rmapi-memory.txt`) against
//! the node. Compared with no mask: every status, every reply byte of the escape block and
//! of the parameter block, the destruction order, and every call the original makes to the
//! open kernel interface layer (the `os` lines: page allocation and release, kernel and
//! user mappings, the mapping context handed to the file, pinning of user pages), in order
//! and with its arguments, and whether a request reached the cache-flush registers
//! (`touched`).
//!
//! Not compared: the diagnostics column, the `purged` count (the node has no OS events
//! yet), and the stage lines in front of each case (they build the original's heap; their
//! page allocations only advance the fixture's allocation counter, which the test provider
//! follows so that the fabricated addresses agree).
//!
//! The provider answers a video memory mapping with NO_MEMORY: that is what the original
//! answers in the oracle's fixture, which has no BAR1 address space.
use super::channel::NoEngine;
use super::client::UserWrites;
use super::escape;
use super::gpu::GpuFacts;
use super::memory::{
    zero_grant, Backing, Extent, GrantZero, MappingContext, NoOs, Object, OsMemory, OsToken,
    ScrubFailure, ScrubList, ScrubberState, SweepSkip, Table, UvmChunkRelease, Video, VideoRegion,
    DIRTY_SLOTS, PARAMS, SCRUB_ID_NEVER, SCRUB_ITEMS, UVM_CHUNK_SIZE,
};
use super::node::{Call, ControlNode, Step};
use super::server::Caller;
use super::status;
use super::system::Gpu;
use nv_rs_abi::{CardInfo, NvStatus, PciInfo};
extern crate std;
use std::{boxed::Box, collections::BTreeMap, format, string::String, vec::Vec};

type Node = ControlNode<8, 256>;

fn hex(text: &str) -> Vec<u8> {
    if text == "-" {
        return Vec::new();
    }
    (0..text.len() / 2)
        .map(|index| u8::from_str_radix(&text[2 * index..2 * index + 2], 16).unwrap())
        .collect()
}
fn number(text: &str) -> u64 {
    u64::from_str_radix(text, 16).unwrap()
}

/// The fixture's operating system: allocation n gets the address 0x100000000 +
/// 0x10000000 * n, and every call is written down in the record's own form.
#[derive(Default)]
struct Recorder {
    next: u64,
    bytes: BTreeMap<u64, u64>,
    events: Vec<String>,
    flushes: usize,
    context_status: u32,
    lock_status: u32,
    /// What `video_reuse_blocked` answers (the oracle's fixture has no stale TLBs: false).
    reuse_blocked: bool,
    /// The copy-engine scrubber (scrub plan S11; the oracle's fixture has none: Off). Its submits (base, size) and
    /// their PTE kinds, the ids waited for, how often it was invalidated, the CPU zeroes (offset, bytes), and what to
    /// inject: a failure of the n-th submit (0-based), of the wait, of the CPU zero. None of it is written to
    /// `events`.
    scrubber: ScrubberState,
    scrub_submits: Vec<(u64, u64)>,
    scrub_kinds: Vec<u8>,
    scrub_waits: Vec<u64>,
    scrub_invalidated: u32,
    zeroed: Vec<(u64, u64)>,
    scrub_submit_failure: Option<(usize, ScrubFailure)>,
    scrub_wait_failure: Option<NvStatus>,
    zero_status: Option<NvStatus>,
    /// Submits and waits in the order they came.
    scrub_order: Vec<String>,
    /// The progress `vidmem_scrub_progress` reports (scrub plan S12): a successful wait completes everything up to its
    /// id; tests move it to model the copy engine finishing on its own.
    scrub_done: u64,
}

impl Recorder {
    fn base(token: OsToken) -> u64 {
        0x1_0000_0000 + 0x1000_0000 * token
    }
}

impl OsMemory for Recorder {
    fn alloc_pages(
        &mut self,
        _: u32,
        count: u64,
        page: u64,
        contiguous: bool,
        cache: u32,
        node: i32,
    ) -> Result<OsToken, NvStatus> {
        let token = self.next;
        self.next += 1;
        self.bytes.insert(token, count * 0x1000);
        self.events.push(format!(
            "os alloc-pages {count:x} {page:x} {} {cache:x} 1 0 {:x} = {token:x}",
            u8::from(contiguous),
            node as u32
        ));
        Ok(token)
    }
    fn free_pages(&mut self, _: u32, pages: OsToken, count: u64, contiguous: bool, cache: u32) {
        self.bytes.remove(&pages);
        self.events.push(format!(
            "os free-pages {pages:x} {count:x} {} {cache:x}",
            u8::from(contiguous)
        ));
    }
    fn kernel_map(&mut self, _: u32, pages: OsToken, size: u64) -> Result<(), NvStatus> {
        self.events
            .push(format!("os kernel-map {pages:x} 0 0 {size:x}"));
        Ok(())
    }
    fn kernel_unmap(&mut self, _: u32, _: OsToken) {
        self.events.push("os kernel-unmap".into());
    }
    fn user_map(
        &mut self,
        pages: OsToken,
        page_index: u64,
        page_offset: u32,
        size: u64,
        protection: u32,
    ) -> Result<u64, NvStatus> {
        let address = Self::base(pages) + page_index * 0x1000 + u64::from(page_offset);
        self.events.push(format!(
            "os user-map {pages:x} {page_index:x} {page_offset:x} {size:x} {protection:x} = {address:x}"
        ));
        Ok(address)
    }
    fn user_unmap(&mut self, pages: OsToken, address: u64) {
        self.events
            .push(format!("os user-unmap {pages:x} {address:x}"));
    }
    fn match_offset(&mut self, pages: OsToken, address: u64) -> Option<u64> {
        let base = Self::base(pages);
        let found = self
            .bytes
            .get(&pages)
            .filter(|bytes| {
                address >= base
                    && address - base < **bytes
                    && (address - base).is_multiple_of(0x1000)
            })
            .map(|_| (address - base) / 0x1000);
        self.events.push(match found {
            Some(page) => format!("os match-offset {address:x} = {page:x}"),
            None => format!("os match-offset {address:x} = -"),
        });
        found
    }
    fn add_context(&mut self, context: &MappingContext) -> NvStatus {
        self.events.push(format!(
            "os context ctl {:x} {:x} {:x} {:x} {:x} {:x} {:x} 0 0 0 1 {:x} - {:x}:{:x}",
            context.descriptor as u32,
            context.protection,
            context.pages,
            context.page_index,
            context.address,
            context.size,
            context.offset,
            context.caching,
            context.area_base,
            context.area_size
        ));
        NvStatus(self.context_status)
    }
    fn lock_user_pages(
        &mut self,
        address: u64,
        count: u64,
        writable: bool,
    ) -> Result<OsToken, NvStatus> {
        let token = self.next;
        self.next += 1;
        self.events.push(format!(
            "os lock-user-pages {address:x} {count:x} {} = {token:x}",
            u8::from(writable)
        ));
        if self.lock_status != 0 {
            return Err(NvStatus(self.lock_status));
        }
        Ok(token)
    }
    fn unlock_user_pages(&mut self, lock: OsToken, count: u64, writable: bool) {
        self.events.push(format!(
            "os unlock-user-pages {lock:x} {count:x} {}",
            u8::from(writable)
        ));
    }
    fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
        self.events.push("os lookup-user-io".into());
        status::INVALID_ADDRESS
    }
    fn register_user_pages(
        &mut self,
        _: u32,
        lock: OsToken,
        count: u64,
        unprotected: bool,
    ) -> Result<OsToken, NvStatus> {
        self.bytes.insert(lock, count * 0x1000);
        self.events.push(format!(
            "os register-user-pages {lock:x} {count:x} 0 {}",
            u8::from(unprotected)
        ));
        Ok(lock)
    }
    fn unregister_user_pages(&mut self, _: u32, pages: OsToken, count: u64) {
        self.bytes.remove(&pages);
        self.events
            .push(format!("os unregister-user-pages {pages:x} {count:x}"));
    }
    fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
        // The oracle's fixture has no page-level pools: the original answers this.
        status::INSUFFICIENT_RESOURCES
    }
    fn flush_gpu_cache(&mut self, _: u32) {
        self.flushes += 1;
    }
    fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
        Err(status::NO_MEMORY)
    }
    fn unmap_video(&mut self, _: u32, _: u64) {}
    fn video_reuse_blocked(&mut self, _: u32) -> bool {
        self.reuse_blocked
    }
    fn zero_video(&mut self, _: u32, offset: u64, bytes: u64, _: u8) -> NvStatus {
        self.zeroed.push((offset, bytes));
        self.zero_status.unwrap_or(status::OK)
    }
    fn vidmem_scrubber(&mut self, _: u32) -> ScrubberState {
        self.scrubber
    }
    fn vidmem_scrub_submit(
        &mut self,
        _: u32,
        base: u64,
        size: u64,
        pte_kind: u8,
    ) -> Result<u64, ScrubFailure> {
        if let Some((n, failure)) = self.scrub_submit_failure
            && n == self.scrub_submits.len()
        {
            return Err(failure);
        }
        self.scrub_submits.push((base, size));
        self.scrub_kinds.push(pte_kind);
        let id = 100 + self.scrub_submits.len() as u64;
        self.scrub_order.push(format!("submit {id}"));
        Ok(id)
    }
    fn vidmem_scrub_wait(&mut self, _: u32, id: u64) -> Result<u64, NvStatus> {
        self.scrub_waits.push(id);
        self.scrub_order.push(format!("wait {id}"));
        if let Some(failure) = self.scrub_wait_failure {
            return Err(failure);
        }
        self.scrub_done = self.scrub_done.max(id);
        Ok(self.scrub_done)
    }
    fn vidmem_scrub_progress(&mut self, _: u32) -> u64 {
        self.scrub_done
    }
    fn vidmem_scrub_invalidate(&mut self, _: u32) {
        self.scrub_invalidated += 1;
        self.scrubber = ScrubberState::Invalid;
    }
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

fn run(
    node: &mut Node,
    os: &mut Recorder,
    call: &Call,
    request: &[u8],
    params: &mut Vec<u8>,
) -> (i32, Vec<u8>) {
    let mut top = request.to_vec();
    let mut writes = UserWrites::default();
    let result = match node.prepare(call, &mut top) {
        Step::Finish(result) => result,
        Step::Copy { len, .. } => {
            params.resize(params.len().max(len), 0);
            node.execute_with(os, call, &mut top, &mut params[..len], &mut writes)
        }
    };
    (result, top)
}

/// The video region of a case: the first framebuffer region of the `regions` line that is
/// neither reserved nor the internal heap (the range the original registers with its
/// physical memory allocator).
fn video_region(line: &str) -> VideoRegion {
    let fields: Vec<&str> = line.split(' ').nth(1).unwrap().split(':').collect();
    assert_eq!((fields[3], &fields[5][6..8]), ("0", "00"));
    VideoRegion {
        base: number(fields[0]),
        last: number(fields[1]),
    }
}

#[test]
#[ignore = "needs NV_RS_RMAPI_MEMORY_ORACLE (target/rmapi/original-rmapi-memory.txt)"]
fn original_memory_record() {
    let path = std::env::var("NV_RS_RMAPI_MEMORY_ORACLE").expect("NV_RS_RMAPI_MEMORY_ORACLE");
    let text = std::fs::read_to_string(path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    let mut node = Box::new(Node::new());
    let mut os = Recorder::default();
    let mut case = String::new();
    // Device file -> the control file it registered.
    let mut registered: BTreeMap<u64, u64> = BTreeMap::new();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut problems: Vec<String> = Vec::new();
    let (mut os_compared, mut started) = (0usize, false);
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index];
        index += 1;
        let fields: Vec<&str> = line.split(' ').collect();
        let (case_name, at) = (case.clone(), index);
        let context = move |detail: String| {
            let shown: String = line.chars().take(60).collect();
            format!("case {case_name} line {at}: {detail}\n    {shown}")
        };
        match fields[0] {
            "#" | "gpu" | "registers" | "attach-reads" | "attach-writes" | "sweep-registers"
            | "sweep-writes" | "sweep-removed" | "sweep" | "stage" | "stage-reads"
            | "stage-writes" | "reserved" | "purged" | "initialized" => {}
            "case" => {
                case = fields[1].into();
                *node = Node::new();
                os = Recorder::default();
                registered.clear();
                started = false;
                node.gpus.add(v100()).unwrap();
                node.gpu_open(0).unwrap();
                // The RM's internal client: consume its handle index.
                let kernel = Caller {
                    owner: 0xffff,
                    pid: 0,
                    admin: true,
                    gpu_access: 0,
                    pinned: false,
                };
                let call = Call {
                    caller: kernel,
                    escape: escape::RM_ALLOC,
                    control_node: true,
                };
                let (_, top) = run(&mut node, &mut os, &call, &[0u8; 0x30], &mut Vec::new());
                assert_eq!(&top[8..12], &0xc1d0_0000u32.to_le_bytes());
                assert_eq!(node.close(kernel.owner), 1);
            }
            "regions" => {
                node.gpus.facts_mut(0xb300).unwrap().video = Some(video_region(line));
                started = true;
            }
            "R" => {
                // Device file `fields[2]` registered the control file of descriptor
                // `fields[3]` (descriptors 10..12 are control files 0..2).
                assert_eq!(fields[6], "0");
                registered.insert(number(fields[2]), number(fields[3]) - 10);
            }
            "context-status" => os.context_status = number(fields[1]) as u32,
            "lock-status" => os.lock_status = number(fields[1]) as u32,
            "os" => {
                // A call the original made outside a request (the stage bodies): only the
                // allocation counter matters.
                assert!(!started, "{}", context("unattributed OS call".into()));
                if fields[1] == "alloc-pages" {
                    os.next += 1;
                }
            }
            "freed" | "touched" => panic!("{}", context("line without a request".into())),
            "A" | "F" | "C" | "M" | "U" | "D" | "G" => {
                let file = number(fields[2]);
                let control_node = fields[1] == "ctl";
                // A device file acts for the control file it registered.
                let owner = if control_node {
                    file
                } else {
                    *registered.get(&file).unwrap_or(&file)
                };
                let caller = Caller {
                    owner: 0x1000 + owner,
                    pid: 0,
                    admin: false,
                    gpu_access: 1,
                    pinned: false,
                };
                let parameters = matches!(fields[0], "A" | "F" | "C");
                let request = hex(fields[3]);
                let mut params = if parameters {
                    hex(fields[4])
                } else {
                    Vec::new()
                };
                let shift = usize::from(parameters);
                let returned = number(fields[5 + shift]);
                let reply_expected = hex(fields[6 + shift]);
                let params_expected = if parameters {
                    hex(fields[8])
                } else {
                    Vec::new()
                };
                let call = Call {
                    caller,
                    escape: match fields[0] {
                        "A" => escape::RM_ALLOC,
                        "F" => escape::RM_FREE,
                        "C" => escape::RM_CONTROL,
                        "M" => escape::RM_MAP_MEMORY,
                        "U" => escape::RM_UNMAP_MEMORY,
                        "D" => escape::RM_UPDATE_DEVICE_MAPPING_INFO,
                        _ => escape::RM_ALLOC_MEMORY,
                    },
                    control_node,
                };
                node.classes.destroyed.clear();
                os.events.clear();
                os.flushes = 0;
                let (result, reply) = run(&mut node, &mut os, &call, &request, &mut params);
                *counts.entry(fields[0]).or_default() += 1;
                if result != if returned == 0 { 0 } else { -22 } {
                    problems.push(context(format!("ioctl result {result}")));
                }
                if reply != reply_expected {
                    problems.push(context(format!(
                        "reply\n    got  {}\n    want {}",
                        reply
                            .iter()
                            .map(|byte| format!("{byte:02x}"))
                            .collect::<String>(),
                        fields[6 + shift]
                    )));
                } else if params[..params_expected.len()] != params_expected[..] {
                    let words: Vec<String> = (0..params_expected.len() / 4)
                        .filter(|word| {
                            params[4 * word..4 * word + 4]
                                != params_expected[4 * word..4 * word + 4]
                        })
                        .map(|word| {
                            let value = |block: &[u8]| {
                                u32::from_le_bytes(
                                    block[4 * word..4 * word + 4].try_into().unwrap(),
                                )
                            };
                            format!(
                                "+{}: {:x} want {:x}",
                                4 * word,
                                value(&params),
                                value(&params_expected)
                            )
                        })
                        .collect();
                    problems.push(context(format!("parameter words {words:?}")));
                }
                // The lines that belong to the request.
                let mut expected_os: Vec<&str> = Vec::new();
                let mut touched = 0;
                while index < lines.len() {
                    let next = lines[index];
                    if next.starts_with("os ") {
                        expected_os.push(next);
                    } else if next.starts_with("touched ") {
                        assert_eq!(
                            next,
                            "touched r70000 r70010 r70004 w70000=1 w70010=1 w70004=1"
                        );
                        touched += 1;
                    } else if let Some(list) = next.strip_prefix("freed ") {
                        let expected: Vec<u32> = if list == "-" {
                            Vec::new()
                        } else {
                            list.split(',').map(|text| number(text) as u32).collect()
                        };
                        if node.classes.destroyed != expected {
                            problems.push(context(format!(
                                "destroyed {:x?}, the original {:x?}",
                                node.classes.destroyed, expected
                            )));
                        }
                    } else if !next.starts_with("purged ") {
                        break;
                    }
                    index += 1;
                }
                if os.events != expected_os {
                    problems.push(context(format!(
                        "OS calls\n    got  {:?}\n    want {:?}",
                        os.events, expected_os
                    )));
                }
                if os.flushes != touched {
                    problems.push(context(format!(
                        "{} cache flushes, the original {touched}",
                        os.flushes
                    )));
                }
                os_compared += expected_os.len();
            }
            other => panic!("unknown record {other}"),
        }
    }
    if !problems.is_empty() {
        for problem in problems.iter().take(30) {
            std::println!("{problem}");
        }
        panic!("{} requests differ from the original", problems.len());
    }
    assert!(counts["A"] >= 1100 && counts["F"] >= 800 && counts["M"] >= 130 && counts["G"] >= 70);
    std::println!(
        "rmapi memory oracle: {} allocations, {} frees, {} controls, {} maps, {} unmaps, \
         {} mapping updates, {} OS-descriptor allocations and {os_compared} calls to the open \
         layer compared; nothing skipped, no mask",
        counts["A"],
        counts["F"],
        counts["C"],
        counts["M"],
        counts["U"],
        counts["D"],
        counts["G"]
    );
}

// ---- release_backing and export pins (VRAM scrub plan S1) ----

const GPU: u32 = 7;
const REGION: VideoRegion = VideoRegion {
    base: 0x20_0000,
    last: 0x3fff_ffff,
};

/// A 4 MiB video memory request at 2 MiB alignment (the first request of the captured CUDA run, as
/// `memory::tests::workload_video_request` builds it).
fn video_request() -> [u8; PARAMS] {
    let mut block = [0u8; PARAMS];
    block[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    block[8..12].copy_from_slice(&0x1_c101u32.to_le_bytes());
    block[24..28].copy_from_slice(&0x1800_0000u32.to_le_bytes());
    block[64..72].copy_from_slice(&0x28_0000u64.to_le_bytes());
    block[72..80].copy_from_slice(&0x20_0000u64.to_le_bytes());
    block
}

/// Grants a request on `gpu` and records it as object `(client, handle)`.
fn grant<A: super::slab::RmAlloc>(
    table: &mut Table<A>,
    gpu: u32,
    client: u32,
    handle: u32,
) -> Object {
    let mut block = video_request();
    let granted = table.video_alloc(gpu, &mut block, &REGION).unwrap();
    let object = Object {
        client,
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
    };
    table.insert(object).unwrap();
    object
}

fn next_offset(table: &mut Table, gpu: u32) -> u64 {
    let mut block = video_request();
    table.video_alloc(gpu, &mut block, &REGION).unwrap().offset
}

fn extent(object: &Object) -> Extent {
    let Backing::Video { offset, bytes, .. } = object.backing else {
        unreachable!()
    };
    Extent {
        base: offset,
        last: offset + bytes - 1,
    }
}

/// An extent only an export slot pins (its handle and every alias freed) is still allocated: `video_alloc` never
/// hands it out and the statistics count it, as stock keeps the export client's dup (rmobjexportimport.c:499-540).
/// Once the pin goes and the backing is released, the frames are allocatable again.
#[test]
fn export_pinned_video_is_never_granted_and_counts_as_allocated() {
    let mut table: Table = Table::new();
    let mut os = Recorder::default();
    let a = grant(&mut table, GPU, 1, 10);
    assert_eq!(extent(&a).base, REGION.base);
    let alias = Object {
        client: 2,
        handle: 20,
        duped: true,
        ..a
    };
    table.insert(alias).unwrap();
    assert!(table.pin_export(a.gpu, a.backing));
    // the handle and its alias go: only the pin holds the frames
    for (client, handle) in [(1, 10), (2, 20)] {
        let removed = table.remove(client, handle).unwrap();
        assert!(table.release_backing(&removed, &mut os), "pinned: kept");
    }
    assert!(table.objects.iter().flatten().next().is_none());
    let size = extent(&a).last - extent(&a).base + 1;
    assert_eq!(table.video_allocated_bytes(GPU), Ok(size));
    let region = Extent {
        base: REGION.base,
        last: REGION.last,
    };
    assert_eq!(
        table.video_heap_stats(GPU, region),
        Ok((size, REGION.last - extent(&a).last))
    );
    let b = next_offset(&mut table, GPU);
    assert!(b > extent(&a).last, "a pinned extent is never granted");
    // the export goes: unpin, then release
    table.unpin_export(a.gpu, a.backing);
    assert!(!table.release_backing(&a, &mut os));
    assert_eq!(table.video_allocated_bytes(GPU), Ok(0));
    assert_eq!(next_offset(&mut table, GPU), extent(&a).base);
    assert!(os.events.is_empty(), "video memory asks nothing of the OS");
}

/// Pins of another GPU's video memory, and pins of other backing kinds, do not hold this GPU's frames.
#[test]
fn export_pins_of_other_gpus_and_kinds_are_ignored() {
    let mut table: Table = Table::new();
    let first = next_offset(&mut table, GPU);
    assert!(table.pin_export(
        GPU + 1,
        Backing::Video {
            offset: first,
            bytes: 0x40_0000,
            page: 0x20_0000,
            pte_kind: 0,
        }
    ));
    assert!(table.pin_export(
        GPU,
        Backing::System {
            pages: 3,
            contiguous: false,
            cache: 0,
            gpu_cacheable: false,
            kernel_mapped: false,
        }
    ));
    assert_eq!(next_offset(&mut table, GPU), first);
    assert_eq!(table.video_allocated_bytes(GPU), Ok(0));
    assert_eq!(table.video_allocated_bytes(GPU + 1), Ok(0x40_0000));
}

/// `release_backing` releases nothing while an alias or an export pin lives, and releases system pages exactly
/// once when the last reference goes.
#[test]
fn release_backing_waits_for_the_last_alias_or_pin() {
    let mut table: Table = Table::new();
    // token 0 names no pages (`backing_shares_resource`): start the fixture's numbering at 5
    let mut os = Recorder {
        next: 5,
        ..Recorder::default()
    };
    let pages = os.alloc_pages(GPU, 1, 0x1000, false, 0, -1).unwrap();
    os.events.clear();
    let system = Object {
        client: 1,
        handle: 11,
        gpu: GPU,
        size: 0x1000,
        backing: Backing::System {
            pages,
            contiguous: false,
            cache: 0,
            gpu_cacheable: false,
            kernel_mapped: false,
        },
        p2p: 0,
        duped: false,
    };
    table.insert(system).unwrap();
    table
        .insert(Object {
            client: 2,
            handle: 21,
            duped: true,
            ..system
        })
        .unwrap();
    assert!(table.pin_export(GPU, system.backing));
    let removed = table.remove(1, 11).unwrap();
    assert!(table.release_backing(&removed, &mut os));
    let removed = table.remove(2, 21).unwrap();
    assert!(table.release_backing(&removed, &mut os));
    assert!(os.events.is_empty());
    table.unpin_export(GPU, system.backing);
    assert!(!table.release_backing(&system, &mut os));
    assert_eq!(os.events, ["os free-pages 5 1 0 0"]);
}

/// While a GPU TLB may still reach freed video memory (`OsMemory::video_reuse_blocked`), the frames of the last
/// object are kept as a row no client owns and are not handed out again; afterwards frees reuse normally.
#[test]
fn stale_tlb_video_is_quarantined_not_reused() {
    let mut table: Table = Table::new();
    let mut os = Recorder {
        reuse_blocked: true,
        ..Recorder::default()
    };
    let a = grant(&mut table, GPU, 1, 10);
    let removed = table.remove(1, 10).unwrap();
    assert!(table.release_backing(&removed, &mut os));
    let kept: Vec<Object> = table.objects.iter().flatten().copied().collect();
    assert_eq!(
        kept,
        [Object {
            client: 0,
            handle: 0,
            p2p: 0,
            duped: true,
            ..a
        }]
    );
    assert!(next_offset(&mut table, GPU) > extent(&a).last);
    // a second free of the same range while quarantined adds no second row
    assert!(table.release_backing(&a, &mut os));
    assert_eq!(table.objects.iter().flatten().count(), 1);
    // with clean TLBs a freed range goes back to the allocator
    os.reuse_blocked = false;
    let b = grant(&mut table, GPU, 1, 12);
    let removed = table.remove(1, 12).unwrap();
    assert!(!table.release_backing(&removed, &mut os));
    assert_eq!(next_offset(&mut table, GPU), extent(&b).base);
    assert!(os.events.is_empty());
}

// ---- UVM external mapping pins (VRAM scrub plan S5, stock DupMemory) ----

/// A UVM external mapping holds a reference on the RM memory it maps (stock dups it, uvm_map_external.c:896-922):
/// freeing the RM handle while the mapping lives keeps the frames allocated (`video_alloc` never hands them out, the
/// statistics count them), a split piece shares the reference, and the frames come back only with the last piece's
/// put (`uvm_release_rm_handle`, 580-592).
#[test]
fn uvm_pinned_video_outlives_its_handle_until_the_last_unmap() {
    let mut table: Table = Table::new();
    let mut os = Recorder::default();
    let a = grant(&mut table, GPU, 1, 10);
    let size = extent(&a).last - extent(&a).base + 1;
    assert_eq!(table.uvm_pin(1, 99), None, "no such object: no dup");
    let pin = table.uvm_pin(1, 10).unwrap();
    assert_ne!(pin, 0);
    assert_eq!(table.uvm_pin_count(GPU), 1);
    assert_eq!(table.uvm_pin_count(GPU + 1), 0);
    // the RM handle is freed while UVM still maps it
    let removed = table.remove(1, 10).unwrap();
    assert!(table.release_backing(&removed, &mut os), "mapped: kept");
    assert!(table.objects.iter().flatten().next().is_none());
    assert_eq!(table.video_allocated_bytes(GPU), Ok(size));
    let region = Extent {
        base: REGION.base,
        last: REGION.last,
    };
    assert_eq!(table.video_heap_stats(GPU, region).map(|s| s.0), Ok(size));
    assert!(
        next_offset(&mut table, GPU) > extent(&a).last,
        "never granted while mapped"
    );
    // a split piece shares the reference; putting one piece keeps the frames
    assert!(table.uvm_pin_get(pin));
    assert!(table.uvm_pin_put(pin, &mut os));
    assert!(next_offset(&mut table, GPU) > extent(&a).last);
    assert_eq!(table.uvm_pin_count(GPU), 1);
    // the last piece goes: the frames are allocatable again, and the pin is gone
    assert!(table.uvm_pin_put(pin, &mut os));
    assert_eq!(table.uvm_pin_count(GPU), 0);
    assert_eq!(table.video_allocated_bytes(GPU), Ok(0));
    assert_eq!(next_offset(&mut table, GPU), extent(&a).base);
    assert!(
        !table.uvm_pin_put(pin, &mut os),
        "a freed pin names nothing"
    );
    assert!(!table.uvm_pin_get(pin));
    assert!(!table.uvm_pin_put(0, &mut os));
    assert!(os.events.is_empty(), "video memory asks nothing of the OS");
}

/// Mapped while the RM handle outlives every mapping: the pins go first and release nothing (the object still holds
/// the frames); the handle's free then releases as before.
#[test]
fn uvm_pins_of_a_live_object_release_nothing() {
    let mut table: Table = Table::new();
    let mut os = Recorder::default();
    let a = grant(&mut table, GPU, 1, 10);
    let first = table.uvm_pin(1, 10).unwrap();
    let second = table.uvm_pin(1, 10).unwrap();
    assert_ne!(first, second);
    assert!(table.uvm_pin_put(first, &mut os));
    assert!(table.uvm_pin_put(second, &mut os));
    assert!(
        next_offset(&mut table, GPU) > extent(&a).last,
        "the object still holds it"
    );
    let removed = table.remove(1, 10).unwrap();
    assert!(!table.release_backing(&removed, &mut os));
    assert_eq!(next_offset(&mut table, GPU), extent(&a).base);
}

/// System pages a UVM mapping pins are freed exactly once, by the last put after the handle went.
#[test]
fn uvm_pinned_system_pages_are_freed_once_by_the_last_put() {
    let mut table: Table = Table::new();
    let mut os = Recorder {
        next: 5,
        ..Recorder::default()
    };
    let pages = os.alloc_pages(GPU, 2, 0x1000, false, 0, -1).unwrap();
    os.events.clear();
    let system = Object {
        client: 1,
        handle: 11,
        gpu: GPU,
        size: 0x2000,
        backing: Backing::System {
            pages,
            contiguous: false,
            cache: 0,
            gpu_cacheable: false,
            kernel_mapped: false,
        },
        p2p: 0,
        duped: false,
    };
    table.insert(system).unwrap();
    let pin = table.uvm_pin(1, 11).unwrap();
    assert!(table.uvm_pin_get(pin));
    let removed = table.remove(1, 11).unwrap();
    assert!(table.release_backing(&removed, &mut os));
    assert!(table.uvm_pin_put(pin, &mut os));
    assert!(os.events.is_empty(), "one piece still maps the pages");
    assert!(table.uvm_pin_put(pin, &mut os));
    assert_eq!(os.events, ["os free-pages 5 2 0 0"]);
}

/// The last put while a GPU TLB may still reach the frames (a failed downgrade invalidate) quarantines them, as the
/// RM free path does (`release_backing`).
#[test]
fn uvm_last_put_with_stale_tlbs_quarantines_the_frames() {
    let mut table: Table = Table::new();
    let mut os = Recorder::default();
    let a = grant(&mut table, GPU, 1, 10);
    let pin = table.uvm_pin(1, 10).unwrap();
    let removed = table.remove(1, 10).unwrap();
    assert!(table.release_backing(&removed, &mut os));
    os.reuse_blocked = true;
    assert!(table.uvm_pin_put(pin, &mut os));
    assert_eq!(table.uvm_pin_count(GPU), 0);
    let kept: Vec<Object> = table.objects.iter().flatten().copied().collect();
    assert_eq!(kept.len(), 1);
    assert_eq!(
        (kept[0].client, kept[0].handle, kept[0].backing),
        (0, 0, a.backing)
    );
    assert!(next_offset(&mut table, GPU) > extent(&a).last);
}

/// What the R620 teardown sweep must leave alone (scrub plan S6): every extent of the GPU that a row, an export pin
/// or a UVM pin still holds, sorted by base, other GPUs' and other kinds' left out.
#[test]
fn video_extents_list_rows_and_pins_of_one_gpu_by_base() {
    let mut table: Table = Table::new();
    let mut os = Recorder::default();
    let a = grant(&mut table, GPU, 1, 10);
    let b = grant(&mut table, GPU, 1, 11);
    let c = grant(&mut table, GPU, 1, 12);
    let other = grant(&mut table, GPU + 1, 1, 13);
    // b only an export pins, c only a UVM mapping
    assert!(table.pin_export(b.gpu, b.backing));
    let pin = table.uvm_pin(1, 12).unwrap();
    for handle in [11, 12] {
        let removed = table.remove(1, handle).unwrap();
        assert!(table.release_backing(&removed, &mut os));
    }
    assert!(table.pin_export(
        GPU,
        Backing::System {
            pages: 3,
            contiguous: false,
            cache: 0,
            gpu_cacheable: false,
            kernel_mapped: false,
        }
    ));
    assert_eq!(
        table.video_extents(GPU).unwrap(),
        [extent(&a), extent(&b), extent(&c)]
    );
    assert_eq!(table.video_extents(GPU + 1).unwrap(), [extent(&other)]);
    assert!(table.uvm_pin_put(pin, &mut os));
    assert_eq!(table.video_extents(GPU).unwrap(), [extent(&a), extent(&b)]);
}

// ---- the copy-engine scrubber (VRAM scrub plan S11) ----

/// A provider without a scrubber (every one but the R620 kernel provider): Off, submits NOT_SUPPORTED with nothing
/// sent, progress 0, waits NOT_SUPPORTED; invalidating it does nothing.
#[test]
fn os_memory_scrubber_defaults_are_off() {
    let mut os = NoOs;
    assert_eq!(ScrubberState::default(), ScrubberState::Off);
    assert_eq!(os.vidmem_scrubber(GPU), ScrubberState::Off);
    assert_eq!(
        os.vidmem_scrub_submit(GPU, 0x20_0000, 0x1000, 6),
        Err(ScrubFailure::unsent(status::NOT_SUPPORTED))
    );
    assert_eq!(os.vidmem_scrub_progress(GPU), 0);
    assert_eq!(os.vidmem_scrub_wait(GPU, 1), Err(status::NOT_SUPPORTED));
    os.vidmem_scrub_invalidate(GPU);
    assert_eq!(os.vidmem_scrubber(GPU), ScrubberState::Off);
    // and a grant is zeroed by the CPU path, which by default zeroes nothing and answers OK
    let grant = Video {
        offset: 0x20_0000,
        size: 0x20_0000,
        page: 0x20_0000,
        pte_kind: 0,
    };
    assert_eq!(zero_grant(&mut os, GPU, &grant), GrantZero::Zeroed);
}

const GIB: u64 = 1 << 30;

fn grant_of(size: u64, page: u64) -> Video {
    Video {
        offset: 0x20_0000,
        size,
        page,
        pte_kind: 6,
    }
}

/// Off or Invalid: only the CPU path, its status passed on.
#[test]
fn zero_grant_without_a_valid_scrubber_takes_the_cpu_path() {
    for state in [ScrubberState::Off, ScrubberState::Invalid] {
        let mut os = Recorder {
            scrubber: state,
            ..Recorder::default()
        };
        let g = grant_of(GIB, 0x20_0000);
        assert_eq!(zero_grant(&mut os, GPU, &g), GrantZero::Zeroed);
        assert_eq!(os.zeroed, [(g.offset, g.size)]);
        assert!(os.scrub_submits.is_empty() && os.scrub_waits.is_empty());
        os.zero_status = Some(status::INVALID_STATE);
        assert_eq!(
            zero_grant(&mut os, GPU, &g),
            GrantZero::Refused(status::INVALID_STATE)
        );
        assert_eq!(os.scrub_invalidated, 0);
        assert!(os.events.is_empty());
    }
}

/// Valid: one submit per scrub run (`_scrubCombinePages`: at most SCRUB_MAX_BYTES_PER_LINE, whole frames), covering
/// the grant exactly; each run's id is waited for once the next run is submitted (each wait has its own 4 s), the
/// last one's at the end; no CPU zero.
#[test]
fn zero_grant_submits_one_memset_per_scrub_run_and_waits_for_each() {
    let mut os = Recorder {
        scrubber: ScrubberState::Valid,
        ..Recorder::default()
    };
    let small = grant_of(0x40_0000, 0x20_0000);
    assert_eq!(zero_grant(&mut os, GPU, &small), GrantZero::Zeroed);
    assert_eq!(os.scrub_submits, [(small.offset, small.size)]);
    // the grant's kind goes with each submit, for the provider's H6 note
    assert_eq!(os.scrub_kinds, [small.pte_kind]);
    assert_eq!(os.scrub_waits, [101]);
    assert!(os.zeroed.is_empty());
    // 9 GiB in 2 MiB frames: runs of 0xffe00000 bytes (2047 frames), the last one shorter
    let mut os = Recorder {
        scrubber: ScrubberState::Valid,
        ..Recorder::default()
    };
    let big = grant_of(9 * GIB, 0x20_0000);
    assert_eq!(zero_grant(&mut os, GPU, &big), GrantZero::Zeroed);
    let mut at = big.offset;
    for &(base, size) in &os.scrub_submits {
        assert_eq!(base, at);
        assert!(size <= 0xffe0_0000 && size % big.page == 0);
        at += size;
    }
    assert_eq!(at, big.offset + big.size);
    assert_eq!(os.scrub_submits.len(), 3);
    assert_eq!(os.scrub_kinds, [big.pte_kind; 3]);
    assert_eq!(os.scrub_waits, [101, 102, 103]);
    assert_eq!(
        os.scrub_order,
        [
            "submit 101",
            "submit 102",
            "wait 101",
            "submit 103",
            "wait 102",
            "wait 103"
        ]
    );
    assert!(os.zeroed.is_empty());
    assert_eq!(os.scrub_invalidated, 0);
    // a grant that is not whole frames (never from `video_alloc`) is not split: the CPU path takes it
    let mut os = Recorder {
        scrubber: ScrubberState::Valid,
        ..Recorder::default()
    };
    let odd = grant_of(0x30_0000, 0x20_0000);
    assert_eq!(zero_grant(&mut os, GPU, &odd), GrantZero::Zeroed);
    assert!(os.scrub_submits.is_empty());
    assert_eq!(os.zeroed, [(odd.offset, odd.size)]);
    assert_eq!(os.scrub_invalidated, 0);
}

/// A first submit that never reached the GPU: the scrubber is invalidated and the CPU path zeroes the grant, which
/// is handed out. A failure once a part may have reached the GPU (an earlier run submitted, a kick that may still
/// land, a wait that timed out): invalidated, zeroed by the CPU too, and kept (INVALID_STATE).
#[test]
fn zero_grant_keeps_frames_a_memset_may_still_write() {
    /// (which submit fails and how, how the waits fail, the outcome, the waits made)
    type Case = (
        Option<(usize, ScrubFailure)>,
        Option<NvStatus>,
        GrantZero,
        usize,
    );
    let big = grant_of(9 * GIB, 0x20_0000);
    let cases: [Case; 5] = [
        (
            Some((0, ScrubFailure::unsent(status::TIMEOUT))),
            None,
            GrantZero::Zeroed,
            0,
        ),
        (
            Some((
                0,
                ScrubFailure {
                    status: status::INVALID_STATE,
                    may_write: true,
                },
            )),
            None,
            GrantZero::Kept(status::INVALID_STATE),
            0,
        ),
        // the third run's submit fails once the first one's wait passed: the second may still be in flight
        (
            Some((2, ScrubFailure::unsent(status::TIMEOUT))),
            None,
            GrantZero::Kept(status::INVALID_STATE),
            1,
        ),
        (
            None,
            Some(status::TIMEOUT),
            GrantZero::Kept(status::INVALID_STATE),
            1,
        ),
        (
            None,
            Some(status::INVALID_STATE),
            GrantZero::Kept(status::INVALID_STATE),
            1,
        ),
    ];
    for (submit, wait, expected, waits) in cases {
        let mut os = Recorder {
            scrubber: ScrubberState::Valid,
            scrub_submit_failure: submit,
            scrub_wait_failure: wait,
            ..Recorder::default()
        };
        assert_eq!(
            zero_grant(&mut os, GPU, &big),
            expected,
            "{submit:?} {wait:?}"
        );
        assert_eq!(os.scrub_invalidated, 1);
        assert_eq!(os.scrubber, ScrubberState::Invalid);
        assert_eq!(
            os.zeroed,
            [(big.offset, big.size)],
            "the CPU zero runs once"
        );
        // nothing is waited for after the first failure
        assert_eq!(os.scrub_waits.len(), waits, "{submit:?} {wait:?}");
    }
    // the CPU zero of the fallback can still refuse
    let mut os = Recorder {
        scrubber: ScrubberState::Valid,
        scrub_submit_failure: Some((0, ScrubFailure::unsent(status::INVALID_ARGUMENT))),
        zero_status: Some(status::INVALID_STATE),
        ..Recorder::default()
    };
    assert_eq!(
        zero_grant(&mut os, GPU, &big),
        GrantZero::Refused(status::INVALID_STATE)
    );
}

/// `reserve_slot` leaves a free slot in the object table without filling it, and the row `keep_video` adds next
/// takes it without growing the table (S11 review: the R620 `video_memory` reserves it before a copy-engine memset
/// is submitted, so frames the memset may still write are always kept). A second reserve keeps the same free slot.
#[test]
fn reserved_slot_takes_the_kept_row_without_growth() {
    let mut table: Table = Table::new();
    let a = grant(&mut table, GPU, 1, 10);
    let full = table.objects.len();
    assert_eq!(table.objects.count(), full, "no free slot yet");
    assert!(table.reserve_slot());
    let reserved = table.objects.len();
    assert_eq!(reserved, full + 1);
    assert_eq!(table.objects.count(), full, "the reserved slot stays empty");
    assert!(table.reserve_slot());
    assert_eq!(table.objects.len(), reserved, "a free slot is reused");
    let b = grant(&mut table, GPU, 1, 11);
    let removed = table.remove(1, 11).unwrap();
    assert_eq!(removed, b);
    assert!(table.reserve_slot());
    let before = table.objects.len();
    assert!(table.keep_video(&removed));
    assert_eq!(
        table.objects.len(),
        before,
        "the kept row took the free slot"
    );
    assert!(table.find(0, 0).is_some());
    assert_eq!(table.find(1, 10), Some(a));
}

/// `keep_video` holds the frames for good as a row no client owns, so `video_alloc` never hands them out again.
#[test]
fn kept_video_is_never_granted_again() {
    let mut table: Table = Table::new();
    let a = grant(&mut table, GPU, 1, 10);
    let removed = table.remove(1, 10).unwrap();
    assert_eq!(next_offset(&mut table, GPU), extent(&a).base);
    assert!(table.keep_video(&removed));
    assert!(next_offset(&mut table, GPU) > extent(&a).last);
    let kept = table.find(0, 0).unwrap();
    assert_eq!(
        kept,
        Object {
            client: 0,
            handle: 0,
            p2p: 0,
            duped: true,
            ..a
        }
    );
}

// ---- scrub-on-free (VRAM scrub plan S12) ----

const REGION_EXTENT: Extent = Extent {
    base: REGION.base,
    last: REGION.last,
};

fn size_of(object: &Object) -> u64 {
    extent(object).last - extent(object).base + 1
}

/// A table whose scrub-on-free list is armed for `REGION` and a provider whose copy-engine scrubber is Valid.
fn scrubbing() -> (Table, Recorder) {
    let mut table: Table = Table::new();
    assert!(table.scrub_arm(GPU, &REGION));
    let os = Recorder {
        scrubber: ScrubberState::Valid,
        ..Recorder::default()
    };
    (table, os)
}

/// Pending items leave the list oldest first once the progress reaches their id (`_scrubCheckLocked`,
/// mem_scrub.c:323-372); ids may skip (a grant's own memsets share the channel) but stay in submit order. Arming again
/// for the same region changes nothing; another region makes all of it dirty and keeps the items; another GPU cannot
/// arm the list while items are pending; the session's end forgets everything.
#[test]
fn scrub_list_retires_oldest_first_and_rearms_per_region() {
    let mut list: ScrubList = ScrubList::new();
    assert_eq!(list.armed(GPU), None);
    assert!(list.arm(GPU, REGION_EXTENT));
    assert_eq!(list.armed(GPU), Some(REGION_EXTENT));
    assert_eq!(list.armed(GPU + 1), None);
    assert_eq!(
        list.dirty(),
        [REGION_EXTENT],
        "nothing is known to be zero yet"
    );
    assert!(list.push(0x20_0000, 0x40_0000, 5));
    assert!(list.push(0x80_0000, 0x20_0000, 6));
    assert!(list.push(0x100_0000, 0x20_0000, 9));
    assert!(!list.push(0x200_0000, 0, 10), "no empty item");
    assert_eq!((list.pending(), list.ids()), (3, (0, 9)));
    assert_eq!(list.retire(4), 0);
    assert_eq!(list.retire(5), 1);
    assert_eq!(list.retire(8), 1);
    assert_eq!((list.oldest(), list.ids()), (Some(9), (8, 9)));
    assert_eq!(list.retire(100), 1);
    assert_eq!(
        list.ids(),
        (9, 9),
        "progress never counts past the last submitted id"
    );
    // the same region: the dirty set stays as it is
    list.dirty_take(Extent {
        base: 0x20_0000,
        last: 0x3f_ffff,
    });
    assert!(list.arm(GPU, REGION_EXTENT));
    assert_ne!(list.dirty(), [REGION_EXTENT]);
    // another region: all of it dirty, the pending item stays
    assert!(list.push(0x200_0000, 0x20_0000, 10));
    let other = Extent {
        base: 0x40_0000,
        last: 0x7fff_ffff,
    };
    assert!(list.arm(GPU, other));
    assert_eq!((list.dirty(), list.pending()), ([other].as_slice(), 1));
    assert!(
        !list.arm(GPU + 1, REGION_EXTENT),
        "another GPU's item is pending"
    );
    assert!(!list.arm(GPU, Extent { base: 2, last: 1 }));
    list.reset(GPU + 1);
    assert_eq!(
        list.armed(GPU),
        Some(other),
        "another GPU's end changes nothing"
    );
    list.reset(GPU);
    assert_eq!(list.armed(GPU), None);
    assert_eq!(
        (list.pending(), list.ids(), list.dirty().len()),
        (0, (0, 0), 0)
    );
    assert!(list.arm(GPU + 1, REGION_EXTENT));
}

/// The list holds `MAX_SCRUB_ITEMS` (4096, mem_scrub.h:56) and no more; its slots wrap.
#[test]
fn scrub_list_holds_max_scrub_items_and_wraps() {
    assert_eq!(SCRUB_ITEMS, 4096);
    let mut list: ScrubList = ScrubList::new();
    assert!(list.arm(GPU, REGION_EXTENT));
    let mut id = 0u64;
    for round in 0..3u64 {
        while !list.full() {
            id += 1;
            assert!(list.push(id * 0x1_0000, 0x1_0000, id));
        }
        assert_eq!(list.pending(), SCRUB_ITEMS);
        assert!(!list.push(0, 0x1_0000, id + 1), "full");
        // the oldest leave, the next ones take their slots
        let oldest = list.oldest().unwrap();
        assert_eq!(list.retire(oldest + 1000 + round), 1001 + round as usize);
        assert_eq!(list.item(0).unwrap().id, oldest + 1001 + round);
        assert_eq!(list.item(list.pending() - 1).unwrap().id, id);
        assert_eq!(list.item(list.pending()), None);
    }
    let left = list.pending();
    assert_eq!(list.retire(id), left);
    assert_eq!(list.pending(), 0);
}

/// `scrubCheckAndWaitForSize` (mem_scrub.c:593-660): items are taken oldest first while the pages taken so far are
/// `<=` the pages needed, so the target can be one item more than strictly needed; nothing pending is NO_MEMORY.
#[test]
fn scrub_list_target_is_stocks_walk() {
    let mut list: ScrubList = ScrubList::new();
    assert!(list.arm(GPU, REGION_EXTENT));
    assert_eq!(list.target_for(1, 0x20_0000), None);
    assert!(list.push(0x20_0000, 0x20_0000, 3));
    assert!(list.push(0x40_0000, 0x20_0000, 4));
    assert!(list.push(0x60_0000, 0x40_0000, 7));
    assert_eq!(list.target_for(0, 0x20_0000), Some(3));
    assert_eq!(list.target_for(1, 0x20_0000), Some(4));
    assert_eq!(list.target_for(2, 0x20_0000), Some(7));
    assert_eq!(list.target_for(100, 0x20_0000), Some(7));
    // in 64 KiB pages the first item alone is 32 pages
    assert_eq!(list.target_for(31, 0x1_0000), Some(3));
    assert_eq!(list.target_for(32, 0x1_0000), Some(4));
}

/// 2 MiB granules of `REGION` a dirty extent covers.
fn dirty_granules(list: &ScrubList) -> Vec<bool> {
    let n = ((REGION.last - REGION.base + 1) / 0x20_0000) as usize;
    (0..n)
        .map(|g| {
            let at = REGION.base + g as u64 * 0x20_0000;
            list.dirty().iter().any(|d| d.base <= at && at <= d.last)
        })
        .collect()
}

fn assert_disjoint(list: &ScrubList) {
    let dirty = list.dirty();
    for (i, a) in dirty.iter().enumerate() {
        assert!(a.base <= a.last);
        for b in &dirty[i + 1..] {
            assert!(a.last < b.base || b.last < a.base, "{a:x?} overlaps {b:x?}");
        }
    }
}

/// The dirty set: a grant's zero takes its frames out (splitting an extent), a free puts them back (merging with what
/// it touches). It never forgets a frame that must be zeroed: when it has no room to split, the extent stays whole; when
/// it has no room for a new extent, the nearest one absorbs it (more is zeroed later, never less).
#[test]
fn dirty_set_splits_merges_and_only_ever_grows_when_full() {
    let mut list: ScrubList = ScrubList::new();
    assert!(list.arm(GPU, REGION_EXTENT));
    let granule = |g: u64| Extent {
        base: REGION.base + g * 0x20_0000,
        last: REGION.base + (g + 1) * 0x20_0000 - 1,
    };
    list.dirty_take(granule(1));
    assert_eq!(list.dirty().len(), 2);
    assert_eq!(list.dirty_piece(granule(1), 0), None);
    assert_eq!(
        list.dirty_piece(granule(0), 0).map(|p| p.1),
        Some(granule(0))
    );
    // a piece is clipped to the grant
    let wide = Extent {
        base: granule(0).base,
        last: granule(2).last,
    };
    let pieces: Vec<Extent> = core::iter::successors(list.dirty_piece(wide, 0), |&(next, _)| {
        list.dirty_piece(wide, next)
    })
    .map(|(_, piece)| piece)
    .collect();
    assert_eq!(pieces.len(), 2);
    assert!(pieces.contains(&granule(0)) && pieces.contains(&granule(2)));
    list.dirty_add(granule(1));
    assert_eq!(list.dirty(), [REGION_EXTENT], "merged back into one");
    // every other granule taken: the slots run full
    let granules = dirty_granules(&list).len() as u64;
    let mut must = std::vec![true; granules as usize];
    let check = |list: &ScrubList, must: &[bool]| {
        assert_disjoint(list);
        assert!(list.dirty().len() <= DIRTY_SLOTS);
        let covered = dirty_granules(list);
        for (i, &m) in must.iter().enumerate() {
            assert!(!m || covered[i], "granule {i} must stay dirty");
        }
    };
    for g in (1..granules).step_by(2) {
        list.dirty_take(granule(g));
        must[g as usize] = false;
        check(&list, &must);
    }
    assert_eq!(list.dirty().len(), DIRTY_SLOTS);
    // full: a split has no room, the extent stays whole
    let inside = Extent {
        base: granule(0).base + 0x1_0000,
        last: granule(0).base + 0x1_ffff,
    };
    list.dirty_take(inside);
    assert_eq!(list.dirty().len(), DIRTY_SLOTS);
    assert!(list.dirty().contains(&granule(0)));
    // full: a free that touches nothing is absorbed by its nearest extent
    let lone = Extent {
        base: granule(1).base + 0x10_0000,
        last: granule(1).base + 0x10_ffff,
    };
    list.dirty_add(lone);
    check(&list, &must);
    assert!(list
        .dirty()
        .iter()
        .any(|d| d.base <= lone.base && lone.last <= d.last));
    // frees that touch dirty extents merge with them
    for g in [3u64, 101, 255, granules - 2] {
        list.dirty_add(granule(g));
        must[g as usize] = true;
        check(&list, &must);
    }
    // nothing once the list is no longer armed
    list.reset(GPU);
    list.dirty_add(granule(0));
    assert!(list.dirty().is_empty());
}

/// A free while the scrubber is Valid hands the frames to the copy engine without waiting: one submit of the whole
/// contiguous extent (stock frees a contiguous allocation as one page of its size, video_mem.c:394-398), the grant's
/// kind with it. The frames stay out of the allocator until the progress passes the item, and the statistics count
/// them free meanwhile (regmap.c:767, 895-911). Once reaped they are granted again and nothing is zeroed for that.
#[test]
fn a_free_is_one_scrub_item_and_its_frames_wait_for_it() {
    let (mut table, mut os) = scrubbing();
    let a = grant(&mut table, GPU, 1, 10);
    let removed = table.remove(1, 10).unwrap();
    assert!(!table.release_backing(&removed, &mut os));
    assert_eq!(os.scrub_submits, [(extent(&a).base, size_of(&a))]);
    let Backing::Video { pte_kind, .. } = a.backing else {
        unreachable!()
    };
    assert_eq!(os.scrub_kinds, [pte_kind]);
    assert!(os.scrub_waits.is_empty(), "a free does not wait");
    assert_eq!(table.scrub.pending(), 1);
    assert!(
        next_offset(&mut table, GPU) > extent(&a).last,
        "pending frames are not granted"
    );
    assert_eq!(table.video_allocated_bytes(GPU), Ok(0));
    assert_eq!(
        table.video_heap_stats(GPU, REGION_EXTENT),
        Ok((0, REGION.last - REGION.base + 1))
    );
    assert!(table.video_extents(GPU).unwrap().is_empty());
    // the copy engine is not done yet: nothing is reaped
    assert_eq!(table.scrub_reap(GPU, &mut os), 0);
    os.scrub_done = 101;
    assert_eq!(table.scrub_reap(GPU, &mut os), 1);
    assert_eq!(next_offset(&mut table, GPU), extent(&a).base);
    assert!(os.zeroed.is_empty() && os.scrub_waits.is_empty() && os.events.is_empty());
    assert_eq!(os.scrub_invalidated, 0);
    // a free larger than one copy-engine block is still one item (its memset takes several blocks of one payload)
    let mut table: Table = Table::new();
    let big_region = VideoRegion {
        base: 0,
        last: 16 * GIB - 1,
    };
    assert!(table.scrub_arm(GPU, &big_region));
    let mut os = Recorder {
        scrubber: ScrubberState::Valid,
        ..Recorder::default()
    };
    let big = Object {
        client: 1,
        handle: 1,
        gpu: GPU,
        size: 9 * GIB,
        backing: Backing::Video {
            offset: 2 * GIB,
            bytes: 9 * GIB,
            page: 0x20_0000,
            pte_kind: 6,
        },
        p2p: 0,
        duped: false,
    };
    table.release_backing(&big, &mut os);
    assert_eq!(os.scrub_submits, [(2 * GIB, 9 * GIB)]);
}

/// Dups, FD exports and UVM mappings hold the frames: only the last reference's release scrubs them, once.
#[test]
fn scrub_on_free_waits_for_the_last_alias_or_pin() {
    let (mut table, mut os) = scrubbing();
    let a = grant(&mut table, GPU, 1, 10);
    table
        .insert(Object {
            client: 2,
            handle: 20,
            duped: true,
            ..a
        })
        .unwrap();
    assert!(table.pin_export(a.gpu, a.backing));
    let pin = table.uvm_pin(1, 10).unwrap();
    for (client, handle) in [(1, 10), (2, 20)] {
        let removed = table.remove(client, handle).unwrap();
        assert!(table.release_backing(&removed, &mut os));
    }
    table.unpin_export(a.gpu, a.backing);
    assert!(
        table.release_backing(&a, &mut os),
        "the UVM pin still holds it"
    );
    assert!(os.scrub_submits.is_empty());
    assert!(table.uvm_pin_put(pin, &mut os));
    assert_eq!(os.scrub_submits, [(extent(&a).base, size_of(&a))]);
    assert_eq!(table.scrub.pending(), 1);
}

/// A full list waits for its oldest item before the next submit (`_scrubCheckAndSubmit`, mem_scrub.c:720-777). When
/// that wait fails the scrubber is invalidated and the free goes to the dirty set instead.
#[test]
fn a_full_list_waits_for_its_oldest_item() {
    let (mut table, mut os) = scrubbing();
    let a = grant(&mut table, GPU, 1, 10);
    // 4096 items of an earlier free, ids 1..=4096 (the Recorder's own ids start at 101)
    for id in 1..=SCRUB_ITEMS as u64 {
        assert!(table.scrub.push(0x3000_0000 + id * 0x1_0000, 0x1_0000, id));
    }
    let removed = table.remove(1, 10).unwrap();
    table.release_backing(&removed, &mut os);
    assert_eq!(os.scrub_waits, [1]);
    assert_eq!(os.scrub_submits, [(extent(&a).base, size_of(&a))]);
    assert_eq!(table.scrub.pending(), SCRUB_ITEMS);
    // the wait fails: invalidated, the free is dirty, nothing submitted
    let (mut table, mut os) = scrubbing();
    let a = grant(&mut table, GPU, 1, 10);
    for id in 1..=SCRUB_ITEMS as u64 {
        assert!(table.scrub.push(0x3000_0000 + id * 0x1_0000, 0x1_0000, id));
    }
    table.scrub.dirty_take(REGION_EXTENT);
    os.scrub_wait_failure = Some(status::TIMEOUT);
    let removed = table.remove(1, 10).unwrap();
    table.release_backing(&removed, &mut os);
    assert!(os.scrub_submits.is_empty());
    assert_eq!(os.scrub_invalidated, 1);
    assert_eq!(table.scrub.dirty(), [extent(&a)]);
}

/// A failed submit invalidates the scrubber (phys_mem_allocator.c:1536-1538). Nothing sent: the extent is dirty, the
/// next grant zeroes it. A kick that may still land: the extent stays pending for good, never granted again, whatever
/// the progress says later.
#[test]
fn a_failed_free_submit_invalidates_and_keeps_what_may_still_be_written() {
    let (mut table, mut os) = scrubbing();
    let a = grant(&mut table, GPU, 1, 10);
    table.scrub.dirty_take(REGION_EXTENT);
    os.scrub_submit_failure = Some((0, ScrubFailure::unsent(status::TIMEOUT)));
    let removed = table.remove(1, 10).unwrap();
    table.release_backing(&removed, &mut os);
    assert_eq!(os.scrub_invalidated, 1);
    assert_eq!(table.scrub.pending(), 0);
    assert_eq!(table.scrub.dirty(), [extent(&a)]);
    assert_eq!(
        next_offset(&mut table, GPU),
        extent(&a).base,
        "dirty frames are granted (and zeroed)"
    );
    let (mut table, mut os) = scrubbing();
    let a = grant(&mut table, GPU, 1, 10);
    table.scrub.dirty_take(REGION_EXTENT);
    os.scrub_submit_failure = Some((
        0,
        ScrubFailure {
            status: status::INVALID_STATE,
            may_write: true,
        },
    ));
    let removed = table.remove(1, 10).unwrap();
    table.release_backing(&removed, &mut os);
    assert_eq!(os.scrub_invalidated, 1);
    assert_eq!(table.scrub.pending(), 1);
    assert_eq!(table.scrub.oldest(), Some(SCRUB_ID_NEVER));
    assert!(table.scrub.dirty().is_empty());
    os.scrub_done = 1 << 40;
    table.scrub_reap(GPU, &mut os);
    assert_eq!(table.scrub.pending(), 1);
    assert!(next_offset(&mut table, GPU) > extent(&a).last);
}

fn video_of(object: &Object) -> Video {
    let Backing::Video {
        offset,
        bytes,
        page,
        pte_kind,
    } = object.backing
    else {
        unreachable!()
    };
    Video {
        offset,
        size: bytes,
        page,
        pte_kind,
    }
}

/// With the scrubber Invalid a free is allowed unscrubbed (phys_mem_allocator.c:1438-1443): its extent is dirty, and
/// the grant that next takes those frames zeroes exactly them, once (the CPU path); a grant of frames that are not
/// dirty zeroes nothing. Pending items stay pending: their memsets may still run.
#[test]
fn invalid_frees_are_dirty_and_grants_zero_only_their_dirty_part() {
    let (mut table, mut os) = scrubbing();
    let a = grant(&mut table, GPU, 1, 10);
    let b = grant(&mut table, GPU, 1, 11);
    // the session's first grants are dirty: a synchronous memset each, then they are clean
    assert_eq!(
        table.zero_grant_dirty(&mut os, GPU, &video_of(&a)),
        GrantZero::Zeroed
    );
    assert_eq!(os.scrub_submits, [(extent(&a).base, size_of(&a))]);
    assert_eq!(os.scrub_waits, [101]);
    assert_eq!(
        table.zero_grant_dirty(&mut os, GPU, &video_of(&a)),
        GrantZero::Zeroed
    );
    assert_eq!(
        os.scrub_submits.len(),
        1,
        "a clean grant is not zeroed again"
    );
    assert_eq!(
        table.zero_grant_dirty(&mut os, GPU, &video_of(&b)),
        GrantZero::Zeroed
    );
    // b is freed while Valid: pending; then the scrubber fails and a is freed: dirty
    let removed = table.remove(1, 11).unwrap();
    table.release_backing(&removed, &mut os);
    assert_eq!(table.scrub.pending(), 1);
    os.scrubber = ScrubberState::Invalid;
    let removed = table.remove(1, 10).unwrap();
    table.release_backing(&removed, &mut os);
    assert_eq!(os.scrub_submits.len(), 3, "nothing submitted while Invalid");
    assert!(table.scrub.dirty().contains(&extent(&a)));
    assert_eq!(table.scrub.pending(), 1, "b's memset may still run");
    assert!(os.zeroed.is_empty());
    assert_eq!(
        table.zero_grant_dirty(&mut os, GPU, &video_of(&a)),
        GrantZero::Zeroed
    );
    assert_eq!(os.zeroed, [(extent(&a).base, size_of(&a))]);
    assert_eq!(
        table.zero_grant_dirty(&mut os, GPU, &video_of(&a)),
        GrantZero::Zeroed
    );
    assert_eq!(os.zeroed.len(), 1, "zeroed exactly once");
    // a grant only partly dirty: only that part
    let half = Extent {
        base: extent(&a).base,
        last: extent(&a).base + size_of(&a) / 2 - 1,
    };
    table.scrub.dirty_add(half);
    assert_eq!(
        table.zero_grant_dirty(&mut os, GPU, &video_of(&a)),
        GrantZero::Zeroed
    );
    assert_eq!(os.zeroed[1], (half.base, half.last - half.base + 1));
    // the CPU path refuses: the grant is refused and the set keeps the part
    table.scrub.dirty_add(half);
    os.zero_status = Some(status::INVALID_STATE);
    assert_eq!(
        table.zero_grant_dirty(&mut os, GPU, &video_of(&a)),
        GrantZero::Refused(status::INVALID_STATE)
    );
    assert!(table.scrub.dirty().contains(&half));
}

/// A grant two dirty pieces of which the copy engine zeroes: the first one's wait times out, so the copy engine may
/// still write it: the whole grant is kept, and the rest of its dirty part is zeroed by the CPU path first.
#[test]
fn a_kept_grant_has_all_of_its_dirty_part_zeroed() {
    let (mut table, mut os) = scrubbing();
    let g = Video {
        offset: 0x40_0000,
        size: 0x80_0000,
        page: 0x20_0000,
        pte_kind: 6,
    };
    table.scrub.dirty_take(Extent {
        base: 0x60_0000,
        last: 0x9f_ffff,
    });
    os.scrub_wait_failure = Some(status::TIMEOUT);
    assert_eq!(
        table.zero_grant_dirty(&mut os, GPU, &g),
        GrantZero::Kept(status::INVALID_STATE)
    );
    assert_eq!(os.scrub_submits.len(), 1);
    let mut zeroed = os.zeroed.clone();
    zeroed.sort();
    assert_eq!(zeroed, [(0x40_0000, 0x20_0000), (0xa0_0000, 0x20_0000)]);
}

/// `pmaAllocatePages` out of memory with items pending waits for the target `scrubCheckAndWaitForSize` picks
/// (phys_mem_allocator.c:1057-1066) and retires what completed, so the one retry gets the frames. With nothing pending
/// there is nothing to retry.
#[test]
fn out_of_memory_waits_for_the_items_it_needs() {
    let (mut table, mut os) = scrubbing();
    let mut objects = Vec::new();
    loop {
        let mut block = video_request();
        let Ok(granted) = table.video_alloc(GPU, &mut block, &REGION) else {
            break;
        };
        let object = Object {
            client: 1,
            handle: 10 + objects.len() as u32,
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
        table.insert(object).unwrap();
        objects.push(object);
    }
    assert!(objects.len() > 100);
    let mut block = video_request();
    let mut need = None;
    assert_eq!(
        table.video_alloc_need(GPU, &mut block, &REGION, &mut need),
        Err(status::NO_MEMORY)
    );
    let (pages, page) = need.unwrap();
    assert!(
        !table.scrub_wait_for(GPU, pages, page, &mut os),
        "nothing pending"
    );
    for object in &objects[..3] {
        let removed = table.remove(object.client, object.handle).unwrap();
        table.release_backing(&removed, &mut os);
    }
    assert_eq!(os.scrub_submits.len(), 3);
    assert_eq!(
        table.video_alloc_need(GPU, &mut block, &REGION, &mut need),
        Err(status::NO_MEMORY),
        "the freed frames are pending"
    );
    let expected = table.scrub.target_for(pages, page).unwrap();
    assert!(table.scrub_wait_for(GPU, pages, page, &mut os));
    assert_eq!(os.scrub_waits, [expected]);
    assert!(table.scrub.pending() < 3);
    assert_eq!(
        table
            .video_alloc(GPU, &mut block, &REGION)
            .map(|g| g.offset),
        Ok(extent(&objects[0]).base)
    );
    // an Invalid scrubber is not waited for: the retry only reaps
    os.scrubber = ScrubberState::Invalid;
    if table.scrub.pending() != 0 {
        assert!(table.scrub_wait_for(GPU, pages, page, &mut os));
        assert_eq!(os.scrub_waits, [expected]);
    }
}

/// The orphaned USERD frames `drop_video_orphan` lets go become dirty (never scrubbed by the copy engine: GSP-RM may
/// still have them as a channel's USERD); without an armed list they are simply free, as before.
#[test]
fn dropped_video_orphans_become_dirty() {
    for armed in [false, true] {
        let mut table: Table = Table::new();
        if armed {
            assert!(table.scrub_arm(GPU, &REGION));
            table.scrub.dirty_take(REGION_EXTENT);
        }
        let a = grant(&mut table, GPU, 1, 10);
        let removed = table.remove(1, 10).unwrap();
        assert!(table.keep_video(&removed));
        table.drop_video_orphan(GPU, extent(&a).base);
        assert!(table.find(0, 0).is_none());
        if armed {
            assert_eq!(table.scrub.dirty(), [extent(&a)]);
        } else {
            assert!(table.scrub.dirty().is_empty());
        }
        assert_eq!(table.scrub.pending(), 0);
    }
}

/// Unarmed (every GPU while `r620_scrub_ce` is 0 or 1, GV100 and the others) a free asks nothing of the scrubber, even
/// one that says Valid; frees outside the armed region (another heap's rows) are never submitted; an armed list whose
/// scrubber went Off counts the whole region dirty again.
#[test]
fn scrub_on_free_only_for_an_armed_list_inside_its_region() {
    let mut table: Table = Table::new();
    let mut os = Recorder {
        scrubber: ScrubberState::Valid,
        ..Recorder::default()
    };
    let a = grant(&mut table, GPU, 1, 10);
    let removed = table.remove(1, 10).unwrap();
    assert!(!table.release_backing(&removed, &mut os));
    assert!(os.scrub_submits.is_empty() && os.scrub_waits.is_empty());
    assert_eq!(table.scrub.pending(), 0);
    assert_eq!(next_offset(&mut table, GPU), extent(&a).base);
    // armed: a row outside the region (a forwarded 0x40 of GSP-RM's heap), and one of another GPU
    let (mut table, mut os) = scrubbing();
    table.scrub.dirty_take(REGION_EXTENT);
    for (gpu, offset) in [(GPU, REGION.last + 1), (GPU, 0), (GPU + 1, REGION.base)] {
        let row = Object {
            client: 1,
            handle: 1,
            gpu,
            size: 0x10_0000,
            backing: Backing::Video {
                offset,
                bytes: 0x10_0000,
                page: 0x1000,
                pte_kind: 6,
            },
            p2p: 0,
            duped: false,
        };
        table.release_backing(&row, &mut os);
    }
    assert!(os.scrub_submits.is_empty());
    assert!(table.scrub.dirty().is_empty());
    // Off while armed
    let a = grant(&mut table, GPU, 1, 10);
    os.scrubber = ScrubberState::Off;
    let removed = table.remove(1, 10).unwrap();
    table.release_backing(&removed, &mut os);
    assert!(os.scrub_submits.is_empty());
    assert_eq!(table.scrub.dirty(), [REGION_EXTENT]);
    assert_eq!(next_offset(&mut table, GPU), extent(&a).base);
}

/// The teardown sweep's skip list. Unarmed: the live rows and pins, as Stage 1's sweep. Armed: those, and every frame
/// of the armed region neither dirty nor pending (scrubbed on free), so only the dirty set, the pending items and what
/// lies outside the region (S13(a)) are left to sweep; an item the progress covers counts as scrubbed.
#[test]
fn the_sweep_skips_what_the_copy_engine_scrubbed() {
    let covered = |skip: &[Extent], at: u64| skip.iter().any(|e| e.base <= at && at <= e.last);
    let mut table: Table = Table::new();
    let live = grant(&mut table, GPU, 1, 10);
    let (kind, skip) = table.sweep_skip(GPU, 0).unwrap();
    assert_eq!(kind, SweepSkip::Live);
    assert_eq!(skip, [extent(&live)]);
    let (mut table, _) = scrubbing();
    let live = grant(&mut table, GPU, 1, 10);
    table.scrub.dirty_take(REGION_EXTENT);
    let dirty = Extent {
        base: 0x100_0000,
        last: 0x11f_ffff,
    };
    let pending = Extent {
        base: 0x200_0000,
        last: 0x21f_ffff,
    };
    table.scrub.dirty_add(dirty);
    assert!(table.scrub.push(pending.base, 0x20_0000, 7));
    let (kind, skip) = table.sweep_skip(GPU, 6).unwrap();
    assert_eq!(kind, SweepSkip::ScrubbedOnFree);
    let skip = skip.to_vec();
    assert!(
        skip.windows(2).all(|w| w[0].base <= w[1].base),
        "sorted by base"
    );
    for at in [
        REGION.base,
        0xff_ffff,
        0x120_0000,
        0x1ff_ffff,
        0x220_0000,
        REGION.last,
    ] {
        assert!(covered(&skip, at), "{at:x} is clean or live");
    }
    for at in [extent(&live).base, extent(&live).last] {
        assert!(covered(&skip, at));
    }
    for at in [dirty.base, dirty.last, pending.base, pending.last] {
        assert!(!covered(&skip, at), "{at:x} is swept");
    }
    // outside the armed region nothing counts as scrubbed on free
    for at in [0, REGION.base - 1, REGION.last + 1, u64::MAX] {
        assert!(!covered(&skip, at), "{at:x} is outside the region");
    }
    // the progress covers the item: its frames are scrubbed
    let (_, skip) = table.sweep_skip(GPU, 7).unwrap();
    assert!(covered(skip, pending.base) && covered(skip, pending.last));
    assert!(!covered(skip, dirty.base));
    // all of it dirty: only the live rows are skipped
    table.scrub.dirty_all();
    let (_, skip) = table.sweep_skip(GPU, 7).unwrap();
    assert!(!covered(skip, dirty.base) && !covered(skip, REGION.last));
    assert!(covered(skip, extent(&live).base));
    assert!(!covered(skip, 0) && !covered(skip, u64::MAX));
}

/// Gaps are clipped to the armed region (S13(a), S12 review): dirty or pending extents that reach past it, a region at
/// the top of the address space, a region whose first or last frame is dirty, and a region all of it dirty give
/// exactly the clean frames inside it, never one outside, and never an empty or reversed extent.
#[test]
fn sweep_skip_gaps_stay_inside_the_armed_region() {
    let check =
        |region: VideoRegion, dirty: &[Extent], pending: &[(u64, u64)], clean: &[Extent]| {
            let mut table: Table = Table::new();
            assert!(table.scrub_arm(GPU, &region));
            let whole = Extent {
                base: region.base,
                last: region.last,
            };
            table.scrub.dirty_take(whole);
            for &d in dirty {
                table.scrub.dirty_add(d);
            }
            for (i, &(base, size)) in pending.iter().enumerate() {
                assert!(table.scrub.push(base, size, 10 + i as u64));
            }
            let (kind, skip) = table.sweep_skip(GPU, 0).unwrap();
            assert_eq!(kind, SweepSkip::ScrubbedOnFree);
            assert!(skip.iter().all(|e| e.base <= e.last), "{skip:x?}");
            assert!(
                skip.iter()
                    .all(|e| region.base <= e.base && e.last <= region.last),
                "{skip:x?} inside {region:x?}"
            );
            assert_eq!(skip, clean, "{region:x?}");
        };
    let r = REGION;
    let whole = Extent {
        base: r.base,
        last: r.last,
    };
    // nothing dirty or pending: the whole region is clean
    check(r, &[], &[], &[whole]);
    // dirty at the region's first frame and pending up to its last
    check(
        r,
        &[Extent {
            base: r.base,
            last: r.base + 0xf_ffff,
        }],
        &[(r.last - 0xf_ffff, 0x10_0000)],
        &[Extent {
            base: r.base + 0x10_0000,
            last: r.last - 0x10_0000,
        }],
    );
    // a region at the top of the address space, its last frame pending
    let top = VideoRegion {
        base: u64::MAX - 0x3f_ffff,
        last: u64::MAX,
    };
    check(
        top,
        &[],
        &[(u64::MAX - 0xf_ffff, 0x10_0000)],
        &[Extent {
            base: top.base,
            last: u64::MAX - 0x10_0000,
        }],
    );
    // all of it dirty: nothing is clean
    check(r, &[whole], &[], &[]);
    // overlapping dirty and pending in the middle
    check(
        r,
        &[Extent {
            base: 0x100_0000,
            last: 0x17f_ffff,
        }],
        &[(0x140_0000, 0x80_0000)],
        &[
            Extent {
                base: r.base,
                last: 0xff_ffff,
            },
            Extent {
                base: 0x1c0_0000,
                last: r.last,
            },
        ],
    );
    // a pending item that reaches past the region (an item of another heap never qualifies, but the gaps must not
    // follow it out)
    check(
        r,
        &[],
        &[(r.last - 0xf_ffff, 0x20_0000)],
        &[Extent {
            base: r.base,
            last: r.last - 0x10_0000,
        }],
    );
}

/// A test allocator whose vectors refuse to grow past a length the test sets (a scratch that cannot grow in the
/// kernel).
mod capped {
    extern crate std;
    use super::super::slab::{RmAlloc, VecStorage};
    use core::cell::Cell;
    use std::vec::Vec;

    std::thread_local! {
        pub static LIMIT: Cell<usize> = const { Cell::new(usize::MAX) };
    }

    pub struct CappedVec<T>(Vec<T>);

    impl<T> VecStorage<T> for CappedVec<T> {
        const EMPTY: Self = Self(Vec::new());
        fn as_slice(&self) -> &[T] {
            &self.0
        }
        fn as_mut_slice(&mut self) -> &mut [T] {
            &mut self.0
        }
        fn clear(&mut self) {
            self.0.clear();
        }
        fn try_push(&mut self, value: T) -> bool {
            if self.0.len() >= LIMIT.with(Cell::get) {
                return false;
            }
            self.0.push(value);
            true
        }
    }

    pub struct CappedAlloc;

    impl RmAlloc for CappedAlloc {
        type Slots<T> = Vec<Option<T>>;
        type Vec<T> = CappedVec<T>;
    }
}

/// An armed list whose scrubbed frames cannot be listed (the scratch cannot grow, at the first dirty extent or only at
/// the last gap) falls back to the live rows alone, Stage 1's sweep (S13(a), S12 review): every touched frame no row
/// holds is zeroed, the scrubbed ones too, instead of no sweep at all.
#[test]
fn sweep_skip_falls_back_to_the_live_rows_when_its_scratch_cannot_grow() {
    let covered = |skip: &[Extent], at: u64| skip.iter().any(|e| e.base <= at && at <= e.last);
    let mut table: Table<capped::CappedAlloc> = Table::new();
    let live = grant(&mut table, GPU, 1, 10);
    assert!(table.scrub_arm(GPU, &REGION));
    table.scrub.dirty_take(REGION_EXTENT);
    let dirty = Extent {
        base: 0x100_0000,
        last: 0x11f_ffff,
    };
    table.scrub.dirty_add(dirty);
    assert!(table.scrub.push(0x200_0000, 0x20_0000, 7));
    // room for the live row only (1); for the live row, the dirty extent and the item, but not the last gap (3)
    for limit in [1, 3] {
        capped::LIMIT.with(|l| l.set(limit));
        let (kind, skip) = table.sweep_skip(GPU, 0).unwrap();
        assert_eq!(kind, SweepSkip::LiveFallback, "limit {limit}");
        assert_eq!(skip, [extent(&live)], "limit {limit}");
        for at in [dirty.base, 0x200_0000, 0x120_0000, REGION.last] {
            assert!(!covered(skip, at), "{at:x} is swept");
        }
    }
    // with room for the last gap the armed list is whole
    capped::LIMIT.with(|l| l.set(4));
    let (kind, skip) = table.sweep_skip(GPU, 0).unwrap();
    assert_eq!(kind, SweepSkip::ScrubbedOnFree);
    assert!(covered(skip, 0x120_0000) && covered(skip, REGION.last));
    assert!(!covered(skip, dirty.base));
    // not even the live row fits: no list, the sweep cannot run
    capped::LIMIT.with(|l| l.set(0));
    assert_eq!(
        table.sweep_skip(GPU, 0).err(),
        Some(status::INSUFFICIENT_RESOURCES)
    );
    capped::LIMIT.with(|l| l.set(usize::MAX));
}

// ---- Managed Plan S5a: UVM VRAM pool chunks (`Table::uvm_chunks`, `video_grant`) ----

fn r620_node(region: VideoRegion) -> (Box<Node>, u32) {
    let mut node = Box::new(Node::new());
    let mut gpu = v100();
    let gpu_id = gpu.card.gpu_id;
    let mut facts = GpuFacts::new(0x1920_00a1, 0x2684_10de, 0x1690_10de, 0xa1);
    facts.video = Some(region);
    facts.r620_identity.boot42 = Some(0x1920_00a1);
    gpu.facts = Some(facts);
    node.gpus.add(gpu).unwrap();
    node.gpu_open(0).unwrap();
    (node, gpu_id)
}

/// UVM VRAM chunks live in `Table::uvm_chunks`, never overlap RM objects, export pins, UVM
/// external mapping pins or each other, are never stored as client-0/handle-0 rows
/// (`drop_video_orphan` safety), and are accurately accounted in `video_allocated_bytes`,
/// `video_heap_stats`, `video_extents`, and `has_backing_ref`.
#[test]
fn uvm_chunks_never_overlap_objects_pins_or_each_other_and_count_as_used() {
    const KIND: u8 = crate::gpu::gsp_client::PTE_KIND_GENERIC_MEMORY;
    let mut table: Table = Table::new();
    let mut os = Recorder::default();

    // Occupy three distinct extents via an RM object, an export-only pin, and a UVM-only pin.
    let rm_obj = grant(&mut table, GPU, 1, 10);
    let exp_obj = grant(&mut table, GPU, 1, 11);
    let pin_obj = grant(&mut table, GPU, 1, 12);
    assert!(table.pin_export(exp_obj.gpu, exp_obj.backing));
    let uvm_pin = table.uvm_pin(1, 12).unwrap();
    for handle in [11, 12] {
        let removed = table.remove(1, handle).unwrap();
        assert!(table.release_backing(&removed, &mut os));
    }

    // Allocate two 2 MiB UVM VRAM chunks on GPU and one on GPU + 1.
    let (id1, base1) = table.alloc_uvm_chunk(GPU, &REGION, KIND).unwrap();
    let (id2, base2) = table.alloc_uvm_chunk(GPU, &REGION, KIND).unwrap();
    let (other_id, other_base) = table.alloc_uvm_chunk(GPU + 1, &REGION, KIND).unwrap();
    assert_ne!(id1, 0);
    assert_ne!(id2, 0);
    assert_ne!(id1, id2);
    assert_ne!(other_id, 0);
    assert_eq!(base1 % UVM_CHUNK_SIZE, 0);
    assert_eq!(base2 % UVM_CHUNK_SIZE, 0);
    assert_eq!(other_base % UVM_CHUNK_SIZE, 0);

    let ext1 = Extent {
        base: base1,
        last: base1 + UVM_CHUNK_SIZE - 1,
    };
    let ext2 = Extent {
        base: base2,
        last: base2 + UVM_CHUNK_SIZE - 1,
    };
    let overlaps = |a: Extent, b: Extent| a.base <= b.last && b.base <= a.last;
    for existing in [extent(&rm_obj), extent(&exp_obj), extent(&pin_obj)] {
        assert!(!overlaps(ext1, existing), "chunk 1 overlaps {existing:x?}");
        assert!(!overlaps(ext2, existing), "chunk 2 overlaps {existing:x?}");
    }
    assert!(!overlaps(ext1, ext2), "chunks must not overlap each other");

    // Subsequent RM `video_alloc` never collides with `uvm_chunks`.
    let rm_after = grant(&mut table, GPU, 1, 13);
    assert!(!overlaps(extent(&rm_after), ext1));
    assert!(!overlaps(extent(&rm_after), ext2));

    // Never stored as client-0/handle-0 rows: `drop_video_orphan` must not touch UVM chunks.
    assert!(table.find(0, 0).is_none());
    table.drop_video_orphan(GPU, base1);
    table.drop_video_orphan(GPU, base2);
    assert_eq!(table.uvm_chunk_count(GPU), 2);
    assert_eq!(table.uvm_chunk_count(GPU + 1), 1);

    // `has_backing_ref` recognizes UVM chunks per GPU.
    let backing1 = Backing::Video {
        offset: base1,
        bytes: UVM_CHUNK_SIZE,
        page: UVM_CHUNK_SIZE,
        pte_kind: KIND,
    };
    assert!(table.has_backing_ref(GPU, backing1));
    assert!(!table.has_backing_ref(GPU + 1, backing1));

    // Accounted accurately in `video_allocated_bytes`, `video_heap_stats`, and `video_extents`.
    let expected_gpu_bytes = size_of(&rm_obj)
        + size_of(&exp_obj)
        + size_of(&pin_obj)
        + size_of(&rm_after)
        + 2 * UVM_CHUNK_SIZE;
    assert_eq!(table.video_allocated_bytes(GPU), Ok(expected_gpu_bytes));
    assert_eq!(table.video_allocated_bytes(GPU + 1), Ok(UVM_CHUNK_SIZE));
    assert_eq!(
        table.video_heap_stats(GPU, REGION_EXTENT).map(|s| s.0),
        Ok(expected_gpu_bytes)
    );
    let extents = table.video_extents(GPU).unwrap();
    assert!(extents.contains(&ext1));
    assert!(extents.contains(&ext2));

    assert!(table.uvm_pin_put(uvm_pin, &mut os));
}

/// `release_uvm_chunk` routes through `release_backing`: normal frees return frames to the
/// allocator, stale-TLB frees (`video_reuse_blocked == true`) quarantine in `uvm_chunks` without
/// creating client-0/handle-0 rows, and S12 scrub-on-free submits async CE scrubs and cleans the
/// dirty set once retired.
#[test]
fn release_uvm_chunk_routes_through_release_backing_with_stale_tlb_and_scrub_on_free() {
    const KIND: u8 = crate::gpu::gsp_client::PTE_KIND_GENERIC_MEMORY;

    // 1) Normal unarmed release returns frames immediately.
    let mut table: Table = Table::new();
    let mut os = Recorder::default();
    let (id, base) = table.alloc_uvm_chunk(GPU, &REGION, KIND).unwrap();
    let backing = Backing::Video {
        offset: base,
        bytes: UVM_CHUNK_SIZE,
        page: UVM_CHUNK_SIZE,
        pte_kind: KIND,
    };
    assert_eq!(
        table.release_uvm_chunk(GPU, id, &mut os),
        UvmChunkRelease::Released
    );
    assert_eq!(table.uvm_chunk_count(GPU), 0);
    assert_eq!(table.video_allocated_bytes(GPU), Ok(0));
    assert!(!table.has_backing_ref(GPU, backing));
    assert_eq!(
        table.release_uvm_chunk(GPU, id, &mut os),
        UvmChunkRelease::NotFound
    );
    let (id_reused, base_reused) = table.alloc_uvm_chunk(GPU, &REGION, KIND).unwrap();
    assert_eq!(base_reused, base, "freed chunk frames are reusable");
    assert_eq!(
        table.release_uvm_chunk(GPU, id_reused, &mut os),
        UvmChunkRelease::Released
    );

    // 2) Stale-TLB quarantine (`video_reuse_blocked == true`) keeps frames out of allocator
    // without creating any client-0/handle-0 row in `objects`.
    let mut table: Table = Table::new();
    let mut os = Recorder {
        reuse_blocked: true,
        ..Recorder::default()
    };
    let (id, base) = table.alloc_uvm_chunk(GPU, &REGION, KIND).unwrap();
    assert_eq!(
        table.release_uvm_chunk(GPU, id, &mut os),
        UvmChunkRelease::Quarantined
    );
    assert!(
        table.objects.iter().flatten().next().is_none(),
        "must never create client-0/handle-0 rows"
    );
    table.drop_video_orphan(GPU, base);
    assert_eq!(table.uvm_chunk_count(GPU), 1);
    assert_eq!(table.uvm_chunk_quarantined_count(GPU), 1);
    assert_eq!(table.video_allocated_bytes(GPU), Ok(UVM_CHUNK_SIZE));
    assert!(table.has_backing_ref(GPU, backing));
    let (_, base_next) = table.alloc_uvm_chunk(GPU, &REGION, KIND).unwrap();
    assert!(base_next >= base + UVM_CHUNK_SIZE);
    // Even after TLBs clear, the previously quarantined chunk stays quarantined.
    os.reuse_blocked = false;
    assert_eq!(
        table.release_uvm_chunk(GPU, id, &mut os),
        UvmChunkRelease::Quarantined
    );
    assert_eq!(table.uvm_chunk_quarantined_count(GPU), 1);

    // 3) S12 scrub-on-free: Valid scrubber submits async CE scrub and cleans the dirty set;
    // Invalid scrubber leaves the extent dirty without submitting.
    let (mut table, mut os) = scrubbing();
    let (id1, base1) = table.alloc_uvm_chunk(GPU, &REGION, KIND).unwrap();
    let (id2, base2) = table.alloc_uvm_chunk(GPU, &REGION, KIND).unwrap();
    assert_eq!(
        table.release_uvm_chunk(GPU, id1, &mut os),
        UvmChunkRelease::Released
    );
    assert_eq!(os.scrub_submits, [(base1, UVM_CHUNK_SIZE)]);
    assert_eq!(os.scrub_kinds, [KIND]);
    assert_eq!(table.scrub.pending(), 1);
    // Pending scrub frames are not reallocated until retired.
    let (id3, base3) = table.alloc_uvm_chunk(GPU, &REGION, KIND).unwrap();
    assert_ne!(base3, base1);
    assert!(base3 >= base2 + UVM_CHUNK_SIZE);
    // Once retired, `base1` is allocatable again AND clean (removed from dirty set on submit).
    os.scrub_done = 101;
    assert_eq!(table.scrub_reap(GPU, &mut os), 1);
    let (_, base1_again) = table.alloc_uvm_chunk(GPU, &REGION, KIND).unwrap();
    assert_eq!(base1_again, base1);
    assert_eq!(
        table.zero_grant_dirty(
            &mut os,
            GPU,
            &Video {
                offset: base1,
                size: UVM_CHUNK_SIZE,
                page: UVM_CHUNK_SIZE,
                pte_kind: KIND,
            }
        ),
        GrantZero::Zeroed
    );
    assert_eq!(
        os.scrub_submits.len(),
        1,
        "scrubbed-on-free chunk must not be re-zeroed as dirty"
    );
    // Release `id2` while scrubber is Invalid: no submit, extent added to dirty set.
    table.scrub.dirty_take(REGION_EXTENT);
    os.scrubber = ScrubberState::Invalid;
    assert_eq!(
        table.release_uvm_chunk(GPU, id2, &mut os),
        UvmChunkRelease::Released
    );
    assert_eq!(os.scrub_submits.len(), 1);
    assert_eq!(
        table.scrub.dirty(),
        [Extent {
            base: base2,
            last: base2 + UVM_CHUNK_SIZE - 1,
        }]
    );
    let _ = id3;
}

/// Chunks quarantined on `UvmCh::Invalid` (`quarantine_uvm_chunk`) never return to the physical
/// allocator or scrubber, even if `release_uvm_chunk` is called later; cross-GPU slab IDs are
/// rejected without touching the owning GPU.
#[test]
fn quarantined_uvm_chunks_on_invalid_never_return_to_allocator_or_scrubber() {
    const KIND: u8 = crate::gpu::gsp_client::PTE_KIND_GENERIC_MEMORY;
    let (mut table, mut os) = scrubbing();
    let (id1, base1) = table.alloc_uvm_chunk(GPU, &REGION, KIND).unwrap();
    let (id2, base2) = table.alloc_uvm_chunk(GPU, &REGION, KIND).unwrap();

    assert!(!table.quarantine_uvm_chunk(GPU + 1, id1));
    assert_eq!(
        table.release_uvm_chunk(GPU + 1, id1, &mut os),
        UvmChunkRelease::NotFound
    );
    assert!(table.quarantine_uvm_chunk(GPU, id1));
    assert_eq!(table.uvm_chunk_quarantined_count(GPU), 1);

    // Subsequent release attempt on quarantined chunk is a no-op and submits zero scrubs.
    assert_eq!(
        table.release_uvm_chunk(GPU, id1, &mut os),
        UvmChunkRelease::Quarantined
    );
    assert!(os.scrub_submits.is_empty());
    assert!(table.objects.iter().flatten().next().is_none());
    table.drop_video_orphan(GPU, base1);
    assert_eq!(table.uvm_chunk_count(GPU), 2);
    assert_eq!(table.video_allocated_bytes(GPU), Ok(2 * UVM_CHUNK_SIZE));

    // Releasing the non-quarantined chunk still works normally, while `base1` stays blocked.
    assert_eq!(
        table.release_uvm_chunk(GPU, id2, &mut os),
        UvmChunkRelease::Released
    );
    assert_eq!(os.scrub_submits, [(base2, UVM_CHUNK_SIZE)]);
    os.scrub_done = 101;
    table.scrub_reap(GPU, &mut os);
    let (_, next_base) = table.alloc_uvm_chunk(GPU, &REGION, KIND).unwrap();
    assert_eq!(next_base, base2, "only non-quarantined frames return");
    assert_ne!(next_base, base1);
}

/// Session reset (`Table::drop_uvm_chunks`) and GPU detach (`ControlNode::detach_full`) drop all
/// live and quarantined UVM chunk slab IDs for the target GPU cleanly, leave other GPUs intact,
/// and mark dropped extents dirty when S12 scrub-on-free is armed so the teardown sweep zeroes
/// them.
#[test]
fn session_reset_and_detach_full_drop_all_uvm_chunks_for_gpu() {
    const KIND: u8 = crate::gpu::gsp_client::PTE_KIND_GENERIC_MEMORY;

    // 1) `Table::drop_uvm_chunks` drops live + quarantined chunks for `GPU`, keeps `GPU + 1`,
    // and marks dropped extents dirty when scrub-on-free is armed.
    let (mut table, mut os) = scrubbing();
    table.scrub.dirty_take(REGION_EXTENT);
    let (id_live, base_live) = table.alloc_uvm_chunk(GPU, &REGION, KIND).unwrap();
    let (id_quar, base_quar) = table.alloc_uvm_chunk(GPU, &REGION, KIND).unwrap();
    let (id_other, base_other) = table.alloc_uvm_chunk(GPU + 1, &REGION, KIND).unwrap();
    assert!(table.quarantine_uvm_chunk(GPU, id_quar));

    assert_eq!(table.drop_uvm_chunks(GPU), 2);
    assert_eq!(table.uvm_chunk_count(GPU), 0);
    assert_eq!(table.uvm_chunk_quarantined_count(GPU), 0);
    assert_eq!(table.video_allocated_bytes(GPU), Ok(0));
    assert_eq!(table.uvm_chunk_count(GPU + 1), 1);
    assert_eq!(table.video_allocated_bytes(GPU + 1), Ok(UVM_CHUNK_SIZE));
    assert_eq!(
        table.release_uvm_chunk(GPU, id_live, &mut os),
        UvmChunkRelease::NotFound
    );
    assert_eq!(
        table.release_uvm_chunk(GPU, id_quar, &mut os),
        UvmChunkRelease::NotFound
    );
    // Both dropped extents are dirty so `sweep_skip` does not skip them.
    let (kind, skip) = table.sweep_skip(GPU, 0).unwrap();
    assert_eq!(kind, SweepSkip::ScrubbedOnFree);
    let covered = |at: u64| skip.iter().any(|e| e.base <= at && at <= e.last);
    assert!(!covered(base_live));
    assert!(!covered(base_quar));
    assert_eq!(
        table.release_uvm_chunk(GPU + 1, id_other, &mut os),
        UvmChunkRelease::Released
    );
    let _ = base_other;

    // 2) `ControlNode::detach_full` drops all UVM chunks of the detached GPU.
    let (mut node, gpu_id) = r620_node(REGION);
    let mut os = Recorder::default();
    let (c1, _) = node
        .alloc_uvm_vram_chunk(&mut os, &mut NoEngine, gpu_id, KIND)
        .unwrap();
    let (c2, _) = node
        .alloc_uvm_vram_chunk(&mut os, &mut NoEngine, gpu_id, KIND)
        .unwrap();
    assert_eq!(
        node.free_uvm_vram_chunk(&mut os, &mut NoEngine, gpu_id, c2, true),
        UvmChunkRelease::Quarantined
    );
    assert_eq!(node.classes.memory.uvm_chunk_count(gpu_id), 2);
    node.detach_full(&mut os, &mut NoEngine, gpu_id);
    assert_eq!(node.classes.memory.uvm_chunk_count(gpu_id), 0);
    assert_eq!(node.classes.memory.video_allocated_bytes(gpu_id), Ok(0));
    assert_eq!(
        node.free_uvm_vram_chunk(&mut os, &mut NoEngine, gpu_id, c1, false),
        UvmChunkRelease::NotFound
    );
}

/// `Bound::video_grant` preserves `zero = true` for normal RM grants while UVM chunk grants
/// (`alloc_uvm_vram_chunk`) pass `zero = false` (skipping BAR1/CE zeroing per stock
/// `uvm_va_block.c:2740-2850`), while still waiting for pending S12 scrubs on `NO_MEMORY` and
/// quarantining forever on `quarantine = true` (`UvmCh::Invalid`).
#[test]
fn control_node_video_grant_and_uvm_vram_chunk_zero_flag_and_scrub_retry() {
    const KIND: u8 = crate::gpu::gsp_client::PTE_KIND_GENERIC_MEMORY;

    // 1) `zero = true` zeroes via R620 `zero_video`; `alloc_uvm_vram_chunk` (`zero = false`) does not.
    let (mut node, gpu_id) = r620_node(REGION);
    let mut os = Recorder::default();
    let g_zeroed = node
        .video_grant(
            &mut os,
            &mut NoEngine,
            gpu_id,
            UVM_CHUNK_SIZE,
            UVM_CHUNK_SIZE,
            KIND,
            true,
        )
        .unwrap();
    assert_eq!(os.zeroed, [(g_zeroed.offset, UVM_CHUNK_SIZE)]);

    os.zeroed.clear();
    let (slab_id, phys) = node
        .alloc_uvm_vram_chunk(&mut os, &mut NoEngine, gpu_id, KIND)
        .unwrap();
    assert_eq!(phys, REGION.base);
    assert!(
        os.zeroed.is_empty() && os.scrub_submits.is_empty(),
        "UVM chunk grant passes zero=false"
    );
    assert_eq!(
        node.classes.memory.video_allocated_bytes(gpu_id),
        Ok(UVM_CHUNK_SIZE)
    );

    // 2) With S12 scrub-on-free Valid on a 1-chunk region: freeing submits async scrub; the next
    // `alloc_uvm_vram_chunk` hits NO_MEMORY, waits on the pending scrub, retries once, and succeeds
    // without calling `zero_video` or submitting a synchronous zero.
    let tiny = VideoRegion {
        base: 0x20_0000,
        last: 0x3f_ffff,
    };
    let (mut node, gpu_id) = r620_node(tiny);
    let mut os = Recorder {
        scrubber: ScrubberState::Valid,
        ..Recorder::default()
    };
    let (c1, p1) = node
        .alloc_uvm_vram_chunk(&mut os, &mut NoEngine, gpu_id, KIND)
        .unwrap();
    assert_eq!(p1, tiny.base);
    assert!(os.zeroed.is_empty() && os.scrub_submits.is_empty());
    // Region is full -> second chunk fails with NO_MEMORY.
    assert_eq!(
        node.alloc_uvm_vram_chunk(&mut os, &mut NoEngine, gpu_id, KIND),
        Err(status::NO_MEMORY)
    );
    // Free c1 -> queues async CE scrub (id 101).
    assert_eq!(
        node.free_uvm_vram_chunk(&mut os, &mut NoEngine, gpu_id, c1, false),
        UvmChunkRelease::Released
    );
    assert_eq!(os.scrub_submits, [(tiny.base, UVM_CHUNK_SIZE)]);
    assert_eq!(node.classes.memory.scrub.pending(), 1);
    // Next UVM grant waits for scrub 101 and succeeds with zero synchronous zeroing.
    let (c2, p2) = node
        .alloc_uvm_vram_chunk(&mut os, &mut NoEngine, gpu_id, KIND)
        .unwrap();
    assert_eq!(p2, tiny.base);
    assert_eq!(os.scrub_waits, [101]);
    assert!(os.zeroed.is_empty());
    assert_eq!(os.scrub_submits.len(), 1);
    // Quarantine c2 (`UvmCh::Invalid`) -> region stays exhausted forever until session reset.
    assert_eq!(
        node.free_uvm_vram_chunk(&mut os, &mut NoEngine, gpu_id, c2, true),
        UvmChunkRelease::Quarantined
    );
    assert_eq!(
        node.alloc_uvm_vram_chunk(&mut os, &mut NoEngine, gpu_id, KIND),
        Err(status::NO_MEMORY)
    );
    assert_eq!(node.drop_uvm_vram_chunks(gpu_id), 1);
    let (_, p3) = node
        .alloc_uvm_vram_chunk(&mut os, &mut NoEngine, gpu_id, KIND)
        .unwrap();
    assert_eq!(p3, tiny.base);
    let _ = slab_id;
}
