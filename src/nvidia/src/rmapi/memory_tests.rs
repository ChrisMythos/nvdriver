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
use super::client::UserWrites;
use super::escape;
use super::gpu::GpuFacts;
use super::memory::{
    zero_grant, Backing, Extent, GrantZero, MappingContext, NoOs, Object, OsMemory, OsToken,
    ScrubFailure, ScrubberState, Table, Video, VideoRegion, PARAMS,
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
        self.scrub_wait_failure.map_or(Ok(id), Err)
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
fn grant(table: &mut Table, gpu: u32, client: u32, handle: u32) -> Object {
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
