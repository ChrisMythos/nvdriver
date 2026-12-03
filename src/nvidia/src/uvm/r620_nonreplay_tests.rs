//! Tests of `r620_nonreplay` (managed plan S4a): the client shadow fault buffer's layout and queue against vectors the
//! stock code produced (`tools/gen_uvm_nr_queue_vectors.py`: the 620.73.04 `Queue`, `circularQueue*NonManaged_IMPL`,
//! the REGISTER / UNREGISTER parameter types and the CHRAM fields, compiled and run), the geometry, and the service of
//! one fault against a model of the driver.
extern crate std;

use super::r620_faults::{Aperture, DecodeCtx, EngineType, Fault, InstanceEntry, Lookup};
use super::r620_nonreplay::*;
use super::r620_service::Serviced;
use std::vec;
use std::vec::Vec;

#[allow(clippy::type_complexity)]
mod vectors {
    include!("r620_nonreplay_vectors.rs");
}

#[test]
fn the_layouts_are_the_stock_headers() {
    assert_eq!(QUEUE_BYTES, vectors::QUEUE_SIZEOF);
    assert_eq!(
        [
            QUEUE_CAPACITY,
            QUEUE_ALLOCATOR,
            QUEUE_DATA,
            QUEUE_MSG_SIZE,
            QUEUE_GET,
            QUEUE_PUT
        ],
        vectors::QUEUE_OFFSETS
    );
    assert_eq!(REGISTER_SHADOW_CMD, vectors::REGISTER_CMD);
    assert_eq!(UNREGISTER_SHADOW_CMD, vectors::UNREGISTER_CMD);
    assert_eq!(SHADOW_MAX_PAGES, vectors::MAX_PAGES);
    assert_eq!(FAULT_BUFFER_NON_REPLAYABLE, vectors::NON_REPLAYABLE);
    assert_eq!(REGISTER_SHADOW_PARAMS, vectors::REGISTER_SIZEOF);
    assert_eq!(
        [
            REGISTER_QUEUE_OFFSET,
            REGISTER_SIZE_OFFSET,
            REGISTER_METADATA_SIZE_OFFSET,
            REGISTER_PTE_OFFSET,
            REGISTER_TYPE_OFFSET,
            REGISTER_SHARED_OFFSET
        ],
        vectors::REGISTER_OFFSETS
    );
    assert_eq!(UNREGISTER_SHADOW_PARAMS, vectors::UNREGISTER_SIZEOF);
    assert_eq!(unregister_params(), [0, 0, 0, 0]);
    // the control table (580.178.04's; the sizes agree with 620's headers above)
    let size = |id: u32| {
        crate::rmapi::control_table::METHODS
            .iter()
            .find(|m| m.id == id)
            .map(|m| m.param_size as usize)
    };
    assert_eq!(size(REGISTER_SHADOW_CMD), Some(REGISTER_SHADOW_PARAMS));
    assert_eq!(size(UNREGISTER_SHADOW_CMD), Some(UNREGISTER_SHADOW_PARAMS));
    assert_eq!(
        size(REPORT_NON_REPLAYABLE_CMD),
        Some(REPORT_NON_REPLAYABLE_PARAMS)
    );
}

#[test]
fn the_chram_clear_is_the_stock_hal_s() {
    assert_eq!(chram_channel(0, 9), vectors::CHRAM_CHANNEL_9);
    assert_eq!(
        chram_channel(0x30_0000, 9),
        0x30_0000 + vectors::CHRAM_CHANNEL_9
    );
    let (mask, value) = clear_faulted(EngineType::Host).unwrap();
    assert_eq!(mask, vectors::PBDMA_FAULTED_MASK);
    assert_eq!(mask >> mask.trailing_zeros(), vectors::PBDMA_FAULTED_TRUE);
    assert_eq!(value, vectors::RESET_PBDMA_FAULTED);
    let (mask, value) = clear_faulted(EngineType::Ce).unwrap();
    assert_eq!(mask, vectors::ENG_FAULTED_MASK);
    assert_eq!(mask >> mask.trailing_zeros(), vectors::ENG_FAULTED_TRUE);
    assert_eq!(value, vectors::RESET_ENG_FAULTED);
    assert_eq!(clear_faulted(EngineType::Graphics), None);
    assert_eq!(
        RUNLIST_INTERNAL_DOORBELL,
        vectors::RUNLIST_INTERNAL_DOORBELL
    );
    for chid in [0u32, 8, 511, 2047, 0xfff, 0x1234] {
        assert_eq!(doorbell_token(chid), chid & vectors::DOORBELL_CHID_MASK);
    }
}

/// The queue header and packets as plain memory, written as the producer (the stock push in the vectors) left them.
struct Mem {
    header: [u64; QUEUE_BYTES / 8],
    packets: Vec<[u32; 8]>,
    fences: u32,
}

impl Mem {
    fn new(capacity: u32) -> Self {
        Self {
            header: [0xa5a5_a5a5_a5a5_a5a5; QUEUE_BYTES / 8],
            packets: vec![[0; 8]; capacity as usize],
            fences: 0,
        }
    }
}

impl QueueMem for Mem {
    fn rd64(&mut self, offset: usize) -> u64 {
        self.header[offset / 8]
    }
    fn wr64(&mut self, offset: usize, value: u64) {
        self.header[offset / 8] = value;
    }
    fn packet(&mut self, index: u64) -> [u32; 8] {
        self.packets[index as usize]
    }
    fn fence_load(&mut self) {
        self.fences += 1;
    }
}

#[test]
fn init_writes_what_the_stock_init_writes() {
    let mut m = Mem::new(7);
    queue_init(&mut m, 7);
    let got = [
        m.header[QUEUE_CAPACITY / 8],
        m.header[QUEUE_ALLOCATOR / 8],
        m.header[QUEUE_DATA / 8],
        m.header[QUEUE_MSG_SIZE / 8],
        m.header[QUEUE_GET / 8],
        m.header[QUEUE_PUT / 8],
    ];
    assert_eq!(got, vectors::QUEUE_INIT_7);
}

#[test]
fn pops_follow_the_stock_queue_traces() {
    let mut pops = 0;
    for &(capacity, writes, steps) in vectors::QCASES {
        let mut m = Mem::new(capacity);
        queue_init(&mut m, capacity);
        for (n, s) in steps.iter().enumerate() {
            if s.push != 0 {
                // the producer's copies, then its PUT store (queue.c:203-214)
                for &(index, w) in &writes[s.first as usize..(s.first + s.count) as usize] {
                    m.packets[index as usize] = w;
                }
                assert_eq!(s.count, s.done, "case {capacity} step {n}");
                m.header[QUEUE_PUT / 8] = s.put;
                assert_eq!(pending(&mut m, capacity), s.get != s.put);
                continue;
            }
            let got = pop(&mut m, capacity);
            if s.done == 1 {
                assert_eq!(got, Popped::Packet(s.popped), "case {capacity} step {n}");
                pops += 1;
            } else {
                assert_eq!(got, Popped::Empty, "case {capacity} step {n}");
            }
            assert_eq!(m.header[QUEUE_GET / 8], s.get, "case {capacity} step {n}");
            assert_eq!(m.header[QUEUE_PUT / 8], s.put, "case {capacity} step {n}");
        }
    }
    assert!(pops > 100, "the traces pop {pops} packets");
}

#[test]
fn a_header_nobody_wrote_is_not_trusted() {
    let mut m = Mem::new(4);
    queue_init(&mut m, 4);
    m.header[QUEUE_PUT / 8] = 4;
    assert_eq!(pop(&mut m, 4), Popped::Corrupt);
    assert!(!pending(&mut m, 4));
    queue_init(&mut m, 4);
    m.header[QUEUE_MSG_SIZE / 8] = 64;
    m.header[QUEUE_PUT / 8] = 1;
    assert_eq!(pop(&mut m, 4), Popped::Corrupt);
    queue_init(&mut m, 4);
    m.header[QUEUE_CAPACITY / 8] = 5;
    m.header[QUEUE_PUT / 8] = 1;
    assert_eq!(pop(&mut m, 4), Popped::Corrupt);
    // nothing was written back
    assert_eq!(m.header[QUEUE_GET / 8], 0);
}

#[test]
fn the_geometry_is_cpu_rm_s() {
    // run 052's non-replayable size (0x220c20) with a metadata size of 0: 545 pages, 69729 packets
    let g = ShadowGeometry::new(0x22_0c20, 0).unwrap();
    assert_eq!((g.pages, g.capacity), (545, 0x22_0c20 / 32));
    let g = ShadowGeometry::new(0x1000, 0x20).unwrap();
    assert_eq!(g.pages, 2);
    assert_eq!(ShadowGeometry::new(0, 0x1000), Err(ShadowUnfit::Empty));
    assert_eq!(ShadowGeometry::new(0x10, 0), Err(ShadowUnfit::Empty));
    assert_eq!(
        ShadowGeometry::new(3000 * 0x1000, 1),
        Err(ShadowUnfit::TooManyPages(3001))
    );
    assert!(ShadowGeometry::new(3000 * 0x1000, 0).is_ok());
}

#[test]
fn the_register_parameters_are_the_header_layout() {
    let mut p = vec![0xeeu8; REGISTER_SHADOW_PARAMS];
    let g = ShadowGeometry::new(0x22_0c20, 0x40).unwrap();
    register_header(&mut p, 0x7fff_1234_5000, &g).unwrap();
    for i in 0..g.pages {
        assert!(register_pte(
            &mut p,
            i,
            0x7fff_0000_0000 + u64::from(i) * 0x1000
        ));
    }
    assert!(!register_pte(&mut p, SHADOW_MAX_PAGES, 0));
    let rd64 = |at: usize| u64::from_le_bytes(p[at..at + 8].try_into().unwrap());
    let rd32 = |at: usize| u32::from_le_bytes(p[at..at + 4].try_into().unwrap());
    assert_eq!(rd64(vectors::REGISTER_OFFSETS[0]), 0x7fff_1234_5000);
    assert_eq!(rd32(vectors::REGISTER_OFFSETS[1]), 0x22_0c20);
    assert_eq!(rd32(vectors::REGISTER_OFFSETS[2]), 0x40);
    assert_eq!(rd64(vectors::REGISTER_OFFSETS[3]), 0x7fff_0000_0000);
    assert_eq!(
        rd64(vectors::REGISTER_OFFSETS[3] + 8 * (g.pages as usize - 1)),
        0x7fff_0000_0000 + u64::from(g.pages - 1) * 0x1000
    );
    assert_eq!(rd64(vectors::REGISTER_OFFSETS[3] + 8 * g.pages as usize), 0);
    assert_eq!(rd32(vectors::REGISTER_OFFSETS[4]), vectors::NON_REPLAYABLE);
    assert_eq!(rd64(vectors::REGISTER_OFFSETS[5]), 0);
    assert!(register_header(&mut p[..100], 0, &g).is_none());
}

// ---- one fault's service ----

const CTX: DecodeCtx = DecodeCtx {
    utlb_per_gpc: 13,
    utlb_count: 156,
    cpu_va_bits: 48,
};
const INST: u64 = 0x5_d27e_b000;
const PDB: u64 = 0x1_2345_6000;

/// A CE (client 0x20, HUB) fault on `addr` of the channel at `inst`, of fault type `ty` (2: PTE), access `access`.
fn ce_packet(inst: u64, addr: u64, ty: u32, access: u32, client: u32) -> [u32; 8] {
    [
        (inst as u32 & !0xfff),
        (inst >> 32) as u32,
        addr as u32 & !0xfff,
        (addr >> 32) as u32,
        1,
        0,
        0x0f,
        ty | (client << 8) | (access << 16) | (1 << 20) | (1 << 30) | (1 << 31),
    ]
}

#[derive(Debug, PartialEq, Eq)]
enum Ev {
    Service(u64, u64),
    Clear(u32, EngineType),
    Kill(u32),
}

struct Driver {
    managed: bool,
    clear_ok: bool,
    fail: bool,
    log: Vec<Ev>,
}

impl NrIo for Driver {
    fn service_fault(&mut self, pdb: u64, f: &Fault) -> Serviced {
        self.log.push(Ev::Service(pdb, f.fault_address));
        if self.fail {
            Serviced::Failed(-110)
        } else if self.managed {
            Serviced::Mapped
        } else {
            Serviced::NotManaged
        }
    }
    fn clear_faulted(&mut self, ch: &NrChannel, engine: EngineType) -> Result<(), ClearError> {
        self.log.push(Ev::Clear(ch.chid, engine));
        if self.clear_ok {
            Ok(())
        } else {
            Err(ClearError::NotFaulted)
        }
    }
    fn kill(&mut self, ch: &NrChannel, _packet: &[u32; 8]) {
        self.log.push(Ev::Kill(ch.chid));
    }
}

fn table() -> Vec<InstanceEntry> {
    vec![InstanceEntry {
        aperture: Aperture::Vid,
        inst_ptr: INST,
        runlist: 2,
        tsg_id: 1,
        in_subctx: true,
        subctx_id: 0,
        tsg_max_subctx: 64,
        smc_ve_id_offset: 0,
        va_space: PDB,
        chid: 9,
    }]
}

fn driver(managed: bool) -> Driver {
    Driver {
        managed,
        clear_ok: true,
        fail: false,
        log: Vec::new(),
    }
}

#[test]
fn a_managed_ce_fault_is_serviced_then_its_channel_cleared() {
    let mut d = driver(true);
    let (f, out) = service_one(
        &mut d,
        &table(),
        &CTX,
        &ce_packet(INST, 0x7f00_0020_1000, 2, 1, 0x20),
    );
    assert_eq!(f.engine_type, EngineType::Ce);
    assert!(!f.is_replayable);
    let ch = NrChannel {
        chid: 9,
        runlist: 2,
        pdb: PDB,
    };
    assert_eq!(out, NrOutcome::Serviced(ch));
    assert_eq!(
        d.log,
        [
            Ev::Service(PDB, 0x7f00_0020_1000),
            Ev::Clear(9, EngineType::Ce)
        ]
    );
}

#[test]
fn a_host_fault_clears_the_pbdma_bit() {
    let mut d = driver(true);
    let (_, out) = service_one(&mut d, &table(), &CTX, &ce_packet(INST, 0x1000, 2, 0, 0x06));
    assert!(matches!(out, NrOutcome::Serviced(_)));
    assert_eq!(d.log[1], Ev::Clear(9, EngineType::Host));
}

#[test]
fn outside_a_managed_block_or_fatal_kills_the_channel() {
    let mut d = driver(false);
    let (_, out) = service_one(&mut d, &table(), &CTX, &ce_packet(INST, 0x1000, 2, 0, 0x20));
    assert!(matches!(out, NrOutcome::Killed(_)));
    assert_eq!(d.log, [Ev::Service(PDB, 0x1000), Ev::Kill(9)]);
    // a fatal type (UNBOUND_INST_BLOCK, 0x4 in hwref/turing/tu102/dev_fault.h:205) is never serviced
    let mut d = driver(true);
    let (_, out) = service_one(
        &mut d,
        &table(),
        &CTX,
        &ce_packet(INST, 0x1000, 0x04, 0, 0x20),
    );
    assert!(matches!(out, NrOutcome::Killed(_)));
    assert_eq!(d.log, [Ev::Kill(9)]);
    // a clear that fails kills it too; a failed invalidate kills it and reports the errno
    let mut d = driver(true);
    d.clear_ok = false;
    let (_, out) = service_one(&mut d, &table(), &CTX, &ce_packet(INST, 0x1000, 2, 0, 0x20));
    assert!(matches!(
        out,
        NrOutcome::ClearFailed(_, ClearError::NotFaulted)
    ));
    assert_eq!(d.log.last(), Some(&Ev::Kill(9)));
    let mut d = driver(true);
    d.fail = true;
    let (_, out) = service_one(&mut d, &table(), &CTX, &ce_packet(INST, 0x1000, 2, 0, 0x20));
    assert!(matches!(out, NrOutcome::Failed(_, -110)));
}

#[test]
fn an_unknown_instance_is_ignored() {
    let mut d = driver(true);
    let (_, out) = service_one(
        &mut d,
        &table(),
        &CTX,
        &ce_packet(INST + 0x1000, 0x1000, 2, 0, 0x20),
    );
    assert_eq!(out, NrOutcome::Ignored(Lookup::UnknownInstance));
    assert!(d.log.is_empty());
}

#[test]
fn a_runlist_finds_its_first_engine_s_bases() {
    let bases = [
        RunlistBases {
            runlist: 0,
            runlist_pri_base: 0x2000,
            chram_pri_base: 0x3000,
        },
        RunlistBases {
            runlist: 2,
            runlist_pri_base: 0x2400,
            chram_pri_base: 0x3400,
        },
        RunlistBases {
            runlist: 2,
            runlist_pri_base: 0xdead,
            chram_pri_base: 0xbeef,
        },
    ];
    assert_eq!(bases_of(&bases, 2).map(|b| b.chram_pri_base), Some(0x3400));
    assert_eq!(bases_of(&bases, 5), None);
}
