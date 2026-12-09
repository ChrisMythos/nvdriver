//! Tests of `managed`: block geometry against stock's formulas (uvm_va_range.c:118-134, 2026-2052), page masks,
//! and `block_select_processor_residency` branch by branch (uvm_va_block.c:11283-11446).
use super::managed::*;
use super::va_space::{ProcessorId, ReadDuplicationPolicy};

const MIB: u64 = 1 << 20;

fn geometry(start: u64, len: u64) -> RangeGeometry {
    RangeGeometry::new(start, start + len - 1).unwrap()
}

/// Stock's arithmetic, written out independently: `(ALIGN_UP(end) - ALIGN_DOWN(start)) / 2M`.
fn stock_num_blocks(start: u64, end: u64) -> u64 {
    let a = start & !(VA_BLOCK_SIZE - 1);
    let b = (end + VA_BLOCK_SIZE - 1) & !(VA_BLOCK_SIZE - 1);
    (b - a) / VA_BLOCK_SIZE
}

#[test]
fn block_geometry_matches_stock_formulas() {
    let cases = [
        (0x7f00_0000_0000u64, 16 * MIB),      // aligned, 8 full blocks
        (0x7f00_0010_0000, 16 * MIB),         // 1 MiB into a window: 9 blocks, both edges partial
        (0x7f00_0000_0000, 3 * MIB + 0x3000), // partial last block
        (0x7f00_001f_f000, 0x2000),           // two pages straddling a window boundary
        (0x7f00_0000_5000, 0x1000),           // one page
        (0x7f00_0000_0000, 2 * MIB),          // exactly one window
        (0x7f00_0000_1000, 2 * MIB - 0x2000), // inside one window, both edges trimmed
        (0x2_0000_0000, 256 * MIB),           // the bench's 256 MiB
    ];
    for (start, len) in cases {
        let g = geometry(start, len);
        let end = start + len - 1;
        assert_eq!(
            g.num_blocks() as u64,
            stock_num_blocks(start, end),
            "{start:#x}+{len:#x}"
        );
        let mut next = start;
        for i in 0..g.num_blocks() {
            let b = g.block(i).unwrap();
            // block_calc_start / block_calc_end
            let window = (start & !(VA_BLOCK_SIZE - 1)) + i as u64 * VA_BLOCK_SIZE;
            assert_eq!(b.start, start.max(window));
            assert_eq!(b.end, end.min(window + VA_BLOCK_SIZE - 1));
            assert_eq!(b.window(), window);
            // contiguous and covering
            assert_eq!(b.start, next);
            next = b.end + 1;
            assert_eq!(g.block_index(b.start), Some(i));
            assert_eq!(g.block_index(b.end), Some(i));
            assert_eq!(b.num_pages() as u64 * PAGE_SIZE, b.size());
            assert_eq!(b.is_full_window(), b.size() == VA_BLOCK_SIZE);
            assert_eq!(b.window_mask().weight() as usize, b.num_pages());
            assert_eq!(b.window_page(0) as u64, (b.start - window) / PAGE_SIZE);
        }
        assert_eq!(next, end + 1);
        assert!(g.block(g.num_blocks()).is_none());
        assert_eq!(g.block_index(start.wrapping_sub(1)), None);
        assert_eq!(g.block_index(end + 1), None);
    }
}

#[test]
fn block_page_index_and_regions() {
    let g = geometry(0x7f00_0010_0000, 4 * MIB);
    let b = g.block(0).unwrap();
    assert_eq!(b.start, 0x7f00_0010_0000);
    assert_eq!(b.end, 0x7f00_001f_ffff);
    assert_eq!(b.num_pages(), 256);
    assert_eq!(b.page_index(0x7f00_0010_0000), Some(0));
    assert_eq!(b.page_index(0x7f00_001f_f123), Some(255));
    assert_eq!(b.page_index(0x7f00_0020_0000), None);
    assert_eq!(b.page_address(3), 0x7f00_0010_3000);
    assert_eq!(b.window_page(0), 256);
    assert_eq!(b.region(), BlockRegion::new(0, 256));
    assert_eq!(
        b.region_from_start_end(0x7f00_0010_2000, 0x7f00_0010_4fff),
        Some(BlockRegion::new(2, 5))
    );
    assert_eq!(
        b.region_from_start_end(0x7f00_0000_0000, 0x7f00_0010_0fff),
        Some(BlockRegion::new(0, 1))
    );
    assert_eq!(
        b.region_from_start_end(0x7f00_0020_0000, 0x7f00_0030_0000),
        None
    );
    assert!(BlockRegion::new(0, 10).contains_region(BlockRegion::new(2, 10)));
    assert!(!BlockRegion::new(0, 10).contains_region(BlockRegion::new(2, 11)));
}

#[test]
fn page_mask_operations() {
    let mut m = PageMask::empty();
    assert!(m.is_empty());
    assert_eq!(m.bounds(), None);
    m.region_fill(BlockRegion::new(60, 70));
    assert_eq!(m.weight(), 10);
    assert!(m.test(60) && m.test(63) && m.test(64) && m.test(69));
    assert!(!m.test(59) && !m.test(70));
    assert_eq!(m.bounds(), Some(BlockRegion::new(60, 70)));
    m.clear(64);
    assert_eq!(m.weight(), 9);
    let full = PageMask::of_region(BlockRegion::new(0, PAGES_PER_BLOCK));
    assert!(full.is_full());
    assert_eq!(full.weight() as usize, PAGES_PER_BLOCK);
    assert_eq!(full.and_not(&m).weight() as usize, PAGES_PER_BLOCK - 9);
    assert_eq!(full.and(&m), m);
    m.region_clear(BlockRegion::new(0, PAGES_PER_BLOCK));
    assert!(m.is_empty());
    // out-of-range pages are ignored, as no block has them
    m.set(PAGES_PER_BLOCK);
    assert!(m.is_empty());
    assert!(!m.test(PAGES_PER_BLOCK));
}

#[test]
fn access_type_mask_highest_and_lowest() {
    let m = access_bit(AccessType::Read) | access_bit(AccessType::AtomicWeak);
    assert_eq!(access_mask_highest(m), Some(AccessType::AtomicWeak));
    assert_eq!(access_mask_lowest(m), Some(AccessType::Read));
    assert_eq!(
        access_mask_highest(access_bit(AccessType::Prefetch)),
        Some(AccessType::Prefetch)
    );
    assert_eq!(access_mask_highest(0), None);
    assert_eq!(access_mask_lowest(1 << 5), None);
}

const CPU: ProcessorId = ProcessorId::Cpu;
const GPU0: ProcessorId = ProcessorId::Gpu(0);
const GPU1: ProcessorId = ProcessorId::Gpu(1);

fn all_access(_: ProcessorId, _: ProcessorId) -> bool {
    true
}

fn no_access_to_gpu1(mem: ProcessorId, from: ProcessorId) -> bool {
    mem != GPU1 || from == GPU1
}

fn no_atomics(_: ProcessorId, _: ProcessorId) -> bool {
    false
}

fn nvlink_atomics(res: ProcessorId, p: ProcessorId) -> bool {
    matches!((res, p), (ProcessorId::Gpu(_), ProcessorId::Gpu(_)))
}

fn query<'a>(
    processor: ProcessorId,
    access: AccessType,
    resident: &'a [ProcessorId],
) -> ResidencyQuery<'a> {
    ResidencyQuery {
        processor,
        access_type_mask: access_bit(access),
        read_duplication: ReadDuplicationPolicy::Unset,
        preferred_location: None,
        accessed_by: ProcessorMask::default(),
        page_read_duplicated: false,
        thrashing_hint: ThrashingHint::None,
        operation: ServiceOperation::ReplayableFaults,
        force_sysmem: false,
        resident_closest_first: resident,
        accessible_from: &all_access,
        has_native_atomics: &no_atomics,
        map_remote_on_native_atomics_fault: false,
        remote_mm: false,
    }
}

#[test]
fn residency_force_sysmem_and_read_duplication() {
    let mut q = query(GPU0, AccessType::Write, &[CPU]);
    q.force_sysmem = true;
    assert_eq!(select_processor_residency(&q), (CPU, false));

    // read duplication enabled: a read duplicates to the faulting processor, a write moves there without it
    let mut q = query(GPU0, AccessType::Read, &[CPU]);
    q.read_duplication = ReadDuplicationPolicy::Enabled;
    assert_eq!(select_processor_residency(&q), (GPU0, true));
    q.access_type_mask = access_bit(AccessType::Prefetch);
    assert_eq!(select_processor_residency(&q), (GPU0, true));
    q.access_type_mask = access_bit(AccessType::Write) | access_bit(AccessType::Read);
    assert_eq!(select_processor_residency(&q), (GPU0, false));

    // an already read-duplicated page: duplicated again unless the policy is Disabled or the page is pinned
    let mut q = query(GPU0, AccessType::Read, &[CPU]);
    q.page_read_duplicated = true;
    assert_eq!(select_processor_residency(&q), (GPU0, true));
    q.read_duplication = ReadDuplicationPolicy::Disabled;
    assert_eq!(select_processor_residency(&q), (GPU0, false));
    q.read_duplication = ReadDuplicationPolicy::Unset;
    q.thrashing_hint = ThrashingHint::Pin { residency: CPU };
    assert_eq!(select_processor_residency(&q), (CPU, false));
}

#[test]
fn residency_preferred_location_and_pin() {
    // the faulting processor is the preferred location: always migrate there
    let mut q = query(GPU0, AccessType::Read, &[CPU]);
    q.preferred_location = Some(GPU0);
    assert_eq!(select_processor_residency(&q), (GPU0, false));
    // a pin hint keeps the pinned residency
    let mut q = query(GPU0, AccessType::Write, &[CPU]);
    q.thrashing_hint = ThrashingHint::Pin { residency: CPU };
    assert_eq!(select_processor_residency(&q), (CPU, false));
    // throttle is not a pin
    q.thrashing_hint = ThrashingHint::Throttle;
    assert_eq!(select_processor_residency(&q), (GPU0, false));
}

#[test]
fn residency_not_resident_anywhere() {
    // nowhere: the preferred location when the faulting processor can reach it, else the faulting processor
    let mut q = query(CPU, AccessType::Write, &[]);
    assert_eq!(select_processor_residency(&q), (CPU, false));
    q.preferred_location = Some(GPU0);
    assert_eq!(select_processor_residency(&q), (GPU0, false));
    q.preferred_location = Some(GPU1);
    q.accessible_from = &no_access_to_gpu1;
    assert_eq!(select_processor_residency(&q), (CPU, false));
    // a GPU's first touch of an unpopulated page: the GPU
    let q = query(GPU0, AccessType::Write, &[]);
    assert_eq!(select_processor_residency(&q), (GPU0, false));
}

#[test]
fn residency_accessed_by_keeps_the_copy() {
    let mut q = query(GPU0, AccessType::Write, &[CPU]);
    q.accessed_by = ProcessorMask::default().with(GPU0);
    assert_eq!(select_processor_residency(&q), (CPU, false));
    // not for access counters
    q.operation = ServiceOperation::AccessCounters;
    assert_eq!(select_processor_residency(&q), (GPU0, false));
    // not when the copy is out of reach
    let mut q = query(GPU0, AccessType::Write, &[GPU1]);
    q.accessed_by = ProcessorMask::default().with(GPU0);
    q.accessible_from = &no_access_to_gpu1;
    assert_eq!(select_processor_residency(&q), (GPU0, false));
}

#[test]
fn residency_remote_atomics() {
    let mut q = query(GPU0, AccessType::AtomicStrong, &[GPU1]);
    q.has_native_atomics = &nvlink_atomics;
    // the module parameter is off by default: migrate
    assert_eq!(select_processor_residency(&q), (GPU0, false));
    q.map_remote_on_native_atomics_fault = true;
    assert_eq!(select_processor_residency(&q), (GPU1, false));
    // a mask with a non-atomic access does not count
    q.access_type_mask |= access_bit(AccessType::Write);
    assert_eq!(select_processor_residency(&q), (GPU0, false));
    // never toward sysmem
    let mut q = query(GPU0, AccessType::AtomicStrong, &[CPU]);
    q.has_native_atomics = &all_access;
    q.map_remote_on_native_atomics_fault = true;
    assert_eq!(select_processor_residency(&q), (GPU0, false));
}

#[test]
fn residency_preferred_elsewhere_and_remote_cpu_fault() {
    // resident on the CPU, preferred on GPU1, GPU0 faults: move to the preferred location
    let mut q = query(GPU0, AccessType::Read, &[CPU]);
    q.preferred_location = Some(GPU1);
    assert_eq!(select_processor_residency(&q), (GPU1, false));
    // already resident on the faulting processor: stays
    let mut q = query(GPU0, AccessType::Read, &[GPU0]);
    q.preferred_location = Some(GPU1);
    assert_eq!(select_processor_residency(&q), (GPU0, false));
    // a CPU fault from another mm keeps a GPU copy in place
    let mut q = query(CPU, AccessType::Read, &[GPU0]);
    q.remote_mm = true;
    assert_eq!(select_processor_residency(&q), (GPU0, false));
    q.remote_mm = false;
    assert_eq!(select_processor_residency(&q), (CPU, false));
}

// ---- block-level PTE operations (S1) ----

use super::mmu_v2;
use super::va_space::Protection;
extern crate std;
use std::collections::BTreeMap;
use std::{vec, vec::Vec};

/// A model of the PDE0 slots of one GPU page tree: the low half (a 2 MiB PTE or 0), the attached 4 KiB table, and
/// tables a merge detached (reused by the next attach, as the kernel tree keeps them). It records every 4 KiB write
/// made while the slot's 2 MiB PTE is valid (H1), and checks that an attach from a 2 MiB PTE never changes any
/// page's translation between its two steps.
#[derive(Default)]
struct FakeTree {
    low: BTreeMap<u64, u64>,
    table: BTreeMap<u64, usize>,
    detached: BTreeMap<u64, usize>,
    tables: Vec<[u64; PAGES_PER_BLOCK]>,
    /// attaches that may still allocate a new table; `None`: unlimited
    budget: Option<usize>,
    writes_under_2m: usize,
}

impl FakeTree {
    fn effective(&self, window: u64, page: usize) -> Option<u64> {
        let low = self.low.get(&window).copied().unwrap_or(0);
        let pte = if low & mmu_v2::PTE_VALID_TRUE != 0 {
            mmu_v2::split_2m_pte(low, page)
        } else if let Some(&t) = self.table.get(&window) {
            self.tables[t][page]
        } else {
            return None;
        };
        (pte & mmu_v2::PTE_VALID_TRUE != 0).then_some(pte)
    }
    fn snapshot(&self, window: u64) -> Vec<Option<u64>> {
        (0..PAGES_PER_BLOCK)
            .map(|p| self.effective(window, p))
            .collect()
    }
}

impl WindowTables for FakeTree {
    fn slot(&self, window: u64) -> SlotState {
        let low = self.low.get(&window).copied().unwrap_or(0);
        if low & mmu_v2::PTE_VALID_TRUE != 0 {
            SlotState::Pte2M(low)
        } else if self.table.contains_key(&window) {
            SlotState::Table
        } else {
            SlotState::Empty
        }
    }
    fn set_2m(&mut self, window: u64, pte: u64) -> Result<(), NoMemory> {
        assert!(
            !self.table.contains_key(&window),
            "a 2 MiB PTE written over an attached table"
        );
        self.low.insert(window, pte);
        Ok(())
    }
    fn clear_slot(&mut self, window: u64) {
        self.low.remove(&window);
        if let Some(t) = self.table.remove(&window) {
            self.detached.insert(window, t);
        }
    }
    fn attach_table(&mut self, window: u64, fill: &dyn Fn(usize) -> u64) -> Result<(), NoMemory> {
        assert!(!self.table.contains_key(&window));
        let before = self.snapshot(window);
        let t = match self.detached.remove(&window) {
            Some(t) => t,
            None => {
                if let Some(b) = self.budget.as_mut() {
                    if *b == 0 {
                        return Err(NoMemory);
                    }
                    *b -= 1;
                }
                self.tables.push([0; PAGES_PER_BLOCK]);
                self.tables.len() - 1
            }
        };
        for (p, e) in self.tables[t].iter_mut().enumerate() {
            *e = fill(p);
        }
        // step 1: the small PDE goes in while the 2 MiB PTE (if any) still decides the walk
        self.table.insert(window, t);
        let was_2m = self
            .low
            .get(&window)
            .is_some_and(|l| l & mmu_v2::PTE_VALID_TRUE != 0);
        if was_2m {
            assert_eq!(
                self.snapshot(window),
                before,
                "translations changed while splitting"
            );
        }
        // step 2: the 2 MiB PTE goes
        self.low.remove(&window);
        if was_2m {
            assert_eq!(
                self.snapshot(window),
                before,
                "a split changed a translation"
            );
        }
        Ok(())
    }
    fn read_4k(&self, window: u64, page: usize) -> u64 {
        self.table.get(&window).map_or(0, |&t| self.tables[t][page])
    }
    fn write_4k(&mut self, window: u64, page: usize, pte: u64) {
        if matches!(self.slot(window), SlotState::Pte2M(_)) {
            self.writes_under_2m += 1;
        }
        if let Some(&t) = self.table.get(&window) {
            self.tables[t][page] = pte;
        }
    }
}

const WIN: u64 = 0x7f00_0020_0000;

fn sys_pte(phys: u64) -> u64 {
    mmu_v2::make_pte_4k_kind(
        phys,
        false,
        Protection::ReadWriteAtomic,
        false,
        mmu_v2::PTE_KIND_PITCH,
    )
}

fn pte_2m() -> u64 {
    sys_pte(0x3_0000_0000)
}

fn pte_4k(page: usize) -> u64 {
    sys_pte(0x5_0000_0000 + page as u64 * 0x1000 * 3)
}

fn full() -> PageMask {
    PageMask::of_region(BlockRegion::new(0, PAGES_PER_BLOCK))
}

#[test]
fn split_2m_pte_matches_a_4k_pte_of_the_same_page() {
    // the 2 MiB PTE advanced to page p is exactly make_pte of the page's address, for every aperture and kind
    for &(phys, video, kind) in &[
        (0x3_0000_0000u64, false, mmu_v2::PTE_KIND_PITCH),
        (0x7fe0_0000, true, 0x06),
        (0x1_2000_0000, true, mmu_v2::PTE_KIND_GENERIC_16BX2),
    ] {
        let big = mmu_v2::make_pte_4k_kind(phys, video, Protection::ReadWrite, video, kind);
        for p in [0usize, 1, 255, 511] {
            let small = mmu_v2::make_pte_4k_kind(
                phys + p as u64 * 0x1000,
                video,
                Protection::ReadWrite,
                video,
                kind,
            );
            assert_eq!(mmu_v2::split_2m_pte(big, p), small);
        }
    }
}

#[test]
fn map_window_chooses_2m_only_for_a_full_window() {
    let mut t = FakeTree::default();
    assert_eq!(
        map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k),
        Ok(MapResult::Mapped2M)
    );
    assert_eq!(t.slot(WIN), SlotState::Pte2M(pte_2m()));
    assert_eq!(
        translation(&t, WIN, 7),
        Some(mmu_v2::split_2m_pte(pte_2m(), 7))
    );
    // mapping it again is a no-op
    assert_eq!(
        map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k),
        Ok(MapResult::Mapped2M)
    );
    assert!(t.tables.is_empty());

    // a partial window never gets a 2 MiB PTE, whatever the backing
    let mut t = FakeTree::default();
    let mask = PageMask::of_region(BlockRegion::new(10, 20));
    assert_eq!(
        map_window(&mut t, WIN, &mask, Some(pte_2m()), &pte_4k),
        Ok(MapResult::Mapped4K)
    );
    for p in 0..PAGES_PER_BLOCK {
        assert_eq!(translation(&t, WIN, p), mask.test(p).then(|| pte_4k(p)));
    }
    // no 2 MiB backing: 4 KiB PTEs over the full window
    let mut t = FakeTree::default();
    assert_eq!(
        map_window(&mut t, WIN, &full(), None, &pte_4k),
        Ok(MapResult::Mapped4K)
    );
    assert_eq!(translation(&t, WIN, 511), Some(pte_4k(511)));
}

#[test]
fn a_4k_write_under_a_2m_pte_splits_it_first_h1() {
    let mut t = FakeTree::default();
    map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k).unwrap();
    // remap 3 pages with other PTEs: the 509 others keep the 2 MiB-equivalent translation (H1: before, the 4 KiB
    // table write zeroed the 2 MiB PTE and unmapped them)
    let mask = PageMask::of_region(BlockRegion::new(100, 103));
    assert_eq!(
        map_window(&mut t, WIN, &mask, None, &pte_4k),
        Ok(MapResult::Mapped4K)
    );
    assert_eq!(t.writes_under_2m, 0);
    for p in 0..PAGES_PER_BLOCK {
        let want = if mask.test(p) {
            pte_4k(p)
        } else {
            mmu_v2::split_2m_pte(pte_2m(), p)
        };
        assert_eq!(translation(&t, WIN, p), Some(want), "page {p}");
    }
}

#[test]
fn a_partial_unmap_of_a_2m_pte_keeps_the_rest_h2() {
    let mut t = FakeTree::default();
    map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k).unwrap();
    let mask = PageMask::of_region(BlockRegion::new(0, 256));
    assert_eq!(unmap_window(&mut t, WIN, &mask), UnmapResult::Unmapped);
    for p in 0..PAGES_PER_BLOCK {
        let want = (!mask.test(p)).then(|| mmu_v2::split_2m_pte(pte_2m(), p));
        assert_eq!(translation(&t, WIN, p), want, "page {p}");
    }
    // the rest goes too: nothing translates, and no 2 MiB PTE survived (H2: before, unmap_page_4k skipped it)
    unmap_window(&mut t, WIN, &full().and_not(&mask));
    assert!((0..PAGES_PER_BLOCK).all(|p| translation(&t, WIN, p).is_none()));
    // a full unmap of a 2 MiB PTE clears the slot without a table
    let mut t = FakeTree::default();
    map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k).unwrap();
    assert_eq!(unmap_window(&mut t, WIN, &full()), UnmapResult::Unmapped);
    assert_eq!(t.slot(WIN), SlotState::Empty);
    assert!(t.tables.is_empty());
}

#[test]
fn a_split_without_memory_clears_the_whole_window() {
    let mut t = FakeTree {
        budget: Some(0),
        ..FakeTree::default()
    };
    map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k).unwrap();
    let mask = PageMask::of_region(BlockRegion::new(5, 6));
    assert_eq!(unmap_window(&mut t, WIN, &mask), UnmapResult::OverUnmapped);
    assert!((0..PAGES_PER_BLOCK).all(|p| translation(&t, WIN, p).is_none()));
    // and a 4 KiB map that cannot split fails without touching the 2 MiB PTE
    let mut t = FakeTree {
        budget: Some(0),
        ..FakeTree::default()
    };
    map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k).unwrap();
    assert_eq!(map_window(&mut t, WIN, &mask, None, &pte_4k), Err(NoMemory));
    assert_eq!(t.slot(WIN), SlotState::Pte2M(pte_2m()));
}

#[test]
fn merge_needs_an_empty_table_and_two_phases() {
    // live 4 KiB entries under the slot: no merge, 4 KiB PTEs (HasSubtable fallback)
    let mut t = FakeTree::default();
    map_window(
        &mut t,
        WIN,
        &PageMask::of_region(BlockRegion::new(0, 1)),
        None,
        &pte_4k,
    )
    .unwrap();
    assert_eq!(
        map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k),
        Ok(MapResult::Mapped4K)
    );
    assert_eq!(translation(&t, WIN, 300), Some(pte_4k(300)));

    // an attached table whose entries were all cleared: clear, (invalidate,) then the 2 MiB PTE
    let mut t = FakeTree::default();
    map_window(&mut t, WIN, &full(), None, &pte_4k).unwrap();
    unmap_window(&mut t, WIN, &full());
    assert_eq!(t.slot(WIN), SlotState::Table);
    assert_eq!(
        map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k),
        Ok(MapResult::NeedsMerge)
    );
    assert_eq!(t.slot(WIN), SlotState::Table, "NeedsMerge changes nothing");
    merge_prepare(&mut t, WIN);
    assert_eq!(t.slot(WIN), SlotState::Empty);
    assert_eq!(
        map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k),
        Ok(MapResult::Mapped2M)
    );
    // the detached table is reused by the next split: no new allocation
    let tables = t.tables.len();
    unmap_window(&mut t, WIN, &PageMask::of_region(BlockRegion::new(1, 2)));
    assert_eq!(t.tables.len(), tables);
    assert_eq!(
        translation(&t, WIN, 2),
        Some(mmu_v2::split_2m_pte(pte_2m(), 2))
    );
    assert_eq!(translation(&t, WIN, 1), None);
}

#[test]
fn split_and_merge_round_trip_keep_translations() {
    let mut t = FakeTree::default();
    map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k).unwrap();
    let before = t.snapshot(WIN);
    split_2m(&mut t, WIN).unwrap();
    assert_eq!(t.slot(WIN), SlotState::Table);
    assert_eq!(t.snapshot(WIN), before);
    // back to 2 MiB: the 4 KiB entries go (unmapped, invalidated), then the merge
    unmap_window(&mut t, WIN, &full());
    merge_prepare(&mut t, WIN);
    map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k).unwrap();
    assert_eq!(t.snapshot(WIN), before);
}

/// A deterministic xorshift for the fuzz loops.
fn rng(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn fuzz_block_operations_keep_the_model() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for round in 0..200 {
        let mut t = FakeTree {
            budget: (round % 7 == 0).then_some(3),
            ..FakeTree::default()
        };
        // what each page must translate to
        let mut model: Vec<Option<u64>> = vec![None; PAGES_PER_BLOCK];
        for _ in 0..60 {
            let r = rng(&mut seed);
            let first = (r % 512) as usize;
            let len = 1 + ((r >> 9) % 512) as usize;
            let mask = if r & (1 << 20) != 0 {
                full()
            } else {
                PageMask::of_region(BlockRegion::new(first, first + len))
            };
            let salt = (r >> 24) & 0xfff;
            let four_k = move |p: usize| sys_pte(0x9_0000_0000 + (salt * 512 + p as u64) * 0x1000);
            let big = sys_pte(0xa_0000_0000 + salt * 0x20_0000);
            match (r >> 21) % 3 {
                0 => {
                    let want_2m = (r & (1 << 23) != 0).then_some(big);
                    match map_window(&mut t, WIN, &mask, want_2m, &four_k) {
                        Ok(MapResult::Mapped2M) => {
                            for (p, m) in model.iter_mut().enumerate() {
                                *m = Some(mmu_v2::split_2m_pte(big, p));
                            }
                        }
                        Ok(MapResult::Mapped4K) => {
                            for (p, m) in model.iter_mut().enumerate() {
                                if mask.test(p) {
                                    *m = Some(four_k(p));
                                }
                            }
                        }
                        Ok(MapResult::NeedsMerge) => {
                            assert!(model.iter().all(Option::is_none), "a merge with live pages");
                            merge_prepare(&mut t, WIN);
                            assert_eq!(
                                map_window(&mut t, WIN, &mask, want_2m, &four_k),
                                Ok(MapResult::Mapped2M)
                            );
                            for (p, m) in model.iter_mut().enumerate() {
                                *m = Some(mmu_v2::split_2m_pte(big, p));
                            }
                        }
                        Err(NoMemory) => {}
                    }
                }
                1 => match unmap_window(&mut t, WIN, &mask) {
                    UnmapResult::Unmapped => {
                        for (p, m) in model.iter_mut().enumerate() {
                            if mask.test(p) {
                                *m = None;
                            }
                        }
                    }
                    UnmapResult::OverUnmapped => model.iter_mut().for_each(|m| *m = None),
                },
                _ => {
                    if split_2m(&mut t, WIN).is_err() {
                        assert!(matches!(t.slot(WIN), SlotState::Pte2M(_)));
                    }
                }
            }
            assert_eq!(
                t.writes_under_2m, 0,
                "a 4 KiB write under a valid 2 MiB PTE"
            );
            for (p, m) in model.iter().enumerate() {
                assert_eq!(translation(&t, WIN, p), *m, "round {round} page {p}");
            }
        }
    }
}

#[test]
fn backing_is_freed_only_after_a_done_invalidate() {
    assert_eq!(backing_fate(FlushOutcome::Done), BackingFate::Free);
    assert_eq!(backing_fate(FlushOutcome::Deferred), BackingFate::Wait);
    assert_eq!(backing_fate(FlushOutcome::Failed), BackingFate::Leak);
    // the worst outcome of several trees decides
    assert_eq!(
        FlushOutcome::Done.max(FlushOutcome::Failed),
        FlushOutcome::Failed
    );
    assert_eq!(
        FlushOutcome::Deferred.max(FlushOutcome::Done),
        FlushOutcome::Deferred
    );
}

#[test]
fn closing_masks_split_a_range_exactly() {
    // a 9-block range, closed in random pieces: every page closes exactly once, and the pieces cover the range
    let g = geometry(0x7f00_0010_0000, 16 * MIB);
    let mut seed = 0x1234_5678_9abc_def1u64;
    for _ in 0..50 {
        let mut live: Vec<PageMask> = (0..g.num_blocks())
            .map(|i| g.block(i).unwrap().window_mask())
            .collect();
        let total: u32 = live.iter().map(PageMask::weight).sum();
        let mut closed = 0u32;
        let mut cuts = vec![g.start, g.end + 1];
        for _ in 0..6 {
            let r = rng(&mut seed);
            cuts.push(g.start + (r % ((g.end + 1 - g.start) / PAGE_SIZE)) * PAGE_SIZE);
        }
        cuts.sort_unstable();
        cuts.dedup();
        // close the pieces in a scrambled order, and one twice
        let mut pieces: Vec<(u64, u64)> = cuts.windows(2).map(|w| (w[0], w[1])).collect();
        let shift = (rng(&mut seed) % pieces.len() as u64) as usize;
        pieces.rotate_left(shift);
        pieces.push(pieces[0]);
        for (s, e) in pieces {
            for (i, l) in live.iter_mut().enumerate() {
                let b = g.block(i).unwrap();
                let m = closing_mask(&b, l, s, e);
                assert_eq!(
                    m.and_not(&b.window_mask()),
                    PageMask::empty(),
                    "outside the block"
                );
                closed += m.weight();
                *l = l.and_not(&m);
            }
        }
        assert_eq!(closed, total);
        assert!(live.iter().all(PageMask::is_empty));
    }
}

// The stock prefetch heuristic's own output (tools/gen_uvm_prefetch_vectors.py).
include!("prefetch_vectors.rs");

#[test]
fn prefetch_matches_the_stock_heuristic() {
    let mut prefetched = 0;
    for (i, c) in PREFETCH_CASES.iter().enumerate() {
        let faulted = PageMask { words: c.faulted };
        let resident = c.resident.map(|words| PageMask { words });
        let out = prefetch_compute(
            c.threshold,
            &faulted,
            BlockRegion::new(
                usize::from(c.faulted_region.0),
                usize::from(c.faulted_region.1),
            ),
            BlockRegion::new(usize::from(c.max_region.0), usize::from(c.max_region.1)),
            resident.as_ref(),
        );
        assert_eq!(out.words, c.prefetch, "case {i}");
        prefetched += usize::from(out.and_not(&faulted).weight() != 0);
    }
    // the vectors exercise real prefetching, not only faulted pages
    assert!(prefetched > PREFETCH_CASES.len() / 4, "{prefetched}");
    assert_eq!(PREFETCH_THRESHOLD_DEFAULT, 51);
}

// ---- stage S4b: lazy population (`uvm_managed=2`) ----

#[test]
fn the_mmap_bound_is_gone_for_lazy_ranges_only() {
    // plan S4b: "managed_alloc_1g and an 8 GiB allocation succeed"; eager modes keep the 256 MiB bound
    for len in [256 * MIB, 1024 * MIB, 8192 * MIB, 4096] {
        assert!(mmap_length_ok(true, len), "lazy {len:#x}");
    }
    assert!(mmap_length_ok(false, 256 * MIB));
    for len in [256 * MIB + 4096, 1024 * MIB, 8192 * MIB] {
        assert!(!mmap_length_ok(false, len), "eager {len:#x}");
    }
    for lazy in [false, true] {
        assert!(!mmap_length_ok(lazy, 0));
        assert!(!mmap_length_ok(lazy, 4095));
        assert!(!mmap_length_ok(lazy, MIB + 1));
    }
    // the range's page count is a u32: 16 TiB of VA
    assert!(mmap_length_ok(true, RANGE_MAX_PAGES * PAGE_SIZE));
    assert!(!mmap_length_ok(true, (RANGE_MAX_PAGES + 1) * PAGE_SIZE));
    assert_eq!(EAGER_MAX_BYTES, 256 * MIB);
}

#[test]
fn mode_2_needs_faults_mode_3_else_it_runs_as_1() {
    assert_eq!(managed_mode(2, 3), (2, None));
    for faults in [0, 1, 2] {
        assert_eq!(
            managed_mode(2, faults),
            (1, Some(LazyFallback::FaultsMode(faults)))
        );
    }
    // modes 0 and 1 are what they were, whatever the fault buffer does
    for param in [0, 1] {
        for faults in 0..4 {
            assert_eq!(managed_mode(param, faults), (param, None));
        }
    }
}

const READY: TreeService = TreeService {
    r620: true,
    servicing: true,
    non_replayable: true,
    channel: true,
};

#[test]
fn a_lazy_mmap_needs_every_tree_of_the_process_ready() {
    assert_eq!(
        lazy_choice(2, []),
        Ok(true),
        "no tree yet: decided at the tree's creation"
    );
    assert_eq!(lazy_choice(2, [READY, READY]), Ok(true));
    for mode in [0, 1] {
        assert_eq!(lazy_choice(mode, [READY]), Ok(false));
        assert_eq!(lazy_choice(mode, []), Ok(false));
    }
    let not_serviced = TreeService {
        servicing: false,
        ..READY
    };
    let no_channel = TreeService {
        channel: false,
        ..READY
    };
    let other_gpu = TreeService {
        r620: false,
        ..READY
    };
    assert_eq!(
        lazy_choice(2, [READY, not_serviced]),
        Err(NotReady::FaultBuffer)
    );
    assert_eq!(lazy_choice(2, [no_channel]), Err(NotReady::Channel));
    assert_eq!(
        lazy_choice(2, [other_gpu, no_channel]),
        Err(NotReady::NotR620)
    );
    // the fault buffer decides before the channel: a registered buffer needs a Ready channel anyway
    assert_eq!(
        tree_ready(TreeService {
            servicing: false,
            channel: false,
            ..READY
        }),
        Err(NotReady::FaultBuffer)
    );
    assert_eq!(tree_ready(READY), Ok(()));
}

/// The replayable buffer serviced but not the non-replayable shadow buffer (`nr_register` failed under memory pressure,
/// its RPC failed, no size from the probe, or the queue's header went unreadable): a copy-engine access to an
/// unpopulated lazy block would be a non-replayable fault that GSP-RM handles itself (an RC), so the GPU takes no lazy
/// range and a new tree of it gets the process's lazy ranges populated and mapped. Stock has no such half state
/// (uvm_gpu_replayable_faults.c:247-282, :272-274).
#[test]
fn a_gpu_without_its_non_replayable_buffer_takes_no_lazy_range() {
    let no_nr = TreeService {
        non_replayable: false,
        ..READY
    };
    assert_eq!(tree_ready(no_nr), Err(NotReady::NonReplayable));
    assert_eq!(lazy_choice(2, [no_nr]), Err(NotReady::NonReplayable));
    assert_eq!(lazy_choice(2, [READY, no_nr]), Err(NotReady::NonReplayable));
    // mode 1 is what it was
    assert_eq!(lazy_choice(1, [no_nr]), Ok(false));
    // the replayable buffer decides first, the channel after the shadow buffer
    assert_eq!(
        tree_ready(TreeService {
            servicing: false,
            non_replayable: false,
            ..READY
        }),
        Err(NotReady::FaultBuffer)
    );
    assert_eq!(
        tree_ready(TreeService {
            non_replayable: false,
            channel: false,
            ..READY
        }),
        Err(NotReady::NonReplayable)
    );
    // its code in the klog line (`lazy_fallback_note`)
    assert_eq!(NotReady::NonReplayable as u32, 4);
    // a new tree of such a GPU: every live lazy block is populated (zeroed) and mapped into it
    let ready = tree_ready(no_nr).is_ok();
    assert!(!ready);
    let s = steps(Need::NewTree { ready }, true, false, false).unwrap();
    assert!(s.populate.is_some_and(|p| p.zero));
    assert!(s.map);
    assert!(!s.insert_cpu);
}

#[test]
fn a_lazy_block_takes_one_chunk_only_when_whole_and_untouched_by_a_munmap() {
    let full = geometry(0x7f00_0000_0000, 4 * MIB);
    let b = full.block(0).unwrap();
    assert_eq!(lazy_chunk_order(&b, &b.window_mask()), 9);
    let mut cut = b.window_mask();
    cut.clear(17);
    assert_eq!(lazy_chunk_order(&b, &cut), 0);
    let edge = geometry(0x7f00_0010_0000, 2 * MIB).block(0).unwrap();
    assert_eq!(lazy_chunk_order(&edge, &edge.window_mask()), 0);
}

/// Where a lazily populated block is, as the plan names the states: nowhere, populated (system memory, no GPU tree),
/// mapped in some trees (a bit per tree).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LazyState {
    Nowhere,
    Populated,
    Mapped(u8),
}

const TREES: usize = 3;

const NOTHING_STEPS: Steps = Steps {
    populate: None,
    map: false,
    insert_cpu: false,
};

/// One block driven through `steps` as the kernel drives it: populate (zeroed), then map in the request's tree, then
/// insert CPU pages. Its backing holds one value; a processor reads it only through a mapping.
#[derive(Clone, Debug)]
struct ModelBlock {
    lazy: bool,
    populated: bool,
    /// What the backing holds; `None`: there is none.
    data: Option<u32>,
    /// The memcg charge of the population (`Populate::account`).
    account: Option<bool>,
    populations: u32,
    mapped: [bool; TREES],
    cpu: bool,
}

impl ModelBlock {
    fn new(lazy: bool) -> Self {
        // an eagerly backed block is populated (and zeroed) at mmap, mapped in every tree that exists then
        Self {
            lazy,
            populated: !lazy,
            data: (!lazy).then_some(0),
            account: (!lazy).then_some(true),
            populations: u32::from(!lazy),
            mapped: [!lazy; TREES],
            cpu: false,
        }
    }

    fn state(&self) -> LazyState {
        let mask = (0..TREES).fold(0u8, |m, t| m | (u8::from(self.mapped[t]) << t));
        match (self.populated, mask) {
            (false, _) => LazyState::Nowhere,
            (true, 0) => LazyState::Populated,
            (true, m) => LazyState::Mapped(m),
        }
    }

    /// `need` from tree `tree` (ignored by the CPU's needs).
    fn apply(&mut self, need: Need, tree: usize) -> Option<Steps> {
        let complete = self.mapped[tree];
        let s = steps(need, self.lazy, self.populated, complete)?;
        if let Some(p) = s.populate {
            assert!(!self.populated, "populated twice");
            assert!(p.zero, "a population that is not zeroed");
            self.populated = true;
            self.data = Some(0);
            self.account = Some(p.account);
            self.populations += 1;
        }
        if s.map {
            // zero-before-map: no tree ever translates to a block without zeroed backing
            assert!(
                self.populated && self.data.is_some(),
                "{need:?} mapped an unpopulated block"
            );
            self.mapped[tree] = true;
        }
        if s.insert_cpu {
            assert!(
                self.populated && self.data.is_some(),
                "{need:?} inserted an unpopulated block"
            );
            self.cpu = true;
        }
        Some(s)
    }

    /// A read through tree `tree` (or the CPU): only through a mapping, and it sees the backing.
    fn read(&self, tree: Option<usize>) -> Option<u32> {
        let mapped = tree.map_or(self.cpu, |t| self.mapped[t]);
        mapped.then(|| self.data.expect("a mapping without backing"))
    }

    fn write(&mut self, tree: Option<usize>, v: u32) -> bool {
        let mapped = tree.map_or(self.cpu, |t| self.mapped[t]);
        if mapped {
            self.data = Some(v);
        }
        mapped
    }
}

#[test]
fn lazy_state_machine_first_cpu_then_gpu() {
    let mut b = ModelBlock::new(true);
    assert_eq!(b.state(), LazyState::Nowhere);
    assert_eq!(b.read(None), None);
    // the CPU's first touch populates (charged to the process) and inserts; no GPU tree is mapped
    let s = b.apply(Need::CpuFault, 0).unwrap();
    assert_eq!(
        s,
        Steps {
            populate: Some(Populate {
                zero: true,
                account: true
            }),
            map: false,
            insert_cpu: true
        }
    );
    assert_eq!(b.state(), LazyState::Populated);
    assert_eq!(b.read(None), Some(0), "first touch reads zero");
    assert!(b.write(None, 7));
    // the GPU of tree 1 faults: no population, its tree alone is mapped
    let s = b.apply(Need::GpuFault, 1).unwrap();
    assert_eq!((s.populate, s.map, s.insert_cpu), (None, true, false));
    assert_eq!(b.state(), LazyState::Mapped(0b010));
    assert_eq!(b.read(Some(1)), Some(7));
    assert_eq!(b.read(Some(0)), None, "another tree maps on its own fault");
    // a duplicate fault finds the block complete in its tree
    let s = b.apply(Need::GpuFault, 1).unwrap();
    assert_eq!((s.populate, s.map), (None, false));
    b.apply(Need::GpuFault, 0).unwrap();
    assert_eq!(b.state(), LazyState::Mapped(0b011));
    assert_eq!(b.populations, 1);
}

#[test]
fn lazy_state_machine_first_gpu_then_cpu() {
    let mut b = ModelBlock::new(true);
    // the GPU's first touch populates from the servicer (no process mm: no memcg charge) and maps its tree only
    let s = b.apply(Need::GpuFault, 2).unwrap();
    assert_eq!(
        s,
        Steps {
            populate: Some(Populate {
                zero: true,
                account: false
            }),
            map: true,
            insert_cpu: false
        }
    );
    assert_eq!(b.state(), LazyState::Mapped(0b100));
    assert_eq!(b.read(Some(2)), Some(0), "the GPU's first read is zero");
    assert!(b.write(Some(2), 9));
    assert!(!b.cpu);
    // the CPU's fault finds the backing and inserts it
    let s = b.apply(Need::CpuFault, 0).unwrap();
    assert_eq!((s.populate, s.map, s.insert_cpu), (None, false, true));
    assert_eq!(b.read(None), Some(9));
    assert_eq!(b.populations, 1);
    assert_eq!(b.account, Some(false));
}

#[test]
fn migrate_and_accessed_by_on_a_lazy_block() {
    // SET_ACCESSED_BY populates nothing and maps nothing on a block resident nowhere
    let mut b = ModelBlock::new(true);
    assert_eq!(b.apply(Need::AccessedBy, 0), Some(NOTHING_STEPS));
    assert_eq!(b.state(), LazyState::Nowhere);
    // UVM_MIGRATE to the CPU populates, maps no GPU and leaves the CPU's mapping to its fault
    let s = b.apply(Need::MigrateToCpu, 0).unwrap();
    assert_eq!(
        (s.populate.map(|p| p.account), s.map, s.insert_cpu),
        (Some(true), false, false)
    );
    assert_eq!(b.state(), LazyState::Populated);
    // now SET_ACCESSED_BY maps the populated block in that GPU's tree
    let s = b.apply(Need::AccessedBy, 0).unwrap();
    assert_eq!((s.populate, s.map), (None, true));
    // UVM_MIGRATE to the CPU again copies nothing and revokes nothing (system-memory residency)
    let s = b.apply(Need::MigrateToCpu, 0).unwrap();
    assert_eq!(s, NOTHING_STEPS);
    assert_eq!(b.state(), LazyState::Mapped(0b001));
    // UVM_MIGRATE to a GPU populates (charged to the process) and maps that GPU
    let mut c = ModelBlock::new(true);
    let s = c.apply(Need::MigrateToGpu, 1).unwrap();
    assert_eq!((s.populate.map(|p| p.account), s.map), (Some(true), true));
    assert_eq!(c.state(), LazyState::Mapped(0b010));
    let s = c.apply(Need::MigrateToGpu, 1).unwrap();
    assert_eq!(s, NOTHING_STEPS, "complete: nothing written, no invalidate");
}

#[test]
fn a_new_tree_maps_lazy_blocks_only_when_its_gpu_does_not_service_faults() {
    let mut b = ModelBlock::new(true);
    assert_eq!(
        b.apply(Need::NewTree { ready: true }, 0),
        Some(NOTHING_STEPS)
    );
    assert_eq!(b.state(), LazyState::Nowhere);
    // a GPU that is not ready: the block is populated and mapped now, as mode 1 would have it
    let s = b.apply(Need::NewTree { ready: false }, 1).unwrap();
    assert_eq!((s.populate.is_some(), s.map), (true, true));
    assert_eq!(b.state(), LazyState::Mapped(0b010));
    // an eagerly backed block is mapped into every new tree (hazard H4), ready or not
    for ready in [false, true] {
        let mut e = ModelBlock::new(false);
        e.mapped = [false; TREES];
        let s = e.apply(Need::NewTree { ready }, 2).unwrap();
        assert_eq!((s.populate, s.map), (None, true));
    }
}

#[test]
fn an_eager_block_without_backing_is_not_managed_memory() {
    // modes 0 and 1: a live page always has backing; one without is answered as before stage S4b
    for need in [
        Need::CpuFault,
        Need::GpuFault,
        Need::MigrateToGpu,
        Need::MigrateToCpu,
        Need::AccessedBy,
        Need::NewTree { ready: true },
        Need::NewTree { ready: false },
    ] {
        assert_eq!(steps(need, false, false, false), None, "{need:?}");
        // and with backing nothing is ever populated again
        let s = steps(need, false, true, false).unwrap();
        assert_eq!(s.populate, None, "{need:?}");
    }
    // an eager block found complete in a tree needs no write (the S4a servicer's duplicate case)
    assert_eq!(
        steps(Need::GpuFault, false, true, true),
        Some(NOTHING_STEPS)
    );
}

#[test]
fn fuzz_lazy_blocks_are_zeroed_before_any_mapping() {
    let needs = |r: u64| match r % 7 {
        0 => Need::CpuFault,
        1 | 2 => Need::GpuFault,
        3 => Need::MigrateToGpu,
        4 => Need::MigrateToCpu,
        5 => Need::AccessedBy,
        _ => Need::NewTree { ready: r & 8 != 0 },
    };
    let mut seed = 0x5eed_0f5a_4b00_u64;
    let mut seen = [false; 3];
    for _ in 0..4000 {
        let mut b = ModelBlock::new(true);
        // the first read anywhere is zero, later reads see the last write
        let mut last_written: Option<u32> = None;
        for _ in 0..24 {
            let r = rng(&mut seed);
            let tree = (r >> 8) as usize % TREES;
            match r % 5 {
                0 | 1 => {
                    let need = needs(r >> 16);
                    let before = b.mapped;
                    b.apply(need, tree).unwrap();
                    // a GPU's own fault or migrate maps that tree and no other
                    if matches!(need, Need::GpuFault | Need::MigrateToGpu) {
                        assert!(b.mapped[tree]);
                    }
                    for t in 0..TREES {
                        if t != tree {
                            assert_eq!(b.mapped[t], before[t], "{need:?} mapped another tree");
                        }
                    }
                    if matches!(need, Need::CpuFault) {
                        assert!(b.cpu);
                    }
                }
                2 => {
                    // an access by a processor: through a mapping, it sees zero or the last write
                    let who = (r & 4 != 0).then_some(tree);
                    if let Some(v) = b.read(who) {
                        assert_eq!(v, last_written.unwrap_or(0));
                        seen[0] = true;
                    }
                }
                3 => {
                    let who = (r & 4 != 0).then_some(tree);
                    let v = (r >> 32) as u32 | 1;
                    if b.write(who, v) {
                        last_written = Some(v);
                        seen[1] = true;
                    }
                }
                _ => {
                    if b.state() != LazyState::Nowhere {
                        seen[2] = true;
                    }
                }
            }
            assert!(b.populations <= 1, "a block is populated once");
            if b.populated {
                assert!(b.data.is_some());
            } else {
                assert!(!b.cpu && b.mapped.iter().all(|m| !m));
            }
        }
    }
    assert!(
        seen.iter().all(|s| *s),
        "the fuzz reached reads, writes and populated blocks: {seen:?}"
    );
}
