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
