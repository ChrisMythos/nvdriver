//! Managed memory (`cudaMallocManaged`) as stock nvidia-uvm 620.73.04 lays it out, as pure code: the VA block
//! geometry of a managed range, page masks, and the residency choice a fault makes. Plan stage S0
//! (`nvdriver-work/notes/managed-plan.json`): nothing here is called by the driver yet; the kernel side
//! (`src/nvidia/kernel/uvm_node.rs`) still maps managed ranges eagerly page by page.
//!
//! Stock paths are relative to `kernel-open/nvidia-uvm` of open-gpu-kernel-modules 620.73.04.

use super::va_space::{ProcessorId, ReadDuplicationPolicy};

/// `UVM_VA_BLOCK_BITS` (uvm_va_block_types.h:42): a block never spans more than one 2 MiB-aligned window.
pub const VA_BLOCK_BITS: u32 = 21;
/// `UVM_VA_BLOCK_SIZE` (uvm_va_block_types.h:45).
pub const VA_BLOCK_SIZE: u64 = 1 << VA_BLOCK_BITS;
/// `PAGE_SIZE` on x86-64.
pub const PAGE_SIZE: u64 = 0x1000;
/// `PAGES_PER_UVM_VA_BLOCK` (uvm_va_block_types.h:50).
pub const PAGES_PER_BLOCK: usize = (VA_BLOCK_SIZE / PAGE_SIZE) as usize;

/// `UVM_VA_BLOCK_ALIGN_DOWN` (uvm_va_block_types.h:47).
pub const fn block_align_down(addr: u64) -> u64 {
    addr & !(VA_BLOCK_SIZE - 1)
}

/// `UVM_VA_BLOCK_ALIGN_UP` (uvm_va_block_types.h:48), with C's unsigned wrap past the top of the address space.
pub const fn block_align_up(addr: u64) -> u64 {
    block_align_down(addr.wrapping_add(VA_BLOCK_SIZE - 1))
}

/// `uvm_page_mask_t` (uvm_va_block_types.h:64-67): one bit per 4 KiB page of a block, page 0 in bit 0 of word 0.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageMask {
    pub words: [u64; PAGES_PER_BLOCK / 64],
}

impl PageMask {
    pub const fn empty() -> Self {
        Self {
            words: [0; PAGES_PER_BLOCK / 64],
        }
    }

    /// The mask of `region` (`uvm_page_mask_region_fill` on an empty mask).
    pub fn of_region(region: BlockRegion) -> Self {
        let mut m = Self::empty();
        m.region_fill(region);
        m
    }

    pub fn test(&self, page: usize) -> bool {
        page < PAGES_PER_BLOCK && (self.words[page / 64] >> (page % 64)) & 1 != 0
    }

    pub fn set(&mut self, page: usize) {
        if page < PAGES_PER_BLOCK {
            self.words[page / 64] |= 1u64 << (page % 64);
        }
    }

    pub fn clear(&mut self, page: usize) {
        if page < PAGES_PER_BLOCK {
            self.words[page / 64] &= !(1u64 << (page % 64));
        }
    }

    /// `uvm_page_mask_region_fill`.
    pub fn region_fill(&mut self, region: BlockRegion) {
        for page in region.pages() {
            self.set(page);
        }
    }

    /// `uvm_page_mask_region_clear`.
    pub fn region_clear(&mut self, region: BlockRegion) {
        for page in region.pages() {
            self.clear(page);
        }
    }

    /// `uvm_page_mask_weight`.
    pub fn weight(&self) -> u32 {
        let mut n = 0;
        for w in self.words {
            n += w.count_ones();
        }
        n
    }

    /// `uvm_page_mask_empty`.
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|w| *w == 0)
    }

    /// `uvm_page_mask_full` over the whole 2 MiB window.
    pub fn is_full(&self) -> bool {
        self.words.iter().all(|w| *w == u64::MAX)
    }

    /// `uvm_page_mask_and`: the pages in both.
    pub fn and(&self, other: &Self) -> Self {
        let mut m = *self;
        for (w, o) in m.words.iter_mut().zip(other.words.iter()) {
            *w &= *o;
        }
        m
    }

    /// `uvm_page_mask_andnot`: the pages of `self` not in `other`.
    pub fn and_not(&self, other: &Self) -> Self {
        let mut m = *self;
        for (w, o) in m.words.iter_mut().zip(other.words.iter()) {
            *w &= !*o;
        }
        m
    }

    /// `uvm_page_mask_or`.
    pub fn or(&self, other: &Self) -> Self {
        let mut m = *self;
        for (w, o) in m.words.iter_mut().zip(other.words.iter()) {
            *w |= *o;
        }
        m
    }

    /// `uvm_page_mask_shift_right` (`bitmap_shift_right`): page `p` of the result is page `p + shift`.
    pub fn shift_right(&self, shift: usize) -> Self {
        let mut m = Self::empty();
        for page in 0..PAGES_PER_BLOCK.saturating_sub(shift) {
            if self.test(page + shift) {
                m.set(page);
            }
        }
        m
    }

    /// `uvm_page_mask_region_weight`.
    pub fn region_weight(&self, region: BlockRegion) -> u32 {
        region.pages().filter(|p| self.test(*p)).count() as u32
    }

    /// The lowest and one past the highest set page (`uvm_va_block_region_from_mask`), `None` when empty.
    pub fn bounds(&self) -> Option<BlockRegion> {
        let first = (0..PAGES_PER_BLOCK).find(|p| self.test(*p))?;
        let last = (0..PAGES_PER_BLOCK).rev().find(|p| self.test(*p))?;
        Some(BlockRegion::new(first, last + 1))
    }
}

/// `uvm_va_block_region_t` (uvm_va_block_types.h:96-110): pages `[first, outer)` of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockRegion {
    pub first: u16,
    pub outer: u16,
}

impl BlockRegion {
    /// `uvm_va_block_region`; the bounds are clamped to a block.
    pub fn new(first: usize, outer: usize) -> Self {
        let outer = outer.min(PAGES_PER_BLOCK);
        let first = first.min(outer);
        Self {
            first: first as u16,
            outer: outer as u16,
        }
    }

    /// `uvm_va_block_region_num_pages`.
    pub fn num_pages(&self) -> usize {
        usize::from(self.outer - self.first)
    }

    pub fn pages(&self) -> core::ops::Range<usize> {
        usize::from(self.first)..usize::from(self.outer)
    }

    /// `uvm_va_block_region_contains_region`.
    pub fn contains_region(&self, sub: BlockRegion) -> bool {
        sub.first >= self.first && sub.outer <= self.outer
    }
}

/// One VA block of a managed range: `[start, end]` inclusive, inside one 2 MiB window, as `uvm_va_block_create`
/// receives it from `block_calc_start` / `block_calc_end` (uvm_va_range.c:118-134).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub start: u64,
    /// Inclusive.
    pub end: u64,
}

impl Block {
    /// `uvm_va_block_size`.
    pub fn size(&self) -> u64 {
        self.end - self.start + 1
    }

    /// `uvm_va_block_num_cpu_pages`.
    pub fn num_pages(&self) -> usize {
        (self.size() / PAGE_SIZE) as usize
    }

    /// The 2 MiB-aligned window the block lies in.
    pub fn window(&self) -> u64 {
        block_align_down(self.start)
    }

    /// Whether the block covers its whole window (the only blocks a 2 MiB chunk or PTE can back,
    /// uvm_va_block.c:7398-7405).
    pub fn is_full_window(&self) -> bool {
        self.start == self.window() && self.size() == VA_BLOCK_SIZE
    }

    /// `uvm_va_block_cpu_page_index` (uvm_va_block.h:1582-1587): the page of `addr`, counted from `start`.
    pub fn page_index(&self, addr: u64) -> Option<usize> {
        (addr >= self.start && addr <= self.end).then(|| ((addr - self.start) / PAGE_SIZE) as usize)
    }

    /// `uvm_va_block_cpu_page_address`.
    pub fn page_address(&self, page: usize) -> u64 {
        self.start + page as u64 * PAGE_SIZE
    }

    /// `uvm_va_block_region_from_block`.
    pub fn region(&self) -> BlockRegion {
        BlockRegion::new(0, self.num_pages())
    }

    /// `uvm_va_block_region_from_start_end` (uvm_va_block.h:1649-1663) for `[start, end]` clipped to the block;
    /// `None` when they do not meet.
    pub fn region_from_start_end(&self, start: u64, end: u64) -> Option<BlockRegion> {
        let s = start.max(self.start);
        let e = end.min(self.end);
        if s > e {
            return None;
        }
        Some(BlockRegion::new(
            ((s - self.start) / PAGE_SIZE) as usize,
            ((e - self.start) / PAGE_SIZE) as usize + 1,
        ))
    }

    /// The window-relative page index (VA bits 20:12) of block page `page`: what a PTE slot is indexed by.
    pub fn window_page(&self, page: usize) -> usize {
        ((self.start - self.window()) / PAGE_SIZE) as usize + page
    }

    /// The block's pages as a window-relative mask.
    pub fn window_mask(&self) -> PageMask {
        let first = self.window_page(0);
        PageMask::of_region(BlockRegion::new(first, first + self.num_pages()))
    }
}

/// The block layout of a managed VA range `[start, end]` (inclusive end, `va_range.node`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeGeometry {
    pub start: u64,
    /// Inclusive.
    pub end: u64,
}

impl RangeGeometry {
    /// A page-aligned, non-empty range; `None` otherwise.
    pub fn new(start: u64, end: u64) -> Option<Self> {
        (start <= end
            && start.is_multiple_of(PAGE_SIZE)
            && (end.wrapping_add(1)).is_multiple_of(PAGE_SIZE))
        .then_some(Self { start, end })
    }

    /// `uvm_va_range_num_blocks` (uvm_va_range.c:2026-2031).
    pub fn num_blocks(&self) -> usize {
        // `end` is inclusive and ends a page, so aligning it up always reaches past it
        let start = block_align_down(self.start);
        let end = block_align_up(self.end);
        (end.wrapping_sub(start) / VA_BLOCK_SIZE) as usize
    }

    /// `uvm_va_range_block_index` (uvm_va_range.c:2033-2052).
    pub fn block_index(&self, addr: u64) -> Option<usize> {
        (addr >= self.start && addr <= self.end)
            .then(|| (addr / VA_BLOCK_SIZE - self.start / VA_BLOCK_SIZE) as usize)
    }

    /// `block_calc_start` / `block_calc_end` (uvm_va_range.c:118-134).
    pub fn block(&self, index: usize) -> Option<Block> {
        if index >= self.num_blocks() {
            return None;
        }
        let block_start = block_align_down(self.start) + index as u64 * VA_BLOCK_SIZE;
        let start = self.start.max(block_start);
        let block_end = block_align_down(start) + (VA_BLOCK_SIZE - 1);
        let end = self.end.min(block_end);
        Some(Block { start, end })
    }
}

/// `uvm_fault_access_type_t` (uvm_hal_types.h:284-292).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AccessType {
    Prefetch = 0,
    Read = 1,
    Write = 2,
    AtomicWeak = 3,
    AtomicStrong = 4,
}

/// A mask of [`AccessType`]s (`uvm_fault_access_type_mask_bit`).
pub const fn access_bit(access: AccessType) -> u32 {
    1 << access as u32
}

/// `uvm_fault_access_type_mask_highest` (uvm_hal_types.h:316-327): `__fls` of a non-empty mask.
pub fn access_mask_highest(mask: u32) -> Option<AccessType> {
    if mask == 0 || mask >= 1 << 5 {
        return None;
    }
    access_from_index(31 - mask.leading_zeros())
}

/// `uvm_fault_access_type_mask_lowest` (uvm_hal_types.h:329-340): `__ffs` of a non-empty mask.
pub fn access_mask_lowest(mask: u32) -> Option<AccessType> {
    if mask == 0 || mask >= 1 << 5 {
        return None;
    }
    access_from_index(mask.trailing_zeros())
}

fn access_from_index(i: u32) -> Option<AccessType> {
    Some(match i {
        0 => AccessType::Prefetch,
        1 => AccessType::Read,
        2 => AccessType::Write,
        3 => AccessType::AtomicWeak,
        4 => AccessType::AtomicStrong,
        _ => return None,
    })
}

/// `uvm_perf_thrashing_hint_t` (uvm_perf_thrashing.h:32-62).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThrashingHint {
    None,
    Pin { residency: ProcessorId },
    Throttle,
}

/// `uvm_service_operation_t` (uvm_va_block_types.h:351-356); a CPU fault is serviced as neither GPU kind, which
/// only matters for `AccessCounters` here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceOperation {
    ReplayableFaults,
    NonReplayableFaults,
    AccessCounters,
}

/// A set of processors as `uvm_processor_mask_t` holds them: bit 0 the CPU (`UVM_ID_CPU`), bit 1 + n GPU id n.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessorMask(pub u64);

impl ProcessorMask {
    pub const fn bit(p: ProcessorId) -> u64 {
        match p {
            ProcessorId::Cpu => 1,
            ProcessorId::Gpu(id) => {
                if id < 63 {
                    1u64 << (id + 1)
                } else {
                    0
                }
            }
        }
    }

    pub const fn test(&self, p: ProcessorId) -> bool {
        self.0 & Self::bit(p) != 0
    }

    pub fn with(mut self, p: ProcessorId) -> Self {
        self.0 |= Self::bit(p);
        self
    }
}

/// What `block_select_processor_residency` reads of the VA space, the block and the policy for one page.
#[derive(Clone, Copy)]
pub struct ResidencyQuery<'a> {
    /// The faulting (or migrating-to) processor.
    pub processor: ProcessorId,
    /// The access types of the page's faults (`access_type_mask`).
    pub access_type_mask: u32,
    /// `policy->read_duplication`.
    pub read_duplication: ReadDuplicationPolicy,
    /// `policy->preferred_location`; `None` is `UVM_ID_INVALID`.
    pub preferred_location: Option<ProcessorId>,
    /// `policy->accessed_by`.
    pub accessed_by: ProcessorMask,
    /// The page is in `va_block->read_duplicated_pages`.
    pub page_read_duplicated: bool,
    pub thrashing_hint: ThrashingHint,
    pub operation: ServiceOperation,
    /// `is_uvm_fault_force_sysmem_set() || !hmm_migratable || uvm_hmm_must_use_sysmem(...)`: false for a managed
    /// (non-HMM) block unless the `uvm_fault_force_sysmem` test parameter is set.
    pub force_sysmem: bool,
    /// The processors the page is resident on, closest to `processor` first (`for_each_closest_id` over
    /// `va_block->resident`); only the first one is used (`uvm_va_block_page_get_closest_resident`).
    pub resident_closest_first: &'a [ProcessorId],
    /// `va_space->accessible_from[id]` as a function: whether `processor` can access memory of `id`.
    pub accessible_from: &'a dyn Fn(ProcessorId, ProcessorId) -> bool,
    /// `va_space->has_native_atomics[residency]` contains `processor`.
    pub has_native_atomics: &'a dyn Fn(ProcessorId, ProcessorId) -> bool,
    /// The `uvm_perf_map_remote_on_native_atomics_fault` module parameter (uvm_perf_thrashing.c:330, default 0).
    pub map_remote_on_native_atomics_fault: bool,
    /// `va_block_context->mm != current->mm` (a CPU fault through ptrace or another process's GUP).
    pub remote_mm: bool,
}

/// `can_read_duplicate` (uvm_va_block.c:11224-11238).
fn can_read_duplicate(q: &ResidencyQuery<'_>) -> bool {
    if q.read_duplication == ReadDuplicationPolicy::Enabled {
        return true;
    }
    q.read_duplication != ReadDuplicationPolicy::Disabled
        && q.page_read_duplicated
        && !matches!(q.thrashing_hint, ThrashingHint::Pin { .. })
}

/// `map_remote_on_atomic_fault` (uvm_va_block.c:11249-11277).
fn map_remote_on_atomic_fault(q: &ResidencyQuery<'_>, residency: ProcessorId) -> bool {
    if !q.map_remote_on_native_atomics_fault {
        return false;
    }
    if access_mask_lowest(q.access_type_mask).is_none_or(|lowest| lowest < AccessType::AtomicWeak) {
        return false;
    }
    if q.processor == ProcessorId::Cpu || residency == ProcessorId::Cpu {
        return false;
    }
    (q.has_native_atomics)(residency, q.processor)
}

/// `block_select_processor_residency` (uvm_va_block.c:11283-11446): where the page should be resident after the
/// fault or migration, and whether the faulting processor gets a read-duplicate copy. The `UVM_ASSERT`s on the
/// thrashing hint are not modelled.
pub fn select_processor_residency(q: &ResidencyQuery<'_>) -> (ProcessorId, bool) {
    if q.force_sysmem {
        return (ProcessorId::Cpu, false);
    }
    let may_read_duplicate = can_read_duplicate(q);
    let read_duplicate = may_read_duplicate
        && access_mask_highest(q.access_type_mask)
            .is_some_and(|highest| highest <= AccessType::Read);
    if read_duplicate {
        return (q.processor, true);
    }
    if may_read_duplicate {
        return (q.processor, false);
    }
    if q.preferred_location == Some(q.processor) {
        return (q.processor, false);
    }
    // the CPU on an HMM block: not a managed block, not modelled
    if let ThrashingHint::Pin { residency } = q.thrashing_hint {
        return (residency, false);
    }
    let Some(&closest) = q.resident_closest_first.first() else {
        if let Some(preferred) = q.preferred_location
            && (q.accessible_from)(preferred, q.processor)
        {
            return (preferred, false);
        }
        return (q.processor, false);
    };
    if q.accessed_by.test(q.processor)
        && (q.accessible_from)(closest, q.processor)
        && q.operation != ServiceOperation::AccessCounters
    {
        return (closest, false);
    }
    if map_remote_on_atomic_fault(q, closest) {
        return (closest, false);
    }
    if closest != q.processor
        && let Some(preferred) = q.preferred_location
        && (q.accessible_from)(preferred, q.processor)
    {
        return (preferred, false);
    }
    if q.processor == ProcessorId::Cpu && (q.accessible_from)(closest, q.processor) && q.remote_mm {
        return (closest, false);
    }
    (q.processor, false)
}

// ---------------------------------------------------------------------------------------------------------------
// Block-level GPU PTE operations (plan stage S1). A 2 MiB window of a GPU page tree is one PDE0 slot: either empty,
// a 2 MiB PTE (the low half of the dual entry), or a 4 KiB page table (the high half). Stock keeps the same three
// states per block and GPU (`pte_is_2m`, `page_table_range_4k`, uvm_va_block.c:6348-6800). Every managed writer goes
// through `map_window` / `unmap_window`, so a 4 KiB write never lands under a valid 2 MiB PTE (hazard H1) and an
// unmap never leaves a 2 MiB PTE behind (hazard H2).
// ---------------------------------------------------------------------------------------------------------------

/// The PDE0 slot of a 2 MiB window in one GPU page tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotState {
    /// Neither a 2 MiB PTE nor an attached 4 KiB table.
    Empty,
    /// A valid 2 MiB PTE (`pte_is_2m`), its value.
    Pte2M(u64),
    /// A 4 KiB page table is attached.
    Table,
}

/// A page table could not be allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoMemory;

/// The PDE0 slots of one GPU page tree, as the block operations need them. Windows are 2 MiB-aligned VAs; pages are
/// window-relative (VA bits 20:12).
pub trait WindowTables {
    fn slot(&self, window: u64) -> SlotState;
    /// Writes the valid 2 MiB PTE `pte` into the slot, allocating the directories above PDE0 as needed. The slot is
    /// `Empty` or `Pte2M` (a `Table` slot is merged first: [`merge_prepare`]).
    fn set_2m(&mut self, window: u64, pte: u64) -> Result<(), NoMemory>;
    /// Makes the slot `Empty`: clears a 2 MiB PTE, or detaches the 4 KiB table (kept by the tree for reuse until the
    /// tree goes).
    fn clear_slot(&mut self, window: u64);
    /// Attaches a 4 KiB table whose 512 entries are `fill(page)`, written before the PDE switches to it; then the slot
    /// is `Table`. From `Pte2M` the small PDE is written while the 2 MiB PTE still decides the walk, then the 2 MiB
    /// PTE is cleared, so every VA keeps a translation throughout (`block_gpu_split_2m` writes the lower level first
    /// because "the GPU MMU can't fetch entries from the lower levels" while the 2 MiB entry is a PTE,
    /// uvm_va_block.c:6763-6765).
    fn attach_table(&mut self, window: u64, fill: &dyn Fn(usize) -> u64) -> Result<(), NoMemory>;
    /// Entry `page` of the attached 4 KiB table (0 when there is none).
    fn read_4k(&self, window: u64, page: usize) -> u64;
    /// Writes entry `page` of the attached 4 KiB table; nothing when there is none.
    fn write_4k(&mut self, window: u64, page: usize, pte: u64);
}

/// What [`map_window`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapResult {
    /// One 2 MiB PTE maps the window (newly written or already there).
    Mapped2M,
    /// 4 KiB PTEs map the requested pages.
    Mapped4K,
    /// A 2 MiB PTE was wanted but the slot holds an attached 4 KiB table without live entries: the caller clears it
    /// ([`merge_prepare`]), invalidates the tree, then maps again (`block_gpu_pte_merge_2m`,
    /// uvm_va_block.c:6478-6520: "We can't directly transition the entry from a valid PDE to a valid 2M PTE",
    /// :6493-6496).
    NeedsMerge,
}

/// What [`unmap_window`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnmapResult {
    /// Exactly the requested pages lost their translation.
    Unmapped,
    /// Splitting a 2 MiB PTE needed a page table that could not be allocated: the whole window was cleared instead,
    /// so no translation to the unmapped pages survives; the other pages of the window lost theirs too.
    OverUnmapped,
}

/// Whether the attached 4 KiB table of the window holds any valid entry.
pub fn table_has_live_entries(t: &impl WindowTables, window: u64) -> bool {
    (0..PAGES_PER_BLOCK).any(|p| t.read_4k(window, p) & super::mmu_v2::PTE_VALID_TRUE != 0)
}

/// Splits a valid 2 MiB PTE into an attached 4 KiB table of equivalent entries (`block_gpu_split_2m`); a no-op for
/// any other slot state.
pub fn split_2m(t: &mut impl WindowTables, window: u64) -> Result<(), NoMemory> {
    if let SlotState::Pte2M(pte) = t.slot(window) {
        t.attach_table(window, &|page| super::mmu_v2::split_2m_pte(pte, page))?;
    }
    Ok(())
}

/// Maps the pages of `mask` in `window`. `pte_2m`: the 2 MiB PTE to use when `mask` is the whole window and the
/// backing is one 2 MiB-aligned contiguous chunk (`block_gpu_compute_new_pte_state`, uvm_va_block.c:7366-7405);
/// otherwise the pages get `pte_4k(page)`. A 4 KiB write under a 2 MiB PTE splits it first (H1).
pub fn map_window(
    t: &mut impl WindowTables,
    window: u64,
    mask: &PageMask,
    pte_2m: Option<u64>,
    pte_4k: &dyn Fn(usize) -> u64,
) -> Result<MapResult, NoMemory> {
    let state = t.slot(window);
    if let Some(pte) = pte_2m.filter(|_| mask.is_full()) {
        match state {
            SlotState::Pte2M(cur) if cur == pte => return Ok(MapResult::Mapped2M),
            SlotState::Empty | SlotState::Pte2M(_) => {
                t.set_2m(window, pte)?;
                return Ok(MapResult::Mapped2M);
            }
            SlotState::Table if !table_has_live_entries(t, window) => {
                return Ok(MapResult::NeedsMerge)
            }
            // live 4 KiB entries under the slot: keep the table and write 4 KiB PTEs (the HasSubtable fallback)
            SlotState::Table => {}
        }
    }
    match state {
        SlotState::Pte2M(_) => split_2m(t, window)?,
        SlotState::Empty => t.attach_table(window, &|_| 0)?,
        SlotState::Table => {}
    }
    for page in 0..PAGES_PER_BLOCK {
        if mask.test(page) {
            t.write_4k(window, page, pte_4k(page));
        }
    }
    Ok(MapResult::Mapped4K)
}

/// The first half of a merge: clears a `Table` slot whose entries are all invalid. The caller invalidates the tree
/// before it maps the window again.
pub fn merge_prepare(t: &mut impl WindowTables, window: u64) {
    if t.slot(window) == SlotState::Table && !table_has_live_entries(t, window) {
        t.clear_slot(window);
    }
}

/// Removes the translations of the pages of `mask` in `window`; the other pages keep theirs (a 2 MiB PTE is split
/// first, H2). The caller invalidates before anything the pages reached is freed.
pub fn unmap_window(t: &mut impl WindowTables, window: u64, mask: &PageMask) -> UnmapResult {
    match t.slot(window) {
        SlotState::Empty => UnmapResult::Unmapped,
        SlotState::Pte2M(_) if mask.is_full() => {
            t.clear_slot(window);
            UnmapResult::Unmapped
        }
        SlotState::Pte2M(_) => {
            if split_2m(t, window).is_err() {
                t.clear_slot(window);
                return UnmapResult::OverUnmapped;
            }
            clear_4k(t, window, mask);
            UnmapResult::Unmapped
        }
        SlotState::Table => {
            clear_4k(t, window, mask);
            UnmapResult::Unmapped
        }
    }
}

fn clear_4k(t: &mut impl WindowTables, window: u64, mask: &PageMask) {
    for page in 0..PAGES_PER_BLOCK {
        if mask.test(page) {
            t.write_4k(window, page, 0);
        }
    }
}

/// The PTE the GPU MMU uses for `page` of `window`: the 2 MiB PTE advanced to the page, or the 4 KiB entry; `None`
/// when it is invalid.
pub fn translation(t: &impl WindowTables, window: u64, page: usize) -> Option<u64> {
    let pte = match t.slot(window) {
        SlotState::Empty => return None,
        SlotState::Pte2M(pte) => super::mmu_v2::split_2m_pte(pte, page),
        SlotState::Table => t.read_4k(window, page),
    };
    (pte & super::mmu_v2::PTE_VALID_TRUE != 0).then_some(pte)
}

// ---------------------------------------------------------------------------------------------------------------
// Managed range bookkeeping (S1): which pages of a range are still mapped by a VMA, and when a block's backing may
// go. A range is the extent of one mmap; VMA closes clip it (stock destroys the va_ranges of the closed VMA,
// uvm_destroy_vma_managed, uvm.c:285-309); a block's backing goes once none of its pages is live and the
// invalidate that removed its GPU mappings is Done.
// ---------------------------------------------------------------------------------------------------------------

/// What became of the invalidate after an unmap, worst last (the kernel's `TlbFlush`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FlushOutcome {
    Done,
    /// Runs later (the RM API lock was busy); what the unmap released waits for it.
    Deferred,
    /// Failed: a GPU TLB may still translate to what the unmap released, which must never be freed.
    Failed,
}

/// What may happen to a block's backing after its last live page went and its GPU mappings were removed with
/// invalidate outcome `flush` (invariant I4: nothing is freed while a GPU could still reach it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackingFate {
    Free,
    /// Kept in the range until a later invalidate is Done.
    Wait,
    /// Never freed (a leak, not a reuse).
    Leak,
}

pub const fn backing_fate(flush: FlushOutcome) -> BackingFate {
    match flush {
        FlushOutcome::Done => BackingFate::Free,
        FlushOutcome::Deferred => BackingFate::Wait,
        FlushOutcome::Failed => BackingFate::Leak,
    }
}

/// The live (still VMA-mapped) pages of `block` inside `[start, end)`, window-relative: what a close of that span
/// removes.
pub fn closing_mask(block: &Block, live: &PageMask, start: u64, end: u64) -> PageMask {
    if end <= start {
        return PageMask::empty();
    }
    let Some(region) = block.region_from_start_end(start, end - 1) else {
        return PageMask::empty();
    };
    let first = block.window_page(usize::from(region.first));
    let span = PageMask::of_region(BlockRegion::new(first, first + region.num_pages()));
    span.and(live)
}

// ---------------------------------------------------------------------------------------------------------------
// Lazy population (stage S4b, `uvm_managed=2`): the mmap allocates only the block table, as stock's
// `uvm_va_range_create_mmap` allocates only `managed_range->blocks` (uvm_va_range.c:214-270, the table at :226-230);
// a block gets its backing on first use and is mapped in a GPU page tree only on that GPU's own fault (or an explicit
// migrate), still resident in system memory. These are the decisions the kernel side (`kernel/uvm_managed.rs`) takes
// through these functions, so the tests below check the ones it runs.
// ---------------------------------------------------------------------------------------------------------------

/// The bound of an eagerly backed managed mmap (`uvm_managed` 0 and 1, and a mode-2 mmap that runs as mode 1): every
/// page is allocated at mmap, so one mmap may not take more than 256 MiB at once. Stock has no such bound (its mmap
/// allocates only the block table); a lazy range has none either.
pub const EAGER_MAX_BYTES: u64 = 256 << 20;

/// Pages a managed range may hold: the kernel keeps them in a `u32` (16 TiB of VA).
pub const RANGE_MAX_PAGES: u64 = u32::MAX as u64;

/// Whether a managed mmap of `length` bytes may be backed (the kernel's `managed_map_cpu_gpu`, which answers
/// NV_ERR_NO_MEMORY otherwise): a non-zero multiple of 4 KiB; eager at most [`EAGER_MAX_BYTES`]; lazy bounded only by
/// the VA (at most [`RANGE_MAX_PAGES`] pages) and the block table's own allocation, which may fail as stock's
/// `uvm_kvmalloc_zero` of the table does (uvm_va_range.c:226-233, NV_ERR_NO_MEMORY at :252-253).
pub fn mmap_length_ok(lazy: bool, length: u64) -> bool {
    if length == 0 || !length.is_multiple_of(PAGE_SIZE) {
        return false;
    }
    if lazy {
        length / PAGE_SIZE <= RANGE_MAX_PAGES
    } else {
        length <= EAGER_MAX_BYTES
    }
}

/// Why `uvm_managed=2` runs as 1 for the whole load (plan S4b: "requires uvm_r620_faults=3"; fail safe to the lower
/// mode, with a klog line and a counter).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LazyFallback {
    /// `uvm_r620_faults` in effect is not 3 (the parameter, or its own prerequisites, `r620_faults::service_mode`):
    /// nothing would service a GPU's fault on a block that has no backing yet.
    FaultsMode(u32),
}

/// The managed mode in effect from the `uvm_managed` parameter (0, 1 or 2; the kernel refuses any other value at
/// load) and `uvm_r620_faults` in effect: 2 needs 3, else it runs as 1 and the reason comes back.
pub const fn managed_mode(param: u32, faults_mode: u32) -> (u32, Option<LazyFallback>) {
    if param == 2 && faults_mode != 3 {
        return (1, Some(LazyFallback::FaultsMode(faults_mode)));
    }
    (param, None)
}

/// What the kernel finds for one GPU page tree of the process at a lazy mmap or at that tree's creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeService {
    /// The tree's GPU runs on the R620 runtime (the only one with a stage S4a servicer).
    pub r620: bool,
    /// Mode 3 services that GPU's faults: the replayable buffer registered, not owed to a stopping worker, not lost,
    /// the servicer running.
    pub servicing: bool,
    /// Mode 3 also services that GPU's non-replayable faults (copy engine, PBDMA): the client shadow buffer
    /// registered, not owed, its queue readable. Stock never runs a GPU with one buffer and not the other:
    /// `uvm_parent_gpu_fault_buffer_init` fails the GPU when the non-replayable init fails
    /// (uvm_gpu_replayable_faults.c:247-282, the non-replayable step at :272-274). Without it a copy-engine access to
    /// an unpopulated lazy block is a fault GSP-RM handles itself (an RC of the process's channel).
    pub non_replayable: bool,
    /// The UVM kernel channel of that GPU takes pushes (its replays, cancels and invalidates).
    pub channel: bool,
}

/// Why a GPU cannot take a lazy range (plan S4b: "a GPU whose fault buffer or UvmCh is not Ready runs mode 1").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotReady {
    /// Its fault buffer is not registered and serviced.
    FaultBuffer = 1,
    /// Its UVM kernel channel does not take pushes.
    Channel = 2,
    /// Not the R620 GPU.
    NotR620 = 3,
    /// Its replayable buffer is serviced but its non-replayable shadow buffer is not (not registered, owed, or its
    /// queue unreadable).
    NonReplayable = 4,
}

/// Whether the GPU of one tree services faults on lazy blocks.
pub const fn tree_ready(t: TreeService) -> Result<(), NotReady> {
    if !t.r620 {
        return Err(NotReady::NotR620);
    }
    if !t.servicing {
        return Err(NotReady::FaultBuffer);
    }
    if !t.non_replayable {
        return Err(NotReady::NonReplayable);
    }
    if !t.channel {
        return Err(NotReady::Channel);
    }
    Ok(())
}

/// How a new managed mmap is backed in managed mode `mode` (in effect) with the process's page trees `trees`:
/// `Ok(true)` lazily (mode 2 and every tree's GPU services faults, replayable and non-replayable; no tree at all is
/// fine: a tree created later is handled at its creation, [`Need::NewTree`]); `Ok(false)` eagerly because the mode is
/// not 2; `Err` eagerly, as mode 1, because of the first GPU that is not ready (the kernel notes it and counts it).
pub fn lazy_choice(
    mode: u32,
    trees: impl IntoIterator<Item = TreeService>,
) -> Result<bool, NotReady> {
    if mode != 2 {
        return Ok(false);
    }
    for t in trees {
        tree_ready(t)?;
    }
    Ok(true)
}

/// Who needs a block of a managed range, and from where (the allocation's memory-cgroup charge follows the context).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Need {
    /// `.fault` / `.page_mkwrite` (`uvm_va_space_cpu_fault`): the process's own context.
    CpuFault,
    /// The R620 fault servicer (replayable or non-replayable), a kernel worker without the process's mm.
    GpuFault,
    /// UVM_MIGRATE to a GPU (`managed_prefetch_gpu`), in the process's ioctl.
    MigrateToGpu,
    /// UVM_MIGRATE to the CPU, in the process's ioctl.
    MigrateToCpu,
    /// UVM_SET_ACCESSED_BY of a GPU, in the process's ioctl.
    AccessedBy,
    /// A GPU page tree created for the process (UVM_REGISTER_GPU_VASPACE, hazard H4), `ready` as [`tree_ready`] says.
    NewTree { ready: bool },
}

/// The chunk allocation of a population: `uvm_cpu_chunk_alloc_page` (uvm_pmm_sysmem.c:536-583) with
/// `UVM_CPU_CHUNK_ALLOC_FLAGS_ZERO`, as the pages are resident nowhere yet (`block_populate_pages_cpu`,
/// uvm_va_block.c:1911-1915), and `_ACCOUNT` (`NV_UVM_GFP_FLAGS_ACCOUNT`, uvm_pmm_sysmem.c:546-549) when the request
/// carries the process's mm (uvm_va_block.c:1883-1884: `block_context->mm` set). The GPU fault servicer has no mm here:
/// stock retains the VA space's mm for it (`uvm_va_space_mm_or_current_retain_lock`) and charges its memcg through
/// `uvm_memcg_context_start` (uvm_va_block.c:3079-3081); this module has no VA space mm, so a block first touched by a
/// GPU is charged to no memory cgroup (deviation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Populate {
    pub zero: bool,
    pub account: bool,
}

/// What one request does to one live block, in this order: give it its backing, map it in the request's GPU tree, and
/// insert its pages in the faulting VMA. Nothing is ever mapped (GPU) or inserted (CPU) before the block has zeroed
/// backing (zero-before-map).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Steps {
    pub populate: Option<Populate>,
    pub map: bool,
    pub insert_cpu: bool,
}

const NOTHING: Steps = Steps {
    populate: None,
    map: false,
    insert_cpu: false,
};

/// The steps `need` takes on a live block of a range that is `lazy` (else eagerly backed at mmap), whose backing is
/// `populated`, and that is `complete` in the request's tree (every live page has a translation there). `None`: the
/// request cannot be served on this block (an eagerly backed block without backing is no managed memory: SIGBUS for
/// the CPU, a cancel or a kill for the GPU, as before stage S4b).
///
/// - CPU fault: backing on first touch, then the block's pages inserted (a documented superset of stock's
///   prefetch-driven region, uvm_va_block.c:11551-11600). No GPU tree is mapped: other processors map on their own
///   faults.
/// - GPU fault: backing on first touch, then the block mapped in the faulting tree only (a 2 MiB SYS PTE when the block
///   is full and its chunk 2 MiB; `uvm_va_block_service_locked` maps the faulting GPU to the resident copy).
/// - UVM_MIGRATE to a GPU: populated and mapped in that GPU's tree (stock: `uvm_va_block_make_resident` then
///   `block_migrate_add_mappings`, uvm_migrate.c:199-260; resident in system memory here, so nothing is copied).
/// - UVM_MIGRATE to the CPU: populated (stock's make_resident populates the CPU's pages, `block_populate_pages`,
///   uvm_va_block.c:4835); with system-memory residency nothing is copied and no GPU mapping is revoked, as stock
///   revokes only pages not already resident on the destination (uvm_va_block.c:4792-4804). The CPU's own mapping is
///   left to its fault (deviation: stock maps it, `block_migrate_map_unmapped_pages`, uvm_migrate.c:74-150; here the
///   ioctl holds no `mmap_lock`).
/// - SET_ACCESSED_BY: maps populated blocks only and populates nothing, as stock maps only resident pages
///   (`uvm_va_block_page_compute_highest_permission` answers NONE for a page resident nowhere, uvm_va_block.c:
///   11086-11088) of existing blocks (`for_each_va_block_in_va_range`, uvm_va_range.h:1143-1147; uvm_va_range.c:
///   2185-2204).
/// - A new tree: an eager range's blocks are mapped (H4); a lazy range's are left to that GPU's faults when it is
///   ready, else populated and mapped now (the range runs as mode 1 for that GPU).
pub fn steps(need: Need, lazy: bool, populated: bool, complete: bool) -> Option<Steps> {
    if !populated && !lazy {
        return None;
    }
    let populate = |account: bool| {
        (!populated).then_some(Populate {
            zero: true,
            account,
        })
    };
    let map = !populated || !complete;
    Some(match need {
        Need::CpuFault => Steps {
            populate: populate(true),
            map: false,
            insert_cpu: true,
        },
        Need::GpuFault => Steps {
            populate: populate(false),
            map,
            insert_cpu: false,
        },
        Need::MigrateToGpu => Steps {
            populate: populate(true),
            map,
            insert_cpu: false,
        },
        Need::MigrateToCpu => Steps {
            populate: populate(true),
            map: false,
            insert_cpu: false,
        },
        Need::AccessedBy if !populated => NOTHING,
        Need::AccessedBy => Steps {
            populate: None,
            map,
            insert_cpu: false,
        },
        Need::NewTree { ready: true } if lazy => NOTHING,
        Need::NewTree { .. } => Steps {
            populate: populate(true),
            map,
            insert_cpu: false,
        },
    })
}

/// The chunk order a lazily populated block gets: one order-9 chunk when the block covers its whole window and every
/// page of it is still live (the only case a 2 MiB PTE can map, uvm_va_block.c:7366-7405), else order-0 pages for its
/// live pages only (a block cut by a munmap before its first touch keeps no memory for the pages that went).
/// `block_alloc_cpu_chunk` tries the largest size that fits first, then smaller ones (uvm_va_block.c:1518-1560).
pub fn lazy_chunk_order(block: &Block, live: &PageMask) -> u32 {
    if block.is_full_window() && live.is_full() {
        9
    } else {
        0
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The stock prefetch heuristic (uvm_perf_prefetch.c), for stage S5. Not called by the driver yet; checked against
// vectors the stock functions computed (tools/gen_uvm_prefetch_vectors.c, prefetch_vectors.rs).
// ---------------------------------------------------------------------------------------------------------------

/// `UVM_PREFETCH_THRESHOLD_DEFAULT` (uvm_perf_prefetch.c:41): the `uvm_perf_prefetch_threshold` module parameter.
pub const PREFETCH_THRESHOLD_DEFAULT: u32 = 51;

/// `uvm_perf_prefetch_bitmap_tree_t` (uvm_perf_prefetch.h:41-50): a counter tree over a page mask, one leaf per page.
struct BitmapTree {
    pages: PageMask,
    offset: u16,
    leaf_count: u16,
    level_count: u8,
}

/// `ilog2(roundup_pow_of_two(n)) + 1`: the levels of a tree with `n` leaves.
fn tree_levels(leaf_count: u16) -> u8 {
    let pow2 = u32::from(leaf_count.max(1)).next_power_of_two();
    (31 - pow2.leading_zeros()) as u8 + 1
}

/// `compute_prefetch_region` (uvm_perf_prefetch.c:102-146): walking from the leaf of `page_index` to the root, the
/// largest subtree whose pages are more than `threshold`% set, clamped to `max_region`; (0, 0) for none. The
/// subtree of a level is `uvm_perf_prefetch_bitmap_tree_iter_get_range` (uvm_perf_utils.h:164-178: the leaves under
/// the node, aligned down, clipped to `leaf_count`).
fn compute_prefetch_region(
    page_index: u16,
    tree: &BitmapTree,
    max_region: BlockRegion,
    threshold: u32,
) -> (u16, u16) {
    let mut region = (0u16, 0u16);
    let node = page_index
        .wrapping_sub(max_region.first)
        .wrapping_add(tree.offset);
    for level in (0..tree.level_count).rev() {
        let max_leaves = 1u16 << (tree.level_count - 1 - level);
        let start = node & !(max_leaves - 1);
        let end = (start + max_leaves).min(tree.leaf_count);
        let leaves = end - start;
        let counter = tree.pages.region_weight(BlockRegion::new(
            usize::from(start),
            usize::from(start + leaves),
        ));
        if counter * 100 > u32::from(leaves) * threshold {
            region = (start, start + leaves);
        }
    }
    if region.1 != 0 {
        region.0 = region.0.wrapping_add(max_region.first);
        if region.0 < tree.offset {
            region.0 = tree.offset;
        } else {
            region.0 -= tree.offset;
            if region.0 < max_region.first {
                region.0 = max_region.first;
            }
        }
        region.1 = region.1.wrapping_add(max_region.first);
        if region.1 < tree.offset {
            region.1 = tree.offset;
        } else {
            region.1 -= tree.offset;
            if region.1 > max_region.outer {
                region.1 = max_region.outer;
            }
        }
    }
    region
}

/// `uvm_perf_prefetch_compute_ats` (uvm_perf_prefetch.c:466-486) with prefetching enabled: the pages to prefetch
/// for the faults in `faulted` within `faulted_region`, prefetch limited to `max_region`, `resident` the pages
/// already resident at the destination. The tree starts from `resident | faulted` shifted to `max_region`
/// (`init_bitmap_tree_from_region`, :221-237); each faulted page in order adds its prefetch region, stopping once one
/// reaches the end of `max_region` (`compute_prefetch_mask`, :283-301).
pub fn prefetch_compute(
    threshold: u32,
    faulted: &PageMask,
    faulted_region: BlockRegion,
    max_region: BlockRegion,
    resident: Option<&PageMask>,
) -> PageMask {
    let pages = match resident {
        Some(r) => r.or(faulted),
        None => *faulted,
    };
    let leaf_count = max_region.num_pages() as u16;
    let tree = BitmapTree {
        pages: pages.shift_right(usize::from(max_region.first)),
        offset: 0,
        leaf_count,
        level_count: tree_levels(leaf_count),
    };
    let mut out = PageMask::empty();
    for page in faulted_region.pages() {
        if !faulted.test(page) {
            continue;
        }
        let (first, outer) = compute_prefetch_region(page as u16, &tree, max_region, threshold);
        if first < outer {
            out.region_fill(BlockRegion::new(usize::from(first), usize::from(outer)));
        }
        if outer == max_region.outer {
            break;
        }
    }
    out
}
