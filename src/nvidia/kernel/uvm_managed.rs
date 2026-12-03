//! Managed memory with `uvm_managed=1` (managed plan stage S1, `nvdriver-work/notes/managed-plan.json`): the backing
//! of a managed range in blocks, as stock 620.73.04 lays it out, still allocated eagerly at mmap and still in system
//! memory only, so every block stays mapped in every GPU page tree of its owner from mmap to close and the GPU never
//! faults on managed memory, unless the S4a debug hook `uvm_r620_test_revoke` takes a block's mapping away.
//!
//! - A range is split into VA blocks (`managed::RangeGeometry`, uvm_va_range.c:118-134). A block that covers its
//!   whole 2 MiB window gets one order-9 chunk; edge blocks, and blocks whose order-9 allocation fails, get order-0
//!   pages (block_alloc_cpu_chunk tries the largest size first, uvm_va_block.c:1518-1560). Each chunk is DMA-mapped
//!   once per GPU (cpu_chunk_map_gpu_phys, uvm_pmm_sysmem.c:279-345).
//! - Each block is mapped into every owner tree with block-level operations (`managed::map_window`): one 2 MiB
//!   SYS_COH, VOL=1, RWA PTE for a full block whose chunk is 2 MiB-aligned (uvm_va_block.c:7366-7405; sysmem stays
//!   uncached, :131-156), else 4 KiB PTEs. One Upgrade invalidate per tree.
//! - The CPU maps nothing at mmap: `.fault` inserts the faulting block's pages (uvm_cpu_insert_page,
//!   uvm_va_block.c:7931-7990).
//! - VMA splits cut the range, closes free exactly their pages (`managed::closing_mask`); a block's backing goes once
//!   no page of it is live and the Downgrade invalidate is Done (I4).
//! - A GPU VA space created after the mmap gets every block of its owner (H4); UVM_MIGRATE to the CPU leaves the GPU
//!   mappings alone (H3, `managed_unmap_gpu`), except with `uvm_r620_test_revoke=1` ([`revoke`]).
//! - `uvm_r620_faults=3` (stage S4a): the R620 fault servicer maps a faulting block back into the faulting tree
//!   ([`service_fault`]).
//!
//! Locks (stage S4a lock split, `nv_rs_core::uvm::lock_order`): the range table belongs to `managed_sem`
//! ([`ManagedWrite`] for mmap, close and teardown, [`ManagedRead`] for the servicer, CPU faults and migrate); a block's
//! GPU mapping, revoke and CPU insert are serialized by its hashed mutex ([`BlockGuard`]); the page trees by the leaf
//! [`PtGuard`], which is never held across an invalidate (a push may wait 4 s; a runtime-worker fallback longer).
use super::*;
use core::sync::atomic::AtomicU64;
use nv_rs_core::uvm::managed::{
    self as mm, Block, BlockRegion, FlushOutcome, MapResult, PageMask, RangeGeometry, PAGES_PER_BLOCK,
};

unsafe extern "C" {
    fn nv_rs_uvm_chunk_alloc(order: u32) -> *mut c_void;
    fn nv_rs_uvm_chunk_free(kva: *mut c_void);
    fn nv_rs_uvm_chunk_dma_map(dev: *mut c_void, gpu_id: u32, kva: *mut c_void, size: u64, dma_out: *mut u64)
        -> i32;
    fn nv_rs_uvm_insert_pages(
        vma: *mut c_void,
        window_va: u64,
        chunk: *mut c_void,
        array: bool,
        first: u32,
        count: u32,
        upgrade_va: u64,
    ) -> i32;
}

/// The `uvm_managed` module parameter (0 or 1) and `uvm_managed_sys2m`, set once by `nv_rs_uvm_node_init`.
static MANAGED_MODE: AtomicU32 = AtomicU32::new(0);
static SYS_2M: AtomicU32 = AtomicU32::new(1);
/// The base of the range the last `managed_map_cpu_gpu` mapped with this path (u64::MAX: the eager path took it),
/// read back by `managed_range_tracked` right after, under the same lock.
static LAST_TRACKED_BASE: AtomicU64 = AtomicU64::new(u64::MAX);
/// Blocks mapped with one 2 MiB PTE and with 4 KiB PTEs (per tree), order-9 chunks allocated and order-0 pages
/// (managed plan unknowns U9, U17, U19: `nv_rs_uvm_managed_counters`, logged at every UVM file release).
static BLOCKS_2M: AtomicU64 = AtomicU64::new(0);
static BLOCKS_4K: AtomicU64 = AtomicU64::new(0);
static CHUNKS_ORDER9: AtomicU64 = AtomicU64::new(0);
static CHUNKS_ORDER0: AtomicU64 = AtomicU64::new(0);
/// Stage S4a: blocks the fault servicer mapped back (written; a block found complete is not counted), blocks a test
/// revoke unmapped, and revokes whose pushed invalidate did not complete.
static SERVICED_BLOCKS: AtomicU64 = AtomicU64::new(0);
static REVOKED_BLOCKS: AtomicU64 = AtomicU64::new(0);
static REVOKE_NOT_INVALIDATED: AtomicU64 = AtomicU64::new(0);

const ENOMEM: i32 = -12;
const EFAULT: i32 = -14;

pub(super) fn set_mode(mode: u32, sys2m: u32) -> bool {
    if mode > 1 {
        return false;
    }
    MANAGED_MODE.store(mode, Ordering::Relaxed);
    SYS_2M.store(u32::from(sys2m != 0), Ordering::Relaxed);
    true
}

pub(super) fn mode() -> u32 {
    MANAGED_MODE.load(Ordering::Relaxed)
}

/// `flags` of a [`BlockBacking`].
const BLOCK_POPULATED: u32 = 1 << 0;
/// `chunk` is one order-9 chunk; otherwise a page array.
const BLOCK_CHUNK_2M: u32 = 1 << 1;
/// A GPU may still translate to the backing (its invalidate failed): it is never freed.
const BLOCK_LEAKED: u32 = 1 << 2;

/// One VA block of a tracked range: stock's `uvm_va_block_t` reduced to what S1 needs (80 bytes). Allocated zeroed
/// (kvzalloc) in one array per range; fields are written one at a time, never copied by value, and only by a holder of
/// `managed_sem` for writing. DMA addresses are not kept here: the DMA table of `uvm_node.c` holds one mapping per chunk
/// and GPU and survives no GPU unbind, so it is asked each time (one lookup per order-9 block and tree).
#[repr(C)]
pub(super) struct BlockBacking {
    flags: u32,
    /// Pages of the block still mapped by a VMA.
    live: u32,
    /// `BLOCK_CHUNK_2M`: the kernel address of the order-9 chunk; otherwise a page array.
    chunk: *mut c_void,
    /// The live pages, window-relative.
    live_mask: PageMask,
}

/// The order-0 backing of a block, a page array: the kernel address of each window page (null outside the block),
/// as `nv_rs_uvm_insert_pages` reads it.
const PAGE_ARRAY_BYTES: usize = PAGES_PER_BLOCK * 8;

fn array_kva(array: *mut c_void, page: usize) -> *mut c_void {
    unsafe { ptr::read(array.cast::<*mut c_void>().add(page)) }
}

fn array_set_kva(array: *mut c_void, page: usize, kva: *mut c_void) {
    unsafe { ptr::write(array.cast::<*mut c_void>().add(page), kva) }
}

fn geometry(range: &ManagedRange) -> Option<RangeGeometry> {
    RangeGeometry::new(range.base, range.base + u64::from(range.pages) * PAGE_4K - 1)
}

/// The blocks of `range`, for a holder of `managed_sem` for writing (the only writers of a block's fields).
fn blocks_mut(range: &mut ManagedRange) -> &mut [BlockBacking] {
    if range.blocks.is_null() || range.nblocks == 0 {
        return &mut [];
    }
    // the range's own kvzalloc'd array of `nblocks` blocks
    unsafe { slice::from_raw_parts_mut(range.blocks, range.nblocks as usize) }
}

/// The blocks of `range`, for any holder of `managed_sem`.
fn blocks_of(range: &ManagedRange) -> &[BlockBacking] {
    if range.blocks.is_null() || range.nblocks == 0 {
        return &[];
    }
    unsafe { slice::from_raw_parts(range.blocks, range.nblocks as usize) }
}

/// Whether a new managed mmap of `owner` takes this path: `uvm_managed=1`, no GV100 replayable fault ring (its
/// mapper serves the eager ranges), and every GPU page tree of the owner on the R620 GPU (or none yet).
pub(super) fn eligible(owner: usize) -> bool {
    if mode() == 0 || unsafe { rmapi_node::is_replayable_fault_buffer_enabled() } {
        return false;
    }
    let mut g = PtGuard::lock();
    trees(&mut g).iter().filter(|t| t.active && t.owner == owner).all(|t| r620_tree(t.gpu_id))
}

#[cfg(not(nv_rs_edu_guest))]
fn r620_tree(gpu_id: u32) -> bool {
    crate::gsp_client::r620_gpu(gpu_id)
}

#[cfg(nv_rs_edu_guest)]
fn r620_tree(_gpu_id: u32) -> bool {
    false
}

pub(super) fn take_tracked(base: u64) -> bool {
    LAST_TRACKED_BASE.swap(u64::MAX, Ordering::Relaxed) == base
}

/// Frees what a block holds (the caller decided it may: no live page, invalidate Done).
fn free_block(b: &mut BlockBacking) {
    if b.flags & BLOCK_POPULATED == 0 || b.flags & BLOCK_LEAKED != 0 {
        return;
    }
    if b.flags & BLOCK_CHUNK_2M != 0 {
        unsafe { nv_rs_uvm_chunk_free(b.chunk) };
    } else if !b.chunk.is_null() {
        for page in 0..PAGES_PER_BLOCK {
            let kva = array_kva(b.chunk, page);
            if !kva.is_null() {
                unsafe { nv_rs_uvm_chunk_free(kva) };
            }
        }
        unsafe { nv_rs_uvm_kvfree(b.chunk) };
    }
    b.flags = 0;
    b.chunk = ptr::null_mut();
}

/// The backing of block `b` (`block`'s pages, all zeroed): an order-9 chunk for a full window, else order-0 pages.
fn populate_block(b: &mut BlockBacking, block: &Block) -> bool {
    if block.is_full_window() {
        let kva = unsafe { nv_rs_uvm_chunk_alloc(9) };
        if !kva.is_null() {
            b.chunk = kva;
            b.flags = BLOCK_POPULATED | BLOCK_CHUNK_2M;
            CHUNKS_ORDER9.fetch_add(1, Ordering::Relaxed);
            return true;
        }
    }
    let array = unsafe { nv_rs_uvm_kvzalloc(PAGE_ARRAY_BYTES) };
    if array.is_null() {
        return false;
    }
    b.chunk = array;
    b.flags = BLOCK_POPULATED;
    let mask = block.window_mask();
    for page in 0..PAGES_PER_BLOCK {
        if mask.test(page) {
            let kva = unsafe { nv_rs_uvm_chunk_alloc(0) };
            if kva.is_null() {
                return false;
            }
            array_set_kva(array, page, kva);
            CHUNKS_ORDER0.fetch_add(1, Ordering::Relaxed);
        }
    }
    true
}

/// The DMA address of window page `page` of `b` on the GPU of `dev` / `gpu_id`: the chunk's mapping for that GPU, made
/// on first use (`nv_rs_uvm_chunk_dma_map`). `None`: no page there, or the mapping failed.
fn block_dma(b: &BlockBacking, dev: *mut c_void, gpu_id: u32, page: usize) -> Option<u64> {
    let mut dma = 0u64;
    if b.flags & BLOCK_CHUNK_2M != 0 {
        if unsafe { nv_rs_uvm_chunk_dma_map(dev, gpu_id, b.chunk, PAGE_2M, &mut dma) } != 0 {
            return None;
        }
        return Some(dma + page as u64 * PAGE_4K);
    }
    let kva = array_kva(b.chunk, page);
    if kva.is_null() || unsafe { nv_rs_uvm_chunk_dma_map(dev, gpu_id, kva, PAGE_4K, &mut dma) } != 0 {
        return None;
    }
    Some(dma)
}

/// The managed PTE: system memory, uncached (VOL=1: stock keeps sysmem uncached unless fully coherent,
/// uvm_va_block.c:131-156), RWA, pitch, as the eager path writes it; the GA10x/Turing kind applied as the tree stores
/// it.
fn managed_pte(tree: &SysmemPageTree, dma: u64) -> u64 {
    managed_pte_for(tree.gpu_id, dma)
}

fn managed_pte_for(gpu_id: u32, dma: u64) -> u64 {
    let pte = mmu_v2::make_pte_4k_kind(dma, false, Protection::ReadWriteAtomic, false, mmu_v2::PTE_KIND_PITCH);
    #[cfg(not(nv_rs_edu_guest))]
    let pte = crate::gsp_route::ga10x_kind(gpu_id, pte);
    #[cfg(nv_rs_edu_guest)]
    let _ = gpu_id;
    pte
}

/// Maps the live pages of block `b` (`block`) into `tree`: one 2 MiB PTE when `allow_2m`, `uvm_managed_sys2m=1`, the
/// block is a full window with an order-9 chunk and its DMA address is 2 MiB-aligned (uvm_va_block.c:7366-7405), else
/// 4 KiB PTEs. `NeedsMerge` changes nothing (`managed::map_window`). The caller holds the page-tree lock (`tree`).
fn map_block(
    b: &BlockBacking,
    tree: &mut SysmemPageTree,
    block: &Block,
    allow_2m: bool,
) -> Result<MapResult, NvStatus> {
    let chunk2m = b.flags & BLOCK_CHUNK_2M != 0;
    let (dev, gpu_id) = (tree.dev, tree.gpu_id);
    // every DMA mapping the PTEs need, made up front so a failure is an error and not a PTE
    let mut first_dma = 0u64;
    if chunk2m {
        first_dma = block_dma(b, dev, gpu_id, 0).ok_or(status::NO_MEMORY)?;
    } else {
        for page in 0..PAGES_PER_BLOCK {
            if b.live_mask.test(page) {
                block_dma(b, dev, gpu_id, page).ok_or(status::NO_MEMORY)?;
            }
        }
    }
    let pte_2m = (allow_2m
        && SYS_2M.load(Ordering::Relaxed) != 0
        && chunk2m
        && b.live_mask.is_full()
        && first_dma & (PAGE_2M - 1) == 0)
        .then(|| managed_pte(tree, first_dma));
    let pte_4k = |page: usize| -> u64 {
        let dma = if chunk2m {
            first_dma + page as u64 * PAGE_4K
        } else {
            // the mapping made above, found again in the DMA table
            block_dma(b, dev, gpu_id, page).unwrap_or(0)
        };
        managed_pte_for(gpu_id, dma)
    };
    let mask = b.live_mask;
    let r = mm::map_window(tree, block.window(), &mask, pte_2m, &pte_4k).map_err(|_| status::NO_MEMORY)?;
    match r {
        MapResult::Mapped2M => BLOCKS_2M.fetch_add(1, Ordering::Relaxed),
        MapResult::Mapped4K => BLOCKS_4K.fetch_add(1, Ordering::Relaxed),
        MapResult::NeedsMerge => 0,
    };
    Ok(r)
}

/// Whether every live page of `b` has a translation in `tree` (a block found complete needs no write).
fn block_complete(b: &BlockBacking, tree: &SysmemPageTree, block: &Block) -> bool {
    let window = block.window();
    matches!(tree.slot(window), mm::SlotState::Pte2M(_))
        || (0..PAGES_PER_BLOCK)
            .filter(|p| b.live_mask.test(*p))
            .all(|p| mm::translation(tree, window, p).is_some())
}

/// The page tree at index `i` of `PAGE_TREES` (stable while `managed_sem` is held for writing: trees are created and
/// destroyed only under it), and its invalidate target.
fn tree_at<'g>(g: &'g mut PtGuard, i: usize) -> Option<&'g mut SysmemPageTree> {
    trees(g).as_mut_slice().get_mut(i)
}

/// The indices of the active page trees of `owner`, at most 16 (an owner has one tree per registered GPU), for a holder
/// of `managed_sem` for writing.
fn owner_trees(owner: usize, out: &mut [usize; 16]) -> usize {
    let mut g = PtGuard::lock();
    let mut n = 0;
    for (i, t) in trees(&mut g).iter().enumerate() {
        if t.active && t.owner == owner && n < out.len() {
            out[n] = i;
            n += 1;
        }
    }
    n
}

/// Maps every live block of `range` into the tree at index `ti`. Blocks whose slot holds a leftover 4 KiB table without
/// live entries where a 2 MiB PTE goes are merged as block_gpu_pte_merge_2m does (uvm_va_block.c:6478-6520): their
/// slots are cleared, the tree is invalidated once (with the page-tree lock dropped), then the 2 MiB PTEs go in;
/// without a Done invalidate those blocks keep 4 KiB PTEs (the detached table is reused). `Err`: a page table or DMA
/// mapping could not be had; what was written stays for the caller's unmap. The caller holds `managed_sem` for writing.
fn map_range_into(range: &ManagedRange, ti: usize) -> Result<(), NvStatus> {
    let Some(geo) = geometry(range) else {
        return Err(status::INVALID_ARGUMENT);
    };
    let blocks = blocks_of(range);
    let (merging, gpu_id, root) = {
        let mut g = PtGuard::lock();
        let Some(tree) = tree_at(&mut g, ti) else {
            return Err(status::INVALID_STATE);
        };
        let mut merging = false;
        for (i, b) in blocks.iter().enumerate() {
            let Some(block) = geo.block(i) else {
                continue;
            };
            if b.live == 0 || b.flags & BLOCK_POPULATED == 0 {
                continue;
            }
            if map_block(b, tree, &block, true)? == MapResult::NeedsMerge {
                mm::merge_prepare(tree, block.window());
                merging = true;
            }
        }
        (merging, tree.gpu_id, tree.root_phys)
    };
    if !merging {
        return Ok(());
    }
    let invalidated = flush_tree_tlb_nonblocking(gpu_id, root, PteUpdate::Downgrade) == TlbFlush::Done;
    let mut g = PtGuard::lock();
    let Some(tree) = tree_at(&mut g, ti) else {
        return Err(status::INVALID_STATE);
    };
    for (i, b) in blocks.iter().enumerate() {
        let Some(block) = geo.block(i) else {
            continue;
        };
        if b.live == 0 || b.flags & BLOCK_POPULATED == 0 || tree.slot(block.window()) != mm::SlotState::Empty {
            continue;
        }
        map_block(b, tree, &block, invalidated)?;
    }
    Ok(())
}

/// [`map_block`] of one block into the tree with `token`, with a merge done on the spot (one invalidate, the page-tree
/// lock dropped for it). The caller holds `managed_sem` and the block's mutex.
fn map_block_merging(b: &BlockBacking, token: u64, block: &Block) -> Result<(), NvStatus> {
    let (gpu_id, root) = {
        let mut g = PtGuard::lock();
        let Some(tree) = find_tree_mut(&mut g, token) else {
            return Err(status::INVALID_STATE);
        };
        if map_block(b, tree, block, true)? != MapResult::NeedsMerge {
            return Ok(());
        }
        mm::merge_prepare(tree, block.window());
        (tree.gpu_id, tree.root_phys)
    };
    let invalidated = flush_tree_tlb_nonblocking(gpu_id, root, PteUpdate::Downgrade) == TlbFlush::Done;
    let mut g = PtGuard::lock();
    let Some(tree) = find_tree_mut(&mut g, token) else {
        return Err(status::INVALID_STATE);
    };
    map_block(b, tree, block, invalidated)?;
    Ok(())
}

/// Removes from the tree at index `ti` the live pages of every block inside the closing span `close` (all live pages
/// when None); whether anything was unmapped.
fn unmap_range_from(range: &ManagedRange, ti: usize, close: Option<(u64, u64)>) -> bool {
    let Some(geo) = geometry(range) else {
        return false;
    };
    let mut g = PtGuard::lock();
    let Some(tree) = tree_at(&mut g, ti) else {
        return false;
    };
    let mut any = false;
    for (i, b) in blocks_of(range).iter().enumerate() {
        let Some(block) = geo.block(i) else {
            continue;
        };
        let mask = match close {
            Some((s, e)) => mm::closing_mask(&block, &b.live_mask, s, e),
            None => b.live_mask,
        };
        if mask.is_empty() {
            continue;
        }
        any = true;
        if mm::unmap_window(tree, block.window(), &mask) == mm::UnmapResult::OverUnmapped {
            PDE0_SPLIT_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
    any
}

/// The Downgrade invalidate of every tree in `idx`, worst outcome; the page-tree lock is taken only to read each tree's
/// target, never across the invalidate.
fn flush_trees(idx: &[usize], update: PteUpdate) -> TlbFlush {
    let mut flush = TlbFlush::Done;
    for &ti in idx {
        let target = {
            let mut g = PtGuard::lock();
            tree_at(&mut g, ti).map(|t| (t.gpu_id, t.root_phys))
        };
        if let Some((gpu_id, root)) = target {
            flush = flush.max(flush_tree_tlb_nonblocking(gpu_id, root, update));
        }
    }
    flush
}

fn outcome(flush: TlbFlush) -> FlushOutcome {
    match flush {
        TlbFlush::Done => FlushOutcome::Done,
        TlbFlush::Deferred => FlushOutcome::Deferred,
        TlbFlush::Failed => FlushOutcome::Failed,
    }
}

/// `managed_map_cpu_gpu` for a tracked range: blocks, chunks, one DMA mapping per chunk and GPU, block PTEs in every
/// owner tree, one Upgrade invalidate per tree; no CPU page is inserted. On any failure what was mapped is unmapped and
/// invalidated, and freed as the invalidate allows. The caller holds `managed_sem` for writing (`w`).
pub(super) fn map_range(w: &mut ManagedWrite, owner: usize, base: u64, length: u64) -> NvStatus {
    LAST_TRACKED_BASE.store(u64::MAX, Ordering::Relaxed);
    let Some(geo) = RangeGeometry::new(base, base + length - 1) else {
        return status::INVALID_ARGUMENT;
    };
    let table = ranges_mut(w);
    let slot_idx = if let Some(idx) = table.iter().position(|e| !e.active && !e.retired) {
        idx
    } else {
        let Some(idx) = table.push(ManagedRange::empty()) else {
            return status::NO_MEMORY;
        };
        idx
    };
    let nblocks = geo.num_blocks();
    let blocks = unsafe { nv_rs_uvm_kvzalloc(nblocks.saturating_mul(mem::size_of::<BlockBacking>())) }
        .cast::<BlockBacking>();
    if blocks.is_null() {
        return status::NO_MEMORY;
    }
    let range = &mut table.as_mut_slice()[slot_idx];
    *range = ManagedRange::empty();
    range.owner = owner;
    range.base = base;
    range.pages = (length / PAGE_4K) as u32;
    range.tracked = true;
    range.blocks = blocks;
    range.nblocks = nblocks as u32;
    let mut st = status::OK;
    for (i, b) in blocks_mut(range).iter_mut().enumerate() {
        let Some(block) = geo.block(i) else {
            continue;
        };
        if !populate_block(b, &block) {
            st = status::NO_MEMORY;
            break;
        }
        b.live_mask = block.window_mask();
        b.live = block.num_pages() as u32;
    }
    let mut idx = [0usize; 16];
    let n = owner_trees(owner, &mut idx);
    if st == status::OK {
        for &ti in &idx[..n] {
            if let Err(e) = map_range_into(range, ti) {
                st = e;
                break;
            }
        }
    }
    if st != status::OK {
        // everything goes: unmapped from every owner tree, invalidated, then freed as the invalidate allows
        free_range(range);
        return st;
    }
    flush_trees(&idx[..n], PteUpdate::Upgrade);
    range.active = true;
    LAST_TRACKED_BASE.store(base, Ordering::Relaxed);
    st
}

/// A whole tracked range goes (its last VMA closed, the file released, module unload, or a failed mmap): every live
/// page is unmapped from the owner trees, one Downgrade invalidate per tree, then the blocks go as it allows. The
/// caller holds `managed_sem` for writing (it reaches `range` through [`ranges_mut`]).
pub(super) fn free_range(range: &mut ManagedRange) {
    let mut idx = [0usize; 16];
    let n = owner_trees(range.owner, &mut idx);
    let mut unmapped = false;
    for &ti in &idx[..n] {
        unmapped |= unmap_range_from(range, ti, None);
    }
    // a block kept by an earlier close whose invalidate was deferred is freed only after one that is Done
    let kept = blocks_of(range).iter().any(|b| b.flags & BLOCK_POPULATED != 0 && b.flags & BLOCK_LEAKED == 0);
    let flush = if unmapped || kept {
        flush_trees(&idx[..n], PteUpdate::Downgrade)
    } else {
        TlbFlush::Done
    };
    for b in blocks_mut(range).iter_mut() {
        b.live = 0;
        b.live_mask = PageMask::empty();
    }
    retire_managed_range(range, flush);
}

/// `retire_managed_range` for a tracked range: the blocks go when the invalidate was Done, are kept (retired slot)
/// when it was deferred, and leak when it failed.
pub(super) fn retire(range: &mut ManagedRange, flush: TlbFlush) {
    match mm::backing_fate(outcome(flush)) {
        mm::BackingFate::Wait => {
            range.active = false;
            range.retired = true;
            return;
        }
        mm::BackingFate::Free => {
            for b in blocks_mut(range).iter_mut() {
                free_block(b);
            }
        }
        mm::BackingFate::Leak => {}
    }
    if !range.blocks.is_null() {
        unsafe { nv_rs_uvm_kvfree(range.blocks.cast()) };
    }
    *range = ManagedRange::empty();
}

/// The VMA span `[start, end)` of `owner`'s tracked ranges closed: its live pages are unmapped from the owner trees
/// (a 2 MiB PTE split first), one Downgrade invalidate per tree, then every block left without a live page is freed
/// (Done), kept for the range's teardown (Deferred), or leaked (Failed). A range without live pages goes. The caller
/// holds `managed_sem` for writing.
pub(super) fn close_range(w: &mut ManagedWrite, owner: usize, start: u64, end: u64) {
    let mut idx = [0usize; 16];
    let n = owner_trees(owner, &mut idx);
    for range in ranges_mut(w).iter_mut() {
        if !range.active || !range.tracked || range.owner != owner {
            continue;
        }
        let range_end = range.base + u64::from(range.pages) * PAGE_4K;
        if end <= range.base || start >= range_end {
            continue;
        }
        let Some(geo) = geometry(range) else {
            continue;
        };
        let mut unmapped = false;
        for &ti in &idx[..n] {
            unmapped |= unmap_range_from(range, ti, Some((start, end)));
        }
        let flush = if unmapped {
            flush_trees(&idx[..n], PteUpdate::Downgrade)
        } else {
            TlbFlush::Done
        };
        let mut any_live = false;
        for (i, b) in blocks_mut(range).iter_mut().enumerate() {
            let Some(block) = geo.block(i) else {
                continue;
            };
            let closing = mm::closing_mask(&block, &b.live_mask, start, end);
            if !closing.is_empty() {
                b.live_mask = b.live_mask.and_not(&closing);
                b.live = b.live.saturating_sub(closing.weight());
                if b.live == 0 {
                    match mm::backing_fate(outcome(flush)) {
                        mm::BackingFate::Free => free_block(b),
                        // freed by the range's teardown, after its own invalidate
                        mm::BackingFate::Wait => {}
                        mm::BackingFate::Leak => b.flags |= BLOCK_LEAKED,
                    }
                }
            }
            any_live |= b.live != 0;
        }
        if !any_live {
            // nothing of the range is mapped by a VMA any more: what is left (blocks kept for a deferred
            // invalidate) goes with the range, after its own invalidate
            free_range(range);
        }
    }
}

/// Where the live page at `addr` of a tracked range of `owner` is: the range's index, its block index, the page's
/// window index and the block.
fn find_live(table: &KernelVec<ManagedRange>, owner: usize, addr: u64) -> Option<(usize, usize, usize, Block)> {
    for (ri, range) in table.iter().enumerate() {
        if !range.active || !range.tracked || range.owner != owner {
            continue;
        }
        let Some(geo) = geometry(range) else {
            continue;
        };
        let Some(i) = geo.block_index(addr) else {
            continue;
        };
        let Some(block) = geo.block(i) else {
            continue;
        };
        let page = block.window_page(block.page_index(addr)?);
        let b = blocks_of(range).get(i)?;
        if b.live_mask.test(page) && b.flags & BLOCK_POPULATED != 0 {
            return Some((ri, i, page, block));
        }
    }
    None
}

/// `.fault` / `.page_mkwrite` of a tracked VMA: every page of the faulting block inside the VMA is CPU-mapped (a
/// documented superset of stock, which maps the pages it services plus prefetch hints, uvm_va_block.c:11551-11600).
/// `mkwrite`: the faulting page is mapped read-only (a write after mprotect) and is re-inserted writable. 0, -ENOMEM
/// or -EFAULT (SIGBUS: no live managed page there). Takes `managed_sem` for reading and the block's mutex (stage S4a:
/// with `uvm_r620_faults=3` the caller holds nothing else but `mmap_lock`; otherwise `nv_rs_uvm_lock` too).
pub(super) fn cpu_fault(owner: usize, vma: *mut c_void, addr: u64, mkwrite: bool) -> i32 {
    let page_va = addr & !(PAGE_4K - 1);
    let r = ManagedRead::lock();
    let table = ranges(&r);
    let Some((ri, i, _page, block)) = find_live(table, owner, page_va) else {
        return EFAULT;
    };
    let Some(b) = table.as_slice().get(ri).and_then(|range| blocks_of(range).get(i)) else {
        return EFAULT;
    };
    let _block = BlockGuard::lock(owner, block.window());
    let region = BlockRegion::new(block.window_page(0), block.window_page(0) + block.num_pages());
    let array = b.flags & BLOCK_CHUNK_2M == 0;
    let rc = unsafe {
        nv_rs_uvm_insert_pages(
            vma,
            block.window(),
            b.chunk,
            array,
            u32::from(region.first),
            region.num_pages() as u32,
            if mkwrite { page_va } else { 0 },
        )
    };
    if rc == 0 {
        0
    } else if rc == ENOMEM {
        ENOMEM
    } else {
        EFAULT
    }
}

/// The NUMA node of the live managed page at `address`, for `UVM_QUERY_RESIDENCY` (the caller holds `managed_sem`).
pub(super) fn page_node(table: &KernelVec<ManagedRange>, owner: usize, address: u64) -> Option<i32> {
    let (ri, i, page, _) = find_live(table, owner, address & !(PAGE_4K - 1))?;
    let b = blocks_of(table.as_slice().get(ri)?).get(i)?;
    let kva = if b.flags & BLOCK_CHUNK_2M != 0 {
        b.chunk.cast::<u8>().wrapping_add(page * PAGE_4K as usize).cast::<c_void>()
    } else {
        array_kva(b.chunk, page)
    };
    (!kva.is_null()).then(|| unsafe { nv_rs_uvm_page_nid(kva) })
}

/// H4: a GPU page tree (at index `ti`) created for `owner` after its tracked mmaps gets every live block, before the
/// page directory is set (so no invalidate: the GPU has never walked it). Stock maps managed blocks into a new GPU VA
/// space through its fault path and policies (uvm_va_range_add_gpu_va_space); with eager mapping the block must be
/// mapped before any GPU access. On failure the caller destroys the tree. The caller holds `managed_sem` for writing.
pub(super) fn map_into_new_tree(w: &mut ManagedWrite, owner: usize, ti: usize) -> NvStatus {
    for range in ranges_mut(w).iter() {
        if range.active && range.tracked && range.owner == owner {
            if let Err(st) = map_range_into(range, ti) {
                return st;
            }
        }
    }
    status::OK
}

/// `managed_prefetch_gpu` (UVM_MIGRATE to a GPU, SetAccessedBy) over the tracked range `range` within
/// `[base, base + length)` in the tree `token`: every block is mapped from mmap to close in every owner tree, so this
/// only remaps a block whose translation is missing (a tree that lost it, a test revoke). Each block under its mutex.
/// Returns whether anything was written. The caller holds `managed_sem` for reading.
pub(super) fn prefetch(range: &ManagedRange, token: u64, base: u64, length: u64) -> Result<bool, NvStatus> {
    let Some(geo) = geometry(range) else {
        return Ok(false);
    };
    let mut changed = false;
    for (i, b) in blocks_of(range).iter().enumerate() {
        let Some(block) = geo.block(i) else {
            continue;
        };
        if block.end < base || block.start >= base + length || b.live == 0 {
            continue;
        }
        let _block = BlockGuard::lock(range.owner, block.window());
        let complete = {
            let mut g = PtGuard::lock();
            let Some(tree) = find_tree_mut(&mut g, token) else {
                return Err(status::INVALID_STATE);
            };
            block_complete(b, tree, &block)
        };
        if complete {
            continue;
        }
        map_block_merging(b, token, &block)?;
        changed = true;
    }
    Ok(changed)
}

/// pr_info of the block counters after a tracked mmap (U9, U17, U19).
pub(super) fn counters() -> (u64, u64, u64, u64) {
    (
        BLOCKS_2M.load(Ordering::Relaxed),
        BLOCKS_4K.load(Ordering::Relaxed),
        CHUNKS_ORDER9.load(Ordering::Relaxed),
        CHUNKS_ORDER0.load(Ordering::Relaxed),
    )
}

/// Stage S4a's counters: blocks the servicer mapped back, blocks a test revoke unmapped, revokes not invalidated.
pub(crate) fn s4a_counters() -> (u64, u64, u64) {
    (
        SERVICED_BLOCKS.load(Ordering::Relaxed),
        REVOKED_BLOCKS.load(Ordering::Relaxed),
        REVOKE_NOT_INVALIDATED.load(Ordering::Relaxed),
    )
}

// ---- stage S4a: the fault servicer's block service and the test revoke ----

/// The pushed TLB invalidate of the tree rooted at `pdb` on the UVM kernel channel (`ga10x_uvmch::push_live`: the
/// producer only, never the runtime worker): stock's `tlb_invalidate_all` of the PDB (uvm_ampere_host.c:209-267) with
/// the membar of `update` (`block_pte_op_membar`, uvm_va_block.c:6549-6559: none for a MAP, SYS for a revoke of system
/// memory). Err: the errno of a push that did not complete.
#[cfg(not(nv_rs_edu_guest))]
fn pushed_only_invalidate(gpu_id: u32, pdb: u64, update: PteUpdate) -> Result<(), i32> {
    let Some(phys) = uvm_channel::invalidate_pdb(pdb) else {
        return Err(-22);
    };
    let membar = uvm_channel::invalidate_membar(update);
    crate::ga10x_uvmch::push_live(gpu_id, |p| p.tlb_invalidate_all(phys, uvm_channel::INVALIDATE_DEPTH, membar))
}

#[cfg(nv_rs_edu_guest)]
fn pushed_only_invalidate(_gpu_id: u32, _pdb: u64, _update: PteUpdate) -> Result<(), i32> {
    Err(-5)
}

/// `uvm_r620_faults=3`: service a fault at `va` of the GPU VA space whose tree is rooted at `pdb` on the R620 GPU
/// `gpu_id`, for the fault servicer (which holds the fault service mutex and nothing of the RM API node, `mmap_lock` or
/// `nv_rs_uvm_lock`). As stock's `service_fault_batch_block` (uvm_gpu_replayable_faults.c:1584-1700) with the VA
/// space's lock for reading (`managed_sem`) and the block's lock: the tree's owner looked up (a tree being destroyed is
/// detached and not found: [`Serviced::Gone`], never mapped into a tree that goes; the replayable servicer cancels it,
/// the non-replayable one ignores it as stock's `exit_no_channel`, uvm_gpu_non_replayable_faults.c:754-768, 826), the
/// live managed block holding `va` found among that owner's ranges only (another process's range at the same VA is
/// never mapped here), its backing mapped in that tree alone (it is resident in system memory:
/// `uvm_va_block_service_locked` maps the faulting GPU to the resident copy) and the change invalidated with a pushed
/// MAP invalidate (no membar, uvm_va_block.c:6549-6559) before the servicer's replay. A block found complete (a
/// duplicate, or another fault serviced it) needs no write. Deviation: a slot that would need a 2 MiB merge (a leftover
/// 4 KiB table) gets 4 KiB PTEs (the merge's mid-way invalidate is left to the writers' paths).
pub(crate) fn service_fault(gpu_id: u32, pdb: u64, va: u64) -> nv_rs_core::uvm::r620_service::Serviced {
    use nv_rs_core::uvm::r620_service::Serviced;
    let r = ManagedRead::lock();
    // no active tree that is not detached has the PDB: its VA space is being destroyed (`uvm_gpu_va_space_get` fails)
    let Some((owner, token)) = ({
        let mut g = PtGuard::lock();
        trees(&mut g)
            .iter()
            .find(|t| t.active && !t.detached && t.gpu_id == gpu_id && t.root_phys == pdb)
            .map(|t| (t.owner, t.token))
    }) else {
        return Serviced::Gone;
    };
    let table = ranges(&r);
    let Some((ri, i, _page, block)) = find_live(table, owner, va & !(PAGE_4K - 1)) else {
        return Serviced::NotManaged;
    };
    let Some(b) = table.as_slice().get(ri).and_then(|range| blocks_of(range).get(i)) else {
        return Serviced::NotManaged;
    };
    let _block = BlockGuard::lock(owner, block.window());
    let wrote = {
        let mut g = PtGuard::lock();
        // checked again under the page-tree lock: detached (or re-rooted) since the lookup, the VA space is going
        let Some(tree) = find_tree_mut(&mut g, token) else {
            return Serviced::Gone;
        };
        if tree.detached || tree.root_phys != pdb {
            return Serviced::Gone;
        }
        if block_complete(b, tree, &block) {
            false
        } else {
            match map_block(b, tree, &block, true) {
                Ok(MapResult::NeedsMerge) => {
                    if map_block(b, tree, &block, false).is_err() {
                        return Serviced::NotManaged;
                    }
                }
                Ok(_) => {}
                Err(_) => return Serviced::NotManaged,
            }
            true
        }
    };
    if !wrote {
        return Serviced::Mapped;
    }
    match pushed_only_invalidate(gpu_id, pdb, PteUpdate::Upgrade) {
        Ok(()) => {
            SERVICED_BLOCKS.fetch_add(1, Ordering::Relaxed);
            Serviced::Mapped
        }
        Err(e) => Serviced::Failed(e),
    }
}

/// `uvm_r620_test_revoke=1` (debug, stage S4a): UVM_MIGRATE to the CPU of `[base, base + length)` really removes the
/// tree `token`'s translations of the live pages of the tracked blocks it covers (stock unmaps the GPU from the pages
/// it migrates to the CPU, `uvm_va_block_make_resident_copy`, uvm_va_block.c:4752-4867; here nothing is copied, the
/// pages stay where they are), so the GPU's next access faults and the servicer maps the block back. Each block under
/// its mutex, invalidated with a pushed downgrade (SYS membar) and never the runtime worker: the backing is not freed by
/// a revoke, so an invalidate that did not complete only leaves the old translation usable (counted). Returns the
/// blocks revoked. The caller holds the RM API node lock, `nv_rs_uvm_lock` and `managed_sem` for reading.
pub(super) fn revoke(r: &ManagedRead, token: u64, base: u64, length: u64) -> u32 {
    let Some((owner, gpu_id, pdb)) = ({
        let mut g = PtGuard::lock();
        find_tree_mut(&mut g, token).map(|t| (t.owner, t.gpu_id, t.root_phys))
    }) else {
        return 0;
    };
    let end = base.saturating_add(length);
    let mut revoked = 0u32;
    for range in ranges(r).iter() {
        if !range.active || !range.tracked || range.owner != owner {
            continue;
        }
        let Some(geo) = geometry(range) else {
            continue;
        };
        for (i, b) in blocks_of(range).iter().enumerate() {
            let Some(block) = geo.block(i) else {
                continue;
            };
            if block.end < base || block.start >= end || b.live == 0 {
                continue;
            }
            let mask = mm::closing_mask(&block, &b.live_mask, base, end);
            if mask.is_empty() {
                continue;
            }
            let _block = BlockGuard::lock(owner, block.window());
            {
                let mut g = PtGuard::lock();
                let Some(tree) = find_tree_mut(&mut g, token) else {
                    return revoked;
                };
                if mm::unmap_window(tree, block.window(), &mask) == mm::UnmapResult::OverUnmapped {
                    PDE0_SPLIT_FAILURES.fetch_add(1, Ordering::Relaxed);
                }
            }
            revoked += 1;
            REVOKED_BLOCKS.fetch_add(1, Ordering::Relaxed);
            if pushed_only_invalidate(gpu_id, pdb, PteUpdate::Downgrade).is_err() {
                REVOKE_NOT_INVALIDATED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    revoked
}
