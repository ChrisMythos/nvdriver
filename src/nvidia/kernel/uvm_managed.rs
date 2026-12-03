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
//! - `uvm_managed=2` (stage S4b, needs `uvm_r620_faults=3`): a range is lazy. Its mmap allocates and fills in only the
//!   block table (stock's `uvm_va_range_create_mmap` allocates only `managed_range->blocks`, uvm_va_range.c:214-270),
//!   without the 256 MiB bound; a block gets zeroed backing on its first CPU fault, GPU fault or migrate
//!   ([`populate_lazily`], `managed::steps`) and is mapped in a GPU tree only on that GPU's own fault, UVM_MIGRATE or
//!   SET_ACCESSED_BY. A process whose GPU does not service faults (fault buffer or UVM kernel channel not Ready) gets
//!   eager ranges, as mode 1 (`managed::lazy_choice`, counted and noted); a tree created later for such a GPU gets the
//!   lazy ranges populated and mapped at its creation ([`map_into_new_tree`]).
//!
//! Locks (stage S4a lock split, `nv_rs_core::uvm::lock_order`): the range table belongs to `managed_sem`
//! ([`ManagedWrite`] for mmap, close and teardown, [`ManagedRead`] for the servicer, CPU faults and migrate); a block's
//! GPU mapping, revoke, CPU insert and (stage S4b) population are serialized by its hashed mutex ([`BlockGuard`]); the
//! page trees by the leaf [`PtGuard`], which is never held across an invalidate (a push may wait 4 s; a runtime-worker
//! fallback longer) nor across a population.
use super::*;
use core::sync::atomic::{AtomicPtr, AtomicU64};
use nv_rs_core::uvm::managed::{
    self as mm, Block, BlockRegion, FlushOutcome, MapResult, PageMask, RangeGeometry, PAGES_PER_BLOCK,
};

unsafe extern "C" {
    fn nv_rs_uvm_chunk_alloc(order: u32) -> *mut c_void;
    /// `nv_rs_uvm_chunk_alloc` with `__GFP_ACCOUNT` only when `account` (stage S4b: a GPU fault's population runs in
    /// the servicer, without the process's mm).
    fn nv_rs_uvm_chunk_alloc_flags(order: u32, account: bool) -> *mut c_void;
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

/// The `uvm_managed` mode in effect (0, 1 or 2) and `uvm_managed_sys2m`, set once by `nv_rs_uvm_node_init`: the
/// parameter, then 2 without `uvm_r620_faults=3` in effect made 1 ([`resolve_lazy`]).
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
/// Stage S4b (plan: "Fail safe ... with a klog line and a counter"): loads at which `uvm_managed=2` ran as 1; mmaps
/// that went lazy; mmaps of mode 2 that ran as mode 1 because a GPU of the process did not service faults; lazy ranges
/// populated and mapped for a new tree whose GPU did not; blocks populated by a CPU fault, by a GPU fault, by a
/// migrate or SET_ACCESSED_BY's caller or a new tree; populations that failed.
static LAZY_MODE_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static LAZY_RANGES: AtomicU64 = AtomicU64::new(0);
static LAZY_EAGER_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static LAZY_TREE_FILLS: AtomicU64 = AtomicU64::new(0);
static POPULATED_CPU: AtomicU64 = AtomicU64::new(0);
static POPULATED_GPU: AtomicU64 = AtomicU64::new(0);
static POPULATED_OTHER: AtomicU64 = AtomicU64::new(0);
static POPULATE_FAILED: AtomicU64 = AtomicU64::new(0);

const ENOMEM: i32 = -12;
const EFAULT: i32 = -14;

pub(super) fn set_mode(mode: u32, sys2m: u32) -> bool {
    if mode > 2 {
        return false;
    }
    MANAGED_MODE.store(mode, Ordering::Relaxed);
    SYS_2M.store(u32::from(sys2m != 0), Ordering::Relaxed);
    true
}

pub(super) fn mode() -> u32 {
    MANAGED_MODE.load(Ordering::Relaxed)
}

/// `nv_rs_uvm_node_init`, after `uvm_r620_faults` was resolved to `faults_mode`: `uvm_managed=2` runs as 1 unless it is
/// 3 (`managed::managed_mode`); the reason comes back for the caller's klog line, and the load is counted.
pub(super) fn resolve_lazy(faults_mode: u32) -> Option<mm::LazyFallback> {
    let (m, why) = mm::managed_mode(mode(), faults_mode);
    MANAGED_MODE.store(m, Ordering::Relaxed);
    if why.is_some() {
        LAZY_MODE_FALLBACKS.fetch_add(1, Ordering::Relaxed);
    }
    why
}

/// A lazy mmap ran as mode 1 because a GPU of the process did not service faults: counted; the count comes back.
pub(super) fn count_eager_fallback() -> u64 {
    LAZY_EAGER_FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1
}

/// Stage S4b's counters, for the klog: loads that ran as 1, lazy mmaps, mmaps that ran as mode 1, lazy ranges filled
/// for a tree that does not service faults, blocks populated by CPU faults, by GPU faults and otherwise, populations
/// that failed.
pub(crate) fn s4b_counters() -> [u64; 8] {
    [
        LAZY_MODE_FALLBACKS.load(Ordering::Relaxed),
        LAZY_RANGES.load(Ordering::Relaxed),
        LAZY_EAGER_FALLBACKS.load(Ordering::Relaxed),
        LAZY_TREE_FILLS.load(Ordering::Relaxed),
        POPULATED_CPU.load(Ordering::Relaxed),
        POPULATED_GPU.load(Ordering::Relaxed),
        POPULATED_OTHER.load(Ordering::Relaxed),
        POPULATE_FAILED.load(Ordering::Relaxed),
    ]
}

/// `flags` of a [`BlockBacking`].
const BLOCK_POPULATED: u32 = 1 << 0;
/// `chunk` is one order-9 chunk; otherwise a page array.
const BLOCK_CHUNK_2M: u32 = 1 << 1;
/// A GPU may still translate to the backing (its invalidate failed): it is never freed.
const BLOCK_LEAKED: u32 = 1 << 2;

/// One VA block of a tracked range: stock's `uvm_va_block_t` reduced to what S1 needs (80 bytes). Allocated zeroed
/// (kvzalloc) in one array per range; fields are written one at a time, never copied by value. `live` and `live_mask`
/// are written only by a holder of `managed_sem` for writing. `flags` and `chunk` are atomics: an eager range writes
/// them under `managed_sem` for writing only, but a lazy range's block (stage S4b) gets its backing under `managed_sem`
/// for reading and the block's mutex ([`BlockGuard`]), while other readers of the range table look at them; a
/// population stores `chunk` first and publishes `flags` with Release ([`BlockBacking::publish`]), a reader loads
/// `flags` with Acquire first ([`BlockBacking::flags`]). DMA addresses are not kept here: the DMA table of
/// `uvm_node.c` holds one mapping per chunk and GPU and survives no GPU unbind, so it is asked each time (one lookup
/// per order-9 block and tree).
#[repr(C)]
pub(super) struct BlockBacking {
    flags: AtomicU32,
    /// Pages of the block still mapped by a VMA.
    live: u32,
    /// `BLOCK_CHUNK_2M`: the kernel address of the order-9 chunk; otherwise a page array.
    chunk: AtomicPtr<c_void>,
    /// The live pages, window-relative.
    live_mask: PageMask,
}

impl BlockBacking {
    /// The flags, before the chunk is read (Acquire: a published population's chunk and page array are seen).
    fn flags(&self) -> u32 {
        self.flags.load(Ordering::Acquire)
    }

    /// The chunk or page array; read after [`Self::flags`].
    fn chunk(&self) -> *mut c_void {
        self.chunk.load(Ordering::Relaxed)
    }

    fn populated(&self) -> bool {
        self.flags() & BLOCK_POPULATED != 0
    }

    /// The backing `chunk` with `flags`: the chunk (and the page array behind it, written before) first, then the flags
    /// with Release. The caller holds `managed_sem` for writing, or for reading and the block's mutex.
    fn publish(&self, chunk: *mut c_void, flags: u32) {
        self.chunk.store(chunk, Ordering::Relaxed);
        self.flags.store(flags, Ordering::Release);
    }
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

/// The blocks of `range`, for a holder of `managed_sem` for writing (the only writers of a block's live pages).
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

/// Whether a new managed mmap of `owner` takes this path: `uvm_managed` 1 or 2, no GV100 replayable fault ring (its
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

/// The GPUs of `owner`'s active page trees, at most `out.len()`; how many there are (may exceed `out.len()`). Read
/// under the page-tree lock and handed out without it: the readiness of each (stage S4b) is asked under locks that
/// come before `managed_sem` (the fault service mutex, the UVM channel's producer).
pub(super) fn owner_gpus(owner: usize, out: &mut [u32]) -> usize {
    let mut g = PtGuard::lock();
    let mut n = 0usize;
    for t in trees(&mut g).iter().filter(|t| t.active && t.owner == owner) {
        if let Some(slot) = out.get_mut(n) {
            *slot = t.gpu_id;
        }
        n += 1;
    }
    n
}

pub(super) fn take_tracked(base: u64) -> bool {
    LAST_TRACKED_BASE.swap(u64::MAX, Ordering::Relaxed) == base
}

/// Frees what a block holds (the caller decided it may: no live page, invalidate Done; it holds `managed_sem` for
/// writing).
fn free_block(b: &BlockBacking) {
    let flags = b.flags();
    if flags & BLOCK_POPULATED == 0 || flags & BLOCK_LEAKED != 0 {
        return;
    }
    let chunk = b.chunk();
    if flags & BLOCK_CHUNK_2M != 0 {
        unsafe { nv_rs_uvm_chunk_free(chunk) };
    } else if !chunk.is_null() {
        for page in 0..PAGES_PER_BLOCK {
            let kva = array_kva(chunk, page);
            if !kva.is_null() {
                unsafe { nv_rs_uvm_chunk_free(kva) };
            }
        }
        unsafe { nv_rs_uvm_kvfree(chunk) };
    }
    b.publish(ptr::null_mut(), 0);
}

/// The backing of block `b` (`block`'s pages, all zeroed): an order-9 chunk for a full window, else order-0 pages. The
/// eager path's population at mmap (`managed_sem` for writing).
fn populate_block(b: &BlockBacking, block: &Block) -> bool {
    if block.is_full_window() {
        let kva = unsafe { nv_rs_uvm_chunk_alloc(9) };
        if !kva.is_null() {
            b.publish(kva, BLOCK_POPULATED | BLOCK_CHUNK_2M);
            CHUNKS_ORDER9.fetch_add(1, Ordering::Relaxed);
            return true;
        }
    }
    let array = unsafe { nv_rs_uvm_kvzalloc(PAGE_ARRAY_BYTES) };
    if array.is_null() {
        return false;
    }
    b.publish(array, BLOCK_POPULATED);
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

/// Stage S4b: the first backing of a lazy block, as `block_populate_pages_cpu` gives it (uvm_va_block.c:1819-1940):
/// zeroed chunks (`p.zero`: the pages are resident nowhere yet, :1911-1915; `nv_rs_uvm_chunk_alloc_flags` always zeroes)
/// charged to the process's memory cgroup when `p.account` (:1883-1884). One order-9 chunk when the block is a whole
/// window with every page live (`managed::lazy_chunk_order`), else, or when that allocation fails
/// (`block_alloc_cpu_chunk` falls back to smaller sizes, :1518-1560), order-0 pages for the live pages only. All or
/// nothing: a failed allocation frees what this call allocated and leaves the block without backing (stock answers
/// NV_ERR_NO_MEMORY). Published only once complete ([`BlockBacking::publish`]). The caller holds `managed_sem` and the
/// block's mutex (or `managed_sem` for writing), never the page-tree lock.
fn populate_lazily(b: &BlockBacking, block: &Block, p: mm::Populate) -> bool {
    if b.populated() {
        return true;
    }
    if mm::lazy_chunk_order(block, &b.live_mask) == 9 {
        let kva = unsafe { nv_rs_uvm_chunk_alloc_flags(9, p.account) };
        if !kva.is_null() {
            b.publish(kva, BLOCK_POPULATED | BLOCK_CHUNK_2M);
            CHUNKS_ORDER9.fetch_add(1, Ordering::Relaxed);
            return true;
        }
    }
    let array = unsafe { nv_rs_uvm_kvzalloc(PAGE_ARRAY_BYTES) };
    if array.is_null() {
        return false;
    }
    let mut pages = 0u64;
    for page in 0..PAGES_PER_BLOCK {
        if !b.live_mask.test(page) {
            continue;
        }
        let kva = unsafe { nv_rs_uvm_chunk_alloc_flags(0, p.account) };
        if kva.is_null() {
            // nothing published: free this call's pages and the array
            for q in 0..page {
                let k = array_kva(array, q);
                if !k.is_null() {
                    unsafe { nv_rs_uvm_chunk_free(k) };
                }
            }
            unsafe { nv_rs_uvm_kvfree(array) };
            return false;
        }
        array_set_kva(array, page, kva);
        pages += 1;
    }
    CHUNKS_ORDER0.fetch_add(pages, Ordering::Relaxed);
    b.publish(array, BLOCK_POPULATED);
    true
}

/// [`populate_lazily`] with the counters: `need` says who populated (CPU fault, GPU fault, or another request).
fn populate_counted(b: &BlockBacking, block: &Block, p: mm::Populate, need: mm::Need) -> bool {
    if !populate_lazily(b, block, p) {
        POPULATE_FAILED.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    match need {
        mm::Need::CpuFault => POPULATED_CPU.fetch_add(1, Ordering::Relaxed),
        mm::Need::GpuFault => POPULATED_GPU.fetch_add(1, Ordering::Relaxed),
        _ => POPULATED_OTHER.fetch_add(1, Ordering::Relaxed),
    };
    true
}

/// The DMA address of window page `page` of `b` on the GPU of `dev` / `gpu_id`: the chunk's mapping for that GPU, made
/// on first use (`nv_rs_uvm_chunk_dma_map`). `None`: no page there, or the mapping failed.
fn block_dma(b: &BlockBacking, dev: *mut c_void, gpu_id: u32, page: usize) -> Option<u64> {
    let mut dma = 0u64;
    let (flags, chunk) = (b.flags(), b.chunk());
    if flags & BLOCK_CHUNK_2M != 0 {
        if unsafe { nv_rs_uvm_chunk_dma_map(dev, gpu_id, chunk, PAGE_2M, &mut dma) } != 0 {
            return None;
        }
        return Some(dma + page as u64 * PAGE_4K);
    }
    if chunk.is_null() {
        return None;
    }
    let kva = array_kva(chunk, page);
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
    let chunk2m = b.flags() & BLOCK_CHUNK_2M != 0;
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
            if b.live == 0 || !b.populated() {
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
        if b.live == 0 || !b.populated() || tree.slot(block.window()) != mm::SlotState::Empty {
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
        // a block without backing has no translation in any tree (stage S4b: PTEs are written only for populated
        // blocks); an eager range's live blocks all have backing
        if !b.populated() {
            continue;
        }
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
/// invalidated, and freed as the invalidate allows. `lazy` (stage S4b, `managed::lazy_choice`): only the block table,
/// every page live and no block backed, nothing mapped and nothing invalidated (stock's `uvm_va_range_create_mmap`,
/// uvm_va_range.c:237-270, allocates only the table, :226-230); its blocks get their backing on first use. The caller
/// holds `managed_sem` for writing (`w`).
pub(super) fn map_range(w: &mut ManagedWrite, owner: usize, base: u64, length: u64, lazy: bool) -> NvStatus {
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
    if lazy {
        range.lazy = true;
        for (i, b) in blocks_mut(range).iter_mut().enumerate() {
            if let Some(block) = geo.block(i) {
                b.live_mask = block.window_mask();
                b.live = block.num_pages() as u32;
            }
        }
        range.active = true;
        LAZY_RANGES.fetch_add(1, Ordering::Relaxed);
        LAST_TRACKED_BASE.store(base, Ordering::Relaxed);
        return status::OK;
    }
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
    let kept = blocks_of(range).iter().any(|b| b.flags() & (BLOCK_POPULATED | BLOCK_LEAKED) == BLOCK_POPULATED);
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
                        mm::BackingFate::Leak => {
                            b.flags.fetch_or(BLOCK_LEAKED, Ordering::Release);
                        }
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
/// window index and the block. The block may have no backing yet (a lazy range's, stage S4b): the caller asks
/// `managed::steps` what to do about it.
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
        if b.live_mask.test(page) {
            return Some((ri, i, page, block));
        }
    }
    None
}

/// `.fault` / `.page_mkwrite` of a tracked VMA: every page of the faulting block inside the VMA is CPU-mapped (a
/// documented superset of stock, which maps the pages it services plus prefetch hints, uvm_va_block.c:11551-11600).
/// A lazy block (stage S4b) without backing gets it first, zeroed and charged to the process
/// (`managed::steps(CpuFault)`, [`populate_lazily`]); no GPU tree is mapped. `mkwrite`: the faulting page is mapped
/// read-only (a write after mprotect) and is re-inserted writable. 0, -ENOMEM (no backing could be had, or an insert
/// failed: VM_FAULT_OOM) or -EFAULT (SIGBUS: no live managed page there). Takes `managed_sem` for reading and the
/// block's mutex (stage S4a: with `uvm_r620_faults=3` the caller holds nothing else but `mmap_lock`; otherwise
/// `nv_rs_uvm_lock` too).
pub(super) fn cpu_fault(owner: usize, vma: *mut c_void, addr: u64, mkwrite: bool) -> i32 {
    let page_va = addr & !(PAGE_4K - 1);
    let r = ManagedRead::lock();
    let table = ranges(&r);
    let Some((ri, i, _page, block)) = find_live(table, owner, page_va) else {
        return EFAULT;
    };
    let Some(range) = table.as_slice().get(ri) else {
        return EFAULT;
    };
    let Some(b) = blocks_of(range).get(i) else {
        return EFAULT;
    };
    let _block = BlockGuard::lock(owner, block.window());
    let Some(steps) = mm::steps(mm::Need::CpuFault, range.lazy, b.populated(), true) else {
        return EFAULT;
    };
    if let Some(p) = steps.populate {
        if !populate_counted(b, &block, p, mm::Need::CpuFault) {
            return ENOMEM;
        }
    }
    let region = BlockRegion::new(block.window_page(0), block.window_page(0) + block.num_pages());
    let (flags, chunk) = (b.flags(), b.chunk());
    let array = flags & BLOCK_CHUNK_2M == 0;
    let rc = unsafe {
        nv_rs_uvm_insert_pages(
            vma,
            block.window(),
            chunk,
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
/// A page without backing (a lazy block not populated yet, stage S4b) is resident nowhere: `None`, as stock's
/// `query_residency_va_block_page` counts only resident pages (uvm_va_range.c:941-985).
pub(super) fn page_node(table: &KernelVec<ManagedRange>, owner: usize, address: u64) -> Option<i32> {
    let (ri, i, page, _) = find_live(table, owner, address & !(PAGE_4K - 1))?;
    let b = blocks_of(table.as_slice().get(ri)?).get(i)?;
    let flags = b.flags();
    if flags & BLOCK_POPULATED == 0 {
        return None;
    }
    let chunk = b.chunk();
    let kva = if flags & BLOCK_CHUNK_2M != 0 {
        chunk.cast::<u8>().wrapping_add(page * PAGE_4K as usize).cast::<c_void>()
    } else if chunk.is_null() {
        ptr::null_mut()
    } else {
        array_kva(chunk, page)
    };
    (!kva.is_null()).then(|| unsafe { nv_rs_uvm_page_nid(kva) })
}

/// H4: a GPU page tree (at index `ti`) created for `owner` after its tracked mmaps gets every live block, before the
/// page directory is set (so no invalidate: the GPU has never walked it). Stock maps managed blocks into a new GPU VA
/// space through its fault path and policies (uvm_va_range_add_gpu_va_space); with eager mapping the block must be
/// mapped before any GPU access. Stage S4b: a lazy range is left to the new tree's GPU's faults when that GPU services
/// them (`ready`, `managed::tree_ready`); otherwise every live block gets its backing now (zeroed, charged to the
/// process) and is mapped, as mode 1 would have it (`managed::steps(NewTree)`, counted). On failure the caller
/// destroys the tree. The caller holds `managed_sem` for writing (no block mutex is needed: nothing else runs).
pub(super) fn map_into_new_tree(w: &mut ManagedWrite, owner: usize, ti: usize, ready: bool) -> NvStatus {
    for range in ranges_mut(w).iter() {
        if !range.active || !range.tracked || range.owner != owner {
            continue;
        }
        if range.lazy {
            if ready {
                continue;
            }
            let Some(geo) = geometry(range) else {
                return status::INVALID_ARGUMENT;
            };
            for (i, b) in blocks_of(range).iter().enumerate() {
                let Some(block) = geo.block(i) else {
                    continue;
                };
                if b.live == 0 {
                    continue;
                }
                let need = mm::Need::NewTree { ready };
                let Some(steps) = mm::steps(need, true, b.populated(), false) else {
                    continue;
                };
                if let Some(p) = steps.populate {
                    if !populate_counted(b, &block, p, need) {
                        return status::NO_MEMORY;
                    }
                }
            }
            LAZY_TREE_FILLS.fetch_add(1, Ordering::Relaxed);
        }
        if let Err(st) = map_range_into(range, ti) {
            return st;
        }
    }
    status::OK
}

/// Whether `owner` has a lazy range (stage S4b), for the note of a tree created for a GPU that does not service faults.
pub(super) fn has_lazy(w: &ManagedWrite, owner: usize) -> bool {
    ranges(w).iter().any(|r| r.active && r.tracked && r.lazy && r.owner == owner)
}

/// `managed_prefetch_gpu` (UVM_MIGRATE to a GPU, `need` `MigrateToGpu`) and `managed_map_accessed_by`
/// (SET_ACCESSED_BY, `AccessedBy`) over the tracked range `range` within `[base, base + length)` in the tree `token`.
/// An eager range's every block is mapped from mmap to close in every owner tree, so this only remaps a block whose
/// translation is missing (a tree that lost it, a test revoke). A lazy range (stage S4b): a migrate gives a block
/// without backing its backing and maps it (charged to the process); SET_ACCESSED_BY maps populated blocks only
/// (`managed::steps`). Each block under its mutex, the population outside the page-tree lock. Returns whether anything
/// was written; `NV_ERR_NO_MEMORY` when a block could not be populated (stock's make_resident fails the same way). The
/// caller holds `managed_sem` for reading.
pub(super) fn prefetch(
    range: &ManagedRange,
    token: u64,
    base: u64,
    length: u64,
    need: mm::Need,
) -> Result<bool, NvStatus> {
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
        let populated = b.populated();
        let complete = populated && {
            let mut g = PtGuard::lock();
            let Some(tree) = find_tree_mut(&mut g, token) else {
                return Err(status::INVALID_STATE);
            };
            block_complete(b, tree, &block)
        };
        let Some(steps) = mm::steps(need, range.lazy, populated, complete) else {
            continue;
        };
        if let Some(p) = steps.populate {
            if !populate_counted(b, &block, p, need) {
                return Err(status::NO_MEMORY);
            }
        }
        if !steps.map {
            continue;
        }
        map_block_merging(b, token, &block)?;
        changed = true;
    }
    Ok(changed)
}

/// `managed_populate_cpu` (UVM_MIGRATE to the CPU, stage S4b) over the lazy range `range` within `[base, base +
/// length)`: each live block without backing gets it (zeroed, charged to the process), as stock's make_resident
/// populates the CPU's pages (`block_populate_pages`, uvm_va_block.c:4835); nothing is copied, mapped or revoked
/// (`managed::steps(MigrateToCpu)`). Whole blocks (stock populates the migrated region of each). `NV_ERR_NO_MEMORY`
/// when a block could not be populated. The caller holds `managed_sem` for reading.
pub(super) fn populate_cpu(range: &ManagedRange, base: u64, length: u64) -> Result<(), NvStatus> {
    if !range.lazy {
        return Ok(());
    }
    let Some(geo) = geometry(range) else {
        return Ok(());
    };
    let end = base.saturating_add(length);
    for (i, b) in blocks_of(range).iter().enumerate() {
        let Some(block) = geo.block(i) else {
            continue;
        };
        if block.end < base || block.start >= end || b.live == 0 {
            continue;
        }
        let _block = BlockGuard::lock(range.owner, block.window());
        let Some(steps) = mm::steps(mm::Need::MigrateToCpu, true, b.populated(), true) else {
            continue;
        };
        if let Some(p) = steps.populate {
            if !populate_counted(b, &block, p, mm::Need::MigrateToCpu) {
                return Err(status::NO_MEMORY);
            }
        }
    }
    Ok(())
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
///
/// Stage S4b: a lazy block without backing gets it here first (`managed::steps(GpuFault)`): zeroed, outside the
/// page-tree lock, charged to no memory cgroup (the servicer has no process mm; [`mm::Populate`]), then mapped in the
/// faulting tree only (a 2 MiB SYS PTE when the block is whole and its chunk order 9). A population that fails is
/// [`Serviced::NotManaged`] (cancelled, or the channel killed), as stock cancels a batch whose service ran out of
/// memory (`cancel_fault_batch` with the OOM reason, uvm_gpu_replayable_faults.c:3038-3048).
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
    let Some(range) = table.as_slice().get(ri) else {
        return Serviced::NotManaged;
    };
    let Some(b) = blocks_of(range).get(i) else {
        return Serviced::NotManaged;
    };
    let _block = BlockGuard::lock(owner, block.window());
    let populated = b.populated();
    let complete = {
        let mut g = PtGuard::lock();
        // checked again under the page-tree lock: detached (or re-rooted) since the lookup, the VA space is going
        let Some(tree) = find_tree_mut(&mut g, token) else {
            return Serviced::Gone;
        };
        if tree.detached || tree.root_phys != pdb {
            return Serviced::Gone;
        }
        populated && block_complete(b, tree, &block)
    };
    let Some(steps) = mm::steps(mm::Need::GpuFault, range.lazy, populated, complete) else {
        return Serviced::NotManaged;
    };
    if let Some(p) = steps.populate {
        if !populate_counted(b, &block, p, mm::Need::GpuFault) {
            return Serviced::NotManaged;
        }
    }
    if !steps.map {
        return Serviced::Mapped;
    }
    {
        let mut g = PtGuard::lock();
        let Some(tree) = find_tree_mut(&mut g, token) else {
            return Serviced::Gone;
        };
        if tree.detached || tree.root_phys != pdb {
            return Serviced::Gone;
        }
        match map_block(b, tree, &block, true) {
            Ok(MapResult::NeedsMerge) => {
                if map_block(b, tree, &block, false).is_err() {
                    return Serviced::NotManaged;
                }
            }
            Ok(_) => {}
            Err(_) => return Serviced::NotManaged,
        }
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
            // a block without backing (a lazy block never touched, stage S4b) has no translation to revoke
            if block.end < base || block.start >= end || b.live == 0 || !b.populated() {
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
