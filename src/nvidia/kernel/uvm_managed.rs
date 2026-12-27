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
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize};
use nv_rs_core::uvm::managed::{
    self as mm, Block, BlockRegion, FlushOutcome, MapResult, PageMask, RangeGeometry,
    PAGES_PER_BLOCK,
};
use nv_rs_core::uvm::va_space::{ManagedPolicy, ProcessorId};

unsafe extern "C" {
    fn nv_rs_uvm_chunk_alloc(order: u32) -> *mut c_void;
    /// `nv_rs_uvm_chunk_alloc` with `__GFP_ACCOUNT` only when `account` (stage S4b: a GPU fault's population runs in
    /// the servicer, without the process's mm).
    fn nv_rs_uvm_chunk_alloc_flags(order: u32, account: bool) -> *mut c_void;
    /// Stage S5: chunk allocation with explicit zero control (skipping redundant zeroing on whole-block VRAM->CPU CE
    /// copies).
    fn nv_rs_uvm_chunk_alloc_ex(order: u32, account: bool, zero: bool) -> *mut c_void;
    /// Stage S5: zero `[first, first + count)` pages of an existing CPU chunk (order-9 or page array).
    fn nv_rs_uvm_chunk_zero_pages(chunk: *mut c_void, array: bool, first: u32, count: u32);
    fn nv_rs_uvm_chunk_free(kva: *mut c_void);
    fn nv_rs_uvm_chunk_dma_map(
        dev: *mut c_void,
        gpu_id: u32,
        kva: *mut c_void,
        size: u64,
        dma_out: *mut u64,
    ) -> i32;
    fn nv_rs_uvm_insert_pages(
        vma: *mut c_void,
        window_va: u64,
        chunk: *mut c_void,
        array: bool,
        first: u32,
        count: u32,
        upgrade_va: u64,
    ) -> i32;
    /// Stage S5 (`MAKE_RESIDENT_AND_MAP`, `uvm_migrate.c:268`): insert pages across VMAs of `current->mm` whose
    /// `vm_file->f_mapping == mapping` while `mmap_read_lock(current->mm)` is held.
    fn nv_rs_uvm_insert_pages_mm(
        mapping: *mut c_void,
        window_va: u64,
        chunk: *mut c_void,
        array: bool,
        first: u32,
        count: u32,
    ) -> i32;
    /// Stage S5 (`PlanStep::UnmapCpu`, `uvm_va_block.c:5878`): `unmap_mapping_range(mapping, offset, len, 1)`.
    fn nv_rs_uvm_unmap_cpu_range(mapping: *mut c_void, offset: u64, len: u64);
    /// Stage S5: `uvm_r620_vram_cap_mb` module parameter (default 4096 MiB; 0 disables VRAM grants).
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_uvm_r620_vram_cap_mb() -> u32;
    /// Stage S5 refill work arming/kicking/disarming (caller holds `VramPoolGuard`).
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_uvm_r620_vram_refill_arm_locked();
    fn nv_rs_uvm_r620_vram_refill_kick_locked();
    fn nv_rs_uvm_r620_vram_refill_kick_deferred_locked();
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_uvm_r620_vram_refill_disarm_locked();
    /// Monotonic clock in nanoseconds (`clock_adapter.c`), for stage S6 thrashing lapse/epoch/pin windows.
    fn nv_rs_clock_monotonic_ns() -> u64;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_node_lock();
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_node_unlock();
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_node_unlock_to_waiters();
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
static CHUNKS_ORDER4: AtomicU64 = AtomicU64::new(0);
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
/// Stage S5 (`uvm_managed=3`) counters: RM VRAM grants pushed into `UvmPmmPool`, pool-empty sysmem remote fallbacks,
/// blocks migrated to VRAM via CE, blocks migrated from VRAM to CPU via CE, 2 MiB VID PTEs written, 4 KiB VID PTE
/// blocks written, VRAM chunks quarantined, and failed RM VRAM grants in the refill worker.
static S5_POOL_GRANTS: AtomicU64 = AtomicU64::new(0);
static S5_POOL_EMPTY_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static S5_GPU_MIGRATIONS: AtomicU64 = AtomicU64::new(0);
static S5_CPU_MIGRATIONS: AtomicU64 = AtomicU64::new(0);
static S5_VID_MAPS_2M: AtomicU64 = AtomicU64::new(0);
static S5_VID_MAPS_4K: AtomicU64 = AtomicU64::new(0);
static S5_QUARANTINED: AtomicU64 = AtomicU64::new(0);
static S5_REFILL_FAILED: AtomicU64 = AtomicU64::new(0);
/// Stage S6 (`uvm_managed=4`) counters: cold VRAM victims evicted to CPU, evicted chunks directly reused by a
/// faulting/migrating block, candidate skips (contended trylock / stale / transient retry), thrashing detections,
/// and GPU faults routed to remote SYS mappings by thrashing mitigation.
static S6_EVICTIONS: AtomicU64 = AtomicU64::new(0);
static S6_EVICT_REUSES: AtomicU64 = AtomicU64::new(0);
static S6_EVICT_SKIPPED: AtomicU64 = AtomicU64::new(0);
static S6_THRASH_DETECTED: AtomicU64 = AtomicU64::new(0);
static S6_THRASH_REMOTE_MAPS: AtomicU64 = AtomicU64::new(0);
/// Last cumulative Stage S6 counter snapshot logged at `pr_info` on UVM file release.
static S6_LAST_LOGGED: [AtomicU64; 5] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

pub(super) const ENOMEM: i32 = -12;
const EFAULT: i32 = -14;

pub(super) fn set_mode(mode: u32, sys2m: u32) -> bool {
    if !mm::managed_mode_valid(mode) {
        return false;
    }
    MANAGED_MODE.store(mode, Ordering::Relaxed);
    SYS_2M.store(u32::from(sys2m != 0), Ordering::Relaxed);
    true
}

pub(super) fn mode() -> u32 {
    MANAGED_MODE.load(Ordering::Relaxed)
}

/// `nv_rs_uvm_node_init`, after `uvm_r620_faults` was resolved to `faults_mode`: `uvm_managed=2` or `3` runs as 1
/// unless `faults_mode == 3` (`managed::managed_mode`); the reason comes back for the caller's klog line, and the load
/// is counted.
pub(super) fn resolve_lazy(faults_mode: u32) -> Option<mm::LazyFallback> {
    let (m, why) = mm::managed_mode(mode(), faults_mode);
    MANAGED_MODE.store(m, Ordering::Relaxed);
    if why.is_some() {
        LAZY_MODE_FALLBACKS.fetch_add(1, Ordering::Relaxed);
    }
    why
}

/// Stage S5/S6: resolves `uvm_managed=3|4` against `uvm_r620_vram_cap_mb` (`managed::resolve_s5_mode`): when
/// `cap_mb < 2` (0 chunks allowed), downgrades `uvm_managed=3|4` fail-safe to mode 2 (lazy sysmem) and returns
/// `PoolUnavailable`.
#[cfg(not(nv_rs_edu_guest))]
pub(super) fn resolve_vram_cap(faults_mode: u32, cap_mb: u32) -> Option<mm::VramModeFallback> {
    let cur = mode();
    if !mm::is_vram_mode(cur) {
        return None;
    }
    let readiness = mm::S5Readiness {
        faults_mode,
        fault_buffers_ready: true,
        uvm_ch_ready: true,
        pool_ready: cap_mb >= mm::VRAM_CHUNK_MB,
    };
    let (eff, why) = mm::resolve_s5_mode(cur, readiness)?;
    MANAGED_MODE.store(eff, Ordering::Relaxed);
    why
}

/// Stage S5 counters, for klog notes.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn s5_counters() -> [u64; 8] {
    [
        S5_POOL_GRANTS.load(Ordering::Relaxed),
        S5_POOL_EMPTY_FALLBACKS.load(Ordering::Relaxed),
        S5_GPU_MIGRATIONS.load(Ordering::Relaxed),
        S5_CPU_MIGRATIONS.load(Ordering::Relaxed),
        S5_VID_MAPS_2M.load(Ordering::Relaxed),
        S5_VID_MAPS_4K.load(Ordering::Relaxed),
        S5_QUARANTINED.load(Ordering::Relaxed),
        S5_REFILL_FAILED.load(Ordering::Relaxed),
    ]
}

/// Stage S6 counters (`evictions`, `evict_reuses`, `evict_skipped`, `thrash_detected`, `thrash_remote_maps`).
pub(crate) fn s6_counters() -> [u64; 5] {
    [
        S6_EVICTIONS.load(Ordering::Relaxed),
        S6_EVICT_REUSES.load(Ordering::Relaxed),
        S6_EVICT_SKIPPED.load(Ordering::Relaxed),
        S6_THRASH_DETECTED.load(Ordering::Relaxed),
        S6_THRASH_REMOTE_MAPS.load(Ordering::Relaxed),
    ]
}

/// Monotonically advances `last` toward `current` via CAS and returns `true` iff at least one
/// counter increased since the previous observation.
fn s6_counters_advance(last: &[AtomicU64; 5], current: [u64; 5]) -> bool {
    let mut changed = false;
    let mut i = 0usize;
    while i < 5 {
        let val = current[i];
        let mut prev = last[i].load(Ordering::Relaxed);
        while val > prev {
            match last[i].compare_exchange_weak(prev, val, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => {
                    changed = true;
                    break;
                }
                Err(actual) => prev = actual,
            }
        }
        i += 1;
    }
    changed
}

/// Returns `true` iff any cumulative Stage S6 counter in `current` advanced since the last
/// logged release snapshot, updating the high-water mark so unchanged subsequent UVM closes do
/// not re-emit `pr_info`.
pub(crate) fn s6_take_changed(current: [u64; 5]) -> bool {
    s6_counters_advance(&S6_LAST_LOGGED, current)
}

#[cfg(test)]
pub(crate) fn test_bump_s6_thrash(delta: u64) {
    S6_THRASH_DETECTED.fetch_add(delta, Ordering::Relaxed);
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

/// One VA block of a tracked range: stock's `uvm_va_block_t` reduced to what S1 needs (96 bytes). Allocated zeroed
/// (kvzalloc) in one array per range; fields are written one at a time, never copied by value. `live` and `live_mask`
/// are written only by a holder of `managed_sem` for writing. `flags` and `chunk` are atomics: an eager range writes
/// them under `managed_sem` for writing only, but a lazy range's block (stage S4b) gets its backing under `managed_sem`
/// for reading and the block's mutex ([`BlockGuard`]), while other readers of the range table look at them; a
/// population stores `chunk` first and publishes `flags` with Release ([`BlockBacking::publish`]), a reader loads
/// `flags` with Acquire first ([`BlockBacking::flags`]). DMA addresses are not kept here: the DMA table of
/// `uvm_node.c` holds one mapping per chunk and GPU and survives no GPU unbind, so it is asked each time (one lookup
/// per order-9 block and tree).
/// Compact binary-tree encoding of all compound chunk orders `{8, 7, 6, 5, 4}` inside a 2 MiB
/// (512 x 4 KiB = 32 x 64 KiB) page array (O8b R13.1).
///
/// - `mask_64k`: bit `sub` (`0..32`) is set whenever the 64 KiB slot `[sub*16..sub*16+16)` is
///   covered by a compound chunk of order `4..=8` (enabling 64 KiB dual-PDE GPU mappings).
/// - `hi_mask`: 30 bits encoding internal binary-tree nodes for orders `8` (bits `0..2`),
///   `7` (bits `2..6`), `6` (bits `6..14`), and `5` (bits `14..30`). Fits inside the existing
///   4-byte alignment padding of [`BlockBacking`] (zero struct growth, `PAGE_ARRAY_BYTES` stays
///   4096 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ChunkOrderMap {
    mask_64k: u32,
    hi_mask: u32,
}

impl ChunkOrderMap {
    const EMPTY: Self = Self {
        mask_64k: 0,
        hi_mask: 0,
    };

    #[inline]
    const fn hi_bit(order: u32, sub: usize) -> u32 {
        let base = (1u32 << (9 - order)) - 2;
        let node = (sub >> (order - 4)) as u32;
        1u32 << (base + node)
    }

    /// Records an aligned compound chunk of `order` (`4..=8`) starting at 64 KiB slot `head_sub`.
    #[inline]
    fn record(&mut self, order: u32, head_sub: usize) {
        debug_assert!((4..=8).contains(&order));
        let n_slots = 1usize << (order - 4);
        debug_assert!(head_sub + n_slots <= 32 && (head_sub & (n_slots - 1)) == 0);
        let slots_mask = ((1u64 << n_slots) - 1) as u32;
        self.mask_64k |= slots_mask << head_sub;
        if order >= 5 {
            self.hi_mask |= Self::hi_bit(order, head_sub);
        }
    }

    /// Returns `(head_page, order)` for the chunk backing window-relative 4 KiB page `page` (`0..512`).
    #[inline]
    fn chunk_for_page(self, page: usize) -> (usize, u32) {
        let sub = page >> 4;
        if (self.mask_64k & (1u32 << sub)) == 0 {
            return (page, 0);
        }
        if self.hi_mask != 0 {
            if (self.hi_mask & Self::hi_bit(8, sub)) != 0 {
                return (page & !0xff, 8);
            }
            if (self.hi_mask & Self::hi_bit(7, sub)) != 0 {
                return (page & !0x7f, 7);
            }
            if (self.hi_mask & Self::hi_bit(6, sub)) != 0 {
                return (page & !0x3f, 6);
            }
            if (self.hi_mask & Self::hi_bit(5, sub)) != 0 {
                return (page & !0x1f, 5);
            }
        }
        (page & !0xf, 4)
    }
}

/// True iff every page in the aligned `order` (`4..=8`) chunk starting at 64 KiB slot `head_sub`
/// is set in `mask`.
#[inline]
fn chunk_mask_all_set(mask: &PageMask, head_sub: usize, order: u32) -> bool {
    let w = head_sub >> 2;
    match order {
        4 => ((mask.words[w] >> ((head_sub & 3) * 16)) & 0xffff) == 0xffff,
        5 => ((mask.words[w] >> ((head_sub & 3) * 16)) & 0xffff_ffff) == 0xffff_ffff,
        6 => mask.words[w] == u64::MAX,
        7 => (mask.words[w] & mask.words[w + 1]) == u64::MAX,
        8 => (mask.words[w] & mask.words[w + 1] & mask.words[w + 2] & mask.words[w + 3]) == u64::MAX,
        _ => false,
    }
}

/// True iff any page in the aligned `order` (`4..=8`) chunk starting at 64 KiB slot `head_sub`
/// is set in `mask`.
#[inline]
fn chunk_mask_any_set(mask: &PageMask, head_sub: usize, order: u32) -> bool {
    let w = head_sub >> 2;
    match order {
        4 => ((mask.words[w] >> ((head_sub & 3) * 16)) & 0xffff) != 0,
        5 => ((mask.words[w] >> ((head_sub & 3) * 16)) & 0xffff_ffff) != 0,
        6 => mask.words[w] != 0,
        7 => (mask.words[w] | mask.words[w + 1]) != 0,
        8 => (mask.words[w] | mask.words[w + 1] | mask.words[w + 2] | mask.words[w + 3]) != 0,
        _ => false,
    }
}

#[repr(C)]
pub(super) struct BlockBacking {
    flags: AtomicU32,
    /// Pages of the block still mapped by a VMA.
    live: u32,
    /// `BLOCK_CHUNK_2M`: the kernel address of the order-9 chunk; otherwise a page array.
    chunk: AtomicPtr<c_void>,
    /// Bit `sub` (`0..32`) is set when pages `[sub*16..sub*16+16)` in the page array are backed by
    /// a compound chunk of order `4..=8` (O8b full order ladder `{9..4,0}`). Published before `flags` Release.
    chunk_64k_mask: AtomicU32,
    /// Internal binary-tree bits for orders `8, 7, 6, 5` (see [`ChunkOrderMap`]). Fills the 4-byte
    /// alignment hole before `live_mask`. Published before `flags` Release.
    chunk_hi_mask: AtomicU32,
    /// The live pages, window-relative.
    live_mask: PageMask,
    /// See [`Self::gpu_pte_written`]. Not a bit of `flags`: every new backing overwrites those.
    gpu_pte_written: AtomicBool,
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

    /// Bitmask of 64 KiB-covered (`order 4..=8`) sub-chunks inside the page array; read after [`Self::flags`].
    fn chunk_64k_mask(&self) -> u32 {
        self.chunk_64k_mask.load(Ordering::Acquire)
    }

    /// Full `{8, 7, 6, 5, 4, 0}` chunk-order map inside the page array; read after [`Self::flags`].
    fn chunk_orders(&self) -> ChunkOrderMap {
        ChunkOrderMap {
            mask_64k: self.chunk_64k_mask.load(Ordering::Acquire),
            hi_mask: self.chunk_hi_mask.load(Ordering::Acquire),
        }
    }

    fn populated(&self) -> bool {
        self.flags() & BLOCK_POPULATED != 0
    }

    /// A GPU PTE of the block is about to be written. Every function that writes one calls this first.
    fn note_gpu_pte_write(&self) {
        self.gpu_pte_written.store(true, Ordering::Relaxed);
    }

    /// Whether a GPU PTE of the block was ever written, into any tree. Never cleared: the mapping bits and the page
    /// tables can both be empty while the invalidate that followed them is unconfirmed (session stop, detached tree),
    /// so only a block that never had a PTE needs none. Writers hold `managed_sem` for reading, the closes that ask
    /// hold it for writing.
    fn gpu_pte_written(&self) -> bool {
        self.gpu_pte_written.load(Ordering::Relaxed)
    }

    /// The backing `chunk` with `flags`: the chunk (and the page array behind it, written before) first, then the flags
    /// with Release. The caller holds `managed_sem` for writing, or for reading and the block's mutex.
    fn publish(&self, chunk: *mut c_void, flags: u32) {
        self.chunk_64k_mask.store(0, Ordering::Relaxed);
        self.chunk_hi_mask.store(0, Ordering::Relaxed);
        self.chunk.store(chunk, Ordering::Relaxed);
        self.flags.store(flags, Ordering::Release);
    }

    /// Publishes a page-array backing together with its `{8, 7, 6, 5, 4, 0}` compound chunk-order map.
    fn publish_array(&self, array: *mut c_void, orders: ChunkOrderMap, flags: u32) {
        self.chunk_64k_mask.store(orders.mask_64k, Ordering::Relaxed);
        self.chunk_hi_mask.store(orders.hi_mask, Ordering::Relaxed);
        self.chunk.store(array, Ordering::Relaxed);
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
    let len = u64::from(range.pages).checked_mul(PAGE_4K)?;
    let last = len.checked_sub(1).and_then(|d| range.base.checked_add(d))?;
    RangeGeometry::new(range.base, last)
}

/// Sentinel stored in `range.slots[i]` when an entire 2 MiB block has been closed via munmap
/// without ever needing to allocate a [`LazyBlock`].
const DEAD_SLOT_PTR: usize = 1;

/// Per-block lazy storage allocated on first touch for `lazy == true` ranges.
/// `backing` sits at offset 0 so non-S5 lazy ranges only allocate `size_of::<BlockBacking>()`.
#[repr(C)]
pub(super) struct LazyBlock {
    backing: BlockBacking,
    s5: S5Block,
}

const MAX_POLICY_EXTENTS: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
struct PolicyExtent {
    start: u64,
    end: u64,
    policy: ManagedPolicy,
}

/// Range-level policy mirror (`ManagedRange::policy`) so `SET_PREFERRED_LOCATION` / `READ_DUPLICATION` /
/// `SET_ACCESSED_BY` on unfaulted lazy ranges stay strictly O(1) without allocating per-block `LazyBlock` structs.
#[repr(C)]
pub(super) struct LazyRangePolicy {
    live_s5_count: u32,
    n_extents: u8,
    overflowed: bool,
    default_policy: ManagedPolicy,
    extents: [PolicyExtent; MAX_POLICY_EXTENTS],
}

impl LazyRangePolicy {
    fn policy_for(&self, block_start: u64, block_end_inclusive: u64) -> ManagedPolicy {
        let mut i = (self.n_extents as usize).min(MAX_POLICY_EXTENTS);
        while i > 0 {
            i -= 1;
            let ext = &self.extents[i];
            if ext.start <= block_end_inclusive && ext.end > block_start {
                return ext.policy;
            }
        }
        self.default_policy
    }

    fn apply_update(
        &mut self,
        range_base: u64,
        range_end: u64,
        base: u64,
        end: u64,
        policy: &ManagedPolicy,
    ) -> (u32, bool) {
        if base <= range_base && end >= range_end {
            self.default_policy = *policy;
            self.n_extents = 0;
            self.overflowed = false;
            return (self.live_s5_count, false);
        }
        if self.overflowed {
            return (self.live_s5_count, true);
        }
        let sub_start = if base > range_base { base } else { range_base };
        let sub_end = if end < range_end { end } else { range_end };
        let old_n = (self.n_extents as usize).min(MAX_POLICY_EXTENTS);
        let mut write = 0usize;
        for read in 0..old_n {
            let ext = self.extents[read];
            if ext.start >= sub_start && ext.end <= sub_end {
                continue;
            }
            self.extents[write] = ext;
            write += 1;
        }
        if write < MAX_POLICY_EXTENTS {
            self.extents[write] = PolicyExtent {
                start: sub_start,
                end: sub_end,
                policy: *policy,
            };
            self.n_extents = (write + 1) as u8;
            (self.live_s5_count, false)
        } else {
            self.n_extents = write as u8;
            self.overflowed = true;
            (self.live_s5_count, true)
        }
    }
}

unsafe fn init_lazy_range_policy(p: *mut LazyRangePolicy) {
    unsafe {
        ptr::write(
            ptr::addr_of_mut!((*p).default_policy),
            ManagedPolicy::default_policy(),
        );
    }
}

fn free_range_policy(range: &mut ManagedRange) {
    if !range.policy.is_null() {
        unsafe { nv_rs_uvm_kvfree(range.policy.cast()) };
        range.policy = ptr::null_mut();
    }
}

enum SlotView<'a> {
    Untouched,
    Dead,
    Live(&'a BlockBacking, Option<&'a S5Block>),
}

#[inline]
pub(super) fn is_s5(range: &ManagedRange) -> bool {
    range.s5_enabled || !range.s5.is_null()
}

#[inline]
fn slot_view(range: &ManagedRange, i: usize) -> SlotView<'_> {
    if !range.slots.is_null() {
        if i >= range.nblocks as usize {
            return SlotView::Dead;
        }
        let p = unsafe { (*range.slots.add(i)).load(Ordering::Acquire) };
        if p.is_null() {
            SlotView::Untouched
        } else if p as usize == DEAD_SLOT_PTR {
            SlotView::Dead
        } else {
            let backing = unsafe { &(*p.cast::<BlockBacking>()) };
            let s5 = if range.s5_enabled {
                Some(unsafe { &(*p).s5 })
            } else {
                None
            };
            SlotView::Live(backing, s5)
        }
    } else {
        match blocks_of(range).get(i) {
            Some(b) => {
                let s5 = if !range.s5.is_null() {
                    Some(unsafe { &*range.s5.add(i) })
                } else {
                    None
                };
                SlotView::Live(b, s5)
            }
            None => SlotView::Dead,
        }
    }
}

#[inline]
fn is_slot_dead(range: &ManagedRange, i: usize) -> bool {
    if !range.slots.is_null() {
        if i >= range.nblocks as usize {
            return true;
        }
        let p = unsafe { (*range.slots.add(i)).load(Ordering::Acquire) };
        p as usize == DEAD_SLOT_PTR
    } else {
        i >= range.nblocks as usize || range.blocks.is_null()
    }
}

/// Returns `(backing, optional_s5)` for a slot that is already materialized as `Live`.
/// Caller must hold `BlockGuard` for this block (under `ManagedRead`) or hold `ManagedWrite`.
#[inline]
fn slot_live_mut<'a>(
    range: &'a ManagedRange,
    i: usize,
) -> Option<(&'a mut BlockBacking, Option<&'a mut S5Block>)> {
    if !range.slots.is_null() {
        if i >= range.nblocks as usize {
            return None;
        }
        let p = unsafe { (*range.slots.add(i)).load(Ordering::Acquire) };
        if p as usize <= DEAD_SLOT_PTR {
            return None;
        }
        let backing = unsafe { &mut (*p.cast::<BlockBacking>()) };
        let s5 = if range.s5_enabled {
            Some(unsafe { &mut (*p).s5 })
        } else {
            None
        };
        Some((backing, s5))
    } else {
        if range.blocks.is_null() || i >= range.nblocks as usize {
            return None;
        }
        let backing = unsafe { &mut *range.blocks.add(i) };
        let s5 = if !range.s5.is_null() {
            Some(unsafe { &mut *range.s5.add(i) })
        } else {
            None
        };
        Some((backing, s5))
    }
}

/// Ensures slot `i` of `range` is materialized (`None` when slot is `Dead` or on allocation OOM).
/// Caller MUST hold `BlockGuard` for this block (under `ManagedRead`) or `ManagedWrite`.
#[inline(never)]
fn ensure_slot<'a>(
    range: &'a ManagedRange,
    i: usize,
    block: &Block,
) -> Option<(&'a BlockBacking, Option<&'a mut S5Block>)> {
    if range.slots.is_null() {
        let b = blocks_of(range).get(i)?;
        let s5 = if !range.s5.is_null() {
            Some(unsafe { &mut *range.s5.add(i) })
        } else {
            None
        };
        return Some((b, s5));
    }
    if i >= range.nblocks as usize {
        return None;
    }
    let slot = unsafe { &*range.slots.add(i) };
    let p = slot.load(Ordering::Acquire);
    if p as usize == DEAD_SLOT_PTR {
        return None;
    }
    if !p.is_null() {
        let backing = unsafe { &(*p.cast::<BlockBacking>()) };
        let s5 = if range.s5_enabled {
            Some(unsafe { &mut (*p).s5 })
        } else {
            None
        };
        return Some((backing, s5));
    }
    let bytes = if range.s5_enabled {
        mem::size_of::<LazyBlock>()
    } else {
        mem::size_of::<BlockBacking>()
    };
    let fresh = unsafe { nv_rs_uvm_kvzalloc(bytes) }.cast::<LazyBlock>();
    if fresh.is_null() {
        return None;
    }
    unsafe {
        let b = ptr::addr_of_mut!((*fresh).backing);
        ptr::write(ptr::addr_of_mut!((*b).live), block.num_pages() as u32);
        ptr::write(ptr::addr_of_mut!((*b).live_mask), block.window_mask());
        if range.s5_enabled {
            init_s5_block(
                ptr::addr_of_mut!((*fresh).s5),
                &ManagedPolicy::default_policy(),
            );
        }
    }
    if range.s5_enabled && !range.policy.is_null() {
        let _vp = super::VramPoolGuard::lock();
        unsafe {
            let lp = &mut *range.policy;
            let pol = lp.policy_for(block.start, block.end);
            ptr::write(ptr::addr_of_mut!((*fresh).s5.policy), pol);
            slot.store(fresh, Ordering::Release);
            lp.live_s5_count = lp.live_s5_count.saturating_add(1);
        }
    } else {
        slot.store(fresh, Ordering::Release);
    }
    let backing = unsafe { &(*fresh.cast::<BlockBacking>()) };
    let s5 = if range.s5_enabled {
        Some(unsafe { &mut (*fresh).s5 })
    } else {
        None
    };
    Some((backing, s5))
}

/// Ensures slot `i` of `range` is materialized and returns mutable references under `ManagedWrite`.
#[inline]
fn ensure_slot_mut<'a>(
    range: &'a mut ManagedRange,
    i: usize,
    block: &Block,
) -> Option<(&'a mut BlockBacking, Option<&'a mut S5Block>)> {
    let _ = ensure_slot(range, i, block)?;
    slot_live_mut(range, i)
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
    crate::ga10x::r620_gpu(gpu_id)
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

/// Frees every chunk stored in `array[..limit_page]` via `free_chunk` (calling `free_chunk`
/// exactly ONCE on each compound chunk head of order `4..=8` recorded in `orders`, stepping by
/// `1 << order`, and once per order-0 page).
fn free_page_array_chunks_with(
    array: *mut c_void,
    orders: ChunkOrderMap,
    limit_page: usize,
    mut free_chunk: impl FnMut(*mut c_void),
) {
    let mut page = 0usize;
    while page < limit_page {
        let (head_page, order) = orders.chunk_for_page(page);
        if order >= 4 {
            debug_assert_eq!(page, head_page);
            let head = array_kva(array, head_page);
            if !head.is_null() {
                free_chunk(head);
            }
            page = head_page + (1usize << order);
        } else {
            let kva = array_kva(array, page);
            if !kva.is_null() {
                free_chunk(kva);
            }
            page += 1;
        }
    }
}

/// Frees every chunk stored in `array[..limit_page]` (calling `nv_rs_uvm_chunk_free` once on each
/// compound chunk head of order `4..=8` recorded in `orders` and once per order-0 page) and frees `array`.
fn free_page_array(array: *mut c_void, orders: ChunkOrderMap, limit_page: usize) {
    free_page_array_chunks_with(array, orders, limit_page, |kva| unsafe {
        nv_rs_uvm_chunk_free(kva)
    });
    unsafe { nv_rs_uvm_kvfree(array) };
}

/// Greedy aligned `{8 -> 7 -> 6 -> 5 -> 4 -> 0}` compound chunk allocator operating on an already
/// zeroed 512-entry `array` (O8b R13.1). On any order-0 allocation failure, unwinds every previously
/// allocated chunk in `array[..page]` via `free_chunk` and returns `None` (zero leaks/double-frees).
fn alloc_cpu_page_array_with(
    array: *mut c_void,
    live_mask: &PageMask,
    copy_pages: Option<&PageMask>,
    mut alloc_chunk: impl FnMut(u32, bool) -> *mut c_void,
    mut free_chunk: impl FnMut(*mut c_void),
) -> Option<(ChunkOrderMap, u64, u64)> {
    let mut orders = ChunkOrderMap::EMPTY;
    let mut mid_chunks = 0u64;
    let mut order0_pages = 0u64;
    let mut max_order = 8u32;
    let mut sub = 0usize;
    while sub < 32 {
        let base = sub * 16;
        let word = live_mask.words[base >> 6];
        let chunk_bits = ((word >> (base & 63)) & 0xffff) as u16;
        if chunk_bits == 0 {
            sub += 1;
            continue;
        }
        if chunk_bits == 0xffff && max_order >= 4 {
            let mut allocated_order = 0u32;
            let align_order = (4 + sub.trailing_zeros().min(4)).min(max_order);
            let mut order = align_order;
            while order >= 4 {
                if chunk_mask_all_set(live_mask, sub, order) {
                    let need_zero =
                        copy_pages.is_none_or(|cp| !chunk_mask_all_set(cp, sub, order));
                    let kva = alloc_chunk(order, need_zero);
                    if !kva.is_null() {
                        orders.record(order, sub);
                        let pages = 1usize << order;
                        for s in 0..pages {
                            let sub_kva = kva
                                .cast::<u8>()
                                .wrapping_add(s * PAGE_4K as usize)
                                .cast::<c_void>();
                            array_set_kva(array, base + s, sub_kva);
                        }
                        allocated_order = order;
                        mid_chunks += 1;
                        break;
                    }
                    // This order is exhausted in the buddy allocator right now; avoid repeating
                    // doomed compaction attempts for this order within the same 2 MiB block.
                    max_order = order - 1;
                }
                order -= 1;
            }
            if allocated_order >= 4 {
                sub += 1usize << (allocated_order - 4);
                continue;
            }
        }
        for s in 0..16usize {
            if (chunk_bits & (1u16 << s)) == 0 {
                continue;
            }
            let page = base + s;
            let need_zero = copy_pages.is_none_or(|cp| !cp.test(page));
            let kva = alloc_chunk(0, need_zero);
            if kva.is_null() {
                free_page_array_chunks_with(array, orders, page, &mut free_chunk);
                return None;
            }
            array_set_kva(array, page, kva);
            order0_pages += 1;
        }
        sub += 1;
    }
    Some((orders, mid_chunks, order0_pages))
}

/// Allocates a 512-entry page array for `live_mask` using the full compound order ladder
/// `{8 (1M) -> 7 (512K) -> 6 (256K) -> 5 (128K) -> 4 (64K) -> 0 (4K)}` (O8b R13.1, called after
/// `order-9` 2 MiB is unavailable or partial). Stores `head + s * 4096` into all `1 << order` slots
/// so `nv_rs_uvm_insert_pages`, `chunk_zero_pages`, and `page_nid` work unchanged, while `block_dma`,
/// `resolve_copy_dmas`, `free_block`, and 64 KiB dual-PDE GPU mappings treat each chunk as one
/// contiguous compound folio (1 DMA map, 1 CE copy descriptor, 1 `put_page` free per chunk).
#[inline(never)]
fn alloc_cpu_page_array(
    live_mask: &PageMask,
    copy_pages: Option<&PageMask>,
    account: bool,
) -> Option<(*mut c_void, ChunkOrderMap)> {
    let array = unsafe { nv_rs_uvm_kvzalloc(PAGE_ARRAY_BYTES) };
    if array.is_null() {
        return None;
    }
    let Some((orders, mid_chunks, order0_pages)) = alloc_cpu_page_array_with(
        array,
        live_mask,
        copy_pages,
        |order, need_zero| unsafe { nv_rs_uvm_chunk_alloc_ex(order, account, need_zero) },
        |kva| unsafe { nv_rs_uvm_chunk_free(kva) },
    ) else {
        unsafe { nv_rs_uvm_kvfree(array) };
        return None;
    };
    if mid_chunks > 0 {
        CHUNKS_ORDER4.fetch_add(mid_chunks, Ordering::Relaxed);
    }
    if order0_pages > 0 {
        CHUNKS_ORDER0.fetch_add(order0_pages, Ordering::Relaxed);
    }
    Some((array, orders))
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
        free_page_array(chunk, b.chunk_orders(), PAGES_PER_BLOCK);
    }
    b.publish(ptr::null_mut(), 0);
}

/// The backing of block `b` (`block`'s pages, all zeroed): order-9 for a full window, else
/// `{8 -> 7 -> 6 -> 5 -> 4 -> 0}` via [`alloc_cpu_page_array`]. The eager path's population at mmap
/// (`managed_sem` for writing).
fn populate_block(b: &BlockBacking, block: &Block) -> bool {
    if block.is_full_window() {
        let kva = unsafe { nv_rs_uvm_chunk_alloc(9) };
        if !kva.is_null() {
            b.publish(kva, BLOCK_POPULATED | BLOCK_CHUNK_2M);
            CHUNKS_ORDER9.fetch_add(1, Ordering::Relaxed);
            return true;
        }
    }
    let mask = block.window_mask();
    let Some((array, orders)) = alloc_cpu_page_array(&mask, None, true) else {
        return false;
    };
    b.publish_array(array, orders, BLOCK_POPULATED);
    true
}

/// Stage S4b: the first backing of a lazy block, as `block_populate_pages_cpu` gives it (uvm_va_block.c:1819-1940):
/// zeroed chunks (`p.zero`: the pages are resident nowhere yet, :1911-1915; `nv_rs_uvm_chunk_alloc_flags` always zeroes)
/// charged to the process's memory cgroup when `p.account` (:1883-1884). One order-9 chunk when the block is a whole
/// window with every page live (`managed::lazy_chunk_order`), else, or when that allocation fails
/// (`block_alloc_cpu_chunk` falls back through `{8, 7, 6, 5, 4, 0}`), compound chunks / order-0 pages for
/// the live pages only. All or nothing: a failed allocation frees what this call allocated and leaves the block without
/// backing (stock answers NV_ERR_NO_MEMORY). Published only once complete ([`BlockBacking::publish`]). The caller holds
/// `managed_sem` and the block's mutex (or `managed_sem` for writing), never the page-tree lock.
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
    let Some((array, orders)) = alloc_cpu_page_array(&b.live_mask, None, p.account) else {
        return false;
    };
    b.publish_array(array, orders, BLOCK_POPULATED);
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
    let (head_page, order) = b.chunk_orders().chunk_for_page(page);
    if order >= 4 {
        let head = array_kva(chunk, head_page);
        let size = PAGE_4K << order;
        if head.is_null()
            || unsafe { nv_rs_uvm_chunk_dma_map(dev, gpu_id, head, size, &mut dma) } != 0
        {
            return None;
        }
        return Some(dma + ((page - head_page) as u64) * PAGE_4K);
    }
    let kva = array_kva(chunk, page);
    if kva.is_null() || unsafe { nv_rs_uvm_chunk_dma_map(dev, gpu_id, kva, PAGE_4K, &mut dma) } != 0 {
        return None;
    }
    Some(dma)
}

/// The managed PTE: system memory, uncached (VOL=1: stock keeps sysmem uncached unless fully coherent,
/// uvm_va_block.c:131-156), RWA, pitch, as the eager path writes it. The tree brings it into the format of its GPU, and
/// for MMU version 3 that must not happen twice.
fn managed_pte(dma: u64) -> u64 {
    mmu_v2::make_pte_4k_kind(dma, false, Protection::ReadWriteAtomic, false, mmu_v2::PTE_KIND_PITCH)
}

/// Maps the live pages of block `b` (`block`) into `tree`: one 2 MiB PTE when `allow_2m`, `uvm_managed_sys2m=1`, the
/// block is a full window with an order-9 chunk and its DMA address is 2 MiB-aligned (uvm_va_block.c:7366-7405), else
/// 64 KiB dual-PDE big PTEs for `order 4..=8` chunks (O8b), else 4 KiB PTEs. `NeedsMerge` changes nothing
/// (`managed::map_window`). The caller holds the page-tree lock (`tree`).
fn map_block(
    b: &BlockBacking,
    tree: &mut SysmemPageTree,
    block: &Block,
    allow_2m: bool,
) -> Result<MapResult, NvStatus> {
    let chunk2m = b.flags() & BLOCK_CHUNK_2M != 0;
    let orders = if chunk2m {
        ChunkOrderMap::EMPTY
    } else {
        b.chunk_orders()
    };
    let mask_64k = orders.mask_64k;
    let (dev, gpu_id) = (tree.dev, tree.gpu_id);
    // every DMA mapping the PTEs need, made up front (1 call per compound chunk) so a failure is an error and not a PTE
    let mut first_dma = 0u64;
    if chunk2m {
        first_dma = block_dma(b, dev, gpu_id, 0).ok_or(status::NO_MEMORY)?;
    } else {
        let mut page = 0usize;
        while page < PAGES_PER_BLOCK {
            let (head_page, order) = orders.chunk_for_page(page);
            if order >= 4 {
                if chunk_mask_any_set(&b.live_mask, head_page >> 4, order) {
                    block_dma(b, dev, gpu_id, head_page).ok_or(status::NO_MEMORY)?;
                }
                page = head_page + (1usize << order);
            } else {
                if b.live_mask.test(page) {
                    block_dma(b, dev, gpu_id, page).ok_or(status::NO_MEMORY)?;
                }
                page += 1;
            }
        }
    }
    let last_head = core::cell::Cell::new((usize::MAX, 0u64));
    let cached_dma = |page: usize| -> Option<u64> {
        let (head_page, order) = orders.chunk_for_page(page);
        if order >= 4 {
            let (cached_h, cached_base) = last_head.get();
            let base_dma = if cached_h == head_page {
                cached_base
            } else {
                let dma = block_dma(b, dev, gpu_id, head_page)?;
                last_head.set((head_page, dma));
                dma
            };
            Some(base_dma + ((page - head_page) as u64) * PAGE_4K)
        } else {
            block_dma(b, dev, gpu_id, page)
        }
    };
    let pte_2m = (allow_2m
        && SYS_2M.load(Ordering::Relaxed) != 0
        && chunk2m
        && b.live_mask.is_full()
        && first_dma & (PAGE_2M - 1) == 0)
        .then(|| managed_pte(first_dma));
    let pte_4k = |page: usize| -> u64 {
        let dma = if chunk2m {
            first_dma + page as u64 * PAGE_4K
        } else {
            cached_dma(page).unwrap_or(0)
        };
        managed_pte(dma)
    };
    let mask = b.live_mask;
    b.note_gpu_pte_write();
    let r = if pte_2m.is_none() && mask_64k != 0 {
        let pte_64k = |sub: usize| -> Option<u64> {
            let dma = cached_dma(sub * 16)?;
            ((dma & (PAGE_64K - 1)) == 0).then(|| managed_pte(dma))
        };
        tree.map_window_with_64k(block.window(), &mask, mask_64k, &pte_64k, &pte_4k)
            .map(|()| MapResult::Mapped4K)
            .map_err(|_| status::NO_MEMORY)?
    } else {
        mm::map_window(tree, block.window(), &mask, pte_2m, &pte_4k)
            .map_err(|_| status::NO_MEMORY)?
    };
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

/// The indices of the active page trees of `owner`, at most 16 (an owner has one tree per registered GPU). They hold as
/// long as the caller has `managed_sem`, for reading or writing: no tree comes or goes meanwhile.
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
    let nblocks = range.nblocks as usize;
    let (merging, gpu_id, root, detached_epoch) = {
        let mut g = PtGuard::lock();
        let Some(tree) = tree_at(&mut g, ti) else {
            return Err(status::INVALID_STATE);
        };
        let mut merging = false;
        let mut detached_any = false;
        for i in 0..nblocks {
            let SlotView::Live(b, _) = slot_view(range, i) else {
                continue;
            };
            let Some(block) = geo.block(i) else {
                continue;
            };
            if b.live == 0 || !b.populated() {
                continue;
            }
            match map_block(b, tree, &block, true) {
                Ok(MapResult::NeedsMerge) => {
                    let was_table = tree.slot(block.window()) == mm::SlotState::Table;
                    mm::merge_prepare(tree, block.window());
                    if was_table && tree.slot(block.window()) == mm::SlotState::Empty {
                        detached_any = true;
                    }
                    merging = true;
                }
                Ok(_) => {}
                Err(e) => {
                    if detached_any {
                        tree.mark_detached_flush_failed();
                    }
                    return Err(e);
                }
            }
        }
        let detached_epoch = detached_any.then(|| tree.begin_detached_downgrade_flush());
        (merging, tree.gpu_id, tree.pdb(), detached_epoch)
    };
    if !merging {
        return Ok(());
    }
    let invalidated = flush_tree_tlb_nonblocking(gpu_id, root, PteUpdate::Downgrade) == TlbFlush::Done;
    let mut g = PtGuard::lock();
    if let Some(epoch) = detached_epoch {
        finish_detached_downgrade_flush_locked(tree_at(&mut g, ti), Some(epoch), invalidated);
    }
    let Some(tree) = tree_at(&mut g, ti) else {
        return Err(status::INVALID_STATE);
    };
    for i in 0..nblocks {
        let SlotView::Live(b, _) = slot_view(range, i) else {
            continue;
        };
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
    let (gpu_id, root, detached_epoch) = {
        let mut g = PtGuard::lock();
        let Some(tree) = find_tree_mut(&mut g, token) else {
            return Err(status::INVALID_STATE);
        };
        if map_block(b, tree, block, true)? != MapResult::NeedsMerge {
            return Ok(());
        }
        let was_table = tree.slot(block.window()) == mm::SlotState::Table;
        mm::merge_prepare(tree, block.window());
        let detached_epoch = (was_table && tree.slot(block.window()) == mm::SlotState::Empty)
            .then(|| tree.begin_detached_downgrade_flush());
        (tree.gpu_id, tree.pdb(), detached_epoch)
    };
    let invalidated = flush_tree_tlb_nonblocking(gpu_id, root, PteUpdate::Downgrade) == TlbFlush::Done;
    let mut g = PtGuard::lock();
    if let Some(epoch) = detached_epoch {
        finish_detached_downgrade_flush_locked(find_tree_mut(&mut g, token), Some(epoch), invalidated);
    }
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
    for i in 0..(range.nblocks as usize) {
        let SlotView::Live(b, _) = slot_view(range, i) else {
            continue;
        };
        let Some(block) = geo.block(i) else {
            continue;
        };
        // nothing to unmap and nothing to invalidate, as in stock's `block_unmap_gpu`, which returns before its push
        // without page tables or mapped pages (uvm_va_block.c:7806-7810)
        if !b.gpu_pte_written() {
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
            tree_at(&mut g, ti).map(|t| (t.gpu_id, t.pdb()))
        };
        if let Some((gpu_id, pdb)) = target {
            flush = flush.max(flush_tree_tlb_nonblocking(gpu_id, pdb, update));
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
pub(super) fn map_range(
    w: &mut ManagedWrite,
    owner: usize,
    mapping: *mut c_void,
    base: u64,
    length: u64,
    lazy: bool,
) -> NvStatus {
    LAST_TRACKED_BASE.store(u64::MAX, Ordering::Relaxed);
    let Some(last) = length.checked_sub(1).and_then(|d| base.checked_add(d)) else {
        return status::INVALID_ARGUMENT;
    };
    let Some(geo) = RangeGeometry::new(base, last) else {
        return status::INVALID_ARGUMENT;
    };
    let Ok(pages_u32) = u32::try_from(length / PAGE_4K) else {
        return status::NO_MEMORY;
    };
    let nblocks = geo.num_blocks();
    if nblocks == 0 {
        return status::INVALID_ARGUMENT;
    }
    let Ok(nblocks_u32) = u32::try_from(nblocks) else {
        return status::NO_MEMORY;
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
    if lazy {
        let Some(slots_bytes) = nblocks.checked_mul(mem::size_of::<AtomicPtr<LazyBlock>>()) else {
            return status::NO_MEMORY;
        };
        let s5_enabled = mm::is_vram_mode(mode());
        if s5_enabled && !ensure_s5_scratch_and_pending() {
            return status::NO_MEMORY;
        }
        let slots = unsafe { nv_rs_uvm_kvzalloc(slots_bytes) }.cast::<AtomicPtr<LazyBlock>>();
        if slots.is_null() {
            return status::NO_MEMORY;
        }
        let policy_hdr = if s5_enabled {
            let lp = unsafe { nv_rs_uvm_kvzalloc(mem::size_of::<LazyRangePolicy>()) }
                .cast::<LazyRangePolicy>();
            if lp.is_null() {
                unsafe { nv_rs_uvm_kvfree(slots.cast()) };
                return status::NO_MEMORY;
            }
            unsafe { init_lazy_range_policy(lp) };
            lp
        } else {
            ptr::null_mut()
        };
        let range = &mut table.as_mut_slice()[slot_idx];
        *range = ManagedRange::empty();
        range.owner = owner;
        range.base = base;
        range.pages = pages_u32;
        range.tracked = true;
        range.nblocks = nblocks_u32;
        range.mapping = mapping;
        range.lazy = true;
        range.slots = slots;
        range.policy = policy_hdr;
        range.s5_enabled = s5_enabled;
        range.active = true;
        if s5_enabled {
            vram_pool_range_added(nblocks_u32);
        }
        LAZY_RANGES.fetch_add(1, Ordering::Relaxed);
        LAST_TRACKED_BASE.store(base, Ordering::Relaxed);
        return status::OK;
    }
    let Some(blocks_bytes) = nblocks.checked_mul(mem::size_of::<BlockBacking>()) else {
        return status::NO_MEMORY;
    };
    let blocks = unsafe { nv_rs_uvm_kvzalloc(blocks_bytes) }.cast::<BlockBacking>();
    if blocks.is_null() {
        return status::NO_MEMORY;
    }
    let range = &mut table.as_mut_slice()[slot_idx];
    *range = ManagedRange::empty();
    range.owner = owner;
    range.base = base;
    range.pages = pages_u32;
    range.tracked = true;
    range.blocks = blocks;
    range.nblocks = nblocks_u32;
    range.mapping = mapping;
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
    let nblocks = range.nblocks as usize;
    let is_s5_range = is_s5(range);
    let counted = if range.active && range.s5_enabled { range.nblocks } else { 0 };
    let mut kept = false;
    for i in 0..nblocks {
        if let SlotView::Live(b, s5) = slot_view(range, i) {
            let cpu_kept = b.flags() & (BLOCK_POPULATED | BLOCK_LEAKED) == BLOCK_POPULATED;
            let vram_kept = s5.is_some_and(|s| s.residency.vram_chunk.is_some());
            if cpu_kept || vram_kept {
                kept = true;
                break;
            }
        }
    }
    let flush = if unmapped || kept {
        flush_trees(&idx[..n], PteUpdate::Downgrade)
    } else {
        TlbFlush::Done
    };
    for i in 0..nblocks {
        if let Some((b, s5)) = slot_live_mut(range, i) {
            if is_s5_range && unmapped
                && let Some(s) = s5
            {
                s.residency.gpu_mapped_vid.clear_all_in_place();
                s.residency.gpu_mapped_sys.clear_all_in_place();
            }
            b.live = 0;
            b.live_mask = PageMask::empty();
        }
    }
    // before its chunks are released, so that the pool does not take them for this range
    if counted > 0 {
        vram_pool_range_gone(counted);
    }
    retire_managed_range(range, flush);
}

/// `retire_managed_range` for a tracked range: the blocks go when the invalidate was Done, are kept (retired slot)
/// when it was deferred, and leak when it failed.
pub(super) fn retire(range: &mut ManagedRange, flush: TlbFlush) {
    if is_s5(range) {
        s5_retire_range(range, flush);
        return;
    }
    let fate = mm::backing_fate(outcome(flush));
    if fate == mm::BackingFate::Wait {
        range.active = false;
        range.retired = true;
        unsafe { super::nv_rs_uvm_schedule_deferred_drain() };
        return;
    }
    if !range.slots.is_null() {
        let nblocks = range.nblocks as usize;
        for i in 0..nblocks {
            let p = unsafe { (*range.slots.add(i)).load(Ordering::Acquire) };
            if p as usize > DEAD_SLOT_PTR {
                if fate == mm::BackingFate::Free {
                    free_block(unsafe { &(*p.cast::<BlockBacking>()) });
                }
                unsafe { nv_rs_uvm_kvfree(p.cast()) };
            }
        }
        unsafe { nv_rs_uvm_kvfree(range.slots.cast()) };
        free_range_policy(range);
    } else {
        if fate == mm::BackingFate::Free {
            for b in blocks_mut(range).iter_mut() {
                free_block(b);
            }
        }
        if !range.blocks.is_null() {
            unsafe { nv_rs_uvm_kvfree(range.blocks.cast()) };
        }
        free_range_policy(range);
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
        let range_end = range.base.saturating_add(u64::from(range.pages) * PAGE_4K);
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
        if is_s5(range) {
            s5_close_range_blocks(range, &geo, start, end, flush);
            continue;
        }
        let mut any_live = false;
        if !range.slots.is_null() {
            let nblocks = range.nblocks as usize;
            let fate = mm::backing_fate(outcome(flush));
            for i in 0..nblocks {
                let Some(block) = geo.block(i) else {
                    continue;
                };
                let p = unsafe { (*range.slots.add(i)).load(Ordering::Acquire) };
                if p as usize == DEAD_SLOT_PTR {
                    continue;
                }
                if p.is_null() {
                    let closing = mm::closing_mask(&block, &block.window_mask(), start, end);
                    if closing.is_empty() {
                        any_live = true;
                        continue;
                    }
                    if block.window_mask().is_subset_of(&closing) {
                        unsafe {
                            (*range.slots.add(i))
                                .store(DEAD_SLOT_PTR as *mut LazyBlock, Ordering::Release);
                        }
                        continue;
                    }
                    let Some((b, _)) = ensure_slot_mut(range, i, &block) else {
                        any_live = true;
                        continue;
                    };
                    b.live_mask = b.live_mask.and_not(&closing);
                    b.live = b.live.saturating_sub(closing.weight());
                    any_live |= b.live != 0;
                    continue;
                }
                let b = unsafe { &mut (*p.cast::<BlockBacking>()) };
                let closing = mm::closing_mask(&block, &b.live_mask, start, end);
                if !closing.is_empty() {
                    b.live_mask = b.live_mask.and_not(&closing);
                    b.live = b.live.saturating_sub(closing.weight());
                    if b.live == 0 {
                        match fate {
                            mm::BackingFate::Free => {
                                free_block(b);
                                unsafe {
                                    nv_rs_uvm_kvfree(p.cast());
                                    (*range.slots.add(i))
                                        .store(DEAD_SLOT_PTR as *mut LazyBlock, Ordering::Release);
                                }
                            }
                            mm::BackingFate::Wait => {}
                            mm::BackingFate::Leak => {
                                b.flags.fetch_or(BLOCK_LEAKED, Ordering::Release);
                            }
                        }
                    }
                }
                any_live |= b.live != 0;
            }
        } else {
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
        let live = match slot_view(range, i) {
            SlotView::Untouched => block.window_mask().test(page),
            SlotView::Dead => false,
            SlotView::Live(b, _) => b.live_mask.test(page),
        };
        if live {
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
    let Some((ri, i, fault_page, block)) = find_live(table, owner, page_va) else {
        return EFAULT;
    };
    let Some(range) = table.as_slice().get(ri) else {
        return EFAULT;
    };
    let block_guard = BlockGuard::lock(owner, block.window());
    if is_slot_dead(range, i) {
        return EFAULT;
    }
    let Some((b, s5_opt)) = ensure_slot(range, i, &block) else {
        return ENOMEM;
    };
    if let Some(s5) = s5_opt {
        return s5_cpu_fault(range, b, s5, fault_page, &block, vma, page_va, mkwrite, &block_guard);
    }
    let _block = block_guard;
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
    let (ri, i, page, block) = find_live(table, owner, address & !(PAGE_4K - 1))?;
    let range = table.as_slice().get(ri)?;
    let _block = is_s5(range).then(|| BlockGuard::lock(owner, block.window()));
    let SlotView::Live(b, s5_opt) = slot_view(range, i) else {
        return None;
    };
    if let Some(s5) = s5_opt
        && (s5.residency.lost_on_session_stop || !s5.residency.cpu_resident.test(page))
    {
        return None;
    }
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

/// Stage S5 `map_into_new_tree` for a `!ready` tree (under `ManagedWrite`): never maps stale/zero CPU chunks for
/// VRAM-resident pages and rejects ranges with `lost_on_session_stop` or VRAM resident on a different GPU.
#[inline(never)]
fn s5_map_into_new_tree(range: &ManagedRange, ti: usize) -> Result<(), NvStatus> {
    let Some(geo) = geometry(range) else {
        return Err(status::INVALID_ARGUMENT);
    };
    let Some((token, tree_gpu_id)) = ({
        let mut g = PtGuard::lock();
        tree_at(&mut g, ti).map(|t| (t.token, t.gpu_id))
    }) else {
        return Err(status::INVALID_STATE);
    };
    let Some(scratch) = scratch_for_writer_raw() else {
        return Err(status::NO_MEMORY);
    };
    // Pre-validate every live block before mutating any block or PTE.
    let nblocks = range.nblocks as usize;
    for i in 0..nblocks {
        let SlotView::Live(b, Some(s5)) = slot_view(range, i) else {
            continue;
        };
        if b.live == 0 {
            continue;
        }
        if s5.residency.lost_on_session_stop {
            return Err(status::INVALID_STATE);
        }
        if !s5.residency.gpu_resident.is_empty()
            && !s5.residency.vram_chunk.is_some_and(|c| c.gpu_id == tree_gpu_id)
        {
            // Never alias stale/zero CPU backing for live VRAM resident on another GPU.
            return Err(status::INVALID_STATE);
        }
    }
    for i in 0..nblocks {
        let Some(block) = geo.block(i) else {
            continue;
        };
        if is_slot_dead(range, i) {
            continue;
        }
        let Some((b, Some(s5))) = ensure_slot(range, i, &block) else {
            return Err(status::NO_MEMORY);
        };
        if b.live == 0 {
            continue;
        }
        scratch.masks.clear_in_place();
        let mut any_nowhere = false;
        let mut any_vid = false;
        let mut any_sys = false;
        for w in 0..8 {
            let l = b.live_mask.words[w];
            let g = s5.residency.gpu_resident.words[w] & l;
            let c = s5.residency.cpu_resident.words[w] & l;
            let nw = l & !g & !c;
            scratch.masks.zero_pages.words[w] = nw;
            scratch.masks.gpu_map_vid.words[w] = g;
            scratch.masks.gpu_map_sys.words[w] = c | nw;
            any_nowhere |= nw != 0;
            any_vid |= g != 0;
            any_sys |= (c | nw) != 0;
        }
        if any_nowhere {
            let order9 = if s5.residency.has_cpu_chunk {
                s5.residency.cpu_chunk_order9
            } else {
                mm::lazy_chunk_order(&block, &b.live_mask) == 9
            };
            match ensure_cpu_chunk_s5(
                b,
                !b.populated(),
                true,
                true,
                order9,
                &scratch.masks.zero_pages,
                &scratch.masks.copy_pages,
            ) {
                Ok(actual_order9) => {
                    if !s5.residency.has_cpu_chunk {
                        POPULATED_OTHER.fetch_add(1, Ordering::Relaxed);
                    }
                    s5.residency.apply_cpu_chunk(actual_order9);
                    s5.residency.apply_residency_cpu(&scratch.masks.zero_pages, None, 0);
                }
                Err(_) => {
                    POPULATE_FAILED.fetch_add(1, Ordering::Relaxed);
                    return Err(status::NO_MEMORY);
                }
            }
        }
        if any_vid {
            let Some(chunk) = s5.residency.vram_chunk else {
                return Err(status::INVALID_STATE);
            };
            settle_ce_ticket_or_leak(b, s5)?;
            let vid_2m = block.is_full_window() && scratch.masks.gpu_map_vid.is_full();
            let pte_size = if vid_2m {
                mm::PteSize::Pte2M
            } else {
                mm::PteSize::Pte4K
            };
            map_vid_into_tree(
                b,
                token,
                None,
                block.window(),
                &scratch.masks.gpu_map_vid,
                chunk.phys_base,
                pte_size,
                Protection::ReadWriteAtomic,
            )
            .map_err(|e| {
                if e == ENOMEM {
                    status::NO_MEMORY
                } else {
                    status::INVALID_STATE
                }
            })?;
            s5.residency.apply_map_gpu_vid(&scratch.masks.gpu_map_vid);
        }
        if any_sys {
            let sys_2m = block.is_full_window()
                && scratch.masks.gpu_map_sys.is_full()
                && s5.residency.cpu_chunk_order9
                && SYS_2M.load(Ordering::Relaxed) != 0;
            let pte_size = if sys_2m {
                mm::PteSize::Pte2M
            } else {
                mm::PteSize::Pte4K
            };
            map_sys_into_tree(
                b,
                token,
                tree_gpu_id,
                None,
                block.window(),
                &scratch.masks.gpu_map_sys,
                pte_size,
                Protection::ReadWriteAtomic,
                &mut scratch.dma_addrs,
            )
            .map_err(|e| {
                if e == ENOMEM {
                    status::NO_MEMORY
                } else {
                    status::INVALID_STATE
                }
            })?;
            s5.residency.apply_map_gpu_sys(&scratch.masks.gpu_map_sys);
        }
    }
    LAZY_TREE_FILLS.fetch_add(1, Ordering::Relaxed);
    Ok(())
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
            if is_s5(range) {
                if let Err(st) = s5_map_into_new_tree(range, ti) {
                    return st;
                }
                continue;
            }
            let Some(geo) = geometry(range) else {
                return status::INVALID_ARGUMENT;
            };
            for i in 0..(range.nblocks as usize) {
                let Some(block) = geo.block(i) else {
                    continue;
                };
                if is_slot_dead(range, i) {
                    continue;
                }
                let Some((b, _)) = ensure_slot(range, i, &block) else {
                    return status::NO_MEMORY;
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
/// (SET_ACCESSED_BY, `AccessedBy`) over the tracked range `range` within `[*at, end)` in the tree `token`. Where it does
/// not come to the end, `at` is moved to the block it stopped at (S5 blocks only).
/// An eager range's every block is mapped from mmap to close in every owner tree, so this only remaps a block whose
/// translation is missing (a tree that lost it, a test revoke). A lazy range (stage S4b): a migrate gives a block
/// without backing its backing and maps it (charged to the process); SET_ACCESSED_BY maps populated blocks only
/// (`managed::steps`). Each block under its mutex, the population outside the page-tree lock. Returns whether anything
/// was written; `NV_ERR_NO_MEMORY` when a block could not be populated (stock's make_resident fails the same way). With
/// `window` the copies of a migrate are queued there; without, each is waited for. The caller holds `managed_sem` for
/// reading.
pub(super) fn prefetch(
    r: &ManagedRead,
    range: &ManagedRange,
    token: u64,
    at: &mut u64,
    end: u64,
    need: mm::Need,
    window: Option<&mut FaultBatchState>,
) -> Result<Prefetched, NvStatus> {
    if is_s5(range) {
        return s5_prefetch(r, range, token, at, end, need, window);
    }
    let Some(geo) = geometry(range) else {
        return Ok(Prefetched::All(false));
    };
    let mut changed = false;
    for i in 0..(range.nblocks as usize) {
        let Some(block) = geo.block(i) else {
            continue;
        };
        if block.end < *at || block.start >= end {
            continue;
        }
        if is_slot_dead(range, i) {
            continue;
        }
        if matches!(need, mm::Need::AccessedBy)
            && matches!(slot_view(range, i), SlotView::Untouched)
        {
            continue;
        }
        let _block = BlockGuard::lock(range.owner, block.window());
        let Some((b, _)) = ensure_slot(range, i, &block) else {
            return Err(status::NO_MEMORY);
        };
        if b.live == 0 {
            continue;
        }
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
    Ok(Prefetched::All(changed))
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
    for i in 0..(range.nblocks as usize) {
        let Some(block) = geo.block(i) else {
            continue;
        };
        if block.end < base || block.start >= end || is_slot_dead(range, i) {
            continue;
        }
        let _block = BlockGuard::lock(range.owner, block.window());
        let Some((b, _)) = ensure_slot(range, i, &block) else {
            return Err(status::NO_MEMORY);
        };
        if b.live == 0 {
            continue;
        }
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

/// The pushed TLB invalidate of the tree rooted at `pdb` (with its true `Aperture::Vid` or
/// `Aperture::Sys`) on the UVM kernel channel (`ga10x_uvmch::push_live_for_inval`: flushes posted
/// BAR1 WC VIDMEM page-table writes to FB under `Producer` before submitting `tlb_invalidate_all`,
/// never through the runtime worker). Err: the errno of a push that did not complete. That of an upgrade is made up for
/// ([`upgrade_lost`]), so the caller holds no `PtGuard`.
#[cfg(not(nv_rs_edu_guest))]
pub(super) fn pushed_only_invalidate(
    gpu_id: u32,
    pdb: uvm_push::Phys,
    update: PteUpdate,
) -> Result<(), i32> {
    let membar = uvm_channel::invalidate_membar(update);
    let pushed = match uvm_channel::invalidate_pdb(pdb.address, pdb.aperture) {
        Some(phys) => crate::ga10x_uvmch::push_live_for_inval(gpu_id, &[phys], |p| {
            p.tlb_invalidate_all(phys, uvm_channel::INVALIDATE_DEPTH, membar)
        }),
        None => Err(-22),
    };
    if pushed.is_err() && update == PteUpdate::Upgrade {
        upgrade_lost(gpu_id, &[pdb]);
    }
    pushed
}

/// The invalidate of new PTEs in the GPU VA spaces `pdbs` did not complete. The GPU may keep an old TLB entry without
/// them and fault on a mapped page, which by itself brings only a replay: without end. Now the next fault there and the
/// next ioctl invalidate everything ([`SysmemPageTree::inval_owed`]).
#[cfg(not(nv_rs_edu_guest))]
#[cold]
#[inline(never)]
fn upgrade_lost(gpu_id: u32, pdbs: &[uvm_push::Phys]) {
    let mut g = PtGuard::lock();
    for tree in trees(&mut g).iter_mut() {
        if tree.active && tree.gpu_id == gpu_id && pdbs.iter().any(|pdb| *pdb == tree.pdb()) {
            tree.tlb_rollback_pending = true;
        }
    }
}

#[cfg(nv_rs_edu_guest)]
pub(super) fn pushed_only_invalidate(
    _gpu_id: u32,
    _pdb: uvm_push::Phys,
    _update: PteUpdate,
) -> Result<(), i32> {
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
pub(crate) fn service_fault(
    gpu_id: u32,
    pdb: u64,
    pdb_vid: bool,
    va: u64,
    access_mask: u32,
    op: mm::ServiceOperation,
) -> nv_rs_core::uvm::r620_service::Serviced {
    use nv_rs_core::uvm::r620_service::Serviced;
    let exp_pdb = uvm_push::Phys {
        address: pdb,
        aperture: uvm_channel::pdb_aperture(pdb_vid),
    };
    let r = ManagedRead::lock();
    // no active tree that is not detached has the (PDB, aperture): its VA space is being destroyed (`uvm_gpu_va_space_get` fails)
    let Some((owner, token, gpu_minor, tree_pdb)) = ({
        let mut g = PtGuard::lock();
        trees(&mut g)
            .iter()
            .find(|t| t.active && !t.is_detached() && t.gpu_id == gpu_id && t.pdb() == exp_pdb)
            .map(|t| (t.owner, t.token, t.gpu_minor, t.pdb()))
    }) else {
        return Serviced::Gone;
    };
    let table = ranges(&r);
    let Some((ri, i, fault_page, block)) = find_live(table, owner, va & !(PAGE_4K - 1)) else {
        return Serviced::NotManaged;
    };
    let Some(range) = table.as_slice().get(ri) else {
        return Serviced::NotManaged;
    };
    let block_guard = BlockGuard::lock(owner, block.window());
    if is_slot_dead(range, i) {
        return Serviced::NotManaged;
    }
    let Some((b, s5_opt)) = ensure_slot(range, i, &block) else {
        return if is_s5(range) {
            Serviced::Failed(-12)
        } else {
            Serviced::NotManaged
        };
    };
    if s5_opt.is_some() {
        return s5_service_fault(
            &r,
            range,
            b,
            i,
            fault_page,
            &block,
            token,
            gpu_id,
            gpu_minor,
            tree_pdb,
            access_mask,
            op,
            block_guard,
        );
    }
    let _block = block_guard;
    let populated = b.populated();
    let complete = {
        let mut g = PtGuard::lock();
        // checked again under the page-tree lock: detached (or re-rooted) since the lookup, the VA space is going
        let Some(tree) = live_tree_mut(&mut g, token, Some(exp_pdb)) else {
            return Serviced::Gone;
        };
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
        let Some(tree) = live_tree_mut(&mut g, token, Some(exp_pdb)) else {
            return Serviced::Gone;
        };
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
    match pushed_only_invalidate(gpu_id, tree_pdb, PteUpdate::Upgrade) {
        Ok(()) => {
            SERVICED_BLOCKS.fetch_add(1, Ordering::Relaxed);
            Serviced::Mapped
        }
        Err(e) => Serviced::Failed(e),
    }
}

/// Stage O8a: maximum pipelined VID blocks queued in one replayable fault batch before
/// draining Stage 2 (heap-allocated inside `uvm_r620::Faults`, zero kernel stack usage).
pub(crate) const FAULT_BATCH_MAX_MAPS: usize = 64;
/// Stage O8a: maximum distinct PDBs queued for coalesced Upgrade TLB invalidation in one batch.
const FAULT_BATCH_MAX_INVAL_PDBS: usize = 16;
/// The most 2 MiB windows a batch invalidates one by one: every fault of it may be in another one.
const FAULT_BATCH_MAX_INVAL_WINDOWS: usize = nv_rs_core::uvm::r620_faults::MAX_BATCH;
/// The copies a migrate has queued at most. One of 2 MiB takes about 82 us and the CPU's work for the next block about
/// 5 us, so 8 keep the copy engine busy while the thread is scheduled away for up to 0.5 ms. Everything else on the
/// channel (replays, invalidates, CPU faults) waits behind them.
pub(super) const MIGRATE_WINDOW: usize = 8;

/// The deferred VID PTEs of one block whose async CE populate DMA is already in flight on `UvmCh`: a 2 MiB PTE, or for
/// a GPU fault also 4 KiB PTEs for some of its 64 KiB pages.
/// Invariant I4: `s5.last_ce_gpu_id`, `s5.last_ce_build`, and `s5.residency.last_ce_payload` are
/// recorded on the block BEFORE dropping `BlockGuard` in Stage 1, so concurrent teardown always waits
/// for the CE ticket even before Stage 2 runs.
#[derive(Clone, Copy)]
pub(crate) struct PendingBlockMap {
    pub token: u64,
    pub pdb: uvm_push::Phys,
    pub owner: usize,
    pub window: u64,
    pub vram_phys: u64,
    pub ce_build: u64,
    pub ce_payload: u64,
    pub slab_id: u32,
    /// The 64 KiB pages that get PTEs ([`PageMask::whole_big_pages`]). All of them: one 2 MiB PTE. Not a [`PageMask`],
    /// with which copies of this struct would become calls of `memcpy`.
    pub big: u32,
    pub prot: Protection,
    /// Queued by the fault service. Otherwise by a migrate, whose ioctl keeps the tree from going (`nv_rs_uvm_lock`).
    pub by_fault: bool,
}

impl PendingBlockMap {
    /// Where the pages begin. The block may do so behind its window.
    fn first_va(&self) -> u64 {
        self.window + u64::from(self.big.trailing_zeros()) * PAGE_64K
    }
}

/// Heap-allocated batching state of one user: the fault service (`uvm_r620`, under `FaultService`) or one migrate to
/// the GPU ([`migrate_window`]).
pub(crate) struct FaultBatchState {
    pub maps: [PendingBlockMap; FAULT_BATCH_MAX_MAPS],
    pub n_maps: usize,
    /// What [`Self::push_invals`] invalidates, as [`uvm_channel::UpgradeInval`] has it.
    inval_pdbs: [uvm_push::Phys; FAULT_BATCH_MAX_INVAL_PDBS],
    pub n_inval_pdbs: usize,
    inval_whole: u16,
    inval_windows: [u64; FAULT_BATCH_MAX_INVAL_WINDOWS],
    n_inval_windows: usize,
    /// The blocks whose PTEs to video memory [`merge_ahead`] took: bit n is the n-th window from `merged_from` on.
    merged: u32,
    merged_from: u64,
}

impl FaultBatchState {
    pub(crate) fn reset(&mut self) {
        self.n_maps = 0;
        self.forget_invals();
        self.merged = 0;
    }

    fn forget_invals(&mut self) {
        (self.n_inval_pdbs, self.n_inval_windows, self.inval_whole) = (0, 0, 0);
    }

    /// [`Self::merged`] from the window of `va` on.
    fn merged_at(&self, va: u64) -> u32 {
        let n = va.wrapping_sub(self.merged_from) / PAGE_2M;
        if n < u64::from(u32::BITS) { self.merged >> n } else { 0 }
    }

    fn merged_ahead(&self, window: u64) -> bool {
        self.merged_at(window) & 1 != 0
    }

    /// Whether a block at `va` or behind it is one of [`Self::merged_ahead`].
    pub(super) fn merged_from_on(&self, va: u64) -> bool {
        self.merged_at(va) != 0
    }

    /// Notes that PTEs of the GPU VA space `pdb` allow more now, those of the 2 MiB `window` or any (`None`,
    /// [`SysmemPageTree::upgrade_scope`]). All that is noted goes into one push with the replay of the batch
    /// ([`Self::push_invals`]).
    pub(crate) fn record_inval(&mut self, gpu_id: u32, pdb: uvm_push::Phys, window: Option<u64>) {
        if pdb.address == 0 {
            return;
        }
        let n = self.n_inval_pdbs.min(FAULT_BATCH_MAX_INVAL_PDBS);
        let i = match self.inval_pdbs[..n].iter().position(|known| *known == pdb) {
            Some(i) => i,
            None => {
                let i = if n < FAULT_BATCH_MAX_INVAL_PDBS {
                    n
                } else {
                    // after an error the next faults make up for it, and the replay finds out if the channel is gone
                    let _ = self.push_invals(gpu_id, None);
                    0
                };
                self.inval_pdbs[i] = pdb;
                self.n_inval_pdbs = i + 1;
                i
            }
        };
        let (bit, w) = (1u16 << i, self.n_inval_windows);
        match window {
            Some(window) if self.inval_whole & bit == 0 && w < FAULT_BATCH_MAX_INVAL_WINDOWS => {
                self.inval_windows[w] = window | i as u64;
                self.n_inval_windows = w + 1;
            }
            _ => self.inval_whole |= bit,
        }
    }

    /// Pushes the noted invalidates with `replay` behind them and forgets them, after an error too ([`upgrade_lost`]).
    /// `false`: there was none, and nothing was pushed.
    pub(crate) fn push_invals(
        &mut self,
        gpu_id: u32,
        replay: Option<uvm_push::Replay>,
    ) -> Result<bool, i32> {
        let n = self.n_inval_pdbs.min(FAULT_BATCH_MAX_INVAL_PDBS);
        if n == 0 {
            return Ok(false);
        }
        #[cfg(not(nv_rs_edu_guest))]
        let pushed = {
            let inval = uvm_channel::UpgradeInval {
                pdbs: &self.inval_pdbs[..n],
                whole: self.inval_whole,
                windows: &self.inval_windows[..self.n_inval_windows.min(FAULT_BATCH_MAX_INVAL_WINDOWS)],
            };
            let pushed = crate::ga10x_uvmch::push_inval_and_replay(gpu_id, &inval, replay);
            if pushed.is_err() {
                upgrade_lost(gpu_id, inval.pdbs);
            }
            pushed
        };
        #[cfg(nv_rs_edu_guest)]
        let pushed = {
            let _ = (gpu_id, replay, &self.inval_windows);
            Ok(())
        };
        self.forget_invals();
        pushed.map(|()| true)
    }

    pub(crate) fn push_pending_map(&mut self, map: PendingBlockMap) -> bool {
        if self.n_maps >= FAULT_BATCH_MAX_MAPS {
            return false;
        }
        self.maps[self.n_maps] = map;
        self.n_maps += 1;
        true
    }
}

/// The window of one migrate: too large for a kernel stack frame. None: no memory for it, or no block can be in video
/// memory.
#[cfg(not(nv_rs_edu_guest))]
pub(super) fn migrate_window() -> Option<crate::ga10x_gsp::Heap<FaultBatchState>> {
    if !mm::is_vram_mode(mode()) {
        return None;
    }
    // all-zero is an empty batch, as for the fault service's own
    unsafe { crate::ga10x_gsp::Heap::zeroed() }
}

/// The first block, in the order they were queued, that [`finish_fault_batch_maps`] could not map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BatchMapErr {
    pub window: u64,
    pub errno: i32,
}

/// The pages of `m` that are still in the chunk its copy went to.
fn stage2_pages_left(flags: u32, s5: &S5Block, m: &PendingBlockMap) -> PageMask {
    let same_chunk = (flags & BLOCK_LEAKED) == 0
        && !s5.residency.lost_on_session_stop
        && s5
            .residency
            .vram_chunk
            .is_some_and(|c| c.slab_id == m.slab_id && c.phys_base == m.vram_phys);
    if same_chunk {
        PageMask::of_big_pages(m.big).and(&s5.residency.gpu_resident)
    } else {
        PageMask::empty()
    }
}

/// What [`finish_fault_batch_maps`] does with the block of `m`, whose copy is done: `(clear_ce_tracker, pages)`, the
/// pages that get PTEs. Never one that has a PTE (a concurrent `ReadOnly` mapping), and none while a newer copy may
/// still run (another ticket).
///
/// A migrate maps all of its entry or nothing, and then looks again. For a GPU fault it is what is left of the entry:
/// the CPU may take back a page of it again and again, and the GPU would fault for ever on the others. A ticket of 0
/// says that whoever took a page has waited for all copies of the block.
fn stage2_pages_to_map(flags: u32, s5: &S5Block, m: &PendingBlockMap) -> (bool, PageMask) {
    let ticket = s5.residency.last_ce_payload;
    let matched_ce = s5.last_ce_build == m.ce_build && ticket == m.ce_payload;
    let clear_ce = matched_ce && (flags & BLOCK_LEAKED) == 0;
    let left = stage2_pages_left(flags, s5, m).and_not(&s5.residency.gpu_mapped_vid);
    let map = if m.by_fault {
        matched_ce || ticket == 0
    } else {
        matched_ce && PageMask::of_big_pages(m.big).is_subset_of(&left)
    };
    (clear_ce, if map { left } else { PageMask::empty() })
}

/// The invalidate after PTEs were added for a GPU fault or a migrate: noted in `batch`
/// ([`FaultBatchState::record_inval`]), or without one pushed and waited for, of the whole VA space.
fn note_or_push_upgrade(
    batch: Option<&mut FaultBatchState>,
    gpu_id: u32,
    pdb: uvm_push::Phys,
    window: Option<u64>,
) -> Result<(), i32> {
    match batch {
        Some(batch) => {
            batch.record_inval(gpu_id, pdb, window);
            Ok(())
        }
        None => pushed_only_invalidate(gpu_id, pdb, PteUpdate::Upgrade),
    }
}

/// Stage 2 of the O8a CE pipeline: waits for each queued async CE DMA in FIFO order (overlapping CPU VID PTE
/// installation of earlier blocks with remaining in-flight CE DMAs), strictly installing each VID PTE only AFTER its CE
/// DMA completes (zero stale-PTE race), clearing `last_ce_payload` on completion, and noting the invalidate of each in
/// `batch` ([`FaultBatchState::record_inval`]). The newest `keep` entries stay queued, moved to the front. An error
/// does not stop it: the blocks behind it are finished too.
///
/// Pages that were taken back meanwhile (CPU fault, eviction) are skipped ([`stage2_pages_to_map`]). For a block that a
/// GPU fault was served for, a migrate looks again and maps what is missing, as stock's second pass does
/// (uvm_migrate.c:640-690): the fault may have mapped a part of it only, or another tree of the process.
///
/// The caller holds neither `ManagedRead` nor a `BlockGuard`: only `FaultService`, or a migrate's `nv_rs_uvm_lock` with
/// or without the RM API node's lock before it.
#[inline(never)]
pub(crate) fn finish_fault_batch_maps(
    gpu_id: u32,
    batch: &mut FaultBatchState,
    keep: usize,
) -> Result<(), BatchMapErr> {
    let count = batch.n_maps.min(FAULT_BATCH_MAX_MAPS);
    let done = count.saturating_sub(keep);
    if done == 0 {
        return Ok(());
    }
    let mut first_err: Option<BatchMapErr> = None;
    for idx in 0..done {
        let m = batch.maps[idx];
        let failed = |errno: i32| BatchMapErr {
            window: m.window,
            errno,
        };
        if let Err(err) = wait_ce_ticket(gpu_id, m.ce_build, m.ce_payload) {
            // Mark BLOCK_LEAKED under ManagedRead + BlockGuard (`last_ce_payload` already saved in Stage 1).
            let r = ManagedRead::lock();
            let table = ranges(&r);
            if let Some((ri, bi, _, block)) = find_live(table, m.owner, m.first_va())
                && let Some(range) = table.as_slice().get(ri)
            {
                let _bg = BlockGuard::lock(m.owner, block.window());
                if let Some((b, Some(s5))) = slot_live_mut(range, bi)
                    && s5.last_ce_build == m.ce_build
                    && s5.residency.last_ce_payload == m.ce_payload
                {
                    b.flags.fetch_or(BLOCK_LEAKED, Ordering::Release);
                }
            }
            first_err.get_or_insert(failed(err.errno));
            continue;
        }
        let mut mapped: Option<(uvm_push::Phys, Option<u64>)> = None;
        {
            let r = ManagedRead::lock();
            let table = ranges(&r);
            if let Some((ri, bi, _, block)) = find_live(table, m.owner, m.first_va())
                && block.window() == m.window
                && let Some(range) = table.as_slice().get(ri)
            {
                let mut look_again = false;
                let bg = BlockGuard::lock(m.owner, block.window());
                if let Some((b, Some(s5))) = slot_live_mut(range, bi) {
                    let (clear_ce, pages) = stage2_pages_to_map(b.flags(), s5, &m);
                    if clear_ce {
                        s5.residency.last_ce_payload = 0;
                        s5.residency.last_ce_session = 0;
                        s5.last_ce_build = 0;
                    }
                    if !pages.is_empty() {
                        let scope = find_tree_mut(&mut PtGuard::lock(), m.token)
                            .and_then(|tree| tree.upgrade_scope(m.window));
                        let size = if pages.is_full() {
                            mm::PteSize::Pte2M
                        } else {
                            mm::PteSize::Pte4K
                        };
                        let map_res = map_2m_or_4k(size, |size| {
                            map_vid_into_tree(
                                b,
                                m.token,
                                m.by_fault.then_some(m.pdb),
                                m.window,
                                &pages,
                                m.vram_phys,
                                size,
                                m.prot,
                            )
                        });
                        match map_res {
                            Ok(()) => {
                                s5.residency.apply_map_gpu_vid(&pages);
                                if m.by_fault {
                                    SERVICED_BLOCKS.fetch_add(1, Ordering::Relaxed);
                                }
                                mapped = Some((m.pdb, scope));
                            }
                            Err(-19) => {}
                            // No memory for a table. An error would end the service for all faults of the batch. The
                            // fault comes again. Then it gets a 2 MiB PTE, which needs no table, or its table ahead.
                            Err(ENOMEM) if m.by_fault => {}
                            Err(e) => {
                                first_err.get_or_insert(failed(e));
                            }
                        }
                    } else {
                        look_again = !m.by_fault
                            && PageMask::of_big_pages(m.big)
                                .is_subset_of(&stage2_pages_left(b.flags(), s5, &m));
                    }
                }
                drop(bg);
                if look_again {
                    let (mut at, end) = (m.window, m.window + PAGE_2M);
                    let need = mm::Need::MigrateToGpu;
                    // `NeedChunk`: it was evicted since
                    if let Err(st) = prefetch(&r, range, m.token, &mut at, end, need, None) {
                        let errno = if st == status::NO_MEMORY { ENOMEM } else { -5 };
                        first_err.get_or_insert(failed(errno));
                    }
                }
            }
        }
        if let Some((pdb, scope)) = mapped {
            batch.record_inval(gpu_id, pdb, scope);
        }
    }
    batch.n_maps = count - done;
    for i in 0..batch.n_maps {
        // through `black_box`, or the loop becomes a call of `memmove`
        batch.maps[i] = core::hint::black_box(batch.maps[done + i]);
    }
    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Block-coalesced replayable GPU fault service (`service_fault_batch_block_locked`,
/// `uvm_gpu_replayable_faults.c:1428-1582`): services all faulted pages in `faulted` belonging to `(pdb, window)` in
/// one `ManagedRead` + `BlockGuard` + prefetch/CE/PTE/invalidate pass. When `batch` is `Some`, pipelines async CE
/// copies across blocks and coalesces per-PDB Upgrade TLB invalidates into the batch's replay push (O8a).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn service_fault_block(
    gpu_id: u32,
    pdb: u64,
    pdb_vid: bool,
    window: u64,
    faulted: &PageMask,
    access_mask: u32,
    op: mm::ServiceOperation,
    mut batch: Option<&mut FaultBatchState>,
) -> nv_rs_core::uvm::r620_service::BlockServiced {
    use nv_rs_core::uvm::r620_service::{BlockServiced, Serviced};
    let Some(first_page) = faulted.first_set() else {
        return BlockServiced::FallbackPerFault;
    };
    let exp_pdb = uvm_push::Phys {
        address: pdb,
        aperture: uvm_channel::pdb_aperture(pdb_vid),
    };
    // Drain Stage 2 before taking ManagedRead/BlockGuard if the 64-block pipeline buffer is full.
    if let Some(bs) = batch.as_deref_mut()
        && bs.n_maps >= FAULT_BATCH_MAX_MAPS
        && let Err(e) = finish_fault_batch_maps(gpu_id, bs, 0)
    {
        return BlockServiced::Failed(e.errno);
    }
    let r = ManagedRead::lock();
    let Some((owner, token, gpu_minor, tree_pdb)) = ({
        let mut g = PtGuard::lock();
        trees(&mut g)
            .iter()
            .find(|t| t.active && !t.is_detached() && t.gpu_id == gpu_id && t.pdb() == exp_pdb)
            .map(|t| (t.owner, t.token, t.gpu_minor, t.pdb()))
    }) else {
        return BlockServiced::Gone;
    };
    let first_va = window.wrapping_add((first_page as u64) * PAGE_4K);
    let table = ranges(&r);
    let Some((ri, i, found_page, block)) = find_live(table, owner, first_va) else {
        return BlockServiced::FallbackPerFault;
    };
    if block.window() != window || found_page != first_page {
        return BlockServiced::FallbackPerFault;
    }
    let Some(range) = table.as_slice().get(ri) else {
        return BlockServiced::FallbackPerFault;
    };
    let live_ok = match slot_view(range, i) {
        SlotView::Untouched => faulted.is_subset_of(&block.window_mask()),
        SlotView::Dead => false,
        SlotView::Live(b, _) => faulted.is_subset_of(&b.live_mask),
    };
    if !live_ok {
        return BlockServiced::FallbackPerFault;
    }
    let block_guard = BlockGuard::lock(owner, block.window());
    if is_slot_dead(range, i) {
        return BlockServiced::FallbackPerFault;
    }
    let Some((b, s5_opt)) = ensure_slot(range, i, &block) else {
        return if is_s5(range) {
            BlockServiced::Failed(-12)
        } else {
            BlockServiced::FallbackPerFault
        };
    };
    if let Some(s5) = s5_opt {
        let mix_pref_cpu = s5.policy.preferred_location == Some(ProcessorId::Cpu)
            && faulted.intersects(&s5.residency.gpu_resident)
            && !faulted.is_subset_of(&s5.residency.gpu_resident);
        let mix_acc_by = s5.policy.preferred_location != Some(ProcessorId::Gpu(gpu_minor))
            && s5.policy.accessed_by_mask().test(ProcessorId::Gpu(gpu_minor))
            && faulted.intersects(&s5.residency.cpu_resident)
            && !faulted.is_subset_of(&s5.residency.cpu_resident);
        if mix_pref_cpu || mix_acc_by {
            return BlockServiced::FallbackPerFault;
        }
        return match s5_service_fault_mask(
            &r,
            range,
            b,
            i,
            faulted,
            first_page,
            &block,
            token,
            gpu_id,
            gpu_minor,
            tree_pdb,
            access_mask,
            op,
            block_guard,
            batch,
        ) {
            Serviced::Mapped => BlockServiced::AllMapped,
            Serviced::Gone => BlockServiced::Gone,
            Serviced::Failed(e) => BlockServiced::Failed(e),
            Serviced::NotManaged => BlockServiced::FallbackPerFault,
        };
    }
    let _block = block_guard;
    let populated = b.populated();
    let complete = {
        let mut g = PtGuard::lock();
        let Some(tree) = live_tree_mut(&mut g, token, Some(exp_pdb)) else {
            return BlockServiced::Gone;
        };
        populated && block_complete(b, tree, &block)
    };
    let Some(steps) = mm::steps(mm::Need::GpuFault, range.lazy, populated, complete) else {
        return BlockServiced::FallbackPerFault;
    };
    if let Some(p) = steps.populate {
        if !populate_counted(b, &block, p, mm::Need::GpuFault) {
            return BlockServiced::FallbackPerFault;
        }
    }
    if !steps.map {
        return BlockServiced::AllMapped;
    }
    {
        let mut g = PtGuard::lock();
        let Some(tree) = live_tree_mut(&mut g, token, Some(exp_pdb)) else {
            return BlockServiced::Gone;
        };
        match map_block(b, tree, &block, true) {
            Ok(MapResult::NeedsMerge) => {
                if map_block(b, tree, &block, false).is_err() {
                    return BlockServiced::FallbackPerFault;
                }
            }
            Ok(_) => {}
            Err(_) => return BlockServiced::FallbackPerFault,
        }
    }
    match note_or_push_upgrade(batch, gpu_id, tree_pdb, None) {
        Ok(()) => {
            SERVICED_BLOCKS.fetch_add(1, Ordering::Relaxed);
            BlockServiced::AllMapped
        }
        Err(e) => BlockServiced::Failed(e),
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
        find_tree_mut(&mut g, token).map(|t| (t.owner, t.gpu_id, t.pdb()))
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
        let is_s5_range = is_s5(range);
        for i in 0..(range.nblocks as usize) {
            let SlotView::Live(b, _) = slot_view(range, i) else {
                continue;
            };
            let Some(block) = geo.block(i) else {
                continue;
            };
            // a block without backing (a lazy block never touched, stage S4b) has no translation to revoke;
            // in stage S5 a VRAM-only block may have VID PTEs without a CPU chunk (`!b.populated()`).
            if block.end < base || block.start >= end || b.live == 0 || (!is_s5_range && !b.populated()) {
                continue;
            }
            let mask = mm::closing_mask(&block, &b.live_mask, base, end);
            if mask.is_empty() {
                continue;
            }
            let _block = BlockGuard::lock(owner, block.window());
            if is_s5_range
                && let Some((_, Some(s5))) = slot_live_mut(range, i)
                && !s5.residency.gpu_mapped_vid.intersects(&mask)
                && !s5.residency.gpu_mapped_sys.intersects(&mask)
            {
                continue;
            }
            let mut over_unmapped = false;
            {
                let mut g = PtGuard::lock();
                let Some(tree) = find_tree_mut(&mut g, token) else {
                    return revoked;
                };
                if mm::unmap_window(tree, block.window(), &mask) == mm::UnmapResult::OverUnmapped {
                    PDE0_SPLIT_FAILURES.fetch_add(1, Ordering::Relaxed);
                    over_unmapped = true;
                }
            }
            revoked += 1;
            REVOKED_BLOCKS.fetch_add(1, Ordering::Relaxed);
            if pushed_only_invalidate(gpu_id, pdb, PteUpdate::Downgrade).is_err() {
                REVOKE_NOT_INVALIDATED.fetch_add(1, Ordering::Relaxed);
            } else if is_s5_range
                && let Some((_, Some(s5))) = slot_live_mut(range, i)
            {
                if over_unmapped {
                    s5.residency.gpu_mapped_vid.clear_all_in_place();
                    s5.residency.gpu_mapped_sys.clear_all_in_place();
                } else {
                    s5.residency.apply_revoke_all_gpu(&mask);
                }
            }
        }
    }
    revoked
}

// ---------------------------------------------------------------------------------------------------------------
// Stage S5 (`uvm_managed=3`): VRAM residency, UvmPmmPool + refill/release work, CE migration & teardown executor
// ---------------------------------------------------------------------------------------------------------------

/// Per-block S5/S6 state allocated alongside [`BlockBacking`] only for lazy `uvm_managed=3|4` ranges (`range.s5`).
/// Always initialized in place via [`init_s5_block`] (never constructed on the kernel stack).
pub(super) struct S5Block {
    pub(super) residency: mm::BlockResidency,
    pub(super) prefetch: mm::BlockPrefetchInfo,
    pub(super) policy: ManagedPolicy,
    /// Stage S6 (`uvm_managed=4`): per-block thrashing detection & mitigation state (`uvm_perf_thrashing.c`).
    pub(super) thrashing: mm::BlockThrashingState,
    /// Stage S6 (`uvm_managed=4`): index in `VramPoolState`'s LRU table (`mm::VRAM_LRU_NONE` when untracked).
    pub(super) lru_slot: u32,
    /// UVM minor index (`ProcessorId::Gpu(minor)`) of the GPU holding `residency.vram_chunk`.
    pub(super) vram_gpu_minor: u8,
    /// GPU id whose `UvmCh` executed `residency.last_ce_payload` (valid when `last_ce_payload != 0`).
    pub(super) last_ce_gpu_id: u32,
    /// `ga10x_uvmch::LIVE_BUILD` generation matching `residency.last_ce_payload` (0 when none pending).
    pub(super) last_ce_build: u64,
}

/// Initializes one `kvzalloc`'d [`S5Block`] in place without building a stack temporary.
unsafe fn init_s5_block(p: *mut S5Block, policy: &ManagedPolicy) {
    unsafe {
        let r = ptr::addr_of_mut!((*p).residency);
        ptr::write(ptr::addr_of_mut!((*r).vram_chunk), None);
        ptr::write(ptr::addr_of_mut!((*r).has_cpu_chunk), false);
        ptr::write(ptr::addr_of_mut!((*r).cpu_chunk_order9), false);
        ptr::write(ptr::addr_of_mut!((*r).lost_on_session_stop), false);
        ptr::write(ptr::addr_of_mut!((*r).unquiesced_session_fence), false);
        ptr::write(ptr::addr_of_mut!((*r).last_ce_payload), 0);
        ptr::write(ptr::addr_of_mut!((*r).last_ce_session), 0);
        let pf = ptr::addr_of_mut!((*p).prefetch);
        ptr::write(ptr::addr_of_mut!((*pf).last_migration_proc), None);
        ptr::write(ptr::addr_of_mut!((*pf).fault_migrations_to_last_proc), 0);
        ptr::write(ptr::addr_of_mut!((*p).policy), *policy);
        let th = ptr::addr_of_mut!((*p).thrashing);
        ptr::write(ptr::addr_of_mut!((*th).last_event_ns), 0);
        ptr::write(ptr::addr_of_mut!((*th).last_thrashing_ns), 0);
        ptr::write(ptr::addr_of_mut!((*th).pin_deadline_ns), 0);
        ptr::write(ptr::addr_of_mut!((*th).last_processor), None);
        ptr::write(ptr::addr_of_mut!((*th).pinned_residency), None);
        ptr::write(
            ptr::addr_of_mut!((*th).thrashing_processors),
            mm::ProcessorMask(0),
        );
        ptr::write(ptr::addr_of_mut!((*th).consecutive_events), 0);
        ptr::write(ptr::addr_of_mut!((*th).reset_count), 0);
        ptr::write(ptr::addr_of_mut!((*th).pinned), false);
        ptr::write(ptr::addr_of_mut!((*p).lru_slot), mm::VRAM_LRU_NONE);
        ptr::write(ptr::addr_of_mut!((*p).vram_gpu_minor), 0);
        ptr::write(ptr::addr_of_mut!((*p).last_ce_gpu_id), 0);
        ptr::write(ptr::addr_of_mut!((*p).last_ce_build), 0);
    }
}

// s5_of / s5_mut replaced by slot_view / slot_live_mut / ensure_slot helpers above.

/// Heap-allocated per-block-mutex scratch buffer keeping `PlanMasks` (512 B), `MigrationPlan` (<= 256 B), working
/// `PageMask`s, and 512-entry CPU DMA address table strictly off the kernel stack (`largest_stack <= 1024`).
/// Indexed by `BlockGuard.0` (`0..64`) under `ManagedRead`, or slot `0` exclusively under `ManagedWrite`.
struct S5Scratch {
    masks: mm::PlanMasks,
    plan: mm::MigrationPlan,
    target: PageMask,
    faulted: PageMask,
    prefetch: PageMask,
    dma_addrs: [u64; PAGES_PER_BLOCK],
}

const S5_SCRATCH_SLOTS: usize = 64;
static S5_SCRATCH: AtomicPtr<S5Scratch> = AtomicPtr::new(ptr::null_mut());

unsafe fn init_s5_scratch(p: *mut S5Scratch) {
    unsafe {
        ptr::write(
            ptr::addr_of_mut!((*p).plan),
            mm::MigrationPlan::empty(mm::PlanOutcome::NoOp),
        );
    }
}

/// Returns the scratch slot exclusively owned by `block_guard` (0..64).
fn scratch_for_block<'a>(block_guard: &'a BlockGuard) -> Option<&'a mut S5Scratch> {
    let base = S5_SCRATCH.load(Ordering::Acquire);
    if base.is_null() {
        return None;
    }
    let idx = (block_guard.0 as usize) % S5_SCRATCH_SLOTS;
    Some(unsafe { &mut *base.add(idx) })
}

/// Returns scratch slot 0 for a caller that exclusively holds `managed_sem` for writing.
fn scratch_for_writer_raw() -> Option<&'static mut S5Scratch> {
    let base = S5_SCRATCH.load(Ordering::Acquire);
    if base.is_null() {
        return None;
    }
    Some(unsafe { &mut *base })
}

/// Capacity of the pending VRAM chunk release/quarantine ring (16384 * 2 MiB = 32 GiB).
const PENDING_CHUNK_CAP: usize = 16384;
const PENDING_QUARANTINE_BIT: u32 = 1 << 31;
const PENDING_SLAB_MASK: u32 = !PENDING_QUARANTINE_BIT;

#[derive(Clone, Copy)]
struct PendingChunk {
    gpu_id: u32,
    slab_and_flags: u32,
}

/// Per-GPU `UvmPmmPool`, pending release/quarantine ring, and stage S6 LRU eviction table, protected exclusively
/// by `VramPoolGuard` (`lock_order::Lock::VramPool`, rank 10 — process/WQ leaf spinlock, never hardirq, never taken
/// under `PtGuard`).
struct VramPoolState {
    active: bool,
    gpu_id: u32,
    pool: mm::UvmPmmPool,
    pending_buf: *mut PendingChunk,
    pending_head: u32,
    pending_len: u32,
    /// Stage S6 (`uvm_managed=4`): O(1)-initialized LRU eviction header + heap-allocated `VRAM_LRU_CAP` backing.
    lru: mm::VramLruHeader,
    lru_buf: *mut mm::VramLruEntry,
    /// True after a physical RM `uvm_vram_grant_2m_locked` OOM until a chunk is released (allows S6 eviction even
    /// when `total_held < cap_chunks` if physical VRAM is exhausted).
    rm_oom: bool,
    /// Since when GPU faults find no chunk though RM has some. 0: none waits for the refill work.
    dry_since_ns: u64,
}

/// How long a GPU fault waits for the refill work ([`EmptyPool::Wait`]). Another program can hold the RM API node's lock
/// for 70 ms: an allocation of 4 GiB waits that long until the memory is zeroed. There has to be an end, because a call
/// with that lock may wait for a channel that does not stop before its faults are served.
const VRAM_WAIT_NS: u64 = 200_000_000;

/// The file of which a channel is being stopped, 0 if none is ([`ChannelStopGuard`]).
static STOPPING_FILE: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
pub(super) static LAST_STOPPING_FILE: AtomicUsize = AtomicUsize::new(0);

/// For as long as a channel of a file is being stopped. The stop holds the RM API node's lock and waits in GSP-RM until
/// the channel is idle, so the kernels it still runs have to come to an end. If their faults waited for the refill work
/// ([`EmptyPool::Wait`]), which needs that lock, each side would wait for the other one until [`VRAM_WAIT_NS`] or
/// GSP-RM's time is over, and all RM calls with them. That lock is why one file at a time is enough.
pub(super) struct ChannelStopGuard(());

impl ChannelStopGuard {
    pub(super) fn new(file: usize) -> Self {
        STOPPING_FILE.store(file, Ordering::Release);
        #[cfg(test)]
        LAST_STOPPING_FILE.store(file, Ordering::Relaxed);
        Self(())
    }

    /// Whether a GPU fault in memory of this file may wait for the refill work.
    pub(super) fn lets_wait(file: usize) -> bool {
        STOPPING_FILE.load(Ordering::Acquire) != file
    }
}

impl Drop for ChannelStopGuard {
    fn drop(&mut self) {
        STOPPING_FILE.store(0, Ordering::Release);
    }
}

/// What a block does that needs a chunk while the pool is empty ([`VramPoolState::when_empty`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum EmptyPool {
    /// RM is asked for chunks, then the block goes on.
    Grow,
    /// The fault is replayed without a PTE, and so comes again.
    Wait,
    /// Another block gives up its chunk.
    Evict,
    /// It is mapped from system memory.
    Sysmem,
}

impl EmptyPool {
    /// With what the block is left for now. None: it goes on without a chunk.
    fn outcome(self) -> Option<S5ExecOutcome> {
        match self {
            EmptyPool::Grow => Some(S5ExecOutcome::NeedChunk),
            EmptyPool::Wait => Some(S5ExecOutcome::Later),
            EmptyPool::Evict => Some(S5ExecOutcome::NeedEvict),
            EmptyPool::Sysmem => None,
        }
    }
}

impl VramPoolState {
    /// What to do while the pool is empty, in stock's order (`block_alloc_gpu_chunk`, uvm_va_block.c:1960-1988): memory
    /// that is still free first, then the memory of other blocks. Only a migrate can ask RM (`can_grow`). The fault
    /// service must not take the RM API lock and leaves that to the refill work. In stock it waits in the call to PMA.
    /// Without `can_wait` ([`ChannelStopGuard::lets_wait`]) it does not wait for that work either.
    fn when_empty(&mut self, can_grow: bool, can_wait: bool, can_evict: bool) -> EmptyPool {
        if self.pool.needs_refill() && !self.rm_oom {
            if can_grow {
                EmptyPool::Grow
            } else if can_wait && self.refill_comes() {
                EmptyPool::Wait
            } else {
                EmptyPool::Sysmem
            }
        } else {
            // the refill work brings none: a later shortage has its own time
            self.dry_since_ns = 0;
            if can_evict && self.pool.is_ready() && self.lru.evictable_count() > 0 {
                EmptyPool::Evict
            } else {
                EmptyPool::Sysmem
            }
        }
    }

    /// Starts the refill work if need be. False: the faults have waited too long for it already.
    #[cfg(not(nv_rs_edu_guest))]
    fn refill_comes(&mut self) -> bool {
        if self.pool.try_arm_refill() {
            unsafe { nv_rs_uvm_r620_vram_refill_kick_locked() };
        }
        let now_ns = unsafe { nv_rs_clock_monotonic_ns() };
        if self.dry_since_ns == 0 {
            self.dry_since_ns = now_ns;
        }
        now_ns.saturating_sub(self.dry_since_ns) < VRAM_WAIT_NS
    }

    #[cfg(nv_rs_edu_guest)]
    fn refill_comes(&mut self) -> bool {
        false
    }

    const fn new() -> Self {
        Self {
            active: false,
            gpu_id: 0,
            pool: mm::UvmPmmPool::new(4096),
            pending_buf: ptr::null_mut(),
            pending_head: 0,
            pending_len: 0,
            lru: mm::VramLruHeader::new(),
            lru_buf: ptr::null_mut(),
            rm_oom: false,
            dry_since_ns: 0,
        }
    }

    fn lru_register(
        &mut self,
        chunk: mm::VramChunk,
        owner: usize,
        block_start: u64,
        pinned: bool,
    ) -> u32 {
        if self.lru_buf.is_null() {
            return mm::VRAM_LRU_NONE;
        }
        let entries = unsafe { slice::from_raw_parts_mut(self.lru_buf, mm::VRAM_LRU_CAP) };
        self.lru
            .register(entries, chunk, owner as u64, block_start, pinned)
            .unwrap_or(mm::VRAM_LRU_NONE)
    }

    fn lru_pin(&mut self, slot: u32, slab_id: u32) -> bool {
        if slot == mm::VRAM_LRU_NONE || self.lru_buf.is_null() {
            return false;
        }
        let entries = unsafe { slice::from_raw_parts_mut(self.lru_buf, mm::VRAM_LRU_CAP) };
        self.lru.pin(entries, slot, slab_id)
    }

    fn lru_unpin(&mut self, slot: u32, slab_id: u32, mark_unused: bool) -> bool {
        if slot == mm::VRAM_LRU_NONE || self.lru_buf.is_null() {
            return false;
        }
        let entries = unsafe { slice::from_raw_parts_mut(self.lru_buf, mm::VRAM_LRU_CAP) };
        self.lru.unpin(entries, slot, slab_id, mark_unused)
    }

    fn lru_mark_unused(&mut self, slot: u32, slab_id: u32) -> bool {
        if slot == mm::VRAM_LRU_NONE || self.lru_buf.is_null() {
            return false;
        }
        let entries = unsafe { slice::from_raw_parts_mut(self.lru_buf, mm::VRAM_LRU_CAP) };
        self.lru.mark_unused(entries, slot, slab_id)
    }

    fn lru_begin_eviction_pass(&mut self) -> mm::EvictionPass {
        if self.lru_buf.is_null() {
            return mm::EvictionPass::NONE;
        }
        let entries = unsafe { slice::from_raw_parts_mut(self.lru_buf, mm::VRAM_LRU_CAP) };
        self.lru.begin_eviction_pass(entries)
    }

    fn lru_pick_victim_for_pass(
        &mut self,
        gpu_id: u32,
        exclude: Option<(u64, u64)>,
        pass: mm::EvictionPass,
    ) -> Option<mm::VramLruCandidate> {
        if self.lru_buf.is_null() {
            return None;
        }
        let entries = unsafe { slice::from_raw_parts_mut(self.lru_buf, mm::VRAM_LRU_CAP) };
        self.lru.pick_victim_for_pass(entries, gpu_id, exclude, pass)
    }

    fn lru_finish_eviction_reclaimed(&mut self, slot: u32, slab_id: u32, reservation: u64) -> bool {
        if slot == mm::VRAM_LRU_NONE || self.lru_buf.is_null() {
            return false;
        }
        let entries = unsafe { slice::from_raw_parts_mut(self.lru_buf, mm::VRAM_LRU_CAP) };
        self.lru
            .finish_eviction_reclaimed(entries, slot, slab_id, reservation)
    }

    fn lru_abort_eviction_for_pass(
        &mut self,
        slot: u32,
        slab_id: u32,
        reservation: u64,
        move_to_tail: bool,
        pass: mm::EvictionPass,
    ) -> bool {
        if slot == mm::VRAM_LRU_NONE || self.lru_buf.is_null() {
            return false;
        }
        let entries = unsafe { slice::from_raw_parts_mut(self.lru_buf, mm::VRAM_LRU_CAP) };
        self.lru
            .abort_eviction_for_pass(entries, slot, slab_id, reservation, move_to_tail, pass)
    }

    fn lru_unregister(&mut self, slot: u32, slab_id: u32, quarantine: bool) -> bool {
        if slot == mm::VRAM_LRU_NONE || self.lru_buf.is_null() {
            return false;
        }
        let entries = unsafe { slice::from_raw_parts_mut(self.lru_buf, mm::VRAM_LRU_CAP) };
        self.lru.unregister(entries, slot, slab_id, quarantine)
    }

    fn push_pending(&mut self, gpu_id: u32, slab_id: u32, quarantine: bool) -> bool {
        if self.pending_buf.is_null() || (self.pending_len as usize) >= PENDING_CHUNK_CAP {
            return false;
        }
        let tail = ((self.pending_head as usize) + (self.pending_len as usize)) % PENDING_CHUNK_CAP;
        let slab_and_flags = (slab_id & PENDING_SLAB_MASK)
            | if quarantine { PENDING_QUARANTINE_BIT } else { 0 };
        unsafe {
            ptr::write(
                self.pending_buf.add(tail),
                PendingChunk {
                    gpu_id,
                    slab_and_flags,
                },
            );
        }
        self.pending_len += 1;
        true
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn peek_pending_gpu(&self) -> Option<u32> {
        if self.pending_buf.is_null() || self.pending_len == 0 {
            return None;
        }
        let idx = self.pending_head as usize;
        Some(unsafe { ptr::read(self.pending_buf.add(idx)).gpu_id })
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn pop_pending(&mut self) -> Option<(u32, u32, bool)> {
        if self.pending_buf.is_null() || self.pending_len == 0 {
            return None;
        }
        let idx = self.pending_head as usize;
        let item = unsafe { ptr::read(self.pending_buf.add(idx)) };
        self.pending_head = ((idx + 1) % PENDING_CHUNK_CAP) as u32;
        self.pending_len -= 1;
        let slab_id = item.slab_and_flags & PENDING_SLAB_MASK;
        let quarantine = (item.slab_and_flags & PENDING_QUARANTINE_BIT) != 0;
        Some((item.gpu_id, slab_id, quarantine))
    }

    /// Takes the chunks freed first, as many as `out` holds and all of one GPU; how many it took.
    #[cfg(not(nv_rs_edu_guest))]
    fn pop_pending_into(&mut self, out: &mut [(u32, u32, bool)]) -> usize {
        let gpu = self.peek_pending_gpu();
        let mut n = 0usize;
        while n < out.len()
            && self.peek_pending_gpu() == gpu
            && let Some(item) = self.pop_pending()
        {
            out[n] = item;
            n += 1;
        }
        n
    }

    /// Whether the pool has room for the chunk freed first.
    #[cfg(not(nv_rs_edu_guest))]
    fn pool_misses_next_pending(&self) -> bool {
        self.active
            && self.peek_pending_gpu() == Some(self.gpu_id)
            && self.pool.refill_budget() > 0
    }

    /// Takes free chunks out of the pool for RM, as many as `out` holds, each noted as `entry`; how many it took.
    #[cfg(not(nv_rs_edu_guest))]
    fn take_free_into<T>(&mut self, out: &mut [T], entry: impl Fn(mm::VramChunk) -> T) -> usize {
        let mut n = 0usize;
        while n < out.len()
            && let Some(chunk) = self.pool.take_free()
        {
            out[n] = entry(chunk);
            n += 1;
        }
        n
    }

    /// Whether the refill work has more to do. `grants`: RM still has chunks. If not, a pool that runs low starts it
    /// again. Chunks that the pool still keeps for a while start it again later.
    #[cfg(not(nv_rs_edu_guest))]
    fn refill_work_left(&mut self, grants: bool, now_ns: u64) -> bool {
        let left = self.pending_len > 0
            || (self.active
                && (self.pool.excess_due(now_ns) > 0 || (grants && self.pool.refill_budget() > 0)));
        if !left {
            self.pool.finish_refill();
            if self.active && self.pool.excess() > 0 {
                unsafe { nv_rs_uvm_r620_vram_refill_kick_deferred_locked() };
            }
        }
        left
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn upgrade_pending_to_quarantine(&mut self, gpu_id: u32) {
        if self.pending_buf.is_null() {
            return;
        }
        for off in 0..(self.pending_len as usize) {
            let idx = ((self.pending_head as usize) + off) % PENDING_CHUNK_CAP;
            unsafe {
                let p = self.pending_buf.add(idx);
                if (*p).gpu_id == gpu_id {
                    (*p).slab_and_flags |= PENDING_QUARANTINE_BIT;
                }
            }
        }
    }

    /// Removes up to `limit` entries matching `gpu_id` in FIFO order, passing each removed
    /// `(slab_id, quarantine)` to `on_pop`, and compacts all remaining entries in place.
    #[cfg(not(nv_rs_edu_guest))]
    fn take_pending_for_gpu<F: FnMut(u32, bool)>(
        &mut self,
        gpu_id: u32,
        limit: usize,
        mut on_pop: F,
    ) -> usize {
        if self.pending_buf.is_null() || self.pending_len == 0 || limit == 0 {
            return 0;
        }
        let mut taken = 0usize;
        let mut kept = 0u32;
        let total = self.pending_len as usize;
        let old_head = self.pending_head as usize;
        for off in 0..total {
            let src = (old_head + off) % PENDING_CHUNK_CAP;
            let item = unsafe { ptr::read(self.pending_buf.add(src)) };
            if item.gpu_id == gpu_id && taken < limit {
                let slab_id = item.slab_and_flags & PENDING_SLAB_MASK;
                let quarantine = (item.slab_and_flags & PENDING_QUARANTINE_BIT) != 0;
                on_pop(slab_id, quarantine);
                taken += 1;
            } else {
                let dst = (old_head + kept as usize) % PENDING_CHUNK_CAP;
                unsafe { ptr::write(self.pending_buf.add(dst), item) };
                kept += 1;
            }
        }
        self.pending_len = kept;
        if kept == 0 {
            self.pending_head = 0;
        }
        taken
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn pop_pending_for_gpu(&mut self, gpu_id: u32, out: &mut [(u32, bool)]) -> usize {
        let mut n = 0usize;
        self.take_pending_for_gpu(gpu_id, out.len(), |slab_id, quarantine| {
            out[n] = (slab_id, quarantine);
            n += 1;
        })
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn clear_pending_for_gpu(&mut self, gpu_id: u32) {
        let _ = self.take_pending_for_gpu(gpu_id, usize::MAX, |_, _| {});
    }
}

static mut VRAM_POOL: VramPoolState = VramPoolState::new();

/// The sole accessor for [`VRAM_POOL`], requiring [`VramPoolGuard`] (verified by `uvm_lock_guards.rs`).
fn vram_pool(_g: &mut VramPoolGuard) -> &mut VramPoolState {
    unsafe { &mut *ptr::addr_of_mut!(VRAM_POOL) }
}

/// Ensures the heap-allocated `pending_buf` for [`VRAM_POOL`] exists (allocated outside the spinlock!).
fn ensure_pending_buf() -> bool {
    let already = {
        let mut g = VramPoolGuard::lock();
        !vram_pool(&mut g).pending_buf.is_null()
    };
    if already {
        return true;
    }
    let fresh = unsafe { nv_rs_uvm_kvzalloc(PENDING_CHUNK_CAP * mem::size_of::<PendingChunk>()) }
        .cast::<PendingChunk>();
    if fresh.is_null() {
        return false;
    }
    let drop_buf = {
        let mut g = VramPoolGuard::lock();
        let st = vram_pool(&mut g);
        if st.pending_buf.is_null() {
            st.pending_buf = fresh;
            ptr::null_mut()
        } else {
            fresh
        }
    };
    if !drop_buf.is_null() {
        unsafe { nv_rs_uvm_kvfree(drop_buf.cast()) };
    }
    true
}

/// Ensures the heap-allocated `lru_buf` for S6 LRU tracking exists (allocated outside the spinlock!).
fn ensure_lru_buf() -> bool {
    let already = {
        let mut g = VramPoolGuard::lock();
        !vram_pool(&mut g).lru_buf.is_null()
    };
    if already {
        return true;
    }
    let fresh = unsafe { nv_rs_uvm_kvzalloc(mm::VRAM_LRU_CAP * mem::size_of::<mm::VramLruEntry>()) }
        .cast::<mm::VramLruEntry>();
    if fresh.is_null() {
        return false;
    }
    let drop_buf = {
        let mut g = VramPoolGuard::lock();
        let st = vram_pool(&mut g);
        if st.lru_buf.is_null() {
            st.lru_buf = fresh;
            ptr::null_mut()
        } else {
            fresh
        }
    };
    if !drop_buf.is_null() {
        unsafe { nv_rs_uvm_kvfree(drop_buf.cast()) };
    }
    true
}

/// Ensures the 64-slot [`S5_SCRATCH`] array, pending VRAM chunk ring, and (in mode 4) S6 LRU table exist (caller
/// holds `ManagedWrite`).
fn ensure_s5_scratch_and_pending() -> bool {
    if S5_SCRATCH.load(Ordering::Acquire).is_null() {
        let mem = unsafe { nv_rs_uvm_kvzalloc(S5_SCRATCH_SLOTS * mem::size_of::<S5Scratch>()) }
            .cast::<S5Scratch>();
        if mem.is_null() {
            return false;
        }
        for i in 0..S5_SCRATCH_SLOTS {
            unsafe { init_s5_scratch(mem.add(i)) };
        }
        S5_SCRATCH.store(mem, Ordering::Release);
    }
    if !ensure_pending_buf() {
        return false;
    }
    if mm::is_evict_mode(mode()) && !ensure_lru_buf() {
        return false;
    }
    true
}

/// Frees S5/S6 heap buffers during `nv_rs_uvm_node_cleanup` after refill work has been stopped.
pub(super) fn s5_module_exit() {
    let scratch = S5_SCRATCH.swap(ptr::null_mut(), Ordering::AcqRel);
    if !scratch.is_null() {
        unsafe { nv_rs_uvm_kvfree(scratch.cast()) };
    }
    let (pending, lru_buf) = {
        let mut g = VramPoolGuard::lock();
        let st = vram_pool(&mut g);
        st.active = false;
        st.pool.forget_ranges();
        st.rm_oom = false;
        st.pending_head = 0;
        st.pending_len = 0;
        st.lru.init_in_place();
        let p = st.pending_buf;
        st.pending_buf = ptr::null_mut();
        let l = st.lru_buf;
        st.lru_buf = ptr::null_mut();
        (p, l)
    };
    if !pending.is_null() {
        unsafe { nv_rs_uvm_kvfree(pending.cast()) };
    }
    if !lru_buf.is_null() {
        unsafe { nv_rs_uvm_kvfree(lru_buf.cast()) };
    }
}

/// Pending-ring high-water threshold above which normal deferred frees escalate to an immediate
/// refill/release kick so burst frees never overflow `pending_buf`.
const PENDING_PRESSURE_THRESHOLD: usize = PENDING_CHUNK_CAP - 128;

/// Enqueues an in-use VRAM chunk for RM release or permanent quarantine under `VramPoolGuard`, unregisters its S6 LRU
/// slot if tracked, and kicks the worker (deferred on normal release below ring pressure; immediate on quarantine, ring
/// pressure, or if the pool runs low and wants the chunk). Never takes any RM lock inline.
fn release_or_quarantine_vram_chunk_with_lru(
    chunk: mm::VramChunk,
    lru_slot: Option<&mut u32>,
    flush: FlushOutcome,
) {
    let mut g = VramPoolGuard::lock();
    let st = vram_pool(&mut g);
    let action = st.pool.release_in_use_chunk(chunk, flush);
    let quarantine = matches!(action, mm::ChunkReleaseAction::QuarantineForever);
    if let Some(slot_ref) = lru_slot
        && *slot_ref != mm::VRAM_LRU_NONE
        && !matches!(action, mm::ChunkReleaseAction::DeferUntilFlush)
    {
        let _ = st.lru_unregister(*slot_ref, chunk.slab_id, quarantine);
        *slot_ref = mm::VRAM_LRU_NONE;
    }
    match action {
        mm::ChunkReleaseAction::ReleaseToRm(c) => {
            let _ = st.push_pending(c.gpu_id, c.slab_id, false);
            let wanted = st.active && st.gpu_id == c.gpu_id && st.pool.try_arm_refill();
            if wanted || (st.pending_len as usize) >= PENDING_PRESSURE_THRESHOLD {
                unsafe { nv_rs_uvm_r620_vram_refill_kick_locked() };
            } else {
                unsafe { nv_rs_uvm_r620_vram_refill_kick_deferred_locked() };
            }
        }
        mm::ChunkReleaseAction::QuarantineForever => {
            S5_QUARANTINED.fetch_add(1, Ordering::Relaxed);
            let _ = st.push_pending(chunk.gpu_id, chunk.slab_id, true);
            unsafe { nv_rs_uvm_r620_vram_refill_kick_locked() };
        }
        mm::ChunkReleaseAction::DeferUntilFlush => {}
    }
}

/// RM VRAM OOM hook (`gpu::grant_client_video`, caller already holds `RmapiNode` lock rank 0):
/// pops up to `out.len()` deferred pending-release slabs for `gpu_id` under strict leaf
/// `VramPoolGuard` (rank 10) only, never taking RM or UVM locks.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(super) fn drain_pending_for_oom(gpu_id: u32, out: &mut [(u32, bool)]) -> usize {
    if out.is_empty() {
        return 0;
    }
    let mut g = VramPoolGuard::lock();
    vram_pool(&mut g).pop_pending_for_gpu(gpu_id, out)
}

/// RM VRAM OOM hook, like [`drain_pending_for_oom`]: free chunks of the pool. A new allocation of a program goes before
/// what the pool only keeps ready. In stock too: PMA takes unpinned chunks back from UVM, free ones first
/// (`uvm_pmm_gpu_pma_evict_pages`, `pick_root_chunk_to_evict`). None if there are fewer than `least`. RM has no memory
/// left then (`rm_oom`), so a block that finds the pool empty takes the chunk of another one instead of staying in system
/// memory.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(super) fn take_free_for_oom(gpu_id: u32, least: usize, out: &mut [(u32, bool)]) -> usize {
    let mut g = VramPoolGuard::lock();
    let st = vram_pool(&mut g);
    if !st.active || st.gpu_id != gpu_id || st.pool.free_count() < least {
        return 0;
    }
    let n = st.take_free_into(out, |c| (c.slab_id, false));
    st.rm_oom |= n > 0;
    n
}

/// RM hook: RM had no memory left for the pool, and now some was freed, or the chunks it took did not help. The refill
/// work asks for chunks as soon as the caller gives up the RM API node's lock. Otherwise GPU faults would evict blocks, or
/// leave them in system memory, beside free video memory. `rm_oom` stays until RM has given one, because the pool is empty
/// that long.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(super) fn note_video_free(gpu_id: u32) {
    let mut g = VramPoolGuard::lock();
    let st = vram_pool(&mut g);
    if st.active && st.gpu_id == gpu_id && st.rm_oom && st.pool.try_arm_refill() {
        unsafe { nv_rs_uvm_r620_vram_refill_kick_locked() };
    }
}

/// RM VRAM OOM hook: clears `rm_oom` after RM has reclaimed deferred pending slabs for `gpu_id`
/// under strict leaf `VramPoolGuard` (rank 10) only.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(super) fn note_pending_released_for_oom(gpu_id: u32) {
    let mut g = VramPoolGuard::lock();
    let st = vram_pool(&mut g);
    if st.active && st.gpu_id == gpu_id {
        st.rm_oom = false;
    }
}

/// Enqueues an untracked in-use VRAM chunk for RM release or permanent quarantine under `VramPoolGuard`.
fn release_or_quarantine_vram_chunk(chunk: mm::VramChunk, flush: FlushOutcome) {
    release_or_quarantine_vram_chunk_with_lru(chunk, None, flush);
}

/// Grants one 2 MiB VRAM chunk under `nv_rs_rmapi_node_lock()` and pushes it into `gpu_id`'s `UvmPmmPool`.
/// Returns `Ok(true)` if pushed, `Ok(false)` if the pool became invalid/full/stopped concurrently, or `Err(())`
/// if RM refused the grant (`rm_oom` set; any grant clears it).
#[cfg(not(nv_rs_edu_guest))]
fn try_grant_and_push_chunk(gpu_id: u32) -> Result<bool, ()> {
    let granted = unsafe { rmapi_node::uvm_vram_grant_2m_locked(gpu_id) };
    #[cfg(test)]
    let granted = r13_tests::vram_grant_override().unwrap_or(granted);
    match granted {
        Ok((slab_id, phys_base)) => {
            let chunk = mm::VramChunk::new(gpu_id, slab_id, phys_base);
            let pushed = {
                let mut g = VramPoolGuard::lock();
                let st = vram_pool(&mut g);
                let ours = st.active && st.gpu_id == gpu_id;
                if ours {
                    st.rm_oom = false;
                }
                ours && st.pool.push_refilled(chunk).is_ok()
            };
            if pushed {
                S5_POOL_GRANTS.fetch_add(1, Ordering::Relaxed);
                Ok(true)
            } else {
                // Pool became invalid/full/stopped concurrently: release untouched chunk back immediately.
                let _ = unsafe { rmapi_node::uvm_vram_release_2m_locked(gpu_id, slab_id, false) };
                Ok(false)
            }
        }
        Err(_) => {
            S5_REFILL_FAILED.fetch_add(1, Ordering::Relaxed);
            {
                let mut g = VramPoolGuard::lock();
                vram_pool(&mut g).rm_oom = true;
            }
            Err(())
        }
    }
}

/// Stage S5 synchronous pool prefill under `nv_rs_rmapi_node_lock`: until the pool has `want` chunks or its low water
/// mark, with at most `want` grants. At fault-buffer registration (`uvm_r620::gpu_retained`) it makes the very first GPU
/// fault hit a warm `UvmPmmPool` with zero empty fallbacks; a migrate gets its next chunks here ([`EmptyPool::Grow`]),
/// because the refill work may wait for the lock the migrate holds.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(super) fn vram_pool_prefill_locked(gpu_id: u32, want: usize) {
    for _ in 0..want {
        let should_grant = {
            let mut g = VramPoolGuard::lock();
            let st = vram_pool(&mut g);
            st.active
                && st.gpu_id == gpu_id
                && !st.rm_oom
                && st.pool.needs_refill()
                && st.pool.free_count() < want
        };
        if !should_grant {
            break;
        }
        match try_grant_and_push_chunk(gpu_id) {
            Ok(true) => {}
            Ok(false) | Err(()) => break,
        }
    }
    let mut g = VramPoolGuard::lock();
    let st = vram_pool(&mut g);
    if st.active && st.gpu_id == gpu_id && !st.rm_oom && st.pool.try_arm_refill() {
        unsafe { nv_rs_uvm_r620_vram_refill_kick_locked() };
    }
}

#[cfg(nv_rs_edu_guest)]
pub(super) fn vram_pool_prefill_locked(_gpu_id: u32, _want: usize) {}

/// A range of `blocks` blocks that can be in video memory was created. Its first GPU faults find the chunks the pool always
/// has, and the refill work brings those it needs now. The caller holds `managed_sem` and maybe `mmap_lock`, so it must not
/// take the RM API node's lock.
fn vram_pool_range_added(blocks: u32) {
    let mut g = VramPoolGuard::lock();
    let st = vram_pool(&mut g);
    st.pool.add_range(blocks);
    if st.active && st.pool.try_arm_refill() {
        unsafe { nv_rs_uvm_r620_vram_refill_kick_locked() };
    }
}

/// Such a range is gone. The refill work gives RM the free chunks back that the other ranges do not need, but later
/// ([`mm::VRAM_POOL_KEEP_NS`]).
fn vram_pool_range_gone(blocks: u32) {
    let now_ns = unsafe { nv_rs_clock_monotonic_ns() };
    let mut g = VramPoolGuard::lock();
    let st = vram_pool(&mut g);
    st.pool.drop_range(blocks, now_ns);
    if st.active && st.pool.excess() > 0 {
        unsafe { nv_rs_uvm_r620_vram_refill_kick_deferred_locked() };
    }
}

/// Before a migrate: RM refused the last chunk it was asked for, but its memory may have been freed since. Asks for one,
/// so that `rm_oom` holds for this call. False: the caller has to come back with `nv_rs_rmapi_node_lock` for that.
#[cfg(not(nv_rs_edu_guest))]
pub(super) fn vram_pool_recheck_oom(gpu_id: u32) -> bool {
    let oom = {
        let mut g = VramPoolGuard::lock();
        let st = vram_pool(&mut g);
        st.active && st.gpu_id == gpu_id && st.rm_oom
    };
    if oom && rmapi_lock_held() {
        let _ = try_grant_and_push_chunk(gpu_id);
    }
    !oom || rmapi_lock_held()
}

#[cfg(nv_rs_edu_guest)]
pub(super) fn vram_pool_recheck_oom(_gpu_id: u32) -> bool {
    true
}

/// Off-stack scratch for `vram_refill_run` and `vram_pool_last_release` (all callers hold
/// `nv_rs_rmapi_node_lock()`, keeping kernel stack frames well below 1,024 bytes).
#[cfg(not(nv_rs_edu_guest))]
const VRAM_REFILL_BATCH_LIMIT: usize = rmapi_node::UVM_VRAM_BATCH_CAP;
#[cfg(not(nv_rs_edu_guest))]
static mut VRAM_REFILL_POPPED: [(u32, u32, bool); VRAM_REFILL_BATCH_LIMIT] =
    [(0, 0, false); VRAM_REFILL_BATCH_LIMIT];
#[cfg(not(nv_rs_edu_guest))]
static mut VRAM_REFILL_SLABS: [u32; VRAM_REFILL_BATCH_LIMIT] = [0; VRAM_REFILL_BATCH_LIMIT];
/// The most chunks `vram_refill_run` frees, and the most it then takes from RM, per hold of `nv_rs_rmapi_node_lock()`.
/// The RM calls of all programs wait for a hold; this one is about as long as zeroing one chunk.
#[cfg(not(nv_rs_edu_guest))]
const VRAM_REFILL_HOLD: usize = 16;
/// Where the lock was busy for longer than this, a hold takes all chunks the pool wants, about 0.5 ms: with a few per hold
/// the GPU faults would wait for the other calls again and again.
#[cfg(not(nv_rs_edu_guest))]
const VRAM_REFILL_BUSY_NS: u64 = 1_000_000;

/// Releases or quarantines a slice of popped `(gpu_id, slab_id, quarantine)` entries under
/// `nv_rs_rmapi_node_lock()`, batching consecutive same-GPU non-quarantined entries into a
/// single coalesced CE scrub. Returns `true` if at least one non-quarantined chunk was
/// released back to RM.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
unsafe fn release_popped_batch_locked(popped: &[(u32, u32, bool)], slabs: &mut [u32]) -> bool {
    let mut released_any = false;
    let mut run_gpu = 0u32;
    let mut run_n = 0usize;
    let mut i = 0usize;
    while i < popped.len() {
        let (gid, slab_id, quarantine) = popped[i];
        i += 1;
        if quarantine {
            if run_n > 0 {
                unsafe { rmapi_node::uvm_vram_release_2m_batch_locked(run_gpu, &slabs[..run_n]) };
                released_any = true;
                run_n = 0;
            }
            let _ = unsafe { rmapi_node::uvm_vram_release_2m_locked(gid, slab_id, true) };
            continue;
        }
        if run_n > 0 && (gid != run_gpu || run_n == slabs.len()) {
            unsafe { rmapi_node::uvm_vram_release_2m_batch_locked(run_gpu, &slabs[..run_n]) };
            released_any = true;
            run_n = 0;
        }
        run_gpu = gid;
        slabs[run_n] = slab_id;
        run_n += 1;
    }
    if run_n > 0 {
        unsafe { rmapi_node::uvm_vram_release_2m_batch_locked(run_gpu, &slabs[..run_n]) };
        released_any = true;
    }
    released_any
}

/// Zeroes a freed chunk and puts it back into the pool, under `nv_rs_rmapi_node_lock()`. Whether it was zeroed, and
/// whether RM has it back, which is so if it was not zeroed or the pool did not take it.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
unsafe fn recycle_chunk_locked(gpu_id: u32, slab_id: u32, slabs: &mut [u32]) -> (bool, bool) {
    let mut zeroed = [(0u32, 0u64); 1];
    let n = unsafe {
        rmapi_node::uvm_vram_zero_for_recycle_2m_batch_locked(gpu_id, &[slab_id], &mut zeroed)
    };
    if n == 0 {
        return (false, true);
    }
    let quarantine = {
        let mut g = VramPoolGuard::lock();
        let st = vram_pool(&mut g);
        let ours = st.gpu_id == gpu_id;
        let chunk = mm::VramChunk::new(gpu_id, slab_id, zeroed[0].1);
        if ours && st.active && st.pool.push_refilled(chunk).is_ok() {
            return (true, false);
        }
        // `UvmCh` became `Invalid` during the zeroing (invariant I4)
        ours && st.pool.is_invalid()
    };
    if quarantine {
        S5_QUARANTINED.fetch_add(1, Ordering::Relaxed);
    }
    let released = unsafe { release_popped_batch_locked(&[(gpu_id, slab_id, quarantine)], slabs) };
    (true, released)
}

/// Stage S5 dedicated refill & release work item (`nv_rs_uvm_r620_vram_refill_work` on `NV_RS_SYSTEM_DFL_WQ`).
/// Acquires only the RM API node lock (rank 0) and leaf `VramPool` spinlock (rank 10); holds ZERO UVM locks.
/// Lets the RM calls of programs go first after every hold of the node lock and keeps each hold short: one chunk
/// zeroed, or [`VRAM_REFILL_HOLD`] freed and granted. No chunk is outside the pool, the pending ring and RM between two
/// holds, so `s5_session_stop` and `vram_pool_last_release` may run there.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(super) fn vram_refill_run() {
    const MAX_ROUNDS: usize = 32;

    let mut grant_failed = false;
    // The rest of this run gives the freed chunks to RM and takes others from it, because to zero them here would wait
    // for other scrubs, or because one per hold is too few: beside programs that call RM all the time the pool would run
    // empty.
    let mut swap = false;
    for _round in 0..MAX_ROUNDS {
        let asked_ns = unsafe { nv_rs_clock_monotonic_ns() };
        unsafe { nv_rs_rmapi_node_lock() };
        let now_ns = unsafe { nv_rs_clock_monotonic_ns() };
        let busy = now_ns.saturating_sub(asked_ns) > VRAM_REFILL_BUSY_NS;
        let grants = if busy { usize::MAX } else { VRAM_REFILL_HOLD };

        let popped = unsafe { &mut *core::ptr::addr_of_mut!(VRAM_REFILL_POPPED) };
        let slabs = unsafe { &mut *core::ptr::addr_of_mut!(VRAM_REFILL_SLABS) };
        let (n, recycle) = {
            let mut g = VramPoolGuard::lock();
            let st = vram_pool(&mut g);
            swap |= st.pool.nearly_empty();
            let recycle = !swap && st.pool_misses_next_pending();
            let most = if recycle { 1 } else { VRAM_REFILL_HOLD };
            let mut n = st.pop_pending_into(&mut popped[..most]);
            if st.active {
                let end = most.min(n + st.pool.excess_due(now_ns));
                n += st.take_free_into(&mut popped[n..end], |c| (c.gpu_id, c.slab_id, false));
            }
            (n, recycle)
        };

        let released = if recycle && !popped[0].2 {
            let (zeroed, released) =
                unsafe { recycle_chunk_locked(popped[0].0, popped[0].1, slabs) };
            swap = !zeroed;
            released
        } else {
            unsafe { release_popped_batch_locked(&popped[..n], slabs) }
        };
        if released {
            vram_pool(&mut VramPoolGuard::lock()).rm_oom = false;
        }

        // RM is asked for chunks when no freed one is left, or when the run swaps them and the pool is low. In that case
        // this hold has just freed as many: a grant that finds no memory would free all the others in one go
        // (`grant_client_video`).
        let mut granted = 0usize;
        while !recycle && !grant_failed && granted < grants {
            let target_gpu = {
                let mut g = VramPoolGuard::lock();
                let st = vram_pool(&mut g);
                let wanted = if st.pending_len == 0 {
                    st.pool.refill_budget() > 0
                } else {
                    swap && st.pool.needs_refill()
                };
                (st.active && wanted).then_some(st.gpu_id)
            };
            let Some(gpu_id) = target_gpu else {
                break;
            };
            match try_grant_and_push_chunk(gpu_id) {
                Ok(true) => granted += 1,
                Ok(false) => break,
                Err(()) => {
                    grant_failed = true;
                    break;
                }
            }
        }

        if !vram_pool(&mut VramPoolGuard::lock()).refill_work_left(!grant_failed, now_ns) {
            unsafe { nv_rs_rmapi_node_unlock() };
            return;
        }
        unsafe { nv_rs_rmapi_node_unlock_to_waiters() };
    }

    // The rest is for another run, so that whoever stops the work does not wait long.
    let now_ns = unsafe { nv_rs_clock_monotonic_ns() };
    let mut g = VramPoolGuard::lock();
    if vram_pool(&mut g).refill_work_left(!grant_failed, now_ns) {
        unsafe { nv_rs_uvm_r620_vram_refill_kick_locked() };
    }
}

/// Stage S5/S6: pre-warm and activate the per-GPU `UvmPmmPool` (and S6 LRU table) at mode-3/4 fault-buffer
/// registration.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(super) fn vram_pool_activate(gpu_id: u32) {
    if !mm::is_vram_mode(mode()) {
        return;
    }
    let cap_mb = unsafe { nv_rs_uvm_r620_vram_cap_mb() };
    if cap_mb < mm::VRAM_CHUNK_MB {
        return;
    }
    let _ = ensure_pending_buf();
    if mm::is_evict_mode(mode()) {
        let _ = ensure_lru_buf();
    }
    let mut g = VramPoolGuard::lock();
    let st = vram_pool(&mut g);
    if !st.active || st.gpu_id != gpu_id || st.pool.is_invalid() {
        st.gpu_id = gpu_id;
        st.pool.init_in_place(cap_mb);
        st.lru.init_in_place();
        st.rm_oom = false;
        st.active = true;
    } else {
        st.pool.set_vram_cap_mb(cap_mb);
    }
    unsafe { nv_rs_uvm_r620_vram_refill_arm_locked() };
    if st.pool.try_arm_refill() {
        unsafe { nv_rs_uvm_r620_vram_refill_kick_locked() };
    }
}

/// Stage S5/S6 (`lock_order::uvmch_invalid_quarantine`): called under `Producer` when `UvmCh` becomes `Invalid`.
/// Takes ONLY strict leaf `VramPool` spinlock, moves all buffered free chunks into permanent quarantine, invalidates
/// the S6 LRU (no chunk can ever be evicted or recycled after `UvmCh::Invalid`, invariant I4), upgrades pending
/// entries to quarantine, and kicks the worker so RM marks every slab quarantined.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(super) fn vram_pool_quarantine_all(gpu_id: u32) {
    let mut g = VramPoolGuard::lock();
    let st = vram_pool(&mut g);
    if !st.active || st.gpu_id != gpu_id {
        return;
    }
    st.lru.invalidate_all();
    let mut moved = 0u64;
    while let Some(chunk) = st.pool.pop_chunk() {
        let _ = st.pool.release_in_use_chunk(chunk, FlushOutcome::Failed);
        let _ = st.push_pending(chunk.gpu_id, chunk.slab_id, true);
        moved += 1;
    }
    let extra = st.pool.quarantine_all_on_invalid();
    moved += u64::from(extra);
    if moved > 0 {
        S5_QUARANTINED.fetch_add(moved, Ordering::Relaxed);
    }
    st.upgrade_pending_to_quarantine(gpu_id);
    if st.pending_len > 0 {
        unsafe { nv_rs_uvm_r620_vram_refill_kick_locked() };
    }
}

/// Stage S5/S6: called under `RmapiNode + Uvm` at the GPU's last UVM release (after poller stop, before `UvmCh`
/// destroy). Disarms refill non-blockingly, resets LRU, and drains buffered free chunks and pending
/// releases/quarantines in coalesced CE batches under caller's lock.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(super) fn vram_pool_last_release(gpu_id: u32) {
    let popped = unsafe { &mut *core::ptr::addr_of_mut!(VRAM_REFILL_POPPED) };
    let slabs = unsafe { &mut *core::ptr::addr_of_mut!(VRAM_REFILL_SLABS) };
    loop {
        let mut n = 0usize;
        {
            let mut g = VramPoolGuard::lock();
            let st = vram_pool(&mut g);
            if st.active && st.gpu_id == gpu_id {
                unsafe { nv_rs_uvm_r620_vram_refill_disarm_locked() };
                n = st.take_free_into(popped, |c| (c.gpu_id, c.slab_id, false));
                if n == 0 {
                    let _ = st.pool.drain_for_session_stop(|_| {});
                    st.lru.init_in_place();
                    st.rm_oom = false;
                    st.active = false;
                }
            }
            n += st.pop_pending_into(&mut popped[n..]);
        }
        if n == 0 {
            break;
        }
        let _ = unsafe { release_popped_batch_locked(&popped[..n], slabs) };
    }
}

/// Stage S5/S6 (`gsp_client::r620_unpublish`, under `RmapiNode`, after stopping poller/IRQ and draining `UvmCh`,
/// before teardown sweep & BAR1 unmap): disarms refill, invalidates LRU, marks VRAM-resident blocks lost & zaps
/// per-file CPU mappings under `ManagedWrite`, drains pool & pending queues under `VramPool`, and drops RM
/// `Table::uvm_chunks` wholesale.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(super) fn s5_session_stop(gpu_id: u32, uvmch_drained_clean: bool) {
    // 1) Non-blocking disarm + invalidate pool and LRU so nothing pops or evicts during session stop.
    {
        let mut g = VramPoolGuard::lock();
        let st = vram_pool(&mut g);
        unsafe { nv_rs_uvm_r620_vram_refill_disarm_locked() };
        if st.active && st.gpu_id == gpu_id {
            st.lru.invalidate_all();
            let _ = st.pool.quarantine_all_on_invalid();
        }
    }

    // 2) Under ManagedWrite: mark VRAM-resident blocks lost and zap per-file CPU mappings (i_mmap_rwsem only).
    {
        let mut w = ManagedWrite::lock();
        for range in ranges_mut(&mut w).iter_mut() {
            if (!range.active && !range.retired) || !is_s5(range) {
                continue;
            }
            let geo = geometry(range);
            let nblocks = range.nblocks as usize;
            let active_mapping = if range.active {
                range.mapping
            } else {
                ptr::null_mut()
            };
            for i in 0..nblocks {
                let Some((b, Some(s5))) = slot_live_mut(range, i) else {
                    continue;
                };
                let on_gpu = s5.residency.vram_chunk.is_some_and(|c| c.gpu_id == gpu_id)
                    || (s5.residency.last_ce_payload != 0 && s5.last_ce_gpu_id == gpu_id);
                if on_gpu {
                    let ce_quiesced = uvmch_drained_clean && (b.flags() & BLOCK_LEAKED == 0);
                    let had_vram = !s5.residency.gpu_resident.is_empty();
                    s5.residency.mark_lost_on_session_stop(ce_quiesced);
                    s5.lru_slot = mm::VRAM_LRU_NONE;
                    s5.thrashing.reset();
                    if ce_quiesced && !had_vram {
                        s5.residency.last_ce_payload = 0;
                        s5.residency.last_ce_session = 0;
                        s5.last_ce_build = 0;
                    }
                    // Only active ranges still hold live VMAs / a valid `address_space`; retired ranges already
                    // have zero VMAs and `range.mapping == null`.
                    if !active_mapping.is_null()
                        && let Some(block) = geo.as_ref().and_then(|g| g.block(i))
                    {
                        unmap_cpu_runs(active_mapping, block.window(), &b.live_mask);
                    }
                }
            }
        }
    }

    // 3) Drain pool, LRU, and pending ring for this GPU under leaf VramPool spinlock.
    {
        let mut g = VramPoolGuard::lock();
        let st = vram_pool(&mut g);
        if st.active && st.gpu_id == gpu_id {
            let _ = st.pool.drain_for_session_stop(|_| {});
            st.lru.init_in_place();
            st.rm_oom = false;
            st.active = false;
        }
        st.clear_pending_for_gpu(gpu_id);
    }

    // 4) Drop all RM uvm_chunks entries for this GPU wholesale while holding caller's RmapiNode lock.
    let _ = unsafe { rmapi_node::uvm_vram_drop_gpu_chunks_locked(gpu_id) };
}

/// Stage S5: on `UVM_UNREGISTER_GPU` / `release_gpu` while managed ranges of `owner` remain alive, migrate any
/// VRAM-resident pages on `gpu_id` back to CPU (without mapping CPU, so no `mmap_lock` is needed) and release their
/// VRAM chunks before `UvmCh` is destroyed.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(super) fn evict_owner_gpu_to_cpu(owner: usize, gpu_id: u32, gpu_minor: u8) {
    let r = ManagedRead::lock();
    for range in ranges(&r).iter() {
        if !range.active || !range.tracked || range.owner != owner || !is_s5(range) {
            continue;
        }
        let Some(geo) = geometry(range) else {
            continue;
        };
        for i in 0..(range.nblocks as usize) {
            let Some(block) = geo.block(i) else {
                continue;
            };
            if !matches!(slot_view(range, i), SlotView::Live(b, Some(_)) if b.live > 0) {
                continue;
            }
            let block_guard = BlockGuard::lock(owner, block.window());
            let Some((b, Some(s5))) = slot_live_mut(range, i) else {
                continue;
            };
            // Clear policy references to the departing GPU.
            if s5.policy.preferred_location == Some(ProcessorId::Gpu(gpu_minor)) {
                s5.policy.preferred_location = None;
                s5.policy.preferred_nid = -1;
            }
            s5.policy.accessed_by_gpus &= !(1u32 << gpu_minor);
            if s5.policy.last_prefetch == Some(ProcessorId::Gpu(gpu_minor)) {
                s5.policy.last_prefetch = None;
            }
            let Some(chunk) = s5.residency.vram_chunk else {
                continue;
            };
            if chunk.gpu_id != gpu_id {
                continue;
            }
            if !s5.residency.gpu_resident.is_empty() {
                let migrated = if let Some(scratch) = scratch_for_block(&block_guard) {
                    scratch.target = s5.residency.gpu_resident.and(&b.live_mask);
                    execute_make_resident_cpu(
                        range,
                        b,
                        s5,
                        &block,
                        ptr::null_mut(),
                        0,
                        false,
                        false,
                        true,
                        scratch,
                    )
                    .is_ok()
                } else {
                    false
                };
                if !migrated || !s5.residency.gpu_resident.is_empty() {
                    unmap_cpu_runs(range.mapping, block.window(), &b.live_mask);
                    s5.residency.mark_lost_on_session_stop(false);
                    release_or_quarantine_vram_chunk_with_lru(
                        chunk,
                        Some(&mut s5.lru_slot),
                        FlushOutcome::Failed,
                    );
                    continue;
                }
            }
            if let Some(c) = s5.residency.vram_chunk.take() {
                let flush = if uvm_ch_valid(c.gpu_id) {
                    FlushOutcome::Done
                } else {
                    FlushOutcome::Failed
                };
                release_or_quarantine_vram_chunk_with_lru(c, Some(&mut s5.lru_slot), flush);
            }
        }
    }
}

// ---- UvmCh / CE helpers (production + QEMU guest stubs) ----

#[cfg(not(nv_rs_edu_guest))]
pub(super) fn uvm_ch_valid(gpu_id: u32) -> bool {
    crate::ga10x_uvmch::takes_pushes(gpu_id)
}

#[cfg(nv_rs_edu_guest)]
pub(super) fn uvm_ch_valid(_gpu_id: u32) -> bool {
    false
}

#[derive(Clone, Copy)]
struct S5CeErr {
    errno: i32,
    submitted: Option<(u64, u64)>,
}

#[derive(Clone, Copy)]
enum S5CeTracker {
    Done,
    Live(u64),
    Invalid,
}

#[cfg(not(nv_rs_edu_guest))]
fn uvm_ch_ce_tracker(gpu_id: u32, ce_build: u64, target_payload: u64) -> S5CeTracker {
    match crate::ga10x_uvmch::ce_tracker_status(gpu_id, ce_build, target_payload) {
        crate::ga10x_uvmch::CeTracker::Done => S5CeTracker::Done,
        crate::ga10x_uvmch::CeTracker::Live(done) => S5CeTracker::Live(done),
        crate::ga10x_uvmch::CeTracker::Invalid => S5CeTracker::Invalid,
    }
}

#[cfg(nv_rs_edu_guest)]
fn uvm_ch_ce_tracker(_gpu_id: u32, _ce_build: u64, target_payload: u64) -> S5CeTracker {
    if target_payload == 0 {
        S5CeTracker::Done
    } else {
        S5CeTracker::Invalid
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn uvm_ch_wait_tracker(gpu_id: u32, expected_build: u64, target_payload: u64) -> Result<(), i32> {
    crate::ga10x_uvmch::wait_tracker(gpu_id, expected_build, target_payload)
}

#[cfg(nv_rs_edu_guest)]
fn uvm_ch_wait_tracker(_gpu_id: u32, _expected_build: u64, target_payload: u64) -> Result<(), i32> {
    if target_payload == 0 {
        Ok(())
    } else {
        Err(-5)
    }
}

/// Populates `dma_addrs` for every page in `mask` using one `map_chunk(head_page, order)` call per
/// touched compound chunk (`order 4..=8`) or order-0 page (O8b R13.1).
fn resolve_array_dmas_with(
    orders: ChunkOrderMap,
    mask: &PageMask,
    dma_addrs: &mut [u64; PAGES_PER_BLOCK],
    mut map_chunk: impl FnMut(usize, u32) -> Option<u64>,
) -> Result<(), i32> {
    let mut page = 0usize;
    while page < PAGES_PER_BLOCK {
        let (head_page, order) = orders.chunk_for_page(page);
        if order >= 4 {
            let span = 1usize << order;
            let end_page = head_page + span;
            if chunk_mask_any_set(mask, head_page >> 4, order) {
                let base_dma = map_chunk(head_page, order).ok_or(ENOMEM)?;
                let mut p = head_page;
                while p < end_page {
                    if mask.test(p) {
                        dma_addrs[p] = base_dma + ((p - head_page) as u64) * PAGE_4K;
                    }
                    p += 1;
                }
            }
            page = end_page;
        } else {
            if mask.test(page) {
                dma_addrs[page] = map_chunk(page, 0).ok_or(ENOMEM)?;
            }
            page += 1;
        }
    }
    Ok(())
}

/// Resolves CPU DMA addresses for every page in `mask` into `dma_addrs` (or returns `(true, first_dma)` for an
/// order-9 chunk) strictly BEFORE taking `Producer` or `PtGuard` (respecting `lock_order::Lock::CpuDma`).
#[inline(never)]
fn resolve_copy_dmas(
    b: &BlockBacking,
    gpu_id: u32,
    mask: &PageMask,
    dma_addrs: &mut [u64; PAGES_PER_BLOCK],
) -> Result<(bool, u64), i32> {
    if mask.is_empty() {
        return Ok((b.flags() & BLOCK_CHUNK_2M != 0, 0));
    }
    let dev = unsafe { nv_rs_uvm_dev_get(gpu_id) };
    let (flags, chunk) = (b.flags(), b.chunk());
    let chunk2m = flags & BLOCK_CHUNK_2M != 0;
    let res = if chunk2m {
        match block_dma(b, dev, gpu_id, 0) {
            Some(dma) => Ok((true, dma)),
            None => Err(ENOMEM),
        }
    } else if chunk.is_null() {
        Err(ENOMEM)
    } else {
        let orders = b.chunk_orders();
        resolve_array_dmas_with(orders, mask, dma_addrs, |head_page, order| {
            let head = array_kva(chunk, head_page);
            let mut dma = 0u64;
            if head.is_null()
                || unsafe { nv_rs_uvm_chunk_dma_map(dev, gpu_id, head, PAGE_4K << order, &mut dma) }
                    != 0
            {
                return None;
            }
            Some(dma)
        })
        .map(|()| (false, 0))
    };
    unsafe { nv_rs_uvm_dev_put(dev) };
    res
}

/// Single `UvmCh` push: `memset_8(0)` for contiguous `zero_pages` runs + `COHERENT_SYSMEM -> LOCAL_FB` `memcopy`
/// for `copy_pages` (coalesced across contiguous chunks/DMA runs) + tracking SYS membar semaphore release, returning
/// `(build, payload)` immediately so the caller can overlap CPU PTE updates before waiting via [`wait_ce_ticket`].
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn ce_populate_vram_async(
    gpu_id: u32,
    vram_phys: u64,
    zero_pages: &PageMask,
    copy_pages: &PageMask,
    chunk2m: bool,
    first_dma: u64,
    dma_addrs: &[u64; PAGES_PER_BLOCK],
) -> Result<(u64, u64), S5CeErr> {
    use nv_rs_core::gpu::uvm_push::{flag, Address, Aperture, Membar};
    crate::ga10x_uvmch::push_live_async(gpu_id, |p| {
        let mut pos = 0usize;
        while let Some(run) = zero_pages.next_contiguous_run(pos) {
            let dst = vram_phys + u64::from(run.first) * PAGE_4K;
            let bytes = (run.num_pages() as u64) * PAGE_4K;
            p.set_flag(flag::CE_NEXT_PIPELINED);
            p.set_membar(Membar::None);
            p.memset_8(Address::Physical(Aperture::Vid, dst), 0, bytes)?;
            pos = usize::from(run.outer);
        }
        let mut pos = 0usize;
        while let Some(run) = copy_pages.next_contiguous_run(pos) {
            if chunk2m {
                let dst = vram_phys + u64::from(run.first) * PAGE_4K;
                let src = first_dma + u64::from(run.first) * PAGE_4K;
                let bytes = (run.num_pages() as u64) * PAGE_4K;
                p.set_flag(flag::CE_NEXT_PIPELINED);
                p.set_membar(Membar::None);
                p.memcopy(
                    Address::Physical(Aperture::Vid, dst),
                    Address::Physical(Aperture::Sys, src),
                    bytes,
                )?;
            } else {
                let mut cur = usize::from(run.first);
                let end = usize::from(run.outer);
                while cur < end {
                    let start_dma = dma_addrs[cur];
                    let mut next = cur + 1;
                    while next < end
                        && dma_addrs[next] == start_dma + (next - cur) as u64 * PAGE_4K
                    {
                        next += 1;
                    }
                    let dst = vram_phys + cur as u64 * PAGE_4K;
                    let bytes = (next - cur) as u64 * PAGE_4K;
                    p.set_flag(flag::CE_NEXT_PIPELINED);
                    p.set_membar(Membar::None);
                    p.memcopy(
                        Address::Physical(Aperture::Vid, dst),
                        Address::Physical(Aperture::Sys, start_dma),
                        bytes,
                    )?;
                    cur = next;
                }
            }
            pos = usize::from(run.outer);
        }
        Ok(())
    })
    .map_err(|e| S5CeErr {
        errno: e.errno,
        submitted: e.submitted,
    })
}

#[cfg(not(nv_rs_edu_guest))]
#[inline]
fn wait_ce_ticket(gpu_id: u32, build: u64, payload: u64) -> Result<(u64, u64), S5CeErr> {
    crate::ga10x_uvmch::wait_live_tracked(gpu_id, build, payload).map_err(|e| S5CeErr {
        errno: e.errno,
        submitted: e.submitted,
    })
}

#[cfg(nv_rs_edu_guest)]
fn ce_populate_vram_async(
    _gpu_id: u32,
    _vram_phys: u64,
    _zero_pages: &PageMask,
    _copy_pages: &PageMask,
    _chunk2m: bool,
    _first_dma: u64,
    _dma_addrs: &[u64; PAGES_PER_BLOCK],
) -> Result<(u64, u64), S5CeErr> {
    Err(S5CeErr {
        errno: -5,
        submitted: None,
    })
}

#[cfg(nv_rs_edu_guest)]
fn wait_ce_ticket(_gpu_id: u32, build: u64, payload: u64) -> Result<(u64, u64), S5CeErr> {
    Ok((build, payload))
}

/// Waits for a copy to the block's video memory that may still run, and forgets its ticket. Whoever writes a PTE to
/// that memory calls it first: stock's mapping push acquires the block's tracker, which holds the copy
/// (uvm_va_block.c:8315-8322). An error means the copy may never have finished.
fn settle_ce_ticket(b: &BlockBacking, s5: &mut S5Block) -> Result<(), S5CeErr> {
    if s5.residency.last_ce_payload != 0 && s5.last_ce_build != 0 {
        wait_ce_ticket(s5.last_ce_gpu_id, s5.last_ce_build, s5.residency.last_ce_payload)?;
        if b.flags() & BLOCK_LEAKED == 0 {
            s5.residency.last_ce_payload = 0;
            s5.residency.last_ce_session = 0;
            s5.last_ce_build = 0;
        }
    }
    Ok(())
}

/// [`settle_ce_ticket`] for a caller that reports a status: the memory of a copy that did not finish is never freed.
fn settle_ce_ticket_or_leak(b: &BlockBacking, s5: &mut S5Block) -> Result<(), NvStatus> {
    settle_ce_ticket(b, s5).map_err(|_| {
        b.flags.fetch_or(BLOCK_LEAKED, Ordering::Release);
        status::INVALID_STATE
    })
}

/// The methods of [`ce_revoke_and_copy_to_cpu`]'s push. Its first copy is never pipelined, as in stock
/// (`block_copy_push`, uvm_va_block.c:3765-3774): a push does not wait for earlier work of its own channel
/// (`push_acquire_tracker_entry`, uvm_push.c:84-86), and pages whose copy to video memory still runs have no mapping to
/// revoke yet, so there may be no WFI that holds a pipelined copy back behind it.
#[cfg(not(nv_rs_edu_guest))]
#[inline]
fn encode_revoke_and_copy_to_cpu<S: uvm_push::Sink>(
    p: &mut uvm_push::Push<S>,
    revoke_pdbs: &[uvm_push::Phys],
    vram_phys: u64,
    copy_pages: &PageMask,
    chunk2m: bool,
    first_dma: u64,
    dma_addrs: &[u64; PAGES_PER_BLOCK],
) -> uvm_push::Result<()> {
    use nv_rs_core::gpu::uvm_push::{flag, Address, Aperture, Membar, PushError};
    if !revoke_pdbs.is_empty() {
        for &pdb in revoke_pdbs {
            let phys = uvm_channel::invalidate_pdb(pdb.address, pdb.aperture).ok_or(PushError::Invalid)?;
            p.tlb_invalidate_all(phys, uvm_channel::INVALIDATE_DEPTH, Membar::Sys)?;
        }
        p.wait_for_idle()?;
    }
    let mut first_copy = true;
    let mut copy = |dst: u64, src: u64, bytes: u64| {
        if !first_copy {
            p.set_flag(flag::CE_NEXT_PIPELINED);
        }
        first_copy = false;
        p.set_membar(Membar::None);
        p.memcopy(
            Address::Physical(Aperture::Sys, dst),
            Address::Physical(Aperture::Vid, src),
            bytes,
        )
    };
    let mut pos = 0usize;
    while let Some(run) = copy_pages.next_contiguous_run(pos) {
        if chunk2m {
            let offset = u64::from(run.first) * PAGE_4K;
            copy(first_dma + offset, vram_phys + offset, (run.num_pages() as u64) * PAGE_4K)?;
        } else {
            let mut cur = usize::from(run.first);
            let end = usize::from(run.outer);
            while cur < end {
                let start_dma = dma_addrs[cur];
                let mut next = cur + 1;
                while next < end && dma_addrs[next] == start_dma + (next - cur) as u64 * PAGE_4K {
                    next += 1;
                }
                copy(
                    start_dma,
                    vram_phys + cur as u64 * PAGE_4K,
                    (next - cur) as u64 * PAGE_4K,
                )?;
                cur = next;
            }
        }
        pos = usize::from(run.outer);
    }
    Ok(())
}

/// Single `UvmCh` push (O8a): optional Downgrade `tlb_invalidate_all(ACK_GLOBALLY | SYSMEMBAR)`
/// for `revoke_pdbs` + `WFI` + `LOCAL_FB -> COHERENT_SYSMEM` `memcopy` for `copy_pages` (coalesced
/// across contiguous runs) + tracking SYS membar semaphore release + wait. Halves sync round-trips
/// on VRAM->CPU migration while preserving strict in-order GPU execution (invariants I2/I3).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn ce_revoke_and_copy_to_cpu(
    gpu_id: u32,
    revoke_pdbs: &[uvm_push::Phys],
    vram_phys: u64,
    copy_pages: &PageMask,
    chunk2m: bool,
    first_dma: u64,
    dma_addrs: &[u64; PAGES_PER_BLOCK],
) -> Result<(u64, u64), S5CeErr> {
    let start = if revoke_pdbs.is_empty() {
        0
    } else {
        crate::ga10x_gsp::precise_ns()
    };
    let res = crate::ga10x_uvmch::push_live_tracked_for_inval(gpu_id, revoke_pdbs, |p| {
        encode_revoke_and_copy_to_cpu(p, revoke_pdbs, vram_phys, copy_pages, chunk2m, first_dma, dma_addrs)
    })
    .map_err(|e| S5CeErr {
        errno: e.errno,
        submitted: e.submitted,
    });
    if res.is_ok() && !revoke_pdbs.is_empty() {
        let ns = crate::ga10x_gsp::precise_ns().saturating_sub(start);
        crate::ga10x_uvmch::record_fused_invalidates(revoke_pdbs.len() as u64, ns);
    }
    res
}

#[cfg(nv_rs_edu_guest)]
#[allow(clippy::too_many_arguments)]
fn ce_revoke_and_copy_to_cpu(
    _gpu_id: u32,
    _revoke_pdbs: &[uvm_push::Phys],
    _vram_phys: u64,
    _copy_pages: &PageMask,
    _chunk2m: bool,
    _first_dma: u64,
    _dma_addrs: &[u64; PAGES_PER_BLOCK],
) -> Result<(u64, u64), S5CeErr> {
    Err(S5CeErr {
        errno: -5,
        submitted: None,
    })
}

/// Stage S6 cross-owner confidentiality scrub: single `UvmCh` push `memset_8(0)` over an entire 2 MiB VRAM chunk
/// (`mm::VA_BLOCK_SIZE`) + tracking SYS membar semaphore release + wait. Runs whenever an evicted chunk transfers
/// between two different UVM owners so ZERO stale bytes of the victim owner ever exist in VRAM for the new owner.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn ce_zero_full_vram_chunk(gpu_id: u32, vram_phys: u64) -> Result<(u64, u64), S5CeErr> {
    use nv_rs_core::gpu::uvm_push::{flag, Address, Aperture, Membar};
    crate::ga10x_uvmch::push_live_tracked(gpu_id, |p| {
        p.set_flag(flag::CE_NEXT_PIPELINED);
        p.set_membar(Membar::None);
        p.memset_8(Address::Physical(Aperture::Vid, vram_phys), 0, mm::VA_BLOCK_SIZE)
    })
    .map_err(|e| S5CeErr {
        errno: e.errno,
        submitted: e.submitted,
    })
}

#[cfg(nv_rs_edu_guest)]
fn ce_zero_full_vram_chunk(_gpu_id: u32, _vram_phys: u64) -> Result<(u64, u64), S5CeErr> {
    Err(S5CeErr {
        errno: -5,
        submitted: None,
    })
}

// ---- S5 Plan Step Primitive Executors ----

/// Zaps CPU PTEs on the range's per-file `address_space` for each contiguous run of `mask`.
fn unmap_cpu_runs(mapping: *mut c_void, window: u64, mask: &PageMask) {
    if mapping.is_null() {
        return;
    }
    let mut pos = 0usize;
    while let Some(run) = mask.next_contiguous_run(pos) {
        let offset = window + u64::from(run.first) * PAGE_4K;
        let len = (run.num_pages() as u64) * PAGE_4K;
        unsafe { nv_rs_uvm_unmap_cpu_range(mapping, offset, len) };
        pos = usize::from(run.outer);
    }
}

/// Clears `revoke_mask` PTEs in every active tree of `owner` under `PtGuard`, drops `PtGuard`, pushes
/// immediate downgrade `MEM_OP` invalidates for any tree not on `fuse_gpu_id`, and returns the
/// `fuse_gpu_id` PDBs in `deferred_pdbs[..n]` so the caller can fuse them with `WFI + CeCopyToCpu`
/// into ONE `UvmCh` push (O8a).
#[inline(never)]
fn revoke_gpu_trees_for_fuse(
    owner: usize,
    window: u64,
    revoke_mask: &PageMask,
    fuse_gpu_id: Option<u32>,
    deferred_pdbs: &mut [uvm_push::Phys; 16],
) -> Result<(usize, bool), i32> {
    let mut immediate = [(0u32, uvm_push::Phys::ZERO); 16];
    let mut n_immediate = 0usize;
    let mut n_deferred = 0usize;
    let mut over_unmapped = false;
    {
        let mut g = PtGuard::lock();
        for t in trees(&mut g).iter_mut() {
            if !t.active || t.owner != owner {
                continue;
            }
            if mm::unmap_window(t, window, revoke_mask) == mm::UnmapResult::OverUnmapped {
                PDE0_SPLIT_FAILURES.fetch_add(1, Ordering::Relaxed);
                over_unmapped = true;
            }
            if t.may_be_walked() {
                let pdb = t.pdb();
                if fuse_gpu_id == Some(t.gpu_id) && n_deferred < deferred_pdbs.len() {
                    deferred_pdbs[n_deferred] = pdb;
                    n_deferred += 1;
                } else if n_immediate < immediate.len() {
                    immediate[n_immediate] = (t.gpu_id, pdb);
                    n_immediate += 1;
                }
            }
        }
    }
    for &(gpu_id, pdb) in &immediate[..n_immediate] {
        pushed_only_invalidate(gpu_id, pdb, PteUpdate::Downgrade)?;
    }
    Ok((n_deferred, over_unmapped))
}

/// Clears `revoke_mask` PTEs in every active tree of `owner` under `PtGuard`, drops `PtGuard`, and pushes a
/// downgrade `MEM_OP` invalidate (`ACK_GLOBALLY | SYSMEMBAR`) on `UvmCh` for each tree.
#[inline(never)]
fn revoke_gpu_trees_pushed(
    owner: usize,
    window: u64,
    revoke_mask: &PageMask,
) -> Result<bool, i32> {
    let mut unused = [uvm_push::Phys::ZERO; 16];
    revoke_gpu_trees_for_fuse(owner, window, revoke_mask, None, &mut unused).map(|(_, over)| over)
}

/// Executes `PlanStep::EnsureCpuChunk` for an S5 block: allocates order-9 (skipping `__GFP_ZERO` only when
/// `!zero_nowhere` and every live page is overwritten by `copy_pages`), falling back through stock's
/// `UVM_CPU_CHUNK_SIZES` (`order-4` 64 KiB -> `order-0` 4 KiB) page array, and zeroes any newly populated
/// `zero_pages` on an existing CPU chunk.
#[inline(never)]
fn ensure_cpu_chunk_s5(
    b: &BlockBacking,
    allocate: bool,
    zero_nowhere: bool,
    account: bool,
    order9: bool,
    zero_pages: &PageMask,
    copy_pages: &PageMask,
) -> Result<bool, i32> {
    if allocate && !b.populated() {
        let full_overwrite = !zero_nowhere && b.live_mask.is_subset_of(copy_pages);
        if order9 {
            let kva = unsafe { nv_rs_uvm_chunk_alloc_ex(9, account, !full_overwrite) };
            if !kva.is_null() {
                b.publish(kva, BLOCK_POPULATED | BLOCK_CHUNK_2M);
                CHUNKS_ORDER9.fetch_add(1, Ordering::Relaxed);
                return Ok(true);
            }
        }
        let Some((array, orders)) =
            alloc_cpu_page_array(&b.live_mask, Some(copy_pages), account)
        else {
            return Err(ENOMEM);
        };
        b.publish_array(array, orders, BLOCK_POPULATED);
        return Ok(false);
    }

    let flags = b.flags();
    let chunk = b.chunk();
    let chunk2m = flags & BLOCK_CHUNK_2M != 0;
    if zero_nowhere && !chunk.is_null() {
        let mut pos = 0usize;
        while let Some(run) = zero_pages.next_contiguous_run(pos) {
            if !chunk2m {
                for page in run.pages() {
                    if array_kva(chunk, page).is_null() {
                        let kva = unsafe { nv_rs_uvm_chunk_alloc_ex(0, account, true) };
                        if kva.is_null() {
                            return Err(ENOMEM);
                        }
                        array_set_kva(chunk, page, kva);
                        CHUNKS_ORDER0.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            unsafe {
                nv_rs_uvm_chunk_zero_pages(
                    chunk,
                    !chunk2m,
                    u32::from(run.first),
                    run.num_pages() as u32,
                );
            }
            pos = usize::from(run.outer);
        }
    }
    Ok(chunk2m)
}

/// The invalidate that detached tables of one tree wait for.
struct MergeFlush {
    gpu_id: u32,
    pdb: uvm_push::Phys,
    epoch: u64,
}

/// The first half of stock's 2 MiB merge (`block_gpu_pte_merge_2m`, `uvm_va_block.c:6478-6520`): clears the slot of
/// `window`, which has a table. No slot in the system that ever had a table takes a 2 MiB PTE from the first call on
/// until [`push_merge_flush`] gets `flush`.
fn detach_table(tree: &mut SysmemPageTree, window: u64, flush: &mut Option<MergeFlush>) {
    tree.clear_slot(window);
    let epoch = if flush.is_some() {
        tree.next_detached_epoch()
    } else {
        tree.begin_detached_downgrade_flush()
    };
    *flush = Some(MergeFlush {
        gpu_id: tree.gpu_id,
        pdb: tree.pdb(),
        epoch,
    });
}

/// The second half: pushes a downgrade `MEM_OP` invalidate (`ACK_GLOBALLY | SYSMEMBAR`) and waits for it. The caller does
/// not hold the page-tree lock. `Ok(false)`: no table was detached.
fn push_merge_flush(token: u64, flush: Option<MergeFlush>) -> Result<bool, i32> {
    let Some(MergeFlush { gpu_id, pdb, epoch }) = flush else {
        return Ok(false);
    };
    let res = pushed_only_invalidate(gpu_id, pdb, PteUpdate::Downgrade);
    finish_detached_downgrade_flush(token, Some(epoch), res.is_ok());
    res.map(|()| true)
}

/// A merge of one block, up to its 2 MiB PTE.
#[inline(never)]
fn merge_prepare_2m_pushed(
    token: u64,
    expected_pdb: Option<uvm_push::Phys>,
    window: u64,
) -> Result<bool, i32> {
    let mut flush = None;
    {
        let mut g = PtGuard::lock();
        let Some(tree) = live_tree_mut(&mut g, token, expected_pdb) else {
            return Err(-19);
        };
        if tree.slot(window) == mm::SlotState::Table {
            detach_table(tree, window, &mut flush);
        }
    }
    push_merge_flush(token, flush)
}

/// Takes the CPU's PTEs of the block at `at`, with which the next pass of a migrate to `end` begins, while the last
/// copies of this one run. Otherwise the copy engine waits for that. If the CPU touches a page in between, it gets the
/// PTE back, and the next pass takes it again. Only for a block that moves as a whole.
#[inline(never)]
pub(super) fn unmap_cpu_ahead(range: &ManagedRange, at: u64, end: u64) {
    let found = geometry(range).and_then(|geo| geo.block_index(at).and_then(|i| Some((i, geo.block(i)?))));
    let Some((i, block)) = found.filter(|(i, b)| b.start >= at && b.end < end && !is_slot_dead(range, *i)) else {
        return;
    };
    let guard = BlockGuard::try_lock(range.owner, block.window());
    if let Some((_, Some(s5))) = guard.as_ref().and_then(|_| slot_live_mut(range, i)) {
        let mapped = s5.residency.cpu_mapped;
        unmap_cpu_runs(range.mapping, block.window(), &mapped);
        s5.residency.apply_unmap_cpu(&mapped);
    }
}

/// The most a pass copies from [`merge_ahead`] on until a block that lost its PTEs has one again: 4 MiB, about 0.16 ms.
const MERGE_AHEAD_PAGES: u32 = 1024;

/// Takes the tables of the blocks in `[at, stop)` out before the first of them is copied, with one invalidate for all.
/// [`prefetch`] then queues these blocks. Without it each is copied alone and waited for, because its merge comes after
/// the copy. Stock waits for neither: the merge is part of the push with the PTE, which waits for the copy on the GPU
/// (uvm_va_block.c:8315, 6478-6520).
///
/// From here on until its 2 MiB PTE the GPU faults on a merged block, also on pages that had a PTE. [`MergePass::plan`]
/// keeps that short and may move `stop` for it: there the caller finishes all copies and calls this again.
///
/// Only while nothing is queued: the wait for the invalidate, under `managed_sem`, must not be one for copies. The
/// caller holds `nv_rs_uvm_lock`, so the process gets no other tree before the end of the pass.
#[inline(never)]
pub(super) fn merge_ahead(
    range: &ManagedRange,
    token: u64,
    at: u64,
    stop: &mut u64,
    window: &mut FaultBatchState,
) -> Result<(), NvStatus> {
    let Some(geo) = geometry(range) else {
        return Ok(());
    };
    // also not in the middle of a section whose first blocks were there already
    let Some(first) = geo.block_index(at).filter(|_| window.n_maps == 0 && !window.merged_from_on(at)) else {
        return Ok(());
    };
    let sole = owner_trees(range.owner, &mut [0; 16]) == 1;
    let pass = MergePass { range, geo, token, first, at, stop: *stop, sole };
    let gpu_id = {
        let mut g = PtGuard::lock();
        let Some(tree) = find_tree_mut(&mut g, token) else {
            return Err(status::INVALID_STATE);
        };
        // most migrates find no table, and look no further
        let blocks = (0..).map_while(|n| pass.block(n));
        if blocks.filter(|block| tree.window_has_table(block.window())).take(2).count() < 2 {
            return Ok(());
        }
        tree.gpu_id
    };
    let chunks = {
        let mut vp = VramPoolGuard::lock();
        let st = vram_pool(&mut vp);
        if st.active && st.gpu_id == gpu_id { st.pool.free_count() } else { 0 }
    };
    let take = pass.plan(chunks, stop);
    let (mut merged, mut flush) = (0u32, None);
    for n in (0..u32::BITS).filter(|n| take >> n & 1 != 0) {
        // the lock of the block was let go since the plan
        if let Some(block) = pass.block(n) {
            let look = pass.look(n, &block, Some(&mut flush));
            merged |= u32::from(look.table && look.has_ptes) << n;
        }
    }
    push_merge_flush(token, flush).map_err(|_| status::INVALID_STATE)?;
    (window.merged, window.merged_from) = (merged, at & !(PAGE_2M - 1));
    Ok(())
}

/// What [`merge_ahead`] knows of the rest of a pass.
struct MergePass<'a> {
    range: &'a ManagedRange,
    geo: RangeGeometry,
    token: u64,
    /// The block of `at`.
    first: usize,
    at: u64,
    stop: u64,
    /// The process has no other tree. The marks of a block do not say in which tree its PTEs are.
    sole: bool,
}

/// What [`merge_ahead`] sees of a block.
#[derive(Default)]
struct MergeLook {
    /// The pages that are not in video memory.
    to_copy: u32,
    needs_chunk: bool,
    has_ptes: bool,
    /// It has a table, and would be queued without it.
    table: bool,
    /// It would not be queued either way: the migrate waits for its copy, and so for all copies before it.
    alone: bool,
}

impl MergePass<'_> {
    /// The `n`-th block from `at` on.
    fn block(&self, n: u32) -> Option<Block> {
        self.geo.block(self.first + n as usize).filter(|block| block.start < self.stop)
    }

    /// Looks at the `n`-th block. With `flush` it also takes the table out, if there is a [`MergeLook::table`].
    #[inline(never)]
    fn look(&self, n: u32, block: &Block, flush: Option<&mut Option<MergeFlush>>) -> MergeLook {
        let i = self.first + n as usize;
        if is_slot_dead(self.range, i) {
            return MergeLook::default();
        }
        // Never waits for a block: others may have lost their PTEs already.
        let guard = BlockGuard::try_lock(self.range.owner, block.window());
        let live = guard.as_ref().and_then(|_| slot_live_mut(self.range, i));
        let Some((b, Some(s5))) = live else {
            // never touched, or busy: then it gets its chunk from whoever is at it
            return MergeLook {
                to_copy: block.num_pages() as u32,
                needs_chunk: guard.is_some(),
                ..MergeLook::default()
            };
        };
        let r = &s5.residency;
        let has_ptes = !r.gpu_mapped_vid.is_empty();
        let mut look = MergeLook {
            to_copy: b.live_mask.and_not(&r.gpu_resident).weight(),
            needs_chunk: r.vram_chunk.is_none(),
            has_ptes,
            table: false,
            alone: !block.is_full_window()
                || block.start < self.at
                || block.end >= self.stop
                || !b.live_mask.is_full()
                || !r.gpu_mapped_sys.is_empty()
                || r.last_ce_payload != 0
                || r.lost_on_session_stop
                || r.unquiesced_session_fence
                || has_ptes && !self.sole,
        };
        if !look.alone {
            let mut g = PtGuard::lock();
            if let Some(tree) = find_tree_mut(&mut g, self.token)
                && tree.window_has_table(block.window())
            {
                look.table = true;
                if let Some(flush) = flush {
                    detach_table(tree, block.window(), flush);
                }
            }
        }
        look
    }

    /// Which blocks lose their tables: bit n is the `n`-th block.
    ///
    /// A block that loses its PTEs has none until all copies up to its own are done. Where the migrate waits for a block
    /// behind it, it waits for the copies up to that one too. More than [`MERGE_AHEAD_PAGES`] are too many. A block for
    /// which the pool has none of its `chunks` left counts as more: it waits for an eviction or for RM.
    ///
    /// Where that would be exceeded the section ends (`stop`), if two tables go before it. One alone is left to
    /// [`prefetch`], where its merge and its copy share one wait. Tables further on may be worth an earlier end of the
    /// section, so that the next one takes them. That end is one more wait, so it needs three.
    #[inline(never)]
    fn plan(&self, mut chunks: usize, stop: &mut u64) -> u32 {
        let (mut take, mut ptes, mut to_copy) = (0u32, 0u32, 0u32);
        // the next range is not looked at
        let (mut from, mut end) = (self.at, self.stop.min(self.range.end()));
        let pays = |take: u32, from: u64| take.count_ones() >= if from == self.at { 2 } else { 3 };
        for n in 0..u32::BITS {
            let Some(block) = self.block(n) else {
                break;
            };
            let look = self.look(n, &block, None);
            to_copy += look.to_copy;
            let no_chunk = look.needs_chunk && chunks == 0;
            if no_chunk {
                to_copy += MERGE_AHEAD_PAGES + 1;
            }
            chunks -= usize::from(look.needs_chunk && !no_chunk);
            let loses_ptes = look.table && look.has_ptes;
            if to_copy > MERGE_AHEAD_PAGES
                && (loses_ptes || ptes != 0 && (look.alone || no_chunk))
            {
                if pays(take, from) {
                    end = block.start;
                    break;
                }
                (take, ptes, from) = (0, 0, self.at);
                if loses_ptes {
                    (from, to_copy) = (block.start, look.to_copy);
                }
            }
            take |= u32::from(look.table) << n;
            ptes |= u32::from(loses_ptes) << n;
        }
        if !pays(take, from) {
            return 0;
        }
        if from != self.at {
            *stop = from;
            return 0;
        }
        *stop = end;
        take
    }
}

/// Whether PTEs in `window` need a page table that an ioctl without the RM API node's lock does not make, because it
/// could not be in video memory (`vid_pt_alloc`). `leaf_2m`: the window gets one 2 MiB PTE.
fn table_needs_rm(tree: &SysmemPageTree, window: u64, leaf_2m: bool) -> bool {
    !rmapi_lock_held()
        && unsafe { nv_rs_uvm_pt_location_vid() }
        && tree.window_needs_table(window, leaf_2m)
}

/// Writes VID PTEs (`GENERIC_MEMORY 0x06`, `VOL=0`, `prot`) for `mask` into tree `token`. `expected_pdb`: the fault
/// service's, which does not keep the tree from going; None: an ioctl's, under `nv_rs_uvm_lock`. ENOMEM also where an
/// ioctl [needs RM](table_needs_rm) for the page table.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn map_vid_into_tree(
    b: &BlockBacking,
    token: u64,
    expected_pdb: Option<uvm_push::Phys>,
    window: u64,
    mask: &PageMask,
    vram_phys: u64,
    pte_size: mm::PteSize,
    prot: Protection,
) -> Result<(), i32> {
    let pte_2m = (pte_size == mm::PteSize::Pte2M && (vram_phys & (PAGE_2M - 1)) == 0)
        .then(|| mm::make_vid_pte(vram_phys, prot));
    let pte_4k = |page: usize| mm::make_vid_pte(vram_phys + page as u64 * PAGE_4K, prot);
    let mut g = PtGuard::lock();
    let Some(tree) = live_tree_mut(&mut g, token, expected_pdb) else {
        return Err(-19);
    };
    if expected_pdb.is_none() && table_needs_rm(tree, window, pte_2m.is_some() && mask.is_full()) {
        return Err(ENOMEM);
    }
    b.note_gpu_pte_write();
    let r = match mm::map_window(tree, window, mask, pte_2m, &pte_4k) {
        Ok(MapResult::NeedsMerge) => mm::map_window(tree, window, mask, None, &pte_4k),
        other => other,
    }
    .map_err(|_| ENOMEM)?;
    match r {
        MapResult::Mapped2M => {
            BLOCKS_2M.fetch_add(1, Ordering::Relaxed);
            S5_VID_MAPS_2M.fetch_add(1, Ordering::Relaxed);
        }
        MapResult::Mapped4K => {
            BLOCKS_4K.fetch_add(1, Ordering::Relaxed);
            S5_VID_MAPS_4K.fetch_add(1, Ordering::Relaxed);
        }
        MapResult::NeedsMerge => {}
    }
    Ok(())
}

/// Writes remote SYS PTEs (`SYS_COH`, `VOL=1`, `GENERIC_MEMORY 0x06`, `prot`) for `mask` into tree `token`.
/// Resolves CPU DMA addresses strictly BEFORE taking `PtGuard`. Uses 2 MiB leaf PTEs for order-9 chunks,
/// 64 KiB dual-PDE big PTEs for order-4 chunks (O8b), and batched 4 KiB PTEs otherwise.
///
/// The caller marks the pages as mapped before: an error may leave some of them with a PTE, and a PTE without a mark would
/// stay when its page moves. A mark without a PTE only costs an invalidate.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn map_sys_into_tree(
    b: &BlockBacking,
    token: u64,
    gpu_id: u32,
    expected_pdb: Option<uvm_push::Phys>,
    window: u64,
    mask: &PageMask,
    pte_size: mm::PteSize,
    prot: Protection,
    dma_addrs: &mut [u64; PAGES_PER_BLOCK],
) -> Result<(), i32> {
    let (chunk2m, first_dma) = resolve_copy_dmas(b, gpu_id, mask, dma_addrs)?;
    let mask_64k = if chunk2m { 0 } else { b.chunk_64k_mask() };
    let pte_2m = (pte_size == mm::PteSize::Pte2M
        && SYS_2M.load(Ordering::Relaxed) != 0
        && chunk2m
        && (first_dma & (PAGE_2M - 1)) == 0)
        .then(|| mm::make_sys_pte(first_dma, prot));
    let pte_4k = |page: usize| {
        let dma = if chunk2m {
            first_dma + page as u64 * PAGE_4K
        } else {
            dma_addrs[page]
        };
        mm::make_sys_pte(dma, prot)
    };
    let mut g = PtGuard::lock();
    let Some(tree) = live_tree_mut(&mut g, token, expected_pdb) else {
        return Err(-19);
    };
    b.note_gpu_pte_write();
    let r = if pte_2m.is_none() && mask_64k != 0 {
        let pte_64k = |sub: usize| -> Option<u64> {
            let dma = dma_addrs[sub * 16];
            ((dma & (PAGE_64K - 1)) == 0).then(|| mm::make_sys_pte(dma, prot))
        };
        tree.map_window_with_64k(window, mask, mask_64k, &pte_64k, &pte_4k)
            .map(|()| MapResult::Mapped4K)
            .map_err(|_| ENOMEM)?
    } else {
        match mm::map_window(tree, window, mask, pte_2m, &pte_4k) {
            Ok(MapResult::NeedsMerge) => mm::map_window(tree, window, mask, None, &pte_4k),
            other => other,
        }
        .map_err(|_| ENOMEM)?
    };
    match r {
        MapResult::Mapped2M => {
            BLOCKS_2M.fetch_add(1, Ordering::Relaxed);
        }
        MapResult::Mapped4K => {
            BLOCKS_4K.fetch_add(1, Ordering::Relaxed);
        }
        MapResult::NeedsMerge => {}
    }
    Ok(())
}

/// Sees to it that `window` has a 4 KiB table in tree `token` and no 2 MiB PTE, for 4 KiB PTEs that are written when a
/// copy is done. The table is made while the copy runs, also beside a 64 KiB table, and nothing that needs memory is
/// left for later. `false`: there is no such table, or the VA space goes.
#[inline(never)]
fn table_ahead(token: u64, expected_pdb: Option<uvm_push::Phys>, window: u64) -> bool {
    let mut g = PtGuard::lock();
    let Some(tree) = live_tree_mut(&mut g, token, expected_pdb) else {
        return false;
    };
    tree.pde0_alloc(window)
        .is_some_and(|(p0, i0)| tree.attach_small_table(p0, i0).is_some())
}

/// Has `map` write PTEs of `size`, or 4 KiB PTEs where a 2 MiB PTE does not go in (ENOMEM). That is so while the slot
/// has a detached 4 KiB table and the invalidate of any such table, also of another block, is not confirmed. A fault
/// that is refused ends its channel, and a migrate with the RM API node's lock has no later try. A migrate without that
/// lock still gets ENOMEM and comes back with it, because it makes no table ([`map_vid_into_tree`]).
fn map_2m_or_4k(
    size: mm::PteSize,
    mut map: impl FnMut(mm::PteSize) -> Result<(), i32>,
) -> Result<(), i32> {
    match map(size) {
        Err(ENOMEM) if size == mm::PteSize::Pte2M => map(mm::PteSize::Pte4K),
        other => other,
    }
}

/// Outcome of an S5/S6 GPU migration or fault service execution.
enum S5ExecOutcome {
    Done,
    Gone,
    NotManaged,
    NoMemory,
    /// The pool is empty and RM may have more ([`EmptyPool::Grow`], migrates only): the caller must drop `managed_sem`,
    /// fill the pool and go on with this block.
    NeedChunk,
    /// The pool is empty and the refill work is about to fill it ([`EmptyPool::Wait`], GPU faults only).
    Later,
    /// Stage S6 (`uvm_managed=4`): pool is empty at `cap_chunks` (or physical RM OOM); caller must drop its
    /// faulting `BlockGuard`, call [`try_evict_for_gpu`], re-acquire `BlockGuard`, and retry once.
    NeedEvict,
    ChannelErr(i32),
}

enum EvictVictimErr {
    Retryable,
    ChannelErr(i32),
}

enum EvictAttempt {
    Reclaimed(mm::VramChunk),
    FromPool(mm::VramChunk),
    NothingEvictable,
    ChannelErr(i32),
}

/// Stage S6 (`plan_evict_block_to_cpu_into`): evicts one cold victim VRAM block to CPU under `ManagedRead` +
/// victim's `BlockGuard` alone (caller holds ZERO other `BlockGuard`s, `lock_order.rs`). Enforces invariants I1–I4:
/// `RevokeGpuVid(ACK_GLOBALLY|SYSMEMBAR) -> EnsureCpuChunk(account=false) -> CeCopyToCpuAndWait -> UpdateResidencyCpu
/// -> RecycleOrReleaseVramChunk`. Never maps CPU or takes `mmap_lock` (I1).
#[inline(never)]
fn execute_evict_victim_block(
    v_range: &ManagedRange,
    v_b: &BlockBacking,
    v_s5: &mut S5Block,
    v_block: &Block,
    expected_chunk: mm::VramChunk,
    cross_owner: bool,
    scratch: &mut S5Scratch,
) -> Result<(mm::VramChunk, bool), EvictVictimErr> {
    if v_s5.residency.vram_chunk != Some(expected_chunk) || v_s5.residency.lost_on_session_stop {
        return Err(EvictVictimErr::Retryable);
    }
    let ch_valid = uvm_ch_valid(expected_chunk.gpu_id);
    let ctx = mm::EvictContext {
        uvm_ch_valid: ch_valid,
        recycle: true,
        cross_owner,
    };
    mm::plan_evict_block_to_cpu_into(
        v_block,
        &v_b.live_mask,
        &v_s5.residency,
        &ctx,
        &mut scratch.masks,
        &mut scratch.plan,
    );
    match scratch.plan.outcome() {
        mm::PlanOutcome::Planned => {}
        mm::PlanOutcome::ChannelInvalid => return Err(EvictVictimErr::ChannelErr(-5)),
        _ => return Err(EvictVictimErr::Retryable),
    }

    let n_steps = scratch.plan.len();
    let has_ce_copy = scratch.plan.steps()[..n_steps]
        .iter()
        .any(|s| matches!(s, mm::PlanStep::CeCopyToCpuAndWait { .. }));
    let mut deferred_revoke_pdbs = [uvm_push::Phys::ZERO; 16];
    let mut n_deferred_revoke = 0usize;
    let mut deferred_over = false;
    let mut did_ce_copy = false;
    let mut result: Option<(mm::VramChunk, bool)> = None;
    for si in 0..n_steps {
        let step = scratch.plan.steps()[si];
        match step {
            mm::PlanStep::RevokeGpuVid { .. } => {
                let fuse_gpu = has_ce_copy.then_some(expected_chunk.gpu_id);
                match revoke_gpu_trees_for_fuse(
                    v_range.owner,
                    v_block.window(),
                    &scratch.masks.gpu_revoke,
                    fuse_gpu,
                    &mut deferred_revoke_pdbs,
                ) {
                    Ok((n_def, over)) => {
                        if n_def == 0 {
                            if over {
                                v_s5.residency.gpu_mapped_vid.clear_all_in_place();
                                v_s5.residency.gpu_mapped_sys.clear_all_in_place();
                            } else {
                                v_s5.residency.apply_revoke_gpu_vid(&scratch.masks.gpu_revoke);
                            }
                        } else {
                            n_deferred_revoke = n_def;
                            deferred_over = over;
                        }
                    }
                    Err(e) => return Err(EvictVictimErr::ChannelErr(e)),
                }
            }
            mm::PlanStep::EnsureCpuChunk {
                allocate,
                zero_nowhere,
                account,
                order9,
            } => {
                let actual_order9 = match ensure_cpu_chunk_s5(
                    v_b,
                    allocate,
                    zero_nowhere,
                    account,
                    order9,
                    &scratch.masks.zero_pages,
                    &scratch.masks.copy_pages,
                ) {
                    Ok(v) => v,
                    Err(_) => {
                        if n_deferred_revoke > 0 {
                            let mut flush_ok = true;
                            for &pdb in &deferred_revoke_pdbs[..n_deferred_revoke] {
                                if pushed_only_invalidate(
                                    expected_chunk.gpu_id,
                                    pdb,
                                    PteUpdate::Downgrade,
                                )
                                .is_err()
                                {
                                    flush_ok = false;
                                }
                            }
                            if flush_ok {
                                if deferred_over {
                                    v_s5.residency.gpu_mapped_vid.clear_all_in_place();
                                    v_s5.residency.gpu_mapped_sys.clear_all_in_place();
                                } else {
                                    v_s5.residency.apply_revoke_gpu_vid(&scratch.masks.gpu_revoke);
                                }
                            }
                        }
                        POPULATE_FAILED.fetch_add(1, Ordering::Relaxed);
                        return Err(EvictVictimErr::Retryable);
                    }
                };
                v_s5.residency.apply_cpu_chunk(actual_order9);
                if allocate {
                    POPULATED_OTHER.fetch_add(1, Ordering::Relaxed);
                }
            }
            mm::PlanStep::CeCopyToCpuAndWait { .. } => {
                let Some(chunk) = v_s5.residency.vram_chunk else {
                    if n_deferred_revoke > 0 {
                        for &pdb in &deferred_revoke_pdbs[..n_deferred_revoke] {
                            let _ = pushed_only_invalidate(
                                expected_chunk.gpu_id,
                                pdb,
                                PteUpdate::Downgrade,
                            );
                        }
                    }
                    return Err(EvictVictimErr::Retryable);
                };
                let (chunk2m, first_dma) = match resolve_copy_dmas(
                    v_b,
                    chunk.gpu_id,
                    &scratch.masks.copy_pages,
                    &mut scratch.dma_addrs,
                ) {
                    Ok(v) => v,
                    Err(_) => {
                        if n_deferred_revoke > 0 {
                            let mut flush_ok = true;
                            for &pdb in &deferred_revoke_pdbs[..n_deferred_revoke] {
                                if pushed_only_invalidate(
                                    expected_chunk.gpu_id,
                                    pdb,
                                    PteUpdate::Downgrade,
                                )
                                .is_err()
                                {
                                    flush_ok = false;
                                }
                            }
                            if flush_ok {
                                if deferred_over {
                                    v_s5.residency.gpu_mapped_vid.clear_all_in_place();
                                    v_s5.residency.gpu_mapped_sys.clear_all_in_place();
                                } else {
                                    v_s5.residency.apply_revoke_gpu_vid(&scratch.masks.gpu_revoke);
                                }
                            }
                        }
                        return Err(EvictVictimErr::Retryable);
                    }
                };
                let rev_n = n_deferred_revoke;
                n_deferred_revoke = 0;
                match ce_revoke_and_copy_to_cpu(
                    chunk.gpu_id,
                    &deferred_revoke_pdbs[..rev_n],
                    chunk.phys_base,
                    &scratch.masks.copy_pages,
                    chunk2m,
                    first_dma,
                    &scratch.dma_addrs,
                ) {
                    Ok((_build, _payload)) => {
                        if rev_n > 0 {
                            if deferred_over {
                                v_s5.residency.gpu_mapped_vid.clear_all_in_place();
                                v_s5.residency.gpu_mapped_sys.clear_all_in_place();
                            } else {
                                v_s5.residency.apply_revoke_gpu_vid(&scratch.masks.gpu_revoke);
                            }
                        }
                        if v_b.flags() & BLOCK_LEAKED == 0 {
                            v_s5.residency.last_ce_payload = 0;
                            v_s5.residency.last_ce_session = 0;
                            v_s5.last_ce_build = 0;
                        }
                        did_ce_copy = true;
                    }
                    Err(err) => {
                        if let Some((build, payload)) = err.submitted {
                            if v_s5.residency.last_ce_payload != 0
                                && v_s5.residency.last_ce_session != build
                            {
                                v_s5.residency.unquiesced_session_fence = true;
                            }
                            v_s5.last_ce_gpu_id = chunk.gpu_id;
                            v_s5.last_ce_build = build;
                            v_s5.residency.last_ce_session = build;
                            v_s5.residency.last_ce_payload = payload;
                            v_b.flags.fetch_or(BLOCK_LEAKED, Ordering::Release);
                        }
                        return Err(EvictVictimErr::ChannelErr(err.errno));
                    }
                }
            }
            mm::PlanStep::UpdateResidencyCpu { .. } => {
                v_s5.residency
                    .apply_residency_cpu(&scratch.masks.residency_migrated, None, 0);
                if did_ce_copy {
                    S5_CPU_MIGRATIONS.fetch_add(1, Ordering::Relaxed);
                }
            }
            mm::PlanStep::RecycleOrReleaseVramChunk {
                chunk,
                scrub_full_chunk,
                ..
            } => {
                v_s5.residency.apply_detach_vram_chunk();
                v_s5.lru_slot = mm::VRAM_LRU_NONE;
                result = Some((chunk, scrub_full_chunk));
            }
            _ => {}
        }
    }
    result.ok_or(EvictVictimErr::Retryable)
}

/// Finds the active S5 block matching `(owner, block_start)` under `ManagedRead`.
fn find_s5_block_by_start(
    table: &KernelVec<ManagedRange>,
    owner: usize,
    block_start: u64,
) -> Option<(usize, usize, Block)> {
    for (ri, range) in table.iter().enumerate() {
        if !range.active || !range.tracked || range.owner != owner || !is_s5(range) {
            continue;
        }
        let Some(geo) = geometry(range) else {
            continue;
        };
        let Some(i) = geo.block_index(block_start) else {
            continue;
        };
        let Some(block) = geo.block(i) else {
            continue;
        };
        if block.start != block_start {
            continue;
        }
        let SlotView::Live(b, _) = slot_view(range, i) else {
            continue;
        };
        if b.live > 0 {
            return Some((ri, i, block));
        }
    }
    None
}

/// Stage S6 bounded LRU victim eviction (`lock_order::servicer_s6_evict_and_fault` / `uvm_migrate_gpu_s6_evict`).
///
/// Caller MUST hold `ManagedRead` and MUST NOT hold ANY `BlockGuard` (strictly single-Block-at-a-time: zero AB-BA
/// or same-bucket deadlock). Acquires victim `BlockGuard` non-blockingly via `BlockGuard::try_lock`, evicts the cold
/// victim to CPU via CE, drops victim `BlockGuard`, finishes LRU accounting, and if `victim_owner != target_owner`
/// CE-zeroes the entire 2 MiB chunk (`ce_zero_full_vram_chunk`) before returning it (0 cross-process VRAM leakage).
#[inline(never)]
fn try_evict_for_gpu(
    r: &ManagedRead,
    gpu_id: u32,
    target_owner: usize,
    exclude_start: u64,
) -> EvictAttempt {
    let table = ranges(r);
    let mut pass: Option<mm::EvictionPass> = None;
    for _attempt in 0..mm::VRAM_EVICT_MAX_ATTEMPTS {
        let cand = {
            let mut vp = VramPoolGuard::lock();
            let st = vram_pool(&mut vp);
            if st.pool.is_invalid() {
                return EvictAttempt::ChannelErr(-5);
            }
            if !st.active || st.gpu_id != gpu_id {
                return EvictAttempt::NothingEvictable;
            }
            if let Some(c) = st.pool.pop_chunk() {
                if st.pool.try_arm_refill() {
                    unsafe { nv_rs_uvm_r620_vram_refill_kick_locked() };
                }
                return EvictAttempt::FromPool(c);
            }
            // RM refused the last chunk. `note_video_free` says when a program frees memory, but there are other ways, such
            // as a mapping in BAR1 that goes later. So the refill work asks again too, at most ten times a second. Without
            // `try_arm_refill`, because an urgent kick must not wait for this one.
            if st.pool.needs_refill() {
                unsafe { nv_rs_uvm_r620_vram_refill_kick_deferred_locked() };
            }
            let evict_pass = *pass.get_or_insert_with(|| st.lru_begin_eviction_pass());
            let Some(c) = st.lru_pick_victim_for_pass(
                gpu_id,
                Some((target_owner as u64, exclude_start)),
                evict_pass,
            ) else {
                return EvictAttempt::NothingEvictable;
            };
            c
        };
        let evict_pass = pass.unwrap_or(mm::EvictionPass::NONE);

        let victim_owner = cand.owner as usize;
        let Some((v_ri, v_idx, v_block)) = find_s5_block_by_start(table, victim_owner, cand.block_start)
        else {
            let mut vp = VramPoolGuard::lock();
            let _ = vram_pool(&mut vp).lru_abort_eviction_for_pass(
                cand.slot,
                cand.chunk.slab_id,
                cand.reservation,
                true,
                evict_pass,
            );
            S6_EVICT_SKIPPED.fetch_add(1, Ordering::Relaxed);
            continue;
        };
        let Some(v_range) = table.as_slice().get(v_ri) else {
            let mut vp = VramPoolGuard::lock();
            let _ = vram_pool(&mut vp).lru_abort_eviction_for_pass(
                cand.slot,
                cand.chunk.slab_id,
                cand.reservation,
                true,
                evict_pass,
            );
            S6_EVICT_SKIPPED.fetch_add(1, Ordering::Relaxed);
            continue;
        };
        let SlotView::Live(v_b, _) = slot_view(v_range, v_idx) else {
            let mut vp = VramPoolGuard::lock();
            let _ = vram_pool(&mut vp).lru_abort_eviction_for_pass(
                cand.slot,
                cand.chunk.slab_id,
                cand.reservation,
                true,
                evict_pass,
            );
            S6_EVICT_SKIPPED.fetch_add(1, Ordering::Relaxed);
            continue;
        };

        let Some(victim_guard) = BlockGuard::try_lock(victim_owner, v_block.window()) else {
            let mut vp = VramPoolGuard::lock();
            let _ = vram_pool(&mut vp).lru_abort_eviction_for_pass(
                cand.slot,
                cand.chunk.slab_id,
                cand.reservation,
                true,
                evict_pass,
            );
            S6_EVICT_SKIPPED.fetch_add(1, Ordering::Relaxed);
            continue;
        };

        let evict_res = {
            let Some(scratch) = scratch_for_block(&victim_guard) else {
                drop(victim_guard);
                let mut vp = VramPoolGuard::lock();
                let _ = vram_pool(&mut vp).lru_abort_eviction_for_pass(
                    cand.slot,
                    cand.chunk.slab_id,
                    cand.reservation,
                    true,
                    evict_pass,
                );
                return EvictAttempt::NothingEvictable;
            };
            let Some((_, Some(v_s5))) = slot_live_mut(v_range, v_idx) else {
                drop(victim_guard);
                let mut vp = VramPoolGuard::lock();
                let _ = vram_pool(&mut vp).lru_abort_eviction_for_pass(
                    cand.slot,
                    cand.chunk.slab_id,
                    cand.reservation,
                    true,
                    evict_pass,
                );
                S6_EVICT_SKIPPED.fetch_add(1, Ordering::Relaxed);
                continue;
            };
            let cross_owner = victim_owner != target_owner;
            execute_evict_victim_block(
                v_range,
                v_b,
                v_s5,
                &v_block,
                cand.chunk,
                cross_owner,
                scratch,
            )
        };
        drop(victim_guard);

        match evict_res {
            Ok((chunk, scrub_full_chunk)) => {
                {
                    let mut vp = VramPoolGuard::lock();
                    let _ = vram_pool(&mut vp).lru_finish_eviction_reclaimed(
                        cand.slot,
                        chunk.slab_id,
                        cand.reservation,
                    );
                }
                if scrub_full_chunk
                    && let Err(err) = ce_zero_full_vram_chunk(gpu_id, chunk.phys_base)
                {
                    release_or_quarantine_vram_chunk(chunk, FlushOutcome::Failed);
                    return EvictAttempt::ChannelErr(err.errno);
                }
                S6_EVICTIONS.fetch_add(1, Ordering::Relaxed);
                return EvictAttempt::Reclaimed(chunk);
            }
            Err(EvictVictimErr::ChannelErr(e)) => {
                let mut vp = VramPoolGuard::lock();
                let _ = vram_pool(&mut vp).lru_abort_eviction_for_pass(
                    cand.slot,
                    cand.chunk.slab_id,
                    cand.reservation,
                    true,
                    evict_pass,
                );
                return EvictAttempt::ChannelErr(e);
            }
            Err(EvictVictimErr::Retryable) => {
                let mut vp = VramPoolGuard::lock();
                let _ = vram_pool(&mut vp).lru_abort_eviction_for_pass(
                    cand.slot,
                    cand.chunk.slab_id,
                    cand.reservation,
                    true,
                    evict_pass,
                );
                S6_EVICT_SKIPPED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    EvictAttempt::NothingEvictable
}

/// Executes `plan_make_resident_gpu_into` for one S5/S6 block (`scratch.target` holds the window-relative target mask).
/// Runs under `ManagedRead` + `BlockGuard`; never takes RM or global UVM locks.
/// When the block needs a VRAM chunk and `UvmPmmPool` is empty ([`VramPoolState::when_empty`]), a migrate returns
/// `S5ExecOutcome::NeedChunk` while RM may have more, and a GPU fault `S5ExecOutcome::Later`, but not for longer than
/// [`VRAM_WAIT_NS`]; at `cap_chunks` (or RM OOM), mode 4 (when `allow_evict`) returns `S5ExecOutcome::NeedEvict`;
/// otherwise it falls back cleanly to `PoolEmptySysmemFallback`.
/// Always balances LRU pin/unpin on exit (moving migrated blocks to MRU tail, or idle blocks to UNUSED).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_make_resident_gpu(
    range: &ManagedRange,
    b: &BlockBacking,
    s5: &mut S5Block,
    block: &Block,
    token: u64,
    gpu_id: u32,
    gpu_minor: u8,
    expected_pdb: Option<uvm_push::Phys>,
    is_fault_service: bool,
    allow_evict: bool,
    pre_pinned: bool,
    scratch: &mut S5Scratch,
    batch: Option<&mut FaultBatchState>,
) -> S5ExecOutcome {
    let evict_mode = mm::is_evict_mode(mode());
    let mut pinned_lru: Option<(u32, u32)> = if pre_pinned
        && let Some(c) = s5.residency.vram_chunk
        && s5.lru_slot != mm::VRAM_LRU_NONE
    {
        Some((s5.lru_slot, c.slab_id))
    } else if evict_mode
        && let Some(c) = s5.residency.vram_chunk
        && s5.lru_slot != mm::VRAM_LRU_NONE
    {
        let pinned = {
            let mut vp = VramPoolGuard::lock();
            vram_pool(&mut vp).lru_pin(s5.lru_slot, c.slab_id)
        };
        pinned.then_some((s5.lru_slot, c.slab_id))
    } else {
        None
    };

    let outcome = execute_make_resident_gpu_inner(
        range,
        b,
        s5,
        block,
        token,
        gpu_id,
        gpu_minor,
        expected_pdb,
        is_fault_service,
        allow_evict && evict_mode,
        evict_mode,
        &mut pinned_lru,
        scratch,
        batch,
    );

    if let Some((slot, slab_id)) = pinned_lru {
        let unused = s5.residency.gpu_resident.is_empty();
        let mut vp = VramPoolGuard::lock();
        let _ = vram_pool(&mut vp).lru_unpin(slot, slab_id, unused);
    }
    outcome
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_make_resident_gpu_inner(
    range: &ManagedRange,
    b: &BlockBacking,
    s5: &mut S5Block,
    block: &Block,
    token: u64,
    gpu_id: u32,
    gpu_minor: u8,
    expected_pdb: Option<uvm_push::Phys>,
    is_fault_service: bool,
    allow_evict: bool,
    evict_mode: bool,
    pinned_lru: &mut Option<(u32, u32)>,
    scratch: &mut S5Scratch,
    mut batch: Option<&mut FaultBatchState>,
) -> S5ExecOutcome {
    let mut force_pool_empty = false;
    let can_grow = !is_fault_service;

    for _attempt in 0..2 {
        let ch_valid = uvm_ch_valid(gpu_id);
        let (pool_has_chunk, empty) = if force_pool_empty {
            (false, EmptyPool::Sysmem)
        } else if s5.residency.vram_chunk.is_some() {
            (true, EmptyPool::Sysmem)
        } else {
            let mut vp = VramPoolGuard::lock();
            let st = vram_pool(&mut vp);
            if !st.active || st.gpu_id != gpu_id {
                (false, EmptyPool::Sysmem)
            } else if st.pool.free_count() > 0 {
                (true, EmptyPool::Sysmem)
            } else {
                (false, st.when_empty(can_grow, ChannelStopGuard::lets_wait(range.owner), allow_evict))
            }
        };
        if ch_valid
            && !s5.residency.lost_on_session_stop
            && let Some(outcome) = empty.outcome()
        {
            return outcome;
        }
        // On a full-block pool-empty fallback during fault service, map the whole live block in one 2 MiB SYS PTE
        // instead of thrashing 4 KiB/64 KiB fragments while VRAM refill catches up (matching S4b sysmem behavior).
        if is_fault_service
            && s5.residency.vram_chunk.is_none()
            && !pool_has_chunk
            && block.is_full_window()
            && b.live_mask.is_full()
        {
            scratch.target = b.live_mask;
        }
        let target_live = scratch.target.and(&b.live_mask);
        let Some((target_slot, target_mapped, pdb, can_queue, inval_owed, scope)) = ({
            let mut g = PtGuard::lock();
            live_tree_mut(&mut g, token, expected_pdb).and_then(|t| {
                let slot = t.slot(block.window());
                let mapped = mm::target_mapped(t, block.window(), slot, &target_live, &s5.residency);
                // The marks stayed until here, so that a CPU fault or an eviction has an invalidate of its own while that
                // of the merge may still run. It is done, and the empty slot says that nothing was mapped since.
                if slot == mm::SlotState::Empty
                    && batch.as_deref().is_some_and(|bs| bs.merged_ahead(block.window()))
                {
                    s5.residency.gpu_mapped_vid.clear_all_in_place();
                }
                // A migrate maps at once what the end of its window might leave without a PTE. One that needs RM ends
                // the pass. A slot that loses its 4 KiB table takes no PTE while any such table is being invalidated.
                let can_queue = is_fault_service
                    || slot != mm::SlotState::Table && !table_needs_rm(t, block.window(), true);
                let scope = t.upgrade_scope(block.window());
                Some((slot, mapped, t.pdb(), can_queue, t.inval_owed(), scope))
            })
        }) else {
            return S5ExecOutcome::Gone;
        };
        let can_sys_2m =
            SYS_2M.load(Ordering::Relaxed) != 0 && (!b.populated() || (b.flags() & BLOCK_CHUNK_2M != 0));
        let ctx = mm::GpuMigrateContext {
            uvm_ch_valid: ch_valid,
            pool_has_chunk,
            target_slot,
            target_mapped,
            is_fault_service,
            can_sys_2m,
        };
        mm::plan_make_resident_gpu_into(
            block,
            &b.live_mask,
            &scratch.target,
            &s5.residency,
            &ctx,
            &mut scratch.masks,
            &mut scratch.plan,
        );

        // a pass of a migrate without RM's lock: what it cannot do as well as one with it is left to that
        let without_rm = !is_fault_service && !rmapi_lock_held();
        match scratch.plan.outcome() {
            mm::PlanOutcome::NoOp => return S5ExecOutcome::Done,
            mm::PlanOutcome::LostOnSessionStop | mm::PlanOutcome::BackingRetained => {
                return S5ExecOutcome::NotManaged;
            }
            mm::PlanOutcome::ChannelInvalid | mm::PlanOutcome::Sigbus => {
                return S5ExecOutcome::ChannelErr(-5);
            }
            mm::PlanOutcome::PoolEmptySysmemFallback => {
                if without_rm {
                    // the block would stay there: not before the migrate had RM's lock
                    return S5ExecOutcome::NoMemory;
                }
                S5_POOL_EMPTY_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            }
            mm::PlanOutcome::Planned => {
                let revoke = &scratch.masks.gpu_revoke;
                if without_rm && !revoke.is_empty() && !revoke.is_full() {
                    // Part of a 64 KiB PTE may go. Its split needs an invalidate by the runtime worker ([`SplitTlb`]),
                    // and while RM's lock is busy the whole PTE would go: the GPU would fault on the neighbours.
                    return S5ExecOutcome::NoMemory;
                }
            }
        }

        let mut did_map = false;
        let mut did_defer_map = false;
        let mut retry_pool_empty = false;
        let mut pending_ce: Option<(u64, u64)> = None;
        let record_ce_err = |b: &BlockBacking, s5: &mut S5Block, err: S5CeErr| -> S5ExecOutcome {
            if let Some((build, payload)) = err.submitted {
                if s5.residency.last_ce_payload != 0 && s5.residency.last_ce_session != build {
                    s5.residency.unquiesced_session_fence = true;
                }
                s5.last_ce_gpu_id = gpu_id;
                s5.last_ce_build = build;
                s5.residency.last_ce_session = build;
                s5.residency.last_ce_payload = payload;
                b.flags.fetch_or(BLOCK_LEAKED, Ordering::Release);
            }
            S5ExecOutcome::ChannelErr(err.errno)
        };
        let drain_pending_ce =
            |pending_ce: &mut Option<(u64, u64)>, b: &BlockBacking, s5: &mut S5Block| -> Result<(), S5ExecOutcome> {
                if let Some((build, payload)) = pending_ce.take() {
                    wait_ce_ticket(gpu_id, build, payload).map_err(|err| record_ce_err(b, s5, err))?;
                    if b.flags() & BLOCK_LEAKED == 0 {
                        s5.residency.last_ce_payload = 0;
                        s5.residency.last_ce_session = 0;
                        s5.last_ce_build = 0;
                    }
                }
                Ok(())
            };
        let n_steps = scratch.plan.len();
        for si in 0..n_steps {
            let step = scratch.plan.steps()[si];
            match step {
                mm::PlanStep::UpdateResidencyGpu | mm::PlanStep::MapGpuVid { .. } => {}
                // A merge takes the PTEs of the whole block. For a GPU fault it waits for the copy first, and for all
                // copies before it: the program goes on using the pages that have a PTE. A migrate saves that wait, its
                // invalidate goes behind the copy.
                mm::PlanStep::MergePrepare2M
                    if !is_fault_service || s5.residency.gpu_mapped_vid.is_empty() => {}
                _ => {
                    if let Err(outcome) = drain_pending_ce(&mut pending_ce, b, s5) {
                        return outcome;
                    }
                }
            }
            match step {
                mm::PlanStep::UnmapCpu { .. } => {
                    unmap_cpu_runs(range.mapping, block.window(), &scratch.masks.cpu_unmap);
                    s5.residency.apply_unmap_cpu(&scratch.masks.cpu_unmap);
                }
                mm::PlanStep::RevokeGpuRemote { .. } => {
                    match revoke_gpu_trees_pushed(range.owner, block.window(), &scratch.masks.gpu_revoke) {
                        Ok(over) => {
                            if over {
                                s5.residency.gpu_mapped_vid.clear_all_in_place();
                                s5.residency.gpu_mapped_sys.clear_all_in_place();
                            } else {
                                s5.residency.apply_revoke_gpu_sys(&scratch.masks.gpu_revoke);
                            }
                        }
                        Err(e) => return S5ExecOutcome::ChannelErr(e),
                    }
                }
                mm::PlanStep::EnsureVramChunk { .. } => {
                    let (popped, lru_slot, empty) = {
                        let mut vp = VramPoolGuard::lock();
                        let st = vram_pool(&mut vp);
                        let c = if st.active && st.gpu_id == gpu_id {
                            st.pool.pop_chunk()
                        } else {
                            None
                        };
                        if c.is_some() {
                            st.dry_since_ns = 0;
                        }
                        let slot = if let Some(chunk) = c
                            && evict_mode
                        {
                            st.lru_register(chunk, range.owner, block.start, true)
                        } else {
                            mm::VRAM_LRU_NONE
                        };
                        let empty = if c.is_none() && st.active && st.gpu_id == gpu_id {
                            st.when_empty(can_grow, ChannelStopGuard::lets_wait(range.owner), allow_evict)
                        } else {
                            EmptyPool::Sysmem
                        };
                        if st.active
                            && st.gpu_id == gpu_id
                            && (st.pool.try_arm_refill()
                                || (st.pool.free_count() == 0 && st.pending_len > 0))
                        {
                            unsafe { nv_rs_uvm_r620_vram_refill_kick_locked() };
                        }
                        (c, slot, empty)
                    };
                    if let Some(chunk) = popped {
                        s5.residency.apply_vram_chunk(chunk);
                        s5.vram_gpu_minor = gpu_minor;
                        if lru_slot != mm::VRAM_LRU_NONE {
                            s5.lru_slot = lru_slot;
                            *pinned_lru = Some((lru_slot, chunk.slab_id));
                        }
                    } else {
                        // someone else took the last chunk since the look above
                        if let Some(outcome) = empty.outcome() {
                            return outcome;
                        }
                        force_pool_empty = true;
                        retry_pool_empty = true;
                        break;
                    }
                }
                mm::PlanStep::KickVramPoolRefill => {
                    let mut vp = VramPoolGuard::lock();
                    let st = vram_pool(&mut vp);
                    if st.active && st.gpu_id == gpu_id && st.pool.try_arm_refill() {
                        unsafe { nv_rs_uvm_r620_vram_refill_kick_locked() };
                    }
                }
                mm::PlanStep::EnsureCpuChunk {
                    allocate,
                    zero_nowhere,
                    account,
                    order9,
                } => {
                    match ensure_cpu_chunk_s5(
                        b,
                        allocate,
                        zero_nowhere,
                        account,
                        order9,
                        &scratch.masks.zero_pages,
                        &scratch.masks.copy_pages,
                    ) {
                        Ok(actual_order9) => {
                            s5.residency.apply_cpu_chunk(actual_order9);
                            if allocate {
                                if is_fault_service {
                                    POPULATED_GPU.fetch_add(1, Ordering::Relaxed);
                                } else {
                                    POPULATED_OTHER.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                        Err(_) => {
                            POPULATE_FAILED.fetch_add(1, Ordering::Relaxed);
                            return S5ExecOutcome::NoMemory;
                        }
                    }
                }
                mm::PlanStep::CePopulateAndWait { .. } => {
                    let Some(chunk) = s5.residency.vram_chunk else {
                        return S5ExecOutcome::ChannelErr(-5);
                    };
                    let (chunk2m, first_dma) = match resolve_copy_dmas(
                        b,
                        gpu_id,
                        &scratch.masks.copy_pages,
                        &mut scratch.dma_addrs,
                    ) {
                        Ok(v) => v,
                        Err(_) => return S5ExecOutcome::NoMemory,
                    };
                    match ce_populate_vram_async(
                        gpu_id,
                        chunk.phys_base,
                        &scratch.masks.zero_pages,
                        &scratch.masks.copy_pages,
                        chunk2m,
                        first_dma,
                        &scratch.dma_addrs,
                    ) {
                        Ok((build, payload)) => {
                            // Record CE tracker on S5Block immediately before any later step or BlockGuard drop (I4).
                            if s5.residency.last_ce_payload != 0
                                && s5.residency.last_ce_session != build
                            {
                                s5.residency.unquiesced_session_fence = true;
                            }
                            s5.last_ce_gpu_id = gpu_id;
                            s5.last_ce_build = build;
                            s5.residency.last_ce_session = build;
                            s5.residency.last_ce_payload = payload;
                            pending_ce = Some((build, payload));
                        }
                        Err(err) => return record_ce_err(b, s5, err),
                    }
                }
                mm::PlanStep::UpdateResidencyGpu => {
                    s5.residency
                        .apply_residency_gpu(&scratch.masks.residency_migrated, 0, 0);
                    S5_GPU_MIGRATIONS.fetch_add(1, Ordering::Relaxed);
                }
                mm::PlanStep::UpdateResidencyCpu { .. } => {
                    s5.residency
                        .apply_residency_cpu(&scratch.masks.residency_migrated, None, 0);
                }
                mm::PlanStep::MergePrepare2M => {
                    match merge_prepare_2m_pushed(token, expected_pdb, block.window()) {
                        Ok(_) => {}
                        Err(-19) => {
                            if let Err(outcome) = drain_pending_ce(&mut pending_ce, b, s5) {
                                return outcome;
                            }
                            return S5ExecOutcome::Gone;
                        }
                        Err(e) => {
                            if let Err(outcome) = drain_pending_ce(&mut pending_ce, b, s5) {
                                return outcome;
                            }
                            return S5ExecOutcome::ChannelErr(e);
                        }
                    }
                }
                mm::PlanStep::MapGpuVid { pte_size, prot, .. } => {
                    let Some(chunk) = s5.residency.vram_chunk else {
                        if let Err(outcome) = drain_pending_ce(&mut pending_ce, b, s5) {
                            return outcome;
                        }
                        return S5ExecOutcome::ChannelErr(-5);
                    };
                    // `finish_fault_batch_maps` takes pages with a mark for ones that a fault was served for meanwhile, and
                    // leaves them alone. The mark may be from another tree of the process, though.
                    let can_defer = can_queue
                        && pending_ce.is_some()
                        && !s5.residency.gpu_mapped_vid.intersects(&scratch.masks.gpu_map_vid)
                        && (chunk.phys_base & (PAGE_2M - 1)) == 0
                        && batch.as_deref().is_some_and(|bs| bs.n_maps < FAULT_BATCH_MAX_MAPS);
                    let big = scratch.masks.gpu_map_vid.whole_big_pages().filter(|_| {
                        can_defer
                            && (pte_size == mm::PteSize::Pte2M
                                || is_fault_service && table_ahead(token, expected_pdb, block.window()))
                    });
                    if let Some(big) = big
                        && let Some((ce_build, ce_payload)) = pending_ce.take()
                        && let Some(bs) = batch.as_deref_mut()
                    {
                        if pte_size != mm::PteSize::Pte2M && scope.is_none() {
                            // The table may have brought a directory with it. That one is there when the PTEs are
                            // written, and only the window would be noted then.
                            bs.record_inval(gpu_id, pdb, None);
                        }
                        let _ = bs.push_pending_map(PendingBlockMap {
                            token,
                            pdb,
                            owner: range.owner,
                            window: block.window(),
                            vram_phys: chunk.phys_base,
                            ce_build,
                            ce_payload,
                            slab_id: chunk.slab_id,
                            big,
                            prot,
                            by_fault: is_fault_service,
                        });
                        did_defer_map = true;
                        continue;
                    }
                    // Strictly wait for CE populate DMA BEFORE writing valid VID PTEs (zero stale-PTE race).
                    if let Err(outcome) = drain_pending_ce(&mut pending_ce, b, s5) {
                        return outcome;
                    }
                    if let Err(err) = settle_ce_ticket(b, s5) {
                        return record_ce_err(b, s5, err);
                    }
                    match map_2m_or_4k(pte_size, |size| {
                        map_vid_into_tree(
                            b,
                            token,
                            expected_pdb,
                            block.window(),
                            &scratch.masks.gpu_map_vid,
                            chunk.phys_base,
                            size,
                            prot,
                        )
                    }) {
                        Ok(()) => {
                            s5.residency.apply_map_gpu_vid(&scratch.masks.gpu_map_vid);
                            did_map = true;
                        }
                        Err(-19) => return S5ExecOutcome::Gone,
                        Err(_) => return S5ExecOutcome::NoMemory,
                    }
                }
                mm::PlanStep::MapGpuSysRemote { pte_size, prot, .. } => {
                    s5.residency.apply_map_gpu_sys(&scratch.masks.gpu_map_sys);
                    match map_2m_or_4k(pte_size, |size| {
                        map_sys_into_tree(
                            b,
                            token,
                            gpu_id,
                            expected_pdb,
                            block.window(),
                            &scratch.masks.gpu_map_sys,
                            size,
                            prot,
                            &mut scratch.dma_addrs,
                        )
                    }) {
                        Ok(()) => did_map = true,
                        Err(-19) => {
                            if let Err(outcome) = drain_pending_ce(&mut pending_ce, b, s5) {
                                return outcome;
                            }
                            return S5ExecOutcome::Gone;
                        }
                        Err(_) => {
                            if let Err(outcome) = drain_pending_ce(&mut pending_ce, b, s5) {
                                return outcome;
                            }
                            return S5ExecOutcome::NoMemory;
                        }
                    }
                }
                mm::PlanStep::InvalidateAndReplay { membar, .. } => {
                    if did_defer_map {
                        // Stage 2 installs the VID PTEs after CE completes and coalesces PDB invalidate.
                    } else if did_map || inval_owed {
                        // `inval_owed`: a fault on a block that is mapped, but the GPU may still have an old TLB entry
                        let pushed = match membar {
                            // Left to the replay of the batch or to the end of the migrate. The PTEs only allow more
                            // than the ones they replaced, so an old TLB entry can do no more than make the GPU fault.
                            mm::InvalidateMembar::None => {
                                note_or_push_upgrade(batch.as_deref_mut(), gpu_id, pdb, scope)
                            }
                            mm::InvalidateMembar::Sys => pushed_only_invalidate(gpu_id, pdb, PteUpdate::Downgrade),
                        };
                        if let Err(e) = pushed {
                            return S5ExecOutcome::ChannelErr(e);
                        }
                        if is_fault_service {
                            SERVICED_BLOCKS.fetch_add(u64::from(did_map), Ordering::Relaxed);
                        }
                    }
                }
                _ => {}
            }
        }
        if let Err(outcome) = drain_pending_ce(&mut pending_ce, b, s5) {
            return outcome;
        }
        if !retry_pool_empty {
            return S5ExecOutcome::Done;
        }
    }
    S5ExecOutcome::ChannelErr(-5)
}

/// Executes `plan_make_resident_cpu_into` for one S5 block (`scratch.target` holds the window-relative target mask).
/// Runs under `ManagedRead` + `BlockGuard`; never takes RM or global UVM locks.
/// Returns `Ok(major_fault)` where `major_fault` is `true` iff any pages migrated from VRAM via CE.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_make_resident_cpu(
    range: &ManagedRange,
    b: &BlockBacking,
    s5: &mut S5Block,
    block: &Block,
    vma: *mut c_void,
    upgrade_va: u64,
    mkwrite: bool,
    map_cpu: bool,
    account: bool,
    scratch: &mut S5Scratch,
) -> Result<bool, i32> {
    let ch_valid = s5
        .residency
        .vram_chunk
        .map_or(true, |c| uvm_ch_valid(c.gpu_id));
    let ctx = mm::CpuMigrateContext {
        uvm_ch_valid: ch_valid,
        map_cpu,
        account,
    };
    mm::plan_make_resident_cpu_into(
        block,
        &b.live_mask,
        &scratch.target,
        &s5.residency,
        &ctx,
        &mut scratch.masks,
        &mut scratch.plan,
    );

    match scratch.plan.outcome() {
        mm::PlanOutcome::Sigbus
        | mm::PlanOutcome::ChannelInvalid
        | mm::PlanOutcome::LostOnSessionStop
        | mm::PlanOutcome::BackingRetained => {
            return Err(EFAULT);
        }
        mm::PlanOutcome::NoOp => return Ok(false),
        mm::PlanOutcome::Planned | mm::PlanOutcome::PoolEmptySysmemFallback => {}
    }

    let n_steps = scratch.plan.len();
    let has_ce_copy = scratch.plan.steps()[..n_steps]
        .iter()
        .any(|s| matches!(s, mm::PlanStep::CeCopyToCpuAndWait { .. }));
    let fuse_gpu = if has_ce_copy {
        s5.residency.vram_chunk.map(|c| c.gpu_id)
    } else {
        None
    };
    let mut deferred_revoke_pdbs = [uvm_push::Phys::ZERO; 16];
    let mut n_deferred_revoke = 0usize;
    let mut deferred_over = false;
    let mut did_ce_copy = false;
    let mut was_major = false;
    for si in 0..n_steps {
        let step = scratch.plan.steps()[si];
        match step {
            mm::PlanStep::RevokeGpuVid { .. } => {
                match revoke_gpu_trees_for_fuse(
                    range.owner,
                    block.window(),
                    &scratch.masks.gpu_revoke,
                    fuse_gpu,
                    &mut deferred_revoke_pdbs,
                ) {
                    Ok((n_def, over)) => {
                        if n_def == 0 {
                            if over {
                                s5.residency.gpu_mapped_vid.clear_all_in_place();
                                s5.residency.gpu_mapped_sys.clear_all_in_place();
                            } else {
                                s5.residency.apply_revoke_gpu_vid(&scratch.masks.gpu_revoke);
                            }
                        } else {
                            n_deferred_revoke = n_def;
                            deferred_over = over;
                        }
                    }
                    Err(_) => return Err(EFAULT),
                }
            }
            mm::PlanStep::EnsureCpuChunk {
                allocate,
                zero_nowhere,
                account,
                order9,
            } => {
                let actual_order9 = match ensure_cpu_chunk_s5(
                    b,
                    allocate,
                    zero_nowhere,
                    account,
                    order9,
                    &scratch.masks.zero_pages,
                    &scratch.masks.copy_pages,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        if n_deferred_revoke > 0
                            && let Some(fgpu) = fuse_gpu
                        {
                            let mut flush_ok = true;
                            for &pdb in &deferred_revoke_pdbs[..n_deferred_revoke] {
                                if pushed_only_invalidate(fgpu, pdb, PteUpdate::Downgrade).is_err()
                                {
                                    flush_ok = false;
                                }
                            }
                            if flush_ok {
                                if deferred_over {
                                    s5.residency.gpu_mapped_vid.clear_all_in_place();
                                    s5.residency.gpu_mapped_sys.clear_all_in_place();
                                } else {
                                    s5.residency.apply_revoke_gpu_vid(&scratch.masks.gpu_revoke);
                                }
                            }
                        }
                        POPULATE_FAILED.fetch_add(1, Ordering::Relaxed);
                        return Err(e);
                    }
                };
                s5.residency.apply_cpu_chunk(actual_order9);
                if allocate {
                    if !vma.is_null() {
                        POPULATED_CPU.fetch_add(1, Ordering::Relaxed);
                    } else {
                        POPULATED_OTHER.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            mm::PlanStep::CeCopyToCpuAndWait { .. } => {
                let Some(chunk) = s5.residency.vram_chunk else {
                    if n_deferred_revoke > 0
                        && let Some(fgpu) = fuse_gpu
                    {
                        for &pdb in &deferred_revoke_pdbs[..n_deferred_revoke] {
                            let _ = pushed_only_invalidate(fgpu, pdb, PteUpdate::Downgrade);
                        }
                    }
                    return Err(EFAULT);
                };
                let (chunk2m, first_dma) = match resolve_copy_dmas(
                    b,
                    chunk.gpu_id,
                    &scratch.masks.copy_pages,
                    &mut scratch.dma_addrs,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        if n_deferred_revoke > 0
                            && let Some(fgpu) = fuse_gpu
                        {
                            let mut flush_ok = true;
                            for &pdb in &deferred_revoke_pdbs[..n_deferred_revoke] {
                                if pushed_only_invalidate(fgpu, pdb, PteUpdate::Downgrade).is_err()
                                {
                                    flush_ok = false;
                                }
                            }
                            if flush_ok {
                                if deferred_over {
                                    s5.residency.gpu_mapped_vid.clear_all_in_place();
                                    s5.residency.gpu_mapped_sys.clear_all_in_place();
                                } else {
                                    s5.residency.apply_revoke_gpu_vid(&scratch.masks.gpu_revoke);
                                }
                            }
                        }
                        return Err(e);
                    }
                };
                let rev_n = if fuse_gpu == Some(chunk.gpu_id) {
                    n_deferred_revoke
                } else {
                    if n_deferred_revoke > 0
                        && let Some(fgpu) = fuse_gpu
                    {
                        for &pdb in &deferred_revoke_pdbs[..n_deferred_revoke] {
                            if pushed_only_invalidate(fgpu, pdb, PteUpdate::Downgrade).is_err() {
                                return Err(EFAULT);
                            }
                        }
                        if deferred_over {
                            s5.residency.gpu_mapped_vid.clear_all_in_place();
                            s5.residency.gpu_mapped_sys.clear_all_in_place();
                        } else {
                            s5.residency.apply_revoke_gpu_vid(&scratch.masks.gpu_revoke);
                        }
                    }
                    0
                };
                n_deferred_revoke = 0;
                match ce_revoke_and_copy_to_cpu(
                    chunk.gpu_id,
                    &deferred_revoke_pdbs[..rev_n],
                    chunk.phys_base,
                    &scratch.masks.copy_pages,
                    chunk2m,
                    first_dma,
                    &scratch.dma_addrs,
                ) {
                    Ok((_build, _payload)) => {
                        if rev_n > 0 {
                            if deferred_over {
                                s5.residency.gpu_mapped_vid.clear_all_in_place();
                                s5.residency.gpu_mapped_sys.clear_all_in_place();
                            } else {
                                s5.residency.apply_revoke_gpu_vid(&scratch.masks.gpu_revoke);
                            }
                        }
                        if b.flags() & BLOCK_LEAKED == 0 {
                            s5.residency.last_ce_payload = 0;
                            s5.residency.last_ce_session = 0;
                            s5.last_ce_build = 0;
                        }
                        did_ce_copy = true;
                    }
                    Err(err) => {
                        if let Some((build, payload)) = err.submitted {
                            if s5.residency.last_ce_payload != 0
                                && s5.residency.last_ce_session != build
                            {
                                s5.residency.unquiesced_session_fence = true;
                            }
                            s5.last_ce_gpu_id = chunk.gpu_id;
                            s5.last_ce_build = build;
                            s5.residency.last_ce_session = build;
                            s5.residency.last_ce_payload = payload;
                            b.flags.fetch_or(BLOCK_LEAKED, Ordering::Release);
                        }
                        return Err(EFAULT);
                    }
                }
            }
            mm::PlanStep::UpdateResidencyCpu { .. } => {
                s5.residency
                    .apply_residency_cpu(&scratch.masks.residency_migrated, None, 0);
                if did_ce_copy {
                    S5_CPU_MIGRATIONS.fetch_add(1, Ordering::Relaxed);
                }
            }
            mm::PlanStep::InsertCpuPages { major_fault } => {
                // Before the first PTE: if one cannot be written, marks without a PTE are left, and not the other way round.
                s5.residency.apply_insert_cpu(&scratch.masks.cpu_insert);
                let (flags, chunk) = (b.flags(), b.chunk());
                if chunk.is_null() {
                    return Err(EFAULT);
                }
                let array = flags & BLOCK_CHUNK_2M == 0;
                let mut pos = 0usize;
                let mut upgraded = false;
                while let Some(run) = scratch.masks.cpu_insert.next_contiguous_run(pos) {
                    let rc = if !vma.is_null() {
                        let run_start = block.window() + u64::from(run.first) * PAGE_4K;
                        let run_end = block.window() + u64::from(run.outer) * PAGE_4K;
                        let up = if mkwrite && upgrade_va >= run_start && upgrade_va < run_end {
                            upgraded = true;
                            upgrade_va
                        } else {
                            0
                        };
                        unsafe {
                            nv_rs_uvm_insert_pages(
                                vma,
                                block.window(),
                                chunk,
                                array,
                                u32::from(run.first),
                                run.num_pages() as u32,
                                up,
                            )
                        }
                    } else if !range.mapping.is_null() {
                        unsafe {
                            nv_rs_uvm_insert_pages_mm(
                                range.mapping,
                                block.window(),
                                chunk,
                                array,
                                u32::from(run.first),
                                run.num_pages() as u32,
                            )
                        }
                    } else {
                        0
                    };
                    if rc != 0 {
                        return Err(if rc == ENOMEM { ENOMEM } else { EFAULT });
                    }
                    pos = usize::from(run.outer);
                }
                if mkwrite && !upgraded && !vma.is_null() && upgrade_va >= block.window() {
                    let fault_page = ((upgrade_va - block.window()) / PAGE_4K) as u32;
                    let rc = unsafe {
                        nv_rs_uvm_insert_pages(
                            vma,
                            block.window(),
                            chunk,
                            array,
                            fault_page,
                            1,
                            upgrade_va,
                        )
                    };
                    if rc != 0 {
                        return Err(if rc == ENOMEM { ENOMEM } else { EFAULT });
                    }
                }
                was_major |= major_fault;
            }
            _ => {}
        }
    }
    Ok(was_major)
}

/// GPU fault service when `select_block_page_residency_with_hint` chooses `ProcessorId::Cpu` (e.g.
/// `preferred_location == Cpu`, `accessed_by` GPU on CPU-resident page, S6 thrashing `MapRemote`/`Pin`, or GPU pool
/// disabled): ensures CPU residency and maps remotely via SYS PTEs. When `evict_all_gpu` is true (S6 thrashing
/// mitigation), migrates all remaining VRAM pages of the block to CPU and releases any now-idle `vram_chunk` so a
/// thrashing block gets a clean 2 MiB remote SYS PTE without holding wasted VRAM.
/// Runs under `ManagedRead` + `BlockGuard`; never takes RM or global UVM locks.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_policy_sysmem_fault(
    range: &ManagedRange,
    b: &BlockBacking,
    s5: &mut S5Block,
    block: &Block,
    token: u64,
    gpu_id: u32,
    pdb: uvm_push::Phys,
    faulted: &PageMask,
    evict_all_gpu: bool,
    scratch: &mut S5Scratch,
    batch: Option<&mut FaultBatchState>,
) -> S5ExecOutcome {
    // 1) If any faulted (or, under S6 thrashing mitigation, any block) page is currently in VRAM, move it back to CPU.
    let gpu_faulted = if evict_all_gpu {
        s5.residency.gpu_resident.and(&b.live_mask)
    } else {
        faulted.and(&s5.residency.gpu_resident)
    };
    if !gpu_faulted.is_empty() {
        scratch.target = gpu_faulted;
        if let Err(e) = execute_make_resident_cpu(
            range,
            b,
            s5,
            block,
            ptr::null_mut(),
            0,
            false,
            false,
            false,
            scratch,
        ) {
            return if e == ENOMEM {
                S5ExecOutcome::NoMemory
            } else {
                S5ExecOutcome::ChannelErr(-5)
            };
        }
    }
    if evict_all_gpu
        && s5.residency.gpu_resident.is_empty()
        && s5.residency.gpu_mapped_vid.is_empty()
        && let Some(chunk) = s5.residency.vram_chunk.take()
    {
        let flush = if uvm_ch_valid(chunk.gpu_id) {
            FlushOutcome::Done
        } else {
            FlushOutcome::Failed
        };
        release_or_quarantine_vram_chunk_with_lru(chunk, Some(&mut s5.lru_slot), flush);
    }

    // 2) Populate nowhere pages on CPU (whole live non-VRAM block, matching S4b sysmem population).
    scratch.masks.clear_in_place();
    let mut any_nowhere = false;
    for w in 0..8 {
        let p = b.live_mask.words[w] & !s5.residency.gpu_resident.words[w];
        let nowhere = p & !s5.residency.cpu_resident.words[w];
        scratch.masks.zero_pages.words[w] = nowhere;
        scratch.masks.residency_migrated.words[w] = nowhere;
        scratch.masks.gpu_map_sys.words[w] = p;
        if nowhere != 0 {
            any_nowhere = true;
        }
    }
    if !b.populated() || any_nowhere {
        let order9 = if s5.residency.has_cpu_chunk {
            s5.residency.cpu_chunk_order9
        } else {
            mm::lazy_chunk_order(block, &b.live_mask) == 9
        };
        match ensure_cpu_chunk_s5(
            b,
            !b.populated(),
            any_nowhere,
            false,
            order9,
            &scratch.masks.zero_pages,
            &scratch.masks.copy_pages,
        ) {
            Ok(actual_order9) => {
                if !s5.residency.has_cpu_chunk {
                    POPULATED_GPU.fetch_add(1, Ordering::Relaxed);
                }
                s5.residency.apply_cpu_chunk(actual_order9);
            }
            Err(_) => {
                POPULATE_FAILED.fetch_add(1, Ordering::Relaxed);
                return S5ExecOutcome::NoMemory;
            }
        }
        if any_nowhere {
            s5.residency
                .apply_residency_cpu(&scratch.masks.residency_migrated, None, 0);
        }
    }

    // 3) Map CPU-resident pages as remote SYS PTEs (2 MiB if full window & order-9).
    let full_sys = block.is_full_window()
        && b.live_mask.is_full()
        && s5.residency.cpu_resident.is_full()
        && s5.residency.cpu_chunk_order9
        && SYS_2M.load(Ordering::Relaxed) != 0;
    let (target_slot, scope) = {
        let mut g = PtGuard::lock();
        let Some(tree) = live_tree_mut(&mut g, token, Some(pdb)) else {
            return S5ExecOutcome::Gone;
        };
        (tree.slot(block.window()), tree.upgrade_scope(block.window()))
    };
    if full_sys && target_slot == mm::SlotState::Table {
        match merge_prepare_2m_pushed(token, Some(pdb), block.window()) {
            Ok(_) => {}
            Err(-19) => return S5ExecOutcome::Gone,
            Err(e) => return S5ExecOutcome::ChannelErr(e),
        }
    }
    let pte_size = if full_sys {
        mm::PteSize::Pte2M
    } else {
        mm::PteSize::Pte4K
    };
    s5.residency.apply_map_gpu_sys(&scratch.masks.gpu_map_sys);
    match map_2m_or_4k(pte_size, |size| {
        map_sys_into_tree(
            b,
            token,
            gpu_id,
            Some(pdb),
            block.window(),
            &scratch.masks.gpu_map_sys,
            size,
            Protection::ReadWriteAtomic,
            &mut scratch.dma_addrs,
        )
    }) {
        Ok(()) => {}
        Err(-19) => return S5ExecOutcome::Gone,
        Err(_) => return S5ExecOutcome::NoMemory,
    }
    match note_or_push_upgrade(batch, gpu_id, pdb, scope) {
        Ok(()) => {
            SERVICED_BLOCKS.fetch_add(1, Ordering::Relaxed);
            S5ExecOutcome::Done
        }
        Err(e) => S5ExecOutcome::ChannelErr(e),
    }
}

/// Stage S5/S6 GPU fault service (`uvm_managed=3|4` with `uvm_r620_faults=3`): services a single-page or
/// block-coalesced `faulted` mask (`first_page` set in `faulted`), updates S6 thrashing detection under mode 4,
/// selects residency via `select_block_page_residency_with_hint`, computes stock prefetch hint via
/// `prefetch_get_hint_va_block`, and executes the S5/S6 migration plan under `ManagedRead` + `BlockGuard`.
/// Under mode 4, if `execute_make_resident_gpu` hits `NeedEvict`, drops `block_guard` first, runs bounded LRU
/// victim eviction (`try_evict_for_gpu`), re-acquires `block_guard`, and retries once.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn s5_service_fault_mask(
    r: &ManagedRead,
    range: &ManagedRange,
    b: &BlockBacking,
    block_idx: usize,
    faulted: &PageMask,
    first_page: usize,
    block: &Block,
    token: u64,
    gpu_id: u32,
    gpu_minor: u8,
    pdb: uvm_push::Phys,
    access_mask: u32,
    op: mm::ServiceOperation,
    mut block_guard: BlockGuard,
    mut batch: Option<&mut FaultBatchState>,
) -> nv_rs_core::uvm::r620_service::Serviced {
    use nv_rs_core::uvm::r620_service::Serviced;
    let evict_mode = mm::is_evict_mode(mode());
    let mut thrash_recorded = false;
    let mut thrash_hint = mm::ThrashingHint::None;
    let mut pre_pinned = false;
    let mut gpu_was_last = false;

    for attempt in 0..2 {
        let Some(scratch) = scratch_for_block(&block_guard) else {
            return Serviced::NotManaged;
        };
        // caller holds ManagedRead + BlockGuard::lock for (owner, block.window()): exclusive access to block_idx
        let Some((_, Some(s5))) = slot_live_mut(range, block_idx) else {
            return Serviced::NotManaged;
        };
        if s5.residency.lost_on_session_stop {
            if pre_pinned
                && let Some(c) = s5.residency.vram_chunk
                && s5.lru_slot != mm::VRAM_LRU_NONE
            {
                let mut vp = VramPoolGuard::lock();
                let _ = vram_pool(&mut vp).lru_unpin(s5.lru_slot, c.slab_id, true);
            }
            return Serviced::NotManaged;
        }
        if !uvm_ch_valid(gpu_id) {
            if pre_pinned
                && let Some(c) = s5.residency.vram_chunk
                && s5.lru_slot != mm::VRAM_LRU_NONE
            {
                let mut vp = VramPoolGuard::lock();
                let _ = vram_pool(&mut vp).lru_unpin(s5.lru_slot, c.slab_id, true);
            }
            return Serviced::Failed(-5);
        }

        if !thrash_recorded && evict_mode {
            thrash_recorded = true;
            let now_ns = unsafe { nv_rs_clock_monotonic_ns() };
            let (h, detected) = s5.thrashing.record_fault_and_get_hint(
                &mm::ThrashingConfig::S6_DEFAULT,
                now_ns,
                ProcessorId::Gpu(gpu_minor),
                faulted,
                s5.policy.preferred_location,
            );
            thrash_hint = h;
            if detected {
                S6_THRASH_DETECTED.fetch_add(1, Ordering::Relaxed);
            }
        }

        let pool_ready = {
            let mut vp = VramPoolGuard::lock();
            let st = vram_pool(&mut vp);
            st.active && st.gpu_id == gpu_id && st.pool.is_ready()
        };
        let gpu_has_memory =
            s5.residency.vram_chunk.is_some_and(|c| c.gpu_id == gpu_id) || pool_ready;

        let selected = mm::select_block_page_residency_with_hint(
            &s5.policy,
            &s5.residency,
            first_page,
            ProcessorId::Gpu(gpu_minor),
            access_mask,
            op,
            gpu_minor,
            gpu_has_memory,
            -1,
            thrash_hint,
        );

        let outcome = match selected.processor {
            ProcessorId::Gpu(_) => {
                let was_pre_pinned = pre_pinned;
                pre_pinned = false;
                scratch.faulted = *faulted;
                let gpu = ProcessorId::Gpu(gpu_minor);
                // the hint below notes the GPU, also for the second attempt
                if attempt == 0 {
                    gpu_was_last = s5.prefetch.last_migration_proc == Some(gpu);
                }
                let thrashing_pages = if evict_mode {
                    s5.thrashing.thrashing_pages_opt()
                } else {
                    None
                };
                let _ = mm::prefetch_get_hint_va_block(
                    &mm::PrefetchConfig::DEFAULT,
                    block,
                    &s5.policy,
                    &s5.residency,
                    &mut s5.prefetch,
                    gpu,
                    &scratch.faulted,
                    thrashing_pages,
                    &mut scratch.prefetch,
                );
                for w in 0..8 {
                    scratch.target.words[w] =
                        (scratch.faulted.words[w] | scratch.prefetch.words[w]) & b.live_mask.words[w];
                }
                // Not as in stock. Its rule moves 64 KiB for a lone fault, and for a kernel that reads whole blocks up to
                // six growing parts of each: a round of faults per part, and a merge at the end. Here a block moves whole
                // as soon as the rule goes beyond one 64 KiB page, if no part of it moved yet or the GPU was the last to
                // move one. A lone fault still moves 64 KiB.
                //
                // Faults of a copy engine come one at a time and through GSP-RM, milliseconds apart, and it reads its
                // source to the end: there a block always moves whole.
                let no_thrashing = !evict_mode
                    || (matches!(thrash_hint, mm::ThrashingHint::None)
                        && thrashing_pages.is_none_or(|t| t.is_empty()));
                let r = &s5.residency;
                let first = r.gpu_resident.is_empty()
                    && r.gpu_mapped_vid.is_empty()
                    && (r.cpu_resident.is_empty() || r.cpu_resident.is_full());
                let dense = mm::beyond_one_big_page(&scratch.target) && (first || gpu_was_last);
                if no_thrashing
                    && block.is_full_window()
                    && b.live_mask.is_full()
                    && r.gpu_mapped_sys.is_empty()
                    && (dense || op == mm::ServiceOperation::NonReplayableFaults)
                    && mm::should_apply_prefetch_logic(&s5.policy, gpu)
                {
                    scratch.target = b.live_mask;
                }
                execute_make_resident_gpu(
                    range,
                    b,
                    s5,
                    block,
                    token,
                    gpu_id,
                    gpu_minor,
                    Some(pdb),
                    true,
                    attempt == 0,
                    was_pre_pinned,
                    scratch,
                    batch.as_deref_mut(),
                )
            }
            ProcessorId::Cpu => {
                if pre_pinned {
                    pre_pinned = false;
                    if let Some(c) = s5.residency.vram_chunk
                        && s5.lru_slot != mm::VRAM_LRU_NONE
                    {
                        let mut vp = VramPoolGuard::lock();
                        let _ = vram_pool(&mut vp)
                            .lru_unpin(s5.lru_slot, c.slab_id, s5.residency.gpu_resident.is_empty());
                    }
                }
                let thrash_mitigate = matches!(
                    thrash_hint,
                    mm::ThrashingHint::MapRemote { .. } | mm::ThrashingHint::Pin { .. }
                );
                let out = execute_policy_sysmem_fault(
                    range,
                    b,
                    s5,
                    block,
                    token,
                    gpu_id,
                    pdb,
                    faulted,
                    thrash_mitigate,
                    scratch,
                    batch.as_deref_mut(),
                );
                if thrash_mitigate && matches!(out, S5ExecOutcome::Done) {
                    S6_THRASH_REMOTE_MAPS.fetch_add(1, Ordering::Relaxed);
                }
                out
            }
        };

        if matches!(outcome, S5ExecOutcome::NeedEvict) {
            // Strictly drop faulting BlockGuard BEFORE picking/locking victim BlockGuard (lock_order.rs)!
            drop(block_guard);
            let acquired = try_evict_for_gpu(r, gpu_id, range.owner, block.start);
            block_guard = BlockGuard::lock(range.owner, block.window());
            let Some((_, Some(s5))) = slot_live_mut(range, block_idx) else {
                return Serviced::NotManaged;
            };
            match acquired {
                EvictAttempt::Reclaimed(chunk) | EvictAttempt::FromPool(chunk) => {
                    let reclaimed = matches!(acquired, EvictAttempt::Reclaimed(_));
                    if s5.residency.lost_on_session_stop
                        || !uvm_ch_valid(gpu_id)
                        || s5.residency.vram_chunk.is_some()
                    {
                        let flush = if uvm_ch_valid(chunk.gpu_id) {
                            FlushOutcome::Done
                        } else {
                            FlushOutcome::Failed
                        };
                        release_or_quarantine_vram_chunk(chunk, flush);
                    } else {
                        s5.residency.apply_vram_chunk(chunk);
                        s5.vram_gpu_minor = gpu_minor;
                        let slot = {
                            let mut vp = VramPoolGuard::lock();
                            vram_pool(&mut vp).lru_register(chunk, range.owner, block.start, true)
                        };
                        s5.lru_slot = slot;
                        pre_pinned = slot != mm::VRAM_LRU_NONE;
                        if reclaimed {
                            S6_EVICT_REUSES.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                EvictAttempt::ChannelErr(e) => return Serviced::Failed(e),
                EvictAttempt::NothingEvictable => {}
            }
            continue;
        }

        return match outcome {
            S5ExecOutcome::Done | S5ExecOutcome::Later => Serviced::Mapped,
            S5ExecOutcome::Gone => Serviced::Gone,
            S5ExecOutcome::NotManaged
            | S5ExecOutcome::NoMemory
            | S5ExecOutcome::NeedChunk
            | S5ExecOutcome::NeedEvict => Serviced::NotManaged,
            S5ExecOutcome::ChannelErr(e) => Serviced::Failed(e),
        };
    }
    Serviced::NotManaged
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn s5_service_fault(
    r: &ManagedRead,
    range: &ManagedRange,
    b: &BlockBacking,
    block_idx: usize,
    fault_page: usize,
    block: &Block,
    token: u64,
    gpu_id: u32,
    gpu_minor: u8,
    pdb: uvm_push::Phys,
    access_mask: u32,
    op: mm::ServiceOperation,
    block_guard: BlockGuard,
) -> nv_rs_core::uvm::r620_service::Serviced {
    let mut faulted = PageMask::empty();
    faulted.set(fault_page);
    s5_service_fault_mask(
        r,
        range,
        b,
        block_idx,
        &faulted,
        fault_page,
        block,
        token,
        gpu_id,
        gpu_minor,
        pdb,
        access_mask,
        op,
        block_guard,
        None,
    )
}

/// Stage S5/S6 CPU `.fault` / `.page_mkwrite` handler: returns `1` (`VM_FAULT_NOPAGE | VM_FAULT_MAJOR`) when pages
/// migrated from VRAM, `0` (`VM_FAULT_NOPAGE`) on minor fault, `ENOMEM` on OOM, or `EFAULT` (`VM_FAULT_SIGBUS`) on
/// `lost_on_session_stop` or `UvmCh::Invalid`. Under mode 4, updates per-block thrashing tracking, releases idle
/// VRAM chunks on CPU-pinned thrashing blocks, and marks non-thrashing idle VRAM chunks `UNUSED` in the LRU.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn s5_cpu_fault(
    range: &ManagedRange,
    b: &BlockBacking,
    s5: &mut S5Block,
    fault_page: usize,
    block: &Block,
    vma: *mut c_void,
    page_va: u64,
    mkwrite: bool,
    block_guard: &BlockGuard,
) -> i32 {
    let Some(scratch) = scratch_for_block(block_guard) else {
        return EFAULT;
    };
    if s5.residency.lost_on_session_stop {
        return EFAULT;
    }

    let evict_mode = mm::is_evict_mode(mode());
    if evict_mode {
        scratch.faulted.clear_all_in_place();
        scratch.faulted.set(fault_page);
        let now_ns = unsafe { nv_rs_clock_monotonic_ns() };
        let (_hint, detected) = s5.thrashing.record_fault_and_get_hint(
            &mm::ThrashingConfig::S6_DEFAULT,
            now_ns,
            ProcessorId::Cpu,
            &scratch.faulted,
            s5.policy.preferred_location,
        );
        if detected {
            S6_THRASH_DETECTED.fetch_add(1, Ordering::Relaxed);
        }
    }

    let ch_valid = s5
        .residency
        .vram_chunk
        .map_or(true, |c| uvm_ch_valid(c.gpu_id));

    if s5.residency.gpu_resident.is_empty() {
        // Pure CPU/nowhere block: populate and insert all live pages in one fault (matches S1/S4b CPU behavior).
        scratch.target = b.live_mask;
    } else if evict_mode && s5.thrashing.is_pinned() && ch_valid {
        // CPU-pinned thrashing block: pull all live VRAM pages to CPU in one CE copy so CPU + GPU remote SYS
        // mappings stabilize immediately without further faults.
        scratch.target = b.live_mask;
    } else {
        scratch.faulted.clear_all_in_place();
        scratch.faulted.set(fault_page);
        let thrashing_pages = if evict_mode {
            s5.thrashing.thrashing_pages_opt()
        } else {
            None
        };
        let _ = mm::prefetch_get_hint_va_block(
            &mm::PrefetchConfig::DEFAULT,
            block,
            &s5.policy,
            &s5.residency,
            &mut s5.prefetch,
            ProcessorId::Cpu,
            &scratch.faulted,
            thrashing_pages,
            &mut scratch.prefetch,
        );
        // On a mixed block when UvmCh is Invalid, never let prefetch pull unreachable VRAM neighbors
        // into a healthy CPU page's target (which would falsely SIGBUS the CPU page).
        if !ch_valid {
            for w in 0..8 {
                scratch.prefetch.words[w] &= !s5.residency.gpu_resident.words[w];
            }
        }
        for w in 0..8 {
            scratch.target.words[w] =
                (scratch.faulted.words[w] | scratch.prefetch.words[w]) & b.live_mask.words[w];
        }
    }

    let was_noop_candidate =
        s5.residency.cpu_resident.test(fault_page) && s5.residency.cpu_mapped.test(fault_page);

    match execute_make_resident_cpu(
        range,
        b,
        s5,
        block,
        vma,
        page_va,
        mkwrite,
        true,
        true,
        scratch,
    ) {
        Ok(major) => {
            if evict_mode
                && s5.residency.gpu_resident.is_empty()
                && s5.residency.gpu_mapped_vid.is_empty()
            {
                if s5.thrashing.is_pinned() {
                    if let Some(chunk) = s5.residency.vram_chunk.take() {
                        let flush = if uvm_ch_valid(chunk.gpu_id) {
                            FlushOutcome::Done
                        } else {
                            FlushOutcome::Failed
                        };
                        release_or_quarantine_vram_chunk_with_lru(
                            chunk,
                            Some(&mut s5.lru_slot),
                            flush,
                        );
                    }
                } else if let Some(chunk) = s5.residency.vram_chunk
                    && s5.lru_slot != mm::VRAM_LRU_NONE
                {
                    let mut vp = VramPoolGuard::lock();
                    let _ = vram_pool(&mut vp).lru_mark_unused(s5.lru_slot, chunk.slab_id);
                }
            }
            // Re-insert hardware PTEs when `fault_page` was already marked cpu_resident+cpu_mapped
            // (`.page_mkwrite` RO->RW upgrade or hardware PTE zapped by fork/mremap), even when a
            // prefetched VRAM/nowhere neighbor ran without including `fault_page` in `cpu_insert`. Only pages marked as
            // mapped: a PTE without a mark would stay when the page moves to the GPU, and the CPU would read old data.
            if was_noop_candidate && !scratch.masks.cpu_insert.test(fault_page) && b.populated() {
                let (flags, chunk) = (b.flags(), b.chunk());
                if chunk.is_null() {
                    return EFAULT;
                }
                let array = flags & BLOCK_CHUNK_2M == 0;
                let mapped = s5.residency.cpu_mapped.and(&b.live_mask);
                let mut pos = 0usize;
                while let Some(run) = mapped.next_contiguous_run(pos) {
                    let run_start = block.window() + u64::from(run.first) * PAGE_4K;
                    let run_end = block.window() + u64::from(run.outer) * PAGE_4K;
                    let up = if mkwrite && page_va >= run_start && page_va < run_end {
                        page_va
                    } else {
                        0
                    };
                    let rc = unsafe {
                        nv_rs_uvm_insert_pages(
                            vma,
                            block.window(),
                            chunk,
                            array,
                            u32::from(run.first),
                            run.num_pages() as u32,
                            up,
                        )
                    };
                    if rc != 0 {
                        return if rc == ENOMEM { ENOMEM } else { EFAULT };
                    }
                    pos = usize::from(run.outer);
                }
            }
            if major { 1 } else { 0 }
        }
        Err(e) => e,
    }
}

/// Executes `plan_set_accessed_by_gpu_into` for one S5 block (`UVM_SET_ACCESSED_BY` ioctl): maps only already-resident
/// pages (VRAM as VID PTEs, CPU as remote SYS PTEs) without migrating or populating nowhere pages.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_set_accessed_by(
    b: &BlockBacking,
    s5: &mut S5Block,
    block: &Block,
    token: u64,
    gpu_id: u32,
    pdb: uvm_push::Phys,
    scratch: &mut S5Scratch,
) -> Result<bool, NvStatus> {
    let target_slot = {
        let mut g = PtGuard::lock();
        let Some(tree) = find_tree_mut(&mut g, token) else {
            return Err(status::INVALID_STATE);
        };
        tree.slot(block.window())
    };
    let can_sys_2m =
        SYS_2M.load(Ordering::Relaxed) != 0 && (!b.populated() || (b.flags() & BLOCK_CHUNK_2M != 0));
    mm::plan_set_accessed_by_gpu_into(
        block,
        &b.live_mask,
        &s5.residency,
        target_slot,
        can_sys_2m,
        &mut scratch.masks,
        &mut scratch.plan,
    );
    match scratch.plan.outcome() {
        mm::PlanOutcome::NoOp => return Ok(false),
        mm::PlanOutcome::LostOnSessionStop => return Err(status::INVALID_STATE),
        _ => {}
    }
    let mut merge_ok = true;
    let mut needs_fallback_flush = false;
    let n_steps = scratch.plan.len();
    for si in 0..n_steps {
        let step = scratch.plan.steps()[si];
        match step {
            mm::PlanStep::MergePrepare2M => {
                match merge_prepare_2m_pushed(token, None, block.window()) {
                    Ok(_) => {}
                    Err(-19) => return Err(status::INVALID_STATE),
                    Err(_) => {
                        // PDE0 Table was cleared to Empty before Downgrade invalidate failed: never
                        // install a 2 MiB PTE without a completed invalidate; fall back to 4 KiB PTEs.
                        merge_ok = false;
                        needs_fallback_flush = true;
                    }
                }
            }
            mm::PlanStep::MapGpuVid { pte_size, prot, .. } => {
                if let Some(chunk) = s5.residency.vram_chunk {
                    settle_ce_ticket_or_leak(b, s5)?;
                    let eff_size = if merge_ok { pte_size } else { mm::PteSize::Pte4K };
                    map_vid_into_tree(
                        b,
                        token,
                        None,
                        block.window(),
                        &scratch.masks.gpu_map_vid,
                        chunk.phys_base,
                        eff_size,
                        prot,
                    )
                    .map_err(|e| {
                        if e == ENOMEM {
                            status::NO_MEMORY
                        } else {
                            status::INVALID_STATE
                        }
                    })?;
                    s5.residency.apply_map_gpu_vid(&scratch.masks.gpu_map_vid);
                }
            }
            mm::PlanStep::MapGpuSysRemote { pte_size, prot, .. } => {
                let eff_size = if merge_ok { pte_size } else { mm::PteSize::Pte4K };
                s5.residency.apply_map_gpu_sys(&scratch.masks.gpu_map_sys);
                map_sys_into_tree(
                    b,
                    token,
                    gpu_id,
                    None,
                    block.window(),
                    &scratch.masks.gpu_map_sys,
                    eff_size,
                    prot,
                    &mut scratch.dma_addrs,
                )
                .map_err(|e| {
                    if e == ENOMEM {
                        status::NO_MEMORY
                    } else {
                        status::INVALID_STATE
                    }
                })?;
            }
            mm::PlanStep::InvalidateAndReplay { membar, .. } => {
                let update = match membar {
                    mm::InvalidateMembar::None => PteUpdate::Upgrade,
                    mm::InvalidateMembar::Sys => PteUpdate::Downgrade,
                };
                if pushed_only_invalidate(gpu_id, pdb, update).is_err() {
                    needs_fallback_flush = true;
                }
            }
            _ => {}
        }
    }
    Ok(needs_fallback_flush)
}

/// How far [`prefetch`] came. A migrate with a window notes there that an invalidate is owed
/// ([`FaultBatchState::record_inval`]).
pub(super) enum Prefetched {
    /// To the end. `true`: PTEs were written and their invalidate is still owed.
    All(bool),
    /// To `at`: the block there needs a chunk, the pool is empty and RM may have more.
    NeedChunk,
    /// To `at`, as [`Prefetched::NeedChunk`]: the window has [`MIGRATE_WINDOW`] copies. The caller drops `managed_sem`,
    /// finishes the oldest and goes on.
    WindowFull,
}

/// Stage S5/S6 `UVM_MIGRATE(GPU)` (`Need::MigrateToGpu`) and `UVM_SET_ACCESSED_BY(GPU)` (`Need::AccessedBy`).
#[inline(never)]
fn s5_prefetch(
    r: &ManagedRead,
    range: &ManagedRange,
    token: u64,
    at: &mut u64,
    end: u64,
    need: mm::Need,
    mut window: Option<&mut FaultBatchState>,
) -> Result<Prefetched, NvStatus> {
    let Some(geo) = geometry(range) else {
        return Ok(Prefetched::All(false));
    };
    let base = *at;
    let Some((gpu_id, gpu_minor, pdb)) = ({
        let mut g = PtGuard::lock();
        find_tree_mut(&mut g, token).map(|t| (t.gpu_id, t.gpu_minor, t.pdb()))
    }) else {
        return Err(status::INVALID_STATE);
    };
    let mut needs_flush = false;
    for i in geo.block_index(base).unwrap_or(0)..(range.nblocks as usize) {
        let Some(block) = geo.block(i) else {
            continue;
        };
        if block.start >= end {
            break;
        }
        if block.end < base || is_slot_dead(range, i) {
            continue;
        }
        if matches!(need, mm::Need::AccessedBy)
            && matches!(slot_view(range, i), SlotView::Untouched)
        {
            continue;
        }
        *at = block.start.max(base);
        let mut block_guard = BlockGuard::lock(range.owner, block.window());
        let Some((b, Some(_))) = ensure_slot(range, i, &block) else {
            return Err(status::NO_MEMORY);
        };
        if b.live == 0 {
            continue;
        }
        match need {
            mm::Need::MigrateToGpu => {
                let mut pre_pinned = false;
                for attempt in 0..2 {
                    let Some(scratch) = scratch_for_block(&block_guard) else {
                        return Err(status::NO_MEMORY);
                    };
                    let Some((_, Some(s5))) = slot_live_mut(range, i) else {
                        return Err(status::INVALID_STATE);
                    };
                    if attempt == 0 {
                        // Explicit user migrate clears thrashing heuristics (`uvm_perf_thrashing.c:1303-1310`).
                        s5.thrashing.reset();
                    }
                    scratch.target = mm::closing_mask(&block, &b.live_mask, base, end);
                    if scratch.target.is_empty() {
                        if pre_pinned
                            && let Some(c) = s5.residency.vram_chunk
                            && s5.lru_slot != mm::VRAM_LRU_NONE
                        {
                            let mut vp = VramPoolGuard::lock();
                            let _ = vram_pool(&mut vp).lru_unpin(
                                s5.lru_slot,
                                c.slab_id,
                                s5.residency.gpu_resident.is_empty(),
                            );
                        }
                        break;
                    }
                    let was_pre_pinned = pre_pinned;
                    pre_pinned = false;
                    match execute_make_resident_gpu(
                        range,
                        b,
                        s5,
                        &block,
                        token,
                        gpu_id,
                        gpu_minor,
                        None,
                        false,
                        attempt == 0,
                        was_pre_pinned,
                        scratch,
                        window.as_deref_mut(),
                    ) {
                        S5ExecOutcome::Done => break,
                        S5ExecOutcome::NeedChunk => {
                            return Ok(Prefetched::NeedChunk);
                        }
                        S5ExecOutcome::NeedEvict => {
                            drop(block_guard);
                            let acquired = try_evict_for_gpu(r, gpu_id, range.owner, block.start);
                            block_guard = BlockGuard::lock(range.owner, block.window());
                            let Some((_, Some(s5))) = slot_live_mut(range, i) else {
                                return Err(status::INVALID_STATE);
                            };
                            match acquired {
                                EvictAttempt::Reclaimed(chunk) | EvictAttempt::FromPool(chunk) => {
                                    let reclaimed = matches!(acquired, EvictAttempt::Reclaimed(_));
                                    if s5.residency.lost_on_session_stop
                                        || !uvm_ch_valid(gpu_id)
                                        || s5.residency.vram_chunk.is_some()
                                    {
                                        let flush = if uvm_ch_valid(chunk.gpu_id) {
                                            FlushOutcome::Done
                                        } else {
                                            FlushOutcome::Failed
                                        };
                                        release_or_quarantine_vram_chunk(chunk, flush);
                                    } else {
                                        s5.residency.apply_vram_chunk(chunk);
                                        s5.vram_gpu_minor = gpu_minor;
                                        let slot = {
                                            let mut vp = VramPoolGuard::lock();
                                            vram_pool(&mut vp).lru_register(
                                                chunk,
                                                range.owner,
                                                block.start,
                                                true,
                                            )
                                        };
                                        s5.lru_slot = slot;
                                        pre_pinned = slot != mm::VRAM_LRU_NONE;
                                        if reclaimed {
                                            S6_EVICT_REUSES.fetch_add(1, Ordering::Relaxed);
                                        }
                                    }
                                }
                                EvictAttempt::ChannelErr(_) => return Err(status::INVALID_STATE),
                                EvictAttempt::NothingEvictable => {}
                            }
                            continue;
                        }
                        S5ExecOutcome::NoMemory | S5ExecOutcome::Later => return Err(status::NO_MEMORY),
                        S5ExecOutcome::Gone
                        | S5ExecOutcome::NotManaged
                        | S5ExecOutcome::ChannelErr(_) => return Err(status::INVALID_STATE),
                    }
                }
                if window.as_deref().is_some_and(|w| w.n_maps >= MIGRATE_WINDOW) {
                    *at = block.end.saturating_add(1).min(end);
                    return Ok(Prefetched::WindowFull);
                }
            }
            mm::Need::AccessedBy => {
                let Some(scratch) = scratch_for_block(&block_guard) else {
                    return Err(status::NO_MEMORY);
                };
                let Some((_, Some(s5))) = slot_live_mut(range, i) else {
                    continue;
                };
                needs_flush |= execute_set_accessed_by(b, s5, &block, token, gpu_id, pdb, scratch)?;
            }
            _ => {}
        }
    }
    Ok(Prefetched::All(needs_flush))
}

/// Stage S5/S6 `UVM_MIGRATE(CPU)` (`uvm_migrate.c:268, 881`): revokes VID PTEs, CE copies VRAM->CPU, updates
/// residency, resets thrashing heuristics, and when `mmap_locked` (caller holds `mmap_read_lock(current->mm)`)
/// inserts CPU pages via `nv_rs_uvm_insert_pages_mm`. Releases an idle `vram_chunk` (unregistering its S6 LRU slot)
/// once the block's `gpu_resident` mask becomes empty. Returns whether a page was not in system memory before.
#[inline(never)]
pub(super) fn migrate_to_cpu(
    range: &ManagedRange,
    base: u64,
    length: u64,
    mmap_locked: bool,
) -> Result<bool, NvStatus> {
    let Some(geo) = geometry(range) else {
        return Ok(false);
    };
    let end = base.saturating_add(length);
    let mut moved = false;
    for i in geo.block_index(base).unwrap_or(0)..(range.nblocks as usize) {
        let Some(block) = geo.block(i) else {
            continue;
        };
        if block.start >= end {
            break;
        }
        if block.end < base || is_slot_dead(range, i) {
            continue;
        }
        let block_guard = BlockGuard::lock(range.owner, block.window());
        let Some((b, Some(s5))) = ensure_slot(range, i, &block) else {
            return Err(status::NO_MEMORY);
        };
        if b.live == 0 {
            continue;
        }
        let Some(scratch) = scratch_for_block(&block_guard) else {
            return Err(status::NO_MEMORY);
        };
        s5.thrashing.reset();
        scratch.target = mm::closing_mask(&block, &b.live_mask, base, end);
        if scratch.target.is_empty() {
            continue;
        }
        moved |= !scratch.target.is_subset_of(&s5.residency.cpu_resident);
        let map_cpu = mmap_locked && !range.mapping.is_null();
        if let Err(e) = execute_make_resident_cpu(
            range,
            b,
            s5,
            &block,
            ptr::null_mut(),
            0,
            false,
            map_cpu,
            true,
            scratch,
        ) {
            return Err(if e == ENOMEM {
                status::NO_MEMORY
            } else {
                status::INVALID_STATE
            });
        }
        // Release now-idle VRAM chunk back to RM through the async release queue so VRAM capacity returns under cap.
        if s5.residency.gpu_resident.is_empty()
            && s5.residency.gpu_mapped_vid.is_empty()
            && let Some(chunk) = s5.residency.vram_chunk.take()
        {
            let flush = if uvm_ch_valid(chunk.gpu_id) {
                FlushOutcome::Done
            } else {
                FlushOutcome::Failed
            };
            release_or_quarantine_vram_chunk_with_lru(chunk, Some(&mut s5.lru_slot), flush);
        }
    }
    Ok(moved)
}

/// Stage S5 `UVM_QUERY_RESIDENCY` backend query (`uvm_va_range.c:941-985`): returns `Some(res)` when `address` falls
/// inside an S5 range (`Some(Some((Gpu(minor), -1)))` for VRAM, `Some(Some((Cpu, nid)))` for CPU, `Some(None)` for
/// unpopulated or lost-on-session-stop), or `None` if `address` does not belong to an S5 range.
pub(super) fn page_residency(
    table: &KernelVec<ManagedRange>,
    owner: usize,
    address: u64,
) -> Option<Option<(ProcessorId, i32)>> {
    let (ri, i, page, block) = find_live(table, owner, address & !(PAGE_4K - 1))?;
    let range = table.as_slice().get(ri)?;
    if !is_s5(range) || i >= range.nblocks as usize {
        return None;
    }
    let _block = BlockGuard::lock(owner, block.window());
    let SlotView::Live(b, Some(s5)) = slot_view(range, i) else {
        return Some(None);
    };
    let cpu_nid = if s5.residency.cpu_resident.test(page) && b.populated() {
        let flags = b.flags();
        let chunk = b.chunk();
        let kva = if flags & BLOCK_CHUNK_2M != 0 {
            chunk.cast::<u8>().wrapping_add(page * PAGE_4K as usize).cast::<c_void>()
        } else if chunk.is_null() {
            ptr::null_mut()
        } else {
            array_kva(chunk, page)
        };
        if kva.is_null() {
            -1
        } else {
            unsafe { nv_rs_uvm_page_nid(kva) }
        }
    } else {
        -1
    };
    Some(s5.residency.page_residency(page, s5.vram_gpu_minor, cpu_nid))
}

/// Stage S5 policy mirror: updates `LazyRangePolicy` in O(1) and only touches already-materialized `S5Block`
/// slots under `BlockGuard`, avoiding eager block allocations on `cudaMallocManaged` + `cudaMemAdvise`.
pub(super) fn update_policy(
    r: &ManagedRead,
    owner: usize,
    base: u64,
    length: u64,
    policy: &ManagedPolicy,
) {
    let end = base.saturating_add(length);
    for range in ranges(r).iter() {
        if !range.active || !range.tracked || range.owner != owner || !is_s5(range) {
            continue;
        }
        let r_end = range.base.saturating_add(u64::from(range.pages) * PAGE_4K);
        if end <= range.base || base >= r_end {
            continue;
        }
        let (live_only, need_materialize) = if !range.policy.is_null() {
            let (live_count, overflowed) = {
                let mut _vp = super::VramPoolGuard::lock();
                unsafe { (&mut *range.policy).apply_update(range.base, r_end, base, end, policy) }
            };
            if !overflowed && live_count == 0 {
                continue;
            }
            (!overflowed, overflowed)
        } else {
            (false, true)
        };
        let Some(geo) = geometry(range) else {
            continue;
        };
        for i in 0..(range.nblocks as usize) {
            let Some(block) = geo.block(i) else {
                continue;
            };
            if block.end < base || block.start >= end || is_slot_dead(range, i) {
                continue;
            }
            if live_only && !range.slots.is_null() {
                let p = unsafe { (*range.slots.add(i)).load(Ordering::Acquire) };
                if p as usize <= DEAD_SLOT_PTR {
                    continue;
                }
            }
            let _block = BlockGuard::lock(owner, block.window());
            let s5 = if need_materialize {
                let Some((_, Some(s5))) = ensure_slot(range, i, &block) else {
                    continue;
                };
                s5
            } else {
                let Some((_, Some(s5))) = slot_live_mut(range, i) else {
                    continue;
                };
                s5
            };
            s5.policy = *policy;
            s5.thrashing.policy_changed();
        }
    }
}

/// UvmCh timed out or became invalid while [`s5_teardown_block_post_flush`] waited for a copy of the block: its CPU
/// pages are never freed, and its chunk is not released but quarantined. Returns whether there was one.
fn leak_unfinished_copy(b: &BlockBacking, s5: &mut S5Block) -> bool {
    b.flags.fetch_or(BLOCK_LEAKED, Ordering::Release);
    let Some(chunk) = s5.residency.vram_chunk else {
        return false;
    };
    release_or_quarantine_vram_chunk_with_lru(chunk, Some(&mut s5.lru_slot), FlushOutcome::Failed);
    true
}

/// Executes the post-invalidate teardown plan for one S5 block under `ManagedWrite` (exclusive ownership of `range`
/// and `scratch` slot 0), strictly enforcing invariant I4 (`WaitUvmChTracker` -> `FreeCpuChunks` / `ReleaseVramChunk`
/// or `QuarantineVramChunk`; never calling RM release under `managed_sem`).
#[inline(never)]
fn s5_teardown_block_post_flush(
    b: &BlockBacking,
    s5: &mut S5Block,
    closing: &PageMask,
    remaining_live: &PageMask,
    flush_outcome: FlushOutcome,
    scratch: &mut S5Scratch,
) {
    let tracker = if s5.residency.last_ce_payload == 0 {
        S5CeTracker::Done
    } else {
        uvm_ch_ce_tracker(s5.last_ce_gpu_id, s5.last_ce_build, s5.residency.last_ce_payload)
    };
    let vram_ch_valid = s5
        .residency
        .vram_chunk
        .map_or(true, |c| uvm_ch_valid(c.gpu_id));
    let (ch_valid, ch_session, ch_progress) = match tracker {
        S5CeTracker::Done => (vram_ch_valid, s5.last_ce_build, s5.residency.last_ce_payload),
        S5CeTracker::Live(done) => (vram_ch_valid, s5.last_ce_build, done),
        S5CeTracker::Invalid => (false, 0, 0),
    };
    let ctx = mm::TeardownContext {
        uvm_ch_valid: ch_valid,
        uvm_ch_session: ch_session,
        uvm_ch_progress: ch_progress,
        flush: Some(flush_outcome),
    };
    mm::plan_block_teardown_into(
        closing,
        remaining_live,
        &s5.residency,
        &ctx,
        &mut scratch.masks,
        &mut scratch.plan,
    );
    // On failed Downgrade invalidate (R620_TLB_STALE), permanently leak CPU-only blocks too (I4),
    // matching modes 1-2 (`close_range` BackingFate::Leak).
    if remaining_live.is_empty() && flush_outcome == FlushOutcome::Failed {
        b.flags.fetch_or(BLOCK_LEAKED, Ordering::Release);
    }

    let mut freed_cpu = false;
    let mut cleared_vram = false;
    let n_steps = scratch.plan.len();
    for si in 0..n_steps {
        let step = scratch.plan.steps()[si];
        match step {
            mm::PlanStep::UnmapCpu { .. } => {
                s5.residency.apply_unmap_cpu(&scratch.masks.cpu_unmap);
            }
            mm::PlanStep::RevokeAllGpuTrees { .. } => {
                s5.residency.apply_revoke_all_gpu(&scratch.masks.gpu_revoke);
            }
            mm::PlanStep::WaitUvmChTracker { target_payload } => {
                if uvm_ch_wait_tracker(s5.last_ce_gpu_id, s5.last_ce_build, target_payload).is_err()
                {
                    cleared_vram |= leak_unfinished_copy(b, s5);
                    break;
                }
            }
            mm::PlanStep::FreeCpuChunks => {
                free_block(b);
                freed_cpu = true;
            }
            mm::PlanStep::ReleaseVramChunk { chunk } => {
                release_or_quarantine_vram_chunk_with_lru(
                    chunk,
                    Some(&mut s5.lru_slot),
                    FlushOutcome::Done,
                );
                cleared_vram = true;
            }
            mm::PlanStep::QuarantineVramChunk { chunk } => {
                release_or_quarantine_vram_chunk_with_lru(
                    chunk,
                    Some(&mut s5.lru_slot),
                    FlushOutcome::Failed,
                );
                cleared_vram = true;
            }
            mm::PlanStep::DeferTeardown => {
                // Dead block waiting for deferred invalidate must never be picked by S6 eviction!
                if let Some(chunk) = s5.residency.vram_chunk
                    && s5.lru_slot != mm::VRAM_LRU_NONE
                {
                    let mut vp = VramPoolGuard::lock();
                    let _ = vram_pool(&mut vp).lru_unregister(s5.lru_slot, chunk.slab_id, false);
                    s5.lru_slot = mm::VRAM_LRU_NONE;
                }
            }
            _ => {}
        }
    }

    if !remaining_live.is_empty() {
        // A chunk without a page is given back or gets another block's data, and nobody asks for the ticket of the
        // copy into it. That of a queued fault may still run.
        if s5.residency.vram_chunk.is_some()
            && s5.residency.gpu_resident.is_subset_of(closing)
            && settle_ce_ticket(b, s5).is_err()
        {
            cleared_vram |= leak_unfinished_copy(b, s5);
        }
        // Partial VMA close: clear dead pages from residency masks so invariants stay exact.
        for w in 0..8 {
            s5.residency.cpu_resident.words[w] &= !closing.words[w];
            s5.residency.gpu_resident.words[w] &= !closing.words[w];
        }
    }
    s5.residency.apply_teardown_complete(freed_cpu, cleared_vram);
}

/// Stage S5/S6 `close_range` block teardown under `ManagedWrite`, after GPU PTEs were unmapped and invalidated.
#[inline(never)]
fn s5_close_range_blocks(
    range: &mut ManagedRange,
    geo: &RangeGeometry,
    start: u64,
    end: u64,
    flush: TlbFlush,
) {
    let flush_outcome = outcome(flush);
    let nblocks = range.nblocks as usize;
    let mut any_live = false;
    if !range.slots.is_null() {
        for i in 0..nblocks {
            let Some(block) = geo.block(i) else {
                continue;
            };
            let p = unsafe { (*range.slots.add(i)).load(Ordering::Acquire) };
            if p as usize == DEAD_SLOT_PTR {
                continue;
            }
            if p.is_null() {
                let closing = mm::closing_mask(&block, &block.window_mask(), start, end);
                if closing.is_empty() {
                    any_live = true;
                    continue;
                }
                if block.window_mask().is_subset_of(&closing) {
                    unsafe {
                        (*range.slots.add(i))
                            .store(DEAD_SLOT_PTR as *mut LazyBlock, Ordering::Release);
                    }
                    continue;
                }
                let Some((b, Some(s5))) = ensure_slot_mut(range, i, &block) else {
                    any_live = true;
                    continue;
                };
                let remaining = b.live_mask.and_not(&closing);
                let _ = s5;
                b.live_mask = remaining;
                b.live = remaining.weight();
                any_live |= b.live != 0;
                continue;
            }
            let b = unsafe { &mut (*p).backing };
            let s5 = unsafe { &mut (*p).s5 };
            let closing = mm::closing_mask(&block, &b.live_mask, start, end);
            if !closing.is_empty() {
                let remaining = b.live_mask.and_not(&closing);
                if let Some(scratch) = scratch_for_writer_raw() {
                    s5_teardown_block_post_flush(b, s5, &closing, &remaining, flush_outcome, scratch);
                } else if remaining.is_empty() {
                    match mm::backing_fate(flush_outcome) {
                        mm::BackingFate::Free => free_block(b),
                        mm::BackingFate::Wait => {}
                        mm::BackingFate::Leak => {
                            b.flags.fetch_or(BLOCK_LEAKED, Ordering::Release);
                        }
                    }
                    if let Some(chunk) = s5.residency.vram_chunk {
                        release_or_quarantine_vram_chunk_with_lru(
                            chunk,
                            Some(&mut s5.lru_slot),
                            flush_outcome,
                        );
                        s5.residency
                            .apply_teardown_complete(false, flush_outcome != FlushOutcome::Deferred);
                    }
                }
                b.live_mask = remaining;
                b.live = remaining.weight();
            }
            // only a block this close tore down: one kept by an earlier Deferred close (nothing left to close) still
            // owns its chunks, which go with the range after its own invalidate (`free_range`)
            if !closing.is_empty()
                && b.live == 0
                && mm::backing_fate(flush_outcome) != mm::BackingFate::Wait
            {
                if !range.policy.is_null() {
                    let mut _vp = super::VramPoolGuard::lock();
                    unsafe {
                        let lp = &mut *range.policy;
                        lp.live_s5_count = lp.live_s5_count.saturating_sub(1);
                    }
                }
                unsafe {
                    nv_rs_uvm_kvfree(p.cast());
                    (*range.slots.add(i))
                        .store(DEAD_SLOT_PTR as *mut LazyBlock, Ordering::Release);
                }
            } else {
                any_live |= b.live != 0;
            }
        }
        if !any_live {
            free_range(range);
        }
        return;
    }
    for i in 0..nblocks {
        let Some(block) = geo.block(i) else {
            continue;
        };
        let b = unsafe { &mut *range.blocks.add(i) };
        let s5 = unsafe { &mut *range.s5.add(i) };
        let closing = mm::closing_mask(&block, &b.live_mask, start, end);
        if !closing.is_empty() {
            let remaining = b.live_mask.and_not(&closing);
            if let Some(scratch) = scratch_for_writer_raw() {
                s5_teardown_block_post_flush(b, s5, &closing, &remaining, flush_outcome, scratch);
            } else if remaining.is_empty() {
                match mm::backing_fate(flush_outcome) {
                    mm::BackingFate::Free => free_block(b),
                    mm::BackingFate::Wait => {}
                    mm::BackingFate::Leak => {
                        b.flags.fetch_or(BLOCK_LEAKED, Ordering::Release);
                    }
                }
                if let Some(chunk) = s5.residency.vram_chunk {
                    release_or_quarantine_vram_chunk_with_lru(
                        chunk,
                        Some(&mut s5.lru_slot),
                        flush_outcome,
                    );
                    s5.residency.apply_teardown_complete(false, flush_outcome != FlushOutcome::Deferred);
                }
            }
            b.live_mask = remaining;
            b.live = remaining.weight();
        }
        any_live |= b.live != 0;
    }
    if !any_live {
        free_range(range);
    }
}

/// Stage S5/S6 `retire` under `ManagedWrite`: preserves both `blocks`/`slots` and `s5` on `Deferred`, or runs
/// post-flush teardown on every block and frees `s5` + `blocks` / `slots` on `Done` / `Failed`.
#[inline(never)]
fn s5_retire_range(range: &mut ManagedRange, flush: TlbFlush) {
    let flush_outcome = outcome(flush);
    if !range.slots.is_null() {
        let nblocks = range.nblocks as usize;
        if mm::backing_fate(flush_outcome) == mm::BackingFate::Wait {
            for i in 0..nblocks {
                let p = unsafe { (*range.slots.add(i)).load(Ordering::Acquire) };
                if p as usize > DEAD_SLOT_PTR {
                    let s5 = unsafe { &mut (*p).s5 };
                    if let Some(chunk) = s5.residency.vram_chunk
                        && s5.lru_slot != mm::VRAM_LRU_NONE
                    {
                        let mut vp = VramPoolGuard::lock();
                        let _ = vram_pool(&mut vp).lru_unregister(s5.lru_slot, chunk.slab_id, false);
                        s5.lru_slot = mm::VRAM_LRU_NONE;
                    }
                }
            }
            range.active = false;
            range.retired = true;
            range.mapping = ptr::null_mut();
            unsafe { super::nv_rs_uvm_schedule_deferred_drain() };
            return;
        }
        let empty = PageMask::empty();
        for i in 0..nblocks {
            let p = unsafe { (*range.slots.add(i)).load(Ordering::Acquire) };
            if p as usize > DEAD_SLOT_PTR {
                let b = unsafe { &mut (*p).backing };
                let s5 = unsafe { &mut (*p).s5 };
                if let Some(scratch) = scratch_for_writer_raw() {
                    s5_teardown_block_post_flush(b, s5, &empty, &empty, flush_outcome, scratch);
                } else {
                    if flush_outcome == FlushOutcome::Done {
                        free_block(b);
                    } else {
                        b.flags.fetch_or(BLOCK_LEAKED, Ordering::Release);
                    }
                    if let Some(chunk) = s5.residency.vram_chunk {
                        release_or_quarantine_vram_chunk_with_lru(
                            chunk,
                            Some(&mut s5.lru_slot),
                            flush_outcome,
                        );
                    }
                }
                unsafe { nv_rs_uvm_kvfree(p.cast()) };
            }
        }
        unsafe { nv_rs_uvm_kvfree(range.slots.cast()) };
        free_range_policy(range);
        *range = ManagedRange::empty();
        return;
    }
    if mm::backing_fate(flush_outcome) == mm::BackingFate::Wait {
        for i in 0..(range.nblocks as usize) {
            let s5 = unsafe { &mut *range.s5.add(i) };
            if let Some(chunk) = s5.residency.vram_chunk
                && s5.lru_slot != mm::VRAM_LRU_NONE
            {
                let mut vp = VramPoolGuard::lock();
                let _ = vram_pool(&mut vp).lru_unregister(s5.lru_slot, chunk.slab_id, false);
                s5.lru_slot = mm::VRAM_LRU_NONE;
            }
        }
        range.active = false;
        range.retired = true;
        range.mapping = ptr::null_mut();
        unsafe { super::nv_rs_uvm_schedule_deferred_drain() };
        return;
    }
    let nblocks = range.nblocks as usize;
    let empty = PageMask::empty();
    for i in 0..nblocks {
        let b = unsafe { &mut *range.blocks.add(i) };
        let s5 = unsafe { &mut *range.s5.add(i) };
        if let Some(scratch) = scratch_for_writer_raw() {
            s5_teardown_block_post_flush(b, s5, &empty, &empty, flush_outcome, scratch);
        } else {
            if flush_outcome == FlushOutcome::Done {
                free_block(b);
            } else {
                b.flags.fetch_or(BLOCK_LEAKED, Ordering::Release);
            }
            if let Some(chunk) = s5.residency.vram_chunk {
                release_or_quarantine_vram_chunk_with_lru(
                    chunk,
                    Some(&mut s5.lru_slot),
                    flush_outcome,
                );
            }
        }
    }
    if !range.s5.is_null() {
        unsafe { nv_rs_uvm_kvfree(range.s5.cast()) };
    }
    if !range.blocks.is_null() {
        unsafe { nv_rs_uvm_kvfree(range.blocks.cast()) };
    }
    free_range_policy(range);
    *range = ManagedRange::empty();
}

#[cfg(test)]
mod r13_tests {
    use super::*;

    fn make_s5_and_pending() -> (S5Block, PendingBlockMap) {
        let mut s5 = core::mem::MaybeUninit::<S5Block>::zeroed();
        unsafe { init_s5_block(s5.as_mut_ptr(), &ManagedPolicy::default_policy()) };
        let mut s5 = unsafe { s5.assume_init() };
        let chunk = mm::VramChunk::new(1, 42, 0x0000_0001_0000_0000);
        s5.residency.vram_chunk = Some(chunk);
        s5.residency.gpu_resident = PageMask {
            words: [u64::MAX; 8],
        };
        s5.last_ce_gpu_id = 1;
        s5.last_ce_build = 7;
        s5.residency.last_ce_session = 7;
        s5.residency.last_ce_payload = 100;
        let pending = PendingBlockMap {
            token: 1,
            pdb: uvm_push::Phys {
                address: 0x2000_0000,
                aperture: uvm_push::Aperture::Vid,
            },
            owner: 0x1000,
            window: 0x4000_0000,
            vram_phys: chunk.phys_base,
            ce_build: 7,
            ce_payload: 100,
            slab_id: 42,
            big: u32::MAX,
            prot: Protection::ReadWriteAtomic,
            by_fault: true,
        };
        (s5, pending)
    }

    /// A migrate's entry gets its PTEs as a whole or not at all.
    #[test]
    fn stage2_maps_the_entry_of_a_migrate_as_a_whole() {
        let (mut s5, mut m) = make_s5_and_pending();
        m.by_fault = false;
        let (all, none) = (PageMask::of_big_pages(u32::MAX), PageMask::empty());
        let to_map = |s5: &S5Block| stage2_pages_to_map(BLOCK_POPULATED, s5, &m);
        assert_eq!(to_map(&s5), (true, all));

        // Another copy since, to the same chunk, or one that somebody waited for: must NOT clear or map.
        for payload in [101, 0] {
            s5.residency.last_ce_payload = payload;
            assert_eq!(to_map(&s5), (false, none));
        }
        s5.residency.last_ce_payload = 100;

        // Already mapped concurrently (e.g. ReadOnly SetAccessedBy): must NOT clobber.
        s5.residency.gpu_mapped_vid.set(0);
        assert_eq!(to_map(&s5), (true, none));
        s5.residency.gpu_mapped_vid.clear_all_in_place();
        // the CPU took a page back
        s5.residency.gpu_resident.clear(0);
        assert_eq!(to_map(&s5), (true, none));
    }

    /// Of a fault's entry the pages get PTEs that are still there and have none.
    #[test]
    fn stage2_maps_what_is_left_of_the_entry_of_a_fault() {
        let (mut s5, mut m) = make_s5_and_pending();
        m.big = 1 << 3 | 1 << 9;
        assert_eq!(m.first_va(), m.window + 3 * PAGE_64K);
        s5.residency.gpu_resident = PageMask::of_big_pages(m.big | 1);
        let to_map = |s5: &S5Block| stage2_pages_to_map(BLOCK_POPULATED, s5, &m);
        assert_eq!(to_map(&s5), (true, PageMask::of_big_pages(m.big)));
        // a neighbour with a PTE, then a page of its own with one
        s5.residency.gpu_mapped_vid.set(0);
        assert_eq!(to_map(&s5), (true, PageMask::of_big_pages(m.big)));
        s5.residency.gpu_mapped_vid = PageMask::of_big_pages(1 << 9 | 1);
        assert_eq!(to_map(&s5), (true, PageMask::of_big_pages(1 << 3)));
        // the CPU took a page back, and has waited for the copies
        s5.residency.gpu_resident.clear(3 * 16 + 15);
        let mut left = PageMask::of_big_pages(1 << 3);
        left.clear(3 * 16 + 15);
        assert_eq!(to_map(&s5), (true, left));
        s5.residency.last_ce_payload = 0;
        assert_eq!(to_map(&s5), (false, left));
        // a newer copy, which may still run
        s5.residency.last_ce_payload = 101;
        assert_eq!(to_map(&s5), (false, PageMask::empty()));
    }

    /// Nor does any entry of a block get one whose memory is leaked, lost or another chunk since.
    #[test]
    fn stage2_maps_nothing_of_a_block_that_lost_its_memory() {
        for by_fault in [false, true] {
            let (mut s5, mut m) = make_s5_and_pending();
            m.by_fault = by_fault;
            let none = PageMask::empty();
            assert_eq!(stage2_pages_to_map(BLOCK_POPULATED | BLOCK_LEAKED, &s5, &m), (false, none));
            s5.residency.lost_on_session_stop = true;
            assert_eq!(stage2_pages_to_map(BLOCK_POPULATED, &s5, &m), (true, none));
            s5.residency.lost_on_session_stop = false;
            m.slab_id += 1;
            assert_eq!(stage2_pages_to_map(BLOCK_POPULATED, &s5, &m), (true, none));
        }
    }

    /// A block whose copy to video memory still runs has no mapping to revoke, so nothing but a first copy that is not
    /// pipelined keeps its copy back from reading video memory too early.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn the_first_copy_to_the_cpu_is_never_pipelined() {
        use crate::ga10x_uvmch::test_gpu::{decode, Op};
        const VID: u64 = 0x4000_0000;
        const SYS: u64 = 0x20_0000_0000;
        let mut pages = PageMask::empty();
        for page in [0, 1, 2, 7] {
            pages.set(page);
        }
        // pages 0 and 1 are one run in system memory, 2 is apart from them
        let mut dma = [0u64; PAGES_PER_BLOCK];
        (dma[0], dma[1], dma[2], dma[7]) = (SYS, SYS + PAGE_4K, SYS + 0x10_0000, SYS + 0x20_0000);
        let copy = |page: u64, src: u64, pages: u64, pipelined: bool| Op::Copy {
            dst: src,
            src: VID + page * PAGE_4K,
            bytes: (pages * PAGE_4K) as u32,
            pipelined,
        };
        let pdb = uvm_push::Phys {
            address: 0x2000_0000,
            aperture: uvm_push::Aperture::Vid,
        };
        for revoke in [&[][..], &[pdb][..]] {
            let encode = |chunk2m: bool| {
                let mut words = vec![0u32; 256];
                let mut p = uvm_push::Push::new(words.as_mut_slice(), 256);
                encode_revoke_and_copy_to_cpu(&mut p, revoke, VID, &pages, chunk2m, SYS, &dma).unwrap();
                let used = p.dwords() as usize;
                let ops = decode(&words[..used]);
                let first_copy = ops.iter().position(|op| matches!(op, Op::Copy { .. })).unwrap();
                let before: &[Op] = if revoke.is_empty() { &[] } else { &[Op::Invalidate, Op::WaitForIdle] };
                assert_eq!(&ops[..first_copy], before);
                ops[first_copy..].to_vec()
            };
            assert_eq!(
                encode(false),
                [
                    copy(0, dma[0], 2, false),
                    copy(2, dma[2], 1, true),
                    copy(7, dma[7], 1, true)
                ]
            );
            assert_eq!(
                encode(true),
                [copy(0, SYS, 3, false), copy(7, SYS + 7 * PAGE_4K, 1, true)]
            );
        }
    }

    #[test]
    fn block_backing_size_with_the_gpu_pte_marker() {
        // `chunk_hi_mask: AtomicU32` fills the 4-byte alignment hole before `live_mask: PageMask`; the marker after it
        // adds one aligned word.
        assert_eq!(core::mem::size_of::<BlockBacking>(), 96);
    }

    #[test]
    fn o8b_order_ladder_full_fragmented_partial_and_dma_coalescing() {
        // Case A: Full 2 MiB block with order-8 available -> 2 x 1 MiB compound chunks, 2 DMA maps,
        // 2 coalesced CE runs, all 32 x 64 KiB bits set, and 2 head-only frees.
        let full = PageMask {
            words: [u64::MAX; 8],
        };
        let mut array = [ptr::null_mut::<c_void>(); PAGES_PER_BLOCK];
        let mut next_addr: usize = 0x1000_0000;
        let mut alloc_log: [(u32, bool, usize); 64] = [(0, false, 0); 64];
        let mut n_alloc = 0usize;
        let (orders, mid, o0) = alloc_cpu_page_array_with(
            array.as_mut_ptr().cast::<c_void>(),
            &full,
            None,
            |order, zero| {
                let bytes = (PAGE_4K as usize) << order;
                // Keep synthetic base naturally aligned to chunk size.
                next_addr = (next_addr + bytes - 1) & !(bytes - 1);
                let addr = next_addr;
                next_addr += bytes * 2; // leave gap so separate chunks are non-adjacent
                alloc_log[n_alloc] = (order, zero, addr);
                n_alloc += 1;
                addr as *mut c_void
            },
            |_| panic!("unexpected unwind free"),
        )
        .expect("order-8 full block");
        assert_eq!((mid, o0), (2, 0));
        assert_eq!(n_alloc, 2);
        assert_eq!(alloc_log[0].0, 8);
        assert_eq!(alloc_log[1].0, 8);
        assert!(alloc_log[0].1 && alloc_log[1].1);
        assert_eq!(orders.mask_64k, u32::MAX);
        assert_eq!(orders.hi_mask, 0b11);
        for p in 0..PAGES_PER_BLOCK {
            let expected_head = if p < 256 { 0 } else { 256 };
            assert_eq!(orders.chunk_for_page(p), (expected_head, 8));
            let expected_ptr = alloc_log[usize::from(p >= 256)].2 + (p - expected_head) * PAGE_4K as usize;
            assert_eq!(array[p] as usize, expected_ptr);
        }

        // Verify resolve_array_dmas_with calls map_chunk ONLY twice (1 per order-8 chunk),
        // yields 64K-aligned addresses at every 64K slot, and coalesces into 2 contiguous CE runs.
        let mut dma_addrs = [0u64; PAGES_PER_BLOCK];
        let mut map_calls: [(usize, u32); 16] = [(0, 0); 16];
        let mut n_maps = 0usize;
        resolve_array_dmas_with(orders, &full, &mut dma_addrs, |head_page, order| {
            map_calls[n_maps] = (head_page, order);
            n_maps += 1;
            Some(array[head_page] as u64)
        })
        .expect("resolve order-8 dmas");
        assert_eq!(n_maps, 2);
        assert_eq!(map_calls[0], (0, 8));
        assert_eq!(map_calls[1], (256, 8));
        for sub in 0..32usize {
            assert_eq!(dma_addrs[sub * 16] & (PAGE_64K - 1), 0);
        }
        // Count contiguous DMA runs exactly as `ce_populate_vram_async` does.
        let mut runs = 0usize;
        let mut cur = 0usize;
        while cur < PAGES_PER_BLOCK {
            let start = dma_addrs[cur];
            let mut next = cur + 1;
            while next < PAGES_PER_BLOCK && dma_addrs[next] == start + ((next - cur) as u64) * PAGE_4K {
                next += 1;
            }
            runs += 1;
            cur = next;
        }
        assert_eq!(runs, 2);

        // Verify free_page_array_chunks_with frees ONLY the 2 compound heads.
        let mut freed = [0usize; 8];
        let mut n_freed = 0usize;
        free_page_array_chunks_with(array.as_mut_ptr().cast::<c_void>(), orders, PAGES_PER_BLOCK, |p| {
            freed[n_freed] = p as usize;
            n_freed += 1;
        });
        assert_eq!(n_freed, 2);
        assert_eq!(freed[0], alloc_log[0].2);
        assert_eq!(freed[1], alloc_log[1].2);

        // Case B: Mixed fragmentation ladder (o8=0, 1x o7, 1x o6, 1x o5, 1x o4, then o0).
        let mut array2 = [ptr::null_mut::<c_void>(); PAGES_PER_BLOCK];
        let mut avail = [512u32, 0, 0, 0, 1, 1, 1, 1, 0]; // orders 0..=8
        let mut fail_counts = [0u32; 9];
        let mut alloc_heads = [0usize; 300];
        let mut n_heads = 0usize;
        let mut next2: usize = 0x2000_0000;
        let (orders2, mid2, o0_2) = alloc_cpu_page_array_with(
            array2.as_mut_ptr().cast::<c_void>(),
            &full,
            None,
            |order, _| {
                let idx = order as usize;
                if avail[idx] == 0 {
                    fail_counts[idx] += 1;
                    return ptr::null_mut();
                }
                avail[idx] -= 1;
                let bytes = (PAGE_4K as usize) << order;
                next2 = (next2 + bytes - 1) & !(bytes - 1);
                let addr = next2;
                next2 += bytes * 2;
                alloc_heads[n_heads] = addr;
                n_heads += 1;
                addr as *mut c_void
            },
            |_| panic!("unexpected unwind free"),
        )
        .expect("mixed ladder");
        // Layout: 0..128 (o7), 128..192 (o6), 192..224 (o5), 224..240 (o4), 240..512 (272 x o0).
        assert_eq!((mid2, o0_2), (4, 272));
        assert_eq!(n_heads, 276);
        // Per-block max_order short-circuit ensures each exhausted order >= 4 fails at most ONCE!
        for o in 4..=8usize {
            assert_eq!(fail_counts[o], 1, "order {o} should fail once then be skipped");
        }
        assert_eq!(orders2.mask_64k, 0x0000_7fff);
        for p in 0..128 {
            assert_eq!(orders2.chunk_for_page(p), (0, 7));
        }
        for p in 128..192 {
            assert_eq!(orders2.chunk_for_page(p), (128, 6));
        }
        for p in 192..224 {
            assert_eq!(orders2.chunk_for_page(p), (192, 5));
        }
        for p in 224..240 {
            assert_eq!(orders2.chunk_for_page(p), (224, 4));
        }
        for p in 240..512 {
            assert_eq!(orders2.chunk_for_page(p), (p, 0));
        }
        // Single-page fault inside the order-7 chunk maps ONLY that 1 chunk!
        let mut single_mask = PageMask::empty();
        single_mask.set(77);
        let mut single_dma = [0u64; PAGES_PER_BLOCK];
        let mut single_calls = 0usize;
        resolve_array_dmas_with(orders2, &single_mask, &mut single_dma, |head, order| {
            single_calls += 1;
            assert_eq!((head, order), (0, 7));
            Some(0x8000_0000)
        })
        .expect("single page dma");
        assert_eq!(single_calls, 1);
        assert_eq!(single_dma[77], 0x8000_0000 + 77 * PAGE_4K);

        let mut freed2 = [0usize; 300];
        let mut n_freed2 = 0usize;
        free_page_array_chunks_with(array2.as_mut_ptr().cast::<c_void>(), orders2, PAGES_PER_BLOCK, |p| {
            freed2[n_freed2] = p as usize;
            n_freed2 += 1;
        });
        assert_eq!(n_freed2, n_heads);
        assert_eq!(&freed2[..n_freed2], &alloc_heads[..n_heads]);

        // Case C: Partial unaligned live_mask (pages 16..512 = sub 1..32) chooses natural binary
        // alignment: sub=1->o4, sub=2->o5, sub=4->o6, sub=8->o7, sub=16->o8 (5 chunks total).
        let mut partial = full;
        for p in 0..16 {
            partial.clear(p);
        }
        let mut array3 = [ptr::null_mut::<c_void>(); PAGES_PER_BLOCK];
        let mut partial_orders = [0u32; 8];
        let mut n_po = 0usize;
        let mut next3: usize = 0x3000_0000;
        let (orders3, mid3, o0_3) = alloc_cpu_page_array_with(
            array3.as_mut_ptr().cast::<c_void>(),
            &partial,
            None,
            |order, _| {
                partial_orders[n_po] = order;
                n_po += 1;
                let addr = next3;
                next3 += (PAGE_4K as usize) << order;
                addr as *mut c_void
            },
            |_| panic!("unexpected unwind free"),
        )
        .expect("partial aligned ladder");
        assert_eq!((mid3, o0_3), (5, 0));
        assert_eq!(&partial_orders[..n_po], &[4, 5, 6, 7, 8]);
        assert_eq!(orders3.mask_64k, 0xffff_fffe);
        for p in 0..16 {
            assert!(array3[p].is_null());
        }
    }

    #[test]
    fn o8b_order_ladder_partial_failure_unwind_zero_leaks() {
        let full = PageMask {
            words: [u64::MAX; 8],
        };
        let mut array = [ptr::null_mut::<c_void>(); PAGES_PER_BLOCK];
        // Succeed: 1x order-8 (0..256), 1x order-6 (256..320), 3x order-0 (320..323), then OOM at 323.
        let mut avail = [3u32, 0, 0, 0, 0, 0, 1, 0, 1];
        let mut allocated = [0usize; 16];
        let mut n_alloc = 0usize;
        let mut freed = [0usize; 16];
        let mut n_freed = 0usize;
        let mut next_addr: usize = 0x4000_0000;
        let res = alloc_cpu_page_array_with(
            array.as_mut_ptr().cast::<c_void>(),
            &full,
            None,
            |order, _| {
                let idx = order as usize;
                if avail[idx] == 0 {
                    return ptr::null_mut();
                }
                avail[idx] -= 1;
                let bytes = (PAGE_4K as usize) << order;
                next_addr = (next_addr + bytes - 1) & !(bytes - 1);
                let addr = next_addr;
                next_addr += bytes * 2;
                allocated[n_alloc] = addr;
                n_alloc += 1;
                addr as *mut c_void
            },
            |p| {
                freed[n_freed] = p as usize;
                n_freed += 1;
            },
        );
        assert!(res.is_none());
        assert_eq!(n_alloc, 5);
        assert_eq!(n_freed, 5);
        assert_eq!(&freed[..n_freed], &allocated[..n_alloc]);
    }

    #[test]
    fn o8b_copy_pages_zero_elision_for_compound_chunks() {
        let full = PageMask {
            words: [u64::MAX; 8],
        };
        // First order-8 (0..256) completely overwritten by copy_pages -> need_zero == false;
        // second order-8 (256..512) missing page 300 in copy_pages -> need_zero == true.
        let mut copy = full;
        copy.clear(300);
        let mut array = [ptr::null_mut::<c_void>(); PAGES_PER_BLOCK];
        let mut zero_flags = [true; 4];
        let mut n = 0usize;
        let mut next_addr: usize = 0x5000_0000;
        let res = alloc_cpu_page_array_with(
            array.as_mut_ptr().cast::<c_void>(),
            &full,
            Some(&copy),
            |order, need_zero| {
                assert_eq!(order, 8);
                zero_flags[n] = need_zero;
                n += 1;
                let addr = next_addr;
                next_addr += (PAGE_4K as usize) << order;
                addr as *mut c_void
            },
            |_| panic!("unexpected unwind free"),
        );
        assert!(res.is_some());
        assert_eq!(n, 2);
        assert!(!zero_flags[0]);
        assert!(zero_flags[1]);
    }

    #[test]
    fn lazy_mmap_one_gib_and_multi_gib_create_partial_close_and_teardown() {
        const GIB: u64 = 1 << 30;
        const OWNER: usize = 0xdead_beef_1000;
        let saved_mode = mode();
        let saved_sys2m = SYS_2M.load(Ordering::Relaxed);

        for &test_mode in &[2u32, 4u32] {
            assert!(set_mode(test_mode, 1));
            for &(base, len, expect_blocks) in &[
                // Exact Run 108 failing 1 GiB aligned span.
                (0x7fbd_3000_0000u64, GIB, 512u32),
                // Unaligned-to-2MiB 1 GiB span crosses 513 2 MiB windows.
                (0x7fbd_3010_0000u64, GIB, 513u32),
                // Multi-GiB (4 GiB) lazy range.
                (0x7fc0_0000_0000u64, 4 * GIB, 2048u32),
            ] {
                let mut w = ManagedWrite::lock();
                let st = map_range(&mut w, OWNER, ptr::null_mut(), base, len, true);
                assert_eq!(st, status::OK, "mode={test_mode} base={base:#x} len={len:#x}");
                assert!(take_tracked(base));

                let idx = ranges(&w)
                    .iter()
                    .position(|r| r.active && r.owner == OWNER && r.base == base)
                    .expect("mapped lazy range present");
                {
                    let r = &ranges(&w).as_slice()[idx];
                    assert!(r.lazy);
                    assert!(r.tracked);
                    assert_eq!(r.pages, (len / PAGE_4K) as u32);
                    assert_eq!(r.nblocks, expect_blocks);
                    assert!(!r.slots.is_null());
                    assert_eq!(r.s5_enabled, mm::is_vram_mode(test_mode));
                    assert_eq!(!r.policy.is_null(), mm::is_vram_mode(test_mode));
                    // O(1) lazy mmap must not eagerly allocate any per-block backing.
                    for bi in 0..(expect_blocks as usize) {
                        let p = unsafe { (*r.slots.add(bi)).load(Ordering::Acquire) };
                        assert!(p.is_null(), "slot {bi} should start untouched");
                    }
                    let geo = geometry(r).expect("valid geometry");
                    assert_eq!(geo.start, base);
                    assert_eq!(geo.end, base + len - 1);
                    assert_eq!(geo.num_blocks(), expect_blocks as usize);
                }

                // Partial munmap of the first 2 MiB marks slot 0 dead without freeing the range.
                close_range(&mut w, OWNER, base, base + PAGE_2M);
                {
                    let r = &ranges(&w).as_slice()[idx];
                    assert!(r.active, "range stays active after partial close");
                    let p0 = unsafe { (*r.slots).load(Ordering::Acquire) } as usize;
                    if base.is_multiple_of(PAGE_2M) {
                        assert_eq!(p0, DEAD_SLOT_PTR, "whole first 2M block marked dead");
                    } else {
                        assert!(p0 == DEAD_SLOT_PTR || p0 > DEAD_SLOT_PTR);
                    }
                }

                // Closing the remaining span frees slots, policy, and deactivates the range.
                close_range(&mut w, OWNER, base + PAGE_2M, base + len);
                let r = &ranges(&w).as_slice()[idx];
                assert!(!r.active, "range torn down after full close");
                assert!(r.slots.is_null());
                assert!(r.policy.is_null());
                drop(w);
            }
        }

        s5_module_exit();
        let _ = set_mode(saved_mode, saved_sys2m);
    }

    /// A lazy S5 range of `blocks` 2 MiB blocks with every block backed by CPU pages; its index in the range table.
    #[cfg(not(nv_rs_edu_guest))]
    fn backed_lazy_range(w: &mut ManagedWrite, owner: usize, base: u64, blocks: u64) -> usize {
        assert_eq!(map_range(w, owner, ptr::null_mut(), base, blocks * PAGE_2M, true), status::OK);
        let idx = ranges(w)
            .iter()
            .position(|r| r.active && r.owner == owner && r.base == base)
            .expect("mapped lazy range present");
        let range = &ranges(w).as_slice()[idx];
        let geo = geometry(range).expect("valid geometry");
        for i in 0..blocks as usize {
            let block = geo.block(i).expect("block in range");
            let (b, s5) = ensure_slot(range, i, &block).expect("slot");
            assert!(populate_block(b, &block));
            let order9 = b.flags() & BLOCK_CHUNK_2M != 0;
            s5.expect("S5 block").residency.apply_cpu_chunk(order9);
        }
        idx
    }

    /// A page tree of `owner` on `gpu_id` with an empty root; its index.
    #[cfg(not(nv_rs_edu_guest))]
    fn push_tree(owner: usize, gpu_id: u32) -> usize {
        let mut g = PtGuard::lock();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = owner;
        tree.gpu_id = gpu_id;
        tree.token = u64::from(gpu_id);
        assert_eq!(tree.alloc_page(0), Some(0));
        tree.root_phys = 0x1000;
        trees(&mut g).push(tree).expect("tree slot")
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn destroy_tree(ti: usize) {
        let mut pools = SemaphorePoolTable::new();
        let mut g = PtGuard::lock();
        tree_at(&mut g, ti).expect("tree").destroy(&mut pools);
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_close_skips_the_invalidate_only_for_blocks_the_gpu_never_had_a_pte_for() {
        const OWNER: usize = 0xdead_beef_3000;
        const BASE: u64 = 0x7fbd_4000_0000;
        let (saved_mode, saved_sys2m) = (mode(), SYS_2M.load(Ordering::Relaxed));
        assert!(set_mode(4, 1));
        let mut w = ManagedWrite::lock();
        let idx = backed_lazy_range(&mut w, OWNER, BASE, 2);
        let ti = push_tree(OWNER, 0x00e2);
        let range = &ranges(&w).as_slice()[idx];
        let geo = geometry(range).expect("valid geometry");
        let whole = Some((BASE, BASE + 2 * PAGE_2M));
        assert!(!unmap_range_from(range, ti, whole), "touched by the CPU only");

        let block = geo.block(1).expect("second block");
        let (b, _) = ensure_slot(range, 1, &block).expect("slot");
        {
            let mut g = PtGuard::lock();
            let tree = tree_at(&mut g, ti).expect("tree");
            map_block(b, tree, &block, true).expect("mapped");
        }
        // the first block still needs nothing, the second does
        assert!(!unmap_range_from(range, ti, Some((BASE, BASE + PAGE_2M))));
        assert!(unmap_range_from(range, ti, Some((BASE + PAGE_2M, BASE + 2 * PAGE_2M))));

        // PTEs gone, tables detached, no mapping bit, a new backing published: the invalidate after the revoke may
        // still be unconfirmed, so the close asks for its own
        {
            let mut g = PtGuard::lock();
            let tree = tree_at(&mut g, ti).expect("tree");
            mm::merge_prepare(tree, block.window());
            assert_eq!(tree.slot(block.window()), mm::SlotState::Empty);
        }
        free_block(b);
        assert!(!b.populated());
        assert!(unmap_range_from(range, ti, whole));
        assert!(populate_block(b, &block));
        assert!(unmap_range_from(range, ti, whole));

        destroy_tree(ti);
        close_range(&mut w, OWNER, BASE, BASE + 2 * PAGE_2M);
        assert!(!ranges(&w).as_slice()[idx].active);
        drop(w);
        s5_module_exit();
        let _ = set_mode(saved_mode, saved_sys2m);
    }

    /// A copy to video memory that is not known to be done: a page tree made meanwhile gets no PTE to that memory.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_new_tree_gets_no_pte_to_video_memory_before_the_copy_is_done() {
        const OWNER: usize = 0xdead_beef_6000;
        const BASE: u64 = 0x7fbd_6000_0000;
        const GPU: u32 = 0x00e3;
        let (saved_mode, saved_sys2m) = (mode(), SYS_2M.load(Ordering::Relaxed));
        assert!(set_mode(4, 1));
        let mut w = ManagedWrite::lock();
        let idx = backed_lazy_range(&mut w, OWNER, BASE, 1);
        let ti = push_tree(OWNER, GPU);
        let range = &ranges(&w).as_slice()[idx];
        let Some((b, Some(s5))) = slot_live_mut(range, 0) else {
            panic!("no S5 block");
        };
        s5.residency.apply_vram_chunk(mm::VramChunk::new(GPU, 5, 0x4000_0000));
        s5.residency.apply_residency_gpu(&b.live_mask, 0, 0);
        let slot = || tree_at(&mut PtGuard::lock(), ti).expect("tree").slot(BASE);
        let map = || unsafe { with_rmapi_lock(|| s5_map_into_new_tree(range, ti)) };

        // no channel is up that could finish payload 9 of build 3
        s5.last_ce_gpu_id = GPU;
        (s5.last_ce_build, s5.residency.last_ce_payload) = (3, 9);
        assert_eq!(map(), Err(status::INVALID_STATE));
        assert_eq!(slot(), mm::SlotState::Empty);
        assert!(s5.residency.gpu_mapped_vid.is_empty());
        assert_ne!(b.flags() & BLOCK_LEAKED, 0);

        // the same block without a copy
        b.flags.fetch_and(!BLOCK_LEAKED, Ordering::Release);
        (s5.last_ce_build, s5.residency.last_ce_payload) = (0, 0);
        assert_eq!(map(), Ok(()));
        assert!(matches!(slot(), mm::SlotState::Pte2M(_)));

        destroy_tree(ti);
        close_range(&mut w, OWNER, BASE, BASE + PAGE_2M);
        drop(w);
        s5_module_exit();
        let _ = set_mode(saved_mode, saved_sys2m);
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_block_kept_by_a_deferred_close_survives_the_next_close_of_the_range() {
        const OWNER: usize = 0xdead_beef_4000;
        const BASE: u64 = 0x7fbd_5000_0000;
        unsafe extern "C" {
            fn nv_rs_test_uvm_chunk_frees() -> u32;
        }
        let frees = || unsafe { nv_rs_test_uvm_chunk_frees() };
        let (saved_mode, saved_sys2m) = (mode(), SYS_2M.load(Ordering::Relaxed));
        assert!(set_mode(4, 1));
        let mut w = ManagedWrite::lock();
        let idx = backed_lazy_range(&mut w, OWNER, BASE, 3);
        let range = &mut ranges_mut(&mut w).as_mut_slice()[idx];
        let geo = geometry(range).expect("valid geometry");
        let before = frees();
        s5_close_range_blocks(range, &geo, BASE, BASE + PAGE_2M, TlbFlush::Deferred);
        assert_eq!(frees() - before, 0, "kept until an invalidate is confirmed");
        s5_close_range_blocks(range, &geo, BASE + PAGE_2M, BASE + 2 * PAGE_2M, TlbFlush::Done);
        assert!(is_slot_dead(range, 1), "closed with a confirmed invalidate");
        let SlotView::Live(kept, _) = slot_view(range, 0) else {
            panic!("the kept block was dropped with its chunks");
        };
        assert!(kept.populated() && kept.live == 0);
        assert_eq!(frees() - before, 1);

        // the last block goes, and with it the range and what it kept
        close_range(&mut w, OWNER, BASE + 2 * PAGE_2M, BASE + 3 * PAGE_2M);
        assert!(!ranges(&w).as_slice()[idx].active);
        assert!(ranges(&w).as_slice()[idx].slots.is_null());
        assert_eq!(frees() - before, 3);
        drop(w);
        s5_module_exit();
        let _ = set_mode(saved_mode, saved_sys2m);
    }

    /// The chunks RM still has for a [`Migrates`]; `u64::MAX` without one.
    #[cfg(not(nv_rs_edu_guest))]
    static VRAM_LEFT: AtomicU64 = AtomicU64::new(u64::MAX);

    #[cfg(not(nv_rs_edu_guest))]
    std::thread_local! {
        /// How often a migrate asks until another UVM call waits, from then on always. None: no call does.
        static CALL_WAITS_AFTER: core::cell::Cell<Option<u32>> = const { core::cell::Cell::new(None) };
        /// Another migrate waits all the time.
        static MIGRATE_WAITS: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    }

    /// The answer of uvm_node.c.
    #[cfg(not(nv_rs_edu_guest))]
    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_uvm_call_waits(also_migrates: bool) -> bool {
        let left = CALL_WAITS_AFTER.get();
        CALL_WAITS_AFTER.set(left.map(|n| n.saturating_sub(1)));
        left == Some(0) || also_migrates && MIGRATE_WAITS.get()
    }

    /// How many holders `managed_sem` has now.
    #[cfg(not(nv_rs_edu_guest))]
    fn managed_held() -> u32 {
        unsafe extern "C" {
            fn nv_rs_test_uvm_managed_held() -> u32;
        }
        unsafe { nv_rs_test_uvm_managed_held() }
    }

    /// RM's answer to a request for a chunk, under the locks it needs: the RM API node's, and `managed_sem` is free.
    #[cfg(not(nv_rs_edu_guest))]
    pub(super) fn vram_grant_override() -> Option<Result<(u32, u64), i32>> {
        let left = VRAM_LEFT.load(Ordering::Relaxed);
        if left == u64::MAX {
            return None;
        }
        assert!(rmapi_lock_held() || rmapi_node::test_node_lock_held());
        assert_eq!(managed_held(), 0);
        if left == 0 {
            return Some(Err(-12));
        }
        VRAM_LEFT.store(left - 1, Ordering::Relaxed);
        Some(Ok((left as u32, left * PAGE_2M)))
    }

    #[cfg(not(nv_rs_edu_guest))]
    use crate::ga10x_uvmch::test_gpu::{self, Op};
    #[cfg(not(nv_rs_edu_guest))]
    use nv_rs_core::uvm::r620_service::BlockServiced;

    #[cfg(not(nv_rs_edu_guest))]
    const FULL: PageMask = PageMask {
        words: [u64::MAX; 8],
    };

    /// Adjacent lazy ranges nothing has touched, a page tree and a running copy channel, for migrates to the GPU.
    #[cfg(not(nv_rs_edu_guest))]
    struct Migrates {
        tree: usize,
        blocks: u64,
        saved: (u32, u32),
        passes: core::cell::RefCell<Vec<Pass>>,
        /// The refill work fills the pool before a pass gets the node's lock.
        refill: core::cell::Cell<bool>,
        gpu: test_gpu::Channel,
    }

    /// One pass of a migrate.
    #[cfg(not(nv_rs_edu_guest))]
    struct Pass {
        /// It had the RM API node's lock.
        locked: bool,
        /// The blocks it copied, and the chunks it got from RM.
        copied: u64,
        granted: u64,
        ops: Vec<Op>,
    }

    #[cfg(not(nv_rs_edu_guest))]
    impl Pass {
        fn invalidates(&self) -> usize {
            self.ops.iter().filter(|op| **op == Op::Invalidate).count()
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    impl Migrates {
        const OWNER: usize = 0xdead_beef_7000;
        const BASE: u64 = 0x7fbd_8000_0000;
        const GPU: u32 = 0x00e4;

        /// Ranges of `ranges` blocks each, on a GPU with `vram` chunks of which UVM may hold `cap`.
        fn up(ranges: &[u64], cap: u32, vram: u64) -> Self {
            let saved = (mode(), SYS_2M.load(Ordering::Relaxed));
            assert!(set_mode(4, 1));
            VRAM_LEFT.store(vram, Ordering::Relaxed);
            let gpu = test_gpu::Channel::up(Self::GPU);
            let mut blocks = 0;
            {
                let mut w = ManagedWrite::lock();
                for &n in ranges {
                    let base = Self::BASE + blocks * PAGE_2M;
                    assert_eq!(
                        map_range(&mut w, Self::OWNER, ptr::null_mut(), base, n * PAGE_2M, true),
                        status::OK
                    );
                    blocks += n;
                }
            }
            let tree = push_tree(Self::OWNER, Self::GPU);
            vram_pool_activate(Self::GPU);
            {
                let mut g = VramPoolGuard::lock();
                let pool = &mut vram_pool(&mut g).pool;
                pool.set_vram_cap_mb(cap * mm::VRAM_CHUNK_MB);
                // managed memory for a full pool
                pool.add_range(128);
            }
            Self {
                tree,
                blocks,
                saved,
                passes: core::cell::RefCell::default(),
                refill: core::cell::Cell::default(),
                gpu,
            }
        }

        const fn at(block: u64) -> u64 {
            Self::BASE + block * PAGE_2M
        }

        fn slot(&self, block: u64) -> mm::SlotState {
            tree_at(&mut PtGuard::lock(), self.tree).expect("tree").slot(Self::at(block))
        }

        fn with_block<T>(&self, block: u64, f: impl FnOnce(&BlockBacking, &mut S5Block) -> T) -> T {
            let r = ManagedRead::lock();
            let (ri, i, _, b) = find_live(ranges(&r), Self::OWNER, Self::at(block)).expect("live block");
            let range = &ranges(&r).as_slice()[ri];
            let _guard = BlockGuard::lock(Self::OWNER, b.window());
            let (b, s5) = ensure_slot(range, i, &b).expect("slot");
            f(b, s5.expect("S5 block"))
        }

        /// The CPU touches a page of `block`.
        fn cpu_fault(&self, block: u64) {
            let rc = cpu_fault(Self::OWNER, ptr::dangling_mut(), Self::at(block), false);
            assert!(rc >= 0, "{rc}");
        }

        /// One pass. When it returns, the GPU has done everything it was given, every PTE to video memory is to the chunk
        /// that holds its block and was invalidated after it was written, and no invalidate of an old table is open.
        fn pass(&self, backend: &mut KernelUvmBackend, base: u64, length: u64, locked: bool) -> NvStatus {
            let counters = || {
                (
                    S5_GPU_MIGRATIONS.load(Ordering::Relaxed),
                    VRAM_LEFT.load(Ordering::Relaxed),
                )
            };
            let (before, serviced, flushes) = (counters(), s4a_counters().0, Self::flushes());
            let mapped = self.local().len();
            self.gpu.take_ops();
            let mut pass = || backend.managed_prefetch_gpu(u64::from(Self::GPU), base, length);
            let st = if locked { unsafe { with_rmapi_lock(pass) } } else { pass() };
            let (after, ops) = (counters(), self.gpu.take_ops());
            assert_eq!(s4a_counters().0, serviced, "a migrate serves no fault");
            assert_eq!(Self::flushes(), flushes);
            let local = self.local();
            for &block in &local {
                self.with_block(block, |_, s5| {
                    assert!(s5.residency.gpu_resident.is_full() && s5.residency.gpu_mapped_vid.is_full());
                    assert_eq!(s5.residency.last_ce_payload, 0, "{block}");
                    let chunk = s5.residency.vram_chunk.expect("chunk").phys_base;
                    let pte = mm::make_vid_pte(chunk, Protection::ReadWriteAtomic);
                    assert_eq!(self.slot(block), mm::SlotState::Pte2M(pte), "{block}");
                });
            }
            if uvm_ch_valid(Self::GPU) {
                let end = [Op::Invalidate, Op::Release(test_gpu::queued(Self::GPU) as u32)];
                assert!(ops.is_empty() || ops.ends_with(&end[1..]), "{ops:?}");
                assert!(local.len() <= mapped || ops.ends_with(&end), "{ops:?}");
            }
            self.passes.borrow_mut().push(Pass {
                locked,
                copied: after.0 - before.0,
                granted: before.1 - after.1,
                ops,
            });
            st.unwrap()
        }

        /// The first pass over the first `blocks`, for a test that does something else beside it or counts otherwise.
        fn bare_pass(blocks: u64) -> NvStatus {
            let mut backend = KernelUvmBackend {
                migrate: Some(MigratePass::default()),
                ..KernelUvmBackend::default()
            };
            backend.managed_prefetch_gpu(u64::from(Self::GPU), Self::BASE, blocks * PAGE_2M).unwrap()
        }

        /// The passes `nv_rs_uvm_ioctl` makes for one UVM_MIGRATE. `None`: one needs the RM API node's lock and may
        /// not have it (`rm`).
        fn migrate_bytes(&self, offset: u64, length: u64, rm: bool) -> Option<NvStatus> {
            let mut backend = KernelUvmBackend {
                migrate: Some(MigratePass::default()),
                ..KernelUvmBackend::default()
            };
            let mut locked = false;
            loop {
                if locked && self.refill.get() {
                    self.fill_pool();
                }
                let st = self.pass(&mut backend, Self::BASE + offset, length, locked);
                assert!(self.passes.borrow().len() < 1000, "the passes do not come to an end");
                match backend.next_pass {
                    0 => return Some(st),
                    1 if !rm => return None,
                    next => locked = next == 1,
                }
            }
        }

        fn migrate_without_rm(&self, first: u64, blocks: u64) -> Option<NvStatus> {
            self.migrate_bytes(first * PAGE_2M, blocks * PAGE_2M, false)
        }

        fn migrate(&self, first: u64, blocks: u64) -> Option<NvStatus> {
            self.migrate_bytes(first * PAGE_2M, blocks * PAGE_2M, true)
        }

        /// The blocks copied while the RM API node's lock was held.
        fn copied_with_rm(&self) -> u64 {
            self.passes.borrow().iter().filter(|pass| pass.locked).map(|pass| pass.copied).sum()
        }

        /// The pool as the refill work leaves it.
        fn fill_pool(&self) {
            unsafe { with_rmapi_lock(|| vram_pool_prefill_locked(Self::GPU, usize::MAX)) }
        }

        /// The blocks whose PTE is to video memory.
        fn local(&self) -> Vec<u64> {
            let mut g = PtGuard::lock();
            let tree = tree_at(&mut g, self.tree).expect("tree");
            (0..self.blocks)
                .filter(|block| match tree.slot(Self::BASE + block * PAGE_2M) {
                    mm::SlotState::Pte2M(pte) => pte & (3 << 1) == mmu_v2::PTE_APERTURE_VIDEO_MEMORY,
                    _ => false,
                })
                .collect()
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    impl Drop for Migrates {
        fn drop(&mut self) {
            destroy_tree(self.tree);
            close_range(
                &mut ManagedWrite::lock(),
                Self::OWNER,
                Self::BASE,
                Self::BASE + self.blocks * PAGE_2M,
            );
            s5_module_exit();
            VRAM_LEFT.store(u64::MAX, Ordering::Relaxed);
            CALL_WAITS_AFTER.set(None);
            let _ = set_mode(self.saved.0, self.saved.1);
        }
    }

    /// More blocks than the pool ever holds, over two ranges: the migrate goes on after every refill.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_puts_every_block_into_video_memory() {
        let m = Migrates::up(&[300, 40], 1000, 1000);
        m.fill_pool();
        let fallbacks = S5_POOL_EMPTY_FALLBACKS.load(Ordering::Relaxed);
        assert_eq!(m.migrate(0, 340), Some(status::OK));
        assert_eq!(m.local(), Vec::from_iter(0..340));
        assert_eq!(S5_POOL_EMPTY_FALLBACKS.load(Ordering::Relaxed), fallbacks);
        // no more than was needed
        assert_eq!(VRAM_LEFT.load(Ordering::Relaxed), 1000 - 340);
    }

    /// With the cap reached or RM out of memory other blocks go to system memory, the oldest first.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_evicts_other_blocks_when_there_is_no_more_video_memory() {
        for (cap, vram) in [(8, 1000), (1000, 8)] {
            let m = Migrates::up(&[8, 5], cap, vram);
            assert_eq!(m.migrate(0, 8), Some(status::OK));
            assert_eq!(m.local(), Vec::from_iter(0..8));
            assert_eq!(m.migrate(8, 5), Some(status::OK));
            assert_eq!(m.local(), Vec::from_iter(5..13));
        }
    }

    /// Nothing free and nothing to evict: system memory, until RM has memory again.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_asks_rm_again_after_it_was_out_of_memory() {
        let m = Migrates::up(&[4], 1000, 0);
        assert_eq!(m.migrate(0, 4), Some(status::OK));
        assert_eq!(m.local(), []);
        VRAM_LEFT.store(4, Ordering::Relaxed);
        assert_eq!(m.migrate(0, 4), Some(status::OK));
        assert_eq!((m.local(), m.copied_with_rm()), (vec![0, 1, 2, 3], 0));
    }

    /// The first prefetch of a fresh range: RM's lock is held for page tables and chunks, never for a copy, and a pass
    /// without it ends after 32 blocks at most, because another UVM call may wait for it with RM's lock held.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_copies_without_rm() {
        let m = Migrates::up(&[300, 300], 1000, 1000);
        assert_eq!(m.migrate(0, 600), Some(status::OK));
        assert_eq!(m.local(), Vec::from_iter(0..600));
        // no more than was needed
        assert_eq!(VRAM_LEFT.load(Ordering::Relaxed), 1000 - 600);
        assert_eq!(m.copied_with_rm(), 0);
        for (n, pass) in m.passes.borrow().iter().enumerate() {
            let most = if pass.locked { 128 } else { 0 };
            assert!(pass.copied <= 32 && pass.granted <= most, "pass {n}");
            // one for all copies of a pass; the block that found no page directory was copied before and is mapped alone
            assert!(pass.invalidates() <= 1, "pass {n}");
        }
        // three page directories of 256 blocks each, and three times a block found the pool empty
        assert_eq!(m.passes.borrow().iter().filter(|pass| pass.locked).count(), 3 + 3);
    }

    /// The pool may have chunks again when a pass gets RM's lock. The copy is left to the next pass all the same.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_pass_with_rm_does_not_copy_after_a_refill() {
        let m = Migrates::up(&[2], 1000, 1000);
        m.refill.set(true);
        assert_eq!(m.migrate(0, 2), Some(status::OK));
        assert_eq!((m.local(), m.copied_with_rm()), (vec![0, 1], 0));
    }

    /// `nv_rs_uvm_file_ioctl` also asks for RM's lock when a deferred TLB flush does not complete, and may do so before
    /// every pass. Each pass with the lock then still finishes a block.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_ends_when_every_pass_has_the_lock() {
        let m = Migrates::up(&[4], 1000, 1000);
        let mut backend = KernelUvmBackend {
            migrate: Some(MigratePass::default()),
            ..KernelUvmBackend::default()
        };
        let mut pass = || {
            let st = m.pass(&mut backend, Migrates::BASE, 4 * PAGE_2M, true);
            (st, backend.next_pass)
        };
        // the first one finds the pool empty and only gets the chunks
        for done in 0..=4 {
            let more = done < 4;
            let want = if more { (status::MORE_PROCESSING_REQUIRED, 2) } else { (status::OK, 0) };
            assert_eq!(pass(), want);
            assert_eq!(m.local(), Vec::from_iter(0..done));
        }
    }

    /// A pass goes on where the one before it stopped: it does not fetch back what the migrate itself has evicted.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_of_more_than_the_cap_copies_every_block_once() {
        let m = Migrates::up(&[50], 20, 1000);
        assert_eq!(m.migrate(0, 50), Some(status::OK));
        assert_eq!(m.local(), Vec::from_iter(30..50));
        assert_eq!(m.passes.borrow().iter().map(|pass| pass.copied).sum::<u64>(), 50);
    }

    /// The table of the ranges is not in the order of their addresses, the passes are.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_goes_through_the_ranges_by_address() {
        let mut m = Migrates::up(&[20, 20], 1000, 1000);
        {
            let mut w = ManagedWrite::lock();
            let at = |block: u64| Migrates::BASE + block * PAGE_2M;
            close_range(&mut w, Migrates::OWNER, at(0), at(20));
            assert_eq!(
                map_range(&mut w, Migrates::OWNER, ptr::null_mut(), at(40), 20 * PAGE_2M, true),
                status::OK
            );
            let bases = ranges(&w).iter().map(|range| range.base);
            assert_eq!(bases.collect::<Vec<_>>(), [at(40), at(20)]);
            m.blocks = 60;
        }
        assert_eq!(m.migrate(20, 40), Some(status::OK));
        assert_eq!(m.local(), Vec::from_iter(20..60));
        // the pass that made the page directory found enough chunks in the pool
        assert_eq!(VRAM_LEFT.load(Ordering::Relaxed), 1000 - 40);
    }

    /// Without RM's lock a migrate moves what the pool has chunks and the tree has tables for. Then it wants the lock.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_without_rm_stops_where_it_needs_a_table_or_more_chunks() {
        let m = Migrates::up(&[300], 1000, 1000);
        m.fill_pool();
        let tables = || tree_at(&mut PtGuard::lock(), m.tree).expect("tree").pages.len();
        // no directory yet: made with the lock, so that it can be in video memory
        assert_eq!(tables(), 1);
        assert_eq!(m.migrate_without_rm(0, 1), None);
        assert_eq!((tables(), m.local()), (1, vec![]));
        assert_eq!(m.migrate(0, 1), Some(status::OK));
        let made = tables();
        // 128 chunks were in the pool
        assert_eq!(m.migrate_without_rm(0, 100), Some(status::OK));
        assert_eq!(m.local(), Vec::from_iter(0..100));
        let left = VRAM_LEFT.load(Ordering::Relaxed);
        assert_eq!(m.migrate_without_rm(0, 200), None);
        assert_eq!(m.local(), Vec::from_iter(0..128));
        assert_eq!((tables(), VRAM_LEFT.load(Ordering::Relaxed)), (made, left));
        assert_eq!(m.migrate(0, 200), Some(status::OK));
        assert_eq!(m.local(), Vec::from_iter(0..200));

        // the runtime worker runs an invalidate the tree owes, only with the lock
        let _worker = tests::TlbInvalidateGuard::completes();
        tree_at(&mut PtGuard::lock(), m.tree).expect("tree").tlb_rollback_pending = true;
        assert_eq!(m.migrate_without_rm(0, 1), None);
        assert_eq!(m.migrate(0, 1), Some(status::OK));
        assert_eq!(m.migrate_without_rm(0, 1), Some(status::OK));
    }

    /// Without RM's lock a migrate evicts, but it leaves no block in system memory: RM may have memory again.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_without_rm_evicts_but_does_not_fall_back() {
        let fallbacks = || S5_POOL_EMPTY_FALLBACKS.load(Ordering::Relaxed);
        {
            let m = Migrates::up(&[8, 5], 8, 1000);
            assert_eq!(m.migrate(0, 8), Some(status::OK));
            assert_eq!(m.migrate_without_rm(8, 5), Some(status::OK));
            assert_eq!(m.local(), Vec::from_iter(5..13));
        }
        {
            // RM was out of memory and has some again: nothing is evicted before it was asked
            let m = Migrates::up(&[8, 5], 1000, 8);
            assert_eq!(m.migrate(0, 9), Some(status::OK));
            assert_eq!(m.local(), Vec::from_iter(1..9));
            VRAM_LEFT.store(4, Ordering::Relaxed);
            assert_eq!(m.migrate_without_rm(9, 1), None);
            assert_eq!(m.migrate(9, 1), Some(status::OK));
            assert_eq!(m.local(), Vec::from_iter(1..10));
        }
        for (cap, vram) in [(0, 1000), (1000, 0)] {
            let m = Migrates::up(&[4], cap, vram);
            // also for blocks that are mapped from system memory already
            for _ in 0..2 {
                let before = fallbacks();
                assert_eq!(m.migrate_without_rm(0, 4), None);
                assert_eq!(fallbacks(), before);
                assert_eq!(m.migrate(0, 4), Some(status::OK));
                assert_eq!(fallbacks(), before + 4);
            }
            assert_eq!(m.local(), []);
        }
    }

    /// Beside a 64 KiB PTE to system memory: a 4 KiB table is made with RM's lock. So is the split of that PTE, whose
    /// invalidate needs the lock; without a split the neighbours of the pages that move would lose their PTE.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_without_rm_does_not_split_a_big_pte() {
        const PAGES_64K: u64 = 16 * PAGE_4K;
        let _worker = tests::TlbInvalidateGuard::completes();
        let m = Migrates::up(&[1], 0, 8);
        // half a window has no 2 MiB chunk
        close_range(
            &mut ManagedWrite::lock(),
            Migrates::OWNER,
            Migrates::BASE + PAGE_2M / 2,
            Migrates::BASE + PAGE_2M,
        );
        // the pages of the first 64 KiB mapped from video memory, and the window's (64 KiB table, 4 KiB table)
        let state = || {
            let mut g = PtGuard::lock();
            let tree = tree_at(&mut g, m.tree).expect("tree");
            let local: Vec<_> = (0..16)
                .filter(|&page| {
                    let pte = tree.read_4k(Migrates::BASE, page);
                    assert_ne!(pte & mmu_v2::PTE_VALID_TRUE, 0);
                    pte & (3 << 1) == mmu_v2::PTE_APERTURE_VIDEO_MEMORY
                })
                .collect();
            let (p0, i0) = tree.pde0_of(Migrates::BASE).unwrap();
            (local, tree.find_big_child(p0, i0).is_some(), tree.find_child(p0, i0).is_some())
        };
        assert_eq!(m.migrate_bytes(0, PAGES_64K, true), Some(status::OK));
        assert_eq!(state(), (vec![], true, false));

        vram_pool(&mut VramPoolGuard::lock())
            .pool
            .set_vram_cap_mb(8 * mm::VRAM_CHUNK_MB);
        m.fill_pool();
        assert_eq!(m.migrate_bytes(PAGES_64K, PAGE_4K, false), None);
        assert_eq!(state(), (vec![], true, false));
        rmapi_node::test_node_lock_busy(true);
        let first_pass = m.migrate_bytes(PAGE_4K, 4 * PAGE_4K, false);
        rmapi_node::test_node_lock_busy(false);
        assert_eq!((first_pass, state().0), (None, vec![]));
        assert_eq!(m.migrate_bytes(PAGE_4K, 4 * PAGE_4K, true), Some(status::OK));
        assert_eq!(state().0, [1, 2, 3, 4]);
    }

    /// While RM's lock is busy a 64 KiB PTE cannot be split. When a part of its pages is unmapped (munmap) or moves (a
    /// GPU fault), it goes as a whole: the GPU reaches no page that was freed or is elsewhere now, and the neighbours get
    /// a PTE again with their next fault.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_64k_pte_that_cannot_be_split_goes_as_a_whole() {
        let _worker = tests::TlbInvalidateGuard::completes();
        for busy in [false, true] {
            // half a window has no 2 MiB chunk: two PTEs of 64 KiB, to system memory
            let m = Migrates::up(&[1], 0, 8);
            let close = |pages: core::ops::Range<u64>| {
                let at = |page| Migrates::BASE + page * PAGE_4K;
                rmapi_node::test_node_lock_busy(busy);
                close_range(&mut ManagedWrite::lock(), Migrates::OWNER, at(pages.start), at(pages.end));
                rmapi_node::test_node_lock_busy(false);
            };
            close(256..512);
            assert_eq!(m.migrate_bytes(0, 32 * PAGE_4K, true), Some(status::OK));
            // the first 32 pages with a PTE; each PTE is to the memory that has the page
            let mapped = || {
                let resident = m.with_block(0, |_, s5| s5.residency.gpu_resident);
                let mut g = PtGuard::lock();
                let tree = tree_at(&mut g, m.tree).expect("tree");
                let mapped = |page: &usize| {
                    let pte = tree.read_4k(Migrates::BASE, *page);
                    let local = pte & (3 << 1) == mmu_v2::PTE_APERTURE_VIDEO_MEMORY;
                    let valid = pte & mmu_v2::PTE_VALID_TRUE != 0;
                    assert!(!valid || local == resident.test(*page), "page {page}: {pte:#x}");
                    valid
                };
                (0..32).filter(mapped).collect::<Vec<_>>()
            };
            let fault = |page: usize| {
                let mut pages = PageMask::empty();
                pages.set(page);
                rmapi_node::test_node_lock_busy(busy);
                let done = Migrates::gpu_faults(m.tree, 0, &pages, None);
                rmapi_node::test_node_lock_busy(false);
                assert_eq!(done, BlockServiced::AllMapped);
            };
            assert_eq!(mapped(), Vec::from_iter(0..32));

            close(1..2);
            let split = Vec::from_iter((0..32).filter(|page| *page != 1));
            assert_eq!(mapped(), if busy { Vec::from_iter(16..32) } else { split.clone() });
            fault(0);
            assert_eq!(mapped(), split);

            vram_pool(&mut VramPoolGuard::lock())
                .pool
                .set_vram_cap_mb(8 * mm::VRAM_CHUNK_MB);
            m.fill_pool();
            // a page that thrashes does not move with its neighbours
            m.with_block(0, |_, s5| s5.thrashing.thrashing_pages.set(21));
            fault(20);
            assert!(m.with_block(0, |_, s5| s5.residency.gpu_resident.test(20)));
            assert!(mapped().contains(&20));
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    impl Migrates {
        /// `blocks` blocks the CPU has touched, with their page directory and a full pool.
        fn touched(blocks: u64, cap: u32) -> Self {
            let m = Self::up(&[blocks], cap, 1000);
            for block in 0..blocks {
                m.cpu_fault(block);
            }
            unsafe {
                with_rmapi_lock(|| {
                    let mut g = PtGuard::lock();
                    tree_at(&mut g, m.tree).unwrap().pde0_alloc(Self::BASE).unwrap();
                });
            }
            m.fill_pool();
            m
        }

        /// With the first range.
        fn with_range<T>(f: impl FnOnce(&ManagedRead, &ManagedRange) -> T) -> T {
            let r = ManagedRead::lock();
            f(&r, ranges(&r).iter().find(|m| m.active && m.owner == Self::OWNER).unwrap())
        }

        fn to_cpu(&self, block: u64) {
            Self::to_cpu_bytes(block, PAGE_2M);
        }

        fn to_cpu_bytes(block: u64, length: u64) {
            let moved = Self::with_range(|_, range| migrate_to_cpu(range, Self::at(block), length, false));
            assert!(moved.is_ok());
        }

        /// `blocks` go to the GPU and back, one page before the others: their 4 KiB tables stay, with no PTE in them.
        fn leave_tables(&self, blocks: core::ops::Range<u64>) {
            assert_eq!(self.migrate(blocks.start, blocks.end - blocks.start), Some(status::OK));
            for block in blocks {
                self.cpu_fault(block);
                self.to_cpu(block);
                assert_eq!(self.slot(block), mm::SlotState::Table);
            }
            self.passes.borrow_mut().clear();
        }

        /// Takes chunks out of the pool until it has only `left`.
        fn leave_chunks(left: usize) {
            let mut g = VramPoolGuard::lock();
            let pool = &mut vram_pool(&mut g).pool;
            while pool.free_count() > left {
                let _unused = pool.pop_chunk();
            }
        }

        fn wait_until(done: impl Fn() -> bool) {
            for _ in 0..2000 {
                if done() {
                    return;
                }
                std::thread::sleep(core::time::Duration::from_millis(1));
            }
        }

        /// Until the newest push is `payload` and its thread has let go of `managed_sem`.
        fn wait_queued(payload: u64) {
            Self::wait_until(|| test_gpu::queued(Self::GPU) >= payload && managed_held() == 0);
        }

        /// A GPU fault on page 7 of `block` in `tree`, served for a batch or, without one, by itself.
        fn gpu_fault(tree: usize, block: u64, batch: Option<&mut FaultBatchState>) -> BlockServiced {
            let mut page = PageMask::empty();
            page.set(7);
            Self::gpu_faults(tree, block, &page, batch)
        }

        /// The pages of the 64 KiB pages `big` of a block.
        fn big_pages(big: &[usize]) -> PageMask {
            let mut pages = PageMask::empty();
            for first in big.iter().map(|page| page * 16) {
                pages.region_fill(BlockRegion::new(first, first + 16));
            }
            pages
        }

        /// A fault on the first page of the 64 KiB page `big` of `block`, reported by a copy engine.
        fn copy_engine_fault(&self, block: u64, big: u64) {
            let pdb = tree_at(&mut PtGuard::lock(), self.tree).unwrap().pdb();
            let served = service_fault(
                Self::GPU,
                pdb.address,
                pdb.aperture == uvm_push::Aperture::Vid,
                Self::at(block) + big * PAGE_64K,
                1,
                mm::ServiceOperation::NonReplayableFaults,
            );
            assert_eq!(served, nv_rs_core::uvm::r620_service::Serviced::Mapped);
        }

        fn copy_sizes(ops: &[Op]) -> Vec<u64> {
            let bytes = |op: &Op| match *op {
                Op::Copy { bytes, .. } => Some(u64::from(bytes)),
                _ => None,
            };
            ops.iter().filter_map(bytes).collect()
        }

        /// The bytes of each copy since the operations were last taken, and the pages of `block` in video memory. They all
        /// have a PTE, and no others.
        fn moved(&self, block: u64) -> (Vec<u64>, PageMask) {
            let bytes = Self::copy_sizes(&self.gpu.take_ops());
            let local = self.with_block(block, |_, s5| {
                assert_eq!(s5.residency.gpu_mapped_vid, s5.residency.gpu_resident);
                s5.residency.gpu_resident
            });
            let mut g = PtGuard::lock();
            let tree = tree_at(&mut g, self.tree).unwrap();
            let mapped = |page: usize| mm::translation(tree, Self::at(block), page).is_some();
            assert!((0..PAGES_PER_BLOCK).all(|page| mapped(page) == local.test(page)));
            (bytes, local)
        }

        fn gpu_faults(tree: usize, block: u64, pages: &PageMask, batch: Option<&mut FaultBatchState>) -> BlockServiced {
            let pdb = tree_at(&mut PtGuard::lock(), tree).unwrap().pdb();
            service_fault_block(
                Self::GPU,
                pdb.address,
                pdb.aperture == uvm_push::Aperture::Vid,
                Self::at(block),
                pages,
                1,
                mm::ServiceOperation::ReplayableFaults,
                batch,
            )
        }

        /// The invalidates of old 4 KiB tables that are on their way, in the whole system.
        fn flushes() -> u32 {
            DETACHED_FLUSHES_IN_FLIGHT.load(Ordering::SeqCst)
        }

        /// The invalidate of an old 4 KiB table, of any block, is on its way until the returned function is called.
        fn table_flush(&self) -> impl FnOnce() + use<> {
            let tree = self.tree;
            let epoch = tree_at(&mut PtGuard::lock(), tree).unwrap().begin_detached_downgrade_flush();
            move || tree_at(&mut PtGuard::lock(), tree).unwrap().end_detached_downgrade_flush(epoch, true)
        }

        /// Every page of `block` has a PTE in `tree`.
        fn mapped(tree: usize, block: u64) -> bool {
            Self::mapped_pages(tree, block, &FULL)
        }

        fn mapped_pages(tree: usize, block: u64, pages: &PageMask) -> bool {
            let mut g = PtGuard::lock();
            mm::window_mask_mapped(tree_at(&mut g, tree).unwrap(), Self::at(block), pages)
        }

        /// A second GPU VA space of the process, with the token 1.
        fn other_tree() -> usize {
            let other = push_tree(Self::OWNER, Self::GPU);
            let mut g = PtGuard::lock();
            let tree = tree_at(&mut g, other).unwrap();
            (tree.token, tree.root_phys) = (1, 0x2000);
            other
        }

        /// As [`Self::leave_tables`], and once more: the tables are detached, the slots empty.
        fn leave_detached_tables(&self, blocks: core::ops::Range<u64>) {
            self.leave_tables(blocks.clone());
            assert_eq!(self.migrate(blocks.start, blocks.end - blocks.start), Some(status::OK));
            for block in blocks {
                self.to_cpu(block);
                assert_eq!(self.slot(block), mm::SlotState::Empty);
            }
            self.passes.borrow_mut().clear();
        }

        /// The first copies of a migrate of the only range from `first` on: a full window.
        fn fill_window(&self, window: &mut FaultBatchState, first: u64) {
            let (full, at) = self.prefetch(window, first);
            assert!(matches!(full, Ok(Prefetched::WindowFull)));
            assert_eq!(at, Self::at(first + MIGRATE_WINDOW as u64));
        }

        /// One [`prefetch`] of the first range from block `first` on, and how far it came.
        fn prefetch(&self, window: &mut FaultBatchState, first: u64) -> (Result<Prefetched, NvStatus>, u64) {
            let (mut at, end) = (Self::at(first), Self::at(self.blocks));
            let (token, need) = (u64::from(Self::GPU), mm::Need::MigrateToGpu);
            let came = Self::with_range(|r, range| prefetch(r, range, token, &mut at, end, need, Some(window)));
            (came, at)
        }

        /// [`merge_ahead`] for the first range; the block before which the section ends.
        fn merge_ahead(&self, window: &mut FaultBatchState) -> Result<u64, NvStatus> {
            let mut stop = Self::at(self.blocks);
            let token = u64::from(Self::GPU);
            Self::with_range(|_, range| merge_ahead(range, token, Self::BASE, &mut stop, window))?;
            Ok((stop - Self::BASE) / PAGE_2M)
        }

        fn marks(&self, block: u64) -> PageMask {
            self.with_block(block, |_, s5| s5.residency.gpu_mapped_vid)
        }

        /// `blocks` in video memory without their first 64 KiB, which the CPU has. The other pages keep their PTEs.
        fn cpu_takes_a_page_of(&self, blocks: core::ops::Range<u64>) {
            assert_eq!(self.migrate(blocks.start, blocks.end - blocks.start), Some(status::OK));
            for block in blocks {
                self.cpu_fault(block);
                assert_eq!(self.slot(block), mm::SlotState::Table);
            }
            self.passes.borrow_mut().clear();
            self.gpu.take_ops();
        }

        fn windows(window: &FaultBatchState) -> Vec<u64> {
            let queued = &window.maps[..window.n_maps];
            queued.iter().map(|m| (m.window - Self::BASE) / PAGE_2M).collect()
        }

        /// The chunks the copies of `ops` write, in the order of the copies.
        fn copied_to(ops: &[Op]) -> Vec<u64> {
            let to = |op: &Op| match *op {
                Op::Copy { dst, bytes, pipelined, .. } => {
                    assert_eq!((u64::from(bytes), pipelined), (PAGE_2M, true));
                    Some(dst)
                }
                _ => None,
            };
            ops.iter().filter_map(to).collect()
        }

        fn chunk(&self, block: u64) -> Option<u64> {
            self.with_block(block, |_, s5| s5.residency.vram_chunk.map(|chunk| chunk.phys_base))
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    impl Migrates {
        /// `ranges` of blocks, all of them in video memory.
        fn on_the_gpu(ranges: &[u64]) -> Self {
            let m = Self::up(ranges, 1000, 1000);
            assert_eq!(m.migrate(0, m.blocks), Some(status::OK));
            assert_eq!(m.local(), Vec::from_iter(0..m.blocks));
            m
        }

        /// Blocks 12 to 19 and 20 to 31 in two ranges, the second one first in the table, all of them in video memory.
        fn on_the_gpu_out_of_order() -> Self {
            let mut m = Self::up(&[12, 8], 1000, 1000);
            {
                let mut w = ManagedWrite::lock();
                close_range(&mut w, Self::OWNER, Self::at(0), Self::at(12));
                let (base, bytes) = (Self::at(20), 12 * PAGE_2M);
                assert_eq!(map_range(&mut w, Self::OWNER, ptr::null_mut(), base, bytes, true), status::OK);
                assert_eq!(ranges(&w).as_slice()[0].base, base);
                m.blocks = 32;
            }
            assert_eq!(m.migrate(12, 20), Some(status::OK));
            m
        }

        /// One pass of a UVM_MIGRATE to the CPU over `(offset, length)`: the backend calls of `KernelFile::migrate` for
        /// the GPU VA spaces `tokens`. Returns the blocks it copied too.
        fn pass_back(
            backend: &mut KernelUvmBackend,
            (offset, length): (u64, u64),
            tokens: &[u32],
            locked: bool,
        ) -> (NvStatus, u64) {
            let owner = unsafe { ptr::replace(ptr::addr_of_mut!(CURRENT_UVM_FILE), Self::OWNER) };
            let copies = || S5_CPU_MIGRATIONS.load(Ordering::Relaxed);
            let (base, before) = (Self::BASE + offset, copies());
            let mut pass = || {
                let gpus = tokens.iter().map(|&t| backend.managed_unmap_gpu(u64::from(t), base, length).unwrap());
                match gpus.fold(status::OK, |first, st| if first == status::OK { st } else { first }) {
                    status::OK => backend.managed_populate_cpu(base, length).unwrap(),
                    st => st,
                }
            };
            let st = if locked { unsafe { with_rmapi_lock(pass) } } else { pass() };
            unsafe { *ptr::addr_of_mut!(CURRENT_UVM_FILE) = owner };
            (st, copies() - before)
        }

        /// One UVM_MIGRATE to the CPU in the passes `nv_rs_uvm_ioctl` makes. `before` runs before every pass.
        /// `flush`: a deferred TLB flush needs the RM API node's lock before every pass. Returns whether each pass had
        /// that lock, and the blocks it copied.
        fn migrate_back(
            &self,
            bytes: (u64, u64),
            tokens: &[u32],
            flush: bool,
            mut before: impl FnMut(usize),
        ) -> (NvStatus, Vec<(bool, u64)>) {
            let (mut passes, mut migrate, mut locked) = (Vec::new(), MigratePass::default(), flush);
            loop {
                before(passes.len());
                let mut backend = KernelUvmBackend {
                    migrate: Some(migrate),
                    ..KernelUvmBackend::default()
                };
                let (st, copied) = Self::pass_back(&mut backend, bytes, tokens, locked);
                passes.push((locked, copied));
                assert!(passes.len() < 1000, "the passes do not come to an end");
                migrate = backend.migrate.unwrap_or(migrate);
                match backend.next_pass {
                    0 => return (st, passes),
                    next => locked = flush || next == 1,
                }
            }
        }

        /// [`Self::migrate_back`] of whole blocks for the only GPU.
        fn blocks_back(
            &self,
            blocks: core::ops::Range<u64>,
            before: impl FnMut(usize),
        ) -> (NvStatus, Vec<(bool, u64)>) {
            let bytes = (blocks.start * PAGE_2M, (blocks.end - blocks.start) * PAGE_2M);
            self.migrate_back(bytes, &[Self::GPU], false, before)
        }

        /// The blocks that are on the CPU as a whole and keep no chunk.
        fn on_cpu(&self) -> Vec<u64> {
            let on_cpu = |block: &u64| {
                self.with_block(*block, |_, s5| {
                    let r = &s5.residency;
                    r.cpu_resident.is_full() && r.gpu_resident.is_empty() && r.vram_chunk.is_none()
                })
            };
            (0..self.blocks).filter(on_cpu).collect()
        }

        /// The chunks on their way back to RM.
        fn released() -> u32 {
            vram_pool(&mut VramPoolGuard::lock()).pending_len
        }
    }

    /// A call that leaves the rest to the worker makes one short pass. The passes of the worker, and the later ones of a
    /// call that found nothing to move, are as long as without it.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_call_that_hands_over_makes_a_short_pass() {
        let m = Migrates::touched(40, 1000);
        let left = status::MORE_PROCESSING_REQUIRED;
        // whether the call makes the pass; then its status, the block the next one begins at, and `mapped`
        let moves = [(true, left, 4), (false, left, 36), (false, status::OK, 40)];
        let resident = [(true, left, 4), (true, left, 36), (true, status::OK, 40)];
        for (passes, mapped) in [(&moves[..], true), (&resident[..], false)] {
            let mut backend = KernelUvmBackend {
                migrate: Some(MigratePass::default()),
                ..KernelUvmBackend::default()
            };
            for &(hand_over, st, next) in passes {
                backend.migrate.as_mut().unwrap().hand_over = hand_over;
                assert_eq!(m.pass(&mut backend, Migrates::BASE, 40 * PAGE_2M, false), st);
                let pass = backend.migrate.unwrap();
                assert_eq!((pass.at, pass.mapped), (Migrates::at(next), mapped));
            }
        }
        assert_eq!(m.local(), Vec::from_iter(0..40));
    }

    /// Eight blocks per pass and never with RM's lock, by address, whatever the order of the ranges. Every chunk goes
    /// back once. What is on the CPU already is not copied again.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_to_the_cpu_goes_in_short_passes_without_rm() {
        let m = Migrates::on_the_gpu_out_of_order();
        let seen = core::cell::RefCell::new(Vec::new());
        let back = m.blocks_back(12..32, |_| seen.borrow_mut().push(m.local()[0]));
        assert_eq!(back, (status::OK, vec![(false, 8), (false, 8), (false, 4)]));
        assert_eq!(seen.take(), [12, 20, 28]);
        assert_eq!((m.local(), Migrates::released()), (vec![], 20));
        assert_eq!(m.blocks_back(12..32, |_| ()), (status::OK, vec![(false, 0); 3]));
    }

    /// Another UVM call that waits gets its turn after the block at hand, also where the pass reaches into a second
    /// range. Blocks that are on the CPU already cut no pass short, and a call without passes always does everything.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_pass_to_the_cpu_ends_after_a_block_when_another_call_waits() {
        {
            let m = Migrates::on_the_gpu(&[20]);
            // a call that waits all the time, none, one that comes while the third block is copied, none
            let back = m.blocks_back(0..20, |pass| CALL_WAITS_AFTER.set([Some(0), None, Some(2), None][pass]));
            assert_eq!(back, (status::OK, vec![(false, 1), (false, 8), (false, 3), (false, 8)]));
            assert_eq!((m.on_cpu(), Migrates::released()), (Vec::from_iter(0..20), 20));
            CALL_WAITS_AFTER.set(Some(0));
            assert_eq!(m.blocks_back(0..20, |_| ()), (status::OK, vec![(false, 0); 3]));
            assert_eq!(m.migrate(0, 20), Some(status::OK));
            let mut backend = KernelUvmBackend::default();
            let whole = Migrates::pass_back(&mut backend, (0, 20 * PAGE_2M), &[], true);
            assert_eq!((whole, backend.next_pass), ((status::OK, 20), 0));
        }
        let m = Migrates::on_the_gpu_out_of_order();
        CALL_WAITS_AFTER.set(Some(0));
        assert_eq!(m.blocks_back(16..24, |_| ()), (status::OK, vec![(false, 1); 8]));
        assert_eq!(m.local(), Vec::from_iter((12..16).chain(24..32)));
    }

    /// A pass that leaves blocks takes the CPU's PTEs of the first of them while its last copies run, if the whole block
    /// moves. The CPU may have them back before the next pass.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_pass_to_the_gpu_unmaps_the_first_block_of_the_next_one() {
        for (pages, unmapped) in [(PAGE_2M / PAGE_4K, true), (1, false)] {
            let m = Migrates::touched(34, 1000);
            let mut backend = KernelUvmBackend {
                migrate: Some(MigratePass::default()),
                ..KernelUvmBackend::default()
            };
            let bytes = 32 * PAGE_2M + pages * PAGE_4K;
            let st = m.pass(&mut backend, Migrates::BASE, bytes, false);
            assert_eq!((st, m.local().len()), (status::MORE_PROCESSING_REQUIRED, 32));
            let on_cpu = |block| {
                m.with_block(block, |_, s5| (s5.residency.cpu_resident.is_full(), s5.residency.cpu_mapped.is_empty()))
            };
            assert_eq!((on_cpu(32), on_cpu(33)), ((true, unmapped), (true, false)));
            m.cpu_fault(32);
            assert_eq!(on_cpu(32), (true, false));
            assert_eq!(m.migrate(0, 34), Some(status::OK));
            assert_eq!(m.local().len(), 34);
        }
    }

    /// A UVM call that waits gets its turn when the pass has at least looked at eight blocks, and has no block left that
    /// lost its PTEs ahead. Another migrate gets it after 16. The first blocks that are there already do not count as
    /// copies, and neither does the pool or the order of the ranges matter.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_pass_to_the_gpu_ends_early_when_another_call_waits() {
        // how often the migrate asks until a call waits, whether another migrate waits, and what the passes copy
        for (after, other, copied) in [
            (None, false, vec![32, 8]),
            (Some(0), false, vec![8; 5]),
            (Some(3), false, vec![8 + 3, 8, 8, 8, 5]),
            (None, true, vec![16, 16, 8]),
            (Some(0), true, vec![8; 5]),
        ] {
            let m = Migrates::touched(40, 1000);
            CALL_WAITS_AFTER.set(after);
            MIGRATE_WAITS.set(other);
            assert_eq!(m.migrate(0, 40), Some(status::OK));
            CALL_WAITS_AFTER.set(None);
            let passes: Vec<_> = m.passes.take().iter().map(|pass| (pass.locked, pass.copied)).collect();
            assert_eq!(passes, Vec::from_iter(copied.into_iter().map(|n| (false, n))), "{after:?} {other}");
            assert_eq!(m.local(), Vec::from_iter(0..40));
            // all of them are there: with a call that waits a pass looks at eight
            CALL_WAITS_AFTER.set(after);
            assert_eq!(m.migrate(0, 40), Some(status::OK));
            (CALL_WAITS_AFTER.set(None), MIGRATE_WAITS.set(false));
            let looks = m.passes.take().len();
            assert_eq!(looks, if after == Some(0) { 5 } else if other { 3 } else { 2 }, "{after:?} {other}");
        }
        {
            // Blocks 6 to 9 lose their PTEs before the first copy. The next section begins behind them.
            let m = Migrates::touched(20, 1000);
            m.cpu_takes_a_page_of(6..10);
            CALL_WAITS_AFTER.set(Some(0));
            assert_eq!(m.migrate(0, 20), Some(status::OK));
            CALL_WAITS_AFTER.set(None);
            assert_eq!(m.local(), Vec::from_iter(0..20));
            let first = &m.passes.borrow()[0];
            assert!(first.copied >= 10, "{}", first.copied);
            assert!((6..10).all(|block| Migrates::mapped(m.tree, block)));
        }
        // Behind 16 blocks that are there already: 16 and 17 lose their PTEs ahead, 18 and 19 keep their tables because a
        // part of them is closed. The pass must not forget the first two when it looks at the others.
        let m = Migrates::touched(24, 1000);
        assert_eq!(m.migrate(0, 16), Some(status::OK));
        m.cpu_takes_a_page_of(16..20);
        for block in 18..20 {
            let half = Migrates::at(block) + PAGE_2M / 2;
            close_range(&mut ManagedWrite::lock(), Migrates::OWNER, half, Migrates::at(block + 1));
        }
        let mut backend = KernelUvmBackend { migrate: Some(MigratePass::default()), ..KernelUvmBackend::default() };
        CALL_WAITS_AFTER.set(Some(0));
        m.pass(&mut backend, Migrates::BASE, 24 * PAGE_2M, false);
        CALL_WAITS_AFTER.set(None);
        assert!((0..18).all(|block| Migrates::mapped(m.tree, block)));
    }

    /// The first and the last page of the range's blocks stay in video memory, and so do the two chunks.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_to_the_cpu_may_begin_and_end_inside_a_block() {
        let m = Migrates::on_the_gpu(&[20]);
        let bytes = (PAGE_4K, 18 * PAGE_2M - 2 * PAGE_4K);
        let back = m.migrate_back(bytes, &[Migrates::GPU], false, |_| ());
        assert_eq!(back, (status::OK, vec![(false, 8), (false, 8), (false, 2)]));
        assert_eq!((m.on_cpu(), m.local()), (Vec::from_iter(1..17), vec![18, 19]));
        for (block, page) in [(0, 0), (17, 511)] {
            m.with_block(block, |_, s5| {
                let mut only = PageMask::empty();
                only.set(page);
                assert_eq!((s5.residency.gpu_resident, s5.residency.gpu_mapped_vid), (only, only));
            });
        }
        assert_eq!(Migrates::released(), 16);
    }

    /// The CPU's PTEs are written in the same pass, and only when the ioctl holds `mmap_lock`.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_to_the_cpu_maps_pages_only_under_the_mmap_lock() {
        unsafe extern "C" {
            fn nv_rs_test_take_inserted_pages() -> u64;
        }
        for mmap_locked in [false, true] {
            let m = Migrates::on_the_gpu(&[10]);
            for range in ranges_mut(&mut ManagedWrite::lock()).iter_mut() {
                range.mapping = ptr::dangling_mut();
            }
            unsafe {
                *ptr::addr_of_mut!(CURRENT_MMAP_LOCKED) = mmap_locked;
                nv_rs_test_take_inserted_pages();
            }
            let mut inserted = Vec::new();
            let back = m.blocks_back(0..10, |_| inserted.push(unsafe { nv_rs_test_take_inserted_pages() }));
            inserted.push(unsafe { nv_rs_test_take_inserted_pages() });
            unsafe { *ptr::addr_of_mut!(CURRENT_MMAP_LOCKED) = false };
            assert_eq!(back, (status::OK, vec![(false, 8), (false, 2)]));
            let blocks = [0, 8, 2].map(|blocks| if mmap_locked { blocks * 512 } else { 0 });
            assert_eq!(inserted, blocks);
        }
    }

    /// Two threads fault on the same page of a block of which the CPU has other pages without a PTE, as after an eviction. The
    /// second one finds the page mapped and writes PTEs again, but none that the block has no mark for: the next migrate to
    /// the GPU would leave that one, and the CPU would go on with the old page.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_cpu_fault_writes_no_pte_without_a_mark() {
        unsafe extern "C" {
            fn nv_rs_test_take_inserted_pages() -> u64;
        }
        let m = Migrates::on_the_gpu(&[1]);
        let fault = |page: u64| {
            let rc = cpu_fault(Migrates::OWNER, ptr::dangling_mut(), Migrates::BASE + page * PAGE_4K, false);
            assert!(rc >= 0, "{rc}");
            unsafe { nv_rs_test_take_inserted_pages() }
        };
        let marks = || m.with_block(0, |_, s5| s5.residency.cpu_mapped.weight());
        let _ = (fault(0), fault(256));
        assert_eq!((marks(), m.with_block(0, |_, s5| s5.residency.cpu_resident.weight())), (32, 32));
        m.with_block(0, |_, s5| s5.residency.cpu_mapped.clear_all_in_place());
        assert_eq!([fault(0), fault(0)], [16, 16]);
        assert_eq!(marks(), 16);
    }

    /// A deferred TLB flush may ask for RM's lock before every pass. Such a pass moves one block, so the passes end.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_to_the_cpu_ends_when_every_pass_has_the_lock() {
        let m = Migrates::on_the_gpu(&[4]);
        let back = m.migrate_back((0, 4 * PAGE_2M), &[Migrates::GPU], true, |_| ());
        assert_eq!((back, m.on_cpu()), ((status::OK, vec![(true, 1); 4]), vec![0, 1, 2, 3]));
    }

    /// Where a GPU needs RM's lock, or `uvm_managed` is below 3 (also without a GPU), one pass with that lock does what
    /// a call without passes does. One without it before that changes nothing, also when the GPU that needs the lock
    /// comes second.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_to_the_cpu_is_one_pass_with_rm_where_it_is_needed() {
        const OTHER: u32 = 0x00e5;
        const BYTES: (u64, u64) = (0, 12 * PAGE_2M);
        let _worker = tests::TlbInvalidateGuard::completes();
        // no push can invalidate the other GPU's TLB, so with that one no block leaves video memory
        for (gpus, managed, blocks, expected) in [
            (&[Migrates::GPU, OTHER][..], 4, 12, (status::INVALID_STATE, 0)),
            (&[OTHER, Migrates::GPU], 4, 12, (status::INVALID_STATE, 0)),
            (&[Migrates::GPU, OTHER], 4, 0, (status::OK, 0)),
            (&[Migrates::GPU], 2, 12, (status::OK, 12)),
            (&[], 2, 0, (status::OK, 0)),
        ] {
            // no passes, or whether the first one has the lock: with `uvm_managed` below 3 the ioctl begins with it
            for first in [None, Some(true), Some(false)] {
                if gpus.is_empty() && first == Some(false) {
                    continue;
                }
                let m = Migrates::touched(12, 1000);
                assert_eq!(m.migrate(0, blocks), Some(status::OK));
                let other = (gpus.len() > 1).then(|| push_tree(Migrates::OWNER, OTHER));
                assert!(set_mode(managed, 1));
                if let Some(locked) = first {
                    let back = m.migrate_back(BYTES, gpus, locked, |_| assert_eq!(m.local().len() as u64, blocks));
                    let passes = [(false, 0), (true, expected.1)];
                    assert_eq!(back, (expected.0, passes[usize::from(locked)..].to_vec()));
                } else {
                    let mut backend = KernelUvmBackend::default();
                    assert_eq!(Migrates::pass_back(&mut backend, BYTES, gpus, true), expected);
                }
                other.map(destroy_tree);
            }
        }
    }

    /// An error ends the call at once: without memory for a block, and when the channel fails under a copy. Blocks that
    /// are done stay on the CPU. A channel that is gone before a pass is a GPU that needs RM's lock.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn an_error_ends_a_migrate_to_the_cpu() {
        {
            // the CPU and the GPU have touched the first 18 blocks only
            let m = Migrates::up(&[20], 1000, 1000);
            assert_eq!(m.migrate(0, 18), Some(status::OK));
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            let back = m.blocks_back(0..20, |_| ());
            assert_eq!(back, (status::NO_MEMORY, vec![(false, 8), (false, 8), (false, 2)]));
            assert_eq!(m.local(), []);
        }
        {
            let m = Migrates::on_the_gpu(&[20]);
            let (limit, tenth) = (m.gpu.limit(), test_gpu::queued(Migrates::GPU) + 10);
            limit.store(tenth, Ordering::SeqCst);
            std::thread::scope(|s| {
                s.spawn(|| {
                    while test_gpu::queued(Migrates::GPU) <= tenth {
                        std::thread::yield_now();
                    }
                    test_gpu::lose(Migrates::GPU);
                });
                let back = m.blocks_back(0..20, |_| ());
                assert_eq!(back, (status::INVALID_STATE, vec![(false, 8), (false, 2)]));
            });
            assert_eq!(m.on_cpu(), Vec::from_iter(0..10));
        }
        {
            let _worker = tests::TlbInvalidateGuard::completes();
            let m = Migrates::on_the_gpu(&[20]);
            let back = m.blocks_back(0..20, |pass| {
                if pass == 1 {
                    test_gpu::lose(Migrates::GPU);
                }
            });
            assert_eq!(back, (status::INVALID_STATE, vec![(false, 8), (false, 0), (true, 0)]));
        }
    }

    /// Between two passes a GPU fault or a migrate to the GPU may take blocks back, and a VMA may go.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn others_may_run_between_two_passes_to_the_cpu() {
        let m = Migrates::on_the_gpu(&[20]);
        let back = m.blocks_back(0..20, |pass| {
            if pass == 1 {
                assert_eq!(Migrates::gpu_fault(m.tree, 2, None), BlockServiced::AllMapped);
                assert_eq!(m.migrate(6, 4), Some(status::OK));
                let mut w = ManagedWrite::lock();
                close_range(&mut w, Migrates::OWNER, Migrates::at(12), Migrates::at(14));
            }
        });
        assert_eq!(back, (status::OK, vec![(false, 8), (false, 6), (false, 4)]));
        assert_eq!(m.local(), [6, 7]);
        for block in [0, 8, 11, 14, 19] {
            assert!(m.with_block(block, |_, s5| s5.residency.cpu_resident.is_full()), "{block}");
        }
    }

    /// A block with 64 KiB chunks and single pages: there is no memory for the 4 KiB table when the 64 KiB PTEs are written
    /// already. Each page with a PTE has its mark, or the PTE would stay when the page moves to video memory.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_mapping_of_system_memory_that_fails_halfway_leaves_no_pte_without_a_mark() {
        let m = Migrates::up(&[1], 1000, 1000);
        let last = Migrates::at(1) - PAGE_4K;
        close_range(&mut ManagedWrite::lock(), Migrates::OWNER, last, Migrates::at(1));
        m.cpu_fault(0);
        m.with_block(0, |b, s5| {
            assert_eq!(b.chunk_64k_mask(), u32::MAX >> 1);
            s5.policy.preferred_location = Some(ProcessorId::Cpu);
        });
        unsafe {
            with_rmapi_lock(|| {
                tree_at(&mut PtGuard::lock(), m.tree).unwrap().pde0_alloc(Migrates::BASE).unwrap();
            });
        }
        {
            let _the_64k_table_only = tests::PtAllocOomGuard::after(1);
            assert_ne!(Migrates::gpu_fault(m.tree, 0, None), BlockServiced::AllMapped);
        }
        let marks = m.with_block(0, |_, s5| s5.residency.gpu_mapped_sys);
        let mut g = PtGuard::lock();
        let tree = tree_at(&mut g, m.tree).unwrap();
        let mapped = |page: usize| mm::translation(tree, Migrates::at(0), page).is_some();
        assert!(mapped(16) && !mapped(510), "64 KiB PTEs and no table for the others");
        assert!((0..PAGES_PER_BLOCK).all(|page| !mapped(page) || marks.test(page)));
    }

    /// A channel did not confirm its stop, so its GPU VA space was kept and may still be walked. A page that leaves video
    /// memory takes its PTE there too, with an invalidate before the copy as in any other tree.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_kept_tree_is_invalidated_before_its_pages_move() {
        for hold in [TreeHold::Normal, TreeHold::Kept] {
            let m = Migrates::on_the_gpu(&[1]);
            tree_at(&mut PtGuard::lock(), m.tree).unwrap().hold = hold;
            m.gpu.take_ops();
            m.cpu_fault(0);
            let ops = m.gpu.take_ops();
            let copy = ops.iter().position(|op| matches!(op, Op::Copy { .. })).expect("a copy");
            assert!(ops[..copy].contains(&Op::Invalidate), "{hold:?}: {ops:?}");
            tree_at(&mut PtGuard::lock(), m.tree).unwrap().hold = TreeHold::Normal;
        }
    }

    /// A slot that had a 4 KiB table takes no 2 MiB PTE while the invalidate of such a table, here of another block, is
    /// not confirmed. A GPU fault gets 4 KiB PTEs then, whether its block is in system memory, was just copied by a
    /// migrate or stays in system memory. Refused, it would end the program's channel.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_gpu_fault_is_served_while_the_table_of_another_block_is_flushed() {
        for state in ["on the CPU", "copied", "no video memory", "preferred on the CPU"] {
            let m = Migrates::touched(2, 1000);
            m.leave_detached_tables(0..2);
            let flushed = m.table_flush();
            match state {
                "copied" => {
                    assert_eq!(m.migrate_without_rm(0, 1), None);
                    assert!(m.with_block(0, |_, s5| s5.residency.gpu_resident.is_full()));
                }
                "no video memory" => {
                    vram_pool(&mut VramPoolGuard::lock()).pool.set_vram_cap_mb(0);
                    Migrates::leave_chunks(0);
                }
                "preferred on the CPU" => m.with_block(0, |_, s5| {
                    s5.policy.preferred_location = Some(ProcessorId::Cpu);
                }),
                _ => {}
            }
            assert_eq!(m.slot(0), mm::SlotState::Empty, "{state}");
            assert_eq!(Migrates::gpu_faults(m.tree, 0, &FULL, None), BlockServiced::AllMapped, "{state}");
            assert_eq!(m.slot(0), mm::SlotState::Table, "{state}");
            assert!(Migrates::mapped(m.tree, 0), "{state}");
            flushed();
        }
    }

    /// The pass with RM's lock is the last try of a migrate: it writes 4 KiB PTEs there too and does not fail for want
    /// of memory. The next migrate makes them one 2 MiB PTE.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_does_not_fail_while_the_table_of_another_block_is_flushed() {
        for cap in [1000, 0] {
            let m = Migrates::touched(2, 1000);
            m.leave_detached_tables(0..2);
            if cap == 0 {
                vram_pool(&mut VramPoolGuard::lock()).pool.set_vram_cap_mb(0);
                Migrates::leave_chunks(0);
            }
            let flushed = m.table_flush();
            assert_eq!(m.migrate(0, 2), Some(status::OK));
            assert_eq!([0, 1].map(|block| m.slot(block)), [mm::SlotState::Table; 2]);
            assert!([0, 1].iter().all(|&block| Migrates::mapped(m.tree, block)));
            flushed();
            assert_eq!(m.migrate(0, 2), Some(status::OK));
            assert_eq!(m.local(), if cap == 0 { vec![] } else { vec![0, 1] });
        }
    }

    /// Eight copies are queued before the first is waited for, in the order of the blocks, and never more. No block is
    /// mapped before its copy is done, and one invalidate follows the last PTE.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_keeps_eight_copies_queued() {
        let m = Migrates::touched(16, 1000);
        let (limit, tree, before) = (m.gpu.limit(), m.tree, test_gpu::queued(Migrates::GPU));
        limit.store(before, Ordering::SeqCst);
        std::thread::scope(|s| {
            s.spawn(|| {
                let mapped = || {
                    let mut g = PtGuard::lock();
                    let tree = tree_at(&mut g, tree).unwrap();
                    (0..16).filter(|&block| tree.slot(Migrates::at(block)) != mm::SlotState::Empty).count()
                };
                let mut seen = Vec::new();
                for done in [0, 1, 5] {
                    limit.store(before + done, Ordering::SeqCst);
                    Migrates::wait_queued(before + done + 8);
                    std::thread::sleep(core::time::Duration::from_millis(20));
                    let queued = test_gpu::queued(Migrates::GPU) - before - done;
                    // the wait for a copy keeps no writer of the range table out
                    seen.push((queued, mapped() as u64 - done, managed_held()));
                }
                limit.store(u64::MAX, Ordering::SeqCst);
                assert_eq!(seen, [(8, 0, 0); 3]);
            });
            assert_eq!(m.migrate_without_rm(0, 16), Some(status::OK));
        });
        assert_eq!(m.local(), Vec::from_iter(0..16));
        let passes = m.passes.borrow();
        let [pass] = &passes[..] else {
            panic!("{} passes", passes.len());
        };
        let chunks: Vec<_> = (0..16).map(|block| m.chunk(block).unwrap()).collect();
        assert_eq!(Migrates::copied_to(&pass.ops), chunks);
        assert_eq!(pass.invalidates(), 1);
    }

    /// The oldest entries are finished, the newest stay as they are.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn finishing_a_part_of_a_window_keeps_the_newest_copies() {
        let m = Migrates::touched(20, 1000);
        let mut memory = migrate_window().unwrap();
        let window = memory.get();
        m.gpu.take_ops();
        m.fill_window(window, 0);
        assert_eq!(Migrates::windows(window), Vec::from_iter(0..8));
        for (keep, left) in [(9, 0..8), (8, 0..8), (7, 1..8), (3, 5..8), (2, 6..8), (0, 8..8)] {
            assert_eq!(finish_fault_batch_maps(Migrates::GPU, window, keep), Ok(()));
            assert_eq!(m.local(), Vec::from_iter(0..left.start));
            for map in &window.maps[..window.n_maps] {
                let block = (map.window - Migrates::BASE) / PAGE_2M;
                m.with_block(block, |_, s5| {
                    let chunk = s5.residency.vram_chunk.unwrap();
                    assert_eq!((map.vram_phys, map.slab_id), (chunk.phys_base, chunk.slab_id));
                    let ticket = (s5.last_ce_build, s5.residency.last_ce_payload);
                    assert_eq!((map.ce_build, map.ce_payload), ticket);
                });
            }
            assert_eq!(Migrates::windows(window), Vec::from_iter(left));
        }
        // the invalidate is left to the caller
        assert_eq!((window.n_inval_pdbs, m.gpu.take_ops().len()), (1, 2 * 8));
    }

    /// However a migrate ends, it finishes its window and invalidates once: at its end, after 32 blocks, where the pool
    /// is empty, where a page directory is missing, on an error and with RM's lock for the whole call.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn every_end_of_a_migrate_finishes_the_window() {
        // (lock, copied, invalidates) of each pass
        let passes = |m: &Migrates| -> Vec<(bool, u64, usize)> {
            let passes = m.passes.borrow();
            passes.iter().map(|pass| (pass.locked, pass.copied, pass.invalidates())).collect()
        };
        {
            let m = Migrates::touched(36, 1000);
            assert_eq!(m.migrate(0, 36), Some(status::OK));
            assert_eq!(m.local(), Vec::from_iter(0..36));
            assert_eq!(passes(&m), [(false, 32, 1), (false, 4, 1)]);
        }
        {
            let m = Migrates::touched(140, 1000);
            assert_eq!(m.migrate(0, 118), Some(status::OK));
            m.passes.borrow_mut().clear();
            assert_eq!(m.migrate_without_rm(118, 15), None);
            // 128 chunks were in the pool
            assert_eq!((m.local().len(), passes(&m)), (128, vec![(false, 10, 1)]));
        }
        {
            let m = Migrates::touched(270, 1000);
            m.leave_tables(255..256);
            assert_eq!(m.migrate(250, 10), Some(status::OK));
            assert_eq!(m.local(), Vec::from_iter(250..260));
            // the merge of the block with an old 4 KiB table has an invalidate of its own; the block without a
            // directory is copied by the first pass and mapped by the second
            assert_eq!(passes(&m), [(false, 7, 1 + 1), (true, 0, 1), (false, 3, 1)]);
        }
        {
            // no memory for the fourth block
            let m = Migrates::up(&[5], 1000, 1000);
            for block in 0..3 {
                m.cpu_fault(block);
            }
            assert_eq!(m.migrate(0, 1), Some(status::OK));
            m.fill_pool();
            m.passes.borrow_mut().clear();
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            assert_eq!(m.migrate(0, 5), Some(status::NO_MEMORY));
            // with RM's lock an error always has an invalidate
            assert_eq!((m.local(), passes(&m)), (vec![0, 1, 2], vec![(false, 2, 1), (true, 0, 1)]));
        }
        for left in [1000, 128 + 6] {
            // UVM_MIGRATE_RANGE_GROUP: no passes, and here it fills the pool while copies are queued
            let m = Migrates::touched(140, 1000);
            VRAM_LEFT.store(left - 128, Ordering::Relaxed);
            let st = m.pass(&mut KernelUvmBackend::default(), Migrates::BASE, 140 * PAGE_2M, true);
            // the revoke of an evicted block has an invalidate of its own
            let evicted = 140_u64.saturating_sub(left);
            assert_eq!((st, passes(&m)), (status::OK, vec![(true, 140, 1 + evicted as usize)]));
            assert_eq!(m.local(), Vec::from_iter(evicted..140));
        }
    }

    /// Blocks whose old 4 KiB tables are detached get no PTE while another thread's invalidate of such a table is not
    /// confirmed. The migrate begins again at the first of them, although blocks behind it are done, and comes to its
    /// end also when that happens in every pass without RM's lock.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_block_of_the_window_without_a_pte_is_where_the_next_pass_begins() {
        // the first of them is met in the middle of the migrate, or when it finishes the rest of its window
        for (blocks, first_pass) in [(20, 11), (7, 7)] {
            let m = Migrates::touched(blocks, 1000);
            m.leave_detached_tables(3..6);
            let mut backend = KernelUvmBackend {
                migrate: Some(MigratePass::default()),
                ..KernelUvmBackend::default()
            };
            let mut mapped = Vec::new();
            for next in 3..6 {
                let flushed = m.table_flush();
                let st = m.pass(&mut backend, Migrates::BASE, blocks * PAGE_2M, false);
                flushed();
                assert_eq!((st, backend.next_pass), (status::NO_MEMORY, 1));
                assert_eq!(backend.migrate.unwrap().at, Migrates::at(next));
                assert_eq!(m.local(), Vec::from_iter((0..first_pass).filter(|block| !(next..6).contains(block))));

                let st = m.pass(&mut backend, Migrates::BASE, blocks * PAGE_2M, true);
                assert_eq!((st, backend.next_pass), (status::MORE_PROCESSING_REQUIRED, 2));
                mapped = m.local();
                assert!(mapped.contains(&next));
            }
            assert_eq!(mapped, Vec::from_iter(0..first_pass));
            assert_eq!(m.pass(&mut backend, Migrates::BASE, blocks * PAGE_2M, false), status::OK);
            assert_eq!(m.local(), Vec::from_iter(0..blocks));
            assert_eq!(m.passes.borrow().iter().map(|pass| pass.copied).sum::<u64>(), blocks);
            assert_eq!(m.copied_with_rm(), 0);
        }
    }

    /// A block that still has 4 KiB PTEs to video memory gets its 2 MiB PTE before the migrate goes on: at the end of
    /// the window it would look as if a fault had been served meanwhile.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_block_with_old_ptes_to_video_memory_is_mapped_again() {
        let m = Migrates::touched(4, 1000);
        assert_eq!(m.migrate(0, 4), Some(status::OK));
        let fault = || {
            m.cpu_fault(2);
            assert_eq!(m.local(), [0, 1, 3]);
            assert!(m.with_block(2, |_, s5| !s5.residency.gpu_mapped_vid.is_empty()));
        };
        fault();
        assert_eq!(m.migrate_without_rm(0, 4), Some(status::OK));
        assert_eq!(m.local(), [0, 1, 2, 3]);

        // the PTEs are in another tree of the same process, and this one has nothing at all
        fault();
        let other = Migrates::other_tree();
        let mut backend = KernelUvmBackend::default();
        let migrate = || backend.managed_prefetch_gpu(1, Migrates::BASE, 4 * PAGE_2M);
        assert_eq!(unsafe { with_rmapi_lock(migrate) }.unwrap(), status::OK);
        for block in 0..4 {
            let slot = tree_at(&mut PtGuard::lock(), other).unwrap().slot(Migrates::at(block));
            assert!(matches!(slot, mm::SlotState::Pte2M(_)), "{block}");
        }
        destroy_tree(other);
    }

    /// Blocks that a CPU fault, an eviction or a GPU fault takes out of the window: the finish leaves them alone.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_block_taken_back_before_the_finish_is_left_alone() {
        let m = Migrates::touched(8, 1000);
        let mut memory = migrate_window().unwrap();
        let window = memory.get();
        m.gpu.take_ops();
        m.fill_window(window, 0);
        m.cpu_fault(2);
        // the oldest block is the first to go
        vram_pool(&mut VramPoolGuard::lock()).pool.set_vram_cap_mb(0);
        Migrates::leave_chunks(0);
        let evicted = {
            let r = ManagedRead::lock();
            try_evict_for_gpu(&r, Migrates::GPU, Migrates::OWNER, u64::MAX)
        };
        let EvictAttempt::Reclaimed(chunk) = evicted else {
            panic!("nothing evicted");
        };
        assert_eq!(m.chunk(0), None);
        assert_eq!(Migrates::gpu_fault(m.tree, 4, None), BlockServiced::AllMapped);
        let state = |block: u64| m.with_block(block, |_, s5| (s5.residency.gpu_resident, s5.residency.gpu_mapped_vid));
        let before = [0, 2, 4].map(|block| (m.slot(block), state(block)));

        assert_eq!(finish_fault_batch_maps(Migrates::GPU, window, 0), Ok(()));
        assert_eq!([0, 2, 4].map(|block| (m.slot(block), state(block))), before);
        assert_eq!(m.local(), [1, 3, 4, 5, 6, 7]);
        // 0: gone. 2: a part is with the CPU, nothing is mapped. 4: the fault service mapped it.
        assert_eq!((before[0].0, before[0].1.0.is_empty()), (mm::SlotState::Empty, true));
        assert_eq!((before[1].0, before[1].1.0.test(0), before[1].1.0.is_empty()), (mm::SlotState::Empty, false, false));
        assert!(before[2].1.0.is_full() && before[2].1.1.is_full());

        // both copies back read the chunk after the copy into it, and not beside it
        let ops = m.gpu.take_ops();
        let into = Migrates::copied_to(&ops[..16]);
        for from in [into[2], chunk.phys_base] {
            let back = ops.iter().position(|op| matches!(op, Op::Copy { src, .. } if *src == from)).unwrap();
            assert!(back >= 16 && into.contains(&from));
            assert!(matches!(ops[back], Op::Copy { pipelined: false, .. }));
        }
        assert_eq!(chunk.phys_base, into[0]);
        release_or_quarantine_vram_chunk(chunk, FlushOutcome::Done);
    }

    /// A GPU fault on a queued block waits for its copy and maps what it needs. That may be one page, or in another tree
    /// of the process. The migrate still leaves every block of its window with a 2 MiB PTE in its own tree.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_block_with_a_gpu_fault_before_the_finish_is_mapped_whole() {
        let m = Migrates::touched(8, 1000);
        m.leave_detached_tables(5..6);
        let other = Migrates::other_tree();
        let mut memory = migrate_window().unwrap();
        let window = memory.get();
        m.fill_window(window, 0);
        m.with_block(3, |_, s5| s5.policy.preferred_location = Some(ProcessorId::Cpu));
        assert_eq!(Migrates::gpu_fault(m.tree, 3, None), BlockServiced::AllMapped);
        assert_eq!(Migrates::gpu_fault(other, 7, None), BlockServiced::AllMapped);
        let flushed = m.table_flush();
        assert_eq!(Migrates::gpu_fault(m.tree, 5, None), BlockServiced::AllMapped);
        flushed();
        assert!(!Migrates::mapped(m.tree, 3) && !Migrates::mapped(m.tree, 7) && Migrates::mapped(m.tree, 5));
        assert_eq!([3, 5, 7].map(|block| m.slot(block)), {
            [mm::SlotState::Table, mm::SlotState::Table, mm::SlotState::Empty]
        });

        assert_eq!(finish_fault_batch_maps(Migrates::GPU, window, 0), Ok(()));
        assert_eq!(m.local(), Vec::from_iter(0..8));
        assert!(Migrates::mapped(other, 7) && !Migrates::mapped(other, 3));

        // the fault service leaves such a block to the next fault
        m.to_cpu(6);
        window.reset();
        assert_eq!(Migrates::gpu_faults(m.tree, 6, &FULL, Some(&mut *window)), BlockServiced::AllMapped);
        assert_eq!(Migrates::gpu_fault(other, 6, None), BlockServiced::AllMapped);
        assert_eq!((window.n_maps, finish_fault_batch_maps(Migrates::GPU, window, 0)), (1, Ok(())));
        assert_eq!((m.slot(6), Migrates::mapped(other, 6)), (mm::SlotState::Empty, true));
        destroy_tree(other);
    }

    /// As above, but the block cannot get its 2 MiB PTE yet: the next pass begins there, also where this one stopped
    /// for a chunk.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_block_with_a_gpu_fault_may_be_left_to_the_next_pass() {
        let m = Migrates::touched(8, 1000);
        m.leave_detached_tables(3..4);
        let mut memory = migrate_window().unwrap();
        let window = memory.get();
        m.fill_window(window, 0);
        let flushed = m.table_flush();
        assert_eq!(Migrates::gpu_fault(m.tree, 3, None), BlockServiced::AllMapped);
        let failed = BatchMapErr {
            window: Migrates::at(3),
            errno: ENOMEM,
        };
        assert_eq!(finish_fault_batch_maps(Migrates::GPU, window, 0), Err(failed));
        flushed();
        assert_eq!(m.migrate_without_rm(0, 8), Some(status::OK));
        assert_eq!(m.local(), Vec::from_iter(0..8));

        for block in 0..8 {
            m.to_cpu(block);
        }
        Migrates::leave_chunks(5);
        let mut backend = KernelUvmBackend {
            migrate: Some(MigratePass::default()),
            ..KernelUvmBackend::default()
        };
        let mut pass = |locked| m.pass(&mut backend, Migrates::BASE, 8 * PAGE_2M, locked);
        let flushed = m.table_flush();
        assert_eq!((pass(false), m.local()), (status::NO_MEMORY, vec![0, 1, 2, 4]));
        flushed();
        assert_eq!((pass(true), m.local()), (status::MORE_PROCESSING_REQUIRED, vec![0, 1, 2, 3, 4]));
    }

    /// The PTEs of a window are invalidated at the end of the call. Until then a GPU fault on a block that has its PTE
    /// brings an invalidate, or its replay would find the same old TLB entry. After it there is none.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_gpu_fault_on_a_mapped_block_does_not_wait_for_the_end_of_the_migrate() {
        let m = Migrates::touched(12, 1000);
        let (limit, tree, before) = (m.gpu.limit(), m.tree, test_gpu::queued(Migrates::GPU));
        limit.store(before + 2, Ordering::SeqCst);
        let invalidates = |block: u64| {
            let mut memory = migrate_window().unwrap();
            let batch = memory.get();
            assert_eq!(Migrates::gpu_fault(tree, block, Some(&mut *batch)), BlockServiced::AllMapped);
            assert_eq!(batch.n_maps, 0);
            batch.n_inval_pdbs
        };
        std::thread::scope(|s| {
            s.spawn(|| {
                Migrates::wait_queued(before + 2 + 8);
                let seen = (Migrates::mapped(tree, 1), invalidates(1));
                limit.store(u64::MAX, Ordering::SeqCst);
                assert_eq!(seen, (true, 1));
            });
            assert_eq!(m.migrate_without_rm(0, 12), Some(status::OK));
        });
        assert_eq!((m.local(), invalidates(1)), (Vec::from_iter(0..12), 0));

        // a fault served by itself pushes the invalidate before it is reported as served
        for held in [true, false] {
            tree_at(&mut PtGuard::lock(), tree).unwrap().migrate_inval_held = held;
            m.gpu.take_ops();
            assert_eq!(Migrates::gpu_fault(tree, 1, None), BlockServiced::AllMapped);
            assert_eq!(m.gpu.take_ops().contains(&Op::Invalidate), held);
        }
    }

    /// The channel fails when all copies are done and mapped but the invalidate is not. The migrate does not report the
    /// blocks as done, or its semaphore would be written, and the tree remembers what it owes.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_that_loses_its_invalidate_is_not_done() {
        // the end of the migrate, the end of a pass, and UVM_MIGRATE_RANGE_GROUP
        for (blocks, copies, passes) in [(3, 3, true), (36, 32, true), (3, 3, false)] {
            let m = Migrates::touched(blocks, 1000);
            let before = test_gpu::queued(Migrates::GPU);
            m.gpu.limit().store(before + copies, Ordering::SeqCst);
            let mut backend = KernelUvmBackend {
                migrate: passes.then(MigratePass::default),
                ..KernelUvmBackend::default()
            };
            let st = std::thread::scope(|s| {
                s.spawn(|| {
                    Migrates::wait_queued(before + copies + 1);
                    test_gpu::lose(Migrates::GPU);
                });
                m.pass(&mut backend, Migrates::BASE, blocks * PAGE_2M, !passes)
            });
            assert_eq!((st, backend.next_pass), (nv_rs_core::rmapi::status::TIMEOUT, i32::from(passes)));
            assert_eq!(m.local(), Vec::from_iter(0..copies));
            assert!(tree_at(&mut PtGuard::lock(), m.tree).unwrap().tlb_rollback_pending);
        }
    }

    /// A block with an old 4 KiB table is not queued, but the invalidate of its PTE comes at the end of the call too. The
    /// block waits for the GPU once, and an invalidate that is lost is still owed.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_block_that_goes_alone_is_invalidated_at_the_end_of_the_migrate() {
        let m = Migrates::touched(4, 1000);
        m.leave_tables(1..2);
        let before = test_gpu::queued(Migrates::GPU);
        assert_eq!(m.migrate_without_rm(0, 4), Some(status::OK));
        assert_eq!(m.local(), [0, 1, 2, 3]);
        // four copies, the merge, the end
        assert_eq!(test_gpu::queued(Migrates::GPU) - before, 4 + 1 + 1);
        assert_eq!(m.passes.borrow()[0].invalidates(), 2);

        m.leave_tables(1..2);
        let before = test_gpu::queued(Migrates::GPU);
        m.gpu.limit().store(before + 2, Ordering::SeqCst);
        let mut backend = KernelUvmBackend::default();
        let st = std::thread::scope(|s| {
            s.spawn(|| {
                Migrates::wait_queued(before + 3);
                test_gpu::lose(Migrates::GPU);
            });
            m.pass(&mut backend, Migrates::at(1), PAGE_2M, true)
        });
        assert_eq!((st, m.local()), (nv_rs_core::rmapi::status::TIMEOUT, vec![0, 1, 2, 3]));
        assert!(tree_at(&mut PtGuard::lock(), m.tree).unwrap().tlb_rollback_pending);
    }

    /// The PTE of a 4 KiB page that never moves has its invalidate at the end too, and so has a window when the migrate
    /// fails behind it.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_invalidates_eager_pages_and_after_an_error() {
        let m = Migrates::touched(3, 1000);
        let mut page = 0u64;
        let mut cpu_pages = [ptr::addr_of_mut!(page).cast::<c_void>()];
        let eager = {
            let mut w = ManagedWrite::lock();
            let mut range = ManagedRange::empty();
            (range.active, range.owner) = (true, Migrates::OWNER);
            (range.base, range.pages) = (Migrates::at(3), 1);
            range.cpu_pages = cpu_pages.as_mut_ptr();
            ranges_mut(&mut w).push(range).unwrap()
        };
        let mut backend = KernelUvmBackend::default();
        let mut migrate = |from: u64, length: u64| {
            let st = m.pass(&mut backend, Migrates::at(from), length, true);
            (st, m.passes.borrow_mut().pop().unwrap().invalidates())
        };
        assert_eq!(migrate(3, PAGE_4K), (status::OK, 1));
        assert_eq!(m.slot(3), mm::SlotState::Table);
        assert_eq!(migrate(3, PAGE_4K), (status::OK, 0));
        // there is no page behind the eager one
        assert_eq!(migrate(0, 3 * PAGE_2M + 2 * PAGE_4K), (status::INVALID_ADDRESS, 1));
        assert_eq!(m.local(), [0, 1, 2]);
        ranges_mut(&mut ManagedWrite::lock()).as_mut_slice()[eager] = ManagedRange::empty();
    }

    /// With less video memory than a window every block is evicted while its entry is still queued.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_may_evict_blocks_of_its_own_window() {
        let m = Migrates::touched(20, 3);
        assert_eq!(m.migrate(0, 20), Some(status::OK));
        assert_eq!(m.local(), [17, 18, 19]);
        // what is in each chunk: every block comes back from the chunk it went to
        let mut chunks = std::collections::HashMap::new();
        let mut back = Vec::new();
        for op in m.passes.borrow().iter().flat_map(|pass| &pass.ops) {
            if let Op::Copy { dst, src, pipelined, .. } = *op {
                if pipelined {
                    assert_eq!(chunks.insert(dst, src), None, "a chunk still in use");
                } else {
                    assert_eq!(chunks.remove(&src), Some(dst));
                    back.push(dst);
                }
            }
        }
        assert_eq!((chunks.len(), back.len()), (3, 17));
        for block in 0..17 {
            let gone = m.with_block(block, |_, s5| {
                s5.residency.cpu_resident.is_full() && s5.residency.gpu_resident.is_empty()
            });
            assert!(gone && m.slot(block) == mm::SlotState::Empty, "{block}");
        }
    }

    /// A copy that did not finish: the migrate fails at its block, no PTE leads to any copy behind it, and none of their
    /// memory is freed. What was mapped before owes an invalidate that the channel can no longer do.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_copy_that_fails_ends_the_migrate_at_its_block() {
        for done in [0, 3] {
            let _worker = tests::TlbInvalidateGuard::completes();
            let m = Migrates::touched(14, 1000);
            let before = test_gpu::queued(Migrates::GPU);
            m.gpu.limit().store(before + done, Ordering::SeqCst);
            let mut backend = KernelUvmBackend {
                migrate: Some(MigratePass::default()),
                ..KernelUvmBackend::default()
            };
            let mut pass = |locked| m.pass(&mut backend, Migrates::BASE, 14 * PAGE_2M, locked);
            let st = std::thread::scope(|s| {
                s.spawn(|| {
                    Migrates::wait_queued(before + done + 8);
                    test_gpu::lose(Migrates::GPU);
                });
                pass(false)
            });
            assert_eq!(st, status::INVALID_STATE);
            assert_eq!(m.local(), Vec::from_iter(0..done));
            let leaked = |block: &u64| m.with_block(*block, |b, _| b.flags() & BLOCK_LEAKED != 0);
            assert_eq!(Vec::from_iter((0..14).filter(leaked)), Vec::from_iter(done..done + 8));
            let owed = || tree_at(&mut PtGuard::lock(), m.tree).unwrap().tlb_rollback_pending;
            assert_eq!(owed(), done != 0);
            // with RM's lock it is the same block again, behind the invalidate that the runtime worker does
            assert_eq!(pass(true), status::INVALID_STATE);
            assert_eq!((backend.next_pass, backend.migrate.unwrap().at), (0, Migrates::at(done)));
        }
    }

    /// One entry that fails does not keep the others from their PTEs.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_failed_entry_does_not_stop_the_rest_of_the_window() {
        let m = Migrates::touched(8, 1000);
        let mut memory = migrate_window().unwrap();
        let window = memory.get();
        m.fill_window(window, 0);
        for lost in [2, 5] {
            // a copy of an earlier channel
            window.maps[lost].ce_build -= 1;
        }
        let failed = BatchMapErr {
            window: Migrates::at(2),
            errno: -5,
        };
        assert_eq!(finish_fault_batch_maps(Migrates::GPU, window, 0), Err(failed));
        assert_eq!((window.n_maps, m.local()), (0, vec![0, 1, 3, 4, 6, 7]));
    }

    /// Without memory for a window each copy is waited for and each PTE invalidated by itself.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_without_a_window_goes_block_by_block() {
        unsafe extern "C" {
            fn fixture_fault_cpu_fail_alloc(fail: bool);
            fn fixture_fault_cpu_live() -> u32;
        }
        let m = Migrates::touched(5, 1000);
        let live = unsafe { fixture_fault_cpu_live() };
        for (window, invalidates) in [(false, 3), (true, 1)] {
            unsafe { fixture_fault_cpu_fail_alloc(!window) };
            let st = m.migrate(if window { 3 } else { 0 }, if window { 2 } else { 3 });
            unsafe { fixture_fault_cpu_fail_alloc(false) };
            assert_eq!(st, Some(status::OK));
            assert_eq!(unsafe { fixture_fault_cpu_live() }, live, "the window was not freed");
            assert_eq!(m.passes.borrow_mut().pop().unwrap().invalidates(), invalidates);
        }
        assert_eq!(m.local(), [0, 1, 2, 3, 4]);
    }

    /// The fault service maps all its queued blocks at once, counts them and leaves their invalidate to the replay. A
    /// migrate counts nothing. Where a 2 MiB PTE does not go in, both write 4 KiB PTEs, but a migrate without RM's lock
    /// leaves the block to its next pass.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn the_fault_service_finishes_its_batch_as_before() {
        for (by_fault, locked) in [(true, false), (false, true), (false, false)] {
            let m = Migrates::touched(8, 1000);
            m.leave_detached_tables(1..2);
            if by_fault {
                // the fault service queues such a block too
                m.leave_tables(2..3);
            }
            let mut memory = migrate_window().unwrap();
            let batch = memory.get();
            let serviced = s4a_counters().0;
            if by_fault {
                for block in 0..8 {
                    let served = Migrates::gpu_faults(m.tree, block, &FULL, Some(&mut *batch));
                    assert_eq!(served, BlockServiced::AllMapped);
                }
            } else {
                m.fill_window(batch, 0);
            }
            assert_eq!((batch.n_maps, s4a_counters().0), (8, serviced));
            m.gpu.take_ops();
            // the old tables of blocks 1 and 2 wait for an invalidate, so their slots take no 2 MiB PTE
            let flushed = m.table_flush();
            let mut finish = || finish_fault_batch_maps(Migrates::GPU, batch, 0);
            let finished = if locked { unsafe { with_rmapi_lock(finish) } } else { finish() };
            flushed();
            let no_pte = BatchMapErr {
                window: Migrates::at(1),
                errno: ENOMEM,
            };
            let (result, slot) = if by_fault || locked {
                (Ok(()), mm::SlotState::Table)
            } else {
                (Err(no_pte), mm::SlotState::Empty)
            };
            let mapped_2m = if by_fault { vec![0, 3, 4, 5, 6, 7] } else { vec![0, 2, 3, 4, 5, 6, 7] };
            assert_eq!((finished, m.slot(1), m.local()), (result, slot, mapped_2m));
            assert_eq!(Migrates::mapped(m.tree, 1), result.is_ok());
            assert_eq!(s4a_counters().0 - serviced, if by_fault { 8 } else { 0 });
            assert_eq!((batch.n_maps, batch.n_inval_pdbs), (0, 1));
            assert!(!m.gpu.take_ops().contains(&Op::Invalidate));
        }
    }

    /// The CPU has taken pages of a block. The next GPU fault maps the block whole at once: queued, it would look at the
    /// end of the batch as if a fault had been served meanwhile, stay without a PTE, and the GPU would fault again.
    /// The pages that stayed in video memory keep their PTEs while the others are copied.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_gpu_fault_on_a_block_the_cpu_took_pages_from_is_served_once() {
        let m = Migrates::touched(2, 1000);
        assert_eq!(m.migrate(0, 2), Some(status::OK));
        m.cpu_fault(0);
        let stayed = m.with_block(0, |_, s5| s5.residency.gpu_mapped_vid);
        let tree = m.tree;
        assert!(!stayed.is_empty() && Migrates::mapped_pages(tree, 0, &stayed) && !Migrates::mapped(tree, 0));
        let mut memory = migrate_window().unwrap();
        let batch = memory.get();
        m.gpu.take_ops();
        let (limit, before) = (m.gpu.limit(), test_gpu::queued(Migrates::GPU));
        limit.store(before, Ordering::SeqCst);
        let seen = std::thread::scope(|s| {
            let seen = s.spawn(|| {
                let queued = || test_gpu::queued(Migrates::GPU) - before;
                Migrates::wait_until(|| queued() != 0);
                std::thread::sleep(core::time::Duration::from_millis(20));
                let seen = (queued(), Migrates::mapped_pages(tree, 0, &stayed));
                limit.store(u64::MAX, Ordering::SeqCst);
                seen
            });
            assert_eq!(Migrates::gpu_fault(tree, 0, Some(&mut *batch)), BlockServiced::AllMapped);
            seen.join().unwrap()
        });
        assert_eq!(seen, (1, true));
        assert_eq!((batch.n_maps, batch.n_inval_pdbs, m.local()), (0, 1, vec![0, 1]));
        // the merge has an invalidate, the PTE is left to that of the replay
        assert_eq!(m.gpu.take_ops().iter().filter(|op| **op == Op::Invalidate).count(), 1);

        // the pages that stayed have their PTEs in another tree of the process
        m.to_cpu(0);
        let other = Migrates::other_tree();
        assert_eq!(Migrates::gpu_faults(other, 0, &FULL, None), BlockServiced::AllMapped);
        m.cpu_fault(0);
        assert_eq!(m.slot(0), mm::SlotState::Empty);
        batch.reset();
        assert_eq!(Migrates::gpu_fault(tree, 0, Some(&mut *batch)), BlockServiced::AllMapped);
        assert_eq!((batch.n_maps, batch.n_inval_pdbs, m.local()), (0, 1, vec![0, 1]));
        destroy_tree(other);
    }

    /// A migrate waits only once for such a block: it pushes the invalidate of the merge behind the copy.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_does_not_wait_between_a_copy_and_its_merge() {
        let m = Migrates::touched(2, 1000);
        assert_eq!(m.migrate(0, 2), Some(status::OK));
        m.cpu_fault(0);
        let (limit, before) = (m.gpu.limit(), test_gpu::queued(Migrates::GPU));
        limit.store(before, Ordering::SeqCst);
        let queued = std::thread::scope(|s| {
            let queued = s.spawn(|| {
                let queued = || test_gpu::queued(Migrates::GPU) - before;
                Migrates::wait_until(|| queued() >= 2);
                let queued = queued();
                limit.store(u64::MAX, Ordering::SeqCst);
                queued
            });
            assert_eq!(m.migrate(0, 1), Some(status::OK));
            queued.join().unwrap()
        });
        assert_eq!((queued, m.local()), (2, vec![0, 1]));
    }

    /// Whether the CPU had the whole block or one page of it: one invalidate for the old tables of a pass, waited for
    /// before the first copy, then eight copies are queued as for any other block.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_pass_takes_all_old_tables_out_before_its_first_copy() {
        for whole in [true, false] {
            let m = Migrates::touched(16, 1000);
            if whole {
                m.leave_tables(0..16);
            } else {
                m.cpu_takes_a_page_of(0..16);
            }
            let (limit, tree, before) = (m.gpu.limit(), m.tree, test_gpu::queued(Migrates::GPU));
            limit.store(before, Ordering::SeqCst);
            let seen = std::thread::scope(|s| {
                let seen = s.spawn(|| {
                    let look = || {
                        std::thread::sleep(core::time::Duration::from_millis(20));
                        let mut g = PtGuard::lock();
                        let tree = tree_at(&mut g, tree).unwrap();
                        let empty = |&block: &u64| tree.slot(Migrates::at(block)) == mm::SlotState::Empty;
                        let queued = test_gpu::queued(Migrates::GPU) - before;
                        (queued, (0..16).filter(empty).count(), Migrates::flushes())
                    };
                    Migrates::wait_until(|| test_gpu::queued(Migrates::GPU) > before);
                    let merging = look();
                    limit.store(before + 1, Ordering::SeqCst);
                    Migrates::wait_queued(before + 1 + 8);
                    let copying = look();
                    limit.store(u64::MAX, Ordering::SeqCst);
                    [merging, copying]
                });
                assert_eq!(m.migrate_without_rm(0, 16), Some(status::OK));
                seen.join().unwrap()
            });
            assert_eq!(seen, [(1, 16, 1), (1 + 8, 16, 0)]);
            assert_eq!(m.local(), Vec::from_iter(0..16));
            let passes = m.passes.borrow();
            let [pass] = &passes[..] else {
                panic!("{} passes", passes.len());
            };
            assert_eq!(Migrates::copy_sizes(&pass.ops), [if whole { PAGE_2M } else { PAGE_64K }; 16]);
            assert_eq!((pass.ops[0], pass.invalidates()), (Op::Invalidate, 2));
            assert_eq!(pass.ops.len(), 2 * (1 + 16 + 1));
        }
    }

    /// One table is not taken out ahead: its merge and its copy have one wait together. A block that is not migrated as a
    /// whole does not count, it keeps its table.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_single_old_table_goes_with_the_copy_of_its_block() {
        let m = Migrates::touched(4, 1000);
        for (blocks, first, count, pushes) in [(1..2, 1, 1, 1 + 1 + 1), (1..2, 0, 4, 4 + 1 + 1)] {
            m.cpu_takes_a_page_of(blocks);
            let before = test_gpu::queued(Migrates::GPU);
            assert_eq!(m.migrate_without_rm(first, count), Some(status::OK));
            let passes = m.passes.borrow();
            assert!(matches!(passes[0].ops[0], Op::Copy { .. }), "{:?}", passes[0].ops);
            assert_eq!(test_gpu::queued(Migrates::GPU) - before, pushes);
        }
        m.cpu_takes_a_page_of(0..2);
        assert_eq!(m.migrate_bytes(PAGE_4K, 2 * PAGE_2M - PAGE_4K, false), Some(status::OK));
        assert!(matches!(m.passes.borrow()[0].ops[0], Op::Copy { .. }));
        assert_eq!((m.slot(0), m.local()), (mm::SlotState::Table, vec![1, 2, 3]));

        // several in one pass, but each behind 4 MiB of copies: the pass goes to its end
        drop(m);
        let m = Migrates::touched(16, 1000);
        for block in [2, 5, 8] {
            m.cpu_takes_a_page_of(block..block + 1);
        }
        assert_eq!(m.migrate_without_rm(0, 16), Some(status::OK));
        let passes = m.passes.borrow();
        assert_eq!((passes.len(), passes[0].copied, passes[0].invalidates()), (1, 16, 3 + 1));
    }

    /// A block that is only partly in a migrate keeps its table: nobody would write the PTEs of the pages outside again.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_merge_ahead_leaves_pages_outside_the_migrate_alone() {
        let m = Migrates::touched(4, 1000);
        m.cpu_takes_a_page_of(0..4);
        // of the last block a page outside the migrate instead of the first one
        assert_eq!(m.migrate(3, 1), Some(status::OK));
        let half = Migrates::at(3) + PAGE_2M / 2;
        assert_eq!(cpu_fault(Migrates::OWNER, ptr::dangling_mut(), half, false), 1);
        m.passes.borrow_mut().clear();
        let stayed = [0, 3].map(|block| m.marks(block));
        assert_eq!(m.migrate_bytes(PAGE_2M / 2, 3 * PAGE_2M, false), Some(status::OK));
        assert_eq!(m.passes.borrow()[0].ops[0], Op::Invalidate);
        assert_eq!(m.local(), [1, 2]);
        for (block, stayed) in [0, 3].into_iter().zip(&stayed) {
            assert!(!stayed.is_empty() && Migrates::mapped_pages(m.tree, block, stayed), "{block}");
        }
    }

    /// The GPU finds no page of a merged block until all copies before it are done. A block with PTEs that would wait for
    /// more than 4 MiB of them is left to the next section, with an invalidate of its own. A block that keeps its PTE,
    /// or has none, ends no section. The pass goes on: after each pass a waiting call goes first, for a whole pass.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_section_ends_before_a_block_that_would_lose_its_ptes_for_too_long() {
        let copied = |m: &Migrates| -> Vec<(u64, usize)> {
            m.passes.borrow().iter().map(|pass| (pass.copied, pass.invalidates())).collect()
        };
        let m = Migrates::touched(16, 1000);
        assert_eq!(m.migrate(0, 16), Some(status::OK));
        m.passes.borrow_mut().clear();
        for block in 0..16 {
            Migrates::to_cpu_bytes(block, PAGE_2M / 2);
        }
        assert_eq!(m.migrate_without_rm(0, 16), Some(status::OK));
        assert_eq!((copied(&m), m.local()), (vec![(16, 4 + 1)], Vec::from_iter(0..16)));

        m.leave_tables(0..12);
        assert_eq!(m.local(), [12, 13, 14, 15]);
        assert_eq!(m.migrate_without_rm(0, 16), Some(status::OK));
        assert_eq!((copied(&m), m.local()), (vec![(12, 2)], Vec::from_iter(0..16)));

        // a section without a merge, for the sake of the three tables behind it
        drop(m);
        let m = Migrates::touched(8, 1000);
        m.cpu_takes_a_page_of(3..6);
        assert_eq!(m.migrate_without_rm(0, 8), Some(status::OK));
        assert_eq!((copied(&m), m.local()), (vec![(8, 2)], Vec::from_iter(0..8)));

        // a section ends with its range, and the last block of that fills the window
        drop(m);
        let m = Migrates::up(&[8, 8], 1000, 1000);
        m.leave_tables(0..8);
        m.fill_pool();
        assert_eq!(m.migrate_without_rm(0, 16), Some(status::OK));
        assert_eq!((copied(&m), m.local()), (vec![(16, 2)], Vec::from_iter(0..16)));
    }

    /// Which blocks of a section lose their tables, and before which block it ends. `C`: on the CPU. `T`: the same with
    /// an old table. `P`: the CPU has one page, the others have PTEs. `X`: on the CPU, and half of the block is closed.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_section_takes_tables_out_where_that_saves_waits() {
        let plans: [(&str, usize, &[u64], u64); 15] = [
            // never two within 4 MiB of copies: no section ends for one table
            ("CCPCCPCCPCCPCCPC", 99, &[], 16),
            ("PCPCPC", 99, &[0, 2], 4),
            // further on, an earlier end pays for three
            ("CCCPPCCC", 99, &[], 8),
            ("CCCPPPCC", 99, &[], 3),
            // the copies behind a block, and before one without PTEs, do not count
            ("PCCCTT", 99, &[0, 4, 5], 6),
            // the migrate waits for a block that is not queued, and for all copies before it
            ("PPXC", 99, &[0, 1], 4),
            ("PPCCXC", 99, &[0, 1], 4),
            ("PCCXTT", 99, &[4, 5], 6),
            // it waits longer where the pool is empty: for an eviction or for RM
            ("PPCCPP", 1, &[0, 1], 3),
            ("PPCC", 0, &[0, 1], 2),
            ("PCTT", 0, &[2, 3], 4),
            ("CCCPCTT", 3, &[5, 6], 7),
            ("CPP", 0, &[], 3),
            ("CPPP", 0, &[], 1),
            ("TTCC", 0, &[0, 1], 4),
        ];
        for (blocks, chunks, taken, stop) in plans {
            let m = Migrates::touched(blocks.len() as u64, 1000);
            let mut tables = Vec::new();
            for (at, block) in (0..).zip(blocks.chars()) {
                match block {
                    'T' => m.leave_tables(at..at + 1),
                    'P' => m.cpu_takes_a_page_of(at..at + 1),
                    'X' => {
                        let half = Migrates::at(at) + PAGE_2M / 2;
                        close_range(&mut ManagedWrite::lock(), Migrates::OWNER, half, Migrates::at(at + 1));
                    }
                    _ => {}
                }
                tables.extend(matches!(block, 'T' | 'P').then_some(at));
            }
            m.fill_pool();
            Migrates::leave_chunks(chunks);
            let mut memory = migrate_window().unwrap();
            assert_eq!(m.merge_ahead(memory.get()), Ok(stop), "{blocks} {chunks}");
            tables.retain(|&block| m.slot(block) == mm::SlotState::Empty);
            assert_eq!(tables, taken, "{blocks} {chunks}");
        }

        // Only one range is looked at. A block that was never touched needs a chunk too, and whoever is at a busy one
        // sees to it.
        let m = Migrates::up(&[2, 3, 3], 1000, 1000);
        m.cpu_takes_a_page_of(0..7);
        Migrates::leave_chunks(0);
        let _busy = BlockGuard::lock(Migrates::OWNER, Migrates::at(3));
        let r = ManagedRead::lock();
        for (first, stop, kept) in [(0, 2, &[][..]), (2, 5, &[3]), (5, 7, &[])] {
            let at = Migrates::at(first);
            let range = ranges(&r).iter().find(|range| range.base == at).unwrap();
            let (mut memory, mut came) = (migrate_window().unwrap(), Migrates::at(8));
            assert_eq!(merge_ahead(range, u64::from(Migrates::GPU), at, &mut came, memory.get()), Ok(()));
            assert_eq!(came, Migrates::at(stop));
            let tables = (first..stop).filter(|&block| m.slot(block) == mm::SlotState::Table);
            assert_eq!(tables.collect::<Vec<_>>(), kept);
        }
    }

    /// With full video memory a block without a chunk waits for the copy of another block to the CPU. Until then the
    /// blocks before it have their PTEs back.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn merged_blocks_are_mapped_before_an_eviction() {
        let m = Migrates::touched(6, 1000);
        assert_eq!(m.migrate(4, 2), Some(status::OK));
        m.cpu_takes_a_page_of(0..2);
        vram_pool(&mut VramPoolGuard::lock()).pool.set_vram_cap_mb(mm::VRAM_CHUNK_MB);
        Migrates::leave_chunks(0);
        let (limit, tree, before) = (m.gpu.limit(), m.tree, test_gpu::queued(Migrates::GPU));
        // the merge and two copies: the eviction is held
        limit.store(before + 3, Ordering::SeqCst);
        let mapped = std::thread::scope(|s| {
            let mapped = s.spawn(|| {
                Migrates::wait_until(|| test_gpu::queued(Migrates::GPU) > before + 3);
                let mapped = [0, 1].map(|block| Migrates::mapped(tree, block));
                limit.store(u64::MAX, Ordering::SeqCst);
                mapped
            });
            assert_eq!(m.migrate(0, 4), Some(status::OK));
            mapped.join().unwrap()
        });
        assert_eq!((mapped, m.local()), ([true; 2], vec![0, 1, 2, 3]));
    }

    /// Between the merge and the copy of a block: a CPU fault and an eviction still have an invalidate of their own, and
    /// what a GPU fault maps stays mapped. The migrate then ends as always.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_merged_block_may_be_used_before_its_copy() {
        let m = Migrates::touched(8, 1000);
        m.cpu_takes_a_page_of(0..8);
        let mut memory = migrate_window().unwrap();
        let window = memory.get();
        assert_eq!(m.merge_ahead(window), Ok(8));
        let invalidates = || m.gpu.take_ops().iter().filter(|op| **op == Op::Invalidate).count();
        assert_eq!((invalidates(), Migrates::flushes()), (1, 0));
        for block in 0..8 {
            assert_eq!(m.slot(block), mm::SlotState::Empty);
            assert!(!m.marks(block).is_empty());
        }

        let rc = cpu_fault(Migrates::OWNER, ptr::dangling_mut(), Migrates::at(1) + PAGE_2M / 2, false);
        assert_eq!((rc, invalidates()), (1, 1));
        vram_pool(&mut VramPoolGuard::lock()).pool.set_vram_cap_mb(0);
        Migrates::leave_chunks(0);
        let evicted = Migrates::with_range(|r, _| try_evict_for_gpu(r, Migrates::GPU, Migrates::OWNER, u64::MAX));
        let EvictAttempt::Reclaimed(chunk) = evicted else {
            panic!("nothing evicted");
        };
        assert_eq!((m.chunk(0), invalidates()), (None, 1));
        vram_pool(&mut VramPoolGuard::lock()).pool.set_vram_cap_mb(1000 * mm::VRAM_CHUNK_MB);
        release_or_quarantine_vram_chunk(chunk, FlushOutcome::Done);
        m.fill_pool();
        for block in [2, 3] {
            assert_eq!(Migrates::gpu_fault(m.tree, block, None), BlockServiced::AllMapped);
            assert!(m.local().contains(&block) && m.marks(block).is_full());
        }
        m.gpu.take_ops();

        let (came, _) = m.prefetch(window, 0);
        assert!(matches!(came, Ok(Prefetched::All(_))));
        // the blocks that were merged and not mapped since are queued, and nothing is written for the other two
        assert_eq!((Migrates::windows(window), window.n_inval_pdbs), (vec![0, 1, 4, 5, 6, 7], 0));
        assert_eq!(finish_fault_batch_maps(Migrates::GPU, window, 0), Ok(()));
        assert_eq!((m.local(), invalidates()), (Vec::from_iter(0..8), 0));
        assert!((0..8).all(|block| m.marks(block).is_full()));
    }

    /// The marks of a block do not say which tree of the process its PTEs are in. A block with PTEs is not merged when
    /// there are two trees, and marks that the other one made after a merge stay: a CPU fault must find its PTEs.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_merge_leaves_the_marks_of_a_second_tree_alone() {
        let m = Migrates::touched(2, 1000);
        let other = Migrates::other_tree();
        let mut memory = migrate_window().unwrap();
        let window = memory.get();
        for slot in [mm::SlotState::Table, mm::SlotState::Empty] {
            m.cpu_takes_a_page_of(0..2);
            if slot == mm::SlotState::Empty {
                m.to_cpu(0);
                m.to_cpu(1);
            }
            window.reset();
            assert_eq!(m.merge_ahead(window), Ok(2));
            assert_eq!([m.slot(0), m.slot(1)], [slot; 2]);

            // as after a GPU fault on one page
            for block in 0..2 {
                let mut backend = KernelUvmBackend::default();
                let first_64k = || backend.managed_prefetch_gpu(1, Migrates::at(block), PAGE_64K);
                assert_eq!(unsafe { with_rmapi_lock(first_64k) }.unwrap(), status::OK);
            }
            assert!(matches!(m.prefetch(window, 0).0, Ok(Prefetched::All(_))));
            m.cpu_fault(0);
            let on_cpu = m.with_block(0, |_, s5| s5.residency.cpu_resident);
            assert!(!on_cpu.is_empty());
            for tree in [m.tree, other] {
                let mut g = PtGuard::lock();
                let tree = tree_at(&mut g, tree).unwrap();
                let mapped = |page: &usize| mm::translation(tree, Migrates::at(0), *page).is_some();
                assert_eq!((0..PAGES_PER_BLOCK).filter(|&page| on_cpu.test(page)).find(mapped), None);
            }
            assert_eq!(finish_fault_batch_maps(Migrates::GPU, window, 0), Ok(()));
            assert_eq!(m.local(), [1]);
        }
        destroy_tree(other);
    }

    /// Blocks that would not be queued keep their tables: with PTEs to system memory, with a copy that may still run, with
    /// a part that is closed, and those of an earlier session of GSP-RM. While copies are queued no block loses its table,
    /// the merge would wait for them.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_merge_ahead_leaves_out_what_cannot_be_queued() {
        let m = Migrates::touched(16, 1000);
        m.leave_tables(8..16);
        m.gpu.take_ops();
        let mut memory = migrate_window().unwrap();
        let window = memory.get();
        m.fill_window(window, 0);
        assert_eq!((m.merge_ahead(window), window.merged), (Ok(16), 0));
        assert!((8..16).all(|block| m.slot(block) == mm::SlotState::Table));
        assert_eq!(finish_fault_batch_maps(Migrates::GPU, window, 0), Ok(()));
        window.reset();
        m.gpu.take_ops();

        m.with_block(9, |_, s5| s5.policy.preferred_location = Some(ProcessorId::Cpu));
        let flushed = m.table_flush();
        assert_eq!(Migrates::gpu_fault(m.tree, 9, None), BlockServiced::AllMapped);
        flushed();
        assert_eq!(m.slot(9), mm::SlotState::Table);
        assert!(m.with_block(9, |_, s5| !s5.residency.gpu_mapped_sys.is_empty()));
        m.with_block(10, |_, s5| s5.residency.last_ce_payload = 1);
        let half = Migrates::at(11) + PAGE_2M / 2;
        close_range(&mut ManagedWrite::lock(), Migrates::OWNER, half, Migrates::at(12));
        let lost = |lost: bool| {
            m.with_block(12, |_, s5| s5.residency.lost_on_session_stop = lost);
            m.with_block(13, |_, s5| s5.residency.unquiesced_session_fence = lost);
        };
        lost(true);
        assert_eq!(m.merge_ahead(window), Ok(16));
        let kept = (8..16).filter(|&block| m.slot(block) != mm::SlotState::Empty);
        assert_eq!(kept.collect::<Vec<_>>(), [9, 10, 11, 12, 13]);
        m.with_block(10, |_, s5| s5.residency.last_ce_payload = 0);
        lost(false);
    }

    /// `DETACHED_FLUSHES_IN_FLIGHT` keeps 2 MiB PTEs away from slots in the whole system. It is back at 0 however
    /// [`merge_ahead`] ends after it took a table: blocks that are gone, busy or were never touched, no memory, the end
    /// of a section, a lost channel.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn no_way_out_of_a_merge_leaves_its_invalidate_open() {
        // blocks 0 to 3 and 7 have a table and PTEs, 4 to 6 were never touched
        let m = Migrates::up(&[8], 1000, 1000);
        for block in [0, 1, 2, 3, 7] {
            m.cpu_takes_a_page_of(block..block + 1);
        }
        m.fill_pool();
        let mut memory = migrate_window().unwrap();
        let window = memory.get();
        let empty = || Vec::from_iter((0..8).filter(|&block| m.slot(block) == mm::SlotState::Empty));
        {
            // block 1 is gone and 2 is busy; 4 to 6 are 6 MiB to copy, so the section ends before 7
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            close_range(&mut ManagedWrite::lock(), Migrates::OWNER, Migrates::at(1), Migrates::at(2));
            let busy = BlockGuard::lock(Migrates::OWNER, Migrates::at(2));
            assert_eq!(m.merge_ahead(window), Ok(7));
            drop(busy);
        }
        assert_eq!((Migrates::flushes(), empty()), (0, vec![0, 3, 4, 5, 6]));
        assert_eq!((window.merged, window.merged_from), (0b1001, Migrates::BASE));
        {
            // the pass copies and maps what it can, then the block without a slot stops it
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            assert_eq!(m.migrate(2, 6), Some(status::NO_MEMORY));
        }
        assert_eq!(Migrates::flushes(), 0);
        assert_eq!(m.migrate(2, 6), Some(status::OK));
        assert_eq!(m.local(), Vec::from_iter(2..8));

        // the channel fails at the invalidate
        m.cpu_takes_a_page_of(2..8);
        window.reset();
        let before = test_gpu::queued(Migrates::GPU);
        m.gpu.limit().store(before, Ordering::SeqCst);
        std::thread::scope(|s| {
            s.spawn(|| {
                Migrates::wait_until(|| test_gpu::queued(Migrates::GPU) > before);
                test_gpu::lose(Migrates::GPU);
            });
            let mut stop = Migrates::at(8);
            let token = u64::from(Migrates::GPU);
            let merged = Migrates::with_range(|_, range| merge_ahead(range, token, Migrates::at(2), &mut stop, window));
            assert_eq!(merged, Err(status::INVALID_STATE));
        });
        assert_eq!((Migrates::flushes(), window.merged), (0, 0));
        // the PTEs may live on in the TLB: the marks stay, and no table is used again
        assert!((2..8).all(|block| !m.marks(block).is_empty()));
        assert!(tree_at(&mut PtGuard::lock(), m.tree).unwrap().detached_flush_failed);
    }

    /// A migrate whose merge fails moves nothing and says so.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_ends_when_the_invalidate_of_its_merge_fails() {
        let m = Migrates::touched(4, 1000);
        m.cpu_takes_a_page_of(0..4);
        let before = test_gpu::queued(Migrates::GPU);
        m.gpu.limit().store(before, Ordering::SeqCst);
        let mut backend = KernelUvmBackend {
            migrate: Some(MigratePass::default()),
            ..KernelUvmBackend::default()
        };
        let st = std::thread::scope(|s| {
            s.spawn(|| {
                Migrates::wait_until(|| test_gpu::queued(Migrates::GPU) > before);
                test_gpu::lose(Migrates::GPU);
            });
            m.pass(&mut backend, Migrates::BASE, 4 * PAGE_2M, false)
        });
        assert_eq!((st, backend.next_pass), (status::INVALID_STATE, 1));
        assert_eq!(m.passes.borrow()[0].copied, 0);
        assert_eq!(backend.migrate.unwrap().at, Migrates::BASE);
    }

    /// An invalidate confirms only tables that were detached before it was pushed. When a merge of several tables fails,
    /// one that began between two of them does not make up for it.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_failed_merge_is_not_confirmed_by_an_invalidate_from_its_middle() {
        let m = Migrates::touched(2, 1000);
        m.leave_tables(0..2);
        let token = u64::from(Migrates::GPU);
        let detach = |block: u64, flush: &mut Option<MergeFlush>| {
            detach_table(tree_at(&mut PtGuard::lock(), m.tree).unwrap(), Migrates::at(block), flush);
        };
        let failed = || tree_at(&mut PtGuard::lock(), m.tree).unwrap().detached_flush_failed;
        let mut flush = None;
        detach(0, &mut flush);
        let other = m.table_flush();
        detach(1, &mut flush);
        assert_eq!(Migrates::flushes(), 2);
        finish_detached_downgrade_flush(token, flush.map(|flush| flush.epoch), false);
        other();
        assert_eq!((Migrates::flushes(), failed()), (0, true));
        m.table_flush()();
        assert!(!failed());
    }

    /// The pass ends after the merge, for want of a chunk or because another table is being invalidated. The passes
    /// after it map every block.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_pass_that_ends_after_its_merge_loses_no_block() {
        let m = Migrates::touched(6, 1000);
        m.leave_tables(0..6);
        Migrates::leave_chunks(3);
        assert_eq!(m.migrate(0, 6), Some(status::OK));
        let copied: Vec<_> = m.passes.borrow().iter().map(|pass| (pass.locked, pass.copied)).collect();
        assert_eq!((copied, m.local()), (vec![(false, 3), (true, 0), (false, 3)], Vec::from_iter(0..6)));

        m.cpu_takes_a_page_of(0..6);
        let mut backend = KernelUvmBackend {
            migrate: Some(MigratePass::default()),
            ..KernelUvmBackend::default()
        };
        let flushed = m.table_flush();
        assert_eq!(m.pass(&mut backend, Migrates::BASE, 6 * PAGE_2M, false), status::NO_MEMORY);
        flushed();
        assert_eq!((m.local(), backend.migrate.unwrap().at), (vec![], Migrates::BASE));
        assert_eq!(m.migrate(0, 6), Some(status::OK));
        assert_eq!(m.local(), Vec::from_iter(0..6));
    }

    /// A GPU fault while the invalidate of the merge runs: the empty slot takes no 2 MiB PTE yet, so the fault gets a new
    /// 4 KiB table. The migrate finds it and merges the block again.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_gpu_fault_during_the_merge_is_served() {
        let m = Migrates::touched(2, 1000);
        assert_eq!(m.migrate(0, 2), Some(status::OK));
        m.leave_detached_tables(0..2);
        // in video memory behind 4 KiB PTEs: no copy for the fault
        let flushed = m.table_flush();
        assert_eq!(m.migrate(0, 2), Some(status::OK));
        flushed();
        assert_eq!([m.slot(0), m.slot(1)], [mm::SlotState::Table; 2]);
        m.gpu.take_ops();

        let (limit, tree, before) = (m.gpu.limit(), m.tree, test_gpu::queued(Migrates::GPU));
        limit.store(before, Ordering::SeqCst);
        std::thread::scope(|s| {
            s.spawn(|| {
                Migrates::wait_until(|| test_gpu::queued(Migrates::GPU) > before);
                std::thread::sleep(core::time::Duration::from_millis(20));
                let mut memory = migrate_window().unwrap();
                let batch = memory.get();
                let served = Migrates::gpu_fault(tree, 0, Some(&mut *batch));
                let seen = (served, Migrates::mapped(tree, 0), Migrates::mapped(tree, 1), batch.n_inval_pdbs);
                limit.store(u64::MAX, Ordering::SeqCst);
                assert_eq!(seen, (BlockServiced::AllMapped, true, false, 1));
            });
            assert_eq!(Migrates::bare_pass(2), status::OK);
        });
        assert_eq!((m.local(), Migrates::flushes()), (vec![0, 1], 0));
        // both tables, the new one, the end
        assert_eq!(m.gpu.take_ops().iter().filter(|op| **op == Op::Invalidate).count(), 3);
    }

    /// Page tables in video memory are read over PCIe. A migrate reads only the slots with a 2 MiB PTE: those of blocks
    /// that are there already. It knows that the others are empty, also where it takes old tables out.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_migrate_reads_no_entry_of_the_page_tables_that_is_empty() {
        let _vid = tests::fake_vid_mem::install(Migrates::GPU, 1, 64);
        let m = Migrates::touched(16, 1000);
        let reads = || {
            tests::fake_vid_mem::with(|fake| fake.reads = 0);
            assert_eq!(Migrates::bare_pass(16), status::OK);
            tests::fake_vid_mem::with(|fake| fake.reads)
        };
        assert_eq!((reads(), reads()), (0, 16));
        m.cpu_takes_a_page_of(0..16);
        assert_eq!(reads(), 0);
        assert_eq!(m.local(), Vec::from_iter(0..16));
        // the tables go back to their allocator
        unsafe { with_rmapi_lock(|| drop(m)) };
    }

    /// The CPU takes a part of a block that has a 2 MiB PTE: that entry is read once, and the table that replaces it
    /// is not read at all.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_cpu_fault_under_a_2m_pte_reads_it_once() {
        let _vid = tests::fake_vid_mem::install(Migrates::GPU, 1, 64);
        let m = Migrates::touched(4, 1000);
        assert_eq!(m.migrate(0, 4), Some(status::OK));
        for block in 0..4 {
            assert!(matches!(m.slot(block), mm::SlotState::Pte2M(_)));
            tests::fake_vid_mem::with(|fake| fake.reads = 0);
            m.cpu_fault(block);
            assert_eq!(tests::fake_vid_mem::with(|fake| fake.reads), 1);
            assert_eq!(m.slot(block), mm::SlotState::Table);
        }
        // the tables go back to their allocator
        unsafe { with_rmapi_lock(|| drop(m)) };
    }

    /// A shader that touches single pages of a block moves 64 KiB each. Two faults on the halves of one 128 KiB are a
    /// sweep: the block moves whole, at once or as soon as the second one comes. Where the CPU used a part of the block
    /// last, stock's growth stays.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_shader_fault_moves_the_whole_block_only_for_dense_use() {
        const REST: u64 = PAGE_2M - PAGE_64K;
        let m = Migrates::touched(3, 1000);
        let mut memory = migrate_window().unwrap();
        let batch = memory.get();
        m.gpu.take_ops();
        let mut faults = |block: u64, big: &[usize]| {
            batch.reset();
            let served = Migrates::gpu_faults(m.tree, block, &Migrates::big_pages(big), Some(&mut *batch));
            assert_eq!(served, BlockServiced::AllMapped);
            let queued = batch.n_maps;
            assert_eq!(finish_fault_batch_maps(Migrates::GPU, batch, 0), Ok(()));
            (queued, m.moved(block))
        };
        // one, and then its neighbour
        assert_eq!(faults(0, &[2]), (1, (vec![PAGE_64K], Migrates::big_pages(&[2]))));
        assert_eq!(faults(0, &[3]), (0, (vec![2 * PAGE_64K, REST - 2 * PAGE_64K], FULL)));
        // two neighbours that are not one 128 KiB, then one that makes them so
        assert_eq!(faults(1, &[3, 4]), (1, (vec![2 * PAGE_64K], Migrates::big_pages(&[3, 4]))));
        assert_eq!(faults(1, &[5]).1.1, FULL);
        // both at once
        assert_eq!(faults(2, &[2, 3]), (1, (vec![PAGE_2M], FULL)));
        assert_eq!(m.local(), [0, 1, 2]);

        // the CPU used the block in between: a part of it is nowhere, one page came back from the GPU
        drop(faults);
        drop(m);
        let m = Migrates::up(&[1], 1000, 1000);
        m.fill_pool();
        for big in [2, 8] {
            let served = Migrates::gpu_faults(m.tree, 0, &Migrates::big_pages(&[big]), None);
            assert_eq!(served, BlockServiced::AllMapped);
        }
        let rc = cpu_fault(Migrates::OWNER, ptr::dangling_mut(), Migrates::at(0) + 2 * PAGE_64K, false);
        assert_eq!((rc, m.moved(0).1), (1, Migrates::big_pages(&[8])));
        for (big, there) in [(&[2, 3], Migrates::big_pages(&[2, 3, 8])), (&[4, 5], FULL)] {
            let served = Migrates::gpu_faults(m.tree, 0, &Migrates::big_pages(big), None);
            assert_eq!((served, m.moved(0).1), (BlockServiced::AllMapped, there));
        }
    }

    /// The CPU used a block last and has a part of it, the rest is nowhere: stock's growth. That is so too when the fault
    /// service has to evict another block for a chunk and looks a second time.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_fault_that_evicts_first_moves_what_it_would_have_moved() {
        let m = Migrates::up(&[2], 1000, 1000);
        assert_eq!(m.migrate(1, 1), Some(status::OK));
        m.fill_pool();
        assert_eq!(Migrates::gpu_faults(m.tree, 0, &Migrates::big_pages(&[0, 8]), None), BlockServiced::AllMapped);
        m.cpu_fault(0);
        Migrates::to_cpu_bytes(0, 9 * PAGE_64K);
        let on_cpu = m.with_block(0, |_, s5| s5.residency.cpu_resident.weight());
        assert_eq!((on_cpu, m.chunk(0)), (9 * 16, None));
        vram_pool(&mut VramPoolGuard::lock()).pool.set_vram_cap_mb(mm::VRAM_CHUNK_MB);
        Migrates::leave_chunks(0);
        m.gpu.take_ops();
        let evictions = || S6_EVICTIONS.load(Ordering::Relaxed);
        let before = evictions();
        assert_eq!(Migrates::gpu_faults(m.tree, 0, &Migrates::big_pages(&[2, 3]), None), BlockServiced::AllMapped);
        assert_eq!((evictions() - before, m.moved(0).1), (1, Migrates::big_pages(&[2, 3])));
    }

    /// A copy engine reads what it was given to the end and faults page after page: its block always moves whole, also
    /// when a shader was there first.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_copy_engine_fault_moves_the_whole_block() {
        let m = Migrates::touched(3, 1000);
        m.gpu.take_ops();
        m.copy_engine_fault(0, 5);
        assert_eq!(m.moved(0), (vec![PAGE_2M], FULL));
        assert_eq!(Migrates::gpu_fault(m.tree, 1, None), BlockServiced::AllMapped);
        assert_eq!(m.moved(1).1, Migrates::big_pages(&[0]));
        m.copy_engine_fault(1, 9);
        assert_eq!(m.moved(1), (vec![PAGE_2M - PAGE_64K], FULL));
        assert_eq!(m.local(), [0, 1]);

        // a page that goes back and forth keeps the rest of its block where it is, for a shader too
        m.with_block(2, |_, s5| s5.thrashing.thrashing_pages.set(300));
        m.copy_engine_fault(2, 9);
        assert_eq!(m.moved(2), (vec![PAGE_64K], Migrates::big_pages(&[9])));
        assert_eq!(Migrates::gpu_faults(m.tree, 2, &Migrates::big_pages(&[2, 3]), None), BlockServiced::AllMapped);
        assert_eq!(m.moved(2), (vec![2 * PAGE_64K], Migrates::big_pages(&[2, 3, 9])));
    }

    /// The replay of a fault batch invalidates the blocks that got PTEs and leaves the GPU its other TLB entries, as in
    /// stock (uvm_tlb_batch.c:47-78). All of the VA space goes with a new page directory and beside a migrate that
    /// holds its invalidate back.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_fault_batch_invalidates_only_the_blocks_it_mapped() {
        let m = Migrates::up(&[300], 1000, 1000);
        m.fill_pool();
        let mut memory = migrate_window().unwrap();
        let batch = memory.get();
        let mut serve = |faults: &[(u64, PageMask)]| {
            batch.reset();
            for (block, pages) in faults {
                let served = Migrates::gpu_faults(m.tree, *block, pages, Some(&mut *batch));
                assert_eq!(served, BlockServiced::AllMapped);
            }
            assert_eq!(finish_fault_batch_maps(Migrates::GPU, batch, 0), Ok(()));
            m.gpu.take_ops();
            assert_eq!(batch.push_invals(Migrates::GPU, Some(uvm_push::Replay::Start)), Ok(true));
            assert_eq!(batch.push_invals(Migrates::GPU, Some(uvm_push::Replay::Start)), Ok(false));
            let mut ops = m.gpu.take_ops();
            assert!(matches!(ops.pop(), Some(Op::Release(_))));
            ops
        };
        let one = Migrates::big_pages(&[5]);
        let only = |block| Op::InvalidateAt { at: Migrates::at(block), bytes: PAGE_2M };
        // the first fault makes the directory of 256 blocks
        assert_eq!(serve(&[(0, one)]), [Op::Invalidate]);
        // 64 KiB of two blocks and a whole one between them, then one with a table
        assert_eq!(serve(&[(1, one), (2, FULL), (3, one)]), [only(1), only(2), only(3)]);
        assert_eq!(serve(&[(1, Migrates::big_pages(&[9]))]), [only(1)]);
        assert_eq!(serve(&[(4, one), (256, one), (5, one)]), [Op::Invalidate]);
        assert_eq!(serve(&[(257, one)]), [only(257)]);
        let held = |held| tree_at(&mut PtGuard::lock(), m.tree).expect("tree").migrate_inval_held = held;
        held(true);
        assert_eq!(serve(&[(6, one)]), [Op::Invalidate]);
        held(false);

        // more than there is room for
        batch.reset();
        let pdb = tree_at(&mut PtGuard::lock(), m.tree).expect("tree").pdb();
        for n in 0..=FAULT_BATCH_MAX_INVAL_WINDOWS as u64 {
            assert_eq!(batch.inval_whole, 0);
            batch.record_inval(Migrates::GPU, pdb, Some(n * PAGE_2M));
        }
        assert_eq!((batch.n_inval_pdbs, batch.inval_whole), (1, 1));
        batch.reset();
        assert_eq!(batch.push_invals(Migrates::GPU, None), Ok(false));
    }

    /// The faults of a batch hand over their copies one behind the other, also those that move 64 KiB of a block, and
    /// none waits for its own. The page tables are there by then. A page gets its PTE when its copy is done.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn the_copies_of_a_fault_batch_overlap() {
        let m = Migrates::touched(4, 1000);
        // the last block begins behind its window
        close_range(&mut ManagedWrite::lock(), Migrates::OWNER, Migrates::at(3), Migrates::at(3) + PAGE_64K);
        let mut memory = migrate_window().unwrap();
        let batch = memory.get();
        batch.reset();
        m.gpu.take_ops();
        let pages = |block: u64| Migrates::big_pages(&[block as usize + 1, 9]);
        let limit = m.gpu.limit();
        limit.store(test_gpu::queued(Migrates::GPU), Ordering::SeqCst);
        for block in 0..4 {
            let served = Migrates::gpu_faults(m.tree, block, &pages(block), Some(&mut *batch));
            assert_eq!((served, m.slot(block)), (BlockServiced::AllMapped, mm::SlotState::Table));
        }
        assert_eq!((Migrates::windows(batch), batch.n_inval_pdbs), (vec![0, 1, 2, 3], 0));
        assert!((0..4).all(|block| !Migrates::mapped_pages(m.tree, block, &Migrates::big_pages(&[9]))));
        assert!(Migrates::copy_sizes(&m.gpu.take_ops()).is_empty());
        limit.store(u64::MAX, Ordering::SeqCst);
        assert_eq!(finish_fault_batch_maps(Migrates::GPU, batch, 0), Ok(()));
        assert_eq!((batch.n_maps, batch.n_inval_windows), (0, 4));
        assert_eq!(Migrates::copy_sizes(&m.gpu.take_ops()), [PAGE_64K; 8]);
        for block in 0..3 {
            assert_eq!(m.moved(block).1, pages(block));
        }
        assert!(Migrates::mapped_pages(m.tree, 3, &pages(3)));
    }

    /// Pages that the CPU took back or that were unmapped before the PTEs of their batch are written get none. What is
    /// left of their entry in video memory does. Where its first page is unmapped the entry is not found, and the next
    /// fault maps the others, without a copy.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_queued_part_of_a_block_that_went_gets_no_pte() {
        let m = Migrates::up(&[2], 1000, 1000);
        m.fill_pool();
        let mut memory = migrate_window().unwrap();
        let batch = memory.get();
        batch.reset();
        let (went, left) = (Migrates::big_pages(&[0]), Migrates::big_pages(&[8]));
        for block in 0..2 {
            let served = Migrates::gpu_faults(m.tree, block, &went.or(&left), Some(&mut *batch));
            assert_eq!(served, BlockServiced::AllMapped);
        }
        // the new directory
        assert_eq!((batch.n_maps, batch.push_invals(Migrates::GPU, None)), (2, Ok(true)));
        m.cpu_fault(0);
        close_range(&mut ManagedWrite::lock(), Migrates::OWNER, Migrates::at(1), Migrates::at(1) + PAGE_64K);
        assert_eq!(finish_fault_batch_maps(Migrates::GPU, batch, 0), Ok(()));
        assert_eq!((batch.n_maps, batch.n_inval_pdbs, batch.n_inval_windows), (0, 1, 1));
        m.gpu.take_ops();
        for block in 0..2 {
            let mapped = |page: usize| {
                let mut g = PtGuard::lock();
                mm::translation(tree_at(&mut g, m.tree).unwrap(), Migrates::at(block), page).is_some()
            };
            assert!((0..PAGES_PER_BLOCK).all(|page| mapped(page) == (block == 0 && left.test(page))));
            let served = Migrates::gpu_faults(m.tree, block, &left, Some(&mut *batch));
            assert_eq!((served, batch.n_maps), (BlockServiced::AllMapped, 0));
            assert!((0..PAGES_PER_BLOCK).all(|page| mapped(page) == left.test(page)));
        }
        assert!(Migrates::copy_sizes(&m.gpu.take_ops()).is_empty());
    }

    /// The CPU polls a page of a block of which the GPU needs others. The copy for the GPU takes the page along each
    /// time, and the CPU has it back before the PTEs are written. The GPU gets the others all the same: were it all or
    /// nothing, it would fault for ever. That holds for a part of a block and for a whole one, which then gets 4 KiB
    /// PTEs.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_page_the_cpu_polls_does_not_keep_the_others_from_the_gpu() {
        const POLLED: usize = 15;
        for live in [16usize, 32] {
            let m = Migrates::touched(1, 1000);
            let end = Migrates::at(0) + live as u64 * PAGE_64K;
            if end < Migrates::at(1) {
                close_range(&mut ManagedWrite::lock(), Migrates::OWNER, end, Migrates::at(1));
            }
            let mut memory = migrate_window().unwrap();
            let batch = memory.get();
            batch.reset();
            // more than half of every region, which brings the rest along
            let needed = Migrates::big_pages(&Vec::from_iter((0..live).filter(|page| page % 16 < 9)));
            assert_eq!(Migrates::gpu_faults(m.tree, 0, &needed, Some(&mut *batch)), BlockServiced::AllMapped);
            let all = Vec::from_iter(0..live);
            assert_eq!((batch.n_maps, PageMask::of_big_pages(batch.maps[0].big)), (1, Migrates::big_pages(&all)));
            let polled = Migrates::at(0) + POLLED as u64 * PAGE_64K;
            assert!(cpu_fault(Migrates::OWNER, ptr::dangling_mut(), polled, false) >= 0);
            assert_eq!(finish_fault_batch_maps(Migrates::GPU, batch, 0), Ok(()));
            let others = Migrates::big_pages(&all).and_not(&Migrates::big_pages(&[POLLED]));
            assert_eq!((m.moved(0).1, m.slot(0)), (others, mm::SlotState::Table));
        }
    }

    /// What is left of a whole block needs a table when its PTEs are written. Without memory for it the entry is
    /// skipped, and the other faults of the batch are not harmed. The next fault maps the block and copies only the
    /// 64 KiB that the CPU took back.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_queued_block_without_memory_for_its_late_table_is_skipped() {
        let m = Migrates::touched(2, 1000);
        let mut memory = migrate_window().unwrap();
        let batch = memory.get();
        batch.reset();
        for block in 0..2 {
            assert_eq!(Migrates::gpu_faults(m.tree, block, &FULL, Some(&mut *batch)), BlockServiced::AllMapped);
        }
        assert_eq!(batch.n_maps, 2);
        m.cpu_fault(0);
        let oom = tests::PtAllocOomGuard::enable();
        assert_eq!(finish_fault_batch_maps(Migrates::GPU, batch, 0), Ok(()));
        drop(oom);
        assert_eq!((m.marks(0), m.local()), (PageMask::empty(), vec![1]));
        m.gpu.take_ops();
        let one = Migrates::big_pages(&[5]);
        assert_eq!(Migrates::gpu_faults(m.tree, 0, &one, None), BlockServiced::AllMapped);
        assert!(Migrates::mapped_pages(m.tree, 0, &one));
        assert_eq!(Migrates::copy_sizes(&m.gpu.take_ops()), [PAGE_64K]);
    }

    /// The only pages of a block in video memory are unmapped while their copy still runs. Nobody asks for the ticket
    /// of a chunk without a page, so the close waits: the chunk may go to another block or back to RM right after it.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_partial_close_waits_for_the_copy_into_the_chunk_it_leaves_empty() {
        for lost in [false, true] {
            let m = Migrates::touched(1, 1000);
            let mut memory = migrate_window().unwrap();
            let batch = memory.get();
            batch.reset();
            let (limit, before) = (m.gpu.limit(), test_gpu::queued(Migrates::GPU));
            limit.store(before, Ordering::SeqCst);
            let one = Migrates::big_pages(&[5]);
            assert_eq!(Migrates::gpu_faults(m.tree, 0, &one, Some(&mut *batch)), BlockServiced::AllMapped);
            assert_eq!((batch.n_maps, test_gpu::queued(Migrates::GPU)), (1, before + 1));
            let closed = AtomicBool::new(false);
            let early = std::thread::scope(|s| {
                s.spawn(|| {
                    let at = Migrates::at(0) + 5 * PAGE_64K;
                    close_range(&mut ManagedWrite::lock(), Migrates::OWNER, at, at + PAGE_64K);
                    closed.store(true, Ordering::SeqCst);
                });
                std::thread::sleep(core::time::Duration::from_millis(50));
                let early = closed.load(Ordering::SeqCst);
                if lost {
                    test_gpu::lose(Migrates::GPU);
                } else {
                    limit.store(u64::MAX, Ordering::SeqCst);
                }
                early
            });
            assert!(!early, "closed while the copy ran");
            let state = m.with_block(0, |b, s5| {
                let r = &s5.residency;
                (b.flags() & BLOCK_LEAKED != 0, r.vram_chunk.is_some(), r.last_ce_payload == 0)
            });
            // a copy that may never have finished: the chunk is quarantined, the block's memory never freed
            assert_eq!(state, if lost { (true, false, false) } else { (false, true, true) });
            if !lost {
                m.to_cpu(0);
                assert!(m.chunk(0).is_none());
                assert_eq!(finish_fault_batch_maps(Migrates::GPU, batch, 0), Ok(()));
                assert_eq!((batch.n_maps, m.marks(0)), (0, PageMask::empty()));
            }
        }
    }

    /// A block that had 64 KiB PTEs has a table, but not the one for the PTEs of a queued fault. That one is made ahead
    /// too. Were there no memory for it when the PTEs are written, the pages would have marks but no PTEs.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_queued_fault_gets_its_4k_table_beside_a_64k_table() {
        let m = Migrates::touched(1, 1000);
        let mut memory = migrate_window().unwrap();
        let batch = memory.get();
        batch.reset();
        let tables = |make: bool| {
            let mut g = PtGuard::lock();
            let tree = tree_at(&mut g, m.tree).unwrap();
            let (p0, i0) = tree.pde0_of(Migrates::at(0)).unwrap();
            if make {
                assert!(tree.find_or_alloc_big_child(p0, i0).is_some());
            }
            (tree.find_big_child(p0, i0).is_some(), tree.find_child(p0, i0).is_some())
        };
        assert_eq!((tables(true), m.slot(0)), ((true, false), mm::SlotState::Table));
        let one = Migrates::big_pages(&[5]);
        let served = Migrates::gpu_faults(m.tree, 0, &one, Some(&mut *batch));
        assert_eq!((served, batch.n_maps, tables(false)), (BlockServiced::AllMapped, 1, (true, true)));
        assert_eq!(finish_fault_batch_maps(Migrates::GPU, batch, 0), Ok(()));
        assert_eq!(m.moved(0), (vec![PAGE_64K], one));
    }

    /// Without memory for its page table a fault is refused at once, as without a batch. When the PTEs of a batch are
    /// written, an error would end the service for all of its faults.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_fault_without_memory_for_its_page_table_is_not_queued() {
        let m = Migrates::touched(1, 1000);
        let mut memory = migrate_window().unwrap();
        let batch = memory.get();
        batch.reset();
        let one = Migrates::big_pages(&[5]);
        let mut fault = || (Migrates::gpu_faults(m.tree, 0, &one, Some(&mut *batch)), batch.n_maps);
        let oom = tests::PtAllocOomGuard::enable();
        assert_eq!(fault(), (BlockServiced::FallbackPerFault, 0));
        drop(oom);
        // the copy is there already
        assert_eq!(fault(), (BlockServiced::AllMapped, 0));
        assert_eq!(m.moved(0), (vec![PAGE_64K], one));
    }

    /// An invalidate that did not complete, although the channel lives on, is not forgotten: the block is mapped, but
    /// the GPU may not know. The next fault on it brings one of the whole VA space, and so does each one until an ioctl
    /// has made up for it.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_fault_after_a_lost_invalidate_brings_another_one() {
        for batched in [true, false] {
            let m = Migrates::up(&[4], 1000, 1000);
            m.fill_pool();
            let mut memory = migrate_window().unwrap();
            let batch = memory.get();
            batch.reset();
            let one = Migrates::big_pages(&[5]);
            // the push refuses a root that is not aligned
            let root = |root: Option<u64>| {
                let mut g = PtGuard::lock();
                let tree = tree_at(&mut g, m.tree).unwrap();
                let old = tree.root_phys;
                tree.root_phys = root.unwrap_or(old);
                (old, tree.tlb_rollback_pending)
            };
            let good = root(None).0;
            root(Some(good + 8));
            if batched {
                let served = Migrates::gpu_faults(m.tree, 1, &one, Some(&mut *batch));
                assert_eq!((served, root(None).1), (BlockServiced::AllMapped, false));
                assert_eq!(finish_fault_batch_maps(Migrates::GPU, batch, 0), Ok(()));
                assert!(batch.push_invals(Migrates::GPU, None).is_err());
            } else {
                assert!(matches!(Migrates::gpu_faults(m.tree, 1, &one, None), BlockServiced::Failed(_)));
            }
            assert_eq!((root(Some(good)).1, batch.n_inval_pdbs), (true, 0));
            m.gpu.take_ops();
            for block in [1, 2] {
                assert_eq!(Migrates::gpu_faults(m.tree, block, &one, Some(&mut *batch)), BlockServiced::AllMapped);
                assert_eq!(finish_fault_batch_maps(Migrates::GPU, batch, 0), Ok(()));
                assert_eq!(batch.push_invals(Migrates::GPU, None), Ok(true));
                assert!(m.gpu.take_ops().contains(&Op::Invalidate), "{block}");
            }
            // an ioctl made up for it
            tree_at(&mut PtGuard::lock(), m.tree).unwrap().tlb_rollback_pending = false;
            assert_eq!(Migrates::gpu_faults(m.tree, 1, &one, Some(&mut *batch)), BlockServiced::AllMapped);
            assert_eq!(batch.push_invals(Migrates::GPU, None), Ok(false));
        }
    }

    /// Memory that is nowhere yet and shall be on the GPU is there whole after the first fault, as in stock
    /// (uvm_perf_prefetch.c:399-406). Without that advice 64 KiB are cleared.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn the_first_fault_on_untouched_memory_clears_what_the_advice_says() {
        let m = Migrates::up(&[2], 1000, 1000);
        m.fill_pool();
        m.with_block(1, |_, s5| s5.policy.preferred_location = Some(ProcessorId::Gpu(0)));
        for (block, pages) in [(0, Migrates::big_pages(&[0])), (1, FULL)] {
            assert_eq!(Migrates::gpu_fault(m.tree, block, None), BlockServiced::AllMapped);
            assert_eq!(m.moved(block), (vec![], pages));
        }
    }

    /// SET_ACCESSED_BY maps what is there and moves nothing.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn accessed_by_queues_no_copy() {
        let m = Migrates::touched(3, 1000);
        m.gpu.take_ops();
        let mut backend = KernelUvmBackend::default();
        let gpu = u64::from(Migrates::GPU);
        let map = || backend.managed_map_accessed_by(gpu, Migrates::BASE, 3 * PAGE_2M);
        assert_eq!(unsafe { with_rmapi_lock(map) }.unwrap(), status::OK);
        let ops = m.gpu.take_ops();
        assert_eq!(ops.iter().filter(|op| **op == Op::Invalidate).count(), 3);
        assert_eq!((ops.len(), m.local()), (6, vec![]));
        assert!((0..3).all(|block| m.slot(block) != mm::SlotState::Empty && m.chunk(block).is_none()));
    }

    #[test]
    fn map_range_rejects_zero_unaligned_and_overflow_bounds() {
        const OWNER: usize = 0xdead_beef_2000;
        let mut w = ManagedWrite::lock();
        // Zero length and unaligned base/length.
        assert_eq!(
            map_range(&mut w, OWNER, ptr::null_mut(), 0x1000_0000, 0, true),
            status::INVALID_ARGUMENT
        );
        assert_eq!(
            map_range(&mut w, OWNER, ptr::null_mut(), 0x1000_0001, PAGE_4K, true),
            status::INVALID_ARGUMENT
        );
        assert_eq!(
            map_range(&mut w, OWNER, ptr::null_mut(), 0x1000_0000, PAGE_4K + 1, true),
            status::INVALID_ARGUMENT
        );
        // base + length overflow.
        assert_eq!(
            map_range(&mut w, OWNER, ptr::null_mut(), u64::MAX - 0xfff, 2 * PAGE_4K, true),
            status::INVALID_ARGUMENT
        );
        assert_eq!(
            map_range(
                &mut w,
                OWNER,
                ptr::null_mut(),
                u64::MAX - (1 << 21) + 1,
                1 << 30,
                true,
            ),
            status::INVALID_ARGUMENT
        );
        // Exceeds u32 page-count limit (> RANGE_MAX_PAGES * 4 KiB).
        assert_eq!(
            map_range(
                &mut w,
                OWNER,
                ptr::null_mut(),
                0x20_0000,
                (u64::from(u32::MAX) + 1) * PAGE_4K,
                true,
            ),
            status::NO_MEMORY
        );
        drop(w);

        // geometry() guards against zero-page and overflowing ManagedRange records.
        let mut r = ManagedRange::empty();
        r.base = 0x20_0000;
        r.pages = 0;
        assert!(geometry(&r).is_none());
        r.base = u64::MAX - 0xfff;
        r.pages = 2;
        assert!(geometry(&r).is_none());
    }

    #[test]
    fn s6_counters_advance_dedups_unchanged_cumulative_snapshots() {
        let last: [AtomicU64; 5] = [
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
        ];
        // Initial all-zero counters must not emit `pr_info`.
        assert!(!s6_counters_advance(&last, [0, 0, 0, 0, 0]));

        // First thrash_detected advance (0 -> 4) logs once.
        assert!(s6_counters_advance(&last, [0, 0, 0, 4, 0]));

        // 200 subsequent UVM file closes with unchanged cumulative counters must NOT spam `pr_info`.
        for _ in 0..200 {
            assert!(!s6_counters_advance(&last, [0, 0, 0, 4, 0]));
        }

        // Stale/older snapshot cannot regress the high-water mark or trigger a log.
        assert!(!s6_counters_advance(&last, [0, 0, 0, 2, 0]));
        assert_eq!(last[3].load(Ordering::Relaxed), 4);

        // Advancing another counter (evictions 0 -> 2) triggers `pr_info` once, then quiets again.
        assert!(s6_counters_advance(&last, [2, 0, 0, 4, 0]));
        assert!(!s6_counters_advance(&last, [2, 0, 0, 4, 0]));
        assert_eq!(last[0].load(Ordering::Relaxed), 2);
        assert_eq!(last[3].load(Ordering::Relaxed), 4);
    }

    #[cfg(not(nv_rs_edu_guest))]
    unsafe extern "C" {
        fn nv_rs_test_vram_refill_kicks_reset();
        fn nv_rs_test_vram_refill_kicks_now() -> u32;
        fn nv_rs_test_vram_refill_kicks_deferred() -> u32;
    }

    /// What [`vram_refill_run`] did in one hold of the RM API node's lock.
    #[cfg(not(nv_rs_edu_guest))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Hold {
        /// Chunks it zeroed and put back into the pool, gave to RM, and got from RM.
        recycled: usize,
        freed: usize,
        granted: usize,
        /// The chunks in the pool afterwards.
        pool: usize,
        /// Waiting programs go first, because the work goes on.
        to_waiters: bool,
    }

    #[cfg(not(nv_rs_edu_guest))]
    const REFILL_GPU: u32 = 0x00e5;

    /// The refill work, as often as it queues itself, for a pool of `pool` chunks and the `freed` ones (GPU, number,
    /// quarantine). RM has more, from 1000 down, and `others` bytes that other programs freed are still to be zeroed.
    /// `between` runs after each hold, with the holds so far. Returns the holds and the chunks that are in the pool at
    /// the end, in the order it gives them out.
    #[cfg(not(nv_rs_edu_guest))]
    fn refill(
        pool: u32,
        freed: &[(u32, u32, bool)],
        others: u64,
        mut between: impl FnMut(&[Hold]) + 'static,
    ) -> (Vec<Hold>, Vec<u32>) {
        use crate::ga10x_scrub::tests::{managed_chunk, scrubs_end, with_test_ring};
        use nv_rs_core::rmapi::server::INTERNAL_CLIENT_UVM_VRAM;
        use std::rc::Rc;
        const POOL: u32 = 2000;

        let saved = (mode(), SYS_2M.load(Ordering::Relaxed));
        assert!(set_mode(4, 1));
        s5_module_exit();
        VRAM_LEFT.store(1000, Ordering::Relaxed);
        let holds = Rc::new(core::cell::RefCell::new(Vec::<Hold>::new()));
        // the holds after which a chunk was in no list; a panic in the unlock itself would end the process
        let lost = Rc::new(core::cell::Cell::new(0));
        // the others go first after every hold but the one that finds nothing more to do, and whoever stops the work does
        // not wait for more than 32 holds
        let mut polite = true;
        let engines = rmapi_node::lock_test_engine_pool();
        let rm = rmapi_node::test_rmapi_node();
        let node = rm.node;
        // SAFETY: the node lives until the end of this function, and nothing else uses it during a call.
        let memory = move || unsafe { &mut (*node).classes.memory };
        with_test_ring(REFILL_GPU, |g| {
            // the work's own scrubs end at once, those of the others never
            scrubs_end(g, 1 << 20);
            assert!(memory().arm_scrub(REFILL_GPU));
            assert!(others == 0 || memory().mark_scrubbing(REFILL_GPU, 1 << 40, others, 1 << 30));
            vram_pool_activate(REFILL_GPU);
            // managed memory for a full pool
            vram_pool(&mut VramPoolGuard::lock()).pool.add_range(128);
            for &(gpu, slab, quarantine) in freed {
                memory().insert(managed_chunk(gpu, slab)).expect("chunk");
                assert!(vram_pool(&mut VramPoolGuard::lock()).push_pending(gpu, slab, quarantine));
            }
            for slab in POOL..POOL + pool {
                memory().insert(managed_chunk(REFILL_GPU, slab)).expect("chunk");
                let chunk = mm::VramChunk::new(REFILL_GPU, slab, u64::from(slab) * PAGE_2M);
                vram_pool(&mut VramPoolGuard::lock()).pool.push_refilled(chunk).expect("room");
            }
            // the chunks RM has given to UVM and no block uses, the free ones of the pool, and what RM has left
            let counts = move || {
                let has = |slab: &u32| memory().find(INTERNAL_CLIENT_UVM_VRAM, *slab).is_some();
                let owned = (1..POOL + pool).filter(has).count();
                let left = VRAM_LEFT.load(Ordering::Relaxed) as u32;
                let mut g = VramPoolGuard::lock();
                let pool = &vram_pool(&mut g).pool;
                (owned - pool.in_use_count() as usize, pool.free_count(), left)
            };
            let (log, missed, mut before) = (holds.clone(), lost.clone(), counts());
            let watch = move |to_waiters| {
                for slab in VRAM_LEFT.load(Ordering::Relaxed) as u32..before.2 {
                    memory().insert(managed_chunk(REFILL_GPU, slab + 1)).expect("chunk");
                }
                let after = counts();
                let pending = vram_pool(&mut VramPoolGuard::lock()).pending_len as usize;
                missed.set(missed.get() + u32::from(after.0 != after.1 + pending));
                let granted = (before.2 - after.2) as usize;
                log.borrow_mut().push(Hold {
                    // the pool only gets smaller when it gives chunks to RM
                    recycled: after.1.saturating_sub(before.1 + granted),
                    freed: before.0 + granted - after.0,
                    granted,
                    pool: after.1,
                    to_waiters,
                });
                between(&log.borrow());
                before = counts();
            };
            rmapi_node::test_watch_node_unlocks(watch, || loop {
                unsafe { nv_rs_test_vram_refill_kicks_reset() };
                let run = holds.borrow().len();
                vram_refill_run();
                let holds = holds.borrow();
                let (last, before) = holds[run..].split_last().expect("a hold");
                let done = vram_pool(&mut VramPoolGuard::lock()).pending_len == 0;
                polite &= before.len() < 32;
                polite &= before.iter().all(|hold| hold.to_waiters) && (last.to_waiters || done);
                if unsafe { nv_rs_test_vram_refill_kicks_now() } == 0 || holds.len() > 1000 {
                    break;
                }
            });
        });
        drop((rm, engines));
        let mut order = Vec::new();
        while let Some(chunk) = vram_pool(&mut VramPoolGuard::lock()).pool.pop_chunk() {
            order.push(chunk.slab_id);
        }
        s5_module_exit();
        VRAM_LEFT.store(u64::MAX, Ordering::Relaxed);
        let _ = set_mode(saved.0, saved.1);
        let holds = holds.borrow().clone();
        assert_eq!((lost.get(), polite), (0, true), "{holds:?}");
        (holds, order)
    }

    /// The chunks `1..=n`, freed in this order.
    #[cfg(not(nv_rs_edu_guest))]
    fn freed(n: u32) -> Vec<(u32, u32, bool)> {
        (1..=n).map(|slab| (REFILL_GPU, slab, false)).collect()
    }

    /// Freed chunks come back into the pool one per hold, in the order they were freed, so no program waits for more
    /// than one. When the pool is full, RM gets the rest.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn the_refill_work_zeroes_one_chunk_per_hold() {
        let (holds, order) = refill(64, &freed(236), 0, |_| ());
        let done: Vec<_> = holds.iter().map(|hold| (hold.recycled, hold.freed)).collect();
        assert_eq!(done[..192], [(1, 0); 192]);
        assert_eq!(done[192..], [(0, 16), (0, 16), (0, 12)]);
        assert!(holds.iter().all(|hold| hold.granted == 0));
        assert_eq!(order[..192], Vec::from_iter(1..=192));
    }

    /// Where RM's lock was busy for long, the hold that comes in the end takes all chunks the pool wants.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn the_refill_work_takes_all_it_needs_after_a_long_wait_for_the_lock() {
        let (holds, _) = refill(0, &[], 0, |holds| rmapi_node::test_node_lock_busy(holds.len() == 2));
        let granted: Vec<_> = holds.iter().map(|hold| hold.granted).collect();
        assert_eq!(granted, [16, 16, 256 - 32]);
    }

    /// More chunks than one run gets through: the work goes on until the pool is full, not only until it is no longer
    /// low.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn the_refill_work_fills_the_pool_in_more_than_one_run() {
        let (holds, _) = refill(100, &freed(31), 0, |_| ());
        let (recycled, granted) = holds.split_at(31);
        assert!(recycled.iter().all(|hold| (hold.recycled, hold.granted) == (1, 0)));
        let granted: Vec<_> = granted.iter().map(|hold| (hold.recycled, hold.granted)).collect();
        assert_eq!(granted, [[(0, 16); 7].as_slice(), &[(0, 13)]].concat());
        assert_eq!(holds.last().map(|hold| hold.pool), Some(256));
    }

    /// Behind the scrubs of other programs nothing is zeroed, because that would wait for them. After the first chunk
    /// the run knows that.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn the_refill_work_only_frees_behind_other_scrubs() {
        let (holds, order) = refill(200, &freed(100), 2 * PAGE_2M, |_| ());
        let freed: Vec<_> = holds.iter().map(|hold| hold.freed).collect();
        assert_eq!(freed[..8], [1, 16, 16, 16, 16, 16, 16, 3]);
        assert!(freed[8..].iter().all(|n| *n == 0));
        assert!(holds.iter().all(|hold| hold.recycled == 0 && hold.granted <= 16), "{holds:?}");
        // no chunk from RM while others are left to free: the pool is not low
        assert!(holds[..7].iter().all(|hold| hold.granted == 0));
        assert_eq!((order.len(), order[0]), (256, 1000 - 55));
    }

    /// A pool that is low does not wait until everything is freed: programs that call RM all the time make that long.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn the_refill_work_feeds_a_low_pool_while_it_frees() {
        let (holds, _) = refill(100, &freed(400), 2 * PAGE_2M, |_| ());
        let first: Vec<_> = holds[..5].iter().map(|hold| (hold.freed, hold.granted)).collect();
        assert_eq!(first, [(1, 0), (16, 16), (16, 12), (16, 0), (16, 0)]);
        assert_eq!(holds.last().map(|hold| hold.pool), Some(256));
    }

    /// Programs that call RM all the time leave the work one hold per 0.8 ms, and GPU faults take 7 chunks meanwhile. One
    /// chunk per hold is not enough then, so a pool that runs empty gets chunks from RM.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn the_refill_work_keeps_up_with_faults_beside_busy_programs() {
        let missed = std::rc::Rc::new(core::cell::Cell::new(0));
        let faults = missed.clone();
        let (holds, _) = refill(127, &freed(500), 0, move |_| {
            let mut g = VramPoolGuard::lock();
            let st = vram_pool(&mut g);
            let served = (0..7).map_while(|_| st.pool.pop_chunk()).count();
            faults.set(faults.get() + 7 - served);
        });
        assert_eq!(missed.get(), 0, "{holds:?}");
        // nobody waits longer for that, and the freed chunks come back while they are enough
        assert!(holds.iter().all(|hold| hold.recycled * 16 + hold.freed <= 16 && hold.granted <= 16));
        assert_eq!(holds.iter().position(|hold| hold.recycled == 0), Some(11));
        assert!(holds.iter().all(|hold| hold.recycled == 0 || hold.granted == 0));
    }

    /// RM has no memory left: the work ends without a full pool, and a pool that is low starts it again.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn the_refill_work_ends_when_rm_has_no_memory() {
        let seen = std::rc::Rc::new(core::cell::RefCell::new(vec![]));
        let after = seen.clone();
        let (holds, _) = refill(100, &freed(1), 0, move |_| {
            VRAM_LEFT.store(0, Ordering::Relaxed);
            let mut g = VramPoolGuard::lock();
            let st = vram_pool(&mut g);
            after.borrow_mut().push((st.rm_oom, st.pool.try_arm_refill()));
        });
        // not a second time while it runs
        assert_eq!(*seen.borrow(), [(false, false), (true, true)], "{holds:?}");
    }

    /// RM had no memory left. That is over once it gets a freed chunk back, but not when the pool keeps the chunk.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn the_refill_work_notes_that_rm_has_memory_again() {
        let mut foreign_first = freed(2);
        foreign_first[0].0 = REFILL_GPU + 1;
        for (chunks, others, expected) in [
            (freed(20), 0, [[true; 5].as_slice(), &[false]].concat()),
            // a chunk that cannot be zeroed
            (foreign_first, 2 * PAGE_2M, vec![false]),
        ] {
            let seen = std::rc::Rc::new(core::cell::RefCell::new(vec![]));
            let after = seen.clone();
            let _ = refill(250, &chunks, others, move |holds| {
                let mut g = VramPoolGuard::lock();
                let st = vram_pool(&mut g);
                match holds.len() {
                    1 => st.rm_oom = true,
                    _ if holds.iter().all(|hold| hold.granted == 0) => after.borrow_mut().push(st.rm_oom),
                    _ => {}
                }
            });
            assert_eq!(*seen.borrow(), expected);
        }
    }

    /// The last release of the GPU and the end of its session run while the refill work lets others go first. They find
    /// every chunk, and nothing is left for the work to do.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn the_refill_work_ends_when_the_pool_goes_between_two_holds() {
        for (others, end) in [
            (0, vram_pool_last_release as fn(u32)),
            (0, |gpu| s5_session_stop(gpu, true)),
            (2 * PAGE_2M, vram_pool_last_release),
            (2 * PAGE_2M, |gpu| s5_session_stop(gpu, true)),
        ] {
            let (holds, order) = refill(100, &freed(300), others, move |holds| {
                if holds.len() == 5 {
                    let _rm = unsafe { rmapi_node::RmapiNodeLockGuard::acquire() };
                    end(REFILL_GPU);
                }
            });
            let after = Hold { recycled: 0, freed: 0, granted: 0, pool: 0, to_waiters: false };
            assert_eq!((holds.len(), holds[5]), (6, after));
            assert_eq!(order, []);
        }
    }

    /// A chunk the GPU may still write to never comes back, and one of another GPU does not go into this pool. Neither
    /// takes chunks along that the pool could use.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn the_refill_work_recycles_no_quarantined_or_foreign_chunk() {
        let mut chunks = freed(20);
        (chunks[1].2, chunks[2].0) = (true, REFILL_GPU + 1);
        let (holds, order) = refill(64, &chunks, 0, |_| ());
        let done: Vec<_> = holds[..4].iter().map(|hold| (hold.recycled, hold.freed)).collect();
        assert_eq!(done, [(1, 0), (0, 1), (0, 1), (1, 0)]);
        assert_eq!(order[..18], [1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]);
        assert_eq!(order.len(), 256);
    }

    /// The copy channel dies while a chunk is zeroed: the GPU may still write to that chunk, so it goes neither into the
    /// pool nor back to RM.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_chunk_zeroed_for_an_invalid_pool_is_quarantined() {
        let quarantined = S5_QUARANTINED.load(Ordering::Relaxed);
        let result = std::rc::Rc::new(core::cell::Cell::new(None));
        let seen = result.clone();
        let (_, order) = refill(64, &freed(5), 0, move |holds| {
            if holds.len() == 1 {
                let _rm = unsafe { rmapi_node::RmapiNodeLockGuard::acquire() };
                let next = vram_pool(&mut VramPoolGuard::lock()).pop_pending();
                vram_pool_quarantine_all(REFILL_GPU);
                seen.set(next.map(|(gpu, slab, _)| unsafe { recycle_chunk_locked(gpu, slab, &mut [0]) }));
            }
        });
        assert_eq!((result.get(), order), (Some((true, false)), vec![]));
        // the 65 that were in the pool, and this one
        assert_eq!(S5_QUARANTINED.load(Ordering::Relaxed) - quarantined, 66);
    }

    /// The managed memory went a while ago: RM gets the chunks back that are too many, 16 per hold, and those freed before
    /// go to RM as well. New managed memory before the end stops that, and the pool fills up again.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn the_refill_work_empties_a_pool_that_is_too_full() {
        for back in [None, Some(3)] {
            let (holds, order) = refill(200, &freed(20), 2 * PAGE_2M, move |holds| {
                let mut g = VramPoolGuard::lock();
                let pool = &mut vram_pool(&mut g).pool;
                match holds.len() {
                    1 => pool.drop_range(128, 0),
                    n if Some(n) == back => pool.add_range(128),
                    _ => {}
                }
            });
            let done: Vec<_> = holds.iter().map(|hold| (hold.recycled, hold.freed, hold.pool)).collect();
            assert_eq!(done[..3], [(0, 1, 200), (0, 16, 200), (0, 16, 187)], "{holds:?}");
            assert_eq!(order.len(), if back.is_some() { 256 } else { 16 });
            assert_eq!(holds.iter().any(|hold| hold.granted > 0), back.is_some());
        }
    }

    /// A GPU gets only a few chunks for GPU faults. More come with managed memory, from its mmap on, and RM gets them back
    /// some time after it went.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn the_vram_pool_grows_and_shrinks_with_managed_memory() {
        const OWNER: usize = 0xdead_beef_9000;
        const BASE: u64 = 0x7fbd_c000_0000;
        let saved = (mode(), SYS_2M.load(Ordering::Relaxed));
        assert!(set_mode(4, 1));
        s5_module_exit();
        VRAM_LEFT.store(1000, Ordering::Relaxed);
        let kicks = || unsafe {
            let n = (nv_rs_test_vram_refill_kicks_now(), nv_rs_test_vram_refill_kicks_deferred());
            nv_rs_test_vram_refill_kicks_reset();
            n
        };
        let free = || vram_pool(&mut VramPoolGuard::lock()).pool.free_count();
        // the range `n` of `blocks` blocks
        let at = |n: u64| BASE + n * 1000 * PAGE_2M;
        let map = |n, blocks: u64| {
            let mut w = ManagedWrite::lock();
            let st = map_range(&mut w, OWNER, ptr::null_mut(), at(n), blocks * PAGE_2M, true);
            assert_eq!(st, status::OK);
        };
        let unmap = |n, blocks: u64| {
            close_range(&mut ManagedWrite::lock(), OWNER, at(n), at(n) + blocks * PAGE_2M);
        };
        let _ = kicks();

        // the registration of the GPU
        vram_pool_activate(REFILL_GPU);
        unsafe { with_rmapi_lock(|| vram_pool_prefill_locked(REFILL_GPU, usize::MAX)) };
        assert_eq!((kicks(), free()), ((1, 0), 8));
        vram_refill_run();
        assert_eq!((kicks(), free()), ((0, 0), 16));

        // little managed memory, and what can never be in video memory, need no more
        map(0, 4);
        assert!(set_mode(2, 1));
        map(1, 200);
        assert!(set_mode(4, 1));
        assert_eq!(kicks(), (0, 0));
        unmap(1, 200);
        assert_eq!(kicks(), (0, 0));
        map(1, 100);
        assert_eq!(kicks(), (1, 0));
        // once is enough
        map(2, 100);
        assert_eq!(kicks(), (0, 0));
        vram_refill_run();
        assert_eq!((kicks(), free()), ((0, 0), 256));

        // the last page of a range counts, not the first
        unmap(1, 99);
        unmap(2, 100);
        assert_eq!(kicks(), (0, 1));
        // the work comes back until the time is up
        vram_refill_run();
        assert_eq!((kicks(), free()), ((0, 1), 256));
        // the excess is as old as can be
        let up = || {
            let mut g = VramPoolGuard::lock();
            let pool = &mut vram_pool(&mut g).pool;
            pool.add_range(128);
            pool.drop_range(128, 0);
        };
        up();
        vram_refill_run();
        assert_eq!((kicks(), free()), ((0, 0), 2 * 104));
        unmap(1, 100);
        up();
        vram_refill_run();
        assert_eq!((kicks(), free()), ((0, 1), 16));
        unmap(0, 4);
        assert_eq!(kicks(), (0, 0));

        // managed memory from before the GPU was registered
        vram_pool_last_release(REFILL_GPU);
        assert_eq!(free(), 0);
        map(0, 100);
        assert_eq!(kicks(), (0, 0));
        vram_pool_activate(REFILL_GPU);
        assert_eq!(kicks(), (1, 0));
        vram_refill_run();
        assert_eq!(free(), 200);
        // the file is closed
        super::super::free_managed_ranges_for_owner(OWNER, true);
        assert_eq!(kicks(), (0, 1));
        up();
        vram_refill_run();
        assert_eq!(free(), 16);

        s5_module_exit();
        VRAM_LEFT.store(u64::MAX, Ordering::Relaxed);
        let _ = set_mode(saved.0, saved.1);
    }

    /// RM had no memory left, so a block takes the chunk of another one. RM is asked again meanwhile, but not at once and
    /// not where UVM has as much as it may have.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn an_eviction_asks_rm_again_later() {
        for (cap, expected) in [(1000, 1), (0, 0)] {
            let m = Migrates::touched(4, 1000);
            assert_eq!(m.migrate(0, 4), Some(status::OK));
            Migrates::leave_chunks(0);
            {
                let mut g = VramPoolGuard::lock();
                let st = vram_pool(&mut g);
                st.pool.set_vram_cap_mb(cap * mm::VRAM_CHUNK_MB);
                st.rm_oom = true;
            }
            unsafe { nv_rs_test_vram_refill_kicks_reset() };
            let evict = |r: &ManagedRead, _: &ManagedRange| {
                try_evict_for_gpu(r, Migrates::GPU, Migrates::OWNER, u64::MAX)
            };
            let EvictAttempt::Reclaimed(chunk) = Migrates::with_range(evict) else {
                panic!("nothing evicted");
            };
            let kicks = unsafe {
                (nv_rs_test_vram_refill_kicks_now(), nv_rs_test_vram_refill_kicks_deferred())
            };
            assert_eq!(kicks, (0, expected));
            release_or_quarantine_vram_chunk(chunk, FlushOutcome::Done);
        }
    }

    /// A GPU fault that finds the pool empty waits for the refill work, as in stock for PMA: it is replayed, and its block
    /// stays as it is. If that takes too long, blocks go to system memory until one gets a chunk again. Without memory in RM
    /// nothing waits.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_gpu_fault_waits_for_a_chunk_before_it_takes_system_memory() {
        let m = Migrates::touched(7, 1000);
        let first = S5_POOL_EMPTY_FALLBACKS.load(Ordering::Relaxed);
        let fallbacks = || S5_POOL_EMPTY_FALLBACKS.load(Ordering::Relaxed) - first;
        // whether the block has PTEs after the fault
        let fault = |block| {
            assert_eq!(Migrates::gpu_faults(m.tree, block, &FULL, None), BlockServiced::AllMapped);
            Migrates::mapped(m.tree, block)
        };
        let empty = || {
            Migrates::leave_chunks(0);
            vram_pool(&mut VramPoolGuard::lock()).pool.finish_refill();
            unsafe { nv_rs_test_vram_refill_kicks_reset() };
        };
        empty();
        assert_eq!([fault(0), fault(0), fault(1)], [false; 3]);
        // the refill work was asked for once
        assert_eq!(unsafe { nv_rs_test_vram_refill_kicks_now() }, 1);
        for block in 0..2 {
            assert!(m.with_block(block, |_, s5| s5.residency.cpu_mapped.is_full()));
        }
        m.fill_pool();
        assert_eq!(([fault(0), fault(1)], m.local()), ([true; 2], vec![0, 1]));

        empty();
        assert!(!fault(2));
        vram_pool(&mut VramPoolGuard::lock()).dry_since_ns -= VRAM_WAIT_NS;
        assert_eq!(([fault(2), fault(3)], fallbacks(), m.local()), ([true; 2], 2, vec![0, 1]));
        m.fill_pool();
        assert_eq!((fault(4), m.local()), (true, vec![0, 1, 4]));
        empty();
        assert!(!fault(5), "the time begins again");
        let waited_long = |rm_oom| {
            let mut g = VramPoolGuard::lock();
            let st = vram_pool(&mut g);
            (st.dry_since_ns, st.rm_oom) = (st.dry_since_ns.saturating_sub(VRAM_WAIT_NS), rm_oom);
        };
        waited_long(true);
        assert_eq!((fault(5), fault(6), fallbacks()), (true, true, 2), "blocks are evicted");
        // that was the end of the wait: with memory in RM again the next fault waits from now on
        waited_long(false);
        assert_eq!((fault(0), fallbacks()), (false, 2));
    }

    /// The stop of a channel waits for its kernels with the RM API node's lock, which the refill work needs. So the faults
    /// of that program take system memory at once. Those of other programs wait for the refill work as ever, and so do
    /// its own once the stop is over.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_fault_does_not_wait_for_a_chunk_while_its_channel_is_stopped() {
        let m = Migrates::touched(3, 1000);
        let first = S5_POOL_EMPTY_FALLBACKS.load(Ordering::Relaxed);
        let fallbacks = || S5_POOL_EMPTY_FALLBACKS.load(Ordering::Relaxed) - first;
        let fault = |block| {
            assert_eq!(Migrates::gpu_faults(m.tree, block, &FULL, None), BlockServiced::AllMapped);
            Migrates::mapped(m.tree, block)
        };
        Migrates::leave_chunks(0);
        {
            let _other = ChannelStopGuard::new(Migrates::OWNER + 1);
            assert_eq!((fault(0), fallbacks()), (false, 0));
        }
        {
            let _own = ChannelStopGuard::new(Migrates::OWNER);
            assert_eq!(([fault(0), fault(1)], fallbacks(), m.local()), ([true; 2], 2, vec![]));
        }
        assert_eq!((fault(2), fallbacks()), (false, 2));
    }

    /// A chunk that a block gives up can wait, but not if the pool runs low.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn a_pool_that_runs_low_gets_a_freed_chunk_at_once() {
        let m = Migrates::touched(1, 1000);
        m.fill_pool();
        let used = [(); 4].map(|()| vram_pool(&mut VramPoolGuard::lock()).pool.pop_chunk().unwrap());
        m.fill_pool();
        // the run that `vram_pool_activate` asked for
        vram_pool(&mut VramPoolGuard::lock()).pool.finish_refill();
        unsafe { nv_rs_test_vram_refill_kicks_reset() };
        let release = |chunk| {
            release_or_quarantine_vram_chunk(chunk, FlushOutcome::Done);
            unsafe { (nv_rs_test_vram_refill_kicks_now(), nv_rs_test_vram_refill_kicks_deferred()) }
        };
        let low = vram_pool(&mut VramPoolGuard::lock()).pool.low_water();
        assert_eq!(release(used[0]), (0, 1));
        Migrates::leave_chunks(low - 1);
        // once is enough
        assert_eq!([release(used[1]), release(used[2])], [(1, 1), (1, 2)]);
        // the pool belongs to another GPU
        {
            let mut g = VramPoolGuard::lock();
            let st = vram_pool(&mut g);
            st.pool.finish_refill();
            st.gpu_id = Migrates::GPU + 1;
        }
        assert_eq!(release(used[3]), (1, 3));
        vram_pool(&mut VramPoolGuard::lock()).gpu_id = Migrates::GPU;
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn vram_free_drain_defers_normal_releases_expedites_quarantine_and_pressure_and_drains_on_oom() {
        s5_module_exit();
        assert!(ensure_pending_buf());
        {
            let mut g = VramPoolGuard::lock();
            let st = vram_pool(&mut g);
            st.gpu_id = 7;
            st.pool.init_in_place(4096);
            st.active = true;
            st.rm_oom = true;
        }
        for id in 100..108 {
            let chunk = mm::VramChunk::new(7, id, u64::from(id) * PAGE_2M);
            vram_pool(&mut VramPoolGuard::lock()).pool.push_refilled(chunk).expect("room");
        }
        unsafe { nv_rs_test_vram_refill_kicks_reset() };

        // 1) Normal ReleaseToRm below pressure threshold uses deferred kick ONLY, as long as the pool has enough.
        release_or_quarantine_vram_chunk(mm::VramChunk::new(7, 11, 0x20_0000), FlushOutcome::Done);
        assert_eq!(unsafe { nv_rs_test_vram_refill_kicks_deferred() }, 1);
        assert_eq!(unsafe { nv_rs_test_vram_refill_kicks_now() }, 0);

        // 2) QuarantineForever (FlushOutcome::Failed) always expedites immediately.
        release_or_quarantine_vram_chunk(mm::VramChunk::new(7, 22, 0x40_0000), FlushOutcome::Failed);
        assert_eq!(unsafe { nv_rs_test_vram_refill_kicks_deferred() }, 1);
        assert_eq!(unsafe { nv_rs_test_vram_refill_kicks_now() }, 1);

        // 3) Enqueue another GPU's slab, then drain gpu 7 for OOM: only gpu 7 pops in FIFO order,
        // preserving quarantine flags, leaving gpu 9 intact, and clearing rm_oom on gpu 7 only.
        {
            let mut g = VramPoolGuard::lock();
            let st = vram_pool(&mut g);
            assert!(st.push_pending(9, 99, false));
            assert!(st.push_pending(7, 33, false));
        }
        let mut batch = [(0u32, false); 2];
        assert_eq!(drain_pending_for_oom(7, &mut batch), 2);
        assert_eq!(batch, [(11, false), (22, true)]);
        assert_eq!(drain_pending_for_oom(7, &mut batch), 1);
        assert_eq!(batch[0], (33, false));
        assert_eq!(drain_pending_for_oom(7, &mut batch), 0);

        note_pending_released_for_oom(9); // wrong GPU leaves gpu 7 rm_oom set
        {
            let mut g = VramPoolGuard::lock();
            assert!(vram_pool(&mut g).rm_oom);
        }
        note_pending_released_for_oom(7);
        {
            let mut g = VramPoolGuard::lock();
            assert!(!vram_pool(&mut g).rm_oom);
        }
        // The free chunks of the pool are for an allocation that finds no memory, the lowest first, but only if there are
        // enough. RM has none left then.
        while vram_pool(&mut VramPoolGuard::lock()).pool.take_free().is_some() {}
        for id in [3u32, 1, 2] {
            let chunk = mm::VramChunk::new(7, id, u64::from(id) * PAGE_2M);
            vram_pool(&mut VramPoolGuard::lock()).pool.push_refilled(chunk).expect("room");
        }
        assert_eq!(take_free_for_oom(9, 1, &mut batch), 0);
        assert_eq!(take_free_for_oom(7, 4, &mut batch), 0);
        assert!(!vram_pool(&mut VramPoolGuard::lock()).rm_oom);
        assert_eq!(take_free_for_oom(7, 3, &mut batch), 2);
        assert_eq!(batch, [(1, false), (2, false)]);
        assert_eq!(take_free_for_oom(7, 1, &mut batch), 1);
        assert_eq!((batch[0], take_free_for_oom(7, 1, &mut batch)), ((3, false), 0));
        // If that did not help, or a program frees memory, the refill work asks RM at once. Until it got a chunk, blocks
        // are still evicted for others.
        unsafe { nv_rs_test_vram_refill_kicks_reset() };
        for (gpu, kicks) in [(9, 0), (7, 1), (7, 1)] {
            note_video_free(gpu);
            let mut g = VramPoolGuard::lock();
            let st = vram_pool(&mut g);
            assert_eq!((st.rm_oom, st.pool.in_use_count()), (true, 0));
            assert_eq!(unsafe { nv_rs_test_vram_refill_kicks_now() }, kicks);
        }
        // RM is not short of memory: nothing was refused
        {
            let mut g = VramPoolGuard::lock();
            let st = vram_pool(&mut g);
            st.rm_oom = false;
            st.pool.finish_refill();
        }
        note_video_free(7);
        assert_eq!(unsafe { nv_rs_test_vram_refill_kicks_now() }, 1);

        // gpu 9 entry survived untouched.
        assert_eq!(drain_pending_for_oom(9, &mut batch), 1);
        assert_eq!(batch[0], (99, false));

        // 4) Ring pressure (>= PENDING_PRESSURE_THRESHOLD) escalates normal ReleaseToRm to immediate kick.
        unsafe { nv_rs_test_vram_refill_kicks_reset() };
        {
            let mut g = VramPoolGuard::lock();
            let st = vram_pool(&mut g);
            for i in 0..(PENDING_PRESSURE_THRESHOLD - 1) {
                assert!(st.push_pending(7, i as u32 + 100, false));
            }
        }
        release_or_quarantine_vram_chunk(mm::VramChunk::new(7, 7777, 0x60_0000), FlushOutcome::Done);
        assert_eq!(unsafe { nv_rs_test_vram_refill_kicks_now() }, 1);
        assert_eq!(unsafe { nv_rs_test_vram_refill_kicks_deferred() }, 0);

        s5_module_exit();
    }
}
