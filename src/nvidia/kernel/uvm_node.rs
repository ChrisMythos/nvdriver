//! Kernel FFI for `/dev/nvidia-rs-uvm` (`kernel-open/nvidia/uvm_node.c`),
//! wrapping `nv_rs_core::uvm::va_space::KernelFile` and a 5-level GV100 sysmem
//! GPU page-table walker (`SysmemPageTree`).
use crate::kernel_vec::KernelVec;
#[cfg(not(nv_rs_edu_guest))]
use crate::rmapi_node;
/// The QEMU EDU guest has no GPU: its RM API node finds nothing and every invalidate succeeds.
#[cfg(nv_rs_edu_guest)]
#[path = "uvm_guest_rmapi.rs"]
mod rmapi_node;
use core::ffi::c_void;
use core::sync::atomic::{AtomicU32, Ordering};
use core::{mem, ptr, slice};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::gsp_client::PteUpdate;
use nv_rs_core::gpu::uvm_channel::{self, InvalidateRoute, Pushed};
use nv_rs_core::uvm::gpu_ops::Unavailable;
use nv_rs_core::uvm::ioctl::{self, ClientAbi, MappingAttributes};
use nv_rs_core::uvm::managed::{NoMemory, SlotState, WindowTables};
use nv_rs_core::uvm::mmu_v2;
use nv_rs_core::uvm::replayable_faults::{CoalescedFault, FaultMapResult, FaultPageMapper};
use nv_rs_core::uvm::status;
use nv_rs_core::uvm::va_space::{
    Backend, ChannelInfo, ChannelResource, Environment, GpuProperties, KernelFile, Protection,
    RmUserObject, Vma,
};

unsafe extern "C" {
    fn nv_rs_uvm_dev_get(gpu_id: u32) -> *mut c_void;
    fn nv_rs_uvm_dev_put(dev_ptr: *mut c_void);
    fn nv_rs_uvm_alloc_pt_page_for_dev(
        dev_ptr: *mut c_void,
        dma_out: *mut u64,
        cpu_out: *mut *mut c_void,
    ) -> i32;
    fn nv_rs_uvm_free_pt_page_for_dev(dev_ptr: *mut c_void, cpu_ptr: *mut c_void, dma_addr: u64);
    fn nv_rs_uvm_alloc_pt_page(phys_out: *mut u64, cpu_out: *mut *mut c_void) -> i32;
    fn nv_rs_uvm_free_pt_page(cpu_ptr: *mut c_void);
    fn nv_rs_uvm_cpu_to_dma(gpu_id: u32, cpu_ptr: *mut c_void) -> u64;
    fn nv_rs_uvm_fault_poll_start();
    fn nv_rs_uvm_write64(cpu_ptr: *mut c_void, offset: u32, val: u64);
    fn nv_rs_uvm_read64(cpu_ptr: *const c_void, offset: u32) -> u64;
    fn nv_rs_uvm_write32(cpu_ptr: *mut c_void, offset: u32, val: u32);
    fn nv_rs_uvm_insert_page(vma: *mut c_void, addr: u64, cpu_ptr: *mut c_void) -> i32;
    fn nv_rs_uvm_kvzalloc(size: usize) -> *mut c_void;
    fn nv_rs_uvm_kvfree(ptr: *mut c_void);
    fn nv_rs_uvm_page_nid(cpu_ptr: *mut c_void) -> i32;
    fn nv_rs_uvm_nr_node_ids() -> u32;
    fn nv_rs_uvm_vma_mapping(vma: *mut c_void) -> *mut c_void;
    fn nv_rs_uvm_vram_pool_lock_acquire();
    fn nv_rs_uvm_vram_pool_lock_release();
    fn nv_rs_uvm_r620_vram_refill_stop();
    fn nv_rs_rmapi_os_pages_dma(gpu_id: u32, token: u64, first: u64, count: u32, dma_out: *mut u64)
        -> u32;
}

const MAX_RANGES: usize = 4096;

/// `map_external` for system memory in page-table runs: per 4 KiB page table (2 MiB of VA) one walk to the leaf
/// table and one `nv_rs_rmapi_os_pages_dma` call for its up to 512 pages, then exactly the PTEs `map_page_4k_kind`
/// would write one by one. Stock UVM also writes an external range's PTEs a page-table range at a time
/// (uvm_map_external.c:286-345, map_rm_pt_range). `None`: no buffer for the DMA addresses, map page by page.
#[allow(clippy::too_many_arguments)]
fn map_sysmem_runs(
    tree: &mut SysmemPageTree,
    base: u64,
    length: u64,
    start_page: u64,
    token: u64,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> Option<NvStatus> {
    const RUN: u64 = PAGE_2M / PAGE_4K;
    let buf = unsafe { nv_rs_uvm_kvzalloc(RUN as usize * 8) }.cast::<u64>();
    if buf.is_null() {
        return None;
    }
    // what write_pte_4k applies per PTE (gsp_route::ga10x_kind), decided once for the whole range
    #[cfg(not(nv_rs_edu_guest))]
    let gsp_kind =
        crate::gsp_route::ga10x_gpu(tree.gpu_id) || crate::gsp_client::is_gsp_client(tree.gpu_id);
    let mut cur = 0u64;
    let mut st = status::OK;
    while cur < length {
        let va = base + cur;
        let n = ((PAGE_2M - (va & (PAGE_2M - 1))) / PAGE_4K).min((length - cur).div_ceil(PAGE_4K));
        let Some((pt_cpu, first)) = tree.pte_slot_4k(va) else {
            st = status::NO_MEMORY;
            break;
        };
        let page = start_page + cur / PAGE_4K;
        // n <= RUN entries, all in this page table
        if unsafe { nv_rs_rmapi_os_pages_dma(tree.gpu_id, token, page, n as u32, buf) } != 0 {
            st = status::INVALID_ARGUMENT;
            break;
        }
        for k in 0..n {
            let dma = unsafe { buf.add(k as usize).read() };
            let pte = mmu_v2::make_pte_4k_kind(dma, false, prot, cached, kind);
            #[cfg(not(nv_rs_edu_guest))]
            let pte = if gsp_kind {
                nv_rs_core::gpu::gsp_client::turing_pte_kind(pte)
            } else {
                pte
            };
            unsafe { nv_rs_uvm_write64(pt_cpu, first + k as u32 * 8, pte) };
        }
        cur += n * PAGE_4K;
    }
    unsafe { nv_rs_uvm_kvfree(buf.cast()) };
    Some(st)
}
/// System-memory pages `map_external` resolves per `nv_rs_rmapi_os_pages_dma` call.
const DMA_BATCH: usize = 16;
const MAX_CHANNELS: usize = 1024;
const PAGE_4K: u64 = mmu_v2::PAGE_4K;
const PAGE_2M: u64 = mmu_v2::PAGE_2M;

#[derive(Clone, Copy, PartialEq, Eq)]
enum HugeMapResult {
    Mapped,
    HasSubtable,
    NoMemory,
}

pub type UvmFile = KernelFile<MAX_RANGES, MAX_CHANNELS>;

/// `uvm_managed` 1 and 2 (managed plan S1, S4b): block-backed managed ranges, eager or lazy.
#[path = "uvm_managed.rs"]
mod uvm_managed;

/// What the R620 fault servicer offers the GPU `gpu_id` (stage S4b, `managed::tree_ready`): asked before `managed_sem`
/// (it takes the fault service mutex and the UVM channel's producer, both ranked before it).
#[cfg(not(nv_rs_edu_guest))]
fn tree_service(gpu_id: u32) -> nv_rs_core::uvm::managed::TreeService {
    crate::uvm_r620::tree_service(gpu_id)
}

/// The QEMU EDU guest has no GPU and no fault servicer: no tree services faults.
#[cfg(nv_rs_edu_guest)]
fn tree_service(_gpu_id: u32) -> nv_rs_core::uvm::managed::TreeService {
    nv_rs_core::uvm::managed::TreeService {
        r620: false,
        servicing: false,
        non_replayable: false,
        channel: false,
    }
}

/// Stage S4b: whether a new managed mmap of `owner` is lazy (`managed::lazy_choice`): `uvm_managed=2` in effect, the
/// block path ([`uvm_managed::eligible`]) and every GPU of the owner's page trees servicing faults, replayable and
/// non-replayable (a copy-engine access to an unpopulated block is a non-replayable fault). A GPU that does not
/// makes the mmap run as mode 1 (eager, the 256 MiB bound), counted and noted (plan S4b: "Fallback: a GPU whose fault
/// buffer or UvmCh is not Ready runs mode 1, with a klog line and a counter"). The caller holds `mmap_lock` and
/// `nv_rs_uvm_lock` (no page tree comes or goes meanwhile) and nothing of `managed_sem`.
fn lazy_mmap(owner: usize) -> bool {
    use nv_rs_core::uvm::managed as mm;
    let m = uvm_managed::mode();
    if !(2..=mm::MANAGED_MODE_MAX).contains(&m) || !uvm_managed::eligible(owner) {
        return false;
    }
    let mut gpus = [0u32; 32];
    let n = uvm_managed::owner_gpus(owner, &mut gpus);
    if n > gpus.len() {
        // more trees than this check reads: not lazy (each of them would have to be asked)
        let count = uvm_managed::count_eager_fallback();
        lazy_fallback_note(u32::MAX, mm::NotReady::FaultBuffer, count);
        return false;
    }
    let gpus = &gpus[..n];
    match mm::lazy_choice(m, gpus.iter().map(|&g| tree_service(g))) {
        Ok(lazy) => lazy,
        Err(why) => {
            let gpu = gpus
                .iter()
                .copied()
                .find(|&g| mm::tree_ready(tree_service(g)).is_err())
                .unwrap_or(u32::MAX);
            let count = uvm_managed::count_eager_fallback();
            lazy_fallback_note(gpu, why, count);
            false
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn lazy_fallback_note(gpu: u32, why: nv_rs_core::uvm::managed::NotReady, count: u64) {
    crate::uvm_r620::lazy_fallback_note(gpu, why as u32, count, 0);
}

#[cfg(nv_rs_edu_guest)]
fn lazy_fallback_note(_gpu: u32, _why: nv_rs_core::uvm::managed::NotReady, _count: u64) {}

/// A page tree created for a process with lazy ranges on a GPU that does not service faults: they are populated and
/// mapped into it ([`uvm_managed::map_into_new_tree`]); noted (`why` as `managed::NotReady`).
#[cfg(not(nv_rs_edu_guest))]
fn lazy_tree_note(gpu: u32, why: u32) {
    crate::uvm_r620::lazy_fallback_note(gpu, why, uvm_managed::s4b_counters()[3], 1);
}

#[cfg(nv_rs_edu_guest)]
fn lazy_tree_note(_gpu: u32, _why: u32) {}

static EMPTY: UvmFile = UvmFile::new();

/// The userspace release whose UVM ioctl layouts this node speaks: the RM client ABI
/// (`rm_api` of `kernel-open/nvidia/rmapi_node.c`), 580 or 620. Set once by
/// `nv_rs_uvm_set_client_abi` before `/dev/nvidia-rs-uvm` is registered.
static UVM_CLIENT_ABI: AtomicU32 = AtomicU32::new(580);

fn client_abi() -> ClientAbi {
    match UVM_CLIENT_ABI.load(Ordering::Relaxed) {
        620 => ClientAbi::R620,
        _ => ClientAbi::R580,
    }
}

fn environment() -> Environment {
    Environment::for_client_abi(client_abi())
}

const EINVAL: i32 = -22;
const ENOSYS: i32 = -38;
const EOPNOTSUPP: i32 = -95;

#[derive(Clone, Copy)]
struct PtPage {
    phys: u64,
    cpu: *mut c_void,
    /// For a directory (levels 0-3): the index in `pages` of the table under each of its
    /// [`child_slots`] slots, 0 for none (index 0 is the root, never a child). Stock's
    /// `uvm_page_directory_t::entries[]` (uvm_mmu.h:150-152), allocated zeroed with the
    /// directory as `allocate_directory` does (uvm_mmu.c:532-553). Null for a page table
    /// (level 4): stock keeps no `entries[]` at the PTE depth either.
    children: *mut u32,
    level: u8,
}

/// Slots of a directory at `level` of the tree, as `mmu_v2::va_indices_4k` splits a VA:
/// PDE3 (the root) 4, PDE2 and PDE1 512, PDE0 256 (16-byte dual entries); a page table has
/// no children.
const fn child_slots(level: u8) -> usize {
    match level {
        0 => 4,
        1 | 2 => 512,
        3 => 256,
        _ => 0,
    }
}

/// Bit 31 of a PDE0 child entry: the 4 KiB table is detached from its slot (the slot was cleared to take a 2 MiB
/// PTE, or emptied). It stays in `pages`, is not walked ([`SysmemPageTree::find_child`]), and the slot's next 4 KiB
/// table reuses it; every index stays below it ([`SysmemPageTree::alloc_page`]).
const CHILD_DETACHED: u32 = 1 << 31;

/// 2 MiB PTEs split into 4 KiB tables (a 4 KiB write or unmap inside the window), and splits that found no memory
/// for the table and cleared the whole window instead.
static PDE0_SPLITS: AtomicU32 = AtomicU32::new(0);
static PDE0_SPLIT_FAILURES: AtomicU32 = AtomicU32::new(0);

/// Frees a directory's child array ([`PtPage::children`]); null is a no-op.
fn free_children(children: *mut u32) {
    if !children.is_null() {
        unsafe { nv_rs_uvm_kvfree(children.cast()) };
    }
}

/// Dynamically scaled 5-level GV100 sysmem GPU page-table tree (PDE3 -> PDE2 -> PDE1 -> PDE0 -> 4K PTE).
struct SysmemPageTree {
    active: bool,
    /// Managed plan S4a: the tree's GPU VA space is being destroyed (detached under `managed_sem` for writing before its
    /// UNSET_PAGE_DIRECTORY): the fault servicer no longer finds it and cancels its faults instead of mapping into it.
    detached: bool,
    globals_mapped: bool,
    token: u64,
    owner: usize,
    gpu_id: u32,
    /// UVM `ProcessorId::Gpu(u8)` minor index for this tree (managed plan S5 policy & residency).
    gpu_minor: u8,
    dev: *mut c_void,
    root_phys: u64,
    /// Every table of the tree, the root first. A table stays until [`Self::destroy`], so a
    /// directory's child index ([`PtPage::children`]) never goes stale.
    pages: KernelVec<PtPage>,
}

impl SysmemPageTree {
    const fn new() -> Self {
        Self {
            active: false,
            detached: false,
            globals_mapped: false,
            token: 0,
            owner: 0,
            gpu_id: 0,
            gpu_minor: 0,
            dev: ptr::null_mut(),
            root_phys: 0,
            pages: KernelVec::new(),
        }
    }

    /// A zeroed table at `level`, and for a directory its zeroed child array, allocated
    /// before the table enters `pages`; on any failure both go again.
    fn alloc_page(&mut self, level: u8) -> Option<usize> {
        // the index of every table fits its parent's u32 child slot, below the detached mark
        if self.pages.len() >= CHILD_DETACHED as usize {
            return None;
        }
        let slots = child_slots(level);
        let children = if slots == 0 {
            ptr::null_mut()
        } else {
            let children = unsafe { nv_rs_uvm_kvzalloc(slots * mem::size_of::<u32>()) }.cast::<u32>();
            if children.is_null() {
                return None;
            }
            children
        };
        let mut phys = 0u64;
        let mut cpu: *mut c_void = ptr::null_mut();
        if unsafe { nv_rs_uvm_alloc_pt_page_for_dev(self.dev, &mut phys, &mut cpu) } != 0 {
            free_children(children);
            return None;
        }
        let Some(idx) = self.pages.push(PtPage {
            phys,
            cpu,
            children,
            level,
        }) else {
            unsafe { nv_rs_uvm_free_pt_page_for_dev(self.dev, cpu, phys) };
            free_children(children);
            return None;
        };
        Some(idx)
    }

    fn init(&mut self, token: u64, gpu_id: u32, gpu_minor: u8) -> bool {
        if self.active && self.token == token {
            return true;
        }
        self.dev = unsafe { nv_rs_uvm_dev_get(gpu_id) };
        if let Some(root) = self.alloc_page(0) {
            self.token = token;
            self.owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
            self.gpu_id = gpu_id;
            self.gpu_minor = gpu_minor;
            self.root_phys = self.pages.as_slice()[root].phys;
            self.active = true;
            true
        } else {
            if !self.dev.is_null() {
                unsafe { nv_rs_uvm_dev_put(self.dev) };
                self.dev = ptr::null_mut();
            }
            false
        }
    }

    fn destroy(&mut self) {
        let dev = self.dev;
        for page in self.pages.iter() {
            if !page.cpu.is_null() {
                unsafe { nv_rs_uvm_free_pt_page_for_dev(dev, page.cpu, page.phys) };
            }
            free_children(page.children);
        }
        self.pages.clear_and_free();
        if !dev.is_null() {
            unsafe { nv_rs_uvm_dev_put(dev) };
            self.dev = ptr::null_mut();
        }
        self.token = 0;
        self.gpu_id = 0;
        self.gpu_minor = 0;
        self.root_phys = 0;
        self.active = false;
        self.detached = false;
        self.globals_mapped = false;
    }

    /// The child array of directory `parent` when `slot` is one of its slots.
    fn child_slot(&self, parent: usize, slot: u16) -> Option<*mut u32> {
        let dir = self.pages.as_slice().get(parent)?;
        let slot = usize::from(slot);
        if dir.children.is_null() || slot >= child_slots(dir.level) {
            return None;
        }
        // `children` holds `child_slots(dir.level)` entries
        Some(unsafe { dir.children.add(slot) })
    }

    /// The table under `slot` of directory `parent`: one read of its child array, as stock's
    /// walk reads `dir->entries[index]` (try_get_ptes, uvm_mmu.c:1396-1470). A detached 4 KiB
    /// table ([`CHILD_DETACHED`]) is not under its slot.
    fn find_child(&self, parent: usize, slot: u16) -> Option<usize> {
        let entry = self.child_slot(parent, slot)?;
        let child = unsafe { ptr::read(entry) };
        if child & CHILD_DETACHED != 0 {
            return None;
        }
        let child = child as usize;
        (child != 0 && child < self.pages.len()).then_some(child)
    }

    fn find_or_alloc_child(&mut self, parent: usize, slot: u16, level: u8) -> Option<usize> {
        if let Some(i) = self.find_child(parent, slot) {
            return Some(i);
        }
        if level == 4 {
            // PDE0 entries are 16 bytes: the low half a 2 MiB PTE (bit 0 VALID) or a big-page PDE, the high half the
            // small PDE of the 4 KiB table. A valid 2 MiB PTE in the slot is split into an equivalent 4 KiB table
            // before any 4 KiB PTE is written under it, as stock does (block_gpu_split_2m, uvm_va_block.c:6721):
            // clearing its low half instead unmapped the other 511 pages of the window (managed plan hazard H1)
            let low = self.pde0_low(parent, slot);
            if low & mmu_v2::PTE_VALID_TRUE != 0 {
                PDE0_SPLITS.fetch_add(1, Ordering::Relaxed);
                return self.attach_at(parent, slot, &|page| mmu_v2::split_2m_pte(low, page));
            }
            return self.attach_at(parent, slot, &|_| 0);
        }
        let entry = self.child_slot(parent, slot)?;
        let child = self.alloc_page(level)?;
        // `alloc_page` keeps every index below CHILD_DETACHED; the array is the parent's own allocation, which the
        // push of the child into `pages` did not move
        unsafe { ptr::write(entry, child as u32) };
        let slice = self.pages.as_slice();
        let child_phys = slice[child].phys;
        let parent_cpu = slice[parent].cpu;
        let pde = mmu_v2::make_single_pde(child_phys, false);
        unsafe { nv_rs_uvm_write64(parent_cpu, u32::from(slot) * 8, pde) };
        Some(child)
    }

    /// The low half of PDE0 `slot` of directory `p0` (a 2 MiB PTE when bit 0 is set).
    fn pde0_low(&self, p0: usize, slot: u16) -> u64 {
        let cpu = self.pages.as_slice()[p0].cpu;
        unsafe { nv_rs_uvm_read64(cpu, u32::from(slot) * 16) }
    }

    /// Puts a 4 KiB page table under PDE0 `slot` of directory `p0` whose 512 entries are `fill(page)`: the slot's
    /// detached table if it has one, else a new one. The entries are written first, then the small PDE (high half),
    /// then the low half is cleared, so while a 2 MiB PTE is in the low half the walk keeps using it and every VA
    /// keeps a translation (block_gpu_split_2m writes the lower level while "the GPU MMU can't fetch entries from the
    /// lower levels", uvm_va_block.c:6763-6765, then activates the PDE). Returns the table's index.
    fn attach_at(&mut self, p0: usize, slot: u16, fill: &dyn Fn(usize) -> u64) -> Option<usize> {
        let entry = self.child_slot(p0, slot)?;
        let old = unsafe { ptr::read(entry) };
        let table = if old & CHILD_DETACHED != 0 && ((old & !CHILD_DETACHED) as usize) < self.pages.len() {
            (old & !CHILD_DETACHED) as usize
        } else if old != 0 && (old as usize) < self.pages.len() {
            old as usize
        } else {
            self.alloc_page(4)?
        };
        let (table_cpu, table_phys) = {
            let t = &self.pages.as_slice()[table];
            (t.cpu, t.phys)
        };
        for page in 0..512u32 {
            #[cfg(not(nv_rs_edu_guest))]
            let pte = crate::gsp_route::ga10x_kind(self.gpu_id, fill(page as usize));
            #[cfg(nv_rs_edu_guest)]
            let pte = fill(page as usize);
            unsafe { nv_rs_uvm_write64(table_cpu, page * 8, pte) };
        }
        // the child array is the directory's own allocation: an `alloc_page` push above did not move it
        unsafe { ptr::write(entry, table as u32) };
        let p0_cpu = self.pages.as_slice()[p0].cpu;
        let off = u32::from(slot) * 16;
        unsafe {
            nv_rs_uvm_write64(p0_cpu, off + 8, mmu_v2::make_dual_pde_small(table_phys, false));
            nv_rs_uvm_write64(p0_cpu, off, 0);
        }
        Some(table)
    }

    /// PDE0 directory and slot of the 2 MiB window holding `va`, without allocating.
    fn pde0_of(&self, va: u64) -> Option<(usize, u16)> {
        if !self.active {
            return None;
        }
        let (i3, i2, i1, i0, _) = mmu_v2::va_indices_4k(va);
        let p2 = self.find_child(0, i3)?;
        let p1 = self.find_child(p2, i2)?;
        let p0 = self.find_child(p1, i1)?;
        Some((p0, i0))
    }

    /// PDE0 directory and slot of the 2 MiB window holding `va`, allocating the directories above it.
    fn pde0_alloc(&mut self, va: u64) -> Option<(usize, u16)> {
        if !self.active {
            return None;
        }
        let (i3, i2, i1, i0, _) = mmu_v2::va_indices_4k(va);
        let p2 = self.find_or_alloc_child(0, i3, 1)?;
        let p1 = self.find_or_alloc_child(p2, i2, 2)?;
        let p0 = self.find_or_alloc_child(p1, i1, 3)?;
        Some((p0, i0))
    }

    /// Clears PDE0 `slot` of directory `p0` (both halves); an attached 4 KiB table is detached and kept for the
    /// slot's next attach (the tree frees it in [`Self::destroy`]).
    fn clear_pde0(&mut self, p0: usize, slot: u16) {
        if let Some(entry) = self.child_slot(p0, slot) {
            let child = unsafe { ptr::read(entry) };
            if child != 0 && child & CHILD_DETACHED == 0 {
                unsafe { ptr::write(entry, child | CHILD_DETACHED) };
            }
        }
        let p0_cpu = self.pages.as_slice()[p0].cpu;
        let off = u32::from(slot) * 16;
        unsafe {
            nv_rs_uvm_write64(p0_cpu, off + 8, 0);
            nv_rs_uvm_write64(p0_cpu, off, 0);
        }
    }

    /// Writes a 2 MiB huge-page PTE directly into PDE0 (depth 3, 16-byte slot:
    /// low 64 bits = PTE with VALID=1/IS_PDE=0, high 64 bits = 0), matching
    /// `uvm_pascal_mmu.c` `page_table_depth_pascal(UVM_PAGE_SIZE_2M) == 3`.
    fn write_pte_2m(&mut self, va: u64, pte: u64) -> HugeMapResult {
        if !self.active {
            return HugeMapResult::NoMemory;
        }
        let (i3, i2, i1, i0, _) = mmu_v2::va_indices_4k(va);
        let Some(p2) = self.find_or_alloc_child(0, i3, 1) else {
            return HugeMapResult::NoMemory;
        };
        let Some(p1) = self.find_or_alloc_child(p2, i2, 2) else {
            return HugeMapResult::NoMemory;
        };
        let Some(p0) = self.find_or_alloc_child(p1, i1, 3) else {
            return HugeMapResult::NoMemory;
        };
        if self.find_child(p0, i0).is_some() {
            return HugeMapResult::HasSubtable;
        }
        let slot_off = u32::from(i0) * 16;
        let p0_cpu = self.pages.as_slice()[p0].cpu;
        #[cfg(not(nv_rs_edu_guest))]
        let pte = crate::gsp_route::ga10x_kind(self.gpu_id, pte);
        unsafe {
            nv_rs_uvm_write64(p0_cpu, slot_off, pte);
            nv_rs_uvm_write64(p0_cpu, slot_off + 8, 0);
        }
        HugeMapResult::Mapped
    }

    /// The 4 KiB page table holding `va`'s PTE, allocated as needed, and the PTE's byte offset in it.
    fn pte_slot_4k(&mut self, va: u64) -> Option<(*mut c_void, u32)> {
        if !self.active {
            return None;
        }
        let (i3, i2, i1, i0, ip) = mmu_v2::va_indices_4k(va);
        let p2 = self.find_or_alloc_child(0, i3, 1)?;
        let p1 = self.find_or_alloc_child(p2, i2, 2)?;
        let p0 = self.find_or_alloc_child(p1, i1, 3)?;
        let pt = self.find_or_alloc_child(p0, i0, 4)?;
        Some((self.pages.as_slice()[pt].cpu, u32::from(ip) * 8))
    }

    fn write_pte_4k(&mut self, va: u64, pte: u64) -> bool {
        let Some((pt_cpu, offset)) = self.pte_slot_4k(va) else {
            return false;
        };
        #[cfg(not(nv_rs_edu_guest))]
        let pte = crate::gsp_route::ga10x_kind(self.gpu_id, pte);
        unsafe { nv_rs_uvm_write64(pt_cpu, offset, pte) };
        true
    }

    /// [`Self::write_pte_4k`] that leaves a PTE already holding `pte` alone: `Some(true)` when it
    /// wrote the PTE, `Some(false)` when it was already there, `None` when a table could not be
    /// allocated.
    fn update_pte_4k(&mut self, va: u64, pte: u64) -> Option<bool> {
        let (pt_cpu, offset) = self.pte_slot_4k(va)?;
        #[cfg(not(nv_rs_edu_guest))]
        let pte = crate::gsp_route::ga10x_kind(self.gpu_id, pte);
        if unsafe { nv_rs_uvm_read64(pt_cpu, offset) } == pte {
            return Some(false);
        }
        unsafe { nv_rs_uvm_write64(pt_cpu, offset, pte) };
        Some(true)
    }

    fn map_page_4k_kind(
        &mut self,
        va: u64,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
        kind: u64,
    ) -> bool {
        self.write_pte_4k(
            va,
            mmu_v2::make_pte_4k_kind(phys, is_video, prot, cached, kind),
        )
    }

    fn map_page_4k(
        &mut self,
        va: u64,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
    ) -> bool {
        self.map_page_4k_kind(va, phys, is_video, prot, cached, mmu_v2::PTE_KIND_PITCH)
    }

    fn map_sked_reflected_4k(&mut self, va: u64) -> bool {
        self.write_pte_4k(va, mmu_v2::make_sked_reflected_pte())
    }

    /// Clears the translation of the 4 KiB page at `va`. Under a valid 2 MiB PTE the window is split first, so the
    /// other 511 pages keep theirs and the 2 MiB PTE does not survive the unmap (managed plan hazard H2: this used to
    /// skip a 2 MiB PTE, leaving the whole window mapped to memory its owner then freed). When the split cannot get a
    /// page table the whole window is cleared instead: over-unmapping, never a stale translation.
    fn unmap_page_4k(&mut self, va: u64) {
        let Some((p0, i0)) = self.pde0_of(va) else {
            return;
        };
        let ip = u32::from(mmu_v2::va_indices_4k(va).4);
        let pt = match self.find_child(p0, i0) {
            Some(pt) => pt,
            None => {
                let low = self.pde0_low(p0, i0);
                if low & mmu_v2::PTE_VALID_TRUE == 0 {
                    return;
                }
                PDE0_SPLITS.fetch_add(1, Ordering::Relaxed);
                match self.attach_at(p0, i0, &|page| mmu_v2::split_2m_pte(low, page)) {
                    Some(pt) => pt,
                    None => {
                        PDE0_SPLIT_FAILURES.fetch_add(1, Ordering::Relaxed);
                        self.clear_pde0(p0, i0);
                        return;
                    }
                }
            }
        };
        let pt_cpu = self.pages.as_slice()[pt].cpu;
        unsafe { nv_rs_uvm_write64(pt_cpu, ip * 8, 0) };
    }

    fn unmap_range(&mut self, base: u64, length: u64) {
        if !self.active {
            return;
        }
        let mut cur = 0u64;
        while cur < length {
            let va = base + cur;
            if (va & (PAGE_2M - 1)) == 0 && (length - cur) >= PAGE_2M {
                if let Some((p0, i0)) = self.pde0_of(va) {
                    if let Some(pt) = self.find_child(p0, i0) {
                        let pt_cpu = self.pages.as_slice()[pt].cpu;
                        for ip in 0..512u32 {
                            unsafe { nv_rs_uvm_write64(pt_cpu, ip * 8, 0) };
                        }
                    } else {
                        let slot_off = u32::from(i0) * 16;
                        let p0_cpu = self.pages.as_slice()[p0].cpu;
                        unsafe {
                            nv_rs_uvm_write64(p0_cpu, slot_off, 0);
                            nv_rs_uvm_write64(p0_cpu, slot_off + 8, 0);
                        }
                    }
                }
                cur += PAGE_2M;
            } else {
                self.unmap_page_4k(va);
                cur += PAGE_4K;
            }
        }
    }
}

/// The PDE0 slots of a tree as the managed block operations see them (`nv_rs_core::uvm::managed`). PTE values are
/// stored as written (after `ga10x_kind`, which leaves a converted PTE unchanged).
impl WindowTables for SysmemPageTree {
    fn slot(&self, window: u64) -> SlotState {
        let Some((p0, i0)) = self.pde0_of(window) else {
            return SlotState::Empty;
        };
        let low = self.pde0_low(p0, i0);
        if low & mmu_v2::PTE_VALID_TRUE != 0 {
            SlotState::Pte2M(low)
        } else if self.find_child(p0, i0).is_some() {
            SlotState::Table
        } else {
            SlotState::Empty
        }
    }

    fn set_2m(&mut self, window: u64, pte: u64) -> Result<(), NoMemory> {
        let (p0, i0) = self.pde0_alloc(window).ok_or(NoMemory)?;
        if self.find_child(p0, i0).is_some() {
            // the block operations merge first; never put a 2 MiB PTE beside an attached table
            return Err(NoMemory);
        }
        #[cfg(not(nv_rs_edu_guest))]
        let pte = crate::gsp_route::ga10x_kind(self.gpu_id, pte);
        let p0_cpu = self.pages.as_slice()[p0].cpu;
        let off = u32::from(i0) * 16;
        unsafe {
            nv_rs_uvm_write64(p0_cpu, off, pte);
            nv_rs_uvm_write64(p0_cpu, off + 8, 0);
        }
        Ok(())
    }

    fn clear_slot(&mut self, window: u64) {
        if let Some((p0, i0)) = self.pde0_of(window) {
            self.clear_pde0(p0, i0);
        }
    }

    fn attach_table(&mut self, window: u64, fill: &dyn Fn(usize) -> u64) -> Result<(), NoMemory> {
        let (p0, i0) = self.pde0_alloc(window).ok_or(NoMemory)?;
        self.attach_at(p0, i0, fill).map(|_| ()).ok_or(NoMemory)
    }

    fn read_4k(&self, window: u64, page: usize) -> u64 {
        let Some((p0, i0)) = self.pde0_of(window) else {
            return 0;
        };
        let Some(pt) = self.find_child(p0, i0) else {
            return 0;
        };
        unsafe { nv_rs_uvm_read64(self.pages.as_slice()[pt].cpu, (page as u32 & 0x1ff) * 8) }
    }

    fn write_4k(&mut self, window: u64, page: usize, pte: u64) {
        let Some((p0, i0)) = self.pde0_of(window) else {
            return;
        };
        let Some(pt) = self.find_child(p0, i0) else {
            return;
        };
        #[cfg(not(nv_rs_edu_guest))]
        let pte = crate::gsp_route::ga10x_kind(self.gpu_id, pte);
        unsafe { nv_rs_uvm_write64(self.pages.as_slice()[pt].cpu, (page as u32 & 0x1ff) * 8, pte) };
    }
}

static mut PAGE_TREES: KernelVec<SysmemPageTree> = KernelVec::new();

// ---- the managed plan S4a lock split (uvm_node.c; the whole order in `nv_rs_core::uvm::lock_order`) ----

unsafe extern "C" {
    fn nv_rs_uvm_pt_lock();
    fn nv_rs_uvm_pt_unlock();
    fn nv_rs_uvm_managed_down_read();
    fn nv_rs_uvm_managed_up_read();
    fn nv_rs_uvm_managed_down_write();
    fn nv_rs_uvm_managed_up_write();
    fn nv_rs_uvm_block_lock(index: u32);
    fn nv_rs_uvm_block_trylock(index: u32) -> i32;
    fn nv_rs_uvm_block_unlock(index: u32);
}

/// `nv_rs_uvm_pt_mutex` held for as long as this lives: the leaf lock of every reader and writer of [`PAGE_TREES`] and
/// of a tree's pages (a `KernelVec` push may move either buffer while the fault servicer, which holds no
/// `nv_rs_uvm_lock`, reads them). [`trees`] is the only way to them, and it needs one. Never held across an
/// invalidate, an RPC or a runtime-worker request; only the UVM channel's producer and the DMA leaves come after it.
pub(crate) struct PtGuard {
    _held: (),
}

impl PtGuard {
    pub(crate) fn lock() -> Self {
        unsafe { nv_rs_uvm_pt_lock() };
        Self { _held: () }
    }
}

impl Drop for PtGuard {
    fn drop(&mut self) {
        unsafe { nv_rs_uvm_pt_unlock() };
    }
}

/// The page trees, for the holder of the page-tree lock (borrowed from its guard, so no reference outlives it).
fn trees(_g: &mut PtGuard) -> &mut KernelVec<SysmemPageTree> {
    unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) }
}

/// `nv_rs_uvm_managed_sem` held for writing: the lifetime of the managed ranges ([`MANAGED_RANGES`], [`ranges_mut`])
/// and of the page trees (created and destroyed only under it). Its holders are `.mmap`, the closes, page-tree create
/// and destroy, the file's release and unload; they may wait for a runtime-worker invalidate (only after a pushed one
/// failed when `uvm_r620_faults=3`), never for an RPC.
pub(crate) struct ManagedWrite {
    _held: (),
}

impl ManagedWrite {
    pub(crate) fn lock() -> Self {
        unsafe { nv_rs_uvm_managed_down_write() };
        Self { _held: () }
    }
}

impl Drop for ManagedWrite {
    fn drop(&mut self) {
        unsafe { nv_rs_uvm_managed_up_write() };
    }
}

/// `nv_rs_uvm_managed_sem` held for reading: the fault servicer, CPU faults, UVM_MIGRATE and QUERY_RESIDENCY; the
/// ranges and their blocks are read only ([`ranges`]), a block's GPU mapping changed under its [`BlockGuard`].
pub(crate) struct ManagedRead {
    _held: (),
}

impl ManagedRead {
    pub(crate) fn lock() -> Self {
        unsafe { nv_rs_uvm_managed_down_read() };
        Self { _held: () }
    }
}

impl Drop for ManagedRead {
    fn drop(&mut self) {
        unsafe { nv_rs_uvm_managed_up_read() };
    }
}

/// Either mode of `managed_sem`.
pub(crate) trait ManagedHeld {}
impl ManagedHeld for ManagedRead {}
impl ManagedHeld for ManagedWrite {}

/// The managed ranges, for a holder of `managed_sem` (read only).
fn ranges<H: ManagedHeld>(_h: &H) -> &KernelVec<ManagedRange> {
    unsafe { &*ptr::addr_of!(MANAGED_RANGES) }
}

/// The managed ranges, for the holder of `managed_sem` for writing.
fn ranges_mut(_w: &mut ManagedWrite) -> &mut KernelVec<ManagedRange> {
    unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) }
}

/// Stock's `va_block->lock` (uvm_va_block.h): one of 64 mutexes hashed by the block's owner and 2 MiB window, held for
/// as long as this lives, under `managed_sem` and before the page-tree lock; one block at a time.
pub(crate) struct BlockGuard(u32);

impl BlockGuard {
    pub(crate) fn lock(owner: usize, window: u64) -> Self {
        let index = Self::bucket(owner, window);
        unsafe { nv_rs_uvm_block_lock(index) };
        Self(index)
    }

    /// Non-blocking trylock for S6 LRU victim eviction (`lock_order::servicer_s6_evict_and_fault`):
    /// returns `None` immediately when the bucket mutex is contended, and must only be called with ZERO
    /// other `BlockGuard`s held.
    pub(crate) fn try_lock(owner: usize, window: u64) -> Option<Self> {
        let index = Self::bucket(owner, window);
        if unsafe { nv_rs_uvm_block_trylock(index) } != 0 {
            Some(Self(index))
        } else {
            None
        }
    }

    const fn bucket(owner: usize, window: u64) -> u32 {
        (((window >> 21) ^ (owner as u64 >> 6)) & 63) as u32
    }
}

impl Drop for BlockGuard {
    fn drop(&mut self) {
        unsafe { nv_rs_uvm_block_unlock(self.0) };
    }
}

/// Strict leaf spinlock guard (`nv_rs_uvm_vram_pool_lock`, `lock_order::Lock::VramPool`, rank 10)
/// protecting `UvmPmmPool` and the pending VRAM chunk release/quarantine queue (managed plan S5).
/// Process/WQ context only (NEVER hardirq, NEVER taken under `PtGuard`, NEVER held across RM API calls).
pub(crate) struct VramPoolGuard {
    _held: (),
}

impl VramPoolGuard {
    pub(crate) fn lock() -> Self {
        unsafe { nv_rs_uvm_vram_pool_lock_acquire() };
        Self { _held: () }
    }
}

impl Drop for VramPoolGuard {
    fn drop(&mut self) {
        unsafe { nv_rs_uvm_vram_pool_lock_release() };
    }
}

fn find_tree_mut(g: &mut PtGuard, token: u64) -> Option<&mut SysmemPageTree> {
    trees(g).iter_mut().find(|t| t.active && t.token == token)
}

/// The tree `token`'s GPU and root, read under the page-tree lock and handed out without it (for an invalidate or an
/// RPC, which never run under it).
fn tree_target(token: u64) -> Option<(u32, u64)> {
    let mut g = PtGuard::lock();
    find_tree_mut(&mut g, token).map(|t| (t.gpu_id, t.root_phys))
}

fn find_tree_by_client_and_gpu_mut(
    g: &mut PtGuard,
    client: u32,
    gpu_id: u32,
) -> Option<&mut SysmemPageTree> {
    let trees = trees(g);
    if let Some(pos) = trees
        .iter()
        .position(|t| t.active && (t.token >> 32) as u32 == client && t.gpu_id == gpu_id)
    {
        return Some(&mut trees.as_mut_slice()[pos]);
    }
    trees
        .iter_mut()
        .find(|t| t.active && (t.token >> 32) as u32 == client)
}

/// UVM peer mapping into a GA10x pair's BAR1 window: system-memory-aperture PTEs to the owner's BAR1 bus address,
/// uncached, without atomics (PCIe), pitch kind; 2 MiB PTEs where the VA, the bus address and the length allow (as
/// nvdriver's own video-memory path and NVIDIA's UVM for external memory), 4 KiB at the edges. With 4 KiB tables for
/// 20 GiB of peer memory the V100's stores into it ran at a quarter of the speed.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn map_peer_bar1(tree: &mut SysmemPageTree, base: u64, bus: u64, length: u64, attributes: &MappingAttributes) -> NvStatus {
    let (p, _) = mmu_v2::decode_external_attrs(attributes.mapping_type, attributes.caching_type, false);
    let p = if matches!(p, Protection::ReadWriteAtomic) { Protection::ReadWrite } else { p };
    let mut cur = 0u64;
    while cur < length {
        if (base + cur) & (PAGE_2M - 1) == 0 && (bus + cur) & (PAGE_2M - 1) == 0 && length - cur >= PAGE_2M {
            let pte = mmu_v2::make_pte_4k_kind(bus + cur, false, p, false, mmu_v2::PTE_KIND_PITCH);
            match tree.write_pte_2m(base + cur, pte) {
                HugeMapResult::Mapped => {
                    cur += PAGE_2M;
                    continue;
                }
                HugeMapResult::NoMemory => return status::NO_MEMORY,
                HugeMapResult::HasSubtable => {}
            }
        }
        if !tree.map_page_4k_kind(base + cur, bus + cur, false, p, false, mmu_v2::PTE_KIND_PITCH) {
            return status::NO_MEMORY;
        }
        cur += PAGE_4K;
    }
    // the Upgrade invalidate follows in `map_external`, after the page-tree lock is dropped
    status::OK
}

/// Maps all 4 KiB pages of the 3 global GR circular buffers into `tree`.
/// On OOM, unmaps every page mapped during this attempt and returns `false` so
/// the caller can fail the bind while leaving `tree.globals_mapped = false` for retry.
#[inline(never)]
fn map_global_ctx_buffers(tree: &mut SysmemPageTree, globals: &[(u64, u64, u64); 3]) -> bool {
    for (buf_idx, &(va, phys, size)) in globals.iter().enumerate() {
        if va != 0 && phys != 0 && size != 0 {
            let pages = size / PAGE_4K;
            for i in 0..pages {
                if !tree.map_page_4k(
                    va + i * PAGE_4K,
                    phys + i * PAGE_4K,
                    true,
                    Protection::ReadWriteAtomic,
                    true,
                ) {
                    for j in 0..i {
                        tree.unmap_page_4k(va + j * PAGE_4K);
                    }
                    for &(prev_va, prev_phys, prev_size) in &globals[..buf_idx] {
                        if prev_va != 0 && prev_phys != 0 && prev_size != 0 {
                            for j in 0..(prev_size / PAGE_4K) {
                                tree.unmap_page_4k(prev_va + j * PAGE_4K);
                            }
                        }
                    }
                    return false;
                }
            }
        }
    }
    true
}

/// The tree `token` (made when there is none), its index in [`PAGE_TREES`]. The caller holds `managed_sem` for writing
/// (`_w`: trees are created only under it) and the page-tree lock (`g`).
fn alloc_tree(
    _w: &ManagedWrite,
    g: &mut PtGuard,
    token: u64,
    gpu_id: u32,
    gpu_minor: u8,
) -> Option<usize> {
    let trees = trees(g);
    if let Some(pos) = trees.iter().position(|t| t.active && t.token == token) {
        return Some(pos);
    }
    let pos = if let Some(pos) = trees.iter().position(|t| !t.active) {
        pos
    } else {
        trees.push(SysmemPageTree::new())?
    };
    let slice = trees.as_mut_slice();
    if slice[pos].init(token, gpu_id, gpu_minor) {
        Some(pos)
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct SemPool {
    active: bool,
    owner: usize,
    base: u64,
    length: u64,
    /// The invalidate after the pool's GPU unmap failed: a GPU TLB may still reach its pages, so they are kept when
    /// the pool goes.
    gpu_stale: bool,
}

impl SemPool {
    const fn empty() -> Self {
        Self {
            active: false,
            owner: 0,
            base: 0,
            length: 0,
            gpu_stale: false,
        }
    }
}

#[derive(Clone, Copy)]
struct SemPage {
    cpu: *mut c_void,
    pool: u32,
    index: u32,
}

impl SemPage {
    const fn empty() -> Self {
        Self {
            cpu: ptr::null_mut(),
            pool: u32::MAX,
            index: 0,
        }
    }
}

struct SemaphorePoolTable {
    pools: KernelVec<SemPool>,
    pages: KernelVec<SemPage>,
}

impl SemaphorePoolTable {
    const fn new() -> Self {
        Self {
            pools: KernelVec::new(),
            pages: KernelVec::new(),
        }
    }

    fn find_pool(&self, owner: usize, base: u64) -> Option<usize> {
        self.pools
            .iter()
            .position(|p| p.active && p.owner == owner && p.base == base)
    }

    fn alloc(&mut self, owner: usize, base: u64, length: u64) -> NvStatus {
        let count = (length / PAGE_4K) as usize;
        if count == 0 || count > u32::MAX as usize {
            return status::INVALID_ARGUMENT;
        }
        let pool_idx = if let Some(idx) = self.pools.iter().position(|p| !p.active) {
            idx
        } else {
            let Some(idx) = self.pools.push(SemPool::empty()) else {
                return status::NO_MEMORY;
            };
            idx
        };
        let pool_id = pool_idx as u32;
        let mut search = 0usize;
        for allocated in 0..count {
            let mut _phys = 0u64;
            let mut cpu: *mut c_void = ptr::null_mut();
            if unsafe { nv_rs_uvm_alloc_pt_page(&mut _phys, &mut cpu) } != 0 {
                self.free_pool_pages(pool_id);
                return status::NO_MEMORY;
            }
            let entry = SemPage {
                cpu,
                pool: pool_id,
                index: allocated as u32,
            };
            let existing_len = self.pages.len();
            let mut placed = false;
            if search < existing_len {
                let slice = self.pages.as_mut_slice();
                while search < existing_len {
                    if slice[search].pool == u32::MAX {
                        slice[search] = entry;
                        search += 1;
                        placed = true;
                        break;
                    }
                    search += 1;
                }
            }
            if !placed {
                if self.pages.push(entry).is_none() {
                    unsafe { nv_rs_uvm_free_pt_page(cpu) };
                    self.free_pool_pages(pool_id);
                    return status::NO_MEMORY;
                }
                search = self.pages.len();
            }
        }
        self.pools.as_mut_slice()[pool_idx] = SemPool {
            active: true,
            owner,
            base,
            length,
            gpu_stale: false,
        };
        status::OK
    }

    fn free_pool_pages(&mut self, pool_idx: u32) {
        for slot in self.pages.iter_mut() {
            if slot.pool == pool_idx {
                if !slot.cpu.is_null() {
                    unsafe { nv_rs_uvm_free_pt_page(slot.cpu) };
                }
                *slot = SemPage::empty();
            }
        }
    }

    /// The pool's pages leave the table without being freed: a GPU may still reach them (`SemPool::gpu_stale`).
    fn keep_pool_pages(&mut self, pool_idx: u32) {
        for slot in self.pages.iter_mut() {
            if slot.pool == pool_idx {
                *slot = SemPage::empty();
            }
        }
    }

    fn release_pool(&mut self, pool_idx: usize) {
        if self.pools.as_slice()[pool_idx].gpu_stale {
            self.keep_pool_pages(pool_idx as u32);
        } else {
            self.free_pool_pages(pool_idx as u32);
        }
        self.pools.as_mut_slice()[pool_idx] = SemPool::empty();
    }

    fn free(&mut self, owner: usize, base: u64) {
        if let Some(pool_idx) = self.find_pool(owner, base) {
            self.release_pool(pool_idx);
        }
    }

    fn free_all_for_owner(&mut self, owner: usize) {
        for pool_idx in 0..self.pools.len() {
            if self.pools.as_slice()[pool_idx].active
                && self.pools.as_slice()[pool_idx].owner == owner
            {
                self.release_pool(pool_idx);
            }
        }
    }

    /// Module unload: every pool goes as `release_pool` lets it go, so a stale pool's pages are kept (a GPU TLB may
    /// still reach them); the records go with the tables.
    fn destroy_all(&mut self) {
        for pool_idx in 0..self.pools.len() {
            if self.pools.as_slice()[pool_idx].active {
                self.release_pool(pool_idx);
            }
        }
        self.pages.clear_and_free();
        self.pools.clear_and_free();
    }
}

static mut SEM_POOLS: SemaphorePoolTable = SemaphorePoolTable::new();
static mut CURRENT_MMAP_VMA: *mut c_void = ptr::null_mut();
static mut CURRENT_UVM_FILE: usize = 0;
/// Whether `nv_rs_uvm_ioctl` holds `mmap_read_lock(current->mm)` for this call (S5 `UVM_MIGRATE` to CPU).
static mut CURRENT_MMAP_LOCKED: bool = false;

/// `UVM_QUERY_RESIDENCY`'s `pageAddresses` and `pageStatus` arrays as `uvm_node.c` copied
/// them in before it took the locks (`struct nv_rs_uvm_residency_samples`): a fault on user
/// memory takes `mmap_lock`, which `.mmap` holds when it takes the UVM lock.
#[repr(C)]
pub struct ResidencySamples {
    addresses: *const u64,
    status: *const i32,
    count: u64,
    /// 0 copied, 1 an allocation failed, 2 a copy faulted.
    result: u32,
}

/// The samples of the request being handled, null for every other command.
static mut CURRENT_RESIDENCY: *const ResidencySamples = ptr::null();

/// The samples `uvm_node.c` copied for this request.
fn current_residency() -> Result<&'static ResidencySamples, Unavailable> {
    let samples = unsafe { *ptr::addr_of!(CURRENT_RESIDENCY) };
    if samples.is_null() {
        return Err(Unavailable("UVM_QUERY_RESIDENCY samples were not copied in"));
    }
    Ok(unsafe { &*samples })
}

fn valid(file: *mut UvmFile) -> bool {
    !file.is_null() && (file as usize).is_multiple_of(mem::align_of::<UvmFile>())
}

/// The RM memory object an external mapping maps (`rmapi_node::lookup_memory`).
struct External {
    is_video: bool,
    /// The GPU that owns the memory.
    gpu_id: u32,
    /// The OS pages token of system memory, the VRAM offset of video memory.
    token_or_vram: u64,
    pte_kind: u8,
}

/// The PTE writes of `map_external` (`uvm_va_range_map_rm_allocation`) and, on success, the upgrade TLB invalidate.
/// On an error status some PTEs may be written: the caller clears the range.
#[inline(never)]
fn write_external_ptes(
    tree: &mut SysmemPageTree,
    source: &External,
    base: u64,
    length: u64,
    offset: u64,
    attributes: &MappingAttributes,
) -> NvStatus {
    let (is_video, mem_gpu_id, token_or_vram, obj_pte_kind) =
        (source.is_video, source.gpu_id, source.token_or_vram, source.pte_kind);
    let is_peer_vram = is_video && tree.gpu_id != 0 && mem_gpu_id != tree.gpu_id;
    // a peer pair with a GA10x GPU: the owner's video memory through its BAR1 window, system-memory PTEs
    // (uncached, no atomics, pitch): a PCIe write to the peer's BAR; no mailbox
    #[cfg(not(nv_rs_edu_guest))]
    if is_peer_vram {
        if let Some(bus) = crate::gsp_route::ga10x_peer_bar1(tree.gpu_id, mem_gpu_id, token_or_vram + offset, length) {
            return map_peer_bar1(tree, base, bus, length, attributes);
        }
    }
    let peer_id = if is_peer_vram {
        let Some(pid) = (unsafe { rmapi_node::ensure_p2p_peer_id(tree.gpu_id, mem_gpu_id) })
        else {
            return status::INVALID_STATE;
        };
        pid
    } else {
        0
    };
    let pte_is_video = is_video && !is_peer_vram;
    let (mut prot, mut cached) = mmu_v2::decode_external_attrs(
        attributes.mapping_type,
        attributes.caching_type,
        pte_is_video,
    );
    if is_peer_vram {
        // Peer VRAM (`NV_MMU_VER2_PTE_APERTURE_PEER_MEMORY`): uncached in local L2 (`VOL=1`).
        // Preserve `ReadWriteAtomic` (`ATOMIC_DISABLE=0`) over NVLink 2.0 peers (`uvm_volta_mmu.c:178-251`),
        // and downgrade to `ReadWrite` (`ATOMIC_DISABLE=1`) only for PCIe P2P peers.
        cached = false;
        let has_nvlink = unsafe {
            rmapi_node::nvlink_link_count(tree.gpu_id, mem_gpu_id) > 0
                && rmapi_node::nvlink_link_count(mem_gpu_id, tree.gpu_id) > 0
        };
        prot = mmu_v2::peer_protection(prot, has_nvlink);
    }
    let kind = if is_peer_vram {
        mmu_v2::PTE_KIND_PITCH
    } else if attributes.format_type == 1 {
        mmu_v2::PTE_KIND_GENERIC_16BX2
    } else {
        u64::from(obj_pte_kind)
    };
    let start_page = offset / PAGE_4K;
    let last_page = start_page + (length - 1) / PAGE_4K;
    // System memory: one leaf-table walk and one DMA lookup per page table instead of per page
    if !is_video && !is_peer_vram {
        if let Some(st) =
            map_sysmem_runs(tree, base, length, start_page, token_or_vram, prot, cached, kind)
        {
            // OK: the Upgrade invalidate follows in `map_external`, after the page-tree lock is dropped
            return st;
        }
        // no buffer for a run's DMA addresses: page by page below
    }
    // DMA addresses of system-memory pages `dma_first..dma_first + DMA_BATCH`, fetched a batch at a time (none yet)
    let mut dma_batch = core::mem::MaybeUninit::<[u64; DMA_BATCH]>::uninit();
    let mut dma_first = u64::MAX;
    let mut cur = 0u64;
    while cur < length {
        let va = base + cur;
        if is_video && (va & (PAGE_2M - 1)) == 0 && (length - cur) >= PAGE_2M {
            let phys = token_or_vram + offset + cur;
            if (phys & (PAGE_2M - 1)) == 0 {
                let pte = if is_peer_vram {
                    mmu_v2::make_pte_peer_4k_kind(phys, peer_id, prot, cached, kind)
                } else {
                    mmu_v2::make_pte_4k_kind(phys, true, prot, cached, kind)
                };
                match tree.write_pte_2m(va, pte) {
                    HugeMapResult::Mapped => {
                        cur += PAGE_2M;
                        continue;
                    }
                    HugeMapResult::NoMemory => return status::NO_MEMORY,
                    HugeMapResult::HasSubtable => {}
                }
            }
        }
        let page_idx = cur / PAGE_4K;
        let mapped = if is_peer_vram {
            let phys = token_or_vram + offset + cur;
            let pte = mmu_v2::make_pte_peer_4k_kind(phys, peer_id, prot, cached, kind);
            tree.write_pte_4k(va, pte)
        } else if is_video {
            let phys = token_or_vram + offset + cur;
            tree.map_page_4k_kind(va, phys, true, prot, cached, kind)
        } else {
            let page = start_page + page_idx;
            if dma_first == u64::MAX || page >= dma_first + DMA_BATCH as u64 {
                let count = (last_page - page + 1).min(DMA_BATCH as u64) as u32;
                if unsafe {
                    nv_rs_rmapi_os_pages_dma(
                        tree.gpu_id,
                        token_or_vram,
                        page,
                        count,
                        dma_batch.as_mut_ptr().cast::<u64>(),
                    )
                } != 0
                {
                    return status::INVALID_ARGUMENT;
                }
                dma_first = page;
            }
            // filled for `page` by the call above (pages ascend one at a time)
            let p = unsafe { dma_batch.as_ptr().cast::<u64>().add((page - dma_first) as usize).read() };
            tree.map_page_4k_kind(va, p, false, prot, cached, kind)
        };
        if !mapped {
            return status::NO_MEMORY;
        }
        cur += PAGE_4K;
    }
    // the Upgrade invalidate follows in `map_external`, after the page-tree lock is dropped (managed plan S4a: no
    // runtime-worker request under the page-tree lock)
    status::OK
}

/// `managed_prefetch_gpu` (UVM_MIGRATE to a GPU, `need` `MigrateToGpu`) and `managed_map_accessed_by`
/// (SET_ACCESSED_BY, `AccessedBy`) of the tree `gpu_va_space` over `[base, base + length)`: tracked ranges block by
/// block (`uvm_managed::prefetch`; a lazy one populates on a migrate only, stage S4b), eager 4 KiB ranges page by page,
/// then one Upgrade invalidate when anything was written.
#[inline(never)]
fn managed_map_gpu(
    gpu_va_space: u64,
    base: u64,
    length: u64,
    need: nv_rs_core::uvm::managed::Need,
) -> Result<NvStatus, Unavailable> {
    if length == 0 {
        return Ok(status::OK);
    }
    // a reader of the range table (managed plan S4a): each block's mapping under its mutex, the PTEs under the
    // page-tree lock, the invalidates after it
    let r = ManagedRead::lock();
    let Some((owner, gpu_id, root)) = ({
        let mut g = PtGuard::lock();
        find_tree_mut(&mut g, gpu_va_space).map(|t| (t.owner, t.gpu_id, t.root_phys))
    }) else {
        return Ok(status::INVALID_STATE);
    };
    let table = ranges(&r);
    // Only the tree owner's ranges: managed_map_cpu_gpu maps a range into its owner's trees only, and another
    // process's range at the same VA must not land in this one.
    let contains = |r: &ManagedRange, va: u64| {
        r.active && r.owner == owner && va >= r.base && va < r.base.saturating_add(u64::from(r.pages) * PAGE_4K)
    };
    let pages = length / PAGE_4K;
    let mut changed = false;
    // uvm_managed=1 ranges: every live block is mapped in every owner tree from mmap to close; only a missing
    // translation is written again (block-level, so a 2 MiB PTE is never overwritten by a 4 KiB one, H1)
    for range in table.iter() {
        let r_end = range.base + u64::from(range.pages) * PAGE_4K;
        if range.active && range.tracked && range.owner == owner && range.base < base + length && base < r_end {
            match uvm_managed::prefetch(&r, range, gpu_va_space, base, length, need) {
                Ok(c) => changed |= c,
                Err(st) => {
                    // stage S4b: a lazy block that could not be populated ends the call; what was mapped before
                    // it is invalidated first (stock's make_resident fails after earlier blocks were mapped and
                    // their tracker waited). `uvm_managed` 1 returns as before.
                    if uvm_managed::mode() >= 2 {
                        flush_tree_tlb_blocking(gpu_id, root, PteUpdate::Upgrade);
                    }
                    return Ok(st);
                }
            }
        }
    }
    // The range of the previous page: [base, base + length) may cross several adjacent mmaps, each
    // looked up once.
    let mut range: Option<&ManagedRange> = None;
    let mut g = PtGuard::lock();
    let Some(tree) = find_tree_mut(&mut g, gpu_va_space) else {
        return Ok(status::INVALID_STATE);
    };
    for i in 0..pages {
        let va = base + i * PAGE_4K;
        if !range.is_some_and(|r| contains(r, va)) {
            range = table.iter().find(|r| contains(*r, va));
        }
        let Some(r) = range else {
            return Ok(status::INVALID_ADDRESS);
        };
        if r.tracked {
            continue;
        }
        let page_idx = ((va - r.base) / PAGE_4K) as usize;
        if r.cpu_pages.is_null() || page_idx >= r.pages as usize {
            return Ok(status::INVALID_ADDRESS);
        }
        let cpu = unsafe { ptr::read(r.cpu_pages.add(page_idx)) };
        if cpu.is_null() {
            return Ok(status::INVALID_ADDRESS);
        }
        let phys = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
        if phys == 0 {
            return Ok(status::INVALID_ADDRESS);
        }
        let pte = mmu_v2::make_pte_4k_kind(
            phys,
            false,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_PITCH,
        );
        match tree.update_pte_4k(va, pte) {
            Some(written) => changed |= written,
            None => return Ok(status::NO_MEMORY),
        }
    }
    drop(g);
    // Only a PTE this call wrote needs the invalidate: one still mapped from managed_map_cpu_gpu or an earlier
    // prefetch is unchanged. One cleared by managed_unmap_gpu, or never written (a tree created after the
    // mmap), is written here and invalidated.
    if changed {
        flush_tree_tlb_blocking(gpu_id, root, PteUpdate::Upgrade);
    }
    Ok(status::OK)
}

/// Kernel UVM backend bridging `va_space::KernelFile` to the 5-level GV100 sysmem page tree
/// and the RM API node.
struct KernelUvmBackend;

impl Backend for KernelUvmBackend {
    fn retain_gpu(
        &mut self,
        uuid: &[u8; 16],
        _rm: &RmUserObject,
    ) -> Result<Result<GpuProperties, NvStatus>, Unavailable> {
        let minor = unsafe { rmapi_node::lookup_gpu_by_uuid(uuid) }.map_or(0, |(m, _)| m);
        // the R620 GPU's first retain builds the UVM kernel channel (`uvm_r620_kchan` >= 1, managed plan S2), as
        // stock's first `uvm_gpu_retain` makes the GPU's channel manager; counted by minor and UVM file, as
        // `release_gpu` is, in the session it is made in
        #[cfg(not(nv_rs_edu_guest))]
        if crate::ga10x_uvmch::mode() != 0 {
            if let Some(gpu_id) = unsafe { rmapi_node::gpu_id_of_minor(minor) } {
                let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
                crate::ga10x_uvmch::gpu_retained(gpu_id, owner);
            }
        }
        // the R620 GPU's replayable fault buffer (`uvm_r620_faults` >= 1, managed plan S3): the session's first
        // registration probes it (no CPU register write; GSP-RM's GMMU_GET_STATIC_INFO handler writes the fault
        // buffers' SIZE registers, `uvm_r620`); with 2 the buffer is registered once the UVM kernel channel built just
        // above is Ready, and serviced cancel-only; 0 (the default) never gets here
        #[cfg(not(nv_rs_edu_guest))]
        if crate::uvm_r620::mode() != 0 {
            if let Some(gpu_id) = unsafe { rmapi_node::gpu_id_of_minor(minor) } {
                crate::uvm_r620::gpu_retained(gpu_id);
            }
        }
        Ok(Ok(GpuProperties::volta(minor, *uuid)))
    }

    fn release_gpu(&mut self, _gpu: u8) -> Result<(), Unavailable> {
        // its last release destroys the UVM kernel channel (stock's last `uvm_gpu_release`, `deinit_gpu`)
        #[cfg(not(nv_rs_edu_guest))]
        if let Some(gpu_id) = unsafe { rmapi_node::gpu_id_of_minor(_gpu) } {
            let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
            if nv_rs_core::uvm::managed::is_vram_mode(uvm_managed::mode()) {
                uvm_managed::evict_owner_gpu_to_cpu(owner, gpu_id, _gpu);
            }
            if crate::ga10x_uvmch::mode() != 0 {
                crate::ga10x_uvmch::gpu_released(gpu_id, owner);
            }
        }
        Ok(())
    }

    fn create_gpu_va_space(
        &mut self,
        gpu: u8,
        rm: &RmUserObject,
    ) -> Result<Result<u64, NvStatus>, Unavailable> {
        let token = (u64::from(rm.client) << 32) | u64::from(rm.object);
        let gpu_id = unsafe { rmapi_node::gpu_id_of_minor(gpu) }.unwrap_or(0);
        // stage S4b/S5/S6: whether this GPU services faults on lazy blocks, asked before `managed_sem` (the fault
        // service mutex and the UVM channel's producer come first in the order); modes 2..=MANAGED_MODE_MAX ask
        let readiness = (2..=nv_rs_core::uvm::managed::MANAGED_MODE_MAX)
            .contains(&uvm_managed::mode())
            .then(|| nv_rs_core::uvm::managed::tree_ready(tree_service(gpu_id)));
        let ready = matches!(readiness, Some(Ok(())));
        // a page tree is created under `managed_sem` for writing (managed plan S4a), its pages under the page-tree lock
        let mut w = ManagedWrite::lock();
        let Some((ti, owner)) = ({
            let mut g = PtGuard::lock();
            alloc_tree(&w, &mut g, token, gpu_id, gpu).map(|ti| (ti, trees(&mut g).as_slice()[ti].owner))
        }) else {
            return Ok(Err(status::NO_MEMORY));
        };
        // H4: the owner's uvm_managed=1 blocks go into the new tree before its page directory is set (the GPU has
        // never walked it, so no invalidate); a block missing here would be a fatal GPU fault without mode 3. Stage
        // S4b: lazy ranges are left to this GPU's faults when it services them, else populated and mapped now
        let st = uvm_managed::map_into_new_tree(&mut w, owner, ti, ready);
        if let Some(Err(why)) = readiness
            && uvm_managed::has_lazy(&w, owner)
        {
            lazy_tree_note(gpu_id, why as u32);
        }
        if st != status::OK {
            let mut g = PtGuard::lock();
            trees(&mut g).as_mut_slice()[ti].destroy();
            return Ok(Err(st));
        }
        Ok(Ok(token))
    }

    fn set_page_directory(&mut self, gpu_va_space: u64) -> Result<NvStatus, Unavailable> {
        // read under the page-tree lock; the RPC runs without it
        let Some((gpu_id, root)) = tree_target(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        if root == 0 {
            return Ok(status::INVALID_STATE);
        }
        let client = (gpu_va_space >> 32) as u32;
        let handle = gpu_va_space as u32;
        let st = unsafe { rmapi_node::set_vaspace_page_directory(client, handle, Some(root)) };
        // the UVM kernel channel's first registered page directory gets its pushed TLB invalidate probe (managed plan
        // S2, unknown U7); nothing changes for this VA space whatever it does
        #[cfg(not(nv_rs_edu_guest))]
        if st == status::OK {
            crate::ga10x_uvmch::vaspace_registered(gpu_id, root);
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = (gpu_id, root);
        Ok(st)
    }

    fn destroy_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable> {
        let client = (gpu_va_space >> 32) as u32;
        let handle = gpu_va_space as u32;
        // managed plan S4a ("Tree destroy detaches under write, does the UNSET RPC outside, then frees under write"):
        // detached under `managed_sem` for writing, so a fault servicer that found the tree has finished with it and
        // the next one no longer finds it (its faults are cancelled, never mapped into a tree that goes)
        let root = {
            let _w = ManagedWrite::lock();
            let mut g = PtGuard::lock();
            find_tree_mut(&mut g, gpu_va_space).map(|t| {
                t.detached = true;
                t.root_phys
            })
        };
        // `uvm_r620_faults` 2 or 3 (managed plan S3b): channels of this VA space still in the fault handler's instance
        // table leave it and the replayable buffer is flushed before the UNSET, as stock flushes a VA space's channels'
        // faults before its page directory goes; nothing in modes 0 and 1
        #[cfg(not(nv_rs_edu_guest))]
        if crate::uvm_r620::registers()
            && let Some(root) = root
        {
            crate::uvm_r620::tree_destroyed(root);
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = root;
        let _st = unsafe { rmapi_node::set_vaspace_page_directory(client, handle, None) };
        // A GSP-client GPU (GA10x, R620 Ada): when GSP-RM refused the UNSET, its channels may still walk the tree: it is
        // kept (a leak, not a reuse; it stays detached)
        #[cfg(not(nv_rs_edu_guest))]
        if _st != status::OK && tree_target(gpu_va_space).is_some_and(|(gpu_id, _)| {
            crate::gsp_route::ga10x_gpu(gpu_id) || crate::gsp_client::is_gsp_client(gpu_id)
        }) {
            return Ok(());
        }
        // what the tree owes goes before it does; a failed invalidate keeps it (a leak, not a reuse)
        if !invalidate_before_destroy(gpu_va_space) {
            return Ok(());
        }
        let _w = ManagedWrite::lock();
        let mut g = PtGuard::lock();
        if let Some(tree) = find_tree_mut(&mut g, gpu_va_space) {
            tree.destroy();
        }
        Ok(())
    }

    fn map_external(
        &mut self,
        gpu_va_space: u64,
        memory: &RmUserObject,
        base: u64,
        length: u64,
        offset: u64,
        attributes: &MappingAttributes,
    ) -> Result<Result<u32, NvStatus>, Unavailable> {
        let Some((is_video, mem_gpu_id, token_or_vram, size, obj_pte_kind)) =
            (unsafe { rmapi_node::lookup_memory(memory.client, memory.object) })
        else {
            return Ok(Err(status::INVALID_ARGUMENT));
        };
        if offset.checked_add(length).is_none_or(|end| end > size) {
            return Ok(Err(status::INVALID_ARGUMENT));
        }
        if tree_target(gpu_va_space).is_none() {
            return Ok(Err(status::INVALID_STATE));
        }
        // `nvUvmInterfaceDupMemory` before any PTE (uvm_map_external.c:896-922): the mapping holds a reference on the
        // RM memory, so freeing the handle keeps the frames (or pages) allocated until the last piece is unmapped
        let Some(pin) = (unsafe { rmapi_node::uvm_pin(memory.client, memory.object) }) else {
            return Ok(Err(status::NO_MEMORY));
        };
        let source = External {
            is_video,
            gpu_id: mem_gpu_id,
            token_or_vram,
            pte_kind: obj_pte_kind,
        };
        // the PTEs under the page-tree lock, the invalidate after it (managed plan S4a)
        let (st, gpu_id, root) = {
            let mut g = PtGuard::lock();
            let Some(tree) = find_tree_mut(&mut g, gpu_va_space) else {
                drop(g);
                unsafe { rmapi_node::uvm_pin_put(pin) };
                return Ok(Err(status::INVALID_STATE));
            };
            let st = write_external_ptes(tree, &source, base, length, offset, attributes);
            if st != status::OK {
                // stock's error path, uvm_ext_gpu_map_destroy (uvm_map_external.c:977-979): the PTEs written so far
                // are cleared and invalidated (the range held no other mapping: uvm_unmap_external_in_range emptied
                // it), then the reference goes
                tree.unmap_range(base, length);
            }
            (st, tree.gpu_id, tree.root_phys)
        };
        if st != status::OK {
            unsafe {
                rmapi_node::flush_gpu_tlb(gpu_id, root, PteUpdate::Downgrade);
                rmapi_node::uvm_pin_put(pin);
            }
            return Ok(Err(st));
        }
        unsafe { rmapi_node::flush_gpu_tlb(gpu_id, root, PteUpdate::Upgrade) };
        Ok(Ok(pin))
    }

    fn unmap_external(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<(), Unavailable> {
        let target = {
            let mut g = PtGuard::lock();
            find_tree_mut(&mut g, gpu_va_space).map(|tree| {
                tree.unmap_range(base, length);
                (tree.gpu_id, tree.root_phys)
            })
        };
        if let Some((gpu_id, root)) = target {
            // the memory is the client's RM object: when this invalidate fails, the R620 GPU counts as holding stale
            // translations and RM keeps the memory freed meanwhile (`gsp_client::r620_tlb_stale`: system pages in
            // `KernelOs::free_pages`, video frames in `Table::release_backing`), including the frames whose last
            // reference `release_external` drops right after this
            unsafe { rmapi_node::flush_gpu_tlb(gpu_id, root, PteUpdate::Downgrade) };
        }
        Ok(())
    }

    fn retain_external(&mut self, pin: u32) -> Result<(), Unavailable> {
        if unsafe { rmapi_node::uvm_pin_get(pin) } {
            Ok(())
        } else {
            // the split is not made: the mapping keeps its one piece and its reference
            Err(Unavailable("UVM external mapping reference missing"))
        }
    }

    fn release_external(&mut self, pin: u32) -> Result<(), Unavailable> {
        // after the PTE clear and the downgrade invalidate of `unmap_external` (uvm_ext_gpu_map_destroy, then
        // uvm_ext_gpu_map_free_internal's kref put, uvm_map_external.c:1241-1242)
        unsafe { rmapi_node::uvm_pin_put(pin) };
        Ok(())
    }

    fn retain_channel(
        &mut self,
        _gpu_va_space: u64,
        _channel: &RmUserObject,
    ) -> Result<Result<ChannelInfo, NvStatus>, Unavailable> {
        Err(Unavailable("use retain_channel_into"))
    }

    fn retain_channel_into(
        &mut self,
        _gpu_va_space: u64,
        channel: &RmUserObject,
        out: &mut ChannelInfo,
    ) -> Result<NvStatus, Unavailable> {
        // a GA10x channel lives in GSP-RM; its context buffers come from the kernel side (ga10x_objects.rs)
        #[cfg(not(nv_rs_edu_guest))]
        if crate::gsp_route::ga10x_retain_into(channel.client, channel.object, out) {
            // `uvm_r620_faults` 2 or 3 (managed plan S3b): the channel enters the fault handler's instance table with
            // its GPU VA space's PDB (`uvm_parent_gpu_add_user_channel`); nothing in modes 0 and 1
            if crate::uvm_r620::registers()
                && let Some((_, root)) = tree_target(_gpu_va_space)
            {
                crate::uvm_r620::channel_entered(root, out);
            }
            return Ok(status::OK);
        }
        let (runlist_id, group_id, _chid, _inst_addr, ctx_vram, ctx_size) =
            match unsafe { rmapi_node::lookup_channel(channel.client, channel.object) } {
                Ok(found) => found,
                Err(st) => return Ok(st),
            };
        // channel_alloc already wrote the exact GV100 PDB words (0x200..0x20c, 0x298, 0x2a0..)
        // via channel_image::PdbWords using the PageDir committed in set_page_directory.
        out.token = (u64::from(channel.client) << 32) | u64::from(channel.object);
        out.runlist_id = runlist_id;
        out.tsg = Some(group_id);
        if runlist_id == 0 && ctx_vram != 0 && ctx_size != 0 {
            out.resources[0] = ChannelResource {
                id: 0,
                descriptor: ctx_vram,
                alignment: PAGE_4K,
                size: ctx_size,
                page_size: PAGE_4K,
            };
            out.resource_count = 1;
        } else {
            out.resource_count = 0;
        }
        Ok(status::OK)
    }

    #[inline(never)]
    fn map_channel_resource(
        &mut self,
        gpu_va_space: u64,
        resource: &ChannelResource,
        va: u64,
    ) -> Result<NvStatus, Unavailable> {
        let (gpu_id, root) = {
            let mut g = PtGuard::lock();
            let Some(tree) = find_tree_mut(&mut g, gpu_va_space) else {
                return Ok(status::OK);
            };
            if resource.descriptor == 0 || resource.size == 0 {
                return Ok(status::OK);
            }
            // bit 63 of a GA10x resource address marks system memory (the FECS event buffer)
            let (descriptor, video) = (resource.descriptor & !(1u64 << 63), resource.descriptor >> 63 == 0);
            let pages = resource.size / PAGE_4K;
            for i in 0..pages {
                if !tree.map_page_4k(
                    va + i * PAGE_4K,
                    descriptor + i * PAGE_4K,
                    video,
                    Protection::ReadWriteAtomic,
                    true,
                ) {
                    return Ok(status::NO_MEMORY);
                }
            }
            (tree.gpu_id, tree.root_phys)
        };
        // the R620 GPU: one invalidate for all of the registration's new resources (flush_channel_maps); the GV100 and
        // GA10x paths keep theirs per resource
        #[cfg(not(nv_rs_edu_guest))]
        if crate::gsp_client::r620_gpu(gpu_id) {
            return Ok(status::OK);
        }
        unsafe { rmapi_node::flush_gpu_tlb(gpu_id, root, PteUpdate::Upgrade) };
        Ok(status::OK)
    }

    /// The R620 GPU's invalidate after `register_channel` mapped every new resource, before the bind: stock waits once
    /// for all of them (uvm_user_channel_map_resources, uvm_user_channel.c:490-539). A failed map skips it; the
    /// teardown's `unmap_channel_resource` then invalidates (Downgrade) before anything goes.
    fn flush_channel_maps(&mut self, gpu_va_space: u64) -> Result<(), Unavailable> {
        #[cfg(not(nv_rs_edu_guest))]
        if let Some((gpu_id, root)) = tree_target(gpu_va_space)
            && crate::gsp_client::r620_gpu(gpu_id)
        {
            unsafe { rmapi_node::flush_gpu_tlb(gpu_id, root, PteUpdate::Upgrade) };
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = gpu_va_space;
        Ok(())
    }

    fn unmap_channel_resource(
        &mut self,
        gpu_va_space: u64,
        va: u64,
        size: u64,
    ) -> Result<(), Unavailable> {
        let gpu_id = {
            let mut g = PtGuard::lock();
            find_tree_mut(&mut g, gpu_va_space).map(|tree| {
                for i in 0..(size / PAGE_4K) {
                    tree.unmap_page_4k(va + i * PAGE_4K);
                }
                tree.gpu_id
            })
        };
        // the R620 GPU: a downgrade is invalidated before the context buffers can go (the GV100 and GA10x paths keep
        // theirs as they were)
        #[cfg(not(nv_rs_edu_guest))]
        if let Some(gpu_id) = gpu_id {
            let _ = crate::gsp_client::r620_flush_tlb(gpu_id, PteUpdate::Downgrade);
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = gpu_id;
        Ok(())
    }

    fn bind_channel(
        &mut self,
        channel: u64,
        resources: &[(u32, u64)],
    ) -> Result<NvStatus, Unavailable> {
        let client = (channel >> 32) as u32;
        let handle = channel as u32;
        // GA10x: GSP-RM binds the buffers at UVM's VAs (PROMOTE_CTX); the mappings are in place
        #[cfg(not(nv_rs_edu_guest))]
        if let Some(st) = crate::gsp_route::ga10x_bind(client, handle, resources) {
            return Ok(NvStatus(st));
        }
        let gpu_id = match unsafe { rmapi_node::channel_gpu_id(client, handle) } {
            Ok(id) => id,
            Err(st) => return Ok(st),
        };
        // Map the 3 global GR circular buffers (BUNDLE_CB, PAGEPOOL, ATTRIBUTE_CB) referenced by the saved golden context
        // image once per V2 VA space, before promoting the channel context so OOM leaves channel state untouched and
        // fails the current bind while preserving retry on a later bind. The PTEs under the page-tree lock, the
        // invalidate after it.
        let failed = if resources.is_empty() {
            None
        } else {
            let globals = unsafe { rmapi_node::global_ctx_buffers_phys(gpu_id) };
            let mut g = PtGuard::lock();
            match find_tree_by_client_and_gpu_mut(&mut g, client, gpu_id) {
                Some(tree) if !tree.globals_mapped => {
                    if map_global_ctx_buffers(tree, &globals) {
                        tree.globals_mapped = true;
                        None
                    } else {
                        Some((tree.gpu_id, tree.root_phys))
                    }
                }
                _ => None,
            }
        };
        if let Some((tree_gpu, root)) = failed {
            unsafe { rmapi_node::flush_gpu_tlb(tree_gpu, root, PteUpdate::Upgrade) };
            return Ok(status::NO_MEMORY);
        }
        let (st, gpu_id) = unsafe { rmapi_node::bind_channel_context(client, handle, resources) };
        let target = {
            let mut g = PtGuard::lock();
            find_tree_by_client_and_gpu_mut(&mut g, client, gpu_id).map(|t| (t.gpu_id, t.root_phys))
        };
        if let Some((tree_gpu, root)) = target {
            unsafe { rmapi_node::flush_gpu_tlb(tree_gpu, root, PteUpdate::Upgrade) };
        }
        Ok(st)
    }

    fn stop_channel(&mut self, channel: u64) -> Result<(), Unavailable> {
        let client = (channel >> 32) as u32;
        let handle = channel as u32;
        // bImmediate = va_space->user_channel_stops_are_immediate (uvm_user_channel.c:789-790): 0, as the VA space is
        // zero-allocated (uvm_va_space.c:246, field at uvm_va_space.h:367) and only the UVM_TEST_MAKE_CHANNEL_STOPS_
        // IMMEDIATE test ioctl (uvm_test.c:93), which this node does not implement, sets it
        unsafe { rmapi_node::stop_channel_context(client, handle, false) };
        Ok(())
    }

    fn release_channel(&mut self, _channel: u64) -> Result<(), Unavailable> {
        // `uvm_r620_faults` 2 or 3 (managed plan S3b): the channel leaves the fault handler's instance table and, a GR
        // channel, the buffer is flushed (`uvm_deferred_free_object_channel`, uvm_va_space.c:2043-2066); nothing in
        // modes 0 and 1
        #[cfg(not(nv_rs_edu_guest))]
        if crate::uvm_r620::registers() {
            crate::uvm_r620::channel_released(_channel);
        }
        Ok(())
    }

    #[inline(never)]
    fn semaphore_pool_alloc(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        Ok(table.alloc(owner, base, length))
    }

    fn semaphore_pool_map_kernel(&mut self, _base: u64, _gpu: u8) -> Result<NvStatus, Unavailable> {
        Ok(status::OK)
    }

    #[inline(never)]
    fn semaphore_pool_map_user(
        &mut self,
        base: u64,
        gpu_va_space: u64,
        protection: Protection,
        cached: bool,
    ) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        let Some(pool_idx) = table.find_pool(owner, base) else {
            return Ok(status::INVALID_ADDRESS);
        };
        let (gpu_id, root) = {
            let mut g = PtGuard::lock();
            let Some(tree) = find_tree_mut(&mut g, gpu_va_space) else {
                return Ok(status::INVALID_STATE);
            };
            for slot in table.pages.iter() {
                if slot.pool == pool_idx as u32 {
                    let va = base + u64::from(slot.index) * PAGE_4K;
                    let dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, slot.cpu) };
                    if dma == 0 || !tree.map_page_4k(va, dma, false, protection, cached) {
                        return Ok(status::NO_MEMORY);
                    }
                }
            }
            (tree.gpu_id, tree.root_phys)
        };
        unsafe { rmapi_node::flush_gpu_tlb(gpu_id, root, PteUpdate::Upgrade) };
        Ok(status::OK)
    }

    fn semaphore_pool_unmap_user(
        &mut self,
        base: u64,
        gpu_va_space: u64,
    ) -> Result<(), Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        if let Some(pool_idx) = table.find_pool(owner, base) {
            let length = table.pools.as_slice()[pool_idx].length;
            let target = {
                let mut g = PtGuard::lock();
                find_tree_mut(&mut g, gpu_va_space).map(|tree| {
                    for i in 0..(length / PAGE_4K) {
                        tree.unmap_page_4k(base + i * PAGE_4K);
                    }
                    (tree.gpu_id, tree.root_phys)
                })
            };
            // a failed invalidate leaves translations to the pool's pages in the GPU's TLBs: they are kept when the
            // pool goes (a leak, not a reuse), as a refused UNSET_PAGE_DIRECTORY keeps the page tree
            if let Some((gpu_id, root)) = target
                && !unsafe { rmapi_node::flush_gpu_tlb(gpu_id, root, PteUpdate::Downgrade) }
            {
                table.pools.as_mut_slice()[pool_idx].gpu_stale = true;
            }
        }
        Ok(())
    }

    fn semaphore_pool_map_cpu(&mut self, base: u64) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let vma = unsafe { *ptr::addr_of!(CURRENT_MMAP_VMA) };
        if vma.is_null() {
            return Ok(status::INVALID_STATE);
        }
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        let Some(pool_idx) = table.find_pool(owner, base) else {
            return Ok(status::INVALID_ADDRESS);
        };
        for slot in table.pages.iter() {
            if slot.pool == pool_idx as u32 {
                let va = base + u64::from(slot.index) * PAGE_4K;
                if unsafe { nv_rs_uvm_insert_page(vma, va, slot.cpu) } != 0 {
                    return Ok(status::NO_MEMORY);
                }
            }
        }
        Ok(status::OK)
    }

    fn semaphore_pool_free(&mut self, base: u64) -> Result<(), Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        table.free(owner, base);
        Ok(())
    }

    fn map_sked_reflected(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        let (gpu_id, root) = {
            let mut g = PtGuard::lock();
            let Some(tree) = find_tree_mut(&mut g, gpu_va_space) else {
                return Ok(status::INVALID_STATE);
            };
            let pages = length / PAGE_4K;
            for i in 0..pages {
                if !tree.map_sked_reflected_4k(base + i * PAGE_4K) {
                    return Ok(status::NO_MEMORY);
                }
            }
            (tree.gpu_id, tree.root_phys)
        };
        unsafe { rmapi_node::flush_gpu_tlb(gpu_id, root, PteUpdate::Upgrade) };
        Ok(status::OK)
    }

    fn unmap_sked_reflected(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<(), Unavailable> {
        let target = {
            let mut g = PtGuard::lock();
            find_tree_mut(&mut g, gpu_va_space).map(|tree| {
                for i in 0..(length / PAGE_4K) {
                    tree.unmap_page_4k(base + i * PAGE_4K);
                }
                (tree.gpu_id, tree.root_phys)
            })
        };
        if let Some((gpu_id, root)) = target {
            unsafe { rmapi_node::flush_gpu_tlb(gpu_id, root, PteUpdate::Downgrade) };
        }
        Ok(())
    }

    #[inline(never)]
    fn managed_map_cpu_gpu(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        // stage S4b: `uvm_managed=2` with every GPU of the owner servicing faults maps only the block table, without
        // the 256 MiB bound the eager modes keep (`managed::mmap_length_ok`); decided before `managed_sem`
        let lazy = lazy_mmap(owner);
        if !nv_rs_core::uvm::managed::mmap_length_ok(lazy, length) {
            return Ok(status::NO_MEMORY);
        }
        let vma = unsafe { *ptr::addr_of!(CURRENT_MMAP_VMA) };
        if vma.is_null() {
            return Ok(status::INVALID_STATE);
        }
        // a managed mmap is a writer of the range table (managed plan S4a: `managed_sem` for writing)
        let mut w = ManagedWrite::lock();
        // uvm_managed=1 on the R620 GPU: blocks, chunk DMA mappings, block PTEs, CPU pages on fault, the 256 MiB bound
        // (allocation is eager); uvm_managed=2 lazily (stage S4b): the block table only
        if uvm_managed::eligible(owner) {
            let mapping = unsafe { nv_rs_uvm_vma_mapping(vma) };
            return Ok(uvm_managed::map_range(&mut w, owner, mapping, base, length, lazy));
        }
        let table = ranges_mut(&mut w);
        let slot_idx = if let Some(idx) = table.iter().position(|e| !e.active && !e.retired) {
            idx
        } else {
            let Some(idx) = table.push(ManagedRange::empty()) else {
                return Ok(status::NO_MEMORY);
            };
            idx
        };
        let pages = (length / PAGE_4K) as usize;
        let ptr_array = unsafe {
            nv_rs_uvm_kvzalloc(pages.saturating_mul(mem::size_of::<*mut c_void>()))
                .cast::<*mut c_void>()
        };
        if ptr_array.is_null() {
            return Ok(status::NO_MEMORY);
        }
        let on_demand = unsafe { rmapi_node::is_replayable_fault_buffer_enabled() };
        let mut allocated = 0usize;
        let mut failed = false;
        {
            // the PTEs under the page-tree lock; every invalidate below runs after it
            let mut g = PtGuard::lock();
            let trees = trees(&mut g);
            for i in 0..pages {
                let mut phys = 0u64;
                let mut cpu: *mut c_void = ptr::null_mut();
                if unsafe { nv_rs_uvm_alloc_pt_page(&mut phys, &mut cpu) } != 0 {
                    failed = true;
                    break;
                }
                unsafe { ptr::write(ptr_array.add(i), cpu) };
                allocated = i + 1;
                let va = base + (i as u64) * PAGE_4K;
                if unsafe { nv_rs_uvm_insert_page(vma, va, cpu) } != 0 {
                    failed = true;
                    break;
                }
                if !on_demand {
                    for tree in trees.iter_mut() {
                        if tree.active && tree.owner == owner {
                            let dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
                            if dma == 0
                                || !tree.map_page_4k(va, dma, false, Protection::ReadWriteAtomic, false)
                            {
                                failed = true;
                                break;
                            }
                        }
                    }
                }
                if failed {
                    break;
                }
            }
            if failed && !on_demand {
                for i in 0..allocated {
                    for tree in trees.iter_mut() {
                        if tree.active && tree.owner == owner {
                            tree.unmap_page_4k(base + (i as u64) * PAGE_4K);
                        }
                    }
                }
            }
        }
        if failed {
            // the GPU mappings went above and are invalidated before the pages go; pages a GPU may still reach (its
            // invalidate failed) are kept, a leak rather than a reuse, and a deferred invalidate keeps them in the slot
            // until it ran
            let flush = if on_demand {
                TlbFlush::Done
            } else {
                flush_owner_trees(owner, PteUpdate::Downgrade)
            };
            let range = &mut ranges_mut(&mut w).as_mut_slice()[slot_idx];
            *range = ManagedRange {
                active: false,
                retired: false,
                owner,
                base,
                pages: pages as u32,
                cpu_pages: ptr_array,
                ..ManagedRange::empty()
            };
            retire_managed_range(range, flush);
            return Ok(status::NO_MEMORY);
        }
        if !on_demand {
            flush_owner_trees(owner, PteUpdate::Upgrade);
        }
        ranges_mut(&mut w).as_mut_slice()[slot_idx] = ManagedRange {
            active: true,
            retired: false,
            owner,
            base,
            pages: pages as u32,
            cpu_pages: ptr_array,
            ..ManagedRange::empty()
        };
        if on_demand {
            unsafe { nv_rs_uvm_fault_poll_start() };
        }
        Ok(status::OK)
    }

    fn managed_unmap(&mut self, base: u64) -> Result<(), Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let mut w = ManagedWrite::lock();
        if let Some(slot) = ranges_mut(&mut w)
            .iter_mut()
            .find(|e| e.active && e.owner == owner && e.base == base)
        {
            free_managed_range_slot(slot);
        }
        Ok(())
    }

    fn managed_range_tracked(&mut self, base: u64) -> bool {
        uvm_managed::take_tracked(base)
    }

    fn managed_unmap_range(&mut self, start: u64, end: u64) -> Result<(), Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let mut w = ManagedWrite::lock();
        uvm_managed::close_range(&mut w, owner, start, end);
        Ok(())
    }

    fn semaphore_pool_release(&mut self, addr: u64, payload: u32) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        let Some(pool_idx) = table.pools.iter().position(|p| {
            p.active && p.owner == owner && addr >= p.base && addr + 4 <= p.base + p.length
        }) else {
            return Ok(status::INVALID_ADDRESS);
        };
        let rel = addr - table.pools.as_slice()[pool_idx].base;
        let page_idx = (rel / PAGE_4K) as u32;
        let page_off = (rel % PAGE_4K) as u32;
        for slot in table.pages.iter() {
            if slot.pool == pool_idx as u32 && slot.index == page_idx && !slot.cpu.is_null() {
                unsafe { nv_rs_uvm_write32(slot.cpu, page_off, payload) };
                return Ok(status::OK);
            }
        }
        Ok(status::INVALID_ADDRESS)
    }

    #[inline(never)]
    fn managed_prefetch_gpu(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        managed_map_gpu(gpu_va_space, base, length, nv_rs_core::uvm::managed::Need::MigrateToGpu)
    }

    /// SET_ACCESSED_BY of a GPU: as `managed_prefetch_gpu`, except that a lazy range's blocks without backing stay
    /// without it (stage S4b, `managed::steps(AccessedBy)`, as stock maps only resident pages); an eager range's are
    /// all backed, so it maps the same.
    fn managed_map_accessed_by(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        managed_map_gpu(gpu_va_space, base, length, nv_rs_core::uvm::managed::Need::AccessedBy)
    }

    /// UVM_MIGRATE to the CPU (stages S4b / S5 / S6): in mode 2 populates lazy blocks on CPU; in modes 3–4 runs the
    /// S5/S6 CPU migration planner (revoke VID -> CE copy -> map CPU via `MAKE_RESIDENT_AND_MAP` under `mmap_read_lock`).
    fn managed_populate_cpu(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        let m = uvm_managed::mode();
        if !(2..=nv_rs_core::uvm::managed::MANAGED_MODE_MAX).contains(&m) || length == 0 {
            return Ok(status::OK);
        }
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let mmap_locked = unsafe { *ptr::addr_of!(CURRENT_MMAP_LOCKED) };
        let end = base.saturating_add(length);
        let r = ManagedRead::lock();
        for range in ranges(&r).iter() {
            let r_end = range.base + u64::from(range.pages) * PAGE_4K;
            if range.active && range.tracked && range.lazy && range.owner == owner && range.base < end && base < r_end {
                let res = if !range.s5.is_null() {
                    uvm_managed::migrate_to_cpu(range, base, length, mmap_locked)
                } else {
                    uvm_managed::populate_cpu(range, base, length)
                };
                if let Err(st) = res {
                    return Ok(st);
                }
            }
        }
        Ok(status::OK)
    }

    #[inline(never)]
    fn managed_unmap_gpu(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<(), Unavailable> {
        if length == 0 {
            return Ok(());
        }
        let Some((gpu_id, root, owner)) = ({
            let mut g = PtGuard::lock();
            find_tree_mut(&mut g, gpu_va_space).map(|t| (t.gpu_id, t.root_phys, t.owner))
        }) else {
            return Ok(());
        };
        // Managed memory here is always resident in system memory, and stock's migration to the CPU unmaps other
        // processors only from the pages not already resident on the destination ("Unmap all pages not resident on
        // the destination", uvm_va_block_make_resident_copy, uvm_va_block.c:4792-4804): for these pages it unmaps
        // nothing. On the R620 GPU nothing could map them back without the S4a servicer: clearing the PTEs made the
        // next GPU access a fatal fault (managed plan hazard H3). So the R620 GPU keeps its mappings, in every
        // uvm_managed mode; a uvm_managed=1 range keeps them on every GPU (its blocks stay mapped in every owner
        // tree). The GV100 path, whose fault ring maps eager pages back, is unchanged. Debug only
        // (`uvm_r620_test_revoke=1` with `uvm_r620_faults=3` servicing): the tracked blocks' PTEs of this tree are
        // really cleared, so the GPU's next access faults and the servicer maps them back.
        #[cfg(not(nv_rs_edu_guest))]
        if crate::gsp_client::r620_gpu(gpu_id) {
            if crate::uvm_r620::test_revoke_active(gpu_id) {
                let r = ManagedRead::lock();
                let n = uvm_managed::revoke(&r, gpu_va_space, base, length);
                drop(r);
                crate::uvm_r620::revoked(gpu_id, base, length, n);
            }
            return Ok(());
        }
        let r = ManagedRead::lock();
        let table = ranges(&r);
        let tracked = |va: u64| {
            table.iter().any(|r| {
                r.active
                    && r.tracked
                    && r.owner == owner
                    && va >= r.base
                    && va < r.base + u64::from(r.pages) * PAGE_4K
            })
        };
        {
            let mut g = PtGuard::lock();
            let Some(tree) = find_tree_mut(&mut g, gpu_va_space) else {
                return Ok(());
            };
            let pages = length / PAGE_4K;
            for i in 0..pages {
                let va = base + i * PAGE_4K;
                if !tracked(va) {
                    tree.unmap_page_4k(va);
                }
            }
        }
        // the pages stay with the managed range; it invalidates again before they go
        unsafe { rmapi_node::flush_gpu_tlb(gpu_id, root, PteUpdate::Downgrade) };
        Ok(())
    }

    fn residency_samples(
        &mut self,
        _page_addresses: u64,
        _page_status: u64,
        count: u64,
    ) -> Result<NvStatus, Unavailable> {
        let samples = current_residency()?;
        if samples.count != count {
            return Err(Unavailable("UVM_QUERY_RESIDENCY samples copied for another count"));
        }
        Ok(match samples.result {
            0 => status::OK,
            1 => status::NO_MEMORY,
            _ => status::INVALID_ARGUMENT,
        })
    }

    fn residency_sample(&mut self, index: u64) -> Result<(u64, i32), Unavailable> {
        let samples = current_residency()?;
        if samples.result != 0
            || index >= samples.count
            || samples.addresses.is_null()
            || samples.status.is_null()
        {
            return Err(Unavailable("UVM_QUERY_RESIDENCY sample that was not copied"));
        }
        // both arrays hold `count` entries
        let index = index as usize;
        Ok(unsafe {
            (
                ptr::read(samples.addresses.add(index)),
                ptr::read(samples.status.add(index)),
            )
        })
    }

    fn numa_node_count(&mut self) -> u32 {
        unsafe { nv_rs_uvm_nr_node_ids() }
    }

    /// The page `managed_map_cpu_gpu` allocated for `address` (system memory, allocated when the
    /// range was mapped), on the node `page_to_nid` names.
    fn managed_page_cpu_node(&mut self, address: u64) -> Result<Option<i32>, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let r = ManagedRead::lock();
        let table = ranges(&r);
        // uvm_managed=1: the page's block chunk
        if let Some(node) = uvm_managed::page_node(table, owner, address) {
            return Ok(Some(node));
        }
        let Some(range) = table.iter().find(|r| {
            r.active
                && r.owner == owner
                && address >= r.base
                && address - r.base < u64::from(r.pages) * PAGE_4K
        }) else {
            return Ok(None);
        };
        if range.cpu_pages.is_null() {
            return Ok(None);
        }
        let cpu = unsafe { ptr::read(range.cpu_pages.add(((address - range.base) / PAGE_4K) as usize)) };
        if cpu.is_null() {
            return Ok(None);
        }
        Ok(Some(unsafe { nv_rs_uvm_page_nid(cpu) }))
    }

    /// Stage S5/S6 `UVM_QUERY_RESIDENCY` backend hook (`uvm_va_range.c:941-985`): reports VRAM (`ProcessorId::Gpu`)
    /// as well as CPU NUMA residency for `uvm_managed=3|4` ranges, delegating modes 0–2 to `managed_page_cpu_node`.
    fn managed_page_residency(
        &mut self,
        address: u64,
    ) -> Result<Option<(nv_rs_core::uvm::va_space::ProcessorId, i32)>, Unavailable> {
        if !nv_rs_core::uvm::managed::is_vram_mode(uvm_managed::mode()) {
            return Ok(self
                .managed_page_cpu_node(address)?
                .map(|node| (nv_rs_core::uvm::va_space::ProcessorId::Cpu, node)));
        }
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let r = ManagedRead::lock();
        let table = ranges(&r);
        if let Some(res) = uvm_managed::page_residency(table, owner, address) {
            return Ok(res);
        }
        drop(r);
        Ok(self
            .managed_page_cpu_node(address)?
            .map(|node| (nv_rs_core::uvm::va_space::ProcessorId::Cpu, node)))
    }

    /// Stage S5/S6 policy mirror: updates `S5Block::policy` under `ManagedRead -> BlockGuard` whenever a range's
    /// `ManagedPolicy` changes (`SET_PREFERRED_LOCATION`, `SET_ACCESSED_BY`, `READ_DUPLICATION`).
    fn managed_policy_changed(
        &mut self,
        base: u64,
        length: u64,
        policy: &nv_rs_core::uvm::va_space::ManagedPolicy,
    ) {
        if !nv_rs_core::uvm::managed::is_vram_mode(uvm_managed::mode()) || length == 0 {
            return;
        }
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let r = ManagedRead::lock();
        uvm_managed::update_policy(&r, owner, base, length, policy);
    }
}

#[derive(Clone, Copy)]
struct ManagedRange {
    active: bool,
    /// Unmapped, but a GPU's invalidate was deferred (`TLB_FLUSH_PENDING`): the slot keeps the pages and
    /// `cpu_pages` until [`run_deferred_tlb_flush`] ran it, and is not reused before.
    retired: bool,
    owner: usize,
    base: u64,
    pages: u32,
    cpu_pages: *mut *mut c_void,
    /// `uvm_managed=1..3`: backed in blocks (`blocks`, `nblocks`) instead of `cpu_pages`, and following its VMA's
    /// splits (`uvm_managed.rs`). `base` and `pages` stay the extent of the original mmap.
    tracked: bool,
    blocks: *mut uvm_managed::BlockBacking,
    nblocks: u32,
    /// `uvm_managed=2..3` (stage S4b / S5): a tracked range whose blocks get their backing on first use, not at mmap.
    lazy: bool,
    /// Per-file `struct address_space *` (`vma->vm_file->f_mapping`), alive until `nv_rs_uvm_file_release` finishes
    /// freeing every range of `owner`; used for S5 `PlanStep::UnmapCpu`, `UVM_MIGRATE -> CPU`, and session-stop zap.
    mapping: *mut c_void,
    /// Stage S5 (`uvm_managed=3` lazy ranges only): per-block `S5Block` residency + prefetch + policy table.
    /// Null in modes 0, 1, 2 (zero memory or behavior impact on lower modes).
    s5: *mut uvm_managed::S5Block,
}

impl ManagedRange {
    const fn empty() -> Self {
        Self {
            active: false,
            retired: false,
            owner: 0,
            base: 0,
            pages: 0,
            cpu_pages: ptr::null_mut(),
            tracked: false,
            blocks: ptr::null_mut(),
            nblocks: 0,
            lazy: false,
            mapping: ptr::null_mut(),
            s5: ptr::null_mut(),
        }
    }
}

static mut MANAGED_RANGES: KernelVec<ManagedRange> = KernelVec::new();
static TLB_FLUSH_PENDING: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// What became of a TLB invalidate, worst last: the outcome of several trees is their `max`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum TlbFlush {
    Done,
    /// The RM API lock was busy: the next UVM ioctl runs it (`TLB_FLUSH_PENDING`).
    Deferred,
    /// The R620 invalidate failed.
    Failed,
}

/// The route of a managed-path invalidate of a page tree of `gpu_id` (managed plan S2 step C): pushed on the R620
/// GPU's UVM kernel channel with `uvm_r620_kchan=2` (`uvm_channel::invalidate_route`), else the path it had.
#[cfg(not(nv_rs_edu_guest))]
fn invalidate_route(gpu_id: u32) -> InvalidateRoute {
    uvm_channel::invalidate_route(
        crate::ga10x_uvmch::mode(),
        crate::gsp_client::r620_gpu(gpu_id),
    )
}

#[cfg(nv_rs_edu_guest)]
fn invalidate_route(_gpu_id: u32) -> InvalidateRoute {
    InvalidateRoute::Worker
}

/// The pushed invalidate of the tree rooted at `root_phys` (`ga10x_uvmch::tlb_invalidate`).
#[cfg(not(nv_rs_edu_guest))]
fn pushed_invalidate(gpu_id: u32, root_phys: u64, update: PteUpdate) -> Pushed {
    crate::ga10x_uvmch::tlb_invalidate(gpu_id, root_phys, update)
}

#[cfg(nv_rs_edu_guest)]
fn pushed_invalidate(_gpu_id: u32, _root_phys: u64, _update: PteUpdate) -> Pushed {
    Pushed::NotSubmitted
}

/// The TLB invalidate of one page tree after page-table changes of kind `update`, from a path that may
/// run under `mmap_lock` (`.mmap`, `vm_ops->open`/`->close`) and so must not block on the RM API lock (lock
/// order: RM API lock, then `mmap_lock`, then the UVM lock). With `uvm_r620_kchan=2` an R620 tree's invalidate
/// is a MEM_OP pushed on the UVM kernel channel and waited for (`ga10x_uvmch::tlb_invalidate`: no runtime worker,
/// no RM request slot, only the channel's producer mutex, taken after everything the caller holds); when that does
/// not complete, or in any other mode, the path below runs as before. The R620 GPU's worker invalidate needs no RM
/// API lock (its runtime worker runs it) and always runs here; another GPU's runs when the lock is
/// free and is otherwise deferred to the next UVM ioctl (`TLB_FLUSH_PENDING`). What the changes
/// removed may be freed only after `Done`: it waits for a deferred invalidate and is kept after a
/// failed one.
fn flush_tree_tlb_nonblocking(gpu_id: u32, root_phys: u64, update: PteUpdate) -> TlbFlush {
    uvm_channel::route_invalidate(
        invalidate_route(gpu_id),
        TlbFlush::Done,
        || pushed_invalidate(gpu_id, root_phys, update),
        |_| match unsafe { rmapi_node::flush_gpu_tlb_trylock(gpu_id, root_phys, update) } {
            Some(true) => TlbFlush::Done,
            Some(false) => TlbFlush::Failed,
            None => {
                TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
                TlbFlush::Deferred
            }
        },
    )
}

/// The managed path's TLB invalidate of one page tree from a caller that holds the RM API lock (UVM ioctls and the
/// UVM file's release, before the UVM lock): with `uvm_r620_kchan=2` an R620 tree's is pushed on the UVM kernel
/// channel first, as in [`flush_tree_tlb_nonblocking`]; otherwise, or when the push does not complete,
/// `rmapi_node::flush_gpu_tlb` as before. False: the invalidate failed (what the change removed is kept).
fn flush_tree_tlb_blocking(gpu_id: u32, root_phys: u64, update: PteUpdate) -> bool {
    uvm_channel::route_invalidate(
        invalidate_route(gpu_id),
        true,
        || pushed_invalidate(gpu_id, root_phys, update),
        |_| unsafe { rmapi_node::flush_gpu_tlb(gpu_id, root_phys, update) },
    )
}

/// Frees what an unmapped managed range held, after the invalidate that removed its GPU mappings
/// ended as `flush`: the pages once no GPU can reach them, and not at all when the invalidate failed
/// (a leak, not a reuse); a deferred invalidate leaves everything in the slot, retired, for
/// [`run_deferred_tlb_flush`]. Stock likewise frees what an unmap released only after its invalidate
/// (`_gvaspaceInternalFree`, gpu_vaspace.c:1403-1409).
fn retire_managed_range(slot: &mut ManagedRange, flush: TlbFlush) {
    if slot.tracked {
        uvm_managed::retire(slot, flush);
        return;
    }
    if flush == TlbFlush::Deferred {
        slot.active = false;
        slot.retired = true;
        return;
    }
    let pages = slot.pages as usize;
    let ptr_array = slot.cpu_pages;
    if !ptr_array.is_null() {
        if flush == TlbFlush::Done {
            for i in 0..pages {
                let cpu = unsafe { ptr::read(ptr_array.add(i)) };
                if !cpu.is_null() {
                    unsafe { nv_rs_uvm_free_pt_page(cpu) };
                }
            }
        }
        unsafe { nv_rs_uvm_kvfree(ptr_array.cast()) };
    }
    *slot = ManagedRange::empty();
}

/// Runs the invalidate `flush_tree_tlb_nonblocking` deferred, on every page tree, then frees what the
/// ranges retired for it held. `blocking`: the caller holds the RM API lock (the UVM ioctl and release);
/// otherwise each tree's invalidate runs only if the lock is free, and the ranges wait again if one
/// is deferred. Only the active trees count: a tree that is gone ran what it owed before it went
/// ([`invalidate_before_destroy`]). Takes `managed_sem` for writing when something was deferred (the caller holds
/// none of it).
fn run_deferred_tlb_flush(blocking: bool) {
    if !TLB_FLUSH_PENDING.swap(false, core::sync::atomic::Ordering::AcqRel) {
        return;
    }
    let mut w = ManagedWrite::lock();
    run_deferred_tlb_flush_held(&mut w, blocking);
}

/// [`run_deferred_tlb_flush`] for the holder of `managed_sem` for writing, after it swapped `TLB_FLUSH_PENDING`.
fn run_deferred_tlb_flush_held(w: &mut ManagedWrite, blocking: bool) {
    let mut flush = TlbFlush::Done;
    let n = {
        let mut g = PtGuard::lock();
        trees(&mut g).len()
    };
    for i in 0..n {
        // each tree's target under the page-tree lock, its invalidate after it
        let target = {
            let mut g = PtGuard::lock();
            trees(&mut g)
                .as_slice()
                .get(i)
                .filter(|t| t.active)
                .map(|t| (t.gpu_id, t.root_phys))
        };
        let Some((gpu_id, root)) = target else {
            continue;
        };
        flush = flush.max(if !blocking {
            flush_tree_tlb_nonblocking(gpu_id, root, PteUpdate::Downgrade)
        } else if flush_tree_tlb_blocking(gpu_id, root, PteUpdate::Downgrade) {
            TlbFlush::Done
        } else {
            TlbFlush::Failed
        });
    }
    for slot in ranges_mut(w).iter_mut() {
        if slot.retired {
            retire_managed_range(slot, flush);
        }
    }
}

/// The invalidate of every active tree of `owner`, worst outcome; each tree's target read under the page-tree lock,
/// the invalidate run after it.
fn flush_owner_trees(owner: usize, update: PteUpdate) -> TlbFlush {
    let n = {
        let mut g = PtGuard::lock();
        trees(&mut g).len()
    };
    let mut flush = TlbFlush::Done;
    for i in 0..n {
        let target = {
            let mut g = PtGuard::lock();
            trees(&mut g)
                .as_slice()
                .get(i)
                .filter(|t| t.active && t.owner == owner)
                .map(|t| (t.gpu_id, t.root_phys))
        };
        if let Some((gpu_id, root)) = target {
            flush = flush.max(flush_tree_tlb_nonblocking(gpu_id, root, update));
        }
    }
    flush
}

/// Unmaps an active managed range from its owner's page trees and retires it after their invalidate. With
/// none of them active the pages go at once: a tree that went while the range was mapped through it was
/// invalidated first ([`invalidate_before_destroy`]). The caller holds `managed_sem` for writing (it reached `slot`
/// through [`ranges_mut`]).
fn free_managed_range_slot(slot: &mut ManagedRange) {
    if !slot.active {
        return;
    }
    if slot.tracked {
        uvm_managed::free_range(slot);
        return;
    }
    let owner = slot.owner;
    let pages = slot.pages as usize;
    let base = slot.base;
    {
        let mut g = PtGuard::lock();
        for i in 0..pages {
            for tree in trees(&mut g).iter_mut() {
                if tree.active && tree.owner == owner {
                    tree.unmap_page_4k(base + (i as u64) * PAGE_4K);
                }
            }
        }
    }
    let flush = flush_owner_trees(owner, PteUpdate::Downgrade);
    retire_managed_range(slot, flush);
}

/// What the page tree `token` owes before [`SysmemPageTree::destroy`] frees it. No invalidate reaches a
/// tree once it is gone, and freeing pages later looks only at the active trees
/// ([`run_deferred_tlb_flush`], [`free_managed_range_slot`]), so a missing tree must not hold
/// translations to pages something still frees. A deferred invalidate runs now, while the tree is still
/// active (it covers every active tree); and while a managed range of the tree's owner is still mapped
/// through it (`va_space` destroys a file's GPU VA spaces before it unmaps its managed ranges), this tree
/// is invalidated too. The caller holds the RM API lock (the UVM ioctl and file release) and none of `managed_sem`.
/// False: that invalidate failed, and the tree must stay (a leak, not a reuse): freeing the range later unmaps and
/// invalidates it again. The R620 invalidate is never deferred, and a file's managed ranges normally end
/// with their VMAs before its release, so on the R620 GPU this usually does nothing.
fn invalidate_before_destroy(token: u64) -> bool {
    run_deferred_tlb_flush(true);
    let Some((owner, gpu_id, root)) = ({
        let mut g = PtGuard::lock();
        find_tree_mut(&mut g, token).map(|t| (t.owner, t.gpu_id, t.root_phys))
    }) else {
        return true;
    };
    let mapped = {
        let r = ManagedRead::lock();
        ranges(&r).iter().any(|r| r.active && r.owner == owner)
    };
    if !mapped {
        return true;
    }
    flush_tree_tlb_blocking(gpu_id, root, PteUpdate::Downgrade)
}

/// The UVM file `owner`'s release: every managed range of it goes. Takes `managed_sem` for writing.
fn free_managed_ranges_for_owner(owner: usize) {
    let mut w = ManagedWrite::lock();
    for slot in ranges_mut(&mut w).iter_mut() {
        if slot.active && slot.owner == owner {
            free_managed_range_slot(slot);
        }
    }
}

/// On-demand `FaultPageMapper` bridging GV100 replayable MMU faults to `MANAGED_RANGES`
/// and active `PAGE_TREES`.
struct ManagedFaultMapper {
    faulting_gpu_id: u32,
}

impl FaultPageMapper for ManagedFaultMapper {
    fn set_faulting_gpu(&mut self, gpu_id: u32) {
        self.faulting_gpu_id = gpu_id;
    }

    fn map_fault_page(&mut self, fault: &CoalescedFault) -> FaultMapResult {
        let va = fault.page_va;
        // the GV100 poller holds the RM API node lock and nv_rs_uvm_lock; the range table for reading, the trees
        // under the page-tree lock (managed plan S4a order)
        let r = ManagedRead::lock();
        let table = ranges(&r);
        let Some(range) = table.iter().find(|r| {
            r.active && va >= r.base && va < r.base.saturating_add(u64::from(r.pages) * PAGE_4K)
        }) else {
            return FaultMapResult::Cancel;
        };
        let page_idx = ((va - range.base) / PAGE_4K) as usize;
        if range.cpu_pages.is_null() || page_idx >= range.pages as usize {
            return FaultMapResult::Cancel;
        }
        let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
        if cpu.is_null() {
            return FaultMapResult::Cancel;
        }
        let aligned_va_opt =
            nv_rs_core::uvm::replayable_faults::coalesce_2m_pmd_base(va, range.base, range.pages);

        let mut g = PtGuard::lock();
        let trees = trees(&mut g);
        let mut mapped_any = false;
        let mut mapped_faulting = false;
        let mut target_pdb = 0u64;
        let mut active_trees = 0u32;
        for tree in trees.iter_mut() {
            if !tree.active {
                continue;
            }
            if self.faulting_gpu_id != 0 && tree.gpu_id != self.faulting_gpu_id {
                continue;
            }
            if range.owner != 0 && tree.owner != 0 && tree.owner != range.owner {
                continue;
            }
            {
                active_trees += 1;
                let is_faulting =
                    self.faulting_gpu_id != 0 && tree.gpu_id == self.faulting_gpu_id;
                // Finding A (integrated / unified-memory THP preservation): if the
                // faulting VA lies inside a 2 MiB-aligned sub-range whose 512 backing
                // pages are DMA-contiguous and 2 MiB-aligned on this GPU, install a single
                // 2 MiB PDE0 entry instead of splitting into 512 x 4 KiB PTEs.
                if let Some(aligned_va) = aligned_va_opt {
                    let base_idx = ((aligned_va - range.base) / PAGE_4K) as usize;
                    let base_cpu = unsafe { ptr::read(range.cpu_pages.add(base_idx)) };
                    if !base_cpu.is_null() {
                        let base_dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, base_cpu) };
                        if base_dma != 0 && (base_dma & (PAGE_2M - 1)) == 0 {
                            let mut contiguous = true;
                            for i in 1..512usize {
                                let c = unsafe { ptr::read(range.cpu_pages.add(base_idx + i)) };
                                if c.is_null()
                                    || unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, c) }
                                        != base_dma + (i as u64) * PAGE_4K
                                {
                                    contiguous = false;
                                    break;
                                }
                            }
                            if contiguous {
                                let pte = mmu_v2::make_pte_4k_kind(
                                    base_dma,
                                    false,
                                    Protection::ReadWriteAtomic,
                                    false,
                                    mmu_v2::PTE_KIND_PITCH,
                                );
                                if tree.write_pte_2m(aligned_va, pte) == HugeMapResult::Mapped {
                                    mapped_any = true;
                                    if is_faulting {
                                        mapped_faulting = true;
                                    }
                                    target_pdb = tree.root_phys;
                                    continue;
                                }
                            }
                        }
                    }
                }
                let dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
                if dma != 0
                    && tree.map_page_4k(va, dma, false, Protection::ReadWriteAtomic, false)
                {
                    mapped_any = true;
                    if is_faulting {
                        mapped_faulting = true;
                    }
                    target_pdb = tree.root_phys;
                }
            }
        }
        let ok = if self.faulting_gpu_id != 0 {
            mapped_faulting
        } else {
            mapped_any
        };
        if !ok {
            return FaultMapResult::Cancel;
        }
        let pdb_phys = if active_trees == 1 { target_pdb } else { 0 };
        FaultMapResult::Mapped { pdb_phys }
    }
}

/// Services pending GV100 replayable MMU faults under `nv_rs_uvm_lock`.
/// Returns the raw fault packet count serviced in this pass.
///
/// # Safety
/// Caller holds `nv_rs_uvm_lock`; `pages_mapped_out` and `replays_out` are optional writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_service_replayable_faults(
    pages_mapped_out: *mut u32,
    replays_out: *mut u32,
    cancelled_gpu_id_out: *mut u32,
    cancelled_inst_ptr_out: *mut u64,
    cancelled_va_out: *mut u64,
) -> u32 {
    unsafe {
        if !cancelled_gpu_id_out.is_null() {
            ptr::write(cancelled_gpu_id_out, 0);
        }
        if !cancelled_inst_ptr_out.is_null() {
            ptr::write(cancelled_inst_ptr_out, 0);
        }
        if !cancelled_va_out.is_null() {
            ptr::write(cancelled_va_out, 0);
        }
        let mut mapper = ManagedFaultMapper { faulting_gpu_id: 0 };
        if let Some((summary, cancelled_gpu_id)) = rmapi_node::service_replayable_faults(&mut mapper) {
            if !pages_mapped_out.is_null() {
                ptr::write(pages_mapped_out, summary.pages_mapped);
            }
            if !replays_out.is_null() {
                ptr::write(
                    replays_out,
                    u32::from(
                        summary.replay_issued != nv_rs_core::uvm::replayable_faults::ReplayType::None,
                    ),
                );
            }
            if let Some(fatal) = summary.first_cancelled {
                if !cancelled_gpu_id_out.is_null() {
                    ptr::write(cancelled_gpu_id_out, cancelled_gpu_id);
                }
                if !cancelled_inst_ptr_out.is_null() {
                    ptr::write(cancelled_inst_ptr_out, fatal.inst_ptr);
                }
                if !cancelled_va_out.is_null() {
                    ptr::write(cancelled_va_out, fatal.page_va);
                }
            }
            summary.raw_fetched
        } else {
            0
        }
    }
}

/// One pass of the R620 replayable fault buffer's poller (managed plan S3b, `uvm_r620_faults=2`; `uvm_r620::poll`) and
/// when the work runs next, `r620_poll::NextPoll::encode`: 1 at once (entries were fetched), `POLL_SHORT_FLAG` | us
/// after a short sleep (an empty pass inside the active window), 0 after a jiffy. Without a registered buffer (every
/// other mode) it does nothing and answers 0. The QEMU guest's stub answers at once, short and jiffy in turn, so its
/// start/stop test runs the work item through each.
///
/// # Safety
/// Called only by `nv_rs_uvm_r620_fault_work` (uvm_node.c), which holds the fault service mutex around it and none of
/// the RM API node's lock, `nv_rs_uvm_lock` or `mmap_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_r620_fault_service() -> u32 {
    #[cfg(not(nv_rs_edu_guest))]
    {
        crate::uvm_r620::poll().encode()
    }
    #[cfg(nv_rs_edu_guest)]
    {
        use nv_rs_core::uvm::r620_poll::{NextPoll, SHORT_POLL_US};
        let pass = GUEST_R620_FAULT_PASSES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        match pass % 3 {
            0 => NextPoll::Now,
            1 => NextPoll::Short(SHORT_POLL_US),
            _ => NextPoll::Jiffy,
        }
        .encode()
    }
}

/// The QEMU guest's count of poller passes (no GPU: no pass services anything), for its start/stop test of the work
/// item.
#[cfg(nv_rs_edu_guest)]
static GUEST_R620_FAULT_PASSES: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

/// The QEMU guest only: how many passes the R620 fault poller's work item ran (tests/vm/edu_adapter_test.c).
#[cfg(nv_rs_edu_guest)]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_r620_fault_guest_passes() -> u32 {
    GUEST_R620_FAULT_PASSES.load(core::sync::atomic::Ordering::Relaxed)
}

#[cfg(nv_rs_edu_guest)]
static GUEST_R620_NR_PENDING: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
#[cfg(nv_rs_edu_guest)]
static GUEST_R620_NR_SERVICES: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
#[cfg(nv_rs_edu_guest)]
static GUEST_R620_NR_PEEKS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

/// Managed plan S7: lockless RAM-only atomic peek of the R620 non-replayable client shadow queue,
/// called by `nv_rs_uvm_r620_nr_work_fn` (uvm_node.c) WITHOUT `FaultService` held. Returns non-zero
/// iff at least one packet is queued. Zero BAR0 MMIO and zero access to `FAULTS.nr`.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_r620_nr_peek_pending() -> u32 {
    #[cfg(not(nv_rs_edu_guest))]
    {
        crate::uvm_r620::nr_peek_pending()
    }
    #[cfg(nv_rs_edu_guest)]
    {
        GUEST_R620_NR_PEEKS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        u32::from(GUEST_R620_NR_PENDING.load(core::sync::atomic::Ordering::Acquire) != 0)
    }
}

/// Managed plan S7: NR-only service pass (`uvm_r620::nr_service_only`), called ONLY by
/// `nv_rs_uvm_r620_nr_work_fn` (uvm_node.c) with `nv_rs_uvm_r620_fault_mutex` (`FaultService`) held
/// and none of `RmapiNode`, `MmapLock`, or `Uvm`. Runs `nr_pass()` only (never `rs::service_pass()`).
///
/// # Safety
/// Caller holds `nv_rs_uvm_r620_fault_mutex` and none of the higher-ranked UVM/RM locks.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_r620_nr_service() -> u32 {
    #[cfg(not(nv_rs_edu_guest))]
    {
        crate::uvm_r620::nr_service_only()
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let mut cur = GUEST_R620_NR_PENDING.load(core::sync::atomic::Ordering::Acquire);
        while cur > 0 {
            match GUEST_R620_NR_PENDING.compare_exchange_weak(
                cur,
                cur - 1,
                core::sync::atomic::Ordering::AcqRel,
                core::sync::atomic::Ordering::Acquire,
            ) {
                Ok(_) => {
                    GUEST_R620_NR_SERVICES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                    return 1;
                }
                Err(next) => cur = next,
            }
        }
        0
    }
}

#[cfg(nv_rs_edu_guest)]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_r620_nr_guest_set_pending(n: u32) {
    GUEST_R620_NR_PENDING.store(n, core::sync::atomic::Ordering::Release);
}

#[cfg(nv_rs_edu_guest)]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_r620_nr_guest_services() -> u32 {
    GUEST_R620_NR_SERVICES.load(core::sync::atomic::Ordering::Relaxed)
}

#[cfg(nv_rs_edu_guest)]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_r620_nr_guest_peeks() -> u32 {
    GUEST_R620_NR_PEEKS.load(core::sync::atomic::Ordering::Relaxed)
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_file_size() -> usize {
    mem::size_of::<UvmFile>()
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_file_align() -> usize {
    mem::align_of::<UvmFile>()
}

/// # Safety
/// `file` is exclusive writable storage of `nv_rs_uvm_file_size()` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_init(file: *mut UvmFile) -> i32 {
    unsafe {
        if !valid(file) {
            return EINVAL;
        }
        let src = ptr::addr_of!(EMPTY).cast::<mem::MaybeUninit<u8>>();
        let dst = file.cast::<mem::MaybeUninit<u8>>();
        for i in 0..mem::size_of::<UvmFile>() {
            ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
        }
        0
    }
}

/// Selects the UVM ioctl interface of the userspace release `rm_api` (580 or 620, the RM
/// client ABI of the RM API node). Called once by `nv_rs_uvm_node_init` before the device
/// node exists; returns `-EINVAL` for any other value.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_set_client_abi(rm_api: u32) -> i32 {
    match rm_api {
        580 | 620 => {
            UVM_CLIENT_ABI.store(rm_api, Ordering::Relaxed);
            0
        }
        _ => EINVAL,
    }
}

/// Returns 0 and writes `size` for a known UVM ioctl, 1 for `UVM_DEINITIALIZE` (no copy),
/// or `-ENOSYS` for an unknown command. The table is the one of the selected client ABI.
///
/// # Safety
/// `size` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_route_size(command: u32, size: *mut usize) -> i32 {
    unsafe {
        if size.is_null() {
            return EINVAL;
        }
        if command == ioctl::UVM_DEINITIALIZE {
            ptr::write(size, 0);
            return 1;
        }
        match ioctl::route_for(client_abi(), command) {
            Some(route) => {
                ptr::write(size, route.size);
                0
            }
            None => ENOSYS,
        }
    }
}

/// # Safety
/// `file` was initialized; `block` holds `length` bytes; `mm_other` is either null or
/// another initialized `UvmFile` distinct from `file`; `residency` is null or, for
/// `UVM_QUERY_RESIDENCY`, the sample arrays the adapter copied in, valid for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_ioctl(
    file: *mut UvmFile,
    command: u32,
    block: *mut u8,
    length: usize,
    mm_same: bool,
    mm_other: *mut UvmFile,
    residency: *const ResidencySamples,
    mmap_locked: bool,
) -> i32 {
    unsafe {
        if !valid(file) || (block.is_null() && length != 0) {
            return EINVAL;
        }
        run_deferred_tlb_flush(true);
        let slice = if length == 0 {
            &mut []
        } else {
            slice::from_raw_parts_mut(block, length)
        };
        let other = if !mm_other.is_null() && valid(mm_other) && mm_other != file {
            Some(&mut *mm_other)
        } else {
            None
        };
        let mut backend = KernelUvmBackend;
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
        *ptr::addr_of_mut!(CURRENT_RESIDENCY) = residency;
        *ptr::addr_of_mut!(CURRENT_MMAP_LOCKED) = mmap_locked;
        let rc = match (&mut *file).ioctl(
            &environment(),
            &mut backend,
            command,
            slice,
            mm_same,
            other,
        ) {
            Ok(rc) => rc,
            Err(_) => EOPNOTSUPP,
        };
        *ptr::addr_of_mut!(CURRENT_MMAP_LOCKED) = false;
        *ptr::addr_of_mut!(CURRENT_RESIDENCY) = ptr::null();
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
        rc
    }
}

/// # Safety
/// `offset` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_route_status_offset(command: u32, offset: *mut usize) -> i32 {
    unsafe {
        if offset.is_null() {
            return EINVAL;
        }
        match ioctl::route_for(client_abi(), command) {
            Some(route) => {
                ptr::write(offset, route.status);
                0
            }
            None => ENOSYS,
        }
    }
}

/// # Safety
/// `file` was initialized; `vma` is the kernel `struct vm_area_struct *`; `tracked_out` is null or writable: it
/// gets 1 when the mapping is a `uvm_managed=1` managed range, whose VMA then takes the managed vm_ops.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_mmap(
    file: *mut UvmFile,
    vma: *mut c_void,
    start: u64,
    end: u64,
    offset: u64,
    shared_rw: bool,
    same_mm: bool,
    tracked_out: *mut u32,
) -> i32 {
    unsafe {
        if !tracked_out.is_null() {
            ptr::write(tracked_out, 0);
        }
        if !valid(file) || vma.is_null() {
            return EINVAL;
        }
        *ptr::addr_of_mut!(CURRENT_MMAP_VMA) = vma;
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
        let mut backend = KernelUvmBackend;
        let desc = Vma {
            start,
            end,
            offset,
            shared_rw,
            same_mm,
        };
        let rc = match (&mut *file).mmap(&environment(), &mut backend, &desc) {
            Ok(rc) => rc,
            Err(_) => EOPNOTSUPP,
        };
        if rc == 0 && !tracked_out.is_null() && (&*file).managed_range_tracked_at(start) {
            ptr::write(tracked_out, 1);
        }
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
        *ptr::addr_of_mut!(CURRENT_MMAP_VMA) = ptr::null_mut();
        rc
    }
}

/// The VMA `[start, end)` of the file went (`vm_ops->close`). `tracked`: a `uvm_managed=1` managed VMA, of which
/// exactly this span goes; otherwise the range at `start` goes whole, as before.
///
/// # Safety
/// `file` was initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_vma_closed(file: *mut UvmFile, start: u64, end: u64, tracked: bool) {
    unsafe {
        if !valid(file) {
            return;
        }
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
        let mut backend = KernelUvmBackend;
        if tracked {
            let _ = (&mut *file).vma_closed_tracked(&mut backend, start, end);
        } else {
            (&mut *file).vma_closed(&mut backend, start);
        }
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
    }
}

/// The VMA at `start` of the file is about to close while its mm is torn down (`vm_ops->close` with
/// `current->mm == NULL`): the user channels are stopped before a managed range under it goes (`uvm_vm_close_managed`,
/// uvm.c:516-540). Without `rm_held` nothing reaches RM: 1 asks for the call again under the RM API node lock (a bound
/// channel is left to stop); otherwise 0.
///
/// # Safety
/// `file` was initialized; the caller holds the UVM lock and, with `rm_held`, the RM API node lock before it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_teardown_stop(
    file: *mut UvmFile,
    start: u64,
    rm_held: bool,
) -> i32 {
    unsafe {
        if !valid(file) {
            return 0;
        }
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
        let mut backend = KernelUvmBackend;
        let again = matches!(
            (&mut *file).vma_teardown_stop(&mut backend, start, rm_held),
            Ok(true)
        );
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
        i32::from(again)
    }
}

/// A `uvm_managed=1` managed VMA of the file split at `boundary` (`vm_ops->open`): 0, or `-ENOMEM` when the range
/// could not be cut (the caller destroys the original's ranges and disables both pieces).
///
/// # Safety
/// `file` was initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_vma_split(file: *mut UvmFile, boundary: u64) -> i32 {
    unsafe {
        if !valid(file) {
            return EINVAL;
        }
        if (&mut *file).vma_split(boundary) == status::OK {
            0
        } else {
            -12
        }
    }
}

/// `.fault` / `.page_mkwrite` of a `uvm_managed=1` managed VMA at `addr`: 0 (mapped), `-ENOMEM`, or another negative
/// errno (SIGBUS).
///
/// # Safety
/// `file` was initialized; `vma` is the faulting `struct vm_area_struct *`, its mmap_lock held.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_cpu_fault(
    file: *mut UvmFile,
    vma: *mut c_void,
    addr: u64,
    _write: bool,
    mkwrite: bool,
) -> i32 {
    if !valid(file) || vma.is_null() {
        return EINVAL;
    }
    uvm_managed::cpu_fault(file as usize, vma, addr, mkwrite)
}

/// Whether `.fault` / `.page_mkwrite` run without `nv_rs_uvm_lock` (managed plan S4a: "CPU faults in mode 1 move to
/// managed_sem plus the block mutex"): with `uvm_r620_faults=3` in effect. [`uvm_managed::cpu_fault`] takes
/// `managed_sem` for reading and the block's mutex in every mode; in the others `uvm_node.c` holds `nv_rs_uvm_lock`
/// around it as before.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_cpu_fault_lock_free() -> bool {
    #[cfg(not(nv_rs_edu_guest))]
    {
        crate::uvm_r620::mode() == 3
    }
    #[cfg(nv_rs_edu_guest)]
    {
        false
    }
}

/// `nv_rs_uvm_node_init`: `uvm_r620_faults`, `uvm_managed` and `uvm_r620_kchan` read once; 3 without its
/// prerequisites runs as 2 with one klog line and a counter (`uvm_r620::resolve_mode`). Then stage S4b's
/// `uvm_managed=2` without `uvm_r620_faults=3` in effect runs as 1, with one klog line and a counter
/// (`uvm_managed::resolve_lazy`, noted by `uvm_r620::resolve_mode`). The QEMU EDU guest has no GPU and no fault
/// servicer: its `uvm_managed=2` stays 2, as no page tree can need servicing there (a tree would get the lazy ranges
/// populated at its creation, `uvm_managed::map_into_new_tree`).
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_r620_resolve_mode() {
    #[cfg(not(nv_rs_edu_guest))]
    crate::uvm_r620::resolve_mode();
}

/// `uvm_managed=2/3` resolved against `uvm_r620_faults` in effect (`faults_mode`), for `uvm_r620::resolve_mode`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn resolve_lazy(faults_mode: u32) -> Option<nv_rs_core::uvm::managed::LazyFallback> {
    uvm_managed::resolve_lazy(faults_mode)
}

/// `uvm_managed=3` resolved against `uvm_r620_vram_cap_mb` (downgrades to mode 2 when cap allows 0 chunks).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn resolve_vram_cap(
    faults_mode: u32,
    cap_mb: u32,
) -> Option<nv_rs_core::uvm::managed::VramModeFallback> {
    uvm_managed::resolve_vram_cap(faults_mode, cap_mb)
}

/// Stage S4b's counters (`uvm_managed::s4b_counters`), for `uvm_r620`'s notes.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn s4b_counters() -> [u64; 8] {
    uvm_managed::s4b_counters()
}

/// Stage S5's counters (`uvm_managed::s5_counters`), for `uvm_r620`'s notes.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn s5_counters() -> [u64; 8] {
    uvm_managed::s5_counters()
}

/// Stage S6's counters (`uvm_managed::s6_counters`), for `uvm_r620`'s notes.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn s6_counters() -> [u64; 5] {
    uvm_managed::s6_counters()
}

/// The `uvm_managed` mode in effect, for `uvm_r620`'s notes.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn managed_mode() -> u32 {
    uvm_managed::mode()
}

/// The kill work (`nv_rs_uvm_r620_kill_work`, uvm_node.c, the RM API node lock held): the queued fatal non-replayable
/// faults are reported to RM (`uvm_r620::kill_pending`). Nothing in the QEMU guest.
///
/// # Safety
/// Called only by the kill work, which holds the RM API node lock and nothing of the UVM node.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_r620_kill_pending() {
    #[cfg(not(nv_rs_edu_guest))]
    crate::uvm_r620::kill_pending();
}

/// Managed plan S5: dedicated VRAM pool refill & release work item (`nv_rs_uvm_r620_vram_refill_work`,
/// queued on `NV_RS_SYSTEM_PERCPU_WQ`). Acquires `nv_rs_rmapi_node_lock` (blocking) with ZERO UVM locks,
/// drains pending releases/quarantines, and grants up to `VRAM_POOL_HIGH_WATER` chunks pushed under leaf `VramPool`.
///
/// # Safety
/// Called only by `nv_rs_uvm_r620_vram_refill_work_fn` (uvm_node.c) holding zero UVM/RM locks.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_r620_vram_refill_run() {
    #[cfg(not(nv_rs_edu_guest))]
    {
        uvm_managed::vram_refill_run();
    }
    #[cfg(nv_rs_edu_guest)]
    {
        GUEST_S5_REFILL_RUNS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(nv_rs_edu_guest)]
static GUEST_S5_REFILL_RUNS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

#[cfg(nv_rs_edu_guest)]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_r620_vram_refill_guest_runs() -> u32 {
    GUEST_S5_REFILL_RUNS.load(core::sync::atomic::Ordering::Relaxed)
}

/// Stage S5: pre-warm and activate the per-GPU `UvmPmmPool` at mode-3 fault-buffer registration.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_vram_pool_activate(gpu_id: u32) {
    uvm_managed::vram_pool_activate(gpu_id);
}

/// Stage S5 (`lock_order::uvmch_invalid_quarantine`): called under `Producer` when `UvmCh` becomes `Invalid`.
/// Takes ONLY strict leaf `VramPool` spinlock, quarantines all buffered and pending chunks for `gpu_id`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_vram_pool_quarantine_all(gpu_id: u32) {
    uvm_managed::vram_pool_quarantine_all(gpu_id);
}

/// Stage S5: called under `RmapiNode + Uvm` at the GPU's last UVM release (after stopping poller, before destroying
/// `UvmCh`): disarms refill and releases (or quarantines if `Invalid`) buffered pool and pending chunks.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_vram_pool_last_release(gpu_id: u32) {
    uvm_managed::vram_pool_last_release(gpu_id);
}

/// Stage S5 (`gsp_client::r620_unpublish`, under `RmapiNode`, after stopping poller/IRQ and draining `UvmCh`, before
/// teardown sweep & BAR1 unmap): disarms refill, marks VRAM-resident blocks lost & zaps per-file CPU mappings under
/// `ManagedWrite`, drains pool & pending queues under `VramPool`, and drops RM `Table::uvm_chunks`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_s5_session_stop(gpu_id: u32, uvmch_drained_clean: bool) {
    uvm_managed::s5_session_stop(gpu_id, uvmch_drained_clean);
}

/// Stage S5 (`lock_order::uvm_s5_refill_stop`): called strictly outside `RmapiNode` & `VramPool` after
/// `r620_unpublish` drops `nv_rs_rmapi_node_lock` and before BAR1 unmap, running `cancel_work_sync`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_s5_refill_stop_unlocked() {
    unsafe { nv_rs_uvm_r620_vram_refill_stop() };
}

/// `uvm_r620_faults=3`: the fault servicer's block service (`uvm_managed::service_fault`), for `uvm_r620`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_service_fault(
    gpu_id: u32,
    pdb: u64,
    va: u64,
    access_mask: u32,
    op: nv_rs_core::uvm::managed::ServiceOperation,
) -> nv_rs_core::uvm::r620_service::Serviced {
    uvm_managed::service_fault(gpu_id, pdb, va, access_mask, op)
}

/// `uvm_r620_faults=3`: the fault servicer's block-coalesced service (`uvm_managed::service_fault_block`), for
/// `uvm_r620`.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_service_fault_block(
    gpu_id: u32,
    pdb: u64,
    window: u64,
    faulted: &nv_rs_core::uvm::managed::PageMask,
    access_mask: u32,
    op: nv_rs_core::uvm::managed::ServiceOperation,
) -> nv_rs_core::uvm::r620_service::BlockServiced {
    uvm_managed::service_fault_block(gpu_id, pdb, window, faulted, access_mask, op)
}

/// Stage S4a's managed counters (`uvm_managed::s4a_counters`), for `uvm_r620`'s notes.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn s4a_counters() -> (u64, u64, u64) {
    uvm_managed::s4a_counters()
}

/// The `uvm_managed` and `uvm_managed_sys2m` module parameters, once at load: 0, or `-EINVAL` for a mode this build
/// does not implement.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_set_managed_mode(mode: u32, sys2m: u32) -> i32 {
    if uvm_managed::set_mode(mode, sys2m) { 0 } else { EINVAL }
}

/// The managed-memory counters for the release log line: blocks mapped with a 2 MiB PTE, with 4 KiB PTEs, order-9
/// chunks, order-0 pages, 2 MiB PTEs split, splits that found no page table, plus stage S6 eviction/thrashing
/// counters (`evictions`, `evict_reuses`, `evict_skipped`, `thrash_detected`, `thrash_remote_maps`). Writes
/// `min(n, 11)` values.
///
/// # Safety
/// `out` holds `n` writable u64s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_managed_counters(out: *mut u64, n: u32) {
    if out.is_null() {
        return;
    }
    let (b2m, b4k, o9, o0) = uvm_managed::counters();
    let s6 = uvm_managed::s6_counters();
    let values = [
        b2m,
        b4k,
        o9,
        o0,
        u64::from(PDE0_SPLITS.load(Ordering::Relaxed)),
        u64::from(PDE0_SPLIT_FAILURES.load(Ordering::Relaxed)),
        s6[0],
        s6[1],
        s6[2],
        s6[3],
        s6[4],
    ];
    for (i, v) in values.iter().enumerate().take(n as usize) {
        unsafe { ptr::write(out.add(i), *v) };
    }
}

/// # Safety
/// `file` was initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_release(file: *mut UvmFile) {
    unsafe {
        if !valid(file) {
            return;
        }
        let owner = file as usize;
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = owner;
        let mut backend = KernelUvmBackend;
        let _ = (&mut *file).release(&mut backend);
        (&mut *ptr::addr_of_mut!(SEM_POOLS)).free_all_for_owner(owner);
        free_managed_ranges_for_owner(owner);
        // the caller holds the RM API lock, so what the release deferred runs now instead of at another file's ioctl
        run_deferred_tlb_flush(true);
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
    }
}

/// Releases all dynamically allocated UVM kernel slabs on module unload.
///
/// # Safety
/// Caller holds `nv_rs_uvm_lock` after deregistering `/dev/nvidia-rs-uvm` and stopping fault polling.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_node_cleanup() {
    unsafe {
        let mut w = ManagedWrite::lock();
        for slot in ranges_mut(&mut w).iter_mut() {
            free_managed_range_slot(slot);
        }
        // what a deferred invalidate still holds: freed if it can run now, else its pages stay (a leak)
        if TLB_FLUSH_PENDING.swap(false, core::sync::atomic::Ordering::AcqRel) {
            run_deferred_tlb_flush_held(&mut w, false);
        }
        let ranges = ranges_mut(&mut w);
        for slot in ranges.iter_mut() {
            if slot.retired {
                retire_managed_range(slot, TlbFlush::Failed);
            }
        }
        ranges.clear_and_free();

        (&mut *ptr::addr_of_mut!(SEM_POOLS)).destroy_all();

        let mut g = PtGuard::lock();
        let trees = trees(&mut g);
        for tree in trees.iter_mut() {
            if tree.active {
                tree.destroy();
            } else {
                for page in tree.pages.iter() {
                    free_children(page.children);
                }
                tree.pages.clear_and_free();
            }
        }
        trees.clear_and_free();
        drop(g);
        drop(w);
        // Stage S5 heap buffers (pending VRAM release ring & per-block-lock scratch); refill work stopped by caller.
        uvm_managed::s5_module_exit();
        // the R620 replayable fault servicer's heap (managed plan S3b), its poller stopped by the caller
        #[cfg(not(nv_rs_edu_guest))]
        crate::uvm_r620::module_exit();
    }
}
