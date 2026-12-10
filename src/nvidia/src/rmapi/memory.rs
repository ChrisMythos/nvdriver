//! Memory objects of the RM API: `NV01_MEMORY_LOCAL_USER` (0x40, video memory),
//! `NV01_MEMORY_SYSTEM` (0x3e), `NV50_MEMORY_VIRTUAL` (0x50a0) and
//! `NV01_MEMORY_SYSTEM_OS_DESCRIPTOR` (0x71), with the CPU-mapping escapes.
//!
//! CPU-side state only. Every rule was observed by executing the original (580.178.04) on a
//! GV100 object that carries the original's own framebuffer heap and physical memory
//! allocator (`tools/check_rmapi_memory_binary.py`, record
//! `target/rmapi/original-rmapi-memory.txt`, replayed without a mask by
//! `rmapi::memory_tests`); the structure follows the matching public source
//! (`video_mem.c`, `system_mem.c`, `virtual_mem.c`, `standard_mem.c`, `mem_mgr_gm107.c`,
//! `phys_mem_allocator`, `eheap_old.c`, `osapi.c`), distilled in
//! `analysis/closed-driver-580/rmapi-memory-constructor-spec.md`.
//!
//! | original | here |
//! |---|---|
//! | `stdmemValidateParams` | [`validate`] |
//! | `memmgrDeterminePageSize` (`_nv043861rm`) for a client request | [`page_size`] |
//! | `memmgrAllocDetermineAlignment_GM107` (`_nv043790rm`) | [`alignment`] |
//! | `vidmemConstruct` `_nv060578rm` -> `pmaAllocatePages` `_nv051433rm` | [`video`], [`first_fit`] |
//! | `sysmemConstruct` `_nv058782rm` | [`system`] |
//! | `virtmemConstruct` `_nv060585rm` -> `gvaspaceAlloc` -> `eheapAlloc` | [`virtual_memory`], [`heap_fit`] |
//! | `RmAllocOsDescriptor` (escape 0x27, class 0x71) | [`os_descriptor`] |
//! | `memMap`, `rm_create_mmap_context` `_nv054155rm` | [`map_rules`], [`Mapping`] |
//!
//! Where the original reaches the operating system or the GPU, this module stops at
//! [`OsMemory`]. What is not established is answered NOT_SUPPORTED and listed in the
//! implementation notes (section 10): explicitly non-contiguous video memory and the
//! non-contiguous fallback, CPU mappings of video memory (BAR1), requests with compression
//! or depth attributes.
use crate::rmapi::slab::{DefaultAlloc, DynVec, RmAlloc, Slab};
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

pub const CLASS_VIDEO: u32 = 0x40;
pub const CLASS_SYSTEM: u32 = 0x3e;
pub const CLASS_USER_SHARED_DATA: u32 = 0xde;
pub const CLASS_VIRTUAL: u32 = 0x50a0;
pub const CLASS_OS_DESCRIPTOR: u32 = 0x71;
/// 0xc361 `VOLTA_USERMODE_A`: BAR0+0x810000 (64 KiB write-only doorbell region; `_nv059710rm`).
pub const CLASS_USERMODE: u32 = 0xc361;
/// 0x90e6 `GF100_SUBDEVICE_MASTER`: BAR0+0 (4 KiB read-only PMC page; `_nv029257rm`).
pub const CLASS_SUBDEVICE_MASTER: u32 = 0x90e6;
/// `NV_MEMORY_ALLOCATION_PARAMS`.
pub const PARAMS: usize = 128;
/// `NV_OS_DESC_MEMORY_ALLOCATION_PARAMS`.
pub const OS_DESCRIPTOR_PARAMS: usize = 40;
/// 0xd01 `NV0000_CTRL_CMD_CLIENT_GET_ADDR_SPACE_TYPE` (12 bytes: handle, flags, type).
pub const CMD_ADDR_SPACE_TYPE: u32 = 0xd01;
/// 0x90e60101 `NV90E6_CTRL_CMD_MASTER_GET_ERROR_INTR_OFFSET_MASK` (16 bytes; `_nv029304rm`).
pub const CMD_MASTER_ERROR_INTR: u32 = 0x90e6_0101;
pub const CMD_P2P_REGISTER_VIDMEM: u32 = 0x503c_0104;
pub const CMD_P2P_UNREGISTER_VIDMEM: u32 = 0x503c_0105;
/// 0x410110 `NV0041_CTRL_CMD_GET_SURFACE_INFO` (16 bytes + nested list; `_nv043653rm`).
pub const CMD_MEM_SURFACE_INFO: u32 = 0x0041_0110;
/// 0x410118 `NV0041_CTRL_CMD_GET_MEM_PAGE_SIZE` (8 bytes; `_nv043651rm`).
pub const CMD_MEM_PAGE_SIZE: u32 = 0x0041_0118;
pub const ADDR_SPACE_SYSMEM: u32 = 1;
pub const ADDR_SPACE_FBMEM: u32 = 2;
pub const ADDR_SPACE_REGMEM: u32 = 3;

pub const FLAG_GROWS_DOWN: u32 = 0x4;
pub const FLAG_HOST_PAGE: u32 = 0x8;
pub const FLAG_FIXED: u32 = 0x10;
pub const FLAG_ALIGNMENT_HINT: u32 = 0x80;
pub const FLAG_ALIGNMENT_FORCE: u32 = 0x100;
pub const FLAG_LAZY: u32 = 0x400;
pub const FLAG_REVERSE: u32 = 0x800;
pub const FLAG_MAP_NOT_REQUIRED: u32 = 0x8000;
pub const FLAG_USE_BEGIN_END: u32 = 0x2_0000;
pub const FLAG_TURBO_CIPHER: u32 = 0x4_0000;
pub const FLAG_VIRTUAL: u32 = 0x8_0000;
pub const FLAG_EXTERNALLY_MANAGED: u32 = 0x40_0000;
pub const FLAG_PROTECTED: u32 = 0x100_0000;
pub const FLAG_MAXIMIZE: u32 = 0x200_0000;
pub const FLAG_SPARSE: u32 = 0x400_0000;
pub const FLAG_KERNEL_PRIVILEGED: u32 = 0x800_0000;
pub const FLAG_PREFER_SYSMEM_PTES: u32 = 0x2000_0000;
pub const FLAG_WPR1: u32 = 0x4000_0000;
pub const FLAG_WPR2: u32 = 0x8000_0000;
/// Flags only a virtual allocation may carry (`NVOS32_ALLOC_FLAGS_VIRTUAL_ONLY` without the
/// two bits the prologue has already dealt with).
const VIRTUAL_ONLY: u32 =
    FLAG_LAZY | FLAG_EXTERNALLY_MANAGED | FLAG_SPARSE | FLAG_PREFER_SYSMEM_PTES;

const PAGE_4K: u64 = 0x1000;
const PAGE_64K: u64 = 0x1_0000;
pub const PAGE_2M: u64 = 0x20_0000;
/// Size and alignment of a UVM VRAM root chunk (`UVM_CHUNK_SIZE_MAX`, `uvm_pmm_gpu.c:1917`).
pub const UVM_CHUNK_SIZE: u64 = PAGE_2M;
const GIB4: u64 = 1 << 32;
/// Frame size of the physical memory allocator.
pub const FRAME: u64 = PAGE_64K;

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn quad(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}
fn put(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn put_quad(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

/// The fields of `NV_MEMORY_ALLOCATION_PARAMS` the constructors read or write. The other
/// fields (width, height, pitch, ctagOffset, tag, numaNode) stay as sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    pub owner: u32,
    pub kind: u32,
    pub flags: u32,
    pub attr: u32,
    pub attr2: u32,
    pub format: u32,
    pub compression: u32,
    pub zcull: u32,
    pub range_lo: u64,
    pub range_hi: u64,
    pub size: u64,
    pub alignment: u64,
    pub offset: u64,
    pub limit: u64,
    pub address: u64,
    pub space: u32,
    pub internal: u32,
}

impl Params {
    pub fn read(block: &[u8]) -> Self {
        Self {
            owner: word(block, 0),
            kind: word(block, 4),
            flags: word(block, 8),
            attr: word(block, 24),
            attr2: word(block, 28),
            format: word(block, 32),
            compression: word(block, 36),
            zcull: word(block, 40),
            range_lo: quad(block, 48),
            range_hi: quad(block, 56),
            size: quad(block, 64),
            alignment: quad(block, 72),
            offset: quad(block, 80),
            limit: quad(block, 88),
            address: quad(block, 96),
            space: word(block, 108),
            internal: word(block, 112),
        }
    }
    pub fn write(&self, block: &mut [u8]) {
        put(block, 8, self.flags);
        put(block, 24, self.attr);
        put(block, 28, self.attr2);
        put(block, 32, self.format);
        put(block, 36, self.compression);
        put(block, 40, self.zcull);
        put_quad(block, 48, self.range_lo);
        put_quad(block, 56, self.range_hi);
        put_quad(block, 64, self.size);
        put_quad(block, 72, self.alignment);
        put_quad(block, 80, self.offset);
        put_quad(block, 88, self.limit);
        put_quad(block, 96, self.address);
    }
    fn page_attr(&self) -> u32 {
        self.attr >> 23 & 3
    }
    fn location(&self) -> u32 {
        self.attr >> 25 & 3
    }
    fn physicality(&self) -> u32 {
        self.attr >> 27 & 3
    }
    pub fn coherency(&self) -> u32 {
        self.attr >> 29
    }
    fn set_physicality(&mut self, value: u32) {
        self.attr = self.attr & !(3 << 27) | value << 27;
    }
    fn set_location(&mut self, value: u32) {
        self.attr = self.attr & !(3 << 25) | value << 25;
    }
}

/// `stdmemValidateParams` for a caller below kernel privilege. The edits it makes before a
/// failing check stay in the block the caller gets back.
pub fn validate(params: &mut Params) -> Result<(), NvStatus> {
    if params.internal != 0 || params.size == 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    params.flags = (params.flags | FLAG_MAP_NOT_REQUIRED) & !FLAG_MAXIMIZE;
    params.address = 0;
    if params.owner == 0
        || params.owner == u32::MAX
        || (0xdeaf_0000..=0xdeaf_0003).contains(&params.owner)
    {
        return Err(status::INVALID_OWNER);
    }
    // Page offlining off (attr2 bit 19) is for kernel callers.
    if params.attr2 & 0x8_0000 != 0 {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    // VIDEO, CURSOR and PRIMARY surfaces are isochronous.
    if matches!(params.kind, 3 | 5 | 8) {
        params.attr2 |= 0x4_0000;
    }
    if params.flags & FLAG_USE_BEGIN_END == 0 && (params.range_lo != 0 || params.range_hi != 0) {
        return Err(status::INVALID_ARGUMENT);
    }
    if params.flags & FLAG_TURBO_CIPHER != 0 && params.location() == 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    // Sub-heap allocations (attr2 bit 27).
    if params.attr2 & 0x800_0000 != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    if params.flags & FLAG_SPARSE != 0 && params.flags & FLAG_VIRTUAL != 0 {
        params.flags &= !FLAG_LAZY;
    }
    Ok(())
}

/// Where the memory of a request lives, as `memmgrAllocResources` classifies it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Framebuffer,
    System,
    Virtual,
}

/// `memmgrDeterminePageSize` for an RM API client on a GV100 (2 MiB pages supported, big
/// page 64 KiB), with its write-back into the attributes. 0 means no usable page size.
pub fn page_size(space: Space, size: u64, format: u32, attr: &mut u32, attr2: &mut u32) -> u64 {
    let _ = format;
    let page = match *attr >> 23 & 3 {
        1 => PAGE_4K,
        2 => PAGE_64K,
        3 => match *attr2 >> 20 & 3 {
            0 | 1 => PAGE_2M,
            _ => return 0,
        },
        _ => match space {
            Space::System => PAGE_4K,
            _ if size >= PAGE_2M => PAGE_2M,
            _ => PAGE_64K,
        },
    };
    let field = match page {
        PAGE_4K => 1,
        PAGE_64K => 2,
        _ => 3,
    };
    *attr = *attr & !(3 << 23) | field << 23;
    if page == PAGE_2M {
        *attr2 = *attr2 & !(3 << 20) | 1 << 20;
    }
    page
}

/// `memmgrAllocDetermineAlignment_GM107`: rounds `size` up to the page of the attributes
/// and returns the alignment of the request (`requested` is 0x1000 unless the request has
/// one of the two alignment flags). Compression is not modelled (COMPR is NONE here).
pub fn alignment(size: &mut u64, requested: u64, flags: u32, attr: u32) -> Result<u64, NvStatus> {
    let page = match attr >> 23 & 3 {
        1 => PAGE_4K,
        2 => PAGE_64K,
        3 => PAGE_2M,
        _ => return Err(status::INVALID_ARGUMENT),
    };
    // A request with compression (COMPR, attr 13:12) is aligned to the compression page
    // (64 KiB) at least.
    let page = if attr >> 12 & 3 != 0 {
        page.max(PAGE_64K)
    } else {
        page
    };
    let rounded = |size: u64| size.wrapping_add(page - 1) & !(page - 1);
    let usable = requested != 0
        && ((requested > page - 1 && requested.is_multiple_of(page))
            || (requested <= page && page % requested == 0));
    if usable {
        *size = rounded(*size);
        return Ok(requested.max(page));
    }
    if requested != 0 && flags & FLAG_ALIGNMENT_FORCE != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    *size = rounded(*size);
    Ok(page)
}

fn requested_alignment(params: &Params) -> u64 {
    if params.flags & (FLAG_ALIGNMENT_HINT | FLAG_ALIGNMENT_FORCE) != 0 {
        params.alignment
    } else {
        PAGE_4K
    }
}

/// The attribute work of `memmgrAllocResources` and `memmgrAllocHal_GM107` for a request
/// without compression: type range, LOCATION and page-size write-back, alignment, the
/// GPU-cacheable default and the ZBC preference. Returns (page size, alignment).
fn resources(params: &mut Params, space: Space) -> Result<(u64, u64), NvStatus> {
    // A depth surface (type 1) needs a depth format, which a plain request has not.
    if params.kind > 17 || params.kind == 1 {
        return Err(status::INVALID_ARGUMENT);
    }
    match space {
        Space::Virtual => params.set_location(3),
        // PCI and ANY become PCI, or VIDMEM for what is allocated as framebuffer memory;
        // the third value (2) stays as sent.
        Space::System if matches!(params.location(), 1 | 3) => params.set_location(1),
        Space::Framebuffer if matches!(params.location(), 1 | 3) => params.set_location(0),
        _ => {}
    }
    let page = page_size(
        space,
        params.size,
        params.format,
        &mut params.attr,
        &mut params.attr2,
    );
    if page == 0 {
        return Err(status::INVALID_STATE);
    }
    let mut size = params.size;
    let align = alignment(
        &mut size,
        requested_alignment(params),
        params.flags,
        params.attr,
    )?;
    // A size that wraps when it is rounded up to the page.
    if size == 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    params.size = size;
    // memmgrAllocHal_GM107. ZCULL (attr 11:10) REQUIRED and SHARED are refused.
    if params.attr >> 10 & 1 != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    if params.attr2 >> 2 & 3 == 0 {
        let cacheable = if space == Space::System { 2 } else { 1 };
        params.attr2 |= cacheable << 2;
    }
    // No compression is set up for a plain request: COMPR (attr 13:12) comes back NONE.
    // System memory cannot be compressed at all: REQUIRED (1) is refused.
    if space == Space::System && params.attr >> 12 & 3 == 1 {
        return Err(status::NOT_SUPPORTED);
    }
    params.attr &= !(3 << 12);
    // ZBC: no preference for zero-bandwidth clears, unless the request keeps the surface
    // out of the ZBC reference count (attr2 bit 17).
    if params.attr2 & 0x2_0000 == 0 {
        params.attr2 = params.attr2 & !3 | 1;
    }
    // The page-table kind the original chooses: 0, or 0xfe with a format override
    // (attr bit 17).
    params.format = if params.attr & 0x2_0000 != 0 { 0xfe } else { 0 };
    params.zcull = 0;
    let align = if params.flags & FLAG_HOST_PAGE != 0 && space == Space::Framebuffer {
        align.max(PAGE_4K)
    } else {
        align
    };
    params.alignment = align;
    Ok((page, align))
}

/// One allocated range of an address heap, inclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    pub base: u64,
    pub last: u64,
}

/// In-place O(N log N) heapsort of `Extent`s by `base` (zero recursion, zero extra stack,
/// zero `memcpy`/`memmove`).
fn sort_extents_by_base(extents: &mut [Extent]) {
    let n = extents.len();
    if n < 2 {
        return;
    }
    let sift_down = |a: &mut [Extent], mut root: usize, end: usize| loop {
        let left = root * 2 + 1;
        if left >= end {
            break;
        }
        let mut largest = root;
        if a[left].base > a[largest].base {
            largest = left;
        }
        let right = left + 1;
        if right < end && a[right].base > a[largest].base {
            largest = right;
        }
        if largest == root {
            break;
        }
        a.swap(root, largest);
        root = largest;
    };
    let mut start = n / 2;
    while start > 0 {
        start -= 1;
        sift_down(extents, start, n);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        extents.swap(0, end);
        sift_down(extents, 0, end);
    }
}

/// O(N) free-block walk over a pre-sorted (by `base`, non-overlapping) slice of `Extent`s.
fn free_blocks_sorted<R>(
    first: u64,
    last: u64,
    sorted: &[Extent],
    descending: bool,
    mut visit: impl FnMut(u64, u64) -> Option<R>,
) -> Option<R> {
    if !descending {
        let mut cursor = first;
        for &extent in sorted {
            if extent.last < cursor || extent.base > last {
                continue;
            }
            if extent.base > cursor
                && let Some(result) = visit(cursor, extent.base - 1)
            {
                return Some(result);
            }
            if extent.last >= last {
                return None;
            }
            cursor = extent.last + 1;
        }
        return if cursor <= last {
            visit(cursor, last)
        } else {
            None
        };
    }
    let mut cursor = last;
    for &extent in sorted.iter().rev() {
        if extent.base > cursor || extent.last < first {
            continue;
        }
        if extent.last < cursor
            && let Some(result) = visit(extent.last + 1, cursor)
        {
            return Some(result);
        }
        if extent.base <= first {
            return None;
        }
        cursor = extent.base - 1;
    }
    if cursor >= first {
        visit(first, cursor)
    } else {
        None
    }
}

/// The free blocks of `[first, last]` once `used` is taken out, in ascending order, handed
/// to `visit` until it returns `Some`. `used` need not be sorted; it must not overlap.
fn free_blocks<R>(
    first: u64,
    last: u64,
    used: &dyn Fn(usize) -> Option<Extent>,
    descending: bool,
    mut visit: impl FnMut(u64, u64) -> Option<R>,
) -> Option<R> {
    // Ascending: walk from `first`, each time finding the lowest extent at or above the
    // cursor. Descending: the mirror image from `last`.
    if !descending {
        let mut cursor = first;
        loop {
            let mut next: Option<Extent> = None;
            let mut index = 0;
            while let Some(extent) = used(index) {
                index += 1;
                if extent.last >= cursor
                    && extent.base <= last
                    && next.is_none_or(|best| extent.base < best.base)
                {
                    next = Some(extent);
                }
            }
            match next {
                None => {
                    return if cursor <= last {
                        visit(cursor, last)
                    } else {
                        None
                    };
                }
                Some(extent) => {
                    if extent.base > cursor
                        && let Some(result) = visit(cursor, extent.base - 1)
                    {
                        return Some(result);
                    }
                    if extent.last >= last {
                        return None;
                    }
                    cursor = extent.last + 1;
                }
            }
        }
    }
    let mut cursor = last;
    loop {
        let mut next: Option<Extent> = None;
        let mut index = 0;
        while let Some(extent) = used(index) {
            index += 1;
            if extent.base <= cursor
                && extent.last >= first
                && next.is_none_or(|best| extent.last > best.last)
            {
                next = Some(extent);
            }
        }
        match next {
            None => {
                return if cursor >= first {
                    visit(first, cursor)
                } else {
                    None
                };
            }
            Some(extent) => {
                if extent.last < cursor
                    && let Some(result) = visit(extent.last + 1, cursor)
                {
                    return Some(result);
                }
                if extent.base <= first {
                    return None;
                }
                cursor = extent.base - 1;
            }
        }
    }
}

/// `pmaRegmapScanContiguous`: the lowest address in `[first, last]`, a multiple of `align`,
/// at which `size` bytes are free.
pub fn first_fit(
    first: u64,
    last: u64,
    size: u64,
    align: u64,
    used: &dyn Fn(usize) -> Option<Extent>,
) -> Option<u64> {
    free_blocks(first, last, used, false, |low, high| {
        let start = low.checked_add(align - 1)? / align * align;
        let end = start.checked_add(size - 1)?;
        (end <= high).then_some(start)
    })
}

/// The scan with `PMA_ALLOCATE_REVERSE_ALLOC` (request flag FORCE_REVERSE_ALLOC): the
/// highest such address.
pub fn last_fit(
    first: u64,
    last: u64,
    size: u64,
    align: u64,
    used: &dyn Fn(usize) -> Option<Extent>,
) -> Option<u64> {
    free_blocks(first, last, used, true, |low, high| {
        let start = (high - low).checked_sub(size - 1)?.checked_add(low)? / align * align;
        (start >= low).then_some(start)
    })
}

/// Bytes of whole `page`-aligned pages that are free in `[first, last]`.
fn free_pages(first: u64, last: u64, page: u64, used: &dyn Fn(usize) -> Option<Extent>) -> u64 {
    let mut total = 0u64;
    free_blocks(first, last, used, false, |low, high| -> Option<()> {
        let start = low.div_ceil(page) * page;
        if high >= start {
            total += (high - start + 1) / page * page;
        }
        None
    });
    total
}

/// `eheapAlloc` as `gvaspaceAlloc` calls it: inside `[range_lo, range_hi]`, the lowest
/// fitting address of the ascending free blocks, or with `down` the highest fitting
/// address of the descending ones.
pub fn heap_fit(
    heap: Extent,
    range: Extent,
    size: u64,
    align: u64,
    down: bool,
    used: &dyn Fn(usize) -> Option<Extent>,
) -> Option<u64> {
    if size == 0 || align == 0 {
        return None;
    }
    free_blocks(heap.base, heap.last, used, down, |low, high| {
        if high < range.base || low > range.last {
            return None;
        }
        let (block_lo, block_hi) = (low.max(range.base), high.min(range.last));
        let start = if down {
            block_hi.wrapping_sub(size).wrapping_add(1) / align * align
        } else {
            block_lo.checked_add(align - 1)? / align * align
        };
        let end = start.checked_add(size - 1)?;
        (start >= low && end <= high && start >= range.base && end <= range.last).then_some(start)
    })
}

/// The region of the framebuffer the physical memory allocator manages: the original's
/// first framebuffer region below the internal heap (`memmgrPmaRegisterRegions`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoRegion {
    pub base: u64,
    pub last: u64,
}

/// What a video memory request was granted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Video {
    pub offset: u64,
    pub size: u64,
    pub page: u64,
    pub pte_kind: u8,
}

/// `vidmemConstruct` for a client on a GV100 with the allocator initialized. `used` lists
/// the ranges the allocator has handed out. On success the block holds the reply.
pub fn video(
    block: &mut [u8],
    region: &VideoRegion,
    used: &dyn Fn(usize) -> Option<Extent>,
) -> Result<Video, NvStatus> {
    let mut params = Params::read(block);
    let result = video_request(&mut params, region, None, Some(used), &mut None);
    if result.is_ok() {
        params.write(block);
    }
    result
}

/// Fast O(N) variant of [`video`] when the caller already has a sorted slice of used extents.
pub fn video_sorted(
    block: &mut [u8],
    region: &VideoRegion,
    sorted_used: &[Extent],
) -> Result<Video, NvStatus> {
    video_sorted_need(block, region, sorted_used, &mut None)
}

/// [`video_sorted`], also giving what the request asked the physical allocator for once it got that far:
/// `(pageCount, pageSize)` as `_vidmemPmaAllocate` passes them to `pmaAllocatePages` (video_mem.c:274-277, 318: pages
/// of the frame size, rounded up). `None` when the request was refused before the allocator. A NO_MEMORY with a need
/// is the allocator's own, the one stock answers by waiting for its scrubber (`scrubCheckAndWaitForSize`,
/// phys_mem_allocator.c:1057-1066) before its one retry.
pub fn video_sorted_need(
    block: &mut [u8],
    region: &VideoRegion,
    sorted_used: &[Extent],
    need: &mut Option<(u64, u64)>,
) -> Result<Video, NvStatus> {
    let mut params = Params::read(block);
    let result = video_request(&mut params, region, Some(sorted_used), None, need);
    if result.is_ok() {
        params.write(block);
    }
    result
}

fn video_request(
    params: &mut Params,
    region: &VideoRegion,
    sorted_used: Option<&[Extent]>,
    used: Option<&dyn Fn(usize) -> Option<Extent>>,
    need: &mut Option<(u64, u64)>,
) -> Result<Video, NvStatus> {
    validate(params)?;
    if params.location() != 0 || params.flags & FLAG_VIRTUAL != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    // Protected memory needs the confidential-computing feature (attr2 26:25).
    if params.attr2 >> 25 & 3 == 1 {
        return Err(status::INVALID_ARGUMENT);
    }
    let fixed = params.flags & FLAG_FIXED != 0;
    // Outside the allocator: the scan-out carve-out, the two protected regions and a fixed
    // address the allocator does not manage. With scrub-on-free enabled the original
    // refuses those.
    let managed = !fixed
        || (params.offset >= region.base
            && params
                .offset
                .checked_add(params.size - 1)
                .is_some_and(|end| end <= region.last));
    if params.attr2 & 0x400 != 0 || params.flags & (FLAG_WPR1 | FLAG_WPR2) != 0 || !managed {
        return Err(status::INVALID_STATE);
    }
    // _vidmemPmaAllocate.
    if params.physicality() == 1 {
        // A page list no reply shows: not established.
        return Err(status::NOT_SUPPORTED);
    }
    let (mut attr, mut attr2) = (params.attr, params.attr2);
    let page = page_size(
        Space::Framebuffer,
        params.size,
        params.format,
        &mut attr,
        &mut attr2,
    );
    if page == 0 {
        return Err(status::INVALID_STATE);
    }
    let frame_page = page.max(FRAME);
    let mut size = params.size;
    let size_align = alignment(&mut size, requested_alignment(params), params.flags, attr)?;
    let (mut first, mut last) = (region.base, region.last);
    let mut bytes = size;
    if fixed {
        let step = size_align.max(frame_page);
        let begin = params.offset / step * step;
        let end = begin
            .checked_add(size)
            .and_then(|end| end.checked_add(step - 1))
            .ok_or(status::NO_MEMORY)?
            / step
            * step
            - 1;
        (first, last, bytes) = (begin, end, end - begin + 1);
    }
    if params.flags & FLAG_USE_BEGIN_END != 0 {
        let begin = params
            .range_lo
            .checked_add(frame_page - 1)
            .ok_or(status::INVALID_ARGUMENT)?
            / frame_page
            * frame_page;
        let end = (params.range_hi / frame_page * frame_page).saturating_sub(1);
        // The allocator wants both ends of a range on page boundaries.
        if begin > end || !(end + 1).is_multiple_of(frame_page) {
            return Err(status::INVALID_ARGUMENT);
        }
        (first, last) = (begin, end);
    }
    // PROTECTED asks for the allocator's protected region, which a GV100 does not have.
    if params.flags & FLAG_PROTECTED != 0 {
        return Err(status::NO_MEMORY);
    }
    let align = size_align.max(frame_page);
    // pmaAllocatePages takes powers of two only.
    if !align.is_power_of_two() {
        return Err(status::INVALID_ARGUMENT);
    }
    let pages = bytes.div_ceil(frame_page);
    // A size that wraps when it is rounded up to the page asks for nothing the allocator
    // can give.
    if pages == 0 || pages > u64::from(u32::MAX) {
        return Err(status::NO_MEMORY);
    }
    let bytes = pages * frame_page;
    *need = Some((pages, frame_page));
    let (first, last) = (first.max(region.base), last.min(region.last));
    let reverse = params.flags & FLAG_REVERSE != 0;
    let placed = if first > last {
        None
    } else if let Some(sorted) = sorted_used {
        free_blocks_sorted(first, last, sorted, reverse, |low, high| {
            if reverse {
                let start = (high - low).checked_sub(bytes - 1)?.checked_add(low)? / align * align;
                (start >= low).then_some(start)
            } else {
                let start = low.checked_add(align - 1)? / align * align;
                let end = start.checked_add(bytes - 1)?;
                (end <= high).then_some(start)
            }
        })
    } else if let Some(used_fn) = used {
        if reverse {
            last_fit(first, last, bytes, align, used_fn)
        } else {
            first_fit(first, last, bytes, align, used_fn)
        }
    } else {
        None
    };
    let Some(offset) = placed else {
        if params.physicality() != 3 {
            return Err(status::NO_MEMORY);
        }
        // The non-contiguous retry of ALLOW_NONCONTIGUOUS: refused by the allocator when
        // the alignment exceeds the page, short of memory when the free pages do not add
        // up, and otherwise a page list this model does not build.
        if align > frame_page {
            return Err(status::INVALID_ARGUMENT);
        }
        let avail = if first > last {
            0
        } else if let Some(sorted) = sorted_used {
            let mut total = 0u64;
            free_blocks_sorted(first, last, sorted, false, |low, high| -> Option<()> {
                let start = low.div_ceil(frame_page) * frame_page;
                if high >= start {
                    total += (high - start + 1) / frame_page * frame_page;
                }
                None
            });
            total
        } else if let Some(used_fn) = used {
            free_pages(first, last, frame_page, used_fn)
        } else {
            0
        };
        if avail < bytes {
            return Err(status::NO_MEMORY);
        }
        return Err(status::NOT_SUPPORTED);
    };
    params.set_physicality(2);
    // memmgrAllocResources and vidmemAllocResources; the frames go back on a failure.
    let (page, _) = resources(params, Space::Framebuffer)?;
    if params.flags & VIRTUAL_ONLY != 0 || params.attr2 & 0x40 != 0 || params.space != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    // Localized memory (attr2 30:29) does not exist on a GV100.
    if params.attr2 >> 29 & 3 != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    if fixed {
        // The part of a fixed offset below the alignment comes off the size.
        params.size -= params.offset % params.alignment;
    }
    // SMMU_ON_GPU ENABLE (attr2 9:8) is refused at the very end.
    if params.attr2 >> 8 & 3 == 2 {
        return Err(status::NOT_SUPPORTED);
    }
    params.offset = offset;
    params.limit = params.size - 1;
    Ok(Video {
        offset,
        size: bytes,
        page,
        pte_kind: params.format as u8,
    })
}

/// What a system memory request asks of the operating system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct System {
    pub size: u64,
    /// Granule the pages are allocated in: 4 KiB, or 64 KiB or 2 MiB when the request
    /// names a big or huge page size.
    pub page: u64,
    pub contiguous: bool,
    /// `NV_MEMORY_*` cache type of the pages: 0 cached, 1 uncached, 2 write-combined.
    pub cache: u32,
    /// The GPU may cache the pages (attr2 GPU_CACHEABLE YES): releasing them flushes.
    pub gpu_cacheable: bool,
    /// A notifier (type 13): the object gets a kernel mapping when it is made.
    pub kernel_mapping: bool,
    /// NUMA node the pages must come from (attr2 bit 7 with the request's node), else -1.
    pub node: i32,
    /// What the original answers after it has allocated the pages, which it then gives
    /// back: a display surface without a display engine, or SMMU mapping on the GPU.
    pub refused: Option<NvStatus>,
}

/// `sysmemConstruct` up to the page allocation. On success the block holds the reply.
pub fn system(block: &mut [u8]) -> Result<System, NvStatus> {
    let mut params = Params::read(block);
    validate(&mut params)?;
    if params.location() == 0 || params.flags & FLAG_VIRTUAL != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    let contiguous = params.physicality() == 2;
    // A PROTECTED request is classified as framebuffer memory for its attributes (page
    // size, cacheability, LOCATION), although its pages still come from the system.
    let space = if params.flags & FLAG_PROTECTED != 0 {
        Space::Framebuffer
    } else {
        Space::System
    };
    let (page, _) = resources(&mut params, space)?;
    if params.flags & (VIRTUAL_ONLY | FLAG_FIXED) != 0
        || params.attr2 & 0x40 != 0
        || params.space != 0
    {
        return Err(status::INVALID_ARGUMENT);
    }
    params.set_physicality(if contiguous { 2 } else { 1 });
    params.offset = 0;
    params.limit = params.size - 1;
    // memSetSysmemCacheAttrib: NV_MEMORY_CACHED is 0, UNCACHED 1, WRITECOMBINED 2.
    let cache = match params.coherency() {
        0 => 1,
        2 => 2,
        _ => 0,
    };
    let request = System {
        size: params.size,
        page,
        contiguous,
        cache,
        gpu_cacheable: params.attr2 >> 2 & 3 == 1,
        kernel_mapping: params.kind == 13,
        node: if params.attr2 & 0x80 != 0 {
            word(block, 120) as i32
        } else {
            -1
        },
        refused: if params.attr2 & 0x1_0000 != 0 {
            Some(status::INVALID_STATE)
        } else if params.attr2 >> 8 & 3 == 2 {
            Some(status::NOT_SUPPORTED)
        } else {
            None
        },
    };
    params.write(block);
    Ok(request)
}

/// An address space a virtual memory request allocates in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Heap {
    pub start: u64,
    pub limit: u64,
    pub externally_owned: bool,
}

/// `virtmemConstruct` for a caller below kernel privilege in the address space `heap`,
/// whose reservations `used` lists. On success the block holds the reply and the range is
/// returned; on failure the block holds what the original had already rewritten.
pub fn virtual_memory(
    block: &mut [u8],
    heap: &Heap,
    used: &dyn Fn(usize) -> Option<Extent>,
) -> Result<Option<Extent>, NvStatus> {
    let mut params = Params::read(block);
    let result = virtual_request(&mut params, heap, None, Some(used));
    if result.is_ok() {
        params.write(block);
    }
    result
}

/// Fast O(N) variant of [`virtual_memory`] when the caller already has a sorted slice of used extents.
pub fn virtual_memory_sorted(
    block: &mut [u8],
    heap: &Heap,
    sorted_used: &[Extent],
) -> Result<Option<Extent>, NvStatus> {
    let mut params = Params::read(block);
    let result = virtual_request(&mut params, heap, Some(sorted_used), None);
    if result.is_ok() {
        params.write(block);
    }
    result
}

/// The checks of `virtmemConstruct` in front of the address-space lookup.
pub fn virtual_prologue(block: &[u8]) -> Result<(), NvStatus> {
    let mut params = Params::read(block);
    validate(&mut params)?;
    if params.flags & FLAG_VIRTUAL == 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    Ok(())
}

/// Whether a (validated) request has page-table memory reserved for its range when it is
/// allocated: it is neither lazy nor externally managed. The original reserves it after
/// the range has been taken from the address heap (`gvaspaceAlloc`), and when the
/// reservation fails it answers INSUFFICIENT_RESOURCES and leaves the range allocated.
pub fn virtual_reserves(block: &[u8]) -> bool {
    let mut params = Params::read(block);
    let _ = validate(&mut params);
    params.flags & (FLAG_LAZY | FLAG_EXTERNALLY_MANAGED) == 0
}

fn virtual_request(
    params: &mut Params,
    heap: &Heap,
    sorted_used: Option<&[Extent]>,
    used: Option<&dyn Fn(usize) -> Option<Extent>>,
) -> Result<Option<Extent>, NvStatus> {
    validate(params)?;
    if params.flags & FLAG_VIRTUAL == 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    let default_page = params.page_attr() == 0;
    let request_page = params.page_attr();
    let (page, align) = resources(params, Space::Virtual)?;
    if params.flags & FLAG_KERNEL_PRIVILEGED != 0 {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    let fixed = params.flags & FLAG_FIXED != 0;
    let mut offset = params.offset;
    let mut size = params.size;
    if fixed {
        // The part of the offset below the alignment comes off the size.
        let pad = offset % align;
        offset -= pad;
        size = size.wrapping_sub(pad);
    }
    // gvaspaceApplyDefaultAlignment: the largest page the range may be mapped with.
    let largest = match request_page {
        1 => PAGE_4K,
        2 => PAGE_64K,
        3 => PAGE_2M,
        _ if page == PAGE_2M => PAGE_2M,
        _ => PAGE_64K,
    };
    let size = size.wrapping_add(largest - 1) & !(largest - 1);
    let align = if params.flags & FLAG_ALIGNMENT_FORCE == 0 {
        align.max(largest).max(PAGE_64K)
    } else {
        align
    };
    // vaspaceFillAllocParams.
    if fixed {
        params.range_lo = offset;
        params.range_hi = offset.wrapping_add(size).wrapping_sub(1);
    } else if params.flags & FLAG_USE_BEGIN_END == 0 {
        params.range_lo = heap.start;
        params.range_hi = heap.limit;
    }
    if params.attr2 & 0x40 != 0 {
        params.range_hi = params.range_hi.min(GIB4 - 1);
    } else if !fixed
        && params.flags & FLAG_USE_BEGIN_END == 0
        && (params.range_hi - params.range_lo)
            .wrapping_add(1)
            .wrapping_sub(size)
            > GIB4
    {
        params.range_lo = params.range_lo.max(GIB4);
    }
    // A range smaller than the request: `vaspaceFillAllocParams` fails, and the original
    // drops that failure. The object is made without a range; the reply shows the
    // attributes and the alignment, and offset 0.
    if params
        .range_hi
        .wrapping_sub(params.range_lo)
        .wrapping_add(1)
        < size
    {
        params.alignment = align;
        if default_page {
            params.attr &= !(3 << 23);
        }
        params.set_physicality(2);
        params.offset = 0;
        params.limit = params.size - 1;
        return Ok(None);
    }
    let range = Extent {
        base: params.range_lo.max(heap.start),
        last: params.range_hi.min(heap.limit),
    };
    let placed = if heap.externally_owned
        || params.range_hi < params.range_lo
        || range.last < range.base
        || size > range.last - range.base + 1
    {
        None
    } else if let Some(sorted) = sorted_used {
        let down = params.flags & FLAG_GROWS_DOWN != 0;
        if size == 0 || align == 0 {
            None
        } else {
            free_blocks_sorted(heap.start, heap.limit, sorted, down, |low, high| {
                if high < range.base || low > range.last {
                    return None;
                }
                let (block_lo, block_hi) = (low.max(range.base), high.min(range.last));
                let start = if down {
                    block_hi.wrapping_sub(size).wrapping_add(1) / align * align
                } else {
                    block_lo.checked_add(align - 1)? / align * align
                };
                let end = start.checked_add(size - 1)?;
                (start >= low && end <= high && start >= range.base && end <= range.last)
                    .then_some(start)
            })
        }
    } else if let Some(used_fn) = used {
        heap_fit(
            Extent {
                base: heap.start,
                last: heap.limit,
            },
            range,
            size,
            align,
            params.flags & FLAG_GROWS_DOWN != 0,
            used_fn,
        )
    } else {
        None
    };
    let Some(address) = placed else {
        return Err(status::INSUFFICIENT_RESOURCES);
    };
    params.alignment = align;
    if default_page {
        params.attr &= !(3 << 23);
    }
    params.set_physicality(2);
    params.offset = address;
    params.size = size;
    params.limit = size - 1;
    Ok(Some(Extent {
        base: address,
        last: address + (size - 1),
    }))
}

/// What `NV_ESC_RM_ALLOC_MEMORY` with class 0x71 asks: the user range to pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OsDescriptor {
    pub address: u64,
    pub pages: u64,
    /// `os_lock_user_pages` flag: the pages are pinned for writing.
    pub writable: bool,
    pub gpu_cacheable: bool,
    /// MEMORY_PROTECTION UNPROTECTED (flags 26:25 = 2).
    pub unprotected: bool,
    /// The NVOS02 flags pass the checks that follow the pinning for user pages (cached and
    /// non-contiguous); otherwise the request ends INVALID_FLAGS after it.
    pub pages_accepted: bool,
    /// A zero limit: INVALID_PARAM_STRUCT after the pinning.
    pub empty: bool,
}

/// `RmAllocOsDescriptor` and `RmCreateOsDescriptor`: the checks in front of the page
/// pinning, from the NVOS02 flags, the user address and the limit.
pub fn os_descriptor(flags: u32, address: u64, limit: u64) -> Result<OsDescriptor, NvStatus> {
    let (physicality, location, coherency) =
        (flags >> 4 & 0xf, flags >> 8 & 0xf, flags >> 12 & 0xf);
    if location != 0 || flags >> 30 != 1 {
        return Err(status::INVALID_FLAGS);
    }
    if !matches!(coherency, 0 | 1 | 5) {
        return Err(status::INVALID_FLAGS);
    }
    if address & (PAGE_4K - 1) != 0 {
        return Err(status::NOT_SUPPORTED);
    }
    if limit == u64::MAX {
        return Err(status::INVALID_LIMIT);
    }
    Ok(OsDescriptor {
        address,
        pages: 1 + limit / PAGE_4K,
        writable: flags & 0x20_0000 == 0,
        gpu_cacheable: flags & 0x4_0000 != 0,
        unprotected: flags >> 25 & 3 == 2,
        pages_accepted: coherency != 0 && physicality != 0,
        empty: limit == 0,
    })
}

/// A page allocation, a pinned user range or a kernel mapping the operating system made.
pub type OsToken = u64;

/// `nv_usermap_access_params_t` and the other arguments of
/// `nv_add_mapping_context_to_file` for a system memory mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappingContext {
    /// The descriptor of the file the mapping will be made through.
    pub descriptor: i32,
    /// `NV_PROTECT_*` (3 read and write).
    pub protection: u32,
    pub pages: OsToken,
    /// First page of the allocation the mapping covers.
    pub page_index: u64,
    /// The address `NV_ESC_RM_MAP_MEMORY` returned.
    pub address: u64,
    pub size: u64,
    /// The request's offset, rounded down to a page.
    pub offset: u64,
    /// The pages covered: base address and length.
    pub area_base: u64,
    pub area_size: u64,
    /// `NVOS33_FLAGS_CACHING_TYPE` of the request after the dispatcher (6 default).
    pub caching: u32,
}

/// A GPU's VRAM scrubber as the memory objects see it ([`OsMemory::vidmem_scrubber`]): stock PMA's
/// `scrubberValid` (PMA_SCRUBBER_VALID / PMA_SCRUBBER_INVALID, phys_mem_allocator_util.h:44-45; valid
/// from `pmaRegMemScrub`, invalid from `pmaUnregMemScrub` or a failed submit, phys_mem_allocator.c:
/// 340-360, 1427-1443, 1522-1541), plus Off: no scrubber, as a PMA without scrub-on-free.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScrubberState {
    /// No copy-engine scrubber: every provider but the R620 one, and the R620 one unless
    /// `r620_scrub_ce=2` and it was built. Grants are zeroed by [`OsMemory::zero_video`].
    #[default]
    Off,
    Valid,
    /// It failed: nothing is submitted to it again in this session.
    Invalid,
}

/// A copy-engine memset the provider could not submit or confirm ([`OsMemory::vidmem_scrub_submit`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScrubFailure {
    pub status: NvStatus,
    /// The copy engine may still write the range later: a kick of it reached (or may yet reach) the GPU
    /// and its completion was not seen. Its frames must not go to an owner again in this session, or a
    /// late memset would clear that owner's data (scrub plan S9 review). `false`: nothing of it was
    /// handed to the GPU.
    pub may_write: bool,
}

impl ScrubFailure {
    /// A memset nothing of which reached the GPU.
    pub const fn unsent(status: NvStatus) -> Self {
        Self {
            status,
            may_write: false,
        }
    }
}

/// The operating-system side of memory objects: the functions of the open kernel interface
/// layer the original calls on these paths, plus the two hardware operations of this slice.
pub trait OsMemory {
    /// Pairs of CPU wall-clock microseconds and GPU nanoseconds, in wire order.
    fn ada_os_time_samples(&mut self, _gpu: u32, _samples: &mut [[u8; 16]]) -> NvStatus {
        status::NOT_SUPPORTED
    }

    /// `kgraphicsLoadStaticInfo` on a GSP-RM 620 Ada GPU: entry `index` of engine 0's GR info
    /// list (`NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_INFO`), asked of GSP-RM once on
    /// `subdevice` and cached for the life of the GSP-RM session.
    fn ada_gr_info(
        &mut self,
        _gpu: u32,
        _client: u32,
        _subdevice: u32,
        _index: u32,
        _value: &mut u32,
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }

    /// Whether GSP-RM 620 of this GPU polls every RM_USER_SHARED_DATA field into the shared page
    /// already: the R620 runtime sends `SET_DATA_POLL` with mask ~0 once the page is known
    /// (stock's `RmDebugRusdPolling = FORCE_ENABLE`, gpu_user_shared_data.c:310-317).
    fn ada_rusd_polling(&mut self, _gpu: u32) -> bool {
        false
    }

    /// The PCIe Link Capabilities and Link Control | Link Status << 16 registers of the GPU and
    /// of the PCIe root port above it, in that order, from config space (stock CPU-RM's
    /// `kbifControlGetPCIEInfo`, kernel_bif.c:1427-1720); 0 for a register that cannot be read.
    fn ada_pcie_link_regs(&mut self, _gpu: u32) -> Result<[u32; 4], NvStatus> {
        Err(status::NOT_SUPPORTED)
    }

    /// One flat control on GSP-RM 620 of this GPU whose parameter structure is
    /// `{ NvU32 count; { NvU32 index; NvU32 data; } list[]; }` of `struct_len` bytes: the
    /// structure is built from `list` (count = `list.len() / 8`, the rest zero), sent on the
    /// client's `object` (mirrored into GSP-RM first), and on NV_OK the list part comes back
    /// into `list`. Used for the V2 forms stock CPU-RM converts deprecated v1 controls into:
    /// `NV2080_CTRL_CMD_BIOS_GET_INFO_V2` (124 bytes) and `NV2080_CTRL_CMD_BUS_GET_INFO_V2`
    /// (420 bytes).
    fn ada_gsp_list_control(
        &mut self,
        _gpu: u32,
        _client: u32,
        _object: u32,
        _cmd: u32,
        _struct_len: usize,
        _list: &mut [u8],
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }

    /// `nv_alloc_pages` of `count` 4 KiB pages in granules of `page` bytes (zeroed,
    /// encrypted as the host is; `node` is a NUMA node or -1).
    fn alloc_pages(
        &mut self,
        gpu: u32,
        count: u64,
        page: u64,
        contiguous: bool,
        cache: u32,
        node: i32,
    ) -> Result<OsToken, NvStatus>;
    /// The page GSP-RM fills with RM_USER_SHARED_DATA, shared by every object of the class.
    /// Each call returns one use of the same allocation.
    fn shared_pages(&mut self, _gpu: u32) -> Result<OsToken, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// `nv_free_pages`.
    fn free_pages(&mut self, gpu: u32, pages: OsToken, count: u64, contiguous: bool, cache: u32);
    /// `nv_alloc_kernel_mapping` of `size` bytes from the start of the allocation.
    fn kernel_map(&mut self, gpu: u32, pages: OsToken, size: u64) -> Result<(), NvStatus>;
    /// `nv_free_kernel_mapping`.
    fn kernel_unmap(&mut self, gpu: u32, pages: OsToken);
    /// `nv_alloc_user_mapping`: the address `NV_ESC_RM_MAP_MEMORY` returns (in the open
    /// layer the physical address of the page plus the offset).
    fn user_map(
        &mut self,
        pages: OsToken,
        page_index: u64,
        page_offset: u32,
        size: u64,
        protection: u32,
    ) -> Result<u64, NvStatus>;
    /// `nv_free_user_mapping`.
    fn user_unmap(&mut self, pages: OsToken, address: u64);
    /// `os_match_mmap_offset`: the page of the allocation at this address.
    fn match_offset(&mut self, pages: OsToken, address: u64) -> Option<u64>;
    /// `nv_add_mapping_context_to_file` on the control node's state.
    fn add_context(&mut self, context: &MappingContext) -> NvStatus;
    /// `os_lock_user_pages`.
    fn lock_user_pages(
        &mut self,
        address: u64,
        count: u64,
        writable: bool,
    ) -> Result<OsToken, NvStatus>;
    /// `os_unlock_user_pages`.
    fn unlock_user_pages(&mut self, lock: OsToken, count: u64, writable: bool);
    /// `os_lookup_user_io_memory`, asked when the pinning answers INVALID_ADDRESS.
    fn lookup_user_io(&mut self, address: u64, count: u64) -> NvStatus;
    /// `nv_register_user_pages` for a pinned range; `unprotected` asks for memory that
    /// is not encrypted (NVOS02 MEMORY_PROTECTION UNPROTECTED).
    fn register_user_pages(
        &mut self,
        gpu: u32,
        lock: OsToken,
        count: u64,
        unprotected: bool,
    ) -> Result<OsToken, NvStatus>;
    /// `nv_unregister_user_pages`.
    fn unregister_user_pages(&mut self, gpu: u32, pages: OsToken, count: u64);
    /// Page-table memory for the range `[base, base + size)` of an address space, for a
    /// reservation that is neither lazy nor externally managed (`mmuWalkReserveEntries`,
    /// from the memory manager's page-level pools, which are framebuffer memory).
    fn reserve_page_tables(&mut self, gpu: u32, base: u64, size: u64) -> NvStatus;
    /// Hardware: the three cache operations the original issues when GPU-cacheable system
    /// memory is released (BAR0 0x70000, 0x70010 and 0x70004 each written 1 and polled).
    fn flush_gpu_cache(&mut self, gpu: u32);
    /// Resolves a POSIX file descriptor in the calling process to the `owner` token of the
    /// `/dev/nvidiactl` file it refers to, or `None` if invalid or not a control node file.
    fn ctl_fd_owner(&self, _fd: i32) -> Option<u64> {
        None
    }
    /// Hardware: a CPU mapping of video memory through BAR1 (`kbusMapFbAperture`); the
    /// address `NV_ESC_RM_MAP_MEMORY` returns.
    fn map_video(
        &mut self,
        gpu: u32,
        offset: u64,
        length: u64,
        descriptor: i32,
    ) -> Result<u64, NvStatus>;
    /// Hardware: the end of such a mapping.
    fn unmap_video(&mut self, gpu: u32, address: u64);
    /// Hardware: a CPU mapping of a BAR0 register window (`0xc361` usermode doorbell or
    /// `0x90e6` PMC page); returns the physical address (`BAR0 + offset`) and attaches an
    /// IO mapping context to `descriptor` (the device-node file).
    fn map_register(
        &mut self,
        _gpu: u32,
        _offset: u64,
        _length: u64,
        _write_only: bool,
        _descriptor: i32,
    ) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Hardware: the end of a BAR0 register-window mapping.
    fn unmap_register(&mut self, _gpu: u32, _address: u64) {}
    /// Stores `bytes` at byte `offset` of a page allocation through its kernel mapping
    /// (`memdescGetKernelMapping`, else `memmgrMemBeginTransfer`/`EndTransfer`): how the
    /// channel code writes a notification record into a client's notifier (0xc36f0108,
    /// `kchannelUpdateNotifierMem_IMPL`). A provider without that access answers
    /// NOT_SUPPORTED, which is the default.
    fn kernel_write(
        &mut self,
        _gpu: u32,
        _pages: OsToken,
        _offset: u64,
        _bytes: &[u8],
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }
    /// Whether video memory of `gpu` that its last object gives back must be kept rather than reused: a GPU TLB may
    /// still translate to it (on the R620 GPU, a downgrade invalidate failed and none succeeded since). The frames
    /// then stay allocated for good ([`Table::release_backing`]), as [`Self::free_pages`] keeps system memory in
    /// that state. No provider here has such TLBs: the default reuses.
    fn video_reuse_blocked(&mut self, _gpu: u32) -> bool {
        false
    }
    /// Zeroes `bytes` of video memory at FB offset `offset` of `gpu`, a grant of the physical allocator that is about
    /// to become a client's `0x40` object (`pte_kind` is the kind it will be mapped with). Asked only for a GPU of
    /// the R620 session (`GpuFacts::r620_session`), before the object exists; anything but OK fails the allocation
    /// with that status and nothing is recorded.
    ///
    /// Stock hands out only zeroed frames: PMA scrubs on free and reports `PMA_ALLOCATE_RESULT_IS_ZERO` for every
    /// frame it scrubbed (phys_mem_allocator.c:686-693), and refuses to allocate (INVALID_STATE) while its scrubber
    /// is not valid (phys_mem_allocator.c:777-788). Its allocation-time hook `memmgrScrubMemory_HAL`
    /// (video_mem.c:1396-1400) is the empty `_d44104` stub (g_mem_mgr_nvoc.h:1289-1293) for that reason. This hook
    /// is an interim deviation (VRAM scrub plan Stage 1): zero on allocation instead of scrubbing on free, until a
    /// copy-engine scrubber exists. The default zeroes nothing and records nothing (no `os` line), so providers
    /// without R620 GPUs, the memory oracle and the replay tests are unchanged.
    fn zero_video(&mut self, _gpu: u32, _offset: u64, _bytes: u64, _pte_kind: u8) -> NvStatus {
        status::OK
    }
    /// The copy-engine scrubber of `gpu` (VRAM scrub plan S11, stock PMA's scrubber object). Off by
    /// default: providers without one keep their behaviour. The calls below are made with the RM API's
    /// lock held, as stock's PMA calls hold its scrubber-valid lock (phys_mem_allocator.c:780, 1427).
    fn vidmem_scrubber(&mut self, _gpu: u32) -> ScrubberState {
        ScrubberState::Off
    }
    /// Submits a memset to 0 of `size` bytes of video memory at FB offset `base` (one scrub item: a run
    /// of `_scrubCombinePages`, at most SCRUB_MAX_BYTES_PER_LINE for the runs a grant's zero cuts, or a
    /// whole contiguous free, which stock frees as one page of its size, video_mem.c:394-398; the
    /// memset's copy-engine blocks share its one payload, ce_utils.c:717-770) to the scrubber and returns
    /// its work id without waiting: `_scrubMemory` with ASYNC | PIPELINED (mem_scrub.c:1047-1093) through
    /// `ceutilsMemset_IMPL` (ce_utils.c:650-773). Ids grow by one per submit and complete in order. `pte_kind` is the kind the memory is mapped with, for the provider's
    /// notes only (scrub plan unknown H6): the copy engine writes it physically without compression
    /// (DISABLE_PLC), as stock's scrubber does, whatever the kind.
    ///
    /// A failure that may have reached the GPU, or a failure of the GPU or the channel, leaves the scrubber
    /// Invalid (as stock invalidates PMA's scrubber when `scrubSubmitPages` fails,
    /// phys_mem_allocator.c:1522-1541). A request the provider refuses before anything is sent (a range
    /// outside what the scrubber may write, INVALID_ARGUMENT; a scrubber that is not Valid, INVALID_STATE)
    /// leaves it as it was: the caller invalidates it if the refusal should end its use, as [`zero_grant`]
    /// does on every failure.
    fn vidmem_scrub_submit(
        &mut self,
        _gpu: u32,
        _base: u64,
        _size: u64,
        _pte_kind: u8,
    ) -> Result<u64, ScrubFailure> {
        Err(ScrubFailure::unsent(status::NOT_SUPPORTED))
    }
    /// The work id the scrubber last completed (`_scrubCheckProgress` -> `ceutilsUpdateProgress_IMPL`,
    /// mem_scrub.c:999-1039, ce_utils.c:916-951); 0 without a scrubber.
    fn vidmem_scrub_progress(&mut self, _gpu: u32) -> u64 {
        0
    }
    /// Waits until work `id` completed, at most `GPU_TIMEOUT_DEFAULT` (4 s, g_gpu_nvoc.h:907;
    /// `_waitForPayload`, mem_scrub.c:908-962), and returns the progress. A timeout (`TIMEOUT`) leaves
    /// the scrubber Invalid, and everything not completed may still be written.
    fn vidmem_scrub_wait(&mut self, _gpu: u32, _id: u64) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Marks the scrubber Invalid for the rest of the session (PMA's `scrubberValid` =
    /// PMA_SCRUBBER_INVALID after a failed submit, phys_mem_allocator.c:1537).
    fn vidmem_scrub_invalidate(&mut self, _gpu: u32) {}
}

/// How a client grant of the R620 session was zeroed ([`zero_grant`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrantZero {
    Zeroed,
    /// Not zeroed: the allocation fails with this status and the frames stay free.
    Refused(NvStatus),
    /// The copy engine may still write the frames (a memset of them was kicked and never seen to
    /// complete): the allocation fails with this status and the caller keeps the frames for the
    /// session, so no later owner's data can be cleared by it. They were zeroed by the CPU path too, so
    /// nothing of the previous owner stays readable in them.
    Kept(NvStatus),
}

/// Zeroes a client grant of the R620 session before its object exists (scrub plan S11): with a Valid
/// copy-engine scrubber ([`OsMemory::vidmem_scrubber`]) a synchronous memset of it, as
/// `ceutilsMemset_IMPL` without ASYNC (ce_utils.c:650-773: submit, then `channelWaitForFinishPayload`):
/// one scrub item per run of [`crate::gpu::ce_utils::scrub_runs`] (at most `SCRUB_MAX_BYTES_PER_LINE` each, the
/// grant's frame size), each waited for in turn while the next one is already submitted, so every run gets the
/// full `GPU_TIMEOUT_DEFAULT` of a stock memset's wait (the copy engine's fill rate is still unmeasured, scrub
/// plan unknown H13). Otherwise, and whenever the scrubber failed before any part of the memset reached the
/// GPU, the CPU path,
/// [`OsMemory::zero_video`] (Stage 1). A failure invalidates the scrubber (phys_mem_allocator.c:1537).
/// A failure after a part may have reached the GPU keeps the frames ([`GrantZero::Kept`], status
/// INVALID_STATE, stock's refusal while its scrubber is invalid, phys_mem_allocator.c:777-788) after the
/// CPU path zeroed them as well: a late memset writes zeros over zeros.
///
/// Stock zeroes on free and hands out frames its scrubber finished (PMA_ALLOCATE_RESULT_IS_ZERO,
/// phys_mem_allocator.c:693). With the scrub-on-free list armed (plan S12) this zeroes only the parts of a
/// grant that may hold someone else's data ([`Table::zero_grant_dirty`]); otherwise the whole grant.
pub fn zero_grant(os: &mut dyn OsMemory, gpu: u32, grant: &Video) -> GrantZero {
    let runs = crate::gpu::ce_utils::scrub_runs(grant.offset, grant.size, grant.page);
    if let Some(runs) = runs
        && os.vidmem_scrubber(gpu) == ScrubberState::Valid
    {
        match ce_zero(os, gpu, runs, grant.pte_kind) {
            Ok(()) => return GrantZero::Zeroed,
            Err(failure) => {
                os.vidmem_scrub_invalidate(gpu);
                if failure.may_write {
                    let _ = os.zero_video(gpu, grant.offset, grant.size, grant.pte_kind);
                    return GrantZero::Kept(status::INVALID_STATE);
                }
            }
        }
    }
    match os.zero_video(gpu, grant.offset, grant.size, grant.pte_kind) {
        status::OK => GrantZero::Zeroed,
        refused => GrantZero::Refused(refused),
    }
}

/// The page size scrub runs of `bytes` of video memory are cut by: the allocation's PMA frame size (`page`, at least
/// the 64 KiB frame; `pmaFreePages`' `size`, phys_mem_allocator.c:1385-1391, which `scrubSubmitPages` hands to
/// `_scrubCombinePages`, mem_scrub.c:438-444) when `bytes` is whole frames of it, else 64 KiB or 4 KiB; 0 when `bytes`
/// is not whole 4 KiB pages (no runs: the caller takes another path).
fn scrub_page(bytes: u64, page: u64) -> u64 {
    let frame = page.max(FRAME);
    if bytes.is_multiple_of(frame) {
        frame
    } else if bytes.is_multiple_of(FRAME) {
        FRAME
    } else if bytes.is_multiple_of(PAGE_4K) {
        PAGE_4K
    } else {
        0
    }
}

/// The copy-engine part of [`zero_grant`]: each run submitted, the previous one's id waited for after it, the
/// last one's at the end.
fn ce_zero(
    os: &mut dyn OsMemory,
    gpu: u32,
    runs: crate::gpu::ce_utils::ScrubRuns,
    pte_kind: u8,
) -> Result<(), ScrubFailure> {
    let wait = |os: &mut dyn OsMemory, id: u64| {
        os.vidmem_scrub_wait(gpu, id)
            .map(|_| ())
            .map_err(|status| ScrubFailure {
                status,
                may_write: true,
            })
    };
    let mut previous = None;
    for (base, size) in runs {
        let id = os
            .vidmem_scrub_submit(gpu, base, size, pte_kind)
            .map_err(|failure| {
                // an earlier run of this grant may still be in flight
                ScrubFailure {
                    may_write: failure.may_write || previous.is_some(),
                    ..failure
                }
            })?;
        if let Some(earlier) = previous.replace(id) {
            wait(os, earlier)?;
        }
    }
    match previous {
        Some(last) => wait(os, last),
        None => Ok(()),
    }
}

/// No operating-system side: page allocation and pinning are unavailable.
pub struct NoOs;
impl OsMemory for NoOs {
    fn alloc_pages(
        &mut self,
        _: u32,
        _: u64,
        _: u64,
        _: bool,
        _: u32,
        _: i32,
    ) -> Result<OsToken, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {}
    fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
    fn user_map(&mut self, _: OsToken, _: u64, _: u32, _: u64, _: u32) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn user_unmap(&mut self, _: OsToken, _: u64) {}
    fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
        None
    }
    fn add_context(&mut self, _: &MappingContext) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
    fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn register_user_pages(
        &mut self,
        _: u32,
        _: OsToken,
        _: u64,
        _: bool,
    ) -> Result<OsToken, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
    fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn flush_gpu_cache(&mut self, _: u32) {}
    fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn unmap_video(&mut self, _: u32, _: u64) {}
}

/// What a memory object holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backing {
    /// Frames of the physical memory allocator.
    Video {
        offset: u64,
        bytes: u64,
        page: u64,
        pte_kind: u8,
    },
    /// A BAR0 register window (`0xc361` VOLTA_USERMODE_A or `0x90e6` GF100_SUBDEVICE_MASTER).
    Register {
        offset: u64,
        bytes: u64,
        write_only: bool,
    },
    /// Pages of the operating system.
    System {
        pages: OsToken,
        contiguous: bool,
        cache: u32,
        gpu_cacheable: bool,
        kernel_mapped: bool,
    },
    /// A range of an address space (the 0x90f1 object `space`); no range when the
    /// original made the object without one.
    Virtual { space: u32, range: Option<Extent> },
    /// Pinned user pages.
    UserPages {
        lock: OsToken,
        pages: OsToken,
        writable: bool,
    },
}

/// One memory object (the resource server holds its handle).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Object {
    pub client: u32,
    pub handle: u32,
    pub gpu: u32,
    /// Bytes of the object (`Memory::Length`).
    pub size: u64,
    pub backing: Backing,
    /// The ThirdPartyP2P object the video memory is registered with (0x503c0104).
    pub p2p: u32,
    /// True when created via `NV_ESC_RM_DUP_OBJECT`; freeing does not release backing storage.
    pub duped: bool,
}

/// One CPU mapping `NV_ESC_RM_MAP_MEMORY` made (the resource server's `RsCpuMapping`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapping {
    pub client: u32,
    pub memory: u32,
    /// The address the request returned; `NV_ESC_RM_UNMAP_MEMORY` names the mapping by it.
    pub address: u64,
    pub video: bool,
}

pub const OBJECTS: usize = 2560;
pub const MAPPINGS: usize = 3072;

/// `MAX_SCRUB_ITEMS` (mem_scrub.h:56): the scrub list's slots, the most scrub items outstanding at once.
pub const SCRUB_ITEMS: usize = crate::gpu::ce_utils::MAX_SCRUB_ITEMS as usize;
/// Slots of the dirty set ([`ScrubList`]): extents of free video memory whose content may still belong to someone else.
/// Not stock (stock has no such set; scrub plan S12(b)): a set that runs full merges its two nearest extents, which only
/// widens what the next grants zero.
pub const DIRTY_SLOTS: usize = 256;
/// The id of a scrub item whose memset failed after a kick of it may have reached the GPU (`ScrubFailure::may_write`):
/// no progress ever reaches it, so its frames stay out of the allocator for the session (scrub plan S9 review: a late
/// memset must not clear a later owner's data).
pub const SCRUB_ID_NEVER: u64 = u64::MAX;

/// One pending scrub item (`SCRUB_NODE`, mem_scrub.h:61-68): freed video memory the copy engine was asked to zero,
/// and the work id whose completion says it did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScrubNode {
    pub base: u64,
    pub size: u64,
    pub id: u64,
}

impl ScrubNode {
    /// The item's frames; `size` is never 0 (the free path submits no empty run).
    pub const fn extent(&self) -> Extent {
        Extent {
            base: self.base,
            last: self.base.wrapping_add(self.size.wrapping_sub(1)),
        }
    }
}

const fn overlaps(a: Extent, b: Extent) -> bool {
    a.base <= b.last && b.base <= a.last
}

/// Whether `b` overlaps `a` or starts or ends right next to it.
const fn touches(a: Extent, b: Extent) -> bool {
    overlaps(a, b)
        || (a.last != u64::MAX && a.last + 1 == b.base)
        || (b.last != u64::MAX && b.last + 1 == a.base)
}

const fn union(a: Extent, b: Extent) -> Extent {
    Extent {
        base: if a.base < b.base { a.base } else { b.base },
        last: if a.last > b.last { a.last } else { b.last },
    }
}

/// The R620 session's scrub-on-free state (VRAM scrub plan S12): stock PMA's scrubber list (`OBJMEMSCRUB`'s
/// `pScrubList` ring, `lastSeenIdByClient`, `lastSubmittedWorkId`, `scrubListSize`, mem_scrub.h:78-90) for the frames
/// a free handed to the copy engine, and a dirty set of free frames that may still hold someone else's data.
///
/// - Pending items: a FIFO of at most [`SCRUB_ITEMS`]. Stock places item `id` at slot `(id - 1) % MAX_SCRUB_ITEMS`
///   (`_scrubAddWorkToList`, mem_scrub.c:964-997) because only scrub items run on its scrubber's channel and their ids
///   are consecutive; here the synchronous memsets of a grant's dirty part share the channel ([`zero_grant`]), so the
///   list's ids may skip some. Slots are taken in submit order instead and each item keeps its id; retiring is
///   unchanged: oldest first, while its id has completed (`_scrubCheckLocked` / `_scrubCopyListItems`,
///   mem_scrub.c:323-372, 662-718). Their frames are never granted while pending (`ATTRIB_SCRUBBING`, regmap.c:1256-1278)
///   and the statistics count them free (regmap.c:767, 895-911).
/// - The dirty set: free extents whose content may belong to someone else: everything at the session's start, frames
///   freed while the scrubber is not Valid (stock allows that free unscrubbed, phys_mem_allocator.c:1436-1443), the
///   orphaned channel memory `Table::drop_video_orphan` lets go. A grant zeroes its part of the set first. Not stock:
///   stock refuses every allocation once its scrubber is invalid (phys_mem_allocator.c:777-788); the set keeps Stage 1's
///   zero on allocation for exactly the frames that need it.
///
/// Armed by the R620 `video_memory` for the session's region the first time the scrubber is not Off, so with
/// `r620_scrub_ce` 0 or 1 (and on every other GPU) it stays empty and nothing changes. [`Self::reset`] ends it with the
/// session.
pub struct ScrubList<A: RmAlloc = DefaultAlloc> {
    gpu: u32,
    /// The session's client region (`GpuFacts::video`) it was armed for; `None`: not armed.
    region: Option<Extent>,
    /// Pending items: slot `(head + i) % SCRUB_ITEMS` holds the `i`-th oldest, for `i < count`.
    ring: DynVec<ScrubNode, A>,
    head: usize,
    count: usize,
    /// `lastSeenIdByClient`: the progress the list last retired up to.
    last_seen: u64,
    /// `lastSubmittedWorkId`: the id of the newest item submitted.
    last_submitted: u64,
    /// The dirty set: `dirty[..dirty_len]`, unordered, not overlapping.
    dirty: DynVec<Extent, A>,
    dirty_len: usize,
}

impl<A: RmAlloc> Default for ScrubList<A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<A: RmAlloc> ScrubList<A> {
    pub const fn new() -> Self {
        Self {
            gpu: 0,
            region: None,
            ring: DynVec::new(),
            head: 0,
            count: 0,
            last_seen: 0,
            last_submitted: 0,
            dirty: DynVec::new(),
            dirty_len: 0,
        }
    }

    /// The region the list is armed for on `gpu`.
    pub fn armed(&self, gpu: u32) -> Option<Extent> {
        self.region.filter(|_| self.gpu == gpu)
    }

    /// Arms the list for `gpu`'s client region: the whole region becomes dirty (the session's start: nothing is known to
    /// be zero; scrub plan unknown H18), pending items stay. Nothing changes when it is armed for this region already.
    /// False, leaving it unarmed, when another GPU's items are still pending or its storage cannot be had (the caller
    /// then zeroes every grant whole, as before).
    pub fn arm(&mut self, gpu: u32, region: Extent) -> bool {
        if region.base > region.last {
            return false;
        }
        if self.armed(gpu) == Some(region) {
            return true;
        }
        if self.count != 0 && self.gpu != gpu {
            return false;
        }
        if self.gpu != gpu {
            (self.head, self.last_seen, self.last_submitted) = (0, 0, 0);
        }
        while self.ring.len() < SCRUB_ITEMS {
            if !self.ring.try_push(ScrubNode::default()) {
                return false;
            }
        }
        while self.dirty.len() < DIRTY_SLOTS {
            if !self.dirty.try_push(Extent { base: 0, last: 0 }) {
                return false;
            }
        }
        self.gpu = gpu;
        self.region = Some(region);
        self.dirty_all();
        true
    }

    /// The session ended (`scrubberDestruct`, mem_scrub.c:247-320, which leaves no item pending): the list forgets its
    /// region, its items and its dirty set. The ids restart with the next session's scrubber. Its storage stays.
    pub fn reset(&mut self, gpu: u32) {
        if self.region.is_some() && self.gpu != gpu {
            return;
        }
        self.region = None;
        (self.head, self.count) = (0, 0);
        (self.last_seen, self.last_submitted) = (0, 0);
        self.dirty_len = 0;
    }

    /// Items pending (`scrubListSize`).
    pub fn pending(&self) -> usize {
        self.count
    }

    /// `_scrubGetFreeEntries` (mem_scrub.c:780-786) is 0.
    pub fn full(&self) -> bool {
        self.count >= SCRUB_ITEMS
    }

    /// `lastSeenIdByClient` and `lastSubmittedWorkId`.
    pub fn ids(&self) -> (u64, u64) {
        (self.last_seen, self.last_submitted)
    }

    /// The `i`-th oldest pending item.
    pub fn item(&self, i: usize) -> Option<ScrubNode> {
        if i >= self.count {
            return None;
        }
        self.ring.get((self.head + i) % SCRUB_ITEMS).copied()
    }

    /// The oldest pending item's id.
    pub fn oldest(&self) -> Option<u64> {
        self.item(0).map(|item| item.id)
    }

    /// `_scrubAddWorkToList` (mem_scrub.c:964-997): a submitted item, at the end. False when the list is full or has no
    /// storage (the caller waits for the oldest first, `_scrubCheckAndSubmit`, mem_scrub.c:720-777).
    pub fn push(&mut self, base: u64, size: u64, id: u64) -> bool {
        if self.full() || size == 0 {
            return false;
        }
        let slot = (self.head + self.count) % SCRUB_ITEMS;
        let Some(node) = self.ring.get_mut(slot) else {
            return false;
        };
        *node = ScrubNode { base, size, id };
        self.count += 1;
        if id != SCRUB_ID_NEVER {
            self.last_submitted = id;
        }
        true
    }

    /// `_scrubCheckLocked` (mem_scrub.c:323-372) with the scrubber's progress `completed`: the items whose id has
    /// completed leave the list, oldest first (their frames can be granted again). Returns how many left.
    pub fn retire(&mut self, completed: u64) -> usize {
        let mut retired = 0;
        while let Some(oldest) = self.oldest() {
            if oldest > completed {
                break;
            }
            self.head = (self.head + 1) % SCRUB_ITEMS;
            self.count -= 1;
            retired += 1;
        }
        let seen = completed.min(self.last_submitted);
        if seen > self.last_seen {
            self.last_seen = seen;
        }
        retired
    }

    /// `scrubCheckAndWaitForSize` (mem_scrub.c:593-660) for an allocation of `pages` pages of `page` bytes that ran out
    /// of memory: the id to wait for (`ce_utils::target_for`). `None`: nothing pending (stock's NO_MEMORY).
    pub fn target_for(&self, pages: u64, page: u64) -> Option<u64> {
        let items = (0..self.count).filter_map(|i| self.item(i).map(|item| (item.id, item.size)));
        crate::gpu::ce_utils::target_for(items, pages, page)
    }

    /// The frames of the pending items, oldest first.
    pub fn pending_extents(&self) -> impl Iterator<Item = Extent> + '_ {
        (0..self.count).filter_map(|i| self.item(i).map(|item| item.extent()))
    }

    /// The dirty set's extents, unordered.
    pub fn dirty(&self) -> &[Extent] {
        let n = self.dirty_len.min(self.dirty.len());
        &self.dirty.as_slice()[..n]
    }

    /// Everything in the region is dirty again.
    pub fn dirty_all(&mut self) {
        let Some(region) = self.region else {
            return;
        };
        if let Some(slot) = self.dirty.get_mut(0) {
            *slot = region;
            self.dirty_len = 1;
        }
    }

    fn dirty_remove(&mut self, i: usize) {
        let last = self.dirty_len - 1;
        let moved = self.dirty[last];
        self.dirty[i] = moved;
        self.dirty_len = last;
    }

    /// `extent` may hold someone else's data: added to the dirty set, merged with every extent it touches. A full set
    /// absorbs it into its nearest extent instead (the frames between them become dirty too: more is zeroed later,
    /// never less).
    pub fn dirty_add(&mut self, extent: Extent) {
        if self.region.is_none() || extent.base > extent.last {
            return;
        }
        let mut extent = extent;
        loop {
            let mut i = 0;
            while i < self.dirty_len {
                let d = self.dirty[i];
                if touches(d, extent) {
                    extent = union(d, extent);
                    self.dirty_remove(i);
                } else {
                    i += 1;
                }
            }
            if self.dirty_len < self.dirty.len() {
                self.dirty[self.dirty_len] = extent;
                self.dirty_len += 1;
                return;
            }
            if self.dirty_len == 0 {
                // no storage (an armed list always has it)
                return;
            }
            // full: the nearest extent takes it (and the gap between them); merging again may join more
            let gap = |d: Extent| {
                if d.last < extent.base {
                    extent.base - d.last
                } else {
                    d.base.saturating_sub(extent.last)
                }
            };
            let mut nearest = 0;
            for i in 1..self.dirty_len {
                if gap(self.dirty[i]) < gap(self.dirty[nearest]) {
                    nearest = i;
                }
            }
            extent = union(self.dirty[nearest], extent);
            self.dirty_remove(nearest);
        }
    }

    /// The part of `grant` that is dirty, one piece at a time: the first piece from dirty slot `from` on, with the slot
    /// to continue from.
    pub fn dirty_piece(&self, grant: Extent, from: usize) -> Option<(usize, Extent)> {
        let dirty = self.dirty();
        (from..dirty.len()).find_map(|i| {
            let d = dirty[i];
            overlaps(d, grant).then(|| {
                (
                    i + 1,
                    Extent {
                        base: d.base.max(grant.base),
                        last: d.last.min(grant.last),
                    },
                )
            })
        })
    }

    /// `grant` was zeroed: it leaves the dirty set. Where taking it out would split an extent and the set has no room
    /// for the second half, that extent stays whole (dirty frames that are zero only cost a zero more).
    pub fn dirty_take(&mut self, grant: Extent) {
        let mut i = 0;
        while i < self.dirty_len {
            let d = self.dirty[i];
            if !overlaps(d, grant) {
                i += 1;
                continue;
            }
            let left = (d.base < grant.base).then(|| Extent {
                base: d.base,
                last: grant.base - 1,
            });
            let right = (d.last > grant.last).then(|| Extent {
                base: grant.last + 1,
                last: d.last,
            });
            match (left, right) {
                (Some(left), Some(right)) => {
                    if self.dirty_len < self.dirty.len() {
                        self.dirty[i] = left;
                        self.dirty[self.dirty_len] = right;
                        self.dirty_len += 1;
                    }
                }
                (Some(part), None) | (None, Some(part)) => self.dirty[i] = part,
                (None, None) => {
                    self.dirty_remove(i);
                    continue;
                }
            }
            i += 1;
        }
    }
}

/// What the R620 teardown sweep leaves alone ([`Table::sweep_skip`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SweepSkip {
    /// The scrub-on-free list is not armed (`r620_scrub_ce` 0 or 1): the video extents rows and pins still hold, as
    /// Stage 1's sweep.
    Live,
    /// Armed: those, and every frame of the armed region that is neither dirty nor pending (the copy engine scrubbed
    /// it on free).
    ScrubbedOnFree,
    /// Armed, but the frames scrubbed on free could not be listed (the scratch could not grow): only what rows and pins
    /// hold, as Stage 1's sweep, so every touched frame no row holds is zeroed (more than needed, never less; S12
    /// review).
    LiveFallback,
}

/// One UVM-owned 2 MiB VRAM chunk tracked in [`Table::uvm_chunks`] (`UvmPmm`, managed plan S5;
/// stock `nvUvmInterfacePmaAllocPages`, `nv_gpu_ops.c:5566-5599`, `uvm_pmm_gpu.c:1937-2051`).
///
/// Stored in its own slab (never as a client-0/handle-0 row in [`Table::objects`]) so
/// [`Table::drop_video_orphan`] never touches it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmChunk {
    pub gpu: u32,
    pub backing: Backing,
    /// Set when `UvmCh` became `Invalid` or stale TLBs blocked reuse on free: the frames stay
    /// occupied in `uvm_chunks` until session reset / GPU detach ([`Table::drop_uvm_chunks`])
    /// and are never returned to the physical allocator or scrubber.
    pub quarantined: bool,
}

/// Outcome of releasing a UVM VRAM chunk ([`Table::release_uvm_chunk`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UvmChunkRelease {
    /// The slab ID did not match any live entry for that GPU.
    NotFound,
    /// The slab entry was removed and its frames were returned to the physical allocator
    /// through [`Table::release_backing`] (including S12 scrub-on-free when armed).
    Released,
    /// The frames were kept out of the physical allocator (quarantined forever on
    /// `UvmCh::Invalid`, quarantined on stale TLBs via [`OsMemory::video_reuse_blocked`],
    /// or still referenced elsewhere).
    Quarantined,
}

/// Inclusive VA range `[DMA_VA_START, DMA_VA_END]` used by dynamic `NV_ESC_RM_MAP_MEMORY_DMA`
/// (`0x57`) allocations when `hDma` has no fixed virtual range (`NV01_MEMORY_VIRTUAL` `0x70`):
/// starts at 8 GiB (above GSP-RM's split-VAS server window `[4 GiB, 4.5 GiB)` and typical
/// `0x50a0` pushbuffer ranges) and stops below the kernel falcon context window (`0xf8_0000_0000`).
pub const DMA_VA_START: u64 = 0x2_0000_0000;
pub const DMA_VA_END: u64 = 0xf0_0000_0000 - 1;

/// One active `NV_ESC_RM_MAP_MEMORY_DMA` (`0x57`) VA range tracked in [`Table::dma_mappings`] so
/// dynamic DMA mappings never overlap one another or `0x50a0` virtual reservations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaMapping {
    pub client: u32,
    pub space: u32,
    pub dma: u32,
    pub memory: u32,
    pub base: u64,
    pub size: u64,
}

/// First aligned gap of `size` bytes inside `[first, last]` not covered by sorted `used` extents.
fn first_fit_sorted(first: u64, last: u64, size: u64, align: u64, used: &[Extent]) -> Option<u64> {
    if size == 0 || align == 0 || first > last {
        return None;
    }
    let mut cursor = first;
    for &ext in used {
        if ext.last < cursor {
            continue;
        }
        if ext.base > cursor {
            let gap_hi = ext.base.saturating_sub(1).min(last);
            if let Some(start) = cursor.checked_add(align - 1).map(|v| (v / align) * align)
                && let Some(end) = start.checked_add(size - 1)
                && end <= gap_hi
            {
                return Some(start);
            }
        }
        if ext.last >= last {
            return None;
        }
        cursor = ext.last.saturating_add(1);
    }
    let start = cursor.checked_add(align - 1).map(|v| (v / align) * align)?;
    let end = start.checked_add(size - 1)?;
    (end <= last).then_some(start)
}

/// The memory objects and CPU mappings of a node.
pub struct Table<A: RmAlloc = DefaultAlloc> {
    pub objects: Slab<Object, 0, A>,
    pub mappings: Slab<Mapping, 0, A>,
    /// Active GPU-VA ranges created by `NV_ESC_RM_MAP_MEMORY_DMA` (`0x57`).
    pub dma_mappings: Slab<DmaMapping, 0, A>,
    /// Mapped byte length of the most recent `NV_ESC_RM_UNMAP_MEMORY_DMA` (`0x58`) removal,
    /// consumed by `gsp_route::post_unmap_memory_dma` when `length == 0`.
    pub last_unmap_dma_size: u64,
    /// Backings currently pinned by in-flight FD export slots (prevents premature release
    /// when the exporting handle is freed before the peer imports the FD).
    export_pins: Slab<(u32, Backing), 0, A>,
    /// The references UVM external mappings hold on memory objects ([`Self::uvm_pin`]): a copy of the object and how
    /// many mappings share it. Stock UVM dups the memory when it maps it (`nvUvmInterfaceDupMemory`,
    /// uvm_map_external.c:896-922) and frees the dup with the last mapping that shares it (`uvm_release_rm_handle`,
    /// 580-592), so the frames stay allocated while the GPU can still reach them.
    uvm_pins: Slab<(Object, u32), 0, A>,
    /// UVM-owned 2 MiB VRAM chunks (`UvmPmm`, managed plan S5). Merged into
    /// [`Self::collect_video_extents`], [`Self::has_backing_ref`], and
    /// [`Self::video_allocated_bytes`] so they count as used like stock PMA chunks and never
    /// collide with RM objects or pins; never stored as client-0/handle-0 rows.
    uvm_chunks: Slab<UvmChunk, 0, A>,
    scratch: DynVec<Extent, A>,
    /// The R620 session's scrub-on-free list and dirty set (scrub plan S12; empty and unarmed unless the GPU's
    /// copy-engine scrubber is in use).
    pub scrub: ScrubList<A>,
}

impl<A: RmAlloc> Default for Table<A> {
    fn default() -> Self {
        Self::new()
    }
}

/// Canonical identity check for whether two memory objects share the same underlying
/// OS pages, pinned user range, or GPU VRAM extent.
pub fn backing_shares_resource(gpu_a: u32, a: Backing, gpu_b: u32, b: Backing) -> bool {
    match (a, b) {
        (Backing::System { pages: pa, .. }, Backing::System { pages: pb, .. }) => {
            pa != 0 && pa == pb
        }
        (Backing::UserPages { lock: la, .. }, Backing::UserPages { lock: lb, .. }) => {
            la != 0 && la == lb
        }
        (
            Backing::Video {
                offset: oa,
                bytes: ba,
                ..
            },
            Backing::Video {
                offset: ob,
                bytes: bb,
                ..
            },
        ) => gpu_a == gpu_b && ba != 0 && oa == ob && ba == bb,
        _ => false,
    }
}

impl<A: RmAlloc> Table<A> {
    pub const fn new() -> Self {
        Self {
            objects: Slab::new(),
            mappings: Slab::new(),
            dma_mappings: Slab::new(),
            last_unmap_dma_size: 0,
            export_pins: Slab::new(),
            uvm_pins: Slab::new(),
            uvm_chunks: Slab::new(),
            scratch: DynVec::new(),
            scrub: ScrubList::new(),
        }
    }

    /// Pins a backing referenced by an FD export slot so freeing the source handle does not
    /// release OS pages / VRAM / user-page locks before a peer imports it.
    pub fn pin_export(&mut self, gpu: u32, backing: Backing) -> bool {
        let Some(idx) = self.export_pins.alloc_slot() else {
            return false;
        };
        self.export_pins[idx] = Some((gpu, backing));
        true
    }

    /// Releases one export-slot pin for `(gpu, backing)`.
    pub fn unpin_export(&mut self, gpu: u32, backing: Backing) {
        if let Some(slot) = self
            .export_pins
            .iter_mut()
            .find(|s| s.is_some_and(|(g, b)| backing_shares_resource(g, b, gpu, backing)))
        {
            *slot = None;
        }
    }

    /// `nvUvmInterfaceDupMemory` for a UVM external mapping (uvm_map_external.c:896-922): a reference on the memory
    /// object `(client, handle)` that keeps its backing (video frames, system pages, locked user pages) allocated
    /// after the handle is freed, until the last mapping that shares the reference goes ([`Self::uvm_pin_put`]).
    /// Returns the pin (never 0) holding one reference; `None` when there is no such object or no room (stock's
    /// failed dup or allocation, which fails the mapping before any PTE is written).
    pub fn uvm_pin(&mut self, client: u32, handle: u32) -> Option<u32> {
        let object = self.find(client, handle)?;
        let slot = self.uvm_pins.alloc_slot()?;
        let pin = u32::try_from(slot).ok()?.checked_add(1)?;
        self.uvm_pins[slot] = Some((
            Object {
                duped: true,
                ..object
            },
            1,
        ));
        Some(pin)
    }

    /// `uvm_ext_gpu_map_split`: one more mapping shares `pin` (`nv_kref_get` of the dup, uvm_map_external.c:760-762).
    /// False when `pin` names no pin (or its count would overflow): the caller splits nothing.
    pub fn uvm_pin_get(&mut self, pin: u32) -> bool {
        let Some(Some((_, refs))) = self.uvm_pin_slot(pin) else {
            return false;
        };
        match refs.checked_add(1) {
            Some(more) => {
                *refs = more;
                true
            }
            None => false,
        }
    }

    /// `uvm_ext_gpu_map_destroy` then `uvm_ext_gpu_map_free_internal`: one mapping of `pin` is gone, after its PTEs
    /// were cleared and the TLB invalidated, and its reference goes (`nv_kref_put`, uvm_map_external.c:1241-1242). The
    /// last one frees the dup (`uvm_release_rm_handle` -> `FreeDupedHandle`, 580-592): the backing goes back through
    /// [`Self::release_backing`], which releases nothing while another object or pin still references it and keeps
    /// video memory a GPU TLB may still reach. False when `pin` names no pin.
    pub fn uvm_pin_put(&mut self, pin: u32, os: &mut dyn OsMemory) -> bool {
        let Some(entry) = self.uvm_pin_slot(pin) else {
            return false;
        };
        let Some((object, refs)) = entry else {
            return false;
        };
        if *refs > 1 {
            *refs -= 1;
            return true;
        }
        let object = *object;
        *entry = None;
        self.release_backing(&object, os);
        true
    }

    /// How many UVM pins of `gpu`'s memory are outstanding (0 once every UVM file is closed).
    pub fn uvm_pin_count(&self, gpu: u32) -> usize {
        self.uvm_pins
            .iter()
            .flatten()
            .filter(|(object, _)| object.gpu == gpu)
            .count()
    }

    fn uvm_pin_slot(&mut self, pin: u32) -> Option<&mut Option<(Object, u32)>> {
        let slot = usize::try_from(pin).ok()?.checked_sub(1)?;
        self.uvm_pins.get_mut(slot)
    }

    fn uvm_chunk_slot(&mut self, slab_id: u32) -> Option<&mut Option<UvmChunk>> {
        let slot = usize::try_from(slab_id).ok()?.checked_sub(1)?;
        self.uvm_chunks.get_mut(slot)
    }

    /// Returns the [`UvmChunk`] recorded under `slab_id` (1-based; 0 always yields `None`).
    pub fn uvm_chunk(&self, slab_id: u32) -> Option<UvmChunk> {
        let slot = usize::try_from(slab_id).ok()?.checked_sub(1)?;
        self.uvm_chunks.get(slot).copied().flatten()
    }

    /// Number of UVM VRAM chunks (both live and quarantined) currently held on `gpu`.
    pub fn uvm_chunk_count(&self, gpu: u32) -> usize {
        self.uvm_chunks
            .iter()
            .flatten()
            .filter(|chunk| chunk.gpu == gpu)
            .count()
    }

    /// Number of quarantined UVM VRAM chunks currently held on `gpu`.
    pub fn uvm_chunk_quarantined_count(&self, gpu: u32) -> usize {
        self.uvm_chunks
            .iter()
            .flatten()
            .filter(|chunk| chunk.gpu == gpu && chunk.quarantined)
            .count()
    }

    /// Records a granted physical VRAM extent in `uvm_chunks` (never as a client-0/handle-0 row
    /// in `objects`) and returns its 1-based slab ID.
    pub fn insert_uvm_chunk(&mut self, gpu: u32, grant: Video) -> Result<u32, NvStatus> {
        if grant.size == 0 {
            return Err(status::INVALID_ARGUMENT);
        }
        let slot = self
            .uvm_chunks
            .alloc_slot()
            .ok_or(status::INSUFFICIENT_RESOURCES)?;
        let Some(slab_id) = u32::try_from(slot).ok().and_then(|s| s.checked_add(1)) else {
            return Err(status::INSUFFICIENT_RESOURCES);
        };
        self.uvm_chunks[slot] = Some(UvmChunk {
            gpu,
            backing: Backing::Video {
                offset: grant.offset,
                bytes: grant.size,
                page: grant.page,
                pte_kind: grant.pte_kind,
            },
            quarantined: false,
        });
        Ok(slab_id)
    }

    /// Allocates one 2 MiB UVM VRAM chunk (`UVM_CHUNK_SIZE`) aligned to 2 MiB in `region` on
    /// `gpu` with `pte_kind` (typically `PTE_KIND_GENERIC_MEMORY = 0x06`, `uvm_turing_mmu.c:314`),
    /// inserts it into `uvm_chunks`, and returns `(slab_id, phys_base)`.
    pub fn alloc_uvm_chunk(
        &mut self,
        gpu: u32,
        region: &VideoRegion,
        pte_kind: u8,
    ) -> Result<(u32, u64), NvStatus> {
        let grant = self.video_alloc_raw(gpu, region, UVM_CHUNK_SIZE, UVM_CHUNK_SIZE, pte_kind)?;
        let slab_id = self.insert_uvm_chunk(gpu, grant)?;
        Ok((slab_id, grant.offset))
    }

    /// Marks `slab_id` on `gpu` quarantined forever (for the rest of the session, e.g. when
    /// `UvmCh` becomes `Invalid` while CE work may still touch the chunk). The entry stays in
    /// `uvm_chunks` so its frames are never returned to the allocator or scrubber, and
    /// [`Self::release_uvm_chunk`] will refuse to release it. Returns `true` if `slab_id` named
    /// an entry for `gpu`.
    pub fn quarantine_uvm_chunk(&mut self, gpu: u32, slab_id: u32) -> bool {
        let Some(Some(chunk)) = self.uvm_chunk_slot(slab_id) else {
            return false;
        };
        if chunk.gpu != gpu {
            return false;
        }
        chunk.quarantined = true;
        true
    }

    /// Releases one UVM VRAM chunk (`slab_id`) on `gpu` through [`Self::release_backing`] so
    /// stale-TLB quarantine (`OsMemory::video_reuse_blocked`) and S12 scrub-on-free apply
    /// (stock `nvGpuOpsPmaFreePages` -> `pmaFreePages`, `nv_gpu_ops.c:5635-5659`,
    /// `phys_mem_allocator.c:1385-1545`).
    ///
    /// A chunk already marked quarantined ([`Self::quarantine_uvm_chunk`]) stays in `uvm_chunks`
    /// and returns [`UvmChunkRelease::Quarantined`]. When `os.video_reuse_blocked(gpu)` is true,
    /// the chunk is re-marked quarantined in `uvm_chunks` (never creating a client-0/handle-0 row
    /// in `objects`, preserving [`Self::drop_video_orphan`] safety and clean session reset).
    pub fn release_uvm_chunk(
        &mut self,
        gpu: u32,
        slab_id: u32,
        os: &mut dyn OsMemory,
    ) -> UvmChunkRelease {
        let Some(slot) = self.uvm_chunk_slot(slab_id) else {
            return UvmChunkRelease::NotFound;
        };
        let Some(chunk) = *slot else {
            return UvmChunkRelease::NotFound;
        };
        if chunk.gpu != gpu {
            return UvmChunkRelease::NotFound;
        }
        if chunk.quarantined {
            return UvmChunkRelease::Quarantined;
        }
        *slot = None;
        let size = match chunk.backing {
            Backing::Video { bytes, .. } => bytes,
            _ => 0,
        };
        let object = Object {
            client: 0,
            handle: 0,
            gpu: chunk.gpu,
            size,
            backing: chunk.backing,
            p2p: 0,
            duped: false,
        };
        if self.release_backing_with_quarantine(&object, os, false) {
            if !self.has_backing_ref(chunk.gpu, chunk.backing)
                && let Some(slot) = self.uvm_chunk_slot(slab_id)
            {
                *slot = Some(UvmChunk {
                    quarantined: true,
                    ..chunk
                });
            }
            UvmChunkRelease::Quarantined
        } else {
            UvmChunkRelease::Released
        }
    }

    /// Drops every UVM VRAM chunk slab entry owned by `gpu` (both live and quarantined).
    /// Called on GPU detach (`ControlNode::detach_full`) and R620 session stop
    /// (`gsp_client::r620_unpublish`, managed plan S5), before BAR1 unmap. When the
    /// scrub-on-free list is armed for `gpu`, dropped extents inside the armed region are marked
    /// dirty (like [`Self::drop_video_orphan`]) so a subsequent teardown sweep zeroes them.
    /// Returns the number of slab entries dropped.
    pub fn drop_uvm_chunks(&mut self, gpu: u32) -> usize {
        let region = self.scrub.armed(gpu);
        let mut dropped = 0usize;
        for slot in self.uvm_chunks.iter_mut() {
            let Some(chunk) = *slot else {
                continue;
            };
            if chunk.gpu != gpu {
                continue;
            }
            *slot = None;
            dropped += 1;
            if let Backing::Video { offset, bytes, .. } = chunk.backing
                && let (Some(region), Some(last)) = (
                    region,
                    bytes.checked_sub(1).and_then(|n| offset.checked_add(n)),
                )
                && offset >= region.base
                && last <= region.last
            {
                self.scrub.dirty_add(Extent { base: offset, last });
            }
        }
        dropped
    }

    /// Fills `self.scratch` with every allocated video extent of `gpu`, sorted by base: the frames of each memory
    /// object, the frames an FD export slot pins after the exported handle was freed, the frames a UVM external
    /// mapping pins ([`Self::uvm_pin`]), and the frames owned by UVM managed VRAM chunks ([`Self::uvm_chunks`]).
    /// Stock's `RmExportObject` dups the exported object into its export client
    /// (`hObjExportRmClient`, rmobjexportimport.c:324, 499-540), stock UVM dups the memory it maps
    /// (uvm_map_external.c:896-922), and stock PMA tracks UVM root chunks as allocated
    /// (`nvGpuOpsPmaAllocPages`, nv_gpu_ops.c:5566-5599), so those frames stay allocated until released.
    /// Aliases (dups, imports, pins of live objects) give the same extent more than once; the callers merge or skip
    /// overlaps.
    fn collect_video_extents(&mut self, gpu: u32) -> Result<(), NvStatus> {
        self.scratch.clear();
        let objects = self
            .objects
            .iter()
            .flatten()
            .map(|object| (object.gpu, object.backing));
        let pinned = self.export_pins.iter().flatten().copied();
        let mapped = self
            .uvm_pins
            .iter()
            .flatten()
            .map(|(object, _)| (object.gpu, object.backing));
        let chunks = self
            .uvm_chunks
            .iter()
            .flatten()
            .map(|chunk| (chunk.gpu, chunk.backing));
        for (owner, backing) in objects.chain(pinned).chain(mapped).chain(chunks) {
            if let Backing::Video { offset, bytes, .. } = backing
                && owner == gpu
                && bytes != 0
            {
                let ext = Extent {
                    base: offset,
                    last: offset.saturating_add(bytes - 1),
                };
                if !self.scratch.try_push(ext) {
                    return Err(status::INSUFFICIENT_RESOURCES);
                }
            }
        }
        sort_extents_by_base(self.scratch.as_mut_slice());
        Ok(())
    }
    /// Prepares `self.scratch` with every unavailable video extent of `gpu`, sorted by base:
    /// all live extents ([`Self::collect_video_extents`]) plus any pending scrub-on-free items
    /// (`ATTRIB_SCRUBBING`, regmap.c:1256-1278).
    fn collect_video_busy_extents(&mut self, gpu: u32) -> Result<(), NvStatus> {
        self.collect_video_extents(gpu)?;
        if self.scrub.armed(gpu).is_some() && self.scrub.pending() != 0 {
            for i in 0..self.scrub.pending() {
                if let Some(item) = self.scrub.item(i)
                    && !self.scratch.try_push(item.extent())
                {
                    return Err(status::INSUFFICIENT_RESOURCES);
                }
            }
            sort_extents_by_base(self.scratch.as_mut_slice());
        }
        Ok(())
    }
    /// Every video extent of `gpu` that a row, pin, or UVM VRAM chunk still holds, sorted by base (aliases appear more
    /// than once and may overlap): what the R620 teardown sweep must not zero (`gpu::gsp_client::sweep_run`). Valid
    /// until the next call that uses `self.scratch`.
    pub fn video_extents(&mut self, gpu: u32) -> Result<&[Extent], NvStatus> {
        self.collect_video_extents(gpu)?;
        Ok(self.scratch.as_slice())
    }
    /// Allocates a contiguous physical video-memory extent of `size` bytes aligned to `align`
    /// within `region` on `gpu` (`pmaRegmapScanContiguous` via [`free_blocks_sorted`], skipping
    /// all live objects, export pins, UVM pins, UVM VRAM chunks, and pending scrub items).
    /// Does not insert the extent into any table; callers record it in `objects` or `uvm_chunks`.
    pub fn video_alloc_raw(
        &mut self,
        gpu: u32,
        region: &VideoRegion,
        size: u64,
        align: u64,
        pte_kind: u8,
    ) -> Result<Video, NvStatus> {
        if size == 0
            || align == 0
            || !align.is_power_of_two()
            || !size.is_multiple_of(FRAME)
            || !align.is_multiple_of(FRAME)
            || region.base > region.last
        {
            return Err(status::INVALID_ARGUMENT);
        }
        self.collect_video_busy_extents(gpu)?;
        let placed = free_blocks_sorted(
            region.base,
            region.last,
            self.scratch.as_slice(),
            false,
            |low, high| {
                let start = low.checked_add(align - 1)? / align * align;
                let end = start.checked_add(size - 1)?;
                (end <= high).then_some(start)
            },
        );
        let Some(offset) = placed else {
            return Err(status::NO_MEMORY);
        };
        let page = if size.is_multiple_of(PAGE_2M) && align >= PAGE_2M {
            PAGE_2M
        } else {
            FRAME
        };
        Ok(Video {
            offset,
            size,
            page,
            pte_kind,
        })
    }
    /// Allocates a video-memory extent in O(N log N) using `self.scratch`. Frames held by an object, pinned by an
    /// export slot, pinned by a UVM external mapping or owned by a UVM VRAM chunk are never handed out
    /// ([`Self::collect_video_extents`]), nor frames the copy engine is still to zero (the pending items of
    /// [`ScrubList`]: stock never allocates a frame with `ATTRIB_SCRUBBING`, regmap.c:1256-1278).
    pub fn video_alloc(
        &mut self,
        gpu: u32,
        block: &mut [u8],
        region: &VideoRegion,
    ) -> Result<Video, NvStatus> {
        self.video_alloc_need(gpu, block, region, &mut None)
    }
    /// [`Self::video_alloc`], also giving the allocator's request (`video_sorted_need`) for the wait on NO_MEMORY.
    pub fn video_alloc_need(
        &mut self,
        gpu: u32,
        block: &mut [u8],
        region: &VideoRegion,
        need: &mut Option<(u64, u64)>,
    ) -> Result<Video, NvStatus> {
        self.collect_video_busy_extents(gpu)?;
        video_sorted_need(block, region, self.scratch.as_slice(), need)
    }
    /// Allocates a virtual-memory extent in O(N log N) using `self.scratch`.
    pub fn virtual_alloc(
        &mut self,
        client: u32,
        space: u32,
        block: &mut [u8],
        heap: &Heap,
    ) -> Result<Option<Extent>, NvStatus> {
        self.virtual_alloc_reserved(client, space, block, heap, None)
    }

    /// Like [`Self::virtual_alloc`], optionally excluding an extra `reserved` range (such as GSP-RM's
    /// split-VAS server-managed window `[0x1_0000_0000, 0x1_1fff_ffff]`) from dynamic VA placement.
    pub fn virtual_alloc_reserved(
        &mut self,
        client: u32,
        space: u32,
        block: &mut [u8],
        heap: &Heap,
        reserved: Option<Extent>,
    ) -> Result<Option<Extent>, NvStatus> {
        self.scratch.clear();
        if let Some(ext) = reserved
            && !self.scratch.try_push(ext)
        {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        for object in self.objects.iter().flatten() {
            if let Backing::Virtual {
                space: owner,
                range: Some(ext),
            } = object.backing
                && object.client == client
                && owner == space
                && !self.scratch.try_push(ext)
            {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        for dm in self.dma_mappings.iter().flatten() {
            if dm.client == client && dm.space == space && dm.size != 0 {
                let ext = Extent {
                    base: dm.base,
                    last: dm.base.saturating_add(dm.size - 1),
                };
                if !self.scratch.try_push(ext) {
                    return Err(status::INSUFFICIENT_RESOURCES);
                }
            }
        }
        sort_extents_by_base(self.scratch.as_mut_slice());
        virtual_memory_sorted(block, heap, self.scratch.as_slice())
    }

    /// Allocates a non-overlapping GPU VA range inside `[DMA_VA_START, DMA_VA_END]` for a dynamic
    /// `NV_ESC_RM_MAP_MEMORY_DMA` (`0x57`) call (e.g. `NV01_MEMORY_VIRTUAL` `0x70`) and records it
    /// in [`Self::dma_mappings`].
    #[inline(never)]
    pub fn alloc_dma_va(
        &mut self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        size: u64,
    ) -> Option<u64> {
        let alloc_size = size.max(PAGE_4K).div_ceil(PAGE_4K).checked_mul(PAGE_4K)?;
        let align = if alloc_size >= PAGE_2M {
            PAGE_2M
        } else {
            PAGE_64K
        };
        self.scratch.clear();
        for object in self.objects.iter().flatten() {
            if let Backing::Virtual {
                space: owner,
                range: Some(ext),
            } = object.backing
                && object.client == client
                && owner == space
                && !self.scratch.try_push(ext)
            {
                return None;
            }
        }
        for dm in self.dma_mappings.iter().flatten() {
            if dm.client == client && dm.space == space && dm.size != 0 {
                let ext = Extent {
                    base: dm.base,
                    last: dm.base.saturating_add(dm.size - 1),
                };
                if !self.scratch.try_push(ext) {
                    return None;
                }
            }
        }
        sort_extents_by_base(self.scratch.as_mut_slice());
        let base = first_fit_sorted(
            DMA_VA_START,
            DMA_VA_END,
            alloc_size,
            align,
            self.scratch.as_slice(),
        )?;
        self.dma_mappings.insert(DmaMapping {
            client,
            space,
            dma,
            memory,
            base,
            size: alloc_size,
        })?;
        Some(base)
    }

    /// Records a fixed or virtual-range-backed `NV_ESC_RM_MAP_MEMORY_DMA` (`0x57`) mapping so
    /// subsequent dynamic mappings skip it and `0x58` unmap knows its exact length.
    pub fn record_dma_va(
        &mut self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        base: u64,
        size: u64,
    ) -> bool {
        let mapped_size = size.max(PAGE_4K).div_ceil(PAGE_4K).saturating_mul(PAGE_4K);
        self.dma_mappings
            .insert(DmaMapping {
                client,
                space,
                dma,
                memory,
                base,
                size: mapped_size,
            })
            .is_some()
    }

    /// Removes the `DmaMapping` matching `(client, dma, memory, base)` (aligned to 4 KiB) on
    /// `NV_ESC_RM_UNMAP_MEMORY_DMA` (`0x58`), recording its size in [`Self::last_unmap_dma_size`].
    pub fn take_dma_va(
        &mut self,
        client: u32,
        dma: u32,
        memory: u32,
        base: u64,
    ) -> Option<DmaMapping> {
        let aligned = base & !0xfff;
        let removed = self
            .dma_mappings
            .iter_mut()
            .find(|slot| {
                slot.is_some_and(|dm| {
                    dm.client == client
                        && dm.dma == dma
                        && (memory == 0 || dm.memory == memory)
                        && dm.base == aligned
                })
            })
            .and_then(Option::take);
        self.last_unmap_dma_size = removed.map_or(0, |dm| dm.size);
        removed
    }

    /// Drops DMA mapping records referencing `handle` (either as `hDma` or `hMemory`) when it is freed.
    pub fn drop_dma_mappings_for_object(&mut self, client: u32, handle: u32) {
        for slot in self.dma_mappings.iter_mut() {
            if slot
                .is_some_and(|dm| dm.client == client && (dm.dma == handle || dm.memory == handle))
            {
                *slot = None;
            }
        }
    }

    /// Drops all DMA mapping records owned by `client` when the client is destroyed.
    pub fn drop_dma_mappings_for_client(&mut self, client: u32) {
        for slot in self.dma_mappings.iter_mut() {
            if slot.is_some_and(|dm| dm.client == client) {
                *slot = None;
            }
        }
    }
    pub fn find(&self, client: u32, handle: u32) -> Option<Object> {
        self.objects
            .iter()
            .flatten()
            .find(|object| object.client == client && object.handle == handle)
            .copied()
    }
    pub fn find_mut(&mut self, client: u32, handle: u32) -> Option<&mut Object> {
        self.objects
            .iter_mut()
            .flatten()
            .find(|object| object.client == client && object.handle == handle)
    }
    pub fn insert(&mut self, object: Object) -> Result<(), NvStatus> {
        self.objects
            .insert(object)
            .ok_or(status::INSUFFICIENT_RESOURCES)?;
        Ok(())
    }
    pub fn has_room(&self) -> bool {
        self.objects.has_room()
    }
    /// Makes sure the object table has a free slot, growing it now if it has none, without filling it: the next
    /// [`Self::insert`] (the row of [`Self::keep_video`] among them) then needs no allocation. [`Self::has_room`]
    /// cannot promise that: the table has no cap, so it is always true, and an insert grows the table on demand, which
    /// can fail. Whether a slot is free.
    pub fn reserve_slot(&mut self) -> bool {
        self.objects.alloc_slot().is_some()
    }
    pub fn remove(&mut self, client: u32, handle: u32) -> Option<Object> {
        self.objects
            .iter_mut()
            .find(|slot| {
                slot.is_some_and(|object| object.client == client && object.handle == handle)
            })
            .and_then(Option::take)
    }
    /// Returns `true` if any remaining live memory handle, FD export slot, UVM external mapping
    /// ([`Self::uvm_pin`]), or UVM VRAM chunk ([`Self::uvm_chunks`]) still references the same OS
    /// system-page token, pinned user range or GPU VRAM region, preventing UAF when an original
    /// handle is freed before its `NV_ESC_RM_DUP_OBJECT` / FD-imported alias or before UVM unmaps
    /// it.
    pub fn has_backing_ref(&self, gpu: u32, backing: Backing) -> bool {
        self.objects
            .iter()
            .flatten()
            .any(|obj| backing_shares_resource(obj.gpu, obj.backing, gpu, backing))
            || self
                .export_pins
                .iter()
                .flatten()
                .any(|&(g, b)| backing_shares_resource(g, b, gpu, backing))
            || self
                .uvm_pins
                .iter()
                .flatten()
                .any(|(obj, _)| backing_shares_resource(obj.gpu, obj.backing, gpu, backing))
            || self
                .uvm_chunks
                .iter()
                .flatten()
                .any(|chunk| backing_shares_resource(chunk.gpu, chunk.backing, gpu, backing))
    }
    /// Forgets the ranges of the address space `space` that no object holds (a space
    /// that is being destroyed).
    pub fn drop_orphans(&mut self, client: u32, space: u32) {
        for slot in self.objects.iter_mut() {
            if slot.is_some_and(|object| {
                object.client == client
                    && object.handle == 0
                    && matches!(object.backing, Backing::Virtual { space: owner, .. } if owner == space)
            }) {
                *slot = None;
            }
        }
        for slot in self.dma_mappings.iter_mut() {
            if slot.is_some_and(|dm| dm.client == client && dm.space == space) {
                *slot = None;
            }
        }
    }
    /// Gives back what `object` held, once it is gone from the table (or, for an export slot's copy, once its pin is
    /// gone), unless something still references the same backing: another object (a dup or an import) or an export
    /// pin ([`Self::has_backing_ref`]). Every release site goes through here. Video memory needs nothing from the
    /// OS: its frames return to the allocator with the last row or pin that covers them. While the provider says a
    /// GPU TLB may still reach them ([`OsMemory::video_reuse_blocked`]) they are kept for good instead, as a row no
    /// client owns (client 0, handle 0, duped, as `gsp_route::keep_channel_video` keeps a channel's memory); when the
    /// table has no room for that row, as an export pin (the callers just freed a row or a pin). Returns whether the
    /// backing was kept (still referenced, or quarantined) rather than released.
    pub fn release_backing(&mut self, object: &Object, os: &mut dyn OsMemory) -> bool {
        self.release_backing_with_quarantine(object, os, true)
    }

    fn release_backing_with_quarantine(
        &mut self,
        object: &Object,
        os: &mut dyn OsMemory,
        keep_in_objects: bool,
    ) -> bool {
        if self.has_backing_ref(object.gpu, object.backing) {
            return true;
        }
        if matches!(object.backing, Backing::Video { .. }) && os.video_reuse_blocked(object.gpu) {
            return if keep_in_objects {
                self.keep_video(object)
            } else {
                true
            };
        }
        release(object, os);
        if let Backing::Video {
            offset,
            bytes,
            pte_kind,
            ..
        } = object.backing
        {
            self.scrub_free(object.gpu, offset, bytes, pte_kind, os);
        }
        false
    }
    /// `pmaFreePages` with scrub-on-free (phys_mem_allocator.c:1385-1541) for video memory its last reference gave back
    /// ([`Self::release_backing`]), while the list is armed for the GPU and the frames lie in its region (scrub plan
    /// S12(c); never rows of another heap, such as video memory GSP-RM allocated for a forwarded `0x40`):
    /// - scrubber Valid: the progress is reaped first (`_pmaCheckScrubbedPages`, :1426-1437), then the extent is
    ///   submitted without waiting and becomes a pending item (`scrubSubmitPages`, mem_scrub.c:404-517). Every grant is
    ///   contiguous, and stock frees a contiguous allocation as one page of its whole size (`pmaFreePages(pageArray, 1,
    ///   allocSize)`, video_mem.c:394-398), so `_scrubCombinePages` (mem_scrub.c:1096-1132) makes one item of the whole
    ///   extent (`ce_utils::scrub_runs` with that page), whose memset `ceutilsMemset` splits into copy-engine blocks of
    ///   one payload (ce_utils.c:717-770). A full list first waits for its oldest item (`_scrubCheckAndSubmit` /
    ///   `_scrubWaitAndSave`, mem_scrub.c:720-777, 859-906). A failed submit or wait invalidates the scrubber
    ///   (phys_mem_allocator.c:1536-1538) and the extent becomes dirty, unless the copy engine may still write it: then
    ///   it stays pending for good ([`SCRUB_ID_NEVER`], S9 review);
    /// - scrubber Invalid: the free is allowed unscrubbed (phys_mem_allocator.c:1438-1443), the extent becomes dirty and
    ///   the grant that next takes it zeroes it;
    /// - scrubber Off while the list is armed (it went away): the whole region is dirty again.
    ///
    /// Unarmed lists (every GPU while `r620_scrub_ce` is 0 or 1, GV100 and the others) change nothing.
    fn scrub_free(
        &mut self,
        gpu: u32,
        offset: u64,
        bytes: u64,
        pte_kind: u8,
        os: &mut dyn OsMemory,
    ) {
        let Some(region) = self.scrub.armed(gpu) else {
            return;
        };
        let Some(last) = bytes.checked_sub(1).and_then(|n| offset.checked_add(n)) else {
            return;
        };
        let freed = Extent { base: offset, last };
        if freed.base < region.base || freed.last > region.last {
            return;
        }
        match os.vidmem_scrubber(gpu) {
            ScrubberState::Valid => {}
            ScrubberState::Invalid => {
                self.scrub.dirty_add(freed);
                return;
            }
            ScrubberState::Off => {
                self.scrub.dirty_all();
                return;
            }
        }
        self.scrub_reap(gpu, os);
        let Some(runs) = crate::gpu::ce_utils::scrub_runs(offset, bytes, bytes) else {
            self.scrub.dirty_add(freed);
            return;
        };
        for (base, size) in runs {
            let run = Extent {
                base,
                last: base + (size - 1),
            };
            if self.scrub.full() {
                if let Some(Ok(done)) = self
                    .scrub
                    .oldest()
                    .map(|oldest| os.vidmem_scrub_wait(gpu, oldest))
                {
                    self.scrub.retire(done);
                }
                if self.scrub.full() {
                    os.vidmem_scrub_invalidate(gpu);
                    self.scrub.dirty_add(run);
                    continue;
                }
            }
            if os.vidmem_scrubber(gpu) != ScrubberState::Valid {
                // an earlier run of this free failed
                self.scrub.dirty_add(run);
                continue;
            }
            match os.vidmem_scrub_submit(gpu, base, size, pte_kind) {
                Ok(id) => {
                    // room was made above
                    let pushed = self.scrub.push(base, size, id);
                    debug_assert!(pushed, "a submitted item always has a slot");
                    // once submitted to the pending ring, the extent will be zeroed before
                    // retirement (covers chunks granted with `zero=false` over dirty frames)
                    self.scrub.dirty_take(run);
                }
                Err(failure) => {
                    os.vidmem_scrub_invalidate(gpu);
                    if failure.may_write {
                        self.scrub.push(base, size, SCRUB_ID_NEVER);
                    } else {
                        self.scrub.dirty_add(run);
                    }
                }
            }
        }
    }
    /// Arms the scrub-on-free list for `gpu`'s client region ([`ScrubList::arm`]); false when it cannot be.
    pub fn scrub_arm(&mut self, gpu: u32, region: &VideoRegion) -> bool {
        self.scrub.arm(
            gpu,
            Extent {
                base: region.base,
                last: region.last,
            },
        )
    }
    /// `_pmaCheckScrubbedPages` (phys_mem_allocator.c:806-810, 1426-1437): the pending items the scrubber has completed
    /// leave the list. Returns how many did.
    pub fn scrub_reap(&mut self, gpu: u32, os: &mut dyn OsMemory) -> usize {
        if self.scrub.armed(gpu).is_none() || self.scrub.pending() == 0 {
            return 0;
        }
        let done = os.vidmem_scrub_progress(gpu);
        self.scrub.retire(done)
    }
    /// `pmaAllocatePages` ran out of memory with scrub-on-free (phys_mem_allocator.c:1057-1112): with the scrubber
    /// Valid, waits for the pending items an allocation of `pages` pages of `page` bytes needs
    /// (`scrubCheckAndWaitForSize`, mem_scrub.c:593-660, one `GPU_TIMEOUT_DEFAULT`) and retires what completed. Whether
    /// the allocation is retried (once, as stock's `tryAlloc`): only when items were pending, since nothing else can
    /// have changed. A wait that fails is not fatal here, as in stock (the provider's own state records a timeout).
    pub fn scrub_wait_for(
        &mut self,
        gpu: u32,
        pages: u64,
        page: u64,
        os: &mut dyn OsMemory,
    ) -> bool {
        if self.scrub.armed(gpu).is_none() || self.scrub.pending() == 0 {
            return false;
        }
        if os.vidmem_scrubber(gpu) == ScrubberState::Valid
            && let Some(target) = self
                .scrub
                .target_for(pages, page)
                .filter(|&id| id != SCRUB_ID_NEVER)
            && let Ok(done) = os.vidmem_scrub_wait(gpu, target)
        {
            self.scrub.retire(done);
        }
        self.scrub_reap(gpu, os);
        true
    }
    /// The session of `gpu` ended (`scrubberDestruct`, mem_scrub.c:247-320): its list forgets everything
    /// ([`ScrubList::reset`]).
    pub fn scrub_session_end(&mut self, gpu: u32) {
        self.scrub.reset(gpu);
    }
    /// Zeroes what of a client grant may hold someone else's data (scrub plan S12(f) 4). While the list is armed for
    /// `gpu`: each piece of the grant the dirty set holds ([`zero_grant`] of the piece: a synchronous copy-engine memset
    /// while the scrubber is Valid, else the CPU path), then the grant leaves the set; frames the copy engine scrubbed on
    /// free are not zeroed again, as stock hands out the frames its scrubber finished (PMA_ALLOCATE_RESULT_IS_ZERO,
    /// phys_mem_allocator.c:686-693). Unarmed: the whole grant ([`zero_grant`], S11). A piece that is refused refuses the
    /// grant (the set unchanged); a piece the copy engine may still write keeps the whole grant ([`GrantZero::Kept`]),
    /// the rest of its dirty part zeroed by the CPU path first, so the kept frames hold nothing of a previous owner.
    pub fn zero_grant_dirty(
        &mut self,
        os: &mut dyn OsMemory,
        gpu: u32,
        grant: &Video,
    ) -> GrantZero {
        let whole = grant
            .size
            .checked_sub(1)
            .and_then(|n| grant.offset.checked_add(n))
            .map(|last| Extent {
                base: grant.offset,
                last,
            });
        let (Some(_), Some(whole)) = (self.scrub.armed(gpu), whole) else {
            return zero_grant(os, gpu, grant);
        };
        let mut from = 0;
        while let Some((next, piece)) = self.scrub.dirty_piece(whole, from) {
            from = next;
            let size = piece.last - piece.base + 1;
            let part = Video {
                offset: piece.base,
                size,
                page: scrub_page(size, grant.page),
                pte_kind: grant.pte_kind,
            };
            match zero_grant(os, gpu, &part) {
                GrantZero::Zeroed => {}
                GrantZero::Refused(refused) => return GrantZero::Refused(refused),
                GrantZero::Kept(refused) => {
                    while let Some((next, rest)) = self.scrub.dirty_piece(whole, from) {
                        from = next;
                        let _ = os.zero_video(
                            gpu,
                            rest.base,
                            rest.last - rest.base + 1,
                            grant.pte_kind,
                        );
                    }
                    return GrantZero::Kept(refused);
                }
            }
        }
        self.scrub.dirty_take(whole);
        GrantZero::Zeroed
    }
    /// What the R620 teardown sweep leaves alone (`gpu::gsp_client::sweep_run`), sorted by base, possibly overlapping,
    /// after retiring the items `completed` covers ([`SweepSkip`]). Unarmed: the video extents rows and pins still hold
    /// ([`Self::video_extents`], Stage 1's sweep). Armed (scrub plan S12(i)): those, and every frame of the armed region
    /// neither dirty nor pending, which the copy engine scrubbed on free; what is left to sweep is the dirty set, the
    /// pending items (frames whose scrub was not seen to complete) and everything outside the armed region (S13(a): only
    /// frames the list followed count as scrubbed, so a frame outside it is never skipped unless a row holds it). When
    /// the armed list cannot be built (its scratch cannot grow), the live rows and pins alone, Stage 1's list, which
    /// sweeps more, never less. The extents are valid until the next call that uses `self.scratch`. `Err`: not even
    /// the live rows could be listed (the sweep cannot run).
    pub fn sweep_skip(
        &mut self,
        gpu: u32,
        completed: u64,
    ) -> Result<(SweepSkip, &[Extent]), NvStatus> {
        self.collect_video_extents(gpu)?;
        let Some(region) = self.scrub.armed(gpu) else {
            return Ok((SweepSkip::Live, self.scratch.as_slice()));
        };
        self.scrub.retire(completed);
        // `collect_video_extents` sorted the live extents; everything below writes from `live` on only
        let live = self.scratch.len();
        match self.scrubbed_on_free(region, live) {
            Some(w) => {
                sort_extents_by_base(&mut self.scratch.as_mut_slice()[..w]);
                Ok((SweepSkip::ScrubbedOnFree, &self.scratch.as_slice()[..w]))
            }
            None => Ok((SweepSkip::LiveFallback, &self.scratch.as_slice()[..live])),
        }
    }
    /// [`Self::sweep_skip`]'s armed part: the gaps of (dirty | pending) inside `region`, written to `self.scratch` from
    /// `live` on (the live extents before it stay as they are). Returns the end of what was written; `None` when the
    /// scratch could not grow.
    fn scrubbed_on_free(&mut self, region: Extent, live: usize) -> Option<usize> {
        for &dirty in self.scrub.dirty() {
            if !self.scratch.try_push(dirty) {
                return None;
            }
        }
        for i in 0..self.scrub.pending() {
            if let Some(item) = self.scrub.item(i)
                && !self.scratch.try_push(item.extent())
            {
                return None;
            }
        }
        let n = self.scratch.len();
        sort_extents_by_base(&mut self.scratch.as_mut_slice()[live..]);
        // the gaps of (dirty | pending) clipped to the region, written over it from `live` on: one gap at most per
        // extent read, so the write index never passes the read index
        let mut w = live;
        let mut cursor = region.base;
        let mut open = true;
        for i in live..n {
            let e = self.scratch[i];
            if e.last < region.base || e.base > region.last {
                continue;
            }
            let (base, last) = (e.base.max(region.base), e.last.min(region.last));
            if base > cursor {
                self.scratch[w] = Extent {
                    base: cursor,
                    last: base - 1,
                };
                w += 1;
            }
            if last == region.last {
                open = false;
                break;
            }
            // `last` < region.last here, so this cannot overflow, and the cursor stays inside the region
            cursor = cursor.max(last + 1);
        }
        if open {
            let gap = Extent {
                base: cursor,
                last: region.last,
            };
            if w < n {
                self.scratch[w] = gap;
            } else if !self.scratch.try_push(gap) {
                return None;
            }
            w += 1;
        }
        Some(w)
    }
    /// Keeps the video memory of `object` allocated for good: a row no client owns (client 0, handle 0, duped, as
    /// `gsp_route::keep_channel_video` keeps a channel's memory), or, when the table has no room for that row, an
    /// export pin. `video_alloc` never hands its frames out again and the statistics count them. Whether it is kept.
    pub fn keep_video(&mut self, object: &Object) -> bool {
        let kept = Object {
            client: 0,
            handle: 0,
            p2p: 0,
            duped: true,
            ..*object
        };
        self.insert(kept).is_ok() || self.pin_export(object.gpu, object.backing)
    }
    /// Forgets the video memory range at `offset` that no object holds any more (the frames a channel kept for its
    /// USERD after their object was freed). With the scrub-on-free list armed for `gpu` (scrub plan S12(d)) the frames
    /// it removes become dirty: zeroed by the grant that next takes them, never scrubbed by the copy engine here, since a
    /// row no client owns may back the USERD of a channel GSP-RM did not free (`gsp_route::keep_channel_video`).
    /// Unarmed (Stage 1): they are simply free; the R620 path zeroes every grant.
    pub fn drop_video_orphan(&mut self, gpu: u32, offset: u64) {
        let region = self.scrub.armed(gpu);
        for slot in self.objects.iter_mut() {
            let Some(object) = *slot else {
                continue;
            };
            let Backing::Video {
                offset: base,
                bytes,
                ..
            } = object.backing
            else {
                continue;
            };
            if object.gpu != gpu || object.handle != 0 || base != offset {
                continue;
            }
            *slot = None;
            if let (Some(region), Some(last)) = (
                region,
                bytes.checked_sub(1).and_then(|n| base.checked_add(n)),
            ) && base >= region.base
                && last <= region.last
            {
                self.scrub.dirty_add(Extent { base, last });
            }
        }
    }
    /// Total distinct bytes of video memory currently allocated on `gpu` in O(N log N)
    /// using `self.scratch` (merging duplicate/overlapping physical ranges so duped or
    /// IPC-aliased handles are counted once). Frames only an export slot or a UVM external
    /// mapping pins count as allocated, as stock's dup into the export client
    /// (rmobjexportimport.c:499-540) and UVM's dup of the memory it maps
    /// (uvm_map_external.c:896-922) keep them.
    pub fn video_allocated_bytes(&mut self, gpu: u32) -> Result<u64, NvStatus> {
        self.collect_video_extents(gpu)?;
        let mut total = 0u64;
        let mut current: Option<Extent> = None;
        for &ext in self.scratch.as_slice() {
            match &mut current {
                Some(cur) if ext.base <= cur.last => {
                    if ext.last > cur.last {
                        cur.last = ext.last;
                    }
                }
                Some(cur) => {
                    total =
                        total.saturating_add(cur.last.saturating_sub(cur.base).saturating_add(1));
                    *cur = ext;
                }
                None => current = Some(ext),
            }
        }
        if let Some(cur) = current {
            total = total.saturating_add(cur.last.saturating_sub(cur.base).saturating_add(1));
        }
        Ok(total)
    }
    /// Returns `(allocated_bytes, largest_free_bytes)` within `region` on `gpu` in
    /// O(N log N) using `self.scratch`, merging duplicate/overlapping physical ranges
    /// so duped or IPC-aliased handles are counted once, and counting frames only an
    /// export slot or a UVM external mapping pins as allocated ([`Self::video_allocated_bytes`]).
    pub fn video_heap_stats(&mut self, gpu: u32, region: Extent) -> Result<(u64, u64), NvStatus> {
        if region.base > region.last {
            return Ok((0, 0));
        }
        self.collect_video_extents(gpu)?;
        let mut cursor = region.base;
        let mut used = 0u64;
        let mut largest_free = 0u64;
        let mut exhausted = false;
        for &ext in self.scratch.as_slice() {
            if ext.last < cursor {
                continue;
            }
            if ext.base > region.last {
                break;
            }
            if ext.base > cursor {
                let gap = ext.base - cursor;
                if gap > largest_free {
                    largest_free = gap;
                }
                cursor = ext.base;
            }
            let end = ext.last.min(region.last);
            used = used.saturating_add(end.saturating_sub(cursor).saturating_add(1));
            if end == region.last {
                exhausted = true;
                break;
            }
            cursor = end + 1;
        }
        if !exhausted && cursor <= region.last {
            let gap = region.last.saturating_sub(cursor).saturating_add(1);
            if gap > largest_free {
                largest_free = gap;
            }
        }
        Ok((used, largest_free))
    }
    /// The `index`-th range the allocator of `gpu` has handed out.
    pub fn video_extent(&self, gpu: u32, index: usize) -> Option<Extent> {
        self.objects
            .iter()
            .flatten()
            .filter_map(|object| match object.backing {
                Backing::Video { offset, bytes, .. } if object.gpu == gpu => Some(Extent {
                    base: offset,
                    last: offset + (bytes - 1),
                }),
                _ => None,
            })
            .nth(index)
    }
    /// The `index`-th reservation in the address space `space` of `client`.
    pub fn virtual_extent(&self, client: u32, space: u32, index: usize) -> Option<Extent> {
        self.objects
            .iter()
            .flatten()
            .filter_map(|object| match object.backing {
                Backing::Virtual {
                    space: owner,
                    range,
                } if object.client == client && owner == space => range,
                _ => None,
            })
            .nth(index)
    }
    /// A virtual memory object that lives in the address space `space`: the one with the
    /// highest handle (the original destroys them in that order when the space goes;
    /// observed with generated handles).
    pub fn in_space(&self, client: u32, space: u32) -> Option<u32> {
        self.objects
            .iter()
            .flatten()
            .filter(|object| {
                object.client == client
                    && object.handle != 0
                    && matches!(object.backing, Backing::Virtual { space: owner, .. } if owner == space)
            })
            .map(|object| object.handle)
            .max()
    }
    pub fn add_mapping(&mut self, mapping: Mapping) -> Result<(), NvStatus> {
        self.mappings
            .insert(mapping)
            .ok_or(status::INSUFFICIENT_RESOURCES)?;
        Ok(())
    }
    pub fn mapping_room(&self) -> bool {
        self.mappings.has_room()
    }
    /// Removes the first mapping of the object at this address.
    pub fn take_mapping(&mut self, client: u32, memory: u32, address: u64) -> Option<Mapping> {
        self.mappings
            .iter_mut()
            .find(|slot| {
                slot.is_some_and(|mapping| {
                    mapping.client == client
                        && mapping.memory == memory
                        && mapping.address == address
                })
            })
            .and_then(Option::take)
    }
    pub fn mapping_mut(&mut self, client: u32, memory: u32, address: u64) -> Option<&mut Mapping> {
        self.mappings.iter_mut().flatten().find(|mapping| {
            mapping.client == client && mapping.memory == memory && mapping.address == address
        })
    }
    /// Removes the mappings of an object that is going away, handing each to `ended`.
    pub fn drop_mappings(&mut self, client: u32, memory: u32, mut ended: impl FnMut(&Mapping)) {
        for slot in self.mappings.iter_mut() {
            if let Some(mapping) = slot
                && mapping.client == client
                && mapping.memory == memory
            {
                ended(mapping);
                *slot = None;
            }
        }
    }
}

/// Releases what an object holds, in the order the original calls the operating system.
pub fn release(object: &Object, os: &mut dyn OsMemory) {
    match object.backing {
        Backing::Video { .. } | Backing::Virtual { .. } | Backing::Register { .. } => {}
        Backing::System {
            pages,
            contiguous,
            cache,
            gpu_cacheable,
            kernel_mapped,
        } => {
            if kernel_mapped {
                os.kernel_unmap(object.gpu, pages);
            }
            if gpu_cacheable {
                os.flush_gpu_cache(object.gpu);
            }
            os.free_pages(object.gpu, pages, object.size / PAGE_4K, contiguous, cache);
        }
        Backing::UserPages {
            lock,
            pages,
            writable,
        } => {
            os.unregister_user_pages(object.gpu, pages, object.size / PAGE_4K);
            os.unlock_user_pages(lock, object.size / PAGE_4K, writable);
        }
    }
}

/// What `NV_ESC_RM_MAP_MEMORY` checks of its flags (NVOS33) for a caller below kernel
/// privilege, and the flags it returns before the mapping kind is added. The dispatcher
/// has already forced the caching type to the default (6). Rules were observed one flag
/// bit at a time; combinations of refused bits are not established.
pub fn map_flags(flags: u32) -> Result<u32, NvStatus> {
    let flags = flags & 0xfc7f_ffff | 0x300_0000;
    // PERSISTENT (4), the kernel memory space (14) and OS_DESCRIPTOR (22) are not for
    // user callers; access 3 does not exist.
    if flags & 3 == 3 || flags & (0x10 | 0x4000 | 0x40_0000) != 0 {
        return Err(status::INVALID_FLAGS);
    }
    // SKIP_SIZE_CHECK (8).
    if flags & 0x100 != 0 {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    Ok(flags)
}

/// The flags of a request the dispatcher has normalized, as a failing request returns them.
pub fn map_flags_sent(flags: u32) -> u32 {
    flags & 0xfc7f_ffff | 0x300_0000
}

/// Offset and length of a mapping against the object: an offset at or past the end is
/// INVALID_BASE, an empty range or one past the end INVALID_LIMIT.
pub fn map_range(size: u64, offset: u64, length: u64) -> Result<(), NvStatus> {
    if offset >= size {
        return Err(status::INVALID_BASE);
    }
    if length == 0 || length > size - offset {
        return Err(status::INVALID_LIMIT);
    }
    Ok(())
}

/// `NV_PROTECT_*` of the user mapping from the access field of the flags.
pub fn map_protection(flags: u32) -> u32 {
    match flags & 3 {
        1 => 1,
        2 => 2,
        _ => 3,
    }
}

/// The mapping kind field (16:15) of a system memory mapping: REFLECTED alone is refused;
/// the result is DIRECT.
pub fn map_direct(flags: u32) -> Result<u32, NvStatus> {
    if flags >> 15 & 3 == 2 {
        return Err(status::NOT_SUPPORTED);
    }
    Ok(flags & !(3 << 15) | 1 << 15)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn none(_: usize) -> Option<Extent> {
        None
    }

    #[test]
    fn user_pages_backing_refs_share_the_lock_token() {
        let shared = Backing::UserPages {
            lock: 0x1234,
            pages: 0x5678,
            writable: true,
        };
        let object = |handle| Object {
            client: 1,
            handle,
            gpu: 2,
            size: PAGE_4K,
            backing: shared,
            p2p: 0,
            duped: false,
        };
        let mut table: Table = Table::new();
        table.insert(object(10)).unwrap();
        table.insert(object(11)).unwrap();

        let removed = table.remove(1, 10).unwrap();
        assert!(table.has_backing_ref(removed.gpu, removed.backing));
        assert!(!table.has_backing_ref(
            removed.gpu,
            Backing::UserPages {
                lock: 0x9abc,
                pages: 0x5678,
                writable: true,
            }
        ));
        assert!(!table.has_backing_ref(
            removed.gpu,
            Backing::System {
                pages: 0x1234,
                contiguous: false,
                cache: 0,
                gpu_cacheable: false,
                kernel_mapped: false,
            }
        ));
    }

    #[test]
    fn workload_video_request() {
        // The first video memory request of the captured CUDA run.
        let mut block = [0u8; PARAMS];
        put(&mut block, 0, 0xc1d0_0001);
        put(&mut block, 8, 0x1_c101);
        put(&mut block, 24, 0x1800_0000);
        put_quad(&mut block, 64, 0x28_0000);
        put_quad(&mut block, 72, 0x20_0000);
        let region = VideoRegion {
            base: 0,
            last: 0x7_eef5_ffff,
        };
        let held = |index: usize| {
            (index == 0).then_some(Extent {
                base: 0,
                last: 0x3f_ffff,
            })
        };
        let granted = video(&mut block, &region, &held).unwrap();
        assert_eq!(
            (granted.offset, granted.size, granted.page),
            (0x40_0000, 0x40_0000, PAGE_2M)
        );
        let reply = Params::read(&block);
        assert_eq!((reply.attr, reply.attr2), (0x1180_0000, 0x10_0005));
        assert_eq!(
            (reply.size, reply.alignment, reply.offset, reply.limit),
            (0x40_0000, 0x20_0000, 0x40_0000, 0x3f_ffff)
        );
    }

    #[test]
    fn first_fit_skips_holes_that_are_too_small() {
        let used = [
            Extent {
                base: 0x20_0000,
                last: 0x20_ffff,
            },
            Extent {
                base: 0,
                last: 0xffff,
            },
        ];
        let list = |index: usize| used.get(index).copied();
        assert_eq!(
            first_fit(0, 0xff_ffff, 0x1_0000, 0x1_0000, &list),
            Some(0x1_0000)
        );
        assert_eq!(
            first_fit(0, 0xff_ffff, 0x20_0000, 0x20_0000, &list),
            Some(0x40_0000)
        );
        assert_eq!(first_fit(0, 0xff_ffff, 0x100_0000, 0x1_0000, &list), None);
        assert_eq!(
            first_fit(0, 0xff_ffff, 0x100_0000, 0x1_0000, &none),
            Some(0)
        );
    }

    #[test]
    fn heap_grows_down_from_the_top() {
        let heap = Extent {
            base: 0x500_0000,
            last: (1 << 49) - 1,
        };
        let range = Extent {
            base: GIB4,
            last: (1 << 49) - 1,
        };
        assert_eq!(
            heap_fit(heap, range, 0x100_0000, 0x20_0000, true, &none),
            Some(0x1_ffff_ff00_0000)
        );
        assert_eq!(
            heap_fit(heap, range, 0x100_0000, 0x20_0000, false, &none),
            Some(GIB4)
        );
    }

    #[test]
    fn os_descriptor_flags() {
        assert!(os_descriptor(0x4000_1010, 0x7f00_0020_0000, 0x1f_ffff).is_ok());
        assert_eq!(
            os_descriptor(0x1010, 0x7f00_0020_0000, 0x1f_ffff),
            Err(status::INVALID_FLAGS)
        );
        assert_eq!(
            os_descriptor(0x4000_1010, 0x7f00_0020_0001, 0x1f_ffff),
            Err(status::NOT_SUPPORTED)
        );
        assert_eq!(
            os_descriptor(0x4000_1010, 0x7f00_0020_0000, u64::MAX),
            Err(status::INVALID_LIMIT)
        );
    }

    #[test]
    fn video_allocated_bytes_and_heap_stats_dedup_aliases_and_find_largest_gap() {
        let region = Extent {
            base: 0x1000_0000,
            last: 0x3fff_ffff,
        };
        let mut table: Table = Table::new();
        assert_eq!(table.video_heap_stats(7, region), Ok((0, 0x3000_0000)));

        let mid = Backing::Video {
            offset: 0x2000_0000,
            bytes: 0x1000_0000,
            page: PAGE_4K,
            pte_kind: 0,
        };
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 7,
                size: 0x1000_0000,
                backing: mid,
                p2p: 0,
                duped: false,
            })
            .unwrap();
        table
            .insert(Object {
                client: 2,
                handle: 2,
                gpu: 7,
                size: 0x1000_0000,
                backing: mid,
                p2p: 0,
                duped: true,
            })
            .unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0x1000_0000));
        assert_eq!(
            table.video_heap_stats(7, region),
            Ok((0x1000_0000, 0x1000_0000))
        );
        table
            .insert(Object {
                client: 1,
                handle: 3,
                gpu: 7,
                size: 0x0400_0000,
                backing: Backing::Video {
                    offset: 0x1000_0000,
                    bytes: 0x0400_0000,
                    page: PAGE_4K,
                    pte_kind: 0,
                },
                p2p: 0,
                duped: false,
            })
            .unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0x1400_0000));
        assert_eq!(
            table.video_heap_stats(7, region),
            Ok((0x1400_0000, 0x1000_0000))
        );
    }

    #[test]
    fn dynamic_dma_va_never_overlaps_large_surfaces_or_virtual_ranges() {
        let mut table: Table = Table::new();
        let client = 0xc1d0_0008;
        let dma = 0x8000_0003;
        // Pre-existing 0x50a0 virtual range inside the dynamic window.
        table
            .insert(Object {
                client,
                handle: 0x8000_0012,
                gpu: 1,
                size: 0x10_0000,
                backing: Backing::Virtual {
                    space: 0,
                    range: Some(Extent {
                        base: DMA_VA_START + 0x20_0000,
                        last: DMA_VA_START + 0x2f_ffff,
                    }),
                },
                p2p: 0,
                duped: false,
            })
            .unwrap();
        // Mirrors NVENC's consecutive >1 MiB frame/bitstream surfaces interleaved with 4 KiB notifiers.
        let requests = [
            (0x8000_000e, 0x15_e000u64),
            (0x8000_000f, 0x1000),
            (0x8000_0034, 0x15_e000),
            (0x8000_0035, 0x15_e000),
            (0x8000_0038, 0x3000),
            (0x8000_009a, 0x18_0000),
            (0x8000_009b, 0x1_0000),
        ];
        let mut ranges = [(0u64, 0u64); 8];
        ranges[0] = (DMA_VA_START + 0x20_0000, DMA_VA_START + 0x2f_ffff);
        for (idx, (h, sz)) in requests.into_iter().enumerate() {
            let va = table
                .alloc_dma_va(client, 0, dma, h, sz)
                .expect("dynamic DMA VA must allocate");
            let end = va + sz.div_ceil(PAGE_4K) * PAGE_4K - 1;
            assert!(va >= DMA_VA_START && end <= DMA_VA_END);
            for &(a, b) in &ranges[..=idx] {
                assert!(
                    end < a || va > b,
                    "overlap between [{va:#x}, {end:#x}] and [{a:#x}, {b:#x}]"
                );
            }
            ranges[idx + 1] = (va, end);
        }
        // Unmap the first >1 MiB buffer and confirm `last_unmap_dma_size` and VA reuse.
        let first_va = ranges[1].0;
        let removed = table
            .take_dma_va(client, dma, 0x8000_000e, first_va)
            .expect("take_dma_va removes live mapping");
        assert_eq!(removed.size, 0x15_e000);
        assert_eq!(table.last_unmap_dma_size, 0x15_e000);
        let reused = table
            .alloc_dma_va(client, 0, dma, 0x8000_00aa, 0x15_e000)
            .expect("freed range is reusable");
        assert_eq!(reused, first_va);
        table.drop_dma_mappings_for_client(client);
        assert_eq!(table.dma_mappings.iter().flatten().count(), 0);
    }
}
