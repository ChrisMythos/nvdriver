//! The CPU-RM side of a GPU run by GSP-RM (Turing and later), as far as it is pure computation:
//! what NVIDIA's kernel side encodes itself for TLB invalidates, PTE kinds, page directories,
//! the split VA space and its own video memory. The kernel-side layer that uses it is
//! `kernel/ga10x_mem.rs` / `kernel/ga10x_objects.rs` (GSP-RM 580 on GA10x, and the R620 Ada
//! session through `kernel/gsp_client.rs`).
//!
//! Every value is derived from NVIDIA's open-gpu-kernel-modules 620.73.04; file:line citations
//! are to that tree.
use nv_rs_abi::NvStatus;

// ---- PTE kinds ----

/// `NV_MMU_PTE_KIND_PITCH` (turing/tu102/dev_mmu.h:98). AD102 and GA10x use the Turing kind
/// set: their memory manager is `memmgrChooseKind_TU102` (g_mem_mgr_nvoc.c:938-946).
pub const PTE_KIND_PITCH: u8 = 0x00;
/// `NV_MMU_PTE_KIND_GENERIC_MEMORY` (tu102/dev_mmu.h:99).
pub const PTE_KIND_GENERIC_MEMORY: u8 = 0x06;
/// `NV_MMU_PTE_KIND_INVALID` (tu102/dev_mmu.h:97).
pub const PTE_KIND_INVALID: u8 = 0x07;
/// `NV_MMU_PTE_KIND_SMSKED_MESSAGE` (tu102/dev_mmu.h:112).
pub const PTE_KIND_SMSKED_MESSAGE: u8 = 0x0f;
/// The Volta kinds this driver's UVM page tables are built with (`uvm/mmu_v2.rs`):
/// `GENERIC_16BX2` and `SMSKED_MESSAGE`. Neither is a supported kind on Turing and later.
pub const VOLTA_PTE_KIND_GENERIC_16BX2: u8 = 0xfe;
pub const VOLTA_PTE_KIND_SMSKED_MESSAGE: u8 = 0xca;

/// A leaf PTE for a Turing+ GPU: the Volta kinds mapped to their Turing equivalents
/// (`GENERIC_16BX2` -> `GENERIC_MEMORY`, `SMSKED_MESSAGE` 0xca -> 0x0f, as stock UVM's Turing
/// PTE maker writes them, uvm_turing_mmu.c:243-326). Invalid PTEs and other kinds stay.
pub const fn turing_pte_kind(pte: u64) -> u64 {
    if pte & 1 == 0 {
        return pte;
    }
    let kind = match (pte >> 56) as u8 {
        VOLTA_PTE_KIND_GENERIC_16BX2 => PTE_KIND_GENERIC_MEMORY,
        VOLTA_PTE_KIND_SMSKED_MESSAGE => PTE_KIND_SMSKED_MESSAGE,
        other => other,
    };
    (pte & !(0xff << 56)) | ((kind as u64) << 56)
}

/// The kind `memmgrChooseKind_TU102` (mem_mgr_tu102.c:190-292) picks for a video-memory
/// allocation without compression, as this driver makes every one (COMPR comes back NONE):
/// `GENERIC_MEMORY` for the colour types (IMAGE, TEXTURE, VIDEO, CURSOR, DMA, PRIMARY, UNUSED,
/// SHADER_PROGRAM, OWNER_RM, NOTIFIER, RESERVED, PMA, SYNCPOINT; nvos.h:892-909), whatever
/// the format (PITCH and BLOCK_LINEAR alike). `None` for DEPTH and STENCIL (`memmgrChooseKindZ`
/// on the depth format, not modelled) and for the types the switch omits (FONT, INSTANCE,
/// ZCULL: stock leaves them INVALID).
pub const fn turing_alloc_kind(alloc_type: u32) -> Option<u8> {
    match alloc_type {
        0 | 2 | 3 | 5 | 6 | 8 | 10..=15 | 17 => Some(PTE_KIND_GENERIC_MEMORY),
        _ => None,
    }
}

// ---- TLB invalidate ----

/// `NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET` 0xB80000 (tu102/dev_vm.h:28), where a physical
/// function reaches the `dev_vm` registers (`gpuGetVirtRegPhysOffset_TU102`,
/// kern_gpu_tu102.c:99-106), plus `NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_PDB` 0x30A0,
/// `_UPPER_PDB` 0x30A4 and `_INVALIDATE` 0x30B0 (dev_vm.h:120-131).
pub const VF_MMU_INVALIDATE_PDB: u32 = 0xb8_30a0;
pub const VF_MMU_INVALIDATE_UPPER_PDB: u32 = 0xb8_30a4;
pub const VF_MMU_INVALIDATE: u32 = 0xb8_30b0;
/// `_INVALIDATE_TRIGGER` (31:31): set by the write, clear once the invalidate completed
/// (`kgmmuCheckPendingInvalidates_TU102`, kern_gmmu_tu102.c:52-83).
pub const VF_MMU_INVALIDATE_TRIGGER: u32 = 1 << 31;
const VF_MMU_INVALIDATE_ALL_VA: u32 = 1 << 0;
const VF_MMU_INVALIDATE_ALL_PDB: u32 = 1 << 1;
/// `_INVALIDATE_SYS_MEMBAR` (6:6) `_TRUE` and `_INVALIDATE_ACK` (8:7) `_GLOBALLY` (1)
/// (tu102/dev_vm.h:148-154).
pub const VF_MMU_INVALIDATE_SYS_MEMBAR: u32 = 1 << 6;
pub const VF_MMU_INVALIDATE_ACK_GLOBALLY: u32 = 1 << 7;

/// `VAS_PTE_UPDATE_TYPE`: what a page-table change did to the translations an invalidate
/// follows. `Upgrade`: only added or widened some (a map). `Downgrade`: removed or narrowed
/// some (an unmap, a protection cut, a new root); the GPU may hold accesses in flight through
/// the old translations, which the invalidate must flush.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PteUpdate {
    Upgrade,
    Downgrade,
}

/// The address spaces one invalidate covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidateScope {
    /// Every page directory (`pRootPageDir == NULL`).
    AllPdbs,
    /// The space whose root is at `address`, in video memory or system memory.
    Pdb { address: u64, sysmem: bool },
}

/// The register writes of one TLB invalidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VfInvalidate {
    /// `_INVALIDATE_PDB` and `_INVALIDATE_UPPER_PDB`, written first for a single space.
    pub pdb: Option<(u32, u32)>,
    /// `_INVALIDATE`: written after the previous invalidate completed; the hardware clears
    /// `TRIGGER` when this one did.
    pub invalidate: u32,
}

/// `kgmmuInvalidateTlb_GM107` (kern_gmmu_gm107.c:189-237): TRIGGER, ALL_VA (no range
/// invalidate) and ALL_PDB or one PDB, committed by `kgmmuCommitTlbInvalidate_TU102` and
/// `kgmmuSetPdbToInvalidate_TU102` (kern_gmmu_tu102.c:95-152): PDB ADDR (31:4) = address >> 12,
/// APERTURE (1:1) 0 video / 1 system, UPPER_PDB ADDR (19:0) = the address bits above those.
/// A `Downgrade` of a space that is not BAR2 also gets the membar WAR (kern_gmmu_gm107.c:
/// 231-236), on AD102 and GA10x `kgmmuSetTlbInvalidateMembarWarParameters_TU102`
/// (g_kern_gmmu_nvoc.c:513-521, kern_gmmu_tu102.c:173-185): SYS_MEMBAR and ACK GLOBALLY, so the
/// invalidate completes only once every TLB dropped the translations and the accesses made
/// through them reached memory. An `Upgrade` sets neither, as the hardware-proven GA10x
/// invalidate (`Ga10xMem::tlb_invalidate`) always does.
pub const fn vf_tlb_invalidate(scope: InvalidateScope, update: PteUpdate) -> VfInvalidate {
    let base = VF_MMU_INVALIDATE_TRIGGER
        | VF_MMU_INVALIDATE_ALL_VA
        | match update {
            PteUpdate::Upgrade => 0,
            PteUpdate::Downgrade => VF_MMU_INVALIDATE_SYS_MEMBAR | VF_MMU_INVALIDATE_ACK_GLOBALLY,
        };
    match scope {
        InvalidateScope::AllPdbs => VfInvalidate {
            pdb: None,
            invalidate: base | VF_MMU_INVALIDATE_ALL_PDB,
        },
        InvalidateScope::Pdb { address, sysmem } => {
            let page = address >> 12;
            let low = ((page as u32) & 0x0fff_ffff) << 4 | (sysmem as u32) << 1;
            let high = ((page >> 28) as u32) & 0xf_ffff;
            VfInvalidate {
                pdb: Some((low, high)),
                invalidate: base,
            }
        }
    }
}

// ---- page directories and the split VA space ----

/// `NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY` (ctrl0080dma.h:809). On a GSP client CPU-RM sends
/// it as a plain RM control (`NV_RM_RPC_CONTROL`, dma.c:422-431), which for a firmware client is
/// the physical RM API, i.e. a generic `GSP_RM_CONTROL` (rpc.h:218-235). The dedicated
/// `SET_PAGE_DIRECTORY` RPC is the non-firmware vGPU path (`rpcDmaControl_wrapper`,
/// rpc.c:5310-5314). Parameters: `gsp_rpc::set_page_directory_params_620`.
pub const SET_PAGE_DIRECTORY_CMD: u32 = 0x0080_1813;
/// `NV0080_CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY` (ctrl0080dma.h:859), sent the same way
/// (dma.c:500-510).
pub const UNSET_PAGE_DIRECTORY_CMD: u32 = 0x0080_1814;
pub const UNSET_PAGE_DIRECTORY_PARAMS: usize = 8;

/// `NV0080_CTRL_DMA_UNSET_PAGE_DIRECTORY_PARAMS` as `nvGpuOpsUnsetPageDirectory` fills it
/// (nv_gpu_ops.c:9268-9271): hVASpace, subDeviceId = instance + 1 (always unicast).
pub const fn unset_page_directory_params(va_space: u32) -> [u8; UNSET_PAGE_DIRECTORY_PARAMS] {
    let h = va_space.to_le_bytes();
    [h[0], h[1], h[2], h[3], 1, 0, 0, 0]
}

/// `NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES` (ctrl90f1.h:268) and the size of its
/// parameters (ctrl90f1.h:272-332: hSubDevice, subDeviceId, pageSize, virtAddrLo, virtAddrHi,
/// numLevelsToCopy, then `GMMU_FMT_MAX_LEVELS` = 6 levels of { physAddress, size, aperture,
/// pageShift } at 0x28, 24 bytes each).
pub const COPY_SERVER_RESERVED_PDES_CMD: u32 = 0x90f1_0106;
pub const COPY_SERVER_RESERVED_PDES_PARAMS: usize = 0xb8;
const COPY_SERVER_RESERVED_PDES_LEVELS: usize = 6;
/// `SPLIT_VAS_SERVER_RM_MANAGED_VA_START` / `_SIZE` (g_gpu_vaspace_nvoc.h:90-91): the VA range
/// GSP-RM manages in every split VA space.
pub const SPLIT_VAS_SERVER_RM_MANAGED_VA_START: u64 = 0x1_0000_0000;
pub const SPLIT_VAS_SERVER_RM_MANAGED_VA_SIZE: u64 = 0x2000_0000;
/// `NVBIT64(GMMU_PD0_VADDR_BIT_LO)` (gpu_vaspace.c:63): the coverage of one PD0 entry.
pub const SPLIT_VAS_PAGE_SIZE: u64 = 1 << 21;
/// `GMMU_APERTURE_VIDEO` (gmmu_fmt.h:295-305: INVALID 0, VIDEO 1, PEER 2, SYS_NONCOH 3,
/// SYS_COH 4).
pub const GMMU_APERTURE_VIDEO: u32 = 1;

/// One page-directory level CPU-RM hands GSP-RM for the server range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServerPdeLevel {
    pub address: u64,
    pub size: u64,
    pub aperture: u32,
    /// The level's `virtAddrBitLo`.
    pub page_shift: u8,
}

/// `NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS` as `_gvaspacePopulatePDEentries`
/// fills it (gpu_vaspace.c:4508-4546): hSubDevice 0, subDeviceId 0 (the GPU's subdevice
/// instance), pageSize = PD0 coverage, [virtAddrLo, virtAddrLo + server size - 1], then the
/// levels from the root down. `out` is zeroed first.
pub fn encode_copy_server_reserved_pdes(
    out: &mut [u8],
    va_lo: u64,
    levels: &[ServerPdeLevel],
) -> Result<(), NvStatus> {
    let out = out
        .get_mut(..COPY_SERVER_RESERVED_PDES_PARAMS)
        .ok_or(NvStatus::INVALID_ARGUMENT)?;
    if levels.len() > COPY_SERVER_RESERVED_PDES_LEVELS {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let va_hi = va_lo
        .checked_add(SPLIT_VAS_SERVER_RM_MANAGED_VA_SIZE - 1)
        .ok_or(NvStatus::INVALID_ARGUMENT)?;
    for byte in out.iter_mut() {
        *byte = core::hint::black_box(0);
    }
    let mut put = |offset: usize, bytes: &[u8]| {
        for (dst, &src) in out[offset..offset + bytes.len()].iter_mut().zip(bytes) {
            *dst = src;
        }
    };
    put(0x08, &SPLIT_VAS_PAGE_SIZE.to_le_bytes());
    put(0x10, &va_lo.to_le_bytes());
    put(0x18, &va_hi.to_le_bytes());
    put(0x20, &(levels.len() as u32).to_le_bytes());
    for (index, level) in levels.iter().enumerate() {
        let at = 0x28 + 24 * index;
        put(at, &level.address.to_le_bytes());
        put(at + 8, &level.size.to_le_bytes());
        put(at + 16, &level.aperture.to_le_bytes());
        put(at + 20, &[level.page_shift]);
    }
    Ok(())
}

// ---- MMU v2 directory entries ----

/// What an MMU version 2 directory entry points to: `NV_MMU_VER2_PDE_APERTURE` (2:1: 0 invalid,
/// 1 video, 2 coherent and 3 non-coherent system memory) and the 4 KiB-aligned address from
/// `_ADDRESS_SYS` (53:8) (pascal/gp100/dev_mmu.h:113-119). `None` for an invalid entry or a PTE
/// (bit 0 set: a big page in a dual PD0 entry).
pub const fn mmu_v2_pde_target(entry: u64) -> Option<(u32, u64)> {
    let aperture = ((entry >> 1) & 3) as u32;
    if entry & 1 != 0 || aperture == 0 {
        return None;
    }
    Some((aperture, ((entry >> 8) & ((1 << 46) - 1)) << 12))
}

// ---- 4 KiB mappings in a kernel-managed MMU v2 tree ----
//
// The levels a 4 KiB page at `va` goes through: PD3 entry (va >> 47) & 3 -> PD2, PD2 entry (va >> 38) & 0x1ff ->
// PD1, PD1 entry (va >> 29) & 0x1ff -> PD0, PD0 entry (va >> 21) & 0xff (its small-page half) -> PT, PT entry
// (va >> 12) & 0x1ff -> the PTE (`Ga10xMem::map4k_range`).

/// Entries of one MMU v2 4 KiB page table (`NV_MMU_VER2_PTE__SIZE` 8 bytes each, 4 KiB).
pub const MMU_V2_PT_ENTRIES: u64 = 512;

/// How many directory levels below the root a 4 KiB walk to `va` shares with the walk to `prev`: 0 none (another
/// PD3 entry), 1 the PD2, 2 the PD1 too, 3 the PD0 too, 4 the page table too. A range mapping redoes only the levels
/// below the shared ones, as stock's walker maps the entries of one level instance per call
/// (mmu_walk_map.c:163-169).
pub const fn mmu_v2_walk_shared(prev: u64, va: u64) -> u32 {
    if prev >> 47 != va >> 47 {
        0
    } else if prev >> 38 != va >> 38 {
        1
    } else if prev >> 29 != va >> 29 {
        2
    } else if prev >> 21 != va >> 21 {
        3
    } else {
        4
    }
}

/// The 4 KiB PTEs of a run from `va` that its page table holds: up to the table's end, at most `pages`.
pub const fn mmu_v2_pte_run(va: u64, pages: u64) -> u64 {
    let room = MMU_V2_PT_ENTRIES - ((va >> 12) & (MMU_V2_PT_ENTRIES - 1));
    if pages < room {
        pages
    } else {
        room
    }
}

/// What a 4 KiB PTE of a kernel-managed space points to, as a `GMMU_APERTURE` (gmmu_fmt.h:293-341). Stock picks it
/// per map path, and the two paths differ for system memory:
/// - `dmaMapBuffer_GM107` (RM-internal mappings such as context buffers) uses the CPU cache attribute: ADDR_FBMEM is
///   VIDEO, cached system memory SYS_COH, any other system memory SYS_NONCOH (virt_mem_allocator_gm107.c:2686-2697).
/// - `dmaAllocMapping_GM107` (`pRmApi->Map`) uses the mapping's CPU cache snoop. That is the memdesc's
///   `cpuCacheSnoop`, or with `MEMDESC_CACHE_SNOOP_DEFER_TO_MAP` the map's OS46 `CACHE_SNOOP` flag
///   (virt_mem_allocator_gm107.c:428-438). On a platform that is not fully coherent, system memory is SYS_COH when the
///   mapping snoops and SYS_NONCOH when it does not (:1216-1228).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aperture {
    /// `GMMU_APERTURE_VIDEO`.
    Video,
    /// `GMMU_APERTURE_SYS_COH`: system memory the GPU reaches with CPU cache snoop. The golden context's cached FECS
    /// event buffer uses it. So does the scrubber's CeUtils channel buffer, PCI UNCACHED pages included, because stock
    /// maps that buffer with OS46 `CACHE_SNOOP_ENABLE` (mem_utils_gm107.c:452-455, 730; chipset.c:54-59).
    SysCoh,
    /// `GMMU_APERTURE_SYS_NONCOH`: system memory the GPU reaches without CPU cache snoop (PCIe no-snoop). No R620
    /// mapping uses it.
    SysNonCoh,
}

impl Aperture {
    /// `NV_MMU_VER2_PTE_APERTURE` (2:1) for it (`kgmmuFmtInitPteApertures_GM10X`, kern_gmmu_fmt_gm10x.c:50-67;
    /// pascal/gp100/dev_mmu.h:79-83): VIDEO_MEMORY 0, SYSTEM_COHERENT_MEMORY 2, SYSTEM_NON_COHERENT_MEMORY 3.
    pub const fn pte_field(self) -> u64 {
        match self {
            Self::Video => 0,
            Self::SysCoh => 2,
            Self::SysNonCoh => 3,
        }
    }

    /// `NV_MMU_VER2_PTE_VOL` (3:3): set for system memory. Stock's map path takes the GPU cache attribute of the
    /// memory (`dmaIsDefaultGpuUncached_GM107`, virt_mem_allocator_gm107.c:270-293, used at 1323-1324), and system
    /// memory allocated without `GPU_CACHEABLE` is GPU-uncached (mem.c:1080-1095); video memory is never volatile.
    pub const fn volatile(self) -> bool {
        !matches!(self, Self::Video)
    }
}

/// An MMU v2 4 KiB PTE (pascal/gp100/dev_mmu.h:120-140): `VALID`, `ADDRESS` 53:8 = `pa >> 12`, kind 0, `APERTURE`
/// ([`Aperture::pte_field`]) and `VOL` for system memory ([`Aperture::volatile`]).
pub const fn mmu_v2_pte_4k(pa: u64, aperture: Aperture) -> u64 {
    mmu_v2_pte_4k_kind(pa, aperture, 0)
}

/// An MMU v2 4 KiB PTE with `NV_MMU_VER2_PTE_KIND` (`63:56`) set (e.g., `0x06` for Turing+ block-linear
/// surfaces such as NVENC/NVDEC video buffers).
pub const fn mmu_v2_pte_4k_kind(pa: u64, aperture: Aperture, kind: u8) -> u64 {
    let vol = if aperture.volatile() { 1 << 3 } else { 0 };
    (pa >> 4) | 1 | (aperture.pte_field() << 1) | vol | ((kind as u64) << 56)
}

// ---- the kernel side's own video memory ----

/// The kernel side keeps 512 MiB at the top of the client heap for instance blocks, page
/// tables and context buffers (`ga10x_mem::INTERNAL_BYTES`).
pub const KERNEL_AREA_BYTES: u64 = 512 << 20;

/// The split of the CPU-side heap between clients and the kernel side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelArea {
    /// Clients get `[heap_base, client_last]`.
    pub client_last: u64,
    /// The kernel side gets `[floor, top)`.
    pub floor: u64,
    pub top: u64,
}

/// The split `Ga10xMem::init` makes: the top of the heap rounded down to 2 MiB, `bytes` below it
/// for the kernel side, the rest for clients. `None` for a heap smaller than twice the area.
pub const fn kernel_area(heap_base: u64, heap_limit: u64, bytes: u64) -> Option<KernelArea> {
    if heap_limit < heap_base {
        return None;
    }
    let Some(end) = heap_limit.checked_add(1) else {
        return None;
    };
    let heap = end - heap_base;
    let Some(minimum) = bytes.checked_mul(2) else {
        return None;
    };
    if heap < minimum {
        return None;
    }
    let top = end & !0x1f_ffff;
    let floor = top - bytes;
    Some(KernelArea {
        client_last: floor - 1,
        floor,
        top,
    })
}

/// The BAR1 window of the kernel side: video memory from 0 mapped 1:1 under GSP-RM's BAR1 root
/// with 2 MiB pages, one PD0 (256 entries) per 512 MiB, as far as BAR1 and the framebuffer both
/// reach. Whole PD0s only: `(bytes, pd0 tables)`, `None` when not even one fits.
pub const fn bar1_identity_extent(bar1_size: u64, fb_length: u64) -> Option<(u64, u64)> {
    const PD0_SPAN: u64 = 512 << 20;
    let fb = match fb_length.checked_add(PD0_SPAN - 1) {
        Some(end) => end & !(PD0_SPAN - 1),
        None => return None,
    };
    let bytes = (if bar1_size < fb { bar1_size } else { fb }) & !(PD0_SPAN - 1);
    // a PD1 has 512 entries: 256 GiB (more than any BAR1)
    if bytes == 0 || bytes > 512 * PD0_SPAN {
        return None;
    }
    Some((bytes, bytes / PD0_SPAN))
}

/// Whether the kernel side may zero `[offset, offset + bytes)` as client video memory through its
/// write-combined BAR1 mapping (the R620 VRAM scrub, Stage 1): a non-empty, 4-byte aligned range
/// inside the client heap `[heap_base, client_last]` and inside the BAR1 window `[0, bar1_mapped)`
/// (BAR1 offset = FB offset), without wrapping. It never reaches the kernel-side area
/// `[client_last + 1, top)` nor memory GSP-RM keeps above it.
pub const fn client_zero_ok(
    heap_base: u64,
    client_last: u64,
    bar1_mapped: u64,
    offset: u64,
    bytes: u64,
) -> bool {
    if bytes == 0 || (offset | bytes) & 3 != 0 || offset < heap_base {
        return false;
    }
    match offset.checked_add(bytes - 1) {
        Some(last) => last <= client_last && last < bar1_mapped,
        None => false,
    }
}

/// Whether the R620 VRAM scrubber may memset `[offset, offset + bytes)` as client video memory
/// through its copy engine (scrub plan S11): [`client_zero_ok`] without the BAR1 window, which the
/// copy engine's physical writes do not go through. The kernel-side area (the scrubber's own channel
/// memory among it) and GSP-RM's memory above it are never a target.
pub const fn client_heap_range_ok(
    heap_base: u64,
    client_last: u64,
    offset: u64,
    bytes: u64,
) -> bool {
    if bytes == 0 || (offset | bytes) & 3 != 0 || offset < heap_base {
        return false;
    }
    match offset.checked_add(bytes - 1) {
        Some(last) => last <= client_last,
        None => false,
    }
}

/// Whether a `0x40` allocation GSP-RM made for a client (the R620 forwarder's path, taken when the GPU has no client
/// heap of its own) stands: its frames become the client's only when they were zeroed first (`zeroed`) and then
/// recorded (`register`). `register` runs only after a successful zero, so a refused zero leaves no record behind and
/// the caller's undo (the free in GSP-RM) is complete. GSP-RM never scrubs itself, scrubbing is CPU-RM's
/// (mem_mgr_ga100.c:119-133). `false`: the caller undoes the allocation.
pub fn forwarded_video_stands(zeroed: bool, register: impl FnOnce() -> bool) -> bool {
    zeroed && register()
}

// ---- the R620 teardown sweep (VRAM scrub Stage 1) ----
//
// Stage 1 zeroes client video memory when it is granted, not when it is freed, so freed frames keep their last owner's
// data until the next grant. Stock leaves every freed frame scrubbed (PMA scrubs on free and reports
// PMA_ALLOCATE_RESULT_IS_ZERO for every frame, phys_mem_allocator.c:686-693; its unload waits for the pending scrubs,
// scrubberDestruct, mem_scrub.c:247-320) and does no boot scrub without ECC (mem_mgr.c:3638-3647), so a stock load
// after nvidia_rs would hand that data out. The kernel side records which granules of the client heap it ever zeroed
// for a grant and, when the session ends, zeroes those that no row or pin still holds. This is not a stock mechanism;
// it restores stock's end-of-session state.

/// Granule of the touched-frames bitmap: 2 MiB of the client heap per bit.
pub const TOUCHED_GRANULE: u64 = 0x20_0000;

/// The granules `[heap_base, client_last]` spans, counted from the one that holds `heap_base`; `None` for an empty heap.
const fn touched_granules(heap_base: u64, client_last: u64) -> Option<u64> {
    if client_last < heap_base {
        return None;
    }
    Some(client_last / TOUCHED_GRANULE - heap_base / TOUCHED_GRANULE + 1)
}

/// `u64` words of a touched bitmap over the client heap `[heap_base, client_last]` (bit `g` of word `g / 64` stands
/// for the `g`th 2 MiB granule from the one holding `heap_base`). `None` for an empty heap.
pub const fn touched_words(heap_base: u64, client_last: u64) -> Option<usize> {
    match touched_granules(heap_base, client_last) {
        Some(granules) => Some(granules.div_ceil(64) as usize),
        None => None,
    }
}

fn touched_bit(bits: &[u64], granule: u64) -> bool {
    usize::try_from(granule / 64)
        .ok()
        .and_then(|word| bits.get(word))
        .is_some_and(|word| word >> (granule % 64) & 1 != 0)
}

/// Marks every granule `[offset, offset + bytes)` overlaps inside the client heap (a grant the kernel side just
/// zeroed). False, marking nothing, when the range is empty, wraps, lies wholly outside the heap or reaches past
/// `bits`.
pub fn touched_mark(
    bits: &mut [u64],
    heap_base: u64,
    client_last: u64,
    offset: u64,
    bytes: u64,
) -> bool {
    if bytes == 0 || client_last < heap_base {
        return false;
    }
    let Some(last) = offset.checked_add(bytes - 1) else {
        return false;
    };
    let (first, last) = (offset.max(heap_base), last.min(client_last));
    if first > last {
        return false;
    }
    let g0 = heap_base / TOUCHED_GRANULE;
    let (from, to) = (first / TOUCHED_GRANULE - g0, last / TOUCHED_GRANULE - g0);
    if usize::try_from(to / 64).map_or(true, |word| word >= bits.len()) {
        return false;
    }
    for granule in from..=to {
        // in bounds: granule <= to
        if let Some(word) = bits.get_mut((granule / 64) as usize) {
            *word |= 1 << (granule % 64);
        }
    }
    true
}

/// Bytes of the client heap `[heap_base, client_last]` the marked granules cover.
pub fn touched_bytes(bits: &[u64], heap_base: u64, client_last: u64) -> u64 {
    let Some(granules) = touched_granules(heap_base, client_last) else {
        return 0;
    };
    let g0 = heap_base / TOUCHED_GRANULE;
    let mut total = 0u64;
    for granule in 0..granules {
        if touched_bit(bits, granule) {
            let first = ((g0 + granule) * TOUCHED_GRANULE).max(heap_base);
            let last = ((g0 + granule) * TOUCHED_GRANULE)
                .saturating_add(TOUCHED_GRANULE - 1)
                .min(client_last);
            total = total.saturating_add(last - first + 1);
        }
    }
    total
}

/// The next range the teardown sweep zeroes, at or above `from`: marked granules, clipped to the client heap
/// `[heap_base, client_last]`, minus every extent in `live` (the video memory rows and pins that still hold frames,
/// sorted by base, possibly overlapping, as `memory::Table::video_extents` gives them). `(first, last)`, inclusive;
/// the caller continues from `last + 1`. `None`: nothing left.
pub fn sweep_run(
    bits: &[u64],
    heap_base: u64,
    client_last: u64,
    live: &[crate::rmapi::memory::Extent],
    from: u64,
) -> Option<(u64, u64)> {
    let granules = touched_granules(heap_base, client_last)?;
    let g0 = heap_base / TOUCHED_GRANULE;
    let mut from = from.max(heap_base);
    while from <= client_last {
        // the first marked granule at or after `from`, and the marked granules right after it
        let mut granule = from / TOUCHED_GRANULE - g0;
        while granule < granules && !touched_bit(bits, granule) {
            granule += 1;
        }
        if granule >= granules {
            return None;
        }
        let mut end = granule;
        while end + 1 < granules && touched_bit(bits, end + 1) {
            end += 1;
        }
        let run_first = from.max((g0 + granule) * TOUCHED_GRANULE);
        let run_last = ((g0 + end) * TOUCHED_GRANULE)
            .saturating_add(TOUCHED_GRANULE - 1)
            .min(client_last);
        // past every live extent that covers the start (sorted by base: one pass)
        let mut first = run_first;
        let mut next = 0;
        while let Some(held) = live.get(next).filter(|held| held.base <= first) {
            if held.last >= first {
                first = held.last.checked_add(1)?;
            }
            next += 1;
        }
        if first > run_last {
            from = run_last.checked_add(1)?;
            continue;
        }
        // up to the next live extent
        let last = match live.get(next) {
            Some(held) if held.base <= run_last => held.base - 1,
            _ => run_last,
        };
        return Some((first, last));
    }
    None
}

/// The root level of an MMU version 2 tree: PD3, 4 entries of 8 bytes (VA bits 48:47).
pub const MMU_V2_PD3_BYTES: u64 = 32;

/// Whether GSP-RM's BAR1 root (`NVGMC_SC_BAR1_PDE_BASE`, kernel_gsp.c:9292) is what stock CPU-RM
/// takes it for, checked before anything reads or writes through it. `kbusPatchBar1Pdb_GSPCLIENT`
/// describes it as video memory holding the root level and makes it the BAR1 PDB
/// (`memdescDescribe(pMemDesc, ADDR_FBMEM, bar1PdeBase, rootSize)`, kern_bus.c:794-797), which the
/// instance block holds as address bits 31:12 (`NV_RAMIN_PAGE_DIR_BASE_LO`,
/// pascal/gp100/dev_ram.h:49): 4 KiB aligned, its PD3 inside the framebuffer. It is GSP-RM's
/// memory, so it does not overlap the heap CPU-RM manages (`[heap_base, heap_limit]`).
pub const fn bar1_root_usable(root: u64, fb_length: u64, heap_base: u64, heap_limit: u64) -> bool {
    if root & 0xfff != 0 {
        return false;
    }
    let Some(end) = root.checked_add(MMU_V2_PD3_BYTES) else {
        return false;
    };
    end <= fb_length && !(root <= heap_limit && end > heap_base)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turing_kinds_replace_the_volta_ones_only() {
        let pte = |kind: u64| 0x0000_0012_3450_0001u64 | kind << 56;
        assert_eq!(turing_pte_kind(pte(0xfe)), pte(0x06));
        assert_eq!(turing_pte_kind(pte(0xca)), pte(0x0f));
        assert_eq!(turing_pte_kind(pte(0x00)), pte(0x00));
        assert_eq!(turing_pte_kind(pte(0x06)), pte(0x06));
        // an invalid PTE is not touched
        assert_eq!(turing_pte_kind(pte(0xfe) & !1), pte(0xfe) & !1);
    }

    #[test]
    fn turing_alloc_kind_is_generic_memory_for_colour_surfaces() {
        for colour in [0, 2, 3, 5, 6, 8, 10, 11, 12, 13, 14, 15, 17] {
            assert_eq!(
                turing_alloc_kind(colour),
                Some(PTE_KIND_GENERIC_MEMORY),
                "type {colour}"
            );
        }
        for other in [1, 4, 7, 9, 16, 18, u32::MAX] {
            assert_eq!(turing_alloc_kind(other), None, "type {other}");
        }
    }

    #[test]
    fn vf_tlb_invalidate_values() {
        // every space: what Ga10xMem::tlb_invalidate(0) writes
        assert_eq!(
            vf_tlb_invalidate(InvalidateScope::AllPdbs, PteUpdate::Upgrade),
            VfInvalidate {
                pdb: None,
                invalidate: 0x8000_0003
            }
        );
        // one space in video memory: ADDR 31:4 = address >> 12, APERTURE 1:1 = 0, UPPER = bits 59:40
        assert_eq!(
            vf_tlb_invalidate(
                InvalidateScope::Pdb {
                    address: 0x1_2345_6000,
                    sysmem: false
                },
                PteUpdate::Upgrade
            ),
            VfInvalidate {
                pdb: Some((0x0123_4560, 0)),
                invalidate: 0x8000_0001
            }
        );
        assert_eq!(
            vf_tlb_invalidate(
                InvalidateScope::Pdb {
                    address: 0x7f_1234_5678_9000,
                    sysmem: true
                },
                PteUpdate::Upgrade
            ),
            VfInvalidate {
                pdb: Some((0x3456_7892, 0x7f12)),
                invalidate: 0x8000_0001
            }
        );
        // a downgrade adds SYS_MEMBAR (6:6) TRUE and ACK (8:7) GLOBALLY = 1 to the same fields
        assert_eq!(
            vf_tlb_invalidate(InvalidateScope::AllPdbs, PteUpdate::Downgrade),
            VfInvalidate {
                pdb: None,
                invalidate: 0x8000_00c3
            }
        );
        assert_eq!(
            vf_tlb_invalidate(
                InvalidateScope::Pdb {
                    address: 0x1_2345_6000,
                    sysmem: false
                },
                PteUpdate::Downgrade
            ),
            VfInvalidate {
                pdb: Some((0x0123_4560, 0)),
                invalidate: 0x8000_00c1
            }
        );
        assert_eq!(VF_MMU_INVALIDATE, 0xb8_0000 + 0x30b0);
        assert_eq!(VF_MMU_INVALIDATE_PDB, 0xb8_0000 + 0x30a0);
        assert_eq!(VF_MMU_INVALIDATE_UPPER_PDB, 0xb8_0000 + 0x30a4);
    }

    #[test]
    fn page_directory_controls() {
        assert_eq!(
            unset_page_directory_params(0xcafe_0011),
            [0x11, 0, 0xfe, 0xca, 1, 0, 0, 0]
        );
        // SET: 4 root entries (GMMU v2), coherent system memory + ALL_CHANNELS, subdevice 1,
        // PASID -1, as nvGpuOpsSetPageDirectory sends it for UVM
        let set =
            super::super::gsp_rpc::set_page_directory_params_620(0x1_0000_0000, 512, true, 0x55);
        assert_eq!(
            &set[..16],
            &[0, 0, 0, 0, 1, 0, 0, 0, 4, 0, 0, 0, 9, 0, 0, 0]
        );
        assert_eq!(
            &set[16..],
            &[0x55, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff]
        );
    }

    #[test]
    fn copy_server_reserved_pdes_layout() {
        // what Ga10xMem::vas_server_pdes sends: PD3 (0x20 bytes, shift 47), PD2/PD1/PD0 (one page
        // each, shifts 38/29/21), all in video memory, for [4 GiB, 4.5 GiB)
        let levels = [
            ServerPdeLevel {
                address: 0x10_0000,
                size: 0x20,
                aperture: GMMU_APERTURE_VIDEO,
                page_shift: 47,
            },
            ServerPdeLevel {
                address: 0x10_1000,
                size: 0x1000,
                aperture: GMMU_APERTURE_VIDEO,
                page_shift: 38,
            },
            ServerPdeLevel {
                address: 0x10_2000,
                size: 0x1000,
                aperture: GMMU_APERTURE_VIDEO,
                page_shift: 29,
            },
            ServerPdeLevel {
                address: 0x10_3000,
                size: 0x1000,
                aperture: GMMU_APERTURE_VIDEO,
                page_shift: 21,
            },
        ];
        let mut out = [0xaau8; COPY_SERVER_RESERVED_PDES_PARAMS + 1];
        encode_copy_server_reserved_pdes(&mut out, SPLIT_VAS_SERVER_RM_MANAGED_VA_START, &levels)
            .unwrap();
        let q = |o: usize| u64::from_le_bytes(out[o..o + 8].try_into().unwrap());
        let d = |o: usize| u32::from_le_bytes(out[o..o + 4].try_into().unwrap());
        assert_eq!((d(0), d(4)), (0, 0));
        assert_eq!(
            (q(0x08), q(0x10), q(0x18), d(0x20)),
            (0x20_0000, 0x1_0000_0000, 0x1_1fff_ffff, 4)
        );
        for (i, level) in levels.iter().enumerate() {
            let at = 0x28 + 24 * i;
            assert_eq!(
                (q(at), q(at + 8), d(at + 16)),
                (level.address, level.size, 1)
            );
            assert_eq!(&out[at + 20..at + 24], &[level.page_shift, 0, 0, 0]);
        }
        // levels 4 and 5 stay zero; the byte after the parameters is not touched
        assert!(out[0x28 + 24 * 4..COPY_SERVER_RESERVED_PDES_PARAMS]
            .iter()
            .all(|&b| b == 0));
        assert_eq!(out[COPY_SERVER_RESERVED_PDES_PARAMS], 0xaa);
        assert!(encode_copy_server_reserved_pdes(&mut out[..0xb7], 0, &levels).is_err());
        assert!(encode_copy_server_reserved_pdes(&mut out, u64::MAX, &levels).is_err());
    }

    #[test]
    fn mmu_v2_pde_targets() {
        // Ga10xMem::pde_vid: address >> 4 | aperture video << 1
        assert_eq!(
            mmu_v2_pde_target((0x5_ff80_0000 >> 4) | 2),
            Some((1, 0x5_ff80_0000))
        );
        assert_eq!(
            mmu_v2_pde_target((0x1234_5000 >> 4) | 4 | 8),
            Some((2, 0x1234_5000))
        );
        assert_eq!(mmu_v2_pde_target(0), None);
        // a 2 MiB PTE in a PD0 (Ga10xMem::pte_vid) is not a directory
        assert_eq!(mmu_v2_pde_target((0x20_0000 >> 4) | 1), None);
    }

    #[test]
    fn mmu_v2_walk_shares_the_levels_of_one_table() {
        // the R620 golden VA (PD1 index 9) and pages inside one 2 MiB page table
        let va = 0x1_2002_0000u64;
        assert_eq!(mmu_v2_walk_shared(va, va + 0x1000), 4);
        assert_eq!(mmu_v2_walk_shared(va, 0x1_201f_f000), 4);
        // the next page table (bit 21 changes), same PD0
        assert_eq!(mmu_v2_walk_shared(0x1_201f_f000, 0x1_2020_0000), 3);
        // the next PD0 (bit 29 changes), same PD1
        assert_eq!(mmu_v2_walk_shared(0x1_1fff_f000, 0x1_2000_0000), 2);
        // the next PD1 (bit 38 changes), same PD2
        assert_eq!(mmu_v2_walk_shared(0x3f_ffff_f000, 0x40_0000_0000), 1);
        // another PD3 entry (bit 47)
        assert_eq!(mmu_v2_walk_shared(0x7fff_ffff_f000, 0x8000_0000_0000), 0);
        // only the shifted bits count: a lower page in the same table shares it too
        assert_eq!(mmu_v2_walk_shared(0x1_2020_1000, 0x1_2020_0000), 4);
    }

    #[test]
    fn mmu_v2_pte_runs_end_at_the_page_table() {
        // a run from the first entry fills the table, or stops at the pages left
        assert_eq!(mmu_v2_pte_run(0x1_2000_0000, 10_000), 512);
        assert_eq!(mmu_v2_pte_run(0x1_2000_0000, 3), 3);
        // from GOLD_VA_BASE (entry 0x20) to the table's end
        assert_eq!(mmu_v2_pte_run(0x1_2002_0000, 10_000), 512 - 0x20);
        // the last entry of a table
        assert_eq!(mmu_v2_pte_run(0x1_201f_f000, 2), 1);
        assert_eq!(mmu_v2_pte_run(0x1_201f_f000, 0), 0);
        // index + count never passes 512
        for index in [0u64, 1, 0x20, 0x1ff] {
            for pages in [0u64, 1, 0x1e0, 0x1ff, 0x200, 0x201, u64::MAX] {
                let va = 0x1_2000_0000 + (index << 12);
                let n = mmu_v2_pte_run(va, pages);
                assert!(n <= pages && index + n <= MMU_V2_PT_ENTRIES);
                assert!(n == pages || index + n == MMU_V2_PT_ENTRIES);
            }
        }
        // a range that crosses page tables, PD0s and a PD1 is covered exactly, run by run
        for (start, pages) in [
            (0x1_2002_0000u64, 0x256u64),
            (0x1_1ff0_0000, 0x300),
            (0x3f_fff0_0000, 0x1000),
        ] {
            let (mut va, mut left, mut runs) = (start, pages, 0u32);
            while left > 0 {
                let n = mmu_v2_pte_run(va, left);
                assert!(n > 0);
                if runs > 0 {
                    // every run after the first starts a new page table
                    assert_eq!((va >> 12) & 0x1ff, 0);
                    assert!(mmu_v2_walk_shared(va - 0x1000, va) < 4);
                }
                va += n << 12;
                left -= n;
                runs += 1;
            }
            assert_eq!(va, start + (pages << 12));
        }
    }

    #[test]
    fn mmu_v2_4k_ptes_as_map4k_wrote_them() {
        // video memory: valid, aperture 0, address 53:8
        assert_eq!(
            mmu_v2_pte_4k(0x5_d040_1000, Aperture::Video),
            (0x5_d040_1000 >> 4) | 1
        );
        // coherent system memory: aperture 2 and VOL
        assert_eq!(
            mmu_v2_pte_4k(0x1_2345_6000, Aperture::SysCoh),
            (0x1_2345_6000 >> 4) | 1 | 4 | 8
        );
        // non-coherent system memory: aperture 3 and VOL
        assert_eq!(
            mmu_v2_pte_4k(0x1_2345_6000, Aperture::SysNonCoh),
            (0x1_2345_6000 >> 4) | 1 | 6 | 8
        );
    }

    #[test]
    fn mmu_v2_4k_ptes_keep_the_golden_encodings() {
        // the encoding before the aperture argument (`sys: bool`): the golden context's video-memory buffers
        // (false) and its FECS event buffer in cached system memory (true) map bit for bit as they did
        let before = |pa: u64, sys: bool| (pa >> 4) | 1 | if sys { (2 << 1) | (1 << 3) } else { 0 };
        for pa in [
            0u64,
            0x1000,
            0x5_d040_1000,
            0x5_f47f_f000,
            0x1_2345_6000,
            0xf_ffff_f000,
            (1 << 52) - 0x1000,
        ] {
            assert_eq!(mmu_v2_pte_4k(pa, Aperture::Video), before(pa, false));
            assert_eq!(mmu_v2_pte_4k(pa, Aperture::SysCoh), before(pa, true));
            // the non-coherent PTE differs from the coherent one only in APERTURE (2:1)
            assert_eq!(
                mmu_v2_pte_4k(pa, Aperture::SysNonCoh) ^ mmu_v2_pte_4k(pa, Aperture::SysCoh),
                1 << 1
            );
        }
        // the fields: APERTURE 2:1 and VOL 3:3 (pascal/gp100/dev_mmu.h:120-126)
        for (aperture, field, vol) in [
            (Aperture::Video, 0, 0),
            (Aperture::SysCoh, 2, 1),
            (Aperture::SysNonCoh, 3, 1),
        ] {
            let pte = mmu_v2_pte_4k(0, aperture);
            assert_eq!(pte & 1, 1);
            assert_eq!((pte >> 1) & 3, field);
            assert_eq!((pte >> 3) & 1, vol);
            // kind 0, no privilege, read-only or encryption bits
            assert_eq!(pte & !0xf, 0);
        }
    }

    #[test]
    fn kernel_area_matches_the_ga10x_split() {
        // an RTX 4090's static-info heap (0x200000..0x5f47fffff) and the 3090 rule
        let area = kernel_area(0x20_0000, 0x5_f47f_ffff, KERNEL_AREA_BYTES).unwrap();
        assert_eq!(area.top, 0x5_f480_0000);
        assert_eq!(area.floor, 0x5_f480_0000 - (512 << 20));
        assert_eq!(area.client_last, area.floor - 1);
        // a top that is not 2 MiB aligned is rounded down
        let area = kernel_area(0, 0x4000_0000 + 0x1234 - 1, KERNEL_AREA_BYTES).unwrap();
        assert_eq!(area.top, 0x4000_0000);
        // too small, empty, inverted, wrapping
        assert_eq!(kernel_area(0, (1 << 30) - 2, KERNEL_AREA_BYTES), None);
        assert_eq!(kernel_area(0, 0, KERNEL_AREA_BYTES), None);
        assert_eq!(kernel_area(5, 4, KERNEL_AREA_BYTES), None);
        assert_eq!(kernel_area(0, u64::MAX, KERNEL_AREA_BYTES), None);
    }

    #[test]
    fn forwarded_video_is_recorded_only_after_its_zero() {
        // zeroed: recorded, and the allocation stands only if the record was made
        let mut calls = 0;
        assert!(forwarded_video_stands(true, || {
            calls += 1;
            true
        }));
        assert!(!forwarded_video_stands(true, || {
            calls += 1;
            false
        }));
        assert_eq!(calls, 2);
        // not zeroed: never recorded, undone
        assert!(!forwarded_video_stands(false, || {
            calls += 1;
            true
        }));
        assert_eq!(calls, 2);
    }

    /// Every run `sweep_run` gives for the whole heap, in order.
    fn sweep_all(
        bits: &[u64],
        heap_base: u64,
        client_last: u64,
        live: &[crate::rmapi::memory::Extent],
    ) -> ([(u64, u64); 16], usize) {
        let mut runs = [(0u64, 0u64); 16];
        let mut count = 0;
        let mut from = heap_base;
        while let Some((first, last)) = sweep_run(bits, heap_base, client_last, live, from) {
            assert!(first >= from && first <= last && last <= client_last);
            runs[count] = (first, last);
            count += 1;
            match last.checked_add(1) {
                Some(next) => from = next,
                None => break,
            }
        }
        (runs, count)
    }

    const G: u64 = TOUCHED_GRANULE;

    fn held(base: u64, last: u64) -> crate::rmapi::memory::Extent {
        crate::rmapi::memory::Extent { base, last }
    }

    #[test]
    fn touched_bitmap_marks_the_granules_a_grant_overlaps() {
        // the RTX 4090's heap: from 2 MiB to the kernel-side area
        let area = kernel_area(0x20_0000, 0x5_f47f_ffff, KERNEL_AREA_BYTES).unwrap();
        let (base, last) = (0x20_0000, area.client_last);
        let words = touched_words(base, last).unwrap();
        assert_eq!(words, ((last / G - base / G + 1) as usize).div_ceil(64));
        assert!(words * 8 <= 2048, "about 12k granules: {words} words");
        assert_eq!(touched_words(5, 4), None);
        let mut bits = [0u64; 200];
        assert!(words <= bits.len());
        let bits = &mut bits[..words];
        assert_eq!(touched_bytes(bits, base, last), 0);
        // one page inside the first granule marks all of it; a grant across a granule edge marks both
        assert!(touched_mark(bits, base, last, base + 0x1000, 0x1000));
        assert_eq!(bits[0], 1);
        assert!(touched_mark(
            bits,
            base,
            last,
            base + 3 * G - 0x1000,
            0x2000
        ));
        assert_eq!(bits[0], 0b1101);
        assert_eq!(touched_bytes(bits, base, last), 3 * G);
        // the last granule of the heap, clipped to client_last
        assert!(touched_mark(bits, base, last, last + 1 - 0x1000, 0x1000));
        let top = last / G - base / G;
        assert!(bits[(top / 64) as usize] >> (top % 64) & 1 != 0);
        // nothing, wrapping, wholly outside the heap: no mark
        assert!(!touched_mark(bits, base, last, base, 0));
        assert!(!touched_mark(bits, base, last, u64::MAX, 2));
        assert!(!touched_mark(bits, base, last, 0, 0x1000));
        assert!(!touched_mark(bits, base, last, last + 1, 0x1000));
        // a bitmap too short for the range marks nothing
        let mut short = [0u64; 1];
        assert!(!touched_mark(&mut short, base, last, base + 64 * G, 0x1000));
        assert_eq!(short, [0]);
    }

    #[test]
    fn sweep_runs_cover_touched_granules_minus_live_extents() {
        let (base, last) = (0x20_0000u64, 0x20_0000 + 16 * G - 1);
        let mut bits = [0u64; 1];
        // nothing touched: nothing to sweep
        assert_eq!(sweep_all(&bits, base, last, &[]).1, 0);
        // granules 1-3 and 6
        for granule in [1u64, 2, 3, 6] {
            assert!(touched_mark(&mut bits, base, last, base + granule * G, G));
        }
        let (runs, count) = sweep_all(&bits, base, last, &[]);
        assert_eq!(
            &runs[..count],
            [
                (base + G, base + 4 * G - 1),
                (base + 6 * G, base + 7 * G - 1)
            ]
        );
        assert_eq!(touched_bytes(&bits, base, last), 4 * G);
        // live extents split a run, cover a run's start, overlap each other (aliases), and reach past the heap
        let live = [
            held(0, base + G + 0xfff),
            held(base + 2 * G, base + 2 * G + 0x1_ffff),
            held(base + 2 * G, base + 2 * G + 0xffff),
            held(base + 6 * G, u64::MAX),
        ];
        let (runs, count) = sweep_all(&bits, base, last, &live);
        assert_eq!(
            &runs[..count],
            [
                (base + G + 0x1000, base + 2 * G - 1),
                (base + 2 * G + 0x2_0000, base + 4 * G - 1)
            ]
        );
        // a start in the middle of a run
        assert_eq!(
            sweep_run(&bits, base, last, &[], base + 2 * G + 0x1000),
            Some((base + 2 * G + 0x1000, base + 4 * G - 1))
        );
        // a live extent that covers everything
        assert_eq!(sweep_all(&bits, base, last, &[held(0, u64::MAX)]).1, 0);
    }

    #[test]
    fn sweep_clips_to_a_heap_that_is_not_granule_aligned() {
        // heap from 2 MiB + 4 KiB to 4 KiB below the end of its fourth granule
        let (base, last) = (G + 0x1000, 4 * G - 0x1001);
        assert_eq!(touched_words(base, last), Some(1));
        let mut bits = [0u64; 1];
        assert!(touched_mark(&mut bits, base, last, base, 0x1000));
        assert!(touched_mark(
            &mut bits,
            base,
            last,
            last + 1 - 0x1000,
            0x1000
        ));
        assert_eq!(bits, [0b101]);
        let (runs, count) = sweep_all(&bits, base, last, &[]);
        assert_eq!(&runs[..count], [(base, 2 * G - 1), (3 * G, last)]);
        assert_eq!(
            touched_bytes(&bits, base, last),
            (G - 0x1000) + (G - 0x1000)
        );
        // a grant that starts below the heap marks only the heap's part
        let mut bits = [0u64; 1];
        assert!(touched_mark(&mut bits, base, last, 0, base + 1));
        assert_eq!(bits, [1]);
        // a heap at the very top of the address space
        let top = u64::MAX - G + 1;
        let mut bits = [0u64; 1];
        assert!(touched_mark(
            &mut bits,
            top,
            u64::MAX,
            u64::MAX - 0xfff,
            0x1000
        ));
        assert_eq!(sweep_all(&bits, top, u64::MAX, &[]).0[0], (top, u64::MAX));
        assert_eq!(touched_bytes(&bits, top, u64::MAX), G);
    }

    #[test]
    fn client_zero_stays_in_the_client_heap_and_the_bar1_window() {
        // the RTX 4090's numbers: heap from 2 MiB, kernel-side area from int_floor, BAR1 window 24 GiB
        let area = kernel_area(0x20_0000, 0x5_f47f_ffff, KERNEL_AREA_BYTES).unwrap();
        let (base, last, mapped) = (0x20_0000, area.client_last, 0x6_0000_0000);
        let ok = |offset, bytes| client_zero_ok(base, last, mapped, offset, bytes);
        // the first and the last byte of the heap
        assert!(ok(base, 0x1000));
        assert!(ok(last + 1 - 0x20_0000, 0x20_0000));
        assert!(ok(base, last + 1 - base));
        // nothing, misaligned, below the heap
        assert!(!ok(base, 0));
        assert!(!ok(base + 2, 0x1000));
        assert!(!ok(base, 0x1002));
        assert!(!ok(base - 0x1000, 0x2000));
        assert!(!ok(0, 4));
        // one byte (one word) into the kernel-side area
        assert_eq!(area.floor, last + 1);
        assert!(!ok(last + 1 - 0x1000, 0x1004));
        assert!(!ok(area.floor, 0x1000));
        // the BAR1 window ends first
        let small = |offset, bytes| client_zero_ok(base, last, 0x4000_0000, offset, bytes);
        assert!(small(0x3fff_f000, 0x1000));
        assert!(!small(0x3fff_f000, 0x1004));
        assert!(!small(0x4000_0000, 0x1000));
        // no window at all
        assert!(!client_zero_ok(base, last, 0, base, 0x1000));
        // wrapping
        assert!(!ok(u64::MAX - 3, 4));
        assert!(!ok(!3, 8));
        assert!(!client_zero_ok(0, u64::MAX, u64::MAX, 4, !3));
    }

    #[test]
    fn copy_engine_zero_stays_in_the_client_heap() {
        let area = kernel_area(0x20_0000, 0x5_f47f_ffff, KERNEL_AREA_BYTES).unwrap();
        let (base, last) = (0x20_0000, area.client_last);
        let ok = |offset, bytes| client_heap_range_ok(base, last, offset, bytes);
        assert!(ok(base, 0x1000));
        assert!(ok(base, last + 1 - base));
        assert!(ok(last + 1 - 0x20_0000, 0x20_0000));
        // beyond any BAR1 window, still inside the heap: the copy engine does not go through BAR1
        assert!(ok(0x4000_0000, 0x1000));
        assert!(!ok(base, 0));
        assert!(!ok(base + 2, 0x1000));
        assert!(!ok(base, 0x1002));
        assert!(!ok(base - 0x1000, 0x2000));
        // the kernel-side area (the scrubber's channel, its self-test page) is never a target
        assert!(!ok(area.floor, 0x1000));
        assert!(!ok(last + 1 - 0x1000, 0x1004));
        assert!(!ok(u64::MAX - 3, 4));
        assert!(
            client_heap_range_ok(0, u64::MAX, 4, !3),
            "ends on the last byte"
        );
        assert!(!client_heap_range_ok(0, u64::MAX, 8, !3), "wraps");
        // agrees with the BAR1 zero wherever the window covers the heap
        for (offset, bytes) in [
            (base, 0x1000),
            (base, last + 1 - base),
            (area.floor, 0x1000),
        ] {
            assert_eq!(
                ok(offset, bytes),
                client_zero_ok(base, last, u64::MAX, offset, bytes)
            );
        }
    }

    #[test]
    fn bar1_identity_extent_covers_whole_pd0s() {
        // RTX 4090: 32 GiB BAR1, 24564 MiB FB -> 24 GiB, 48 PD0s
        assert_eq!(
            bar1_identity_extent(32 << 30, 24564 << 20),
            Some((24 << 30, 48))
        );
        // BAR1 smaller than VRAM: as far as BAR1 reaches, in whole 512 MiB
        assert_eq!(
            bar1_identity_extent(768 << 20, 8 << 30),
            Some((512 << 20, 1))
        );
        // a 256 MiB BAR1 (a laptop without ReBAR) cannot hold one PD0
        assert_eq!(bar1_identity_extent(256 << 20, 8 << 30), None);
        assert_eq!(bar1_identity_extent(32 << 30, 0), None);
        assert_eq!(bar1_identity_extent(u64::MAX, u64::MAX), None);
    }

    #[test]
    fn bar1_root_must_be_gsp_video_memory() {
        // 24 GiB of FB; CPU-RM's heap [2 MiB, 23 GiB); GSP-RM's memory above it
        let (fb, base, limit) = (24u64 << 30, 2u64 << 20, (23u64 << 30) - 1);
        let usable = |root: u64| bar1_root_usable(root, fb, base, limit);
        assert!(usable(23 << 30));
        assert!(usable(fb - 0x1000));
        assert!(usable(0x1000));
        // not 4 KiB aligned
        assert!(!usable((23 << 30) + 0x20));
        // inside the CPU-RM heap: the first and the last page of it
        assert!(!usable(base));
        assert!(!usable(limit + 1 - 0x1000));
        // beyond the framebuffer, or its PD3 would end there
        assert!(!usable(fb));
        assert!(!usable(1 << 40));
        assert!(!bar1_root_usable(
            fb - 0x1000,
            fb - 0x1000 + 16,
            base,
            limit
        ));
        // without a heap only the root's own page matters
        assert!(bar1_root_usable(23 << 30, fb, 0, 0) && !bar1_root_usable(0, fb, 0, 0));
    }
}
