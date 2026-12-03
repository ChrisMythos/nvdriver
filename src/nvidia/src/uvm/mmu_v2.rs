//! Exact GV100 / Pascal-Volta 5-level MMU V2 page-table entry encoders and hardware walker,
//! matching 580.178.04 `nvidia-uvm/uvm_pascal_mmu.c` and `hwref/pascal/gp100/dev_mmu.h` bit-for-bit.
//!
//! Layout (`uvm_pascal_mmu.c` lines 24-31):
//! - Depth 0: PDE3 (VA bits 48:47, 4 entries x 8 B)
//! - Depth 1: PDE2 (VA bits 46:38, 512 entries x 8 B)
//! - Depth 2: PDE1 (VA bits 37:29, 512 entries x 8 B)
//! - Depth 3: PDE0 (VA bits 28:21, 256 dual entries x 16 B: low 8 B = BIG 64K, high 8 B = SMALL 4K)
//! - Depth 4: PTE_4K (VA bits 20:12, 512 entries x 8 B)

use super::va_space::Protection;

pub const PAGE_4K: u64 = 0x1000;
pub const PAGE_2M: u64 = 0x20_0000;

/// `NV_MMU_VER2_PDE_APERTURE_*` (bits 2:1) and `DUAL_PDE_APERTURE_SMALL_*` (bits 66:65).
pub const PDE_APERTURE_INVALID: u64 = 0 << 1;
pub const PDE_APERTURE_VIDEO_MEMORY: u64 = 1 << 1;
pub const PDE_APERTURE_SYSTEM_COHERENT_MEMORY: u64 = 2 << 1;
pub const PDE_VOL_TRUE: u64 = 1 << 3;

/// `NV_MMU_VER2_PTE_*` bitfields.
pub const PTE_VALID_TRUE: u64 = 1 << 0;
pub const PTE_APERTURE_VIDEO_MEMORY: u64 = 0 << 1;
pub const PTE_APERTURE_PEER_MEMORY: u64 = 1 << 1;
pub const PTE_APERTURE_SYSTEM_COHERENT_MEMORY: u64 = 2 << 1;
pub const PTE_VOL_TRUE: u64 = 1 << 3;
pub const PTE_PRIVILEGE_TRUE: u64 = 1 << 5;
pub const PTE_READ_ONLY_TRUE: u64 = 1 << 6;
pub const PTE_ATOMIC_DISABLE_TRUE: u64 = 1 << 7;

/// `NV_MMU_PTE_KIND_*` for Pascal / Volta (`hwref/volta/gv100/dev_mmu.h`).
pub const PTE_KIND_PITCH: u64 = 0x00;
pub const PTE_KIND_SMSKED_MESSAGE: u64 = 0xca;
pub const PTE_KIND_GENERIC_16BX2: u64 = 0xfe;

/// Extracts the 5 GV100 V2 page-table indices `(pde3, pde2, pde1, pde0, pte4k)` for `va`.
#[inline]
pub const fn va_indices_4k(va: u64) -> (u16, u16, u16, u16, u16) {
    (
        ((va >> 47) & 0x3) as u16,
        ((va >> 38) & 0x1ff) as u16,
        ((va >> 29) & 0x1ff) as u16,
        ((va >> 21) & 0xff) as u16,
        ((va >> 12) & 0x1ff) as u16,
    )
}

/// Exact `single_pde_pascal` for PDE3, PDE2, PDE1.
#[inline]
pub const fn make_single_pde(phys: u64, is_video: bool) -> u64 {
    let aperture = if is_video {
        PDE_APERTURE_VIDEO_MEMORY
    } else {
        PDE_APERTURE_SYSTEM_COHERENT_MEMORY
    };
    let addr_bits = if is_video {
        ((phys >> 12) & 0x01ff_ffff) << 8
    } else {
        ((phys >> 12) & 0x003f_ffff_ffff_ffff) << 8
    };
    // IS_PDE_TRUE = 0 (bit 0 = 0), VOL_TRUE = 1 << 3.
    addr_bits | aperture | PDE_VOL_TRUE
}

/// Exact `small_half_pde_pascal` (upper 64 bits of the 128-bit PDE0 dual entry, pointing to 4K PTEs).
#[inline]
pub const fn make_dual_pde_small(phys: u64, is_video: bool) -> u64 {
    make_single_pde(phys, is_video)
}

/// Exact `make_pte_pascal` (`uvm_pascal_mmu.c:244`) with explicit `NV_MMU_PTE_KIND_*`.
#[inline]
pub const fn make_pte_4k_kind(
    phys: u64,
    is_video: bool,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> u64 {
    let aperture = if is_video {
        PTE_APERTURE_VIDEO_MEMORY
    } else {
        PTE_APERTURE_SYSTEM_COHERENT_MEMORY
    };
    let vol = if cached { 0 } else { PTE_VOL_TRUE };
    let ro = match prot {
        Protection::ReadOnly => PTE_READ_ONLY_TRUE,
        Protection::ReadWrite | Protection::ReadWriteAtomic => 0,
    };
    let atomic_disable = match prot {
        Protection::ReadWriteAtomic => 0,
        Protection::ReadOnly | Protection::ReadWrite => PTE_ATOMIC_DISABLE_TRUE,
    };
    let addr_bits = if is_video {
        ((phys >> 12) & 0x01ff_ffff) << 8
    } else {
        ((phys >> 12) & 0x003f_ffff_ffff_ffff) << 8
    };
    PTE_VALID_TRUE | aperture | vol | ro | atomic_disable | addr_bits | ((kind & 0xff) << 56)
}

/// Exact `make_pte_pascal` (`uvm_pascal_mmu.c:244`) with `NV_MMU_PTE_KIND_PITCH`.
#[inline]
pub const fn make_pte_4k(phys: u64, is_video: bool, prot: Protection, cached: bool) -> u64 {
    make_pte_4k_kind(phys, is_video, prot, cached, PTE_KIND_PITCH)
}

/// Exact `make_pte_pascal` (`uvm_pascal_mmu.c:244-311`, `gv100/dev_mmu.h:604-642`) for
/// `NV_MMU_VER2_PTE_APERTURE_PEER_MEMORY` (`aperture = 1`) with 3-bit `peer_id` in bits `35:33`
/// (`NV_MMU_VER2_PTE_ADDRESS_VID_PEER`) and remote VRAM address in bits `32:8`.
#[inline]
pub const fn make_pte_peer_4k_kind(
    phys: u64,
    peer_id: u8,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> u64 {
    let vol = if cached { 0 } else { PTE_VOL_TRUE };
    let ro = match prot {
        Protection::ReadOnly => PTE_READ_ONLY_TRUE,
        Protection::ReadWrite | Protection::ReadWriteAtomic => 0,
    };
    let atomic_disable = match prot {
        Protection::ReadWriteAtomic => 0,
        Protection::ReadOnly | Protection::ReadWrite => PTE_ATOMIC_DISABLE_TRUE,
    };
    let addr_bits = ((phys >> 12) & 0x01ff_ffff) << 8;
    let peer_bits = ((peer_id & 0x7) as u64) << 33;
    PTE_VALID_TRUE
        | PTE_APERTURE_PEER_MEMORY
        | vol
        | ro
        | atomic_disable
        | addr_bits
        | peer_bits
        | ((kind & 0xff) << 56)
}

/// Exact `make_sked_reflected_pte_pascal` (`uvm_pascal_mmu.c:314`):
/// `VALID_TRUE | (NV_MMU_PTE_KIND_SMSKED_MESSAGE (0xca) << 56)`.
#[inline]
pub const fn make_sked_reflected_pte() -> u64 {
    PTE_VALID_TRUE | (PTE_KIND_SMSKED_MESSAGE << 56)
}

/// The 4 KiB PTE for page `page` (0..512) of the 2 MiB window a valid 2 MiB PTE `pte_2m` maps: the same aperture,
/// volatile, read-only, atomic, privilege and kind bits, the address advanced by `page` 4 KiB pages. A 2 MiB PTE at
/// PDE0 uses the PTE layout of `make_pte_pascal` (`uvm_pascal_mmu.c:244-311`), whose address field holds
/// `phys >> 12` from bit 8 for every aperture (`NV_MMU_VER2_PTE_ADDRESS_SYS` 53:8, `_VID` 32:8); the 2 MiB-aligned
/// address leaves its low 9 page bits zero, so adding `page` never carries. Stock writes exactly these 4 KiB PTEs
/// when it splits a 2 MiB PTE without changing permissions (`block_gpu_split_2m`, uvm_va_block.c:6721-6800).
#[inline]
pub const fn split_2m_pte(pte_2m: u64, page: usize) -> u64 {
    pte_2m + ((page as u64 & 0x1ff) << 8)
}

/// Exact `make_sparse_pte_pascal`: `VALID_FALSE | VOL_TRUE`.
#[inline]
pub const fn make_sparse_pte() -> u64 {
    PTE_VOL_TRUE
}

/// Computes the effective PTE protection for a peer VRAM mapping (`uvm_volta_mmu.c:178-251`):
/// - NVLink 2.0 peers (`has_nvlink == true`): preserve `ReadWriteAtomic` (`ATOMIC_DISABLE=0`),
///   matching `NV0000_CTRL_SYSTEM_GET_P2P_CAPS_V2` (`ATOMICS` bit).
/// - PCIe P2P peers (`has_nvlink == false`): downgrade `ReadWriteAtomic` to `ReadWrite`
///   (`ATOMIC_DISABLE=1`).
#[inline]
pub const fn peer_protection(prot: Protection, has_nvlink: bool) -> Protection {
    if has_nvlink {
        prot
    } else {
        match prot {
            Protection::ReadWriteAtomic => Protection::ReadWrite,
            other => other,
        }
    }
}

/// Maps `UvmGpuMappingAttributes` (`mapping_type`, `caching_type`) to `(Protection, cached)`
/// matching `uvm_mem_translate_gpu_attributes` / `uvm_map_external_allocation_on_gpu`.
#[inline]
pub const fn decode_external_attrs(
    mapping_type: u32,
    caching_type: u32,
    is_video: bool,
) -> (Protection, bool) {
    let prot = match mapping_type {
        3 => Protection::ReadOnly,
        2 => Protection::ReadWrite,
        // 0 = Default, 1 = ReadWriteAtomic
        _ => Protection::ReadWriteAtomic,
    };
    let cached = match caching_type {
        1 => false, // ForceUncached
        2 => true,  // ForceCached
        // 0 = Default: vidmem is cached in L2, sysmem is uncached (volatile)
        _ => is_video,
    };
    (prot, cached)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_pascal_volta_pte_encodings() {
        // SKED reflected PTE on Pascal/Volta: VALID=1, KIND=0xca (56..63)
        assert_eq!(make_sked_reflected_pte(), 0xca00_0000_0000_0001);
        // Sparse PTE: VALID=0, VOL=1
        assert_eq!(make_sparse_pte(), 0x0000_0000_0000_0008);

        // Sysmem coherent, uncached (VOL=1), ReadWriteAtomic (RO=0, ATOMIC_DISABLE=0)
        // phys = 0x1_2345_6000 -> (phys >> 12) << 8 = 0x1234_5600
        let pte = make_pte_4k(0x1_2345_6000, false, Protection::ReadWriteAtomic, false);
        assert_eq!(pte, 0x0000_0000_1234_560d);

        // Sysmem coherent, cached (VOL=0), ReadWrite (RO=0, ATOMIC_DISABLE=1 -> 0x80)
        let pte = make_pte_4k(0x1_2345_6000, false, Protection::ReadWrite, true);
        assert_eq!(pte, 0x0000_0000_1234_5685);

        // Vidmem, cached (VOL=0), ReadOnly (RO=1 -> 0x40, ATOMIC_DISABLE=1 -> 0x80)
        let pte = make_pte_4k(0x0000_7fdf_0000, true, Protection::ReadOnly, true);
        assert_eq!(pte, 0x0000_0000_07fd_f0c1);

        // Vidmem, cached (VOL=0), ReadWriteAtomic (RO=0, ATOMIC_DISABLE=0)
        let pte = make_pte_4k(0x0000_7fdf_0000, true, Protection::ReadWriteAtomic, true);
        assert_eq!(pte, 0x0000_0000_07fd_f001);

        // Vidmem BlockLinear (NV_MMU_PTE_KIND_GENERIC_16BX2 = 0xfe in bits 63:56)
        let pte_bl = make_pte_4k_kind(
            0x0000_7fdf_0000,
            true,
            Protection::ReadWriteAtomic,
            true,
            PTE_KIND_GENERIC_16BX2,
        );
        assert_eq!(pte_bl, 0xfe00_0000_07fd_f001);

        // Vidmem > 4 GiB (4.5 GiB = 0x1_2000_0000), 2 MiB-aligned huge-page PTE
        // phys >> 12 = 0x12_0000 -> << 8 = 0x1200_0000, VALID=1, VID=0, VOL=0 -> 0x1200_0001
        let pte_4g = make_pte_4k(0x1_2000_0000, true, Protection::ReadWriteAtomic, true);
        assert_eq!(pte_4g, 0x0000_0000_1200_0001);

        // Single PDE in sysmem coherent: IS_PDE=0, AP=2<<1 (0x4), VOL=1<<3 (0x8) -> 0xc
        assert_eq!(make_single_pde(0x2_0000_1000, false), 0x0000_0000_2000_010c);
        // Single PDE in vidmem: IS_PDE=0, AP=1<<1 (0x2), VOL=1<<3 (0x8) -> 0xa
        assert_eq!(make_single_pde(0x0_7ffe_0000, true), 0x0000_0000_07ff_e00a);

        // Peer memory PTE (`NV_MMU_VER2_PTE_APERTURE_PEER_MEMORY` = 1<<1, VOL=1, ATOMIC_DISABLE=1)
        // phys = 0x1_2000_0000 -> (phys >> 12) << 8 = 0x1200_0000
        // peer_id = 3 -> 3 << 33 = 0x6_0000_0000
        // low byte = VALID(1) | PEER(2) | VOL(8) | ATOMIC_DISABLE(0x80) = 0x8b
        let pte_peer_pcie = make_pte_peer_4k_kind(
            0x1_2000_0000,
            3,
            peer_protection(Protection::ReadWriteAtomic, false),
            false,
            PTE_KIND_PITCH,
        );
        assert_eq!(pte_peer_pcie, 0x0000_0006_1200_008b);

        // NVLink 2.0 peer memory PTE: VALID(1) | PEER(2) | VOL(8) | ATOMIC_DISABLE(0) = 0x0b
        let pte_peer_nvlink = make_pte_peer_4k_kind(
            0x1_2000_0000,
            3,
            peer_protection(Protection::ReadWriteAtomic, true),
            false,
            PTE_KIND_PITCH,
        );
        assert_eq!(pte_peer_nvlink, 0x0000_0006_1200_000b);
        assert_eq!(
            peer_protection(Protection::ReadOnly, true),
            Protection::ReadOnly
        );
    }

    #[test]
    fn va_indices_split_49_bit_va() {
        // 0x7f8dfac00000 -> bit 46..38, 37..29, 28..21, 20..12
        let (i3, i2, i1, i0, ip) = va_indices_4k(0x0000_7f8d_fac0_0000);
        assert_eq!(i3, 0);
        assert_eq!(i2, 0x1fe);
        assert_eq!(i1, 0x6f);
        assert_eq!(i0, 0xd6);
        assert_eq!(ip, 0);
    }
}
