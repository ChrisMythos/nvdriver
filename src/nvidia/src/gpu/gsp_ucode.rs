//! GSP-RM boot ucode: the RISC-V bootloader image and its `RM_RISCV_UCODE_DESC`.
//!
//! 580.178.04 does not take this from `gsp_tu10x.bin`. `kgspPrepareBootBinaryImage`
//! copies a separate bindata resource (`kgspGetBinArchiveGspRmBoot_*`,
//! `g_gsprm_tu1xx_riscv_image.bin`) into its own sysmem buffer and hands
//! `pGspRmBootUcodeMemdesc` to `sysmemAddrOfBootloader`, with the code, data and
//! manifest offsets taken from `RM_RISCV_UCODE_DESC`.
//!
//! The Turing image below was extracted from that resource at tag 580.178.04
//! (MIT, `Copyright (c) 2016-2022 NVIDIA CORPORATION & AFFILIATES`): the generated
//! `g_bindata_kgspGetBinArchiveGspRmBoot_TU102.c` stores 4096 bytes of ucode
//! deflate-compressed, and the matching descriptor reports version 4 with
//! `monitorCodeOffset`, `monitorDataOffset` and `manifestOffset` all zero. The
//! copyright and permission notice that must accompany this image is kept with it in
//! `licenses/gsp-rm-boot-tu10x-mit.txt`.
//!
//! Per-family images differ (GA102 is 24576 bytes, GH100 and GB10x are larger still),
//! so only the families whose image is present here are accepted.

use crate::gpu::gsp_boot::GspFirmwareChipFamily;

/// One bootloader ucode image plus the descriptor fields the WPR metadata needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspBootUcode {
    pub image: &'static [u8],
    /// `RM_RISCV_UCODE_DESC.monitorCodeOffset` -> `GspFwWprMeta.bootloader_code_offset`.
    pub code_offset: u32,
    /// `RM_RISCV_UCODE_DESC.monitorDataOffset` -> `GspFwWprMeta.bootloader_data_offset`.
    pub data_offset: u32,
    /// `RM_RISCV_UCODE_DESC.manifestOffset` -> `GspFwWprMeta.bootloader_manifest_offset`.
    pub manifest_offset: u32,
    /// `RM_RISCV_UCODE_DESC.version`.
    pub version: u32,
}

const TU10X: GspBootUcode = GspBootUcode {
    image: include_bytes!("ucode/gsp_rm_boot_tu10x.bin"),
    code_offset: 0,
    data_offset: 0,
    manifest_offset: 0,
    version: 4,
};

/// GA102..GA107: `g_bindata_kgspGetBinArchiveGspRmBoot_GA102.c` at tag 580.178.04 (MIT, the notice in
/// `licenses/gsp-rm-boot-ga102-mit.txt`), 24576 bytes; `RM_RISCV_UCODE_DESC` version 5 with the monitor code at
/// 0x1800, its data at 0x800 and the manifest at 0. Booted through Booter Load on SEC2 (`kernel/ga10x_gsp.rs`).
const GA10X: GspBootUcode = GspBootUcode {
    image: include_bytes!("ucode/gsp_rm_boot_ga102.bin"),
    code_offset: 0x1800,
    data_offset: 0x800,
    manifest_offset: 0,
    version: 5,
};

/// GA102 Booter Load / Unload (SEC2 heavy-secure ucode), as `nvfw_bin_hdr` + `nvfw_hs_header_v2` +
/// `nvfw_hs_load_header_v2` with the production signatures: `g_bindata_kgspGetBinArchiveBooter{Load,Unload}Ucode_GA102.c`
/// at tag 580.178.04 (MIT, `licenses/gsp-rm-boot-ga102-mit.txt`), in the layout nouveau and linux-firmware use.
/// Parsed by `ga10x_gsp::parse_booter`.
pub const BOOTER_LOAD_GA102: &[u8] = include_bytes!("ucode/booter_load_ga102.bin");
pub const BOOTER_UNLOAD_GA102: &[u8] = include_bytes!("ucode/booter_unload_ga102.bin");

/// Returns the bootloader ucode for a firmware family, or `None` when this tree does
/// not carry that family's image yet.
pub const fn bootloader_for(family: GspFirmwareChipFamily) -> Option<GspBootUcode> {
    match family {
        GspFirmwareChipFamily::Tu10x | GspFirmwareChipFamily::Tu11x => Some(TU10X),
        GspFirmwareChipFamily::Ga10x => Some(GA10X),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turing_bootloader_matches_580_bindata() {
        let u = bootloader_for(GspFirmwareChipFamily::Tu10x).unwrap();
        assert_eq!(u.image.len(), 4096);
        assert_eq!(u.version, 4);
        assert_eq!((u.code_offset, u.data_offset, u.manifest_offset), (0, 0, 0));
        // First bytes of the decoded `g_gsprm_tu10x_riscv_image.bin`.
        assert_eq!(
            &u.image[..8],
            &[0x1b, 0x01, 0x10, 0x00, 0x13, 0x11, 0x01, 0x02]
        );
        assert_eq!(u, bootloader_for(GspFirmwareChipFamily::Tu11x).unwrap());
    }

    #[test]
    fn ga102_bootloader_matches_580_bindata() {
        let u = bootloader_for(GspFirmwareChipFamily::Ga10x).unwrap();
        assert_eq!(u.image.len(), 24576);
        assert_eq!(
            (u.version, u.code_offset, u.data_offset, u.manifest_offset),
            (5, 0x1800, 0x800, 0)
        );
    }

    #[test]
    fn families_without_a_bundled_image_are_reported_unsupported() {
        for f in [
            GspFirmwareChipFamily::Ga100,
            GspFirmwareChipFamily::Ad10x,
            GspFirmwareChipFamily::Gh100,
            GspFirmwareChipFamily::Gb10x,
            GspFirmwareChipFamily::Gb20x,
            GspFirmwareChipFamily::Null,
        ] {
            assert!(bootloader_for(f).is_none());
        }
    }
}
