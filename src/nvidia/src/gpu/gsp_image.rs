//! Zero-allocation ELF64 parser for NVIDIA 580.178.04 GSP-RM firmware containers
//! (`gsp_tu10x.bin` and `gsp_ga10x.bin`).
//!
//! Extracts `.fwimage`, `.fwversion`, and per-chip `.fwsignature_<chip>` /
//! `.fwsignature_cc_<chip>` sections matching `nv-kernel.o_binary` (580.178.04).
use super::chip_arch::{ArchFamily, ChipProfile};
use super::gsp_boot::{
    ada_wpr2_is_up, execute_ga102_hs_falcon, reset_ada_into_falcon, Ga102FalconDma, Ga102HsFalcon,
    GspFirmwareChipFamily, ADA_SEC2_FALCON_BASE,
};
use super::gsp_rpc::GspAbiVersion;
use super::registers::RegisterIo;
use nv_rs_abi::NvStatus;

/// Expected `.fwversion` string embedded in NVIDIA 580.178.04 GSP-RM ELF containers.
pub const EXPECTED_FW_VERSION: &str = "580.178.04";
/// Expected `.fwversion` string embedded in NVIDIA 620.70.06 GSP-RM ELF containers.
pub const EXPECTED_FW_VERSION_620: &str = "620.70.06";

/// Expected `.fwversion` string embedded in NVIDIA 620.73.04 GSP-RM ELF containers.
pub const EXPECTED_FW_VERSION_620_73: &str = "620.73.04";

/// One GSP-RM firmware release: the `.fwversion` its containers carry and the
/// `nvidia/<release>/` directory the stock driver loads them from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GspFwRelease {
    V580_178_04,
    V620_70_06,
    V620_73_04,
}

impl GspFwRelease {
    /// The `.fwversion` string this release's containers carry.
    pub const fn fw_version(self) -> &'static str {
        match self {
            Self::V580_178_04 => EXPECTED_FW_VERSION,
            Self::V620_70_06 => EXPECTED_FW_VERSION_620,
            Self::V620_73_04 => EXPECTED_FW_VERSION_620_73,
        }
    }

    /// The `nvidia/<release>/` directory this release's containers live in.
    pub const fn dir(self) -> &'static str {
        match self {
            Self::V580_178_04 => "580.178.04",
            Self::V620_70_06 => "620.70.06",
            Self::V620_73_04 => "620.73.04",
        }
    }
}

/// The releases a legacy GSP-RM session (`gsp_bringup::boot_gsp_rm`, not the R620 Ada runtime) speaking `abi` may load, preferred first. R620 carries both
/// 620 patch releases it is defined for: 620.70.06 first, then 620.73.04, which is the
/// release later 620 installs ship and the only one some workstations have on disk.
pub const fn releases_for_abi(abi: GspAbiVersion) -> &'static [GspFwRelease] {
    match abi {
        GspAbiVersion::R580 => &[GspFwRelease::V580_178_04],
        GspAbiVersion::R620 => &[GspFwRelease::V620_70_06, GspFwRelease::V620_73_04],
    }
}

/// The `.fwversion` strings a container of `abi` may carry.
pub const fn accepted_fw_versions(abi: GspAbiVersion) -> &'static [&'static str] {
    match abi {
        GspAbiVersion::R580 => &[EXPECTED_FW_VERSION],
        GspAbiVersion::R620 => &[EXPECTED_FW_VERSION_620, EXPECTED_FW_VERSION_620_73],
    }
}

/// Returns the expected `.fwversion` string for `abi`.
pub const fn expected_fw_version(abi: GspAbiVersion) -> &'static str {
    match abi {
        GspAbiVersion::R580 => EXPECTED_FW_VERSION,
        GspAbiVersion::R620 => EXPECTED_FW_VERSION_620,
    }
}

/// Returns the Linux `request_firmware` relative path for `(family, abi)`.
pub const fn firmware_filename_for_abi(
    family: GspFirmwareChipFamily,
    abi: GspAbiVersion,
) -> Option<&'static str> {
    match (family, abi) {
        (
            GspFirmwareChipFamily::Tu10x
            | GspFirmwareChipFamily::Tu11x
            | GspFirmwareChipFamily::Ga100,
            GspAbiVersion::R580,
        ) => Some("nvidia/580.178.04/gsp_tu10x.bin"),
        (
            GspFirmwareChipFamily::Tu10x
            | GspFirmwareChipFamily::Tu11x
            | GspFirmwareChipFamily::Ga100,
            GspAbiVersion::R620,
        ) => Some("nvidia/620.70.06/gsp_tu10x.bin"),
        (
            GspFirmwareChipFamily::Ga10x
            | GspFirmwareChipFamily::Ad10x
            | GspFirmwareChipFamily::Gh100
            | GspFirmwareChipFamily::Gb10x
            | GspFirmwareChipFamily::Gb20x
            | GspFirmwareChipFamily::Gb10y
            | GspFirmwareChipFamily::Gb20y,
            GspAbiVersion::R580,
        ) => Some("nvidia/580.178.04/gsp_ga10x.bin"),
        (
            GspFirmwareChipFamily::Ga10x
            | GspFirmwareChipFamily::Ad10x
            | GspFirmwareChipFamily::Gh100
            | GspFirmwareChipFamily::Gb10x
            | GspFirmwareChipFamily::Gb20x
            | GspFirmwareChipFamily::Gb10y
            | GspFirmwareChipFamily::Gb20y,
            GspAbiVersion::R620,
        ) => Some("nvidia/620.70.06/gsp_ga10x.bin"),
        (GspFirmwareChipFamily::Null, _) => None,
    }
}

/// Returns the NUL-terminated firmware path for direct C `request_firmware` FFI.
pub const fn firmware_filename_cstr_for_abi(
    family: GspFirmwareChipFamily,
    abi: GspAbiVersion,
) -> Option<&'static [u8]> {
    match (family, abi) {
        (
            GspFirmwareChipFamily::Tu10x
            | GspFirmwareChipFamily::Tu11x
            | GspFirmwareChipFamily::Ga100,
            GspAbiVersion::R580,
        ) => Some(b"nvidia/580.178.04/gsp_tu10x.bin\0"),
        (
            GspFirmwareChipFamily::Tu10x
            | GspFirmwareChipFamily::Tu11x
            | GspFirmwareChipFamily::Ga100,
            GspAbiVersion::R620,
        ) => Some(b"nvidia/620.70.06/gsp_tu10x.bin\0"),
        (
            GspFirmwareChipFamily::Ga10x
            | GspFirmwareChipFamily::Ad10x
            | GspFirmwareChipFamily::Gh100
            | GspFirmwareChipFamily::Gb10x
            | GspFirmwareChipFamily::Gb20x
            | GspFirmwareChipFamily::Gb10y
            | GspFirmwareChipFamily::Gb20y,
            GspAbiVersion::R580,
        ) => Some(b"nvidia/580.178.04/gsp_ga10x.bin\0"),
        (
            GspFirmwareChipFamily::Ga10x
            | GspFirmwareChipFamily::Ad10x
            | GspFirmwareChipFamily::Gh100
            | GspFirmwareChipFamily::Gb10x
            | GspFirmwareChipFamily::Gb20x
            | GspFirmwareChipFamily::Gb10y
            | GspFirmwareChipFamily::Gb20y,
            GspAbiVersion::R620,
        ) => Some(b"nvidia/620.70.06/gsp_ga10x.bin\0"),
        (GspFirmwareChipFamily::Null, _) => None,
    }
}

pub const fn r620_bindata_filename(family: GspFirmwareChipFamily) -> Option<&'static [u8]> {
    match family {
        GspFirmwareChipFamily::Tu10x
        | GspFirmwareChipFamily::Tu11x
        | GspFirmwareChipFamily::Ga100 => Some(b"nvidia/620.70.06/ucodes_tu10x.bin\0"),
        GspFirmwareChipFamily::Ga10x
        | GspFirmwareChipFamily::Ad10x
        | GspFirmwareChipFamily::Gh100
        | GspFirmwareChipFamily::Gb10x
        | GspFirmwareChipFamily::Gb20x
        | GspFirmwareChipFamily::Gb10y
        | GspFirmwareChipFamily::Gb20y => Some(b"nvidia/620.70.06/ucodes_ga10x.bin\0"),
        GspFirmwareChipFamily::Null => None,
    }
}

/// Architecture families whose R620 cold-boot sequence has been ported and
/// verified. Ampere stays out until its gaps are closed (docs/AMPERE_R620.md).
pub const fn r620_runtime_supported(family: ArchFamily) -> bool {
    matches!(family, ArchFamily::Ada)
}

/// Returns the Linux `request_firmware` relative path for `(family, release)`.
pub const fn firmware_filename_for_release(
    family: GspFirmwareChipFamily,
    release: GspFwRelease,
) -> Option<&'static str> {
    match (family, release) {
        (
            GspFirmwareChipFamily::Tu10x
            | GspFirmwareChipFamily::Tu11x
            | GspFirmwareChipFamily::Ga100,
            GspFwRelease::V580_178_04,
        ) => Some("nvidia/580.178.04/gsp_tu10x.bin"),
        (
            GspFirmwareChipFamily::Tu10x
            | GspFirmwareChipFamily::Tu11x
            | GspFirmwareChipFamily::Ga100,
            GspFwRelease::V620_70_06,
        ) => Some("nvidia/620.70.06/gsp_tu10x.bin"),
        (
            GspFirmwareChipFamily::Tu10x
            | GspFirmwareChipFamily::Tu11x
            | GspFirmwareChipFamily::Ga100,
            GspFwRelease::V620_73_04,
        ) => Some("nvidia/620.73.04/gsp_tu10x.bin"),
        (
            GspFirmwareChipFamily::Ga10x
            | GspFirmwareChipFamily::Ad10x
            | GspFirmwareChipFamily::Gh100
            | GspFirmwareChipFamily::Gb10x
            | GspFirmwareChipFamily::Gb20x
            | GspFirmwareChipFamily::Gb10y
            | GspFirmwareChipFamily::Gb20y,
            GspFwRelease::V580_178_04,
        ) => Some("nvidia/580.178.04/gsp_ga10x.bin"),
        (
            GspFirmwareChipFamily::Ga10x
            | GspFirmwareChipFamily::Ad10x
            | GspFirmwareChipFamily::Gh100
            | GspFirmwareChipFamily::Gb10x
            | GspFirmwareChipFamily::Gb20x
            | GspFirmwareChipFamily::Gb10y
            | GspFirmwareChipFamily::Gb20y,
            GspFwRelease::V620_70_06,
        ) => Some("nvidia/620.70.06/gsp_ga10x.bin"),
        (
            GspFirmwareChipFamily::Ga10x
            | GspFirmwareChipFamily::Ad10x
            | GspFirmwareChipFamily::Gh100
            | GspFirmwareChipFamily::Gb10x
            | GspFirmwareChipFamily::Gb20x
            | GspFirmwareChipFamily::Gb10y
            | GspFirmwareChipFamily::Gb20y,
            GspFwRelease::V620_73_04,
        ) => Some("nvidia/620.73.04/gsp_ga10x.bin"),
        (GspFirmwareChipFamily::Null, _) => None,
    }
}

/// Returns the NUL-terminated firmware path for direct C `request_firmware` FFI.
pub const fn firmware_filename_cstr_for_release(
    family: GspFirmwareChipFamily,
    release: GspFwRelease,
) -> Option<&'static [u8]> {
    match (family, release) {
        (
            GspFirmwareChipFamily::Tu10x
            | GspFirmwareChipFamily::Tu11x
            | GspFirmwareChipFamily::Ga100,
            GspFwRelease::V580_178_04,
        ) => Some(b"nvidia/580.178.04/gsp_tu10x.bin\0"),
        (
            GspFirmwareChipFamily::Tu10x
            | GspFirmwareChipFamily::Tu11x
            | GspFirmwareChipFamily::Ga100,
            GspFwRelease::V620_70_06,
        ) => Some(b"nvidia/620.70.06/gsp_tu10x.bin\0"),
        (
            GspFirmwareChipFamily::Tu10x
            | GspFirmwareChipFamily::Tu11x
            | GspFirmwareChipFamily::Ga100,
            GspFwRelease::V620_73_04,
        ) => Some(b"nvidia/620.73.04/gsp_tu10x.bin\0"),
        (
            GspFirmwareChipFamily::Ga10x
            | GspFirmwareChipFamily::Ad10x
            | GspFirmwareChipFamily::Gh100
            | GspFirmwareChipFamily::Gb10x
            | GspFirmwareChipFamily::Gb20x
            | GspFirmwareChipFamily::Gb10y
            | GspFirmwareChipFamily::Gb20y,
            GspFwRelease::V580_178_04,
        ) => Some(b"nvidia/580.178.04/gsp_ga10x.bin\0"),
        (
            GspFirmwareChipFamily::Ga10x
            | GspFirmwareChipFamily::Ad10x
            | GspFirmwareChipFamily::Gh100
            | GspFirmwareChipFamily::Gb10x
            | GspFirmwareChipFamily::Gb20x
            | GspFirmwareChipFamily::Gb10y
            | GspFirmwareChipFamily::Gb20y,
            GspFwRelease::V620_70_06,
        ) => Some(b"nvidia/620.70.06/gsp_ga10x.bin\0"),
        (
            GspFirmwareChipFamily::Ga10x
            | GspFirmwareChipFamily::Ad10x
            | GspFirmwareChipFamily::Gh100
            | GspFirmwareChipFamily::Gb10x
            | GspFirmwareChipFamily::Gb20x
            | GspFirmwareChipFamily::Gb10y
            | GspFirmwareChipFamily::Gb20y,
            GspFwRelease::V620_73_04,
        ) => Some(b"nvidia/620.73.04/gsp_ga10x.bin\0"),
        (GspFirmwareChipFamily::Null, _) => None,
    }
}

/// Returns the Linux `request_firmware` relative path for `family` (580.178.04 compat).
pub const fn firmware_filename(family: GspFirmwareChipFamily) -> Option<&'static str> {
    firmware_filename_for_abi(family, GspAbiVersion::R580)
}

/// Returns the NUL-terminated firmware path for direct C `request_firmware` FFI (580.178.04 compat).
pub const fn firmware_filename_cstr(family: GspFirmwareChipFamily) -> Option<&'static [u8]> {
    firmware_filename_cstr_for_abi(family, GspAbiVersion::R580)
}

const ELF_MAGIC: [u8; 4] = *b"\x7fELF";
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ELF64_EHDR_BYTES: usize = 64;
const ELF64_SHDR_BYTES: usize = 64;
const MAX_SECTIONS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooShort,
    BadMagic,
    UnsupportedElf,
    BadSectionTable,
    BadSectionBounds,
    MissingShstrtab,
}

fn bytes_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if core::hint::black_box(a[i]) != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

/// Ada version-5 `RM_RISCV_UCODE_DESC`: offsets describe an unchanged
/// production boot image, with a separately signed monitor code region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdaBootDescriptor {
    pub bootloader_offset: u32,
    pub bootloader_size: u32,
    pub params_offset: u32,
    pub params_size: u32,
    pub app_version: u32,
    pub manifest_offset: u32,
    pub monitor_data_offset: u32,
    pub monitor_code_offset: u32,
}

impl AdaBootDescriptor {
    pub fn parse(desc: &[u8], image: &[u8]) -> Option<Self> {
        // Version 5 ends at bSignedAsCode. Ada's production monitor is
        // enabled, with manifest, data and code represented separately.
        if desc.len() != 84
            || u32_le(desc, 0) != 5
            || u32_le(desc, 56) != 1
            || u32_le(desc, 80) != 0
        {
            return None;
        }

        let region = |at| {
            let start = u32_le(desc, at);
            let size = u32_le(desc, at + 4);
            let end = start.checked_add(size)? as usize;
            (size != 0 && end <= image.len()).then_some((start, size))
        };

        let (bootloader_offset, bootloader_size) = region(4)?;
        let (params_offset, params_size) = region(12)?;
        let (manifest_offset, _) = region(32)?;
        let (monitor_data_offset, _) = region(40)?;
        let (monitor_code_offset, _) = region(48)?;
        Some(Self {
            bootloader_offset,
            bootloader_size,
            params_offset,
            params_size,
            app_version: u32_le(desc, 28),
            manifest_offset,
            monitor_data_offset,
            monitor_code_offset,
        })
    }
}

/// SEC2 Booter load/unload payload and signing records for the Ada path.
#[derive(Clone, Copy, Debug)]
pub struct AdaSec2Booter<'a> {
    pub imem: &'a [u8],
    pub dmem: &'a [u8],
    pub code_offset: u32,
    data_offset: u32,
    image_size: usize,
    pub ucode_id: u32,
    pub engine_id_mask: u32,
    patch_offset: usize,
    signature_bytes: usize,
    signature_count: usize,
    signatures: &'a [u8],
}

impl<'a> AdaSec2Booter<'a> {
    /// Metadata concatenates the vendor archive's header, PATCH_LOC, PATCH_SIG,
    /// PATCH_META and NUM_SIGS records in that order.
    pub fn parse(image: &'a [u8], metadata: &[u8], signatures: &'a [u8]) -> Option<Self> {
        if metadata.len() != 60 || u32_le(metadata, 16) != 1 || u32_le(metadata, 40) != 0 {
            return None;
        }
        let region = |offset_at, size_at| {
            let offset = u32_le(metadata, offset_at) as usize;
            let bytes = u32_le(metadata, size_at) as usize;
            let end = offset.checked_add(bytes)?;
            (bytes != 0).then_some(())?;
            image.get(offset..end)
        };
        let imem = region(20, 24)?;
        let dmem = region(8, 12)?;
        let dmem_offset = u32_le(metadata, 8) as usize;
        let patch_offset = u32_le(metadata, 36) as usize;
        let signature_count = u32_le(metadata, 56) as usize;
        if signature_count == 0
            || signatures.is_empty()
            || !signatures.len().is_multiple_of(signature_count)
        {
            return None;
        }
        let signature_bytes = signatures.len() / signature_count;
        let patch_in_dmem = patch_offset.checked_sub(dmem_offset)?;
        if patch_in_dmem.checked_add(signature_bytes)? > dmem.len() {
            return None;
        }
        Some(Self {
            imem,
            dmem,
            code_offset: u32_le(metadata, 20),
            data_offset: dmem_offset as u32,
            image_size: image.len(),
            ucode_id: u32_le(metadata, 52),
            engine_id_mask: u32_le(metadata, 48),
            patch_offset,
            signature_bytes,
            signature_count,
            signatures,
        })
    }

    /// Detaches the execution parameters from the host firmware file.
    pub fn staged_load(&self, image_dma: u64) -> Result<AdaSec2Dma, NvStatus> {
        let invalid = NvStatus::INVALID_ARGUMENT;
        let segment = |offset: u32, bytes: usize| {
            let bytes = bytes.checked_add(255)? & !255;
            let end = (offset as usize).checked_add(bytes)?;
            if !offset.is_multiple_of(256) || end > self.image_size || bytes > 0x100_0000 {
                return None;
            }
            u32::try_from(bytes).ok()
        };
        let imem_bytes = segment(self.code_offset, self.imem.len()).ok_or(invalid)?;
        let dmem_bytes = segment(self.data_offset, self.dmem.len()).ok_or(invalid)?;
        if !image_dma.is_multiple_of(256)
            || image_dma
                .checked_add(self.image_size as u64)
                .is_none_or(|end| end > 1 << 49)
        {
            return Err(invalid);
        }
        let signature_dmem_offset =
            u32::try_from(self.patch_offset - self.data_offset as usize).map_err(|_| invalid)?;
        Ok(AdaSec2Dma(Ga102HsFalcon {
            imem: Ga102FalconDma {
                source: image_dma,
                destination: 0,
                source_offset: self.code_offset,
                bytes: imem_bytes,
                secure_imem: true,
            },
            dmem: Ga102FalconDma {
                source: image_dma + u64::from(self.data_offset),
                destination: 0,
                source_offset: 0,
                bytes: dmem_bytes,
                secure_imem: false,
            },
            signature_dmem_offset,
            engine_mask: self.engine_id_mask,
            ucode_id: self.ucode_id,
        }))
    }

    /// Run the already staged image, keeping its DMA allocation mapped.
    pub fn execute_load(
        &self,
        io: &mut impl RegisterIo,
        image_dma: u64,
        wpr_meta_dma: u64,
        chip_id0: u32,
        pre_reset_retry: impl FnMut() -> bool,
        poll_limit: u32,
    ) -> Result<(), NvStatus> {
        self.staged_load(image_dma)?.execute(
            io,
            wpr_meta_dma,
            chip_id0,
            pre_reset_retry,
            poll_limit,
        )
    }

    /// SEC2 fuse register selected by the GA100 HAL used on AD10x.
    pub fn fuse_register(&self) -> Option<u32> {
        let index = self.ucode_id.checked_sub(1)?;
        (index < 16).then(|| 0x0082_4140 + index * 4)
    }

    /// Stock Booter archives order signatures from newest fuse version to
    /// oldest. A one-signature archive always uses its only entry.
    pub fn signature_patch(&self, fuse_version: u32) -> Option<(usize, &'a [u8])> {
        let index = if self.signature_count == 1 {
            0
        } else {
            (self.signature_count - 1).checked_sub(fuse_version as usize)?
        };
        let start = index * self.signature_bytes;
        Some((
            self.patch_offset,
            &self.signatures[start..start + self.signature_bytes],
        ))
    }
}

/// SEC2 execution descriptor independent of the borrowed firmware files.
pub struct AdaSec2Dma(Ga102HsFalcon);

impl AdaSec2Dma {
    /// Runs the Ada SEC2 scrubber only when VBIOS has yet to complete the
    /// handoff. This image takes no mailbox arguments.
    pub fn scrub_if_needed(
        scrubber: Option<&Self>,
        io: &mut impl RegisterIo,
        chip_id0: u32,
        pre_reset_retry: impl FnMut() -> bool,
        poll_limit: u32,
    ) -> Result<(), NvStatus> {
        const HANDOFF_REGISTER: u32 = 0x0011_80fc;
        let completed = |io: &mut _| {
            let value = RegisterIo::read32(io, HANDOFF_REGISTER)?;
            if value == u32::MAX || value >> 16 == 0xbadf {
                return Err(NvStatus(0xffff));
            }
            Ok(value >> 29 >= 3)
        };
        if completed(io)? {
            return Ok(());
        }
        let scrubber = scrubber.ok_or(NvStatus::NOT_SUPPORTED)?;
        if poll_limit == 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        const SEC2: u32 = ADA_SEC2_FALCON_BASE;
        reset_ada_into_falcon(io, SEC2, chip_id0, pre_reset_retry, poll_limit)?;
        execute_ga102_hs_falcon(io, SEC2, scrubber.0, None, poll_limit)?;
        if !completed(io)? {
            return Err(NvStatus(0xffff));
        }
        Ok(())
    }

    pub fn execute(
        &self,
        io: &mut impl RegisterIo,
        wpr_meta_dma: u64,
        chip_id0: u32,
        pre_reset_retry: impl FnMut() -> bool,
        poll_limit: u32,
    ) -> Result<(), NvStatus> {
        if wpr_meta_dma == 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        self.execute_mailboxes(
            io,
            [wpr_meta_dma as u32, (wpr_meta_dma >> 32) as u32],
            chip_id0,
            pre_reset_retry,
            poll_limit,
        )
    }

    /// Runs normal (non-suspend) Booter Unload after the GSP has been
    /// stopped and FWSEC-SB restored pre-OS applications. The caller may
    /// release published DMA only after independently establishing quiescence.
    pub fn unload_wpr2(
        &self,
        io: &mut impl RegisterIo,
        chip_id0: u32,
        pre_reset_retry: impl FnMut() -> bool,
        poll_limit: u32,
    ) -> Result<(), NvStatus> {
        if !ada_wpr2_is_up(io)? {
            return Ok(());
        }
        self.execute_mailboxes(io, [0xff; 2], chip_id0, pre_reset_retry, poll_limit)?;
        if ada_wpr2_is_up(io)? {
            return Err(NvStatus(0xffff));
        }
        Ok(())
    }

    fn execute_mailboxes(
        &self,
        io: &mut impl RegisterIo,
        args: [u32; 2],
        chip_id0: u32,
        pre_reset_retry: impl FnMut() -> bool,
        poll_limit: u32,
    ) -> Result<(), NvStatus> {
        const SEC2: u32 = ADA_SEC2_FALCON_BASE;
        if poll_limit == 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        reset_ada_into_falcon(io, SEC2, chip_id0, pre_reset_retry, poll_limit)?;
        // Stock Booter snapshots both mailbox values before starting SEC2.
        let _ = io.read32(SEC2 + 0x40)?;
        let _ = io.read32(SEC2 + 0x44)?;
        let status = execute_ga102_hs_falcon(io, SEC2, self.0, Some(args), poll_limit)?;
        if status != 0 {
            return Err(NvStatus(0xffff));
        }
        Ok(())
    }
}

/// Bounds-checked borrowed view over an ELF64 GSP-RM firmware image.
#[derive(Clone, Copy, Debug)]
pub struct GspFirmware<'a> {
    bytes: &'a [u8],
    shoff: usize,
    shnum: usize,
    shstr_off: usize,
    shstr_size: usize,
}

impl<'a> GspFirmware<'a> {
    /// Validates the ELF64 header, section header table, `.shstrtab`, and every section's bounds.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, Error> {
        if bytes.len() < ELF64_EHDR_BYTES {
            return Err(Error::TooShort);
        }
        if bytes[0..4] != ELF_MAGIC {
            return Err(Error::BadMagic);
        }
        if bytes[4] != ELFCLASS64 || bytes[5] != ELFDATA2LSB {
            return Err(Error::UnsupportedElf);
        }
        let shoff = usize::try_from(u64_le(bytes, 40)).map_err(|_| Error::BadSectionTable)?;
        let shentsize = usize::from(u16_le(bytes, 58));
        let shnum = usize::from(u16_le(bytes, 60));
        let shstrndx = usize::from(u16_le(bytes, 62));
        if shentsize != ELF64_SHDR_BYTES || shnum == 0 || shnum > MAX_SECTIONS || shstrndx >= shnum
        {
            return Err(Error::BadSectionTable);
        }
        let table_bytes = shnum
            .checked_mul(ELF64_SHDR_BYTES)
            .ok_or(Error::BadSectionTable)?;
        let table_end = shoff
            .checked_add(table_bytes)
            .ok_or(Error::BadSectionTable)?;
        if table_end > bytes.len() {
            return Err(Error::BadSectionTable);
        }
        for i in 0..shnum {
            let hdr = shoff + i * ELF64_SHDR_BYTES;
            let sh_type = u32_le(bytes, hdr + 4);
            // SHT_NULL (0) and SHT_NOBITS (8) have no file payload.
            if sh_type == 0 || sh_type == 8 {
                continue;
            }
            let off =
                usize::try_from(u64_le(bytes, hdr + 24)).map_err(|_| Error::BadSectionBounds)?;
            let sz =
                usize::try_from(u64_le(bytes, hdr + 32)).map_err(|_| Error::BadSectionBounds)?;
            let end = off.checked_add(sz).ok_or(Error::BadSectionBounds)?;
            if end > bytes.len() {
                return Err(Error::BadSectionBounds);
            }
        }
        let str_hdr = shoff + shstrndx * ELF64_SHDR_BYTES;
        let shstr_off =
            usize::try_from(u64_le(bytes, str_hdr + 24)).map_err(|_| Error::MissingShstrtab)?;
        let shstr_size =
            usize::try_from(u64_le(bytes, str_hdr + 32)).map_err(|_| Error::MissingShstrtab)?;
        if shstr_size == 0 || shstr_off.saturating_add(shstr_size) > bytes.len() {
            return Err(Error::MissingShstrtab);
        }
        Ok(Self {
            bytes,
            shoff,
            shnum,
            shstr_off,
            shstr_size,
        })
    }

    /// Number of ELF sections.
    pub const fn section_count(&self) -> usize {
        self.shnum
    }

    fn section_name(&self, sh_name: u32) -> Option<&'a [u8]> {
        let start = sh_name as usize;
        if start >= self.shstr_size {
            return None;
        }
        let tail = &self.bytes[self.shstr_off + start..self.shstr_off + self.shstr_size];
        let len = tail.iter().position(|&b| b == 0)?;
        Some(&tail[..len])
    }

    /// Looks up a section by exact ASCII name (e.g. `".fwimage"`, `".fwsignature_tu10x"`).
    pub fn section(&self, name: &str) -> Option<&'a [u8]> {
        let target = name.as_bytes();
        for i in 0..self.shnum {
            let hdr = self.shoff + i * ELF64_SHDR_BYTES;
            let sh_type = u32_le(self.bytes, hdr + 4);
            if sh_type == 0 || sh_type == 8 {
                continue;
            }
            let sh_name = u32_le(self.bytes, hdr);
            if let Some(sec_name) = self.section_name(sh_name)
                && bytes_eq(sec_name, target)
            {
                let off = u64_le(self.bytes, hdr + 24) as usize;
                let sz = u64_le(self.bytes, hdr + 32) as usize;
                return Some(&self.bytes[off..off + sz]);
            }
        }
        None
    }

    /// Returns the `.fwimage` payload slice.
    pub fn fwimage(&self) -> Option<&'a [u8]> {
        self.section(".fwimage")
    }

    /// Returns the `.fwversion` slice (NUL-terminated ASCII version string, e.g. `580.178.04`).
    pub fn fwversion(&self) -> Option<&'a [u8]> {
        self.section(".fwversion")
    }

    /// Validates that `.fwversion` matches `expected` (ignoring trailing NUL bytes, matching `_nv013972rm`).
    pub fn validate_version(&self, expected: &str) -> bool {
        let Some(raw) = self.fwversion() else {
            return false;
        };
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        bytes_eq(&raw[..end], expected.as_bytes())
    }

    /// Whether `.fwversion` is one of `versions` (see [`accepted_fw_versions`]).
    pub fn validate_version_any(&self, versions: &[&str]) -> bool {
        versions
            .iter()
            .any(|expected| self.validate_version(expected))
    }

    /// Returns the per-chip signature section for `profile` (and optional Confidential Compute mode).
    pub fn signature_for(
        &self,
        profile: &ChipProfile,
        confidential_compute: bool,
    ) -> Option<&'a [u8]> {
        let name = signature_section_name(profile, confidential_compute)?;
        self.section(name)
    }
}

/// Exact `.fwsignature_*` section name in `gsp_tu10x.bin` / `gsp_ga10x.bin` (580.178.04).
pub const fn signature_section_name(
    profile: &ChipProfile,
    confidential_compute: bool,
) -> Option<&'static str> {
    if !profile.gsp_supported {
        return None;
    }
    match (profile.family, profile.boot42_impl, confidential_compute) {
        (ArchFamily::Turing, 7 | 8, false) => Some(".fwsignature_tu11x"),
        (ArchFamily::Turing, _, false) => Some(".fwsignature_tu10x"),
        (ArchFamily::Ampere, 0, false) => Some(".fwsignature_ga100"),
        (ArchFamily::Ampere, _, false) => Some(".fwsignature_ga10x"),
        (ArchFamily::Ada, _, false) => Some(".fwsignature_ad10x"),
        (ArchFamily::Hopper, _, false) => Some(".fwsignature_gh100"),
        (ArchFamily::Hopper, _, true) => Some(".fwsignature_cc_gh100"),
        (ArchFamily::Blackwell1, _, false) => Some(".fwsignature_gb10x"),
        (ArchFamily::Blackwell1, _, true) => Some(".fwsignature_cc_gb10x"),
        (ArchFamily::Blackwell2 | ArchFamily::Rubin, _, false) => Some(".fwsignature_gb20x"),
        (ArchFamily::Blackwell2 | ArchFamily::Rubin, _, true) => Some(".fwsignature_cc_gb20x"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::chip_arch::profile_for;
    use crate::hardware;
    extern crate std;
    use std::vec;
    use std::vec::Vec;

    #[test]
    fn r620_firmware_paths_stay_in_the_validated_version_directory() {
        let dir = std::format!("nvidia/{}/", EXPECTED_FW_VERSION_620);
        let families = [
            GspFirmwareChipFamily::Tu10x,
            GspFirmwareChipFamily::Ga10x,
            GspFirmwareChipFamily::Ad10x,
            GspFirmwareChipFamily::Gb20x,
        ];
        for family in families {
            let path = firmware_filename_for_abi(family, GspAbiVersion::R620).unwrap();
            let cstr = firmware_filename_cstr_for_abi(family, GspAbiVersion::R620).unwrap();
            assert!(path.starts_with(&dir), "{path}");
            assert_eq!(&cstr[..cstr.len() - 1], path.as_bytes());
            let ucodes = r620_bindata_filename(family).unwrap();
            assert!(ucodes.starts_with(dir.as_bytes()));
        }
    }

    #[test]
    fn r620_runtime_family_set_is_ada_only() {
        use crate::gpu::chip_arch::BootId;
        let family = |chip_id: u32| {
            BootId::from_pmc_boot(0, chip_id << 20)
                .arch_family()
                .unwrap()
        };
        for chip_id in [0x192, 0x197] {
            assert!(r620_runtime_supported(family(chip_id)));
        }
        for chip_id in [0x172, 0x174, 0x176, 0x164, 0x140, 0x1b2, 0x1a2] {
            assert!(!r620_runtime_supported(family(chip_id)), "{chip_id:#x}");
        }
    }

    #[test]
    fn r620_ga10x_and_ad10x_select_shared_bindata_but_distinct_signatures() {
        use crate::gpu::chip_arch::BootId;
        let ga104 = BootId::from_pmc_boot(0, 0x174 << 20);
        let ga100 = BootId::from_pmc_boot(0, 0x170 << 20);
        let ad107 = BootId::from_pmc_boot(0, 0x197 << 20);
        assert_eq!(
            GspFirmwareChipFamily::from_boot_id(&ga104),
            GspFirmwareChipFamily::Ga10x
        );
        assert_eq!(
            GspFirmwareChipFamily::from_boot_id(&ga100),
            GspFirmwareChipFamily::Ga100
        );
        assert_eq!(
            GspFirmwareChipFamily::from_boot_id(&ad107),
            GspFirmwareChipFamily::Ad10x
        );
        let ucodes = b"nvidia/620.70.06/ucodes_ga10x.bin\0".as_slice();
        assert_eq!(
            r620_bindata_filename(GspFirmwareChipFamily::Ga10x),
            Some(ucodes)
        );
        assert_eq!(
            r620_bindata_filename(GspFirmwareChipFamily::Ad10x),
            Some(ucodes)
        );
        assert_eq!(
            r620_bindata_filename(GspFirmwareChipFamily::Ga100),
            Some(b"nvidia/620.70.06/ucodes_tu10x.bin\0".as_slice())
        );
        for (boot, section) in [
            (ga104, ".fwsignature_ga10x"),
            (ga100, ".fwsignature_ga100"),
            (ad107, ".fwsignature_ad10x"),
        ] {
            let profile = boot.profile().unwrap();
            assert_eq!(signature_section_name(&profile, false), Some(section));
        }
    }

    #[test]
    fn ada_boot_descriptor_validates_the_production_image_ranges() {
        let mut raw = [0; 84];
        let fields: [u32; 21] = [
            5, 32768, 2176, 34944, 16, 0, 0, 0x1234, 0, 2048, 2048, 16384, 18432, 10496, 1, 0, 0,
            0, 0, 36864, 0,
        ];
        for (value, out) in fields.into_iter().zip(raw.as_chunks_mut::<4>().0) {
            *out = value.to_le_bytes();
        }
        let image = vec![0; 36864];
        let desc = AdaBootDescriptor::parse(&raw, &image).unwrap();
        assert_eq!(desc.bootloader_offset, 32768);
        assert_eq!(desc.params_offset, 34944);
        assert_eq!(desc.app_version, 0x1234);
        assert_eq!(desc.manifest_offset, 0);
        assert_eq!(desc.monitor_data_offset, 2048);
        assert_eq!(desc.monitor_code_offset, 18432);
        assert!(AdaBootDescriptor::parse(&raw[..83], &image).is_none());
        assert!(AdaBootDescriptor::parse(&raw, &image[..34959]).is_none());
        raw[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(AdaBootDescriptor::parse(&raw, &image).is_none());
    }

    #[test]
    fn ada_sec2_booter_selects_only_a_signature_for_the_fuse_version() {
        let fields: [u32; 15] = [
            0, 256, 33024, 24576, 1, 256, 32768, 256, 0, 33040, 0, 1, 1, 3, 2,
        ];
        let mut desc = [0; 60];
        for (value, out) in fields.into_iter().zip(desc.as_chunks_mut::<4>().0) {
            *out = value.to_le_bytes();
        }
        let image = vec![0; 57600];
        let mut signatures = [0x5a; 768];
        signatures[384..].fill(0xa5);
        let booter = AdaSec2Booter::parse(&image, &desc, &signatures).unwrap();
        assert_eq!(
            (booter.code_offset, booter.imem.len(), booter.dmem.len()),
            (256, 32768, 24576)
        );
        assert_eq!((booter.ucode_id, booter.engine_id_mask), (3, 1));
        assert_eq!(booter.fuse_register(), Some(0x0082_4148));
        assert_eq!(booter.signature_patch(0), Some((33040, &signatures[384..])));
        assert_eq!(booter.signature_patch(1), Some((33040, &signatures[..384])));
        assert_eq!(booter.signature_patch(2), None);
        assert!(AdaSec2Booter::parse(&image, &desc, &signatures[..767]).is_none());
        desc[36..40].copy_from_slice(&33023u32.to_le_bytes());
        assert!(AdaSec2Booter::parse(&image, &desc, &signatures).is_none());
    }

    #[test]
    fn ada_sec2_load_executes_using_wpr_meta_and_checks_returned_mailbox() {
        struct Sec2 {
            started: bool,
            status: u32,
            scrubbing: bool,
            riscv: bool,
            bcr_valid: bool,
            wpr_hi: u32,
            clears_wpr: bool,
            writes: Vec<(u32, u32)>,
        }
        impl RegisterIo for Sec2 {
            fn read32(&mut self, address: u32) -> Result<u32, NvStatus> {
                Ok(match address {
                    0x1fa828 if self.started && self.clears_wpr => 0,
                    0x1fa828 => self.wpr_hi,
                    0x840040 if self.started => self.status,
                    0x840040 | 0x840044 | 0x840624 | 0x840600 => 0,
                    0x8403c0 => self
                        .writes
                        .last()
                        .filter(|(reg, _)| *reg == address)
                        .map_or(0, |(_, value)| *value),
                    0x8400f4 => {
                        (1 << 31)
                            | (u32::from(self.scrubbing) << 12)
                            | (u32::from(self.riscv) << 10)
                    }
                    0x841668 => {
                        if self.writes.contains(&(address, 0)) {
                            u32::from(self.bcr_valid)
                        } else {
                            1 << 4
                        }
                    }
                    0x840118 => 2,
                    0x840100 => {
                        if self.started {
                            0x10
                        } else {
                            0
                        }
                    }
                    _ => panic!("unexpected register {address:#x}"),
                })
            }
            fn write32(&mut self, address: u32, value: u32) -> Result<(), NvStatus> {
                self.writes.push((address, value));
                self.started |= (address, value) == (0x840100, 2);
                Ok(())
            }
        }

        let fields: [u32; 15] = [0, 256, 512, 512, 1, 256, 256, 256, 0, 528, 0, 1, 1, 3, 1];
        let mut desc = [0; 60];
        for (value, out) in fields.into_iter().zip(desc.as_chunks_mut::<4>().0) {
            *out = value.to_le_bytes();
        }
        let booter = AdaSec2Booter::parse(&[0; 1024], &desc, &[0; 384]).unwrap();
        let mut sec2 = Sec2 {
            started: false,
            status: 0,
            scrubbing: false,
            riscv: true,
            bcr_valid: true,
            wpr_hi: 0,
            clears_wpr: false,
            writes: Vec::new(),
        };
        assert_eq!(
            booter.execute_load(&mut sec2, 0x200000, 0x12_3456_7000, 0x196, || false, 2),
            Ok(())
        );
        assert_eq!(
            sec2.writes,
            [
                (0x8403c0, 1),
                (0x8403c0, 0),
                (0x841668, 0),
                (0x840084, 0x196),
                (0x840624, 0x80),
                (0x84010c, 0),
                (0x840600, 5),
                (0x840110, 0x2000),
                (0x840128, 0),
                (0x840114, 0),
                (0x84011c, 0x100),
                (0x840118, 0x614),
                (0x840110, 0x2002),
                (0x840128, 0),
                (0x840114, 0),
                (0x84011c, 0),
                (0x840118, 0x600),
                (0x840114, 0x100),
                (0x84011c, 0x100),
                (0x840118, 0x600),
                (0x841210, 16),
                (0x84119c, 1),
                (0x841198, 3),
                (0x841180, 1),
                (0x840104, 0x100),
                (0x840040, 0x3456_7000),
                (0x840044, 0x12),
                (0x840100, 2),
            ]
        );
        sec2.started = false;
        sec2.status = 1;
        assert_eq!(
            booter.execute_load(&mut sec2, 0x200000, 0x1000, 0x196, || false, 2),
            Err(NvStatus(0xffff))
        );
        sec2.writes.clear();
        sec2.started = false;
        sec2.scrubbing = true;
        assert_eq!(
            booter.execute_load(&mut sec2, 0x200000, 0x1000, 0x196, || false, 2),
            Err(NvStatus(0x65)),
        );
        assert_eq!(sec2.writes, [(0x8403c0, 1), (0x8403c0, 0)]);

        sec2.writes.clear();
        sec2.scrubbing = false;
        sec2.bcr_valid = false;
        assert_eq!(
            booter.execute_load(&mut sec2, 0x200000, 0x1000, 0x196, || false, 2),
            Err(NvStatus(0x65)),
        );
        assert_eq!(sec2.writes, [(0x8403c0, 1), (0x8403c0, 0), (0x841668, 0)]);
        let unload = booter.staged_load(0x200000).unwrap();
        sec2.writes.clear();
        sec2.started = false;
        sec2.riscv = false;
        sec2.status = 0;
        assert_eq!(unload.unload_wpr2(&mut sec2, 0x196, || false, 2), Ok(()));
        assert!(sec2.writes.is_empty());

        sec2.wpr_hi = 0xbadf_0000;
        assert_eq!(
            unload.unload_wpr2(&mut sec2, 0x196, || false, 2),
            Err(NvStatus(0xffff))
        );
        assert!(sec2.writes.is_empty());

        for clears_wpr in [true, false] {
            sec2.writes.clear();
            sec2.started = false;
            sec2.wpr_hi = 0x20;
            sec2.clears_wpr = clears_wpr;
            let expected = if clears_wpr {
                Ok(())
            } else {
                Err(NvStatus(0xffff))
            };
            assert_eq!(unload.unload_wpr2(&mut sec2, 0x196, || false, 2), expected);
            assert!(sec2.writes.contains(&(0x840040, 0xff)));
            assert!(sec2.writes.contains(&(0x840044, 0xff)));
        }
    }

    fn build_fake_gsp_elf() -> Vec<u8> {
        let fwimage = b"GSP_IMAGE_PAYLOAD";
        let fwver = b"580.178.04\0";
        let sig = [0xa5u8; 64];
        let shstrtab = b"\0.fwimage\0.fwversion\0.fwsignature_tu10x\0.shstrtab\0";

        let mut buf = vec![0u8; ELF64_EHDR_BYTES];
        buf[0..4].copy_from_slice(&ELF_MAGIC);
        buf[4] = ELFCLASS64;
        buf[5] = ELFDATA2LSB;
        buf[6] = 1;

        let off_img = buf.len();
        buf.extend_from_slice(fwimage);
        let off_ver = buf.len();
        buf.extend_from_slice(fwver);
        let off_sig = buf.len();
        buf.extend_from_slice(&sig);
        let off_str = buf.len();
        buf.extend_from_slice(shstrtab);

        let shoff = buf.len();
        buf[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
        buf[58..60].copy_from_slice(&(ELF64_SHDR_BYTES as u16).to_le_bytes());
        buf[60..62].copy_from_slice(&5u16.to_le_bytes()); // NULL + 4 sections
        buf[62..64].copy_from_slice(&4u16.to_le_bytes()); // shstrndx = 4

        let push_shdr = |buf: &mut Vec<u8>, name_off: u32, sh_type: u32, off: usize, sz: usize| {
            let mut h = [0u8; ELF64_SHDR_BYTES];
            h[0..4].copy_from_slice(&name_off.to_le_bytes());
            h[4..8].copy_from_slice(&sh_type.to_le_bytes());
            h[24..32].copy_from_slice(&(off as u64).to_le_bytes());
            h[32..40].copy_from_slice(&(sz as u64).to_le_bytes());
            buf.extend_from_slice(&h);
        };
        push_shdr(&mut buf, 0, 0, 0, 0);
        push_shdr(&mut buf, 1, 1, off_img, fwimage.len());
        push_shdr(&mut buf, 10, 1, off_ver, fwver.len());
        push_shdr(&mut buf, 21, 1, off_sig, sig.len());
        push_shdr(&mut buf, 40, 3, off_str, shstrtab.len());
        buf
    }

    #[test]
    fn parses_gsp_elf_and_extracts_sections() {
        let raw = build_fake_gsp_elf();
        let fw = GspFirmware::parse(&raw).unwrap();
        assert_eq!(fw.section_count(), 5);
        assert_eq!(fw.fwimage().unwrap(), b"GSP_IMAGE_PAYLOAD");
        assert_eq!(fw.fwversion().unwrap(), b"580.178.04\0");
        let tu102 = profile_for(0x16, 0x2).unwrap();
        assert_eq!(fw.signature_for(&tu102, false).unwrap(), &[0xa5u8; 64]);
        assert!(fw.signature_for(&tu102, true).is_none());
    }

    #[test]
    fn rejects_truncated_or_bad_magic_elf() {
        assert_eq!(GspFirmware::parse(&[0; 16]).unwrap_err(), Error::TooShort);
        assert_eq!(GspFirmware::parse(&[0; 64]).unwrap_err(), Error::BadMagic);
    }

    #[test]
    fn every_gsp_capable_chip_has_a_signature_section_name() {
        for chip in &hardware::CHIPS {
            if chip.architecture == 0 || chip.soc != 0 {
                continue;
            }
            let prof = profile_for(chip.architecture, chip.implementation).unwrap();
            assert_eq!(
                signature_section_name(&prof, false).is_some(),
                prof.gsp_supported
            );
        }
        let gh100 = profile_for(0x18, 0x0).unwrap();
        assert_eq!(
            signature_section_name(&gh100, true),
            Some(".fwsignature_cc_gh100")
        );
    }

    #[test]
    fn r620_sessions_cover_both_620_patch_releases() {
        use super::{
            accepted_fw_versions, firmware_filename_for_abi, firmware_filename_for_release,
            releases_for_abi, GspAbiVersion, GspFirmwareChipFamily, GspFwRelease,
            EXPECTED_FW_VERSION_620_73,
        };
        assert_eq!(
            releases_for_abi(GspAbiVersion::R620),
            &[GspFwRelease::V620_70_06, GspFwRelease::V620_73_04]
        );
        assert_eq!(
            releases_for_abi(GspAbiVersion::R580),
            &[GspFwRelease::V580_178_04]
        );
        assert_eq!(
            GspFwRelease::V620_73_04.fw_version(),
            EXPECTED_FW_VERSION_620_73
        );
        assert_eq!(GspFwRelease::V620_73_04.dir(), "620.73.04");
        // A GB20x (RTX 5050) workstation that ships only 620.73.04 still gets a path.
        assert_eq!(
            firmware_filename_for_release(GspFirmwareChipFamily::Gb20x, GspFwRelease::V620_73_04),
            Some("nvidia/620.73.04/gsp_ga10x.bin")
        );
        assert_eq!(
            firmware_filename_for_release(GspFirmwareChipFamily::Tu10x, GspFwRelease::V620_73_04),
            Some("nvidia/620.73.04/gsp_tu10x.bin")
        );
        // The default R620 path stays 620.70.06, so existing installs are unaffected.
        assert_eq!(
            firmware_filename_for_abi(GspFirmwareChipFamily::Gb20x, GspAbiVersion::R620),
            Some("nvidia/620.70.06/gsp_ga10x.bin")
        );
        assert!(accepted_fw_versions(GspAbiVersion::R620).contains(&EXPECTED_FW_VERSION_620_73));
        assert_eq!(accepted_fw_versions(GspAbiVersion::R580), &["580.178.04"]);
    }
}
