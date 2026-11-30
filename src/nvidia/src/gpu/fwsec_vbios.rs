//! Production FWSEC v3 extraction from the R620 kernel VBIOS image.
use super::{
    gsp_boot::{
        execute_ga102_hs_falcon_with_wait, patch_fwsec_frts, patch_fwsec_secure_boot,
        verify_frts_wpr2, verify_fwsec_secure_boot, Ga102FalconDma, Ga102FalconWait, Ga102HsFalcon,
    },
    registers::RegisterIo,
    rom::PROM_BASE,
    rom_bit,
};
use nv_rs_abi::NvStatus;

pub const ADA_PROM_BYTES: usize = 1024 * 1024;
const EROT_GRANT: u32 = 0x1400;
const EROT_VALID: u32 = 1 << 3;
const EROT_REQUEST: u32 = 1 << 4;
const EROT_ALLOW: u32 = 1 << 5;
const GSP_UCODE1_FUSE: u32 = 0x0082_41c0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FwsecPrepareError {
    InvalidCaptureSize,
    GrantTimeout,
    Register(NvStatus),
    InvalidVbios,
    InvalidFrtsImage,
}

fn acquire_eeprom(
    io: &mut impl RegisterIo,
    mut wait_for_retry: impl FnMut() -> bool,
) -> Result<(), FwsecPrepareError> {
    let grant = io.read32(EROT_GRANT).map_err(FwsecPrepareError::Register)?;
    if grant & EROT_VALID == 0 {
        return Ok(());
    }
    if io.read32(EROT_GRANT).map_err(FwsecPrepareError::Register)? & EROT_ALLOW != 0 {
        return Ok(());
    }
    io.write32(EROT_GRANT, grant | EROT_REQUEST)
        .map_err(FwsecPrepareError::Register)?;
    loop {
        if io.read32(EROT_GRANT).map_err(FwsecPrepareError::Register)? & EROT_ALLOW != 0 {
            return Ok(());
        }
        if !wait_for_retry() {
            return Err(FwsecPrepareError::GrantTimeout);
        }
    }
}

/// Captures the Ada PROM, then selects the signature and stages the signed
/// FRTS image. The caller supplies the EEPROM grant deadline and scratch
/// storage. It owns the GPU lease for the entire operation.
pub fn prepare_ada_fwsec<'a>(
    io: &mut impl RegisterIo,
    prom: &'a mut [u8],
    output: &mut [u8],
    frts_offset: u64,
    wait_for_retry: impl FnMut() -> bool,
) -> Result<FwsecV3<'a>, FwsecPrepareError> {
    let (fw, fuse_version) = capture_ada_fwsec(io, prom, wait_for_retry)?;
    fw.stage_frts(output, frts_offset, fuse_version)
        .ok_or(FwsecPrepareError::InvalidFrtsImage)?;
    Ok(fw)
}

/// Captures the firmware and fuse version once for both startup and shutdown.
pub fn capture_ada_fwsec<'a>(
    io: &mut impl RegisterIo,
    prom: &'a mut [u8],
    wait_for_retry: impl FnMut() -> bool,
) -> Result<(FwsecV3<'a>, u32), FwsecPrepareError> {
    if prom.is_empty() || prom.len() > ADA_PROM_BYTES || !prom.len().is_multiple_of(4) {
        return Err(FwsecPrepareError::InvalidCaptureSize);
    }
    acquire_eeprom(io, wait_for_retry)?;
    for (index, dword) in prom.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *dword = io
            .read32(PROM_BASE + index as u32 * 4)
            .map_err(FwsecPrepareError::Register)?
            .to_le_bytes();
    }
    let fw = parse_fwsec_from_prom(prom).ok_or(FwsecPrepareError::InvalidVbios)?;
    let fuse = match fw.ucode_id {
        id @ 1..=16 => io
            .read32(GSP_UCODE1_FUSE + 4 * (u32::from(id) - 1))
            .map_err(FwsecPrepareError::Register)?,
        _ => 0,
    };
    Ok((fw, u32::BITS - fuse.leading_zeros()))
}

#[derive(Clone, Copy)]
pub enum FwsecCommand {
    Frts { offset: u64 },
    SecureBoot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FwsecV3<'a> {
    pub image: &'a [u8],
    pub signatures: &'a [u8],
    pub imem_size: u32,
    pub imem_phys: u32,
    pub imem_virt: u32,
    pub dmem_size: u32,
    pub dmem_phys: u32,
    pub signature_dmem_offset: u32,
    pub interface_offset: u32,
    pub engine_mask: u16,
    pub ucode_id: u8,
    pub signature_count: u8,
    pub signature_versions: u16,
}

impl FwsecV3<'_> {
    /// Stages the FRTS command and the VBIOS signature for the fused firmware
    /// version. Discard the caller's scratch buffer if staging fails.
    pub fn stage_frts(&self, output: &mut [u8], frts_offset: u64, fuse_version: u32) -> Option<()> {
        self.stage(
            output,
            FwsecCommand::Frts {
                offset: frts_offset,
            },
            fuse_version,
        )
    }

    pub fn stage(&self, output: &mut [u8], command: FwsecCommand, fuse_version: u32) -> Option<()> {
        let version_bit = 1u16.checked_shl(fuse_version)?;
        if self.signature_versions & version_bit == 0 {
            return None;
        }
        let signature_index = (self.signature_versions & (version_bit - 1)).count_ones() as usize;
        let signature = bytes(
            self.signatures,
            signature_index * SIGNATURE_BYTES,
            SIGNATURE_BYTES,
        )?;
        let output = output.get_mut(..self.image.len())?;
        let start = self.imem_size as usize;
        let end = start.checked_add(self.dmem_size as usize)?;
        let signature_start = start.checked_add(self.signature_dmem_offset as usize)?;
        let signature_end = signature_start.checked_add(SIGNATURE_BYTES)?;
        if end > output.len() || signature_end > output.len() {
            return None;
        }
        for (dst, &src) in output.iter_mut().zip(self.image) {
            *dst = core::hint::black_box(src);
        }
        let dmem = &mut output[start..end];
        let interface = self.interface_offset as usize;
        match command {
            FwsecCommand::Frts { offset } => patch_fwsec_frts(dmem, interface, offset)?,
            FwsecCommand::SecureBoot => patch_fwsec_secure_boot(dmem, interface)?,
        }
        for (dst, &src) in output[signature_start..signature_end]
            .iter_mut()
            .zip(signature)
        {
            *dst = core::hint::black_box(src);
        }
        Some(())
    }
}

/// FWSEC execution parameters independent of the captured PROM bytes.
/// The DMA backing remains owned by the caller.
pub struct AdaFwsecDma {
    load: Ga102HsFalcon,
    command: FwsecCommand,
}

impl AdaFwsecDma {
    pub fn from_staged(
        fw: &FwsecV3<'_>,
        image_dma: u64,
        frts_offset: u64,
    ) -> Result<Self, NvStatus> {
        Self::from_staged_command(
            fw,
            image_dma,
            FwsecCommand::Frts {
                offset: frts_offset,
            },
        )
    }

    pub fn from_staged_command(
        fw: &FwsecV3<'_>,
        image_dma: u64,
        command: FwsecCommand,
    ) -> Result<Self, NvStatus> {
        const BLOCK: u32 = 256;
        let rounded = |size: u32| size.checked_add(BLOCK - 1).map(|v| v & !(BLOCK - 1));
        let imem_bytes = rounded(fw.imem_size).ok_or(NvStatus::INVALID_ARGUMENT)?;
        let dmem_bytes = rounded(fw.dmem_size).ok_or(NvStatus::INVALID_ARGUMENT)?;
        let invalid = NvStatus::INVALID_ARGUMENT;
        if !image_dma.is_multiple_of(u64::from(BLOCK))
            || !fw.imem_virt.is_multiple_of(BLOCK)
            || !fw.imem_phys.is_multiple_of(BLOCK)
            || !fw.dmem_phys.is_multiple_of(BLOCK)
            || imem_bytes == 0
            || dmem_bytes == 0
            || fw
                .imem_phys
                .checked_add(imem_bytes)
                .is_none_or(|end| end > 0x100_0000)
            || fw
                .dmem_phys
                .checked_add(dmem_bytes)
                .is_none_or(|end| end > 0x100_0000)
            || fw.imem_virt.checked_add(imem_bytes).is_none()
            || fw
                .imem_size
                .checked_add(dmem_bytes)
                .is_none_or(|end| end as usize > fw.image.len())
            || matches!(command, FwsecCommand::Frts { offset }
                if offset == 0 || !offset.is_multiple_of(4096) || offset >> 12 > u64::from(u32::MAX))
        {
            return Err(invalid);
        }
        let imem_dma = image_dma
            .checked_sub(u64::from(fw.imem_virt))
            .ok_or(invalid)?;
        let dmem_dma = image_dma
            .checked_add(u64::from(fw.imem_size))
            .ok_or(invalid)?;
        if !dmem_dma.is_multiple_of(u64::from(BLOCK))
            || dmem_dma
                .checked_add(u64::from(dmem_bytes))
                .is_none_or(|end| end > (1 << 49))
        {
            return Err(invalid);
        }

        Ok(Self {
            command,
            load: Ga102HsFalcon {
                imem: Ga102FalconDma {
                    source: imem_dma,
                    destination: fw.imem_phys,
                    source_offset: fw.imem_virt,
                    bytes: imem_bytes,
                    secure_imem: true,
                },
                dmem: Ga102FalconDma {
                    source: dmem_dma,
                    destination: fw.dmem_phys,
                    source_offset: 0,
                    bytes: dmem_bytes,
                    secure_imem: false,
                },
                signature_dmem_offset: fw.signature_dmem_offset,
                engine_mask: fw.engine_mask.into(),
                ucode_id: fw.ucode_id.into(),
            },
        })
    }

    /// Runs FWSEC on a reset GSP Falcon. The caller keeps the buffer mapped
    /// and quiesces the engine before unmapping after a failure.
    pub fn execute(&self, io: &mut impl RegisterIo, poll_limit: u32) -> Result<(), NvStatus> {
        if poll_limit == 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        self.execute_with_wait(io, |_, attempt| attempt < poll_limit)
    }

    pub(super) fn execute_with_wait(
        &self,
        io: &mut impl RegisterIo,
        retry: impl FnMut(Ga102FalconWait, u32) -> bool,
    ) -> Result<(), NvStatus> {
        execute_ga102_hs_falcon_with_wait(io, 0x110000, self.load, None, retry)?;
        match self.command {
            FwsecCommand::Frts { offset } => verify_frts_wpr2(io, offset, true),
            FwsecCommand::SecureBoot => verify_fwsec_secure_boot(io),
        }
    }
}

pub fn execute_ada_fwsec_frts(
    io: &mut impl RegisterIo,
    fw: &FwsecV3<'_>,
    image_dma: u64,
    frts_offset: u64,
    poll_limit: u32,
) -> Result<(), NvStatus> {
    AdaFwsecDma::from_staged(fw, image_dma, frts_offset)?.execute(io, poll_limit)
}

const DESCRIPTOR_BYTES: usize = 44;
const SIGNATURE_BYTES: usize = 384;

fn bytes(rom: &[u8], offset: usize, len: usize) -> Option<&[u8]> {
    rom.get(offset..offset.checked_add(len)?)
}

fn word(data: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes(data, offset, 2)?.try_into().ok()?))
}

fn dword(data: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes(data, offset, 4)?.try_into().ok()?))
}

fn is_pci_rom(rom: &[u8], offset: usize) -> bool {
    matches!(word(rom, offset), Some(0xaa55 | 0x4e56 | 0xbb77))
}

fn pci_rom_offset(rom: &[u8]) -> Option<usize> {
    let offset = if is_pci_rom(rom, 0) {
        0
    } else {
        if bytes(rom, 0, 4)? != b"NVGI" {
            return None;
        }
        let format = dword(rom, 4)?;
        match (format >> 8) & 0xff {
            1 | 2 => dword(rom, ((format >> 16) & 0x7fff) as usize + 4)? as usize,
            3 => {
                let flash = dword(rom, 8)? & 0xfffff;
                let directory = (dword(rom, flash as usize)? as usize).checked_add(4096)?;
                if bytes(rom, directory, 4)? != b"RFRD" {
                    return None;
                }
                dword(rom, directory.checked_add(8)?)? as usize
            }
            _ => return None,
        }
    };
    (offset.is_multiple_of(4) && is_pci_rom(rom, offset)).then_some(offset)
}

fn pci_subimage(rom: &[u8], offset: usize) -> Option<(u8, usize, bool)> {
    let ptr = word(rom, offset.checked_add(0x18)?)? as usize;
    let pci = offset.checked_add(ptr)?;
    let header = bytes(rom, pci, 0x16)?;
    if !matches!(&header[..4], b"PCIR" | b"NPDS" | b"RGIS") {
        return None;
    }
    let image_blocks = word(header, 0x10)?;
    let mut blocks = image_blocks;
    let mut last = header[0x15] & 0x80 != 0;
    let extension = pci
        .checked_add(word(header, 0xa)? as usize)?
        .checked_add(15)?
        & !15;
    if bytes(rom, extension, 4)? == b"NPDE"
        && matches!(word(rom, extension.checked_add(4)?), Some(0x100 | 0x101))
    {
        let ext = bytes(rom, extension, 10)?;
        blocks = word(ext, 8)?;
        if word(ext, 6)? >= 11 {
            last = bytes(rom, extension, 11)?[10] & 0x80 != 0;
        } else if blocks < image_blocks {
            last = false;
        }
    }
    (blocks != 0).then_some((header[0x14], usize::from(blocks) * 512, last))
}

/// Extract the production FWSEC from a PROM snapshot, including optional IFR
/// and NVIDIA PCI data extensions. The snapshot starts at PROM address zero.
pub fn parse_fwsec_from_prom(prom: &[u8]) -> Option<FwsecV3<'_>> {
    let pci_start = pci_rom_offset(prom)?;
    let mut offset = pci_start;
    let mut base_len = None;
    let mut ext_offset = None;
    loop {
        let (code_type, size, last) = pci_subimage(prom, offset)?;
        match code_type {
            0x00 => {
                base_len.get_or_insert(size);
            }
            0xe0 if offset != pci_start => {
                ext_offset.get_or_insert(offset - pci_start);
            }
            _ => {}
        }
        offset = offset.checked_add(size)?;
        if offset > prom.len() {
            return None;
        }
        if last {
            break;
        }
    }
    let gap = match (base_len, ext_offset) {
        (Some(base), Some(extension)) => extension.checked_sub(base)?,
        _ => 0,
    };
    parse_production_fwsec_v3(&prom[pci_start..offset], gap)
}

fn parse_descriptor(rom: &[u8], offset: usize, len: usize) -> Option<FwsecV3<'_>> {
    let desc = bytes(rom, offset, len)?;
    let image_size = dword(desc, 4)?.checked_add(255)? & !255;
    let image = bytes(rom, offset.checked_add(len)?, image_size as usize)?;
    let imem_size = dword(desc, 20)?;
    let dmem_size = dword(desc, 32)?;
    let signature_dmem_offset = dword(desc, 8)?;
    let signatures = desc.get(DESCRIPTOR_BYTES..)?;
    let signature_count = desc[39];
    if imem_size >= image_size
        || imem_size.checked_add(dmem_size)? > image_size
        || (imem_size.checked_add(signature_dmem_offset)? as usize).checked_add(SIGNATURE_BYTES)?
            > image.len()
        || usize::from(signature_count) * SIGNATURE_BYTES > signatures.len()
    {
        return None;
    }
    Some(FwsecV3 {
        image,
        signatures,
        imem_size,
        imem_phys: dword(desc, 16)?,
        imem_virt: dword(desc, 24)?,
        dmem_size,
        dmem_phys: dword(desc, 28)?,
        signature_dmem_offset,
        interface_offset: dword(desc, 12)?,
        engine_mask: word(desc, 36)?,
        ucode_id: desc[38],
        signature_count,
        signature_versions: word(desc, 40)?,
    })
}

/// The expansion offset is the gap between the base ROM's length and the
/// start of the NVIDIA extension image, or zero if there is no extension.
/// BIT token pointers themselves are relative to the base ROM.
pub fn parse_production_fwsec_v3(rom: &[u8], expansion_offset: usize) -> Option<FwsecV3<'_>> {
    let bit = rom_bit::locate(rom, 0).ok()?;
    if bit.offset == 0 {
        return None;
    }
    let bit_offset = bit.offset as usize;
    let header = bytes(rom, bit_offset, 12)?;
    let header_len = usize::from(header[8]);
    let token_len = usize::from(header[9]);
    if header_len < header.len() || token_len < 6 {
        return None;
    }

    let token_format_len = if token_len < 8 { 6 } else { 8 };
    for index in 0..usize::from(header[10]) {
        let Some(token) = bytes(
            rom,
            bit_offset + header_len + index * token_len,
            token_format_len,
        ) else {
            continue;
        };
        if token[0] != b'p' || token[1] != 2 || word(token, 2)? < 4 {
            continue;
        }
        let data_offset = if token.len() == 8 {
            dword(token, 4)?
        } else {
            u32::from(word(token, 4)?)
        };
        let Some(table_offset) = dword(rom, data_offset as usize)
            .and_then(|offset| expansion_offset.checked_add(offset as usize))
        else {
            continue;
        };
        let Some(table) = bytes(rom, table_offset, 6) else {
            continue;
        };
        if table[0] != 1 || table[1] < 6 || table[2] < 6 {
            continue;
        }
        for index in 0..usize::from(table[3]) {
            let relative = usize::from(table[1]) + index * usize::from(table[2]);
            let Some(entry) = table_offset
                .checked_add(relative)
                .and_then(|offset| bytes(rom, offset, 6))
            else {
                continue;
            };
            if !matches!(entry[0], 0x05 | 0x85) {
                continue;
            }
            let Some(offset) = expansion_offset.checked_add(dword(entry, 2)? as usize) else {
                continue;
            };
            let Some(version) = dword(rom, offset) else {
                continue;
            };
            let size = (version >> 16) as usize;
            if version & 0xff01 == 0x0301
                && size >= DESCRIPTOR_BYTES
                && bytes(rom, offset, DESCRIPTOR_BYTES).is_some()
            {
                return parse_descriptor(rom, offset, size);
            }
            // The vendor selects the first supported descriptor. A V2
            // selection must never silently fall through to a later V3.
            if version & 0xff01 == 0x0201 && size >= 60 && bytes(rom, offset, 60).is_some() {
                return None;
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;

    const EXPANSION: usize = 0x200;
    const DESC: usize = EXPANSION + 0x80;
    const DESC_LEN: usize = DESCRIPTOR_BYTES + 2 * SIGNATURE_BYTES;

    fn put32(rom: &mut [u8], offset: usize, value: u32) {
        rom[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn fixture(wide: bool) -> [u8; 0x10000 + 8] {
        let mut rom = [0; 0x10000 + 8];
        let header = &mut rom[16..28];
        header[..6].copy_from_slice(b"\xff\xb8BIT\0");
        header[8..11].copy_from_slice(&[12, if wide { 8 } else { 6 }, 1]);
        header[11] = 0u8.wrapping_sub(header[..11].iter().copied().fold(0, u8::wrapping_add));
        rom[28..32].copy_from_slice(&[b'p', 2, 4, 0]);
        let data = if wide { 0x10004 } else { 0x40 };
        put32(&mut rom, 32, data as u32);
        put32(&mut rom, data, 0x20);
        rom[0x220..0x226].copy_from_slice(&[1, 6, 6, 2, 0, 0]);
        rom[0x226] = 0x45; // Debug entry must be skipped.
        rom[0x22c] = 0x85;
        put32(&mut rom, 0x22e, 0x80);
        for (index, value) in [
            ((DESC_LEN as u32) << 16) | 0x301,
            1025,
            0x200,
            0x40,
            0x400,
            256,
            0x800,
            0x200,
            1024,
        ]
        .into_iter()
        .enumerate()
        {
            put32(&mut rom, DESC + index * 4, value);
        }
        rom[DESC + 36..DESC + 42].copy_from_slice(&[0x04, 0, 9, 2, 0x14, 0]);
        rom[DESC + DESCRIPTOR_BYTES] = 0x5a;
        rom[DESC + DESCRIPTOR_BYTES + SIGNATURE_BYTES] = 0xab;
        rom[DESC + DESC_LEN] = 0xb7;
        rom
    }

    fn pci_image(rom: &mut [u8], start: usize, kind: u8, blocks: u8, last: bool) {
        rom[start..start + 2].copy_from_slice(&[0x55, 0xaa]);
        rom[start + 0x18] = 0x80;
        let header = &mut rom[start + 0x80..start + 0x96];
        header.fill(0);
        header[..4].copy_from_slice(b"PCIR");
        header[0xa] = 0x18;
        header[0x10] = blocks;
        header[0x14] = kind;
        header[0x15] = if last { 0x80 } else { 0 };
    }

    fn prom_fixture() -> [u8; 0x1200] {
        let mut rom = fixture(false);
        rom.copy_within(16..34, 0x100);
        rom[16..34].fill(0);
        rom.copy_within(0x220..4096, 0x620);
        put32(&mut rom, 0x40, 0x420);
        put32(&mut rom, 0x62e, 0x480);
        pci_image(&mut rom, 0, 0, 2, true);
        rom[0xa0..0xab].copy_from_slice(b"NPDE\x01\x01\x0b\x00\x01\x00\x00");
        pci_image(&mut rom, 0x200, 3, 1, false);
        pci_image(&mut rom, 0x400, 0xe0, 6, true);

        let mut prom = [0; 0x1200];
        prom[..4].copy_from_slice(b"NVGI");
        put32(&mut prom, 4, 0x0010_0200);
        put32(&mut prom, 0x14, 0x200);
        prom[0x200..].copy_from_slice(&rom[..0x1000]);
        prom
    }

    #[test]
    fn parses_fwsec_through_ifr_and_nvidia_pci_subimages() {
        let prom = prom_fixture();
        let fw = parse_fwsec_from_prom(&prom).unwrap();
        assert_eq!(fw.image[0], 0xb7);
        assert_eq!(fw.signatures[0], 0x5a);
        assert!(parse_fwsec_from_prom(&prom[..prom.len() - 1]).is_none());
        assert!(parse_fwsec_from_prom(&[0; 12]).is_none());
    }

    struct MockProm<'a> {
        prom: &'a [u8],
        grants: &'a [u32],
        grant_reads: usize,
        request: Option<u32>,
        prom_reads: usize,
        fuse_reads: usize,
    }

    impl RegisterIo for MockProm<'_> {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            match offset {
                EROT_GRANT => {
                    let value = self.grants[self.grant_reads];
                    self.grant_reads += 1;
                    Ok(value)
                }
                PROM_BASE..0x0040_0000 => {
                    if self.grants[0] & EROT_VALID != 0 {
                        assert_ne!(self.grants[self.grant_reads - 1] & EROT_ALLOW, 0);
                    }
                    self.prom_reads += 1;
                    dword(self.prom, (offset - PROM_BASE) as usize)
                        .ok_or(NvStatus::INVALID_ARGUMENT)
                }
                offset if offset == GSP_UCODE1_FUSE + 8 * 4 => {
                    self.fuse_reads += 1;
                    Ok(0b1000)
                }
                _ => panic!("unexpected read {offset:#x}"),
            }
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            assert_eq!(offset, EROT_GRANT);
            assert_eq!(self.request.replace(value), None);
            Ok(())
        }
    }

    #[test]
    fn ada_fwsec_preparation_reads_prom_after_grant_and_patches_fused_signature() {
        let mut rom = prom_fixture();
        let dmem = 0x200 + DESC + 0x400 + DESC_LEN + 256;
        rom[dmem + 0x40..dmem + 0x44].copy_from_slice(&[1, 4, 8, 2]);
        put32(&mut rom, dmem + 0x4c, 4);
        put32(&mut rom, dmem + 0x50, 0x60);
        put32(&mut rom, dmem + 0x68, 0x180);
        put32(&mut rom, dmem + 0x6c, 48);

        for (grants, expected_request) in [
            (&[0][..], None),
            (&[EROT_VALID, EROT_ALLOW][..], None),
            (
                &[EROT_VALID | 1, 0, 0, EROT_ALLOW][..],
                Some(EROT_VALID | EROT_REQUEST | 1),
            ),
        ] {
            let mut io = MockProm {
                prom: &rom,
                grants,
                grant_reads: 0,
                request: None,
                prom_reads: 0,
                fuse_reads: 0,
            };
            let mut capture = [0; 0x1200];
            let mut image = [0; 1280];
            let fw =
                prepare_ada_fwsec(&mut io, &mut capture, &mut image, 0x10_0000, || true).unwrap();
            assert_eq!(fw.ucode_id, 9);
            assert_eq!(io.request, expected_request);
            assert_eq!(io.prom_reads, rom.len() / 4);
            assert_eq!(io.fuse_reads, 1);
            assert_eq!(image[256 + 0x200], 0xab);
            assert_eq!(dword(&image, 256 + 0x180 + 32), Some(0x100));
        }
    }

    #[test]
    fn executes_fwsec_dma_pkc_start_and_checks_frts_result() {
        struct Falcon {
            started: bool,
            halted: bool,
            frts_error: u32,
            sb_results: [u32; 3],
            sb_reads: usize,
            writes: std::vec::Vec<(u32, u32)>,
        }

        impl RegisterIo for Falcon {
            fn read32(&mut self, address: u32) -> Result<u32, NvStatus> {
                if matches!(address, 0x118128 | 0x118234 | 0x1454) {
                    assert!(self.started && self.halted);
                    assert_eq!(address, [0x118128, 0x118234, 0x1454][self.sb_reads]);
                    let result = self.sb_results[self.sb_reads];
                    self.sb_reads += 1;
                    return Ok(result);
                }
                Ok(match address {
                    0x110624 => 2,
                    0x110600 => 0x1f,
                    0x110118 => 2,
                    0x110100 => 0x40 | if self.started && self.halted { 0x10 } else { 0 },
                    0x1438 if self.started && self.halted => self.frts_error,
                    0x1fa828 if self.started && self.halted => 0x20,
                    0x1fa824 if self.started && self.halted => 0x1000,
                    _ => panic!("unexpected read {address:#x}"),
                })
            }

            fn write32(&mut self, address: u32, value: u32) -> Result<(), NvStatus> {
                self.writes.push((address, value));
                self.started |= (address, value) == (0x110130, 2);
                Ok(())
            }
        }

        let rom = fixture(false);
        let fw = parse_production_fwsec_v3(&rom, EXPANSION).unwrap();
        let mut falcon = Falcon {
            started: false,
            halted: true,
            frts_error: 0,
            sb_results: [0; 3],
            sb_reads: 0,
            writes: std::vec::Vec::new(),
        };
        assert_eq!(
            execute_ada_fwsec_frts(&mut falcon, &fw, 0x200_0000, 0x10_0000, 2),
            Ok(())
        );
        assert_eq!(
            falcon.writes,
            [
                (0x110624, 0x82),
                (0x11010c, 0),
                (0x110600, 0x1d),
                (0x110110, 0x1fff8),
                (0x110128, 0),
                (0x110114, 0x400),
                (0x11011c, 0x800),
                (0x110118, 0x614),
                (0x110110, 0x20001),
                (0x110128, 0),
                (0x110114, 0x200),
                (0x11011c, 0),
                (0x110118, 0x600),
                (0x110114, 0x300),
                (0x11011c, 0x100),
                (0x110118, 0x600),
                (0x110114, 0x400),
                (0x11011c, 0x200),
                (0x110118, 0x600),
                (0x110114, 0x500),
                (0x11011c, 0x300),
                (0x110118, 0x600),
                (0x111210, 0x200),
                (0x11119c, 4),
                (0x111198, 9),
                (0x111180, 1),
                (0x110104, 0x800),
                (0x110130, 2),
            ]
        );

        falcon.started = false;
        falcon.frts_error = 1 << 16;
        assert_eq!(
            execute_ada_fwsec_frts(&mut falcon, &fw, 0x200_0000, 0x10_0000, 2),
            Err(NvStatus(0xffff))
        );
        falcon.started = false;
        falcon.halted = false;
        assert_eq!(
            execute_ada_fwsec_frts(&mut falcon, &fw, 0x200_0000, 0x10_0000, 2),
            Err(NvStatus(0x65))
        );
        falcon.writes.clear();
        assert_eq!(
            execute_ada_fwsec_frts(&mut falcon, &fw, 0x100, 0x10_0000, 2),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert!(falcon.writes.is_empty());

        let sb =
            AdaFwsecDma::from_staged_command(&fw, 0x200_0000, FwsecCommand::SecureBoot).unwrap();
        falcon.halted = true;
        for (registers, reads, success) in [
            ([0x11, 0xa5ff, 0xffff_0000], 3, true),
            ([0x10, 0xff, 0], 1, false),
            ([1, 0xfe, 0], 2, false),
            ([1, 0xff, 1], 3, false),
        ] {
            falcon.started = false;
            falcon.sb_results = registers;
            falcon.sb_reads = 0;
            assert_eq!(
                sb.execute(&mut falcon, 2),
                if success {
                    Ok(())
                } else {
                    Err(NvStatus(0xffff))
                }
            );
            assert_eq!(falcon.sb_reads, reads);
        }
    }

    #[test]
    fn grant_timeout_stops_before_prom_or_fuse_access() {
        let mut io = MockProm {
            prom: &[],
            grants: &[EROT_VALID, 0, 0],
            grant_reads: 0,
            request: None,
            prom_reads: 0,
            fuse_reads: 0,
        };
        assert_eq!(
            prepare_ada_fwsec(&mut io, &mut [0; 4], &mut [], 0x10_0000, || false),
            Err(FwsecPrepareError::GrantTimeout)
        );
        assert_eq!(io.request, Some(EROT_VALID | EROT_REQUEST));
        assert_eq!((io.prom_reads, io.fuse_reads), (0, 0));
    }

    #[test]
    fn reads_both_bit_token_lengths_and_separates_payload_from_signatures() {
        for wide in [false, true] {
            let rom = fixture(wide);
            let fw = parse_production_fwsec_v3(&rom, EXPANSION).unwrap();
            assert_eq!(fw.image.len(), 1280);
            assert_eq!(fw.image[0], 0xb7);
            assert_eq!(fw.signatures.len(), 768);
            assert_eq!(fw.signatures[0], 0x5a);
            assert_eq!(
                (fw.imem_phys, fw.imem_virt, fw.imem_size),
                (0x400, 0x800, 256)
            );
            assert_eq!(
                (fw.dmem_phys, fw.dmem_size, fw.signature_dmem_offset),
                (0x200, 1024, 0x200)
            );
            assert_eq!(
                (fw.interface_offset, fw.engine_mask, fw.ucode_id),
                (0x40, 4, 9)
            );
            assert_eq!((fw.signature_count, fw.signature_versions), (2, 0x14));
        }
    }

    #[test]
    fn stages_frts_in_the_parsed_firmware_dmem() {
        let mut rom = fixture(false);
        let image = DESC + DESC_LEN;
        let dmem = image + 256;
        rom[dmem + 0x40..dmem + 0x44].copy_from_slice(&[1, 4, 8, 2]);
        put32(&mut rom, dmem + 0x4c, 4);
        put32(&mut rom, dmem + 0x50, 0x60);
        put32(&mut rom, dmem + 0x68, 0x180);
        put32(&mut rom, dmem + 0x6c, 48);

        let fw = parse_production_fwsec_v3(&rom, EXPANSION).unwrap();
        let mut staged = [0; 1280];
        assert_eq!(fw.stage_frts(&mut staged, 0x10_0000, 4), Some(()));
        assert_eq!(&staged[..256], &rom[image..dmem]);
        assert_eq!(dword(&staged, 256 + 0x60 + 44), Some(0x15));
        assert_eq!(dword(&staged, 256 + 0x180 + 32), Some(0x100));
        assert_eq!(staged[256 + 0x200], 0xab);
        assert_eq!(fw.stage_frts(&mut staged, 0x10_0000, 2), Some(()));
        assert_eq!(staged[256 + 0x200], 0x5a);
        assert!(fw.stage_frts(&mut staged, 0x10_0000, 3).is_none());
        assert_eq!(dword(&rom, dmem + 0x60 + 44), Some(0));
        assert!(fw.stage_frts(&mut staged[..1279], 0x10_0000, 4).is_none());

        assert_eq!(fw.stage(&mut staged, FwsecCommand::SecureBoot, 4), Some(()));
        assert_eq!(dword(&staged, 256 + 0x60 + 44), Some(0x19));
        assert_eq!(
            &staged[256 + 0x180..256 + 0x1a0],
            &[
                1, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0
            ]
        );
        assert_eq!(staged[256 + 0x200], 0xab);
    }

    #[test]
    fn rejects_truncation_and_out_of_range_signature_data() {
        let mut rom = fixture(false);
        assert!(parse_production_fwsec_v3(&rom[..DESC + DESC_LEN + 1279], EXPANSION).is_none());
        assert!(parse_production_fwsec_v3(&rom, usize::MAX).is_none());
        rom[DESC + 39] = 3;
        assert!(parse_production_fwsec_v3(&rom, EXPANSION).is_none());
        rom[DESC + 39] = 2;
        put32(&mut rom, DESC + 8, u32::MAX);
        assert!(parse_production_fwsec_v3(&rom, EXPANSION).is_none());
    }
}
