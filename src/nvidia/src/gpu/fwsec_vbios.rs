//! Production FWSEC v3 extraction from the R620 kernel VBIOS image.
use super::{gsp_boot::patch_fwsec_frts, rom_bit};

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
        output.copy_from_slice(self.image);
        patch_fwsec_frts(
            &mut output[start..end],
            self.interface_offset as usize,
            frts_offset,
        )?;
        output[signature_start..signature_end].copy_from_slice(signature);
        Some(())
    }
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
