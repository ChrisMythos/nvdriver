//! R620 GSP_INIT system and static information, using its NVKV wire encoding.
use nv_rs_abi::NvStatus;

const INVALID: NvStatus = NvStatus::INVALID_ARGUMENT;

struct Writer<'a>(&'a mut [u8], usize);

impl Writer<'_> {
    fn word(&mut self, word: u64) -> Result<(), NvStatus> {
        let end = self.1 + 8;
        self.0
            .get_mut(self.1..end)
            .ok_or(NvStatus::INSUFFICIENT_RESOURCES)?
            .copy_from_slice(&core::hint::black_box(word).to_le_bytes());
        self.1 = end;
        Ok(())
    }

    fn instruction(&mut self, opcode: u8, key: u16, value: u32) -> Result<(), NvStatus> {
        self.word((u64::from(value) << 32) | (u64::from(opcode) << 28) | u64::from(key))
    }

    fn u32s(&mut self, key: u16, values: &[u32]) -> Result<(), NvStatus> {
        if let [value] = values {
            return self.instruction(0, key, *value);
        }
        self.instruction(1, key, values.len() as u32)?;
        for pair in values.chunks(2) {
            let low = u64::from(pair[0]);
            let high = u64::from(pair.get(1).copied().unwrap_or(0));
            self.word(low | (high << 32))?;
        }
        Ok(())
    }

    fn u64s(&mut self, key: u16, values: &[u64]) -> Result<(), NvStatus> {
        self.instruction(2, key, values.len() as u32)?;
        for &value in values {
            self.word(value)?;
        }
        Ok(())
    }

    fn string(&mut self, key: u16, value: &[u8]) -> Result<(), NvStatus> {
        let length = value.len().checked_add(1).ok_or(INVALID)?;
        self.instruction(3, key, u32::try_from(length).map_err(|_| INVALID)?)?;
        for chunk in value.chunks(8) {
            let mut word = [0u8; 8];
            for (dst, &src) in word.iter_mut().zip(chunk) {
                *dst = core::hint::black_box(src);
            }
            self.word(u64::from_le_bytes(word))?;
        }
        if value.len().is_multiple_of(8) {
            self.word(0)?;
        }
        Ok(())
    }
}

/// PCI fields of the R620 system-info request.
pub struct R620PciInfo {
    pub identity: [u32; 3],
    pub physical_addresses: [u64; 4],
    pub domain_bus_device: u64,
}

impl R620PciInfo {
    /// The instance window uses BAR2 when present, otherwise BAR0 PRAMIN.
    /// The discrete Linux attach path leaves the I/O physical address zero.
    pub fn from_linux_bars(
        identity: [u32; 3],
        bars: [u64; 3],
        domain_bus_device: u64,
    ) -> Option<Self> {
        let [bar0, bar1, bar2] = bars;
        if bar0 == 0 {
            return None;
        }
        let instance = if bar2 == 0 {
            bar0.checked_add(0x70_0000)?
        } else {
            bar2
        };
        Some(Self {
            identity,
            physical_addresses: [bar0, bar1, instance, 0],
            domain_bus_device,
        })
    }
}

/// Base R620 Linux PF system information. The caller obtains the host and
/// PCI values before constructing this record. Conditional ACPI, simulation
/// persona, registry and chipset records are outside this base encoding.
pub struct R620SystemInfo {
    pub pci: R620PciInfo,
    pub pci_config_mirror: [u32; 2],
    pub chipset_l1ss: u32,
    pub pcie_control_and_link: [u32; 3],
    pub pcie_atomics: u64,
    pub pcie_atomic_completer: u32,
    pub notify_op_dma: u64,
    pub console_bytes: u64,
    pub max_user_va: u64,
    pub host_page_bytes: u32,
    pub timeout_us: [u32; 3],
    pub hypervisor_and_virtual_config: [u32; 2],
    pub vf_count_and_offset: [u32; 2],
    pub vf_bar_addresses: [u64; 3],
    pub timer_offset_ns: u64,
    pub grid_build_csp: u32,
    pub flags: [u64; 4],
    pub driver_changelist: u32,
}

impl R620SystemInfo {
    pub fn encode_linux_x86_64(&self, out: &mut [u8]) -> Result<usize, NvStatus> {
        if self.notify_op_dma == 0 || !self.notify_op_dma.is_multiple_of(4096) {
            return Err(INVALID);
        }
        let mut kv = Writer(out, 0);
        kv.u32s(0x0001, &self.pci.identity)?;
        kv.u64s(0x1010, &self.pci.physical_addresses)?;
        kv.u64s(0x1020, &[self.pci.domain_bus_device])?;
        kv.u32s(0x0070, &[1])?; // x86-64
        kv.u32s(0x0071, &[1])?; // Unix
        kv.u32s(0x0010, &self.pci_config_mirror)?;
        kv.u32s(0x0031, &[self.chipset_l1ss])?;
        kv.u32s(0x0050, &self.pcie_control_and_link)?;
        kv.u64s(0x1030, &[self.pcie_atomics])?;
        kv.u32s(0x0020, &[self.pcie_atomic_completer])?;
        kv.u64s(0x1022, &[self.notify_op_dma])?;
        kv.u64s(0x1031, &[self.console_bytes, self.max_user_va])?;
        kv.u32s(0x0078, &[self.host_page_bytes])?;
        kv.u32s(0x00a0, &self.timeout_us)?;
        kv.u32s(0x0040, &self.hypervisor_and_virtual_config)?;
        kv.u32s(0x0080, &self.vf_count_and_offset)?;
        kv.u64s(0x1050, &self.vf_bar_addresses)?;
        kv.u64s(0x1040, &[self.timer_offset_ns])?;
        kv.u32s(0x0060, &[self.grid_build_csp])?;
        kv.u64s(0x1000, &self.flags)?;
        kv.string(0x1100, b"NVRM")?;
        kv.string(0x1101, b"620.70.06")?;
        kv.u32s(0x1102, &[self.driver_changelist])?;
        kv.u32s(0x1110, &[3])?; // unstable RPCs and events
        Ok(kv.1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value<'a> {
    U32(u32),
    U64(u64),
    Array { width: u8, bytes: &'a [u8] },
}

/// Visits all NVKV records, including array types used by the R620 static-info
/// response. Sequential opcodes call the visitor once per key.
pub fn decode_nvkv<'a>(
    mut input: &'a [u8],
    mut visit: impl FnMut(u16, u16, Value<'a>) -> Result<(), NvStatus>,
) -> Result<(), NvStatus> {
    if !input.len().is_multiple_of(8) {
        return Err(INVALID);
    }
    while let Some((raw, rest)) = input.split_first_chunk::<8>() {
        let instruction = u64::from_le_bytes(*raw);
        let key = instruction as u16;
        let index = ((instruction >> 16) & 0xfff) as u16;
        let opcode = ((instruction >> 28) & 0xf) as u8;
        let count = (instruction >> 32) as u32;
        if opcode == 0 {
            visit(index, key, Value::U32(count))?;
            input = rest;
            continue;
        }
        let width = match opcode {
            1 | 4 => 4usize,
            2 | 5 => 8,
            3 => 1,
            _ => return Err(INVALID),
        };
        let length = (count as usize).checked_mul(width).ok_or(INVALID)?;
        let padded = length.checked_add(7).ok_or(INVALID)? & !7;
        let data = rest.get(..length).ok_or(INVALID)?;
        input = rest.get(padded..).ok_or(INVALID)?;
        if opcode >= 3 {
            visit(
                index,
                key,
                Value::Array {
                    width: width as u8,
                    bytes: data,
                },
            )?;
            continue;
        }
        for (offset, value) in data.chunks_exact(width).enumerate() {
            let value = if width == 4 {
                Value::U32(u32::from_le_bytes(value.try_into().map_err(|_| INVALID)?))
            } else {
                Value::U64(u64::from_le_bytes(value.try_into().map_err(|_| INVALID)?))
            };
            let key = key
                .checked_add(u16::try_from(offset).map_err(|_| INVALID)?)
                .ok_or(INVALID)?;
            visit(index, key, value)?;
        }
    }
    Ok(())
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct R620StaticInfo<'a> {
    pub chip_sub_revision: Option<u8>,
    pub framebuffer_bytes: Option<u64>,
    pub gpu_name: Option<&'a [u8]>,
    pub gpu_gid_sha1: Option<[u8; 16]>,
    /// The CPU-side heap: the largest FB region of the static-info region table that GSP-RM
    /// reserves nothing in, as `(base, last)` bytes. See [`FbRegionScan`].
    pub fb_heap: Option<(u64, u64)>,
}

/// `NVGMC_SC_FB_REGION_{BASE,LIMIT,RESERVED}` (620.73.04 gmcapi_gsp_config.h): per-region
/// keys of the GSP static info, indexed by region (the NVKV 12-bit index).
const SC_FB_REGION_BASE: u16 = 0x1011;
const SC_FB_REGION_LIMIT: u16 = 0x1012;
const SC_FB_REGION_RESERVED: u16 = 0x1013;
/// `NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO_MAX_ENTRIES`.
const FB_REGION_MAX: u16 = 16;

/// `memmgrInitFbRegionsHal` on a GSP-RM client (mem_mgr_gsp_client.c, 620.73.04) applied to
/// the `fbRegionInfoParams` that GSP-RM hands over in its static info: a region with
/// `reserved != 0` is GSP-RM's (bRsvdRegion); the others form the heap CPU-RM's PMA manages.
/// This driver keeps one contiguous heap, so it takes the largest such region. Records of a
/// region arrive together (one SEQ64 run base/limit/reserved at the region's index); a
/// region is judged when the next region's records start or the table ends, and an absent
/// `reserved` key reads as 0. The runtime `FB_GET_FB_REGION_INFO` control cannot replace
/// this: GSP-RM answers it with its own ~29 MiB internal heap.
#[derive(Default)]
struct FbRegionScan {
    index: Option<u16>,
    base: Option<u64>,
    limit: Option<u64>,
    reserved: u64,
    best: Option<(u64, u64)>,
}

impl FbRegionScan {
    fn finish_region(&mut self) {
        if let (Some(base), Some(last)) = (self.base, self.limit)
            && self.reserved == 0
            && base <= last
            && self.best.is_none_or(|(best_base, best_last)| last - base > best_last - best_base)
        {
            self.best = Some((base, last));
        }
        self.index = None;
        self.base = None;
        self.limit = None;
        self.reserved = 0;
    }

    fn visit(&mut self, index: u16, key: u16, value: Value<'_>) -> Result<(), NvStatus> {
        if !matches!(key, SC_FB_REGION_BASE | SC_FB_REGION_LIMIT | SC_FB_REGION_RESERVED) {
            return Ok(());
        }
        let Value::U64(value) = value else {
            return Err(INVALID);
        };
        if index >= FB_REGION_MAX {
            return Err(INVALID);
        }
        if self.index != Some(index) {
            self.finish_region();
            self.index = Some(index);
        }
        match key {
            SC_FB_REGION_BASE => self.base = Some(value),
            SC_FB_REGION_LIMIT => self.limit = Some(value),
            _ => self.reserved = value,
        }
        Ok(())
    }
}

/// GPU identity retained by RM after the GSP_INIT response buffer is reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct R620GpuIdentity {
    name: [u8; 64],
    gid: [u8; 16],
    pub boot42: Option<u32>,
    pub chip_sub_revision: Option<u8>,
    /// The CPU-side heap from the static info (`R620StaticInfo::fb_heap`).
    pub fb_heap: Option<(u64, u64)>,
}

impl R620GpuIdentity {
    pub const fn empty() -> Self {
        Self {
            name: [0; 64],
            gid: [0; 16],
            boot42: None,
            chip_sub_revision: None,
            fb_heap: None,
        }
    }

    fn set(&mut self, name: &[u8], gid: [u8; 16]) {
        for (index, dst) in self.name.iter_mut().enumerate() {
            *dst = core::hint::black_box(name.get(index).copied().unwrap_or(0));
        }
        self.gid = gid;
    }

    pub fn set_static_info(&mut self, info: &R620StaticInfo<'_>) {
        let name = info
            .gpu_name
            .filter(|bytes| bytes.len() < self.name.len())
            .unwrap_or_default();
        self.set(name, info.gpu_gid_sha1.unwrap_or_default());
        self.chip_sub_revision = info.chip_sub_revision;
        self.fb_heap = info.fb_heap;
    }

    pub fn copy_from(&mut self, source: &Self) {
        self.set(source.name().unwrap_or_default(), source.gid);
        self.boot42 = source.boot42;
        self.chip_sub_revision = source.chip_sub_revision;
        self.fb_heap = source.fb_heap;
    }

    pub fn clear(&mut self) {
        self.set(&[], [0; 16]);
        self.boot42 = None;
        self.chip_sub_revision = None;
        self.fb_heap = None;
    }

    pub fn gid(&self) -> Option<[u8; 16]> {
        (self.gid != [0; 16]).then_some(self.gid)
    }

    pub fn name(&self) -> Option<&[u8]> {
        let len = self.name.iter().position(|&byte| byte == 0)?;
        (len != 0).then_some(&self.name[..len])
    }
}

impl<'a> R620StaticInfo<'a> {
    pub fn decode(input: &'a [u8]) -> Result<Self, NvStatus> {
        let mut facts = Self::default();
        let mut regions = FbRegionScan::default();
        decode_nvkv(input, |index, key, value| {
            regions.visit(index, key, value)?;
            if index == 0 {
                match (key, value) {
                    (0x0004, Value::U32(revision)) => {
                        facts.chip_sub_revision =
                            Some(u8::try_from(revision).map_err(|_| INVALID)?);
                    }
                    (0x1010, Value::U64(bytes)) => facts.framebuffer_bytes = Some(bytes),
                    (0x2000, Value::Array { width: 1, bytes }) => {
                        facts.gpu_name = Some(bytes.strip_suffix(&[0]).ok_or(INVALID)?);
                    }
                    (0x2002, Value::Array { width: 1, bytes }) => {
                        facts.gpu_gid_sha1 = Some(bytes.try_into().map_err(|_| INVALID)?);
                    }
                    (0x0004 | 0x1010 | 0x2000 | 0x2002, _) => return Err(INVALID),
                    _ => {}
                }
            }
            Ok(())
        })?;
        regions.finish_region();
        facts.fb_heap = regions.best;
        Ok(facts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_pci_info_uses_pramin_only_when_instance_bar_is_absent() {
        let pci = R620PciInfo::from_linux_bars([1, 2, 3], [0x8600_0000, 0, 0], 0x100).unwrap();
        assert_eq!(pci.physical_addresses, [0x8600_0000, 0, 0x8670_0000, 0]);
        assert!(R620PciInfo::from_linux_bars([1, 2, 3], [u64::MAX, 0, 0], 0).is_none());
    }

    #[test]
    fn system_info_encodes_pci_and_linux_fields_in_stock_order() {
        let facts = R620SystemInfo {
            pci: R620PciInfo::from_linux_bars(
                [0x288210de, 0x123410de, 0xa1],
                [0x8600_0000, 0x3_0000_0000, 0x3_1000_0000],
                0x100,
            )
            .unwrap(),
            pci_config_mirror: [0x88000, 0x1000],
            chipset_l1ss: 0,
            pcie_control_and_link: [0, 0, 0],
            pcie_atomics: 0x24,
            pcie_atomic_completer: 0,
            notify_op_dma: 0x4_0000_0000,
            console_bytes: 0,
            max_user_va: 0x7fff_ffff_ffff,
            host_page_bytes: 4096,
            timeout_us: [1, 2, 3],
            hypervisor_and_virtual_config: [0, 0],
            vf_count_and_offset: [0, 0],
            vf_bar_addresses: [0; 3],
            timer_offset_ns: 0,
            grid_build_csp: 0,
            flags: [0; 4],
            driver_changelist: 123,
        };
        let mut buffer = [0u8; 512];
        let bytes = facts.encode_linux_x86_64(&mut buffer).unwrap();
        let words = buffer.as_chunks::<8>().0;
        assert_eq!(
            core::array::from_fn(|i| u64::from_le_bytes(words[i])),
            [
                0x3_1000_0001,
                0x123410de_288210de,
                0xa1,
                0x4_2000_1010,
                0x8600_0000
            ]
        );
        let mut version = false;
        let mut pcie_atomics = false;
        let mut notify_op = false;
        decode_nvkv(&buffer[..bytes], |_, key, value| {
            if key == 0x1101 {
                assert_eq!(
                    value,
                    Value::Array {
                        width: 1,
                        bytes: b"620.70.06\0"
                    }
                );
                version = true;
            }
            if key == 0x1030 {
                assert_eq!(value, Value::U64(0x24));
                pcie_atomics = true;
            }
            if key == 0x1022 {
                assert_eq!(value, Value::U64(facts.notify_op_dma));
                notify_op = true;
            }
            Ok(())
        })
        .unwrap();
        assert!(version && pcie_atomics && notify_op);
        assert!(facts.encode_linux_x86_64(&mut buffer[..bytes - 1]).is_err());
    }

    /// NVKV instruction word: `count[63:32] | opcode[31:28] | index[27:16] | key[15:0]`.
    fn nvkv(count: u64, opcode: u64, index: u64, key: u64) -> u64 {
        (count << 32) | (opcode << 28) | (index << 16) | key
    }

    #[test]
    fn static_info_heap_is_the_largest_fb_region_gsp_reserves_nothing_in() {
        // FB_LENGTH plus region 0 in one SEQ64 run at index 0 (keys 0x1010..0x1013), then
        // region 1 (GSP carve-out, reserved) and region 2 (small, unreserved, no RESERVED
        // key at all): the heap is region 0, as `memmgrInitFbRegionsHal` would count it.
        let words = [
            nvkv(4, 2, 0, 0x1010),
            0x6_0000_0000,
            0x0020_0000,
            0x5_f47f_ffff,
            0,
            nvkv(3, 2, 1, 0x1011),
            0x5_f480_0000,
            0x5_ff3f_ffff,
            0xab_0000,
            nvkv(2, 2, 2, 0x1011),
            0x5_ff40_0000,
            0x5_ff4f_ffff,
        ];
        let mut input = [0u8; 96];
        for (word, output) in words.into_iter().zip(input.as_chunks_mut::<8>().0) {
            *output = word.to_le_bytes();
        }
        let facts = R620StaticInfo::decode(&input).unwrap();
        assert_eq!(facts.framebuffer_bytes, Some(0x6_0000_0000));
        assert_eq!(facts.fb_heap, Some((0x0020_0000, 0x5_f47f_ffff)));
        let mut identity = R620GpuIdentity::empty();
        identity.set_static_info(&facts);
        assert_eq!(identity.fb_heap, facts.fb_heap);

        // A region table without any unreserved region yields no heap.
        let reserved_only = [nvkv(3, 2, 0, 0x1011), 0x1000, 0x1fff, 0x1000];
        let mut input = [0u8; 32];
        for (word, output) in reserved_only.into_iter().zip(input.as_chunks_mut::<8>().0) {
            *output = word.to_le_bytes();
        }
        assert_eq!(R620StaticInfo::decode(&input).unwrap().fb_heap, None);

        // A region key that is not a 64-bit value is malformed.
        let bad = nvkv(0x1000, 0, 0, 0x1011).to_le_bytes();
        assert_eq!(R620StaticInfo::decode(&bad), Err(INVALID));
    }

    #[test]
    fn static_info_decodes_firmware_facts_and_rejects_truncated_array() {
        let words = [
            0x1_2000_1010u64,
            0x2_0000_0000,
            0x5_3000_2000,
            u64::from_le_bytes(*b"Ada!\0\0\0\0"),
            0x10_3000_2002,
            0x0123_4567_89ab_cdef,
            0x0123_4567_89ab_cdef,
        ];
        let mut input = [0; 56];
        for (word, output) in words.into_iter().zip(input.as_chunks_mut::<8>().0) {
            *output = word.to_le_bytes();
        }
        let facts = R620StaticInfo::decode(&input).unwrap();
        assert_eq!(facts.framebuffer_bytes, Some(0x2_0000_0000));
        assert_eq!(facts.gpu_name, Some(b"Ada!".as_slice()));
        assert_eq!(
            facts.gpu_gid_sha1.as_ref().map(<[u8; 16]>::as_slice),
            Some(&input[40..])
        );
        assert_eq!(R620StaticInfo::decode(&input[..48]), Err(INVALID));
    }
}
