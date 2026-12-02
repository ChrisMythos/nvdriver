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
    /// reserves nothing in, as `(base, last)` bytes. See [`fb_heap`].
    pub fb_heap: Option<(u64, u64)>,
    /// The whole NVKV stream [`Self::decode`] validated. The GSP-client facts are decoded from
    /// it on demand ([`Self::client_info`]) so this record stays small: it is returned by value
    /// through the boot, and a large move lowers to a `memcpy` call the module gate refuses.
    pub nvkv: &'a [u8],
}

/// `NVGMC_SC_INTERNAL_{CLIENT,DEVICE,SUBDEVICE}_HANDLE` (620.73.04 gmcapi_gsp_config.h:82-84).
const SC_INTERNAL_CLIENT_HANDLE: u16 = 0x0ff0;
const SC_INTERNAL_SUBDEVICE_HANDLE: u16 = 0x0ff2;
/// `NVGMC_SC_MISC_FEATURES` (gmcapi_gsp_config.h:98).
const SC_MISC_FEATURES: u16 = 0x1001;
/// `NVGMC_SC_BAR1_PDE_BASE` / `NVGMC_SC_BAR2_PDE_BASE` (gmcapi_gsp_config.h:134-135).
const SC_BAR1_PDE_BASE: u16 = 0x1020;
const SC_BAR2_PDE_BASE: u16 = 0x1021;
/// `NVGMC_SC_ENGINE_MASK` (gmcapi_gsp_config.h:129): per NVGMC engine type (the key index is
/// the first type), a 64-bit mask of the engine indices present.
const SC_ENGINE_MASK: u16 = 0x1100;
/// `NVGMC_SC_MISC_FEATURES_IS_SPLIT_VAS_BETWEEN_SERVER_CLIENT_RM` (7:7).
pub const MISC_FEATURES_SPLIT_VAS: u64 = 1 << 7;
/// `NVGPU_ENGINE_CAPS_MASK_ARRAY_MAX`: `(RM_ENGINE_TYPE_LAST - 1) / 32 + 1` with
/// `RM_ENGINE_TYPE_LAST` 0x54 (620.73.04 nvbitmask.h:35, gpu_engine_type.h:117).
pub const ENGINE_CAPS_WORDS: usize = 3;

/// The `GspStaticConfigInfo` fields CPU-RM's GSP-client layer keeps (`hInternalClient`,
/// `hInternalDevice`, `hInternalSubdevice`, `bar1PdeBase`, `bar2PdeBase`, the misc-feature bits,
/// `engineCaps`), as 620 sends them in its NVKV static info (`_kgspStaticInfoKeyHandler`,
/// kernel_gsp.c:9235-9372). With `fb_length`, the GID and the heap these are what the GA10x
/// kernel side reads from the 580 struct (`ga10x_gsp::StaticInfo`, [`Self::ga10x_static_info`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct R620ClientInfo {
    /// Internal client, device and subdevice handles; 0 when GSP-RM did not send one (stock
    /// starts from a zeroed `GspStaticConfigInfo`, kernel_gsp.c:9384).
    pub internal: [u32; 3],
    /// `engineCaps`: bit `t` set for every `RM_ENGINE_TYPE` `t` GSP-RM reported.
    pub engine_caps: [u32; ENGINE_CAPS_WORDS],
    pub bar1_pde_base: Option<u64>,
    pub bar2_pde_base: Option<u64>,
    /// `NVGMC_SC_MISC_FEATURES`; 0 when not sent.
    pub misc_features: u64,
}

/// `gpuGetRmEngineTypeFromGMCEngineId` (gpu_engine_type.c:241-249) over the normal entries of
/// `_NV_ENGINE_MAPPINGS` (gpu_engine_type.c:36-104): the `RM_ENGINE_TYPE` of NVGMC engine
/// `index` of NVGMC type `gmc_type` (gmcapi_engine_types.h:29-51), `None` for `RM_ENGINE_TYPE_NULL`.
pub const fn rm_engine_type_from_gmc(gmc_type: u32, index: u32) -> Option<u32> {
    match (gmc_type, index) {
        (0x01, 0..=7) => Some(0x01 + index),       // GR0..GR7
        (0x02, 0..=19) => Some(0x09 + index),      // COPY0..COPY19
        (0x03, 0..=7) => Some(0x1d + index),       // NVDEC0..NVDEC7
        (0x04, 0..=3) => Some(0x25 + index),       // NVENC0..NVENC3
        (0x05..=0x11, 0) => Some(0x24 + gmc_type), // VP 0x29 .. FBFLCN 0x35
        (0x12, 0..=7) => Some(0x36 + index),       // NVJPEG0..NVJPEG7
        (0x13, 0..=1) => Some(0x3e + index),       // OFA0, OFA1
        _ => None,
    }
}

/// `gpuGetRmEngineType` (gpu_engine_type.c:146-157) over `_NV_ENGINE_MAPPINGS` (gpu_engine_type.c:36-104,
/// normal and COMP_DECOMP_COPY entries): the `RM_ENGINE_TYPE` of client-facing `NV2080_ENGINE_TYPE` `t`
/// (cl2080_notification.h), `None` for NULL or a value past `NV2080_ENGINE_TYPE_LAST` (0x54). The two
/// numberings agree only for GR0..GR7 and COPY0..COPY9; NVDEC, NVENC, SW, SEC2, OFA and COPY10+ differ.
pub const fn rm_engine_type_from_nv2080(t: u32) -> Option<u32> {
    match t {
        0x01..=0x12 => Some(t),               // GR0..GR7, COPY0..COPY9
        0x13..=0x1d => Some(t - 0x13 + 0x1d), // NVDEC0..NVDEC7 (BSP), NVENC0..NVENC2 (MSENC)
        0x1e..=0x33 => Some(t - 0x1e + 0x29), // VP, ME, PPP, MPEG, SW, TSEC, VIC, MP, SEC2, HOST, DPU, PMU,
        //                                       FBFLCN, NVJPEG0..NVJPEG7, OFA0
        0x34..=0x3d => Some(t - 0x34 + 0x13), // COPY10..COPY19
        0x3e => Some(0x3f),                   // OFA1
        0x3f => Some(0x28),                   // NVENC3
        0x40..=0x53 => Some(t - 0x40 + 0x09), // COMP_DECOMP_COPY0..19 -> COPY0..COPY19
        _ => None,
    }
}

/// One value of a single-value key: index 0 and exactly one value of the key's type, else the
/// key is malformed (`_NVKV_VALIDATE_SINGLE_VALUE`, nvkv.h:501-506; a failed check makes
/// `_kgspStaticInfoKeyHandler` reject the whole static info). An IMM32 / SEQ32 entry or an
/// ARRAY32 of one value is a U32; a SEQ64 entry or an ARRAY64 of one value is a U64.
fn single_u32(index: u16, value: Value<'_>) -> Result<u32, NvStatus> {
    match (index, value) {
        (0, Value::U32(word)) => Ok(word),
        (0, Value::Array { width: 4, bytes }) => {
            Ok(u32::from_le_bytes(bytes.try_into().map_err(|_| INVALID)?))
        }
        _ => Err(INVALID),
    }
}

fn single_u64(index: u16, value: Value<'_>) -> Result<u64, NvStatus> {
    match (index, value) {
        (0, Value::U64(word)) => Ok(word),
        (0, Value::Array { width: 8, bytes }) => {
            Ok(u64::from_le_bytes(bytes.try_into().map_err(|_| INVALID)?))
        }
        _ => Err(INVALID),
    }
}

impl R620ClientInfo {
    pub const EMPTY: Self = Self {
        internal: [0; 3],
        engine_caps: [0; ENGINE_CAPS_WORDS],
        bar1_pde_base: None,
        bar2_pde_base: None,
        misc_features: 0,
    };

    /// The client facts of a static-info NVKV stream; other keys are ignored.
    pub fn decode(input: &[u8]) -> Result<Self, NvStatus> {
        let mut info = Self::EMPTY;
        decode_nvkv(input, |index, key, value| info.visit(index, key, value))?;
        Ok(info)
    }

    fn visit(&mut self, index: u16, key: u16, value: Value<'_>) -> Result<(), NvStatus> {
        match key {
            SC_INTERNAL_CLIENT_HANDLE..=SC_INTERNAL_SUBDEVICE_HANDLE => {
                self.internal[usize::from(key - SC_INTERNAL_CLIENT_HANDLE)] =
                    single_u32(index, value)?;
            }
            SC_MISC_FEATURES => self.misc_features = single_u64(index, value)?,
            SC_BAR1_PDE_BASE => self.bar1_pde_base = Some(single_u64(index, value)?),
            SC_BAR2_PDE_BASE => self.bar2_pde_base = Some(single_u64(index, value)?),
            SC_ENGINE_MASK => match value {
                // `NVKV_CASE(ENGINE_MASK)` takes any U64 value: the masks of `valueCount`
                // engine types starting at the key index (kernel_gsp.c:9351-9357).
                Value::U64(mask) => self.add_engine_mask(u32::from(index), mask),
                Value::Array { width: 8, bytes } => {
                    let mut gmc_type = u32::from(index);
                    for chunk in bytes.as_chunks::<8>().0 {
                        self.add_engine_mask(gmc_type, u64::from_le_bytes(*chunk));
                        gmc_type = gmc_type.saturating_add(1);
                    }
                }
                _ => return Err(INVALID),
            },
            _ => {}
        }
        Ok(())
    }

    /// `gpuGetRmEngineTypeCapsFromGMCEngineIdMasks` (gpu_engine_type.c:255-276) for one type.
    fn add_engine_mask(&mut self, gmc_type: u32, mask: u64) {
        for index in 0..64u32 {
            if mask >> index & 1 == 0 {
                continue;
            }
            if let Some(rm) = rm_engine_type_from_gmc(gmc_type, index) {
                self.engine_caps[(rm / 32) as usize] |= 1 << (rm % 32);
            }
        }
    }

    /// `bSplitVasBetweenServerClientRm` (kernel_gsp.c:9338).
    pub const fn split_vas(&self) -> bool {
        self.misc_features & MISC_FEATURES_SPLIT_VAS != 0
    }

    /// Whether `RM_ENGINE_TYPE` `engine` was reported (`NVGPU_GET_ENGINE_CAPS_MASK`).
    pub const fn has_engine(&self, engine: u32) -> bool {
        let word = (engine / 32) as usize;
        word < ENGINE_CAPS_WORDS && self.engine_caps[word] >> (engine % 32) & 1 != 0
    }

    /// The GA10x kernel side's static-info record for this R620 session: what the GA10x memory
    /// layer (`kernel/ga10x_mem.rs`) and object layer read from `GET_GSP_STATIC_INFO` on 580.
    /// The heap is the static-info region CPU-RM manages (`R620StaticInfo::fb_heap`); without
    /// one it is empty (base 0, limit 0), which the kernel-side split refuses. A missing BAR1
    /// root reads as 0 here: callers check [`Self::bar1_pde_base`] before using it.
    pub fn ga10x_static_info(
        &self,
        fb_length: u64,
        heap: Option<(u64, u64)>,
        uuid: Option<[u8; 16]>,
    ) -> super::ga10x_gsp::StaticInfo {
        let (heap_base, heap_limit) = heap.unwrap_or((0, 0));
        super::ga10x_gsp::StaticInfo {
            fb_length,
            bar1_pde: self.bar1_pde_base.unwrap_or(0),
            bar2_pde: self.bar2_pde_base.unwrap_or(0),
            split_vas: self.split_vas(),
            client: self.internal[0],
            device: self.internal[1],
            subdevice: self.internal[2],
            engine_caps: self.engine_caps,
            uuid,
            heap_base,
            heap_limit,
        }
    }
}

/// `NVGMC_SC_FB_REGION_{BASE,LIMIT,RESERVED}` (620.73.04 gmcapi_gsp_config.h): per-region
/// keys of the GSP static info, indexed by region (the NVKV 12-bit index).
const SC_FB_REGION_BASE: u16 = 0x1011;
const SC_FB_REGION_LIMIT: u16 = 0x1012;
const SC_FB_REGION_RESERVED: u16 = 0x1013;
/// `NVGMC_SC_FB_REGION_{PERFORMANCE,FLAGS,TAG}` (gmcapi_gsp_config.h:45-58): the region's 32-bit keys. Only logged
/// ([`fb_region_record`]); the heap choice reads base, limit and reserved, as `memmgrInitFbRegionsHal` does.
const SC_FB_REGION_PERFORMANCE: u16 = 0x0011;
const SC_FB_REGION_FLAGS: u16 = 0x0012;
const SC_FB_REGION_TAG: u16 = 0x0013;
/// `NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO_MAX_ENTRIES`.
pub const FB_REGION_MAX: u16 = 16;

/// One region of the static-info FB region table as GSP-RM sent it. A key GSP-RM did not send reads as 0. `flags` is
/// `NVGMC_SC_FB_REGION_FLAGS` (compression 0:0, ISO 1:1, protected 2:2), `tag` is `NVGMC_SC_FB_REGION_TAG` (1 GSP
/// carve-out, 2/3 CPU-RM reserved (heap), 4/5 GSP-RM reserved (heap); gmcapi_gsp_config.h:47-58).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FbRegionRecord {
    pub base: u64,
    pub limit: u64,
    pub reserved: u64,
    pub performance: u32,
    pub flags: u32,
    pub tag: u32,
}

/// Region `region` of the static-info FB region table, for the boot log: `None` when the table holds no record of it
/// (or `input` is malformed). Like [`fb_heap`], every record of the region in the whole table counts and a repeated
/// key keeps its last value.
pub fn fb_region_record(input: &[u8], region: u16) -> Option<FbRegionRecord> {
    let mut record = FbRegionRecord::default();
    let mut seen = false;
    decode_nvkv(input, |index, key, value| {
        if index != region {
            return Ok(());
        }
        match (key, value) {
            (SC_FB_REGION_BASE, Value::U64(v)) => record.base = v,
            (SC_FB_REGION_LIMIT, Value::U64(v)) => record.limit = v,
            (SC_FB_REGION_RESERVED, Value::U64(v)) => record.reserved = v,
            (SC_FB_REGION_PERFORMANCE, Value::U32(v)) => record.performance = v,
            (SC_FB_REGION_FLAGS, Value::U32(v)) => record.flags = v,
            (SC_FB_REGION_TAG, Value::U32(v)) => record.tag = v,
            _ => return Ok(()),
        }
        seen = true;
        Ok(())
    })
    .ok()?;
    seen.then_some(record)
}

/// `memmgrInitFbRegionsHal` on a GSP-RM client (mem_mgr_gsp_client.c, 620.73.04) applied to
/// the `fbRegionInfoParams` that GSP-RM hands over in its static info: a region with
/// `reserved != 0` is GSP-RM's (bRsvdRegion); the others form the heap CPU-RM's PMA manages.
/// This driver keeps one contiguous heap, so it takes the largest such region (the lowest
/// index on a tie). Records of a region usually arrive together (one SEQ64 run
/// base/limit/reserved at the region's index), but nothing requires it: each region is judged
/// from all of its records in the whole table (an absent `reserved` key reads as 0, a repeated
/// key keeps its last value), one scan per region so that no per-region table is needed. The
/// runtime `FB_GET_FB_REGION_INFO` control cannot replace this: GSP-RM answers it with its own
/// ~29 MiB internal heap. `input` is a table [`decode_nvkv`] accepts.
fn fb_heap(input: &[u8]) -> Option<(u64, u64)> {
    let mut best: Option<(u64, u64)> = None;
    for region in 0..FB_REGION_MAX {
        let (mut base, mut limit, mut reserved) = (None, None, 0);
        decode_nvkv(input, |index, key, value| {
            if let (true, Value::U64(value)) = (index == region, value) {
                match key {
                    SC_FB_REGION_BASE => base = Some(value),
                    SC_FB_REGION_LIMIT => limit = Some(value),
                    SC_FB_REGION_RESERVED => reserved = value,
                    _ => {}
                }
            }
            Ok(())
        })
        .ok()?;
        if let (Some(base), Some(last)) = (base, limit)
            && reserved == 0
            && base <= last
            && best.is_none_or(|(best_base, best_last)| last - base > best_last - best_base)
        {
            best = Some((base, last));
        }
    }
    best
}

/// The checks `decode` makes on a region record: a 64-bit value at a region index.
fn check_fb_region_record(index: u16, key: u16, value: Value<'_>) -> Result<(), NvStatus> {
    if !matches!(
        key,
        SC_FB_REGION_BASE | SC_FB_REGION_LIMIT | SC_FB_REGION_RESERVED
    ) {
        return Ok(());
    }
    if !matches!(value, Value::U64(_)) || index >= FB_REGION_MAX {
        return Err(INVALID);
    }
    Ok(())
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
    /// The part of that heap the RM API hands to clients (`0x40`): the GSP-client layer keeps
    /// the top of it for instance blocks, page tables and context buffers. `None` until the
    /// layer made that split; the whole heap is then the clients'.
    pub client_heap: Option<(u64, u64)>,
    /// The usermode (doorbell) window at BAR0 0x810000 (`NV_USERMODE`) instead of the VF registers stock maps
    /// (0xbb0000): the module's fallback, set when the identity is copied.
    pub usermode_legacy: bool,
}

impl R620GpuIdentity {
    pub const fn empty() -> Self {
        Self {
            name: [0; 64],
            gid: [0; 16],
            boot42: None,
            chip_sub_revision: None,
            fb_heap: None,
            client_heap: None,
            usermode_legacy: false,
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
        // A new session: its GSP-client layer makes its own split (or none).
        self.client_heap = None;
    }

    pub fn copy_from(&mut self, source: &Self) {
        self.set(source.name().unwrap_or_default(), source.gid);
        self.boot42 = source.boot42;
        self.chip_sub_revision = source.chip_sub_revision;
        self.fb_heap = source.fb_heap;
        self.client_heap = source.client_heap;
        self.usermode_legacy = source.usermode_legacy;
    }

    pub fn clear(&mut self) {
        self.set(&[], [0; 16]);
        self.boot42 = None;
        self.chip_sub_revision = None;
        self.fb_heap = None;
        self.client_heap = None;
        self.usermode_legacy = false;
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
        // The client keys are checked here as stock checks them, so a malformed one fails the
        // boot; their values are decoded again by `client_info`.
        let mut client = R620ClientInfo::EMPTY;
        decode_nvkv(input, |index, key, value| {
            check_fb_region_record(index, key, value)?;
            client.visit(index, key, value)?;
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
        facts.fb_heap = fb_heap(input);
        facts.nvkv = input;
        Ok(facts)
    }

    /// The GSP-client facts of this static info ([`R620ClientInfo`]). `decode` already checked
    /// their keys, so this cannot fail on a record `decode` accepted.
    pub fn client_info(&self) -> R620ClientInfo {
        R620ClientInfo::decode(self.nvkv).unwrap_or_default()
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

        // Records of one region need not be contiguous: region 0's RESERVED record after
        // region 1's records still takes the larger region 0 out of the choice.
        let interleaved = [
            nvkv(2, 2, 0, 0x1011),
            0x0020_0000,
            0x5_f47f_ffff,
            nvkv(2, 2, 1, 0x1011),
            0x5_ff40_0000,
            0x5_ff4f_ffff,
            nvkv(1, 2, 0, 0x1013),
            0xab_0000,
        ];
        let mut input = [0u8; 64];
        for (word, output) in interleaved.into_iter().zip(input.as_chunks_mut::<8>().0) {
            *output = word.to_le_bytes();
        }
        assert_eq!(
            R620StaticInfo::decode(&input).unwrap().fb_heap,
            Some((0x5_ff40_0000, 0x5_ff4f_ffff))
        );
        // A later RESERVED = 0 for the same region gives it back (the last value counts).
        let mut words = [0u64; 10];
        words[..8].copy_from_slice(&interleaved);
        words[8..].copy_from_slice(&[nvkv(1, 2, 0, 0x1013), 0]);
        let mut input = [0u8; 80];
        for (word, output) in words.into_iter().zip(input.as_chunks_mut::<8>().0) {
            *output = word.to_le_bytes();
        }
        assert_eq!(
            R620StaticInfo::decode(&input).unwrap().fb_heap,
            Some((0x0020_0000, 0x5_f47f_ffff))
        );

        // A region key that is not a 64-bit value is malformed.
        let bad = nvkv(0x1000, 0, 0, 0x1011).to_le_bytes();
        assert_eq!(R620StaticInfo::decode(&bad), Err(INVALID));
    }

    #[test]
    fn fb_region_records_are_read_back_whole_for_the_boot_log() {
        // region 0: base/limit/reserved as one SEQ64 run; region 1: base/limit, then PERFORMANCE/FLAGS/TAG as one
        // SEQ32 run (keys 0x0011..0x0013) and an inline FLAGS record that replaces the run's value
        let words = [
            nvkv(3, 2, 0, 0x1011),
            0x0020_0000,
            0x5_f47f_ffff,
            0,
            nvkv(2, 2, 1, 0x1011),
            0x5_f480_0000,
            0x5_ff3f_ffff,
            nvkv(3, 1, 1, 0x0011),
            0x0000_0004_0000_0007,
            0x0000_0001,
            nvkv(0x5, 0, 1, 0x0012),
        ];
        let mut input = [0u8; 88];
        for (word, output) in words.into_iter().zip(input.as_chunks_mut::<8>().0) {
            *output = word.to_le_bytes();
        }
        assert_eq!(
            fb_region_record(&input, 0),
            Some(FbRegionRecord {
                base: 0x0020_0000,
                limit: 0x5_f47f_ffff,
                ..FbRegionRecord::default()
            })
        );
        assert_eq!(
            fb_region_record(&input, 1),
            Some(FbRegionRecord {
                base: 0x5_f480_0000,
                limit: 0x5_ff3f_ffff,
                reserved: 0,
                performance: 7,
                flags: 5,
                tag: 1,
            })
        );
        assert_eq!(fb_region_record(&input, 2), None);
        // the heap choice is unchanged by the 32-bit keys
        assert_eq!(fb_heap(&input), Some((0x0020_0000, 0x5_f47f_ffff)));
        // a malformed table yields nothing
        assert_eq!(fb_region_record(&input[..20], 0), None);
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

    fn words_to_bytes<const N: usize>(words: [u64; N], out: &mut [u8]) -> usize {
        for (word, output) in words.into_iter().zip(out.as_chunks_mut::<8>().0) {
            *output = word.to_le_bytes();
        }
        8 * N
    }

    #[test]
    fn static_info_decodes_the_gsp_client_keys() {
        // As GSP-RM 620 can encode them: the three internal handles as one SEQ32 run, both BAR
        // roots as one SEQ64 run, MISC_FEATURES on its own, ENGINE_MASK once as an ARRAY64 of
        // two types starting at GR (index 1) and once as a SEQ64 entry at index SEC2 (0xd).
        let words = [
            nvkv(3, 1, 0, 0x0ff0),
            0xc1e0_0002_c1d0_0001, // client, device
            0x5c00_0003,           // subdevice (+ padding)
            nvkv(2, 2, 0, 0x1020),
            0x5_ff80_0000,
            0x5_ff90_0000,
            nvkv(1, 2, 0, 0x1001),
            MISC_FEATURES_SPLIT_VAS | 1,
            nvkv(2, 5, 1, 0x1100),
            0x1,  // GR0
            0x1f, // COPY0..COPY4
            nvkv(1, 2, 0xd, 0x1100),
            0x1, // SEC2
            nvkv(1, 2, 3, 0x1100),
            0x3, // NVDEC0, NVDEC1
            nvkv(3, 5, 0x12, 0x1100),
            0x1, // NVJPEG0
            0x1, // OFA0
            0x1, // type 0x14: no RM engine
        ];
        let mut input = [0u8; 8 * 19];
        let bytes = words_to_bytes(words, &mut input);
        let facts = R620StaticInfo::decode(&input[..bytes]).unwrap();
        assert_eq!(facts.nvkv.len(), bytes);
        let client = facts.client_info();
        assert_eq!(client.internal, [0xc1d0_0001, 0xc1e0_0002, 0x5c00_0003]);
        assert_eq!(client.bar1_pde_base, Some(0x5_ff80_0000));
        assert_eq!(client.bar2_pde_base, Some(0x5_ff90_0000));
        assert!(client.split_vas());
        // RM_ENGINE_TYPE: GR0 1, COPY0..4 9..0xd, NVDEC0/1 0x1d/0x1e, SEC2 0x31, NVJPEG0 0x36,
        // OFA0 0x3e.
        assert_eq!(client.engine_caps[0], (1 << 1) | (0x1f << 9) | (3 << 0x1d));
        assert_eq!(
            client.engine_caps[1],
            (1 << (0x31 - 32)) | (1 << (0x36 - 32)) | (1 << (0x3e - 32))
        );
        assert_eq!(client.engine_caps[2], 0);
        assert!(client.has_engine(0x0d) && !client.has_engine(0x0e) && !client.has_engine(0x60));

        // What the GA10x layer gets from it.
        let info = client.ga10x_static_info(
            0x6_0000_0000,
            Some((0x20_0000, 0x5_f47f_ffff)),
            Some([7; 16]),
        );
        assert_eq!(
            info,
            crate::gpu::ga10x_gsp::StaticInfo {
                fb_length: 0x6_0000_0000,
                bar1_pde: 0x5_ff80_0000,
                bar2_pde: 0x5_ff90_0000,
                split_vas: true,
                client: 0xc1d0_0001,
                device: 0xc1e0_0002,
                subdevice: 0x5c00_0003,
                engine_caps: client.engine_caps,
                uuid: Some([7; 16]),
                heap_base: 0x20_0000,
                heap_limit: 0x5_f47f_ffff,
            }
        );
        // Without the keys nothing is invented: no roots, no handles, no heap.
        let empty = R620ClientInfo::default().ga10x_static_info(0, None, None);
        assert_eq!(
            (
                empty.bar1_pde,
                empty.client,
                empty.heap_base,
                empty.heap_limit
            ),
            (0, 0, 0, 0)
        );
        assert_eq!(
            R620StaticInfo::decode(&[]).unwrap().client_info(),
            R620ClientInfo::EMPTY
        );
    }

    #[test]
    fn static_info_refuses_malformed_gsp_client_keys() {
        let mut input = [0u8; 16];
        // A handle at a non-zero index, a 32-bit BAR root, a 32-bit engine mask.
        for word in [
            nvkv(7, 0, 1, 0x0ff0),
            nvkv(7, 0, 0, 0x1020),
            nvkv(1, 0, 1, 0x1100),
        ] {
            input[..8].copy_from_slice(&word.to_le_bytes());
            assert_eq!(R620StaticInfo::decode(&input[..8]), Err(INVALID));
        }
        // An ARRAY64 of one value is a single 64-bit value (`_NVKV_VALIDATE_SINGLE_VALUE`).
        let bytes = words_to_bytes([nvkv(1, 5, 0, 0x1020), 0x4_0000_0000], &mut input);
        assert_eq!(
            R620StaticInfo::decode(&input[..bytes])
                .unwrap()
                .client_info()
                .bar1_pde_base,
            Some(0x4_0000_0000)
        );
        // An ARRAY64 of two values is not.
        let mut long = [0u8; 24];
        let bytes = words_to_bytes([nvkv(2, 5, 0, 0x1020), 1, 2], &mut long);
        assert_eq!(R620StaticInfo::decode(&long[..bytes]), Err(INVALID));
    }

    #[test]
    fn nv2080_engine_types_map_to_rm_engine_types_as_the_engine_table() {
        // (NV2080_ENGINE_TYPE, RM_ENGINE_TYPE) from cl2080_notification.h and gpu_engine_type.h
        let cases = [
            (0x00, None),       // NULL
            (0x01, Some(0x01)), // GR0
            (0x08, Some(0x08)), // GR7
            (0x09, Some(0x09)), // COPY0
            (0x0d, Some(0x0d)), // COPY4
            (0x12, Some(0x12)), // COPY9
            (0x13, Some(0x1d)), // NVDEC0 (BSP)
            (0x1a, Some(0x24)), // NVDEC7
            (0x1b, Some(0x25)), // NVENC0 (MSENC)
            (0x1c, Some(0x26)), // NVENC1
            (0x1d, Some(0x27)), // NVENC2
            (0x1e, Some(0x29)), // VP
            (0x22, Some(0x2d)), // SW
            (0x26, Some(0x31)), // SEC2
            (0x27, Some(0x32)), // HOST
            (0x2a, Some(0x35)), // FBFLCN
            (0x2b, Some(0x36)), // NVJPEG0 (NVJPG)
            (0x32, Some(0x3d)), // NVJPEG7
            (0x33, Some(0x3e)), // OFA0
            (0x34, Some(0x13)), // COPY10
            (0x3d, Some(0x1c)), // COPY19
            (0x3e, Some(0x3f)), // OFA1
            (0x3f, Some(0x28)), // NVENC3
            (0x40, Some(0x09)), // COMP_DECOMP_COPY0
            (0x53, Some(0x1c)), // COMP_DECOMP_COPY19
            (0x54, None),       // NV2080_ENGINE_TYPE_LAST
        ];
        for (nv2080, rm) in cases {
            assert_eq!(
                rm_engine_type_from_nv2080(nv2080),
                rm,
                "NV2080 engine type {nv2080:#x}"
            );
        }
        // The stock AD102 GET_ENGINES_V2 list (captures/stock-ad102, cuda-probe) in RM numbering.
        let stock = [0x01, 0x09, 0x0a, 0x0b, 0x0c, 0x13, 0x1c, 0x1d, 0x22, 0x33];
        let rm = stock.map(|t| rm_engine_type_from_nv2080(t).unwrap());
        assert_eq!(
            rm,
            [0x01, 0x09, 0x0a, 0x0b, 0x0c, 0x1d, 0x26, 0x27, 0x2d, 0x3e]
        );
        // Every NV2080 value maps back through the GMC table's RM numbering of the same engine.
        assert_eq!(
            rm_engine_type_from_nv2080(0x13),
            rm_engine_type_from_gmc(0x03, 0)
        );
        assert_eq!(
            rm_engine_type_from_nv2080(0x1b),
            rm_engine_type_from_gmc(0x04, 0)
        );
        assert_eq!(
            rm_engine_type_from_nv2080(0x26),
            rm_engine_type_from_gmc(0x0d, 0)
        );
        assert_eq!(
            rm_engine_type_from_nv2080(0x33),
            rm_engine_type_from_gmc(0x13, 0)
        );
        assert_eq!(
            rm_engine_type_from_nv2080(0x34),
            rm_engine_type_from_gmc(0x02, 10)
        );
    }

    #[test]
    fn gmc_engine_ids_map_to_rm_engine_types_as_the_engine_table() {
        let cases = [
            ((0x01, 0), Some(0x01)),
            ((0x01, 7), Some(0x08)),
            ((0x01, 8), None),
            ((0x02, 0), Some(0x09)),
            ((0x02, 19), Some(0x1c)),
            ((0x02, 20), None),
            ((0x03, 0), Some(0x1d)),
            ((0x03, 7), Some(0x24)),
            ((0x04, 0), Some(0x25)),
            ((0x04, 3), Some(0x28)),
            ((0x04, 4), None),
            ((0x05, 0), Some(0x29)), // VP
            ((0x09, 0), Some(0x2d)), // SW
            ((0x0d, 0), Some(0x31)), // SEC2
            ((0x0e, 0), Some(0x32)), // HOST
            ((0x11, 0), Some(0x35)), // FBFLCN
            ((0x11, 1), None),
            ((0x12, 0), Some(0x36)),
            ((0x12, 7), Some(0x3d)),
            ((0x13, 0), Some(0x3e)),
            ((0x13, 1), Some(0x3f)),
            ((0x13, 2), None),
            ((0x00, 0), None), // NONE
            ((0x14, 0), None),
        ];
        for ((gmc, index), rm) in cases {
            assert_eq!(
                rm_engine_type_from_gmc(gmc, index),
                rm,
                "type {gmc:#x} index {index}"
            );
        }
    }

    #[test]
    fn identity_client_heap_follows_the_session() {
        let mut identity = R620GpuIdentity::empty();
        identity.set_static_info(&R620StaticInfo {
            fb_heap: Some((0, 0x3fff_ffff)),
            ..Default::default()
        });
        identity.client_heap = Some((0, 0x1fff_ffff));
        let mut copy = R620GpuIdentity::empty();
        copy.copy_from(&identity);
        assert_eq!(copy.client_heap, Some((0, 0x1fff_ffff)));
        // A new session's static info drops the old split.
        identity.set_static_info(&R620StaticInfo::default());
        assert_eq!(identity.client_heap, None);
        copy.clear();
        assert_eq!(copy.client_heap, None);
    }
}
