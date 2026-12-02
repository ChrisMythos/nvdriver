//! GSP-RM WPR2 metadata (`GspFwWprMeta`) and LIBOS memory region boot arguments
//! (`LibosMemoryRegionInitArgument`) for Turing (TU10x), Ampere (GA10x), Ada (AD10x),
//! Hopper (GH100), and Blackwell (GB10x/GB20x).
//!
//! Layout and top-down WPR2 address math are verified directly against
//! `nv-kernel.o_binary` (580.178.04):
//! - `_nv041392rm` (`kgspInitWprMeta_TU102`: Turing / Ampere / Ada)
//! - `_nv041391rm` (`kgspInitWprMeta_GH100`: Hopper / Blackwell)

use nv_rs_abi::NvStatus;

pub const GSP_FW_WPR_META_MAGIC: u64 = 0xdc3a_ae21_371a_60b3;
pub const GSP_FW_WPR_META_REVISION: u64 = 1;
pub const GSP_FW_WPR_META_VERIFIED: u64 = 0xa0a0_a0a0_a0a0_a0a0;

pub const GSP_FW_WPR_META_FLAG_BOOST_CLOCKS: u8 = 1 << 0;
pub const GSP_FW_WPR_META_FLAG_SRIOV_ENABLED: u8 = 1 << 2;
/// 620.70.06 `GSP_FW_FLAGS_MULTI_GPU_NVLE_ENABLED` (`gsp_fw_wpr_meta.h:219`).
pub const GSP_FW_WPR_META_FLAG_MULTI_GPU_NVLE: u8 = 1 << 3;

/// Default VGA workspace reservation (1 MiB) when display is absent or unmapped (`_nv041392rm`).
pub const DEFAULT_VGA_WORKSPACE_SIZE: u64 = 0x10_0000;
/// Hopper/Blackwell VGA workspace reservation (128 KiB, `_nv041391rm` `puVar1[0x18] = 0x20000`).
pub const GH100_VGA_WORKSPACE_SIZE: u64 = 0x2_0000;
/// Fixed 1 MiB WPR2 metadata / alignment guard below `gsp_fw_heap_offset` (`_nv041392rm`).
pub const WPR2_META_GUARD_SIZE: u64 = 0x10_0000;

/// 256-byte `GspFwWprMeta` handoff structure shared between CPU-RM, Booter/FSP, and GSP-RM.
///
/// Field offsets match `puVar1[0..32]` in `_nv041392rm` and `_nv041391rm`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspFwWprMeta {
    pub magic: u64,                         // +0x00
    pub revision: u64,                      // +0x08
    pub sysmem_addr_of_radix3_elf: u64,     // +0x10
    pub size_of_radix3_elf: u64,            // +0x18
    pub sysmem_addr_of_bootloader: u64,     // +0x20
    pub size_of_bootloader: u64,            // +0x28
    pub bootloader_code_offset: u64,        // +0x30
    pub bootloader_data_offset: u64,        // +0x38
    pub bootloader_manifest_offset: u64,    // +0x40
    pub sysmem_addr_of_signature: u64,      // +0x48
    pub size_of_signature: u64,             // +0x50
    pub gsp_fw_rsvd_start: u64,             // +0x58
    pub non_wpr_heap_offset: u64,           // +0x60
    pub non_wpr_heap_size: u64,             // +0x68
    pub gsp_fw_wpr_start: u64,              // +0x70
    pub gsp_fw_heap_offset: u64,            // +0x78
    pub gsp_fw_heap_size: u64,              // +0x80
    pub gsp_fw_offset: u64,                 // +0x88
    pub boot_bin_offset: u64,               // +0x90
    pub frts_offset: u64,                   // +0x98
    pub frts_size: u64,                     // +0xa0
    pub gsp_fw_wpr_end: u64,                // +0xa8
    pub fb_size: u64,                       // +0xb0
    pub vga_workspace_offset: u64,          // +0xb8
    pub vga_workspace_size: u64,            // +0xc0
    pub boot_count: u64,                    // +0xc8
    pub partition_rpc_padding: [u32; 4],    // +0xd0
    pub sysmem_addr_of_crash_report: u64,   // +0xe0
    pub size_of_crash_report: u32,          // +0xe8
    pub ls_ucode_version: u32,              // +0xec
    pub gsp_fw_heap_vf_partition_count: u8, // +0xf0
    pub flags: u8,                          // +0xf1
    pub padding: [u8; 2],                   // +0xf2
    pub pmu_reserved_size: u32,             // +0xf4
    pub verified: u64,                      // +0xf8
}

const _: () = assert!(core::mem::size_of::<GspFwWprMeta>() == 256);

impl GspFwWprMeta {
    pub const fn zeroed() -> Self {
        Self {
            magic: 0,
            revision: 0,
            sysmem_addr_of_radix3_elf: 0,
            size_of_radix3_elf: 0,
            sysmem_addr_of_bootloader: 0,
            size_of_bootloader: 0,
            bootloader_code_offset: 0,
            bootloader_data_offset: 0,
            bootloader_manifest_offset: 0,
            sysmem_addr_of_signature: 0,
            size_of_signature: 0,
            gsp_fw_rsvd_start: 0,
            non_wpr_heap_offset: 0,
            non_wpr_heap_size: 0,
            gsp_fw_wpr_start: 0,
            gsp_fw_heap_offset: 0,
            gsp_fw_heap_size: 0,
            gsp_fw_offset: 0,
            boot_bin_offset: 0,
            frts_offset: 0,
            frts_size: 0,
            gsp_fw_wpr_end: 0,
            fb_size: 0,
            vga_workspace_offset: 0,
            vga_workspace_size: 0,
            boot_count: 0,
            partition_rpc_padding: [0; 4],
            sysmem_addr_of_crash_report: 0,
            size_of_crash_report: 0,
            ls_ucode_version: 0,
            gsp_fw_heap_vf_partition_count: 0,
            flags: 0,
            padding: [0; 2],
            pmu_reserved_size: 0,
            verified: 0,
        }
    }

    pub const fn is_verified(&self) -> bool {
        self.magic == GSP_FW_WPR_META_MAGIC
            && self.revision == GSP_FW_WPR_META_REVISION
            && self.verified == GSP_FW_WPR_META_VERIFIED
    }

    /// Reads 620.70.06 `pagingConfig` (`+0xf2..+0xf4`, `NV_REG_STR_RM_GSP_PAGING_CONFIG`).
    pub const fn paging_config(&self) -> u16 {
        u16::from_le_bytes(self.padding)
    }

    /// Sets 620.70.06 `pagingConfig` (`+0xf2..+0xf4`, `NV_REG_STR_RM_GSP_PAGING_CONFIG`).
    pub fn set_paging_config(&mut self, cfg: u16) {
        self.padding = cfg.to_le_bytes();
    }

    /// Serializes this 256-byte `GspFwWprMeta` in little-endian wire layout into `out`.
    pub fn write_le_bytes(&self, out: &mut [u8]) -> Option<usize> {
        if out.len() < 256 {
            return None;
        }
        let put64 = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        let put32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        put64(out, 0x00, self.magic);
        put64(out, 0x08, self.revision);
        put64(out, 0x10, self.sysmem_addr_of_radix3_elf);
        put64(out, 0x18, self.size_of_radix3_elf);
        put64(out, 0x20, self.sysmem_addr_of_bootloader);
        put64(out, 0x28, self.size_of_bootloader);
        put64(out, 0x30, self.bootloader_code_offset);
        put64(out, 0x38, self.bootloader_data_offset);
        put64(out, 0x40, self.bootloader_manifest_offset);
        put64(out, 0x48, self.sysmem_addr_of_signature);
        put64(out, 0x50, self.size_of_signature);
        put64(out, 0x58, self.gsp_fw_rsvd_start);
        put64(out, 0x60, self.non_wpr_heap_offset);
        put64(out, 0x68, self.non_wpr_heap_size);
        put64(out, 0x70, self.gsp_fw_wpr_start);
        put64(out, 0x78, self.gsp_fw_heap_offset);
        put64(out, 0x80, self.gsp_fw_heap_size);
        put64(out, 0x88, self.gsp_fw_offset);
        put64(out, 0x90, self.boot_bin_offset);
        put64(out, 0x98, self.frts_offset);
        put64(out, 0xa0, self.frts_size);
        put64(out, 0xa8, self.gsp_fw_wpr_end);
        put64(out, 0xb0, self.fb_size);
        put64(out, 0xb8, self.vga_workspace_offset);
        put64(out, 0xc0, self.vga_workspace_size);
        put64(out, 0xc8, self.boot_count);
        put32(out, 0xd0, self.partition_rpc_padding[0]);
        put32(out, 0xd4, self.partition_rpc_padding[1]);
        put32(out, 0xd8, self.partition_rpc_padding[2]);
        put32(out, 0xdc, self.partition_rpc_padding[3]);
        put64(out, 0xe0, self.sysmem_addr_of_crash_report);
        put32(out, 0xe8, self.size_of_crash_report);
        put32(out, 0xec, self.ls_ucode_version);
        out[0xf0] = self.gsp_fw_heap_vf_partition_count;
        out[0xf1] = self.flags;
        out[0xf2] = self.padding[0];
        out[0xf3] = self.padding[1];
        put32(out, 0xf4, self.pmu_reserved_size);
        put64(out, 0xf8, self.verified);
        Some(256)
    }
}

/// Inputs for computing Turing/Ampere/Ada WPR2 metadata (`_nv041392rm`).
#[derive(Clone, Copy, Debug)]
pub struct Tu102WprInputs {
    pub fb_size: u64,
    /// Optional VBIOS-reported VGA workspace base (if `None`, defaults to `fb_size - 1 MiB`).
    pub vga_workspace_offset: Option<u64>,
    /// Optional FB region cap below VGA workspace (from `MemoryManager + 0x328`).
    pub fb_cap_offset: Option<u64>,
    /// Reserved size above `gsp_fw_wpr_end` (`_nv041361rm`).
    pub top_reserved_size: u64,
    pub frts_size: u64,
    pub sysmem_addr_of_radix3_elf: u64,
    pub size_of_radix3_elf: u64,
    pub sysmem_addr_of_bootloader: u64,
    pub size_of_bootloader: u64,
    pub bootloader_code_offset: u64,
    pub bootloader_data_offset: u64,
    pub bootloader_manifest_offset: u64,
    pub sysmem_addr_of_signature: u64,
    pub size_of_signature: u64,
    pub non_wpr_heap_size: u64,
    pub gsp_fw_heap_size: u64,
    pub sysmem_addr_of_crash_report: u64,
    pub size_of_crash_report: u32,
    pub vgpu_host: bool,
    pub boost_clocks: bool,
}

/// Ada WPR placement inputs published by VBIOS Devinit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdaFramebufferBounds {
    pub usable_bytes: u64,
    pub mmu_lock: Option<(u64, u64)>,
}

/// Reads the GA102 usable-FB scratch used on Ada.
///
/// The MMU-locked range is deliberately not read. In the 620.73.04 HAL tables
/// (`g_mem_mgr_nvoc.c`), `memmgrReadMmuLock` is `memmgrReadMmuLock_GA100` only on GA100; every
/// other chip, AD102..AD107 included, gets `memmgrReadMmuLock_ccda6f`, which reports the lock
/// invalid without touching the registers. `kgspPopulateWprMeta_TU102` (the Ada HAL) therefore
/// ends WPR at the VGA workspace. Honouring the lock on Ada is wrong: after a reset an RTX 4090
/// reports a valid lock from 256 MiB, which put the whole WPR/GSP image below 256 MiB, made
/// GSP-RM claim 66 MiB..24563 MiB as its carve-out (static-info region tag GSP_CARVEOUT) and
/// left CPU-RM a 29 MiB heap.
pub fn read_ada_framebuffer_bounds(
    io: &mut impl super::registers::RegisterIo,
) -> Result<AdaFramebufferBounds, nv_rs_abi::NvStatus> {
    use nv_rs_abi::NvStatus;
    const USABLE_FB_SIZE_IN_MB: u32 = 0x1183a4;
    let usable_mb = io.read32(USABLE_FB_SIZE_IN_MB)?;
    if usable_mb == 0 || usable_mb >> 16 == 0xbadf || usable_mb == u32::MAX {
        return Err(NvStatus(0x55));
    }
    Ok(AdaFramebufferBounds {
        usable_bytes: u64::from(usable_mb) << 20,
        mmu_lock: None,
    })
}

/// Reads the VBIOS VGA workspace when the Ada display engine is present.
pub fn read_ada_vga_workspace(
    io: &mut impl super::registers::RegisterIo,
) -> Result<Option<u64>, nv_rs_abi::NvStatus> {
    use nv_rs_abi::NvStatus;
    const DISPLAY_FUSE: u32 = 0x820c04;
    const VGA_WORKSPACE: u32 = 0x625f04;
    let fuse = io.read32(DISPLAY_FUSE)?;
    if fuse >> 16 == 0xbadf || fuse == u32::MAX {
        return Err(NvStatus::INSUFFICIENT_RESOURCES);
    }
    if fuse & 1 != 0 {
        return Ok(None);
    }
    let value = io.read32(VGA_WORKSPACE)?;
    if value >> 16 == 0xbadf || value == u32::MAX {
        return Err(NvStatus::INSUFFICIENT_RESOURCES);
    }
    Ok((value & (1 << 3) != 0).then_some(u64::from(value >> 8) << 16))
}

/// Booter inputs for the initial Ada bare-metal boot.
pub struct AdaWprFirmware<'a> {
    pub radix3_dma: u64,
    pub firmware_bytes: u64,
    pub bootloader_dma: u64,
    pub bootloader_bytes: u64,
    pub bootloader: &'a super::gsp_image::AdaBootDescriptor,
    pub signature_dma: u64,
    pub signature_bytes: u64,
}

pub struct AdaWprPolicy {
    pub pmu_non_wpr_bytes: u64,
    pub scrubber_supported: bool,
    pub boost_clocks: bool,
    pub paging_config: u16,
}

/// Builds R620 WPR metadata for the first boot with the default bare-metal
/// heap policy. Boot retries and explicit heap overrides use a different policy.
#[inline(never)]
pub fn init_ada_r620_wpr(
    bounds: AdaFramebufferBounds,
    vga_workspace: Option<u64>,
    firmware: &AdaWprFirmware<'_>,
    policy: &AdaWprPolicy,
) -> Option<GspFwWprMeta> {
    const MIB: u64 = 1 << 20;
    if vga_workspace.is_some_and(|offset| offset > bounds.usable_bytes)
        || firmware.radix3_dma == 0
        || firmware.bootloader_dma == 0
        || firmware.signature_dma == 0
        || firmware.firmware_bytes == 0
        || firmware.bootloader_bytes == 0
        || firmware.signature_bytes == 0
    {
        return None;
    }
    let mut inputs = Tu102WprInputs {
        fb_size: bounds.usable_bytes,
        vga_workspace_offset: vga_workspace,
        fb_cap_offset: bounds.mmu_lock.map(|(low, _)| low),
        top_reserved_size: 0,
        frts_size: MIB,
        sysmem_addr_of_radix3_elf: firmware.radix3_dma,
        size_of_radix3_elf: firmware.firmware_bytes,
        sysmem_addr_of_bootloader: firmware.bootloader_dma,
        size_of_bootloader: firmware.bootloader_bytes,
        bootloader_code_offset: u64::from(firmware.bootloader.monitor_code_offset),
        bootloader_data_offset: u64::from(firmware.bootloader.monitor_data_offset),
        bootloader_manifest_offset: u64::from(firmware.bootloader.manifest_offset),
        sysmem_addr_of_signature: firmware.signature_dma,
        size_of_signature: firmware.signature_bytes,
        non_wpr_heap_size: MIB.checked_add(policy.pmu_non_wpr_bytes)?,
        gsp_fw_heap_size: 0,
        sysmem_addr_of_crash_report: 0,
        size_of_crash_report: 0,
        vgpu_host: false,
        boost_clocks: policy.boost_clocks,
    };
    let layout = init_wpr_meta_tu102(&inputs)?;
    let mem_gib = bounds.usable_bytes.div_ceil(1 << 30);
    let fb_scale = (mem_gib * (96 << 10)).next_multiple_of(MIB);
    // LibOS carveout, base RM, 2048 channels at 48 KiB, and ucode reclaim.
    let bare_metal = (7 + 8 + 96 + 55) * MIB + fb_scale;
    let cap = if policy.scrubber_supported {
        u64::MAX
    } else {
        let anterior = MIB + layout.non_wpr_heap_size;
        let posterior = bounds
            .usable_bytes
            .checked_sub(layout.gsp_fw_offset)?
            .next_multiple_of(MIB);
        (256 * MIB).checked_sub(anterior.checked_add(posterior)?)? & !(MIB - 1)
    };
    inputs.gsp_fw_heap_size = bare_metal.max(37 * MIB).min(cap);
    if inputs.gsp_fw_heap_size == 0 {
        return None;
    }
    let mut meta = init_wpr_meta_tu102(&inputs)?;
    meta.set_paging_config(policy.paging_config);
    Some(meta)
}

/// Exact Turing/Ampere/Ada top-down WPR2 layout calculation matching `_nv041392rm`.
pub fn init_wpr_meta_tu102(inp: &Tu102WprInputs) -> Option<GspFwWprMeta> {
    let mut m = GspFwWprMeta::zeroed();
    m.fb_size = inp.fb_size;

    let (vga_off, vga_sz) = match inp.vga_workspace_offset {
        Some(off) if off >= inp.fb_size.saturating_sub(DEFAULT_VGA_WORKSPACE_SIZE) => {
            (off, inp.fb_size.saturating_sub(off))
        }
        Some(_) => (
            inp.fb_size.checked_sub(GH100_VGA_WORKSPACE_SIZE)?,
            GH100_VGA_WORKSPACE_SIZE,
        ),
        None => (
            inp.fb_size.checked_sub(DEFAULT_VGA_WORKSPACE_SIZE)?,
            DEFAULT_VGA_WORKSPACE_SIZE,
        ),
    };
    m.vga_workspace_offset = vga_off;
    m.vga_workspace_size = vga_sz;

    let mut top = vga_off;
    if let Some(cap) = inp.fb_cap_offset
        && cap < top
    {
        top = cap;
    }

    // `_nv041392rm` exact downward alignment sequence:
    //   gspFwWprEnd    = (top - top_reserved_size) & !0x1_ffff       (128 KiB)
    //   frtsOffset     = gspFwWprEnd - frtsSize
    //   bootBinOffset  = (frtsOffset - sizeOfBootloader) & !0xfff    (4 KiB)
    //   gspFwOffset    = (bootBinOffset - sizeOfRadix3Elf) & !0xffff (64 KiB)
    //   nonWprHeapSize = (nonWprHeapSize + 0xf_ffff) & !0xf_ffff     (1 MiB up)
    //   gspFwHeapOffset= (gspFwOffset - gspFwHeapSize) & !0xf_ffff   (1 MiB)
    //   gspFwHeapSize  = (gspFwOffset - gspFwHeapOffset) & !0xf_ffff (1 MiB)
    //   gspFwWprStart  = gspFwHeapOffset - 0x10_0000
    //   nonWprHeapOff  = gspFwWprStart - nonWprHeapSize
    //   gspFwRsvdStart = nonWprHeapOff
    m.gsp_fw_wpr_end = top.checked_sub(inp.top_reserved_size)? & !0x1_ffff;
    m.frts_size = inp.frts_size;
    m.frts_offset = m.gsp_fw_wpr_end.checked_sub(inp.frts_size)?;

    m.size_of_bootloader = inp.size_of_bootloader;
    m.boot_bin_offset = m.frts_offset.checked_sub(inp.size_of_bootloader)? & !0xfff;

    m.size_of_radix3_elf = inp.size_of_radix3_elf;
    m.gsp_fw_offset = m.boot_bin_offset.checked_sub(inp.size_of_radix3_elf)? & !0xffff;

    let non_wpr_sz = inp.non_wpr_heap_size.checked_add(0xf_ffff)? & !0xf_ffff;
    m.non_wpr_heap_size = non_wpr_sz;

    m.gsp_fw_heap_offset = m.gsp_fw_offset.checked_sub(inp.gsp_fw_heap_size)? & !0xf_ffff;
    m.gsp_fw_heap_size = m.gsp_fw_offset.checked_sub(m.gsp_fw_heap_offset)? & !0xf_ffff;

    m.gsp_fw_wpr_start = m.gsp_fw_heap_offset.checked_sub(WPR2_META_GUARD_SIZE)?;
    m.non_wpr_heap_offset = m.gsp_fw_wpr_start.checked_sub(non_wpr_sz)?;
    m.gsp_fw_rsvd_start = m.non_wpr_heap_offset;

    m.sysmem_addr_of_radix3_elf = inp.sysmem_addr_of_radix3_elf;
    m.sysmem_addr_of_bootloader = inp.sysmem_addr_of_bootloader;
    m.bootloader_code_offset = inp.bootloader_code_offset;
    m.bootloader_data_offset = inp.bootloader_data_offset;
    m.bootloader_manifest_offset = inp.bootloader_manifest_offset;
    m.sysmem_addr_of_signature = inp.sysmem_addr_of_signature;
    m.size_of_signature = inp.size_of_signature;
    m.sysmem_addr_of_crash_report = inp.sysmem_addr_of_crash_report;
    m.size_of_crash_report = inp.size_of_crash_report;
    m.gsp_fw_heap_vf_partition_count = if inp.vgpu_host { 0x20 } else { 0 };
    if inp.boost_clocks {
        m.flags |= GSP_FW_WPR_META_FLAG_BOOST_CLOCKS;
    }

    m.revision = GSP_FW_WPR_META_REVISION;
    m.magic = GSP_FW_WPR_META_MAGIC;
    Some(m)
}

/// Inputs for Hopper/Blackwell FSP-booted WPR2 metadata (`_nv041391rm`).
#[derive(Clone, Copy, Debug)]
pub struct Gh100WprInputs {
    pub pmu_reserved_size: u32,
    pub sysmem_addr_of_radix3_elf: u64,
    pub size_of_radix3_elf: u64,
    pub sysmem_addr_of_bootloader: u64,
    pub size_of_bootloader: u64,
    pub bootloader_code_offset: u64,
    pub bootloader_data_offset: u64,
    pub bootloader_manifest_offset: u64,
    pub sysmem_addr_of_signature: u64,
    pub size_of_signature: u64,
    pub non_wpr_heap_size: u64,
    pub gsp_fw_heap_size: u64,
    pub frts_size: u64,
    pub vf_partition_count: u8,
    pub sysmem_addr_of_crash_report: u64,
    pub size_of_crash_report: u32,
    pub sriov_enabled: bool,
}

/// Exact Hopper/Blackwell WPR2 metadata initializer matching `_nv041391rm`.
pub fn init_wpr_meta_gh100(inp: &Gh100WprInputs) -> GspFwWprMeta {
    let mut m = GspFwWprMeta::zeroed();
    m.vga_workspace_size = GH100_VGA_WORKSPACE_SIZE;
    m.pmu_reserved_size = inp.pmu_reserved_size;
    m.size_of_bootloader = inp.size_of_bootloader;
    m.sysmem_addr_of_bootloader = inp.sysmem_addr_of_bootloader;
    m.size_of_radix3_elf = inp.size_of_radix3_elf;
    m.sysmem_addr_of_radix3_elf = inp.sysmem_addr_of_radix3_elf;
    m.bootloader_code_offset = inp.bootloader_code_offset;
    m.bootloader_data_offset = inp.bootloader_data_offset;
    m.bootloader_manifest_offset = inp.bootloader_manifest_offset;
    m.sysmem_addr_of_signature = inp.sysmem_addr_of_signature;
    m.size_of_signature = inp.size_of_signature;
    m.non_wpr_heap_size = inp.non_wpr_heap_size;
    m.gsp_fw_heap_size = inp.gsp_fw_heap_size;
    m.frts_size = inp.frts_size;
    m.gsp_fw_heap_vf_partition_count = inp.vf_partition_count;
    m.sysmem_addr_of_crash_report = inp.sysmem_addr_of_crash_report;
    m.size_of_crash_report = inp.size_of_crash_report;
    m.revision = GSP_FW_WPR_META_REVISION;
    m.magic = GSP_FW_WPR_META_MAGIC;
    if inp.sriov_enabled {
        m.flags |= GSP_FW_WPR_META_FLAG_SRIOV_ENABLED;
    }
    m
}

/// Exact Blackwell SoC (`GB10B` / `GB20B`) WPR2 metadata initializer matching `_nv041390rm`.
///
/// Calls `init_wpr_meta_gh100` (`_nv041391rm`) and then zeroes `vga_workspace_size` (`+0xc0`),
/// `pmu_reserved_size` (`+0xf4`), and `non_wpr_heap_size` (`+0x68`).
pub fn init_wpr_meta_gb10b(inp: &Gh100WprInputs) -> GspFwWprMeta {
    let mut m = init_wpr_meta_gh100(inp);
    m.vga_workspace_size = 0;
    m.pmu_reserved_size = 0;
    m.non_wpr_heap_size = 0;
    m
}

/// Exact GSP-RM WPR heap size calculation matching `_nv041332rm` (`kgspCalculateWprHeapSize`).
///
/// When `override_mb != 0`, clamps `override_mb` into `[min_mb, min(max_mb, cap_mb)]` and returns
/// bytes (`<< 20`). Otherwise computes:
/// `fb_scale = (((fb_size + 0x3fff_ffff) >> 30) * 0x18000 + 0xf_ffff) & !0xf_ffff`,
/// adds `0x600_0000 + extra_bytes + vgpu_extra_bytes`, and clamps to `[min_mb << 20, cap_mb << 20]`.
pub const fn calculate_wpr_heap_size(
    fb_size: u64,
    override_mb: u32,
    min_mb: u32,
    max_mb: u32,
    cap_mb: u32,
    extra_bytes: u32,
    vgpu_extra_bytes: u32,
) -> u64 {
    if override_mb != 0 {
        let upper = if (max_mb as u64) < (cap_mb as u64) {
            max_mb
        } else {
            cap_mb
        };
        let clamped = if override_mb > upper {
            upper
        } else if override_mb < min_mb {
            min_mb
        } else {
            override_mb
        };
        return (clamped as u64) << 20;
    }
    let gb_ceil = (fb_size.wrapping_add(0x3fff_ffff) >> 30) as u32;
    let fb_scale = (gb_ceil.wrapping_mul(0x1_8000).wrapping_add(0xf_ffff)) & 0xfff0_0000;
    let raw = (fb_scale
        .wrapping_add(0x0600_0000)
        .wrapping_add(extra_bytes)
        .wrapping_add(vgpu_extra_bytes)) as u64;
    let min_bytes = (min_mb as u64) << 20;
    let mut size = if raw <= min_bytes { min_bytes } else { raw };
    let cap_bytes = (cap_mb as u64) * 0x10_0000;
    if cap_bytes <= size {
        size = cap_bytes;
    }
    size
}

/// Per-generation GSP-RM WPR2 / FWSEC / Scrubber / HS-Falcon parameters matching
/// stock 580.178.04 `_nv005920rm` (`__nvoc_init_funcTable_KernelGsp` `[A]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspFamilyWprParams {
    pub heap_min_mb: u32,
    pub heap_max_mb: u32,
    pub heap_extra_bytes: u32,
    pub frts_size: u64,
    pub non_wpr_heap_size: u64,
    pub pmu_reserved_size: u64,
    pub wpr2_size_cap: Option<u64>,
    pub needs_ad102_scrubber: bool,
    pub uses_legacy_hs_falcon: bool,
    pub has_tu102_debug_fuse: bool,
}

/// Returns the exact stock 580.178.04 `_nv005920rm` WPR2 & boot parameters for `profile`.
pub const fn wpr_params_for_profile(
    profile: &super::chip_arch::ChipProfile,
    vgpu_host: bool,
) -> GspFamilyWprParams {
    use super::chip_arch::ArchFamily;
    let is_ga100 = matches!(profile.family, ArchFamily::Ampere) && profile.boot42_impl == 0x0;
    let is_gb_tegra = matches!(
        profile.family,
        ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin
    ) && profile.boot42_impl == 0xb;

    match profile.family {
        ArchFamily::Turing => GspFamilyWprParams {
            heap_min_mb: 64,
            heap_max_mb: 256,
            heap_extra_bytes: 0,
            frts_size: 0x10_0000,
            non_wpr_heap_size: 0x10_0000,
            pmu_reserved_size: 0,
            wpr2_size_cap: Some(0x1000_0000),
            needs_ad102_scrubber: false,
            uses_legacy_hs_falcon: true,
            has_tu102_debug_fuse: true,
        },
        ArchFamily::Ampere if is_ga100 => GspFamilyWprParams {
            heap_min_mb: 64,
            heap_max_mb: 256,
            heap_extra_bytes: 0,
            // `_nv041327rm` (slot +0x878): GA100 has no VBIOS FRTS region.
            frts_size: 0,
            non_wpr_heap_size: 0x10_0000,
            pmu_reserved_size: 0,
            // `_nv041355rm` (slot +0x880): GA100 WPR2 is uncapped.
            wpr2_size_cap: None,
            needs_ad102_scrubber: false,
            uses_legacy_hs_falcon: true,
            has_tu102_debug_fuse: false,
        },
        ArchFamily::Ampere => GspFamilyWprParams {
            heap_min_mb: if vgpu_host { 581 } else { 88 },
            heap_max_mb: if vgpu_host { 1093 } else { 280 },
            heap_extra_bytes: if vgpu_host { 0x240_0000 } else { 0x160_0000 },
            frts_size: 0x10_0000,
            non_wpr_heap_size: 0x10_0000,
            pmu_reserved_size: 0,
            wpr2_size_cap: Some(0x1000_0000),
            needs_ad102_scrubber: false,
            uses_legacy_hs_falcon: false,
            has_tu102_debug_fuse: false,
        },
        ArchFamily::Ada => GspFamilyWprParams {
            heap_min_mb: if vgpu_host { 581 } else { 88 },
            heap_max_mb: if vgpu_host { 1093 } else { 280 },
            heap_extra_bytes: if vgpu_host { 0x240_0000 } else { 0x160_0000 },
            frts_size: 0x10_0000,
            non_wpr_heap_size: 0x10_0000,
            pmu_reserved_size: 0,
            wpr2_size_cap: Some(0x1000_0000),
            // `_nv041258rm` (`kgspExecuteScrubberIfNeeded_AD102`, slot +0x8b0).
            needs_ad102_scrubber: true,
            uses_legacy_hs_falcon: false,
            has_tu102_debug_fuse: false,
        },
        ArchFamily::Hopper | ArchFamily::Blackwell1 => GspFamilyWprParams {
            heap_min_mb: if vgpu_host { 581 } else { 88 },
            heap_max_mb: if vgpu_host { 1093 } else { 280 },
            heap_extra_bytes: if vgpu_host { 0x240_0000 } else { 0x160_0000 },
            frts_size: 0,
            non_wpr_heap_size: if is_gb_tegra { 0 } else { 0x20_0000 },
            pmu_reserved_size: if is_gb_tegra { 0 } else { 0x40_0000 },
            wpr2_size_cap: None,
            needs_ad102_scrubber: false,
            uses_legacy_hs_falcon: false,
            has_tu102_debug_fuse: false,
        },
        ArchFamily::Blackwell2 | ArchFamily::Rubin => GspFamilyWprParams {
            heap_min_mb: if vgpu_host { 581 } else { 88 },
            heap_max_mb: if vgpu_host { 1093 } else { 280 },
            heap_extra_bytes: if vgpu_host { 0x240_0000 } else { 0x160_0000 },
            frts_size: 0,
            non_wpr_heap_size: if is_gb_tegra { 0 } else { 0x23_0000 },
            pmu_reserved_size: if is_gb_tegra { 0 } else { 0x40_0000 },
            wpr2_size_cap: None,
            needs_ad102_scrubber: false,
            uses_legacy_hs_falcon: false,
            has_tu102_debug_fuse: false,
        },
        ArchFamily::Maxwell1 | ArchFamily::Maxwell2 | ArchFamily::Pascal | ArchFamily::Volta => {
            GspFamilyWprParams {
                heap_min_mb: 64,
                heap_max_mb: 256,
                heap_extra_bytes: 0,
                frts_size: 0,
                non_wpr_heap_size: 0,
                pmu_reserved_size: 0,
                wpr2_size_cap: None,
                needs_ad102_scrubber: false,
                uses_legacy_hs_falcon: false,
                has_tu102_debug_fuse: false,
            }
        }
    }
}

/// Architectural RM class IDs for GSP-RM GPUs (`GPFIFO`, `Compute`, `CopyEngine`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspArchClasses {
    pub gpfifo: u32,
    pub compute: u32,
    pub copy_engine: u32,
}

pub const fn gsp_classes_for_profile(
    profile: &super::chip_arch::ChipProfile,
) -> Option<GspArchClasses> {
    use super::chip_arch::ArchFamily;
    let is_ga100 = matches!(profile.family, ArchFamily::Ampere) && profile.boot42_impl == 0x0;
    match profile.family {
        ArchFamily::Turing => Some(GspArchClasses {
            gpfifo: 0xc46f,
            compute: 0xc5c0,
            copy_engine: 0xc5b5,
        }),
        ArchFamily::Ampere if is_ga100 => Some(GspArchClasses {
            gpfifo: 0xc56f,
            compute: 0xc6c0,
            copy_engine: 0xc6b5,
        }),
        ArchFamily::Ampere => Some(GspArchClasses {
            gpfifo: 0xc56f,
            compute: 0xc7c0,
            copy_engine: 0xc7b5,
        }),
        ArchFamily::Ada => Some(GspArchClasses {
            gpfifo: 0xc56f,
            compute: 0xc9c0,
            copy_engine: 0xc8b5,
        }),
        ArchFamily::Hopper => Some(GspArchClasses {
            gpfifo: 0xc86f,
            compute: 0xcbc0,
            copy_engine: 0xc8b5,
        }),
        ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin => {
            Some(GspArchClasses {
                gpfifo: 0xc96f,
                compute: 0xcdc0,
                copy_engine: 0xc9b5,
            })
        }
        _ => None,
    }
}

/// Exact GSP-RM WPR2 carveout size calculation matching `_nv041361rm` (`kgspGetWprEndMargin`).
///
/// Returns `(carveout_bytes, carveout_flag_set)` where `carveout_flag_set` corresponds to bit 1
/// (`0x02`) of `GspFwWprMeta.flags` (`+0xf1`).
pub const fn calculate_wpr_carveout_size(
    cfg_word: u32,
    multiplier: u32,
    wpr_component_sum: u64,
) -> (u64, bool) {
    let override_mb = (cfg_word & 0x7fff_ffff) as u64;
    let forced = (cfg_word as i32) < 0;
    if override_mb != 0 {
        if !forced && multiplier == 0 {
            return (0, false);
        }
        return (override_mb << 20, true);
    }
    if multiplier == 0 && !forced {
        return (0, false);
    }
    let total = if multiplier != 0 {
        wpr_component_sum.wrapping_mul(multiplier as u64)
    } else {
        wpr_component_sum
    };
    (total, true)
}

/// 3-level Radix3 page-table geometry matching `_nv041234rm` (`kgspCreateRadix3` `[A]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspRadix3Layout {
    pub num_pages: u64,
    pub lvl0_pages: u64,
    pub lvl1_pages: u64,
    pub lvl2_pages: u64,
    pub pt_bytes: u64,
}

impl GspRadix3Layout {
    /// Computes the exact 3-level Radix3 page-table counts and byte size from `_nv041234rm`.
    /// Returns `None` if `size_bytes == 0` or `lvl0_pages != 1` (`NV_ERR_INVALID_LIMIT = 0x5b`).
    pub const fn compute(size_bytes: u64) -> Option<Self> {
        if size_bytes == 0 {
            return None;
        }
        let num_pages = match size_bytes.checked_add(0xfff) {
            Some(n) => n >> 12,
            None => return None,
        };
        let last = num_pages - 1;
        let lvl0_pages = (last >> 27) + 1;
        if lvl0_pages != 1 {
            return None;
        }
        let lvl1_pages = (last >> 18) + 1;
        let lvl2_pages = (last >> 9) + 1;
        let pt_bytes = (lvl0_pages + lvl1_pages + lvl2_pages) * 0x1000;
        Some(Self {
            num_pages,
            lvl0_pages,
            lvl1_pages,
            lvl2_pages,
            pt_bytes,
        })
    }

    /// Offset of the level-1 page directory inside the radix3 buffer (`radix3[1].offset`).
    pub const fn lvl1_offset(&self) -> u64 {
        self.lvl0_pages * 0x1000
    }

    /// Offset of the level-2 page directory (`radix3[2].offset`).
    pub const fn lvl2_offset(&self) -> u64 {
        (self.lvl0_pages + self.lvl1_pages) * 0x1000
    }

    /// Offset of the first data page (`radix3[3].offset`), equal to `pt_bytes`.
    pub const fn data_offset(&self) -> u64 {
        self.pt_bytes
    }

    /// Total sysmem this layout needs: page tables plus the firmware data pages.
    pub const fn total_bytes(&self) -> u64 {
        self.pt_bytes + self.num_pages * 0x1000
    }

    /// Fills the three page-table levels with the device addresses of the pages they map,
    /// matching `kgspCreateRadix3_IMPL` (`nv-kernel.o` 580.178.04).
    ///
    /// Level 0 maps the level-1 directory pages, level 1 maps the level-2 directory pages,
    /// and level 2 maps the data pages that follow the page tables. `base_dma` is the device
    /// address of `buf[0]`; the pages are assumed physically contiguous, so each entry is
    /// `base_dma + page_offset`. Returns `None` when `buf` is not exactly [`Self::total_bytes`]
    /// long or `base_dma` is not page aligned.
    pub fn build(&self, buf: &mut [u8], base_dma: u64) -> Option<()> {
        if (buf.len() as u64) != self.total_bytes() {
            return None;
        }
        let data = PageRun::new(
            base_dma.checked_add(self.data_offset())?,
            self.num_pages.checked_mul(0x1000)?,
        );
        let pt_bytes = self.pt_bytes as usize;
        self.build_page_tables(&mut buf[..pt_bytes], base_dma, &[data])
    }

    /// Fills only the page-table region (`pt_bytes`, everything before [`Self::data_offset`])
    /// from explicitly supplied address of the data pages.
    ///
    /// 580.178.04 backs radix3 with one `NV_MEMORY_NONCONTIGUOUS` descriptor and fills every
    /// entry with `memdescGetPhysAddrs`, so a level-2 entry is the real address of that data
    /// page. [`PageRun`] is that descriptor's page addresses coalesced into the runs the
    /// allocator returned, which is why the firmware image never has to be contiguous.
    pub fn build_page_tables(
        &self,
        out: &mut [u8],
        pte_base_dma: u64,
        data_runs: &[PageRun],
    ) -> Option<()> {
        if (out.len() as u64) != self.pt_bytes || (pte_base_dma & 0xfff) != 0 {
            return None;
        }
        if page_run_bytes(data_runs) < self.num_pages.checked_mul(0x1000)? {
            return None;
        }
        for level in 0..3usize {
            let pages = self.level_pages(level);
            let table = self.level_offset(level);
            for page in 0..pages {
                let at = (table + page * 0x1000) as usize;
                self.pte_page_paged(
                    level,
                    page,
                    pte_base_dma,
                    data_runs,
                    &mut out[at..at + 0x1000],
                )?;
            }
        }
        Some(())
    }

    /// Byte offset of page-table `level` (0, 1 or 2) inside the radix3 buffer.
    pub const fn level_offset(&self, level: usize) -> u64 {
        match level {
            0 => 0,
            1 => self.lvl1_offset(),
            _ => self.lvl2_offset(),
        }
    }

    /// Number of entries in page-table `level`.
    pub const fn level_pages(&self, level: usize) -> u64 {
        match level {
            0 => self.lvl0_pages,
            1 => self.lvl1_pages,
            _ => self.lvl2_pages,
        }
    }

    /// Fills one 4 KiB page-table page with the device addresses it maps.
    ///
    /// Level 0 maps the level-1 directory pages, level 1 maps the level-2 directory pages,
    /// and level 2 maps the data pages. Entries beyond the mapped count stay zero.
    pub fn pte_page(&self, level: usize, page: u64, base_dma: u64, out: &mut [u8]) -> Option<()> {
        let data = PageRun::new(
            base_dma.checked_add(self.data_offset())?,
            self.num_pages.checked_mul(0x1000)?,
        );
        self.pte_page_paged(level, page, base_dma, &[data], out)
    }

    /// Fills one page-table page from per-page device addresses.
    ///
    /// The page tables themselves stay one contiguous allocation, so levels 0 and 1 map them
    /// arithmetically from `pte_base_dma`. Level 2 maps the firmware data pages and takes each
    /// entry from `data_runs`, exactly as `kgspCreateRadix3_IMPL` gets them from
    /// `memdescGetPhysAddrs` over a `NV_MEMORY_NONCONTIGUOUS` descriptor.
    pub fn pte_page_paged(
        &self,
        level: usize,
        page: u64,
        pte_base_dma: u64,
        data_runs: &[PageRun],
        out: &mut [u8],
    ) -> Option<()> {
        if level > 2 || out.len() != 0x1000 || (pte_base_dma & 0xfff) != 0 {
            return None;
        }
        let total = self.level_pages(level);
        if page >= total {
            return None;
        }
        // Zero with 64-bit stores: a `fill` would emit a `memset` call, which the
        // kernel-module codegen gate rejects.
        // `black_box` stops the compiler folding this loop into a `memset` call, which the
        // kernel-module codegen gate rejects.
        let (words, _) = out.as_chunks_mut::<8>();
        for word in words {
            *word = core::hint::black_box(0u64).to_le_bytes();
        }

        // Each entry in this page points at the next level down; level 2 points at data.
        let (first, count, next_offset) = if level == 2 {
            let first = page * 512;
            let count = self.num_pages.saturating_sub(first).min(512);
            (first, count, self.data_offset())
        } else {
            let first = page * 512;
            let count = self.level_pages(level + 1).saturating_sub(first).min(512);
            (first, count, self.level_offset(level + 1))
        };
        for i in 0..count {
            let addr = if level == 2 {
                page_run_address(data_runs, first + i)?
            } else {
                pte_base_dma
                    .checked_add(next_offset)?
                    .checked_add((first + i) * 0x1000)?
            };
            let at = (i as usize) * 8;
            out[at..at + 8].copy_from_slice(&addr.to_le_bytes());
        }
        Some(())
    }

    /// Initializes the contiguous DMA variant of the firmware Radix3 allocation.
    ///
    /// The GPU-visible base must identify the first byte of `out`. Directories
    /// and leaf tables precede the firmware data, with unused entries and the
    /// final partial data page zero-filled.
    pub fn write_firmware(self, dma_base: u64, image: &[u8], out: &mut [u8]) -> Option<usize> {
        const PAGE_BYTES: u64 = 4096;
        if dma_base == 0
            || !dma_base.is_multiple_of(PAGE_BYTES)
            || Self::compute(image.len() as u64)? != self
        {
            return None;
        }
        let total_bytes = self.pt_bytes + self.num_pages * PAGE_BYTES;
        dma_base.checked_add(total_bytes - 1)?;
        let total_bytes = usize::try_from(total_bytes).ok()?;
        let out = out.get_mut(..total_bytes)?;
        let (tables, data) = out.split_at_mut(self.pt_bytes as usize);
        self.write_tables(
            dma_base,
            &[(dma_base + self.pt_bytes, data.len() as u64)],
            tables,
        )?;
        let (payload, padding) = data.split_at_mut(image.len());
        payload.copy_from_slice(image);
        padding.fill(0);
        Some(total_bytes)
    }

    /// Writes directories and leaf entries for device-mapped firmware segments.
    /// Segments are (DMA base, byte count) in image order and contain full pages.
    pub fn write_tables(
        self,
        table_dma: u64,
        segments: &[(u64, u64)],
        out: &mut [u8],
    ) -> Option<()> {
        self.encode_tables::<true>(table_dma, segments, out)
    }

    /// Writes used entries into fresh, zero-initialized table storage.
    pub fn write_zeroed_tables(
        self,
        table_dma: u64,
        segments: &[(u64, u64)],
        out: &mut [u8],
    ) -> Option<()> {
        self.encode_tables::<false>(table_dma, segments, out)
    }

    fn encode_tables<const CLEAR: bool>(
        self,
        table_dma: u64,
        segments: &[(u64, u64)],
        out: &mut [u8],
    ) -> Option<()> {
        const PAGE: u64 = 4096;
        let data_bytes = self.num_pages.checked_mul(PAGE)?;
        if Self::compute(data_bytes)? != self || table_dma == 0 || !table_dma.is_multiple_of(PAGE) {
            return None;
        }
        let table_end = table_dma.checked_add(self.pt_bytes)?;
        let mut mapped_bytes = 0u64;
        for &(address, bytes) in segments {
            if address == 0
                || !address.is_multiple_of(PAGE)
                || bytes == 0
                || !bytes.is_multiple_of(PAGE)
            {
                return None;
            }
            let end = address.checked_add(bytes)?;
            if address < table_end && table_dma < end {
                return None;
            }
            mapped_bytes = mapped_bytes.checked_add(bytes)?;
        }
        if mapped_bytes != data_bytes {
            return None;
        }
        let out = out.get_mut(..usize::try_from(self.pt_bytes).ok()?)?;
        if CLEAR {
            out.fill(0);
        }
        let directory_offset = self.lvl0_pages * PAGE;
        let leaf_offset = directory_offset + self.lvl1_pages * PAGE;
        for (table_offset, next_offset, count) in [
            (0, directory_offset, self.lvl1_pages),
            (directory_offset, leaf_offset, self.lvl2_pages),
        ] {
            let start = table_offset as usize;
            let end = start + count as usize * 8;
            for (index, entry) in out[start..end]
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .enumerate()
            {
                *entry = (table_dma + next_offset + index as u64 * PAGE).to_le_bytes();
            }
        }
        let mut leaf = leaf_offset as usize;
        for &(address, bytes) in segments {
            for index in 0..bytes / PAGE {
                out[leaf..leaf + 8].copy_from_slice(&(address + index * PAGE).to_le_bytes());
                leaf += 8;
            }
        }
        Some(())
    }
}

/// One physically contiguous run of 4 KiB pages backing part of a linear buffer.
///
/// 580.178.04 hands GSP one `NV_MEMORY_NONCONTIGUOUS` radix3 descriptor and fills every entry
/// with the page's own address from `memdescGetPhysAddrs`, so nothing about the layout
/// requires the buffer to be physically contiguous. A run list is that descriptor's page
/// addresses collapsed into the contiguous pieces the allocator actually returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageRun {
    /// Device address of this run's first byte; 4 KiB aligned.
    pub dma: u64,
    /// Length in bytes; a multiple of 4 KiB.
    pub bytes: u64,
}

impl PageRun {
    pub const fn new(dma: u64, bytes: u64) -> Self {
        Self { dma, bytes }
    }
}

/// Total bytes covered by `runs`.
pub fn page_run_bytes(runs: &[PageRun]) -> u64 {
    runs.iter()
        .fold(0u64, |total, run| total.saturating_add(run.bytes))
}

/// Device address of linear 4 KiB page `page` within `runs`.
///
/// Returns `None` when the runs do not reach that page, so a short page list fails closed
/// instead of writing a PTE that points outside the allocation.
pub fn page_run_address(runs: &[PageRun], page: u64) -> Option<u64> {
    let byte = page.checked_mul(0x1000)?;
    let mut base = 0u64;
    for run in runs {
        let end = base.checked_add(run.bytes)?;
        if byte < end {
            return run.dma.checked_add(byte - base);
        }
        base = end;
    }
    None
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LibosMemoryRegionKind {
    None = 0,
    Contiguous = 1,
    Radix3 = 2,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LibosMemoryRegionLoc {
    None = 0,
    Sysmem = 1,
    Fb = 2,
}

/// 32-byte `LibosMemoryRegionInitArgument` passed to GSP LIBOS at boot.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LibosMemoryRegionInitArgument {
    pub id8: u64,
    pub pa: u64,
    pub size: u64,
    pub kind: u8,
    pub loc: u8,
    pub reserved: [u8; 6],
}

const _: () = assert!(core::mem::size_of::<LibosMemoryRegionInitArgument>() == 32);

/// Encodes a NUL-terminated ASCII tag (up to 8 bytes) into `LibosMemoryRegionInitArgument::id8`
/// matching `_nv016049rm` / `_nv016050rm` (shifts in non-NUL bytes big-endian and stops at NUL).
pub const fn encode_libos_id8(tag: &[u8]) -> u64 {
    let mut id8 = 0u64;
    let mut i = 0usize;
    let limit = if tag.len() < 8 { tag.len() } else { 8 };
    while i < limit {
        let b = tag[i];
        if b == 0 {
            break;
        }
        id8 = (id8 << 8) | (b as u64);
        i += 1;
    }
    id8
}

impl LibosMemoryRegionInitArgument {
    pub const fn new(
        tag: [u8; 8],
        pa: u64,
        size: u64,
        kind: LibosMemoryRegionKind,
        loc: LibosMemoryRegionLoc,
    ) -> Self {
        Self {
            id8: encode_libos_id8(&tag),
            pa,
            size,
            kind: kind as u8,
            loc: loc as u8,
            reserved: [0; 6],
        }
    }

    pub fn to_le_bytes(self) -> [u8; 32] {
        let mut bytes = [0; 32];
        bytes[..8].copy_from_slice(&self.id8.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.pa.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.size.to_le_bytes());
        bytes[24] = self.kind;
        bytes[25] = self.loc;
        bytes
    }
}

/// SEC2 Falcon register base (`NV_PSEC_BASE`) for Turing (`TU10x`/`TU11x`),
/// Ampere (`GA100`/`GA10x`), and Ada (`AD10x`) HS Booter Load/Unload.
pub const NV_PSEC_BASE: u32 = 0x0084_0000;
pub const NV_PSEC_FALCON_MAILBOX0: u32 = NV_PSEC_BASE + 0x0040;
pub const NV_PSEC_FALCON_MAILBOX1: u32 = NV_PSEC_BASE + 0x0044;
pub const NV_PSEC_FALCON_CPUCTL: u32 = NV_PSEC_BASE + 0x0100;
pub const NV_PSEC_FALCON_BOOTVEC: u32 = NV_PSEC_BASE + 0x0104;
pub const NV_PSEC_FALCON_DMACTL: u32 = NV_PSEC_BASE + 0x010c;
pub const NV_PSEC_FALCON_DMATRFBASE: u32 = NV_PSEC_BASE + 0x0110;
pub const NV_PSEC_FALCON_DMATRFMOFFS: u32 = NV_PSEC_BASE + 0x0114;
pub const NV_PSEC_FALCON_DMATRFCMD: u32 = NV_PSEC_BASE + 0x0118;
pub const NV_PSEC_FALCON_DMATRFFBOFFS: u32 = NV_PSEC_BASE + 0x011c;
pub const NV_PSEC_FALCON_DMATRFBASE1: u32 = NV_PSEC_BASE + 0x0128;
pub const NV_PSEC_FBIF_TRANSCFG0: u32 = NV_PSEC_BASE + 0x0600;
pub const NV_PSEC_FBIF_CTL: u32 = NV_PSEC_BASE + 0x0624;

/// SEC2 HS Booter Load descriptor (matches `ga10x_gsp.rs` + 580.178.04 `kgspExecuteBooterLoad`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sec2BooterLoadDesc {
    /// Sysmem DMA address of the patched HS booter image (256-byte aligned).
    pub image_dma: u64,
    /// Byte length of the non-secure/secure IMEM code segment (256-byte aligned).
    pub imem_size: u32,
    /// Offset in `image_dma` of the IMEM code segment.
    pub imem_offset: u32,
    /// Byte offset inside IMEM where secure code starts (`sec_imem_offset`).
    pub sec_imem_offset: u32,
    /// Byte length of the DMEM data segment (256-byte aligned).
    pub dmem_size: u32,
    /// Offset in `image_dma` of the DMEM data segment.
    pub dmem_offset: u32,
    /// Sysmem DMA address of the `GspFwWprMeta` structure passed in `MAILBOX0/1`.
    pub wpr_meta_dma: u64,
    /// Maximum poll iterations for DMA transfers and Falcon halt.
    pub max_poll_iters: u32,
}

/// Executes SEC2 HS Booter Load on Turing (`TU10x`/`TU11x`), Ampere (`GA10x`), and
/// Ada (`AD10x`) GPUs so SEC2 builds WPR2 and hands off to the GSP RISC-V bootloader.
/// Returns `Ok(mailbox0)` on halt with `MAILBOX0 == 0`, or `Err(NvStatus)` on failure.
pub fn execute_sec2_booter_load<R: crate::gpu::registers::RegisterIo>(
    regs: &mut R,
    desc: &Sec2BooterLoadDesc,
) -> Result<u32, NvStatus> {
    const ERR_GENERIC: NvStatus = NvStatus(0xffff);
    const ERR_TIMEOUT: NvStatus = NvStatus(0x65);
    if (desc.image_dma & 0xff) != 0 || desc.imem_size == 0 || desc.dmem_size == 0 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let limit = desc.max_poll_iters.max(1);
    // 1. Configure SEC2 FBIF aperture 0 for coherent sysmem physical DMA.
    regs.write32(NV_PSEC_FBIF_CTL, 0x80)
        .map_err(|_| ERR_GENERIC)?;
    regs.write32(NV_PSEC_FBIF_TRANSCFG0, 0x0000_0006)
        .map_err(|_| ERR_GENERIC)?;
    regs.write32(NV_PSEC_FALCON_DMACTL, 0)
        .map_err(|_| ERR_GENERIC)?;

    // 2. Program DMATRFBASE / DMATRFBASE1 (shifted right by 8 bits).
    let base_shifted = desc.image_dma >> 8;
    regs.write32(NV_PSEC_FALCON_DMATRFBASE, base_shifted as u32)
        .map_err(|_| ERR_GENERIC)?;
    regs.write32(NV_PSEC_FALCON_DMATRFBASE1, (base_shifted >> 32) as u32)
        .map_err(|_| ERR_GENERIC)?;

    // 3. DMA-load IMEM in 256-byte chunks (marking secure pages >= sec_imem_offset).
    let mut off = 0u32;
    while off < desc.imem_size {
        regs.write32(NV_PSEC_FALCON_DMATRFMOFFS, off)
            .map_err(|_| ERR_GENERIC)?;
        regs.write32(NV_PSEC_FALCON_DMATRFFBOFFS, desc.imem_offset + off)
            .map_err(|_| ERR_GENERIC)?;
        let mut cmd = (0x6 << 8) | (1 << 4); // 256B + IMEM
        if off >= desc.sec_imem_offset {
            cmd |= 1 << 2; // SECURE
        }
        regs.write32(NV_PSEC_FALCON_DMATRFCMD, cmd)
            .map_err(|_| ERR_GENERIC)?;
        let mut ok = false;
        for _ in 0..limit {
            if (regs
                .read32(NV_PSEC_FALCON_DMATRFCMD)
                .map_err(|_| ERR_GENERIC)?
                & 0x2)
                != 0
            {
                ok = true;
                break;
            }
        }
        if !ok {
            return Err(ERR_TIMEOUT);
        }
        off += 256;
    }

    // 4. DMA-load DMEM in 256-byte chunks.
    let mut doff = 0u32;
    while doff < desc.dmem_size {
        regs.write32(NV_PSEC_FALCON_DMATRFMOFFS, doff)
            .map_err(|_| ERR_GENERIC)?;
        regs.write32(NV_PSEC_FALCON_DMATRFFBOFFS, desc.dmem_offset + doff)
            .map_err(|_| ERR_GENERIC)?;
        regs.write32(NV_PSEC_FALCON_DMATRFCMD, 0x6 << 8)
            .map_err(|_| ERR_GENERIC)?;
        let mut ok = false;
        for _ in 0..limit {
            if (regs
                .read32(NV_PSEC_FALCON_DMATRFCMD)
                .map_err(|_| ERR_GENERIC)?
                & 0x2)
                != 0
            {
                ok = true;
                break;
            }
        }
        if !ok {
            return Err(ERR_TIMEOUT);
        }
        doff += 256;
    }

    // 5. Pass WPR2 metadata DMA address in MAILBOX0/1, set BOOTVEC = 0, and start SEC2.
    regs.write32(NV_PSEC_FALCON_MAILBOX0, desc.wpr_meta_dma as u32)
        .map_err(|_| ERR_GENERIC)?;
    regs.write32(NV_PSEC_FALCON_MAILBOX1, (desc.wpr_meta_dma >> 32) as u32)
        .map_err(|_| ERR_GENERIC)?;
    regs.write32(NV_PSEC_FALCON_BOOTVEC, 0)
        .map_err(|_| ERR_GENERIC)?;
    regs.write32(NV_PSEC_FALCON_CPUCTL, 0x2)
        .map_err(|_| ERR_GENERIC)?;

    // 6. Poll CPUCTL.HALTED (bit 4) and verify MAILBOX0 == 0.
    for _ in 0..limit {
        let cpuctl = regs
            .read32(NV_PSEC_FALCON_CPUCTL)
            .map_err(|_| ERR_GENERIC)?;
        if (cpuctl & 0x10) != 0 {
            let mbox0 = regs
                .read32(NV_PSEC_FALCON_MAILBOX0)
                .map_err(|_| ERR_GENERIC)?;
            return if mbox0 == 0 { Ok(0) } else { Err(ERR_GENERIC) };
        }
    }
    Err(ERR_TIMEOUT)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;

    #[test]
    fn radix3_build_links_levels_and_spans_lvl2_pages() {
        // 600 data pages -> lvl0=1, lvl1=1, lvl2=2, three PDE pages then the data.
        let r3 = GspRadix3Layout::compute(600 * 0x1000).unwrap();
        assert_eq!((r3.lvl0_pages, r3.lvl1_pages, r3.lvl2_pages), (1, 1, 2));
        assert_eq!(r3.pt_bytes, 4 * 0x1000);
        assert_eq!(r3.total_bytes(), 4 * 0x1000 + 600 * 0x1000);

        let base = 0x0000_0002_0000_0000u64;
        let mut buf = vec![0xffu8; r3.total_bytes() as usize];
        r3.build(&mut buf, base).unwrap();

        let entry = |buf: &[u8], index: usize| {
            u64::from_le_bytes(buf[index * 8..index * 8 + 8].try_into().unwrap())
        };
        assert_eq!(entry(&buf, 0), base + 0x1000);
        assert_eq!(entry(&buf[0x1000..], 0), base + 0x2000);
        assert_eq!(entry(&buf[0x1000..], 1), base + 0x3000);
        // First lvl2 page maps data pages 0..512, the second maps the last 88.
        assert_eq!(entry(&buf[0x2000..], 0), base + 0x4000);
        assert_eq!(entry(&buf[0x2000..], 511), base + 0x4000 + 511 * 0x1000);
        assert_eq!(entry(&buf[0x3000..], 0), base + 0x4000 + 512 * 0x1000);
        assert_eq!(entry(&buf[0x3000..], 87), base + 0x4000 + 599 * 0x1000);
        assert_eq!(entry(&buf[0x3000..], 88), 0);
    }

    #[test]
    fn radix3_build_rejects_misaligned_or_wrong_sized_buffers() {
        let r3 = GspRadix3Layout::compute(0x4000).unwrap();
        let mut ok = vec![0u8; r3.total_bytes() as usize];
        assert!(r3.build(&mut ok, 0x1_0000).is_some());
        assert!(r3.build(&mut ok, 0x1_0800).is_none());
        let mut short = vec![0u8; r3.total_bytes() as usize - 1];
        assert!(r3.build(&mut short, 0x1_0000).is_none());
    }

    #[test]
    fn radix3_level2_entries_use_scattered_data_page_addresses() {
        // 600 data pages in three runs, deliberately out of address order and not aligned to
        // the 512-entry level-2 page span, so run boundaries fall mid-table.
        let r3 = GspRadix3Layout::compute(600 * 0x1000).unwrap();
        assert_eq!((r3.lvl1_pages, r3.lvl2_pages), (1, 2));
        let mut pt = vec![0xffu8; r3.pt_bytes as usize];
        let runs = [
            PageRun::new(0x10_0000_0000, 200 * 0x1000),
            PageRun::new(0x40_0000_0000, 300 * 0x1000),
            PageRun::new(0x20_0000_0000, 100 * 0x1000),
        ];
        r3.build_page_tables(&mut pt, 0x2_0000_0000, &runs).unwrap();

        let entry = |buf: &[u8], index: usize| {
            u64::from_le_bytes(buf[index * 8..index * 8 + 8].try_into().unwrap())
        };
        // The directories map their own contiguous pages arithmetically.
        assert_eq!(entry(&pt, 0), 0x2_0000_1000);
        assert_eq!(entry(&pt[0x1000..], 0), 0x2_0000_2000);
        assert_eq!(entry(&pt[0x1000..], 1), 0x2_0000_3000);

        // Level 2 follows the page list across every run boundary.
        let lvl2 = &pt[0x2000..];
        assert_eq!(entry(lvl2, 0), 0x10_0000_0000);
        assert_eq!(entry(lvl2, 199), 0x10_0000_0000 + 199 * 0x1000);
        assert_eq!(entry(lvl2, 200), 0x40_0000_0000);
        assert_eq!(entry(lvl2, 499), 0x40_0000_0000 + 299 * 0x1000);
        // The third run starts mid-table, at data page 500.
        assert_eq!(entry(lvl2, 500), 0x20_0000_0000);
        assert_eq!(entry(lvl2, 511), 0x20_0000_0000 + 11 * 0x1000);
        let lvl2b = &pt[0x3000..];
        assert_eq!(entry(lvl2b, 0), 0x20_0000_0000 + 12 * 0x1000);
        assert_eq!(entry(lvl2b, 87), 0x20_0000_0000 + 99 * 0x1000);
        assert_eq!(entry(lvl2b, 88), 0);

        // A page list that cannot reach the last data page fails closed instead of
        // emitting a PTE that points outside the allocation.
        let short = [PageRun::new(0x10_0000_0000, 599 * 0x1000)];
        assert!(r3
            .build_page_tables(&mut pt, 0x2_0000_0000, &short)
            .is_none());
        assert!(page_run_address(&short, 599).is_none());
        assert_eq!(page_run_address(&runs, 500), Some(0x20_0000_0000));
        assert_eq!(page_run_bytes(&runs), 600 * 0x1000);
    }

    #[test]
    fn tu102_wpr_layout_matches_nv041392rm_alignments() {
        let fb = 16u64 * 1024 * 1024 * 1024; // 16 GiB
        let inp = Tu102WprInputs {
            fb_size: fb,
            vga_workspace_offset: None,
            fb_cap_offset: None,
            top_reserved_size: 0,
            frts_size: 0x10_0000,
            sysmem_addr_of_radix3_elf: 0x1_0000_0000,
            size_of_radix3_elf: 0x260_1234,
            sysmem_addr_of_bootloader: 0x2_0000_0000,
            size_of_bootloader: 0x1_8800,
            bootloader_code_offset: 0x100,
            bootloader_data_offset: 0x8000,
            bootloader_manifest_offset: 0x1_8000,
            sysmem_addr_of_signature: 0x3_0000_0000,
            size_of_signature: 0x1000,
            non_wpr_heap_size: 0x10_0001, // rounds up to 0x20_0000
            gsp_fw_heap_size: 0x800_0000, // 128 MiB
            sysmem_addr_of_crash_report: 0x4_0000_0000,
            size_of_crash_report: 0x4000,
            vgpu_host: false,
            boost_clocks: true,
        };
        let m = init_wpr_meta_tu102(&inp).expect("layout");
        assert_eq!(m.magic, GSP_FW_WPR_META_MAGIC);
        assert_eq!(m.revision, 1);
        assert_eq!(m.vga_workspace_offset, fb - 0x10_0000);
        assert_eq!(m.vga_workspace_size, 0x10_0000);
        assert_eq!(m.gsp_fw_wpr_end & 0x1_ffff, 0);
        assert_eq!(m.boot_bin_offset & 0xfff, 0);
        assert_eq!(m.gsp_fw_offset & 0xffff, 0);
        assert_eq!(m.gsp_fw_heap_offset & 0xf_ffff, 0);
        assert_eq!(m.non_wpr_heap_size, 0x20_0000);
        assert_eq!(m.gsp_fw_wpr_start, m.gsp_fw_heap_offset - 0x10_0000);
        assert_eq!(m.gsp_fw_rsvd_start, m.gsp_fw_wpr_start - 0x20_0000);
        assert_eq!(m.flags, GSP_FW_WPR_META_FLAG_BOOST_CLOCKS);
        assert!(!m.is_verified());
    }

    #[test]
    fn gh100_wpr_meta_matches_nv041391rm() {
        let m = init_wpr_meta_gh100(&Gh100WprInputs {
            pmu_reserved_size: 0x40_0000,
            sysmem_addr_of_radix3_elf: 0x1_2345_0000,
            size_of_radix3_elf: 0x300_0000,
            sysmem_addr_of_bootloader: 0x1_5000_0000,
            size_of_bootloader: 0x2_0000,
            bootloader_code_offset: 0,
            bootloader_data_offset: 0x1_0000,
            bootloader_manifest_offset: 0x1_f000,
            sysmem_addr_of_signature: 0x1_6000_0000,
            size_of_signature: 0x1000,
            non_wpr_heap_size: 0x10_0000,
            gsp_fw_heap_size: 0x800_0000,
            frts_size: 0x10_0000,
            vf_partition_count: 8,
            sysmem_addr_of_crash_report: 0x1_7000_0000,
            size_of_crash_report: 0x8000,
            sriov_enabled: true,
        });
        assert_eq!(m.magic, GSP_FW_WPR_META_MAGIC);
        assert_eq!(m.revision, 1);
        assert_eq!(m.vga_workspace_size, 0x2_0000);
        assert_eq!(m.pmu_reserved_size, 0x40_0000);
        assert_eq!(m.gsp_fw_heap_vf_partition_count, 8);
        assert_eq!(m.flags, GSP_FW_WPR_META_FLAG_SRIOV_ENABLED);
    }

    #[test]
    fn gb10b_wpr_meta_and_radix3_layout_match_580() {
        let inp = Gh100WprInputs {
            pmu_reserved_size: 0x40_0000,
            sysmem_addr_of_radix3_elf: 0x1_2345_0000,
            size_of_radix3_elf: 0x300_0000,
            sysmem_addr_of_bootloader: 0x1_5000_0000,
            size_of_bootloader: 0x2_0000,
            bootloader_code_offset: 0,
            bootloader_data_offset: 0x1_0000,
            bootloader_manifest_offset: 0x1_f000,
            sysmem_addr_of_signature: 0x1_6000_0000,
            size_of_signature: 0x1000,
            non_wpr_heap_size: 0x10_0000,
            gsp_fw_heap_size: 0x800_0000,
            frts_size: 0x10_0000,
            vf_partition_count: 8,
            sysmem_addr_of_crash_report: 0x1_7000_0000,
            size_of_crash_report: 0x8000,
            sriov_enabled: true,
        };
        let m = init_wpr_meta_gb10b(&inp);
        assert_eq!(m.magic, GSP_FW_WPR_META_MAGIC);
        assert_eq!(m.vga_workspace_size, 0);
        assert_eq!(m.pmu_reserved_size, 0);
        assert_eq!(m.non_wpr_heap_size, 0);
        assert_eq!(m.gsp_fw_heap_size, 0x800_0000);

        // 48 MiB ELF -> 12288 pages -> lvl0=1, lvl1=1, lvl2=24 -> 26 * 4 KiB
        let r3 = GspRadix3Layout::compute(0x300_0000).unwrap();
        assert_eq!(r3.num_pages, 12288);
        assert_eq!(r3.lvl0_pages, 1);
        assert_eq!(r3.lvl1_pages, 1);
        assert_eq!(r3.lvl2_pages, 24);
        assert_eq!(r3.pt_bytes, 26 * 0x1000);
        assert!(GspRadix3Layout::compute(0).is_none());
    }

    #[test]
    fn radix3_firmware_crosses_leaf_boundary_and_clears_padding() {
        const PAGE: usize = 4096;
        let image = std::vec![0x5a; 512 * PAGE + 1];
        let layout = GspRadix3Layout::compute(image.len() as u64).unwrap();
        let base = 0x1_2345_0000;
        let bytes = 517 * PAGE;
        let mut dma = std::vec![0xff; bytes + 1];
        assert_eq!(
            layout.write_firmware(base, &image, &mut dma[..bytes - 1]),
            None
        );
        assert!(dma.iter().all(|&byte| byte == 0xff));
        assert_eq!(layout.write_firmware(base + 1, &image, &mut dma), None);
        assert_eq!(layout.write_firmware(base, &image, &mut dma), Some(bytes));
        let read = |page: usize, index: usize| {
            let start = page * PAGE + index * 8;
            u64::from_le_bytes(dma[start..start + 8].try_into().unwrap())
        };
        let address = |page: usize| base + (page * PAGE) as u64;
        assert_eq!(read(0, 0), address(1));
        assert_eq!(read(0, 1), 0);
        assert_eq!(read(1, 0), address(2));
        assert_eq!(read(1, 1), address(3));
        assert_eq!(read(1, 2), 0);
        assert_eq!(read(2, 511), address(515));
        assert_eq!(read(3, 0), address(516));
        assert_eq!(read(3, 1), 0);
        assert_eq!(&dma[4 * PAGE..4 * PAGE + image.len()], image);
        assert!(dma[4 * PAGE + image.len()..bytes]
            .iter()
            .all(|&byte| byte == 0));
        assert_eq!(dma[bytes], 0xff);
    }

    #[test]
    fn radix3_tables_map_separate_dma_segments() {
        let layout = GspRadix3Layout::compute(513 * 4096).unwrap();
        let mut tables = std::vec![0xff; layout.pt_bytes as usize];
        let base = 0x10000;
        let first = (0x4000_0000, 512 * 4096);
        let last = (0x8000_0000, 4096);
        assert_eq!(layout.write_tables(base, &[first], &mut tables), None);
        assert_eq!(
            layout.write_tables(base, &[first, (base, 4096)], &mut tables),
            None
        );
        assert!(tables.iter().all(|&byte| byte == 0xff));
        assert_eq!(
            layout.write_tables(base, &[first, last], &mut tables),
            Some(())
        );
        let entry = |at| u64::from_le_bytes(tables[at..at + 8].try_into().unwrap());
        assert_eq!(entry(0), base + 4096);
        assert_eq!(entry(4096 + 8), base + 3 * 4096);
        assert_eq!(entry(3 * 4096 - 8), first.0 + 511 * 4096);
        assert_eq!(entry(3 * 4096), last.0);
        assert_eq!(entry(3 * 4096 + 8), 0);
        let mut zeroed = std::vec![0; layout.pt_bytes as usize];
        assert_eq!(
            layout.write_zeroed_tables(base, &[first, last], &mut zeroed),
            Some(())
        );
        assert_eq!(tables, zeroed);
    }

    #[test]
    fn fwsec_frts_patches_only_the_input_and_command_selector() {
        let mut dmem = [0xa5; 256];
        dmem[0x13] = 2;
        dmem[0x14..0x18].copy_from_slice(&4u32.to_le_bytes());
        dmem[0x18..0x1c].copy_from_slice(&0x40u32.to_le_bytes());
        dmem[0x48..0x4c].copy_from_slice(&0xa0u32.to_le_bytes());
        dmem[0x4c..0x50].copy_from_slice(&48u32.to_le_bytes());
        let before = dmem;
        assert_eq!(patch_fwsec_frts(&mut dmem, 0x10, 0x1_ffe0_0000), Some(()));
        assert_eq!(dmem[0x6c..0x70], 0x15u32.to_le_bytes());
        let payload: [u32; 12] = core::array::from_fn(|word| {
            let at = 0xa0 + word * 4;
            u32::from_le_bytes(dmem[at..at + 4].try_into().unwrap())
        });
        assert_eq!(payload, [1, 24, 0, 0, 0, 2, 1, 20, 0x1f_fe00, 0x100, 2, 0]);
        assert_eq!(&dmem[..0x6c], &before[..0x6c]);
        assert_eq!(&dmem[0x70..0xa0], &before[0x70..0xa0]);
        assert_eq!(&dmem[0xd0..], &before[0xd0..]);

        dmem[0x4c..0x50].copy_from_slice(&47u32.to_le_bytes());
        let malformed = dmem;
        assert_eq!(patch_fwsec_frts(&mut dmem, 0x10, 0x1_ffe0_0000), None);
        assert_eq!(dmem, malformed);
        assert!(fwsec_frts_command(0).is_none());
        assert!(fwsec_frts_command(4097).is_none());
    }

    #[test]
    fn ga102_falcon_dma_orders_base_blocks_and_completion() {
        use super::super::registers::RegisterIo;
        use nv_rs_abi::NvStatus;
        struct Registers {
            status: u32,
            writes: std::vec::Vec<(u32, u32)>,
        }
        impl RegisterIo for Registers {
            fn read32(&mut self, address: u32) -> Result<u32, NvStatus> {
                assert_eq!(address, 0x87118);
                Ok(self.status)
            }
            fn write32(&mut self, address: u32, value: u32) -> Result<(), NvStatus> {
                self.writes.push((address, value));
                Ok(())
            }
        }
        let mut registers = Registers {
            status: 1,
            writes: std::vec::Vec::new(),
        };
        let transfer = Ga102FalconDma {
            source: 0x12_3456_7800,
            destination: 0,
            source_offset: 256,
            bytes: 512,
            secure_imem: true,
        };
        assert_eq!(
            transfer_ga102_falcon_dma(&mut registers, 0x87000, transfer, 2),
            Err(NvStatus(0x65))
        );
        assert!(registers.writes.is_empty());
        registers.status = 2;
        transfer_ga102_falcon_dma(&mut registers, 0x87000, transfer, 2).unwrap();
        assert_eq!(
            registers.writes,
            [
                (0x87110, 0x12345678),
                (0x87128, 0),
                (0x87114, 0),
                (0x8711c, 256),
                (0x87118, 0x614),
                (0x87114, 256),
                (0x8711c, 512),
                (0x87118, 0x614),
            ]
        );
    }

    #[test]
    fn ada_cold_boot_runs_fwsec_through_gsp_init_over_mock_mmio_and_dma() {
        use super::super::{
            fwsec_vbios::FwsecV3,
            gsp_image::AdaSec2Booter,
            gsp_rpc::{gmcapi_cmd, pack_gmcapi_620, unpack_gmcapi_620, GmcApiHeader},
            gsp_transport::R620QueueMemory,
            registers::RegisterIo,
        };
        use core::cell::Cell;
        use nv_rs_abi::NvStatus;

        struct Registers<'a> {
            stage: &'a Cell<u8>,
            booter_status: u32,
            wpr_already_up: bool,
            scrubber_handoff: u32,
            fwsec_halt_delay: u32,
            gsp_reset: u32,
            sec2_reset: u32,
            flush_ready: &'a Cell<bool>,
            flush_high_written: bool,
            ignore_flush_writes: bool,
        }
        impl RegisterIo for Registers<'_> {
            fn read32(&mut self, address: u32) -> Result<u32, NvStatus> {
                let stage = self.stage.get();
                Ok(match address {
                    0x100c40 if stage == 0 => 0xa500_0011,
                    0x100c10 if stage == 0 => 0,
                    0x1100f4 | 0x8400f4 => 1 << 31,
                    0x1103c0 => self.gsp_reset,
                    0x8403c0 => self.sec2_reset,
                    0x110624 | 0x110600 | 0x840624 | 0x840600 | 0x840044 | 0x110c04 => 0,
                    0x110118 | 0x840118 => 2,
                    0x110100 => {
                        if stage != 1 {
                            0
                        } else if self.fwsec_halt_delay == 0 {
                            1 << 4
                        } else {
                            self.fwsec_halt_delay -= 1;
                            0
                        }
                    }
                    0x840100 => u32::from(stage == 4) << 4,
                    0x1438 if stage == 1 => 0,
                    0x1fa828 if stage == 0 => u32::from(self.wpr_already_up) << 4,
                    0x1180fc if stage == 0 => self.scrubber_handoff,
                    0x1fa828 if stage == 1 => 0x20,
                    0x1fa824 if stage == 1 => 0x1000,
                    0x840040 => {
                        if stage == 4 {
                            self.booter_status
                        } else {
                            0
                        }
                    }
                    0x111388 if stage == 5 => 0x80,
                    0x110c80 if stage == 7 => 1,
                    _ => panic!("unexpected read {address:#x} at {stage}"),
                })
            }

            fn write32(&mut self, address: u32, value: u32) -> Result<(), NvStatus> {
                let current = self.stage.get();
                let next = match address {
                    0x100c40 if value == 0xa500_0001 && current == 0 => {
                        self.flush_high_written = true;
                        current
                    }
                    0x100c10 if value == 0x2345_6780 && current == 0 && self.flush_high_written => {
                        self.flush_ready.set(!self.ignore_flush_writes);
                        current
                    }
                    0x1103c0 => {
                        self.gsp_reset = value;
                        current
                    }
                    0x8403c0 => {
                        assert_eq!(current, 3);
                        self.sec2_reset = value;
                        current
                    }
                    0x110100 if value == 2 && current == 0 => 1,
                    0x111668 if value == 0x111 && current == 1 => 2,
                    0x110040 if value == 0x4000 && current == 2 => current,
                    0x110044 if value == 1 && current == 2 => 3,
                    0x840040 if value == 0x3000 && current == 3 => current,
                    0x840044 if value == 2 && current == 3 => current,
                    0x840100 if value == 2 && current == 3 => 4,
                    0x110080 if value == 0x1234 && current == 4 => 5,
                    0x110c84 if value == 0 && current == 5 => 6,
                    0x110c00 if value == 1 && current == 6 => 7,
                    0x110c84 if value == 1 && current == 7 => 8,
                    0x110084 | 0x840084 | 0x110624 | 0x11010c | 0x110600 | 0x110110 | 0x110128
                    | 0x110114 | 0x11011c | 0x110118 | 0x111210 | 0x11119c | 0x111198
                    | 0x111180 | 0x110104 | 0x840624 | 0x84010c | 0x840600 | 0x840110
                    | 0x840128 | 0x840114 | 0x84011c | 0x840118 | 0x841210 | 0x84119c
                    | 0x841198 | 0x841180 | 0x840104 => current,
                    _ => panic!("unexpected write {address:#x}={value:#x} at {current}"),
                };
                self.stage.set(next);
                Ok(())
            }
        }

        struct Dma<'a> {
            stage: &'a Cell<u8>,
            flush_ready: &'a Cell<bool>,
            response: [u8; 80],
            invalid_state: [u8; 80],
        }
        impl R620QueueMemory for Dma<'_> {
            fn read(&mut self, offset: usize, out: &mut [u8]) -> Result<(), NvStatus> {
                match offset {
                    0x41000 => {
                        assert_eq!(self.stage.get(), 5);
                        for (word, value) in out
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .zip([2u32, 0x80000, 4096, 127, 4096])
                        {
                            *word = value.to_le_bytes();
                        }
                    }
                    0x42000 => {
                        assert_eq!(self.stage.get(), 7);
                        let response = if self.flush_ready.get() {
                            &self.response
                        } else {
                            &self.invalid_state
                        };
                        out.copy_from_slice(&response[..out.len()]);
                    }
                    _ => panic!("unexpected DMA read {offset:#x}"),
                }
                Ok(())
            }

            fn write(&mut self, offset: usize, bytes: &[u8]) -> Result<(), NvStatus> {
                match offset {
                    0x2000 => {
                        assert_eq!(self.stage.get(), 6);
                        let (header, payload) = unpack_gmcapi_620(bytes).unwrap();
                        assert_eq!(header.command_id(), gmcapi_cmd::GSP_INIT);
                        assert_eq!(header.sequence, 17);
                        assert_eq!(payload, &0x2882_10de_0000_0001u64.to_le_bytes());
                    }
                    0x42000 => {
                        assert_eq!(self.stage.get(), 7);
                        assert_eq!(bytes, &0x5345_454eu32.to_le_bytes());
                    }
                    _ => panic!("unexpected DMA write {offset:#x}"),
                }
                Ok(())
            }
        }

        let fwsec = FwsecV3 {
            image: &[0; 768],
            signatures: &[0; 384],
            imem_size: 256,
            imem_phys: 0,
            imem_virt: 256,
            dmem_size: 512,
            dmem_phys: 0,
            signature_dmem_offset: 0,
            interface_offset: 0,
            engine_mask: 4,
            ucode_id: 9,
            signature_count: 1,
            signature_versions: 1,
        };
        let mut metadata = [0; 60];
        for (word, value) in metadata
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip([0u32, 256, 512, 512, 1, 256, 256, 256, 0, 528, 0, 1, 1, 3, 1])
        {
            *word = value.to_le_bytes();
        }
        let image = [0; 1024];
        let booter = AdaSec2Booter::parse(&image, &metadata, &[0; 384]).unwrap();
        let fwsec = super::super::fwsec_vbios::AdaFwsecDma::from_staged(&fwsec, 0x200000, 0x100000)
            .unwrap();
        let booter = booter.staged_load(0x300000).unwrap();
        let boot = AdaColdBoot {
            scrubber: None,
            fwsec: &fwsec,
            booter: &booter,
            wpr_meta_dma: 0x2_0000_3000,
            libos_args_dma: 0x1_0000_4000,
            sysmem_flush_dma: 0x0123_4567_8000,
            chip_id0: 0x197,
            app_version: 0x1234,
            poll_limit: 2,
            init_sequence: 17,
        };
        let mut payload = [0; 16];
        payload[..8].copy_from_slice(&0x1_2000_1010u64.to_le_bytes());
        payload[8..].copy_from_slice(&0x2_0000_0000u64.to_le_bytes());
        for (status, wpr_already_up, scrubber_handoff, fwsec_halt_delay, ignore_flush_writes) in [
            (0, false, 3 << 29, 0, false),
            (0, false, 3 << 29, 0, true),
            (0, false, 3 << 29, 3, false),
            (0, false, 3 << 29, 5, false),
            (9, false, 4 << 29, 0, false),
            (0, true, 3 << 29, 0, false),
            (0, false, 2 << 29, 0, false),
            (0, false, u32::MAX, 0, false),
        ] {
            let stage = Cell::new(0);
            let flush_ready = Cell::new(false);
            let mut regs = Registers {
                stage: &stage,
                booter_status: status,
                wpr_already_up,
                scrubber_handoff,
                fwsec_halt_delay,
                gsp_reset: 0,
                sec2_reset: 0,
                flush_ready: &flush_ready,
                flush_high_written: false,
                ignore_flush_writes,
            };
            let mut dma = Dma {
                stage: &stage,
                flush_ready: &flush_ready,
                response: [0; 80],
                invalid_state: [0; 80],
            };
            pack_gmcapi_620(
                &mut dma.response,
                GmcApiHeader::response(gmcapi_cmd::GSP_INIT, 16, 17, 0),
                &payload,
            )
            .unwrap();
            pack_gmcapi_620(
                &mut dma.invalid_state,
                GmcApiHeader::response(gmcapi_cmd::GSP_INIT, 0, 17, 0x40),
                &[],
            )
            .unwrap();
            let mut frame = std::vec![0; 65536];
            let mut exposed = false;
            let mut progress = None;
            let fwsec_retries = Cell::new(0);
            let result = boot.execute(
                &mut regs,
                &mut dma,
                &mut frame,
                &0x2882_10de_0000_0001u64.to_le_bytes(),
                || {
                    exposed = true;
                    Ok(())
                },
                |wait| {
                    assert_eq!(wait, AdaBootWait::FwsecHalt);
                    fwsec_retries.set(fwsec_retries.get() + 1);
                    fwsec_retries.get() <= 3
                },
                |current| progress = Some(current),
                |_, _| {},
            );
            assert_eq!(exposed, !wpr_already_up);
            if wpr_already_up {
                assert!(matches!(result, Err(NvStatus::STATE_IN_USE)));
                assert_eq!(stage.get(), 0);
                assert_eq!(progress, Some(AdaBootStage::CheckWpr));
            } else if scrubber_handoff == u32::MAX {
                assert!(matches!(result, Err(NvStatus(0xffff))));
                assert_eq!(stage.get(), 0);
            } else if scrubber_handoff >> 29 < 3 {
                assert!(matches!(result, Err(NvStatus::NOT_SUPPORTED)));
                assert_eq!(stage.get(), 0);
            } else if fwsec_halt_delay == 5 {
                assert!(matches!(result, Err(NvStatus(0x65))));
                assert_eq!(fwsec_retries.get(), 4);
                assert_eq!(progress, Some(AdaBootStage::FwsecFrts));
                assert_eq!(stage.get(), 1);
            } else if ignore_flush_writes {
                assert!(matches!(result, Err(NvStatus(0x40))));
                assert_eq!(progress, Some(AdaBootStage::InitRpc));
            } else if status == 0 {
                let (_, info) = result.unwrap();
                assert_eq!(fwsec_retries.get(), fwsec_halt_delay);
                assert_eq!(info.framebuffer_bytes, Some(0x2_0000_0000));
                assert_eq!(stage.get(), 8);
                assert_eq!(progress, Some(AdaBootStage::StaticInfo));
            } else {
                assert!(matches!(result, Err(NvStatus(0xffff))));
                assert_eq!(stage.get(), 4);
                assert_eq!(progress, Some(AdaBootStage::Sec2Load));
            }
        }
    }

    #[test]
    fn ada_r620_wpr_preserves_dma_addresses_and_applies_fb_heap_policy() {
        use super::super::gsp_image::AdaBootDescriptor;
        let desc = AdaBootDescriptor {
            bootloader_offset: 32768,
            bootloader_size: 2176,
            params_offset: 34944,
            params_size: 16,
            app_version: 123,
            manifest_offset: 0,
            monitor_data_offset: 2048,
            monitor_code_offset: 18432,
        };
        let firmware = AdaWprFirmware {
            radix3_dma: 0x20_0000,
            firmware_bytes: 0x0200_0000,
            bootloader_dma: 0x30_0000,
            bootloader_bytes: 36864,
            bootloader: &desc,
            signature_dma: 0x40_0000,
            signature_bytes: 4096,
        };
        let mut policy = AdaWprPolicy {
            pmu_non_wpr_bytes: 0,
            scrubber_supported: true,
            boost_clocks: true,
            paging_config: 3,
        };
        let bounds = AdaFramebufferBounds {
            usable_bytes: 8 << 30,
            mmu_lock: None,
        };
        let meta =
            init_ada_r620_wpr(bounds, Some((8 << 30) - (2 << 20)), &firmware, &policy).unwrap();
        assert_eq!(meta.vga_workspace_size, 128 << 10);
        assert_eq!(meta.frts_size, 1 << 20);
        assert_eq!(meta.frts_offset, (8 << 30) - (1 << 20) - (128 << 10));
        assert_eq!(meta.gsp_fw_heap_size, 167 << 20);
        assert_eq!(meta.paging_config(), 3);
        assert_eq!(meta.verified, 0);
        assert_eq!(meta.boot_count, 0);
        assert_eq!(meta.bootloader_code_offset, 18432);
        assert_eq!(meta.bootloader_data_offset, 2048);
        let mut output = [0; 256];
        meta.write_le_bytes(&mut output).unwrap();
        assert_eq!(&output[0x10..0x18], &0x20_0000u64.to_le_bytes());
        assert_eq!(&output[0x20..0x28], &0x30_0000u64.to_le_bytes());
        assert_eq!(&output[0x48..0x50], &0x40_0000u64.to_le_bytes());

        policy.scrubber_supported = false;
        let reserved = AdaFramebufferBounds {
            mmu_lock: Some(((8 << 30) - (100 << 20), (8 << 30) - 4096)),
            ..bounds
        };
        let capped = init_ada_r620_wpr(reserved, None, &firmware, &policy).unwrap();
        assert_eq!(capped.gsp_fw_wpr_end, (8 << 30) - (100 << 20));
        assert_eq!(capped.gsp_fw_heap_size, 120 << 20);
    }

    #[test]
    fn ada_framebuffer_reads_devinit_size_and_ignores_the_mmu_lock() {
        use super::super::registers::RegisterIo;
        use nv_rs_abi::NvStatus;
        struct Registers(std::collections::VecDeque<(u32, u32)>);
        impl RegisterIo for Registers {
            fn read32(&mut self, address: u32) -> Result<u32, NvStatus> {
                let (expected, value) = self.0.pop_front().expect("unexpected read");
                assert_eq!(address, expected);
                Ok(value)
            }
            fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
                panic!("framebuffer discovery must be read-only")
            }
        }
        // Only the usable-FB scratch is read: the MMU-lock registers (0x1fa7c8, 0x1fa82c,
        // 0x1fa830) are GA100-only (`memmgrReadMmuLock_ccda6f` on Ada), so a valid lock such
        // as the 256 MiB one an RTX 4090 reports after a reset must not cap WPR placement.
        let mut io = Registers([(0x1183a4, 24564)].into());
        let result = read_ada_framebuffer_bounds(&mut io).unwrap();
        assert_eq!(result.usable_bytes, 24564 << 20);
        assert_eq!(result.mmu_lock, None);
        assert!(io.0.is_empty());

        io.0 = [(0x1183a4, 8192)].into();
        assert_eq!(
            read_ada_framebuffer_bounds(&mut io).unwrap().usable_bytes,
            8 << 30
        );
        assert!(io.0.is_empty());

        io.0 = [(0x1183a4, 0)].into();
        assert_eq!(read_ada_framebuffer_bounds(&mut io), Err(NvStatus(0x55)));

        io.0 = [(0x820c04, 1)].into();
        assert_eq!(read_ada_vga_workspace(&mut io), Ok(None));
        assert!(io.0.is_empty());
        io.0 = [(0x820c04, 0), (0x625f04, 0x01ff_f008)].into();
        assert_eq!(read_ada_vga_workspace(&mut io), Ok(Some(0x1_fff0_0000)));
    }

    #[test]
    fn ada_riscv_handoff_orders_reset_scrub_bcr_and_mailboxes() {
        use super::super::registers::RegisterIo;
        use nv_rs_abi::NvStatus;

        struct Registers {
            samples: std::collections::VecDeque<u32>,
            writes: std::vec::Vec<(u32, u32)>,
        }
        impl RegisterIo for Registers {
            fn read32(&mut self, address: u32) -> Result<u32, NvStatus> {
                Ok(match address {
                    0x1100f4 => self.samples.pop_front().expect("HWCFG2 sample"),
                    0x1103c0 => self.writes.last().map_or(0x20, |write| write.1),
                    _ => panic!("unexpected read {address:#x}"),
                })
            }
            fn write32(&mut self, address: u32, value: u32) -> Result<(), NvStatus> {
                self.writes.push((address, value));
                Ok(())
            }
        }

        let mut regs = Registers {
            samples: [0, 1 << 12, 1 << 13].into(),
            writes: std::vec::Vec::new(),
        };
        prepare_ada_riscv_boot(&mut regs, 0x1234_5566_7788, || false, || true).unwrap();
        assert!(regs.samples.is_empty());
        assert_eq!(
            regs.writes,
            [
                (0x1103c0, 0x21),
                (0x1103c0, 0x20),
                (0x111668, 0x111),
                (0x110040, 0x5566_7788),
                (0x110044, 0x1234),
            ],
        );

        regs.writes.clear();
        regs.samples = [1 << 31, 1 << 12].into();
        assert_eq!(
            prepare_ada_riscv_boot(&mut regs, 0x1000, || false, || false),
            Err(NvStatus(0x65)),
        );
        assert_eq!(regs.writes, [(0x1103c0, 0x21), (0x1103c0, 0x20)]);
    }

    #[test]
    fn gsp_hs_binary_callback_follows_ga102_load_then_core_resume() {
        use super::super::registers::RegisterIo;
        use nv_rs_abi::NvStatus;

        struct Registers {
            writes: std::vec::Vec<(u32, u32)>,
        }
        impl RegisterIo for Registers {
            fn read32(&mut self, address: u32) -> Result<u32, NvStatus> {
                Ok(match address {
                    0x1100f4 => 1 << 31,
                    0x1103c0 => self.writes.last().map_or(0x20, |write| write.1),
                    0x110118 | 0x110600 | 0x110624 => 2,
                    0x110040 => 1 << 31,
                    0x110100 => 1 << 4,
                    0x111388 => 1 << 7,
                    0x1180f8 => 1 << 26,
                    0x840100 | 0x840040 => 0,
                    _ => panic!("unexpected read {address:#x}"),
                })
            }
            fn write32(&mut self, address: u32, value: u32) -> Result<(), NvStatus> {
                self.writes.push((address, value));
                Ok(())
            }
        }

        let mut payload = [0u8; GspHsBinaryParams::BYTES];
        let words: [(usize, u32); 9] = [
            (32, 0x100),
            (36, 0x200),
            (40, 0x200),
            (44, u32::MAX),
            (48, 0x300),
            (52, 0x100),
            (56, 0x40),
            (60, 0x7),
            (64, 0x9),
        ];
        payload[0..8].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
        payload[8..16].copy_from_slice(&0x1_0000_1000u64.to_le_bytes());
        for (offset, value) in words {
            payload[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        let params = GspHsBinaryParams::decode(&payload).unwrap();
        assert_eq!(params.imem_phys, 0x1_0000_0000);
        assert_eq!(params.ucode_id, 9);
        assert_eq!(
            GspHsBinaryParams::decode(&payload[..79]),
            Err(NvStatus::INVALID_ARGUMENT)
        );

        let mut regs = Registers {
            writes: std::vec::Vec::new(),
        };
        let mut stages = std::vec::Vec::new();
        load_and_execute_hs_binary(
            &mut regs,
            &params,
            0x1234_5566_7788,
            0x77,
            0xabcd,
            8,
            &|_| false,
            &mut |stage| stages.push(stage),
        )
        .unwrap();
        assert_eq!(stages.last(), Some(&AdaBootStage::HsDone));
        let w = &regs.writes;
        let pos = |address: u32, value: u32| {
            w.iter()
                .position(|&write| write == (address, value))
                .unwrap_or_else(|| panic!("missing write {address:#x}={value:#x}"))
        };
        // LOCAL_FB + PHYSICAL transcfg, then PKC, MAILBOX0 sentinel and BOOTVEC.
        assert_eq!(w.iter().find(|x| x.0 == 0x110600).unwrap().1, 0x4);
        let imem_dma = pos(0x110118, (6 << 8) | (1 << 4) | (1 << 2));
        let pkc = pos(0x111210, 0x40);
        let sentinel = pos(0x110040, 0xfe);
        let bootvec = pos(0x110104, 0x100);
        let start = pos(0x110100, 2);
        let sec2_start = pos(0x840100, 2);
        let fw_os = pos(0x110080, 0x77);
        assert!(imem_dma < pkc && pkc < sentinel && sentinel < bootvec && bootvec < start);
        assert!(start < pos(0x111668, 0x111));
        assert!(pos(0x111668, 0x111) < sec2_start && sec2_start < fw_os);
        assert!(w.contains(&(0x111198, 9)));
        assert!(w.contains(&(0x11119c, 7)));
        assert!(w.contains(&(0x111180, 1)));
    }

    #[test]
    fn ada_boot_accepts_active_or_processor_suspended() {
        use super::super::registers::RegisterIo;
        use nv_rs_abi::NvStatus;

        struct Registers {
            active: bool,
            suspended: bool,
            published: bool,
        }
        impl RegisterIo for Registers {
            fn read32(&mut self, address: u32) -> Result<u32, NvStatus> {
                assert!(self.published);
                Ok(match address {
                    0x111388 => u32::from(self.active) << 7,
                    0x110040 if !self.active => u32::from(self.suspended) << 31,
                    _ => panic!("unexpected read {address:#x}"),
                })
            }
            fn write32(&mut self, address: u32, value: u32) -> Result<(), NvStatus> {
                assert_eq!((address, value), (0x110080, 0x1234));
                self.published = true;
                Ok(())
            }
        }

        for (active, suspended, expected) in [
            (true, false, Ok(())),
            (false, true, Ok(())),
            (false, false, Err(NvStatus(0x55))),
        ] {
            let mut regs = Registers {
                active,
                suspended,
                published: false,
            };
            assert_eq!(verify_ada_riscv_started(&mut regs, 0x1234), expected);
        }
    }

    #[test]
    fn libos_init_arg_encodes_tag_and_fields() {
        let arg = LibosMemoryRegionInitArgument::new(
            *b"LOGINIT\0",
            0x8000_0000,
            0x1_0000,
            LibosMemoryRegionKind::Radix3,
            LibosMemoryRegionLoc::Sysmem,
        );
        // `_nv016049rm` / `_nv016050rm` stops at NUL: 7 bytes shifted, NOT 8.
        assert_eq!(arg.id8, 0x004c_4f47_494e_4954);
        assert_eq!(encode_libos_id8(b"LOGRM\0\0\0"), 0x0000_004c_4f47_524d);
        assert_eq!(arg.kind, 2);
        assert_eq!(arg.loc, 1);
    }

    #[test]
    fn gsp_firmware_chip_family_matches_580_header() {
        assert_eq!(GspFirmwareChipFamily::Tu10x as u32, 1);
        assert_eq!(
            GspFirmwareChipFamily::Ga100.gsp_firmware_name(),
            "gsp_tu10x"
        );
        assert_eq!(
            GspFirmwareChipFamily::Ga10x.gsp_firmware_name(),
            "gsp_ga10x"
        );
        assert_eq!(GspFirmwareChipFamily::Gh100.as_str(), "gh100");
        assert_eq!(GspFirmwareChipFamily::Gb20y as u32, 12);
        assert_eq!(
            GspFirmwareChipFamily::Gb20y.gsp_firmware_name(),
            "gsp_ga10x"
        );
        assert_eq!(GspFirmwareChipFamily::Null.gsp_firmware_name(), "");
    }

    #[test]
    fn gsp_wpr_heap_and_carveout_match_nv041332_and_nv041361() {
        // 16 GiB FB -> 16 * 0x18000 = 0x180000 -> aligned 0x200000 + 0x6000000 = 0x6200000
        assert_eq!(
            calculate_wpr_heap_size(16 << 30, 0, 64, 512, u32::MAX, 0, 0),
            0x0620_0000
        );
        // 80 GiB FB (H100) -> 80 * 0x18000 = 0x780000 -> aligned 0x800000 + 0x6000000 = 0x6800000
        assert_eq!(
            calculate_wpr_heap_size(80 << 30, 0, 64, 512, u32::MAX, 0, 0),
            0x0680_0000
        );
        // Override clamped to [min_mb, max_mb]
        assert_eq!(
            calculate_wpr_heap_size(80 << 30, 32, 64, 512, u32::MAX, 0, 0),
            64 << 20
        );
        assert_eq!(
            calculate_wpr_heap_size(80 << 30, 1024, 64, 512, u32::MAX, 0, 0),
            512 << 20
        );
        // Carveout disabled vs forced vs explicit override
        assert_eq!(calculate_wpr_carveout_size(0, 0, 0x0b00_0000), (0, false));
        assert_eq!(
            calculate_wpr_carveout_size(0x8000_0000, 0, 0x0b00_0000),
            (0x0b00_0000, true)
        );
        assert_eq!(
            calculate_wpr_carveout_size(0, 2, 0x0b00_0000),
            (0x1600_0000, true)
        );
        assert_eq!(
            calculate_wpr_carveout_size(0x8000_0040, 0, 0),
            (0x0400_0000, true)
        );
    }

    #[test]
    fn riscv_bootstrap_sequences_match_tu102_and_gh100_blackwell() {
        extern crate std;
        use std::collections::BTreeMap;
        use std::vec::Vec;
        struct MockIo {
            regs: BTreeMap<u32, u32>,
            writes: Vec<(u32, u32)>,
        }
        impl crate::gpu::registers::RegisterIo for MockIo {
            fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
                Ok(self.regs.get(&offset).copied().unwrap_or(0))
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), nv_rs_abi::NvStatus> {
                self.regs.insert(offset, value);
                self.writes.push((offset, value));
                Ok(())
            }
        }

        // GH100/GB100/GB202 BCR sequence (`_nv041222rm`)
        let mut io = MockIo {
            regs: BTreeMap::new(),
            writes: Vec::new(),
        };
        let args = GspRiscvBootstrapArgs {
            class: GspBootstrapClass::Gh100Blackwell,
            wpr_meta_dma: 0x0000_0001_2345_6000,
            libos_args_dma: 0,
            bootloader_dma: 0x0000_0002_0000_0000,
            bootloader_code_offset: 0x1000,
            bootloader_data_offset: 0x2000,
            bootloader_manifest_offset: 0x3000,
            os_version: 0x580,
            cc_scratch_val: 0xdead_beef,
        };
        bootstrap_riscv_os_early(&mut io, &args).unwrap();
        assert_eq!(io.regs[&riscv_reg::NV_PGSP_FALCON_MAILBOX0], 0x2345_6000);
        assert_eq!(io.regs[&riscv_reg::NV_PGSP_FALCON_MAILBOX1], 0x0000_0001);
        assert_eq!(io.regs[&riscv_reg::NV_PGSP_FALCON_SCRATCH], 0xdead_beef);
        assert_eq!(
            io.regs[&riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_FMCDATA_LO],
            0x0200_0020
        );
        assert_eq!(
            io.regs[&riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_FMCCODE_LO],
            0x0200_0010
        );
        assert_eq!(
            io.regs[&riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_PKCPARAM_LO],
            0x0200_0030
        );
        assert_eq!(
            io.regs[&riscv_reg::NV_PRISCV_RISCV_BCR_DMACFG],
            riscv_reg::BCR_DMACFG_VALUE
        );
        assert_eq!(
            io.regs[&riscv_reg::NV_PRISCV_RISCV_BCR_CTRL],
            riscv_reg::BCR_CTRL_RISCV_BRFETCH
        );
        assert_eq!(
            io.regs[&riscv_reg::NV_PRISCV_RISCV_CPUCTL],
            riscv_reg::RISCV_CPUCTL_STARTCPU
        );

        // Poll in progress -> false, then MAILBOX0=0 + HWCFG2[13]=0 -> true (`_nv013979rm`)
        assert_eq!(
            poll_gh100_bcr_boot_done(&mut io, args.wpr_meta_dma),
            Ok(false)
        );
        io.regs.insert(riscv_reg::NV_PGSP_FALCON_MAILBOX0, 0);
        io.regs.insert(riscv_reg::NV_PGSP_FALCON_HWCFG2, 0);
        assert_eq!(
            poll_gh100_bcr_boot_done(&mut io, args.wpr_meta_dma),
            Ok(true)
        );
    }

    #[test]
    fn reset_gsp_falcon_matches_kflcn_reset_tu102() {
        extern crate std;
        use std::collections::BTreeMap;
        struct MockIo {
            regs: BTreeMap<u32, u32>,
            writes: std::vec::Vec<(u32, u32)>,
        }
        impl crate::gpu::registers::RegisterIo for MockIo {
            fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
                Ok(self.regs.get(&offset).copied().unwrap_or(0))
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), nv_rs_abi::NvStatus> {
                self.regs.insert(offset, value);
                self.writes.push((offset, value));
                Ok(())
            }
        }

        // A scrubber that never finishes must fail: the caller frees device-visible buffers
        // only when this returns Ok.
        let mut stuck = MockIo {
            regs: BTreeMap::new(),
            writes: std::vec::Vec::new(),
        };
        stuck.regs.insert(riscv_reg::NV_PGSP_FALCON_ENGINE, 0x2);
        stuck.regs.insert(
            riscv_reg::NV_PGSP_FALCON_DMACTL,
            riscv_reg::FALCON_DMACTL_IMEM_SCRUBBING,
        );
        assert_eq!(reset_gsp_falcon(&mut stuck), Err(nv_rs_abi::NvStatus(0x65)));

        // RESET_READY then scrubbers done: exactly two `ENGINE.RESET` writes, assert then
        // release, with the other bits preserved.
        let mut io = MockIo {
            regs: BTreeMap::new(),
            writes: std::vec::Vec::new(),
        };
        io.regs.insert(
            riscv_reg::NV_PGSP_FALCON_HWCFG2,
            riscv_reg::FALCON_HWCFG2_RESET_READY,
        );
        io.regs.insert(riscv_reg::NV_PGSP_FALCON_ENGINE, 0x2);
        assert_eq!(reset_gsp_falcon(&mut io), Ok(()));
        assert_eq!(
            io.writes,
            std::vec::Vec::from([
                (riscv_reg::NV_PGSP_FALCON_ENGINE, 0x3),
                (riscv_reg::NV_PGSP_FALCON_ENGINE, 0x2),
            ])
        );
    }

    #[test]
    fn multi_gen_wpr_params_classes_scrubber_and_gh100_reset_match_580_rea() {
        use crate::gpu::chip_arch::{ArchFamily, BootId};
        let tu102 = BootId::from_pmc_boot(0x1620_00a1, 0x1620_0000)
            .profile()
            .unwrap();
        let ga100 = BootId::from_pmc_boot(0x1700_00a1, 0x1700_0000)
            .profile()
            .unwrap();
        let ga102 = BootId::from_pmc_boot(0x1720_00a1, 0x1720_0000)
            .profile()
            .unwrap();
        let ad102 = BootId::from_pmc_boot(0x1920_00a1, 0x1920_0000)
            .profile()
            .unwrap();
        let gh100 = BootId::from_pmc_boot(0x1800_00a1, 0x1800_0000)
            .profile()
            .unwrap();
        let gb100 = BootId::from_pmc_boot(0x1a00_00a1, 0x1a00_0000)
            .profile()
            .unwrap();
        let gb202 = BootId::from_pmc_boot(0x1b20_00a1, 0x1b20_0000)
            .profile()
            .unwrap();

        let p_tu = wpr_params_for_profile(&tu102, false);
        assert_eq!(
            (p_tu.heap_min_mb, p_tu.heap_max_mb, p_tu.heap_extra_bytes),
            (64, 256, 0)
        );
        assert!(p_tu.uses_legacy_hs_falcon && p_tu.has_tu102_debug_fuse);

        let p_ga100 = wpr_params_for_profile(&ga100, false);
        assert_eq!(p_ga100.frts_size, 0);
        assert_eq!(p_ga100.wpr2_size_cap, None);
        assert!(p_ga100.uses_legacy_hs_falcon);

        let p_ga102 = wpr_params_for_profile(&ga102, false);
        assert_eq!(
            (
                p_ga102.heap_min_mb,
                p_ga102.heap_max_mb,
                p_ga102.heap_extra_bytes
            ),
            (88, 280, 0x160_0000)
        );
        assert_eq!(p_ga102.frts_size, 0x10_0000);
        assert_eq!(p_ga102.wpr2_size_cap, Some(0x1000_0000));

        let p_ad = wpr_params_for_profile(&ad102, false);
        assert!(p_ad.needs_ad102_scrubber);

        assert_eq!(
            wpr_params_for_profile(&gh100, false).non_wpr_heap_size,
            0x20_0000
        );
        assert_eq!(
            wpr_params_for_profile(&gb100, false).non_wpr_heap_size,
            0x20_0000
        );
        assert_eq!(
            wpr_params_for_profile(&gb202, false).non_wpr_heap_size,
            0x23_0000
        );

        assert_eq!(gsp_classes_for_profile(&tu102).unwrap().compute, 0xc5c0);
        assert_eq!(gsp_classes_for_profile(&ga100).unwrap().compute, 0xc6c0);
        assert_eq!(gsp_classes_for_profile(&ga102).unwrap().compute, 0xc7c0);
        assert_eq!(gsp_classes_for_profile(&ad102).unwrap().compute, 0xc9c0);
        assert_eq!(gsp_classes_for_profile(&gh100).unwrap().compute, 0xcbc0);
        assert_eq!(gsp_classes_for_profile(&gb202).unwrap().compute, 0xcdc0);

        for fam in [
            ArchFamily::Turing,
            ArchFamily::Ampere,
            ArchFamily::Ada,
            ArchFamily::Hopper,
            ArchFamily::Blackwell1,
            ArchFamily::Blackwell2,
        ] {
            assert!(reset_gsp_falcon_applies_to(fam));
        }

        struct GhMock {
            engine: u32,
            scrub: u32,
            fuse: u32,
            mbox0: u32,
        }
        impl crate::gpu::registers::RegisterIo for GhMock {
            fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
                Ok(match offset {
                    riscv_reg::NV_PGSP_FALCON_HWCFG2 => riscv_reg::FALCON_HWCFG2_RESET_READY,
                    riscv_reg::NV_PGSP_FALCON_ENGINE => self.engine,
                    riscv_reg::NV_PGSP_FALCON_DMACTL => 0,
                    0x0011_80fc => self.scrub,
                    0x0002_174c => self.fuse,
                    riscv_reg::NV_PGSP_FALCON_MAILBOX0 => self.mbox0,
                    _ => 0,
                })
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), nv_rs_abi::NvStatus> {
                if offset == riscv_reg::NV_PGSP_FALCON_ENGINE {
                    // Assert (bit 0 = 1) -> RESET_STATUS[10:8] = 0; deassert (0) -> 2.
                    self.engine = if (value & 1) != 0 {
                        value & !(7 << 8)
                    } else {
                        (value & !(7 << 8)) | (2 << 8)
                    };
                } else if offset == riscv_reg::NV_PGSP_FALCON_MAILBOX0 {
                    self.mbox0 = value;
                }
                Ok(())
            }
        }
        let mut gh = GhMock {
            engine: 2 << 8,
            scrub: 0x5fff_ffff,
            fuse: 0,
            mbox0: GSP_CC_HANDSHAKE_READY,
        };
        assert_eq!(
            reset_gsp_falcon_for_family(&mut gh, ArchFamily::Hopper),
            Ok(())
        );
        assert_eq!(ad102_scrubber_needed(&mut gh), Ok(true));
        gh.scrub = 0x6000_0000;
        assert_eq!(ad102_scrubber_needed(&mut gh), Ok(false));
        assert_eq!(tu102_is_debug_mode(&mut gh), Ok(true));
        gh.fuse = 1;
        assert_eq!(tu102_is_debug_mode(&mut gh), Ok(false));
        assert_eq!(complete_cc_boot_handshake(&mut gh, 4), Ok(()));
        assert_eq!(gh.mbox0, GSP_CC_HANDSHAKE_ACK);
    }

    #[test]
    fn libos_log_ring_decode_and_format_match_nv042398_and_nv042399() {
        // 8-qword ring (put + 7 data slots = 64 bytes).
        let mut buf = [0u8; 64];
        let wr_q = |b: &mut [u8], idx: usize, v: u64| {
            b[idx * 8..idx * 8 + 8].copy_from_slice(&v.to_le_bytes());
        };
        // Record 0: 1 arg (0x1234), meta_offset=0x100, task=3, entry_qwords=3, ts=1000
        wr_q(&mut buf, 1, 0x1234);
        wr_q(&mut buf, 2, (3u64 << 56) | (3u64 << 48) | 0x100);
        wr_q(&mut buf, 3, 1000);
        // Record 1: 0 args, meta_offset=0x200, task=5, entry_qwords=2, ts=2000
        wr_q(&mut buf, 4, (5u64 << 56) | (2u64 << 48) | 0x200);
        wr_q(&mut buf, 5, 2000);
        wr_q(&mut buf, 0, 5); // put = 5 qwords

        let mut cursor = LibosLogCursor::new();
        let mut recs = [LibosLogRecord {
            timestamp: 0,
            meta_offset: 0,
            task_id: 0,
            arg_count: 0,
            args: [0; LIBOS_LOG_MAX_ARGS],
        }; 4];
        let n = cursor.drain(&buf, &mut recs);
        assert_eq!(n, 2);
        assert_eq!(recs[0].timestamp, 1000);
        assert_eq!(recs[0].task_id, 3);
        assert_eq!(recs[0].meta_offset, 0x100);
        assert_eq!(recs[0].arg_count, 1);
        assert_eq!(recs[0].args[0], 0x1234);
        assert_eq!(recs[1].timestamp, 2000);
        assert_eq!(recs[1].task_id, 5);
        assert_eq!(cursor.last_put, 5);

        let mut line = [0u8; 64];
        let len = format_libos_record(
            b"rc=%d addr=%p hex=0x%X",
            &[(-5i64) as u64, 0x1000, 0xab],
            &mut line,
        );
        assert_eq!(&line[..len], b"rc=-5 addr=0x1000 hex=0xAB");
    }

    /// GSP mailbox 0 after `suspend_after` service polls, and the WPR2 high bound.
    struct UnloadRegisters {
        polls: u32,
        suspend_after: Option<u32>,
        mailbox_dead: bool,
        wpr2_hi: u32,
    }

    impl crate::gpu::registers::RegisterIo for UnloadRegisters {
        fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
            match offset {
                riscv_reg::NV_PGSP_FALCON_MAILBOX0 if self.mailbox_dead => Ok(u32::MAX),
                riscv_reg::NV_PGSP_FALCON_MAILBOX0 => Ok(match self.suspend_after {
                    Some(after) if self.polls >= after => 1 << 31,
                    _ => 0,
                }),
                riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI => Ok(self.wpr2_hi),
                _ => panic!("unexpected read {offset:#x}"),
            }
        }
        fn write32(&mut self, offset: u32, _: u32) -> Result<(), nv_rs_abi::NvStatus> {
            panic!("unexpected write {offset:#x}")
        }
    }

    #[test]
    fn ada_unload_wait_services_every_message_until_the_processor_suspends() {
        use nv_rs_abi::NvStatus;
        // kgspWaitForProcessorSuspend(bProcessRpcs = TRUE): messages are serviced between
        // mailbox polls until LIBOS_INTERRUPT_PROCESSOR_SUSPENDED (bit 31) appears.
        let mut io = UnloadRegisters {
            polls: 0,
            suspend_after: Some(5),
            mailbox_dead: false,
            wpr2_hi: 0,
        };
        assert_eq!(
            AdaNormalUnload::wait_for_suspend(&mut io, |io| {
                io.polls += 1;
                Ok(true)
            }),
            Ok(())
        );
        assert_eq!(io.polls, 5);
        // A message the host cannot service ends the wait with its status, the deadline
        // with 0x65, and a mailbox that reads all ones with 0xffff.
        io.polls = 0;
        assert_eq!(
            AdaNormalUnload::wait_for_suspend(&mut io, |io| {
                io.polls += 1;
                if io.polls == 3 {
                    Err(NvStatus::NOT_SUPPORTED)
                } else {
                    Ok(true)
                }
            }),
            Err(NvStatus::NOT_SUPPORTED)
        );
        io.polls = 0;
        assert_eq!(
            AdaNormalUnload::wait_for_suspend(&mut io, |io| {
                io.polls += 1;
                Ok(io.polls < 2)
            }),
            Err(NvStatus(0x65))
        );
        io.mailbox_dead = true;
        assert_eq!(
            AdaNormalUnload::wait_for_suspend(&mut io, |_| Ok(true)),
            Err(NvStatus(0xffff))
        );
    }

    #[test]
    fn ada_unload_tears_down_after_a_failed_suspend_like_kgsp_unload_rm() {
        use nv_rs_abi::NvStatus;
        let mut io = UnloadRegisters {
            polls: 0,
            suspend_after: None,
            mailbox_dead: false,
            wpr2_hi: 0x5ff3_0000 >> 4,
        };
        let mut torn_down = 0;
        // Suspended: the teardown runs and its status is the result.
        assert_eq!(
            AdaNormalUnload::teardown_after_suspend(&mut io, Ok(()), |_| {
                torn_down += 1;
                Ok(())
            }),
            Ok(())
        );
        assert_eq!(
            AdaNormalUnload::teardown_after_suspend(&mut io, Ok(()), |_| {
                torn_down += 1;
                Err(NvStatus(0xffff))
            }),
            Err(NvStatus(0xffff))
        );
        // GSP_SUSPEND not acknowledged (deadline, unserviceable message, failed send):
        // kgspTeardown runs anyway, with WPR2 up or already down.
        for wpr2_hi in [0x5ff3_0000 >> 4, 0] {
            io.wpr2_hi = wpr2_hi;
            for failure in [NvStatus(0x65), NvStatus::NOT_SUPPORTED] {
                assert_eq!(
                    AdaNormalUnload::teardown_after_suspend(&mut io, Err(failure), |_| {
                        torn_down += 1;
                        Ok(())
                    }),
                    Ok(())
                );
            }
        }
        assert_eq!(torn_down, 6);
        // A GPU that no longer answers is left alone: the suspend status comes back and
        // nothing is torn down.
        for dead in [u32::MAX, 0xbadf_5040] {
            io.wpr2_hi = dead;
            assert_eq!(
                AdaNormalUnload::teardown_after_suspend(&mut io, Err(NvStatus(0xffff)), |_| {
                    panic!("teardown of an inaccessible GPU")
                }),
                Err(NvStatus(0xffff))
            );
        }
        // After an acknowledged suspend nothing is probed: the teardown runs and checks
        // WPR2 itself (Booter Unload).
        assert_eq!(
            AdaNormalUnload::teardown_after_suspend(&mut io, Ok(()), |_| {
                torn_down += 1;
                Ok(())
            }),
            Ok(())
        );
        assert_eq!(torn_down, 7);
    }

    /// GSP CPUCTL values in poll order (the last repeats), the scratch PLM and GFW_BOOT.
    struct GfwRegisters {
        cpuctl: std::vec::Vec<u32>,
        plm: u32,
        gfw_boot: u32,
        reads: std::vec::Vec<u32>,
    }

    impl crate::gpu::registers::RegisterIo for GfwRegisters {
        fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
            self.reads.push(offset);
            Ok(match offset {
                gfw_boot_reg::GSP_FALCON_CPUCTL => {
                    if self.cpuctl.len() > 1 {
                        self.cpuctl.remove(0)
                    } else {
                        self.cpuctl[0]
                    }
                }
                gfw_boot_reg::GROUP_05_PRIV_LEVEL_MASK => self.plm,
                gfw_boot_reg::GFW_BOOT => self.gfw_boot,
                _ => panic!("unexpected read {offset:#x}"),
            })
        }
        fn write32(&mut self, offset: u32, _: u32) -> Result<(), nv_rs_abi::NvStatus> {
            panic!("the GFW-boot wait writes nothing ({offset:#x})")
        }
    }

    #[test]
    fn gfw_boot_wait_matches_gpu_wait_for_gfw_boot_complete_tu102() {
        use nv_rs_abi::NvStatus;
        let wait = |cpuctl: &[u32], plm: u32, gfw_boot: u32, polls: u32| {
            let mut io = GfwRegisters {
                cpuctl: cpuctl.to_vec(),
                plm,
                gfw_boot,
                reads: std::vec::Vec::new(),
            };
            let mut left = polls;
            let seen = wait_for_gfw_boot_complete(&mut io, || {
                left = left.saturating_sub(1);
                left != 0
            })
            .unwrap();
            (seen, seen.status(), io.reads)
        };
        use gfw_boot_reg::{
            GFW_BOOT, GROUP_05_PRIV_LEVEL_MASK as PLM, GSP_FALCON_CPUCTL as CPUCTL,
        };
        // Booted card: the falcon has halted, the PLM is lowered, progress 0xff.
        let (seen, status, reads) = wait(&[0x10], 0x1, 0xff, 100);
        assert_eq!(
            seen,
            GfwBootWait {
                halted: true,
                progress: Some(0xff)
            }
        );
        assert_eq!(status, Ok(()));
        assert_eq!(reads, [CPUCTL, PLM, GFW_BOOT]);
        // Right after an FLR: FWSEC-LIC still runs, then halts.
        let (seen, status, reads) = wait(&[0, 0x2, 0, 0x12], 0xf, 0x0000_a5ff, 100);
        assert_eq!(
            (seen.halted, seen.progress, status),
            (true, Some(0xff), Ok(()))
        );
        assert_eq!(reads.iter().filter(|&&offset| offset == CPUCTL).count(), 4);
        // Halted, PLM still raised: progress 0 without touching GFW_BOOT (NOT_READY).
        let (seen, status, reads) = wait(&[0x10], 0xe, 0xff, 100);
        assert_eq!((seen.progress, status), (Some(0), Err(NvStatus(0x55))));
        assert_eq!(reads, [CPUCTL, PLM]);
        // Halted, PLM lowered, boot not complete.
        let (_, status, _) = wait(&[0x10], 0x1, 0x7f, 100);
        assert_eq!(status, Err(NvStatus(0x55)));
        // Never halts: the deadline ends the poll, progress is read anyway, TIMEOUT wins.
        let (seen, status, reads) = wait(&[0], 0x1, 0xff, 5);
        assert_eq!(
            (seen.halted, seen.progress, status),
            (false, Some(0xff), Err(NvStatus(0x65)))
        );
        assert_eq!(reads.iter().filter(|&&offset| offset == CPUCTL).count(), 5);
        // A GPU that does not answer is never reported booted.
        let (seen, status, _) = wait(&[u32::MAX], u32::MAX, u32::MAX, 3);
        assert_eq!(
            (seen.halted, seen.progress, status),
            (false, None, Err(NvStatus(0x65)))
        );
        let (seen, status, _) = wait(&[0x10], 0x1, 0xbadf_1100, 3);
        assert_eq!((seen.progress, status), (None, Err(NvStatus(0xffff))));
        let (seen, _, _) = wait(&[0xbadf_0010, 0x10], 0x1, 0xff, 3);
        assert_eq!(
            seen,
            GfwBootWait {
                halted: true,
                progress: Some(0xff)
            }
        );
        assert_eq!(GFW_BOOT_COMPLETION_TIMEOUT_US, 2_050_000);
    }
}

/// Exact 580.178.04 `nv_firmware_chip_family_t` enum from `common/inc/nv-firmware.h`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GspFirmwareChipFamily {
    Null = 0,
    Tu10x = 1,
    Tu11x = 2,
    Ga100 = 3,
    Ga10x = 4,
    Ad10x = 5,
    Gh100 = 6,
    Gb10x = 8,
    Gb20x = 9,
    Gb10y = 11,
    Gb20y = 12,
}

/// Hardware boot mechanism used by a GSP-RM chip family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GspBootMode {
    /// VBIOS PROM FWSEC-FRTS + SEC2 Booter Load + RISC-V bootloader (Turing, Ampere, Ada).
    FwsecBooter,
    /// Direct RISC-V FMC BootROM handshake (Hopper, Blackwell).
    Fmc,
}

impl GspFirmwareChipFamily {
    /// Returns the hardware boot mechanism for this GSP-RM family, or `None` for `Null`.
    pub const fn boot_mode(self) -> Option<GspBootMode> {
        match self {
            Self::Null => None,
            Self::Tu10x | Self::Tu11x | Self::Ga100 | Self::Ga10x | Self::Ad10x => {
                Some(GspBootMode::FwsecBooter)
            }
            Self::Gh100 | Self::Gb10x | Self::Gb20x | Self::Gb10y | Self::Gb20y => {
                Some(GspBootMode::Fmc)
            }
        }
    }

    /// Resolves the 580.178.04 `nv_firmware_chip_family_t` from a decoded [`super::chip_arch::BootId`].
    pub const fn from_boot_id(boot: &super::chip_arch::BootId) -> Self {
        use super::chip_arch::ArchFamily;
        let Some(family) = boot.arch_family() else {
            return Self::Null;
        };
        match (family, boot.implementation) {
            (ArchFamily::Turing, 7 | 8) => Self::Tu11x,
            (ArchFamily::Turing, _) => Self::Tu10x,
            (ArchFamily::Ampere, 0) => Self::Ga100,
            (ArchFamily::Ampere, _) => Self::Ga10x,
            (ArchFamily::Ada, _) => Self::Ad10x,
            (ArchFamily::Hopper, _) => Self::Gh100,
            (ArchFamily::Blackwell1, 0xb) => Self::Gb10y,
            (ArchFamily::Blackwell1, _) => Self::Gb10x,
            (ArchFamily::Blackwell2, 0xb) => Self::Gb20y,
            (ArchFamily::Blackwell2 | ArchFamily::Rubin, _) => Self::Gb20x,
            _ => Self::Null,
        }
    }

    /// Matches `nv_firmware_chip_family_to_string()` in 580.178.04 `nv-firmware.h`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Null => "",
            Self::Tu10x => "tu10x",
            Self::Tu11x => "tu11x",
            Self::Ga100 => "ga100",
            Self::Ga10x => "ga10x",
            Self::Ad10x => "ad10x",
            Self::Gh100 => "gh100",
            Self::Gb10x => "gb10x",
            Self::Gb20x => "gb20x",
            Self::Gb10y => "gb10y",
            Self::Gb20y => "gb20y",
        }
    }

    /// Matches `nv_firmware_for_chip_family(NV_FIRMWARE_TYPE_GSP, ...)` in 580.178.04 `nv-firmware.h`.
    pub const fn gsp_firmware_name(self) -> &'static str {
        match self {
            Self::Null => "",
            Self::Tu10x | Self::Tu11x | Self::Ga100 => "gsp_tu10x",
            Self::Ga10x
            | Self::Ad10x
            | Self::Gh100
            | Self::Gb10x
            | Self::Gb20x
            | Self::Gb10y
            | Self::Gb20y => "gsp_ga10x",
        }
    }
}

/// BAR0 registers used by `kgspBootstrapRiscvOSEarly` / `kgspBootstrap` across
/// Turing (`TU10x`), Ampere (`GA100`/`GA10x`), Ada (`AD10x`), Hopper (`GH100`),
/// and Blackwell (`GB10x`/`GB20x`), verified in `_nv041407rm`, `_nv041420rm`,
/// `_nv041253rm`, `_nv041223rm`, `_nv041222rm`, and `_nv013979rm` `[A]`.
pub mod riscv_reg {
    pub const NV_PGSP_FALCON_MAILBOX0: u32 = 0x0011_0040;
    pub const NV_PGSP_FALCON_MAILBOX1: u32 = 0x0011_0044;
    pub const NV_PGSP_FALCON_OS: u32 = 0x0011_0080;
    pub const NV_PGSP_FALCON_HWCFG2: u32 = 0x0011_00f4;
    pub const NV_PGSP_FALCON_ENGINE: u32 = 0x0011_03c0;
    pub const NV_PGSP_FALCON_SCRATCH: u32 = 0x0011_0804;

    /// GSP RISC-V Boot-from-ROM (BCR) & CPUCTL registers (`0x111000` base, `_nv041222rm` `[A]`).
    pub const NV_PRISCV_RISCV_CPUCTL: u32 = 0x0011_1388;
    pub const NV_PRISCV_RISCV_BCR_CTRL: u32 = 0x0011_1668;
    pub const NV_PRISCV_RISCV_BCR_DMACFG: u32 = 0x0011_166c;
    pub const NV_PRISCV_RISCV_BCR_DMAADDR_PKCPARAM_LO: u32 = 0x0011_1670;
    pub const NV_PRISCV_RISCV_BCR_DMAADDR_PKCPARAM_HI: u32 = 0x0011_1674;
    pub const NV_PRISCV_RISCV_BCR_DMAADDR_FMCDATA_LO: u32 = 0x0011_1678;
    pub const NV_PRISCV_RISCV_BCR_DMAADDR_FMCDATA_HI: u32 = 0x0011_167c;
    pub const NV_PRISCV_RISCV_BCR_DMAADDR_FMCCODE_LO: u32 = 0x0011_1680;
    pub const NV_PRISCV_RISCV_BCR_DMAADDR_FMCCODE_HI: u32 = 0x0011_1684;

    /// `NV_PRISCV_RISCV_BCR_DMACFG` value written by `_nv041222rm` (LOCK=1, TARGET=COH_SYS/FB).
    pub const BCR_DMACFG_VALUE: u32 = 0x8000_0001;
    /// `NV_PRISCV_RISCV_BCR_CTRL` value (VALID=1, CORE_SELECT=RISCV, BRFETCH=1).
    pub const BCR_CTRL_RISCV_BRFETCH: u32 = 0x0000_0111;
    /// `NV_PRISCV_RISCV_CPUCTL` start bit (`STARTCPU=1`).
    pub const RISCV_CPUCTL_STARTCPU: u32 = 0x0000_0001;
    /// `NV_PGSP_FALCON_HWCFG2` bit 13: `RISCV_BR_PRIV_LOCKDOWN`, 0 = UNLOCK (gh100
    /// dev_falcon_v4.h:79-81; the GH100 boot-done check, kernel_gsp_gh100.c:627, `_nv013979rm`).
    pub const FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN: u32 = 1 << 13;
    /// `NV_PFALCON_FALCON_HWCFG2` bit 12: `MEM_SCRUBBING`, set while scrubbing (DONE = 0, ga102
    /// dev_falcon_v4.h:104-105).
    pub const FALCON_HWCFG2_MEM_SCRUBBING: u32 = 1 << 12;
    pub const NV_PGSP_FALCON_DMACTL: u32 = 0x0011_010c;
    /// `NV_PGSP_FALCON_HWCFG2` bit 31: `RESET_READY`, the pre-reset handshake.
    pub const FALCON_HWCFG2_RESET_READY: u32 = 1 << 31;
    /// `NV_PGSP_FALCON_DMACTL` bit 1: DMEM scrubbing still running while set.
    pub const FALCON_DMACTL_DMEM_SCRUBBING: u32 = 1 << 1;
    /// `NV_PGSP_FALCON_DMACTL` bit 2: IMEM scrubbing still running while set.
    pub const FALCON_DMACTL_IMEM_SCRUBBING: u32 = 1 << 2;

    /// WPR2 & FRTS verification registers (`_nv041253rm` `[A]`).
    pub const NV_PBUS_VBIOS_SCRATCH_FRTS_ERR: u32 = 0x0000_1438;
    pub const NV_PBUS_VBIOS_SCRATCH_SB_ERROR: u32 = 0x0000_1454;
    pub const NV_PFB_PRI_MMU_WPR2_ADDR_LO: u32 = 0x001f_a824;
    pub const NV_PFB_PRI_MMU_WPR2_ADDR_HI: u32 = 0x001f_a828;
    pub const NV_PSEC_FALCON_OS_STATUS: u32 = 0x0011_80fc;
    pub const NV_PGC6_GFW_BOOT_PRIV_LEVEL_MASK: u32 = 0x0011_8128;
    pub const NV_PGC6_GFW_BOOT_PROGRESS: u32 = 0x0011_8234;
}

/// Architecture-specific GSP-RM RISC-V bootstrap path (`_nv041397rm`/`_nv041223rm` vs `_nv041396rm`/`_nv041222rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GspBootstrapClass {
    /// Turing (`TU10x`/`TU11x`) and Ampere `GA100` (SEC2 Booter Load + FRTS + Falcon MAILBOX0/1).
    Tu10xGa100,
    /// Ampere `GA10x` and Ada `AD10x` (SEC2 HS Booter Load + FRTS/WPR2 + Falcon MAILBOX0/1).
    Ga10xAd10x,
    /// Hopper (`GH100`) and Blackwell (`GB10x`/`GB20x`) (FSP/BCR RISC-V Boot-from-ROM).
    Gh100Blackwell,
}

impl GspBootstrapClass {
    pub const fn from_fw_family(family: GspFirmwareChipFamily) -> Option<Self> {
        match family {
            GspFirmwareChipFamily::Tu10x
            | GspFirmwareChipFamily::Tu11x
            | GspFirmwareChipFamily::Ga100 => Some(Self::Tu10xGa100),
            GspFirmwareChipFamily::Ga10x | GspFirmwareChipFamily::Ad10x => Some(Self::Ga10xAd10x),
            GspFirmwareChipFamily::Gh100
            | GspFirmwareChipFamily::Gb10x
            | GspFirmwareChipFamily::Gb20x
            | GspFirmwareChipFamily::Gb10y
            | GspFirmwareChipFamily::Gb20y => Some(Self::Gh100Blackwell),
            GspFirmwareChipFamily::Null => None,
        }
    }
}

/// Inputs for `bootstrap_riscv_os_early` matching `_nv041223rm` (TU10x/GA10x/AD10x)
/// and `_nv041222rm` (GH100/GB10x/GB20x).
#[derive(Clone, Copy, Debug)]
pub struct GspRiscvBootstrapArgs {
    pub class: GspBootstrapClass,
    pub wpr_meta_dma: u64,
    pub libos_args_dma: u64,
    pub bootloader_dma: u64,
    pub bootloader_code_offset: u32,
    pub bootloader_data_offset: u32,
    pub bootloader_manifest_offset: u32,
    pub os_version: u32,
    pub cc_scratch_val: u32,
}

/// Upper bound on the pre-reset handshake poll: `PRE_RESET_TIMEOUT_US` in
/// `kernel_falcon_ga102.c`. Each iteration is one MMIO read of `HWCFG2`.
const GSP_PRE_RESET_POLL_ITERS: u32 = 150;
/// `FLCN_RESET_PROPAGATION_DELAY_COUNT` (`falcon_common.h`): read cycles the reset signal
/// needs to propagate after each `ENGINE.RESET` write.
#[allow(dead_code)]
const GSP_RESET_PROPAGATION_DELAY_READS: u32 = 10;
/// Upper bound on the post-reset scrubber poll, matching the boot/RPC poll budget used by
/// this driver.
const GSP_RESET_SCRUB_POLL_ITERS: u32 = 100_000;
/// `NV_ERR_TIMEOUT`.
const NV_ERR_TIMEOUT: nv_rs_abi::NvStatus = nv_rs_abi::NvStatus(0x65);

/// Whether [`reset_gsp_falcon_for_family`] implements the reference reset sequence for `family`.
pub const fn reset_gsp_falcon_applies_to(family: super::chip_arch::ArchFamily) -> bool {
    matches!(
        family,
        super::chip_arch::ArchFamily::Turing
            | super::chip_arch::ArchFamily::Ampere
            | super::chip_arch::ArchFamily::Ada
            | super::chip_arch::ArchFamily::Hopper
            | super::chip_arch::ArchFamily::Blackwell1
            | super::chip_arch::ArchFamily::Blackwell2
            | super::chip_arch::ArchFamily::Rubin
    )
}

/// Family-dispatched GSP Falcon/RISC-V reset:
/// - Turing/Ampere/Ada: `_nv041420rm` (`kgspResetHw_TU102`)
/// - Hopper/Blackwell/Rubin: `_nv041419rm` / `_nv041418rm` (`kgspResetHw_GH100` / `GB100`),
///   polling `NV_PGSP_FALCON_ENGINE[10:8]` (`0x1103c0`) for ASSERTED (`0`) then DEASSERTED (`2`).
pub fn reset_gsp_falcon_for_family(
    io: &mut impl super::registers::RegisterIo,
    family: super::chip_arch::ArchFamily,
) -> Result<(), nv_rs_abi::NvStatus> {
    use super::chip_arch::ArchFamily;
    match family {
        ArchFamily::Turing | ArchFamily::Ampere | ArchFamily::Ada => reset_gsp_falcon(io),
        ArchFamily::Hopper
        | ArchFamily::Blackwell1
        | ArchFamily::Blackwell2
        | ArchFamily::Rubin => reset_gsp_falcon_gh100(io),
        _ => Err(nv_rs_abi::NvStatus::NOT_SUPPORTED),
    }
}

/// `kgspResetHw_GH100` / `kgspResetHw_GB100` (`_nv041419rm` / `_nv041418rm` `[A]`):
/// asserts `NV_PGSP_FALCON_ENGINE[0]`, polls `RESET_STATUS[10:8] == 0` (ASSERTED),
/// deasserts bit 0, polls `RESET_STATUS[10:8] == 2` (DEASSERTED), then drains DMACTL scrubbers.
pub fn reset_gsp_falcon_gh100(
    io: &mut impl super::registers::RegisterIo,
) -> Result<(), nv_rs_abi::NvStatus> {
    for _ in 0..GSP_PRE_RESET_POLL_ITERS {
        let hwcfg2 = io.read32(riscv_reg::NV_PGSP_FALCON_HWCFG2)?;
        if hwcfg2 == u32::MAX || (hwcfg2 & riscv_reg::FALCON_HWCFG2_RESET_READY) != 0 {
            break;
        }
    }
    let v = io.read32(riscv_reg::NV_PGSP_FALCON_ENGINE)?;
    io.write32(riscv_reg::NV_PGSP_FALCON_ENGINE, v | 1)?;
    let mut asserted = false;
    for _ in 0..GSP_RESET_SCRUB_POLL_ITERS {
        let cur = io.read32(riscv_reg::NV_PGSP_FALCON_ENGINE)?;
        if cur == u32::MAX {
            return Err(NV_ERR_TIMEOUT);
        }
        if ((cur >> 8) & 7) == 0 {
            asserted = true;
            break;
        }
    }
    if !asserted {
        return Err(NV_ERR_TIMEOUT);
    }
    let v2 = io.read32(riscv_reg::NV_PGSP_FALCON_ENGINE)?;
    io.write32(riscv_reg::NV_PGSP_FALCON_ENGINE, v2 & !1)?;
    let mut deasserted = false;
    for _ in 0..GSP_RESET_SCRUB_POLL_ITERS {
        let cur = io.read32(riscv_reg::NV_PGSP_FALCON_ENGINE)?;
        if cur == u32::MAX {
            return Err(NV_ERR_TIMEOUT);
        }
        if ((cur >> 8) & 7) == 2 {
            deasserted = true;
            break;
        }
    }
    if !deasserted {
        return Err(NV_ERR_TIMEOUT);
    }
    for _ in 0..GSP_RESET_SCRUB_POLL_ITERS {
        let dmactl = io.read32(riscv_reg::NV_PGSP_FALCON_DMACTL)?;
        if dmactl == u32::MAX {
            break;
        }
        let scrubbing =
            riscv_reg::FALCON_DMACTL_DMEM_SCRUBBING | riscv_reg::FALCON_DMACTL_IMEM_SCRUBBING;
        if dmactl & scrubbing == 0 {
            return Ok(());
        }
    }
    Err(NV_ERR_TIMEOUT)
}

/// `_nv041258rm` (`kgspExecuteScrubberIfNeeded_AD102`): returns `true` when Ada memory
/// scrubbing is required (`NV_PFB_PRI_MMU_WPR_SCRUB_STATE` `0x1180fc < 0x6000_0000`).
pub fn ad102_scrubber_needed(
    io: &mut impl super::registers::RegisterIo,
) -> Result<bool, nv_rs_abi::NvStatus> {
    const NV_AD102_SCRUB_STATE_REG: u32 = 0x0011_80fc;
    const NV_AD102_SCRUB_DONE_MIN: u32 = 0x6000_0000;
    Ok(io.read32(NV_AD102_SCRUB_STATE_REG)? < NV_AD102_SCRUB_DONE_MIN)
}

/// `_nv041374rm` (`kgspIsDebugModeEnabled_TU102`): reads fuse `0x2174c` bit 0 (`~reg & 1`).
pub fn tu102_is_debug_mode(
    io: &mut impl super::registers::RegisterIo,
) -> Result<bool, nv_rs_abi::NvStatus> {
    const NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS: u32 = 0x0002_174c;
    Ok((io.read32(NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS)? & 1) == 0)
}

/// Hopper/Blackwell Confidential Compute SPDM boot mailbox handshake (`_nv041222rm` `[A]`):
/// waits for `MAILBOX0 == 0x59d3_b007` and acknowledges with `0x59d3_5ded`.
pub const GSP_CC_HANDSHAKE_READY: u32 = 0x59d3_b007;
pub const GSP_CC_HANDSHAKE_ACK: u32 = 0x59d3_5ded;

pub fn complete_cc_boot_handshake(
    io: &mut impl super::registers::RegisterIo,
    max_polls: u32,
) -> Result<(), nv_rs_abi::NvStatus> {
    for _ in 0..max_polls.max(1) {
        let m0 = io.read32(riscv_reg::NV_PGSP_FALCON_MAILBOX0)?;
        if m0 == GSP_CC_HANDSHAKE_READY {
            io.write32(riscv_reg::NV_PGSP_FALCON_MAILBOX0, GSP_CC_HANDSHAKE_ACK)?;
            return Ok(());
        }
        if m0 == u32::MAX {
            break;
        }
    }
    Err(NV_ERR_TIMEOUT)
}

/// Resets and quiesces the GSP Falcon/RISC-V engine exactly as `kflcnReset_TU102` does —
/// the primitive `kgspTeardown_TU102` reaches through `kflcnReset_HAL`, and the reason the
/// reference can hand these buffers back to the allocator afterwards:
///
/// 1. `kflcnPreResetWait_GA102`: poll `HWCFG2[31]` (`RESET_READY`) for up to
///    `PRE_RESET_TIMEOUT_US` (150 us) before asserting reset. The reference keeps going
///    even when the bit never sets (bug 3419321), so a timeout here is not an error.
/// 2. `kgspResetHw_TU102`: `ENGINE[0] = 1`, `FLCN_RESET_PROPAGATION_DELAY_COUNT` (10) read
///    cycles, `ENGINE[0] = 0`, 10 more read cycles.
/// 3. `kflcnWaitForResetToFinish_TU102`: poll `DMACTL[2:1]` until the IMEM and DMEM scrubbers
///    both report done, returning `NV_ERR_TIMEOUT` otherwise. This is what proves the core
///    is no longer issuing memory traffic, so a caller may free device-visible buffers only
///    after this returns `Ok`.
///
/// `kflcnReset_TU102` finishes by writing `NV_PFALCON_FALCON_RM` (`0x110084`) with `chipId0`.
/// That register is consumed by the FWSEC-SB and Booter Unload ucodes that follow teardown,
/// which this driver does not execute, so it is deliberately not written here.
pub fn reset_gsp_falcon(
    io: &mut impl super::registers::RegisterIo,
) -> Result<(), nv_rs_abi::NvStatus> {
    for _ in 0..GSP_PRE_RESET_POLL_ITERS {
        if io.read32(riscv_reg::NV_PGSP_FALCON_HWCFG2)? & riscv_reg::FALCON_HWCFG2_RESET_READY != 0
        {
            break;
        }
    }
    reset_ga102_engine(io, riscv_reg::NV_PGSP_FALCON_ENGINE)?;
    for _ in 0..GSP_RESET_SCRUB_POLL_ITERS {
        let dmactl = io.read32(riscv_reg::NV_PGSP_FALCON_DMACTL)?;
        // All ones: the card fell off the bus; stop instead of spinning the full budget.
        if dmactl == u32::MAX {
            break;
        }
        let scrubbing =
            riscv_reg::FALCON_DMACTL_DMEM_SCRUBBING | riscv_reg::FALCON_DMACTL_IMEM_SCRUBBING;
        if dmactl & scrubbing == 0 {
            return Ok(());
        }
    }
    Err(NV_ERR_TIMEOUT)
}

fn reset_ga102_engine(
    io: &mut impl super::registers::RegisterIo,
    engine: u32,
) -> Result<(), nv_rs_abi::NvStatus> {
    let value = io.read32(engine)?;
    io.write32(engine, value | 1)?;
    for _ in 0..10 {
        let _ = io.read32(engine)?;
    }
    let value = io.read32(engine)?;
    io.write32(engine, value & !1)?;
    for _ in 0..10 {
        let _ = io.read32(engine)?;
    }
    Ok(())
}

fn reset_ga102_falcon(
    io: &mut impl super::registers::RegisterIo,
    base: u32,
    mut pre_reset_retry: impl FnMut() -> bool,
    mut scrub_retry: impl FnMut() -> bool,
) -> Result<(), nv_rs_abi::NvStatus> {
    let hwcfg2 = base + 0xf4;
    // RESET_READY can fail to assert on hardware. The stock pre-reset wait
    // continues to the secure reset when its advisory deadline expires.
    while io.read32(hwcfg2)? & (1 << 31) == 0 {
        if !pre_reset_retry() {
            break;
        }
    }
    reset_ga102_engine(io, base + 0x3c0)?;
    while io.read32(hwcfg2)? & riscv_reg::FALCON_HWCFG2_MEM_SCRUBBING != 0 {
        if !scrub_retry() {
            return Err(nv_rs_abi::NvStatus(0x65));
        }
    }
    Ok(())
}

pub(super) const ADA_SEC2_FALCON_BASE: u32 = 0x840000;

/// Selects Falcon mode after reset, releasing RISC-V lockdown if needed.
pub(super) fn reset_ada_into_falcon(
    io: &mut impl super::registers::RegisterIo,
    base: u32,
    chip_id0: u32,
    mut retry: impl FnMut() -> bool,
    scrub_limit: u32,
) -> Result<(), nv_rs_abi::NvStatus> {
    let mut scrub_budget = scrub_limit;
    reset_ga102_falcon(io, base, &mut retry, || {
        scrub_budget = scrub_budget.saturating_sub(1);
        scrub_budget != 0
    })?;
    let bcr = base + 0x1668;
    if io.read32(base + 0xf4)? & (1 << 10) != 0 && io.read32(bcr)? & (1 << 4) != 0 {
        io.write32(bcr, 0)?;
        for _ in 0..scrub_limit {
            if io.read32(bcr)? & 1 != 0 {
                return io.write32(base + 0x84, chip_id0);
            }
        }
        return Err(nv_rs_abi::NvStatus(0x65));
    }
    io.write32(base + 0x84, chip_id0)
}

/// Programs `NV_PGSP_FALCON_MAILBOX0/1` (`0x110040`/`0x110044`) with the 64-bit DMA address
/// of `LibosMemoryRegionInitArgument[]`, matching `_nv041407rm` (`[A]`).
pub fn program_libos_boot_args_addr(
    io: &mut impl super::registers::RegisterIo,
    libos_args_dma: u64,
) -> Result<(), nv_rs_abi::NvStatus> {
    io.write32(riscv_reg::NV_PGSP_FALCON_MAILBOX0, libos_args_dma as u32)?;
    io.write32(
        riscv_reg::NV_PGSP_FALCON_MAILBOX1,
        (libos_args_dma >> 32) as u32,
    )?;
    Ok(())
}

/// Resets the Ada GSP after FWSEC, selects RISC-V BCR, and writes the LibOS
/// argument address for SEC2 Booter Load. The caller owns the GSP exclusively.
pub fn prepare_ada_riscv_boot(
    io: &mut impl super::registers::RegisterIo,
    libos_args_dma: u64,
    mut pre_reset_retry: impl FnMut() -> bool,
    mut scrub_retry: impl FnMut() -> bool,
) -> Result<(), nv_rs_abi::NvStatus> {
    use nv_rs_abi::NvStatus;
    if libos_args_dma == 0 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    reset_ga102_falcon(io, 0x110000, &mut pre_reset_retry, &mut scrub_retry)?;
    io.write32(
        riscv_reg::NV_PRISCV_RISCV_BCR_CTRL,
        riscv_reg::BCR_CTRL_RISCV_BRFETCH,
    )?;
    program_libos_boot_args_addr(io, libos_args_dma)
}

/// Publishes the bootloader version after SEC2 Load and verifies that the GSP
/// started before any attempt to link the status queue.
pub fn verify_ada_riscv_started(
    io: &mut impl super::registers::RegisterIo,
    app_version: u32,
) -> Result<(), nv_rs_abi::NvStatus> {
    const ACTIVE: u32 = 1 << 7;
    const PROCESSOR_SUSPENDED: u32 = 1 << 31;
    io.write32(riscv_reg::NV_PGSP_FALCON_OS, app_version)?;
    if io.read32(riscv_reg::NV_PRISCV_RISCV_CPUCTL)? & ACTIVE != 0
        || io.read32(riscv_reg::NV_PGSP_FALCON_MAILBOX0)? & PROCESSOR_SUSPENDED != 0
    {
        return Ok(());
    }
    Err(nv_rs_abi::NvStatus(0x55))
}

/// `GspLoadExecHsBinaryParams` (`rmgspseq.h`, `[A]`): the GSP asks the host to
/// run a high-security binary on the GSP Falcon before its RISC-V resumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspHsBinaryParams {
    pub imem_phys: u64,
    pub dmem_phys: u64,
    pub imem_va: u32,
    pub imem_pa: u32,
    pub imem_size: u32,
    pub dmem_va: u32,
    pub dmem_pa: u32,
    pub dmem_size: u32,
    pub sig_dmem_addr: u32,
    pub engine_id_mask: u32,
    pub ucode_id: u32,
}

impl GspHsBinaryParams {
    pub const BYTES: usize = 80;
    /// `FLCN_DMEM_VA_INVALID`.
    pub const DMEM_VA_INVALID: u32 = 0xffff_ffff;

    pub fn decode(bytes: &[u8]) -> Result<Self, nv_rs_abi::NvStatus> {
        if bytes.len() != Self::BYTES {
            return Err(nv_rs_abi::NvStatus::INVALID_ARGUMENT);
        }
        let u32_at =
            |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let u64_at = |o: usize| u64::from(u32_at(o)) | u64::from(u32_at(o + 4)) << 32;
        Ok(Self {
            imem_phys: u64_at(0),
            dmem_phys: u64_at(8),
            imem_va: u32_at(32),
            imem_pa: u32_at(36),
            imem_size: u32_at(40),
            dmem_va: u32_at(44),
            dmem_pa: u32_at(48),
            dmem_size: u32_at(52),
            sig_dmem_addr: u32_at(56),
            engine_id_mask: u32_at(60),
            ucode_id: u32_at(64),
        })
    }
}

/// Services `EXEC_HS_BINARY` like `kgspLoadAndExecuteHsBinary_GA102` followed by
/// `kgspExecuteCoreResume_TU102` (`[A]`, open-gpu-kernel-modules 620).
#[allow(clippy::too_many_arguments)]
pub fn load_and_execute_hs_binary(
    io: &mut impl super::registers::RegisterIo,
    params: &GspHsBinaryParams,
    libos_args_dma: u64,
    app_version: u32,
    chip_id0: u32,
    poll_limit: u32,
    retry: &impl Fn(AdaBootWait) -> bool,
    progress: &mut impl FnMut(AdaBootStage),
) -> Result<(), nv_rs_abi::NvStatus> {
    use nv_rs_abi::NvStatus;
    const GSP: u32 = 0x110000;
    const SEC2: u32 = ADA_SEC2_FALCON_BASE;
    const BSI_SECURE_SCRATCH_14: u32 = 0x0011_80f8;
    const BOOT_STAGE_3_HANDOFF: u32 = 1 << 26;
    const FLCN_ERR_BINARY_NOT_STARTED: u32 = 0xfe;
    if poll_limit == 0 || params.dmem_va != GspHsBinaryParams::DMEM_VA_INVALID {
        // A valid DMEM VA needs SET_DMTAG, which no observed request uses.
        return Err(NvStatus::NOT_SUPPORTED);
    }
    progress(AdaBootStage::HsSuspendWait);
    while io.read32(riscv_reg::NV_PGSP_FALCON_MAILBOX0)? & (1 << 31) == 0 {
        if !retry(AdaBootWait::HsSuspend) {
            return Err(NvStatus(0x65));
        }
    }
    progress(AdaBootStage::HsReset);
    reset_ada_into_falcon(
        io,
        GSP,
        chip_id0,
        || retry(AdaBootWait::GspFalconPreReset),
        poll_limit,
    )?;
    io.write32(GSP + 0x10c, 0)?;
    let fbif = GSP + 0x600;
    let ctl = io.read32(fbif + 0x24)?;
    io.write32(fbif + 0x24, ctl | (1 << 7))?;
    // TARGET=LOCAL_FB, MEM_TYPE=PHYSICAL, ENGINE_ID_FLAG=BAR2_FN0.
    let transcfg = io.read32(fbif)?;
    io.write32(fbif, (transcfg & !(3 | (1 << 16))) | (1 << 2))?;
    progress(AdaBootStage::HsDma);
    transfer_ga102_falcon_dma(
        io,
        GSP,
        Ga102FalconDma {
            source: params.imem_phys,
            destination: params.imem_pa,
            source_offset: params.imem_va,
            bytes: params.imem_size,
            secure_imem: true,
        },
        poll_limit,
    )?;
    transfer_ga102_falcon_dma(
        io,
        GSP,
        Ga102FalconDma {
            source: params.dmem_phys,
            destination: params.dmem_pa,
            source_offset: 0,
            bytes: params.dmem_size,
            secure_imem: false,
        },
        poll_limit,
    )?;
    let brom = GSP + 0x1000;
    io.write32(brom + 0x210, params.sig_dmem_addr)?;
    io.write32(brom + 0x19c, params.engine_id_mask)?;
    io.write32(brom + 0x198, params.ucode_id & 0xff)?;
    io.write32(brom + 0x180, 1)?; // RSA3K
    io.write32(GSP + 0x40, FLCN_ERR_BINARY_NOT_STARTED)?;
    io.write32(GSP + 0x104, params.imem_va)?;
    progress(AdaBootStage::HsStart);
    start_falcon_cpu(io, GSP)?;
    while io.read32(GSP + 0x100)? & (1 << 4) == 0 {
        if !retry(AdaBootWait::HsHalt) {
            return Err(NvStatus(0x65));
        }
    }

    progress(AdaBootStage::HsCoreResume);
    prepare_ada_riscv_boot(
        io,
        libos_args_dma,
        || retry(AdaBootWait::GspRiscvPreReset),
        || retry(AdaBootWait::GspRiscvScrub),
    )?;
    start_falcon_cpu(io, SEC2)?;
    while io.read32(BSI_SECURE_SCRATCH_14)? & BOOT_STAGE_3_HANDOFF == 0 {
        if !retry(AdaBootWait::HsHandoff) {
            return Err(NvStatus(0x65));
        }
    }
    if io.read32(SEC2 + 0x40)? != 0 {
        return Err(NvStatus(0x65));
    }
    io.write32(riscv_reg::NV_PGSP_FALCON_OS, app_version)?;
    if io.read32(riscv_reg::NV_PRISCV_RISCV_CPUCTL)? & (1 << 7) == 0 {
        return Err(NvStatus(0x55));
    }
    progress(AdaBootStage::HsDone);
    Ok(())
}

/// `kflcnStartCpu_GA102`: uses the alias register when aliasing is enabled.
fn start_falcon_cpu(
    io: &mut impl super::registers::RegisterIo,
    base: u32,
) -> Result<(), nv_rs_abi::NvStatus> {
    let start = if io.read32(base + 0x100)? & (1 << 6) != 0 {
        base + 0x130
    } else {
        base + 0x100
    };
    io.write32(start, 1 << 1)
}

/// DMA addresses and firmware descriptors retained by an Ada cold boot.
pub struct AdaColdBoot<'a> {
    pub scrubber: Option<&'a super::gsp_image::AdaSec2Dma>,
    pub fwsec: &'a super::fwsec_vbios::AdaFwsecDma,
    pub booter: &'a super::gsp_image::AdaSec2Dma,
    pub wpr_meta_dma: u64,
    pub libos_args_dma: u64,
    pub sysmem_flush_dma: u64,
    pub chip_id0: u32,
    pub app_version: u32,
    pub poll_limit: u32,
    pub init_sequence: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdaBootWait {
    Sec2ScrubberPreReset,
    GspFalconPreReset,
    FwsecDma,
    FwsecHalt,
    GspRiscvPreReset,
    GspRiscvScrub,
    Sec2PreReset,
    StatusQueue,
    InitRpc,
    HsSuspend,
    HsHalt,
    HsDma,
    HsHandoff,
}

/// Cold-boot steps recorded before execution, including register polling.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdaBootStage {
    CheckWpr = 1,
    EnableDma,
    Sec2Scrub,
    GspFalconReset,
    FwsecFrts,
    GspRiscvBootArgs,
    Sec2Load,
    GspStarted,
    StatusQueue,
    InitRpc,
    StaticInfo,
    HsSuspendWait,
    HsReset,
    HsDma,
    HsStart,
    HsCoreResume,
    HsDone,
}

impl AdaColdBoot<'_> {
    /// Runs the cold boot of an Ada GPU with signed firmware already staged.
    /// The caller keeps the DMA mappings live through runtime or hardware
    /// quiescence after an error.
    #[allow(clippy::too_many_arguments)]
    pub fn execute<'out>(
        &self,
        io: &mut impl super::registers::RegisterIo,
        memory: &mut impl super::gsp_transport::R620QueueMemory,
        frame: &'out mut [u8],
        encoded_system_info: &[u8],
        expose_dma: impl FnOnce() -> Result<(), nv_rs_abi::NvStatus>,
        retry: impl Fn(AdaBootWait) -> bool,
        mut progress: impl FnMut(AdaBootStage),
        unhandled: impl FnMut(u32, u32),
    ) -> Result<
        (
            super::gsp_transport::R620LinkedQueues,
            super::gsp_info::R620StaticInfo<'out>,
        ),
        nv_rs_abi::NvStatus,
    > {
        use super::{gsp_info::R620StaticInfo, gsp_transport::R620LinkedQueues};
        if self.poll_limit == 0 || self.wpr_meta_dma == 0 || self.libos_args_dma == 0 {
            return Err(nv_rs_abi::NvStatus::INVALID_ARGUMENT);
        }
        // GA100 and Ada split the shifted DMA address across two registers.
        // The host HAL supports seven address bits in the high register.
        if self.sysmem_flush_dma == 0
            || !self.sysmem_flush_dma.is_multiple_of(256)
            || self.sysmem_flush_dma >> 47 != 0
        {
            return Err(nv_rs_abi::NvStatus::INVALID_ARGUMENT);
        }
        // A fresh bare-metal boot must not re-use somebody else's WPR2.
        progress(AdaBootStage::CheckWpr);
        if ada_wpr2_is_up(io)? {
            return Err(nv_rs_abi::NvStatus::STATE_IN_USE);
        }
        // A scrubber or Falcon write can make DMA visible even if the
        // register adapter subsequently reports an error.
        progress(AdaBootStage::EnableDma);
        expose_dma()?;
        program_ada_sysmem_flush(io, self.sysmem_flush_dma)?;
        progress(AdaBootStage::Sec2Scrub);
        super::gsp_image::AdaSec2Dma::scrub_if_needed(
            self.scrubber,
            io,
            self.chip_id0,
            || retry(AdaBootWait::Sec2ScrubberPreReset),
            self.poll_limit,
        )?;
        progress(AdaBootStage::GspFalconReset);
        reset_ada_into_falcon(
            io,
            0x110000,
            self.chip_id0,
            || retry(AdaBootWait::GspFalconPreReset),
            self.poll_limit,
        )?;
        progress(AdaBootStage::FwsecFrts);
        self.fwsec.execute_with_wait(io, |wait, _attempt| {
            retry(match wait {
                Ga102FalconWait::Dma => AdaBootWait::FwsecDma,
                Ga102FalconWait::Halt => AdaBootWait::FwsecHalt,
            })
        })?;
        progress(AdaBootStage::GspRiscvBootArgs);
        prepare_ada_riscv_boot(
            io,
            self.libos_args_dma,
            || retry(AdaBootWait::GspRiscvPreReset),
            || retry(AdaBootWait::GspRiscvScrub),
        )?;
        progress(AdaBootStage::Sec2Load);
        self.booter.execute(
            io,
            self.wpr_meta_dma,
            self.chip_id0,
            || retry(AdaBootWait::Sec2PreReset),
            self.poll_limit,
        )?;
        progress(AdaBootStage::GspStarted);
        verify_ada_riscv_started(io, self.app_version)?;
        progress(AdaBootStage::StatusQueue);
        let mut queues = R620LinkedQueues::link(
            io,
            |offset, header| memory.read(offset, header),
            || retry(AdaBootWait::StatusQueue),
        )?;
        progress(AdaBootStage::InitRpc);
        let size = queues.init_rpc(
            io,
            memory,
            frame,
            encoded_system_info,
            self.init_sequence,
            || retry(AdaBootWait::InitRpc),
            unhandled,
            |io, payload| {
                let params = GspHsBinaryParams::decode(payload)?;
                load_and_execute_hs_binary(
                    io,
                    &params,
                    self.libos_args_dma,
                    self.app_version,
                    self.chip_id0,
                    self.poll_limit,
                    &retry,
                    &mut progress,
                )
            },
        )?;
        progress(AdaBootStage::StaticInfo);
        let info = R620StaticInfo::decode(&frame[..size])?;
        Ok((queues, info))
    }
}

fn program_ada_sysmem_flush(
    io: &mut impl super::registers::RegisterIo,
    dma: u64,
) -> Result<(), nv_rs_abi::NvStatus> {
    const ADDR_LO: u32 = 0x100c10;
    const ADDR_HI: u32 = 0x100c40;
    const ADDR_HI_FIELD: u32 = 0x00ff_ffff;
    let hi = io.read32(ADDR_HI)?;
    io.write32(ADDR_HI, (hi & !ADDR_HI_FIELD) | (dma >> 40) as u32)?;
    // The stock field update reads this register even though the field
    // occupies the entire word.
    io.read32(ADDR_LO)?;
    io.write32(ADDR_LO, (dma >> 8) as u32)
}

/// Firmware retained for a normal Ada shutdown after GSP_SUSPEND submission.
pub struct AdaNormalUnload<'a> {
    pub fwsec_sb: &'a super::fwsec_vbios::AdaFwsecDma,
    pub booter_unload: &'a super::gsp_image::AdaSec2Dma,
    pub chip_id0: u32,
    pub poll_limit: u32,
}

impl AdaNormalUnload<'_> {
    /// Waits for LibOS to acknowledge the existing GSP_SUSPEND request.
    /// The poll callback services pending GSP events and enforces a deadline.
    pub fn wait_for_suspend<R: super::registers::RegisterIo>(
        io: &mut R,
        mut service_pending: impl FnMut(&mut R) -> Result<bool, nv_rs_abi::NvStatus>,
    ) -> Result<(), nv_rs_abi::NvStatus> {
        use nv_rs_abi::NvStatus;
        loop {
            let mailbox = io.read32(riscv_reg::NV_PGSP_FALCON_MAILBOX0)?;
            if mailbox == u32::MAX || mailbox >> 16 == 0xbadf {
                return Err(NvStatus(0xffff));
            }
            if mailbox & (1 << 31) != 0 {
                return Ok(());
            }
            if !service_pending(io)? {
                return Err(NvStatus(0x65));
            }
        }
    }

    /// Resets the suspended GSP into Falcon mode, runs FWSEC-SB and clears
    /// WPR2. DMA stays mapped until the device owner establishes quiescence.
    pub fn finish_suspended(
        &self,
        io: &mut impl super::registers::RegisterIo,
        mut retry_reset: impl FnMut() -> bool,
    ) -> Result<(), nv_rs_abi::NvStatus> {
        if self.poll_limit == 0 {
            return Err(nv_rs_abi::NvStatus::INVALID_ARGUMENT);
        }
        reset_ada_into_falcon(
            io,
            0x110000,
            self.chip_id0,
            &mut retry_reset,
            self.poll_limit,
        )?;
        self.fwsec_sb.execute(io, self.poll_limit)?;
        self.booter_unload
            .unload_wpr2(io, self.chip_id0, retry_reset, self.poll_limit)
    }

    /// The rest of `kgspUnloadRm` once GSP_SUSPEND was sent and waited for
    /// (620.73.04 `kernel_gsp.c:6914-7126`). `suspend` is the outcome of sending it and
    /// of the processor-suspend wait. Stock does not stop there on failure: the send
    /// status is kept for the return value (6994, 7115-7118), the wait is `NV_CHECK_OK`
    /// (logged, 7010-7011), and `kgspTeardown_HAL` runs either way (7098): reset the GSP,
    /// FWSEC-SB, Booter Unload (`kgspTeardown_TU102`, `kernel_gsp_tu102.c:475-507`), which
    /// takes WPR2 down. `teardown` is that sequence ([`Self::finish_suspended`]).
    ///
    /// One case is left alone: after a failed suspend, a GPU whose WPR2 register no longer
    /// answers (all ones or a 0xbadf PRI error) is not torn down, since every poll of the
    /// teardown would then wait on a dead link. The suspend error is returned and the
    /// caller keeps its DMA for an FLR.
    pub fn teardown_after_suspend<R: super::registers::RegisterIo>(
        io: &mut R,
        suspend: Result<(), nv_rs_abi::NvStatus>,
        teardown: impl FnOnce(&mut R) -> Result<(), nv_rs_abi::NvStatus>,
    ) -> Result<(), nv_rs_abi::NvStatus> {
        if let Err(status) = suspend {
            if ada_wpr2_is_up(io).is_err() {
                return Err(status);
            }
        }
        teardown(io)
    }
}

/// Builds the firmware input for `kvbiosPrepareFwsecCmd_TU102` (FRTS).
/// Both descriptors use the native little-endian layout with 8-byte alignment.
pub fn fwsec_frts_command(frts_offset: u64) -> Option<[u8; 48]> {
    if frts_offset == 0 || !frts_offset.is_multiple_of(4096) {
        return None;
    }
    let page = u32::try_from(frts_offset >> 12).ok()?;
    let mut cmd = [0; 48];
    for (offset, value) in [
        (0, 1u32),
        (4, 24),
        (20, 2),
        (24, 1),
        (28, 20),
        (32, page),
        (36, 0x100),
        (40, 2),
    ] {
        cmd[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    Some(cmd)
}

/// Patches the input buffer and `init_cmd` in an offline copy of FWSEC DMEM.
/// The interface offset is from the VBIOS Falcon ucode descriptor.
pub fn patch_fwsec_frts(dmem: &mut [u8], interface_offset: usize, frts_offset: u64) -> Option<()> {
    let command = fwsec_frts_command(frts_offset)?;
    patch_fwsec_command(dmem, interface_offset, 0x15, &command)
}

pub(super) fn patch_fwsec_secure_boot(dmem: &mut [u8], interface_offset: usize) -> Option<()> {
    // READ_VBIOS_DESC: version 1, 24 bytes, no GFW image override, flags 2.
    let mut command = [0; 24];
    command[0] = 1;
    command[4] = 24;
    command[20] = 2;
    patch_fwsec_command(dmem, interface_offset, 0x19, &command)
}

fn patch_fwsec_command(
    dmem: &mut [u8],
    interface_offset: usize,
    init_cmd: u32,
    command: &[u8],
) -> Option<()> {
    let header_end = interface_offset.checked_add(4)?;
    let header = dmem.get(interface_offset..header_end)?;
    let count = header[3] as usize;
    if count < 2 {
        return None;
    }
    let entries_end = header_end.checked_add(count * 8)?;
    let entries = dmem.get(header_end..entries_end)?;
    let read =
        |bytes: &[u8], offset| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    let mut mapper_at = None;
    for entry in entries.as_chunks::<8>().0 {
        if read(entry, 0) == 4 {
            let at = read(entry, 4) as usize;
            dmem.get(at..at.checked_add(64)?)?;
            mapper_at = Some(at);
        }
    }
    let mapper_at = mapper_at?;
    let mapper_end = mapper_at + 64;
    let mapper = &dmem[mapper_at..mapper_end];
    let cmd_at = read(mapper, 8) as usize;
    let cmd_capacity = read(mapper, 12) as usize;
    let cmd_end = cmd_at.checked_add(command.len())?;
    if cmd_capacity < command.len()
        || cmd_end > dmem.len()
        || (cmd_at < mapper_end && mapper_at < cmd_end)
        || (cmd_at < entries_end && interface_offset < cmd_end)
    {
        return None;
    }
    dmem[mapper_at + 44..mapper_at + 48].copy_from_slice(&init_cmd.to_le_bytes());
    for (dst, &src) in dmem[cmd_at..cmd_end].iter_mut().zip(command) {
        *dst = core::hint::black_box(src);
    }
    Some(())
}

/// One preparatory DMA copy for the GA102/AD10x high-security Falcon loader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ga102FalconDma {
    pub source: u64,
    pub destination: u32,
    pub source_offset: u32,
    pub bytes: u32,
    pub secure_imem: bool,
}

/// Executes the GA102 Falcon's 256-byte DMA requests using a register adapter.
/// The caller owns the halted engine and starts it separately after PKC setup.
pub fn transfer_ga102_falcon_dma(
    io: &mut impl super::registers::RegisterIo,
    falcon_base: u32,
    copy: Ga102FalconDma,
    poll_limit: u32,
) -> Result<(), nv_rs_abi::NvStatus> {
    if poll_limit == 0 {
        return Err(nv_rs_abi::NvStatus::INVALID_ARGUMENT);
    }
    transfer_ga102_falcon_dma_with_wait(io, falcon_base, copy, |attempt| attempt < poll_limit)
}

fn transfer_ga102_falcon_dma_with_wait(
    io: &mut impl super::registers::RegisterIo,
    falcon_base: u32,
    copy: Ga102FalconDma,
    mut retry: impl FnMut(u32) -> bool,
) -> Result<(), nv_rs_abi::NvStatus> {
    use nv_rs_abi::NvStatus;
    const BLOCK: u32 = 256;
    const BASE: u32 = 0x110;
    const MEM_OFFSET: u32 = 0x114;
    const COMMAND: u32 = 0x118;
    const FB_OFFSET: u32 = 0x11c;
    const BASE_HIGH: u32 = 0x128;
    if falcon_base.checked_add(BASE_HIGH).is_none()
        || copy.bytes == 0
        || !copy.bytes.is_multiple_of(BLOCK)
        || !copy.source.is_multiple_of(u64::from(BLOCK))
        || !copy.destination.is_multiple_of(BLOCK)
        || !copy.source_offset.is_multiple_of(BLOCK)
        || copy
            .destination
            .checked_add(copy.bytes)
            .is_none_or(|end| end > 0x0100_0000)
        || copy.source_offset.checked_add(copy.bytes).is_none()
        || copy.source >> 49 != 0
    {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let mut wait = |io: &mut _, mask, expected| -> Result<(), NvStatus> {
        let mut attempt = 1u32;
        loop {
            if super::registers::RegisterIo::read32(io, falcon_base + COMMAND)? & mask == expected {
                return Ok(());
            }
            if !retry(attempt) {
                return Err(NvStatus(0x65));
            }
            attempt = attempt.saturating_add(1);
        }
    };
    wait(io, 1, 0)?;
    io.write32(falcon_base + BASE, (copy.source >> 8) as u32)?;
    io.write32(falcon_base + BASE_HIGH, (copy.source >> 40) as u32 & 0x1ff)?;
    let command = (6 << 8)
        | if copy.secure_imem {
            (1 << 4) | (1 << 2)
        } else {
            0
        };
    for offset in (0..copy.bytes).step_by(BLOCK as usize) {
        wait(io, 1, 0)?;
        io.write32(falcon_base + MEM_OFFSET, copy.destination + offset)?;
        io.write32(falcon_base + FB_OFFSET, copy.source_offset + offset)?;
        io.write32(falcon_base + COMMAND, command)?;
    }
    wait(io, 2, 2)
}

#[derive(Clone, Copy)]
pub(super) struct Ga102HsFalcon {
    pub imem: Ga102FalconDma,
    pub dmem: Ga102FalconDma,
    pub signature_dmem_offset: u32,
    pub engine_mask: u32,
    pub ucode_id: u32,
}

#[derive(Clone, Copy)]
pub(super) enum Ga102FalconWait {
    Dma,
    Halt,
}

/// Loads and runs a high-security image on a caller-reset GA102-style Falcon.
pub(super) fn execute_ga102_hs_falcon(
    io: &mut impl super::registers::RegisterIo,
    base: u32,
    image: Ga102HsFalcon,
    mailboxes: Option<[u32; 2]>,
    poll_limit: u32,
) -> Result<u32, nv_rs_abi::NvStatus> {
    if poll_limit == 0 {
        return Err(nv_rs_abi::NvStatus::INVALID_ARGUMENT);
    }
    execute_ga102_hs_falcon_with_wait(io, base, image, mailboxes, |_, attempt| {
        attempt < poll_limit
    })
}

pub(super) fn execute_ga102_hs_falcon_with_wait(
    io: &mut impl super::registers::RegisterIo,
    base: u32,
    image: Ga102HsFalcon,
    mailboxes: Option<[u32; 2]>,
    mut retry: impl FnMut(Ga102FalconWait, u32) -> bool,
) -> Result<u32, nv_rs_abi::NvStatus> {
    let fbif = base + 0x600;
    let brom = base + 0x1000;
    let cpuctl = base + 0x100;
    let fbif_ctl = io.read32(fbif + 0x24)?;
    io.write32(fbif + 0x24, fbif_ctl | (1 << 7))?;
    io.write32(base + 0x10c, 0)?;
    let transcfg = io.read32(fbif)?;
    io.write32(fbif, (transcfg & !7) | 5)?;
    transfer_ga102_falcon_dma_with_wait(io, base, image.imem, |attempt| {
        retry(Ga102FalconWait::Dma, attempt)
    })?;
    transfer_ga102_falcon_dma_with_wait(io, base, image.dmem, |attempt| {
        retry(Ga102FalconWait::Dma, attempt)
    })?;
    io.write32(brom + 0x210, image.signature_dmem_offset)?;
    io.write32(brom + 0x19c, image.engine_mask)?;
    io.write32(brom + 0x198, image.ucode_id)?;
    io.write32(brom + 0x180, 1)?; // RSA3K
    io.write32(base + 0x104, image.imem.source_offset)?;
    if let Some([low, high]) = mailboxes {
        io.write32(base + 0x40, low)?;
        io.write32(base + 0x44, high)?;
    }
    let start = if io.read32(cpuctl)? & (1 << 6) != 0 {
        base + 0x130
    } else {
        cpuctl
    };
    io.write32(start, 1 << 1)?;
    let mut attempt = 1u32;
    let result = loop {
        if io.read32(cpuctl)? & (1 << 4) != 0 {
            break Ok(0);
        }
        if !retry(Ga102FalconWait::Halt, attempt) {
            break Err(nv_rs_abi::NvStatus(0x65));
        }
        attempt = attempt.saturating_add(1);
    };
    if mailboxes.is_some() {
        let mailbox0 = io.read32(base + 0x40);
        let mailbox1 = io.read32(base + 0x44);
        result?;
        mailbox1?;
        mailbox0
    } else {
        result
    }
}

/// Registers of the GFW-boot wait (620.73.04 `src/common/inc/swref/published/turing/tu102/`,
/// the headers of the TU102 HAL that AD102..AD107 use).
pub mod gfw_boot_reg {
    /// `NV_PFALCON_FALCON_CPUCTL` (`dev_falcon_v4.h:46`) of the GSP falcon (`NV_PGSP`
    /// 0x110000, `dev_gsp.h:26`); `_HALTED` is bit 4 (`dev_falcon_v4.h:50-51`).
    pub const GSP_FALCON_CPUCTL: u32 = 0x0011_0100;
    pub const CPUCTL_HALTED: u32 = 1 << 4;
    /// `NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_PRIV_LEVEL_MASK`; `_READ_PROTECTION_LEVEL0` is
    /// bit 0, `_ENABLE` = 1 (`dev_gc6_island.h:28-31`).
    pub const GROUP_05_PRIV_LEVEL_MASK: u32 = 0x0011_8128;
    pub const READ_PROTECTION_LEVEL0_ENABLE: u32 = 1;
    /// `NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_0_GFW_BOOT` = `NV_PGC6_AON_SECURE_SCRATCH_GROUP_05(0)`
    /// (`dev_gc6_island.h:34`, `dev_gc6_island_addendum.h:30`); `_PROGRESS` is bits 7:0 and
    /// `_PROGRESS_COMPLETED` 0xff (`dev_gc6_island_addendum.h:31-32`).
    pub const GFW_BOOT: u32 = 0x0011_8234;
    pub const PROGRESS_COMPLETED: u32 = 0xff;
}

/// `GPU_GFW_BOOT_COMPLETION_TIMEOUT_US` (`kern_gpu_tu102.c:457-460`): FWSEC-LIC start
/// (50 ms) plus completion (2 s); `gpuScaleTimeout` is 1 on silicon (`os.c:2374-2378`).
pub const GFW_BOOT_COMPLETION_TIMEOUT_US: u64 = 50_000 + 2_000_000;

/// What the GFW-boot wait saw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GfwBootWait {
    /// The GSP falcon reported HALTED before the deadline.
    pub halted: bool,
    /// GFW_BOOT progress: 0 while FWSEC has not lowered the scratch PLM, 0xff once the
    /// boot completed. `None` when a progress register read all ones or a 0xbadf PRI error.
    pub progress: Option<u32>,
}

impl GfwBootWait {
    /// The result `gpuWaitForGfwBootComplete_TU102` returns for this observation: the halt
    /// timeout first (`NV_ERR_TIMEOUT`), then an incomplete boot (`NV_ERR_NOT_READY`,
    /// 0x55). An unreadable progress register is reported as 0xffff (GPU inaccessible).
    pub fn status(&self) -> Result<(), nv_rs_abi::NvStatus> {
        use nv_rs_abi::NvStatus;
        if !self.halted {
            return Err(NvStatus(0x65));
        }
        match self.progress {
            Some(gfw_boot_reg::PROGRESS_COMPLETED) => Ok(()),
            Some(_) => Err(NvStatus(0x55)),
            None => Err(NvStatus(0xffff)),
        }
    }
}

/// `gpuWaitForGfwBootComplete_TU102` (620.73.04 `src/kernel/gpu/arch/turing/kern_gpu_tu102.c:
/// 461-494`), which `kgspWaitForGfwBootOk_TU102` (`kernel_gsp_tu102.c:1060-1077`; bound for
/// TU102..AD107, `generated/g_kernel_gsp_nvoc.c:1530-1533`, `g_gpu_nvoc.c:2856-2859`) runs
/// before GSP-RM is booted (`kernel_gsp.c:6724`) and the FLR path runs after its reset
/// (`kernel_bif_tu102.c:613-616`):
///
/// 1. `kflcnWaitForHalt_TU102` (`kernel_falcon_tu102.c:331-359`): poll the GSP falcon's
///    CPUCTL until HALTED or the deadline (`retry` returns false once
///    [`GFW_BOOT_COMPLETION_TIMEOUT_US`] has passed).
/// 2. Whatever the halt result, `_gpuIsGfwBootCompleted_TU102` (`kern_gpu_tu102.c:406-455`):
///    progress is 0 unless the scratch PLM has `READ_PROTECTION_LEVEL0` enabled, else the
///    GFW_BOOT progress byte.
///
/// One defensive difference: a CPUCTL read of all ones or a 0xbadf PRI error does not
/// count as halted, and such a progress read yields `progress: None`, so a GPU that does
/// not answer is never reported as booted. Register access errors are returned as they are.
pub fn wait_for_gfw_boot_complete(
    io: &mut impl super::registers::RegisterIo,
    mut retry: impl FnMut() -> bool,
) -> Result<GfwBootWait, nv_rs_abi::NvStatus> {
    let unreadable = |value: u32| value == u32::MAX || value >> 16 == 0xbadf;
    let halted = loop {
        let cpuctl = io.read32(gfw_boot_reg::GSP_FALCON_CPUCTL)?;
        if !unreadable(cpuctl) && cpuctl & gfw_boot_reg::CPUCTL_HALTED != 0 {
            break true;
        }
        if !retry() {
            break false;
        }
    };
    let plm = io.read32(gfw_boot_reg::GROUP_05_PRIV_LEVEL_MASK)?;
    let progress = if unreadable(plm) {
        None
    } else if plm & gfw_boot_reg::READ_PROTECTION_LEVEL0_ENABLE == 0 {
        // FWSEC has not lowered its PLM yet: not even started.
        Some(0)
    } else {
        let gfw_boot = io.read32(gfw_boot_reg::GFW_BOOT)?;
        (!unreadable(gfw_boot)).then_some(gfw_boot & 0xff)
    };
    Ok(GfwBootWait { halted, progress })
}

/// Reads the pre-Hopper WPR2 high bound. A PCI/privilege error must not
/// be interpreted as proof that the protected region is absent.
pub(super) fn ada_wpr2_is_up(
    io: &mut impl super::registers::RegisterIo,
) -> Result<bool, nv_rs_abi::NvStatus> {
    let hi = io.read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI)?;
    if hi == u32::MAX || hi >> 16 == 0xbadf {
        return Err(nv_rs_abi::NvStatus(0xffff));
    }
    Ok(hi >> 4 != 0)
}

/// Verifies FRTS / WPR2 completion registers matching `_nv041253rm` (`kgspExecuteFwsec` `[A]`).
pub fn verify_frts_wpr2(
    io: &mut impl super::registers::RegisterIo,
    expected_frts_offset: u64,
    is_frts_cmd: bool,
) -> Result<(), nv_rs_abi::NvStatus> {
    if is_frts_cmd {
        let scratch = io.read32(riscv_reg::NV_PBUS_VBIOS_SCRATCH_FRTS_ERR)?;
        if (scratch >> 16) != 0 {
            return Err(nv_rs_abi::NvStatus(0xffff));
        }
        if !ada_wpr2_is_up(io)? {
            return Err(nv_rs_abi::NvStatus(0xffff));
        }
        let wpr2_lo = io.read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_LO)?;
        if (wpr2_lo >> 4) != (expected_frts_offset >> 12) as u32 {
            return Err(nv_rs_abi::NvStatus(0xffff));
        }
        Ok(())
    } else {
        verify_fwsec_secure_boot(io)
    }
}

/// Checks R620 FWSEC-SB in firmware order: GFW scratch read access, boot
/// progress and the SB error field in VBIOS scratch 0x15.
pub(super) fn verify_fwsec_secure_boot(
    io: &mut impl super::registers::RegisterIo,
) -> Result<(), nv_rs_abi::NvStatus> {
    if io.read32(riscv_reg::NV_PGC6_GFW_BOOT_PRIV_LEVEL_MASK)? & 1 == 0
        || io.read32(riscv_reg::NV_PGC6_GFW_BOOT_PROGRESS)? as u8 != 0xff
        || io.read32(riscv_reg::NV_PBUS_VBIOS_SCRATCH_SB_ERROR)? as u16 != 0
    {
        return Err(nv_rs_abi::NvStatus(0xffff));
    }
    Ok(())
}

/// Checks Hopper/Blackwell RISC-V BCR boot completion matching `_nv013979rm` `[A]`.
///
/// Returns `Ok(true)` when `MAILBOX0 == 0` and `HWCFG2[13] == 0` (boot succeeded),
/// `Ok(false)` when `MAILBOX0/1` still hold `wpr_meta_dma` (in progress),
/// or `Err(NvStatus(0x55))` when `MAILBOX0` holds a non-zero error code.
pub fn poll_gh100_bcr_boot_done(
    io: &mut impl super::registers::RegisterIo,
    wpr_meta_dma: u64,
) -> Result<bool, nv_rs_abi::NvStatus> {
    let mb0 = io.read32(riscv_reg::NV_PGSP_FALCON_MAILBOX0)?;
    if mb0 == 0 {
        let hwcfg2 = io.read32(riscv_reg::NV_PGSP_FALCON_HWCFG2)?;
        return Ok((hwcfg2 & riscv_reg::FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN) == 0);
    }
    if mb0 == (wpr_meta_dma as u32) {
        let mb1 = io.read32(riscv_reg::NV_PGSP_FALCON_MAILBOX1)?;
        if mb1 == ((wpr_meta_dma >> 32) as u32) {
            return Ok(false);
        }
    }
    let _ = io.read32(riscv_reg::NV_PGSP_FALCON_HWCFG2)?;
    Err(nv_rs_abi::NvStatus(0x55))
}

/// Executes the architecture-exact RISC-V early bootstrap register sequence:
/// - `Tu10xGa100` / `Ga10xAd10x`: programs `NV_PGSP_FALCON_MAILBOX0/1` (`_nv041407rm`) and
///   `NV_PGSP_FALCON_OS` (`_nv041223rm`).
/// - `Gh100Blackwell`: programs `NV_PGSP_FALCON_MAILBOX0/1`, `NV_PGSP_FALCON_SCRATCH` (`0x110804`),
///   all 6 `NV_PRISCV_RISCV_BCR_DMAADDR_*` registers (`>> 8` / `>> 40`), `BCR_DMACFG` (`0x80000001`),
///   `BCR_CTRL` (`0x111`), and `RISCV_CPUCTL` (`1`), matching `_nv041222rm` `[A]`.
pub fn bootstrap_riscv_os_early(
    io: &mut impl super::registers::RegisterIo,
    args: &GspRiscvBootstrapArgs,
) -> Result<(), nv_rs_abi::NvStatus> {
    match args.class {
        GspBootstrapClass::Tu10xGa100 | GspBootstrapClass::Ga10xAd10x => {
            program_libos_boot_args_addr(io, args.libos_args_dma)?;
            io.write32(riscv_reg::NV_PGSP_FALCON_OS, args.os_version)?;
            Ok(())
        }
        GspBootstrapClass::Gh100Blackwell => {
            io.write32(riscv_reg::NV_PGSP_FALCON_MAILBOX0, args.wpr_meta_dma as u32)?;
            io.write32(
                riscv_reg::NV_PGSP_FALCON_MAILBOX1,
                (args.wpr_meta_dma >> 32) as u32,
            )?;
            io.write32(riscv_reg::NV_PGSP_FALCON_SCRATCH, args.cc_scratch_val)?;

            let fmc_data = args
                .bootloader_dma
                .wrapping_add(u64::from(args.bootloader_data_offset));
            io.write32(
                riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_FMCDATA_LO,
                (fmc_data >> 8) as u32,
            )?;
            io.write32(
                riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_FMCDATA_HI,
                (fmc_data >> 40) as u32,
            )?;

            let fmc_code = args
                .bootloader_dma
                .wrapping_add(u64::from(args.bootloader_code_offset));
            io.write32(
                riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_FMCCODE_LO,
                (fmc_code >> 8) as u32,
            )?;
            io.write32(
                riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_FMCCODE_HI,
                (fmc_code >> 40) as u32,
            )?;

            let pkc_param = args
                .bootloader_dma
                .wrapping_add(u64::from(args.bootloader_manifest_offset));
            io.write32(
                riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_PKCPARAM_LO,
                (pkc_param >> 8) as u32,
            )?;
            io.write32(
                riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_PKCPARAM_HI,
                (pkc_param >> 40) as u32,
            )?;

            io.write32(
                riscv_reg::NV_PRISCV_RISCV_BCR_DMACFG,
                riscv_reg::BCR_DMACFG_VALUE,
            )?;
            io.write32(
                riscv_reg::NV_PRISCV_RISCV_BCR_CTRL,
                riscv_reg::BCR_CTRL_RISCV_BRFETCH,
            )?;
            io.write32(
                riscv_reg::NV_PRISCV_RISCV_CPUCTL,
                riscv_reg::RISCV_CPUCTL_STARTCPU,
            )?;
            Ok(())
        }
    }
}

/// Maximum argument count in one `LIBOS_LOG` record (`0x14` = 20 args, `_nv042398rm`/`_nv042399rm` `[A]`).
pub const LIBOS_LOG_MAX_ARGS: usize = 20;

/// One decoded `LIBOS_LOG` ring record matching `_nv042398rm` / `_nv042399rm` `[A]`.
///
/// Ring buffer layout:
/// - `+0x00`: `put: u64` (monotonic qword write counter)
/// - `+0x08..`: circular `data: [u64; capacity]` where `capacity = (buf_bytes >> 3) - 1`
/// - Each record ends at `(cursor - 1) % capacity` with `timestamp: u64`, preceded by
///   `meta_word: u64` (`[63:56] = task_id`, `[55:48] = entry_qwords` in `2..=22`,
///   `[47:0] = meta_offset`), preceded by `arg_count = entry_qwords - 2` `u64` arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LibosLogRecord {
    pub timestamp: u64,
    pub meta_offset: u64,
    pub task_id: u8,
    pub arg_count: u8,
    pub args: [u64; LIBOS_LOG_MAX_ARGS],
}

/// Zero-allocation reader over a `LIBOS_LOG` DMA ring buffer (`LOGINIT` / `LOGINTR` / `LOGRM` / `LOGKRNL`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LibosLogCursor {
    pub last_put: u64,
    pub lost_qwords: u64,
}

impl LibosLogCursor {
    pub const fn new() -> Self {
        Self {
            last_put: 0,
            lost_qwords: 0,
        }
    }

    fn rd_qword(buf: &[u8], qidx: usize) -> u64 {
        let off = qidx * 8;
        u64::from_le_bytes([
            buf[off],
            buf[off + 1],
            buf[off + 2],
            buf[off + 3],
            buf[off + 4],
            buf[off + 5],
            buf[off + 6],
            buf[off + 7],
        ])
    }

    /// Reads the monotonic `put` qword pointer at `+0x00` of a `LIBOS_LOG` buffer.
    pub fn read_put(buf: &[u8]) -> Option<u64> {
        if buf.len() < 16 {
            return None;
        }
        Some(Self::rd_qword(buf, 0))
    }

    /// Drains new records between `self.last_put` and `put` (walking backwards from `put` exactly
    /// like `_nv042398rm`, then reversing into chronological order into `out`), updating `self.last_put`.
    pub fn drain(&mut self, buf: &[u8], out: &mut [LibosLogRecord]) -> usize {
        if buf.len() < 24 || out.is_empty() {
            return 0;
        }
        let capacity = ((buf.len() >> 3) - 1) as u64;
        let put = Self::rd_qword(buf, 0);
        if put <= self.last_put {
            return 0;
        }
        let mut floor = self.last_put;
        if floor + capacity < put {
            let new_floor = put - capacity;
            self.lost_qwords = self.lost_qwords.saturating_add(new_floor - floor);
            floor = new_floor;
        }
        let mut cursor = put;
        let mut count = 0usize;
        while cursor >= floor + 2 && count < out.len() {
            let ts = Self::rd_qword(buf, 1 + ((cursor - 1) % capacity) as usize);
            let meta = Self::rd_qword(buf, 1 + ((cursor - 2) % capacity) as usize);
            let entry_qwords = (meta >> 48) & 0xff;
            if !(2..=22).contains(&entry_qwords) || cursor < floor + entry_qwords {
                break;
            }
            let arg_count = (entry_qwords - 2) as usize;
            let base = cursor - entry_qwords;
            let mut args = [0u64; LIBOS_LOG_MAX_ARGS];
            for (i, slot) in args.iter_mut().take(arg_count).enumerate() {
                *slot = Self::rd_qword(buf, 1 + ((base + i as u64) % capacity) as usize);
            }
            out[count] = LibosLogRecord {
                timestamp: ts,
                meta_offset: meta & 0x0000_ffff_ffff_ffff,
                task_id: (meta >> 56) as u8,
                arg_count: arg_count as u8,
                args,
            };
            count += 1;
            cursor = base;
        }
        // Reverse into chronological order (oldest first).
        let mut lo = 0usize;
        let mut hi = count;
        while lo + 1 < hi {
            hi -= 1;
            out.swap(lo, hi);
            lo += 1;
        }
        self.last_put = put;
        count
    }
}

impl Default for LibosLogCursor {
    fn default() -> Self {
        Self::new()
    }
}

/// Formats a `LIBOS_LOG` `printf`-style format string (`%d`, `%i`, `%u`, `%x`, `%X`, `%p`, `%%`,
/// with optional `l`/`ll` length modifiers) with `args` into `out` (`no_std`, zero-alloc,
/// matching `_nv042399rm`). Returns the number of bytes written.
pub fn format_libos_record(fmt: &[u8], args: &[u64], out: &mut [u8]) -> usize {
    let mut w = 0usize;
    let mut i = 0usize;
    let mut arg_idx = 0usize;
    let push_byte = |buf: &mut [u8], pos: &mut usize, b: u8| {
        if *pos < buf.len() {
            buf[*pos] = b;
            *pos += 1;
        }
    };
    while i < fmt.len() && fmt[i] != 0 {
        if fmt[i] != b'%' {
            push_byte(out, &mut w, fmt[i]);
            i += 1;
            continue;
        }
        i += 1;
        if i >= fmt.len() || fmt[i] == 0 {
            break;
        }
        if fmt[i] == b'%' {
            push_byte(out, &mut w, b'%');
            i += 1;
            continue;
        }
        // Skip flags, width, precision, and length modifiers (0-9, ., #, -, +, l, z).
        while i < fmt.len()
            && matches!(
                fmt[i],
                b'0'..=b'9' | b'.' | b'#' | b'-' | b'+' | b' ' | b'l' | b'z' | b'h'
            )
        {
            i += 1;
        }
        if i >= fmt.len() || fmt[i] == 0 {
            break;
        }
        let spec = fmt[i];
        i += 1;
        let val = if arg_idx < args.len() {
            let v = args[arg_idx];
            arg_idx += 1;
            v
        } else {
            0
        };
        let mut tmp = [0u8; 24];
        let mut n = 0usize;
        match spec {
            b'd' | b'i' => {
                let s = val as i64;
                let mut u = if s < 0 {
                    push_byte(out, &mut w, b'-');
                    s.wrapping_neg() as u64
                } else {
                    s as u64
                };
                if u == 0 {
                    tmp[0] = b'0';
                    n = 1;
                } else {
                    while u != 0 {
                        tmp[n] = b'0' + (u % 10) as u8;
                        u /= 10;
                        n += 1;
                    }
                }
                while n > 0 {
                    n -= 1;
                    push_byte(out, &mut w, tmp[n]);
                }
            }
            b'u' => {
                let mut u = val;
                if u == 0 {
                    tmp[0] = b'0';
                    n = 1;
                } else {
                    while u != 0 {
                        tmp[n] = b'0' + (u % 10) as u8;
                        u /= 10;
                        n += 1;
                    }
                }
                while n > 0 {
                    n -= 1;
                    push_byte(out, &mut w, tmp[n]);
                }
            }
            b'x' | b'X' | b'p' => {
                if spec == b'p' {
                    push_byte(out, &mut w, b'0');
                    push_byte(out, &mut w, b'x');
                }
                let upper = spec == b'X';
                let mut u = val;
                if u == 0 {
                    tmp[0] = b'0';
                    n = 1;
                } else {
                    while u != 0 {
                        let d = (u & 0xf) as u8;
                        tmp[n] = if d < 10 {
                            b'0' + d
                        } else if upper {
                            b'A' + (d - 10)
                        } else {
                            b'a' + (d - 10)
                        };
                        u >>= 4;
                        n += 1;
                    }
                }
                while n > 0 {
                    n -= 1;
                    push_byte(out, &mut w, tmp[n]);
                }
            }
            b'c' => push_byte(out, &mut w, val as u8),
            _ => {
                push_byte(out, &mut w, b'%');
                push_byte(out, &mut w, spec);
            }
        }
    }
    w
}

/// GSP Suspend/Resume (`SR`) metadata (`GspFwSRMeta`, REA `_nv041438rm` `param_3 == 1` and
/// `_nv041223rm`). Preserves WPR2 state across S3/RTD3 suspend/resume so Booter Reload
/// restores the existing WPR2 image instead of cold-booting GSP-RM.
pub const GSP_FW_SR_META_MAGIC: u64 = 0x8a3b_b9e6_c6c3_9d93;
pub const GSP_FW_SR_META_REVISION: u64 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspSrMeta {
    pub magic: u64,
    pub revision: u64,
    pub sysmem_addr_of_suspend_resume_data: u64,
    pub size_of_suspend_resume_data: u64,
    pub hmac: [u32; 8],
    pub flags: u32,
    pub is_suspend_resume: bool,
}

impl GspSrMeta {
    /// Builds a `GspFwSRMeta` record for S3/RTD3 suspend/resume (`_nv041438rm`).
    pub const fn new(sr_data_dma: u64, sr_data_bytes: u64) -> Self {
        Self {
            magic: GSP_FW_SR_META_MAGIC,
            revision: GSP_FW_SR_META_REVISION,
            sysmem_addr_of_suspend_resume_data: sr_data_dma,
            size_of_suspend_resume_data: sr_data_bytes,
            hmac: [0; 8],
            flags: 0,
            is_suspend_resume: true,
        }
    }

    /// Serializes the leading 32-byte `GspFwSRMeta` header in little-endian wire order.
    pub fn write_header_le(&self, out: &mut [u8]) -> Option<usize> {
        if out.len() < 32 {
            return None;
        }
        out[0..8].copy_from_slice(&self.magic.to_le_bytes());
        out[8..16].copy_from_slice(&self.revision.to_le_bytes());
        out[16..24].copy_from_slice(&self.sysmem_addr_of_suspend_resume_data.to_le_bytes());
        out[24..32].copy_from_slice(&self.size_of_suspend_resume_data.to_le_bytes());
        Some(32)
    }
}
