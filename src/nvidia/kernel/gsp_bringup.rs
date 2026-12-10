//! Live-ready Turing–Blackwell GSP-RM firmware loader, boot handshake driver,
//! and persistent RPC forwarding bridge (`GspRpcSession`).
//!
//! Pre-GSP architectures (Maxwell, Pascal, Volta) remain on the pre-GSP first-open
//! path in `adapter_start.rs`. Turing (`TU10x`/`TU11x`), Ampere (`GA10x`),
//! Ada (`AD10x`), Hopper (`GH100`), and Blackwell (`GB10x`/`GB20x`) route here via
//! `BootId::from_pmc_boot(pmc_boot_0, pmc_boot_42)`.
//!
//! REA symbols wired from `nv-kernel.o_binary` (580.178.04):
//! - `_nv054965rm` / `_nv054967rm`: `rpc_message_header_v` init
//! - `_nv000343rm` / `_nv000342rm`: `GspMsgQueueSendCommand` / `ReceiveStatusMessage`
//! - `_nv013893rm`: `CONTINUATION_RECORD` (`0x47`) fragmentation & reassembly
//! - `_nv041450rm`: `kgspWaitForRmInitDone` (`GSP_INIT_DONE` `0x1001`, `GSP_RUN_CPU_SEQUENCER` `0x1002`, `GSP_POST_NOCAT_RECORD` `0x1020`)
//! - `_nv054434rm`: `ALLOC_ROOT` (`0x02`)
//! - `_nv054866rm`: `rpcRmApiAlloc` (`GSP_RM_ALLOC` `0x67`)
//! - `_nv054869rm`: `rpcRmApiControl` (`GSP_RM_CONTROL` `0x4c`)
//! - `_nv054889rm`: `rpcRmApiFree` (`FREE` `0x0a`)
//! - `_nv054887rm`: `rpcRmApiDupObject` (`DUP_OBJECT` `0x15`)
//! - `_nv054844rm`: `rpcMapMemoryDma` (`MAP_MEMORY_DMA` `0x0e`)
//! - `_nv054924rm`: `UNLOADING_GUEST_DRIVER` v1 (`0x2f`)
use crate::{
    clock::LinuxClock,
    dma::LinuxDma,
    gpu::{GpuLease, LockedGpuRegisters, SoftwareOperations, SoftwareOwner},
};
#[cfg(not(nv_rs_edu_guest))]
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use core::{ffi::c_void, mem, ptr, ptr::NonNull};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    dma::{Backend, Backing, DeviceMapping},
    gpu::{
        chip_arch::{ArchFamily, BootId},
        fwsec_vbios::{capture_ada_fwsec, AdaFwsecDma, FwsecCommand, FwsecPrepareError, ADA_PROM_BYTES},
        gsp_boot::{
            init_ada_r620_wpr, read_ada_framebuffer_bounds, read_ada_vga_workspace, AdaBootWait,
            AdaBootStage, AdaColdBoot, AdaNormalUnload, AdaWprFirmware,
            AdaWprPolicy, GspFirmwareChipFamily, GspFwWprMeta, GspRadix3Layout,
            LibosMemoryRegionInitArgument, LibosMemoryRegionKind, LibosMemoryRegionLoc, PageRun,
            reset_gsp_falcon_applies_to,
        },
        gsp_client::{
            unset_page_directory_params, COPY_SERVER_RESERVED_PDES_CMD,
            COPY_SERVER_RESERVED_PDES_PARAMS, SET_PAGE_DIRECTORY_CMD, UNSET_PAGE_DIRECTORY_CMD,
        },
        gsp_image,
        gsp_info::{R620ClientInfo, R620GpuIdentity, R620PciInfo, R620StaticInfo, R620SystemInfo},
        gsp_rpc::{
            encode_set_page_directory_620, event, func, set_page_directory_params_620,
            ContinuationAssembler, RpcHeader, DupObjectPayload, FreePayload, GspAbiVersion,
            GspPostNocatRecord, MapMemoryDmaPayload, RmAllocHeader, RmControlHeader,
            UnloadingGuestDriverPayload, ALLOC_ROOT_PAYLOAD_BYTES, DEFAULT_GSP_ABI,
            DUP_OBJECT_PAYLOAD_BYTES, FREE_PAYLOAD_BYTES, MAP_MEMORY_DMA_PAYLOAD_BYTES,
            MSG_ELEM_HEADER_BYTES, MSG_ELEM_HDR_620_NO_ENC, MSG_PAGE_BYTES, RM_ALLOC_HEADER_BYTES,
            RM_CONTROL_HEADER_BYTES, RPC_HEADER_BYTES, SET_PAGE_DIRECTORY_PAYLOAD_BYTES,
            UNLOADING_GUEST_DRIVER_V1_BYTES,
        },
        gsp_sequencer::SequencerHost,
        gsp_transport::{
            self, GspBootConfig, R620BootQueues, R620LinkedQueues, R620QueueMemory, RingIndices,
            PRIMARY_QUEUE_ID,
        },
        registers::RegisterIo,
    },
};

const GSP_RING_PAGES: u32 = 4;
const GSP_RING_BYTES: usize = (GSP_RING_PAGES as usize) * MSG_PAGE_BYTES;
const GSP_SCRATCH_BYTES: usize = 2 * MSG_PAGE_BYTES;
/// Maximum payload bytes buffered in the heap-allocated `GspWorkspace` per RPC call
/// (64 KiB covers up to the 54,352-byte `0x2080a612` R620 control via `CONTINUATION_RECORD`).
pub const GSP_MAX_RPC_PAYLOAD: usize = 16 * MSG_PAGE_BYTES;
/// Per-packet RPC chunk cap (`MSG_PAGE_BYTES - MSG_ELEM_HEADER_BYTES = 0xfd0`) so
/// every packet fits in one 4 KiB ring slot and larger payloads exercise `CONTINUATION_RECORD`.
pub const GSP_PACKET_MAX_RPC_BYTES: usize = MSG_PAGE_BYTES - MSG_ELEM_HEADER_BYTES;
const GSP_WPR_META_DMA_BYTES: u64 = 0x1000;
/// Size of one radix3 firmware-data run. 580.178.04 asks `memdescCreate` for
/// `NV_MEMORY_NONCONTIGUOUS` and fills the level-2 entries from `memdescGetPhysAddrs`, so the
/// run size is only an allocator choice: this keeps the ~30 MB `.fwimage` from ever needing a
/// single contiguous allocation while staying far below the per-context DMA slot count.
const GSP_RADIX3_CHUNK_BYTES: u64 = 0x20_0000;
/// Runs needed to cover 64 MiB of firmware data at [`GSP_RADIX3_CHUNK_BYTES`].
const GSP_RADIX3_MAX_CHUNKS: usize = 32;
const GSP_DEFAULT_FB_SIZE: u64 = 16u64 << 30;
const GSP_BOOT_POLL_ITERS: u32 = 100_000;
const GSP_RPC_POLL_ITERS: u32 = 100_000;
const MAX_GSP_SESSIONS: usize = 8;

const NOTE_GSP_STAGE: u32 = 0x4753_0001;
const NOTE_GSP_FAMILY: u32 = 0x4753_0002;
const NOTE_GSP_FW_STATUS: u32 = 0x4753_0003;
const NOTE_GSP_SEQ_CMDS: u32 = 0x4753_0004;
const NOTE_GSP_UNLOAD: u32 = 0x4753_0005;
const NOTE_GSP_IMAGE_DMA: u32 = 0x4753_0006;
const NOTE_GSP_QUEUE_DMA: u32 = 0x4753_0007;
const NOTE_GSP_BOOT_DMA: u32 = 0x4753_0008;
const NOTE_GSP_ADA_USABLE_FB_MB: u32 = 0x4753_0009;
const NOTE_GSP_ADA_MMU_LOCK_START_PAGE: u32 = 0x4753_000a;
const NOTE_GSP_ADA_VGA_WORKSPACE_PAGE: u32 = 0x4753_000b;
const NOTE_GSP_ADA_FRTS_PAGE: u32 = 0x4753_000c;
const NOTE_GSP_ADA_FWSEC_DMA: u32 = 0x4753_000d;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_ADA_COLD_STAGE: u32 = 0x4753_000e;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_ADA_FWSEC_TIMEOUT: u32 = 0x4753_000f;
const NOTE_GSP_BINDATA_DMA: u32 = 0x4753_0010;
/// CPU-side heap from the static-info FB region table, first and last MiB.
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_ADA_HEAP_BASE_MB: u32 = 0x4753_0047;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_ADA_HEAP_LAST_MB: u32 = 0x4753_0048;
const NOTE_GSP_UNHANDLED_KIND: u32 = 0x4753_0011;
const NOTE_GSP_UNHANDLED_ID: u32 = 0x4753_0012;
/// Normal Ada unload: GSP_SUSPEND could not be sent or was not acknowledged (errno), and
/// the stock teardown ran anyway and completed (WPR2 down; `NOTE_GSP_UNLOAD` follows).
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_ADA_SUSPEND_FAILED: u32 = 0x4753_0013;
/// GFW-boot wait before the Ada preflight: GFW_BOOT progress (0xff = completed; all ones =
/// unreadable), then the time waited in microseconds with bit 31 set if the GSP falcon
/// never halted.
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_ADA_GFW_BOOT: u32 = 0x4753_0014;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_ADA_GFW_WAIT_US: u32 = 0x4753_0015;
/// GSP-client layer of the R620 session (`gsp_client.rs`): its start (0 or errno), the kernel-side area's floor and
/// the last byte of the client heap (MiB), the BAR1 window (MiB mapped from VRAM 0; 0: none).
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_CLIENT_START: u32 = 0x4753_0040;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_CLIENT_AREA_MB: u32 = 0x4753_0041;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_CLIENT_HEAP_LAST_MB: u32 = 0x4753_0042;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_CLIENT_BAR1_MB: u32 = 0x4753_0043;
/// Page directories: the generic `SET_PAGE_DIRECTORY` control's RM status, the status of the dedicated RPC tried after
/// a refusal, the `UNSET_PAGE_DIRECTORY` status, and the `COPY_SERVER_RESERVED_PDES` status of a VA space UVM does not
/// own (all ones: no directories could be built).
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_CLIENT_SET_PD: u32 = 0x4753_0044;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_CLIENT_SET_PD_RPC: u32 = 0x4753_0045;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_CLIENT_UNSET_PD: u32 = 0x4753_0046;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_CLIENT_SERVER_PDES: u32 = 0x4753_0049;
/// A runtime request timed out (the errno): the session is treated as wedged, no further request is issued.
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_RUNTIME_WEDGED: u32 = 0x4753_004a;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_ADA_STATUS_HEADER: u32 = 0x4753_0020;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_ADA_STATUS_CPU: u32 = 0x4753_0025;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_ADA_STATUS_MAILBOX: u32 = 0x4753_0026;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_GSP_ADA_LIBOS_LOG: u32 = 0x4753_0028;
// Radix3 maps each 4 KiB page independently. Keep coherent allocations below
// the Linux DMA-direct allocator's maximum order, even without an IOMMU.
const GSP_IMAGE_DMA_CHUNK: usize = 512 * 1024;
const GSP_IMAGE_DMA_SEGMENTS: usize = 128;

static mut GSP_ABI: GspAbiVersion = DEFAULT_GSP_ABI;

/// Sets the active GSP-RM wire protocol ABI (`620` -> `R620` MCTP+NVDM, `580` -> `R580` legacy).
pub fn set_gsp_abi(abi: GspAbiVersion) {
    unsafe {
        *ptr::addr_of_mut!(GSP_ABI) = abi;
    }
}

/// Returns the active GSP-RM wire protocol ABI (default: `GspAbiVersion::R620` = `620.70.06`).
pub fn gsp_abi() -> GspAbiVersion {
    unsafe { *ptr::addr_of!(GSP_ABI) }
}

#[repr(C)]
#[derive(Default)]
struct LinuxGspPciInfo {
    bars: [u64; 3],
    pci_identity: [u32; 3],
    host_page_bytes: u32,
    max_user_va: u64,
    pcie_device_control2: u32,
    pcie_link_cap: u32,
}

unsafe extern "C" {
    fn nv_rs_pci_gsp_info(pci: *mut c_void, info: *mut LinuxGspPciInfo) -> i32;
    fn nv_rs_pci_link_regs(pci: *mut c_void, regs: *mut u32) -> i32;
    fn nv_rs_firmware_request(
        pci: *mut c_void,
        name: *const u8,
        data: *mut *const u8,
        size: *mut usize,
        handle: *mut *mut c_void,
    ) -> i32;
    fn nv_rs_firmware_release(handle: *mut c_void);
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
    fn nv_rs_clock_store_process_context() -> bool;
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
    /// Process context only (`kernel-open/nvidia/ga10x_adapter.c`).
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_os_sleep_us(microseconds: u32);
    fn nv_rs_pci_gpu_id(pci: *mut c_void) -> u32;
    fn nv_rs_pci_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_quiesce_dma(pci: *mut c_void) -> i32;
    fn nv_rs_pci_bus_master(pci: *mut c_void, enable: bool) -> i32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_r620_ada_runtime_requested(pci: *mut c_void) -> bool;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_runtime_park_wait_ms(pci: *mut c_void, ms: u32) -> i32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_engine_events_later();
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_os_tgid() -> u32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_runtime_rm_complete(pci: *mut c_void, rc: i32);
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_runtime_request_rm(pci: *mut c_void) -> i32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_os_kernel_write(token: u64, offset: u64, bytes: *const u8, length: usize) -> u32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_runtime_gr_reset_complete(pci: *mut c_void, rc: i32);
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_runtime_hshub_complete(pci: *mut c_void, rc: i32);
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_gsp_event_log(pci: *mut c_void, function: u32, a: u32, b: u32, text: *const u8, length: u32);
    fn nv_rs_unlock_ada_tensor() -> bool;
    fn nv_rs_ada_tensor_unlock_log(gpu_id: u32, status: u8, plm: u32, ss0: u32, ss1: u32);
    fn nv_rs_dyn_bar1_p2p() -> bool;
    fn nv_rs_unpriv_profiling() -> bool;
    fn nv_rs_disable_ecc() -> bool;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_r620_usermode_legacy() -> bool;
}

#[inline]
fn zero_bytes_novec(dst: &mut [u8]) {
    let mut i = 0usize;
    while i < dst.len() {
        dst[i] = core::hint::black_box(0);
        i += 1;
    }
}

#[inline]
fn copy_bytes_novec(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    while i < n {
        dst[i] = core::hint::black_box(src[i]);
        i += 1;
    }
}

#[inline]
fn rd_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn rd_u64_le(buf: &[u8], off: usize) -> u64 {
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

#[inline]
fn wr_u32_le(buf: &mut [u8], off: usize, val: u32) {
    let b = val.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
}

#[inline]
fn wr_u64_le(buf: &mut [u8], off: usize, val: u64) {
    let b = val.to_le_bytes();
    let mut i = 0usize;
    while i < 8 {
        buf[off + i] = b[i];
        i += 1;
    }
}

struct LoadedGspFirmware {
    handle: NonNull<c_void>,
    data: NonNull<u8>,
    size: usize,
}

impl LoadedGspFirmware {
    unsafe fn request(
        pci: *mut c_void,
        family: GspFirmwareChipFamily,
        abi: GspAbiVersion,
    ) -> Result<Self, i32> {
        let name = gsp_image::firmware_filename_cstr_for_abi(family, abi).ok_or(-95)?;
        unsafe { Self::request_named(pci, name) }
    }

    /// The legacy GSP-RM session's container (`boot_gsp_rm` below the R620 Ada runtime): one
    /// candidate per release the session's ABI is defined for. R580 has one, R620 has 620.70.06 and
    /// then 620.73.04. A host installs one of them, so the first path that loads wins; -ENOENT on a
    /// missing one is expected.
    unsafe fn request_for_session(
        pci: *mut c_void,
        family: GspFirmwareChipFamily,
    ) -> Result<Self, i32> {
        let mut last = -95;
        for release in gsp_image::releases_for_abi(gsp_abi()) {
            let Some(name) = gsp_image::firmware_filename_cstr_for_release(family, *release) else {
                continue;
            };
            match unsafe { Self::request_named(pci, name) } {
                Ok(fw) => return Ok(fw),
                Err(-5) => return Err(-5),
                Err(err) => last = err,
            }
        }
        Err(last)
    }

    #[inline(never)]
    unsafe fn request_path(pci: *mut c_void, path: &str) -> Result<Self, i32> {
        let raw = path.as_bytes();
        if raw.is_empty() || raw.len() >= 96 {
            return Err(-22);
        }
        let mut buf = core::mem::MaybeUninit::<[u8; 96]>::uninit();
        let dst = buf.as_mut_ptr().cast::<u8>();
        for (i, &b) in raw.iter().enumerate() {
            unsafe { ptr::write_volatile(dst.add(i), b) };
        }
        unsafe { ptr::write_volatile(dst.add(raw.len()), 0) };
        let mut data = ptr::null();
        let mut size = 0usize;
        let mut handle = ptr::null_mut();
        let err = unsafe {
            nv_rs_firmware_request(pci, dst.cast_const(), &mut data, &mut size, &mut handle)
        };
        if err != 0 {
            return Err(err);
        }
        let (Some(handle), Some(data)) = (NonNull::new(handle), NonNull::new(data.cast_mut()))
        else {
            if !handle.is_null() {
                unsafe { nv_rs_firmware_release(handle) };
            }
            return Err(-5);
        };
        Ok(Self { handle, data, size })
    }

    unsafe fn request_named(pci: *mut c_void, name: &'static [u8]) -> Result<Self, i32> {
        unsafe {
            let mut data = ptr::null();
            let mut size = 0usize;
            let mut handle = ptr::null_mut();
            let err = nv_rs_firmware_request(pci, name.as_ptr(), &mut data, &mut size, &mut handle);
            if err != 0 {
                return Err(err);
            }
            let (Some(handle), Some(data)) = (NonNull::new(handle), NonNull::new(data.cast_mut()))
            else {
                if !handle.is_null() {
                    nv_rs_firmware_release(handle);
                }
                return Err(-5);
            };
            Ok(Self { handle, data, size })
        }
    }

    fn bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.data.as_ptr(), self.size) }
    }
}

impl Drop for LoadedGspFirmware {
    fn drop(&mut self) {
        unsafe { nv_rs_firmware_release(self.handle.as_ptr()) };
    }
}

/// Heap-allocated workspace keeping kernel stack frames well below 1,024 bytes.
pub(crate) struct GspWorkspace {
    wpr_meta: GspFwWprMeta,
    wpr_bytes: [u8; 256],
    cmdq: [u8; GSP_RING_BYTES],
    msgq: [u8; GSP_RING_BYTES],
    scratch: [u8; GSP_SCRATCH_BYTES],
    payload_page: [u8; 0x1000],
    // Boot payload buffers live on the heap so `boot_gsp_rm`'s frame stays under 1 KiB.
    /// Page tables only; the firmware data pages are the chunks below.
    radix3_dma: Option<DmaBuffer>,
    /// `.fwimage` data pages, allocated as [`GSP_RADIX3_CHUNK_BYTES`] runs.
    radix3_data: [Option<DmaBuffer>; GSP_RADIX3_MAX_CHUNKS],
    /// Device address and length of each `radix3_data` run, for the level-2 PTEs.
    radix3_runs: [PageRun; GSP_RADIX3_MAX_CHUNKS],
    signature_dma: Option<DmaBuffer>,
    crash_report_dma: Option<DmaBuffer>,
    bootloader_dma: Option<DmaBuffer>,
    /// `sizeOfBootloader`: the raw ucode image length, not the padded allocation.
    bootloader_bytes: u64,
    tx_payload: [u8; GSP_MAX_RPC_PAYLOAD],
    rx_payload: [u8; GSP_MAX_RPC_PAYLOAD],
}

struct HeapWorkspace(NonNull<GspWorkspace>);

impl HeapWorkspace {
    fn allocate() -> Result<Self, i32> {
        let raw = unsafe { nv_rs_clock_store_alloc(mem::size_of::<GspWorkspace>()) }
            .cast::<GspWorkspace>();
        NonNull::new(raw).map(Self).ok_or(-12)
    }

    fn as_mut(&mut self) -> &mut GspWorkspace {
        unsafe { self.0.as_mut() }
    }

    fn into_raw(self) -> *mut GspWorkspace {
        let ptr = self.0.as_ptr();
        mem::forget(self);
        ptr
    }
}

impl Drop for HeapWorkspace {
    fn drop(&mut self) {
        let _ = unsafe { nv_rs_clock_store_free(self.0.as_ptr().cast()) };
    }
}

struct DmaBuffer {
    backing: Backing,
    mapping: DeviceMapping,
}

impl DmaBuffer {
    fn allocate(dma: &mut LinuxDma, bytes: u64) -> Result<Self, i32> {
        let backing = dma.allocate(bytes, 0x1000).map_err(|e| e.0)?;
        let mapping = match dma.map(&backing) {
            Ok(m) => m,
            Err(e) => {
                let _ = dma.release(&backing);
                return Err(e.0);
            }
        };
        Ok(Self { backing, mapping })
    }

    fn release(self, dma: &mut LinuxDma) {
        let _ = dma.unmap(&self.backing, &self.mapping);
        let _ = dma.release(&self.backing);
    }
}
/// Releases the scattered firmware-data pages.
#[inline(never)]
fn release_radix3_data(chunks: &mut [Option<DmaBuffer>], dma: &mut LinuxDma) {
    for chunk in chunks.iter_mut() {
        if let Some(b) = chunk.take() {
            b.release(dma);
        }
    }
}

/// Allocates the radix3, signature, crash-report and bootloader buffers into the heap
/// workspace and fills them (`kgspCreateRadix3`, `_kgspCreateSignatureMemdesc`, CrashCat
/// queue, `kgspPrepareBootBinaryImage`).
#[inline(never)]
fn prepare_boot_payload_dma(
    ws: &mut GspWorkspace,
    dma: &mut LinuxDma,
    fw_bytes: &[u8],
    boot_id: nv_rs_core::gpu::chip_arch::BootId,
    ext_bootloader: Option<&[u8]>,
) -> Result<(), i32> {
    let fw_family = nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily::from_boot_id(&boot_id);
    let bundled_ucode = nv_rs_core::gpu::gsp_ucode::bootloader_for(fw_family);
    let bootloader_len = match (bundled_ucode, ext_bootloader) {
        (Some(u), _) => u.image.len(),
        (None, Some(bytes)) if !bytes.is_empty() => bytes.len(),
        _ => return Err(-2), // -ENOENT: bootloader firmware file missing
    };
    let sizes = gsp_transport::boot_payload_sizes(fw_bytes, boot_id, false, gsp_abi())
        .map_err(status_errno)?;
    let layout = GspRadix3Layout::compute(sizes.fwimage_bytes).ok_or(-22)?;
    // Page tables stay one small contiguous allocation; only the firmware data pages are
    // scattered, and the level-2 entries carry each page's real address.
    let radix3 = DmaBuffer::allocate(dma, layout.pt_bytes)?;
    // The run list lives in the heap workspace: 32 entries on this frame would blow the
    // 1 KiB budget, and moving an array of them lowers to `memcpy`, which the module gate
    // rejects.
    for chunk in ws.radix3_data.iter_mut() {
        *chunk = None;
    }
    let mut run_count = 0usize;
    let mut remaining = layout.num_pages * 0x1000;
    while remaining != 0 {
        if run_count == GSP_RADIX3_MAX_CHUNKS {
            release_radix3_data(&mut ws.radix3_data, dma);
            radix3.release(dma);
            return Err(-12);
        }
        let bytes = remaining.min(GSP_RADIX3_CHUNK_BYTES);
        let chunk = match DmaBuffer::allocate(dma, bytes) {
            Ok(b) => b,
            Err(e) => {
                release_radix3_data(&mut ws.radix3_data, dma);
                radix3.release(dma);
                return Err(e);
            }
        };
        ws.radix3_runs[run_count] = PageRun::new(chunk.mapping.address, bytes);
        ws.radix3_data[run_count] = Some(chunk);
        run_count += 1;
        remaining -= bytes;
    }
    let signature = match DmaBuffer::allocate(dma, sizes.signature_alloc_bytes) {
        Ok(b) => b,
        Err(e) => {
            release_radix3_data(&mut ws.radix3_data, dma);
            radix3.release(dma);
            return Err(e);
        }
    };
    let crash_report = match DmaBuffer::allocate(dma, gsp_transport::GSP_CRASH_REPORT_BYTES) {
        Ok(b) => b,
        Err(e) => {
            signature.release(dma);
            release_radix3_data(&mut ws.radix3_data, dma);
            radix3.release(dma);
            return Err(e);
        }
    };

    // The bootloader is never a section of the firmware container and never a queue alias.
    let bootloader_alloc_bytes = (bootloader_len as u64 + 0xfff) & !0xfff;
    let bootloader = match DmaBuffer::allocate(dma, bootloader_alloc_bytes) {
        Ok(b) => b,
        Err(e) => {
            crash_report.release(dma);
            signature.release(dma);
            release_radix3_data(&mut ws.radix3_data, dma);
            radix3.release(dma);
            return Err(e);
        }
    };

    let radix3_addr = radix3.mapping.address;
    let res = gsp_transport::write_boot_payloads(
        fw_bytes,
        boot_id,
        false,
        gsp_abi(),
        radix3_addr,
        &ws.radix3_runs[..run_count],
        &mut ws.payload_page,
        &mut KernelPayloadSink {
            dma,
            radix3: &radix3,
            radix3_chunks: &ws.radix3_data,
            radix3_runs: &ws.radix3_runs[..run_count],
            signature: &signature,
            crash_report: &crash_report,
            bootloader: &bootloader,
        },
        bundled_ucode,
    )
    .map_err(status_errno)
    .and_then(|_| {
        if bundled_ucode.is_none() {
            if let Some(bytes) = ext_bootloader {
                unsafe { dma.write_backing(&bootloader.backing, 0, bytes) }.map_err(|e| e.0)?;
            }
        }
        Ok(())
    })
    .and_then(|_| dma.flush_backing(&radix3.backing).map_err(|e| e.0))
    .and_then(|_| dma.flush_backing(&signature.backing).map_err(|e| e.0))
    .and_then(|_| dma.flush_backing(&crash_report.backing).map_err(|e| e.0));

    // Every data chunk received part of the image, so each one needs its own write-back.
    let res = if res.is_ok() {
        let mut flushed: Result<(), i32> = Ok(());
        for chunk in ws.radix3_data.iter().flatten() {
            if let Err(e) = dma.flush_backing(&chunk.backing) {
                flushed = Err(e.0);
                break;
            }
        }
        flushed
    } else {
        res
    };

    let res = match res {
        Ok(()) => dma.flush_backing(&bootloader.backing).map_err(|e| e.0),
        Err(e) => Err(e),
    };

    if let Err(e) = res {
        bootloader.release(dma);
        crash_report.release(dma);
        signature.release(dma);
        release_radix3_data(&mut ws.radix3_data, dma);
        radix3.release(dma);
        return Err(e);
    }

    ws.radix3_dma = Some(radix3);
    ws.signature_dma = Some(signature);
    ws.crash_report_dma = Some(crash_report);
    ws.bootloader_dma = Some(bootloader);
    // `sizeOfBootloader` is `pKernelGsp->gspRmBootUcodeSize`: the image length, not the
    // page-aligned allocation `kgspPrepareBootBinaryImage_IMPL` maps it into.
    ws.bootloader_bytes = bootloader_len as u64;
    Ok(())
}

/// Addresses of the four boot payload buffers: radix3 page tables, signature, crash-report
/// queue, and the bootloader image with its `sizeOfBootloader`. Every one is mandatory once
/// `prepare_boot_payload_dma` succeeds, and a zero device address is a valid mapping, so
/// absence is reported by the `Option` itself rather than by an address test.
#[inline(never)]
fn payload_boot_dma(ws: &mut GspWorkspace) -> Result<(u64, u64, u64, (u64, u64)), i32> {
    match (
        ws.radix3_dma.as_ref(),
        ws.signature_dma.as_ref(),
        ws.crash_report_dma.as_ref(),
        ws.bootloader_dma.as_ref(),
    ) {
        (Some(r), Some(s), Some(c), Some(b)) => Ok((
            r.mapping.address,
            s.mapping.address,
            c.mapping.address,
            (b.mapping.address, ws.bootloader_bytes),
        )),
        _ => Err(-12),
    }
}

/// Stops the GSP RISC-V core before its boot payload DMA goes back to the allocator.
///
/// `reset_gsp_falcon` is `kflcnReset_TU102`, the sequence `kgspTeardown_TU102` reaches
/// through `kflcnReset_HAL` (`kflcnPreResetWait_GA102`, `kgspResetHw_TU102` then
/// `kflcnWaitForResetToFinish_TU102`), so `true` means the pre-reset handshake, the
/// `ENGINE.RESET` toggle and the IMEM/DMEM scrubbers all completed before the caller
/// frees these buffers. Keeping the register lease and its `Result` out of line leaves
/// `boot_gsp_rm`'s frame under its 1,024-byte budget.
///
/// Families whose `kflcnResetHw` we have not implemented (`kgspResetHw_GH100`,
/// `kgspResetHw_GB100` wait on `ENGINE.RESET_STATUS` instead of just the propagation
/// reads) report `false`, so their buffers stay allocated rather than being freed on a
/// reset that does not prove the engine stopped.
#[inline(never)]
fn run_sec2_booter_load(
    guard: &mut crate::gpu::LockedGpuRegisters,
    dma: &mut LinuxDma,
    blob: &[u8],
    wpr_meta_dma: u64,
) {
    let Ok(parsed) = nv_rs_core::gpu::ga10x_gsp::parse_booter(blob) else {
        return;
    };
    let start = parsed.data_off as usize;
    let end = start.saturating_add(parsed.ucode.image_len as usize);
    if end > blob.len() || parsed.ucode.image_len == 0 {
        return;
    }
    let img_bytes = &blob[start..end];
    let alloc_len = (img_bytes.len() as u64 + 0xfff) & !0xfff;
    let Ok(booter_dma) = DmaBuffer::allocate(dma, alloc_len) else {
        return;
    };
    let write_ok = unsafe { dma.write_backing(&booter_dma.backing, 0, img_bytes) }
        .and_then(|_| dma.flush_backing(&booter_dma.backing))
        .is_ok();
    if write_ok {
        let desc = nv_rs_core::gpu::gsp_boot::Sec2BooterLoadDesc {
            image_dma: booter_dma.mapping.address,
            imem_size: parsed.ucode.imem_size,
            imem_offset: parsed.ucode.imem_base_img,
            sec_imem_offset: parsed.ucode.imem_base,
            dmem_size: parsed.ucode.dmem_size,
            dmem_offset: parsed.ucode.dmem_base_img,
            wpr_meta_dma,
            max_poll_iters: GSP_BOOT_POLL_ITERS,
        };
        let _ = nv_rs_core::gpu::gsp_boot::execute_sec2_booter_load(guard, &desc);
    }
    booter_dma.release(dma);
}

#[inline(never)]
fn stop_gsp_engine(lease: &GpuLease, family: ArchFamily) -> bool {
    unsafe { lease.lock_register_io() }
        .map(|mut guard| {
            nv_rs_core::gpu::gsp_boot::reset_gsp_falcon_for_family(&mut guard, family).is_ok()
        })
        .unwrap_or(false)
}

/// Streams the GSP boot payloads into their own DMA buffers, one page at a time.
struct KernelPayloadSink<'a> {
    dma: &'a mut LinuxDma,
    radix3: &'a DmaBuffer,
    radix3_chunks: &'a [Option<DmaBuffer>],
    radix3_runs: &'a [PageRun],
    signature: &'a DmaBuffer,
    crash_report: &'a DmaBuffer,
    bootloader: &'a DmaBuffer,
}

impl gsp_transport::GspPayloadSink for KernelPayloadSink<'_> {
    fn write(
        &mut self,
        buffer: gsp_transport::GspPayloadBuffer,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), NvStatus> {
        let target = match buffer {
            gsp_transport::GspPayloadBuffer::Radix3 => self.radix3,
            gsp_transport::GspPayloadBuffer::Radix3Data => {
                return self.write_radix3_data(offset, bytes)
            }
            gsp_transport::GspPayloadBuffer::Signature => self.signature,
            gsp_transport::GspPayloadBuffer::CrashReport => self.crash_report,
            gsp_transport::GspPayloadBuffer::Bootloader => self.bootloader,
        };
        unsafe {
            self.dma
                .write_backing(&target.backing, offset, bytes)
                .map_err(|_| NvStatus(0x40))
        }
    }
}

impl KernelPayloadSink<'_> {
    /// Scatters one contiguous payload slice across the firmware data runs, so a 30 MB
    /// `.fwimage` can land in several physically separate chunks.
    fn write_radix3_data(&mut self, offset: u64, bytes: &[u8]) -> Result<(), NvStatus> {
        let dma = &mut *self.dma;
        let runs = self.radix3_runs;
        let chunks = self.radix3_chunks;
        let mut written = 0usize;
        let mut base = 0u64;
        for (index, run) in runs.iter().enumerate() {
            if written == bytes.len() {
                return Ok(());
            }
            let end = base.checked_add(run.bytes).ok_or(NvStatus(0x40))?;
            let at = offset.checked_add(written as u64).ok_or(NvStatus(0x40))?;
            if at >= end {
                base = end;
                continue;
            }
            let start = at - base;
            let take = ((run.bytes - start) as usize).min(bytes.len() - written);
            let chunk = chunks
                .get(index)
                .and_then(Option::as_ref)
                .ok_or(NvStatus(0x40))?;
            unsafe {
                dma.write_backing(&chunk.backing, start, &bytes[written..written + take])
                    .map_err(|_| NvStatus(0x40))?;
            }
            written += take;
            base = end;
        }
        if written == bytes.len() {
            Ok(())
        } else {
            Err(NvStatus(0x40))
        }
    }
}


#[derive(Clone, Copy, PartialEq, Eq)]
enum AdaStopPhase {
    Inactive,
    Running,
    SuspendIssued,
    Finishing,
    Stopped,
}

/// Owns the R620 allocations across preflight, Ada startup, and normal stop.
struct R620PreparedDma {
    dma: LinuxDma,
    dma_exposed: bool,
    start_error: Option<i32>,
    buffers_closed: bool,
    linked: Option<R620LinkedQueues>,
    identity: R620GpuIdentity,
    stop_phase: AdaStopPhase,
    chip_id0: u32,
    poll_limit: u32,
    image: R620RadixDma,
    bindata: R620RadixDma,
    signature: Option<DmaBuffer>,
    queues: R620QueueDma,
    sysmem_flush: Option<DmaBuffer>,
    boot: Option<DmaBuffer>,
    wpr: Option<DmaBuffer>,
    fwsec: Option<DmaBuffer>,
    fwsec_descriptor: Option<AdaFwsecDma>,
    fwsec_sb: Option<(DmaBuffer, AdaFwsecDma)>,
    scrubber: Option<(DmaBuffer, gsp_image::AdaSec2Dma)>,
    sec2: [Option<(DmaBuffer, gsp_image::AdaSec2Dma)>; 2],
    app_version: u32,
    system_info: [u8; 512],
    system_info_bytes: usize,
    /// The GSP-client layer of a runtime whose stop was not confirmed (`run_r620_ada_runtime`), with the system
    /// memory GSP-RM was given for its objects. [`retire_stopped_r620`] releases it once the DMA quiesce is
    /// confirmed. Null: none.
    #[cfg(not(nv_rs_edu_guest))]
    stopped_layer: *mut crate::ga10x::Ga10xGpu,
}

struct R620RadixDma {
    parts: [mem::MaybeUninit<DmaBuffer>; GSP_IMAGE_DMA_SEGMENTS],
    part_count: usize,
    root: Option<DmaBuffer>,
    bytes: u64,
}

impl R620RadixDma {
    unsafe fn initialize_at(ptr: *mut Self) {
        // Entries in parts are MaybeUninit until their allocation succeeds.
        unsafe {
            ptr::addr_of_mut!((*ptr).part_count).write(0);
            ptr::addr_of_mut!((*ptr).root).write(None);
            ptr::addr_of_mut!((*ptr).bytes).write(0);
        }
    }

    fn args(&self) -> Option<(u64, u64)> {
        self.root.as_ref().map(|root| (root.mapping.address, self.bytes))
    }

    fn release(&mut self, dma: &mut LinuxDma) {
        if let Some(root) = self.root.take() {
            root.release(dma);
        }
        for part in &self.parts[..self.part_count] {
            unsafe { part.assume_init_read() }.release(dma);
        }
        self.part_count = 0;
        self.bytes = 0;
    }
}

static R620_OWNER_OPS: SoftwareOperations = SoftwareOperations {
    close_children: close_r620_children,
    finish: finish_r620_owner,
};

unsafe fn close_r620_children(allocation: NonNull<c_void>) -> Result<(), i32> {
    unsafe { allocation.cast::<R620PreparedDma>().as_mut() }.close_buffers()
}

unsafe fn finish_r620_owner(allocation: NonNull<c_void>) -> Result<(), i32> {
    let raw = allocation.cast::<R620PreparedDma>();
    if !unsafe { raw.as_ref() }.buffers_closed {
        return Err(-16);
    }
    if !unsafe { nv_rs_clock_store_process_context() } {
        return Err(-11);
    }
    unsafe {
        ptr::drop_in_place(raw.as_ptr());
        let _ = nv_rs_clock_store_free(allocation.as_ptr());
    }
    Ok(())
}

impl R620PreparedDma {
    fn allocate(pci: *mut c_void) -> Result<NonNull<Self>, i32> {
        let raw = NonNull::new(
            unsafe { nv_rs_clock_store_alloc(mem::size_of::<Self>()) }.cast::<Self>(),
        )
        .ok_or(-12)?;
        let dma = match unsafe { LinuxDma::from_owned_pci(pci, 32) } {
            Ok(dma) => dma,
            Err(err) => {
                let _ = unsafe { nv_rs_clock_store_free(raw.as_ptr().cast()) };
                return Err(err.0);
            }
        };
        let p = raw.as_ptr();
        // Initialize in place to keep the ownership record off the kernel stack.
        unsafe {
            ptr::addr_of_mut!((*p).dma).write(dma);
            ptr::addr_of_mut!((*p).dma_exposed).write(false);
            ptr::addr_of_mut!((*p).start_error).write(None);
            ptr::addr_of_mut!((*p).buffers_closed).write(false);
            ptr::addr_of_mut!((*p).linked).write(None);
            ptr::addr_of_mut!((*p).identity).write(R620GpuIdentity::empty());
            ptr::addr_of_mut!((*p).stop_phase).write(AdaStopPhase::Inactive);
            ptr::addr_of_mut!((*p).chip_id0).write(0);
            ptr::addr_of_mut!((*p).poll_limit).write(0);
            R620RadixDma::initialize_at(ptr::addr_of_mut!((*p).image));
            R620RadixDma::initialize_at(ptr::addr_of_mut!((*p).bindata));
            ptr::addr_of_mut!((*p).signature).write(None);
            ptr::addr_of_mut!((*p).queues.shared).write(None);
            ptr::addr_of_mut!((*p).queues.rm_args).write(None);
            ptr::addr_of_mut!((*p).queues.libos_args).write(None);
            ptr::addr_of_mut!((*p).queues.state_monitor).write(None);
            ptr::addr_of_mut!((*p).queues.notify_op).write(None);
            let logs = ptr::addr_of_mut!((*p).queues.logs).cast::<Option<DmaBuffer>>();
            for index in 0..ADA_LIBOS_LOGS.len() {
                logs.add(index).write(None);
            }
            ptr::addr_of_mut!((*p).boot).write(None);
            ptr::addr_of_mut!((*p).sysmem_flush).write(None);
            ptr::addr_of_mut!((*p).wpr).write(None);
            ptr::addr_of_mut!((*p).fwsec).write(None);
            ptr::addr_of_mut!((*p).fwsec_descriptor).write(None);
            ptr::addr_of_mut!((*p).fwsec_sb).write(None);
            ptr::addr_of_mut!((*p).scrubber).write(None);
            let sec2 = ptr::addr_of_mut!((*p).sec2).cast::<Option<(DmaBuffer, gsp_image::AdaSec2Dma)>>();
            sec2.write(None);
            sec2.add(1).write(None);
            ptr::addr_of_mut!((*p).app_version).write(0);
            // system_info is a byte array in kvzalloc storage.
            ptr::addr_of_mut!((*p).system_info_bytes).write(0);
            #[cfg(not(nv_rs_edu_guest))]
            ptr::addr_of_mut!((*p).stopped_layer).write(ptr::null_mut());
        }
        // Each Radix3 owner records which DMA parts have been allocated.
        Ok(raw)
    }

    /// Unwind preflight while this record is still entirely CPU-owned.
    unsafe fn close_unpublished(raw: NonNull<Self>) -> Result<(), i32> {
        unsafe {
            close_r620_children(raw.cast())?;
            finish_r620_owner(raw.cast())
        }
    }

    #[inline(never)]
    fn close_buffers(&mut self) -> Result<(), i32> {
        if self.dma_exposed {
            return Err(-16);
        }
        if self.buffers_closed {
            return Ok(());
        }
        let owner = self;
        owner.linked = None;
        let dma = &mut owner.dma;
        if let Some((buffer, _)) = owner.scrubber.take() {
            buffer.release(dma);
        }
        if let Some((buffer, _)) = owner.fwsec_sb.take() {
            buffer.release(dma);
        }
        if let Some(buffer) = owner.fwsec.take() {
            buffer.release(dma);
        }
        release_ada_sec2_booters(dma, &mut owner.sec2);
        if let Some(wpr) = owner.wpr.take() {
            wpr.release(dma);
        }
        if let Some(boot) = owner.boot.take() {
            boot.release(dma);
        }
        owner.queues.release(dma);
        if let Some(buffer) = owner.sysmem_flush.take() {
            buffer.release(dma);
        }
        if let Some(signature) = owner.signature.take() {
            signature.release(dma);
        }
        owner.bindata.release(dma);
        owner.image.release(dma);
        dma.close_in_place().map_err(|err| err.0)?;
        owner.buffers_closed = true;
        Ok(())
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn start_ada<'out>(
        &mut self,
        io: &mut impl RegisterIo,
        frame: &'out mut [u8],
        chip_id0: u32,
        poll_limit: u32,
        init_sequence: u64,
        enable_dma: impl FnOnce() -> Result<(), NvStatus>,
        retry: impl Fn(AdaBootWait) -> bool,
        progress: impl FnMut(AdaBootStage),
        unhandled: impl FnMut(u32, u32),
    ) -> Result<R620StaticInfo<'out>, i32> {
        if self.dma_exposed || self.buffers_closed {
            return Err(-16);
        }
        let system_info = self.system_info.get(..self.system_info_bytes).ok_or(-22)?;
        if system_info.is_empty() || !system_info.len().is_multiple_of(8)
            || frame.len() < 16 * MSG_PAGE_BYTES
        {
            return Err(-22);
        }
        let boot = AdaColdBoot {
            scrubber: Some(&self.scrubber.as_ref().ok_or(-5)?.1),
            fwsec: self.fwsec_descriptor.as_ref().ok_or(-5)?,
            booter: &self.sec2[0].as_ref().ok_or(-5)?.1,
            wpr_meta_dma: self.wpr.as_ref().ok_or(-5)?.mapping.address,
            libos_args_dma: self.queues.libos_args.as_ref().ok_or(-5)?.mapping.address,
            sysmem_flush_dma: self.sysmem_flush.as_ref().ok_or(-5)?.mapping.address,
            chip_id0, app_version: self.app_version, poll_limit, init_sequence,
        };
        let mut memory = LinuxR620Queue {
            dma: &mut self.dma,
            buffer: self.queues.shared.as_ref().ok_or(-5)?,
        };
        let boot_result = boot.execute(io, &mut memory, frame, system_info, || {
                self.dma_exposed = true;
                enable_dma()
            }, retry, progress, unhandled);
        let (queues, info) = match boot_result {
            Ok(result) => result,
            Err(status) => {
                let error = status_errno(status);
                if self.dma_exposed {
                    self.start_error = Some(error);
                }
                return Err(error);
            }
        };
        self.linked = Some(queues);
        self.identity.set_static_info(&info);
        // The heap CPU-RM manages, from the static-info FB region table; the RM forwarder
        // installs it for the RM API (`rm_install_fb_region`). The GSP-client facts (internal
        // handles, BAR1 root, engines) and the FB length are for the GSP-client layer, which
        // the runtime sets up next (`r620_client_start`).
        #[cfg(not(nv_rs_edu_guest))]
        {
            let state = rm_forward();
            state.static_fb_heap = info.fb_heap;
            state.client_info = info.client_info();
            state.fb_length = info.framebuffer_bytes.unwrap_or(0);
            state.client_heap = None;
        }
        self.chip_id0 = chip_id0;
        self.poll_limit = poll_limit;
        self.stop_phase = AdaStopPhase::Running;
        Ok(info)
    }

    /// Normal unload in stock `kgspUnloadRm` order (620.73.04 `kernel_gsp.c:6914-7126`):
    /// GSP_SUSPEND, the processor-suspend wait servicing GSP messages, then
    /// `kgspTeardown_TU102` (GSP reset, FWSEC-SB, Booter Unload). As in stock, a
    /// GSP_SUSPEND that cannot be sent or is not acknowledged does not skip the teardown
    /// (`AdaNormalUnload::teardown_after_suspend`), so WPR2 comes down and the owner can be
    /// retired. Returns the suspend failure, if any, once the teardown completed; a
    /// teardown failure, or a GPU that no longer answers, keeps the owner. `retry` bounds
    /// the suspend phase; `teardown_retry` starts a fresh budget for the teardown, as
    /// `kgspTeardown_TU102` resets the thread timeout first (`kernel_gsp_tu102.c:484-488`).
    #[inline(never)]
    fn stop_ada<R: RegisterIo>(
        &mut self,
        io: &mut R,
        frame: &mut [u8],
        sequence: u64,
        mut service_pending: impl FnMut(
            &mut R, &mut R620LinkedQueues, &mut LinuxR620Queue<'_>, &mut [u8],
        ) -> Result<(), NvStatus>,
        mut retry: impl FnMut() -> bool,
        teardown_retry: impl FnMut() -> bool,
    ) -> Result<Option<i32>, i32> {
        match self.stop_phase {
            AdaStopPhase::Stopped => return Ok(None),
            // A failed startup has no linked queue. A failed reset may have
            // replaced the suspend mailbox with Falcon data. Retain either.
            AdaStopPhase::Inactive | AdaStopPhase::Finishing => return Err(-16),
            AdaStopPhase::Running | AdaStopPhase::SuspendIssued => {}
        }
        let unload = AdaNormalUnload {
            fwsec_sb: &self.fwsec_sb.as_ref().ok_or(-5)?.1,
            booter_unload: &self.sec2[1].as_ref().ok_or(-5)?.1,
            chip_id0: self.chip_id0,
            poll_limit: self.poll_limit,
        };
        let mut memory = LinuxR620Queue {
            dma: &mut self.dma,
            buffer: self.queues.shared.as_ref().ok_or(-5)?,
        };
        let queues = self.linked.as_mut().ok_or(-5)?;
        // GSP_SUSPEND is fire-and-forget; stock keeps its send status for the return
        // value and still waits (kernel_gsp.c:6994-7011).
        let mut suspend = Ok(());
        if self.stop_phase == AdaStopPhase::Running {
            suspend = queues.submit_normal_suspend(
                io, &mut memory, frame, sequence,
                || self.stop_phase = AdaStopPhase::SuspendIssued,
                &mut retry,
            );
        }
        let waited = AdaNormalUnload::wait_for_suspend(io, |io| {
            service_pending(io, queues, &mut memory, frame)?;
            Ok(retry())
        });
        let suspend = suspend.and(waited);
        AdaNormalUnload::teardown_after_suspend(io, suspend, |io| {
            self.stop_phase = AdaStopPhase::Finishing;
            unload.finish_suspended(io, teardown_retry)
        })
        .map_err(status_errno)?;
        self.stop_phase = AdaStopPhase::Stopped;
        Ok(suspend.err().map(status_errno))
    }

    /// The firmware has completed normal stop. Keep mappings pinned until
    /// the PCI adapter confirms that the device can no longer initiate DMA.
    fn confirm_stopped_dma(&mut self, quiesce_pci: impl FnOnce() -> Result<(), i32>) -> Result<(), i32> {
        if self.stop_phase != AdaStopPhase::Stopped {
            return Err(-16);
        }
        if self.dma_exposed {
            quiesce_pci()?;
            self.dma_exposed = false;
        }
        Ok(())
    }
}

/// Reads only the targeted GPU's identity under its lifecycle lock.
#[inline(never)]
pub(crate) fn copy_r620_gpu_identity(pci: *mut c_void, gpu_id: u32, out: &mut R620GpuIdentity) {
    out.clear();
    #[cfg(not(nv_rs_edu_guest))]
    if gsp_abi() != GspAbiVersion::R620 {
        return;
    }
    let Ok(lease) = (unsafe { crate::gpu_registry::acquire_pci(pci) }) else {
        return;
    };
    if !lease.pci_identity().is_ok_and(|identity| identity.gpu_id() == gpu_id) {
        return;
    }
    let Ok(boot) = lease.boot() else { return; };
    if BootId::from_pmc_boot(boot.boot0, boot.boot42).arch_family() != Some(ArchFamily::Ada) {
        return;
    }
    let Ok(mut guard) = (unsafe { lease.lock_register_io() }) else {
        return;
    };
    let Ok(raw) = (unsafe { lease.software_allocation(&mut guard, &R620_OWNER_OPS) }) else {
        return;
    };
    let owner = unsafe { raw.cast::<R620PreparedDma>().as_ref() };
    if owner.stop_phase == AdaStopPhase::Running {
        out.copy_from(&owner.identity);
        out.boot42 = Some(boot.boot42);
        // the module's fallback for the usermode (doorbell) window (`GpuFacts::usermode_base`)
        #[cfg(not(nv_rs_edu_guest))]
        {
            out.usermode_legacy = unsafe { nv_rs_r620_usermode_legacy() };
        }
    }
}

/// The PCIe link registers of `gpu_id` and of its root port (`nv_rs_pci_link_regs`: GPU LNKCAP, GPU
/// LNKCTL | LNKSTA << 16, root LNKCAP, root LNKCTL | LNKSTA << 16; 0 where unreadable), read from config space as
/// stock CPU-RM's `kbifControlGetPCIEInfo` does (kernel_bif.c:1427-1720). GPU_IS_LOST once the GPU is gone.
#[inline(never)]
pub(crate) fn r620_pcie_link_regs(gpu_id: u32) -> Result<[u32; 4], NvStatus> {
    use nv_rs_core::rmapi::status;

    let lease = unsafe { crate::gpu_registry::acquire_gpu_id(gpu_id) }.map_err(|_| status::GPU_IS_LOST)?;
    let mut regs = [0u32; 4];
    match unsafe { nv_rs_pci_link_regs(lease.pci_token(), regs.as_mut_ptr()) } {
        0 => Ok(regs),
        _ => Err(status::GPU_IS_LOST),
    }
}

/// OSTIME correlation for a physical-function Ada session that is still
/// running. Pin that GPU and hold its operation lock for the full sample set.
#[inline(never)]
pub(crate) fn r620_ada_os_time_samples(gpu_id: u32, samples: &mut [[u8; 16]]) -> Result<(), NvStatus> {
    use nv_rs_core::{gpu::timer::read_ada_pf_time_ns, rmapi::status};

    let lease = unsafe { crate::gpu_registry::acquire_gpu_id(gpu_id) }.map_err(|_| status::GPU_IS_LOST)?;
    let identity = lease.pci_identity().map_err(|_| status::GPU_IS_LOST)?;
    let boot = lease.boot().map_err(|_| status::GPU_IS_LOST)?;
    if identity.is_virtfn
        || BootId::from_pmc_boot(boot.boot0, boot.boot42).arch_family() != Some(ArchFamily::Ada)
    {
        return Err(status::NOT_SUPPORTED);
    }
    let mut guard = unsafe { lease.lock_register_io() }.map_err(|_| status::GPU_IS_LOST)?;
    let raw = unsafe { lease.software_allocation(&mut guard, &R620_OWNER_OPS) }
        .map_err(|_| status::NOT_READY)?;
    if unsafe { raw.cast::<R620PreparedDma>().as_ref() }.stop_phase != AdaStopPhase::Running {
        return Err(status::NOT_READY);
    }
    #[cfg(nv_rs_edu_guest)]
    let mut guest_registers = GuestAdaTimer;
    #[cfg(nv_rs_edu_guest)]
    let registers = &mut guest_registers;
    #[cfg(not(nv_rs_edu_guest))]
    let registers = &mut guard;
    for sample in samples {
        let cpu = LinuxClock.system_time();
        let cpu_us = u64::from(cpu.seconds) * 1_000_000 + u64::from(cpu.microseconds);
        sample[..8].copy_from_slice(&cpu_us.to_le_bytes());
        let gpu_ns = read_ada_pf_time_ns(registers)?;
        sample[8..].copy_from_slice(&gpu_ns.to_le_bytes());
    }
    Ok(())
}

#[cfg(nv_rs_edu_guest)]
struct GuestAdaTimer;

#[cfg(nv_rs_edu_guest)]
impl RegisterIo for GuestAdaTimer {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        use nv_rs_core::gpu::timer::{ADA_PF_TIME_HI, ADA_PF_TIME_LO};

        let time = LinuxClock.system_time();
        let ns = u64::from(time.seconds) * 1_000_000_000 + u64::from(time.microseconds) * 1000;
        match offset {
            ADA_PF_TIME_HI => Ok((ns >> 32) as u32),
            ADA_PF_TIME_LO => Ok(ns as u32 & !31),
            _ => Err(NvStatus::INVALID_ARGUMENT),
        }
    }

    fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

/// Retires a stopped runtime under the same per-GPU lock used to publish it.
#[inline(never)]
fn retire_stopped_r620(lease: &GpuLease, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
    let mut raw = unsafe { lease.software_allocation(guard, &R620_OWNER_OPS) }?
        .cast::<R620PreparedDma>();
    let owner = unsafe { raw.as_mut() };
    owner.confirm_stopped_dma(|| {
        let status = unsafe { nv_rs_pci_quiesce_dma(lease.pci_token()) };
        if status == 0 { Ok(()) } else { Err(status) }
    })?;
    // GSP-RM is stopped and the device no longer initiates DMA: the layer an unconfirmed stop
    // kept goes now, with the system memory GSP-RM had, before another runtime boots.
    #[cfg(not(nv_rs_edu_guest))]
    {
        let layer = mem::replace(&mut owner.stopped_layer, ptr::null_mut());
        if !layer.is_null() {
            unsafe { crate::ga10x::end_r620(layer, true) };
        }
    }
    unsafe { lease.close_software(guard, &R620_OWNER_OPS) }
}

#[cfg(not(nv_rs_edu_guest))]
const R620_FRAME_BYTES: usize = 128 * 1024;

#[cfg(not(nv_rs_edu_guest))]
struct R620Frame(NonNull<u8>);

#[cfg(not(nv_rs_edu_guest))]
impl R620Frame {
    fn allocate() -> Result<Self, i32> {
        NonNull::new(unsafe { nv_rs_clock_store_alloc(R620_FRAME_BYTES) }.cast::<u8>())
            .map(Self).ok_or(-12)
    }

    fn as_mut(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.0.as_ptr(), R620_FRAME_BYTES) }
    }
}

#[cfg(not(nv_rs_edu_guest))]
impl Drop for R620Frame {
    fn drop(&mut self) {
        let _ = unsafe { nv_rs_clock_store_free(self.0.as_ptr().cast()) };
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn r620_poll_before(start_ns: u64) -> bool {
    // Linux process-context waits are bounded independently of the Falcon
    // register-poll limit. This is a host deadline for the experimental path.
    unsafe { nv_rs_os_busy_us(10) };
    LinuxClock.monotonic_ns().saturating_sub(start_ns) < 4_000_000_000
}

#[cfg(not(nv_rs_edu_guest))]
fn r620_ada_boot_retry(
    pci: *mut c_void,
    start_ns: u64,
    pre_reset_window: &core::cell::Cell<Option<(AdaBootWait, u64)>>,
    wait: AdaBootWait,
) -> bool {
    match wait {
        AdaBootWait::Sec2ScrubberPreReset
        | AdaBootWait::GspFalconPreReset
        | AdaBootWait::GspRiscvPreReset
        | AdaBootWait::Sec2PreReset => {
            // kflcnPreResetWait_GA102 uses an independent 150 us silicon
            // timeout and continues with the reset if RESET_READY stays low.
            let now = LinuxClock.monotonic_ns();
            let start = match pre_reset_window.get() {
                Some((previous, start)) if previous == wait => start,
                _ => {
                    pre_reset_window.set(Some((wait, now)));
                    now
                }
            };
            core::hint::spin_loop();
            now.saturating_sub(start) < 150_000
        }
        AdaBootWait::FwsecDma | AdaBootWait::FwsecHalt => {
            // R620's default bare-metal Linux RM timeout is 1,800,000 us.
            // Both DMA and Falcon halt use the same elapsed startup budget.
            if LinuxClock.monotonic_ns().saturating_sub(start_ns) < 1_800_000_000 {
                core::hint::spin_loop();
                return true;
            }
            let phase = if wait == AdaBootWait::FwsecDma { 1 } else { 2 };
            unsafe { nv_rs_bringup_note(pci, NOTE_GSP_ADA_FWSEC_TIMEOUT, phase) };
            false
        }
        _ => r620_poll_before(start_ns),
    }
}

/// Opt-out Ada SM Speed-Select unlock; must run before GSP locks the feature PLM.
fn apply_ada_tensor_unlock(pci: *mut c_void, guard: &mut LockedGpuRegisters) {
    if !unsafe { nv_rs_unlock_ada_tensor() } {
        return;
    }
    use nv_rs_core::gpu::ada_tensor_unlock::{try_unlock_ada_tensor, AdaUnlockStatus};
    let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
    match try_unlock_ada_tensor(guard) {
        AdaUnlockStatus::Unlocked { ss0_after, ss1_after, .. } => unsafe {
            nv_rs_ada_tensor_unlock_log(gpu_id, 1, 0, ss0_after, ss1_after);
        },
        AdaUnlockStatus::AlreadyUnlocked => unsafe { nv_rs_ada_tensor_unlock_log(gpu_id, 2, 0, 0, 0) },
        AdaUnlockStatus::PlmLocked { plm } => unsafe { nv_rs_ada_tensor_unlock_log(gpu_id, 3, plm, 0, 0) },
        AdaUnlockStatus::UnsupportedArch { arch } => unsafe { nv_rs_ada_tensor_unlock_log(gpu_id, 4, arch, 0, 0) },
        AdaUnlockStatus::BusError => unsafe { nv_rs_ada_tensor_unlock_log(gpu_id, 5, 0, 0, 0) },
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn run_r620_ada_runtime(
    lease: &GpuLease,
    mut guard: LockedGpuRegisters,
    frame: &mut [u8],
    chip_id0: u32,
) -> Result<(), i32> {
    let pci = lease.pci_token();
    apply_ada_tensor_unlock(pci, &mut guard);
    let mut raw = unsafe { lease.software_allocation(&mut guard, &R620_OWNER_OPS) }?
        .cast::<R620PreparedDma>();
    let owner = unsafe { raw.as_mut() };
    let start_ns = LinuxClock.monotonic_ns();
    let pre_reset_window = core::cell::Cell::new(None);
    let last_stage = core::cell::Cell::new(None);
    let result = owner.start_ada(
        &mut guard, frame, chip_id0, GSP_BOOT_POLL_ITERS, 0,
        || match unsafe { nv_rs_pci_bus_master(pci, true) } {
            0 => Ok(()),
            _ => Err(NvStatus(0xffff)),
        },
        |wait| r620_ada_boot_retry(pci, start_ns, &pre_reset_window, wait),
        |stage| {
            last_stage.set(Some(stage));
            unsafe { nv_rs_bringup_note(pci, NOTE_GSP_ADA_COLD_STAGE, stage as u32) };
        },
        |kind, id| unsafe {
            nv_rs_bringup_note(pci, NOTE_GSP_UNHANDLED_KIND, kind);
            nv_rs_bringup_note(pci, NOTE_GSP_UNHANDLED_ID, id);
        },
    );
    if let Err(error) = result {
        if owner.dma_exposed {
            if last_stage.get() == Some(AdaBootStage::StatusQueue) {
                report_r620_status_queue(pci, &mut guard, owner);
            }
            // A failed launch may leave engines alive. Prevent further bus
            // mastering where possible, and keep ownership of the pages.
            let _ = unsafe { nv_rs_pci_quiesce_dma(pci) };
        } else {
            let _ = unsafe { lease.close_software(&mut guard, &R620_OWNER_OPS) };
        }
        return Err(error);
    }
    unsafe { nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 3) };
    if let Ok(info) = &result {
        r620_log_fb_regions(pci, info.nvkv);
    }
    // The GSP-client layer before any client exists: its kernel-side video memory and the
    // BAR1 window, register work this worker does with the register lock held.
    r620_client_start(pci, owner);
    drop(guard);
    // The runtime worker releases and reacquires the global RM API lock here.
    // Do not hold the per-device operation mutex while clients are admitted.
    r620_runtime_park(lease, frame, pci);

    // The layer's objects go before GSP-RM: the layer is unpublished under the RM API node's
    // lock (its users hold it), then its kernel-side objects and video memory are freed with
    // the registers held (freeing a VA space's directories reads them). Its system memory
    // (method buffers, the FECS event buffer) stays until GSP-RM's unload is confirmed.
    let layer = crate::gsp_client::r620_unpublish();
    let mut guard = unsafe { lease.lock_register_io() };
    if !layer.is_null() {
        // the VRAM scrubber's client goes first, as stock frees it before GSP-RM's unload (scrub plan S13(a)); nothing
        // is sent unless one was built (`r620_scrub_ce` >= 1)
        if let Ok(io) = guard.as_mut() {
            r620_scrub_teardown(lease, io, frame, layer);
        }
        unsafe { crate::ga10x::end_r620_objects(layer) };
    }
    r620_events_reset();
    let mut guard = match guard {
        Ok(guard) => guard,
        Err(error) => {
            // GSP-RM's state is unknown: the layer's system memory is kept
            unsafe { crate::ga10x::end_r620(layer, false) };
            return Err(error);
        }
    };
    let mut raw = match unsafe { lease.software_allocation(&mut guard, &R620_OWNER_OPS) } {
        Ok(raw) => raw.cast::<R620PreparedDma>(),
        Err(error) => {
            unsafe { crate::ga10x::end_r620(layer, false) };
            return Err(error);
        }
    };
    let stop_ns = LinuxClock.monotonic_ns();
    // The teardown's own deadline starts at its first poll (stock resets the thread
    // timeout at the top of kgspTeardown_TU102).
    let teardown_ns = core::cell::Cell::new(None);
    let stopped = unsafe { raw.as_mut() }.stop_ada(
        &mut guard, frame, 1,
        |io, queues, memory, frame| service_r620_shutdown_status(pci, io, queues, memory, frame),
        || r620_poll_before(stop_ns),
        || {
            let start = teardown_ns.get().unwrap_or_else(|| LinuxClock.monotonic_ns());
            teardown_ns.set(Some(start));
            r620_poll_before(start)
        },
    );
    if let Ok(Some(suspend_error)) = stopped {
        // GSP-RM did not acknowledge GSP_SUSPEND, but the stock teardown completed:
        // WPR2 is down and the owner can be retired. Report what the suspend did.
        unsafe { nv_rs_bringup_note(pci, NOTE_GSP_ADA_SUSPEND_FAILED, suspend_error as u32) };
    }
    let retired = stopped.and_then(|_| retire_stopped_r620(lease, &mut guard));
    if retired.is_err() {
        // Retain the owner on every incomplete stop. Disable further bus
        // mastering where possible before the Linux worker leaves.
        let _ = unsafe { nv_rs_pci_quiesce_dma(pci) };
    }
    // GSP-RM's unload confirmed (WPR2 down, the owner retired): the system memory GSP-RM was
    // given for the layer's objects can go. Otherwise the retained owner keeps the layer (a failed
    // retire leaves the owner allocated): its system memory goes when a later open retires the
    // owner with the DMA quiesce confirmed (`retire_stopped_r620`).
    if retired.is_ok() {
        unsafe { crate::ga10x::end_r620(layer, true) };
    } else if !layer.is_null() {
        unsafe { raw.as_mut() }.stopped_layer = layer;
        crate::ga10x_gsp::error(
            pci,
            b"R620 stop not confirmed: the layer's system memory is kept until the owner is retired\0",
            0,
            0,
            0,
            0,
        );
    }
    unsafe { nv_rs_bringup_note(pci, NOTE_GSP_UNLOAD, retired.as_ref().err().copied().unwrap_or(0) as u32) };
    drop(guard);
    if retired.is_ok() {
        // Release the RUSD shared-data page pin only after GSP-RM confirmed stop and register
        // lock is released (preserving `nv_rs_rmapi_node_lock` lock ordering).
        r620_usd_release();
    }
    retired
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn report_r620_status_queue(
    pci: *mut c_void,
    io: &mut LockedGpuRegisters,
    owner: &mut R620PreparedDma,
) {
    use nv_rs_core::gpu::gsp_boot::riscv_reg;
    if let Some(buffer) = owner.queues.shared.as_ref() {
        let mut queue = LinuxR620Queue { dma: &mut owner.dma, buffer };
        let mut header = [0; 32];
        if queue.read(R620BootQueues::STATUS_OFFSET, &mut header).is_ok() {
            for (index, word) in header.as_chunks::<4>().0[..5].iter().enumerate() {
                unsafe {
                    nv_rs_bringup_note(pci, NOTE_GSP_ADA_STATUS_HEADER + index as u32, u32::from_le_bytes(*word));
                }
            }
        }
    }
    if let Ok(cpu) = io.read32(riscv_reg::NV_PRISCV_RISCV_CPUCTL) {
        unsafe { nv_rs_bringup_note(pci, NOTE_GSP_ADA_STATUS_CPU, cpu) };
    }
    if let Some(args) = owner.queues.libos_args.as_ref() {
        if let Ok(mailbox) = io.read32(riscv_reg::NV_PGSP_FALCON_MAILBOX0) {
            let waiting = mailbox == args.mapping.address as u32;
            let suspended = mailbox & (1 << 31) != 0;
            let inaccessible = mailbox == u32::MAX || mailbox >> 16 == 0xbadf;
            let flags = u32::from(waiting) | (u32::from(suspended) << 1) | (u32::from(inaccessible) << 2);
            unsafe { nv_rs_bringup_note(pci, NOTE_GSP_ADA_STATUS_MAILBOX, flags) };
        }
    }
    for (index, buffer) in owner.queues.logs.iter().enumerate() {
        let Some(buffer) = buffer else { continue };
        if owner.dma.sync_for_cpu(&buffer.backing, &buffer.mapping, 0, 8).is_ok() {
            // Observe the firmware's producer cursor without reading a live
            // record or making the host a consumer of the log ring.
            if let Ok(put) = unsafe { owner.dma.read_shared_word(&buffer.backing, &buffer.mapping, 0) } {
                unsafe { nv_rs_bringup_note(pci, NOTE_GSP_ADA_LIBOS_LOG + index as u32, put) };
            }
        }
    }
}

// ---- Ada R620 client RM forwarding -------------------------------------------------------
// The local RM server emulates part of the control surface. A call it answers
// NOT_SUPPORTED is replayed on GSP-RM, after the client's root, device and
// subdevice objects are mirrored there once. The runtime worker owns the queues, so
// process context hands each request over through `nv_rs_runtime_request_rm`.

#[cfg(not(nv_rs_edu_guest))]
const RM_STATUS_NOT_SUPPORTED: u32 = 0x56;
const RM_STATUS_INVALID_STATE: u32 = 0x40;
#[cfg(not(nv_rs_edu_guest))]
const RM_STATUS_NO_MEMORY: u32 = 0x51;
/// Roots, devices, subdevices, VA spaces and every forwarded allocation (video memory included). When full, the
/// oldest client's records are dropped, so its frees no longer reach GSP-RM: 256 entries overflowed with about 15
/// video allocations per CUDA context; 2048 hold over 100 contexts.
#[cfg(not(nv_rs_edu_guest))]
const RM_MIRROR_MAX: usize = 2048;
#[cfg(not(nv_rs_edu_guest))]
const RM_MIRROR_PARAMS: usize = 192;
#[cfg(not(nv_rs_edu_guest))]
const RM_SCRATCH_BYTES: usize = 128 * 1024;
#[cfg(not(nv_rs_edu_guest))]
const RM_ROOT_CLASS: u32 = 0x41;
/// `sizeof(NV0000_ALLOC_PARAMETERS)` in 620 (hClient 0, processID 4, processName[100] 8, pOsPidInfo 112):
/// `NV_RM_RPC_ALLOC_SHARE_DEVICE_FWCLIENT` sends the whole struct (rpc.h:50-112).
const RM_ROOT_PARAMS: usize = 120;
#[cfg(not(nv_rs_edu_guest))]
const RM_REQ_CONTROL: u32 = 1;
#[cfg(not(nv_rs_edu_guest))]
const RM_REQ_ALLOC: u32 = 2;
#[cfg(not(nv_rs_edu_guest))]
const RM_REQ_FREE: u32 = 3;
#[cfg(not(nv_rs_edu_guest))]
const RM_REQ_SET_PAGE_DIRECTORY: u32 = 4;
/// A raw GSP-RM RPC of the GSP-client layer (`RmForward::client_rpc`): no mirroring, no rewriting.
#[cfg(not(nv_rs_edu_guest))]
const RM_REQ_RPC: u32 = 5;
/// A register primitive of the GSP-client layer's memory side (`RmForward::client_mem`).
#[cfg(not(nv_rs_edu_guest))]
const RM_REQ_MEM: u32 = 6;
/// Only mirror the client's recorded objects into GSP-RM (`r620_mirror_client`): the GSP-client layer creates objects
/// below them with raw RPCs.
#[cfg(not(nv_rs_edu_guest))]
const RM_REQ_MIRROR: u32 = 7;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_RM_FWD_CONTROL: u32 = 0x4753_0030;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_RM_FWD_ALLOC: u32 = 0x4753_0031;

#[cfg(not(nv_rs_edu_guest))]
struct RmMirrorEntry {
    used: bool,
    mirrored: bool,
    order: u32,
    /// The process that created the object (a client's `processID` for GSP-RM).
    pid: u32,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    len: usize,
    params: [u8; RM_MIRROR_PARAMS],
}

#[cfg(not(nv_rs_edu_guest))]
struct RmRequest {
    kind: u32,
    client: u32,
    parent: u32,
    object: u32,
    class_or_cmd: u32,
    /// The requester's parameter block (`params_len` bytes). It never reaches the worker: [`rm_request`] stages it in
    /// [`RM_REQUEST_PARAMS`] and the copy in `RmForward::request` holds a null pointer.
    params: *mut u8,
    params_len: usize,
    status: u32,
}

/// One `RM_REQ_RPC`: the payload is `buffer[..tx_len]`; the worker writes the reply payload there (at most `capacity`
/// bytes), its length, the RPC result, and 0 or the transport's errno.
#[cfg(not(nv_rs_edu_guest))]
struct ClientRpc {
    function: u32,
    buffer: *mut u8,
    capacity: usize,
    tx_len: usize,
    reply_len: usize,
    result: u32,
    errno: i32,
}

/// One `RM_REQ_MEM`: the primitive, then what it read and 0 or its errno.
#[cfg(not(nv_rs_edu_guest))]
struct ClientMem {
    op: crate::ga10x_mem::MemOp,
    value: u64,
    errno: i32,
}

#[cfg(not(nv_rs_edu_guest))]
struct RmForward {
    pci: *mut c_void,
    next_order: u32,
    sequence: u32,
    request: RmRequest,
    entries: [RmMirrorEntry; RM_MIRROR_MAX],
    /// One past the highest entry in use: every entry from here on is unused, so the scans of the records
    /// ([`RmForward::live`]) stop here. Only [`RmForward::record`] (the one place that sets `used`) raises it, and it and
    /// [`RmForward::forget`] (the only places that clear `used`) trim it; both run under the RM API node's lock. The
    /// worker only reads it, while a requester holding that lock waits.
    live_hw: usize,
    scratch: [u8; RM_SCRATCH_BYTES],
    mirror_params: [u8; RM_MIRROR_PARAMS],
    usd_token: u64,
    usd_dma: u64,
    usd_sent: bool,
    usd_params: [u8; 64],
    usd_fb: [u8; 1032],
    /// The V2 parameter structure of a list control CPU-RM sends on a client's behalf (`r620_gsp_list_control`).
    ctl_scratch: [u8; CTL_SCRATCH_BYTES],
    /// `R620StaticInfo::fb_heap` of the running GSP-RM session.
    static_fb_heap: Option<(u64, u64)>,
    gr_valid: bool,
    gr_params: [u8; GR_STATIC_INFO_PARAMS],
    /// The GSP-client facts of the running session's static info (`R620StaticInfo::client_info`) and its FB length.
    client_info: R620ClientInfo,
    fb_length: u64,
    /// The heap clients allocate from once the GSP-client layer split its own memory off (`gsp_client.rs`).
    client_heap: Option<(u64, u64)>,
    client_rpc: ClientRpc,
    client_mem: ClientMem,
    /// `COPY_SERVER_RESERVED_PDES` parameters, built on the worker.
    vas_params: [u8; COPY_SERVER_RESERVED_PDES_PARAMS],
    /// A request timed out: the worker may still be serving it, with this state. No request is issued until the next
    /// runtime publishes itself (`rm_forward_publish`).
    wedged: bool,
    /// The worker sent this request's own RPC but got no reply (`rm_rpc_reached`'s `Err((_, true))`): GSP-RM may have
    /// acted on it. Cleared before each hand-over; only `rm_send_control` and the SET_PAGE_DIRECTORY RPC set it.
    unanswered: bool,
}

#[cfg(not(nv_rs_edu_guest))]
static mut RM_FORWARD: RmForward = RmForward {
    pci: ptr::null_mut(),
    next_order: 1,
    sequence: 0x1000,
    request: RmRequest {
        kind: 0,
        client: 0,
        parent: 0,
        object: 0,
        class_or_cmd: 0,
        params: ptr::null_mut(),
        params_len: 0,
        status: 0,
    },
    entries: [const {
        RmMirrorEntry {
            used: false,
            mirrored: false,
            order: 0,
            pid: 0,
            client: 0,
            parent: 0,
            object: 0,
            class: 0,
            len: 0,
            params: [0; RM_MIRROR_PARAMS],
        }
    }; RM_MIRROR_MAX],
    live_hw: 0,
    scratch: [0; RM_SCRATCH_BYTES],
    mirror_params: [0; RM_MIRROR_PARAMS],
    usd_token: 0,
    usd_dma: 0,
    usd_sent: false,
    usd_params: [0; 64],
    usd_fb: [0; 1032],
    ctl_scratch: [0; CTL_SCRATCH_BYTES],
    static_fb_heap: None,
    gr_valid: false,
    gr_params: [0; GR_STATIC_INFO_PARAMS],
    client_info: R620ClientInfo::EMPTY,
    fb_length: 0,
    client_heap: None,
    client_rpc: ClientRpc {
        function: 0,
        buffer: ptr::null_mut(),
        capacity: 0,
        tx_len: 0,
        reply_len: 0,
        result: 0,
        errno: 0,
    },
    client_mem: ClientMem {
        op: crate::ga10x_mem::MemOp::TlbInvalidate(0, nv_rs_core::gpu::gsp_client::PteUpdate::Upgrade),
        value: 0,
        errno: 0,
    },
    vas_params: [0; COPY_SERVER_RESERVED_PDES_PARAMS],
    wedged: false,
    unanswered: false,
};

#[cfg(not(nv_rs_edu_guest))]
fn rm_forward() -> &'static mut RmForward {
    unsafe { &mut *ptr::addr_of_mut!(RM_FORWARD) }
}

/// The parameters of the request in flight: the only parameter memory the worker reads or writes. [`rm_request`]
/// copies the requester's block in before the hand-over and the results back once the worker answered. The
/// requester's block is an ioctl buffer (`r620_post_execute`; rmapi_node.c frees it right after the ioctl) or a stack
/// frame (`rm_device_control`), both gone once a requester stopped waiting; a worker still serving that request writes
/// here instead. The session then counts as wedged (`rm_request_with`), so no later request uses this buffer before
/// the next runtime, which only the worker itself publishes once it is done.
#[cfg(not(nv_rs_edu_guest))]
static mut RM_REQUEST_PARAMS: [u8; RM_SCRATCH_BYTES] = [0; RM_SCRATCH_BYTES];

/// The first `len` bytes of [`RM_REQUEST_PARAMS`] (at most all of them). Used only by the holder of the request slot
/// before and after its hand-over, and by the worker while it serves the request.
#[cfg(not(nv_rs_edu_guest))]
fn rm_staged_params(len: usize) -> &'static mut [u8] {
    let len = len.min(RM_SCRATCH_BYTES);
    unsafe { core::slice::from_raw_parts_mut(ptr::addr_of_mut!(RM_REQUEST_PARAMS).cast::<u8>(), len) }
}

#[cfg(not(nv_rs_edu_guest))]
fn rm_mirror_class(class: u32) -> Option<u32> {
    match class {
        0x0 | 0x1 | RM_ROOT_CLASS => Some(RM_ROOT_CLASS),
        0x80 | 0x2080 | 0x90f1 => Some(class),
        _ => None,
    }
}

#[cfg(not(nv_rs_edu_guest))]
impl RmForward {
    /// The entries that can be in use ([`Self::live_hw`]): what every scan of the records goes over. Entries are still
    /// visited in index order, so every first match (and `min_by_key`'s pick) is the one a scan of all entries finds.
    fn live(&self) -> &[RmMirrorEntry] {
        &self.entries[..self.live_hw.min(RM_MIRROR_MAX)]
    }

    /// Lowers [`Self::live_hw`] past the unused entries at its end, after entries were dropped.
    fn trim(&mut self) {
        let mut hw = self.live_hw.min(RM_MIRROR_MAX);
        while hw > 0 && !self.entries[hw - 1].used {
            hw -= 1;
        }
        self.live_hw = hw;
    }

    fn record(
        &mut self,
        client: u32,
        parent: u32,
        object: u32,
        class: u32,
        params: &[u8],
        mirrored: bool,
    ) {
        // The lowest unused entry, the one a search of all entries finds: a hole below `live_hw`, else the entry at
        // `live_hw` (which moves up); only with every entry in use does the eviction below run, unchanged.
        let hw = self.live_hw.min(RM_MIRROR_MAX);
        let slot = match self.entries[..hw].iter().position(|e| !e.used) {
            Some(slot) => slot,
            None if hw < RM_MIRROR_MAX => {
                self.live_hw = hw + 1;
                hw
            }
            None => {
                // Evict the oldest client; its objects are gone locally anyway.
                let oldest = self.entries.iter().min_by_key(|e| e.order).map(|e| e.client).unwrap_or(0);
                for entry in self.entries.iter_mut().filter(|e| e.client == oldest) {
                    entry.used = false;
                }
                match self.entries.iter().position(|e| !e.used) {
                    Some(slot) => slot,
                    None => return,
                }
            }
        };
        let order = self.next_order;
        self.next_order = order.wrapping_add(1);
        let entry = &mut self.entries[slot];
        entry.used = true;
        entry.mirrored = mirrored;
        entry.order = order;
        entry.pid = unsafe { nv_rs_os_tgid() };
        entry.client = client;
        entry.parent = parent;
        entry.object = object;
        entry.class = class;
        entry.len = params.len().min(RM_MIRROR_PARAMS);
        copy_bytes_novec(&mut entry.params[..entry.len], params);
        // after an eviction the evicted client's entries may end the table; otherwise the last entry is in use and
        // this stops at once
        self.trim();
    }

    /// What [`Self::forget`] would drop (`client`'s `object`, or every record of the client when `object == client`):
    /// `(any record, any of them one GSP-RM has)`; nothing changes.
    fn mirror_state(&self, client: u32, object: u32) -> (bool, bool) {
        let mut any = false;
        for e in self.live() {
            if e.used && e.client == client && (e.object == object || object == client) {
                if e.mirrored {
                    return (true, true);
                }
                any = true;
            }
        }
        (any, false)
    }

    /// Returns the object handle to free on GSP, if the freed local object was mirrored.
    fn forget(&mut self, client: u32, object: u32) -> bool {
        let hw = self.live_hw.min(RM_MIRROR_MAX);
        let mut mirrored = false;
        for entry in self.entries[..hw].iter_mut().filter(|e| e.used && e.client == client) {
            if entry.object == object || object == client {
                mirrored |= entry.mirrored && (entry.object == object || object == client);
                entry.used = false;
            }
        }
        self.trim();
        mirrored
    }
}

/// Registers the runtime worker's PCI token for process-context forwarding.
#[cfg(not(nv_rs_edu_guest))]
fn rm_forward_publish(pci: *mut c_void) {
    let state = rm_forward();
    state.pci = pci;
    // A new runtime boots GSP-RM again; it knows nothing of the shared-data page yet.
    state.usd_sent = false;
    // Static GR info belongs to the GSP-RM session that reported it.
    state.gr_valid = false;
    state.wedged = false;
}

/// One runtime request at a time: `RmForward::request` and the GSP-client layer's request state are shared by every
/// requester. Requesters normally hold the RM API node's lock and never wait here; the UVM node's mmap and VMA-close
/// paths do not hold it and can reach the TLB invalidate (managed ranges).
#[cfg(not(nv_rs_edu_guest))]
static RM_REQUEST_SLOT: AtomicBool = AtomicBool::new(false);

#[cfg(not(nv_rs_edu_guest))]
struct RmRequestSlot;

#[cfg(not(nv_rs_edu_guest))]
impl RmRequestSlot {
    /// Sleeps until the slot is free, for longer than a request can take (15 s); `None` after that.
    fn acquire() -> Option<Self> {
        let start = LinuxClock.monotonic_ns();
        while RM_REQUEST_SLOT
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            if LinuxClock.monotonic_ns().saturating_sub(start) > 20_000_000_000 {
                return None;
            }
            unsafe { nv_rs_os_sleep_us(50) };
        }
        Some(Self)
    }
}

#[cfg(not(nv_rs_edu_guest))]
impl Drop for RmRequestSlot {
    fn drop(&mut self) {
        RM_REQUEST_SLOT.store(false, Ordering::Release);
    }
}

/// Hands `request` to the runtime worker and waits for it (`nv_rs_runtime_request_rm`), holding the request slot:
/// `setup` writes request state beside `RmForward::request` first, `finish` reads the results before the slot goes,
/// and only when the worker answered. `Ok((request status, finish's value))`, or the errno of the hand-over. The
/// worker only ever uses memory that outlives the requester: `RmForward` and [`RM_REQUEST_PARAMS`] (the copy of the
/// request it gets has no parameter pointer), and the GSP-client layer's heap scratch (`RM_REQ_RPC`). After a
/// timeout it may still be serving that request with this state, so the session counts as wedged: later requests fail
/// with -EIO instead of overwriting it. Never call it on the worker.
#[cfg(not(nv_rs_edu_guest))]
fn rm_request_with<T>(
    state: &mut RmForward,
    request: RmRequest,
    setup: impl FnOnce(&mut RmForward),
    finish: impl FnOnce(&RmForward) -> T,
) -> Result<(u32, T), i32> {
    let _slot = RmRequestSlot::acquire().ok_or(-16)?;
    if state.wedged {
        return Err(-5);
    }
    setup(state);
    state.unanswered = false;
    state.request = RmRequest {
        params: ptr::null_mut(),
        ..request
    };
    let rc = unsafe { nv_rs_runtime_request_rm(state.pci) };
    if rc == -110 {
        state.wedged = true;
        unsafe { nv_rs_bringup_note(state.pci, NOTE_GSP_RUNTIME_WEDGED, rc as u32) };
    }
    if rc != 0 {
        return Err(rc);
    }
    Ok((state.request.status, finish(state)))
}

/// [`rm_request_with`] for a plain request: its status. The requester's parameter block (`request.params`,
/// `params_len` bytes) travels through [`RM_REQUEST_PARAMS`]: copied in before the hand-over, copied back only once
/// the worker answered (a requester that stopped waiting gets nothing back, and its block is never written). -EINVAL
/// for a block larger than that buffer: `rm_send_control` and `rm_send_alloc` refuse those anyway (their header does
/// not fit the scratch either).
#[cfg(not(nv_rs_edu_guest))]
fn rm_request(state: &mut RmForward, request: RmRequest) -> Result<u32, i32> {
    rm_request_reply(state, request).map(|(status, _)| status)
}

/// [`rm_request`], with whether the worker sent the request's RPC and got no reply ([`RmForward::unanswered`],
/// read before the request slot goes): its status is then the transport's, not GSP-RM's.
#[cfg(not(nv_rs_edu_guest))]
fn rm_request_reply(state: &mut RmForward, request: RmRequest) -> Result<(u32, bool), i32> {
    let (params, len) = (request.params, request.params_len);
    if len > RM_SCRATCH_BYTES || (params.is_null() && len != 0) {
        return Err(-22);
    }
    rm_request_with(
        state,
        request,
        |_| {
            if len != 0 {
                let theirs = unsafe { core::slice::from_raw_parts(params, len) };
                copy_bytes_novec(rm_staged_params(len), theirs);
            }
        },
        |state| {
            if len != 0 {
                let theirs = unsafe { core::slice::from_raw_parts_mut(params, len) };
                copy_bytes_novec(theirs, rm_staged_params(len));
            }
            state.unanswered
        },
    )
}

/// The shared-data page allocation (0 before the first RM_USER_SHARED_DATA object).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_usd_token() -> u64 {
    rm_forward().usd_token
}

/// Whether the running GSP-RM session polls every shared-data field into the page (`rm_usd_start` succeeded).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_usd_polling(_gpu: u32) -> bool {
    let state = rm_forward();
    !state.pci.is_null() && state.usd_sent
}

#[cfg(nv_rs_edu_guest)]
pub(crate) fn r620_usd_polling(_gpu: u32) -> bool {
    false
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_usd_register(token: u64, dma: u64) {
    let state = rm_forward();
    state.usd_token = token;
    state.usd_dma = dma;
    state.usd_sent = false;
}

/// Releases the extra page pin `KernelOs::shared_pages` took for GSP-RM's `RM_USER_SHARED_DATA`
/// page once GSP-RM is confirmed stopped (WPR2 down and DMA quiesced). Takes the RM API node's
/// lock so it serializes cleanly with `shared_pages()` and MUST be called without the GPU
/// register lock held.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_usd_release() {
    unsafe extern "C" {
        fn nv_rs_rmapi_node_lock();
        fn nv_rs_rmapi_node_unlock();
        fn nv_rs_rmapi_os_free_pages(token: u64);
    }
    unsafe { nv_rs_rmapi_node_lock() };
    let state = rm_forward();
    let token = state.usd_token;
    state.usd_token = 0;
    state.usd_dma = 0;
    state.usd_sent = false;
    unsafe { nv_rs_rmapi_node_unlock() };
    if token != 0 {
        unsafe { nv_rs_rmapi_os_free_pages(token) };
    }
}

/// One forwarded control on `object`; `params` points into `RmForward`. The RM status, or
/// `RM_STATUS_INVALID_STATE` when the request did not reach the worker.
#[cfg(not(nv_rs_edu_guest))]
fn rm_usd_control(state: &mut RmForward, ids: (u32, u32), cmd: u32, params: *mut u8, len: usize) -> u32 {
    let request = RmRequest {
        kind: RM_REQ_CONTROL,
        client: ids.0,
        parent: 0,
        object: ids.1,
        class_or_cmd: cmd,
        params,
        params_len: len,
        status: 0,
    };
    rm_request(state, request).unwrap_or(RM_STATUS_INVALID_STATE)
}

/// `NV2080_CTRL_INTERNAL_STATIC_GR_GET_INFO_PARAMS` (620.73.04 ctrl2080internal.h):
/// `engineInfo[NV2080_CTRL_INTERNAL_GR_MAX_ENGINES = 8]`, each `infoList[NV0080_CTRL_GR_INFO_MAX_SIZE
/// = 0x3f]` of `{ NvU32 index; NvU32 data; }`.
#[cfg(not(nv_rs_edu_guest))]
const GR_STATIC_INFO_PARAMS: usize = 8 * nv_rs_core::rmapi::gpu::GR_INFO_MAX_SIZE * 8;
/// `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_INFO` (flags INTERNAL | ROUTE_TO_PHYSICAL).
#[cfg(not(nv_rs_edu_guest))]
const CMD_INTERNAL_STATIC_KGR_GET_INFO: u32 = 0x2080_0a2a;

/// `kgraphicsLoadStaticInfo` (kernel_graphics.c, 620.73.04): CPU-RM asks GSP-RM once for the
/// GR info list of each engine and answers `NV2080_CTRL_CMD_GR_GET_INFO` from it. This driver
/// has one GR engine per GPU (no MIG), so engine 0's list is the GPU's list. The list stays in
/// `RmForward::gr_params` until the next GSP-RM session (`rm_forward_publish`).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_ada_gr_info(_gpu: u32, client: u32, subdevice: u32, index: u32, value: &mut u32) -> NvStatus {
    let state = rm_forward();
    if (index as usize) >= nv_rs_core::rmapi::gpu::GR_INFO_MAX_SIZE {
        return NvStatus::INVALID_ARGUMENT;
    }
    if !state.gr_valid {
        if state.pci.is_null() {
            return nv_rs_core::rmapi::status::NOT_READY;
        }
        zero_bytes_novec(&mut state.gr_params);
        let buffer = state.gr_params.as_mut_ptr();
        let status = rm_usd_control(state, (client, subdevice), CMD_INTERNAL_STATIC_KGR_GET_INFO, buffer, GR_STATIC_INFO_PARAMS);
        if status != 0 {
            return NvStatus(status);
        }
        state.gr_valid = true;
    }
    *value = rd_u32_le(&state.gr_params, index as usize * 8 + 4);
    nv_rs_core::rmapi::status::OK
}

#[cfg(nv_rs_edu_guest)]
pub(crate) fn r620_ada_gr_info(_gpu: u32, _client: u32, _subdevice: u32, _index: u32, _value: &mut u32) -> NvStatus {
    nv_rs_core::rmapi::status::NOT_SUPPORTED
}

/// The largest list control `r620_gsp_list_control` builds: `NV2080_CTRL_BUS_GET_INFO_V2_PARAMS` is 420 bytes,
/// `NV2080_CTRL_BIOS_GET_INFO_V2_PARAMS` 124 (620.73.04 ctrl2080bus.h, ctrl2080bios.h).
#[cfg(not(nv_rs_edu_guest))]
const CTL_SCRATCH_BYTES: usize = 512;

/// A V2 list control on GSP-RM for a client (`OsMemory::ada_gsp_list_control`), as stock CPU-RM sends the V2 form
/// of a deprecated v1 control (`CONVERT_TO_V2_EX`, rmapi_deprecated_control.c:346-406) or one bus-info index
/// (`kbusSendBusInfo`, kern_bus.c:1067-1103): `{ count; { index, data }[] }` of `struct_len` bytes, built in
/// `RmForward::ctl_scratch` from `list` (count = `list.len() / 8`, the rest zero) and sent on `(client, object)`,
/// which the worker mirrors first. On NV_OK the list part is copied back. Stock sends these on its internal client;
/// nvdriver uses the caller's, as for the static GR info.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_gsp_list_control(
    _gpu: u32,
    client: u32,
    object: u32,
    cmd: u32,
    struct_len: usize,
    list: &mut [u8],
) -> NvStatus {
    let state = rm_forward();
    if state.pci.is_null() {
        return nv_rs_core::rmapi::status::NOT_READY;
    }
    let end = 4 + list.len();
    if struct_len > CTL_SCRATCH_BYTES || end > struct_len || list.len() % 8 != 0 {
        return NvStatus::INVALID_ARGUMENT;
    }
    zero_bytes_novec(&mut state.ctl_scratch[..struct_len]);
    wr_u32_le(&mut state.ctl_scratch, 0, (list.len() / 8) as u32);
    copy_bytes_novec(&mut state.ctl_scratch[4..end], list);
    let buffer = state.ctl_scratch.as_mut_ptr();
    let status = rm_usd_control(state, (client, object), cmd, buffer, struct_len);
    if status != 0 {
        return NvStatus(status);
    }
    copy_bytes_novec(list, &state.ctl_scratch[4..end]);
    nv_rs_core::rmapi::status::OK
}

#[cfg(nv_rs_edu_guest)]
pub(crate) fn r620_gsp_list_control(
    _gpu: u32,
    _client: u32,
    _object: u32,
    _cmd: u32,
    _struct_len: usize,
    _list: &mut [u8],
) -> NvStatus {
    nv_rs_core::rmapi::status::NOT_SUPPORTED
}

const RUSD_SEQ_VALID: u64 = 0xff00_0000_0000_0002;
/// `NV_REG_STR_RM_RUSD_POLLING_INTERVAL_DEFAULT` (nvrm_registry.h:3356).
#[cfg(not(nv_rs_edu_guest))]
const RUSD_POLLING_INTERVAL_MS: u32 = 250;
const FB_INFO_BAR1_SIZE: u32 = 0x05;
const FB_INFO_HEAP_SIZE: u32 = 0x09;
const FB_INFO_HEAP_FREE: u32 = 0x16;
const FB_INFO_BAR1_AVAIL: u32 = 0x1d;
const FB_REGION_PARAMS: usize = 904;
const FB_REGION_STRIDE: usize = 56;

/// The non-polled RUSD fields that CPU-RM owns (`_memmgrInitRUSDHeapSize`, the BAR1 size).
/// The BAR1 numbers come from GSP-RM; the heap is the CPU-side heap (see `rm_fb_heap_override`).
#[cfg(not(nv_rs_edu_guest))]
fn rm_usd_publish_memory(state: &mut RmForward, ids: (u32, u32)) {
    const INDICES: [u32; 4] = [FB_INFO_HEAP_SIZE, FB_INFO_HEAP_FREE, FB_INFO_BAR1_SIZE, FB_INFO_BAR1_AVAIL];
    // The heap numbers need the usable FB region; it is learnt from GSP-RM on first use.
    if unsafe { crate::rmapi_node::r620_video_heap(ids.0, ids.1) }.is_none() {
        let _ = rm_install_fb_region(state, ids.0);
    }
    zero_bytes_novec(&mut state.usd_fb);
    wr_u32_le(&mut state.usd_fb, 0, INDICES.len() as u32);
    for (slot, index) in INDICES.iter().enumerate() {
        wr_u32_le(&mut state.usd_fb, 4 + slot * 8, *index);
    }
    let buffer = state.usd_fb.as_mut_ptr();
    if rm_usd_control(state, ids, 0x2080_1303, buffer, 1028) != 0 {
        return;
    }
    rm_fb_heap_override(&mut state.usd_fb, unsafe { crate::rmapi_node::r620_video_heap(ids.0, ids.1) });
    let value = |slot: usize| u64::from(rd_u32_le(&state.usd_fb, 8 + slot * 8));
    let (heap, free, bar1, bar1_free) = (value(0) << 10, value(1) << 10, value(2), value(3));
    let record = &mut state.usd_params;
    zero_bytes_novec(&mut record[..40]);
    wr_u32_le(record, 8, bar1 as u32);
    wr_u32_le(record, 12, bar1_free as u32);
    record[24..32].copy_from_slice(&heap.to_le_bytes());
    record[32..40].copy_from_slice(&free.to_le_bytes());
    record[0..8].copy_from_slice(&RUSD_SEQ_VALID.to_le_bytes());
    record[16..24].copy_from_slice(&RUSD_SEQ_VALID.to_le_bytes());
    let (token, bytes) = (state.usd_token, state.usd_params.as_ptr());
    unsafe {
        nv_rs_rmapi_os_kernel_write(token, 0, bytes, 40);
        // shadowErrCont and grInfo carry no data worth more than a valid stamp.
        let stamp = RUSD_SEQ_VALID.to_le_bytes();
        nv_rs_rmapi_os_kernel_write(token, 40, stamp.as_ptr(), 8);
        nv_rs_rmapi_os_kernel_write(token, 56, stamp.as_ptr(), 8);
    }
}

/// `_gpushareddataInitGsp` and the first data-poll request: GSP-RM learns the page and
/// starts filling it for every field, every `NV_REG_STR_RM_RUSD_POLLING_INTERVAL_DEFAULT` (250 ms,
/// nvrm_registry.h:3356) as `_gpushareddataInitPollingFrequency` sets it for a non-Tesla board
/// (gpu_user_shared_data.c:365-398). With every field polled from here on, REQUEST_DATA_POLL is answered OK
/// without an RPC, as stock does under FORCE_ENABLE (gpu_user_shared_data.c:761-764; `rmapi::gpu`).
#[cfg(not(nv_rs_edu_guest))]
fn rm_usd_start(state: &mut RmForward, client: u32, subdevice: u32) {
    let ids = (client, subdevice);
    zero_bytes_novec(&mut state.usd_params);
    state.usd_params[0] = 1;
    let dma = state.usd_dma;
    state.usd_params[8..16].copy_from_slice(&dma.to_le_bytes());
    let buffer = state.usd_params.as_mut_ptr();
    if rm_usd_control(state, ids, 0x2080_0afe, buffer, 16) != 0 {
        return;
    }
    state.usd_params[..8].copy_from_slice(&u64::MAX.to_le_bytes());
    state.usd_params[8..12].copy_from_slice(&RUSD_POLLING_INTERVAL_MS.to_le_bytes());
    state.usd_params[12..16].copy_from_slice(&[0; 4]);
    if rm_usd_control(state, ids, 0x2080_0aff, buffer, 16) != 0 {
        return;
    }
    state.usd_sent = true;
    rm_usd_publish_memory(state, ids);
}

/// Copies GSP-RM's usable FB region into the CPU-side PMA for user `0x40` allocations.
#[cfg(not(nv_rs_edu_guest))]
fn rm_install_fb_region(state: &mut RmForward, client: u32) -> bool {
    let Some(subdevice) = state
        .live()
        .iter()
        .find(|entry| entry.used && entry.mirrored && entry.client == client && entry.class == 0x2080)
        .map(|entry| entry.object)
    else {
        return false;
    };
    // The heap is the static-info region table's (`R620StaticInfo::fb_heap`, what
    // `memmgrInitFbRegionsHal` uses), less the top the GSP-client layer keeps for its own
    // objects (`client_heap`). The runtime answer is only a fallback for a session
    // without one: GSP-RM reports just its own internal heap there (0x2a0000..0x1fcffff,
    // ~29 MiB, on an RTX 4090).
    if let Some((base, last)) = state.client_heap.or(state.static_fb_heap) {
        return unsafe { crate::rmapi_node::register_r620_video_region(client, subdevice, base, last) };
    }
    if unsafe { crate::rmapi_node::r620_video_heap(client, subdevice) }.is_some() {
        return true;
    }
    zero_bytes_novec(&mut state.usd_fb[..FB_REGION_PARAMS]);
    let buffer = state.usd_fb.as_mut_ptr();
    if rm_usd_control(state, (client, subdevice), 0x2080_1320, buffer, FB_REGION_PARAMS) != 0 {
        return false;
    }
    let Some((base, last)) = parse_r620_fb_region(&state.usd_fb) else {
        return false;
    };
    unsafe { crate::rmapi_node::register_r620_video_region(client, subdevice, base, last) }
}

/// The class the forwarder recorded `client`'s `object` with (root, device, subdevice, VA space), if it did: the
/// objects GSP-RM knows of or gets mirrored before a request.
#[cfg(not(nv_rs_edu_guest))]
fn r620_target_class(state: &RmForward, client: u32, object: u32) -> Option<u32> {
    state
        .live()
        .iter()
        .find(|entry| entry.used && entry.client == client && entry.object == object)
        .map(|entry| entry.class)
}

#[cfg(not(nv_rs_edu_guest))]
fn parse_r620_fb_region(params: &[u8]) -> Option<(u64, u64)> {
    if params.len() < FB_REGION_PARAMS {
        return None;
    }
    let count = (rd_u32_le(params, 0) as usize).min(16);
    let mut selected = None;
    for index in 0..count {
        let offset = 8 + index * FB_REGION_STRIDE;
        let base = rd_u64_le(params, offset);
        let last = rd_u64_le(params, offset + 8);
        let reserved = rd_u64_le(params, offset + 16);
        if base <= last && reserved == 0 {
            if selected.is_none_or(|(old_base, old_last)| {
                last - base > old_last - old_base
            }) {
                selected = Some((base, last));
            }
        }
    }
    selected
}

/// `client`'s recorded objects (root, devices, subdevices, VA spaces) mirrored into GSP-RM now, as before the
/// forwarder's first request for the client (`RM_REQ_MIRROR`): the GSP-client layer then creates objects below them
/// with its own RPCs. The RM status (`RM_STATUS_INVALID_STATE` without a running session). Never on the worker.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_mirror_client(client: u32) -> u32 {
    let state = rm_forward();
    if state.pci.is_null() {
        return RM_STATUS_INVALID_STATE;
    }
    // Every record of `client` is mirrored already: the worker's `rm_mirror_client` would find nothing to send (it
    // mirrors exactly the `used && !mirrored` records of the client) and answer 0, so the hand-over is skipped. The
    // records change only under the RM API node's lock, which the caller holds (`record`, `forget`), or on the worker
    // while a holder of it waits (`mirrored`), so this scan sees what the worker would. A wedged session still takes
    // the hand-over, which fails as before, and nothing here reads records a timed-out worker may still be changing.
    if !state.wedged && !state.live().iter().any(|e| e.used && !e.mirrored && e.client == client) {
        return 0;
    }
    let request = RmRequest {
        kind: RM_REQ_MIRROR,
        client,
        parent: 0,
        object: 0,
        class_or_cmd: 0,
        params: ptr::null_mut(),
        params_len: 0,
        status: 0,
    };
    rm_request(state, request).unwrap_or(RM_STATUS_INVALID_STATE)
}

/// The forwarder forgets `client`'s `object` (the whole client when `object == client`), whose GSP-RM free the
/// GSP-client layer sends itself; whether GSP-RM had it (the forwarder had mirrored it). Under the RM API node's lock.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_forget(client: u32, object: u32) -> bool {
    rm_forward().forget(client, object)
}

/// Whether the forwarder created `client`'s `object` (the client's root when `object == client`) in GSP-RM; nothing
/// changes. Under the RM API node's lock.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_mirrored(client: u32, object: u32) -> bool {
    rm_forward()
        .live()
        .iter()
        .any(|e| e.used && e.mirrored && e.client == client && e.object == object)
}

/// Called with the RM ioctl lock held after the local server answered `escape`.
/// Replays NOT_SUPPORTED controls and allocations on GSP-RM and tracks mirror-able objects.
#[cfg(not(nv_rs_edu_guest))]
pub fn r620_post_execute(escape: u32, top: &mut [u8], params: &mut [u8]) {
    let state = rm_forward();
    // Objects created before the runtime publishes its PCI token are still recorded for mirroring.
    let live = !state.pci.is_null();
    match escape {
        0x2b if top.len() >= 0x20 => {
            let (client, parent, object, class) =
                (rd_u32_le(top, 0), rd_u32_le(top, 4), rd_u32_le(top, 8), rd_u32_le(top, 12));
            let status_off = if top.len() >= 0x30 { 40 } else { 28 };
            let status = rd_u32_le(top, status_off);
            if status == 0 {
                if class == 0xde && live && !state.usd_sent && state.usd_dma != 0 {
                    rm_usd_start(state, client, parent);
                }
                if let Some(class) = rm_mirror_class(class) {
                    let (client, parent, object) = if class == RM_ROOT_CLASS {
                        let root = if object != 0 { object } else { client };
                        (root, root, root)
                    } else {
                        (client, parent, object)
                    };
                    state.record(client, parent, object, class, params, false);
                }
            } else if live
                && status == RM_STATUS_NOT_SUPPORTED
                // the objects only GSP-RM runs are the GSP-client layer's (`gsp_route.rs`), made with CPU-RM's
                // kernel-side parts; an event's parameters carry an OS pointer (stock sends its own, data 0)
                && !crate::gsp_route::r620_layer_class(class)
                && class != 0x79
            {
                let request = RmRequest {
                    kind: RM_REQ_ALLOC,
                    client,
                    parent,
                    object,
                    class_or_cmd: class,
                    params: params.as_mut_ptr(),
                    params_len: params.len(),
                    status: 0,
                };
                if let Ok(status) = rm_request(state, request) {
                    wr_u32_le(top, status_off, status);
                    if status == 0 {
                        state.record(client, parent, object, class, params, true);
                    }
                    // Local FB frames of a video object GSP-RM owns: offset and size come
                    // back in NV_MEMORY_ALLOCATION_PARAMS.
                    if status == 0 && class == 0x40 && params.len() >= 88 {
                        let size = rd_u64_le(params, 64);
                        let offset = rd_u64_le(params, 80);
                        let kind = rd_u32_le(params, 32) as u8;
                        // The frames are zeroed before they are recorded (GSP-RM never scrubs them): a refused zero
                        // leaves no row behind, so the undo below is complete (VRAM scrub plan Stage 1).
                        let zeroed =
                            crate::gsp_client::r620_zero_forwarded_video(offset, size, kind)
                                == NvStatus::OK;
                        let registered = nv_rs_core::gpu::gsp_client::forwarded_video_stands(
                            zeroed,
                            || unsafe {
                                crate::rmapi_node::register_forwarded_video(
                                    client, parent, object, offset, size, kind,
                                )
                            },
                        );
                        // Frames nvdriver did not zero or does not track (no layer, no node, unknown parent, table
                        // full) must not be handed out: the allocation is undone in GSP-RM and fails. If that free
                        // fails, the mirror record stays so the client's free or the client teardown can still
                        // reach GSP-RM.
                        if !registered {
                            let free = RmRequest {
                                kind: RM_REQ_FREE,
                                client,
                                parent: 0,
                                object,
                                class_or_cmd: 0,
                                params: ptr::null_mut(),
                                params_len: 0,
                                status: 0,
                            };
                            if rm_request(state, free) == Ok(0) {
                                state.forget(client, object);
                            }
                            wr_u32_le(top, status_off, RM_STATUS_NO_MEMORY);
                        }
                    }
                }
            }
        }
        0x2a if top.len() >= 0x20 => {
            let cmd = rd_u32_le(top, 8);
            // 0xd01 on an object only GSP-RM holds (the 0xc461 usermode window): a register window.
            if live && cmd == 0xd01 && rd_u32_le(top, 28) == 0x57 && params.len() >= 12 {
                let (client, handle) = (rd_u32_le(top, 0), rd_u32_le(params, 0));
                if state.live().iter().any(|e| e.used && e.mirrored && e.client == client && e.object == handle) {
                    wr_u32_le(params, 8, nv_rs_core::rmapi::memory::ADDR_SPACE_REGMEM);
                    wr_u32_le(top, 28, 0);
                }
                return;
            }
            if !live {
                return;
            }
            // Pointer controls stay local, GSS-legacy commands go to their device or subdevice, the rest goes when the
            // local server does not support it or GSP-RM owns the answer (`nv_rs_core::rmapi::r620::control_route`).
            // The target is looked up only when the route can depend on it (`may_forward`, `control_route`'s own
            // short-circuit): most controls keep their local answer whatever the target.
            let local_status = rd_u32_le(top, 28);
            let target = if nv_rs_core::rmapi::r620::may_forward(cmd, local_status) {
                r620_target_class(state, rd_u32_le(top, 0), rd_u32_le(top, 4))
            } else {
                None
            };
            match nv_rs_core::rmapi::r620::control_route(cmd, local_status, target, params.len()) {
                nv_rs_core::rmapi::r620::Route::Local => return,
                nv_rs_core::rmapi::r620::Route::Refuse(status) => {
                    wr_u32_le(top, 28, status);
                    return;
                }
                nv_rs_core::rmapi::r620::Route::Gsp => {}
            }
            let request = RmRequest {
                kind: RM_REQ_CONTROL,
                client: rd_u32_le(top, 0),
                parent: 0,
                object: rd_u32_le(top, 4),
                class_or_cmd: rd_u32_le(top, 8),
                params: params.as_mut_ptr(),
                params_len: params.len(),
                status: 0,
            };
            if let Ok(status) = rm_request(state, request) {
                wr_u32_le(top, 28, status);
                if status == 0 && cmd == 0x2080_1303 {
                    let (client, object) = (rd_u32_le(top, 0), rd_u32_le(top, 4));
                    let _ = rm_install_fb_region(state, client);
                    rm_fb_heap_override(params, unsafe { crate::rmapi_node::r620_video_heap(client, object) });
                }
                // GET_ENGINES_V2 and CE_GET_ALL_CAPS: CPU-RM answers from its own engine table and KernelCEs
                // (subdevice_ctrl_gpu_kernel.c:1461-1540, kernel_ce_shared.c:283-326); GSP-RM's answer lists every
                // engine it runs (SEC2, the PCE-less COPY4) and no CE as present. The client sees CPU-RM's view.
                if status == 0 && (cmd == 0x2080_0170 || cmd == 0x2080_2a0a) {
                    if let Some(g) = crate::gsp_client::r620_any() {
                        crate::ga10x_objects::kernel_view(g, cmd, params);
                    }
                }
            }
        }
        0x29 if top.len() >= 0x10 => {
            if !live {
                return;
            }
            let (client, object) = (rd_u32_le(top, 0), rd_u32_le(top, 8));
            // One scan, which changes nothing. Without a record (most frees: the local server's memory objects are
            // never recorded) there is nothing to forget.
            let (recorded, mirrored) = state.mirror_state(client, object);
            if recorded && !mirrored {
                // GSP-RM never got it: only the records go
                state.forget(client, object);
            } else if mirrored {
                let request = RmRequest {
                    kind: RM_REQ_FREE,
                    client,
                    parent: 0,
                    object,
                    class_or_cmd: 0,
                    params: ptr::null_mut(),
                    params_len: 0,
                    status: 0,
                };
                // the mirror stays until GSP-RM accepted the free: a retry still finds the object
                if rm_request(state, request) == Ok(0) {
                    state.forget(client, object);
                    wr_u32_le(top, 12, 0);
                    // GSP-RM no longer has the object: the GSP-client layer's memory for it goes
                    crate::gsp_client::r620_freed(client, object);
                }
            }
        }
        _ => {}
    }
}

/// How long the runtime worker waits for the reply to one of its RM RPCs.
#[cfg(not(nv_rs_edu_guest))]
const R620_RPC_LIMIT_NS: u64 = 10_000_000_000;

/// How long the R620 stop waits for GSP-RM's reply to the VRAM scrubber's client free (scrub plan S13(a),
/// [`r620_scrub_teardown`]). Stock waits for each reply as for any RPC (`ceutilsDestruct_IMPL` -> `pRmApi->Free`,
/// ce_utils.c:487-488; each FREE its CPU-RM sends, `rpcRmApiFree_GSP` -> `_issueRpcAndWait`, rpc.c:11922). Here the
/// whole stop, with the teardown sweep's 4 s before it and GSP-RM's unload waits after it (`r620_poll_before`), has to
/// fit in the 10 s `nv_rs_gpu_owner_runtime_stop` waits for it (gpu_owner.c), so the free gets 1 s (deviation): GSP-RM
/// frees a client and its idle channel in far less, and a free that takes longer is only noted, its client left to
/// GSP-RM's unload (a late reply is consumed and logged by the unload's wait, `R620UnloadMessage::Log`).
#[cfg(not(nv_rs_edu_guest))]
const R620_SCRUB_FREE_LIMIT_NS: u64 = 1_000_000_000;

/// The R620 session's VRAM scrubber ends with its layer (scrub plan S13(a), `ga10x_scrub::teardown`): its client is
/// freed by this worker, which owns GSP-RM's queues and holds the GPU's register lock (`io`), after the drain and the
/// teardown sweep (`gsp_client::r620_unpublish`) and before the layer's kernel-side objects go and GSP-RM unloads, as
/// stock frees its scrubber's client in `gpuStateUnload` before `kgspUnloadRm`. The `FREE` (`rpc_free_v03_00`:
/// hRoot = hObjectOld = the client, no parent on 620, `rpcRmApiFree_GSP`, rpc.c:11917-11920, as `Ga10xGpu::rm_free`
/// sends it) is the last of stock's: CPU-RM sends one FREE per object as it destroys the client's tree and ends with
/// FREE(hClient, NV01_NULL_OBJECT, hClient) (device.c:322; per object, e.g. alloc_free.c:1003, kernel_channel.c:1303).
/// Only that one is sent here, GSP-RM's resource server freeing the subtree with the client (deviation, see
/// `ga10x_scrub::teardown`). It waits at most [`R620_SCRUB_FREE_LIMIT_NS`]; the answer is GSP-RM's status (the RPC
/// result, else the NVOS00 status at 12 of the reply), or -ETIMEDOUT / -EIO for the transport, or -ENODEV once the
/// runtime is no longer running. Every message GSP-RM sends ahead of the reply, the ones it queued during the drain and
/// the sweep included (`OS_ERROR_LOG` with its Xid, `RC_TRIGGERED`), is logged against the lease's GPU, as the unload's
/// wait logs it: the park already unpublished the GPU `RM_FORWARD` held. Nothing is sent when GSP-RM holds no scrubber
/// client (`r620_scrub_ce=0`: never built). The UVM kernel channel's client (managed plan S2) is freed the same way
/// after it, when GSP-RM may still hold one; with both, the stop may spend one more second here.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn r620_scrub_teardown(
    lease: &GpuLease,
    io: &mut LockedGpuRegisters,
    frame: &mut [u8],
    layer: *mut crate::ga10x::Ga10xGpu,
) {
    let g = unsafe { &mut *layer };
    crate::ga10x_scrub::teardown(g, |client| r620_kernel_client_free(lease, io, frame, client));
    // the UVM kernel channel's client the same way (managed plan S2, `ga10x_uvmch::teardown`): nothing is sent unless
    // GSP-RM may hold one (`uvm_r620_kchan` >= 1 and a channel built and not yet destroyed)
    crate::ga10x_uvmch::teardown(g, |client| r620_kernel_client_free(lease, io, frame, client));
    // the replayable fault buffer's UNREGISTER after the UVM channel went (managed plan S3b, `uvm_r620::teardown`;
    // stock unregisters it after the channel manager, uvm_gpu.c:2886-2896): nothing is sent unless the session ended
    // with a buffer registered (`uvm_r620_faults` 2 or 3); with 3 the non-replayable shadow buffer's UNREGISTER (4
    // bytes of parameters) before it
    let (client, subdevice) = (g.mem.info.client, g.mem.info.subdevice);
    crate::uvm_r620::teardown(g, |cmd, params| {
        r620_kernel_control(lease, io, frame, client, subdevice, cmd, params)
    });
}

/// One control from the stopping worker ([`r620_scrub_teardown`]) on `client` / `object` with at most 8 bytes of
/// parameters, as `Ga10xGpu::rm_control` sends it (the 620 GSP_RM_CONTROL header with `params_size`; none as CPU-RM
/// sends `NULL, 0`, kern_gmmu.c:1347-1351, the non-replayable shadow buffer's 4-byte type, :1883-1893): GSP-RM's
/// status (the RPC result, else the header's status at 0x0c of the reply), or the transport's errno, within
/// [`R620_SCRUB_FREE_LIMIT_NS`]. What GSP-RM sends ahead of the reply is logged against the lease's GPU, as
/// [`r620_kernel_client_free`] does. More than 8 bytes of parameters: EINVAL, nothing sent.
#[cfg(not(nv_rs_edu_guest))]
fn r620_kernel_control(
    lease: &GpuLease,
    io: &mut LockedGpuRegisters,
    frame: &mut [u8],
    client: u32,
    object: u32,
    cmd: u32,
    params: &[u8],
) -> Result<u32, i32> {
    use crate::ga10x_gsp::{EINVAL, EIO, ENODEV, ETIMEDOUT};
    if params.len() > 8 {
        return Err(EINVAL);
    }
    let mut raw = unsafe { lease.software_allocation(io, &R620_OWNER_OPS) }?.cast::<R620PreparedDma>();
    let owner = unsafe { raw.as_mut() };
    if owner.stop_phase != AdaStopPhase::Running {
        return Err(ENODEV);
    }
    let sequence = rm_next_sequence(rm_forward());
    let mut buf = [0u8; RM_CONTROL_HEADER_BYTES + 8];
    wr_u32_le(&mut buf, 0x00, client);
    wr_u32_le(&mut buf, 0x04, object);
    wr_u32_le(&mut buf, 0x08, cmd);
    wr_u32_le(&mut buf, 0x10, params.len() as u32);
    for (i, b) in params.iter().enumerate() {
        buf[RM_CONTROL_HEADER_BYTES + i] = *b;
    }
    let payload = &buf[..RM_CONTROL_HEADER_BYTES + params.len()];
    let pci = lease.pci_token();
    match owner.rm_rpc_within(
        io,
        frame,
        sequence,
        func::GSP_RM_CONTROL,
        payload,
        R620_SCRUB_FREE_LIMIT_NS,
        pci,
    ) {
        Ok((0, bytes)) => {
            let at = MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES + 0x0c;
            Ok(if bytes >= RM_CONTROL_HEADER_BYTES && frame.len() >= at + 4 {
                rd_u32_le(frame, at)
            } else {
                // NV_ERR_GENERIC, as `Ga10xGpu::rm_control` answers a reply too short to hold the status
                0x40
            })
        }
        Ok((result, _)) => Ok(result),
        Err((NvStatus(0x65), _)) => Err(ETIMEDOUT),
        Err(_) => Err(EIO),
    }
}

/// One kernel client's `FREE` from the stopping worker ([`r620_scrub_teardown`]): GSP-RM's status, or the transport's
/// errno, within [`R620_SCRUB_FREE_LIMIT_NS`].
#[cfg(not(nv_rs_edu_guest))]
fn r620_kernel_client_free(
    lease: &GpuLease,
    io: &mut LockedGpuRegisters,
    frame: &mut [u8],
    client: u32,
) -> Result<u32, i32> {
    use crate::ga10x_gsp::{EIO, ENODEV, ETIMEDOUT};
    let mut raw = unsafe { lease.software_allocation(io, &R620_OWNER_OPS) }?.cast::<R620PreparedDma>();
    let owner = unsafe { raw.as_mut() };
    if owner.stop_phase != AdaStopPhase::Running {
        return Err(ENODEV);
    }
    let sequence = rm_next_sequence(rm_forward());
    let mut payload = [0u8; FREE_PAYLOAD_BYTES];
    wr_u32_le(&mut payload, 0x00, client);
    wr_u32_le(&mut payload, 0x08, client);
    // the park unpublished `RM_FORWARD.pci`: what GSP-RM queued while nothing read its queue (the drain, the sweep)
    // and sends during the free (an Xid, an RC) is logged against the lease's GPU, as the unload's wait logs it
    // (`service_r620_shutdown_status`); the layer is unpublished, so nothing goes to its event queue
    let pci = lease.pci_token();
    match owner.rm_rpc_within(io, frame, sequence, func::FREE, &payload, R620_SCRUB_FREE_LIMIT_NS, pci) {
        Ok((0, bytes)) => {
            let at = MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES + 12;
            Ok(if bytes >= FREE_PAYLOAD_BYTES && frame.len() >= at + 4 {
                rd_u32_le(frame, at)
            } else {
                // NV_ERR_GENERIC, as `Ga10xGpu::rm_free` answers a reply too short to hold the status
                0x40
            })
        }
        Ok((result, _)) => Ok(result),
        Err((NvStatus(0x65), _)) => Err(ETIMEDOUT),
        Err(_) => Err(EIO),
    }
}

#[cfg(not(nv_rs_edu_guest))]
impl R620PreparedDma {
    /// One unencrypted RM RPC. The reply payload is left in `frame` after the headers.
    fn rm_rpc(
        &mut self,
        io: &mut LockedGpuRegisters,
        frame: &mut [u8],
        sequence: u32,
        function: u32,
        payload: &[u8],
    ) -> Result<(u32, usize), NvStatus> {
        self.rm_rpc_reached(io, frame, sequence, function, payload)
            .map_err(|(status, _)| status)
    }

    /// [`Self::rm_rpc`], with whether GSP-RM may have seen the request when it fails
    /// (`R620LinkedQueues::rm_rpc_reached`): `Err((status, true))` once it was published.
    fn rm_rpc_reached(
        &mut self,
        io: &mut LockedGpuRegisters,
        frame: &mut [u8],
        sequence: u32,
        function: u32,
        payload: &[u8],
    ) -> Result<(u32, usize), (NvStatus, bool)> {
        // the messages ahead of the reply are logged against the GPU the park published (null outside the park:
        // not logged), as before
        let pci = unsafe { (*ptr::addr_of!(RM_FORWARD)).pci };
        self.rm_rpc_within(io, frame, sequence, function, payload, R620_RPC_LIMIT_NS, pci)
    }

    /// [`Self::rm_rpc_reached`], its reply awaited for at most `limit_ns`. Every message GSP-RM sends ahead of the reply
    /// (events, `OS_ERROR_LOG` with its Xid, `RC_TRIGGERED`) is consumed and handed to [`log_r620_incoming`] with
    /// `pci`, which logs it against that GPU (null: not logged) and queues the GSP-client layer's events while the
    /// layer runs. The park's RPCs pass the GPU it published in `RM_FORWARD`; the stop's scrubber free
    /// ([`r620_scrub_teardown`]) runs after the park unpublished it and passes the lease's, as the unload's wait does
    /// (`service_r620_shutdown_status`).
    #[allow(clippy::too_many_arguments)]
    fn rm_rpc_within(
        &mut self,
        io: &mut LockedGpuRegisters,
        frame: &mut [u8],
        sequence: u32,
        function: u32,
        payload: &[u8],
        limit_ns: u64,
        pci: *mut c_void,
    ) -> Result<(u32, usize), (NvStatus, bool)> {
        let request = RpcHeader::request(function, payload.len() as u32, sequence, 0);
        let mut memory = LinuxR620Queue {
            dma: &mut self.dma,
            buffer: self.queues.shared.as_ref().ok_or((NvStatus(0x40), false))?,
        };
        let queues = self.linked.as_mut().ok_or((NvStatus(0x40), false))?;
        let start = LinuxClock.monotonic_ns();
        // Re-poll at once, as stock's reply wait does: kgspRecvPoll_IMPL's for(;;) (kernel_gsp.c:4012-4106) ends each
        // pass with osSpinLoop(), which is empty (os.c:810-813), and a GSP client's OSTIMER timeout only reads the clock
        // (gpu_timeout.c:64-77, 367-378). The queue-cursor read in `status_pending` paces the loop; the deadline is
        // checked on every pass, as `r620_ada_boot_retry` does.
        let deadline = || {
            core::hint::spin_loop();
            LinuxClock.monotonic_ns().saturating_sub(start) < limit_ns
        };
        let (header, bytes) = queues.rm_rpc_reached(
            io,
            &mut memory,
            frame,
            &request,
            payload,
            |_, incoming| {
                log_r620_incoming(pci, &incoming);
                Ok(())
            },
            deadline,
        )?;
        Ok((header.rpc_result, bytes))
    }
}

/// GSP-RM's events for the GSP-client layer (`POST_EVENT`, `RC_TRIGGERED`): the runtime worker queues them as they
/// arrive (one producer), the deferred event work delivers them under the RM API node's lock
/// (`gsp_route::deliver_r620_events`; one consumer), as CPU-RM's `_kgspProcessRpcEvent` hands them on
/// (kernel_gsp.c:1663-1800). Each record keeps the session it came from; a stopped session's records are dropped.
#[cfg(not(nv_rs_edu_guest))]
const R620_EVENT_SLOTS: usize = 64;
/// Payload bytes kept per event: `rpc_rc_triggered_v17_02` up to its journal (68), `rpc_post_event_v17_00` up to its
/// event data (29).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) const R620_EVENT_BYTES: usize = 72;

#[cfg(not(nv_rs_edu_guest))]
#[derive(Clone, Copy)]
struct R620EventSlot {
    function: u32,
    session: u32,
    len: u32,
    payload: [u8; R620_EVENT_BYTES],
}

#[cfg(not(nv_rs_edu_guest))]
struct R620EventRing {
    head: AtomicU32,
    tail: AtomicU32,
    session: AtomicU32,
    dropped: AtomicU32,
    slots: core::cell::UnsafeCell<[R620EventSlot; R620_EVENT_SLOTS]>,
}

// One producer (the runtime worker) and one consumer (the deferred event work, under the node lock); a slot is
// written only between the consumer's release of it (`tail`) and the producer's publication (`head`).
#[cfg(not(nv_rs_edu_guest))]
unsafe impl Sync for R620EventRing {}

#[cfg(not(nv_rs_edu_guest))]
static R620_EVENTS: R620EventRing = R620EventRing {
    head: AtomicU32::new(0),
    tail: AtomicU32::new(0),
    session: AtomicU32::new(0),
    dropped: AtomicU32::new(0),
    slots: core::cell::UnsafeCell::new(
        [R620EventSlot { function: 0, session: 0, len: 0, payload: [0; R620_EVENT_BYTES] }; R620_EVENT_SLOTS],
    ),
};

/// Queues one event of the running session and schedules its delivery; a full queue drops it (counted).
#[cfg(not(nv_rs_edu_guest))]
fn r620_event_push(function: u32, payload: &[u8]) {
    let ring = &R620_EVENTS;
    let head = ring.head.load(Ordering::Relaxed);
    let tail = ring.tail.load(Ordering::Acquire);
    if head.wrapping_sub(tail) as usize >= R620_EVENT_SLOTS {
        ring.dropped.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let len = payload.len().min(R620_EVENT_BYTES);
    unsafe {
        let slot = &mut (*ring.slots.get())[head as usize % R620_EVENT_SLOTS];
        slot.function = function;
        slot.session = ring.session.load(Ordering::Relaxed);
        slot.len = len as u32;
        zero_bytes_novec(&mut slot.payload);
        copy_bytes_novec(&mut slot.payload[..len], &payload[..len]);
    }
    ring.head.store(head.wrapping_add(1), Ordering::Release);
    unsafe { nv_rs_rmapi_engine_events_later() };
}

/// The next queued event of the running session: (function, payload length); its payload in `out`. Under the RM API
/// node's lock.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_event_pop(out: &mut [u8; R620_EVENT_BYTES]) -> Option<(u32, usize)> {
    let ring = &R620_EVENTS;
    loop {
        let tail = ring.tail.load(Ordering::Relaxed);
        if tail == ring.head.load(Ordering::Acquire) {
            return None;
        }
        // read in place (no slot copy), then the slot goes back to the producer
        let slot = unsafe { &(*ring.slots.get())[tail as usize % R620_EVENT_SLOTS] };
        let (function, session, len) = (slot.function, slot.session, slot.len as usize);
        let current = session == ring.session.load(Ordering::Relaxed);
        if current {
            copy_bytes_novec(out, &slot.payload);
        }
        ring.tail.store(tail.wrapping_add(1), Ordering::Release);
        if current {
            return Some((function, len));
        }
    }
}

/// The events queued so far belong to a session that stopped: they are never delivered.
#[cfg(not(nv_rs_edu_guest))]
fn r620_events_reset() {
    R620_EVENTS.session.fetch_add(1, Ordering::Relaxed);
}

/// Reports a firmware message nobody waits for. `OS_ERROR_LOG` carries the Xid and its text.
#[cfg(not(nv_rs_edu_guest))]
fn log_r620_incoming(pci: *mut c_void, incoming: &gsp_transport::R620Incoming<'_>) {
    use gsp_transport::R620Incoming;
    if pci.is_null() {
        return;
    }
    if nv_rs_core::uvm::r620_irq::is_nr_fault_event(incoming) {
        crate::uvm_r620::kick_non_replayable();
    }
    match incoming {
        R620Incoming::Rm(header, payload) => {
            // events CPU-RM hands on to its clients: queued for the GSP-client layer while it runs
            if matches!(header.function, event::POST_EVENT | event::RC_TRIGGERED)
                && crate::gsp_client::r620_running()
            {
                r620_event_push(header.function, payload);
            }
            // UCODE_LIBOS_PRINT and NOCAT records are frequent and carry no decodable text.
            if matches!(header.function, event::UCODE_LIBOS_PRINT | event::GSP_POST_NOCAT_RECORD) {
                return;
            }
            let (a, b, text) = if header.function == event::OS_ERROR_LOG && payload.len() >= 16 {
                let text = &payload[16..payload.len().min(16 + 0x100)];
                let length = text.iter().position(|&byte| byte == 0).unwrap_or(text.len());
                (rd_u32_le(payload, 0), rd_u32_le(payload, 12), &text[..length])
            } else {
                let word = |offset: usize| if payload.len() >= offset + 4 { rd_u32_le(payload, offset) } else { 0 };
                (word(0), word(4), &[][..])
            };
            unsafe { nv_rs_gsp_event_log(pci, header.function, a, b, text.as_ptr(), text.len() as u32) };
        }
        R620Incoming::Gmc(header, _) => unsafe {
            nv_rs_gsp_event_log(pci, 0x8000_0000 | header.command_id(), 0, 0, ptr::null(), 0);
        },
    }
}

/// Empties the status queue while no RPC is in flight, so events are reported when they
/// happen and cannot fill the queue.
#[cfg(not(nv_rs_edu_guest))]
fn drain_r620_events(lease: &GpuLease, frame: &mut [u8], pci: *mut c_void) {
    let Ok(mut guard) = (unsafe { lease.lock_register_io() }) else {
        return;
    };
    let Ok(raw) = (unsafe { lease.software_allocation(&mut guard, &R620_OWNER_OPS) }) else {
        return;
    };
    let owner = unsafe { raw.cast::<R620PreparedDma>().as_mut() };
    if owner.stop_phase != AdaStopPhase::Running {
        return;
    }
    let Some(buffer) = owner.queues.shared.as_ref() else {
        return;
    };
    let mut memory = LinuxR620Queue { dma: &mut owner.dma, buffer };
    let Some(queues) = owner.linked.as_mut() else {
        return;
    };
    for _ in 0..16 {
        match queues.receive_status(&mut guard, &mut memory, frame, || false) {
            Ok(incoming) => log_r620_incoming(pci, &incoming),
            Err(_) => break,
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn rm_next_sequence(state: &mut RmForward) -> u32 {
    state.sequence = state.sequence.wrapping_add(1);
    state.sequence
}

/// The forwarded allocation's parameters go as the client sent them: the classes whose 620 blocks differ from what
/// libcuda sends (channel group 32 bytes, context share 16, channel 376) are the GSP-client layer's
/// (`gsp_objects::encode_*_620`) and never forwarded (`r620_post_execute`).
#[cfg(not(nv_rs_edu_guest))]
fn rm_alloc_wire_len(_class: u32, params_len: usize) -> usize {
    params_len
}

#[cfg(not(nv_rs_edu_guest))]
fn rm_send_alloc(
    owner: &mut R620PreparedDma,
    io: &mut LockedGpuRegisters,
    frame: &mut [u8],
    state: &mut RmForward,
    (client, parent, object, class): (u32, u32, u32, u32),
    params: &mut [u8],
) -> u32 {
    let sequence = rm_next_sequence(state);
    let scratch = &mut state.scratch;
    // 620 extended the channel-group allocation block from 20 to 32 bytes with
    // reserved2/internalFlags. libcuda still submits the 580-compatible prefix.
    let wire_len = rm_alloc_wire_len(class, params.len());
    let total = RM_ALLOC_HEADER_BYTES + wire_len;
    if total > scratch.len() {
        return NvStatus::INVALID_ARGUMENT.0;
    }
    zero_bytes_novec(&mut scratch[..RM_ALLOC_HEADER_BYTES]);
    wr_u32_le(scratch, 0x00, client);
    wr_u32_le(scratch, 0x04, parent);
    wr_u32_le(scratch, 0x08, object);
    wr_u32_le(scratch, 0x0c, class);
    wr_u32_le(scratch, 0x14, wire_len as u32);
    zero_bytes_novec(&mut scratch[RM_ALLOC_HEADER_BYTES..total]);
    copy_bytes_novec(
        &mut scratch[RM_ALLOC_HEADER_BYTES..RM_ALLOC_HEADER_BYTES + params.len()],
        params,
    );
    match owner.rm_rpc(io, frame, sequence, func::GSP_RM_ALLOC, &scratch[..total]) {
        Ok((0, bytes)) => {
            let reply = MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES;
            if bytes < RM_ALLOC_HEADER_BYTES {
                return NvStatus::INVALID_ARGUMENT.0;
            }
            let status = rd_u32_le(&frame[reply..], 0x10);
            let out = (bytes - RM_ALLOC_HEADER_BYTES).min(params.len());
            copy_bytes_novec(&mut params[..out], &frame[reply + RM_ALLOC_HEADER_BYTES..reply + RM_ALLOC_HEADER_BYTES + out]);
            status
        }
        Ok((result, _)) => result,
        Err(status) => status.0,
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn rm_mirror_client(
    owner: &mut R620PreparedDma,
    io: &mut LockedGpuRegisters,
    frame: &mut [u8],
    state: &mut RmForward,
    client: u32,
) -> u32 {
    loop {
        let next = state
            .live()
            .iter()
            .enumerate()
            .filter(|(_, e)| e.used && !e.mirrored && e.client == client)
            .min_by_key(|(_, e)| e.order)
            .map(|(index, _)| index);
        let Some(index) = next else { return 0 };
        let (ids, len) = {
            let e = &state.entries[index];
            ((e.client, e.parent, e.object, e.class), e.len)
        };
        copy_bytes_novec(&mut state.mirror_params[..len], &state.entries[index].params[..len]);
        let len = if ids.3 == RM_ROOT_CLASS {
            // NV0000_ALLOC_PARAMETERS as `NV_RM_RPC_ALLOC_SHARE_DEVICE_FWCLIENT` fills it for a user client
            // (rpc.h:55-80): hClient and the client's process id; pOsPidInfo is a CPU-RM pointer GSP-RM never reads.
            let pid = state.entries[index].pid;
            zero_bytes_novec(&mut state.mirror_params[..RM_ROOT_PARAMS]);
            wr_u32_le(&mut state.mirror_params, 0, ids.0);
            wr_u32_le(&mut state.mirror_params, 4, pid);
            RM_ROOT_PARAMS
        } else if ids.3 == 0x80 && len >= 16 {
            // NV0080_ALLOC_PARAMETERS: GSP-RM has one device (0); shared default VA spaces (`hClientShare`)
            // are managed host-side via `ensure_device_vas_kernel_side` + `rm_dup_object`.
            for off in [0usize, 4, 8, 12] {
                wr_u32_le(&mut state.mirror_params, off, 0);
            }
            len
        } else {
            len
        };
        // `rm_send_alloc` only touches the scratch and sequence fields of `state`.
        let params = unsafe {
            core::slice::from_raw_parts_mut(ptr::addr_of_mut!(state.mirror_params).cast::<u8>(), len)
        };
        let status = rm_send_alloc(owner, io, frame, state, ids, params);
        if status != 0 {
            unsafe {
                nv_rs_bringup_note(state.pci, NOTE_RM_FWD_ALLOC, 0xdead_0000 | ids.3);
                nv_rs_bringup_note(state.pci, NOTE_RM_FWD_ALLOC, ids.0);
                nv_rs_bringup_note(state.pci, NOTE_RM_FWD_ALLOC, ids.1);
                nv_rs_bringup_note(state.pci, NOTE_RM_FWD_ALLOC, ids.2);
                nv_rs_bringup_note(state.pci, NOTE_RM_FWD_ALLOC, len as u32);
                nv_rs_bringup_note(state.pci, NOTE_RM_FWD_ALLOC, status);
            }
            return status;
        }
        // The success note is a trace (a dev_info per mirrored root, device, subdevice and VA space, printed on the
        // worker while the requester waits): only with gsp_route_trace, as gsp_route's own traces. Failures above
        // are always noted.
        unsafe {
            unsafe extern "C" {
                fn nv_rs_ga10x_route_trace() -> bool;
            }
            if nv_rs_ga10x_route_trace() {
                nv_rs_bringup_note(state.pci, NOTE_RM_FWD_ALLOC, 0xa110_0000 | ids.3);
            }
        }
        state.entries[index].mirrored = true;
        // NV_VASPACE_ALLOCATION_PARAMETERS.flags (+4) without IS_EXTERNALLY_OWNED (bit 3, nvos.h:3178)
        if ids.3 == 0x90f1 && len >= 8 && rd_u32_le(&state.mirror_params, 4) & 0x8 == 0 {
            rm_vas_server_pdes(owner, io, frame, state, ids.0, ids.2);
        }
    }
}

/// `gvaspaceConstruct` on a GSP client (gpu_vaspace.c:542-557 -> 300-361, 3460-3550): right
/// after GSP-RM allocated a VA space UVM does not own, CPU-RM reserves GSP-RM's range
/// ([4 GiB, 4.5 GiB)) down to PD0 and hands GSP-RM those directories with
/// `NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES` on the VA space. The directories come
/// from the GSP-client layer's kernel-side memory (`Ga10xMem::vas_server_pdes`, as the GA10x
/// layer builds them for such a space) and stay until GSP-RM confirms the VA space's free
/// (`gsp_client::r620_freed`). Unlike stock a refusal only logs: the client was given the VA
/// space before, when the local server answered its allocation.
#[cfg(not(nv_rs_edu_guest))]
fn rm_vas_server_pdes(
    owner: &mut R620PreparedDma,
    io: &mut LockedGpuRegisters,
    frame: &mut [u8],
    state: &mut RmForward,
    client: u32,
    va_space: u32,
) {
    // `rm_send_control` uses the scratch and sequence fields of `state`, not these parameters.
    let params = unsafe {
        core::slice::from_raw_parts_mut(
            ptr::addr_of_mut!(state.vas_params).cast::<u8>(),
            COPY_SERVER_RESERVED_PDES_PARAMS,
        )
    };
    let Some(root) = crate::gsp_client::r620_vas_server_pdes(params) else {
        unsafe { nv_rs_bringup_note(state.pci, NOTE_GSP_CLIENT_SERVER_PDES, u32::MAX) };
        return;
    };
    let status = rm_send_control(
        owner,
        io,
        frame,
        state,
        (client, va_space, COPY_SERVER_RESERVED_PDES_CMD),
        params,
    );
    unsafe { nv_rs_bringup_note(state.pci, NOTE_GSP_CLIENT_SERVER_PDES, status) };
    crate::gsp_client::r620_vas_server_pdes_done(client, va_space, root, status == 0);
}

/// `NV2080_CTRL_CMD_FB_GET_INFO_V2` heap entries as CPU-RM answers them on a GSP-RM GPU
/// (`subdeviceCtrlCmdFbGetInfoV2` in kern_mem_sys_ctrl.c, 620.73.04): `HEAP_SIZE` is
/// `pmaGetTotalMemory` and `HEAP_FREE` is `memmgrGetHeapFreeBytes`, both of the CPU-side heap,
/// in KiB. GSP-RM's own numbers describe only the small heap it keeps for itself (about
/// 63 MiB on an AD102), which made an RTX 4090 report 62 MiB of CUDA memory. `heap` is
/// (total, free) bytes of the CPU-side heap; without it GSP-RM's values stay.
#[cfg(not(nv_rs_edu_guest))]
fn rm_fb_heap_override(params: &mut [u8], heap: Option<(u64, u64)>) {
    let Some((total, free)) = heap else {
        return;
    };
    let kib = |bytes: u64| u32::try_from(bytes >> 10).unwrap_or(u32::MAX);
    let count = (rd_u32_le(params, 0) as usize).min(params.len().saturating_sub(4) / 8);
    for i in 0..count {
        match rd_u32_le(params, 4 + 8 * i) {
            FB_INFO_HEAP_SIZE => wr_u32_le(params, 8 + 8 * i, kib(total)),
            FB_INFO_HEAP_FREE => wr_u32_le(params, 8 + 8 * i, kib(free)),
            _ => {}
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn rm_send_control(
    owner: &mut R620PreparedDma,
    io: &mut LockedGpuRegisters,
    frame: &mut [u8],
    state: &mut RmForward,
    (client, object, cmd): (u32, u32, u32),
    params: &mut [u8],
) -> u32 {
    let sequence = rm_next_sequence(state);
    let total = RM_CONTROL_HEADER_BYTES + params.len();
    if total > RM_SCRATCH_BYTES {
        return NvStatus::INVALID_ARGUMENT.0;
    }
    let scratch = &mut state.scratch;
    zero_bytes_novec(&mut scratch[..RM_CONTROL_HEADER_BYTES]);
    wr_u32_le(scratch, 0x00, client);
    wr_u32_le(scratch, 0x04, object);
    wr_u32_le(scratch, 0x08, cmd);
    wr_u32_le(scratch, 0x10, params.len() as u32);
    copy_bytes_novec(&mut scratch[RM_CONTROL_HEADER_BYTES..total], params);
    match owner.rm_rpc_reached(io, frame, sequence, func::GSP_RM_CONTROL, &scratch[..total]) {
        Ok((0, bytes)) if bytes >= RM_CONTROL_HEADER_BYTES => {
            let reply = MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES;
            let out = (bytes - RM_CONTROL_HEADER_BYTES).min(params.len());
            copy_bytes_novec(
                &mut params[..out],
                &frame[reply + RM_CONTROL_HEADER_BYTES..reply + RM_CONTROL_HEADER_BYTES + out],
            );
            rd_u32_le(&frame[reply..], 0x0c)
        }
        Ok((0, _)) => NvStatus::INVALID_ARGUMENT.0,
        Ok((result, _)) => result,
        Err((status, reached)) => {
            state.unanswered = reached;
            status.0
        }
    }
}

/// `RM_REQ_RPC` on the worker: the GSP-client layer's RPC, its reply payload copied into the
/// requester's buffer. The buffer is the layer's scratch (`Ga10xGpu`), heap memory that
/// outlives a request the requester stopped waiting for.
#[cfg(not(nv_rs_edu_guest))]
fn service_client_rpc(
    owner: &mut R620PreparedDma,
    io: &mut LockedGpuRegisters,
    frame: &mut [u8],
    state: &mut RmForward,
) {
    let sequence = rm_next_sequence(state);
    let rpc = &mut state.client_rpc;
    if rpc.buffer.is_null() || rpc.tx_len > rpc.capacity {
        rpc.errno = -22;
        return;
    }
    let buffer = unsafe { core::slice::from_raw_parts_mut(rpc.buffer, rpc.capacity) };
    match owner.rm_rpc(io, frame, sequence, rpc.function, &buffer[..rpc.tx_len]) {
        Ok((result, bytes)) => {
            let reply = MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES;
            let length = bytes
                .min(rpc.capacity)
                .min(frame.len().saturating_sub(reply));
            copy_bytes_novec(&mut buffer[..length], &frame[reply..reply + length]);
            rpc.reply_len = length;
            rpc.result = result;
            rpc.errno = 0;
        }
        Err(status) => {
            rpc.result = status.0;
            rpc.errno = -5;
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn service_r620_rm(lease: &GpuLease, frame: &mut [u8], pci: *mut c_void) -> i32 {
    let Ok(mut guard) = (unsafe { lease.lock_register_io() }) else {
        return -19;
    };
    let Ok(raw) = (unsafe { lease.software_allocation(&mut guard, &R620_OWNER_OPS) }) else {
        return -2;
    };
    let owner = unsafe { raw.cast::<R620PreparedDma>().as_mut() };
    if owner.stop_phase != AdaStopPhase::Running {
        return -19;
    }
    let state = rm_forward();
    let (kind, client, parent, object, class_or_cmd) = (
        state.request.kind,
        state.request.client,
        state.request.parent,
        state.request.object,
        state.request.class_or_cmd,
    );
    // The request's parameters as `rm_request` staged them, never the requester's own block: a requester that stopped
    // waiting (`rm_request_with`'s timeout) has freed it or left its stack frame by the time the reply comes back.
    let params = rm_staged_params(state.request.params_len);
    // The forwarded client requests mirror the client's objects first; the GSP-client layer's
    // own RPCs and register primitives concern no client object.
    let mirror = if matches!(
        kind,
        RM_REQ_CONTROL | RM_REQ_ALLOC | RM_REQ_SET_PAGE_DIRECTORY | RM_REQ_MIRROR
    ) {
        rm_mirror_client(owner, &mut guard, frame, state, client)
    } else {
        0
    };
    // Only the requested control or SET RPC may mark the request unanswered: mirroring sends controls of its own (the
    // preliminary `rm_vas_server_pdes` copy), whose outcome is only logged.
    state.unanswered = false;
    let status = if mirror != 0 {
        mirror
    } else if kind == RM_REQ_RPC {
        service_client_rpc(owner, &mut guard, frame, state);
        0
    } else if kind == RM_REQ_MEM {
        // under the register lock taken above, like this worker's own PRAMIN use
        let mem = &mut state.client_mem;
        match mem.op.run(crate::ga10x_gsp::Regs(pci)) {
            Ok(value) => {
                mem.value = value;
                mem.errno = 0;
            }
            Err(errno) => mem.errno = errno,
        }
        0
    } else if kind == RM_REQ_CONTROL {
        rm_send_control(owner, &mut guard, frame, state, (client, object, class_or_cmd), params)
    } else if kind == RM_REQ_MIRROR {
        // the mirroring above is the whole request
        0
    } else if kind == RM_REQ_ALLOC {
        rm_send_alloc(owner, &mut guard, frame, state, (client, parent, object, class_or_cmd), params)
    } else if kind == RM_REQ_SET_PAGE_DIRECTORY {
        let sequence = rm_next_sequence(state);
        let mut payload = [0u8; SET_PAGE_DIRECTORY_PAYLOAD_BYTES];
        match <&[u8; 32]>::try_from(&*params) {
            Ok(params) => {
                encode_set_page_directory_620(&mut payload, client, parent, params);
                match owner.rm_rpc_reached(&mut guard, frame, sequence, func::SET_PAGE_DIRECTORY, &payload)
                {
                    Ok((result, _)) => result,
                    Err((status, reached)) => {
                        state.unanswered = reached;
                        status.0
                    }
                }
            }
            Err(_) => NvStatus::INVALID_ARGUMENT.0,
        }
    } else {
        let sequence = rm_next_sequence(state);
        let scratch = &mut state.scratch;
        zero_bytes_novec(&mut scratch[..FREE_PAYLOAD_BYTES]);
        wr_u32_le(scratch, 0x00, client);
        wr_u32_le(scratch, 0x08, object);
        match owner.rm_rpc(&mut guard, frame, sequence, func::FREE, &scratch[..FREE_PAYLOAD_BYTES]) {
            Ok((result, _)) => result,
            Err(status) => status.0,
        }
    };
    let note = if kind == RM_REQ_CONTROL { NOTE_RM_FWD_CONTROL } else { NOTE_RM_FWD_ALLOC };
    // Stock logs no successful RPC. A failed alloc prints "GspRmAlloc failed" at LEVEL_ERROR whatever the status
    // (rpc.c:11822-11824); a failed control prints "GspRmControl failed" at LEVEL_WARNING, or only at LEVEL_INFO for
    // NV_ERR_NOT_SUPPORTED and NV_ERR_OBJECT_NOT_FOUND (rpc.c:11683-11695). This pair prints on the worker before the
    // requester is completed, so it is kept for the failures stock reports above LEVEL_INFO, and for every request
    // under the gsp_route_trace parameter.
    unsafe extern "C" {
        fn nv_rs_ga10x_route_trace() -> bool;
    }
    // NV_ERR_NOT_SUPPORTED (0x56), NV_ERR_OBJECT_NOT_FOUND (0x57): nvstatuscodes.h:115-116.
    let quiet = kind == RM_REQ_CONTROL && (status == NvStatus::NOT_SUPPORTED.0 || status == 0x57);
    if matches!(kind, RM_REQ_CONTROL | RM_REQ_ALLOC)
        && ((status != 0 && !quiet) || unsafe { nv_rs_ga10x_route_trace() })
    {
        unsafe {
            nv_rs_bringup_note(pci, note, class_or_cmd);
            nv_rs_bringup_note(pci, note, status);
        }
    }
    state.request.status = status;
    0
}

/// Logs the static-info FB region table as GSP-RM sent it (read only, no RPC): which region the client heap comes
/// from (`R620StaticInfo::fb_heap`) and what GSP-RM keeps for itself (`reserved`, the protected flag, the tag). This
/// settles whether the client heap can overlap GSP-RM-internal memory; the runtime `FB_GET_FB_REGION_INFO` answer is
/// only GSP-RM's own ~29 MiB heap (`rm_install_fb_region`).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn r620_log_fb_regions(pci: *mut c_void, nvkv: &[u8]) {
    use nv_rs_core::gpu::gsp_info::{fb_region_record, FB_REGION_MAX};
    for region in 0..FB_REGION_MAX {
        let Some(r) = fb_region_record(nvkv, region) else {
            continue;
        };
        crate::ga10x_gsp::note(
            pci,
            b"R620 static-info FB region (index, base, limit, reserved)\0",
            u64::from(region),
            r.base,
            r.limit,
            r.reserved,
        );
        crate::ga10x_gsp::note(
            pci,
            b"R620 static-info FB region (index, flags: compression 0 ISO 1 protected 2, tag, performance)\0",
            u64::from(region),
            u64::from(r.flags),
            u64::from(r.tag),
            u64::from(r.performance),
        );
    }
}

/// Sets up the GSP-client layer of this session (`gsp_client::r620_start`) from its static info, and publishes the
/// heap clients allocate from: the static-info heap less the kernel-side area at its top. Runs on the worker with the
/// GPU's register lock held, before the runtime admits clients. A failure leaves the session without the layer (no
/// kernel-side memory, no BAR1 window); the heap then stays whole, as before.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn r620_client_start(pci: *mut c_void, owner: &mut R620PreparedDma) {
    let state = rm_forward();
    let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
    let client = state.client_info;
    let info =
        client.ga10x_static_info(state.fb_length, state.static_fb_heap, owner.identity.gid());
    let started = crate::gsp_client::r620_start(pci, gpu_id, info, client.bar1_pde_base.is_some());
    state.client_heap = crate::gsp_client::r620_client_heap(gpu_id);
    owner.identity.client_heap = state.client_heap;
    let floor =
        crate::gsp_client::r620_get(gpu_id).map_or(u32::MAX, |g| (g.mem.int_floor >> 20) as u32);
    let bar1 = crate::gsp_client::r620_bar1_window(gpu_id).unwrap_or(0);
    unsafe {
        nv_rs_bringup_note(
            pci,
            NOTE_GSP_CLIENT_START,
            started.err().unwrap_or(0) as u32,
        );
        nv_rs_bringup_note(pci, NOTE_GSP_CLIENT_AREA_MB, floor);
        nv_rs_bringup_note(
            pci,
            NOTE_GSP_CLIENT_HEAP_LAST_MB,
            state
                .client_heap
                .map_or(u32::MAX, |(_, last)| (last >> 20) as u32),
        );
        nv_rs_bringup_note(pci, NOTE_GSP_CLIENT_BAR1_MB, (bar1 >> 20) as u32);
    }
}

/// Parks the runtime worker, servicing forwarded client RM requests until stop.
#[cfg(not(nv_rs_edu_guest))]
fn r620_runtime_park(lease: &GpuLease, frame: &mut [u8], pci: *mut c_void) {
    rm_forward_publish(pci);
    // The CPU-side heap from static info, in MiB (all ones: none reported).
    let (heap_base, heap_last) = rm_forward()
        .static_fb_heap
        .map_or((u32::MAX, u32::MAX), |(base, last)| ((base >> 20) as u32, (last >> 20) as u32));
    unsafe {
        nv_rs_bringup_note(pci, NOTE_GSP_ADA_HEAP_BASE_MB, heap_base);
        nv_rs_bringup_note(pci, NOTE_GSP_ADA_HEAP_LAST_MB, heap_last);
    }
    loop {
        // GSP-RM's message queue is drained on every idle wake-up; while events GSP-RM posts back
        // exist (`NV01_EVENT_CLIENT_RM`), that is every 10 ms instead of every second.
        let idle_ms = if crate::gsp_route::r620_events_live() { 10 } else { 1000 };
        match unsafe { nv_rs_runtime_park_wait_ms(pci, idle_ms) } {
            0 => break,
            1 => unsafe { nv_rs_runtime_gr_reset_complete(pci, -38) },
            3 => unsafe { nv_rs_runtime_hshub_complete(pci, -38) },
            4 => {
                let rc = service_r620_rm(lease, frame, pci);
                unsafe { nv_rs_runtime_rm_complete(pci, rc) };
            }
            _ => drain_r620_events(lease, frame, pci),
        }
    }
    rm_forward_publish(ptr::null_mut());
}

/// What a forwarded request the worker gave no status for reports, by whether GSP-RM may have it. `rm_request`'s
/// -ETIMEDOUT: the worker did not answer within the hand-over's 15 s and may still be serving the request, so GSP-RM
/// may have it or still get it (the session counts as wedged from then on): `NV_ERR_GPU_IS_LOST`. Every other error
/// means GSP-RM never got it: no runtime (-ENODEV), the request slot stayed taken (-EBUSY), an earlier request wedged
/// the session (-EIO), the block does not fit (-EINVAL), or the worker turned it down before sending anything
/// (-ENODEV, -ENOENT; -ENOSYS outside an R620 park): `NV_ERR_INVALID_STATE`, as `rm_usd_control` reports a request
/// that did not reach the worker.
#[cfg(not(nv_rs_edu_guest))]
fn rm_undelivered_status(errno: i32) -> NvStatus {
    if errno == -110 {
        nv_rs_core::rmapi::status::GPU_IS_LOST
    } else {
        nv_rs_core::rmapi::status::INVALID_STATE
    }
}

/// One control on a device of `client`, as CPU-RM forwards one (`RM_REQ_CONTROL`: the client's
/// objects are mirrored first). `Ok`: GSP-RM's answer, or a failure before the control went out;
/// `Err`: no answer although GSP-RM may have the control (`NV_ERR_GPU_IS_LOST`: the worker sent
/// it and got no reply, or [`rm_undelivered_status`] of a hand-over timeout), or the control never
/// reached the worker (`NV_ERR_INVALID_STATE`).
#[cfg(not(nv_rs_edu_guest))]
fn rm_device_control(
    state: &mut RmForward,
    client: u32,
    device: u32,
    cmd: u32,
    params: &mut [u8],
) -> Result<NvStatus, NvStatus> {
    let request = RmRequest {
        kind: RM_REQ_CONTROL,
        client,
        parent: 0,
        object: device,
        class_or_cmd: cmd,
        params: params.as_mut_ptr(),
        params_len: params.len(),
        status: 0,
    };
    match rm_request_reply(state, request) {
        // sent, no reply: GSP-RM may have acted on it
        Ok((_, true)) => Err(nv_rs_core::rmapi::status::GPU_IS_LOST),
        Ok((status, false)) => Ok(NvStatus(status)),
        Err(errno) => Err(rm_undelivered_status(errno)),
    }
}

/// Mirrors an externally-owned VA space and installs its page directory in GSP-RM. On a GSP
/// client CPU-RM sends `NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY` as a plain RM control
/// (`deviceCtrlCmdDmaSetPageDirectory_IMPL`, dma.c:422-431), which for a firmware client is a
/// generic `GSP_RM_CONTROL` (`NV_RM_RPC_CONTROL`, rpc.h:218-235); the GA10x layer does the same
/// on GSP-RM 580 (`ga10x_objects::set_page_directory`). This runtime used the dedicated
/// `SET_PAGE_DIRECTORY` RPC (the non-firmware vGPU path, rpc.c:5310-5314) before, which
/// GSP-RM 620.70.06 accepted on AD107 and the 4090: only if GSP-RM answered the control with a
/// refusal is that RPC tried once more. Both statuses are noted. A request GSP-RM gave no answer
/// for is not sent again: `NV_ERR_GPU_IS_LOST` when it may have taken the root (sent without a
/// reply, or the hand-over timed out), `NV_ERR_INVALID_STATE` when it never got the request
/// ([`rm_undelivered_status`]).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_set_page_directory(
    client: u32,
    device: u32,
    va_space: u32,
    address: u64,
    entries: u32,
    sysmem: bool,
) -> NvStatus {
    let state = rm_forward();
    if state.pci.is_null() {
        return NvStatus::NOT_SUPPORTED;
    }
    let mut params = set_page_directory_params_620(address, entries, sysmem, va_space);
    match rm_device_control(state, client, device, SET_PAGE_DIRECTORY_CMD, &mut params) {
        Ok(control) => {
            unsafe { nv_rs_bringup_note(state.pci, NOTE_GSP_CLIENT_SET_PD, control.0) };
            if control.0 == 0 {
                return control;
            }
        }
        Err(undelivered) => {
            unsafe { nv_rs_bringup_note(state.pci, NOTE_GSP_CLIENT_SET_PD, undelivered.0) };
            return undelivered;
        }
    }
    // the refused control may have written its parameters back
    let mut params = set_page_directory_params_620(address, entries, sysmem, va_space);
    let request = RmRequest {
        kind: RM_REQ_SET_PAGE_DIRECTORY,
        client,
        parent: device,
        object: va_space,
        class_or_cmd: 0,
        params: params.as_mut_ptr(),
        params_len: params.len(),
        status: 0,
    };
    let status = match rm_request_reply(state, request) {
        Ok((_, true)) => nv_rs_core::rmapi::status::GPU_IS_LOST,
        Ok((status, false)) => NvStatus(status),
        Err(errno) => rm_undelivered_status(errno),
    };
    unsafe { nv_rs_bringup_note(state.pci, NOTE_GSP_CLIENT_SET_PD_RPC, status.0) };
    status
}

/// Revokes the page directory UVM installed for `va_space` before UVM frees it:
/// `NV0080_CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY` {hVASpace, subDeviceId 1} on the device
/// (`nvGpuOpsUnsetPageDirectory`, nv_gpu_ops.c:9208-9293), sent as a plain control like SET
/// (dma.c:500-510). A failure means GSP-RM may still walk the directory: the caller keeps it.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_unset_page_directory(client: u32, device: u32, va_space: u32) -> NvStatus {
    let state = rm_forward();
    if state.pci.is_null() {
        return NvStatus::NOT_SUPPORTED;
    }
    let mut params = unset_page_directory_params(va_space);
    let status = rm_device_control(state, client, device, UNSET_PAGE_DIRECTORY_CMD, &mut params)
        .unwrap_or_else(|undelivered| undelivered);
    unsafe { nv_rs_bringup_note(state.pci, NOTE_GSP_CLIENT_UNSET_PD, status.0) };
    status
}

/// A GSP-RM RPC of the GSP-client layer (`Ga10xGpu::rpc_scratch` on the R620 GPU `pci`):
/// `buffer[..tx_len]` is the payload, the reply payload replaces it (at most `capacity` bytes).
/// `(RPC result, reply bytes)` as `Ga10xGsp::rpc_inplace` returns them. The runtime worker
/// sends it; on the worker itself, which sends its RPCs directly, it fails with -EDEADLK.
/// The caller holds the RM API node's lock (one request at a time).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_rpc(
    pci: *mut c_void,
    function: u32,
    buffer: *mut u8,
    capacity: usize,
    tx_len: usize,
) -> Result<(u32, usize), i32> {
    let state = rm_forward();
    if pci.is_null() || state.pci != pci {
        return Err(-19);
    }
    if unsafe { nv_rs_r620_ada_runtime_requested(pci) } {
        return Err(-35);
    }
    if buffer.is_null() || tx_len > capacity {
        return Err(-22);
    }
    let request = RmRequest {
        kind: RM_REQ_RPC,
        client: 0,
        parent: 0,
        object: 0,
        class_or_cmd: function,
        params: ptr::null_mut(),
        params_len: 0,
        status: 0,
    };
    let (_, (result, reply_len, errno)) = rm_request_with(
        state,
        request,
        |state| {
            state.client_rpc = ClientRpc {
                function,
                buffer,
                capacity,
                tx_len,
                reply_len: 0,
                result: 0,
                errno: -5,
            }
        },
        |state| {
            (
                state.client_rpc.result,
                state.client_rpc.reply_len,
                state.client_rpc.errno,
            )
        },
    )?;
    if errno != 0 {
        return Err(errno);
    }
    Ok((result, reply_len))
}

/// A register primitive of the GSP-client layer's memory side on the R620 GPU `pci`
/// (`Ga10xMem::r620`). `None` on the runtime worker: it holds the GPU's register lock while it
/// runs, so the caller does the access itself. Otherwise the worker does it under that lock,
/// serialized with its own register and PRAMIN use: `Some(value read, or errno)`. The caller
/// holds the RM API node's lock.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn r620_mem_op(
    pci: *mut c_void,
    op: crate::ga10x_mem::MemOp,
) -> Option<Result<u64, i32>> {
    if pci.is_null() {
        return Some(Err(-19));
    }
    if unsafe { nv_rs_r620_ada_runtime_requested(pci) } {
        return None;
    }
    let state = rm_forward();
    if state.pci != pci {
        return Some(Err(-19));
    }
    let request = RmRequest {
        kind: RM_REQ_MEM,
        client: 0,
        parent: 0,
        object: 0,
        class_or_cmd: 0,
        params: ptr::null_mut(),
        params_len: 0,
        status: 0,
    };
    let done = rm_request_with(
        state,
        request,
        |state| {
            state.client_mem = ClientMem {
                op,
                value: 0,
                errno: -5,
            }
        },
        |state| (state.client_mem.value, state.client_mem.errno),
    );
    Some(match done {
        Ok((_, (value, 0))) => Ok(value),
        Ok((_, (_, errno))) => Err(errno),
        Err(errno) => Err(errno),
    })
}

/// One poll of the unload wait (`kgspWaitForProcessorSuspend(bProcessRpcs = NV_TRUE)`):
/// every RM event and GMCAPI message GSP-RM sends while it suspends is consumed and
/// reported through the incoming-message log, as stock handles or logs and ignores it.
/// Only a GMCAPI request that needs the host to run firmware (EXEC_HS_BINARY,
/// EXEC_GENERIC_BOOTLOADER) fails the wait; it is noted like an unhandled boot message.
#[cfg(not(nv_rs_edu_guest))]
fn service_r620_shutdown_status(
    pci: *mut c_void,
    io: &mut LockedGpuRegisters,
    queues: &mut R620LinkedQueues,
    memory: &mut LinuxR620Queue<'_>,
    frame: &mut [u8],
) -> Result<(), NvStatus> {
    use gsp_transport::{R620Incoming, R620UnloadMessage};
    queues.service_unload_message(io, memory, frame, |incoming, disposition| {
        log_r620_incoming(pci, incoming);
        if let (R620UnloadMessage::NeedsHost, R620Incoming::Gmc(header, _)) = (disposition, incoming) {
            unsafe {
                let kind = u32::from(nv_rs_core::gpu::gsp_rpc::NVDM_TYPE_GMCAPI);
                nv_rs_bringup_note(pci, NOTE_GSP_UNHANDLED_KIND, kind);
                nv_rs_bringup_note(pci, NOTE_GSP_UNHANDLED_ID, header.command_id());
            }
        }
    })
}

/// Attaches the DMA owner before any firmware command can publish an address.
fn attach_r620_owner(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    raw: NonNull<R620PreparedDma>,
) -> Result<(), i32> {
    let owner = SoftwareOwner { allocation: raw.cast(), operations: &R620_OWNER_OPS };
    match unsafe { lease.install_software(guard, owner) } {
        Ok(()) => Ok(()),
        Err((status, _)) => {
            let _ = unsafe { R620PreparedDma::close_unpublished(raw) };
            Err(status)
        }
    }
}

/// `kgspWaitForGfwBootOk_TU102` for an Ada GPU (`gsp_boot::wait_for_gfw_boot_complete`):
/// the GSP falcon must halt and GFW_BOOT report completion within 2.05 s before anything
/// of the R620 boot touches the GPU. Polls every 100 us with the register lock held, as
/// stock holds the GPU lock through `kgspInitRm`. Notes the progress byte (all ones if
/// unreadable) and the wait in microseconds (bit 31: the falcon never halted).
#[cfg(not(nv_rs_edu_guest))]
fn wait_for_r620_ada_gfw_boot(lease: &GpuLease) -> Result<(), i32> {
    use nv_rs_core::gpu::gsp_boot::{wait_for_gfw_boot_complete, GFW_BOOT_COMPLETION_TIMEOUT_US};
    let pci = lease.pci_token();
    let mut regs = unsafe { lease.lock_register_io() }?;
    let start = LinuxClock.monotonic_ns();
    let elapsed_us = || LinuxClock.monotonic_ns().saturating_sub(start) / 1000;
    let seen = wait_for_gfw_boot_complete(&mut regs, || {
        if elapsed_us() >= GFW_BOOT_COMPLETION_TIMEOUT_US {
            return false;
        }
        unsafe { nv_rs_os_sleep_us(100) };
        true
    })
    .map_err(status_errno)?;
    drop(regs);
    let waited = u32::try_from(elapsed_us()).unwrap_or(u32::MAX >> 1) & (u32::MAX >> 1);
    unsafe {
        nv_rs_bringup_note(pci, NOTE_GSP_ADA_GFW_BOOT, seen.progress.unwrap_or(u32::MAX));
        nv_rs_bringup_note(pci, NOTE_GSP_ADA_GFW_WAIT_US, waited | (u32::from(!seen.halted) << 31));
    }
    seen.status().map_err(status_errno)
}

/// Exercise the actual Linux DMA preparation for a 620 firmware image. GPU
/// startup is gated separately until the boot binary and LibOS handoff are ready.
#[inline(never)]
fn prepare_r620_firmware_dma(
    lease: &GpuLease,
    boot_id: BootId,
    bytes: &[u8],
    bindata: &[u8],
) -> Result<NonNull<R620PreparedDma>, i32> {
    let pci = lease.pci_token();
    let fw = gsp_image::GspFirmware::parse(bytes).map_err(|_| -22)?;
    if !fw.validate_version(gsp_image::expected_fw_version(GspAbiVersion::R620)) {
        return Err(-22);
    }
    let image = fw.fwimage().ok_or(-22)?;
    let signature = fw
        .signature_for(&boot_id.profile().ok_or(-95)?, false)
        .ok_or(-22)?;
    let layout = GspRadix3Layout::compute(image.len() as u64).ok_or(-22)?;
    if image.len().div_ceil(GSP_IMAGE_DMA_CHUNK) > GSP_IMAGE_DMA_SEGMENTS {
        return Err(-7);
    }
    // The Ada preflight reads what VBIOS devinit writes (usable FB, fuses, the PROM),
    // and the GPU may just have been reset (FLR before the module loads).
    #[cfg(not(nv_rs_edu_guest))]
    if boot_id.arch_family() == Some(ArchFamily::Ada) {
        wait_for_r620_ada_gfw_boot(lease)?;
    }
    let mut raw = R620PreparedDma::allocate(pci)?;
    let owner = unsafe { raw.as_mut() };
    let staged = stage_r620_image(owner, image, signature, layout).and_then(|()| {
        unsafe { nv_rs_bringup_note(pci, NOTE_GSP_IMAGE_DMA, layout.num_pages as u32) };
        let bindata_layout = GspRadix3Layout::compute(bindata.len() as u64).ok_or(-22)?;
        stage_r620_radix(&mut owner.dma, &mut owner.bindata, bindata, bindata_layout)?;
        unsafe { nv_rs_bringup_note(pci, NOTE_GSP_BINDATA_DMA, bindata_layout.num_pages as u32) };
        stage_r620_boot_assets(
            lease,
            boot_id,
            owner,
            image.len() as u64,
            signature.len().next_multiple_of(256) as u64,
        )
    });
    match staged {
        Ok(()) => Ok(raw),
        Err(err) => {
            let _ = unsafe { R620PreparedDma::close_unpublished(raw) };
            Err(err)
        }
    }
}

#[inline(never)]
fn stage_r620_image(
    owner: &mut R620PreparedDma,
    image: &[u8],
    signature: &[u8],
    layout: GspRadix3Layout,
) -> Result<(), i32> {
    let dma = &mut owner.dma;
    stage_r620_radix(dma, &mut owner.image, image, layout)?;
    let sig = owner.signature.insert(DmaBuffer::allocate(dma, signature.len().next_multiple_of(256) as u64)?);
    unsafe { dma.write_backing(&sig.backing, 0, signature) }.map_err(|err| err.0)?;
    dma.flush_backing(&sig.backing).map_err(|err| err.0)
}

#[inline(never)]
fn stage_r620_radix(
    dma: &mut LinuxDma,
    target: &mut R620RadixDma,
    image: &[u8],
    layout: GspRadix3Layout,
) -> Result<(), i32> {
    let table_bytes = layout.pt_bytes as usize;
    let count = image.len().div_ceil(GSP_IMAGE_DMA_CHUNK);
    if count > GSP_IMAGE_DMA_SEGMENTS {
        return Err(-7);
    }
    let total = table_bytes + count * mem::size_of::<(u64, u64)>();
    let scratch = NonNull::new(unsafe { nv_rs_clock_store_alloc(total) }.cast::<u8>()).ok_or(-12)?;
    let result = unsafe {
        // kvzalloc storage and the page-sized table region align the tuple
        // array. Zeroed tuples and the table workspace are valid and disjoint.
        let tables = core::slice::from_raw_parts_mut(scratch.as_ptr(), table_bytes);
        let segments = core::slice::from_raw_parts_mut(
            scratch.as_ptr().add(table_bytes).cast::<(u64, u64)>(), count,
        );
        stage_firmware_dma(dma, target, image, layout, tables, segments)
    };
    let _ = unsafe { nv_rs_clock_store_free(scratch.as_ptr().cast()) };
    if result.is_ok() {
        target.bytes = image.len() as u64;
    }
    result
}

#[inline(never)]
fn stage_r620_ada_wpr(
    lease: &GpuLease,
    dma: &mut LinuxDma,
    firmware: &AdaWprFirmware<'_>,
) -> Result<(DmaBuffer, u64), i32> {
    let mut regs = unsafe { lease.lock_register_io() }?;
    let bounds = read_ada_framebuffer_bounds(&mut regs).map_err(status_errno)?;
    unsafe {
        nv_rs_bringup_note(
            lease.pci_token(),
            NOTE_GSP_ADA_USABLE_FB_MB,
            (bounds.usable_bytes >> 20) as u32,
        );
        if let Some((low, _)) = bounds.mmu_lock {
            nv_rs_bringup_note(
                lease.pci_token(),
                NOTE_GSP_ADA_MMU_LOCK_START_PAGE,
                (low >> 12) as u32,
            );
        }
    }
    let vga = read_ada_vga_workspace(&mut regs).map_err(status_errno)?;
    drop(regs);
    if let Some(vga) = vga {
        unsafe {
            nv_rs_bringup_note(
                lease.pci_token(),
                NOTE_GSP_ADA_VGA_WORKSPACE_PAGE,
                (vga >> 12) as u32,
            );
        }
    }
    // R620 defaults for the Ada PF HAL: zero PMU reservation and paging,
    // support for the Ada scrubber, and boot-time clock boost enabled.
    let policy = AdaWprPolicy {
        pmu_non_wpr_bytes: 0,
        scrubber_supported: true,
        boost_clocks: true,
        paging_config: 0,
    };
    let layout = init_ada_r620_wpr(bounds, vga, firmware, &policy);
    let meta = layout.as_ref().ok_or(-22)?;
    let buffer = DmaBuffer::allocate(dma, GSP_WPR_META_DMA_BYTES)?;
    if let Err(err) = write_r620_wpr_and_verify(dma, &buffer, meta) {
        buffer.release(dma);
        return Err(err);
    }
    unsafe {
        nv_rs_bringup_note(
            lease.pci_token(),
            NOTE_GSP_ADA_FRTS_PAGE,
            (meta.frts_offset >> 12) as u32,
        );
    }
    Ok((buffer, meta.frts_offset))
}

#[inline(never)]
fn write_r620_wpr_and_verify(
    dma: &mut LinuxDma,
    buffer: &DmaBuffer,
    meta: &GspFwWprMeta,
) -> Result<(), i32> {
    const META_BYTES: usize = 256;
    let scratch = NonNull::new(unsafe { nv_rs_clock_store_alloc(2 * META_BYTES) }.cast::<u8>())
        .ok_or(-12)?;
    let bytes = unsafe { core::slice::from_raw_parts_mut(scratch.as_ptr(), 2 * META_BYTES) };
    let (expected, observed) = bytes.split_at_mut(META_BYTES);
    let result = (|| {
        meta.write_le_bytes(expected).ok_or(-22)?;
        // The CPU exclusively owns this backing throughout preflight.
        unsafe { dma.write_backing(&buffer.backing, 0, expected) }.map_err(|err| err.0)?;
        dma.flush_backing(&buffer.backing).map_err(|err| err.0)?;
        unsafe { dma.read_backing(&buffer.backing, 0, observed) }.map_err(|err| err.0)?;
        for (&expected, &observed) in expected.iter().zip(observed.iter()) {
            if core::hint::black_box(expected) != observed {
                return Err(-5);
            }
        }
        Ok(())
    })();
    let _ = unsafe { nv_rs_clock_store_free(scratch.as_ptr().cast()) };
    result
}

#[inline(never)]
fn stage_r620_ada_fwsec(
    lease: &GpuLease,
    dma: &mut LinuxDma,
    frts_offset: u64,
    buffer_out: &mut Option<DmaBuffer>,
    descriptor_out: &mut Option<AdaFwsecDma>,
    secure_boot_out: &mut Option<(DmaBuffer, AdaFwsecDma)>,
) -> Result<u32, i32> {
    let scratch_bytes = 2 * ADA_PROM_BYTES;
    let scratch = NonNull::new(unsafe { nv_rs_clock_store_alloc(scratch_bytes) }.cast::<u8>())
        .ok_or(-12)?;
    let result = (|| {
        let bytes = unsafe { core::slice::from_raw_parts_mut(scratch.as_ptr(), scratch_bytes) };
        let (prom, image) = bytes.split_at_mut(ADA_PROM_BYTES);
        let (fw, fuse_version) = {
            let mut regs = unsafe { lease.lock_register_io() }?;
            let mut clock = LinuxClock;
            let start = clock.monotonic_ns();
            capture_ada_fwsec(&mut regs, prom, || {
                // Limit the EEPROM grant wait independently of PROM capture.
                unsafe { nv_rs_os_busy_us(10) };
                clock.monotonic_ns().saturating_sub(start) < 4_000_000_000
            })
            .map_err(|error| match error {
                FwsecPrepareError::GrantTimeout => -110,
                FwsecPrepareError::Register(status) => status_errno(status),
                FwsecPrepareError::InvalidCaptureSize
                | FwsecPrepareError::InvalidVbios
                | FwsecPrepareError::InvalidFrtsImage => -22,
            })?
        };
        let mut stage = |command| {
            fw.stage(image, command, fuse_version).ok_or(-22)?;
            let image_bytes = fw.image.len();
            let buffer = DmaBuffer::allocate(dma, image_bytes.next_multiple_of(4096) as u64)?;
            let staged = unsafe { dma.write_backing(&buffer.backing, 0, &image[..image_bytes]) }
                .and_then(|()| dma.flush_backing(&buffer.backing))
                .map_err(|err| err.0)
                .and_then(|()| {
                    AdaFwsecDma::from_staged_command(&fw, buffer.mapping.address, command)
                        .map_err(status_errno)
                });
            match staged {
                Ok(descriptor) => Ok((buffer, descriptor)),
                Err(err) => {
                    buffer.release(dma);
                    Err(err)
                }
            }
        };
        let (buffer, descriptor) = stage(FwsecCommand::Frts { offset: frts_offset })?;
        // The owner cleans up FRTS too if the second staging operation fails.
        *buffer_out = Some(buffer);
        *descriptor_out = Some(descriptor);
        *secure_boot_out = Some(stage(FwsecCommand::SecureBoot)?);
        Ok(fw.image.len() as u32)
    })();
    let _ = unsafe { nv_rs_clock_store_free(scratch.as_ptr().cast()) };
    result
}

#[inline(never)]
fn encode_r620_linux_system_info(
    lease: &GpuLease,
    notify_op_dma: u64,
    out: &mut [u8],
) -> Result<usize, i32> {
    let identity = lease.pci_identity()?;
    if identity.is_virtfn {
        return Err(-95);
    }
    let mut raw = LinuxGspPciInfo::default();
    let status = unsafe { nv_rs_pci_gsp_info(lease.pci_token(), &mut raw) };
    if status != 0 {
        return Err(status);
    }
    let pci = R620PciInfo::from_linux_bars(raw.pci_identity, raw.bars, identity.domain_bus_device())
        .ok_or(-22)?;
    encode_r620_linux_pf(pci, &raw, notify_op_dma, out)
}

#[inline(never)]
fn encode_r620_linux_pf(
    pci: R620PciInfo,
    raw: &LinuxGspPciInfo,
    notify_op_dma: u64,
    out: &mut [u8],
) -> Result<usize, i32> {
    // This is the base PF payload. Optional platform and virtualization
    // services must supply their own state before those paths can be enabled.
    let info = R620SystemInfo {
        pci,
        pci_config_mirror: [nv_rs_core::gpu::registers::PCFG_BASE, 0x1000],
        chipset_l1ss: 0,
        pcie_control_and_link: [0, raw.pcie_device_control2, raw.pcie_link_cap],
        pcie_atomics: 0,
        pcie_atomic_completer: 0,
        notify_op_dma,
        console_bytes: 0,
        max_user_va: raw.max_user_va,
        host_page_bytes: raw.host_page_bytes,
        timeout_us: [1_800_000, 4_000_000, 30_000_000],
        hypervisor_and_virtual_config: [0, 0],
        vf_count_and_offset: [0, 0],
        vf_bar_addresses: [0; 3],
        timer_offset_ns: 0,
        grid_build_csp: 0,
        flags: [0, 0, 1 << 8, 0], // Unix default channel interleaving
        driver_changelist: 0,
    };
    info.encode_linux_x86_64(out).map_err(status_errno)
}

#[inline(never)]
fn stage_r620_boot_assets(
    lease: &GpuLease,
    boot_id: BootId,
    owner: &mut R620PreparedDma,
    firmware_bytes: u64,
    signature_bytes: u64,
) -> Result<(), i32> {
    let pci = lease.pci_token();
    let dma = &mut owner.dma;
    let ada = boot_id.arch_family() == Some(ArchFamily::Ada);
    stage_r620_queue_dma(dma, &mut owner.queues, owner.bindata.args(), ada)?;
    unsafe { nv_rs_bringup_note(pci, NOTE_GSP_QUEUE_DMA, R620BootQueues::PAGE_COUNT as u32) };
    if ada {
        stage_ada_sysmem_flush(dma, &mut owner.sysmem_flush)?;
        let notify_op = owner.queues.notify_op.as_ref().ok_or(-5)?;
        owner.system_info_bytes =
            encode_r620_linux_system_info(lease, notify_op.mapping.address, &mut owner.system_info)?;
        let (boot, descriptor, boot_bytes) = stage_ada_boot_dma(pci, dma)?;
        let boot = owner.boot.insert(boot);
        owner.app_version = descriptor.app_version;
        unsafe { nv_rs_bringup_note(pci, NOTE_GSP_BOOT_DMA, boot_bytes) };
        stage_ada_sec2_images(lease, dma, &mut owner.sec2, &mut owner.scrubber)?;
        let firmware = AdaWprFirmware {
            radix3_dma: owner.image.root.as_ref().ok_or(-5)?.mapping.address,
            firmware_bytes,
            bootloader_dma: boot.mapping.address,
            bootloader_bytes: u64::from(boot_bytes),
            bootloader: &descriptor,
            signature_dma: owner.signature.as_ref().ok_or(-5)?.mapping.address,
            signature_bytes,
        };
        let (wpr, frts_offset) = stage_r620_ada_wpr(lease, dma, &firmware)?;
        owner.wpr = Some(wpr);
        let bytes = stage_r620_ada_fwsec(
            lease, dma, frts_offset, &mut owner.fwsec, &mut owner.fwsec_descriptor,
            &mut owner.fwsec_sb,
        )?;
        unsafe { nv_rs_bringup_note(pci, NOTE_GSP_ADA_FWSEC_DMA, bytes) };
    }
    Ok(())
}

fn stage_ada_sysmem_flush(dma: &mut LinuxDma, target: &mut Option<DmaBuffer>) -> Result<(), i32> {
    let buffer = target.insert(DmaBuffer::allocate(dma, R620BootQueues::PAGE_BYTES as u64)?);
    dma.flush_backing(&buffer.backing).map_err(|err| err.0)
}

#[inline(never)]
fn stage_firmware_dma(
    dma: &mut LinuxDma,
    target: &mut R620RadixDma,
    image: &[u8],
    layout: GspRadix3Layout,
    tables: &mut [u8],
    segments: &mut [(u64, u64)],
) -> Result<(), i32> {
    for ((part, slot), segment) in image
        .chunks(GSP_IMAGE_DMA_CHUNK)
        .zip(&mut target.parts)
        .zip(segments.iter_mut())
    {
        let bytes = (part.len().div_ceil(4096) * 4096) as u64;
        let buffer = slot.write(DmaBuffer::allocate(dma, bytes)?);
        target.part_count += 1;
        *segment = (buffer.mapping.address, bytes);
        unsafe { dma.write_backing(&buffer.backing, 0, part) }.map_err(|err| err.0)?;
        dma.flush_backing(&buffer.backing).map_err(|err| err.0)?;
    }
    let table = target.root.insert(DmaBuffer::allocate(dma, layout.pt_bytes)?);
    layout
        .write_zeroed_tables(table.mapping.address, segments, tables)
        .ok_or(-22)?;
    unsafe { dma.write_backing(&table.backing, 0, tables) }.map_err(|err| err.0)?;
    dma.flush_backing(&table.backing).map_err(|err| err.0)
}

/// Validate and stage the Ada production bootloader in its own allocation.
#[inline(never)]
fn stage_ada_boot_dma(
    pci: *mut c_void,
    dma: &mut LinuxDma,
) -> Result<(DmaBuffer, gsp_image::AdaBootDescriptor, u32), i32> {
    let image =
        unsafe { LoadedGspFirmware::request_named(pci, b"nvidia/620.70.06/gsp_ad102_boot.bin\0") }?;
    let desc = unsafe {
        LoadedGspFirmware::request_named(pci, b"nvidia/620.70.06/gsp_ad102_boot.desc\0")
    }?;
    let image = image.bytes();
    let descriptor = gsp_image::AdaBootDescriptor::parse(desc.bytes(), image).ok_or(-22)?;
    let buffer = DmaBuffer::allocate(dma, image.len().next_multiple_of(4096) as u64)?;
    // The address is not visible to the device during preflight.
    let status = unsafe { dma.write_backing(&buffer.backing, 0, image) }
        .and_then(|()| dma.flush_backing(&buffer.backing))
        .map_err(|err| err.0);
    if let Err(err) = status {
        buffer.release(dma);
        return Err(err);
    }
    Ok((buffer, descriptor, image.len() as u32))
}

#[inline(never)]
fn release_ada_sec2_booters(
    dma: &mut LinuxDma,
    buffers: &mut [Option<(DmaBuffer, gsp_image::AdaSec2Dma)>; 2],
) {
    for slot in buffers {
        if let Some((buffer, _)) = slot.take() {
            buffer.release(dma);
        }
    }
}

/// Stage the production SEC2 Booter Load, Booter Unload and scrubber images.
#[inline(never)]
fn stage_ada_sec2_images(
    lease: &GpuLease,
    dma: &mut LinuxDma,
    buffers: &mut [Option<(DmaBuffer, gsp_image::AdaSec2Dma)>; 2],
    scrubber: &mut Option<(DmaBuffer, gsp_image::AdaSec2Dma)>,
) -> Result<(), i32> {
    let pci = lease.pci_token();
    for ((image, desc, signatures), slot) in [
        (
            b"nvidia/620.70.06/gsp_ad102_sec2_load.bin\0".as_slice(),
            b"nvidia/620.70.06/gsp_ad102_sec2_load.desc\0".as_slice(),
            b"nvidia/620.70.06/gsp_ad102_sec2_load.sig\0".as_slice(),
        ),
        (
            b"nvidia/620.70.06/gsp_ad102_sec2_unload.bin\0".as_slice(),
            b"nvidia/620.70.06/gsp_ad102_sec2_unload.desc\0".as_slice(),
            b"nvidia/620.70.06/gsp_ad102_sec2_unload.sig\0".as_slice(),
        ),
        (
            b"nvidia/620.70.06/gsp_ad102_sec2_scrub.bin\0".as_slice(),
            b"nvidia/620.70.06/gsp_ad102_sec2_scrub.desc\0".as_slice(),
            b"nvidia/620.70.06/gsp_ad102_sec2_scrub.sig\0".as_slice(),
        ),
    ]
    .into_iter()
    .zip(buffers.iter_mut().chain(core::iter::once(scrubber)))
    {
        let image = unsafe { LoadedGspFirmware::request_named(pci, image) }?;
        let desc = unsafe { LoadedGspFirmware::request_named(pci, desc) }?;
        let signatures = unsafe { LoadedGspFirmware::request_named(pci, signatures) }?;
        stage_ada_sec2_image(dma, slot, image.bytes(), desc.bytes(), signatures.bytes(), |address| {
            let mut regs = unsafe { lease.lock_register_io() }?;
            regs.read32(address).map_err(status_errno)
        })?;
    }
    Ok(())
}

#[inline(never)]
fn stage_ada_sec2_image(
    dma: &mut LinuxDma,
    slot: &mut Option<(DmaBuffer, gsp_image::AdaSec2Dma)>,
    image: &[u8],
    desc: &[u8],
    signatures: &[u8],
    read_fuse: impl FnOnce(u32) -> Result<u32, i32>,
) -> Result<(), i32> {
    let booter = gsp_image::AdaSec2Booter::parse(image, desc, signatures).ok_or(-22)?;
    let fuse = read_fuse(booter.fuse_register().ok_or(-22)?)?;
    let (offset, patch) = booter
        .signature_patch(u32::BITS - fuse.leading_zeros())
        .ok_or(-34)?;
    let buffer = DmaBuffer::allocate(dma, image.len().next_multiple_of(4096) as u64)?;
    let descriptor = match booter.staged_load(buffer.mapping.address) {
        Ok(descriptor) => descriptor,
        Err(status) => {
            buffer.release(dma);
            return Err(status_errno(status));
        }
    };
    let (buffer, _) = slot.insert((buffer, descriptor));
    unsafe {
        dma.write_backing(&buffer.backing, 0, image)
            .and_then(|()| dma.write_backing(&buffer.backing, offset as u64, patch))
    }
    .and_then(|()| dma.flush_backing(&buffer.backing))
    .map_err(|err| err.0)
}

// R620 _kgspInitLibosLoggingStructures registration order for LibOS3
// with release-build sizes. LOGINIT must precede the other regions.
const ADA_LIBOS_LOGS: [([u8; 8], u64); 8] = [
    (*b"LOGINIT\0", 0x10000),
    (*b"LOGINTR\0", 0x10000),
    (*b"LOGRM\0\0\0", 0x10000),
    (*b"LOGMNOC\0", 0x10000),
    (*b"LOGDBG\0\0", 0x10000),
    (*b"LOGROOT\0", 0x1000),
    (*b"LOGRMON\0", 0x1000),
    (*b"LOGKRNL\0", 0x10000),
];

struct R620QueueDma {
    shared: Option<DmaBuffer>,
    rm_args: Option<DmaBuffer>,
    libos_args: Option<DmaBuffer>,
    state_monitor: Option<DmaBuffer>,
    notify_op: Option<DmaBuffer>,
    logs: [Option<DmaBuffer>; ADA_LIBOS_LOGS.len()],
}

impl R620QueueDma {
    fn release(&mut self, dma: &mut LinuxDma) {
        for log in &mut self.logs {
            if let Some(buffer) = log.take() {
                buffer.release(dma);
            }
        }
        for slot in [
            &mut self.libos_args,
            &mut self.rm_args,
            &mut self.state_monitor,
            &mut self.notify_op,
            &mut self.shared,
        ] {
            if let Some(buffer) = slot.take() {
                buffer.release(dma);
            }
        }
    }
}

/// Coherent Linux backing for the R620 queues. The transport serializes
/// access and uses the hardware cursors to establish slot ownership.
struct LinuxR620Queue<'a> {
    dma: &'a mut LinuxDma,
    buffer: &'a DmaBuffer,
}

impl R620QueueMemory for LinuxR620Queue<'_> {
    fn read(&mut self, offset: usize, out: &mut [u8]) -> Result<(), NvStatus> {
        let end = offset.checked_add(out.len()).ok_or(NvStatus::INVALID_ARGUMENT)?;
        if offset < R620BootQueues::STATUS_OFFSET || end > R620BootQueues::DMA_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        self.dma
            .sync_for_cpu(&self.buffer.backing, &self.buffer.mapping, offset as u64, out.len() as u64)
            .map_err(|_| NvStatus(0xffff))?;
        // The firmware may still be publishing the status header. Read its
        // words separately. The linker validates the resulting snapshot.
        if offset == R620BootQueues::STATUS_OFFSET && out.len() == 32 {
            for (index, word) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *word = unsafe {
                    self.dma.read_shared_word(
                        &self.buffer.backing,
                        &self.buffer.mapping,
                        (offset + index * 4) as u64,
                    )
                }
                .map_err(|_| NvStatus(0xffff))?
                .to_le_bytes();
            }
            return Ok(());
        }
        // Other reads cover firmware-published entries owned by the host.
        unsafe { self.dma.read_backing(&self.buffer.backing, offset as u64, out) }
            .map_err(|_| NvStatus(0xffff))
    }

    fn write(&mut self, offset: usize, source: &[u8]) -> Result<(), NvStatus> {
        let end = offset.checked_add(source.len()).ok_or(NvStatus::INVALID_ARGUMENT)?;
        let command = offset >= R620BootQueues::COMMAND_OFFSET + R620BootQueues::PAGE_BYTES
            && end <= R620BootQueues::STATUS_OFFSET;
        let status_magic = offset >= R620BootQueues::STATUS_OFFSET + 32
            && end <= R620BootQueues::DMA_BYTES
            && source == nv_rs_core::gpu::gsp_rpc::MCTP_MAGIC_SEEN.to_le_bytes();
        if !command && !status_magic {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        unsafe { self.dma.write_backing(&self.buffer.backing, offset as u64, source) }
            .map_err(|_| NvStatus(0xffff))?;
        self.dma
            .sync_for_device(&self.buffer.backing, &self.buffer.mapping, offset as u64, source.len() as u64)
            .map_err(|_| NvStatus(0xffff))
    }
}

#[cfg(nv_rs_edu_guest)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum GuestAdaRun {
    DmaFailure,
    SuspendDoorbellFailure,
    SuspendTimeout,
    PublishIdentity,
}

#[cfg(nv_rs_edu_guest)]
fn guest_r620_pci_info(pci: *mut c_void, info: &mut LinuxGspPciInfo) -> Result<(), i32> {
    let status = unsafe { nv_rs_pci_gsp_info(pci, info) };
    if status != 0 || info.pci_identity[0] != 0x11e8_1234 || info.bars[0] == 0
        || info.host_page_bytes != 4096 || info.max_user_va < (1 << 32)
    {
        return Err(-5);
    }
    Ok(())
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn test_r620_publish_identity(pci: *mut c_void) -> Result<(), i32> {
    let lease = unsafe { crate::gpu_registry::acquire_pci(pci) }?;
    let mut info = LinuxGspPciInfo::default();
    guest_r620_pci_info(pci, &mut info)?;
    let mut guard = unsafe { lease.lock_register_io() }?;
    let mut owner = R620PreparedDma::allocate(pci)?;
    attach_r620_owner(&lease, &mut guard, owner)?;
    #[cfg(nv_rs_edu_r620_image)]
    {
        let fw = gsp_image::GspFirmware::parse(include_bytes!(env!("NV_RS_R620_TEST_IMAGE")))
            .map_err(|_| -22)?;
        let boot = lease.boot()?;
        let profile = BootId::decode(boot.boot0, boot.boot42).profile().ok_or(-95)?;
        let image = fw.fwimage().ok_or(-22)?;
        let signature = fw.signature_for(&profile, false).ok_or(-22)?;
        let layout = GspRadix3Layout::compute(image.len() as u64).ok_or(-22)?;
        if image.len() <= 8 * 1024 * 1024
            || !fw.validate_version(gsp_image::expected_fw_version(GspAbiVersion::R620))
        {
            return Err(-22);
        }
        stage_r620_image(unsafe { owner.as_mut() }, image, signature, layout)?;
        unsafe { nv_rs_bringup_note(pci, NOTE_GSP_IMAGE_DMA, layout.num_pages as u32) };
    }
    #[cfg(nv_rs_edu_r620_bindata)]
    {
        let bindata = include_bytes!(env!("NV_RS_R620_TEST_BINDATA")).as_slice();
        let layout = GspRadix3Layout::compute(bindata.len() as u64).ok_or(-22)?;
        let owner = unsafe { owner.as_mut() };
        stage_r620_radix(&mut owner.dma, &mut owner.bindata, bindata, layout)?;
        unsafe { nv_rs_bringup_note(pci, NOTE_GSP_BINDATA_DMA, layout.num_pages as u32) };
    }
    let result = test_r620_init_exchange(
        unsafe { owner.as_mut() }, &info, GuestAdaRun::PublishIdentity,
    );
    // Firmware MMIO is modeled by a private register adapter. The EDU device
    // never learns these physical addresses and can never consume the buffers.
    unsafe { owner.as_mut() }.dma_exposed = false;
    result
}

#[cfg(nv_rs_edu_guest)]
pub(crate) unsafe fn test_r620_queue_dma(lease: &GpuLease) -> Result<(), i32> {
    unsafe {
        let pci = lease.pci_token();
        let mut pci_info = LinuxGspPciInfo::default();
        guest_r620_pci_info(pci, &mut pci_info)?;
        let mut guard = lease.lock_register_io()?;
        for run in [GuestAdaRun::DmaFailure, GuestAdaRun::SuspendDoorbellFailure, GuestAdaRun::SuspendTimeout] {
            let fail_after_dma = run == GuestAdaRun::DmaFailure;
            let prepared = R620PreparedDma::allocate(pci)?;
            attach_r620_owner(lease, &mut guard, prepared)?;
            let stored = lease.software_allocation(&mut guard, &R620_OWNER_OPS)?
                .cast::<R620PreparedDma>();
            if stored != prepared {
                return Err(-5);
            }
            let result = test_r620_init_exchange(
                &mut *stored.as_ptr(), &pci_info, run,
            );
            let close = lease.close_software(&mut guard, &R620_OWNER_OPS);
            if close != Err(-16) {
                return result.and(close).and(Err(-5));
            }
            // The fake register adapter never gives QEMU's PCI device the
            // firmware DMA addresses, including on the injected failure.
            let mut retained = lease.software_allocation(&mut guard, &R620_OWNER_OPS)?
                .cast::<R620PreparedDma>();
            if retained != stored || retained.as_ref().linked.is_some() == fail_after_dma {
                return Err(-5);
            }
            let close = if fail_after_dma {
                if retire_stopped_r620(lease, &mut guard) != Err(-16) {
                    return Err(-5);
                }
                // This failure involved only fake MMIO, so the EDU function
                // never learned a firmware DMA address.
                retained.as_mut().dma_exposed = false;
                lease.close_software(&mut guard, &R620_OWNER_OPS)
            } else {
                if retained.as_mut().confirm_stopped_dma(|| Err(-110)) != Err(-110)
                    || lease.close_software(&mut guard, &R620_OWNER_OPS) != Err(-16)
                {
                    return Err(-5);
                }
                // Exercise the PCI adapter against real guest config space.
                let status = nv_rs_pci_bus_master(pci, true);
                if status != 0 {
                    return Err(status);
                }
                retire_stopped_r620(lease, &mut guard)
            };
            result.and(close)?;
            if lease.software_allocation(&mut guard, &R620_OWNER_OPS) != Err(-2) {
                return Err(-5);
            }
        }
        Ok(())
    }
}

#[cfg(nv_rs_edu_guest)]
#[inline(never)]
fn stage_guest_ada_images(owner: &mut R620PreparedDma) -> Result<(), i32> {
    use nv_rs_core::gpu::fwsec_vbios::FwsecV3;

    const FWSEC_IMAGE: [u8; 768] = [0; 768];
    const BOOTER_IMAGE: [u8; 1024] = [0; 1024];
    const SIGNATURE: [u8; 384] = [0; 384];
    let fwsec = FwsecV3 {
        image: &FWSEC_IMAGE, signatures: &SIGNATURE, imem_size: 256, imem_phys: 0,
        imem_virt: 256, dmem_size: 512, dmem_phys: 0, signature_dmem_offset: 0,
        interface_offset: 0, engine_mask: 4, ucode_id: 9, signature_count: 1,
        signature_versions: 1,
    };
    let fw = owner.fwsec.insert(DmaBuffer::allocate(&mut owner.dma, 4096)?);
    owner.fwsec_descriptor = Some(
        AdaFwsecDma::from_staged(&fwsec, fw.mapping.address, 0x100000).map_err(status_errno)?,
    );
    let buffer = DmaBuffer::allocate(&mut owner.dma, 4096)?;
    match AdaFwsecDma::from_staged_command(&fwsec, buffer.mapping.address, FwsecCommand::SecureBoot) {
        Ok(descriptor) => owner.fwsec_sb = Some((buffer, descriptor)),
        Err(status) => {
            buffer.release(&mut owner.dma);
            return Err(status_errno(status));
        }
    }
    let mut metadata = [0; 60];
    for (out, value) in metadata.as_chunks_mut::<4>().0.iter_mut()
        .zip([0u32, 256, 512, 512, 1, 256, 256, 256, 0, 528, 0, 1, 1, 3, 1])
    {
        *out = value.to_le_bytes();
    }
    for slot in &mut owner.sec2 {
        stage_ada_sec2_image(&mut owner.dma, slot, &BOOTER_IMAGE, &metadata, &SIGNATURE, |_| Ok(0))?;
    }
    #[cfg(not(nv_rs_edu_scrubber_asset))]
    stage_ada_sec2_image(
        &mut owner.dma, &mut owner.scrubber, &BOOTER_IMAGE, &metadata, &SIGNATURE, |_| Ok(0),
    )?;
    #[cfg(nv_rs_edu_scrubber_asset)]
    stage_guest_scrubber_asset(owner)?;
    owner.wpr = Some(DmaBuffer::allocate(&mut owner.dma, 4096)?);
    owner.app_version = 0x1234;
    Ok(())
}

#[cfg(all(nv_rs_edu_guest, nv_rs_edu_scrubber_asset))]
#[inline(never)]
fn stage_guest_scrubber_asset(owner: &mut R620PreparedDma) -> Result<(), i32> {
    let image = include_bytes!(concat!(env!("NV_RS_ADA_SCRUBBER_DIR"), "/gsp_ad102_sec2_scrub.bin"));
    let desc = include_bytes!(concat!(env!("NV_RS_ADA_SCRUBBER_DIR"), "/gsp_ad102_sec2_scrub.desc"));
    let signatures = include_bytes!(concat!(env!("NV_RS_ADA_SCRUBBER_DIR"), "/gsp_ad102_sec2_scrub.sig"));
    stage_ada_sec2_image(&mut owner.dma, &mut owner.scrubber, image, desc, signatures, |address| {
        if address != 0x0082_4170 {
            return Err(-22);
        }
        Ok(1)
    })?;
    let (buffer, _) = owner.scrubber.as_ref().ok_or(-5)?;
    let mut patch = [0; 384];
    unsafe { owner.dma.read_backing(&buffer.backing, 6656, &mut patch) }.map_err(|err| err.0)?;
    if patch.iter().zip(&signatures[..384]).any(|(&a, &b)| core::hint::black_box(a) != b) {
        return Err(-5);
    }
    Ok(())
}

#[cfg(nv_rs_edu_guest)]
#[inline(never)]
fn test_r620_init_exchange(
    owner: &mut R620PreparedDma,
    pci_info: &LinuxGspPciInfo,
    run: GuestAdaRun,
) -> Result<(), i32> {
    use nv_rs_core::gpu::{
        gsp_rpc::{
            gmcapi_cmd, pack_gmcapi_620, pack_message_620, unpack_gmcapi_620, unpack_message_620,
            AllocRootPayload, GmcApiHeader, RpcHeader, ALLOC_ROOT_PAYLOAD_BYTES, NVDM_TYPE_RM_RPC,
            MCTP_MAGIC_SEEN,
        },
        gsp_transport::R620Incoming,
    };

    struct FirmwareRegisters {
        state: u8,
        scrubber_started: bool,
        fail_after_dma: bool,
        fail_suspend_doorbell: bool,
        gsp_reset: u32,
        sec2_reset: u32,
        libos: u64,
        wpr: u64,
        flush_dma: u64,
        flush_hi: u32,
        flush_lo: u32,
    }
    impl RegisterIo for FirmwareRegisters {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(match (offset, self.state) {
                (0x100c40, 0) => self.flush_hi,
                (0x100c10, 0) => self.flush_lo,
                (0x1100f4 | 0x8400f4, _) => 1 << 31,
                (0x1103c0, _) => self.gsp_reset,
                (0x8403c0, _) => self.sec2_reset,
                (0x110624 | 0x110600 | 0x840624 | 0x840600 | 0x840040 | 0x840044, _) => 0,
                (0x110118 | 0x840118, _) => 2,
                (0x110100, state) => u32::from(matches!(state, 1 | 12)) << 4,
                (0x840100, state) => u32::from(matches!(state, 4 | 13)
                    || (state == 0 && self.scrubber_started)) << 4,
                (0x1180fc, 0) => u32::from(self.scrubber_started) * (3 << 29),
                (0x1438, 1) => 0,
                (0x1fa828, 0 | 13) => 0,
                (0x1fa828, 1 | 12) => 0x20,
                (0x1fa824, 1) => 0x1000,
                (0x111388, 5) => 0x80,
                (0x110c04, 6) => 0,
                (0x110c04, 8) => 1,
                (0x110c04, 15) => 2,
                (0x110c80, 7) => 1,
                (0x110c80, 14 | 16 | 17) => 4,
                (0x110040, 9) => 0,
                (0x110040, 10) => 1 << 31,
                (0x118128, 12) => 1,
                (0x118234, 12) => 0xff,
                (0x1454, 12) => 0,
                _ => return Err(NvStatus::INVALID_ARGUMENT),
            })
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            match (offset, value, self.state) {
                (0x100c40, high, 0) if high == (self.flush_dma >> 40) as u32 => self.flush_hi = high,
                (0x100c10, low, 0) if self.flush_hi == (self.flush_dma >> 40) as u32
                    && low == (self.flush_dma >> 8) as u32 => self.flush_lo = low,
                (0x1103c0, value, 0 | 1 | 10) => self.gsp_reset = value,
                (0x8403c0, value, 0 | 3 | 12) => self.sec2_reset = value,
                (0x840100, 2, 0) if !self.scrubber_started => {
                    if self.flush_lo != (self.flush_dma >> 8) as u32
                        || self.flush_hi != (self.flush_dma >> 40) as u32
                    {
                        return Err(NvStatus::INVALID_ARGUMENT);
                    }
                    self.scrubber_started = true;
                    if self.fail_after_dma {
                        return Err(NvStatus(0xffff));
                    }
                }
                (0x110100, 2, 0) if self.scrubber_started => self.state = 1,
                (0x111668, 0x111, 1)
                | (0x840100, 2, 3) | (0x110080, 0x1234, 4)
                | (0x110c84, 0, 5) | (0x110c00, 1, 6) | (0x110c84, 1, 7)
                | (0x110084, 0x197, 10)
                | (0x110100, 2, 11) | (0x840100, 2, 12) => self.state += 1,
                (0x110c00, 2, 8) => self.state = 14,
                (0x110c84, 2, 14) => self.state = 16,
                (0x110c84, 3, 16) => self.state = 17,
                (0x110c84, 4, 17) => self.state = 15,
                (0x110c00, 3, 15) => {
                    self.state = 9;
                    if self.fail_suspend_doorbell {
                        return Err(NvStatus(0xffff));
                    }
                }
                (0x110040, low, 2) if low == self.libos as u32 => {}
                (0x110044, high, 2) if high == (self.libos >> 32) as u32 => self.state = 3,
                (0x840040, low, 3) if low == self.wpr as u32 => {}
                (0x840044, high, 3) if high == (self.wpr >> 32) as u32 => {}
                (0x840040 | 0x840044, 0xff, 12) => {}
                (0x110084 | 0x110624 | 0x11010c | 0x110600 | 0x110110 | 0x110128
                | 0x110114 | 0x11011c | 0x110118 | 0x111210 | 0x11119c | 0x111198
                | 0x111180 | 0x110104, _, 0 | 11) => {}
                (0x840084 | 0x840624 | 0x84010c | 0x840600 | 0x840110 | 0x840128
                | 0x840114 | 0x84011c | 0x840118 | 0x841210 | 0x84119c | 0x841198
                | 0x841180 | 0x840104, _, 0 | 3 | 12) => {}
                _ => return Err(NvStatus::INVALID_ARGUMENT),
            }
            Ok(())
        }
    }

    stage_r620_queue_dma(&mut owner.dma, &mut owner.queues, owner.bindata.args(), true)?;
    stage_ada_sysmem_flush(&mut owner.dma, &mut owner.sysmem_flush)?;
    check_guest_libos_args(&mut owner.dma, &owner.queues)?;
    if let Some((root, bytes)) = owner.bindata.args() {
        let args = owner.queues.rm_args.as_ref().ok_or(-5)?;
        let mut record = [0; 16];
        unsafe { owner.dma.read_backing(&args.backing, 0x98, &mut record) }
            .map_err(|err| err.0)?;
        if record[..8] != root.to_le_bytes() || record[8..] != bytes.to_le_bytes() {
            return Err(-5);
        }
    }
    stage_guest_ada_images(owner)?;
    const CHIP_ID: u32 = 0x197;
    const POLL_LIMIT: u32 = 2;
    const FRAME_BYTES: usize = 16 * MSG_PAGE_BYTES;
    // Not the PCI-table name of the fixture id 0x28a0, so a PCI-name fallback is detectable.
    const NAME: &[u8] = b"NVIDIA GSP_INIT Fixture GPU";
    const NAME_BYTES: usize = NAME.len() + 1;
    const GID: [u8; 16] = [0xa5; 16];
    let scratch = NonNull::new(
        unsafe { nv_rs_clock_store_alloc(FRAME_BYTES) }.cast::<u8>(),
    ).ok_or(-12)?;
    let frame = unsafe {
        core::slice::from_raw_parts_mut(scratch.as_ptr(), FRAME_BYTES)
    };
    let result = (|| {
        let pci = R620PciInfo::from_linux_bars(pci_info.pci_identity, pci_info.bars, 0x100)
            .ok_or(-22)?;
        let notify_op_dma = owner.queues.notify_op.as_ref().ok_or(-5)?.mapping.address;
        owner.system_info_bytes =
            encode_r620_linux_pf(pci, pci_info, notify_op_dma, &mut owner.system_info)?;
        let shared = owner.queues.shared.as_ref().ok_or(-5)?;
        let status_header = [2u32, 0x80000, 4096, 127, 4096, 0, 0, 0];
        for (out, value) in frame.as_chunks_mut::<4>().0.iter_mut().zip(status_header) {
            *out = value.to_le_bytes();
        }
        let status = R620BootQueues::STATUS_OFFSET as u64;
        let status_slot = status + MSG_PAGE_BYTES as u64;
        unsafe { owner.dma.write_backing(&shared.backing, status, &frame[..32]) }
            .map_err(|err| err.0)?;
        const GID_OFFSET: usize = 24 + NAME_BYTES.next_multiple_of(8);
        let mut response = [0u8; GID_OFFSET + 32];
        response[..8].copy_from_slice(&0x1_2000_1010u64.to_le_bytes());
        response[8..16].copy_from_slice(&(8u64 << 30).to_le_bytes());
        response[16..24].copy_from_slice(&((NAME_BYTES as u64) << 32 | 0x3000_2000).to_le_bytes());
        for (dst, &src) in response[24..].iter_mut().zip(NAME) {
            *dst = core::hint::black_box(src);
        }
        response[GID_OFFSET..GID_OFFSET + 8].copy_from_slice(&0x10_3000_2002u64.to_le_bytes());
        response[GID_OFFSET + 8..GID_OFFSET + 24].copy_from_slice(&GID);
        response[GID_OFFSET + 24..].copy_from_slice(&0x1_0000_0004u64.to_le_bytes());
        let response_len = pack_gmcapi_620(
            frame,
            GmcApiHeader::response(gmcapi_cmd::GSP_INIT, response.len() as u32, 17, 0),
            &response,
        ).map_err(|_| -22)?;
        unsafe { owner.dma.write_backing(&shared.backing, status_slot, &frame[..response_len]) }
            .map_err(|err| err.0)?;

        let mut regs = FirmwareRegisters {
            state: 0,
            scrubber_started: false,
            fail_after_dma: run == GuestAdaRun::DmaFailure,
            fail_suspend_doorbell: run == GuestAdaRun::SuspendDoorbellFailure,
            gsp_reset: 0,
            sec2_reset: 0,
            libos: owner.queues.libos_args.as_ref().ok_or(-5)?.mapping.address,
            wpr: owner.wpr.as_ref().ok_or(-5)?.mapping.address,
            flush_dma: owner.sysmem_flush.as_ref().ok_or(-5)?.mapping.address,
            flush_hi: 0,
            flush_lo: 0,
        };
        let boot = owner.start_ada(&mut regs, frame, CHIP_ID, POLL_LIMIT, 17, || Ok(()), |_| false, |_| {}, |_, _| {});
        if run == GuestAdaRun::DmaFailure {
            if !matches!(boot, Err(-5)) || !regs.scrubber_started || !owner.dma_exposed
                || owner.start_error != Some(-5)
            {
                return Err(-5);
            }
            return Ok(());
        }
        let info = boot?;
        if info.framebuffer_bytes != Some(8 << 30) || regs.state != 8 {
            return Err(-5);
        }
        let queues = owner.linked.as_mut().ok_or(-5)?;
        let shared = owner.queues.shared.as_ref().ok_or(-5)?;
        let dma = &mut owner.dma;
        let system = &owner.system_info[..owner.system_info_bytes];
        let command_slot = (R620BootQueues::COMMAND_OFFSET + MSG_PAGE_BYTES) as u64;
        unsafe { dma.read_backing(&shared.backing, command_slot, &mut frame[..MSG_PAGE_BYTES]) }
            .map_err(|err| err.0)?;
        let (header, sent) = unpack_gmcapi_620(&frame[..MSG_PAGE_BYTES]).map_err(|_| -22)?;
        if header.command_id() != gmcapi_cmd::GSP_INIT || header.sequence != 17
            || sent.len() != system.len()
            || sent.iter().zip(system).any(|(&actual, &expected)| core::hint::black_box(actual) != expected)
        {
            return Err(-5);
        }
        let mut notify_dma = None;
        nv_rs_core::gpu::gsp_info::decode_nvkv(sent, |index, key, value| {
            if index == 0 && key == 0x1022 {
                let nv_rs_core::gpu::gsp_info::Value::U64(address) = value else {
                    return Err(NvStatus::INVALID_ARGUMENT);
                };
                notify_dma = Some(address);
            }
            Ok(())
        }).map_err(status_errno)?;
        if notify_dma != Some(notify_op_dma) {
            return Err(-5);
        }
        let mut payload = [0; ALLOC_ROOT_PAYLOAD_BYTES];
        AllocRootPayload::new(0x77, 42, b"guest-r620").encode(&mut payload).map_err(|_| -22)?;
        let matches_payload = |bytes: &[u8]| {
            bytes.len() == payload.len() && bytes.iter().zip(&payload)
                .all(|(&actual, &expected)| core::hint::black_box(actual) == expected)
        };
        let request = RpcHeader::request(func::ALLOC_ROOT, ALLOC_ROOT_PAYLOAD_BYTES as u32, 18, 0);
        let mut response = request;
        response.rpc_result = 0;
        let event = GmcApiHeader::request(gmcapi_cmd::GSP_RESUME_DONE, 8, 31, 0);
        let event_flags = 1u64.to_le_bytes();
        let event_bytes = pack_gmcapi_620(frame, event, &event_flags).map_err(|_| -22)?;
        unsafe { dma.write_backing(&shared.backing, status_slot + 2 * MSG_PAGE_BYTES as u64, &frame[..event_bytes]) }
            .map_err(|err| err.0)?;
        frame[..4].copy_from_slice(&MCTP_MAGIC_SEEN.to_le_bytes());
        unsafe { dma.write_backing(&shared.backing, status_slot + MSG_PAGE_BYTES as u64, &frame[..event_bytes]) }
            .map_err(|err| err.0)?;
        let (response_bytes, _) = pack_message_620(
            frame, NVDM_TYPE_RM_RPC, &response, &payload, false, None,
        ).map_err(|_| -22)?;
        unsafe { dma.write_backing(&shared.backing, status_slot + 3 * MSG_PAGE_BYTES as u64, &frame[..response_bytes]) }
            .map_err(|err| err.0)?;
        let mut memory = LinuxR620Queue { dma, buffer: shared };
        queues.submit_rm_rpc(&mut regs, &mut memory, frame, &request, &payload, || false)
            .map_err(status_errno)?;
        unsafe { dma.read_backing(&shared.backing, command_slot + MSG_PAGE_BYTES as u64, &mut frame[..MSG_PAGE_BYTES]) }
            .map_err(|err| err.0)?;
        let (kind, header, sent) = unpack_message_620(frame, false).map_err(|_| -22)?;
        if kind != NVDM_TYPE_RM_RPC || header != request || !matches_payload(sent) {
            return Err(-5);
        }
        let mut memory = LinuxR620Queue { dma, buffer: shared };
        let mut dispatched = false;
        let mut polls = [true, false].into_iter();
        let (header, received_bytes) = queues.wait_rm_reply(
            &mut regs, &mut memory, frame, &request,
            |_, incoming| {
                let R620Incoming::Gmc(header, bytes) = incoming else {
                    return Err(NvStatus::INVALID_ARGUMENT);
                };
                if dispatched || header != event || bytes != event_flags {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                dispatched = true;
                Ok(())
            },
            || polls.next().unwrap_or(false),
        ).map_err(status_errno)?;
        let received = MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES;
        if !dispatched || header != response || !matches_payload(&frame[received..received + received_bytes]) {
            return Err(-5);
        }
        if run == GuestAdaRun::PublishIdentity {
            return Ok(());
        }
        let stop_error = if run == GuestAdaRun::SuspendDoorbellFailure { -5 } else { -110 };
        // The suspend fails; the register model answers no WPR2 read in this state, so
        // the stock teardown after a failed suspend is skipped as for a GPU that no
        // longer answers, and the owner keeps the published suspend for the retry below.
        if owner.stop_ada(&mut regs, frame, 19, |_, _, _, _| Ok(()), || false, || false)
            != Err(stop_error)
            || owner.stop_phase != AdaStopPhase::SuspendIssued
            || !owner.dma_exposed
        {
            return Err(-5);
        }
        let shared = owner.queues.shared.as_ref().ok_or(-5)?;
        let dma = &mut owner.dma;
        unsafe { dma.read_backing(&shared.backing, command_slot + 2 * MSG_PAGE_BYTES as u64, &mut frame[..MSG_PAGE_BYTES]) }
            .map_err(|err| err.0)?;
        let (header, sent) = unpack_gmcapi_620(&frame[..MSG_PAGE_BYTES]).map_err(|_| -22)?;
        if header != GmcApiHeader::request(gmcapi_cmd::GSP_SUSPEND, 8, 19, 0)
            || sent != [0; 8]
        {
            return Err(-5);
        }
        let mut wait_once = [true].into_iter();
        let suspend_error = owner.stop_ada(&mut regs, frame, 19, |regs, _, _, _| {
            if regs.state != 9 {
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            regs.state = 10;
            Ok(())
        }, || wait_once.next().unwrap_or(false), || false)?;
        if suspend_error.is_some() {
            return Err(-5);
        }
        if regs.state != 13 || owner.stop_phase != AdaStopPhase::Stopped || !owner.dma_exposed {
            return Err(-5);
        }
        let name_matches = owner.identity.name().is_some_and(|name| {
            name.len() == NAME.len()
                && name.iter().zip(NAME).all(|(&actual, &expected)| {
                    core::hint::black_box(actual) == expected
                })
        });
        if !name_matches || owner.identity.gid() != Some(GID) {
            return Err(-5);
        }
        if owner.stop_ada(
            &mut regs, frame, 19, |_, _, _, _| Err(NvStatus::INVALID_ARGUMENT), || false, || false,
        ) != Ok(None)
        {
            return Err(-5);
        }
        Ok(())
    })();
    let _ = unsafe { nv_rs_clock_store_free(scratch.as_ptr().cast()) };
    result
}

/// Stage the CPU-owned queue header and cold-boot argument records. This
/// preflight never publishes queue addresses or advances a hardware pointer.
#[inline(never)]
fn stage_r620_queue_dma(
    dma: &mut LinuxDma,
    queues: &mut R620QueueDma,
    bindata: Option<(u64, u64)>,
    ada: bool,
) -> Result<(), i32> {
    let scratch_bytes = R620BootQueues::PTE_BYTES + R620BootQueues::RM_ARGS_BYTES;
    let scratch =
        NonNull::new(unsafe { nv_rs_clock_store_alloc(scratch_bytes) }.cast::<u8>())
            .ok_or(-12)?;
    let result = (|| {
        let shared = queues.shared.insert(DmaBuffer::allocate(dma, R620BootQueues::DMA_BYTES as u64)?);
        let rm_args =
            queues.rm_args.insert(DmaBuffer::allocate(dma, R620BootQueues::PAGE_BYTES as u64)?);
        let libos_args =
            queues.libos_args.insert(DmaBuffer::allocate(dma, R620BootQueues::PAGE_BYTES as u64)?);
        let state_monitor =
            queues.state_monitor.insert(DmaBuffer::allocate(dma, R620BootQueues::PAGE_BYTES as u64)?);
        if ada {
            // GSP writes notify operation completions to this zeroed surface.
            let notify_op =
                queues.notify_op.insert(DmaBuffer::allocate(dma, R620BootQueues::PAGE_BYTES as u64)?);
            dma.flush_backing(&notify_op.backing).map_err(|err| err.0)?;
        }
        let workspace = unsafe { core::slice::from_raw_parts_mut(scratch.as_ptr(), scratch_bytes) };
        let (table, args) = workspace.split_at_mut(R620BootQueues::PTE_BYTES);
        R620BootQueues::write_page_table(shared.mapping.address, table).ok_or(-22)?;
        let header = R620BootQueues::command_header();
        R620BootQueues::write_cold_rm_args(shared.mapping.address, true, 0, state_monitor.mapping.address, bindata, args)
            .ok_or(-22)?;
        unsafe {
            dma.write_backing(&shared.backing, 0, table)
                .map_err(|err| err.0)?;
            dma.write_backing(
                &shared.backing,
                R620BootQueues::COMMAND_OFFSET as u64,
                &header,
            )
            .map_err(|err| err.0)?;
            dma.write_backing(&rm_args.backing, 0, args)
                .map_err(|err| err.0)?;
        }
        stage_r620_libos_args(dma, libos_args, rm_args, &mut queues.logs, ada)?;
        dma.flush_backing(&shared.backing).map_err(|err| err.0)?;
        dma.flush_backing(&rm_args.backing).map_err(|err| err.0)?;
        dma.flush_backing(&state_monitor.backing).map_err(|err| err.0)?;
        let mut status = [0xff; 32];
        let mut queue = LinuxR620Queue { dma, buffer: shared };
        queue.read(R620BootQueues::STATUS_OFFSET, &mut status).map_err(status_errno)?;
        if status.iter().any(|&byte| byte != 0) {
            return Err(-5);
        }
        Ok(())
    })();
    let _ = unsafe { nv_rs_clock_store_free(scratch.as_ptr().cast()) };
    result
}

#[inline(never)]
fn stage_r620_libos_args(
    dma: &mut LinuxDma,
    libos: &DmaBuffer,
    rm: &DmaBuffer,
    logs: &mut [Option<DmaBuffer>; ADA_LIBOS_LOGS.len()],
    ada: bool,
) -> Result<(), i32> {
    let write_region = |dma: &mut LinuxDma, index: usize, tag, address, bytes| {
        let entry = LibosMemoryRegionInitArgument::new(
            tag, address, bytes, LibosMemoryRegionKind::Contiguous, LibosMemoryRegionLoc::Sysmem,
        ).to_le_bytes();
        unsafe { dma.write_backing(&libos.backing, (index * entry.len()) as u64, &entry) }
            .map_err(|err| err.0)
    };
    let mut index = 0;
    if ada {
        for (slot, (tag, bytes)) in logs.iter_mut().zip(ADA_LIBOS_LOGS) {
            let buffer = slot.insert(DmaBuffer::allocate(dma, bytes)?);
            let address = buffer.mapping.address;
            // The first qword is the zero producer cursor. Stock LibOS logs
            // carry their own device address in the qword immediately after it.
            unsafe { dma.write_backing(&buffer.backing, 8, &address.to_le_bytes()) }
                .map_err(|err| err.0)?;
            dma.flush_backing(&buffer.backing).map_err(|err| err.0)?;
            write_region(dma, index, tag, address, bytes)?;
            index += 1;
        }
    }
    write_region(dma, index, *b"RMARGS\0\0", rm.mapping.address, rm.mapping.bytes)?;
    dma.flush_backing(&libos.backing).map_err(|err| err.0)
}

#[cfg(nv_rs_edu_guest)]
#[inline(never)]
fn check_guest_libos_args(dma: &mut LinuxDma, queues: &R620QueueDma) -> Result<(), i32> {
    const TAGS: [u64; 9] = [
        0x004c_4f47_494e_4954, // LOGINIT
        0x004c_4f47_494e_5452, // LOGINTR
        0x0000_004c_4f47_524d, // LOGRM
        0x004c_4f47_4d4e_4f43, // LOGMNOC
        0x0000_4c4f_4744_4247, // LOGDBG
        0x004c_4f47_524f_4f54, // LOGROOT
        0x004c_4f47_524d_4f4e, // LOGRMON
        0x004c_4f47_4b52_4e4c, // LOGKRNL
        0x0000_524d_4152_4753, // RMARGS
    ];
    let args = queues.libos_args.as_ref().ok_or(-5)?;
    let rm_args = queues.rm_args.as_ref().ok_or(-5)?;
    let monitor = queues.state_monitor.as_ref().ok_or(-5)?;
    let notify_op = queues.notify_op.as_ref().ok_or(-5)?;
    let mut surface = [0xff; 24];
    unsafe { dma.read_backing(&notify_op.backing, 0, &mut surface) }.map_err(|err| err.0)?;
    if surface.iter().any(|&byte| core::hint::black_box(byte) != 0)
        || notify_op.mapping.bytes != R620BootQueues::PAGE_BYTES as u64
    {
        return Err(-5);
    }
    let mut region = [0; 16];
    unsafe { dma.read_backing(&rm_args.backing, 0x88, &mut region) }.map_err(|err| err.0)?;
    if region[..8] != monitor.mapping.address.to_le_bytes() || region[8..] != 4096u64.to_le_bytes() {
        return Err(-5);
    }
    for (index, tag) in TAGS.into_iter().enumerate() {
        let buffer = if index < queues.logs.len() {
            queues.logs[index].as_ref()
        } else {
            queues.rm_args.as_ref()
        }.ok_or(-5)?;
        let mut entry = [0; 32];
        unsafe { dma.read_backing(&args.backing, (index * entry.len()) as u64, &mut entry) }
            .map_err(|err| err.0)?;
        if entry[..8] != tag.to_le_bytes()
            || entry[8..16] != buffer.mapping.address.to_le_bytes()
            || entry[16..24] != buffer.mapping.bytes.to_le_bytes()
            || entry[24..] != [1, 1, 0, 0, 0, 0, 0, 0]
        {
            return Err(-5);
        }
        if index < queues.logs.len() {
            let mut header = [0; 16];
            unsafe { dma.read_backing(&buffer.backing, 0, &mut header) }.map_err(|err| err.0)?;
            if header[..8] != [0; 8] || header[8..] != buffer.mapping.address.to_le_bytes() {
                return Err(-5);
            }
        }
    }
    Ok(())
}

struct KernelSequencerHost<'a> {
    regs: &'a mut LockedGpuRegisters,
    reg_save_area: [u32; 8],
    dma: &'a mut LinuxDma,
    cmdq_dma: &'a DmaBuffer,
    msgq_dma: &'a DmaBuffer,
}

impl RegisterIo for KernelSequencerHost<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.regs.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.regs.write32(offset, value)
    }
    fn publish_cmdq(&mut self, ring: &[u8]) -> Result<(), NvStatus> {
        // Publish the payload before the caller rings the producer index.
        unsafe {
            self.dma
                .write_backing(&self.cmdq_dma.backing, 0, ring)
                .map_err(|_| NvStatus(0x40))?;
        }
        self.dma
            .flush_backing(&self.cmdq_dma.backing)
            .map_err(|_| NvStatus(0x40))
    }
    fn refresh_msgq(&mut self, ring: &mut [u8]) -> Result<(), NvStatus> {
        // Copy device-written messages into the CPU ring before decoding.
        unsafe {
            self.dma
                .read_backing(&self.msgq_dma.backing, 0, ring)
                .map_err(|_| NvStatus(0x40))
        }
    }
}

impl SequencerHost for KernelSequencerHost<'_> {
    fn delay_us(&mut self, us: u32) {
        unsafe { nv_rs_os_busy_us(us) };
    }
    fn store_reg(&mut self, index: u32, value: u32) -> Result<(), NvStatus> {
        let slot = self
            .reg_save_area
            .get_mut(index as usize)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        *slot = value;
        Ok(())
    }
    fn core_op(&mut self, _op: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

/// DMA-backed queue sync shared by the live and boot hosts.
struct GspQueueDma<'a> {
    dma: &'a mut LinuxDma,
    cmdq: &'a DmaBuffer,
    msgq: &'a DmaBuffer,
}

impl GspQueueDma<'_> {
    fn publish_cmdq(&mut self, ring: &[u8]) -> Result<(), NvStatus> {
        unsafe {
            self.dma
                .write_backing(&self.cmdq.backing, 0, ring)
                .map_err(|_| NvStatus(0x40))?;
        }
        self.dma
            .flush_backing(&self.cmdq.backing)
            .map_err(|_| NvStatus(0x40))
    }

    fn refresh_msgq(&mut self, ring: &mut [u8]) -> Result<(), NvStatus> {
        unsafe {
            self.dma
                .read_backing(&self.msgq.backing, 0, ring)
                .map_err(|_| NvStatus(0x40))
        }
    }
}

/// Live PCI BAR0 + sequencer host used by `GspRpcSession` under `nv_rs_rmapi_lock`.
struct GspPciHost<'a> {
    pci: *mut c_void,
    reg_save_area: [u32; 8],
    queue: Option<GspQueueDma<'a>>,
}

impl RegisterIo for GspPciHost<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        if self.pci.is_null() {
            return Err(NvStatus(0x40));
        }
        let mut val = 0u32;
        let rc = unsafe { nv_rs_pci_read32(self.pci, u64::from(offset), &mut val) };
        if rc == 0 {
            Ok(val)
        } else {
            Err(NvStatus(0x40))
        }
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        if self.pci.is_null() {
            return Err(NvStatus(0x40));
        }
        let rc = unsafe { nv_rs_pci_write32(self.pci, u64::from(offset), value) };
        if rc == 0 {
            Ok(())
        } else {
            Err(NvStatus(0x40))
        }
    }
    fn publish_cmdq(&mut self, ring: &[u8]) -> Result<(), NvStatus> {
        self.queue
            .as_mut()
            .map_or(Ok(()), |queue| queue.publish_cmdq(ring))
    }
    fn refresh_msgq(&mut self, ring: &mut [u8]) -> Result<(), NvStatus> {
        self.queue
            .as_mut()
            .map_or(Ok(()), |queue| queue.refresh_msgq(ring))
    }
}

impl SequencerHost for GspPciHost<'_> {
    fn delay_us(&mut self, us: u32) {
        unsafe { nv_rs_os_busy_us(us) };
    }

    fn store_reg(&mut self, index: u32, value: u32) -> Result<(), NvStatus> {
        let slot = self
            .reg_save_area
            .get_mut(index as usize)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        *slot = value;
        Ok(())
    }

    fn core_op(&mut self, _op: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

/// Pure, transport-agnostic GSP-RM RPC client engine operating on any `SequencerHost`
/// (`GspPciHost` in live kernel mode, or a synthetic GSP-RM responder in unit tests).
///
/// Mirrors the exact 580.178.04 RPC dispatch sequence (`_nv013008rm` / `_nv013890rm` /
/// `_nv013893rm` `CONTINUATION_RECORD` fragmentation & reassembly) and handles async
/// `GSP_RUN_CPU_SEQUENCER` (`0x1002`) and `GSP_POST_NOCAT_RECORD` (`0x1020`) events
/// arriving on the status queue while waiting for a synchronous RPC reply.
pub struct GspRpcEngine {
    pub indices: RingIndices,
    pub max_poll_iters: u32,
    pub sequencer_cmds_executed: u32,
    pub nocat_records_seen: u32,
    pub last_nocat: Option<GspPostNocatRecord>,
}

impl GspRpcEngine {
    pub const fn new(indices: RingIndices, max_poll_iters: u32) -> Self {
        Self {
            indices,
            max_poll_iters,
            sequencer_cmds_executed: 0,
            nocat_records_seen: 0,
            last_nocat: None,
        }
    }

    /// Sends `(function, tx_payload)` with automatic `CONTINUATION_RECORD` (`0x47`)
    /// fragmentation and waits for the matching response (reassembling any response
    /// `CONTINUATION_RECORD`s into `rx_out`), while servicing intervening async events
    /// (`GSP_RUN_CPU_SEQUENCER`, `GSP_POST_NOCAT_RECORD`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rpc_call<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        function: u32,
        tx_payload: &[u8],
        rx_out: &mut [u8],
        expected_rx_len: usize,
    ) -> Result<(NvStatus, usize), NvStatus> {
        self.rpc_call_with_abi(
            host,
            cmdq,
            msgq,
            scratch,
            function,
            tx_payload,
            rx_out,
            expected_rx_len,
            gsp_abi(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rpc_call_with_abi<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        function: u32,
        tx_payload: &[u8],
        rx_out: &mut [u8],
        expected_rx_len: usize,
        abi: GspAbiVersion,
    ) -> Result<(NvStatus, usize), NvStatus> {
        let (start_seq, _packets) = match abi {
            GspAbiVersion::R620 => gsp_transport::send_rpc_fragmented_620(
                host,
                &mut self.indices,
                PRIMARY_QUEUE_ID,
                cmdq,
                scratch,
                function,
                tx_payload,
                0,
                MSG_PAGE_BYTES - MSG_ELEM_HDR_620_NO_ENC,
            )?,
            GspAbiVersion::R580 => gsp_transport::send_rpc_fragmented(
                host,
                &mut self.indices,
                PRIMARY_QUEUE_ID,
                cmdq,
                scratch,
                function,
                tx_payload,
                0,
                GSP_PACKET_MAX_RPC_BYTES,
            )?,
        };
        let cap = expected_rx_len.min(rx_out.len());
        let mut asm = ContinuationAssembler::new(function, start_seq, cap);
        let polls = self.max_poll_iters.max(1);
        let pstart = match abi {
            GspAbiVersion::R620 => MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES,
            GspAbiVersion::R580 => MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES,
        };
        for _ in 0..polls {
            let received = match abi {
                GspAbiVersion::R620 => gsp_transport::recv_rpc_620(
                    host,
                    &mut self.indices,
                    PRIMARY_QUEUE_ID,
                    msgq,
                    scratch,
                )?
                .map(|(_, rpc, plen)| (rpc, plen)),
                GspAbiVersion::R580 => gsp_transport::recv_rpc(
                    host,
                    &mut self.indices,
                    PRIMARY_QUEUE_ID,
                    msgq,
                    scratch,
                )?
                .map(|(_, rpc, plen)| (rpc, plen)),
            };
            match received {
                Some((rpc, plen)) => {
                    if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                        let ran = gsp_transport::dispatch_sequencer_event(
                            host,
                            &rpc,
                            &scratch[pstart..pstart + plen],
                        )?;
                        self.sequencer_cmds_executed =
                            self.sequencer_cmds_executed.saturating_add(ran);
                        continue;
                    }
                    if rpc.function == event::GSP_POST_NOCAT_RECORD {
                        if let Ok(rec) = GspPostNocatRecord::decode(&scratch[pstart..pstart + plen])
                        {
                            self.last_nocat = Some(rec);
                        }
                        self.nocat_records_seen = self.nocat_records_seen.saturating_add(1);
                        continue;
                    }
                    if rpc.function >= event::FIRST_EVENT {
                        // Other async GSP notification events (e.g. POST_EVENT, UCODE_LIBOS_PRINT)
                        continue;
                    }
                    let done = asm
                        .push(&rpc, &scratch[pstart..pstart + plen], &mut rx_out[..cap])
                        .map_err(|_| NvStatus(0x25))?;
                    if done {
                        return Ok((asm.primary_status(), asm.received_bytes()));
                    }
                }
                None => host.delay_us(10),
            }
        }
        Err(NvStatus(0x65)) // NV_ERR_TIMEOUT
    }

    /// `_nv054434rm`: `ALLOC_ROOT` (`0x02`, 108-byte payload).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn alloc_root<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        process_id: u32,
        name: &[u8],
    ) -> Result<NvStatus, NvStatus> {
        if tx_buf.len() < ALLOC_ROOT_PAYLOAD_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        zero_bytes_novec(&mut tx_buf[..ALLOC_ROOT_PAYLOAD_BYTES]);
        wr_u32_le(tx_buf, 0x00, client);
        wr_u32_le(tx_buf, 0x04, process_id);
        let copy_len = name.len().min(99);
        copy_bytes_novec(&mut tx_buf[0x08..0x08 + copy_len], &name[..copy_len]);
        let (st, _) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::ALLOC_ROOT,
            &tx_buf[..ALLOC_ROOT_PAYLOAD_BYTES],
            rx_buf,
            ALLOC_ROOT_PAYLOAD_BYTES,
        )?;
        Ok(st)
    }

    /// `_nv054869rm`: `rpcRmApiControl` (`GSP_RM_CONTROL` `0x4c`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_control<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<NvStatus, NvStatus> {
        let total = RM_CONTROL_HEADER_BYTES
            .checked_add(params.len())
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        if total > tx_buf.len() || total > rx_buf.len() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        zero_bytes_novec(&mut tx_buf[..RM_CONTROL_HEADER_BYTES]);
        wr_u32_le(tx_buf, 0x00, client);
        wr_u32_le(tx_buf, 0x04, object);
        wr_u32_le(tx_buf, 0x08, cmd);
        wr_u32_le(tx_buf, 0x0c, 0);
        wr_u32_le(tx_buf, 0x10, params.len() as u32);
        copy_bytes_novec(&mut tx_buf[RM_CONTROL_HEADER_BYTES..total], params);
        let (st, rx_len) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::GSP_RM_CONTROL,
            &tx_buf[..total],
            rx_buf,
            total,
        )?;
        if rx_len >= RM_CONTROL_HEADER_BYTES {
            if let Ok((_out_hdr, out_params)) = RmControlHeader::decode(&rx_buf[..rx_len]) {
                copy_bytes_novec(params, out_params);
            }
        }
        Ok(st)
    }

    /// `_nv054866rm`: `rpcRmApiAlloc` (`GSP_RM_ALLOC` `0x67`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_alloc<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        parent: u32,
        object: u32,
        class: u32,
        params: &mut [u8],
    ) -> Result<NvStatus, NvStatus> {
        let total = RM_ALLOC_HEADER_BYTES
            .checked_add(params.len())
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        if total > tx_buf.len() || total > rx_buf.len() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        zero_bytes_novec(&mut tx_buf[..RM_ALLOC_HEADER_BYTES]);
        wr_u32_le(tx_buf, 0x00, client);
        wr_u32_le(tx_buf, 0x04, parent);
        wr_u32_le(tx_buf, 0x08, object);
        wr_u32_le(tx_buf, 0x0c, class);
        wr_u32_le(tx_buf, 0x10, 0);
        wr_u32_le(tx_buf, 0x14, params.len() as u32);
        copy_bytes_novec(&mut tx_buf[RM_ALLOC_HEADER_BYTES..total], params);
        let (st, rx_len) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::GSP_RM_ALLOC,
            &tx_buf[..total],
            rx_buf,
            total,
        )?;
        if rx_len >= RM_ALLOC_HEADER_BYTES {
            if let Ok((_out_hdr, out_params)) = RmAllocHeader::decode(&rx_buf[..rx_len]) {
                copy_bytes_novec(params, out_params);
            }
        }
        Ok(st)
    }

    /// `_nv054889rm`: `rpcRmApiFree` (`FREE` `0x0a`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_free<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        object: u32,
    ) -> Result<NvStatus, NvStatus> {
        let payload = FreePayload {
            client,
            parent: 0,
            object,
            status: 0,
        };
        let n = payload
            .encode(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, _) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::FREE,
            &tx_buf[..n],
            rx_buf,
            FREE_PAYLOAD_BYTES,
        )?;
        Ok(st)
    }

    /// `_nv054887rm`: `rpcRmApiDupObject` (`DUP_OBJECT` `0x15`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_dup_object<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        payload: DupObjectPayload,
    ) -> Result<NvStatus, NvStatus> {
        let n = payload
            .encode(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, _) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::DUP_OBJECT,
            &tx_buf[..n],
            rx_buf,
            DUP_OBJECT_PAYLOAD_BYTES,
        )?;
        Ok(st)
    }

    /// `_nv054844rm`: `rpcMapMemoryDma` (`MAP_MEMORY_DMA` `0x0e`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map_memory_dma<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        payload: &mut MapMemoryDmaPayload,
    ) -> Result<NvStatus, NvStatus> {
        let n = payload
            .encode(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, rx_len) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::MAP_MEMORY_DMA,
            &tx_buf[..n],
            rx_buf,
            MAP_MEMORY_DMA_PAYLOAD_BYTES,
        )?;
        if st == NvStatus::OK && rx_len >= MAP_MEMORY_DMA_PAYLOAD_BYTES {
            if let Ok(decoded) = MapMemoryDmaPayload::decode(&rx_buf[..rx_len]) {
                payload.dma_offset = decoded.dma_offset;
            }
        }
        Ok(st)
    }

    /// `_nv054924rm`: `UNLOADING_GUEST_DRIVER` v1 (`0x2f`, 8-byte payload).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn unloading_guest_driver<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &mut [u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        in_pm_transition: bool,
        gc6_entering: bool,
        new_level: u32,
    ) -> Result<NvStatus, NvStatus> {
        let payload = UnloadingGuestDriverPayload {
            in_pm_transition,
            gc6_entering,
            new_level,
        };
        let n = payload
            .encode_v1(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, _) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::UNLOADING_GUEST_DRIVER,
            &tx_buf[..n],
            rx_buf,
            UNLOADING_GUEST_DRIVER_V1_BYTES,
        )?;
        Ok(st)
    }
}

/// Persistent live GSP-RM RPC session for one Turing–Blackwell GPU.
struct LiveGspSession {
    active: bool,
    gpu_id: u32,
    pci: *mut c_void,
    family: ArchFamily,
    engine: GspRpcEngine,
    workspace: *mut GspWorkspace,
    dma: Option<LinuxDma>,
    wpr_dma: Option<DmaBuffer>,
    cmdq_dma: Option<DmaBuffer>,
    msgq_dma: Option<DmaBuffer>,
    /// `kgspCreateRadix3` page tables; the `.fwimage` data pages are the chunks below.
    radix3_dma: Option<DmaBuffer>,
    /// `.fwimage` data pages, allocated as [`GSP_RADIX3_CHUNK_BYTES`] runs.
    radix3_data: [Option<DmaBuffer>; GSP_RADIX3_MAX_CHUNKS],
    /// `_kgspCreateSignatureMemdesc` buffer (`.fwsignature_<chip>`, 256-byte aligned).
    signature_dma: Option<DmaBuffer>,
    /// CrashCat sysmem queue handed to GSP-RM as `sysmemAddrOfCrashReportQueue`.
    crash_report_dma: Option<DmaBuffer>,
    bootloader_dma: Option<DmaBuffer>,
}

impl LiveGspSession {
    const fn empty() -> Self {
        Self {
            active: false,
            gpu_id: 0,
            pci: ptr::null_mut(),
            family: ArchFamily::Turing,
            engine: GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), GSP_RPC_POLL_ITERS),
            workspace: ptr::null_mut(),
            dma: None,
            wpr_dma: None,
            cmdq_dma: None,
            msgq_dma: None,
            radix3_dma: None,
            radix3_data: [const { None }; GSP_RADIX3_MAX_CHUNKS],
            signature_dma: None,
            crash_report_dma: None,
            bootloader_dma: None,
        }
    }

    #[inline(never)]
    fn teardown(&mut self) {
        if self.active && !self.pci.is_null() && !self.workspace.is_null() {
            let queue = match (
                self.dma.as_mut(),
                self.cmdq_dma.as_ref(),
                self.msgq_dma.as_ref(),
            ) {
                (Some(dma), Some(cmdq), Some(msgq)) => Some(GspQueueDma { dma, cmdq, msgq }),
                _ => None,
            };
            let mut host = GspPciHost {
                pci: self.pci,
                reg_save_area: [0; 8],
                queue,
            };
            let ws = unsafe { &mut *self.workspace };
            let st = self.engine.unloading_guest_driver(
                &mut host,
                &mut ws.cmdq,
                &mut ws.msgq,
                &mut ws.scratch,
                &mut ws.tx_payload,
                &mut ws.rx_payload,
                false,
                false,
                0,
            );
            let note_val = match st {
                Ok(s) => s.0,
                Err(s) => 0x8000_0000 | s.0,
            };
            unsafe { nv_rs_bringup_note(self.pci, NOTE_GSP_UNLOAD, note_val) };
        }
        // `kgspTeardown_TU102` resets the GSP before FWSEC-SB and Booter Unload, so the
        // engine can no longer write through the addresses it was handed before anything
        // it addressed is torn down. A failed `UNLOADING_GUEST_DRIVER` leaves GSP-RM
        // running, which is exactly when that ordering matters.
        let engine_stopped = if self.pci.is_null() || !reset_gsp_falcon_applies_to(self.family) {
            false
        } else {
            let mut host = GspPciHost {
                pci: self.pci,
                reg_save_area: [0; 8],
                queue: None,
            };
            nv_rs_core::gpu::gsp_boot::reset_gsp_falcon_for_family(&mut host, self.family).is_ok()
        };
        if let Some(mut dma) = self.dma.take() {
            if engine_stopped {
                if let Some(b) = self.bootloader_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.crash_report_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.signature_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.radix3_dma.take() {
                    b.release(&mut dma);
                }
                release_radix3_data(&mut self.radix3_data, &mut dma);
                if let Some(b) = self.msgq_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.cmdq_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = self.wpr_dma.take() {
                    b.release(&mut dma);
                }
                let _ = dma.close_in_place();
            }
            // If the engine could not be stopped, everything it can address stays
            // allocated: only the host-side descriptors are dropped.
        }
        if !self.workspace.is_null() {
            let raw = self.workspace;
            self.workspace = ptr::null_mut();
            let _ = unsafe { nv_rs_clock_store_free(raw.cast()) };
        }
        self.active = false;
        self.gpu_id = 0;
        self.pci = ptr::null_mut();
    }
}

struct GspSessionPool {
    sessions: [LiveGspSession; MAX_GSP_SESSIONS],
}

impl GspSessionPool {
    const fn new() -> Self {
        Self {
            sessions: [const { LiveGspSession::empty() }; MAX_GSP_SESSIONS],
        }
    }

    fn by_gpu_mut(&mut self, gpu_id: u32) -> Option<&mut LiveGspSession> {
        if gpu_id == 0 {
            self.sessions.iter_mut().find(|s| s.active)
        } else {
            self.sessions
                .iter_mut()
                .find(|s| s.active && s.gpu_id == gpu_id)
        }
    }

    fn any_active(&self) -> bool {
        self.sessions.iter().any(|s| s.active)
    }

    fn has_active(&self, gpu_id: u32) -> bool {
        self.sessions
            .iter()
            .any(|s| s.active && (gpu_id == 0 || s.gpu_id == gpu_id))
    }

    /// Exact lookup: unlike [`Self::has_active`], `0` is a real GPU id and not a wildcard.
    fn has_session(&self, gpu_id: u32) -> bool {
        self.sessions.iter().any(|s| s.active && s.gpu_id == gpu_id)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn install(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        family: ArchFamily,
        indices: RingIndices,
        mut dma: LinuxDma,
        wpr_dma: DmaBuffer,
        cmdq_dma: DmaBuffer,
        msgq_dma: DmaBuffer,
        mut workspace: HeapWorkspace,
    ) -> Result<(), i32> {
        if let Some(existing) = self
            .sessions
            .iter_mut()
            .find(|s| s.active && s.gpu_id == gpu_id)
        {
            existing.teardown();
        }
        let Some(slot) = self.sessions.iter_mut().find(|s| !s.active) else {
            // No slot will take these buffers. The GPU has already booted, so its GSP is
            // running with these addresses: stop it first, exactly as the non-install path
            // does. `DmaBuffer` has no `Drop`, so whatever cannot be released safely is
            // leaked deliberately rather than freed under a live engine.
            let engine_stopped = if pci.is_null() || !reset_gsp_falcon_applies_to(family) {
                false
            } else {
                let mut host = GspPciHost {
                    pci,
                    reg_save_area: [0; 8],
                    queue: None,
                };
                nv_rs_core::gpu::gsp_boot::reset_gsp_falcon_for_family(&mut host, family).is_ok()
            };
            if engine_stopped {
                let state = workspace.as_mut();
                if let Some(b) = state.bootloader_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = state.crash_report_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = state.signature_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = state.radix3_dma.take() {
                    b.release(&mut dma);
                }
                release_radix3_data(&mut state.radix3_data, &mut dma);
                msgq_dma.release(&mut dma);
                cmdq_dma.release(&mut dma);
                wpr_dma.release(&mut dma);
                let _ = dma.close_in_place();
            }
            return Err(-12);
        };
        slot.active = true;
        slot.gpu_id = gpu_id;
        slot.pci = pci;
        slot.family = family;
        slot.engine = GspRpcEngine::new(indices, GSP_RPC_POLL_ITERS);
        {
            let state = workspace.as_mut();
            slot.radix3_dma = state.radix3_dma.take();
            for (dst, src) in slot
                .radix3_data
                .iter_mut()
                .zip(state.radix3_data.iter_mut())
            {
                *dst = src.take();
            }
            slot.signature_dma = state.signature_dma.take();
            slot.crash_report_dma = state.crash_report_dma.take();
            slot.bootloader_dma = state.bootloader_dma.take();
        }
        slot.workspace = workspace.into_raw();
        slot.dma = Some(dma);
        slot.wpr_dma = Some(wpr_dma);
        slot.cmdq_dma = Some(cmdq_dma);
        slot.msgq_dma = Some(msgq_dma);
        Ok(())
    }
}

static mut GSP_SESSIONS: GspSessionPool = GspSessionPool::new();

/// Returns `true` if `gpu_id` (or any GPU when `gpu_id == 0`) has an active live GSP-RM RPC session.
pub fn has_active_session(gpu_id: u32) -> bool {
    unsafe { (*ptr::addr_of!(GSP_SESSIONS)).has_active(gpu_id) }
}

/// Returns `true` if `gpu_id` (exact match, `0` included) has an active live GSP-RM
/// session. `nv_rs_gpu_first_open` uses it to reuse a session instead of booting GSP a
/// second time for a GPU that already owns one.
pub fn has_session_for(gpu_id: u32) -> bool {
    unsafe { (*ptr::addr_of!(GSP_SESSIONS)).has_session(gpu_id) }
}

/// Returns `true` if any Turing–Blackwell GPU has an active live GSP-RM RPC session.
pub fn any_active_session() -> bool {
    unsafe { (*ptr::addr_of!(GSP_SESSIONS)).any_active() }
}

/// Sends `UNLOADING_GUEST_DRIVER` (`0x2f`) and tears down the live GSP-RM session for `gpu_id`.
#[inline(never)]
pub fn teardown_gsp_rm(gpu_id: u32) {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    if let Some(session) = pool.by_gpu_mut(gpu_id) {
        session.teardown();
    }
}

/// Tears down all live GSP-RM sessions (sending `UNLOADING_GUEST_DRIVER` on each) during shutdown.
#[inline(never)]
pub fn teardown_all_gsp_sessions() {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    for session in pool.sessions.iter_mut() {
        if session.active {
            session.teardown();
        }
    }
}

/// Forwards an RM ioctl escape (`ALLOC` `0x2b`, `CONTROL` `0x2a`, `FREE` `0x29`,
/// `DUP_OBJECT` `0x34`, `MAP_MEMORY_DMA` `0x57`) over the live GSP-RM RPC command queue
/// for `gpu_id`.
///
/// Returns `Some(status)` when forwarded to GSP-RM (with `top` status word and `params`
/// updated in-place), or `None` when no GSP-RM session owns `gpu_id` or the escape is
/// handled locally.
#[inline(never)]
pub fn forward_escape(
    gpu_id: u32,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
) -> Option<NvStatus> {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let session = pool.by_gpu_mut(gpu_id)?;
    if !session.active || session.pci.is_null() || session.workspace.is_null() {
        return None;
    }
    let queue = match (
        session.dma.as_mut(),
        session.cmdq_dma.as_ref(),
        session.msgq_dma.as_ref(),
    ) {
        (Some(dma), Some(cmdq), Some(msgq)) => Some(GspQueueDma { dma, cmdq, msgq }),
        _ => None,
    };
    let mut host = GspPciHost {
        pci: session.pci,
        reg_save_area: [0; 8],
        queue,
    };
    let ws = unsafe { &mut *session.workspace };
    let status = match escape {
        // NV_ESC_RM_FREE (0x29, 0x10 bytes: hRoot, hObjectParent, hObjectOld, status)
        0x29 if top.len() >= 0x10 => {
            let client = rd_u32_le(top, 0);
            let object = rd_u32_le(top, 8);
            let st = session
                .engine
                .rm_free(
                    &mut host,
                    &mut ws.cmdq,
                    &mut ws.msgq,
                    &mut ws.scratch,
                    &mut ws.tx_payload,
                    &mut ws.rx_payload,
                    client,
                    object,
                )
                .unwrap_or_else(|e| e);
            wr_u32_le(top, 12, st.0);
            Some(st)
        }
        // NV_ESC_RM_CONTROL (0x2a, 0x20 bytes: hClient, hObject, cmd, flags, params_ptr, params_size, status)
        0x2a if top.len() >= 0x20 => {
            let client = rd_u32_le(top, 0);
            let object = rd_u32_le(top, 4);
            let cmd = rd_u32_le(top, 8);
            let st = session
                .engine
                .rm_control(
                    &mut host,
                    &mut ws.cmdq,
                    &mut ws.msgq,
                    &mut ws.scratch,
                    &mut ws.tx_payload,
                    &mut ws.rx_payload,
                    client,
                    object,
                    cmd,
                    params,
                )
                .unwrap_or_else(|e| e);
            wr_u32_le(top, 28, st.0);
            Some(st)
        }
        // NV_ESC_RM_ALLOC (0x2b, 0x20 or 0x30 bytes: hRoot, hObjectParent, hObjectNew, hClass, ...)
        0x2b if top.len() >= 0x20 => {
            let client = rd_u32_le(top, 0);
            let parent = rd_u32_le(top, 4);
            let object = rd_u32_le(top, 8);
            let class = rd_u32_le(top, 12);
            let status_off = if top.len() >= 0x30 { 40 } else { 28 };
            let st = if class == 0x0000 || class == 0x0041 {
                session
                    .engine
                    .alloc_root(
                        &mut host,
                        &mut ws.cmdq,
                        &mut ws.msgq,
                        &mut ws.scratch,
                        &mut ws.tx_payload,
                        &mut ws.rx_payload,
                        client,
                        0,
                        b"nvidia-rs",
                    )
                    .unwrap_or_else(|e| e)
            } else {
                session
                    .engine
                    .rm_alloc(
                        &mut host,
                        &mut ws.cmdq,
                        &mut ws.msgq,
                        &mut ws.scratch,
                        &mut ws.tx_payload,
                        &mut ws.rx_payload,
                        client,
                        parent,
                        object,
                        class,
                        params,
                    )
                    .unwrap_or_else(|e| e)
            };
            wr_u32_le(top, status_off, st.0);
            Some(st)
        }
        // NV_ESC_RM_DUP_OBJECT (0x34, 0x1c bytes)
        0x34 if top.len() >= 0x1c => {
            let payload = DupObjectPayload {
                client: rd_u32_le(top, 0),
                parent: rd_u32_le(top, 4),
                object: rd_u32_le(top, 8),
                client_src: rd_u32_le(top, 12),
                object_src: rd_u32_le(top, 16),
                flags: rd_u32_le(top, 20),
                status: 0,
            };
            let st = session
                .engine
                .rm_dup_object(
                    &mut host,
                    &mut ws.cmdq,
                    &mut ws.msgq,
                    &mut ws.scratch,
                    &mut ws.tx_payload,
                    &mut ws.rx_payload,
                    payload,
                )
                .unwrap_or_else(|e| e);
            wr_u32_le(top, 24, st.0);
            Some(st)
        }
        // NV_ESC_RM_MAP_MEMORY_DMA (0x57, 0x40 bytes: hClient, hDevice, hDma, hMemory, offset, length, flags, dmaOffset, status)
        0x57 if top.len() >= 0x40 => {
            let mut payload = MapMemoryDmaPayload {
                client: rd_u32_le(top, 0x00),
                device: rd_u32_le(top, 0x04),
                dma: rd_u32_le(top, 0x08),
                memory: rd_u32_le(top, 0x0c),
                offset: rd_u64_le(top, 0x10),
                length: rd_u64_le(top, 0x18),
                flags: rd_u32_le(top, 0x20),
                dma_offset: rd_u64_le(top, 0x28),
            };
            let st = session
                .engine
                .map_memory_dma(
                    &mut host,
                    &mut ws.cmdq,
                    &mut ws.msgq,
                    &mut ws.scratch,
                    &mut ws.tx_payload,
                    &mut ws.rx_payload,
                    &mut payload,
                )
                .unwrap_or_else(|e| e);
            if st == NvStatus::OK {
                wr_u64_le(top, 0x28, payload.dma_offset);
            }
            wr_u32_le(top, 0x38, st.0);
            Some(st)
        }
        _ => None,
    };
    status
}

fn status_errno(status: NvStatus) -> i32 {
    match status {
        NvStatus::OK => 0,
        NvStatus::NOT_SUPPORTED => -95,
        NvStatus::INVALID_ARGUMENT => -22,
        NvStatus(0x65) => -110, // ETIMEDOUT
        _ => -5,
    }
}

/// Returns `true` when `boot_id` identifies a Turing–Blackwell GSP-RM architecture.
pub const fn is_gsp_rm_arch(boot_id: &BootId) -> bool {
    match boot_id.arch_family() {
        Some(family) => family.uses_gsp_rm(),
        None => false,
    }
}

/// Executes the Turing–Blackwell GSP-RM firmware loader and boot handshake pipeline:
/// 1. Resolves architecture family & firmware filename (`gsp_tu10x.bin` / `gsp_ga10x.bin`).
/// 2. Requests firmware via the Linux `request_firmware` C bridge (outside the register lock).
/// 3. Validates ELF64 sections and the selected ABI’s `.fwversion`, computes `GspRadix3Layout`,
///    and builds architecture-exact 256-byte `GspFwWprMeta`.
/// 4. Allocates DMA-coherent WPR2 metadata and `cmdq`/`msgq` page rings.
/// 5. Writes `NV_PGSP_QUEUE_HEAD/TAIL` + `NV_PGSP_FALCON_MAILBOX0/1` and runs the
///    `GSP_RUN_CPU_SEQUENCER` (`0x1002`) + `GSP_INIT_DONE` (`0x1001`) RPC handshake loop.
/// 6. When `level >= 9` (runtime mode), installs a persistent live `GspRpcSession` so
///    RM ioctls forward over the GSP command queue until teardown sends `UNLOADING_GUEST_DRIVER`.
#[inline(never)]
pub fn boot_gsp_rm(lease: &GpuLease, boot_id: BootId, level: u32) -> Result<(), i32> {
    let family = boot_id.arch_family().ok_or(-95)?;
    if !family.uses_gsp_rm() {
        return Err(-95);
    }
    let fw_family = GspFirmwareChipFamily::from_boot_id(&boot_id);
    if fw_family == GspFirmwareChipFamily::Null {
        return Err(-95);
    }
    let pci = lease.pci_token();
    let abi = gsp_abi();
    // The R620 Ada runtime (`experimental_r620_ada=1`, `gsp_abi=620`, `rm_api=620`) owns this GPU when
    // the runtime worker of an Ada GPU asked for it; everything below is decided before any other path.
    #[cfg(not(nv_rs_edu_guest))]
    let runtime_requested = abi == GspAbiVersion::R620
        && gsp_image::r620_runtime_supported(family)
        && level >= 9
        && unsafe { nv_rs_r620_ada_runtime_requested(pci) };
    #[cfg(nv_rs_edu_guest)]
    let runtime_requested = false;
    if !runtime_requested {
        unsafe {
            nv_rs_bringup_note(pci, NOTE_GSP_FAMILY, fw_family as u32);
            nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 1);
        }
    }
    // Preserve software-only no-write gate when bringup=0.
    if level == 0 {
        return Err(-95);
    }
    // Every other GSP-RM family (Turing through Blackwell) boots through the unified split-RM
    // runtime (`ga10x*.rs` + `gsp_route.rs`), selecting FWSEC+SEC2 Booter or Hopper/Blackwell
    // FMC directly from `fw_family.boot_mode()`.
    #[cfg(not(nv_rs_edu_guest))]
    if !runtime_requested && fw_family.boot_mode().is_some() && crate::ga10x::gsp_enabled() {
        return crate::ga10x::open(pci, level);
    }
    #[cfg(not(nv_rs_edu_guest))]
    if runtime_requested {
        let mut retired_previous = false;
        {
            let mut guard = unsafe { lease.lock_register_io() }?;
            match unsafe { lease.software_allocation(&mut guard, &R620_OWNER_OPS) } {
                Ok(raw) => {
                    let owner = unsafe { raw.cast::<R620PreparedDma>().as_ref() };
                    if let Some(error) = owner.start_error {
                        return Err(error);
                    }
                    // A runtime that stopped but could not be retired (`run_r620_ada_runtime`: the PCI
                    // adapter did not confirm the DMA quiesce) is retired now, under the same lock, and
                    // a fresh runtime boots. An owner that did not complete its stop keeps the GPU busy.
                    retire_stopped_r620(lease, &mut guard).map_err(|_| -16)?;
                    retired_previous = true;
                }
                Err(-2) => {}
                Err(error) => return Err(error),
            }
        }
        #[cfg(not(nv_rs_edu_guest))]
        if retired_previous {
            r620_usd_release();
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = retired_previous;
    }
    // The R620 path: the Ada runtime, and the software-only staging of the bring-up levels below 9
    // (in the QEMU guest, every R620 boot). A runtime open of an R620 GPU that is not the Ada
    // runtime's falls through to the legacy GSP-RM session below.
    #[cfg(not(nv_rs_edu_guest))]
    let r620_path = abi == GspAbiVersion::R620 && (runtime_requested || level < 9);
    #[cfg(nv_rs_edu_guest)]
    let r620_path = abi == GspAbiVersion::R620;
    if r620_path {
        if runtime_requested {
            unsafe {
                nv_rs_bringup_note(pci, NOTE_GSP_FAMILY, fw_family as u32);
                nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 1);
            }
        }
        // Request firmware in sleepable process context before locking registers.
        let loaded = match unsafe { LoadedGspFirmware::request(pci, fw_family, abi) } {
            Ok(fw) => {
                unsafe { nv_rs_bringup_note(pci, NOTE_GSP_FW_STATUS, fw.size as u32) };
                fw
            }
            Err(err) => {
                unsafe { nv_rs_bringup_note(pci, NOTE_GSP_FW_STATUS, err as u32) };
                return Err(err);
            }
        };
        let bindata_name = gsp_image::r620_bindata_filename(fw_family).ok_or(-95)?;
        let bindata = match unsafe { LoadedGspFirmware::request_named(pci, bindata_name) } {
            Ok(fw) => fw,
            Err(err) => {
                unsafe { nv_rs_bringup_note(pci, NOTE_GSP_BINDATA_DMA, err as u32) };
                return Err(err);
            }
        };
        #[cfg(not(nv_rs_edu_guest))]
        let mut runtime = if runtime_requested {
            Some((lease.boot()?.boot0, R620Frame::allocate()?))
        } else {
            None
        };
        let prepared = prepare_r620_firmware_dma(lease, boot_id, loaded.bytes(), bindata.bytes())?;
        // The prepared runtime owns DMA copies of both images and keeps no reference to the
        // sources, which would otherwise stay loaded for the whole GSP-RM session.
        drop(bindata);
        drop(loaded);
        #[cfg(not(nv_rs_edu_guest))]
        let _api = runtime.as_ref().map(|_| unsafe { crate::adapter_start::ApiGuard::acquire() });
        let mut guard = match unsafe { lease.lock_register_io() } {
            Ok(guard) => guard,
            Err(err) => {
                let _ = unsafe { R620PreparedDma::close_unpublished(prepared) };
                return Err(err);
            }
        };
        attach_r620_owner(lease, &mut guard, prepared)?;
        #[cfg(not(nv_rs_edu_guest))]
        if let Some((chip_id0, frame)) = runtime.as_mut() {
            return run_r620_ada_runtime(lease, guard, frame.as_mut(), *chip_id0);
        }
        unsafe { lease.close_software(&mut guard, &R620_OWNER_OPS) }?;
        return Err(-95);
    }


    // A live session already owns this GPU's GSP, so a second open of the node must reuse
    // it. Booting again would hand GSP a second set of payload addresses, and
    // `GspSessionPool::install` would then tear down (reset included) the session it had
    // just created, publishing a session whose engine is stopped.
    if level >= 9 && has_session_for(unsafe { nv_rs_pci_gpu_id(pci) }) {
        return Ok(());
    }

    // Request firmware in sleepable process context before locking registers.
    let loaded = match unsafe { LoadedGspFirmware::request_for_session(pci, fw_family) } {
        Ok(fw) => {
            unsafe { nv_rs_bringup_note(pci, NOTE_GSP_FW_STATUS, fw.size as u32) };
            fw
        }
        Err(err) => {
            unsafe { nv_rs_bringup_note(pci, NOTE_GSP_FW_STATUS, err as u32) };
            return Err(err);
        }
    };

    // Request external bootloader firmware when this family doesn't carry a bundled image
    // (GA100, AD10x, GH100, GB10x, GB20x) — never refuse a supported family at boot.
    let loaded_bl = if nv_rs_core::gpu::gsp_ucode::bootloader_for(fw_family).is_none() {
        let bl_name = nv_rs_core::gpu::gsp_ucode::bootloader_firmware_name(fw_family);
        if !bl_name.is_empty() {
            unsafe { LoadedGspFirmware::request_path(pci, bl_name) }.ok()
        } else {
            None
        }
    } else {
        None
    };
    // Request SEC2 HS Booter Load firmware on Turing (TU10x/TU11x), GA100, GA10x, and AD10x.
    let loaded_booter = nv_rs_core::gpu::gsp_ucode::booter_firmware_names(fw_family)
        .and_then(|(load_name, _)| unsafe { LoadedGspFirmware::request_path(pci, load_name) }.ok());

    let mut ws = HeapWorkspace::allocate()?;
    let mut dma = unsafe { LinuxDma::from_owned_pci(pci, 32) }.map_err(|e| e.0)?;
    let wpr_dma = DmaBuffer::allocate(&mut dma, GSP_WPR_META_DMA_BYTES)?;
    let cmdq_dma = match DmaBuffer::allocate(&mut dma, GSP_RING_BYTES as u64) {
        Ok(b) => b,
        Err(e) => {
            wpr_dma.release(&mut dma);
            let _ = dma.close_in_place();
            return Err(e);
        }
    };
    let msgq_dma = match DmaBuffer::allocate(&mut dma, GSP_RING_BYTES as u64) {
        Ok(b) => b,
        Err(e) => {
            cmdq_dma.release(&mut dma);
            wpr_dma.release(&mut dma);
            let _ = dma.close_in_place();
            return Err(e);
        }
    };

    // `kgspCreateRadix3` / `_kgspCreateSignatureMemdesc` / CrashCat each get their own
    // sysmem buffer; none of them may alias the command or message queue. The buffers are
    // owned by the heap workspace, which also keeps this frame small.
    if let Err(e) = prepare_boot_payload_dma(
        ws.as_mut(),
        &mut dma,
        loaded.bytes(),
        boot_id,
        loaded_bl.as_ref().map(|b| b.bytes()),
    ) {
        msgq_dma.release(&mut dma);
        cmdq_dma.release(&mut dma);
        wpr_dma.release(&mut dma);
        let _ = dma.close_in_place();
        return Err(e);
    }

    // Set once the register lease is held: from that point the boot may have handed GSP a
    // payload address, so the buffers can only be released after a confirmed reset.
    let mut bootstrap_begun = false;
    let outcome_res = (|| {
        let mut guard = unsafe { lease.lock_register_io() }?;
        bootstrap_begun = true;
        if unsafe { nv_rs_unlock_ada_tensor() } {
            use nv_rs_core::gpu::ada_tensor_unlock::{try_unlock_ada_tensor, AdaUnlockStatus};
            let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
            match try_unlock_ada_tensor(&mut guard) {
                AdaUnlockStatus::Unlocked {
                    ss0_after,
                    ss1_after,
                    ..
                } => unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, 1, 0, ss0_after, ss1_after);
                },
                AdaUnlockStatus::AlreadyUnlocked => unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, 2, 0, 0, 0);
                },
                AdaUnlockStatus::PlmLocked { plm } => unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, 3, plm, 0, 0);
                },
                AdaUnlockStatus::UnsupportedArch { arch } => unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, 4, arch, 0, 0);
                },
                AdaUnlockStatus::BusError => unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, 5, 0, 0, 0);
                },
            }
        }
        unsafe {
            unsafe extern "C" {
                fn nv_rs_pci_bus_master(pci: *mut c_void, enable: bool) -> i32;
            }
            let _ = nv_rs_pci_bus_master(pci, true);
        }
        let fb_size = boot_id
            .arch_family()
            .and_then(|fam| {
                nv_rs_core::mmu::vram::read_vram_bytes_for_family(fam, |reg| guard.read(reg).ok())
            })
            .unwrap_or(GSP_DEFAULT_FB_SIZE);
        let state = ws.as_mut();
        let payload = payload_boot_dma(state)?;
        let cfg = GspBootConfig {
            boot_id,
            fb_size,
            wpr_meta_dma: wpr_dma.mapping.address,
            radix3_elf_dma: payload.0,
            // Always the bundled ucode image: `prepare_boot_payload_dma` refuses a family
            // that has none, so this never aliases the command or message queue.
            bootloader_dma: payload.3 .0,
            bootloader_size: payload.3 .1,
            signature_dma: payload.1,
            crash_report_dma: payload.2,
            crash_report_size: gsp_transport::GSP_CRASH_REPORT_BYTES as u32,
            ring_pages: GSP_RING_PAGES,
            max_poll_iters: GSP_BOOT_POLL_ITERS,
            confidential_compute: false,
        };
        let state = ws.as_mut();
        let plan =
            gsp_transport::prepare_gsp_boot(loaded.bytes(), &cfg, &mut state.wpr_meta, gsp_abi())
                .map_err(status_errno)?;
        state
            .wpr_meta
            .write_le_bytes(&mut state.wpr_bytes)
            .ok_or(-22)?;
        unsafe {
            dma.write_backing(&wpr_dma.backing, 0, &state.wpr_bytes)
                .map_err(|e| e.0)?;
        }
        dma.flush_backing(&wpr_dma.backing).map_err(|e| e.0)?;
        // Run SEC2 HS Booter Load on Turing (TU10x/TU11x), GA100, GA10x, and AD10x when
        // booter_load firmware is present so SEC2 establishes WPR2 before GSP boots (#74).
        if let Some(ref booter_fw) = loaded_booter {
            run_sec2_booter_load(
                &mut guard,
                &mut dma,
                booter_fw.bytes(),
                wpr_dma.mapping.address,
            );
        }
        unsafe { nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 2) };

        let mut host = KernelSequencerHost {
            regs: &mut guard,
            reg_save_area: [0; 8],
            dma: &mut dma,
            cmdq_dma: &cmdq_dma,
            msgq_dma: &msgq_dma,
        };
        let outcome = gsp_transport::execute_gsp_boot_with_abi(
            &mut host,
            plan,
            &cfg,
            &mut state.cmdq,
            &mut state.msgq,
            &mut state.scratch,
            gsp_abi(),
        )
        .map_err(status_errno)?;
        drop(host);
        unsafe {
            nv_rs_bringup_note(pci, NOTE_GSP_SEQ_CMDS, outcome.sequencer_cmds_executed);
            nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 3);
        }
        Ok(outcome)
    })();

    match outcome_res {
        Ok(outcome) if level >= 9 => {
            let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            if let Err(e) = pool.install(
                gpu_id,
                pci,
                family,
                outcome.indices,
                dma,
                wpr_dma,
                cmdq_dma,
                msgq_dma,
                ws,
            ) {
                return Err(e);
            }
            // Push Dynamic BAR1 P2P + unprivileged profiling + optional ECC disable registry table.
            if let Some(session) = pool
                .sessions
                .iter_mut()
                .find(|s| s.active && s.gpu_id == gpu_id)
            {
                if !session.workspace.is_null() {
                    let ws = unsafe { &mut *session.workspace };
                    let reg_cfg = nv_rs_core::gpu::gsp_rpc::GspUnlockRegistryConfig {
                        enable_resizable_bar: true,
                        enable_dyn_bar1_p2p: unsafe { nv_rs_dyn_bar1_p2p() },
                        unpriv_profiling: unsafe { nv_rs_unpriv_profiling() },
                        disable_ecc: unsafe { nv_rs_disable_ecc() },
                    };
                    if let Ok(reg_len) =
                        nv_rs_core::gpu::gsp_rpc::pack_unlock_registry(reg_cfg, &mut ws.tx_payload)
                    {
                        let queue = match (
                            session.dma.as_mut(),
                            session.cmdq_dma.as_ref(),
                            session.msgq_dma.as_ref(),
                        ) {
                            (Some(dma), Some(cmdq), Some(msgq)) => {
                                Some(GspQueueDma { dma, cmdq, msgq })
                            }
                            _ => None,
                        };
                        let mut host = GspPciHost {
                            pci: session.pci,
                            reg_save_area: [0; 8],
                            queue,
                        };
                        let _ = session.engine.rpc_call(
                            &mut host,
                            &mut ws.cmdq,
                            &mut ws.msgq,
                            &mut ws.scratch,
                            func::SET_REGISTRY,
                            &ws.tx_payload[..reg_len],
                            &mut ws.rx_payload,
                            0,
                        );
                    }
                }
            }
            Ok(())
        }
        res => {
            // A GSP that failed to boot, or booted but will not be kept, may still be
            // running with the CrashCat/radix3/signature addresses in its registers.
            // Stop it before handing those pages back to the allocator, or the device
            // can write into memory the kernel has already reused. A failure that never
            // reached the register lease cannot have handed GSP anything, so it releases
            // without a reset instead of leaking when the lock has been lost for good.
            if !bootstrap_begun || stop_gsp_engine(lease, family) {
                let state = ws.as_mut();
                if let Some(b) = state.bootloader_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = state.crash_report_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = state.signature_dma.take() {
                    b.release(&mut dma);
                }
                if let Some(b) = state.radix3_dma.take() {
                    b.release(&mut dma);
                }
                release_radix3_data(&mut state.radix3_data, &mut dma);
                msgq_dma.release(&mut dma);
                cmdq_dma.release(&mut dma);
                wpr_dma.release(&mut dma);
                let _ = dma.close_in_place();
            }
            // With no confirmation that the engine stopped, every payload buffer stays
            // allocated: leaking them is preferable to a device writing into pages the
            // kernel has already reused.
            res.map(|_| ())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nv_rs_core::gpu::gsp_rpc::{
        cmdq_head_reg, msgq_head_reg, pack_message, unpack_message, AllocRootPayload,
        ContinuationSplitter, NV_PGSP_CMDQ_TAIL_0, NV_PGSP_MSGQ_TAIL_0,
    };

    #[test]
    fn r620_forwarded_allocations_keep_their_parameter_size() {
        assert_eq!(rm_alloc_wire_len(0x40, 128), 128);
        assert_eq!(rm_alloc_wire_len(0x2080, 4), 4);
    }

    /// The buffers hold the largest control the forwarder sends (`control_route` refuses larger
    /// ones, such as the 79,936-byte NVML power/thermal block, with NOT_SUPPORTED: one element
    /// cannot carry them and continuation records are not sent). The transport itself is
    /// exercised with that size in both directions by the core crate's
    /// `fake_gsp::tests::largest_forwarded_control_roundtrips_and_a_larger_one_is_refused_unsent`.
    #[test]
    fn r620_rm_buffers_hold_the_largest_forwarded_control() {
        use nv_rs_core::rmapi::r620::MAX_FLAT_PARAMS;
        assert_eq!(R620_FRAME_BYTES, 128 * 1024);
        assert!(RM_SCRATCH_BYTES >= MAX_FLAT_PARAMS + RM_CONTROL_HEADER_BYTES);
        assert!(
            R620_FRAME_BYTES
                >= MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES + RM_CONTROL_HEADER_BYTES + MAX_FLAT_PARAMS
        );
    }

    #[test]
    fn r620_fb_region_selects_largest_unreserved_range() {
        let mut params = [0u8; FB_REGION_PARAMS];
        wr_u32_le(&mut params, 0, 3);
        for (index, (base, last, reserved)) in [
            (0x1000, 0x1fff, 0),
            (0x2000, 0xffff, 0),
            (0x10_0000, 0x20_0fff, 1),
        ]
        .into_iter()
        .enumerate()
        {
            let offset = 8 + index * FB_REGION_STRIDE;
            wr_u64_le(&mut params, offset, base);
            wr_u64_le(&mut params, offset + 8, last);
            wr_u64_le(&mut params, offset + 16, reserved);
        }
        assert_eq!(
            parse_r620_fb_region(&params),
            Some((0x2000, 0xffff))
        );
    }

    /// Pure mock BAR0 + sequencer host for unit-testing `GspRpcEngine` round-trips.
    struct MockGspHost {
        regs: [u32; 64],
    }

    impl MockGspHost {
        fn new() -> Self {
            Self { regs: [0; 64] }
        }

        fn idx(offset: u32) -> usize {
            ((offset >> 2) & 63) as usize
        }

        fn set_reg(&mut self, offset: u32, val: u32) {
            self.regs[Self::idx(offset)] = val;
        }
    }

    impl RegisterIo for MockGspHost {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(self.regs[Self::idx(offset)])
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.regs[Self::idx(offset)] = value;
            Ok(())
        }
    }

    impl SequencerHost for MockGspHost {
        fn delay_us(&mut self, _us: u32) {}
        fn store_reg(&mut self, _index: u32, _value: u32) -> Result<(), NvStatus> {
            Ok(())
        }
        fn core_op(&mut self, _op: u32) -> Result<(), NvStatus> {
            Ok(())
        }
    }

    fn push_gsp_reply(
        host: &mut MockGspHost,
        msgq: &mut [u8],
        msgq_head: &mut u32,
        func_id: u32,
        start_seq: u32,
        status: u32,
        payload: &[u8],
    ) {
        let mut split = ContinuationSplitter::new(
            func_id,
            payload,
            start_seq,
            0,
            GSP_PACKET_MAX_RPC_BYTES,
        )
        .unwrap();
        let mut frame = [0u8; MSG_PAGE_BYTES];
        let mut first = true;
        while let Some((mut hdr, chunk)) = split.next_chunk() {
            hdr.rpc_result = if first { status } else { 0 };
            hdr.rpc_result_private = 0;
            first = false;
            let (len, _) = pack_message(&mut frame, hdr.sequence, &hdr, chunk).unwrap();
            *msgq_head = gsp_transport::write_ring_pages(
                msgq,
                GSP_RING_PAGES,
                *msgq_head,
                &frame[..len],
            )
            .unwrap();
            host.set_reg(msgq_head_reg(0).unwrap(), *msgq_head);
        }
    }

    #[test]
    fn gsp_rpc_engine_end_to_end_and_continuation_roundtrip() {
        let mut host = MockGspHost::new();
        let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 16);
        let mut cmdq = [0u8; GSP_RING_BYTES];
        let mut msgq = [0u8; GSP_RING_BYTES];
        let mut scratch = [0u8; GSP_SCRATCH_BYTES];
        let mut tx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut rx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut msgq_head = 0u32;

        // 1. ALLOC_ROOT (0x02): pre-queue synthetic GSP reply at seq 0
        let root_reply = [0u8; ALLOC_ROOT_PAYLOAD_BYTES];
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::ALLOC_ROOT,
            0,
            0,
            &root_reply,
        );
        let st = eng
            .alloc_root(
                &mut host,
                &mut cmdq,
                &msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                0xc1d0_0001,
                4242,
                b"cuda",
            )
            .unwrap();
        assert_eq!(st, NvStatus::OK);
        assert_eq!(host.regs[MockGspHost::idx(cmdq_head_reg(0).unwrap())], 1);
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, 1);

        // Verify TX frame in cmdq[0..MSG_PAGE_BYTES]
        let (_seq, tx_rpc, tx_body) = unpack_message(&cmdq[..MSG_PAGE_BYTES]).unwrap();
        assert_eq!(tx_rpc.function, func::ALLOC_ROOT);
        assert_eq!(AllocRootPayload::decode(tx_body).unwrap().client, 0xc1d0_0001);

        // 2. MAP_MEMORY_DMA (0x0e): synthetic GSP assigns GPU VA 0x7f00_1000_0000
        let mut mdma = MapMemoryDmaPayload {
            client: 0xc1d0_0001,
            device: 0x0001_0001,
            dma: 0x0002_0001,
            memory: 0x0003_0001,
            offset: 0,
            length: 0x10000,
            flags: 0,
            dma_offset: 0,
        };
        let mut mdma_reply = [0u8; MAP_MEMORY_DMA_PAYLOAD_BYTES];
        let mut mdma_out = mdma;
        mdma_out.dma_offset = 0x0000_7f00_1000_0000;
        mdma_out.encode(&mut mdma_reply).unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::MAP_MEMORY_DMA,
            1,
            0,
            &mdma_reply,
        );
        let st = eng
            .map_memory_dma(
                &mut host,
                &mut cmdq,
                &msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                &mut mdma,
            )
            .unwrap();
        assert_eq!(st, NvStatus::OK);
        assert_eq!(mdma.dma_offset, 0x0000_7f00_1000_0000);
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, 2);

        // 3. Multi-page CONTINUATION_RECORD (0x47) GSP_RM_CONTROL (0x4c) round-trip (6000B payload)
        let mut big_params = [0u8; 6000];
        for (i, b) in big_params.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(13).wrapping_add(5);
        }
        let mut reply_params = big_params;
        reply_params[0] ^= 0xff;
        let hdr = RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x0002_0001,
            cmd: 0x2080_0102,
            status: 0,
            params_size: big_params.len() as u32,
        };
        let mut ctrl_reply = [0u8; RM_CONTROL_HEADER_BYTES + 6000];
        let total = hdr.encode(&reply_params, &mut ctrl_reply).unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::GSP_RM_CONTROL,
            2,
            0,
            &ctrl_reply[..total],
        );
        let st = eng
            .rm_control(
                &mut host,
                &mut cmdq,
                &msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                0xc1d0_0001,
                0x0002_0001,
                0x2080_0102,
                &mut big_params,
            )
            .unwrap();
        assert_eq!(st, NvStatus::OK);
        assert_eq!(big_params, reply_params);
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        // 4. UNLOADING_GUEST_DRIVER v1 (0x2f)
        let unload_reply = [0u8; UNLOADING_GUEST_DRIVER_V1_BYTES];
        let unload_seq = eng.indices.next_seq;
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::UNLOADING_GUEST_DRIVER,
            unload_seq,
            0,
            &unload_reply,
        );
        let st = eng
            .unloading_guest_driver(
                &mut host,
                &mut cmdq,
                &msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                false,
                false,
                0,
            )
            .unwrap();
        assert_eq!(st, NvStatus::OK);
        let _ = NV_PGSP_MSGQ_TAIL_0;
    }
}

