//! The `/dev/nvidia-uvm` ioctl interface of nvidia-uvm 580.178.04: command numbers,
//! parameter block sizes and field offsets.
//!
//! Evidence: the public source of the module (`uvm_ioctl.h`, `uvm_linux_ioctl.h`, the
//! routing table of `uvm_ioctl` in `uvm.c`), with sizes and offsets computed by the C
//! compiler from those headers (`tools/check_uvm_ioctl_layout.py`, record
//! `target/uvm/ioctl-layout.txt`, compared by `va_space_tests`). The sizes of the sixteen
//! commands libcuda issues also equal the captured request sizes of the original.
//!
//! The command number carries no size: the module copies `sizeof(params)` bytes in,
//! overwrites `rmStatus`, runs the handler and copies the whole block back. The ioctl
//! system call itself returns 0 whenever that copy succeeded.
//!
//! The parameter blocks belong to the userspace release (`UvmAbi`): [`ROUTES`] and
//! [`EXT_ROUTES`] are the 580.178.04 interface, [`ROUTES_620`] and [`TOOLS_ROUTES_620`] the
//! 620.73.04 one (`uvm.c:1018-1060` and `uvm_tools.c:673-679` of open-gpu-kernel-modules
//! 620.73.04, sizes computed by `tools/check_uvm_ioctl_layout.py --abi 620`, record
//! `target/uvm/ioctl-layout-620.txt`). [`route_for`] picks the table.

/// The userspace release whose `/dev/nvidia-uvm` parameter blocks a file speaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UvmAbi {
    /// 580.178.04 (`ROUTES` + `EXT_ROUTES`), and every release this module has no
    /// separate table for.
    R580,
    /// 620.73.04 (`ROUTES_620` + `TOOLS_ROUTES_620`). The UVM headers and the routing
    /// table of 620.70.06 are identical to those of 620.73.04.
    R620,
}

impl UvmAbi {
    /// The release a driver version string such as `b"620.73.04"` names: `R620` when the
    /// major number (the digits before the first `.`) is 620, `R580` otherwise.
    ///
    /// The RM API node reports a driver version string to userspace
    /// (`NV_ESC_CHECK_VERSION_STR` and `NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION`); libcuda
    /// and NVML of one release talk to both nodes, so the UVM layouts follow it.
    pub fn for_driver_version(version: &[u8]) -> Self {
        let major = version
            .iter()
            .position(|&byte| byte == b'.')
            .map_or(version, |dot| &version[..dot]);
        if major == b"620" {
            Self::R620
        } else {
            Self::R580
        }
    }

    /// The release of the global driver version in `store` (`VersionStore::copy_version`):
    /// the version the RM API node reports to clients that did not negotiate their own.
    /// It is the `driver_version=` string as given or, with `driver_version=auto`, the
    /// version derived from `gsp_abi` until a client's `NV_ESC_CHECK_VERSION_STR` replaces
    /// it. A client that negotiated with `strict_version_check=0` is shown its own
    /// per-file version instead (`VersionStore::copy_effective`); that version is not
    /// consulted here.
    pub fn presented_by(store: &crate::rmapi::client::VersionStore) -> Self {
        let mut version = [0u8; 64];
        let len = store.copy_version(&mut version).min(63);
        Self::for_driver_version(&version[..len])
    }
}

/// One entry of the routing table of `uvm_ioctl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Route {
    pub command: u32,
    pub name: &'static str,
    /// `sizeof(<NAME>_PARAMS)`.
    pub size: usize,
    /// Offset of the `NV_STATUS rmStatus` member.
    pub status: usize,
    /// The handler runs only on a file whose `UVM_INITIALIZE` succeeded; otherwise
    /// `rmStatus` is `NV_ERR_ILLEGAL_ACTION`.
    pub needs_va_space: bool,
    /// The module allocates the block from the heap (`UVM_ROUTE_CMD_ALLOC_*`); a failed
    /// allocation makes the system call return `-ENOMEM`.
    pub heap: bool,
}

const fn route(
    command: u32,
    name: &'static str,
    size: usize,
    status: usize,
    needs_va_space: bool,
    heap: bool,
) -> Route {
    Route {
        command,
        name,
        size,
        status,
        needs_va_space,
        heap,
    }
}

pub const UVM_INITIALIZE: u32 = 0x3000_0001;
/// Accepted on any file and answered with 0 without touching user memory.
pub const UVM_DEINITIALIZE: u32 = 0x3000_0002;
pub const UVM_RESERVE_VA: u32 = 0x01;
pub const UVM_RELEASE_VA: u32 = 0x02;
pub const UVM_REGION_COMMIT: u32 = 0x03;
pub const UVM_REGION_DECOMMIT: u32 = 0x04;
pub const UVM_REGION_SET_STREAM: u32 = 0x05;
pub const UVM_SET_STREAM_RUNNING: u32 = 0x06;
pub const UVM_SET_STREAM_STOPPED: u32 = 0x07;
pub const UVM_RUN_TEST: u32 = 0x09;
pub const UVM_ADD_SESSION: u32 = 0x0a;
pub const UVM_REMOVE_SESSION: u32 = 0x0b;
pub const UVM_ENABLE_COUNTERS: u32 = 0x0c;
pub const UVM_MAP_COUNTER: u32 = 0x0d;
pub const UVM_CREATE_EVENT_QUEUE: u32 = 0x0e;
pub const UVM_REMOVE_EVENT_QUEUE: u32 = 0x0f;
pub const UVM_MAP_EVENT_QUEUE: u32 = 0x10;
pub const UVM_EVENT_CTRL: u32 = 0x11;
pub const UVM_REGISTER_MPS_SERVER: u32 = 0x12;
pub const UVM_REGISTER_MPS_CLIENT: u32 = 0x13;
pub const UVM_GET_GPU_UUID_TABLE: u32 = 0x14;
pub const UVM_CREATE_RANGE_GROUP: u32 = 0x17;
pub const UVM_MEM_MAP: u32 = 0x23;
pub const UVM_IS_8_SUPPORTED: u32 = 0x7ff;
pub const UVM_DESTROY_RANGE_GROUP: u32 = 0x18;
pub const UVM_REGISTER_GPU_VASPACE: u32 = 0x19;
pub const UVM_UNREGISTER_GPU_VASPACE: u32 = 0x1a;
pub const UVM_REGISTER_CHANNEL: u32 = 0x1b;
pub const UVM_UNREGISTER_CHANNEL: u32 = 0x1c;
pub const UVM_ENABLE_PEER_ACCESS: u32 = 0x1d;
pub const UVM_DISABLE_PEER_ACCESS: u32 = 0x1e;
pub const UVM_SET_RANGE_GROUP: u32 = 0x1f;
pub const UVM_MAP_EXTERNAL_ALLOCATION: u32 = 0x21;
pub const UVM_FREE: u32 = 0x22;
pub const UVM_REGISTER_GPU: u32 = 0x25;
pub const UVM_UNREGISTER_GPU: u32 = 0x26;
pub const UVM_PAGEABLE_MEM_ACCESS: u32 = 0x27;
pub const UVM_PREVENT_MIGRATION_RANGE_GROUPS: u32 = 0x28;
pub const UVM_ALLOW_MIGRATION_RANGE_GROUPS: u32 = 0x29;
pub const UVM_SET_PREFERRED_LOCATION: u32 = 0x2a;
pub const UVM_UNSET_PREFERRED_LOCATION: u32 = 0x2b;
pub const UVM_ENABLE_READ_DUPLICATION: u32 = 0x2c;
pub const UVM_DISABLE_READ_DUPLICATION: u32 = 0x2d;
pub const UVM_SET_ACCESSED_BY: u32 = 0x2e;
pub const UVM_UNSET_ACCESSED_BY: u32 = 0x2f;
pub const UVM_MIGRATE: u32 = 0x33;
pub const UVM_MIGRATE_RANGE_GROUP: u32 = 0x35;
pub const UVM_ENABLE_SYSTEM_WIDE_ATOMICS: u32 = 0x36;
pub const UVM_DISABLE_SYSTEM_WIDE_ATOMICS: u32 = 0x37;
pub const UVM_TOOLS_INIT_EVENT_TRACKER: u32 = 0x38;
pub const UVM_TOOLS_SET_NOTIFICATION_THRESHOLD: u32 = 0x39;
pub const UVM_TOOLS_EVENT_QUEUE_ENABLE_EVENTS: u32 = 0x3a;
pub const UVM_TOOLS_EVENT_QUEUE_DISABLE_EVENTS: u32 = 0x3b;
pub const UVM_TOOLS_ENABLE_COUNTERS: u32 = 0x3c;
pub const UVM_TOOLS_DISABLE_COUNTERS: u32 = 0x3d;
pub const UVM_TOOLS_READ_PROCESS_MEMORY: u32 = 0x3e;
pub const UVM_TOOLS_WRITE_PROCESS_MEMORY: u32 = 0x3f;
pub const UVM_TOOLS_GET_PROCESSOR_UUID_TABLE: u32 = 0x40;
pub const UVM_MAP_DYNAMIC_PARALLELISM_REGION: u32 = 0x41;
pub const UVM_UNMAP_EXTERNAL: u32 = 0x42;
pub const UVM_TOOLS_FLUSH_EVENTS: u32 = 0x43;
pub const UVM_ALLOC_SEMAPHORE_POOL: u32 = 0x44;
pub const UVM_CLEAN_UP_ZOMBIE_RESOURCES: u32 = 0x45;
pub const UVM_PAGEABLE_MEM_ACCESS_ON_GPU: u32 = 0x46;
pub const UVM_POPULATE_PAGEABLE: u32 = 0x47;
pub const UVM_VALIDATE_VA_RANGE: u32 = 0x48;
pub const UVM_CREATE_EXTERNAL_RANGE: u32 = 0x49;
pub const UVM_MAP_EXTERNAL_SPARSE: u32 = 0x4a;
pub const UVM_MM_INITIALIZE: u32 = 0x4b;
pub const UVM_TOOLS_INIT_EVENT_TRACKER_V2: u32 = 0x4c;
pub const UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2: u32 = 0x4d;
pub const UVM_ALLOC_DEVICE_P2P: u32 = 0x4e;
pub const UVM_CLEAR_ALL_ACCESS_COUNTERS: u32 = 0x4f;
pub const UVM_DISCARD: u32 = 0x50;
/// 620.73.04 only (`uvm_ioctl.h:939-1002`).
pub const UVM_QUERY_RESIDENCY: u32 = 0x51;
pub const UVM_IS_DMA_BUF_IMPORT_SUPPORTED: u32 = 0x52;
pub const UVM_IMPORT_DMA_BUF: u32 = 0x53;
pub const UVM_MAP_DMA_BUF: u32 = 0x54;
pub const UVM_UNMAP_DMA_BUF: u32 = 0x55;

/// `UVM_MAX_GPUS`: capacity of the per-GPU attribute arrays.
pub const MAX_GPUS: usize = 0x100;
/// `sizeof(UvmGpuMappingAttributes)`: UUID (16 bytes), mapping type, caching type, format
/// type, element bits, compression type.
pub const ATTRIBUTES_SIZE: usize = 0x24;
/// `UVM_INIT_FLAGS_MASK` of 580.178.04 (DISABLE_HMM | MULTI_PROCESS_SHARING_MODE).
pub const INIT_FLAGS_MASK: u64 = 3;
/// `UVM_INIT_FLAGS_MASK` of 620.73.04, which adds DISABLE_PAGEABLE_ACCESS
/// (`uvm_types.h:64-69`).
pub const INIT_FLAGS_MASK_620: u64 = 7;
pub const INIT_FLAGS_MULTI_PROCESS_SHARING_MODE: u64 = 2;
/// `UVM_INIT_FLAGS_DISABLE_PAGEABLE_ACCESS` (620.73.04 `uvm_types.h:68`). It is outside the
/// 580.178.04 mask, so only an `R620` VA space can carry it.
pub const INIT_FLAGS_DISABLE_PAGEABLE_ACCESS: u64 = 4;

/// The `UVM_INIT_FLAGS_MASK` of `abi`; `uvm_va_space_create` refuses any other bit with
/// `NV_ERR_INVALID_ARGUMENT` (620.73.04 `uvm_va_space.c:253-256`).
pub const fn init_flags_mask(abi: UvmAbi) -> u64 {
    match abi {
        UvmAbi::R580 => INIT_FLAGS_MASK,
        UvmAbi::R620 => INIT_FLAGS_MASK_620,
    }
}

/// The routing table of `uvm_ioctl`, in source order.
pub const ROUTES: [Route; 45] = [
    route(0x30000001, "UVM_INITIALIZE", 0x10, 0x8, false, false),
    route(0x4b, "UVM_MM_INITIALIZE", 0x8, 0x4, false, false),
    route(0x27, "UVM_PAGEABLE_MEM_ACCESS", 0x8, 0x4, true, false),
    route(
        0x46,
        "UVM_PAGEABLE_MEM_ACCESS_ON_GPU",
        0x18,
        0x14,
        true,
        false,
    ),
    route(0x25, "UVM_REGISTER_GPU", 0x28, 0x24, true, false),
    route(0x26, "UVM_UNREGISTER_GPU", 0x14, 0x10, true, false),
    route(0x17, "UVM_CREATE_RANGE_GROUP", 0x10, 0x8, true, false),
    route(0x18, "UVM_DESTROY_RANGE_GROUP", 0x10, 0x8, true, false),
    route(0x1d, "UVM_ENABLE_PEER_ACCESS", 0x24, 0x20, true, false),
    route(0x1e, "UVM_DISABLE_PEER_ACCESS", 0x24, 0x20, true, false),
    route(0x1f, "UVM_SET_RANGE_GROUP", 0x20, 0x18, true, false),
    route(0x49, "UVM_CREATE_EXTERNAL_RANGE", 0x18, 0x10, true, false),
    route(
        0x21,
        "UVM_MAP_EXTERNAL_ALLOCATION",
        0x2430,
        0x242c,
        true,
        true,
    ),
    route(0x4a, "UVM_MAP_EXTERNAL_SPARSE", 0x28, 0x20, true, false),
    route(0x22, "UVM_FREE", 0x18, 0x10, true, false),
    route(0x50, "UVM_DISCARD", 0x20, 0x18, true, false),
    route(
        0x28,
        "UVM_PREVENT_MIGRATION_RANGE_GROUPS",
        0x110,
        0x108,
        true,
        false,
    ),
    route(
        0x29,
        "UVM_ALLOW_MIGRATION_RANGE_GROUPS",
        0x110,
        0x108,
        true,
        false,
    ),
    route(0x2a, "UVM_SET_PREFERRED_LOCATION", 0x28, 0x24, true, false),
    route(
        0x2b,
        "UVM_UNSET_PREFERRED_LOCATION",
        0x18,
        0x10,
        true,
        false,
    ),
    route(0x2e, "UVM_SET_ACCESSED_BY", 0x28, 0x20, true, false),
    route(0x2f, "UVM_UNSET_ACCESSED_BY", 0x28, 0x20, true, false),
    route(0x19, "UVM_REGISTER_GPU_VASPACE", 0x20, 0x1c, true, false),
    route(0x1a, "UVM_UNREGISTER_GPU_VASPACE", 0x14, 0x10, true, false),
    route(0x1b, "UVM_REGISTER_CHANNEL", 0x38, 0x30, true, false),
    route(0x1c, "UVM_UNREGISTER_CHANNEL", 0x1c, 0x18, true, false),
    route(0x2c, "UVM_ENABLE_READ_DUPLICATION", 0x18, 0x10, true, false),
    route(
        0x2d,
        "UVM_DISABLE_READ_DUPLICATION",
        0x18,
        0x10,
        true,
        false,
    ),
    route(0x33, "UVM_MIGRATE", 0x50, 0x48, true, false),
    route(
        0x36,
        "UVM_ENABLE_SYSTEM_WIDE_ATOMICS",
        0x14,
        0x10,
        true,
        false,
    ),
    route(
        0x37,
        "UVM_DISABLE_SYSTEM_WIDE_ATOMICS",
        0x14,
        0x10,
        true,
        false,
    ),
    route(
        0x3e,
        "UVM_TOOLS_READ_PROCESS_MEMORY",
        0x28,
        0x20,
        true,
        false,
    ),
    route(
        0x3f,
        "UVM_TOOLS_WRITE_PROCESS_MEMORY",
        0x28,
        0x20,
        true,
        false,
    ),
    route(
        0x40,
        "UVM_TOOLS_GET_PROCESSOR_UUID_TABLE",
        0x10,
        0x8,
        true,
        false,
    ),
    route(
        0x41,
        "UVM_MAP_DYNAMIC_PARALLELISM_REGION",
        0x28,
        0x20,
        true,
        false,
    ),
    route(0x42, "UVM_UNMAP_EXTERNAL", 0x28, 0x20, true, false),
    route(0x35, "UVM_MIGRATE_RANGE_GROUP", 0x20, 0x18, true, false),
    route(0x43, "UVM_TOOLS_FLUSH_EVENTS", 0x4, 0x0, true, false),
    route(0x44, "UVM_ALLOC_SEMAPHORE_POOL", 0x2420, 0x2418, true, true),
    route(0x45, "UVM_CLEAN_UP_ZOMBIE_RESOURCES", 0x4, 0x0, true, false),
    route(0x47, "UVM_POPULATE_PAGEABLE", 0x18, 0x14, true, false),
    route(0x48, "UVM_VALIDATE_VA_RANGE", 0x18, 0x10, true, false),
    route(
        0x4d,
        "UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2",
        0x10,
        0x8,
        true,
        false,
    ),
    route(0x4e, "UVM_ALLOC_DEVICE_P2P", 0x38, 0x34, true, false),
    route(0x4f, "UVM_CLEAR_ALL_ACCESS_COUNTERS", 0x4, 0x0, true, false),
];

/// Extended UVM ioctls (MPS, GPU UUID table, UVM_TOOLS, and legacy region/session/test ioctls)
/// verified against stock 580.178.04 `uvm_ioctl.h`.
pub const EXT_ROUTES: [Route; 28] = [
    route(0x01, "UVM_RESERVE_VA", 0x18, 0x10, true, false),
    route(0x02, "UVM_RELEASE_VA", 0x18, 0x10, true, false),
    route(0x03, "UVM_REGION_COMMIT", 0x30, 0x28, true, false),
    route(0x04, "UVM_REGION_DECOMMIT", 0x18, 0x10, true, false),
    route(0x05, "UVM_REGION_SET_STREAM", 0x30, 0x28, true, false),
    route(0x06, "UVM_SET_STREAM_RUNNING", 0x10, 0x08, true, false),
    route(0x07, "UVM_SET_STREAM_STOPPED", 0x110, 0x108, true, false),
    route(0x09, "UVM_RUN_TEST", 0x2c, 0x28, true, false),
    route(0x0a, "UVM_ADD_SESSION", 0x18, 0x14, true, false),
    route(0x0b, "UVM_REMOVE_SESSION", 0x08, 0x04, true, false),
    route(0x0c, "UVM_ENABLE_COUNTERS", 0x38c, 0x388, true, false),
    route(0x0d, "UVM_MAP_COUNTER", 0x30, 0x28, true, false),
    route(0x0e, "UVM_CREATE_EVENT_QUEUE", 0x20, 0x1c, true, false),
    route(0x0f, "UVM_REMOVE_EVENT_QUEUE", 0x0c, 0x08, true, false),
    route(0x10, "UVM_MAP_EVENT_QUEUE", 0x38, 0x30, true, false),
    route(0x11, "UVM_EVENT_CTRL", 0x14, 0x10, true, false),
    route(0x12, "UVM_REGISTER_MPS_SERVER", 0x218, 0x210, true, false),
    route(0x13, "UVM_REGISTER_MPS_CLIENT", 0x10, 0x08, true, false),
    route(0x14, "UVM_GET_GPU_UUID_TABLE", 0x208, 0x204, true, false),
    route(0x23, "UVM_MEM_MAP", 0x18, 0x10, true, false),
    route(
        0x38,
        "UVM_TOOLS_INIT_EVENT_TRACKER",
        0x38,
        0x30,
        false,
        false,
    ),
    route(
        0x39,
        "UVM_TOOLS_SET_NOTIFICATION_THRESHOLD",
        0x08,
        0x04,
        false,
        false,
    ),
    route(
        0x3a,
        "UVM_TOOLS_EVENT_QUEUE_ENABLE_EVENTS",
        0x10,
        0x08,
        false,
        false,
    ),
    route(
        0x3b,
        "UVM_TOOLS_EVENT_QUEUE_DISABLE_EVENTS",
        0x10,
        0x08,
        false,
        false,
    ),
    route(0x3c, "UVM_TOOLS_ENABLE_COUNTERS", 0x10, 0x08, false, false),
    route(0x3d, "UVM_TOOLS_DISABLE_COUNTERS", 0x10, 0x08, false, false),
    route(
        0x4c,
        "UVM_TOOLS_INIT_EVENT_TRACKER_V2",
        0x38,
        0x30,
        false,
        false,
    ),
    route(0x7ff, "UVM_IS_8_SUPPORTED", 0x08, 0x04, true, false),
];

/// The routing table of `uvm_ioctl` in 620.73.04 (`uvm.c:1018-1060`), in source order.
///
/// Against [`ROUTES`]:
/// * `UVM_FREE` is `{base, rmStatus}`, 0x10 bytes (`uvm_ioctl.h:383-388`; 580.178.04
///   `{base, length, rmStatus}`, `uvm_ioctl.h:509-515`), and `UVM_UNREGISTER_CHANNEL` is
///   `{hClient, hChannel, rmStatus}`, 0xc bytes (`uvm_ioctl.h:329-336`; 580.178.04 starts
///   with the GPU UUID, `uvm_ioctl.h:441-449`). Every other command both tables route has
///   the same size, `rmStatus` offset, init check and storage.
/// * The range-group and system-wide-atomics commands are gone: `uvm_ioctl` passes them to
///   `uvm_test_ioctl`, which answers `-ENOSYS` without `uvm_enable_builtin_tests`
///   (`uvm.c:1064`, `uvm_test.c:257-263`).
/// * `UVM_QUERY_RESIDENCY` and the four DMA-BUF commands are new.
pub const ROUTES_620: [Route; 42] = [
    route(0x30000001, "UVM_INITIALIZE", 0x10, 0x8, false, false),
    route(0x4b, "UVM_MM_INITIALIZE", 0x8, 0x4, false, false),
    route(0x27, "UVM_PAGEABLE_MEM_ACCESS", 0x8, 0x4, true, false),
    route(
        0x46,
        "UVM_PAGEABLE_MEM_ACCESS_ON_GPU",
        0x18,
        0x14,
        true,
        false,
    ),
    route(0x25, "UVM_REGISTER_GPU", 0x28, 0x24, true, false),
    route(0x26, "UVM_UNREGISTER_GPU", 0x14, 0x10, true, false),
    route(0x1d, "UVM_ENABLE_PEER_ACCESS", 0x24, 0x20, true, false),
    route(0x1e, "UVM_DISABLE_PEER_ACCESS", 0x24, 0x20, true, false),
    route(0x49, "UVM_CREATE_EXTERNAL_RANGE", 0x18, 0x10, true, false),
    route(
        0x21,
        "UVM_MAP_EXTERNAL_ALLOCATION",
        0x2430,
        0x242c,
        true,
        true,
    ),
    route(0x4a, "UVM_MAP_EXTERNAL_SPARSE", 0x28, 0x20, true, false),
    route(
        0x52,
        "UVM_IS_DMA_BUF_IMPORT_SUPPORTED",
        0x8,
        0x4,
        true,
        false,
    ),
    route(0x53, "UVM_IMPORT_DMA_BUF", 0x18, 0x14, true, false),
    route(0x54, "UVM_MAP_DMA_BUF", 0x28, 0x20, true, false),
    route(0x55, "UVM_UNMAP_DMA_BUF", 0x28, 0x20, true, false),
    route(0x22, "UVM_FREE", 0x10, 0x8, true, false),
    route(0x50, "UVM_DISCARD", 0x20, 0x18, true, false),
    route(0x2a, "UVM_SET_PREFERRED_LOCATION", 0x28, 0x24, true, false),
    route(
        0x2b,
        "UVM_UNSET_PREFERRED_LOCATION",
        0x18,
        0x10,
        true,
        false,
    ),
    route(0x2e, "UVM_SET_ACCESSED_BY", 0x28, 0x20, true, false),
    route(0x2f, "UVM_UNSET_ACCESSED_BY", 0x28, 0x20, true, false),
    route(0x19, "UVM_REGISTER_GPU_VASPACE", 0x20, 0x1c, true, false),
    route(0x1a, "UVM_UNREGISTER_GPU_VASPACE", 0x14, 0x10, true, false),
    route(0x1b, "UVM_REGISTER_CHANNEL", 0x38, 0x30, true, false),
    route(0x1c, "UVM_UNREGISTER_CHANNEL", 0xc, 0x8, true, false),
    route(0x2c, "UVM_ENABLE_READ_DUPLICATION", 0x18, 0x10, true, false),
    route(
        0x2d,
        "UVM_DISABLE_READ_DUPLICATION",
        0x18,
        0x10,
        true,
        false,
    ),
    route(0x33, "UVM_MIGRATE", 0x50, 0x48, true, false),
    route(
        0x3e,
        "UVM_TOOLS_READ_PROCESS_MEMORY",
        0x28,
        0x20,
        true,
        false,
    ),
    route(
        0x3f,
        "UVM_TOOLS_WRITE_PROCESS_MEMORY",
        0x28,
        0x20,
        true,
        false,
    ),
    route(
        0x40,
        "UVM_TOOLS_GET_PROCESSOR_UUID_TABLE",
        0x10,
        0x8,
        true,
        false,
    ),
    route(
        0x41,
        "UVM_MAP_DYNAMIC_PARALLELISM_REGION",
        0x28,
        0x20,
        true,
        false,
    ),
    route(0x42, "UVM_UNMAP_EXTERNAL", 0x28, 0x20, true, false),
    route(0x43, "UVM_TOOLS_FLUSH_EVENTS", 0x4, 0x0, true, false),
    route(0x44, "UVM_ALLOC_SEMAPHORE_POOL", 0x2420, 0x2418, true, true),
    route(0x45, "UVM_CLEAN_UP_ZOMBIE_RESOURCES", 0x4, 0x0, true, false),
    route(0x47, "UVM_POPULATE_PAGEABLE", 0x18, 0x14, true, false),
    route(0x48, "UVM_VALIDATE_VA_RANGE", 0x18, 0x10, true, false),
    route(
        0x4d,
        "UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2",
        0x10,
        0x8,
        true,
        false,
    ),
    route(0x4e, "UVM_ALLOC_DEVICE_P2P", 0x38, 0x34, true, false),
    route(0x4f, "UVM_CLEAR_ALL_ACCESS_COUNTERS", 0x4, 0x0, true, false),
    route(0x51, "UVM_QUERY_RESIDENCY", 0x50, 0x4c, true, false),
];

/// The routing table of `uvm_tools_unlocked_ioctl` in 620.73.04 (`uvm_tools.c:670-685`).
/// Stock serves these on `/dev/nvidia-uvm-tools`; this module serves them on its one UVM
/// node, like the same seven commands of [`EXT_ROUTES`], without the VA space check
/// (`UVM_ROUTE_CMD_STACK_NO_INIT_CHECK`). Sizes and `rmStatus` offsets equal 580.178.04.
pub const TOOLS_ROUTES_620: [Route; 7] = [
    route(
        0x38,
        "UVM_TOOLS_INIT_EVENT_TRACKER",
        0x38,
        0x30,
        false,
        false,
    ),
    route(
        0x39,
        "UVM_TOOLS_SET_NOTIFICATION_THRESHOLD",
        0x08,
        0x04,
        false,
        false,
    ),
    route(
        0x3a,
        "UVM_TOOLS_EVENT_QUEUE_ENABLE_EVENTS",
        0x10,
        0x08,
        false,
        false,
    ),
    route(
        0x3b,
        "UVM_TOOLS_EVENT_QUEUE_DISABLE_EVENTS",
        0x10,
        0x08,
        false,
        false,
    ),
    route(0x3c, "UVM_TOOLS_ENABLE_COUNTERS", 0x10, 0x08, false, false),
    route(0x3d, "UVM_TOOLS_DISABLE_COUNTERS", 0x10, 0x08, false, false),
    route(
        0x4c,
        "UVM_TOOLS_INIT_EVENT_TRACKER_V2",
        0x38,
        0x30,
        false,
        false,
    ),
];

/// The 580.178.04 route of `command` (main table, then the extension table).
pub fn route_of(command: u32) -> Option<&'static Route> {
    route_for(UvmAbi::R580, command)
}

/// The route of `command` in the interface of `abi`.
pub fn route_for(abi: UvmAbi, command: u32) -> Option<&'static Route> {
    match abi {
        UvmAbi::R580 => ROUTES
            .iter()
            .chain(EXT_ROUTES.iter())
            .find(|route| route.command == command),
        UvmAbi::R620 => ROUTES_620
            .iter()
            .chain(TOOLS_ROUTES_620.iter())
            .find(|route| route.command == command),
    }
}

/// Linux error numbers the module returns from the system call itself.
pub mod errno {
    pub const ENOSYS: i32 = 38;
    pub const EBADFD: i32 = 77;
    pub const EINVAL: i32 = 22;
    pub const EOPNOTSUPP: i32 = 95;
}

pub fn get32(block: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(block[offset..offset + 4].try_into().unwrap())
}

pub fn get64(block: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(block[offset..offset + 8].try_into().unwrap())
}

pub fn put32(block: &mut [u8], offset: usize, value: u32) {
    block[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

pub fn put64(block: &mut [u8], offset: usize, value: u64) {
    block[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

pub fn uuid(block: &[u8], offset: usize) -> [u8; 16] {
    block[offset..offset + 16].try_into().unwrap()
}

/// `UvmGpuMappingAttributes` as the handlers read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappingAttributes {
    pub gpu_uuid: [u8; 16],
    pub mapping_type: u32,
    pub caching_type: u32,
    pub format_type: u32,
    pub element_bits: u32,
    pub compression_type: u32,
}

impl MappingAttributes {
    pub fn read(block: &[u8], offset: usize) -> Self {
        Self {
            gpu_uuid: uuid(block, offset),
            mapping_type: get32(block, offset + 0x10),
            caching_type: get32(block, offset + 0x14),
            format_type: get32(block, offset + 0x18),
            element_bits: get32(block, offset + 0x1c),
            compression_type: get32(block, offset + 0x20),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uvm_tools_device_ioctls_do_not_require_va_space() {
        // Matches stock uvm_tools.c:675-681 (UVM_ROUTE_CMD_STACK_NO_INIT_CHECK).
        for cmd in [
            UVM_TOOLS_INIT_EVENT_TRACKER,
            UVM_TOOLS_SET_NOTIFICATION_THRESHOLD,
            UVM_TOOLS_EVENT_QUEUE_ENABLE_EVENTS,
            UVM_TOOLS_EVENT_QUEUE_DISABLE_EVENTS,
            UVM_TOOLS_ENABLE_COUNTERS,
            UVM_TOOLS_DISABLE_COUNTERS,
            UVM_TOOLS_INIT_EVENT_TRACKER_V2,
        ] {
            let r = route_of(cmd).expect("tools route must exist");
            assert!(
                !r.needs_va_space,
                "{} must not require UVM_INITIALIZE",
                r.name
            );
        }

        // Main-device tools ioctls in uvm.c remain VA-space-bound (UVM_ROUTE_CMD_STACK_INIT_CHECK).
        for cmd in [
            UVM_TOOLS_READ_PROCESS_MEMORY,
            UVM_TOOLS_WRITE_PROCESS_MEMORY,
            UVM_TOOLS_GET_PROCESSOR_UUID_TABLE,
            UVM_TOOLS_FLUSH_EVENTS,
            UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2,
        ] {
            let r = route_of(cmd).expect("main-device tools route must exist");
            assert!(r.needs_va_space, "{} must require UVM_INITIALIZE", r.name);
        }
    }

    #[test]
    fn uvm_tools_device_ioctls_stay_routed_without_va_space_for_620() {
        // 620.73.04 uvm_tools.c:673-679 routes the same seven commands with
        // UVM_ROUTE_CMD_STACK_NO_INIT_CHECK; their blocks did not change.
        assert_eq!(TOOLS_ROUTES_620.len(), 7);
        for route in TOOLS_ROUTES_620.iter() {
            assert_eq!(route_for(UvmAbi::R620, route.command), Some(route));
            assert!(!route.needs_va_space, "{}", route.name);
            assert_eq!(route_of(route.command), Some(route), "{}", route.name);
        }
        // The main-device tools commands of uvm.c:1047-1057 keep the init check.
        for cmd in [
            UVM_TOOLS_READ_PROCESS_MEMORY,
            UVM_TOOLS_WRITE_PROCESS_MEMORY,
            UVM_TOOLS_GET_PROCESSOR_UUID_TABLE,
            UVM_TOOLS_FLUSH_EVENTS,
            UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2,
        ] {
            assert!(route_for(UvmAbi::R620, cmd).unwrap().needs_va_space);
        }
    }

    #[test]
    fn uvm_abi_follows_the_global_driver_version() {
        use crate::rmapi::client::VersionStore;
        use nv_rs_abi::{RmApiVersion, Wire};
        // A client's NV_ESC_CHECK_VERSION_STR (cmd 0, exact): its status, and whether the
        // version recorded for the client's file is `version`.
        let negotiate = |store: &VersionStore, version: &[u8]| {
            let mut text = [0u8; 64];
            text[..version.len()].copy_from_slice(version);
            let mut request = [0u8; RmApiVersion::SIZE];
            RmApiVersion {
                cmd: 0,
                reply: 0,
                version_string: text,
            }
            .encode(&mut request)
            .unwrap();
            let mut recorded = false;
            let rc = store.perform_version_check(&mut request, None, |negotiated| {
                recorded = negotiated == version;
                true
            });
            (rc, recorded)
        };
        // What 0x101/0x13e and a version query show a client that negotiated `version`.
        let shown = |store: &VersionStore, version: &[u8]| {
            let mut out = [0u8; 64];
            let len = store.copy_effective(&mut out, Some(version));
            out[..len] == *version
        };
        // Nothing configured: the store reports DRIVER_VERSION, 580.178.04.
        let store = VersionStore::new();
        assert_eq!(UvmAbi::presented_by(&store), UvmAbi::R580);
        // driver_version=auto with gsp_abi=620 (nv_rs_rmapi_set_driver_version).
        store.set_auto_mode(true);
        store.set_configured(b"620.73.04");
        store.set_override(b"620.73.04");
        assert_eq!(UvmAbi::presented_by(&store), UvmAbi::R620);
        // In auto mode a 580 client's version check replaces the global version.
        assert_eq!(negotiate(&store, b"580.178.04"), (0, true));
        assert_eq!(UvmAbi::presented_by(&store), UvmAbi::R580);
        // An explicit strict driver_version= is the global version.
        let strict = VersionStore::new();
        strict.set_strict_check(true);
        strict.set_configured(b"620.73.04");
        strict.set_override(b"620.73.04");
        assert_eq!(UvmAbi::presented_by(&strict), UvmAbi::R620);
        // An explicit driver_version= with strict_version_check=0: a client of another
        // release is accepted and shown its own version on its file, but the global
        // version, and with it the UVM table, stays the configured one.
        for (configured, client, abi) in [
            (&b"620.73.04"[..], &b"580.178.04"[..], UvmAbi::R620),
            (b"580.178.04", b"620.73.04", UvmAbi::R580),
        ] {
            let explicit = VersionStore::new();
            explicit.set_configured(configured);
            explicit.set_override(configured);
            assert_eq!(negotiate(&explicit, client), (0, true));
            assert!(shown(&explicit, client));
            assert_eq!(UvmAbi::presented_by(&explicit), abi);
        }
    }

    #[test]
    fn uvm_abi_follows_the_major_of_the_reported_driver_version() {
        for (version, abi) in [
            (&b"620.73.04"[..], UvmAbi::R620),
            (b"620.70.06", UvmAbi::R620),
            (b"620", UvmAbi::R620),
            (b"580.178.04", UvmAbi::R580),
            (b"580.196.07", UvmAbi::R580),
            (b"570.124.06", UvmAbi::R580),
            (b"6200.1", UvmAbi::R580),
            (b"62.0", UvmAbi::R580),
            (b"", UvmAbi::R580),
        ] {
            assert_eq!(UvmAbi::for_driver_version(version), abi, "{version:?}");
        }
    }
}
