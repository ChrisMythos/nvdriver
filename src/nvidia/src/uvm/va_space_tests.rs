//! Tests of the CPU side of the UVM file interface.
//!
//! * Unit cases transcribed from the public source of nvidia-uvm 580.178.04 (class [S]):
//!   each names the function whose rule it checks. They are not an oracle of the loaded
//!   module; the capture replay below is the only comparison with observed behaviour.
//! * `ioctl_layout_matches_the_public_headers` (ignored): the routing table and the field
//!   offsets the handlers use against `target/uvm/ioctl-layout.txt`.
//! * `captured_uvm_requests_are_answered_as_by_the_original` (ignored): the 192 UVM ioctls
//!   of a captured libcuda run on the original driver, replied byte for byte.
use super::gpu_ops::Unavailable;
use super::ioctl::{self, put32, put64, ClientAbi, MappingAttributes};
use super::status;
use super::va_space::*;
use nv_rs_abi::NvStatus;
extern crate std;
use std::{format, string::String, vec, vec::Vec};

type TestFile = File<64, 40>;
const ENV: Environment = Environment::PROPRIETARY_BUILD;
const MM_ENV: Environment = Environment {
    va_space_mm: true,
    pageable_memory: true,
    ..Environment::PROPRIETARY_BUILD
};
const UUID_A: [u8; 16] = [0xa1; 16];
const UUID_B: [u8; 16] = [0xb2; 16];
const UUID_C: [u8; 16] = [0xc3; 16];

/// A backend that accepts everything, records what it was asked and fails one operation
/// on request.
#[derive(Default)]
struct Mock {
    log: Vec<String>,
    fail: Option<(&'static str, NvStatus)>,
    known: Vec<[u8; 16]>,
    next_token: u64,
    /// Resources `retain_channel` reports, by channel object handle.
    channels: Vec<(u32, Option<u32>, Vec<ChannelResource>)>,
    /// UVM_QUERY_RESIDENCY: the user's (pageAddresses, pageStatus) entries; the status of
    /// copying them (`None`: NV_OK, or INVALID_ARGUMENT, a fault, past the entries there are);
    /// nr_node_ids (`None`: 1); the populated managed pages as (first, last address, node).
    samples: Vec<(u64, i32)>,
    samples_status: Option<NvStatus>,
    numa_nodes: Option<u32>,
    managed_pages: Vec<(u64, u64, i32)>,
    /// `flush_channel_maps` calls: the GPU VA space and how many `log` entries preceded it.
    channel_flushes: Vec<(u64, usize)>,
    /// The references external mappings hold, by pin (pin `n` is entry `n - 1`): the RM memory
    /// object each dups and how many mapping pieces share it. Kept out of `log`.
    pins: Vec<(u32, u32)>,
    /// The pins whose last reference went (`FreeDupedHandle`), in order, with the `log` length at
    /// that moment (the unmap of the last piece is logged before).
    freed_pins: Vec<(u32, usize)>,
    /// `managed_range_tracked`: the backend follows VMA splits (the kernel's `uvm_managed=1`).
    tracked: bool,
    /// The backend populates lazily (the kernel's `uvm_managed=2`, managed plan S4b): `managed_map_accessed_by` and
    /// `managed_populate_cpu` are its own (logged); otherwise their defaults run.
    lazy: bool,
}

impl Mock {
    /// References of `pin` still held.
    fn refs(&self, pin: u32) -> u32 {
        self.pins[pin as usize - 1].1
    }
    /// Pins with references still held.
    fn live_pins(&self) -> usize {
        self.pins.iter().filter(|(_, refs)| *refs != 0).count()
    }
}

impl Mock {
    fn step(&mut self, name: &'static str, text: String) -> NvStatus {
        self.log.push(text);
        match self.fail {
            Some((failing, result)) if failing == name => result,
            _ => status::OK,
        }
    }
    fn taken(&mut self) -> Vec<String> {
        core::mem::take(&mut self.log)
    }
}

impl Backend for Mock {
    fn retain_gpu(
        &mut self,
        uuid: &[u8; 16],
        rm: &RmUserObject,
    ) -> Result<Result<GpuProperties, NvStatus>, Unavailable> {
        let result = self.step(
            "retain_gpu",
            format!("retain_gpu {:x} {:x}", uuid[0], rm.client),
        );
        if result != status::OK {
            return Ok(Err(result));
        }
        let id = match self.known.iter().position(|known| known == uuid) {
            Some(id) => id,
            None => {
                self.known.push(*uuid);
                self.known.len() - 1
            }
        };
        Ok(Ok(GpuProperties::volta(id as u8, *uuid)))
    }
    fn release_gpu(&mut self, gpu: u8) -> Result<(), Unavailable> {
        self.log.push(format!("release_gpu {gpu}"));
        Ok(())
    }
    fn create_gpu_va_space(
        &mut self,
        gpu: u8,
        rm: &RmUserObject,
    ) -> Result<Result<u64, NvStatus>, Unavailable> {
        self.next_token += 1;
        let token = 0x100 + self.next_token;
        let result = self.step(
            "create_gpu_va_space",
            format!(
                "create_gpu_va_space {gpu} {:x} {:x} -> {token:x}",
                rm.client, rm.object
            ),
        );
        Ok(if result == status::OK {
            Ok(token)
        } else {
            Err(result)
        })
    }
    fn set_page_directory(&mut self, token: u64) -> Result<NvStatus, Unavailable> {
        Ok(self.step(
            "set_page_directory",
            format!("set_page_directory {token:x}"),
        ))
    }
    fn destroy_gpu_va_space(&mut self, token: u64) -> Result<(), Unavailable> {
        self.log.push(format!("destroy_gpu_va_space {token:x}"));
        Ok(())
    }
    fn map_external(
        &mut self,
        token: u64,
        memory: &RmUserObject,
        base: u64,
        length: u64,
        offset: u64,
        attributes: &MappingAttributes,
    ) -> Result<Result<u32, NvStatus>, Unavailable> {
        let result = self.step(
            "map_external",
            format!(
                "map_external {token:x} {:x} {base:x} {length:x} {offset:x} {}",
                memory.object, attributes.mapping_type
            ),
        );
        if result != status::OK {
            return Ok(Err(result));
        }
        self.pins.push((memory.object, 1));
        Ok(Ok(self.pins.len() as u32))
    }
    fn unmap_external(&mut self, token: u64, base: u64, length: u64) -> Result<(), Unavailable> {
        self.log
            .push(format!("unmap_external {token:x} {base:x} {length:x}"));
        Ok(())
    }
    fn retain_external(&mut self, pin: u32) -> Result<(), Unavailable> {
        let entry = &mut self.pins[pin as usize - 1];
        assert_ne!(entry.1, 0, "retain of freed pin {pin}");
        entry.1 += 1;
        Ok(())
    }
    fn release_external(&mut self, pin: u32) -> Result<(), Unavailable> {
        let entry = &mut self.pins[pin as usize - 1];
        assert_ne!(entry.1, 0, "release of freed pin {pin}");
        entry.1 -= 1;
        if entry.1 == 0 {
            self.freed_pins.push((pin, self.log.len()));
        }
        Ok(())
    }
    fn retain_channel(
        &mut self,
        token: u64,
        channel: &RmUserObject,
    ) -> Result<Result<ChannelInfo, NvStatus>, Unavailable> {
        let result = self.step(
            "retain_channel",
            format!("retain_channel {token:x} {:x}", channel.object),
        );
        if result != status::OK {
            return Ok(Err(result));
        }
        let mut info = ChannelInfo {
            token: 0x9000 + u64::from(channel.object),
            runlist_id: 0,
            tsg: None,
            resources: [ChannelResource::default(); MAX_CHANNEL_RESOURCES],
            resource_count: 0,
            instance: ChannelInstance::NONE,
        };
        if let Some((_, tsg, resources)) =
            self.channels.iter().find(|entry| entry.0 == channel.object)
        {
            info.tsg = *tsg;
            info.resource_count = resources.len();
            info.resources[..resources.len()].copy_from_slice(resources);
        }
        Ok(Ok(info))
    }
    fn map_channel_resource(
        &mut self,
        token: u64,
        resource: &ChannelResource,
        va: u64,
    ) -> Result<NvStatus, Unavailable> {
        Ok(self.step(
            "map_channel_resource",
            format!("map_channel_resource {token:x} {} {va:x}", resource.id),
        ))
    }
    fn flush_channel_maps(&mut self, token: u64) -> Result<(), Unavailable> {
        self.channel_flushes.push((token, self.log.len()));
        Ok(())
    }
    fn unmap_channel_resource(
        &mut self,
        token: u64,
        va: u64,
        size: u64,
    ) -> Result<(), Unavailable> {
        self.log
            .push(format!("unmap_channel_resource {token:x} {va:x} {size:x}"));
        Ok(())
    }
    fn bind_channel(
        &mut self,
        channel: u64,
        bindings: &[(u32, u64)],
    ) -> Result<NvStatus, Unavailable> {
        let pairs: Vec<String> = bindings
            .iter()
            .map(|(id, va)| format!("{id}@{va:x}"))
            .collect();
        Ok(self.step(
            "bind_channel",
            format!("bind_channel {channel:x} {}", pairs.join(",")),
        ))
    }
    fn stop_channel(&mut self, channel: u64) -> Result<(), Unavailable> {
        self.log.push(format!("stop_channel {channel:x}"));
        Ok(())
    }
    fn release_channel(&mut self, channel: u64) -> Result<(), Unavailable> {
        self.log.push(format!("release_channel {channel:x}"));
        Ok(())
    }
    fn semaphore_pool_alloc(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        Ok(self.step("pool_alloc", format!("pool_alloc {base:x} {length:x}")))
    }
    fn semaphore_pool_map_kernel(&mut self, base: u64, gpu: u8) -> Result<NvStatus, Unavailable> {
        Ok(self.step("pool_map_kernel", format!("pool_map_kernel {base:x} {gpu}")))
    }
    fn semaphore_pool_map_user(
        &mut self,
        base: u64,
        token: u64,
        protection: Protection,
        cacheable: bool,
    ) -> Result<NvStatus, Unavailable> {
        Ok(self.step(
            "pool_map_user",
            format!("pool_map_user {base:x} {token:x} {protection:?} {cacheable}"),
        ))
    }
    fn semaphore_pool_unmap_user(&mut self, base: u64, token: u64) -> Result<(), Unavailable> {
        self.log.push(format!("pool_unmap_user {base:x} {token:x}"));
        Ok(())
    }
    fn semaphore_pool_map_cpu(&mut self, base: u64) -> Result<NvStatus, Unavailable> {
        Ok(self.step("pool_map_cpu", format!("pool_map_cpu {base:x}")))
    }
    fn semaphore_pool_free(&mut self, base: u64) -> Result<(), Unavailable> {
        self.log.push(format!("pool_free {base:x}"));
        Ok(())
    }
    fn map_sked_reflected(
        &mut self,
        token: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        Ok(self.step(
            "map_sked",
            format!("map_sked {token:x} {base:x} {length:x}"),
        ))
    }
    fn managed_prefetch_gpu(
        &mut self,
        token: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        Ok(self.step(
            "managed_prefetch_gpu",
            format!("managed_prefetch_gpu {token:x} {base:x} {length:x}"),
        ))
    }
    fn managed_unmap_gpu(&mut self, token: u64, base: u64, length: u64) -> Result<(), Unavailable> {
        self.log
            .push(format!("managed_unmap_gpu {token:x} {base:x} {length:x}"));
        Ok(())
    }
    fn managed_map_cpu_gpu(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        Ok(self.step(
            "managed_map_cpu_gpu",
            format!("managed_map_cpu_gpu {base:x} {length:x}"),
        ))
    }
    fn managed_unmap(&mut self, base: u64) -> Result<(), Unavailable> {
        self.log.push(format!("managed_unmap {base:x}"));
        Ok(())
    }
    fn managed_range_tracked(&mut self, _base: u64) -> bool {
        self.tracked
    }
    fn managed_map_accessed_by(
        &mut self,
        token: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        if !self.lazy {
            return self.managed_prefetch_gpu(token, base, length);
        }
        Ok(self.step(
            "managed_map_accessed_by",
            format!("managed_map_accessed_by {token:x} {base:x} {length:x}"),
        ))
    }
    fn managed_populate_cpu(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        if !self.lazy {
            return Ok(status::OK);
        }
        Ok(self.step(
            "managed_populate_cpu",
            format!("managed_populate_cpu {base:x} {length:x}"),
        ))
    }
    fn managed_unmap_range(&mut self, start: u64, end: u64) -> Result<(), Unavailable> {
        self.log
            .push(format!("managed_unmap_range {start:x} {end:x}"));
        Ok(())
    }
    fn semaphore_pool_release(&mut self, addr: u64, payload: u32) -> Result<NvStatus, Unavailable> {
        Ok(self.step(
            "semaphore_pool_release",
            format!("semaphore_pool_release {addr:x} {payload:#x}"),
        ))
    }
    fn unmap_sked_reflected(
        &mut self,
        token: u64,
        base: u64,
        length: u64,
    ) -> Result<(), Unavailable> {
        self.log
            .push(format!("unmap_sked {token:x} {base:x} {length:x}"));
        Ok(())
    }
    fn residency_samples(
        &mut self,
        page_addresses: u64,
        page_status: u64,
        count: u64,
    ) -> Result<NvStatus, Unavailable> {
        self.log.push(format!(
            "residency_samples {page_addresses:x} {page_status:x} {count}"
        ));
        Ok(match self.samples_status {
            Some(result) => result,
            None if count > self.samples.len() as u64 => status::INVALID_ARGUMENT,
            None => status::OK,
        })
    }
    fn residency_sample(&mut self, index: u64) -> Result<(u64, i32), Unavailable> {
        self.samples
            .get(index as usize)
            .copied()
            .ok_or(Unavailable("sample past the copied entries"))
    }
    fn numa_node_count(&mut self) -> u32 {
        self.numa_nodes.unwrap_or(1)
    }
    fn managed_page_cpu_node(&mut self, address: u64) -> Result<Option<i32>, Unavailable> {
        Ok(self
            .managed_pages
            .iter()
            .find(|(first, last, _)| *first <= address && address <= *last)
            .map(|page| page.2))
    }
}

/// Issue one request; returns `rmStatus` and the block as copied back.
fn call(
    file: &mut TestFile,
    mock: &mut Mock,
    command: u32,
    fill: &[(usize, &[u8])],
) -> (u32, Vec<u8>) {
    call_in(&ENV, file, mock, command, fill)
}

fn call_in(
    environment: &Environment,
    file: &mut TestFile,
    mock: &mut Mock,
    command: u32,
    fill: &[(usize, &[u8])],
) -> (u32, Vec<u8>) {
    let route = ioctl::route_for(environment.abi, command).unwrap();
    let mut block = vec![0u8; route.size];
    // A stale status must be overwritten.
    put32(&mut block, route.status, 0xdead_beef);
    for (offset, bytes) in fill {
        block[*offset..*offset + bytes.len()].copy_from_slice(bytes);
    }
    let returned = file
        .ioctl(environment, mock, command, &mut block, MmTarget::NotUvm)
        .unwrap();
    assert_eq!(returned, 0);
    (ioctl::get32(&block, route.status), block)
}

fn range(file: &mut TestFile, mock: &mut Mock, command: u32, base: u64, length: u64) -> u32 {
    call(
        file,
        mock,
        command,
        &[(0, &base.to_le_bytes()), (8, &length.to_le_bytes())],
    )
    .0
}

fn attributes(uuid: &[u8; 16], types: [u32; 5]) -> Vec<u8> {
    let mut entry = uuid.to_vec();
    for value in types {
        entry.extend_from_slice(&value.to_le_bytes());
    }
    entry
}

/// UVM_MAP_EXTERNAL_ALLOCATION with the given attribute entries.
fn map(
    file: &mut TestFile,
    mock: &mut Mock,
    base: u64,
    length: u64,
    entries: &[Vec<u8>],
    count: u64,
) -> u32 {
    map_in(&ENV, file, mock, base, length, entries, count)
}

fn map_in(
    environment: &Environment,
    file: &mut TestFile,
    mock: &mut Mock,
    base: u64,
    length: u64,
    entries: &[Vec<u8>],
    count: u64,
) -> u32 {
    let route = ioctl::route_for(environment.abi, ioctl::UVM_MAP_EXTERNAL_ALLOCATION).unwrap();
    let mut block = vec![0u8; route.size];
    put64(&mut block, 0, base);
    put64(&mut block, 8, length);
    for (index, entry) in entries.iter().enumerate() {
        block[0x18 + 0x24 * index..0x18 + 0x24 * (index + 1)].copy_from_slice(entry);
    }
    put64(&mut block, 0x2418, count);
    put32(&mut block, 0x2420, 8);
    put32(&mut block, 0x2424, 0xc1d0_0001);
    put32(&mut block, 0x2428, 0x5c00_0052);
    assert_eq!(
        file.ioctl(
            environment,
            mock,
            route.command,
            &mut block,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    ioctl::get32(&block, route.status)
}

fn pool(
    file: &mut TestFile,
    mock: &mut Mock,
    base: u64,
    length: u64,
    entries: &[Vec<u8>],
    count: u64,
) -> u32 {
    let route = ioctl::route_of(ioctl::UVM_ALLOC_SEMAPHORE_POOL).unwrap();
    let mut block = vec![0u8; route.size];
    put64(&mut block, 0, base);
    put64(&mut block, 8, length);
    for (index, entry) in entries.iter().enumerate() {
        block[0x10 + 0x24 * index..0x10 + 0x24 * (index + 1)].copy_from_slice(entry);
    }
    put64(&mut block, 0x2410, count);
    assert_eq!(
        file.ioctl(&ENV, mock, route.command, &mut block, MmTarget::NotUvm),
        Ok(0)
    );
    ioctl::get32(&block, route.status)
}

fn register_gpu(file: &mut TestFile, mock: &mut Mock, uuid: &[u8; 16]) -> (u32, Vec<u8>) {
    let fd = (-1i32).to_le_bytes();
    call(
        file,
        mock,
        ioctl::UVM_REGISTER_GPU,
        &[(0, uuid), (0x18, &fd)],
    )
}

fn register_va_space(file: &mut TestFile, mock: &mut Mock, uuid: &[u8; 16]) -> u32 {
    let handles = [
        8u32.to_le_bytes(),
        0xc1d0_0001u32.to_le_bytes(),
        0x5c00_0038u32.to_le_bytes(),
    ];
    call(
        file,
        mock,
        ioctl::UVM_REGISTER_GPU_VASPACE,
        &[
            (0, uuid),
            (0x10, &handles[0]),
            (0x14, &handles[1]),
            (0x18, &handles[2]),
        ],
    )
    .0
}

fn register_channel(
    file: &mut TestFile,
    mock: &mut Mock,
    uuid: &[u8; 16],
    channel: u32,
    base: u64,
    length: u64,
) -> u32 {
    call(
        file,
        mock,
        ioctl::UVM_REGISTER_CHANNEL,
        &[
            (0, uuid),
            (0x14, &0xc1d0_0001u32.to_le_bytes()),
            (0x18, &channel.to_le_bytes()),
            (0x20, &base.to_le_bytes()),
            (0x28, &length.to_le_bytes()),
        ],
    )
    .0
}

fn unregister_channel(file: &mut TestFile, mock: &mut Mock, channel: u32) -> u32 {
    call(
        file,
        mock,
        ioctl::UVM_UNREGISTER_CHANNEL,
        &[
            (0x10, &0xc1d0_0001u32.to_le_bytes()),
            (0x14, &channel.to_le_bytes()),
        ],
    )
    .0
}

/// An initialized file with GPU A registered together with its GPU VA space.
fn ready() -> (TestFile, Mock) {
    let (mut file, mut mock) = (TestFile::open(), Mock::default());
    assert_eq!(call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0, 0);
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_A).0, 0);
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), 0);
    mock.taken();
    (file, mock)
}

const ADDRESS: u32 = status::INVALID_ADDRESS.0;
const ARGUMENT: u32 = status::INVALID_ARGUMENT.0;
const DEVICE: u32 = status::INVALID_DEVICE.0;
const IN_USE: u32 = status::UVM_ADDRESS_IN_USE.0;

#[test]
fn file_states_follow_uvm_ioctl_and_uvm_api_initialize() {
    let (mut file, mut mock) = (TestFile::open(), Mock::default());
    // __UVM_ROUTE_CMD_STACK (uvm_api.h): every handler with the init check answers
    // NV_ERR_ILLEGAL_ACTION on a file without a VA space, and the block is copied back.
    for route in ioctl::ROUTES.iter().filter(|route| route.needs_va_space) {
        let (result, block) = call(&mut file, &mut mock, route.command, &[]);
        assert_eq!(result, status::ILLEGAL_ACTION.0, "{}", route.name);
        assert!(block
            .iter()
            .enumerate()
            .all(|(at, byte)| { *byte == 0 || (route.status..route.status + 4).contains(&at) }));
    }
    // uvm_ioctl: UVM_DEINITIALIZE returns 0; an unrouted number reaches uvm_test_ioctl,
    // which returns -ENOSYS when the built-in tests are disabled (uvm_test.c).
    let mut none = [0u8; 0];
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_DEINITIALIZE,
            &mut none,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    for command in [0u32, 0x20, 0x51, 0x52, 0x53, 0x7fe, 0x3000_0003] {
        assert_eq!(
            file.ioctl(&ENV, &mut mock, command, &mut none, MmTarget::NotUvm),
            Ok(-38)
        );
    }
    // uvm_va_space_create: flags outside UVM_INIT_FLAGS_MASK; the file stays untyped.
    let bad = call(
        &mut file,
        &mut mock,
        ioctl::UVM_INITIALIZE,
        &[(0, &4u64.to_le_bytes())],
    );
    assert_eq!(bad.0, ARGUMENT);
    assert!(file.va_space().is_none());
    assert_eq!(
        call(
            &mut file,
            &mut mock,
            ioctl::UVM_INITIALIZE,
            &[(0, &1u64.to_le_bytes())]
        )
        .0,
        0
    );
    // uvm_api_initialize on a VA space file: success iff the flags match.
    assert_eq!(
        call(
            &mut file,
            &mut mock,
            ioctl::UVM_INITIALIZE,
            &[(0, &1u64.to_le_bytes())]
        )
        .0,
        0
    );
    assert_eq!(
        call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0,
        ARGUMENT
    );
    // The global fatal error replaces every handler (uvm_global_get_status).
    let broken = Environment {
        global_status: NvStatus(0x71),
        ..ENV
    };
    assert_eq!(
        call_in(
            &broken,
            &mut file,
            &mut mock,
            ioctl::UVM_PAGEABLE_MEM_ACCESS,
            &[]
        )
        .0,
        0x71
    );
    assert_eq!(
        call_in(&broken, &mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0,
        0x71
    );
    // Tools ioctls (0x3e, 0x3f, 0x40, 0x4d) are all routed and follow uvm_tools.c (45/45 routes).
    let mut tools_read = [0u8; 0x28];
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_TOOLS_READ_PROCESS_MEMORY,
            &mut tools_read,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(ioctl::get32(&tools_read, 0x20), status::OK.0);
    ioctl::put64(&mut tools_read, 8, 64);
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_TOOLS_WRITE_PROCESS_MEMORY,
            &mut tools_read,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(ioctl::get32(&tools_read, 0x20), status::INVALID_ARGUMENT.0);
    let mut uuid_tbl = [0u8; 0x10];
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE,
            &mut uuid_tbl,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(ioctl::get32(&uuid_tbl, 0x8), status::INVALID_ADDRESS.0);
    ioctl::put64(&mut uuid_tbl, 0, 0x7fff_0000);
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2,
            &mut uuid_tbl,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(ioctl::get32(&uuid_tbl, 0x8), status::OK.0);
    // The adapter must pass the routed size.
    let mut block = [0u8; 0x14];
    assert!(file
        .ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_FREE,
            &mut block,
            MmTarget::NotUvm
        )
        .is_err());
    assert!(mock.log.is_empty());
}

#[test]
fn mm_initialize_follows_uvm_api_mm_initialize() {
    let mut mock = Mock::default();
    let mm = |caller: &mut TestFile, environment: &Environment, target: MmTarget<'_, 64, 40>| {
        let mut block = [9u8, 0, 0, 0, 0xee, 0xee, 0xee, 0xee];
        let mut mock = Mock::default();
        assert_eq!(
            caller.ioctl(
                environment,
                &mut mock,
                ioctl::UVM_MM_INITIALIZE,
                &mut block,
                target
            ),
            Ok(0)
        );
        ioctl::get32(&block, 4)
    };
    let mut target = TestFile::open();
    let mut caller = TestFile::open();
    // Not a UVM file, or a UVM file that is not a VA space: NV_ERR_INVALID_ARGUMENT.
    assert_eq!(mm(&mut caller, &ENV, MmTarget::NotUvm), ARGUMENT);
    assert_eq!(
        mm(&mut caller, &ENV, MmTarget::Other(&mut target)),
        ARGUMENT
    );
    assert_eq!(mm(&mut caller, &ENV, MmTarget::Caller), ARGUMENT);
    assert_eq!(
        call(&mut target, &mut mock, ioctl::UVM_INITIALIZE, &[]).0,
        0
    );
    // Without an mm association the mm file is not needed: NV_WARN_NOTHING_TO_DO, the
    // reply the original gave libcuda.
    assert_eq!(
        mm(&mut caller, &ENV, MmTarget::Other(&mut target)),
        0x1_0006
    );
    assert!(matches!(caller, File::Uninitialized));
    // With MMU notifiers: the caller becomes the mm file; a second one is refused
    // (UVM_VA_SPACE_MM_STATE_ALIVE), and a typed caller fails uvm_fd_type_init.
    assert_eq!(mm(&mut caller, &MM_ENV, MmTarget::Other(&mut target)), 0);
    assert!(matches!(caller, File::Mm));
    let mut second = TestFile::open();
    assert_eq!(
        mm(&mut second, &MM_ENV, MmTarget::Other(&mut target)),
        status::INVALID_STATE.0
    );
    assert!(matches!(second, File::Uninitialized));
    assert_eq!(mm(&mut caller, &MM_ENV, MmTarget::Other(&mut target)), 0x17);
    assert_eq!(mm(&mut target, &MM_ENV, MmTarget::Caller), 0x17);
    assert_eq!(mm(&mut target, &ENV, MmTarget::Caller), 0x1_0006);
    // Multi-process sharing mode has no mm association either.
    let mut shared = TestFile::open();
    assert_eq!(
        call(
            &mut shared,
            &mut mock,
            ioctl::UVM_INITIALIZE,
            &[(0, &2u64.to_le_bytes())]
        )
        .0,
        0
    );
    assert_eq!(
        mm(&mut second, &MM_ENV, MmTarget::Other(&mut shared)),
        0x1_0006
    );
    // An mm file is not a VA space file.
    assert_eq!(
        call(&mut caller, &mut mock, ioctl::UVM_INITIALIZE, &[]).0,
        ARGUMENT
    );
    assert_eq!(
        call(&mut caller, &mut mock, ioctl::UVM_FREE, &[]).0,
        status::ILLEGAL_ACTION.0
    );
    // uvm_api_pageable_mem_access.
    let (result, block) = call_in(
        &MM_ENV,
        &mut target,
        &mut mock,
        ioctl::UVM_PAGEABLE_MEM_ACCESS,
        &[(0, &[0xff; 4])],
    );
    assert_eq!((result, &block[..4]), (0, &[1u8, 0xff, 0xff, 0xff][..]));
    let (result, block) = call(
        &mut target,
        &mut mock,
        ioctl::UVM_PAGEABLE_MEM_ACCESS,
        &[(0, &[0xff; 4])],
    );
    assert_eq!((result, block[0]), (0, 0));
}

#[test]
fn range_groups_follow_uvm_range_group_c() {
    let (mut file, mut mock) = ready();
    let create = |file: &mut TestFile, mock: &mut Mock| {
        let (result, block) = call(
            file,
            mock,
            ioctl::UVM_CREATE_RANGE_GROUP,
            &[(0, &[0x77; 8])],
        );
        (result, ioctl::get64(&block, 0))
    };
    // atomic64_inc_return on a counter that starts at 0.
    assert_eq!(create(&mut file, &mut mock), (0, 1));
    assert_eq!(create(&mut file, &mut mock), (0, 2));
    let destroy = |file: &mut TestFile, mock: &mut Mock, id: u64| {
        call(
            file,
            mock,
            ioctl::UVM_DESTROY_RANGE_GROUP,
            &[(0, &id.to_le_bytes())],
        )
        .0
    };
    assert_eq!(destroy(&mut file, &mut mock, 1), 0);
    // radix_tree_delete finds nothing: NV_ERR_OBJECT_NOT_FOUND.
    assert_eq!(destroy(&mut file, &mut mock, 1), status::OBJECT_NOT_FOUND.0);
    assert_eq!(destroy(&mut file, &mut mock, 0), status::OBJECT_NOT_FOUND.0);
    assert_eq!(destroy(&mut file, &mut mock, 7), status::OBJECT_NOT_FOUND.0);
    // Ids are not reused.
    assert_eq!(create(&mut file, &mut mock), (0, 3));
    assert!(mock.log.is_empty());
}

#[test]
fn external_ranges_follow_uvm_create_external_range_and_uvm_free() {
    let (mut file, mut mock) = ready();
    let create = ioctl::UVM_CREATE_EXTERNAL_RANGE;
    // uvm_api_range_invalid_4k: alignment, zero base, zero length, wrap-around.
    for (base, length) in [
        (0, 0x1000),
        (0x1000, 0),
        (0x1001, 0x1000),
        (0x1000, 0x1001),
        (0xffff_ffff_ffff_f000, 0x1000),
        (0xffff_ffff_ffff_f000, 0x2000),
    ] {
        assert_eq!(
            range(&mut file, &mut mock, create, base, length),
            ADDRESS,
            "{base:x}"
        );
        assert_eq!(
            range(&mut file, &mut mock, ioctl::UVM_FREE, base, length),
            ADDRESS
        );
    }
    assert_eq!(range(&mut file, &mut mock, create, 0x20_0000, 0x40_0000), 0);
    // uvm_range_tree_add: any overlap is NV_ERR_UVM_ADDRESS_IN_USE; neighbours are fine.
    for (base, length) in [
        (0x20_0000, 0x40_0000),
        (0x10_0000, 0x10_1000),
        (0x5f_f000, 0x1000),
        (0x30_0000, 0x1000),
        (0x1000, 0x1_0000_0000),
    ] {
        assert_eq!(
            range(&mut file, &mut mock, create, base, length),
            IN_USE,
            "{base:x}"
        );
    }
    assert_eq!(range(&mut file, &mut mock, create, 0x60_0000, 0x1000), 0);
    assert_eq!(range(&mut file, &mut mock, create, 0x1f_f000, 0x1000), 0);
    // uvm_api_validate_va_range: exact extent only, no alignment rule of its own.
    let validate = ioctl::UVM_VALIDATE_VA_RANGE;
    assert_eq!(
        range(&mut file, &mut mock, validate, 0x20_0000, 0x40_0000),
        0
    );
    for (base, length) in [
        (0x20_0000, 0x3f_f000),
        (0x20_1000, 0x3f_f000),
        (0x20_0000, 0x40_1000),
        (0x80_0000, 0x1000),
        (0, 0),
    ] {
        assert_eq!(range(&mut file, &mut mock, validate, base, length), ADDRESS);
    }
    // uvm_free: the range must match exactly (no partial free of a non-managed range).
    for (base, length) in [
        (0x20_0000, 0x20_0000),
        (0x30_0000, 0x30_0000),
        (0x20_0000, 0x40_1000),
        (0x80_0000, 0x1000),
    ] {
        assert_eq!(
            range(&mut file, &mut mock, ioctl::UVM_FREE, base, length),
            ADDRESS
        );
    }
    assert!(mock.log.is_empty());
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, 0x20_0000, 0x40_0000),
        0
    );
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, 0x20_0000, 0x40_0000),
        ADDRESS
    );
    assert_eq!(
        range(&mut file, &mut mock, validate, 0x20_0000, 0x40_0000),
        ADDRESS
    );
    // A range without mappings is freed without GPU work.
    assert!(mock.log.is_empty());
    assert_eq!(file.va_space().unwrap().ranges().count(), 2);
}

#[test]
fn external_mappings_follow_uvm_map_external_allocation() {
    let (mut file, mut mock) = ready();
    let default = attributes(&UUID_A, [1, 0, 0, 0, 0]);
    let one = core::slice::from_ref(&default);
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x2_0000_0000,
            0x40_0000
        ),
        0
    );
    // Order of the checks: range form, attribute count, covering external range.
    assert_eq!(
        map(&mut file, &mut mock, 0x2_0000_0800, 0x1000, one, 1),
        ADDRESS
    );
    assert_eq!(map(&mut file, &mut mock, 0, 0x1000, one, 0), ADDRESS);
    assert_eq!(
        map(&mut file, &mut mock, 0x2_0000_0000, 0x1000, one, 0),
        ARGUMENT
    );
    assert_eq!(
        map(&mut file, &mut mock, 0x2_0000_0000, 0x1000, one, 0x101),
        ARGUMENT
    );
    assert_eq!(
        map(&mut file, &mut mock, 0x3_0000_0000, 0x1000, one, 0x101),
        ARGUMENT
    );
    assert_eq!(
        map(&mut file, &mut mock, 0x3_0000_0000, 0x1000, one, 1),
        ADDRESS
    );
    assert_eq!(
        map(&mut file, &mut mock, 0x2_0000_0000, 0x40_1000, one, 1),
        ADDRESS
    );
    assert_eq!(
        map(&mut file, &mut mock, 0x2_003f_f000, 0x2000, one, 1),
        ADDRESS
    );
    // uvm_api_mapping_type_invalid, uvm_api_caching_type_invalid, uvm_api_kind_type_invalid.
    for types in [
        [4, 0, 0, 0, 0],
        [0, 3, 0, 0, 0],
        [0, 0, 0, 0, 2],
        [0, 0, 2, 1, 0],
        [0, 0, 1, 3, 0],
        [0, 0, 1, 7, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
    ] {
        let entry = attributes(&UUID_A, types);
        assert_eq!(
            map(&mut file, &mut mock, 0x2_0000_0000, 0x1000, &[entry], 1),
            ARGUMENT,
            "{types:?}"
        );
    }
    // The type checks precede the GPU lookup; an unknown GPU and a GPU without a GPU VA
    // space are NV_ERR_INVALID_DEVICE.
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            0x2_0000_0000,
            0x1000,
            &[attributes(&UUID_B, [4, 0, 0, 0, 0])],
            1
        ),
        ARGUMENT
    );
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            0x2_0000_0000,
            0x1000,
            &[attributes(&UUID_B, [0; 5])],
            1
        ),
        DEVICE
    );
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_B).0, 0);
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            0x2_0000_0000,
            0x1000,
            &[attributes(&UUID_B, [0; 5])],
            1
        ),
        DEVICE
    );
    // uvm_map_external_allocation_on_gpu: no post-L2 compression on Volta.
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            0x2_0000_0000,
            0x1000,
            &[attributes(&UUID_A, [0, 0, 0, 0, 1])],
            1
        ),
        DEVICE
    );
    mock.taken();
    // Valid kinds reach the backend with every parameter.
    for types in [[0, 0, 0, 0, 0], [3, 2, 1, 6, 0], [2, 1, 1, 1, 0]] {
        assert_eq!(
            map(
                &mut file,
                &mut mock,
                0x2_0000_0000,
                0x1000,
                &[attributes(&UUID_A, types)],
                1
            ),
            0
        );
    }
    assert_eq!(
        mock.taken(),
        [
            "map_external 101 5c000052 200000000 1000 0 0",
            "unmap_external 101 200000000 1000",
            "map_external 101 5c000052 200000000 1000 0 3",
            "unmap_external 101 200000000 1000",
            "map_external 101 5c000052 200000000 1000 0 2",
        ]
    );
    // A backend status (DupMemory, placement, size, PTE errors) is returned as is and
    // leaves no mapping behind.
    mock.fail = Some(("map_external", NvStatus(0x37)));
    assert_eq!(
        map(&mut file, &mut mock, 0x2_0010_0000, 0x1000, one, 1),
        0x37
    );
    mock.fail = None;
    assert_eq!(
        mock.taken(),
        ["map_external 101 5c000052 200100000 1000 0 1"]
    );
    // Two entries: when the second fails, the first mapping of this call is torn down.
    let unknown = attributes(&UUID_C, [0; 5]);
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            0x2_0020_0000,
            0x1000,
            &[default.clone(), unknown],
            2
        ),
        DEVICE
    );
    assert_eq!(
        mock.taken(),
        [
            "map_external 101 5c000052 200200000 1000 0 1",
            "unmap_external 101 200200000 1000"
        ]
    );
    // A larger request swallows the mappings inside it; a partial overlap splits the
    // existing mapping (`uvm_ext_gpu_map_split`) instead of returning EOPNOTSUPP.
    assert_eq!(
        map(&mut file, &mut mock, 0x2_0000_0000, 0x40_0000, one, 1),
        0
    );
    assert_eq!(
        mock.taken(),
        [
            "unmap_external 101 200000000 1000",
            "map_external 101 5c000052 200000000 400000 0 1"
        ]
    );
    // 1) Head split: map [2_0000_0000, +1000) trims [2_0000_0000, +40_0000) to [2_0000_1000, +3f_f000).
    assert_eq!(map(&mut file, &mut mock, 0x2_0000_0000, 0x1000, one, 1), 0);
    assert_eq!(
        mock.taken(),
        [
            "unmap_external 101 200000000 1000",
            "map_external 101 5c000052 200000000 1000 0 1"
        ]
    );
    // 2) Middle hole-punch split: map [2_0010_0000, +1_0000) splits [2_0000_1000, +3f_f000)
    //    into [2_0000_1000, +f_f000) and [2_0011_0000, +2f_0000).
    assert_eq!(
        map(&mut file, &mut mock, 0x2_0010_0000, 0x1_0000, one, 1),
        0
    );
    assert_eq!(
        mock.taken(),
        [
            "unmap_external 101 200100000 10000",
            "map_external 101 5c000052 200100000 10000 0 1"
        ]
    );
    // 3) Partial UVM_UNMAP_EXTERNAL trims tail of [2_0011_0000, +2f_0000) -> [2_0011_0000, +1f_0000).
    assert_eq!(
        call(
            &mut file,
            &mut mock,
            ioctl::UVM_UNMAP_EXTERNAL,
            &[
                (0, &0x2_0030_0000u64.to_le_bytes()),
                (8, &0x10_0000u64.to_le_bytes()),
                (0x10, &UUID_A),
            ],
        )
        .0,
        0
    );
    assert_eq!(mock.taken(), ["unmap_external 101 200300000 100000"]);
    // UVM_FREE destroys all remaining split mappings in the range.
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            0x2_0000_0000,
            0x40_0000
        ),
        0
    );
    let mut freed = mock.taken();
    freed.sort();
    assert_eq!(
        freed,
        [
            "unmap_external 101 200000000 1000",
            "unmap_external 101 200001000 ff000",
            "unmap_external 101 200100000 10000",
            "unmap_external 101 200110000 1f0000",
        ]
    );
}

#[test]
fn addressable_range_follows_uvm_gpu_can_address() {
    let (mut file, mut mock) = ready();
    let default = [attributes(&UUID_A, [0; 5])];
    // A 49-bit GPU on a 48-bit CPU address space: canonical 48-bit addresses only, so the
    // range must end below 1 << 47 or start at 0xffff_8000_0000_0000.
    for (base, expected) in [
        (0x7fff_ffff_f000u64, 0),
        (0x8000_0000_0000, status::OUT_OF_RANGE.0),
        (0x1_0000_0000_0000, status::OUT_OF_RANGE.0),
        (0xffff_7fff_ffff_f000, status::OUT_OF_RANGE.0),
        (0xffff_8000_0000_0000, 0),
    ] {
        assert_eq!(
            range(
                &mut file,
                &mut mock,
                ioctl::UVM_CREATE_EXTERNAL_RANGE,
                base,
                0x1000
            ),
            0
        );
        assert_eq!(
            map(&mut file, &mut mock, base, 0x1000, &default, 1),
            expected,
            "{base:x}"
        );
    }
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x7fff_ffff_e000,
            0x1000
        ),
        0
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            0x7fff_ffff_f000,
            0x1000
        ),
        0
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            0x8000_0000_0000,
            0x1000
        ),
        0
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            0x7fff_ffff_e000,
            0x1000
        ),
        0
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x7fff_ffff_e000,
            0x3000
        ),
        0
    );
    assert_eq!(
        map(&mut file, &mut mock, 0x7fff_ffff_e000, 0x3000, &default, 1),
        status::OUT_OF_RANGE.0
    );
    assert_eq!(
        map(&mut file, &mut mock, 0x7fff_ffff_e000, 0x2000, &default, 1),
        0
    );
}

#[test]
fn sked_reflected_ranges_follow_uvm_map_sked_reflected_range() {
    let (mut file, mut mock) = ready();
    let sked = |file: &mut TestFile, mock: &mut Mock, base: u64, length: u64, uuid: &[u8; 16]| {
        call(
            file,
            mock,
            ioctl::UVM_MAP_DYNAMIC_PARALLELISM_REGION,
            &[
                (0, &base.to_le_bytes()),
                (8, &length.to_le_bytes()),
                (0x10, uuid),
            ],
        )
        .0
    };
    assert_eq!(sked(&mut file, &mut mock, 0x1800, 0x1000, &UUID_A), ADDRESS);
    // The GPU lookup precedes the page-size rule.
    assert_eq!(sked(&mut file, &mut mock, 0x4000, 0x3000, &UUID_B), DEVICE);
    assert_eq!(
        sked(&mut file, &mut mock, 0x8000_0000_0000, 0x1000, &UUID_A),
        status::OUT_OF_RANGE.0
    );
    // One supported GPU page (4K, 64K, 2M), aligned to its own size.
    for (base, length) in [
        (0x4000, 0x3000),
        (0x4000, 0x2000),
        (0x1000, 0x1_0000),
        (0x1_0000, 0x10_0000),
        (0x40_0000, 0x40_0000),
    ] {
        assert_eq!(
            sked(&mut file, &mut mock, base, length, &UUID_A),
            ADDRESS,
            "{base:x} {length:x}"
        );
    }
    assert!(mock.log.is_empty());
    assert_eq!(
        sked(&mut file, &mut mock, 0x7f8d_fac0_0000, 0x1000, &UUID_A),
        0
    );
    assert_eq!(sked(&mut file, &mut mock, 0x1_0000, 0x1_0000, &UUID_A), 0);
    assert_eq!(sked(&mut file, &mut mock, 0x20_0000, 0x20_0000, &UUID_A), 0);
    assert_eq!(
        sked(&mut file, &mut mock, 0x1_0000, 0x1_0000, &UUID_A),
        IN_USE
    );
    mock.taken();
    // A failed PTE write removes the range again.
    mock.fail = Some(("map_sked", status::NO_MEMORY));
    assert_eq!(
        sked(&mut file, &mut mock, 0x40_0000, 0x1000, &UUID_A),
        status::NO_MEMORY.0
    );
    mock.fail = None;
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_VALIDATE_VA_RANGE,
            0x40_0000,
            0x1000
        ),
        ADDRESS
    );
    mock.taken();
    // UVM_FREE of the range libcuda creates (one 4K page) clears the PTE.
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            0x7f8d_fac0_0000,
            0x1000
        ),
        0
    );
    assert_eq!(mock.taken(), ["unmap_sked 101 7f8dfac00000 1000"]);
}

#[test]
fn semaphore_pools_follow_uvm_va_range_create_semaphore_pool() {
    let (mut file, mut mock) = ready();
    let entry = |uuid: &[u8; 16], mapping, caching| attributes(uuid, [mapping, caching, 0, 0, 0]);
    // uvm_api_range_invalid (PAGE_SIZE), then the attribute count.
    assert_eq!(pool(&mut file, &mut mock, 0x800, 0x1000, &[], 0), ADDRESS);
    assert_eq!(
        pool(&mut file, &mut mock, 0x800, 0x1000, &[], 0x101),
        ADDRESS
    );
    assert_eq!(
        pool(&mut file, &mut mock, 0x1000, 0x1000, &[], 0x101),
        ARGUMENT
    );
    // The range enters the tree first, so a collision wins over a bad attribute.
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x10_0000,
            0x1000
        ),
        0
    );
    assert_eq!(
        pool(
            &mut file,
            &mut mock,
            0x10_0000,
            0x1000,
            &[entry(&UUID_A, 9, 0)],
            1
        ),
        IN_USE
    );
    // uvm_mem_translate_gpu_attributes: mapping type, caching type, then the GPU.
    assert_eq!(
        pool(
            &mut file,
            &mut mock,
            0x20_0000,
            0x1000,
            &[entry(&UUID_B, 4, 0)],
            1
        ),
        ARGUMENT
    );
    assert_eq!(
        pool(
            &mut file,
            &mut mock,
            0x20_0000,
            0x1000,
            &[entry(&UUID_B, 0, 3)],
            1
        ),
        ARGUMENT
    );
    assert_eq!(
        pool(
            &mut file,
            &mut mock,
            0x20_0000,
            0x1000,
            &[entry(&UUID_B, 0, 0)],
            1
        ),
        DEVICE
    );
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_B).0, 0);
    // At most one GPU may cache the pool, even when it is named twice.
    let cached = [entry(&UUID_A, 0, 2), entry(&UUID_B, 0, 2)];
    assert_eq!(
        pool(&mut file, &mut mock, 0x20_0000, 0x1000, &cached, 2),
        ARGUMENT
    );
    let twice = [entry(&UUID_A, 0, 2), entry(&UUID_A, 0, 2)];
    assert_eq!(
        pool(&mut file, &mut mock, 0x20_0000, 0x1000, &twice, 2),
        ARGUMENT
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_VALIDATE_VA_RANGE,
            0x20_0000,
            0x1000
        ),
        ADDRESS
    );
    mock.taken();
    // What libcuda sends: one entry, ReadWriteAtomic, ForceUncached. The pool is mapped
    // in every registered GPU's kernel space and at its own address where a GPU VA space
    // exists.
    assert_eq!(
        pool(
            &mut file,
            &mut mock,
            0x2_06a0_0000,
            0x20_0000,
            &[entry(&UUID_A, 1, 1)],
            1
        ),
        0
    );
    assert_eq!(
        mock.taken(),
        [
            "pool_alloc 206a00000 200000",
            "pool_map_kernel 206a00000 0",
            "pool_map_user 206a00000 101 ReadWriteAtomic false",
            "pool_map_kernel 206a00000 1",
        ]
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_VALIDATE_VA_RANGE,
            0x2_06a0_0000,
            0x20_0000
        ),
        0
    );
    // mmap of exactly the pool maps it for the CPU; then UVM_FREE is refused until the
    // VMA is gone (uvm_free_semaphore_pool).
    let vma = Vma {
        start: 0x2_06a0_0000,
        end: 0x2_06c0_0000,
        offset: 0x2_06a0_0000,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(file.mmap(&ENV, &mut mock, &vma), Ok(0));
    assert_eq!(mock.taken(), ["pool_map_cpu 206a00000"]);
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            0x2_06a0_0000,
            0x20_0000
        ),
        ARGUMENT
    );
    file.vma_closed(0x2_06a0_0000);
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            0x2_06a0_0000,
            0x20_0000
        ),
        0
    );
    assert_eq!(mock.taken(), ["pool_free 206a00000"]);
    // Protections and the caching owner reach the user mapping; a GPU VA space registered
    // later maps existing pools.
    let mixed = [entry(&UUID_A, 3, 2), entry(&UUID_B, 2, 0)];
    assert_eq!(pool(&mut file, &mut mock, 0x30_0000, 0x1000, &mixed, 2), 0);
    assert_eq!(mock.taken()[2], "pool_map_user 300000 101 ReadOnly true");
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_B), 0);
    assert_eq!(mock.taken()[2], "pool_map_user 300000 102 ReadWrite false");
    // A failing step frees the pool again.
    mock.fail = Some(("pool_map_user", status::NO_MEMORY));
    assert_eq!(
        pool(&mut file, &mut mock, 0x40_0000, 0x1000, &[], 0),
        status::NO_MEMORY.0
    );
    mock.fail = None;
    assert_eq!(mock.taken().last().unwrap(), "pool_free 400000");
    // uvm_mem_map_gpu_user: the pool address must be addressable by the GPU.
    assert_eq!(
        pool(&mut file, &mut mock, 0x8000_0000_0000, 0x1000, &[], 0),
        status::OUT_OF_RANGE.0
    );
}

#[test]
fn gpu_registration_follows_uvm_va_space_register_gpu() {
    let (mut file, mut mock) = (TestFile::open(), Mock::default());
    assert_eq!(call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0, 0);
    // A status of uvm_gpu_retain_by_uuid is returned and the block keeps its inputs.
    mock.fail = Some(("retain_gpu", status::GPU_UUID_NOT_FOUND));
    let (result, block) = register_gpu(&mut file, &mut mock, &UUID_A);
    assert_eq!(
        (result, &block[..0x24]),
        (
            0x12,
            &[[0xa1u8; 16].as_slice(), &[0; 8], &[0xff; 4], &[0; 8]].concat()[..]
        )
    );
    mock.fail = None;
    // Success: the GPU's UUID, numaEnabled 0 and numaNodeId -1 as in the capture.
    let (result, block) = register_gpu(&mut file, &mut mock, &UUID_A);
    assert_eq!(result, 0);
    assert_eq!(
        &block[..0x18],
        &[[0xa1u8; 16].as_slice(), &[0; 4], &[0xff; 4]].concat()[..]
    );
    mock.taken();
    // Registered twice: NV_ERR_INVALID_DEVICE after the GPU was retained, then released.
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_A).0, DEVICE);
    assert_eq!(mock.taken(), ["retain_gpu a1 0", "release_gpu 0"]);
    // uvm_va_space_register_gpu_va_space: the GPU must be registered in this VA space.
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_B), DEVICE);
    assert!(mock.log.is_empty());
    // A failed SetPageDirectory destroys the GPU VA space that was just created.
    mock.fail = Some(("set_page_directory", status::NOT_SUPPORTED));
    assert_eq!(
        register_va_space(&mut file, &mut mock, &UUID_A),
        status::NOT_SUPPORTED.0
    );
    mock.fail = None;
    assert_eq!(
        mock.taken(),
        [
            "create_gpu_va_space 0 c1d00001 5c000038 -> 101",
            "set_page_directory 101",
            "destroy_gpu_va_space 101"
        ]
    );
    mock.fail = Some(("create_gpu_va_space", status::INVALID_FLAGS));
    assert_eq!(
        register_va_space(&mut file, &mut mock, &UUID_A),
        status::INVALID_FLAGS.0
    );
    mock.fail = None;
    mock.taken();
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), 0);
    // A second registration duplicates the address space before check_gpu_va_space
    // rejects it.
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), DEVICE);
    assert_eq!(
        mock.taken(),
        [
            "create_gpu_va_space 0 c1d00001 5c000038 -> 103",
            "set_page_directory 103",
            "create_gpu_va_space 0 c1d00001 5c000038 -> 104",
            "destroy_gpu_va_space 104",
        ]
    );
    // With an mm association the mm file must have been initialized.
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_B).0, 0);
    let (result, _) = call_in(
        &MM_ENV,
        &mut file,
        &mut mock,
        ioctl::UVM_REGISTER_GPU_VASPACE,
        &[(0, &UUID_B)],
    );
    assert_eq!(result, status::PAGE_TABLE_NOT_AVAIL.0);
    // Unregistering.
    let unregister = |file: &mut TestFile, mock: &mut Mock, command, uuid: &[u8; 16]| {
        call(file, mock, command, &[(0, uuid)]).0
    };
    assert_eq!(
        unregister(
            &mut file,
            &mut mock,
            ioctl::UVM_UNREGISTER_GPU_VASPACE,
            &UUID_B
        ),
        DEVICE
    );
    assert_eq!(
        unregister(
            &mut file,
            &mut mock,
            ioctl::UVM_UNREGISTER_GPU_VASPACE,
            &UUID_C
        ),
        DEVICE
    );
    mock.taken();
    assert_eq!(
        unregister(
            &mut file,
            &mut mock,
            ioctl::UVM_UNREGISTER_GPU_VASPACE,
            &UUID_A
        ),
        0
    );
    assert_eq!(mock.taken(), ["destroy_gpu_va_space 103"]);
    assert_eq!(
        unregister(
            &mut file,
            &mut mock,
            ioctl::UVM_UNREGISTER_GPU_VASPACE,
            &UUID_A
        ),
        DEVICE
    );
    assert_eq!(
        unregister(&mut file, &mut mock, ioctl::UVM_UNREGISTER_GPU, &UUID_C),
        DEVICE
    );
    assert_eq!(
        unregister(&mut file, &mut mock, ioctl::UVM_UNREGISTER_GPU, &UUID_A),
        0
    );
    assert_eq!(
        unregister(&mut file, &mut mock, ioctl::UVM_UNREGISTER_GPU, &UUID_A),
        DEVICE
    );
    assert_eq!(mock.taken(), ["release_gpu 0"]);
}

fn resource(id: u32, alignment: u64, size: u64, page_size: u64) -> ChannelResource {
    ChannelResource {
        id,
        descriptor: 0x7700 + u64::from(id),
        alignment,
        size,
        page_size,
    }
}

#[test]
fn channels_follow_uvm_register_channel() {
    let (mut file, mut mock) = ready();
    // A copy-engine channel has no resources: base and length are not looked at.
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_B, 0x84, 0, 0),
        DEVICE
    );
    assert!(mock.log.is_empty());
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x84, 0, 0),
        0
    );
    assert_eq!(
        mock.taken(),
        ["retain_channel 101 84", "bind_channel 9084 "]
    );
    // find_user_channel: the same (client, channel) pair again is NV_ERR_INVALID_CHANNEL.
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x84, 0, 0),
        status::INVALID_CHANNEL.0
    );
    assert_eq!(
        mock.taken(),
        ["retain_channel 101 84", "release_channel 9084"]
    );
    mock.fail = Some(("retain_channel", status::INVALID_CHANNEL));
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x85, 0, 0),
        status::INVALID_CHANNEL.0
    );
    mock.fail = None;
    mock.taken();
    // A group of two graphics channels sharing three buffers. Sizes are rounded up to the
    // page size and the alignment is at least the page size (get_rm_channel_resources).
    let buffers = vec![
        resource(0, 0x1000, 0x2345, 0x1000),
        resource(2, 0x1_0000, 0x1000, 0x1000),
        resource(4, 0x1000, 0x1_0001, 0x1_0000),
    ];
    mock.channels = vec![
        (0x60, Some(5), buffers.clone()),
        (0x66, Some(5), buffers.clone()),
        (0x70, None, buffers.clone()),
        (0x72, Some(6), buffers),
    ];
    // uvm_api_range_invalid on the window, only when there are resources.
    for (base, length) in [
        (0, 0x10_0000),
        (0x2_0560_0800, 0x10_0000),
        (0x2_0560_0000, 0),
        (0x2_0560_0000, 0x800),
    ] {
        assert_eq!(
            register_channel(&mut file, &mut mock, &UUID_A, 0x60, base, length),
            ADDRESS
        );
    }
    // The window must end below max_channel_va (1 << 40 on Volta).
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x60,
            0xff_ffff_0000,
            0x2_0000
        ),
        status::OUT_OF_RANGE.0
    );
    // find_va_in_range fails when a buffer does not fit: NV_ERR_INVALID_ADDRESS, and the
    // ranges created so far are destroyed.
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x60, 0x2_0560_0000, 0x2_2000),
        ADDRESS
    );
    assert_eq!(file.va_space().unwrap().ranges().count(), 0);
    mock.taken();
    // Placement: descending alignment, first fit inside the window, skipping existing
    // ranges.
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x2_0561_0000,
            0x1000
        ),
        0
    );
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x60,
            0x2_0560_1000,
            0x10_0000
        ),
        0
    );
    assert_eq!(
        mock.taken(),
        [
            "retain_channel 101 60",
            "map_channel_resource 101 2 205620000",
            "map_channel_resource 101 4 205630000",
            "map_channel_resource 101 0 205601000",
            "bind_channel 9060 2@205620000,4@205630000,0@205601000",
        ]
    );
    let extents: Vec<(u64, u64)> = file
        .va_space()
        .unwrap()
        .ranges()
        .filter(|range| matches!(range.kind, RangeKind::Channel { .. }))
        .map(|range| (range.start, range.end))
        .collect();
    assert_eq!(
        extents,
        [
            (0x2_0562_0000, 0x2_0562_0fff),
            (0x2_0563_0000, 0x2_0564_ffff),
            (0x2_0560_1000, 0x2_0560_3fff)
        ]
    );
    // The second channel of the group reuses the ranges: nothing is mapped again, and its
    // own window is not consulted, but the buffers are bound for it too.
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x66,
            0x2_0560_1000,
            0x10_0000
        ),
        0
    );
    assert_eq!(
        mock.taken(),
        [
            "retain_channel 101 66",
            "bind_channel 9066 2@205620000,4@205630000,0@205601000"
        ]
    );
    // Another group, or a channel outside a group, gets ranges of its own.
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x72,
            0x2_0560_1000,
            0x10_0000
        ),
        0
    );
    assert_eq!(
        mock.taken()[4],
        "bind_channel 9072 2@205650000,4@205660000,0@205604000"
    );
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x70,
            0x2_0560_1000,
            0x10_0000
        ),
        0
    );
    assert_eq!(
        mock.taken()[4],
        "bind_channel 9070 2@205680000,4@205690000,0@205607000"
    );
    // Channel ranges cannot be freed or mapped over by the caller.
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, 0x2_0562_0000, 0x1000),
        ADDRESS
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x2_0562_0000,
            0x1000
        ),
        IN_USE
    );
    // uvm_unregister_channel: stop, then drop the range references; the mappings go with
    // the last channel of the group.
    assert_eq!(
        unregister_channel(&mut file, &mut mock, 0x61),
        status::INVALID_CHANNEL.0
    );
    assert_eq!(unregister_channel(&mut file, &mut mock, 0x60), 0);
    assert_eq!(mock.taken(), ["stop_channel 9060", "release_channel 9060"]);
    assert_eq!(
        unregister_channel(&mut file, &mut mock, 0x60),
        status::INVALID_CHANNEL.0
    );
    assert_eq!(unregister_channel(&mut file, &mut mock, 0x66), 0);
    assert_eq!(
        mock.taken(),
        [
            "stop_channel 9066",
            "unmap_channel_resource 101 205620000 1000",
            "unmap_channel_resource 101 205630000 20000",
            "unmap_channel_resource 101 205601000 3000",
            "release_channel 9066",
        ]
    );
    // A failed mapping or bind undoes the registration.
    mock.fail = Some(("bind_channel", status::NOT_SUPPORTED));
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x60,
            0x2_0570_0000,
            0x10_0000
        ),
        status::NOT_SUPPORTED.0
    );
    mock.fail = None;
    let log = mock.taken();
    assert_eq!(log.len(), 9);
    assert_eq!(log[8], "release_channel 9060");
    assert_eq!(file.va_space().unwrap().registered_channels(), 3);
    // A transient NO_MEMORY during bind_channel (e.g. global context PT OOM) unwinds cleanly
    // and allows a subsequent bind retry to succeed.
    mock.fail = Some(("bind_channel", status::NO_MEMORY));
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x60,
            0x2_0570_0000,
            0x10_0000
        ),
        status::NO_MEMORY.0
    );
    assert_eq!(file.va_space().unwrap().registered_channels(), 3);
    mock.fail = None;
    mock.taken();
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x60,
            0x2_0570_0000,
            0x10_0000
        ),
        0
    );
    assert_eq!(file.va_space().unwrap().registered_channels(), 4);
    assert_eq!(unregister_channel(&mut file, &mut mock, 0x60), 0);
    mock.taken();
    assert_eq!(file.va_space().unwrap().registered_channels(), 3);
    // Unregistering the GPU VA space stops and releases what is left, then destroys it.
    assert_eq!(
        call(
            &mut file,
            &mut mock,
            ioctl::UVM_UNREGISTER_GPU_VASPACE,
            &[(0, &UUID_A)]
        )
        .0,
        0
    );
    let log = mock.taken();
    assert_eq!(
        &log[..3],
        [
            "stop_channel 9084",
            "stop_channel 9072",
            "stop_channel 9070"
        ]
    );
    assert_eq!(log.last().unwrap(), "destroy_gpu_va_space 101");
    assert_eq!(file.va_space().unwrap().registered_channels(), 0);
    assert_eq!(file.va_space().unwrap().ranges().count(), 1);
}

#[test]
fn channel_registration_invalidates_once_after_all_of_its_maps() {
    let (mut file, mut mock) = ready();
    let buffers = vec![
        resource(0, 0x1000, 0x2345, 0x1000),
        resource(2, 0x1_0000, 0x1000, 0x1000),
        resource(4, 0x1000, 0x1_0001, 0x1_0000),
    ];
    mock.channels = vec![
        (0x60, Some(5), buffers.clone()),
        (0x66, Some(5), buffers.clone()),
        (0x70, None, buffers),
    ];
    let (base, length) = (0x2_0560_0000, 0x10_0000);
    // A channel without resources maps nothing and invalidates nothing.
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x84, 0, 0),
        0
    );
    assert!(mock.channel_flushes.is_empty());
    mock.taken();
    // Three new resources: three maps, one invalidate, then the bind
    // (uvm_user_channel_map_resources waits once, before bind_channel_resources).
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x60, base, length),
        0
    );
    let log = mock.taken();
    assert_eq!(log.len(), 5);
    assert!(log[1..4]
        .iter()
        .all(|entry| entry.starts_with("map_channel_resource 101 ")));
    assert!(log[4].starts_with("bind_channel 9060 "));
    assert_eq!(mock.channel_flushes, [(0x101, 4)]);
    // The group's second channel maps nothing new: no invalidate.
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x66, base, length),
        0
    );
    assert_eq!(mock.channel_flushes.len(), 1);
    mock.taken();
    // A failed map skips it; the teardown unmaps every range it created.
    mock.fail = Some(("map_channel_resource", status::NO_MEMORY));
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x70, base, length),
        status::NO_MEMORY.0
    );
    assert_eq!(mock.channel_flushes.len(), 1);
    let log = mock.taken();
    assert_eq!(
        log.iter()
            .filter(|entry| entry.starts_with("unmap_channel_resource 101 "))
            .count(),
        3
    );
    // The invalidate precedes the bind, so a failed bind comes after it.
    mock.fail = Some(("bind_channel", status::NOT_SUPPORTED));
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x70, base, length),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(mock.channel_flushes, [(0x101, 4), (0x101, 4)]);
    mock.fail = None;
    mock.taken();
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x70, base, length),
        0
    );
    assert_eq!(mock.channel_flushes.len(), 3);
    assert_eq!(file.va_space().unwrap().registered_channels(), 4);
}

#[test]
fn mmap_and_release_follow_uvm_mmap_and_uvm_release() {
    let (mut file, mut mock) = (TestFile::open(), Mock::default());
    let vma = Vma {
        start: 0x7f00_0000_0000,
        end: 0x7f00_0020_0000,
        offset: 0x7f00_0000_0000,
        shared_rw: true,
        same_mm: true,
    };
    // Before UVM_INITIALIZE: -EBADFD.
    assert_eq!(file.mmap(&ENV, &mut mock, &vma), Ok(-77));
    assert_eq!(call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0, 0);
    // offset must equal the address; the mapping must be shared and writable: -EINVAL.
    assert_eq!(
        file.mmap(&ENV, &mut mock, &Vma { offset: 0, ..vma }),
        Ok(-22)
    );
    assert_eq!(
        file.mmap(
            &ENV,
            &mut mock,
            &Vma {
                shared_rw: false,
                ..vma
            }
        ),
        Ok(-22)
    );
    // With an mm association, only the creating mm may map: -EOPNOTSUPP.
    assert_eq!(
        file.mmap(
            &MM_ENV,
            &mut mock,
            &Vma {
                same_mm: false,
                ..vma
            }
        ),
        Ok(-95)
    );
    assert_eq!(
        file.mmap(
            &ENV,
            &mut mock,
            &Vma {
                same_mm: false,
                ..vma
            }
        ),
        Ok(0)
    );
    // The VMA became a managed range: a collision is -EADDRINUSE, and UVM_FREE refuses it.
    assert_eq!(file.mmap(&ENV, &mut mock, &vma), Ok(-98));
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x7f00_0010_0000,
            0x1000
        ),
        IN_USE
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            0x7f00_0000_0000,
            0x20_0000
        ),
        ADDRESS
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_VALIDATE_VA_RANGE,
            0x7f00_0000_0000,
            0x20_0000
        ),
        0
    );
    // An external range is not one that expects an mmap.
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x1000,
            0x1000
        ),
        0
    );
    assert_eq!(
        file.mmap(
            &ENV,
            &mut mock,
            &Vma {
                start: 0x1000,
                end: 0x2000,
                offset: 0x1000,
                ..vma
            }
        ),
        Ok(-98)
    );
    // Managed memory cannot be handed to a GPU VA space here.
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_A).0, 0);
    let mut block = [0u8; 0x20];
    block[..16].copy_from_slice(&UUID_A);
    assert!(file
        .ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_REGISTER_GPU_VASPACE,
            &mut block,
            MmTarget::NotUvm
        )
        .is_err());
    file.vma_closed(0x7f00_0000_0000);
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_VALIDATE_VA_RANGE,
            0x7f00_0000_0000,
            0x20_0000
        ),
        ADDRESS
    );
    // Closing the file tears everything down: channels, mappings, pools, the GPU VA
    // space, and the GPU reference (libcuda never issues UVM_UNREGISTER_GPU).
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), 0);
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x84, 0, 0),
        0
    );
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            0x1000,
            0x1000,
            &[attributes(&UUID_A, [0; 5])],
            1
        ),
        0
    );
    assert_eq!(pool(&mut file, &mut mock, 0x2000, 0x1000, &[], 0), 0);
    mock.taken();
    file.release(&mut mock).unwrap();
    assert_eq!(
        mock.taken(),
        [
            "stop_channel 9084",
            "release_channel 9084",
            "unmap_external 101 1000 1000",
            "pool_unmap_user 2000 101",
            "destroy_gpu_va_space 101",
            "pool_free 2000",
            "release_gpu 0",
        ]
    );
    assert!(matches!(file, File::Uninitialized));
}

#[test]
fn a_full_table_answers_no_memory() {
    let (mut file, mut mock) = (File::<2, 1>::open(), Mock::default());
    let request = |file: &mut File<2, 1>, mock: &mut Mock, command: u32, base: u64| {
        let route = ioctl::route_of(command).unwrap();
        let mut block = vec![0u8; route.size];
        put64(&mut block, 0, base);
        put64(&mut block, 8, 0x1000);
        file.ioctl(&ENV, mock, command, &mut block, MmTarget::NotUvm)
            .unwrap();
        ioctl::get32(&block, route.status)
    };
    assert_eq!(request(&mut file, &mut mock, ioctl::UVM_INITIALIZE, 0), 0);
    for base in [0x1000, 0x2000] {
        assert_eq!(
            request(&mut file, &mut mock, ioctl::UVM_CREATE_EXTERNAL_RANGE, base),
            0
        );
    }
    // The module allocates the range object before it looks for collisions.
    for base in [0x3000, 0x1000] {
        assert_eq!(
            request(&mut file, &mut mock, ioctl::UVM_CREATE_EXTERNAL_RANGE, base),
            status::NO_MEMORY.0
        );
    }
    for expected in [0, 0, status::NO_MEMORY.0] {
        assert_eq!(
            request(&mut file, &mut mock, ioctl::UVM_CREATE_RANGE_GROUP, 0),
            expected
        );
    }
}

/// One 580 request on a file of any size; returns `rmStatus`.
fn request_on<const R: usize, const C: usize>(
    file: &mut File<R, C>,
    mock: &mut Mock,
    command: u32,
    fill: &[(usize, &[u8])],
) -> u32 {
    let route = ioctl::route_of(command).unwrap();
    let mut block = vec![0u8; route.size];
    for (offset, bytes) in fill {
        block[*offset..*offset + bytes.len()].copy_from_slice(bytes);
    }
    assert_eq!(
        file.ioctl(&ENV, mock, command, &mut block, MmTarget::NotUvm),
        Ok(0)
    );
    ioctl::get32(&block, route.status)
}

/// The same request on a `KernelFile`.
fn kernel_request<const R: usize, const C: usize>(
    file: &mut KernelFile<R, C>,
    mock: &mut Mock,
    command: u32,
    fill: &[(usize, &[u8])],
) -> u32 {
    let route = ioctl::route_of(command).unwrap();
    let mut block = vec![0u8; route.size];
    for (offset, bytes) in fill {
        block[*offset..*offset + bytes.len()].copy_from_slice(bytes);
    }
    assert_eq!(
        file.ioctl(&ENV, mock, command, &mut block, false, None),
        Ok(0)
    );
    ioctl::get32(&block, route.status)
}

#[test]
fn slot_table_reuses_the_lowest_free_slot_and_tracks_its_reach() {
    let mut table = SlotTable::<u32, 4>::new();
    assert_eq!((table.bound(), table.position(|_| true)), (0, None));
    // Entries take the lowest free slot, as the search over the plain array placed them.
    for (slot, value) in [(0, 10), (1, 11), (2, 12), (3, 13)] {
        assert_eq!(table.alloc(value), Some(slot));
        assert_eq!(table.bound(), slot + 1);
    }
    // A full table: no slot, nothing written.
    assert_eq!((table.alloc(14), table.free_slot()), (None, None));
    // A slot freed below the top keeps the mark, and the next entry takes it again.
    table.clear(1);
    assert_eq!((table.bound(), table.get(1), table[1]), (4, None, None));
    assert_eq!(table.alloc(21), Some(1));
    assert_eq!(table.get(1), Some(&21));
    // Freeing the top lowers the mark over the free slots below it.
    table.clear(2);
    assert_eq!(table.bound(), 4);
    table.clear(3);
    assert_eq!(table.bound(), 2);
    table.clear(1);
    assert_eq!(table.bound(), 1);
    assert_eq!(table.iter().copied().collect::<Vec<_>>(), [10]);
    // A put past the mark raises it; get_mut reaches only occupied slots.
    table.put(3, 33);
    assert_eq!(table.bound(), 4);
    assert_eq!(table.get_mut(2), None);
    *table.get_mut(3).unwrap() += 1;
    assert_eq!(table.iter().copied().collect::<Vec<_>>(), [10, 34]);
    assert_eq!(table.position(|value| *value == 34), Some(3));
    for value in table.iter_mut() {
        *value += 1;
    }
    assert_eq!(table.iter().copied().collect::<Vec<_>>(), [11, 35]);
    // clear_where empties what matches and takes the mark down with it.
    table.clear_where(|value| *value > 20);
    assert_eq!(table.bound(), 1);
    table.clear(0);
    assert_eq!((table.bound(), table.iter().count()), (0, 0));
    // Slots past the table are ignored, not a panic.
    table.put(4, 1);
    table.clear(9);
    assert_eq!((table.bound(), table.free_slot()), (0, Some(0)));
}

#[test]
fn managed_splits_and_freed_slots_stay_visible_past_the_old_reach() {
    let (mut file, mut mock) = (File::<4, 1>::open(), Mock::default());
    assert_eq!(
        request_on(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]),
        0
    );
    let base = 0x4000_0000u64;
    let vma = Vma {
        start: base,
        end: base + 0x30_0000,
        offset: base,
        shared_rw: true,
        same_mm: true,
    };
    let create = |file: &mut File<4, 1>, mock: &mut Mock, at: u64| {
        let fill: [(usize, &[u8]); 2] = [(0, &at.to_le_bytes()), (8, &0x1000u64.to_le_bytes())];
        request_on(file, mock, ioctl::UVM_CREATE_EXTERNAL_RANGE, &fill)
    };
    let free = |file: &mut File<4, 1>, mock: &mut Mock, at: u64, length: u64| {
        let fill: [(usize, &[u8]); 2] = [(0, &at.to_le_bytes()), (8, &length.to_le_bytes())];
        request_on(file, mock, ioctl::UVM_FREE, &fill)
    };
    // Slot 0: the managed range; slot 1: an external range.
    assert_eq!(file.mmap(&ENV, &mut mock, &vma), Ok(0));
    assert_eq!(create(&mut file, &mut mock, 0x1000_0000), 0);
    // A preferred location on the middle MiB splits the managed range at both ends
    // (split_span_as_needed): the pieces take slots 2 and 3, past where the table reached.
    let (middle, mib) = (base + 0x10_0000, 0x10_0000u64);
    assert_eq!(
        request_on(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_PREFERRED_LOCATION,
            &[
                (0, &middle.to_le_bytes()),
                (8, &mib.to_le_bytes()),
                (16, &CPU_UUID)
            ]
        ),
        0
    );
    assert_eq!(file.va_space().unwrap().ranges().count(), 4);
    // Every piece is found: each one validates on its own, and together they are one
    // contiguous managed span for UVM_MIGRATE.
    for start in [base, middle, base + 0x20_0000] {
        let fill: [(usize, &[u8]); 2] = [(0, &start.to_le_bytes()), (8, &mib.to_le_bytes())];
        assert_eq!(
            request_on(&mut file, &mut mock, ioctl::UVM_VALIDATE_VA_RANGE, &fill),
            0
        );
    }
    let span = 0x30_0000u64;
    assert_eq!(
        request_on(
            &mut file,
            &mut mock,
            ioctl::UVM_MIGRATE,
            &[
                (0, &base.to_le_bytes()),
                (8, &span.to_le_bytes()),
                (16, &CPU_UUID)
            ]
        ),
        0
    );
    // A full table is still NV_ERR_NO_MEMORY.
    assert_eq!(
        create(&mut file, &mut mock, 0x1100_0000),
        status::NO_MEMORY.0
    );
    // Closing the VMA drops every piece; the external range stays.
    file.vma_closed(base);
    assert_eq!(file.va_space().unwrap().ranges().count(), 1);
    // The freed slots are taken again, then the table is full again.
    for at in [0x1100_0000, 0x1200_0000, 0x1300_0000] {
        assert_eq!(create(&mut file, &mut mock, at), 0);
    }
    assert_eq!(
        create(&mut file, &mut mock, 0x1400_0000),
        status::NO_MEMORY.0
    );
    // Each range is found and freed, and the emptied table takes four ranges again.
    for at in [0x1300_0000, 0x1000_0000, 0x1200_0000, 0x1100_0000] {
        assert_eq!(free(&mut file, &mut mock, at, 0x1000), 0);
        assert_eq!(free(&mut file, &mut mock, at, 0x1000), ADDRESS);
    }
    assert_eq!(file.va_space().unwrap().ranges().count(), 0);
    for at in [0x1500_0000, 0x1600_0000, 0x1700_0000, 0x1800_0000] {
        assert_eq!(create(&mut file, &mut mock, at), 0);
    }
    assert_eq!(
        create(&mut file, &mut mock, 0x1900_0000),
        status::NO_MEMORY.0
    );
}

#[test]
fn a_hole_punched_mapping_is_found_past_the_old_reach() {
    let (mut file, mut mock) = ready();
    let entry = [attributes(&UUID_A, [0; 5])];
    let base = 0x2000_0000u64;
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            0x10_0000
        ),
        0
    );
    assert_eq!(map(&mut file, &mut mock, base, 0x10_0000, &entry, 1), 0);
    mock.taken();
    // Mapping the middle punches a hole (uvm_ext_gpu_map_split): the head stays in slot 0, the
    // tail takes slot 1 and the new mapping slot 2, both past where the map table reached.
    assert_eq!(
        map(&mut file, &mut mock, base + 0x4_0000, 0x1_0000, &entry, 1),
        0
    );
    assert_eq!(
        mock.taken(),
        [
            "unmap_external 101 20040000 10000",
            "map_external 101 5c000052 20040000 10000 0 0"
        ]
    );
    // UVM_FREE finds all three, in slot order.
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, base, 0x10_0000),
        0
    );
    assert_eq!(
        mock.taken(),
        [
            "unmap_external 101 20000000 40000",
            "unmap_external 101 20050000 b0000",
            "unmap_external 101 20040000 10000"
        ]
    );
}

/// UVM_UNMAP_EXTERNAL of `[base, base + length)` on GPU A.
fn unmap_a(file: &mut TestFile, mock: &mut Mock, base: u64, length: u64) -> u32 {
    call(
        file,
        mock,
        ioctl::UVM_UNMAP_EXTERNAL,
        &[
            (0, &base.to_le_bytes()),
            (8, &length.to_le_bytes()),
            (0x10, &UUID_A),
        ],
    )
    .0
}

/// The reference an external mapping holds on its RM memory (stock: the dup `mem_handle`,
/// uvm_map_external.c:896-922): one per mapping; a hole punch makes two pieces that share it
/// (uvm_ext_gpu_map_split's nv_kref_get, 760-762); trims keep one piece and one reference; it goes
/// exactly once, after the PTEs of the last piece are cleared (uvm_ext_gpu_map_destroy, then
/// nv_kref_put, 1241-1242).
#[test]
fn external_mappings_share_one_reference_across_their_pieces() {
    let (mut file, mut mock) = ready();
    let entry = [attributes(&UUID_A, [0; 5])];
    let base = 0x2000_0000u64;
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            0x10_0000
        ),
        0
    );
    assert_eq!(map(&mut file, &mut mock, base, 0x10_0000, &entry, 1), 0);
    assert_eq!((mock.pins.len(), mock.refs(1)), (1, 1));
    // a trim keeps one piece and one reference
    assert_eq!(unmap_a(&mut file, &mut mock, base + 0xf_0000, 0x1_0000), 0);
    assert_eq!(mock.refs(1), 1);
    // a hole in the middle: two pieces share it
    assert_eq!(unmap_a(&mut file, &mut mock, base + 0x4_0000, 0x1_0000), 0);
    assert_eq!(mock.refs(1), 2);
    assert!(mock.freed_pins.is_empty());
    // one piece goes: the other still holds the memory
    assert_eq!(unmap_a(&mut file, &mut mock, base, 0x4_0000), 0);
    assert_eq!(mock.refs(1), 1);
    assert!(mock.freed_pins.is_empty());
    // the last piece goes: the reference goes once, after that piece's PTEs
    mock.taken();
    assert_eq!(unmap_a(&mut file, &mut mock, base + 0x5_0000, 0xa_0000), 0);
    assert_eq!(mock.refs(1), 0);
    assert_eq!(mock.freed_pins, [(1, 1)]);
    assert_eq!(mock.taken(), ["unmap_external 101 20050000 a0000"]);
    // nothing is left to unmap; the range itself frees with no further put
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, base, 0x10_0000),
        0
    );
    assert_eq!(mock.freed_pins.len(), 1);
    assert_eq!(mock.live_pins(), 0);
}

/// Mapping over an existing mapping: the parts it covers give their pieces up (a piece split
/// off the old mapping shares its reference), the new mapping holds its own; UVM_FREE then
/// puts every reference exactly once.
#[test]
fn remapping_and_free_put_every_reference_once() {
    let (mut file, mut mock) = ready();
    let entry = [attributes(&UUID_A, [0; 5])];
    let base = 0x2000_0000u64;
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            0x10_0000
        ),
        0
    );
    assert_eq!(map(&mut file, &mut mock, base, 0x10_0000, &entry, 1), 0);
    assert_eq!(
        map(&mut file, &mut mock, base + 0x4_0000, 0x1_0000, &entry, 1),
        0
    );
    assert_eq!((mock.refs(1), mock.refs(2)), (2, 1));
    // a mapping covering the whole old one replaces both of its pieces
    assert_eq!(map(&mut file, &mut mock, base, 0x8_0000, &entry, 1), 0);
    assert_eq!((mock.refs(1), mock.refs(2), mock.refs(3)), (1, 0, 1));
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, base, 0x10_0000),
        0
    );
    assert_eq!(mock.live_pins(), 0);
    let mut freed: Vec<u32> = mock.freed_pins.iter().map(|(pin, _)| *pin).collect();
    freed.sort_unstable();
    assert_eq!(freed, [1, 2, 3]);
}

/// A failed mapping holds no reference (the backend's error path drops its own); when a second
/// GPU of the same request fails, the first GPU's mapping gives its reference back.
#[test]
fn failed_external_mappings_hold_no_reference() {
    let (mut file, mut mock) = ready();
    let base = 0x2000_0000u64;
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            0x10_0000
        ),
        0
    );
    mock.fail = Some(("map_external", NvStatus(0x51)));
    let entry = [attributes(&UUID_A, [0; 5])];
    assert_eq!(map(&mut file, &mut mock, base, 0x1000, &entry, 1), 0x51);
    mock.fail = None;
    assert!(mock.pins.is_empty());
    let two = [attributes(&UUID_A, [0; 5]), attributes(&UUID_C, [0; 5])];
    assert_eq!(map(&mut file, &mut mock, base, 0x1000, &two, 2), DEVICE);
    assert_eq!(mock.pins.len(), 1);
    assert_eq!(mock.live_pins(), 0);
    assert_eq!(mock.freed_pins.len(), 1);
}

/// Every teardown path puts every reference: unregistering the GPU VA space, unregistering the
/// GPU, and closing the file (`uvm_va_space_destroy`).
#[test]
fn teardown_paths_put_every_reference() {
    let entry = [attributes(&UUID_A, [0; 5])];
    let base = 0x2000_0000u64;
    let mapped = |file: &mut TestFile, mock: &mut Mock| {
        assert_eq!(
            range(
                file,
                mock,
                ioctl::UVM_CREATE_EXTERNAL_RANGE,
                base,
                0x10_0000
            ),
            0
        );
        assert_eq!(map(file, mock, base, 0x10_0000, &entry, 1), 0);
        assert_eq!(map(file, mock, base + 0x4_0000, 0x1_0000, &entry, 1), 0);
        assert_eq!(mock.live_pins(), 2);
    };
    for command in [
        Some(ioctl::UVM_UNREGISTER_GPU_VASPACE),
        Some(ioctl::UVM_UNREGISTER_GPU),
        None,
    ] {
        let (mut file, mut mock) = ready();
        mapped(&mut file, &mut mock);
        match command {
            Some(command) => assert_eq!(call(&mut file, &mut mock, command, &[(0, &UUID_A)]).0, 0),
            None => file.release(&mut mock).unwrap(),
        }
        assert_eq!(mock.live_pins(), 0, "{command:?}");
        // three pieces (two of them sharing the first reference), two references, each put once
        assert_eq!(mock.freed_pins.len(), 2, "{command:?}");
    }
}

#[test]
fn release_empties_the_range_and_map_tables() {
    let (mut file, mut mock) = (KernelFile::<4, 1>::new(), Mock::default());
    let fd = (-1i32).to_le_bytes();
    let handles = [
        8u32.to_le_bytes(),
        0xc1d0_0001u32.to_le_bytes(),
        0x5c00_0038u32.to_le_bytes(),
    ];
    let open = |file: &mut KernelFile<4, 1>, mock: &mut Mock| {
        assert_eq!(kernel_request(file, mock, ioctl::UVM_INITIALIZE, &[]), 0);
        assert_eq!(
            kernel_request(
                file,
                mock,
                ioctl::UVM_REGISTER_GPU,
                &[(0, &UUID_A), (0x18, &fd)]
            ),
            0
        );
        let fill: [(usize, &[u8]); 4] = [
            (0, &UUID_A),
            (0x10, &handles[0]),
            (0x14, &handles[1]),
            (0x18, &handles[2]),
        ];
        assert_eq!(
            kernel_request(file, mock, ioctl::UVM_REGISTER_GPU_VASPACE, &fill),
            0
        );
    };
    let create = |file: &mut KernelFile<4, 1>, mock: &mut Mock, at: u64| {
        let fill: [(usize, &[u8]); 2] = [(0, &at.to_le_bytes()), (8, &0x1000u64.to_le_bytes())];
        kernel_request(file, mock, ioctl::UVM_CREATE_EXTERNAL_RANGE, &fill)
    };
    let map_one = |file: &mut KernelFile<4, 1>, mock: &mut Mock, at: u64| {
        let route = ioctl::route_of(ioctl::UVM_MAP_EXTERNAL_ALLOCATION).unwrap();
        let mut block = vec![0u8; route.size];
        put64(&mut block, 0, at);
        put64(&mut block, 8, 0x1000);
        block[0x18..0x18 + 0x24].copy_from_slice(&attributes(&UUID_A, [0; 5]));
        put64(&mut block, 0x2418, 1);
        assert_eq!(
            file.ioctl(&ENV, mock, route.command, &mut block, false, None),
            Ok(0)
        );
        ioctl::get32(&block, route.status)
    };
    open(&mut file, &mut mock);
    for at in [0x1000_0000, 0x1100_0000, 0x1200_0000, 0x1300_0000] {
        assert_eq!(create(&mut file, &mut mock, at), 0);
        assert_eq!(map_one(&mut file, &mut mock, at), 0);
    }
    assert_eq!(
        create(&mut file, &mut mock, 0x1400_0000),
        status::NO_MEMORY.0
    );
    // uvm_va_space_destroy: the mappings go with the GPU VA space, then every range.
    file.release(&mut mock).unwrap();
    // The kernel file keeps its storage: initialized again, its tables start empty.
    open(&mut file, &mut mock);
    assert_eq!(file.va_space().unwrap().ranges().count(), 0);
    for at in [0x1500_0000, 0x1600_0000, 0x1700_0000, 0x1800_0000] {
        assert_eq!(create(&mut file, &mut mock, at), 0);
        assert_eq!(map_one(&mut file, &mut mock, at), 0);
    }
    assert_eq!(
        create(&mut file, &mut mock, 0x1900_0000),
        status::NO_MEMORY.0
    );
    mock.taken();
    // A freed range unmaps only its own mapping: none survived the release.
    assert_eq!(
        kernel_request(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            &[
                (0, &0x1600_0000u64.to_le_bytes()),
                (8, &0x1000u64.to_le_bytes())
            ]
        ),
        0
    );
    let token = mock.next_token + 0x100;
    assert_eq!(
        mock.taken(),
        [format!("unmap_external {token:x} 16000000 1000")]
    );
}

/// `UvmGpuMappingAttributes` as `MappingAttributes::read` takes it apart: (field, offset,
/// size) in header order, the order of the `attribute` records of
/// `tools/check_uvm_ioctl_layout.py`.
const ATTRIBUTE_LAYOUT: [(&str, usize, usize); 6] = [
    ("gpuUuid", 0, 16),
    ("gpuMappingType", 0x10, 4),
    ("gpuCachingType", 0x14, 4),
    ("gpuFormatType", 0x18, 4),
    ("gpuElementBits", 0x1c, 4),
    ("gpuCompressionType", 0x20, 4),
];

#[test]
fn mapping_attributes_read_follows_the_attribute_layout() {
    // Distinct bytes in every field: read() must take each member from its own offset.
    let base = 8;
    let mut block = vec![0u8; base + ioctl::ATTRIBUTES_SIZE];
    for (index, (_, offset, size)) in ATTRIBUTE_LAYOUT.iter().enumerate() {
        for byte in 0..*size {
            block[base + offset + byte] = 0x10 * (index as u8 + 1) + byte as u8;
        }
    }
    let field = |index: usize| {
        let (_, offset, size) = ATTRIBUTE_LAYOUT[index];
        block[base + offset..base + offset + size].to_vec()
    };
    let read = MappingAttributes::read(&block, base);
    assert_eq!(read.gpu_uuid.to_vec(), field(0));
    assert_eq!(read.mapping_type.to_le_bytes().to_vec(), field(1));
    assert_eq!(read.caching_type.to_le_bytes().to_vec(), field(2));
    assert_eq!(read.format_type.to_le_bytes().to_vec(), field(3));
    assert_eq!(read.element_bits.to_le_bytes().to_vec(), field(4));
    assert_eq!(read.compression_type.to_le_bytes().to_vec(), field(5));
    // The members tile the structure.
    let (_, last, size) = ATTRIBUTE_LAYOUT[5];
    assert_eq!(last + size, ioctl::ATTRIBUTES_SIZE);
}

#[test]
#[ignore = "needs NV_RS_UVM_IOCTL_LAYOUT (target/uvm/ioctl-layout.txt)"]
fn ioctl_layout_matches_the_public_headers() {
    let text = std::fs::read_to_string(std::env::var("NV_RS_UVM_IOCTL_LAYOUT").unwrap()).unwrap();
    let hex = |text: &str| usize::from_str_radix(text, 16).unwrap();
    // Offsets the handlers of `va_space` read and write.
    let used: &[(&str, &str, usize, usize)] = &[
        ("UVM_INITIALIZE", "flags", 0, 8),
        ("UVM_MM_INITIALIZE", "uvmFd", 0, 4),
        ("UVM_PAGEABLE_MEM_ACCESS", "pageableMemAccess", 0, 1),
        ("UVM_REGISTER_GPU", "gpu_uuid", 0, 16),
        ("UVM_REGISTER_GPU", "numaEnabled", 0x10, 1),
        ("UVM_REGISTER_GPU", "numaNodeId", 0x14, 4),
        ("UVM_REGISTER_GPU", "rmCtrlFd", 0x18, 4),
        ("UVM_REGISTER_GPU", "hClient", 0x1c, 4),
        ("UVM_REGISTER_GPU", "hSmcPartRef", 0x20, 4),
        ("UVM_UNREGISTER_GPU", "gpu_uuid", 0, 16),
        ("UVM_CREATE_RANGE_GROUP", "rangeGroupId", 0, 8),
        ("UVM_DESTROY_RANGE_GROUP", "rangeGroupId", 0, 8),
        ("UVM_REGISTER_GPU_VASPACE", "gpuUuid", 0, 16),
        ("UVM_REGISTER_GPU_VASPACE", "rmCtrlFd", 0x10, 4),
        ("UVM_REGISTER_GPU_VASPACE", "hClient", 0x14, 4),
        ("UVM_REGISTER_GPU_VASPACE", "hVaSpace", 0x18, 4),
        ("UVM_UNREGISTER_GPU_VASPACE", "gpuUuid", 0, 16),
        ("UVM_REGISTER_CHANNEL", "gpuUuid", 0, 16),
        ("UVM_REGISTER_CHANNEL", "rmCtrlFd", 0x10, 4),
        ("UVM_REGISTER_CHANNEL", "hClient", 0x14, 4),
        ("UVM_REGISTER_CHANNEL", "hChannel", 0x18, 4),
        ("UVM_REGISTER_CHANNEL", "base", 0x20, 8),
        ("UVM_REGISTER_CHANNEL", "length", 0x28, 8),
        // Present in the block but not read by uvm_api_unregister_channel.
        ("UVM_UNREGISTER_CHANNEL", "gpuUuid", 0, 16),
        ("UVM_UNREGISTER_CHANNEL", "hClient", 0x10, 4),
        ("UVM_UNREGISTER_CHANNEL", "hChannel", 0x14, 4),
        ("UVM_CREATE_EXTERNAL_RANGE", "base", 0, 8),
        ("UVM_CREATE_EXTERNAL_RANGE", "length", 8, 8),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "base", 0, 8),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "length", 8, 8),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "offset", 0x10, 8),
        (
            "UVM_MAP_EXTERNAL_ALLOCATION",
            "perGpuAttributes",
            0x18,
            0x2400,
        ),
        (
            "UVM_MAP_EXTERNAL_ALLOCATION",
            "gpuAttributesCount",
            0x2418,
            8,
        ),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "rmCtrlFd", 0x2420, 4),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "hClient", 0x2424, 4),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "hMemory", 0x2428, 4),
        ("UVM_FREE", "base", 0, 8),
        ("UVM_FREE", "length", 8, 8),
        ("UVM_MAP_DYNAMIC_PARALLELISM_REGION", "base", 0, 8),
        ("UVM_MAP_DYNAMIC_PARALLELISM_REGION", "length", 8, 8),
        ("UVM_MAP_DYNAMIC_PARALLELISM_REGION", "gpuUuid", 0x10, 16),
        ("UVM_ALLOC_SEMAPHORE_POOL", "base", 0, 8),
        ("UVM_ALLOC_SEMAPHORE_POOL", "length", 8, 8),
        ("UVM_ALLOC_SEMAPHORE_POOL", "perGpuAttributes", 0x10, 0x2400),
        ("UVM_ALLOC_SEMAPHORE_POOL", "gpuAttributesCount", 0x2410, 8),
        ("UVM_VALIDATE_VA_RANGE", "base", 0, 8),
        ("UVM_VALIDATE_VA_RANGE", "length", 8, 8),
    ];
    let (mut routes, mut fields, mut attribute_fields) = (0, 0, 0);
    for line in text.lines().filter(|line| !line.starts_with('#')) {
        let field: Vec<&str> = line.split(' ').collect();
        match field[0] {
            "ioctl" => {
                let route = ioctl::ROUTES[routes];
                assert_eq!(
                    (
                        hex(field[1]) as u32,
                        field[2],
                        hex(field[3]),
                        hex(field[4]),
                        field[5] == "1",
                        field[6] == "1"
                    ),
                    (
                        route.command,
                        route.name,
                        route.size,
                        route.status,
                        route.needs_va_space,
                        route.heap
                    )
                );
                routes += 1;
            }
            "field" if field[2] == "rmStatus" => {
                let route = ioctl::ROUTES
                    .iter()
                    .find(|route| route.name == field[1])
                    .unwrap();
                assert_eq!((hex(field[3]), hex(field[4])), (route.status, 4));
            }
            "field" => {
                let expected = used
                    .iter()
                    .find(|entry| entry.0 == field[1] && entry.1 == field[2]);
                let expected = expected.unwrap_or_else(|| panic!("{line} is not used"));
                assert_eq!(
                    (hex(field[3]), hex(field[4])),
                    (expected.2, expected.3),
                    "{line}"
                );
                fields += 1;
            }
            "attributes" => assert_eq!(hex(field[1]), ioctl::ATTRIBUTES_SIZE),
            "attribute" => {
                assert!(
                    ATTRIBUTE_LAYOUT.contains(&(field[1], hex(field[2]), hex(field[3]))),
                    "{line}"
                );
                attribute_fields += 1;
            }
            "constant" => {
                let value = u64::from_str_radix(field[2], 16).unwrap();
                let expected = match field[1] {
                    "UVM_DEINITIALIZE" => u64::from(ioctl::UVM_DEINITIALIZE),
                    "UVM_MAX_GPUS" => ioctl::MAX_GPUS as u64,
                    "UVM_INIT_FLAGS_MASK" => ioctl::INIT_FLAGS_MASK,
                    other => panic!("constant {other}"),
                };
                assert_eq!(value, expected, "{line}");
            }
            other => panic!("record {other}"),
        }
    }
    assert_eq!(
        (routes, fields, attribute_fields),
        (ioctl::ROUTES.len(), used.len(), 6)
    );
}

/// Value of `"key":` in one flat JSON object line (a string without escapes, or a number).
fn json<'a>(line: &'a str, key: &str) -> &'a str {
    let start = line.find(&format!("\"{key}\":")).unwrap() + key.len() + 3;
    let rest = &line[start..];
    match rest.strip_prefix('"') {
        Some(text) => &text[..text.find('"').unwrap()],
        None => &rest[..rest.find([',', '}']).unwrap()],
    }
}

#[test]
#[ignore = "needs NV_RS_UVM_CAPTURE (captured ioctl payloads of the original)"]
fn captured_uvm_requests_are_answered_as_by_the_original() {
    // analysis-580.178.04/reports/cuda-compute-exact-allocation-ioctl-payloads.jsonl: a
    // libcuda context on the original driver with eight V100s visible. Each line has the
    // parameter block before and after the ioctl.
    //
    // The environment is the loaded module's (no MMU notifiers). The backend accepts every
    // request, reports each GPU as a Volta GPU without NUMA onlining under the UUID it was
    // asked for, and reports no context buffers for any channel: which buffers the eight
    // graphics channels have is RM state (nvUvmInterfaceRetainChannel) that the capture
    // does not contain, and no reply byte depends on it.
    //
    // Masks: none. Every byte of every reply is compared.
    let text = std::fs::read_to_string(std::env::var("NV_RS_UVM_CAPTURE").unwrap()).unwrap();
    let mut va_file = File::<128, 40>::open();
    let mut mm_file = File::<128, 40>::open();
    let mut mock = Mock::default();
    let mut counts = std::collections::BTreeMap::<u32, usize>::new();
    let mut mapped_pool = false;
    for line in text
        .lines()
        .filter(|line| json(line, "device") == "/dev/nvidia-uvm")
    {
        let command =
            u32::from_str_radix(json(line, "request").trim_start_matches("0x"), 16).unwrap();
        let parse = |key| -> Vec<u8> {
            let text = json(line, key);
            (0..text.len() / 2)
                .map(|at| u8::from_str_radix(&text[2 * at..2 * at + 2], 16).unwrap())
                .collect()
        };
        let (mut block, after) = (parse("before"), parse("after"));
        let route = ioctl::route_of(command).unwrap();
        assert_eq!(block.len(), route.size, "captured size of {}", route.name);
        assert_eq!(
            (json(line, "return"), json(line, "size_requested")),
            ("0", &*format!("{}", route.size))
        );
        // Descriptor 9 is the VA space file, 10 the mm file (it names 9).
        let returned = match json(line, "fd") {
            "9" => {
                if command == ioctl::UVM_FREE && ioctl::get64(&block, 0) == 0x2_06a0_0000 {
                    // libcuda replaced the pool's mapping by an anonymous one first.
                    assert!(mapped_pool);
                    va_file.vma_closed(0x2_06a0_0000);
                }
                va_file.ioctl(&ENV, &mut mock, command, &mut block, MmTarget::NotUvm)
            }
            "10" => {
                assert_eq!(
                    (command, ioctl::get32(&block, 0)),
                    (ioctl::UVM_MM_INITIALIZE, 9)
                );
                mm_file.ioctl(
                    &ENV,
                    &mut mock,
                    command,
                    &mut block,
                    MmTarget::Other(&mut va_file),
                )
            }
            other => panic!("descriptor {other}"),
        };
        assert_eq!(returned, Ok(0));
        assert_eq!(
            block,
            after,
            "reply of {} (request {})",
            route.name,
            counts.values().sum::<usize>() + 1
        );
        *counts.entry(command).or_default() += 1;
        if command == ioctl::UVM_ALLOC_SEMAPHORE_POOL {
            // The strace of the same sequence shows the pool mapped right after this
            // ioctl: mmap(0x206a00000, 2 MiB, MAP_SHARED | MAP_FIXED, offset = address).
            let vma = Vma {
                start: 0x2_06a0_0000,
                end: 0x2_06c0_0000,
                offset: 0x2_06a0_0000,
                shared_rw: true,
                same_mm: true,
            };
            assert_eq!(va_file.mmap(&ENV, &mut mock, &vma), Ok(0));
            mapped_pool = true;
        }
    }
    let seen: Vec<(u32, usize)> = counts.into_iter().collect();
    assert_eq!(
        seen,
        [
            (0x17, 15),
            (0x18, 14),
            (0x19, 1),
            (0x1a, 1),
            (0x1b, 32),
            (0x1c, 32),
            (0x21, 27),
            (0x22, 29),
            (0x25, 8),
            (0x27, 1),
            (0x41, 1),
            (0x44, 1),
            (0x48, 1),
            (0x49, 27),
            (0x4b, 1),
            (0x3000_0001, 1)
        ]
    );
    // What is left when libcuda is done: nothing but the eight registered GPUs.
    let va_space = va_file.va_space().unwrap();
    assert_eq!(
        (va_space.ranges().count(), va_space.registered_channels()),
        (0, 0)
    );
    assert_eq!(
        mock.log
            .iter()
            .filter(|line| line.starts_with("map_external"))
            .count(),
        27
    );
    assert_eq!(
        mock.log
            .iter()
            .filter(|line| line.starts_with("unmap_external"))
            .count(),
        27
    );
    mock.taken();
    va_file.release(&mut mock).unwrap();
    assert_eq!(mock.log.len(), 8);
    assert!(mock.log.iter().all(|line| line.starts_with("release_gpu")));
    std::println!("192 captured UVM ioctls replied identically, no mask");
}

/// Keep the helper types in use where a test does not need them.
#[test]
fn environment_of_the_proprietary_build() {
    assert_eq!(
        (ENV.va_space_mm, ENV.pageable_memory, ENV.cpu_va_bits),
        (false, false, 48)
    );
    assert_eq!(GpuProperties::volta(3, UUID_C).max_channel_va, 1 << 40);
    let _: Option<String> = None;
}

#[test]
fn pageable_on_gpu_atomics_and_maintenance_ioctls_match_580() {
    let (mut file, mut mock) = (File::<8, 4>::open(), Mock::default());
    let run = |file: &mut File<8, 4>, mock: &mut Mock, cmd: u32, block: &mut [u8]| -> u32 {
        file.ioctl(&ENV, mock, cmd, block, MmTarget::NotUvm)
            .unwrap();
        let route = ioctl::route_of(cmd).unwrap();
        ioctl::get32(block, route.status)
    };
    let mut init = vec![0u8; 0x10];
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &mut init),
        0
    );

    // Unregistered GPU -> INVALID_DEVICE (0x1b) for pageable_on_gpu & system_wide_atomics.
    let mut pg_gpu = vec![0u8; 0x18];
    pg_gpu[0..16].copy_from_slice(&UUID_A);
    pg_gpu[16] = 0xff;
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_PAGEABLE_MEM_ACCESS_ON_GPU,
            &mut pg_gpu
        ),
        status::INVALID_DEVICE.0
    );
    let mut atomics = vec![0u8; 0x14];
    atomics[0..16].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ENABLE_SYSTEM_WIDE_ATOMICS,
            &mut atomics
        ),
        status::INVALID_DEVICE.0
    );

    // Register GPU A.
    let mut reg = vec![0u8; 0x28];
    reg[0..16].copy_from_slice(&UUID_A);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_REGISTER_GPU, &mut reg),
        0
    );

    // Registered GPU A -> pageable_on_gpu succeeds (0 on non-HMM ENV), atomics -> NOT_SUPPORTED on Volta+.
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_PAGEABLE_MEM_ACCESS_ON_GPU,
            &mut pg_gpu
        ),
        0
    );
    assert_eq!(pg_gpu[16], 0);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ENABLE_SYSTEM_WIDE_ATOMICS,
            &mut atomics
        ),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_DISABLE_SYSTEM_WIDE_ATOMICS,
            &mut atomics
        ),
        status::NOT_SUPPORTED.0
    );

    // Maintenance ioctls: flush events, clean up zombie resources, clear access counters.
    for cmd in [
        ioctl::UVM_TOOLS_FLUSH_EVENTS,
        ioctl::UVM_CLEAN_UP_ZOMBIE_RESOURCES,
        ioctl::UVM_CLEAR_ALL_ACCESS_COUNTERS,
    ] {
        let mut blk = vec![0u8; 4];
        assert_eq!(run(&mut file, &mut mock, cmd, &mut blk), 0);
    }

    // Range group migration policy & set_range_group.
    let mut create_rg = vec![0u8; 0x10];
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_RANGE_GROUP,
            &mut create_rg
        ),
        0
    );
    let rg_id = ioctl::get64(&create_rg, 0);
    let mut mig_rg = vec![0u8; 0x110];
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_PREVENT_MIGRATION_RANGE_GROUPS,
            &mut mig_rg
        ),
        status::INVALID_ARGUMENT.0
    );
    put64(&mut mig_rg, 0, rg_id);
    put64(&mut mig_rg, 0x100, 1);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_PREVENT_MIGRATION_RANGE_GROUPS,
            &mut mig_rg
        ),
        0
    );
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ALLOW_MIGRATION_RANGE_GROUPS,
            &mut mig_rg
        ),
        0
    );
    let mut set_rg = vec![0u8; 0x20];
    put64(&mut set_rg, 0, 0x10000);
    put64(&mut set_rg, 8, 0x1000);
    put64(&mut set_rg, 16, 999);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_RANGE_GROUP,
            &mut set_rg
        ),
        status::OBJECT_NOT_FOUND.0
    );
    put64(&mut set_rg, 16, rg_id);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_RANGE_GROUP,
            &mut set_rg
        ),
        status::INVALID_ADDRESS.0
    );

    // Peer access: register GPU B, enable A<->B, duplicate enable fails, disable succeeds, double disable fails.
    let mut reg_b = vec![0u8; 0x28];
    reg_b[0..16].copy_from_slice(&UUID_B);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_REGISTER_GPU, &mut reg_b),
        0
    );
    let mut peer = vec![0u8; 0x24];
    peer[0..16].copy_from_slice(&UUID_A);
    peer[16..32].copy_from_slice(&UUID_B);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ENABLE_PEER_ACCESS,
            &mut peer
        ),
        0
    );
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ENABLE_PEER_ACCESS,
            &mut peer
        ),
        status::INVALID_DEVICE.0
    );
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_DISABLE_PEER_ACCESS,
            &mut peer
        ),
        0
    );
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_DISABLE_PEER_ACCESS,
            &mut peer
        ),
        status::INVALID_DEVICE.0
    );

    // Memory policy & discard ioctls (uvm_policy.c error ordering).
    for cmd in [
        ioctl::UVM_SET_PREFERRED_LOCATION,
        ioctl::UVM_UNSET_PREFERRED_LOCATION,
        ioctl::UVM_ENABLE_READ_DUPLICATION,
        ioctl::UVM_DISABLE_READ_DUPLICATION,
        ioctl::UVM_SET_ACCESSED_BY,
        ioctl::UVM_UNSET_ACCESSED_BY,
    ] {
        let route = ioctl::route_of(cmd).unwrap();
        let mut blk = vec![0u8; route.size];
        assert_eq!(
            run(&mut file, &mut mock, cmd, &mut blk),
            status::INVALID_ADDRESS.0
        );
    }
    let mut discard = vec![0u8; 0x20];
    put64(&mut discard, 16, 2); // invalid flags -> INVALID_ARGUMENT before range check
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_DISCARD, &mut discard),
        status::INVALID_ARGUMENT.0
    );
    put64(&mut discard, 16, 1); // UVM_DISCARD_FLAGS_UNMAP -> INVALID_ADDRESS on non-managed range
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_DISCARD, &mut discard),
        status::INVALID_ADDRESS.0
    );

    // UVM_MIGRATE_RANGE_GROUP (0x35): rangeGroupId @ 0, destinationUuid @ 8.
    let mut mig_rg_io = vec![0u8; 0x20];
    put64(&mut mig_rg_io, 0, 999);
    mig_rg_io[8..24].copy_from_slice(&CPU_UUID); // CPU UUID
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_MIGRATE_RANGE_GROUP,
            &mut mig_rg_io
        ),
        status::OBJECT_NOT_FOUND.0
    );
    put64(&mut mig_rg_io, 0, rg_id);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_MIGRATE_RANGE_GROUP,
            &mut mig_rg_io
        ),
        0
    );

    // UVM_MIGRATE (0x33): invalid range -> INVALID_ADDRESS, invalid flags -> INVALID_ARGUMENT,
    // missing GPU VA space -> INVALID_DEVICE.
    let mut mig = vec![0u8; 0x50];
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_MIGRATE, &mut mig),
        status::INVALID_ADDRESS.0
    );
    put64(&mut mig, 0, 0x10000);
    put64(&mut mig, 8, 0x1000);
    put32(&mut mig, 32, 4); // test-only flag -> INVALID_ARGUMENT
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_MIGRATE, &mut mig),
        status::INVALID_ARGUMENT.0
    );
    put32(&mut mig, 32, 0);
    mig[16..32].copy_from_slice(&UUID_A);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_MIGRATE, &mut mig),
        status::INVALID_DEVICE.0
    );

    // UVM_ALLOC_DEVICE_P2P (0x4e): invalid range -> INVALID_ARGUMENT, unregistered -> INVALID_DEVICE, registered -> NOT_SUPPORTED.
    let mut p2p_alloc = vec![0u8; 0x38];
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ALLOC_DEVICE_P2P,
            &mut p2p_alloc
        ),
        status::INVALID_ARGUMENT.0
    );
    put64(&mut p2p_alloc, 0, 0x10000);
    put64(&mut p2p_alloc, 8, 0x1000);
    p2p_alloc[24..40].copy_from_slice(&UUID_C);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ALLOC_DEVICE_P2P,
            &mut p2p_alloc
        ),
        status::INVALID_DEVICE.0
    );
    p2p_alloc[24..40].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ALLOC_DEVICE_P2P,
            &mut p2p_alloc
        ),
        status::NOT_SUPPORTED.0
    );

    // UVM_POPULATE_PAGEABLE (0x47): non-zero flags -> INVALID_ARGUMENT, invalid range -> INVALID_ADDRESS, valid -> OK.
    let mut pop = vec![0u8; 0x18];
    put32(&mut pop, 16, 1);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_POPULATE_PAGEABLE, &mut pop),
        status::INVALID_ARGUMENT.0
    );
    put32(&mut pop, 16, 0);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_POPULATE_PAGEABLE, &mut pop),
        status::INVALID_ADDRESS.0
    );
    put64(&mut pop, 0, 0x10000);
    put64(&mut pop, 8, 0x2000);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_POPULATE_PAGEABLE, &mut pop),
        0
    );

    // UVM_MAP_EXTERNAL_SPARSE (0x4a): unaligned/missing range -> INVALID_ADDRESS, missing VA space -> INVALID_DEVICE.
    let mut sparse = vec![0u8; 0x28];
    put64(&mut sparse, 0, 0x1000);
    put64(&mut sparse, 8, 0x1000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_MAP_EXTERNAL_SPARSE,
            &mut sparse
        ),
        status::INVALID_ADDRESS.0
    );
    let mut ext = vec![0u8; 0x18];
    put64(&mut ext, 0, 0x10_0000);
    put64(&mut ext, 8, 0x20_0000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            &mut ext
        ),
        0
    );
    put64(&mut sparse, 0, 0x10_0000);
    put64(&mut sparse, 8, 0x10_0000);
    sparse[16..32].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_MAP_EXTERNAL_SPARSE,
            &mut sparse
        ),
        status::INVALID_DEVICE.0
    );
}

#[test]
fn managed_range_policy_and_migrate_match_uvm_policy_c() {
    fn run(file: &mut File<16, 4>, mock: &mut Mock, cmd: u32, block: &mut [u8]) -> u32 {
        assert_eq!(
            file.ioctl(
                &Environment::PROPRIETARY_BUILD,
                mock,
                cmd,
                block,
                MmTarget::NotUvm,
            )
            .unwrap(),
            0
        );
        let off = ioctl::route_of(cmd).unwrap().status;
        u32::from_le_bytes(block[off..off + 4].try_into().unwrap())
    }
    let mut mock = Mock::default();
    let mut file = File::<16, 4>::open();
    let mut init = vec![0u8; 0x10];
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &mut init),
        0
    );

    // mmap creates a RangeKind::Managed range [0x4000_0000, 0x4020_0000).
    let vma = Vma {
        start: 0x4000_0000,
        end: 0x4020_0000,
        offset: 0x4000_0000,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(
        file.mmap(&Environment::PROPRIETARY_BUILD, &mut mock, &vma)
            .unwrap(),
        0
    );

    // UVM_DISABLE_READ_DUPLICATION / UVM_ENABLE_READ_DUPLICATION succeed on managed subrange.
    for cmd in [
        ioctl::UVM_DISABLE_READ_DUPLICATION,
        ioctl::UVM_ENABLE_READ_DUPLICATION,
        ioctl::UVM_UNSET_PREFERRED_LOCATION,
    ] {
        let route = ioctl::route_of(cmd).unwrap();
        let mut blk = vec![0u8; route.size];
        put64(&mut blk, 0, 0x4000_0000);
        put64(&mut blk, 8, 0x20_0000);
        assert_eq!(run(&mut file, &mut mock, cmd, &mut blk), 0);
    }

    // UVM_SET_PREFERRED_LOCATION with CPU UUID succeeds; unknown GPU -> INVALID_DEVICE.
    let mut pref = vec![
        0u8;
        ioctl::route_of(ioctl::UVM_SET_PREFERRED_LOCATION)
            .unwrap()
            .size
    ];
    put64(&mut pref, 0, 0x4000_0000);
    put64(&mut pref, 8, 0x1_0000);
    pref[16..32].copy_from_slice(&CPU_UUID);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_PREFERRED_LOCATION,
            &mut pref
        ),
        0
    );
    pref[16..32].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_PREFERRED_LOCATION,
            &mut pref
        ),
        status::INVALID_DEVICE.0
    );

    // UVM_DISCARD and UVM_MIGRATE to CPU succeed on managed range.
    let mut discard = vec![0u8; 0x20];
    put64(&mut discard, 0, 0x4000_0000);
    put64(&mut discard, 8, 0x1_0000);
    put64(&mut discard, 16, 0);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_DISCARD, &mut discard),
        0
    );

    let mut mig = vec![0u8; 0x50];
    put64(&mut mig, 0, 0x4000_0000);
    put64(&mut mig, 8, 0x1_0000);
    mig[16..32].copy_from_slice(&CPU_UUID);
    assert_eq!(run(&mut file, &mut mock, ioctl::UVM_MIGRATE, &mut mig), 0);
}

#[test]
fn managed_policy_tracking_prefetch_and_range_group_migration() {
    fn run(file: &mut File<32, 4>, mock: &mut Mock, cmd: u32, block: &mut [u8]) -> u32 {
        assert_eq!(
            file.ioctl(&ENV, mock, cmd, block, MmTarget::NotUvm)
                .unwrap(),
            0
        );
        let off = ioctl::route_of(cmd).unwrap().status;
        u32::from_le_bytes(block[off..off + 4].try_into().unwrap())
    }

    let mut mock = Mock::default();
    let mut file = File::<32, 4>::open();
    let mut init = vec![0u8; 0x10];
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &mut init),
        0
    );

    // Register GPU A and its GPU VA space BEFORE mmap (matching libcuda order).
    let mut reg_gpu = vec![0u8; 0x28];
    reg_gpu[..16].copy_from_slice(&UUID_A);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_REGISTER_GPU, &mut reg_gpu),
        0
    );

    let mut reg_va = vec![0u8; 0x20];
    reg_va[..16].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_REGISTER_GPU_VASPACE,
            &mut reg_va
        ),
        0
    );

    // Allocate a semaphore pool for async UVM_MIGRATE semaphore release testing.
    let mut sem = vec![0u8; 0x2420];
    put64(&mut sem, 0, 0x2000_0000);
    put64(&mut sem, 8, 0x1000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ALLOC_SEMAPHORE_POOL,
            &mut sem
        ),
        0
    );

    // mmap creates a 256 KiB managed range [0x4000_0000, 0x4004_0000).
    let vma = Vma {
        start: 0x4000_0000,
        end: 0x4004_0000,
        offset: 0x4000_0000,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(file.mmap(&ENV, &mut mock, &vma).unwrap(), 0);
    let _ = mock.taken();

    // 1. Set preferred location to GPU A on first 128 KiB, CPU on second 128 KiB -> splits range.
    let mut pref = vec![0u8; 0x28];
    put64(&mut pref, 0, 0x4000_0000);
    put64(&mut pref, 8, 0x2_0000);
    pref[16..32].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_PREFERRED_LOCATION,
            &mut pref
        ),
        0
    );
    put64(&mut pref, 0, 0x4002_0000);
    put64(&mut pref, 8, 0x2_0000);
    pref[16..32].copy_from_slice(&CPU_UUID);
    put32(&mut pref, 32, (-1i32) as u32);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_PREFERRED_LOCATION,
            &mut pref
        ),
        0
    );
    let managed: Vec<Range> = file
        .va_space()
        .unwrap()
        .ranges()
        .copied()
        .filter(|r| matches!(r.kind, RangeKind::Managed { .. }))
        .collect();
    assert_eq!(managed.len(), 2);
    for r in &managed {
        let RangeKind::Managed {
            vma_base, policy, ..
        } = r.kind
        else {
            unreachable!()
        };
        assert_eq!(vma_base, 0x4000_0000);
        if r.start == 0x4000_0000 {
            assert_eq!(r.end, 0x4001_ffff);
            assert_eq!(policy.preferred_location, Some(ProcessorId::Gpu(0)));
        } else {
            assert_eq!(r.start, 0x4002_0000);
            assert_eq!(r.end, 0x4003_ffff);
            assert_eq!(policy.preferred_location, Some(ProcessorId::Cpu));
            assert_eq!(policy.preferred_nid, -1);
        }
    }

    // 2. SET_ACCESSED_BY on GPU A eagerly maps GPU PTEs when read duplication is not enabled.
    let mut acc = vec![0u8; 0x28];
    put64(&mut acc, 0, 0x4000_0000);
    put64(&mut acc, 8, 0x2_0000);
    acc[16..32].copy_from_slice(&UUID_A);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_SET_ACCESSED_BY, &mut acc),
        0
    );
    assert_eq!(
        mock.taken(),
        vec!["managed_prefetch_gpu 101 40000000 20000"]
    );

    // 3. Enable read duplication on second half, then SET_ACCESSED_BY -> read dup takes precedence (no eager map).
    let mut rd = vec![0u8; 0x18];
    put64(&mut rd, 0, 0x4002_0000);
    put64(&mut rd, 8, 0x2_0000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ENABLE_READ_DUPLICATION,
            &mut rd
        ),
        0
    );
    put64(&mut acc, 0, 0x4002_0000);
    put64(&mut acc, 8, 0x2_0000);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_SET_ACCESSED_BY, &mut acc),
        0
    );
    assert!(mock.taken().is_empty());

    // 4. Async UVM_MIGRATE to GPU A eagerly populates PTEs and releases semaphore.
    let mut mig = vec![0u8; 0x50];
    put64(&mut mig, 0, 0x4000_0000);
    put64(&mut mig, 8, 0x4_0000);
    mig[16..32].copy_from_slice(&UUID_A);
    put32(&mut mig, 32, 1); // UVM_MIGRATE_FLAG_ASYNC
    put64(&mut mig, 40, 0x2000_0000);
    put32(&mut mig, 48, 0x42);
    assert_eq!(run(&mut file, &mut mock, ioctl::UVM_MIGRATE, &mut mig), 0);
    assert_eq!(
        mock.taken(),
        vec![
            "managed_prefetch_gpu 101 40000000 40000",
            "semaphore_pool_release 20000000 0x42",
        ]
    );

    // 5. Async UVM_MIGRATE to CPU unmaps GPU PTEs and releases semaphore.
    mig[16..32].copy_from_slice(&CPU_UUID);
    put32(&mut mig, 48, 0x43);
    put32(&mut mig, 52, (-1i32) as u32);
    assert_eq!(run(&mut file, &mut mock, ioctl::UVM_MIGRATE, &mut mig), 0);
    assert_eq!(
        mock.taken(),
        vec![
            "managed_unmap_gpu 101 40000000 40000",
            "semaphore_pool_release 20000000 0x43",
        ]
    );

    // 6. UVM_SET_RANGE_GROUP + UVM_MIGRATE_RANGE_GROUP migrates member ranges.
    let mut rg = vec![0u8; 0x10];
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_CREATE_RANGE_GROUP, &mut rg),
        0
    );
    let rg_id = u64::from_le_bytes(rg[0..8].try_into().unwrap());
    let mut set_rg = vec![0u8; 0x20];
    put64(&mut set_rg, 0, 0x4000_0000);
    put64(&mut set_rg, 8, 0x2_0000);
    put64(&mut set_rg, 16, rg_id);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_RANGE_GROUP,
            &mut set_rg
        ),
        0
    );
    let mut mig_rg = vec![0u8; 0x20];
    put64(&mut mig_rg, 0, rg_id);
    mig_rg[8..24].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_MIGRATE_RANGE_GROUP,
            &mut mig_rg
        ),
        0
    );
    assert_eq!(
        mock.taken(),
        vec!["managed_prefetch_gpu 101 40000000 20000"]
    );

    // 7. vma_closed removes all split managed sub-ranges for that VMA.
    file.vma_closed(0x4000_0000);
    assert!(file
        .va_space()
        .unwrap()
        .ranges()
        .all(|r| !matches!(r.kind, RangeKind::Managed { .. })));
}

// ---------------------------------------------------------------------------------------
// The 620.73.04 interface (rm_api=620). Rules transcribed from
// open-gpu-kernel-modules 620.73.04, kernel-open/nvidia-uvm (class [S]).
// ---------------------------------------------------------------------------------------

const ENV_620: Environment = Environment::for_client_abi(ClientAbi::R620);
const CHANNEL: u32 = status::INVALID_CHANNEL.0;
const NOT_SUPPORTED: u32 = status::NOT_SUPPORTED.0;

/// An initialized 620 file with GPU A registered together with its GPU VA space, set up
/// with the parameter blocks libcuda 620.73.04 sends (stock AD102 capture: REGISTER_GPU
/// with rmCtrlFd -1, REGISTER_GPU_VASPACE with the RM client and VA space handles).
fn ready_620() -> (TestFile, Mock) {
    let (mut file, mut mock) = (TestFile::open(), Mock::default());
    assert_eq!(
        call_in(&ENV_620, &mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0,
        0
    );
    let fd = (-1i32).to_le_bytes();
    assert_eq!(
        call_in(
            &ENV_620,
            &mut file,
            &mut mock,
            ioctl::UVM_REGISTER_GPU,
            &[(0, &UUID_A), (0x18, &fd)]
        )
        .0,
        0
    );
    let handles = [
        8u32.to_le_bytes(),
        0xc1d0_0001u32.to_le_bytes(),
        0x5c00_0038u32.to_le_bytes(),
    ];
    assert_eq!(
        call_in(
            &ENV_620,
            &mut file,
            &mut mock,
            ioctl::UVM_REGISTER_GPU_VASPACE,
            &[
                (0, &UUID_A),
                (0x10, &handles[0]),
                (0x14, &handles[1]),
                (0x18, &handles[2]),
            ],
        )
        .0,
        0
    );
    mock.taken();
    (file, mock)
}

fn free_620(file: &mut TestFile, mock: &mut Mock, base: u64) -> (u32, Vec<u8>) {
    call_in(
        &ENV_620,
        file,
        mock,
        ioctl::UVM_FREE,
        &[(0, &base.to_le_bytes())],
    )
}

fn unregister_channel_620(
    file: &mut TestFile,
    mock: &mut Mock,
    client: u32,
    channel: u32,
) -> (u32, Vec<u8>) {
    call_in(
        &ENV_620,
        file,
        mock,
        ioctl::UVM_UNREGISTER_CHANNEL,
        &[(0, &client.to_le_bytes()), (4, &channel.to_le_bytes())],
    )
}

#[test]
fn routes_620_differ_from_580_only_where_the_headers_do() {
    // uvm.c:1011-1061 routes 42 commands. Against 580.178.04: UVM_FREE {base, rmStatus}
    // (uvm_ioctl.h:384-388) and UVM_UNREGISTER_CHANNEL {hClient, hChannel, rmStatus}
    // (uvm_ioctl.h:331-336) changed; the range-group and system-wide-atomics commands are
    // gone; QUERY_RESIDENCY and the DMA-BUF commands are new.
    let changed = [ioctl::UVM_FREE, ioctl::UVM_UNREGISTER_CHANNEL];
    let added = [0x51, 0x52, 0x53, 0x54, 0x55];
    let removed = [0x17, 0x18, 0x1f, 0x28, 0x29, 0x35, 0x36, 0x37];
    assert_eq!(ioctl::ROUTES_620.len(), 42);
    for route in ioctl::ROUTES_620.iter() {
        assert_eq!(
            ioctl::route_for(ClientAbi::R620, route.command),
            Some(route)
        );
        match ioctl::ROUTES
            .iter()
            .find(|old| old.command == route.command)
        {
            Some(old) if changed.contains(&route.command) => {
                assert_eq!(old.name, route.name);
                assert_ne!((old.size, old.status), (route.size, route.status));
            }
            Some(old) => assert_eq!(old, route, "{}", route.name),
            None => assert!(added.contains(&route.command), "{}", route.name),
        }
    }
    for old in ioctl::ROUTES.iter() {
        assert_eq!(
            ioctl::route_for(ClientAbi::R620, old.command).is_some(),
            !removed.contains(&old.command),
            "{}",
            old.name
        );
    }
    // The 580 extension table is not part of the 620 interface: those numbers reach
    // uvm_test_ioctl (-ENOSYS) in 620.73.04 as in every stock module.
    for ext in ioctl::EXT_ROUTES.iter() {
        assert!(ioctl::route_for(ClientAbi::R620, ext.command).is_none());
        assert_eq!(ioctl::route_of(ext.command), Some(ext));
    }
    let shape =
        |abi, command| ioctl::route_for(abi, command).map(|route| (route.size, route.status));
    assert_eq!(shape(ClientAbi::R620, ioctl::UVM_FREE), Some((0x10, 0x8)));
    assert_eq!(
        shape(ClientAbi::R620, ioctl::UVM_UNREGISTER_CHANNEL),
        Some((0xc, 0x8))
    );
    // The 580.178.04 table is unchanged.
    assert_eq!(shape(ClientAbi::R580, ioctl::UVM_FREE), Some((0x18, 0x10)));
    assert_eq!(
        shape(ClientAbi::R580, ioctl::UVM_UNREGISTER_CHANNEL),
        Some((0x1c, 0x18))
    );
    assert_eq!(
        ioctl::route_of(ioctl::UVM_FREE),
        ioctl::route_for(ClientAbi::R580, ioctl::UVM_FREE)
    );
    // UVM_INIT_FLAGS_MASK (uvm_types.h:64-69) adds DISABLE_PAGEABLE_ACCESS.
    assert_eq!(ioctl::init_flags_mask(ClientAbi::R580), 3);
    assert_eq!(ioctl::init_flags_mask(ClientAbi::R620), 7);
}

#[test]
fn initialize_620_accepts_disable_pageable_access() {
    let flags = |value: u64| value.to_le_bytes();
    // uvm_va_space_create (uvm_va_space.c:253-256): only bits of UVM_INIT_FLAGS_MASK.
    let (mut file, mut mock) = (TestFile::open(), Mock::default());
    let initialize = |file: &mut TestFile, mock: &mut Mock, env: &Environment, value: u64| {
        call_in(
            env,
            file,
            mock,
            ioctl::UVM_INITIALIZE,
            &[(0, &flags(value))],
        )
        .0
    };
    assert_eq!(initialize(&mut file, &mut mock, &ENV_620, 8), ARGUMENT);
    assert!(file.va_space().is_none());
    assert_eq!(initialize(&mut file, &mut mock, &ENV_620, 4), 0);
    // uvm_api_initialize on a VA space file: success iff the flags match.
    assert_eq!(initialize(&mut file, &mut mock, &ENV_620, 4), 0);
    assert_eq!(initialize(&mut file, &mut mock, &ENV_620, 0), ARGUMENT);
    // 580.178.04 still refuses DISABLE_PAGEABLE_ACCESS.
    let mut old = TestFile::open();
    assert_eq!(initialize(&mut old, &mut mock, &ENV, 4), ARGUMENT);
    // The kernel's file object follows the same rule.
    let mut kernel = KernelFile::<16, 8>::new();
    let mut block = [0u8; 0x10];
    put64(&mut block, 0, 7);
    assert_eq!(
        kernel.ioctl(
            &ENV_620,
            &mut mock,
            ioctl::UVM_INITIALIZE,
            &mut block,
            false,
            None
        ),
        Ok(0)
    );
    assert_eq!((ioctl::get32(&block, 8), kernel.is_va_space()), (0, true));
    let mut kernel = KernelFile::<16, 8>::new();
    put64(&mut block, 0, 4);
    assert_eq!(
        kernel.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_INITIALIZE,
            &mut block,
            false,
            None
        ),
        Ok(0)
    );
    assert_eq!(
        (ioctl::get32(&block, 8), kernel.is_va_space()),
        (ARGUMENT, false)
    );
}

#[test]
fn disable_pageable_access_620_turns_off_both_pageable_queries_but_not_the_mm() {
    // uvm_va_space_init_pageable_mem_access_enabled (620.73.04 uvm_va_space.c:189-202): an
    // mm association, no UVM_INIT_FLAGS_DISABLE_PAGEABLE_ACCESS, ATS or HMM. Both queries
    // report va_space->pageable.access_enabled (uvm.c:1003-1008, uvm_gpu.c:4228-4248).
    const MM_ENV_620: Environment = Environment {
        va_space_mm: true,
        pageable_memory: true,
        ..Environment::for_client_abi(ClientAbi::R620)
    };
    for (flags, access) in [(0u64, 1u8), (ioctl::INIT_FLAGS_DISABLE_PAGEABLE_ACCESS, 0)] {
        let (mut file, mut mock) = (TestFile::open(), Mock::default());
        let init = [(0, &flags.to_le_bytes()[..])];
        let call = |file: &mut TestFile, mock: &mut Mock, command, fill: &[(usize, &[u8])]| {
            call_in(&MM_ENV_620, file, mock, command, fill)
        };
        assert_eq!(
            call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &init).0,
            0
        );
        let (result, block) = call(
            &mut file,
            &mut mock,
            ioctl::UVM_PAGEABLE_MEM_ACCESS,
            &[(0, &[0xff])],
        );
        assert_eq!((result, block[0]), (0, access), "flags {flags}");
        let fd = (-1i32).to_le_bytes();
        let register = [(0, &UUID_A[..]), (0x18, &fd[..])];
        assert_eq!(
            call(&mut file, &mut mock, ioctl::UVM_REGISTER_GPU, &register).0,
            0
        );
        let (result, block) = call(
            &mut file,
            &mut mock,
            ioctl::UVM_PAGEABLE_MEM_ACCESS_ON_GPU,
            &[(0, &UUID_A), (16, &[0xff])],
        );
        assert_eq!((result, block[16]), (0, access), "flags {flags}");
        // The flag disables pageable access, not the mm association (uvm_va_space_mm_enabled).
        let mut mm_file = TestFile::open();
        let mut block = [0u8; 8];
        assert_eq!(
            mm_file.ioctl(
                &MM_ENV_620,
                &mut mock,
                ioctl::UVM_MM_INITIALIZE,
                &mut block,
                MmTarget::Other(&mut file)
            ),
            Ok(0)
        );
        assert_eq!(ioctl::get32(&block, 4), 0, "flags {flags}");
        assert!(matches!(mm_file, File::Mm));
    }
    // Without ATS or HMM nothing is pageable, with or without the flag.
    let (mut file, mut mock) = (TestFile::open(), Mock::default());
    assert_eq!(
        call_in(&ENV_620, &mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0,
        0
    );
    let (result, block) = call_in(
        &ENV_620,
        &mut file,
        &mut mock,
        ioctl::UVM_PAGEABLE_MEM_ACCESS,
        &[(0, &[0xff])],
    );
    assert_eq!((result, block[0]), (0, 0));
}

#[test]
fn free_620_frees_the_range_that_starts_at_base() {
    // uvm_api_free -> uvm_free (uvm_va_range.c:812-888): no length, no alignment check;
    // the range found at base must start there.
    let (mut file, mut mock) = ready_620();
    let create = |file: &mut TestFile, mock: &mut Mock, base: u64, length: u64| {
        call_in(
            &ENV_620,
            file,
            mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            &[(0, &base.to_le_bytes()), (8, &length.to_le_bytes())],
        )
        .0
    };
    assert_eq!(create(&mut file, &mut mock, 0x20_0000, 0x40_0000), 0);
    let entry = attributes(&UUID_A, [1, 0, 0, 0, 0]);
    assert_eq!(
        map_in(
            &ENV_620,
            &mut file,
            &mut mock,
            0x20_0000,
            0x20_0000,
            core::slice::from_ref(&entry),
            1
        ),
        0
    );
    assert_eq!(
        map_in(
            &ENV_620,
            &mut file,
            &mut mock,
            0x40_0000,
            0x20_0000,
            &[entry],
            1
        ),
        0
    );
    mock.taken();
    // Inside the range but not its start, below every range, and 0.
    for base in [0x20_1000, 0x40_0000, 0x1000, 0, 0x5f_ffff] {
        let (result, block) = free_620(&mut file, &mut mock, base);
        assert_eq!(result, ADDRESS, "{base:#x}");
        // The 0x10-byte block: base untouched, status at 8, nothing written after it.
        assert_eq!(block.len(), 0x10);
        assert_eq!(ioctl::get64(&block, 0), base);
        assert_eq!(ioctl::get32(&block, 0xc), 0);
    }
    assert!(mock.taken().is_empty());
    // The whole 4 MiB range and both of its mappings go, whatever length 580 would want.
    assert_eq!(free_620(&mut file, &mut mock, 0x20_0000).0, 0);
    assert_eq!(
        mock.taken(),
        [
            "unmap_external 101 200000 200000",
            "unmap_external 101 400000 200000"
        ]
    );
    assert_eq!(file.va_space().unwrap().ranges().count(), 0);
    assert_eq!(free_620(&mut file, &mut mock, 0x20_0000).0, ADDRESS);
    // A 580-sized block is not a 620 UVM_FREE: the adapter copies route.size bytes.
    let mut block = [0u8; 0x18];
    assert!(file
        .ioctl(
            &ENV_620,
            &mut mock,
            ioctl::UVM_FREE,
            &mut block,
            MmTarget::NotUvm
        )
        .is_err());
}

#[test]
fn free_620_keeps_the_rules_of_each_range_type() {
    let (mut file, mut mock) = ready_620();
    // Semaphore pool: uvm_free_semaphore_pool refuses while the CPU mapping exists
    // (uvm_va_range.c:758-765).
    let route = ioctl::route_for(ClientAbi::R620, ioctl::UVM_ALLOC_SEMAPHORE_POOL).unwrap();
    let mut block = vec![0u8; route.size];
    put64(&mut block, 0, 0x2_0680_0000);
    put64(&mut block, 8, 0x20_0000);
    block[0x10..0x10 + 0x24].copy_from_slice(&attributes(&UUID_A, [1, 1, 0, 0, 0]));
    put64(&mut block, 0x2410, 1);
    assert_eq!(
        file.ioctl(
            &ENV_620,
            &mut mock,
            route.command,
            &mut block,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(ioctl::get32(&block, route.status), 0);
    let vma = Vma {
        start: 0x2_0680_0000,
        end: 0x2_06a0_0000,
        offset: 0x2_0680_0000,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(file.mmap(&ENV_620, &mut mock, &vma), Ok(0));
    assert_eq!(free_620(&mut file, &mut mock, 0x2_0680_0000).0, ARGUMENT);
    file.vma_closed(0x2_0680_0000);
    mock.taken();
    assert_eq!(free_620(&mut file, &mut mock, 0x2_0680_0000).0, 0);
    assert_eq!(mock.taken(), ["pool_free 206800000"]);
    // SKED reflected range (UVM_MAP_DYNAMIC_PARALLELISM_REGION, layout unchanged).
    let (result, _) = call_in(
        &ENV_620,
        &mut file,
        &mut mock,
        ioctl::UVM_MAP_DYNAMIC_PARALLELISM_REGION,
        &[
            (0, &0x100_04c0_0000u64.to_le_bytes()),
            (8, &0x1000u64.to_le_bytes()),
            (0x10, &UUID_A),
        ],
    );
    assert_eq!(result, 0);
    mock.taken();
    assert_eq!(free_620(&mut file, &mut mock, 0x100_04c0_0000).0, 0);
    assert_eq!(mock.taken(), ["unmap_sked 101 10004c00000 1000"]);
    // Managed (mmap) ranges are not freed by UVM_FREE (default case: INVALID_ADDRESS).
    let managed = Vma {
        start: 0x4000_0000,
        end: 0x4020_0000,
        offset: 0x4000_0000,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(file.mmap(&ENV_620, &mut mock, &managed), Ok(0));
    assert_eq!(free_620(&mut file, &mut mock, 0x4000_0000).0, ADDRESS);
}

#[test]
fn unregister_channel_620_names_the_channel_at_0_and_4() {
    // uvm_api_unregister_channel (uvm_user_channel.c:948-958): {hClient, hChannel} only,
    // looked up in every GPU VA space; REGISTER_CHANNEL keeps the 580 layout
    // (uvm_ioctl.h:313-324). libcuda registers copy-engine channels with base = length = 0.
    let (mut file, mut mock) = ready_620();
    for channel in [0x5c00_0019u32, 0x5c00_003d] {
        let (result, _) = call_in(
            &ENV_620,
            &mut file,
            &mut mock,
            ioctl::UVM_REGISTER_CHANNEL,
            &[
                (0, &UUID_A),
                (0x10, &8u32.to_le_bytes()),
                (0x14, &0xc1d0_0001u32.to_le_bytes()),
                (0x18, &channel.to_le_bytes()),
            ],
        );
        assert_eq!(result, 0);
    }
    mock.taken();
    for (client, channel) in [(0xc1d0_0001, 0x5c00_0018), (0xc1d0_0002, 0x5c00_0019)] {
        let (result, block) = unregister_channel_620(&mut file, &mut mock, client, channel);
        assert_eq!(result, CHANNEL);
        assert_eq!(block.len(), 0xc);
        assert_eq!(
            (ioctl::get32(&block, 0), ioctl::get32(&block, 4)),
            (client, channel)
        );
    }
    assert!(mock.taken().is_empty());
    // Stop before detach (uvm_unregister_channel: uvm_user_channel_stop, then detach).
    assert_eq!(
        unregister_channel_620(&mut file, &mut mock, 0xc1d0_0001, 0x5c00_0019).0,
        0
    );
    assert_eq!(
        mock.taken(),
        ["stop_channel 5c009019", "release_channel 5c009019"]
    );
    assert_eq!(file.va_space().unwrap().registered_channels(), 1);
    assert_eq!(
        unregister_channel_620(&mut file, &mut mock, 0xc1d0_0001, 0x5c00_0019).0,
        CHANNEL
    );
    assert_eq!(
        unregister_channel_620(&mut file, &mut mock, 0xc1d0_0001, 0x5c00_003d).0,
        0
    );
    assert_eq!(file.va_space().unwrap().registered_channels(), 0);
}

#[test]
fn map_external_620_has_no_plc_check() {
    // 580.178.04 uvm_map_external_allocation_on_gpu refuses UvmGpuCompressionTypeEnabledNoPlc
    // (1, nv_uvm_user_types.h:141) on a GPU without PLC; 620.73.04 has no such check
    // (uvm_map_external.c:854-875) and RM decides.
    let entry = attributes(&UUID_A, [0, 0, 0, 0, 1]);
    let (mut file, mut mock) = ready();
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x20_0000,
            0x20_0000
        ),
        0
    );
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            0x20_0000,
            0x20_0000,
            core::slice::from_ref(&entry),
            1
        ),
        DEVICE
    );
    let (mut file, mut mock) = ready_620();
    assert_eq!(
        call_in(
            &ENV_620,
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            &[
                (0, &0x20_0000u64.to_le_bytes()),
                (8, &0x20_0000u64.to_le_bytes())
            ],
        )
        .0,
        0
    );
    mock.taken();
    assert_eq!(
        map_in(
            &ENV_620,
            &mut file,
            &mut mock,
            0x20_0000,
            0x20_0000,
            &[entry],
            1
        ),
        0
    );
    assert_eq!(
        mock.taken(),
        ["map_external 101 5c000052 200000 200000 0 0"]
    );
}

#[test]
fn dma_buf_and_removed_commands_620() {
    let (mut file, mut mock) = ready_620();
    // A module without a DMA-BUF importer (UVM_PROVIDES_DMA_BUF_IMPORTER() == 0):
    // uvm_va_range_dmabuf.c:718-748.
    let (result, block) = call_in(
        &ENV_620,
        &mut file,
        &mut mock,
        ioctl::UVM_IS_DMA_BUF_IMPORT_SUPPORTED,
        &[(0, &[1])],
    );
    assert_eq!((result, block[0]), (0, 0));
    for command in [
        ioctl::UVM_IMPORT_DMA_BUF,
        ioctl::UVM_MAP_DMA_BUF,
        ioctl::UVM_UNMAP_DMA_BUF,
    ] {
        assert_eq!(
            call_in(&ENV_620, &mut file, &mut mock, command, &[]).0,
            NOT_SUPPORTED
        );
    }
    // The init check applies to the new routes too (UVM_ROUTE_CMD_STACK_INIT_CHECK).
    let mut fresh = TestFile::open();
    assert_eq!(
        call_in(
            &ENV_620,
            &mut fresh,
            &mut mock,
            ioctl::UVM_IS_DMA_BUF_IMPORT_SUPPORTED,
            &[]
        )
        .0,
        status::ILLEGAL_ACTION.0
    );
    // Numbers 620.73.04 does not route reach uvm_test_ioctl: -ENOSYS (uvm_test.c:257-264).
    let mut none = [0u8; 0];
    for command in [
        0x17, 0x18, 0x1f, 0x28, 0x29, 0x35, 0x36, 0x37, 0x01, 0x14, 0x23, 0x7ff,
    ] {
        assert_eq!(
            file.ioctl(&ENV_620, &mut mock, command, &mut none, MmTarget::NotUvm),
            Ok(-38),
            "{command:#x}"
        );
    }
    // And the 620-only numbers are unknown to the 580 interface.
    for command in 0x51..=0x55 {
        assert_eq!(
            file.ioctl(&ENV, &mut mock, command, &mut none, MmTarget::NotUvm),
            Ok(-38),
            "{command:#x}"
        );
    }
}

/// One UVM_QUERY_RESIDENCY request (620.73.04 `uvm_ioctl.h:939-956`: base 0, length 8,
/// samplingStride 0x10, isManagedMemory 0x18, numSamples 0x20, pageAddresses 0x28,
/// pageStatus 0x30, residency 0x38, resident_nid 0x48, rmStatus 0x4c; offsets compiled from
/// those headers). The outputs start as 0xee bytes, so what the handler leaves alone shows.
/// Returns rmStatus, residency and resident_nid.
fn query_residency(
    file: &mut TestFile,
    mock: &mut Mock,
    (base, length, stride): (u64, u64, u64),
    is_managed: u8,
    samples: u64,
) -> (u32, [u8; 16], i32) {
    let (result, block) = call_in(
        &ENV_620,
        file,
        mock,
        ioctl::UVM_QUERY_RESIDENCY,
        &[
            (0, &base.to_le_bytes()),
            (8, &length.to_le_bytes()),
            (0x10, &stride.to_le_bytes()),
            (0x18, &[is_managed]),
            (0x20, &samples.to_le_bytes()),
            (0x28, &0x7f00_0000_0000u64.to_le_bytes()),
            (0x30, &0x7f00_0010_0000u64.to_le_bytes()),
            (0x38, &[0xee; 16]),
            (0x48, &[0xee; 4]),
        ],
    );
    let residency = block[0x38..0x48].try_into().unwrap();
    (result, residency, ioctl::get32(&block, 0x48) as i32)
}

const UNTOUCHED: ([u8; 16], i32) = ([0xee; 16], 0xeeee_eeee_u32 as i32);
const NONE_RESIDENT: ([u8; 16], i32) = ([0; 16], -1);

/// `ready_620` with a managed range [1 MiB, 3 MiB) (mmap) and an external range right
/// after it, [3 MiB, 5 MiB).
fn ready_620_with_ranges() -> (TestFile, Mock) {
    let (mut file, mut mock) = ready_620();
    let vma = Vma {
        start: 0x10_0000,
        end: 0x30_0000,
        offset: 0x10_0000,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(file.mmap(&ENV_620, &mut mock, &vma), Ok(0));
    let external = [
        (0, &0x30_0000u64.to_le_bytes()[..]),
        (8, &0x20_0000u64.to_le_bytes()[..]),
    ];
    assert_eq!(
        call_in(
            &ENV_620,
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            &external
        )
        .0,
        0
    );
    mock.taken();
    (file, mock)
}

#[test]
fn query_residency_620_checks_its_parameters_in_the_module_order() {
    // The init check (UVM_ROUTE_CMD_STACK_INIT_CHECK, uvm.c:1060).
    let mut mock = Mock::default();
    let mut fresh = TestFile::open();
    let (result, residency, node) =
        query_residency(&mut fresh, &mut mock, (0x10_0000, 0x1000, 0x1000), 0, 1);
    assert_eq!(
        (result, (residency, node)),
        (status::ILLEGAL_ACTION.0, UNTOUCHED)
    );
    let (mut file, mut mock) = ready_620_with_ranges();
    let mut check = |range: (u64, u64, u64), samples: u64, expected: u32| {
        let (result, residency, node) = query_residency(&mut file, &mut mock, range, 1, samples);
        assert_eq!(
            (result, (residency, node)),
            (expected, UNTOUCHED),
            "{range:x?}"
        );
    };
    // uvm_api_range_invalid (uvm_va_range.c:1163-1165): page-aligned, non-empty, no wrap.
    check((0, 0x1000, 0x1000), 1, ADDRESS);
    check((0x10_0800, 0x1000, 0x1000), 1, ADDRESS);
    check((0x10_0000, 0x800, 0x1000), 1, ADDRESS);
    check((0x10_0000, 0, 0x1000), 1, ADDRESS);
    check((0xffff_ffff_ffff_f000, 0x2000, 0x1000), 1, ADDRESS);
    // Then the stride (zero, not page-aligned) and numSamples (uvm_va_range.c:1167-1174): the
    // 0x50-byte request with samplingStride 0 is answered through rmStatus, not -EOPNOTSUPP.
    check((0x10_0000, 0x1000, 0), 1, ARGUMENT);
    check((0x10_0000, 0x1000, 0x800), 1, ARGUMENT);
    check((0x10_0000, 0x1000, 0x1000), 0, ARGUMENT);
    // An address error comes before a stride error.
    check((0, 0x1000, 0), 0, ADDRESS);
    // Nothing was copied for any of them.
    assert!(mock.taken().is_empty());
    // The copies come next (uvm_va_range.c:1176-1212): a failed allocation, a fault. Both
    // come before the homogeneity check: [1 MiB, 5 MiB) mixes managed and external memory.
    mock.samples_status = Some(status::NO_MEMORY);
    let (result, ..) = query_residency(&mut file, &mut mock, (0x10_0000, 0x40_0000, 0x1000), 1, 4);
    assert_eq!(result, status::NO_MEMORY.0);
    assert_eq!(
        mock.taken(),
        ["residency_samples 7f0000000000 7f0000100000 4"]
    );
    mock.samples_status = None;
    let (result, residency, node) =
        query_residency(&mut file, &mut mock, (0x10_0000, 0x40_0000, 0x1000), 1, 4);
    assert_eq!((result, (residency, node)), (ARGUMENT, UNTOUCHED));
    mock.samples = vec![(0, -14); 4];
    let (result, residency, node) =
        query_residency(&mut file, &mut mock, (0x10_0000, 0x40_0000, 0x1000), 1, 4);
    assert_eq!((result, (residency, node)), (ADDRESS, UNTOUCHED));
}

#[test]
fn query_residency_620_needs_one_kind_of_memory_over_the_whole_range() {
    // query_residency_validate_range_homogeneity (uvm_va_range.c:1106-1145).
    let (mut file, mut mock) = ready_620_with_ranges();
    mock.samples = vec![(0x100_0000, -14)];
    let mut check = |base: u64, length: u64, is_managed: u8, expected: u32| {
        let (result, ..) =
            query_residency(&mut file, &mut mock, (base, length, 0x1000), is_managed, 1);
        assert_eq!(result, expected, "{base:x} {length:x} {is_managed}");
    };
    // Managed memory: the managed range, or part of it.
    check(0x10_0000, 0x20_0000, 1, 0);
    check(0x18_0000, 0x8000, 1, 0);
    check(0x10_0000, 0x20_0000, 0, ADDRESS);
    // Non-managed memory: the external range, or no range at all.
    check(0x30_0000, 0x20_0000, 0, 0);
    check(0x100_0000, 0x10_0000, 0, 0);
    check(0x30_0000, 0x20_0000, 1, ADDRESS);
    check(0x100_0000, 0x10_0000, 1, ADDRESS);
    // Both kinds, a range starting after base, a range ending before the end.
    check(0x10_0000, 0x40_0000, 1, ADDRESS);
    check(0x10_0000, 0x40_0000, 0, ADDRESS);
    check(0x8_0000, 0x10_0000, 1, ADDRESS);
    check(0x20_0000, 0x40_0000, 0, ADDRESS);
    check(0x40_0000, 0x20_0000, 0, ADDRESS);
    // isManagedMemory is an NvBool compared as passed: 2 matches no range, and the empty
    // case takes it as true.
    check(0x10_0000, 0x20_0000, 2, ADDRESS);
    check(0x100_0000, 0x10_0000, 2, ADDRESS);
}

#[test]
fn query_residency_620_reports_the_cpu_and_its_busiest_node() {
    let (mut file, mut mock) = ready_620_with_ranges();
    let cpu = |node: i32| (CPU_UUID, node);
    let mut run = |mock: &mut Mock, range: (u64, u64, u64), is_managed: u8, samples: u64| {
        let (result, residency, node) =
            query_residency(&mut file, mock, range, is_managed, samples);
        assert_eq!(result, 0, "{range:x?}");
        (residency, node)
    };
    // Managed memory (query_residency_managed): every stride-th page of the range; the
    // copied samples are not read. Nothing populated: the zero UUID and NUMA_NO_NODE.
    mock.samples = vec![(0x10_0000, 0)];
    let managed = (0x10_0000, 0x20_0000, 0x1000);
    assert_eq!(run(&mut mock, managed, 1, 1), NONE_RESIDENT);
    // The first page on node 1, the rest on node 0.
    mock.numa_nodes = Some(2);
    mock.managed_pages = vec![(0x10_0000, 0x10_0fff, 1), (0x10_1000, 0x2f_ffff, 0)];
    assert_eq!(run(&mut mock, managed, 1, 1), cpu(0));
    // Ties go to the lowest node; a stride samples fewer pages.
    assert_eq!(run(&mut mock, (0x10_0000, 0x2000, 0x1000), 1, 1), cpu(0));
    mock.managed_pages = vec![(0x10_0000, 0x1f_ffff, 1), (0x20_0000, 0x2f_ffff, 0)];
    assert_eq!(run(&mut mock, (0x10_0000, 0x18_0000, 0x1000), 1, 1), cpu(1));
    assert_eq!(
        run(&mut mock, (0x10_0000, 0x20_0000, 0x10_0000), 1, 1),
        cpu(0)
    );
    assert_eq!(
        run(&mut mock, (0x10_0000, 0x20_0000, 0x20_0000), 1, 1),
        cpu(1)
    );
    // NvU32 sampling_stride (uvm_va_range.c:1063): 4 GiB + 4 KiB samples every page; 4 GiB
    // would sample base forever in the module and samples it once here.
    mock.managed_pages = vec![(0x10_0000, 0x10_0fff, 1), (0x10_1000, 0x2f_ffff, 0)];
    assert_eq!(
        run(&mut mock, (0x10_0000, 0x20_0000, 0x1_0000_1000), 1, 1),
        cpu(0)
    );
    assert_eq!(
        run(&mut mock, (0x10_0000, 0x20_0000, 0x1_0000_0000), 1, 1),
        cpu(1)
    );
    // A page on a node at or past nr_node_ids counts for the CPU, but for no node.
    mock.numa_nodes = Some(1);
    mock.managed_pages = vec![(0x10_0000, 0x2f_ffff, 3)];
    assert_eq!(run(&mut mock, managed, 1, 1), cpu(-1));
    mock.numa_nodes = Some(2);

    // Non-managed memory: the move_pages() results (STEP 1, uvm_va_range.c:1250-1272).
    // No range at [16 MiB, 17 MiB); the failed pages here point into the managed range.
    let plain = (0x100_0000, 0x10_0000, 0x1000);
    mock.managed_pages = vec![(0x10_0000, 0x2f_ffff, 0)];
    mock.samples = vec![
        (0x100_0000, 1),
        (0x100_1000, 1),
        (0x100_2000, 0),
        (0x10_0000, -14),
    ];
    // Three of four on the CPU (more than half): the failed page is not looked up.
    assert_eq!(run(&mut mock, plain, 0, 4), cpu(1));
    // One of four: the three failed pages are looked up (STEP 2), two in the managed range
    // (node 0), one in no range (no HMM here).
    mock.samples = vec![
        (0x100_0000, 1),
        (0x10_0000, -14),
        (0x10_1000, -2),
        (0x200_0000, -14),
    ];
    assert_eq!(run(&mut mock, plain, 0, 4), cpu(0));
    // A failed page of the external range is skipped.
    mock.samples = vec![(0x30_0000, -14), (0x31_0000, -14)];
    assert_eq!(run(&mut mock, plain, 0, 2), NONE_RESIDENT);
    // Exactly half on the CPU still looks the others up.
    mock.samples = vec![
        (0x100_0000, 1),
        (0x10_0000, -14),
        (0x10_1000, -14),
        (0x100_3000, 1),
    ];
    assert_eq!(run(&mut mock, plain, 0, 4), cpu(0));
    // A node past nr_node_ids counts for the CPU only.
    mock.samples = vec![(0x100_0000, 7)];
    assert_eq!(run(&mut mock, plain, 0, 1), cpu(-1));
    // NvU32 total_samples (uvm_va_range.c:1241): 2^32 + 1 samples are one.
    mock.samples_status = Some(status::OK);
    mock.samples = vec![(0x100_0000, 1)];
    assert_eq!(run(&mut mock, plain, 0, 0x1_0000_0001), cpu(1));
    assert_eq!(run(&mut mock, plain, 0, 0x1_0000_0000), NONE_RESIDENT);
}

#[test]
fn query_residency_620_answers_alike_on_the_kernel_file() {
    let (mut file, mut mock) = ready_620_with_ranges();
    let mut kernel = KernelFile::<64, 40>::new();
    let mut kernel_mock = Mock::default();
    let mut block = [0u8; 0x10];
    assert_eq!(
        kernel.ioctl(
            &ENV_620,
            &mut kernel_mock,
            ioctl::UVM_INITIALIZE,
            &mut block,
            false,
            None
        ),
        Ok(0)
    );
    let vma = Vma {
        start: 0x10_0000,
        end: 0x30_0000,
        offset: 0x10_0000,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(kernel.mmap(&ENV_620, &mut kernel_mock, &vma), Ok(0));
    for mock in [&mut mock, &mut kernel_mock] {
        mock.numa_nodes = Some(2);
        mock.samples = vec![(0, -14)];
        mock.managed_pages = vec![(0x10_0000, 0x18_ffff, 1), (0x19_0000, 0x2f_ffff, 0)];
    }
    let (result, residency, node) =
        query_residency(&mut file, &mut mock, (0x10_0000, 0x10_0000, 0x1000), 1, 1);
    let mut block = [0u8; 0x50];
    put64(&mut block, 0, 0x10_0000);
    put64(&mut block, 8, 0x10_0000);
    put64(&mut block, 0x10, 0x1000);
    block[0x18] = 1;
    put64(&mut block, 0x20, 1);
    assert_eq!(
        kernel.ioctl(
            &ENV_620,
            &mut kernel_mock,
            ioctl::UVM_QUERY_RESIDENCY,
            &mut block,
            false,
            None
        ),
        Ok(0)
    );
    assert_eq!((result, residency, node), (0, CPU_UUID, 1));
    assert_eq!(
        (
            ioctl::get32(&block, 0x4c),
            &block[0x38..0x48],
            ioctl::get32(&block, 0x48) as i32
        ),
        (0, &CPU_UUID[..], 1)
    );
}

/// The UVM part of libcuda 620.73.04's `cuda-probe` run on the stock driver (RTX 4090,
/// nvdriver-work/captures/stock-ad102, seq 12-585: one context, 8 graphics + 8 copy
/// channels, a few external allocations, the semaphore pool and the SKED range, then the
/// teardown), with synthetic handles and addresses kept. Runs through both file objects
/// (`File` and the kernel's `KernelFile`); every reply must be identical between them and
/// every status what the stock module returned (NV_OK), except UVM_MM_INITIALIZE, which
/// this module answers NV_WARN_NOTHING_TO_DO (no MMU notifiers, a documented reply).
#[test]
fn libcuda_620_sequence_runs_on_both_file_objects() {
    let mut va_file = TestFile::open();
    let mut mm_file = TestFile::open();
    let mut kernel = KernelFile::<64, 40>::new();
    let mut kernel_mm = KernelFile::<64, 40>::new();
    let (mut mock, mut kernel_mock) = (Mock::default(), Mock::default());
    let mut step = |command: u32, fill: &[(usize, &[u8])], expected: u32| {
        let route = ioctl::route_for(ClientAbi::R620, command).unwrap();
        let mut block = vec![0u8; route.size];
        for (offset, bytes) in fill {
            block[*offset..*offset + bytes.len()].copy_from_slice(bytes);
        }
        let mut kernel_block = block.clone();
        let (returned, kernel_returned) = if command == ioctl::UVM_MM_INITIALIZE {
            (
                mm_file.ioctl(
                    &ENV_620,
                    &mut mock,
                    command,
                    &mut block,
                    MmTarget::Other(&mut va_file),
                ),
                kernel_mm.ioctl(
                    &ENV_620,
                    &mut kernel_mock,
                    command,
                    &mut kernel_block,
                    false,
                    Some(&mut kernel),
                ),
            )
        } else {
            (
                va_file.ioctl(&ENV_620, &mut mock, command, &mut block, MmTarget::NotUvm),
                kernel.ioctl(
                    &ENV_620,
                    &mut kernel_mock,
                    command,
                    &mut kernel_block,
                    false,
                    None,
                ),
            )
        };
        assert_eq!(
            (returned, kernel_returned),
            (Ok(0), Ok(0)),
            "{}",
            route.name
        );
        assert_eq!(block, kernel_block, "{}", route.name);
        assert_eq!(
            ioctl::get32(&block, route.status),
            expected,
            "{}",
            route.name
        );
        block
    };
    let u32le = |value: u32| value.to_le_bytes();
    let u64le = |value: u64| value.to_le_bytes();
    step(ioctl::UVM_INITIALIZE, &[], 0);
    step(
        ioctl::UVM_MM_INITIALIZE,
        &[(0, &u32le(10))],
        status::WARN_NOTHING_TO_DO.0,
    );
    step(ioctl::UVM_PAGEABLE_MEM_ACCESS, &[], 0);
    let registered = step(
        ioctl::UVM_REGISTER_GPU,
        &[(0, &UUID_A), (0x18, &(-1i32).to_le_bytes())],
        0,
    );
    // gpu_uuid copied back, no NUMA (numaEnabled 0, numaNodeId -1).
    assert_eq!(
        (
            &registered[..16],
            registered[0x10],
            ioctl::get32(&registered, 0x14)
        ),
        (&UUID_A[..], 0, u32::MAX)
    );
    step(ioctl::UVM_PAGEABLE_MEM_ACCESS_ON_GPU, &[(0, &UUID_A)], 0);
    let va_space = [
        (0, &UUID_A[..]),
        (0x10, &u32le(8)[..]),
        (0x14, &u32le(0xc1d0_0030)[..]),
        (0x18, &u32le(0x5c00_0007)[..]),
    ];
    step(ioctl::UVM_REGISTER_GPU_VASPACE, &va_space, 0);
    // External allocations: CREATE_EXTERNAL_RANGE + MAP_EXTERNAL_ALLOCATION pairs.
    let externals = [
        (0x2_0000_0000u64, 0x40_0000u64),
        (0x2_0040_0000, 0x20_0000),
        (0x2_0060_0000, 0x20_0000),
        (0x7f09_0000_0000, 0x400_0000),
        (0x100_0000_0000, 0x200_0000),
    ];
    for (base, length) in externals {
        step(
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            &[(0, &u64le(base)), (8, &u64le(length))],
            0,
        );
        step(
            ioctl::UVM_MAP_EXTERNAL_ALLOCATION,
            &[
                (0, &u64le(base)),
                (8, &u64le(length)),
                (0x18, &attributes(&UUID_A, [1, 0, 0, 0, 0])),
                (0x2418, &u64le(1)),
                (0x2420, &u32le(8)),
                (0x2424, &u32le(0xc1d0_0030)),
                (0x2428, &u32le(0x5c00_0010)),
            ],
            0,
        );
    }
    // 8 graphics channels in libcuda's window, then 8 copy channels with base = length = 0.
    let graphics: Vec<u32> = (0..8).map(|n| 0x5c00_0019 + 4 * n).collect();
    let copies: Vec<u32> = (0..8).map(|n| 0x5c00_003d + 3 * n).collect();
    for (channel, window) in graphics
        .iter()
        .map(|channel| (*channel, (0x2_0380_0000u64, 0x2a1_a000u64)))
        .chain(copies.iter().map(|channel| (*channel, (0, 0))))
    {
        step(
            ioctl::UVM_REGISTER_CHANNEL,
            &[
                (0, &UUID_A),
                (0x10, &u32le(8)),
                (0x14, &u32le(0xc1d0_0030)),
                (0x18, &u32le(channel)),
                (0x20, &u64le(window.0)),
                (0x28, &u64le(window.1)),
            ],
            0,
        );
    }
    step(
        ioctl::UVM_ALLOC_SEMAPHORE_POOL,
        &[
            (0, &u64le(0x2_0680_0000)),
            (8, &u64le(0x20_0000)),
            (0x10, &attributes(&UUID_A, [1, 1, 0, 0, 0])),
            (0x2410, &u64le(1)),
        ],
        0,
    );
    step(
        ioctl::UVM_VALIDATE_VA_RANGE,
        &[(0, &u64le(0x2_0680_0000)), (8, &u64le(0x20_0000))],
        0,
    );
    step(
        ioctl::UVM_MAP_DYNAMIC_PARALLELISM_REGION,
        &[
            (0, &u64le(0x100_04c0_0000)),
            (8, &u64le(0x1000)),
            (0x10, &UUID_A),
        ],
        0,
    );
    // Teardown in libcuda's order: frees by base, channels by {hClient, hChannel}.
    for base in [0x7f09_0000_0000u64, 0x100_0000_0000, 0x100_04c0_0000] {
        let freed = step(ioctl::UVM_FREE, &[(0, &u64le(base))], 0);
        assert_eq!(ioctl::get64(&freed, 0), base);
    }
    for channel in graphics.iter().chain(copies.iter()) {
        step(
            ioctl::UVM_UNREGISTER_CHANNEL,
            &[(0, &u32le(0xc1d0_0030)), (4, &u32le(*channel))],
            0,
        );
    }
    for base in [
        0x2_0060_0000u64,
        0x2_0040_0000,
        0x2_0000_0000,
        0x2_0680_0000,
    ] {
        step(ioctl::UVM_FREE, &[(0, &u64le(base))], 0);
    }
    step(ioctl::UVM_UNREGISTER_GPU_VASPACE, &[(0, &UUID_A)], 0);
    // A second context reuses the same GPU VA space handle.
    step(ioctl::UVM_REGISTER_GPU_VASPACE, &va_space, 0);
    step(ioctl::UVM_UNREGISTER_GPU_VASPACE, &[(0, &UUID_A)], 0);
    let space = va_file.va_space().unwrap();
    assert_eq!(
        (space.ranges().count(), space.registered_channels()),
        (0, 0)
    );
    let kernel_space = kernel.va_space().unwrap();
    assert_eq!(
        (
            kernel_space.ranges().count(),
            kernel_space.registered_channels()
        ),
        (0, 0)
    );
    assert_eq!(mock.taken(), kernel_mock.taken());
}

#[test]
#[ignore = "needs NV_RS_UVM_IOCTL_LAYOUT_620 (target/uvm/ioctl-layout-620.txt from \
            tools/check_uvm_ioctl_layout.py --abi 620)"]
fn ioctl_layout_620_matches_the_public_headers() {
    let text =
        std::fs::read_to_string(std::env::var("NV_RS_UVM_IOCTL_LAYOUT_620").unwrap()).unwrap();
    let hex = |text: &str| usize::from_str_radix(text, 16).unwrap();
    // Offsets the 620 handlers read and write (every libcuda command).
    let used: &[(&str, &str, usize, usize)] = &[
        ("UVM_INITIALIZE", "flags", 0, 8),
        ("UVM_MM_INITIALIZE", "uvmFd", 0, 4),
        ("UVM_PAGEABLE_MEM_ACCESS", "pageableMemAccess", 0, 1),
        ("UVM_REGISTER_GPU", "gpu_uuid", 0, 16),
        ("UVM_REGISTER_GPU", "numaEnabled", 0x10, 1),
        ("UVM_REGISTER_GPU", "numaNodeId", 0x14, 4),
        ("UVM_REGISTER_GPU", "rmCtrlFd", 0x18, 4),
        ("UVM_REGISTER_GPU", "hClient", 0x1c, 4),
        ("UVM_REGISTER_GPU", "hSmcPartRef", 0x20, 4),
        ("UVM_UNREGISTER_GPU", "gpu_uuid", 0, 16),
        ("UVM_REGISTER_GPU_VASPACE", "gpuUuid", 0, 16),
        ("UVM_REGISTER_GPU_VASPACE", "rmCtrlFd", 0x10, 4),
        ("UVM_REGISTER_GPU_VASPACE", "hClient", 0x14, 4),
        ("UVM_REGISTER_GPU_VASPACE", "hVaSpace", 0x18, 4),
        ("UVM_UNREGISTER_GPU_VASPACE", "gpuUuid", 0, 16),
        ("UVM_REGISTER_CHANNEL", "gpuUuid", 0, 16),
        ("UVM_REGISTER_CHANNEL", "rmCtrlFd", 0x10, 4),
        ("UVM_REGISTER_CHANNEL", "hClient", 0x14, 4),
        ("UVM_REGISTER_CHANNEL", "hChannel", 0x18, 4),
        ("UVM_REGISTER_CHANNEL", "base", 0x20, 8),
        ("UVM_REGISTER_CHANNEL", "length", 0x28, 8),
        ("UVM_UNREGISTER_CHANNEL", "hClient", 0, 4),
        ("UVM_UNREGISTER_CHANNEL", "hChannel", 4, 4),
        ("UVM_CREATE_EXTERNAL_RANGE", "base", 0, 8),
        ("UVM_CREATE_EXTERNAL_RANGE", "length", 8, 8),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "base", 0, 8),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "length", 8, 8),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "offset", 0x10, 8),
        (
            "UVM_MAP_EXTERNAL_ALLOCATION",
            "perGpuAttributes",
            0x18,
            0x2400,
        ),
        (
            "UVM_MAP_EXTERNAL_ALLOCATION",
            "gpuAttributesCount",
            0x2418,
            8,
        ),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "rmCtrlFd", 0x2420, 4),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "hClient", 0x2424, 4),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "hMemory", 0x2428, 4),
        ("UVM_FREE", "base", 0, 8),
        ("UVM_MAP_DYNAMIC_PARALLELISM_REGION", "base", 0, 8),
        ("UVM_MAP_DYNAMIC_PARALLELISM_REGION", "length", 8, 8),
        ("UVM_MAP_DYNAMIC_PARALLELISM_REGION", "gpuUuid", 0x10, 16),
        ("UVM_ALLOC_SEMAPHORE_POOL", "base", 0, 8),
        ("UVM_ALLOC_SEMAPHORE_POOL", "length", 8, 8),
        ("UVM_ALLOC_SEMAPHORE_POOL", "perGpuAttributes", 0x10, 0x2400),
        ("UVM_ALLOC_SEMAPHORE_POOL", "gpuAttributesCount", 0x2410, 8),
        ("UVM_VALIDATE_VA_RANGE", "base", 0, 8),
        ("UVM_VALIDATE_VA_RANGE", "length", 8, 8),
    ];
    let (mut routes, mut fields, mut attribute_fields) = (0, 0, 0);
    for line in text.lines().filter(|line| !line.starts_with('#')) {
        let field: Vec<&str> = line.split(' ').collect();
        match field[0] {
            "ioctl" => {
                let route = ioctl::ROUTES_620[routes];
                assert_eq!(
                    (
                        hex(field[1]) as u32,
                        field[2],
                        hex(field[3]),
                        hex(field[4]),
                        field[5] == "1",
                        field[6] == "1"
                    ),
                    (
                        route.command,
                        route.name,
                        route.size,
                        route.status,
                        route.needs_va_space,
                        route.heap
                    )
                );
                routes += 1;
            }
            "field" if field[2] == "rmStatus" => {
                let route = ioctl::ROUTES_620
                    .iter()
                    .find(|route| route.name == field[1])
                    .unwrap();
                assert_eq!((hex(field[3]), hex(field[4])), (route.status, 4));
            }
            "field" => {
                let expected = used
                    .iter()
                    .find(|entry| entry.0 == field[1] && entry.1 == field[2]);
                let expected = expected.unwrap_or_else(|| panic!("{line} is not used"));
                assert_eq!(
                    (hex(field[3]), hex(field[4])),
                    (expected.2, expected.3),
                    "{line}"
                );
                fields += 1;
            }
            "attributes" => assert_eq!(hex(field[1]), ioctl::ATTRIBUTES_SIZE),
            "attribute" => {
                // Each record, in header order, against the layout MappingAttributes::read
                // takes apart (mapping_attributes_read_follows_the_attribute_layout).
                let expected = ATTRIBUTE_LAYOUT
                    .get(attribute_fields)
                    .unwrap_or_else(|| panic!("{line}: more than six attribute records"));
                assert_eq!(
                    (field[1], hex(field[2]), hex(field[3])),
                    *expected,
                    "{line}"
                );
                attribute_fields += 1;
            }
            "constant" => {
                let value = u64::from_str_radix(field[2], 16).unwrap();
                let expected = match field[1] {
                    "UVM_DEINITIALIZE" => u64::from(ioctl::UVM_DEINITIALIZE),
                    "UVM_MAX_GPUS" => ioctl::MAX_GPUS as u64,
                    "UVM_INIT_FLAGS_MASK" => ioctl::init_flags_mask(ClientAbi::R620),
                    other => panic!("constant {other}"),
                };
                assert_eq!(value, expected, "{line}");
            }
            other => panic!("record {other}"),
        }
    }
    assert_eq!(
        (routes, fields, attribute_fields),
        (ioctl::ROUTES_620.len(), used.len(), 6)
    );
}

#[test]
#[ignore = "needs NV_RS_UVM_CAPTURE_620 (an nv_ioctl_capture JSONL of libcuda 620.73.04 on \
            the stock driver, e.g. nvdriver-work/captures/stock-ad102/cuda-probe.jsonl)"]
fn captured_620_uvm_requests_replay_with_the_stock_statuses() {
    // Each UVM line holds the first 512 bytes of the parameter block before ("in") and
    // after ("out") the ioctl. The two big blocks (MAP_EXTERNAL_ALLOCATION 0x2430,
    // ALLOC_SEMAPHORE_POOL 0x2420) are cut there: their gpuAttributesCount is set to 1 (one
    // GPU, one attribute entry in the captured part) and their status, not captured, must
    // be NV_OK, as the run went on. Everything else replays as captured, and the status
    // must equal the stock module's, except MM_INITIALIZE (WARN_NOTHING_TO_DO here, no MMU
    // notifiers). The backend accepts every request, like the 580 replay above.
    let text = std::fs::read_to_string(std::env::var("NV_RS_UVM_CAPTURE_620").unwrap()).unwrap();
    let mut va_file = File::<256, 80>::open();
    let mut mm_file = File::<256, 80>::open();
    let mut mock = Mock::default();
    let mut counts = std::collections::BTreeMap::<u32, usize>::new();
    for line in text
        .lines()
        .filter(|line| json(line, "dev") == "/dev/nvidia-uvm")
    {
        let command =
            u32::from_str_radix(json(line, "request").trim_start_matches("0x"), 16).unwrap();
        let parse = |key| -> Vec<u8> {
            let text = json(line, key);
            (0..text.len() / 2)
                .map(|at| u8::from_str_radix(&text[2 * at..2 * at + 2], 16).unwrap())
                .collect()
        };
        let (before, after) = (parse("in"), parse("out"));
        if command == ioctl::UVM_DEINITIALIZE {
            continue;
        }
        let route = ioctl::route_for(ClientAbi::R620, command)
            .unwrap_or_else(|| panic!("libcuda issued {command:#x}"));
        let mut block = vec![0u8; route.size];
        let captured = before.len().min(route.size);
        block[..captured].copy_from_slice(&before[..captured]);
        let cut = route.size > before.len();
        match command {
            ioctl::UVM_MAP_EXTERNAL_ALLOCATION => put64(&mut block, 0x2418, 1),
            ioctl::UVM_ALLOC_SEMAPHORE_POOL => put64(&mut block, 0x2410, 1),
            _ => assert!(!cut, "{}", route.name),
        }
        let returned = if command == ioctl::UVM_MM_INITIALIZE {
            mm_file.ioctl(
                &ENV_620,
                &mut mock,
                command,
                &mut block,
                MmTarget::Other(&mut va_file),
            )
        } else {
            va_file.ioctl(&ENV_620, &mut mock, command, &mut block, MmTarget::NotUvm)
        };
        assert_eq!(returned, Ok(0), "{} seq {}", route.name, json(line, "seq"));
        let status = ioctl::get32(&block, route.status);
        let expected = if cut {
            0
        } else if command == ioctl::UVM_MM_INITIALIZE {
            status::WARN_NOTHING_TO_DO.0
        } else {
            ioctl::get32(&after, route.status)
        };
        assert_eq!(status, expected, "{} seq {}", route.name, json(line, "seq"));
        *counts.entry(command).or_default() += 1;
    }
    std::println!("{counts:x?}");
    let va_space = va_file.va_space().unwrap();
    assert_eq!(
        (va_space.ranges().count(), va_space.registered_channels()),
        (0, 0),
        "libcuda freed every range and unregistered every channel"
    );
}

// ---- uvm_managed=1: managed ranges that follow their VMA (managed plan S1, hazards H4 and H5) ----

const MIB: u64 = 1 << 20;
const MBASE: u64 = 0x7f00_0000_0000;

fn managed_vma(start: u64, end: u64) -> Vma {
    Vma {
        start,
        end,
        offset: start,
        shared_rw: true,
        same_mm: true,
    }
}

/// The managed ranges of the file as (start, end inclusive, tracked).
fn managed_ranges(file: &TestFile) -> Vec<(u64, u64, bool)> {
    let mut v: Vec<(u64, u64, bool)> = file
        .va_space()
        .unwrap()
        .ranges()
        .filter_map(|r| match r.kind {
            RangeKind::Managed { tracked, .. } => Some((r.start, r.end, tracked)),
            _ => None,
        })
        .collect();
    v.sort_unstable();
    v
}

#[test]
fn tracked_managed_range_follows_vma_splits_and_closes_h5() {
    let (mut file, mut mock) = ready();
    mock.tracked = true;
    assert_eq!(
        file.mmap(&ENV, &mut mock, &managed_vma(MBASE, MBASE + 16 * MIB))
            .unwrap(),
        0
    );
    assert_eq!(
        mock.taken(),
        vec![format!("managed_map_cpu_gpu {MBASE:x} {:x}", 16 * MIB)]
    );
    assert_eq!(
        managed_ranges(&file),
        vec![(MBASE, MBASE + 16 * MIB - 1, true)]
    );

    // munmap of [5 MiB, 8 MiB): the kernel splits the VMA twice (open), then closes the middle piece
    assert_eq!(file.vma_split(MBASE + 5 * MIB), status::OK);
    assert_eq!(file.vma_split(MBASE + 8 * MIB), status::OK);
    assert_eq!(
        managed_ranges(&file),
        vec![
            (MBASE, MBASE + 5 * MIB - 1, true),
            (MBASE + 5 * MIB, MBASE + 8 * MIB - 1, true),
            (MBASE + 8 * MIB, MBASE + 16 * MIB - 1, true),
        ]
    );
    file.vma_closed_tracked(&mut mock, MBASE + 5 * MIB, MBASE + 8 * MIB)
        .unwrap();
    // only the closed piece goes (H5: before, any close freed the whole range)
    assert_eq!(
        mock.taken(),
        vec![format!(
            "managed_unmap_range {:x} {:x}",
            MBASE + 5 * MIB,
            MBASE + 8 * MIB
        )]
    );
    assert_eq!(
        managed_ranges(&file),
        vec![
            (MBASE, MBASE + 5 * MIB - 1, true),
            (MBASE + 8 * MIB, MBASE + 16 * MIB - 1, true)
        ]
    );
    // the hole is no managed memory any more; the pieces still are
    let mut mig = vec![0u8; ioctl::route_of(ioctl::UVM_MIGRATE).unwrap().size];
    put64(&mut mig, 0, MBASE + 5 * MIB);
    put64(&mut mig, 8, 0x1000);
    mig[16..32].copy_from_slice(&CPU_UUID);
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_MIGRATE,
            &mut mig,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(
        ioctl::get32(&mig, ioctl::route_of(ioctl::UVM_MIGRATE).unwrap().status),
        ADDRESS
    );
    put64(&mut mig, 0, MBASE + 8 * MIB);
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_MIGRATE,
            &mut mig,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(
        ioctl::get32(&mig, ioctl::route_of(ioctl::UVM_MIGRATE).unwrap().status),
        0
    );
    mock.taken();

    // the release unmaps the remaining pieces one by one
    file.release(&mut mock).unwrap();
    let log = mock.taken();
    assert!(log.contains(&format!(
        "managed_unmap_range {:x} {:x}",
        MBASE,
        MBASE + 5 * MIB
    )));
    assert!(log.contains(&format!(
        "managed_unmap_range {:x} {:x}",
        MBASE + 8 * MIB,
        MBASE + 16 * MIB
    )));
    assert!(!log.iter().any(|l| l.starts_with("managed_unmap ")));
}

#[test]
fn tracked_close_cuts_a_range_policy_splits_left_whole() {
    let (mut file, mut mock) = ready();
    mock.tracked = true;
    assert_eq!(
        file.mmap(&ENV, &mut mock, &managed_vma(MBASE, MBASE + 8 * MIB))
            .unwrap(),
        0
    );
    // a policy split at 3 MiB (SetPreferredLocation on [3 MiB, 8 MiB)) keeps both pieces tracked
    let mut pref = vec![0u8; 0x28];
    put64(&mut pref, 0, MBASE + 3 * MIB);
    put64(&mut pref, 8, 5 * MIB);
    pref[16..32].copy_from_slice(&UUID_A);
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_SET_PREFERRED_LOCATION,
            &mut pref,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(
        managed_ranges(&file),
        vec![
            (MBASE, MBASE + 3 * MIB - 1, true),
            (MBASE + 3 * MIB, MBASE + 8 * MIB - 1, true)
        ]
    );
    mock.taken();
    // a tail munmap whose split was never recorded (a missed open): the close cuts the range itself
    file.vma_closed_tracked(&mut mock, MBASE + 6 * MIB, MBASE + 8 * MIB)
        .unwrap();
    assert_eq!(
        managed_ranges(&file),
        vec![
            (MBASE, MBASE + 3 * MIB - 1, true),
            (MBASE + 3 * MIB, MBASE + 6 * MIB - 1, true)
        ]
    );
    assert_eq!(
        mock.taken(),
        vec![format!(
            "managed_unmap_range {:x} {:x}",
            MBASE + 6 * MIB,
            MBASE + 8 * MIB
        )]
    );
    // a split at a range boundary or outside any managed range changes nothing
    assert_eq!(file.vma_split(MBASE + 3 * MIB), status::OK);
    assert_eq!(file.vma_split(MBASE + 64 * MIB), status::OK);
    assert_eq!(managed_ranges(&file).len(), 2);
    // the last VMAs close: nothing is left
    file.vma_closed_tracked(&mut mock, MBASE, MBASE + 6 * MIB)
        .unwrap();
    assert!(managed_ranges(&file).is_empty());
}

#[test]
fn untracked_managed_range_keeps_the_eager_close() {
    // uvm_managed=0: a close anywhere in the VMA frees the whole range, as before
    let (mut file, mut mock) = ready();
    assert_eq!(
        file.mmap(&ENV, &mut mock, &managed_vma(MBASE, MBASE + 4 * MIB))
            .unwrap(),
        0
    );
    assert_eq!(
        managed_ranges(&file),
        vec![(MBASE, MBASE + 4 * MIB - 1, false)]
    );
    // a tracked split request does not touch an eager range
    assert_eq!(file.vma_split(MBASE + MIB), status::OK);
    assert_eq!(managed_ranges(&file).len(), 1);
    mock.taken();
    file.vma_closed(MBASE);
    assert!(managed_ranges(&file).is_empty());
}

#[test]
fn a_late_gpu_va_space_is_allowed_for_tracked_ranges_only_h4() {
    // tracked: UVM_REGISTER_GPU_VASPACE after the mmap reaches the backend, which maps the blocks into the new tree
    let (mut file, mut mock) = (
        TestFile::open(),
        Mock {
            tracked: true,
            ..Mock::default()
        },
    );
    assert_eq!(call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0, 0);
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_A).0, 0);
    assert_eq!(
        file.mmap(&ENV, &mut mock, &managed_vma(MBASE, MBASE + 2 * MIB))
            .unwrap(),
        0
    );
    mock.taken();
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), 0);
    assert!(mock
        .taken()
        .iter()
        .any(|l| l.starts_with("create_gpu_va_space")));

    // eager: still refused as before (the backend has no path to map them)
    let (mut file, mut mock) = (TestFile::open(), Mock::default());
    assert_eq!(call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0, 0);
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_A).0, 0);
    assert_eq!(
        file.mmap(&ENV, &mut mock, &managed_vma(MBASE, MBASE + 2 * MIB))
            .unwrap(),
        0
    );
    let handles = [
        8u32.to_le_bytes(),
        0xc1d0_0001u32.to_le_bytes(),
        0x5c00_0038u32.to_le_bytes(),
    ];
    let route = ioctl::route_of(ioctl::UVM_REGISTER_GPU_VASPACE).unwrap();
    let mut block = vec![0u8; route.size];
    block[..16].copy_from_slice(&UUID_A);
    block[0x10..0x14].copy_from_slice(&handles[0]);
    block[0x14..0x18].copy_from_slice(&handles[1]);
    block[0x18..0x1c].copy_from_slice(&handles[2]);
    assert!(file
        .ioctl(&ENV, &mut mock, route.command, &mut block, MmTarget::NotUvm)
        .is_err());
}

// ---- uvm_managed=2: lazily populated managed ranges (managed plan S4b) ----

/// A mmap only inserts the range: the 256 MiB bound of the eager modes is the kernel's (`managed::mmap_length_ok`), and
/// the VA space takes a 1 GiB and an 8 GiB range as stock's `uvm_va_range_create_mmap` does (uvm_va_range.c:237-270).
#[test]
fn lazy_ranges_of_1_and_8_gib_are_accepted_and_released() {
    let (mut file, mut mock) = ready();
    mock.tracked = true;
    mock.lazy = true;
    const GIB: u64 = 1 << 30;
    let big = MBASE + 16 * GIB;
    for (base, len) in [(MBASE, GIB), (big, 8 * GIB)] {
        assert_eq!(
            file.mmap(&ENV, &mut mock, &managed_vma(base, base + len))
                .unwrap(),
            0
        );
    }
    assert_eq!(
        mock.taken(),
        vec![
            format!("managed_map_cpu_gpu {MBASE:x} {GIB:x}"),
            format!("managed_map_cpu_gpu {big:x} {:x}", 8 * GIB),
        ]
    );
    assert_eq!(
        managed_ranges(&file),
        vec![
            (MBASE, MBASE + GIB - 1, true),
            (big, big + 8 * GIB - 1, true)
        ]
    );
    // a migrate of the whole 8 GiB to the CPU populates it (stock's make_resident), one call for the range
    let mut mig = vec![0u8; ioctl::route_of(ioctl::UVM_MIGRATE).unwrap().size];
    put64(&mut mig, 0, big);
    put64(&mut mig, 8, 8 * GIB);
    mig[16..32].copy_from_slice(&CPU_UUID);
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_MIGRATE,
            &mut mig,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(
        ioctl::get32(&mig, ioctl::route_of(ioctl::UVM_MIGRATE).unwrap().status),
        0
    );
    assert_eq!(
        mock.taken(),
        vec![
            format!("managed_unmap_gpu 101 {big:x} {:x}", 8 * GIB),
            format!("managed_populate_cpu {big:x} {:x}", 8 * GIB),
        ]
    );
    file.release(&mut mock).unwrap();
    let log = mock.taken();
    for (base, len) in [(MBASE, GIB), (big, 8 * GIB)] {
        assert!(
            log.contains(&format!("managed_unmap_range {base:x} {:x}", base + len)),
            "{log:?}"
        );
    }
}

/// munmap of the head, the tail and a hole of a lazy range, none of it ever touched: each close reaches the backend
/// with exactly its span (stock's per-VMA `uvm_vm_close_managed`, uvm.c:511-556), the rest stays managed memory.
#[test]
fn a_partial_munmap_of_a_lazy_range_closes_exactly_its_span() {
    let (mut file, mut mock) = ready();
    mock.tracked = true;
    mock.lazy = true;
    assert_eq!(
        file.mmap(&ENV, &mut mock, &managed_vma(MBASE, MBASE + 64 * MIB))
            .unwrap(),
        0
    );
    mock.taken();
    // head [0, 3 MiB + 4 KiB): one split, then the left piece closes
    let head = MBASE + 3 * MIB + 0x1000;
    assert_eq!(file.vma_split(head), status::OK);
    file.vma_closed_tracked(&mut mock, MBASE, head).unwrap();
    // tail [60 MiB, 64 MiB)
    let tail = MBASE + 60 * MIB;
    assert_eq!(file.vma_split(tail), status::OK);
    file.vma_closed_tracked(&mut mock, tail, MBASE + 64 * MIB)
        .unwrap();
    // a hole [9 MiB + 12 KiB, 33 MiB) across block boundaries
    let (hole, hole_end) = (MBASE + 9 * MIB + 0x3000, MBASE + 33 * MIB);
    assert_eq!(file.vma_split(hole), status::OK);
    assert_eq!(file.vma_split(hole_end), status::OK);
    file.vma_closed_tracked(&mut mock, hole, hole_end).unwrap();
    assert_eq!(
        mock.taken(),
        vec![
            format!("managed_unmap_range {MBASE:x} {head:x}"),
            format!("managed_unmap_range {tail:x} {:x}", MBASE + 64 * MIB),
            format!("managed_unmap_range {hole:x} {hole_end:x}"),
        ]
    );
    assert_eq!(
        managed_ranges(&file),
        vec![(head, hole - 1, true), (hole_end, tail - 1, true)]
    );
    // SET_ACCESSED_BY of the GPU maps what is populated only (the backend's own path for a lazy range)
    let mut acc = vec![0u8; ioctl::route_of(ioctl::UVM_SET_ACCESSED_BY).unwrap().size];
    put64(&mut acc, 0, hole_end);
    put64(&mut acc, 8, tail - hole_end);
    acc[16..32].copy_from_slice(&UUID_A);
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_SET_ACCESSED_BY,
            &mut acc,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(
        ioctl::get32(
            &acc,
            ioctl::route_of(ioctl::UVM_SET_ACCESSED_BY).unwrap().status
        ),
        0
    );
    assert_eq!(
        mock.taken(),
        vec![format!(
            "managed_map_accessed_by 101 {hole_end:x} {:x}",
            tail - hole_end
        )]
    );
    // the closed pieces are no managed memory any more
    let mut mig = vec![0u8; ioctl::route_of(ioctl::UVM_MIGRATE).unwrap().size];
    put64(&mut mig, 0, hole);
    put64(&mut mig, 8, 0x1000);
    mig[16..32].copy_from_slice(&CPU_UUID);
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_MIGRATE,
            &mut mig,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(
        ioctl::get32(&mig, ioctl::route_of(ioctl::UVM_MIGRATE).unwrap().status),
        ADDRESS
    );
    assert!(mock.taken().is_empty());
}

/// UVM_MIGRATE to the CPU of a lazy range that cannot be populated answers NV_ERR_NO_MEMORY, as stock's make_resident
/// returns what `block_populate_pages` returned (uvm_va_block.c:4835-4837), and records no prefetch.
#[test]
fn a_migrate_to_the_cpu_that_cannot_populate_answers_no_memory() {
    let (mut file, mut mock) = ready();
    mock.tracked = true;
    mock.lazy = true;
    assert_eq!(
        file.mmap(&ENV, &mut mock, &managed_vma(MBASE, MBASE + 4 * MIB))
            .unwrap(),
        0
    );
    mock.taken();
    mock.fail = Some(("managed_populate_cpu", status::NO_MEMORY));
    let mut mig = vec![0u8; ioctl::route_of(ioctl::UVM_MIGRATE).unwrap().size];
    put64(&mut mig, 0, MBASE);
    put64(&mut mig, 8, 4 * MIB);
    mig[16..32].copy_from_slice(&CPU_UUID);
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_MIGRATE,
            &mut mig,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(
        ioctl::get32(&mig, ioctl::route_of(ioctl::UVM_MIGRATE).unwrap().status),
        status::NO_MEMORY.0
    );
    let last_prefetch: Vec<_> = file
        .va_space()
        .unwrap()
        .ranges()
        .filter_map(|r| match r.kind {
            RangeKind::Managed { policy, .. } => Some(policy.last_prefetch),
            _ => None,
        })
        .collect();
    assert_eq!(last_prefetch, vec![None]);
    // eager backends (uvm_managed 0 and 1) keep the S1 calls: the default populates nothing
    let (mut file, mut mock) = ready();
    mock.tracked = true;
    assert_eq!(
        file.mmap(&ENV, &mut mock, &managed_vma(MBASE, MBASE + 4 * MIB))
            .unwrap(),
        0
    );
    mock.taken();
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_MIGRATE,
            &mut mig,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(
        mock.taken(),
        vec![format!("managed_unmap_gpu 101 {MBASE:x} {:x}", 4 * MIB)]
    );
}

// ---- process teardown: the user channels stop before the managed memory goes ----

/// `uvm_vm_close_managed` at mm teardown (`current->mm == NULL`, uvm.c:516-540): every bound user channel is stopped
/// once, before the managed range under the closing VMA goes, and nothing reaches RM until the caller holds what RM
/// calls need. A semaphore-pool VMA stops nothing (`uvm_vm_close_semaphore_pool`, uvm.c:645-660); the later stops of
/// the same channels (`uvm_va_space_destroy` and `gpu_va_space_stop_all_channels`, `uvm_unregister_channel`) are
/// skipped by `is_bound` (uvm_user_channel.c:776-794), and no channel registers any more (uvm_user_channel.c:553-559).
#[test]
fn teardown_close_stops_every_channel_once_before_the_managed_range_goes() {
    let (mut file, mut mock) = ready();
    mock.tracked = true;
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x84, 0, 0),
        0
    );
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x72, 0, 0),
        0
    );
    assert_eq!(
        file.mmap(&ENV, &mut mock, &managed_vma(MBASE, MBASE + 4 * MIB))
            .unwrap(),
        0
    );
    assert_eq!(pool(&mut file, &mut mock, 0x2000, 0x1000, &[], 0), 0);
    mock.taken();
    for rm_held in [false, true] {
        assert_eq!(
            file.vma_teardown_stop(&mut mock, 0x2000, rm_held),
            Ok(false)
        );
    }
    assert_eq!(file.vma_teardown_stop(&mut mock, MBASE, false), Ok(true));
    assert!(mock.taken().is_empty());
    assert_eq!(file.vma_teardown_stop(&mut mock, MBASE, true), Ok(false));
    file.vma_closed_tracked(&mut mock, MBASE, MBASE + 4 * MIB)
        .unwrap();
    assert_eq!(
        mock.taken(),
        vec![
            String::from("stop_channel 9084"),
            String::from("stop_channel 9072"),
            format!("managed_unmap_range {MBASE:x} {:x}", MBASE + 4 * MIB),
        ]
    );
    // the next close of the same exit finds them stopped and needs no RM lock
    assert_eq!(
        file.mmap(&ENV, &mut mock, &managed_vma(MBASE, MBASE + 2 * MIB))
            .unwrap(),
        0
    );
    mock.taken();
    assert_eq!(file.vma_teardown_stop(&mut mock, MBASE, false), Ok(false));
    assert!(mock.taken().is_empty());
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x66, 0, 0),
        status::INVALID_STATE.0
    );
    assert_eq!(
        mock.taken(),
        ["retain_channel 101 66", "release_channel 9066"]
    );
    assert_eq!(unregister_channel(&mut file, &mut mock, 0x72), 0);
    assert_eq!(mock.taken(), ["release_channel 9072"]);
    file.release(&mut mock).unwrap();
    let log = mock.taken();
    assert!(
        !log.iter().any(|l| l.starts_with("stop_channel")),
        "{log:?}"
    );
    assert_eq!(
        log.first().map(String::as_str),
        Some("release_channel 9084")
    );
}

/// The kernel's file object, on both close paths: the eager one (`uvm_managed=0`, the range goes whole with
/// `managed_unmap`) and the tracked one. Without a teardown the release still stops first (uvm_va_space.c:536-545).
#[test]
fn teardown_close_stops_channels_on_the_kernel_file() {
    for tracked in [false, true] {
        let mut kernel = KernelFile::<64, 40>::new();
        let mut mock = Mock {
            tracked,
            ..Mock::default()
        };
        let fd = (-1i32).to_le_bytes();
        let handles = [
            8u32.to_le_bytes(),
            0xc1d0_0001u32.to_le_bytes(),
            0x5c00_0038u32.to_le_bytes(),
        ];
        assert_eq!(
            kernel_request(&mut kernel, &mut mock, ioctl::UVM_INITIALIZE, &[]),
            0
        );
        assert_eq!(
            kernel_request(
                &mut kernel,
                &mut mock,
                ioctl::UVM_REGISTER_GPU,
                &[(0, &UUID_A), (0x18, &fd)]
            ),
            0
        );
        assert_eq!(
            kernel_request(
                &mut kernel,
                &mut mock,
                ioctl::UVM_REGISTER_GPU_VASPACE,
                &[
                    (0, &UUID_A),
                    (0x10, &handles[0]),
                    (0x14, &handles[1]),
                    (0x18, &handles[2]),
                ]
            ),
            0
        );
        assert_eq!(
            kernel_request(
                &mut kernel,
                &mut mock,
                ioctl::UVM_REGISTER_CHANNEL,
                &[
                    (0, &UUID_A),
                    (0x14, &0xc1d0_0001u32.to_le_bytes()),
                    (0x18, &0x84u32.to_le_bytes()),
                ]
            ),
            0
        );
        assert_eq!(
            kernel.mmap(&ENV, &mut mock, &managed_vma(MBASE, MBASE + 4 * MIB)),
            Ok(0)
        );
        mock.taken();
        assert_eq!(kernel.vma_teardown_stop(&mut mock, MBASE, false), Ok(true));
        assert!(mock.taken().is_empty());
        assert_eq!(kernel.vma_teardown_stop(&mut mock, MBASE, true), Ok(false));
        if tracked {
            kernel
                .vma_closed_tracked(&mut mock, MBASE, MBASE + 4 * MIB)
                .unwrap();
        } else {
            kernel.vma_closed(&mut mock, MBASE);
        }
        let unmap = if tracked {
            format!("managed_unmap_range {MBASE:x} {:x}", MBASE + 4 * MIB)
        } else {
            format!("managed_unmap {MBASE:x}")
        };
        assert_eq!(mock.taken(), vec![String::from("stop_channel 9084"), unmap]);
        kernel.release(&mut mock).unwrap();
        assert!(!mock.taken().iter().any(|l| l.starts_with("stop_channel")));
    }
    // no teardown close: uvm_va_space_destroy stops before it unmaps anything
    let (mut file, mut mock) = ready();
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x84, 0, 0),
        0
    );
    mock.taken();
    file.release(&mut mock).unwrap();
    assert_eq!(
        mock.taken().first().map(String::as_str),
        Some("stop_channel 9084")
    );
}

/// In multi-process sharing mode stock zombifies the ranges instead of stopping the channels (uvm.c:521-523).
#[test]
fn teardown_close_in_multi_process_sharing_mode_stops_nothing() {
    let (mut file, mut mock) = (TestFile::open(), Mock::default());
    let flags = ioctl::INIT_FLAGS_MULTI_PROCESS_SHARING_MODE.to_le_bytes();
    assert_eq!(
        call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[(0, &flags)]).0,
        0
    );
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_A).0, 0);
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), 0);
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x84, 0, 0),
        0
    );
    assert_eq!(
        file.mmap(&ENV, &mut mock, &managed_vma(MBASE, MBASE + 2 * MIB))
            .unwrap(),
        0
    );
    mock.taken();
    assert_eq!(file.vma_teardown_stop(&mut mock, MBASE, false), Ok(false));
    assert_eq!(file.vma_teardown_stop(&mut mock, MBASE, true), Ok(false));
    assert!(mock.taken().is_empty());
}
