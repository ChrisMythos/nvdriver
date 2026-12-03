//! The RM API node as the integrated UVM node sees it in the QEMU EDU guest (`tests/vm`, `--cfg nv_rs_edu_guest`):
//! no GPU. Every lookup finds nothing and every invalidate succeeds, so the UVM node's CPU-side paths (open, mmap,
//! the managed vm_ops, release) run on a real kernel without hardware. Production builds use `crate::rmapi_node`.
#![allow(dead_code, clippy::missing_safety_doc)]

use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::gsp_client::PteUpdate;
use nv_rs_core::uvm::replayable_faults::{FaultPageMapper, ServiceSummary};

const INVALID_STATE: NvStatus = NvStatus(0x40);

pub(crate) unsafe fn bind_channel_context(_client: u32, _handle: u32, _resources: &[(u32, u64)]) -> (NvStatus, u32) {
    (INVALID_STATE, 0)
}

pub(crate) unsafe fn channel_gpu_id(_client: u32, _handle: u32) -> Result<u32, NvStatus> {
    Err(INVALID_STATE)
}

pub(crate) unsafe fn ensure_p2p_peer_id(_local_gpu: u32, _remote_gpu: u32) -> Option<u8> {
    None
}

pub(crate) unsafe fn flush_gpu_tlb(_gpu_id: u32, _pdb_phys: u64, _update: PteUpdate) -> bool {
    true
}

pub(crate) unsafe fn flush_gpu_tlb_trylock(_gpu_id: u32, _pdb_phys: u64, _update: PteUpdate) -> Option<bool> {
    Some(true)
}

pub(crate) unsafe fn global_ctx_buffers_phys(_gpu_id: u32) -> [(u64, u64, u64); 3] {
    [(0, 0, 0); 3]
}

pub(crate) unsafe fn gpu_id_of_minor(_minor: u8) -> Option<u32> {
    None
}

pub(crate) unsafe fn is_replayable_fault_buffer_enabled() -> bool {
    false
}

pub(crate) unsafe fn lookup_channel(
    _client: u32,
    _handle: u32,
) -> Result<(u32, u32, u32, u64, u64, u64), NvStatus> {
    Err(INVALID_STATE)
}

pub(crate) unsafe fn lookup_gpu_by_uuid(_uuid: &[u8; 16]) -> Option<(u8, u32)> {
    None
}

pub(crate) unsafe fn lookup_memory(_client: u32, _handle: u32) -> Option<(bool, u32, u64, u64, u8)> {
    None
}

pub(crate) unsafe fn nvlink_link_count(_gpu_a: u32, _gpu_b: u32) -> u32 {
    0
}

pub(crate) unsafe fn service_replayable_faults(
    _mapper: &mut impl FaultPageMapper,
) -> Option<(ServiceSummary, u32)> {
    None
}

pub(crate) unsafe fn set_vaspace_page_directory(_client: u32, _handle: u32, _root_phys: Option<u64>) -> NvStatus {
    INVALID_STATE
}

pub(crate) unsafe fn stop_channel_context(_client: u32, _handle: u32, _immediate: bool) {}

pub(crate) unsafe fn uvm_pin(_client: u32, _handle: u32) -> Option<u32> {
    None
}

pub(crate) unsafe fn uvm_pin_get(_pin: u32) -> bool {
    false
}

pub(crate) unsafe fn uvm_pin_put(_pin: u32) {}
