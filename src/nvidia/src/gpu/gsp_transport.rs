//! GSP-RM 580.178.04 page-ring queue transport and boot/RPC session driver
//! for Turing, Ampere, Ada, Hopper, and Blackwell.
//!
//! Combines `gsp_rpc` (`NV_PGSP_QUEUE_HEAD/TAIL`, `GSP_MSG_QUEUE_ELEMENT` framing,
//! XOR checksum, `RpcHeader`, `BootPhase`) and `gsp_sequencer` (`GSP_RUN_CPU_SEQUENCER`)
//! into a `no_std`, zero-allocation ring transport over `RegisterIo`.

use crate::gpu::chip_arch::{ArchFamily, BootId, ChipProfile};
use crate::gpu::gsp_boot::{
    bootstrap_riscv_os_early, calculate_wpr_heap_size, init_wpr_meta_gb10b, init_wpr_meta_gh100,
    init_wpr_meta_tu102, Gh100WprInputs, GspBootstrapClass, GspFirmwareChipFamily, GspFwWprMeta,
    GspRadix3Layout, GspRiscvBootstrapArgs, Tu102WprInputs,
};
use crate::gpu::gsp_image::{expected_fw_version, GspFirmware};
use crate::gpu::gsp_rpc::{
    cmdq_head_reg, event, func, msgq_head_reg, pack_message, pack_message_620, unpack_message,
    unpack_message_620, BootPhase, ContinuationAssembler, ContinuationSplitter, Error,
    GspAbiVersion, GspPostNocatRecord, RpcHeader, MSG_ELEM_HDR_620_NO_ENC, MSG_ELEM_HEADER_BYTES,
    MSG_PAGE_BYTES, NVDM_TYPE_RM_RPC, NV_PGSP_CMDQ_TAIL_0, NV_PGSP_MSGQ_TAIL_0,
    NV_PGSP_QUEUE_HEAD_0, RPC_HEADER_BYTES,
};
use crate::gpu::gsp_sequencer::{execute_rpc_sequencer, SequencerHost};
use crate::gpu::registers::RegisterIo;
use core::sync::atomic::{fence, Ordering};
use nv_rs_abi::NvStatus;

/// Default queue index (`0`, primary CPU↔GSP RPC channel).
pub const PRIMARY_QUEUE_ID: u32 = 0;
/// `NV_PGSP_FALCON_MAILBOX0` BAR0 boot handoff register (low 32 bits of WPR2/LIBOS metadata DMA).
pub const NV_PGSP_FALCON_MAILBOX0: u32 = 0x0011_0040;
/// `NV_PGSP_FALCON_MAILBOX1` BAR0 boot handoff register (high 32 bits of WPR2/LIBOS metadata DMA).
pub const NV_PGSP_FALCON_MAILBOX1: u32 = 0x0011_0044;

/// Cold-boot, unencrypted R620 queue layout with the default silicon sizes
/// from NVIDIA's `_getMsgQueueParams` and `msgqTxCreate`.
pub struct R620BootQueues;

impl R620BootQueues {
    pub const PAGE_BYTES: usize = 4096;
    pub const COMMAND_BYTES: usize = 0x40000;
    pub const STATUS_BYTES: usize = 0x80000;
    pub const COMMAND_OFFSET: usize = Self::PAGE_BYTES;
    pub const STATUS_OFFSET: usize = Self::COMMAND_OFFSET + Self::COMMAND_BYTES;
    pub const DMA_BYTES: usize = Self::STATUS_OFFSET + Self::STATUS_BYTES;
    pub const PAGE_COUNT: usize = Self::DMA_BYTES / Self::PAGE_BYTES;
    pub const PTE_BYTES: usize = Self::PAGE_COUNT * 8;
    pub const RM_ARGS_BYTES: usize = 200;

    /// PTEs for a single DMA-contiguous queue allocation. PTE 0 maps the
    /// page table itself. The status queue header is owned by the firmware.
    pub fn write_page_table(dma: u64, out: &mut [u8]) -> Option<()> {
        if dma == 0 || !dma.is_multiple_of(Self::PAGE_BYTES as u64) {
            return None;
        }
        dma.checked_add(Self::DMA_BYTES as u64 - 1)?;
        for (page, entry) in out
            .get_mut(..Self::PTE_BYTES)?
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .enumerate()
        {
            *entry = (dma + (page * Self::PAGE_BYTES) as u64).to_le_bytes();
        }
        Some(())
    }

    pub fn command_header() -> [u8; 32] {
        let mut header = [0; 32];
        header[0..2].copy_from_slice(&2u16.to_le_bytes());
        header[4..8].copy_from_slice(&(Self::COMMAND_BYTES as u32).to_le_bytes());
        header[8..12].copy_from_slice(&(Self::PAGE_BYTES as u32).to_le_bytes());
        let slots = Self::COMMAND_BYTES / Self::PAGE_BYTES - 1;
        header[12..16].copy_from_slice(&(slots as u32).to_le_bytes());
        header[16..20].copy_from_slice(&(Self::PAGE_BYTES as u32).to_le_bytes());
        header
    }

    /// Populate nonzero fields in fresh zeroed `GSP_ARGUMENTS_CACHED` storage.
    pub fn write_cold_rm_args(
        queue_dma: u64,
        stack_in_dmem: bool,
        gpu_instance: u32,
        state_monitor_dma: u64,
        bindata: Option<(u64, u64)>,
        out: &mut [u8],
    ) -> Option<()> {
        if state_monitor_dma == 0 || !state_monitor_dma.is_multiple_of(Self::PAGE_BYTES as u64) {
            return None;
        }
        let out = out.get_mut(..Self::RM_ARGS_BYTES)?;
        out[0..4].copy_from_slice(b"GSP ");
        out[4..6].copy_from_slice(&(Self::RM_ARGS_BYTES as u16).to_le_bytes());
        out[8..16].copy_from_slice(&(u64::from(stack_in_dmem) << 1).to_le_bytes());
        out[24..32].copy_from_slice(&queue_dma.to_le_bytes());
        out[32..40].copy_from_slice(&(Self::COMMAND_OFFSET as u64).to_le_bytes());
        out[40..48].copy_from_slice(&(Self::STATUS_OFFSET as u64).to_le_bytes());
        out[48..52].copy_from_slice(&(MSG_ELEM_HDR_620_NO_ENC as u32).to_le_bytes());
        out[52..56].copy_from_slice(&(Self::PAGE_BYTES as u32).to_le_bytes());
        out[56..60].copy_from_slice(&(16 * Self::PAGE_BYTES as u32).to_le_bytes());
        out[60..64].copy_from_slice(&4u32.to_le_bytes());
        out[64..68].copy_from_slice(&12u32.to_le_bytes());
        out[68..72].copy_from_slice(&(Self::PAGE_COUNT as u32).to_le_bytes());
        out[100..104].copy_from_slice(&gpu_instance.to_le_bytes());
        // GSP task-init maps this region even before GSP_INIT is sent.
        out[0x88..0x90].copy_from_slice(&state_monitor_dma.to_le_bytes());
        out[0x90..0x98].copy_from_slice(&(Self::PAGE_BYTES as u64).to_le_bytes());
        if let Some((radix3, bytes)) = bindata {
            if radix3 == 0 || !radix3.is_multiple_of(Self::PAGE_BYTES as u64) || bytes == 0 {
                return None;
            }
            out[0x98..0xa0].copy_from_slice(&radix3.to_le_bytes());
            out[0xa0..0xa8].copy_from_slice(&bytes.to_le_bytes());
        }
        Some(())
    }
}

/// Linked R620 queues. Hardware cursors are monotonic u32 counters. Only
/// the address of a slot uses modulo, and each direction has its own capacity.
pub struct R620LinkedQueues {
    rx_entry_offset: usize,
    rx_slots: u32,
    tx_head: u32,
    tx_tail: u32,
    rx_head: u32,
    rx_tail: u32,
}

impl R620LinkedQueues {
    fn submit_gmcapi(
        &mut self,
        io: &mut impl RegisterIo,
        memory: &mut impl R620QueueMemory,
        frame: &mut [u8],
        header: super::gsp_rpc::GmcApiHeader,
        payload: &[u8],
        retry: impl FnMut() -> bool,
    ) -> Result<(), NvStatus> {
        let invalid = NvStatus::INVALID_ARGUMENT;
        let total = super::gsp_rpc::pack_gmcapi_620(frame, header, payload).map_err(|_| invalid)?;
        self.submit_frame(io, memory, &frame[..total], || {}, retry)
    }

    fn submit_frame(
        &mut self,
        io: &mut impl RegisterIo,
        memory: &mut impl R620QueueMemory,
        packet: &[u8],
        publish: impl FnOnce(),
        mut retry: impl FnMut() -> bool,
    ) -> Result<(), NvStatus> {
        let pages = packet.len().div_ceil(MSG_PAGE_BYTES) as u32;
        while self.command_free(io)? < pages {
            if !retry() {
                return Err(NvStatus(0x65));
            }
        }
        for (index, page) in packet.chunks(MSG_PAGE_BYTES).enumerate() {
            memory.write(
                self.command_slot(index as u32)
                    .ok_or(NvStatus::INVALID_ARGUMENT)?,
                page,
            )?;
        }
        // A failing register write can still have reached the device.
        publish();
        self.submit(io, pages)
    }

    /// Requests normal unload of GSP-RM with no PM flags. Firmware signals
    /// completion in the GSP mailbox. There is no GMCAPI response.
    pub fn submit_normal_suspend(
        &mut self,
        io: &mut impl RegisterIo,
        memory: &mut impl R620QueueMemory,
        frame: &mut [u8],
        sequence: u64,
        publish: impl FnOnce(),
        retry: impl FnMut() -> bool,
    ) -> Result<(), NvStatus> {
        use super::gsp_rpc::{gmcapi_cmd, pack_gmcapi_620, GmcApiHeader};
        let total = pack_gmcapi_620(
            frame,
            GmcApiHeader::request(gmcapi_cmd::GSP_SUSPEND, 8, sequence, 0),
            &0u64.to_le_bytes(),
        )
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        self.submit_frame(io, memory, &frame[..total], publish, retry)
    }

    const TX_SLOTS: u32 = (R620BootQueues::COMMAND_BYTES / R620BootQueues::PAGE_BYTES - 1) as u32;

    /// Poll the firmware-owned header via an adapter that synchronizes DMA
    /// before each read. Only a valid header permits writing the status tail.
    pub fn link(
        io: &mut impl RegisterIo,
        mut read_header: impl FnMut(usize, &mut [u8; 32]) -> Result<(), NvStatus>,
        mut retry: impl FnMut() -> bool,
    ) -> Result<Self, NvStatus> {
        loop {
            let mut header = [0u8; 32];
            fence(Ordering::SeqCst);
            read_header(R620BootQueues::STATUS_OFFSET, &mut header)?;
            let [version, bytes, page, slots, entry] =
                core::array::from_fn(|i| u32::from_le_bytes(header.as_chunks::<4>().0[i]));
            let entry = entry as usize;
            if entry >= core::mem::size_of_val(&header)
                && entry <= R620BootQueues::STATUS_BYTES - R620BootQueues::PAGE_BYTES
                && version as u16 == 2
                && bytes as usize == R620BootQueues::STATUS_BYTES
                && page as usize == R620BootQueues::PAGE_BYTES
                && slots as usize
                    == (R620BootQueues::STATUS_BYTES - entry) / R620BootQueues::PAGE_BYTES
            {
                fence(Ordering::Release);
                io.write32(NV_PGSP_MSGQ_TAIL_0, 0)?;
                return Ok(Self {
                    rx_entry_offset: R620BootQueues::STATUS_OFFSET + entry,
                    rx_slots: slots,
                    tx_head: 0,
                    tx_tail: 0,
                    rx_head: 0,
                    rx_tail: 0,
                });
            }
            if !retry() {
                return Err(NvStatus(0x65));
            }
        }
    }

    pub fn command_free(&mut self, io: &mut impl RegisterIo) -> Result<u32, NvStatus> {
        let tail = io.read32(NV_PGSP_CMDQ_TAIL_0)?;
        fence(Ordering::Acquire);
        if self.tx_head.wrapping_sub(tail) <= Self::TX_SLOTS {
            self.tx_tail = tail;
        } else if tail == 0 && self.tx_head.wrapping_sub(self.tx_tail) == Self::TX_SLOTS {
            self.tx_tail = self.tx_head;
        }
        Ok(Self::TX_SLOTS - self.tx_head.wrapping_sub(self.tx_tail))
    }

    pub fn status_pending(&mut self, io: &mut impl RegisterIo) -> Result<u32, NvStatus> {
        let head = io.read32(crate::gpu::gsp_rpc::NV_PGSP_QUEUE_TAIL_0)?;
        fence(Ordering::Acquire);
        if head.wrapping_sub(self.rx_tail) <= self.rx_slots {
            self.rx_head = head;
        } else if head == 0 && self.rx_head.wrapping_sub(self.rx_tail) == self.rx_slots {
            self.rx_head = self.rx_tail;
        }
        Ok(self.rx_head.wrapping_sub(self.rx_tail))
    }

    pub fn command_slot(&self, index: u32) -> Option<usize> {
        let free = Self::TX_SLOTS - self.tx_head.wrapping_sub(self.tx_tail);
        (index < free).then(|| {
            let slot = self.tx_head.wrapping_add(index) % Self::TX_SLOTS;
            R620BootQueues::COMMAND_OFFSET + R620BootQueues::PAGE_BYTES * (1 + slot as usize)
        })
    }

    pub fn status_slot(&self, index: u32) -> Option<usize> {
        (index < self.rx_head.wrapping_sub(self.rx_tail)).then(|| {
            let slot = self.rx_tail.wrapping_add(index) % self.rx_slots;
            self.rx_entry_offset + R620BootQueues::PAGE_BYTES * slot as usize
        })
    }

    /// Publish the command head after the caller has synchronized the newly
    /// written DMA slots so that the firmware can read them.
    pub fn submit(&mut self, io: &mut impl RegisterIo, pages: u32) -> Result<(), NvStatus> {
        if pages == 0 || self.command_slot(pages - 1).is_none() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let head = self.tx_head.wrapping_add(pages);
        fence(Ordering::Release);
        io.write32(NV_PGSP_QUEUE_HEAD_0, head)?;
        self.tx_head = head;
        Ok(())
    }

    pub fn consume(&mut self, io: &mut impl RegisterIo, pages: u32) -> Result<(), NvStatus> {
        if pages == 0 || self.status_slot(pages - 1).is_none() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let tail = self.rx_tail.wrapping_add(pages);
        fence(Ordering::Release);
        io.write32(NV_PGSP_MSGQ_TAIL_0, tail)?;
        self.rx_tail = tail;
        Ok(())
    }
}

/// DMA view of the shared R620 queue allocation. Reads and writes include
/// the synchronization required by the backing allocation.
pub trait R620QueueMemory {
    fn read(&mut self, offset: usize, out: &mut [u8]) -> Result<(), NvStatus>;
    fn write(&mut self, offset: usize, bytes: &[u8]) -> Result<(), NvStatus>;
}

/// An unencrypted message received from the shared firmware status queue.
pub enum R620Incoming<'a> {
    Rm(RpcHeader, &'a [u8]),
    Gmc(super::gsp_rpc::GmcApiHeader, &'a [u8]),
}

impl R620LinkedQueues {
    /// Sends one unencrypted RM RPC on the queues linked during cold boot.
    pub fn submit_rm_rpc(
        &mut self,
        io: &mut impl RegisterIo,
        memory: &mut impl R620QueueMemory,
        frame: &mut [u8],
        header: &RpcHeader,
        payload: &[u8],
        retry: impl FnMut() -> bool,
    ) -> Result<(), NvStatus> {
        let (total, _) = pack_message_620(frame, NVDM_TYPE_RM_RPC, header, payload, false, None)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        self.submit_frame(io, memory, &frame[..total], || {}, retry)
    }

    /// Sends one RM RPC and waits for its reply, the exchange the kernel
    /// forward path performs. The reply payload stays in `frame` after the headers.
    #[allow(clippy::too_many_arguments)]
    pub fn rm_rpc<I: RegisterIo>(
        &mut self,
        io: &mut I,
        memory: &mut impl R620QueueMemory,
        frame: &mut [u8],
        request: &RpcHeader,
        payload: &[u8],
        dispatch: impl FnMut(&mut I, R620Incoming<'_>) -> Result<(), NvStatus>,
        mut retry: impl FnMut() -> bool,
    ) -> Result<(RpcHeader, usize), NvStatus> {
        self.submit_rm_rpc(io, memory, frame, request, payload, &mut retry)?;
        self.wait_rm_reply(io, memory, frame, request, dispatch, retry)
    }

    /// Collects a reply or event of either supported type into caller storage.
    pub fn receive_status<'a>(
        &mut self,
        io: &mut impl RegisterIo,
        memory: &mut impl R620QueueMemory,
        frame: &'a mut [u8],
        retry: impl FnMut() -> bool,
    ) -> Result<R620Incoming<'a>, NvStatus> {
        use super::gsp_rpc::{unencrypted_620_prefix, unpack_gmcapi_620, NVDM_TYPE_GMCAPI};
        let (first, pages, packet) = self.wait_status_frame(io, memory, frame, retry)?;
        let invalid = NvStatus::INVALID_ARGUMENT;
        let (bytes, kind, seen) = unencrypted_620_prefix(packet).map_err(|_| invalid)?;
        if bytes != packet.len() || seen {
            return Err(invalid);
        }
        let incoming = if kind == NVDM_TYPE_GMCAPI {
            let (header, payload) = unpack_gmcapi_620(packet).map_err(|_| invalid)?;
            R620Incoming::Gmc(header, payload)
        } else {
            let (_, header, payload) = unpack_message_620(packet, false).map_err(|_| invalid)?;
            if header.length as usize != packet.len() - MSG_ELEM_HDR_620_NO_ENC {
                return Err(invalid);
            }
            R620Incoming::Rm(header, payload)
        };
        self.mark_status_consumed(io, memory, first, pages)?;
        Ok(incoming)
    }

    /// Delivers intervening firmware messages while waiting for this RM reply.
    /// The matched payload remains at `MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES`.
    pub fn wait_rm_reply<I: RegisterIo>(
        &mut self,
        io: &mut I,
        memory: &mut impl R620QueueMemory,
        frame: &mut [u8],
        request: &RpcHeader,
        mut dispatch: impl FnMut(&mut I, R620Incoming<'_>) -> Result<(), NvStatus>,
        mut retry: impl FnMut() -> bool,
    ) -> Result<(RpcHeader, usize), NvStatus> {
        loop {
            match self.receive_status(io, memory, frame, &mut retry)? {
                R620Incoming::Rm(header, payload)
                    if header.function == request.function
                        && header.sequence == request.sequence =>
                {
                    return Ok((header, payload.len()));
                }
                incoming => dispatch(io, incoming)?,
            }
            if !retry() {
                return Err(NvStatus(0x65));
            }
        }
    }

    fn wait_status_frame<'a>(
        &mut self,
        io: &mut impl RegisterIo,
        memory: &mut impl R620QueueMemory,
        frame: &'a mut [u8],
        mut retry: impl FnMut() -> bool,
    ) -> Result<(usize, u32, &'a [u8]), NvStatus> {
        let invalid = NvStatus::INVALID_ARGUMENT;
        let mut stale = 0;
        let (first, pages, total) = loop {
            while self.status_pending(io)? == 0 {
                if !retry() {
                    return Err(NvStatus(0x65));
                }
            }
            let first = self.status_slot(0).ok_or(invalid)?;
            let prefix = frame.get_mut(..MSG_ELEM_HDR_620_NO_ENC).ok_or(invalid)?;
            memory.read(first, prefix)?;
            let (total, _, seen) =
                super::gsp_rpc::unencrypted_620_prefix(prefix).map_err(|_| invalid)?;
            let pages = total.div_ceil(MSG_PAGE_BYTES) as u32;
            if pages > self.rx_slots {
                return Err(invalid);
            }
            while self.status_pending(io)? < pages {
                if !retry() {
                    return Err(NvStatus(0x65));
                }
            }
            if !seen {
                break (first, pages, total);
            }
            if stale == 16 {
                return Err(invalid);
            }
            self.consume(io, pages)?;
            stale += 1;
        };
        let packet = frame
            .get_mut(..total)
            .ok_or(NvStatus::INSUFFICIENT_RESOURCES)?;
        for (index, page) in packet.chunks_mut(MSG_PAGE_BYTES).enumerate() {
            memory.read(self.status_slot(index as u32).ok_or(invalid)?, page)?;
        }
        Ok((first, pages, packet))
    }

    fn mark_status_consumed(
        &mut self,
        io: &mut impl RegisterIo,
        memory: &mut impl R620QueueMemory,
        first: usize,
        pages: u32,
    ) -> Result<(), NvStatus> {
        memory.write(first, &super::gsp_rpc::MCTP_MAGIC_SEEN.to_le_bytes())?;
        self.consume(io, pages)
    }

    /// Exchanges the initial unencrypted GMCAPI command. The caller supplies
    /// the encoded system-info payload and decodes returned static info.
    ///
    /// Like `_kgspRpcDrainOneEvent`, any message that is not the matching
    /// response is consumed first. Events that bootup handles without the API
    /// lock are dropped. Anything else is reported through `unhandled` as
    /// `(nvdm_type, id)` and fails with `NOT_SUPPORTED` instead of being
    /// acknowledged without service.
    #[allow(clippy::too_many_arguments)]
    pub fn init_rpc<R: RegisterIo>(
        &mut self,
        io: &mut R,
        memory: &mut impl R620QueueMemory,
        frame: &mut [u8],
        system_info: &[u8],
        sequence: u64,
        mut retry: impl FnMut() -> bool,
        mut unhandled: impl FnMut(u32, u32),
        mut exec_hs_binary: impl FnMut(&mut R, &[u8]) -> Result<(), NvStatus>,
    ) -> Result<usize, NvStatus> {
        use super::gsp_rpc::{gmcapi_cmd, GmcApiHeader, NVDM_TYPE_GMCAPI};
        const RESPONSE_CAPACITY: u32 = 48 * 1024;
        let invalid = NvStatus::INVALID_ARGUMENT;
        if frame.len()
            < RESPONSE_CAPACITY as usize
                + MSG_ELEM_HDR_620_NO_ENC
                + super::gsp_rpc::GMCAPI_HEADER_BYTES
            || !system_info.len().is_multiple_of(8)
        {
            return Err(invalid);
        }
        let header = GmcApiHeader::request(
            gmcapi_cmd::GSP_INIT,
            u32::try_from(system_info.len()).map_err(|_| invalid)?,
            sequence,
            RESPONSE_CAPACITY,
        );
        self.submit_gmcapi(io, memory, frame, header, system_info, &mut retry)?;

        let (param, response_len) = loop {
            match self.receive_status(io, memory, frame, &mut retry)? {
                R620Incoming::Gmc(response, payload)
                    if response.is_response()
                        && response.command_id() == header.command_id()
                        && response.sequence == sequence =>
                {
                    break (response.param, payload.len());
                }
                R620Incoming::Rm(rpc, _) if is_r620_bootup_event(rpc.function) => {
                    if !retry() {
                        return Err(NvStatus(0x65));
                    }
                }
                R620Incoming::Rm(rpc, _) => {
                    unhandled(NVDM_TYPE_RM_RPC.into(), rpc.function);
                    return Err(NvStatus::NOT_SUPPORTED);
                }
                // The handler is an event callback: it gets no response.
                R620Incoming::Gmc(request, payload)
                    if !request.is_response()
                        && request.command_id() == gmcapi_cmd::EXEC_HS_BINARY =>
                {
                    exec_hs_binary(io, payload)?;
                    if !retry() {
                        return Err(NvStatus(0x65));
                    }
                }
                R620Incoming::Gmc(other, _) => {
                    unhandled(NVDM_TYPE_GMCAPI.into(), other.command_id());
                    return Err(NvStatus::NOT_SUPPORTED);
                }
            }
        };
        if response_len > RESPONSE_CAPACITY as usize || !response_len.is_multiple_of(8) {
            return Err(invalid);
        }
        if param != 0 {
            return Err(NvStatus(param));
        }
        let payload_offset = MSG_ELEM_HDR_620_NO_ENC + super::gsp_rpc::GMCAPI_HEADER_BYTES;
        for index in 0..response_len {
            frame[index] = core::hint::black_box(frame[payload_offset + index]);
        }
        Ok(response_len)
    }
}

/// What the host does with a message GSP-RM sends after GSP_SUSPEND, while
/// `kgspUnloadRm` waits for the processor to suspend with `bProcessRpcs = NV_TRUE`
/// (620.73.04 `kernel_gsp.c:7011` -> `kgspWaitForProcessorSuspend_TU102`
/// (`kernel_gsp_tu102.c:217-232`) -> `gpuRpcConditionWait_KERNEL` (`gpu.c:8114-8133`) ->
/// `kgspRecvPoll(0, 0)` -> `_kgspRpcDrainOneEvent` (`kernel_gsp.c:2063-2139`)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum R620UnloadMessage {
    /// Consumed and logged. `_kgspProcessRpcEvent` handles every RM event or logs and
    /// ignores it, and a failed handler does not stop the wait (`kernel_gsp.c:1663-1872`).
    /// GMCAPI messages are dispatched to their CPU-RM handler and a failure is only
    /// logged (`kernel_gsp.c:2096-2129`); the handlers below need no work from the host
    /// here: stale responses, GSP_RESUME_DONE (resume bookkeeping), MMU_FAULT_QUEUED (UVM
    /// shadow fault buffer, which this driver never registers), vGPU notifications and
    /// unknown commands (`gmcapi_table.h`).
    Log,
    /// A GMCAPI request whose CPU-RM handler runs firmware for GSP-RM on the host:
    /// EXEC_GENERIC_BOOTLOADER and EXEC_HS_BINARY (`GMCAPI_KERNEL`, `gmcapi_table.h:92-108`;
    /// `gmcapiLoadAndExecHsBinary`). The unload path does not run firmware for GSP, so the
    /// wait fails instead of leaving GSP-RM waiting for it.
    NeedsHost,
}

/// Classifies one message received during the unload wait (see [`R620UnloadMessage`]).
pub fn r620_unload_message(incoming: &R620Incoming<'_>) -> R620UnloadMessage {
    use super::gsp_rpc::gmcapi_cmd;
    match incoming {
        R620Incoming::Gmc(header, _)
            if !header.is_response()
                && matches!(
                    header.command_id(),
                    gmcapi_cmd::EXEC_GENERIC_BOOTLOADER | gmcapi_cmd::EXEC_HS_BINARY
                ) =>
        {
            R620UnloadMessage::NeedsHost
        }
        _ => R620UnloadMessage::Log,
    }
}

impl R620LinkedQueues {
    /// One receive step of the unload wait: consumes at most one pending message and
    /// hands it to `log` with its classification. Nothing pending is success. Fails
    /// only on a message the host would have to service ([`R620UnloadMessage::NeedsHost`],
    /// `NV_ERR_NOT_SUPPORTED`) or one that cannot be read.
    pub fn service_unload_message(
        &mut self,
        io: &mut impl RegisterIo,
        memory: &mut impl R620QueueMemory,
        frame: &mut [u8],
        mut log: impl FnMut(&R620Incoming<'_>, R620UnloadMessage),
    ) -> Result<(), NvStatus> {
        match self.receive_status(io, memory, frame, || false) {
            Err(NvStatus(0x65)) => Ok(()),
            Ok(incoming) => {
                let disposition = r620_unload_message(&incoming);
                log(&incoming, disposition);
                match disposition {
                    R620UnloadMessage::Log => Ok(()),
                    R620UnloadMessage::NeedsHost => Err(NvStatus::NOT_SUPPORTED),
                }
            }
            Err(status) => Err(status),
        }
    }
}

/// Events `_kgspProcessRpcEvent` handles during bootup without the API lock
/// (`POLL_BOOTUP` shortlist in 620 `kernel_gsp.c`, `[A]`). None needs a reply.
pub const fn is_r620_bootup_event(function: u32) -> bool {
    matches!(
        function,
        event::UCODE_LIBOS_PRINT
            | event::GSP_LOCKDOWN_NOTICE
            | event::GSP_POST_NOCAT_RECORD
            | event::OS_ERROR_LOG
            | event::PFM_REQ_HNDLR_STATE_SYNC_CALLBACK
    )
}

/// Page-ring queue indices matching `NV_PGSP_QUEUE_HEAD`/`TAIL` (`_nv034199rm`/`_nv041429rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingIndices {
    pub ring_pages: u32,
    pub tx_head: u32,
    pub rx_tail: u32,
    pub next_seq: u32,
    pub phase: BootPhase,
}

impl RingIndices {
    pub const fn new(ring_pages: u32) -> Self {
        Self {
            ring_pages,
            tx_head: 0,
            rx_tail: 0,
            next_seq: 0,
            phase: BootPhase::Reset,
        }
    }

    /// Number of free pages in the TX command ring given GSP's current `cmdq_tail`.
    pub const fn tx_free_pages(&self, cmdq_tail: u32) -> u32 {
        if self.ring_pages <= 1 {
            return 0;
        }
        let used =
            (self.tx_head + self.ring_pages - (cmdq_tail % self.ring_pages)) % self.ring_pages;
        self.ring_pages - 1 - used
    }

    /// Number of unread pages in the RX status/event ring given GSP's current `msgq_head`.
    pub const fn rx_pending_pages(&self, msgq_head: u32) -> u32 {
        if self.ring_pages == 0 {
            return 0;
        }
        ((msgq_head % self.ring_pages) + self.ring_pages - self.rx_tail) % self.ring_pages
    }
}

fn copy_bytes(dst: &mut [u8], src: &[u8]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = core::hint::black_box(s);
    }
}

/// Writes `bytes` into a page-ring buffer starting at `start_page` with wrap-around.
pub fn write_ring_pages(
    ring: &mut [u8],
    ring_pages: u32,
    start_page: u32,
    bytes: &[u8],
) -> Result<u32, Error> {
    let total_ring_bytes = (ring_pages as usize)
        .checked_mul(MSG_PAGE_BYTES)
        .ok_or(Error::BadLength)?;
    if ring.len() < total_ring_bytes || ring_pages == 0 {
        return Err(Error::BufferTooSmall);
    }
    let pages = bytes.len().div_ceil(MSG_PAGE_BYTES) as u32;
    if pages == 0 || pages >= ring_pages {
        return Err(Error::QueueFull);
    }
    let mut rem = bytes;
    let mut page = start_page % ring_pages;
    while !rem.is_empty() {
        let base = (page as usize) * MSG_PAGE_BYTES;
        let chunk = rem.len().min(MSG_PAGE_BYTES);
        copy_bytes(&mut ring[base..base + chunk], &rem[..chunk]);
        if chunk < MSG_PAGE_BYTES {
            for b in &mut ring[base + chunk..base + MSG_PAGE_BYTES] {
                *b = core::hint::black_box(0);
            }
        }
        rem = &rem[chunk..];
        page = (page + 1) % ring_pages;
    }
    Ok((start_page + pages) % ring_pages)
}

/// Reads `pages` contiguous logical pages from a wrap-around page-ring buffer into `out`.
pub fn read_ring_pages(
    ring: &[u8],
    ring_pages: u32,
    start_page: u32,
    pages: u32,
    out: &mut [u8],
) -> Result<usize, Error> {
    let total_bytes = (pages as usize)
        .checked_mul(MSG_PAGE_BYTES)
        .ok_or(Error::BadLength)?;
    if ring_pages == 0 || pages > ring_pages || out.len() < total_bytes {
        return Err(Error::BufferTooSmall);
    }
    let mut page = start_page % ring_pages;
    for i in 0..(pages as usize) {
        let src_base = (page as usize) * MSG_PAGE_BYTES;
        let dst_base = i * MSG_PAGE_BYTES;
        if src_base + MSG_PAGE_BYTES > ring.len() {
            return Err(Error::BufferTooSmall);
        }
        copy_bytes(
            &mut out[dst_base..dst_base + MSG_PAGE_BYTES],
            &ring[src_base..src_base + MSG_PAGE_BYTES],
        );
        page = (page + 1) % ring_pages;
    }
    Ok(total_bytes)
}

/// Packs an outbound RPC request into `cmdq_ring`, rings `NV_PGSP_QUEUE_HEAD(queue_id)`,
/// and advances `indices.tx_head`, `indices.next_seq`, and `indices.phase`.
#[allow(clippy::too_many_arguments)]
pub fn send_rpc(
    io: &mut impl RegisterIo,
    indices: &mut RingIndices,
    queue_id: u32,
    cmdq_ring: &mut [u8],
    scratch: &mut [u8],
    function: u32,
    payload: &[u8],
    gfid: u32,
) -> Result<u32, NvStatus> {
    let head_reg = cmdq_head_reg(queue_id).ok_or(NvStatus::INVALID_ARGUMENT)?;
    let tail_reg = NV_PGSP_CMDQ_TAIL_0 + queue_id * 8;
    let cmdq_tail = io.read32(tail_reg)?;
    let seq = indices.next_seq;
    let rpc = RpcHeader::request(function, payload.len() as u32, seq, gfid);
    let (total_len, elem_count) =
        pack_message(scratch, seq, &rpc, payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    if indices.tx_free_pages(cmdq_tail) < elem_count {
        return Err(NvStatus(0x1a)); // NV_ERR_INSUFFICIENT_RESOURCES
    }
    let new_head = write_ring_pages(
        cmdq_ring,
        indices.ring_pages,
        indices.tx_head,
        &scratch[..total_len],
    )
    .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    io.write32(head_reg, new_head)?;
    indices.tx_head = new_head;
    indices.next_seq = seq.wrapping_add(1);
    if let Some(next_phase) = indices.phase.advance(function) {
        indices.phase = next_phase;
    }
    Ok(seq)
}

/// Polls `NV_PGSP_MSGQ_HEAD(queue_id)`, reads and verifies the next incoming message from
/// `msgq_ring` into `scratch`, advances `NV_PGSP_MSGQ_TAIL(queue_id)`, and returns
/// `Some((seq_num, RpcHeader, payload_len))` where the payload resides in
/// `scratch[MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES .. MSG_ELEM_HEADER_BYTES + rpc.length]`.
pub fn recv_rpc(
    io: &mut impl RegisterIo,
    indices: &mut RingIndices,
    queue_id: u32,
    msgq_ring: &[u8],
    scratch: &mut [u8],
) -> Result<Option<(u32, RpcHeader, usize)>, NvStatus> {
    let head_reg = msgq_head_reg(queue_id).ok_or(NvStatus::INVALID_ARGUMENT)?;
    let tail_reg = NV_PGSP_MSGQ_TAIL_0 + queue_id * 8;
    let msgq_head = io.read32(head_reg)?;
    let pending = indices.rx_pending_pages(msgq_head);
    if pending == 0 {
        return Ok(None);
    }
    // Read first page to inspect `elem_count` at +0x28.
    read_ring_pages(msgq_ring, indices.ring_pages, indices.rx_tail, 1, scratch)
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    let elem_count =
        u32::from_le_bytes([scratch[0x28], scratch[0x29], scratch[0x2a], scratch[0x2b]]);
    if elem_count == 0 || elem_count > pending {
        return Err(NvStatus(0x2f));
    }
    if elem_count > 1 {
        read_ring_pages(
            msgq_ring,
            indices.ring_pages,
            indices.rx_tail,
            elem_count,
            scratch,
        )
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    }
    let frame_bytes = (elem_count as usize) * MSG_PAGE_BYTES;
    let (seq, rpc, payload) =
        unpack_message(&scratch[..frame_bytes]).map_err(|_| NvStatus(0x2f))?;
    let payload_len = payload.len();
    let new_tail = (indices.rx_tail + elem_count) % indices.ring_pages;
    io.write32(tail_reg, new_tail)?;
    indices.rx_tail = new_tail;
    if let Some(next_phase) = indices.phase.advance(rpc.function) {
        indices.phase = next_phase;
    }
    Ok(Some((seq, rpc, payload_len)))
}

/// 620.70.06 MCTP+NVDM outbound RPC send (`GspMsgQueueSendCommand` with `NVDM_TYPE_RM_RPC = 0x25`).
#[allow(clippy::too_many_arguments)]
pub fn send_rpc_620(
    io: &mut impl RegisterIo,
    indices: &mut RingIndices,
    queue_id: u32,
    cmdq_ring: &mut [u8],
    scratch: &mut [u8],
    function: u32,
    payload: &[u8],
    gfid: u32,
) -> Result<u32, NvStatus> {
    let head_reg = cmdq_head_reg(queue_id).ok_or(NvStatus::INVALID_ARGUMENT)?;
    let tail_reg = NV_PGSP_CMDQ_TAIL_0 + queue_id * 8;
    let cmdq_tail = io.read32(tail_reg)?;
    let seq = indices.next_seq;
    let rpc = RpcHeader::request(function, payload.len() as u32, seq, gfid);
    let (total_len, elem_count) =
        pack_message_620(scratch, NVDM_TYPE_RM_RPC, &rpc, payload, false, None)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    if indices.tx_free_pages(cmdq_tail) < elem_count {
        return Err(NvStatus(0x1a));
    }
    let new_head = write_ring_pages(
        cmdq_ring,
        indices.ring_pages,
        indices.tx_head,
        &scratch[..total_len],
    )
    .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    io.write32(head_reg, new_head)?;
    indices.tx_head = new_head;
    indices.next_seq = seq.wrapping_add(1);
    if let Some(next_phase) = indices.phase.advance(function) {
        indices.phase = next_phase;
    }
    Ok(seq)
}

/// 620.70.06 MCTP+NVDM inbound RPC receive (`GspMsgQueueReceiveStatus`).
///
/// Payload resides in `scratch[MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES .. MSG_ELEM_HDR_620_NO_ENC + rpc.length]`.
pub fn recv_rpc_620(
    io: &mut impl RegisterIo,
    indices: &mut RingIndices,
    queue_id: u32,
    msgq_ring: &[u8],
    scratch: &mut [u8],
) -> Result<Option<(u8, RpcHeader, usize)>, NvStatus> {
    let head_reg = msgq_head_reg(queue_id).ok_or(NvStatus::INVALID_ARGUMENT)?;
    let tail_reg = NV_PGSP_MSGQ_TAIL_0 + queue_id * 8;
    let msgq_head = io.read32(head_reg)?;
    let pending = indices.rx_pending_pages(msgq_head);
    if pending == 0 {
        return Ok(None);
    }
    read_ring_pages(msgq_ring, indices.ring_pages, indices.rx_tail, 1, scratch)
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    // 620.70.06: `mctpPayloadSize` at +0x04 determines element count.
    let mctp_size = u32::from_le_bytes([scratch[4], scratch[5], scratch[6], scratch[7]]) as usize;
    if mctp_size < MSG_ELEM_HDR_620_NO_ENC {
        return Err(NvStatus(0x2f));
    }
    let elem_count = mctp_size.div_ceil(MSG_PAGE_BYTES) as u32;
    if elem_count == 0 || elem_count > pending {
        return Err(NvStatus(0x2f));
    }
    if elem_count > 1 {
        read_ring_pages(
            msgq_ring,
            indices.ring_pages,
            indices.rx_tail,
            elem_count,
            scratch,
        )
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    }
    let frame_bytes = (elem_count as usize) * MSG_PAGE_BYTES;
    let (nvdm_type, rpc, payload) =
        unpack_message_620(&scratch[..frame_bytes], false).map_err(|_| NvStatus(0x2f))?;
    let payload_len = payload.len();
    let new_tail = (indices.rx_tail + elem_count) % indices.ring_pages;
    io.write32(tail_reg, new_tail)?;
    indices.rx_tail = new_tail;
    if let Some(next_phase) = indices.phase.advance(rpc.function) {
        indices.phase = next_phase;
    }
    Ok(Some((nvdm_type, rpc, payload_len)))
}

/// 620.70.06 fragmented RPC send using `CONTINUATION_RECORD` (`0x47`) over MCTP+NVDM.
#[allow(clippy::too_many_arguments)]
pub fn send_rpc_fragmented_620(
    io: &mut impl RegisterIo,
    indices: &mut RingIndices,
    queue_id: u32,
    cmdq_ring: &mut [u8],
    scratch: &mut [u8],
    function: u32,
    payload: &[u8],
    gfid: u32,
    max_rpc_bytes: usize,
) -> Result<(u32, u32), NvStatus> {
    let start_seq = indices.next_seq;
    let mut splitter = ContinuationSplitter::new(function, payload, start_seq, gfid, max_rpc_bytes)
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    let mut packets = 0u32;
    while let Some((hdr, chunk)) = splitter.next_chunk() {
        let _ = send_rpc_620(
            io,
            indices,
            queue_id,
            cmdq_ring,
            scratch,
            hdr.function,
            chunk,
            gfid,
        )?;
        packets += 1;
    }
    Ok((start_seq, packets))
}

/// Sends an arbitrarily large RPC payload by automatically fragmenting across a primary packet
/// and zero or more `CONTINUATION_RECORD` (`0x47`) packets, matching `_nv013893rm` `[A]`.
///
/// Returns `(first_sequence, packets_sent)`.
#[allow(clippy::too_many_arguments)]
pub fn send_rpc_fragmented(
    io: &mut impl RegisterIo,
    indices: &mut RingIndices,
    queue_id: u32,
    cmdq_ring: &mut [u8],
    scratch: &mut [u8],
    function: u32,
    payload: &[u8],
    gfid: u32,
    max_rpc_bytes: usize,
) -> Result<(u32, u32), NvStatus> {
    let start_seq = indices.next_seq;
    let mut splitter = ContinuationSplitter::new(function, payload, start_seq, gfid, max_rpc_bytes)
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    let mut packets = 0u32;
    while let Some((hdr, chunk)) = splitter.next_chunk() {
        let _ = send_rpc(
            io,
            indices,
            queue_id,
            cmdq_ring,
            scratch,
            hdr.function,
            chunk,
            gfid,
        )?;
        packets += 1;
    }
    Ok((start_seq, packets))
}

/// Receives and reassembles a primary RPC response followed by zero or more
/// `CONTINUATION_RECORD` (`0x47`) packets into `out_payload`, matching `_nv013893rm` `[A]`.
#[allow(clippy::too_many_arguments)]
pub fn recv_rpc_reassembled(
    io: &mut impl RegisterIo,
    indices: &mut RingIndices,
    queue_id: u32,
    msgq_ring: &[u8],
    scratch: &mut [u8],
    expected_func: u32,
    start_seq: u32,
    out_payload: &mut [u8],
) -> Result<(NvStatus, usize), NvStatus> {
    let mut asm = ContinuationAssembler::new(expected_func, start_seq, out_payload.len());
    while !asm.is_complete() {
        let Some((_, rpc, plen)) = recv_rpc(io, indices, queue_id, msgq_ring, scratch)? else {
            return Err(NvStatus(0x65)); // NV_ERR_TIMEOUT
        };
        let pstart = MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES;
        asm.push(&rpc, &scratch[pstart..pstart + plen], out_payload)
            .map_err(|_| NvStatus(0x25))?;
    }
    Ok((asm.primary_status(), asm.received_bytes()))
}

/// Result of [`wait_for_rm_init_done`] (`_nv041450rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InitDoneSummary {
    pub sequencer_cmds_executed: u32,
    pub nocat_records_seen: u32,
    pub last_nocat: Option<GspPostNocatRecord>,
}

/// Polls the GSP status queue for `GSP_INIT_DONE` (`0x1001`) matching `_nv041450rm`
/// (`kgspWaitForRmInitDone` `[A]`), dispatching any intervening `GSP_RUN_CPU_SEQUENCER` (`0x1002`)
/// and decoding any `GSP_POST_NOCAT_RECORD` (`0x1020`) events.
#[inline(never)]
pub fn wait_for_rm_init_done<H: SequencerHost>(
    host: &mut H,
    indices: &mut RingIndices,
    queue_id: u32,
    msgq_ring: &[u8],
    scratch: &mut [u8],
    max_polls: u32,
) -> Result<InitDoneSummary, NvStatus> {
    let mut sequencer_cmds_executed = 0u32;
    let mut nocat_records_seen = 0u32;
    let mut last_nocat = None;
    let polls = max_polls.max(1);
    for _ in 0..polls {
        match recv_rpc(host, indices, queue_id, msgq_ring, scratch)? {
            Some((_, rpc, plen)) => {
                let pstart = MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES;
                if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                    let ran =
                        dispatch_sequencer_event(host, &rpc, &scratch[pstart..pstart + plen])?;
                    sequencer_cmds_executed = sequencer_cmds_executed.saturating_add(ran);
                } else if rpc.function == event::GSP_POST_NOCAT_RECORD {
                    if let Ok(rec) = GspPostNocatRecord::decode(&scratch[pstart..pstart + plen]) {
                        last_nocat = Some(rec);
                    }
                    nocat_records_seen = nocat_records_seen.saturating_add(1);
                } else if rpc.function == event::GSP_INIT_DONE {
                    if rpc.rpc_result != 0 {
                        return Err(NvStatus(rpc.rpc_result));
                    }
                    return Ok(InitDoneSummary {
                        sequencer_cmds_executed,
                        nocat_records_seen,
                        last_nocat,
                    });
                }
            }
            None => host.delay_us(10),
        }
    }
    Err(NvStatus(0x65)) // NV_ERR_TIMEOUT
}

/// Dispatches an inbound `GSP_RUN_CPU_SEQUENCER` (`0x1002`) payload (`0x28`-byte
/// `rpc_run_cpu_sequencer_v17_00` header followed by packed `gsp_sequencer` command stream,
/// matching `_nv041260rm`) against `host`.
pub fn dispatch_sequencer_event(
    host: &mut impl SequencerHost,
    rpc: &RpcHeader,
    payload: &[u8],
) -> Result<u32, NvStatus> {
    if rpc.function != event::GSP_RUN_CPU_SEQUENCER {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    execute_rpc_sequencer(host, payload)
}

/// Configuration for [`prepare_gsp_boot`] / [`execute_gsp_boot`] / [`boot_gsp_rm`].
#[derive(Clone, Copy, Debug)]
pub struct GspBootConfig {
    pub abi: GspAbiVersion,
    pub boot_id: BootId,
    pub fb_size: u64,
    pub wpr_meta_dma: u64,
    pub radix3_elf_dma: u64,
    pub bootloader_dma: u64,
    pub bootloader_size: u64,
    pub signature_dma: u64,
    pub crash_report_dma: u64,
    pub crash_report_size: u32,
    pub ring_pages: u32,
    pub max_poll_iters: u32,
    pub confidential_compute: bool,
}

/// Validated pre-boot plan produced by [`prepare_gsp_boot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspBootPlan {
    pub profile: ChipProfile,
    pub fw_family: GspFirmwareChipFamily,
    pub radix3: GspRadix3Layout,
    pub fwimage_bytes: u64,
    pub signature_bytes: u64,
}

/// Result of a completed [`boot_gsp_rm`] handshake.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspBootOutcome {
    pub plan: GspBootPlan,
    pub indices: RingIndices,
    pub sequencer_cmds_executed: u32,
    pub init_done_received: bool,
}

/// Validates the GSP-RM ELF64 image (selected ABI version, `.fwimage`, per-chip
/// `.fwsignature_*`), computes [`GspRadix3Layout`], and writes the architecture-exact 256-byte
/// [`GspFwWprMeta`] into `wpr_meta_out`.
#[inline(never)]
pub fn prepare_gsp_boot(
    fw_bytes: &[u8],
    cfg: &GspBootConfig,
    wpr_meta_out: &mut GspFwWprMeta,
) -> Result<GspBootPlan, NvStatus> {
    let profile = cfg.boot_id.profile().ok_or(NvStatus::NOT_SUPPORTED)?;
    if !profile.family.uses_gsp_rm() || !profile.gsp_supported {
        return Err(NvStatus::NOT_SUPPORTED);
    }
    let fw_family = GspFirmwareChipFamily::from_boot_id(&cfg.boot_id);
    if fw_family == GspFirmwareChipFamily::Null {
        return Err(NvStatus::NOT_SUPPORTED);
    }
    let fw = GspFirmware::parse(fw_bytes).map_err(|_| NvStatus(0x25))?;
    if !fw.validate_version(expected_fw_version(cfg.abi)) {
        return Err(NvStatus(0x25)); // NV_ERR_INVALID_DATA
    }
    let fwimage = fw.fwimage().ok_or(NvStatus(0x25))?;
    let signature = fw
        .signature_for(&profile, cfg.confidential_compute)
        .ok_or(NvStatus(0x25))?;
    // The firmware page tables and executable bootloader have different contents.
    if cfg.radix3_elf_dma == cfg.bootloader_dma {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let fwimage_bytes = fwimage.len() as u64;
    let signature_bytes = signature.len() as u64;
    let radix3 = GspRadix3Layout::compute(fwimage_bytes).ok_or(NvStatus(0x5b))?;
    let params = crate::gpu::gsp_boot::wpr_params_for_profile(&profile, false);
    let gsp_fw_heap_size = calculate_wpr_heap_size(
        cfg.fb_size,
        0,
        params.heap_min_mb,
        params.heap_max_mb,
        u32::MAX,
        params.heap_extra_bytes,
        0,
    );

    *wpr_meta_out = match profile.family {
        ArchFamily::Turing | ArchFamily::Ampere | ArchFamily::Ada => {
            let inp = Tu102WprInputs {
                fb_size: cfg.fb_size,
                vga_workspace_offset: None,
                fb_cap_offset: None,
                top_reserved_size: 0,
                frts_size: params.frts_size,
                sysmem_addr_of_radix3_elf: cfg.radix3_elf_dma,
                size_of_radix3_elf: fwimage_bytes,
                sysmem_addr_of_bootloader: cfg.bootloader_dma,
                size_of_bootloader: cfg.bootloader_size,
                bootloader_code_offset: 0,
                bootloader_data_offset: 0,
                bootloader_manifest_offset: 0,
                sysmem_addr_of_signature: cfg.signature_dma,
                size_of_signature: signature_bytes,
                non_wpr_heap_size: params.non_wpr_heap_size,
                gsp_fw_heap_size,
                sysmem_addr_of_crash_report: cfg.crash_report_dma,
                size_of_crash_report: cfg.crash_report_size,
                vgpu_host: false,
                boost_clocks: false,
            };
            init_wpr_meta_tu102(&inp).ok_or(NvStatus(0x25))?
        }
        ArchFamily::Hopper
        | ArchFamily::Blackwell1
        | ArchFamily::Blackwell2
        | ArchFamily::Rubin => {
            let inp = Gh100WprInputs {
                pmu_reserved_size: params.pmu_reserved_size as u32,
                sysmem_addr_of_radix3_elf: cfg.radix3_elf_dma,
                size_of_radix3_elf: fwimage_bytes,
                sysmem_addr_of_bootloader: cfg.bootloader_dma,
                size_of_bootloader: cfg.bootloader_size,
                bootloader_code_offset: 0,
                bootloader_data_offset: 0,
                bootloader_manifest_offset: 0,
                sysmem_addr_of_signature: cfg.signature_dma,
                size_of_signature: signature_bytes,
                non_wpr_heap_size: params.non_wpr_heap_size,
                gsp_fw_heap_size,
                frts_size: params.frts_size,
                vf_partition_count: 0,
                sysmem_addr_of_crash_report: cfg.crash_report_dma,
                size_of_crash_report: cfg.crash_report_size,
                sriov_enabled: false,
            };
            if matches!(
                profile.family,
                ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin
            ) && profile.boot42_impl == 0xb
            {
                init_wpr_meta_gb10b(&inp)
            } else {
                init_wpr_meta_gh100(&inp)
            }
        }
        ArchFamily::Maxwell1 | ArchFamily::Maxwell2 | ArchFamily::Pascal | ArchFamily::Volta => {
            return Err(NvStatus::NOT_SUPPORTED);
        }
    };

    Ok(GspBootPlan {
        profile,
        fw_family,
        radix3,
        fwimage_bytes,
        signature_bytes,
    })
}

/// Executes the GSP-RM BAR0 boot handoff (`NV_PGSP_QUEUE_HEAD/TAIL`, `NV_PGSP_FALCON_MAILBOX0/1`),
/// sends initial boot RPCs (`GSP_SET_SYSTEM_INFO`, `SET_REGISTRY`), drives the
/// `GSP_RUN_CPU_SEQUENCER` (`0x1002`) + `GSP_INIT_DONE` (`0x1001`) handshake loop, and completes
/// `GET_GSP_STATIC_INFO` + `GSP_INIT_POST_OBJGPU` into `BootPhase::Ready`.
#[inline(never)]
pub fn execute_gsp_boot<H: SequencerHost>(
    host: &mut H,
    plan: GspBootPlan,
    cfg: &GspBootConfig,
    cmdq_ring: &mut [u8],
    msgq_ring: &mut [u8],
    scratch: &mut [u8],
) -> Result<GspBootOutcome, NvStatus> {
    if cfg.ring_pages < 2 || scratch.len() < MSG_PAGE_BYTES {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let mut indices = RingIndices::new(cfg.ring_pages);

    // 1. Reset CPU-owned queue pointers and execute architecture-exact RISC-V early bootstrap
    //    (TU10x/GA100 & GA10x/AD10x: MAILBOX0/1 + FALCON_OS; GH100/GB10x/GB20x: MAILBOX0/1 + BCR + CPUCTL).
    host.write32(NV_PGSP_QUEUE_HEAD_0, 0)?;
    host.write32(NV_PGSP_MSGQ_TAIL_0, 0)?;
    let boot_class =
        GspBootstrapClass::from_fw_family(plan.fw_family).ok_or(NvStatus::NOT_SUPPORTED)?;
    let boot_args = GspRiscvBootstrapArgs {
        class: boot_class,
        wpr_meta_dma: cfg.wpr_meta_dma,
        libos_args_dma: cfg.wpr_meta_dma,
        bootloader_dma: cfg.bootloader_dma,
        bootloader_code_offset: 0,
        bootloader_data_offset: 0,
        bootloader_manifest_offset: 0,
        os_version: 0,
        cc_scratch_val: 0,
    };
    bootstrap_riscv_os_early(host, &boot_args)?;

    // 2. Enqueue initial boot RPCs before GSP-RM completes early init.
    let sys_info = [0u8; 16];
    send_rpc(
        host,
        &mut indices,
        PRIMARY_QUEUE_ID,
        cmdq_ring,
        scratch,
        func::GSP_SET_SYSTEM_INFO,
        &sys_info,
        0,
    )?;
    let reg_payload = [0u8; 8];
    send_rpc(
        host,
        &mut indices,
        PRIMARY_QUEUE_ID,
        cmdq_ring,
        scratch,
        func::SET_REGISTRY,
        &reg_payload,
        0,
    )?;

    // 3. Poll status queue via `wait_for_rm_init_done` (`_nv041450rm`) for
    //    `GSP_RUN_CPU_SEQUENCER` (`0x1002`), `GSP_POST_NOCAT_RECORD` (`0x1020`), and `GSP_INIT_DONE` (`0x1001`).
    let summary = wait_for_rm_init_done(
        host,
        &mut indices,
        PRIMARY_QUEUE_ID,
        msgq_ring,
        scratch,
        cfg.max_poll_iters,
    )?;
    let sequencer_cmds_executed = summary.sequencer_cmds_executed;
    let init_done_received = true;
    if indices.phase != BootPhase::InitDoneReceived {
        return Err(NvStatus(0x65)); // NV_ERR_TIMEOUT
    }

    // 4. Complete post-init RPC handshake to reach BootPhase::Ready.
    send_rpc(
        host,
        &mut indices,
        PRIMARY_QUEUE_ID,
        cmdq_ring,
        scratch,
        func::GET_GSP_STATIC_INFO,
        &[],
        0,
    )?;
    send_rpc(
        host,
        &mut indices,
        PRIMARY_QUEUE_ID,
        cmdq_ring,
        scratch,
        func::GSP_INIT_POST_OBJGPU,
        &[],
        0,
    )?;
    if indices.phase != BootPhase::Ready {
        return Err(NvStatus(0x40)); // NV_ERR_INVALID_STATE
    }

    Ok(GspBootOutcome {
        plan,
        indices,
        sequencer_cmds_executed,
        init_done_received,
    })
}

/// GSP RPC `CONTINUATION_RECORD` function ID (`NV_VGPU_MSG_FUNCTION_CONTINUATION_RECORD = 0x47`,
/// REA `_nv013893rm`). Multi-element RPC replies larger than a single queue element are split
/// into an initial record followed by one or more `CONTINUATION_RECORD` chunks.
pub const GSP_FUNC_CONTINUATION_RECORD: u32 = 0x47;

/// Zero-allocation reassembler for fragmented GSP-RM RPC responses (`_nv013893rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspContinuationAssembler {
    pub expected_len: usize,
    pub written: usize,
    pub chunks: u32,
}

impl GspContinuationAssembler {
    pub const fn new(expected_len: usize) -> Self {
        Self {
            expected_len,
            written: 0,
            chunks: 0,
        }
    }

    /// Appends either the initial RPC payload or a `CONTINUATION_RECORD` (`0x47`) chunk into `out`.
    pub fn push_chunk(&mut self, chunk: &[u8], out: &mut [u8]) -> Result<bool, NvStatus> {
        let remaining = self.expected_len.saturating_sub(self.written);
        let take = chunk.len().min(remaining);
        if self.written + take > out.len() {
            return Err(NvStatus(0x03)); // NV_ERR_BUFFER_TOO_SMALL
        }
        out[self.written..self.written + take].copy_from_slice(&chunk[..take]);
        self.written += take;
        self.chunks += 1;
        Ok(self.written >= self.expected_len)
    }

    pub const fn is_complete(&self) -> bool {
        self.written >= self.expected_len
    }
}

/// Full end-to-end GSP-RM boot pipeline: validates ELF + ABI-scoped `.fwversion`, builds
/// `GspRadix3Layout` and architecture-exact `GspFwWprMeta`, writes BAR0 boot handoff registers,
/// runs the `GSP_RUN_CPU_SEQUENCER` + `GSP_INIT_DONE` RPC loop, and advances to `BootPhase::Ready`.
#[inline(never)]
pub fn boot_gsp_rm<H: SequencerHost>(
    host: &mut H,
    fw_bytes: &[u8],
    cfg: &GspBootConfig,
    wpr_meta_out: &mut GspFwWprMeta,
    cmdq_ring: &mut [u8],
    msgq_ring: &mut [u8],
    scratch: &mut [u8],
) -> Result<GspBootOutcome, NvStatus> {
    let plan = prepare_gsp_boot(fw_bytes, cfg, wpr_meta_out)?;
    execute_gsp_boot(host, plan, cfg, cmdq_ring, msgq_ring, scratch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::gsp_rpc::{
        func, RmControlHeader, MSG_ELEM_HEADER_BYTES, RM_CONTROL_HEADER_BYTES, RPC_HEADER_BYTES,
    };
    use crate::gpu::gsp_sequencer::opcode;
    extern crate std;
    use std::{collections::BTreeMap, vec};

    struct MockGspBar0 {
        regs: BTreeMap<u32, u32>,
        delays: u32,
    }

    impl MockGspBar0 {
        fn new() -> Self {
            Self {
                regs: BTreeMap::new(),
                delays: 0,
            }
        }
    }

    impl RegisterIo for MockGspBar0 {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(*self.regs.get(&offset).unwrap_or(&0))
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.regs.insert(offset, value);
            Ok(())
        }
    }

    impl SequencerHost for MockGspBar0 {
        fn delay_us(&mut self, us: u32) {
            self.delays += us;
        }
        fn store_reg(&mut self, _index: u32, _value: u32) -> Result<(), NvStatus> {
            Ok(())
        }
        fn core_op(&mut self, _op: u32) -> Result<(), NvStatus> {
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_gsp_to_cpu(
        io: &mut MockGspBar0,
        msgq_ring: &mut [u8],
        ring_pages: u32,
        gsp_head: &mut u32,
        seq: u32,
        function: u32,
        status: u32,
        payload: &[u8],
    ) {
        let mut frame = vec![0u8; MSG_PAGE_BYTES];
        let mut rpc = RpcHeader::request(function, payload.len() as u32, seq, 0);
        rpc.rpc_result = status;
        rpc.rpc_result_private = 0;
        let (len, _) = pack_message(&mut frame, seq, &rpc, payload).unwrap();
        *gsp_head = write_ring_pages(msgq_ring, ring_pages, *gsp_head, &frame[..len]).unwrap();
        io.regs.insert(msgq_head_reg(0).unwrap(), *gsp_head);
    }

    #[test]
    fn full_gsp_boot_sequencer_and_rm_control_roundtrip() {
        const RING_PAGES: u32 = 4;
        let mut io = MockGspBar0::new();
        let mut cmdq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];
        let mut msgq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];
        let mut scratch = vec![0u8; 2 * MSG_PAGE_BYTES];
        let mut idx = RingIndices::new(RING_PAGES);
        let mut gsp_msg_head = 0u32;

        // 1. Outbound GSP_SET_SYSTEM_INFO + SET_REGISTRY
        assert_eq!(idx.phase, BootPhase::Reset);
        send_rpc(
            &mut io,
            &mut idx,
            0,
            &mut cmdq,
            &mut scratch,
            func::GSP_SET_SYSTEM_INFO,
            &[0; 16],
            0,
        )
        .unwrap();
        assert_eq!(idx.phase, BootPhase::SystemInfoSent);
        assert_eq!(io.regs[&cmdq_head_reg(0).unwrap()], 1);

        send_rpc(
            &mut io,
            &mut idx,
            0,
            &mut cmdq,
            &mut scratch,
            func::SET_REGISTRY,
            &[0; 8],
            0,
        )
        .unwrap();
        assert_eq!(idx.phase, BootPhase::RegistrySent);
        assert_eq!(io.regs[&cmdq_head_reg(0).unwrap()], 2);
        // Simulate GSP consuming both commands
        io.regs.insert(NV_PGSP_CMDQ_TAIL_0, 2);

        // 2. Inbound GSP_RUN_CPU_SEQUENCER (`rpc_run_cpu_sequencer_v17_00`, 0x28 header + 3 dwords)
        // writing 0x110040 = 0xCAFEBABE
        let mut seq_payload = vec![0u8; 0x28 + 12];
        seq_payload[0..4].copy_from_slice(&4u32.to_le_bytes()); // bufferSizeDWord
        seq_payload[4..8].copy_from_slice(&3u32.to_le_bytes()); // cmdIndex (3 dwords)
        seq_payload[0x28..0x2c].copy_from_slice(&opcode::REG_WRITE.to_le_bytes());
        seq_payload[0x2c..0x30].copy_from_slice(&0x0011_0040u32.to_le_bytes());
        seq_payload[0x30..0x34].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
        push_gsp_to_cpu(
            &mut io,
            &mut msgq,
            RING_PAGES,
            &mut gsp_msg_head,
            0,
            event::GSP_RUN_CPU_SEQUENCER,
            0,
            &seq_payload,
        );

        let (_, rpc, plen) = recv_rpc(&mut io, &mut idx, 0, &msgq, &mut scratch)
            .unwrap()
            .unwrap();
        let pstart = MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES;
        let ran = dispatch_sequencer_event(&mut io, &rpc, &scratch[pstart..pstart + plen]).unwrap();
        assert_eq!(ran, 1);
        assert_eq!(io.regs[&0x0011_0040], 0xCAFE_BABE);

        // 3. Inbound GSP_INIT_DONE -> GET_GSP_STATIC_INFO -> GSP_INIT_POST_OBJGPU -> Ready
        push_gsp_to_cpu(
            &mut io,
            &mut msgq,
            RING_PAGES,
            &mut gsp_msg_head,
            1,
            event::GSP_INIT_DONE,
            0,
            &[],
        );
        recv_rpc(&mut io, &mut idx, 0, &msgq, &mut scratch)
            .unwrap()
            .unwrap();
        assert_eq!(idx.phase, BootPhase::InitDoneReceived);

        send_rpc(
            &mut io,
            &mut idx,
            0,
            &mut cmdq,
            &mut scratch,
            func::GET_GSP_STATIC_INFO,
            &[],
            0,
        )
        .unwrap();
        assert_eq!(idx.phase, BootPhase::StaticInfoReceived);
        io.regs.insert(NV_PGSP_CMDQ_TAIL_0, 3);

        // Wraps around ring page 3 -> 0!
        send_rpc(
            &mut io,
            &mut idx,
            0,
            &mut cmdq,
            &mut scratch,
            func::GSP_INIT_POST_OBJGPU,
            &[],
            0,
        )
        .unwrap();
        assert_eq!(idx.phase, BootPhase::Ready);
        assert_eq!(idx.tx_head, 0);
        io.regs.insert(NV_PGSP_CMDQ_TAIL_0, 0);

        // 4. Synchronous GSP_RM_CONTROL (0x4c) round-trip
        let mut ctrl_buf = [0u8; RM_CONTROL_HEADER_BYTES + 4];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x0001_0002,
            cmd: 0x2080_0101,
            status: 0,
            params_size: 4,
        }
        .encode(&[1, 2, 3, 4], &mut ctrl_buf)
        .unwrap();
        let seq = send_rpc(
            &mut io,
            &mut idx,
            0,
            &mut cmdq,
            &mut scratch,
            func::GSP_RM_CONTROL,
            &ctrl_buf,
            0,
        )
        .unwrap();
        assert_eq!(seq, 4);
        push_gsp_to_cpu(
            &mut io,
            &mut msgq,
            RING_PAGES,
            &mut gsp_msg_head,
            seq,
            func::GSP_RM_CONTROL,
            0,
            &ctrl_buf,
        );
        let (rseq, rrpc, _) = recv_rpc(&mut io, &mut idx, 0, &msgq, &mut scratch)
            .unwrap()
            .unwrap();
        assert_eq!(rseq, seq);
        assert_eq!(rrpc.status(), NvStatus::OK);
    }

    #[test]
    fn r620_boot_queues_match_stock_default_layout() {
        let base = 0x1234_0000;
        let mut pt = [0xff; R620BootQueues::PTE_BYTES];
        assert_eq!(R620BootQueues::write_page_table(base, &mut pt), Some(()));
        assert_eq!(pt.len(), 193 * 8);
        assert_eq!(&pt[..8], &base.to_le_bytes());
        assert_eq!(&pt[192 * 8..], &(base + 192 * 4096).to_le_bytes());
        let hdr = R620BootQueues::command_header();
        let fields: [u32; 5] =
            core::array::from_fn(|i| u32::from_le_bytes(hdr[i * 4..i * 4 + 4].try_into().unwrap()));
        assert_eq!(fields, [2, 0x40000, 4096, 63, 4096]);
        assert!(hdr[20..].iter().all(|&byte| byte == 0));
        let mut args = [0; 200];
        assert_eq!(
            R620BootQueues::write_cold_rm_args(
                base,
                true,
                7,
                0x9876_0000,
                Some((0x5678_0000, 0x312345)),
                &mut args
            ),
            Some(())
        );
        assert_eq!(&args[..8], b"GSP \xc8\x00\x00\x00");
        assert_eq!(&args[8..16], &2u64.to_le_bytes());
        assert_eq!(&args[24..32], &base.to_le_bytes());
        assert_eq!(&args[32..40], &0x1000u64.to_le_bytes());
        assert_eq!(&args[40..48], &0x41000u64.to_le_bytes());
        assert_eq!(&args[68..72], &193u32.to_le_bytes());
        assert_eq!(&args[100..104], &7u32.to_le_bytes());
        assert_eq!(&args[0x88..0x90], &0x9876_0000u64.to_le_bytes());
        assert_eq!(&args[0x90..0x98], &4096u64.to_le_bytes());
        assert_eq!(&args[0x98..0xa0], &0x5678_0000u64.to_le_bytes());
        assert_eq!(&args[0xa0..0xa8], &0x312345u64.to_le_bytes());
    }

    #[test]
    fn r620_links_published_status_header_and_uses_monotonic_queue_counters() {
        struct Registers {
            tx_tail: u32,
            rx_head: u32,
            writes: std::vec::Vec<(u32, u32)>,
        }
        impl RegisterIo for Registers {
            fn read32(&mut self, address: u32) -> Result<u32, NvStatus> {
                match address {
                    0x110c04 => Ok(self.tx_tail),
                    0x110c80 => Ok(self.rx_head),
                    _ => panic!("unexpected queue register {address:#x}"),
                }
            }
            fn write32(&mut self, address: u32, value: u32) -> Result<(), NvStatus> {
                self.writes.push((address, value));
                Ok(())
            }
        }
        let mut regs = Registers {
            tx_tail: 0,
            rx_head: 0,
            writes: std::vec::Vec::new(),
        };
        assert!(matches!(
            R620LinkedQueues::link(&mut regs, |_, _| Ok(()), || false),
            Err(NvStatus(0x65))
        ));
        assert!(regs.writes.is_empty());

        let mut attempts = 0;
        let mut queues = R620LinkedQueues::link(
            &mut regs,
            |offset, header| {
                assert_eq!(offset, 0x41000);
                attempts += 1;
                if attempts > 1 {
                    for (out, value) in header
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip([2u32, 0x80000, 4096, 127, 4096])
                    {
                        *out = value.to_le_bytes();
                    }
                }
                Ok(())
            },
            || true,
        )
        .unwrap();
        assert_eq!(attempts, 2);
        assert_eq!(regs.writes, [(0x110c84, 0)]);

        assert_eq!(queues.command_free(&mut regs), Ok(63));
        assert_eq!(queues.command_slot(62), Some(0x40000));
        queues.submit(&mut regs, 63).unwrap();
        assert_eq!(queues.command_free(&mut regs), Ok(0));
        regs.tx_tail = 63;
        assert_eq!(queues.command_free(&mut regs), Ok(63));
        assert_eq!(queues.command_slot(0), Some(0x2000));
        queues.submit(&mut regs, 1).unwrap();

        regs.rx_head = 127;
        assert_eq!(queues.status_pending(&mut regs), Ok(127));
        assert_eq!(queues.status_slot(126), Some(0xc0000));
        queues.consume(&mut regs, 127).unwrap();
        regs.rx_head = 128;
        assert_eq!(queues.status_pending(&mut regs), Ok(1));
        assert_eq!(queues.status_slot(0), Some(0x42000));
        queues.consume(&mut regs, 1).unwrap();
        assert_eq!(
            regs.writes,
            [
                (0x110c84, 0),
                (0x110c00, 63),
                (0x110c00, 64),
                (0x110c84, 127),
                (0x110c84, 128),
            ]
        );
    }

    #[test]
    fn r620_gsp_init_exchanges_gmcapi_on_the_linked_queues() {
        use super::super::gsp_rpc::{gmcapi_cmd, pack_gmcapi_620, unpack_gmcapi_620, GmcApiHeader};
        struct Dma(std::vec::Vec<u8>);
        impl R620QueueMemory for Dma {
            fn read(&mut self, off: usize, dst: &mut [u8]) -> Result<(), NvStatus> {
                dst.copy_from_slice(&self.0[off..off + dst.len()]);
                Ok(())
            }
            fn write(&mut self, off: usize, src: &[u8]) -> Result<(), NvStatus> {
                self.0[off..off + src.len()].copy_from_slice(src);
                Ok(())
            }
        }
        struct Registers {
            commanded: bool,
            received: u32,
        }
        impl RegisterIo for Registers {
            fn read32(&mut self, off: u32) -> Result<u32, NvStatus> {
                match off {
                    0x110c04 => Ok(0),
                    0x110c80 => {
                        assert!(self.commanded);
                        Ok(2)
                    }
                    _ => panic!("unexpected read {off:#x}"),
                }
            }
            fn write32(&mut self, off: u32, value: u32) -> Result<(), NvStatus> {
                match off {
                    0x110c00 => {
                        assert_eq!(value, 1);
                        self.commanded = true;
                    }
                    0x110c84 => self.received = value,
                    _ => panic!("unexpected write {off:#x}"),
                }
                Ok(())
            }
        }
        let mut regs = Registers {
            commanded: false,
            received: 0,
        };
        let mut dma = Dma(vec![0; R620BootQueues::DMA_BYTES]);
        let mut queue = R620LinkedQueues::link(
            &mut regs,
            |offset, header| {
                assert_eq!(offset, 0x41000);
                for (out, value) in header
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip([2u32, 0x80000, 4096, 127, 4096])
                {
                    *out = value.to_le_bytes();
                }
                Ok(())
            },
            || false,
        )
        .unwrap();
        let sequence = 0x12_3456_789a;
        let system = [0x42; 16];
        let mut response = vec![0; 4096 + 16];
        response[..8].copy_from_slice(&0x1_2000_1010u64.to_le_bytes());
        response[8..16].copy_from_slice(&0x2_0000_0000u64.to_le_bytes());
        // A valid unknown ARRAY8 record makes the static info span two slots.
        response[16..24].copy_from_slice(&0xff8_3000_ffffu64.to_le_bytes());
        response[24..].fill(0xb7);
        pack_gmcapi_620(
            &mut dma.0[0x42000..],
            GmcApiHeader::response(gmcapi_cmd::GSP_INIT, response.len() as u32, sequence, 0),
            &response,
        )
        .unwrap();
        let mut scratch = vec![0; 16 * 4096];
        assert_eq!(
            queue.init_rpc(
                &mut regs,
                &mut dma,
                &mut scratch,
                &system,
                sequence,
                || { false },
                |_, _| panic!("unexpected callback"),
                |_, _| panic!("unexpected hs binary")
            ),
            Ok(response.len()),
        );
        assert_eq!(&scratch[..response.len()], &response);
        let static_info =
            super::super::gsp_info::R620StaticInfo::decode(&scratch[..response.len()]).unwrap();
        assert_eq!(static_info.framebuffer_bytes, Some(0x2_0000_0000));
        let request_words: [u32; 11] = core::array::from_fn(|index| {
            let off = 0x2000 + index * 4;
            u32::from_le_bytes(dma.0[off..off + 4].try_into().unwrap())
        });
        assert_eq!(
            request_words,
            [
                0x4d43_5450,
                80,
                0xc000_0001,
                0x2610_de7e,
                56,
                0,
                0x0001_0001,
                16,
                0x3456_789a,
                0x12,
                49152,
            ]
        );
        let (header, data) = unpack_gmcapi_620(&dma.0[0x2000..]).unwrap();
        assert_eq!(
            header,
            GmcApiHeader::request(gmcapi_cmd::GSP_INIT, 16, sequence, 49152)
        );
        assert_eq!(data, &system);
        assert_eq!(regs.received, 2);
        assert_eq!(
            &dma.0[0x42000..0x42004],
            &super::super::gsp_rpc::MCTP_MAGIC_SEEN.to_le_bytes()
        );

        // Each bootup event in slot 0 is drained before the reply in slot 1.
        for function in [
            super::super::gsp_rpc::event::UCODE_LIBOS_PRINT,
            super::super::gsp_rpc::event::GSP_LOCKDOWN_NOTICE,
            super::super::gsp_rpc::event::GSP_POST_NOCAT_RECORD,
            super::super::gsp_rpc::event::OS_ERROR_LOG,
            super::super::gsp_rpc::event::PFM_REQ_HNDLR_STATE_SYNC_CALLBACK,
        ] {
            regs.commanded = false;
            dma.0[0x42000..0x44000 + 4096 * 2].fill(0);
            let event_header = RpcHeader::request(function, 8, 0, 0);
            super::super::gsp_rpc::pack_message_620(
                &mut dma.0[0x42000..],
                NVDM_TYPE_RM_RPC,
                &event_header,
                &[0; 8],
                false,
                None,
            )
            .unwrap();
            pack_gmcapi_620(
                &mut dma.0[0x43000..],
                GmcApiHeader::response(gmcapi_cmd::GSP_INIT, 16, sequence, 0),
                &[7; 16],
            )
            .unwrap();
            let mut queue = R620LinkedQueues::link(
                &mut regs,
                |_, header| {
                    for (out, value) in header
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip([2u32, 0x80000, 4096, 127, 4096])
                    {
                        *out = value.to_le_bytes();
                    }
                    Ok(())
                },
                || false,
            )
            .unwrap();
            assert_eq!(
                queue.init_rpc(
                    &mut regs,
                    &mut dma,
                    &mut scratch,
                    &system,
                    sequence,
                    || true,
                    |_, _| panic!("event must be drained silently"),
                    |_, _| panic!("unexpected hs binary")
                ),
                Ok(16),
            );
            assert_eq!(&scratch[..16], &[7; 16]);
        }

        // Any other RM event is reported and fails.
        regs.commanded = false;
        let other = RpcHeader::request(super::super::gsp_rpc::event::POST_EVENT, 8, 0, 0);
        super::super::gsp_rpc::pack_message_620(
            &mut dma.0[0x42000..],
            NVDM_TYPE_RM_RPC,
            &other,
            &[0; 8],
            false,
            None,
        )
        .unwrap();
        let mut queue = R620LinkedQueues::link(
            &mut regs,
            |_, header| {
                for (out, value) in header
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip([2u32, 0x80000, 4096, 127, 4096])
                {
                    *out = value.to_le_bytes();
                }
                Ok(())
            },
            || false,
        )
        .unwrap();
        let mut seen = None;
        assert_eq!(
            queue.init_rpc(
                &mut regs,
                &mut dma,
                &mut scratch,
                &system,
                sequence,
                || false,
                |kind, id| seen = Some((kind, id)),
                |_, _| Err(NvStatus::NOT_SUPPORTED),
            ),
            Err(NvStatus::NOT_SUPPORTED),
        );
        assert_eq!(
            seen,
            Some((
                NVDM_TYPE_RM_RPC as u32,
                super::super::gsp_rpc::event::POST_EVENT
            ))
        );
        // Restore slot 0 so the callback scenario starts from a clean slot.
        dma.0[0x42000..0x43000].fill(0);

        // A host callback request before the GSP_INIT reply is reported, not acked.
        regs.commanded = false;
        pack_gmcapi_620(
            &mut dma.0[0x42000..],
            GmcApiHeader::request(gmcapi_cmd::EXEC_HS_BINARY, 80, 7, 0),
            &[0x5a; 80],
        )
        .unwrap();
        let mut queue = R620LinkedQueues::link(
            &mut regs,
            |_, header| {
                for (out, value) in header
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip([2u32, 0x80000, 4096, 127, 4096])
                {
                    *out = value.to_le_bytes();
                }
                Ok(())
            },
            || false,
        )
        .unwrap();
        let mut seen = None;
        let mut payload_len = 0;
        assert_eq!(
            queue.init_rpc(
                &mut regs,
                &mut dma,
                &mut scratch,
                &system,
                sequence,
                || false,
                |kind, id| { seen = Some((kind, id)) },
                |_, payload| {
                    payload_len = payload.len();
                    Err(NvStatus(0x42))
                }
            ),
            Err(NvStatus(0x42)),
        );
        assert_eq!(payload_len, 80);
        assert_eq!(seen, None);
    }

    #[test]
    fn r620_unload_wait_logs_every_message_and_fails_only_on_host_requests() {
        use super::super::gsp_rpc::{event, gmcapi_cmd, pack_gmcapi_620, GmcApiHeader};
        struct Dma(std::vec::Vec<u8>);
        impl R620QueueMemory for Dma {
            fn read(&mut self, off: usize, dst: &mut [u8]) -> Result<(), NvStatus> {
                dst.copy_from_slice(&self.0[off..off + dst.len()]);
                Ok(())
            }
            fn write(&mut self, off: usize, src: &[u8]) -> Result<(), NvStatus> {
                self.0[off..off + src.len()].copy_from_slice(src);
                Ok(())
            }
        }
        struct Registers {
            published: u32,
            consumed: u32,
        }
        impl RegisterIo for Registers {
            fn read32(&mut self, off: u32) -> Result<u32, NvStatus> {
                match off {
                    0x110c04 => Ok(0),
                    0x110c80 => Ok(self.published),
                    _ => panic!("unexpected read {off:#x}"),
                }
            }
            fn write32(&mut self, off: u32, value: u32) -> Result<(), NvStatus> {
                match off {
                    0x110c84 => self.consumed = value,
                    _ => panic!("unexpected write {off:#x}"),
                }
                Ok(())
            }
        }
        let mut regs = Registers {
            published: 0,
            consumed: 0,
        };
        let mut dma = Dma(vec![0; R620BootQueues::DMA_BYTES]);
        let mut queue = R620LinkedQueues::link(
            &mut regs,
            |_, header| {
                for (out, value) in header
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip([2u32, 0x80000, 4096, 127, 4096])
                {
                    *out = value.to_le_bytes();
                }
                Ok(())
            },
            || false,
        )
        .unwrap();
        // One message per 4 KiB status slot from 0x42000: RM events the bootup shortlist
        // does not contain, a GSP -> CPU notification, a stale GMCAPI response, and last
        // a request for the host to run an HS binary.
        for (slot, function) in [event::POST_EVENT, event::OS_ERROR_LOG]
            .into_iter()
            .enumerate()
        {
            super::super::gsp_rpc::pack_message_620(
                &mut dma.0[0x42000 + slot * 0x1000..],
                NVDM_TYPE_RM_RPC,
                &RpcHeader::request(function, 8, 0, 0),
                &[0; 8],
                false,
                None,
            )
            .unwrap();
        }
        pack_gmcapi_620(
            &mut dma.0[0x44000..],
            GmcApiHeader::request(gmcapi_cmd::GSP_RESUME_DONE, 8, 3, 0),
            &[0; 8],
        )
        .unwrap();
        pack_gmcapi_620(
            &mut dma.0[0x45000..],
            GmcApiHeader::response(gmcapi_cmd::GSP_INIT, 8, 4, 0),
            &[0; 8],
        )
        .unwrap();
        pack_gmcapi_620(
            &mut dma.0[0x46000..],
            GmcApiHeader::request(gmcapi_cmd::EXEC_HS_BINARY, 80, 5, 0),
            &[0x5a; 80],
        )
        .unwrap();
        regs.published = 5;
        let mut frame = vec![0; 16 * 4096];
        let mut seen = std::vec::Vec::new();
        let mut log = |incoming: &R620Incoming<'_>, disposition| {
            seen.push((
                match incoming {
                    R620Incoming::Rm(header, _) => header.function,
                    R620Incoming::Gmc(header, _) => 0x8000_0000 | header.command_id(),
                },
                disposition,
            ))
        };
        for _ in 0..4 {
            assert_eq!(
                queue.service_unload_message(&mut regs, &mut dma, &mut frame, &mut log),
                Ok(())
            );
        }
        assert_eq!(
            queue.service_unload_message(&mut regs, &mut dma, &mut frame, &mut log),
            Err(NvStatus::NOT_SUPPORTED)
        );
        use R620UnloadMessage::{Log, NeedsHost};
        assert_eq!(
            seen,
            [
                (event::POST_EVENT, Log),
                (event::OS_ERROR_LOG, Log),
                (0x8000_0000 | gmcapi_cmd::GSP_RESUME_DONE, Log),
                (0x8000_0000 | gmcapi_cmd::GSP_INIT, Log),
                (0x8000_0000 | gmcapi_cmd::EXEC_HS_BINARY, NeedsHost),
            ]
        );
        // Every message was consumed, the refused request too.
        assert_eq!(regs.consumed, 5);
        // Nothing pending: one poll that succeeds and reports nothing.
        assert_eq!(
            queue.service_unload_message(&mut regs, &mut dma, &mut frame, |_, _| {
                panic!("nothing is pending")
            }),
            Ok(())
        );
        // EXEC_GENERIC_BOOTLOADER is the other GSP -> CPU command that runs firmware.
        let header = GmcApiHeader::request(gmcapi_cmd::EXEC_GENERIC_BOOTLOADER, 8, 6, 0);
        assert_eq!(
            r620_unload_message(&R620Incoming::Gmc(header, &[])),
            NeedsHost
        );
        let response = GmcApiHeader::response(gmcapi_cmd::EXEC_HS_BINARY, 0, 6, 0);
        assert_eq!(r620_unload_message(&R620Incoming::Gmc(response, &[])), Log);
    }

    fn build_sim_gsp_elf(
        version: &[u8],
        sig_section: &str,
        fwimage_len: usize,
    ) -> std::vec::Vec<u8> {
        let fwimage = vec![0x5au8; fwimage_len];
        let sig = [0xa5u8; 64];
        let mut shstrtab = std::vec::Vec::new();
        shstrtab.push(0);
        let off_name_img = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".fwimage\0");
        let off_name_ver = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".fwversion\0");
        let off_name_sig = shstrtab.len() as u32;
        shstrtab.extend_from_slice(sig_section.as_bytes());
        shstrtab.push(0);
        let off_name_str = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".shstrtab\0");

        let mut buf = vec![0u8; 64];
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[6] = 1;

        let off_img = buf.len();
        buf.extend_from_slice(&fwimage);
        let off_ver = buf.len();
        buf.extend_from_slice(version);
        let off_sig = buf.len();
        buf.extend_from_slice(&sig);
        let off_str = buf.len();
        buf.extend_from_slice(&shstrtab);

        let shoff = buf.len();
        buf[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
        buf[58..60].copy_from_slice(&64u16.to_le_bytes());
        buf[60..62].copy_from_slice(&5u16.to_le_bytes());
        buf[62..64].copy_from_slice(&4u16.to_le_bytes());

        let push_shdr =
            |buf: &mut std::vec::Vec<u8>, name_off: u32, sh_type: u32, off: usize, sz: usize| {
                let mut h = [0u8; 64];
                h[0..4].copy_from_slice(&name_off.to_le_bytes());
                h[4..8].copy_from_slice(&sh_type.to_le_bytes());
                h[24..32].copy_from_slice(&(off as u64).to_le_bytes());
                h[32..40].copy_from_slice(&(sz as u64).to_le_bytes());
                buf.extend_from_slice(&h);
            };
        push_shdr(&mut buf, 0, 0, 0, 0);
        push_shdr(&mut buf, off_name_img, 1, off_img, fwimage.len());
        push_shdr(&mut buf, off_name_ver, 1, off_ver, version.len());
        push_shdr(&mut buf, off_name_sig, 1, off_sig, sig.len());
        push_shdr(&mut buf, off_name_str, 3, off_str, shstrtab.len());
        buf
    }

    fn run_arch_boot_and_rm_control_loopback(
        pmc_boot_0: u32,
        pmc_boot_42: u32,
        expected_fw_file: &str,
        sig_section: &str,
        expected_vga_ws: u64,
        fb_size: u64,
    ) {
        const RING_PAGES: u32 = 8;
        let boot_id = BootId::from_pmc_boot(pmc_boot_0, pmc_boot_42);
        let fw_family = GspFirmwareChipFamily::from_boot_id(&boot_id);
        assert_eq!(
            crate::gpu::gsp_image::firmware_filename(fw_family),
            Some(expected_fw_file)
        );
        let elf = build_sim_gsp_elf(b"580.178.04\0", sig_section, 0x1_0000);
        let mut io = MockGspBar0::new();
        let mut cmdq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];
        let mut msgq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];
        let mut scratch = vec![0u8; 2 * MSG_PAGE_BYTES];
        let mut wpr_meta = GspFwWprMeta::zeroed();
        let mut gsp_msg_head = 0u32;

        // Pre-load GSP->CPU message queue with GSP_RUN_CPU_SEQUENCER + GSP_INIT_DONE
        // (simulating GSP firmware responding once boot handoff completes).
        let mut seq_payload = vec![0u8; 0x28 + 28];
        seq_payload[0..4].copy_from_slice(&8u32.to_le_bytes()); // bufferSizeDWord
        seq_payload[4..8].copy_from_slice(&7u32.to_le_bytes()); // cmdIndex (3 + 4 dwords)
                                                                // REG_WRITE 0x110080 = 0x1234_00ff
        seq_payload[0x28..0x2c].copy_from_slice(&opcode::REG_WRITE.to_le_bytes());
        seq_payload[0x2c..0x30].copy_from_slice(&0x0011_0080u32.to_le_bytes());
        seq_payload[0x30..0x34].copy_from_slice(&0x1234_00ffu32.to_le_bytes());
        // REG_MODIFY 0x110080 mask=0xff val=0x5a -> 0x1234_005a
        seq_payload[0x34..0x38].copy_from_slice(&opcode::REG_MODIFY.to_le_bytes());
        seq_payload[0x38..0x3c].copy_from_slice(&0x0011_0080u32.to_le_bytes());
        seq_payload[0x3c..0x40].copy_from_slice(&0x0000_00ffu32.to_le_bytes());
        seq_payload[0x40..0x44].copy_from_slice(&0x0000_005au32.to_le_bytes());

        push_gsp_to_cpu(
            &mut io,
            &mut msgq,
            RING_PAGES,
            &mut gsp_msg_head,
            0,
            event::GSP_RUN_CPU_SEQUENCER,
            0,
            &seq_payload,
        );
        push_gsp_to_cpu(
            &mut io,
            &mut msgq,
            RING_PAGES,
            &mut gsp_msg_head,
            1,
            event::GSP_INIT_DONE,
            0,
            &[],
        );

        let wpr_dma = 0x0000_0001_2345_6000u64;
        let cfg = GspBootConfig {
            abi: GspAbiVersion::R580,
            boot_id,
            fb_size,
            wpr_meta_dma: wpr_dma,
            radix3_elf_dma: 0x0000_0002_0000_0000,
            bootloader_dma: 0x0000_0002_1000_0000,
            bootloader_size: 0x1_0000,
            signature_dma: 0x0000_0002_2000_0000,
            crash_report_dma: 0x0000_0002_3000_0000,
            crash_report_size: 0x4000,
            ring_pages: RING_PAGES,
            max_poll_iters: 16,
            confidential_compute: false,
        };

        let mut outcome = boot_gsp_rm(
            &mut io,
            &elf,
            &cfg,
            &mut wpr_meta,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
        )
        .expect("boot_gsp_rm must succeed");

        assert_eq!(wpr_meta.magic, crate::gpu::gsp_boot::GSP_FW_WPR_META_MAGIC);
        assert_eq!(wpr_meta.revision, 1);
        assert_eq!(wpr_meta.vga_workspace_size, expected_vga_ws);
        assert_eq!(io.regs[&NV_PGSP_FALCON_MAILBOX0], wpr_dma as u32);
        assert_eq!(io.regs[&NV_PGSP_FALCON_MAILBOX1], (wpr_dma >> 32) as u32);
        assert_eq!(io.regs[&0x0011_0080], 0x1234_005a);
        assert_eq!(outcome.sequencer_cmds_executed, 2);
        assert!(outcome.init_done_received);
        assert_eq!(outcome.indices.phase, BootPhase::Ready);
        assert_eq!(outcome.plan.radix3.num_pages, 16);
        let parsed = GspFirmware::parse(&elf).unwrap();
        let image = parsed.fwimage().unwrap();
        let radix3 = outcome.plan.radix3;
        let mut dma = vec![0xff; radix3.pt_bytes as usize + image.len()];
        let dma_len = dma.len();
        let base = wpr_meta.sysmem_addr_of_radix3_elf;
        assert_eq!(radix3.write_firmware(base, image, &mut dma), Some(dma_len));
        let entry_at =
            |offset: usize| u64::from_le_bytes(dma[offset..offset + 8].try_into().unwrap());
        assert_eq!(entry_at(0), base + 0x1000);
        assert_eq!(entry_at(0x1000), base + 0x2000);
        assert_eq!(entry_at(0x2000), base + radix3.pt_bytes);
        assert_eq!(&dma[radix3.pt_bytes as usize..], image);

        // Synchronous GSP_RM_CONTROL loopback after reaching BootPhase::Ready
        io.regs.insert(NV_PGSP_CMDQ_TAIL_0, outcome.indices.tx_head);
        let mut ctrl_buf = [0u8; RM_CONTROL_HEADER_BYTES + 8];
        let payload_in = [0xde, 0xad, 0xbe, 0xef, 1, 2, 3, 4];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x0002_0001,
            cmd: 0x2080_1701,
            status: 0,
            params_size: 8,
        }
        .encode(&payload_in, &mut ctrl_buf)
        .unwrap();
        let seq = send_rpc(
            &mut io,
            &mut outcome.indices,
            0,
            &mut cmdq,
            &mut scratch,
            func::GSP_RM_CONTROL,
            &ctrl_buf,
            0,
        )
        .unwrap();
        push_gsp_to_cpu(
            &mut io,
            &mut msgq,
            RING_PAGES,
            &mut gsp_msg_head,
            seq,
            func::GSP_RM_CONTROL,
            0,
            &ctrl_buf,
        );
        let (rseq, rrpc, plen) = recv_rpc(&mut io, &mut outcome.indices, 0, &msgq, &mut scratch)
            .unwrap()
            .unwrap();
        assert_eq!(rseq, seq);
        assert_eq!(rrpc.function, func::GSP_RM_CONTROL);
        assert_eq!(rrpc.status(), NvStatus::OK);
        let pstart = MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES;
        let (dec_hdr, dec_params) =
            RmControlHeader::decode(&scratch[pstart..pstart + plen]).unwrap();
        assert_eq!(dec_hdr.cmd, 0x2080_1701);
        assert_eq!(dec_params, &payload_in);
    }

    #[test]
    fn simulated_turing_ampere_ada_hopper_blackwell_boot_gsp_rm_and_rm_control() {
        // Turing TU102 (arch 0x16, impl 0x2) -> gsp_tu10x.bin, 1 MiB VGA workspace
        run_arch_boot_and_rm_control_loopback(
            0x1620_00a1,
            0x1620_0000,
            "nvidia/580.178.04/gsp_tu10x.bin",
            ".fwsignature_tu10x",
            0x10_0000,
            16 << 30,
        );
        // Ampere GA102 (arch 0x17, impl 0x2) -> gsp_ga10x.bin, 1 MiB VGA workspace
        run_arch_boot_and_rm_control_loopback(
            0x1720_00a1,
            0x1720_0000,
            "nvidia/580.178.04/gsp_ga10x.bin",
            ".fwsignature_ga10x",
            0x10_0000,
            24 << 30,
        );
        // Ada AD102 (arch 0x19, impl 0x2) -> gsp_ga10x.bin, 1 MiB VGA workspace
        run_arch_boot_and_rm_control_loopback(
            0x1920_00a1,
            0x1920_0000,
            "nvidia/580.178.04/gsp_ga10x.bin",
            ".fwsignature_ad10x",
            0x10_0000,
            24 << 30,
        );
        // Hopper GH100 (arch 0x18, impl 0x0) -> gsp_ga10x.bin, 128 KiB VGA workspace
        run_arch_boot_and_rm_control_loopback(
            0x1800_00a1,
            0x1800_0000,
            "nvidia/580.178.04/gsp_ga10x.bin",
            ".fwsignature_gh100",
            0x2_0000,
            80 << 30,
        );
        // Blackwell GB100 (arch 0x1a, impl 0x0) -> gsp_ga10x.bin, 128 KiB VGA workspace
        run_arch_boot_and_rm_control_loopback(
            0x1a00_00a1,
            0x1a00_0000,
            "nvidia/580.178.04/gsp_ga10x.bin",
            ".fwsignature_gb10x",
            0x2_0000,
            96 << 30,
        );
        // Blackwell GB202 (arch 0x1b, impl 0x2) -> gsp_ga10x.bin, 128 KiB VGA workspace
        run_arch_boot_and_rm_control_loopback(
            0x1b20_00a1,
            0x1b20_0000,
            "nvidia/580.178.04/gsp_ga10x.bin",
            ".fwsignature_gb20x",
            0x2_0000,
            32 << 30,
        );
        // Blackwell SoC GB20B (arch 0x1b, impl 0xb) -> gsp_ga10x.bin, 0 VGA workspace (`_nv041390rm`)
        run_arch_boot_and_rm_control_loopback(
            0x1bb0_00a1,
            0x1bb0_0000,
            "nvidia/580.178.04/gsp_ga10x.bin",
            ".fwsignature_gb20x",
            0,
            32 << 30,
        );
    }

    #[test]
    fn boot_gsp_rm_rejects_pre_gsp_wrong_version_and_timeout() {
        let mut io = MockGspBar0::new();
        let mut cmdq = vec![0u8; 4 * MSG_PAGE_BYTES];
        let mut msgq = vec![0u8; 4 * MSG_PAGE_BYTES];
        let mut scratch = vec![0u8; 2 * MSG_PAGE_BYTES];
        let mut wpr_meta = GspFwWprMeta::zeroed();
        let elf_ok = build_sim_gsp_elf(b"580.178.04\0", ".fwsignature_tu10x", 0x4000);
        let elf_bad_ver = build_sim_gsp_elf(b"550.000.00\0", ".fwsignature_tu10x", 0x4000);

        // Pre-GSP Volta GV100 rejected with NOT_SUPPORTED
        let gv100_cfg = GspBootConfig {
            abi: GspAbiVersion::R580,
            boot_id: BootId::from_pmc_boot(0x1400_00a1, 0x1401_0000),
            fb_size: 16 << 30,
            wpr_meta_dma: 0x1000_0000,
            radix3_elf_dma: 0x2000_0000,
            bootloader_dma: 0x2100_0000,
            bootloader_size: 0x1_0000,
            signature_dma: 0x2200_0000,
            crash_report_dma: 0x2300_0000,
            crash_report_size: 0x4000,
            ring_pages: 4,
            max_poll_iters: 4,
            confidential_compute: false,
        };
        assert_eq!(
            boot_gsp_rm(
                &mut io,
                &elf_ok,
                &gv100_cfg,
                &mut wpr_meta,
                &mut cmdq,
                &mut msgq,
                &mut scratch
            ),
            Err(NvStatus::NOT_SUPPORTED)
        );

        let ada_r620_cfg = GspBootConfig {
            abi: GspAbiVersion::R620,
            boot_id: BootId::from_pmc_boot(0x1970_00a1, 0x1970_0000),
            ..gv100_cfg
        };
        let elf_r620 = build_sim_gsp_elf(b"620.70.06\0", ".fwsignature_ad10x", 0x4000);
        assert!(prepare_gsp_boot(&elf_r620, &ada_r620_cfg, &mut wpr_meta).is_ok());
        let wrong_abi = GspBootConfig {
            abi: GspAbiVersion::R580,
            ..ada_r620_cfg
        };
        assert_eq!(
            prepare_gsp_boot(&elf_r620, &wrong_abi, &mut wpr_meta),
            Err(NvStatus(0x25))
        );
        let aliased_bootloader = GspBootConfig {
            bootloader_dma: ada_r620_cfg.radix3_elf_dma,
            ..ada_r620_cfg
        };
        assert_eq!(
            prepare_gsp_boot(&elf_r620, &aliased_bootloader, &mut wpr_meta),
            Err(NvStatus::INVALID_ARGUMENT)
        );

        // Wrong firmware version rejected with NV_ERR_INVALID_DATA (0x25)
        let tu102_cfg = GspBootConfig {
            boot_id: BootId::from_pmc_boot(0x1620_00a1, 0x1620_0000),
            ..gv100_cfg
        };
        assert_eq!(
            boot_gsp_rm(
                &mut io,
                &elf_bad_ver,
                &tu102_cfg,
                &mut wpr_meta,
                &mut cmdq,
                &mut msgq,
                &mut scratch
            ),
            Err(NvStatus(0x25))
        );

        // Empty status queue times out with NV_ERR_TIMEOUT (0x65)
        assert_eq!(
            boot_gsp_rm(
                &mut io,
                &elf_ok,
                &tu102_cfg,
                &mut wpr_meta,
                &mut cmdq,
                &mut msgq,
                &mut scratch
            ),
            Err(NvStatus(0x65))
        );
        assert!(io.delays >= 40);
    }

    #[test]
    fn fragmented_continuation_record_and_nocat_event_over_ring_transport() {
        const RING_PAGES: u32 = 8;
        let mut io = MockGspBar0::new();
        let mut cmdq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];
        let mut msgq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];
        let mut scratch = vec![0u8; 2 * MSG_PAGE_BYTES];
        let mut idx = RingIndices::new(RING_PAGES);
        let mut gsp_msg_head = 0u32;

        // Send a 300-byte SET_REGISTRY payload fragmented with max_rpc_bytes=0x80 (4 packets).
        let mut big_payload = [0u8; 300];
        for (i, b) in big_payload.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(13).wrapping_add(7);
        }
        let (first_seq, pkts) = send_rpc_fragmented(
            &mut io,
            &mut idx,
            0,
            &mut cmdq,
            &mut scratch,
            func::SET_REGISTRY,
            &big_payload,
            0,
            0x80,
        )
        .unwrap();
        assert_eq!(first_seq, 0);
        assert_eq!(pkts, 4);
        assert_eq!(idx.tx_head, 4);

        // Push fragmented response (primary + 3 CONTINUATION_RECORDs) into msgq and reassemble.
        let mut split =
            ContinuationSplitter::new(func::SET_REGISTRY, &big_payload, first_seq, 0, 0x80)
                .unwrap();
        while let Some((hdr, chunk)) = split.next_chunk() {
            push_gsp_to_cpu(
                &mut io,
                &mut msgq,
                RING_PAGES,
                &mut gsp_msg_head,
                hdr.sequence,
                hdr.function,
                0,
                chunk,
            );
        }
        let mut reassembled = [0u8; 300];
        let (st, n) = recv_rpc_reassembled(
            &mut io,
            &mut idx,
            0,
            &msgq,
            &mut scratch,
            func::SET_REGISTRY,
            first_seq,
            &mut reassembled,
        )
        .unwrap();
        assert_eq!(st, NvStatus::OK);
        assert_eq!(n, 300);
        assert_eq!(reassembled, big_payload);

        // Test wait_for_rm_init_done with intervening GSP_POST_NOCAT_RECORD (0x1020)
        let mut nocat = [0u8; crate::gpu::gsp_rpc::GSP_POST_NOCAT_RECORD_MIN_BYTES];
        nocat[0x08..0x10].copy_from_slice(&0x1234_5678u64.to_le_bytes());
        nocat[0x10] = 4;
        nocat[0x14..0x18].copy_from_slice(&0x55u32.to_le_bytes());
        push_gsp_to_cpu(
            &mut io,
            &mut msgq,
            RING_PAGES,
            &mut gsp_msg_head,
            4,
            event::GSP_POST_NOCAT_RECORD,
            0,
            &nocat,
        );
        push_gsp_to_cpu(
            &mut io,
            &mut msgq,
            RING_PAGES,
            &mut gsp_msg_head,
            5,
            event::GSP_INIT_DONE,
            0,
            &[],
        );
        let summary = wait_for_rm_init_done(&mut io, &mut idx, 0, &msgq, &mut scratch, 8).unwrap();
        assert_eq!(summary.nocat_records_seen, 1);
        assert_eq!(summary.last_nocat.unwrap().timestamp, 0x1234_5678);
        assert_eq!(summary.last_nocat.unwrap().error_code, 0x55);
    }
}
