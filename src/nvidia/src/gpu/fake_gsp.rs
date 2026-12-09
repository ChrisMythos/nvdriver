//! Offline software GSP-RM model with fault injection (test only).
//!
//! `FakeGsp` plays the firmware side of the R620 linked queues: it owns the
//! shared DMA image (`R620BootQueues` layout), the BAR0 doorbell/cursor
//! registers, consumes what the driver writes and answers with scripted
//! replies. `LegacyGsp` does the same for the page-ring transport
//! (`send_rpc*`/`recv_rpc*`, XOR checksum). Real firmware behaviour is NOT
//! modelled; see docs/OFFLINE_TESTING.md.
//!
//! Evidence: `[seen]` = read in this tree (cited), `[inferred]` = chosen to be
//! consistent with the driver code and not verified against GSP-RM.
extern crate std;

use super::gsp_rpc::{
    func, mctp_create_nvdm_header, mctp_create_transport_header, nvdm_header_type,
    nvdm_header_vendor_id, pack_gmcapi_620, pack_message, GmcApiHeader, RpcHeader, MCTP_MAGIC,
    MSG_ELEM_HDR_620_NO_ENC, MSG_PAGE_BYTES, NVDM_TYPE_GMCAPI, NVDM_TYPE_RM_RPC,
    NV_PGSP_CMDQ_TAIL_0, NV_PGSP_MSGQ_TAIL_0, NV_PGSP_QUEUE_HEAD_0, NV_PGSP_QUEUE_TAIL_0,
    RPC_HEADER_BYTES,
};
use super::gsp_sequencer::SequencerHost;
use super::gsp_transport::{
    write_ring_pages, R620BootQueues, R620Incoming, R620LinkedQueues, R620QueueMemory,
};
use super::registers::RegisterIo;
use nv_rs_abi::NvStatus;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::format;
use std::rc::Rc;
use std::string::String;
use std::vec;
use std::vec::Vec;

pub const TX_SLOTS: u32 = 63;
pub const RX_SLOTS: u32 = 127;
pub const FRAME_BYTES: usize = 128 * 1024;
pub const NV_ERR_TIMEOUT: NvStatus = NvStatus(0x65);

/// How the model answers the next request it receives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    /// Well-formed reply, `rpc_result = 0`.
    Ok,
    /// Never answers.
    Silent,
    /// Answers only once `deliver_late()` is called.
    Late,
    /// Reply with a corrupted MCTP magic.
    BadMagic,
    /// Reply sequence XORed with the value.
    BadSequence(u32),
    /// Reply carries another function id.
    WrongFunction(u32),
    /// Reply with this `rpc_result`.
    RpcResult(u32),
    /// Control/alloc reply with this embedded status (`+0x0c` / `+0x10`).
    EmbeddedStatus(u32),
    /// Reply with this many payload bytes.
    Payload(usize),
    /// Header advertises one page more than is ever published.
    Truncated,
    /// Reply split into a primary packet of this payload size plus a
    /// `CONTINUATION_RECORD` with the rest.
    Continuation(usize),
    /// One payload bit flipped; the R620 element has no checksum.
    FlipPayloadBit,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub function: u32,
    pub sequence: u32,
    pub payload: Vec<u8>,
    pub pages: u32,
}

struct Inner {
    dma: Vec<u8>,
    publish_header: bool,
    cmd_head: u32,
    cmd_tail: u32,
    msg_head: u32,
    msg_tail: u32,
    out: VecDeque<(Vec<u8>, usize)>,
    held: VecDeque<(Vec<u8>, usize)>,
    faults: VecDeque<Fault>,
    gmc_init_payload: Vec<u8>,
    control_replies: Vec<(u32, Vec<u8>)>,
    requests: Vec<Request>,
    violations: Vec<String>,
    last_rm_sequence: Option<u32>,
    reads: u32,
    writes: u32,
    fail_read_at: Option<u32>,
    fail_write_at: Option<u32>,
    fail_reg_write: Option<u32>,
}

/// Firmware side of the R620 linked queues. Clone-free: use `regs()`/`dma()`.
pub struct FakeGsp(Rc<RefCell<Inner>>);
pub struct Regs(Rc<RefCell<Inner>>);
pub struct Dma(Rc<RefCell<Inner>>);

fn slot_offset_tx(counter: u32) -> usize {
    R620BootQueues::COMMAND_OFFSET
        + R620BootQueues::PAGE_BYTES * (1 + (counter % TX_SLOTS) as usize)
}

fn slot_offset_rx(counter: u32) -> usize {
    R620BootQueues::STATUS_OFFSET
        + R620BootQueues::PAGE_BYTES
        + R620BootQueues::PAGE_BYTES * (counter % RX_SLOTS) as usize
}

fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

/// Builds an unencrypted R620 RM RPC element with arbitrary lengths.
pub fn build_rm_element(header: &RpcHeader, body: &[u8]) -> Vec<u8> {
    let total = MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES + body.len();
    let mut out = vec![0u8; total.div_ceil(8) * 8];
    out[0..4].copy_from_slice(&MCTP_MAGIC.to_le_bytes());
    out[4..8].copy_from_slice(&(total as u32).to_le_bytes());
    out[8..12].copy_from_slice(&mctp_create_transport_header(1, 1, 0, 0, 0).to_le_bytes());
    out[12..16].copy_from_slice(&mctp_create_nvdm_header(NVDM_TYPE_RM_RPC).to_le_bytes());
    out[16..20].copy_from_slice(&((total - MSG_ELEM_HDR_620_NO_ENC) as u32).to_le_bytes());
    header.encode(&mut out[MSG_ELEM_HDR_620_NO_ENC..]).unwrap();
    out[MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES..total].copy_from_slice(body);
    out.truncate(total);
    out
}

impl FakeGsp {
    pub fn new() -> Self {
        Self(Rc::new(RefCell::new(Inner {
            dma: vec![0; R620BootQueues::DMA_BYTES],
            publish_header: true,
            cmd_head: 0,
            cmd_tail: 0,
            msg_head: 0,
            msg_tail: 0,
            out: VecDeque::new(),
            held: VecDeque::new(),
            faults: VecDeque::new(),
            gmc_init_payload: vec![0; 16],
            control_replies: Vec::new(),
            requests: Vec::new(),
            violations: Vec::new(),
            last_rm_sequence: None,
            reads: 0,
            writes: 0,
            fail_read_at: None,
            fail_write_at: None,
            fail_reg_write: None,
        })))
    }

    pub fn regs(&self) -> Regs {
        Regs(self.0.clone())
    }
    pub fn dma(&self) -> Dma {
        Dma(self.0.clone())
    }

    /// Queue a fault for the next unanswered request (FIFO, `Ok` when empty).
    pub fn script(&self, fault: Fault) {
        self.0.borrow_mut().faults.push_back(fault);
    }
    pub fn withhold_status_header(&self) {
        self.0.borrow_mut().publish_header = false;
    }
    pub fn set_gmc_init_payload(&self, payload: &[u8]) {
        self.0.borrow_mut().gmc_init_payload = payload.to_vec();
    }
    /// Override the parameter bytes returned by `GSP_RM_CONTROL` for a specific RM control command.
    pub fn set_control_reply(&self, cmd: u32, params: Vec<u8>) {
        let mut s = self.0.borrow_mut();
        if let Some((_, existing)) = s.control_replies.iter_mut().find(|(c, _)| *c == cmd) {
            *existing = params;
        } else {
            s.control_replies.push((cmd, params));
        }
    }
    /// Unsolicited GMCAPI fire-and-forget notification placed on the status queue (e.g. `MMU_FAULT_QUEUED`).
    pub fn push_gmcapi_event(&self, command_id: u32, payload: &[u8]) {
        let mut frame =
            vec![
                0u8;
                MSG_ELEM_HDR_620_NO_ENC + super::gsp_rpc::GMCAPI_HEADER_BYTES + payload.len()
            ];
        let total = pack_gmcapi_620(
            &mut frame,
            GmcApiHeader::request(command_id, payload.len() as u32, 0, 0),
            payload,
        )
        .unwrap();
        frame.truncate(total);
        let pages = total.div_ceil(MSG_PAGE_BYTES);
        let mut s = self.0.borrow_mut();
        s.out.push_back((frame, pages));
        s.pump();
    }
    /// Fail the n-th (0-based, counted from now) DMA read / write.
    pub fn fail_dma_read_after(&self, n: u32) {
        let mut s = self.0.borrow_mut();
        s.fail_read_at = Some(s.reads + n);
    }
    pub fn fail_dma_write_after(&self, n: u32) {
        let mut s = self.0.borrow_mut();
        s.fail_write_at = Some(s.writes + n);
    }
    pub fn fail_register_write(&self, reg: u32) {
        self.0.borrow_mut().fail_reg_write = Some(reg);
    }

    /// Unsolicited RM event placed on the status queue.
    pub fn push_event(&self, function: u32, payload: &[u8]) {
        let header = RpcHeader {
            rpc_result: 0,
            rpc_result_private: 0,
            ..RpcHeader::request(function, payload.len() as u32, 0, 0)
        };
        let element = build_rm_element(&header, payload);
        let mut s = self.0.borrow_mut();
        let pages = element.len().div_ceil(MSG_PAGE_BYTES);
        s.out.push_back((element, pages));
        s.pump();
    }
    /// Publishes replies held back by `Fault::Late`.
    pub fn deliver_late(&self) {
        let mut s = self.0.borrow_mut();
        while let Some(held) = s.held.pop_front() {
            s.out.push_back(held);
        }
        s.pump();
    }

    pub fn requests(&self) -> Vec<Request> {
        self.0.borrow().requests.clone()
    }
    pub fn violations(&self) -> Vec<String> {
        self.0.borrow().violations.clone()
    }
    /// `(cmd_head, cmd_tail, msg_head, msg_tail)`.
    pub fn cursors(&self) -> (u32, u32, u32, u32) {
        let s = self.0.borrow();
        (s.cmd_head, s.cmd_tail, s.msg_head, s.msg_tail)
    }
    /// Everything the driver sent was consumed and everything we sent was acked.
    pub fn assert_balanced(&self) {
        let s = self.0.borrow();
        assert_eq!(s.cmd_head, s.cmd_tail, "unconsumed commands");
        assert_eq!(s.msg_head, s.msg_tail, "unacked status pages");
        assert!(s.out.is_empty(), "status pages still queued");
        assert!(
            s.violations.is_empty(),
            "protocol violations: {:?}",
            s.violations
        );
    }

    /// Links like the kernel does: polls the firmware-owned status header.
    pub fn link(&self, retry: impl FnMut() -> bool) -> Result<R620LinkedQueues, NvStatus> {
        let mut regs = self.regs();
        let mut dma = self.dma();
        R620LinkedQueues::link(&mut regs, |off, hdr| dma.read(off, hdr), retry)
    }
}

impl Inner {
    fn publish_status_header(&mut self) {
        if !self.publish_header {
            return;
        }
        let words = [2u32, 0x80000, 4096, RX_SLOTS, 4096];
        for (i, w) in words.iter().enumerate() {
            let o = R620BootQueues::STATUS_OFFSET + i * 4;
            self.dma[o..o + 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    /// Moves queued elements into the status ring while there is room.
    fn pump(&mut self) {
        while let Some((_, publish)) = self.out.front() {
            let pages = *publish as u32;
            if self.msg_head.wrapping_sub(self.msg_tail) + pages > RX_SLOTS {
                break;
            }
            let (bytes, publish) = self.out.pop_front().unwrap();
            for (i, chunk) in bytes.chunks(MSG_PAGE_BYTES).take(publish).enumerate() {
                let o = slot_offset_rx(self.msg_head.wrapping_add(i as u32));
                self.dma[o..o + MSG_PAGE_BYTES].fill(0);
                self.dma[o..o + chunk.len()].copy_from_slice(chunk);
            }
            self.msg_head = self.msg_head.wrapping_add(publish as u32);
        }
    }

    fn gather_command(&self, first: u32, pages: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        for i in 0..pages {
            let o = slot_offset_tx(first.wrapping_add(i));
            bytes.extend_from_slice(&self.dma[o..o + MSG_PAGE_BYTES]);
        }
        bytes
    }

    fn doorbell(&mut self, head: u32) {
        if head.wrapping_sub(self.cmd_tail) > TX_SLOTS {
            self.violations
                .push(format!("command head {head} overruns ring"));
            return;
        }
        self.cmd_head = head;
        while self.cmd_tail != self.cmd_head {
            let first = self.gather_command(self.cmd_tail, 1);
            let magic = rd32(&first, 0);
            let total = rd32(&first, 4) as usize;
            let nvdm = rd32(&first, 12);
            let min = MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES;
            if magic != MCTP_MAGIC || nvdm_header_vendor_id(nvdm) != 0x10de || total < min {
                self.violations.push(format!(
                    "bad command element magic={magic:#x} total={total}"
                ));
                self.cmd_tail = self.cmd_tail.wrapping_add(1);
                continue;
            }
            let pages = total.div_ceil(MSG_PAGE_BYTES) as u32;
            if self.cmd_head.wrapping_sub(self.cmd_tail) < pages {
                self.violations.push("element not fully published".into());
                break;
            }
            let bytes = self.gather_command(self.cmd_tail, pages);
            let kind = nvdm_header_type(nvdm);
            let body = &bytes[MSG_ELEM_HDR_620_NO_ENC..total];
            if rd32(&bytes, 16) as usize != total - MSG_ELEM_HDR_620_NO_ENC {
                self.violations.push("nvdm length != mctp length".into());
            }
            self.cmd_tail = self.cmd_tail.wrapping_add(pages);
            if kind == NVDM_TYPE_RM_RPC {
                self.handle_rm(body, pages);
            } else if kind == NVDM_TYPE_GMCAPI {
                self.handle_gmc(body, pages);
            } else {
                self.violations.push(format!("unknown nvdm type {kind:#x}"));
            }
        }
    }

    fn handle_rm(&mut self, body: &[u8], pages: u32) {
        let header = match RpcHeader::decode(body) {
            Ok(h) => h,
            Err(e) => {
                self.violations.push(format!("bad rpc header {e:?}"));
                return;
            }
        };
        if header.length as usize != body.len() {
            self.violations
                .push(format!("rpc length {} != {}", header.length, body.len()));
        }
        if header.rpc_result != 0xffff_ffff {
            self.violations
                .push("request rpc_result not sentinel".into());
        }
        if let Some(last) = self.last_rm_sequence {
            if header.sequence.wrapping_sub(last) == 0
                || header.sequence.wrapping_sub(last) > 0x8000_0000
            {
                self.violations
                    .push(format!("sequence {} after {last}", header.sequence));
            }
        }
        self.last_rm_sequence = Some(header.sequence);
        let payload = body[RPC_HEADER_BYTES..].to_vec();
        self.requests.push(Request {
            function: header.function,
            sequence: header.sequence,
            payload: payload.clone(),
            pages,
        });
        let fault = self.faults.pop_front().unwrap_or(Fault::Ok);
        self.reply(&header, &payload, fault);
    }

    fn handle_gmc(&mut self, body: &[u8], pages: u32) {
        let Ok(h) = GmcApiHeader::decode(body) else {
            self.violations.push("bad gmcapi header".into());
            return;
        };
        self.requests.push(Request {
            function: h.command_id(),
            sequence: h.sequence as u32,
            payload: body[super::gsp_rpc::GMCAPI_HEADER_BYTES..].to_vec(),
            pages,
        });
        let fault = self.faults.pop_front().unwrap_or(Fault::Ok);
        if matches!(fault, Fault::Silent) {
            return;
        }
        let payload = self.gmc_init_payload.clone();
        let mut frame =
            vec![
                0u8;
                MSG_ELEM_HDR_620_NO_ENC + super::gsp_rpc::GMCAPI_HEADER_BYTES + payload.len()
            ];
        let status = if let Fault::RpcResult(s) = fault {
            s
        } else {
            0
        };
        let total = pack_gmcapi_620(
            &mut frame,
            GmcApiHeader::response(h.command_id(), payload.len() as u32, h.sequence, status),
            &payload,
        )
        .unwrap();
        frame.truncate(total);
        let pages = total.div_ceil(MSG_PAGE_BYTES);
        self.out.push_back((frame, pages));
        self.pump();
    }

    fn default_body(&self, function: u32, payload: &[u8], embedded: u32) -> Vec<u8> {
        let mut body = payload.to_vec();
        match function {
            func::GSP_RM_CONTROL if body.len() >= 0x28 => {
                body[0x0c..0x10].copy_from_slice(&embedded.to_le_bytes());
                if embedded == 0 {
                    let cmd = rd32(&body, 8);
                    if let Some((_, reply_params)) =
                        self.control_replies.iter().find(|(c, _)| *c == cmd)
                    {
                        let n = reply_params.len().min(body.len() - 0x28);
                        body[0x28..0x28 + n].copy_from_slice(&reply_params[..n]);
                    }
                }
            }
            func::GSP_RM_ALLOC if body.len() >= 0x20 => {
                body[0x10..0x14].copy_from_slice(&embedded.to_le_bytes())
            }
            func::GSP_RM_CONTROL | func::GSP_RM_ALLOC => {}
            _ => body.clear(),
        }
        body
    }

    fn reply(&mut self, request: &RpcHeader, payload: &[u8], fault: Fault) {
        if fault == Fault::Silent {
            return;
        }
        let embedded = if let Fault::EmbeddedStatus(s) = fault {
            s
        } else {
            0
        };
        let mut body = self.default_body(request.function, payload, embedded);
        let mut header = RpcHeader {
            rpc_result: 0,
            rpc_result_private: 0,
            ..RpcHeader::request(request.function, 0, request.sequence, 0)
        };
        let mut continuation = None;
        match fault {
            Fault::RpcResult(r) => header.rpc_result = r,
            Fault::BadSequence(x) => header.sequence ^= x,
            Fault::WrongFunction(f) => header.function = f,
            Fault::Payload(n) => {
                body = vec![0xa5; n];
                if n >= 0x28 {
                    body[0x0c..0x10].fill(0);
                }
            }
            Fault::Continuation(first) => {
                let first = first.min(body.len());
                continuation = Some(body.split_off(first));
            }
            Fault::FlipPayloadBit => {
                if let Some(b) = body.last_mut() {
                    *b ^= 1;
                }
            }
            _ => {}
        }
        header.length = (RPC_HEADER_BYTES + body.len()) as u32;
        if fault == Fault::Truncated {
            // Advertise at least two pages, publish all but the last.
            body.resize(body.len().max(MSG_PAGE_BYTES), 0);
            header.length = (RPC_HEADER_BYTES + body.len()) as u32;
            let element = build_rm_element(&header, &body);
            let pages = element.len().div_ceil(MSG_PAGE_BYTES);
            self.out.push_back((element, pages - 1));
            self.pump();
            return;
        }
        let mut element = build_rm_element(&header, &body);
        let pages = element.len().div_ceil(MSG_PAGE_BYTES);
        if fault == Fault::BadMagic {
            element[0..4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        }
        let target = if fault == Fault::Late {
            &mut self.held
        } else {
            &mut self.out
        };
        target.push_back((element, pages));
        if let Some(rest) = continuation {
            let cont = RpcHeader {
                rpc_result: 0,
                rpc_result_private: 0,
                ..RpcHeader::request(
                    func::CONTINUATION_RECORD,
                    rest.len() as u32,
                    request.sequence.wrapping_add(1),
                    0,
                )
            };
            let element = build_rm_element(&cont, &rest);
            let pages = element.len().div_ceil(MSG_PAGE_BYTES);
            target.push_back((element, pages));
        }
        self.pump();
    }
}

impl Regs {
    fn check_reg_write(&self, off: u32) -> Result<(), NvStatus> {
        if self.0.borrow().fail_reg_write == Some(off) {
            return Err(NvStatus(0xffff));
        }
        Ok(())
    }
}

impl RegisterIo for Regs {
    fn read32(&mut self, off: u32) -> Result<u32, NvStatus> {
        let mut s = self.0.borrow_mut();
        match off {
            NV_PGSP_CMDQ_TAIL_0 => Ok(s.cmd_tail),
            NV_PGSP_QUEUE_TAIL_0 => Ok(s.msg_head),
            _ => {
                s.violations
                    .push(format!("unexpected register read {off:#x}"));
                Err(NvStatus(0x51))
            }
        }
    }

    fn write32(&mut self, off: u32, value: u32) -> Result<(), NvStatus> {
        self.check_reg_write(off)?;
        let mut s = self.0.borrow_mut();
        match off {
            NV_PGSP_QUEUE_HEAD_0 => s.doorbell(value),
            NV_PGSP_MSGQ_TAIL_0 => {
                if value.wrapping_sub(s.msg_tail) > s.msg_head.wrapping_sub(s.msg_tail) {
                    let head = s.msg_head;
                    s.violations
                        .push(format!("status tail {value} beyond head {head}"));
                } else {
                    s.msg_tail = value;
                    s.pump();
                }
            }
            _ => s
                .violations
                .push(format!("unexpected register write {off:#x}")),
        }
        Ok(())
    }
}

impl R620QueueMemory for Dma {
    fn read(&mut self, offset: usize, out: &mut [u8]) -> Result<(), NvStatus> {
        let mut s = self.0.borrow_mut();
        s.publish_status_header();
        let n = s.reads;
        s.reads += 1;
        if s.fail_read_at == Some(n) {
            return Err(NvStatus(0xffff));
        }
        let end = offset
            .checked_add(out.len())
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        if offset < R620BootQueues::STATUS_OFFSET || end > R620BootQueues::DMA_BYTES {
            s.violations
                .push(format!("driver read outside status queue {offset:#x}"));
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        out.copy_from_slice(&s.dma[offset..end]);
        Ok(())
    }

    fn write(&mut self, offset: usize, bytes: &[u8]) -> Result<(), NvStatus> {
        let mut s = self.0.borrow_mut();
        let n = s.writes;
        s.writes += 1;
        if s.fail_write_at == Some(n) {
            return Err(NvStatus(0xffff));
        }
        let end = offset
            .checked_add(bytes.len())
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        let command =
            offset >= R620BootQueues::COMMAND_OFFSET + 4096 && end <= R620BootQueues::STATUS_OFFSET;
        let seen = offset >= R620BootQueues::STATUS_OFFSET + 32
            && end <= R620BootQueues::DMA_BYTES
            && bytes == super::gsp_rpc::MCTP_MAGIC_SEEN.to_le_bytes();
        if !command && !seen {
            s.violations.push(format!(
                "driver wrote outside allowed ranges {offset:#x}+{}",
                bytes.len()
            ));
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        s.dma[offset..end].copy_from_slice(bytes);
        Ok(())
    }
}

/// Driver-side harness mirroring the kernel's `rm_rpc` forward path.
pub struct Host {
    pub queues: R620LinkedQueues,
    pub regs: Regs,
    pub dma: Dma,
    pub frame: Vec<u8>,
    pub sequence: u32,
    pub events: Vec<u32>,
}

impl Host {
    pub fn new(gsp: &FakeGsp) -> Self {
        Self::with_frame(gsp, FRAME_BYTES)
    }
    pub fn with_frame(gsp: &FakeGsp, frame_bytes: usize) -> Self {
        Self {
            queues: gsp.link(|| false).expect("link"),
            regs: gsp.regs(),
            dma: gsp.dma(),
            frame: vec![0; frame_bytes],
            sequence: 0x1000,
            events: Vec::new(),
        }
    }

    /// One RPC with a poll budget (`false` from the retry closure = timeout).
    pub fn rpc(
        &mut self,
        function: u32,
        payload: &[u8],
        polls: u32,
    ) -> Result<(RpcHeader, usize), NvStatus> {
        let mut left = polls;
        self.rpc_with(function, payload, move || {
            if left == 0 {
                false
            } else {
                left -= 1;
                true
            }
        })
    }

    pub fn rpc_with(
        &mut self,
        function: u32,
        payload: &[u8],
        retry: impl FnMut() -> bool,
    ) -> Result<(RpcHeader, usize), NvStatus> {
        self.sequence += 1;
        let request = RpcHeader::request(function, payload.len() as u32, self.sequence, 0);
        let events = &mut self.events;
        self.queues.rm_rpc(
            &mut self.regs,
            &mut self.dma,
            &mut self.frame,
            &request,
            payload,
            |_, incoming| {
                match incoming {
                    R620Incoming::Rm(h, _) => events.push(h.function),
                    R620Incoming::Gmc(h, _) => events.push(h.command_id()),
                }
                Ok(())
            },
            retry,
        )
    }

    /// [`Self::rpc`] through `rm_rpc_reached`: a failure also says whether GSP-RM may have seen the request.
    pub fn rpc_reached(
        &mut self,
        function: u32,
        payload: &[u8],
        polls: u32,
    ) -> Result<(RpcHeader, usize), (NvStatus, bool)> {
        let mut left = polls;
        self.sequence += 1;
        let request = RpcHeader::request(function, payload.len() as u32, self.sequence, 0);
        let events = &mut self.events;
        self.queues.rm_rpc_reached(
            &mut self.regs,
            &mut self.dma,
            &mut self.frame,
            &request,
            payload,
            |_, incoming| {
                if let R620Incoming::Rm(h, _) = incoming {
                    events.push(h.function);
                }
                Ok(())
            },
            move || {
                if left == 0 {
                    false
                } else {
                    left -= 1;
                    true
                }
            },
        )
    }

    pub fn reply_payload(&self, len: usize) -> &[u8] {
        let o = MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES;
        &self.frame[o..o + len]
    }
}

/// Firmware side of the legacy page-ring transport (`send_rpc`, 0x30-byte
/// element, XOR checksum) with its own head/tail registers.
pub struct LegacyGsp {
    pub ring_pages: u32,
    pub cmd_head: u32,
    pub cmd_tail: u32,
    pub msg_head: u32,
    pub msg_tail: u32,
    pub requests: Vec<Request>,
    pub violations: Vec<String>,
    expected_seq: Option<u32>,
}

impl LegacyGsp {
    pub fn new(ring_pages: u32) -> Self {
        Self {
            ring_pages,
            cmd_head: 0,
            cmd_tail: 0,
            msg_head: 0,
            msg_tail: 0,
            requests: Vec::new(),
            violations: Vec::new(),
            expected_seq: None,
        }
    }

    /// Consumes everything the driver published in `cmdq`, validating each element.
    pub fn process(&mut self, cmdq: &[u8]) {
        while self.cmd_tail != self.cmd_head {
            let mut first = vec![0u8; MSG_PAGE_BYTES];
            super::gsp_transport::read_ring_pages(
                cmdq,
                self.ring_pages,
                self.cmd_tail,
                1,
                &mut first,
            )
            .unwrap();
            let pages = rd32(&first, 0x28);
            if pages == 0 || pages > self.ring_pages {
                self.violations.push(format!("bad elem_count {pages}"));
                self.cmd_tail = self.cmd_head;
                return;
            }
            let mut frame = vec![0u8; pages as usize * MSG_PAGE_BYTES];
            super::gsp_transport::read_ring_pages(
                cmdq,
                self.ring_pages,
                self.cmd_tail,
                pages,
                &mut frame,
            )
            .unwrap();
            match super::gsp_rpc::unpack_message(&frame) {
                Ok((seq, rpc, payload)) => {
                    if let Some(want) = self.expected_seq {
                        if seq != want || rpc.sequence != want {
                            self.violations
                                .push(format!("sequence {seq}/{} want {want}", rpc.sequence));
                        }
                    }
                    self.expected_seq = Some(seq.wrapping_add(1));
                    self.requests.push(Request {
                        function: rpc.function,
                        sequence: rpc.sequence,
                        payload: payload.to_vec(),
                        pages,
                    });
                }
                Err(e) => self.violations.push(format!("element rejected: {e:?}")),
            }
            self.cmd_tail = (self.cmd_tail + pages) % self.ring_pages;
        }
    }

    /// Writes one reply element (`seq_num` and RPC sequence given) into `msgq`.
    pub fn reply(&mut self, msgq: &mut [u8], seq: u32, rpc: &RpcHeader, payload: &[u8]) {
        let mut frame = vec![0u8; MSG_PAGE_BYTES * 4];
        let (total, _) = pack_message(&mut frame, seq, rpc, payload).unwrap();
        self.write_raw(msgq, &frame[..total]);
    }

    pub fn write_raw(&mut self, msgq: &mut [u8], bytes: &[u8]) {
        self.msg_head = write_ring_pages(msgq, self.ring_pages, self.msg_head, bytes).unwrap();
    }
}

impl RegisterIo for LegacyGsp {
    fn read32(&mut self, off: u32) -> Result<u32, NvStatus> {
        match off {
            NV_PGSP_CMDQ_TAIL_0 => Ok(self.cmd_tail),
            NV_PGSP_QUEUE_TAIL_0 => Ok(self.msg_head),
            _ => Err(NvStatus(0x51)),
        }
    }
    fn write32(&mut self, off: u32, value: u32) -> Result<(), NvStatus> {
        match off {
            NV_PGSP_QUEUE_HEAD_0 => self.cmd_head = value,
            NV_PGSP_MSGQ_TAIL_0 => self.msg_tail = value,
            _ => return Err(NvStatus(0x51)),
        }
        Ok(())
    }
}

impl SequencerHost for LegacyGsp {
    fn delay_us(&mut self, _us: u32) {}
    fn store_reg(&mut self, _index: u32, _value: u32) -> Result<(), NvStatus> {
        Ok(())
    }
    fn core_op(&mut self, _op: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

#[cfg(test)]
mod tests;
