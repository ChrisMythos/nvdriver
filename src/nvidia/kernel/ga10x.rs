//! GA10x GPUs run by GSP-RM: the per-GPU state, its lifetime, and the RM RPCs the kernel side sends.
//!
//! A GA10x GPU is booted at its first runtime open (`gsp_bringup::boot_gsp_rm`) and stays up until the GPU is
//! removed (`nv_rs_rmapi_gpu_remove`); later opens find it running. The state is published in a slot table that
//! escapes read without a lock: a slot is reserved (`BOOTING`) before the boot, its fields are written, and only
//! then is it marked `ACTIVE` with release ordering; readers load the state with acquire ordering and see a slot
//! only once it is complete. Teardown marks the slot `ENDING` first. Everything else (RPCs, the kernel-side
//! memory, the object tables) runs under the RM API node's lock, or in the boot before the slot is published.
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use crate::ga10x_events::Events;
use crate::ga10x_gsp::{
    self, Ga10xGsp, Heap, PciInfo, EBUSY, EINVAL, EIO, ENODEV, ENOMEM, EREMOTEIO,
};
use crate::ga10x_mem::Ga10xMem;
use crate::ga10x_objects::{GoldenTemps, Objects, SysPool};
use nv_rs_core::gpu::ga10x_gsp::{self as fw, function};
use nv_rs_core::gpu::gsp_objects::{self as objabi, DeviceInfoEngine};
use nv_rs_core::gpu::gsp_rpc::{
    FREE_PAYLOAD_BYTES, RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES,
};

unsafe extern "C" {
    fn nv_rs_ga10x_gsp_enabled() -> bool;
    fn nv_rs_pci_gpu_id(pci: *mut c_void) -> u32;
    fn nv_rs_ga10x_pci_info(pci: *mut c_void, info: *mut PciInfo) -> i32;
    fn nv_rs_runtime_park(pci: *mut c_void);
    fn nv_rs_rm_api_lock();
    fn nv_rs_rm_api_unlock();
    fn nv_rs_rmapi_node_lock();
    fn nv_rs_rmapi_node_unlock();
}

const MAX_GPUS: usize = 8;
const FREE: u32 = 0;
const BOOTING: u32 = 1;
const ACTIVE: u32 = 2;
const ENDING: u32 = 3;

struct Slot {
    state: AtomicU32,
    gpu_id: AtomicU32,
    gpu: AtomicPtr<Ga10xGpu>,
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY: Slot = Slot {
    state: AtomicU32::new(FREE),
    gpu_id: AtomicU32::new(0),
    gpu: AtomicPtr::new(ptr::null_mut()),
};
static SLOTS: [Slot; MAX_GPUS] = [EMPTY; MAX_GPUS];

/// GR context buffers of a GA102 by `NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID` (GRAPHICS 0,
/// GRAPHICS_PM 9, PATCH 0x10, BUNDLE_CB 0x11, PAGEPOOL_GLOBAL 0x12, ATTRIBUTE_CB 0x13, RTV_CB_GLOBAL 0x14,
/// FECS_EVENT 0x17, PRIV_ACCESS_MAP 0x18), from GSP-RM.
pub(crate) const GR_ENGINE_IDS: usize = 0x1a;

/// Pages of the 620 device info table read (`bMore`), and the entries they can hold:
/// `NV2080_CTRL_FIFO_GET_DEVICE_INFO_TABLE_MAX_DEVICES` (256, ctrl2080fifo.h:517) = 8 pages of
/// `_MAX_ENTRIES` (32).
const R620_DEVICE_INFO_PAGES: usize = 8;
const R620_DEVICE_INFO_MAX: usize = R620_DEVICE_INFO_PAGES * objabi::DEVICE_INFO_ENTRIES;

/// One GA10x GPU. Valid all-zero.
///
/// The same state serves the R620 Ada session (`gsp_client.rs`, `new_r620`): then `r620` is set, `gsp` is null and the
/// RPCs go to that session's runtime worker, which owns the GSP-RM queues (`gsp_bringup::r620_rpc`).
pub(crate) struct Ga10xGpu {
    pub gpu_id: u32,
    pub pci: *mut c_void,
    gsp: *mut Ga10xGsp,
    /// The GPU is run by the R620 runtime (`gsp_client.rs`), not by this file's GSP-RM 580 boot.
    pub r620: bool,
    pub mem: Ga10xMem,
    pub sys: SysPool,
    pub objs: Objects,
    pub ev: Events,
    /// One RPC's parameters and reply (`fw::MAX_RPC_PAYLOAD` + header room).
    scratch: *mut u8,
    pub gr_size: [u32; GR_ENGINE_IDS],
    pub gr_align: [u32; GR_ENGINE_IDS],
    /// `NV2080_CTRL_GR_INFO_INDEX_MAX_SUBCTX_COUNT` (`0x20800a2a` engine 0 offset `0x164`).
    pub gr_max_subctx: u32,
    /// `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_PER_SUBCTX_HEADER_SUPPORT` (`0x20800a48` engine 0).
    pub gr_per_subctx_header: bool,
    /// The GPU's global GR buffers by PROMOTE_CTX id: BUNDLE_CB 3, PAGEPOOL 4, ATTRIBUTE_CB 5, RTV_CB 6 (video
    /// memory), FECS_EVENT 9 (system memory), PRIV_ACCESS_MAP 10, UNRESTRICTED_PRIV_ACCESS_MAP 11 (video memory).
    pub gr_global_pa: [u64; 12],
    pub gr_global_size: [u64; 12],
    pub gr_global_init: bool,
    pub golden_done: bool,
    /// A golden attempt whose client free failed: its temporaries, kept until a later free of that client succeeds.
    pub golden_held: GoldenTemps,
    /// Runlist of each RM engine type (`NV2080_ENGINE_TYPE`: GR0 1, COPY0.. 9..), from GSP-RM's device info.
    pub runlist: [u8; 0x40],
    pub runlist_valid: [bool; 0x40],
    // ---- the R620 session only (`r620`) ----
    /// The engines of GSP-RM's device info table (RM engine type, runlist, PBDMAs), every page of it: the GRCE
    /// partners of GR0.
    pub engines: [DeviceInfoEngine; R620_DEVICE_INFO_MAX],
    pub num_engines: usize,
    /// `NV2080_CTRL_GR_INFO_INDEX_MAX_SUBCONTEXT_COUNT` of GR0 (the main context's per-subcontext headers).
    pub max_subctx: u32,
    /// `NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_GPCS` (0x14) and `_LITTER_NUM_TPC_PER_GPC` (0x17) of GR0 from the same
    /// reply (ctrl0080gr.h:122, 125): UVM's `maxGpcCount` / `maxTpcPerGpcCount` (`getGpcTpcInfo`, nv_gpu_ops.c:
    /// 7147-7162), which size the replayable fault buffer's uTLB table (managed plan S3b, `uvm_r620`). 0: not reported.
    pub gr_litter_gpcs: u32,
    pub gr_litter_tpc_per_gpc: u32,
    /// The facts and buffers the R620 objects need are in place ([`Ga10xGpu::r620_prepare`]); `r620_prep_error`: the
    /// errno of the last failed attempt (each GSP-client object allocation tries again).
    pub r620_ready: bool,
    pub r620_prep_error: i32,
    /// The stages of [`Ga10xGpu::r620_prepare`] that completed: GR0's context-buffer sizes with the global GR
    /// buffers, and the whole device info table. A stage that failed part way runs again on the next attempt.
    pub r620_gr_done: bool,
    pub r620_devinfo_done: bool,
    /// `currentChannelUniqueId` (kernel_channel.c:226): the `cid` a channel's client gets back.
    pub next_cid: u32,
    /// The VRAM scrubber's copy-engine channel (`ga10x_scrub`); Off unless `r620_scrub_ce` builds it at the session's
    /// first device open.
    pub scrub: crate::ga10x_scrub::ScrubCe,
    /// The UVM kernel copy-engine channel (`ga10x_uvmch`, managed plan S2); Off unless `uvm_r620_kchan` builds it at
    /// the GPU's first UVM registration.
    pub uvmch: crate::ga10x_uvmch::UvmCh,
    /// The replayable fault buffer (`uvm_r620`, managed plan S3); untouched unless `uvm_r620_faults` >= 1.
    pub faults: crate::uvm_r620::R620Faults,
}

const SCRATCH_BYTES: usize = fw::MAX_ELEMENT_BYTES;

impl Ga10xGpu {
    pub fn boot_id(&self) -> nv_rs_core::gpu::chip_arch::BootId {
        if self.gsp.is_null() {
            return nv_rs_core::gpu::chip_arch::BootId::from_pmc_boot(0, 0);
        }
        unsafe { (*self.gsp).boot_id }
    }

    /// Exact per-GPU `(main, pm, patch)` GR context buffer sizes matching 580.178.04
    /// `kgraphicsGetMainCtxBufferSize_IMPL` + `kgrctxAlloc{MainCtx,Pm,Patch}Buffer_IMPL`:
    /// `0x20800a32` (`gr_size[0]`, `gr_size[9]`, `gr_size[0x10]`), plus the per-subcontext header
    /// pages (`align_up(main, 4K) + max_subctx * 4K`) when `0x20800a48` reports
    /// `bPerSubctxHeaderSupported` and `0x20800a2a` (`+0x164`) reports `max_subctx`.
    /// Falls back to architecture defaults only when a queried slot is 0.
    pub fn ctx_sizes(&self) -> [u64; 3] {
        let fallback = self
            .boot_id()
            .arch_family()
            .map(crate::ga10x_objects::ctx_sizes_for_family)
            .unwrap_or([0x19_6000, 0x1_1b00, 0x5000]);
        let main = if self.gr_size[0] != 0 {
            fw::main_ctx_buffer_size(
                self.gr_size[0],
                self.gr_max_subctx,
                self.gr_per_subctx_header,
            )
        } else {
            fallback[0]
        };
        let pick = |queried: u32, fb: u64| {
            if queried != 0 {
                u64::from(queried)
            } else {
                fb
            }
        };
        [
            main,
            pick(self.gr_size[9], fallback[1]),
            pick(self.gr_size[0x10], fallback[2]),
        ]
    }

    /// Returns `(gpfifo_channel_class, gr_3d_class)` for golden context capture across all GSP-RM
    /// generations (Turing through Blackwell/Rubin).
    pub fn golden_classes(&self) -> (u32, u32) {
        use nv_rs_core::gpu::chip_arch::ArchFamily;
        let Some(profile) = self.boot_id().profile() else {
            return (0xc56f, 0xc797);
        };
        match profile.family {
            ArchFamily::Turing => (0xc46f, 0xc597),
            ArchFamily::Ampere if profile.boot42_impl == 0x0 => (0xc56f, 0xc697),
            ArchFamily::Ampere => (0xc56f, 0xc797),
            ArchFamily::Ada => (0xc56f, 0xc997),
            ArchFamily::Hopper => (0xc86f, 0xcb97),
            ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin => (0xc96f, 0xcd97),
            _ => (0xc56f, 0xc797),
        }
    }

    fn scratch(&mut self, len: usize) -> Result<&mut [u8], i32> {
        if len > SCRATCH_BYTES {
            return Err(EINVAL);
        }
        let s = unsafe { core::slice::from_raw_parts_mut(self.scratch, SCRATCH_BYTES) };
        fw::zero(&mut s[..len]);
        Ok(&mut s[..len])
    }

    /// The RPC with the payload in `scratch[..tx_len]`; the reply replaces it. `(rpc_result, reply bytes)`.
    fn rpc_scratch(&mut self, function: u32, tx_len: usize) -> Result<(u32, usize), i32> {
        if self.r620 {
            // the R620 runtime worker sends it and writes the reply into the scratch buffer (no slice of it is live
            // here while the worker does)
            return crate::gsp_bringup::r620_rpc(
                self.pci,
                function,
                self.scratch,
                SCRATCH_BYTES,
                tx_len,
            );
        }
        let s = unsafe { core::slice::from_raw_parts_mut(self.scratch, SCRATCH_BYTES) };
        let gsp = unsafe { &mut *self.gsp };
        gsp.rpc_inplace(function, s, tx_len)
    }

    /// `GSP_RM_ALLOC` (`rpc_gsp_rm_alloc_v03_00`): the RM status, with the parameters GSP-RM wrote back.
    #[inline(never)]
    pub fn rm_alloc(
        &mut self,
        client: u32,
        parent: u32,
        object: u32,
        class: u32,
        params: &mut [u8],
    ) -> Result<u32, i32> {
        let h = RM_ALLOC_HEADER_BYTES;
        let len = params.len();
        let b = self.scratch(h + len)?;
        let w = |b: &mut [u8], o, v| fw::wr32(b, o, v).map_err(|_| EINVAL);
        w(b, 0, client)?;
        w(b, 4, parent)?;
        w(b, 8, object)?;
        w(b, 12, class)?;
        w(b, 20, len as u32)?;
        fw::copy(&mut b[h..], params);
        let (res, n) = self.rpc_scratch(function::GSP_RM_ALLOC, h + len)?;
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        let st = if res != 0 {
            res
        } else {
            fw::rd32(b, 16).unwrap_or(0x40)
        };
        if len > 0 && n >= h + len {
            fw::copy(params, &b[h..h + len]);
        }
        Ok(st)
    }

    /// `GSP_RM_CONTROL` (`rpc_gsp_rm_control_v03_00`): the RM status; the parameters come back only on success (on
    /// an error the caller keeps its own answer).
    #[inline(never)]
    pub fn rm_control(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<u32, i32> {
        let h = RM_CONTROL_HEADER_BYTES;
        let len = params.len();
        let b = self.scratch(h + len)?;
        let w = |b: &mut [u8], o, v| fw::wr32(b, o, v).map_err(|_| EINVAL);
        w(b, 0, client)?;
        w(b, 4, object)?;
        w(b, 8, cmd)?;
        w(b, 16, len as u32)?;
        fw::copy(&mut b[h..], params);
        let (res, n) = self.rpc_scratch(function::GSP_RM_CONTROL, h + len)?;
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        let st = if res != 0 {
            res
        } else {
            fw::rd32(b, 12).unwrap_or(0x40)
        };
        if st == 0 && len > 0 && n >= h + len {
            fw::copy(params, &b[h..h + len]);
        }
        Ok(st)
    }

    /// `FREE` (`rpc_free_v03_00`): the RM status. 620 CPU-RM sends no parent (`rpcRmApiFree_GSP`, rpc.c:11917-11920).
    #[inline(never)]
    pub fn rm_free(&mut self, client: u32, parent: u32, object: u32) -> Result<u32, i32> {
        let parent = if self.r620 { 0 } else { parent };
        let b = self.scratch(FREE_PAYLOAD_BYTES)?;
        for (o, v) in [(0usize, client), (4, parent), (8, object)] {
            fw::wr32(b, o, v).map_err(|_| EINVAL)?;
        }
        let (res, _) = self.rpc_scratch(function::FREE, FREE_PAYLOAD_BYTES)?;
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        Ok(if res != 0 {
            res
        } else {
            fw::rd32(b, 12).unwrap_or(0x40)
        })
    }

    /// `DUP_OBJECT` (`rpc_dup_object_v03_00` = `NVOS55_PARAMETERS_v03_00`, 28 bytes:
    /// hClient, hParent, hObject, hClientSrc, hObjectSrc, flags, status; `rpc.c:11864-11876`).
    #[inline(never)]
    pub fn rm_dup_object(
        &mut self,
        dst_client: u32,
        dst_parent: u32,
        dst_object: u32,
        src_client: u32,
        src_object: u32,
        flags: u32,
    ) -> Result<u32, i32> {
        const DUP_PAYLOAD_BYTES: usize = 28;
        let b = self.scratch(DUP_PAYLOAD_BYTES)?;
        for (o, v) in [
            (0usize, dst_client),
            (4, dst_parent),
            (8, dst_object),
            (12, src_client),
            (16, src_object),
            (20, flags),
            (24, 0),
        ] {
            fw::wr32(b, o, v).map_err(|_| EINVAL)?;
        }
        let (res, _) = self.rpc_scratch(function::DUP_OBJECT, DUP_PAYLOAD_BYTES)?;
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        Ok(if res != 0 {
            res
        } else {
            fw::rd32(b, 24).unwrap_or(0x40)
        })
    }

    /// A control on GSP-RM's internal subdevice (the kernel side's own queries); RM errors as `EREMOTEIO`.
    #[inline(never)]
    pub(crate) fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<(), i32> {
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
        match self.rm_control(c, s, cmd, params)? {
            0 => Ok(()),
            st => {
                ga10x_gsp::error(
                    self.pci,
                    b"internal control failed (command, status)\0",
                    u64::from(cmd),
                    u64::from(st),
                    0,
                    0,
                );
                Err(EREMOTEIO)
            }
        }
    }

    // ---- facts from GSP-RM at boot ----
    #[inline(never)]
    fn static_info(&mut self) -> Result<fw::StaticInfo, i32> {
        let b = self.scratch(fw::static_info::BYTES)?;
        let _ = b;
        let (res, n) = self.rpc_scratch(function::GET_GSP_STATIC_INFO, fw::static_info::BYTES)?;
        if res != 0 || n < fw::static_info::BYTES {
            ga10x_gsp::error(
                self.pci,
                b"GET_GSP_STATIC_INFO (result, length)\0",
                u64::from(res),
                n as u64,
                0,
                0,
            );
            return Err(EIO);
        }
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        let s = fw::parse_static_info(&b[..fw::static_info::BYTES]).map_err(|_| EIO)?;
        ga10x_gsp::note(
            self.pci,
            b"static info: FB length, heap base, limit, BAR1 root\0",
            s.fb_length,
            s.heap_base,
            s.heap_limit,
            s.bar1_pde,
        );
        ga10x_gsp::note(
            self.pci,
            b"static info: internal client, device, subdevice, engineCaps[0]\0",
            u64::from(s.client),
            u64::from(s.device),
            u64::from(s.subdevice),
            u64::from(s.engine_caps[0]),
        );
        Ok(s)
    }

    /// `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO` (0x20800a32): `engineContextBuffersInfo[8][0x1a]`
    /// of { size, alignment }; GR0's kept. Also queries `0x20800a2a` (`max_subctx` at `+0x164`) and
    /// `0x20800a48` (`bPerSubctxHeaderSupported`) as in `kgraphicsLoadStaticInfo_KERNEL`. Then the global buffers.
    #[inline(never)]
    fn gr_buffer_info(&mut self) -> Result<(), i32> {
        let mut p = crate::ga10x_mem::params(0xe80)?;
        self.internal_control(0x2080_0a32, &mut p.get()[..0x680])?;
        {
            let b = p.get();
            for i in 0..GR_ENGINE_IDS {
                self.gr_size[i] = fw::rd32(b, 8 * i).unwrap_or(0);
                self.gr_align[i] = fw::rd32(b, 8 * i + 4).unwrap_or(0);
            }
        }
        // The R620 session sizes its channel groups' context buffers itself (`ga10x_objects::r620_ctx_sizes`, from
        // `max_subctx`, which `r620_prepare` reads), so these two GA10x-layer queries stay off its runtime worker.
        if !self.r620 {
            {
                let b = &mut p.get()[..0xe80];
                fw::zero(b);
                let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
                if self.rm_control(c, s, 0x2080_0a2a, b)? == 0 {
                    self.gr_max_subctx = fw::rd32(b, 0x164).unwrap_or(0);
                }
            }
            {
                let b = &mut p.get()[..8];
                fw::zero(b);
                let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
                if self.rm_control(c, s, 0x2080_0a48, b)? == 0 {
                    self.gr_per_subctx_header = fw::rd8(b, 0).unwrap_or(0) != 0;
                }
            }
        }
        let ctx = self.ctx_sizes();
        ga10x_gsp::note(
            self.pci,
            b"GR0 context buffers: main, PM, patch, FECS event\0",
            ctx[0],
            ctx[1],
            ctx[2],
            u64::from(self.gr_size[0x17]),
        );
        const IDS: [usize; 6] = [3, 4, 5, 6, 10, 11];
        const ENG: [usize; 6] = [0x11, 0x12, 0x13, 0x14, 0x18, 0x18];
        for i in 0..6 {
            let sz = fw::align_up(u64::from(self.gr_size[ENG[i]]), 0x1000);
            self.gr_global_size[IDS[i]] = sz;
            if sz != 0 && self.gr_global_pa[IDS[i]] == 0 {
                let align = u64::from(self.gr_align[ENG[i]]).max(0x1000);
                self.gr_global_pa[IDS[i]] = self.mem.alloc(sz, align).ok_or(ENOMEM)?;
            }
        }
        let fecs = fw::align_up(u64::from(self.gr_size[0x17]), 0x1000);
        self.gr_global_size[9] = fecs;
        if fecs != 0 && self.gr_global_pa[9] == 0 {
            self.gr_global_pa[9] = self.sys.alloc(fecs)?;
        }
        Ok(())
    }

    /// `NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE` (0x20801112): baseIndex, numEntries, bMore, then 32 entries of
    /// { engineData[16] (RM_ENGINE_TYPE 2, RUNLIST 3), pbdmaIds[2], pbdmaFaultIds[2], numPbdmas, engineName[16] }.
    #[inline(never)]
    fn device_info(&mut self) -> Result<(), i32> {
        const LEN: usize = 0xc + 32 * 100;
        let mut p = crate::ga10x_mem::params(LEN)?;
        let mut base = 0u32;
        for _ in 0..4 {
            let b = p.get();
            fw::zero(b);
            fw::wr32(b, 0, base).map_err(|_| EINVAL)?;
            self.internal_control(0x2080_1112, &mut b[..LEN])?;
            let n = fw::rd32(b, 4).unwrap_or(0).min(32);
            for i in 0..n as usize {
                let e = 0xc + 100 * i;
                let t = fw::rd32(b, e + 8).unwrap_or(u32::MAX) as usize;
                let rl = fw::rd32(b, e + 12).unwrap_or(0);
                if t < self.runlist.len() {
                    self.runlist[t] = rl as u8;
                    self.runlist_valid[t] = true;
                }
            }
            if fw::rd8(b, 8).unwrap_or(0) == 0 {
                break;
            }
            base += n;
        }
        ga10x_gsp::note(
            self.pci,
            b"runlists: GR0, CE2, CE3\0",
            u64::from(self.runlist[1]),
            u64::from(self.runlist[0xb]),
            u64::from(self.runlist[0xc]),
            0,
        );
        Ok(())
    }
    /// The 620 device info table (`NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE`, 108-byte entries with engineData[18],
    /// `gsp_objects::device_info_entry`): the runlist of each RM engine type and the engines' PBDMAs.
    #[inline(never)]
    fn device_info_620(&mut self) -> Result<(), i32> {
        const LEN: usize = objabi::DEVICE_INFO_TABLE_PARAMS_620;
        let mut p = crate::ga10x_mem::params(LEN)?;
        let mut base = 0u32;
        self.num_engines = 0;
        for _ in 0..R620_DEVICE_INFO_PAGES {
            let b = p.get();
            fw::zero(b);
            fw::wr32(b, 0, base).map_err(|_| EINVAL)?;
            self.internal_control(objabi::DEVICE_INFO_TABLE_CMD, &mut b[..LEN])?;
            let Some((n, more)) = objabi::device_info_header(b) else {
                return Err(EIO);
            };
            for i in 0..n {
                let Some(e) = objabi::device_info_entry(b, i) else {
                    break;
                };
                let t = e.rm_engine_type as usize;
                if t < self.runlist.len() {
                    self.runlist[t] = e.runlist as u8;
                    self.runlist_valid[t] = true;
                }
                if self.num_engines < self.engines.len() {
                    self.engines[self.num_engines] = e;
                    self.num_engines += 1;
                }
            }
            if !more || n == 0 {
                break;
            }
            base = base.saturating_add(objabi::DEVICE_INFO_ENTRIES as u32);
        }
        ga10x_gsp::note(
            self.pci,
            b"R620 device info: engines, runlists GR0, CE2, CE3\0",
            self.num_engines as u64,
            u64::from(self.runlist[1]),
            u64::from(self.runlist[0xb]),
            u64::from(self.runlist[0xc]),
        );
        Ok(())
    }

    /// `NV2080_CTRL_GR_INFO_INDEX_MAX_SUBCONTEXT_COUNT` of GR0 from `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_INFO`
    /// (0x20800a2a, engine 0's list first), as `kgraphicsGetMainCtxBufferSize` reads it (kernel_graphics.c:1771). 64
    /// (the Ampere / Ada maximum) when GSP-RM reports nothing usable.
    #[inline(never)]
    fn gr_max_subctx(&mut self) -> u32 {
        const LEN: usize = 8 * 0x3f * 8;
        let Ok(mut p) = crate::ga10x_mem::params(LEN) else {
            return objabi::MAX_SUBCONTEXTS;
        };
        if self
            .internal_control(0x2080_0a2a, &mut p.get()[..LEN])
            .is_err()
        {
            return objabi::MAX_SUBCONTEXTS;
        }
        // table reads of the same reply, kept for the R620 replayable fault buffer (managed plan S3b)
        self.gr_litter_gpcs =
            objabi::gr_info_value(p.get(), objabi::GR_INFO_INDEX_LITTER_NUM_GPCS).unwrap_or(0);
        self.gr_litter_tpc_per_gpc =
            objabi::gr_info_value(p.get(), objabi::GR_INFO_INDEX_LITTER_NUM_TPC_PER_GPC)
                .unwrap_or(0);
        match objabi::gr_info_value(p.get(), objabi::GR_INFO_INDEX_MAX_SUBCONTEXT_COUNT) {
            Some(n) if n != 0 && n <= objabi::MAX_SUBCONTEXTS => n,
            _ => objabi::MAX_SUBCONTEXTS,
        }
    }

    /// The device info table stage of [`Self::r620_prepare`] alone (`NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE`, every
    /// page): the engines with their runlists and PBDMAs, which the VRAM scrubber picks its copy engine from
    /// (`ce_utils::select_scrub_ce`, scrub plan S10) without GR0's context-buffer info and the allocation and fill of
    /// the global GR buffers (`gr_buffer_info`), which the scrubber does not use. Done once per session; a failed
    /// attempt runs again on the next call, and `r620_prepare` then reuses the table. RPCs through the runtime worker:
    /// an RM API caller only, never the worker.
    #[inline(never)]
    pub(crate) fn r620_devinfo(&mut self) -> Result<(), i32> {
        if !self.r620 {
            return Err(EINVAL);
        }
        if !self.r620_devinfo_done {
            self.device_info_620()?;
            self.r620_devinfo_done = true;
        }
        Ok(())
    }

    /// The R620 session's facts and buffers for GSP-RM objects, once, from the first channel group / channel / GR
    /// object a client allocates (an RM API caller, never the runtime worker: these are RPCs through it): the system
    /// memory pool for method buffers, GR0's context-buffer sizes and the global GR buffers
    /// (`kgraphicsAllocGrGlobalCtxBuffers`; sizes from `INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO`, never GA102's),
    /// the device info table and GR0's subcontext count. A failure is remembered and the next allocation tries again.
    #[inline(never)]
    pub(crate) fn r620_prepare(&mut self) -> Result<(), i32> {
        if !self.r620 || self.r620_ready {
            return Ok(());
        }
        let r = (|| {
            if !self.sys.is_open() {
                self.sys.open(self.pci)?;
            }
            // Each stage is done once it returned success, not once its first fields are set: `gr_size` is stored
            // before the global buffers are allocated, `num_engines` grows page by page. Running one again is safe
            // (each global buffer is allocated only while its address is 0; the device info starts over).
            if !self.r620_gr_done {
                self.gr_buffer_info()?;
                self.r620_gr_done = true;
            }
            self.r620_devinfo()?;
            self.max_subctx = self.gr_max_subctx();
            Ok(())
        })();
        match r {
            Ok(()) => {
                self.r620_ready = true;
                self.r620_prep_error = 0;
                ga10x_gsp::note(
                    self.pci,
                    b"R620 GSP-client objects ready: main ctx, PM, patch, subcontexts\0",
                    u64::from(self.gr_size[0]),
                    u64::from(self.gr_size[9]),
                    u64::from(self.gr_size[0x10]),
                    u64::from(self.max_subctx),
                );
            }
            Err(e) => {
                self.r620_prep_error = e;
                ga10x_gsp::error(
                    self.pci,
                    b"R620 GSP-client objects: setup failed (error)\0",
                    e as u64,
                    0,
                    0,
                    0,
                );
            }
        }
        r
    }

    #[inline(never)]
    fn boot_rm(&mut self) -> Result<(), i32> {
        let info = self.static_info()?;
        let mut pci = PciInfo::default();
        if unsafe { nv_rs_ga10x_pci_info(self.pci, &mut pci) } != 0 {
            return Err(ENODEV);
        }
        self.mem.init(self.pci, info, pci.bar[1], pci.bar_len[1])?;
        ga10x_gsp::note(
            self.pci,
            b"heap split: user video memory to, kernel-side from, to\0",
            self.mem.client_last,
            self.mem.int_floor,
            self.mem.int_top,
            0,
        );
        self.mem.bar1_identity()?;
        self.sys.open(self.pci)?;
        self.gr_buffer_info()?;
        self.device_info()?;
        // events are an optimization (libcuda falls back to its own timeouts): a failure only turns them off
        if let Err(e) = crate::ga10x_events::setup(self) {
            ga10x_gsp::error(self.pci, b"events off (error)\0", e as u64, 0, 0, 0);
        }
        Ok(())
    }

    /// The kernel-side objects and video memory go (the events first).
    #[inline(never)]
    fn teardown_objects(&mut self) {
        crate::ga10x_events::stop(self);
        crate::ga10x_objects::release_all(self);
        for i in [3usize, 4, 5, 6, 10, 11] {
            let (pa, sz) = (self.gr_global_pa[i], self.gr_global_size[i]);
            self.mem.free(pa, sz);
            self.gr_global_pa[i] = 0;
        }
        self.mem.fini();
    }

    /// Everything goes: the kernel-side objects, the events, the memory, then GSP-RM itself.
    #[inline(never)]
    fn teardown(&mut self) {
        self.teardown_objects();
        if !self.gsp.is_null() {
            let gsp = unsafe { &mut *self.gsp };
            gsp.fini();
            if gsp.dma_closed() {
                // GSP-RM and the falcons are stopped: the system memory of the GPU's objects can go too
                self.sys.close();
                drop(unsafe { Heap::from_raw(self.gsp) });
            } else {
                ga10x_gsp::error(
                    self.pci,
                    b"GSP-RM not confirmed stopped: its system memory is kept\0",
                    0,
                    0,
                    0,
                    0,
                );
            }
            self.gsp = ptr::null_mut();
        }
        ga10x_gsp::free(self.scratch);
        self.scratch = ptr::null_mut();
    }
}

// ---- the slot table ----

/// The GA10x GPU `gpu_id`, once published.
pub(crate) fn get(gpu_id: u32) -> Option<&'static mut Ga10xGpu> {
    for s in SLOTS.iter() {
        if s.state.load(Ordering::Acquire) == ACTIVE && s.gpu_id.load(Ordering::Relaxed) == gpu_id {
            let p = s.gpu.load(Ordering::Relaxed);
            if !p.is_null() {
                return Some(unsafe { &mut *p });
            }
        }
    }
    None
}

/// `f` on every published GA10x GPU. The caller holds the RM API node's lock (a GPU is freed only under it).
pub(crate) fn each_active(mut f: impl FnMut(&mut Ga10xGpu)) {
    for s in SLOTS.iter() {
        if s.state.load(Ordering::Acquire) == ACTIVE {
            let p = s.gpu.load(Ordering::Relaxed);
            if !p.is_null() {
                f(unsafe { &mut *p });
            }
        }
    }
}

/// Module parameter `ga10x_gsp` (default on): off sends a GA10x GPU down gsp_bringup's own path.
pub(crate) fn gsp_enabled() -> bool {
    unsafe { nv_rs_ga10x_gsp_enabled() }
}

/// Whether any GA10x GPU is published.
pub(crate) fn any_active() -> bool {
    SLOTS
        .iter()
        .any(|s| s.state.load(Ordering::Acquire) == ACTIVE)
}

pub(crate) fn is_ga10x(gpu_id: u32) -> bool {
    get(gpu_id).is_some()
}
#[inline(never)]
fn boot(pci: *mut c_void, gpu_id: u32) -> Result<(), i32> {
    // reserve a slot first: a second boot cannot take it, and readers do not see it until it is complete
    let slot = SLOTS
        .iter()
        .find(|s| {
            s.state
                .compare_exchange(FREE, BOOTING, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        })
        .ok_or(-28)?;
    // first opens are serialized per GPU; if two ever race anyway, at least one sees the other here and backs off
    // instead of booting GSP-RM twice (SeqCst: each store is ordered before the other side's loads)
    slot.gpu_id.store(gpu_id, Ordering::SeqCst);
    let twin = SLOTS.iter().any(|o| {
        !ptr::eq(o, slot)
            && o.state.load(Ordering::SeqCst) != FREE
            && o.gpu_id.load(Ordering::SeqCst) == gpu_id
    });
    if twin {
        slot.state.store(FREE, Ordering::Release);
        return Err(EBUSY);
    }
    let r = (|| -> Result<*mut Ga10xGpu, i32> {
        // Safety: Ga10xGpu is valid all-zero (integers, bools, raw pointers, and the all-zero parts below).
        let mut h = unsafe { Heap::<Ga10xGpu>::zeroed() }.ok_or(ENOMEM)?;
        let g = h.get();
        g.gpu_id = gpu_id;
        g.pci = pci;
        g.scratch = ga10x_gsp::alloc_zeroed(SCRATCH_BYTES);
        if g.scratch.is_null() {
            return Err(ENOMEM);
        }
        g.gsp = ga10x_gsp::boot(pci)
            .inspect_err(|_| ga10x_gsp::free(g.scratch))?
            .into_raw();
        if let Err(e) = g.boot_rm() {
            ga10x_gsp::error(
                pci,
                b"kernel-side RM setup failed: GSP-RM unloaded (error)\0",
                e as u64,
                0,
                0,
                0,
            );
            g.teardown();
            return Err(e);
        }
        Ok(h.into_raw())
    })();
    match r {
        Ok(p) => {
            slot.gpu.store(p, Ordering::Relaxed);
            slot.state.store(ACTIVE, Ordering::Release);
            Ok(())
        }
        Err(e) => {
            slot.state.store(FREE, Ordering::Release);
            Err(e)
        }
    }
}

/// The facts nvdriver's RM API node needs about the GPU: the user video-memory range and the UUID.
#[inline(never)]
fn publish_facts(gpu_id: u32) {
    // the GPU is looked up and read under the lock: its removal (`end`) frees it under the same lock
    unsafe { nv_rs_rmapi_node_lock() };
    if let Some(g) = get(gpu_id) {
        let (base, last, uuid) = (g.mem.info.heap_base, g.mem.client_last, g.mem.info.uuid);
        unsafe { crate::rmapi_node::ga10x_facts(gpu_id, base, last, uuid) };
    }
    unsafe { nv_rs_rmapi_node_unlock() };
}

/// The first runtime open of a GA10x GPU (`boot_gsp_rm`): GSP-RM up (or already up), the facts published, then the
/// runtime thread parks like nvdriver's GV100 one; GSP-RM stays up until the GPU is removed.
#[inline(never)]
pub(crate) fn open(pci: *mut c_void, level: u32) -> Result<(), i32> {
    let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
    if get(gpu_id).is_none() {
        boot(pci, gpu_id)?;
    }
    publish_facts(gpu_id);
    if level >= 9 {
        unsafe {
            nv_rs_rm_api_lock();
            nv_rs_runtime_park(pci);
            nv_rs_rm_api_unlock();
        }
    }
    Ok(())
}

/// The GPU goes away (`nv_rs_rmapi_gpu_remove`, under the RM API node's lock): GSP-RM unloads, all state goes.
#[inline(never)]
pub(crate) fn end(gpu_id: u32) {
    for s in SLOTS.iter() {
        if s.gpu_id.load(Ordering::Relaxed) != gpu_id
            || s.state
                .compare_exchange(ACTIVE, ENDING, Ordering::AcqRel, Ordering::Relaxed)
                .is_err()
        {
            continue;
        }
        let p = s.gpu.swap(ptr::null_mut(), Ordering::AcqRel);
        if let Some(mut h) = unsafe { Heap::from_raw(p) } {
            h.get().teardown();
            drop(h);
        }
        s.state.store(FREE, Ordering::Release);
    }
}

/// The kernel-side layer of a GPU the R620 runtime runs (`gsp_client.rs`): the same state as a GA10x one, with the
/// R620 static info (`R620ClientInfo::ga10x_static_info`) and the runtime worker as transport. Only the memory side
/// is set up here: the kernel-side video memory split off the top of the heap (`Ga10xMem::init`). The object tables
/// start empty; the GR buffers, the device info, the golden context and the events come with the objects routed
/// through this layer. Runs on the runtime worker. On an error nothing is left.
#[inline(never)]
pub(crate) fn new_r620(
    pci: *mut c_void,
    gpu_id: u32,
    info: fw::StaticInfo,
    bar1_phys: u64,
    bar1_size: u64,
) -> Result<*mut Ga10xGpu, i32> {
    // Safety: Ga10xGpu is valid all-zero (integers, bools, raw pointers, and the all-zero parts below).
    let mut h = unsafe { Heap::<Ga10xGpu>::zeroed() }.ok_or(ENOMEM)?;
    let g = h.get();
    g.gpu_id = gpu_id;
    g.pci = pci;
    g.r620 = true;
    g.scratch = ga10x_gsp::alloc_zeroed(SCRATCH_BYTES);
    if g.scratch.is_null() {
        return Err(ENOMEM);
    }
    g.mem.r620 = true;
    if let Err(e) = g.mem.init(pci, info, bar1_phys, bar1_size) {
        g.teardown();
        return Err(e);
    }
    Ok(h.into_raw())
}

/// An R620 GPU's layer stops (the runtime stops, before GSP-RM unloads): its kernel-side objects and video memory are
/// released. The video memory it handed GSP-RM is not touched (GSP-RM unloads next); nothing allocates from it again.
/// The system memory GSP-RM got (method buffers, the FECS event buffer) stays until [`end_r620`].
///
/// # Safety
/// `p` came from [`new_r620`] and is no longer published.
#[inline(never)]
pub(crate) unsafe fn end_r620_objects(p: *mut Ga10xGpu) {
    if p.is_null() {
        return;
    }
    unsafe { &mut *p }.teardown_objects();
}

/// An R620 GPU's layer goes, after GSP-RM's unload: its system memory, the VRAM scrubber's channel buffer
/// (`ga10x_scrub::end`), the UVM channel's (`ga10x_uvmch::end`) and the client pages its last channels held (`ga10x_objects::drop_stale_pins`) are freed when
/// GSP-RM confirmed the stop (`gsp_stopped`; otherwise they are kept, as the GA10x teardown keeps its memory), then the
/// rest.
///
/// # Safety
/// `p` came from [`new_r620`], went through [`end_r620_objects`] and is not used again.
#[inline(never)]
pub(crate) unsafe fn end_r620(p: *mut Ga10xGpu, gsp_stopped: bool) {
    if let Some(mut h) = unsafe { Heap::from_raw(p) } {
        let g = h.get();
        crate::ga10x_scrub::end(g, gsp_stopped);
        crate::ga10x_uvmch::end(g, gsp_stopped);
        if gsp_stopped {
            crate::ga10x_objects::drop_stale_pins(g);
            g.sys.close();
        } else if g.sys.is_open() {
            ga10x_gsp::error(
                g.pci,
                b"R620 GSP-RM not confirmed stopped: the objects' system memory is kept\0",
                0,
                0,
                0,
                0,
            );
        }
        ga10x_gsp::free(g.scratch);
        g.scratch = ptr::null_mut();
        drop(h);
    }
}

/// Every GA10x GPU ends (module unload).
pub(crate) fn end_all() {
    for s in SLOTS.iter() {
        if s.state.load(Ordering::Acquire) == ACTIVE {
            end(s.gpu_id.load(Ordering::Relaxed));
        }
    }
}

pub(crate) fn status_to_errno(st: u32) -> i32 {
    if st == 0 {
        0
    } else {
        EREMOTEIO
    }
}
