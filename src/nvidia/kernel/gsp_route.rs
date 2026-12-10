//! Per-GPU routing of RM escapes for GA10x GPUs run by GSP-RM (`ga10x.rs`), as NVIDIA's split RM does it.
//!
//! Every escape goes to nvdriver's own server (`Node`) first. Devices (0x80) and subdevices (0x2080) made on a GA10x
//! GPU are mirrored into its GSP-RM with the same client / object handles (the client itself is created there on
//! first use per GPU, as NVIDIA's kernel side does for its `RS_FLAGS_ALLOC_RPC_TO_PHYS_RM` classes), and so are the
//! objects that only GSP-RM can run (channel groups, context shares, channels, compute and copy objects, events, the
//! debugger, BinaryApi): those get their kernel-side parts from `ga10x_objects.rs`. Controls aimed at a mirrored
//! object go to GSP-RM after the checks NVIDIA's kernel side makes before it routes one (`rmControlValidateClient
//! PrivilegeAccess`, `serverControl_ValidateCookie`: INTERNAL controls refused, PRIVILEGED ones for root only,
//! controls marked neither NON_PRIVILEGED nor PRIVILEGED kernel-only; the parameter size; the caller owns the
//! client); the controls that are the kernel side's own are answered here; when GSP-RM refuses one, nvdriver's own
//! answer is used. Frees and file closes are mirrored. All entry points run under the RM API node's lock.
//!
//! The R620 Ada session (`gsp_client.rs`) goes through the same layer with GSP-RM 620's parameter blocks
//! (`nv_rs_core::gpu::gsp_objects`). Its client roots, devices, subdevices and VA spaces are mirrored by the R620
//! forwarder (`gsp_bringup::r620_post_execute`, lazily, before its first request for the client); here they are *lazy*
//! mirrors that anchor the objects only GSP-RM runs, and their controls stay with the forwarder except the few the
//! kernel side answers. The objects only GSP-RM runs (channel groups, context shares, channels, GR and copy objects,
//! the debugger, events below them) are created here after the forwarder mirrored their client, freed here, and their
//! controls answered as NVIDIA's CPU-RM does (`gsp_objects::object_control`). A failed GSP-RM allocation takes the
//! local placeholder back, as stock never creates the object.
use core::sync::atomic::{AtomicU32, Ordering};

use crate::ga10x::{self, Ga10xGpu};
use crate::ga10x_objects as objs;
use crate::gsp_client;
use crate::rmapi_node::Node;
use nv_rs_core::gpu::ga10x_gsp as fw;
use nv_rs_core::gpu::gsp_objects::{self as objabi, ObjectControl};

unsafe extern "C" {
    fn nv_rs_ga10x_note(
        pci: *mut core::ffi::c_void,
        what: *const u8,
        a: u64,
        b: u64,
        c: u64,
        d: u64,
    );
    fn nv_rs_ga10x_route_trace() -> bool;
    fn nv_rs_os_capable_admin() -> bool;
    fn nv_rs_rmapi_os_page_dma(gpu_id: u32, token: u64, page_index: u64, dma: *mut u64) -> u32;
    fn nv_rs_rmapi_file_post(owner: u64);
}

const CLASS_ROOT: u32 = 0;
const ST_INSUFFICIENT_RESOURCES: u32 = 0x1a;
const ST_INSUFFICIENT_PERMISSIONS: u32 = 0x1b;
const ST_INVALID_ARGUMENT: u32 = 0x1f;
const ST_INVALID_STATE: u32 = 0x40;
const ST_NOT_SUPPORTED: u32 = 0x56;
const ST_NO_MEMORY: u32 = 0x51;

const RMCTRL_PRIVILEGED: u32 = 0x4;
const RMCTRL_NON_PRIVILEGED: u32 = 0x8;
const RMCTRL_INTERNAL: u32 = 0x80;

/// Multi-generation GSP-RM channel (GPFIFO) classes (Turing through Blackwell).
#[inline]
fn is_gsp_channel_class(class: u32) -> bool {
    matches!(class, 0xc46f | 0xc56f | 0xc86f | 0xc96f | 0xca6f)
}

/// Multi-generation GSP-RM GR compute / 3D classes (Turing through Blackwell).
#[inline]
fn is_gsp_gr_class(class: u32) -> bool {
    matches!(
        class,
        0xc5c0
            | 0xc6c0
            | 0xc7c0
            | 0xc9c0
            | 0xcbc0
            | 0xcdc0
            | 0xcec0
            | 0xc597
            | 0xc697
            | 0xc797
            | 0xc997
            | 0xcb97
            | 0xcd97
            | 0xce97
    )
}

/// Multi-generation GSP-RM copy engine classes (Turing through Blackwell).
#[inline]
fn is_gsp_copy_class(class: u32) -> bool {
    matches!(class, 0xc5b5 | 0xc6b5 | 0xc7b5 | 0xc8b5 | 0xc9b5 | 0xcab5)
}

/// Multi-generation GSP-RM media engine classes (NVDEC, NVENC, NVJPG, OFA).
#[inline]
fn is_gsp_media_class(class: u32) -> bool {
    fw::is_gsp_media_class(class)
}

fn trace(what: &'static [u8], a: u32, b: u32, c: u32, d: u32) {
    unsafe {
        if nv_rs_ga10x_route_trace() {
            nv_rs_ga10x_note(
                core::ptr::null_mut(),
                what.as_ptr(),
                u64::from(a),
                u64::from(b),
                u64::from(c),
                u64::from(d),
            );
        }
    }
}

fn err(r: Result<u32, i32>) -> u32 {
    match r {
        Ok(st) => st,
        Err(e) => 0x8000_0000 | e as u32,
    }
}

/// An escape's status for a transport failure.
fn status(r: Result<u32, i32>) -> u32 {
    match r {
        Ok(st) => st,
        Err(_) => ST_INVALID_STATE,
    }
}

#[derive(Clone, Copy)]
struct Mirror {
    used: bool,
    gpu: u32,
    owner: u64,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    /// An object of the R620 session the R620 forwarder mirrors (root, device, subdevice, VA space): its GSP-RM side
    /// is created by the forwarder and freed through it ([`r620_free_lazy`]).
    lazy: bool,
}

const EMPTY: Mirror = Mirror {
    used: false,
    gpu: 0,
    owner: 0,
    client: 0,
    parent: 0,
    object: 0,
    class: 0,
    lazy: false,
};
// One CUDA context makes about 86 GSP-RM objects (3 TSGs, 3 context shares, 32 channels, 16 compute and 32 copy
// objects; RTX 4090, libcuda 620.73.04), so 1024 entries capped a process at about 11 contexts and
// cuda_dynamic_scale_stress (24 at once) failed with NO_MEMORY. Stock RM has no such limit; 8192 entries (about
// 40 bytes each) allow about 95 contexts on the R620 GPU.
const MAX_MIRRORS: usize = 8192;
static mut MIRRORS: [Mirror; MAX_MIRRORS] = [EMPTY; MAX_MIRRORS];
/// One past the highest slot of [`MIRRORS`] in use: every slot from here on is unused, so the scans of the table
/// ([`live`]) stop here instead of walking all 8192 slots for a few hundred mirrors. [`add`], the only place that sets
/// `used`, raises it; [`trim_mirrors`] lowers it after every clear. Both run under the RM API node's lock, as every
/// other use of the table does.
static mut MIRRORS_HWM: usize = 0;

fn table() -> &'static mut [Mirror; MAX_MIRRORS] {
    unsafe { &mut *core::ptr::addr_of_mut!(MIRRORS) }
}

/// The slots of [`MIRRORS`] that can be in use ([`MIRRORS_HWM`]): what every scan of the table goes over. Slots are
/// still found in index order, so every first match is the one a scan of the whole table finds.
fn live() -> &'static mut [Mirror] {
    let n = unsafe { MIRRORS_HWM }.min(MAX_MIRRORS);
    &mut table()[..n]
}

/// Lowers [`MIRRORS_HWM`] past the unused slots at its end, after mirrors were dropped.
fn trim_mirrors() {
    let t = table();
    let mut n = unsafe { MIRRORS_HWM }.min(MAX_MIRRORS);
    while n > 0 && !t[n - 1].used {
        n -= 1;
    }
    unsafe { MIRRORS_HWM = n };
}

fn rd(b: &[u8], off: usize) -> u32 {
    fw::rd32(b, off).unwrap_or(0)
}

fn rd64(b: &[u8], off: usize) -> u64 {
    fw::rd64(b, off).unwrap_or(0)
}

/// Translates Volta/Pascal block-linear PTE kind values into Turing–Blackwell MMU v2 kinds
/// (`tu102/dev_mmu.h:98-99`: `NV_MMU_PTE_KIND_GENERIC_MEMORY = 0x06`).
#[inline]
const fn turing_pte_kind(kind: u8) -> u8 {
    match kind {
        0xfe => 0x06,
        0xca => 0x0f,
        other => other,
    }
}

/// Unwraps `Kind::ContextDma` (`0x2`) to its underlying memory handle (`entry.instance`).
fn unwrap_memory_handle(node: &Node, client: u32, handle: u32) -> u32 {
    if handle == 0 {
        return 0;
    }
    if let Some(entry) = node.classes.find(client, handle)
        && entry.kind == nv_rs_core::rmapi::gpu::Kind::ContextDma
        && entry.instance != 0
    {
        return entry.instance;
    }
    handle
}

/// The GSP-client layer of `gpu`: a GA10x GPU, or the R620 session's GPU when its layer is up.
fn layer(gpu: u32) -> Option<&'static mut Ga10xGpu> {
    ga10x::get(gpu).or_else(|| gsp_client::r620_get(gpu))
}

/// Whether escapes go through this file: a GA10x GPU is up, or an R620 session runs.
pub(crate) fn active() -> bool {
    ga10x::any_active() || gsp_client::r620_running()
}

/// R620 events forwarded with `NV01_EVENT_CLIENT_RM` that GSP-RM may post back: while there are any, the runtime
/// worker drains GSP-RM's message queue often (`gsp_bringup::r620_runtime_park`).
static R620_EVENTS: AtomicU32 = AtomicU32::new(0);

/// Whether R620 events GSP-RM posts back exist (read by the runtime worker without the node lock).
pub(crate) fn r620_events_live() -> bool {
    R620_EVENTS.load(Ordering::Relaxed) != 0
}

/// Recounts the R620 event mirrors after the table changed, detaching the R620 non-stall IRQ
/// source once no R620 event mirrors remain (releasing `/proc/interrupts` and `THIS_MODULE` when idle).
fn recount_r620_events() {
    let n = live()
        .iter()
        .filter(|m| m.used && m.class == 0x79 && gsp_client::r620_gpu(m.gpu))
        .count();
    R620_EVENTS.store(n as u32, Ordering::Relaxed);
    if n == 0
        && let Some(g) = gsp_client::r620_any()
    {
        crate::ga10x_events::r620_detach_nonstall_irq(g);
    }
}

/// The classes only GSP-RM runs on the R620 session, created by this layer: the ones nvdriver's server keeps a
/// `GspObject` placeholder for (channel group, context share, AMPERE_CHANNEL_GPFIFO_A, ADA_COMPUTE_A, ADA_A,
/// AMPERE_DMA_COPY_B; `rmapi::gpu::r620_gsp_object_class`).
pub(crate) fn r620_layer_class(class: u32) -> bool {
    nv_rs_core::rmapi::gpu::r620_gsp_object_class(class)
}

fn wr(b: &mut [u8], off: usize, v: u32) {
    let _ = fw::wr32(b, off, v);
}

/// Parameter scratch for the GSP-side copies (all callers hold the RM API node's lock).
static mut SCRATCH: [u8; 4096] = [0; 4096];

fn scratch(len: usize) -> &'static mut [u8] {
    let b = unsafe { &mut *core::ptr::addr_of_mut!(SCRATCH) };
    let b = &mut b[..len.min(4096)];
    fw::zero(b);
    b
}

/// A mirrored object (not a client root).
fn find(client: u32, object: u32) -> Option<Mirror> {
    live()
        .iter()
        .find(|m| m.used && m.client == client && m.object == object && m.class != CLASS_ROOT)
        .copied()
}

fn find_root(gpu: u32, client: u32) -> Option<Mirror> {
    live()
        .iter()
        .find(|m| m.used && m.class == CLASS_ROOT && m.gpu == gpu && m.client == client)
        .copied()
}

/// Takes the lowest unused slot, the one a scan of the whole table finds: a hole below [`MIRRORS_HWM`], else the slot
/// at the mark (which moves up), else none (the table is full).
fn add(m: Mirror) -> bool {
    let hwm = unsafe { MIRRORS_HWM }.min(MAX_MIRRORS);
    let t = table();
    let slot = match t[..hwm].iter().position(|e| !e.used) {
        Some(slot) => slot,
        None if hwm < MAX_MIRRORS => {
            unsafe { MIRRORS_HWM = hwm + 1 };
            hwm
        }
        None => return false,
    };
    t[slot] = Mirror { used: true, ..m };
    true
}

/// Records a new GSP-RM object; with the table full it is freed in GSP-RM again and the escape fails.
fn record(g: &mut Ga10xGpu, m: Mirror) -> Result<(), u32> {
    if add(m) {
        return Ok(());
    }
    let _ = g.rm_free(m.client, m.parent, m.object);
    objs::obj_free(g, m.client, m.object);
    Err(ST_NO_MEMORY)
}

/// The handles [`drop_subtree`] removed, level by level: at most every mirror once, and the dropped object. All
/// callers hold the RM API node's lock.
static mut DROPPED: [u32; MAX_MIRRORS + 1] = [0; MAX_MIRRORS + 1];

/// What goes with the mirror `e` of `client` on `gpu`: the forwarder's record and the notification actions of a
/// lazy one, and its kernel-side state when `g` is given (GSP-RM confirmed the free).
fn release_mirror(g: Option<&mut Ga10xGpu>, gpu: u32, client: u32, e: &Mirror) {
    if e.lazy {
        crate::gsp_bringup::r620_forget(client, e.object);
        forget_actions(gpu, client, Some(e.object));
    }
    if let Some(g) = g {
        objs::obj_free(g, client, e.object);
    }
}

/// Drops `object` of `client` on `gpu` and every mirror below it; their kernel-side state goes too when `g` is given
/// (GSP-RM confirmed the free). Level by level: each pass removes the mirrors whose parent the previous pass removed,
/// so a free costs a few scans of the table, not one scan of it per mirror of the client. The children of `object`
/// go only when no mirror of that handle is left (a client's root keeps its devices).
#[inline(never)]
fn drop_subtree(g: Option<&mut Ga10xGpu>, gpu: u32, client: u32, object: u32) {
    // nothing below adds a mirror, so the slots in use stay inside this snapshot of the mark
    let t = live();
    let dropped = unsafe { &mut *core::ptr::addr_of_mut!(DROPPED) };
    let mut g = g;
    for e in t.iter_mut() {
        if e.used
            && e.gpu == gpu
            && e.client == client
            && e.object == object
            && e.class != CLASS_ROOT
        {
            e.used = false;
            release_mirror(g.as_deref_mut(), gpu, client, e);
        }
    }
    if t.iter()
        .any(|p| p.used && p.gpu == gpu && p.client == client && p.object == object)
    {
        trim_mirrors();
        return;
    }
    // dropped[start..end]: the handles the last pass removed; this pass appends the ones it removes
    dropped[0] = object;
    let (mut start, mut end) = (0, 1);
    while start < end {
        let mut next = end;
        for i in 0..t.len() {
            let e = t[i];
            if !e.used
                || e.gpu != gpu
                || e.client != client
                || e.class == CLASS_ROOT
                || !dropped[start..end].contains(&e.parent)
            {
                continue;
            }
            t[i].used = false;
            release_mirror(g.as_deref_mut(), gpu, client, &e);
            if next < dropped.len() {
                dropped[next] = e.object;
                next += 1;
            }
        }
        (start, end) = (end, next);
    }
    trim_mirrors();
}

fn drop_client(gpu: u32, client: u32) {
    for e in live().iter_mut() {
        if e.used && e.gpu == gpu && e.client == client {
            e.used = false;
        }
    }
    trim_mirrors();
    forget_actions(gpu, client, None);
}

/// Forgets every mirror of `gpu` (its GSP-RM session ended). Under the RM API node's lock.
pub(crate) fn forget_gpu(gpu: u32) {
    for e in live().iter_mut() {
        if e.used && e.gpu == gpu {
            e.used = false;
        }
    }
    trim_mirrors();
    for a in actions().iter_mut() {
        if a.gpu == gpu {
            a.used = false;
        }
    }
    recount_r620_events();
}

// ---- the notification actions of the R620 session's subdevices ----

/// `Subdevice::notifyActions` of an R620 subdevice with at least one notifier enabled (DISABLE, the default, needs no
/// entry).
#[derive(Clone, Copy)]
struct Actions {
    used: bool,
    gpu: u32,
    client: u32,
    subdevice: u32,
    actions: objabi::NotifyActions,
}

const NO_ACTIONS: Actions = Actions {
    used: false,
    gpu: 0,
    client: 0,
    subdevice: 0,
    actions: objabi::NotifyActions::NONE,
};
const MAX_ACTIONS: usize = 64;
static mut ACTIONS: [Actions; MAX_ACTIONS] = [NO_ACTIONS; MAX_ACTIONS];

fn actions() -> &'static mut [Actions; MAX_ACTIONS] {
    unsafe { &mut *core::ptr::addr_of_mut!(ACTIONS) }
}

/// The actions of `client`'s subdevice `subdevice` (every subdevice of the client when `None`) go with it.
fn forget_actions(gpu: u32, client: u32, subdevice: Option<u32>) {
    for a in actions().iter_mut() {
        if a.used && a.gpu == gpu && a.client == client && subdevice.is_none_or(|s| s == a.subdevice) {
            a.used = false;
        }
    }
}

/// `NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION` on an R620 subdevice, as `subdeviceCtrlCmdEventSetNotification`
/// (subdevice_ctrl_event_kernel.c:83-154) runs on a GSP client: its checks (`gsp_objects::set_notification_check`),
/// GSP-RM's subdevice gets the control first (`IS_FW_CLIENT`, 112-122: its refusal is the answer, and GSP-RM posts
/// the subdevice's events from then on), then the action switch (`NotifyActions::transition`). The RM status.
#[inline(never)]
fn r620_set_notification(
    node: &Node,
    g: &mut Ga10xGpu,
    m: Mirror,
    client: u32,
    subdevice: u32,
    params: &mut [u8],
) -> u32 {
    let (event, action) = (rd(params, 0), rd(params, 4));
    let listed = node
        .classes
        .events
        .events
        .iter()
        .flatten()
        .any(|e| e.client == client && e.source == subdevice);
    if let Err(st) = objabi::set_notification_check(listed, event) {
        return st;
    }
    let st = crate::gsp_bringup::r620_mirror_client(client);
    if st != 0 {
        return st;
    }
    // The switch is worked out on the current actions, which GSP-RM's answer does not change (the table changes only
    // under the RM API node's lock, held here), so a new entry's slot is found before GSP-RM takes the change: with
    // the table full nothing is enabled there that this layer could not deliver. Its status still comes after
    // GSP-RM's, as stock orders them.
    let t = actions();
    let entry = t
        .iter()
        .position(|a| a.used && a.gpu == m.gpu && a.client == client && a.subdevice == subdevice);
    let mut now = entry.map_or(objabi::NotifyActions::NONE, |i| t[i].actions);
    let switched = now.transition(event, action);
    let slot = match entry {
        None if switched.is_ok() && !now.is_empty() => match t.iter().position(|a| !a.used) {
            Some(i) => Some(i),
            None => return ST_INSUFFICIENT_RESOURCES,
        },
        _ => None,
    };
    let st = status(g.rm_control(client, subdevice, objabi::SET_NOTIFICATION_CMD, params));
    if st != 0 {
        return st;
    }
    if let Err(st) = switched {
        return st;
    }
    match (entry, slot) {
        (Some(i), _) => {
            t[i].actions = now;
            t[i].used = !now.is_empty();
        }
        (None, Some(i)) => {
            t[i] = Actions {
                used: true,
                gpu: m.gpu,
                client,
                subdevice,
                actions: now,
            };
        }
        (None, None) => {}
    }
    0
}

#[inline(never)]
fn ensure_client(g: &mut Ga10xGpu, client: u32, owner: u64) -> bool {
    if find_root(g.gpu_id, client).is_some() {
        return true;
    }
    // NV0000_ALLOC_PARAMETERS: hClient, processID, processName[100], pOsPidInfo (8-aligned): 120 bytes
    let p = scratch(120);
    wr(p, 0, client);
    wr(p, 4, u32::MAX);
    fw::copy(&mut p[8..17], b"nvidia_rs");
    let r = g.rm_alloc(client, 0, client, CLASS_ROOT, p);
    trace(
        b"alloc client (client, status)\0",
        client,
        client,
        CLASS_ROOT,
        err(r),
    );
    if r != Ok(0) {
        return false;
    }
    let root = Mirror {
        used: true,
        gpu: g.gpu_id,
        owner,
        client,
        parent: 0,
        object: client,
        class: CLASS_ROOT,
        lazy: false,
    };
    if add(root) {
        return true;
    }
    let _ = g.rm_free(client, 0, client);
    false
}

/// NVIDIA's kernel-side checks for a control before it goes to GSP-RM. `Err(status)` to answer with.
#[inline(never)]
fn validate(cmd: u32, params_len: usize) -> Result<(), u32> {
    let Some(m) = nv_rs_core::rmapi::server::control_info(cmd) else {
        return Err(ST_NOT_SUPPORTED);
    };
    if m.param_size as usize != params_len
        && nv_rs_core::rmapi::server::r620_resized_control(cmd) != Some(params_len as u32)
    {
        return Err(ST_INVALID_ARGUMENT);
    }
    if m.flags & RMCTRL_INTERNAL != 0 {
        return Err(ST_NOT_SUPPORTED);
    }
    let admin = unsafe { nv_rs_os_capable_admin() };
    if m.flags & RMCTRL_PRIVILEGED != 0 && !admin {
        return Err(ST_INSUFFICIENT_PERMISSIONS);
    }
    // Stock RM runs with the resource server's access rights on (`serverConstruct`: bRsAccessEnabled), so the
    // PRIVILEGED_IF_RS_ACCESS_DISABLED flag (0x20) never applies; the control's access right is checked instead
    // (`rsAccessCheckRights`). The only right in 580.178.04's table is RS_ACCESS_NICE (mask 0x2), on five controls:
    // SET_INTERLEAVE_LEVEL of groups and channels and RUNLIST_SET_SCHED_POLICY (these carry 0x20), MAKE_REALTIME
    // and RESTART_RUNLIST. RM grants it to admin callers only (`g_rsAccessMetadata`: ALLOW_PRIVILEGED, checked at
    // every use).
    if m.access_right != 0 && !admin {
        return Err(ST_INSUFFICIENT_PERMISSIONS);
    }
    if m.flags & (RMCTRL_NON_PRIVILEGED | RMCTRL_PRIVILEGED | RMCTRL_INTERNAL) == 0 {
        return Err(ST_INSUFFICIENT_PERMISSIONS); // kernel-only
    }
    Ok(())
}

/// Before native execution: a control aimed at a mirrored object goes to GSP-RM, or is answered here when it is the
/// kernel side's own. `Some(ioctl result)` when handled.
#[inline(never)]
pub(crate) fn pre(
    node: &mut Node,
    owner: u64,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
    nested: &mut [u8],
) -> Option<i32> {
    if escape == 0x29 && top.len() >= 16 {
        // NVOS00: hRoot, hObjectParent, hObjectOld, status. GSP-RM's channels go before the memory they use: before a
        // memory object, the channels using it; before an R620 client, device, subdevice or VA space (the native free
        // takes the whole subtree, memory objects included), its GSP-RM side
        let (client, object) = (rd(top, 0), rd(top, 8));
        let refused = if object == client {
            r620_free_client_first(client, owner)
        } else {
            match find(client, object) {
                None => free_memory_users(client, owner, object),
                Some(m) if m.lazy => r620_free_lazy_first(m, client, object, owner),
                Some(_) => None,
            }
        };
        if let Some(st) = refused {
            wr(top, 12, st);
            return Some(0);
        }
        return None;
    }
    if escape != 0x2a || top.len() < 32 {
        return None;
    }
    let (client, object, cmd) = (rd(top, 0), rd(top, 4), rd(top, 8));
    // A control on hClient (every NV0000 one) has no mirror, so it skips the scan: `find` skips the roots, and no other
    // mirror has the client's handle. nvdriver's server refuses an object handle equal to its client's on alloc and
    // dup with INVALID_OBJECT_HANDLE, as stock's `clientValidateNewResourceHandle` does (rs_client.c:1414-1418), and
    // mirrors are added only in `post`, after the local alloc succeeded.
    if object == client {
        return None;
    }
    let m = find(client, object)?;
    // the caller must own the client (nvdriver's server answers otherwise)
    if find_root(m.gpu, client).is_none_or(|r| r.owner != owner) {
        trace(
            b"control on another file's client: nvdriver's (object, command)\0",
            object,
            cmd,
            0,
            0,
        );
        return None;
    }
    if m.lazy {
        return r620_pre_lazy(node, m, client, object, cmd, top, params, nested);
    }
    let g = layer(m.gpu)?;
    if g.r620 {
        return r620_pre_object(g, m, client, object, cmd, top, params, nested);
    }
    // Deprecated v1 pointer controls on Device (0x80): translate through flat V2 GSP-RM controls.
    if m.class == 0x80 {
        if cmd == objabi::CLASS_LIST_V1_CMD && params.len() >= 16 {
            return class_list_v1_gsp(g, client, object, top, params, nested);
        }
        if (cmd == objabi::NVENC_GET_CAPS_CMD && params.len() == 16)
            || (cmd == objabi::BSP_GET_CAPS_CMD && params.len() == 24)
        {
            return media_caps_v1_gsp(g, client, object, cmd, top, params, nested);
        }
    }
    if let Err(st) = validate(cmd, params.len()) {
        if st == ST_NOT_SUPPORTED && nv_rs_core::rmapi::server::control_info(cmd).is_none() {
            trace(
                b"control unknown to the tables: nvdriver's (object, command)\0",
                object,
                cmd,
                0,
                0,
            );
            return None; // a command the tables do not know: nvdriver's own answer
        }
        wr(top, 28, st);
        trace(
            b"control refused (object, command, status)\0",
            object,
            cmd,
            st,
            0,
        );
        return Some(0);
    }
    match cmd {
        // NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN
        0xc36f_0108 if is_gsp_channel_class(m.class) && params.len() >= 4 => {
            if let Some(token) = objs::work_submit_token(g, client, object) {
                wr(params, 0, token);
                wr(top, 28, 0);
                trace(
                    b"kernel-side: work submit token (channel, token)\0",
                    object,
                    token,
                    0,
                    0,
                );
                return Some(0);
            }
            trace(
                b"kernel-side: no work submit token (channel)\0",
                object,
                0,
                0,
                0,
            );
        }
        // NV0080_CTRL_CMD_FIFO_GET_CHANNELLIST: the ChIDs of the listed channels (nvdriver's adapter gives the handle
        // list as nested words and takes the ChIDs back in place); GA10x channels are the kernel side's
        0x0080_170d if m.class == 0x80 && params.len() >= 4 => {
            let count = rd(params, 0) as usize;
            if count == 0 || nested.len() < count * 4 {
                trace(
                    b"channel list: no nested handles (count, nested bytes)\0",
                    count as u32,
                    nested.len() as u32,
                    0,
                    0,
                );
                return None;
            }
            for i in 0..count {
                let h = rd(nested, 4 * i);
                wr(
                    nested,
                    4 * i,
                    objs::channel_chid(g, client, h).unwrap_or(u32::MAX),
                );
            }
            wr(top, 28, 0);
            trace(
                b"kernel-side: channel list (count, first ChID)\0",
                count as u32,
                rd(nested, 0),
                0,
                0,
            );
            return Some(0);
        }
        // NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_SIZE: the sum of the channel's context buffers
        0x2080_1218 if params.len() >= 16 => {
            let (mut ids, mut pa, mut size) = ([0u32; 12], [0u64; 12], [0u64; 12]);
            if let Some((_, _, n)) =
                objs::channel_info(g, client, rd(params, 0), &mut ids, &mut pa, &mut size)
            {
                let total: u64 = size[..n].iter().sum();
                wr(params, 8, total as u32);
                wr(params, 12, (total >> 32) as u32);
                wr(top, 28, 0);
                trace(
                    b"kernel-side: context buffer size (channel, bytes)\0",
                    rd(params, 0),
                    total as u32,
                    0,
                    0,
                );
                return Some(0);
            }
        }
        // NV2080_CTRL_CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO: GSP-RM cannot read the CPU's clocks
        0x2080_0406 => {
            if let Some(st) = objs::time_correlation(g, params) {
                wr(top, 28, st);
                return Some(0);
            }
        }
        // NV2080_CTRL_CMD_GR_GET_INFO: its list is behind a user pointer (nested); GSP-RM gets GR_GET_INFO_V2
        // (0x20801228: count, 58 inline { index, data }, route info at +472; 488 bytes)
        0x2080_1201 if params.len() >= 32 => {
            let n = rd(params, 0) as usize;
            if n > 58 || nested.len() < n * 8 {
                wr(top, 28, ST_INVALID_ARGUMENT);
                return Some(0);
            }
            let v2 = scratch(488);
            wr(v2, 0, n as u32);
            for i in 0..n {
                wr(v2, 4 + i * 8, rd(nested, i * 8));
            }
            fw::copy(&mut v2[472..488], &params[16..32]);
            let r = g.rm_control(client, object, 0x2080_1228, v2);
            if r == Ok(0) {
                for i in 0..n {
                    wr(nested, i * 8 + 4, rd(v2, 4 + i * 8 + 4));
                }
            }
            wr(top, 28, status(r));
            trace(
                b"control GR_GET_INFO (object, count, status)\0",
                object,
                n as u32,
                status(r),
                0,
            );
            return Some(0);
        }
        _ => {}
    }
    if !nested.is_empty() {
        trace(
            b"control with user pointers: nvdriver's (object, command)\0",
            object,
            cmd,
            0,
            0,
        );
        return None; // other controls with user pointers: nvdriver's own
    }
    let r = g.rm_control(client, object, cmd, params);
    trace(
        b"control -> GSP-RM (object, command, size, status)\0",
        object,
        cmd,
        params.len() as u32,
        err(r),
    );
    // Only fall back to nvdriver's native server when GSP-RM explicitly reports NOT_SUPPORTED
    // (or a transport error occurs); return real GSP-RM status codes (e.g. INVALID_ARGUMENT) directly.
    match r {
        Ok(0) => {}
        Ok(ST_NOT_SUPPORTED) | Err(_) => return None,
        Ok(st) => {
            wr(top, 28, st);
            return Some(0);
        }
    }
    if cmd == 0x2080_0170 || cmd == 0x2080_2a0a {
        // answers NVIDIA's kernel side shapes from GSP-RM's (the engines it exposes, CE roles)
        objs::kernel_view(g, cmd, params);
    } else if cmd == 0x2080_1303 && params.len() >= 4 {
        // NV2080_CTRL_CMD_FB_GET_INFO_V2: client VRAM lives in the kernel-side heap, so
        // HEAP_SIZE (0x09), LARGEST_FREE_REGION_SIZE_KB (0x12), and HEAP_FREE (0x16)
        // must come from `Node`'s VRAM allocator.
        if let Err(st) = patch_fb_info_v2_heap(g, node, m.gpu, params) {
            wr(top, 28, st);
            return Some(0);
        }
    }
    wr(top, 28, 0);
    Some(0)
}

/// Translates v1 `NV0080_CTRL_CMD_GPU_GET_CLASSLIST` (`0x0080_0201`, 16 B + nested `u32[]`)
/// through flat GSP-RM `NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2` (`0x0080_0292`, 804 B).
#[inline(never)]
fn class_list_v1_gsp(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    top: &mut [u8],
    params: &mut [u8],
    nested: &mut [u8],
) -> Option<i32> {
    let v2 = scratch(objabi::CLASS_LIST_V2_PARAMS);
    wr(v2, 0, objabi::CLASS_LIST_MAX as u32);
    let r = g.rm_control(client, object, objabi::CLASS_LIST_V2_CMD, v2);
    let st = match r {
        Ok(0) => objabi::translate_class_list_v1(params, nested, v2).unwrap_or(ST_INVALID_ARGUMENT),
        other => status(other),
    };
    wr(top, 28, st);
    trace(
        b"control GET_CLASSLIST -> V2 (device, count, status)\0",
        object,
        rd(params, 0),
        st,
        0,
    );
    Some(0)
}

/// Translates deprecated v1 `NV0080_CTRL_CMD_NVENC_GET_CAPS` (`0x0080_1b01`, 16 B, 6-byte table)
/// and `NV0080_CTRL_CMD_BSP_GET_CAPS` (`0x0080_1c01`, 24 B, 8-byte table + `instanceId@16`)
/// through their flat V2 GSP-RM counterparts (`0x0080_1b02` / `0x0080_1c02`, 12 B;
/// `rmapi_deprecated_control.c:589-620, 742-776`).
#[inline(never)]
fn media_caps_v1_gsp(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    cmd: u32,
    top: &mut [u8],
    params: &mut [u8],
    nested: &mut [u8],
) -> Option<i32> {
    let (v2_cmd, tbl_size, instance_id) = match cmd {
        objabi::NVENC_GET_CAPS_CMD if params.len() == 16 => {
            (objabi::NVENC_GET_CAPS_V2_CMD, objabi::NVENC_CAPS_TBL_SIZE, 0u32)
        }
        objabi::BSP_GET_CAPS_CMD if params.len() == 24 => (
            objabi::BSP_GET_CAPS_V2_CMD,
            objabi::BSP_CAPS_TBL_SIZE,
            rd(params, 16),
        ),
        _ => return None,
    };
    let req_len = rd(params, 0) as usize;
    let ptr_null = rd(params, 8) == 0 && rd(params, 12) == 0;
    if req_len != tbl_size || ptr_null || nested.len() < tbl_size {
        wr(top, 28, ST_INVALID_ARGUMENT);
        return Some(0);
    }
    let mut v2 = [0u8; 12];
    wr(&mut v2, 8, instance_id);
    let r = g.rm_control(client, object, v2_cmd, &mut v2);
    if r == Ok(0) {
        fw::copy(&mut nested[..tbl_size], &v2[..tbl_size]);
    }
    wr(top, 28, status(r));
    trace(
        b"control media GET_CAPS v1 -> v2 (device, cmd, instance, status)\0",
        object,
        cmd,
        instance_id,
        err(r),
    );
    Some(0)
}

/// A control on an R620 object the forwarder mirrors (root, device, subdevice, VA space): only the controls CPU-RM
/// answers from the objects this layer runs (or deprecated v1 pointer controls translated to flat V2 GSP-RM controls)
/// are answered here; everything else stays with nvdriver's server and the R620 forwarder.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn r620_pre_lazy(
    node: &Node,
    m: Mirror,
    client: u32,
    object: u32,
    cmd: u32,
    top: &mut [u8],
    params: &mut [u8],
    nested: &mut [u8],
) -> Option<i32> {
    let g = layer(m.gpu)?;
    match cmd {
        // NV0080_CTRL_CMD_GPU_GET_CLASSLIST (0x0080_0201) -> NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2 (0x0080_0292):
        // mirror the lazy client/device into GSP-RM first so GSP-RM answers the real AD102 class list.
        objabi::CLASS_LIST_V1_CMD if m.class == 0x80 && params.len() >= 16 => {
            let st = crate::gsp_bringup::r620_mirror_client(client);
            if st != 0 {
                wr(top, 28, st);
                return Some(0);
            }
            class_list_v1_gsp(g, client, object, top, params, nested)
        }
        // NV0080_CTRL_CMD_NVENC_GET_CAPS (0x0080_1b01) & NV0080_CTRL_CMD_BSP_GET_CAPS (0x0080_1c01) -> V2
        objabi::NVENC_GET_CAPS_CMD if m.class == 0x80 && params.len() == 16 => {
            let st = crate::gsp_bringup::r620_mirror_client(client);
            if st != 0 {
                wr(top, 28, st);
                return Some(0);
            }
            media_caps_v1_gsp(g, client, object, cmd, top, params, nested)
        }
        objabi::BSP_GET_CAPS_CMD if m.class == 0x80 && params.len() == 24 => {
            let st = crate::gsp_bringup::r620_mirror_client(client);
            if st != 0 {
                wr(top, 28, st);
                return Some(0);
            }
            media_caps_v1_gsp(g, client, object, cmd, top, params, nested)
        }
        // NV0080_CTRL_CMD_FIFO_GET_CHANNELLIST (`deviceCtrlCmdFifoGetChannelList`, kernel_fifo_ctrl.c:85-135): the
        // ChID of each listed channel, INVALID_CHANNEL for a handle that is none
        objabi::CHANNEL_LIST_CMD if m.class == 0x80 && params.len() >= 4 => {
            let count = rd(params, 0) as usize;
            if count == 0 || nested.len() < count * 4 {
                return None;
            }
            for i in 0..count {
                let h = rd(nested, 4 * i);
                wr(
                    nested,
                    4 * i,
                    objs::channel_chid(g, client, h).unwrap_or(u32::MAX),
                );
            }
            wr(top, 28, 0);
            trace(
                b"R620 kernel-side: channel list (count, first ChID)\0",
                count as u32,
                rd(nested, 0),
                0,
                0,
            );
            Some(0)
        }
        // NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_SIZE (`subdeviceCtrlCmdKGrGetCtxBufferSize`, kernel_graphics.c:
        // 4198-4296): over the buffers UVM maps for the channel, with the same alignments
        objabi::CTX_BUFFER_SIZE_CMD
            if m.class == 0x2080 && params.len() >= objabi::CTX_BUFFER_SIZE_PARAMS =>
        {
            let channel = rd(params, 0);
            let mut bufs = [objabi::CtxBuffer::default(); 12];
            let (_, _, n) = objs::channel_buffers_620(g, client, channel, &mut bufs, None)?;
            let st = if n == 0 {
                ST_INVALID_STATE
            } else {
                match objabi::ctx_buffer_total(&mut bufs[..n]) {
                    Some(total) => {
                        let _ = fw::wr64(params, 8, total);
                        0
                    }
                    None => ST_INVALID_ARGUMENT,
                }
            };
            wr(top, 28, st);
            trace(
                b"R620 kernel-side: context buffer size (channel, buffers, bytes, status)\0",
                channel,
                n as u32,
                rd(params, 8),
                st,
            );
            Some(0)
        }
        // the subdevice's notification actions are CPU-RM's, GSP-RM's subdevice gets the control too
        objabi::SET_NOTIFICATION_CMD
            if m.class == 0x2080 && params.len() == objabi::SET_NOTIFICATION_PARAMS =>
        {
            let st = r620_set_notification(node, g, m, client, object, params);
            wr(top, 28, st);
            trace(
                b"R620 kernel-side: set notification (subdevice, event, action, status)\0",
                object,
                rd(params, 0),
                rd(params, 4),
                st,
            );
            Some(0)
        }
        _ => None,
    }
}

/// A control on an object only GSP-RM runs on the R620 session (`gsp_objects::object_control`): the ones CPU-RM
/// answers itself are answered here (work-submit token with its notifier write and slot, class / engine id, context
/// id, error notifier); the ones that
/// carry user pointers never reach GSP-RM; the rest go to GSP-RM after CPU-RM's checks, and GSP-RM's status is the
/// answer (nvdriver has no object to answer for).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn r620_pre_object(
    g: &mut Ga10xGpu,
    m: Mirror,
    client: u32,
    object: u32,
    cmd: u32,
    top: &mut [u8],
    params: &mut [u8],
    nested: &mut [u8],
) -> Option<i32> {
    if let Err(st) = validate(cmd, params.len()) {
        if st == ST_NOT_SUPPORTED && nv_rs_core::rmapi::server::control_info(cmd).is_none() {
            trace(
                b"R620 control unknown to the tables: nvdriver's (object, command)\0",
                object,
                cmd,
                0,
                0,
            );
            return None;
        }
        wr(top, 28, st);
        trace(
            b"R620 control refused (object, command, status)\0",
            object,
            cmd,
            st,
            0,
        );
        return Some(0);
    }
    match objabi::object_control(cmd) {
        ObjectControl::CpuRm => {
            let st = match cmd {
                objabi::WORK_SUBMIT_TOKEN_CMD
                    if is_gsp_channel_class(m.class) && params.len() >= 4 =>
                {
                    match objs::work_submit_token_620(g, client, object) {
                        Ok(token) => {
                            wr(params, 0, token);
                            0
                        }
                        Err(st) => st,
                    }
                }
                objabi::CLASS_ENGINEID_CMD
                    if is_gsp_channel_class(m.class)
                        && params.len() >= objabi::CLASS_ENGINEID_PARAMS =>
                {
                    let h = rd(params, 0);
                    match objs::class_engine_id_620(g, client, object, h) {
                        Ok((class, engine)) => {
                            let _ = objabi::encode_class_engine_id(params, h, class, engine);
                            0
                        }
                        Err(st) => st,
                    }
                }
                objabi::GET_CONTEXT_ID_CMD if is_gsp_channel_class(m.class) && params.len() >= 4 => {
                    match objs::context_id_620(g, client, object) {
                        Ok(cid) => {
                            wr(params, 0, cid);
                            0
                        }
                        Err(st) => st,
                    }
                }
                objabi::SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX_CMD
                    if is_gsp_channel_class(m.class) && params.len() >= 4 =>
                {
                    let index = rd(params, 0);
                    objs::set_work_submit_notif_index_620(g, client, object, index)
                        .err()
                        .unwrap_or(0)
                }
                objabi::SET_ERROR_NOTIFIER_CMD if is_gsp_channel_class(m.class) && !params.is_empty() => {
                    // NvBool bNotifyEachChannelInTSG
                    objs::set_error_notifier_620(g, client, object, params[0] != 0)
                        .err()
                        .unwrap_or(0)
                }
                _ => return None,
            };
            wr(top, 28, st);
            trace(
                b"R620 kernel-side control (object, command, first word, status)\0",
                object,
                cmd,
                rd(params, 0),
                st,
            );
            Some(0)
        }
        ObjectControl::NeverForward => {
            trace(
                b"R620 control with user pointers: nvdriver's (object, command)\0",
                object,
                cmd,
                0,
                0,
            );
            None
        }
        ObjectControl::Forward => {
            if !nested.is_empty() {
                trace(
                    b"R620 control with a nested buffer: nvdriver's (object, command)\0",
                    object,
                    cmd,
                    0,
                    0,
                );
                return None;
            }
            let r = g.rm_control(client, object, cmd, params);
            if r == Ok(0)
                && cmd == 0xa06f_0104
                && is_gsp_channel_class(m.class)
                && params.len() >= 4
            {
                objs::channel_bind_engine(g, client, object, rd(params, 0));
            }
            trace(
                b"R620 control -> GSP-RM (object, command, size, status)\0",
                object,
                cmd,
                params.len() as u32,
                err(r),
            );
            wr(top, 28, status(r));
            Some(0)
        }
    }
}

/// Overrides client-VRAM heap indices (`HEAP_SIZE` 0x09, `LARGEST_FREE_REGION_SIZE_KB` 0x12,
/// `HEAP_FREE` 0x16) in a `0x2080_1303` (`NV2080_CTRL_CMD_FB_GET_INFO_V2`) reply using the
/// kernel-side client heap `[heap_base, client_last]` and `Node`'s live video-memory accounting.
#[inline(never)]
fn patch_fb_info_v2_heap(
    g: &Ga10xGpu,
    node: &mut Node,
    gpu_id: u32,
    params: &mut [u8],
) -> Result<(), u32> {
    let count = (rd(params, 0) as usize).min(128);
    if params.len() < 4 + count * 8 {
        return Ok(());
    }
    let mut needs_total = false;
    let mut needs_free = false;
    let mut needs_largest_free = false;
    for i in 0..count {
        match rd(params, 4 + i * 8) {
            0x09 => needs_total = true,
            0x12 => needs_largest_free = true,
            0x16 => needs_free = true,
            _ => {}
        }
    }
    if !needs_total && !needs_free && !needs_largest_free {
        return Ok(());
    }
    let region = nv_rs_core::rmapi::memory::Extent {
        base: g.mem.info.heap_base,
        last: g.mem.client_last,
    };
    let total = if region.base <= region.last {
        region.last.saturating_sub(region.base).saturating_add(1)
    } else {
        0
    };
    let total_kib = (total >> 10).min(u64::from(u32::MAX)) as u32;
    let (free_kib, largest_free_kib) = if needs_free || needs_largest_free {
        let (used, largest_free) = node
            .classes
            .memory
            .video_heap_stats(gpu_id, region)
            .map_err(|st| st.0)?;
        let free = total.saturating_sub(used);
        (
            (free >> 10).min(u64::from(u32::MAX)) as u32,
            (largest_free >> 10).min(u64::from(u32::MAX)) as u32,
        )
    } else {
        (0, 0)
    };
    for i in 0..count {
        match rd(params, 4 + i * 8) {
            0x09 => wr(params, 8 + i * 8, total_kib),
            0x12 => wr(params, 8 + i * 8, largest_free_kib),
            0x16 => wr(params, 8 + i * 8, free_kib),
            _ => {}
        }
    }
    Ok(())
}

/// After a successful native execution: device / subdevice allocations and frees mirrored into GSP-RM, and the
/// GSP-RM objects of a GA10x GPU given their kernel-side parts. A GSP-RM failure is returned in the escape's status.
#[inline(never)]
pub(crate) fn post(
    node: &mut Node,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
    owner: u64,
    value: i32,
) {
    if value != 0 {
        return;
    }
    match escape {
        0x2b if top.len() >= 0x20 => {
            let st_off = if top.len() >= 0x30 { 40 } else { 28 };
            if rd(top, st_off) != 0 {
                return;
            }
            let (client, parent, object, class) = (rd(top, 0), rd(top, 4), rd(top, 8), rd(top, 12));
            if gsp_client::r620_running() {
                if let Some(st) =
                    r620_post_alloc(node, client, parent, object, class, params, owner)
                {
                    if st != 0 {
                        // stock never creates an object GSP-RM refused: the local placeholder goes again
                        unsafe {
                            crate::rmapi_node::undo_alloc(node, owner, client, parent, object)
                        };
                        wr(top, st_off, st);
                    }
                    recount_r620_events();
                    return;
                }
            }
            if let Some(st) = post_alloc(node, client, parent, object, class, params, owner) {
                if st != 0 {
                    wr(top, st_off, st);
                }
            }
        }
        0x29 if top.len() >= 16 => {
            if rd(top, 12) != 0 {
                return;
            }
            let (root, parent, object) = (rd(top, 0), rd(top, 4), rd(top, 8));
            if object == root {
                // an R620 client that GSP-RM had was freed there in `pre` already (`r620_free_client_first`)
                free_client(None, root);
            } else {
                // one lookup: nothing changes the table between a lazy and a non-lazy check
                match find(root, object) {
                    Some(m) if m.lazy => r620_free_lazy(m, root, parent, object),
                    Some(m) => match layer(m.gpu) {
                        Some(g) => {
                            let r = g.rm_free(root, parent, object);
                            trace(
                                b"free (client, object, class, status)\0",
                                root,
                                object,
                                m.class,
                                err(r),
                            );
                            // kernel-side state (and memory) goes only once GSP-RM freed the object; after a failure
                            // GSP-RM may still use it, so that stays (a leak, not a reuse)
                            drop_subtree(if r == Ok(0) { Some(g) } else { None }, m.gpu, root, object);
                        }
                        None => drop_subtree(None, m.gpu, root, object),
                    },
                    None => {}
                }
            }
            if gsp_client::r620_running() {
                recount_r620_events();
            }
        }
        0x34 if top.len() >= 28 => {
            if rd(top, 24) == 0 {
                if let Some(st) = post_dup_object(node, top, owner) {
                    if st != 0 {
                        wr(top, 24, st);
                    }
                }
            }
        }
        0x57 if top.len() >= 0x40 => {
            if rd(top, 0x38) == 0 {
                if let Some(st) = post_map_memory_dma(node, top) {
                    if st != 0 {
                        wr(top, 0x38, st);
                    }
                }
            }
        }
        0x58 if top.len() >= 0x30 => {
            if rd(top, 0x28) == 0 {
                if let Some(st) = post_unmap_memory_dma(node, top) {
                    if st != 0 {
                        wr(top, 0x28, st);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Mirrors `NV_ESC_RM_DUP_OBJECT` (`0x34`, `NVOS55_PARAMETERS`) into GSP-RM (both GA10x and R620 Ada)
/// when the source object is mirrored on a GSP-RM GPU, and shares kernel-managed `0x90f1` roots via `objs::vas_dup`.
#[inline(never)]
fn post_dup_object(node: &mut Node, top: &[u8], owner: u64) -> Option<u32> {
    let dst_client = rd(top, 0);
    let dst_parent = rd(top, 4);
    let dst_handle = rd(top, 8);
    let src_client = rd(top, 12);
    let src_handle = rd(top, 16);
    let flags = rd(top, 20);
    let src_m = find(src_client, src_handle)?;
    let undo = |node: &mut Node, st: u32| {
        unsafe { crate::rmapi_node::undo_alloc(node, owner, dst_client, dst_parent, dst_handle) };
        Some(st)
    };
    if let Some(par) = find(dst_client, dst_parent)
        && src_m.gpu != par.gpu
    {
        return undo(node, ST_INVALID_ARGUMENT);
    }
    let Some(g) = layer(src_m.gpu) else {
        return undo(node, ST_INVALID_STATE);
    };
    if g.r620 {
        let st = crate::gsp_bringup::r620_mirror_client(src_client);
        if st != 0 {
            return undo(node, st);
        }
        let st = crate::gsp_bringup::r620_mirror_client(dst_client);
        if st != 0 {
            return undo(node, st);
        }
    } else if !ensure_client(g, dst_client, owner) {
        return undo(node, ST_INVALID_STATE);
    }
    let r = g.rm_dup_object(
        dst_client, dst_parent, dst_handle, src_client, src_handle, flags,
    );
    trace(
        b"dup -> GSP (dst_client, dst_handle, class, status)\0",
        dst_client,
        dst_handle,
        src_m.class,
        err(r),
    );
    if r != Ok(0) {
        return undo(node, status(r));
    }
    if src_m.class == 0x90f1 {
        objs::vas_dup(g, src_client, src_handle, dst_client, dst_handle);
    }
    let m = Mirror {
        used: true,
        gpu: src_m.gpu,
        owner,
        client: dst_client,
        parent: dst_parent,
        object: dst_handle,
        class: src_m.class,
        lazy: false,
    };
    Some(record(g, m).err().unwrap_or(0))
}

/// Maps `NV_ESC_RM_MAP_MEMORY_DMA` (`0x57`, `NVOS46_PARAMETERS`, 64 B) into a kernel-managed MMU v2 VA space
/// (explicit `0x90f1` or Device-default VA space via `ensure_device_vas_kernel_side`) on both GA10x and R620 Ada.
/// Externally-owned UVM VA spaces (`vas_root == None`) are left untouched.
#[inline(never)]
fn post_map_memory_dma(node: &Node, top: &[u8]) -> Option<u32> {
    use nv_rs_core::gpu::gsp_client::Aperture;
    use nv_rs_core::rmapi::memory::Backing;
    let client = rd(top, 0);
    let raw_dev = rd(top, 4);
    let h_dma = rd(top, 8);
    let (h_mem, ctx_off) = node.classes.resolve_memory_with_offset(client, rd(top, 12));
    let mem_offset = rd64(top, 0x10).checked_add(ctx_off)?;
    let req_len = rd64(top, 0x18);
    let flags = rd(top, 0x20);
    let kind_override = rd(top, 0x28);
    let va = rd64(top, 0x30);
    let mem = node.classes.memory.find(client, h_mem)?;
    let dma_obj = node.classes.memory.find(client, h_dma);
    let dev_mirror = find(client, raw_dev);
    let gpu = dma_obj
        .map(|m| m.gpu)
        .filter(|&id| id != 0)
        .or_else(|| dev_mirror.map(|d| d.gpu))
        .unwrap_or(mem.gpu);
    let g = layer(gpu)?;
    if g.r620 {
        let st = crate::gsp_bringup::r620_mirror_client(client);
        if st != 0 {
            return Some(st);
        }
    }
    let explicit_space = match dma_obj.map(|m| m.backing) {
        Some(Backing::Virtual { space, .. }) => space,
        _ => 0,
    };
    let vas_key = if explicit_space != 0 {
        explicit_space
    } else if let Some(dev) = dev_mirror {
        let device = if dev.class == 0x2080 {
            dev.parent
        } else {
            raw_dev
        };
        let dev_space_id = node.classes.device_default_space_id(client, device);
        match objs::ensure_device_vas_kernel_side(g, client, device, dev_space_id) {
            Ok((0, _)) => device,
            Ok((st, _)) => return Some(st),
            Err(e) => return Some(status(Err(e))),
        }
    } else {
        return None;
    };
    let root = objs::vas_root(g, client, vas_key)?;
    let avail = mem.size.saturating_sub(mem_offset);
    let map_len = if req_len != 0 {
        req_len.min(avail)
    } else {
        avail
    };
    if map_len == 0 {
        return Some(0);
    }
    let page_off = va & 0xfff;
    let va_base = va & !0xfff;
    let aligned_len = fw::align_up(map_len.saturating_add(page_off), 0x1000);
    let trace_ap_kind;
    let res = match mem.backing {
        Backing::Video {
            offset, pte_kind, ..
        } => {
            let kind = if flags & (1 << 19) != 0 {
                (kind_override & 0xff) as u8
            } else {
                turing_pte_kind(pte_kind)
            };
            trace_ap_kind = u32::from(kind);
            let pa = offset.saturating_add(mem_offset) & !0xfff;
            g.mem
                .map4k_range_kind(root, va_base, pa, aligned_len, Aperture::Video, kind)
        }
        Backing::System { pages, .. } => {
            // Always map system memory with coherent snoop (`Aperture::SysCoh`, matching
            // `ga10x_kchan` and `gsp_client::Aperture::SysCoh`: `SysNonCoh` / PCIe no-snoop
            // breaks pushbuffer/GPFIFO reads on x86 hosts with WC allocations mapped with flags=0).
            trace_ap_kind = (Aperture::SysCoh.pte_field() as u32) << 8;
            map_sysmem_runs(
                g,
                root,
                gpu,
                pages,
                va_base,
                mem_offset / 0x1000,
                aligned_len / 0x1000,
                Aperture::SysCoh,
            )
        }
        Backing::UserPages { pages, .. } => {
            trace_ap_kind = (Aperture::SysCoh.pte_field() as u32) << 8;
            map_sysmem_runs(
                g,
                root,
                gpu,
                pages,
                va_base,
                mem_offset / 0x1000,
                aligned_len / 0x1000,
                Aperture::SysCoh,
            )
        }
        _ => return None,
    };
    if let Err(e) = res {
        return Some(status(Err(e)));
    }
    objs::vas_mark_walk(g, client, vas_key);
    let _ = g.mem.tlb_invalidate(root);
    trace(
        b"DMA map PTEs (va_lo, va_hi, pages, ap<<8|kind)\0",
        va_base as u32,
        (va_base >> 32) as u32,
        (aligned_len >> 12) as u32,
        trace_ap_kind,
    );
    Some(0)
}

/// Maps `num_pages` of a system-memory / user-pages OS token into `root`, coalescing contiguous DMA runs
/// into single `map4k_range_kind` calls to minimize R620 worker round-trips.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn map_sysmem_runs(
    g: &mut Ga10xGpu,
    root: u64,
    gpu: u32,
    pages: u64,
    va_base: u64,
    first_page: u64,
    num_pages: u64,
    aperture: nv_rs_core::gpu::gsp_client::Aperture,
) -> Result<(), i32> {
    let mut done = 0u64;
    while done < num_pages {
        let mut run_pa = 0u64;
        if unsafe { nv_rs_rmapi_os_page_dma(gpu, pages, first_page + done, &mut run_pa) } != 0 {
            return Err(-22);
        }
        let mut run_len = 1u64;
        while done + run_len < num_pages {
            let mut next_pa = 0u64;
            if unsafe {
                nv_rs_rmapi_os_page_dma(gpu, pages, first_page + done + run_len, &mut next_pa)
            } != 0
            {
                break;
            }
            if next_pa != run_pa + (run_len << 12) {
                break;
            }
            run_len += 1;
        }
        g.mem
            .map4k_range_kind(root, va_base + (done << 12), run_pa, run_len << 12, aperture, 0)?;
        done += run_len;
    }
    Ok(())
}

/// Clears 4 KiB PTEs on `NV_ESC_RM_UNMAP_MEMORY_DMA` (`0x58`, `NVOS47_PARAMETERS`, 48 B) for a kernel-managed
/// VA space on GA10x or R620 Ada, followed by a `PteUpdate::Downgrade` TLB invalidation.
#[inline(never)]
fn post_unmap_memory_dma(node: &Node, top: &[u8]) -> Option<u32> {
    use nv_rs_core::rmapi::memory::Backing;
    let client = rd(top, 0);
    let raw_dev = rd(top, 4);
    let h_dma = rd(top, 8);
    let h_mem = unwrap_memory_handle(node, client, rd(top, 12));
    let va = rd64(top, 0x18);
    let req_sz = rd64(top, 0x20);
    let dma_obj = node.classes.memory.find(client, h_dma);
    let mem_obj = (h_mem != 0)
        .then(|| node.classes.memory.find(client, h_mem))
        .flatten();
    let dev_mirror = find(client, raw_dev);
    let gpu = dma_obj
        .map(|m| m.gpu)
        .filter(|&id| id != 0)
        .or_else(|| dev_mirror.map(|d| d.gpu))
        .or_else(|| mem_obj.map(|m| m.gpu))?;
    let g = layer(gpu)?;
    let explicit_space = match dma_obj.map(|m| m.backing) {
        Some(Backing::Virtual { space, .. }) => space,
        _ => 0,
    };
    let vas_key = if explicit_space != 0 {
        explicit_space
    } else if let Some(dev) = dev_mirror {
        if dev.class == 0x2080 {
            dev.parent
        } else {
            raw_dev
        }
    } else {
        return None;
    };
    let root = objs::vas_root(g, client, vas_key)?;
    let unmap_len = if req_sz != 0 {
        req_sz
    } else if node.classes.memory.last_unmap_dma_size != 0 {
        node.classes.memory.last_unmap_dma_size
    } else if let Some(m) = mem_obj {
        m.size
    } else {
        return None;
    };
    let page_off = va & 0xfff;
    let va_base = va & !0xfff;
    let aligned_len = fw::align_up(unmap_len.saturating_add(page_off), 0x1000);
    if g.mem.unmap4k_range(root, va_base, aligned_len).is_ok() {
        let _ = g.mem.tlb_invalidate_downgrade(root);
    }
    Some(0)
}

/// The free of an R620 object the forwarder mirrored: sent to GSP-RM here (and the forwarder forgets it, so it sends
/// none) when GSP-RM has it; then the mirrors below it go, with their kernel-side state once GSP-RM confirmed.
#[inline(never)]
fn r620_free_lazy(m: Mirror, client: u32, parent: u32, object: u32) {
    let mirrored = crate::gsp_bringup::r620_forget(client, object);
    let g = layer(m.gpu);
    let r = match (mirrored, g) {
        (false, g) => (Ok(0), g),
        (true, Some(g)) => (g.rm_free(client, parent, object), Some(g)),
        (true, None) => (Err(-19), None),
    };
    trace(
        b"R620 free (client, object, class, status)\0",
        client,
        object,
        m.class,
        err(r.0),
    );
    let ok = r.0 == Ok(0);
    drop_subtree(if ok { r.1 } else { None }, m.gpu, client, object);
}

/// Before nvdriver frees an R620 object the forwarder mirrored (device, subdevice, VA space) with everything below it:
/// its GSP-RM side goes first, the layer's channels there with it, so GSP-RM no longer has the addresses of the memory
/// objects nvdriver frees next (stock frees a channel before its error and ECC contexts, which it is a dependant of:
/// `refAddDependant`, kernel_channel.c:565-600). `Some(status)`: GSP-RM refused, the free fails and everything stays,
/// as `free_memory_users` does. Only for the caller's own client (nvdriver's free refuses another file's); an object
/// GSP-RM never got is left to `post`, as before.
#[inline(never)]
fn r620_free_lazy_first(m: Mirror, client: u32, object: u32, owner: u64) -> Option<u32> {
    if find_root(m.gpu, client).is_none_or(|r| r.owner != owner)
        || !crate::gsp_bringup::r620_mirrored(client, object)
    {
        return None;
    }
    let g = layer(m.gpu)?;
    // nvdriver's free does not look at NVOS00's hObjectParent: the parent GSP-RM gets is the recorded one
    let r = g.rm_free(client, m.parent, object);
    trace(
        b"R620 free before nvdriver's (client, object, class, status)\0",
        client,
        object,
        m.class,
        err(r),
    );
    if r != Ok(0) {
        return Some(status(r));
    }
    crate::gsp_bringup::r620_forget(client, object);
    drop_subtree(Some(g), m.gpu, client, object);
    recount_r620_events();
    None
}

/// Before nvdriver frees a client of the caller that the R620 forwarder created in GSP-RM: the client goes in GSP-RM
/// first, with every object there (the reason is `r620_free_lazy_first`'s). `Some(status)`: GSP-RM refused, the free
/// fails and everything stays. A client GSP-RM never got is left to `post`.
#[inline(never)]
fn r620_free_client_first(client: u32, owner: u64) -> Option<u32> {
    let root = live()
        .iter()
        .find(|m| m.used && m.class == CLASS_ROOT && m.client == client && m.lazy && m.owner == owner)
        .copied()?;
    if !crate::gsp_bringup::r620_mirrored(client, client) {
        return None;
    }
    let g = layer(root.gpu)?;
    let r = g.rm_free(client, 0, client);
    trace(
        b"R620 free client before nvdriver's (client, gpu, status)\0",
        client,
        root.gpu,
        err(r),
        0,
    );
    if r != Ok(0) {
        return Some(status(r));
    }
    crate::gsp_bringup::r620_forget(client, client);
    objs::client_free(g, client);
    drop_client(root.gpu, client);
    recount_r620_events();
    None
}

/// GSP-RM did not free `client`, whose channels there keep the addresses of its USERD and notifiers, and nvdriver frees
/// its memory objects next (the file's close): their video memory stays allocated for good, as a range no client owns,
/// so the allocator never hands those frames out again. Their system memory needs nothing: the channels hold uses of
/// their own (`ga10x_objects::Chan::pins`). A leak, not a reuse.
#[inline(never)]
fn keep_channel_video(node: &mut Node, g: &Ga10xGpu, client: u32) {
    use nv_rs_core::rmapi::memory::{Backing, Object};
    objs::channel_memory(g, client, |handle| {
        let Some(m) = node.classes.memory.find(client, handle) else {
            return;
        };
        if !matches!(m.backing, Backing::Video { .. }) {
            return;
        }
        // one kept copy per range: the USERD of a workload's channels often share one object, and a client whose
        // free failed again must not take a slot per reference each time. A range is one GPU's: the same offset on
        // another GPU is other memory.
        if node
            .classes
            .memory
            .objects
            .iter()
            .flatten()
            .any(|o| o.client == 0 && o.duped && o.gpu == m.gpu && o.backing == m.backing)
        {
            return;
        }
        let kept = Object {
            client: 0,
            handle: 0,
            p2p: 0,
            duped: true,
            ..m
        };
        let st = match node.classes.memory.insert(kept) {
            Ok(()) => 0,
            Err(s) => {
                // no slot for the copy (the table could not grow): the client's own record becomes the kept one, so
                // the close that follows finds nothing of the object to free and the range stays allocated. Its CPU
                // mappings end here as that free would end them (unmapping video memory asks nothing of the OS)
                if let Some(o) = node.classes.memory.find_mut(client, handle) {
                    *o = kept;
                }
                node.classes.memory.drop_mappings(client, handle, |_| {});
                s.0
            }
        };
        trace(
            b"R620 client not freed: its channel's video memory kept (client, memory, status)\0",
            client,
            handle,
            st,
            0,
        );
    });
}

/// The classes that live in GSP-RM on Turing–Blackwell GPUs (nvdriver keeps a placeholder for the handle).
fn gsp_only(class: u32) -> bool {
    matches!(class, 0xa06c | 0x9067 | 0x2081)
        || is_gsp_channel_class(class)
        || is_gsp_gr_class(class)
        || is_gsp_copy_class(class)
        || is_gsp_media_class(class)
}

/// The mirror of an allocation; `Some(status)` when it concerned a GA10x GPU (non-zero: the escape fails).
#[inline(never)]
fn post_alloc(
    node: &mut Node,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
    owner: u64,
) -> Option<u32> {
    let mirror = |gpu: u32| Mirror {
        used: true,
        gpu,
        owner,
        client,
        parent,
        object,
        class,
        lazy: false,
    };
    match class {
        0x80 => {
            let gpu = node.classes.find(client, object)?.gpu_id;
            let g = ga10x::get(gpu)?;
            if !ensure_client(g, client, owner) {
                return Some(ST_INVALID_STATE);
            }
            // NV0080_ALLOC_PARAMETERS (56 bytes): GSP-RM has one device, 0; no shared / target clients
            let p = scratch(56);
            fw::copy(p, params);
            for o in [0usize, 4, 8, 12] {
                wr(p, o, 0);
            }
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"alloc device (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            Some(record(g, mirror(gpu)).err().unwrap_or(0))
        }
        0x2080 => {
            let dev = find(client, parent)?;
            let g = ga10x::get(dev.gpu)?;
            let p = scratch(4); // NV2080_ALLOC_PARAMETERS: subDeviceId 0
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"alloc subdevice (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            Some(record(g, mirror(dev.gpu)).err().unwrap_or(0))
        }
        // FERMI_VASPACE_A: forwarded with the user's parameters (NV_VASPACE_ALLOCATION_PARAMETERS, 0x38 bytes). One
        // UVM will own (flags IS_EXTERNALLY_OWNED 0x8) gets its page directory from UVM later
        // (NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY); any other gets the kernel side's, with GSP-RM's reserved range.
        0x90f1 => {
            let par = find(client, parent)?;
            let g = ga10x::get(par.gpu)?;
            let p = scratch(0x38);
            let n = params.len().min(0x38);
            fw::copy(&mut p[..n], &params[..n]);
            let flags = rd(p, 4);
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"alloc VA space (client, object, flags, status)\0",
                client,
                object,
                flags,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            if let Err(st) = record(g, mirror(par.gpu)) {
                return Some(st);
            }
            if flags & 0x8 == 0 {
                let k = objs::vas_kernel_side(g, client, object);
                trace(
                    b"VA space directories (object, root, status)\0",
                    object,
                    k.map_or(0, |(_, root)| (root >> 12) as u32),
                    err(k.map(|(st, _)| st)),
                    0,
                );
                if k.map(|(st, _)| st) != Ok(0) {
                    // both go: GSP-RM's object and the mirror
                    let _ = g.rm_free(client, parent, object);
                    drop_subtree(Some(g), par.gpu, client, object);
                    return Some(status(k.map(|(st, _)| st)).max(ST_INVALID_STATE));
                }
            }
            Some(0)
        }
        // Channel group, context share, channel, compute/3D, copy, and media objects: GSP-RM's, with the kernel-side parts.
        c if matches!(c, 0xa06c | 0x9067)
            || is_gsp_channel_class(c)
            || is_gsp_gr_class(c)
            || is_gsp_copy_class(c)
            || is_gsp_media_class(c) =>
        {
            let Some(par) = find(client, parent) else {
                // a GSP-RM placeholder without a GSP-RM parent: refuse it rather than leave a handle with no object
                return node
                    .classes
                    .find(client, object)
                    .filter(|e| ga10x::is_ga10x(e.gpu_id))
                    .map(|_| ST_INVALID_STATE);
            };
            let g = ga10x::get(par.gpu)?;
            let len = params.len().min(0x400);
            let p = scratch(len);
            fw::copy(p, &params[..len]);
            let r = if class == 0xa06c {
                objs::tsg_alloc(g, client, parent, object, p)
            } else if class == 0x9067 {
                objs::ctxshare_alloc(g, client, parent, object, p)
            } else if is_gsp_channel_class(class) {
                channel(node, g, client, parent, object, class, p)
            } else if is_gsp_gr_class(class) {
                match subdevice_of(client, par.gpu) {
                    Some(sub) => objs::gr_object_alloc(g, client, sub, parent, object, class, p),
                    None => Ok(ST_INVALID_STATE),
                }
            } else if is_gsp_media_class(class) {
                let sub = subdevice_of(client, par.gpu).unwrap_or(0);
                objs::media_object_alloc(g, client, sub, parent, object, class, p)
            } else {
                g.rm_alloc(client, parent, object, class, p)
            };
            trace(
                b"alloc (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            // back to the caller: the context share's subcontext id, a channel's ChID only (the kernel-side fields
            // of NV_CHANNEL_ALLOC_PARAMS stay ours, as with NVIDIA's kernel side)
            if is_gsp_channel_class(class) {
                wr(params, 0x84, rd(p, 0x84));
            } else if class == 0x9067 {
                wr(params, 8, rd(p, 8));
            }
            Some(record(g, mirror(par.gpu)).err().unwrap_or(0))
        }
        // Events (NV01_EVENT_OS_EVENT) and the debugger (GT200_DEBUGGER) below GSP-RM objects: forwarded as NVIDIA's
        // kernel side does (an event's OS-event pointer stays kernel-side: data 0). An event GSP-RM refuses keeps
        // nvdriver's own answer.
        0x79 | 0x83de => {
            let par = find(client, parent)?;
            let g = ga10x::get(par.gpu)?;
            // a non-stall event on the subdevice (GR0, CE..): the GPU's interrupts go on
            if class == 0x79 && par.class == 0x2080 && rd(params, 12) & 0x0800_0000 != 0 {
                crate::ga10x_events::arm(g);
            }
            let len = params.len().min(0x400);
            let p = scratch(len);
            fw::copy(p, &params[..len]);
            if class == 0x79 && len >= 0x18 {
                wr(p, 0x10, 0);
                wr(p, 0x14, 0);
            }
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"alloc event / debugger (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(if class == 0x79 { 0 } else { status(r) });
            }
            Some(record(g, mirror(par.gpu)).err().unwrap_or(0))
        }
        // pure GSP-side objects below a mirrored subdevice: NV2081_BINAPI
        0x2081 => {
            let sub = find(client, parent)?;
            let g = ga10x::get(sub.gpu)?;
            let p = scratch(params.len().min(256));
            fw::copy(p, params);
            let r = g.rm_alloc(client, parent, object, class, p);
            if r != Ok(0) {
                return Some(status(r));
            }
            Some(record(g, mirror(sub.gpu)).err().unwrap_or(0))
        }
        c if gsp_only(c) => None,
        _ => None,
    }
}

/// The R620 session's allocations. `None` when the allocation does not concern its GPU (the GA10x path decides), else
/// `Some(status)`; non-zero fails the escape and takes the local placeholder back.
///  - a device on the R620 GPU, and the subdevices and VA spaces below it: lazy mirrors (the forwarder creates them in
///    GSP-RM before the client's first request);
///  - channel groups, context shares, channels, GR and copy objects: the client is mirrored first, then the object is
///    created in GSP-RM with its kernel-side parts (`ga10x_objects::*_620`);
///  - events (`NV_RM_RPC_ALLOC_EVENT`: CLIENT_RM set, data 0; a refusal keeps nvdriver's own event) and the debugger
///    below mirrored objects.
#[inline(never)]
fn r620_post_alloc(
    node: &mut Node,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
    owner: u64,
) -> Option<u32> {
    let entry = |gpu: u32, lazy: bool| Mirror {
        used: true,
        gpu,
        owner,
        client,
        parent,
        object,
        class,
        lazy,
    };
    if class == 0x80 {
        let gpu = node.classes.find(client, object)?.gpu_id;
        if !gsp_client::r620_gpu(gpu) || layer(gpu).is_none() {
            return None;
        }
        if find_root(gpu, client).is_none()
            && !add(Mirror {
                parent: 0,
                object: client,
                class: CLASS_ROOT,
                ..entry(gpu, true)
            })
        {
            return Some(ST_NO_MEMORY);
        }
        return Some(if add(entry(gpu, true)) {
            0
        } else {
            ST_NO_MEMORY
        });
    }
    let par = find(client, parent);
    let gpu = match par {
        Some(p) => p.gpu,
        None => node.classes.find(client, object)?.gpu_id,
    };
    if !gsp_client::r620_gpu(gpu) {
        return None;
    }
    match class {
        0x2080 | 0x90f1 => {
            let par = par.filter(|p| p.lazy)?;
            let _ = par;
            Some(if add(entry(gpu, true)) {
                0
            } else {
                ST_NO_MEMORY
            })
        }
        c if r620_layer_class(c) => {
            // an object only GSP-RM can run, below nothing GSP-RM knows: refused rather than a handle with no object
            let Some(par) = par else {
                return Some(ST_INVALID_STATE);
            };
            let Some(g) = layer(gpu) else {
                return Some(ST_INSUFFICIENT_RESOURCES);
            };
            if g.r620_prepare().is_err() {
                return Some(ST_INSUFFICIENT_RESOURCES);
            }
            let st = crate::gsp_bringup::r620_mirror_client(client);
            if st != 0 {
                trace(
                    b"R620 alloc: client not mirrored (client, object, class, status)\0",
                    client,
                    object,
                    class,
                    st,
                );
                return Some(st);
            }
            let r = if class == 0xa06c {
                if par.class != 0x80 {
                    Ok(ST_INVALID_ARGUMENT)
                } else {
                    objs::tsg_alloc_620(g, client, parent, object, params)
                }
            } else if class == 0x9067 {
                objs::ctxshare_alloc_620(g, client, parent, object, params)
            } else if is_gsp_channel_class(class) {
                r620_channel(node, g, client, parent, object, class, params)
            } else if is_gsp_gr_class(class) {
                match subdevice_of(client, gpu) {
                    Some(sub) => {
                        objs::gr_object_alloc_620(g, client, sub, parent, object, class, params)
                    }
                    None => Ok(ST_INVALID_STATE),
                }
            } else if is_gsp_media_class(class) {
                let sub = subdevice_of(client, gpu).unwrap_or(0);
                objs::media_object_alloc_620(g, client, sub, parent, object, class, params)
            } else {
                objs::ce_object_alloc_620(g, client, parent, object, class, params)
            };
            trace(
                b"R620 alloc (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            Some(record(g, entry(gpu, false)).err().unwrap_or(0))
        }
        0x79 => {
            // `eventapiConstruct` (event_api.c:90-163): CPU-RM gives GSP-RM the event only when its source is a
            // subdevice, a channel descendant or a debugger session (`_eventRpcForType`, 655-680) of the same client,
            // below the source, with hParentClient, hClass, notifyIndex | CLIENT_RM and data 0
            // (`NV_RM_RPC_ALLOC_EVENT`, rpc.h:332-352). nvdriver's own event stays either way (CPU-RM posts it).
            let par = par?;
            let rpc_source = par.class == 0x2080
                || is_gsp_gr_class(par.class)
                || is_gsp_copy_class(par.class)
                || is_gsp_media_class(par.class)
                || par.class == 0x83de;
            if !rpc_source || params.len() < objabi::EVENT_ALLOC_PARAMS {
                return None;
            }
            let parent_client = match rd(params, 0) {
                0 => client,
                c => c,
            };
            if parent_client != client {
                return None;
            }
            let g = layer(gpu)?;
            let is_nonstall = par.class == 0x2080 && rd(params, 12) & 0x0800_0000 != 0;
            let st = crate::gsp_bringup::r620_mirror_client(client);
            if st != 0 {
                trace(
                    b"R620 event: client not mirrored (object, status)\0",
                    object,
                    st,
                    0,
                    0,
                );
                return Some(0);
            }
            let mut p = [0u8; objabi::EVENT_ALLOC_PARAMS];
            if objabi::encode_event_alloc(&mut p, parent_client, class, rd(params, 12)).is_err() {
                return None;
            }
            let r = g.rm_alloc(client, parent, object, class, &mut p);
            trace(
                b"R620 event -> GSP-RM (object, source class, notify index, status)\0",
                object,
                par.class,
                rd(params, 12),
                err(r),
            );
            if r != Ok(0) {
                // a refusal keeps nvdriver's own event (as the GA10x layer)
                return Some(0);
            }
            let st = record(g, entry(gpu, false)).err().unwrap_or(0);
            if st == 0 && is_nonstall {
                crate::ga10x_events::r620_attach_nonstall_irq(g);
            }
            Some(st)
        }
        0x83de => {
            // GT200_DEBUGGER below a mirrored object: forwarded as the GA10x layer forwards it
            let _par = par?;
            let g = layer(gpu)?;
            let st = crate::gsp_bringup::r620_mirror_client(client);
            if st != 0 {
                return Some(st);
            }
            let len = params.len().min(0x400);
            let p = scratch(len);
            fw::copy(p, &params[..len]);
            let r = g.rm_alloc(client, parent, object, class, p);
            trace(
                b"R620 debugger (client, object, class, status)\0",
                client,
                object,
                class,
                err(r),
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            Some(record(g, entry(gpu, false)).err().unwrap_or(0))
        }
        _ => None,
    }
}

/// The GPU's view of `len` bytes (all when `None`) at `offset` of a client memory object
/// (`memdescGetPhysAddr(AT_GPU)`, kernel_channel.c:616-625): video memory at its FB offset, uncached; system memory at
/// its DMA address, cached, cut at the first DMA discontinuity. With the system memory's OS token (0 for video).
#[inline(never)]
fn r620_memdesc(
    node: &Node,
    gpu: u32,
    client: u32,
    handle: u32,
    offset: u64,
    len: Option<u64>,
) -> Option<(nv_rs_core::gpu::gsp_rpc::MemDescParams, u64)> {
    use nv_rs_core::gpu::gsp_rpc::{MemDescParams, ADDR_FBMEM, ADDR_SYSMEM};
    use nv_rs_core::rmapi::memory::Backing;
    let (mem_handle, ctx_off) = node.classes.resolve_memory_with_offset(client, handle);
    let ctx_limit_bytes = node
        .classes
        .find(client, handle)
        .filter(|e| e.kind == nv_rs_core::rmapi::gpu::Kind::ContextDma && e.ctxdma_limit != 0)
        .map_or(0, |e| e.ctxdma_limit.saturating_add(1));
    let m = node.classes.memory.find(client, mem_handle)?;
    let offset = offset.checked_add(ctx_off)?;
    let size = m.size;
    if offset >= size {
        return None;
    }
    let avail = size - offset;
    let default_len = if ctx_limit_bytes != 0 {
        ctx_limit_bytes.min(avail)
    } else {
        avail
    };
    let len = len.unwrap_or(default_len);
    if len == 0 || len > avail {
        return None;
    }
    match m.backing {
        Backing::Video { offset: fb, .. } => Some((
            MemDescParams {
                base: fb.checked_add(offset)?,
                size: len,
                address_space: ADDR_FBMEM,
                cache_attrib: 1,
            },
            0,
        )),
        Backing::System { pages, .. } => {
            let first = offset / 0x1000;
            let last = (offset + len - 1) / 0x1000;
            let mut base = 0u64;
            let mut contiguous = len;
            for page in first..=last {
                let mut dma = 0u64;
                if unsafe { nv_rs_rmapi_os_page_dma(gpu, pages, page, &mut dma) } != 0 {
                    return None;
                }
                if page == first {
                    base = dma;
                } else if dma != base + (page - first) * 0x1000 {
                    contiguous = (page - first) * 0x1000 - offset % 0x1000;
                    break;
                }
            }
            Some((
                MemDescParams {
                    base: base + offset % 0x1000,
                    size: contiguous,
                    address_space: ADDR_SYSMEM,
                    cache_attrib: 0,
                },
                pages,
            ))
        }
        _ => None,
    }
}

/// An R620 channel (620 `NV_CHANNEL_ALLOC_PARAMS`): USERD = hUserdMemory[0] + userdOffset[0], 512 bytes the GPU sees
/// whole; the error notifier and the ECC one, when given, from their objects (`kchannelConstruct`,
/// kernel_channel.c:605-650; USERD must be the client's, 2294).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn r620_channel(
    node: &mut Node,
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    p: &mut [u8],
) -> Result<u32, i32> {
    use objabi::channel_620 as c;
    const ST_INVALID_OBJECT_HANDLE: u32 = 0x33;
    if p.len() < c::REQUEST_MIN {
        return Ok(ST_INVALID_ARGUMENT);
    }
    let gpu = g.gpu_id;
    let userd_off = fw::rd64(p, c::USERD_OFFSET).unwrap_or(u64::MAX);
    let Some(userd) = r620_memdesc(
        node,
        gpu,
        client,
        rd(p, c::H_USERD_MEMORY),
        userd_off,
        Some(0x200),
    )
    .filter(|(m, _)| m.size == 0x200) else {
        return Ok(ST_INVALID_OBJECT_HANDLE);
    };
    let err_handle = rd(p, c::H_OBJECT_ERROR);
    let err_is_ctxdma = err_handle != 0
        && node
            .classes
            .find(client, err_handle)
            .is_some_and(|e| e.kind == nv_rs_core::rmapi::gpu::Kind::ContextDma);
    let err = if err_handle != 0 {
        match r620_memdesc(node, gpu, client, err_handle, 0, None) {
            Some((m, tok)) => Some((m, tok, err_is_ctxdma)),
            None => return Ok(ST_INVALID_OBJECT_HANDLE),
        }
    } else {
        None
    };
    let ecc_handle = rd(p, c::H_OBJECT_ECC_ERROR);
    let ecc = if ecc_handle != 0 {
        match r620_memdesc(node, gpu, client, ecc_handle, 0, None) {
            Some(e) => Some(e),
            None => return Ok(ST_INVALID_OBJECT_HANDLE),
        }
    } else {
        None
    };
    trace(
        b"R620 channel memory (USERD, error notifier)\0",
        userd.0.base as u32,
        (userd.0.base >> 32) as u32,
        err.map_or(0, |(m, _, _)| m.base as u32),
        err.map_or(0, |(m, _, _)| (m.base >> 32) as u32),
    );
    // the work-submit slot moves only within the error notifier's memory object (`Memory::Length`)
    let err_mem_handle = unwrap_memory_handle(node, client, err_handle);
    let err_size = match err {
        Some((m, _, _)) => m.size,
        None => 0,
    };
    let dev_space_id = node.classes.device_default_space_id(client, parent);
    objs::channel_alloc_620(
        g,
        client,
        parent,
        object,
        class,
        p,
        userd,
        err,
        err_mem_handle,
        err_size,
        ecc,
        dev_space_id,
    )
}

/// Before nvdriver frees `client`'s object `object` (not a GSP-RM one): a GA10x channel that uses it as USERD or
/// error notifier is freed first, in GSP-RM and here, as stock RM frees a channel with its error notifier
/// (`refAddDependant`): GSP-RM must never keep the address of frames that go back to the allocator. `Some(status)`:
/// GSP-RM refused a channel's free; the free of the memory fails with it, and its frames stay. Only on the GPUs where
/// the caller (`owner`, the file) owns `client`: this runs before nvdriver's own checks, so another file's client is
/// left to them.
#[inline(never)]
fn free_memory_users(client: u32, owner: u64, object: u32) -> Option<u32> {
    let mut gpus = [u32::MAX; 8];
    let mut n = 0;
    for m in live().iter() {
        if m.used
            && m.class == CLASS_ROOT
            && m.client == client
            && m.owner == owner
            && n < gpus.len()
        {
            gpus[n] = m.gpu;
            n += 1;
        }
    }
    for &gpu in &gpus[..n] {
        let Some(g) = layer(gpu) else { continue };
        while let Some((chan, tsg)) = objs::channel_using_memory(g, client, object) {
            let r = g.rm_free(client, tsg, chan);
            trace(
                b"free channel before its memory (channel, memory, status)\0",
                chan,
                object,
                err(r),
                0,
            );
            if r != Ok(0) {
                return Some(status(r));
            }
            drop_subtree(Some(&mut *g), gpu, client, chan);
            objs::obj_free(g, client, chan);
        }
    }
    None
}

/// `AMPERE_CHANNEL_GPFIFO_A`: USERD = hUserdMemory[0] (+0x20) + userdOffset[0] (+0x40), which must be video memory
/// with the 512-byte USERD inside it; the error notifier = hObjectError (+0), its first system-memory page.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn channel(
    node: &mut Node,
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    p: &mut [u8],
) -> Result<u32, i32> {
    let userd_off = u64::from(rd(p, 0x40)) | u64::from(rd(p, 0x44)) << 32;
    let userd = node
        .classes
        .memory
        .find(client, rd(p, 0x20))
        .map(|m| m.backing);
    let userd_pa = match userd {
        Some(nv_rs_core::rmapi::memory::Backing::Video { offset, bytes, .. })
            if userd_off.checked_add(0x200).is_some_and(|end| end <= bytes) =>
        {
            offset + userd_off
        }
        _ => return Ok(ST_INVALID_ARGUMENT),
    };
    let (mut err_pa, mut err_token, mut err_vram) = (0u64, 0u64, false);
    let err_mem_handle = unwrap_memory_handle(node, client, rd(p, 0));
    if let Some(m) = node.classes.memory.find(client, err_mem_handle) {
        match m.backing {
            nv_rs_core::rmapi::memory::Backing::System { pages, .. } => {
                if unsafe { nv_rs_rmapi_os_page_dma(g.gpu_id, pages, 0, &mut err_pa) } == 0 {
                    err_token = pages;
                } else {
                    err_pa = 0;
                }
            }
            nv_rs_core::rmapi::memory::Backing::Video { offset, .. } => {
                err_pa = offset;
                err_vram = true;
            }
            _ => {}
        }
    }
    trace(
        b"channel memory (USERD, error notifier)\0",
        userd_pa as u32,
        (userd_pa >> 32) as u32,
        err_pa as u32,
        (err_pa >> 32) as u32,
    );
    let dev_space_id = node.classes.device_default_space_id(client, parent);
    objs::channel_alloc(
        g,
        client,
        parent,
        object,
        class,
        p,
        userd_pa,
        err_pa,
        err_token,
        err_vram,
        dev_space_id,
    )
}

fn subdevice_of(client: u32, gpu: u32) -> Option<u32> {
    live()
        .iter()
        .find(|m| m.used && m.client == client && m.class == 0x2080 && m.gpu == gpu)
        .map(|m| m.object)
}
/// `client` goes in GSP-RM on every GPU it was mirrored to, after nvdriver freed it or before nvdriver frees it (a
/// file's close: `node` is given then, for what an R620 client GSP-RM did not free must keep).
#[inline(never)]
fn free_client(mut node: Option<&mut Node>, client: u32) {
    let roots: [Option<(u32, bool)>; 8] = {
        let mut r = [None; 8];
        let mut n = 0;
        for m in live().iter() {
            if m.used && m.class == CLASS_ROOT && m.client == client && n < 8 {
                r[n] = Some((m.gpu, m.lazy));
                n += 1;
            }
        }
        r
    };
    for (gpu, lazy) in roots.into_iter().flatten() {
        if lazy {
            // the R620 forwarder's client: freed here (the forwarder forgets it and sends nothing), once GSP-RM has it
            let mirrored = crate::gsp_bringup::r620_forget(client, client);
            let r = match layer(gpu) {
                Some(g) => {
                    let r = if mirrored {
                        g.rm_free(client, 0, client)
                    } else {
                        Ok(0)
                    };
                    if r == Ok(0) {
                        objs::client_free(g, client);
                    } else if let Some(node) = node.as_deref_mut() {
                        // the layer keeps the channels' state (a leak, not a reuse); nvdriver frees the memory next
                        keep_channel_video(node, g, client);
                    }
                    r
                }
                None => Ok(0),
            };
            trace(
                b"R620 free client (client, gpu, mirrored, status)\0",
                client,
                gpu,
                u32::from(mirrored),
                err(r),
            );
        } else if let Some(g) = ga10x::get(gpu) {
            let r = g.rm_free(client, 0, client);
            trace(
                b"free client (client, gpu, status)\0",
                client,
                gpu,
                err(r),
                0,
            );
            if r == Ok(0) {
                objs::client_free(g, client);
            }
        }
        drop_client(gpu, client);
    }
    if gsp_client::r620_running() {
        recount_r620_events();
    }
}

/// A file was released: its clients go, in GSP-RM too, before nvdriver frees them (`close_full`) with their memory.
#[inline(never)]
pub(crate) fn close(node: &mut Node, owner: u64) {
    while let Some(c) = live()
        .iter()
        .find(|e| e.used && e.class == CLASS_ROOT && e.owner == owner)
        .map(|e| e.client)
    {
        free_client(Some(&mut *node), c);
    }
}

/// nvdriver destroyed objects of `gpu` on its own (the last device-file close: `gpu_release_with`): their GSP-RM
/// mirrors go too, so a client reopening the GPU can use the same handles again.
#[inline(never)]
pub(crate) fn sync_gpu(node: &mut Node, gpu: u32) {
    if layer(gpu).is_none() {
        return;
    }
    loop {
        let gone = live()
            .iter()
            .find(|m| {
                m.used
                    && m.gpu == gpu
                    && m.class == 0x80
                    && node.classes.find(m.client, m.object).is_none()
            })
            .copied();
        let Some(m) = gone else { break };
        if m.lazy {
            r620_free_lazy(m, m.client, m.parent, m.object);
            continue;
        }
        let Some(g) = layer(gpu) else { break };
        let r = g.rm_free(m.client, m.parent, m.object);
        trace(
            b"free detached device (client, object, status)\0",
            m.client,
            m.object,
            err(r),
            0,
        );
        drop_subtree(
            if r == Ok(0) { Some(&mut *g) } else { None },
            gpu,
            m.client,
            m.object,
        );
    }
}

// ---- RM events (GA10x and GV100) ----

/// The deferred retry of RM events (rmapi_node.c's work item, under the RM API node's lock): what the IRQ threads
/// could not post because the node stayed busy is posted now, and the events GSP-RM sent the R620 session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_events_retry(node: *mut core::ffi::c_void) {
    crate::ga10x_events::retry(|gpu, mask| {
        unsafe { nv_rs_gpu_events(node, gpu, mask) };
    });
    if !node.is_null() {
        deliver_r620_events(unsafe { &*(node as *mut Node) });
    }
}

// ---- GSP-RM's events on the R620 session ----

/// `NVC56F_NOTIFIERS_RC` (clc56fsw.h:29): the channel event CPU-RM posts after an RC.
const CHANNEL_NOTIFIER_RC: u32 = 0;

/// Posts the OS event of nvdriver's event record `record` (dataless, as the non-stall events).
fn post_record(node: &Node, record: u64) -> bool {
    match node
        .classes
        .events
        .os
        .iter()
        .flatten()
        .find(|o| o.serial == record)
    {
        Some(os) => {
            unsafe { nv_rs_rmapi_file_post(os.file) };
            true
        }
        None => false,
    }
}

/// Every event registered on `client`'s `source` for `index` (`notifyEvents` / `osEventNotificationWithInfo` over
/// the source's list). The number posted.
fn post_source_events(node: &Node, client: u32, source: u32, index: u32) -> u32 {
    let mut n = 0;
    for e in node.classes.events.events.iter().flatten() {
        if e.client == client
            && e.source == source
            && e.notify_index & nv_rs_core::rmapi::event::NOTIFY_INDEX_MASK == index
            && post_record(node, e.record)
        {
            n += 1;
        }
    }
    n
}

/// `gpuNotifySubDeviceEvent` (gpu_rmapi.c:624-732): on every subdevice of `gpu`, whichever client, whose action for
/// `index` is not DISABLE (the default; `NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION` sets it, `r620_set_notification`)
/// every event registered for `index` is posted; a SINGLE action goes back to DISABLE after it fired. The number
/// posted.
fn post_subdevice_events(node: &Node, gpu: u32, index: u32) -> u32 {
    let mut n = 0;
    for a in actions().iter_mut().filter(|a| a.used && a.gpu == gpu) {
        let action = a.actions.get(index);
        if action == objabi::NOTIFY_ACTION_DISABLE {
            continue;
        }
        for e in node.classes.events.events.iter().flatten() {
            if e.client == a.client
                && e.source == a.subdevice
                && e.notify_index & nv_rs_core::rmapi::event::NOTIFY_INDEX_MASK == index
                && post_record(node, e.record)
            {
                n += 1;
            }
        }
        if action == objabi::NOTIFY_ACTION_SINGLE {
            a.actions.put(index, objabi::NOTIFY_ACTION_DISABLE);
            a.used = !a.actions.is_empty();
        }
    }
    n
}

/// GSP-RM's `POST_EVENT` and `RC_TRIGGERED` on the R620 session, handed on as CPU-RM does. Under the RM API node's
/// lock (the deferred event work); no RM request is made here.
///  - `POST_EVENT` (`_kgspRpcPostEvent`, kernel_gsp.c:670-746): with bNotifyList every event of the event's source
///    for that index (on a subdevice, every subdevice event of the GPU), else that event;
///  - `RC_TRIGGERED` (`_kgspRpcRCTriggered`, 811-950): the channel (by ChID or instance block), or every channel of
///    its group with scope TSG, gets its error notifier written (`krcErrorSetNotifier`) and its RC event posted
///    (`_krcErrorSendChannelEventNotifications`), then the GPU's subdevice RC_ERROR events
///    (`krcErrorNotifyClients_KERNEL`); an unknown channel ends it there, as stock returns INVALID_CHANNEL.
#[inline(never)]
fn deliver_r620_events(node: &Node) {
    let mut payload = [0u8; crate::gsp_bringup::R620_EVENT_BYTES];
    while let Some((function, len)) = crate::gsp_bringup::r620_event_pop(&mut payload) {
        let Some(g) = gsp_client::r620_any() else {
            continue;
        };
        let payload = &payload[..len];
        if function == nv_rs_core::gpu::gsp_rpc::event::POST_EVENT {
            let Some(e) = objabi::decode_post_event(payload) else {
                continue;
            };
            let found = node
                .classes
                .events
                .events
                .iter()
                .flatten()
                .find(|x| x.client == e.client && x.handle == e.event)
                .copied();
            let posted = match found {
                None => 0,
                Some(x) if e.notify_list => {
                    let index = e.notify_index & nv_rs_core::rmapi::event::NOTIFY_INDEX_MASK;
                    let subdevice = node
                        .classes
                        .find(x.client, x.source)
                        .is_some_and(|s| s.kind == nv_rs_core::rmapi::gpu::Kind::Subdevice);
                    if subdevice {
                        post_subdevice_events(node, g.gpu_id, index)
                    } else {
                        post_source_events(node, x.client, x.source, index)
                    }
                }
                Some(x) => u32::from(post_record(node, x.record)),
            };
            trace(
                b"R620 POST_EVENT (event, notify index, list, posted)\0",
                e.event,
                e.notify_index,
                u32::from(e.notify_list),
                posted,
            );
        } else if function == nv_rs_core::gpu::gsp_rpc::event::RC_TRIGGERED {
            let Some(rc) = objabi::decode_rc_triggered(payload) else {
                continue;
            };
            if rc.gfid != 0 {
                continue;
            }
            // the VRAM scrubber's own channel is no client's: the scrubber goes Invalid (ga10x_scrub::rc_triggered),
            // and the subdevices get RC_ERROR as stock's krcErrorNotifyClients_KERNEL posts it for any channel
            // (kernel_rc_notification.c:553-558)
            if crate::ga10x_scrub::rc_triggered(g, &rc) {
                post_subdevice_events(node, g.gpu_id, objabi::NV2080_NOTIFIERS_RC_ERROR);
                continue;
            }
            // so is the UVM kernel channel's (managed plan S2, ga10x_uvmch::rc_triggered): Invalid, logged, no client's
            if crate::ga10x_uvmch::rc_triggered(g, &rc) {
                post_subdevice_events(node, g.gpu_id, objabi::NV2080_NOTIFIERS_RC_ERROR);
                continue;
            }
            let chid = if rc.info_type == 0 {
                Some(rc.chid)
            } else {
                objs::chid_of_instance_620(g, rc.instblk)
            };
            let tsg_scope = rc.scope == objabi::RC_SCOPE_TSG;
            // krcErrorSetNotifier: every listed channel's error notifier first, then their events
            let mut n = 0usize;
            while let Some((_, _, token)) =
                chid.and_then(|chid| objs::rc_channel_620(g, chid, tsg_scope, n))
            {
                objs::write_rc_notifier_620(g, token, rc.except_type, rc.engine);
                n += 1;
            }
            crate::ga10x_gsp::error(
                g.pci,
                b"R620 RC (ChID, exception, engine, channels notified)\0",
                u64::from(chid.unwrap_or(u32::MAX)),
                u64::from(rc.except_type),
                u64::from(rc.engine),
                n as u64,
            );
            if n == 0 {
                continue;
            }
            let mut k = 0usize;
            while let Some((client, channel, _)) =
                chid.and_then(|chid| objs::rc_channel_620(g, chid, tsg_scope, k))
            {
                post_source_events(node, client, channel, CHANNEL_NOTIFIER_RC);
                k += 1;
            }
            post_subdevice_events(node, g.gpu_id, objabi::NV2080_NOTIFIERS_RC_ERROR);
        }
    }
}

/// The non-stall interrupts of nvdriver's GPU `gpu` whose slots are in `mask` happened: every OS-event file with a
/// non-stall event registered for one of them on a subdevice of `gpu` (nvdriver's own object table says which GPU) is
/// posted (`engineNonStallIntrNotify` -> `nv_post_event`: dataless, the file's poll reports it). Returns the number
/// of non-stall events registered on the GPU for any slot. Runs under the RM API node's lock (rmapi_node.c
/// `nv_rs_rmapi_engine_events`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_events(
    node: *mut core::ffi::c_void,
    gpu: u32,
    mask: u32,
) -> u32 {
    unsafe {
        if node.is_null() {
            return 0;
        }
        let node = &*(node as *mut Node);
        let events = &node.classes.events;
        let mut registered = 0u32;
        for e in events.events.iter().flatten() {
            if !e.nonstall {
                continue;
            }
            let Some(slot) = crate::ga10x_events::slot_of_notifier(e.notify_index & 0xffff) else {
                continue;
            };
            match node.classes.find(e.client, e.source) {
                Some(entry) if entry.gpu_id == gpu => {}
                _ => continue,
            }
            registered += 1;
            if mask & (1 << slot) == 0 {
                continue;
            }
            if let Some(os) = events.os.iter().flatten().find(|o| o.serial == e.record) {
                nv_rs_rmapi_file_post(os.file);
            }
        }
        registered
    }
}

// ---- for nvdriver's UVM node (/dev/nvidia-rs-uvm) on a GA10x GPU ----

/// UVM stops a channel (`stop_channel_context`, before it unmaps the channel's buffers): a GA10x channel lives in
/// GSP-RM, so the stop and the eviction of its GR context go there, with UVM's `bImmediate` (`nvGpuOpsStopChannel`).
/// `None`: not a GA10x channel.
#[inline(never)]
pub(crate) fn ga10x_stop_channel(client: u32, handle: u32, immediate: bool) -> Option<u32> {
    let m = find(client, handle)?;
    if !is_gsp_channel_class(m.class) {
        return None;
    }
    let g = layer(m.gpu)?;
    let sub = subdevice_of(client, m.gpu).unwrap_or(0);
    let stopped = objs::stop_channel(g, client, sub, handle, immediate);
    Some(status(stopped))
}

/// True when `gpu` is a Turing–Blackwell GPU run by GSP-RM.
pub(crate) fn ga10x_gpu(gpu: u32) -> bool {
    ga10x::is_ga10x(gpu) || crate::gsp_bringup::has_active_session(gpu)
}

/// A leaf PTE for a GPU a GSP-client layer runs (a GA10x on GSP-RM 580, or the R620 Ada session; Turing+ either way):
/// the Volta kinds UVM uses mapped to Turing's (GENERIC_16BX2 0xfe -> GENERIC_MEMORY 0x06, SMSKED_MESSAGE 0xca ->
/// 0x0f; `gsp_client::turing_pte_kind`). Other GPUs keep theirs.
pub(crate) fn ga10x_kind(gpu: u32, pte: u64) -> u64 {
    // `ga10x_gpu` keeps the GPUs of a live legacy GSP-RM session (`gsp_bringup`) in, as before.
    if !(ga10x_gpu(gpu) || crate::gsp_client::is_gsp_client(gpu)) {
        return pte;
    }
    nv_rs_core::gpu::gsp_client::turing_pte_kind(pte)
}

/// TLB invalidate of a GA10x GPU (all PDBs). `None`: not one; `Some(false)`: the invalidate timed out.
pub(crate) fn ga10x_flush(gpu: u32) -> Option<bool> {
    let g = ga10x::get(gpu)?;
    let ok = g.mem.tlb_invalidate(0).is_ok();
    if !ok {
        crate::ga10x_gsp::error(g.pci, b"TLB invalidate timed out\0", 0, 0, 0, 0);
    }
    Some(ok)
}

/// The UVM page directory of an externally owned VA space of a GA10x GPU: SET_PAGE_DIRECTORY (root, 4 PDE3
/// entries, aperture) or UNSET_PAGE_DIRECTORY in GSP-RM, on the device above the space. `None`: not one.
#[inline(never)]
pub(crate) fn ga10x_page_directory(
    client: u32,
    vas: u32,
    root: Option<u64>,
    sysmem: bool,
) -> Option<u32> {
    let m = find(client, vas)?;
    if m.class != 0x90f1 {
        return None;
    }
    let g = ga10x::get(m.gpu)?;
    let device = match find(client, m.parent) {
        Some(p) if p.class == 0x2080 => p.parent,
        Some(p) => p.object,
        None => return None,
    };
    let r = match root {
        Some(r) => objs::set_page_directory(g, client, device, vas, r, sysmem),
        None => objs::unset_page_directory(g, client, device, vas),
    };
    trace(
        b"page directory (VA space, set, root, status)\0",
        vas,
        u32::from(root.is_some()),
        (root.unwrap_or(0) >> 12) as u32,
        err(r),
    );
    Some(status(r))
}

/// UVM_REGISTER_CHANNEL on a GA10x channel, out of line (keeps nvdriver's generic frame small): fills `out` with
/// the channel's runlist, group and context buffers; false when the channel is not a GA10x one.
#[inline(never)]
pub(crate) fn ga10x_retain_into(
    client: u32,
    object: u32,
    out: &mut nv_rs_core::uvm::va_space::ChannelInfo,
) -> bool {
    let Some(m) = find(client, object) else {
        return false;
    };
    if !is_gsp_channel_class(m.class) {
        return false;
    }
    let Some(g) = layer(m.gpu) else {
        return false;
    };
    if g.r620 {
        return r620_retain_into(g, client, object, out);
    }
    let (mut ids, mut pa, mut size) = ([0u32; 12], [0u64; 12], [0u64; 12]);
    let Some((runlist, tsg, n)) =
        objs::channel_info(g, client, object, &mut ids, &mut pa, &mut size)
    else {
        return false;
    };
    out.token = (u64::from(client) << 32) | u64::from(object);
    out.runlist_id = runlist;
    out.tsg = Some(tsg);
    let n = n.min(out.resources.len());
    for i in 0..n {
        out.resources[i] = nv_rs_core::uvm::va_space::ChannelResource {
            id: ids[i],
            descriptor: pa[i],
            alignment: 4096,
            size: size[i],
            page_size: 4096,
        };
    }
    out.resource_count = n;
    trace(
        b"UVM retain channel (channel, runlist, group, buffers)\0",
        object,
        runlist,
        tsg,
        n as u32,
    );
    true
}

/// UVM_REGISTER_CHANNEL on an R620 channel: the buffers `GR_GET_CTX_BUFFER_SIZE` counted (MAIN, PM, PATCH, the
/// globals) with their alignments, the runlist and the channel group's TSG id (`nvGpuOpsRetainChannel`, tsgId = grpID).
#[inline(never)]
fn r620_retain_into(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    out: &mut nv_rs_core::uvm::va_space::ChannelInfo,
) -> bool {
    let mut bufs = [objabi::CtxBuffer::default(); 12];
    let mut pa = [0u64; 12];
    let Some((runlist, tsg, n)) =
        objs::channel_buffers_620(g, client, object, &mut bufs, Some(&mut pa))
    else {
        return false;
    };
    out.token = (u64::from(client) << 32) | u64::from(object);
    out.runlist_id = runlist;
    out.tsg = Some(tsg);
    let n = n.min(out.resources.len());
    for i in 0..n {
        let b = bufs[i];
        out.resources[i] = nv_rs_core::uvm::va_space::ChannelResource {
            id: u32::from(b.id),
            descriptor: pa[i],
            alignment: b.alignment,
            size: b.size,
            page_size: 4096,
        };
    }
    out.resource_count = n;
    // the fault handler's instance-table fields (managed plan S3a): recorded, not used yet; noted with
    // `uvm_r620_faults` >= 1
    if let Some(i) = objs::channel_instance_620(g, client, object) {
        out.instance = i;
        crate::uvm_r620::channel_retained(g.pci, object, &i);
    }
    trace(
        b"R620 UVM retain channel (channel, runlist, TSG id, buffers)\0",
        object,
        runlist,
        tsg,
        n as u32,
    );
    true
}

/// The binding of a GA10x channel's context buffers at the VAs UVM chose: PROMOTE_CTX with VAs in GSP-RM. `None`:
/// not a GA10x channel.
#[inline(never)]
pub(crate) fn ga10x_bind(client: u32, handle: u32, resources: &[(u32, u64)]) -> Option<u32> {
    let m = find(client, handle)?;
    if !is_gsp_channel_class(m.class) {
        return None;
    }
    let g = layer(m.gpu)?;
    if resources.is_empty() {
        // a channel without a GR context (copy engines): nothing to bind (NVIDIA's UVM sends no PROMOTE_CTX either)
        return Some(0);
    }
    let sub = subdevice_of(client, m.gpu)?;
    let (mut ids, mut vas) = ([0u32; 16], [0u64; 16]);
    let n = resources.len().min(16);
    for i in 0..n {
        ids[i] = resources[i].0;
        vas[i] = resources[i].1;
    }
    let st = status(objs::bind_channel(
        g,
        client,
        sub,
        handle,
        &ids[..n],
        &vas[..n],
    ));
    trace(
        b"UVM bind channel (channel, buffers, main VA, status)\0",
        handle,
        n as u32,
        (vas[0] >> 12) as u32,
        st,
    );
    Some(st)
}

/// P2P between GPUs one of which is a GA10x: the bus address of `owner`'s video memory at `vram_off` (`len` bytes)
/// through its BAR1 identity window (the GA10x one maps all of VRAM; a V100's nvdriver window as far as
/// `bar1_identity_bytes` says). The mapping GPU's PTEs then point there with the system-memory aperture: a PCIe write
/// to the peer's BAR (no mailbox, nothing asked of GSP-RM). `None`: not such a pair, or outside the window.
#[inline(never)]
pub(crate) fn ga10x_peer_bar1(local: u32, owner: u32, vram_off: u64, len: u64) -> Option<u64> {
    if !ga10x_gpu(local) && !ga10x_gpu(owner) {
        return None;
    }
    let end = vram_off.checked_add(len)?;
    if let Some(g) = ga10x::get(owner) {
        if end > g.mem.bar1_mapped {
            return None;
        }
        return Some(g.mem.bar1_phys + vram_off);
    }
    if end > crate::rmapi_node::bar1_identity_bytes(owner) {
        return None;
    }
    unsafe { crate::rmapi_node::bar1_p2p_bus_base(owner) }.map(|b| b + vram_off)
}
