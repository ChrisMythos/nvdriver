//! Host tests of the handle database that do not need the oracle record.
use super::client::tests::Table;
use super::client::UserWrites;
use super::control_table::ControlMethod;
use super::server::*;
use super::status;
use crate::resources::{self, ResourceDescriptor};
use nv_rs_abi::NvStatus;
extern crate std;
use std::vec::Vec;

/// Constructs every class, so that trees the first slice cannot build yet can be used to
/// exercise the destruction order.
struct AnyClass {
    destroyed: Vec<u32>,
}
impl Objects for AnyClass {
    fn construct(
        &mut self,
        _: &ObjectRef,
        _: &'static ResourceDescriptor,
        _: &mut [u8],
        _: &Scope,
    ) -> NvStatus {
        status::OK
    }
    fn destruct(&mut self, object: &ObjectRef) {
        self.destroyed.push(object.handle);
    }
    fn control(&mut self, _: &ObjectRef, _: &ControlMethod, _: &mut [u8]) -> NvStatus {
        status::NOT_SUPPORTED
    }
}

const CALLER: Caller = Caller {
    owner: 7,
    pid: 0,
    admin: false,
    gpu_access: 0,
    pinned: false,
};
const EMPTY: Table = Table {
    probed: &[],
    attached: &[],
    imex: 0,
};

fn legacy(client: u32, object: u32, cmd: u32, params_size: u32) -> Control {
    Control {
        client,
        object,
        cmd,
        flags: 0,
        params_size,
        pointer_nonnull: params_size != 0,
    }
}

/// The non-legacy 620 sizes stay exempt from the 580 table.
#[test]
fn r620_accepts_resized_controls() {
    for cmd in [
        0x2080_012f,
        0x2081_0108,
        0x2080_0102,
        0x2080_121b,
        0x2080_019f,
        0x2080_3002,
    ] {
        assert!(r620_any_size_control(cmd), "{cmd:#x}");
    }
    // legacy commands are sized by GSP-RM alone, not by this list
    assert!(!r620_any_size_control(0x2080_852e));
    assert!(!r620_any_size_control(0x2080_a613));
}

/// The controls NVML 620 sends at a size the 580 table does not have and stock checks exactly
/// (the 620 NVOC export tables): REMAPPED_BANKS 8208, NVLINK_GET_PLATFORM_INFO 40,
/// GET_GPU_FABRIC_PROBE_INFO 320. The R580 ABI keeps 16 / 39 / 56.
#[test]
fn r620_grown_controls_are_checked_at_their_620_size() {
    let mut server = Server::<4, 16>::new();
    server.set_client_abi(super::client::ClientAbi::R620);
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let root = client(&mut server, &mut objects);
    let plan = |server: &Server<4, 16>, cmd: u32, size: u32| {
        server.control_plan(&CALLER, &legacy(root, root, cmd, size))
    };
    for (cmd, size, old) in [
        (0x2080_1361, 8208, 16),
        (0x2080_3083, 40, 39),
        (0x2080_01a3, 320, 56),
    ] {
        assert_eq!(r620_control_size(cmd), Some(size));
        assert_eq!(plan(&server, cmd, size), ControlPlan::Copy(size as usize));
        assert_eq!(
            plan(&server, cmd, old),
            ControlPlan::Done(status::INVALID_ARGUMENT)
        );
        server.set_client_abi(super::client::ClientAbi::R580);
        assert_eq!(plan(&server, cmd, old), ControlPlan::Copy(old as usize));
        assert_eq!(
            plan(&server, cmd, size),
            ControlPlan::Done(status::INVALID_ARGUMENT)
        );
        server.set_client_abi(super::client::ClientAbi::R620);
    }
    // NV0073_CTRL_CMD_SYSTEM_GET_ACTIVE: 20 in 620 (staleSorIndex), 16 in the 580 table; an R580
    // client may send either (`r620_resized_control`), an R620 client the 620 size only
    assert_eq!(r620_control_size(0x0073_010c), Some(20));
    assert_eq!(plan(&server, 0x0073_010c, 20), ControlPlan::Copy(20));
    assert_eq!(
        plan(&server, 0x0073_010c, 16),
        ControlPlan::Done(status::INVALID_ARGUMENT)
    );
    server.set_client_abi(super::client::ClientAbi::R580);
    for size in [16, 20] {
        assert_eq!(
            plan(&server, 0x0073_010c, size),
            ControlPlan::Copy(size as usize)
        );
    }
}

/// `NV2080_CTRL_CMD_BUS_GET_PCI_INFO_V2` (0x2080183c) is in the 620 Subdevice export table only:
/// the R580 client ABI does not see it, the R620 ABI sees it at 28 bytes.
#[test]
fn pci_info_v2_is_an_r620_export_only() {
    use super::client::ClientAbi;
    assert!(control_info(0x2080_183c).is_none());
    assert!(control_info_for(ClientAbi::R580, 0x2080_183c).is_none());
    assert_eq!(
        control_info_for(ClientAbi::R620, 0x2080_183c).map(|m| m.param_size),
        Some(28)
    );
    // the 580 catalog is the same for both
    for cmd in [0x2080_1801, 0x2080_1802, 0x0000_3d0f] {
        assert_eq!(
            control_info_for(ClientAbi::R620, cmd).map(|m| (m.class, m.param_size)),
            control_info(cmd).map(|m| (m.class, m.param_size))
        );
    }
}

/// RM_USER_SHARED_DATA (0xde) is RS_REQUIRED: a NULL parameter pointer is INVALID_ARGUMENT for the
/// R580 client ABI (580.178.04); only the R620 ABI takes it as no parameters (the 620 NVML).
#[test]
fn user_shared_data_without_parameters_only_for_the_r620_abi() {
    use super::client::ClientAbi;
    assert_eq!(
        alloc_parameter_size(ClientAbi::R580, 0xde, false),
        Err(status::INVALID_ARGUMENT)
    );
    assert_eq!(alloc_parameter_size(ClientAbi::R580, 0xde, true), Ok(8));
    assert_eq!(alloc_parameter_size(ClientAbi::R620, 0xde, false), Ok(0));
    assert_eq!(alloc_parameter_size(ClientAbi::R620, 0xde, true), Ok(8));
    // the exception is that class's only
    for abi in [ClientAbi::R580, ClientAbi::R620] {
        assert_eq!(
            alloc_parameter_size(abi, 0xc36f, false),
            Err(status::INVALID_ARGUMENT)
        );
    }
}

/// `RmGssLegacyRpcCmd` (rmapi_gss_legacy_control.c:57-95): with the R620 ABI a command with bit
/// 15 set is checked for privilege, pointer/size and the copy limit only; the 580 table's sizes
/// do not apply. The R580 ABI (GV100, GA10x) keeps the table.
#[test]
fn r620_gss_legacy_plan_follows_stock() {
    let mut server = Server::<4, 16>::new();
    server.set_client_abi(super::client::ClientAbi::R620);
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let root = client(&mut server, &mut objects);
    let admin = Caller {
        admin: true,
        ..CALLER
    };
    // 852f is 776 bytes in the 580 table, 844 in 620; 852b 2836 vs 3324
    for (cmd, size) in [
        (0x2080_852f, 844),
        (0x2080_852b, 3324),
        (0x2080_a0a8, 32_908),
    ] {
        assert_eq!(
            server.control_plan(&CALLER, &legacy(root, root, cmd, size)),
            ControlPlan::Copy(size as usize),
            "{cmd:#x}"
        );
    }
    // privileged legacy commands need an administrator, before anything else is looked at
    assert_eq!(
        server.control_plan(&CALLER, &legacy(0xdead, 0xdead, 0x2080_c5a0, 16)),
        ControlPlan::Done(status::INSUFFICIENT_PERMISSIONS)
    );
    assert_eq!(
        server.control_plan(&admin, &legacy(root, root, 0x2080_c5a0, 16)),
        ControlPlan::Copy(16)
    );
    // pointer and size disagree
    let mut bad = legacy(root, root, 0x2080_852f, 844);
    bad.pointer_nonnull = false;
    assert_eq!(
        server.control_plan(&CALLER, &bad),
        ControlPlan::Done(status::INVALID_ARGUMENT)
    );
    bad = legacy(root, root, 0x2080_852f, 0);
    bad.pointer_nonnull = true;
    assert_eq!(
        server.control_plan(&CALLER, &bad),
        ControlPlan::Done(status::INVALID_ARGUMENT)
    );
    // above the copy limit (2 MiB, 32 MiB privileged), before the client lookup
    assert_eq!(
        server.control_plan(&CALLER, &legacy(0xdead, 0xdead, 0x2080_852f, 3 << 20)),
        ControlPlan::Done(status::INVALID_ARGUMENT)
    );
    assert_eq!(
        server.control_plan(&admin, &legacy(0xdead, 0xdead, 0x2080_c5a0, 33 << 20)),
        ControlPlan::Done(status::INVALID_ARGUMENT)
    );
    // then the client
    assert_eq!(
        server.control_plan(&CALLER, &legacy(0xdead, 0xdead, 0x2080_852f, 844)),
        ControlPlan::Done(status::INVALID_CLIENT)
    );
    let stranger = Caller {
        owner: CALLER.owner + 1,
        ..CALLER
    };
    assert_eq!(
        server.control_plan(&stranger, &legacy(root, root, 0x2080_852f, 844)),
        ControlPlan::Done(status::INVALID_CLIENT)
    );
    // a block one RPC cannot carry (no continuation records yet): NOT_SUPPORTED, no copy
    assert_eq!(
        server.control_plan(&CALLER, &legacy(root, root, 0x2080_a0a4, 67_396)),
        ControlPlan::Done(status::NOT_SUPPORTED)
    );
    assert_eq!(
        server.control_plan(&CALLER, &legacy(root, root, 0x2080_a613, 79_936)),
        ControlPlan::Done(status::NOT_SUPPORTED)
    );
    // the legacy bit wins over the NULL-command shortcut, as in `_nv04ControlWithSecInfo`
    assert_eq!(
        server.control_plan(&CALLER, &legacy(root, root, 0x2080_8000, 4)),
        ControlPlan::Copy(4)
    );

    server.set_client_abi(super::client::ClientAbi::R580);
    assert_eq!(
        server.control_plan(&CALLER, &legacy(root, root, 0x2080_852f, 844)),
        ControlPlan::Done(status::INVALID_ARGUMENT)
    );
    assert_eq!(
        server.control_plan(&CALLER, &legacy(root, root, 0x2080_852f, 776)),
        ControlPlan::Copy(776)
    );
    assert_eq!(
        server.control_plan(&CALLER, &legacy(root, root, 0x2080_a613, 79_936)),
        ControlPlan::Done(status::INVALID_ARGUMENT)
    );
}

/// Objects whose controls must never be called: the R620 server answers legacy commands itself.
struct NoControl;
impl Objects for NoControl {
    fn construct(
        &mut self,
        _: &ObjectRef,
        _: &'static ResourceDescriptor,
        _: &mut [u8],
        _: &Scope,
    ) -> NvStatus {
        status::OK
    }
    fn destruct(&mut self, _: &ObjectRef) {}
    fn control(&mut self, object: &ObjectRef, method: &ControlMethod, _: &mut [u8]) -> NvStatus {
        panic!(
            "control {:#x} reached the class of {:#x}",
            method.id, object.handle
        );
    }
}

/// CPU-RM never answers a legacy command: NOT_SUPPORTED on anything with a GPU (the forwarder
/// sends it to GSP-RM on a device or subdevice), OBJECT_NOT_FOUND without one (`gpuGetByRef`).
#[test]
fn r620_gss_legacy_never_reaches_the_classes() {
    let mut server = Server::<4, 64>::new();
    server.set_client_abi(super::client::ClientAbi::R620);
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let (root, _) = workload_tree(&mut server, &mut objects);
    let run = |server: &mut Server<4, 64>, object: u32, cmd: u32, size: u32| {
        let mut params = std::vec![0u8; size as usize];
        server.control(
            &CALLER,
            &legacy(root, object, cmd, size),
            &mut params,
            &EMPTY,
            &mut NoControl,
            &mut UserWrites::default(),
        )
    };
    for object in [0x100, 0x101, 0x110, 0x140, 0x170] {
        assert_eq!(
            run(&mut server, object, 0x2080_852f, 844),
            status::NOT_SUPPORTED,
            "{object:#x}"
        );
    }
    assert_eq!(
        run(&mut server, root, 0x2080_852f, 844),
        status::OBJECT_NOT_FOUND
    );
    assert_eq!(
        run(&mut server, 0x999, 0x2080_852f, 844),
        status::OBJECT_NOT_FOUND
    );
    // the R580 ABI still asks the classes (here: AnyClass's NOT_SUPPORTED), at the 580 size
    server.set_client_abi(super::client::ClientAbi::R580);
    let mut params = [0u8; 776];
    assert_eq!(
        server.control(
            &CALLER,
            &legacy(root, 0x101, 0x2080_852f, 776),
            &mut params,
            &EMPTY,
            &mut objects,
            &mut UserWrites::default(),
        ),
        status::NOT_SUPPORTED
    );
}

fn client<const C: usize, const R: usize>(
    server: &mut Server<C, R>,
    objects: &mut AnyClass,
) -> u32 {
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&CALLER, &mut request, false, &mut [], objects),
        status::OK
    );
    request.new
}

fn child<const C: usize, const R: usize>(
    server: &mut Server<C, R>,
    objects: &mut AnyClass,
    root: u32,
    parent: u32,
    handle: u32,
    class: u32,
) -> NvStatus {
    let size = resources::parameter_size(class, true).unwrap() as usize;
    let mut params = std::vec![0u8; size];
    let mut request = Alloc {
        root,
        parent,
        new: handle,
        class,
        flags: 0,
    };
    server.alloc(&CALLER, &mut request, true, &mut params, objects)
}

/// The tree of the workload's context: device, subdevice, a VA space, a channel group with
/// a context share and two channels carrying engine objects, and memory.
fn workload_tree(server: &mut Server<4, 64>, objects: &mut AnyClass) -> (u32, Vec<Node>) {
    let root = client(server, objects);
    let nodes: Vec<Node> = [
        (root, 0x100, 0x80),
        (0x100, 0x101, 0x2080),
        (0x100, 0x110, 0x90f1),
        (0x100, 0x120, 0x40),
        (0x100, 0x121, 0x3e),
        (0x100, 0x130, 0xa06c),
        (0x130, 0x131, 0x9067),
        (0x130, 0x140, 0xc36f),
        (0x140, 0x141, 0xc3c0),
        (0x140, 0x142, 0xc3b5),
        (0x130, 0x150, 0xc36f),
        (0x150, 0x151, 0xc3b5),
        (0x100, 0x160, 0xa06c),
        (0x160, 0x161, 0xc36f),
        (0x101, 0x170, 0xc361),
    ]
    .into_iter()
    .map(|(parent, handle, class)| {
        assert_eq!(
            child(server, objects, root, parent, handle, class),
            status::OK,
            "{handle:#x}"
        );
        let descriptor = resources::lookup(class).unwrap();
        Node {
            parent,
            handle,
            key: (descriptor.internal_class, handle),
            high: descriptor.free_priority != 0,
        }
    })
    .collect();
    (root, nodes)
}

#[derive(Clone, Copy)]
struct Node {
    parent: u32,
    handle: u32,
    key: (u32, u32),
    high: bool,
}

/// The public algorithm written out directly: clientUpdatePendingFreeList (prepend the
/// target, then recurse into its children in child-map order with bMove) and
/// rmclientPostProcessPendingFreeList (each high-priority entry, in list order up to the
/// freed target, is updated again).
fn reference_order(nodes: &[Node], target: u32, target_is_client: bool) -> Vec<u32> {
    fn update(nodes: &[Node], list: &mut Vec<u32>, handle: u32) {
        list.retain(|entry| *entry != handle);
        list.insert(0, handle);
        let mut children: Vec<&Node> = nodes.iter().filter(|node| node.parent == handle).collect();
        children.sort_by_key(|node| node.key);
        for node in children {
            update(nodes, list, node.handle);
        }
    }
    let mut list = Vec::new();
    update(nodes, &mut list, target);
    let snapshot = list.clone();
    for handle in snapshot {
        if handle == target {
            break;
        }
        if nodes.iter().any(|node| node.handle == handle && node.high) {
            update(nodes, &mut list, handle);
        }
    }
    if target_is_client {
        list.retain(|entry| *entry != target);
    }
    list
}

#[test]
fn destruction_order_follows_the_pending_free_list() {
    for target in [0x100u32, 0x130, 0x140, 0x101, 0] {
        let mut server = std::boxed::Box::new(Server::<4, 64>::new());
        let mut objects = AnyClass {
            destroyed: Vec::new(),
        };
        let (root, nodes) = workload_tree(&mut server, &mut objects);
        let (handle, whole_client) = if target == 0 {
            (root, true)
        } else {
            (target, false)
        };
        let freed = server.free(&CALLER, root, handle, &mut objects);
        assert_eq!(freed.status, status::OK);
        assert_eq!(freed.client, whole_client);
        let mut expected = reference_order(&nodes, handle, whole_client);
        if whole_client {
            expected.push(root);
        }
        assert_eq!(objects.destroyed, expected, "target {target:#x}");
        if whole_client {
            assert_eq!((server.client_count(), server.resource_count()), (0, 0));
        } else {
            assert!(server.object(root, handle).is_none());
            assert_eq!(server.resource_count(), nodes.len() - expected.len());
        }
    }
}

#[test]
fn channels_and_groups_go_before_everything_else_of_a_client() {
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let (root, _) = workload_tree(&mut server, &mut objects);
    server.free(&CALLER, root, root, &mut objects);
    let position = |handle: u32| objects.destroyed.iter().position(|h| *h == handle).unwrap();
    // freePriority 1: 0xa06c and 0xc36f. Engine objects go with their channel.
    for early in [
        0x130, 0x140, 0x141, 0x142, 0x150, 0x151, 0x160, 0x161, 0x131,
    ] {
        for late in [0x100, 0x101, 0x110, 0x120, 0x121, 0x170] {
            assert!(position(early) < position(late), "{early:#x} {late:#x}");
        }
    }
    assert!(position(0x141) < position(0x140) && position(0x140) < position(0x130));
    assert_eq!(*objects.destroyed.last().unwrap(), root);
}

#[test]
fn closing_a_file_frees_only_its_clients() {
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let first = client(&mut server, &mut objects);
    let other = Caller {
        owner: 8,
        pid: 0,
        admin: false,
        gpu_access: 0,
        pinned: false,
    };
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&other, &mut request, false, &mut [], &mut objects),
        status::OK
    );
    assert_eq!(
        child(&mut server, &mut objects, first, first, 0, 0xcb33),
        status::OK
    );
    assert_eq!(server.close_owner(7, &mut objects), 1);
    assert!(!server.client_exists(first));
    assert!(server.client_exists(request.new));
    assert_eq!(server.resource_count(), 0);
    assert_eq!(server.close_owner(7, &mut objects), 0);
}

#[test]
fn object_table_without_classes_has_only_the_client() {
    let mut server = std::boxed::Box::new(Server::<2, 4>::new());
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&CALLER, &mut request, false, &mut [], &mut NoObjects),
        status::OK
    );
    let root = request.new;
    let mut device = Alloc {
        root,
        parent: root,
        new: 0,
        class: 0x80,
        flags: 0,
    };
    let mut params = [0u8; 56];
    assert_eq!(
        server.alloc(&CALLER, &mut device, true, &mut params, &mut NoObjects),
        status::NOT_SUPPORTED
    );
    // The handle was assigned before the constructor ran, as in the original.
    assert_eq!(device.new, RESOURCE_HANDLE_BASE);
    assert_eq!(server.resource_count(), 0);
    // A client command without a body, and a full client table.
    let control = Control {
        client: root,
        object: root,
        cmd: 0xd01,
        flags: 0,
        params_size: 12,
        pointer_nonnull: true,
    };
    assert_eq!(
        server.control_plan(&CALLER, &control),
        ControlPlan::Copy(12)
    );
    assert_eq!(
        server.control(
            &CALLER,
            &control,
            &mut [0; 12],
            &EMPTY,
            &mut NoObjects,
            &mut UserWrites::default()
        ),
        status::NOT_SUPPORTED
    );
    let mut second = request;
    second.new = 0;
    assert_eq!(
        server.alloc(&CALLER, &mut second, false, &mut [], &mut NoObjects),
        status::OK
    );
    let mut third = request;
    third.new = 0;
    assert_eq!(
        server.alloc(&CALLER, &mut third, false, &mut [], &mut NoObjects),
        status::INSUFFICIENT_RESOURCES
    );
}

#[test]
fn control_table_lookup() {
    let probed = control_info(0x214).unwrap();
    assert_eq!(
        (probed.param_size, probed.flags, probed.handler),
        (384, 0x109, 19633)
    );
    assert_eq!(control_info(0x20800102).unwrap().param_size, 564);
    assert!(control_info(0x2ff).is_none());
    assert!(control_info(0x101).is_none());
    assert!(is_null_command(0x20800000) && !is_null_command(0x101));
}
