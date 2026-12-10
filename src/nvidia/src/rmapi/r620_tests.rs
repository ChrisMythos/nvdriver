//! The R620 routing decisions against stock CPU-RM's rules (see `r620.rs`).
use super::*;

const SUB: Option<u32> = Some(0x2080);
const DEV: Option<u32> = Some(0x80);
const NS: u32 = 0x56;

#[test]
fn flat_limit_is_one_rpc() {
    // 0xffd0 - 0x20 - 0x28
    assert_eq!(MAX_FLAT_PARAMS, 65_416);
}

#[test]
fn gss_legacy_bits() {
    assert!(is_gss_legacy(0x2080_852e));
    assert!(is_gss_legacy(0x2080_a0a4));
    assert!(is_gss_legacy(0x2080_9019));
    assert!(!is_gss_legacy(0x2080_1802));
    assert!(!is_gss_legacy(0x00de_0001));
    assert!(is_gss_legacy_privileged(0x2080_c5a0));
    assert!(!is_gss_legacy_privileged(0x2080_a613));
    assert_eq!(gss_legacy_max_params(0x2080_a613), 2 << 20);
    assert_eq!(gss_legacy_max_params(0x2080_c5a0), 32 << 20);
}

/// `RmGssLegacyRpcCmd` forwards every legacy command on a device or subdevice, whatever the
/// export tables say; the laptop exclusion of 852e/a613/a637 is gone.
#[test]
fn legacy_commands_go_to_gsp_on_device_and_subdevice() {
    for cmd in [
        0x2080_852e,
        0x2080_852b,
        0x2080_852f,
        0x2080_a613,
        0x2080_a0f1,
        0x2080_9019,
    ] {
        assert_eq!(control_route(cmd, NS, SUB, 844), Route::Gsp, "{cmd:#x}");
        assert_eq!(control_route(cmd, NS, DEV, 844), Route::Gsp, "{cmd:#x}");
    }
    // a VA space or an object GSP-RM does not know keeps the local answer
    assert_eq!(
        control_route(0x2080_852e, NS, Some(0x90f1), 1432),
        Route::Local
    );
    assert_eq!(
        control_route(0x2080_852e, NS, Some(0x41), 1432),
        Route::Local
    );
    assert_eq!(control_route(0x2080_852e, NS, None, 1432), Route::Local);
    // a local refusal (the checks before the copy, a lost object) stands
    assert_eq!(control_route(0x2080_852e, 0x1b, SUB, 1432), Route::Local);
    assert_eq!(control_route(0x2080_852e, 0x1f, SUB, 1432), Route::Local);
    assert_eq!(control_route(0x2080_852e, 0, SUB, 1432), Route::Local);
}

/// The deprecated v1 controls and the other pointer controls keep their local answer, whatever
/// it is (stock converts or serializes them in CPU-RM).
#[test]
fn pointer_controls_stay_local() {
    for cmd in [
        0x2080_1802,
        0x2080_0802,
        0x2080_1201,
        0x0000_0101,
        0x2080_0101,
        0x2080_1301,
        0x0080_1c01,
        0x0080_1b01,
        0x0073_136a,
        0x0080_0201,
        0x0080_170d,
        0x0041_0110,
    ] {
        assert_eq!(control_route(cmd, NS, SUB, 16), Route::Local, "{cmd:#x}");
        assert_eq!(control_route(cmd, 0, SUB, 16), Route::Local, "{cmd:#x}");
    }
}

/// A block one RPC cannot carry is refused with NOT_SUPPORTED (stock: OK through continuation
/// records, `_issueRpcAndWaitLarge`).
#[test]
fn oversized_blocks_are_refused() {
    assert_eq!(
        control_route(0x2080_a0a4, NS, SUB, 67_396),
        Route::Refuse(NS)
    );
    assert_eq!(
        control_route(0x2080_a637, NS, SUB, 96_024),
        Route::Refuse(NS)
    );
    assert_eq!(control_route(0x2080_a0a8, NS, SUB, 32_908), Route::Gsp);
    assert_eq!(
        control_route(0x2080_a0a8, NS, SUB, MAX_FLAT_PARAMS),
        Route::Gsp
    );
    assert_eq!(
        control_route(0x2080_a0a8, NS, SUB, MAX_FLAT_PARAMS + 1),
        Route::Refuse(NS)
    );
    // nothing is refused that would not have been sent
    assert_eq!(control_route(0x2080_a0a4, NS, None, 67_396), Route::Local);
}

#[test]
fn other_controls_follow_the_local_status() {
    // NOT_SUPPORTED locally on a recorded target
    assert_eq!(control_route(0x2080_1361, NS, SUB, 8208), Route::Gsp);
    assert_eq!(control_route(0x2080_3083, NS, SUB, 40), Route::Gsp);
    assert_eq!(control_route(0x2080_1361, NS, None, 8208), Route::Local);
    // answered locally
    assert_eq!(control_route(0x2080_01a3, 0, SUB, 320), Route::Local);
    assert_eq!(control_route(0x00de_0001, 0, Some(0xde), 8), Route::Local);
    assert_eq!(control_route(0x00de_0001, NS, None, 8), Route::Local);
    // GSP-RM's answer replaces the local one
    assert_eq!(control_route(0x0080_0289, 0, DEV, 8), Route::Gsp);
    assert_eq!(control_route(0x0080_1c02, 0, DEV, 12), Route::Gsp);
    // CPU-RM's own answer is final, whatever it is
    for status in [0, NS, 0x1f] {
        assert_eq!(control_route(0x2080_1823, status, SUB, 420), Route::Local);
        assert_eq!(control_route(0x2080_01a3, status, SUB, 320), Route::Local);
        assert_eq!(
            control_route(0x00de_0001, status, Some(0xde), 8),
            Route::Local
        );
    }
    assert_eq!(control_route(0x2080_012f, 0, SUB, 1824), Route::Gsp);
}

/// `may_forward` is `control_route`'s own short-circuit: when it is false the route is Local for
/// every target, so the forwarder may skip the target lookup without changing a route.
#[test]
fn may_forward_false_means_local_for_every_target() {
    let commands = [
        // the commands the tests above use
        0x2080_852e,
        0x2080_852b,
        0x2080_852f,
        0x2080_a613,
        0x2080_a0f1,
        0x2080_9019,
        0x2080_1802,
        0x2080_0802,
        0x2080_1201,
        0x0000_0101,
        0x2080_0101,
        0x2080_1301,
        0x0080_1c01,
        0x0080_1b01,
        0x0073_136a,
        0x0080_0201,
        0x0080_170d,
        0x0041_0110,
        0x2080_a0a4,
        0x2080_a637,
        0x2080_a0a8,
        0x2080_1361,
        0x2080_3083,
        0x2080_01a3,
        0x00de_0001,
        0x0080_0289,
        0x0080_1c02,
        0x2080_1823,
        0x2080_012f,
        // the rest of `gsp_owned`, GET_ENGINES_V2, and an NV0000 control on hClient
        0x2080_014a,
        0x2080_1701,
        0x2080_1801,
        0x2080_1803,
        0x2080_182a,
        0x2080_0102,
        0x2080_0170,
        0x0000_0201,
    ];
    let statuses = [0, NS, 0x1b, 0x1f];
    let targets = [
        None,
        Some(0x41),
        Some(0x80),
        Some(0x2080),
        Some(0x90f1),
        Some(0xde),
    ];
    let lengths = [8, 16, 420, 844, 1432, 67_396, MAX_FLAT_PARAMS + 1];
    let mut skipped = 0;
    for cmd in commands {
        for status in statuses {
            if may_forward(cmd, status) {
                continue;
            }
            skipped += 1;
            for target in targets {
                for len in lengths {
                    assert_eq!(
                        control_route(cmd, status, target, len),
                        Route::Local,
                        "{cmd:#x} {status:#x} {target:?} {len}"
                    );
                }
            }
        }
    }
    assert!(skipped > 0);
    // what the tests above send to GSP-RM or refuse passes the precheck
    assert!(may_forward(0x2080_1361, NS));
    assert!(may_forward(0x2080_852e, NS));
    assert!(may_forward(0x2080_a0a4, NS));
    assert!(may_forward(0x0080_0289, 0));
    assert!(may_forward(0x2080_012f, 0));
    // answered locally, a pointer control, CPU-RM's own answers: no lookup
    assert!(!may_forward(0x2080_1361, 0));
    assert!(!may_forward(0x2080_852e, 0x1f));
    assert!(!may_forward(0x2080_1802, NS));
    assert!(!may_forward(0x2080_1823, NS));
    assert!(!may_forward(0x00de_0001, NS));
}

/// `getBusInfos` (kern_bus_ctrl.c:263-578) for a GSP client, index by index: what goes to GSP-RM
/// one index at a time, what comes from PCIe config space, what is a constant.
#[test]
fn bus_info_sources_follow_get_bus_infos() {
    use BusInfoSource::*;
    let expected = |index: u32| match index {
        0x00 | 0x13 | 0x2e => Value(3),
        0x02 => Value(0),
        0x0b => Value(5),
        0x03 | 0x05 | 0x16 => Link(LINK_GPU_CAPS),
        0x04 | 0x06 => Link(LINK_ROOT_CAPS),
        0x07 | 0x09 | 0x17 => Link(LINK_GPU_CTRL_STATUS),
        0x08 | 0x0a => Link(LINK_ROOT_CTRL_STATUS),
        0x0f | 0x10 | 0x2c => Address,
        0x2f | 0x30 => GspGenInfo,
        0x34.. => Invalid,
        _ => Gsp,
    };
    for index in 0..0x40 {
        assert_eq!(bus_info_source(index), expected(index), "{index:#x}");
    }
    assert_eq!(bus_info_source(u32::MAX), Invalid);
    // the bSendRpc set for a GSP client (kern_bus_ctrl.c:279-310)
    for index in [
        0x2d, 0x14, 0x19, 0x1a, 0x1b, 0x20, 0x21, 0x22, 0x23, 0x28, 0x29, 0x2a, 0x2b, 0x18, 0x1c,
        0x1d, 0x1e, 0x1f, 0x24, 0x25, 0x26, 0x27,
    ] {
        assert_eq!(bus_info_source(index), Gsp, "{index:#x}");
    }
    assert_eq!(BUS_GET_INFO_V2_PARAMS, 4 + 8 * BUS_INFO_MAX_LIST_SIZE);
}
