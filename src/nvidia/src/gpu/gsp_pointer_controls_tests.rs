extern crate std;
use super::*;
use crate::rmapi::control_table::METHODS;
use std::collections::BTreeSet;

const R620: GspAbiVersion = GspAbiVersion::R620;
const R580: GspAbiVersion = GspAbiVersion::R580;
const ABIS: [GspAbiVersion; 2] = [R620, R580];

/// The `NvP64` list of `abi`.
fn nvp64(abi: GspAbiVersion) -> &'static [u32] {
    match abi {
        GspAbiVersion::R620 => &NVP64_CONTROLS_620,
        GspAbiVersion::R580 => &NVP64_CONTROLS_580,
    }
}

/// `holds_user_pointer` binary-searches the `NvP64` list of each ABI, so each is sorted and
/// unique; the second list holds only what neither of them does.
#[test]
fn pointer_lists_are_sorted_unique_and_disjoint() {
    for abi in ABIS {
        assert!(nvp64(abi).windows(2).all(|w| w[0] < w[1]), "{abi:?}");
    }
    let others: BTreeSet<u32> = POINTER_CONTROLS.iter().copied().collect();
    assert_eq!(others.len(), POINTER_CONTROLS.len());
    for &cmd in POINTER_CONTROLS.iter() {
        for abi in ABIS {
            assert!(nvp64(abi).binary_search(&cmd).is_err(), "{abi:?} {cmd:#x}");
        }
    }
}

/// The 580.178.04 list is the 620.73.04 list without the three commands whose difference
/// `tools/check_pointer_controls.py` finds between the two trees: NVPCF_GET_POWER_MODE_INFO
/// (no `NvP64` in 580's struct), GSP_CRYPTO_CONTROL and VIRTUAL_DISPLAY_GET_DEFAULT_EDID (not
/// exported by 580).
#[test]
fn r580_list_is_the_620_list_without_three_commands() {
    let only_620 = [0x0000_013b, 0x2080_01f2, 0xa083_0103];
    let expected: std::vec::Vec<u32> = NVP64_CONTROLS_620
        .iter()
        .copied()
        .filter(|cmd| !only_620.contains(cmd))
        .collect();
    assert_eq!(NVP64_CONTROLS_580.as_slice(), expected.as_slice());
    for cmd in only_620 {
        assert!(!forwards_flat(R620, cmd), "{cmd:#x}");
        assert!(forwards_flat(R580, cmd), "{cmd:#x}");
    }
}

/// On either ABI no control on its lists goes to GSP-RM flat. Without the check,
/// `gsp_bringup::forward_escape` would forward NV2080_CTRL_CMD_GPU_EXEC_REG_OPS (0x20800122,
/// NvP64 regOps, ctrl2080gpu.h:729 in 620, :743 in 580) and NV2080_CTRL_CMD_FB_GET_BAR1_OFFSET
/// (0x20801310) flat whenever `Node::escape_target_gpu_id` finds the object in `Node::classes`.
#[test]
fn no_pointer_control_is_forwarded_flat() {
    for abi in ABIS {
        for &cmd in nvp64(abi).iter().chain(POINTER_CONTROLS.iter()) {
            assert!(!forwards_flat(abi, cmd), "{abi:?} {cmd:#x}");
        }
        for cmd in [
            0x2080_0122, // GPU_EXEC_REG_OPS
            0x2080_1310, // FB_GET_BAR1_OFFSET
            0x2080_110b, // FIFO_DISABLE_CHANNELS
            0x83de_0315, // DEBUG_READ_MEMORY
            0x83de_0316, // DEBUG_WRITE_MEMORY
            0x2080_2204, // RC_READ_VIRTUAL_MEM
        ] {
            assert!(holds_user_pointer(abi, cmd), "{abi:?} {cmd:#x}");
            assert!(!forwards_flat(abi, cmd), "{abi:?} {cmd:#x}");
        }
        // the V2 forms carry their lists inline and still go
        for cmd in [
            0x2080_0102, // GPU_GET_INFO_V2
            0x2080_0110, // GPU_GET_NAME_STRING
            0x2080_1303, // FB_GET_INFO_V2
            0x2080_1823, // BUS_GET_INFO_V2
            0x0080_0292, // GPU_GET_CLASSLIST_V2
        ] {
            assert!(!holds_user_pointer(abi, cmd), "{abi:?} {cmd:#x}");
            assert!(forwards_flat(abi, cmd), "{abi:?} {cmd:#x}");
        }
    }
}

/// The three exported controls flagged ROUTE_TO_PHYSICAL that FINN does not serialize, the same
/// in 620.73.04 and 580.178.04: DEFERRED_API, DEFERRED_API_INTERNAL and MIGRATE_ENGINE_CTX_DATA.
const STOCK_FLAT: [u32; 3] = [0x5080_0101, 0x5080_0104, 0xb06f_010d];

/// Stock forwards these three to GSP-RM as they are: `serverSerializeCtrlDown` returns with the
/// block unchanged (rmapi_finn.c:85-87 in 620, :86-88 in 580) and `rmresControl_Prologue_IMPL`
/// sends `NV_RM_RPC_CONTROL` (resource.c:289). So they hold an `NvP64` but are on no list, and
/// `forward_escape` forwards them flat on either ABI. The original 580.178.04 method table
/// (`control_table::METHODS`) flags each of them ROUTE_TO_PHYSICAL (0x40) as well.
#[test]
fn route_to_physical_controls_stock_forwards_flat_still_go() {
    const ROUTE_TO_PHYSICAL: u32 = 0x40;
    for cmd in STOCK_FLAT {
        let mut entries = METHODS.iter().filter(|m| m.id == cmd).peekable();
        assert!(entries.peek().is_some(), "{cmd:#x} not exported");
        for m in entries {
            assert_ne!(
                m.flags & ROUTE_TO_PHYSICAL,
                0,
                "{cmd:#x} flags {:#x}",
                m.flags
            );
        }
        assert!(!POINTER_CONTROLS.contains(&cmd), "{cmd:#x}");
        for abi in ABIS {
            assert!(nvp64(abi).binary_search(&cmd).is_err(), "{abi:?} {cmd:#x}");
            assert!(!holds_user_pointer(abi, cmd), "{abi:?} {cmd:#x}");
            assert!(forwards_flat(abi, cmd), "{abi:?} {cmd:#x}");
            assert!(
                escape_forwards_flat(abi, escape::RM_CONTROL, &control_top(cmd)),
                "{abi:?} {cmd:#x}"
            );
        }
    }
}

/// `NVOS54_PARAMETERS` of an `NV_ESC_RM_CONTROL`: hClient, hObject, cmd at +8, flags, params,
/// paramsSize, status.
fn control_top(cmd: u32) -> [u8; 0x20] {
    let mut top = [0u8; 0x20];
    top[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    top[4..8].copy_from_slice(&0x5c00_0002u32.to_le_bytes());
    top[8..12].copy_from_slice(&cmd.to_le_bytes());
    top[16..24].copy_from_slice(&0x7fff_0000_1000u64.to_le_bytes());
    top[24..28].copy_from_slice(&48u32.to_le_bytes());
    top
}

/// The check `forward_escape` makes: it reads the command of an `NV_ESC_RM_CONTROL` block at +8
/// and refuses a pointer control on either ABI. Other escapes and blocks too short to hold a
/// command are left to the forwarder.
#[test]
fn forward_escape_refuses_a_pointer_control() {
    for abi in ABIS {
        let reg_ops = control_top(0x2080_0122); // GPU_EXEC_REG_OPS
        assert!(!escape_forwards_flat(abi, escape::RM_CONTROL, &reg_ops));
        let bar1 = control_top(0x2080_1310); // FB_GET_BAR1_OFFSET
        assert!(!escape_forwards_flat(abi, escape::RM_CONTROL, &bar1));
        let deprecated = control_top(0x2080_0101); // GPU_GET_INFO (v1)
        assert!(!escape_forwards_flat(abi, escape::RM_CONTROL, &deprecated));
        // an inline V2 control still goes
        let info_v2 = control_top(0x2080_0102);
        assert!(escape_forwards_flat(abi, escape::RM_CONTROL, &info_v2));
        // only NV_ESC_RM_CONTROL carries a command at +8
        for other in [
            escape::RM_FREE,
            escape::RM_ALLOC,
            escape::RM_DUP_OBJECT,
            0x57,
        ] {
            assert!(escape_forwards_flat(abi, other, &reg_ops), "{other:#x}");
        }
        // a block too short for NVOS54_PARAMETERS is not read
        assert!(escape_forwards_flat(
            abi,
            escape::RM_CONTROL,
            &reg_ops[..0x1f]
        ));
        assert!(escape_forwards_flat(abi, escape::RM_CONTROL, &[]));
    }
}

/// The CPU-RM-only controls (`gsp_host_side_control`) never go to GSP-RM from the session forwarder either, on
/// both GSP RPC ABIs (615 API clients: `server_tests`): ioctl and modeset dispatch both reach it only through `escape_forwards_flat`.
#[test]
fn host_side_controls_are_never_forwarded_by_the_session_forwarder() {
    for abi in ABIS {
        for cmd in crate::rmapi::server::GSP_HOST_SIDE_CONTROLS {
            assert!(
                !escape_forwards_flat(abi, escape::RM_CONTROL, &control_top(cmd)),
                "{abi:?} {cmd:#x}"
            );
            // other escapes carry no command at +8
            assert!(escape_forwards_flat(
                abi,
                escape::RM_ALLOC,
                &control_top(cmd)
            ));
        }
    }
}

/// Every control the RM API node copies a nested buffer for keeps the user's pointer in its flat
/// block, so none of them goes to GSP-RM flat on either ABI. Probed over the control table and
/// stock's deprecated converter table (rmapi_deprecated_control.c:78-88), which is not exported.
#[test]
fn nested_buffer_controls_never_go_flat() {
    type Node = crate::rmapi::node::ControlNode<4, 16>;
    let deprecated = [
        0x0000_0101,
        0x2080_0802,
        0x2080_1802,
        0x0080_1c01,
        0x2080_0101,
        0x0073_136a,
        0x0080_1b01,
        0x2080_1301,
    ];
    let mut planned = BTreeSet::new();
    for cmd in METHODS.iter().map(|m| m.id).chain(deprecated) {
        let mut top = [0u8; 0x20];
        top[8..12].copy_from_slice(&cmd.to_le_bytes());
        // a count of 1 in either of the first two words, a user pointer in each of the next two
        let mut params = [0u8; 32];
        params[0] = 1;
        params[4] = 1;
        params[8..16].copy_from_slice(&0x7fff_0000_1000u64.to_le_bytes());
        params[16..24].copy_from_slice(&0x7fff_0000_2000u64.to_le_bytes());
        for len in [16usize, 24, 32] {
            if Node::nested_plan(&top, &params[..len]).is_some() {
                planned.insert(cmd);
                for abi in ABIS {
                    assert!(!forwards_flat(abi, cmd), "{abi:?} {cmd:#x}");
                }
            }
        }
    }
    assert!(
        planned.len() >= 15,
        "the nested-buffer plans moved: {planned:x?}"
    );
}

#[test]
fn ga10x_route_refuses_v1_caps_controls_without_a_nested_buffer() {
    for cmd in [
        0x0080_1102,
        0x0080_1301,
        0x0080_1401,
        0x0080_1701,
        0x0080_1801,
        0x2080_2a01,
    ] {
        assert!(!ga10x_route_forwards_flat(cmd, true), "{cmd:#x}");
    }
}

/// The GA10x route (`gsp_route::pre`) never forwards a pointer control flat, whether or not
/// the caller's block came with a nested buffer: every `NvP64` control of either ABI and every
/// POINTER_CONTROLS entry. The examples from the finding are named. The three ROUTE_TO_PHYSICAL
/// controls stock forwards flat, and ordinary inline controls, still go.
#[test]
fn ga10x_route_never_forwards_a_pointer_control_flat() {
    for cmd in [
        0x2080_0122,
        0x0080_180f,
        0x2080_016e,
        0x2080_0610,
        0xb06f_010c,
    ] {
        assert!(!ga10x_route_forwards_flat(cmd, true), "{cmd:#x}");
    }
    let all = NVP64_CONTROLS_620
        .iter()
        .chain(NVP64_CONTROLS_580.iter())
        .chain(POINTER_CONTROLS.iter());
    for &cmd in all {
        assert!(!ga10x_route_forwards_flat(cmd, true), "{cmd:#x}");
        assert!(!ga10x_route_forwards_flat(cmd, false), "{cmd:#x}");
    }
    for cmd in STOCK_FLAT
        .into_iter()
        .chain([0x2080_0102, 0x2080_1303, 0x0080_1307, 0x2080_0170])
    {
        assert!(ga10x_route_forwards_flat(cmd, true), "{cmd:#x}");
        assert!(!ga10x_route_forwards_flat(cmd, false), "{cmd:#x} nested");
    }
}
