use crate::rmapi::abi::{self, Abi};
use crate::rmapi::server::control_info_in;

/// Every RM control stock 615.71.09 answered in the captures of 2026-12-02 (RTX 4090, installed 615.71.09
/// userspace: `nvidia-smi`, `nvidia-smi -L`, `nvidia-smi -q`, a basic CUDA program), with the `paramsSize` its
/// userspace sent ([O], NVOS54 `cmd` +8 and `paramsSize` +24). The 615 tables must give exactly these sizes.
#[rustfmt::skip]
const CAPTURED_615: [(u32, u32); 132] = [
    (0x0000_0101, 40), (0x0000_0136, 4), (0x0000_013a, 1352), (0x0000_01f0, 4), (0x0000_0201, 128),
    (0x0000_0202, 40), (0x0000_0205, 32), (0x0000_0214, 384), (0x0000_0215, 132), (0x0000_0216, 128),
    (0x0000_021b, 12), (0x0000_0279, 12), (0x0000_027b, 4), (0x0000_0288, 3076), (0x0000_0289, 4),
    (0x0000_0a04, 2244), (0x0000_0b02, 12), (0x0000_0d01, 12), (0x0000_0d04, 12), (0x0000_3d0e, 1032),
    (0x0000_3d0f, 4), (0x0073_0102, 12), (0x0073_0107, 12), (0x0073_0108, 16), (0x0073_010c, 20),
    (0x0080_0280, 4), (0x0080_0288, 4), (0x0080_0289, 8), (0x0080_028e, 1), (0x0080_0292, 804),
    (0x0080_0294, 4), (0x0080_1307, 3), (0x0080_1402, 3), (0x0080_170d, 24), (0x0080_1909, 1),
    (0x00de_0001, 8), (0x2080_0102, 580), (0x2080_0110, 68), (0x2080_0111, 64), (0x2080_0119, 4),
    (0x2080_012f, 1664), (0x2080_0131, 4), (0x2080_0133, 8), (0x2080_013f, 136), (0x2080_0145, 0),
    (0x2080_0146, 0), (0x2080_014a, 268), (0x2080_014b, 5), (0x2080_0156, 16), (0x2080_0157, 0),
    (0x2080_016d, 12), (0x2080_0170, 340), (0x2080_017b, 12), (0x2080_018d, 3812), (0x2080_018e, 14408),
    (0x2080_019f, 688), (0x2080_01a3, 320), (0x2080_01a4, 16), (0x2080_01b2, 4), (0x2080_0406, 264),
    (0x2080_0802, 16), (0x2080_1201, 32), (0x2080_1210, 32), (0x2080_1218, 16), (0x2080_121b, 10264),
    (0x2080_1227, 48), (0x2080_122a, 24), (0x2080_122b, 24), (0x2080_1303, 1028), (0x2080_1322, 2056),
    (0x2080_1357, 4), (0x2080_1361, 8208), (0x2080_1701, 16), (0x2080_1801, 16), (0x2080_1802, 16),
    (0x2080_1803, 200), (0x2080_1813, 76), (0x2080_1819, 32), (0x2080_1823, 420), (0x2080_1829, 12),
    (0x2080_182a, 112), (0x2080_182b, 28), (0x2080_1830, 4), (0x2080_183c, 28), (0x2080_200a, 8),
    (0x2080_220c, 0), (0x2080_2210, 0), (0x2080_2a02, 8), (0x2080_2a0a, 136), (0x2080_2a0c, 12),
    (0x2080_3002, 13864), (0x2080_3083, 39), (0x2080_3404, 2), (0x2080_3406, 1), (0x2080_3601, 72),
    (0x2080_3801, 1928), (0x2080_8159, 332), (0x2080_8162, 1), (0x2080_852a, 1784), (0x2080_852b, 3324),
    (0x2080_852c, 1440), (0x2080_852e, 1432), (0x2080_852f, 844), (0x2080_8536, 24532), (0x2080_853a, 15352),
    (0x2080_8542, 504), (0x2080_8546, 24), (0x2080_9009, 8), (0x2080_9019, 12336), (0x2080_9038, 4),
    (0x2080_9064, 520), (0x2080_a060, 28), (0x2080_a06e, 12), (0x2080_a080, 52), (0x2080_a0a4, 67396),
    (0x2080_a0a7, 17676), (0x2080_a0a8, 32908), (0x2080_a0f1, 9216), (0x2080_a612, 54352), (0x2080_a618, 20512),
    (0x2080_a63c, 28), (0x2081_0108, 992), (0x83de_0309, 4), (0x906f_0101, 16), (0x90e6_0102, 8),
    (0x90e7_0102, 20), (0x90e7_0113, 16), (0xa06c_0101, 3), (0xa06c_0103, 8), (0xa06c_0105, 8),
    (0xc36f_0108, 4), (0xcb33_0101, 6),
];

/// Commands answered outside the export tables (the deprecated-command converters).
const OUTSIDE_TABLES: [u32; 3] = [0x0000_0101, 0x2080_0802, 0x2080_1802];

#[test]
fn captured_615_commands_are_each_accounted_for() {
    // every captured command is a GSS-legacy one (forwarded before any table), a deprecated converter, a
    // BinaryApi pass-through, or in the open-flavor table with exactly the captured size
    let (mut gss, mut binapi, mut table) = (0, 0, 0);
    for (cmd, size) in CAPTURED_615 {
        if abi::gss_legacy(Abi::Gmc, cmd) {
            assert!(control_info_in(Abi::Gmc, cmd).is_none(), "{cmd:#010x}");
            assert_eq!(
                abi::gss_legacy_check(cmd, size, true, false),
                Ok(()),
                "{cmd:#010x}"
            );
            gss += 1;
            continue;
        }
        if OUTSIDE_TABLES.contains(&cmd) {
            continue;
        }
        if abi::binary_api(Abi::Gmc, cmd >> 16).is_some() {
            // BinaryApi forwards whatever it is sent
            assert!(control_info_in(Abi::Gmc, cmd).is_none(), "{cmd:#010x}");
            binapi += 1;
            continue;
        }
        let method =
            control_info_in(Abi::Gmc, cmd).unwrap_or_else(|| panic!("{cmd:#010x} missing"));
        assert_eq!(method.param_size, size, "{cmd:#010x}");
        table += 1;
    }
    assert_eq!((gss, binapi, table), (25, 1, 103));
}

#[test]
fn gss_legacy_rules() {
    // bit 15 only under the 615 interface; 580's proprietary RM has these commands in its tables
    assert!(abi::gss_legacy(Abi::Gmc, 0x2080_852b));
    assert!(!abi::gss_legacy(Abi::R580, 0x2080_852b));
    assert!(!abi::gss_legacy(Abi::Gmc, 0x2080_0102));
    // bits 15 and 14: administrators only
    assert_eq!(
        abi::gss_legacy_check(0x2080_c001, 4, true, false),
        Err(0x1b)
    );
    assert_eq!(abi::gss_legacy_check(0x2080_c001, 4, true, true), Ok(()));
    assert_eq!(abi::gss_legacy_check(0x2080_a001, 4, true, false), Ok(()));
    // size and pointer must agree; the copy limits
    assert_eq!(
        abi::gss_legacy_check(0x2080_a001, 4, false, false),
        Err(0x1f)
    );
    assert_eq!(
        abi::gss_legacy_check(0x2080_a001, 0, true, false),
        Err(0x1f)
    );
    assert_eq!(abi::gss_legacy_check(0x2080_a001, 0, false, false), Ok(()));
    assert_eq!(
        abi::gss_legacy_check(0x2080_a001, 2 << 20, true, false),
        Ok(())
    );
    assert_eq!(
        abi::gss_legacy_check(0x2080_a001, (2 << 20) + 1, true, false),
        Err(0x1f)
    );
    assert_eq!(
        abi::gss_legacy_check(0x2080_c001, (2 << 20) + 1, true, true),
        Ok(())
    );
    assert_eq!(
        abi::gss_legacy_check(0x2080_c001, (32 << 20) + 1, true, true),
        Err(0x1f)
    );
    // never a 580 body, whatever 580's table says (0x2080a0a4 has the same size in both)
    assert!(!abi::native_body_applies(Abi::Gmc, 0x2080_a0a4, 67_396));
    assert!(abi::native_body_applies(Abi::R580, 0x2080_a0a4, 67_396));
}

#[test]
fn resized_controls_differ_between_the_tables() {
    // (command, 580.178.04 size, 615.71.09 size): from the two closed objects' export tables.
    for (cmd, s580, s615) in [
        (0x0073_010c, 16, 20),
        (0x0073_1369, 60, 64),
        (0x2080_0102, 564, 580),
        (0x2080_0110, 132, 68),
        (0x2080_012f, 1464, 1664),
        (0x2080_121b, 9240, 10_264),
    ] {
        assert_eq!(
            control_info_in(Abi::R580, cmd).unwrap().param_size,
            s580,
            "{cmd:#010x}"
        );
        assert_eq!(
            control_info_in(Abi::Gmc, cmd).unwrap().param_size,
            s615,
            "{cmd:#010x}"
        );
    }
    // Display ABI size helpers agree with both 580 and every compiled-in GMCAPI profile.
    assert_eq!(abi::dp_get_caps_param_size(Abi::R580), 60);
    assert_eq!(abi::dp_get_caps_param_size(Abi::Gmc), 64);
    assert_eq!(abi::system_get_active_param_size(Abi::R580), 16);
    assert_eq!(abi::system_get_active_param_size(Abi::Gmc), 20);
    struct ResetProfile;
    impl Drop for ResetProfile {
        fn drop(&mut self) {
            crate::profile::set_thread_override(None);
        }
    }
    let _reset = ResetProfile;
    for profile in crate::profile::PROFILES {
        crate::profile::set_thread_override(Some(Some(profile)));
        assert_eq!(
            control_info_in(Abi::Gmc, 0x0073_1369).unwrap().param_size,
            abi::dp_get_caps_param_size(Abi::Gmc),
            "profile {}",
            profile.version
        );
        assert_eq!(
            control_info_in(Abi::Gmc, 0x0073_010c).unwrap().param_size,
            abi::system_get_active_param_size(Abi::Gmc),
            "profile {}",
            profile.version
        );
    }
    drop(_reset);
    // 0x3d0f is a real method in 615 (OS-Unix), synthetic in the 580 interface
    assert_eq!(
        control_info_in(Abi::Gmc, 0x0000_3d0f).unwrap().param_size,
        4
    );
    assert!(control_info_in(Abi::Gmc, 0x0000_3d0e).is_some());
}

#[test]
fn tables_are_sorted_for_the_binary_searches() {
    for abi in [Abi::R580, Abi::Gmc] {
        let t = abi::tables(abi);
        assert!(t
            .methods
            .windows(2)
            .all(|w| (w[0].class, w[0].id) < (w[1].class, w[1].id)));
        assert!(t.ancestors.windows(2).all(|w| w[0].0 < w[1].0));
    }
}

#[test]
fn resource_lists() {
    // 615 dropped the pre-Turing engine classes and grew the channel allocation parameters by hHandleVASpace
    assert!(abi::resource_in(Abi::R580, 0xc3c0).is_some());
    assert!(abi::resource_in(Abi::Gmc, 0xc3c0).is_none());
    assert_eq!(
        abi::resource_in(Abi::R580, 0xc56f).unwrap().parameter_size,
        368
    );
    assert_eq!(
        abi::resource_in(Abi::Gmc, 0xc56f).unwrap().parameter_size,
        376
    );
    assert_eq!(
        abi::resource_in(Abi::Gmc, 0xa06c).unwrap().parameter_size,
        28
    );
    // the open-kernel flavor's resource list
    assert_eq!(abi::tables(Abi::Gmc).resources.len(), 223);
}

#[test]
fn identity_615() {
    let id = abi::identity(Abi::Gmc);
    assert_eq!(id.driver_version, b"615.71.09");
    for (text, z) in [
        (id.driver_version, id.driver_version_z),
        (id.version, id.version_z),
        (id.title, id.title_z),
    ] {
        assert_eq!(&z[..z.len() - 1], text);
        assert_eq!(z[z.len() - 1], 0);
    }
    // the open-kernel flavor (the stock driver of the captures): changelistNumber 0, official 0x025164fa
    assert_eq!((id.changelist, id.official_changelist), (0, 0x0251_64fa));
    // the 580 identity is the one the 580 oracles check
    assert_eq!(
        abi::identity(Abi::R580).changelist,
        crate::rmapi::client::CHANGELIST
    );
}

#[test]
fn default_is_580() {
    // nothing in the tests switches the interface: the global stays at its default
    assert_eq!(abi::current(), Abi::R580);
}

#[test]
fn native_bodies_only_on_unchanged_blocks() {
    // unchanged: the 580 body runs
    assert!(abi::native_body_applies(Abi::Gmc, 0x0000_0201, 128));
    assert!(abi::native_body_applies(Abi::Gmc, 0x2080_1303, 1028));
    // the deprecated v1 converters keep their 16-byte block
    assert!(abi::native_body_applies(Abi::Gmc, 0x2080_1802, 16));
    // shrunk (132 -> 68) or grown (564 -> 580): never handed to a 580 body
    assert!(!abi::native_body_applies(Abi::Gmc, 0x2080_0110, 68));
    assert!(!abi::native_body_applies(Abi::Gmc, 0x2080_0102, 580));
    // new in 615
    assert!(!abi::native_body_applies(Abi::Gmc, 0x2080_01fa, 1));
    // BUS_GET_PCI_INFO_V2: not in the 580.178.04 table, but nvdriver's synthetic 28-byte body is the 615 layout
    // and, as the v1 form (both flags 0x10518, no ROUTE_TO_PHYSICAL), the kernel side's own control
    assert!(abi::native_body_applies(Abi::Gmc, 0x2080_183c, 28));
    // GET_GPU_FABRIC_PROBE_INFO (0x2080_01a3, flags 0x118, CPU-RM local): grew 56 -> 320 bytes in 615/620/621,
    // with `NvU8 state` at offset 0 (`0 = UNSUPPORTED`), so nvdriver's zero-and-OK body matches both layouts
    assert!(abi::native_body_applies(Abi::Gmc, 0x2080_01a3, 320));
    assert!(!abi::native_body_applies(Abi::Gmc, 0x2080_01a3, 56));
    // the 580 interface is not affected
    assert!(abi::native_body_applies(Abi::R580, 0x2080_0110, 132));
}

#[test]
fn open_flavor_methods_win_and_ancestor_tables_are_included() {
    // 0x2080270d: 12 bytes in the open-kernel flavor (the stock driver), 20 in the proprietary one
    assert_eq!(
        control_info_in(Abi::Gmc, 0x2080_270d).unwrap().param_size,
        12
    );
    // Memory's own exported methods (an ancestor-only class): NV0041 controls on memory objects
    assert_eq!(
        control_info_in(Abi::Gmc, 0x0041_0110).unwrap().param_size,
        16
    );
    assert!(control_info_in(Abi::Gmc, 0x0041_0118).is_some());
    // GSS-legacy commands are in no 615 table (the proprietary 580 table has them)
    assert!(control_info_in(Abi::Gmc, 0x2080_852b).is_none());
    assert!(control_info_in(Abi::R580, 0x2080_852b).is_some());
}

#[test]
fn binary_api_objects_pass_everything_through() {
    assert_eq!(abi::binary_api(Abi::Gmc, 0x2081), Some(false));
    assert_eq!(abi::binary_api(Abi::Gmc, 0x2082), Some(true));
    assert_eq!(abi::binary_api(Abi::Gmc, 0x2080), None);
    assert_eq!(abi::binary_api(Abi::R580, 0x2081), None);
}

#[test]
fn allocation_parameter_sizes() {
    // the two classes of a CUDA context whose blocks grew in 615
    assert_eq!(abi::parameter_size_in(Abi::R580, 0xc56f, true), Ok(368));
    assert_eq!(abi::parameter_size_in(Abi::Gmc, 0xc56f, true), Ok(376));
    assert_eq!(abi::parameter_size_in(Abi::R580, 0xa06c, true), Ok(20));
    assert_eq!(abi::parameter_size_in(Abi::Gmc, 0xa06c, true), Ok(28));
    // unchanged ones, and the optional-pointer rule
    for class in [
        0x80, 0x2080, 0x90f1, 0x40, 0x3e, 0x9067, 0xc9c0, 0xc7b5, 0x79, 0xde,
    ] {
        assert_eq!(
            abi::parameter_size_in(Abi::R580, class, true),
            abi::parameter_size_in(Abi::Gmc, class, true),
            "{class:#x}"
        );
        assert_eq!(
            abi::parameter_size_in(Abi::R580, class, false),
            abi::parameter_size_in(Abi::Gmc, class, false),
            "{class:#x}"
        );
    }
    // a class 615 dropped
    assert!(abi::parameter_size_in(Abi::R580, 0xc3c0, true).is_ok());
    assert!(abi::parameter_size_in(Abi::Gmc, 0xc3c0, true).is_err());
}

#[test]
fn gr_get_info_takes_63_entries_under_615() {
    assert_eq!(abi::gr_info_max_size_in(Abi::R580), 0x3a);
    assert_eq!(abi::gr_info_max_size_in(Abi::Gmc), 0x3f);
    // trial 615-5: libcuda 615 asks GR_GET_INFO for NV2080_CTRL_GR_INFO_MAX_SIZE = 0x3f entries; the nested list
    // has to be planned for all of them. Under the 580 interface 0x3f is planned too (R620 userspace, whose
    // extra indices gsp_route answers); the native 580 handler keeps 0x3a (`abi::gr_info_max_size`).
    type Node = crate::rmapi::node::ControlNode<4, 4>;
    let mut top = [0u8; 0x20];
    top[8..12].copy_from_slice(&0x2080_1201u32.to_le_bytes());
    let mut params = [0u8; 32];
    params[8..16].copy_from_slice(&0x7fff_0000_1000u64.to_le_bytes());
    for (abi, count, planned) in [
        (Abi::R580, 0x3a, true),
        (Abi::R580, 0x3f, true),
        (Abi::R580, 0x40, false),
        (Abi::Gmc, 0x3f, true),
        (Abi::Gmc, 0x40, false),
    ] {
        params[0..4].copy_from_slice(&(count as u32).to_le_bytes());
        abi::set_thread_override(Some(abi));
        let plan = Node::nested_plan(&top, &params);
        abi::set_thread_override(None);
        assert_eq!(plan.is_some(), planned, "{abi:?} {count:#x}");
        if let Some(plan) = plan {
            assert_eq!(plan.len, 8 * count);
        }
    }
}

/// The GA10x kernel side sizes the inline V2 controls it builds for GSP-RM from the active table
/// (`gsp_route::gsp_param_size`, `gr_info_v2_layout`): those entries are the booted GSP-RM's layouts.
#[test]
fn gsp_side_info_v2_layouts_follow_the_table() {
    use crate::gpu::gsp_gmc::rm_layout;
    let size = |abi, cmd| control_info_in(abi, cmd).map_or(0, |m| m.param_size as usize);
    // GR_GET_INFO_V2 on Subdevice and Device: (entries, grRouteInfo, bytes) as gr_info_v2_layout derives them
    for cmd in [0x2080_1228, 0x0080_1110] {
        let layout = |abi| {
            let b = size(abi, cmd);
            ((b - 20) / 8, b - 16, b)
        };
        assert_eq!(layout(Abi::R580), (58, 472, 488), "{cmd:#x}");
        assert_eq!(
            layout(Abi::Gmc),
            (
                rm_layout::gr_info_max_size(),
                rm_layout::gr_get_info_v2_route(),
                rm_layout::gr_get_info_v2_bytes()
            ),
            "{cmd:#x}"
        );
    }
    // GPU_GET_INFO_V2: NV2080_CTRL_GPU_INFO_MAX_LIST_SIZE 0x46 (580) and 0x48 (615) entries
    assert_eq!((size(Abi::R580, 0x2080_0102) - 4) / 8, 0x46);
    assert_eq!((size(Abi::Gmc, 0x2080_0102) - 4) / 8, 0x48);
    // BUS_GET_INFO_V2 and GET_CLASSLIST_V2 kept their layouts
    for abi in [Abi::R580, Abi::Gmc] {
        assert_eq!(size(abi, 0x2080_1823), 420);
        assert_eq!(size(abi, 0x0080_0292), 804);
    }
}

#[test]
fn gpu_id_info_of_a_lone_gsp_gpu() {
    // stock 615 on the RTX 4090: gpuFlags 9 (IN_USE | BOOT_MASTER) and sliStatus 0x41 once a client holds a device
    use crate::rmapi::client::{self, SystemView};
    use crate::rmapi::gpu::GpuFacts;
    use crate::rmapi::system::{Gpu, GpuTable};
    use nv_rs_abi::{CardInfo, PciInfo};
    let mut table = GpuTable::new();
    let mut facts = GpuFacts::new(0x1920_00a1, 0x2684_10de, 0, 0xa1);
    facts.primary_device = true;
    let card = CardInfo {
        valid: 0,
        pci_info: PciInfo {
            domain: 0,
            bus: 0xd,
            slot: 0,
            function: 0,
            vendor_id: 0x10de,
            device_id: 0x2684,
        },
        gpu_id: 0xd00,
        interrupt_line: 0,
        reg_address: 0,
        reg_size: 0,
        fb_address: 0,
        fb_size: 0,
        minor_number: 0,
        dev_name: [0; 10],
    };
    table
        .add(Gpu {
            card,
            extra: 0,
            excluded: false,
            attached: None,
            facts: Some(facts),
            opens: 0,
        })
        .unwrap();
    table.open(0).unwrap();
    let attached = table.attached(0).unwrap();
    assert_eq!(attached.sli_status, 0x41);
    assert_eq!(attached.flags.word(), 0x8);
    table.set_in_use(0xd00, true);
    let mut block = [0u8; 32];
    block[0..4].copy_from_slice(&0xd00u32.to_le_bytes());
    assert_eq!(
        client::id_info_v2(&table, &mut block),
        crate::rmapi::status::OK
    );
    assert_eq!(u32::from_le_bytes(block[4..8].try_into().unwrap()), 9);
    assert_eq!(u32::from_le_bytes(block[16..20].try_into().unwrap()), 0x41);
}

#[test]
fn gpu_id_info_mobile_flag_of_a_gsp_gpu() {
    // [O] stock 580.178.04 on the AD106M laptop (R13): gpuFlags 0x5 (IN_USE | MOBILE) in 0x202 and 0x205.
    // MOBILE is `bIsMobile` of the GSP-RM static config (`PDB_PROP_GPU_IS_MOBILE`, GPU+0x94c).
    use crate::rmapi::client;
    use crate::rmapi::gpu::GpuFacts;
    use crate::rmapi::system::{Gpu, GpuTable};
    use nv_rs_abi::{CardInfo, PciInfo};
    let card = CardInfo {
        valid: 0,
        pci_info: PciInfo {
            domain: 0,
            bus: 1,
            slot: 0,
            function: 0,
            vendor_id: 0x10de,
            device_id: 0x28a0,
        },
        gpu_id: 0x100,
        interrupt_line: 0,
        reg_address: 0,
        reg_size: 0,
        fb_address: 0,
        fb_size: 0,
        minor_number: 0,
        dev_name: [0; 10],
    };
    let ask = |table: &GpuTable| {
        let mut v2 = [0u8; 32];
        v2[0..4].copy_from_slice(&0x100u32.to_le_bytes());
        assert_eq!(client::id_info_v2(table, &mut v2), crate::rmapi::status::OK);
        let mut v1 = [0u8; 40];
        v1[0..4].copy_from_slice(&0x100u32.to_le_bytes());
        assert_eq!(client::id_info(table, &mut v1), crate::rmapi::status::OK);
        let flags = |b: &[u8]| u32::from_le_bytes(b[4..8].try_into().unwrap());
        assert_eq!(flags(&v2), flags(&v1));
        flags(&v2)
    };
    let build = |mobile: bool| {
        let mut table = GpuTable::new();
        let mut facts = GpuFacts::new(0x1920_00a1, 0x28a0_10de, 0, 0xa1);
        facts.mobile = mobile;
        table
            .add(Gpu {
                card,
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(facts),
                opens: 0,
            })
            .unwrap();
        table.open(0).unwrap();
        table
    };
    let mut table = build(true);
    assert_eq!(ask(&table), 0x4);
    table.set_in_use(0x100, true);
    assert_eq!(ask(&table), 0x5);
    // a desktop GPU keeps its flags
    let mut desktop = build(false);
    desktop.set_in_use(0x100, true);
    assert_eq!(ask(&desktop), 0x1);
    // the static config arriving after the GPU was attached
    desktop.set_mobile(0x100, true);
    assert_eq!(ask(&desktop), 0x5);
}

#[test]
fn profile_620_and_621_control_diffs_and_guards() {
    use crate::profile::{self, v620_85_02, v621_73_03};
    use crate::rmapi::cache::ControlCache;

    for prof in [&v620_85_02::PROFILE, &v621_73_03::PROFILE] {
        assert_eq!(prof.open_items, 0, "{}", prof.version);
        assert!(prof.major() >= 620, "{}", prof.version);
        profile::set_thread_override(Some(Some(prof)));

        // GPU_GET_INFO_V2 grew 580 -> 588 (72 -> 73 entries, adding GPU_CXL_DEVICE 0x48).
        assert_eq!(abi::gpu_info_max_list_size(), 73);
        let gpu_info = control_info_in(Abi::Gmc, 0x2080_0102).unwrap();
        assert_eq!(
            (gpu_info.flags, gpu_info.access_right, gpu_info.param_size),
            (0x30118, 0, 588)
        );
        assert!(!abi::native_body_applies(Abi::Gmc, 0x2080_0102, 588));

        // Interleave level controls dropped RS_ACCESS_NICE (acc=2) and 0x20 in 620+.
        for cmd in [0xa06c_0107, 0xa06f_0109] {
            let m = control_info_in(Abi::Gmc, cmd).unwrap();
            assert_eq!(
                (m.flags, m.access_right, m.param_size),
                (0x10008, 0, 4),
                "{cmd:#x}"
            );
        }

        // Resized GSP-forwarded controls never fall back to smaller 580 native bodies.
        for (cmd, flags, size) in [
            (0x2080_012f, 0x50158, 1824),
            (0x2080_1112, 0x5c040, 3468),
            (0x2080_3001, 0x10118, 64),
            (0x2080_3002, 0x10108, 27704),
            (0x2080_3083, 0x100_0048, 40),
        ] {
            let m = control_info_in(Abi::Gmc, cmd).unwrap();
            assert_eq!(
                (m.flags, m.access_right, m.param_size),
                (flags, 0, size),
                "{cmd:#x}"
            );
            assert!(!abi::native_body_applies(Abi::Gmc, cmd, size), "{cmd:#x}");
        }
        assert_eq!(prof.layout.rm.device_info_table_bytes, 3468);
        assert_eq!(prof.layout.rm.device_info_entry_bytes, 108);

        // NVLINK category-flag-only diffs (0x1000000): sizes and access rights unchanged.
        for (cmd, flags, size) in [
            (0x2080_300c, 0x100_0040, 8),
            (0x2080_300e, 0x100_0048, 8),
            (0x2080_3023, 0x100_0040, 8),
            (0x2080_303a, 0x100_0040, 0),
        ] {
            let m = control_info_in(Abi::Gmc, cmd).unwrap();
            assert_eq!(
                (m.flags, m.access_right, m.param_size),
                (flags, 0, size),
                "{cmd:#x}"
            );
        }

        // FB_GET_INFO_V2 gained CACHEABLE_BY_INPUT (0x20000), size unchanged at 1028 B:
        // ControlCache must NOT store or serve whole-block hits for 0x2080_1303 (so dynamic
        // HEAP_FREE queries never go stale).
        let fb_info = control_info_in(Abi::Gmc, 0x2080_1303).unwrap();
        assert_eq!(
            (fb_info.flags, fb_info.access_right, fb_info.param_size),
            (0x30118, 0, 1028)
        );
        assert!(abi::native_body_applies(Abi::Gmc, 0x2080_1303, 1028));
        let mut cache = ControlCache::new();
        let mut fb_block = [0u8; 1028];
        fb_block[0..4].copy_from_slice(&1u32.to_le_bytes());
        fb_block[4..8].copy_from_slice(&0x16u32.to_le_bytes());
        fb_block[8..12].copy_from_slice(&0x1234u32.to_le_bytes());
        assert!(cache.set(0, fb_info, &fb_block));
        assert!(cache.is_empty());
        assert!(!cache.may_hit(0, fb_info, false));
        assert!(!cache.get(0, fb_info, false, &mut fb_block));
    }
    profile::set_thread_override(None);

    // GPU_GET_INFO_V2 index 0x48 (GPU_CXL_DEVICE): rejected on 564 B (580) and 580 B (615)
    // layouts, accepted (0) on 588 B (620+) layouts including R620-on-R580.
    for (len, want) in [
        (564usize, crate::rmapi::status::INVALID_ARGUMENT),
        (580, crate::rmapi::status::INVALID_ARGUMENT),
        (588, crate::rmapi::status::OK),
    ] {
        let mut storage = [0u8; 588];
        let buf = &mut storage[..len];
        buf[0..4].copy_from_slice(&1u32.to_le_bytes());
        buf[4..8].copy_from_slice(&0x48u32.to_le_bytes());
        buf[8..12].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        assert_eq!(crate::rmapi::gpu::gpu_info_v2(buf), want, "len={len}");
        if want == crate::rmapi::status::OK {
            assert_eq!(u32::from_le_bytes(buf[8..12].try_into().unwrap()), 0);
        }
    }
}

#[test]
fn gss_legacy_privileged_gates_all_five_unflagged_controls() {
    for cmd in [
        0x2080_c601u32,
        0x2080_c602,
        0x2080_c603,
        0x2080_e0d0,
        0x2080_e805,
    ] {
        assert!(
            abi::gss_legacy_privileged(cmd),
            "cmd {cmd:#x} must be gated as RM_GSS_LEGACY_MASK_PRIVILEGED"
        );
        assert_eq!(
            abi::gss_legacy_check(cmd, 8, true, false),
            Err(crate::rmapi::status::INSUFFICIENT_PERMISSIONS.0)
        );
        assert_eq!(abi::gss_legacy_check(cmd, 8, true, true), Ok(()));
    }
    assert!(!abi::gss_legacy_privileged(0x2080_8001));
    assert!(!abi::gss_legacy_privileged(0x2080_4001));
    assert!(!abi::gss_legacy_privileged(0x2080_0101));

    let route = include_str!("../../kernel/gsp_route.rs");
    assert!(route.contains("nv_rs_core::rmapi::abi::gss_legacy_privileged(cmd) && !admin"));
}
