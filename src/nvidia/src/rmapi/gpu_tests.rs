//! Replays the record of the original's escape path on a GPU object built by its own probe
//! and attach routines (`tools/check_rmapi_binary.py`, `target/rmapi/original-rmapi-gpu.txt`)
//! against the node. Every status, reply byte, parameter byte, destruction order, peeked
//! word, class descriptor and class database record of the record must be reproduced;
//! nothing is masked. Not compared: the diagnostics column (assertion and log numbers of
//! the original). Since slice 3 the original's control cache runs in its normal mode and
//! the node's cache (`rmapi::cache`) has to give the same replies, hits included; the
//! record's `flush` and `cache` steps are the original's own invalidation and mode word.
//!
//! The original's own internal client holds handle 0xc1d00000 in the record; here that
//! handle is consumed and released before each case, so the generator is at the same index.
use super::client::UserWrites;
use super::escape::{self, Route, Target};
use super::gpu::*;
use super::node::{register_fd, Call, ControlNode, FileRole, Step};
use super::providers::class_db::{self, DisplayFuse};
use super::providers::kernel_ce::{self, CeMapping};
use super::providers::kernel_rc::Watchdog;
use super::server::Caller;
use super::status;
use super::system::Gpu;
use nv_rs_abi::{CardInfo, PciInfo};
extern crate std;
use std::{boxed::Box, string::String, vec::Vec};

type Node = ControlNode<8, 64>;

fn hex(text: &str) -> Vec<u8> {
    if text == "-" {
        return Vec::new();
    }
    (0..text.len() / 2)
        .map(|index| u8::from_str_radix(&text[2 * index..2 * index + 2], 16).unwrap())
        .collect()
}
fn number(text: &str) -> u64 {
    u64::from_str_radix(text, 16).unwrap()
}
fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn caller(file: u64, admin: bool, gpu_access: u32) -> Caller {
    Caller {
        owner: 0x1000 + file,
        pid: 0,
        admin,
        gpu_access,
        pinned: false,
    }
}

/// One escape through the node, as the OS adapter drives it.
fn escape_call(
    node: &mut Node,
    call: &Call,
    request: &[u8],
    params: &mut Vec<u8>,
) -> (i32, Vec<u8>) {
    let mut top = request.to_vec();
    let mut writes = UserWrites::default();
    let result = match node.prepare(call, &mut top) {
        Step::Finish(result) => result,
        Step::Copy { len, .. } => {
            // The oracle's user buffer is followed by zeroed slack.
            params.resize(params.len().max(len), 0);
            node.execute(call, &mut top, &mut params[..len], &mut writes)
        }
    };
    (result, top)
}

fn v100(minor: u32) -> Gpu {
    Gpu {
        card: CardInfo {
            valid: 0,
            pci_info: PciInfo {
                domain: 0,
                bus: 0xb3,
                slot: 0,
                function: 0,
                vendor_id: 0x10de,
                device_id: 0x1db5,
            },
            gpu_id: 0xb300,
            interrupt_line: 0xd3,
            reg_address: 0xa900_0000,
            reg_size: 0x100_0000,
            fb_address: 0x3870_0000_0000,
            fb_size: 0x4_0000_0000,
            minor_number: minor,
            dev_name: [0; 10],
        },
        extra: 0,
        excluded: false,
        attached: None,
        facts: Some(GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0x1249_10de, 0xa1)),
        opens: 0,
    }
}

fn root(node: &mut Node, who: &Caller) -> u32 {
    let call = Call {
        caller: *who,
        escape: escape::RM_ALLOC,
        control_node: true,
    };
    let (result, top) = escape_call(node, &call, &[0u8; 0x30], &mut Vec::new());
    assert_eq!((result, word(&top, 40)), (0, 0));
    word(&top, 8)
}

fn alloc(node: &mut Node, who: &Caller, parent: u32, class: u32, params: &[u8]) -> (u32, u32) {
    alloc_for_client(node, who, 0xc1d0_0000, parent, class, params)
}

fn alloc_for_client(
    node: &mut Node,
    who: &Caller,
    client: u32,
    parent: u32,
    class: u32,
    params: &[u8],
) -> (u32, u32) {
    let mut request = [0u8; 0x30];
    request[0..4].copy_from_slice(&client.to_le_bytes());
    request[4..8].copy_from_slice(&parent.to_le_bytes());
    request[12..16].copy_from_slice(&class.to_le_bytes());
    request[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    let call = Call {
        caller: *who,
        escape: escape::RM_ALLOC,
        control_node: true,
    };
    let (result, top) = escape_call(node, &call, &request, &mut params.to_vec());
    assert_eq!(result, 0);
    (word(&top, 40), word(&top, 8))
}

fn device_block(client: u32) -> [u8; 56] {
    let mut block = [0u8; 56];
    block[4..8].copy_from_slice(&client.to_le_bytes());
    block[48] = 2;
    block
}

fn capability_control(
    node: &mut Node,
    engine: &mut impl super::channel::Engine,
    call: &Call,
    handles: [u32; 2],
    cmd: u32,
    params: &mut [u8],
    nested: &mut [u8],
) -> u32 {
    let mut top = [0; 32];
    top[0..4].copy_from_slice(&handles[0].to_le_bytes());
    top[4..8].copy_from_slice(&handles[1].to_le_bytes());
    top[8..12].copy_from_slice(&cmd.to_le_bytes());
    top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    top[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
    assert_eq!(
        node.execute_full(
            &mut super::memory::NoOs,
            engine,
            call,
            &mut top,
            params,
            nested,
            &mut UserWrites::default(),
        ),
        0
    );
    word(&top, 28)
}

#[test]
fn legacy_device_capability_tables_match_the_inline_controls() {
    use super::{channel::NoEngine, ctrl_ext3};

    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, false, 1);
    let owner = root(&mut node, &who);
    let (rc, device) = alloc(&mut node, &who, owner, CLASS_DEVICE, &device_block(owner));
    assert_eq!(rc, 0);
    let call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    let mut control = |cmd, params: &mut [u8], nested: &mut [u8]| {
        capability_control(
            &mut node,
            &mut NoEngine,
            &call,
            [owner, device],
            cmd,
            params,
            nested,
        )
    };
    for (legacy, v2, expected) in [
        (
            ctrl_ext3::CMD_DEV_FB_1301,
            CMD_FB_CAPS_V2,
            &[0x0b, 0x01, 0x12][..],
        ),
        (
            ctrl_ext3::CMD_DEV_FIFO_1701,
            super::ctrl_ext5::CMD_DEV_FIFO17_1713,
            &[0x06, 0x20],
        ),
    ] {
        let mut inline = std::vec![0; expected.len()];
        assert_eq!(control(v2, &mut inline, &mut []), 0);
        assert_eq!(inline, expected);
        let mut params = [0; 16];
        params[..4].copy_from_slice(&(expected.len() as u32).to_le_bytes());
        params[8..].copy_from_slice(&0x2000u64.to_le_bytes());
        let mut table = std::vec![0xa5; expected.len()];
        assert_eq!(control(legacy, &mut params, &mut table), 0);
        assert_eq!(table, inline);
    }
}

#[test]
fn vulkan_framebuffer_list_reports_the_per_gpu_cache_only_mode() {
    let mut gpu = Gp100Subdevice::with_chip(0x1400_00a1, 0x1db5_10de);
    gpu.facts().bars = Some(PciBars {
        bar0: 0,
        bar0_size: 16 << 20,
        bar1: 0,
        bar1_size: 16 << 30,
        bar2: 0,
        bar2_size: 0,
    });
    gpu.facts().vram_total_bytes = 16 << 30;
    let call = Call {
        caller: gpu.who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    // Both 620.85.02 Vulkan ICDs request this list through the legacy control.
    let indices = [0x0bu32, 0x3a, 0x18, 0x36, 0x24, 0x1b, 0x07];
    for (flag, expected) in [(None, 0), (Some(0x80), 1), (Some(0), 0)] {
        if let Some(value) = flag {
            poke(&mut gpu.node, "gpu", 0x52fc, value);
        }
        let mut inline = [0u8; 1028];
        inline[..4].copy_from_slice(&(indices.len() as u32).to_le_bytes());
        for (entry, index) in inline[4..].as_chunks_mut::<8>().0.iter_mut().zip(indices) {
            entry[..4].copy_from_slice(&index.to_le_bytes());
            entry[4..].fill(0xa5);
        }
        let mut nested = inline[4..4 + indices.len() * 8].to_vec();
        let mut top = [0; 16];
        top[..4].copy_from_slice(&inline[..4]);
        top[8..].copy_from_slice(&0x2000u64.to_le_bytes());
        for (cmd, params, extra) in [
            (CMD_FB_INFO_V1, &mut top[..], &mut nested[..]),
            (CMD_FB_INFO_V2, &mut inline[..], &mut [][..]),
        ] {
            assert_eq!(
                capability_control(
                    &mut gpu.node,
                    &mut super::channel::NoEngine,
                    &call,
                    [gpu.client, gpu.subdevice],
                    cmd,
                    params,
                    extra,
                ),
                status::OK.0,
                "control {cmd:#x}"
            );
        }
        assert_eq!(nested, inline[4..4 + nested.len()]);
        let values = [4096, 0, 0, 0, expected, 6 << 20, 16 << 20];
        for (i, index) in indices.iter().enumerate() {
            assert_eq!(word(&nested, i * 8), *index);
            assert_eq!(word(&nested, i * 8 + 4), values[i], "index {index:#x}");
        }
    }
}

#[test]
fn vulkan_bus_capability_list_uses_the_gpu_va_width_in_both_layouts() {
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, false, 1);
    let owner = root(&mut node, &who);
    let (rc, device) = alloc(&mut node, &who, owner, CLASS_DEVICE, &device_block(owner));
    assert_eq!(rc, 0);
    let (rc, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(rc, 0);
    let call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    let indices: [u32; 6] = [2, 0xb, 0xd, 0x32, 0xc, 0];
    for (boot0, low, high) in [
        (0x1200_00a1, 0x10_0000, 0),
        (0x1400_00a1, 0x2000_0000, 0),
        (0x1720_00a1, 0x2000_0000, 0),
        (0x1800_00a1, 0, 0x20),
    ] {
        node.gpus.facts_mut(0xb300).unwrap().boot0 = boot0;
        let mut inline = [0; 420];
        inline[..4].copy_from_slice(&6u32.to_le_bytes());
        for (i, index) in indices.iter().enumerate() {
            inline[4 + 8 * i..8 + 8 * i].copy_from_slice(&index.to_le_bytes());
        }
        let mut entries = inline[4..52].to_vec();
        let control = |node: &mut Node, cmd, params: &mut [u8], nested: &mut [u8]| {
            capability_control(
                node,
                &mut super::channel::NoEngine,
                &call,
                [owner, subdevice],
                cmd,
                params,
                nested,
            )
        };
        assert_eq!(control(&mut node, CMD_BUS_INFO_V2, &mut inline, &mut []), 0);
        let mut top = [0; 16];
        top[..4].copy_from_slice(&6u32.to_le_bytes());
        top[8..].copy_from_slice(&0x2000u64.to_le_bytes());
        assert_eq!(control(&mut node, CMD_BUS_INFO, &mut top, &mut entries), 0);
        assert_eq!(entries, inline[4..52]);
        for (i, value) in [0, 5, low, high, 5, 3].into_iter().enumerate() {
            assert_eq!(word(&inline, 8 + 8 * i), value);
        }
    }
}

#[test]
fn gv100_legacy_gr_info_returns_the_requested_entries_after_engine_load() {
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, false, 1);
    let owner = root(&mut node, &who);
    let (rc, device) = alloc(&mut node, &who, owner, CLASS_DEVICE, &device_block(owner));
    assert_eq!(rc, 0);
    let (rc, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(rc, 0);
    let call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    node.gpus.facts_mut(0xb300).unwrap().gr_fs = Some(GrFloorsweeping {
        gpc_mask: 0b11,
        tpc_masks: [0b111, 0b11, 0, 0, 0, 0, 0, 0],
    });

    for loaded in [false, true] {
        node.gpus
            .facts_mut(0xb300)
            .unwrap()
            .gv100_gr_static_info_loaded = loaded;
        for (object, cmd, size) in [
            (device, super::ctrl_ext7::CMD_DEV_1104, 16),
            (subdevice, CMD_GR_INFO, 32),
        ] {
            let mut params = [0; 32];
            params[..4].copy_from_slice(&2u32.to_le_bytes());
            params[8..16].copy_from_slice(&0x2000u64.to_le_bytes());
            for second_index in [0x08u32, 0x40] {
                let mut entries = [0xa5; 16];
                entries[..4].fill(0); // MAXCLIPS is the only index the 620 Vulkan ICD requests.
                entries[8..12].copy_from_slice(&second_index.to_le_bytes());
                let before = entries;
                let rc = capability_control(
                    &mut node,
                    &mut super::channel::NoEngine,
                    &call,
                    [owner, object],
                    cmd,
                    &mut params[..size],
                    &mut entries,
                );
                if !loaded {
                    assert_eq!(rc, status::INVALID_STATE.0);
                    assert_eq!(entries, before);
                } else if second_index == 0x40 {
                    assert_eq!(rc, status::INVALID_ARGUMENT.0);
                    assert_eq!(entries, before);
                } else {
                    assert_eq!(rc, status::OK.0);
                    assert_eq!((word(&entries, 4), word(&entries, 12)), (8, 10));
                }
            }
        }
    }
}

#[test]
fn gv100_graphics_caps_use_the_loaded_engine_for_all_three_layouts() {
    // Stock 580.178.04: reports/native-hello-original-580/rea-ioctl-nested-single-gpu.json.
    let captured = hex("b02e000000000001000000100108001010008000048000");
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, false, 1);
    let owner = root(&mut node, &who);
    let (rc, device) = alloc(&mut node, &who, owner, CLASS_DEVICE, &device_block(owner));
    assert_eq!(rc, 0);
    let (rc, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(rc, 0);
    let call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    let mut engine = super::channel::NoEngine;

    for loaded in [false, true, false] {
        node.gpus
            .facts_mut(0xb300)
            .unwrap()
            .gv100_gr_static_info_loaded = loaded;
        let mut query = |object, cmd, params: &mut [u8], nested: &mut [u8]| {
            capability_control(
                &mut node,
                &mut engine,
                &call,
                [owner, object],
                cmd,
                params,
                nested,
            )
        };
        let mut legacy = [0; 16];
        legacy[..4].copy_from_slice(&23u32.to_le_bytes());
        legacy[8..].copy_from_slice(&0x2000u64.to_le_bytes());
        let mut table = [0xa5; 23];
        let expected = if loaded {
            status::OK
        } else {
            status::INVALID_STATE
        };
        assert_eq!(
            query(device, 0x80_1102, &mut legacy, &mut table),
            expected.0
        );
        assert_eq!(&table[..], if loaded { &captured[..] } else { &[0xa5; 23] });
        legacy[0] = 22;
        assert_eq!(
            query(device, 0x80_1102, &mut legacy, &mut table),
            status::INVALID_ARGUMENT.0
        );
        for (object, cmd) in [(device, 0x80_1109), (subdevice, CMD_GR_CAPS_V2)] {
            let mut inline = [0xa5; 48];
            inline[0x28] = 0;
            let mut expected_bytes = inline;
            if loaded {
                expected_bytes[..23].copy_from_slice(&captured);
                expected_bytes[0x28] = 1;
            }
            assert_eq!(query(object, cmd, &mut inline, &mut []), expected.0);
            assert_eq!(inline, expected_bytes);
            // The device V2 skips an already-populated table. The subdevice still checks its state.
            let mut populated = [0x5a; 48];
            populated[0x28] = 1;
            let original = populated;
            let expected = if loaded || object == device {
                status::OK
            } else {
                status::INVALID_STATE
            };
            assert_eq!(query(object, cmd, &mut populated, &mut []), expected.0);
            assert_eq!(populated, original);
        }
    }
}

/// What a client sees of the address spaces of one chip.
#[derive(Debug, PartialEq, Eq)]
struct VaReplies {
    /// 0x801806 on the device default space: vaBitCount, pdeCoverageBitCount, the big and
    /// the 4 KiB page-table format (bytes, coverage), compressionPageSize and
    /// supportedPageSizeMask.
    default_caps: (u32, u32, [u32; 4], u32, u64),
    /// vaBitCount through a 0x90f1 index-3 alias of the default space.
    alias_bits: u32,
    /// vaSize a 0x90f1 space gets when it asks for the whole space from 1 MiB.
    whole_size: u64,
    /// Status of a 0x90f1 space whose limit is bit 40.
    past_bit_39: u32,
    /// Last address of a grows-down 64 KiB virtual range in the default space, and of
    /// one in the index-3 alias of it.
    top_range_last: [u64; 2],
    /// The big page geometry ([`BigPageCaps`]) of the device default space, of its
    /// index-3 alias, and of new 0x90f1 spaces that ask for `bigPageSize` 0, 64 KiB and
    /// 128 KiB.
    big_page_caps: [BigPageCaps; 5],
}

/// From a 0x801806 reply: bigPageSize, pdeCoverageBitCount, idealVRAMPageSize, the big
/// and the 4 KiB page-table format (bytes, coverage) and supportedPageSizeMask.
type BigPageCaps = (u32, u32, u32, [u32; 4], u64);

fn va_replies(boot0: u32, device_id: u16) -> VaReplies {
    let mut node = Box::new(Node::new());
    node.gpus.add(gsp_gpu(0, 0xb300, device_id, boot0)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, false, 1);
    let client = root(&mut node, &who);
    let mut device_params = [0u8; 56];
    device_params[4..8].copy_from_slice(&client.to_le_bytes());
    let (status, device) = alloc_for_client(
        &mut node,
        &who,
        client,
        client,
        CLASS_DEVICE,
        &device_params,
    );
    assert_eq!(status, 0, "device on {boot0:#x}");
    let va_caps = |node: &mut Node, space: u32| {
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let mut request = [0u8; 32];
        request[0..4].copy_from_slice(&client.to_le_bytes());
        request[4..8].copy_from_slice(&device.to_le_bytes());
        request[8..12].copy_from_slice(&super::vaspace::CMD_VA_CAPS.to_le_bytes());
        request[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        request[24..28].copy_from_slice(&(super::vaspace::VA_CAPS_BYTES as u32).to_le_bytes());
        let mut caps = std::vec![0; super::vaspace::VA_CAPS_BYTES];
        caps[164..168].copy_from_slice(&space.to_le_bytes());
        let (rc, reply) = escape_call(node, &call, &request, &mut caps);
        assert_eq!((rc, word(&reply, 28)), (0, 0), "va caps on {boot0:#x}");
        caps
    };
    let space_of = |node: &mut Node, index: u32, size: u64, big_page: u32| {
        let mut params = [0u8; super::vaspace::PARAMS_BYTES];
        params[0..4].copy_from_slice(&index.to_le_bytes());
        params[8..16].copy_from_slice(&size.to_le_bytes());
        params[32..36].copy_from_slice(&big_page.to_le_bytes());
        params[40..48].copy_from_slice(&0x10_0000u64.to_le_bytes());
        let call = Call {
            caller: who,
            escape: escape::RM_ALLOC,
            control_node: true,
        };
        let mut request = [0u8; 0x30];
        request[0..4].copy_from_slice(&client.to_le_bytes());
        request[4..8].copy_from_slice(&device.to_le_bytes());
        request[12..16].copy_from_slice(&super::vaspace::CLASS_VASPACE.to_le_bytes());
        request[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut block = params.to_vec();
        let (rc, top) = escape_call(node, &call, &request, &mut block);
        assert_eq!(rc, 0);
        (
            word(&top, 40),
            word(&top, 8),
            u64::from_le_bytes(block[8..16].try_into().unwrap()),
        )
    };
    let space = |node: &mut Node, index: u32, size: u64| space_of(node, index, size, 0);
    let big_page_of = |caps: &[u8]| -> BigPageCaps {
        (
            word(caps, 12),
            word(caps, 4),
            word(caps, 24),
            [
                word(caps, 28),
                word(caps, 32),
                word(caps, 36),
                word(caps, 40),
            ],
            u64::from_le_bytes(caps[184..192].try_into().unwrap()),
        )
    };
    let caps = va_caps(&mut node, 0);
    let default_caps = (
        word(&caps, 0),
        word(&caps, 4),
        [
            word(&caps, 28),
            word(&caps, 32),
            word(&caps, 36),
            word(&caps, 40),
        ],
        word(&caps, 16),
        u64::from_le_bytes(caps[184..192].try_into().unwrap()),
    );
    let (status, alias, _) = space(&mut node, 3, 0);
    assert_eq!(status, 0, "alias on {boot0:#x}");
    let alias_caps = va_caps(&mut node, alias);
    let alias_bits = word(&alias_caps, 0);
    let (status, _, whole_size) = space(&mut node, 0, 0);
    assert_eq!(status, 0, "whole space on {boot0:#x}");
    // Base 1 MiB and this size put the limit exactly on bit 40.
    let (past_bit_39, _, _) = space(&mut node, 0, (1 << 40) - 0x10_0000 + 1);
    let mut top_of = |space: u32| {
        let mut virt = [0u8; super::memory::PARAMS];
        virt[0..4].copy_from_slice(&1u32.to_le_bytes());
        virt[8..12].copy_from_slice(
            &(super::memory::FLAG_VIRTUAL
                | super::memory::FLAG_LAZY
                | super::memory::FLAG_GROWS_DOWN)
                .to_le_bytes(),
        );
        virt[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        virt[108..112].copy_from_slice(&space.to_le_bytes());
        let (status, range) = alloc_for_client(
            &mut node,
            &who,
            client,
            device,
            super::memory::CLASS_VIRTUAL,
            &virt,
        );
        assert_eq!(status, 0, "virtual range on {boot0:#x}");
        match node.classes.memory.find(client, range).unwrap().backing {
            super::memory::Backing::Virtual {
                range: Some(range), ..
            } => range.last,
            other => panic!("expected a placed virtual range, got {other:?}"),
        }
    };
    let top_range_last = [top_of(0), top_of(alias)];
    let mut new_space_caps = |big_page: u32| {
        let (status, handle, _) = space_of(&mut node, 0, 0, big_page);
        assert_eq!(status, 0, "space with big page {big_page:#x} on {boot0:#x}");
        big_page_of(&va_caps(&mut node, handle))
    };
    let big_page_caps = [
        big_page_of(&caps),
        big_page_of(&alias_caps),
        new_space_caps(0),
        new_space_caps(0x1_0000),
        new_space_caps(0x2_0000),
    ];
    VaReplies {
        default_caps,
        alias_bits,
        whole_size,
        past_bit_39,
        top_range_last,
        big_page_caps,
    }
}

/// 0x801806 geometry of a version 1 space with 64 KiB and with 128 KiB big pages.
const V1_BIG_64K: BigPageCaps = (
    0x1_0000,
    26,
    0x1_0000,
    [0x2000, 0x400_0000, 0x2_0000, 0x400_0000],
    0x1_1000,
);
const V1_BIG_128K: BigPageCaps = (
    0x2_0000,
    27,
    0x2_0000,
    [0x2000, 0x800_0000, 0x4_0000, 0x800_0000],
    0x2_1000,
);

/// GM10x and GM20x (arch 0x110 / 0x120) have the 40-bit version 1 GMMU format; stock
/// `_nv034588rm` and `_nv034563rm` read the width from the root level `_nv040761rm` fills.
/// Before this the GV100 numbers were given out on every chip, which is the wrong reply
/// for the format: a version 1 page table holds nothing above bit 39.
///
/// The big page size of a space that names none differs inside the family. GM20x keeps
/// 64 KiB (not measured on silicon; its instance block selects the size per space,
/// `ChipProfile::supports_per_vas_big_page`). GM10x is in
/// `gm10x_spaces_that_name_no_big_page_get_128k`.
#[test]
fn maxwell_va_spaces_are_40_bits_wide() {
    for (boot0, device_id, default_big) in [
        (0x1170_00a2, 0x1380, V1_BIG_128K), // GM107, GTX 750 Ti
        (0x1180_00a1, 0x1340, V1_BIG_128K), // GM108
        (0x1200_00a1, 0x17c8, V1_BIG_64K),  // GM200, GTX 980 Ti
        (0x1240_00a1, 0x13c2, V1_BIG_64K),  // GM204, GTX 970
        (0x1260_00a1, 0x1401, V1_BIG_64K),  // GM206, GTX 960
    ] {
        let (_, pde_bits, _, tables, page_sizes) = default_big;
        assert_eq!(
            va_replies(boot0, device_id),
            VaReplies {
                default_caps: (40, pde_bits, tables, 0x2_0000, page_sizes),
                alias_bits: 40,
                whole_size: 0xff_fff0_0000,
                past_bit_39: status::INVALID_ARGUMENT.0,
                // The two ranges share one space: the second sits under the first.
                top_range_last: [0xff_ffff_ffff, 0xff_fffe_ffff],
                // An explicit size is reported as asked on both kinds of chip.
                big_page_caps: [
                    default_big,
                    default_big,
                    default_big,
                    V1_BIG_64K,
                    V1_BIG_128K
                ],
            },
            "boot0 {boot0:#x}"
        );
    }
}

/// 0x801806 answers with the format of the named space's own GPU, not of the device the
/// control is sent to: `gvaspaceGetVasInfo` takes its GPU from the space's `gpuMask`
/// (`gpumgrGetDefaultPrimaryGpu`). A client with a GM107 and a GV100 device that names
/// its GM107 space on the GV100 device gets the 40-bit version 1 geometry, and the
/// GV100 device's own default space still gets 49 bits.
#[test]
fn va_caps_uses_the_named_spaces_gpu() {
    let mut node = Box::new(Node::new());
    // GPU 0 is a GM107 (GTX 750 Ti), GPU 1 a GV100 (Tesla V100).
    let (gm107_gpu, gv100_gpu) = (
        gsp_gpu(0, 0xb300, 0x1380, 0x1170_00a2),
        gsp_gpu(1, 0xb400, 0x1db5, 0x1400_00a1),
    );
    node.gpus.add(gm107_gpu).unwrap();
    node.gpus.add(gv100_gpu).unwrap();
    node.gpu_open(0).unwrap();
    node.gpu_open(1).unwrap();
    let who = caller(0, false, 3);
    let client = root(&mut node, &who);
    let device_on = |node: &mut Node, device_id: u32| {
        let mut params = [0u8; 56];
        params[0..4].copy_from_slice(&device_id.to_le_bytes());
        params[4..8].copy_from_slice(&client.to_le_bytes());
        let (status, device) = alloc_for_client(node, &who, client, client, CLASS_DEVICE, &params);
        assert_eq!(status, 0, "device {device_id}");
        device
    };
    let gm107 = device_on(&mut node, 0);
    let gv100 = device_on(&mut node, 1);
    let mut space_params = [0u8; super::vaspace::PARAMS_BYTES];
    space_params[40..48].copy_from_slice(&0x10_0000u64.to_le_bytes());
    let (status, gm107_space) = alloc_for_client(
        &mut node,
        &who,
        client,
        gm107,
        super::vaspace::CLASS_VASPACE,
        &space_params,
    );
    assert_eq!(status, 0, "space on the GM107 device");
    let va_bits = |node: &mut Node, device: u32, space: u32| {
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let mut request = [0u8; 32];
        request[0..4].copy_from_slice(&client.to_le_bytes());
        request[4..8].copy_from_slice(&device.to_le_bytes());
        request[8..12].copy_from_slice(&super::vaspace::CMD_VA_CAPS.to_le_bytes());
        request[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        request[24..28].copy_from_slice(&(super::vaspace::VA_CAPS_BYTES as u32).to_le_bytes());
        let mut caps = std::vec![0; super::vaspace::VA_CAPS_BYTES];
        caps[164..168].copy_from_slice(&space.to_le_bytes());
        let (rc, reply) = escape_call(node, &call, &request, &mut caps);
        assert_eq!((rc, word(&reply, 28)), (0, 0), "va caps");
        word(&caps, 0)
    };
    assert_eq!(va_bits(&mut node, gm107, gm107_space), 40);
    assert_eq!(va_bits(&mut node, gv100, gm107_space), 40);
    assert_eq!(va_bits(&mut node, gv100, 0), 49);
}

/// A channel group names an address space of another GPU of the same client: the GV100
/// device is refused the GM107 device's space with INVALID_STATE, so the channel never
/// takes the GM107 space's 40-bit limit (#1185). A space of its own GPU passes the lookup.
#[test]
fn channel_group_refuses_a_space_of_another_gpu() {
    let mut node = Box::new(Node::new());
    let (gm107_gpu, gv100_gpu) = (
        gsp_gpu(0, 0xb300, 0x1380, 0x1170_00a2),
        gsp_gpu(1, 0xb400, 0x1db5, 0x1400_00a1),
    );
    node.gpus.add(gm107_gpu).unwrap();
    node.gpus.add(gv100_gpu).unwrap();
    node.gpu_open(0).unwrap();
    node.gpu_open(1).unwrap();
    let who = caller(0, false, 3);
    let client = root(&mut node, &who);
    let device_on = |node: &mut Node, device_id: u32| {
        let mut params = [0u8; 56];
        params[0..4].copy_from_slice(&device_id.to_le_bytes());
        params[4..8].copy_from_slice(&client.to_le_bytes());
        let (status, device) = alloc_for_client(node, &who, client, client, CLASS_DEVICE, &params);
        assert_eq!(status, 0, "device {device_id}");
        device
    };
    let gm107 = device_on(&mut node, 0);
    let gv100 = device_on(&mut node, 1);
    let space_on = |node: &mut Node, device: u32| {
        let mut params = [0u8; super::vaspace::PARAMS_BYTES];
        params[40..48].copy_from_slice(&0x10_0000u64.to_le_bytes());
        let (status, space) = alloc_for_client(
            node,
            &who,
            client,
            device,
            super::vaspace::CLASS_VASPACE,
            &params,
        );
        assert_eq!(status, 0, "space");
        space
    };
    let gm107_space = space_on(&mut node, gm107);
    let gv100_space = space_on(&mut node, gv100);
    let group_with = |node: &mut Node, space: u32| {
        let mut params = [0u8; 20];
        params[8..12].copy_from_slice(&space.to_le_bytes());
        alloc_for_client(node, &who, client, gv100, 0xa06c, &params).0
    };
    assert_eq!(group_with(&mut node, gm107_space), status::INVALID_STATE.0);
    // Its own space passes the lookup and the group stops at the next step: this test GPU
    // has no FIFO engine (`Engine::present` in `channel.rs`), NOT_SUPPORTED.
    assert_eq!(group_with(&mut node, gv100_space), status::NOT_SUPPORTED.0);
}

/// Stock 580.178.04 on bare metal, four Tesla M10 dies and a Quadro K1200 (all GM107),
/// 0x801806 asked by a small RM client (#1185): the device default space (`hVASpace` 0)
/// and a new `FERMI_VASPACE_A` with `bigPageSize` 0 answer with 128 KiB big pages, 27
/// coverage bits, a 0x2000-byte big table and a 0x4_0000-byte 4 KiB table over
/// 0x800_0000, `idealVRAMPageSize` 0x2_0000 and `supportedPageSizeMask` 0x2_1000. An
/// explicit 64 KiB request is accepted and answered with the 64 KiB geometry, an
/// explicit 128 KiB one with the default's.
///
/// GM108 is the same HAL family (arch 0x11, no per-space big page bit) and follows GM107;
/// it was not measured.
#[test]
fn gm10x_spaces_that_name_no_big_page_get_128k() {
    for (boot0, device_id) in [
        (0x1170_00a2, 0x13bd), // GM107, Tesla M10
        (0x1170_00a2, 0x13bc), // GM107, Quadro K1200
        (0x1180_00a1, 0x1340), // GM108
    ] {
        let replies = va_replies(boot0, device_id);
        // vaBitCount, coverage, table formats, compressionPageSize, page size mask.
        assert_eq!(
            replies.default_caps,
            (
                40,
                27,
                [0x2000, 0x800_0000, 0x4_0000, 0x800_0000],
                0x2_0000,
                0x2_1000
            ),
            "boot0 {boot0:#x}"
        );
        let stock_128k = (
            0x2_0000, // bigPageSize
            27,       // pdeCoverageBitCount
            0x2_0000, // idealVRAMPageSize
            [0x2000, 0x800_0000, 0x4_0000, 0x800_0000],
            0x2_1000, // supportedPageSizeMask
        );
        let stock_64k = (
            0x1_0000,
            26,
            0x1_0000,
            [0x2000, 0x400_0000, 0x2_0000, 0x400_0000],
            0x1_1000,
        );
        // Device default, its index-3 alias, then bigPageSize 0, 64 KiB, 128 KiB.
        assert_eq!(
            replies.big_page_caps,
            [stock_128k, stock_128k, stock_128k, stock_64k, stock_128k],
            "boot0 {boot0:#x}"
        );
    }
}

/// The default big page rule and `ChipProfile` agree on which chips have the per-space
/// big page bit: 128 KiB by default exactly where the profile says there is none.
#[test]
fn default_big_page_follows_the_per_space_big_page_profile() {
    use crate::gpu::legacy_hal::chip::profile_for_arch_impl;
    for (boot0, device_id) in [
        (0x1170_00a2u32, 0x1380u16),
        (0x1180_00a1, 0x1340),
        (0x1200_00a1, 0x17c8),
        (0x1240_00a1, 0x13c2),
        (0x1260_00a1, 0x1401),
        (0x1300_00a1, 0x15f8),
        (0x1320_00a1, 0x1b06),
    ] {
        let mut node = Box::new(Node::new());
        node.gpus.add(gsp_gpu(0, 0xb300, device_id, boot0)).unwrap();
        let facts = node.gpus.facts(0xb300).unwrap();
        let [arch, implementation, _] = facts.arch();
        let profile = profile_for_arch_impl((arch >> 4) as u8, implementation as u8)
            .unwrap_or_else(|| panic!("no profile for {boot0:#x}"));
        let expected = if profile.supports_per_vas_big_page {
            0x1_0000
        } else {
            0x2_0000
        };
        assert_eq!(facts.default_big_page(), expected, "boot0 {boot0:#x}");
        assert_eq!(facts.default_space().big_page, expected, "boot0 {boot0:#x}");
    }
}

/// 0x801806 geometry of a 49-bit space with 64 KiB and with 128 KiB big pages.
const V2_BIG_64K: BigPageCaps = (
    0x1_0000,
    21,
    0x1_0000,
    [0x100, 0x20_0000, 0x1000, 0x20_0000],
    0x21_1000,
);
const V2_BIG_128K: BigPageCaps = (
    0x2_0000,
    21,
    0x2_0000,
    [0x80, 0x20_0000, 0x1000, 0x20_0000],
    0x22_1000,
);

/// Pascal, Volta and the GSP-RM families answer exactly as before.
#[test]
fn va_spaces_of_other_families_keep_the_49_bit_replies() {
    for (boot0, device_id) in [
        (0x1300_00a1, 0x15f8), // GP100, Tesla P100
        (0x1320_00a1, 0x1b06), // GP102, GTX 1080 Ti
        (0x1340_00a1, 0x1b80), // GP104
        (0x1400_00a1, 0x1db5), // GV100, Tesla V100
        (0x1620_00a1, 0x1e04), // TU102
        (0x1720_00a1, 0x2204), // GA102
        (0x1800_00a1, 0x2330), // GH100
        (0x1920_00a1, 0x2684), // AD102
        (0x1a00_00a1, 0x2901), // GB100
        (0x1b20_00a1, 0x2b85), // GB202
    ] {
        assert_eq!(
            va_replies(boot0, device_id),
            VaReplies {
                default_caps: (
                    49,
                    21,
                    [0x100, 0x20_0000, 0x1000, 0x20_0000],
                    0x1_0000,
                    0x21_1000
                ),
                alias_bits: 49,
                whole_size: 0x1_ffff_fff0_0000,
                past_bit_39: status::OK.0,
                top_range_last: [0x1_ffff_ffff_ffff, 0x1_ffff_fffe_ffff],
                big_page_caps: [V2_BIG_64K, V2_BIG_64K, V2_BIG_64K, V2_BIG_64K, V2_BIG_128K],
            },
            "boot0 {boot0:#x}"
        );
    }
}

#[test]
fn device_default_va_caps_with_pte_retry() {
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, false, 1);
    let client = root(&mut node, &who);
    let call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    let caps = |node: &mut Node, owner: u32, share: u32, flags: u32, va_size: u64| {
        let mut device_params = [0; 56];
        device_params[4..8].copy_from_slice(&share.to_le_bytes());
        device_params[16..20].copy_from_slice(&flags.to_le_bytes());
        device_params[24..32].copy_from_slice(&va_size.to_le_bytes());
        let (status, device) =
            alloc_for_client(node, &who, owner, owner, CLASS_DEVICE, &device_params);
        assert_eq!(status, 0);
        let mut request = [0u8; 32];
        request[0..4].copy_from_slice(&owner.to_le_bytes());
        request[4..8].copy_from_slice(&device.to_le_bytes());
        request[8..12].copy_from_slice(&super::vaspace::CMD_VA_CAPS.to_le_bytes());
        request[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        request[24..28].copy_from_slice(&(super::vaspace::VA_CAPS_BYTES as u32).to_le_bytes());
        let mut caps = std::vec![0; super::vaspace::VA_CAPS_BYTES];
        let (rc, reply) = escape_call(node, &call, &request, &mut caps);
        assert_eq!(rc, 0);
        (word(&reply, 28), caps)
    };
    let (rc, ordinary) = caps(&mut node, client, client, 0, 0);
    assert_eq!(rc, 0);
    assert_eq!(word(&ordinary, 0), 49);
    // Both 192-byte replies are identical in the stock GV100 instruction oracle.
    let expected = (0, ordinary);
    assert_eq!(caps(&mut node, client, client, 0x4, 0), expected);
    let second = root(&mut node, &who);
    assert_eq!(caps(&mut node, second, client, 0x4, 0), expected);
    assert_eq!(
        caps(&mut node, second, client, 0x404, 0).0,
        status::NOT_SUPPORTED.0
    );
    // A null share refers to the GPU global space; an own-space reply is unavailable here.
    assert_eq!(
        caps(&mut node, client, 0, 0x4, 0).0,
        status::NOT_SUPPORTED.0
    );
    // A requested 128 KiB page size or a configured VA size needs its own geometry.
    assert_eq!(
        caps(&mut node, client, client, 0x404, 0).0,
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        caps(&mut node, client, client, 0x0c, 1 << 32).0,
        status::NOT_SUPPORTED.0
    );
    let mut invalid_size = [0; 56];
    invalid_size[4..8].copy_from_slice(&client.to_le_bytes());
    invalid_size[16] = 0x0c;
    assert_eq!(
        alloc(&mut node, &who, client, CLASS_DEVICE, &invalid_size).0,
        status::INVALID_ARGUMENT.0
    );
}

#[test]
fn device_node_open_attaches_and_last_close_frees_devices() {
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    let who = caller(0, false, 1);
    let client = root(&mut node, &who);
    let block = device_block(client);
    // Bound but no device node open: not attached, so no device.
    assert_eq!(
        alloc(&mut node, &who, client, CLASS_DEVICE, &block).0,
        status::INVALID_STATE.0
    );
    assert_eq!(node.gpu_open(1), Err(super::system::ENOENT));
    node.gpu_open(0).unwrap();
    node.gpu_open(0).unwrap();
    // A process without the node open is refused.
    let stranger = caller(0, true, 0);
    assert_eq!(
        alloc(&mut node, &stranger, client, CLASS_DEVICE, &block).0,
        status::INSUFFICIENT_PERMISSIONS.0
    );
    let (result, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
    assert_eq!(result, 0);
    let (result, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(result, 0);
    assert_eq!(
        alloc(&mut node, &who, subdevice, CLASS_BINARY_API, &[0; 4]).0,
        0
    );
    // A class without a constructor is still unavailable.
    assert_eq!(
        alloc(&mut node, &who, subdevice, 0xa081, &[]).0,
        status::NOT_SUPPORTED.0
    );
    assert_eq!((node.classes.len(), node.server.resource_count()), (3, 3));
    assert_eq!(node.gpu_release(0), 0);
    assert_eq!(node.classes.len(), 3);
    // Last close: the GPU is detached and its devices go, whoever owns them.
    assert_eq!(node.gpu_release(0), 1);
    assert_eq!((node.classes.len(), node.server.resource_count()), (0, 0));
    assert!(node.gpus.attached_device(0).is_none());
    assert_eq!(node.close(who.owner), 1);
}

#[test]
fn every_unavailable_command_is_exported_and_has_no_body() {
    for (command, handler, _) in UNAVAILABLE {
        let method = super::server::control_info(command).expect("exported by its class");
        assert_eq!(method.handler, handler, "{command:#x}");
        assert!(!IMPLEMENTED.contains(&command));
        assert!(!super::client::IMPLEMENTED.contains(&command));
    }
    for command in IMPLEMENTED {
        assert!(
            super::server::control_info(command).is_some(),
            "{command:#x}"
        );
    }
}

#[test]
fn register_fd_rules() {
    let fresh = FileRole::default();
    let registered = FileRole {
        registered: true,
        referenced: false,
    };
    assert_eq!(register_fd(&fresh, Some(&fresh), false), status::OK);
    assert_eq!(
        register_fd(&registered, Some(&fresh), false),
        status::INVALID_STATE
    );
    assert_eq!(register_fd(&fresh, None, false), status::INVALID_ARGUMENT);
    assert_eq!(
        register_fd(&fresh, Some(&fresh), true),
        status::INVALID_ARGUMENT
    );
    assert_eq!(
        register_fd(&fresh, Some(&registered), false),
        status::INVALID_ARGUMENT
    );
    let referenced = FileRole {
        registered: false,
        referenced: true,
    };
    assert_eq!(
        register_fd(&referenced, Some(&fresh), false),
        status::IN_USE
    );
}

/// The value the model holds for a word the record peeks.
fn peek(node: &mut Node, target: &str, offset: u64) -> u64 {
    if let Some(index) = target.strip_prefix("oce") {
        // OBJCE+0x488: the stubbed byte of logical copy engine `index`.
        assert_eq!(offset, 0x488);
        let index: u32 = index.parse().unwrap();
        return match node.gpus.facts_mut(0xb300).unwrap().ce {
            CeState::Loaded(mapping) => u64::from(mapping.stubbed() >> index & 1),
            CeState::NotLoaded => 0,
            CeState::Unknown | CeState::Invalidated => panic!("copy-engine state unknown"),
        };
    }
    let chipset = node.gpus.props.chipset;
    let props = node.gpus.facts_mut(0xb300).unwrap().props;
    let Watchdog {
        enable_requests,
        disable_requests,
        soft_disable_requests,
        flags,
    } = props.watchdog;
    match (target, offset) {
        ("gpu", 0x1e34) => u64::from(props.compute_reservation),
        ("gpu", 0x93f) => u64::from(props.byte_93f),
        ("cl", 0x6a) => u64::from(chipset.io_coherent),
        ("cl", 0xaa) => u64::from(chipset.bridge_vendor),
        ("cl", 0xa8) => u64::from(chipset.bridge_device),
        ("krc", 0x220) => u64::from(enable_requests as u32),
        ("krc", 0x224) => u64::from(disable_requests as u32),
        ("krc", 0x228) => u64::from(soft_disable_requests as u32),
        ("krc", 0x148) => u64::from(flags),
        other => panic!("no model for peek {other:?}"),
    }
}

fn pairs(fields: &[&str]) -> Vec<(u32, u32)> {
    fields
        .iter()
        .map(|field| {
            let (class, engine) = field.split_once(':').unwrap();
            (number(class) as u32, number(engine) as u32)
        })
        .collect()
}

fn poke(node: &mut Node, target: &str, offset: u64, value: u64) {
    if target == "cl" {
        let chipset = &mut node.gpus.props.chipset;
        match offset {
            0x6a => chipset.io_coherent = value != 0,
            0xaa => chipset.bridge_vendor = value as u16,
            0xa8 => chipset.bridge_device = value as u16,
            other => panic!("no model for chipset offset {other:#x}"),
        }
        return;
    }
    if target == "bif" {
        let atomics = &mut node.gpus.facts_mut(0xb300).unwrap().props.atomics;
        let index = ((offset - 0xbf0) / 8) as usize;
        match (offset - 0xbf0) % 8 {
            0 => atomics.records[index].0 = value as u8,
            4 => atomics.records[index].1 = value as u32,
            other => panic!("no model for OBJBIF record byte {other}"),
        }
        return;
    }
    if target == "krc" {
        let watchdog = &mut node.gpus.facts_mut(0xb300).unwrap().props.watchdog;
        match offset {
            0x220 => watchdog.enable_requests = value as i32,
            0x224 => watchdog.disable_requests = value as i32,
            0x228 => watchdog.soft_disable_requests = value as i32,
            0x148 => watchdog.flags = value as u32,
            other => panic!("no model for KernelRc offset {other:#x}"),
        }
        return;
    }
    if target == "sys" {
        let props = &mut node.gpus.props;
        let flag = value != 0;
        match offset {
            0x67 => props.memop = flag,
            0x6c => props.fabric[0] = flag,
            0x6d => props.fabric[1] = flag,
            0x6e => props.fabric[2] = flag,
            0xa4 => props.cc[0] = flag,
            0xa5 => props.cc[1] = flag,
            0xa7 => props.cc[2] = flag,
            0xa8 => props.cc[3] = flag,
            other => panic!("no model for system offset {other:#x}"),
        }
        return;
    }
    let props = &mut node.gpus.facts_mut(0xb300).unwrap().props;
    let flag = value != 0;
    match offset {
        0xe00 => props.is_virtual = flag,
        0x4de6 => props.passthru = flag,
        0x4de3 => props.simulation[0] = flag,
        0x4de4 => props.simulation[1] = flag,
        0x4de5 => props.simulation[2] = flag,
        0x90e => props.simulation[3] = flag,
        0x4de2 => props.simulation[4] = flag,
        0xd38 => props.subrevision = value as u8,
        0x52fc => props.cache_only_mode = value != 0,
        0x541f => props.byte_541f = value as u8,
        0x1e2c => props.compute_mode_rules = value as u32,
        0x1e34 => props.compute_reservation = value as u32,
        0x93f => props.byte_93f = flag,
        offset if (0x6d66..0x6d66 + BYTE_TABLE_ENTRIES as u64).contains(&offset) => {
            props.byte_table[(offset - 0x6d66) as usize] = value as u8
        }
        other => panic!("no model for GPU offset {other:#x}"),
    }
}

#[test]
#[ignore = "needs NV_RS_RMAPI_GPU_ORACLE (target/rmapi/original-rmapi-gpu.txt)"]
fn original_gpu_object_record() {
    let path = std::env::var("NV_RS_RMAPI_GPU_ORACLE").expect("NV_RS_RMAPI_GPU_ORACLE");
    let text = std::fs::read_to_string(path).unwrap();
    let mut node = Box::new(Node::new());
    let (mut admin, mut access) = (false, 1u32);
    let mut roles = [FileRole::default(); 6];
    let (mut allocs, mut frees, mut controls, mut registers, mut peeks) = (0, 0, 0, 0, 0);
    let (mut cached, mut tables, mut stages) = (0, 0, 0);
    let mut purge_expected = 0;
    let mut case = String::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        let context = std::format!("case {case}: {line}");
        if fields[0] == "case" {
            case = fields[1].into();
            *node = Node::new();
            // Stock 580.178.04 uses a fixed version string (strict mode) for 0x101 size queries.
            node.configure_version_for_test(true, false, &[]);
            (admin, access) = (false, 1);
            roles = [FileRole::default(); 6];
            // The RM's internal client: consume its handle index.
            let kernel = caller(0xffff, true, 0);
            let handle = root(&mut node, &kernel);
            assert_eq!(handle, 0xc1d0_0000);
            assert_eq!(node.close(kernel.owner), 1);
            continue;
        }
        match fields[0] {
            // What the original's sweep read and wrote besides the display fuse, and the
            // engines it removed: the sizes of the class database below depend on them.
            "#" | "attach-reads" | "attach-writes" | "sweep-registers" | "sweep-writes" => {}
            // An original stage body ran (diagnostics column not compared) and wrote
            // registers the fixture did not apply; neither is state of the model.
            "stage" => stages += 1,
            "stage-writes" => {}
            "stage-reads" => {
                // What the body read from the GPU: the model takes its inputs from the
                // same registers. Only the copy-engine load reads any that a control here
                // depends on (`kernel_ce::REGISTERS`).
                if fields[1] == "kce-load" {
                    let mut words = [0u32; kernel_ce::REGISTERS.len()];
                    for (word, register) in words.iter_mut().zip(kernel_ce::REGISTERS) {
                        let prefix = std::format!("{register:x}=");
                        let field = fields[2..]
                            .iter()
                            .find(|field| field.starts_with(&prefix))
                            .unwrap_or_else(|| panic!("{context}: no read of {register:#x}"));
                        *word = number(&field[prefix.len()..]) as u32;
                    }
                    let mapping = CeMapping::from_registers(&words).expect("register words");
                    node.gpus.facts_mut(0xb300).unwrap().ce = CeState::Loaded(mapping);
                }
            }
            "engine-table" => {
                let table: Vec<(u32, u32, bool, u32)> = fields[1..]
                    .iter()
                    .map(|field| {
                        let parts: Vec<u32> =
                            field.split(':').map(|part| number(part) as u32).collect();
                        (parts[0], parts[1], parts[2] != 0, parts[3])
                    })
                    .collect();
                assert_eq!(table, kernel_ce::ENGINE_TABLE, "{context}");
                tables += 1;
            }
            "sweep-removed" => {
                // Only KernelDisplay owns class records; the model removes exactly it.
                let removed: Vec<u32> =
                    fields[1..].iter().map(|text| number(text) as u32).collect();
                let facts = node.gpus.facts_mut(0xb300).unwrap();
                let fuse = facts.display_fuse.expect("fuse registers of the case");
                assert_eq!(
                    removed.contains(&class_db::ENGINE_KERNEL_DISPLAY),
                    !fuse.display_present(),
                    "{context}"
                );
            }
            "sweep" => {
                assert_eq!(fields[1], "0", "{context}");
                node.gpus.facts_mut(0xb300).unwrap().swept = true;
                // The pass allocates the GPU's internal client: one client handle index
                // (its handle has another prefix and is not visible to user clients).
                let kernel = caller(0xfffe, true, 0);
                let handle = root(&mut node, &kernel);
                assert_eq!(
                    handle & 0xfffff,
                    number(fields[2]) as u32 & 0xfffff,
                    "{context}"
                );
            }
            "descriptors" => {
                assert_eq!(
                    pairs(&fields[1..]),
                    super::providers::class_db_gv100::DESCRIPTORS,
                    "{context}"
                );
                tables += 1;
            }
            "classdb" => {
                let stage = node.gpus.facts_mut(0xb300).unwrap().class_stage().unwrap();
                let model: Vec<(u32, u32)> = class_db::records(stage).collect();
                assert_eq!(pairs(&fields[1..]), model, "{context}");
                tables += 1;
            }
            "flush" => {
                node.cache.flush(0);
                node.cache.flush(super::cache::SYSTEM_INSTANCE);
            }
            "cache" => node.cache.mode = number(fields[1]) as u32,
            "gpu" => {
                let mut gpu = v100(0);
                gpu.facts = None;
                let pci = &mut gpu.card.pci_info;
                pci.domain = number(fields[1]) as u32;
                (pci.bus, pci.slot, pci.function) = (
                    number(fields[2]) as u8,
                    number(fields[3]) as u8,
                    number(fields[4]) as u8,
                );
                (pci.vendor_id, pci.device_id) =
                    (number(fields[5]) as u16, number(fields[6]) as u16);
                gpu.card.gpu_id = pci.domain << 16 | u32::from(pci.bus) << 8 | u32::from(pci.slot);
                assert_eq!(gpu.card.gpu_id, 0xb300, "{context}");
                node.gpus.add(gpu).unwrap();
            }
            "registers" => {
                let value = |offset: &str| {
                    let prefix = std::format!("{offset}=");
                    let field = fields[1..]
                        .iter()
                        .find(|field| field.starts_with(&prefix))
                        .unwrap();
                    number(&field[prefix.len()..]) as u32
                };
                // What the kernel side knows at probe time: PMC_BOOT_0 and the PCI ids,
                // which the original reads back through the BAR0 mirror of the config space.
                let facts = GpuFacts::new(
                    value("0"),
                    value("88000"),
                    value("8802c"),
                    value("88008") as u8,
                );
                assert!(facts.is_gv100(), "{context}");
                let mut facts = facts;
                // The two registers the attach-time fuse query of the display engines read.
                facts.display_fuse = Some(DisplayFuse {
                    jtag: value("1373a0"),
                    fuse: value("21c04"),
                });
                node.gpus.set_facts(0xb300, facts).unwrap();
            }
            "initialized" => {
                if fields[1] == "1" {
                    node.gpus.open(0).unwrap();
                } else {
                    // The property alone is cleared: existing objects stay.
                    node.gpus.release(0);
                }
            }
            "accessible" => access = number(fields[1]) as u32,
            "admin" => admin = fields[1] == "1",
            "poke" => poke(&mut node, fields[1], number(fields[2]), number(fields[4])),
            "peek" => {
                let model = peek(&mut node, fields[1], number(fields[2]));
                assert_eq!(model, number(fields[5]), "{context}");
                peeks += 1;
            }
            "purged" => assert_eq!(number(fields[1]), purge_expected, "{context}"),
            "freed" => {
                let expected: Vec<u32> = if fields[1] == "-" {
                    Vec::new()
                } else {
                    fields[1]
                        .split(',')
                        .map(|text| number(text) as u32)
                        .collect()
                };
                assert_eq!(node.classes.destroyed, expected, "{context}");
            }
            "R" => {
                let (file, descriptor, size) = (
                    number(fields[2]) as usize,
                    number(fields[3]) as usize,
                    number(fields[4]) as usize,
                );
                let returned = number(fields[6]) as u32;
                let result = match escape::route(escape::REGISTER_FD, size, fields[1] == "ctl", 0) {
                    Route::Fail(status) => status,
                    Route::Accept { target, .. } => {
                        assert_eq!(target, Target::RegisterFd);
                        // Descriptors 10..12 are the control files 0..2; 20..22 are device
                        // files and anything else is no file of the driver.
                        let named = (10..13).contains(&descriptor).then(|| descriptor - 10);
                        let result = register_fd(
                            &roles[file],
                            named.map(|index| &roles[index]),
                            named == Some(file),
                        );
                        if result == status::OK {
                            roles[file].registered = true;
                        }
                        result
                    }
                };
                assert_eq!(result.0, returned, "{context}");
                registers += 1;
            }
            "A" | "L" | "F" | "C" => {
                let who = caller(number(fields[2]), admin, access);
                let request = hex(fields[3]);
                let mut params = hex(fields[4]);
                let (returned, reply_expected, params_expected) =
                    (number(fields[6]) as u32, hex(fields[7]), hex(fields[8]));
                let call = Call {
                    caller: who,
                    escape: match fields[0] {
                        "F" => escape::RM_FREE,
                        "C" => escape::RM_CONTROL,
                        _ => escape::RM_ALLOC,
                    },
                    control_node: fields[1] == "ctl",
                };
                node.classes.destroyed.clear();
                let clients_before = node.server.client_count();
                let stored = node.cache.len();
                let (result, reply) = escape_call(&mut node, &call, &request, &mut params);
                cached += usize::from(fields[0] == "C" && node.cache.len() > stored);
                assert_eq!(result, if returned == 0 { 0 } else { -22 }, "{context}");
                assert_eq!(reply, reply_expected, "{context}");
                let mut params_expected = params_expected;
                if fields[0] == "C"
                    && word(&reply_expected, 0x1c) == 0
                    && matches!(word(&request, 8), 0x202 | 0x205)
                    && params_expected.len() > 4
                {
                    // IN_USE (bit 0 of the flags word) is `gpuIsInUse`, which the oracle replaces by a
                    // per-GPU input that these cases leave at 0. The node derives it from the devices
                    // it holds, so the bit is expected exactly when a device is bound to the GPU; every
                    // other bit is still compared with the oracle.
                    assert_eq!(params_expected[4] & 1, 0, "{context}");
                    params_expected[4] |= u8::from(node.classes.any_device_on(0xb300, |_| true));
                }
                assert_eq!(
                    &params[..params_expected.len()],
                    &params_expected[..],
                    "{context}"
                );
                match fields[0] {
                    "F" => {
                        frees += 1;
                        purge_expected = (clients_before - node.server.client_count()) as u64;
                    }
                    "C" => controls += 1,
                    _ => allocs += 1,
                }
            }
            other => panic!("unknown record {other}"),
        }
    }
    assert!(allocs >= 430 && frees >= 250 && controls >= 300 && registers >= 10);
    assert!(peeks >= 210 && cached >= 30 && tables >= 17 && stages >= 32);
    std::println!(
        "rmapi GPU oracle: {allocs} allocations, {frees} frees, {controls} controls, \
         {registers} fd registrations, {peeks} peeked words, {tables} class and engine tables \
         compared, {stages} original stage bodies in front; {cached} replies entered the \
         control cache; nothing skipped"
    );
}

#[test]
fn gp104_engine_queries_match_p4_native_hello() {
    struct Fixture<'a>(core::str::Lines<'a>);
    impl crate::gpu::registers::RegisterIo for Fixture<'_> {
        fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
            let (addr, value) = self.0.next().unwrap().split_once(' ').unwrap();
            assert_eq!(number(addr), u64::from(offset));
            Ok(number(value) as u32)
        }
        fn write32(&mut self, _: u32, _: u32) -> Result<(), nv_rs_abi::NvStatus> {
            panic!("topology discovery must be read-only")
        }
    }
    let snapshot = include_str!("../../../../tests/oracles/p4-fifo-registers.txt");
    let mut fixture = Fixture(snapshot.lines());
    fixture.0.next();
    let mut table = crate::mmu::engine_discovery::Topology::EMPTY;
    // One unreadable lane among the four still leaves at most two lanes per runlist.
    for unreadable in ["002390 ffffffff", "002390 bad000ff"] {
        let bad_snapshot = snapshot.replace("002390 00000001", unreadable);
        let mut bad = Fixture(bad_snapshot.lines());
        bad.0.next();
        assert_eq!(
            kernel_ce::Gp104Topology::read(&mut bad, &mut table),
            Err(crate::mmu::engine_discovery::Error::NoPbdma)
        );
    }
    let topology = kernel_ce::Gp104Topology::read(&mut fixture, &mut table).unwrap();
    assert!(fixture.0.next().is_none());
    let mut node = Box::new(Node::new());
    let mut gpu = v100(0);
    gpu.card.pci_info.device_id = 0x1bb3;
    gpu.facts = Some(GpuFacts::new(0x1340_00a1, 0x1bb3_10de, 0x11d8_10de, 0xa1));
    gpu.facts.as_mut().unwrap().gp104_topology = Some(topology);
    node.gpus.add(gpu).unwrap();
    node.gpu_open(0).unwrap();
    // Relocated stock _nv018962rm on the same objects with only 0x104034 varied.
    for (config, caps) in [
        (0, [0x3e3, 0x3e1, 0x3e0, 0x3e0]),
        (0x302, [0x3e1, 0x3e1, 0x3e2, 0x3e2]),
        (0x800, [0x3e3, 0x3e3, 0x3e0, 0x3e0]),
    ] {
        assert_eq!([0, 1, 2, 3].map(|i| topology.caps(i, config)), caps);
    }
    // The GV100 PCE registers do not answer on P4. Reading them after the
    // topology handoff must preserve the discovered GP104 class records.
    let mut registers = [0xbadf_5040; super::node::ATTACH_REGISTERS.len()];
    registers[..2].copy_from_slice(&[8, 1]);
    node.gpu_attach_registers(0, &registers).unwrap();
    let who = caller(0, false, 1);
    let client = root(&mut node, &who);
    let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &device_block(client));
    assert_eq!(st, 0);
    let (st, sub) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    let mut request = [0u8; 32];
    request[..4].copy_from_slice(&client.to_le_bytes());
    request[4..8].copy_from_slice(&sub.to_le_bytes());
    request[8..12].copy_from_slice(&CMD_ENGINES.to_le_bytes());
    request[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    request[24..28].copy_from_slice(&340u32.to_le_bytes());
    let mut params = std::vec![0; 340];
    params[0] = 84;
    let call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    let (rc, reply) = escape_call(&mut node, &call, &request, &mut params);
    assert_eq!((rc, word(&reply, 28)), (0, 0));
    // Physical stock 580.178.04, p4-minimum-stock-caps.log, seq 52.
    let mut expected = [0u8; 340];
    for (i, word) in [10u32, 1, 9, 10, 11, 12, 0x13, 0x1b, 0x1c, 0x22, 0x26]
        .into_iter()
        .enumerate()
    {
        expected[4 * i..4 * i + 4].copy_from_slice(&word.to_le_bytes());
    }
    assert_eq!(params, expected);

    // Request 62 in the same stock workload. The outer handler clears 136 bytes.
    request[8..12].copy_from_slice(&CMD_CE_ALL_CAPS.to_le_bytes());
    request[24..28].copy_from_slice(&136u32.to_le_bytes());
    let mut caps = std::vec![0xa5; 136];
    let mut os = super::channel_tests::TestOs::default();
    let mut run = |os: &mut super::channel_tests::TestOs, caps: &mut [u8]| {
        let mut top = request;
        assert!(matches!(
            node.prepare(&call, &mut top),
            Step::Copy { len: 136, .. }
        ));
        let rc = node.execute_with(os, &call, &mut top, caps, &mut UserWrites::default());
        (rc, word(&top, 28))
    };
    assert_eq!(run(&mut os, &mut caps), (0, status::NOT_SUPPORTED.0));
    assert_eq!(caps, [0xa5; 136]);
    os.ce_reads.push((0xb300, 9));
    assert_eq!(run(&mut os, &mut caps), (0, status::NOT_SUPPORTED.0));
    assert_eq!(caps, [0xa5; 136]);
    for unreadable in [u32::MAX, 0xbad0_0009] {
        os.ce_reads
            .extend([(0xb300, unreadable), (0xb300, 9), (0xb300, 9), (0xb300, 9)]);
        assert_eq!(run(&mut os, &mut caps), (0, status::NOT_SUPPORTED.0));
        assert_eq!(caps, [0xa5; 136]);
        assert!(os.ce_reads.is_empty());
    }
    os.ce_reads.extend([(0xb300, 9); 4]);
    assert_eq!(run(&mut os, &mut caps), (0, 0));
    assert!(os.ce_reads.is_empty());
    let mut expected = [0; 136];
    expected[..8].copy_from_slice(&[0xe3, 3, 0xe3, 3, 0xe0, 3, 0xe0, 3]);
    expected[0x80] = 0xf;
    assert_eq!(caps, expected);

    // This method is uncached. A second control reads the new configuration.
    os.ce_reads.extend([(0xb300, 0x302); 4]);
    assert_eq!(run(&mut os, &mut caps), (0, 0));
    expected[..8].copy_from_slice(&[0xe1, 3, 0xe1, 3, 0xe2, 3, 0xe2, 3]);
    assert_eq!(caps, expected);
    assert!(os.ce_reads.is_empty());
}

#[test]
fn gp104_class_and_engine_controls_match_stock_attach() {
    let mut node = Box::new(Node::new());
    let mut gpu = v100(0);
    gpu.card.pci_info.device_id = 0x1bb3;
    gpu.facts = Some(GpuFacts::new(0x1340_00a1, 0x1bb3_10de, 0x11d8_10de, 0xa1));
    node.gpus.add(gpu).unwrap();
    node.gpu_open(0).unwrap();
    // Match the oracle snapshot taken immediately after stock attach.
    node.gpus.facts_mut(0xb300).unwrap().swept = false;
    let who = caller(0, false, 1);
    let client = root(&mut node, &who);
    let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &device_block(client));
    assert_eq!(st, 0);
    let (st, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    let call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    let fixture = include_str!("../../../../tests/oracles/gp104-rm-enumeration.txt");
    for line in fixture.lines().filter(|line| !line.starts_with('#')) {
        let mut words = line.split_whitespace().map(|word| number(word) as u32);
        let cmd = words.next().unwrap();
        let (handle, size) = match cmd {
            CMD_CLASS_LIST => (device, 804),
            CMD_ENGINES => (subdevice, kernel_ce::ENGINES_BYTES),
            _ => panic!("unknown control {cmd:#x}"),
        };
        let mut params = std::vec![0xa5; size];
        let mut expected = params.clone();
        for (index, value) in words.enumerate() {
            expected[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        let mut request = [0; 32];
        request[..4].copy_from_slice(&client.to_le_bytes());
        request[4..8].copy_from_slice(&handle.to_le_bytes());
        request[8..12].copy_from_slice(&cmd.to_le_bytes());
        request[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        request[24..28].copy_from_slice(&(size as u32).to_le_bytes());
        let (err, top) = escape_call(&mut node, &call, &request, &mut params);
        assert_eq!((err, word(&top, 28)), (0, 0));
        assert_eq!(params, expected, "RM control {cmd:#x}");
    }
}

#[test]
fn rm_control_watchdog_perf_util_and_gpu_cache_info() {
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    // Kernel caller: this test covers the handlers. Some controls are PRIVILEGED or
    // kernel-only (BUS_SET_KBIF_PCIE_GEN, NVLINK_SET_*); the user policy has its own tests.
    let who = Caller {
        owner: super::server::KERNEL_MODESET_OWNER,
        ..caller(0, true, 1)
    };
    let client = root(&mut node, &who);
    let block = device_block(client);
    let (res, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
    assert_eq!(res, 0);
    let (res, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(res, 0);

    let ctrl = |node: &mut Node, cmd: u32, params: &mut Vec<u8>| -> u32 {
        let mut req = [0u8; 0x20];
        req[0..4].copy_from_slice(&client.to_le_bytes());
        req[4..8].copy_from_slice(&subdevice.to_le_bytes());
        req[8..12].copy_from_slice(&cmd.to_le_bytes());
        let ptr: u64 = if params.is_empty() { 0 } else { 0x1000 };
        req[16..24].copy_from_slice(&ptr.to_le_bytes());
        req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let (rc, top) = escape_call(node, &call, &req, params);
        assert_eq!(rc, 0);
        word(&top, 28)
    };

    // 1. CMD_RC_GET_WATCHDOG_INFO (0x20802209): default flags=0 -> out=0.
    let mut wd = std::vec![0xffu8; 4];
    assert_eq!(ctrl(&mut node, CMD_RC_GET_WATCHDOG_INFO, &mut wd), 0);
    assert_eq!(word(&wd, 0), 0);

    // 2. CMD_FB_GET_GPU_CACHE_INFO (0x20801315): L2 enabled (1), bypass disabled (0).
    let mut cache = std::vec![0xffu8; 16];
    assert_eq!(ctrl(&mut node, CMD_FB_GET_GPU_CACHE_INFO, &mut cache), 0);
    assert_eq!(word(&cache, 0), 0);
    assert_eq!(word(&cache, 4), 1);
    assert_eq!(word(&cache, 8), 0);
    assert_eq!(word(&cache, 12), 0);

    // 3. CMD_PERF_GET_UTILIZATION (0x20802069): domain 1 (GPU) & 2 (FB) OK, domain 99 NOT_SUPPORTED.
    let mut util = std::vec![0u8; 8];
    util[0..4].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_UTILIZATION, &mut util), 0);
    assert_eq!(word(&util, 4), 0);

    util[0..4].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_UTILIZATION, &mut util), 0);
    assert_eq!(word(&util, 4), 0);

    util[0..4].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_PERF_GET_UTILIZATION, &mut util),
        status::NOT_SUPPORTED.0
    );

    // 4. CMD_ECC_GET_CLIENT_EXPOSED_COUNTERS_INFO (0x20803404, _nv057612rm): 2 bytes.
    let mut ecc = std::vec![0xffu8; 2];
    assert_eq!(
        ctrl(
            &mut node,
            CMD_ECC_GET_CLIENT_EXPOSED_COUNTERS_INFO,
            &mut ecc
        ),
        0
    );
    assert_eq!(ecc, [1, 0]);

    // 5. CMD_GPU_GET_ID (0x20800142, _nv057815rm): 4-byte GPU ID.
    let mut gpu_id = std::vec![0xffu8; 4];
    assert_eq!(ctrl(&mut node, CMD_GPU_GET_ID, &mut gpu_id), 0);
    assert_eq!(word(&gpu_id, 0), v100(0).card.gpu_id);

    // 6. CMD_GPU_GET_SUBDEVICE_MASK (0x20800118, _nv057841rm): single subdevice -> 1.
    let mut mask = std::vec![0u8; 4];
    assert_eq!(ctrl(&mut node, CMD_GPU_GET_SUBDEVICE_MASK, &mut mask), 0);
    assert_eq!(word(&mask, 0), 1);

    // 7. CMD_GPU_GET_COMPUTE_MODE_RESERVATION_STATE (0x20800128, _nv057880rm): idle -> 1.
    let mut cmode = std::vec![0u8; 4];
    assert_eq!(
        ctrl(
            &mut node,
            CMD_GPU_GET_COMPUTE_MODE_RESERVATION_STATE,
            &mut cmode
        ),
        0
    );
    assert_eq!(word(&cmode, 0), 1);

    // 8. CMD_RC_GET_WATCHDOG_TIMEOUT (0x20802205, _nv058613rm): RC recovery enabled (1).
    let mut rc_to = std::vec![0u8; 4];
    assert_eq!(ctrl(&mut node, CMD_RC_GET_WATCHDOG_TIMEOUT, &mut rc_to), 0);
    assert_eq!(word(&rc_to, 0), 1);

    // 9. CMD_RC_DISABLE_WATCHDOG (0x2080220a) / CMD_RC_ENABLE_WATCHDOG (0x2080220b) /
    //    CMD_RC_RESET_COUNTER (0x20802207).
    let mut empty = std::vec![];
    assert_eq!(ctrl(&mut node, CMD_RC_DISABLE_WATCHDOG, &mut empty), 0);
    assert_eq!(ctrl(&mut node, CMD_RC_GET_WATCHDOG_INFO, &mut wd), 0);
    assert_eq!(word(&wd, 0), 1); // FLAG_DISABLED -> bit 0 set in GET_WATCHDOG_INFO
                                 // Enabling while disabled returns STATE_IN_USE (0x3e) until released.
    assert_eq!(
        ctrl(&mut node, CMD_RC_ENABLE_WATCHDOG, &mut empty),
        status::STATE_IN_USE.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_RC_RELEASE_WATCHDOG_REQUESTS, &mut empty),
        0
    );
    assert_eq!(ctrl(&mut node, CMD_RC_ENABLE_WATCHDOG, &mut empty), 0);
    assert_eq!(ctrl(&mut node, CMD_RC_RESET_COUNTER, &mut empty), 0);

    // 10. CMD_GPU_QUERY_SW_STATE_PERSISTENCE (0x800288, _nv022215rm) &
    //     CMD_GPU_MODIFY_SW_STATE_PERSISTENCE (0x800287, _nv022214rm) on Device handle.
    let dev_ctrl = |node: &mut Node, cmd: u32, params: &mut Vec<u8>| -> u32 {
        let mut req = [0u8; 0x20];
        req[0..4].copy_from_slice(&client.to_le_bytes());
        req[4..8].copy_from_slice(&device.to_le_bytes());
        req[8..12].copy_from_slice(&cmd.to_le_bytes());
        let ptr: u64 = if params.is_empty() { 0 } else { 0x1000 };
        req[16..24].copy_from_slice(&ptr.to_le_bytes());
        req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let (rc, top) = escape_call(node, &call, &req, params);
        assert_eq!(rc, 0);
        word(&top, 28)
    };
    let mut persist = std::vec![0xffu8; 4];
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_QUERY_SW_STATE_PERSISTENCE, &mut persist),
        0
    );
    assert_eq!(word(&persist, 0), 1); // disabled by default
    persist.copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_MODIFY_SW_STATE_PERSISTENCE, &mut persist),
        0
    );
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_QUERY_SW_STATE_PERSISTENCE, &mut persist),
        0
    );
    assert_eq!(word(&persist, 0), 0); // enabled
    persist.copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_MODIFY_SW_STATE_PERSISTENCE, &mut persist),
        status::INVALID_ARGUMENT.0
    );

    // 11. CMD_GPU_SET_COMPUTE_PROHIBITED (0x20800143, _nv057903rm) &
    //     CMD_GPU_GET_COMPUTE_PROHIBITED (0x20800144, _nv057811rm).
    let mut cproh = std::vec![0u8; 4];
    assert_eq!(
        ctrl(&mut node, CMD_GPU_GET_COMPUTE_PROHIBITED, &mut cproh),
        0
    );
    assert_eq!(word(&cproh, 0), 2); // disabled by default
    cproh.copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_GPU_SET_COMPUTE_PROHIBITED, &mut cproh),
        0
    );
    assert_eq!(
        ctrl(&mut node, CMD_GPU_GET_COMPUTE_PROHIBITED, &mut cproh),
        0
    );
    assert_eq!(word(&cproh, 0), 1); // enabled
    cproh.copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_GPU_SET_COMPUTE_PROHIBITED, &mut cproh),
        0
    );
    assert_eq!(
        ctrl(&mut node, CMD_GPU_GET_COMPUTE_PROHIBITED, &mut cproh),
        0
    );
    assert_eq!(word(&cproh, 0), 2); // disabled again
    cproh.copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_GPU_SET_COMPUTE_PROHIBITED, &mut cproh),
        status::INVALID_ARGUMENT.0
    );

    // 12. CMD_GPU_GET_FERMI_GPC_INFO (0x20800137, _nv057803rm) &
    //     CMD_GPU_GET_FERMI_TPC_INFO (0x20800138, _nv057805rm).
    let mut gpc_info = std::vec![0u8; 4];
    assert_eq!(
        ctrl(&mut node, CMD_GPU_GET_FERMI_GPC_INFO, &mut gpc_info),
        status::NOT_SUPPORTED.0
    );
    let mut tpc_info = std::vec![0u8; 8];
    assert_eq!(
        ctrl(&mut node, CMD_GPU_GET_FERMI_TPC_INFO, &mut tpc_info),
        status::NOT_SUPPORTED.0
    );

    // 13. CMD_SET_COMPUTE_MODE_RULES (0x20800130, _nv057895rm) -> QUERY (0x20800131),
    //     CMD_GPU_QUERY_GCX_PRESENT (0x2080013c, _nv057856rm),
    //     CMD_GPU_SET_FB_422 (0x2080014c, _nv057905rm).
    let mut set_rules = std::vec![0u8; 8];
    set_rules[0..4].copy_from_slice(&3u32.to_le_bytes()); // EXCLUSIVE_PROCESS
    assert_eq!(
        ctrl(&mut node, CMD_SET_COMPUTE_MODE_RULES, &mut set_rules),
        0
    );
    let mut q_rules = std::vec![0u8; 4];
    assert_eq!(
        ctrl(&mut node, CMD_QUERY_COMPUTE_MODE_RULES, &mut q_rules),
        0
    );
    assert_eq!(word(&q_rules, 0), 3);
    set_rules[0..4].copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_SET_COMPUTE_MODE_RULES, &mut set_rules),
        status::INVALID_ARGUMENT.0
    );
    let mut gcx_q = std::vec![0u8; 4];
    assert_eq!(ctrl(&mut node, CMD_GPU_QUERY_GCX_PRESENT, &mut gcx_q), 0);
    let mut fb422 = std::vec![1u8; 1];
    assert_eq!(ctrl(&mut node, CMD_GPU_SET_FB_422, &mut fb422), 0);

    // 14. Device controls 0x800281 (_nv022212rm), 0x800282 (_nv022216rm),
    //     0x800283 (_nv022204rm), 0x800285 (_nv022220rm).
    let mut submasks = std::vec![0xffu8; 36];
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_GET_SUBDEVICE_MASKS, &mut submasks),
        0
    );
    assert_eq!(word(&submasks, 0), 1);
    assert_eq!(word(&submasks, 4), 1);
    assert_eq!(word(&submasks, 8), 0);
    let mut disp_owner = std::vec![0xffu8; 4];
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_GET_DISPLAY_OWNER, &mut disp_owner),
        0
    );
    assert_eq!(word(&disp_owner, 0), 0);
    disp_owner.copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_SET_DISPLAY_OWNER, &mut disp_owner),
        status::INVALID_ARGUMENT.0
    );
    disp_owner.copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_SET_DISPLAY_OWNER, &mut disp_owner),
        status::INVALID_STATE.0
    );
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_SET_VIDLINK, &mut disp_owner),
        status::INVALID_STATE.0
    );

    // 15. Controls 0x801308, 0x20801341, 0x20801706, 0x20801707, 0x2080170c, 0x2080182c (100th control).
    let mut zbc = std::vec![0u8; 4];
    zbc.copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(dev_ctrl(&mut node, CMD_FB_SET_ZBC_REFERENCED, &mut zbc), 0);
    zbc.copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(
        dev_ctrl(&mut node, CMD_FB_SET_ZBC_REFERENCED, &mut zbc),
        status::INVALID_ARGUMENT.0
    );
    let mut b1 = std::vec![1u8; 1];
    assert_eq!(ctrl(&mut node, CMD_FB_SET_MEMSYS_8C49, &mut b1), 0);
    assert_eq!(ctrl(&mut node, CMD_MC_SET_GMMU_200, &mut b1), 0);
    assert_eq!(
        ctrl(&mut node, CMD_BUS_SET_KBIF_PCIE_GEN, &mut b1),
        status::NOT_SUPPORTED.0
    );
    let mut pg_q = std::vec![0u8; 16];
    assert_eq!(
        ctrl(&mut node, CMD_MC_QUERY_POWERGATING_PARAMETER, &mut pg_q),
        status::NOT_SUPPORTED.0
    );
    let mut pg_s = std::vec![0u8; 24];
    assert_eq!(
        ctrl(&mut node, CMD_MC_SET_POWERGATING_PARAMETER, &mut pg_s),
        status::NOT_SUPPORTED.0
    );

    // 16. Controls 0x20800189, 0x20800183, 0x20800190, 0x20800192, 0x2080206e,
    //     0x2080a005, 0x2080a006, 0x2080a00e, 0x2080a00f (109 implemented controls).
    let mut fab = std::vec![0xffu8; 4];
    assert_eq!(ctrl(&mut node, CMD_GPU_GET_FABRIC_STATE, &mut fab), 0);
    assert_eq!(word(&fab, 0), 0);
    assert_eq!(
        ctrl(&mut node, CMD_GPU_SET_MIG_MODE, &mut fab),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_GPU_SET_VGPU_BAR1_P2P, &mut b1),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_GPU_SET_VGPU_BAR1_MODE, &mut fab),
        status::INVALID_STATE.0
    );
    let mut pdec = std::vec![0u8; 12];
    pdec[0..4].copy_from_slice(&4u32.to_le_bytes());
    pdec[4..8].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_PERF_GET_PERF_DECREASE_INFO, &mut pdec),
        0
    );
    assert_eq!(word(&pdec, 4), 0);
    pdec[0..4].copy_from_slice(&5u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_PERF_GET_PERF_DECREASE_INFO, &mut pdec),
        status::INVALID_ARGUMENT.0
    );
    let mut act = std::vec![0xffu8; 8];
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_ACTIVE_CLOCKING, &mut act), 0);
    assert_eq!(word(&act, 0), 0);
    assert_eq!(word(&act, 4), 1);
    act[0..4].copy_from_slice(&0u32.to_le_bytes());
    act[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_PERF_SET_ACTIVE_CLOCKING, &mut act), 0);
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_ACTIVE_CLOCKING, &mut act), 0);
    assert_eq!(word(&act, 4), 2);
    act[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_PERF_SET_ACTIVE_CLOCKING, &mut act), 0);
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_ACTIVE_CLOCKING, &mut act), 0);
    assert_eq!(word(&act, 4), 1);
    act[4..8].copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_PERF_SET_ACTIVE_CLOCKING, &mut act),
        status::INVALID_ARGUMENT.0
    );
    let mut aux = std::vec![0xffu8; 8];
    aux[0..4].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_PERF_SET_AUX_POWER_STATE, &mut aux),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(aux[4], 0);
    let mut aux_get = std::vec![0xffu8; 8];
    assert_eq!(
        ctrl(&mut node, CMD_PERF_GET_AUX_POWER_STATE, &mut aux_get),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(word(&aux_get, 0), 0);
    assert_eq!(aux_get[5], 0);

    // 17. Controls 0x20801234, 0x20801237, 0x20800139, 0x2080300c, 0x2080300e, 0x20803023, 0x2080303a (116 controls).
    let mut zc = std::vec![0u8; 8];
    assert_eq!(ctrl(&mut node, CMD_GR_ZCULL_MASK, &mut zc), 0);
    assert_eq!(word(&zc, 4), 0x7f);
    zc[0..4].copy_from_slice(&6u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_GR_ZCULL_MASK, &mut zc),
        status::INVALID_ARGUMENT.0
    );
    let mut pes = std::vec![0u8; 8];
    assert_eq!(ctrl(&mut node, CMD_GR_PES_MASK, &mut pes), 0);
    assert_eq!(word(&pes, 4), 0x7);
    assert_eq!(ctrl(&mut node, CMD_GPU_GET_FERMI_ZCULL_INFO, &mut pes), 0);
    assert_eq!(word(&pes, 4), 0x7);
    pes[0..4].copy_from_slice(&6u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_GR_PES_MASK, &mut pes),
        status::INVALID_ARGUMENT.0
    );
    let mut nvl = std::vec![0u8; 8];
    assert_eq!(ctrl(&mut node, CMD_NVLINK_SET_LINK_POWER, &mut nvl), 0);
    nvl[4..8].copy_from_slice(&0x55u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_NVLINK_GET_LINK_POWER, &mut nvl), 0);
    assert_eq!(word(&nvl, 4), 0);
    nvl[4] = 6;
    assert_eq!(ctrl(&mut node, CMD_NVLINK_SET_POWER_STATE, &mut nvl), 0);
    nvl[4] = 7;
    assert_eq!(
        ctrl(&mut node, CMD_NVLINK_SET_POWER_STATE, &mut nvl),
        status::NOT_SUPPORTED.0
    );
    nvl[0..4].copy_from_slice(&6u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_NVLINK_GET_LINK_POWER, &mut nvl),
        status::INVALID_ARGUMENT.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_NVLINK_SYNC_LINKS, &mut std::vec::Vec::new()),
        0
    );

    // 18. Controls 0x20802211, 0x20808163, 0x20808164, 0x20808165, 0x80028e, 0x800290, 0x800298 (123 controls).
    let mut rc_hist = std::vec![0u8; 8];
    rc_hist[0..4].copy_from_slice(&1u32.to_le_bytes());
    rc_hist[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_RC_SET_CLEAN_ERROR_HISTORY, &mut rc_hist),
        0
    );
    rc_hist[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_RC_SET_CLEAN_ERROR_HISTORY, &mut rc_hist),
        status::INVALID_ARGUMENT.0
    );
    let mut rlock = std::vec![0u8; 4];
    rlock.copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_GPU_ACQUIRE_RESOURCE_LOCK, &mut rlock),
        0
    );
    assert_eq!(
        ctrl(&mut node, CMD_GPU_ACQUIRE_RESOURCE_LOCK, &mut rlock),
        0x69
    );
    assert_eq!(
        ctrl(&mut node, CMD_GPU_RELEASE_RESOURCE_LOCK, &mut rlock),
        0
    );
    assert_eq!(
        ctrl(&mut node, CMD_GPU_ACQUIRE_RESOURCE_LOCK, &mut rlock),
        0
    );
    rlock.copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_GPU_ACQUIRE_RESOURCE_LOCK, &mut rlock),
        status::INVALID_ARGUMENT.0
    );
    let mut b_6d65 = std::vec![0xffu8; 1];
    assert_eq!(ctrl(&mut node, CMD_GPU_GET_BYTE_6D65, &mut b_6d65), 0);
    assert_eq!(b_6d65[0], 0);
    let mut b_541d = std::vec![0xffu8; 1];
    assert_eq!(dev_ctrl(&mut node, CMD_GPU_GET_BYTE_541D, &mut b_541d), 0);
    assert_eq!(b_541d[0], 0);
    assert_eq!(
        dev_ctrl(
            &mut node,
            CMD_GPU_SYNC_DISPLAY_OWNER,
            &mut std::vec::Vec::new()
        ),
        0
    );
    let mut b_96a = std::vec![0xffu8; 8];
    assert_eq!(dev_ctrl(&mut node, CMD_GPU_GET_BYTE_96A, &mut b_96a), 0);
    assert_eq!(b_96a[0], 0);

    // 19. Controls 0x208081ea, 0x20800167, 0x208001b2, 0x208001e4, 0x20801817, 0x20803086, 0x20803087, 0x2080a02a (131 controls).
    let mut vbm = std::vec![0u8; 4];
    assert_eq!(
        ctrl(&mut node, CMD_GPU_GET_VIRT_BAREMETAL_MODE, &mut vbm),
        0
    );
    assert_eq!(word(&vbm, 0), 1);
    assert_eq!(
        ctrl(&mut node, CMD_GPU_NOOP_0167, &mut std::vec::Vec::new()),
        0
    );
    let mut q_b2 = std::vec![0u8; 4];
    assert_eq!(ctrl(&mut node, CMD_GPU_QUERY_STATE_01B2, &mut q_b2), 0xf);
    let mut u_e4 = std::vec![0u8; 1];
    assert_eq!(
        ctrl(&mut node, CMD_GPU_UNSUPPORTED_01E4, &mut u_e4),
        status::NOT_SUPPORTED.0
    );
    let mut bif_f = std::vec![0xffu8; 12];
    assert_eq!(
        ctrl(&mut node, CMD_BUS_GET_BIF_CHIPSET_FLAGS, &mut bif_f),
        0
    );
    assert_eq!((bif_f[0], bif_f[1]), (0, 0));
    let mut nvl_mig = std::vec![0u8; 1];
    assert_eq!(
        ctrl(&mut node, CMD_NVLINK_SET_MIG_FABRIC, &mut nvl_mig),
        status::NOT_SUPPORTED.0
    );
    let mut nvl_1660 = std::vec![0xffu8; 1];
    assert_eq!(ctrl(&mut node, CMD_NVLINK_GET_BYTE_1660, &mut nvl_1660), 0);
    assert_eq!(nvl_1660[0], 0);
    let mut perf_88221 = std::vec![0xffu8; 1];
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_BYTE_88221, &mut perf_88221), 0);
    assert_eq!(perf_88221[0], 0);

    // 20. Controls 0x20802212, 0x20809065, 0x2080a02b, 0x2080a02f, 0x2080a030, 0x2080a03a, 0x2080a06c (138 controls).
    let mut rc_get = std::vec![0u8; 8];
    assert_eq!(
        ctrl(&mut node, CMD_RC_GET_CLEAN_ERROR_HISTORY, &mut rc_get),
        0
    );
    assert_eq!((word(&rc_get, 0), word(&rc_get, 4)), (1, 1));
    let mut clk65 = std::vec![0u8; 4];
    assert_eq!(
        ctrl(&mut node, CMD_CLK_SET_PUBLIC_DOMAIN_65, &mut clk65),
        status::INVALID_ARGUMENT.0
    );
    clk65.copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_CLK_SET_PUBLIC_DOMAIN_65, &mut clk65), 0);
    let mut b1 = std::vec![0xffu8; 1];
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_BYTE_88222, &mut b1), 0);
    assert_eq!(b1[0], 0);
    b1[0] = 0xff;
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_BYTE_353, &mut b1), 0);
    assert_eq!(b1[0], 1);
    let mut f337 = std::vec![0xffu8; 4];
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_FLAG_337, &mut f337), 0);
    assert_eq!(word(&f337, 0), 0);
    assert_eq!(
        ctrl(&mut node, CMD_PERF_SET_BYTE_88223, &mut b1),
        status::NOT_SUPPORTED.0
    );
    b1[0] = 0xff;
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_BYTE_8DA2C, &mut b1), 0);
    assert_eq!(b1[0], 0);

    // 21. Controls 0x20803092, 0x20809038/9039, 0x2080a053/a054/a05e/a063/a06e/a06f/a074/a085/a08c (150 controls).
    b1[0] = 1;
    assert_eq!(ctrl(&mut node, CMD_NVLINK_SET_BYTE_30678, &mut b1), 0);
    let mut w4 = std::vec![0u8; 4];
    assert_eq!(
        ctrl(&mut node, CMD_CLK_GET_FLAG_7F6, &mut w4),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_CLK_SET_FLAG_7F6, &mut w4),
        status::NOT_SUPPORTED.0
    );
    let mut w8 = std::vec![0xffu8; 8];
    assert_eq!(
        ctrl(&mut node, CMD_PERF_SET_FLAG_340, &mut w8),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_FLAG_33B, &mut w8), 0);
    assert_eq!(word(&w8, 4), 1);
    w8.fill(0xff);
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_COUNTERS_88210, &mut w8), 0);
    assert_eq!((word(&w8, 0), word(&w8, 4)), (0, 0));
    w8.fill(0xff);
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_WORD_1B70, &mut w8), 0);
    assert_eq!((word(&w8, 0), word(&w8, 4)), (0, 0));
    b1[0] = 0xff;
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_BYTE_378, &mut b1), 0);
    assert_eq!(b1[0], 0);
    assert_eq!(
        ctrl(&mut node, CMD_PERF_GET_FLAG_378, &mut w4),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_PERF_SET_FLAG_881F0, &mut b1),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_PERF_SET_BYTE_8F208, &mut b1),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_PERF_QUERY_357, &mut w4),
        status::NOT_SUPPORTED.0
    );
    // 22. Controls 0x2080a031 (stateful paired with 0x2080a030) and 0x20803041 (152 controls).
    let mut s337 = std::vec![0u8; 8];
    s337[0..4].copy_from_slice(&0x1234_0000u32.to_le_bytes());
    s337[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_PERF_SET_FLAG_337, &mut s337),
        status::INVALID_ARGUMENT.0
    );
    s337[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_PERF_SET_FLAG_337, &mut s337), 0);
    assert_eq!(word(&s337, 0), 0x1234_0000);
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_FLAG_337, &mut f337), 0);
    assert_eq!(word(&f337, 0), 1);
    s337[4..8].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_PERF_SET_FLAG_337, &mut s337), 0);
    assert_eq!(word(&s337, 0), 0x1234_0001);
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_FLAG_337, &mut f337), 0);
    assert_eq!(word(&f337, 0), 0);
    assert_eq!(
        ctrl(&mut node, CMD_NVLINK_GET_BYTE_30540, &mut w8),
        status::NOT_SUPPORTED.0
    );
    // 23. Controls 0x2080a08d/a08e/a0a0/a0ba/a0bb/a0f4 (158 controls).
    assert_eq!(
        ctrl(&mut node, CMD_PERF_SET_357, &mut w8),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_PERF_GET_357_BYTE, &mut b1),
        status::NOT_SUPPORTED.0
    );
    w8.fill(0xff);
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_WORDS_1B98, &mut w8), 0);
    assert_eq!((word(&w8, 0), word(&w8, 4)), (0, 0));
    b1[0] = 0x55;
    assert_eq!(ctrl(&mut node, CMD_PERF_NOOP_A0BA, &mut b1), 0);
    assert_eq!(b1[0], 0x55);
    b1[0] = 0xff;
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_CLK_BYTE_179, &mut b1), 0);
    assert_eq!(b1[0], 0);
    let mut b6 = std::vec![0xaa; 6];
    assert_eq!(
        ctrl(&mut node, CMD_PERF_GET_BYTE_88226, &mut b6),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(b6, [0x00, 0xaa, 0xff, 0x00, 0xff, 0x00]);
    assert_eq!(
        ctrl(&mut node, CMD_VGPU_UNSUPPORTED_4002, &mut w4),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_VGPU_UNSUPPORTED_4008, &mut w4),
        status::NOT_SUPPORTED.0
    );
}

#[test]
fn hardware_fuse_sha1_uuid_matches_gv100_b3_silicon() {
    // Exact fuses recorded from physical Tesla V100 0000:b3:00.0 (target/trace/b3-bar0.txt)
    // and verified against stock nvidia.ko cuDeviceGetUuid inside VFIO VM.
    let uuid = compute_gpu_uuid_from_fuses(
        0x1,         // 0x2125c OPT_VENDOR_CODE
        0x19,        // 0x21260 OPT_FAB_CODE
        0x1172_1089, // 0x21264 OPT_LOT_CODE_0
        0x0,         // 0x21268 OPT_LOT_CODE_1
        0x12,        // 0x2126c OPT_WAFER_ID
        0x1fd,       // 0x21270 OPT_X_COORDINATE
        0x3,         // 0x21274 OPT_Y_COORDINATE
        0x1400_00a1, // 0x00000 PMC_BOOT_0
        0x140a_1000, // 0x00a00 PMC_BOOT_42
    );
    assert_eq!(
        uuid,
        [
            0xe0, 0x25, 0x06, 0xf1, 0x56, 0x52, 0x85, 0xf5, 0x99, 0x9e, 0x65, 0xc8, 0xe8, 0xde,
            0xe0, 0x30
        ]
    );
}

#[test]
fn try_compute_gpu_uuid_from_fuses_rejects_failed_or_sentinel_reads() {
    let healthy = |off: u64| -> Option<u32> {
        Some(match off {
            0x2_125c => 0x1,
            0x2_1260 => 0x19,
            0x2_1264 => 0x1172_1089,
            0x2_1268 => 0x0,
            0x2_126c => 0x12,
            0x2_1270 => 0x1fd,
            0x2_1274 => 0x3,
            0x0 => 0x1400_00a1,
            0xa00 => 0x140a_1000,
            _ => return None,
        })
    };
    assert_eq!(
        try_compute_gpu_uuid_from_fuses(healthy),
        Some([
            0xe0, 0x25, 0x06, 0xf1, 0x56, 0x52, 0x85, 0xf5, 0x99, 0x9e, 0x65, 0xc8, 0xe8, 0xde,
            0xe0, 0x30
        ])
    );
    // Any failed fuse read must return None so facts.uuid stays zeroed for fallback.
    assert_eq!(
        try_compute_gpu_uuid_from_fuses(|off| if off == 0x2_1264 { None } else { healthy(off) }),
        None
    );
    // Any 0xbad-prefixed PRI error word must be rejected.
    assert_eq!(
        try_compute_gpu_uuid_from_fuses(|off| {
            if off == 0x2_126c {
                Some(0xbadf_5040)
            } else {
                healthy(off)
            }
        }),
        None
    );
    // Bus-loss 0xffff_ffff must also be rejected.
    assert_eq!(
        try_compute_gpu_uuid_from_fuses(|off| {
            if off == 0x0 {
                Some(u32::MAX)
            } else {
                healthy(off)
            }
        }),
        None
    );
}

#[test]
fn gpu_info_compression_backing_copy_type_follows_the_gpu_and_memory_manager() {
    for mut gpu in [
        Gp100Subdevice::with_chip(0x1400_00a1, 0x1db5_10de),
        Gp100Subdevice::new(),
    ] {
        if gpu.facts().is_gp100() {
            gpu.facts().gp100_pdi = Some(0x4567_89ab_cdef);
        }
        // R580 and the R620-on-R580 resized control both use the local handler.
        for len in [564, 588] {
            // The R620 Vulkan client requests just the backing copy type.
            let mut query = std::vec![0u8; len];
            query[..4].copy_from_slice(&1u32.to_le_bytes());
            query[4..8].copy_from_slice(&0x45u32.to_le_bytes());
            query[8..12].fill(0xa5);
            assert_eq!(
                gpu.control(CMD_GPU_INFO_V2, &mut query),
                status::OK.0,
                "len={len}"
            );
            assert_eq!(word(&query, 8), 0);

            for (virtual_gpu, virtual_copy, expected) in [
                (false, true, 1),
                (true, false, 1),
                (true, true, 1),
                (false, false, 0),
            ] {
                gpu.facts().props.is_virtual = virtual_gpu;
                gpu.facts().props.use_virtual_copy_on_suspend = virtual_copy;
                query[..4].copy_from_slice(&3u32.to_le_bytes());
                query[12..16].copy_from_slice(&0x3bu32.to_le_bytes());
                query[20..24].copy_from_slice(&0x8000_0045u32.to_le_bytes());
                assert_eq!(
                    gpu.control(CMD_GPU_INFO_V2, &mut query),
                    status::OK.0,
                    "len={len}"
                );
                assert_eq!(word(&query, 8), expected);
                assert_eq!(word(&query, 16), 0);
                assert_eq!(word(&query, 20), 0x8000_0045);
                assert_eq!(word(&query, 24), expected);
            }
        }
        let mut unknown = std::vec![0u8; 564];
        unknown[..4].copy_from_slice(&1u32.to_le_bytes());
        unknown[4..8].copy_from_slice(&0x46u32.to_le_bytes());
        assert_eq!(
            gpu.control(CMD_GPU_INFO_V2, &mut unknown),
            status::INVALID_ARGUMENT.0
        );
    }
}

/// `0x20800102` indices 0x23/0x24 (GPU PDI) on a Tesla P100 PCIe 16 GB: stock 580.178.04 prints
/// the value of BAR0 0x21358 (low 16 bits) and 0x21344 [O]. Without the words, and on every
/// other board and chip, the answer stays the first six bytes of the GPU UUID.
#[test]
fn gp100_pdi_comes_from_the_fuse_words_other_chips_unchanged() {
    // Made-up fuse words.
    assert_eq!(
        gp100_pdi_from_fuses(0x89ab_cdef, 0x0000_4567),
        Some(0x4567_89ab_cdef)
    );
    assert_eq!(gp100_pdi_from_fuses(0xbadf_1100, 0x0000_4567), None);
    assert_eq!(gp100_pdi_from_fuses(0x89ab_cdef, u32::MAX), None);
    assert_eq!(gp100_pdi_from_fuses(0x89ab_cdef, 0x0001_4567), None);
    let info = |sub: &mut Gp100Subdevice| {
        let mut params = std::vec![0u8; 564];
        params[0..4].copy_from_slice(&2u32.to_le_bytes());
        params[4..8].copy_from_slice(&0x23u32.to_le_bytes());
        params[12..16].copy_from_slice(&0x24u32.to_le_bytes());
        assert_eq!(sub.control(0x2080_0102, &mut params), status::OK.0);
        params
    };
    let uuid = [
        0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 1, 2, 3, 4, 5, 6, 7, 8,
    ];
    let mut p100 = Gp100Subdevice::new();
    p100.facts().uuid = uuid;
    let before = info(&mut p100);
    assert_eq!((word(&before, 8), word(&before, 16)), (0x7654_3210, 0xba98));
    p100.facts().gp100_pdi = Some(0x4567_89ab_cdef);
    let after = info(&mut p100);
    assert_eq!((word(&after, 8), word(&after, 16)), (0x89ab_cdef, 0x4567));
    p100.facts().gp100_pdi = None;
    assert_eq!(info(&mut p100), before);
    // The 12 GB P100 board, GV100, GP102 and GP104 keep their bytes even with a PDI in their
    // facts.
    for (boot0, pci) in [
        (0x1300_00a1, 0x15f7_10de),
        (0x1400_00a1, 0x1db5_10de),
        (0x1320_00a1, 0x1b06_10de),
        (0x1340_00a1, 0x1b80_10de),
    ] {
        let mut other = Gp100Subdevice::with_chip(boot0, pci);
        other.facts().uuid = uuid;
        let before = info(&mut other);
        other.facts().gp100_pdi = Some(0x4567_89ab_cdef);
        assert_eq!(info(&mut other), before, "boot0 {boot0:#x}");
    }
}

#[test]
fn nv50_p2p_alloc_and_free_matches_nv049876rm() {
    use crate::rmapi::client::UserWrites;
    use crate::rmapi::escape;
    use crate::rmapi::node::{Call, ControlNode};
    use crate::rmapi::server::Caller;
    use crate::rmapi::system::Gpu;
    use nv_rs_abi::{CardInfo, PciInfo};

    let mut node = ControlNode::<8, 64>::new();
    for (minor, bus) in [(0u32, 0x1au8), (1u32, 0x1bu8)] {
        let gpu_id = u32::from(bus) << 8;
        let card = CardInfo {
            valid: 0,
            pci_info: PciInfo {
                domain: 0,
                bus,
                slot: 0,
                function: 0,
                vendor_id: 0x10de,
                device_id: 0x1db5,
            },
            gpu_id,
            interrupt_line: 0,
            reg_address: 0,
            reg_size: 0,
            fb_address: 0x100_0000_0000 + u64::from(minor) * 0x10_0000_0000,
            fb_size: 0x8_0000_0000,
            minor_number: minor,
            dev_name: [0; 10],
        };
        node.gpus
            .add(Gpu {
                card,
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0, 0xa1)),
                opens: 0,
            })
            .unwrap();
        node.gpu_open(minor).unwrap();
    }

    let call = |esc: u32| Call {
        caller: Caller {
            owner: 1,
            pid: 1,
            admin: false,
            gpu_access: 0b11,
            pinned: false,
        },
        escape: esc,
        control_node: true,
    };
    let alloc = |node: &mut ControlNode<8, 64>,
                 root: u32,
                 parent: u32,
                 new: u32,
                 class: u32,
                 params: &mut [u8]|
     -> (u32, u32) {
        let mut top = [0u8; 0x30];
        top[0..4].copy_from_slice(&root.to_le_bytes());
        top[4..8].copy_from_slice(&parent.to_le_bytes());
        top[8..12].copy_from_slice(&new.to_le_bytes());
        top[12..16].copy_from_slice(&class.to_le_bytes());
        let ptr_val: u64 = if params.is_empty() { 0 } else { 0x1000 };
        top[16..24].copy_from_slice(&ptr_val.to_le_bytes());
        let mut writes = UserWrites::default();
        assert_eq!(
            node.execute(&call(escape::RM_ALLOC), &mut top, params, &mut writes),
            0
        );
        (
            u32::from_le_bytes(top[40..44].try_into().unwrap()),
            u32::from_le_bytes(top[8..12].try_into().unwrap()),
        )
    };
    let free = |node: &mut ControlNode<8, 64>, root: u32, parent: u32, obj: u32| -> u32 {
        let mut top = [0u8; 0x10];
        top[0..4].copy_from_slice(&root.to_le_bytes());
        top[4..8].copy_from_slice(&parent.to_le_bytes());
        top[8..12].copy_from_slice(&obj.to_le_bytes());
        let mut writes = UserWrites::default();
        assert_eq!(
            node.execute(&call(escape::RM_FREE), &mut top, &mut [], &mut writes),
            0
        );
        u32::from_le_bytes(top[12..16].try_into().unwrap())
    };

    // Allocate root client, two devices, and two subdevices.
    let (st, client) = alloc(&mut node, 0, 0, 0, 0x41, &mut [0u8; 4]);
    assert_eq!(st, 0);
    let mut dev0 = [0u8; 56];
    dev0[0..4].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        alloc(&mut node, client, client, 0xd0, CLASS_DEVICE, &mut dev0).0,
        0
    );
    let mut dev1 = [0u8; 56];
    dev1[0..4].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        alloc(&mut node, client, client, 0xd1, CLASS_DEVICE, &mut dev1).0,
        0
    );
    assert_eq!(
        alloc(
            &mut node,
            client,
            0xd0,
            0x50,
            CLASS_SUBDEVICE,
            &mut [0u8; 4]
        )
        .0,
        0
    );
    assert_eq!(
        alloc(
            &mut node,
            client,
            0xd1,
            0x51,
            CLASS_SUBDEVICE,
            &mut [0u8; 4]
        )
        .0,
        0
    );

    // Invalid subdevice handle -> INVALID_ARGUMENT (0x1f).
    let mut bad_sub = [0u8; 72];
    bad_sub[0..4].copy_from_slice(&0x50u32.to_le_bytes());
    bad_sub[4..8].copy_from_slice(&0x999u32.to_le_bytes());
    assert_eq!(
        alloc(&mut node, client, client, 0x5000, CLASS_P2P, &mut bad_sub).0,
        status::INVALID_ARGUMENT.0
    );

    // Non-power-of-two peerIdMask -> INVALID_ARGUMENT (0x1f).
    let mut bad_mask = [0u8; 72];
    bad_mask[0..4].copy_from_slice(&0x50u32.to_le_bytes());
    bad_mask[4..8].copy_from_slice(&0x51u32.to_le_bytes());
    bad_mask[8..12].copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(
        alloc(&mut node, client, client, 0x5000, CLASS_P2P, &mut bad_mask).0,
        status::INVALID_ARGUMENT.0
    );

    // Valid NV50_P2P alloc across GPU 0 and GPU 1 -> OK + output words initialized.
    let mut p2p = [0u8; 72];
    p2p[0..4].copy_from_slice(&0x50u32.to_le_bytes());
    p2p[4..8].copy_from_slice(&0x51u32.to_le_bytes());
    assert_eq!(
        alloc(&mut node, client, client, 0x5001, CLASS_P2P, &mut p2p).0,
        0
    );
    assert_eq!(
        u32::from_le_bytes(p2p[40..44].try_into().unwrap()),
        u32::MAX
    );
    assert_eq!(
        u32::from_le_bytes(p2p[56..60].try_into().unwrap()),
        u32::MAX
    );

    // Duplicate pair (even reversed) on same client -> INVALID_ARGUMENT (0x1f).
    let mut rev = [0u8; 72];
    rev[0..4].copy_from_slice(&0x51u32.to_le_bytes());
    rev[4..8].copy_from_slice(&0x50u32.to_le_bytes());
    assert_eq!(
        alloc(&mut node, client, client, 0x5002, CLASS_P2P, &mut rev).0,
        status::INVALID_ARGUMENT.0
    );

    // Free and re-allocate succeeds.
    assert_eq!(free(&mut node, client, client, 0x5001), 0);
    assert_eq!(
        alloc(&mut node, client, client, 0x5002, CLASS_P2P, &mut rev).0,
        0
    );

    // When either GPU sits behind a translating IOMMU (or force_p2p == 0) with no
    // reciprocal NVLink, NV50_P2P allocation fails with NOT_SUPPORTED instead of
    // programming raw-BAR PCIe mailbox addresses.
    assert_eq!(free(&mut node, client, client, 0x5002), 0);
    let gpu1_id = crate::inventory::CardInventory::card(&node.gpus, 1)
        .unwrap()
        .info
        .gpu_id;
    node.gpus.set_translating_iommu(gpu1_id, true);
    assert_eq!(
        alloc(&mut node, client, client, 0x5003, CLASS_P2P, &mut rev).0,
        status::NOT_SUPPORTED.0
    );
    node.gpus.set_translating_iommu(gpu1_id, false);
    node.gpus.force_p2p = 0;
    assert_eq!(
        alloc(&mut node, client, client, 0x5004, CLASS_P2P, &mut rev).0,
        status::NOT_SUPPORTED.0
    );
}

#[test]
fn attach_temperature_comes_from_the_chips_die_sensor() {
    use super::node::{attach_register_optional, ATTACH_REGISTERS, ATTACH_TEMPERATURE};
    use crate::gpu::thermal_power::{DieSensor, I2CS_SENSOR};
    let open = |boot: u32| {
        let mut node = Box::new(Node::new());
        let mut gpu = v100(0);
        gpu.facts = Some(GpuFacts::new(boot, 0x1380_10de, 0x10de, 0xa2));
        node.gpus.add(gpu).unwrap();
        node.gpu_open(0).unwrap();
        node
    };
    // Each chip reads one sensor register, the one stock reads; every other entry is the list's.
    for (boot, sensor) in [
        (0x1170_00a2, DieSensor::Single.register()), // GM107: 0x200f8
        (0x1340_00a1, DieSensor::Indexed.register()), // GP104: 0x20460
        (0x1400_00a1, I2CS_SENSOR),                  // GV100: 0x20400 as before
    ] {
        let node = open(boot);
        let read: Vec<u32> = (0..ATTACH_REGISTERS.len())
            .map(|index| node.gpu_attach_register(0, index).unwrap())
            .collect();
        for (index, &register) in read.iter().enumerate() {
            let expected = if index == ATTACH_TEMPERATURE {
                sensor
            } else {
                ATTACH_REGISTERS[index]
            };
            assert_eq!(register, expected, "{boot:#x} index {index}");
        }
        let sensors = [
            I2CS_SENSOR,
            DieSensor::Single.register(),
            DieSensor::Indexed.register(),
        ];
        assert_eq!(read.iter().filter(|r| sensors.contains(r)).count(), 1);
        assert_eq!(node.gpu_attach_register(0, ATTACH_REGISTERS.len()), None);
        assert_eq!(node.gpu_attach_register(1, 0), None);
    }
    let attach = |boot: u32, word: u32| {
        let mut node = open(boot);
        node.gpus.facts_mut(0xb300).unwrap().temp_celsius = 40;
        let mut values = [0xbadf_5040; ATTACH_REGISTERS.len()];
        values[ATTACH_TEMPERATURE] = word;
        node.gpu_attach_registers(0, &values).unwrap();
        node.gpus.facts(0xb300).unwrap().temp_celsius
    };
    // [O] GTX 750 Ti: stock read 0x200f8 = 0x20001bf0 (27.94 C); rounded down.
    assert_eq!(attach(0x1170_00a2, 0x2000_1bf0), 27, "GM107: 0x200f8");
    assert_eq!(attach(0x1340_00a1, 0x2000_1f08), 31, "GP104: 0x20460");
    assert_eq!(attach(0x1400_00a1, 0x1d), 29, "GV100: 0x20400");
    // No reading (a failed read is all ones, [O] GM107 0x20460 is 0xbadf5040, bits 30:29
    // clear) is unknown (0), not the earlier value and not a low temperature.
    assert_eq!(attach(0x1170_00a2, u32::MAX), 0);
    assert_eq!(attach(0x1170_00a2, 0xbadf_5040), 0);
    assert_eq!(attach(0x1170_00a2, 0x0000_1f08), 0);
    assert_eq!(attach(0x1400_00a1, 0), 0);
    // Only a failed temperature read leaves the rest of the snapshot publishable.
    for index in 0..ATTACH_REGISTERS.len() {
        assert_eq!(attach_register_optional(index), index == ATTACH_TEMPERATURE);
    }
    assert_eq!(ATTACH_REGISTERS[ATTACH_TEMPERATURE], I2CS_SENSOR);
}

#[test]
fn p100_pcie_gr_topology_uses_fuse_status() {
    let discover = |disabled_gpcs, disabled_tpcs: [u32; 6]| {
        let mut node = Box::new(Node::new());
        let mut gpu = v100(0);
        gpu.card.pci_info.device_id = 0x15f8;
        gpu.facts = Some(GpuFacts::new(0x1300_00a1, 0x15f8_10de, 0x118f_10de, 0xa1));
        let gpu_id = gpu.card.gpu_id;
        node.gpus.add(gpu).unwrap();
        node.gpu_open(0).unwrap();
        assert!(node.gpu_needs_attach_registers(0));

        let words = super::node::ATTACH_REGISTERS.map(|offset| match offset {
            0x22430 => 6, // Architectural GPC count
            0x22434 => 5, // TPCs per GPC before floorsweeping
            0x21c1c => disabled_gpcs,
            0x21c38 => disabled_tpcs[0],
            0x21c3c => disabled_tpcs[1],
            0x21c40 => disabled_tpcs[2],
            0x21c44 => disabled_tpcs[3],
            0x21c48 => disabled_tpcs[4],
            0x21c4c => disabled_tpcs[5],
            // DEVINIT clears the TPC override words to zero.
            0x21838 | 0x2183c | 0x21840 | 0x21844 | 0x21848 | 0x2184c => 0,
            0x21938 => 0, // DEVINIT FBPA shadow, inferred low byte
            _ => 0xbadf_ffff,
        });
        node.gpu_attach_registers(0, &words).unwrap();
        node.gpus.facts(gpu_id).unwrap().gr_fs.unwrap()
    };

    // PH400 SKU 201 (#847): infer the GPC and TPC status words from the observed RM masks.
    let topology = discover(0, [1, 1, 0, 0, 0, 0]);
    assert_eq!(topology.gpc_mask, 0x3f);
    assert_eq!(topology.gpc_mask.count_ones(), 6);
    assert_eq!(
        topology.tpc_masks,
        [0x1e, 0x1e, 0x1f, 0x1f, 0x1f, 0x1f, 0, 0]
    );
    let tpc_count: u32 = topology
        .tpc_masks
        .iter()
        .map(|mask| mask.count_ones())
        .sum();
    assert_eq!(tpc_count, 28);
    // The reported physical GP100 topology has two SMs per active TPC.
    assert_eq!(tpc_count * 2, 56);

    // Synthetic GPC and TPC disable bits exercise status reads that were zero on the reported board.
    let topology = discover(1 << 1, [1, 1, 2, 4, 8, 16]);
    assert_eq!(topology.gpc_mask, 0x3d);
    assert_eq!(topology.tpc_mask_of_physical_gpc(1), 0);
    assert_eq!(topology.tpc_masks, [0x1e, 0x1d, 0x1b, 0x17, 0x0f, 0, 0, 0]);
}

#[test]
fn p100_pcie_unreadable_pce_fallback_keeps_caps_and_engine_list_in_sync() {
    const BAD: u32 = 0xbadf_5040;
    const GP100: u32 = 0x1300_00a1;
    const P100_PCIE: u32 = 0x15f8_10de;

    let attach = |boot, pci, pce: [u32; 6], grce, link| {
        let mut node = Box::new(Node::new());
        let mut gpu = v100(0);
        gpu.card.pci_info.device_id = (pci >> 16) as u16;
        gpu.facts = Some(GpuFacts::new(boot, pci, 0x10de, 0xa1));
        node.gpus.add(gpu).unwrap();
        node.gpu_open(0).unwrap();
        let mut values = [BAD; super::node::ATTACH_REGISTERS.len()];
        values[0] = 0xa;
        values[1] = 1;
        values[2..8].copy_from_slice(&pce);
        values[2 + kernel_ce::PCE_COUNT] = grce;
        values[23] = link;
        node.gpu_attach_registers(0, &values).unwrap();
        node
    };
    let mut node = attach(GP100, P100_PCIE, [BAD; 6], BAD, BAD);
    let fallback = CeMapping::from_present_mask(0x07, 0);
    assert_eq!(
        node.gpus.facts(0xb300).unwrap().ce,
        CeState::Loaded(fallback)
    );
    let who = caller(0, false, 1);
    let client = root(&mut node, &who);
    let (rc, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &device_block(client));
    assert_eq!(rc, 0);
    let (rc, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(rc, 0);
    let mut control = |cmd: u32, len: usize| {
        let mut request = [0u8; 0x20];
        request[0..4].copy_from_slice(&client.to_le_bytes());
        request[4..8].copy_from_slice(&subdevice.to_le_bytes());
        request[8..12].copy_from_slice(&cmd.to_le_bytes());
        request[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        request[24..28].copy_from_slice(&(len as u32).to_le_bytes());
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let mut params = std::vec![0; len];
        let (rc, reply) = escape_call(&mut node, &call, &request, &mut params);
        assert_eq!((rc, word(&reply, 28)), (0, 0));
        params
    };
    let caps = control(CMD_CE_ALL_CAPS, 136);
    assert_eq!(&caps[..8], &[0x64, 0x03, 0x68, 0x03, 0x61, 0x03, 0, 0]);
    assert_eq!(word(&caps, 0x80), 0x07);
    let engines = control(CMD_ENGINES, kernel_ce::ENGINES_BYTES);
    let copy_engines: Vec<_> = (0..word(&engines, 0) as usize)
        .map(|index| word(&engines, 4 + 4 * index))
        .filter(|engine| (9..=17).contains(engine))
        .collect();
    assert_eq!(copy_engines, [9, 10, 11]);

    let default = CeMapping::default_for_arch([0x130, 0, 0xa1]).unwrap();
    let cases = [
        (
            GP100,
            P100_PCIE,
            [3, BAD, BAD, BAD, BAD, BAD],
            BAD,
            BAD,
            CeMapping::from_present_mask(0x08, 0),
        ),
        (GP100, P100_PCIE, [0xf; 6], BAD, BAD, default),
        (
            GP100,
            P100_PCIE,
            [BAD; 6],
            1 << 30,
            BAD,
            CeMapping::from_present_mask(0x01, 0x01),
        ),
        (GP100, P100_PCIE, [BAD; 6], BAD, 3, default),
        (GP100, 0x15f9_10de, [BAD; 6], BAD, BAD, default),
        (0x1340_00a1, 0x1b87_10de, [BAD; 6], BAD, BAD, default),
    ];
    for (boot, pci, pce, grce, link, expected) in cases {
        let node = attach(boot, pci, pce, grce, link);
        let facts = node.gpus.facts(0xb300).unwrap();
        assert_eq!(
            facts.ce,
            CeState::Loaded(expected),
            "PCI {pci:#x}, PCE {pce:x?}"
        );
        assert_eq!(facts.active_nvlink_mask, u32::from(link == 3));
    }
}

#[test]
fn ce_all_caps_tracks_nvlink_active_mask() {
    let mut params = [0xa5u8; 136];
    assert_eq!(ce_all_caps(0, &mut params), status::OK);
    assert_eq!(params[0x80], 0x0f);
    assert_eq!(u16::from_le_bytes([params[0], params[1]]), 0x01e3);
    assert_eq!(u16::from_le_bytes([params[4], params[5]]), 0x03e4);
    assert_eq!(u16::from_le_bytes([params[6], params[7]]), 0x03e8);
    assert_eq!(u16::from_le_bytes([params[8], params[9]]), 0x0000);

    assert_eq!(ce_all_caps(0x3f, &mut params), status::OK);
    assert_eq!(params[0x80], 0xff);
    assert_eq!(u16::from_le_bytes([params[8], params[9]]), 0x01f2);
    assert_eq!(u16::from_le_bytes([params[14], params[15]]), 0x03f0);
}

#[test]
fn ce_all_caps_volta_derives_from_programmed_mapping() {
    use crate::gpu::nvlink_gv100::{
        GV100_PCE2LCE_TOPOLOGY_TABLE, GV100_TOPO_4GPU_NV2_IDX, GV100_TOPO_DEFAULT_NVLINK_IDX,
    };

    let to_mapping = |idx: usize| -> CeMapping {
        let e = &GV100_PCE2LCE_TOPOLOGY_TABLE[idx];
        CeMapping {
            pce2lce: e.pce2lce,
            grce: e.grce_config,
        }
    };

    // 4-GPU NV2 mesh (stock entry 11): present=0x7f, LCE 4/5/6 unshared 2-PCE (0x03f0), LCE 7 stubbed.
    let m4 = to_mapping(GV100_TOPO_4GPU_NV2_IDX);
    let mut params = [0xa5u8; 136];
    assert_eq!(
        ce_all_caps_for_arch([0x140, 0, 0xa1], 0x3f, &m4, &mut params),
        status::OK
    );
    assert_eq!(params[0x80], 0x7f);
    assert_eq!(u16::from_le_bytes([params[0], params[1]]), 0x03e3);
    assert_eq!(u16::from_le_bytes([params[2], params[3]]), 0x03e3);
    assert_eq!(u16::from_le_bytes([params[4], params[5]]), 0x03e4);
    assert_eq!(u16::from_le_bytes([params[6], params[7]]), 0x03e8);
    assert_eq!(u16::from_le_bytes([params[8], params[9]]), 0x03f0);
    assert_eq!(u16::from_le_bytes([params[10], params[11]]), 0x03f0);
    assert_eq!(u16::from_le_bytes([params[12], params[13]]), 0x03f0);
    assert_eq!(u16::from_le_bytes([params[14], params[15]]), 0x0000);
    assert_eq!(m4.pce_mask_for_lce(4), 0x0c);
    assert_eq!(m4.pce_mask_for_lce(5), 0x30);
    assert_eq!(m4.pce_mask_for_lce(6), 0xc0);
    assert_eq!(m4.pce_mask_for_lce(7), 0x00);

    // Dual-V100 NV6 (stock entry 8): present=0x3f, LCE 6/7 stubbed (never advertised, #486).
    let m_nv6 = to_mapping(8);
    assert_eq!(
        ce_all_caps_for_arch([0x140, 0, 0xa1], 0x3f, &m_nv6, &mut params),
        status::OK
    );
    assert_eq!(params[0x80], 0x3f);
    assert_eq!(u16::from_le_bytes([params[8], params[9]]), 0x03f0);
    assert_eq!(u16::from_le_bytes([params[10], params[11]]), 0x01f2);
    assert_eq!(u16::from_le_bytes([params[12], params[13]]), 0x0000);
    assert_eq!(u16::from_le_bytes([params[14], params[15]]), 0x0000);

    // 8-GPU DGX-1 cube (stock entry 13): present=0xff, GRCE0/1 share LCE 4/5 (0x01e3 / 0x01f2).
    let m8 = to_mapping(GV100_TOPO_DEFAULT_NVLINK_IDX);
    assert_eq!(
        ce_all_caps_for_arch([0x140, 0, 0xa1], 0x3f, &m8, &mut params),
        status::OK
    );
    assert_eq!(params[0x80], 0xff);
    assert_eq!(u16::from_le_bytes([params[0], params[1]]), 0x01e3);
    assert_eq!(u16::from_le_bytes([params[8], params[9]]), 0x01f2);
    assert_eq!(u16::from_le_bytes([params[14], params[15]]), 0x03f0);
}

#[test]
fn ce_all_caps_maxwell_and_pascal_match_stock_580_recordings() {
    let bad = [0xbadf_1000u32; kernel_ce::REGISTERS.len()];
    // GM107 (Tesla M10, #245): stock 580.178.04 reply is capsTbl[0]=0x0360, capsTbl[2]=0x0361,
    // all other entries 0x0000, present (+0x80) = 0x05.
    let m10_map = CeMapping::from_registers_for_arch([0x110, 7, 0xa2], &bad).unwrap();
    let mut params = [0xa5u8; 136];
    assert_eq!(
        ce_all_caps_for_arch([0x110, 7, 0xa2], 0, &m10_map, &mut params),
        status::OK
    );
    assert_eq!(u16::from_le_bytes([params[0], params[1]]), 0x0360);
    assert_eq!(u16::from_le_bytes([params[2], params[3]]), 0x0000);
    assert_eq!(u16::from_le_bytes([params[4], params[5]]), 0x0361);
    assert_eq!(params[0x80], 0x05);

    // GM200: async CE0/CE1 (0x0360) + GRCE CE2 (0x0361), present = 0x07.
    let gm200_map = CeMapping::from_registers_for_arch([0x120, 0, 0xa1], &bad).unwrap();
    assert_eq!(
        ce_all_caps_for_arch([0x120, 0, 0xa1], 0, &gm200_map, &mut params),
        status::OK
    );
    assert_eq!(u16::from_le_bytes([params[0], params[1]]), 0x0360);
    assert_eq!(u16::from_le_bytes([params[2], params[3]]), 0x0360);
    assert_eq!(u16::from_le_bytes([params[4], params[5]]), 0x0361);
    assert_eq!(params[0x80], 0x07);

    // GP102 (Tesla P40, 10de:1b38): PCE 0..4 valid, PCE 4..9 0xbadf10xx -> 2 shared GRCE + 2 async CE.
    // Verified [O] against physical Tesla P40 stock 580.178.04: 0x03e3, 0x03e3, 0x03e0, 0x03e0, present=0x0f.
    let mut p40_regs = bad;
    p40_regs[0] = 2;
    p40_regs[1] = 3;
    p40_regs[2] = 0xf;
    p40_regs[3] = 0xf;
    p40_regs[9] = (1 << 30) | 2;
    p40_regs[10] = (1 << 30) | 3;
    let p40_map = CeMapping::from_registers_for_arch([0x130, 2, 0xa1], &p40_regs).unwrap();
    assert_eq!(
        crate::rmapi::gpu::ce_all_caps_for_gpu(
            [0x130, 2, 0xa1],
            0x1b38_10de,
            0,
            &p40_map,
            &mut params
        ),
        status::OK
    );
    assert_eq!(params[0x80], 0x0f);
    assert_eq!(u16::from_le_bytes([params[0], params[1]]), 0x03e3);
    assert_eq!(u16::from_le_bytes([params[2], params[3]]), 0x03e3);
    assert_eq!(u16::from_le_bytes([params[4], params[5]]), 0x03e0);
    assert_eq!(u16::from_le_bytes([params[6], params[7]]), 0x03e0);

    // Negative non-P40 GP102 (e.g. GTX 1080 Ti 10de:1b06): keeps existing fallback unchanged.
    assert_eq!(
        crate::rmapi::gpu::ce_all_caps_for_gpu(
            [0x130, 2, 0xa1],
            0x1b06_10de,
            0,
            &p40_map,
            &mut params
        ),
        status::OK
    );
    assert_eq!(params[0x80], 0x0f);
    assert_eq!(u16::from_le_bytes([params[0], params[1]]), 0x01e3);
    assert_eq!(u16::from_le_bytes([params[2], params[3]]), 0x01e3);
    assert_eq!(u16::from_le_bytes([params[4], params[5]]), 0x03e4);
    assert_eq!(u16::from_le_bytes([params[6], params[7]]), 0x03e8);

    // Tesla P40 (10de:1b38) unshared GRCE0 -> 0x03e1, shared GRCE1 -> 0x03e3, async CE2/CE3 -> 0x03e0.
    let mut p40_unshared_regs = bad;
    p40_unshared_regs[0] = 0;
    p40_unshared_regs[1] = 1;
    p40_unshared_regs[2] = 2;
    p40_unshared_regs[3] = 3;
    p40_unshared_regs[9] = 0;
    p40_unshared_regs[10] = (1 << 30) | 1;
    let p40_unshared_map =
        CeMapping::from_registers_for_arch([0x130, 2, 0xa1], &p40_unshared_regs).unwrap();
    assert_eq!(
        crate::rmapi::gpu::ce_all_caps_for_gpu(
            [0x130, 2, 0xa1],
            0x1b38_10de,
            0,
            &p40_unshared_map,
            &mut params
        ),
        status::OK
    );
    assert_eq!(params[0x80], 0x0f);
    assert_eq!(u16::from_le_bytes([params[0], params[1]]), 0x03e1);
    assert_eq!(u16::from_le_bytes([params[2], params[3]]), 0x03e3);
    assert_eq!(u16::from_le_bytes([params[4], params[5]]), 0x03e0);
    assert_eq!(u16::from_le_bytes([params[6], params[7]]), 0x03e0);

    // Other 0x130 implementations (e.g. GP107/GP108 3-LCE) retain their existing fallback.
    let mut gp107_regs = bad;
    gp107_regs[0] = 0;
    gp107_regs[1] = 2;
    gp107_regs[9] = 0;
    gp107_regs[10] = 0;
    let gp107_map = CeMapping::from_registers_for_arch([0x130, 7, 0xa1], &gp107_regs).unwrap();
    assert_eq!(
        ce_all_caps_for_arch([0x130, 7, 0xa1], 0, &gp107_map, &mut params),
        status::OK
    );
    assert_eq!(params[0x80], 0x05);
    assert_eq!(u16::from_le_bytes([params[0], params[1]]), 0x01e1);
    assert_eq!(u16::from_le_bytes([params[2], params[3]]), 0x0000);
    assert_eq!(u16::from_le_bytes([params[4], params[5]]), 0x03e4);

    // GP100 default fallback stubs CE4/CE5: even with active_nvlink_mask != 0,
    // CE_GET_ALL_CAPS must not advertise unallocatable stubbed engines.
    let p100_default = CeMapping::from_registers_for_arch([0x130, 0, 0xa1], &bad).unwrap();
    assert_eq!(
        ce_all_caps_for_arch([0x130, 0, 0xa1], 0x0f, &p100_default, &mut params),
        status::OK
    );
    assert_eq!(params[0x80], 0x0f);
    assert_eq!(u16::from_le_bytes([params[8], params[9]]), 0x0000);
    assert_eq!(u16::from_le_bytes([params[10], params[11]]), 0x0000);

    // GP100 with live PCE2LCE mapping CE4/CE5 and active NVLink exposes CE0..CE5 (present=0x3f).
    let mut p100_nvlink_regs = bad;
    p100_nvlink_regs[0] = 2;
    p100_nvlink_regs[1] = 3;
    p100_nvlink_regs[2] = 4;
    p100_nvlink_regs[3] = 5;
    p100_nvlink_regs[4] = 0xf;
    p100_nvlink_regs[5] = 0xf;
    p100_nvlink_regs[9] = (1 << 30) | 2;
    p100_nvlink_regs[10] = (1 << 30) | 3;
    let p100_nvlink =
        CeMapping::from_registers_for_arch([0x130, 0, 0xa1], &p100_nvlink_regs).unwrap();
    assert_eq!(
        ce_all_caps_for_arch([0x130, 0, 0xa1], 0x0f, &p100_nvlink, &mut params),
        status::OK
    );
    assert_eq!(params[0x80], 0x3f);
    assert_eq!(u16::from_le_bytes([params[8], params[9]]), 0x03f0);
    assert_eq!(u16::from_le_bytes([params[10], params[11]]), 0x03f0);

    // GP100 PCIe (Tesla P100-PCIE-16GB, no NVLink, #286 live 580.178.04 recording):
    // CE0=0x0364, CE1=0x0368, CE2=0x0361, present=0x07, no BL_SIZE_GT_64K (0x80) bit.
    let mut p100_pcie_regs = [0x0fu32; 11];
    p100_pcie_regs[0] = 0;
    p100_pcie_regs[1] = 1;
    p100_pcie_regs[2] = 2;
    p100_pcie_regs[9] = 0;
    p100_pcie_regs[10] = 0;
    let p100_pcie = CeMapping::from_registers_for_arch([0x130, 0, 0xa1], &p100_pcie_regs).unwrap();
    assert_eq!(
        ce_all_caps_for_arch([0x130, 0, 0xa1], 0, &p100_pcie, &mut params),
        status::OK
    );
    assert_eq!(params[0x80], 0x07);
    assert_eq!(u16::from_le_bytes([params[0], params[1]]), 0x0364);
    assert_eq!(u16::from_le_bytes([params[2], params[3]]), 0x0368);
    assert_eq!(u16::from_le_bytes([params[4], params[5]]), 0x0361);
    assert_eq!(u16::from_le_bytes([params[6], params[7]]), 0x0000);
}

/// Stock 580.196.07 replies to `0x2080183c` (`BUS_GET_PCI_INFO_V2`, 28 bytes), captured with
/// `tools/ioctl_capture`: (device id word, subsystem word, revision, class code, reply).
/// ASUS GTX 1080 Ti 10de:1b06 / 1043:85f1 (gdevenyi on #564, PCI bus 02) and EVGA GTX 1080 Ti
/// 10de:1b06 / 3842:6696 (bench, PCI bus 01).
const PCI_INFO_V2_CAPTURES: [(u32, u32, u8, u32, [u8; 28]); 2] = [
    (
        0x1b06_10de,
        0x85f1_1043,
        0xa1,
        0x03_0000,
        [
            0xde, 0x10, 0x06, 0x1b, 0x43, 0x10, 0xf1, 0x85, 0xa1, 0x00, 0x00, 0x00, 0x06, 0x1b,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
        ],
    ),
    (
        0x1b06_10de,
        0x9365_3842,
        0xa1,
        0x03_0000,
        [
            0xde, 0x10, 0x06, 0x1b, 0x42, 0x38, 0x65, 0x93, 0xa1, 0x00, 0x00, 0x00, 0x06, 0x1b,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
        ],
    ),
];

/// Sends `0x2080183c` with `size` zero bytes to a fresh subdevice of a GPU built from the
/// given PCI facts and returns `(status, reply)`.
fn pci_info_v2_reply(
    device: u32,
    subsystem: u32,
    revision: u8,
    class: u32,
    size: usize,
) -> (u32, Vec<u8>) {
    let mut node = Box::new(Node::new());
    let mut g = v100(0);
    g.card.pci_info.device_id = (device >> 16) as u16;
    let mut facts = GpuFacts::new(0x1320_00a1, device, subsystem, revision);
    facts.pci_class = class;
    g.facts = Some(facts);
    node.gpus.add(g).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, true, 1);
    let client = root(&mut node, &who);
    let block = device_block(client);
    let (st, dev) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
    assert_eq!(st, 0);
    let (st, subdev) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    let mut params = std::vec![0u8; size];
    let mut req = [0u8; 32];
    req[0..4].copy_from_slice(&client.to_le_bytes());
    req[4..8].copy_from_slice(&subdev.to_le_bytes());
    req[8..12].copy_from_slice(&CMD_PCI_INFO_V2.to_le_bytes());
    req[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
    req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
    let call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &call, &req, &mut params);
    assert_eq!(rc, 0);
    (word(&top, 28), params)
}

/// `0x2080183c` is not in the 580.178.04 export table, so a pre-GSP GPU used to answer
/// `NV_ERR_NOT_SUPPORTED` and 580.196.07 `nvidia-smi --query-gpu=pci.bus_id` printed `[N/A]`
/// (#564). The reply must equal stock's byte for byte on both captured boards.
#[test]
fn pci_info_v2_matches_stock_captures() {
    for (device, subsystem, revision, class, expected) in PCI_INFO_V2_CAPTURES {
        let (st, reply) = pci_info_v2_reply(device, subsystem, revision, class, 28);
        assert_eq!(st, 0, "subsystem {subsystem:#x}");
        assert_eq!(reply, expected, "subsystem {subsystem:#x}");
    }
}

/// Only the 28-byte layout exists; any other size fails the generic size check.
#[test]
fn pci_info_v2_rejects_other_sizes() {
    for size in [16usize, 24, 32] {
        let (st, _) = pci_info_v2_reply(0x1b06_10de, 0x85f1_1043, 0xa1, 0x03_0000, size);
        assert_eq!(st, status::INVALID_ARGUMENT.0, "size {size}");
    }
}

/// The class words follow the probe's class code, so a 3D controller (GV100, `0x030200`)
/// reports base 3, sub class 2 rather than the VGA values of the GeForce boards above.
#[test]
fn pci_info_v2_class_words_follow_probe_class() {
    let mut facts = GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0x1249_10de, 0xa1);
    facts.pci_class = 0x03_0200;
    let mut params = [0xa5u8; 28];
    assert_eq!(pci_info_v2(&facts, &mut params), status::OK);
    assert_eq!(&params[16..20], &0u32.to_le_bytes());
    assert_eq!(&params[20..24], &2u32.to_le_bytes());
    assert_eq!(&params[24..28], &3u32.to_le_bytes());
    assert_eq!(
        pci_info_v2(&facts, &mut [0u8; 16]),
        status::INVALID_PARAM_STRUCT
    );
}

/// Sends `0x20801357` (`_nv058241rm`, 4 bytes) to a fresh subdevice of a GPU with
/// the given PCI device id and returns `(status, reply)`. Modelled on
/// `ecc_status_reply`; the boot0 value is harness scaffolding only — the patched
/// arm gates on the PCI device id alone.
fn fb_1357_reply(boot0: u32, device_id: u16) -> (u32, Vec<u8>) {
    let mut node = Box::new(Node::new());
    let mut g = v100(0);
    g.card.pci_info.device_id = device_id;
    let facts = GpuFacts::new(boot0, (u32::from(device_id) << 16) | 0x10de, 0, 0xa1);
    g.facts = Some(facts);
    node.gpus.add(g).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, true, 1);
    let client = root(&mut node, &who);
    let block = device_block(client);
    let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
    assert_eq!(st, 0);
    let (st, subdev) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    let mut params = std::vec![0u8; 4];
    let mut req = [0u8; 32];
    req[0..4].copy_from_slice(&client.to_le_bytes());
    req[4..8].copy_from_slice(&subdev.to_le_bytes());
    req[8..12].copy_from_slice(&crate::rmapi::ctrl_ext3::CMD_FB_1357.to_le_bytes());
    req[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
    req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
    let call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &call, &req, &mut params);
    assert_eq!(rc, 0);
    (word(&top, 28), params)
}

/// `0x20801357` on the captured GA104/TU104GL boards answers OK + four zero bytes
/// (stock 595.104.02, captured 2026-12-11); every other board keeps the extended
/// batch's NOT_SUPPORTED (GV100 REA; stock-580 recorded 0x56 on GP102, #371).
#[test]
fn fb_1357_captured_boards_answer_ok_zeros() {
    for (boot0, device_id) in [
        (0x1320_00a1u32, 0x2484u16), // GA104 (RTX 3070) — captured
        (0x1320_00a1, 0x1eb1),       // TU104GL (Quadro RTX 4000) — captured
    ] {
        let (st, reply) = fb_1357_reply(boot0, device_id);
        assert_eq!(st, 0x0, "device {device_id:#x}");
        assert!(reply.iter().all(|&b| b == 0), "device {device_id:#x}");
    }
    // Control board (GP102, the #371 board): NOT_SUPPORTED unchanged.
    let (st, _) = fb_1357_reply(0x1320_00a1, 0x1b06);
    assert_eq!(st, 0x56);
}

/// Sends `0x2080012f` (`GPU_QUERY_ECC_STATUS`, 1464 bytes, zero-filled as libcuda does) to
/// a fresh subdevice of the GPU described by `facts` and returns `(status, reply)`.
fn ecc_status_reply(boot0: u32, device_id: u16, set: impl FnOnce(&mut GpuFacts)) -> (u32, Vec<u8>) {
    let mut node = Box::new(Node::new());
    let mut g = v100(0);
    g.card.pci_info.device_id = device_id;
    let mut facts = GpuFacts::new(boot0, (u32::from(device_id) << 16) | 0x10de, 0, 0xa1);
    set(&mut facts);
    g.facts = Some(facts);
    node.gpus.add(g).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, true, 1);
    let client = root(&mut node, &who);
    let block = device_block(client);
    let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
    assert_eq!(st, 0);
    let (st, subdev) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    let mut params = std::vec![0u8; 1464];
    let mut req = [0u8; 32];
    req[0..4].copy_from_slice(&client.to_le_bytes());
    req[4..8].copy_from_slice(&subdev.to_le_bytes());
    req[8..12].copy_from_slice(&CMD_GPU_ECC_STATUS.to_le_bytes());
    req[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
    req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
    let call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &call, &req, &mut params);
    assert_eq!(rc, 0);
    (word(&top, 28), params)
}

/// `0x2080012f` on a GPU whose VBIOS clears the ECC gate (#371).
///
/// 580.178.04 `_nv031075rm` returns `NV_ERR_NOT_SUPPORTED` (0x56) when OBJVBIOS+0x2c2 is set
/// and bit 0 of OBJVBIOS+0x53c is clear (GPU+0x90e / GPU+0x4de2 clear on silicon), whatever
/// the unit records hold [D]. Stock GP102 (GTX 1080 Ti) answers 0x56 [O] (#371, 580.196.07);
/// on that board the earlier no-unit-enabled path of `_nv031075rm` (InfoROM object 0xf, not
/// loaded when the gate is clear) would also end in 0x56, so the recording alone does not say
/// which branch stock took.
/// The GP102 case below sets `ecc_enabled` as master derived it on that board, so the reply
/// must not depend on it.
#[test]
fn ecc_status_not_supported_when_vbios_ecc_gate_is_clear() {
    // GP102 (#371 board, 10de:1b06), GP106, GM204.
    for (boot0, device_id) in [
        (0x1320_00a1u32, 0x1b06u16),
        (0x1360_00a1, 0x1c03),
        (0x1240_00a1, 0x13c2),
    ] {
        for ecc_enabled in [true, false] {
            let (st, reply) = ecc_status_reply(boot0, device_id, |f| {
                f.ecc_enabled = ecc_enabled;
                f.vbios_ecc_capable = Some(false);
            });
            assert_eq!(st, 0x56, "boot0 {boot0:#x} ecc_enabled {ecc_enabled}");
            assert!(reply.iter().all(|&b| b == 0), "boot0 {boot0:#x}");
        }
    }
}

/// Where the gate is unset (`None`, e.g. GV100, which does not read it here), set with bit 0
/// (`Some(true)`), or the GPU is virtual, the prior reply is kept.
#[test]
fn ecc_status_not_supported_when_ecc_is_disabled() {
    // GA102 consumer board: ECC not enabled and the VBIOS gate is not a
    // positive capability. Stock answers 0x56, not an all-zero OK.
    let (st, reply) = ecc_status_reply(0x1720_00a1, 0x2204, |f| {
        f.ecc_enabled = false;
        f.vbios_ecc_capable = None;
    });
    assert_eq!(st, 0x56);
    assert!(reply.iter().all(|&b| b == 0));
}

#[test]
fn ecc_status_keeps_prior_reply_without_a_clear_vbios_ecc_gate() {
    let units = [0x00usize, 0x28, 0x78, 0xa0, 0xc8, 0xf0];
    // GV100 with ECC on: six unit records `0x00010101`.
    let (st, reply) = ecc_status_reply(0x1400_00a1, 0x1db5, |f| f.ecc_enabled = true);
    assert_eq!(st, 0);
    for off in units {
        assert_eq!(word(&reply, off), 0x0001_0101, "GV100 unit at {off:#x}");
    }
    // GP100 board whose VBIOS sets the gate bit: unchanged.
    let (st, reply) = ecc_status_reply(0x1300_00a1, 0x15f8, |f| {
        f.ecc_enabled = true;
        f.vbios_ecc_capable = Some(true);
    });
    assert_eq!(st, 0);
    assert_eq!(word(&reply, 0), 0x0001_0101);
    // A virtual GP102 is not answered from the gate: a VF's handler (`_nv057873rm`) never
    // reads it [D]; the reply is this model's prior one.
    let (st, reply) = ecc_status_reply(0x1320_00a1, 0x1b06, |f| {
        f.ecc_enabled = true;
        f.vbios_ecc_capable = Some(false);
        f.props.is_virtual = true;
    });
    assert_eq!(st, 0);
    assert_eq!(word(&reply, 0), 0x0001_0101);
    // GPU+0x90e (`simulation[3]`) or GPU+0x4de2 (`simulation[4]`) set: stock leaves the
    // gate at `_nv031075rm+0x89a` (`jne +0x7ac`) [D], so the gate must not answer; the
    // reply then is this model's prior one.
    for idx in [3usize, 4] {
        let (st, reply) = ecc_status_reply(0x1320_00a1, 0x1b06, |f| {
            f.ecc_enabled = true;
            f.vbios_ecc_capable = Some(false);
            f.props.simulation[idx] = true;
        });
        assert_eq!(st, 0, "simulation[{idx}]");
        assert_eq!(word(&reply, 0), 0x0001_0101, "simulation[{idx}]");
    }
}

/// `0x2080012f` on the Tesla P100 PCIe 16 GB (10de:15f8) with ECC on: stock 580.178.04 flags
/// the unit records 0, 1, 3, 7 and 8 and nothing else in the 1464-byte reply [O]. With ECC
/// off nothing is flagged; the 12 GB board (10de:15f7, not observed) and GV100 keep the
/// six records 0, 1, 3, 4, 5, 6.
#[test]
fn gp100_pcie_16gb_ecc_status_flags_units_0_1_3_7_8() {
    let flagged = |reply: &[u8]| {
        (0..reply.len())
            .step_by(4)
            .filter(|&off| word(reply, off) != 0)
            .collect::<Vec<_>>()
    };
    let gp100 = |device_id: u16, ecc_enabled: bool| {
        ecc_status_reply(0x1300_00a1, device_id, |f| {
            f.ecc_enabled = ecc_enabled;
            f.vbios_ecc_capable = Some(true);
        })
    };

    let (st, reply) = gp100(0x15f8, true);
    assert_eq!(st, 0);
    assert_eq!(flagged(&reply), [0x00, 0x28, 0x78, 0x118, 0x140]);
    for off in flagged(&reply) {
        assert_eq!(word(&reply, off), 0x0001_0101);
    }
    let (st, reply) = gp100(0x15f8, false);
    assert_eq!(st, status::NOT_SUPPORTED.0);
    assert!(flagged(&reply).is_empty());

    let prior = [0x00, 0x28, 0x78, 0xa0, 0xc8, 0xf0];
    let (st, reply) = gp100(0x15f7, true);
    assert_eq!(st, 0);
    assert_eq!(flagged(&reply), prior);
    let (st, reply) = ecc_status_reply(0x1400_00a1, 0x1db5, |f| f.ecc_enabled = true);
    assert_eq!(st, 0);
    assert_eq!(flagged(&reply), prior);
}

#[test]
fn nvml_client_escapes_and_rm_controls() {
    use crate::rmapi::client;
    use crate::rmapi::system;

    let mut node = Box::new(Node::new());
    let mut gpu = v100(0);
    let gpu_id = gpu.card.gpu_id;
    let facts = gpu.facts.as_mut().unwrap();
    facts.bars = Some(PciBars {
        bar0: 0xfd00_0000,
        bar0_size: 16 << 20,
        bar1: 0x8_0000_0000,
        bar1_size: 32u64 << 30,
        bar2: 0x10_0000_0000,
        bar2_size: 32 << 20,
    });
    facts.temp_celsius = 34;
    facts.gpu_initialized = true;
    node.gpus.add(gpu).unwrap();
    node.gpu_open(0).unwrap();

    // NV_ESC_WAIT_OPEN_COMPLETE (0xda) & NV_ESC_NUMA_INFO (0xd7)
    let mut wait_buf = [0xffu8; 8];
    assert_eq!(system::wait_open_complete(&mut wait_buf), 0);
    assert_eq!(wait_buf, [0u8; 8]);
    let mut numa_buf = [0u8; 0x230];
    assert_eq!(system::numa_info(0x8000_0000, &mut numa_buf), 0);
    assert_eq!(i32::from_le_bytes(numa_buf[0..4].try_into().unwrap()), -1);
    assert_eq!(
        u64::from_le_bytes(numa_buf[8..16].try_into().unwrap()),
        0x8000_0000
    );

    // Client controls 0x21b, 0x279, 0x289
    let mut pci = [0u8; 12];
    pci[0..4].copy_from_slice(&gpu_id.to_le_bytes());
    assert_eq!(client::get_pci_info(&node.gpus, &mut pci), status::OK);
    assert_eq!(
        u32::from_le_bytes(pci[4..8].try_into().unwrap()),
        gpu.card.pci_info.domain
    );
    assert_eq!(
        u16::from_le_bytes(pci[8..10].try_into().unwrap()),
        u16::from(gpu.card.pci_info.bus)
    );
    assert_eq!(
        u16::from_le_bytes(pci[10..12].try_into().unwrap()),
        u16::from(gpu.card.pci_info.slot)
    );
    let mut bad_pci = [0u8; 12];
    bad_pci[0..4].copy_from_slice(&0x9999u32.to_le_bytes());
    assert_eq!(
        client::get_pci_info(&node.gpus, &mut bad_pci),
        status::OBJECT_NOT_FOUND
    );

    let mut drain = [0xa5u8; 12];
    drain[0..4].copy_from_slice(&gpu_id.to_le_bytes());
    assert_eq!(
        client::query_drain_state(&node.gpus, &mut drain),
        status::OK
    );
    assert_eq!(&drain[4..12], &[0u8; 8]);
    assert_eq!(
        client::wait_attach_nodes(&node.gpus, &gpu_id.to_le_bytes()),
        status::OK
    );
    assert_eq!(
        client::wait_attach_nodes(&node.gpus, &0x9999u32.to_le_bytes()),
        status::INVALID_ARGUMENT
    );

    // Subdevice NVML controls
    let who = caller(0, false, 1);
    let h_client = root(&mut node, &who);
    let block = device_block(h_client);
    let (res, h_dev) = alloc(&mut node, &who, h_client, CLASS_DEVICE, &block);
    assert_eq!(res, 0);
    let (res, h_sub) = alloc(&mut node, &who, h_dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(res, 0);

    let ctrl = |node: &mut Node, cmd: u32, buf: &mut [u8]| -> u32 {
        let mut req = [0u8; 0x20];
        req[0..4].copy_from_slice(&h_client.to_le_bytes());
        req[4..8].copy_from_slice(&h_sub.to_le_bytes());
        req[8..12].copy_from_slice(&cmd.to_le_bytes());
        req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        req[24..28].copy_from_slice(&(buf.len() as u32).to_le_bytes());
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let mut vec = buf.to_vec();
        let (rc, top) = escape_call(node, &call, &req, &mut vec);
        assert_eq!(rc, 0);
        buf.copy_from_slice(&vec);
        word(&top, 28)
    };

    // 0x208001b2 live GPU -> OK + 0 (NONE)
    let mut rec = [0xa5u8; 4];
    assert_eq!(ctrl(&mut node, CMD_GPU_QUERY_STATE_01B2, &mut rec), 0);
    assert_eq!(rec, [0u8; 4]);

    // 0x20800406 time correlation
    let mut tcorr = [0u8; 264];
    tcorr[0] = 3;
    tcorr[1] = 1;
    assert_eq!(
        ctrl(
            &mut node,
            CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO,
            &mut tcorr
        ),
        0
    );

    // 0x2080016d & 0x2080017b encoder / FBC stats
    let mut stats = [0xa5u8; 12];
    assert_eq!(ctrl(&mut node, CMD_GPU_GET_ENCODER_STATS, &mut stats), 0);
    assert_eq!(stats, [0u8; 12]);
    let mut fbc = [0xa5u8; 12];
    assert_eq!(ctrl(&mut node, CMD_GPU_GET_FBC_STATS, &mut fbc), 0);
    assert_eq!(fbc, [0u8; 12]);

    // 0x20801813 & 0x20801819 PCIe error counters & throughput
    let mut perr = [0xa5u8; 76];
    assert_eq!(
        ctrl(&mut node, CMD_BUS_GET_PCIE_ERROR_COUNTERS, &mut perr),
        0
    );
    assert_eq!(&perr[4..76], &[0u8; 72]);
    let mut ptp = [0xa5u8; 32];
    assert_eq!(ctrl(&mut node, CMD_BUS_GET_PCIE_THROUGHPUT, &mut ptp), 0);
    assert_eq!(&ptp[4..32], &[0u8; 28]);

    // 0x20802087, 0x2080a080, 0x2080a097 utilization & throttle reasons
    let mut eutil = [0xa5u8; 12];
    assert_eq!(
        ctrl(&mut node, CMD_PERF_GET_ENGINE_UTILIZATION, &mut eutil),
        0
    );
    assert_eq!(u32::from_le_bytes(eutil[4..8].try_into().unwrap()), 0);
    let mut throttle = [0xa5u8; 52];
    assert_eq!(
        ctrl(
            &mut node,
            CMD_PERF_GET_CURRENT_CLOCKS_THROTTLE_REASONS,
            &mut throttle
        ),
        0
    );
    assert_eq!(u32::from_le_bytes(throttle[0..4].try_into().unwrap()), 0xff);
    assert_eq!(u32::from_le_bytes(throttle[4..8].try_into().unwrap()), 0x3f);
    assert_eq!(
        u32::from_le_bytes(throttle[8..12].try_into().unwrap()),
        0x20
    );
    assert_eq!(
        u32::from_le_bytes(throttle[12..16].try_into().unwrap()),
        0x3f
    );
    assert_eq!(
        u32::from_le_bytes(throttle[16..20].try_into().unwrap()),
        0x3f
    );
    assert_eq!(&throttle[20..52], &[0u8; 32]);
    let mut util2 = [0u8; 1168];
    util2[0..4].copy_from_slice(&2u32.to_le_bytes());
    util2[4..8].copy_from_slice(&1u32.to_le_bytes());
    util2[20..24].copy_from_slice(&0x10_0000u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_UTILIZATION_V2, &mut util2), 0);
    assert_eq!(
        u32::from_le_bytes(util2[0x48c..0x490].try_into().unwrap()),
        1
    );

    // 0x20800513 thermal system execute v2
    let mut therm = [0u8; 1432];
    therm[0..4].copy_from_slice(&1u32.to_le_bytes());
    therm[8..12].copy_from_slice(&0x2cu32.to_le_bytes());
    therm[20..24].copy_from_slice(&1u32.to_le_bytes());
    therm[32..36].copy_from_slice(&0x1500u32.to_le_bytes()); // GET_THERMAL_SENSOR_TEMP
    therm[36..40].copy_from_slice(&0u32.to_le_bytes()); // sensor 0
    assert_eq!(
        ctrl(&mut node, CMD_THERMAL_SYSTEM_EXECUTE_V2, &mut therm),
        0
    );
    assert_eq!(u32::from_le_bytes(therm[16..20].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(therm[40..44].try_into().unwrap()), 34);

    // 0x20801303 BAR1 + CC protected memory + BANK_SWIZZLE_ALIGNMENT indices
    let mut fb = [0u8; 1028];
    fb[0..4].copy_from_slice(&3u32.to_le_bytes());
    fb[4..8].copy_from_slice(&5u32.to_le_bytes()); // BAR1_SIZE
    fb[12..16].copy_from_slice(&0x1du32.to_le_bytes()); // BAR1_AVAIL_SIZE
    fb[20..24].copy_from_slice(&0x30u32.to_le_bytes()); // CC protected mem
    assert_eq!(ctrl(&mut node, CMD_FB_INFO_V2, &mut fb), 0);
    assert_eq!(
        u32::from_le_bytes(fb[8..12].try_into().unwrap()),
        0x200_0000
    );
    assert_eq!(
        u32::from_le_bytes(fb[16..20].try_into().unwrap()),
        0x1ff_f800
    );
    assert_eq!(u32::from_le_bytes(fb[24..28].try_into().unwrap()), 0);
    // Index 0x06 is BANK_SWIZZLE_ALIGNMENT, NOT BAR1_AVAIL_SIZE: unsupported without provider.
    let mut fb_swizzle = [0u8; 1028];
    fb_swizzle[0..4].copy_from_slice(&1u32.to_le_bytes());
    fb_swizzle[4..8].copy_from_slice(&6u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_FB_INFO_V2, &mut fb_swizzle),
        status::NOT_SUPPORTED.0
    );
}

#[test]
fn nvml_complete_parity_controls() {
    use super::nvml_ctrl;
    use super::server::Control;

    // 1. 0x20801802 BUS_GET_INFO v1 converter (nested_plan + bus_info_v1)
    let mut top = [0u8; 0x20];
    top[8..12].copy_from_slice(&CMD_BUS_INFO.to_le_bytes());
    let mut bus_params = [0u8; 16];
    bus_params[0..4].copy_from_slice(&4u32.to_le_bytes());
    bus_params[8..16].copy_from_slice(&0x7ffe_1000u64.to_le_bytes());
    let plan = ControlNode::<4, 16>::nested_plan(&top, &bus_params).expect("bus_info nested plan");
    assert_eq!(
        (plan.input, plan.output, plan.len),
        (0x7ffe_1000, 0x7ffe_1000, 32)
    );
    let mut nested = [0u8; 32];
    nested[0..4].copy_from_slice(&0x0u32.to_le_bytes());
    nested[8..12].copy_from_slice(&0x3u32.to_le_bytes());
    nested[16..20].copy_from_slice(&0x7u32.to_le_bytes());
    nested[24..28].copy_from_slice(&0x2du32.to_le_bytes());
    assert_eq!(
        bus_info_v1(0x0000_0100, &bus_params, &mut nested),
        status::OK
    );
    assert_eq!(u32::from_le_bytes(nested[4..8].try_into().unwrap()), 3);
    assert_eq!(
        u32::from_le_bytes(nested[12..16].try_into().unwrap()),
        0x0445_4103
    );
    assert_eq!(
        u32::from_le_bytes(nested[20..24].try_into().unwrap()),
        0x1103_0100
    );
    assert_eq!(
        u32::from_le_bytes(nested[28..32].try_into().unwrap()),
        0x0022_2000
    );
    // Unknown index -> NOT_SUPPORTED (so Host Max reports N/A)
    let mut bad_nested = [0u8; 8];
    bad_nested[0..4].copy_from_slice(&0x1cu32.to_le_bytes());
    bus_params[0..4].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        bus_info_v1(0x0000_0100, &bus_params, &mut bad_nested),
        status::NOT_SUPPORTED
    );

    // 2. 0x20800802 BIOS_GET_INFO v1 converter (nested_plan + bios_info_v1)
    top[8..12].copy_from_slice(&CMD_BIOS_INFO.to_le_bytes());
    let mut bios_params = [0u8; 16];
    bios_params[0..4].copy_from_slice(&2u32.to_le_bytes());
    bios_params[8..16].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
    let bplan =
        ControlNode::<4, 16>::nested_plan(&top, &bios_params).expect("bios_info nested plan");
    assert_eq!(
        (bplan.input, bplan.output, bplan.len),
        (0x7ffe_2000, 0x7ffe_2000, 16)
    );
    let mut bios_nested = [0u8; 16];
    bios_nested[0..4].copy_from_slice(&1u32.to_le_bytes());
    bios_nested[8..12].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        nvml_ctrl::bios_info_v1(&bios_params, &mut bios_nested),
        status::OK
    );
    assert_eq!(
        u32::from_le_bytes(bios_nested[4..8].try_into().unwrap()),
        0x03
    );
    assert_eq!(
        u32::from_le_bytes(bios_nested[12..16].try_into().unwrap()),
        0x8800_4300
    );

    // 3. 0x20800102 GPU_GET_INFO_V2 PDI indices 0x23/0x24
    let mut ginfo = [0u8; 564];
    ginfo[0..4].copy_from_slice(&2u32.to_le_bytes());
    ginfo[4..8].copy_from_slice(&0x23u32.to_le_bytes());
    ginfo[12..16].copy_from_slice(&0x24u32.to_le_bytes());
    assert_eq!(gpu_info_v2(&mut ginfo), status::OK);
    assert_eq!(
        u32::from_le_bytes(ginfo[8..12].try_into().unwrap()),
        0xd23f_25ce
    );
    assert_eq!(
        u32::from_le_bytes(ginfo[16..20].try_into().unwrap()),
        0xd2c3
    );
    // DMABUF_CAPABILITY (0x3d) is YES: nvdriver exports dma-bufs.
    ginfo[0..4].copy_from_slice(&1u32.to_le_bytes());
    ginfo[4..8].copy_from_slice(&0x3du32.to_le_bytes());
    assert_eq!(gpu_info_v2(&mut ginfo), status::OK);
    assert_eq!(u32::from_le_bytes(ginfo[8..12].try_into().unwrap()), 1);

    // GEMINI_BOARD (0x22) follows closed 580.178.04 `_nv030300rm` multiGpuBoards[].
    assert!(is_multi_gpu_board(0x1789_10de, 0));
    assert!(is_multi_gpu_board(0x13bd_10de, 0x1160_10de));
    assert!(is_multi_gpu_board(0x13bd_10de, 0));
    assert!(is_multi_gpu_board(0x13f2_10de, 0x115e_10de));
    assert!(is_multi_gpu_board(0x25b6_10de, 0x14a9_10de));
    assert!(!is_multi_gpu_board(0x25b6_10de, 0x14aa_10de));
    assert!(!is_multi_gpu_board(0x25b6_10de, 0));
    assert!(!is_multi_gpu_board(0x13bc_10de, 0x1140_10de));
    assert!(!is_multi_gpu_board(0x1380_10de, 0));
    assert!(!is_multi_gpu_board(0x15f8_10de, 0x118f_10de));

    let gemini_via_subdevice = |boot0: u32, pci: u32, subsys: u32| {
        let mut sub = Gp100Subdevice::with_chip(boot0, pci);
        sub.facts().pci_subsystem_id = subsys;
        let mut params = std::vec![0u8; 564];
        params[0..4].copy_from_slice(&1u32.to_le_bytes());
        params[4..8].copy_from_slice(&0x22u32.to_le_bytes());
        assert_eq!(sub.control(0x2080_0102, &mut params), status::OK.0);
        u32::from_le_bytes(params[8..12].try_into().unwrap())
    };
    assert_eq!(
        gemini_via_subdevice(0x1170_00a2, 0x13bd_10de, 0x1160_10de),
        1
    );
    assert_eq!(
        gemini_via_subdevice(0x1170_00a2, 0x13bc_10de, 0x1140_10de),
        0
    );
    assert_eq!(
        gemini_via_subdevice(0x1700_00a1, 0x25b6_10de, 0x14a9_10de),
        1
    );
    assert_eq!(gemini_via_subdevice(0x1700_00a1, 0x25b6_10de, 0), 0);

    // 4. 0x20801303 FB_GET_INFO_V2 indices 0x1d (BAR1 avail) & 0x33 (CC protected)
    let mut fb = [0u8; 1028];
    fb[0..4].copy_from_slice(&2u32.to_le_bytes());
    fb[4..8].copy_from_slice(&0x1du32.to_le_bytes());
    fb[12..16].copy_from_slice(&0x33u32.to_le_bytes());
    let bars = PciBars {
        bar0: 0,
        bar0_size: 16 << 20,
        bar1: 0,
        bar1_size: 32u64 << 30,
        bar2: 0,
        bar2_size: 32 << 20,
    };
    assert_eq!(fb_info_v2(&bars, 0, &mut fb), status::OK);
    assert_eq!(
        u32::from_le_bytes(fb[8..12].try_into().unwrap()),
        0x1ff_f800
    );
    assert_eq!(u32::from_le_bytes(fb[16..20].try_into().unwrap()), 0);

    // 4b. 0x20801303 FB_GET_INFO_V2 with explicit hardware VRAM size on 16 GiB PCIe (256 MiB BAR1)
    let mut fb16 = [0u8; 1028];
    fb16[0..4].copy_from_slice(&2u32.to_le_bytes());
    fb16[4..8].copy_from_slice(&0x8u32.to_le_bytes()); // RAM size in KiB
    fb16[12..16].copy_from_slice(&0x5u32.to_le_bytes()); // BAR1 size in KiB
    let small_bar1 = PciBars {
        bar0: 0,
        bar0_size: 16 << 20,
        bar1: 0,
        bar1_size: 256 << 20,
        bar2: 0,
        bar2_size: 32 << 20,
    };
    assert_eq!(
        fb_info_v2_with_usable(&small_bar1, 16u64 << 30, 0, &mut fb16),
        status::OK
    );
    assert_eq!(
        u32::from_le_bytes(fb16[8..12].try_into().unwrap()),
        16 * 1024 * 1024
    );
    assert_eq!(
        u32::from_le_bytes(fb16[16..20].try_into().unwrap()),
        256 * 1024
    );

    // 5. Thermal thresholds (0x20808546), policy (0x2080852a), memory channel (0x2080853a/3b)
    let mut tev = [0u8; 24];
    tev[0] = 0x16; // GPU Shutdown Temp = 90 C
    assert_eq!(nvml_ctrl::thermal_event_temp(&mut tev), status::OK);
    assert_eq!(u32::from_le_bytes(tev[4..8].try_into().unwrap()), 90 << 8);
    tev[0] = 0x0d; // GPU Slowdown Temp = 87 C
    assert_eq!(nvml_ctrl::thermal_event_temp(&mut tev), status::OK);
    assert_eq!(u32::from_le_bytes(tev[4..8].try_into().unwrap()), 87 << 8);
    tev[0] = 0x08; // unsupported
    assert_eq!(
        nvml_ctrl::thermal_event_temp(&mut tev),
        status::NOT_SUPPORTED
    );

    let mut tpol = [0u8; 1784];
    assert_eq!(nvml_ctrl::thermal_policy_info(&mut tpol), status::OK);
    assert_eq!(
        u32::from_le_bytes(tpol[0x40..0x44].try_into().unwrap()),
        83 << 8
    );
    assert_eq!(
        u32::from_le_bytes(tpol[0xac..0xb0].try_into().unwrap()),
        85 << 8
    );

    let mut tchs = [0u8; 1832];
    tchs[4..8].copy_from_slice(&0x1000_0000u32.to_le_bytes()); // channel 28 (memory)
    assert_eq!(nvml_ctrl::thermal_channel_status(31, &mut tchs), status::OK);
    assert_eq!(
        u32::from_le_bytes(tchs[0x648..0x64c].try_into().unwrap()),
        1
    );
    assert_eq!(
        u32::from_le_bytes(tchs[0x64c..0x650].try_into().unwrap()),
        31 << 8
    );

    // 6. Power limits (0x2080a618 / 0x2080a61d / 0x2080a61f) & draw (0x2080a613)
    let mut ppol = std::vec![0u8; 8620];
    assert_eq!(nvml_ctrl::pmgr_pwr_policy_info(&mut ppol), status::OK);
    assert_eq!(
        u32::from_le_bytes(ppol[0x3f0..0x3f4].try_into().unwrap()),
        150_000
    );
    assert_eq!(
        u32::from_le_bytes(ppol[0x3f4..0x3f8].try_into().unwrap()),
        300_000
    );
    let mut plim_client = [0u8; 12];
    plim_client[1] = 0xfd;
    assert_eq!(
        nvml_ctrl::pmgr_pwr_policy_limit_arb_input_get(&mut plim_client),
        status::OK
    );
    assert_eq!(
        u32::from_le_bytes(plim_client[4..8].try_into().unwrap()),
        300_000
    );
    let mut plim_short = [0u8; 8];
    assert_eq!(
        nvml_ctrl::pmgr_pwr_policy_limit_arb_input_get(&mut plim_short),
        status::INVALID_PARAM_STRUCT
    );
    let mut plim = [0u8; 8];
    assert_eq!(nvml_ctrl::pmgr_pwr_policy_limit_get(&mut plim), status::OK);
    assert_eq!(u32::from_le_bytes(plim[4..8].try_into().unwrap()), 300_000);

    // 0x2080e61e (`_nv058597rm`): set power limit to 200 W, reject out-of-range, reset via 0xffffffff.
    let mut active_limit = nvml_ctrl::PMGR_PWR_LIMIT_DEFAULT_MW;
    let mut set_req = [0u8; 12];
    set_req[0] = 0x00; // policy_idx = TGP
    set_req[1] = 0xfd; // client_idx = RM/NVML
    set_req[4..8].copy_from_slice(&200_000u32.to_le_bytes());
    assert_eq!(
        nvml_ctrl::pmgr_pwr_policy_limit_arb_input_set(&mut active_limit, &mut set_req),
        status::OK
    );
    assert_eq!(active_limit, 200_000);
    assert_eq!(
        nvml_ctrl::pmgr_pwr_policy_limit_get_mw(active_limit, &mut plim),
        status::OK
    );
    assert_eq!(u32::from_le_bytes(plim[4..8].try_into().unwrap()), 200_000);
    set_req[4..8].copy_from_slice(&50_000u32.to_le_bytes());
    assert_eq!(
        nvml_ctrl::pmgr_pwr_policy_limit_arb_input_set(&mut active_limit, &mut set_req),
        status::INVALID_ARGUMENT
    );
    set_req[0] = 0x13; // > 0x12 -> NOT_SUPPORTED
    set_req[4..8].copy_from_slice(&200_000u32.to_le_bytes());
    assert_eq!(
        nvml_ctrl::pmgr_pwr_policy_limit_arb_input_set(&mut active_limit, &mut set_req),
        status::NOT_SUPPORTED
    );
    set_req[0] = 0x00;
    set_req[4..8].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
    assert_eq!(
        nvml_ctrl::pmgr_pwr_policy_limit_arb_input_set(&mut active_limit, &mut set_req),
        status::OK
    );
    assert_eq!(active_limit, nvml_ctrl::PMGR_PWR_LIMIT_DEFAULT_MW);
    let mut pstat = std::vec![0u8; 16916];
    assert_eq!(nvml_ctrl::pmgr_pwr_monitor_status(&mut pstat), status::OK);
    assert_eq!(u32::from_le_bytes(pstat[8..12].try_into().unwrap()), 39_500);

    // 7. Clocks (0x2080a0a7 / 0x2080a0a4) & Throttle (0x2080a081 / 0x2080a014)
    let mut pstates = std::vec![0u8; 14988];
    assert_eq!(nvml_ctrl::perf_pstates_info(&mut pstates), status::OK);
    assert_eq!(
        u32::from_le_bytes(pstates[0x5a8..0x5ac].try_into().unwrap()),
        1_530_000
    );
    assert_eq!(
        u32::from_le_bytes(pstates[0x5d8..0x5dc].try_into().unwrap()),
        877_000
    );
    assert_eq!(
        u32::from_le_bytes(pstates[0x634..0x638].try_into().unwrap()),
        1_372_000
    );

    let mut vpstates = std::vec![0u8; 67396];
    assert_eq!(nvml_ctrl::perf_vpstates_info(&mut vpstates), status::OK);
    assert_eq!(
        u32::from_le_bytes(vpstates[0x58..0x5c].try_into().unwrap()),
        1290
    );
    assert_eq!(
        u32::from_le_bytes(vpstates[0x68..0x6c].try_into().unwrap()),
        877
    );
    assert_eq!(
        u32::from_le_bytes(vpstates[0x160..0x164].try_into().unwrap()),
        1530
    );

    let mut dec = [0u8; 12];
    assert_eq!(
        nvml_ctrl::perf_get_perf_decrease_info_a014(&mut dec),
        status::OK
    );
    assert_eq!(u32::from_le_bytes(dec[4..8].try_into().unwrap()), 4);

    // 8. Board / Part / InfoROM (0x208001a4 / 0x2080014b)
    let mut part = [0u8; 16];
    assert_eq!(nvml_ctrl::gpu_part_number(0x1db5, &mut part), status::OK);
    assert_eq!(u32::from_le_bytes(part[0..4].try_into().unwrap()), 0x1db5);
    let dev_id = (0x1db5u32 << 16) | 0x10de;
    let mut objv = [b'E', b'C', b'C', 0, 0];
    assert_eq!(
        nvml_ctrl::gpu_inforom_object_version(&mut objv, dev_id),
        status::OK
    );
    assert_eq!((objv[3], objv[4]), (5, 0));
    let mut pwrv = [b'P', b'W', b'R', 0, 0];
    assert_eq!(
        nvml_ctrl::gpu_inforom_object_version(&mut pwrv, dev_id),
        status::OBJECT_NOT_FOUND
    );
    // Captured stock 595.104.02 answers on GA104 (0x2484) / TU104GL (0x1eb1):
    // OBD per board, PWR/CFG/EEN/PBL OK+0.0; the ECC tag was not queried in the
    // captures and keeps its prior answer; unknown tags still OBJECT_NOT_FOUND.
    for (dev, obd) in [
        ((0x2484u32 << 16) | 0x10de, (2u8, 0u8)),
        ((0x1eb1u32 << 16) | 0x10de, (1u8, 1u8)),
    ] {
        for tag in [*b"PWR", *b"CFG", *b"EEN", *b"PBL"] {
            let mut v = [tag[0], tag[1], tag[2], 0xff, 0xff];
            assert_eq!(
                nvml_ctrl::gpu_inforom_object_version(&mut v, dev),
                status::OK
            );
            assert_eq!((v[3], v[4]), (0, 0));
        }
        let mut v = [b'O', b'B', b'D', 0xff, 0xff];
        assert_eq!(
            nvml_ctrl::gpu_inforom_object_version(&mut v, dev),
            status::OK
        );
        assert_eq!((v[3], v[4]), obd);
        let mut v = [b'E', b'C', b'C', 0xff, 0xff];
        assert_eq!(
            nvml_ctrl::gpu_inforom_object_version(&mut v, dev),
            status::OK
        );
        assert_eq!((v[3], v[4]), (5, 0));
        let mut v = [b'Z', b'Z', b'Z', 0xff, 0xff];
        assert_eq!(
            nvml_ctrl::gpu_inforom_object_version(&mut v, dev),
            status::OBJECT_NOT_FOUND
        );
    }

    // 9. Accounting state (0x00000b02)
    struct OneGpu;
    impl super::client::SystemView for OneGpu {
        fn probed(&self, _: usize) -> Option<super::client::ProbedGpu> {
            None
        }
        fn attached(&self, i: usize) -> Option<super::client::AttachedGpu> {
            (i == 0).then_some(super::client::AttachedGpu {
                gpu_id: 0x0000_0100,
                gpu_instance: 0,
                device_instance: 0,
                subdevice_instance: 0,
                board_id: 0,
                numa_id: super::client::INVALID_ID,
                sli_status: 0,
                flags: super::client::IdFlags::default(),
            })
        }
        fn imex_channel_count(&self) -> u32 {
            0
        }
    }
    let _ = Control {
        client: 0,
        object: 0,
        cmd: super::client::CMD_GET_ACCOUNTING_STATE,
        flags: 0,
        params_size: 12,
        pointer_nonnull: true,
    };
    let mut acc = [0u8; 12];
    acc[0..4].copy_from_slice(&0x0000_0100u32.to_le_bytes());
    assert_eq!(
        super::client::get_accounting_state(&OneGpu, &mut acc),
        status::OK
    );
    assert_eq!(u32::from_le_bytes(acc[8..12].try_into().unwrap()), 1);
}

/// `0x2080a034` (`_nv058407rm`) writes bytes 0-5 and 8-19 and never bytes 6-7, with or without
/// a PERF TEST SPEC record; a buffer under 20 bytes is refused before anything is written.
#[test]
fn perf_get_info_a034_keeps_the_padding_bytes() {
    use super::ctrl_ext;
    use super::nvml_ctrl::PerfTestSpec;

    let mut reply = [0u8; 20];
    reply[1] = 0x4c;
    reply[8..12].copy_from_slice(&0x000f_423fu32.to_le_bytes());
    reply[12..16].copy_from_slice(&[0x01, 0x82, 0x00, 0x1e]);
    reply[17] = 0x51;
    let spec = PerfTestSpec { reply };

    let mut params = [0xa5u8; 20];
    assert_eq!(
        ctrl_ext::perf_get_info_a034(&mut params, Some(&spec)),
        status::OK
    );
    let mut expected = reply;
    expected[6] = 0xa5;
    expected[7] = 0xa5;
    assert_eq!(params, expected);

    let mut params = [0xa5u8; 20];
    assert_eq!(ctrl_ext::perf_get_info_a034(&mut params, None), status::OK);
    let mut zeros = [0u8; 20];
    zeros[6] = 0xa5;
    zeros[7] = 0xa5;
    assert_eq!(params, zeros);

    let mut short = [0xa5u8; 19];
    assert_eq!(
        ctrl_ext::perf_get_info_a034(&mut short, Some(&spec)),
        status::INVALID_PARAM_STRUCT
    );
    assert_eq!(short, [0xa5u8; 19]);
}

/// `0x2080a709` (`_nv058610rm`) returns GPU+0x6b40 as a u64. Stock's HAL binder sets it to
/// 8,000,000 on Maxwell and 20,000,000 on Pascal and GV100; other chips keep 0 here.
#[test]
fn lpwr_get_feature_a709_reports_the_preinit_value() {
    use super::ctrl_ext::{lpwr_a709_value, lpwr_get_feature_a709};

    for (architecture, implementation, value) in [
        (0x110, 7, 8_000_000),
        (0x110, 8, 8_000_000),
        (0x120, 0, 8_000_000),
        (0x120, 4, 8_000_000),
        (0x120, 6, 8_000_000),
        (0x130, 0, 20_000_000),
        (0x130, 8, 20_000_000),
        (0x140, 0, 20_000_000),
        (0x120, 0xb, 0),
        (0x130, 0xb, 0),
        (0x160, 4, 0),
        (0x170, 2, 0),
    ] {
        assert_eq!(lpwr_a709_value(architecture, implementation), value);
    }

    let mut params = [0xaau8; 8];
    assert_eq!(lpwr_get_feature_a709(&mut params, 8_000_000), status::OK);
    assert_eq!(params, 8_000_000u64.to_le_bytes());
    let mut params = [0xaau8; 8];
    assert_eq!(lpwr_get_feature_a709(&mut params, 0), status::OK);
    assert_eq!(params, [0u8; 8]);
    let mut short = [0xaau8; 7];
    assert_eq!(
        lpwr_get_feature_a709(&mut short, 20_000_000),
        status::INVALID_PARAM_STRUCT
    );
    assert_eq!(short, [0xaau8; 7]);
}

/// `0x2080a02f` (`_nv058539rm`) and byte 9 of `0x20800a80` (`_nv058100rm`) both read
/// `perf+0x353` (`SLI_GPU_BOOST_SYNC`), which `_nv005850rm` initializes to 1 across discrete
/// Maxwell, Pascal, and GV100 chips and leaves 0 on Tegra/GSP-RM/unknown chips (#1383).
#[test]
fn perf_sli_gpu_boost_sync_matches_stock_across_chips() {
    use super::ctrl_ext::{
        internal_perf_get_8f1f0, perf_sli_gpu_boost_sync_default, CMD_INTERNAL_PERF_GET_8F1F0,
    };

    for (architecture, implementation, expected) in [
        (0x110, 7, 1),   // GM107
        (0x110, 8, 1),   // GM108
        (0x120, 0, 1),   // GM200
        (0x120, 4, 1),   // GM204
        (0x120, 6, 1),   // GM206
        (0x130, 0, 1),   // GP100
        (0x130, 2, 1),   // GP102
        (0x130, 4, 1),   // GP104
        (0x130, 6, 1),   // GP106
        (0x130, 7, 1),   // GP107
        (0x130, 8, 1),   // GP108
        (0x140, 0, 1),   // GV100
        (0x140, 0xb, 0), // GV11B (Tegra)
        (0x160, 2, 0),   // TU102 (GSP-RM)
        (0x170, 2, 0),   // GA102 (GSP-RM)
        (0, 0, 0),       // Unknown
    ] {
        assert_eq!(
            perf_sli_gpu_boost_sync_default(architecture, implementation),
            expected,
            "arch=0x{architecture:x} impl=0x{implementation:x}"
        );
    }

    let mut p = [0xaau8; 16];
    assert_eq!(internal_perf_get_8f1f0(&mut p, 1), status::OK);
    assert_eq!(&p[..9], &[0u8; 9]);
    assert_eq!(p[9], 1);
    assert_eq!(&p[10..], &[0xaau8; 6]);

    // End-to-end subdevice dispatch on GV100 returns 1 in both controls.
    // 0x20800a80 has flags 0xc0 (internal/kernel-only), so use KERNEL_MODESET_OWNER.
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let mut who = caller(0, false, 1);
    who.owner = crate::rmapi::server::KERNEL_MODESET_OWNER;
    let h_client = root(&mut node, &who);
    let block = device_block(h_client);
    let (res, h_dev) = alloc(&mut node, &who, h_client, CLASS_DEVICE, &block);
    assert_eq!(res, 0);
    let (res, h_sub) = alloc(&mut node, &who, h_dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(res, 0);
    let ctrl = |node: &mut Node, cmd: u32, buf: &mut [u8]| -> u32 {
        let mut req = [0u8; 0x20];
        req[0..4].copy_from_slice(&h_client.to_le_bytes());
        req[4..8].copy_from_slice(&h_sub.to_le_bytes());
        req[8..12].copy_from_slice(&cmd.to_le_bytes());
        req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        req[24..28].copy_from_slice(&(buf.len() as u32).to_le_bytes());
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let mut vec = buf.to_vec();
        let (rc, top) = escape_call(node, &call, &req, &mut vec);
        assert_eq!(rc, 0);
        buf.copy_from_slice(&vec);
        word(&top, 28)
    };
    let mut b1 = [0xaa];
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_BYTE_353, &mut b1), 0);
    assert_eq!(b1[0], 1);
    let mut b16 = [0xaau8; 16];
    assert_eq!(ctrl(&mut node, CMD_INTERNAL_PERF_GET_8F1F0, &mut b16), 0);
    assert_eq!(&b16[..9], &[0u8; 9]);
    assert_eq!(b16[9], 1);
    assert_eq!(&b16[10..], &[0xaau8; 6]);
}

/// `0x0080028c` (`_nv022208rm` -> `_nv030737rm`) returns `[1, 1, 1]` on discrete Maxwell GPUs
/// with > 250 MiB VRAM (`_nv005825rm` + `_nv040636rm`) and `NOT_SUPPORTED` elsewhere (#1383).
#[test]
fn dev_gpu_get_sparse_texture_compute_mode_matches_stock() {
    use super::ctrl_ext::dev_gpu_get_sparse_texture_compute_mode;

    // Maxwell with >= 251 MiB returns OK + [1, 1, 1].
    for (arch, imp) in [(0x110, 7), (0x110, 8), (0x120, 0), (0x120, 4), (0x120, 6)] {
        let mut p = [0xaau8; 12];
        assert_eq!(
            dev_gpu_get_sparse_texture_compute_mode(&mut p, arch, imp, 251 * 1024 * 1024),
            status::OK
        );
        assert_eq!((word(&p, 0), word(&p, 4), word(&p, 8)), (1, 1, 1));
    }

    // Maxwell with <= 250 MiB returns NOT_SUPPORTED without modifying params.
    let mut small = [0xaau8; 12];
    assert_eq!(
        dev_gpu_get_sparse_texture_compute_mode(&mut small, 0x110, 7, 250 * 1024 * 1024),
        status::NOT_SUPPORTED
    );
    assert_eq!(small, [0xaau8; 12]);

    // Pascal, Volta, Tegra, and GSP-RM return NOT_SUPPORTED even with large VRAM.
    for (arch, imp) in [(0x130, 0), (0x130, 4), (0x140, 0), (0x160, 2), (0, 0)] {
        let mut p = [0xaau8; 12];
        assert_eq!(
            dev_gpu_get_sparse_texture_compute_mode(&mut p, arch, imp, 16 * 1024 * 1024 * 1024),
            status::NOT_SUPPORTED
        );
        assert_eq!(p, [0xaau8; 12]);
    }

    // Short buffer returns INVALID_PARAM_STRUCT.
    let mut short = [0xaau8; 11];
    assert_eq!(
        dev_gpu_get_sparse_texture_compute_mode(&mut short, 0x110, 7, 2 * 1024 * 1024 * 1024),
        status::INVALID_PARAM_STRUCT
    );
}

#[test]
fn ctrl_ext_rea_handlers_match_580_oracle() {
    use super::ctrl_ext;

    // 1. Device controls (0x0080xxxx)
    let mut bif = [0xAAu8; 12];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_BIF_GET_PCIE_POWER_CONTROL_MASK, &mut bif),
        Some(status::OK)
    );
    assert_eq!(bif, [0, 0, 0, 0x80, 0, 0, 0, 0, 0, 0, 0, 0]);

    let mut vsw = [0u8; 12];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_GPU_GET_VIRTUALIZATION_SWITCH, &mut vsw),
        Some(status::NOT_SUPPORTED)
    );
    let mut aes = [0u8; 32];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_CIPHER_AES_ENCRYPT, &mut aes),
        Some(status::INVALID_DEVICE)
    );
    let mut sk = [0u8; 16];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_CIPHER_SESSION_KEY, &mut sk),
        Some(status::INVALID_DEVICE)
    );
    let mut sks = [0xAAu8; 4];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_CIPHER_SESSION_KEY_STATUS, &mut sks),
        Some(status::OK)
    );
    assert_eq!(sks, [0u8; 4]);

    let mut dma_bad = [0u8; 12];
    dma_bad[0..4].copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_DMA_GET_CAPS, &mut dma_bad),
        Some(status::INVALID_ARGUMENT)
    );
    let mut dma_ok = [0xAAu8; 12];
    dma_ok[0..4].copy_from_slice(&8u32.to_le_bytes());
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_DMA_GET_CAPS, &mut dma_ok),
        Some(status::OK)
    );
    assert_eq!(&dma_ok[4..12], &[0x19, 0, 0, 0, 0, 0, 0, 0]);

    let mut vas0 = 0u32.to_le_bytes();
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_DMA_SET_DEFAULT_VASPACE, &mut vas0),
        Some(status::OK)
    );
    let mut vas1 = 1u32.to_le_bytes();
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_DMA_SET_DEFAULT_VASPACE, &mut vas1),
        Some(status::NOT_SUPPORTED)
    );

    // 2. 0x20800a55 exact u16 device-ID lookup table (0x0301, 0x0201, miss)
    let mut id1 = [0x1f, 0x46, 0, 0, 0xAA, 0xAA];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_INTERNAL_LOOKUP_DEVID_0A55, &mut id1),
        Some(status::OK)
    );
    assert_eq!(&id1[4..6], &[0x01, 0x03]);

    let mut id2 = [0x13, 0x15, 0, 0, 0xAA, 0xAA];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_INTERNAL_LOOKUP_DEVID_0A55, &mut id2),
        Some(status::OK)
    );
    assert_eq!(&id2[4..6], &[0x01, 0x02]);

    let mut id3 = [0xb5, 0x1d, 0, 0, 0xAA, 0xAA];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_INTERNAL_LOOKUP_DEVID_0A55, &mut id3),
        Some(status::OK)
    );
    assert_eq!(&id3[4..6], &[0x00, 0xAA]);

    // 3. 0x20801352 FB compression caps
    let mut fb52 = [0xAAu8; 32];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_FB_GET_COMPRESSION_CAPS_1352, &mut fb52),
        Some(status::OK)
    );
    assert_eq!(u64::from_le_bytes(fb52[0..8].try_into().unwrap()), 0x18);
    assert_eq!(u64::from_le_bytes(fb52[8..16].try_into().unwrap()), 0x10);
    assert_eq!(u64::from_le_bytes(fb52[16..24].try_into().unwrap()), 0x20);
    assert_eq!(u32::from_le_bytes(fb52[24..28].try_into().unwrap()), 0);

    // 4. 0x2080a02e perf caps (flag=0 -> 0x02, flag=1 -> b & 0xfa)
    let mut p2e = [0xffu8, 0];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_PERF_GET_CAPS_A02E, &mut p2e),
        Some(status::OK)
    );
    assert_eq!(p2e, [0x02, 0]);
    let mut p2e_b = [0xffu8, 1];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_PERF_GET_CAPS_A02E, &mut p2e_b),
        Some(status::OK)
    );
    assert_eq!(p2e_b, [0xfa, 1]);

    // 5. 0x2080e0d0 perf limit validation
    let mut e0_bad = [0u8; 8];
    e0_bad[4..8].copy_from_slice(&5u32.to_le_bytes());
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_PERF_SET_LIMIT_E0D0, &mut e0_bad),
        Some(status::INVALID_ARGUMENT)
    );
    let mut e0_ok = [0u8; 8];
    e0_ok[4..8].copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_PERF_SET_LIMIT_E0D0, &mut e0_ok),
        Some(status::NOT_SUPPORTED)
    );

    // 6. 0x2080a635 pmgr query (>=6 sets word 1 to 1)
    let mut pm35 = [0u8; 28];
    pm35[0..4].copy_from_slice(&6u32.to_le_bytes());
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_PMGR_QUERY_A635, &mut pm35),
        Some(status::OK)
    );
    assert_eq!(u32::from_le_bytes(pm35[4..8].try_into().unwrap()), 1);

    // 7. 0x2080a70c lpwr counters (4 pairs, idx <= 3)
    let mut lp0c = [0xAAu8; 32];
    for i in 0..4u32 {
        lp0c[(i * 8) as usize..(i * 8 + 4) as usize].copy_from_slice(&i.to_le_bytes());
    }
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_LPWR_GET_COUNTERS_A70C, &mut lp0c),
        Some(status::OK)
    );
    for i in 0..4usize {
        assert_eq!(
            u32::from_le_bytes(lp0c[i * 8 + 4..i * 8 + 8].try_into().unwrap()),
            0
        );
    }
    lp0c[16..20].copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_LPWR_GET_COUNTERS_A70C, &mut lp0c),
        Some(status::INVALID_ARGUMENT)
    );

    // 8. 0x2080e805 exact byte preservation
    let mut e805 = [0xAAu8; 24];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_MISC_GET_STATS_E805, &mut e805),
        Some(status::OK)
    );
    assert_eq!(&e805[0..16], &[0u8; 16]);
    assert_eq!(e805[16], 0xAA);
    assert_eq!(&e805[17..21], &[0u8; 4]);
    assert_eq!(&e805[21..24], &[0xAAu8; 3]);

    // 9. Zero-fill + status controls (0x20800a5c, 0x20808524, 0x2080a0b2, 0x20803047, 0x20800ada)
    let mut buf_a5c = std::vec![0xAAu8; 2112];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_INTERNAL_ZERO_UNSUP_0A5C, &mut buf_a5c),
        Some(status::NOT_SUPPORTED)
    );
    assert!(buf_a5c.iter().all(|&b| b == 0));

    let mut t8524 = [0xAAu8; 4];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_THERM_GET_ZERO_8524, &mut t8524),
        Some(status::OK)
    );
    assert_eq!(t8524, [0u8; 4]);

    let mut b_a0b2 = [0u8; 4];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_PERF_GENERIC_A0B2, &mut b_a0b2),
        Some(status::UNKNOWN_ESCAPE)
    );
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_NVLINK_UNSUP_3047, &mut []),
        Some(status::NOT_SUPPORTED)
    );
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_INTERNAL_GSP_GET_LOG_0ADA, &mut []),
        Some(status::INVALID_STATE)
    );
    assert_eq!(ctrl_ext::dispatch(0xDEAD_BEEF, &mut []), None);
}

include!("dma_caps_vectors.rs");

/// `0x0080180d` (`_nv022162rm`): the cap byte follows the chip index. The vectors are the 580
/// instructions of `_nv005860rm` then `_nv022162rm` under Unicorn for chip indices 0..=127
/// (`tools/generate_dma_caps_oracle.py`).
#[test]
fn dma_get_caps_follows_the_chip_index() {
    use super::ctrl_ext;

    assert_eq!(DMA_CAPS_VECTORS.len(), 0x80);
    for &(index, original_status, table, flags) in DMA_CAPS_VECTORS {
        let mut params = [0xaau8; 12];
        params[..4].copy_from_slice(&8u32.to_le_bytes());
        let st = ctrl_ext::dev_dma_get_caps(&mut params, ctrl_ext::dma_caps(index));
        assert_eq!(st.0, original_status, "chip index {index:#x}");
        assert_eq!(params[4..], table, "chip index {index:#x}");
        // The handler reads exactly +0x12d, +0x12a, +0x12b and +0x12f.
        let from_flags = u8::from(flags[5] != 0)
            | u8::from(flags[2] != 0) << 2
            | u8::from(flags[3] != 0) << 3
            | u8::from(flags[7] != 0) << 4;
        assert_eq!(table[0], from_flags, "chip index {index:#x}");
    }
    // The fallback chip index is GV100's, which keeps the earlier reply.
    assert_eq!(
        ctrl_ext::dma_caps(ctrl_ext::DMA_CAPS_DEFAULT_CHIP_INDEX),
        0x19
    );

    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, false, 1);
    let client = root(&mut node, &who);
    let (rc, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &device_block(client));
    assert_eq!(rc, 0);
    let call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    for (boot0, caps) in [
        (0x1170_00a2, 0x15), // GM107
        (0x1180_00a1, 0x15), // GM108
        (0x1200_00a1, 0x1d), // GM200
        (0x1240_00a1, 0x1d), // GM204
        (0x1260_00a1, 0x1d), // GM206
        (0x1300_00a1, 0x19), // GP100
        (0x1340_00a1, 0x19), // GP104
        (0x1380_00a1, 0x19), // GP108
        (0x1400_00a1, 0x19), // GV100
        (0x12b0_00a1, 0x19), // GM20B (Tegra): not resolved
        (0x1640_00a1, 0x19), // TU104: not resolved
    ] {
        node.gpus.facts_mut(0xb300).unwrap().boot0 = boot0;
        let mut params = std::vec![0xaau8; 12];
        params[..4].copy_from_slice(&8u32.to_le_bytes());
        let mut req = [0u8; 0x20];
        req[0..4].copy_from_slice(&client.to_le_bytes());
        req[4..8].copy_from_slice(&device.to_le_bytes());
        req[8..12].copy_from_slice(&ctrl_ext::CMD_DEV_DMA_GET_CAPS.to_le_bytes());
        req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        req[24..28].copy_from_slice(&12u32.to_le_bytes());
        let (rc, top) = escape_call(&mut node, &call, &req, &mut params);
        assert_eq!((rc, word(&top, 28)), (0, 0), "boot0 {boot0:#x}");
        assert_eq!(params[4..], [caps, 0, 0, 0, 0, 0, 0, 0], "boot0 {boot0:#x}");
    }
}

#[test]
fn ctrl_ext2_rea_verified_handlers() {
    use crate::rmapi::ctrl_ext2;

    // 1. 0x20800807 BIOS SKU info: null-terminates 4x64B slots and returns INVALID_DATA (0x25)
    let mut b0807 = [0xAAu8; 256];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_BIOS_0807, &mut b0807),
        Some(status::INVALID_DATA)
    );
    assert_eq!(b0807[0], 0);
    assert_eq!(b0807[1], 0xAA);
    assert_eq!(b0807[64], 0);
    assert_eq!(b0807[128], 0);
    assert_eq!(b0807[192], 0);

    // 2. 0x20800aae & 0x20803038 NVLINK get/set state
    let mut nv0 = [0u8; 16];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_INTERNAL_0AAE, &mut nv0),
        Some(status::INVALID_STATE)
    );
    let mut nv1 = [0xAAu8; 16];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_NVLINK_3038, &mut nv1),
        Some(status::OK)
    );
    assert_eq!(&nv1[8..16], &[0xFFu8; 8]);

    // 3. 0x2080a00d & 0x2080a066 off16 validation
    let mut p0d = [0u8; 20];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_A00D, &mut p0d),
        Some(status::INVALID_PARAM_STRUCT)
    );
    p0d[16..20].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_A066, &mut p0d),
        Some(status::NOT_SUPPORTED)
    );

    // 4. 0x2080a028 & 0x2080a09f count validation (<= 32)
    let mut p28 = std::vec![0u8; 0x410];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_A028, &mut p28),
        Some(status::OK)
    );
    p28[8..12].copy_from_slice(&33u32.to_le_bytes());
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_A028, &mut p28),
        Some(status::INVALID_ARGUMENT)
    );
    let mut p9f = std::vec![0u8; 0x210];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_A09F, &mut p9f),
        Some(status::NOT_SUPPORTED)
    );
    p9f[0x20c..0x210].copy_from_slice(&33u32.to_le_bytes());
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_A09F, &mut p9f),
        Some(status::INVALID_ARGUMENT)
    );

    // 5. 0x2080a708 LPWR status -> 3u8, OK; 0x2080a704 -> 0u8, OK
    let mut lp08 = [0xAAu8; 1];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_LPWR_A7_A708, &mut lp08),
        Some(status::OK)
    );
    assert_eq!(lp08[0], 3);
    let mut lp04 = [0xAAu8; 1];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_LPWR_A7_A704, &mut lp04),
        Some(status::OK)
    );
    assert_eq!(lp04[0], 0);

    // 6. 0x2080e02c PERF set mode (0 -> OK, nonzero -> NOT_SUPPORTED)
    let mut e2c_0 = [0u8; 1];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_E0_E02C, &mut e2c_0),
        Some(status::OK)
    );
    let mut e2c_1 = [1u8; 1];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_E0_E02C, &mut e2c_1),
        Some(status::NOT_SUPPORTED)
    );

    // 7. Zero-fill & exact-status controls
    let mut g8161 = std::vec![0xAAu8; 952];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_GPU_81_8161, &mut g8161),
        Some(status::OK)
    );
    assert!(g8161.iter().all(|&b| b == 0));

    let mut a090 = [0xAAu8; 16];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_A090, &mut a090),
        Some(status::OK)
    );
    assert_eq!(&a090[0..4], &[0u8; 4]);
    assert_eq!(&a090[4..16], &[0xAAu8; 12]);

    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_DEV_CIPHER_1207, &mut []),
        Some(status::NOT_SUPPORTED)
    );
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_BIOS_080B, &mut []),
        Some(status::NOT_READY)
    );
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_INTERNAL_0AD4, &mut []),
        Some(status::INVALID_POINTER)
    );
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_LPWR_2802, &mut []),
        Some(status::INVALID_REQUEST)
    );
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_CE_2A11, &mut []),
        Some(status::INSUFFICIENT_RESOURCES)
    );
    assert_eq!(ctrl_ext2::dispatch(0xDEAD_BEEF, &mut []), None);
}

include!("pcie_power_control_vectors.rs");

/// `0x00800106` (`_nv022143rm`): the reply is what OBJBIF StateInitLocked (`_nv017792rm`) leaves
/// when no `PCIEPowerControl` or `RMSbiosEnableASPMDT` key is found. The vectors are the 580
/// instructions of `_nv017792rm` then `_nv022143rm` under Unicorn
/// (`tools/generate_pcie_power_control_oracle.py`).
#[test]
fn pcie_power_control_mask_is_the_no_key_reply() {
    use super::ctrl_ext;

    let (label, original_status, none) = PCIE_POWER_CONTROL_VECTORS[0];
    assert_eq!(label, "none");
    let mut params = [0xaau8; 12];
    let st = ctrl_ext::dev_bif_get_pcie_power_control_mask(&mut params);
    assert_eq!(st.0, original_status);
    for (i, word) in none.iter().enumerate() {
        assert_eq!(
            u32::from_le_bytes(params[4 * i..4 * i + 4].try_into().unwrap()),
            *word
        );
    }
    // Every found key gives a different reply: the value, and non-zero name and source codes.
    for &(label, status, reply) in &PCIE_POWER_CONTROL_VECTORS[1..] {
        assert_eq!(status, 0, "{label}");
        assert_ne!(reply, none, "{label}");
        assert!(reply[1] != 0 && reply[2] != 0, "{label}");
    }
    // Three key names, each from four sources, then the SBIOS key.
    assert_eq!(
        PCIE_POWER_CONTROL_QUERIES
            .iter()
            .filter(|(_, key)| key.starts_with("PCIEPowerControl"))
            .count(),
        12
    );
    // Too short a parameter block is refused before anything is written.
    let mut short = [0xaau8; 11];
    assert_eq!(
        ctrl_ext::dev_bif_get_pcie_power_control_mask(&mut short),
        status::INVALID_PARAM_STRUCT
    );
    assert_eq!(short, [0xaau8; 11]);

    // The Device control path gives the same reply on every chip nvdriver runs natively.
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    // 0x00800106 has flags 0x40 in control_table.rs (kernel-only under _nv054096rm, enforced in #1512).
    let mut who = caller(0, false, 1);
    who.owner = crate::rmapi::server::KERNEL_MODESET_OWNER;
    let client = root(&mut node, &who);
    let (rc, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &device_block(client));
    assert_eq!(rc, 0);
    let call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    for boot0 in [0x1170_00a2u32, 0x1240_00a1, 0x1340_00a1, 0x1400_00a1] {
        node.gpus.facts_mut(0xb300).unwrap().boot0 = boot0;
        let mut params = std::vec![0xaau8; 12];
        let mut req = [0u8; 0x20];
        req[0..4].copy_from_slice(&client.to_le_bytes());
        req[4..8].copy_from_slice(&device.to_le_bytes());
        req[8..12]
            .copy_from_slice(&ctrl_ext::CMD_DEV_BIF_GET_PCIE_POWER_CONTROL_MASK.to_le_bytes());
        req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        req[24..28].copy_from_slice(&12u32.to_le_bytes());
        let (rc, top) = escape_call(&mut node, &call, &req, &mut params);
        assert_eq!((rc, word(&top, 28)), (0, 0), "boot0 {boot0:#x}");
        assert_eq!(
            params[..],
            [0, 0, 0, 0x80, 0, 0, 0, 0, 0, 0, 0, 0],
            "boot0 {boot0:#x}"
        );
    }
}

#[test]
fn ctrl_ext3_and_ctrl_ext4_rea_verified_handlers() {
    use crate::rmapi::{ctrl_ext3, ctrl_ext4};

    // 1. 0x20800112 (mask 0x1f00_0001 -> OK, 0 -> INVALID_POINTER)
    let mut b0112 = [0u8; 12];
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_GPU_0112, &mut b0112),
        Some(status::INVALID_POINTER)
    );
    b0112[0] = 1;
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_GPU_0112, &mut b0112),
        Some(status::OK)
    );

    // 2. 0x20800162 (byte 0 = 0, byte 17 = 1, OK)
    let mut b0162 = [0xAAu8; 18];
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_GPU_0162, &mut b0162),
        Some(status::OK)
    );
    assert_eq!(b0162[0], 0);
    assert_eq!(b0162[17], 1);
    assert_eq!(b0162[1], 0xAA);

    // 3. 0x20800194 & 0x2080133b (off0 == 0 -> NOT_SUPPORTED, else INVALID_ARGUMENT)
    let mut z4 = [0u8; 8];
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_GPU_0194, &mut z4),
        Some(status::NOT_SUPPORTED)
    );
    z4[0] = 1;
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_FB_133B, &mut z4),
        Some(status::INVALID_ARGUMENT)
    );

    // 4. 0x20800ab3 (9 u64s at stride 16: all 0 -> INVALID_STATE, any nonzero -> INVALID_OBJECT)
    let mut b_ab3 = [0u8; 144];
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_INTERNAL_0AB3, &mut b_ab3),
        Some(status::INVALID_STATE)
    );
    b_ab3[16] = 1;
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_INTERNAL_0AB3, &mut b_ab3),
        Some(status::INVALID_OBJECT)
    );

    // 5. 0x20800adc (clears [8], [12..16], [16], [20..24], returns NOT_SUPPORTED)
    let mut b_adc = [0xAAu8; 24];
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_INTERNAL_0ADC, &mut b_adc),
        Some(status::NOT_SUPPORTED)
    );
    assert_eq!(b_adc[8], 0);
    assert_eq!(&b_adc[12..16], &[0u8; 4]);
    assert_eq!(b_adc[16], 0);
    assert_eq!(&b_adc[20..24], &[0u8; 4]);
    assert_eq!(b_adc[0], 0xAA);

    // 6. 0x20803039 (writes NVLINK fields at [0x60..0xaa], OK)
    let mut b3039 = [0xAAu8; 176];
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_NVLINK_3039, &mut b3039),
        Some(status::OK)
    );
    assert_eq!(&b3039[0x60..0x64], &[0u8; 4]);
    assert_eq!(b3039[0x68], 1);
    assert_eq!(b3039[0x80], 1);
    assert_eq!(b3039[0x98], 1);
    assert_eq!(b3039[0xa8], 0);
    assert_eq!(b3039[0xa9], 0);

    // 7. 0x20803b01 & 0x20803b02 (off 0x108 > 0x20 -> INVALID_ARGUMENT, else writes 0x56 at 0x104)
    let mut b3b = [0u8; 268];
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_BIF3B_3B01, &mut b3b),
        Some(status::NOT_SUPPORTED)
    );
    assert_eq!(
        u32::from_le_bytes([b3b[0x104], b3b[0x105], b3b[0x106], b3b[0x107]]),
        0x56
    );
    b3b[0x108] = 0x21;
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_BIF3B_3B02, &mut b3b),
        Some(status::INVALID_ARGUMENT)
    );

    // 8. 0x2080a703 (GV100 LPWR masks: u32@0=0xff, u32@8=0, u32@12=0x7b)
    let mut ba703 = [0xAAu8; 16];
    assert_eq!(
        ctrl_ext4::dispatch(ctrl_ext4::CMD_LPWR_A7_A703, &mut ba703),
        Some(status::OK)
    );
    assert_eq!(
        u32::from_le_bytes([ba703[0], ba703[1], ba703[2], ba703[3]]),
        0xff
    );
    assert_eq!(
        u32::from_le_bytes([ba703[8], ba703[9], ba703[10], ba703[11]]),
        0
    );
    assert_eq!(
        u32::from_le_bytes([ba703[12], ba703[13], ba703[14], ba703[15]]),
        0x7b
    );

    // 9. 0x2080a072 (1|2 -> u32@4=1, OK; else INVALID_ARGUMENT)
    let mut ba072 = [0u8; 8];
    assert_eq!(
        ctrl_ext4::dispatch(ctrl_ext4::CMD_PERF_A072, &mut ba072),
        Some(status::INVALID_ARGUMENT)
    );
    ba072[0] = 1;
    assert_eq!(
        ctrl_ext4::dispatch(ctrl_ext4::CMD_PERF_A072, &mut ba072),
        Some(status::OK)
    );
    assert_eq!(
        u32::from_le_bytes([ba072[4], ba072[5], ba072[6], ba072[7]]),
        1
    );

    // 10. 0x2080e0d6 (byte0==0 -> INVALID_STATE; byte1>8 -> INVALID_ARGUMENT; valid -> OK)
    let mut be0d6 = [0u8; 68];
    assert_eq!(
        ctrl_ext4::dispatch(ctrl_ext4::CMD_PERF_E0_E0D6, &mut be0d6),
        Some(status::INVALID_STATE)
    );
    be0d6[0] = 1;
    be0d6[1] = 9;
    assert_eq!(
        ctrl_ext4::dispatch(ctrl_ext4::CMD_PERF_E0_E0D6, &mut be0d6),
        Some(status::INVALID_ARGUMENT)
    );
    be0d6[1] = 1;
    assert_eq!(
        ctrl_ext4::dispatch(ctrl_ext4::CMD_PERF_E0_E0D6, &mut be0d6),
        Some(status::OK)
    );

    // 11. Zero-fill controls in ctrl_ext3 & ctrl_ext4
    let mut b0aaf = [0xAAu8; 3];
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_INTERNAL_0AAF, &mut b0aaf),
        Some(status::OK)
    );
    assert_eq!(b0aaf, [0, 0, 0]);
    let mut ba702 = [0xAAu8; 4];
    assert_eq!(
        ctrl_ext4::dispatch(ctrl_ext4::CMD_LPWR_A7_A702, &mut ba702),
        Some(status::OK)
    );
    assert_eq!(ba702, [0, 0, 0, 0]);

    // 12. Unknown command returns None
    assert_eq!(ctrl_ext3::dispatch(0xDEAD_BEEF, &mut []), None);
    assert_eq!(ctrl_ext4::dispatch(0xDEAD_BEEF, &mut []), None);
}

#[test]
fn ctrl_ext5_and_ext6_rea_verified_handlers() {
    use crate::rmapi::{ctrl_ext5, ctrl_ext6};

    // 1. 0x00802007 (0 -> INVALID_REQUEST, nonzero -> INVALID_STATE)
    let mut b1 = [0u8; 1];
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_DEV_INTERNAL_2007, &mut b1),
        Some(status::INVALID_REQUEST)
    );
    b1[0] = 1;
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_DEV_INTERNAL_2007, &mut b1),
        Some(status::INVALID_STATE)
    );

    // 2. 0x00802009 (0 -> INVALID_REQUEST, nonzero -> OK)
    b1[0] = 0;
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_DEV_INTERNAL_2009, &mut b1),
        Some(status::INVALID_REQUEST)
    );
    b1[0] = 1;
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_DEV_INTERNAL_2009, &mut b1),
        Some(status::OK)
    );

    // 3. 0x00809910 (writes 2 at [0], OK) & 0x00809905/0x00809906 (zero-fill [0], OK)
    b1[0] = 0xAA;
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_DEV_PERF99_9910, &mut b1),
        Some(status::OK)
    );
    assert_eq!(b1[0], 2);
    b1[0] = 0xAA;
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_DEV_PERF99_9905, &mut b1),
        Some(status::OK)
    );
    assert_eq!(b1[0], 0);

    // 4. 0x2080018b (zeroes u32@0x24, returns NOT_SUPPORTED)
    let mut b40 = [0xAAu8; 40];
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_GPU_018B, &mut b40),
        Some(status::NOT_SUPPORTED)
    );
    assert_eq!(&b40[0x24..0x28], &[0u8; 4]);
    assert_eq!(b40[0], 0xAA);

    // 5. 0x20800a81 (writes u32@0 = 1, OK) & 0x20800a98 (0 -> ILLEGAL_ACTION, nz -> OK)
    let mut b4 = [0xAAu8; 4];
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_INTERNAL_0A81, &mut b4),
        Some(status::OK)
    );
    assert_eq!(u32::from_le_bytes(b4), 1);
    b1[0] = 0;
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_INTERNAL_0A98, &mut b1),
        Some(status::ILLEGAL_ACTION)
    );
    b1[0] = 1;
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_INTERNAL_0A98, &mut b1),
        Some(status::OK)
    );

    // 6. 0x20800abf (u32@0x30==0 || u32@0x48==0 -> INVALID_ARGUMENT, else INVALID_STATE)
    let mut b96 = [0u8; 96];
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_INTERNAL_0ABF, &mut b96),
        Some(status::INVALID_ARGUMENT)
    );
    b96[0x30] = 1;
    b96[0x48] = 1;
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_INTERNAL_0ABF, &mut b96),
        Some(status::INVALID_STATE)
    );

    // 7. 0x20801109 (0 -> OK, >0x100 -> INVALID_PARAM_STRUCT)
    let mut b1109 = [0u8; 16];
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_FIFO_1109, &mut b1109),
        Some(status::OK)
    );
    b1109[0..4].copy_from_slice(&0x101u32.to_le_bytes());
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_FIFO_1109, &mut b1109),
        Some(status::INVALID_PARAM_STRUCT)
    );

    // 8. 0x20801121 (0 -> NOT_SUPPORTED, nz -> INVALID_ARGUMENT)
    let mut b1121 = [0u8; 24];
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_FIFO_1121, &mut b1121),
        Some(status::NOT_SUPPORTED)
    );
    b1121[0] = 1;
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_FIFO_1121, &mut b1121),
        Some(status::INVALID_ARGUMENT)
    );

    // 9. 0x20801346 (0 -> NvStatus(0x10006), >0x78 -> INVALID_ARGUMENT)
    let mut b1346 = [0u8; 16];
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_FB_1346, &mut b1346),
        Some(nv_rs_abi::NvStatus(0x10006))
    );
    b1346[0] = 0x79;
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_FB_1346, &mut b1346),
        Some(status::INVALID_ARGUMENT)
    );

    // 10. 0x20801351 (u32@24 <= 0x40 -> OK, > 0x40 -> INVALID_ARGUMENT)
    let mut b1351 = [0u8; 32];
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_FB_1351, &mut b1351),
        Some(status::OK)
    );
    b1351[24] = 0x41;
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_FB_1351, &mut b1351),
        Some(status::INVALID_ARGUMENT)
    );

    // 11. 0x2080303b, 0x20803044, 0x20803088 NVLink handlers
    let mut b303b = [0xAAu8; 32];
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_NVLINK_303B, &mut b303b),
        Some(status::OK)
    );
    assert_eq!(b303b[8], 1);
    assert_eq!(&b303b[20..24], &[0u8; 4]);

    let mut b3088 = [0xAAu8; 56];
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_NVLINK_3088, &mut b3088),
        Some(status::OK)
    );
    assert_eq!(&b3088[4..14], &[0u8; 10]);
    assert_eq!(
        u32::from_le_bytes([b3088[24], b3088[25], b3088[26], b3088[27]]),
        2
    );
    assert_eq!(&b3088[48..52], &[0u8; 4]);

    // 12. Unknown command returns None
    assert_eq!(ctrl_ext5::dispatch(0xDEAD_BEEF, &mut []), None);
    assert_eq!(ctrl_ext6::dispatch(0xDEAD_BEEF, &mut []), None);
}

#[test]
fn ctrl_ext7_and_ext8_rea_verified_handlers() {
    use super::{ctrl_ext7, ctrl_ext8};

    // 1. 0x00000104 (_nv019692rm): 4x 0xffffffff + "Unknown\0" at 20, 52, 84, 116
    let mut b104 = [0xAAu8; 152];
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0104, &mut b104),
        Some(status::OK)
    );
    assert_eq!(&b104[0..16], &[0xffu8; 16]);
    assert_eq!(&b104[20..28], b"Unknown\0");
    assert_eq!(&b104[116..124], b"Unknown\0");
    assert_eq!(&b104[148..152], &[0u8; 4]);

    // 2. 0x00000108 (_nv019693rm): 18 system classes
    let mut b108 = [0xAAu8; 132];
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0108, &mut b108),
        Some(status::OK)
    );
    assert_eq!(
        u32::from_le_bytes([b108[0], b108[1], b108[2], b108[3]]),
        0x11
    );
    assert_eq!(
        u32::from_le_bytes([b108[4], b108[5], b108[6], b108[7]]),
        0x900e
    );
    assert_eq!(
        u32::from_le_bytes([b108[68], b108[69], b108[70], b108[71]]),
        0xcb33
    );

    // 3. 0x00000110 (_nv019722rm): 0 -> INVALID_REQUEST, 1 -> OK, else -> INVALID_ARGUMENT
    let mut b110 = [0u8; 12];
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0110, &mut b110),
        Some(status::INVALID_REQUEST)
    );
    b110[0] = 1;
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0110, &mut b110),
        Some(status::OK)
    );
    b110[0] = 2;
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0110, &mut b110),
        Some(status::INVALID_ARGUMENT)
    );

    // 4. 0x00000137 (_nv019736rm): version tuple (1, 0x12, 1, 0x1a)
    let mut b137 = [0xAAu8; 16];
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0137, &mut b137),
        Some(status::OK)
    );
    assert_eq!(&b137[0..8], &[1, 0, 0x12, 0, 1, 0, 0x1a, 0]);
    assert_eq!(&b137[8..16], &[0u8; 8]);

    // 5. 0x00000204 (_nv019624rm) & 0x00000210 (_nv019641rm)
    let mut b204 = [0xAAu8; 4];
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0204, &mut b204),
        Some(status::OK)
    );
    assert_eq!(u32::from_le_bytes(b204), 1);

    let mut b210 = [0u8; 24];
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0210, &mut b210),
        Some(status::OK)
    );
    assert_eq!(u32::from_le_bytes([b210[0], b210[1], b210[2], b210[3]]), 1);
    b210.fill(0xAA);
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0210, &mut b210),
        Some(status::INVALID_ARGUMENT)
    );

    // 6. 0x20801354 (_nv057680rm): bytes [0]=0, [1]=1, zeroes [8..24]
    let mut b1354 = [0xAAu8; 24];
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_SUBDEV_1354, &mut b1354),
        Some(status::OK)
    );
    assert_eq!(b1354[0], 0);
    assert_eq!(b1354[1], 1);
    assert_eq!(&b1354[8..24], &[0u8; 16]);

    // 7. 0x20810101 (_nv017859rm): 0xdeadbeef -> 0xffffffff + OK, else 0xffff
    let mut b8101 = [0u8; 4];
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_SUBBIN_0101, &mut b8101),
        Some(nv_rs_abi::NvStatus(0xffff))
    );
    b8101.copy_from_slice(&0xdead_beefu32.to_le_bytes());
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_SUBBIN_0101, &mut b8101),
        Some(status::OK)
    );
    assert_eq!(u32::from_le_bytes(b8101), 0xffff_ffff);

    // 8. 0x208f0704 (_nv022575rm): 0/1 -> u32@4=0 + OK, else 0x2c
    let mut b0704 = [0u8; 8];
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_DIAG_0704, &mut b0704),
        Some(status::OK)
    );
    b0704[0] = 2;
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_DIAG_0704, &mut b0704),
        Some(nv_rs_abi::NvStatus(0x2c))
    );

    // 9. 0x30f10101 & 0x30f10106 GSYNC handlers
    let mut b30f1 = [0xAAu8; 8];
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_GSYNC_0101, &mut b30f1),
        Some(status::OK)
    );
    assert_eq!(u64::from_le_bytes(b30f1), 1);

    let mut b30f6 = [0xAAu8; 52];
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_GSYNC_0106, &mut b30f6),
        Some(status::OK)
    );
    assert_eq!(&b30f6[0..4], &[0xffu8; 4]);
    assert_eq!(&b30f6[48..52], &[0u8; 4]);

    // 10. 0x83de0408 (_nv056718rm) & 0xa081011b (_nv060550rm)
    let mut b83 = [0u8; 8];
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_DBG_0408, &mut b83),
        Some(status::OK)
    );
    b83[4] = 101;
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_DBG_0408, &mut b83),
        Some(status::INVALID_ARGUMENT)
    );

    let mut ba0 = [0xAAu8; 56];
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_VGPUCFG_011B, &mut ba0),
        Some(status::OK)
    );
    assert_eq!(ba0[0], 0);
    assert_eq!(&ba0[2..4], &[0xff, 0xff]);

    // 11. Unknown command returns None
    assert_eq!(ctrl_ext7::dispatch(0xDEAD_BEEF, &mut []), None);
    assert_eq!(ctrl_ext8::dispatch(0xDEAD_BEEF, &mut []), None);
}

#[test]
fn ctrl_ext9_and_ext10_complete_100pct_580_table() {
    use crate::rmapi::{client, control_table, ctrl_ext10, ctrl_ext9, gpu};
    use std::collections::BTreeSet;

    // 1. Verify 100.0% coverage of all 2,096 unique control IDs in 580.178.04 control_table::METHODS
    //    across gpu::IMPLEMENTED (2,077) + client::IMPLEMENTED (19 in table) with 0 duplicates.
    let table_ids: BTreeSet<u32> = control_table::METHODS.iter().map(|m| m.id).collect();
    assert_eq!(table_ids.len(), 2096);

    let mut seen = BTreeSet::new();
    for &id in &gpu::IMPLEMENTED {
        assert!(seen.insert(id), "duplicate in gpu::IMPLEMENTED: 0x{id:08x}");
        assert!(
            table_ids.contains(&id),
            "gpu::IMPLEMENTED id 0x{id:08x} missing from control_table"
        );
    }
    let mut client_in_table = 0usize;
    for &id in &client::IMPLEMENTED {
        if table_ids.contains(&id) {
            assert!(
                seen.insert(id),
                "overlap between client::IMPLEMENTED and gpu::IMPLEMENTED: 0x{id:08x}"
            );
            client_in_table += 1;
        }
    }
    assert_eq!(gpu::IMPLEMENTED.len(), 2077);
    assert_eq!(client_in_table, 19);
    assert_eq!(seen.len(), 2096);
    assert_eq!(seen, table_ids);

    // 2. ctrl_ext9 Display Common (0x0073xxxx) REA-verified handlers
    let mut b0101 = [0xAAu8; 2];
    assert_eq!(
        ctrl_ext9::dispatch(ctrl_ext9::CMD_DISP73_0101, &mut b0101),
        Some(status::OK)
    );
    assert_eq!(b0101, [0, 0]);

    let mut b0103 = [0xAAu8; 32];
    assert_eq!(
        ctrl_ext9::dispatch(ctrl_ext9::CMD_DISP73_0103, &mut b0103),
        Some(status::INVALID_ARGUMENT)
    );
    assert_eq!(&b0103[8..12], &[0xff; 4]);
    assert_eq!(&b0103[12..14], &[0, 0]);
    assert_eq!(&b0103[16..24], &[0xff; 8]);
    assert_eq!(b0103[24], 0);
    assert_eq!(&b0103[28..32], &[0xff; 4]);

    let mut b0111 = [0xAAu8; 8];
    assert_eq!(
        ctrl_ext9::dispatch(ctrl_ext9::CMD_DISP73_0111, &mut b0111),
        Some(status::OK)
    );
    assert_eq!(
        u32::from_le_bytes([b0111[4], b0111[5], b0111[6], b0111[7]]),
        2
    );

    let mut b1153 = [0u8; 12];
    assert_eq!(
        ctrl_ext9::dispatch(ctrl_ext9::CMD_DISP73_1153, &mut b1153),
        Some(status::NOT_SUPPORTED)
    );
    assert_eq!(&b1153[8..12], &[0xff; 4]);
    let mut b1153_bad = [0xAAu8; 12];
    assert_eq!(
        ctrl_ext9::dispatch(ctrl_ext9::CMD_DISP73_1153, &mut b1153_bad),
        Some(status::INVALID_ARGUMENT)
    );
    assert_eq!(&b1153_bad[8..12], &[0xAA; 4]);

    let mut b0102 = [0u8; 12];
    assert_eq!(
        ctrl_ext9::dispatch(ctrl_ext9::CMD_DISP73_0102, &mut b0102),
        Some(status::OK)
    );
    b0102[0] = 1;
    assert_eq!(
        ctrl_ext9::dispatch(ctrl_ext9::CMD_DISP73_0102, &mut b0102),
        Some(status::INVALID_ARGUMENT)
    );

    // 3. ctrl_ext10 Remaining Class controls REA-verified handlers
    let mut b2082 = 0xDEAD_BEEFu32.to_le_bytes();
    assert_eq!(
        ctrl_ext10::dispatch(ctrl_ext10::CMD_CLS_2082_0101, &mut b2082),
        Some(status::OK)
    );
    assert_eq!(u32::from_le_bytes(b2082), 0xF0F0_F0F0);
    let mut b2082_bad = [0u8; 4];
    assert_eq!(
        ctrl_ext10::dispatch(ctrl_ext10::CMD_CLS_2082_0101, &mut b2082_bad),
        Some(nv_rs_abi::NvStatus(0xffff))
    );

    assert_eq!(
        ctrl_ext10::dispatch(ctrl_ext10::CMD_CLS_000F_0101, &mut []),
        Some(status::OK)
    );
    assert_eq!(
        ctrl_ext10::dispatch(ctrl_ext10::CMD_CLS_CBCA_0102, &mut []),
        Some(status::OK)
    );
    let mut bc365 = [0xAAu8; 4];
    assert_eq!(
        ctrl_ext10::dispatch(ctrl_ext10::CMD_CLS_C365_0105, &mut bc365),
        Some(status::OK)
    );
    assert_eq!(bc365, [0; 4]);

    let mut bf804 = [0xAAu8; 528];
    assert_eq!(
        ctrl_ext10::dispatch(ctrl_ext10::CMD_CLS_00F8_0104, &mut bf804),
        Some(status::INVALID_ARGUMENT)
    );
    assert_eq!(&bf804[0x208..0x20a], &[0, 0]);

    // 4. Unknown command returns None
    assert_eq!(ctrl_ext9::dispatch(0xDEAD_BEEF, &mut []), None);
    assert_eq!(ctrl_ext10::dispatch(0xDEAD_BEEF, &mut []), None);
}

#[test]
fn status_code_escape_tracks_adapter_state() {
    // NV_ESC_STATUS_CODE against the stock recording
    // (reports/vfio-guest-0000_29_00_0-stock.log): a PCI-address miss is rm_ioctl's
    // EINVAL with the block untouched (the oracle's `nv_get_adapter_state` -> 0x1f); a
    // hit reports NV_ERR_INVALID_STATE until the device node opens and NV_OK after it.
    let mut node = Node::new();
    node.gpus.add(v100(0)).unwrap();
    let call = Call {
        caller: caller(0, false, 0),
        escape: escape::STATUS_CODE,
        control_node: true,
    };
    let query = |node: &mut Node, domain: u32, bus: u8, slot: u8| -> (i32, u32) {
        let mut request = [0u8; 12];
        request[0..4].copy_from_slice(&domain.to_le_bytes());
        request[4] = bus;
        request[5] = slot;
        request[8..12].copy_from_slice(&0xdddd_ddddu32.to_le_bytes());
        let (result, top) = escape_call(node, &call, &request, &mut Vec::new());
        (result, word(&top, 8))
    };

    // Device node never opened: NV_ERR_INVALID_STATE in the status field, ioctl OK.
    assert_eq!(query(&mut node, 0, 0xb3, 0), (0, status::INVALID_STATE.0));
    // No adapter at that address: rm_ioctl non-zero, status field untouched.
    assert_eq!(query(&mut node, 0, 0xb3, 1), (-22, 0xdddd_dddd));
    // Device node open: NV_OK.
    node.gpus.open(0).unwrap();
    assert_eq!(query(&mut node, 0, 0xb3, 0), (0, status::OK.0));
}

#[test]
fn wave6_live_fbpa_ecc_controls_and_truthful_telemetry() {
    use crate::rmapi::nvml_ctrl;

    // 1. 0x2080b400 aggregate DRAM SBE/DBE counts at NV2080_ECC_UNITS_DRAM (unit 9, 0x168),
    //    leaving unit 0 (LRF / Register File at 0x000) cleanly at zero (#289).
    let mut agg = [0xffu8; 1440];
    assert_eq!(
        nvml_ctrl::ecc_aggregate_error_counts_with_dram(true, 11, 2, &mut agg),
        status::OK
    );
    assert_eq!(word(&agg, 0x000), 0x3); // LRF valid
    assert_eq!(word(&agg, 0x008), 0); // LRF correctedTotal stays 0
    assert_eq!(word(&agg, 0x018), 0); // LRF uncorrectedTotal stays 0
    assert_eq!(word(&agg, 0x168), 0x1); // DRAM (unit 9) valid
    assert_eq!(word(&agg, 0x170), 11); // DRAM correctedTotalCounts (SBE)
    assert_eq!(word(&agg, 0x178), 0); // DRAM correctedUniqueCounts
    assert_eq!(word(&agg, 0x180), 2); // DRAM uncorrectedTotalCounts (DBE)
    assert_eq!(word(&agg, 0x188), 0); // DRAM uncorrectedUniqueCounts

    // 2. 0x2080b402 detailed per-partition DRAM SBE/DBE counts (unit 9 = DRAM, subloc 0 only)
    let mut per_sbe = [0u16; 16];
    let mut per_dbe = [0u16; 16];
    per_sbe[3] = 7;
    per_dbe[3] = 1;
    let mut det = [0u8; 56];
    det[0..4].copy_from_slice(&9u32.to_le_bytes()); // unit = DRAM (9)
    det[4..8].copy_from_slice(&3u32.to_le_bytes()); // location = partition 3
    det[8..12].copy_from_slice(&0u32.to_le_bytes()); // sublocation = 0
    assert_eq!(
        nvml_ctrl::ecc_detailed_error_counts_with_dram(true, &per_sbe, &per_dbe, &mut det),
        status::OK
    );
    assert_eq!(word(&det, 0x10), 0x1);
    assert_eq!(word(&det, 0x18), 7); // correctedTotalCounts (SBE)
    assert_eq!(word(&det, 0x20), 0); // correctedUniqueCounts
    assert_eq!(word(&det, 0x28), 1); // uncorrectedTotalCounts (DBE)
    assert_eq!(word(&det, 0x30), 0); // uncorrectedUniqueCounts

    // Sublocation 1 must return 0 so NVML summing sublocations 0+1 does not double-count,
    // and unit 0 (LRF) must not leak DRAM counts.
    let mut det_sub1 = [0u8; 56];
    det_sub1[0..4].copy_from_slice(&9u32.to_le_bytes());
    det_sub1[4..8].copy_from_slice(&3u32.to_le_bytes());
    det_sub1[8..12].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        nvml_ctrl::ecc_detailed_error_counts_with_dram(true, &per_sbe, &per_dbe, &mut det_sub1),
        status::OK
    );
    assert_eq!((word(&det_sub1, 0x18), word(&det_sub1, 0x28)), (0, 0));

    let mut det_lrf = [0u8; 56];
    det_lrf[4..8].copy_from_slice(&3u32.to_le_bytes()); // unit = 0 (LRF)
    assert_eq!(
        nvml_ctrl::ecc_detailed_error_counts_with_dram(true, &per_sbe, &per_dbe, &mut det_lrf),
        status::OK
    );
    assert_eq!((word(&det_lrf, 0x18), word(&det_lrf, 0x28)), (0, 0));

    // 3. 0xc3e10101 `_nv029277rm` exact 1552-byte layout: { u64 dbe (+0), u64 sbe (+8) } (#289)
    let mut fb = [0xAAu8; 0x610];
    assert_eq!(
        nvml_ctrl::fb_ecc_get_errors_with_dram(true, &per_sbe, &per_dbe, &mut fb),
        status::OK
    );
    assert_eq!(word(&fb, 0x00), 4);
    assert_eq!(word(&fb, 0x04), 2);
    assert_eq!(word(&fb, 0x08), 16);
    assert_eq!(word(&fb, 0x0c), 0);
    let part3_off = (5 + 3 * 6) * 16;
    assert_eq!(word(&fb, part3_off), 1); // +0x00 = uncorrected (DBE)
    assert_eq!(word(&fb, part3_off + 8), 7); // +0x08 = corrected (SBE)
    assert_eq!(word(&fb, 16), 0); // L2 slot zeroed, not 0xAAAAAAAA

    // 3b. Session-volatile baseline: sticky FBPA latches from prior loads start at 0,
    //     only new errors increment volatile counts, and external hardware clears reset baseline.
    let mut facts = GpuFacts::new(0x1400_00a1, 0x1db1_10de, 0x1249_10de, 0xa1);
    let mut raw_sbe = [0u16; 16];
    let mut raw_dbe = [0u16; 16];
    raw_sbe[9] = 2305;
    raw_dbe[9] = 1830;
    facts.update_live_ecc_snapshot(&raw_sbe, &raw_dbe);
    assert_eq!((facts.live_ecc_dram_sbe, facts.live_ecc_dram_dbe), (0, 0));
    assert_eq!(
        (
            facts.live_ecc_per_fbpa_sbe[9],
            facts.live_ecc_per_fbpa_dbe[9]
        ),
        (0, 0)
    );
    raw_sbe[9] = 2308;
    raw_dbe[9] = 1831;
    facts.update_live_ecc_snapshot(&raw_sbe, &raw_dbe);
    assert_eq!((facts.live_ecc_dram_sbe, facts.live_ecc_dram_dbe), (3, 1));
    assert_eq!(
        (
            facts.live_ecc_per_fbpa_sbe[9],
            facts.live_ecc_per_fbpa_dbe[9]
        ),
        (3, 1)
    );
    // Hardware latch cleared externally -> subsequent counts report directly from 0.
    raw_sbe[9] = 2;
    raw_dbe[9] = 0;
    facts.update_live_ecc_snapshot(&raw_sbe, &raw_dbe);
    assert_eq!((facts.live_ecc_dram_sbe, facts.live_ecc_dram_dbe), (2, 0));

    // 4. Truthful telemetry: live_power_mw == 0 -> NOT_SUPPORTED; absent InfoROM -> NOT_SUPPORTED
    let mut pwr = std::vec![0u8; 16916];
    assert_eq!(
        nvml_ctrl::pmgr_pwr_monitor_status_with_mw(0, &mut pwr),
        status::NOT_SUPPORTED
    );
    let mut oem = [0xAAu8; 136];
    assert_eq!(
        nvml_ctrl::gpu_oem_board_info(&mut oem),
        status::NOT_SUPPORTED
    );
    let mut img = [0xAAu8; 16];
    assert_eq!(
        nvml_ctrl::gpu_inforom_image_version(&mut img),
        status::NOT_SUPPORTED
    );

    // 5. Multi-arch short name string (no hardcoded "GV100GL-A")
    let mut s = [0u8; 64];
    assert_eq!(
        gpu_short_name_string(&GpuFacts::new(0x1400_00a1, 0, 0, 0xa1), &mut s),
        status::OK
    );
    assert_eq!(&s[..9], b"GV100GL-A");
    assert_eq!(
        gpu_short_name_string(&GpuFacts::new(0x1720_00a1, 0, 0, 0xa1), &mut s),
        status::OK
    );
    assert_eq!(&s[..5], b"GA10x");
    assert_eq!(
        gpu_short_name_string(&GpuFacts::new(0x1920_00a1, 0, 0, 0xa1), &mut s),
        status::OK
    );
    assert_eq!(&s[..5], b"AD10x");
}

#[test]
fn wave7_all_remaining_rm_escapes_and_unknown_alloc_memory_class() {
    let mut node = Node::new();
    node.gpus.add(v100(0)).unwrap();
    node.gpus.open(0).unwrap();

    // Create a root client on the control node (hRoot=0, hParent=0, hNew=0, hClass=0x41).
    let mut alloc_root = [0u8; 0x30];
    alloc_root[12..16].copy_from_slice(&0x41u32.to_le_bytes());
    let ctl = Call {
        caller: caller(0x7001, false, 1),
        escape: escape::RM_ALLOC,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &ctl, &alloc_root, &mut Vec::new());
    assert_eq!((rc, word(&top, 40)), (0, status::OK.0));
    let client = word(&top, 8);

    // 1. 0x27 RM_ALLOC_MEMORY with unknown class returns NV_ERR_INVALID_CLASS in top[40..44] (rc 0).
    let mut alloc_mem = [0u8; 0x38];
    alloc_mem[0..4].copy_from_slice(&client.to_le_bytes());
    alloc_mem[12..16].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    let dev_call = Call {
        caller: caller(0x7001, false, 1),
        escape: escape::RM_ALLOC_MEMORY,
        control_node: false,
    };
    let (rc, top) = escape_call(&mut node, &dev_call, &alloc_mem, &mut Vec::new());
    assert_eq!((rc, word(&top, 40)), (0, status::INVALID_CLASS.0));

    // 2. 0x4d RM_ACCESS_REGISTRY -> OBJECT_NOT_FOUND at +0x40 (rc 0).
    let mut reg = [0u8; 0x48];
    reg[0..4].copy_from_slice(&client.to_le_bytes());
    let reg_call = Call {
        caller: caller(0x7001, false, 1),
        escape: escape::RM_ACCESS_REGISTRY,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &reg_call, &reg, &mut Vec::new());
    assert_eq!((rc, word(&top, 0x40)), (0, status::OBJECT_NOT_FOUND.0));

    // 3. 0x41 RM_IDLE_CHANNELS -> OK at +0x30 (rc 0).
    let mut idle = [0u8; 0x38];
    idle[0..4].copy_from_slice(&client.to_le_bytes());
    let idle_call = Call {
        caller: caller(0x7001, false, 1),
        escape: escape::RM_IDLE_CHANNELS,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &idle_call, &idle, &mut Vec::new());
    assert_eq!((rc, word(&top, 0x30)), (0, status::OK.0));

    // 4. 0x4a RM_VID_HEAP_CONTROL (unknown function) -> NOT_SUPPORTED at +0x14 (rc 0).
    let mut heap = [0u8; 0xb8];
    heap[0..4].copy_from_slice(&client.to_le_bytes());
    heap[8..12].copy_from_slice(&99u32.to_le_bytes());
    let heap_call = Call {
        caller: caller(0x7001, false, 1),
        escape: escape::RM_VID_HEAP_CONTROL,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &heap_call, &heap, &mut Vec::new());
    assert_eq!((rc, word(&top, 0x14)), (0, status::NOT_SUPPORTED.0));

    // 5. 0x5f LOCKLESS_DIAGNOSTIC: non-admin -> INSUFFICIENT_PERMISSIONS, admin -> NOT_SUPPORTED at +0x04.
    let diag = std::vec![0u8; 0x3c34];
    let diag_user = Call {
        caller: caller(0x7001, false, 1),
        escape: escape::LOCKLESS_DIAGNOSTIC,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &diag_user, &diag, &mut Vec::new());
    assert_eq!((rc, word(&top, 4)), (0, status::INSUFFICIENT_PERMISSIONS.0));
    let diag_admin = Call {
        caller: caller(0x7001, true, 1),
        escape: escape::LOCKLESS_DIAGNOSTIC,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &diag_admin, &diag, &mut Vec::new());
    assert_eq!((rc, word(&top, 4)), (0, status::NOT_SUPPORTED.0));

    // 6. Legacy escapes 0x32, 0x33, 0x37, 0x38, 0x39 return NOT_SUPPORTED at exact status_offset.
    for &(esc, sz, ctl_node, st_off, expected_st) in &[
        (
            escape::RM_CONFIG_GET,
            0x14usize,
            false,
            0x10usize,
            status::NOT_SUPPORTED.0,
        ),
        (
            escape::RM_CONFIG_SET,
            0x18,
            false,
            0x14,
            status::NOT_SUPPORTED.0,
        ),
        (
            escape::RM_CONFIG_GET_EX,
            0x20,
            false,
            0x18,
            status::NOT_SUPPORTED.0,
        ),
        (
            escape::RM_CONFIG_SET_EX,
            0x20,
            false,
            0x18,
            status::NOT_SUPPORTED.0,
        ),
        (
            escape::RM_I2C_ACCESS,
            0x20,
            false,
            0x18,
            status::NOT_SUPPORTED.0,
        ),
    ] {
        let mut req = std::vec![0u8; sz];
        req[0..4].copy_from_slice(&client.to_le_bytes());
        let c = Call {
            caller: caller(0x7001, false, 1),
            escape: esc,
            control_node: ctl_node,
        };
        let (rc, top) = escape_call(&mut node, &c, &req, &mut Vec::new());
        assert_eq!((esc, rc, word(&top, st_off)), (esc, 0, expected_st));
    }

    // 7. ContextDma escapes 0x54 (RM_ALLOC_CONTEXT_DMA2) and 0x59 (RM_BIND_CONTEXT_DMA) validate
    //    their memory / ctx_dma handles and return OBJECT_NOT_FOUND when zero/absent.
    for &(esc, sz, st_off) in &[
        (escape::RM_ALLOC_CONTEXT_DMA2, 0x38usize, 0x30usize),
        (escape::RM_BIND_CONTEXT_DMA, 0x10, 0x0c),
    ] {
        let mut req = std::vec![0u8; sz];
        req[0..4].copy_from_slice(&client.to_le_bytes());
        let c = Call {
            caller: caller(0x7001, false, 1),
            escape: esc,
            control_node: true,
        };
        let (rc, top) = escape_call(&mut node, &c, &req, &mut Vec::new());
        assert_eq!(
            (esc, rc, word(&top, st_off)),
            (esc, 0, status::OBJECT_NOT_FOUND.0)
        );
    }
}

#[test]
fn vulkan_rm_escapes_controls_and_usermode_bar0_parity() {
    use super::client;
    use super::memory;

    let alloc_obj = |node: &mut Node,
                     who: Caller,
                     h_root: u32,
                     h_parent: u32,
                     h_new: u32,
                     class: u32,
                     params: &[u8]|
     -> u32 {
        let mut req = [0u8; 0x30];
        req[0..4].copy_from_slice(&h_root.to_le_bytes());
        req[4..8].copy_from_slice(&h_parent.to_le_bytes());
        req[8..12].copy_from_slice(&h_new.to_le_bytes());
        req[12..16].copy_from_slice(&class.to_le_bytes());
        if !params.is_empty() {
            req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
            req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
        }
        let call = Call {
            caller: who,
            escape: escape::RM_ALLOC,
            control_node: true,
        };
        let mut p = params.to_vec();
        let (rc, top) = escape_call(node, &call, &req, &mut p);
        assert_eq!(rc, 0);
        word(&top, 40)
    };

    let ctrl_call = |node: &mut Node,
                     who: Caller,
                     h_client: u32,
                     h_obj: u32,
                     cmd: u32,
                     params: &mut [u8]|
     -> u32 {
        let mut req = [0u8; 32];
        req[0..4].copy_from_slice(&h_client.to_le_bytes());
        req[4..8].copy_from_slice(&h_obj.to_le_bytes());
        req[8..12].copy_from_slice(&cmd.to_le_bytes());
        if !params.is_empty() {
            req[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
            req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
        }
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let mut p = params.to_vec();
        let (rc, top) = escape_call(node, &call, &req, &mut p);
        assert_eq!(rc, 0);
        params.copy_from_slice(&p[..params.len()]);
        word(&top, 28)
    };

    // Several architecture fixtures are alive together. Keep their large
    // fixed-capacity Node tables off the default test-thread stack.
    let setup = |boot0: u32| -> (Box<Node>, u32, u32, u32) {
        let mut node = Box::new(Node::new());
        let mut g = v100(0);
        let mut facts = GpuFacts::new(boot0, 0x25a2_10de, 0x10de_25a2, 0xa1);
        facts.video = Some(memory::VideoRegion {
            base: 0x0100_0000,
            last: 0x0fff_ffff,
        });
        g.facts = Some(facts);
        node.gpus.add(g).unwrap();
        node.gpus.open(0).unwrap();
        let c = caller(0x9001, false, 1);
        let cl = root(&mut node, &c);
        let dev = 0xbeef_0001u32;
        assert_eq!(
            alloc_obj(&mut node, c, cl, cl, dev, CLASS_DEVICE, &[0u8; 56]),
            status::OK.0
        );
        let sub = 0xbeef_0002u32;
        assert_eq!(
            alloc_obj(&mut node, c, cl, dev, sub, CLASS_SUBDEVICE, &[0u8; 4]),
            status::OK.0
        );
        (node, cl, dev, sub)
    };

    // 1. VOLTA_USERMODE_A (0xc361) maps BAR0+0x81_0000 on Volta vs BAR0+0xbb_0000 on Ampere GSP-RM.
    {
        let (mut v_node, v_cl, _, v_sub) = setup(0x1400_00a1); // GV100
        let (mut a_node, a_cl, _, a_sub) = setup(0x1770_00a1); // GA107
        let c = caller(0x9001, false, 1);
        assert_eq!(
            alloc_obj(
                &mut v_node,
                c,
                v_cl,
                v_sub,
                0xc361_0001,
                memory::CLASS_USERMODE,
                &[]
            ),
            status::OK.0
        );
        assert_eq!(
            alloc_obj(
                &mut a_node,
                c,
                a_cl,
                a_sub,
                0xc361_0001,
                memory::CLASS_USERMODE,
                &[]
            ),
            status::OK.0
        );
        let v_mem = v_node.classes.memory.find(v_cl, 0xc361_0001).unwrap();
        let a_mem = a_node.classes.memory.find(a_cl, 0xc361_0001).unwrap();
        match v_mem.backing {
            memory::Backing::Register { offset, .. } => assert_eq!(offset, 0x81_0000),
            other => panic!("expected Register backing on GV100, got {other:?}"),
        }
        match a_mem.backing {
            memory::Backing::Register { offset, .. } => assert_eq!(offset, 0xbb_0000),
            other => panic!("expected Register backing on GA107, got {other:?}"),
        }
    }

    // BLACKWELL_USERMODE_A (0xc761) on a GB205: the doorbell in BAR1 when bBar1Mapping asks for it, as libcuda does.
    {
        let (mut node, cl, _, sub) = setup(0x1b50_00a1);
        let c = caller(0x9001, false, 1);
        for (handle, params) in [(0xc761_0001u32, [1u8, 0]), (0xc761_0002, [0, 0])] {
            assert_eq!(
                alloc_obj(&mut node, c, cl, sub, handle, 0xc761, &params),
                status::OK.0
            );
            match node.classes.memory.find(cl, handle).unwrap().backing {
                memory::Backing::Register { offset, bar1, .. } => {
                    assert_eq!((offset, bar1), (0xbb_0000, params[0] != 0))
                }
                other => panic!("expected Register backing on GB205, got {other:?}"),
            }
        }
    }

    // BLACKWELL_INLINE_TO_MEMORY_A (0xcd40) below a channel (0xca6f) on a GB205.
    {
        let (mut node, cl, dev, _) = setup(0x1b50_00a1);
        let c = caller(0x9001, false, 1);
        for (parent, handle, class, bytes) in [
            (dev, 0xbeef_0100u32, 0xca6f, 368),
            (0xbeef_0100, 0xbeef_cd40, 0xcd40, 16),
        ] {
            assert_eq!(
                alloc_obj(
                    &mut node,
                    c,
                    cl,
                    parent,
                    handle,
                    class,
                    &[0u8; 368][..bytes]
                ),
                status::OK.0
            );
        }
    }

    // 2. Root controls 0x102 (CPU_INFO), 0x204 (DEVICE_IDS), 0x301 (GSYNC_ATTACHED_IDS).
    let (mut node, cl, dev, sub) = setup(0x1770_00a1);
    let c = caller(0x9001, false, 1);
    let mut cpu_info = [0u8; 108];
    // Unprobed host CPU info returns NOT_SUPPORTED rather than fabricating values.
    assert_eq!(
        ctrl_call(
            &mut node,
            c,
            cl,
            cl,
            client::CMD_SYSTEM_CPU_INFO,
            &mut cpu_info
        ),
        status::NOT_SUPPORTED.0
    );
    let mut host_cpu = client::HostCpuInfo::new();
    host_cpu.cpu_type = 0x10;
    host_cpu.capabilities = 0x0001_583b;
    host_cpu.clock_mhz = 3200;
    host_cpu.l2_data_cache_kb = 2048;
    host_cpu.data_cache_line_bytes = 64;
    host_cpu.num_logical_cpus = 16;
    host_cpu.num_physical_cpus = 8;
    host_cpu.cores_on_die = 8;
    host_cpu.name[..11].copy_from_slice(b"Test Xeon\0\0");
    host_cpu.family = 6;
    host_cpu.model = 0x55;
    host_cpu.stepping = 4;
    node.gpus.props.cpu_info = host_cpu;
    node.gpus.props.cpu_info_valid = true;
    assert_eq!(
        ctrl_call(
            &mut node,
            c,
            cl,
            cl,
            client::CMD_SYSTEM_CPU_INFO,
            &mut cpu_info
        ),
        status::OK.0
    );
    assert_eq!(word(&cpu_info, 0x00), 0x10);
    assert_eq!(word(&cpu_info, 0x08), 3200);
    assert_eq!(word(&cpu_info, 0x18), 16);
    assert_eq!(word(&cpu_info, 0x1c), 8);
    assert_eq!(&cpu_info[0x20..0x29], b"Test Xeon");

    let mut dev_ids = [0u8; 4];
    assert_eq!(
        ctrl_call(&mut node, c, cl, cl, client::CMD_DEVICE_IDS, &mut dev_ids),
        status::OK.0
    );
    assert_eq!(word(&dev_ids, 0), 1);

    let mut gsync = [0u8; 16];
    assert_eq!(
        ctrl_call(
            &mut node,
            c,
            cl,
            cl,
            client::CMD_GSYNC_ATTACHED_IDS,
            &mut gsync
        ),
        status::OK.0
    );
    assert_eq!(word(&gsync, 0), 0xffff_ffff);
    assert_eq!(word(&gsync, 12), 0xffff_ffff);

    // 3. NV_ESC_RM_VID_HEAP_CONTROL (0x4a): ALLOC_SIZE.
    let mut heap = [0u8; 0xb8];
    let mem_h = 0x5000_0001u32;
    heap[0x00..0x04].copy_from_slice(&cl.to_le_bytes());
    heap[0x04..0x08].copy_from_slice(&dev.to_le_bytes());
    heap[0x08..0x0c].copy_from_slice(&2u32.to_le_bytes()); // ALLOC_SIZE
    heap[0x28..0x2c].copy_from_slice(&1u32.to_le_bytes()); // owner
    heap[0x2c..0x30].copy_from_slice(&mem_h.to_le_bytes()); // hMemory
    heap[0x34..0x38].copy_from_slice(&0x0000_4000u32.to_le_bytes()); // FLAG_HANDLE_PROVIDED
    heap[0x58..0x60].copy_from_slice(&0x1_0000u64.to_le_bytes()); // size = 64 KiB
    let heap_call = Call {
        caller: c,
        escape: escape::RM_VID_HEAP_CONTROL,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &heap_call, &heap, &mut Vec::new());
    assert_eq!((rc, word(&top, 0x14)), (0, status::OK.0));
    assert!(node.classes.memory.find(cl, mem_h).is_some());

    // 4. NV_ESC_RM_ALLOC_CONTEXT_DMA2 (0x54) + NV_ESC_RM_BIND_CONTEXT_DMA (0x59).
    let ctx_h = 0x5000_0002u32;
    let mut ctx_req = [0u8; 0x38];
    ctx_req[0x00..0x04].copy_from_slice(&cl.to_le_bytes());
    ctx_req[0x04..0x08].copy_from_slice(&dev.to_le_bytes());
    ctx_req[0x08..0x0c].copy_from_slice(&ctx_h.to_le_bytes());
    ctx_req[0x0c..0x10].copy_from_slice(&2u32.to_le_bytes()); // NV01_CONTEXT_DMA
    ctx_req[0x18..0x1c].copy_from_slice(&mem_h.to_le_bytes()); // hMemory (+24)
    ctx_req[0x20..0x28].copy_from_slice(&0x1000u64.to_le_bytes()); // offset (+32)
    ctx_req[0x28..0x30].copy_from_slice(&0x0fffu64.to_le_bytes()); // limit (+40)
    let ctx_call = Call {
        caller: c,
        escape: escape::RM_ALLOC_CONTEXT_DMA2,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &ctx_call, &ctx_req, &mut Vec::new());
    assert_eq!((rc, word(&top, 0x30)), (0, status::OK.0));
    assert_eq!(
        node.classes.resolve_memory_with_offset(cl, ctx_h),
        (mem_h, 0x1000)
    );

    // Allocate a real channel (TSG + GA10x GPFIFO) for channel-binding checks.
    let tsg_h = 0x5000_0080u32;
    let ch_h = 0x5000_0081u32;
    assert_eq!(
        alloc_obj(&mut node, c, cl, dev, tsg_h, 0xa06c, &[0u8; 64]),
        status::OK.0
    );
    assert_eq!(
        alloc_obj(&mut node, c, cl, tsg_h, ch_h, 0xc56f, &[0u8; 64]),
        status::OK.0
    );

    // Non-channel target (Device) must fail RM_BIND_CONTEXT_DMA with INVALID_OBJECT_HANDLE;
    // a real channel with NV01_CONTEXT_DMA (0x2) returns NOT_SUPPORTED while HW bind is unavailable.
    let mut bind_req = [0u8; 0x10];
    bind_req[0x00..0x04].copy_from_slice(&cl.to_le_bytes());
    bind_req[0x04..0x08].copy_from_slice(&dev.to_le_bytes());
    bind_req[0x08..0x0c].copy_from_slice(&ctx_h.to_le_bytes());
    let bind_call = Call {
        caller: c,
        escape: escape::RM_BIND_CONTEXT_DMA,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &bind_call, &bind_req, &mut Vec::new());
    assert_eq!((rc, word(&top, 0x0c)), (0, status::INVALID_OBJECT_HANDLE.0));
    bind_req[0x04..0x08].copy_from_slice(&ch_h.to_le_bytes());
    let (rc, top) = escape_call(&mut node, &bind_call, &bind_req, &mut Vec::new());
    assert_eq!((rc, word(&top, 0x0c)), (0, status::NOT_SUPPORTED.0));

    // 5. NV_SEMAPHORE_SURFACE (0xda) BIND_CHANNEL / UNBIND_CHANNEL + NV_MEMORY_MAPPER (0xfe).
    let sem_h = 0x5000_0003u32;
    let mut sem_p = [0u8; 16];
    sem_p[0..4].copy_from_slice(&mem_h.to_le_bytes());
    assert_eq!(
        alloc_obj(
            &mut node,
            c,
            cl,
            sub,
            sem_h,
            CLASS_SEMAPHORE_SURFACE,
            &sem_p
        ),
        status::OK.0
    );
    // Positive bind/unbind using a real channel handle:
    let mut bind_ch = [0u8; 40];
    bind_ch[0..4].copy_from_slice(&ch_h.to_le_bytes());
    bind_ch[4..8].copy_from_slice(&1u32.to_le_bytes());
    bind_ch[8..12].copy_from_slice(&12u32.to_le_bytes()); // NV2080_NOTIFIERS_GR0
    assert_eq!(
        ctrl_call(&mut node, c, cl, sem_h, 0x00da_0002, &mut bind_ch),
        status::OK.0
    );
    assert_eq!(
        ctrl_call(&mut node, c, cl, sem_h, 0x00da_0006, &mut bind_ch),
        status::OK.0
    );
    // Wrong-type target (Device) must be rejected with INVALID_OBJECT_HANDLE:
    bind_ch[0..4].copy_from_slice(&dev.to_le_bytes());
    assert_eq!(
        ctrl_call(&mut node, c, cl, sem_h, 0x00da_0002, &mut bind_ch),
        status::INVALID_OBJECT_HANDLE.0
    );
    assert_eq!(
        ctrl_call(&mut node, c, cl, sem_h, 0x00da_0006, &mut bind_ch),
        status::INVALID_OBJECT_HANDLE.0
    );
    // Too many notify indices (> 8) on a valid channel must fail with INVALID_PARAMETER:
    bind_ch[0..4].copy_from_slice(&ch_h.to_le_bytes());
    bind_ch[4..8].copy_from_slice(&9u32.to_le_bytes());
    assert_eq!(
        ctrl_call(&mut node, c, cl, sem_h, 0x00da_0002, &mut bind_ch),
        status::INVALID_PARAMETER.0
    );
    bind_ch[0..4].copy_from_slice(&0xdead_0000u32.to_le_bytes());
    bind_ch[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        ctrl_call(&mut node, c, cl, sem_h, 0x00da_0002, &mut bind_ch),
        status::INVALID_OBJECT_HANDLE.0
    );

    // 5b. NVOS32_FUNCTION_ALLOC_TILED_PITCH_HEIGHT (6) exact nvos.h layout + NVOS32_FUNCTION_INFO (5)
    //     largest-free-block base vs heap base.
    let tiled_h = 0x5000_0082u32;
    let mut tiled = [0u8; 0xb8];
    tiled[0x00..0x04].copy_from_slice(&cl.to_le_bytes());
    tiled[0x04..0x08].copy_from_slice(&dev.to_le_bytes());
    tiled[0x08..0x0c].copy_from_slice(&6u32.to_le_bytes()); // ALLOC_TILED_PITCH_HEIGHT
    tiled[0x28..0x2c].copy_from_slice(&1u32.to_le_bytes()); // owner
    tiled[0x2c..0x30].copy_from_slice(&tiled_h.to_le_bytes()); // hMemory
    tiled[0x34..0x38].copy_from_slice(&0x0000_4000u32.to_le_bytes()); // FLAG_HANDLE_PROVIDED
    tiled[0x38..0x3c].copy_from_slice(&64u32.to_le_bytes()); // height = 64
    tiled[0x3c..0x40].copy_from_slice(&256u32.to_le_bytes()); // pitch = 256 -> size = 16 KiB
    let (rc, top) = escape_call(&mut node, &heap_call, &tiled, &mut Vec::new());
    assert_eq!((rc, word(&top, 0x14)), (0, status::OK.0));
    assert_eq!(word(&top, 0x3c), 256); // pitch echoed at +0x3c
    let tiled_size = u64::from_le_bytes(top[0x58..0x60].try_into().unwrap());
    assert!(tiled_size >= 64 * 256);
    assert!(node.classes.memory.find(cl, tiled_h).is_some());

    // Info (func 5) must return Info.offset == start of largest free block (> Info.base when head is allocated).
    let mut info_req = [0u8; 0xb8];
    info_req[0x00..0x04].copy_from_slice(&cl.to_le_bytes());
    info_req[0x04..0x08].copy_from_slice(&dev.to_le_bytes());
    info_req[0x08..0x0c].copy_from_slice(&5u32.to_le_bytes()); // NVOS32_FUNCTION_INFO
    let (rc, top) = escape_call(&mut node, &heap_call, &info_req, &mut Vec::new());
    assert_eq!((rc, word(&top, 0x14)), (0, status::OK.0));
    let info_offset = u64::from_le_bytes(top[0x30..0x38].try_into().unwrap());
    let info_base = u64::from_le_bytes(top[0x40..0x48].try_into().unwrap());
    assert!(info_offset > info_base);

    // 5c. Duplicated externally owned VA spaces must synchronize set_page_directory commit & revoke.
    let ext_va_a = 0x5000_0083u32;
    let ext_va_b = 0x5000_0084u32;
    let mut vas_p = [0u8; 0x38];
    vas_p[0x00..0x04].copy_from_slice(&0u32.to_le_bytes()); // index = 0 (new)
    vas_p[0x04..0x08].copy_from_slice(&crate::rmapi::vaspace::FLAG_EXTERNALLY_OWNED.to_le_bytes());
    assert_eq!(
        alloc_obj(&mut node, c, cl, dev, ext_va_a, 0x90f1, &vas_p),
        status::OK.0
    );
    let pd = crate::rmapi::channel::PageDir {
        address: 0x1000_0000,
        entries: 512,
        sysmem: false,
    };
    assert_eq!(
        node.classes.set_page_directory(cl, ext_va_a, Some(pd)),
        status::OK
    );
    let mut dup_req = [0u8; 28];
    dup_req[0..4].copy_from_slice(&cl.to_le_bytes());
    dup_req[4..8].copy_from_slice(&dev.to_le_bytes());
    dup_req[8..12].copy_from_slice(&ext_va_b.to_le_bytes());
    dup_req[12..16].copy_from_slice(&cl.to_le_bytes());
    dup_req[16..20].copy_from_slice(&ext_va_a.to_le_bytes());
    let dup_call = Call {
        caller: c,
        escape: escape::RM_DUP_OBJECT,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &dup_call, &dup_req, &mut Vec::new());
    assert_eq!((rc, word(&top, 24)), (0, status::OK.0));
    assert_eq!(node.classes.page_directory(cl, ext_va_b), Some(pd));
    assert_eq!(
        node.classes.set_page_directory(cl, ext_va_a, None),
        status::OK
    );
    assert_eq!(node.classes.page_directory(cl, ext_va_a), None);
    assert_eq!(node.classes.page_directory(cl, ext_va_b), None);

    // 5d. A GSP-RM VA space starting inside the kernel context-buffer reservation (>= 0xf0_0000_0000)
    //     must return NO_MEMORY rather than panicking on reversed heap bounds.
    let high_vas = 0x5000_0085u32;
    let mut high_vas_p = [0u8; 0x38];
    high_vas_p[0x08..0x10].copy_from_slice(&0x0000_0001_0000_0000u64.to_le_bytes()); // vaSize (+8)
    high_vas_p[0x28..0x30].copy_from_slice(&0x0000_00f0_0000_0000u64.to_le_bytes()); // vaBase (+40)
    assert_eq!(
        alloc_obj(&mut node, c, cl, dev, high_vas, 0x90f1, &high_vas_p),
        status::OK.0
    );
    let mut high_virt = [0u8; memory::PARAMS];
    high_virt[0..4].copy_from_slice(&1u32.to_le_bytes()); // owner
    high_virt[8..12].copy_from_slice(&0x0008_0000u32.to_le_bytes()); // FLAG_VIRTUAL
    high_virt[64..72].copy_from_slice(&0x1000u64.to_le_bytes()); // size
    high_virt[108..112].copy_from_slice(&high_vas.to_le_bytes()); // hVASpace
    assert_eq!(
        alloc_obj(
            &mut node,
            c,
            cl,
            dev,
            0x5000_0086,
            memory::CLASS_VIRTUAL,
            &high_virt
        ),
        status::NO_MEMORY.0
    );

    let mapper_h = 0x5000_0004u32;
    let mut mapper_p = [0u8; 24];
    mapper_p[0..4].copy_from_slice(&sem_h.to_le_bytes());
    assert_eq!(
        alloc_obj(&mut node, c, cl, sub, mapper_h, 0x00fe, &mapper_p),
        status::OK.0
    );

    // 6. NV01_MEMORY_LOCAL_PRIVILEGED (0x3f): the BAR0 register window, allowed for
    //    unprivileged callers too. The stock userspace GL driver issues exactly this
    //    RM_ALLOC_MEMORY (class 0x3f, 0x10000 B) inside eglCreateContext as a normal
    //    user, and stock RM permits it ([O] ioctl trace, round 38: root status 0x0;
    //    uid-1000 got 0x1b here and eglCreateContext failed with EGL_BAD_ALLOC).
    //    CPU mapping past the 64 KiB compatibility window still requires admin.
    assert_eq!(
        alloc_obj(&mut node, c, cl, dev, 0x5000_003f, 0x3f, &[]),
        status::OK.0
    );
    let admin = caller(0x9001, true, 1);
    assert_eq!(
        alloc_obj(&mut node, admin, cl, dev, 0x5000_0040, 0x3f, &[]),
        status::OK.0
    );
    let mut map_priv = [0u8; 0x38];
    map_priv[0..4].copy_from_slice(&cl.to_le_bytes());
    map_priv[4..8].copy_from_slice(&dev.to_le_bytes());
    map_priv[8..12].copy_from_slice(&0x5000_003fu32.to_le_bytes());
    map_priv[16..24].copy_from_slice(&0x1_0000u64.to_le_bytes());
    map_priv[24..32].copy_from_slice(&0x1000u64.to_le_bytes());
    let mut empty_map = Vec::new();
    let (_, map_r) = escape_call(
        &mut node,
        &Call {
            caller: c,
            escape: escape::RM_MAP_MEMORY,
            control_node: true,
        },
        &map_priv,
        &mut empty_map,
    );
    assert_eq!(word(&map_r, 40), status::PROTECTION_FAULT.0);

    // 7. Duplicated FERMI_VASPACE_A (0x90f1) handles share ONE extent set so virtual allocations
    //    through the original and duplicate handles cannot overlap.
    let vas1 = 0x5000_0010u32;
    let mut vas_p = [0u8; 56];
    vas_p[0..4].copy_from_slice(&0u32.to_le_bytes()); // NV_VASPACE_ALLOCATION_INDEX_GPU_NEW
    vas_p[8..16].copy_from_slice(&0x0000_0000_1000_0000u64.to_le_bytes()); // vaSize
    vas_p[40..48].copy_from_slice(&0x0000_0000_0010_0000u64.to_le_bytes()); // vaBase
    assert_eq!(
        alloc_obj(&mut node, c, cl, dev, vas1, 0x90f1, &vas_p),
        status::OK.0
    );
    let vas2 = 0x5000_0011u32;
    let mut dup_req = [0u8; 28];
    dup_req[0..4].copy_from_slice(&cl.to_le_bytes());
    dup_req[4..8].copy_from_slice(&dev.to_le_bytes());
    dup_req[8..12].copy_from_slice(&vas2.to_le_bytes());
    dup_req[12..16].copy_from_slice(&cl.to_le_bytes());
    dup_req[16..20].copy_from_slice(&vas1.to_le_bytes());
    let dup_call = Call {
        caller: c,
        escape: escape::RM_DUP_OBJECT,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &dup_call, &dup_req, &mut Vec::new());
    assert_eq!((rc, word(&top, 24)), (0, status::OK.0));

    let mut v1_p = [0u8; memory::PARAMS];
    v1_p[0..4].copy_from_slice(&1u32.to_le_bytes()); // owner
    v1_p[8..12].copy_from_slice(&0x0008_0400u32.to_le_bytes()); // VIRTUAL | LAZY
    v1_p[64..72].copy_from_slice(&0x10_0000u64.to_le_bytes()); // 1 MiB
    v1_p[108..112].copy_from_slice(&vas1.to_le_bytes());
    assert_eq!(
        alloc_obj(
            &mut node,
            c,
            cl,
            dev,
            0x5000_0020,
            memory::CLASS_VIRTUAL,
            &v1_p
        ),
        status::OK.0
    );
    let mut v2_p = v1_p;
    v2_p[108..112].copy_from_slice(&vas2.to_le_bytes());
    assert_eq!(
        alloc_obj(
            &mut node,
            c,
            cl,
            dev,
            0x5000_0021,
            memory::CLASS_VIRTUAL,
            &v2_p
        ),
        status::OK.0
    );
    let r1 = match node.classes.memory.find(cl, 0x5000_0020).unwrap().backing {
        memory::Backing::Virtual { range: Some(r), .. } => r,
        other => panic!("expected Virtual range 1, got {other:?}"),
    };
    let r2 = match node.classes.memory.find(cl, 0x5000_0021).unwrap().backing {
        memory::Backing::Virtual { range: Some(r), .. } => r,
        other => panic!("expected Virtual range 2, got {other:?}"),
    };
    assert!(
        r1.last < r2.base || r2.last < r1.base,
        "duplicated VA-space handles produced overlapping ranges: {r1:?} vs {r2:?}"
    );

    // 8. NV_ESC_RM_MAP_MEMORY_DMA through a ContextDma with nonzero offset maps `eff_offset`.
    struct RecordVramMap(Vec<(u64, u64, u64, u8)>);
    impl crate::rmapi::channel::Engine for RecordVramMap {
        fn present(&self, _: u32) -> bool {
            false
        }
        fn kernel_ids(&mut self, _: u32) -> crate::rmapi::channel::KernelIds {
            crate::rmapi::channel::KernelIds {
                channel_blocks: 0,
                groups: 0,
                channels: 0,
            }
        }
        fn engine_runlist(&mut self, _: u32, _: u32) -> Option<u32> {
            None
        }
        fn ramfc_policy(&mut self, _: u32) -> crate::rmapi::channel::RamfcPolicy {
            crate::rmapi::channel::RamfcPolicy {
                flag_3f9: false,
                engine_mode_84c: None,
                subdevice: 0,
            }
        }
        fn timestamp(&mut self, _: u32) -> [u32; 2] {
            [0, 0]
        }
        fn dummy_page(&mut self, _: u32) -> Option<u64> {
            None
        }
        fn method_buffers_alloc(
            &mut self,
            _: u32,
            _: u32,
        ) -> Result<[u64; crate::rmapi::channel::RUNQUEUES], nv_rs_abi::NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn method_buffers_free(&mut self, _: u32, _: u32) {}
        fn instance_alloc(
            &mut self,
            _: u32,
            _: u32,
        ) -> Result<crate::rmapi::channel::Instance, nv_rs_abi::NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn instance_free(&mut self, _: u32, _: u32, _: crate::rmapi::channel::Instance) {}
        fn instance_begin(
            &mut self,
            _: u32,
            _: crate::rmapi::channel::Instance,
            _: crate::rmapi::channel::Phase,
        ) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn instance_end(
            &mut self,
            _: u32,
            _: crate::rmapi::channel::Instance,
            _: crate::rmapi::channel::Phase,
        ) {
        }
        fn instance_flush(&mut self, _: u32, _: crate::rmapi::channel::Instance) {}
        fn instance_write64(
            &mut self,
            _: u32,
            _: crate::rmapi::channel::Instance,
            _: u32,
            _: u64,
        ) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn instance_zero(
            &mut self,
            _: u32,
            _: crate::rmapi::channel::Instance,
            _: u32,
            _: u32,
        ) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn instance_write(
            &mut self,
            _: u32,
            _: crate::rmapi::channel::Instance,
            _: &[(u32, u32)],
        ) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn instance_modify(
            &mut self,
            _: u32,
            _: crate::rmapi::channel::Instance,
            _: u32,
            _: u32,
            _: u32,
        ) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn userd_clear(&mut self, _: u32, _: u64, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn bind(&mut self, _: u32, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn enable(&mut self, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn disable(&mut self, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn channel_idle(&mut self, _: u32, _: u32) {}
        fn unbind(&mut self, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn channel_status(&mut self, _: u32, _: u32) -> u32 {
            0
        }
        fn bus_flush(&mut self, _: u32) {}
        fn runlist_flush(&mut self, _: u32) {}
        fn runlist_begin(&mut self, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn runlist_group(&mut self, _: u32, _: [u32; 4]) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn runlist_channel(&mut self, _: u32, _: [u32; 4]) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn runlist_submit(&mut self, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn timeslice_fields(&mut self, _: u32, _: u64) -> Result<(u8, u8), nv_rs_abi::NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn set_timeslice(&mut self, _: u32, _: Option<u32>, _: u32, _: u64) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn preempt_group(
            &mut self,
            _: u32,
            _: u32,
            _: bool,
            _: Option<u32>,
        ) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn gr_object_alloc(
            &mut self,
            _: u32,
            _: &crate::rmapi::channel::GrObject,
        ) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn gr_object_free(&mut self, _: u32, _: &crate::rmapi::channel::GrObject) {}
        fn gr_context_buffers(
            &mut self,
            _: u32,
            _: u32,
            _: &mut [crate::rmapi::channel::ContextBuffer; crate::rmapi::channel::CONTEXT_BUFFERS],
        ) -> Result<usize, nv_rs_abi::NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn map_default_vram(
            &mut self,
            _: u32,
            va: u64,
            vram_phys: u64,
            size: u64,
            pte_kind: u8,
        ) -> nv_rs_abi::NvStatus {
            self.0.push((va, vram_phys, size, pte_kind));
            status::OK
        }
        fn map_space_vram(
            &mut self,
            _: u32,
            _: u64,
            va: u64,
            vram_phys: u64,
            size: u64,
            pte_kind: u8,
        ) -> nv_rs_abi::NvStatus {
            self.0.push((va, vram_phys, size, pte_kind));
            status::OK
        }
    }
    // Explicit 0x90f1 space `vas1` requires a registered page directory before mapping.
    assert_eq!(
        node.classes.set_split_vas_directory(
            cl,
            vas1,
            Some(crate::rmapi::channel::PageDir {
                address: 0x3000_0000,
                entries: 512,
                sysmem: false,
            }),
        ),
        status::OK
    );
    let base_phys = match node.classes.memory.find(cl, mem_h).unwrap().backing {
        memory::Backing::Video { offset, .. } => offset,
        other => panic!("expected Video backing for mem_h, got {other:?}"),
    };
    let mut map_dma = [0u8; 64];
    map_dma[0x00..0x04].copy_from_slice(&cl.to_le_bytes());
    map_dma[0x04..0x08].copy_from_slice(&dev.to_le_bytes());
    map_dma[0x08..0x0c].copy_from_slice(&0x5000_0020u32.to_le_bytes()); // hDma (virtual range)
    map_dma[0x0c..0x10].copy_from_slice(&ctx_h.to_le_bytes()); // hMemory (ContextDma @ +0x1000)
    map_dma[0x10..0x18].copy_from_slice(&0x2000u64.to_le_bytes()); // mem_offset = 0x2000
    map_dma[0x18..0x20].copy_from_slice(&0x1000u64.to_le_bytes()); // length = 0x1000
    let mut eng = RecordVramMap(Vec::new());
    let mut writes = UserWrites::default();
    let map_call = Call {
        caller: c,
        escape: 0x57, // NV_ESC_RM_MAP_MEMORY_DMA
        control_node: true,
    };
    let rc = node.execute_full(
        &mut crate::rmapi::memory::NoOs,
        &mut eng,
        &map_call,
        &mut map_dma,
        &mut [],
        &mut [],
        &mut writes,
    );
    assert_eq!((rc, word(&map_dma, 0x38)), (0, status::OK.0));
    assert_eq!(
        eng.0,
        std::vec![(r1.base, base_phys + 0x3000, 0x1000, 0x06)],
        "map_memory_dma must apply ContextDma offset (0x1000) + mem_offset (0x2000)"
    );

    // 9. On Turing+ GPUs, MAP_MEMORY_DMA must downgrade a compressible virtual PTE kind (0x09)
    //    to uncompressed (0x06) before calling `engine.map_default_vram` when physical VRAM
    //    backing is uncompressed (0x06), and reject invalid kind_override before mapping.
    let gpu_id = node.classes.memory.find(cl, mem_h).unwrap().gpu;
    if let Some(f) = node.gpus.facts_mut(gpu_id) {
        *f = GpuFacts::new(0x1720_00a1, 0x2204_10de, 0x2204_10de, 0xa1);
    }
    if let Some(v) = node.classes.memory.find_mut(cl, 0x5000_0020) {
        if let memory::Backing::Virtual { pte_kind, .. } = &mut v.backing {
            *pte_kind = 0x09;
        }
    }
    if let Some(m) = node.classes.memory.find_mut(cl, mem_h) {
        if let memory::Backing::Video { pte_kind, .. } = &mut m.backing {
            *pte_kind = 0x06;
        }
    }
    eng.0.clear();
    let mut bad_override = map_dma;
    bad_override[0x20..0x24].copy_from_slice(&0x0008_0000u32.to_le_bytes()); // FLAG_PTE_KIND_OVERRIDE
    bad_override[0x28..0x2c].copy_from_slice(&0xffu32.to_le_bytes()); // invalid Turing+ kind
    let rc_bad = node.execute_full(
        &mut crate::rmapi::memory::NoOs,
        &mut eng,
        &map_call,
        &mut bad_override,
        &mut [],
        &mut [],
        &mut writes,
    );
    assert_eq!(
        (rc_bad, word(&bad_override, 0x38)),
        (0, status::INVALID_ARGUMENT.0)
    );
    assert!(eng.0.is_empty());

    let mut virt_kind_map = map_dma;
    virt_kind_map[0x20..0x24].copy_from_slice(&0x8u32.to_le_bytes()); // FLAG_USE_VIRTUAL_PTE_KIND
    let rc_vk = node.execute_full(
        &mut crate::rmapi::memory::NoOs,
        &mut eng,
        &map_call,
        &mut virt_kind_map,
        &mut [],
        &mut [],
        &mut writes,
    );
    assert_eq!((rc_vk, word(&virt_kind_map, 0x38)), (0, status::OK.0));
    assert_eq!(
        eng.0,
        std::vec![(r1.base, base_phys + 0x3000, 0x1000, 0x06)]
    );

    // Compressible backing (0x09) keeps the compressible virtual kind (0x09).
    if let Some(m) = node.classes.memory.find_mut(cl, mem_h) {
        if let memory::Backing::Video { pte_kind, .. } = &mut m.backing {
            *pte_kind = 0x09;
        }
    }
    eng.0.clear();
    let rc_comp = node.execute_full(
        &mut crate::rmapi::memory::NoOs,
        &mut eng,
        &map_call,
        &mut virt_kind_map,
        &mut [],
        &mut [],
        &mut writes,
    );
    assert_eq!((rc_comp, word(&virt_kind_map, 0x38)), (0, status::OK.0));
    assert_eq!(
        eng.0,
        std::vec![(r1.base, base_phys + 0x3000, 0x1000, 0x09)]
    );

    // Write-only Video DMA mapping (`flags = 2`, NVOS46_FLAGS_ACCESS_WRITE_ONLY) must
    // succeed with OK and the expected PTE kind (matching 580.178.04 dmaUpdateVASpace_GF100).
    eng.0.clear();
    let mut write_only_map = map_dma;
    write_only_map[0x20..0x24].copy_from_slice(&2u32.to_le_bytes());
    let rc_wo = node.execute_full(
        &mut crate::rmapi::memory::NoOs,
        &mut eng,
        &map_call,
        &mut write_only_map,
        &mut [],
        &mut [],
        &mut writes,
    );
    assert_eq!((rc_wo, word(&write_only_map, 0x38)), (0, status::OK.0));
    assert_eq!(
        eng.0,
        std::vec![(r1.base, base_phys + 0x3000, 0x1000, 0x09)]
    );

    // Legacy Volta explicit overrides (`0xfe` -> `0x06`, `0xca` -> `0x0f`) translate
    // consistently with the GA10x page-table writer (`ga10x_kind`).
    eng.0.clear();
    let mut legacy_override = map_dma;
    legacy_override[0x20..0x24].copy_from_slice(&0x0008_0000u32.to_le_bytes());
    legacy_override[0x28..0x2c].copy_from_slice(&0xfeu32.to_le_bytes());
    let rc_fe = node.execute_full(
        &mut crate::rmapi::memory::NoOs,
        &mut eng,
        &map_call,
        &mut legacy_override,
        &mut [],
        &mut [],
        &mut writes,
    );
    assert_eq!((rc_fe, word(&legacy_override, 0x38)), (0, status::OK.0));
    assert_eq!(
        eng.0,
        std::vec![(r1.base, base_phys + 0x3000, 0x1000, 0x06)]
    );

    eng.0.clear();
    legacy_override[0x28..0x2c].copy_from_slice(&0xcau32.to_le_bytes());
    let rc_ca = node.execute_full(
        &mut crate::rmapi::memory::NoOs,
        &mut eng,
        &map_call,
        &mut legacy_override,
        &mut [],
        &mut [],
        &mut writes,
    );
    assert_eq!((rc_ca, word(&legacy_override, 0x38)), (0, status::OK.0));
    assert_eq!(
        eng.0,
        std::vec![(r1.base, base_phys + 0x3000, 0x1000, 0x0f)]
    );
}

#[test]
fn wave8_wpr_info_three_tier_vram_pascal_uvm_and_ptop_discovery() {
    use crate::gpu::chip_arch::ArchFamily;
    use crate::gpu::legacy_hal::pre_gsp_boot;
    use crate::mmu::vram::read_vram_bytes_for_family;
    use crate::uvm::interface_abi::arch_uvm_classes_for_boot0;

    // 1. WPR_INFO uses self-indexed 0x100cd4 (NOT VPR_INFO 0x100cd0) and decodes bounds.
    let ops = pre_gsp_boot::encode_wpr_query_mmio();
    assert_eq!(pre_gsp_boot::NV_PFB_PRI_MMU_WPR_INFO, 0x0010_0cd4);
    assert_eq!(pre_gsp_boot::NV_PFB_PRI_MMU_VPR_INFO, 0x0010_0cd0);
    for op in ops {
        match op {
            crate::gpu::legacy_hal::MmioOp::Write32 { reg, .. }
            | crate::gpu::legacy_hal::MmioOp::Read32 { reg } => {
                assert_eq!(reg, 0x0010_0cd4);
            }
            _ => {}
        }
    }
    let lo_raw = (0x003f_0000u32 << 4) | pre_gsp_boot::WPR_INFO_INDEX_WPR1_ADDR_LO;
    let hi_raw = (0x003f_0f00u32 << 4) | pre_gsp_boot::WPR_INFO_INDEX_WPR1_ADDR_HI;
    assert_eq!(
        pre_gsp_boot::decode_wpr_bounds(lo_raw, hi_raw),
        Some((0x0003_f000_0000, 0x0003_f0f1_ffff))
    );

    // 2. 3-tier VRAM sizing: Maxwell (sum of per-FBPA CSTATUS 0x11020c + i * 0x1000, NOT the
    //    broadcast 0x10f20c), Pascal/Volta/Turing (0x100ce0), Ampere+ (0x1183a4).
    assert_eq!(
        read_vram_bytes_for_family(ArchFamily::Maxwell2, |r| {
            Some(match r {
                0x2_2438 | 0x2_243c => 2,
                0x2_2458 => 1,
                0x2_2450 => 2,
                0x2_1d70 | 0x2_1d74 => 0,
                0x2_1c14 | 0x2_1d38 => 0,
                0x10_f20c | 0x11_020c | 0x11_120c => 4096,
                _ => 0xbadf_1100,
            })
        }),
        Some(8u64 << 30)
    );
    assert_eq!(
        read_vram_bytes_for_family(ArchFamily::Pascal, |r| {
            (r == 0x10_0ce0).then_some((16 << 4) | 10)
        }),
        Some(16u64 << 30)
    );
    assert_eq!(
        read_vram_bytes_for_family(ArchFamily::Ampere, |r| {
            (r == 0x11_83a4).then_some(24576)
        }),
        Some(24u64 << 30)
    );

    // 3. Pascal UVM class split: GP100 (0x130) vs GP102..GP108 (0x132..0x138).
    assert_eq!(
        arch_uvm_classes_for_boot0(0x1300_00a1),
        (0xc06f, 0xc0b5, 0xc0c0, 0)
    );
    assert_eq!(
        arch_uvm_classes_for_boot0(0x1320_00a1),
        (0xc06f, 0xc1b5, 0xc1c0, 0)
    );

    // 4. NV_PTOP_DEVICE_INFO (0x22700) runlist parser.
    let ptop = pre_gsp_boot::parse_ptop_device_info(|r| match r {
        0x22700 => Some(0x8000_0003), // ENTRY_ENGINE_TYPE GR (0), chain=1
        0x22704 => Some((1 << 28) | (2 << 9) | 1), // ENTRY_DATA runlist=2, chain=0
        0x22708 => Some(0x8000_0003 | (1 << 26)), // ENTRY_ENGINE_TYPE CE0 (1), chain=1
        0x2270c => Some((1 << 28) | (4 << 9) | 1), // ENTRY_DATA runlist=4, chain=0
        _ => Some(0),
    });
    assert_eq!(ptop.gr_runlist, 2);
    assert_eq!(ptop.ce_runlist, 4);
    assert_eq!(ptop.entries_scanned, 4);
}

#[test]
fn wave9_r620_resized_controls_and_multigen_gsp_ucode_names() {
    use crate::gpu::gsp_boot::GspFirmwareChipFamily;
    use crate::gpu::gsp_ucode::{booter_firmware_names, bootloader_firmware_name};
    use crate::rmapi::server::{control_info, control_size_matches, r620_resized_control};

    // All 3 previously missing controls are now handled cleanly (0x101 via converter, 0x3d0f & 0x20801802 in control_info).
    assert!(control_size_matches(0x0000_0101, 40));
    assert_eq!(control_info(0x0000_3d0f).unwrap().param_size, 4);
    assert_eq!(control_info(0x2080_1802).unwrap().param_size, 16);

    // All R620 resized controls match both 580 and 620 sizes cleanly.
    for &(cmd, r620_sz) in &[
        (0x0073_010cu32, 20u32),
        (0x0073_1369, 64),
        (0x2080_0102, 588),
        (0x2080_0110, 68),
        (0x2080_019f, 688),
        (0x2080_01a3, 320),
        (0x2080_121b, 10_264),
        (0x2080_1361, 8_208),
        (0x2080_3002, 27_704),
        (0x2080_3083, 40),
        (0x2080_852e, 1_432),
        (0x2080_a612, 54_352),
        (0x2080_a618, 20_512),
        (0x2081_0108, 1_376),
    ] {
        assert_eq!(r620_resized_control(cmd), Some(r620_sz));
        assert!(control_size_matches(cmd, r620_sz));
    }
    // R595 sizes that r620_translate maps onto 580; other 595 resizes stay refused.
    for &(cmd, r595_sz) in &[
        (0x2080_012fu32, 1_664u32),
        (0x2080_019f, 400),
        (0x2080_3002, 13_864),
    ] {
        assert!(control_size_matches(cmd, r595_sz));
    }
    assert!(!control_size_matches(0x2080_852e, 596));
    assert!(!control_size_matches(0x2080_a618, 8_632));
    assert!(!control_size_matches(0x2080_1362, 48));

    // Multi-gen GSP-RM bootloader & booter firmware names cover Turing through Blackwell.
    assert!(bootloader_firmware_name(GspFirmwareChipFamily::Ad10x).contains("ad102"));
    assert!(bootloader_firmware_name(GspFirmwareChipFamily::Gh100).contains("gh100"));
    assert!(bootloader_firmware_name(GspFirmwareChipFamily::Gb20x).contains("gb202"));
    assert_eq!(
        booter_firmware_names(GspFirmwareChipFamily::Tu10x),
        Some((
            "nvidia/tu102/gsp/booter_load-580.bin",
            "nvidia/tu102/gsp/booter_unload-580.bin",
        ))
    );
    assert_eq!(
        booter_firmware_names(GspFirmwareChipFamily::Tu11x),
        Some((
            "nvidia/tu116/gsp/booter_load-580.bin",
            "nvidia/tu116/gsp/booter_unload-580.bin",
        ))
    );
    assert!(booter_firmware_names(GspFirmwareChipFamily::Ad10x).is_some());
    assert!(booter_firmware_names(GspFirmwareChipFamily::Gh100).is_none());

    // SEC2 HS Booter Load sequence (#74 Turing TU10x/TU11x + Ampere/Ada):
    use crate::gpu::gsp_boot::{
        execute_sec2_booter_load, Sec2BooterLoadDesc, NV_PSEC_FALCON_CPUCTL,
        NV_PSEC_FALCON_DMATRFCMD, NV_PSEC_FALCON_MAILBOX0, NV_PSEC_FALCON_MAILBOX1,
    };
    struct MockSec2 {
        mbox0: u32,
        mbox1: u32,
        started: bool,
        dma_cmds: std::vec::Vec<u32>,
    }
    impl crate::gpu::registers::RegisterIo for MockSec2 {
        fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
            Ok(match offset {
                NV_PSEC_FALCON_DMATRFCMD => 0x2, // IDLE
                NV_PSEC_FALCON_CPUCTL => {
                    if self.started {
                        0x10
                    } else {
                        0
                    }
                }
                NV_PSEC_FALCON_MAILBOX0 => 0, // booter success
                _ => 0,
            })
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), nv_rs_abi::NvStatus> {
            match offset {
                NV_PSEC_FALCON_MAILBOX0 => self.mbox0 = value,
                NV_PSEC_FALCON_MAILBOX1 => self.mbox1 = value,
                NV_PSEC_FALCON_DMATRFCMD => self.dma_cmds.push(value),
                NV_PSEC_FALCON_CPUCTL if value == 0x2 => self.started = true,
                _ => {}
            }
            Ok(())
        }
    }
    let mut sec2 = MockSec2 {
        mbox0: 0,
        mbox1: 0,
        started: false,
        dma_cmds: std::vec::Vec::new(),
    };
    let desc = Sec2BooterLoadDesc {
        image_dma: 0x1_2345_0000,
        imem_size: 512,
        imem_offset: 0,
        sec_imem_offset: 256,
        dmem_size: 256,
        dmem_offset: 512,
        wpr_meta_dma: 0x2_0000_4000,
        max_poll_iters: 16,
    };
    assert_eq!(execute_sec2_booter_load(&mut sec2, &desc), Ok(0));
    assert!(sec2.started);
    assert_eq!(sec2.mbox0, 0x0000_4000);
    assert_eq!(sec2.mbox1, 0x0000_0002);
    // 2 IMEM chunks (chunk 0 NS, chunk 1 SECURE) + 1 DMEM chunk.
    assert_eq!(sec2.dma_cmds, [0x610, 0x614, 0x600]);

    // Mixed Pre-GSP (GV100) + GSP-RM (Blackwell) per-GPU escape routing (#127):
    let mut node: crate::rmapi::node::ControlNode<4, 32> = crate::rmapi::node::ControlNode::new();
    let gv100_id = 0x0000_b300u32;
    let gb203_id = 0x0000_0100u32;
    node.classes
        .insert_entry(Entry {
            client: 0xc1d0_0001,
            handle: 0x1001,
            parent: 0xc1d0_0001,
            kind: Kind::Device,
            gpu_id: gv100_id,
            instance: 0,
            cache_instance: Some(0),
            watchdog: crate::rmapi::providers::kernel_rc::Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: None,
            default_space_id: 0,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        })
        .unwrap();
    node.classes
        .insert_entry(Entry {
            client: 0xc1d0_0001,
            handle: 0x2001,
            parent: 0xc1d0_0001,
            kind: Kind::Device,
            gpu_id: gb203_id,
            instance: 1,
            cache_instance: Some(1),
            watchdog: crate::rmapi::providers::kernel_rc::Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: None,
            default_space_id: 0,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        })
        .unwrap();
    let mut ctrl_gv = [0u8; 32];
    ctrl_gv[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    ctrl_gv[4..8].copy_from_slice(&0x1001u32.to_le_bytes());
    assert_eq!(
        node.escape_target_gpu_id(0x2a, &ctrl_gv, &[]),
        Some(gv100_id)
    );
    let mut ctrl_gb = [0u8; 32];
    ctrl_gb[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    ctrl_gb[4..8].copy_from_slice(&0x2001u32.to_le_bytes());
    assert_eq!(
        node.escape_target_gpu_id(0x2a, &ctrl_gb, &[]),
        Some(gb203_id)
    );
    // Root / non-GPU object with gpu_id == 0 must resolve to None (never Some(0)).
    node.classes
        .insert_entry(Entry {
            client: 0xc1d0_0001,
            handle: 0x3001,
            parent: 0xc1d0_0001,
            kind: Kind::ConfidentialCompute,
            gpu_id: 0,
            instance: 0,
            cache_instance: None,
            watchdog: crate::rmapi::providers::kernel_rc::Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: None,
            default_space_id: 0,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        })
        .unwrap();
    let mut ctrl_root = [0u8; 32];
    ctrl_root[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    ctrl_root[4..8].copy_from_slice(&0x3001u32.to_le_bytes());
    assert_eq!(node.escape_target_gpu_id(0x2a, &ctrl_root, &[]), None);

    // NV_ESC_RM_ALLOC (0x2b) for NV01_DEVICE_0 (0x80) resolves per instance.
    let mut g0 = v100(0);
    g0.card.gpu_id = gv100_id;
    let mut g1 = v100(1);
    g1.card.gpu_id = gb203_id;
    g1.card.pci_info.bus = 1;
    node.gpus.add(g0).unwrap();
    node.gpus.add(g1).unwrap();
    let mut alloc_dev = [0u8; 16];
    alloc_dev[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    alloc_dev[4..8].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    alloc_dev[8..12].copy_from_slice(&0x4001u32.to_le_bytes());
    alloc_dev[12..16].copy_from_slice(&0x80u32.to_le_bytes());
    assert_eq!(
        node.escape_target_gpu_id(0x2b, &alloc_dev, &0u32.to_le_bytes()),
        Some(gv100_id)
    );
    assert_eq!(
        node.escape_target_gpu_id(0x2b, &alloc_dev, &1u32.to_le_bytes()),
        Some(gb203_id)
    );

    // NV_ESC_RM_FREE (0x29) and NV_ESC_RM_MAP_MEMORY_DMA (0x57) route strictly per GPU.
    let mut free_gb = [0u8; 12];
    free_gb[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    free_gb[4..8].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    free_gb[8..12].copy_from_slice(&0x2001u32.to_le_bytes());
    assert_eq!(
        node.escape_target_gpu_id(0x29, &free_gb, &[]),
        Some(gb203_id)
    );
    let mut map_gv = [0u8; 12];
    map_gv[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    map_gv[4..8].copy_from_slice(&0x1001u32.to_le_bytes());
    assert_eq!(
        node.escape_target_gpu_id(0x57, &map_gv, &[]),
        Some(gv100_id)
    );
}

#[test]
fn vram_clamp_single_source_agrees_across_fb_info_v2_and_vid_heap_info() {
    use crate::mmu::vram::clamp_vram_bytes;
    use crate::rmapi::memory::VideoRegion;

    // Unlocked CMP 170HX (64 GiB detected) clamped safely to 40 GiB (40960 MiB) (#174).
    let detected = 64u64 << 30;
    let clamped = clamp_vram_bytes(detected, 40_960);
    assert_eq!(clamped, 40u64 << 30);

    let mut node = Box::new(Node::new());
    let mut gpu = v100(0);
    let gpu_id = gpu.card.gpu_id;
    let f = gpu.facts.as_mut().unwrap();
    f.bars = Some(PciBars {
        bar0: 0,
        bar0_size: 16 << 20,
        bar1: 0,
        bar1_size: 256 << 20,
        bar2: 0,
        bar2_size: 32 << 20,
    });
    // Reserve the standard 512 MiB top window below the clamped 40 GiB ceiling,
    // populating `vram_total_bytes` identically to `activate_runtime()`.
    let usable_video_bytes = clamped - 0x2000_0000;
    f.vram_total_bytes = clamped;
    f.video = Some(VideoRegion {
        base: 0,
        last: usable_video_bytes - 1,
    });
    assert_eq!(node.gpus.add(gpu), Ok(0));
    node.gpus.open(0).unwrap();

    let who = caller(0x7001, true, 1);
    let h_root = root(&mut node, &who);
    let (st_dev, h_dev) = alloc(&mut node, &who, h_root, 0x80, &device_block(h_root));
    assert_eq!(st_dev, status::OK.0);
    let (st_sub, h_sub) = alloc(&mut node, &who, h_dev, 0x2080, &[0u8; 4]);
    assert_eq!(st_sub, status::OK.0);

    // 1. NVOS32_FUNCTION_INFO (0x4a, func=5) must report exact clamped usable video region.
    let mut vid = [0u8; 0xb8];
    vid[0..4].copy_from_slice(&h_root.to_le_bytes());
    vid[4..8].copy_from_slice(&h_dev.to_le_bytes());
    vid[8..12].copy_from_slice(&5u32.to_le_bytes());
    let vid_call = Call {
        caller: who,
        escape: escape::RM_VID_HEAP_CONTROL,
        control_node: true,
    };
    let (rc, out) = escape_call(&mut node, &vid_call, &vid, &mut Vec::new());
    assert_eq!((rc, word(&out, 0x14)), (0, status::OK.0));
    let total = u64::from_le_bytes(out[0x18..0x20].try_into().unwrap());
    let free = u64::from_le_bytes(out[0x20..0x28].try_into().unwrap());
    let largest = u64::from_le_bytes(out[0x38..0x40].try_into().unwrap());
    assert_eq!(total, usable_video_bytes);
    assert_eq!(free, usable_video_bytes);
    assert_eq!(largest, usable_video_bytes);

    // 2. NV2080_CTRL_CMD_FB_GET_INFO_V2 (0x2080_1303) must agree on RAM_SIZE (0x08),
    //    HEAP_SIZE (0x09), and HEAP_FREE (0x16) derived from the same clamped video region.
    let mut fb = std::vec![0u8; 1028];
    fb[0..4].copy_from_slice(&3u32.to_le_bytes());
    for (i, idx) in [0x08u32, 0x09, 0x16].into_iter().enumerate() {
        fb[4 + i * 8..8 + i * 8].copy_from_slice(&idx.to_le_bytes());
    }
    let mut ctrl = [0u8; 0x20];
    ctrl[0..4].copy_from_slice(&h_root.to_le_bytes());
    ctrl[4..8].copy_from_slice(&h_sub.to_le_bytes());
    ctrl[8..12].copy_from_slice(&0x2080_1303u32.to_le_bytes());
    ctrl[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    ctrl[24..28].copy_from_slice(&(fb.len() as u32).to_le_bytes());
    let ctrl_call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    let (rc, out) = escape_call(&mut node, &ctrl_call, &ctrl, &mut fb);
    assert_eq!((rc, word(&out, 28)), (0, status::OK.0));
    let expected_ram_kib = (clamped >> 10) as u32;
    let expected_heap_kib = (total >> 10) as u32;
    assert_eq!(
        u32::from_le_bytes(fb[8..12].try_into().unwrap()),
        expected_ram_kib
    );
    assert_eq!(
        u32::from_le_bytes(fb[16..20].try_into().unwrap()),
        expected_heap_kib
    );
    assert_eq!(
        u32::from_le_bytes(fb[24..28].try_into().unwrap()),
        (free >> 10) as u32
    );

    // 2b. Allocate 64 MiB of VRAM and confirm free memory drops identically across both
    //     NVOS32_FUNCTION_INFO and NV2080_CTRL_CMD_FB_GET_INFO_V2, then free it.
    let alloc_bytes = 64u64 << 20;
    let h_mem = 0x5000_0001u32;
    let mut alloc_req = [0u8; 0xb8];
    alloc_req[0x00..0x04].copy_from_slice(&h_root.to_le_bytes());
    alloc_req[0x04..0x08].copy_from_slice(&h_dev.to_le_bytes());
    alloc_req[0x08..0x0c].copy_from_slice(&2u32.to_le_bytes()); // ALLOC_SIZE
    alloc_req[0x28..0x2c].copy_from_slice(&1u32.to_le_bytes()); // owner
    alloc_req[0x2c..0x30].copy_from_slice(&h_mem.to_le_bytes()); // hMemory
    alloc_req[0x34..0x38].copy_from_slice(&0x0000_4000u32.to_le_bytes()); // FLAG_HANDLE_PROVIDED
    alloc_req[0x58..0x60].copy_from_slice(&alloc_bytes.to_le_bytes());
    let (rc, alloc_out) = escape_call(&mut node, &vid_call, &alloc_req, &mut Vec::new());
    assert_eq!((rc, word(&alloc_out, 0x14)), (0, status::OK.0));

    let (rc, out_after) = escape_call(&mut node, &vid_call, &vid, &mut Vec::new());
    assert_eq!((rc, word(&out_after, 0x14)), (0, status::OK.0));
    let free_after = u64::from_le_bytes(out_after[0x20..0x28].try_into().unwrap());
    assert_eq!(free_after, usable_video_bytes - alloc_bytes);

    let mut fb_after = std::vec![0u8; 1028];
    fb_after[0..4].copy_from_slice(&3u32.to_le_bytes());
    for (i, idx) in [0x08u32, 0x09, 0x16].into_iter().enumerate() {
        fb_after[4 + i * 8..8 + i * 8].copy_from_slice(&idx.to_le_bytes());
    }
    let (rc, ctrl_out) = escape_call(&mut node, &ctrl_call, &ctrl, &mut fb_after);
    assert_eq!((rc, word(&ctrl_out, 28)), (0, status::OK.0));
    assert_eq!(
        u32::from_le_bytes(fb_after[16..20].try_into().unwrap()),
        expected_heap_kib
    );
    assert_eq!(
        u32::from_le_bytes(fb_after[24..28].try_into().unwrap()),
        (free_after >> 10) as u32
    );

    let mut free_req = [0u8; 0xb8];
    free_req[0x00..0x04].copy_from_slice(&h_root.to_le_bytes());
    free_req[0x04..0x08].copy_from_slice(&h_dev.to_le_bytes());
    free_req[0x08..0x0c].copy_from_slice(&3u32.to_le_bytes()); // FREE
    free_req[0x28..0x2c].copy_from_slice(&1u32.to_le_bytes()); // owner
    free_req[0x2c..0x30].copy_from_slice(&h_mem.to_le_bytes()); // hMemory
    free_req[0x30..0x34].copy_from_slice(&1u32.to_le_bytes()); // FREE_HANDLE_PROVIDED
    let (rc, free_out) = escape_call(&mut node, &vid_call, &free_req, &mut Vec::new());
    assert_eq!((rc, word(&free_out, 0x14)), (0, status::OK.0));

    // 3. Sub-1 GiB GV100 cap (e.g. 512 MiB total, 352 MiB user heap) must report exact
    //    effective RAM_SIZE / HEAP_SIZE / HEAP_FREE rather than falling back to BAR1/32 GiB.
    let small_total = 512u64 << 20;
    let small_heap = 352u64 << 20;
    let f2 = node.gpus.facts_mut(gpu_id).expect("gpu facts");
    f2.vram_total_bytes = small_total;
    f2.video = Some(VideoRegion {
        base: 0,
        last: small_heap - 1,
    });
    let mut fb_small = std::vec![0u8; 1028];
    fb_small[0..4].copy_from_slice(&3u32.to_le_bytes());
    for (i, idx) in [0x08u32, 0x09, 0x16].into_iter().enumerate() {
        fb_small[4 + i * 8..8 + i * 8].copy_from_slice(&idx.to_le_bytes());
    }
    let (rc, out) = escape_call(&mut node, &ctrl_call, &ctrl, &mut fb_small);
    assert_eq!((rc, word(&out, 28)), (0, status::OK.0));
    assert_eq!(
        u32::from_le_bytes(fb_small[8..12].try_into().unwrap()),
        (small_total >> 10) as u32
    );
    assert_eq!(
        u32::from_le_bytes(fb_small[16..20].try_into().unwrap()),
        (small_heap >> 10) as u32
    );
    assert_eq!(
        u32::from_le_bytes(fb_small[24..28].try_into().unwrap()),
        (small_heap >> 10) as u32
    );

    // 4. GSP-RM 0x2080_1303 reply patching caps RAM_SIZE (0x08) as well as HEAP_SIZE (0x09),
    //    LARGEST_FREE (0x12), and HEAP_FREE (0x16) on a 64 GiB card capped to 40 GiB.
    let mut gsp_fb = std::vec![0u8; 64];
    gsp_fb[0..4].copy_from_slice(&4u32.to_le_bytes());
    let gsp_phys_kib = ((64u64 << 30) >> 10) as u32;
    for (i, (idx, val)) in [
        (0x08u32, gsp_phys_kib),
        (0x09, gsp_phys_kib - 0x4_0000),
        (0x12, gsp_phys_kib - 0x4_0000),
        (0x16, gsp_phys_kib - 0x4_0000),
    ]
    .into_iter()
    .enumerate()
    {
        gsp_fb[4 + i * 8..8 + i * 8].copy_from_slice(&idx.to_le_bytes());
        gsp_fb[8 + i * 8..12 + i * 8].copy_from_slice(&val.to_le_bytes());
    }
    let gsp_heap = (40u64 << 30) - (512u64 << 20);
    let gsp_free = gsp_heap - (1u64 << 30);
    let gsp_largest = gsp_free - (256u64 << 20);
    patch_fb_info_v2_gsp_reply(&mut gsp_fb, 40u64 << 30, gsp_heap, gsp_free, gsp_largest);
    assert_eq!(
        u32::from_le_bytes(gsp_fb[8..12].try_into().unwrap()),
        ((40u64 << 30) >> 10) as u32
    );
    assert_eq!(
        u32::from_le_bytes(gsp_fb[16..20].try_into().unwrap()),
        (gsp_heap >> 10) as u32
    );
    assert_eq!(
        u32::from_le_bytes(gsp_fb[24..28].try_into().unwrap()),
        (gsp_largest >> 10) as u32
    );
    assert_eq!(
        u32::from_le_bytes(gsp_fb[32..36].try_into().unwrap()),
        (gsp_free >> 10) as u32
    );

    // 7. Oversized vram_limit_mb (40960 MiB) on a 12 GiB GPU must bound vram_limit_bytes by
    //    physical framebuffer size (12 GiB), neither inflating a zero firmware RAM_SIZE past
    //    12 GiB nor lowering a valid 12 GiB firmware RAM_SIZE to the smaller client heap.
    let phys_fb_12g = 12u64 << 30;
    let heap_base_12g = 2u64 << 20;
    let natural_last_12g = phys_fb_12g - (512u64 << 20) - 1;
    let phys_client_12g = natural_last_12g - heap_base_12g + 1;
    let bounded_limit = crate::mmu::vram::effective_vram_limit_bytes(phys_fb_12g, 40_960);
    assert_eq!(bounded_limit, phys_fb_12g);
    let mut gsp_zero_ram = [0u8; 4 + 8];
    gsp_zero_ram[0..4].copy_from_slice(&1u32.to_le_bytes());
    gsp_zero_ram[4..8].copy_from_slice(&0x08u32.to_le_bytes()); // RAM_SIZE = 0 from FW
    patch_fb_info_v2_gsp_reply(
        &mut gsp_zero_ram,
        bounded_limit,
        phys_client_12g,
        phys_client_12g,
        phys_client_12g,
    );
    let reported_kib = u32::from_le_bytes(gsp_zero_ram[8..12].try_into().unwrap());
    assert_eq!(reported_kib, (phys_fb_12g >> 10) as u32);
    assert!(u64::from(reported_kib) << 10 <= phys_fb_12g);

    // Valid 12 GiB firmware RAM_SIZE must remain 12 GiB (not lowered to 11774 MiB client heap).
    let mut gsp_valid_ram = [0u8; 4 + 8];
    gsp_valid_ram[0..4].copy_from_slice(&1u32.to_le_bytes());
    gsp_valid_ram[4..8].copy_from_slice(&0x08u32.to_le_bytes());
    gsp_valid_ram[8..12].copy_from_slice(&((phys_fb_12g >> 10) as u32).to_le_bytes());
    patch_fb_info_v2_gsp_reply(
        &mut gsp_valid_ram,
        bounded_limit,
        phys_client_12g,
        phys_client_12g,
        phys_client_12g,
    );
    assert_eq!(
        u32::from_le_bytes(gsp_valid_ram[8..12].try_into().unwrap()),
        (phys_fb_12g >> 10) as u32
    );
}

#[test]
fn failsafe_unknown_temperature_and_gp100_default_clocks_match_issue_141() {
    use crate::rmapi::nvml_ctrl;
    // 1. Newly constructed GpuFacts must NOT fabricate a plausible healthy temperature (30/35 C):
    //    temp_celsius starts at 0 (unknown) so fan daemons fail safe until live 0x20400 succeeds.
    let gp100 = GpuFacts::new(0x1300_00a1, 0x15f8_10de, 0x118f_10de, 0xa1);
    assert_eq!(gp100.temp_celsius, 0);
    // GP100 (Tesla P100) stock defaults: 715.5 MHz HBM2, 1189.5 MHz base / 1328 MHz boost.
    assert_eq!(gp100.live_mclk_khz, 715_500);
    assert_eq!(gp100.live_gpc_khz, 1_189_500);
    assert_eq!(
        GpuFacts::arch_clock_defaults(0x1300_00a1),
        (1_189_500, 1_328_000, 715_500)
    );
    // GV100 (Tesla V100) preserves 1290 / 1530 / 877.5 MHz.
    assert_eq!(
        GpuFacts::arch_clock_defaults(0x1400_00a1),
        (1_290_000, 1_530_000, 877_500)
    );
    // GV11B (Xavier) no longer falls back to the V100 defaults.
    assert_ne!(
        GpuFacts::arch_clock_defaults(0x15b0_00a2),
        GpuFacts::arch_clock_defaults(0x1400_00a1)
    );

    // 2. thermal_channel_status fails closed with NOT_SUPPORTED when temp_celsius == 0.
    let mut tchs = [0u8; 1832];
    tchs[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        nvml_ctrl::thermal_channel_status(0, &mut tchs),
        status::NOT_SUPPORTED
    );
    assert_eq!(nvml_ctrl::thermal_channel_status(42, &mut tchs), status::OK);

    // 3. thermal_system_execute_v2 leaves temp-read opcode unexecuted when temp_celsius == 0,
    //    and succeeds once a valid live reading arrives.
    let mut therm = [0u8; 1432];
    therm[0..4].copy_from_slice(&1u32.to_le_bytes());
    therm[8..12].copy_from_slice(&0x2cu32.to_le_bytes());
    therm[20..24].copy_from_slice(&1u32.to_le_bytes());
    therm[32..36].copy_from_slice(&0x1500u32.to_le_bytes()); // GET_THERMAL_SENSOR_TEMP
    assert_eq!(
        nvml_ctrl::thermal_system_execute_v2(0, &mut therm),
        status::OK
    );
    assert_eq!(u32::from_le_bytes(therm[16..20].try_into().unwrap()), 0); // ok_count == 0
    assert_eq!(u32::from_le_bytes(therm[28..32].try_into().unwrap()), 0); // executed == 0
    assert_eq!(
        u32::from_le_bytes(therm[24..28].try_into().unwrap()),
        status::NOT_SUPPORTED.0
    );

    therm[16..20].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        nvml_ctrl::thermal_system_execute_v2(42, &mut therm),
        status::OK
    );
    assert_eq!(u32::from_le_bytes(therm[16..20].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(therm[40..44].try_into().unwrap()), 42);
}

#[test]
fn oem_board_info_ctrl_returns_live_inforom_obd_when_present() {
    let mut node = Node::new();
    node.gpus.add(v100(0)).unwrap();
    node.gpus.open(0).unwrap();
    let who = caller(1, true, 1);

    let alloc = |node: &mut Node, parent: u32, class: u32, p: &[u8]| -> (u32, u32) {
        let mut req = [0u8; 0x30];
        req[0..4].copy_from_slice(&parent.to_le_bytes());
        req[4..8].copy_from_slice(&parent.to_le_bytes());
        req[12..16].copy_from_slice(&class.to_le_bytes());
        if !p.is_empty() {
            req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
            req[24..28].copy_from_slice(&(p.len() as u32).to_le_bytes());
        }
        let call = Call {
            caller: who,
            escape: escape::RM_ALLOC,
            control_node: true,
        };
        let mut vec = p.to_vec();
        let (rc, top) = escape_call(node, &call, &req, &mut vec);
        assert_eq!(rc, 0);
        (word(&top, 40), word(&top, 8))
    };

    let (res, h_client) = alloc(&mut node, 0, 0x41, &[]);
    assert_eq!(res, 0);
    let mut dev_p = [0u8; 0x28];
    dev_p[0..4].copy_from_slice(&0u32.to_le_bytes());
    let (res, h_dev) = alloc(&mut node, h_client, CLASS_DEVICE, &dev_p);
    assert_eq!(res, 0);
    let mut sub_req = [0u8; 0x30];
    sub_req[0..4].copy_from_slice(&h_client.to_le_bytes());
    sub_req[4..8].copy_from_slice(&h_dev.to_le_bytes());
    sub_req[12..16].copy_from_slice(&CLASS_SUBDEVICE.to_le_bytes());
    sub_req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    sub_req[24..28].copy_from_slice(&4u32.to_le_bytes());
    let sub_call = Call {
        caller: who,
        escape: escape::RM_ALLOC,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &sub_call, &sub_req, &mut Vec::from([0u8; 4]));
    assert_eq!((rc, word(&top, 40)), (0, 0));
    let h_sub = word(&top, 8);

    let ctrl = |node: &mut Node, cmd: u32, buf: &mut [u8]| -> u32 {
        let mut req = [0u8; 0x20];
        req[0..4].copy_from_slice(&h_client.to_le_bytes());
        req[4..8].copy_from_slice(&h_sub.to_le_bytes());
        req[8..12].copy_from_slice(&cmd.to_le_bytes());
        req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        req[24..28].copy_from_slice(&(buf.len() as u32).to_le_bytes());
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let mut vec = buf.to_vec();
        let (rc, top) = escape_call(node, &call, &req, &mut vec);
        assert_eq!(rc, 0);
        buf.copy_from_slice(&vec);
        word(&top, 28)
    };

    // Without InfoROM OBD: returns NOT_SUPPORTED.
    let mut oem = [0xaau8; 136];
    let st = ctrl(&mut node, 0x2080_013f, &mut oem);
    assert_eq!(st, status::NOT_SUPPORTED.0);
    assert!(oem.iter().all(|&b| b == 0));

    // Populate live InfoROM OBD and re-query: must return OK with OBD fields.
    let mut ir = crate::gpu::inforom_spi::LiveInfoRom::empty();
    ir.valid = true;
    let mut obd = crate::gpu::vbios_devinit::InfoRomObd {
        header: crate::gpu::vbios_devinit::InfoRomObjectHeader {
            object_type: *b"OBD",
            version: 1,
            subversion: 1,
            size: 128,
            checksum: 0,
        },
        build_date: 0x2019_0102,
        marketing_name: [0; 24],
        serial_number: [0; 16],
        part_number: [0; 20],
    };
    obd.marketing_name[..14].copy_from_slice(b"V100-SXM2-32GB");
    obd.serial_number[..10].copy_from_slice(b"0322718017");
    obd.part_number[..13].copy_from_slice(b"699-2G503-020");
    ir.obd = Some(obd);
    node.gpus
        .facts_mut(0xb300)
        .unwrap()
        .props
        .apply_inforom(&ir);

    let mut oem_live = [0u8; 136];
    let st_live = ctrl(&mut node, 0x2080_013f, &mut oem_live);
    assert_eq!(st_live, status::OK.0);
    assert_eq!(word(&oem_live, 0x00), 0x2019_0102);
    assert_eq!(&oem_live[0x04..0x12], b"V100-SXM2-32GB");
    assert_eq!(&oem_live[0x1c..0x26], b"0322718017");
    assert_eq!(&oem_live[0x44..0x51], b"699-2G503-020");

    // A later rescan with valid InfoROM but no OBD object must clear cached OBD fields
    // (and after GPU control cache flush on re-activation, 0x2080_013f returns NOT_SUPPORTED).
    let mut ir_no_obd = crate::gpu::inforom_spi::LiveInfoRom::empty();
    ir_no_obd.valid = true;
    node.gpus
        .facts_mut(0xb300)
        .unwrap()
        .props
        .apply_inforom(&ir_no_obd);
    if let Some(instance) = node.gpus.instance_of(0xb300) {
        node.cache.flush(instance as u8);
    }
    let mut oem_no_obd = [0xbbu8; 136];
    let st_no_obd = ctrl(&mut node, 0x2080_013f, &mut oem_no_obd);
    assert_eq!(st_no_obd, status::NOT_SUPPORTED.0);
    assert!(oem_no_obd.iter().all(|&b| b == 0));

    // Re-populate OBD, then rescan with an invalid snapshot: must clear all cached InfoROM state.
    node.gpus
        .facts_mut(0xb300)
        .unwrap()
        .props
        .apply_inforom(&ir);
    let mut oem_repop = [0u8; 136];
    assert_eq!(ctrl(&mut node, 0x2080_013f, &mut oem_repop), status::OK.0);
    let ir_invalid = crate::gpu::inforom_spi::LiveInfoRom::empty();
    node.gpus
        .facts_mut(0xb300)
        .unwrap()
        .props
        .apply_inforom(&ir_invalid);
    if let Some(instance) = node.gpus.instance_of(0xb300) {
        node.cache.flush(instance as u8);
    }
    let mut oem_invalid = [0xccu8; 136];
    let st_invalid = ctrl(&mut node, 0x2080_013f, &mut oem_invalid);
    assert_eq!(st_invalid, status::NOT_SUPPORTED.0);
    assert!(oem_invalid.iter().all(|&b| b == 0));
    let props = &node.gpus.facts_mut(0xb300).unwrap().props;
    assert!(!props.inforom_valid);
    assert!(!props.inforom_obd_valid);
    assert_eq!(props.inforom_build_date, 0);
}

#[test]
fn populate_inforom_from_prom_feeds_oem_board_info_control() {
    // Production PROM-scan path: build a checksummed PCI ROM + InfoROM ROM/IMG/OBD image,
    // run `GpuProps::populate_inforom_from_prom` on a fresh GPU before any control dispatches,
    // and verify `0x2080_013f` returns the newly scanned live OBD fields.
    use crate::gpu::inforom_spi::{InfoRomScanScratch, NV_PROM_DATA_BASE};
    use crate::gpu::registers::RegisterIo;
    use crate::gpu::vbios_devinit::inforom_calculate_checksum;
    use nv_rs_abi::NvStatus;

    let mut rom = [0u8; 2048];
    rom[0] = 0x55;
    rom[1] = 0xaa;
    rom[0x18] = 0x1c;
    rom[0x1c..0x20].copy_from_slice(b"PCIR");
    rom[0x2c..0x2e].copy_from_slice(&1u16.to_le_bytes()); // 1 * 512B PCI image
    rom[0x31] = 0x80; // last PCI ROM image

    let finalize = |buf: &mut [u8], tag: &[u8; 3], ver: u8, sub: u8| {
        buf[0..3].copy_from_slice(tag);
        buf[3] = ver;
        buf[4] = sub;
        let sz = buf.len() as u16;
        buf[5..7].copy_from_slice(&sz.to_le_bytes());
        buf[7] = 0;
        buf[7] = inforom_calculate_checksum(buf);
    };

    // v1.00 ROM directory at 0x200 (0x40 bytes; entries start at +0x0e).
    let dir_off = 0x200usize;
    let dir_sz = 0x40usize;
    rom[dir_off + 0x0e..dir_off + 0x11].copy_from_slice(b"IMG");
    rom[dir_off + 0x11..dir_off + 0x13].copy_from_slice(&0x80u16.to_le_bytes());
    rom[dir_off + 0x13..dir_off + 0x16].copy_from_slice(b"OBD");
    rom[dir_off + 0x16..dir_off + 0x18].copy_from_slice(&0x100u16.to_le_bytes());
    finalize(&mut rom[dir_off..dir_off + dir_sz], b"ROM", 1, 0);

    let img_off = dir_off + 0x80;
    rom[img_off + 8..img_off + 23].copy_from_slice(b"G503.0203.00.04");
    finalize(&mut rom[img_off..img_off + 32], b"IMG", 1, 0);

    let obd_off = dir_off + 0x100;
    rom[obd_off + 8..obd_off + 12].copy_from_slice(&0x2020_0514u32.to_le_bytes());
    rom[obd_off + 12..obd_off + 26].copy_from_slice(b"V100-SXM2-16GB");
    rom[obd_off + 36..obd_off + 46].copy_from_slice(b"0421019001");
    rom[obd_off + 52..obd_off + 65].copy_from_slice(b"699-2G503-020");
    finalize(&mut rom[obd_off..obd_off + 128], b"OBD", 1, 1);

    struct PromIo<'a>(&'a [u8]);
    impl RegisterIo for PromIo<'_> {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            let off = offset as usize;
            if off >= NV_PROM_DATA_BASE && off + 4 <= NV_PROM_DATA_BASE + self.0.len() {
                let rel = off - NV_PROM_DATA_BASE;
                Ok(u32::from_le_bytes([
                    self.0[rel],
                    self.0[rel + 1],
                    self.0[rel + 2],
                    self.0[rel + 3],
                ]))
            } else {
                Ok(0xffff_ffff)
            }
        }
        fn write32(&mut self, _offset: u32, _value: u32) -> Result<(), NvStatus> {
            Err(NvStatus(0x56))
        }
    }

    let mut node = Node::new();
    node.gpus.add(v100(0)).unwrap();
    node.gpus.open(0).unwrap();
    let mut prom = PromIo(&rom);
    let mut scratch = InfoRomScanScratch::new();
    node.gpus
        .facts_mut(0xb300)
        .unwrap()
        .props
        .populate_inforom_from_prom(&mut prom, &mut scratch);

    let who = caller(1, true, 1);
    let alloc = |node: &mut Node, parent: u32, class: u32, p: &[u8]| -> (u32, u32) {
        let mut req = [0u8; 0x30];
        req[0..4].copy_from_slice(&parent.to_le_bytes());
        req[4..8].copy_from_slice(&parent.to_le_bytes());
        req[12..16].copy_from_slice(&class.to_le_bytes());
        if !p.is_empty() {
            req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
            req[24..28].copy_from_slice(&(p.len() as u32).to_le_bytes());
        }
        let call = Call {
            caller: who,
            escape: escape::RM_ALLOC,
            control_node: true,
        };
        let mut vec = p.to_vec();
        let (rc, top) = escape_call(node, &call, &req, &mut vec);
        assert_eq!(rc, 0);
        (word(&top, 40), word(&top, 8))
    };
    let (res, h_client) = alloc(&mut node, 0, 0x41, &[]);
    assert_eq!(res, 0);
    let mut dev_p = [0u8; 0x28];
    dev_p[0..4].copy_from_slice(&0u32.to_le_bytes());
    let (res, h_dev) = alloc(&mut node, h_client, CLASS_DEVICE, &dev_p);
    assert_eq!(res, 0);
    let mut sub_req = [0u8; 0x30];
    sub_req[0..4].copy_from_slice(&h_client.to_le_bytes());
    sub_req[4..8].copy_from_slice(&h_dev.to_le_bytes());
    sub_req[12..16].copy_from_slice(&CLASS_SUBDEVICE.to_le_bytes());
    sub_req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    sub_req[24..28].copy_from_slice(&4u32.to_le_bytes());
    let (rc, top) = escape_call(
        &mut node,
        &Call {
            caller: who,
            escape: escape::RM_ALLOC,
            control_node: true,
        },
        &sub_req,
        &mut Vec::from([0u8; 4]),
    );
    assert_eq!((rc, word(&top, 40)), (0, 0));
    let h_sub = word(&top, 8);

    let mut req = [0u8; 0x20];
    req[0..4].copy_from_slice(&h_client.to_le_bytes());
    req[4..8].copy_from_slice(&h_sub.to_le_bytes());
    req[8..12].copy_from_slice(&0x2080_013fu32.to_le_bytes());
    req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    req[24..28].copy_from_slice(&136u32.to_le_bytes());
    let mut oem_prom = Vec::from([0u8; 136]);
    let (rc, top) = escape_call(
        &mut node,
        &Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        },
        &req,
        &mut oem_prom,
    );
    assert_eq!(rc, 0);
    assert_eq!(word(&top, 28), status::OK.0);
    assert_eq!(word(&oem_prom, 0x00), 0x2020_0514);
    assert_eq!(&oem_prom[0x04..0x12], b"V100-SXM2-16GB");
    assert_eq!(&oem_prom[0x1c..0x26], b"0421019001");
    assert_eq!(&oem_prom[0x44..0x51], b"699-2G503-020");
}

/// A GTX 1660 SUPER (TU116, PMC_BOOT_0 0x168000a1), run by GSP-RM on the split-RM path.
fn tu116(minor: u32) -> Gpu {
    let mut gpu = v100(minor);
    gpu.card.pci_info.device_id = 0x21c4;
    gpu.facts = Some(GpuFacts::new(0x1680_00a1, 0x21c4_10de, 0x21c4_10de, 0xa1));
    gpu
}

/// CUDA's object sequence on a Turing GPU: the channel group, context share, channel, compute and copy objects live
/// in GSP-RM, so nvdriver's own server keeps a placeholder for each handle (the kernel's gsp_route.rs makes the
/// GSP-RM object). A group that falls through to the native constructor, which has no engine on a GSP-RM GPU, is
/// NV_ERR_NOT_SUPPORTED: the "RM_ALLOC class=0xa06c status=0x56" a TU116 gave on hardware before its classes were
/// placeholders.
#[test]
fn turing_gsp_objects_get_placeholders_and_other_gpus_keep_their_constructors() {
    let who = caller(0, false, 1);
    let devices = |gpu: Gpu| {
        let mut node = Box::new(Node::new());
        node.gpus.add(gpu).unwrap();
        node.gpu_open(0).unwrap();
        let client = root(&mut node, &who);
        let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &device_block(client));
        assert_eq!(st, 0);
        let (st, _subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);
        (node, device)
    };
    let zeros = [0u8; 0x200];
    // NV0005_ALLOC_PARAMETERS of an event on an object of the caller's own client (hParentClient)
    let mut event_params = [0u8; 0x200];
    event_params[0..4].copy_from_slice(&0xc1d0_0000u32.to_le_bytes());

    let (mut node, device) = devices(tu116(0));
    assert!(node
        .gpus
        .facts_mut(0xb300)
        .is_some_and(|f| f.is_gsp_rm() && !f.is_ga10x()));
    let (st, group) = alloc(&mut node, &who, device, 0xa06c, &zeros);
    assert_eq!(st, 0, "KEPLER_CHANNEL_GROUP_A on a TU116");
    let (st, _share) = alloc(&mut node, &who, group, 0x9067, &zeros);
    assert_eq!(st, 0, "FERMI_CONTEXT_SHARE_A");
    let (st, channel) = alloc(&mut node, &who, group, 0xc46f, &zeros);
    assert_eq!(st, 0, "TURING_CHANNEL_GPFIFO_A");
    for class in [0xc5c0u32, 0xc5b5, 0xc597] {
        let (st, _) = alloc(&mut node, &who, channel, class, &zeros);
        assert_eq!(st, 0, "class {class:#x} under a Turing channel");
    }
    // each is a plain child (`Kind::BinaryApi`): nothing of the native channel table is behind the handles
    for handle in [group, channel] {
        assert!(node
            .classes
            .find(0xc1d0_0000, handle)
            .is_some_and(|e| e.kind == Kind::BinaryApi));
    }
    // an event below a GSP-RM object is GSP-RM's too (gsp_route.rs forwards it): a placeholder, as on a GA102
    let (st, event) = alloc(&mut node, &who, channel, 0x79, &event_params);
    assert_eq!(st, 0, "NV01_EVENT_OS_EVENT under a Turing channel");
    assert!(node
        .classes
        .find(0xc1d0_0000, event)
        .is_some_and(|e| e.kind == Kind::BinaryApi));
    // the usermode window stays the kernel side's own register window (NV_VIRTUAL_FUNCTION + 0x30000)
    let (st, _) = alloc(&mut node, &who, device, 0xc461, &zeros);
    assert_ne!(st, status::NOT_SUPPORTED.0);

    // a GV100 keeps its own constructor: with no engine behind the test node the group is NOT_SUPPORTED, which is
    // what a Turing got before
    let (mut node, device) = devices(v100(0));
    assert!(node
        .gpus
        .facts_mut(0xb300)
        .is_some_and(|f| !f.is_gsp_rm() && !f.is_ga10x()));
    assert_eq!(
        alloc(&mut node, &who, device, 0xa06c, &zeros).0,
        status::NOT_SUPPORTED.0
    );

    // a GA102: its group, channel and events are placeholders as before
    let mut ga102 = v100(0);
    ga102.facts = Some(GpuFacts::new(0x1720_00a1, 0x2204_10de, 0x2204_10de, 0xa1));
    let (mut node, device) = devices(ga102);
    assert!(node
        .gpus
        .facts_mut(0xb300)
        .is_some_and(|f| f.is_ga10x() && f.is_gsp_rm()));
    let (st, group) = alloc(&mut node, &who, device, 0xa06c, &zeros);
    assert_eq!(st, 0);
    let (st, channel) = alloc(&mut node, &who, group, 0xc56f, &zeros);
    assert_eq!(st, 0);
    assert!(node
        .classes
        .find(0xc1d0_0000, channel)
        .is_some_and(|e| e.kind == Kind::BinaryApi));
    let (st, event) = alloc(&mut node, &who, channel, 0x79, &event_params);
    assert_eq!(st, 0);
    assert!(node
        .classes
        .find(0xc1d0_0000, event)
        .is_some_and(|e| e.kind == Kind::BinaryApi));
}

#[test]
fn r620_resized_controls_execute_cleanly_on_gv100() {
    let mut node = Box::new(Node::new());
    let mut g = v100(0);
    if let Some(f) = g.facts.as_mut() {
        f.gr_fs = Some(GrFloorsweeping {
            gpc_mask: 0x3f,                                        // 6 GPCs
            tpc_masks: [0x7f, 0x7f, 0x7f, 0x7f, 0x3f, 0x3f, 0, 0], // 40 TPCs -> 80 SMs
        });
    }
    node.gpus.add(g).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, true, 1);
    let client = root(&mut node, &who);
    let block = device_block(client);
    let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
    assert_eq!(st, 0);
    let (st, subdev) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    let run_ctrl = |node: &mut Node, obj: u32, cmd: u32, params: &mut Vec<u8>| -> u32 {
        let mut req = [0u8; 32];
        req[0..4].copy_from_slice(&client.to_le_bytes());
        req[4..8].copy_from_slice(&obj.to_le_bytes());
        req[8..12].copy_from_slice(&cmd.to_le_bytes());
        if !params.is_empty() {
            req[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
        }
        req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let (rc, top) = escape_call(node, &call, &req, params);
        assert_eq!(rc, 0);
        word(&top, 28)
    };

    // 1. 0x0000_3d0f (R620 NV0000_CTRL_CMD_OS_UNIX_MEMACCT_GET_IMPL, 4 bytes) -> NV_OK
    //    and explicitly writes `impl = 0` (`NONE`), even when caller pre-fills 0xffffffff.
    let mut p3d0f = std::vec![0u8; 4];
    assert_eq!(run_ctrl(&mut node, client, 0x0000_3d0f, &mut p3d0f), 0);
    assert_eq!(word(&p3d0f, 0), 0);
    let mut p3d0f_sentinel = std::vec![0xffu8; 4];
    assert_eq!(
        run_ctrl(&mut node, client, 0x0000_3d0f, &mut p3d0f_sentinel),
        0
    );
    assert_eq!(word(&p3d0f_sentinel, 0), 0);

    // 2. 0x2080_0110 (NV2080_CTRL_CMD_GPU_GET_NAME_STRING): 68 B (R620) & 132 B (580).
    let mut name620 = std::vec![0u8; 68];
    assert_eq!(
        run_ctrl(&mut node, subdev, CMD_GPU_NAME_STRING, &mut name620),
        0
    );
    assert!(name620[4..].starts_with(b"Tesla V100-SXM2-32GB\0"));
    let mut name620_u16 = std::vec![0u8; 68];
    name620_u16[0..4].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        run_ctrl(&mut node, subdev, CMD_GPU_NAME_STRING, &mut name620_u16),
        0
    );
    assert_eq!(name620_u16[4], b'T');
    assert_eq!(name620_u16[5], 0);
    assert_eq!(name620_u16[66], 0);
    assert_eq!(name620_u16[67], 0);

    let mut name580 = std::vec![0u8; 132];
    assert_eq!(
        run_ctrl(&mut node, subdev, CMD_GPU_NAME_STRING, &mut name580),
        0
    );
    assert!(name580[4..].starts_with(b"Tesla V100-SXM2-32GB\0"));

    // 3. 0x2080_0102 (NV2080_CTRL_CMD_GPU_GET_INFO_V2): 588 B accepts 73 entries; 564 B caps at 70.
    let mut info620 = std::vec![0u8; 588];
    info620[0..4].copy_from_slice(&73u32.to_le_bytes());
    for i in 0..73usize {
        info620[4 + 8 * i..8 + 8 * i].copy_from_slice(&0x11u32.to_le_bytes());
    }
    assert_eq!(
        run_ctrl(&mut node, subdev, CMD_GPU_INFO_V2, &mut info620),
        0
    );
    assert_eq!(word(&info620, 8 + 8 * 72), 1);

    info620[0..4].copy_from_slice(&74u32.to_le_bytes());
    assert_eq!(
        run_ctrl(&mut node, subdev, CMD_GPU_INFO_V2, &mut info620),
        status::INVALID_ARGUMENT.0
    );

    let mut info580 = std::vec![0u8; 564];
    info580[0..4].copy_from_slice(&71u32.to_le_bytes());
    assert_eq!(
        run_ctrl(&mut node, subdev, CMD_GPU_INFO_V2, &mut info580),
        status::INVALID_ARGUMENT.0
    );

    // 4. 0x2080_121b (NV2080_CTRL_CMD_GR_GET_GLOBAL_SM_ORDER): 9,240 B (0x2400) vs 10,264 B (0x2800).
    let mut sm580 = std::vec![0u8; 9240];
    assert_eq!(
        run_ctrl(&mut node, subdev, CMD_GR_GLOBAL_SM_ORDER, &mut sm580),
        0
    );
    assert_eq!(u16::from_le_bytes([sm580[0x2400], sm580[0x2401]]), 80);
    assert_eq!(u16::from_le_bytes([sm580[0x2402], sm580[0x2403]]), 40);

    let mut sm620 = std::vec![0u8; 10_264];
    assert_eq!(
        run_ctrl(&mut node, subdev, CMD_GR_GLOBAL_SM_ORDER, &mut sm620),
        0
    );
    assert_eq!(u16::from_le_bytes([sm620[0x2800], sm620[0x2801]]), 80);
    assert_eq!(u16::from_le_bytes([sm620[0x2802], sm620[0x2803]]), 40);
    // Entry 1 starts at stride 20 (not 18) on R620: gpc=0, tpc=0, sm_in_tpc=1.
    assert_eq!(u16::from_le_bytes([sm620[20 + 4], sm620[20 + 5]]), 1);

    // 5. Larger R620 resized subdevice controls execute cleanly without truncation or panic.
    let mut p_a612 = std::vec![0u8; 54_352];
    assert_eq!(
        run_ctrl(
            &mut node,
            subdev,
            CMD_PMGR_PWR_MONITOR_GET_INFO,
            &mut p_a612
        ),
        0
    );
    let mut p_a618 = std::vec![0u8; 20_512];
    assert_eq!(
        run_ctrl(&mut node, subdev, CMD_PMGR_PWR_POLICY_GET_INFO, &mut p_a618),
        0
    );
    let mut p_3002 = std::vec![0u8; 27_704];
    assert_eq!(
        run_ctrl(&mut node, subdev, CMD_NVLINK_STATUS, &mut p_3002),
        0
    );
    let mut p_852e = std::vec![0u8; 1_432];
    assert_eq!(run_ctrl(&mut node, subdev, 0x2080_852e, &mut p_852e), 0);

    // 0x2080_01a3 (GET_GPU_FABRIC_PROBE_INFO): 320 B (R620) returns NV_OK with state=0 (UNSUPPORTED)
    // under both R580 and Gmc ABIs; 0x2080_3083 (40 B) returns NV_OK; 0x2080_1361 (8,208 B)
    // returns NV_ERR_NOT_SUPPORTED (0x56 -> N/A) instead of INVALID_ARGUMENT (0x1f).
    let mut p_01a3 = std::vec![0xffu8; 320];
    assert_eq!(
        run_ctrl(
            &mut node,
            subdev,
            CMD_GPU_GET_FABRIC_PROBE_STATE,
            &mut p_01a3
        ),
        0
    );
    assert!(p_01a3.iter().all(|&b| b == 0));

    let mut p_3083 = std::vec![0xa5u8; 40];
    assert_eq!(
        run_ctrl(&mut node, subdev, CMD_NVLINK_GET_PLATFORM_INFO, &mut p_3083),
        0
    );
    assert!(p_3083.iter().all(|&b| b == 0));

    let mut p_1361 = std::vec![0u8; 8_208];
    assert_eq!(
        run_ctrl(&mut node, subdev, 0x2080_1361, &mut p_1361),
        status::NOT_SUPPORTED.0
    );

    // Under Abi::Gmc (615/620/621), 0x2080_01a3 (320 B, CPU-RM local, no ROUTE_TO_PHYSICAL)
    // runs the native zero-and-OK body rather than returning NOT_SUPPORTED.
    crate::rmapi::abi::set_thread_override(Some(crate::rmapi::abi::Abi::Gmc));
    let mut p_01a3_gmc = std::vec![0xffu8; 320];
    let st_gmc = run_ctrl(
        &mut node,
        subdev,
        CMD_GPU_GET_FABRIC_PROBE_STATE,
        &mut p_01a3_gmc,
    );
    crate::rmapi::abi::set_thread_override(None);
    assert_eq!(st_gmc, 0);
    assert!(p_01a3_gmc.iter().all(|&b| b == 0));
}

#[test]
fn gsp_forwarded_subdevice_answers_host_side_fabric_probe() {
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let user = caller(41, false, 1);
    let cl = root(&mut node, &user);

    // Simulate a legacy GSP-forwarded 0x0080 device + 0x2080 subdevice recorded only in
    // `node.classes` (`on_gsp_legacy_object_alloc`), with no pre-existing `Server` resources.
    let dev = 0x80_0041u32;
    let sub = 0x2080_0041u32;
    node.classes
        .insert_entry(Entry {
            client: cl,
            handle: dev,
            parent: cl,
            kind: Kind::Device,
            gpu_id: 0xb300,
            instance: 0,
            cache_instance: None,
            watchdog: crate::rmapi::providers::kernel_rc::Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: None,
            default_space_id: 0,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        })
        .unwrap();
    node.classes
        .insert_entry(Entry {
            client: cl,
            handle: sub,
            parent: dev,
            kind: Kind::Subdevice,
            gpu_id: 0xb300,
            instance: 0,
            cache_instance: None,
            watchdog: crate::rmapi::providers::kernel_rc::Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: None,
            default_space_id: 0,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        })
        .unwrap();
    assert!(node.server.resource_meta(cl, dev).is_none());
    assert!(node.server.resource_meta(cl, sub).is_none());

    let mut params = std::vec![0xffu8; 320];
    let mut req = [0u8; 0x20];
    req[0..4].copy_from_slice(&cl.to_le_bytes());
    req[4..8].copy_from_slice(&sub.to_le_bytes());
    req[8..12].copy_from_slice(&CMD_GPU_GET_FABRIC_PROBE_STATE.to_le_bytes());
    req[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
    req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());

    crate::rmapi::abi::set_thread_override(Some(crate::rmapi::abi::Abi::Gmc));
    assert!(!node.gsp_forward_allowed(&user, escape::RM_CONTROL, &req));
    let call = Call {
        caller: user,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &call, &req, &mut params);
    crate::rmapi::abi::set_thread_override(None);

    assert_eq!(rc, 0);
    assert_eq!(word(&top, 28), 0);
    assert!(params.iter().all(|&b| b == 0));
    assert!(node.server.resource_meta(cl, dev).is_some());
    assert!(node.server.resource_meta(cl, sub).is_some());

    let mut no_os = crate::rmapi::memory::NoOs;
    let mut no_eng = crate::rmapi::channel::NoEngine;
    assert!(node.close_client_full(&mut no_os, &mut no_eng, cl));
    assert!(node.classes.find(cl, dev).is_none());
    assert!(node.classes.find(cl, sub).is_none());

    // Preserve non-OK status from `ensure_server_host_target` (e.g. a forwarded subdevice whose
    // parent device is absent returns INVALID_OBJECT_PARENT rather than OBJECT_NOT_FOUND).
    let cl2 = root(&mut node, &user);
    let orphan_sub = 0x2080_0042u32;
    node.classes
        .insert_entry(Entry {
            client: cl2,
            handle: orphan_sub,
            parent: 0x80_0042,
            kind: Kind::Subdevice,
            gpu_id: 0xb300,
            instance: 0,
            cache_instance: None,
            watchdog: crate::rmapi::providers::kernel_rc::Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: None,
            default_space_id: 0,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        })
        .unwrap();
    let mut req2 = [0u8; 0x20];
    req2[0..4].copy_from_slice(&cl2.to_le_bytes());
    req2[4..8].copy_from_slice(&orphan_sub.to_le_bytes());
    req2[8..12].copy_from_slice(&CMD_GPU_GET_FABRIC_PROBE_STATE.to_le_bytes());
    req2[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
    req2[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
    crate::rmapi::abi::set_thread_override(Some(crate::rmapi::abi::Abi::Gmc));
    let (rc2, top2) = escape_call(&mut node, &call, &req2, &mut params);
    crate::rmapi::abi::set_thread_override(None);
    assert_eq!(rc2, 0);
    assert_eq!(word(&top2, 28), status::INVALID_OBJECT_PARENT.0);
}

#[test]
fn gr_tpc_mask_takes_physical_gpc_id_when_a_gpc_is_fused() {
    let check = |fs: GrFloorsweeping, gr: &[(u32, u32)], fermi: &[(u32, u32)]| {
        let mut node = Box::new(Node::new());
        let mut g = v100(0);
        g.facts.as_mut().unwrap().gr_fs = Some(fs);
        node.gpus.add(g).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(0, true, 1);
        let client = root(&mut node, &who);
        let block = device_block(client);
        let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
        assert_eq!(st, 0);
        let (st, subdev) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        let mut run_ctrl = |cmd: u32, size: usize, offset: usize, cases: &[(u32, u32)]| {
            for &(id, expected) in cases {
                let mut params = std::vec![0u8; size];
                params[offset..offset + 4].copy_from_slice(&id.to_le_bytes());
                params[offset + 4..offset + 8].fill(0xff);
                let mut req = [0u8; 32];
                req[0..4].copy_from_slice(&client.to_le_bytes());
                req[4..8].copy_from_slice(&subdev.to_le_bytes());
                req[8..12].copy_from_slice(&cmd.to_le_bytes());
                req[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
                req[24..28].copy_from_slice(&(size as u32).to_le_bytes());
                let call = Call {
                    caller: who,
                    escape: escape::RM_CONTROL,
                    control_node: true,
                };
                let (rc, top) = escape_call(&mut node, &call, &req, &mut params);
                assert_eq!(rc, 0);
                assert_eq!(word(&top, 28), 0, "command {cmd:#x}, GPC {id}");
                assert_eq!(
                    word(&params, offset + 4),
                    expected,
                    "command {cmd:#x}, GPC {id}"
                );
            }
        };
        run_ctrl(CMD_GR_TPC_MASK, 24, 0x10, gr);
        run_ctrl(CMD_GPU_GET_FERMI_TPC_INFO, 8, 0, fermi);
    };

    check(
        GrFloorsweeping {
            gpc_mask: 0b1101,
            tpc_masks: [0x1f, 0x0f, 0x1e, 0, 0, 0, 0, 0],
        },
        &[
            (0, 0x1f),
            (1, 0),
            (2, 0x0f),
            (3, 0x1e),
            (4, 0),
            (5, 0),
            (7, 0),
            (32, 0),
            (u32::MAX, 0),
        ],
        &[(3, 0x1e), (1, 0)],
    );
    check(
        GrFloorsweeping {
            gpc_mask: 0x3f,
            tpc_masks: [0x7f, 0x7f, 0x7f, 0x7f, 0x3f, 0x3f, 0, 0],
        },
        &[
            (0, 0x7f),
            (1, 0x7f),
            (2, 0x7f),
            (3, 0x7f),
            (4, 0x3f),
            (5, 0x3f),
            (6, 0),
        ],
        &[],
    );
}

fn gsp_gpu(minor: u32, gpu_id: u32, device_id: u16, boot0: u32) -> Gpu {
    let pci_id = u32::from(device_id) << 16 | 0x10de;
    Gpu {
        card: CardInfo {
            valid: 0,
            pci_info: PciInfo {
                domain: 0,
                bus: (gpu_id >> 8) as u8,
                slot: 0,
                function: 0,
                vendor_id: 0x10de,
                device_id,
            },
            gpu_id,
            interrupt_line: 0xd3,
            reg_address: 0xa900_0000,
            reg_size: 0x100_0000,
            fb_address: 0x3870_0000_0000,
            fb_size: 0x6_0000_0000,
            minor_number: minor,
            dev_name: [0; 10],
        },
        extra: 0,
        excluded: false,
        attached: None,
        facts: Some(GpuFacts::new(boot0, pci_id, pci_id, 0xa1)),
        opens: 0,
    }
}

#[test]
fn gsp_rm_uses_gsp_rm_arch_detection() {
    // Pre-GSP architectures (Maxwell through Volta, arch 0x110..=0x140): false.
    for &(boot0, expected_arch) in &[
        (0x1170_00a1u32, 0x110u32), // Maxwell1 (GM107)
        (0x1200_00a1, 0x120),       // Maxwell2 (GM200)
        (0x1300_00a1, 0x130),       // Pascal (GP100)
        (0x1400_00a1, 0x140),       // Volta (GV100)
    ] {
        let facts = GpuFacts::new(boot0, 0x1db5_10de, 0x1249_10de, 0xa1);
        assert_eq!(facts.arch()[0], expected_arch, "boot0={boot0:#x}");
        assert!(!facts.uses_gsp_rm(), "boot0={boot0:#x} should be pre-GSP");
    }

    // GSP-RM architectures (Turing through Rubin, arch 0x160..=0x1c0): true.
    for &(boot0, expected_arch) in &[
        (0x1620_00a1u32, 0x160u32), // Turing (TU102)
        (0x1720_00a1, 0x170),       // Ampere (GA102)
        (0x1800_00a1, 0x180),       // Hopper (GH100)
        (0x1920_00a1, 0x190),       // Ada (AD102)
        (0x1a00_00a1, 0x1a0),       // Blackwell (GB100)
        (0x1b20_00a1, 0x1b0),       // Blackwell (GB202)
        (0x1c00_00a1, 0x1c0),       // Rubin (GR100)
    ] {
        let facts = GpuFacts::new(boot0, 0x2684_10de, 0x2684_10de, 0xa1);
        assert_eq!(facts.arch()[0], expected_arch, "boot0={boot0:#x}");
        assert!(facts.uses_gsp_rm(), "boot0={boot0:#x} should use GSP-RM");
    }
}

#[test]
fn gsp_rm_desktop_classes_and_bar0_windows_allocate_cleanly() {
    use super::memory::Backing;

    // 1. Ampere GA102 (boot0 = 0x1720_00a1): 3D (0xc797), 2D (0x902d), I2M (0xa140),
    //    Display (0x0073, 0xc670, 0xc67d, 0xc67e), DispSfUser (0xc671 -> BAR0 0x6f0000),
    //    SemaphoreSurface (0x00da), MemoryExport (0x00e0), Hopper usermode (0xc661 -> BAR0 0x010000).
    {
        let mut node = Box::new(Node::new());
        node.gpus
            .add(gsp_gpu(0, 0x0100, 0x2204, 0x1720_00a1))
            .unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(0, true, 1);
        let client = root(&mut node, &who);
        let block = device_block(client);
        let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
        assert_eq!(st, 0);
        let (st, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        let (st, ch_group) = alloc(&mut node, &who, device, 0xa06c, &[0; 20]);
        assert_eq!(st, 0);
        let (st, channel) = alloc(&mut node, &who, ch_group, 0xc56f, &[0; 368]);
        assert_eq!(st, 0);

        // 3D (Ampere), 2D, and I2M engine classes on the channel.
        assert_eq!(alloc(&mut node, &who, channel, 0xc797, &[0; 16]).0, 0);
        assert_eq!(alloc(&mut node, &who, channel, 0x902d, &[0; 16]).0, 0);
        assert_eq!(alloc(&mut node, &who, channel, 0xa140, &[0; 16]).0, 0);

        // Display common, NvDisplay (0xc670), Core (0xc67d), and Window (0xc67e) channels.
        assert_eq!(alloc(&mut node, &who, device, 0x0073, &[]).0, 0);
        let (st, disp) = alloc(&mut node, &who, device, 0xc670, &[]);
        assert_eq!(st, 0);
        assert_eq!(alloc(&mut node, &who, disp, 0xc67d, &[0; 40]).0, 0);
        assert_eq!(alloc(&mut node, &who, disp, 0xc67e, &[0; 40]).0, 0);

        // DispSfUser (0xc671) maps BAR0 0x6f0000 (4 KiB, `kdispGetDisplaySfUserBaseAndSize_v03_00`).
        let (st, sf_user) = alloc(&mut node, &who, subdevice, 0xc671, &[]);
        assert_eq!(st, 0);
        let sf_mem = node.classes.memory.find(client, sf_user).expect("0xc671");
        assert_eq!(
            sf_mem.backing,
            Backing::Register {
                offset: 0x6f_0000,
                bytes: 0x1000,
                write_only: false,
                bar1: false,
                compat_window: false,
            }
        );

        // SemaphoreSurface (0x00da) under subdevice and MemoryExport (0x00e0) under client.
        assert_eq!(
            alloc(
                &mut node,
                &who,
                subdevice,
                CLASS_SEMAPHORE_SURFACE,
                &[0; 16]
            )
            .0,
            0
        );
        assert_eq!(alloc(&mut node, &who, client, 0x00e0, &[0; 244]).0, 0);

        // Hopper usermode (0xc661) maps BAR0 0xbb0000 (64 KiB, write_only) on GSP-RM.
        let (st, um_hopper) = alloc(&mut node, &who, subdevice, 0xc661, &[0; 2]);
        assert_eq!(st, 0);
        let um_mem = node.classes.memory.find(client, um_hopper).expect("0xc661");
        assert_eq!(
            um_mem.backing,
            Backing::Register {
                offset: 0xbb_0000,
                bytes: 0x1_0000,
                write_only: true,
                bar1: false,
                compat_window: false,
            }
        );
    }

    // 2. Ada AD102 (boot0 = 0x1920_00a1): 3D (0xc997), Display (0x0073, 0xc770, 0xc77d, 0xc67e, 0xc67b, 0xc67a),
    //    DispSfUser (0xc771 -> BAR0 0x6f0000), DispCapabilities (0xc773 -> BAR0 0x640000).
    {
        let mut node = Box::new(Node::new());
        node.gpus
            .add(gsp_gpu(0, 0x0200, 0x2684, 0x1920_00a1))
            .unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(0, true, 1);
        let client = root(&mut node, &who);
        let block = device_block(client);
        let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
        assert_eq!(st, 0);
        let (st, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        let (st, channel) = alloc(&mut node, &who, device, 0xc86f, &[0; 368]);
        assert_eq!(st, 0);
        assert_eq!(alloc(&mut node, &who, channel, 0xc997, &[0; 16]).0, 0);
        assert_eq!(alloc(&mut node, &who, channel, 0x902d, &[0; 16]).0, 0);
        assert_eq!(alloc(&mut node, &who, channel, 0xa140, &[0; 16]).0, 0);

        assert_eq!(alloc(&mut node, &who, device, 0x0073, &[]).0, 0);
        let (st, disp) = alloc(&mut node, &who, device, 0xc770, &[]);
        assert_eq!(st, 0);
        assert_eq!(alloc(&mut node, &who, disp, 0xc77d, &[0; 40]).0, 0);
        assert_eq!(alloc(&mut node, &who, disp, 0xc67e, &[0; 40]).0, 0);
        assert_eq!(alloc(&mut node, &who, disp, 0xc67b, &[0; 40]).0, 0);
        assert_eq!(alloc(&mut node, &who, disp, 0xc67a, &[0; 16]).0, 0);

        let (st, sf_user) = alloc(&mut node, &who, subdevice, 0xc771, &[]);
        assert_eq!(st, 0);
        assert_eq!(
            node.classes.memory.find(client, sf_user).unwrap().backing,
            Backing::Register {
                offset: 0x6f_0000,
                bytes: 0x1000,
                write_only: false,
                bar1: false,
                compat_window: false,
            }
        );
        let (st, disp_caps) = alloc(&mut node, &who, disp, 0xc773, &[]);
        assert_eq!(st, 0);
        assert_eq!(
            node.classes.memory.find(client, disp_caps).unwrap().backing,
            Backing::Register {
                offset: 0x64_0000,
                bytes: 0x1000,
                write_only: false,
                bar1: false,
                compat_window: false,
            }
        );
    }

    // 3. Blackwell GB202 (boot0 = 0x1b20_00a1): GPFIFO (0xca6f), 3D (0xce97),
    //    Disp (0xca70), Core/Win/WinImm/Cur (0xca7d/0xca7e/0xca7b/0xca7a),
    //    DispSfUser (0xca71 -> BAR0 0x6f0000), DispCapabilities (0xca73 -> BAR0 0x640000),
    //    Blackwell usermode (0xc761 -> BAR0 0xbb0000), SemaphoreSurface (0x00da), MemoryExport (0x00e0).
    {
        let mut node = Box::new(Node::new());
        node.gpus
            .add(gsp_gpu(0, 0x0300, 0x2b85, 0x1b20_00a1))
            .unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(0, true, 1);
        let client = root(&mut node, &who);
        let block = device_block(client);
        let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
        assert_eq!(st, 0);
        let (st, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        let (st, channel) = alloc(&mut node, &who, device, 0xca6f, &[0; 368]);
        assert_eq!(st, 0);
        assert_eq!(alloc(&mut node, &who, channel, 0xce97, &[0; 16]).0, 0);
        assert_eq!(alloc(&mut node, &who, channel, 0x902d, &[0; 16]).0, 0);
        assert_eq!(alloc(&mut node, &who, channel, 0xa140, &[0; 16]).0, 0);

        assert_eq!(alloc(&mut node, &who, device, 0x0073, &[]).0, 0);
        let (st, disp) = alloc(&mut node, &who, device, 0xca70, &[]);
        assert_eq!(st, 0);
        assert_eq!(alloc(&mut node, &who, disp, 0xca7d, &[0; 40]).0, 0);
        assert_eq!(alloc(&mut node, &who, disp, 0xca7e, &[0; 40]).0, 0);
        assert_eq!(alloc(&mut node, &who, disp, 0xca7b, &[0; 40]).0, 0);
        assert_eq!(alloc(&mut node, &who, disp, 0xca7a, &[0; 16]).0, 0);

        // Blackwell CA DispSfUser (0xca71) maps BAR0 0x6f0000 (4 KiB).
        let (st, sf_user) = alloc(&mut node, &who, subdevice, 0xca71, &[]);
        assert_eq!(st, 0);
        assert_eq!(
            node.classes.memory.find(client, sf_user).unwrap().backing,
            Backing::Register {
                offset: 0x6f_0000,
                bytes: 0x1000,
                write_only: false,
                bar1: false,
                compat_window: false,
            }
        );
        // Blackwell CA DispCapabilities (0xca73) maps BAR0 0x640000 (4 KiB).
        let (st, disp_caps) = alloc(&mut node, &who, disp, 0xca73, &[]);
        assert_eq!(st, 0);
        assert_eq!(
            node.classes.memory.find(client, disp_caps).unwrap().backing,
            Backing::Register {
                offset: 0x64_0000,
                bytes: 0x1000,
                write_only: false,
                bar1: false,
                compat_window: false,
            }
        );

        // Blackwell usermode (0xc761) maps BAR0 0xbb0000 (64 KiB, write_only) on GSP-RM.
        let (st, um_bw) = alloc(&mut node, &who, subdevice, 0xc761, &[0; 2]);
        assert_eq!(st, 0);
        assert_eq!(
            node.classes.memory.find(client, um_bw).unwrap().backing,
            Backing::Register {
                offset: 0xbb_0000,
                bytes: 0x1_0000,
                write_only: true,
                bar1: false,
                compat_window: false,
            }
        );

        assert_eq!(
            alloc(
                &mut node,
                &who,
                subdevice,
                CLASS_SEMAPHORE_SURFACE,
                &[0; 16]
            )
            .0,
            0
        );
        assert_eq!(alloc(&mut node, &who, client, 0x00e0, &[0; 244]).0, 0);
    }
}

#[test]
fn desktop_usermode_zbc_mapper_and_fb_info_v1_match_stock_ga102() {
    use super::memory::{Backing, CLASS_USERMODE};

    // 1. 0xc361 (VOLTA_USERMODE_A) BAR0 offset follows GPU architecture:
    //    Volta = 0x81_0000, Turing–Blackwell GSP-RM = 0xbb_0000.
    for (boot0, expected_off) in [
        (0x1400_00a1u32, 0x81_0000u64),
        (0x1620_00a1u32, 0xbb_0000u64),
        (0x1720_00a1u32, 0xbb_0000u64),
        (0x1920_00a1u32, 0xbb_0000u64),
        (0x1800_00a1u32, 0xbb_0000u64),
        (0x1b20_00a1u32, 0xbb_0000u64),
    ] {
        let mut node = Box::new(Node::new());
        let mut gpu = gsp_gpu(0, 0x0100, 0x2208, boot0);
        if let Some(facts) = gpu.facts.as_mut() {
            facts.bars = Some(PciBars {
                bar0: 0x9400_0000,
                bar0_size: 0x100_0000,
                bar1: 0x44_0000_0000,
                bar1_size: 0x4_0000_0000,
                bar2: 0,
                bar2_size: 0,
            });
            facts.video = Some(super::memory::VideoRegion {
                base: 0x0080_0000,
                last: 0x2_dff0_0000,
            });
        }
        node.gpus.add(gpu).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(0, false, 1);
        let client = root(&mut node, &who);
        let block = device_block(client);
        let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
        assert_eq!(st, 0);
        let (st, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        let (st, um) = alloc(&mut node, &who, subdevice, CLASS_USERMODE, &[]);
        assert_eq!(st, 0);
        assert_eq!(
            node.classes.memory.find(client, um).unwrap().backing,
            Backing::Register {
                offset: expected_off,
                bytes: 0x1_0000,
                write_only: true,
                bar1: false,
                compat_window: false,
            }
        );

        // 2. Desktop 3D auxiliary classes: 0x9096 (GF100_ZBC_CLEAR), 0x00fe (NV_MEMORY_MAPPER).
        assert_eq!(
            alloc(&mut node, &who, subdevice, CLASS_GF100_ZBC_CLEAR, &[]).0,
            0
        );
        assert_eq!(
            alloc(&mut node, &who, subdevice, CLASS_MEMORY_MAPPER, &[0; 24]).0,
            0
        );

        // 3. Deprecated v1 NV2080_CTRL_CMD_FB_GET_INFO (0x2080_1301) nested list parity with V2.
        let mut p1 = [0u8; 16];
        p1[0..4].copy_from_slice(&3u32.to_le_bytes()); // BAR1 (0x5), RAM (0x8), HEAP (0x9)
        p1[8..16].copy_from_slice(&0x7ffe_1000u64.to_le_bytes());
        let mut nested = [0u8; 24];
        nested[0..4].copy_from_slice(&0x5u32.to_le_bytes());
        nested[8..12].copy_from_slice(&0x8u32.to_le_bytes());
        nested[16..20].copy_from_slice(&0x9u32.to_le_bytes());
        let mut top = [0u8; 32];
        top[0..4].copy_from_slice(&client.to_le_bytes());
        top[4..8].copy_from_slice(&subdevice.to_le_bytes());
        top[8..12].copy_from_slice(&CMD_FB_INFO_V1.to_le_bytes());
        top[16..24].copy_from_slice(&0x7ffe_0000u64.to_le_bytes());
        top[24..28].copy_from_slice(&(p1.len() as u32).to_le_bytes());
        let plan = Node::nested_plan(&top, &p1).expect("0x2080_1301 nested plan");
        assert_eq!(plan.len, 24);
        let mut writes = UserWrites::default();
        let rc = node.execute_full(
            &mut super::memory::NoOs,
            &mut super::channel::NoEngine,
            &Call {
                caller: who,
                escape: super::escape::RM_CONTROL,
                control_node: true,
            },
            &mut top,
            &mut p1,
            &mut nested,
            &mut writes,
        );
        assert_eq!(rc, 0);
        assert_eq!(u32::from_le_bytes(top[28..32].try_into().unwrap()), 0);
        let bar1_kib = u32::from_le_bytes(nested[4..8].try_into().unwrap());
        let total_ram_kib = u32::from_le_bytes(nested[12..16].try_into().unwrap());
        let heap_kib = u32::from_le_bytes(nested[20..24].try_into().unwrap());
        let expected_bar1_kib = (0x4_0000_0000u64 >> 10) as u32;
        let expected_total_ram_kib = ((0x2_dff0_0001u64 + 0x2000_0000u64) >> 10) as u32;
        let expected_heap_kib = expected_total_ram_kib.saturating_sub(0x4_4780);
        assert_eq!(bar1_kib, expected_bar1_kib, "BAR1_SIZE (0x05) KiB");
        assert_eq!(
            total_ram_kib, expected_total_ram_kib,
            "TOTAL_RAM_SIZE (0x08) KiB"
        );
        assert_eq!(heap_kib, expected_heap_kib, "HEAP_SIZE (0x09) KiB");
    }
}

#[test]
fn kernel_event_callbacks_0x78_and_0x7e_require_kernel_caller_and_allow_disp_common() {
    use super::memory::{MappingContext, NoOs, OsMemory, OsToken};
    use nv_rs_abi::NvStatus;

    struct CbOs {
        ex_ptr: u64,
        func: u64,
        arg: u64,
    }
    impl OsMemory for CbOs {
        fn alloc_pages(
            &mut self,
            a: u32,
            b: u64,
            c: u64,
            d: bool,
            e: u32,
            f: i32,
        ) -> Result<OsToken, NvStatus> {
            NoOs.alloc_pages(a, b, c, d, e, f)
        }
        fn free_pages(&mut self, a: u32, b: OsToken, c: u64, d: bool, e: u32) {
            NoOs.free_pages(a, b, c, d, e)
        }
        fn kernel_map(&mut self, a: u32, b: OsToken, c: u64) -> Result<(), NvStatus> {
            NoOs.kernel_map(a, b, c)
        }
        fn kernel_unmap(&mut self, a: u32, b: OsToken) {
            NoOs.kernel_unmap(a, b)
        }
        fn user_map(
            &mut self,
            a: OsToken,
            b: u64,
            c: u32,
            d: u64,
            e: u32,
        ) -> Result<u64, NvStatus> {
            NoOs.user_map(a, b, c, d, e)
        }
        fn user_unmap(&mut self, a: OsToken, b: u64) {
            NoOs.user_unmap(a, b)
        }
        fn match_offset(&mut self, a: OsToken, b: u64) -> Option<u64> {
            NoOs.match_offset(a, b)
        }
        fn add_context(&mut self, a: &MappingContext) -> NvStatus {
            NoOs.add_context(a)
        }
        fn lock_user_pages(&mut self, a: u64, b: u64, c: bool) -> Result<OsToken, NvStatus> {
            NoOs.lock_user_pages(a, b, c)
        }
        fn unlock_user_pages(&mut self, a: OsToken, b: u64, c: bool) {
            NoOs.unlock_user_pages(a, b, c)
        }
        fn lookup_user_io(&mut self, a: u64, b: u64) -> NvStatus {
            NoOs.lookup_user_io(a, b)
        }
        fn register_user_pages(
            &mut self,
            a: u32,
            b: OsToken,
            c: u64,
            d: bool,
        ) -> Result<OsToken, NvStatus> {
            NoOs.register_user_pages(a, b, c, d)
        }
        fn unregister_user_pages(&mut self, a: u32, b: OsToken, c: u64) {
            NoOs.unregister_user_pages(a, b, c)
        }
        fn reserve_page_tables(&mut self, a: u32, b: u64, c: u64) -> NvStatus {
            NoOs.reserve_page_tables(a, b, c)
        }
        fn flush_gpu_cache(&mut self, a: u32) {
            NoOs.flush_gpu_cache(a)
        }
        fn map_video(&mut self, a: u32, b: u64, c: u64, d: i32) -> Result<u64, NvStatus> {
            NoOs.map_video(a, b, c, d)
        }
        fn unmap_video(&mut self, a: u32, b: u64) {
            NoOs.unmap_video(a, b)
        }
        fn read_kernel_callback_ex(&self, addr: u64) -> Option<(u64, u64)> {
            if addr == self.ex_ptr {
                Some((self.func, self.arg))
            } else {
                None
            }
        }
    }

    let mut node = Box::new(Node::new());
    let mut gpu = gsp_gpu(0, 0x0100, 0x2208, 0x1720_00a1);
    if let Some(ref mut facts) = gpu.facts {
        facts.video = Some(super::memory::VideoRegion {
            base: 0x0080_0000,
            last: 0x2_dff0_0000,
        });
    }
    node.gpus.add(gpu).unwrap();
    node.gpu_open(0).unwrap();
    let mut os = CbOs {
        ex_ptr: 0xffff_8880_0000_1230,
        func: 0xffff_ffff_c001_2340,
        arg: 0xffff_8880_dead_beef,
    };
    let mut writes = UserWrites::default();

    let kcaller = Caller {
        owner: super::server::KERNEL_MODESET_OWNER,
        pid: 0,
        admin: true,
        gpu_access: u32::MAX,
        pinned: false,
    };
    let ucaller = Caller {
        owner: 0x1111,
        pid: 100,
        admin: true,
        gpu_access: u32::MAX,
        pinned: false,
    };

    let alloc64 = |node: &mut Node,
                   os: &mut CbOs,
                   who: Caller,
                   root: u32,
                   parent: u32,
                   new: u32,
                   class: u32,
                   params: &mut [u8],
                   writes: &mut UserWrites|
     -> u32 {
        let mut top = [0u8; 0x30];
        top[0..4].copy_from_slice(&root.to_le_bytes());
        top[4..8].copy_from_slice(&parent.to_le_bytes());
        top[8..12].copy_from_slice(&new.to_le_bytes());
        top[12..16].copy_from_slice(&class.to_le_bytes());
        if !params.is_empty() {
            top[16..24].copy_from_slice(&1u64.to_le_bytes());
            top[32..36].copy_from_slice(&(params.len() as u32).to_le_bytes());
        }
        let call = Call {
            caller: who,
            escape: escape::RM_ALLOC,
            control_node: true,
        };
        let _ = node.execute_full(
            os,
            &mut super::channel::NoEngine,
            &call,
            &mut top,
            params,
            &mut [],
            writes,
        );
        u32::from_le_bytes(top[40..44].try_into().unwrap())
    };

    // Allocate kernel client, device, subdevice, and DispCommon (0x0073).
    let kclient = root(&mut node, &kcaller);
    let mut dev_p = device_block(kclient);
    assert_eq!(
        alloc64(
            &mut node,
            &mut os,
            kcaller,
            kclient,
            kclient,
            0x80,
            0x80,
            &mut dev_p,
            &mut writes
        ),
        0
    );
    let mut sub_p = [0u8; 4];
    assert_eq!(
        alloc64(
            &mut node,
            &mut os,
            kcaller,
            kclient,
            0x80,
            0x2080,
            0x2080,
            &mut sub_p,
            &mut writes
        ),
        0
    );
    assert_eq!(
        alloc64(
            &mut node,
            &mut os,
            kcaller,
            kclient,
            0x80,
            0x73,
            0x0073,
            &mut [],
            &mut writes
        ),
        0
    );

    // 1. Userspace caller is rejected with ILLEGAL_ACTION (0x5d) for 0x7e.
    let uclient = root(&mut node, &ucaller);
    let mut udev_p = device_block(uclient);
    assert_eq!(
        alloc64(
            &mut node,
            &mut os,
            ucaller,
            uclient,
            uclient,
            0x80,
            0x80,
            &mut udev_p,
            &mut writes
        ),
        0
    );
    let mut usub_p = [0u8; 4];
    assert_eq!(
        alloc64(
            &mut node,
            &mut os,
            ucaller,
            uclient,
            0x80,
            0x2080,
            0x2080,
            &mut usub_p,
            &mut writes
        ),
        0
    );
    let mut uev = [0u8; 24];
    uev[0..4].copy_from_slice(&uclient.to_le_bytes());
    uev[8..12].copy_from_slice(&0x7eu32.to_le_bytes());
    uev[12..16].copy_from_slice(&0x70u32.to_le_bytes());
    uev[16..24].copy_from_slice(&os.ex_ptr.to_le_bytes());
    assert_eq!(
        alloc64(
            &mut node,
            &mut os,
            ucaller,
            uclient,
            0x2080,
            0x9001,
            0x05,
            &mut uev,
            &mut writes
        ),
        status::ILLEGAL_ACTION.0
    );

    // 2. Kernel caller succeeds registering 0x7e on DispCommon (0x0073) with decoded (func, arg).
    let mut kev_ex = [0u8; 24];
    kev_ex[0..4].copy_from_slice(&kclient.to_le_bytes());
    kev_ex[8..12].copy_from_slice(&0x7eu32.to_le_bytes());
    kev_ex[12..16].copy_from_slice(&0x70u32.to_le_bytes());
    kev_ex[16..24].copy_from_slice(&os.ex_ptr.to_le_bytes());
    assert_eq!(
        alloc64(
            &mut node,
            &mut os,
            kcaller,
            kclient,
            0x73,
            0x9002,
            0x05,
            &mut kev_ex,
            &mut writes
        ),
        0
    );
    let rec = node
        .classes
        .events
        .event(kclient, 0x9002)
        .expect("0x7e registered");
    assert_eq!(rec.class, 0x7e);
    assert_eq!(rec.callback_fn, os.func);
    assert_eq!(rec.callback_arg, os.arg);

    // 3. Kernel caller succeeds registering 0x78 on Subdevice with direct func ptr.
    let mut kev = [0u8; 24];
    kev[0..4].copy_from_slice(&kclient.to_le_bytes());
    kev[8..12].copy_from_slice(&0x78u32.to_le_bytes());
    kev[12..16].copy_from_slice(&0x10u32.to_le_bytes());
    kev[16..24].copy_from_slice(&0xffff_ffff_c002_0000u64.to_le_bytes());
    assert_eq!(
        alloc64(
            &mut node,
            &mut os,
            kcaller,
            kclient,
            0x2080,
            0x9003,
            0x78,
            &mut kev,
            &mut writes
        ),
        0
    );
    let rec78 = node
        .classes
        .events
        .event(kclient, 0x9003)
        .expect("0x78 registered");
    assert_eq!(rec78.class, 0x78);
    assert_eq!(rec78.callback_fn, 0xffff_ffff_c002_0000);
    assert_eq!(rec78.callback_arg, 0);
}

#[test]
fn semsurf_ref_memory_dup_and_kernel_bar1_phys_map() {
    use crate::rmapi::channel::NoEngine;
    use crate::rmapi::memory::{self, MappingContext, OsMemory, OsToken};
    use crate::rmapi::status;
    use nv_rs_abi::NvStatus;
    struct TestOs {
        next_tok: u64,
        sem_buf: [u8; 4096],
        unmapped_io: u32,
    }
    impl OsMemory for TestOs {
        fn alloc_pages(
            &mut self,
            _: u32,
            _: u64,
            _: u64,
            _: bool,
            _: u32,
            _: i32,
        ) -> Result<OsToken, NvStatus> {
            self.next_tok += 1;
            Ok(self.next_tok)
        }
        fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {}
        fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
            Ok(())
        }
        fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
        fn user_map(
            &mut self,
            _: OsToken,
            _: u64,
            _: u32,
            _: u64,
            _: u32,
        ) -> Result<u64, NvStatus> {
            Ok(0x1000)
        }
        fn user_unmap(&mut self, _: OsToken, _: u64) {}
        fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
            Some(0)
        }
        fn add_context(&mut self, _: &MappingContext) -> NvStatus {
            status::OK
        }
        fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
        fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn register_user_pages(
            &mut self,
            _: u32,
            _: OsToken,
            _: u64,
            _: bool,
        ) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
        fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
            status::OK
        }
        fn flush_gpu_cache(&mut self, _: u32) {}
        fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unmap_video(&mut self, _: u32, _: u64) {}
        fn kernel_map_va(
            &mut self,
            _: u32,
            pages: OsToken,
            offset: u64,
            _: u64,
        ) -> Result<u64, NvStatus> {
            Ok(0xffff_8880_0000_0000 + (pages << 12) + offset)
        }
        fn kernel_video_phys(&mut self, _: u32, offset: u64, _: u64) -> Result<u64, NvStatus> {
            Ok(0x60_0000_0000 + offset)
        }
        fn kernel_unmap_io(&mut self, _: u64) {
            self.unmapped_io += 1;
        }
        fn map_register(
            &mut self,
            _: u32,
            offset: u64,
            _: u64,
            _: bool,
            _: i32,
        ) -> Result<u64, NvStatus> {
            Ok(0xffff_8880_0200_0000 + offset)
        }
        fn kernel_read_u64(&self, _: OsToken, offset: u64) -> Option<u64> {
            let off = offset as usize;
            if off + 8 <= self.sem_buf.len() {
                Some(u64::from_le_bytes(
                    self.sem_buf[off..off + 8].try_into().unwrap(),
                ))
            } else {
                None
            }
        }
        fn kernel_read_u64_status(
            &mut self,
            _: u32,
            _: OsToken,
            offset: u64,
        ) -> Result<u64, NvStatus> {
            if (offset & 7) != 0 {
                return Err(status::INVALID_ARGUMENT);
            }
            let off = offset as usize;
            self.sem_buf
                .get(off..off + 8)
                .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
                .ok_or(status::INVALID_ARGUMENT)
        }
        fn kernel_read_u32_status(
            &mut self,
            _: u32,
            _: OsToken,
            offset: u64,
        ) -> Result<u32, NvStatus> {
            if (offset & 3) != 0 {
                return Err(status::INVALID_ARGUMENT);
            }
            let off = offset as usize;
            self.sem_buf
                .get(off..off + 4)
                .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
                .ok_or(status::INVALID_ARGUMENT)
        }
        fn kernel_write(&mut self, _: u32, _: OsToken, offset: u64, bytes: &[u8]) -> NvStatus {
            let off = offset as usize;
            if off + bytes.len() <= self.sem_buf.len() {
                self.sem_buf[off..off + bytes.len()].copy_from_slice(bytes);
                status::OK
            } else {
                status::INVALID_ARGUMENT
            }
        }
        fn read_kernel_callback_ex(&self, addr: u64) -> Option<(u64, u64)> {
            if addr == 0xffff_8880_0000_5550 {
                Some((0xffff_ffff_c002_1110, 0xffff_8880_cafe_babe))
            } else {
                None
            }
        }
    }

    let mut node = Box::new(Node::new());
    let mut gpu = gsp_gpu(0, 0x0100, 0x2208, 0x1720_00a1);
    if let Some(ref mut facts) = gpu.facts {
        facts.video = Some(super::memory::VideoRegion {
            base: 0x0080_0000,
            last: 0x2_dff0_0000,
        });
    }
    node.gpus.add(gpu).unwrap();
    node.gpu_open(0).unwrap();
    let mut os = TestOs {
        next_tok: 0,
        sem_buf: [0u8; 4096],
        unmapped_io: 0,
    };
    let mut engine = NoEngine;
    let mut writes = UserWrites::default();

    let exec = |n: &mut Node,
                o: &mut TestOs,
                e: &mut NoEngine,
                who: Caller,
                esc: u32,
                top: &mut [u8],
                p: &mut [u8],
                w: &mut UserWrites| {
        let call = Call {
            caller: who,
            escape: esc,
            control_node: true,
        };
        assert_eq!(n.execute_full(o, e, &call, top, p, &mut [], w), 0);
    };

    // User client allocates device, subdevice, sysmem (0x3e), and SemaphoreSurface (0x00da).
    let user = caller(10, true, 1);
    let uclient = root(&mut node, &user);
    let mut udev_p = device_block(uclient);
    let alloc_obj = |n: &mut Node,
                     o: &mut TestOs,
                     e: &mut NoEngine,
                     c: Caller,
                     cli: u32,
                     par: u32,
                     h: u32,
                     cls: u32,
                     p: &mut [u8],
                     w: &mut UserWrites|
     -> u32 {
        let mut top = [0u8; 48];
        top[0..4].copy_from_slice(&cli.to_le_bytes());
        top[4..8].copy_from_slice(&par.to_le_bytes());
        top[8..12].copy_from_slice(&h.to_le_bytes());
        top[12..16].copy_from_slice(&cls.to_le_bytes());
        if !p.is_empty() {
            top[16..24].copy_from_slice(&1u64.to_le_bytes());
            top[32..36].copy_from_slice(&(p.len() as u32).to_le_bytes());
        }
        exec(n, o, e, c, escape::RM_ALLOC, &mut top, p, w);
        u32::from_le_bytes(top[40..44].try_into().unwrap())
    };
    assert_eq!(
        alloc_obj(
            &mut node,
            &mut os,
            &mut engine,
            user,
            uclient,
            uclient,
            0x101,
            CLASS_DEVICE,
            &mut udev_p,
            &mut writes
        ),
        0
    );
    assert_eq!(
        alloc_obj(
            &mut node,
            &mut os,
            &mut engine,
            user,
            uclient,
            0x101,
            0x102,
            CLASS_SUBDEVICE,
            &mut [0; 4],
            &mut writes
        ),
        0
    );
    let mut sys_p = [0u8; memory::PARAMS];
    sys_p[0..4].copy_from_slice(&0x7368_696du32.to_le_bytes());
    sys_p[24..28].copy_from_slice(&((1u32 << 25) | (1u32 << 27)).to_le_bytes());
    sys_p[64..72].copy_from_slice(&0x1000u64.to_le_bytes());
    assert_eq!(
        alloc_obj(
            &mut node,
            &mut os,
            &mut engine,
            user,
            uclient,
            0x101,
            0x103,
            memory::CLASS_SYSTEM,
            &mut sys_p,
            &mut writes
        ),
        0
    );
    let mut ss_p = [0u8; 16];
    ss_p[0..4].copy_from_slice(&0x103u32.to_le_bytes());
    ss_p[4..8].copy_from_slice(&0x103u32.to_le_bytes());
    assert_eq!(
        alloc_obj(
            &mut node,
            &mut os,
            &mut engine,
            user,
            uclient,
            0x102,
            0x104,
            CLASS_SEMAPHORE_SURFACE,
            &mut ss_p,
            &mut writes
        ),
        0
    );

    // Kernel client (like nvidia-modeset.ko) duplicates 0x00da, calls 0x00da_0001 REF_MEMORY,
    // and maps the returned memory handle into kernel VA.
    let kern = Caller {
        owner: super::server::KERNEL_MODESET_OWNER,
        admin: true,
        pid: 0,
        gpu_access: u32::MAX,
        pinned: false,
    };
    let kclient = root(&mut node, &kern);
    let mut kdev_p = device_block(kclient);
    assert_eq!(
        alloc_obj(
            &mut node,
            &mut os,
            &mut engine,
            kern,
            kclient,
            kclient,
            0x201,
            CLASS_DEVICE,
            &mut kdev_p,
            &mut writes
        ),
        0
    );
    assert_eq!(
        alloc_obj(
            &mut node,
            &mut os,
            &mut engine,
            kern,
            kclient,
            0x201,
            0x202,
            CLASS_SUBDEVICE,
            &mut [0; 4],
            &mut writes
        ),
        0
    );
    let mut dup_top = [0u8; 28];
    dup_top[0..4].copy_from_slice(&kclient.to_le_bytes());
    dup_top[4..8].copy_from_slice(&0x202u32.to_le_bytes());
    dup_top[8..12].copy_from_slice(&0x204u32.to_le_bytes());
    dup_top[12..16].copy_from_slice(&uclient.to_le_bytes());
    dup_top[16..20].copy_from_slice(&0x104u32.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_DUP_OBJECT,
        &mut dup_top,
        &mut [],
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(dup_top[24..28].try_into().unwrap()), 0);

    let mut ctrl_top = [0u8; 32];
    ctrl_top[0..4].copy_from_slice(&kclient.to_le_bytes());
    ctrl_top[4..8].copy_from_slice(&0x204u32.to_le_bytes());
    ctrl_top[8..12].copy_from_slice(&0x00da_0001u32.to_le_bytes());
    ctrl_top[16..24].copy_from_slice(&1u64.to_le_bytes());
    ctrl_top[24..28].copy_from_slice(&8u32.to_le_bytes());
    let mut ref_p = [0u8; 8];
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_CONTROL,
        &mut ctrl_top,
        &mut ref_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(ctrl_top[28..32].try_into().unwrap()), 0);
    let h_sem_ref = u32::from_le_bytes(ref_p[0..4].try_into().unwrap());
    let h_max_ref = u32::from_le_bytes(ref_p[4..8].try_into().unwrap());
    assert_ne!(h_sem_ref, 0);
    assert_eq!(h_sem_ref, h_max_ref);

    // Verify 0x2080_1352 on GA102 returns stride=0x20, threshold=0x10, maxSubmitted=0x18, caps=3.
    let mut layout_top = [0u8; 32];
    layout_top[0..4].copy_from_slice(&kclient.to_le_bytes());
    layout_top[4..8].copy_from_slice(&0x202u32.to_le_bytes());
    layout_top[8..12].copy_from_slice(&0x2080_1352u32.to_le_bytes());
    layout_top[16..24].copy_from_slice(&1u64.to_le_bytes());
    layout_top[24..28].copy_from_slice(&32u32.to_le_bytes());
    let mut layout_p = [0u8; 32];
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_CONTROL,
        &mut layout_top,
        &mut layout_p,
        &mut writes,
    );
    assert_eq!(
        u32::from_le_bytes(layout_top[28..32].try_into().unwrap()),
        0
    );
    assert_eq!(u64::from_le_bytes(layout_p[0..8].try_into().unwrap()), 0x18);
    assert_eq!(
        u64::from_le_bytes(layout_p[8..16].try_into().unwrap()),
        0x10
    );
    assert_eq!(
        u64::from_le_bytes(layout_p[16..24].try_into().unwrap()),
        0x20
    );
    assert_eq!(u32::from_le_bytes(layout_p[24..28].try_into().unwrap()), 3);
    // Construct initialized monitored-fence thresholds (+0x10 per 0x20-byte slot) to u64::MAX.
    assert_eq!(os.kernel_read_u64(1, 0x10), Some(u64::MAX));
    assert_eq!(os.kernel_read_u64(1, 0x30), Some(u64::MAX));

    // 0x00da_0004 SET_VALUE -> 7 on slot 0 and 42 on slot 1 (at byte offset 0x20, not 0x10!).
    ctrl_top[8..12].copy_from_slice(&0x00da_0004u32.to_le_bytes());
    ctrl_top[24..28].copy_from_slice(&16u32.to_le_bytes());
    let mut set_p = [0u8; 16];
    set_p[8..16].copy_from_slice(&7u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_CONTROL,
        &mut ctrl_top,
        &mut set_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(ctrl_top[28..32].try_into().unwrap()), 0);
    assert_eq!(os.kernel_read_u64(1, 0x00), Some(7));

    set_p[0..8].copy_from_slice(&1u64.to_le_bytes());
    set_p[8..16].copy_from_slice(&42u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_CONTROL,
        &mut ctrl_top,
        &mut set_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(ctrl_top[28..32].try_into().unwrap()), 0);
    assert_eq!(os.kernel_read_u64(1, 0x20), Some(42));
    // Slot 0 monitored-fence threshold (+0x10) must NOT be clobbered by slot 1!
    assert_eq!(os.kernel_read_u64(1, 0x10), Some(u64::MAX));

    // 0x00da_0003 REGISTER_WAITER for already-reached value:
    // - notify_handle == 0 (auto-value-update only, e.g. __nv_drm_semsurf_wait_fence_work_cb):
    //   writes new_val=8 and returns NV_OK (0), matching 580.178.04 `0x26c4ca`.
    // - notify_handle != 0: returns NV_ERR_ALREADY_SIGNALLED (0x7b).
    let cb_ptr = 0xffff_8880_0000_5550u64;
    ctrl_top[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
    ctrl_top[24..28].copy_from_slice(&32u32.to_le_bytes());
    let mut wait_auto = [0u8; 32];
    wait_auto[8..16].copy_from_slice(&5u64.to_le_bytes());
    wait_auto[16..24].copy_from_slice(&8u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_CONTROL,
        &mut ctrl_top,
        &mut wait_auto,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(ctrl_top[28..32].try_into().unwrap()), 0);
    assert_eq!(os.kernel_read_u64(1, 0x00), Some(8));

    let mut wait_p = [0u8; 32];
    wait_p[8..16].copy_from_slice(&5u64.to_le_bytes());
    wait_p[24..32].copy_from_slice(&cb_ptr.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_CONTROL,
        &mut ctrl_top,
        &mut wait_p,
        &mut writes,
    );
    assert_eq!(
        u32::from_le_bytes(ctrl_top[28..32].try_into().unwrap()),
        0x7b
    );

    // 0x00da_0003 REGISTER_WAITER for future value (10, new_val=11) with kernel callback_ex:
    // updates monitored-fence threshold (+0x10) to 10, stays pending until slot reaches 10,
    // then poll_semsurf_waiters fires callback, writes 11, resets threshold to u64::MAX,
    // and subsequent 0x00da_0005 UNREGISTER_WAITER returns 0x57 (OBJECT_NOT_FOUND, no double-free).
    let mut wait_future = [0u8; 32];
    wait_future[8..16].copy_from_slice(&10u64.to_le_bytes());
    wait_future[16..24].copy_from_slice(&11u64.to_le_bytes());
    wait_future[24..32].copy_from_slice(&cb_ptr.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_CONTROL,
        &mut ctrl_top,
        &mut wait_future,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(ctrl_top[28..32].try_into().unwrap()), 0);
    assert!(node.classes.has_semsurf_waiters());
    assert_eq!(os.kernel_read_u64(1, 0x10), Some(10));
    let mut fired = [super::gpu::FiredSemWaiter::default(); 4];
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        0
    );

    // Also register an auto-value-update waiter on slot 1 (pre=50 -> post=51, notify_handle=0).
    let mut wait_slot1 = [0u8; 32];
    wait_slot1[0..8].copy_from_slice(&1u64.to_le_bytes());
    wait_slot1[8..16].copy_from_slice(&50u64.to_le_bytes());
    wait_slot1[16..24].copy_from_slice(&51u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_CONTROL,
        &mut ctrl_top,
        &mut wait_slot1,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(ctrl_top[28..32].try_into().unwrap()), 0);
    assert_eq!(os.kernel_read_u64(1, 0x30), Some(50));

    // Signal slot 0 -> 10 and slot 1 -> 50 via 0x00da_0004 SET_VALUE;
    // slot 0 fires callback & advances to 11, slot 1 auto-advances to 51 without callback.
    ctrl_top[8..12].copy_from_slice(&0x00da_0004u32.to_le_bytes());
    ctrl_top[24..28].copy_from_slice(&16u32.to_le_bytes());
    set_p[0..8].copy_from_slice(&0u64.to_le_bytes());
    set_p[8..16].copy_from_slice(&10u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_CONTROL,
        &mut ctrl_top,
        &mut set_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(ctrl_top[28..32].try_into().unwrap()), 0);
    set_p[0..8].copy_from_slice(&1u64.to_le_bytes());
    set_p[8..16].copy_from_slice(&50u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_CONTROL,
        &mut ctrl_top,
        &mut set_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(ctrl_top[28..32].try_into().unwrap()), 0);
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        1
    );
    assert_eq!(fired[0].client, kclient);
    assert_eq!(fired[0].handle, 0x204);
    assert_eq!(fired[0].callback_fn, 0xffff_ffff_c002_1110);
    assert_eq!(fired[0].callback_arg, 0xffff_8880_cafe_babe);
    assert_eq!(os.kernel_read_u64(1, 0x00), Some(11));
    assert_eq!(os.kernel_read_u64(1, 0x10), Some(u64::MAX));
    assert_eq!(os.kernel_read_u64(1, 0x20), Some(51));
    assert_eq!(os.kernel_read_u64(1, 0x30), Some(u64::MAX));
    assert!(!node.classes.has_semsurf_waiters());

    // Unregistering an already-fired waiter must return OBJECT_NOT_FOUND (0x57).
    ctrl_top[8..12].copy_from_slice(&0x00da_0005u32.to_le_bytes());
    ctrl_top[24..28].copy_from_slice(&24u32.to_le_bytes());
    let mut unreg_p = [0u8; 24];
    unreg_p[8..16].copy_from_slice(&10u64.to_le_bytes());
    unreg_p[16..24].copy_from_slice(&cb_ptr.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_CONTROL,
        &mut ctrl_top,
        &mut unreg_p,
        &mut writes,
    );
    assert_eq!(
        u32::from_le_bytes(ctrl_top[28..32].try_into().unwrap()),
        status::OBJECT_NOT_FOUND.0
    );

    // Registering a waiter for 20 and unregistering before signal succeeds with OK (0).
    ctrl_top[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
    ctrl_top[24..28].copy_from_slice(&32u32.to_le_bytes());
    let mut wait_20 = [0u8; 32];
    wait_20[8..16].copy_from_slice(&20u64.to_le_bytes());
    wait_20[24..32].copy_from_slice(&cb_ptr.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_CONTROL,
        &mut ctrl_top,
        &mut wait_20,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(ctrl_top[28..32].try_into().unwrap()), 0);
    ctrl_top[8..12].copy_from_slice(&0x00da_0005u32.to_le_bytes());
    ctrl_top[24..28].copy_from_slice(&24u32.to_le_bytes());
    unreg_p[8..16].copy_from_slice(&20u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_CONTROL,
        &mut ctrl_top,
        &mut unreg_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(ctrl_top[28..32].try_into().unwrap()), 0);
    assert!(!node.classes.has_semsurf_waiters());

    // Register a waiter on 0x204 and free 0x204 (kclient's only handle to the surface):
    // destruct must drop kclient's waiter and reset the monitored-fence threshold even though
    // uclient still holds a reference to the surface.
    ctrl_top[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
    ctrl_top[24..28].copy_from_slice(&32u32.to_le_bytes());
    wait_20[8..16].copy_from_slice(&30u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_CONTROL,
        &mut ctrl_top,
        &mut wait_20,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(ctrl_top[28..32].try_into().unwrap()), 0);
    assert!(node.classes.has_semsurf_waiters());
    assert_eq!(os.kernel_read_u64(1, 0x10), Some(30));
    let mut free_ss = [0u8; 16];
    free_ss[0..4].copy_from_slice(&kclient.to_le_bytes());
    free_ss[4..8].copy_from_slice(&0x202u32.to_le_bytes());
    free_ss[8..12].copy_from_slice(&0x204u32.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_FREE,
        &mut free_ss,
        &mut [],
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(free_ss[12..16].try_into().unwrap()), 0);
    assert!(!node.classes.has_semsurf_waiters());
    assert_eq!(os.kernel_read_u64(1, 0x10), Some(u64::MAX));

    // Kernel NVOS33_FLAGS_MEM_SPACE_USER (0x4000) on vidmem returns BAR1 phys and skips iounmap.
    let mut vid_p = [0u8; memory::PARAMS];
    vid_p[0..4].copy_from_slice(&0x7368_696du32.to_le_bytes());
    vid_p[24..28].copy_from_slice(&(2u32 << 27).to_le_bytes());
    vid_p[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
    assert_eq!(
        alloc_obj(
            &mut node,
            &mut os,
            &mut engine,
            kern,
            kclient,
            0x201,
            0x205,
            memory::CLASS_VIDEO,
            &mut vid_p,
            &mut writes
        ),
        0
    );
    let mut map_top = [0u8; 56];
    map_top[0..4].copy_from_slice(&kclient.to_le_bytes());
    map_top[4..8].copy_from_slice(&0x201u32.to_le_bytes());
    map_top[8..12].copy_from_slice(&0x205u32.to_le_bytes());
    map_top[24..32].copy_from_slice(&0x1_0000u64.to_le_bytes());
    map_top[44..48].copy_from_slice(&0x4000u32.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_MAP_MEMORY,
        &mut map_top,
        &mut [],
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(map_top[40..44].try_into().unwrap()), 0);
    let phys = u64::from_le_bytes(map_top[32..40].try_into().unwrap());
    let vid_off = match node.classes.memory.find(kclient, 0x205).unwrap().backing {
        memory::Backing::Video { offset, .. } => offset,
        other => panic!("expected Video backing for 0x205, got {other:?}"),
    };
    assert_eq!(phys, 0x60_0000_0000 + vid_off);

    let mut unmap_top = [0u8; 32];
    unmap_top[0..4].copy_from_slice(&kclient.to_le_bytes());
    unmap_top[4..8].copy_from_slice(&0x201u32.to_le_bytes());
    unmap_top[8..12].copy_from_slice(&0x205u32.to_le_bytes());
    unmap_top[16..24].copy_from_slice(&phys.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        kern,
        escape::RM_UNMAP_MEMORY,
        &mut unmap_top,
        &mut [],
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(unmap_top[24..28].try_into().unwrap()), 0);
    assert_eq!(os.unmapped_io, 0);

    // Kernel-mode NVOS64 with a null/undersized parameter block must answer
    // INVALID_PARAM_STRUCT, not index the empty slice while deriving attrs.
    let mut short_alloc = [0u8; 48];
    short_alloc[0..4].copy_from_slice(&uclient.to_le_bytes());
    short_alloc[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    short_alloc[8..12].copy_from_slice(&0x208u32.to_le_bytes());
    short_alloc[12..16].copy_from_slice(&memory::CLASS_SYSTEM.to_le_bytes());
    let kernel_call = Call {
        caller: user,
        escape: escape::RM_ALLOC,
        control_node: true,
    };
    node.execute_full_kernel(
        &mut os,
        &mut engine,
        &kernel_call,
        &mut short_alloc,
        &mut [],
        &mut [],
        &mut writes,
    );
    assert_eq!(
        u32::from_le_bytes(short_alloc[40..44].try_into().unwrap()),
        status::INVALID_PARAM_STRUCT.0
    );

    // Class 0x3f (NV01_MEMORY_LOCAL_PRIVILEGED): a non-admin client may allocate it
    // (the GL eglCreateContext path), but stock 580.178.04 refuses all non-admin CPU
    // mappings of 0x3f with PROTECTION_FAULT (0x5f) regardless of offset or length.
    assert_eq!(
        alloc_obj(
            &mut node,
            &mut os,
            &mut engine,
            user,
            uclient,
            0x101,
            0x207,
            0x3f,
            &mut [],
            &mut writes
        ),
        0
    );
    let non_admin = caller(10, false, 1);
    let mut reg_map = [0u8; 56];
    reg_map[0..4].copy_from_slice(&uclient.to_le_bytes());
    reg_map[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    reg_map[8..12].copy_from_slice(&0x207u32.to_le_bytes());
    reg_map[16..24].copy_from_slice(&0u64.to_le_bytes());
    reg_map[24..32].copy_from_slice(&0x1_0000u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        non_admin,
        escape::RM_MAP_MEMORY,
        &mut reg_map,
        &mut [],
        &mut writes,
    );
    assert_eq!(
        u32::from_le_bytes(reg_map[40..44].try_into().unwrap()),
        status::PROTECTION_FAULT.0
    );
    // Past 64 KiB is likewise refused with PROTECTION_FAULT for the non-admin client.
    let mut reg_high = [0u8; 56];
    reg_high[0..4].copy_from_slice(&uclient.to_le_bytes());
    reg_high[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    reg_high[8..12].copy_from_slice(&0x207u32.to_le_bytes());
    reg_high[16..24].copy_from_slice(&0x1_0000u64.to_le_bytes());
    reg_high[24..32].copy_from_slice(&0x1000u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        non_admin,
        escape::RM_MAP_MEMORY,
        &mut reg_high,
        &mut [],
        &mut writes,
    );
    assert_eq!(
        u32::from_le_bytes(reg_high[40..44].try_into().unwrap()),
        status::PROTECTION_FAULT.0
    );

    // NVOS32_TYPE_DEPTH (kind=1): plain request with attr=0 is refused (0x1f), while
    // GNOME Shell's 4K Z24S8 depth buffer (attr=0x000a2004, DEPTH_32 + ZS_PACKING=1)
    // succeeds on GA102 with exact REA'd memmgrChooseKindZ_TU102 PTE kind 0x03 (Z24S8).
    let mut depth_bad = [0u8; 0xb8];
    depth_bad[0..4].copy_from_slice(&uclient.to_le_bytes());
    depth_bad[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    depth_bad[8..12].copy_from_slice(&2u32.to_le_bytes()); // NVOS32_FUNCTION_ALLOC_SIZE
    depth_bad[0x28..0x2c].copy_from_slice(&0x474c_0000u32.to_le_bytes());
    depth_bad[0x2c..0x30].copy_from_slice(&0x188u32.to_le_bytes());
    depth_bad[0x30..0x34].copy_from_slice(&1u32.to_le_bytes()); // NVOS32_TYPE_DEPTH
    depth_bad[0x34..0x38].copy_from_slice(&0xc000u32.to_le_bytes());
    depth_bad[0x58..0x60].copy_from_slice(&0x01fe_0000u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        user,
        escape::RM_VID_HEAP_CONTROL,
        &mut depth_bad,
        &mut [],
        &mut writes,
    );
    assert_eq!(
        u32::from_le_bytes(depth_bad[20..24].try_into().unwrap()),
        status::INVALID_ARGUMENT.0
    );

    let mut depth_ok = [0u8; 0xb8];
    depth_ok[0..4].copy_from_slice(&uclient.to_le_bytes());
    depth_ok[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    depth_ok[8..12].copy_from_slice(&2u32.to_le_bytes()); // NVOS32_FUNCTION_ALLOC_SIZE
    depth_ok[0x28..0x2c].copy_from_slice(&0x474c_0000u32.to_le_bytes());
    depth_ok[0x2c..0x30].copy_from_slice(&0x189u32.to_le_bytes());
    depth_ok[0x30..0x34].copy_from_slice(&1u32.to_le_bytes()); // NVOS32_TYPE_DEPTH
    depth_ok[0x34..0x38].copy_from_slice(&0xc000u32.to_le_bytes());
    depth_ok[0x38..0x3c].copy_from_slice(&0x000a_2004u32.to_le_bytes()); // DEPTH_32 | Z24S8 | COMPR_ANY
    depth_ok[0x4c..0x50].copy_from_slice(&3840u32.to_le_bytes());
    depth_ok[0x50..0x54].copy_from_slice(&2160u32.to_le_bytes());
    depth_ok[0x58..0x60].copy_from_slice(&0x01fe_0000u64.to_le_bytes());
    depth_ok[0x90..0x94].copy_from_slice(&4u32.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        user,
        escape::RM_VID_HEAP_CONTROL,
        &mut depth_ok,
        &mut [],
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(depth_ok[20..24].try_into().unwrap()), 0);
    // With Turing+ 1:1 CBC compression enabled for COMPR_ANY non-4K VRAM depth buffers,
    // `memmgrChooseKindCompressZ_TU102` returns 0x0c (`S8Z24_COMPRESSIBLE_DISABLE_PLC`).
    assert_eq!(
        u32::from_le_bytes(depth_ok[0x3c..0x40].try_into().unwrap()),
        0x0c
    );

    // Same Z24S8 depth buffer with COMPR_NONE (`0x000a_0004`) selects uncompressed 0x03 (`S8Z24`).
    let mut depth_uncompr = depth_ok;
    depth_uncompr[0x2c..0x30].copy_from_slice(&0x18cu32.to_le_bytes());
    depth_uncompr[0x38..0x3c].copy_from_slice(&0x000a_0004u32.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        user,
        escape::RM_VID_HEAP_CONTROL,
        &mut depth_uncompr,
        &mut [],
        &mut writes,
    );
    assert_eq!(
        u32::from_le_bytes(depth_uncompr[20..24].try_into().unwrap()),
        0
    );
    assert_eq!(
        u32::from_le_bytes(depth_uncompr[0x3c..0x40].try_into().unwrap()),
        0x03
    );

    // NVOS32_TYPE_IMAGE (kind=0) in VRAM with COMPR_ANY gets `0x08` (`GENERIC_MEMORY_COMPRESSIBLE`)
    // on Turing+ (uncompressed `0x06` when COMPR_NONE), while system memory (`LOCATION_PCI`,
    // attr bit 25) preserves `0x00` (PITCH).
    let mut color_vid = [0u8; 0xb8];
    color_vid[0..4].copy_from_slice(&uclient.to_le_bytes());
    color_vid[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    color_vid[8..12].copy_from_slice(&2u32.to_le_bytes());
    color_vid[0x28..0x2c].copy_from_slice(&0x474c_0000u32.to_le_bytes());
    color_vid[0x2c..0x30].copy_from_slice(&0x18au32.to_le_bytes());
    color_vid[0x34..0x38].copy_from_slice(&0xc000u32.to_le_bytes());
    color_vid[0x38..0x3c].copy_from_slice(&0x0002_2004u32.to_le_bytes());
    color_vid[0x58..0x60].copy_from_slice(&0x0001_0000u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        user,
        escape::RM_VID_HEAP_CONTROL,
        &mut color_vid,
        &mut [],
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(color_vid[20..24].try_into().unwrap()), 0);
    assert_eq!(
        u32::from_le_bytes(color_vid[0x3c..0x40].try_into().unwrap()),
        0x08
    );

    let mut sys_mem = [0u8; 0xb8];
    sys_mem[0..4].copy_from_slice(&uclient.to_le_bytes());
    sys_mem[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    sys_mem[8..12].copy_from_slice(&2u32.to_le_bytes());
    sys_mem[0x28..0x2c].copy_from_slice(&0x474c_0000u32.to_le_bytes());
    sys_mem[0x2c..0x30].copy_from_slice(&0x18bu32.to_le_bytes());
    sys_mem[0x34..0x38].copy_from_slice(&0x400du32.to_le_bytes());
    sys_mem[0x38..0x3c].copy_from_slice(&0x0200_0000u32.to_le_bytes()); // LOCATION_PCI
    sys_mem[0x58..0x60].copy_from_slice(&0x0001_0000u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        user,
        escape::RM_VID_HEAP_CONTROL,
        &mut sys_mem,
        &mut [],
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(sys_mem[20..24].try_into().unwrap()), 0);
    assert_eq!(
        u32::from_le_bytes(sys_mem[0x3c..0x40].try_into().unwrap()),
        0x00
    );

    // Dynamic `0x57` MAP_MEMORY_DMA VA allocation must never collide on `handle & 0x3ff`
    // (e.g. imported handle `0x0000_0001` vs depth handle `0xbfef_1001`), and `0x58`
    // UNMAP_MEMORY_DMA must record exact `last_unmap_dma_size` and release the VA extent.
    let va_a = node
        .classes
        .memory
        .alloc_dma_va(uclient, 0, 0xbeef_0202, 0x0000_0001, 0x0500_0000)
        .expect("80 MiB dynamic VA");
    let va_b = node
        .classes
        .memory
        .alloc_dma_va(uclient, 0, 0xbeef_0202, 0xbfef_1001, 0x01fe_0000)
        .expect("non-overlapping VA for same handle & 0x3ff");
    assert!(va_b >= va_a + 0x0500_0000);
    let freed_sz = node
        .classes
        .memory
        .take_dma_va(uclient, 0, 0xbeef_0202, 0x0000_0001, va_a, 0)
        .expect("unmap dynamic VA status")
        .expect("unmap dynamic VA");
    assert_eq!(freed_sz, 0x0500_0000);
    assert_eq!(node.classes.memory.last_unmap_dma_size, 0x0500_0000);
}

#[test]
fn semsurf_32bit_max_submitted_stride() {
    use crate::rmapi::channel::NoEngine;
    use crate::rmapi::memory::{self, MappingContext, OsMemory, OsToken};
    use crate::rmapi::status;
    use nv_rs_abi::NvStatus;
    struct BufOs {
        next_tok: u64,
        buf: [u8; 4096],
    }
    impl OsMemory for BufOs {
        fn alloc_pages(
            &mut self,
            _: u32,
            _: u64,
            _: u64,
            _: bool,
            _: u32,
            _: i32,
        ) -> Result<OsToken, NvStatus> {
            self.next_tok += 1;
            Ok(self.next_tok)
        }
        fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {}
        fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
            Ok(())
        }
        fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
        fn user_map(
            &mut self,
            _: OsToken,
            _: u64,
            _: u32,
            _: u64,
            _: u32,
        ) -> Result<u64, NvStatus> {
            Ok(0x1000)
        }
        fn user_unmap(&mut self, _: OsToken, _: u64) {}
        fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
            Some(0)
        }
        fn add_context(&mut self, _: &MappingContext) -> NvStatus {
            status::OK
        }
        fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
        fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn register_user_pages(
            &mut self,
            _: u32,
            _: OsToken,
            _: u64,
            _: bool,
        ) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
        fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
            status::OK
        }
        fn flush_gpu_cache(&mut self, _: u32) {}
        fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unmap_video(&mut self, _: u32, _: u64) {}
        fn kernel_read_u64(&self, _: OsToken, offset: u64) -> Option<u64> {
            let off = offset as usize;
            Some(u64::from_le_bytes(
                self.buf.get(off..off + 8)?.try_into().ok()?,
            ))
        }
        fn kernel_read_u64_status(
            &mut self,
            _: u32,
            _: OsToken,
            offset: u64,
        ) -> Result<u64, NvStatus> {
            if (offset & 7) != 0 {
                return Err(status::INVALID_ARGUMENT);
            }
            let off = offset as usize;
            self.buf
                .get(off..off + 8)
                .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
                .ok_or(status::INVALID_ARGUMENT)
        }
        fn kernel_read_u32_status(
            &mut self,
            _: u32,
            _: OsToken,
            offset: u64,
        ) -> Result<u32, NvStatus> {
            if (offset & 3) != 0 {
                return Err(status::INVALID_ARGUMENT);
            }
            let off = offset as usize;
            self.buf
                .get(off..off + 4)
                .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
                .ok_or(status::INVALID_ARGUMENT)
        }
        fn kernel_write(&mut self, _: u32, _: OsToken, offset: u64, bytes: &[u8]) -> NvStatus {
            let off = offset as usize;
            if off + bytes.len() <= self.buf.len() {
                self.buf[off..off + bytes.len()].copy_from_slice(bytes);
                status::OK
            } else {
                status::INVALID_ARGUMENT
            }
        }
    }

    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let mut os = BufOs {
        next_tok: 0,
        buf: [0u8; 4096],
    };
    let mut engine = NoEngine;
    let mut writes = UserWrites::default();
    let user = caller(11, true, 1);
    let client = root(&mut node, &user);
    let exec = |n: &mut Node,
                o: &mut BufOs,
                e: &mut NoEngine,
                esc: u32,
                top: &mut [u8],
                p: &mut [u8],
                w: &mut UserWrites| {
        let call = Call {
            caller: user,
            escape: esc,
            control_node: true,
        };
        assert_eq!(n.execute_full(o, e, &call, top, p, &mut [], w), 0);
    };
    let mut dev_p = device_block(client);
    let mut top = [0u8; 48];
    top[0..4].copy_from_slice(&client.to_le_bytes());
    top[4..8].copy_from_slice(&client.to_le_bytes());
    top[8..12].copy_from_slice(&0x101u32.to_le_bytes());
    top[12..16].copy_from_slice(&CLASS_DEVICE.to_le_bytes());
    top[16..24].copy_from_slice(&1u64.to_le_bytes());
    top[24..28].copy_from_slice(&(dev_p.len() as u32).to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_ALLOC,
        &mut top,
        &mut dev_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);

    let mut sub_p = [0u8; 4];
    top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    top[8..12].copy_from_slice(&0x102u32.to_le_bytes());
    top[12..16].copy_from_slice(&CLASS_SUBDEVICE.to_le_bytes());
    top[24..28].copy_from_slice(&4u32.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_ALLOC,
        &mut top,
        &mut sub_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);

    // GV100 0x2080_1352 reports caps = 0 (32-bit semaphores with maxSubmitted at +0x18, stride 0x20).
    let mut ctop = [0u8; 32];
    ctop[0..4].copy_from_slice(&client.to_le_bytes());
    ctop[4..8].copy_from_slice(&0x102u32.to_le_bytes());
    ctop[8..12].copy_from_slice(&0x2080_1352u32.to_le_bytes());
    ctop[16..24].copy_from_slice(&1u64.to_le_bytes());
    ctop[24..28].copy_from_slice(&32u32.to_le_bytes());
    let mut lp = [0u8; 32];
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_CONTROL,
        &mut ctop,
        &mut lp,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(ctop[28..32].try_into().unwrap()), 0);
    assert_eq!(u32::from_le_bytes(lp[24..28].try_into().unwrap()), 0);

    let mut mem_p = [0u8; memory::PARAMS];
    mem_p[0..4].copy_from_slice(&0x7368_696du32.to_le_bytes());
    mem_p[24..28].copy_from_slice(&((1u32 << 25) | (1u32 << 27)).to_le_bytes());
    mem_p[64..72].copy_from_slice(&0x1000u64.to_le_bytes());
    top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    top[8..12].copy_from_slice(&0x103u32.to_le_bytes());
    top[12..16].copy_from_slice(&memory::CLASS_SYSTEM.to_le_bytes());
    top[24..28].copy_from_slice(&(mem_p.len() as u32).to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_ALLOC,
        &mut top,
        &mut mem_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);

    let mut ss_p = [0u8; 16];
    ss_p[0..4].copy_from_slice(&0x103u32.to_le_bytes());
    ss_p[4..8].copy_from_slice(&0x103u32.to_le_bytes());
    top[4..8].copy_from_slice(&0x102u32.to_le_bytes());
    top[8..12].copy_from_slice(&0x104u32.to_le_bytes());
    top[12..16].copy_from_slice(&CLASS_SEMAPHORE_SURFACE.to_le_bytes());
    top[24..28].copy_from_slice(&16u32.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_ALLOC,
        &mut top,
        &mut ss_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);

    // Write >32-bit value 0x1_0000_0005 to slot 2 (byte offset 0x40, maxSubmitted at 0x58).
    // Place a sentinel in upper 32 bits 0x44..0x48 to verify 32-bit payload writes do not clobber it.
    os.buf[0x44..0x48].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    ctop[4..8].copy_from_slice(&0x104u32.to_le_bytes());
    ctop[8..12].copy_from_slice(&0x00da_0004u32.to_le_bytes());
    ctop[24..28].copy_from_slice(&16u32.to_le_bytes());
    let mut sp = [0u8; 16];
    sp[0..8].copy_from_slice(&2u64.to_le_bytes());
    sp[8..16].copy_from_slice(&0x1_0000_0005u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_CONTROL,
        &mut ctop,
        &mut sp,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(ctop[28..32].try_into().unwrap()), 0);
    // Low 32-bit payload written at 0x40, upper 32 bits at 0x44 unchanged, full 64-bit maxSubmitted at 0x58!
    assert_eq!(
        u32::from_le_bytes(os.buf[0x40..0x44].try_into().unwrap()),
        5
    );
    assert_eq!(
        u32::from_le_bytes(os.buf[0x44..0x48].try_into().unwrap()),
        0xdead_beef
    );
    assert_eq!(os.kernel_read_u64(1, 0x58), Some(0x1_0000_0005));

    // Auto-value-update waiter (pre=0x1_0000_0004 -> post=0x1_0000_0009, notify_handle=0) returns OK
    // and updates both maxSubmitted (+0x58) and 32-bit payload (+0x40) without clobbering 0x44..0x48.
    ctop[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
    ctop[24..28].copy_from_slice(&32u32.to_le_bytes());
    let mut wp = [0u8; 32];
    wp[0..8].copy_from_slice(&2u64.to_le_bytes());
    wp[8..16].copy_from_slice(&0x1_0000_0004u64.to_le_bytes());
    wp[16..24].copy_from_slice(&0x1_0000_0009u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_CONTROL,
        &mut ctop,
        &mut wp,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(ctop[28..32].try_into().unwrap()), 0);
    assert_eq!(
        u32::from_le_bytes(os.buf[0x40..0x44].try_into().unwrap()),
        9
    );
    assert_eq!(
        u32::from_le_bytes(os.buf[0x44..0x48].try_into().unwrap()),
        0xdead_beef
    );
    assert_eq!(os.kernel_read_u64(1, 0x58), Some(0x1_0000_0009));
}

#[test]
fn os_memory_defaults_and_semsurf_busy_retry_preservation() {
    use crate::rmapi::memory::{MappingContext, NoOs, OsMemory, OsToken};
    use crate::rmapi::status;
    use nv_rs_abi::NvStatus;

    struct LegacyOs;
    impl OsMemory for LegacyOs {
        fn alloc_pages(
            &mut self,
            _: u32,
            _: u64,
            _: u64,
            _: bool,
            _: u32,
            _: i32,
        ) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {}
        fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
        fn user_map(
            &mut self,
            _: OsToken,
            _: u64,
            _: u32,
            _: u64,
            _: u32,
        ) -> Result<u64, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn user_unmap(&mut self, _: OsToken, _: u64) {}
        fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
            None
        }
        fn add_context(&mut self, _: &MappingContext) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
        fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn register_user_pages(
            &mut self,
            _: u32,
            _: OsToken,
            _: u64,
            _: bool,
        ) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
        fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn flush_gpu_cache(&mut self, _: u32) {}
        fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unmap_video(&mut self, _: u32, _: u64) {}
        fn check_atomic_backing(&self, _: u32, _: OsToken, _: u64, _: u64) -> Result<(), NvStatus> {
            Ok(())
        }
        fn kernel_read_u64(&self, _: OsToken, _: u64) -> Option<u64> {
            Some(0x1122_3344_5566_7788)
        }
    }

    let mut legacy = LegacyOs;
    assert_eq!(legacy.check_atomic_backing(0, 1, 0, 8), Ok(()));
    assert_eq!(legacy.kernel_read_u64(1, 0), Some(0x1122_3344_5566_7788));
    for os in [&mut NoOs as &mut dyn OsMemory, &mut legacy] {
        assert_eq!(
            os.pin_atomic_backing(0, 1, 0, 8),
            Err(status::NOT_SUPPORTED)
        );
        assert_eq!(
            os.kernel_read_u64_status(0, 1, 0),
            Err(status::NOT_SUPPORTED)
        );
        assert_eq!(
            os.kernel_read_u32_status(0, 1, 4),
            Err(status::NOT_SUPPORTED)
        );
    }
    check_semsurf_busy_retry(false);
}

#[test]
fn semsurf_threshold_lowering_retries_after_dma_unmap() {
    check_semsurf_busy_retry(true);
}

fn check_semsurf_busy_retry(monitored: bool) {
    use crate::rmapi::channel::NoEngine;
    use crate::rmapi::gpu::FiredSemWaiter;
    use crate::rmapi::memory::{MappingContext, OsMemory, OsToken};
    use crate::rmapi::status;
    use nv_rs_abi::NvStatus;

    struct BusyOs {
        next_tok: u64,
        buf: [u8; 4096],
        busy_read: bool,
        busy_write: bool,
    }
    impl OsMemory for BusyOs {
        fn alloc_pages(
            &mut self,
            _: u32,
            _: u64,
            _: u64,
            _: bool,
            _: u32,
            _: i32,
        ) -> Result<OsToken, NvStatus> {
            self.next_tok += 1;
            Ok(self.next_tok)
        }
        fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {}
        fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
            Ok(())
        }
        fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
        fn user_map(
            &mut self,
            _: OsToken,
            _: u64,
            _: u32,
            _: u64,
            _: u32,
        ) -> Result<u64, NvStatus> {
            Ok(0x1000)
        }
        fn user_unmap(&mut self, _: OsToken, _: u64) {}
        fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
            Some(0)
        }
        fn add_context(&mut self, _: &MappingContext) -> NvStatus {
            status::OK
        }
        fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
        fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn register_user_pages(
            &mut self,
            _: u32,
            _: OsToken,
            _: u64,
            _: bool,
        ) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
        fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
            status::OK
        }
        fn flush_gpu_cache(&mut self, _: u32) {}
        fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unmap_video(&mut self, _: u32, _: u64) {}
        fn kernel_read_u64_status(
            &mut self,
            _: u32,
            _: OsToken,
            offset: u64,
        ) -> Result<u64, NvStatus> {
            if self.busy_read {
                return Err(status::BUSY_RETRY);
            }
            if (offset & 7) != 0 {
                return Err(status::INVALID_ARGUMENT);
            }
            let off = offset as usize;
            self.buf
                .get(off..off + 8)
                .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
                .ok_or(status::INVALID_ARGUMENT)
        }
        fn kernel_read_u32_status(
            &mut self,
            _: u32,
            _: OsToken,
            offset: u64,
        ) -> Result<u32, NvStatus> {
            if self.busy_read {
                return Err(status::BUSY_RETRY);
            }
            if (offset & 3) != 0 {
                return Err(status::INVALID_ARGUMENT);
            }
            let off = offset as usize;
            self.buf
                .get(off..off + 4)
                .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
                .ok_or(status::INVALID_ARGUMENT)
        }
        fn kernel_write(&mut self, _: u32, _: OsToken, offset: u64, bytes: &[u8]) -> NvStatus {
            if self.busy_write {
                return status::BUSY_RETRY;
            }
            let off = offset as usize;
            if off + bytes.len() <= self.buf.len() {
                self.buf[off..off + bytes.len()].copy_from_slice(bytes);
                status::OK
            } else {
                status::INVALID_ARGUMENT
            }
        }
    }

    let mut node = Box::new(Node::new());
    let mut gpu = v100(0);
    if monitored {
        gpu.facts = Some(GpuFacts::new(0x1720_00a1, 0x2204_10de, 0x2204_10de, 0xa1));
    }
    node.gpus.add(gpu).unwrap();
    node.gpu_open(0).unwrap();
    let mut os = BusyOs {
        next_tok: 0,
        buf: [0u8; 4096],
        busy_read: false,
        busy_write: false,
    };
    let mut engine = NoEngine;
    let mut writes = UserWrites::default();
    let user = caller(11, true, 1);
    let client = root(&mut node, &user);
    let exec = |n: &mut Node,
                o: &mut BusyOs,
                e: &mut NoEngine,
                esc: u32,
                top: &mut [u8],
                p: &mut [u8],
                w: &mut UserWrites| {
        let call = Call {
            caller: user,
            escape: esc,
            control_node: true,
        };
        assert_eq!(n.execute_full(o, e, &call, top, p, &mut [], w), 0);
    };
    let mut dev_p = device_block(client);
    let mut top = [0u8; 48];
    top[0..4].copy_from_slice(&client.to_le_bytes());
    top[4..8].copy_from_slice(&client.to_le_bytes());
    top[8..12].copy_from_slice(&0x101u32.to_le_bytes());
    top[12..16].copy_from_slice(&CLASS_DEVICE.to_le_bytes());
    top[16..24].copy_from_slice(&1u64.to_le_bytes());
    top[24..28].copy_from_slice(&(dev_p.len() as u32).to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_ALLOC,
        &mut top,
        &mut dev_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);

    let mut sub_p = [0u8; 4];
    top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    top[8..12].copy_from_slice(&0x102u32.to_le_bytes());
    top[12..16].copy_from_slice(&CLASS_SUBDEVICE.to_le_bytes());
    top[24..28].copy_from_slice(&4u32.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_ALLOC,
        &mut top,
        &mut sub_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);

    let mut mem_p = [0u8; crate::rmapi::memory::PARAMS];
    mem_p[0..4].copy_from_slice(&0x7368_696du32.to_le_bytes());
    mem_p[24..28].copy_from_slice(&((1u32 << 25) | (1u32 << 27)).to_le_bytes());
    mem_p[64..72].copy_from_slice(&0x1000u64.to_le_bytes());
    top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    top[8..12].copy_from_slice(&0x103u32.to_le_bytes());
    top[12..16].copy_from_slice(&crate::rmapi::memory::CLASS_SYSTEM.to_le_bytes());
    top[24..28].copy_from_slice(&(mem_p.len() as u32).to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_ALLOC,
        &mut top,
        &mut mem_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);

    // 32-bit semaphore surface (hMaxSubmitted = same backing so write reads maxSubmitted).
    let mut ss_p = [0u8; 16];
    ss_p[0..4].copy_from_slice(&0x103u32.to_le_bytes());
    ss_p[4..8].copy_from_slice(&0x103u32.to_le_bytes());
    top[4..8].copy_from_slice(&0x102u32.to_le_bytes());
    top[8..12].copy_from_slice(&0x104u32.to_le_bytes());
    top[12..16].copy_from_slice(&CLASS_SEMAPHORE_SURFACE.to_le_bytes());
    top[24..28].copy_from_slice(&16u32.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_ALLOC,
        &mut top,
        &mut ss_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);
    let rec = node
        .classes
        .find_semsurf(node.classes.find(client, 0x104).unwrap().instance)
        .unwrap();

    assert_eq!(rec.monitored_fence, monitored);
    os.busy_write = monitored;

    let mut ctop = [0u8; 32];
    ctop[0..4].copy_from_slice(&client.to_le_bytes());
    ctop[4..8].copy_from_slice(&0x104u32.to_le_bytes());
    ctop[8..12].copy_from_slice(&0x00da_0003u32.to_le_bytes());
    ctop[16..24].copy_from_slice(&1u64.to_le_bytes());
    ctop[24..28].copy_from_slice(&32u32.to_le_bytes());
    let mut rwp = [0u8; 32];
    rwp[8..16].copy_from_slice(&5u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_CONTROL,
        &mut ctop,
        &mut rwp,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(ctop[28..32].try_into().unwrap()), 0);
    assert!(node.classes.has_semsurf_waiters());

    if monitored {
        let threshold = |os: &mut BusyOs| os.kernel_read_u64_status(rec.gpu, 1, 0x10).unwrap();
        let mut fired = [FiredSemWaiter::default(); 4];
        assert_eq!(threshold(&mut os), u64::MAX);
        assert_eq!(
            node.classes.lower_semsurf_threshold(&rec, 0, 5, &mut os),
            status::BUSY_RETRY
        );
        assert_eq!(
            node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
            0
        );
        assert_eq!(threshold(&mut os), u64::MAX);
        assert!(node.classes.has_semsurf_waiters());
        os.busy_write = false;
        assert_eq!(
            node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
            0
        );
        assert_eq!(threshold(&mut os), 5);
        assert!(node.classes.has_semsurf_waiters());
        return;
    }

    // Busy read on 32-bit `maxSubmitted` preserves `BUSY_RETRY` in `write_semsurf_value`,
    // `read_semsurf_value`, and RM control `0x00da_0004` (not flattened to `INVALID_STATE`).
    os.busy_read = true;
    assert_eq!(
        node.classes.write_semsurf_value(&rec, 0, 5, &mut os),
        Err(status::BUSY_RETRY)
    );
    assert_eq!(
        node.classes.read_semsurf_value(&rec, 0, &mut os),
        Err(status::BUSY_RETRY)
    );
    ctop[8..12].copy_from_slice(&0x00da_0004u32.to_le_bytes());
    ctop[24..28].copy_from_slice(&16u32.to_le_bytes());
    let mut svp = [0u8; 16];
    svp[8..16].copy_from_slice(&5u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_CONTROL,
        &mut ctop,
        &mut svp,
        &mut writes,
    );
    assert_eq!(
        u32::from_le_bytes(ctop[28..32].try_into().unwrap()),
        status::BUSY_RETRY.0
    );
    // Polling waiters during `BUSY_RETRY` keeps the waiter pending without dropping it.
    let mut fired = [FiredSemWaiter::default(); 4];
    assert_eq!(
        node.classes.poll_semsurf_waiters(None, &mut os, &mut fired),
        0
    );
    assert!(node.classes.has_semsurf_waiters());

    // Busy write also preserves `BUSY_RETRY`.
    os.busy_read = false;
    os.busy_write = true;
    assert_eq!(
        node.classes.write_semsurf_value(&rec, 0, 5, &mut os),
        Err(status::BUSY_RETRY)
    );

    // Invalid slot / unsupported provider still reports `INVALID_STATE`.
    assert_eq!(
        node.classes.write_semsurf_value(&rec, 9999, 5, &mut os),
        Err(status::INVALID_STATE)
    );
    assert_eq!(
        node.classes
            .write_semsurf_value(&rec, 0, 5, &mut crate::rmapi::memory::NoOs),
        Err(status::INVALID_STATE)
    );

    // Once `BUSY_RETRY` clears, signaling and polling complete the pending waiter cleanly.
    os.busy_write = false;
    assert_eq!(
        node.classes.write_semsurf_value(&rec, 0, 5, &mut os),
        Ok(())
    );
    assert_eq!(node.classes.read_semsurf_value(&rec, 0, &mut os), Ok(5));
    let _ = node.classes.poll_semsurf_waiters(None, &mut os, &mut fired);
    assert!(!node.classes.has_semsurf_waiters());
}

#[test]
fn map_memory_dma_dynamic_unaligned_and_turing_ctxdma_flags() {
    use crate::rmapi::channel::NoEngine;
    use crate::rmapi::memory::{self, Backing, MappingContext, OsMemory, OsToken};
    use crate::rmapi::status;
    use nv_rs_abi::NvStatus;

    struct DummyOs;
    impl OsMemory for DummyOs {
        fn alloc_pages(
            &mut self,
            _: u32,
            _: u64,
            _: u64,
            _: bool,
            _: u32,
            _: i32,
        ) -> Result<OsToken, NvStatus> {
            Ok(1)
        }
        fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {}
        fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
            Ok(())
        }
        fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
        fn user_map(
            &mut self,
            _: OsToken,
            _: u64,
            _: u32,
            _: u64,
            _: u32,
        ) -> Result<u64, NvStatus> {
            Ok(0x1000)
        }
        fn user_unmap(&mut self, _: OsToken, _: u64) {}
        fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
            Some(0)
        }
        fn add_context(&mut self, _: &MappingContext) -> NvStatus {
            status::OK
        }
        fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
        fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn register_user_pages(
            &mut self,
            _: u32,
            _: OsToken,
            _: u64,
            _: bool,
        ) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
        fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
            status::OK
        }
        fn flush_gpu_cache(&mut self, _: u32) {}
        fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unmap_video(&mut self, _: u32, _: u64) {}
    }

    let mut node = Box::new(Node::new());
    let mut g = gsp_gpu(0, 0x0100, 0x2208, 0x1720_00a1);
    if let Some(ref mut facts) = g.facts {
        facts.video = Some(super::memory::VideoRegion {
            base: 0x0080_0000,
            last: 0x2_dff0_0000,
        });
    }
    node.gpus.add(g).unwrap();
    node.gpu_open(0).unwrap();

    let mut os = DummyOs;
    let mut engine = NoEngine;
    let mut writes = UserWrites::default();
    let user = caller(11, true, 1);
    let client = root(&mut node, &user);
    let exec = |n: &mut Node,
                o: &mut DummyOs,
                e: &mut NoEngine,
                esc: u32,
                top: &mut [u8],
                p: &mut [u8],
                w: &mut UserWrites| {
        let call = Call {
            caller: user,
            escape: esc,
            control_node: true,
        };
        assert_eq!(n.execute_full(o, e, &call, top, p, &mut [], w), 0);
    };

    // Allocate device (0x101), dynamic NV01_MEMORY_VIRTUAL (0x102),
    // and Turing+ block-linear CLASS_VIDEO (0x103).
    let mut dev_p = device_block(client);
    let mut top = [0u8; 48];
    top[0..4].copy_from_slice(&client.to_le_bytes());
    top[4..8].copy_from_slice(&client.to_le_bytes());
    top[8..12].copy_from_slice(&0x101u32.to_le_bytes());
    top[12..16].copy_from_slice(&CLASS_DEVICE.to_le_bytes());
    top[16..24].copy_from_slice(&1u64.to_le_bytes());
    top[24..28].copy_from_slice(&(dev_p.len() as u32).to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_ALLOC,
        &mut top,
        &mut dev_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);

    let mut virt_p = [0u8; 24];
    top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    top[8..12].copy_from_slice(&0x102u32.to_le_bytes());
    top[12..16].copy_from_slice(&0x70u32.to_le_bytes());
    top[24..28].copy_from_slice(&(virt_p.len() as u32).to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_ALLOC,
        &mut top,
        &mut virt_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);

    let mut vid_p = [0u8; memory::PARAMS];
    vid_p[0..4].copy_from_slice(&0x474c_0000u32.to_le_bytes());
    // attr: FORMAT_BLOCK_LINEAR (bit 17 = 0x2_0000) | LOCATION_VIDMEM (0)
    vid_p[24..28].copy_from_slice(&0x0002_0000u32.to_le_bytes());
    vid_p[64..72].copy_from_slice(&0x0001_0000u64.to_le_bytes());
    top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    top[8..12].copy_from_slice(&0x103u32.to_le_bytes());
    top[12..16].copy_from_slice(&memory::CLASS_VIDEO.to_le_bytes());
    top[24..28].copy_from_slice(&(vid_p.len() as u32).to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_ALLOC,
        &mut top,
        &mut vid_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);
    // Turing+ CLASS_VIDEO normalizes 0xfe -> 0x06 (NV_MMU_PTE_KIND_GENERIC_MEMORY).
    assert_eq!(u32::from_le_bytes(vid_p[32..36].try_into().unwrap()), 0x06);
    assert!(matches!(
        node.classes.memory.find(client, 0x103).map(|m| m.backing),
        Some(Backing::Video { pte_kind: 0x06, .. })
    ));

    // NV01_CONTEXT_DMA (0x0002) stores ctxdma_flags, offset, and limit on Entry.
    let mut ctx_p = [0u8; 32];
    ctx_p[4..8].copy_from_slice(&0x2001_0000u32.to_le_bytes()); // BLOCKLINEAR
    ctx_p[8..12].copy_from_slice(&0x103u32.to_le_bytes());
    ctx_p[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    ctx_p[24..32].copy_from_slice(&0xefffu64.to_le_bytes());
    top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    top[8..12].copy_from_slice(&0x104u32.to_le_bytes());
    top[12..16].copy_from_slice(&0x2u32.to_le_bytes());
    top[24..28].copy_from_slice(&(ctx_p.len() as u32).to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_ALLOC,
        &mut top,
        &mut ctx_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);
    let ctx_entry = node.classes.find(client, 0x104).unwrap();
    assert_eq!(ctx_entry.ctxdma_flags, 0x2001_0000);
    assert_eq!(ctx_entry.ctxdma_offset, 0x1000);
    assert_eq!(ctx_entry.ctxdma_limit, 0xefff);

    // MAP_MEMORY_DMA (0x57) without DMA_OFFSET_FIXED: ignores uninitialized garbage in
    // dmaOffset, rounds unaligned (mem_offset=0x100, len=0x1234) up to page boundaries,
    // and returns aligned_va + page_off.
    let mut map_top = [0u8; 0x40];
    map_top[0..4].copy_from_slice(&client.to_le_bytes());
    map_top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    map_top[8..12].copy_from_slice(&0x102u32.to_le_bytes());
    map_top[12..16].copy_from_slice(&0x103u32.to_le_bytes());
    map_top[0x10..0x18].copy_from_slice(&0x100u64.to_le_bytes()); // mem_offset
    map_top[0x18..0x20].copy_from_slice(&0x1234u64.to_le_bytes()); // unrounded len
    map_top[0x20..0x24].copy_from_slice(&0x0008_0000u32.to_le_bytes()); // PTE_KIND_OVERRIDE
    map_top[0x28..0x2c].copy_from_slice(&0x00u32.to_le_bytes()); // kindOverride = PITCH (0)
    map_top[0x30..0x38].copy_from_slice(&0xdead_beef_1234_5677u64.to_le_bytes()); // garbage stack VA
    exec(
        &mut node,
        &mut os,
        &mut engine,
        0x57,
        &mut map_top,
        &mut [],
        &mut writes,
    );
    assert_eq!(
        u32::from_le_bytes(map_top[0x38..0x3c].try_into().unwrap()),
        0
    );
    let out_va = u64::from_le_bytes(map_top[0x30..0x38].try_into().unwrap());
    assert_eq!(out_va & 0xfff, 0x100);
    assert_ne!(out_va & !0xfff, 0xdead_beef_1234_5000);

    // MAP_MEMORY_DMA with NVOS46_FLAGS_DMA_OFFSET_FIXED (bit 15 = 0x8000) and mismatched
    // page offset fails with INVALID_ARGUMENT.
    let mut bad_top = [0u8; 0x40];
    bad_top[0..4].copy_from_slice(&client.to_le_bytes());
    bad_top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    bad_top[8..12].copy_from_slice(&0x102u32.to_le_bytes());
    bad_top[12..16].copy_from_slice(&0x103u32.to_le_bytes());
    bad_top[0x18..0x20].copy_from_slice(&0x1000u64.to_le_bytes());
    bad_top[0x20..0x24].copy_from_slice(&0x0000_8000u32.to_le_bytes()); // DMA_OFFSET_FIXED (bit 15)
    bad_top[0x30..0x38].copy_from_slice(&0x2_0000_0333u64.to_le_bytes()); // misaligned
    exec(
        &mut node,
        &mut os,
        &mut engine,
        0x57,
        &mut bad_top,
        &mut [],
        &mut writes,
    );
    assert_eq!(
        u32::from_le_bytes(bad_top[0x38..0x3c].try_into().unwrap()),
        status::INVALID_ARGUMENT.0
    );

    // MAP_MEMORY_DMA with NVOS46_FLAGS_DMA_OFFSET_FIXED (bit 15 = 0x8000) and aligned VA
    // on an un-ranged DMA handle selects fixed placement.
    let mut fixed_top = [0u8; 0x40];
    fixed_top[0..4].copy_from_slice(&client.to_le_bytes());
    fixed_top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    fixed_top[8..12].copy_from_slice(&0x102u32.to_le_bytes());
    fixed_top[12..16].copy_from_slice(&0x103u32.to_le_bytes());
    fixed_top[0x18..0x20].copy_from_slice(&0x1000u64.to_le_bytes());
    fixed_top[0x20..0x24].copy_from_slice(&0x0000_8000u32.to_le_bytes());
    fixed_top[0x30..0x38].copy_from_slice(&0x2_0000_0000u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        0x57,
        &mut fixed_top,
        &mut [],
        &mut writes,
    );
    assert_eq!(
        u32::from_le_bytes(fixed_top[0x38..0x3c].try_into().unwrap()),
        0
    );
    assert_eq!(
        u64::from_le_bytes(fixed_top[0x30..0x38].try_into().unwrap()),
        0x2_0000_0000
    );

    // MAP_MEMORY_DMA with bit 29 (NVOS46_FLAGS_DMA_UNICAST_REUSE_ALLOC) without bit 15
    // does not select fixed placement and allocates a dynamic VA instead.
    let mut reuse_top = [0u8; 0x40];
    reuse_top[0..4].copy_from_slice(&client.to_le_bytes());
    reuse_top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    reuse_top[8..12].copy_from_slice(&0x102u32.to_le_bytes());
    reuse_top[12..16].copy_from_slice(&0x103u32.to_le_bytes());
    reuse_top[0x18..0x20].copy_from_slice(&0x1000u64.to_le_bytes());
    reuse_top[0x20..0x24].copy_from_slice(&0x2000_0000u32.to_le_bytes()); // REUSE_ALLOC (bit 29)
    reuse_top[0x30..0x38].copy_from_slice(&0xdead_beef_1234_5677u64.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        0x57,
        &mut reuse_top,
        &mut [],
        &mut writes,
    );
    assert_eq!(
        u32::from_le_bytes(reuse_top[0x38..0x3c].try_into().unwrap()),
        0
    );
    let reuse_va = u64::from_le_bytes(reuse_top[0x30..0x38].try_into().unwrap());
    assert_eq!(reuse_va & 0xfff, 0);
    assert_ne!(reuse_va, 0xdead_beef_1234_5000);

    // Legacy RM_ALLOC_MEMORY class 0x3f (NV01_MEMORY_LOCAL_PRIVILEGED):
    // wrong allocation mode returns INVALID_FLAGS; valid ALLOC_NONE clears nonzero address.
    let dev_call = Call {
        caller: user,
        escape: escape::RM_ALLOC_MEMORY,
        control_node: false,
    };
    let mut bad_3f = [0u8; 56];
    bad_3f[0..4].copy_from_slice(&client.to_le_bytes());
    bad_3f[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    bad_3f[8..12].copy_from_slice(&0x13fu32.to_le_bytes());
    bad_3f[12..16].copy_from_slice(&0x3fu32.to_le_bytes());
    bad_3f[16..20].copy_from_slice(&0u32.to_le_bytes()); // missing ALLOC_NONE
    assert_eq!(
        node.execute_full(
            &mut os,
            &mut engine,
            &dev_call,
            &mut bad_3f,
            &mut [],
            &mut [],
            &mut writes,
        ),
        0
    );
    assert_eq!(
        u32::from_le_bytes(bad_3f[40..44].try_into().unwrap()),
        status::INVALID_FLAGS.0
    );

    let mut ok_3f = [0u8; 56];
    ok_3f[0..4].copy_from_slice(&client.to_le_bytes());
    ok_3f[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    ok_3f[8..12].copy_from_slice(&0x13fu32.to_le_bytes());
    ok_3f[12..16].copy_from_slice(&0x3fu32.to_le_bytes());
    ok_3f[16..20].copy_from_slice(&(1u32 << 16).to_le_bytes()); // NVOS02_FLAGS_ALLOC_NONE
    ok_3f[24..32].copy_from_slice(&0x1234_5678_9abc_def0u64.to_le_bytes()); // nonzero input addr
    assert_eq!(
        node.execute_full(
            &mut os,
            &mut engine,
            &dev_call,
            &mut ok_3f,
            &mut [],
            &mut [],
            &mut writes,
        ),
        0
    );
    assert_eq!(u32::from_le_bytes(ok_3f[40..44].try_into().unwrap()), 0);
    assert_eq!(
        u64::from_le_bytes(ok_3f[24..32].try_into().unwrap()),
        0,
        "class 0x3f ALLOC_NONE must clear the address field"
    );
    assert_eq!(
        u64::from_le_bytes(ok_3f[32..40].try_into().unwrap()),
        0xffff_ffff
    );

    // Turing+ CLASS_VIDEO (0x40) with attr=0 (PITCH) still chooses 0x06 (GENERIC_MEMORY),
    // matching memmgrChooseKind_TU102 (required by Vulkan VkDeviceMemory slabs).
    let mut slab_p = [0u8; memory::PARAMS];
    slab_p[0..4].copy_from_slice(&0x564b_0000u32.to_le_bytes());
    slab_p[64..72].copy_from_slice(&0x0001_0000u64.to_le_bytes());
    top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    top[8..12].copy_from_slice(&0x105u32.to_le_bytes());
    top[12..16].copy_from_slice(&memory::CLASS_VIDEO.to_le_bytes());
    top[24..28].copy_from_slice(&(slab_p.len() as u32).to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_ALLOC,
        &mut top,
        &mut slab_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);
    assert_eq!(u32::from_le_bytes(slab_p[32..36].try_into().unwrap()), 0x06);

    // Allocate a 0x90f1 VA space (0x107), then a Turing+ CLASS_VIRTUAL (0x50a0) DEPTH/Z24S8
    // range (0x106) and verify pte_kind=0x03 is recorded on Backing::Virtual for Vulkan
    // MAP_MEMORY_DMA with flags & 0x8 (virtmemMapTo_IMPL 0x300210).
    let mut vas_p = [0u8; 56];
    vas_p[0..4].copy_from_slice(&0u32.to_le_bytes()); // index
    top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    top[8..12].copy_from_slice(&0x107u32.to_le_bytes());
    top[12..16].copy_from_slice(&0x90f1u32.to_le_bytes());
    top[24..28].copy_from_slice(&(vas_p.len() as u32).to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_ALLOC,
        &mut top,
        &mut vas_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);

    let mut vdepth_p = [0u8; memory::PARAMS];
    vdepth_p[0..4].copy_from_slice(&0x564b_0000u32.to_le_bytes());
    vdepth_p[4..8].copy_from_slice(&1u32.to_le_bytes()); // NVOS32_TYPE_DEPTH
    vdepth_p[8..12].copy_from_slice(&memory::FLAG_VIRTUAL.to_le_bytes());
    vdepth_p[24..28].copy_from_slice(&0x000a_0004u32.to_le_bytes()); // DEPTH_32 | Z24S8
    vdepth_p[64..72].copy_from_slice(&0x0001_0000u64.to_le_bytes());
    vdepth_p[108..112].copy_from_slice(&0x107u32.to_le_bytes()); // hVASpace
    top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    top[8..12].copy_from_slice(&0x106u32.to_le_bytes());
    top[12..16].copy_from_slice(&memory::CLASS_VIRTUAL.to_le_bytes());
    top[24..28].copy_from_slice(&(vdepth_p.len() as u32).to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_ALLOC,
        &mut top,
        &mut vdepth_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);
    assert_eq!(
        u32::from_le_bytes(vdepth_p[32..36].try_into().unwrap()),
        0x03
    );
    assert!(matches!(
        node.classes.memory.find(client, 0x106).map(|m| m.backing),
        Some(Backing::Virtual {
            pte_kind: 0x03,
            sparse: false,
            ..
        })
    ));

    // Allocate a FLAG_SPARSE | FLAG_VIRTUAL range (0x108) and verify sparse=true is recorded.
    let mut vsparse_p = [0u8; memory::PARAMS];
    vsparse_p[0..4].copy_from_slice(&0x564b_0000u32.to_le_bytes());
    vsparse_p[8..12].copy_from_slice(&(memory::FLAG_VIRTUAL | memory::FLAG_SPARSE).to_le_bytes());
    vsparse_p[64..72].copy_from_slice(&0x0010_0000u64.to_le_bytes());
    vsparse_p[108..112].copy_from_slice(&0x107u32.to_le_bytes());
    top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    top[8..12].copy_from_slice(&0x108u32.to_le_bytes());
    top[12..16].copy_from_slice(&memory::CLASS_VIRTUAL.to_le_bytes());
    top[24..28].copy_from_slice(&(vsparse_p.len() as u32).to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        escape::RM_ALLOC,
        &mut top,
        &mut vsparse_p,
        &mut writes,
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);
    assert!(matches!(
        node.classes.memory.find(client, 0x108).map(|m| m.backing),
        Some(Backing::Virtual {
            pte_kind: 0x06,
            sparse: true,
            range: Some(_),
            ..
        })
    ));

    // MAP_MEMORY_DMA with mutually exclusive flags 0x0008_0008 fails with INVALID_ARGUMENT.
    let mut conflict_top = [0u8; 0x40];
    conflict_top[0..4].copy_from_slice(&client.to_le_bytes());
    conflict_top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    conflict_top[8..12].copy_from_slice(&0x106u32.to_le_bytes());
    conflict_top[12..16].copy_from_slice(&0x105u32.to_le_bytes());
    conflict_top[0x18..0x20].copy_from_slice(&0x1000u64.to_le_bytes());
    conflict_top[0x20..0x24].copy_from_slice(&0x0008_0008u32.to_le_bytes());
    exec(
        &mut node,
        &mut os,
        &mut engine,
        0x57,
        &mut conflict_top,
        &mut [],
        &mut writes,
    );
    assert_eq!(
        u32::from_le_bytes(conflict_top[0x38..0x3c].try_into().unwrap()),
        status::INVALID_ARGUMENT.0
    );
}

#[test]
fn gv11b_volta_device_and_subdevice_controls_succeed_while_unidentified_is_rejected() {
    use crate::rmapi::client::UserWrites;
    use crate::rmapi::escape;
    use crate::rmapi::node::{Call, ControlNode, Step};
    use crate::rmapi::server::Caller;
    use crate::rmapi::system::Gpu;
    use crate::rmapi::vaspace::{CLASS_VASPACE, CMD_VA_CAPS, PARAMS_BYTES, VA_CAPS_BYTES};
    use nv_rs_abi::{CardInfo, PciInfo, RmControl, Wire};

    let run_for_boot0 = |boot0: u32, device_id: u16| -> (GpuFacts, u32, u32, u32, u32, u32) {
        let mut node = ControlNode::<8, 64>::new();
        let gpu_id = u32::from(device_id);
        let facts = GpuFacts::new(boot0, (u32::from(device_id) << 16) | 0x10de, 0, boot0 as u8);
        let facts_copy = facts;
        node.gpus
            .add(Gpu {
                card: CardInfo {
                    valid: 0,
                    pci_info: PciInfo {
                        domain: 0,
                        bus: 0,
                        slot: 0,
                        function: 0,
                        vendor_id: 0x10de,
                        device_id,
                    },
                    gpu_id,
                    interrupt_line: 0,
                    reg_address: 0x1700_0000,
                    reg_size: 0x0100_0000,
                    fb_address: 0,
                    fb_size: 0,
                    minor_number: 0,
                    dev_name: [0; 10],
                },
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(facts),
                opens: 0,
            })
            .unwrap();
        node.gpu_open(0).unwrap();

        let who = Caller {
            owner: 1,
            pid: 1,
            admin: false,
            gpu_access: 1,
            pinned: false,
        };
        let mut exec = |esc: u32, top: &mut [u8], params: &mut [u8]| -> i32 {
            let call = Call {
                caller: who,
                escape: esc,
                control_node: true,
            };
            let mut writes = UserWrites::default();
            match node.prepare(&call, top) {
                Step::Finish(rc) => rc,
                Step::Copy { .. } => node.execute(&call, top, params, &mut writes),
            }
        };

        let mut root_req = [0u8; 0x30];
        assert_eq!(exec(escape::RM_ALLOC, &mut root_req, &mut []), 0);
        let client = u32::from_le_bytes(root_req[8..12].try_into().unwrap());

        let mut dev_params = [0u8; 56];
        dev_params[4..8].copy_from_slice(&client.to_le_bytes());
        dev_params[48] = 2;
        let mut dev_req = [0u8; 0x30];
        dev_req[0..4].copy_from_slice(&client.to_le_bytes());
        dev_req[4..8].copy_from_slice(&client.to_le_bytes());
        dev_req[12..16].copy_from_slice(&0x80u32.to_le_bytes());
        dev_req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        assert_eq!(exec(escape::RM_ALLOC, &mut dev_req, &mut dev_params), 0);
        let device = u32::from_le_bytes(dev_req[8..12].try_into().unwrap());

        let mut sub_params = [0u8; 4];
        let mut sub_req = [0u8; 0x30];
        sub_req[0..4].copy_from_slice(&client.to_le_bytes());
        sub_req[4..8].copy_from_slice(&device.to_le_bytes());
        sub_req[12..16].copy_from_slice(&0x2080u32.to_le_bytes());
        sub_req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        assert_eq!(exec(escape::RM_ALLOC, &mut sub_req, &mut sub_params), 0);
        let subdevice = u32::from_le_bytes(sub_req[8..12].try_into().unwrap());

        let mut va_params = [0u8; PARAMS_BYTES];
        let mut va_req = [0u8; 0x30];
        va_req[0..4].copy_from_slice(&client.to_le_bytes());
        va_req[4..8].copy_from_slice(&device.to_le_bytes());
        va_req[12..16].copy_from_slice(&CLASS_VASPACE.to_le_bytes());
        va_req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        assert_eq!(exec(escape::RM_ALLOC, &mut va_req, &mut va_params), 0);
        let vaspace = u32::from_le_bytes(va_req[8..12].try_into().unwrap());
        let st_va_alloc = u32::from_le_bytes(va_req[40..44].try_into().unwrap());

        let mut ctrl = |obj: u32, cmd: u32, params: &mut [u8]| -> u32 {
            let mut top = [0u8; RmControl::SIZE];
            RmControl {
                h_client: client,
                h_object: obj,
                cmd,
                flags: 0,
                params: 0x1000,
                params_size: params.len() as u32,
                status: 0,
            }
            .encode(&mut top)
            .unwrap();
            assert_eq!(exec(escape::RM_CONTROL, &mut top, params), 0);
            RmControl::decode(&top).unwrap().status
        };

        let mut p_num_sub = [0u8; 4];
        let st_num_sub = ctrl(device, CMD_NUM_SUBDEVICES, &mut p_num_sub);
        let num_sub = u32::from_le_bytes(p_num_sub);

        let mut p_mfg = [0u8; 4];
        let st_mfg = ctrl(subdevice, CMD_MC_GET_MANUFACTURER, &mut p_mfg);

        let mut va_caps = [0u8; VA_CAPS_BYTES];
        va_caps[164..168].copy_from_slice(&vaspace.to_le_bytes());
        let st_va_caps = ctrl(device, CMD_VA_CAPS, &mut va_caps);

        (
            facts_copy,
            st_num_sub,
            num_sub,
            st_mfg,
            st_va_alloc,
            st_va_caps,
        )
    };

    let (gv100, st_sub_100, num_100, st_mfg_100, st_va_100, st_caps_100) =
        run_for_boot0(0x1400_00a1, 0x1db5);
    assert!(gv100.is_gv100());
    assert!(!gv100.is_gv11b());
    assert!(gv100.is_volta());
    assert_eq!(st_sub_100, status::OK.0);
    assert_eq!(num_100, 1);
    assert_eq!(st_mfg_100, status::OK.0);
    assert_eq!(st_va_100, status::OK.0);
    assert_eq!(st_caps_100, status::OK.0);

    let (gv11b, st_sub_11b, num_11b, st_mfg_11b, st_va_11b, st_caps_11b) =
        run_for_boot0(0x15b0_00a2, 0x15b0);
    assert!(!gv11b.is_gv100());
    assert!(gv11b.is_gv11b());
    assert!(gv11b.is_volta());
    assert_eq!(st_sub_11b, status::OK.0);
    assert_eq!(num_11b, 1);
    assert_eq!(st_mfg_11b, status::OK.0);
    assert_eq!(st_va_11b, status::OK.0);
    assert_eq!(st_caps_11b, status::OK.0);

    let (unidentified, st_sub_other, _, st_mfg_other, st_va_other, st_caps_other) =
        run_for_boot0(0, 0x1e04);
    assert!(!unidentified.is_volta());
    assert_eq!(st_sub_other, status::NOT_SUPPORTED.0);
    assert_eq!(st_mfg_other, status::NOT_SUPPORTED.0);
    assert_eq!(st_va_other, status::NOT_SUPPORTED.0);
    assert_eq!(st_caps_other, status::NOT_SUPPORTED.0);
}

#[test]
fn gv100_get_pids_and_get_pid_info_report_processes_and_vram() {
    use crate::rmapi::pid_info as pi;

    let mut node = Box::new(Node::new());
    let mut gpu = v100(0);
    let mut facts = GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0x1249_10de, 0xa1);
    facts.video = Some(crate::rmapi::memory::VideoRegion {
        base: 0,
        last: (32u64 << 30) - 1,
    });
    gpu.facts = Some(facts);
    node.gpus.add(gpu).unwrap();
    node.gpu_open(0).unwrap();

    let c1 = Caller {
        pid: 4100,
        ..caller(1, false, 1)
    };
    let c2 = Caller {
        pid: 4200,
        ..caller(2, false, 1)
    };

    let mut alloc_subdev = |who: Caller| -> (u32, u32, u32) {
        let client = root(&mut node, &who);
        let mut dev_req = [0u8; 0x30];
        dev_req[0..4].copy_from_slice(&client.to_le_bytes());
        dev_req[4..8].copy_from_slice(&client.to_le_bytes());
        dev_req[12..16].copy_from_slice(&CLASS_DEVICE.to_le_bytes());
        dev_req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut dev_params = device_block(client).to_vec();
        let (rc, reply) = escape_call(
            &mut node,
            &Call {
                caller: who,
                escape: escape::RM_ALLOC,
                control_node: true,
            },
            &dev_req,
            &mut dev_params,
        );
        assert_eq!((rc, word(&reply, 40)), (0, status::OK.0));
        let dev = word(&reply, 8);

        let mut sub_req = [0u8; 0x30];
        sub_req[0..4].copy_from_slice(&client.to_le_bytes());
        sub_req[4..8].copy_from_slice(&dev.to_le_bytes());
        sub_req[12..16].copy_from_slice(&CLASS_SUBDEVICE.to_le_bytes());
        sub_req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut sub_params = std::vec![0u8; 4];
        let (rc, reply) = escape_call(
            &mut node,
            &Call {
                caller: who,
                escape: escape::RM_ALLOC,
                control_node: true,
            },
            &sub_req,
            &mut sub_params,
        );
        assert_eq!((rc, word(&reply, 40)), (0, status::OK.0));
        let sub = word(&reply, 8);
        (client, dev, sub)
    };

    let (client1, dev1, sub1) = alloc_subdev(c1);
    let _ = alloc_subdev(c2);

    // Allocate 4 MiB video memory (class 0x40) for client1 (PID 4100) via NV_ESC_RM_ALLOC.
    let mut vid_req = [0u8; 0x30];
    vid_req[0..4].copy_from_slice(&client1.to_le_bytes());
    vid_req[4..8].copy_from_slice(&dev1.to_le_bytes());
    vid_req[8..12].copy_from_slice(&0x300u32.to_le_bytes());
    vid_req[12..16].copy_from_slice(&0x40u32.to_le_bytes());
    vid_req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    let mut vid_params = std::vec![0u8; crate::rmapi::memory::PARAMS];
    vid_params[0..4].copy_from_slice(&client1.to_le_bytes()); // owner
    vid_params[64..72].copy_from_slice(&(4u64 << 20).to_le_bytes()); // size
    let (rc, reply) = escape_call(
        &mut node,
        &Call {
            caller: c1,
            escape: escape::RM_ALLOC,
            control_node: true,
        },
        &vid_req,
        &mut vid_params,
    );
    assert_eq!((rc, word(&reply, 40)), (0, status::OK.0));

    // 1. NV2080_CTRL_CMD_GPU_GET_PIDS (0x2080_018d) for NV20_SUBDEVICE_0 (0x2080) lists both PIDs.
    let mut pids_params = std::vec![0u8; pi::GET_PIDS_PARAMS];
    pids_params[4..8].copy_from_slice(&0x2080u32.to_le_bytes());
    let mut ctrl_top = [0u8; 32];
    ctrl_top[0..4].copy_from_slice(&client1.to_le_bytes());
    ctrl_top[4..8].copy_from_slice(&sub1.to_le_bytes());
    ctrl_top[8..12].copy_from_slice(&pi::CMD_GET_PIDS.to_le_bytes());
    ctrl_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    ctrl_top[24..28].copy_from_slice(&(pi::GET_PIDS_PARAMS as u32).to_le_bytes());
    let (rc, reply) = escape_call(
        &mut node,
        &Call {
            caller: c1,
            escape: escape::RM_CONTROL,
            control_node: true,
        },
        &ctrl_top,
        &mut pids_params,
    );
    assert_eq!((rc, word(&reply, 28)), (0, status::OK.0));
    assert_eq!(word(&pids_params, 8), 2);
    let mut got_pids = [word(&pids_params, 12), word(&pids_params, 16)];
    got_pids.sort();
    assert_eq!(got_pids, [4100, 4200]);

    // 2. NV2080_CTRL_CMD_GPU_GET_PID_INFO (0x2080_018e) reports 4 MiB private VRAM for PID 4100.
    let mut info_params = std::vec![0u8; pi::GET_PID_INFO_PARAMS];
    info_params[0..4].copy_from_slice(&2u32.to_le_bytes());
    info_params[8..12].copy_from_slice(&4100u32.to_le_bytes());
    info_params[80..84].copy_from_slice(&4200u32.to_le_bytes());
    ctrl_top[8..12].copy_from_slice(&pi::CMD_GET_PID_INFO.to_le_bytes());
    ctrl_top[24..28].copy_from_slice(&(pi::GET_PID_INFO_PARAMS as u32).to_le_bytes());
    let (rc, reply) = escape_call(
        &mut node,
        &Call {
            caller: c1,
            escape: escape::RM_CONTROL,
            control_node: true,
        },
        &ctrl_top,
        &mut info_params,
    );
    assert_eq!((rc, word(&reply, 28)), (0, status::OK.0));
    assert_eq!(word(&info_params, 16), status::OK.0);
    assert_eq!(
        u64::from_le_bytes(info_params[24..32].try_into().unwrap()),
        4u64 << 20
    );
    assert_eq!(word(&info_params, 88), status::OK.0);
    assert_eq!(
        u64::from_le_bytes(info_params[96..104].try_into().unwrap()),
        0
    );
}

#[test]
fn deprecated_v1_nvdec_get_caps_and_perf_get_level_info_match_580_178_04() {
    use crate::rmapi::channel::NoEngine;
    use crate::rmapi::memory::NoOs;

    let mut node = Box::new(Node::new());
    let mut gpu = v100(0);
    gpu.facts = Some(GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0x1249_10de, 0xa1));
    node.gpus.add(gpu).unwrap();
    node.gpu_open(0).unwrap();
    let c1 = caller(1, false, 1);

    let client = root(&mut node, &c1);

    let mut dev_req = [0u8; 0x30];
    dev_req[0..4].copy_from_slice(&client.to_le_bytes());
    dev_req[4..8].copy_from_slice(&client.to_le_bytes());
    dev_req[12..16].copy_from_slice(&CLASS_DEVICE.to_le_bytes());
    dev_req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    let mut dev_params = device_block(client).to_vec();
    let (rc, reply) = escape_call(
        &mut node,
        &Call {
            caller: c1,
            escape: escape::RM_ALLOC,
            control_node: true,
        },
        &dev_req,
        &mut dev_params,
    );
    assert_eq!((rc, word(&reply, 40)), (0, status::OK.0));
    let dev = word(&reply, 8);

    let mut sub_req = [0u8; 0x30];
    sub_req[0..4].copy_from_slice(&client.to_le_bytes());
    sub_req[4..8].copy_from_slice(&dev.to_le_bytes());
    sub_req[12..16].copy_from_slice(&CLASS_SUBDEVICE.to_le_bytes());
    sub_req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    let mut sub_params = std::vec![0u8; 4];
    let (rc, reply) = escape_call(
        &mut node,
        &Call {
            caller: c1,
            escape: escape::RM_ALLOC,
            control_node: true,
        },
        &sub_req,
        &mut sub_params,
    );
    assert_eq!((rc, word(&reply, 40)), (0, status::OK.0));
    let sub = word(&reply, 8);

    // 1. 0x0080_1c01 NV0080_CTRL_CMD_NVDEC_GET_CAPS (`_nv012973rm`, 24 B):
    //    capsTblSize == 8 with non-null capsTbl populates nested [0x01, 0, 0, 0, 0x16, 0, 0, 0].
    let mut nvdec_p = [0u8; 24];
    nvdec_p[0..4].copy_from_slice(&8u32.to_le_bytes());
    nvdec_p[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
    let mut ctrl_top = [0u8; 32];
    ctrl_top[0..4].copy_from_slice(&client.to_le_bytes());
    ctrl_top[4..8].copy_from_slice(&dev.to_le_bytes());
    ctrl_top[8..12].copy_from_slice(&0x0080_1c01u32.to_le_bytes());
    ctrl_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    ctrl_top[24..28].copy_from_slice(&24u32.to_le_bytes());
    let nested = Node::nested_plan(&ctrl_top, &nvdec_p);
    assert_eq!(nested.map(|n| n.len), Some(8));
    let mut caps_buf = [0xffu8; 8];
    let mut writes = UserWrites::new();
    let rc = node.execute_full(
        &mut NoOs,
        &mut NoEngine,
        &Call {
            caller: c1,
            escape: escape::RM_CONTROL,
            control_node: true,
        },
        &mut ctrl_top,
        &mut nvdec_p,
        &mut caps_buf,
        &mut writes,
    );
    assert_eq!((rc, word(&ctrl_top, 28)), (0, status::OK.0));
    assert_eq!(caps_buf, [0x01, 0, 0, 0, 0x16, 0, 0, 0]);

    // Invalid capsTblSize != 8 returns INVALID_ARGUMENT.
    nvdec_p[0..4].copy_from_slice(&4u32.to_le_bytes());
    ctrl_top[28..32].fill(0);
    let rc = node.execute_full(
        &mut NoOs,
        &mut NoEngine,
        &Call {
            caller: c1,
            escape: escape::RM_CONTROL,
            control_node: true,
        },
        &mut ctrl_top,
        &mut nvdec_p,
        &mut [],
        &mut writes,
    );
    assert_eq!((rc, word(&ctrl_top, 28)), (0, status::INVALID_ARGUMENT.0));

    // 2. 0x2080_2002 NV2080_CTRL_CMD_PERF_GET_LEVEL_INFO (`_nv012984rm`, 24 B):
    //    size > 32 -> INVALID_ARGUMENT; valid size -> delegates to 0x2080_200b (NOT_SUPPORTED).
    let mut perf_p = std::vec![0u8; 24];
    perf_p[16..20].copy_from_slice(&33u32.to_le_bytes());
    ctrl_top = [0u8; 32];
    ctrl_top[0..4].copy_from_slice(&client.to_le_bytes());
    ctrl_top[4..8].copy_from_slice(&sub.to_le_bytes());
    ctrl_top[8..12].copy_from_slice(&0x2080_2002u32.to_le_bytes());
    ctrl_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    ctrl_top[24..28].copy_from_slice(&24u32.to_le_bytes());
    let (rc, reply) = escape_call(
        &mut node,
        &Call {
            caller: c1,
            escape: escape::RM_CONTROL,
            control_node: true,
        },
        &ctrl_top,
        &mut perf_p,
    );
    assert_eq!((rc, word(&reply, 28)), (0, status::INVALID_ARGUMENT.0));

    perf_p[16..20].copy_from_slice(&0u32.to_le_bytes());
    let (rc, reply) = escape_call(
        &mut node,
        &Call {
            caller: c1,
            escape: escape::RM_CONTROL,
            control_node: true,
        },
        &ctrl_top,
        &mut perf_p,
    );
    assert_eq!((rc, word(&reply, 28)), (0, status::NOT_SUPPORTED.0));
}

#[test]
fn first_subdevice_for_gpu_matches_gpu_id_zero_exactly() {
    let mut node = Node::new();
    node.classes
        .insert_entry(Entry {
            client: 0xc1d0_0001,
            handle: 0x2081,
            parent: 0x8001,
            kind: Kind::Subdevice,
            gpu_id: 1,
            instance: 1,
            cache_instance: None,
            watchdog: crate::rmapi::providers::kernel_rc::Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: None,
            default_space_id: 0,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        })
        .unwrap();
    // Exact lookup for GPU 0 must NOT return GPU 1's subdevice.
    assert_eq!(
        node.classes.first_subdevice_for_gpu(0xc1d0_0001, Some(0)),
        None
    );
    // Explicit wildcard (`None`) still matches any GPU.
    assert_eq!(
        node.classes.first_subdevice_for_gpu(0xc1d0_0001, None),
        Some(0x2081)
    );
    // Once GPU 0 has its own subdevice, `Some(0)` returns GPU 0's subdevice.
    node.classes
        .insert_entry(Entry {
            client: 0xc1d0_0001,
            handle: 0x2080,
            parent: 0x8000,
            kind: Kind::Subdevice,
            gpu_id: 0,
            instance: 0,
            cache_instance: None,
            watchdog: crate::rmapi::providers::kernel_rc::Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: None,
            default_space_id: 0,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        })
        .unwrap();
    assert_eq!(
        node.classes.first_subdevice_for_gpu(0xc1d0_0001, Some(0)),
        Some(0x2080)
    );
    assert_eq!(
        node.classes.first_subdevice_for_gpu(0xc1d0_0001, Some(1)),
        Some(0x2081)
    );
}

/// Both strings as stock 580.178.04 returns them on a physical Tesla P40.
#[test]
fn tesla_p40_name_strings_match_stock() {
    use crate::rmapi::gpu::{gpu_name_string, gpu_short_name_string};

    let p40 = GpuFacts::new(0x1320_00a1, 0x1b38_10de, 0x11d9_10de, 0xa1);
    let mut name = [0xaau8; 132];
    name[..4].fill(0);
    assert_eq!(gpu_name_string(&p40, &mut name), status::OK);
    assert_eq!(&name[4..14], b"Tesla P40\0");

    let mut short = [0xaau8; 64];
    assert_eq!(gpu_short_name_string(&p40, &mut short), status::OK);
    assert_eq!(&short[..10], b"GP102GL-A\0");

    // TITAN Xp (0x1b02) resolves its stock product-table name; an unlisted GP102 ID
    // falls back to the generic Pascal string while keeping the GP10x short name.
    let titan_xp = GpuFacts::new(0x1320_00a1, 0x1b02_10de, 0, 0xa1);
    assert_eq!(gpu_name_string(&titan_xp, &mut name), status::OK);
    assert_eq!(&name[4..20], b"NVIDIA TITAN Xp\0");

    let unlisted = GpuFacts::new(0x1320_00a1, 0x1bff_10de, 0, 0xa1);
    assert_eq!(gpu_name_string(&unlisted, &mut name), status::OK);
    assert_eq!(&name[4..24], b"NVIDIA Pascal GP10x\0");
    assert_eq!(gpu_short_name_string(&unlisted, &mut short), status::OK);
    assert_eq!(&short[..6], b"GP10x\0");
}

/// Live stock 580.178.04 [O] captures on physical 2x Tesla M60 (`0000:06:00.0` & `0000:07:00.0`,
/// `10de:13f2` / `10de:115e`) and Tesla P40 (`0000:82:00.0`, `10de:1b38` / `10de:11d9`):
/// `0x20800110`, `0x20800111`, `0x20801801`, and `0x20802a0a`.
#[test]
fn tesla_m60_and_p40_stock_580_captures_match_byte_for_byte() {
    use crate::rmapi::gpu::{
        ce_all_caps_for_arch, gpu_name_string, gpu_short_name_string, pci_info,
    };
    use crate::rmapi::providers::kernel_ce::{CeMapping, GRCE_COUNT, PCE_COUNT};

    let m60 = GpuFacts::new(0x1240_00a1, 0x13f2_10de, 0x115e_10de, 0xa1);
    let mut name = [0xaau8; 132];
    name[..4].fill(0);
    assert_eq!(gpu_name_string(&m60, &mut name), status::OK);
    assert_eq!(&name[4..14], b"Tesla M60\0");

    let mut short = [0xaau8; 64];
    assert_eq!(gpu_short_name_string(&m60, &mut short), status::OK);
    assert_eq!(&short[..10], b"GM204GL-A\0");

    let mut pci = [0u8; 16];
    assert_eq!(pci_info(&m60, &mut pci), status::OK);
    assert_eq!(
        u32::from_le_bytes(pci[0..4].try_into().unwrap()),
        0x13f2_10de
    );
    assert_eq!(
        u32::from_le_bytes(pci[4..8].try_into().unwrap()),
        0x115e_10de
    );
    assert_eq!(u32::from_le_bytes(pci[8..12].try_into().unwrap()), 0xa1);
    assert_eq!(u32::from_le_bytes(pci[12..16].try_into().unwrap()), 0x13f2);

    // Unlisted GM204 keeps the generic GM20x short name.
    let unlisted_gm204 = GpuFacts::new(0x1240_00a1, 0x13ff_10de, 0, 0xa1);
    assert_eq!(
        gpu_short_name_string(&unlisted_gm204, &mut short),
        status::OK
    );
    assert_eq!(&short[..6], b"GM20x\0");

    // Physical Tesla M60 0x20802a0a (full 136-byte buffer): [0x360, 0x360, 0x361, 0x0], present = 0x07.
    let mut m60_regs = [0xbadf_1000u32; PCE_COUNT + GRCE_COUNT];
    m60_regs[0] = 0;
    m60_regs[1] = 1;
    m60_regs[2] = 2;
    m60_regs[9] = 0;
    m60_regs[10] = 0;
    let m60_ce = CeMapping::from_registers_for_arch([0x120, 4, 0xa1], &m60_regs).unwrap();
    let mut ce_params = [0xaau8; 136];
    assert_eq!(
        ce_all_caps_for_arch([0x120, 4, 0xa1], 0, &m60_ce, &mut ce_params),
        status::OK
    );
    let mut expected_m60_ce = [0u8; 136];
    expected_m60_ce[0..6].copy_from_slice(&[0x60, 0x03, 0x60, 0x03, 0x61, 0x03]);
    expected_m60_ce[0x80] = 0x07;
    assert_eq!(ce_params, expected_m60_ce);

    // Physical Tesla P40 (10de:1b38 / 10de:11d9) 0x20802a0a (full 136-byte buffer):
    // [0x3e3, 0x3e3, 0x3e0, 0x3e0], present = 0x0f.
    let mut p40_regs = [0xbadf_1000u32; PCE_COUNT + GRCE_COUNT];
    p40_regs[0] = 2;
    p40_regs[1] = 3;
    p40_regs[2] = 0xf;
    p40_regs[3] = 0xf;
    p40_regs[9] = (1 << 30) | 2;
    p40_regs[10] = (1 << 30) | 3;
    let p40_ce = CeMapping::from_registers_for_arch([0x130, 2, 0xa1], &p40_regs).unwrap();
    let mut p40_ce_params = [0xaau8; 136];
    assert_eq!(
        crate::rmapi::gpu::ce_all_caps_for_gpu(
            [0x130, 2, 0xa1],
            0x1b38_10de,
            0,
            &p40_ce,
            &mut p40_ce_params
        ),
        status::OK
    );
    let mut expected_p40_ce = [0u8; 136];
    expected_p40_ce[0..8].copy_from_slice(&[0xe3, 0x03, 0xe3, 0x03, 0xe0, 0x03, 0xe0, 0x03]);
    expected_p40_ce[0x80] = 0x0f;
    assert_eq!(p40_ce_params, expected_p40_ce);
}

/// `0x20800111` on the Tesla P100 PCIe 16 GB (10de:15f8): stock 580.178.04 answers "GP100GL-A"
/// [O]. Another GP100 device id keeps "GP100"; GV100 keeps "GV100GL-A".
#[test]
fn gp100_pcie_16gb_short_name_matches_stock() {
    let short = |boot0: u32, pci: u32| {
        let mut params = [0xaau8; 64];
        let facts = GpuFacts::new(boot0, pci, 0x118f_10de, 0xa1);
        assert_eq!(gpu_short_name_string(&facts, &mut params), status::OK);
        let end = params.iter().position(|&b| b == 0).unwrap();
        assert!(params[end..].iter().all(|&b| b == 0));
        String::from_utf8(params[..end].to_vec()).unwrap()
    };
    assert_eq!(short(0x1300_00a1, 0x15f8_10de), "GP100GL-A");
    assert_eq!(short(0x1300_00a1, 0x15f7_10de), "GP100");
    assert_eq!(short(0x1400_00a1, 0x1db5_10de), "GV100GL-A");
}

/// `0x20800111` on the GTX 850M (10de:1391): stock 580.196.11 answers "GM107-A" [O]. Another
/// GM107 device id keeps "GM10x".
#[test]
fn gtx_850m_short_name_matches_stock() {
    let short = |pci: u32| {
        let mut params = [0xaau8; 64];
        let facts = GpuFacts::new(0x1170_00a2, pci, 0x178d_1043, 0xa2);
        assert_eq!(gpu_short_name_string(&facts, &mut params), status::OK);
        let end = params.iter().position(|&b| b == 0).unwrap();
        String::from_utf8(params[..end].to_vec()).unwrap()
    };
    assert_eq!(short(0x1391_10de), "GM107-A");
    assert_eq!(short(0x1380_10de), "GM10x");
}

/// Product-table name resolution covers Ada (RTX 4070 Ti SUPER 0x2705, #533),
/// CMP unlock SKUs (CMP 100-210 0x1df4, #399), subsystem-specific SKUs,
/// UTF-16LE output (`flags == 1`), and architecture fallback for unlisted IDs.
#[test]
fn product_table_gpu_name_strings_resolve_stock_and_subsystem_names() {
    use crate::rmapi::gpu::gpu_name_string;

    let cases: &[(u32, u32, u32, &[u8])] = &[
        // Ada Lovelace AD103: GeForce RTX 4070 Ti SUPER (#533)
        (
            0x1930_00a1,
            0x2705_10de,
            0,
            b"NVIDIA GeForce RTX 4070 Ti SUPER",
        ),
        // Ada Lovelace AD102: GeForce RTX 4090
        (0x1920_00a1, 0x2684_10de, 0, b"NVIDIA GeForce RTX 4090"),
        // Volta CMP 100-210 12 GB (#399, CMP_UNLOCK_PRODUCTS fallback)
        (
            0x1400_00a1,
            0x1df4_10de,
            0,
            b"NVIDIA CMP 100-210 (GV100 Unlocked)",
        ),
        // Subsystem-specific SKU: Tesla V100-SXM2-32GB-LS (subvendor 0x10de, subdevice 0x1308)
        (
            0x1400_00a1,
            0x1db5_10de,
            0x1308_10de,
            b"Tesla V100-SXM2-32GB-LS",
        ),
        // Subsystem-specific SKU: GA107M RTX 3050 Laptop GPU
        (
            0x1770_00a1,
            0x25a2_10de,
            0x0b19_1028,
            b"NVIDIA GeForce RTX 3050 Laptop GPU",
        ),
        // Blackwell GB202: GeForce RTX 5090
        (0x1b20_00a1, 0x2b85_10de, 0, b"NVIDIA GeForce RTX 5090"),
        // Unlisted Ada device falls back to architecture name
        (0x1930_00a1, 0x27ff_10de, 0, b"NVIDIA Ada Lovelace AD10x"),
    ];
    for &(boot0, pci_dev, pci_sub, expected) in cases {
        let gpu = GpuFacts::new(boot0, pci_dev, pci_sub, 0xa1);
        let mut ascii = [0xaa_u8; 132];
        ascii[..4].fill(0);
        assert_eq!(gpu_name_string(&gpu, &mut ascii), status::OK);
        let nul = ascii[4..].iter().position(|&b| b == 0).unwrap();
        assert_eq!(&ascii[4..4 + nul], expected);
        assert!(ascii[4 + nul..].iter().all(|&b| b == 0));
    }

    // UTF-16LE encoding (flags == 1) for RTX 4070 Ti SUPER (0x2705)
    let rtx4070tis = GpuFacts::new(0x1930_00a1, 0x2705_10de, 0, 0xa1);
    let mut wide = [0xaa_u8; 132];
    wide[..4].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(gpu_name_string(&rtx4070tis, &mut wide), status::OK);
    let expected = b"NVIDIA GeForce RTX 4070 Ti SUPER";
    for (i, &b) in expected.iter().enumerate() {
        assert_eq!(wide[4 + 2 * i], b);
        assert_eq!(wide[4 + 2 * i + 1], 0);
    }
    assert_eq!(wide[4 + 2 * expected.len()], 0);
    assert_eq!(wide[4 + 2 * expected.len() + 1], 0);
}

/// Both strings as stock 580.196.07 returns them on a GeForce GTX 1080 Ti
/// (ASUS `1043:85f1`, VBIOS 86.02.39.00.54; userspace ioctl capture of `cuInit`
/// and `nvidia-smi`, reported on #545).
#[test]
fn gtx_1080_ti_name_strings_match_stock() {
    use crate::rmapi::gpu::{gpu_name_string, gpu_short_name_string};

    let gtx1080ti = GpuFacts::new(0x1320_00a1, 0x1b06_10de, 0x85f1_1043, 0xa1);
    let mut name = [0xaau8; 132];
    name[..4].fill(0);
    assert_eq!(gpu_name_string(&gtx1080ti, &mut name), status::OK);
    assert_eq!(&name[..4], &[0, 0, 0, 0]);
    assert_eq!(&name[4..31], b"NVIDIA GeForce GTX 1080 Ti\0");
    assert!(name[31..].iter().all(|&b| b == 0));

    let mut short = [0xaau8; 64];
    assert_eq!(gpu_short_name_string(&gtx1080ti, &mut short), status::OK);
    assert_eq!(&short[..8], b"GP102-A\0");
    assert!(short[8..].iter().all(|&b| b == 0));
}

/// All 58 R580 indices as stock 580.178.04 returns them on a GTX 850M
/// (GM107, `10de:1391` / `1043:178d`; one GPC with five TPCs).
#[test]
fn gr_info_matches_stock_gtx_850m() {
    use crate::rmapi::gpu::gr_info_for_arch;

    #[rustfmt::skip]
    const STOCK: [u32; 0x3a] = [
        0x1, 0x0, 0x0, 0x200, 0x0, 0x10, 0x0, 0x1,
        0x5, 0x5, 0x0, 0x0, 0x500, 0x40, 0x20, 0xa0,
        0xa0, 0x20, 0x20, 0x0, 0x1, 0x2, 0x4, 0x5,
        0x1, 0x4, 0x1, 0x2, 0x2, 0x280, 0x3, 0x1,
        0x1, 0x0, 0x0, 0x0, 0x0, 0x2, 0x0, 0x0,
        0x0, 0x0, 0x8, 0x0, 0x1, 0x1, 0x1, 0x0,
        0x0, 0x0, 0x0, 0x0, 0xf, 0x1, 0x0, 0x0,
        0x0, 0x0,
    ];

    let fs = GrFloorsweeping {
        gpc_mask: 0x1,
        tpc_masks: [0x1f, 0, 0, 0, 0, 0, 0, 0],
    };
    let mut params = [0u8; 16];
    params[0..4].copy_from_slice(&(STOCK.len() as u32).to_le_bytes());
    params[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
    let mut nested = [0u8; 8 * 0x3a];
    for (i, entry) in nested.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        entry[..4].copy_from_slice(&(i as u32).to_le_bytes());
    }
    assert_eq!(
        gr_info_for_arch([0x110, 7, 0xa2], &fs, &params, &mut nested),
        status::OK
    );
    let got: [u32; 0x3a] = core::array::from_fn(|i| {
        u32::from_le_bytes(nested[8 * i + 4..8 * i + 8].try_into().unwrap())
    });
    assert_eq!(got, STOCK);
}

#[test]
fn gv11b_sm72_identity_and_ce_caps_match_xavier() {
    use crate::rmapi::gpu::{
        ce_all_caps_for_arch, gpu_name_string, gpu_short_name_string, gr_arch_sm_params,
        gr_global_sm_order_for_arch, gr_info_for_arch,
    };
    use crate::rmapi::providers::kernel_ce::{CeMapping, GRCE_COUNT, PCE_COUNT};

    let arch = [0x150, 0xb, 0xa2];
    assert_eq!(gr_arch_sm_params(arch), (2, 0x702));

    let fs = GrFloorsweeping {
        gpc_mask: 0x1,
        tpc_masks: [0xf, 0, 0, 0, 0, 0, 0, 0],
    };
    let mut params = [0u8; 16];
    params[0..4].copy_from_slice(&4u32.to_le_bytes());
    params[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
    let mut nested = [0u8; 32];
    for (i, idx) in [0x07u32, 0x08, 0x09, 0x0c].into_iter().enumerate() {
        nested[8 * i..8 * i + 4].copy_from_slice(&idx.to_le_bytes());
    }
    assert_eq!(
        gr_info_for_arch(arch, &fs, &params, &mut nested),
        status::OK
    );
    let got: [u32; 4] =
        [0, 1, 2, 3].map(|i| u32::from_le_bytes(nested[8 * i + 4..8 * i + 8].try_into().unwrap()));
    assert_eq!(got, [1, 8, 4, 0x702]);

    let mut sm_order = [0u8; 9240];
    assert_eq!(
        gr_global_sm_order_for_arch(arch, &fs, &mut sm_order),
        status::OK
    );
    assert_eq!(u16::from_le_bytes([sm_order[0x2400], sm_order[0x2401]]), 8);
    assert_eq!(u16::from_le_bytes([sm_order[0x2402], sm_order[0x2403]]), 4);

    let facts = GpuFacts::new(0x15b0_00a2, 0x15b0_10de, 0x15b0_10de, 0xa2);
    let mut name_params = [0u8; 132];
    assert_eq!(gpu_name_string(&facts, &mut name_params), status::OK);
    let nul = name_params[4..].iter().position(|&b| b == 0).unwrap();
    assert_eq!(
        &name_params[4..4 + nul],
        b"NVIDIA Jetson AGX Xavier (GV11B)"
    );

    let mut short = [0u8; 64];
    assert_eq!(gpu_short_name_string(&facts, &mut short), status::OK);
    let snul = short.iter().position(|&b| b == 0).unwrap();
    assert_eq!(&short[..snul], b"GV11B");

    let mut regs = [0xbadf_1000u32; PCE_COUNT + GRCE_COUNT];
    regs[0] = 2;
    regs[1] = 3;
    regs[9] = 0x4000_0002;
    regs[10] = 0x4000_0003;
    let ce = CeMapping::from_registers_for_arch(arch, &regs).unwrap();
    assert_eq!((!ce.stubbed()) & 0x1ff, 0x0f);
    let mut ce_caps = [0u8; 136];
    assert_eq!(
        ce_all_caps_for_arch(arch, 0xff, &ce, &mut ce_caps),
        status::OK
    );
    assert_eq!(ce_caps[0x80], 0x0f);

    let mut partial = [0xbadf_1000u32; PCE_COUNT + GRCE_COUNT];
    partial[0] = 2;
    partial[1] = 3;
    let partial_ce = CeMapping::from_registers_for_arch(arch, &partial).unwrap();
    let mut partial_caps = [0u8; 136];
    assert_eq!(
        ce_all_caps_for_arch(arch, 0, &partial_ce, &mut partial_caps),
        status::OK
    );
    assert_eq!(partial_caps[0x80], 0x0c);
    assert_eq!(&partial_caps[0..4], &[0, 0, 0, 0]);
    assert_eq!(
        u16::from_le_bytes([partial_caps[4], partial_caps[5]]),
        0x03e4
    );
    assert_eq!(
        u16::from_le_bytes([partial_caps[6], partial_caps[7]]),
        0x03e8
    );
}

#[test]
fn gv11b_facts_initialize_xavier_15w_power_limit_default() {
    let gv11b = GpuFacts::new(0x15b0_00a2, 0x15b0_10de, 0x15b0_10de, 0xa2);
    assert_eq!(gv11b.power_limit_mw, 15_000);

    let gv100 = GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0x1249_10de, 0xa1);
    assert_eq!(gv100.power_limit_mw, 300_000);
}

/// Tesla P100 PCIe 16 GB (10de:15f8) power envelope: stock 580.178.04 reports min 125 W,
/// default and max 250 W and takes `nvidia-smi -pl 150` [O]. The 12 GB board (10de:15f7, not
/// observed) and GV100 keep 150 / 300 / 300 W.
#[test]
fn gp100_pcie_16gb_power_limits_are_125_to_250_w() {
    let limits = |sub: &mut Gp100Subdevice| {
        let mut info = std::vec![0u8; 8620];
        assert_eq!(sub.control(CMD_PMGR_PWR_POLICY_GET_INFO, &mut info), 0);
        (word(&info, 0x3f0), word(&info, 0x3f4), word(&info, 0x3f8))
    };
    // Policy index 1, client 0xfe, as nvidia-smi sends them.
    let request = |mw: u32| {
        let mut req = std::vec![0u8; 12];
        req[0] = 1;
        req[1] = 0xfe;
        req[4..8].copy_from_slice(&mw.to_le_bytes());
        req
    };
    let current = |sub: &mut Gp100Subdevice| {
        let mut out = request(0);
        let cmd = CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET_CLIENT;
        assert_eq!(sub.control(cmd, &mut out), 0);
        word(&out, 4)
    };

    let mut p100 = Gp100Subdevice::new();
    assert_eq!(p100.facts().power_limit_mw, 250_000);
    assert_eq!(limits(&mut p100), (125_000, 250_000, 250_000));
    assert_eq!(current(&mut p100), 250_000);
    let set = CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_SET;
    assert_eq!(p100.control(set, &mut request(150_000)), 0);
    assert_eq!(current(&mut p100), 150_000);
    assert_eq!(
        p100.control(set, &mut request(300_000)),
        status::INVALID_ARGUMENT.0
    );
    assert_eq!(current(&mut p100), 150_000);

    for (boot0, pci) in [(0x1300_00a1, 0x15f7_10de), (0x1400_00a1, 0x1db5_10de)] {
        let mut other = Gp100Subdevice::with_chip(boot0, pci);
        assert_eq!(other.facts().power_limit_mw, 300_000);
        assert_eq!(limits(&mut other), (150_000, 300_000, 300_000));
        assert_eq!(other.control(set, &mut request(300_000)), 0);
    }
}

/// The control prologue's flag checks (`_nv056312rm` -> `_nv054096rm`) on the native path, for
/// a user caller without and with administrator rights on Maxwell, Pascal and Volta.
#[test]
fn control_privilege_prologue_through_the_node() {
    let limit = |mw: u32| {
        let mut req = std::vec![0u8; 12];
        req[0] = 1;
        req[1] = 0xfe;
        req[4..8].copy_from_slice(&mw.to_le_bytes());
        req
    };
    // GM107 (GTX 750 Ti), GP100 (Tesla P100), GV100 (Tesla V100).
    for (boot0, pci) in [
        (0x1170_00a2u32, 0x1380_10deu32),
        (0x1300_00a1, 0x15f8_10de),
        (0x1400_00a1, 0x1db5_10de),
    ] {
        let mut sub = Gp100Subdevice::with_chip(boot0, pci);
        let before = sub.facts().power_limit_mw;
        let target = before - 10_000;
        // PRIVILEGED (0x2080e61e, flags 0x44): refused to a user, the limit unchanged.
        sub.who.admin = false;
        assert_eq!(
            sub.control(
                CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_SET,
                &mut limit(target)
            ),
            status::INSUFFICIENT_PERMISSIONS.0,
            "boot0 {boot0:#x}"
        );
        assert_eq!(sub.facts().power_limit_mw, before, "boot0 {boot0:#x}");
        // Kernel-only (0x2080182c, flags 0x1000): refused to an administrator from user space.
        // INTERNAL (0x20804002, flags 0xc0): NOT_SUPPORTED. NON_PRIVILEGED (0x2080a61f, 0x48): runs.
        for admin in [false, true] {
            sub.who.admin = admin;
            assert_eq!(
                sub.control(CMD_BUS_SET_KBIF_PCIE_GEN, &mut std::vec![1u8; 1]),
                status::INSUFFICIENT_PERMISSIONS.0
            );
            assert_eq!(
                sub.control(0x2080_4002, &mut std::vec![0u8; 4]),
                status::NOT_SUPPORTED.0
            );
            assert_eq!(
                sub.control(
                    CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET,
                    &mut std::vec![0u8; 8]
                ),
                0
            );
        }
        // The same request from an administrator runs the handler.
        assert_eq!(
            sub.control(
                CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_SET,
                &mut limit(target)
            ),
            0,
            "boot0 {boot0:#x}"
        );
        assert_eq!(sub.facts().power_limit_mw, target, "boot0 {boot0:#x}");
    }
}

/// Only GSP-RM can apply a power limit on a GSP-RM GPU.
#[test]
fn gsp_rm_power_limit_set_is_not_accepted_locally() {
    let request = |mw: u32| {
        let mut req = std::vec![0u8; 12];
        req[0] = 1;
        req[1] = 0xfe;
        req[4..8].copy_from_slice(&mw.to_le_bytes());
        req
    };
    let set = CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_SET;
    // A100 PCIe 40 GB (GA100) and RTX 4070 Laptop (AD106).
    for (boot0, pci) in [(0x1700_00a1u32, 0x20f1_10deu32), (0x1960_00a1, 0x2860_10de)] {
        let mut sub = Gp100Subdevice::with_chip(boot0, pci);
        assert!(sub.facts().uses_gsp_rm());
        let before = sub.facts().power_limit_mw;
        for mw in [200_000u32, 300_000, 0xffff_ffff] {
            assert_eq!(
                sub.control(set, &mut request(mw)),
                status::NOT_SUPPORTED.0,
                "boot0 {boot0:#x}, {mw} mW"
            );
            assert_eq!(
                sub.facts().power_limit_mw,
                before,
                "boot0 {boot0:#x}, {mw} mW"
            );
        }
    }
    // Pre-GSP GV100 keeps the native set.
    let mut gv100 = Gp100Subdevice::with_chip(0x1400_00a1, 0x1db5_10de);
    assert_eq!(gv100.control(set, &mut request(200_000)), 0);
    assert_eq!(gv100.facts().power_limit_mw, 200_000);
}

/// `0x2080e0af` (`_nv058436rm`, `NV2080_CTRL_CMD_PERF_LIMITS_SET_STATUS_V2`, 80,904 B):
/// validates parser edge cases, admin privilege check, GV100 `-lgc`/`-rgc` state updates,
/// and `NOT_SUPPORTED` rejection on GSP-RM and non-GV100 Pre-GSP GPUs.
#[test]
fn gv100_perf_limits_set_status_v2_locked_clocks() {
    use crate::gpu::gv100_p0_boost::LockedGpcRange;
    use crate::rmapi::{ctrl_ext6, nvml_ctrl};

    let build_e0af = |entries: &[(u32, u32, u32, u32)]| {
        let mut buf = std::vec![0u8; nvml_ctrl::PERF_LIMITS_SET_STATUS_V2_SIZE];
        buf[0..4].copy_from_slice(&(entries.len() as u32).to_le_bytes());
        for (i, &(limit_id, input_type, w3, w4)) in entries.iter().enumerate() {
            let off = 8 + i * nvml_ctrl::PERF_LIMIT_ENTRY_STRIDE;
            buf[off..off + 4].copy_from_slice(&limit_id.to_le_bytes());
            buf[off + 4..off + 8].copy_from_slice(&input_type.to_le_bytes());
            buf[off + 0x0c..off + 0x10].copy_from_slice(&w3.to_le_bytes());
            buf[off + 0x10..off + 0x14].copy_from_slice(&w4.to_le_bytes());
        }
        buf
    };

    let min_id = nvml_ctrl::PERF_LIMIT_CLIENT_LOCKED_CLOCKS_MIN;
    let max_id = nvml_ctrl::PERF_LIMIT_CLIENT_LOCKED_CLOCKS_MAX;
    let ty_dis = nvml_ctrl::PERF_LIMIT_INPUT_TYPE_DISABLED;
    let ty_freq = nvml_ctrl::PERF_LIMIT_INPUT_TYPE_FREQ;
    let gpc = nvml_ctrl::CLK_DOMAIN_GPC2CLK;

    // 1) Direct parser unit tests.
    let mut locked = LockedGpcRange::UNLOCKED;
    let mut short = [0u8; 64];
    assert_eq!(
        nvml_ctrl::perf_limits_set_status_v2(&mut locked, &mut short),
        status::INVALID_PARAM_STRUCT
    );

    // numLimits = 0 -> OK no-op.
    let mut empty = build_e0af(&[]);
    assert_eq!(
        nvml_ctrl::perf_limits_set_status_v2(&mut locked, &mut empty),
        status::OK
    );
    assert_eq!(locked, LockedGpcRange::UNLOCKED);

    // numLimits = 256 (> 0xff) -> INVALID_ARGUMENT.
    let mut too_many = build_e0af(&[]);
    too_many[0..4].copy_from_slice(&256u32.to_le_bytes());
    assert_eq!(
        nvml_ctrl::perf_limits_set_status_v2(&mut locked, &mut too_many),
        status::INVALID_ARGUMENT
    );

    // `-lgc 1000,1425` (exact nvidia-smi payload) + unknown limitId skipped cleanly.
    let mut lgc = build_e0af(&[
        (min_id, ty_freq, 1_000_000, gpc),
        (0x1234, ty_freq, 999_000, 0x99),
        (max_id, ty_freq, 1_425_000, gpc),
    ]);
    assert_eq!(
        nvml_ctrl::perf_limits_set_status_v2(&mut locked, &mut lgc),
        status::OK
    );
    assert_eq!(
        locked,
        LockedGpcRange {
            min_khz: Some(1_000_000),
            max_khz: Some(1_425_000),
        }
    );

    // Atomic batch rejection: reversed/invalid min > max leaves previous state intact.
    let mut bad_order = build_e0af(&[
        (min_id, ty_freq, 1_500_000, gpc),
        (max_id, ty_freq, 1_200_000, gpc),
    ]);
    assert_eq!(
        nvml_ctrl::perf_limits_set_status_v2(&mut locked, &mut bad_order),
        status::INVALID_ARGUMENT
    );
    assert_eq!(locked.min_khz, Some(1_000_000));
    assert_eq!(locked.max_khz, Some(1_425_000));

    // Ceilings below the enforceable active P0 minimum (555 MHz) are rejected atomically.
    let mut bad_ceil = build_e0af(&[
        (min_id, ty_freq, 300_000, gpc),
        (max_id, ty_freq, 300_000, gpc),
    ]);
    assert_eq!(
        nvml_ctrl::perf_limits_set_status_v2(&mut locked, &mut bad_ceil),
        status::INVALID_ARGUMENT
    );
    assert_eq!(locked.min_khz, Some(1_000_000));
    assert_eq!(locked.max_khz, Some(1_425_000));

    // Non-GPC clock domain -> INVALID_ARGUMENT without partial mutation.
    let mut bad_dom = build_e0af(&[
        (min_id, ty_freq, 900_000, gpc),
        (max_id, ty_freq, 1_200_000, 0x20),
    ]);
    assert_eq!(
        nvml_ctrl::perf_limits_set_status_v2(&mut locked, &mut bad_dom),
        status::INVALID_ARGUMENT
    );
    assert_eq!(locked.min_khz, Some(1_000_000));

    // Invalid input.type (7) and PSTATE point > 4 -> INVALID_ARGUMENT; valid PSTATE/VPSTATE -> NOT_SUPPORTED.
    let mut bad_ty = build_e0af(&[(min_id, 7, 0, 0)]);
    assert_eq!(
        nvml_ctrl::perf_limits_set_status_v2(&mut locked, &mut bad_ty),
        status::INVALID_ARGUMENT
    );
    let mut bad_pstate = build_e0af(&[(min_id, nvml_ctrl::PERF_LIMIT_INPUT_TYPE_PSTATE, 0, 5)]);
    assert_eq!(
        nvml_ctrl::perf_limits_set_status_v2(&mut locked, &mut bad_pstate),
        status::INVALID_ARGUMENT
    );
    let mut unsup_pstate = build_e0af(&[(min_id, nvml_ctrl::PERF_LIMIT_INPUT_TYPE_PSTATE, 0, 0)]);
    assert_eq!(
        nvml_ctrl::perf_limits_set_status_v2(&mut locked, &mut unsup_pstate),
        status::NOT_SUPPORTED
    );
    let mut unsup_vp = build_e0af(&[(max_id, nvml_ctrl::PERF_LIMIT_INPUT_TYPE_VPSTATE, 0, 0)]);
    assert_eq!(
        nvml_ctrl::perf_limits_set_status_v2(&mut locked, &mut unsup_vp),
        status::NOT_SUPPORTED
    );

    // Reversed entry order (MAX before MIN) with `-lgc 0,9999` succeeds cleanly.
    let mut wide = build_e0af(&[(max_id, ty_freq, 9_999_000, gpc), (min_id, ty_freq, 0, gpc)]);
    assert_eq!(
        nvml_ctrl::perf_limits_set_status_v2(&mut locked, &mut wide),
        status::OK
    );
    assert_eq!(
        locked,
        LockedGpcRange {
            min_khz: Some(0),
            max_khz: Some(9_999_000),
        }
    );

    // `-rgc`: clears both min and max.
    let mut rgc = build_e0af(&[(min_id, ty_dis, 0, 0), (max_id, ty_dis, 0, 0)]);
    assert_eq!(
        nvml_ctrl::perf_limits_set_status_v2(&mut locked, &mut rgc),
        status::OK
    );
    assert_eq!(locked, LockedGpcRange::UNLOCKED);

    // 2) Full RM control dispatch through Node/Server.
    let cmd = CMD_PERF_LIMITS_SET_STATUS_V2;
    let mut gv100 = Gp100Subdevice::with_chip(0x1400_00a1, 0x1db5_10de);
    let mut req = build_e0af(&[
        (min_id, ty_freq, 1_425_000, gpc),
        (max_id, ty_freq, 1_425_000, gpc),
    ]);

    // Non-admin caller must be denied with INSUFFICIENT_PERMISSIONS (0x1b).
    gv100.who.admin = false;
    assert_eq!(
        gv100.control(cmd, &mut req),
        status::INSUFFICIENT_PERMISSIONS.0
    );
    assert_eq!(gv100.facts().locked_gpc_range, LockedGpcRange::UNLOCKED);

    // Admin caller succeeds and updates locked_gpc_range, then `-rgc` clears it.
    gv100.who.admin = true;
    assert_eq!(gv100.control(cmd, &mut req), 0);
    assert_eq!(
        gv100.facts().locked_gpc_range,
        LockedGpcRange {
            min_khz: Some(1_425_000),
            max_khz: Some(1_425_000),
        }
    );
    let mut reset = build_e0af(&[(min_id, ty_dis, 0, 0), (max_id, ty_dis, 0, 0)]);
    assert_eq!(gv100.control(cmd, &mut reset), 0);
    assert_eq!(gv100.facts().locked_gpc_range, LockedGpcRange::UNLOCKED);

    // Companion `0x2080206f` (`_nv058510rm`, 12 B) called by `nvidia-smi -rgc` after `0x2080e0af`:
    // client in 1..=4 + mode 0 -> OK, flags > 1 cleared to 0, client 0/5 -> INVALID_ARGUMENT.
    let mut p206f = std::vec![0u8; 12];
    p206f[0..4].copy_from_slice(&2u32.to_le_bytes());
    p206f[8..12].copy_from_slice(&9u32.to_le_bytes());
    assert_eq!(gv100.control(ctrl_ext6::CMD_PERF20_206F, &mut p206f), 0);
    assert_eq!(word(&p206f, 8), 0);
    p206f[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        gv100.control(ctrl_ext6::CMD_PERF20_206F, &mut p206f),
        status::NOT_SUPPORTED.0
    );
    p206f[0..4].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        gv100.control(ctrl_ext6::CMD_PERF20_206F, &mut p206f),
        status::INVALID_ARGUMENT.0
    );
    p206f[0..4].copy_from_slice(&5u32.to_le_bytes());
    assert_eq!(
        gv100.control(ctrl_ext6::CMD_PERF20_206F, &mut p206f),
        status::INVALID_ARGUMENT.0
    );

    // GSP-RM GPUs (GA100, AD106) and non-GV100 Pre-GSP GPUs (GP100, GV11B) refuse locally.
    for (boot0, pci) in [
        (0x1700_00a1u32, 0x20f1_10deu32),
        (0x1960_00a1, 0x2860_10de),
        (0x1300_00a1, 0x15f8_10de),
        (0x15b0_00a2, 0x15b0_10de),
    ] {
        let mut other = Gp100Subdevice::with_chip(boot0, pci);
        assert_eq!(
            other.control(cmd, &mut req),
            status::NOT_SUPPORTED.0,
            "boot0 {boot0:#x} must reject local 0x2080e0af"
        );
        assert_eq!(other.facts().locked_gpc_range, LockedGpcRange::UNLOCKED);
    }
}

#[test]
fn gv100_pcie_fallback_and_vbios_pwr_limits_override() {
    for pci in [0x1db4_10de, 0x1db6_10de] {
        let pcie = GpuFacts::new(0x1400_00a1, pci, 0x1249_10de, 0xa1);
        assert_eq!(pcie.power_limit_mw, 250_000);
        assert_eq!(pcie.pwr_limits().min_mw, 100_000);
        assert_eq!(pcie.pwr_limits().default_mw, 250_000);
        assert_eq!(pcie.pwr_limits().max_mw, 250_000);
    }

    let mut sxm2 = GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0x1249_10de, 0xa1);
    assert_eq!(sxm2.power_limit_mw, 300_000);
    sxm2.set_vbios_pwr_limits(
        crate::rmapi::nvml_ctrl::PwrLimits {
            min_mw: 100_000,
            default_mw: 250_000,
            max_mw: 250_000,
        },
        false,
    );
    assert_eq!(sxm2.power_limit_mw, 250_000);
    assert_eq!(sxm2.pwr_limits().max_mw, 250_000);

    // An explicit operator limit equal to the previous default is preserved when valid.
    sxm2.set_vbios_pwr_limits(
        crate::rmapi::nvml_ctrl::PwrLimits {
            min_mw: 100_000,
            default_mw: 225_000,
            max_mw: 260_000,
        },
        true,
    );
    assert_eq!(sxm2.power_limit_mw, 250_000);

    // Malformed bounds (min > max) are ignored without panicking.
    sxm2.set_vbios_pwr_limits(
        crate::rmapi::nvml_ctrl::PwrLimits {
            min_mw: 300_000,
            default_mw: 250_000,
            max_mw: 200_000,
        },
        false,
    );
    assert_eq!(sxm2.power_limit_mw, 250_000);
    assert_eq!(sxm2.pwr_limits().max_mw, 260_000);

    // Clearing VBIOS limits falls back to the board envelope while preserving an explicit cap.
    sxm2.clear_vbios_pwr_limits(true);
    assert_eq!(sxm2.power_limit_mw, 250_000);
    assert_eq!(sxm2.pwr_limits().max_mw, 300_000);
}

/// Runs `cmd` on a fresh subdevice of a GPU with the given `PMC_BOOT_0` and PCI device id,
/// with a caller-filled parameter block, and returns `(status, reply)`.
fn subdevice_control_on(boot0: u32, device_id: u16, cmd: u32, params: Vec<u8>) -> (u32, Vec<u8>) {
    subdevice_control_on_gpu(boot0, device_id, false, cmd, params)
}

/// As `subdevice_control_on`, with the GPU's virtual flag (`GpuProps::is_virtual`, GPU+0xe00).
fn subdevice_control_on_gpu(
    boot0: u32,
    device_id: u16,
    is_virtual: bool,
    cmd: u32,
    mut params: Vec<u8>,
) -> (u32, Vec<u8>) {
    let mut node = Box::new(Node::new());
    let mut g = v100(0);
    g.card.pci_info.device_id = device_id;
    g.facts = Some(GpuFacts::new(
        boot0,
        (u32::from(device_id) << 16) | 0x10de,
        0,
        boot0 as u8,
    ));
    if let Some(f) = g.facts.as_mut() {
        f.props.is_virtual = is_virtual;
    }
    node.gpus.add(g).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, true, 1);
    let client = root(&mut node, &who);
    let block = device_block(client);
    let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
    assert_eq!(st, 0);
    let (st, subdev) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);
    let mut req = [0u8; 32];
    req[0..4].copy_from_slice(&client.to_le_bytes());
    req[4..8].copy_from_slice(&subdev.to_le_bytes());
    req[8..12].copy_from_slice(&cmd.to_le_bytes());
    req[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
    req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
    let call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    let (rc, top) = escape_call(&mut node, &call, &req, &mut params);
    assert_eq!(rc, 0);
    (word(&top, 28), params)
}

/// `0x20803001` / `0x20803002` on pre-GSP chips without a KernelNvlink child (#371).
///
/// 580.178.04 `_nv047202rm` (caps, reached through `_nv057428rm` -> Subdevice+0x1d0 =
/// `_nv057429rm` on PF_MONOLITHIC) and `_nv057433rm` (status) read KernelNvlink at
/// GPU+0x2320; when it is NULL caps clears +0x08..+0x30 and status clears +0x00..+0x04 and
/// +0x08..+0x18, both return NV_OK, and every other byte of the copied-in block is left as
/// the caller wrote it [A]. The child exists only where the chip's presence list
/// (GPU+0x2e0, chosen by `_nv005978rm`) has class 0xce6818: GP100 (`_nv030448rm`) and
/// GV100 (`_nv030452rm`) [A][E]. Stock GP102 status reply: status 0, all zero [O] (#371,
/// recorded on 580.196.07).
#[test]
fn nvlink_caps_and_status_without_kernel_nvlink_on_pre_gsp_chips() {
    const SENTINEL: u8 = 0xa5;
    // (boot0, PCI device id): GM107, GM108, GM200, GM204, GM206, GP102, GP104, GP106,
    // GP107, GP108.
    let absent: [(u32, u16); 10] = [
        (0x1170_00a2, 0x1380),
        (0x1180_00a2, 0x1340),
        (0x1200_00a1, 0x17c8),
        (0x1240_00a1, 0x13c2),
        (0x1260_00a1, 0x1401),
        (0x1320_00a1, 0x1b06),
        (0x1340_00a1, 0x1b80),
        (0x1360_00a1, 0x1c03),
        (0x1370_00a1, 0x1c82),
        (0x1380_00a1, 0x1d01),
    ];
    for (boot0, device_id) in absent {
        let (st, caps) =
            subdevice_control_on(boot0, device_id, CMD_NVLINK_CAPS, std::vec![SENTINEL; 48]);
        assert_eq!(st, 0, "caps status, boot0 {boot0:#x}");
        for (i, &b) in caps.iter().enumerate() {
            let want = if (0x08..0x30).contains(&i) {
                0
            } else {
                SENTINEL
            };
            assert_eq!(b, want, "caps byte {i:#x}, boot0 {boot0:#x}");
        }
        let (st, status) = subdevice_control_on(
            boot0,
            device_id,
            CMD_NVLINK_STATUS,
            std::vec![SENTINEL; 13344],
        );
        assert_eq!(st, 0, "status status, boot0 {boot0:#x}");
        for (i, &b) in status.iter().enumerate() {
            let cleared = i < 0x04 || (0x08..0x18).contains(&i);
            let want = if cleared { 0 } else { SENTINEL };
            assert_eq!(b, want, "status byte {i:#x}, boot0 {boot0:#x}");
        }
        // The #371 request: libcuda passes a zeroed block; stock answers all zero.
        let (st, status) =
            subdevice_control_on(boot0, device_id, CMD_NVLINK_STATUS, std::vec![0; 13344]);
        assert_eq!(st, 0);
        assert!(status.iter().all(|&b| b == 0), "boot0 {boot0:#x}");
    }

    // GV100 keeps its KernelNvlink child: the existing reply (6-link mask 0x3f) is unchanged.
    let (st, caps) = subdevice_control_on(0x1400_00a1, 0x1db5, CMD_NVLINK_CAPS, std::vec![0; 48]);
    assert_eq!(st, 0);
    assert_eq!(word(&caps, 0x00), 0x111f);
    assert_eq!(word(&caps, 0x0c), 0x3f);
    let (st, status) =
        subdevice_control_on(0x1400_00a1, 0x1db5, CMD_NVLINK_STATUS, std::vec![0; 13344]);
    assert_eq!(st, 0);
    assert_eq!(word(&status, 0x00), 0x3f);
}

/// The no-KernelNvlink replies are derived only for a physical GPU (GPU+0xe00 clear; a VF
/// installs `_nv057430rm` for caps and `_nv057433rm` takes its virtual branch) and only for the
/// 580 status layout (13,344 B). A virtual GPU and an R620-sized (27,704 B) status request keep
/// the prior GV100-shaped replies.
#[test]
fn nvlink_no_kernel_nvlink_reply_is_limited_to_physical_gpu_and_580_layout() {
    // GP102 (#371 board), GM204, GP108.
    for (boot0, device_id) in [
        (0x1320_00a1u32, 0x1b06u16),
        (0x1240_00a1, 0x13c2),
        (0x1380_00a1, 0x1d01),
    ] {
        let (st, caps) =
            subdevice_control_on_gpu(boot0, device_id, true, CMD_NVLINK_CAPS, std::vec![0; 48]);
        assert_eq!(st, 0);
        assert_eq!(word(&caps, 0x00), 0x111f, "virtual caps, boot0 {boot0:#x}");
        assert_eq!(word(&caps, 0x0c), 0x3f, "virtual caps, boot0 {boot0:#x}");
        let (st, status) = subdevice_control_on_gpu(
            boot0,
            device_id,
            true,
            CMD_NVLINK_STATUS,
            std::vec![0; 13344],
        );
        assert_eq!(st, 0);
        assert_eq!(
            word(&status, 0x00),
            0x3f,
            "virtual status, boot0 {boot0:#x}"
        );
        let (st, status) =
            subdevice_control_on(boot0, device_id, CMD_NVLINK_STATUS, std::vec![0; 27_704]);
        assert_eq!(st, 0);
        assert_eq!(word(&status, 0x00), 0x3f, "R620 status, boot0 {boot0:#x}");
        let (st, status_595) =
            subdevice_control_on(boot0, device_id, CMD_NVLINK_STATUS, std::vec![0; 13_864]);
        assert_eq!(st, 0);
        assert_eq!(
            word(&status_595, 0x00),
            0x3f,
            "R595 status, boot0 {boot0:#x}"
        );
        assert_eq!(
            status_595[0x20 + 208 + 4],
            0,
            "R595 link 0 nvlpwIdx gap zeroed"
        );
        assert_eq!(
            status_595[0x20 + 216 + 4],
            1,
            "R595 link 1 phyType at +248+4"
        );
    }
}

/// `0x20803002` on a Tesla P100 PCIe 16 GB (10de:15f8): stock 580.178.04 answers with no
/// enabled link; the only non-zero word of the 13,344-byte reply is `enabledLinks.lenMasks`
/// (+0x08) = 1 [O]. The 12 GB PCIe board (10de:15f7, not observed), the P100 SXM2
/// (10de:15f9) and GV100 keep the six-link reply.
#[test]
fn gp100_pcie_nvlink_status_has_no_enabled_link() {
    let status_of = |sub: &mut Gp100Subdevice| {
        let mut params = std::vec![0u8; 13_344];
        assert_eq!(sub.control(0x2080_3002, &mut params), status::OK.0);
        params
    };
    let p100 = status_of(&mut Gp100Subdevice::new());
    let nonzero: Vec<usize> = (0..p100.len() / 4)
        .filter(|&w| word(&p100, 4 * w) != 0)
        .collect();
    assert_eq!(nonzero, std::vec![2]);
    assert_eq!(word(&p100, 8), 1);
    for pci in [0x15f7_10de, 0x15f9_10de] {
        let other = status_of(&mut Gp100Subdevice::with_chip(0x1300_00a1, pci));
        assert_eq!(word(&other, 0), 0x3f, "{pci:#x}");
    }
    let v100 = status_of(&mut Gp100Subdevice::with_chip(0x1400_00a1, 0x1db5_10de));
    assert_eq!(word(&v100, 0), 0x3f);
}

#[test]
fn gv11b_clock_defaults_follow_bpmp_dvfs_policy() {
    use crate::gpu::gv11b_dvfs::{max_gpcclk_for_power_mw, GV11B_GPCCLK_OPP_KHZ};
    use crate::rmapi::nvml_ctrl::GV11B_PWR_LIMITS;

    let gv11b_boot0 = 0x15b0_00a2;
    let (base, boost, mclk) = GpuFacts::arch_clock_defaults(gv11b_boot0);

    // Base and boost are the OPP ceilings of the default and maximum power envelopes.
    assert_eq!(base, max_gpcclk_for_power_mw(GV11B_PWR_LIMITS.default_mw));
    assert_eq!(boost, max_gpcclk_for_power_mw(GV11B_PWR_LIMITS.max_mw));
    assert_eq!((base, boost), (675_750, 905_250));
    assert!(GV11B_GPCCLK_OPP_KHZ.contains(&base));
    assert!(GV11B_GPCCLK_OPP_KHZ.contains(&boost));
    assert!(base < boost);
    // EMC belongs to BPMP: no borrowed HBM2 default.
    assert_eq!(mclk, 0);

    let facts = GpuFacts::new(gv11b_boot0, 0x15b0_10de, 0, 0xa2);
    assert!(facts.is_gv11b());
    assert_eq!(facts.live_gpc_khz, base);
    assert_eq!(facts.live_mclk_khz, 0);
    assert_eq!(facts.power_limit_mw, GV11B_PWR_LIMITS.default_mw);
}

#[test]
fn gv11b_virtual_pstate_reports_dvfs_clocks_without_borrowed_mclk() {
    let read = |vpstate: u32| {
        let mut params = std::vec![0u8; 532];
        params[0..4].copy_from_slice(&vpstate.to_le_bytes());
        params[16..20].copy_from_slice(&2u32.to_le_bytes());
        params[20..24].copy_from_slice(&0x0000_0001u32.to_le_bytes()); // GPCCLK
        params[36..40].copy_from_slice(&0x0000_0010u32.to_le_bytes()); // MCLK
        let (st, reply) = subdevice_control_on(
            0x15b0_00a2,
            0x15b0,
            CMD_PERF_GET_VIRTUAL_PSTATE_INFO,
            params,
        );
        assert_eq!(st, status::OK.0);
        let word = |o: usize| u32::from_le_bytes(reply[o..o + 4].try_into().unwrap());
        (word(28), word(44))
    };
    let (base, boost, _) = GpuFacts::arch_clock_defaults(0x15b0_00a2);
    assert_eq!(read(0x0001_0000), (boost, 0)); // CUDA_MAX
    assert_eq!(read(0x0000_0800), (base, 0)); // FULL_DEFLECTION
    assert_eq!(read(0x0000_0400), (boost, 0)); // INFLECTION0
}

#[test]
fn fb_geometry_decodes_gv100_v100_and_cmp100_210() {
    // Full Tesla V100 (GV100, 8 FBPs, 16 HBM2 FBPAs, 16 LTCs, 4 slices/LTC, 96 KiB/slice).
    let v100_words: [u32; 11] = [
        8,              // 0x22438 NUM_FBPS
        16,             // 0x2243c NUM_FBPAS
        0,              // 0x21d38 OPT_FBP
        0,              // 0x21c14 OPT_FBIO
        0,              // 0x21c00 OPT_HALF_FBPA
        16,             // 0x12006c ENUMERATE_RESULTS_L2
        4 << 28,        // 0x17e480 CBC_PARAM
        (4 << 16) | 96, // 0x14058c LTC0 TSTG_INFO_1
        (4 << 16) | 96, // 0x17e58c LTCS TSTG_INFO_1
        7,              // 0x9a0590 FBIO_BROADCAST (DDR_MODE = 7 HBM2)
        0xbadf_0000,    // 0x10f590 (Maxwell only)
    ];
    let v100 = FbGeometry::from_registers(0x1400_00a1, &v100_words).unwrap();
    assert_eq!(v100, FbGeometry::gv100_default());

    // CMP 100-210 (GV100, 2 FBPs / 4 FBPAs floorswept; LTC0 unicast PRI error -> broadcast fallback).
    let cmp_words: [u32; 11] = [
        8,
        16,
        0x3, // 2 FBPs floorswept -> mask 0xfc, count 6
        0xf, // 4 FBPAs floorswept -> 12 active FBPAs -> 3072-bit HBM2
        0,
        12, // 12 active LTCs
        4 << 28,
        0xbadf_3000,    // LTC0 floorswept
        (4 << 16) | 96, // broadcast fallback
        7,
        0xbadf_0000,
    ];
    let cmp = FbGeometry::from_registers(0x1400_00a1, &cmp_words).unwrap();
    assert_eq!(cmp.bus_width, 3072);
    assert_eq!(cmp.ram_type, 0x0f);
    assert_eq!(cmp.fbp_count, 6);
    assert_eq!(cmp.fbp_mask, 0xfc);
    assert_eq!(cmp.ltc_count, 12);
    assert_eq!(cmp.lts_count, 48);
    assert_eq!(cmp.l2_cache_bytes, 48 * 96 * 1024);
}

#[test]
fn fb_geometry_decodes_pascal_p40_and_1080ti_half_fbpa() {
    // Tesla P40 (GP102, 0x132, 6 FBPs, 6 GDDR5 FBPAs = 12 subpartitions = 384-bit, 12 LTCs, 3 MiB L2).
    let p40_words: [u32; 11] = [
        6,
        6,
        0,
        0,
        0,
        12,
        4 << 28,
        (4 << 16) | 64,
        (4 << 16) | 64,
        4, // DDR_MODE = 4 (GDDR5 -> NV2080 RAM_TYPE 0x08)
        0xbadf_0000,
    ];
    let p40 = FbGeometry::from_registers(0x1320_00a1, &p40_words).unwrap();
    assert_eq!(p40.bus_width, 384);
    assert_eq!(p40.ram_type, 0x08);
    assert_eq!(p40.fbp_count, 6);
    assert_eq!(p40.fbp_mask, 0x3f);
    assert_eq!(p40.ltc_count, 12);
    assert_eq!(p40.lts_count, 48);
    assert_eq!(p40.l2_cache_bytes, 3_145_728);

    // GTX 1080 Ti (GP102, 0x132, 1 half-FBPA fused -> 11 subpartitions = 352-bit GDDR5X, 11 LTCs, 2.75 MiB L2).
    let ti_words: [u32; 11] = [
        6,
        6,
        0,
        0,
        1 << 5, // FBPA 5 in half-FBPA mode
        11,
        4 << 28,
        (4 << 16) | 64,
        (4 << 16) | 64,
        8, // DDR_MODE = 8 (GDDR5X -> NV2080 RAM_TYPE 0x10)
        0xbadf_0000,
    ];
    let ti = FbGeometry::from_registers(0x1320_00a1, &ti_words).unwrap();
    assert_eq!(ti.bus_width, 352);
    assert_eq!(ti.ram_type, 0x10);
    assert_eq!(ti.fbp_count, 6);
    assert_eq!(ti.fbp_mask, 0x3f);
    assert_eq!(ti.ltc_count, 11);
    assert_eq!(ti.lts_count, 44);
    assert_eq!(ti.l2_cache_bytes, 2_883_584);
}

#[test]
fn fb_geometry_decodes_gp100_tesla_p100_as_hbm2() {
    // Tesla P100 PCIe 16 GB (GP100, 0x130 impl 0): the words two cards read (2026-12-06,
    // read-only, under 580.178.04). [0], [1], [5..7] and [9] are also the values 580.178.04
    // reads itself at start; it never reads [4] and [8] on GP100. [2..4]: nothing fused off.
    // [10] (0x10f590, the Maxwell FBIO broadcast) was not read on the cards.
    let p100_words: [u32; 11] = [
        8,           // 0x22438: 8 FBPs
        0x10,        // 0x2243c: 16 FBPAs
        0,           // 0x21d38
        0,           // 0x21c14
        0,           // 0x21c00
        0x10,        // 0x12006c: 16 LTCs
        0x221b_0118, // 0x17e480
        0x0002_0080, // 0x14058c: 2 slices/LTC, 128 KiB/slice
        0x0002_0080, // 0x17e58c
        0xd0b,       // 0x9a0590: DDR_MODE 0xb (HBM1 in the table), HBM2 on every GP100
        0xbadf_0000, // 0x10f590
    ];
    let p100 = FbGeometry::from_registers(0x1300_00a1, &p100_words).unwrap();
    // FB_GET_INFO_V2 as 580.178.04 answers it on both cards.
    assert_eq!(p100.bus_width, 0x1000);
    assert_eq!(p100.ram_type, 0x0f);
    assert_eq!(p100.fbp_count, 8);
    assert_eq!(p100.fbp_mask, 0xff);
    assert_eq!(p100.l2_cache_bytes, 0x40_0000);
    assert_eq!(p100.ltc_count, 0x10);
    assert_eq!(p100.lts_count, 0x20);
    // The HBM2 case is GP100's alone: another Pascal chip with DDR_MODE 0xb stays HBM1.
    let gp102 = FbGeometry::from_registers(0x1320_00a1, &p100_words).unwrap();
    assert_eq!(gp102.ram_type, 0x0e);
    // A zero FBIO broadcast (before cold POST) or an unknown DDR_MODE is still rejected on
    // GP100: the HBM2 answer never stands in for a register that was not valid.
    for fbio in [0u32, 0xd02] {
        let mut words = p100_words;
        words[9] = fbio;
        assert_eq!(FbGeometry::from_registers(0x1300_00a1, &words), None);
    }
}

#[test]
fn fb_geometry_decodes_maxwell_gm107_m10_and_gm204() {
    // Tesla M10 (GM107, 0x117, 2 FBPs, 2 GDDR5 FBPAs = 128-bit, 2 LTCs * 4 slices * 256 KiB = 2 MiB L2).
    let m10_words: [u32; 11] = [
        2,
        2,
        0,
        0,
        0,
        2,
        4 << 28,
        0xbadf_0000,
        0xbadf_0000,
        0xbadf_0000, // 0x9a0590 (Pascal/Volta only)
        4,           // 0x10f590 DDR_MODE = 4 (GDDR5)
    ];
    let m10 = FbGeometry::from_registers(0x1170_00a2, &m10_words).unwrap();
    assert_eq!(m10.bus_width, 128);
    assert_eq!(m10.ram_type, 0x08);
    assert_eq!(m10.fbp_count, 2);
    assert_eq!(m10.fbp_mask, 0x03);
    assert_eq!(m10.ltc_count, 2);
    assert_eq!(m10.lts_count, 8);
    assert_eq!(m10.l2_cache_bytes, 2_097_152);

    // GTX 980 (GM204, 0x124, 4 FBPs, 4 GDDR5 FBPAs = 256-bit, 4 LTCs * 4 slices * 128 KiB = 2 MiB L2).
    let gm204_words: [u32; 11] = [
        4,
        4,
        0,
        0,
        0,
        4,
        4 << 28,
        0xbadf_0000,
        0xbadf_0000,
        0xbadf_0000,
        4,
    ];
    let gm204 = FbGeometry::from_registers(0x1240_00a1, &gm204_words).unwrap();
    assert_eq!(gm204.bus_width, 256);
    assert_eq!(gm204.ram_type, 0x08);
    assert_eq!(gm204.fbp_count, 4);
    assert_eq!(gm204.fbp_mask, 0x0f);
    assert_eq!(gm204.ltc_count, 4);
    assert_eq!(gm204.lts_count, 16);
    assert_eq!(gm204.l2_cache_bytes, 2_097_152);
}

#[test]
fn fb_geometry_matches_stock_gtx_850m_ddr3() {
    // Words read under stock 580.178.04 on a GTX 850M (10de:1391, boot0 0x117110a2); the
    // expected values are that driver's NV2080_CTRL_CMD_FB_GET_INFO_V2 answers.
    let words: [u32; 11] = [
        2,
        2,
        0,
        0,
        0,
        2,
        0x411b_0038,
        0xbadf_5040,
        0xbadf_5040,
        0xbadf_1100,
        0x0000_0501,
    ];
    let geo = FbGeometry::from_registers(0x1171_10a2, &words).unwrap();
    assert_eq!(geo.bus_width, 128);
    assert_eq!(geo.ram_type, 0x07); // SDDR3
    assert_eq!(geo.fbp_count, 2);
    assert_eq!(geo.fbp_mask, 0x03);
    assert_eq!(geo.l2_cache_bytes, 2_097_152);
    assert_eq!(geo.ltc_count, 2);
    assert_eq!(geo.lts_count, 8);
}

#[test]
fn fb_geometry_rejects_unposted_bad_pri_reads() {
    let bad = [0xbadf_3000; 11];
    assert!(FbGeometry::from_registers(0x1320_00a1, &bad).is_none());
    let zero = [0u32; 11];
    assert!(FbGeometry::from_registers(0x1320_00a1, &zero).is_none());
    // GSP-RM arch (e.g. GA102 0x172) is excluded.
    let valid_p40: [u32; 11] = [6, 6, 0, 0, 0, 12, 4 << 28, (4 << 16) | 64, 0, 4, 0];
    assert!(FbGeometry::from_registers(0x1720_00a1, &valid_p40).is_none());
    // PRI error on NV_FUSE_STATUS_OPT_HALF_FBPA (0x21c00) must return None rather than overstating bus width.
    let mut bad_half_fbpa = valid_p40;
    bad_half_fbpa[4] = 0xbadf_3000;
    assert!(FbGeometry::from_registers(0x1320_00a1, &bad_half_fbpa).is_none());
}

#[test]
fn fb_info_v2_uses_attached_fb_geometry_and_vpstate_mclk_ignores_idle_p8_drop() {
    let mut node = Box::new(Node::new());
    let mut g = v100(0);
    g.card.pci_info.device_id = 0x1b06;
    let mut facts = GpuFacts::new(0x1320_00a1, 0x1b06_10de, 0, 0xa1);
    facts.bars = Some(PciBars {
        bar0: 0,
        bar0_size: 16 << 20,
        bar1: 0,
        bar1_size: 256 << 20,
        bar2: 0,
        bar2_size: 32 << 20,
    });
    facts.vram_total_bytes = 11u64 << 30;
    facts.live_mclk_khz = 405_000; // idle P8 MCLK on GP102 GDDR5X (#631)
    g.facts = Some(facts);
    let gpu_id = g.card.gpu_id;
    node.gpus.add(g).unwrap();
    node.gpu_open(0).unwrap();

    // Feed GTX 1080 Ti (GP102, 1 half-FBPA) geometry through ATTACH_REGISTERS[30..41].
    let mut attach = [0xbadf_3000u32; super::node::ATTACH_REGISTERS.len()];
    let ti_fb: [u32; 11] = [6, 6, 0, 0, 1 << 5, 11, 4 << 28, (4 << 16) | 64, 0, 8, 0];
    attach[30..41].copy_from_slice(&ti_fb);
    node.gpu_attach_registers(0, &attach).unwrap();
    assert_eq!(
        node.gpus
            .facts_mut(gpu_id)
            .unwrap()
            .props
            .l2_cache
            .total_l2_bytes,
        2_883_584
    );

    let who = caller(0, true, 1);
    let client = root(&mut node, &who);
    let block = device_block(client);
    let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
    assert_eq!(st, 0);
    let (st, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    let run_ctrl = |node: &mut Node, cmd: u32, params: &mut Vec<u8>| -> u32 {
        let mut req = [0u8; 32];
        req[0..4].copy_from_slice(&client.to_le_bytes());
        req[4..8].copy_from_slice(&subdevice.to_le_bytes());
        req[8..12].copy_from_slice(&cmd.to_le_bytes());
        req[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
        req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let (rc, top) = escape_call(node, &call, &req, params);
        assert_eq!(rc, 0);
        word(&top, 28)
    };

    // Query NV2080_CTRL_CMD_FB_GET_INFO_V2 (0x2080_1303) for all 7 geometry indices.
    let mut fb = std::vec![0u8; 4 + 8 * 128];
    fb[0..4].copy_from_slice(&7u32.to_le_bytes());
    let indices: [u32; 7] = [0xb, 0xd, 0x19, 0x1a, 0x1b, 0x22, 0x23];
    for (i, &idx) in indices.iter().enumerate() {
        fb[4 + 8 * i..8 + 8 * i].copy_from_slice(&idx.to_le_bytes());
    }
    assert_eq!(run_ctrl(&mut node, CMD_FB_INFO_V2, &mut fb), status::OK.0);
    let got: [u32; 7] =
        core::array::from_fn(|i| u32::from_le_bytes(fb[8 + 8 * i..12 + 8 * i].try_into().unwrap()));
    assert_eq!(got, [352, 0x10, 6, 0x3f, 2_883_584, 11, 44]);

    // Virtual P-state CUDA_MAX must not drop below arch baseline (1251 MHz) when live_mclk_khz is P8 (405 MHz).
    let mut vp = std::vec![0u8; 532];
    vp[0..4].copy_from_slice(&0x0001_0000u32.to_le_bytes());
    vp[16..20].copy_from_slice(&1u32.to_le_bytes());
    vp[20..24].copy_from_slice(&0x0000_0010u32.to_le_bytes()); // MCLK
    let mut vp_out = vp.clone();
    assert_eq!(
        run_ctrl(&mut node, CMD_PERF_GET_VIRTUAL_PSTATE_INFO, &mut vp_out),
        status::OK.0
    );
    assert_eq!(
        u32::from_le_bytes(vp_out[28..32].try_into().unwrap()),
        1_251_000
    );

    // When live_mclk_khz is boosted above arch default (e.g. P0 5505 MHz), CUDA_MAX reflects it.
    node.gpus.facts_mut(gpu_id).unwrap().live_mclk_khz = 5_505_000;
    let mut vp_out2 = vp;
    assert_eq!(
        run_ctrl(&mut node, CMD_PERF_GET_VIRTUAL_PSTATE_INFO, &mut vp_out2),
        status::OK.0
    );
    assert_eq!(
        u32::from_le_bytes(vp_out2[28..32].try_into().unwrap()),
        5_505_000
    );

    // Per-board VBIOS P0/Boost/CUDA_MAX clocks:
    // - 0x10000 (CUDA_MAX) returns cuda_max_gpc_khz
    // - 0x400 (BOOST) returns boost_gpc_khz
    // - 0x800 (BASE) returns base_gpc_khz
    // - Before a live MCLK sample arrives (`live_mclk_observed == false`), a higher GP10x seed
    //   cannot override a lower VBIOS P0 MCLK rating; once `live_mclk_observed == true`, a higher
    //   live overclock is reflected.
    {
        let f = node.gpus.facts_mut(gpu_id).unwrap();
        f.live_mclk_khz = 1_251_000;
        f.live_mclk_observed = false;
        f.vbios_clocks = Some(super::nvml_ctrl::VbiosP0Clocks {
            base_gpc_khz: 1_290_000,
            boost_gpc_khz: 1_480_000,
            cuda_max_gpc_khz: 1_607_000,
            p0_mclk_khz: 877_000,
        });
    }
    let query_vp = |node: &mut Node, vp_id: u32| -> (u32, u32) {
        let mut buf = std::vec![0u8; 532];
        buf[0..4].copy_from_slice(&vp_id.to_le_bytes());
        buf[16..20].copy_from_slice(&2u32.to_le_bytes());
        buf[20..24].copy_from_slice(&0x0000_0001u32.to_le_bytes()); // GPCCLK
        buf[36..40].copy_from_slice(&0x0000_0010u32.to_le_bytes()); // MCLK
        assert_eq!(
            run_ctrl(node, CMD_PERF_GET_VIRTUAL_PSTATE_INFO, &mut buf),
            status::OK.0
        );
        (
            u32::from_le_bytes(buf[28..32].try_into().unwrap()),
            u32::from_le_bytes(buf[44..48].try_into().unwrap()),
        )
    };
    assert_eq!(query_vp(&mut node, 0x0001_0000), (1_607_000, 877_000));
    assert_eq!(query_vp(&mut node, 0x0000_0400), (1_480_000, 877_000));
    assert_eq!(query_vp(&mut node, 0x0000_0800), (1_290_000, 877_000));

    {
        let f = node.gpus.facts_mut(gpu_id).unwrap();
        f.live_mclk_khz = 1_107_000;
        f.live_mclk_observed = true;
    }
    assert_eq!(query_vp(&mut node, 0x0001_0000), (1_607_000, 1_107_000));
}

/// A UVM GPU VA space is refused for a `0x90f1` space of another GPU (stock
/// `nvGpuOpsDupAddressSpace` `NV_ERR_OTHER_DEVICE_FOUND`), so a page tree built for GPU A never
/// becomes the PDB of GPU B's space.
#[test]
fn uvm_space_on_gpu_refuses_a_space_of_another_gpu() {
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, false, 1);
    let client = root(&mut node, &who);
    let (result, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &device_block(client));
    assert_eq!(result, 0);
    let mut vas_p = [0u8; 0x38];
    vas_p[0x04..0x08].copy_from_slice(&crate::rmapi::vaspace::FLAG_EXTERNALLY_OWNED.to_le_bytes());
    let (result, space) = alloc(&mut node, &who, device, 0x90f1, &vas_p);
    assert_eq!(result, 0);
    let gpu = node.gpus.gpu_id_of_minor(0).unwrap();
    assert_ne!(gpu, 0);
    // The space's own GPU: accepted.
    assert_eq!(
        node.classes.uvm_space_on_gpu(client, space, gpu),
        status::OK
    );
    // Another GPU: refused with OTHER_DEVICE_FOUND (0x5a).
    assert_eq!(
        node.classes.uvm_space_on_gpu(client, space, gpu + 1),
        crate::uvm::status::OTHER_DEVICE_FOUND
    );
    // No GPU id (an unknown minor) never matches.
    assert_eq!(
        node.classes.uvm_space_on_gpu(client, space, 0),
        crate::uvm::status::OTHER_DEVICE_FOUND
    );
    // Not a VA space, or no such object.
    assert_ne!(
        node.classes.uvm_space_on_gpu(client, device, gpu),
        status::OK
    );
    assert_ne!(
        node.classes.uvm_space_on_gpu(client, 0x7777, gpu),
        status::OK
    );
}

#[test]
fn uvm_space_on_gpu_refuses_zero_even_for_a_space_with_gpu_id_zero() {
    let mut node = Box::new(Node::new());
    let mut gpu = v100(0);
    gpu.card.gpu_id = 0;
    node.gpus.add(gpu).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, false, 1);
    let client = root(&mut node, &who);
    let (result, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &device_block(client));
    assert_eq!(result, 0);
    let (result, space) = alloc(
        &mut node,
        &who,
        device,
        super::vaspace::CLASS_VASPACE,
        &[0; 0x38],
    );
    assert_eq!(result, 0);
    assert_eq!(
        node.classes.uvm_space_on_gpu(client, space, 0),
        crate::uvm::status::OTHER_DEVICE_FOUND
    );
}

/// A node with GV100 GPUs (minor 0 and 1), or GA102 GPUs with `gsp`. GV100 clients share
/// a default page directory on each GPU. GSP clients can register distinct directories.
fn shared_dir_node(gpus: u32, gsp: bool) -> Box<Node> {
    let mut node = Box::new(Node::new());
    for minor in 0..gpus {
        let mut g = v100(minor);
        g.card.gpu_id += minor * 0x100;
        g.card.pci_info.bus += minor as u8;
        if gsp {
            g.facts = Some(GpuFacts::new(0x1720_00a1, 0x2204_10de, 0x2204_10de, 0xa1));
        }
        if let Some(ref mut facts) = g.facts {
            facts.video = Some(super::memory::VideoRegion {
                base: 0x0080_0000,
                last: 0x2_dff0_0000,
            });
        }
        node.gpus.add(g).unwrap();
        node.gpu_open(minor).unwrap();
    }
    node
}

/// A new user (`file`) allocates a device on `device`, a `0x70` DMA handle and 64 KiB of video memory, then
/// maps 4 KiB of it with `NV_ESC_RM_MAP_MEMORY_DMA`: `DMA_OFFSET_FIXED` at `fixed` or dynamic. Returns (status, VA).
fn shared_dir_map(node: &mut Node, file: u64, device: u32, fixed: Option<u64>) -> (u32, u64) {
    use crate::rmapi::channel::NoEngine;
    shared_dir_map_with(node, file, device, fixed, None, &mut NoEngine)
}

fn shared_dir_map_with(
    node: &mut Node,
    file: u64,
    device: u32,
    fixed: Option<u64>,
    pdb: Option<u64>,
    engine: &mut dyn crate::rmapi::channel::Engine,
) -> (u32, u64) {
    use crate::rmapi::channel::PageDir;
    use crate::rmapi::memory::{self, NoOs};

    let (mut os, mut writes) = (NoOs, UserWrites::default());
    let user = caller(file, false, 0b11);
    let client = root(node, &user);
    let mut run = |node: &mut Node, escape: u32, top: &mut [u8], params: &mut [u8]| {
        let call = Call {
            caller: user,
            escape,
            control_node: true,
        };
        assert_eq!(
            node.execute_full(&mut os, engine, &call, top, params, &mut [], &mut writes),
            0
        );
    };
    let mut dev = device_block(client).to_vec();
    dev[0..4].copy_from_slice(&device.to_le_bytes());
    let objects: [(u32, u32, u32, Vec<u8>); 3] = [
        (client, 0x101, CLASS_DEVICE, dev),
        (0x101, 0x102, 0x70, std::vec![0u8; 24]),
        (0x101, 0x103, memory::CLASS_VIDEO, {
            let mut p = std::vec![0u8; memory::PARAMS];
            p[0..4].copy_from_slice(&0x474c_0000u32.to_le_bytes());
            p[64..72].copy_from_slice(&0x0001_0000u64.to_le_bytes());
            p
        }),
    ];
    for (parent, handle, class, mut params) in objects {
        let mut top = [0u8; 48];
        top[0..4].copy_from_slice(&client.to_le_bytes());
        top[4..8].copy_from_slice(&parent.to_le_bytes());
        top[8..12].copy_from_slice(&handle.to_le_bytes());
        top[12..16].copy_from_slice(&class.to_le_bytes());
        top[16..24].copy_from_slice(&1u64.to_le_bytes());
        top[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
        run(node, escape::RM_ALLOC, &mut top, &mut params);
        assert_eq!(word(&top, 40), 0, "alloc {handle:#x}");
    }
    if let Some(address) = pdb {
        let dir = PageDir {
            address,
            entries: 512,
            sysmem: false,
        };
        assert_eq!(
            node.classes
                .set_device_default_directory(client, 0x101, Some(dir)),
            status::OK
        );
    }
    let mut top = [0u8; 0x40];
    top[0..4].copy_from_slice(&client.to_le_bytes());
    top[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    top[8..12].copy_from_slice(&0x102u32.to_le_bytes());
    top[12..16].copy_from_slice(&0x103u32.to_le_bytes());
    top[0x18..0x20].copy_from_slice(&0x1000u64.to_le_bytes());
    if let Some(va) = fixed {
        top[0x20..0x24].copy_from_slice(&0x0000_8000u32.to_le_bytes()); // DMA_OFFSET_FIXED
        top[0x30..0x38].copy_from_slice(&va.to_le_bytes());
    }
    run(node, 0x57, &mut top, &mut []);
    (
        word(&top, 0x38),
        u64::from_le_bytes(top[0x30..0x38].try_into().unwrap()),
    )
}

/// `DMA_OFFSET_FIXED` on an un-ranged DMA handle takes the caller's VA as given, and the overlap check was per
/// client. A second user must not get PTEs at a VA that another client maps in the shared directory.
#[test]
fn map_memory_dma_fixed_va_of_two_clients_in_the_shared_default_directory() {
    let mut node = shared_dir_node(1, false);
    assert_eq!(
        shared_dir_map(&mut node, 21, 0, Some(0x2_0000_0000)),
        (0, 0x2_0000_0000)
    );
    let attacker = shared_dir_map(&mut node, 22, 0, Some(0x2_0000_0000));
    assert_ne!(attacker.0, 0, "second client got {attacker:x?}");
    // A VA next to the first mapping stays free for the second client.
    assert_eq!(
        shared_dir_map(&mut node, 22, 0, Some(0x2_0000_1000)),
        (0, 0x2_0000_1000)
    );
}

/// A dynamic map must not get a VA that another client already maps with `DMA_OFFSET_FIXED` in the shared
/// directory (`alloc_dma_va` only looked at the caller's own records).
#[test]
fn map_memory_dma_dynamic_va_skips_other_clients_in_the_shared_default_directory() {
    let mut node = shared_dir_node(1, false);
    assert_eq!(
        shared_dir_map(&mut node, 21, 0, Some(0x1_2000_0000)),
        (0, 0x1_2000_0000)
    );
    let (st, va) = shared_dir_map(&mut node, 22, 0, None);
    assert_eq!(st, 0);
    assert!(
        va > 0x1_2000_0fff,
        "dynamic VA {va:#x} overlaps the other client"
    );
}

#[test]
fn dynamic_dma_va_skips_another_clients_virtual_object_on_the_shared_gpu() {
    use super::memory::{Backing, Extent, Object};
    let mut node = shared_dir_node(1, false);
    let client = root(&mut node, &caller(21, false, 1));
    let base = 0x1_2000_0000;
    let size = 0x1_0000;
    node.classes
        .memory
        .insert(Object {
            client,
            handle: 0x104,
            gpu: node.gpus.gpu_id_of_minor(0).unwrap(),
            size,
            backing: Backing::Virtual {
                space: 0,
                range: Some(Extent {
                    base,
                    last: base + size - 1,
                }),
                pte_kind: 0,
                page_size: 0,
                sparse: false,
            },
            p2p: 0,
            device_read_only: false,
            duped: false,
        })
        .unwrap();
    assert_eq!(shared_dir_map(&mut node, 22, 0, None), (0, base + size));
}

/// Regression: each GPU has its own default directory, so two clients may map the same fixed VA on two GPUs.
#[test]
fn map_memory_dma_fixed_va_on_two_gpus_keeps_working() {
    let mut node = shared_dir_node(2, false);
    assert_eq!(
        shared_dir_map(&mut node, 21, 0, Some(0x2_0000_0000)),
        (0, 0x2_0000_0000)
    );
    assert_eq!(
        shared_dir_map(&mut node, 22, 1, Some(0x2_0000_0000)),
        (0, 0x2_0000_0000)
    );
}

/// The UVM bridge for stock `nvidia-uvm.ko` (`DupAddressSpace`, `RetainChannel`) gets RM handles but
/// no control file. It may use an object only under the RM dup share policy (same process, admin or shared) and
/// only on the UVM device's GPU (`nvGpuOpsDupAddressSpace`, `nvGpuOpsVerifyChannel`).
#[test]
fn uvm_bridge_may_use_only_own_objects_on_its_gpu() {
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let owner = Caller {
        pid: 77,
        ..caller(31, false, 1)
    };
    let client = root(&mut node, &owner);
    let (res, device) = alloc(
        &mut node,
        &owner,
        client,
        CLASS_DEVICE,
        &device_block(client),
    );
    assert_eq!(res, 0);
    let gpu = v100(0).card.gpu_id;
    // The bridge has no control file: owner u64::MAX, the calling process's tgid.
    let bridge = |pid: u32, admin: bool| Caller {
        owner: u64::MAX,
        pid,
        admin,
        gpu_access: 0,
        pinned: false,
    };
    assert_eq!(
        node.uvm_bridge_may_use(&bridge(77, false), client, device, gpu),
        status::OK
    );
    assert_eq!(
        node.uvm_bridge_may_use(&bridge(99, true), client, device, gpu),
        status::OK
    );
    assert_ne!(
        node.uvm_bridge_may_use(&bridge(99, false), client, device, gpu),
        status::OK,
        "another process may not name this client's objects"
    );
    assert_eq!(
        node.uvm_bridge_may_use(&bridge(77, false), client, device, gpu + 1),
        crate::uvm::status::OTHER_DEVICE_FOUND
    );
    // GPU 0 (dup_memory: peer memory is valid): the owner check only.
    assert_eq!(
        node.uvm_bridge_may_use(&bridge(77, false), client, device, 0),
        status::OK
    );
    assert_ne!(
        node.uvm_bridge_may_use(&bridge(99, false), client, device, 0),
        status::OK
    );
    assert_ne!(
        node.uvm_bridge_may_use(&bridge(77, false), client, 0x4242, gpu),
        status::OK
    );
}

/// Sinks: the UVM bridge stores (client, handle) at dup time and resolves it again at each later call.
/// A user can free its client and re-create the same client and object handles (`alloc_client` takes the
/// handle the user picks), so the re-check uses the dup-time owner and the client's creator pid.
#[test]
fn uvm_bridge_recheck_refuses_a_reused_client_handle() {
    use crate::uvm::interface_dispatch::BridgeOwner;
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let gpu = v100(0).card.gpu_id;
    let bridge = |pid: u32, admin: bool| Caller {
        owner: u64::MAX,
        pid,
        admin,
        gpu_access: 0,
        pinned: false,
    };
    let user_a = Caller {
        pid: 77,
        ..caller(31, false, 1)
    };
    let client = root(&mut node, &user_a);
    let (res, device) = alloc(
        &mut node,
        &user_a,
        client,
        CLASS_DEVICE,
        &device_block(client),
    );
    assert_eq!(res, 0);
    let owner = node
        .uvm_bridge_owner(&bridge(77, false), client, device, gpu)
        .unwrap();
    assert_eq!(
        owner,
        BridgeOwner {
            pid: 77,
            admin: false,
            client_pid: 77,
            object_id: node.server.resource_instance_id(client, device).unwrap(),
        }
    );
    assert!(node
        .uvm_bridge_owner(&bridge(99, false), client, device, gpu)
        .is_err());
    let admin_owner = node
        .uvm_bridge_owner(&bridge(5, true), client, device, gpu)
        .unwrap();
    assert_eq!(
        node.uvm_bridge_recheck(owner, client, device, gpu),
        status::OK
    );
    assert_eq!(
        node.uvm_bridge_recheck(admin_owner, client, device, gpu),
        status::OK
    );
    assert_eq!(
        node.uvm_bridge_recheck(owner, client, device, gpu + 1),
        crate::uvm::status::OTHER_DEVICE_FOUND
    );

    // User A frees its client; user B re-creates the same client handle and device handle.
    let mut top = [0u8; 0x10];
    top[0..4].copy_from_slice(&client.to_le_bytes());
    top[8..12].copy_from_slice(&client.to_le_bytes());
    let free = Call {
        caller: user_a,
        escape: escape::RM_FREE,
        control_node: true,
    };
    let (res, top) = escape_call(&mut node, &free, &top, &mut Vec::new());
    assert_eq!((res, word(&top, 12)), (0, 0));
    assert_ne!(
        node.uvm_bridge_recheck(owner, client, device, gpu),
        status::OK,
        "a freed client must not pass"
    );
    let user_b = Caller {
        pid: 99,
        ..caller(32, false, 1)
    };
    let mut request = [0u8; 0x30];
    request[0..4].copy_from_slice(&client.to_le_bytes());
    let new_root = Call {
        caller: user_b,
        escape: escape::RM_ALLOC,
        control_node: true,
    };
    let (res, top) = escape_call(&mut node, &new_root, &request, &mut Vec::new());
    assert_eq!((res, word(&top, 40), word(&top, 8)), (0, 0, client));
    let (res, device_b) = alloc(
        &mut node,
        &user_b,
        client,
        CLASS_DEVICE,
        &device_block(client),
    );
    assert_eq!((res, device_b), (0, device));

    assert_ne!(
        node.uvm_bridge_recheck(owner, client, device, gpu),
        status::OK,
        "user A's stored handle must not reach user B's object"
    );
    assert_ne!(
        node.uvm_bridge_recheck(admin_owner, client, device, gpu),
        status::OK,
        "an admin's dup of user A's object must not pass for user B's object"
    );
    // User B's own dup of its object still works.
    let owner_b = node
        .uvm_bridge_owner(&bridge(99, false), client, device, gpu)
        .unwrap();
    assert_eq!(
        node.uvm_bridge_recheck(owner_b, client, device, gpu),
        status::OK
    );
    // Teardown (unset page directory, stop channel) refuses only a different object.
    assert_ne!(
        node.uvm_bridge_same_object(owner, client, device, gpu),
        status::OK,
        "teardown must not reach user B's object"
    );
}

/// Teardown: a share can be revoked (`share_resource`) while the object stays the same. Unset page
/// directory and stop channel must still undo what UVM did to that object, so they check only that the stored
/// handle names the same object (creator pid, object on the GPU), not the share policy.
#[test]
fn uvm_bridge_teardown_check_survives_a_revoked_share() {
    use crate::uvm::interface_dispatch::BridgeOwner;
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let gpu = v100(0).card.gpu_id;
    let user_a = Caller {
        pid: 77,
        ..caller(31, false, 1)
    };
    let client = root(&mut node, &user_a);
    let (res, device) = alloc(
        &mut node,
        &user_a,
        client,
        CLASS_DEVICE,
        &device_block(client),
    );
    assert_eq!(res, 0);
    // pid 99 duped A's object through a share that A then revoked.
    let orig_id = node.server.resource_instance_id(client, device).unwrap();
    let revoked = BridgeOwner {
        pid: 99,
        admin: false,
        client_pid: 77,
        object_id: orig_id,
    };
    assert_ne!(
        node.uvm_bridge_recheck(revoked, client, device, gpu),
        status::OK
    );
    assert_eq!(
        node.uvm_bridge_same_object(revoked, client, device, gpu),
        status::OK,
        "teardown of the same object must still run"
    );
    assert_eq!(
        node.uvm_bridge_same_object(revoked, client, device, gpu + 1),
        crate::uvm::status::OTHER_DEVICE_FOUND
    );
    assert_ne!(
        node.uvm_bridge_same_object(revoked, client, 0x4242, gpu),
        status::OK
    );
    let other_creator = BridgeOwner {
        client_pid: 55,
        ..revoked
    };
    assert_ne!(
        node.uvm_bridge_same_object(other_creator, client, device, gpu),
        status::OK
    );
    // Same-creator handle reuse: freeing the bound object and recreating a new object
    // with the same (client, handle) must NOT pass `uvm_bridge_same_object`.
    let mut free_req = [0u8; 16];
    free_req[0..4].copy_from_slice(&client.to_le_bytes());
    free_req[4..8].copy_from_slice(&client.to_le_bytes());
    free_req[8..12].copy_from_slice(&device.to_le_bytes());
    let (fres, fout) = escape_call(
        &mut node,
        &Call {
            caller: user_a,
            escape: escape::RM_FREE,
            control_node: true,
        },
        &free_req,
        &mut Vec::new(),
    );
    assert_eq!((fres, word(&fout, 12)), (0, 0));
    let mut reuse_dev = device_block(client);
    let mut reuse_req = [0u8; 0x30];
    reuse_req[0..4].copy_from_slice(&client.to_le_bytes());
    reuse_req[4..8].copy_from_slice(&client.to_le_bytes());
    reuse_req[8..12].copy_from_slice(&device.to_le_bytes());
    reuse_req[12..16].copy_from_slice(&CLASS_DEVICE.to_le_bytes());
    reuse_req[16..24].copy_from_slice(&(reuse_dev.as_mut_ptr() as u64).to_le_bytes());
    reuse_req[24..28].copy_from_slice(&(reuse_dev.len() as u32).to_le_bytes());
    let (ares, aout) = escape_call(
        &mut node,
        &Call {
            caller: user_a,
            escape: escape::RM_ALLOC,
            control_node: true,
        },
        &reuse_req,
        &mut Vec::new(),
    );
    assert_eq!((ares, word(&aout, 40)), (0, 0));
    assert_eq!(
        node.uvm_bridge_same_object(revoked, client, device, gpu),
        status::OBJECT_NOT_FOUND,
        "teardown must reject a same-creator replacement object reusing the handle"
    );
}

/// Maxwell's VBIOS gives only the virtual P-state 0x400 clock, so the other three fields
/// come from the GM10x architecture defaults instead of reporting a zero clock.
#[test]
fn maxwell_boost_only_vbios_clock_fills_the_missing_fields() {
    let mut node = Box::new(Node::new());
    let mut g = v100(0);
    g.card.pci_info.device_id = 0x1391;
    let mut facts = GpuFacts::new(0x1170_00a1, 0x1391_10de, 0, 0xa2);
    facts.vbios_clocks = Some(super::nvml_ctrl::VbiosP0Clocks {
        base_gpc_khz: 0,
        boost_gpc_khz: 901_500,
        cuda_max_gpc_khz: 0,
        p0_mclk_khz: 0,
    });
    g.facts = Some(facts);
    let gpu_id = g.card.gpu_id;
    node.gpus.add(g).unwrap();
    node.gpu_open(0).unwrap();
    assert!(!node.gpus.facts(gpu_id).unwrap().live_mclk_observed);

    let who = caller(0, true, 1);
    let client = root(&mut node, &who);
    let block = device_block(client);
    let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
    assert_eq!(st, 0);
    let (st, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    let run_ctrl = |node: &mut Node, cmd: u32, params: &mut Vec<u8>| -> u32 {
        let mut req = [0u8; 32];
        req[0..4].copy_from_slice(&client.to_le_bytes());
        req[4..8].copy_from_slice(&subdevice.to_le_bytes());
        req[8..12].copy_from_slice(&cmd.to_le_bytes());
        req[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
        req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let (rc, top) = escape_call(node, &call, &req, params);
        assert_eq!(rc, 0);
        word(&top, 28)
    };
    let query_vp = |node: &mut Node, vp_id: u32| -> (u32, u32) {
        let mut buf = std::vec![0u8; 532];
        buf[0..4].copy_from_slice(&vp_id.to_le_bytes());
        buf[16..20].copy_from_slice(&2u32.to_le_bytes());
        buf[20..24].copy_from_slice(&0x0000_0001u32.to_le_bytes()); // GPCCLK
        buf[36..40].copy_from_slice(&0x0000_0010u32.to_le_bytes()); // MCLK
        assert_eq!(
            run_ctrl(node, CMD_PERF_GET_VIRTUAL_PSTATE_INFO, &mut buf),
            status::OK.0
        );
        (
            u32::from_le_bytes(buf[28..32].try_into().unwrap()),
            u32::from_le_bytes(buf[44..48].try_into().unwrap()),
        )
    };

    // BOOST (0x400) is the VBIOS clock; CUDA_MAX falls back to the GM10x 1215 MHz boost.
    assert_eq!(query_vp(&mut node, 0x0000_0400), (901_500, 1_752_000));
    // BASE (0x800) keeps the GM10x 1126.5 MHz default: only 0x400 was observed on stock.
    assert_eq!(query_vp(&mut node, 0x0000_0800), (1_126_500, 1_752_000));
    assert_eq!(query_vp(&mut node, 0x0001_0000), (1_215_000, 1_752_000));
}

#[test]
fn userspace_and_non_linux_controls_match_stock_580_not_supported() {
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, true, 1);
    let client = root(&mut node, &who);
    let block = device_block(client);
    let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
    assert_eq!(st, 0);
    let (st, subdev) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    let run_ctrl = |node: &mut Node, object: u32, cmd: u32| -> u32 {
        let mut req = [0u8; 32];
        req[0..4].copy_from_slice(&client.to_le_bytes());
        req[4..8].copy_from_slice(&object.to_le_bytes());
        req[8..12].copy_from_slice(&cmd.to_le_bytes());
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let mut empty = std::vec![];
        let (rc, top) = escape_call(node, &call, &req, &mut empty);
        assert_eq!(rc, 0);
        word(&top, 28)
    };

    // Stock 580.178.04 Linux nv-kernel.o_binary does not export these 14
    // Windows/SoC/debug/userspace-only controls and returns NOT_SUPPORTED (0x56).
    let root_cmds = [
        0x0000_0131u32,
        0x0000_0149,
        0x0000_0150,
        0x0000_027a,
        0x0000_0291,
        0x0000_0480,
        0x0000_0481,
        0x0000_0485,
        0x0000_0608,
        0x0000_0b06,
        0x0000_3d04,
        0x0000_3d07,
        0x0000_3d09,
    ];
    for cmd in root_cmds {
        assert_eq!(
            run_ctrl(&mut node, client, cmd),
            status::NOT_SUPPORTED.0,
            "root control {cmd:#010x} must return NOT_SUPPORTED like stock 580"
        );
    }
    assert_eq!(
        run_ctrl(&mut node, subdev, 0x2080_1321),
        status::NOT_SUPPORTED.0,
        "subdevice control 0x20801321 must return NOT_SUPPORTED like stock 580"
    );
}

/// A Tesla P100 PCIe (`GP100`, 10de:15f8) node with one client and subdevice.
struct Gp100Subdevice {
    node: Box<Node>,
    who: Caller,
    client: u32,
    subdevice: u32,
}

impl Gp100Subdevice {
    const GPU_ID: u32 = 0xb300;

    fn new() -> Self {
        Self::with_chip(0x1300_00a1, 0x15f8_10de)
    }

    /// The same node for another chip (`boot0`, PCI device/vendor word), for the
    /// "other chips unchanged" checks.
    fn with_chip(boot0: u32, pci: u32) -> Self {
        const BAD: u32 = 0xbadf_5040;
        let mut node = Box::new(Node::new());
        let mut gpu = v100(0);
        gpu.card.pci_info.device_id = (pci >> 16) as u16;
        gpu.facts = Some(GpuFacts::new(boot0, pci, 0x118f_10de, 0xa1));
        node.gpus.add(gpu).unwrap();
        node.gpu_open(0).unwrap();
        let mut values = [BAD; super::node::ATTACH_REGISTERS.len()];
        values[0] = 0xa;
        values[1] = 1;
        node.gpu_attach_registers(0, &values).unwrap();
        let who = caller(0, true, 1);
        let client = root(&mut node, &who);
        let (rc, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &device_block(client));
        assert_eq!(rc, 0);
        let (rc, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(rc, 0);
        Self {
            node,
            who,
            client,
            subdevice,
        }
    }

    fn facts(&mut self) -> &mut GpuFacts {
        self.node.gpus.facts_mut(Self::GPU_ID).unwrap()
    }

    /// Runs one subdevice control; returns its RM status.
    fn control(&mut self, cmd: u32, params: &mut Vec<u8>) -> u32 {
        let mut request = [0u8; 0x20];
        request[0..4].copy_from_slice(&self.client.to_le_bytes());
        request[4..8].copy_from_slice(&self.subdevice.to_le_bytes());
        request[8..12].copy_from_slice(&cmd.to_le_bytes());
        request[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        request[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
        let call = Call {
            caller: self.who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let (rc, reply) = escape_call(&mut self.node, &call, &request, params);
        assert_eq!(rc, 0);
        word(&reply, 28)
    }
}

/// A GP100 InfoROM as `gp100_inforom::read_into` leaves it (made-up values, no card data).
fn gp100_test_inforom() -> &'static crate::gpu::gp100_inforom::Gp100InfoRom {
    use crate::gpu::gp100_inforom::{Gp100InfoRom, ObjectVersion};
    let mut ir = Gp100InfoRom::EMPTY;
    ir.found = true;
    ir.img[..8].copy_from_slice(&[b'I', b'M', b'G', 1, 0, 64, 0, 0]);
    ir.img[8..23].copy_from_slice(b"T000.0000.00.01");
    ir.img_valid = true;
    ir.obd[..8].copy_from_slice(&[b'O', b'B', b'D', 1, 1, 128, 0, 0]);
    ir.obd[8..12].copy_from_slice(&0x2001_0203u32.to_le_bytes());
    ir.obd[12..19].copy_from_slice(b"Product");
    ir.obd[36..41].copy_from_slice(b"SN123");
    ir.obd[79..86].copy_from_slice(b"900-TST");
    ir.obd[99..103].copy_from_slice(b"X01Y");
    ir.obd[103..110].copy_from_slice(b"699-TST");
    ir.obd_valid = true;
    for (i, (tag, version, subversion)) in [(*b"OBD", 1, 1), (*b"ECC", 4, 1), (*b"EEN", 1, 0)]
        .into_iter()
        .enumerate()
    {
        ir.versions[i] = ObjectVersion {
            tag,
            version,
            subversion,
        };
    }
    ir.version_count = 3;
    Box::leak(Box::new(ir))
}

/// `0x2080013f`, `0x20800156` and `0x2080014b` on a Tesla P100 PCIe 16 GB: stock 580.178.04
/// prints the board part number, serial number, InfoROM image version and "ECC Object 4.1"
/// from the InfoROM, which sits in a flash file system on these cards [O]; master printed
/// N/A, N/A, N/A and 5.0. Answered from `GpuFacts::gp100_inforom` when it was read. A P100
/// without it, the 12 GB board, GV100 and GP102 answer byte-identically to before.
#[test]
fn gp100_inforom_controls_come_from_the_flash_file_system_other_chips_unchanged() {
    let answers = |sub: &mut Gp100Subdevice| {
        let mut board = std::vec![0xa5u8; 136];
        let board_rc = sub.control(CMD_GPU_GET_OEM_BOARD_INFO, &mut board);
        let mut image = std::vec![0xa5u8; 16];
        let image_rc = sub.control(CMD_GPU_GET_INFOROM_IMAGE_VERSION, &mut image);
        let mut objects = std::vec::Vec::new();
        for tag in [b"OBD", b"ECC", b"EEN", b"PBL", b"PWR"] {
            let mut params = std::vec![tag[0], tag[1], tag[2], 0, 0];
            let rc = sub.control(CMD_GPU_GET_INFOROM_OBJECT_VERSION, &mut params);
            objects.push((rc, params));
        }
        (board_rc, board, image_rc, image, objects)
    };
    let object = |sub: &mut Gp100Subdevice, tag: &[u8; 3]| {
        let mut params = std::vec![tag[0], tag[1], tag[2], 0, 0];
        let rc = sub.control(CMD_GPU_GET_INFOROM_OBJECT_VERSION, &mut params);
        (rc, params[3], params[4])
    };

    // A real node sets the facts at activation, before the first query (replies are cached),
    // so every state gets its own node.
    let with = |inforom: Option<&'static crate::gpu::gp100_inforom::Gp100InfoRom>| {
        let mut sub = Gp100Subdevice::new();
        sub.facts().gp100_inforom = inforom;
        sub
    };
    let mut unread = with(None);
    let before = answers(&mut unread);
    assert_eq!(before.0, status::NOT_SUPPORTED.0);
    assert_eq!(before.2, status::NOT_SUPPORTED.0);
    assert_eq!(
        object(&mut with(None), b"ECC"),
        (status::OK.0, 5, 0),
        "master's table"
    );

    let mut p100 = with(Some(gp100_test_inforom()));
    let (rc, board, rc_image, image, _) = answers(&mut p100);
    assert_eq!(rc, status::OK.0);
    assert_eq!(word(&board, 0), 0x2001_0203); // buildDate
    assert_eq!(&board[0x04..0x0c], b"Product\0");
    assert_eq!(&board[0x1c..0x22], b"SN123\0");
    assert_eq!(&board[0x47..0x4f], b"900-TST\0"); // productPartNumber
    assert_eq!(&board[0x5b..0x5f], b"X01Y"); // boardRevision + boardType
    assert_eq!(&board[0x5f..0x66], b"699-TST");
    assert!(board[0x73..].iter().all(|&b| b == 0));
    assert_eq!(rc_image, status::OK.0);
    assert_eq!(&image[..], b"T000.0000.00.01\0");
    let mut p100 = with(Some(gp100_test_inforom()));
    assert_eq!(object(&mut p100, b"OBD"), (status::OK.0, 1, 1));
    assert_eq!(object(&mut p100, b"ECC"), (status::OK.0, 4, 1));
    assert_eq!(object(&mut p100, b"EEN"), (status::OK.0, 1, 0));
    assert_eq!(object(&mut p100, b"PBL").0, status::OBJECT_NOT_FOUND.0);
    assert_eq!(object(&mut p100, b"PWR").0, status::OBJECT_NOT_FOUND.0);

    // Without IMG and OBD, the file system still gives the object versions.
    let mut partial = *gp100_test_inforom();
    partial.img_valid = false;
    partial.obd_valid = false;
    let partial: &'static _ = Box::leak(Box::new(partial));
    let (rc, board, rc_image, image, _) = answers(&mut with(Some(partial)));
    assert_eq!(
        (rc, rc_image),
        (status::NOT_SUPPORTED.0, status::NOT_SUPPORTED.0)
    );
    assert!(board.iter().chain(image.iter()).all(|&b| b == 0));
    assert_eq!(
        object(&mut with(Some(partial)), b"ECC"),
        (status::OK.0, 4, 1)
    );

    // The 12 GB P100, GV100 and GP102 answer the same bytes with an InfoROM in their facts.
    for (boot0, pci) in [
        (0x1300_00a1, 0x15f7_10de),
        (0x1400_00a1, 0x1db5_10de),
        (0x1320_00a1, 0x1b06_10de),
    ] {
        let before = answers(&mut Gp100Subdevice::with_chip(boot0, pci));
        let mut other = Gp100Subdevice::with_chip(boot0, pci);
        other.facts().gp100_inforom = Some(gp100_test_inforom());
        assert_eq!(answers(&mut other), before, "{pci:#x}");
    }
}

/// `0x2080a097` on GP100: nvidia-smi 580.178.04 asks a Tesla P100 for utilization.gpu as
/// domain 0x1000 and utilization.memory as 0x10. Stock answers each with the percentage and
/// two more words (40, 20 and 58, 29), and the tail `samplingPeriodUs` 167000, `bValid` 0
/// [O]. Domain 1 is still answered. GV100 keeps 0 for domain 0x1000 and its own tail.
#[test]
fn gp100_utilization_v2_answers_the_domains_nvidia_smi_asks() {
    let query = |sub: &mut Gp100Subdevice| {
        let mut util = std::vec![0u8; 1168];
        util[0] = 2;
        util[4..8].copy_from_slice(&0x1000u32.to_le_bytes());
        util[20..24].copy_from_slice(&0x10u32.to_le_bytes());
        assert_eq!(sub.control(CMD_PERF_GET_UTILIZATION_V2, &mut util), 0);
        util
    };
    let entry = |util: &[u8], at: usize| {
        (
            word(util, at),
            word(util, at + 4),
            word(util, at + 8),
            word(util, at + 12),
        )
    };
    let mut p100 = Gp100Subdevice::new();
    p100.facts().live_gpu_util_pct = 99;
    p100.facts().live_mem_util_pct = 61;
    let util = query(&mut p100);
    assert_eq!(entry(&util, 4), (0x1000, 99, 40, 20));
    assert_eq!(entry(&util, 20), (0x10, 61, 58, 29));
    assert_eq!((word(&util, 0x488), word(&util, 0x48c)), (167_000, 0));
    let mut gr = std::vec![0u8; 1168];
    gr[0] = 1;
    gr[4] = 1;
    assert_eq!(p100.control(CMD_PERF_GET_UTILIZATION_V2, &mut gr), 0);
    assert_eq!((word(&gr, 8), word(&gr, 12)), (99, 0));

    let mut v100 = Gp100Subdevice::with_chip(0x1400_00a1, 0x1db5_10de);
    v100.facts().live_gpu_util_pct = 99;
    v100.facts().live_mem_util_pct = 61;
    let util = query(&mut v100);
    assert_eq!(entry(&util, 4), (0x1000, 0, 0, 0));
    assert_eq!(entry(&util, 20), (0x10, 61, 0, 0));
    assert_eq!((word(&util, 0x488), word(&util, 0x48c)), (166_667, 1));
}

/// GP100's doubled clock domains: stock 580.178.04 maps a Tesla P100's graphics clock to
/// GPC2CLK (`0x1000`) at 50 %, memory to MCLK, video to SYS2CLK (`0x8000`) at 50 % with flags
/// 0, lists the 2x domains in `0x20809001`, and answers GPC2CLK at twice the clock nvidia-smi
/// shows [O]. The node answers twice its live 1x clocks there, and twice its GPCCLK rating in
/// `0x2080a026`. GV100 and GP102 keep their answers.
#[test]
fn gp100_answers_the_doubled_clock_domains() {
    let public_map = |sub: &mut Gp100Subdevice| {
        let mut p = std::vec![0u8; 520];
        p[4] = 3;
        for (i, public) in [1u32, 4, 8].into_iter().enumerate() {
            p[8 + 16 * i..12 + 16 * i].copy_from_slice(&public.to_le_bytes());
        }
        assert_eq!(sub.control(CMD_CLK_GET_PUBLIC_DOMAIN_INFO, &mut p), 0);
        let entry = |i: usize| {
            let at = 8 + 16 * i;
            (word(&p, at + 4), word(&p, at + 8), word(&p, at + 12))
        };
        [entry(0), entry(1), entry(2)]
    };
    let domains = |sub: &mut Gp100Subdevice| {
        [0u8, 1].map(|kind| {
            let mut p = std::vec![0u8; 8];
            p[4] = kind;
            assert_eq!(sub.control(CMD_CLK_GET_DOMAINS, &mut p), 0);
            word(&p, 0)
        })
    };
    let clock_info = |sub: &mut Gp100Subdevice| {
        let mut p = std::vec![0u8; 1544];
        p[4] = 3;
        for (i, domain) in [0x1000u32, 0x10, 0x8000].into_iter().enumerate() {
            p[12 + 48 * i..16 + 48 * i].copy_from_slice(&domain.to_le_bytes());
        }
        assert_eq!(sub.control(CMD_CLK_GET_INFO_V2, &mut p), 0);
        [0, 1, 2].map(|i| word(&p, 16 + 48 * i))
    };
    let vpstate_boost = |sub: &mut Gp100Subdevice| {
        let mut p = std::vec![0u8; 532];
        p[0..4].copy_from_slice(&0x400u32.to_le_bytes());
        p[16] = 2;
        p[20..24].copy_from_slice(&0x1000u32.to_le_bytes());
        p[36..40].copy_from_slice(&0x1u32.to_le_bytes());
        assert_eq!(sub.control(CMD_PERF_GET_VIRTUAL_PSTATE_INFO, &mut p), 0);
        (word(&p, 28), word(&p, 44))
    };
    let set_live = |sub: &mut Gp100Subdevice| {
        let facts = sub.facts();
        facts.live_gpc_khz = 1_189_500;
        facts.live_sys_khz = 1_075_000;
        facts.live_mclk_khz = 715_000;
    };

    let mut p100 = Gp100Subdevice::new();
    set_live(&mut p100);
    assert_eq!(
        public_map(&mut p100),
        [(0x1000, 1, 50), (0x10, 1, 100), (0x8000, 0, 50)]
    );
    assert_eq!(domains(&mut p100), [0x002d_f030, 0x0029_f000]);
    assert_eq!(clock_info(&mut p100), [2_379_000, 715_000, 2_150_000]);
    // Arch rating (no VBIOS table in the fixture): boost 1328 MHz.
    assert_eq!(vpstate_boost(&mut p100), (2_656_000, 1_328_000));

    for (boot0, pci) in [(0x1400_00a1, 0x1db5_10de), (0x1320_00a1, 0x1b06_10de)] {
        let mut other = Gp100Subdevice::with_chip(boot0, pci);
        set_live(&mut other);
        assert_eq!(
            public_map(&mut other),
            [(0x1, 1, 100), (0x10, 1, 100), (0x10_0000, 1, 100)],
            "{boot0:#x}"
        );
        assert_eq!(
            domains(&mut other),
            [0x003c_0037, 0x0038_0037],
            "{boot0:#x}"
        );
        assert_eq!(clock_info(&mut other), [0, 715_000, 0], "{boot0:#x}");
        let boost = GpuFacts::arch_clock_defaults(boot0).1;
        assert_eq!(vpstate_boost(&mut other), (0, boost), "{boot0:#x}");
    }
}

/// GP100's clock tables: NVML finds a domain's P0 entry (`0x2080a0a7` / `0x2080a0a8`) and its
/// vpstate slot (`0x2080a0a4` / `0x2080a0a6`) by the domain's position in `0x20809019`, then
/// scales by `0x20809064`. On a P100 node GPC2CLK is entry 0 and MCLK entry 3, and the values
/// there are stock's: max 2657000 / 715000 kHz (Max Clocks 1328 / 715 MHz), vpstate 0 2379 /
/// 715 MHz (Applications Clocks 1189 / 715), boost vpstates 2657 [O]. GV100 and GP102 keep
/// the shared tables byte for byte.
#[test]
fn gp100_answers_the_clock_tables_nvidia_smi_reads() {
    let read = |sub: &mut Gp100Subdevice, cmd: u32, len: usize, default: bool| {
        let mut p = std::vec![0u8; len];
        if default {
            p[0x24] = 1;
        }
        assert_eq!(sub.control(cmd, &mut p), 0, "{cmd:#x}");
        p
    };
    let half = |p: &[u8], at: usize| u16::from_le_bytes([p[at], p[at + 1]]);

    let mut p100 = Gp100Subdevice::new();
    let domains = read(&mut p100, CMD_CLK_DOMAINS_GET_INFO, 10800, false);
    let order: Vec<u32> = (0..10).map(|i| word(&domains, 0x34 + 0x150 * i)).collect();
    let gpc2 = order.iter().position(|&d| d == 0x1000).unwrap();
    let mclk = order.iter().position(|&d| d == 0x10).unwrap();
    let sys2 = order.iter().position(|&d| d == 0x8000).unwrap();
    assert_eq!((gpc2, mclk, sys2), (0, 3, 4));
    assert_eq!(word(&domains, 0x0c), 0x39_f050);

    let info = read(&mut p100, CMD_PERF_PSTATES_GET_INFO, 14988, false);
    let status = read(&mut p100, CMD_PERF_PSTATES_GET_STATUS, 19724, false);
    for (index, max_khz) in [(gpc2, 2_657_000), (mclk, 715_000), (sys2, 2_657_000)] {
        assert_eq!(word(&info, 0x59c + 0x1c * index + 12), max_khz);
        assert_eq!(word(&status, 0x74c + 0x1c * index + 12), max_khz);
    }
    assert_eq!(word(&status, 0x74c + 0x1c * 4 + 16), 2_379_000);
    assert_eq!(word(&status, 0x74c + 0x1c * 3 + 16), 0);

    let vp_info = read(&mut p100, CMD_PERF_VPSTATES_GET_INFO, 67396, false);
    assert_eq!(word(&vp_info, 0x3c), 0x0302_0001);
    for (vpstate, mhz) in [(0, 2379), (2, 2657), (3, 2657)] {
        assert_eq!(half(&vp_info, 0x4c + 0x108 * vpstate + 6), mhz);
    }
    for default in [false, true] {
        let control = read(&mut p100, CMD_PERF_VPSTATES_GET_CONTROL, 34720, default);
        assert_eq!(word(&control, 0), if default { 0xff } else { 0x3 });
        assert_eq!(word(&control, 0x24), u32::from(default));
        assert_eq!(half(&control, 0x28 + 6 + 4 * gpc2), 2379);
        assert_eq!(half(&control, 0x28 + 6 + 4 * mclk), 715);
    }

    use crate::rmapi::nvml_ctrl as shared_tables;
    #[rustfmt::skip]
    let shared: [(u32, usize, fn(&mut [u8]) -> nv_rs_abi::NvStatus); 5] = [
        (CMD_CLK_DOMAINS_GET_INFO, 10800, shared_tables::clk_domains_info),
        (CMD_PERF_PSTATES_GET_INFO, 14988, shared_tables::perf_pstates_info),
        (CMD_PERF_PSTATES_GET_STATUS, 19724, shared_tables::perf_pstates_status),
        (CMD_PERF_VPSTATES_GET_INFO, 67396, shared_tables::perf_vpstates_info),
        (CMD_PERF_VPSTATES_GET_CONTROL, 34720, shared_tables::perf_vpstates_control),
    ];
    for (boot0, pci) in [(0x1400_00a1, 0x1db5_10de), (0x1320_00a1, 0x1b06_10de)] {
        let mut other = Gp100Subdevice::with_chip(boot0, pci);
        for &(cmd, len, expected) in &shared {
            let mut want = std::vec![0u8; len];
            assert_eq!(expected(&mut want), status::OK);
            assert!(
                read(&mut other, cmd, len, false) == want,
                "{boot0:#x} {cmd:#x}"
            );
        }
    }
}

/// `0x208001a4` on a Tesla P100 PCIe 16 GB: stock 580.178.04 prints "GPU Part Number
/// 15F8-892-A1", the chip SKU "892" being the VBIOS BIT `'i'` string at +0x30 [O]. Read through
/// the PROM window; a blank or unreadable field gives no SKU. Every other chip, and a P100
/// without a SKU, keeps "<device>-896-A1".
#[test]
fn gp100_part_number_takes_the_chip_sku_from_the_vbios() {
    // A PROM image with a BIT header at 0x100 and one `'i'` v2 token whose data is at 0x200.
    let mut rom = std::vec![0u8; 0x1000];
    rom[0x100..0x106].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0]);
    rom[0x108..0x10b].copy_from_slice(&[12, 6, 1]);
    rom[0x10c..0x112].copy_from_slice(&[b'i', 2, 0x3c, 0, 0x00, 0x02]);
    rom[0x230..0x23c].copy_from_slice(b"892\0\0\0\0\0\0\0\0\0");
    let read = |rom: &[u8]| {
        crate::rmapi::nvml_ctrl::read_prom_chip_sku(|addr: u64| {
            let off = (addr - 0x30_0000) as usize;
            rom.get(off..off + 4)
                .map_or(0xbadf_1100, |w| u32::from_le_bytes(w.try_into().unwrap()))
        })
    };
    assert_eq!(read(&rom), Some(*b"892\0"));
    let mut blank = rom.clone();
    blank[0x230..0x233].fill(0xff);
    assert_eq!(read(&blank), None);
    let mut short = rom.clone();
    short[0x10e] = 0x32;
    assert_eq!(read(&short), None);
    let mut v1 = rom.clone();
    v1[0x10d] = 1;
    assert_eq!(read(&v1), None);
    assert_eq!(read(&[]), None);
    // A short version-2 `'i'` token before the full one is passed over.
    let mut two = rom.clone();
    two[0x10a] = 2;
    two[0x10c..0x112].copy_from_slice(&[b'i', 2, 0x20, 0, 0x00, 0x03]);
    two[0x112..0x118].copy_from_slice(&[b'i', 2, 0x3c, 0, 0x00, 0x02]);
    assert_eq!(read(&two), Some(*b"892\0"));
    // 8-byte tokens: a field that ends on the last PROM byte is read, one byte further is not.
    let mut end = std::vec![0u8; 0x10_0000];
    end[0x100..0x106].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0]);
    end[0x108..0x10b].copy_from_slice(&[12, 8, 1]);
    end[0x10c..0x114].copy_from_slice(&[b'i', 2, 0x33, 0, 0xcd, 0xff, 0x0f, 0]);
    end[0xf_fffd..].copy_from_slice(b"892");
    assert_eq!(read(&end), Some(*b"892\0"));
    end[0x110] = 0xce;
    assert_eq!(read(&end), None);

    let part = |sub: &mut Gp100Subdevice| {
        let mut params = std::vec![0u8; 16];
        assert_eq!(sub.control(CMD_GPU_GET_PART_NUMBER, &mut params), 0);
        params
    };
    let answer = |device: u32, sku: &[u8; 4]| {
        let mut want = std::vec![0u8; 16];
        want[0..4].copy_from_slice(&device.to_le_bytes());
        want[4..8].copy_from_slice(sku);
        want[8] = 0xa;
        want[12] = 1;
        want
    };
    let mut p100 = Gp100Subdevice::new();
    p100.facts().vbios_chip_sku = read(&rom).unwrap();
    assert_eq!(part(&mut p100), answer(0x15f8, b"892\0"));
    let mut unread = Gp100Subdevice::new();
    assert_eq!(part(&mut unread), answer(0x15f8, b"896\0"), "SKU not read");
    // Another P100 board, GV100 and GP102 keep the GV100 SKU, even with a SKU set.
    for (boot0, pci) in [
        (0x1300_00a1, 0x15f7_10de),
        (0x1400_00a1, 0x1db5_10de),
        (0x1320_00a1, 0x1b06_10de),
    ] {
        let mut other = Gp100Subdevice::with_chip(boot0, pci);
        other.facts().vbios_chip_sku = *b"892\0";
        assert_eq!(part(&mut other), answer(pci >> 16, b"896\0"), "{pci:#x}");
    }
}

/// GP100: stock 580.178.04 shows "GPU Max Operating Temp", "Memory Max Operating Temp" and
/// "Memory Current Temp" N/A on a Tesla P100 [O]. The thermal policy controls (0x2080852a,
/// 0x2080852c) are not supported and the channel info (0x2080853a) lists GPU_AVG and GPU_MAX
/// only. GV100 keeps its tables and its memory channel.
#[test]
fn gp100_thermal_has_no_policy_and_no_memory_channel_gv100_unchanged() {
    let mut p100 = Gp100Subdevice::new();
    let mut v100 = Gp100Subdevice::with_chip(0x1400_00a1, 0x1db5_10de);
    for (cmd, size) in [(0x2080_852a, 1784), (0x2080_852c, 1440)] {
        let mut params = std::vec![0u8; size];
        assert_eq!(p100.control(cmd, &mut params), status::NOT_SUPPORTED.0);
        let mut params = std::vec![0u8; size];
        assert_eq!(v100.control(cmd, &mut params), status::OK.0, "{cmd:#x}");
    }
    let mut params = std::vec![0u8; 1456];
    assert_eq!(p100.control(0x2080_853a, &mut params), status::OK.0);
    assert_eq!(word(&params, 0x004), 0x3, "GPU_AVG and GPU_MAX only");
    assert_eq!(params[0x027], 0xff, "no memory primary channel");
    assert_eq!((word(&params, 0x030), word(&params, 0x05c)), (0x1, 0x101));
    assert!(params[0x500..0x528].iter().all(|&b| b == 0));
    let mut params = std::vec![0u8; 1456];
    assert_eq!(v100.control(0x2080_853a, &mut params), status::OK.0);
    assert_eq!(word(&params, 0x004), 0x1000_0003);
    assert_eq!(params[0x027], 0x1c);
}

mod pr10_tests {
    extern crate alloc;
    use super::*;
    use crate::rmapi::channel::{
        ContextBuffer, Engine, Instance, KernelIds, NoEngine, PageDir, Phase, RamfcPolicy,
        RunlistOwner, CONTEXT_BUFFERS, RUNQUEUES,
    };
    use crate::rmapi::ctrl_ext10;
    use crate::rmapi::memory::{
        self, Backing, MappingContext, NoOs, OsMemory, OsToken, VideoRegion,
    };
    use alloc::vec;

    #[test]
    fn map_memory_dma_fixed_va_of_two_clients_on_gsp_without_registered_roots() {
        let mut node = shared_dir_node(1, true);
        let mut engine = TestEngine::active();
        let va = 0x2_0000_0000;
        assert!(node.gpus.facts_mut(0xb300).is_some_and(|f| f.uses_gsp_rm()));
        assert_eq!(
            shared_dir_map_with(&mut node, 21, 0, Some(va), None, &mut engine),
            (0, va)
        );
        assert_eq!(engine.vram_maps.len(), 1);
        assert_eq!((engine.vram_maps[0].1, engine.vram_maps[0].2), (0, va));
        assert_eq!(
            shared_dir_map_with(&mut node, 22, 0, Some(va), None, &mut engine).0,
            status::INVALID_ARGUMENT.0
        );
        assert_eq!(engine.vram_maps.len(), 1);
    }

    #[test]
    fn map_memory_dma_fixed_va_of_two_clients_on_gsp_keeps_working() {
        let mut node = shared_dir_node(1, true);
        let mut engine = TestEngine::active();
        let va = 0x2_0000_0000;
        assert!(node.gpus.facts_mut(0xb300).is_some_and(|f| f.uses_gsp_rm()));
        for (file, pdb) in [(21, 0x3000_0000), (22, 0x4000_0000)] {
            assert_eq!(
                shared_dir_map_with(&mut node, file, 0, Some(va), Some(pdb), &mut engine),
                (0, va)
            );
            let write = engine.vram_maps.last().unwrap();
            assert_eq!((write.1, write.2), (pdb, va));
        }
        assert_eq!(engine.vram_maps.len(), 2);
    }

    mod mem_mapper_tests {
        include!("mem_mapper_tests.rs");
    }

    #[derive(Debug, PartialEq, Eq)]
    enum DmaCleanupEvent {
        Unmap(u32, u64, u64, u64, u64),
        Free(OsToken),
    }

    type DmaCleanupLog = std::rc::Rc<std::cell::RefCell<Vec<DmaCleanupEvent>>>;

    #[derive(Default)]
    struct TestOs {
        dma_cleanup_log: Option<DmaCleanupLog>,
        next_token: u64,
        freed_pages: Vec<OsToken>,
        retained_shared: Vec<OsToken>,
        released_shared: Vec<OsToken>,
        user_maps: Vec<(OsToken, u32)>,
        user_unmaps: Vec<(OsToken, u64)>,
        fail_retain_shared: bool,
        fail_user_map: bool,
        fail_match_offset: bool,
        fail_add_context: bool,
        ctl_fds: Vec<(i32, u64)>,
        caps_enabled: bool,
        cap_fds: Vec<(i32, u32)>,
        acquired_caps: Vec<(u32, i32, u64)>,
        released_caps: Vec<u64>,
    }

    impl OsMemory for TestOs {
        fn alloc_pages(
            &mut self,
            _: u32,
            _: u64,
            _: u64,
            _: bool,
            _: u32,
            _: i32,
        ) -> Result<OsToken, nv_rs_abi::NvStatus> {
            self.next_token += 1;
            Ok(0x1000_0000 + self.next_token)
        }
        fn free_pages(&mut self, _: u32, pages: OsToken, _: u64, _: bool, _: u32) {
            self.freed_pages.push(pages);
            if let Some(log) = &self.dma_cleanup_log {
                log.borrow_mut().push(DmaCleanupEvent::Free(pages));
            }
        }
        fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), nv_rs_abi::NvStatus> {
            Ok(())
        }
        fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
        fn user_map(
            &mut self,
            pages: OsToken,
            _: u64,
            _: u32,
            _: u64,
            protection: u32,
        ) -> Result<u64, nv_rs_abi::NvStatus> {
            if self.fail_user_map {
                return Err(status::NO_MEMORY);
            }
            self.user_maps.push((pages, protection));
            Ok(0x7f00_0000_0000 + (self.user_maps.len() as u64) * 0x10000)
        }
        fn user_unmap(&mut self, pages: OsToken, addr: u64) {
            self.user_unmaps.push((pages, addr));
        }
        fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
            if self.fail_match_offset {
                None
            } else {
                Some(0)
            }
        }
        fn add_context(&mut self, _: &MappingContext) -> nv_rs_abi::NvStatus {
            if self.fail_add_context {
                status::INSUFFICIENT_RESOURCES
            } else {
                status::OK
            }
        }
        fn lock_user_pages(
            &mut self,
            _: u64,
            _: u64,
            _: bool,
        ) -> Result<OsToken, nv_rs_abi::NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
        fn lookup_user_io(&mut self, _: u64, _: u64) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn register_user_pages(
            &mut self,
            _: u32,
            lock: OsToken,
            _: u64,
            _: bool,
        ) -> Result<OsToken, nv_rs_abi::NvStatus> {
            Ok(lock)
        }
        fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
        fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> nv_rs_abi::NvStatus {
            status::OK
        }
        fn flush_gpu_cache(&mut self, _: u32) {}
        fn map_video(
            &mut self,
            _: u32,
            _: u64,
            _: u64,
            _: i32,
        ) -> Result<u64, nv_rs_abi::NvStatus> {
            Ok(0x7f10_0000_0000)
        }
        fn unmap_video(&mut self, _: u32, _: u64) {}
        fn retain_shared_pages(&mut self, pages: OsToken) -> nv_rs_abi::NvStatus {
            if self.fail_retain_shared {
                return status::INSUFFICIENT_RESOURCES;
            }
            self.retained_shared.push(pages);
            status::OK
        }
        fn release_shared_pages(&mut self, pages: OsToken) {
            self.released_shared.push(pages);
        }
        fn ctl_fd_owner(&self, fd: i32) -> Option<u64> {
            self.ctl_fds
                .iter()
                .find(|&&(f, _)| f == fd)
                .map(|&(_, owner)| owner)
        }
        fn acquire_cap(&mut self, minor: u32, fd: i32) -> Result<u64, nv_rs_abi::NvStatus> {
            if !matches!(
                minor,
                memory::CAP_MINOR_MIG_CONFIG | memory::CAP_MINOR_MIG_MONITOR
            ) {
                return Err(status::INVALID_ARGUMENT);
            }
            if !self.caps_enabled {
                return Err(status::NOT_SUPPORTED);
            }
            if fd < 0 {
                return Err(status::INSUFFICIENT_PERMISSIONS);
            }
            if !self.cap_fds.iter().any(|&(f, m)| f == fd && m == minor) {
                return Err(status::INSUFFICIENT_PERMISSIONS);
            }
            self.next_token += 1;
            let token = 0xc600_0000 + self.next_token;
            self.acquired_caps.push((minor, fd, token));
            Ok(token)
        }
        fn release_cap(&mut self, token: u64) {
            self.released_caps.push(token);
        }
    }

    #[derive(Default)]
    struct TestEngine {
        dma_cleanup_log: Option<DmaCleanupLog>,
        vram_maps: Vec<(u32, u64, u64, u64, u8, bool, bool)>,
        sysmem_maps: Vec<(u32, u64, u64, u64, u8, bool, bool)>,
        unmaps: Vec<(u32, u64, u64, u64)>,
        scrub_kinds: Vec<(u32, u64, u64, u8)>,
        async_scrubs: Vec<(u32, u64, u64)>,
        rusd_backing: Option<(u32, u64)>,
        rusd_polls: Vec<(u32, u64)>,
        fail_rusd_poll: bool,
        fail_unmap: bool,
        fail_map_unconfirmed: bool,
        fail_map_before_write: bool,
        fail_map_touched_confirmed: bool,
        fail_vram_map_after: Option<usize>,
        last_unconfirmed: bool,
        last_touched_ptes: bool,
        clear_unconfirmed_on_unmap: bool,
        reject_compressible_scrub: bool,
        fail_all_scrub: bool,
        space_active: bool,
        allow_channel_alloc: bool,
        defer_dma_commit: bool,
        retired_space_ids: Vec<u64>,
        confirmed_retired_spaces: Vec<(u32, u64, u64)>,
        unmap_space_ids: Vec<(u32, u64, u64, u64, u64)>,
        unmap_sparse_log: Vec<(u32, u64, u64, u64, bool)>,
        map_sparse_log: Vec<bool>,
        bar1_quarantined: Vec<(u32, u64, u64)>,
        bar1_can_retire: bool,
        disp_bind_status: Option<nv_rs_abi::NvStatus>,
        disp_bind_calls: Vec<(u32, u32, u32, u32)>,
        /// Values stored at the instance block's address limit (0x208).
        address_limits: Vec<u64>,
    }

    impl TestEngine {
        fn active() -> Self {
            Self {
                space_active: true,
                ..Self::default()
            }
        }
    }

    impl Engine for TestEngine {
        fn present(&self, _: u32) -> bool {
            self.space_active
        }
        fn kernel_ids(&mut self, _: u32) -> KernelIds {
            KernelIds {
                channel_blocks: 0,
                groups: 0,
                channels: if self.allow_channel_alloc { 0x1000 } else { 0 },
            }
        }
        fn engine_runlist(&mut self, _: u32, _: u32) -> Option<u32> {
            self.allow_channel_alloc.then_some(0)
        }
        fn default_page_dir(&mut self, _: u32) -> Option<u64> {
            self.allow_channel_alloc.then_some(0x7_fdf6_4000)
        }
        fn ramfc_policy(&mut self, _: u32) -> RamfcPolicy {
            RamfcPolicy {
                flag_3f9: false,
                engine_mode_84c: None,
                subdevice: 0,
            }
        }
        fn timestamp(&mut self, _: u32) -> [u32; 2] {
            [0, 0]
        }
        fn dummy_page(&mut self, _: u32) -> Option<u64> {
            None
        }
        fn method_buffers_alloc(
            &mut self,
            _: u32,
            _: u32,
        ) -> Result<[u64; RUNQUEUES], nv_rs_abi::NvStatus> {
            if self.allow_channel_alloc {
                Ok([0x204_1000, 0x204_9000])
            } else {
                Err(status::NOT_SUPPORTED)
            }
        }
        fn method_buffers_free(&mut self, _: u32, _: u32) {}
        fn instance_alloc(&mut self, _: u32, _: u32) -> Result<Instance, nv_rs_abi::NvStatus> {
            if self.allow_channel_alloc {
                Ok(Instance {
                    address: 0x7_fdb9_6000,
                    aperture: crate::mmu::ramin::Aperture::Video,
                })
            } else {
                Err(status::NOT_SUPPORTED)
            }
        }
        fn instance_free(&mut self, _: u32, _: u32, _: Instance) {}
        fn instance_begin(&mut self, _: u32, _: Instance, _: Phase) -> nv_rs_abi::NvStatus {
            if self.allow_channel_alloc {
                status::OK
            } else {
                status::NOT_SUPPORTED
            }
        }
        fn instance_end(&mut self, _: u32, _: Instance, _: Phase) {}
        fn instance_flush(&mut self, _: u32, _: Instance) {}
        fn instance_write64(
            &mut self,
            _: u32,
            _: Instance,
            offset: u32,
            value: u64,
        ) -> nv_rs_abi::NvStatus {
            if self.allow_channel_alloc {
                if offset == crate::rmapi::channel_image::RAMIN_ADR_LIMIT_LO {
                    self.address_limits.push(value);
                }
                status::OK
            } else {
                status::NOT_SUPPORTED
            }
        }
        fn instance_zero(&mut self, _: u32, _: Instance, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            if self.allow_channel_alloc {
                status::OK
            } else {
                status::NOT_SUPPORTED
            }
        }
        fn instance_write(&mut self, _: u32, _: Instance, _: &[(u32, u32)]) -> nv_rs_abi::NvStatus {
            if self.allow_channel_alloc {
                status::OK
            } else {
                status::NOT_SUPPORTED
            }
        }
        fn instance_modify(
            &mut self,
            _: u32,
            _: Instance,
            _: u32,
            _: u32,
            _: u32,
        ) -> nv_rs_abi::NvStatus {
            if self.allow_channel_alloc {
                status::OK
            } else {
                status::NOT_SUPPORTED
            }
        }
        fn userd_clear(&mut self, _: u32, _: u64, _: u32) -> nv_rs_abi::NvStatus {
            if self.allow_channel_alloc {
                status::OK
            } else {
                status::NOT_SUPPORTED
            }
        }
        fn bind(&mut self, _: u32, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn enable(&mut self, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn disable(&mut self, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn channel_idle(&mut self, _: u32, _: u32) {}
        fn unbind(&mut self, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn channel_status(&mut self, _: u32, _: u32) -> u32 {
            0
        }
        fn bus_flush(&mut self, _: u32) {}
        fn runlist_flush(&mut self, _: u32) {}
        fn runlist_begin(&mut self, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn runlist_group(&mut self, _: u32, _: [u32; 4]) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn runlist_channel(&mut self, _: u32, _: [u32; 4]) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn runlist_submit(&mut self, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn timeslice_fields(&mut self, _: u32, _: u64) -> Result<(u8, u8), nv_rs_abi::NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn set_timeslice(&mut self, _: u32, _: Option<u32>, _: u32, _: u64) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn preempt_group(
            &mut self,
            _: u32,
            _: u32,
            _: bool,
            _: Option<u32>,
        ) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn gr_object_alloc(
            &mut self,
            _: u32,
            _: &crate::rmapi::channel::GrObject,
        ) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn gr_object_free(&mut self, _: u32, _: &crate::rmapi::channel::GrObject) {}
        fn gr_context_buffers(
            &mut self,
            _: u32,
            _: u32,
            _: &mut [ContextBuffer; CONTEXT_BUFFERS],
        ) -> Result<usize, nv_rs_abi::NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn scrub_video_memory_for_kind(
            &mut self,
            gpu: u32,
            offset: u64,
            bytes: u64,
            pte_kind: u8,
            _: &dyn RunlistOwner,
        ) -> nv_rs_abi::NvStatus {
            self.scrub_kinds.push((gpu, offset, bytes, pte_kind));
            if self.fail_all_scrub {
                return status::TIMEOUT;
            }
            if self.reject_compressible_scrub && matches!(pte_kind, 0x08..=0x0e) {
                return status::NOT_SUPPORTED;
            }
            status::OK
        }
        fn async_scrub_video_memory(&mut self, gpu: u32, offset: u64, bytes: u64) {
            self.async_scrubs.push((gpu, offset, bytes));
        }
        fn retry_bar1_pending_unmaps(&mut self, gpu: u32) {
            if self.bar1_can_retire {
                self.bar1_quarantined.retain(|&(g, _, _)| g != gpu);
            }
        }
        fn has_bar1_pinned_vram(&self, gpu: u32) -> bool {
            self.bar1_quarantined.iter().any(|&(g, _, _)| g == gpu)
        }
        fn visit_bar1_pinned_vram(
            &self,
            gpu: u32,
            visit: &mut dyn FnMut(u64, u64) -> bool,
        ) -> bool {
            for &(g, base, bytes) in &self.bar1_quarantined {
                if g == gpu && !visit(base, bytes) {
                    return false;
                }
            }
            true
        }
        fn map_space_sysmem_with_flags(
            &mut self,
            gpu: u32,
            pdb_phys: u64,
            va: u64,
            os_token: u64,
            _: u64,
            _: u64,
            pte_kind: u8,
            read_only: bool,
            volatile: bool,
            restore_sparse: bool,
        ) -> nv_rs_abi::NvStatus {
            self.map_sparse_log.push(restore_sparse);
            if self.fail_map_before_write {
                self.last_unconfirmed = false;
                self.last_touched_ptes = false;
                return status::NO_MEMORY;
            }
            if self.fail_map_touched_confirmed {
                self.last_unconfirmed = false;
                self.last_touched_ptes = true;
                return status::NO_MEMORY;
            }
            if self.fail_map_unconfirmed {
                self.last_unconfirmed = true;
                self.last_touched_ptes = true;
                return status::TIMEOUT;
            }
            self.sysmem_maps
                .push((gpu, pdb_phys, va, os_token, pte_kind, read_only, volatile));
            status::OK
        }
        fn map_space_vram_with_flags(
            &mut self,
            gpu: u32,
            pdb_phys: u64,
            va: u64,
            vram_phys: u64,
            _: u64,
            pte_kind: u8,
            read_only: bool,
            volatile: bool,
            restore_sparse: bool,
        ) -> nv_rs_abi::NvStatus {
            self.map_sparse_log.push(restore_sparse);
            if let Some(remaining) = self.fail_vram_map_after.as_mut() {
                if *remaining == 0 {
                    self.last_unconfirmed = self.fail_map_unconfirmed;
                    self.last_touched_ptes =
                        self.fail_map_unconfirmed || self.fail_map_touched_confirmed;
                    return if self.fail_map_before_write {
                        status::NO_MEMORY
                    } else {
                        status::TIMEOUT
                    };
                }
                *remaining -= 1;
            } else if self.fail_map_before_write {
                self.last_unconfirmed = false;
                self.last_touched_ptes = false;
                return status::NO_MEMORY;
            } else if self.fail_map_touched_confirmed {
                self.last_unconfirmed = false;
                self.last_touched_ptes = true;
                return status::NO_MEMORY;
            } else if self.fail_map_unconfirmed {
                self.last_unconfirmed = true;
                self.last_touched_ptes = true;
                return status::TIMEOUT;
            }
            self.vram_maps
                .push((gpu, pdb_phys, va, vram_phys, pte_kind, read_only, volatile));
            status::OK
        }
        fn unmap_default_vram_checked(
            &mut self,
            gpu: u32,
            va: u64,
            size: u64,
            restore_sparse: bool,
        ) -> nv_rs_abi::NvStatus {
            if self.clear_unconfirmed_on_unmap {
                self.last_unconfirmed = false;
            }
            if self.fail_unmap {
                return status::TIMEOUT;
            }
            self.unmaps.push((gpu, 0, va, size));
            self.unmap_sparse_log
                .push((gpu, 0, va, size, restore_sparse));
            status::OK
        }
        fn defers_dma_map_commit(&self, _: u32) -> bool {
            self.defer_dma_commit
        }
        fn bind_display_context_dma(
            &mut self,
            gpu: u32,
            client: u32,
            channel: u32,
            ctx_dma: u32,
        ) -> nv_rs_abi::NvStatus {
            self.disp_bind_calls.push((gpu, client, channel, ctx_dma));
            self.disp_bind_status.unwrap_or(status::NOT_SUPPORTED)
        }
        fn unmap_space(
            &mut self,
            gpu: u32,
            pdb_phys: u64,
            va: u64,
            size: u64,
        ) -> nv_rs_abi::NvStatus {
            if self.clear_unconfirmed_on_unmap {
                self.last_unconfirmed = false;
            }
            if self.fail_unmap {
                return status::TIMEOUT;
            }
            self.unmaps.push((gpu, pdb_phys, va, size));
            status::OK
        }
        fn unmap_space_checked(
            &mut self,
            gpu: u32,
            pdb_phys: u64,
            space_id: u64,
            va: u64,
            size: u64,
            restore_sparse: bool,
        ) -> nv_rs_abi::NvStatus {
            if space_id != 0 && self.retired_space_ids.contains(&space_id) {
                return status::NOT_SUPPORTED;
            }
            let st = self.unmap_space(gpu, pdb_phys, va, size);
            if st == status::OK {
                if let Some(log) = &self.dma_cleanup_log {
                    log.borrow_mut()
                        .push(DmaCleanupEvent::Unmap(gpu, pdb_phys, space_id, va, size));
                }
                self.unmap_space_ids
                    .push((gpu, pdb_phys, space_id, va, size));
                self.unmap_sparse_log
                    .push((gpu, pdb_phys, va, size, restore_sparse));
            }
            st
        }
        fn clear_last_map_unconfirmed(&mut self, _: u32) {
            self.last_unconfirmed = false;
            self.last_touched_ptes = false;
        }
        fn take_last_map_unconfirmed(&mut self, _: u32) -> bool {
            let v = self.last_unconfirmed;
            self.last_unconfirmed = false;
            v
        }
        fn take_last_map_touched_ptes(&mut self, _: u32) -> bool {
            let v = self.last_touched_ptes;
            self.last_touched_ptes = false;
            v
        }
        fn request_user_shared_data_poll(&mut self, gpu: u32, mask: u64) -> nv_rs_abi::NvStatus {
            if self.fail_rusd_poll {
                return status::TIMEOUT;
            }
            self.rusd_polls.push((gpu, mask));
            status::OK
        }
        fn user_shared_data_backing(&self, gpu: u32) -> Option<u64> {
            self.rusd_backing
                .and_then(|(g, tok)| (g == gpu).then_some(tok))
        }
        fn address_space_active(&self, _: u32) -> bool {
            self.space_active
        }
        fn space_active(&self, _: u32, _: u64, space_id: u64) -> bool {
            self.space_active && !(space_id != 0 && self.retired_space_ids.contains(&space_id))
        }
        fn space_retired(&self, gpu: u32, pdb_phys: u64, space_id: u64) -> bool {
            self.confirmed_retired_spaces
                .contains(&(gpu, pdb_phys, space_id))
        }
    }

    fn ga106(minor: u32, gpu_id: u32) -> Gpu {
        let mut g = v100(minor);
        g.card.gpu_id = gpu_id;
        g.card.pci_info.bus = minor as u8;
        let mut facts = GpuFacts::new(0x1760_00a1, 0x2504_10de, 0x10de_1537, 0xa1);
        facts.bars = Some(PciBars {
            bar0: 0xde00_0000,
            bar0_size: 0x100_0000,
            bar1: 0x40_0000_0000,
            bar1_size: 0x3_0000_0000,
            bar2: 0x43_0000_0000,
            bar2_size: 0x200_0000,
        });
        facts.video = Some(VideoRegion {
            base: 0x1000_0000,
            last: 0x1_0fff_ffff,
        });
        facts.vram_total_bytes = 0x3_0000_0000;
        g.facts = Some(facts);
        g
    }

    fn run_escape(
        node: &mut Node,
        os: &mut dyn OsMemory,
        eng: &mut dyn Engine,
        who: Caller,
        escape: u32,
        top: &mut [u8],
        params: &mut [u8],
    ) -> u32 {
        let mut writes = UserWrites::default();
        let call = Call {
            caller: who,
            escape,
            control_node: escape != escape::RM_ALLOC_MEMORY,
        };
        assert_eq!(
            node.execute_full(os, eng, &call, top, params, &mut [], &mut writes),
            0
        );
        let st_off = crate::rmapi::node::status_offset(escape, top.len()).unwrap();
        word(top, st_off)
    }

    fn alloc_with(
        node: &mut Node,
        os: &mut dyn OsMemory,
        eng: &mut dyn Engine,
        who: Caller,
        root_h: u32,
        parent: u32,
        handle: u32,
        class: u32,
        params: &mut [u8],
    ) -> u32 {
        let mut top = [0u8; 0x30];
        top[0..4].copy_from_slice(&root_h.to_le_bytes());
        top[4..8].copy_from_slice(&parent.to_le_bytes());
        top[8..12].copy_from_slice(&handle.to_le_bytes());
        top[12..16].copy_from_slice(&class.to_le_bytes());
        if !params.is_empty() {
            top[16..24].copy_from_slice(&0x7ffe_1000u64.to_le_bytes());
        }
        run_escape(node, os, eng, who, escape::RM_ALLOC, &mut top, params)
    }

    #[test]
    fn ga106_fb_topology_and_gsp_static_info_names_and_short_name() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1060u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(1, false, 1);
        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);
        let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        let run_ctrl = |node: &mut Node, cmd: u32, params: &mut [u8]| -> u32 {
            let mut req = [0u8; 32];
            req[0..4].copy_from_slice(&cl.to_le_bytes());
            req[4..8].copy_from_slice(&sub.to_le_bytes());
            req[8..12].copy_from_slice(&cmd.to_le_bytes());
            req[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
            req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
            let mut writes = UserWrites::default();
            let call = Call {
                caller: who,
                escape: escape::RM_CONTROL,
                control_node: true,
            };
            assert_eq!(
                node.execute_full(
                    &mut NoOs,
                    &mut NoEngine,
                    &call,
                    &mut req,
                    params,
                    &mut [],
                    &mut writes,
                ),
                0
            );
            word(&req, 28)
        };

        // Without fb_topology, GA106 topology indices (including LTS_COUNT 0x23) return NOT_SUPPORTED.
        let mut fb = [0u8; 1028];
        fb[0..4].copy_from_slice(&1u32.to_le_bytes());
        fb[4..8].copy_from_slice(&0x0bu32.to_le_bytes()); // BUS_WIDTH
        assert_eq!(
            run_ctrl(&mut node, CMD_FB_INFO_V2, &mut fb),
            status::NOT_SUPPORTED.0
        );
        let mut fb_lts = [0u8; 1028];
        fb_lts[0..4].copy_from_slice(&1u32.to_le_bytes());
        fb_lts[4..8].copy_from_slice(&0x23u32.to_le_bytes()); // LTS_COUNT
        assert_eq!(
            run_ctrl(&mut node, CMD_FB_INFO_V2, &mut fb_lts),
            status::NOT_SUPPORTED.0
        );

        // Default GA106 short name falls back to "GA106".
        let mut short = [0u8; 64];
        assert_eq!(
            run_ctrl(&mut node, CMD_GPU_SHORT_NAME_STRING, &mut short),
            0
        );
        assert!(short.starts_with(b"GA106\0"));

        // Populate GSP static info, extended short name, and board-specific FB topology.
        let mut name = [0u8; 64];
        name[..24].copy_from_slice(b"NVIDIA GeForce RTX 3060\0");
        node.set_gpu_gsp_static_info_by_id(gpu_id, [0xab; 16], name);
        let mut short_in = [0u8; 64];
        short_in[..9].copy_from_slice(b"GA106-300");
        node.set_gpu_gsp_extended_info_by_id(gpu_id, short_in, 0x02);
        node.gpus.facts_mut(gpu_id).unwrap().fb_topology = Some(FbTopology {
            bus_width: 192,
            ram_type: 16,
            fbp_count: 3,
            fbp_mask: 0x7,
            ltc_count: 6,
            ltc_mask: 0x3f,
            lts_count: 24,
            l2_size: 3 * 1024 * 1024,
            bank_swizzle_alignment: Some(0x1000),
        });

        let mut name_out = [0u8; 132];
        assert_eq!(run_ctrl(&mut node, CMD_GPU_NAME_STRING, &mut name_out), 0);
        assert!(name_out[4..].starts_with(b"NVIDIA GeForce RTX 3060\0"));

        let mut short_out = [0u8; 64];
        assert_eq!(
            run_ctrl(&mut node, CMD_GPU_SHORT_NAME_STRING, &mut short_out),
            0
        );
        assert!(short_out.starts_with(b"GA106-300\0"));

        let mut fb2 = [0u8; 1028];
        fb2[0..4].copy_from_slice(&5u32.to_le_bytes());
        fb2[4..8].copy_from_slice(&0x0bu32.to_le_bytes()); // BUS_WIDTH
        fb2[12..16].copy_from_slice(&0x06u32.to_le_bytes()); // BANK_SWIZZLE_ALIGNMENT
        fb2[20..24].copy_from_slice(&0x1bu32.to_le_bytes()); // L2_SIZE
        fb2[28..32].copy_from_slice(&0x2bu32.to_le_bytes()); // LTC_MASK
        fb2[36..40].copy_from_slice(&0x23u32.to_le_bytes()); // LTS_COUNT
        assert_eq!(run_ctrl(&mut node, CMD_FB_INFO_V2, &mut fb2), 0);
        assert_eq!(word(&fb2, 8), 192);
        assert_eq!(word(&fb2, 16), 0x1000);
        assert_eq!(word(&fb2, 24), 3 * 1024 * 1024);
        assert_eq!(word(&fb2, 32), 0x3f);
        assert_eq!(word(&fb2, 40), 24);
    }

    #[test]
    fn split_vas_pdb_dma_map_unmap_pending_cleanup_and_async_scrub() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1061u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(10, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);

        // Allocate explicit 0x90f1 VA space and verify explicit VAS requires PDB when device default has PDB.
        let mut vas_p = [0u8; 56];
        vas_p[8..16].copy_from_slice(&0x0000_0100_0000_0000u64.to_le_bytes());
        vas_p[40..48].copy_from_slice(&0x0000_0000_0010_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev, 0x9001, 0x90f1, &mut vas_p),
            0
        );
        let dev_pdb = PageDir {
            address: 0x2000_0000,
            entries: 512,
            sysmem: false,
        };
        assert_eq!(
            node.classes
                .set_device_default_directory(cl, dev, Some(dev_pdb)),
            status::OK
        );
        assert_eq!(
            node.classes.device_default_directory(cl, dev),
            Some(dev_pdb)
        );
        assert_eq!(
            node.classes
                .resolve_space_page_dir_checked_with_gpu(cl, 0x9001, dev, 0),
            Err(status::OBJECT_NOT_FOUND)
        );

        // Set SplitVAS PDB and verify it synchronizes to duplicated 0x90f1 alias.
        let vas_pdb = PageDir {
            address: 0x3000_0000,
            entries: 512,
            sysmem: false,
        };
        let mut dup_top = [0u8; 28];
        dup_top[0..4].copy_from_slice(&cl.to_le_bytes());
        dup_top[4..8].copy_from_slice(&dev.to_le_bytes());
        dup_top[8..12].copy_from_slice(&0x9002u32.to_le_bytes());
        dup_top[12..16].copy_from_slice(&cl.to_le_bytes());
        dup_top[16..20].copy_from_slice(&0x9001u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_DUP_OBJECT,
                &mut dup_top,
                &mut []
            ),
            0
        );
        assert_eq!(
            node.classes
                .set_split_vas_directory(cl, 0x9001, Some(vas_pdb)),
            status::OK
        );
        assert_eq!(node.classes.space_directory(cl, 0x9002), Some(vas_pdb));

        // 0x50a0 virtual allocation allows ONLY the fixed, non-sparse top-of-40-bit guard page
        // 0xff_ffff_0000 while keeping [0xf0_0000_0000, 0xff_ffff_ffff] reserved for ordinary
        // allocations, sparse reservations, and DMA maps.
        let mut sparse_guard_p = [0u8; memory::PARAMS];
        sparse_guard_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        sparse_guard_p[8..12].copy_from_slice(
            &(memory::FLAG_VIRTUAL | memory::FLAG_FIXED | memory::FLAG_SPARSE).to_le_bytes(),
        );
        sparse_guard_p[64..72].copy_from_slice(&0x1000u64.to_le_bytes());
        sparse_guard_p[80..88].copy_from_slice(&0x0000_00ff_ffff_0000u64.to_le_bytes());
        sparse_guard_p[108..112].copy_from_slice(&0x9001u32.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x50a0,
                memory::CLASS_VIRTUAL,
                &mut sparse_guard_p,
            ),
            status::INSUFFICIENT_RESOURCES.0
        );
        let mut guard_p = [0u8; memory::PARAMS];
        guard_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        guard_p[8..12].copy_from_slice(&(memory::FLAG_VIRTUAL | memory::FLAG_FIXED).to_le_bytes());
        guard_p[64..72].copy_from_slice(&0x1000u64.to_le_bytes());
        guard_p[80..88].copy_from_slice(&0x0000_00ff_ffff_0000u64.to_le_bytes());
        guard_p[108..112].copy_from_slice(&0x9001u32.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x50a1,
                memory::CLASS_VIRTUAL,
                &mut guard_p,
            ),
            0
        );
        match node.classes.memory.find(cl, 0x50a1).unwrap().backing {
            Backing::Virtual {
                range: Some(ext), ..
            } => {
                assert_eq!(ext.base, 0x0000_00ff_ffff_0000);
                assert_eq!(ext.last, 0x0000_00ff_ffff_ffff);
            }
            other => panic!("expected fixed guard-page Virtual range, got {other:?}"),
        }
        // R3-T3: ordinary allocations cannot land in [0xff_0000_0000, 0xff_ffff_0000).
        let mut bad_fixed = [0u8; memory::PARAMS];
        bad_fixed[0..4].copy_from_slice(&1u32.to_le_bytes());
        bad_fixed[8..12]
            .copy_from_slice(&(memory::FLAG_VIRTUAL | memory::FLAG_FIXED).to_le_bytes());
        bad_fixed[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        bad_fixed[80..88].copy_from_slice(&0x0000_00ff_0000_0000u64.to_le_bytes());
        bad_fixed[108..112].copy_from_slice(&0x9001u32.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x50a2,
                memory::CLASS_VIRTUAL,
                &mut bad_fixed,
            ),
            status::INSUFFICIENT_RESOURCES.0
        );
        let mut bad_range = [0u8; memory::PARAMS];
        bad_range[0..4].copy_from_slice(&1u32.to_le_bytes());
        bad_range[8..12]
            .copy_from_slice(&(memory::FLAG_VIRTUAL | memory::FLAG_USE_BEGIN_END).to_le_bytes());
        bad_range[48..56].copy_from_slice(&0x0000_00ff_0000_0000u64.to_le_bytes());
        bad_range[56..64].copy_from_slice(&0x0000_00ff_fffe_ffffu64.to_le_bytes());
        bad_range[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        bad_range[108..112].copy_from_slice(&0x9001u32.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x50a3,
                memory::CLASS_VIRTUAL,
                &mut bad_range,
            ),
            status::INSUFFICIENT_RESOURCES.0
        );

        // Allocate VRAM (verifies kind-aware scrub_video_memory_for_kind) and dynamic 0x70 virtual handle.
        let mut vid_p = [0u8; memory::PARAMS];
        vid_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        vid_p[24..28].copy_from_slice(&0x0002_0000u32.to_le_bytes()); // 64K VRAM
        vid_p[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x4001,
                memory::CLASS_VIDEO,
                &mut vid_p
            ),
            0
        );
        assert_eq!(eng.scrub_kinds.len(), 1);
        assert_eq!(eng.scrub_kinds[0].3, 0x06);

        // R3-T3: DMA-mapping into the fixed guard-page 0x50a1 must fail with INVALID_ARGUMENT.
        let mut guard_map = [0u8; 0x40];
        guard_map[0..4].copy_from_slice(&cl.to_le_bytes());
        guard_map[4..8].copy_from_slice(&dev.to_le_bytes());
        guard_map[8..12].copy_from_slice(&0x50a1u32.to_le_bytes());
        guard_map[12..16].copy_from_slice(&0x4001u32.to_le_bytes());
        guard_map[0x18..0x20].copy_from_slice(&0x1000u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut guard_map,
                &mut [],
            ),
            status::INVALID_ARGUMENT.0
        );

        let mut dyn_p = [0u8; 24];
        dyn_p[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        dyn_p[16..20].copy_from_slice(&0x9001u32.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev, 0x7001, 0x70, &mut dyn_p),
            0
        );

        // Map VRAM into 0x7001 under SplitVAS 0x9001 via RM_MAP_MEMORY_DMA.
        let mut map_top = [0u8; 0x40];
        map_top[0..4].copy_from_slice(&cl.to_le_bytes());
        map_top[4..8].copy_from_slice(&dev.to_le_bytes());
        map_top[8..12].copy_from_slice(&0x7001u32.to_le_bytes());
        map_top[12..16].copy_from_slice(&0x4001u32.to_le_bytes());
        map_top[0x18..0x20].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        let mapped_va = u64::from_le_bytes(map_top[0x30..0x38].try_into().unwrap());
        assert!((0x10_0000..0x0000_0100_0000_0000).contains(&mapped_va));
        assert_eq!(eng.vram_maps.len(), 1);
        assert_eq!(eng.vram_maps[0].1, vas_pdb.address);
        assert!(node.classes.has_pdb_references(vas_pdb.address));

        // Failing unmap on free retains pending cleanup; NoEngine does NOT drop it,
        // while draining once engine succeeds unmaps & triggers async_scrub_video_memory.
        eng.fail_unmap = true;
        let mut free_top = [0u8; 16];
        free_top[0..4].copy_from_slice(&cl.to_le_bytes());
        free_top[4..8].copy_from_slice(&dev.to_le_bytes());
        free_top[8..12].copy_from_slice(&0x4001u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert!(node.classes.has_pdb_references(vas_pdb.address));
        assert!(eng.async_scrubs.is_empty());

        // Drain with NoEngine preserves pending cleanup (cannot prove address space dead).
        {
            let mut no_eng = NoEngine;
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut no_eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert!(node.classes.has_pdb_references(vas_pdb.address));

        // Once engine unmap succeeds, drain releases the pending record and async-scrubs VRAM.
        eng.fail_unmap = false;
        {
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert!(!node.classes.has_pdb_references(vas_pdb.address));
        assert_eq!(eng.unmaps.len(), 1);
        assert_eq!(eng.async_scrubs.len(), 1);
    }

    /// `NV_ESC_RM_MAP_MEMORY_DMA` of a compute object (its empty SMSKED_MESSAGE MMIO page)
    /// through `Node` on a GA106: the default mapping succeeds, while an explicit kind override
    /// to an ordinary kind and a virtual-kind override are both refused before the engine is
    /// called, with the fixed VA they asked for released again.
    #[test]
    fn compute_mmio_dma_map_refuses_ordinary_kind_overrides_before_the_engine() {
        const FLAG_DMA_OFFSET_FIXED: u32 = 0x0000_8000;
        const FLAG_PTE_KIND_OVERRIDE: u32 = 0x0008_0000;
        const FLAG_USE_VIRTUAL_PTE_KIND: u32 = 0x0000_0008;
        const VAS: u32 = 0x9001;
        const VIRT: u32 = 0x7001;

        let mut node = Box::new(Node::new());
        node.gpus.add(ga106(0, 0x1061)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(10, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);
        // SplitVAS 0x90f1 with its directory, and a dynamic 0x70 object on it as hDma.
        let mut vas_p = [0u8; 56];
        vas_p[8..16].copy_from_slice(&0x0000_0100_0000_0000u64.to_le_bytes());
        vas_p[40..48].copy_from_slice(&0x0000_0000_0010_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev, VAS, 0x90f1, &mut vas_p),
            0
        );
        let vas_pdb = PageDir {
            address: 0x3000_0000,
            entries: 512,
            sysmem: false,
        };
        assert_eq!(
            node.classes.set_split_vas_directory(cl, VAS, Some(vas_pdb)),
            status::OK
        );
        let mut dyn_p = [0u8; 24];
        dyn_p[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        dyn_p[16..20].copy_from_slice(&VAS.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev, VIRT, 0x70, &mut dyn_p),
            0
        );
        // Its virtual PTE kind is 0, which a virtual-kind override resolves to an ordinary kind.
        assert!(matches!(
            node.classes.memory.find(cl, VIRT).unwrap().backing,
            Backing::Virtual { pte_kind: 0, .. }
        ));

        // KEPLER_CHANNEL_GROUP_A, AMPERE_CHANNEL_GPFIFO_A and AMPERE_COMPUTE_B, as CUDA allocates
        // them (GSP-RM placeholders on a GA10x).
        let zeros = [0u8; 0x200];
        let (st, group) = alloc(&mut node, &who, dev, 0xa06c, &zeros);
        assert_eq!(st, 0, "KEPLER_CHANNEL_GROUP_A");
        let (st, channel) = alloc(&mut node, &who, group, 0xc56f, &zeros);
        assert_eq!(st, 0, "AMPERE_CHANNEL_GPFIFO_A");
        let (st, compute) = alloc(&mut node, &who, channel, 0xc7c0, &zeros);
        assert_eq!(st, 0, "AMPERE_COMPUTE_B");

        let map = |flags: u32, kind_override: u32, va: u64| {
            let mut top = [0u8; 0x40];
            top[0..4].copy_from_slice(&cl.to_le_bytes());
            top[4..8].copy_from_slice(&dev.to_le_bytes());
            top[8..12].copy_from_slice(&VIRT.to_le_bytes()); // hDma
            top[12..16].copy_from_slice(&compute.to_le_bytes()); // hMemory: the compute object
            top[0x20..0x24].copy_from_slice(&flags.to_le_bytes());
            top[0x28..0x2c].copy_from_slice(&kind_override.to_le_bytes());
            top[0x30..0x38].copy_from_slice(&va.to_le_bytes());
            top
        };

        // (a) Default mapping (flags 0): one 4 KiB page of the compute object's own kind.
        let mut top = map(0, 0, 0);
        assert_eq!(
            run_escape(&mut node, &mut os, &mut eng, who, 0x57, &mut top, &mut []),
            status::OK.0
        );
        let default_va = u64::from_le_bytes(top[0x30..0x38].try_into().unwrap());
        let own_kind = memory::resolve_mapping_pte_kind(
            true,
            0,
            0,
            false,
            memory::KIND_SMSKED_MESSAGE_VOLTA,
            0,
        )
        .unwrap();
        assert_eq!(eng.vram_maps.len(), 1);
        assert_eq!(eng.vram_maps[0].1, vas_pdb.address);
        assert_eq!(eng.vram_maps[0].2, default_va);
        assert_eq!(eng.vram_maps[0].4, own_kind);
        assert!(node
            .classes
            .find_dma_map(cl, VIRT, compute, default_va)
            .is_some());

        // (b) Explicit override to GENERIC_MEMORY (0x06) and (c) the 0x70 object's own (ordinary)
        // virtual kind, both at a fixed VA: INVALID_ARGUMENT, no engine call, no record left.
        let fixed_va = 0x2_0000_0000u64;
        assert_ne!(fixed_va, default_va);
        for (flags, kind_override) in [
            (FLAG_PTE_KIND_OVERRIDE, 0x06),
            (FLAG_USE_VIRTUAL_PTE_KIND, 0),
        ] {
            let mut top = map(FLAG_DMA_OFFSET_FIXED | flags, kind_override, fixed_va);
            assert_eq!(
                run_escape(&mut node, &mut os, &mut eng, who, 0x57, &mut top, &mut []),
                status::INVALID_ARGUMENT.0,
                "flags {flags:#x}"
            );
            assert_eq!(
                eng.vram_maps.len(),
                1,
                "flags {flags:#x} reached the engine"
            );
            assert!(node
                .classes
                .find_dma_map(cl, VIRT, compute, fixed_va)
                .is_none());
        }

        // The refused calls released their VA: the same fixed VA maps with flags 0.
        let mut top = map(FLAG_DMA_OFFSET_FIXED, 0, fixed_va);
        assert_eq!(
            run_escape(&mut node, &mut os, &mut eng, who, 0x57, &mut top, &mut []),
            status::OK.0
        );
        assert_eq!(
            u64::from_le_bytes(top[0x30..0x38].try_into().unwrap()),
            fixed_va
        );
        assert_eq!(eng.vram_maps.len(), 2);
        assert_eq!(eng.vram_maps[1].2, fixed_va);
        assert_eq!(eng.vram_maps[1].4, own_kind);
        assert!(node
            .classes
            .find_dma_map(cl, VIRT, compute, fixed_va)
            .is_some());
    }

    #[test]
    fn rusd_no_buffer_alloc_and_poll_control() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1082u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(82, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();
        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);
        let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        let polled = 0xde02u32;
        for (handle, mask) in [(0xde01, 0u64), (polled, 1)] {
            assert_eq!(
                alloc_with(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    cl,
                    sub,
                    handle,
                    memory::CLASS_USER_SHARED_DATA,
                    &mut mask.to_le_bytes(),
                ),
                0
            );
            assert_eq!(node.classes.memory.find(cl, handle).unwrap().size, 0x4000);
        }
        assert!(eng.rusd_polls.is_empty());

        let mut ctrl_top = [0u8; 32];
        ctrl_top[0..4].copy_from_slice(&cl.to_le_bytes());
        ctrl_top[4..8].copy_from_slice(&polled.to_le_bytes());
        ctrl_top[8..12].copy_from_slice(&ctrl_ext10::CMD_CLS_00DE_0001.to_le_bytes());
        ctrl_top[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
        ctrl_top[24..28].copy_from_slice(&8u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut ctrl_top,
                &mut 2u64.to_le_bytes(),
            ),
            0
        );
        assert!(eng.rusd_polls.is_empty());

        let mut free_top = [0u8; 16];
        free_top[0..4].copy_from_slice(&cl.to_le_bytes());
        free_top[4..8].copy_from_slice(&sub.to_le_bytes());
        free_top[8..12].copy_from_slice(&polled.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert!(eng.rusd_polls.is_empty());
    }

    /// Forced entry-slab insert failure must free the sysmem pages (0xde fallback and 0x3e).
    #[test]
    fn sysmem_entry_insert_failure_frees_pages() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1083u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(83, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();
        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);
        let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        let mut sys_p = [0u8; memory::PARAMS];
        sys_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        sys_p[24..28].copy_from_slice(&(1u32 << 25).to_le_bytes());
        sys_p[64..72].copy_from_slice(&0x2000u64.to_le_bytes());
        for (class, handle, parent, params) in [
            (
                memory::CLASS_USER_SHARED_DATA,
                0xde11,
                sub,
                &mut 0u64.to_le_bytes()[..],
            ),
            (memory::CLASS_SYSTEM, 0x3e11, dev, &mut sys_p[..]),
        ] {
            node.classes.fail_entry_insert = true;
            let st = alloc_with(
                &mut node, &mut os, &mut eng, who, cl, parent, handle, class, params,
            );
            node.classes.fail_entry_insert = false;
            assert_eq!(st, status::INSUFFICIENT_RESOURCES.0);
            assert!(node.classes.memory.find(cl, handle).is_none());
            let token = 0x1000_0000 + os.next_token;
            assert!(
                os.freed_pages.contains(&token),
                "leaked pages {token:#x}: freed {:?}",
                os.freed_pages
            );
        }
    }

    #[test]
    fn user_shared_data_00de_shared_backing_read_only_and_poll_mask_union() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1062u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(20, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();
        eng.rusd_backing = Some((gpu_id, 0xdead_beef));

        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);
        let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        // Two 0x00de handles share ONE retain_shared_pages call and union their poll masks.
        let mut p1 = [0u8; 8];
        p1.copy_from_slice(&0x03u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                sub,
                0xde01,
                memory::CLASS_USER_SHARED_DATA,
                &mut p1,
            ),
            0
        );
        assert_eq!(os.retained_shared, vec![0xdead_beef]);
        assert_eq!(eng.rusd_polls, vec![(gpu_id, 0x03)]);

        let mut p2 = [0u8; 8];
        p2.copy_from_slice(&0x0cu64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                sub,
                0xde02,
                memory::CLASS_USER_SHARED_DATA,
                &mut p2,
            ),
            0
        );
        assert_eq!(os.retained_shared, vec![0xdead_beef]);
        assert_eq!(eng.rusd_polls, vec![(gpu_id, 0x03), (gpu_id, 0x0f)]);

        // CPU map rejects write-only (flags & 3 == 2) and forces read-only on default flags.
        let mut map_wo = [0u8; 0x38];
        map_wo[0..4].copy_from_slice(&cl.to_le_bytes());
        map_wo[4..8].copy_from_slice(&dev.to_le_bytes());
        map_wo[8..12].copy_from_slice(&0xde01u32.to_le_bytes());
        map_wo[24..32].copy_from_slice(&0x4000u64.to_le_bytes());
        map_wo[44..48].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_MAP_MEMORY,
                &mut map_wo,
                &mut []
            ),
            status::INVALID_FLAGS.0
        );

        let mut map_ro = map_wo;
        map_ro[44..48].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_MAP_MEMORY,
                &mut map_ro,
                &mut []
            ),
            0
        );
        assert_eq!(os.user_maps.last().map(|&(_, prot)| prot), Some(1));

        // CMD_CLS_00DE_0001 updates handle mask and rolls back on engine failure.
        let mut ctrl_top = [0u8; 32];
        ctrl_top[0..4].copy_from_slice(&cl.to_le_bytes());
        ctrl_top[4..8].copy_from_slice(&0xde01u32.to_le_bytes());
        ctrl_top[8..12].copy_from_slice(&ctrl_ext10::CMD_CLS_00DE_0001.to_le_bytes());
        ctrl_top[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
        ctrl_top[24..28].copy_from_slice(&8u32.to_le_bytes());
        eng.fail_rusd_poll = true;
        let mut mask_req = 0x30u64.to_le_bytes();
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut ctrl_top,
                &mut mask_req,
            ),
            status::TIMEOUT.0
        );
        eng.fail_rusd_poll = false;
        // 0xde02 must union with the rolled-back 0xde01 mask (0x03), not the failed 0x30,
        // and must actually issue a new poll (not merely preserve the pre-failure `0x0f`).
        let polls_before_sibling = eng.rusd_polls.len();
        ctrl_top[4..8].copy_from_slice(&0xde02u32.to_le_bytes());
        let mut other_req = 0x0cu64.to_le_bytes();
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut ctrl_top,
                &mut other_req,
            ),
            0
        );
        assert_eq!(eng.rusd_polls.len(), polls_before_sibling + 1);
        assert_eq!(eng.rusd_polls.last(), Some(&(gpu_id, 0x0f)));
        ctrl_top[4..8].copy_from_slice(&0xde01u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut ctrl_top,
                &mut mask_req,
            ),
            0
        );
        assert_eq!(eng.rusd_polls.last(), Some(&(gpu_id, 0x3c)));

        // Freeing both handles updates union down to 0 and calls release_shared_pages once.
        for h in [0xde01u32, 0xde02] {
            let mut free_top = [0u8; 16];
            free_top[0..4].copy_from_slice(&cl.to_le_bytes());
            free_top[4..8].copy_from_slice(&sub.to_le_bytes());
            free_top[8..12].copy_from_slice(&h.to_le_bytes());
            assert_eq!(
                run_escape(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    escape::RM_FREE,
                    &mut free_top,
                    &mut []
                ),
                0
            );
        }
        assert_eq!(eng.rusd_polls.last(), Some(&(gpu_id, 0)));
        assert_eq!(os.released_shared, vec![0xdead_beef]);
    }

    #[test]
    fn mirror_gsp_placeholder_retained_client_owner_and_legacy_escapes() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1063u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(30, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);

        // Mirror GSP channel group (0xa06c) + Ampere GPFIFO channel (0xc76f).
        assert_eq!(
            node.mirror_gsp_placeholder(&who, cl, dev, 0x6c01, 0xa06c),
            status::OK
        );
        assert_eq!(
            node.mirror_gsp_placeholder(&who, cl, 0x6c01, 0x6f01, 0xc76f),
            status::OK
        );
        assert!(node.classes.is_channel(cl, 0x6f01));
        assert!(node.client_has_gpu_dependency(cl, gpu_id));

        // Legacy NV_ESC_RM_ALLOC_MEMORY for 0x3f (LOCAL_PRIVILEGED) and 0x40 (LOCAL_USER).
        let mut priv_top = [0u8; 0x38];
        priv_top[0..4].copy_from_slice(&cl.to_le_bytes());
        priv_top[4..8].copy_from_slice(&dev.to_le_bytes());
        priv_top[8..12].copy_from_slice(&0x3f01u32.to_le_bytes());
        priv_top[12..16].copy_from_slice(&memory::CLASS_LOCAL_PRIVILEGED.to_le_bytes());
        priv_top[16..20].copy_from_slice(&(1u32 << 16).to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_ALLOC_MEMORY,
                &mut priv_top,
                &mut []
            ),
            0
        );

        let mut local_top = [0u8; 0x38];
        local_top[0..4].copy_from_slice(&cl.to_le_bytes());
        local_top[4..8].copy_from_slice(&dev.to_le_bytes());
        local_top[8..12].copy_from_slice(&0x4002u32.to_le_bytes());
        local_top[12..16].copy_from_slice(&memory::CLASS_VIDEO.to_le_bytes());
        local_top[16..20].copy_from_slice(&(1u32 << 16).to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_ALLOC_MEMORY,
                &mut local_top,
                &mut []
            ),
            0
        );
        assert_eq!(
            u64::from_le_bytes(local_top[32..40].try_into().unwrap()),
            (0x3_0000_0000u64 - (0x4_4780u64 << 10)) - 1
        );

        // NV_ESC_RM_VID_HEAP_CONTROL FUNC_GET_MEM_ALIGNMENT (18) stays unsupported
        // until real alignment resolution is implemented (no placeholder bytes).
        let mut align_top = [0u8; 0xb8];
        align_top[0..4].copy_from_slice(&cl.to_le_bytes());
        align_top[4..8].copy_from_slice(&dev.to_le_bytes());
        align_top[8..12].copy_from_slice(&18u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_VID_HEAP_CONTROL,
                &mut align_top,
                &mut []
            ),
            status::NOT_SUPPORTED.0
        );

        // Allocate sysmem backing, retain client on retired owner, verify close/detach_except keeps
        // pages pinned until close_client_full retires the retained client.
        let mut sys_p = [0u8; memory::PARAMS];
        sys_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        sys_p[24..28].copy_from_slice(&(1u32 << 25).to_le_bytes());
        sys_p[64..72].copy_from_slice(&0x2000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x3e01,
                memory::CLASS_SYSTEM,
                &mut sys_p
            ),
            0
        );
        let retained_owner = 0xfeed_face_0001u64;
        assert!(node.retain_client_owner(cl, retained_owner));
        assert!(node.client_owned_by(cl, retained_owner));
        let mut owners_buf = [0u32; 4];
        assert_eq!(node.clients_of_owner(retained_owner, &mut owners_buf), 1);
        assert_eq!(owners_buf[0], cl);

        // Closing original owner frees 0 clients and leaves backing pinned.
        assert_eq!(node.close_full(&mut os, &mut eng, who.owner), 0);
        assert!(os.freed_pages.is_empty());

        // detach_full_except skipping retained_owner keeps client pinned.
        assert_eq!(
            node.detach_full_except(&mut os, &mut eng, gpu_id, |_, owner| {
                owner == Some(retained_owner)
            }),
            0
        );
        assert!(os.freed_pages.is_empty());

        // Retiring the client frees it and releases its sysmem pages.
        assert!(node.close_client_full(&mut os, &mut eng, cl));
        assert_eq!(os.freed_pages.len(), 1);
    }

    /// Minimal `Engine` using trait defaults to verify default safety contracts (T2/T4/T5/T6).
    #[derive(Default)]
    struct DefaultContractEngine {
        default_sysmem_maps: Vec<(u32, u64, u64, u64, u64)>,
        scrub_calls: Vec<(u32, u64, u64)>,
    }

    impl Engine for DefaultContractEngine {
        fn present(&self, _: u32) -> bool {
            false
        }
        fn kernel_ids(&mut self, _: u32) -> KernelIds {
            KernelIds {
                channel_blocks: 0,
                groups: 0,
                channels: 0,
            }
        }
        fn engine_runlist(&mut self, _: u32, _: u32) -> Option<u32> {
            None
        }
        fn ramfc_policy(&mut self, _: u32) -> RamfcPolicy {
            RamfcPolicy {
                flag_3f9: false,
                engine_mode_84c: None,
                subdevice: 0,
            }
        }
        fn timestamp(&mut self, _: u32) -> [u32; 2] {
            [0, 0]
        }
        fn dummy_page(&mut self, _: u32) -> Option<u64> {
            None
        }
        fn method_buffers_alloc(
            &mut self,
            _: u32,
            _: u32,
        ) -> Result<[u64; RUNQUEUES], nv_rs_abi::NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn method_buffers_free(&mut self, _: u32, _: u32) {}
        fn instance_alloc(&mut self, _: u32, _: u32) -> Result<Instance, nv_rs_abi::NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn instance_free(&mut self, _: u32, _: u32, _: Instance) {}
        fn instance_begin(&mut self, _: u32, _: Instance, _: Phase) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn instance_end(&mut self, _: u32, _: Instance, _: Phase) {}
        fn instance_flush(&mut self, _: u32, _: Instance) {}
        fn instance_write64(&mut self, _: u32, _: Instance, _: u32, _: u64) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn instance_zero(&mut self, _: u32, _: Instance, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn instance_write(&mut self, _: u32, _: Instance, _: &[(u32, u32)]) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn instance_modify(
            &mut self,
            _: u32,
            _: Instance,
            _: u32,
            _: u32,
            _: u32,
        ) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn userd_clear(&mut self, _: u32, _: u64, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn bind(&mut self, _: u32, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn enable(&mut self, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn disable(&mut self, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn channel_idle(&mut self, _: u32, _: u32) {}
        fn unbind(&mut self, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn channel_status(&mut self, _: u32, _: u32) -> u32 {
            0
        }
        fn bus_flush(&mut self, _: u32) {}
        fn runlist_flush(&mut self, _: u32) {}
        fn runlist_begin(&mut self, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn runlist_group(&mut self, _: u32, _: [u32; 4]) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn runlist_channel(&mut self, _: u32, _: [u32; 4]) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn runlist_submit(&mut self, _: u32, _: u32) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn timeslice_fields(&mut self, _: u32, _: u64) -> Result<(u8, u8), nv_rs_abi::NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn set_timeslice(&mut self, _: u32, _: Option<u32>, _: u32, _: u64) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn preempt_group(
            &mut self,
            _: u32,
            _: u32,
            _: bool,
            _: Option<u32>,
        ) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn gr_object_alloc(
            &mut self,
            _: u32,
            _: &crate::rmapi::channel::GrObject,
        ) -> nv_rs_abi::NvStatus {
            status::NOT_SUPPORTED
        }
        fn gr_object_free(&mut self, _: u32, _: &crate::rmapi::channel::GrObject) {}
        fn gr_context_buffers(
            &mut self,
            _: u32,
            _: u32,
            _: &mut [ContextBuffer; CONTEXT_BUFFERS],
        ) -> Result<usize, nv_rs_abi::NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn scrub_video_memory(
            &mut self,
            gpu: u32,
            offset: u64,
            bytes: u64,
            _: &dyn RunlistOwner,
        ) -> nv_rs_abi::NvStatus {
            self.scrub_calls.push((gpu, offset, bytes));
            status::OK
        }
        fn map_default_sysmem(
            &mut self,
            gpu: u32,
            va: u64,
            os_token: u64,
            start_page: u64,
            page_count: u64,
            _: bool,
        ) -> nv_rs_abi::NvStatus {
            self.default_sysmem_maps
                .push((gpu, va, os_token, start_page, page_count));
            status::OK
        }
    }

    #[test]
    fn engine_trait_defaults_fail_closed_and_allow_ga10x_generic_sysmem() {
        struct DummyRunlists;
        impl RunlistOwner for DummyRunlists {
            fn submit_runlist(&self, _: &mut dyn Engine, _: u32, _: u32) -> nv_rs_abi::NvStatus {
                status::OK
            }
        }
        let mut eng = DefaultContractEngine::default();
        let rl = DummyRunlists;

        // T2: default scrub_video_memory_for_kind fails closed on compressible kinds 0x08..=0x0e,
        // while forwarding non-compressible kinds (0x00, 0x06, 0x0f).
        for kind in 0x08u8..=0x0e {
            assert_eq!(
                eng.scrub_video_memory_for_kind(1, 0x1000, 0x1000, kind, &rl),
                status::NOT_SUPPORTED
            );
        }
        assert!(eng.scrub_calls.is_empty());
        for kind in [0x00u8, 0x06, 0x0f] {
            assert_eq!(
                eng.scrub_video_memory_for_kind(1, 0x1000, 0x1000, kind, &rl),
                status::OK
            );
        }
        assert_eq!(eng.scrub_calls.len(), 3);

        // T4: default map_space_sysmem_with_flags allows GA10x default-root generic sysmem (0x06)
        // while rejecting read_only, non-volatile, non-generic kinds, and nonzero PDB with 0x06.
        assert_eq!(
            eng.map_space_sysmem_with_flags(
                1,
                0,
                0x1_2000_0000,
                0xaa,
                0,
                4,
                0x06,
                false,
                true,
                false
            ),
            status::OK
        );
        assert_eq!(eng.default_sysmem_maps.len(), 1);
        assert_eq!(
            eng.map_space_sysmem_with_flags(
                1,
                0,
                0x1_2000_0000,
                0xaa,
                0,
                4,
                0x06,
                true,
                true,
                false
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            eng.map_space_sysmem_with_flags(
                1,
                0,
                0x1_2000_0000,
                0xaa,
                0,
                4,
                0x06,
                false,
                false,
                false
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            eng.map_space_sysmem_with_flags(
                1,
                0,
                0x1_2000_0000,
                0xaa,
                0,
                4,
                0x08,
                false,
                true,
                false
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            eng.map_space_sysmem_with_flags(
                1,
                0x2000_0000,
                0x1_2000_0000,
                0xaa,
                0,
                4,
                0x06,
                false,
                true,
                false
            ),
            status::NOT_SUPPORTED
        );

        // T5: request_user_shared_data_poll default must return NOT_SUPPORTED.
        assert_eq!(
            eng.request_user_shared_data_poll(1, 0x01),
            status::NOT_SUPPORTED
        );

        // T6: address_space_active default is conservative `true` even when present() == false;
        // NoEngine explicitly returns `false`.
        assert!(!eng.present(1));
        assert!(eng.address_space_active(1));
        assert!(!NoEngine.address_space_active(1));

        // T7: NoEngine::unmap_default_vram_checked must return NOT_SUPPORTED.
        assert_eq!(
            NoEngine.unmap_default_vram_checked(1, 0x1_2000_0000, 0x1000, false),
            status::NOT_SUPPORTED
        );

        // End-to-end GA106 default-root sysmem RM_MAP_MEMORY_DMA through DefaultContractEngine.
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1070u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(70, false, 1);
        let mut os = TestOs::default();
        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);
        let mut sys_p = [0u8; memory::PARAMS];
        sys_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        sys_p[24..28].copy_from_slice(&(1u32 << 25).to_le_bytes());
        sys_p[64..72].copy_from_slice(&0x4000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x3e10,
                memory::CLASS_SYSTEM,
                &mut sys_p
            ),
            0
        );
        let mut dyn_p = [0u8; 24];
        dyn_p[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev, 0x7010, 0x70, &mut dyn_p),
            0
        );
        let mut map_top = [0u8; 0x40];
        map_top[0..4].copy_from_slice(&cl.to_le_bytes());
        map_top[4..8].copy_from_slice(&dev.to_le_bytes());
        map_top[8..12].copy_from_slice(&0x7010u32.to_le_bytes());
        map_top[12..16].copy_from_slice(&0x3e10u32.to_le_bytes());
        map_top[0x18..0x20].copy_from_slice(&0x4000u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        assert_eq!(eng.default_sysmem_maps.len(), 2);
    }

    #[test]
    fn no_engine_retains_hw_default_space_pending_cleanup_and_frees_sw_only() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1071u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(71, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);

        let mut sys_p = [0u8; memory::PARAMS];
        sys_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        sys_p[24..28].copy_from_slice(&(1u32 << 25).to_le_bytes());
        sys_p[64..72].copy_from_slice(&0x4000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x3e01,
                memory::CLASS_SYSTEM,
                &mut sys_p
            ),
            0
        );
        let mut dyn_p = [0u8; 24];
        dyn_p[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev, 0x7001, 0x70, &mut dyn_p),
            0
        );

        // Map into default space (`space_pdb == 0`) with live `TestEngine` (`hw_mapped = true`).
        let mut map_top = [0u8; 0x40];
        map_top[0..4].copy_from_slice(&cl.to_le_bytes());
        map_top[4..8].copy_from_slice(&dev.to_le_bytes());
        map_top[8..12].copy_from_slice(&0x7001u32.to_le_bytes());
        map_top[12..16].copy_from_slice(&0x3e01u32.to_le_bytes());
        map_top[0x18..0x20].copy_from_slice(&0x4000u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );

        // Free backing while unmap fails -> leaves pending cleanup on `space_pdb == 0`, pages pinned.
        eng.fail_unmap = true;
        let mut free_top = [0u8; 16];
        free_top[0..4].copy_from_slice(&cl.to_le_bytes());
        free_top[4..8].copy_from_slice(&dev.to_le_bytes());
        free_top[8..12].copy_from_slice(&0x3e01u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert!(os.freed_pages.is_empty());

        // T7: Draining with NoEngine must NOT confirm or release the hardware-backed `space_pdb == 0` record!
        {
            let mut no_eng = NoEngine;
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut no_eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert!(os.freed_pages.is_empty());

        // T6: Draining with DefaultContractEngine (present=false, default address_space_active=true)
        // must also retain the record and keep backing pinned!
        {
            let mut def_eng = DefaultContractEngine::default();
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut def_eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert!(os.freed_pages.is_empty());

        // Once the real engine's unmap succeeds, drain releases the record and frees backing pages.
        eng.fail_unmap = false;
        {
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert_eq!(os.freed_pages.len(), 1);
        assert_eq!(eng.unmaps.len(), 1);

        // Software-only map created with NoEngine (`hw_mapped = false`) still unmaps & frees cleanly.
        let mut no_eng = NoEngine;
        let mut sys_p2 = [0u8; memory::PARAMS];
        sys_p2[0..4].copy_from_slice(&1u32.to_le_bytes());
        sys_p2[24..28].copy_from_slice(&(1u32 << 25).to_le_bytes());
        sys_p2[64..72].copy_from_slice(&0x4000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut no_eng,
                who,
                cl,
                dev,
                0x3e02,
                memory::CLASS_SYSTEM,
                &mut sys_p2
            ),
            0
        );
        let mut map_top2 = [0u8; 0x40];
        map_top2[0..4].copy_from_slice(&cl.to_le_bytes());
        map_top2[4..8].copy_from_slice(&dev.to_le_bytes());
        map_top2[8..12].copy_from_slice(&0x7001u32.to_le_bytes());
        map_top2[12..16].copy_from_slice(&0x3e02u32.to_le_bytes());
        map_top2[0x18..0x20].copy_from_slice(&0x4000u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut no_eng,
                who,
                0x57,
                &mut map_top2,
                &mut []
            ),
            0
        );
        let mut free_top2 = [0u8; 16];
        free_top2[0..4].copy_from_slice(&cl.to_le_bytes());
        free_top2[4..8].copy_from_slice(&dev.to_le_bytes());
        free_top2[8..12].copy_from_slice(&0x3e02u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut no_eng,
                who,
                escape::RM_FREE,
                &mut free_top2,
                &mut []
            ),
            0
        );
        assert_eq!(os.freed_pages.len(), 2);
    }

    #[test]
    fn dynamic_dma_va_skips_pending_cleanups_and_shared_default_root_and_reuses_after_drain() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1072u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who1 = caller(72, false, 1);
        let who2 = caller(73, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl1 = root(&mut node, &who1);
        let (st, dev1) = alloc(&mut node, &who1, cl1, CLASS_DEVICE, &device_block(cl1));
        assert_eq!(st, 0);
        let cl2 = root(&mut node, &who2);
        let dev2 = 0x8002u32;
        let mut dev2_p = device_block(cl2);
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who2,
                cl2,
                cl2,
                dev2,
                CLASS_DEVICE,
                &mut dev2_p
            ),
            0
        );

        let mut dyn_p = [0u8; 24];
        dyn_p[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who1, cl1, dev1, 0x7001, 0x70, &mut dyn_p),
            0
        );
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who2, cl2, dev2, 0x7002, 0x70, &mut dyn_p),
            0
        );

        let mut vid_p = [0u8; memory::PARAMS];
        vid_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        vid_p[24..28].copy_from_slice(&0x0002_0000u32.to_le_bytes());
        vid_p[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        for (who, cl, dev, h) in [
            (who1, cl1, dev1, 0x4001u32),
            (who1, cl1, dev1, 0x4002u32),
            (who1, cl1, dev1, 0x4003u32),
            (who2, cl2, dev2, 0x4010u32),
        ] {
            let mut p = vid_p;
            assert_eq!(
                alloc_with(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    cl,
                    dev,
                    h,
                    memory::CLASS_VIDEO,
                    &mut p
                ),
                0
            );
        }

        // T11: Client 1 maps dynamically on default root (`space_pdb == 0`), then Client 2 (different
        // `default_space_id` sharing default root on the same GPU) maps dynamically and gets a disjoint VA.
        let map_dyn = |node: &mut Node,
                       os: &mut TestOs,
                       eng: &mut TestEngine,
                       who: Caller,
                       cl: u32,
                       dev: u32,
                       dma: u32,
                       mem: u32|
         -> u64 {
            let mut top = [0u8; 0x40];
            top[0..4].copy_from_slice(&cl.to_le_bytes());
            top[4..8].copy_from_slice(&dev.to_le_bytes());
            top[8..12].copy_from_slice(&dma.to_le_bytes());
            top[12..16].copy_from_slice(&mem.to_le_bytes());
            top[0x18..0x20].copy_from_slice(&0x1_0000u64.to_le_bytes());
            assert_eq!(run_escape(node, os, eng, who, 0x57, &mut top, &mut []), 0);
            u64::from_le_bytes(top[0x30..0x38].try_into().unwrap())
        };

        let va1 = map_dyn(
            &mut node, &mut os, &mut eng, who1, cl1, dev1, 0x7001, 0x4001,
        );
        let va_c2 = map_dyn(
            &mut node, &mut os, &mut eng, who2, cl2, dev2, 0x7002, 0x4010,
        );
        assert_ne!(va1, va_c2);
        assert!(va_c2 >= va1 + 0x1_0000 || va1 >= va_c2 + 0x1_0000);

        // T9: Fail unmap on freeing Client 1's first VRAM -> leaves pending cleanup at `va1`.
        eng.fail_unmap = true;
        let mut free_top = [0u8; 16];
        free_top[0..4].copy_from_slice(&cl1.to_le_bytes());
        free_top[4..8].copy_from_slice(&dev1.to_le_bytes());
        free_top[8..12].copy_from_slice(&0x4001u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );

        // Dynamic map must skip both `va1` (pending cleanup) and `va_c2` (Client 2 live) and pick next gap.
        let va2 = map_dyn(
            &mut node, &mut os, &mut eng, who1, cl1, dev1, 0x7001, 0x4002,
        );
        assert_ne!(va2, va1);
        assert_ne!(va2, va_c2);

        // Once pending cleanup drains and confirms unmap of `va1`, dynamic map reuses `va1`.
        eng.fail_unmap = false;
        {
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        let va3 = map_dyn(
            &mut node, &mut os, &mut eng, who1, cl1, dev1, 0x7001, 0x4003,
        );
        assert_eq!(va3, va1);
    }

    #[test]
    fn fixed_va_overflow_returns_no_memory_and_scatter_unconfirmed_tracks_failed_extent() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1073u32;
        let mut g = ga106(0, gpu_id);
        // Tight 192 KiB VRAM heap (3 x 64 KiB) so freeing blocks 0 and 2 forces a 2-extent scatter.
        g.facts.as_mut().unwrap().video = Some(VideoRegion {
            base: 0x1000_0000,
            last: 0x1002_ffff,
        });
        node.gpus.add(g).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(74, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);

        // Allocate three 64 KiB contiguous blocks, free 1st & 3rd so the next 128 KiB non-contiguous
        // allocation produces 2 disjoint scatter extents of 64 KiB each.
        let mut contig_p = [0u8; memory::PARAMS];
        contig_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        contig_p[24..28].copy_from_slice(&(0x0002_0000u32 | (2u32 << 27)).to_le_bytes());
        contig_p[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        for h in [0x4101u32, 0x4102, 0x4103] {
            let mut p = contig_p;
            assert_eq!(
                alloc_with(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    cl,
                    dev,
                    h,
                    memory::CLASS_VIDEO,
                    &mut p
                ),
                0
            );
        }
        for h in [0x4101u32, 0x4103] {
            let mut f = [0u8; 16];
            f[0..4].copy_from_slice(&cl.to_le_bytes());
            f[4..8].copy_from_slice(&dev.to_le_bytes());
            f[8..12].copy_from_slice(&h.to_le_bytes());
            assert_eq!(
                run_escape(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    escape::RM_FREE,
                    &mut f,
                    &mut []
                ),
                0
            );
        }
        let mut scat_p = [0u8; memory::PARAMS];
        scat_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        scat_p[24..28].copy_from_slice(&(0x0002_0000u32 | (1u32 << 27)).to_le_bytes());
        scat_p[64..72].copy_from_slice(&0x2_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x4201,
                memory::CLASS_VIDEO,
                &mut scat_p
            ),
            0
        );
        let mut dyn_p = [0u8; 24];
        dyn_p[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev, 0x7001, 0x70, &mut dyn_p),
            0
        );

        // T10: Fixed-VA map whose VA reservation returns None (`base + span - 1` overflow) returns NO_MEMORY.
        let mut ovf_top = [0u8; 0x40];
        ovf_top[0..4].copy_from_slice(&cl.to_le_bytes());
        ovf_top[4..8].copy_from_slice(&dev.to_le_bytes());
        ovf_top[8..12].copy_from_slice(&0x7001u32.to_le_bytes());
        ovf_top[12..16].copy_from_slice(&0x4201u32.to_le_bytes());
        ovf_top[0x18..0x20].copy_from_slice(&0x2000u64.to_le_bytes());
        ovf_top[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes()); // FLAG_DMA_OFFSET_FIXED
        ovf_top[0x30..0x38].copy_from_slice(&0xffff_ffff_ffff_f000u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut ovf_top,
                &mut []
            ),
            status::NO_MEMORY.0
        );

        // T13 Case A: Scatter extent 0 succeeds, extent 1 fails unconfirmed, AND prefix rollback fails
        // (even if unmap clears last_unconfirmed). Pending cleanup must cover BOTH extents (0x2_0000).
        eng.vram_maps.clear();
        eng.unmaps.clear();
        eng.fail_vram_map_after = Some(1);
        eng.fail_map_unconfirmed = true;
        eng.fail_unmap = true;
        eng.clear_unconfirmed_on_unmap = true;
        let mut map_a = [0u8; 0x40];
        map_a[0..4].copy_from_slice(&cl.to_le_bytes());
        map_a[4..8].copy_from_slice(&dev.to_le_bytes());
        map_a[8..12].copy_from_slice(&0x7001u32.to_le_bytes());
        map_a[12..16].copy_from_slice(&0x4201u32.to_le_bytes());
        map_a[0x18..0x20].copy_from_slice(&0x2_0000u64.to_le_bytes());
        map_a[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes());
        map_a[0x30..0x38].copy_from_slice(&0x2_0000_0000u64.to_le_bytes());
        assert_eq!(
            run_escape(&mut node, &mut os, &mut eng, who, 0x57, &mut map_a, &mut []),
            status::TIMEOUT.0
        );
        // Drain now: unmap must be invoked for the full 0x2_0000 span `[0x2_0000_0000, +0x2_0000)`.
        eng.fail_unmap = false;
        {
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert_eq!(eng.unmaps, vec![(gpu_id, 0, 0x2_0000_0000, 0x2_0000)]);

        // T13 Case B: Scatter extent 0 succeeds, extent 1 fails unconfirmed, prefix rollback SUCCEEDS.
        // Prefix `[0x2_0010_0000, +0x1_0000)` is unmapped immediately, and pending cleanup covers ONLY
        // the unconfirmed extent 1 `[0x2_0011_0000, +0x1_0000)`!
        eng.unmaps.clear();
        eng.fail_vram_map_after = Some(1);
        eng.fail_map_unconfirmed = true;
        eng.fail_unmap = false;
        let mut map_b = map_a;
        map_b[0x30..0x38].copy_from_slice(&0x2_0010_0000u64.to_le_bytes());
        assert_eq!(
            run_escape(&mut node, &mut os, &mut eng, who, 0x57, &mut map_b, &mut []),
            status::TIMEOUT.0
        );
        assert_eq!(eng.unmaps, vec![(gpu_id, 0, 0x2_0010_0000, 0x1_0000)]);
        eng.unmaps.clear();
        {
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert_eq!(eng.unmaps, vec![(gpu_id, 0, 0x2_0011_0000, 0x1_0000)]);
    }

    #[test]
    fn legacy_sysmem_alloc_rolls_back_on_user_map_match_offset_and_add_context_failures() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1074u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(75, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);

        let make_sys_top = || {
            let mut top = [0u8; 0x38];
            top[0..4].copy_from_slice(&cl.to_le_bytes());
            top[4..8].copy_from_slice(&dev.to_le_bytes());
            top[8..12].copy_from_slice(&0x3e99u32.to_le_bytes());
            top[12..16].copy_from_slice(&memory::CLASS_SYSTEM.to_le_bytes());
            top[32..40].copy_from_slice(&0x3fffu64.to_le_bytes()); // limit = 16 KiB - 1
            top
        };

        // 1) os.user_map failure rolls back RM allocation & frees pages.
        os.fail_user_map = true;
        let mut top1 = make_sys_top();
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_ALLOC_MEMORY,
                &mut top1,
                &mut []
            ),
            status::NO_MEMORY.0
        );
        assert!(node.server.object(cl, 0x3e99).is_none());
        assert_eq!(os.freed_pages.len(), 1);
        os.fail_user_map = false;

        // 2) os.match_offset failure unmaps provisional mapping, rolls back RM allocation & frees pages.
        os.fail_match_offset = true;
        let mut top2 = make_sys_top();
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_ALLOC_MEMORY,
                &mut top2,
                &mut []
            ),
            status::OBJECT_NOT_FOUND.0
        );
        assert!(node.server.object(cl, 0x3e99).is_none());
        assert_eq!(os.user_unmaps.len(), 1);
        assert_eq!(os.freed_pages.len(), 2);
        assert_eq!(u64::from_le_bytes(top2[24..32].try_into().unwrap()), 0);
        os.fail_match_offset = false;

        // 3) os.add_context failure unmaps provisional mapping, rolls back RM allocation & frees pages.
        os.fail_add_context = true;
        let mut top3 = make_sys_top();
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_ALLOC_MEMORY,
                &mut top3,
                &mut []
            ),
            status::INSUFFICIENT_RESOURCES.0
        );
        assert!(node.server.object(cl, 0x3e99).is_none());
        assert_eq!(os.user_unmaps.len(), 2);
        assert_eq!(os.freed_pages.len(), 3);
        assert_eq!(u64::from_le_bytes(top3[24..32].try_into().unwrap()), 0);
        os.fail_add_context = false;

        // Retry with the exact same caller-provided handle now succeeds cleanly!
        let mut top4 = make_sys_top();
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_ALLOC_MEMORY,
                &mut top4,
                &mut []
            ),
            0
        );
        assert!(node.server.object(cl, 0x3e99).is_some());
        assert_ne!(u64::from_le_bytes(top4[24..32].try_into().unwrap()), 0);
    }

    #[test]
    fn legacy_local_user_0x40_alloc_none_preserves_0xc2_for_admin_and_0x70_fallback_for_non_admin()
    {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1075u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let admin = caller(76, true, 1);
        let non_admin = caller(77, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl_admin = root(&mut node, &admin);
        let (st, dev_admin) = alloc(
            &mut node,
            &admin,
            cl_admin,
            CLASS_DEVICE,
            &device_block(cl_admin),
        );
        assert_eq!(st, 0);
        let cl_user = root(&mut node, &non_admin);
        let dev_user = 0x8003u32;
        let mut dev_user_p = device_block(cl_user);
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                non_admin,
                cl_user,
                cl_user,
                dev_user,
                CLASS_DEVICE,
                &mut dev_user_p,
            ),
            0
        );

        // Privileged caller gets `0xc2` handle and zeroed legacy address.
        let mut admin_top = [0u8; 0x38];
        admin_top[0..4].copy_from_slice(&cl_admin.to_le_bytes());
        admin_top[4..8].copy_from_slice(&dev_admin.to_le_bytes());
        admin_top[8..12].copy_from_slice(&0x40c2u32.to_le_bytes());
        admin_top[12..16].copy_from_slice(&memory::CLASS_VIDEO.to_le_bytes());
        admin_top[16..20].copy_from_slice(&(1u32 << 16).to_le_bytes()); // ALLOC_NONE
        admin_top[24..32].copy_from_slice(&0xdead_beef_cafe_babeu64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                admin,
                escape::RM_ALLOC_MEMORY,
                &mut admin_top,
                &mut []
            ),
            0
        );
        assert_eq!(node.server.object(cl_admin, 0x40c2).unwrap().class, 0xc2);
        assert_eq!(u64::from_le_bytes(admin_top[24..32].try_into().unwrap()), 0);
        assert!(u64::from_le_bytes(admin_top[32..40].try_into().unwrap()) > 0);

        // Non-admin caller falls back on INSUFFICIENT_PERMISSIONS to `0x70` + FB query, with zeroed address.
        let mut user_top = [0u8; 0x38];
        user_top[0..4].copy_from_slice(&cl_user.to_le_bytes());
        user_top[4..8].copy_from_slice(&dev_user.to_le_bytes());
        user_top[8..12].copy_from_slice(&0x4070u32.to_le_bytes());
        user_top[12..16].copy_from_slice(&memory::CLASS_VIDEO.to_le_bytes());
        user_top[16..20].copy_from_slice(&(1u32 << 16).to_le_bytes()); // ALLOC_NONE
        user_top[24..32].copy_from_slice(&0xdead_beef_cafe_babeu64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                non_admin,
                escape::RM_ALLOC_MEMORY,
                &mut user_top,
                &mut []
            ),
            0
        );
        assert_eq!(node.server.object(cl_user, 0x4070).unwrap().class, 0x70);
        assert_eq!(u64::from_le_bytes(user_top[24..32].try_into().unwrap()), 0);
        assert_eq!(
            u64::from_le_bytes(user_top[32..40].try_into().unwrap()),
            (0x3_0000_0000u64 - (0x4_4780u64 << 10)) - 1
        );
    }

    #[test]
    fn r2_fb_info_gv100_ltc_16_and_gr_info_rejects_unverified_indices() {
        use crate::rmapi::gpu::{fb_info_v2_with_heap, gr_info_for_arch};

        // R2-T7: legacy GV100 fb_info_v2 wrapper derives topology from FbGeometry::gv100_default()
        // so index 0x22 (LTC_COUNT) reports 16, matching fb_info_v2_for_gpu.
        let bars = PciBars {
            bar0: 0xde00_0000,
            bar0_size: 0x100_0000,
            bar1: 0x40_0000_0000,
            bar1_size: 0x8_0000_0000,
            bar2: 0x48_0000_0000,
            bar2_size: 0x200_0000,
        };
        let mut fb_params = [0u8; 4 + 4 + 2 * 8];
        fb_params[0..4].copy_from_slice(&2u32.to_le_bytes());
        fb_params[4..8].copy_from_slice(&0x22u32.to_le_bytes()); // LTC_COUNT
        fb_params[12..16].copy_from_slice(&0x19u32.to_le_bytes()); // FBP_COUNT
        assert_eq!(
            fb_info_v2_with_heap(&bars, 0x8_0000_0000, None, 0, &mut fb_params),
            status::OK
        );
        assert_eq!(u32::from_le_bytes(fb_params[8..12].try_into().unwrap()), 16);
        assert_eq!(u32::from_le_bytes(fb_params[16..20].try_into().unwrap()), 8);

        // R2-T8: gr_info_for_arch accepts verified indices 0x00..=0x39 and rejects unverified
        // indices 0x3a..=0x3e (and count > 0x3a) with INVALID_ARGUMENT.
        let fs = GrFloorsweeping {
            gpc_mask: 0x3f,
            tpc_masks: [0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0, 0],
        };
        let mut ok_params = [0u8; 16];
        ok_params[0..4].copy_from_slice(&1u32.to_le_bytes());
        ok_params[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut ok_nested = [0u8; 8];
        ok_nested[0..4].copy_from_slice(&0x39u32.to_le_bytes());
        assert_eq!(
            gr_info_for_arch([0x140, 0, 0], &fs, &ok_params, &mut ok_nested),
            status::OK
        );
        for bad_idx in 0x3au32..=0x3eu32 {
            let mut bad_nested = [0u8; 8];
            bad_nested[0..4].copy_from_slice(&bad_idx.to_le_bytes());
            assert_eq!(
                gr_info_for_arch([0x140, 0, 0], &fs, &ok_params, &mut bad_nested),
                status::INVALID_ARGUMENT
            );
        }
        let mut too_many = [0u8; 16];
        too_many[0..4].copy_from_slice(&0x3bu32.to_le_bytes());
        too_many[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut big_nested = [0u8; 0x3b * 8];
        assert_eq!(
            gr_info_for_arch([0x140, 0, 0], &fs, &too_many, &mut big_nested),
            status::INVALID_ARGUMENT
        );
    }

    #[test]
    fn r2_multi_gpu_alloc_dma_va_explicit_vas_pdb_and_shared_device_pdb_propagation() {
        let mut node = Box::new(Node::new());
        let gpu0 = 0x1080u32;
        let gpu1 = 0x1081u32;
        node.gpus.add(ga106(0, gpu0)).unwrap();
        node.gpus.add(ga106(1, gpu1)).unwrap();
        node.gpu_open(0).unwrap();
        node.gpu_open(1).unwrap();
        let who = caller(80, false, 3);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl1 = root(&mut node, &who);
        let cl2 = root(&mut node, &who);
        let cl3 = root(&mut node, &who);
        let cl4 = root(&mut node, &who);

        // Client 1 allocates Device on GPU 0 (instance 0) and Device on GPU 1 (instance 1).
        let (st, dev0) = alloc(&mut node, &who, cl1, CLASS_DEVICE, &device_block(cl1));
        assert_eq!(st, 0);
        let mut dev1_p = device_block(cl1);
        dev1_p[0..4].copy_from_slice(&1u32.to_le_bytes()); // deviceId = 1 (gpu1)
        dev1_p[48] = 0; // VAMODE_OPTIONAL so GPU_DEVICE_DEFAULT (index = 3) alias is valid
        let dev1 = 0x8002u32;
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl1,
                cl1,
                dev1,
                CLASS_DEVICE,
                &mut dev1_p,
            ),
            0
        );

        // R2-T11: Client 2 shares Client 1's GPU 1 Device (`hClientShare = cl1`).
        // Client 4 has a distinct GPU 1 Device (no share).
        let mut dev2_p = device_block(cl1);
        dev2_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        dev2_p[4..8].copy_from_slice(&cl1.to_le_bytes()); // hClientShare = cl1
        let dev2 = 0x8003u32;
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl2,
                cl2,
                dev2,
                CLASS_DEVICE,
                &mut dev2_p,
            ),
            0
        );
        let mut dev4_p = device_block(cl4);
        dev4_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        let dev4 = 0x8005u32;
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl4,
                cl4,
                dev4,
                CLASS_DEVICE,
                &mut dev4_p,
            ),
            0
        );

        // R2-T10: Explicit internally owned 0x90f1 VA space without a registered page directory
        // MUST return OBJECT_NOT_FOUND even when the Device has default_pdb == None!
        let mut vas_new_p = [0u8; 56];
        vas_new_p[8..16].copy_from_slice(&0x0000_0100_0000_0000u64.to_le_bytes());
        vas_new_p[40..48].copy_from_slice(&0x0000_0000_0010_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl1,
                dev1,
                0x9010,
                0x90f1,
                &mut vas_new_p,
            ),
            0
        );
        assert_eq!(
            node.classes
                .resolve_space_page_dir_checked_with_gpu(cl1, 0x9010, dev1, 0),
            Err(status::OBJECT_NOT_FOUND)
        );

        // R2-T11: Setting default_pdb on dev1 propagates to existing sharing dev2, leaves distinct
        // dev4 untouched, and a later sharing Device (cl3/dev3) inherits default_pdb at creation!
        let pdb1 = PageDir {
            address: 0x4400_0000,
            entries: 512,
            sysmem: false,
        };
        assert_eq!(
            node.classes
                .set_device_default_directory(cl1, dev1, Some(pdb1)),
            status::OK
        );
        assert_eq!(node.classes.device_default_directory(cl1, dev1), Some(pdb1));
        assert_eq!(node.classes.device_default_directory(cl2, dev2), Some(pdb1));
        assert_eq!(node.classes.device_default_directory(cl4, dev4), None);

        let mut dev3_p = device_block(cl1);
        dev3_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        dev3_p[4..8].copy_from_slice(&cl1.to_le_bytes()); // hClientShare = cl1
        let dev3 = 0x8004u32;
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl3,
                cl3,
                dev3,
                CLASS_DEVICE,
                &mut dev3_p,
            ),
            0
        );
        assert_eq!(node.classes.device_default_directory(cl3, dev3), Some(pdb1));
        assert_eq!(
            node.classes
                .resolve_space_page_dir_checked_with_gpu(cl3, 0, dev3, 0),
            Ok(Some((gpu1, pdb1)))
        );

        // R2-T9: Client 1 creates an explicit DeviceDefault alias (`index = 3`) on GPU 1 and
        // reserves the first dynamic VA window [0x1_0000_0000, 0x1_0000_ffff] via that alias.
        // Dynamic DMA allocation (`space == 0`) on GPU 1 must look up GPU 1's `default_space_id`
        // (not GPU 0's `dev0`) and therefore skip the reserved VA on GPU 1!
        let _ = dev0;
        let mut alias_p = [0u8; 56];
        alias_p[0..4].copy_from_slice(&3u32.to_le_bytes()); // GPU_DEVICE_DEFAULT
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl1,
                dev1,
                0x9020,
                0x90f1,
                &mut alias_p,
            ),
            0
        );
        // First slot of the dynamic allocator window (`DYN_VA_BASE`).
        let first_dyn_va = 0x1_2000_0000u64;
        assert!(node
            .classes
            .memory
            .record_dma_va_transactional(
                cl1,
                0x9020,
                0x7001,
                0x3e01,
                first_dyn_va,
                0x1_0000,
                0x1_0000,
                true,
                None,
            )
            .is_some());
        let dev1_sid = node.classes.device_default_space_id(cl1, dev1);
        let (alloc_va, _) = node
            .classes
            .alloc_dma_va(
                cl1, 0, 0x7002, 0x3e02, gpu1, 0, dev1_sid, 0x1_0000, 0x1_0000, None,
            )
            .expect("dynamic VA allocation on GPU 1");
        assert!(
            alloc_va >= first_dyn_va + 0x1_0000,
            "GPU 1 dynamic VA {alloc_va:#x} must not overlap GPU 1 default-space alias reservation"
        );
    }

    #[test]
    fn r2_compr_any_fallback_rusd_synthetic_buffer_and_oversized_unmap_clamp() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1082u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(82, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();
        eng.reject_compressible_scrub = true;

        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);
        let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        // R2-T12a: COMPR_ANY color VRAM allocation falls back to uncompressed 0x06 when engine
        // cannot perform compression-aware scrubbing, clearing compression bits in attr and
        // scrubbing with 0x06.
        let mut color_any = [0u8; memory::PARAMS];
        color_any[0..4].copy_from_slice(&0x474c_0000u32.to_le_bytes());
        color_any[24..28].copy_from_slice(&((2u32 << 23) | (2u32 << 12)).to_le_bytes()); // PAGE_64K | COMPR_ANY
        color_any[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x4010,
                memory::CLASS_VIDEO,
                &mut color_any,
            ),
            0
        );
        assert_eq!(
            u32::from_le_bytes(color_any[32..36].try_into().unwrap()),
            0x06
        );
        assert_eq!(
            (u32::from_le_bytes(color_any[24..28].try_into().unwrap()) >> 12) & 3,
            0
        );
        assert_eq!(
            u32::from_le_bytes(color_any[28..32].try_into().unwrap()) & 3,
            1
        );
        assert_eq!(eng.scrub_kinds.last().map(|&(_, _, _, k)| k), Some(0x06));

        // R2-T12b: COMPR_ANY Z24S8 depth VRAM allocation falls back to uncompressed 0x03.
        let mut depth_any = [0u8; memory::PARAMS];
        depth_any[0..4].copy_from_slice(&0x474c_0000u32.to_le_bytes());
        depth_any[4..8].copy_from_slice(&1u32.to_le_bytes()); // NVOS32_TYPE_DEPTH
        depth_any[24..28].copy_from_slice(&((2u32 << 23) | 0x000a_2004u32).to_le_bytes()); // PAGE_64K | Z24S8 | COMPR_ANY
        depth_any[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x4011,
                memory::CLASS_VIDEO,
                &mut depth_any,
            ),
            0
        );
        assert_eq!(
            u32::from_le_bytes(depth_any[32..36].try_into().unwrap()),
            0x03
        );
        assert_eq!(
            (u32::from_le_bytes(depth_any[24..28].try_into().unwrap()) >> 12) & 3,
            0
        );
        assert_eq!(eng.scrub_kinds.last().map(|&(_, _, _, k)| k), Some(0x03));

        // R2-T12c: COMPR_REQUIRED fails closed with NOT_SUPPORTED when engine cannot scrub
        // compressible kinds.
        let mut color_req = [0u8; memory::PARAMS];
        color_req[0..4].copy_from_slice(&0x474c_0000u32.to_le_bytes());
        color_req[24..28].copy_from_slice(&((2u32 << 23) | (1u32 << 12)).to_le_bytes()); // PAGE_64K | COMPR_REQUIRED
        color_req[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x4012,
                memory::CLASS_VIDEO,
                &mut color_req,
            ),
            status::NOT_SUPPORTED.0
        );
        assert!(node.classes.memory.find(cl, 0x4012).is_none());

        // R2-T13: A live engine with no shared RUSD buffer gets a zeroed per-object buffer
        // (pre-#702 behaviour); the kernel live engine never supplies one, and NOT_SUPPORTED made
        // cuInit fail.
        let mut rusd_p = [0u8; 8];
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                sub,
                0xde10,
                memory::CLASS_USER_SHARED_DATA,
                &mut rusd_p,
            ),
            0
        );
        assert!(node.classes.memory.find(cl, 0xde10).is_some());
        assert!(eng.rusd_polls.is_empty());
        let mut no_eng = NoEngine;
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut no_eng,
                who,
                cl,
                sub,
                0xde11,
                memory::CLASS_USER_SHARED_DATA,
                &mut rusd_p,
            ),
            0
        );
        assert!(node.classes.memory.find(cl, 0xde11).is_some());

        // R2-T15: Oversized RM_UNMAP_MEMORY_DMA (`size > rec.size`) clamps to `rec.size`,
        // unmaps `rec.size`, removes the record, and returns OK.
        let mut dma_p = [0u8; 24];
        dma_p[8..16].copy_from_slice(&0x10_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev, 0x7050, 0x70, &mut dma_p),
            0
        );
        let mut map_top = [0u8; 0x40];
        map_top[0..4].copy_from_slice(&cl.to_le_bytes());
        map_top[4..8].copy_from_slice(&dev.to_le_bytes());
        map_top[8..12].copy_from_slice(&0x7050u32.to_le_bytes());
        map_top[12..16].copy_from_slice(&0x4010u32.to_le_bytes());
        map_top[24..32].copy_from_slice(&0x1_0000u64.to_le_bytes()); // length = 64 KiB
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut [],
            ),
            0
        );
        let mapped_va = u64::from_le_bytes(map_top[0x30..0x38].try_into().unwrap());
        let mut unmap_top = [0u8; 0x30];
        unmap_top[0..4].copy_from_slice(&cl.to_le_bytes());
        unmap_top[4..8].copy_from_slice(&dev.to_le_bytes());
        unmap_top[8..12].copy_from_slice(&0x7050u32.to_le_bytes());
        unmap_top[12..16].copy_from_slice(&0x4010u32.to_le_bytes());
        unmap_top[24..32].copy_from_slice(&mapped_va.to_le_bytes());
        unmap_top[32..40].copy_from_slice(&0x4_0000u64.to_le_bytes()); // oversized 256 KiB > 64 KiB
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x58,
                &mut unmap_top,
                &mut [],
            ),
            0
        );
        assert_eq!(eng.unmaps.last(), Some(&(gpu_id, 0, mapped_va, 0x1_0000)));
        assert!(node
            .classes
            .find_dma_map(cl, 0x7050, 0x4010, mapped_va)
            .is_none());
    }

    #[test]
    fn r3_fb_unverified_indices_vid_heap_info_fallback_and_idle_channels_mode1() {
        use crate::rmapi::gpu::fb_info_v2_with_heap;

        let bars = PciBars {
            bar0: 0xde00_0000,
            bar0_size: 0x100_0000,
            bar1: 0x40_0000_0000,
            bar1_size: 0x1000_0000, // 256 MiB BAR1
            bar2: 0x50_0000_0000,
            bar2_size: 0x200_0000,
        };
        // R3-T1: unverified FB_GET_INFO_V2 indices (0x3c..=0x44) stay rejected with INVALID_ARGUMENT.
        for bad_idx in [0x3cu32, 0x40, 0x44] {
            let mut fb_params = [0u8; 12];
            fb_params[0..4].copy_from_slice(&1u32.to_le_bytes());
            fb_params[4..8].copy_from_slice(&bad_idx.to_le_bytes());
            assert_eq!(
                fb_info_v2_with_heap(&bars, 0x2_0000_0000, None, 0, &mut fb_params),
                status::INVALID_ARGUMENT
            );
        }

        // R3-T7: NVOS32_FUNCTION_INFO (5) fallback when `gpu.video` is `None` uses
        // `gpu.vram_total_bytes` rather than falling back to 32 GiB via BAR1 < 1 GiB.
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1080u32;
        let mut g = ga106(0, gpu_id);
        {
            let f = g.facts.as_mut().unwrap();
            f.video = None;
            f.vram_total_bytes = 0x2_0000_0000; // 8 GiB
            f.bars = Some(bars);
        }
        node.gpus.add(g).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(80, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();
        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);

        let mut info_top = [0u8; 0xb8];
        info_top[0..4].copy_from_slice(&cl.to_le_bytes());
        info_top[4..8].copy_from_slice(&dev.to_le_bytes());
        info_top[8..12].copy_from_slice(&5u32.to_le_bytes()); // NVOS32_FUNCTION_INFO
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_VID_HEAP_CONTROL,
                &mut info_top,
                &mut [],
            ),
            0
        );
        let expected_heap = 0x2_0000_0000u64 - (0x4_4780u64 << 10);
        assert_eq!(
            u64::from_le_bytes(info_top[0x18..0x20].try_into().unwrap()),
            expected_heap
        );
        assert_eq!(
            u64::from_le_bytes(info_top[0x20..0x28].try_into().unwrap()),
            expected_heap
        );

        // R3-T8: RM_IDLE_CHANNELS mode 0 (num_channels == 0) returns OK, num_channels != 0
        // returns NOT_SUPPORTED, and mode 1 returns NOT_SUPPORTED rather than immediate TIMEOUT.
        let mut idle_ok = [0u8; 0x38];
        idle_ok[0..4].copy_from_slice(&cl.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_IDLE_CHANNELS,
                &mut idle_ok,
                &mut [],
            ),
            0
        );
        let mut idle_m1 = [0u8; 0x38];
        idle_m1[0..4].copy_from_slice(&cl.to_le_bytes());
        idle_m1[4..8].copy_from_slice(&dev.to_le_bytes());
        idle_m1[8..12].copy_from_slice(&0x9999u32.to_le_bytes());
        idle_m1[40..44].copy_from_slice(&(1u32 << 4).to_le_bytes()); // mode 1
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_IDLE_CHANNELS,
                &mut idle_m1,
                &mut [],
            ),
            status::OBJECT_NOT_FOUND.0
        );

        // Mode-1 with a valid native channel on the named device reaches the fail-closed
        // NOT_SUPPORTED branch (rather than returning OBJECT_NOT_FOUND or immediate TIMEOUT).
        let mut v_node = Box::new(Node::new());
        let mut vg = v100(0);
        vg.facts.as_mut().unwrap().video = Some(VideoRegion {
            base: 0x1000_0000,
            last: 0x1_0fff_ffff,
        });
        v_node.gpus.add(vg).unwrap();
        v_node.gpu_open(0).unwrap();
        let mut v_os = TestOs::default();
        let mut v_eng = TestEngine::active();
        v_eng.allow_channel_alloc = true;
        let v_cl = root(&mut v_node, &who);
        let mut v_dev_p = device_block(v_cl);
        v_dev_p[48] = 0; // default VA space
        let (st, v_dev) = alloc(&mut v_node, &who, v_cl, CLASS_DEVICE, &v_dev_p);
        assert_eq!(st, 0);
        let mut userd_p = [0u8; memory::PARAMS];
        userd_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        userd_p[24..28].copy_from_slice(&0x0002_0000u32.to_le_bytes()); // contiguous VRAM
        userd_p[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut v_node,
                &mut v_os,
                &mut v_eng,
                who,
                v_cl,
                v_dev,
                0x4001,
                memory::CLASS_VIDEO,
                &mut userd_p,
            ),
            0
        );
        let mut ch_p = [0u8; crate::rmapi::channel::CHANNEL_PARAMS];
        ch_p[4..8].copy_from_slice(&0x4001u32.to_le_bytes()); // hObjectBuffer
        ch_p[8..16].copy_from_slice(&0x2_0040_0000u64.to_le_bytes()); // gpFifoOffset
        ch_p[16..20].copy_from_slice(&0x400u32.to_le_bytes()); // gpFifoEntries
        ch_p[32..36].copy_from_slice(&0x4001u32.to_le_bytes()); // hUserdMemory[0]
        assert_eq!(
            alloc_with(
                &mut v_node,
                &mut v_os,
                &mut v_eng,
                who,
                v_cl,
                v_dev,
                0x5001,
                crate::rmapi::channel::CLASS_CHANNEL,
                &mut ch_p,
            ),
            0
        );
        assert!(v_node.classes.channels.channel(v_cl, 0x5001).is_some());
        let mut idle_valid_m1 = [0u8; 0x38];
        idle_valid_m1[0..4].copy_from_slice(&v_cl.to_le_bytes());
        idle_valid_m1[4..8].copy_from_slice(&v_dev.to_le_bytes());
        idle_valid_m1[8..12].copy_from_slice(&0x5001u32.to_le_bytes());
        idle_valid_m1[40..44].copy_from_slice(&(1u32 << 4).to_le_bytes()); // mode 1
        assert_eq!(
            run_escape(
                &mut v_node,
                &mut v_os,
                &mut v_eng,
                who,
                escape::RM_IDLE_CHANNELS,
                &mut idle_valid_m1,
                &mut [],
            ),
            status::NOT_SUPPORTED.0
        );
    }

    /// A channel of a device in single-space mode programs the limit of the device's
    /// default space at 0x208 whether it names that space with `hVASpace` 0 or with its
    /// index-3 alias (#1185). Stock resolves both to `pDevice->pVASpace` and
    /// `kgmmuInstBlkVaLimitGet` stores its `vasLimit | 0xfff`: 40 bits on a version 1
    /// chip, whose `NV_RAMIN_ADR_LIMIT_HI` is bits 7:0 (gm107 `dev_ram.h`), 49 on GV100.
    #[test]
    fn channel_limit_is_the_device_default_for_both_selectors() {
        for (boot0, device_id, limit) in [
            (0x1170_00a2u32, 0x13bdu32, 0xff_ffff_ffffu64), // GM107, Tesla M10
            (0x1400_00a1, 0x1db5, 0x1_ffff_ffff_ffff),      // GV100
        ] {
            let mut node = Box::new(Node::new());
            let mut gpu = v100(0);
            let mut facts = GpuFacts::new(boot0, device_id << 16 | 0x10de, 0x1249_10de, 0xa1);
            facts.video = Some(VideoRegion {
                base: 0x1000_0000,
                last: 0x1_0fff_ffff,
            });
            gpu.facts = Some(facts);
            node.gpus.add(gpu).unwrap();
            node.gpu_open(0).unwrap();
            let who = caller(10, false, 1);
            let mut os = TestOs::default();
            let mut eng = TestEngine::active();
            eng.allow_channel_alloc = true;
            let cl = root(&mut node, &who);
            let mut dev_p = device_block(cl);
            dev_p[48] = 0; // default VA space
            let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_p);
            assert_eq!(st, 0);
            let mut alias_p = [0u8; crate::rmapi::vaspace::PARAMS_BYTES];
            alias_p[0..4].copy_from_slice(&3u32.to_le_bytes()); // index 3: the device default
            alias_p[40..48].copy_from_slice(&0x10_0000u64.to_le_bytes());
            assert_eq!(
                alloc_with(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    cl,
                    dev,
                    0x9001,
                    crate::rmapi::vaspace::CLASS_VASPACE,
                    &mut alias_p,
                ),
                0
            );
            let mut userd_p = [0u8; memory::PARAMS];
            userd_p[0..4].copy_from_slice(&1u32.to_le_bytes());
            userd_p[24..28].copy_from_slice(&0x0002_0000u32.to_le_bytes()); // contiguous VRAM
            userd_p[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
            assert_eq!(
                alloc_with(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    cl,
                    dev,
                    0x4001,
                    memory::CLASS_VIDEO,
                    &mut userd_p,
                ),
                0
            );
            for (handle, space) in [(0x5001u32, 0u32), (0x5002, 0x9001)] {
                let mut ch_p = [0u8; crate::rmapi::channel::CHANNEL_PARAMS];
                ch_p[4..8].copy_from_slice(&0x4001u32.to_le_bytes()); // hObjectBuffer
                ch_p[8..16].copy_from_slice(&0x2_0040_0000u64.to_le_bytes()); // gpFifoOffset
                ch_p[16..20].copy_from_slice(&0x400u32.to_le_bytes()); // gpFifoEntries
                ch_p[0x1c..0x20].copy_from_slice(&space.to_le_bytes()); // hVASpace
                ch_p[32..36].copy_from_slice(&0x4001u32.to_le_bytes()); // hUserdMemory[0]
                assert_eq!(
                    alloc_with(
                        &mut node,
                        &mut os,
                        &mut eng,
                        who,
                        cl,
                        dev,
                        handle,
                        crate::rmapi::channel::CLASS_CHANNEL,
                        &mut ch_p,
                    ),
                    0,
                    "boot0 {boot0:#x} hVASpace {space:#x}"
                );
            }
            assert_eq!(eng.address_limits, [limit; 2], "boot0 {boot0:#x}");
        }
    }

    #[test]
    fn r3_unconfirmed_exact_remap_retires_live_record_and_wildcard_unmap_frees_va_table() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1081u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(81, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);

        let mut vid_p = [0u8; memory::PARAMS];
        vid_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        vid_p[24..28].copy_from_slice(&0x0002_0000u32.to_le_bytes());
        vid_p[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x4001,
                memory::CLASS_VIDEO,
                &mut vid_p,
            ),
            0
        );
        let mut dyn_p = [0u8; 24];
        dyn_p[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev, 0x7001, 0x70, &mut dyn_p),
            0
        );

        // R3-T2: Map at a fixed VA, then perform an exact remap that fails unconfirmed.
        let fixed_va = 0x2_2000_0000u64;
        let mut map_top = [0u8; 0x40];
        map_top[0..4].copy_from_slice(&cl.to_le_bytes());
        map_top[4..8].copy_from_slice(&dev.to_le_bytes());
        map_top[8..12].copy_from_slice(&0x7001u32.to_le_bytes());
        map_top[12..16].copy_from_slice(&0x4001u32.to_le_bytes());
        map_top[0x18..0x20].copy_from_slice(&0x1_0000u64.to_le_bytes());
        map_top[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes()); // FLAG_DMA_OFFSET_FIXED
        map_top[0x30..0x38].copy_from_slice(&fixed_va.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        assert!(node
            .classes
            .find_dma_map(cl, 0x7001, 0x4001, fixed_va)
            .is_some());

        // Exact remap fails unconfirmed: live record must be retired in-place into pending_cleanup
        // (never leaving both a live record and a pending_cleanup record for the same VA).
        eng.fail_map_unconfirmed = true;
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            status::TIMEOUT.0
        );
        eng.fail_map_unconfirmed = false;
        assert!(node
            .classes
            .find_dma_map(cl, 0x7001, 0x4001, fixed_va)
            .is_none());
        // Attempting another map at the same VA must be rejected while cleanup still cannot be confirmed.
        eng.fail_unmap = true;
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            status::INVALID_ARGUMENT.0
        );
        eng.fail_unmap = false;
        // Drain pending cleanups: hardware unmaps once, pending record clears, VA is reusable.
        eng.unmaps.clear();
        {
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert_eq!(eng.unmaps, vec![(gpu_id, 0, fixed_va, 0x1_0000)]);
        assert!(node
            .classes
            .memory
            .take_dma_va(cl, 0, 0x7001, 0x4001, fixed_va, 0)
            .unwrap()
            .is_none());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );

        // R3-T6: Wildcard RM_UNMAP_MEMORY_DMA (`hMemory == 0`) must remove BOTH the dma_maps
        // record AND the `classes.memory` DmaMapping entry (using `rec.memory`).
        let mut dyn_map = [0u8; 0x40];
        dyn_map[0..4].copy_from_slice(&cl.to_le_bytes());
        dyn_map[4..8].copy_from_slice(&dev.to_le_bytes());
        dyn_map[8..12].copy_from_slice(&0x7001u32.to_le_bytes());
        dyn_map[12..16].copy_from_slice(&0x4001u32.to_le_bytes());
        dyn_map[0x18..0x20].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut dyn_map,
                &mut []
            ),
            0
        );
        let dyn_va = u64::from_le_bytes(dyn_map[0x30..0x38].try_into().unwrap());
        let mut wild_unmap = [0u8; 0x30];
        wild_unmap[0..4].copy_from_slice(&cl.to_le_bytes());
        wild_unmap[4..8].copy_from_slice(&dev.to_le_bytes());
        wild_unmap[8..12].copy_from_slice(&0x7001u32.to_le_bytes());
        wild_unmap[12..16].copy_from_slice(&0u32.to_le_bytes()); // wildcard hMemory == 0
        wild_unmap[24..32].copy_from_slice(&dyn_va.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x58,
                &mut wild_unmap,
                &mut []
            ),
            0
        );
        assert!(node
            .classes
            .find_dma_map(cl, 0x7001, 0x4001, dyn_va)
            .is_none());
        // DmaMapping entry must already have been consumed by wildcard unmap.
        assert!(node
            .classes
            .memory
            .take_dma_va(cl, 0, 0x7001, 0x4001, dyn_va, 0)
            .unwrap()
            .is_none());
    }

    #[test]
    fn r3_live_dma_excludes_cross_client_virtual_alloc_dup_rusd_poll_and_export_scrub() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1082u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who1 = caller(82, false, 1);
        let who2 = caller(83, false, 1);
        let mut os = TestOs::default();
        let fd_owner_a = 0x9000_0001u64;
        let fd_owner_b = 0x9000_0002u64;
        os.ctl_fds.push((11, fd_owner_a));
        os.ctl_fds.push((12, fd_owner_b));
        let mut eng = TestEngine::active();
        eng.rusd_backing = Some((gpu_id, 0xfeed_face));

        let cl1 = root(&mut node, &who1);
        let (st, dev1) = alloc(&mut node, &who1, cl1, CLASS_DEVICE, &device_block(cl1));
        assert_eq!(st, 0);
        let (st, sub1) = alloc(&mut node, &who1, dev1, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        let cl2 = root(&mut node, &who2);
        let mut dev2_p = device_block(cl2);
        dev2_p[48] = 0; // default VA mode so handle 0 uses device-default VA space
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who2,
                cl2,
                cl2,
                0x8002,
                CLASS_DEVICE,
                &mut dev2_p,
            ),
            0
        );
        let dev2 = 0x8002u32;

        // R3-T4: Two clients with distinct default_space_id values share the same hardware root
        // (`space_pdb == 0`). Client 1's live `0x70` DMA map must exclude Client 2's fixed `0x50a0`
        // reservation at that VA until Client 1 unmaps it.
        let mut vid1 = [0u8; memory::PARAMS];
        vid1[0..4].copy_from_slice(&1u32.to_le_bytes());
        vid1[24..28].copy_from_slice(&0x0002_0000u32.to_le_bytes());
        vid1[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                cl1,
                dev1,
                0x4001,
                memory::CLASS_VIDEO,
                &mut vid1,
            ),
            0
        );
        let mut dyn1 = [0u8; 24];
        dyn1[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who1, cl1, dev1, 0x7001, 0x70, &mut dyn1),
            0
        );
        let shared_va = 0x2_4000_0000u64;
        let mut map1 = [0u8; 0x40];
        map1[0..4].copy_from_slice(&cl1.to_le_bytes());
        map1[4..8].copy_from_slice(&dev1.to_le_bytes());
        map1[8..12].copy_from_slice(&0x7001u32.to_le_bytes());
        map1[12..16].copy_from_slice(&0x4001u32.to_le_bytes());
        map1[0x18..0x20].copy_from_slice(&0x1_0000u64.to_le_bytes());
        map1[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes());
        map1[0x30..0x38].copy_from_slice(&shared_va.to_le_bytes());
        assert_eq!(
            run_escape(&mut node, &mut os, &mut eng, who1, 0x57, &mut map1, &mut []),
            0
        );
        let mut virt2 = [0u8; memory::PARAMS];
        virt2[0..4].copy_from_slice(&1u32.to_le_bytes());
        virt2[8..12].copy_from_slice(&(memory::FLAG_VIRTUAL | memory::FLAG_FIXED).to_le_bytes());
        virt2[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        virt2[80..88].copy_from_slice(&shared_va.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who2,
                cl2,
                dev2,
                0x50b1,
                memory::CLASS_VIRTUAL,
                &mut virt2,
            ),
            status::INSUFFICIENT_RESOURCES.0
        );
        let mut unmap1 = [0u8; 0x30];
        unmap1[0..4].copy_from_slice(&cl1.to_le_bytes());
        unmap1[4..8].copy_from_slice(&dev1.to_le_bytes());
        unmap1[8..12].copy_from_slice(&0x7001u32.to_le_bytes());
        unmap1[12..16].copy_from_slice(&0x4001u32.to_le_bytes());
        unmap1[24..32].copy_from_slice(&shared_va.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                0x58,
                &mut unmap1,
                &mut []
            ),
            0
        );
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who2,
                cl2,
                dev2,
                0x50b1,
                memory::CLASS_VIRTUAL,
                &mut virt2,
            ),
            0
        );

        // R3-T5: RM_DUP_OBJECT of a CLASS_USER_SHARED_DATA (`0x00de`) handle preserves poll state
        // for the duplicated alias; freeing either handle preserves the surviving handle's mask.
        let mut rusd_p = [0u8; 8];
        rusd_p[0..8].copy_from_slice(&0x05u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                cl1,
                sub1,
                0xde01,
                memory::CLASS_USER_SHARED_DATA,
                &mut rusd_p,
            ),
            0
        );
        assert_eq!(eng.rusd_polls.last(), Some(&(gpu_id, 0x05)));
        let mut dup_top = [0u8; 28];
        dup_top[0..4].copy_from_slice(&cl1.to_le_bytes());
        dup_top[4..8].copy_from_slice(&sub1.to_le_bytes());
        dup_top[8..12].copy_from_slice(&0xde02u32.to_le_bytes());
        dup_top[12..16].copy_from_slice(&cl1.to_le_bytes());
        dup_top[16..20].copy_from_slice(&0xde01u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_DUP_OBJECT,
                &mut dup_top,
                &mut [],
            ),
            0
        );
        // Immediately after duplication, the alias must inherit the source's poll mask (0x05).
        assert_eq!(
            node.classes.find_user_shared_data_poll(cl1, 0xde02),
            Some((gpu_id, 0x05))
        );
        // Control 0x00de_0001 on the duplicated handle succeeds and unions masks (0x05 | 0x0c = 0x0d).
        let mut ctrl_top = [0u8; 32];
        ctrl_top[0..4].copy_from_slice(&cl1.to_le_bytes());
        ctrl_top[4..8].copy_from_slice(&0xde02u32.to_le_bytes());
        ctrl_top[8..12].copy_from_slice(&ctrl_ext10::CMD_CLS_00DE_0001.to_le_bytes());
        ctrl_top[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
        ctrl_top[24..28].copy_from_slice(&8u32.to_le_bytes());
        let mut mask_req = [0u8; 8];
        mask_req[0..8].copy_from_slice(&0x0cu64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_CONTROL,
                &mut ctrl_top,
                &mut mask_req,
            ),
            0
        );
        assert_eq!(eng.rusd_polls.last(), Some(&(gpu_id, 0x0d)));
        // Free original handle 0xde01: surviving alias 0xde02 retains mask 0x0c and shared pages.
        let mut free_top = [0u8; 16];
        free_top[0..4].copy_from_slice(&cl1.to_le_bytes());
        free_top[4..8].copy_from_slice(&sub1.to_le_bytes());
        free_top[8..12].copy_from_slice(&0xde01u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert_eq!(eng.rusd_polls.last(), Some(&(gpu_id, 0x0c)));
        assert!(os.released_shared.is_empty());
        // Free surviving alias 0xde02: poll union drops to 0 and shared pages are released.
        free_top[8..12].copy_from_slice(&0xde02u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert_eq!(eng.rusd_polls.last(), Some(&(gpu_id, 0)));
        assert_eq!(os.released_shared, vec![0xfeed_face]);

        // R3-T10: Final release of exported VRAM (via FD close and via export-slot overwrite)
        // submits `async_scrub_video_memory` for each VRAM extent before releasing the backing.
        let vram_offset = match node.classes.memory.find(cl1, 0x4001).unwrap().backing {
            Backing::Video { offset, .. } => offset,
            other => panic!("expected Video backing, got {other:?}"),
        };
        let mut exp_top = [0u8; 32];
        exp_top[0..4].copy_from_slice(&cl1.to_le_bytes());
        exp_top[4..8].copy_from_slice(&cl1.to_le_bytes());
        exp_top[8..12].copy_from_slice(&0x0000_3d05u32.to_le_bytes()); // CMD_OS_UNIX_EXPORT_OBJECT_TO_FD
        exp_top[16..24].copy_from_slice(&0x7ffe_3000u64.to_le_bytes());
        exp_top[24..28].copy_from_slice(&24u32.to_le_bytes());
        let mut exp_p = [0u8; 24];
        exp_p[0..4].copy_from_slice(&1u32.to_le_bytes()); // obj_type = 1
        exp_p[4..8].copy_from_slice(&dev1.to_le_bytes());
        exp_p[12..16].copy_from_slice(&0x4001u32.to_le_bytes());
        exp_p[16..20].copy_from_slice(&11i32.to_le_bytes()); // fd = 11 -> fd_owner_a
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_CONTROL,
                &mut exp_top,
                &mut exp_p,
            ),
            0
        );
        // Free client's handle 0x4001: export FD still pins the backing, so NO async scrub yet.
        eng.async_scrubs.clear();
        free_top[4..8].copy_from_slice(&dev1.to_le_bytes());
        free_top[8..12].copy_from_slice(&0x4001u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert!(eng.async_scrubs.is_empty());
        // Close export FD: last pin drops -> async_scrub_video_memory must be submitted.
        node.close_full(&mut os, &mut eng, fd_owner_a);
        assert_eq!(eng.async_scrubs, vec![(gpu_id, vram_offset, 0x1_0000)]);

        // Also test slot overwrite via CMD_OS_UNIX_EXPORT_OBJECTS_TO_FD (0x0000_3d0b).
        let mut vid_a = [0u8; memory::PARAMS];
        vid_a[0..4].copy_from_slice(&1u32.to_le_bytes());
        vid_a[24..28].copy_from_slice(&0x0002_0000u32.to_le_bytes());
        vid_a[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                cl1,
                dev1,
                0x4002,
                memory::CLASS_VIDEO,
                &mut vid_a,
            ),
            0
        );
        let vram_offset_a = match node.classes.memory.find(cl1, 0x4002).unwrap().backing {
            Backing::Video { offset, .. } => offset,
            other => panic!("expected Video backing, got {other:?}"),
        };
        let mut vid_b = [0u8; memory::PARAMS];
        vid_b[0..4].copy_from_slice(&1u32.to_le_bytes());
        vid_b[24..28].copy_from_slice(&0x0002_0000u32.to_le_bytes());
        vid_b[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                cl1,
                dev1,
                0x4003,
                memory::CLASS_VIDEO,
                &mut vid_b,
            ),
            0
        );
        let mut multi_top = [0u8; 32];
        multi_top[0..4].copy_from_slice(&cl1.to_le_bytes());
        multi_top[4..8].copy_from_slice(&cl1.to_le_bytes());
        multi_top[8..12].copy_from_slice(&0x0000_3d0bu32.to_le_bytes()); // CMD_OS_UNIX_EXPORT_OBJECTS_TO_FD
        multi_top[16..24].copy_from_slice(&0x7ffe_4000u64.to_le_bytes());
        multi_top[24..28].copy_from_slice(&2128u32.to_le_bytes());
        let mut multi_p = vec![0u8; 2128];
        multi_p[0..4].copy_from_slice(&12i32.to_le_bytes()); // fd = 12 -> fd_owner_b
        multi_p[4..8].copy_from_slice(&dev1.to_le_bytes());
        multi_p[8..10].copy_from_slice(&1u16.to_le_bytes()); // max_objects = 1
        multi_p[0x4c..0x50].copy_from_slice(&0x4002u32.to_le_bytes());
        multi_p[0x84c..0x84e].copy_from_slice(&1u16.to_le_bytes()); // num_objects = 1
        multi_p[0x84e..0x850].copy_from_slice(&0u16.to_le_bytes()); // index = 0
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_CONTROL,
                &mut multi_top,
                &mut multi_p,
            ),
            0
        );
        eng.async_scrubs.clear();
        free_top[8..12].copy_from_slice(&0x4002u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert!(eng.async_scrubs.is_empty());
        // Overwrite slot 0 with 0x4003 -> old exported 0x4002 drops last pin and scrubs!
        multi_p[0x4c..0x50].copy_from_slice(&0x4003u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_CONTROL,
                &mut multi_top,
                &mut multi_p,
            ),
            0
        );
        assert_eq!(eng.async_scrubs, vec![(gpu_id, vram_offset_a, 0x1_0000)]);
    }

    #[test]
    fn r4_fb_info_0x6_parity_space_id_pending_cleanup_isolation_and_scrub_fail_closed() {
        // 1. GV100 FB_GET_INFO v1 (0x2080_1301) and v2 (0x2080_1303) agree on index 0x6
        //    (BANK_SWIZZLE_ALIGNMENT): both return NOT_SUPPORTED without a provider while still
        //    populating later indices in the same batch, and both return OK + alignment when set.
        let mut v100_node = Box::new(Node::new());
        let mut v100_gpu = v100(0);
        v100_gpu.facts.as_mut().unwrap().bars = Some(PciBars {
            bar0: 0xa900_0000,
            bar0_size: 0x100_0000,
            bar1: 0x3870_0000_0000,
            bar1_size: 0x4_0000_0000,
            bar2: 0x3874_0000_0000,
            bar2_size: 0x200_0000,
        });
        v100_node.gpus.add(v100_gpu).unwrap();
        v100_node.gpu_open(0).unwrap();
        let who = caller(40, false, 1);
        let cl = root(&mut v100_node, &who);
        let (st, dev) = alloc(&mut v100_node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);
        let (st, sub) = alloc(&mut v100_node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        let run_v2 = |node: &mut Node, indices: &[u32]| -> (u32, Vec<u32>) {
            let mut fb = [0u8; 1028];
            fb[0..4].copy_from_slice(&(indices.len() as u32).to_le_bytes());
            for (i, &idx) in indices.iter().enumerate() {
                fb[4 + 8 * i..8 + 8 * i].copy_from_slice(&idx.to_le_bytes());
            }
            let mut top = [0u8; 32];
            top[0..4].copy_from_slice(&cl.to_le_bytes());
            top[4..8].copy_from_slice(&sub.to_le_bytes());
            top[8..12].copy_from_slice(&CMD_FB_INFO_V2.to_le_bytes());
            top[16..24].copy_from_slice(&0x7ffe_0000u64.to_le_bytes());
            top[24..28].copy_from_slice(&(fb.len() as u32).to_le_bytes());
            let mut writes = UserWrites::default();
            let rc = node.execute_full(
                &mut memory::NoOs,
                &mut crate::rmapi::channel::NoEngine,
                &Call {
                    caller: who,
                    escape: escape::RM_CONTROL,
                    control_node: true,
                },
                &mut top,
                &mut fb,
                &mut [],
                &mut writes,
            );
            assert_eq!(rc, 0);
            let st = u32::from_le_bytes(top[28..32].try_into().unwrap());
            let vals = (0..indices.len())
                .map(|i| u32::from_le_bytes(fb[8 + 8 * i..12 + 8 * i].try_into().unwrap()))
                .collect();
            (st, vals)
        };
        let run_v1 = |node: &mut Node, indices: &[u32]| -> (u32, Vec<u32>) {
            let mut p1 = [0u8; 16];
            p1[0..4].copy_from_slice(&(indices.len() as u32).to_le_bytes());
            p1[8..16].copy_from_slice(&0x7ffe_1000u64.to_le_bytes());
            let mut nested = vec![0u8; 8 * indices.len()];
            for (i, &idx) in indices.iter().enumerate() {
                nested[8 * i..4 + 8 * i].copy_from_slice(&idx.to_le_bytes());
            }
            let mut top = [0u8; 32];
            top[0..4].copy_from_slice(&cl.to_le_bytes());
            top[4..8].copy_from_slice(&sub.to_le_bytes());
            top[8..12].copy_from_slice(&CMD_FB_INFO_V1.to_le_bytes());
            top[16..24].copy_from_slice(&0x7ffe_0000u64.to_le_bytes());
            top[24..28].copy_from_slice(&(p1.len() as u32).to_le_bytes());
            let mut writes = UserWrites::default();
            let rc = node.execute_full(
                &mut memory::NoOs,
                &mut crate::rmapi::channel::NoEngine,
                &Call {
                    caller: who,
                    escape: escape::RM_CONTROL,
                    control_node: true,
                },
                &mut top,
                &mut p1,
                &mut nested,
                &mut writes,
            );
            assert_eq!(rc, 0);
            let st = u32::from_le_bytes(top[28..32].try_into().unwrap());
            let vals = (0..indices.len())
                .map(|i| u32::from_le_bytes(nested[4 + 8 * i..8 + 8 * i].try_into().unwrap()))
                .collect();
            (st, vals)
        };

        let batch = [0x05u32, 0x06, 0x1d, 0x08];
        let (st_v2, vals_v2) = run_v2(&mut v100_node, &batch);
        let (st_v1, vals_v1) = run_v1(&mut v100_node, &batch);
        assert_eq!(st_v2, status::NOT_SUPPORTED.0);
        assert_eq!(st_v1, status::NOT_SUPPORTED.0);
        assert_eq!(vals_v1, vals_v2);
        // Indices after 0x6 (0x1d BAR1_AVAIL_SIZE and 0x08 RAM_SIZE) must still be populated!
        assert!(vals_v2[0] > 0 && vals_v2[2] > 0 && vals_v2[3] > 0);
        assert_eq!(vals_v2[1], 0);

        // When bank_swizzle_alignment IS provided, both v1 and v2 return OK with identical data.
        let v100_gpu_id = v100_node.classes.find(cl, dev).unwrap().gpu_id;
        v100_node.gpus.facts_mut(v100_gpu_id).unwrap().fb_topology = Some(FbTopology {
            bus_width: 4096,
            ram_type: 0xf,
            fbp_count: 8,
            fbp_mask: 0xff,
            ltc_count: 16,
            ltc_mask: 0xffff,
            lts_count: 64,
            l2_size: 6 * 1024 * 1024,
            bank_swizzle_alignment: Some(0x1_0000),
        });
        let (st_v2_ok, vals_v2_ok) = run_v2(&mut v100_node, &batch);
        let (st_v1_ok, vals_v1_ok) = run_v1(&mut v100_node, &batch);
        assert_eq!(st_v2_ok, 0);
        assert_eq!(st_v1_ok, 0);
        assert_eq!(vals_v1_ok, vals_v2_ok);
        assert_eq!(vals_v2_ok[1], 0x1_0000);

        // 2. Pending cleanup `space_id` isolation: Client A fails unmap on `reused_pdb`, frees its
        //    VA space, and Client B allocates a new VA space reusing the exact same `reused_pdb`
        //    and maps the same VA. Draining pending cleanups must NEVER unmap Client B's space
        //    and must cleanly release Client A's stale pending record once space A is retired.
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1090u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who_a = caller(91, false, 1);
        let who_b = caller(92, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl_a = root(&mut node, &who_a);
        let (st, dev_a) = alloc(&mut node, &who_a, cl_a, CLASS_DEVICE, &device_block(cl_a));
        assert_eq!(st, 0);
        let mut vas_p = [0u8; 56];
        vas_p[8..16].copy_from_slice(&0x0000_0100_0000_0000u64.to_le_bytes());
        vas_p[40..48].copy_from_slice(&0x0000_0000_0010_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node, &mut os, &mut eng, who_a, cl_a, dev_a, 0x90a1, 0x90f1, &mut vas_p
            ),
            0
        );
        let space_id_a = node.classes.space_id_of(cl_a, 0x90a1);
        assert_ne!(space_id_a, 0);
        let reused_pdb = PageDir {
            address: 0x5500_0000,
            entries: 512,
            sysmem: false,
        };
        assert_eq!(
            node.classes
                .set_split_vas_directory(cl_a, 0x90a1, Some(reused_pdb)),
            status::OK
        );

        let shared_va = 0x0000_0002_0000_0000u64;
        let mut virt_p = [0u8; memory::PARAMS];
        virt_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        virt_p[8..12].copy_from_slice(&(memory::FLAG_VIRTUAL | memory::FLAG_FIXED).to_le_bytes());
        virt_p[64..72].copy_from_slice(&0x10_0000u64.to_le_bytes());
        virt_p[80..88].copy_from_slice(&shared_va.to_le_bytes());
        virt_p[108..112].copy_from_slice(&0x90a1u32.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who_a,
                cl_a,
                dev_a,
                0x70a1,
                memory::CLASS_VIRTUAL,
                &mut virt_p,
            ),
            0
        );
        let mut sys_p = [0u8; memory::PARAMS];
        sys_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        sys_p[24..28].copy_from_slice(&((1u32 << 25) | (1u32 << 27)).to_le_bytes());
        sys_p[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who_a,
                cl_a,
                dev_a,
                0x3ea1,
                memory::CLASS_SYSTEM,
                &mut sys_p,
            ),
            0
        );
        let mut map_a = [0u8; 0x40];
        map_a[0..4].copy_from_slice(&cl_a.to_le_bytes());
        map_a[4..8].copy_from_slice(&dev_a.to_le_bytes());
        map_a[8..12].copy_from_slice(&0x70a1u32.to_le_bytes());
        map_a[12..16].copy_from_slice(&0x3ea1u32.to_le_bytes());
        map_a[24..32].copy_from_slice(&0x1_0000u64.to_le_bytes());
        map_a[32..36].copy_from_slice(&0x0000_0010u32.to_le_bytes()); // DMA_OFFSET_FIXED
        map_a[48..56].copy_from_slice(&shared_va.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who_a,
                0x57,
                &mut map_a,
                &mut [],
            ),
            0
        );

        // Fail unmap during Client A's memory free -> leaves pending_cleanup bound to space_id_a.
        eng.fail_unmap = true;
        let mut free_a = [0u8; 16];
        free_a[0..4].copy_from_slice(&cl_a.to_le_bytes());
        free_a[4..8].copy_from_slice(&dev_a.to_le_bytes());
        free_a[8..12].copy_from_slice(&0x3ea1u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who_a,
                escape::RM_FREE,
                &mut free_a,
                &mut []
            ),
            0
        );
        assert!(
            os.freed_pages.is_empty(),
            "backing must stay pinned while pending_cleanup"
        );

        // Free Client A's VA space and mark space_id_a retired (simulating confirmed vas_release).
        free_a[8..12].copy_from_slice(&0x90a1u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who_a,
                escape::RM_FREE,
                &mut free_a,
                &mut []
            ),
            0
        );
        assert!(
            os.freed_pages.is_empty(),
            "backing must remain pinned until space_id_a retirement is confirmed"
        );
        eng.retired_space_ids.push(space_id_a);
        eng.fail_unmap = false;

        // Client B allocates a new VA space that reuses the exact same `reused_pdb` and maps `shared_va`.
        let cl_b = root(&mut node, &who_b);
        let dev_b = 0x80b1u32;
        let mut dev_b_p = device_block(cl_b);
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who_b,
                cl_b,
                cl_b,
                dev_b,
                CLASS_DEVICE,
                &mut dev_b_p,
            ),
            0
        );
        let mut vas_b = [0u8; 56];
        vas_b[8..16].copy_from_slice(&0x0000_0100_0000_0000u64.to_le_bytes());
        vas_b[40..48].copy_from_slice(&0x0000_0000_0010_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node, &mut os, &mut eng, who_b, cl_b, dev_b, 0x90b1, 0x90f1, &mut vas_b
            ),
            0
        );
        let space_id_b = node.classes.space_id_of(cl_b, 0x90b1);
        assert_ne!(space_id_b, space_id_a);
        assert_eq!(
            node.classes
                .set_split_vas_directory(cl_b, 0x90b1, Some(reused_pdb)),
            status::OK
        );
        let mut virt_b = [0u8; memory::PARAMS];
        virt_b[0..4].copy_from_slice(&1u32.to_le_bytes());
        virt_b[8..12].copy_from_slice(&(memory::FLAG_VIRTUAL | memory::FLAG_FIXED).to_le_bytes());
        virt_b[64..72].copy_from_slice(&0x10_0000u64.to_le_bytes());
        virt_b[80..88].copy_from_slice(&shared_va.to_le_bytes());
        virt_b[108..112].copy_from_slice(&0x90b1u32.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who_b,
                cl_b,
                dev_b,
                0x70b1,
                memory::CLASS_VIRTUAL,
                &mut virt_b,
            ),
            0
        );
        let mut sys_b = [0u8; memory::PARAMS];
        sys_b[0..4].copy_from_slice(&1u32.to_le_bytes());
        sys_b[24..28].copy_from_slice(&((1u32 << 25) | (1u32 << 27)).to_le_bytes());
        sys_b[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who_b,
                cl_b,
                dev_b,
                0x3eb1,
                memory::CLASS_SYSTEM,
                &mut sys_b,
            ),
            0
        );
        let mut map_b = [0u8; 0x40];
        map_b[0..4].copy_from_slice(&cl_b.to_le_bytes());
        map_b[4..8].copy_from_slice(&dev_b.to_le_bytes());
        map_b[8..12].copy_from_slice(&0x70b1u32.to_le_bytes());
        map_b[12..16].copy_from_slice(&0x3eb1u32.to_le_bytes());
        map_b[24..32].copy_from_slice(&0x1_0000u64.to_le_bytes());
        map_b[32..36].copy_from_slice(&0x0000_0010u32.to_le_bytes());
        map_b[48..56].copy_from_slice(&shared_va.to_le_bytes());
        // Must NOT collide with Client A's pending cleanup on the same `reused_pdb`!
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who_b,
                0x57,
                &mut map_b,
                &mut [],
            ),
            0
        );

        // Drain pending cleanups: Client A's stale record is released and its backing unpinned,
        // while Client B's mapping on `(reused_pdb, space_id_b)` is NEVER unmapped!
        eng.unmaps.clear();
        eng.unmap_space_ids.clear();
        {
            let mut empty_nested = [];
            let mut bound = crate::rmapi::gpu::Bound {
                gpus: &mut node.gpus,
                classes: &mut node.classes,
                os: &mut os,
                engine: &mut eng,
                nested: &mut empty_nested,
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert!(
            eng.unmaps.is_empty(),
            "stale pending cleanup for space_id_a must never unmap reused_pdb owned by space_id_b"
        );
        assert_eq!(
            os.freed_pages.len(),
            1,
            "Client A's backing must be released once space_id_a is retired"
        );
        assert!(
            node.classes
                .find_dma_map(cl_b, 0x70b1, 0x3eb1, shared_va)
                .is_some(),
            "Client B's live DMA mapping must remain intact"
        );

        // 3. Synchronous VRAM scrub failure fails closed (allocation rejected and VRAM extent freed).
        let used_before = node.classes.memory.video_allocated_bytes(gpu_id).unwrap();
        eng.fail_all_scrub = true;
        let mut vid_p = [0u8; memory::PARAMS];
        vid_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        vid_p[24..28].copy_from_slice(&0x0002_0000u32.to_le_bytes());
        vid_p[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who_b,
                cl_b,
                dev_b,
                0x40b9,
                memory::CLASS_VIDEO,
                &mut vid_p,
            ),
            status::TIMEOUT.0
        );
        assert_eq!(
            node.classes.memory.video_allocated_bytes(gpu_id).unwrap(),
            used_before,
            "failed VRAM scrub must roll back VRAM allocation"
        );
    }

    #[test]
    fn r5_unconfirmed_exact_remap_preserves_other_gpu_va_table_entry() {
        let mut node = Box::new(Node::new());
        let gpu_a = 0x10a1u32;
        let gpu_b = 0x10b2u32;
        node.gpus.add(ga106(0, gpu_a)).unwrap();
        node.gpus.add(ga106(1, gpu_b)).unwrap();
        node.gpu_open(0).unwrap();
        node.gpu_open(1).unwrap();
        let who = caller(85, false, 0b11);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let dev_a_p = device_block(cl);
        let (st, dev_a) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_a_p);
        assert_eq!(st, 0);
        let mut dev_b_p = device_block(cl);
        dev_b_p[0..4].copy_from_slice(&1u32.to_le_bytes()); // deviceId = 1 (gpu_b)
        let (st, dev_b) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_b_p);
        assert_eq!(st, 0);

        let mut vid_a = [0u8; memory::PARAMS];
        vid_a[0..4].copy_from_slice(&1u32.to_le_bytes());
        vid_a[24..28].copy_from_slice(&0x0002_0000u32.to_le_bytes());
        vid_a[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev_a,
                0x40a1,
                memory::CLASS_VIDEO,
                &mut vid_a,
            ),
            0
        );
        let mut dyn_a = [0u8; 24];
        dyn_a[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev_a, 0x70a1, 0x70, &mut dyn_a),
            0
        );

        let mut vid_b = [0u8; memory::PARAMS];
        vid_b[0..4].copy_from_slice(&1u32.to_le_bytes());
        vid_b[24..28].copy_from_slice(&0x0002_0000u32.to_le_bytes());
        vid_b[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev_b,
                0x40b1,
                memory::CLASS_VIDEO,
                &mut vid_b,
            ),
            0
        );
        let mut dyn_b = [0u8; 24];
        dyn_b[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev_b, 0x70b1, 0x70, &mut dyn_b),
            0
        );

        // Same client, space == 0, same fixed VA on both GPU A and GPU B.
        let fixed_va = 0x2_3000_0000u64;
        let mut map_a = [0u8; 0x40];
        map_a[0..4].copy_from_slice(&cl.to_le_bytes());
        map_a[4..8].copy_from_slice(&dev_a.to_le_bytes());
        map_a[8..12].copy_from_slice(&0x70a1u32.to_le_bytes());
        map_a[12..16].copy_from_slice(&0x40a1u32.to_le_bytes());
        map_a[0x18..0x20].copy_from_slice(&0x1_0000u64.to_le_bytes());
        map_a[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes()); // FLAG_DMA_OFFSET_FIXED
        map_a[0x30..0x38].copy_from_slice(&fixed_va.to_le_bytes());
        assert_eq!(
            run_escape(&mut node, &mut os, &mut eng, who, 0x57, &mut map_a, &mut []),
            0
        );

        let mut map_b = [0u8; 0x40];
        map_b[0..4].copy_from_slice(&cl.to_le_bytes());
        map_b[4..8].copy_from_slice(&dev_b.to_le_bytes());
        map_b[8..12].copy_from_slice(&0x70b1u32.to_le_bytes());
        map_b[12..16].copy_from_slice(&0x40b1u32.to_le_bytes());
        map_b[0x18..0x20].copy_from_slice(&0x1_0000u64.to_le_bytes());
        map_b[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes()); // FLAG_DMA_OFFSET_FIXED
        map_b[0x30..0x38].copy_from_slice(&fixed_va.to_le_bytes());
        assert_eq!(
            run_escape(&mut node, &mut os, &mut eng, who, 0x57, &mut map_b, &mut []),
            0
        );
        assert!(node
            .classes
            .find_dma_map(cl, 0x70a1, 0x40a1, fixed_va)
            .is_some());
        assert!(node
            .classes
            .find_dma_map(cl, 0x70b1, 0x40b1, fixed_va)
            .is_some());

        // Exact remap on GPU A fails unconfirmed: `record_dma_va_transactional` displaced GPU B's
        // entry as `prev`. Rollback must restore GPU B's VA-table entry while retiring GPU A's
        // live record into `pending_cleanup` and blocking GPU A from reusing `fixed_va`.
        eng.fail_map_unconfirmed = true;
        assert_eq!(
            run_escape(&mut node, &mut os, &mut eng, who, 0x57, &mut map_a, &mut []),
            status::TIMEOUT.0
        );
        eng.fail_map_unconfirmed = false;

        assert!(
            node.classes
                .find_dma_map(cl, 0x70a1, 0x40a1, fixed_va)
                .is_none(),
            "GPU A's superseded live record must be retired into pending_cleanup"
        );
        assert!(
            node.classes
                .find_dma_map(cl, 0x70b1, 0x40b1, fixed_va)
                .is_some(),
            "GPU B's live record must remain intact"
        );
        assert!(
            node.classes.memory.dma_mappings.iter().flatten().any(|m| {
                m.client == cl
                    && m.space == 0
                    && m.dma == 0x70b1
                    && m.memory == 0x40b1
                    && m.base == fixed_va
                    && m.mapped_size == 0x1_0000
            }),
            "GPU B's VA-table entry must be preserved after GPU A's unconfirmed exact-remap failure"
        );
        assert!(
            !node
                .classes
                .memory
                .dma_mappings
                .iter()
                .flatten()
                .any(|m| m.client == cl && m.dma == 0x70a1 && m.base == fixed_va),
            "GPU A's failed VA-table entry must not remain installed"
        );
        // GPU A cannot reuse `fixed_va` while its pending_cleanup cannot be confirmed retired.
        eng.fail_unmap = true;
        assert_eq!(
            run_escape(&mut node, &mut os, &mut eng, who, 0x57, &mut map_a, &mut []),
            status::INVALID_ARGUMENT.0
        );
        eng.fail_unmap = false;

        // Drain pending cleanups: only GPU A is unmapped, GPU B stays intact, and GPU A can reuse
        // `fixed_va` afterwards.
        eng.unmaps.clear();
        {
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert_eq!(eng.unmaps, vec![(gpu_a, 0, fixed_va, 0x1_0000)]);
        assert!(
            node.classes.memory.dma_mappings.iter().flatten().any(|m| {
                m.client == cl
                    && m.space == 0
                    && m.dma == 0x70b1
                    && m.memory == 0x40b1
                    && m.base == fixed_va
                    && m.mapped_size == 0x1_0000
            }),
            "GPU B's VA-table entry must survive GPU A's pending cleanup drain"
        );
        // Unmapping GPU B finds its preserved VA-table entry and confirms the exact unmap span.
        let mut unmap_b = [0u8; 0x30];
        unmap_b[0..4].copy_from_slice(&cl.to_le_bytes());
        unmap_b[4..8].copy_from_slice(&dev_b.to_le_bytes());
        unmap_b[8..12].copy_from_slice(&0x70b1u32.to_le_bytes());
        unmap_b[12..16].copy_from_slice(&0x40b1u32.to_le_bytes());
        unmap_b[24..32].copy_from_slice(&fixed_va.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x58,
                &mut unmap_b,
                &mut []
            ),
            0
        );
        assert_eq!(node.classes.memory.last_unmap_dma_size, 0x1_0000);
        // GPU A can now remap `fixed_va` cleanly after cleanup completed.
        assert_eq!(
            run_escape(&mut node, &mut os, &mut eng, who, 0x57, &mut map_a, &mut []),
            0
        );

        // Also verify an initial (non-remap) unconfirmed failure on GPU A at a VA live on GPU B
        // restores GPU B's VA-table entry while keeping GPU A's VA blocked until drained.
        let fixed_va_2 = 0x2_4000_0000u64;
        map_b[0x30..0x38].copy_from_slice(&fixed_va_2.to_le_bytes());
        assert_eq!(
            run_escape(&mut node, &mut os, &mut eng, who, 0x57, &mut map_b, &mut []),
            0
        );
        map_a[0x30..0x38].copy_from_slice(&fixed_va_2.to_le_bytes());
        eng.fail_map_unconfirmed = true;
        assert_eq!(
            run_escape(&mut node, &mut os, &mut eng, who, 0x57, &mut map_a, &mut []),
            status::TIMEOUT.0
        );
        eng.fail_map_unconfirmed = false;
        assert!(node.classes.memory.dma_mappings.iter().flatten().any(|m| {
            m.client == cl
                && m.space == 0
                && m.dma == 0x70b1
                && m.memory == 0x40b1
                && m.base == fixed_va_2
                && m.mapped_size == 0x1_0000
        }));
        eng.fail_unmap = true;
        assert_eq!(
            run_escape(&mut node, &mut os, &mut eng, who, 0x57, &mut map_a, &mut []),
            status::INVALID_ARGUMENT.0
        );
        eng.fail_unmap = false;
    }

    #[test]
    fn r6_scatter_exact_remap_retires_full_span_and_reconciles_pins() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1076u32;
        let mut g = ga106(0, gpu_id);
        // Tight 320 KiB VRAM heap (5 x 64 KiB): freeing blocks 0, 2, 4 forces a 3-extent scatter.
        g.facts.as_mut().unwrap().video = Some(VideoRegion {
            base: 0x1000_0000,
            last: 0x1004_ffff,
        });
        node.gpus.add(g).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(77, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);

        let mut contig_p = [0u8; memory::PARAMS];
        contig_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        contig_p[24..28].copy_from_slice(&(0x0002_0000u32 | (2u32 << 27)).to_le_bytes());
        contig_p[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        for h in [0x4101u32, 0x4102, 0x4103, 0x4104, 0x4105] {
            let mut p = contig_p;
            assert_eq!(
                alloc_with(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    cl,
                    dev,
                    h,
                    memory::CLASS_VIDEO,
                    &mut p
                ),
                0
            );
        }
        for h in [0x4101u32, 0x4103, 0x4105] {
            let mut f = [0u8; 16];
            f[0..4].copy_from_slice(&cl.to_le_bytes());
            f[4..8].copy_from_slice(&dev.to_le_bytes());
            f[8..12].copy_from_slice(&h.to_le_bytes());
            assert_eq!(
                run_escape(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    escape::RM_FREE,
                    &mut f,
                    &mut []
                ),
                0
            );
        }
        let mut scat_p = [0u8; memory::PARAMS];
        scat_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        scat_p[24..28].copy_from_slice(&(0x0002_0000u32 | (1u32 << 27)).to_le_bytes());
        scat_p[64..72].copy_from_slice(&0x3_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x4201,
                memory::CLASS_VIDEO,
                &mut scat_p
            ),
            0
        );
        let mut dyn_p = [0u8; 24];
        dyn_p[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev, 0x7001, 0x70, &mut dyn_p),
            0
        );

        let va = 0x2_0000_0000u64;
        let mut map_top = [0u8; 0x40];
        map_top[0..4].copy_from_slice(&cl.to_le_bytes());
        map_top[4..8].copy_from_slice(&dev.to_le_bytes());
        map_top[8..12].copy_from_slice(&0x7001u32.to_le_bytes());
        map_top[12..16].copy_from_slice(&0x4201u32.to_le_bytes());
        map_top[0x18..0x20].copy_from_slice(&0x3_0000u64.to_le_bytes());
        map_top[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes());
        map_top[0x30..0x38].copy_from_slice(&va.to_le_bytes());

        // Initial 3-extent scatter map succeeds.
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        assert_eq!(eng.vram_maps.len(), 3);

        // Case 1: 3-extent exact remap writes extent 0, fails unconfirmed on extent 1,
        // and full-span rollback SUCCEEDS -> all 3 extents (`0x3_0000`) are unmapped immediately,
        // old record is removed, and VA is immediately reusable.
        eng.unmaps.clear();
        eng.fail_vram_map_after = Some(1);
        eng.fail_map_unconfirmed = true;
        eng.fail_unmap = false;
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            status::TIMEOUT.0
        );
        assert_eq!(eng.unmaps, vec![(gpu_id, 0, va, 0x3_0000)]);
        assert!(node.classes.find_dma_map(cl, 0x7001, 0x4201, va).is_none());

        // Remap succeeds cleanly again.
        eng.fail_vram_map_after = None;
        eng.fail_map_unconfirmed = false;
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );

        // Case 2: 3-extent exact remap writes extent 0, fails unconfirmed on extent 1,
        // AND full-span rollback FAILS -> full 3-extent span `[va, va + 0x3_0000)` stays in
        // `pending_cleanup` (extent 2 is NOT lost!), and VRAM backing stays pinned until drain.
        eng.unmaps.clear();
        eng.fail_vram_map_after = Some(1);
        eng.fail_map_unconfirmed = true;
        eng.fail_unmap = true;
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            status::TIMEOUT.0
        );
        eng.fail_vram_map_after = None;
        eng.fail_map_unconfirmed = false;
        assert!(node.classes.find_dma_map(cl, 0x7001, 0x4201, va).is_none());

        // Free the scatter memory handle while pending_cleanup is active: backing must stay pinned.
        let used_before = node.classes.memory.video_allocated_bytes(gpu_id).unwrap();
        let mut free_scat = [0u8; 16];
        free_scat[0..4].copy_from_slice(&cl.to_le_bytes());
        free_scat[4..8].copy_from_slice(&dev.to_le_bytes());
        free_scat[8..12].copy_from_slice(&0x4201u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_scat,
                &mut []
            ),
            0
        );
        assert_eq!(
            node.classes.memory.video_allocated_bytes(gpu_id).unwrap(),
            used_before,
            "scatter backing must remain pinned until full 3-extent pending cleanup retires"
        );

        // Recover unmap and drain: ALL 3 extents (`0x3_0000`) are retired and VRAM is freed!
        eng.fail_unmap = false;
        {
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert_eq!(eng.unmaps, vec![(gpu_id, 0, va, 0x3_0000)]);
        assert_eq!(
            node.classes.memory.video_allocated_bytes(gpu_id).unwrap(),
            used_before - 0x3_0000,
            "all 3 scatter extents must be released once pending cleanup retires"
        );
    }

    #[test]
    fn r6_sparse_default_root_and_pending_retry_preserve_sparse_restore_intent() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1077u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(78, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let mut dev_p = device_block(cl);
        dev_p[48] = 0; // NV_DEVICE_ALLOCATION_VAMODE_OPTIONAL_MULTIPLE_VASPACES (default VAS)
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_p);
        assert_eq!(st, 0);

        // Allocate a sparse virtual range on the default root (`space_pdb == 0`).
        let sparse_va = 0x2_5000_0000u64;
        let mut virt_p = [0u8; memory::PARAMS];
        virt_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        virt_p[8..12].copy_from_slice(
            &(memory::FLAG_VIRTUAL | memory::FLAG_FIXED | memory::FLAG_SPARSE).to_le_bytes(),
        );
        virt_p[64..72].copy_from_slice(&0x10_0000u64.to_le_bytes());
        virt_p[80..88].copy_from_slice(&sparse_va.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x50a1,
                memory::CLASS_VIRTUAL,
                &mut virt_p
            ),
            0
        );

        let alloc_sys = |node: &mut Node, os: &mut TestOs, eng: &mut TestEngine, h: u32| {
            let mut sp = [0u8; memory::PARAMS];
            sp[0..4].copy_from_slice(&1u32.to_le_bytes());
            sp[24..28].copy_from_slice(&((1u32 << 25) | (1u32 << 27)).to_le_bytes());
            sp[64..72].copy_from_slice(&0x1000u64.to_le_bytes());
            assert_eq!(
                alloc_with(
                    node,
                    os,
                    eng,
                    who,
                    cl,
                    dev,
                    h,
                    memory::CLASS_SYSTEM,
                    &mut sp
                ),
                0
            );
        };
        alloc_sys(&mut node, &mut os, &mut eng, 0x3e01);
        alloc_sys(&mut node, &mut os, &mut eng, 0x3e02);
        alloc_sys(&mut node, &mut os, &mut eng, 0x3e03);

        // 1. Default-root unmap of a sparse mapping must pass `restore_sparse == true`.
        let mut map_top = [0u8; 0x40];
        map_top[0..4].copy_from_slice(&cl.to_le_bytes());
        map_top[4..8].copy_from_slice(&dev.to_le_bytes());
        map_top[8..12].copy_from_slice(&0x50a1u32.to_le_bytes());
        map_top[12..16].copy_from_slice(&0x3e01u32.to_le_bytes());
        map_top[0x18..0x20].copy_from_slice(&0x1000u64.to_le_bytes());
        map_top[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes());
        map_top[0x30..0x38].copy_from_slice(&sparse_va.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        let mut unmap_top = [0u8; 0x30];
        unmap_top[0..4].copy_from_slice(&cl.to_le_bytes());
        unmap_top[4..8].copy_from_slice(&dev.to_le_bytes());
        unmap_top[8..12].copy_from_slice(&0x50a1u32.to_le_bytes());
        unmap_top[12..16].copy_from_slice(&0x3e01u32.to_le_bytes());
        unmap_top[24..32].copy_from_slice(&sparse_va.to_le_bytes());
        eng.unmap_sparse_log.clear();
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x58,
                &mut unmap_top,
                &mut []
            ),
            0
        );
        assert_eq!(
            eng.unmap_sparse_log,
            vec![(gpu_id, 0, sparse_va, 0x1000, true)],
            "default-root unmap of sparse allocation must restore SPARSE_PTE"
        );

        // 2. Free backing while unmap fails -> pending_cleanup retains sparse intent.
        // Retrying drain while 0x50a1 is STILL alive must restore_sparse == true!
        map_top[12..16].copy_from_slice(&0x3e02u32.to_le_bytes());
        map_top[0x30..0x38].copy_from_slice(&(sparse_va + 0x1000).to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        eng.fail_unmap = true;
        let mut free_top = [0u8; 16];
        free_top[0..4].copy_from_slice(&cl.to_le_bytes());
        free_top[4..8].copy_from_slice(&dev.to_le_bytes());
        free_top[8..12].copy_from_slice(&0x3e02u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        eng.fail_unmap = false;
        eng.unmap_sparse_log.clear();
        {
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert_eq!(
            eng.unmap_sparse_log,
            vec![(gpu_id, 0, sparse_va + 0x1000, 0x1000, true)],
            "drain retry while sparse DMA object is alive must pass restore_sparse == true"
        );

        // 3. Free backing while unmap fails, THEN destroy the sparse DMA allocation BEFORE
        // unmap recovers -> retry must use ordinary unmap (restore_sparse == false)!
        map_top[12..16].copy_from_slice(&0x3e03u32.to_le_bytes());
        map_top[0x30..0x38].copy_from_slice(&(sparse_va + 0x2000).to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        eng.fail_unmap = true;
        free_top[8..12].copy_from_slice(&0x3e03u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        // Destroy sparse DMA allocation 0x50a1 while unmap is still failing.
        free_top[8..12].copy_from_slice(&0x50a1u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        eng.fail_unmap = false;
        eng.unmap_sparse_log.clear();
        {
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert_eq!(
            eng.unmap_sparse_log,
            vec![
                (gpu_id, 0, sparse_va + 0x2000, 0x1000, false),
                (gpu_id, 0, sparse_va, 0x10_0000, false),
            ],
            "drain retry after sparse DMA object is destroyed must pass restore_sparse == false for both the backing and the sparse reservation"
        );
    }

    #[test]
    fn r6_gr_info_limit_zero_len_offset_clamp_retry_pending_and_deferred_post_commit() {
        // 1. PRRT_kwDOV-kH5s7AVZRd: 0x00801104 nested_plan caps count at 58 (0x3a).
        let mut ctrl_top = [0u8; 0x20];
        ctrl_top[8..12].copy_from_slice(&0x0080_1104u32.to_le_bytes());
        let mut ctrl_p = [0u8; 16];
        ctrl_p[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
        ctrl_p[0..4].copy_from_slice(&58u32.to_le_bytes());
        assert_eq!(
            Node::nested_plan(&ctrl_top, &ctrl_p).map(|n| n.len),
            Some(58 * 8)
        );
        ctrl_p[0..4].copy_from_slice(&59u32.to_le_bytes());
        assert!(
            Node::nested_plan(&ctrl_top, &ctrl_p).is_none(),
            "count > 58 must be rejected before nested copy"
        );

        let mut node = Box::new(Node::new());
        let gpu_id = 0x1078u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(79, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let mut dev_p = device_block(cl);
        dev_p[48] = 0; // default VAS so 0x50a0 with hVASpace=0 succeeds
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_p);
        assert_eq!(st, 0);

        // 2. PRRT_kwDOV-kH5s7AVZRg: zero-length DMA map with offset 0x800 and 1 page of VA
        // remaining succeeds with 1 page (`out_va = base + 0x800`, `size = 0x1000`).
        let base_va = 0x2_6000_0000u64;
        let mut virt_1p = [0u8; memory::PARAMS];
        virt_1p[0..4].copy_from_slice(&1u32.to_le_bytes());
        virt_1p[8..12].copy_from_slice(&(memory::FLAG_VIRTUAL | memory::FLAG_FIXED).to_le_bytes());
        virt_1p[64..72].copy_from_slice(&0x1000u64.to_le_bytes()); // 1 page
        virt_1p[80..88].copy_from_slice(&base_va.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x50b1,
                memory::CLASS_VIRTUAL,
                &mut virt_1p
            ),
            0
        );
        let mut sys_2p = [0u8; memory::PARAMS];
        sys_2p[0..4].copy_from_slice(&1u32.to_le_bytes());
        sys_2p[24..28].copy_from_slice(&((1u32 << 25) | (1u32 << 27)).to_le_bytes());
        sys_2p[64..72].copy_from_slice(&0x2000u64.to_le_bytes()); // 2 pages backing
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x3e10,
                memory::CLASS_SYSTEM,
                &mut sys_2p
            ),
            0
        );
        let virt_size = u64::from_le_bytes(virt_1p[64..72].try_into().unwrap());
        let last_page_va = base_va + virt_size - 0x1000;
        let mut zero_len_map = [0u8; 0x40];
        zero_len_map[0..4].copy_from_slice(&cl.to_le_bytes());
        zero_len_map[4..8].copy_from_slice(&dev.to_le_bytes());
        zero_len_map[8..12].copy_from_slice(&0x50b1u32.to_le_bytes());
        zero_len_map[12..16].copy_from_slice(&0x3e10u32.to_le_bytes());
        zero_len_map[0x10..0x18].copy_from_slice(&0x800u64.to_le_bytes()); // offset = 0x800
        zero_len_map[0x18..0x20].copy_from_slice(&0u64.to_le_bytes()); // req_len = 0
        zero_len_map[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes()); // FLAG_DMA_OFFSET_FIXED
        zero_len_map[0x30..0x38].copy_from_slice(&last_page_va.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut zero_len_map,
                &mut []
            ),
            0
        );
        let out_va = u64::from_le_bytes(zero_len_map[0x30..0x38].try_into().unwrap());
        assert_eq!(out_va, last_page_va + 0x800);
        let rec = node
            .classes
            .find_dma_map(cl, 0x50b1, 0x3e10, last_page_va)
            .expect("1-page clamped DMA record must be committed");
        assert_eq!(rec.size, 0x1000);

        // 3. PRRT_kwDOV-kH5s7AVZRl: Map retry automatically retires overlapping pending_cleanup
        // once the engine recovers, without requiring separate teardown/drain.
        let mut dyn_p = [0u8; 24];
        dyn_p[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev, 0x70c1, 0x70, &mut dyn_p),
            0
        );
        let retry_va = 0x2_7000_0000u64;
        let mut retry_map = [0u8; 0x40];
        retry_map[0..4].copy_from_slice(&cl.to_le_bytes());
        retry_map[4..8].copy_from_slice(&dev.to_le_bytes());
        retry_map[8..12].copy_from_slice(&0x70c1u32.to_le_bytes());
        retry_map[12..16].copy_from_slice(&0x3e10u32.to_le_bytes());
        retry_map[0x18..0x20].copy_from_slice(&0x2000u64.to_le_bytes());
        retry_map[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes());
        retry_map[0x30..0x38].copy_from_slice(&retry_va.to_le_bytes());
        eng.fail_map_unconfirmed = true;
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut retry_map,
                &mut []
            ),
            status::TIMEOUT.0
        );
        eng.fail_map_unconfirmed = false;
        // While unmap still fails, map retry stays rejected with INVALID_ARGUMENT.
        eng.fail_unmap = true;
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut retry_map,
                &mut []
            ),
            status::INVALID_ARGUMENT.0
        );
        // Once engine recovers, retrying the exact same map retires pending_cleanup and SUCCEEDS!
        eng.fail_unmap = false;
        eng.unmaps.clear();
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut retry_map,
                &mut []
            ),
            0
        );
        assert_eq!(eng.unmaps, vec![(gpu_id, 0, retry_va, 0x2000)]);
        assert!(node
            .classes
            .find_dma_map(cl, 0x70c1, 0x3e10, retry_va)
            .is_some());

        // 4. PRRT_kwDOV-kH5s7AVZRU & PRRT_kwDOV-kH5s7AVZRt: Deferred GA10x post-map commit
        // does not leave a live record when post-hook fails, and demotes unconfirmed failures
        // to pending_cleanup so retry succeeds once the engine recovers.
        eng.defer_dma_commit = true;
        let post_va = 0x2_8000_0000u64;
        let mut post_map = retry_map;
        post_map[0x30..0x38].copy_from_slice(&post_va.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut post_map,
                &mut []
            ),
            0
        );
        assert!(
            node.classes
                .find_dma_map(cl, 0x70c1, 0x3e10, post_va)
                .is_none(),
            "deferred GA10x map must not be live before post-hook confirms"
        );
        assert_eq!(node.pending_post_dma_map_size(), Some(0x2000));
        // Simulate failed flush/TLB timeout where rollback also failed -> sync default dir
        // (matching `post_map_memory_dma`) and demote to pending_cleanup.
        let root_pdb = 0x5_0000_1000u64;
        let sid = node.classes.device_default_space_id(cl, dev);
        assert_eq!(
            node.classes.set_device_default_directory(
                cl,
                dev,
                Some(PageDir {
                    address: root_pdb,
                    entries: 512,
                    sysmem: false,
                }),
            ),
            status::OK
        );
        node.abort_pending_post_dma_map(&mut os, &mut eng, root_pdb, sid, true, false);
        assert!(node
            .classes
            .find_dma_map(cl, 0x70c1, 0x3e10, post_va)
            .is_none());
        // Retry once engine recovers: commits after post-hook confirms.
        eng.unmaps.clear();
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut post_map,
                &mut []
            ),
            0
        );
        assert_eq!(eng.unmaps, vec![(gpu_id, root_pdb, post_va, 0x2000)]);
        assert_eq!(node.pending_post_dma_map_size(), Some(0x2000));
        assert_eq!(
            node.commit_pending_post_dma_map(&mut os, &mut eng, root_pdb, sid),
            Some(status::OK)
        );
        assert!(node
            .classes
            .find_dma_map(cl, 0x70c1, 0x3e10, post_va)
            .is_some());

        // Exact remap failing BEFORE touching PTEs must leave the earlier live mapping intact!
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut post_map,
                &mut []
            ),
            0
        );
        assert_eq!(node.pending_post_dma_map_size(), Some(0x2000));
        node.abort_pending_post_dma_map(&mut os, &mut eng, root_pdb, sid, false, true);
        assert!(
            node.classes
                .find_dma_map(cl, 0x70c1, 0x3e10, post_va)
                .is_some(),
            "failed exact remap that never touched PTEs must preserve the earlier live mapping"
        );
    }

    #[test]
    fn r7_sparse_native_reservation_free_clears_ptes_and_blocks_va_reuse_on_unconfirmed_unmap() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1083u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(83, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let mut dev_p = device_block(cl);
        dev_p[48] = 0; // default VAS
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_p);
        assert_eq!(st, 0);

        let sparse_va = 0x2_9000_0000u64;
        let alloc_sparse =
            |node: &mut Node, os: &mut TestOs, eng: &mut TestEngine, h: u32| -> u32 {
                let mut virt_p = [0u8; memory::PARAMS];
                virt_p[0..4].copy_from_slice(&1u32.to_le_bytes());
                virt_p[8..12].copy_from_slice(
                    &(memory::FLAG_VIRTUAL | memory::FLAG_FIXED | memory::FLAG_SPARSE)
                        .to_le_bytes(),
                );
                virt_p[64..72].copy_from_slice(&0x10_0000u64.to_le_bytes());
                virt_p[80..88].copy_from_slice(&sparse_va.to_le_bytes());
                alloc_with(
                    node,
                    os,
                    eng,
                    who,
                    cl,
                    dev,
                    h,
                    memory::CLASS_VIRTUAL,
                    &mut virt_p,
                )
            };
        assert_eq!(alloc_sparse(&mut node, &mut os, &mut eng, 0x50c1), 0);

        let mut sp = [0u8; memory::PARAMS];
        sp[0..4].copy_from_slice(&1u32.to_le_bytes());
        sp[24..28].copy_from_slice(&((1u32 << 25) | (1u32 << 27)).to_le_bytes());
        sp[64..72].copy_from_slice(&0x2000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x3e20,
                memory::CLASS_SYSTEM,
                &mut sp
            ),
            0
        );

        // 1. Mapping into a sparse reservation propagates `restore_sparse == true` to engine map
        //    so any confirmed prefix rollback restores SPARSE_PTE (PRRT_kwDOV-kH5s7AV85M).
        let mut map_top = [0u8; 0x40];
        map_top[0..4].copy_from_slice(&cl.to_le_bytes());
        map_top[4..8].copy_from_slice(&dev.to_le_bytes());
        map_top[8..12].copy_from_slice(&0x50c1u32.to_le_bytes());
        map_top[12..16].copy_from_slice(&0x3e20u32.to_le_bytes());
        map_top[0x18..0x20].copy_from_slice(&0x2000u64.to_le_bytes());
        map_top[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes());
        map_top[0x30..0x38].copy_from_slice(&sparse_va.to_le_bytes());
        eng.map_sparse_log.clear();
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        assert_eq!(eng.map_sparse_log, vec![true]);

        // 2. Freeing only the backing restores SPARSE_PTE (`restore_sparse == true`).
        eng.unmap_sparse_log.clear();
        let mut free_top = [0u8; 16];
        free_top[0..4].copy_from_slice(&cl.to_le_bytes());
        free_top[4..8].copy_from_slice(&dev.to_le_bytes());
        free_top[8..12].copy_from_slice(&0x3e20u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert_eq!(
            eng.unmap_sparse_log,
            vec![(gpu_id, 0, sparse_va, 0x2000, true)]
        );

        // 3. Freeing the native sparse reservation itself clears its PTEs (`restore_sparse == false`)
        //    and confirms retirement before releasing the software VA range (PRRT_kwDOV-kH5s7AV85Y).
        eng.unmap_sparse_log.clear();
        free_top[8..12].copy_from_slice(&0x50c1u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert_eq!(
            eng.unmap_sparse_log,
            vec![(gpu_id, 0, sparse_va, 0x10_0000, false)],
            "freeing a native sparse reservation must clear restored SPARSE_PTEs with restore_sparse == false"
        );

        // 4. Reallocate at `sparse_va`, then fail unmap while freeing the sparse reservation:
        //    software VA reuse at `sparse_va` must remain blocked by a `pending_cleanup` record
        //    until retirement is confirmed!
        assert_eq!(alloc_sparse(&mut node, &mut os, &mut eng, 0x50c2), 0);
        eng.fail_unmap = true;
        free_top[8..12].copy_from_slice(&0x50c2u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert_ne!(
            alloc_sparse(&mut node, &mut os, &mut eng, 0x50c3),
            0,
            "sparse VA range must not be reused while SPARSE_PTE retirement is still unconfirmed"
        );

        eng.fail_unmap = false;
        eng.unmap_sparse_log.clear();
        {
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert_eq!(
            eng.unmap_sparse_log,
            vec![(gpu_id, 0, sparse_va, 0x10_0000, false)]
        );
        assert_eq!(
            alloc_sparse(&mut node, &mut os, &mut eng, 0x50c3),
            0,
            "sparse VA range becomes reusable once pending cleanup confirms PTE retirement"
        );
    }

    #[test]
    fn r7_deferred_exact_remap_retires_full_span_before_consuming_live_record() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1084u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(84, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();
        eng.defer_dma_commit = true;

        let cl = root(&mut node, &who);
        let mut dev_p = device_block(cl);
        dev_p[48] = 0;
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_p);
        assert_eq!(st, 0);

        let mut dyn_p = [0u8; 24];
        dyn_p[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev, 0x70d1, 0x70, &mut dyn_p),
            0
        );

        // Allocate a 2-batch (0x2_0000) VRAM backing and commit a deferred mapping at `va`.
        let mut vid_p = [0u8; memory::PARAMS];
        vid_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        vid_p[24..28].copy_from_slice(&0x0002_0000u32.to_le_bytes());
        vid_p[64..72].copy_from_slice(&0x2_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x4020,
                memory::CLASS_VIDEO,
                &mut vid_p
            ),
            0
        );
        let used_with_backing = node.classes.memory.video_allocated_bytes(gpu_id).unwrap();

        let va = 0x2_a000_0000u64;
        let root_pdb = 0x5_1000_1000u64;
        let sid = node.classes.device_default_space_id(cl, dev);
        assert_eq!(
            node.classes.set_device_default_directory(
                cl,
                dev,
                Some(PageDir {
                    address: root_pdb,
                    entries: 512,
                    sysmem: false,
                }),
            ),
            status::OK
        );

        let mut map_top = [0u8; 0x40];
        map_top[0..4].copy_from_slice(&cl.to_le_bytes());
        map_top[4..8].copy_from_slice(&dev.to_le_bytes());
        map_top[8..12].copy_from_slice(&0x70d1u32.to_le_bytes());
        map_top[12..16].copy_from_slice(&0x4020u32.to_le_bytes());
        map_top[0x18..0x20].copy_from_slice(&0x2_0000u64.to_le_bytes());
        map_top[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes());
        map_top[0x30..0x38].copy_from_slice(&va.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        assert_eq!(
            node.commit_pending_post_dma_map(&mut os, &mut eng, root_pdb, sid),
            Some(status::OK)
        );
        assert!(node.classes.find_dma_map(cl, 0x70d1, 0x4020, va).is_some());

        // Start a deferred two-batch exact remap whose second batch fails after the post hook
        // rolled back only the written prefix (`touched_ptes = true, retired_ok = true`).
        // With `fail_unmap = true`, retiring the full old span fails, so the live record must
        // route through `pending_cleanup` and keep the old backing pinned!
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        assert_eq!(node.pending_post_dma_map_info(), Some((gpu_id, 0x2_0000)));
        eng.fail_unmap = true;
        node.abort_pending_post_dma_map(&mut os, &mut eng, root_pdb, sid, true, true);
        assert!(node.classes.find_dma_map(cl, 0x70d1, 0x4020, va).is_none());

        // Freeing the client handle while full-span retirement is still unconfirmed MUST NOT
        // release the old VRAM backing.
        let mut free_top = [0u8; 16];
        free_top[0..4].copy_from_slice(&cl.to_le_bytes());
        free_top[4..8].copy_from_slice(&dev.to_le_bytes());
        free_top[8..12].copy_from_slice(&0x4020u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert_eq!(
            node.classes.memory.video_allocated_bytes(gpu_id).unwrap(),
            used_with_backing,
            "old backing must stay pinned until full span is retired"
        );

        // Once engine unmap recovers and pending cleanups drain, the full span is retired and
        // the old VRAM backing is finally freed.
        eng.fail_unmap = false;
        eng.unmaps.clear();
        {
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert_eq!(eng.unmaps, vec![(gpu_id, root_pdb, va, 0x2_0000)]);
        assert_eq!(
            node.classes.memory.video_allocated_bytes(gpu_id).unwrap(),
            used_with_backing - 0x2_0000
        );

        // Also check the confirmed path: when full-span unmap succeeds during abort, the full
        // old span is retired before consuming `old` and releasing its pin.
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x4021,
                memory::CLASS_VIDEO,
                &mut vid_p
            ),
            0
        );
        map_top[12..16].copy_from_slice(&0x4021u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        assert_eq!(
            node.commit_pending_post_dma_map(&mut os, &mut eng, root_pdb, sid),
            Some(status::OK)
        );
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        eng.unmaps.clear();
        node.abort_pending_post_dma_map(&mut os, &mut eng, root_pdb, sid, true, true);
        assert_eq!(eng.unmaps, vec![(gpu_id, root_pdb, va, 0x2_0000)]);
        assert!(node.classes.find_dma_map(cl, 0x70d1, 0x4021, va).is_none());
    }

    #[test]
    fn r7_non_scatter_unconfirmed_exact_remap_distinct_backings_keeps_both_pinned() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1085u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(85, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let mut dev_p = device_block(cl);
        dev_p[48] = 0;
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_p);
        assert_eq!(st, 0);

        let mut dyn_p = [0u8; 24];
        dyn_p[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev, 0x70e1, 0x70, &mut dyn_p),
            0
        );

        let alloc_sys = |node: &mut Node, os: &mut TestOs, eng: &mut TestEngine, h: u32| -> u64 {
            let mut sp = [0u8; memory::PARAMS];
            sp[0..4].copy_from_slice(&1u32.to_le_bytes());
            sp[24..28].copy_from_slice(&((1u32 << 25) | (1u32 << 27)).to_le_bytes());
            sp[64..72].copy_from_slice(&0x2000u64.to_le_bytes());
            assert_eq!(
                alloc_with(
                    node,
                    os,
                    eng,
                    who,
                    cl,
                    dev,
                    h,
                    memory::CLASS_SYSTEM,
                    &mut sp
                ),
                0
            );
            match node.classes.memory.find(cl, h).unwrap().backing {
                Backing::System { pages, .. } => pages,
                _ => panic!("expected sysmem backing"),
            }
        };
        let tok_a = alloc_sys(&mut node, &mut os, &mut eng, 0x3e31);
        let tok_b = alloc_sys(&mut node, &mut os, &mut eng, 0x3e32);
        assert_ne!(tok_a, tok_b);

        // Map backing A at fixed `va` via non-scatter `RM_MAP_MEMORY_DMA`.
        let va = 0x2_b000_0000u64;
        let mut map_top = [0u8; 0x40];
        map_top[0..4].copy_from_slice(&cl.to_le_bytes());
        map_top[4..8].copy_from_slice(&dev.to_le_bytes());
        map_top[8..12].copy_from_slice(&0x70e1u32.to_le_bytes());
        map_top[12..16].copy_from_slice(&0x3e31u32.to_le_bytes());
        map_top[0x18..0x20].copy_from_slice(&0x2000u64.to_le_bytes());
        map_top[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes());
        map_top[0x30..0x38].copy_from_slice(&va.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        assert!(node.classes.find_dma_map(cl, 0x70e1, 0x3e31, va).is_some());

        // Drop client object reference to A (so only the live DMA record's pin keeps A alive) and
        // rebind handle `0x3e31` to distinct backing B so the non-scatter exact remap carries B
        // over live record A.
        let mem_b = node.classes.memory.find(cl, 0x3e32).unwrap();
        let _ = node.classes.memory.remove(cl, 0x3e31);
        let mut rebound = mem_b;
        rebound.handle = 0x3e31;
        rebound.duped = true;
        node.classes.memory.insert(rebound).unwrap();

        // Fail the non-scatter exact remap with an unconfirmed rollback (`PRRT_kwDOV-kH5s7AVf-r`).
        eng.fail_map_unconfirmed = true;
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            status::TIMEOUT.0
        );
        eng.fail_map_unconfirmed = false;

        // Live record is demoted, stale VA-table entry is discarded, and BOTH A and B remain
        // pinned (neither is freed yet!).
        assert!(node.classes.find_dma_map(cl, 0x70e1, 0x3e31, va).is_none());
        assert!(
            !os.freed_pages.contains(&tok_a),
            "old backing A must remain pinned after non-scatter unconfirmed exact-remap failure"
        );
        assert!(
            !os.freed_pages.contains(&tok_b),
            "new backing B must remain pinned after non-scatter unconfirmed exact-remap failure"
        );
        assert!(
            node.classes
                .memory
                .take_dma_va(cl, 0, 0x70e1, 0x3e31, va, 0)
                .unwrap()
                .is_none(),
            "stale VA-table entry for demoted live record A must be discarded"
        );

        // Free B's handles while unmap still fails -> BOTH A and B still stay pinned!
        eng.fail_unmap = true;
        let mut free_top = [0u8; 16];
        free_top[0..4].copy_from_slice(&cl.to_le_bytes());
        free_top[4..8].copy_from_slice(&dev.to_le_bytes());
        free_top[8..12].copy_from_slice(&0x3e31u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        free_top[8..12].copy_from_slice(&0x3e32u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert!(!os.freed_pages.contains(&tok_a));
        assert!(!os.freed_pages.contains(&tok_b));

        // Once engine unmap recovers and pending cleanups drain, BOTH A and B are retired & freed!
        eng.fail_unmap = false;
        eng.unmaps.clear();
        {
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert_eq!(
            eng.unmaps,
            vec![(gpu_id, 0, va, 0x2000), (gpu_id, 0, va, 0x2000)]
        );
        assert!(
            os.freed_pages.contains(&tok_a),
            "old backing A must be freed once retirement is confirmed"
        );
        assert!(
            os.freed_pages.contains(&tok_b),
            "new backing B must be freed once retirement is confirmed"
        );
    }

    #[test]
    fn r8_exact_remap_touched_ptes_confirmed_rollback_retires_full_span_and_demotes_on_unmap_fail()
    {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1086u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(86, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let mut dev_p = device_block(cl);
        dev_p[48] = 0;
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_p);
        assert_eq!(st, 0);

        let mut dyn_p = [0u8; 24];
        dyn_p[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev, 0x70f1, 0x70, &mut dyn_p),
            0
        );

        let alloc_sys = |node: &mut Node, os: &mut TestOs, eng: &mut TestEngine, h: u32| -> u64 {
            let mut sp = [0u8; memory::PARAMS];
            sp[0..4].copy_from_slice(&1u32.to_le_bytes());
            sp[24..28].copy_from_slice(&((1u32 << 25) | (1u32 << 27)).to_le_bytes());
            sp[64..72].copy_from_slice(&0x2000u64.to_le_bytes());
            assert_eq!(
                alloc_with(
                    node,
                    os,
                    eng,
                    who,
                    cl,
                    dev,
                    h,
                    memory::CLASS_SYSTEM,
                    &mut sp
                ),
                0
            );
            match node.classes.memory.find(cl, h).unwrap().backing {
                Backing::System { pages, .. } => pages,
                _ => panic!("expected sysmem backing"),
            }
        };

        // Case 1: exact sysmem remap writes page 0, fails on page 1 with confirmed prefix rollback
        // (`touched = true, unconfirmed = false`) and full-span retirement succeeds.
        let tok_a = alloc_sys(&mut node, &mut os, &mut eng, 0x3e41);
        let tok_b = alloc_sys(&mut node, &mut os, &mut eng, 0x3e42);
        let va1 = 0x2_c000_0000u64;
        let mut map_top = [0u8; 0x40];
        map_top[0..4].copy_from_slice(&cl.to_le_bytes());
        map_top[4..8].copy_from_slice(&dev.to_le_bytes());
        map_top[8..12].copy_from_slice(&0x70f1u32.to_le_bytes());
        map_top[12..16].copy_from_slice(&0x3e41u32.to_le_bytes());
        map_top[0x18..0x20].copy_from_slice(&0x2000u64.to_le_bytes());
        map_top[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes());
        map_top[0x30..0x38].copy_from_slice(&va1.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        // Drop handle ref to A so only the live DMA record pins A, and rebind 0x3e41 to B.
        let mem_b = node.classes.memory.find(cl, 0x3e42).unwrap();
        let _ = node.classes.memory.remove(cl, 0x3e41);
        let mut rebound = mem_b;
        rebound.handle = 0x3e41;
        rebound.duped = true;
        node.classes.memory.insert(rebound).unwrap();

        eng.unmaps.clear();
        eng.fail_map_touched_confirmed = true;
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            status::NO_MEMORY.0
        );
        eng.fail_map_touched_confirmed = false;
        assert_eq!(
            eng.unmaps,
            vec![(gpu_id, 0, va1, 0x2000)],
            "touched exact remap with confirmed prefix rollback must retire full span"
        );
        assert!(
            node.classes.find_dma_map(cl, 0x70f1, 0x3e41, va1).is_none(),
            "old live DMA record must be removed after full-span retirement"
        );
        assert!(
            node.classes
                .memory
                .take_dma_va(cl, 0, 0x70f1, 0x3e41, va1, 0)
                .unwrap()
                .is_none(),
            "old VA-table entry must be discarded after full-span retirement"
        );
        assert!(
            os.freed_pages.contains(&tok_a),
            "old backing A must be unpinned and freed once full span is retired"
        );

        // Case 2: same touched exact remap (`touched = true, unconfirmed = false`), but full-span
        // unmap fails -> old live record is demoted in place to `pending_cleanup` keeping A pinned
        // until drain confirms retirement, while new backing B is released because `!unconfirmed`.
        let tok_c = alloc_sys(&mut node, &mut os, &mut eng, 0x3e43);
        let tok_d = alloc_sys(&mut node, &mut os, &mut eng, 0x3e44);
        let va2 = 0x2_c100_0000u64;
        map_top[12..16].copy_from_slice(&0x3e43u32.to_le_bytes());
        map_top[0x30..0x38].copy_from_slice(&va2.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        let mem_d = node.classes.memory.find(cl, 0x3e44).unwrap();
        let _ = node.classes.memory.remove(cl, 0x3e43);
        let _ = node.classes.memory.remove(cl, 0x3e44);
        let mut rebound_d = mem_d;
        rebound_d.handle = 0x3e43;
        rebound_d.duped = true;
        node.classes.memory.insert(rebound_d).unwrap();

        eng.unmaps.clear();
        eng.fail_map_touched_confirmed = true;
        eng.fail_unmap = true;
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            status::TIMEOUT.0
        );
        eng.fail_map_touched_confirmed = false;
        assert!(
            node.classes.find_dma_map(cl, 0x70f1, 0x3e43, va2).is_none(),
            "old record must be demoted from live even when full-span unmap fails"
        );
        assert!(
            !os.freed_pages.contains(&tok_c),
            "old backing C must remain pinned in pending_cleanup until full-span unmap succeeds"
        );
        assert!(
            node.classes
                .memory
                .take_dma_va(cl, 0, 0x70f1, 0x3e43, va2, 0)
                .unwrap()
                .is_none(),
            "stale VA-table entry for demoted record C must be discarded"
        );
        // Free handle 0x3e43 (which points to D): since `!failed_unconfirmed`, D is freed right away
        // while C stays pinned until drain recovers.
        let mut free_top = [0u8; 16];
        free_top[0..4].copy_from_slice(&cl.to_le_bytes());
        free_top[4..8].copy_from_slice(&dev.to_le_bytes());
        free_top[8..12].copy_from_slice(&0x3e43u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert!(
            os.freed_pages.contains(&tok_d),
            "new backing D was confirmed rolled back and must not leak a pin"
        );
        assert!(!os.freed_pages.contains(&tok_c));

        eng.fail_unmap = false;
        eng.unmaps.clear();
        {
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut os,
                engine: &mut eng,
                nested: &mut [],
            };
            bound.drain_pending_unmap_cleanups();
        }
        assert_eq!(eng.unmaps, vec![(gpu_id, 0, va2, 0x2000)]);
        assert!(
            os.freed_pages.contains(&tok_c),
            "old backing C must be freed once drain confirms full-span unmap"
        );
        assert!(!os.freed_pages.contains(&tok_b));
    }

    #[test]
    fn sysmem_depth_surface_maps_under_the_kind_its_allocation_chose() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1088u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(88, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let mut dev_p = device_block(cl);
        dev_p[48] = 0;
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_p);
        assert_eq!(st, 0);

        let mut dyn_p = [0u8; 24];
        dyn_p[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev, 0x70f2, 0x70, &mut dyn_p),
            0
        );

        // LOCATION_PCI (type, attr) and the kind `memmgrChooseKindZ_TU102` picks: D16, S8, D24S8,
        // D32F_S8, D32F, Z24S8, Z24X8 as DEPTH (1), then S8 as STENCIL (16)
        let surfaces = [
            (1u32, 0x423a_0002u32, 0x01u8),
            (1, 0x4202_0001, 0x02),
            (1, 0x420a_0004, 0x03),
            (1, 0x422e_0005, 0x04),
            (1, 0x4216_0004, 0x06),
            (1, 0x4202_0004, 0x05),
            (1, 0x421a_0004, 0x05),
            (16, 0x4202_0001, 0x02),
        ];
        for (handle, (ty, attr, kind)) in (0x3e60u32..).zip(surfaces) {
            let mut sp = [0u8; memory::PARAMS];
            sp[0..4].copy_from_slice(&1u32.to_le_bytes());
            sp[4..8].copy_from_slice(&ty.to_le_bytes());
            sp[24..28].copy_from_slice(&attr.to_le_bytes());
            sp[64..72].copy_from_slice(&0x2000u64.to_le_bytes());
            assert_eq!(
                alloc_with(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    cl,
                    dev,
                    handle,
                    memory::CLASS_SYSTEM,
                    &mut sp
                ),
                0
            );
            // a default mapping (flags name no page kind) takes the memory's own kind
            let mut map_top = [0u8; 0x40];
            map_top[0..4].copy_from_slice(&cl.to_le_bytes());
            map_top[4..8].copy_from_slice(&dev.to_le_bytes());
            map_top[8..12].copy_from_slice(&0x70f2u32.to_le_bytes());
            map_top[12..16].copy_from_slice(&handle.to_le_bytes());
            map_top[0x18..0x20].copy_from_slice(&0x2000u64.to_le_bytes());
            assert_eq!(
                run_escape(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    0x57,
                    &mut map_top,
                    &mut []
                ),
                0
            );
            assert_eq!(eng.sysmem_maps.last().unwrap().4, kind, "{ty} {attr:#x}");
        }
    }

    #[test]
    fn r8_exact_remap_failure_before_any_pte_write_preserves_old_live_mapping() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1087u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(87, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let mut dev_p = device_block(cl);
        dev_p[48] = 0;
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_p);
        assert_eq!(st, 0);

        let mut dyn_p = [0u8; 24];
        dyn_p[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev, 0x70f2, 0x70, &mut dyn_p),
            0
        );

        let mut sp = [0u8; memory::PARAMS];
        sp[0..4].copy_from_slice(&1u32.to_le_bytes());
        sp[24..28].copy_from_slice(&((1u32 << 25) | (1u32 << 27)).to_le_bytes());
        sp[64..72].copy_from_slice(&0x2000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x3e51,
                memory::CLASS_SYSTEM,
                &mut sp
            ),
            0
        );
        let tok_a = match node.classes.memory.find(cl, 0x3e51).unwrap().backing {
            Backing::System { pages, .. } => pages,
            _ => panic!("expected sysmem backing"),
        };

        let va = 0x2_d000_0000u64;
        let mut map_top = [0u8; 0x40];
        map_top[0..4].copy_from_slice(&cl.to_le_bytes());
        map_top[4..8].copy_from_slice(&dev.to_le_bytes());
        map_top[8..12].copy_from_slice(&0x70f2u32.to_le_bytes());
        map_top[12..16].copy_from_slice(&0x3e51u32.to_le_bytes());
        map_top[0x18..0x20].copy_from_slice(&0x2000u64.to_le_bytes());
        map_top[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes());
        map_top[0x30..0x38].copy_from_slice(&va.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );

        // Fail exact remap BEFORE any PTE write (`touched = false, unconfirmed = false`).
        eng.unmaps.clear();
        eng.fail_map_before_write = true;
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            status::NO_MEMORY.0
        );
        eng.fail_map_before_write = false;

        assert!(
            eng.unmaps.is_empty(),
            "failure before any PTE write must not unmap the untouched old mapping"
        );
        assert!(
            node.classes.find_dma_map(cl, 0x70f2, 0x3e51, va).is_some(),
            "old live DMA record must stay intact on failure before any PTE write"
        );
        assert!(!os.freed_pages.contains(&tok_a));
        // Old VA-table entry must still be intact before issuing the unmap.
        assert!(
            node.classes.memory.dma_mappings.iter().flatten().any(|m| {
                m.client == cl
                    && m.dma == 0x70f2
                    && m.memory == 0x3e51
                    && m.base == va
                    && m.mapped_size == 0x2000
            }),
            "old VA-table entry must stay intact on failure before any PTE write"
        );
        // Hardware cleanup via unmap succeeds cleanly.
        let mut unmap_top = [0u8; 0x30];
        unmap_top[0..4].copy_from_slice(&cl.to_le_bytes());
        unmap_top[4..8].copy_from_slice(&dev.to_le_bytes());
        unmap_top[8..12].copy_from_slice(&0x70f2u32.to_le_bytes());
        unmap_top[12..16].copy_from_slice(&0x3e51u32.to_le_bytes());
        unmap_top[0x18..0x20].copy_from_slice(&va.to_le_bytes());
        unmap_top[0x20..0x28].copy_from_slice(&0x2000u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x58,
                &mut unmap_top,
                &mut []
            ),
            0
        );
        assert_eq!(eng.unmaps, vec![(gpu_id, 0, va, 0x2000)]);
    }

    #[test]
    fn r8_freeing_duped_sparse_reservation_preserves_original_until_last_ref() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1088u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(88, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let mut dev_p = device_block(cl);
        dev_p[48] = 0;
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_p);
        assert_eq!(st, 0);

        // Allocate sparse 0x50a0 reservation at fixed VA.
        let va = 0x2_e000_0000u64;
        let sparse_len = 0x20_0000u64;
        let mut virt_p = [0u8; memory::PARAMS];
        virt_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        virt_p[8..12].copy_from_slice(
            &(memory::FLAG_VIRTUAL | memory::FLAG_FIXED | memory::FLAG_SPARSE).to_le_bytes(),
        );
        virt_p[64..72].copy_from_slice(&sparse_len.to_le_bytes());
        virt_p[80..88].copy_from_slice(&va.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x50a1,
                memory::CLASS_VIRTUAL,
                &mut virt_p
            ),
            0
        );

        // Duplicate the sparse reservation via RM_DUP_OBJECT (0x34).
        let mut dup_top = [0u8; 28];
        dup_top[0..4].copy_from_slice(&cl.to_le_bytes());
        dup_top[4..8].copy_from_slice(&dev.to_le_bytes());
        dup_top[8..12].copy_from_slice(&0x50a2u32.to_le_bytes());
        dup_top[12..16].copy_from_slice(&cl.to_le_bytes());
        dup_top[16..20].copy_from_slice(&0x50a1u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_DUP_OBJECT,
                &mut dup_top,
                &mut []
            ),
            0
        );

        // Map backing through the original sparse handle `0x50a1`.
        let mut sp = [0u8; memory::PARAMS];
        sp[0..4].copy_from_slice(&1u32.to_le_bytes());
        sp[24..28].copy_from_slice(&((1u32 << 25) | (1u32 << 27)).to_le_bytes());
        sp[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x3e61,
                memory::CLASS_SYSTEM,
                &mut sp
            ),
            0
        );
        let mut map_top = [0u8; 0x40];
        map_top[0..4].copy_from_slice(&cl.to_le_bytes());
        map_top[4..8].copy_from_slice(&dev.to_le_bytes());
        map_top[8..12].copy_from_slice(&0x50a1u32.to_le_bytes());
        map_top[12..16].copy_from_slice(&0x3e61u32.to_le_bytes());
        map_top[0x18..0x20].copy_from_slice(&0x1_0000u64.to_le_bytes());
        map_top[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes());
        map_top[0x30..0x38].copy_from_slice(&va.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        assert!(node.classes.find_dma_map(cl, 0x50a1, 0x3e61, va).is_some());

        // Free the duplicate `0x50a2`: must NOT unmap sparse PTEs or drop `0x50a1`'s live mapping!
        eng.unmaps.clear();
        eng.unmap_sparse_log.clear();
        let mut free_top = [0u8; 16];
        free_top[0..4].copy_from_slice(&cl.to_le_bytes());
        free_top[4..8].copy_from_slice(&dev.to_le_bytes());
        free_top[8..12].copy_from_slice(&0x50a2u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert!(
            eng.unmaps.is_empty(),
            "freeing duplicate sparse reservation must not clear original's PTEs"
        );
        assert!(
            node.classes.find_dma_map(cl, 0x50a1, 0x3e61, va).is_some(),
            "original handle's live DMA mapping must remain intact"
        );

        // Now free the original (LAST reference `0x50a1`): must tear down its live mapping AND
        // clear the whole sparse reservation range with `restore_sparse = false`.
        free_top[8..12].copy_from_slice(&0x50a1u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert!(
            eng.unmap_sparse_log
                .contains(&(gpu_id, 0, va, sparse_len, false)),
            "freeing the last sparse reference must clear whole-range sparse PTEs"
        );
        assert!(node.classes.find_dma_map(cl, 0x50a1, 0x3e61, va).is_none());
    }

    #[test]
    fn r8_unconfirmed_sparse_free_record_oom_retains_orphan_va_reservation() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1089u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(89, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let mut dev_p = device_block(cl);
        dev_p[48] = 0;
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_p);
        assert_eq!(st, 0);

        let va = 0x1_2000_0000u64;
        let sparse_len = 0x20_0000u64;
        let mut virt_p = [0u8; memory::PARAMS];
        virt_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        virt_p[8..12].copy_from_slice(
            &(memory::FLAG_VIRTUAL | memory::FLAG_FIXED | memory::FLAG_SPARSE).to_le_bytes(),
        );
        virt_p[64..72].copy_from_slice(&sparse_len.to_le_bytes());
        virt_p[80..88].copy_from_slice(&va.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x50b1,
                memory::CLASS_VIRTUAL,
                &mut virt_p
            ),
            0
        );

        // Simulate unmap failure (`!retired`) AND `record_dma_map` OOM on free.
        eng.fail_unmap = true;
        node.classes.fail_dma_map_record = true;
        let mut free_top = [0u8; 16];
        free_top[0..4].copy_from_slice(&cl.to_le_bytes());
        free_top[4..8].copy_from_slice(&dev.to_le_bytes());
        free_top[8..12].copy_from_slice(&0x50b1u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        node.classes.fail_dma_map_record = false;
        eng.fail_unmap = false;

        // Re-allocating the same fixed VA range via 0x50a0 must be rejected because the orphan
        // `client: 0, handle: 0` reservation still quarantines `[va, va + sparse_len)`.
        let mut retry_p = [0u8; memory::PARAMS];
        retry_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        retry_p[8..12].copy_from_slice(&(memory::FLAG_VIRTUAL | memory::FLAG_FIXED).to_le_bytes());
        retry_p[64..72].copy_from_slice(&sparse_len.to_le_bytes());
        retry_p[80..88].copy_from_slice(&va.to_le_bytes());
        assert_ne!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x50b2,
                memory::CLASS_VIRTUAL,
                &mut retry_p
            ),
            0,
            "fixed 0x50a0 must not reuse quarantined orphan VA range"
        );

        // Dynamic `alloc_dma_va` (which starts at `0x1_2000_0000`) must skip past the quarantined
        // `[0x1_2000_0000, 0x1_2020_0000)` orphan range as well.
        let dev_sid = node.classes.device_default_space_id(cl, dev);
        let (dyn_va, _) = node
            .classes
            .alloc_dma_va(
                cl, 0, 0x70f9, 0x3e99, gpu_id, 0, dev_sid, 0x1_0000, 0x1_0000, None,
            )
            .expect("dynamic VA alloc must succeed outside quarantined range");
        assert!(
            dyn_va >= va + sparse_len,
            "alloc_dma_va returned {dyn_va:#x} overlapping quarantined [{va:#x}, {:#x})",
            va + sparse_len
        );
    }

    #[test]
    fn r9_pending_and_demoted_sparse_cleanup_retargets_to_surviving_dup() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1090u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(90, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let mut dev_p = device_block(cl);
        dev_p[48] = 0;
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_p);
        assert_eq!(st, 0);

        // 1. Allocate sparse 0x50a0 (0x50a1) and duplicate it to 0x50a2.
        let va = 0x2_f000_0000u64;
        let sparse_len = 0x20_0000u64;
        let mut virt_p = [0u8; memory::PARAMS];
        virt_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        virt_p[8..12].copy_from_slice(
            &(memory::FLAG_VIRTUAL | memory::FLAG_FIXED | memory::FLAG_SPARSE).to_le_bytes(),
        );
        virt_p[64..72].copy_from_slice(&sparse_len.to_le_bytes());
        virt_p[80..88].copy_from_slice(&va.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev,
                0x50a1,
                memory::CLASS_VIRTUAL,
                &mut virt_p
            ),
            0
        );
        let mut dup_top = [0u8; 28];
        dup_top[0..4].copy_from_slice(&cl.to_le_bytes());
        dup_top[4..8].copy_from_slice(&dev.to_le_bytes());
        dup_top[8..12].copy_from_slice(&0x50a2u32.to_le_bytes());
        dup_top[12..16].copy_from_slice(&cl.to_le_bytes());
        dup_top[16..20].copy_from_slice(&0x50a1u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_DUP_OBJECT,
                &mut dup_top,
                &mut []
            ),
            0
        );

        // 2. Map backing 0x3e61 at `va` and backing 0x3e62 at `va + 0x1_0000` through 0x50a1.
        for (h_mem, off) in [(0x3e61u32, 0u64), (0x3e62u32, 0x1_0000u64)] {
            let mut sp = [0u8; memory::PARAMS];
            sp[0..4].copy_from_slice(&1u32.to_le_bytes());
            sp[24..28].copy_from_slice(&((1u32 << 25) | (1u32 << 27)).to_le_bytes());
            sp[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
            assert_eq!(
                alloc_with(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    cl,
                    dev,
                    h_mem,
                    memory::CLASS_SYSTEM,
                    &mut sp
                ),
                0
            );
            let mut map_top = [0u8; 0x40];
            map_top[0..4].copy_from_slice(&cl.to_le_bytes());
            map_top[4..8].copy_from_slice(&dev.to_le_bytes());
            map_top[8..12].copy_from_slice(&0x50a1u32.to_le_bytes());
            map_top[12..16].copy_from_slice(&h_mem.to_le_bytes());
            map_top[0x18..0x20].copy_from_slice(&0x1_0000u64.to_le_bytes());
            map_top[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes());
            map_top[0x30..0x38].copy_from_slice(&(va + off).to_le_bytes());
            assert_eq!(
                run_escape(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who,
                    0x57,
                    &mut map_top,
                    &mut []
                ),
                0
            );
        }

        // 3. Free backing 0x3e61 while unmap times out -> creates `pending_cleanup` on 0x50a1.
        eng.fail_unmap = true;
        let mut free_top = [0u8; 16];
        free_top[0..4].copy_from_slice(&cl.to_le_bytes());
        free_top[4..8].copy_from_slice(&dev.to_le_bytes());
        free_top[8..12].copy_from_slice(&0x3e61u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );

        // 4. Free 0x50a1 while unmap is still failing and 0x50a2 survives:
        //    - existing pending_cleanup for `va` must be retargeted to (cl, 0x50a2) with dma_sparse=true
        //    - live mapping 0x3e62 at `va + 0x1_0000` demotes to pending_cleanup retargeted to (cl, 0x50a2)
        free_top[8..12].copy_from_slice(&0x50a1u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );

        // Recover unmap and drain pending cleanups while 0x50a2 is still alive:
        // BOTH ranges must be unmapped with `restore_sparse = true`!
        eng.fail_unmap = false;
        eng.unmap_sparse_log.clear();
        free_top[8..12].copy_from_slice(&0x3e62u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert!(
            eng.unmap_sparse_log
                .contains(&(gpu_id, 0, va, 0x1_0000, true)),
            "retargeted pending_cleanup must restore SPARSE_PTE while duplicate 0x50a2 survives; log={:?}",
            eng.unmap_sparse_log
        );
        assert!(
            eng.unmap_sparse_log
                .contains(&(gpu_id, 0, va + 0x1_0000, 0x1_0000, true)),
            "retargeted demoted cleanup must restore SPARSE_PTE while duplicate 0x50a2 survives; log={:?}",
            eng.unmap_sparse_log
        );

        // 5. Finally free 0x50a2 (LAST sparse ref): must clear whole reservation with `restore_sparse = false`.
        eng.unmap_sparse_log.clear();
        free_top[8..12].copy_from_slice(&0x50a2u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert!(
            eng.unmap_sparse_log
                .contains(&(gpu_id, 0, va, sparse_len, false)),
            "freeing the last surviving duplicate 0x50a2 must clear SPARSE_PTE with restore_sparse=false"
        );
    }

    #[test]
    fn r9_sibling_device_handle0_sparse_and_cross_client_orphan_quarantine_and_fb_info() {
        use crate::rmapi::gpu::fb_info_v2_with_heap;

        // 1. PRRT_kwDOV-kH5s7AWxnd & #817: unbacked placeholder FB_GET_INFO_V2 indices return
        //    INVALID_ARGUMENT, while RAM_SIZE (0x7) and TOTAL_RAM_SIZE (0x8) both return ram_kib.
        let bars = PciBars {
            bar0: 0xde00_0000,
            bar0_size: 0x100_0000,
            bar1: 0x40_0000_0000,
            bar1_size: 0x1000_0000,
            bar2: 0x50_0000_0000,
            bar2_size: 0x200_0000,
        };
        for bad_idx in [
            0x0u32, 0x1, 0x2, 0x3, 0xc, 0xe, 0xf, 0x15, 0x1c, 0x1e, 0x21, 0x24, 0x29, 0x2a, 0x2c,
            0x2f, 0x31, 0x35, 0x37, 0x38, 0x39,
        ] {
            let mut fb_params = [0u8; 12];
            fb_params[0..4].copy_from_slice(&1u32.to_le_bytes());
            fb_params[4..8].copy_from_slice(&bad_idx.to_le_bytes());
            assert_eq!(
                fb_info_v2_with_heap(&bars, 0x2_0000_0000, None, 0, &mut fb_params),
                status::INVALID_ARGUMENT,
                "unbacked FB_GET_INFO index {bad_idx:#x} must return INVALID_ARGUMENT"
            );
        }
        let mut fb_78 = [0u8; 20];
        fb_78[0..4].copy_from_slice(&2u32.to_le_bytes());
        fb_78[4..8].copy_from_slice(&0x7u32.to_le_bytes());
        fb_78[12..16].copy_from_slice(&0x8u32.to_le_bytes());
        assert_eq!(
            fb_info_v2_with_heap(&bars, 0x2_0000_0000, None, 0, &mut fb_78),
            status::OK
        );
        let expected_ram_kib = (0x2_0000_0000u64 >> 10) as u32;
        assert_eq!(
            u32::from_le_bytes(fb_78[8..12].try_into().unwrap()),
            expected_ram_kib
        );
        assert_eq!(
            u32::from_le_bytes(fb_78[16..20].try_into().unwrap()),
            expected_ram_kib
        );

        // 2. PRRT_kwDOV-kH5s7AWxng & PRRT_kwDOV-kH5s7AXRX3:
        //    - Two sibling Devices sharing the native default hardware root (`space_pdb == 0`)
        //      MUST NOT reserve overlapping fixed sparse ranges even when their software
        //      `default_space_id`s differ.
        //    - Once given independent SplitVAS roots (`space_pdb != 0`), identical VAs ARE allowed
        //      and freeing one retires its own root without being suppressed by the sibling.
        let mut node = Box::new(Node::new());
        let gpu_id = 0x1091u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who1 = caller(91, false, 1);
        let who2 = caller(92, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl1 = root(&mut node, &who1);
        let mut dev_p1 = device_block(cl1);
        dev_p1[48] = 0;
        let (st, dev1) = alloc(&mut node, &who1, cl1, CLASS_DEVICE, &dev_p1);
        assert_eq!(st, 0);
        let (st, dev2) = alloc(&mut node, &who1, cl1, CLASS_DEVICE, &dev_p1);
        assert_eq!(st, 0);
        assert_ne!(
            node.classes.device_default_space_id(cl1, dev1),
            node.classes.device_default_space_id(cl1, dev2)
        );

        let va = 0x2_a000_0000u64;
        let sparse_len = 0x20_0000u64;
        let mut virt_p = [0u8; memory::PARAMS];
        virt_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        virt_p[8..12].copy_from_slice(
            &(memory::FLAG_VIRTUAL | memory::FLAG_FIXED | memory::FLAG_SPARSE).to_le_bytes(),
        );
        virt_p[64..72].copy_from_slice(&sparse_len.to_le_bytes());
        virt_p[80..88].copy_from_slice(&va.to_le_bytes());
        let mut virt_p2 = virt_p;
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                cl1,
                dev1,
                0x50c1,
                memory::CLASS_VIRTUAL,
                &mut virt_p
            ),
            0
        );
        // Sibling Device sharing the native default root (`space_pdb == 0`) must be rejected.
        assert_ne!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                cl1,
                dev2,
                0x50c2,
                memory::CLASS_VIRTUAL,
                &mut virt_p2
            ),
            0,
            "sibling Device sharing native default root (space_pdb == 0) must not reserve overlapping sparse VA"
        );

        // Give dev1 and dev2 independent SplitVAS default roots (`space_pdb != 0`): now dev2 CAN
        // reserve the identical VA on its own SplitVAS root, and freeing dev1's reservation retires
        // dev1's root cleanly without being suppressed by dev2.
        let pdb1 = PageDir {
            address: 0x4400_0000,
            entries: 512,
            sysmem: false,
        };
        let pdb2 = PageDir {
            address: 0x4500_0000,
            entries: 512,
            sysmem: false,
        };
        assert_eq!(
            node.classes
                .set_device_default_directory(cl1, dev1, Some(pdb1)),
            status::OK
        );
        assert_eq!(
            node.classes
                .set_device_default_directory(cl1, dev2, Some(pdb2)),
            status::OK
        );
        let mut virt_p2_split = [0u8; memory::PARAMS];
        virt_p2_split[0..4].copy_from_slice(&1u32.to_le_bytes());
        virt_p2_split[8..12].copy_from_slice(
            &(memory::FLAG_VIRTUAL | memory::FLAG_FIXED | memory::FLAG_SPARSE).to_le_bytes(),
        );
        virt_p2_split[64..72].copy_from_slice(&sparse_len.to_le_bytes());
        virt_p2_split[80..88].copy_from_slice(&va.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                cl1,
                dev2,
                0x50c2,
                memory::CLASS_VIRTUAL,
                &mut virt_p2_split
            ),
            0,
            "independent SplitVAS root (space_pdb != 0) must be allowed to reserve identical VA"
        );
        eng.unmap_sparse_log.clear();
        let mut free_top = [0u8; 16];
        free_top[0..4].copy_from_slice(&cl1.to_le_bytes());
        free_top[4..8].copy_from_slice(&dev1.to_le_bytes());
        free_top[8..12].copy_from_slice(&0x50c1u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        assert!(
            eng.unmap_sparse_log
                .contains(&(gpu_id, pdb1.address, va, sparse_len, false)),
            "freeing handle-0 sparse reservation on dev1 must retire dev1's SplitVAS root"
        );

        // 3. PRRT_kwDOV-kH5s7AWxni: orphan created on native shared default root (space_pdb == 0)
        //    must block fixed 0x50a0 reuse by a DIFFERENT client sharing that native root.
        let (st, dev_native) = alloc(&mut node, &who1, cl1, CLASS_DEVICE, &dev_p1);
        assert_eq!(st, 0);
        let mut virt_native = [0u8; memory::PARAMS];
        virt_native[0..4].copy_from_slice(&1u32.to_le_bytes());
        virt_native[8..12].copy_from_slice(
            &(memory::FLAG_VIRTUAL | memory::FLAG_FIXED | memory::FLAG_SPARSE).to_le_bytes(),
        );
        virt_native[64..72].copy_from_slice(&sparse_len.to_le_bytes());
        virt_native[80..88].copy_from_slice(&va.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                cl1,
                dev_native,
                0x50c9,
                memory::CLASS_VIRTUAL,
                &mut virt_native
            ),
            0
        );
        eng.fail_unmap = true;
        node.classes.fail_dma_map_record = true;
        free_top[4..8].copy_from_slice(&dev_native.to_le_bytes());
        free_top[8..12].copy_from_slice(&0x50c9u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_FREE,
                &mut free_top,
                &mut []
            ),
            0
        );
        node.classes.fail_dma_map_record = false;
        eng.fail_unmap = false;

        let cl2 = root(&mut node, &who2);
        let mut dev_p2 = device_block(cl2);
        dev_p2[48] = 0;
        let dev_c2 = 0x8002u32;
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who2,
                cl2,
                cl2,
                dev_c2,
                CLASS_DEVICE,
                &mut dev_p2,
            ),
            0
        );
        let mut cl2_virt = [0u8; memory::PARAMS];
        cl2_virt[0..4].copy_from_slice(&1u32.to_le_bytes());
        cl2_virt[8..12].copy_from_slice(&(memory::FLAG_VIRTUAL | memory::FLAG_FIXED).to_le_bytes());
        cl2_virt[64..72].copy_from_slice(&sparse_len.to_le_bytes());
        cl2_virt[80..88].copy_from_slice(&va.to_le_bytes());
        assert_ne!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who2,
                cl2,
                dev_c2,
                0x50c3,
                memory::CLASS_VIRTUAL,
                &mut cl2_virt
            ),
            0,
            "second client on shared native default root must see quarantined orphan VA range"
        );
    }

    #[test]
    fn r10_same_client_two_devices_dynamic_va_and_quarantine_and_backing_and_ctx_dma2_vas() {
        let mut node = Box::new(Node::new());
        let gpu_id = 0x109a_u32;
        node.gpus.add(ga106(0, gpu_id)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(100, false, 1);
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl = root(&mut node, &who);
        let mut dev_p = device_block(cl);
        dev_p[48] = 0;
        let (st, dev1) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_p);
        assert_eq!(st, 0);
        let (st, dev2) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_p);
        assert_eq!(st, 0);
        assert_ne!(
            node.classes.device_default_space_id(cl, dev1),
            node.classes.device_default_space_id(cl, dev2)
        );
        let pdb1 = PageDir {
            address: 0x4600_0000,
            entries: 512,
            sysmem: false,
        };
        let pdb2 = PageDir {
            address: 0x4700_0000,
            entries: 512,
            sysmem: false,
        };
        assert_eq!(
            node.classes
                .set_device_default_directory(cl, dev1, Some(pdb1)),
            status::OK
        );
        assert_eq!(
            node.classes
                .set_device_default_directory(cl, dev2, Some(pdb2)),
            status::OK
        );

        // 1. PRRT_kwDOV-kH5s7AXRXz: One client owns two Devices on the same GPU.
        //    dev2 creates a 0x90f1 GPU_DEVICE_DEFAULT alias and reserves the first dynamic VA slot
        //    (0x1_2000_0000) via that alias with NO dma_maps record. A dynamic DMA_MAP on dev2's
        //    0x70 handle must pass dev2's resolved space_id into alloc_dma_va and skip the slot.
        let mut alias_p = [0u8; 56];
        alias_p[0..4].copy_from_slice(&3u32.to_le_bytes()); // GPU_DEVICE_DEFAULT
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev2,
                0x90a2,
                0x90f1,
                &mut alias_p
            ),
            0
        );
        let first_dyn_va = 0x1_2000_0000u64;
        let mut res_p = [0u8; memory::PARAMS];
        res_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        res_p[8..12].copy_from_slice(&(memory::FLAG_VIRTUAL | memory::FLAG_FIXED).to_le_bytes());
        res_p[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        res_p[80..88].copy_from_slice(&first_dyn_va.to_le_bytes());
        res_p[108..112].copy_from_slice(&0x90a2u32.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev2,
                0x50d1,
                memory::CLASS_VIRTUAL,
                &mut res_p
            ),
            0
        );
        let mut v70_p = [0u8; 24];
        v70_p[8..16].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, who, cl, dev2, 0x70d2, 0x70, &mut v70_p),
            0
        );
        let mut sys_p = [0u8; memory::PARAMS];
        sys_p[0..4].copy_from_slice(&1u32.to_le_bytes());
        sys_p[24..28].copy_from_slice(&(2u32 << 25).to_le_bytes()); // SYSMEM
        sys_p[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev2,
                0x3ed1,
                memory::CLASS_SYSTEM,
                &mut sys_p
            ),
            0
        );
        let mut map_top = [0u8; 0x40];
        map_top[0..4].copy_from_slice(&cl.to_le_bytes());
        map_top[4..8].copy_from_slice(&dev2.to_le_bytes());
        map_top[8..12].copy_from_slice(&0x70d2u32.to_le_bytes());
        map_top[12..16].copy_from_slice(&0x3ed1u32.to_le_bytes());
        map_top[0x18..0x20].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_top,
                &mut []
            ),
            0
        );
        let mapped_va = u64::from_le_bytes(map_top[0x30..0x38].try_into().unwrap());
        assert!(
            mapped_va >= first_dyn_va + 0x1_0000,
            "dev2 dynamic DMA VA {mapped_va:#x} must skip dev2's 0x90f1 alias reservation at {first_dyn_va:#x}"
        );

        // 2. PRRT_kwDOV-kH5s7AXRX7: A QuarantinedVirtual range with no dma_maps record must block
        //    both fixed DMA_MAP (via reserve_dma_map) and dynamic fallback (alloc_space_dma_va)
        //    using hw_space_matches(gpu, space_pdb, space_id).
        let q_va = 0x40_0000_0000u64;
        let q_len = 0x20_0000u64;
        let dev2_sid = node.classes.device_default_space_id(cl, dev2);
        assert!(node
            .classes
            .memory
            .insert(memory::Object {
                client: 0,
                handle: 0,
                gpu: gpu_id,
                size: q_len,
                backing: Backing::QuarantinedVirtual {
                    space_pdb: pdb2.address,
                    space_id: dev2_sid,
                    range: memory::Extent {
                        base: q_va,
                        last: q_va + q_len - 1,
                    },
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .is_ok());
        // Fixed DMA_MAP overlapping the quarantined extent must be rejected.
        let mut fixed_q = [0u8; 0x40];
        fixed_q[0..4].copy_from_slice(&cl.to_le_bytes());
        fixed_q[4..8].copy_from_slice(&dev2.to_le_bytes());
        fixed_q[8..12].copy_from_slice(&0x70d2u32.to_le_bytes());
        fixed_q[12..16].copy_from_slice(&0x3ed1u32.to_le_bytes());
        fixed_q[0x18..0x20].copy_from_slice(&0x1_0000u64.to_le_bytes());
        fixed_q[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes()); // FLAG_DMA_OFFSET_FIXED
        fixed_q[0x30..0x38].copy_from_slice(&q_va.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut fixed_q,
                &mut []
            ),
            status::INVALID_ARGUMENT.0,
            "fixed DMA_MAP overlapping QuarantinedVirtual range must fail with INVALID_ARGUMENT"
        );
        // Dynamic fallback alloc_space_dma_va must skip the quarantined extent even when queried
        // with matching space_id (via hw_space_matches), while an unrelated SplitVAS root is unaffected.
        let fallback_va_same_sid = node
            .classes
            .alloc_space_dma_va(gpu_id, 0, dev2_sid, 0x1_0000, 0x1_0000);
        assert!(
            fallback_va_same_sid >= q_va + q_len,
            "alloc_space_dma_va {fallback_va_same_sid:#x} must skip QuarantinedVirtual matched by space_id"
        );
        let fallback_va_same_pdb =
            node.classes
                .alloc_space_dma_va(gpu_id, pdb2.address, dev2_sid, 0x1_0000, 0x1_0000);
        assert!(
            fallback_va_same_pdb >= q_va + q_len,
            "alloc_space_dma_va {fallback_va_same_pdb:#x} must skip QuarantinedVirtual matched by (pdb, space_id)"
        );
        let dev1_sid = node.classes.device_default_space_id(cl, dev1);
        let fallback_va_other_root =
            node.classes
                .alloc_space_dma_va(gpu_id, pdb1.address, dev1_sid, 0x1_0000, 0x1_0000);
        assert_eq!(
            fallback_va_other_root, q_va,
            "independent SplitVAS root must not be blocked by dev2's QuarantinedVirtual extent"
        );

        // 3. PRRT_kwDOV-kH5s7AXRYB, PRRT_kwDOV-kH5s7AXq0D & PRRT_kwDOV-kH5s7AX6Uo: Nonempty
        //    DMA_MAP with unsupported backing (Backing::Virtual) must return INVALID_ARGUMENT
        //    BEFORE attempting either fixed or dynamic VA reservation (and without pinning an
        //    export slot). On un-ranged `0x70d2` (`virt_range.is_none()`), a fixed VA of
        //    `0xffff_ffff_ffff_f000` with `req_len = 0x2000` overflows `base + span - 1` inside
        //    `record_dma_va_transactional`, which would return `NO_MEMORY` if reservation ran
        //    before the backing check; returning `INVALID_ARGUMENT` proves early rejection.
        assert!(
            matches!(
                node.classes.memory.find(cl, 0x70d2).map(|m| m.backing),
                Some(Backing::Virtual { range: None, .. })
            ),
            "0x70d2 must be an un-ranged virtual handle"
        );
        let before_va_count = node.classes.memory.dma_mappings.iter().flatten().count();
        let before_pin_count = node.classes.memory.export_pin_count();
        let before_dyn_calls = node.classes.alloc_dma_va_calls;
        let mut bad_map = [0u8; 0x40];
        bad_map[0..4].copy_from_slice(&cl.to_le_bytes());
        bad_map[4..8].copy_from_slice(&dev2.to_le_bytes());
        bad_map[8..12].copy_from_slice(&0x70d2u32.to_le_bytes());
        bad_map[12..16].copy_from_slice(&0x50d1u32.to_le_bytes()); // Backing::Virtual (size 0x1_0000)
        bad_map[0x18..0x20].copy_from_slice(&0x2000u64.to_le_bytes());
        bad_map[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes()); // FLAG_DMA_OFFSET_FIXED
        bad_map[0x30..0x38].copy_from_slice(&0xffff_ffff_ffff_f000u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut bad_map,
                &mut []
            ),
            status::INVALID_ARGUMENT.0,
            "unsupported Backing::Virtual with overflowing fixed VA must return INVALID_ARGUMENT before record_dma_va_transactional (not NO_MEMORY)"
        );
        // Also verify dynamic path rejects BEFORE entering alloc_dma_va and leaks no export pin.
        bad_map[0x18..0x20].copy_from_slice(&0x1000u64.to_le_bytes());
        bad_map[0x20..0x24].copy_from_slice(&0u32.to_le_bytes());
        bad_map[0x30..0x38].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut bad_map,
                &mut []
            ),
            status::INVALID_ARGUMENT.0
        );
        assert_eq!(
            node.classes.alloc_dma_va_calls, before_dyn_calls,
            "rejected Virtual-backing dynamic DMA_MAP must not call alloc_dma_va"
        );
        assert_eq!(
            node.classes.memory.dma_mappings.iter().flatten().count(),
            before_va_count,
            "rejected Virtual-backing DMA_MAP must leave VA table untouched"
        );
        assert_eq!(
            node.classes.memory.export_pin_count(),
            before_pin_count,
            "rejected Virtual-backing DMA_MAP must not leak an export pin"
        );

        // 5. PRRT_kwDOV-kH5s7AXqz9: An unbound explicit 0x90f1 VA space (`space_pdb == 0`)
        //    must NOT inherit native-default (`space_pdb == 0`) DMA reservations during fixed
        //    0x50a0 allocation, while native-default overlap rejection stays intact.
        let (st, dev_nat_check) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_p);
        assert_eq!(st, 0);
        let mut nat_70_p = [0u8; 24];
        nat_70_p[8..16].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev_nat_check,
                0x70f1,
                0x70,
                &mut nat_70_p
            ),
            0
        );
        let nat_va = 0x2_4000_0000u64;
        let mut nat_map = [0u8; 0x40];
        nat_map[0..4].copy_from_slice(&cl.to_le_bytes());
        nat_map[4..8].copy_from_slice(&dev_nat_check.to_le_bytes());
        nat_map[8..12].copy_from_slice(&0x70f1u32.to_le_bytes());
        nat_map[12..16].copy_from_slice(&0x3ed1u32.to_le_bytes());
        nat_map[0x18..0x20].copy_from_slice(&0x1_0000u64.to_le_bytes());
        nat_map[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes()); // FLAG_DMA_OFFSET_FIXED
        nat_map[0x30..0x38].copy_from_slice(&nat_va.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut nat_map,
                &mut []
            ),
            0
        );
        // Native default fixed 0x50a0 at nat_va must still be blocked by the native DMA map.
        let mut nat_res = [0u8; memory::PARAMS];
        nat_res[0..4].copy_from_slice(&1u32.to_le_bytes());
        nat_res[8..12].copy_from_slice(&(memory::FLAG_VIRTUAL | memory::FLAG_FIXED).to_le_bytes());
        nat_res[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        nat_res[80..88].copy_from_slice(&nat_va.to_le_bytes());
        assert_ne!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev_nat_check,
                0x50f1,
                memory::CLASS_VIRTUAL,
                &mut nat_res
            ),
            0,
            "native default 0x50a0 reservation must still reject overlap with native DMA map"
        );
        // Unbound explicit 0x90f1 VA space (pdb == 0) must succeed at nat_va.
        let mut unbound_vas_p = [0u8; 56];
        unbound_vas_p[8..16].copy_from_slice(&0x0000_0100_0000_0000u64.to_le_bytes());
        unbound_vas_p[40..48].copy_from_slice(&0x0000_0000_0010_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev_nat_check,
                0x90f9,
                0x90f1,
                &mut unbound_vas_p
            ),
            0
        );
        let mut unbound_res = [0u8; memory::PARAMS];
        unbound_res[0..4].copy_from_slice(&1u32.to_le_bytes());
        unbound_res[8..12]
            .copy_from_slice(&(memory::FLAG_VIRTUAL | memory::FLAG_FIXED).to_le_bytes());
        unbound_res[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        unbound_res[80..88].copy_from_slice(&nat_va.to_le_bytes());
        unbound_res[108..112].copy_from_slice(&0x90f9u32.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev_nat_check,
                0x50f2,
                memory::CLASS_VIRTUAL,
                &mut unbound_res
            ),
            0,
            "unbound explicit 0x90f1 VA space must not inherit native-default DMA reservations"
        );

        // 4. PRRT_kwDOV-kH5s7AXRYG: RM_ALLOC_CONTEXT_DMA2 promoting a 0x70 handle bound to an
        //    explicit 0x90f1 SplitVAS must preserve that VAS selector on subsequent DMA_MAP.
        let mut vas_new_p = [0u8; 56];
        vas_new_p[8..16].copy_from_slice(&0x0000_0100_0000_0000u64.to_le_bytes());
        vas_new_p[40..48].copy_from_slice(&0x0000_0000_0010_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev1,
                0x90e1,
                0x90f1,
                &mut vas_new_p
            ),
            0
        );
        let split_pdb = PageDir {
            address: 0x4800_0000,
            entries: 512,
            sysmem: false,
        };
        assert_eq!(
            node.classes
                .set_split_vas_directory(cl, 0x90e1, Some(split_pdb)),
            status::OK
        );
        let mut src_70_p = [0u8; 24];
        src_70_p[8..16].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
        src_70_p[16..20].copy_from_slice(&0x90e1u32.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                who,
                cl,
                dev1,
                0x70e1,
                0x70,
                &mut src_70_p
            ),
            0
        );
        let mut ctx_dma2_top = [0u8; 0x38];
        ctx_dma2_top[0..4].copy_from_slice(&cl.to_le_bytes());
        ctx_dma2_top[4..8].copy_from_slice(&dev1.to_le_bytes());
        ctx_dma2_top[8..12].copy_from_slice(&0x70e2u32.to_le_bytes()); // hNew
        ctx_dma2_top[12..16].copy_from_slice(&0x0002u32.to_le_bytes()); // hClass
        ctx_dma2_top[24..28].copy_from_slice(&0x70e1u32.to_le_bytes()); // hMemory
        ctx_dma2_top[40..48].copy_from_slice(&0x1_0000_0000u64.to_le_bytes()); // limit
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_ALLOC_CONTEXT_DMA2,
                &mut ctx_dma2_top,
                &mut []
            ),
            0
        );
        let promoted = node.classes.memory.find(cl, 0x70e2).expect("promoted 0x70");
        assert!(
            matches!(promoted.backing, Backing::Virtual { space: 0x90e1, .. }),
            "promoted 0x70 handle must retain explicit source VAS 0x90e1, got {:?}",
            promoted.backing
        );
        eng.sysmem_maps.clear();
        let mut map_promoted = [0u8; 0x40];
        map_promoted[0..4].copy_from_slice(&cl.to_le_bytes());
        map_promoted[4..8].copy_from_slice(&dev1.to_le_bytes());
        map_promoted[8..12].copy_from_slice(&0x70e2u32.to_le_bytes());
        map_promoted[12..16].copy_from_slice(&0x3ed1u32.to_le_bytes());
        map_promoted[0x18..0x20].copy_from_slice(&0x1000u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x57,
                &mut map_promoted,
                &mut []
            ),
            0
        );
        assert!(
            eng.sysmem_maps
                .iter()
                .any(|m| m.0 == gpu_id && m.1 == split_pdb.address),
            "DMA_MAP through promoted 0x70 handle must target source SplitVAS PDB {:#x}, got {:?}",
            split_pdb.address,
            eng.sysmem_maps
        );
    }

    #[test]
    fn dynamic_bar1_lifecycle_update_channel_and_fb_info_stats() {
        use crate::mmu::bar1_dynamic::{
            Bar1Chunk, Bar1PteOp, DynamicBar1Allocator, BAR1_MAILBOX_RESERVED,
        };
        use crate::rmapi::server::KERNEL_MODESET_OWNER;
        use crate::rmapi::slab::{DefaultAlloc, DynVec};
        use nv_rs_abi::NvStatus;

        const BAR1_PHYS: u64 = 0x3800_0000_0000;
        const BAR1_SIZE: u64 = 0x1000_0000; // 256 MiB (Quadro GV100)
        const VRAM_SIZE: u64 = 0x8_0000_0000; // 32 GiB HBM2

        struct DynBar1Os {
            alloc: DynamicBar1Allocator<DefaultAlloc>,
            unmap_events: Vec<(&'static str, u64)>,
            active_cookies: Vec<u64>,
            next_kva: u64,
        }
        impl DynBar1Os {
            fn new() -> Self {
                let mut alloc = DynamicBar1Allocator::new();
                alloc.init(BAR1_SIZE, true).expect("init 256 MiB BAR1");
                Self {
                    alloc,
                    unmap_events: Vec::new(),
                    active_cookies: Vec::new(),
                    next_kva: 0xffff_c900_0001_0000,
                }
            }
            fn reserve_one(
                &mut self,
                offset: u64,
                length: u64,
                ro: bool,
            ) -> Result<(u64, u64), NvStatus> {
                let mut chunks: DynVec<Bar1Chunk, DefaultAlloc> = DynVec::new();
                let mut ops: DynVec<Bar1PteOp, DefaultAlloc> = DynVec::new();
                let cookie =
                    self.alloc
                        .reserve(&[(offset, length)], ro, true, &mut chunks, &mut ops)?;
                let bar1_off = chunks.as_slice()[0].bar1_offset;
                self.active_cookies.push(cookie);
                Ok((bar1_off, cookie))
            }
        }
        impl OsMemory for DynBar1Os {
            fn alloc_pages(
                &mut self,
                _: u32,
                _: u64,
                _: u64,
                _: bool,
                _: u32,
                _: i32,
            ) -> Result<u64, NvStatus> {
                Ok(0x1001)
            }
            fn free_pages(&mut self, _: u32, _: u64, _: u64, _: bool, _: u32) {}
            fn kernel_map(&mut self, _: u32, _: u64, _: u64) -> Result<(), NvStatus> {
                Ok(())
            }
            fn kernel_unmap(&mut self, _: u32, _: u64) {}
            fn user_map(
                &mut self,
                _: u64,
                _: u64,
                _: u32,
                _: u64,
                _: u32,
            ) -> Result<u64, NvStatus> {
                Ok(0x2000_0000)
            }
            fn user_unmap(&mut self, _: u64, _: u64) {}
            fn match_offset(&mut self, _: u64, _: u64) -> Option<u64> {
                Some(0)
            }
            fn add_context(&mut self, _: &memory::MappingContext) -> NvStatus {
                status::OK
            }
            fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<u64, NvStatus> {
                Err(status::NOT_SUPPORTED)
            }
            fn unlock_user_pages(&mut self, _: u64, _: u64, _: bool) {}
            fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
                status::NOT_SUPPORTED
            }
            fn register_user_pages(
                &mut self,
                _: u32,
                _: u64,
                _: u64,
                _: bool,
            ) -> Result<u64, NvStatus> {
                Err(status::NOT_SUPPORTED)
            }
            fn unregister_user_pages(&mut self, _: u32, _: u64, _: u64) {}
            fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
                status::OK
            }
            fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
                unreachable!("dynamic BAR1 must route through *_with_cookie")
            }
            fn map_video_with_cookie(
                &mut self,
                _: u32,
                offset: u64,
                length: u64,
                read_only: bool,
                _: i32,
            ) -> Result<(u64, u64, u64), NvStatus> {
                let (bar1_off, cookie) = self.reserve_one(offset, length, read_only)?;
                Ok((BAR1_PHYS + bar1_off, cookie, 0))
            }
            fn kernel_map_video_with_cookie(
                &mut self,
                _: u32,
                offset: u64,
                length: u64,
                read_only: bool,
            ) -> Result<(u64, u64), NvStatus> {
                let (_, cookie) = self.reserve_one(offset, length, read_only)?;
                let kva = self.next_kva;
                self.next_kva += 0x10_0000;
                Ok((kva, cookie))
            }
            fn kernel_video_phys_with_cookie(
                &mut self,
                _: u32,
                offset: u64,
                length: u64,
                read_only: bool,
            ) -> Result<(u64, u64), NvStatus> {
                let (bar1_off, cookie) = self.reserve_one(offset, length, read_only)?;
                Ok((BAR1_PHYS + bar1_off, cookie))
            }
            fn kernel_unmap_io(&mut self, address: u64) {
                self.unmap_events.push(("kernel_unmap_io", address));
            }
            fn unmap_video(&mut self, _: u32, _: u64) {}
            fn unmap_video_cookie(&mut self, _: u32, _: u64, bar1_cookie: u64) {
                self.unmap_events.push(("unmap_video_cookie", bar1_cookie));
                if bar1_cookie != 0 {
                    let mut ops: DynVec<Bar1PteOp, DefaultAlloc> = DynVec::new();
                    if matches!(self.alloc.begin_unmap(bar1_cookie, &mut ops), Ok(true)) {
                        self.alloc.finish_unmap_va(ops.as_slice());
                    }
                    self.active_cookies.retain(|&c| c != bar1_cookie);
                }
            }
            fn bar1_aperture_stats(&self, _: u32) -> Option<(u64, u64)> {
                Some((
                    self.alloc.avail_bytes(),
                    self.alloc.max_contiguous_avail_bytes(),
                ))
            }
            fn map_register(
                &mut self,
                _: u32,
                _: u64,
                _: u64,
                _: bool,
                _: i32,
            ) -> Result<u64, NvStatus> {
                Ok(0x1000)
            }
            fn unmap_register(&mut self, _: u32, _: u64) {}
            fn flush_gpu_cache(&mut self, _: u32) {}
        }

        let gpu_id = 0x0000_0400;
        let mut node = Box::new(Node::new());
        let mut g = v100(0);
        g.card.gpu_id = gpu_id;
        let mut facts = GpuFacts::new(0x1400_00a1, 0x1dba_10de, 0x10de_121a, 0xa1);
        facts.vram_total_bytes = VRAM_SIZE;
        facts.bars = Some(PciBars {
            bar0: 0xd000_0000,
            bar0_size: 0x0100_0000,
            bar1: BAR1_PHYS,
            bar1_size: BAR1_SIZE,
            bar2: 0x3801_0000_0000,
            bar2_size: 0x0200_0000,
        });
        facts.video = Some(VideoRegion {
            base: 0,
            last: VRAM_SIZE - 0x4000_0000 - 1,
        });
        g.facts = Some(facts);
        node.gpus.add(g).unwrap();
        node.gpu_open(0).unwrap();

        let mut os = DynBar1Os::new();
        let mut eng = TestEngine::active();
        eng.allow_channel_alloc = true;
        let user = caller(10, false, 1);
        let kernel = Caller {
            owner: KERNEL_MODESET_OWNER,
            pid: 0,
            admin: true,
            gpu_access: 1,
            pinned: false,
        };

        // Allocate user client, device, subdevice.
        let mut cl_p = [0u8; 4];
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, user, 0, 0, 0, 0x41, &mut cl_p),
            0
        );
        let cl = u32::from_le_bytes(cl_p);
        let mut dev_p = device_block(cl);
        dev_p[48] = 0; // default VA space for channel USERD lifecycle test below
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, user, cl, cl, 0x10, 0x80, &mut dev_p),
            0
        );
        let mut sub_p = [0u8; 4];
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, user, cl, 0x10, 0x20, 0x2080, &mut sub_p),
            0
        );

        // Allocate three 64 MiB VRAM objects.
        let alloc_vram =
            |node: &mut Node, os: &mut DynBar1Os, eng: &mut TestEngine, handle: u32, bytes: u64| {
                let mut p = [0u8; memory::PARAMS];
                p[0..4].copy_from_slice(&cl.to_le_bytes());
                p[24..28].copy_from_slice(&((2u32 << 27) | (2u32 << 23)).to_le_bytes());
                p[64..72].copy_from_slice(&bytes.to_le_bytes());
                assert_eq!(
                    alloc_with(node, os, eng, user, cl, 0x10, handle, 0x40, &mut p),
                    0
                );
            };
        alloc_vram(&mut node, &mut os, &mut eng, 0x101, 0x400_0000); // 64 MiB
        alloc_vram(&mut node, &mut os, &mut eng, 0x102, 0x400_0000); // 64 MiB
        alloc_vram(&mut node, &mut os, &mut eng, 0x103, 0x400_0000); // 64 MiB

        let map_user = |node: &mut Node,
                        os: &mut DynBar1Os,
                        eng: &mut TestEngine,
                        handle: u32,
                        bytes: u64|
         -> Result<u64, u32> {
            let mut top = [0u8; 56];
            top[0..4].copy_from_slice(&cl.to_le_bytes());
            top[4..8].copy_from_slice(&0x10u32.to_le_bytes());
            top[8..12].copy_from_slice(&handle.to_le_bytes());
            top[24..32].copy_from_slice(&bytes.to_le_bytes());
            let st = run_escape(node, os, eng, user, 0x4e, &mut top, &mut []);
            if st == 0 {
                Ok(u64::from_le_bytes(top[32..40].try_into().unwrap()))
            } else {
                Err(st)
            }
        };

        let a1 = map_user(&mut node, &mut os, &mut eng, 0x101, 0x400_0000).expect("map 1");
        let a2 = map_user(&mut node, &mut os, &mut eng, 0x102, 0x400_0000).expect("map 2");
        let a3 = map_user(&mut node, &mut os, &mut eng, 0x103, 0x400_0000).expect("map 3");
        assert!((BAR1_PHYS + BAR1_MAILBOX_RESERVED..BAR1_PHYS + BAR1_SIZE).contains(&a1));
        assert_ne!(a1, a2);
        assert_ne!(a2, a3);

        // 1. Rewrite a1 via 0x5e (UPDATE_DEVICE_MAPPING_INFO) to a userspace VA, then unmap via 0x4f.
        //    This creates a 64 MiB hole between [0x8_0000..0x408_0000) and [0xc08_0000..end),
        //    so BAR1_AVAIL_SIZE (0x1d) MUST exceed BAR1_MAX_CONTIGUOUS_AVAIL_SIZE (0x1f)!
        let user_va = 0x7f12_3456_0000u64;
        let mut upd = [0u8; 40];
        upd[0..4].copy_from_slice(&cl.to_le_bytes());
        upd[4..8].copy_from_slice(&0x10u32.to_le_bytes());
        upd[8..12].copy_from_slice(&0x101u32.to_le_bytes());
        upd[16..24].copy_from_slice(&a1.to_le_bytes());
        upd[24..32].copy_from_slice(&user_va.to_le_bytes());
        assert_eq!(
            run_escape(&mut node, &mut os, &mut eng, user, 0x5e, &mut upd, &mut []),
            0
        );

        let mut unm = [0u8; 32];
        unm[0..4].copy_from_slice(&cl.to_le_bytes());
        unm[4..8].copy_from_slice(&0x10u32.to_le_bytes());
        unm[8..12].copy_from_slice(&0x101u32.to_le_bytes());
        unm[16..24].copy_from_slice(&user_va.to_le_bytes());
        assert_eq!(
            run_escape(&mut node, &mut os, &mut eng, user, 0x4f, &mut unm, &mut []),
            0
        );
        assert_eq!(
            os.active_cookies.len(),
            2,
            "0x5e rewrite must not lose bar1_cookie"
        );

        // 2. Query 0x2080_1303 (FB_GET_INFO_V2) and 0x2080_1301 (FB_GET_INFO v1) for 0x1d and 0x1f.
        let (expected_avail_kib, expected_max_kib) = (
            (os.alloc.avail_bytes() >> 10) as u32,
            (os.alloc.max_contiguous_avail_bytes() >> 10) as u32,
        );
        assert!(
            expected_avail_kib > expected_max_kib,
            "fragmented BAR1 must have avail ({expected_avail_kib}) > max_contig ({expected_max_kib})"
        );

        let mut v2 = [0u8; 4 + 128 * 8];
        v2[0..4].copy_from_slice(&2u32.to_le_bytes());
        v2[4..8].copy_from_slice(&0x1du32.to_le_bytes());
        v2[12..16].copy_from_slice(&0x1fu32.to_le_bytes());
        let mut ctrl = [0u8; 32];
        ctrl[0..4].copy_from_slice(&cl.to_le_bytes());
        ctrl[4..8].copy_from_slice(&0x20u32.to_le_bytes());
        ctrl[8..12].copy_from_slice(&0x2080_1303u32.to_le_bytes());
        ctrl[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
        ctrl[24..28].copy_from_slice(&(v2.len() as u32).to_le_bytes());
        assert_eq!(
            run_escape(&mut node, &mut os, &mut eng, user, 0x2a, &mut ctrl, &mut v2),
            0
        );
        assert_eq!(
            u32::from_le_bytes(v2[8..12].try_into().unwrap()),
            expected_avail_kib
        );
        assert_eq!(
            u32::from_le_bytes(v2[16..20].try_into().unwrap()),
            expected_max_kib
        );

        let mut v1_p = [0u8; 16];
        v1_p[0..4].copy_from_slice(&2u32.to_le_bytes());
        v1_p[8..16].copy_from_slice(&0x7ffe_3000u64.to_le_bytes());
        let mut v1_nested = [0u8; 16];
        v1_nested[0..4].copy_from_slice(&0x1du32.to_le_bytes());
        v1_nested[8..12].copy_from_slice(&0x1fu32.to_le_bytes());
        ctrl[8..12].copy_from_slice(&0x2080_1301u32.to_le_bytes());
        ctrl[24..28].copy_from_slice(&(v1_p.len() as u32).to_le_bytes());
        let mut writes = UserWrites::default();
        let call = Call {
            caller: user,
            escape: 0x2a,
            control_node: true,
        };
        assert_eq!(
            node.execute_full(
                &mut os,
                &mut eng,
                &call,
                &mut ctrl,
                &mut v1_p,
                &mut v1_nested,
                &mut writes
            ),
            0
        );
        assert_eq!(word(&ctrl, 28), 0);
        assert_eq!(
            u32::from_le_bytes(v1_nested[4..8].try_into().unwrap()),
            expected_avail_kib
        );
        assert_eq!(
            u32::from_le_bytes(v1_nested[12..16].try_into().unwrap()),
            expected_max_kib
        );

        // 3. Exhaust dynamic BAR1 (> remaining free bytes) and confirm NV_ERR_NO_MEMORY (0x51).
        alloc_vram(&mut node, &mut os, &mut eng, 0x104, 0xc00_0000); // 192 MiB
        assert_eq!(
            map_user(&mut node, &mut os, &mut eng, 0x104, 0xc00_0000),
            Err(status::NO_MEMORY.0)
        );

        // 4. Kernel ioremap_wc mapping + free: verify kernel_unmap_io runs BEFORE unmap_video_cookie.
        let mut kcl_p = [0u8; 4];
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, kernel, 0, 0, 0, 0x41, &mut kcl_p),
            0
        );
        let kcl = u32::from_le_bytes(kcl_p);
        let mut kdev_p = device_block(kcl);
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                kernel,
                kcl,
                kcl,
                0x10,
                0x80,
                &mut kdev_p
            ),
            0
        );
        let mut kvram_p = [0u8; memory::PARAMS];
        kvram_p[0..4].copy_from_slice(&kcl.to_le_bytes());
        kvram_p[24..28].copy_from_slice(&((2u32 << 27) | (2u32 << 23)).to_le_bytes());
        kvram_p[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                kernel,
                kcl,
                0x10,
                0x201,
                0x40,
                &mut kvram_p
            ),
            0
        );
        let mut kmap = [0u8; 56];
        kmap[0..4].copy_from_slice(&kcl.to_le_bytes());
        kmap[4..8].copy_from_slice(&0x10u32.to_le_bytes());
        kmap[8..12].copy_from_slice(&0x201u32.to_le_bytes());
        kmap[24..32].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                kernel,
                0x4e,
                &mut kmap,
                &mut []
            ),
            0
        );
        let kva = u64::from_le_bytes(kmap[32..40].try_into().unwrap());
        os.unmap_events.clear();
        let mut kfree = [0u8; 16];
        kfree[0..4].copy_from_slice(&kcl.to_le_bytes());
        kfree[4..8].copy_from_slice(&0x10u32.to_le_bytes());
        kfree[8..12].copy_from_slice(&0x201u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                kernel,
                0x29,
                &mut kfree,
                &mut []
            ),
            0
        );
        assert_eq!(os.unmap_events.len(), 2);
        assert_eq!(os.unmap_events[0], ("kernel_unmap_io", kva));
        assert_eq!(os.unmap_events[1].0, "unmap_video_cookie");
        assert_ne!(os.unmap_events[1].1, 0);

        // 4b. Channel USERD mapping + channel free (while user client stays open):
        //     verify freeing the channel releases its BAR1 USERD cookie without disturbing
        //     unrelated live mappings (`0x102`, `0x103`).
        alloc_vram(&mut node, &mut os, &mut eng, 0x105, 0x1_0000); // 64 KiB USERD backing
        let mut ch_p = [0u8; crate::rmapi::channel::CHANNEL_PARAMS];
        ch_p[4..8].copy_from_slice(&0x105u32.to_le_bytes()); // hObjectBuffer
        ch_p[8..16].copy_from_slice(&0x2_0040_0000u64.to_le_bytes()); // gpFifoOffset
        ch_p[16..20].copy_from_slice(&0x400u32.to_le_bytes()); // gpFifoEntries
        ch_p[0x20..0x24].copy_from_slice(&0x105u32.to_le_bytes()); // hUserdMemory[0]
        assert_eq!(
            alloc_with(&mut node, &mut os, &mut eng, user, cl, 0x10, 0x301, 0xc36f, &mut ch_p),
            0
        );
        let cookies_before_ch = os.active_cookies.len();
        let ch_userd_va =
            map_user(&mut node, &mut os, &mut eng, 0x301, 0x1000).expect("map channel USERD");
        assert_ne!(ch_userd_va, 0);
        assert_eq!(os.active_cookies.len(), cookies_before_ch + 1);
        let ch_cookie = *os.active_cookies.last().unwrap();
        let live_other_cookie = os.active_cookies[0];
        os.unmap_events.clear();
        let mut ch_free = [0u8; 16];
        ch_free[0..4].copy_from_slice(&cl.to_le_bytes());
        ch_free[4..8].copy_from_slice(&0x10u32.to_le_bytes());
        ch_free[8..12].copy_from_slice(&0x301u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                user,
                0x29,
                &mut ch_free,
                &mut []
            ),
            0
        );
        assert!(
            os.unmap_events
                .iter()
                .any(|&(ev, c)| ev == "unmap_video_cookie" && c == ch_cookie),
            "channel free must release the channel's dynamic BAR1 USERD cookie"
        );
        assert!(!os.active_cookies.contains(&ch_cookie));
        assert!(
            os.active_cookies.contains(&live_other_cookie),
            "freeing the channel must not release unrelated live mappings"
        );

        // 5. Close both clients without explicit unmaps and confirm every cookie is released.
        node.close_full(&mut os, &mut eng, user.owner);
        node.close_full(&mut os, &mut eng, kernel.owner);
        assert!(os.active_cookies.is_empty());
        assert_eq!(
            os.alloc.avail_bytes(),
            os.alloc.max_contiguous_avail_bytes()
        );
        assert_eq!(
            os.alloc.avail_bytes(),
            BAR1_SIZE - BAR1_MAILBOX_RESERVED - 0x1_0000
        );

        // 6. Park (`deactivate_runtime`) releases kernel `ioremap_wc` dynamic BAR1 mappings
        //    before hardware BAR1 reclaim, leaves `phys_only` / static / other-GPU mappings
        //    untouched by `iounmap`, prevents slot shadowing when VA/offsets are reused after
        //    re-activation, and never double-unmaps on later unmap/close.
        let mut kcl2_p = [0u8; 4];
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                kernel,
                0,
                0,
                0,
                0x41,
                &mut kcl2_p
            ),
            0
        );
        let kcl2 = u32::from_le_bytes(kcl2_p);
        let mut kdev2_p = device_block(kcl2);
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                kernel,
                kcl2,
                kcl2,
                0x10,
                0x80,
                &mut kdev2_p
            ),
            0
        );
        let mut kvram2_p = [0u8; memory::PARAMS];
        kvram2_p[0..4].copy_from_slice(&kcl2.to_le_bytes());
        kvram2_p[24..28].copy_from_slice(&((2u32 << 27) | (2u32 << 23)).to_le_bytes());
        kvram2_p[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                kernel,
                kcl2,
                0x10,
                0x202,
                0x40,
                &mut kvram2_p
            ),
            0
        );
        let mut kmap_io = [0u8; 56];
        kmap_io[0..4].copy_from_slice(&kcl2.to_le_bytes());
        kmap_io[4..8].copy_from_slice(&0x10u32.to_le_bytes());
        kmap_io[8..12].copy_from_slice(&0x202u32.to_le_bytes());
        kmap_io[24..32].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                kernel,
                0x4e,
                &mut kmap_io,
                &mut []
            ),
            0
        );
        let kva_park = u64::from_le_bytes(kmap_io[32..40].try_into().unwrap());
        let cookie_io = *os.active_cookies.last().unwrap();

        let mut kmap_phys = [0u8; 56];
        kmap_phys[0..4].copy_from_slice(&kcl2.to_le_bytes());
        kmap_phys[4..8].copy_from_slice(&0x10u32.to_le_bytes());
        kmap_phys[8..12].copy_from_slice(&0x202u32.to_le_bytes());
        kmap_phys[24..32].copy_from_slice(&0x1_0000u64.to_le_bytes());
        kmap_phys[44..48].copy_from_slice(&0x4000u32.to_le_bytes()); // NVOS33_FLAGS_MEM_SPACE_USER
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                kernel,
                0x4e,
                &mut kmap_phys,
                &mut []
            ),
            0
        );
        let cookie_phys = *os.active_cookies.last().unwrap();

        // Also seed a static-identity (`bar1_cookie == 0`) mapping on `gpu_id` and a dynamic
        // BAR1 kernel mapping on an unrelated GPU (`gpu_other`) to verify strict filtering.
        let gpu_other = gpu_id + 0x100;
        let static_kva = 0xffff_b000_0000_1000u64;
        let other_gpu_kva = 0xffff_b000_0000_2000u64;
        node.classes
            .memory
            .add_mapping(memory::Mapping {
                client: kcl2,
                memory: 0x203,
                gpu: gpu_id,
                address: static_kva,
                video: true,
                kernel: true,
                phys_only: false,
                kernel_io: true,
                userd_cookie: 0,
                bar1_cookie: 0,
            })
            .unwrap();
        node.classes
            .memory
            .add_mapping(memory::Mapping {
                client: kcl2,
                memory: 0x204,
                gpu: gpu_other,
                address: other_gpu_kva,
                video: true,
                kernel: true,
                phys_only: false,
                kernel_io: true,
                userd_cookie: 0,
                bar1_cookie: 99,
            })
            .unwrap();

        os.unmap_events.clear();
        node.classes
            .memory
            .release_bar1_mappings_for_gpu(&mut os, gpu_id);
        assert_eq!(os.unmap_events.len(), 3);
        let io_pos = os
            .unmap_events
            .iter()
            .position(|&ev| ev == ("kernel_unmap_io", kva_park))
            .expect("kernel_unmap_io must run for kmap_io");
        assert_eq!(
            os.unmap_events.get(io_pos + 1).copied(),
            Some(("unmap_video_cookie", cookie_io)),
            "kernel_unmap_io must precede unmap_video_cookie for kmap_io"
        );
        assert!(os
            .unmap_events
            .contains(&("unmap_video_cookie", cookie_phys)));
        assert!(os.active_cookies.is_empty());
        assert_eq!(os.alloc.active_span_count(), 0);

        // Simulate BAR1 teardown + re-activation starting empty and reusing the same kernel VA.
        os.alloc.init(BAR1_SIZE, false).unwrap();
        os.active_cookies.clear();
        os.next_kva = kva_park;
        let mut kmap_re = [0u8; 56];
        kmap_re[0..4].copy_from_slice(&kcl2.to_le_bytes());
        kmap_re[4..8].copy_from_slice(&0x10u32.to_le_bytes());
        kmap_re[8..12].copy_from_slice(&0x202u32.to_le_bytes());
        kmap_re[24..32].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                kernel,
                0x4e,
                &mut kmap_re,
                &mut []
            ),
            0
        );
        let kva_re = u64::from_le_bytes(kmap_re[32..40].try_into().unwrap());
        assert_eq!(kva_re, kva_park);
        let cookie_re = *os.active_cookies.last().unwrap();

        // Explicit unmap of the reused VA must target the live post-reactivation mapping, not a
        // stale parked slot, and a second unmap must return OBJECT_NOT_FOUND with no double-unmap.
        os.unmap_events.clear();
        let mut kunmap = [0u8; 32];
        kunmap[0..4].copy_from_slice(&kcl2.to_le_bytes());
        kunmap[4..8].copy_from_slice(&0x10u32.to_le_bytes());
        kunmap[8..12].copy_from_slice(&0x202u32.to_le_bytes());
        kunmap[16..24].copy_from_slice(&kva_re.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                kernel,
                0x4f,
                &mut kunmap,
                &mut []
            ),
            0
        );
        assert_eq!(
            os.unmap_events,
            vec![
                ("kernel_unmap_io", kva_re),
                ("unmap_video_cookie", cookie_re)
            ]
        );
        os.unmap_events.clear();
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                kernel,
                0x4f,
                &mut kunmap,
                &mut []
            ),
            status::OBJECT_NOT_FOUND.0
        );
        assert!(os.unmap_events.is_empty());

        // Closing the client must not double-unmap the revoked mapping or touch `gpu_other`
        // (and `static_kva` / `other_gpu_kva` remain intact until their own teardown).
        node.close_full(&mut os, &mut eng, kernel.owner);
        assert!(os.unmap_events.is_empty());
        assert!(node
            .classes
            .memory
            .take_mapping(kcl2, 0x203, static_kva)
            .is_some());
        node.classes
            .memory
            .release_bar1_mappings_for_gpu(&mut os, gpu_other);
        assert_eq!(
            os.unmap_events,
            vec![
                ("kernel_unmap_io", other_gpu_kva),
                ("unmap_video_cookie", 99)
            ]
        );
    }

    #[test]
    fn gv100_dynamic_bar1_quarantined_pin_retains_vram_through_rm_free_alloc_and_stats() {
        const VRAM_REGION: u64 = 0x0100_0000; // 16 MiB
        let mut node = Box::new(Node::new());
        let mut g = v100(0);
        let gpu_id = g.card.gpu_id;
        {
            let f = g.facts.as_mut().unwrap();
            f.vram_total_bytes = VRAM_REGION;
            f.bars = Some(PciBars {
                bar0: 0xd000_0000,
                bar0_size: 0x0100_0000,
                bar1: 0x3800_0000_0000,
                bar1_size: 0x1000_0000,
                bar2: 0x3801_0000_0000,
                bar2_size: 0x0200_0000,
            });
            f.video = Some(VideoRegion {
                base: 0,
                last: VRAM_REGION - 1,
            });
        }
        node.gpus.add(g).unwrap();
        node.gpu_open(0).unwrap();

        let who = caller(1, true, 1);
        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);
        let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        let mut os = TestOs::default();
        let mut eng = TestEngine::default();

        let alloc_vram_handle = |node: &mut Node,
                                 os: &mut TestOs,
                                 eng: &mut TestEngine,
                                 handle: u32,
                                 size: u64|
         -> u64 {
            let mut p = [0u8; memory::PARAMS];
            p[0..4].copy_from_slice(&cl.to_le_bytes());
            p[24..28].copy_from_slice(&((2u32 << 27) | (2u32 << 23)).to_le_bytes());
            p[64..72].copy_from_slice(&size.to_le_bytes());
            assert_eq!(
                alloc_with(node, os, eng, who, cl, dev, handle, 0x40, &mut p),
                0
            );
            u64::from_le_bytes(p[80..88].try_into().unwrap())
        };

        // 1. Allocate 2 MiB VRAM at 0x0 and simulate a quarantined dynamic BAR1 translation
        //    covering `[0x0, 0x20_0000)` (e.g. failed-install rollback or failed final unmap).
        let off1 = alloc_vram_handle(&mut node, &mut os, &mut eng, 0x201, 0x20_0000);
        assert_eq!(off1, 0x0);
        eng.bar1_quarantined.push((gpu_id, off1, 0x20_0000));

        // 2. Free the last RM handle: async scrub MUST skip the quarantined BAR1 range.
        let mut free_req = [0u8; 16];
        free_req[0..4].copy_from_slice(&cl.to_le_bytes());
        free_req[4..8].copy_from_slice(&dev.to_le_bytes());
        free_req[8..12].copy_from_slice(&0x201u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x29,
                &mut free_req,
                &mut []
            ),
            0
        );
        assert!(
            eng.async_scrubs.is_empty(),
            "release_backing_if_unreferenced must not async-scrub a quarantined BAR1 VRAM range"
        );

        // 3. While hardware cleanup is still unconfirmed, `NV2080_CTRL_CMD_FB_GET_INFO_V2`
        //    (`HEAP_FREE`) and `NVOS32_FUNCTION_INFO` must count the quarantined 2 MiB as used,
        //    and a new `NV_ESC_RM_ALLOC` (`0x40`) MUST NOT reuse `[0x0, 0x20_0000)`.
        let mut heap_info = [0u8; 0xb8];
        heap_info[0..4].copy_from_slice(&cl.to_le_bytes());
        heap_info[4..8].copy_from_slice(&dev.to_le_bytes());
        heap_info[8..12].copy_from_slice(&5u32.to_le_bytes()); // NVOS32_FUNCTION_INFO
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x4a,
                &mut heap_info,
                &mut []
            ),
            0
        );
        assert_eq!(
            u64::from_le_bytes(heap_info[0x20..0x28].try_into().unwrap()),
            VRAM_REGION - 0x20_0000
        );
        assert_eq!(
            u64::from_le_bytes(heap_info[0x30..0x38].try_into().unwrap()),
            0x20_0000
        );

        let mut fb_v2 = [0u8; 4 + 128 * 8];
        fb_v2[0..4].copy_from_slice(&1u32.to_le_bytes());
        fb_v2[4..8].copy_from_slice(&0x16u32.to_le_bytes()); // HEAP_FREE (KiB)
        let mut fb_req = [0u8; 32];
        fb_req[0..4].copy_from_slice(&cl.to_le_bytes());
        fb_req[4..8].copy_from_slice(&sub.to_le_bytes());
        fb_req[8..12].copy_from_slice(&CMD_FB_INFO_V2.to_le_bytes());
        fb_req[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
        fb_req[24..28].copy_from_slice(&(fb_v2.len() as u32).to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                escape::RM_CONTROL,
                &mut fb_req,
                &mut fb_v2,
            ),
            0
        );
        assert_eq!(
            u32::from_le_bytes(fb_v2[8..12].try_into().unwrap()),
            ((VRAM_REGION - 0x20_0000) / 1024) as u32
        );

        let off2 = alloc_vram_handle(&mut node, &mut os, &mut eng, 0x202, 0x20_0000);
        assert_eq!(
            off2, 0x20_0000,
            "RM VRAM allocator must not hand out a BAR1-quarantined range"
        );

        // 4. Hardware recovers: next RM allocation retries and drains the BAR1 quarantine,
        //    reclaiming `[0x0, 0x20_0000)` safely.
        eng.bar1_can_retire = true;
        let off3 = alloc_vram_handle(&mut node, &mut os, &mut eng, 0x203, 0x20_0000);
        assert_eq!(off3, 0x0);
        assert!(eng.bar1_quarantined.is_empty());

        // The step-2 free was recorded as a pinned span, not skipped. The step-4 grant
        // released it once the pin was gone, so its scrub ran then (scrub-on-free never
        // skips a scrub). Freeing `0x203` now that no BAR1 pin exists submits one more.
        assert_eq!(eng.async_scrubs, vec![(gpu_id, 0x0, 0x20_0000)]);
        free_req[8..12].copy_from_slice(&0x203u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who,
                0x29,
                &mut free_req,
                &mut []
            ),
            0
        );
        assert_eq!(
            eng.async_scrubs,
            vec![(gpu_id, 0x0, 0x20_0000), (gpu_id, 0x0, 0x20_0000)]
        );
    }

    #[test]
    fn invalidated_ce_state_blocks_pce_mask_caps_and_copy_classes() {
        let mut node = Box::new(Node::new());
        let g = v100(0);
        let gpu_id = g.card.gpu_id;
        node.gpus.add(g).unwrap();
        node.gpu_open(0).unwrap();
        {
            let f = node.gpus.facts_mut(gpu_id).unwrap();
            f.swept = true;
            f.display_fuse = Some(DisplayFuse { jtag: 0, fuse: 1 });
            f.ce = CeState::Invalidated;
            // `engine_stage` must return None on invalidated GV100 CE state.
            assert_eq!(f.engine_stage(), None);
            // `class_stage` must stub all 9 copy engines (removing 0xc3b5).
            let stage = f.class_stage().expect("class_stage present");
            let mut list = [0u8; 800];
            let count =
                class_db::class_list_for_arch(f.arch(), stage, 200, &mut list).expect("class list");
            let classes: Vec<u32> = (0..count as usize)
                .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
                .collect();
            assert!(
                !classes.contains(&0xc3b5),
                "0xc3b5 must be blocked when CE is Invalidated"
            );
        }
        let who = caller(1, true, 1);
        let cl = root(&mut node, &who);
        let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);
        let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        let mut os = TestOs::default();
        let mut eng = NoEngine;
        let run_ctrl = |node: &mut Node,
                        os: &mut TestOs,
                        eng: &mut NoEngine,
                        cmd: u32,
                        params: &mut [u8]|
         -> u32 {
            let mut req = [0u8; 32];
            req[0..4].copy_from_slice(&cl.to_le_bytes());
            req[4..8].copy_from_slice(&sub.to_le_bytes());
            req[8..12].copy_from_slice(&cmd.to_le_bytes());
            req[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
            req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
            run_escape(node, os, eng, who, escape::RM_CONTROL, &mut req, params)
        };

        let mut pce_mask = [0u8; 8];
        pce_mask[0..4].copy_from_slice(&9u32.to_le_bytes()); // LCE0
        assert_eq!(
            run_ctrl(
                &mut node,
                &mut os,
                &mut eng,
                crate::rmapi::ctrl_ext3::CMD_CE_2A02,
                &mut pce_mask,
            ),
            status::INVALID_STATE.0
        );
        let mut all_caps = [0u8; 136];
        assert_eq!(
            run_ctrl(&mut node, &mut os, &mut eng, CMD_CE_ALL_CAPS, &mut all_caps),
            status::INVALID_STATE.0
        );
    }

    #[test]
    fn smc_session_validates_nvidia_caps_minors_and_releases_on_free() {
        let mut node = Box::new(Node::new());
        node.gpus.add(ga106(0, 0x1010)).unwrap();
        node.gpu_open(0).unwrap();
        let user = caller(91, false, 1);
        let admin = caller(92, true, 1);
        let mut os = TestOs {
            caps_enabled: true,
            cap_fds: vec![
                (11, memory::CAP_MINOR_MIG_CONFIG),
                (12, memory::CAP_MINOR_MIG_MONITOR),
            ],
            ..TestOs::default()
        };
        let mut eng = TestEngine::active();

        let cl_user = root(&mut node, &user);
        let dev_p = device_block(cl_user);
        let (st, dev) = alloc(&mut node, &user, cl_user, CLASS_DEVICE, &dev_p);
        assert_eq!(st, 0);

        // Non-root parent is rejected by resource_list.h parent constraint.
        let mut mon_p = 12u64.to_le_bytes();
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                user,
                cl_user,
                dev,
                0xc640_0001,
                CLASS_AMPERE_SMC_MONITOR_SESSION,
                &mut mon_p,
            ),
            status::INVALID_OBJECT_PARENT.0
        );

        // Null parameter pointer is rejected (RS_REQUIRED 8-byte params).
        let mut null_top = [0u8; 0x30];
        null_top[0..4].copy_from_slice(&cl_user.to_le_bytes());
        null_top[4..8].copy_from_slice(&cl_user.to_le_bytes());
        null_top[8..12].copy_from_slice(&0xc640_0002u32.to_le_bytes());
        null_top[12..16].copy_from_slice(&CLASS_AMPERE_SMC_MONITOR_SESSION.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                user,
                escape::RM_ALLOC,
                &mut null_top,
                &mut [],
            ),
            status::INVALID_ARGUMENT.0
        );

        // Valid minor 2 fd grants 0xc640 even to an unprivileged caller.
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                user,
                cl_user,
                cl_user,
                0xc640_0010,
                CLASS_AMPERE_SMC_MONITOR_SESSION,
                &mut mon_p,
            ),
            0
        );
        assert!(node.classes.client_has_smc_monitor(cl_user));
        assert!(!node.classes.client_has_smc_config(cl_user));
        assert_eq!(os.acquired_caps.len(), 1);
        assert_eq!(os.acquired_caps[0].0, memory::CAP_MINOR_MIG_MONITOR);
        assert_eq!(os.acquired_caps[0].1, 12);
        let tok_mon = os.acquired_caps[0].2;

        // Second 0xc640 on the same client fails with STATE_IN_USE (multi_instance: false).
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                user,
                cl_user,
                cl_user,
                0xc640_0011,
                CLASS_AMPERE_SMC_MONITOR_SESSION,
                &mut mon_p,
            ),
            status::STATE_IN_USE.0
        );
        assert_eq!(os.acquired_caps.len(), 1);

        // Both 0xc639 and 0xc640 can coexist on the same client when valid fds are presented.
        let mut cfg_p = 11u64.to_le_bytes();
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                user,
                cl_user,
                cl_user,
                0xc639_0010,
                CLASS_AMPERE_SMC_CONFIG_SESSION,
                &mut cfg_p,
            ),
            0
        );
        assert!(node.classes.client_has_smc_config(cl_user));
        assert!(node.classes.client_has_smc_monitor(cl_user));
        assert_eq!(os.acquired_caps.len(), 2);
        assert_eq!(os.acquired_caps[1].0, memory::CAP_MINOR_MIG_CONFIG);
        assert_eq!(os.acquired_caps[1].1, 11);
        let tok_cfg = os.acquired_caps[1].2;

        // Wrong minor / negative / unknown fd fails with INSUFFICIENT_PERMISSIONS even for admin
        // when nvidia-caps is active (matches osRmCapAcquire + mig_config_session.c:79-83).
        let cl_admin = root(&mut node, &admin);
        for (class, bad_fd) in [
            (CLASS_AMPERE_SMC_CONFIG_SESSION, 12u64), // monitor minor for config class
            (CLASS_AMPERE_SMC_MONITOR_SESSION, 11u64), // config minor for monitor class
            (CLASS_AMPERE_SMC_CONFIG_SESSION, u64::MAX), // -1 sign-extended
            (CLASS_AMPERE_SMC_MONITOR_SESSION, 99u64), // unmapped fd
        ] {
            let mut bad_p = bad_fd.to_le_bytes();
            assert_eq!(
                alloc_with(
                    &mut node,
                    &mut os,
                    &mut eng,
                    admin,
                    cl_admin,
                    cl_admin,
                    0xc6ff_0001,
                    class,
                    &mut bad_p,
                ),
                status::INSUFFICIENT_PERMISSIONS.0,
                "class {class:#x} with bad fd {bad_fd:#x} must fail with INSUFFICIENT_PERMISSIONS"
            );
        }
        assert_eq!(os.acquired_caps.len(), 2);

        // RM_DUP_OBJECT on SMC sessions is rejected with INVALID_ARGUMENT (resCanCopy == false).
        let mut dup_top = [0u8; 0x1c];
        dup_top[0..4].copy_from_slice(&cl_user.to_le_bytes());
        dup_top[4..8].copy_from_slice(&cl_user.to_le_bytes());
        dup_top[8..12].copy_from_slice(&0xc640_0099u32.to_le_bytes());
        dup_top[12..16].copy_from_slice(&cl_user.to_le_bytes());
        dup_top[16..20].copy_from_slice(&0xc640_0010u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                user,
                escape::RM_DUP_OBJECT,
                &mut dup_top,
                &mut [],
            ),
            status::INVALID_ARGUMENT.0
        );

        // 0x0000_0d01 (GET_ADDR_SPACE_TYPE) returns INVALID_OBJECT (non-GpuResource).
        let mut addr_p = [0u8; 12];
        addr_p[0..4].copy_from_slice(&0xc640_0010u32.to_le_bytes());
        let mut ctrl_top = [0u8; 0x20];
        ctrl_top[0..4].copy_from_slice(&cl_user.to_le_bytes());
        ctrl_top[4..8].copy_from_slice(&cl_user.to_le_bytes());
        ctrl_top[8..12].copy_from_slice(&0x0000_0d01u32.to_le_bytes());
        ctrl_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        ctrl_top[24..28].copy_from_slice(&(addr_p.len() as u32).to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                user,
                escape::RM_CONTROL,
                &mut ctrl_top,
                &mut addr_p,
            ),
            status::INVALID_OBJECT.0
        );

        // Explicit RM_FREE releases the config session token once without affecting monitor.
        let mut free_top = [0u8; 0x10];
        free_top[0..4].copy_from_slice(&cl_user.to_le_bytes());
        free_top[4..8].copy_from_slice(&cl_user.to_le_bytes());
        free_top[8..12].copy_from_slice(&0xc639_0010u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                user,
                escape::RM_FREE,
                &mut free_top,
                &mut [],
            ),
            0
        );
        assert!(!node.classes.client_has_smc_config(cl_user));
        assert!(node.classes.client_has_smc_monitor(cl_user));
        assert_eq!(os.released_caps, vec![tok_cfg]);

        // Closing the owning file destroys remaining sessions and releases the monitor token once.
        node.close_full(&mut os, &mut eng, user.owner);
        assert!(!node.classes.client_has_smc_monitor(cl_user));
        assert_eq!(os.released_caps, vec![tok_cfg, tok_mon]);
    }

    #[test]
    fn smc_session_admin_fallback_when_caps_not_supported() {
        let mut node = Box::new(Node::new());
        let user = caller(93, false, 0);
        let admin = caller(94, true, 0);
        let kernel = Caller {
            owner: crate::rmapi::server::KERNEL_MODESET_OWNER,
            pid: 0,
            admin: false,
            gpu_access: 0,
            pinned: false,
        };
        // caps_enabled == false -> acquire_cap returns NOT_SUPPORTED (pSys->pOsRmCaps == NULL).
        let mut os = TestOs::default();
        let mut eng = TestEngine::active();

        let cl_user = root(&mut node, &user);
        let cl_admin = root(&mut node, &admin);
        let cl_kernel = root(&mut node, &kernel);

        for class in [
            CLASS_AMPERE_SMC_CONFIG_SESSION,
            CLASS_AMPERE_SMC_MONITOR_SESSION,
        ] {
            let mut p = u64::MAX.to_le_bytes();
            assert_eq!(
                alloc_with(
                    &mut node, &mut os, &mut eng, user, cl_user, cl_user, 0xc601, class, &mut p,
                ),
                status::INSUFFICIENT_PERMISSIONS.0
            );
        }

        let mut p_cfg = u64::MAX.to_le_bytes();
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                admin,
                cl_admin,
                cl_admin,
                0xc639_0001,
                CLASS_AMPERE_SMC_CONFIG_SESSION,
                &mut p_cfg,
            ),
            0
        );
        let mut p_mon = u64::MAX.to_le_bytes();
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                admin,
                cl_admin,
                cl_admin,
                0xc640_0001,
                CLASS_AMPERE_SMC_MONITOR_SESSION,
                &mut p_mon,
            ),
            0
        );
        assert!(node.classes.client_has_smc_config(cl_admin));
        assert!(node.classes.client_has_smc_monitor(cl_admin));

        let mut p_kern = u64::MAX.to_le_bytes();
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                kernel,
                cl_kernel,
                cl_kernel,
                0xc639_0002,
                CLASS_AMPERE_SMC_CONFIG_SESSION,
                &mut p_kern,
            ),
            0
        );
        assert!(node.classes.client_has_smc_config(cl_kernel));

        node.close_full(&mut os, &mut eng, admin.owner);
        node.close_full(&mut os, &mut eng, kernel.owner);
        assert!(os.released_caps.is_empty());
    }

    #[test]
    fn smc_session_rollback_releases_cap_on_entry_insert_failure() {
        let mut node = Box::new(Node::new());
        let user = caller(95, false, 0);
        let mut os = TestOs {
            caps_enabled: true,
            cap_fds: vec![(12, memory::CAP_MINOR_MIG_MONITOR)],
            ..TestOs::default()
        };
        let mut eng = TestEngine::active();
        let cl = root(&mut node, &user);

        node.classes.fail_entry_insert = true;
        let mut p = 12u64.to_le_bytes();
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                user,
                cl,
                cl,
                0xc640_0010,
                CLASS_AMPERE_SMC_MONITOR_SESSION,
                &mut p,
            ),
            status::INSUFFICIENT_RESOURCES.0
        );
        node.classes.fail_entry_insert = false;
        assert!(!node.classes.client_has_smc_monitor(cl));
        assert_eq!(os.acquired_caps.len(), 1);
        let first_tok = os.acquired_caps[0].2;
        assert_eq!(os.released_caps, vec![first_tok]);

        // Retry with the same handle and parent to verify no leaked Server record remained.
        let mut p_retry = 12u64.to_le_bytes();
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                user,
                cl,
                cl,
                0xc640_0010,
                CLASS_AMPERE_SMC_MONITOR_SESSION,
                &mut p_retry,
            ),
            0
        );
        assert!(node.classes.client_has_smc_monitor(cl));
        assert_eq!(os.acquired_caps.len(), 2);
        let retry_tok = os.acquired_caps[1].2;

        node.close_full(&mut os, &mut eng, user.owner);
        assert!(!node.classes.client_has_smc_monitor(cl));
        assert_eq!(os.released_caps, vec![first_tok, retry_tok]);
    }

    #[test]
    fn smc_session_dup_returns_invalid_argument_when_class_table_full() {
        let mut node = Box::new(Node::new());
        node.gpus.add(v100(0)).unwrap();
        node.gpu_open(0).unwrap();
        let user = Caller {
            pid: 1000,
            ..caller(98, false, 1)
        };
        let other = Caller {
            pid: 2000,
            ..caller(99, false, 1)
        };
        let mut os = TestOs {
            caps_enabled: true,
            cap_fds: vec![
                (11, memory::CAP_MINOR_MIG_CONFIG),
                (12, memory::CAP_MINOR_MIG_MONITOR),
            ],
            ..TestOs::default()
        };
        let mut eng = TestEngine::active();
        eng.rusd_backing = Some((0xb300, 0xfeed_face));
        let cl_user = root(&mut node, &user);
        let cl_other = root(&mut node, &other);

        // Allocate both SMC sessions, Device, Subdevice, and enough 0x00de handles to fill
        // Node's 64-entry class table completely.
        let mut cfg_p = 11u64.to_le_bytes();
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                user,
                cl_user,
                cl_user,
                0xc639_0010,
                CLASS_AMPERE_SMC_CONFIG_SESSION,
                &mut cfg_p,
            ),
            0
        );
        let mut mon_p = 12u64.to_le_bytes();
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                user,
                cl_user,
                cl_user,
                0xc640_0010,
                CLASS_AMPERE_SMC_MONITOR_SESSION,
                &mut mon_p,
            ),
            0
        );
        let dev = 0x80_0001u32;
        let sub = 0x2080_0001u32;
        let mut dev_p = device_block(cl_user);
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                user,
                cl_user,
                cl_user,
                dev,
                CLASS_DEVICE,
                &mut dev_p
            ),
            0
        );
        let mut sub_p = [0u8; 4];
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                user,
                cl_user,
                dev,
                sub,
                CLASS_SUBDEVICE,
                &mut sub_p
            ),
            0
        );
        let mut next_h = 0x00de_0001u32;
        while node.classes.has_entry_room() {
            let mut rusd_p = [0u8; 8];
            assert_eq!(
                alloc_with(
                    &mut node,
                    &mut os,
                    &mut eng,
                    user,
                    cl_user,
                    sub,
                    next_h,
                    memory::CLASS_USER_SHARED_DATA,
                    &mut rusd_p,
                ),
                0
            );
            next_h += 1;
        }
        assert!(!node.classes.has_entry_room());

        let dup_call = |node: &mut Node,
                        os: &mut TestOs,
                        eng: &mut TestEngine,
                        who: Caller,
                        dst_c: u32,
                        dst_p: u32,
                        dst_h: u32,
                        src_c: u32,
                        src_h: u32| {
            let mut dup_top = [0u8; 0x1c];
            dup_top[0..4].copy_from_slice(&dst_c.to_le_bytes());
            dup_top[4..8].copy_from_slice(&dst_p.to_le_bytes());
            dup_top[8..12].copy_from_slice(&dst_h.to_le_bytes());
            dup_top[12..16].copy_from_slice(&src_c.to_le_bytes());
            dup_top[16..20].copy_from_slice(&src_h.to_le_bytes());
            run_escape(
                node,
                os,
                eng,
                who,
                escape::RM_DUP_OBJECT,
                &mut dup_top,
                &mut [],
            )
        };

        // Even with zero class-table room, SMC sessions must return INVALID_ARGUMENT
        // (`resCanCopy == NV_FALSE`) rather than INSUFFICIENT_RESOURCES.
        assert_eq!(
            dup_call(
                &mut node,
                &mut os,
                &mut eng,
                user,
                cl_user,
                cl_user,
                0xc639_0099,
                cl_user,
                0xc639_0010
            ),
            status::INVALID_ARGUMENT.0
        );
        assert_eq!(
            dup_call(
                &mut node,
                &mut os,
                &mut eng,
                user,
                cl_user,
                cl_user,
                0xc640_0099,
                cl_user,
                0xc640_0010
            ),
            status::INVALID_ARGUMENT.0
        );
        // Stock `serverCopyResource` order (`rs_server.c:1701-1729`, `rs_client.c:551`):
        // 1. Wrong destination client owner -> INVALID_CLIENT.
        assert_eq!(
            dup_call(
                &mut node,
                &mut os,
                &mut eng,
                other,
                cl_user,
                cl_user,
                0xc640_0099,
                cl_user,
                0xc640_0010
            ),
            status::INVALID_CLIENT.0
        );
        // 2. Missing source handle precedes invalid destination parent -> OBJECT_NOT_FOUND.
        assert_eq!(
            dup_call(
                &mut node,
                &mut os,
                &mut eng,
                user,
                cl_user,
                0xdead_0001,
                0xc640_0099,
                cl_user,
                0xdead_0002
            ),
            status::OBJECT_NOT_FOUND.0
        );
        // 3. Invalid destination parent for a live source -> INVALID_OBJECT_PARENT.
        assert_eq!(
            dup_call(
                &mut node,
                &mut os,
                &mut eng,
                user,
                cl_user,
                0xdead_0001,
                0xc640_0099,
                cl_user,
                0xc640_0010
            ),
            status::INVALID_OBJECT_PARENT.0
        );
        // 4. `resCanCopy == NV_FALSE` (`0xc639`/`0xc640`) precedes source share-rights check ->
        //    INVALID_ARGUMENT even when `other` has no share rights on `user`'s session.
        assert_eq!(
            dup_call(
                &mut node,
                &mut os,
                &mut eng,
                other,
                cl_other,
                cl_other,
                0xc640_0099,
                cl_user,
                0xc640_0010
            ),
            status::INVALID_ARGUMENT.0
        );
        // 5. Copyable classes (`0x00de`) still enforce share rights before capacity precheck ->
        //    INSUFFICIENT_PERMISSIONS for an unshared cross-process source.
        assert_eq!(
            dup_call(
                &mut node,
                &mut os,
                &mut eng,
                other,
                cl_other,
                cl_other,
                0x00de_9998,
                cl_user,
                0x00de_0001
            ),
            status::INSUFFICIENT_PERMISSIONS.0
        );

        // GSP forwarding must decline `0xc639`/`0xc640` even when `dst_parent` is a GPU Device,
        // so both userspace (`gsp_forward_allowed`) and kernel (`escape_target_gpu_id`) paths
        // fall through to `dup_object` / `validate_dup` (`INVALID_ARGUMENT`).
        for smc_h in [0xc639_0010u32, 0xc640_0010u32] {
            let mut fwd_top = [0u8; 0x1c];
            fwd_top[0..4].copy_from_slice(&cl_user.to_le_bytes());
            fwd_top[4..8].copy_from_slice(&dev.to_le_bytes());
            fwd_top[8..12].copy_from_slice(&0xc6ff_0099u32.to_le_bytes());
            fwd_top[12..16].copy_from_slice(&cl_user.to_le_bytes());
            fwd_top[16..20].copy_from_slice(&smc_h.to_le_bytes());
            assert_eq!(
                node.escape_target_gpu_id(escape::RM_DUP_OBJECT, &fwd_top, &[]),
                None
            );
            assert!(!node.gsp_forward_allowed(&user, escape::RM_DUP_OBJECT, &fwd_top));
        }
        // Control: a copyable handle targeting the same Device remains eligible for forwarding.
        let mut copyable_fwd = [0u8; 0x1c];
        copyable_fwd[0..4].copy_from_slice(&cl_user.to_le_bytes());
        copyable_fwd[4..8].copy_from_slice(&dev.to_le_bytes());
        copyable_fwd[8..12].copy_from_slice(&0x00de_9997u32.to_le_bytes());
        copyable_fwd[12..16].copy_from_slice(&cl_user.to_le_bytes());
        copyable_fwd[16..20].copy_from_slice(&0x00de_0001u32.to_le_bytes());
        assert_eq!(
            node.escape_target_gpu_id(escape::RM_DUP_OBJECT, &copyable_fwd, &[]),
            Some(0xb300)
        );
        assert!(node.gsp_forward_allowed(&user, escape::RM_DUP_OBJECT, &copyable_fwd));

        // FD export (`0x0000_3d05` `EXPORT_OBJECT_TO_FD`) mirrors `RmExportObject -> DupObject`
        // (`rmobjexportimport.c:499-506`) and rejects `0xc639`/`0xc640` with INVALID_ARGUMENT,
        // both on a fresh FD and on an already-initialized FD (never masked by `STATE_IN_USE`).
        os.ctl_fds.push((42, 0x9000_0042));
        os.ctl_fds.push((43, 0x9000_0043));
        os.ctl_fds.push((44, 0x9000_0044));
        os.ctl_fds.push((45, 0x9000_0045));
        let export_one =
            |node: &mut Node, os: &mut TestOs, eng: &mut TestEngine, fd: i32, h_obj: u32| {
                let mut exp_top = [0u8; 0x20];
                exp_top[0..4].copy_from_slice(&cl_user.to_le_bytes());
                exp_top[4..8].copy_from_slice(&cl_user.to_le_bytes());
                exp_top[8..12].copy_from_slice(&0x0000_3d05u32.to_le_bytes());
                exp_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
                exp_top[24..28].copy_from_slice(&24u32.to_le_bytes());
                let mut exp_p = [0u8; 24];
                exp_p[0..4].copy_from_slice(&1u32.to_le_bytes()); // NV0000_CTRL_OS_UNIX_EXPORT_OBJECT_TYPE_RM
                exp_p[4..8].copy_from_slice(&dev.to_le_bytes());
                exp_p[8..12].copy_from_slice(&dev.to_le_bytes());
                exp_p[12..16].copy_from_slice(&h_obj.to_le_bytes());
                exp_p[16..20].copy_from_slice(&fd.to_le_bytes());
                run_escape(
                    node,
                    os,
                    eng,
                    user,
                    escape::RM_CONTROL,
                    &mut exp_top,
                    &mut exp_p,
                )
            };
        let export_info = |node: &mut Node, os: &mut TestOs, eng: &mut TestEngine, fd: i32| {
            let mut info_top = [0u8; 0x20];
            info_top[0..4].copy_from_slice(&cl_user.to_le_bytes());
            info_top[4..8].copy_from_slice(&cl_user.to_le_bytes());
            info_top[8..12].copy_from_slice(&0x0000_3d08u32.to_le_bytes());
            info_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
            info_top[24..28].copy_from_slice(&80u32.to_le_bytes());
            let mut info_p = [0u8; 80];
            info_p[0..4].copy_from_slice(&fd.to_le_bytes());
            run_escape(
                node,
                os,
                eng,
                user,
                escape::RM_CONTROL,
                &mut info_top,
                &mut info_p,
            )
        };
        let export_batch_dev = |node: &mut Node,
                                os: &mut TestOs,
                                eng: &mut TestEngine,
                                fd: i32,
                                h_dev: u32,
                                max_objs: u16,
                                index: u16,
                                handles: &[u32]| {
            let mut top = [0u8; 0x20];
            top[0..4].copy_from_slice(&cl_user.to_le_bytes());
            top[4..8].copy_from_slice(&cl_user.to_le_bytes());
            top[8..12].copy_from_slice(&0x0000_3d0bu32.to_le_bytes());
            top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
            top[24..28].copy_from_slice(&2128u32.to_le_bytes());
            let mut p = vec![0u8; 2128];
            p[0..4].copy_from_slice(&fd.to_le_bytes());
            p[4..8].copy_from_slice(&h_dev.to_le_bytes());
            p[8..10].copy_from_slice(&max_objs.to_le_bytes());
            for (i, h) in handles.iter().enumerate() {
                p[0x4c + 4 * i..0x50 + 4 * i].copy_from_slice(&h.to_le_bytes());
            }
            p[0x84c..0x84e].copy_from_slice(&(handles.len() as u16).to_le_bytes());
            p[0x84e..0x850].copy_from_slice(&index.to_le_bytes());
            run_escape(node, os, eng, user, escape::RM_CONTROL, &mut top, &mut p)
        };
        let export_batch = |node: &mut Node,
                            os: &mut TestOs,
                            eng: &mut TestEngine,
                            fd: i32,
                            max_objs: u16,
                            index: u16,
                            handles: &[u32]| {
            export_batch_dev(node, os, eng, fd, dev, max_objs, index, handles)
        };
        for smc_h in [0xc639_0010u32, 0xc640_0010u32] {
            assert_eq!(
                export_one(&mut node, &mut os, &mut eng, 42, smc_h),
                status::INVALID_ARGUMENT.0
            );
        }
        // Initialize FD 42 with a copyable object, then re-test single export on the same FD:
        // SMC sessions must still return INVALID_ARGUMENT rather than STATE_IN_USE.
        assert_eq!(export_one(&mut node, &mut os, &mut eng, 42, 0x00de_0001), 0);
        for smc_h in [0xc639_0010u32, 0xc640_0010u32] {
            assert_eq!(
                export_one(&mut node, &mut os, &mut eng, 42, smc_h),
                status::INVALID_ARGUMENT.0
            );
        }
        assert_eq!(export_info(&mut node, &mut os, &mut eng, 42), 0);
        // Batch export (`0x0000_3d0b`) with a copyable object at index 0 and an SMC session at
        // index 1 must reject the entire batch BEFORE `init_export_fd` or any slot overwrite:
        // - Fresh FD 43 stays uninitialized (`GET_EXPORT_OBJECT_INFO` -> `INVALID_PARAMETER`).
        assert_eq!(
            export_batch(
                &mut node,
                &mut os,
                &mut eng,
                43,
                2,
                0,
                &[0x00de_0001, 0xc640_0010]
            ),
            status::INVALID_ARGUMENT.0
        );
        assert_eq!(
            export_info(&mut node, &mut os, &mut eng, 43),
            status::INVALID_PARAMETER.0
        );
        // - Existing FD 44 holding `0x00de_0001` (class 0x00de) in slot 0 keeps slot 0 intact
        //   when `[sub (class 0x2080), 0xc639_0010]` is rejected.
        assert_eq!(
            export_batch(&mut node, &mut os, &mut eng, 44, 2, 0, &[0x00de_0001]),
            0
        );
        assert_eq!(
            export_batch(&mut node, &mut os, &mut eng, 44, 2, 0, &[sub, 0xc639_0010]),
            status::INVALID_ARGUMENT.0
        );
        // - Batch preflight reports the first failing handle's status in batch order: missing
        //   handle at index 0 returns `OBJECT_NOT_FOUND` ahead of `0xc640_0010` at index 1.
        assert_eq!(
            export_batch(
                &mut node,
                &mut os,
                &mut eng,
                44,
                2,
                0,
                &[0xdead_9999, 0xc640_0010]
            ),
            status::OBJECT_NOT_FOUND.0
        );
        // - Fresh FD 45 with an invalid `hDevice` (Subdevice) preserves stock `INVALID_PARAMETER`
        //   precedence ahead of `OUT_OF_RANGE` (`index=1, max_objs=1`) without initializing FD 45.
        assert_eq!(
            export_batch_dev(&mut node, &mut os, &mut eng, 45, sub, 1, 1, &[0x00de_0001]),
            status::INVALID_PARAMETER.0
        );
        assert_eq!(
            export_info(&mut node, &mut os, &mut eng, 45),
            status::INVALID_PARAMETER.0
        );

        // Prove the class-table capacity precheck runs *before* `commit_dup`: with an
        // already-existing destination handle (`0x00de_0001`), `commit_dup` would return
        // `INSERT_DUPLICATE_NAME` before `resources.alloc_slot()`. While the class table is full,
        // `dup_object` must hit the precheck and return `INSUFFICIENT_RESOURCES`.
        assert_eq!(
            dup_call(
                &mut node,
                &mut os,
                &mut eng,
                user,
                cl_user,
                sub,
                0x00de_0001,
                cl_user,
                0x00de_0001
            ),
            status::INSUFFICIENT_RESOURCES.0
        );
        // Free two unrelated 0x00de handles so the class table has room for follow-up checks.
        for dead_h in [next_h - 1, next_h - 2] {
            let mut free_top = [0u8; 0x10];
            free_top[0..4].copy_from_slice(&cl_user.to_le_bytes());
            free_top[4..8].copy_from_slice(&sub.to_le_bytes());
            free_top[8..12].copy_from_slice(&dead_h.to_le_bytes());
            assert_eq!(
                run_escape(
                    &mut node,
                    &mut os,
                    &mut eng,
                    user,
                    escape::RM_FREE,
                    &mut free_top,
                    &mut [],
                ),
                0
            );
        }
        assert!(node.classes.has_entry_room());
        assert_eq!(
            dup_call(
                &mut node,
                &mut os,
                &mut eng,
                user,
                cl_user,
                sub,
                0x00de_0001,
                cl_user,
                0x00de_0001
            ),
            status::INSERT_DUPLICATE_NAME.0
        );
        // Verify FD 44 slot 0 was NOT overwritten by `sub` (class 0x2080): importing slot 0
        // into `cl_user` yields the original `0x00de` object.
        let mut imp_top = [0u8; 0x20];
        imp_top[0..4].copy_from_slice(&cl_user.to_le_bytes());
        imp_top[4..8].copy_from_slice(&cl_user.to_le_bytes());
        imp_top[8..12].copy_from_slice(&0x0000_3d06u32.to_le_bytes());
        imp_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        imp_top[24..28].copy_from_slice(&20u32.to_le_bytes());
        let mut imp_p = [0u8; 20];
        imp_p[0..4].copy_from_slice(&44i32.to_le_bytes());
        imp_p[4..8].copy_from_slice(&1u32.to_le_bytes()); // NV0000_CTRL_OS_UNIX_EXPORT_OBJECT_TYPE_RM
        imp_p[12..16].copy_from_slice(&sub.to_le_bytes());
        imp_p[16..20].copy_from_slice(&0x00de_7777u32.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                user,
                escape::RM_CONTROL,
                &mut imp_top,
                &mut imp_p,
            ),
            0
        );
        assert_eq!(
            node.server.object(cl_user, 0x00de_7777).map(|o| o.class),
            Some(memory::CLASS_USER_SHARED_DATA)
        );

        // GSP-forwarded Device recorded ONLY in `GpuClasses` (absent from `Server`) must be
        // recognized as an existing parent in `validate_dup` so non-copyable SMC duplicates
        // return `INVALID_ARGUMENT` rather than `INVALID_OBJECT_PARENT`.
        let gsp_only_dev = 0x80_9999u32;
        let mut gsp_dev_entry = node.classes.find(cl_user, dev).unwrap();
        gsp_dev_entry.handle = gsp_only_dev;
        node.classes.insert_entry(gsp_dev_entry).unwrap();
        assert!(node.server.object(cl_user, gsp_only_dev).is_none());
        for smc_h in [0xc639_0010u32, 0xc640_0010u32] {
            assert_eq!(
                dup_call(
                    &mut node,
                    &mut os,
                    &mut eng,
                    user,
                    cl_user,
                    gsp_only_dev,
                    0xc6ff_0098,
                    cl_user,
                    smc_h
                ),
                status::INVALID_ARGUMENT.0
            );
        }

        node.close_full(&mut os, &mut eng, user.owner);
        node.close_full(&mut os, &mut eng, other.owner);
        assert_eq!(os.released_caps.len(), 2);
    }

    #[test]
    fn smc_session_remove_client_releases_retained_caps() {
        // Direct `GpuClasses::remove_client` (used by `on_gsp_client_free` without running
        // `Bound::destruct`) must release every retained `/dev/nvidia-caps` token of the freed
        // client without disturbing other clients.
        let mut node = Box::new(Node::new());
        let user_a = caller(96, false, 0);
        let user_b = caller(97, false, 0);
        let mut os = TestOs {
            caps_enabled: true,
            cap_fds: vec![
                (11, memory::CAP_MINOR_MIG_CONFIG),
                (12, memory::CAP_MINOR_MIG_MONITOR),
            ],
            ..TestOs::default()
        };
        let mut eng = TestEngine::active();

        let cl_a = root(&mut node, &user_a);
        let cl_b = root(&mut node, &user_b);
        let mut cfg_p = 11u64.to_le_bytes();
        let mut mon_p = 12u64.to_le_bytes();
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                user_a,
                cl_a,
                cl_a,
                0xc639_00a1,
                CLASS_AMPERE_SMC_CONFIG_SESSION,
                &mut cfg_p,
            ),
            0
        );
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                user_a,
                cl_a,
                cl_a,
                0xc640_00a2,
                CLASS_AMPERE_SMC_MONITOR_SESSION,
                &mut mon_p,
            ),
            0
        );
        assert_eq!(
            alloc_with(
                &mut node,
                &mut os,
                &mut eng,
                user_b,
                cl_b,
                cl_b,
                0xc640_00b1,
                CLASS_AMPERE_SMC_MONITOR_SESSION,
                &mut mon_p,
            ),
            0
        );
        assert_eq!(os.acquired_caps.len(), 3);
        let tok_a_cfg = os.acquired_caps[0].2;
        let tok_a_mon = os.acquired_caps[1].2;
        let tok_b_mon = os.acquired_caps[2].2;

        node.classes.remove_client(&mut os, cl_a);
        assert!(!node.classes.client_has_smc_config(cl_a));
        assert!(!node.classes.client_has_smc_monitor(cl_a));
        assert!(node.classes.client_has_smc_monitor(cl_b));
        assert_eq!(os.released_caps, vec![tok_a_cfg, tok_a_mon]);

        node.close_full(&mut os, &mut eng, user_b.owner);
        assert!(!node.classes.client_has_smc_monitor(cl_b));
        assert_eq!(os.released_caps, vec![tok_a_cfg, tok_a_mon, tok_b_mon]);
    }

    #[test]
    fn pre_gsp_nvenc_resource_lock_unlock_and_destruct_reclaim() {
        let mut node = Box::new(Node::new());
        let g = v100(0);
        let gpu_id = g.card.gpu_id;
        node.gpus.add(g).unwrap();
        node.gpu_open(0).unwrap();
        let who1 = caller(1, true, 1);
        let cl1 = root(&mut node, &who1);
        let (st, dev1) = alloc(&mut node, &who1, cl1, CLASS_DEVICE, &device_block(cl1));
        assert_eq!(st, 0);
        let (st, sub1) = alloc(&mut node, &who1, dev1, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        let who2 = caller(2, true, 1);
        let cl2 = root(&mut node, &who2);
        let (st, dev2) =
            alloc_for_client(&mut node, &who2, cl2, cl2, CLASS_DEVICE, &device_block(cl2));
        assert_eq!(st, 0);
        let (st, sub2) = alloc_for_client(&mut node, &who2, cl2, dev2, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);

        let mut os = TestOs::default();
        let mut eng = NoEngine;
        let run_lock = |node: &mut Node,
                        os: &mut TestOs,
                        eng: &mut NoEngine,
                        who: Caller,
                        cl: u32,
                        sub: u32,
                        cmd: u32,
                        kind: u32|
         -> u32 {
            let mut req = [0u8; 32];
            req[0..4].copy_from_slice(&cl.to_le_bytes());
            req[4..8].copy_from_slice(&sub.to_le_bytes());
            req[8..12].copy_from_slice(&cmd.to_le_bytes());
            req[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
            req[24..28].copy_from_slice(&4u32.to_le_bytes());
            let mut params = kind.to_le_bytes();
            run_escape(
                node,
                os,
                eng,
                who,
                escape::RM_CONTROL,
                &mut req,
                &mut params,
            )
        };

        // Default (`unlock_nvenc_sessions = true`): >8 concurrent kind=0 NVENC locks succeed.
        for _ in 0..16 {
            assert_eq!(
                run_lock(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who1,
                    cl1,
                    sub1,
                    CMD_GPU_ACQUIRE_RESOURCE_LOCK,
                    0,
                ),
                0
            );
        }
        // Destroying client 1 reclaims all 16 held kind=0 locks automatically.
        let mut free_req = [0u8; 16];
        free_req[0..4].copy_from_slice(&cl1.to_le_bytes());
        free_req[4..8].copy_from_slice(&cl1.to_le_bytes());
        free_req[8..12].copy_from_slice(&cl1.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_FREE,
                &mut free_req,
                &mut [],
            ),
            0
        );
        assert_eq!(
            node.gpus
                .facts(gpu_id)
                .map(|g| g.props.resource_locks)
                .unwrap_or([99; 3]),
            [0, 0, 0]
        );

        // With `unlock_nvenc_sessions = false`, stock 8-session cap applies and a non-holder
        // cannot steal locks via spurious release.
        node.gpus
            .facts_mut(gpu_id)
            .unwrap()
            .props
            .unlock_nvenc_sessions = false;
        let cl3 = root(&mut node, &who1);
        let (st, dev3) =
            alloc_for_client(&mut node, &who1, cl3, cl3, CLASS_DEVICE, &device_block(cl3));
        assert_eq!(st, 0);
        let (st, sub3) = alloc_for_client(&mut node, &who1, cl3, dev3, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);
        for _ in 0..8 {
            assert_eq!(
                run_lock(
                    &mut node,
                    &mut os,
                    &mut eng,
                    who1,
                    cl3,
                    sub3,
                    CMD_GPU_ACQUIRE_RESOURCE_LOCK,
                    0,
                ),
                0
            );
        }
        assert_eq!(
            run_lock(
                &mut node,
                &mut os,
                &mut eng,
                who2,
                cl2,
                sub2,
                CMD_GPU_ACQUIRE_RESOURCE_LOCK,
                0,
            ),
            0x69
        );
        // Non-holding client 2 calling release must not decrement client 3's held locks.
        assert_eq!(
            run_lock(
                &mut node,
                &mut os,
                &mut eng,
                who2,
                cl2,
                sub2,
                CMD_GPU_RELEASE_RESOURCE_LOCK,
                0,
            ),
            0
        );
        assert_eq!(
            run_lock(
                &mut node,
                &mut os,
                &mut eng,
                who2,
                cl2,
                sub2,
                CMD_GPU_ACQUIRE_RESOURCE_LOCK,
                0,
            ),
            0x69
        );
        // Destroying subdevice 3 reclaims all 8 locks so client 2 can acquire again.
        let mut free_sub3 = [0u8; 16];
        free_sub3[0..4].copy_from_slice(&cl3.to_le_bytes());
        free_sub3[4..8].copy_from_slice(&dev3.to_le_bytes());
        free_sub3[8..12].copy_from_slice(&sub3.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_FREE,
                &mut free_sub3,
                &mut [],
            ),
            0
        );
        assert_eq!(
            run_lock(
                &mut node,
                &mut os,
                &mut eng,
                who2,
                cl2,
                sub2,
                CMD_GPU_ACQUIRE_RESOURCE_LOCK,
                0,
            ),
            0
        );
    }

    #[test]
    fn dup_subdevice_does_not_reclaim_source_resource_locks() {
        let mut node = Box::new(Node::new());
        let g = v100(0);
        let gpu_id = g.card.gpu_id;
        node.gpus.add(g).unwrap();
        node.gpu_open(0).unwrap();
        let who1 = caller(1, true, 1);
        let who2 = caller(2, true, 1);
        let cl1 = root(&mut node, &who1);
        let cl2 = root(&mut node, &who2);
        let (st, dev1) =
            alloc_for_client(&mut node, &who1, cl1, cl1, CLASS_DEVICE, &device_block(cl1));
        assert_eq!(st, 0);
        let (st, sub1) = alloc_for_client(&mut node, &who1, cl1, dev1, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);
        let (st, dev2) =
            alloc_for_client(&mut node, &who2, cl2, cl2, CLASS_DEVICE, &device_block(cl2));
        assert_eq!(st, 0);
        let (st, sub2) = alloc_for_client(&mut node, &who2, cl2, dev2, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);
        let mut os = TestOs::default();
        let mut eng = NoEngine;

        let acquire = |node: &mut Node,
                       os: &mut TestOs,
                       eng: &mut NoEngine,
                       who: Caller,
                       cl: u32,
                       sub: u32|
         -> u32 {
            let mut req = [0u8; 32];
            req[0..4].copy_from_slice(&cl.to_le_bytes());
            req[4..8].copy_from_slice(&sub.to_le_bytes());
            req[8..12].copy_from_slice(&CMD_GPU_ACQUIRE_RESOURCE_LOCK.to_le_bytes());
            req[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
            req[24..28].copy_from_slice(&4u32.to_le_bytes());
            let mut params = 2u32.to_le_bytes(); // kind 2 (limit 1)
            run_escape(
                node,
                os,
                eng,
                who,
                escape::RM_CONTROL,
                &mut req,
                &mut params,
            )
        };

        // Acquire the single kind-2 lock on sub1.
        assert_eq!(acquire(&mut node, &mut os, &mut eng, who1, cl1, sub1), 0);
        assert_eq!(node.gpus.facts(gpu_id).unwrap().props.resource_locks[2], 1);

        // Duplicate sub1 into sub1_dup under dev1.
        let sub1_dup = 0x50b2u32;
        let mut dup_top = [0u8; 28];
        dup_top[0..4].copy_from_slice(&cl1.to_le_bytes());
        dup_top[4..8].copy_from_slice(&dev1.to_le_bytes());
        dup_top[8..12].copy_from_slice(&sub1_dup.to_le_bytes());
        dup_top[12..16].copy_from_slice(&cl1.to_le_bytes());
        dup_top[16..20].copy_from_slice(&sub1.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_DUP_OBJECT,
                &mut dup_top,
                &mut [],
            ),
            0
        );

        // Freeing the duplicate must NOT decrement sub1's held kind-2 lock.
        let mut free_dup = [0u8; 16];
        free_dup[0..4].copy_from_slice(&cl1.to_le_bytes());
        free_dup[4..8].copy_from_slice(&dev1.to_le_bytes());
        free_dup[8..12].copy_from_slice(&sub1_dup.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_FREE,
                &mut free_dup,
                &mut [],
            ),
            0
        );
        assert_eq!(node.gpus.facts(gpu_id).unwrap().props.resource_locks[2], 1);
        assert_eq!(acquire(&mut node, &mut os, &mut eng, who2, cl2, sub2), 0x69);

        // Freeing the actual holder sub1 reclaims the lock so client 2 can acquire it.
        let mut free_sub1 = [0u8; 16];
        free_sub1[0..4].copy_from_slice(&cl1.to_le_bytes());
        free_sub1[4..8].copy_from_slice(&dev1.to_le_bytes());
        free_sub1[8..12].copy_from_slice(&sub1.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut eng,
                who1,
                escape::RM_FREE,
                &mut free_sub1,
                &mut [],
            ),
            0
        );
        assert_eq!(node.gpus.facts(gpu_id).unwrap().props.resource_locks[2], 0);
        assert_eq!(acquire(&mut node, &mut os, &mut eng, who2, cl2, sub2), 0);
    }

    #[test]
    fn current_pstate_reports_p8_for_525mhz_idle_and_p0_for_555mhz_boot() {
        let mut node = Box::new(Node::new());
        let g = v100(0);
        let gpu_id = g.card.gpu_id;
        node.gpus.add(g).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(1, true, 1);
        let cl = root(&mut node, &who);
        let (st, dev) = alloc_for_client(&mut node, &who, cl, cl, CLASS_DEVICE, &device_block(cl));
        assert_eq!(st, 0);
        let (st, sub) = alloc_for_client(&mut node, &who, cl, dev, CLASS_SUBDEVICE, &[0; 4]);
        assert_eq!(st, 0);
        let mut os = TestOs::default();
        let mut eng = NoEngine;

        let read_pstate = |node: &mut Node, os: &mut TestOs, eng: &mut NoEngine| -> u32 {
            let mut req = [0u8; 32];
            req[0..4].copy_from_slice(&cl.to_le_bytes());
            req[4..8].copy_from_slice(&sub.to_le_bytes());
            req[8..12].copy_from_slice(&CMD_PERF_GET_CURRENT_PSTATE.to_le_bytes());
            req[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
            req[24..28].copy_from_slice(&4u32.to_le_bytes());
            let mut params = [0u8; 4];
            assert_eq!(
                run_escape(
                    node,
                    os,
                    eng,
                    who,
                    escape::RM_CONTROL,
                    &mut req,
                    &mut params
                ),
                0
            );
            u32::from_le_bytes(params)
        };

        // 525 MHz (NDIV 70) P8 idle clock -> P8 (0x100).
        node.gpus.facts_mut(gpu_id).unwrap().live_gpc_khz = 525_000;
        node.gpus.facts_mut(gpu_id).unwrap().live_pstate_low_power = false;
        assert_eq!(read_pstate(&mut node, &mut os, &mut eng), 0x100);

        // 555 MHz P0 boot clock (Active) -> P0 (0x1).
        node.gpus.facts_mut(gpu_id).unwrap().live_gpc_khz = 555_000;
        node.gpus.facts_mut(gpu_id).unwrap().live_pstate_low_power = false;
        assert_eq!(read_pstate(&mut node, &mut os, &mut eng), 0x1);

        // 555 MHz LowPower idle clock -> P8 (0x100).
        node.gpus.facts_mut(gpu_id).unwrap().live_pstate_low_power = true;
        assert_eq!(read_pstate(&mut node, &mut os, &mut eng), 0x100);
    }

    #[test]
    fn gv100_display_rm_objects_and_ctxdma_bind_gated_by_display_fuse() {
        let mut node = Box::new(Node::new());

        // GPU 0 (minor 0): Quadro GV100 (10de:1dba) with display present (`fuse == 0`).
        let g0 = v100(0);
        let id0 = g0.card.gpu_id;
        node.gpus.add(g0).unwrap();
        node.gpu_open(0).unwrap();
        {
            let f = node.gpus.facts_mut(id0).unwrap();
            f.pci_device_id = 0x1dba_10de;
            f.display_fuse = Some(DisplayFuse { jtag: 0, fuse: 0 });
            f.video = Some(crate::rmapi::memory::VideoRegion {
                base: 0,
                last: 0x0fff_ffff,
            });
            assert!(!f.uses_gsp_rm());
            assert!(f.allows_display_rm_objects());
        }

        // GPU 1 (minor 1): Headless Tesla V100 (10de:1db5) with display fused off (`fuse == 1`).
        let mut g1 = v100(1);
        g1.card.pci_info.bus = 0x20;
        g1.card.gpu_id = 0x2000;
        let id1 = g1.card.gpu_id;
        node.gpus.add(g1).unwrap();
        node.gpu_open(1).unwrap();
        {
            let f = node.gpus.facts_mut(id1).unwrap();
            f.display_fuse = Some(DisplayFuse { jtag: 0xa, fuse: 1 });
            assert!(!f.uses_gsp_rm());
            assert!(!f.allows_display_rm_objects());
        }

        // GPU 2 (minor 2): GV100 with `display_fuse == None` (must stay fail-closed).
        let mut g2 = v100(2);
        g2.card.pci_info.bus = 0x30;
        g2.card.gpu_id = 0x3000;
        let id2 = g2.card.gpu_id;
        node.gpus.add(g2).unwrap();
        node.gpu_open(2).unwrap();
        {
            let f = node.gpus.facts_mut(id2).unwrap();
            f.display_fuse = None;
            assert!(!f.allows_display_rm_objects());
        }

        // GPU 3 (minor 3): second display-present Quadro GV100 (for duplicated-channel ancestry check).
        let mut g3 = v100(3);
        g3.card.pci_info.bus = 0x40;
        g3.card.gpu_id = 0x4000;
        let id3 = g3.card.gpu_id;
        node.gpus.add(g3).unwrap();
        node.gpu_open(3).unwrap();
        {
            let f = node.gpus.facts_mut(id3).unwrap();
            f.pci_device_id = 0x1dba_10de;
            f.display_fuse = Some(DisplayFuse { jtag: 0, fuse: 0 });
            f.video = Some(crate::rmapi::memory::VideoRegion {
                base: 0,
                last: 0x0fff_ffff,
            });
            assert!(f.allows_display_rm_objects());
        }

        // GPU 4 (minor 4): GV100 whose display fuse read returned a PRI fault word (`0xbadf_1000`
        // has bit 0 == 0, plus `u32::MAX`) — MUST stay fail-closed.
        let mut g4 = v100(4);
        g4.card.pci_info.bus = 0x50;
        g4.card.gpu_id = 0x5000;
        let id4 = g4.card.gpu_id;
        node.gpus.add(g4).unwrap();
        node.gpu_open(4).unwrap();
        {
            let f = node.gpus.facts_mut(id4).unwrap();
            f.pci_device_id = 0x1dba_10de;
            f.display_fuse = Some(DisplayFuse {
                jtag: 0,
                fuse: u32::MAX,
            });
            assert!(!f.allows_display_rm_objects());
            f.display_fuse = Some(DisplayFuse {
                jtag: 0,
                fuse: 0xbadf_1000,
            });
            assert!(!f.allows_display_rm_objects());
        }

        let who = caller(1, true, 0b11111);
        let cl = root(&mut node, &who);

        // 1. Quadro GV100 (device instance 0): all NvDisplay v03_00 classes succeed.
        let mut dev0_p = device_block(cl);
        dev0_p[0..4].copy_from_slice(&0u32.to_le_bytes());
        let (st, dev0) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev0_p);
        assert_eq!(st, status::OK.0);
        let (st, sub0) = alloc(&mut node, &who, dev0, CLASS_SUBDEVICE, &[0u8; 4]);
        assert_eq!(st, status::OK.0);

        let (st, h_common) = alloc(&mut node, &who, dev0, 0x0073, &[]);
        assert_eq!(st, status::OK.0);
        assert_ne!(h_common, 0);
        // Pre-GSP display-class gate rejects display classes that do not belong to GV100's
        // DisplayProfile (Maxwell 0x9470, Pascal 0x9870, Turing 0xc570, Ampere 0xc671) BEFORE
        // allocating 0xc370 (so single-instance Disp checks don't mask the class gate).
        for wrong_cls in [0x9470u32, 0x9870, 0xc570] {
            let (st, _) = alloc(&mut node, &who, dev0, wrong_cls, &[]);
            assert_eq!(
                st,
                status::NOT_SUPPORTED.0,
                "GV100 must reject unsupported display class 0x{wrong_cls:x}"
            );
        }
        let (st, _) = alloc(&mut node, &who, sub0, 0xc671, &[]);
        assert_eq!(st, status::NOT_SUPPORTED.0);

        let (st, h_disp) = alloc(&mut node, &who, dev0, 0xc370, &[]);
        assert_eq!(st, status::OK.0);
        let (st, _h_sw) = alloc(&mut node, &who, dev0, 0xc372, &[]);
        assert_eq!(st, status::OK.0);
        let (st, _h_sf) = alloc(&mut node, &who, sub0, 0xc371, &[]);
        assert_eq!(st, status::OK.0);
        let (st, _h_caps) = alloc(&mut node, &who, h_disp, 0xc373, &[]);
        assert_eq!(st, status::OK.0);
        let (st, h_core) = alloc(&mut node, &who, h_disp, 0xc37d, &[0u8; 16]);
        assert_eq!(st, status::OK.0);
        let (st, h_win0) = alloc(&mut node, &who, h_disp, 0xc37e, &[0u8; 16]);
        assert_eq!(st, status::OK.0);
        let (st, _h_winim0) = alloc(&mut node, &who, h_disp, 0xc37b, &[0u8; 16]);
        assert_eq!(st, status::OK.0);
        let (st, _h_curs0) = alloc(&mut node, &who, h_disp, 0xc37a, &[0u8; 16]);
        assert_eq!(st, status::OK.0);

        // Pre-GSP NvDisplay channel admission limits instances to the GPU's DisplayProfile
        // (GV100 `NvC370`: 8 windows 0..=7, 4 heads 0..=3): boundary valid instances register
        // BAR0 user-area windows, out-of-profile instances return NOT_SUPPORTED, and
        // out-of-architecture instances return INVALID_ARGUMENT.
        let mut win7 = [0u8; 40];
        win7[0..4].copy_from_slice(&7u32.to_le_bytes());
        let (st, h_win7) = alloc(&mut node, &who, h_disp, 0xc37e, &win7);
        assert_eq!(st, status::OK.0);
        assert!(matches!(
            node.classes.memory.find(cl, h_win7).map(|m| m.backing),
            Some(Backing::Register { bytes: 0x1000, .. })
        ));
        let (st, h_winim7) = alloc(&mut node, &who, h_disp, 0xc37b, &win7);
        assert_eq!(st, status::OK.0);
        assert!(matches!(
            node.classes.memory.find(cl, h_winim7).map(|m| m.backing),
            Some(Backing::Register { bytes: 0x1000, .. })
        ));
        let mut win8 = [0u8; 40];
        win8[0..4].copy_from_slice(&8u32.to_le_bytes());
        assert_eq!(
            alloc(&mut node, &who, h_disp, 0xc37e, &win8).0,
            status::NOT_SUPPORTED.0
        );
        assert_eq!(
            alloc(&mut node, &who, h_disp, 0xc37b, &win8).0,
            status::NOT_SUPPORTED.0
        );

        let mut curs3 = [0u8; 16];
        curs3[0..4].copy_from_slice(&3u32.to_le_bytes());
        let (st, h_curs3) = alloc(&mut node, &who, h_disp, 0xc37a, &curs3);
        assert_eq!(st, status::OK.0);
        assert!(matches!(
            node.classes.memory.find(cl, h_curs3).map(|m| m.backing),
            Some(Backing::Register { bytes: 0x1000, .. })
        ));
        let mut curs4 = [0u8; 16];
        curs4[0..4].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(
            alloc(&mut node, &who, h_disp, 0xc37a, &curs4).0,
            status::NOT_SUPPORTED.0
        );

        let mut bad_win = [0u8; 16];
        bad_win[0..4].copy_from_slice(&32u32.to_le_bytes());
        assert_eq!(
            alloc(&mut node, &who, h_disp, 0xc37e, &bad_win).0,
            status::INVALID_ARGUMENT.0
        );
        assert_eq!(
            alloc(&mut node, &who, h_disp, 0xc37b, &bad_win).0,
            status::INVALID_ARGUMENT.0
        );
        let mut bad_curs = [0u8; 16];
        bad_curs[0..4].copy_from_slice(&8u32.to_le_bytes());
        assert_eq!(
            alloc(&mut node, &who, h_disp, 0xc37a, &bad_curs).0,
            status::INVALID_ARGUMENT.0
        );

        // Display-present GV100 permits NISO-only sysmem (0x3e), still refuses SMMU_ON_GPU=ENABLE
        // alone with NOT_SUPPORTED, and MUST keep refusing NISO + SMMU_ON_GPU=ENABLE with
        // NOT_SUPPORTED instead of letting the NISO exception clear the SMMU refusal.
        let mut os = TestOs::default();
        let mut no_eng = NoEngine;
        let alloc_sysmem = |node: &mut Node, os: &mut TestOs, eng: &mut NoEngine, attr2: u32| {
            let mut req = [0u8; 0x30];
            req[0..4].copy_from_slice(&cl.to_le_bytes());
            req[4..8].copy_from_slice(&dev0.to_le_bytes());
            req[12..16].copy_from_slice(&crate::rmapi::memory::CLASS_SYSTEM.to_le_bytes());
            req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
            let mut p = [0u8; crate::rmapi::memory::PARAMS];
            p[0..4].copy_from_slice(&1u32.to_le_bytes()); // owner
            p[24..28].copy_from_slice(&0x2a00_0000u32.to_le_bytes()); // attr (sysmem)
            p[28..32].copy_from_slice(&attr2.to_le_bytes()); // attr2
            p[64..72].copy_from_slice(&0x4000u64.to_le_bytes()); // size = 16 KiB
            run_escape(node, os, eng, who, escape::RM_ALLOC, &mut req, &mut p)
        };
        assert_eq!(
            alloc_sysmem(&mut node, &mut os, &mut no_eng, 0x1_0000),
            status::OK.0
        );
        assert_eq!(
            alloc_sysmem(&mut node, &mut os, &mut no_eng, 2u32 << 8),
            status::NOT_SUPPORTED.0
        );
        assert_eq!(
            alloc_sysmem(&mut node, &mut os, &mut no_eng, 0x1_0000 | (2u32 << 8)),
            status::NOT_SUPPORTED.0
        );

        // `gpu_needs_attach_registers` retries when `display_fuse` is None (minor 2) or cached
        // a PRI fault word (minor 4), while valid unfused (minor 0) and fused-off (minor 1) stay
        // cached without rereading.
        assert!(!node.gpu_needs_attach_registers(0));
        assert!(!node.gpu_needs_attach_registers(1));
        assert!(node.gpu_needs_attach_registers(2));
        assert!(node.gpu_needs_attach_registers(4));

        // Pre-GSP class 0x79 (and 0x05->0x79) OS event under a BinaryApi display parent with an
        // unregistered FD MUST propagate event::Table::construct's OBJECT_NOT_FOUND instead of
        // falling into a silent BinaryApi placeholder.
        let mut ev_p = [0u8; 24];
        ev_p[0..4].copy_from_slice(&cl.to_le_bytes()); // hParentClient
        ev_p[4..8].copy_from_slice(&h_disp.to_le_bytes()); // hSrcResource
        ev_p[8..12].copy_from_slice(&0x79u32.to_le_bytes()); // hClass
        ev_p[12..16].copy_from_slice(&0u32.to_le_bytes()); // notifyIndex
        ev_p[16..24].copy_from_slice(&99u64.to_le_bytes()); // unregistered OS event FD
        let (ev_st, _) = alloc(&mut node, &who, h_disp, 0x79, &ev_p);
        assert_eq!(ev_st, status::OBJECT_NOT_FOUND.0);
        let (ev05_st, _) = alloc(&mut node, &who, h_disp, 0x05, &ev_p);
        assert_eq!(ev05_st, status::OBJECT_NOT_FOUND.0);

        // Allocate VRAM memory + NV01_CONTEXT_DMA (0x0002), then test RM_BIND_CONTEXT_DMA (0x59).
        let mem_h = 0x5500_0001u32;
        let mut heap = [0u8; 0xb8];
        heap[0x00..0x04].copy_from_slice(&cl.to_le_bytes());
        heap[0x04..0x08].copy_from_slice(&dev0.to_le_bytes());
        heap[0x08..0x0c].copy_from_slice(&2u32.to_le_bytes()); // ALLOC_SIZE
        heap[0x28..0x2c].copy_from_slice(&1u32.to_le_bytes()); // owner
        heap[0x2c..0x30].copy_from_slice(&mem_h.to_le_bytes()); // hMemory
        heap[0x34..0x38].copy_from_slice(&0x0000_4000u32.to_le_bytes()); // FLAG_HANDLE_PROVIDED
        heap[0x58..0x60].copy_from_slice(&0x1_0000u64.to_le_bytes()); // size = 64 KiB
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut no_eng,
                who,
                escape::RM_VID_HEAP_CONTROL,
                &mut heap,
                &mut [],
            ),
            status::OK.0
        );
        let ctx_h = 0x5500_0002u32;
        let mut ctx_req = [0u8; 0x38];
        ctx_req[0x00..0x04].copy_from_slice(&cl.to_le_bytes());
        ctx_req[0x04..0x08].copy_from_slice(&dev0.to_le_bytes());
        ctx_req[0x08..0x0c].copy_from_slice(&ctx_h.to_le_bytes());
        ctx_req[0x0c..0x10].copy_from_slice(&2u32.to_le_bytes());
        ctx_req[0x18..0x1c].copy_from_slice(&mem_h.to_le_bytes());
        ctx_req[0x28..0x30].copy_from_slice(&0xffffu64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut no_eng,
                who,
                escape::RM_ALLOC_CONTEXT_DMA2,
                &mut ctx_req,
                &mut [],
            ),
            status::OK.0
        );

        let bind_with = |node: &mut Node,
                         os: &mut TestOs,
                         eng: &mut dyn Engine,
                         target: u32,
                         ctx: u32|
         -> u32 {
            let mut req = [0u8; 0x10];
            req[0x00..0x04].copy_from_slice(&cl.to_le_bytes());
            req[0x04..0x08].copy_from_slice(&target.to_le_bytes());
            req[0x08..0x0c].copy_from_slice(&ctx.to_le_bytes());
            run_escape(
                node,
                os,
                eng,
                who,
                escape::RM_BIND_CONTEXT_DMA,
                &mut req,
                &mut [],
            )
        };
        // Without a live display-bind runtime provider (`NoEngine`), display binds MUST return
        // NOT_SUPPORTED instead of silently succeeding, while non-channel targets still fail
        // with INVALID_OBJECT_HANDLE.
        assert_eq!(
            bind_with(&mut node, &mut os, &mut no_eng, h_core, ctx_h),
            status::NOT_SUPPORTED.0
        );
        assert_eq!(
            bind_with(&mut node, &mut os, &mut no_eng, h_win0, ctx_h),
            status::NOT_SUPPORTED.0
        );
        assert_eq!(
            bind_with(&mut node, &mut os, &mut no_eng, h_disp, ctx_h),
            status::NOT_SUPPORTED.0
        );
        assert_eq!(
            bind_with(&mut node, &mut os, &mut no_eng, dev0, ctx_h),
            status::INVALID_OBJECT_HANDLE.0
        );

        // With a runtime display-bind provider, same-GPU display binds delegate and propagate
        // the provider's status (both OK and errors such as NO_MEMORY).
        let mut live_eng = TestEngine {
            disp_bind_status: Some(status::OK),
            ..TestEngine::default()
        };
        assert_eq!(
            bind_with(&mut node, &mut os, &mut live_eng, h_core, ctx_h),
            status::OK.0
        );
        assert_eq!(
            bind_with(&mut node, &mut os, &mut live_eng, h_win0, ctx_h),
            status::OK.0
        );
        assert_eq!(
            bind_with(&mut node, &mut os, &mut live_eng, h_disp, ctx_h),
            status::OK.0
        );
        assert_eq!(
            live_eng.disp_bind_calls,
            vec![
                (id0, cl, h_core, ctx_h),
                (id0, cl, h_win0, ctx_h),
                (id0, cl, h_disp, ctx_h),
            ]
        );
        live_eng.disp_bind_status = Some(status::NO_MEMORY);
        assert_eq!(
            bind_with(&mut node, &mut os, &mut live_eng, h_core, ctx_h),
            status::NO_MEMORY.0
        );
        live_eng.disp_bind_status = Some(status::OK);
        live_eng.disp_bind_calls.clear();

        // Duplicate GPU 0's `0xc37d` channel under GPU 3's display root (inconsistent ancestry:
        // stored `gpu_id == id0`, ancestor device `gpu_id == id3`) and verify binding either
        // GPU 3's ContextDMA or GPU 0's ContextDMA fails with INVALID_OBJECT_HANDLE without
        // invoking the runtime provider.
        let mut dev3_p = device_block(cl);
        dev3_p[0..4].copy_from_slice(&3u32.to_le_bytes());
        let (st, dev3) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev3_p);
        assert_eq!(st, status::OK.0);
        let (st, h_disp3) = alloc(&mut node, &who, dev3, 0xc370, &[]);
        assert_eq!(st, status::OK.0);
        let mem_h3 = 0x5503_0001u32;
        let mut heap3 = [0u8; 0xb8];
        heap3[0x00..0x04].copy_from_slice(&cl.to_le_bytes());
        heap3[0x04..0x08].copy_from_slice(&dev3.to_le_bytes());
        heap3[0x08..0x0c].copy_from_slice(&2u32.to_le_bytes());
        heap3[0x28..0x2c].copy_from_slice(&1u32.to_le_bytes());
        heap3[0x2c..0x30].copy_from_slice(&mem_h3.to_le_bytes());
        heap3[0x34..0x38].copy_from_slice(&0x0000_4000u32.to_le_bytes());
        heap3[0x58..0x60].copy_from_slice(&0x1_0000u64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut live_eng,
                who,
                escape::RM_VID_HEAP_CONTROL,
                &mut heap3,
                &mut [],
            ),
            status::OK.0
        );
        let ctx_h3 = 0x5503_0002u32;
        let mut ctx_req3 = [0u8; 0x38];
        ctx_req3[0x00..0x04].copy_from_slice(&cl.to_le_bytes());
        ctx_req3[0x04..0x08].copy_from_slice(&dev3.to_le_bytes());
        ctx_req3[0x08..0x0c].copy_from_slice(&ctx_h3.to_le_bytes());
        ctx_req3[0x0c..0x10].copy_from_slice(&2u32.to_le_bytes());
        ctx_req3[0x18..0x1c].copy_from_slice(&mem_h3.to_le_bytes());
        ctx_req3[0x28..0x30].copy_from_slice(&0xffffu64.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut live_eng,
                who,
                escape::RM_ALLOC_CONTEXT_DMA2,
                &mut ctx_req3,
                &mut [],
            ),
            status::OK.0
        );
        let dup_core = 0x5503_0003u32;
        let mut dup_req = [0u8; 28];
        dup_req[0..4].copy_from_slice(&cl.to_le_bytes()); // hClient
        dup_req[4..8].copy_from_slice(&h_disp3.to_le_bytes()); // hParent (GPU 3)
        dup_req[8..12].copy_from_slice(&dup_core.to_le_bytes()); // hObject
        dup_req[12..16].copy_from_slice(&cl.to_le_bytes()); // hClientSrc
        dup_req[16..20].copy_from_slice(&h_core.to_le_bytes()); // hObjectSrc (GPU 0)
        assert_eq!(
            run_escape(
                &mut node,
                &mut os,
                &mut live_eng,
                who,
                escape::RM_DUP_OBJECT,
                &mut dup_req,
                &mut [],
            ),
            status::OK.0
        );
        assert_eq!(
            bind_with(&mut node, &mut os, &mut live_eng, dup_core, ctx_h3),
            status::INVALID_OBJECT_HANDLE.0
        );
        assert_eq!(
            bind_with(&mut node, &mut os, &mut live_eng, dup_core, ctx_h),
            status::INVALID_OBJECT_HANDLE.0
        );
        assert!(live_eng.disp_bind_calls.is_empty());

        // 2. Headless Tesla V100 (inst 1), unknown-fuse GV100 (inst 2), and PRI-fault-fuse GV100
        //    (inst 4): 0x0073, 0xc370, 0xc372, and 0xc371 MUST remain NOT_SUPPORTED.
        //    Also verify cross-GPU ContextDMA bind (GPU 1 ContextDMA -> GPU 0 h_core) fails.
        for dev_inst in [1u32, 2u32, 4u32] {
            let mut dev_p = device_block(cl);
            dev_p[0..4].copy_from_slice(&dev_inst.to_le_bytes());
            let (st, dev) = alloc(&mut node, &who, cl, CLASS_DEVICE, &dev_p);
            assert_eq!(st, status::OK.0);
            let (st, sub) = alloc(&mut node, &who, dev, CLASS_SUBDEVICE, &[0u8; 4]);
            assert_eq!(st, status::OK.0);
            for disp_cls in [0x0073u32, 0xc370, 0xc372] {
                let (st, _) = alloc(&mut node, &who, dev, disp_cls, &[]);
                assert_eq!(
                    st,
                    status::NOT_SUPPORTED.0,
                    "headless GV100 inst {dev_inst} must refuse display class 0x{disp_cls:x}"
                );
            }
            let (st, _) = alloc(&mut node, &who, sub, 0xc371, &[]);
            assert_eq!(
                st,
                status::NOT_SUPPORTED.0,
                "headless GV100 inst {dev_inst} must refuse DispSfUser 0xc371"
            );
            if dev_inst == 1 {
                let f = node.gpus.facts_mut(id1).unwrap();
                f.video = Some(crate::rmapi::memory::VideoRegion {
                    base: 0,
                    last: 0x0fff_ffff,
                });
                let mem_h1 = 0x5501_0001u32;
                let mut heap1 = [0u8; 0xb8];
                heap1[0x00..0x04].copy_from_slice(&cl.to_le_bytes());
                heap1[0x04..0x08].copy_from_slice(&dev.to_le_bytes());
                heap1[0x08..0x0c].copy_from_slice(&2u32.to_le_bytes());
                heap1[0x28..0x2c].copy_from_slice(&1u32.to_le_bytes());
                heap1[0x2c..0x30].copy_from_slice(&mem_h1.to_le_bytes());
                heap1[0x34..0x38].copy_from_slice(&0x0000_4000u32.to_le_bytes());
                heap1[0x58..0x60].copy_from_slice(&0x1_0000u64.to_le_bytes());
                assert_eq!(
                    run_escape(
                        &mut node,
                        &mut os,
                        &mut live_eng,
                        who,
                        escape::RM_VID_HEAP_CONTROL,
                        &mut heap1,
                        &mut [],
                    ),
                    status::OK.0
                );
                let ctx_h1 = 0x5501_0002u32;
                let mut ctx_req1 = [0u8; 0x38];
                ctx_req1[0x00..0x04].copy_from_slice(&cl.to_le_bytes());
                ctx_req1[0x04..0x08].copy_from_slice(&dev.to_le_bytes());
                ctx_req1[0x08..0x0c].copy_from_slice(&ctx_h1.to_le_bytes());
                ctx_req1[0x0c..0x10].copy_from_slice(&2u32.to_le_bytes());
                ctx_req1[0x18..0x1c].copy_from_slice(&mem_h1.to_le_bytes());
                ctx_req1[0x28..0x30].copy_from_slice(&0xffffu64.to_le_bytes());
                assert_eq!(
                    run_escape(
                        &mut node,
                        &mut os,
                        &mut live_eng,
                        who,
                        escape::RM_ALLOC_CONTEXT_DMA2,
                        &mut ctx_req1,
                        &mut [],
                    ),
                    status::OK.0
                );
                assert_eq!(
                    bind_with(&mut node, &mut os, &mut live_eng, h_core, ctx_h1),
                    status::INVALID_OBJECT_HANDLE.0
                );
                assert!(live_eng.disp_bind_calls.is_empty());
            }
        }
    }

    /// Stock `CONVERT_TO_V2` / `ctrlparamAcquire` boundary table (`rmapi_deprecated_control.c`
    /// in 580.178.04 & 620.73.04) across BIOS (max 15), BUS (max 0x34 = 52), and FB (max 0x80 = 128).
    #[test]
    fn v1_info_list_convert_to_v2_bounds_match_stock() {
        use crate::rmapi::gpu::{
            bus_info_v1, bus_info_v2, fb_info_v1_with_usable, v1_info_list_count,
            v1_info_list_nonzero_count, BIOS_INFO_MAX_SIZE, BUS_INFO_MAX_LIST_SIZE, CMD_BIOS_INFO,
            CMD_BUS_INFO, CMD_FB_INFO_V1, FB_INFO_MAX_LIST_SIZE,
        };
        use crate::rmapi::nvml_ctrl;
        use crate::rmapi::status;

        let make_v1 = |count: u32, ptr: u64| -> [u8; 16] {
            let mut p = [0u8; 16];
            p[0..4].copy_from_slice(&count.to_le_bytes());
            p[8..16].copy_from_slice(&ptr.to_le_bytes());
            p
        };

        // Shared `v1_info_list_count` rules: short params, count=0 bypasses null check,
        // count > max returns OUT_OF_RANGE before checking null pointer, null ptr -> INVALID_ARGUMENT.
        assert_eq!(
            v1_info_list_count(&[0u8; 12], &[], 15),
            Err(status::INVALID_PARAM_STRUCT)
        );
        assert_eq!(v1_info_list_count(&make_v1(0, 0), &[], 15), Ok(0));
        assert_eq!(v1_info_list_count(&make_v1(0, 0x1000), &[], 15), Ok(0));
        assert_eq!(
            v1_info_list_count(&make_v1(16, 0), &[], BIOS_INFO_MAX_SIZE),
            Err(status::OUT_OF_RANGE)
        );
        assert_eq!(
            v1_info_list_count(&make_v1(16, 0x1000), &[0u8; 256], BIOS_INFO_MAX_SIZE),
            Err(status::OUT_OF_RANGE)
        );
        assert_eq!(
            v1_info_list_count(&make_v1(1, 0), &[0u8; 8], BIOS_INFO_MAX_SIZE),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(
            v1_info_list_count(&make_v1(2, 0x1000), &[0u8; 8], BIOS_INFO_MAX_SIZE),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(
            v1_info_list_count(&make_v1(15, 0x1000), &[0u8; 120], BIOS_INFO_MAX_SIZE),
            Ok(15)
        );
        assert_eq!(
            v1_info_list_nonzero_count(&make_v1(0, 0), &[], 15),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(
            v1_info_list_nonzero_count(&make_v1(0, 0x1000), &[], 15),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(
            v1_info_list_nonzero_count(&make_v1(15, 0x1000), &[0u8; 120], BIOS_INFO_MAX_SIZE),
            Ok(15)
        );

        // Node::nested_plan caps: BIOS 15, BUS 0x34 (52), FB 0x80 (128).
        let mut top = [0u8; 0x20];
        top[8..12].copy_from_slice(&CMD_BIOS_INFO.to_le_bytes());
        assert!(Node::nested_plan(&top, &make_v1(0, 0x1000)).is_none());
        assert_eq!(
            Node::nested_plan(&top, &make_v1(15, 0x1000)).map(|n| n.len),
            Some(120)
        );
        assert!(Node::nested_plan(&top, &make_v1(16, 0x1000)).is_none());
        assert!(Node::nested_plan(&top, &make_v1(32, 0x1000)).is_none());

        top[8..12].copy_from_slice(&CMD_BUS_INFO.to_le_bytes());
        assert!(Node::nested_plan(&top, &make_v1(0, 0x1000)).is_none());
        assert_eq!(
            Node::nested_plan(&top, &make_v1(BUS_INFO_MAX_LIST_SIZE as u32, 0x1000)).map(|n| n.len),
            Some(BUS_INFO_MAX_LIST_SIZE * 8)
        );
        assert!(
            Node::nested_plan(&top, &make_v1(BUS_INFO_MAX_LIST_SIZE as u32 + 1, 0x1000)).is_none()
        );

        top[8..12].copy_from_slice(&CMD_FB_INFO_V1.to_le_bytes());
        assert_eq!(
            Node::nested_plan(&top, &make_v1(FB_INFO_MAX_LIST_SIZE as u32, 0x1000)).map(|n| n.len),
            Some(FB_INFO_MAX_LIST_SIZE * 8)
        );
        assert!(
            Node::nested_plan(&top, &make_v1(FB_INFO_MAX_LIST_SIZE as u32 + 1, 0x1000)).is_none()
        );

        // Local BIOS v1 handler: 0 -> INVALID_ARGUMENT, 15 -> OK, 16 & 32 -> OUT_OF_RANGE.
        let mut bios_nested = [0u8; 15 * 8];
        assert_eq!(
            nvml_ctrl::bios_info_v1(&make_v1(0, 0), &mut []),
            status::INVALID_ARGUMENT
        );
        assert_eq!(
            nvml_ctrl::bios_info_v1(&make_v1(15, 0x1000), &mut bios_nested),
            status::OK
        );
        assert_eq!(
            nvml_ctrl::bios_info_v1(&make_v1(16, 0x1000), &mut [0u8; 16 * 8]),
            status::OUT_OF_RANGE
        );
        assert_eq!(
            nvml_ctrl::bios_info_v1(&make_v1(32, 0), &mut []),
            status::OUT_OF_RANGE
        );

        // Local BUS v1 & v2 handlers accept the full stock-legal 0x34 (52) entries.
        let mut bus_nested = [0u8; BUS_INFO_MAX_LIST_SIZE * 8];
        assert_eq!(
            bus_info_v1(0x0000_0100, &make_v1(0, 0), &mut []),
            status::INVALID_ARGUMENT
        );
        assert_eq!(
            bus_info_v1(
                0x0000_0100,
                &make_v1(BUS_INFO_MAX_LIST_SIZE as u32, 0x1000),
                &mut bus_nested
            ),
            status::OK
        );
        assert_eq!(
            bus_info_v1(
                0x0000_0100,
                &make_v1(BUS_INFO_MAX_LIST_SIZE as u32 + 1, 0x1000),
                &mut [0u8; (BUS_INFO_MAX_LIST_SIZE + 1) * 8]
            ),
            status::OUT_OF_RANGE
        );

        let mut bus_v2 = [0u8; 420];
        bus_v2[0..4].copy_from_slice(&(BUS_INFO_MAX_LIST_SIZE as u32).to_le_bytes());
        assert_eq!(bus_info_v2(0x0000_0100, &mut bus_v2), status::OK);
        bus_v2[0..4].copy_from_slice(&(BUS_INFO_MAX_LIST_SIZE as u32 + 1).to_le_bytes());
        assert_eq!(
            bus_info_v2(0x0000_0100, &mut bus_v2),
            status::INVALID_ARGUMENT
        );

        // Local FB v1 handler: 0 -> INVALID_ARGUMENT, 0x80 -> OK, 0x81 -> OUT_OF_RANGE.
        let bars = PciBars {
            bar0: 0,
            bar0_size: 16 << 20,
            bar1: 0,
            bar1_size: 16 << 30,
            bar2: 0,
            bar2_size: 32 << 20,
        };
        let mut fb_nested = [0u8; FB_INFO_MAX_LIST_SIZE * 8];
        for i in 0..FB_INFO_MAX_LIST_SIZE {
            fb_nested[8 * i..8 * i + 4].copy_from_slice(&0x05u32.to_le_bytes());
        }
        assert_eq!(
            fb_info_v1_with_usable(&bars, 0, 0, &make_v1(0, 0), &mut []),
            status::INVALID_ARGUMENT
        );
        assert_eq!(
            fb_info_v1_with_usable(
                &bars,
                0,
                0,
                &make_v1(FB_INFO_MAX_LIST_SIZE as u32, 0x1000),
                &mut fb_nested
            ),
            status::OK
        );
        assert_eq!(
            fb_info_v1_with_usable(
                &bars,
                0,
                0,
                &make_v1(FB_INFO_MAX_LIST_SIZE as u32 + 1, 0x1000),
                &mut [0u8; (FB_INFO_MAX_LIST_SIZE + 1) * 8]
            ),
            status::OUT_OF_RANGE
        );
        assert_eq!(
            fb_info_v1_with_usable(&bars, 0, 0, &make_v1(1, 0), &mut fb_nested),
            status::INVALID_ARGUMENT
        );
    }
}

/// GPC and MCLK answers of `0x2080a026` for the virtual P-states in `vps`, on a board with
/// the given `PMC_BOOT_0`, PCI device and parsed VBIOS clocks, before any live reading.
fn maxwell_vp_clocks(
    boot0: u32,
    device_id: u16,
    clocks: super::nvml_ctrl::VbiosP0Clocks,
    vps: &[u32],
) -> Vec<(u32, u32)> {
    let mut node = Box::new(Node::new());
    let mut g = v100(0);
    g.card.pci_info.device_id = device_id;
    let mut facts = GpuFacts::new(boot0, (u32::from(device_id) << 16) | 0x10de, 0, 0xa2);
    facts.vbios_clocks = Some(clocks);
    g.facts = Some(facts);
    let gpu_id = g.card.gpu_id;
    node.gpus.add(g).unwrap();
    node.gpu_open(0).unwrap();
    assert!(!node.gpus.facts(gpu_id).unwrap().live_mclk_observed);

    let who = caller(0, true, 1);
    let client = root(&mut node, &who);
    let block = device_block(client);
    let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
    assert_eq!(st, 0);
    let (st, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(st, 0);

    let run_ctrl = |node: &mut Node, cmd: u32, params: &mut Vec<u8>| -> u32 {
        let mut req = [0u8; 32];
        req[0..4].copy_from_slice(&client.to_le_bytes());
        req[4..8].copy_from_slice(&subdevice.to_le_bytes());
        req[8..12].copy_from_slice(&cmd.to_le_bytes());
        req[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
        req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let (rc, top) = escape_call(node, &call, &req, params);
        assert_eq!(rc, 0);
        word(&top, 28)
    };
    let mut query_vp = |vp_id: u32| -> (u32, u32) {
        let node = &mut *node;
        let mut buf = std::vec![0u8; 532];
        buf[0..4].copy_from_slice(&vp_id.to_le_bytes());
        buf[16..20].copy_from_slice(&2u32.to_le_bytes());
        buf[20..24].copy_from_slice(&0x0000_0001u32.to_le_bytes()); // GPCCLK
        buf[36..40].copy_from_slice(&0x0000_0010u32.to_le_bytes()); // MCLK
        assert_eq!(
            run_ctrl(node, CMD_PERF_GET_VIRTUAL_PSTATE_INFO, &mut buf),
            status::OK.0
        );
        (
            u32::from_le_bytes(buf[28..32].try_into().unwrap()),
            u32::from_le_bytes(buf[44..48].try_into().unwrap()),
        )
    };

    vps.iter().map(|&vp| query_vp(vp)).collect()
}

/// A Maxwell P-state 4.0 P0 memory clock is the MCLK answer on GM10x for every virtual
/// P-state, before any live reading, as stock reports it (`MEMORY_CLOCK_RATE`; #1251, #1279):
/// Tesla M10 2600000 kHz (was 1752000), GTX 750 Ti 2700000 kHz, GTX 850M 900000 kHz. The
/// graphics clocks that the table does not give keep the GM10x defaults.
#[test]
fn maxwell_pstate40_p0_mclk_is_reported_on_gm10x() {
    let vps = [0x0000_0400, 0x0000_0800, 0x0001_0000];
    for (device_id, p0_mclk_khz) in [
        (0x13bdu16, 2_600_000u32),
        (0x1380, 2_700_000),
        (0x1391, 900_000),
    ] {
        let clocks = super::nvml_ctrl::VbiosP0Clocks {
            base_gpc_khz: 0,
            boost_gpc_khz: 0,
            cuda_max_gpc_khz: 0,
            p0_mclk_khz,
        };
        assert_eq!(
            maxwell_vp_clocks(0x1170_00a1, device_id, clocks, &vps),
            [
                (1_215_000, p0_mclk_khz),
                (1_126_500, p0_mclk_khz),
                (1_215_000, p0_mclk_khz)
            ]
        );
    }
}

/// GM20x uses the same VBIOS P-state Table 4.0 clock domain 3 MCLK path (`_nv058431rm` ->
/// `_nv050458rm` -> `_nv050425rm`) and reports its P0 memory clock (e.g., 3,505,000 kHz on
/// MSI GeForce GTX 980 Ti, GM200, VBIOS 84.00.36.00.07).
#[test]
fn maxwell_pstate40_p0_mclk_is_reported_on_gm20x() {
    let clocks = super::nvml_ctrl::VbiosP0Clocks {
        base_gpc_khz: 0,
        boost_gpc_khz: 0,
        cuda_max_gpc_khz: 0,
        p0_mclk_khz: 3_505_000,
    };
    for (boot0, device_id) in [(0x1200_80a1u32, 0x17c8u16), (0x1240_00a1, 0x13c2)] {
        let got = maxwell_vp_clocks(boot0, device_id, clocks, &[0x0000_0400, 0x0001_0000]);
        assert!(got.iter().all(|&(_, mclk)| mclk == 3_505_000), "{got:?}");
    }
}

/// `0x20801227` on a GM107 returns the table stock 580.196.11 answers on a GTX 850M [O], not the
/// GV100 one.
#[test]
fn gm107_graphics_caps_match_stock() {
    let mut node = Box::new(Node::new());
    let mut g = v100(0);
    g.card.pci_info.device_id = 0x1391;
    let mut facts = GpuFacts::new(0x1170_00a2, 0x1391_10de, 0x178d_1043, 0xa2);
    facts.gr_fs = Some(GrFloorsweeping {
        gpc_mask: 0b1,
        tpc_masks: [0b11111, 0, 0, 0, 0, 0, 0, 0],
    });
    g.facts = Some(facts);
    node.gpus.add(g).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, false, 1);
    let owner = root(&mut node, &who);
    let (rc, device) = alloc(&mut node, &who, owner, CLASS_DEVICE, &device_block(owner));
    assert_eq!(rc, 0);
    let (rc, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(rc, 0);

    let mut req = [0u8; 32];
    req[0..4].copy_from_slice(&owner.to_le_bytes());
    req[4..8].copy_from_slice(&subdevice.to_le_bytes());
    req[8..12].copy_from_slice(&CMD_GR_CAPS_V2.to_le_bytes());
    req[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
    req[24..28].copy_from_slice(&48u32.to_le_bytes());
    let call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    let mut params = std::vec![0u8; 48];
    let (rc, top) = escape_call(&mut node, &call, &req, &mut params);
    assert_eq!((rc, word(&top, 28)), (0, 0));
    assert_eq!(
        &params[..23],
        &hex("b0620000000000010000001000080010100000001c8000")[..]
    );
    assert_eq!(params[0x28], 1);
}

/// A device and subdevice on a pre-GSP GPU with `boot0` and a GR floorsweeping record.
fn pre_gsp_caps_node(boot0: u32, pci_id: u32) -> (Box<Node>, Call, u32, u32, u32) {
    let mut node = Box::new(Node::new());
    let mut g = v100(0);
    g.card.pci_info.device_id = (pci_id >> 16) as u16;
    let mut facts = GpuFacts::new(boot0, pci_id, 0, boot0 as u8);
    facts.gr_fs = Some(GrFloorsweeping {
        gpc_mask: 0b11,
        tpc_masks: [0b11111, 0b1111, 0, 0, 0, 0, 0, 0],
    });
    g.facts = Some(facts);
    node.gpus.add(g).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, false, 1);
    let owner = root(&mut node, &who);
    let (rc, device) = alloc(&mut node, &who, owner, CLASS_DEVICE, &device_block(owner));
    assert_eq!(rc, 0);
    let (rc, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(rc, 0);
    let call = Call {
        caller: who,
        escape: escape::RM_CONTROL,
        control_node: true,
    };
    (node, call, owner, device, subdevice)
}

/// GR_GET_CAPS on a GTX 1060 3GB (GP106, 10de:1c02) in all three layouts, against stock 580.196.07
/// on that card [O]. Before, `0x801102` was INVALID_ARGUMENT (the NVIDIA Vulkan ICD then fails
/// `vkCreateInstance`), `0x801109` gave unrelated bytes and `0x20801227` the GV100 table.
#[test]
fn gp106_graphics_caps_match_stock_in_all_three_layouts() {
    let stock = hex("b062000000000001000000100108001010000000048300");
    let (mut node, call, owner, device, subdevice) = pre_gsp_caps_node(0x1360_00a1, 0x1c02_10de);
    let mut engine = super::channel::NoEngine;
    let mut query = |object, cmd, params: &mut [u8], nested: &mut [u8]| {
        capability_control(
            &mut node,
            &mut engine,
            &call,
            [owner, object],
            cmd,
            params,
            nested,
        )
    };

    let mut legacy = [0; 16];
    legacy[..4].copy_from_slice(&23u32.to_le_bytes());
    legacy[8..].copy_from_slice(&0x2000u64.to_le_bytes());
    let mut table = [0xa5; 23];
    assert_eq!(
        query(device, 0x80_1102, &mut legacy, &mut table),
        status::OK.0
    );
    assert_eq!(&table[..], &stock[..]);
    // Stock: capsTblSize other than 23, or a null table, is INVALID_ARGUMENT.
    legacy[0] = 22;
    assert_eq!(
        query(device, 0x80_1102, &mut legacy, &mut table),
        status::INVALID_ARGUMENT.0
    );
    legacy[0] = 23;
    legacy[8..].fill(0);
    assert_eq!(
        query(device, 0x80_1102, &mut legacy, &mut table),
        status::INVALID_ARGUMENT.0
    );

    // Stock answers for an already populated table filled with 0x00, 0xff, 0x55 and 0xaa.
    let merged = [
        (0x00, "0000000000000000000000100000000010000000000300"),
        (0xff, "fbf3ffffffffbfbfffffffffff7ffffffffffeeffff7ff"),
        (0x55, "5151555555551515555555555555555555555445555755"),
        (0xaa, "aaa2aaaaaaaaaaaaaaaaaabaaa2aaaaabaaaaaaaaaa3aa"),
    ];
    for cmd in [0x80_1109, CMD_GR_CAPS_V2] {
        let object = if cmd == CMD_GR_CAPS_V2 {
            subdevice
        } else {
            device
        };
        let mut inline = [0u8; 48];
        assert_eq!(query(object, cmd, &mut inline, &mut []), status::OK.0);
        assert_eq!(&inline[..23], &stock[..]);
        assert_eq!(inline[0x28], 1);
        assert!(inline[23..0x28]
            .iter()
            .chain(&inline[0x29..])
            .all(|&b| b == 0));
        for (fill, expected) in merged {
            let mut populated = [0u8; 48];
            populated[..23].fill(fill);
            populated[0x28] = 1;
            assert_eq!(query(object, cmd, &mut populated, &mut []), status::OK.0);
            assert_eq!(
                &populated[..23],
                &hex(expected)[..],
                "{cmd:#x} fill {fill:#x}"
            );
            assert_eq!(populated[0x28], 1);
        }
    }
}

/// The Maxwell/Pascal chips not checked on a card: tables derived from the stock 580.196.07 caps
/// builder and property initializers [A] (see `pre_gsp_gr_caps`), not observed.
#[test]
fn maxwell_pascal_graphics_caps_follow_the_chip_properties() {
    for (boot0, pci_id, expected) in [
        (
            0x1180_00a2u32,
            0x1347_10deu32,
            "b0620000000000010000001000080010100000001c8000",
        ),
        (
            0x1200_00a1,
            0x17c8_10de,
            "b062000000000001000000100108001010000000058000",
        ),
        (
            0x1240_00a1,
            0x13c2_10de,
            "b062000000000001000000100108001010000000058000",
        ),
        (
            0x1260_00a1,
            0x1401_10de,
            "b062000000000001000000100108001010000000058000",
        ),
        (
            0x1300_00a1,
            0x15f8_10de,
            "b062000000000001000000100108001010000000e48000",
        ),
        (
            0x1320_00a1,
            0x1b06_10de,
            "b062000000000001000000100108001010000000048300",
        ),
        (
            0x1340_00a1,
            0x1b80_10de,
            "b062000000000001000000100108001010000000048300",
        ),
        (
            0x1370_00a1,
            0x1c82_10de,
            "b062000000000001000000100108001010000000048200",
        ),
        (
            0x1380_00a1,
            0x1d01_10de,
            "b062000000000001000000100108001010000000048200",
        ),
    ] {
        let (mut node, call, owner, device, _) = pre_gsp_caps_node(boot0, pci_id);
        let mut engine = super::channel::NoEngine;
        let mut inline = [0u8; 48];
        let rc = capability_control(
            &mut node,
            &mut engine,
            &call,
            [owner, device],
            0x80_1109,
            &mut inline,
            &mut [],
        );
        assert_eq!(rc, status::OK.0);
        assert_eq!(&inline[..23], &hex(expected)[..], "{boot0:#x}");
    }
}

/// Pre-GSP `0x2080_1802` / `0x2080_1823` delegate PCIe link capability and control/status indices
/// to `cpu_rm_info::bus_info` whenever `GpuFacts::pcie_link_caps` is populated, so cards in
/// Gen 1/2 or x8 slots report their real physical link instead of hardcoded Gen 3 x16.
#[test]
fn pre_gsp_bus_info_uses_live_pcie_link_caps() {
    let caps = crate::gpu::cpu_rm_info::LinkCaps {
        gpu: 0x0045_4103,              // Device Max Gen 3 x16
        root: 0x0041_2083,             // Host Max Gen 3 x8
        gpu_ctrl_status: 0x1081_0040,  // Current Gen 1 x8
        root_ctrl_status: 0x1081_0040, // Root Current Gen 1 x8
    };
    let mut sub = Gp100Subdevice::with_chip(0x1200_80a1, 0x17c8_10de);
    sub.facts().pcie_link_caps = Some(caps);

    let indices: [(u32, u32); 11] = [
        (0x03, caps.gpu),
        (0x04, caps.root),
        (0x05, caps.gpu),
        (0x06, caps.root),
        (0x07, caps.gpu_ctrl_status),
        (0x08, caps.root_ctrl_status),
        (0x09, caps.gpu_ctrl_status),
        (0x0a, caps.root_ctrl_status),
        (0x16, caps.gpu),
        (0x17, caps.gpu_ctrl_status),
        (0x2d, 0x0020_2000), // Max Gen3 (2), Current Gen1 (0), Cap Max Gen3 (2)
    ];
    let mut p = std::vec![0u8; 420];
    p[0..4].copy_from_slice(&(indices.len() as u32).to_le_bytes());
    for (i, &(idx, _)) in indices.iter().enumerate() {
        p[4 + 8 * i..8 + 8 * i].copy_from_slice(&idx.to_le_bytes());
    }
    assert_eq!(sub.control(CMD_BUS_INFO_V2, &mut p), 0);
    for (i, &(idx, want)) in indices.iter().enumerate() {
        assert_eq!(word(&p, 8 + 8 * i), want, "bus_info_v2 idx {idx:#x}");
    }

    // PCIEGENCLK (0x0020_0000) reports the live PCIe generation (1) instead of hardcoded Gen3.
    let mut clk = std::vec![0u8; 1544];
    clk[4..8].copy_from_slice(&1u32.to_le_bytes());
    clk[12..16].copy_from_slice(&0x0020_0000u32.to_le_bytes());
    assert_eq!(sub.control(CMD_CLK_GET_INFO_V2, &mut clk), 0);
    assert_eq!(word(&clk, 16), 1);
    assert_eq!(word(&clk, 20), 1);
    assert_eq!(word(&clk, 28), 1);
}

/// `0x20809004` (`CMD_CLK_GET_INFO_V2`) writes the domain frequency to actualFreq (+0x08),
/// targetFreq (+0x0c), and resultFreq (+0x14), matching `_nv057542rm` (`0x188eb0..0x188ebb`)
/// so pre-Volta NVML `(targetFreq * resultFreq) / actualFreq` does not collapse to 0 MHz.
#[test]
fn clk_get_info_v2_populates_result_freq_for_all_domains() {
    let mut sub = Gp100Subdevice::with_chip(0x1200_80a1, 0x17c8_10de);
    {
        let facts = sub.facts();
        facts.live_gpc_khz = 1_126_500;
        facts.live_xbar_khz = 1_080_000;
        facts.live_sys_khz = 1_080_000;
        facts.live_mclk_khz = 405_000;
        facts.live_nvd_khz = 540_000;
    }
    let domains: [(u32, u32); 6] = [
        (0x0000_0001, 1_126_500),
        (0x0000_0002, 1_080_000),
        (0x0000_0004, 1_080_000),
        (0x0000_0010, 405_000),
        (0x0000_0020, 0x0008_b678),
        (0x0010_0000, 540_000),
    ];
    let mut p = std::vec![0u8; 1544];
    p[4] = domains.len() as u8;
    for (i, &(dom, _)) in domains.iter().enumerate() {
        p[12 + 48 * i..16 + 48 * i].copy_from_slice(&dom.to_le_bytes());
    }
    assert_eq!(sub.control(CMD_CLK_GET_INFO_V2, &mut p), 0);
    for (i, &(dom, want)) in domains.iter().enumerate() {
        let base = 8 + 48 * i;
        assert_eq!(word(&p, base + 0x08), want, "actualFreq dom {dom:#x}");
        assert_eq!(word(&p, base + 0x0c), want, "targetFreq dom {dom:#x}");
        assert_eq!(word(&p, base + 0x14), want, "resultFreq dom {dom:#x}");
    }

    // GP100 doubled domains (GPC2CLK / SYS2CLK) also populate resultFreq (+0x14).
    let mut p100 = Gp100Subdevice::new();
    {
        let facts = p100.facts();
        facts.live_gpc_khz = 1_189_500;
        facts.live_sys_khz = 1_075_000;
    }
    let mut p2 = std::vec![0u8; 1544];
    p2[4] = 2;
    p2[12..16].copy_from_slice(&0x1000u32.to_le_bytes());
    p2[60..64].copy_from_slice(&0x8000u32.to_le_bytes());
    assert_eq!(p100.control(CMD_CLK_GET_INFO_V2, &mut p2), 0);
    assert_eq!(word(&p2, 8 + 0x14), 2_379_000);
    assert_eq!(word(&p2, 56 + 0x14), 2_150_000);
}

/// Pins `Node`'s native answer to `0x0080_180d` (OK, caps byte 0x19) on an AD106-shaped device under the 580 tables and
/// each GMCAPI profile. It does NOT cover routing: that `gsp_route::pre` no longer forwards the control to GSP-RM is
/// pinned only by the `gsp_host_side_control` membership assert in `server_tests.rs` (kernel/ is compiled-only here).
#[test]
fn node_answers_dma_get_caps_0x19_under_every_abi_table() {
    use crate::rmapi::channel::NoEngine;
    use crate::rmapi::memory::NoOs;

    let mut selections: Vec<Option<&'static crate::profile::DriverProfile>> = std::vec![None];
    selections.extend(crate::profile::PROFILES.iter().copied().map(Some));
    for (which, selection) in selections.into_iter().enumerate() {
        crate::profile::set_thread_override(Some(selection));
        let mut node = Box::new(Node::new());
        let mut gpu = v100(0);
        // AD106 PMC_BOOT_0 (arch 0x19, impl 6), device id 0x28a0
        gpu.facts = Some(GpuFacts::new(0x1960_00a1, 0x28a0_10de, 0x1249_10de, 0xa1));
        node.gpus.add(gpu).unwrap();
        node.gpu_open(0).unwrap();
        let c1 = caller(1, false, 1);
        let client = root(&mut node, &c1);

        let mut dev_req = [0u8; 0x30];
        dev_req[0..4].copy_from_slice(&client.to_le_bytes());
        dev_req[4..8].copy_from_slice(&client.to_le_bytes());
        dev_req[12..16].copy_from_slice(&CLASS_DEVICE.to_le_bytes());
        dev_req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut dev_params = device_block(client).to_vec();
        let (rc, reply) = escape_call(
            &mut node,
            &Call {
                caller: c1,
                escape: escape::RM_ALLOC,
                control_node: true,
            },
            &dev_req,
            &mut dev_params,
        );
        assert_eq!(
            (rc, word(&reply, 40)),
            (0, status::OK.0),
            "profile slot {which}"
        );
        let dev = word(&reply, 8);

        let mut p = [0u8; 12];
        p[0..4].copy_from_slice(&8u32.to_le_bytes());
        let mut top = [0u8; 32];
        top[0..4].copy_from_slice(&client.to_le_bytes());
        top[4..8].copy_from_slice(&dev.to_le_bytes());
        top[8..12].copy_from_slice(&0x0080_180du32.to_le_bytes());
        top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        top[24..28].copy_from_slice(&12u32.to_le_bytes());
        let mut writes = UserWrites::new();
        let rc = node.execute_full(
            &mut NoOs,
            &mut NoEngine,
            &Call {
                caller: c1,
                escape: escape::RM_CONTROL,
                control_node: true,
            },
            &mut top,
            &mut p,
            &mut [],
            &mut writes,
        );
        assert_eq!(
            (rc, word(&top, 28)),
            (0, status::OK.0),
            "profile slot {which}"
        );
        assert_eq!(p[4], 0x19, "profile slot {which}");
        assert_eq!(&p[5..12], &[0u8; 7], "profile slot {which}");
    }
    crate::profile::set_thread_override(None);
}

/// Legacy `ga10x_gsp=0` path: a forwarded device/subdevice lives only in `classes` (`on_gsp_legacy_object_alloc`).
/// The host-side controls, no longer forwarded, must resolve it (not `OBJECT_NOT_FOUND`) and answer natively.
#[test]
fn host_side_control_resolves_a_classes_only_device_and_subdevice() {
    use crate::rmapi::channel::NoEngine;
    use crate::rmapi::memory::NoOs;

    let mut node = Box::new(Node::new());
    let mut gpu = v100(0);
    gpu.facts = Some(GpuFacts::new(0x1960_00a1, 0x28a0_10de, 0x1249_10de, 0xa1));
    node.gpus.add(gpu).unwrap();
    node.gpu_open(0).unwrap();
    let c1 = caller(1, false, 1);
    let client = root(&mut node, &c1);
    let (dev, sub) = (0x0080_00a1u32, 0x2080_00a1u32);
    for (handle, parent, kind) in [(dev, client, Kind::Device), (sub, dev, Kind::Subdevice)] {
        node.classes
            .insert_entry(crate::rmapi::gpu::Entry {
                client,
                handle,
                parent,
                kind,
                gpu_id: 0xb300,
                instance: 0,
                cache_instance: None,
                watchdog: Default::default(),
                va_mode: 0,
                va_plain: false,
                default_va_geometry: false,
                dma_offset: 0,
                dma_limit: 0,
                default_pdb: None,
                default_space_id: 0,
                ctxdma_flags: 0,
                ctxdma_offset: 0,
                ctxdma_limit: 0,
                is_notifier: false,
                resource_locks: [0; 3],
            })
            .unwrap();
    }
    let mut run = |object: u32, cmd: u32, size: usize| {
        let mut p = [0u8; 4096];
        p[0..4].copy_from_slice(&8u32.to_le_bytes());
        let mut top = [0u8; 32];
        top[0..4].copy_from_slice(&client.to_le_bytes());
        top[4..8].copy_from_slice(&object.to_le_bytes());
        top[8..12].copy_from_slice(&cmd.to_le_bytes());
        top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        top[24..28].copy_from_slice(&(size as u32).to_le_bytes());
        let mut writes = UserWrites::new();
        let rc = node.execute_full(
            &mut NoOs,
            &mut NoEngine,
            &Call {
                caller: c1,
                escape: escape::RM_CONTROL,
                control_node: true,
            },
            &mut top,
            &mut p[..size],
            &mut [],
            &mut writes,
        );
        assert_eq!(rc, 0);
        (word(&top, 28), p)
    };
    let (st, p) = run(dev, 0x0080_180d, 12);
    assert_eq!((st, p[4]), (status::OK.0, 0x19));
    // the others: only the target lookup is under test, on every host-side control
    for cmd in crate::rmapi::server::GSP_HOST_SIDE_CONTROLS {
        let size = crate::rmapi::server::control_info(cmd).unwrap().param_size as usize;
        let target = if cmd >> 16 == 0x2080 { sub } else { dev };
        assert_ne!(
            run(target, cmd, size).0,
            status::OBJECT_NOT_FOUND.0,
            "{cmd:#x}"
        );
    }
}

/// `_nv005860rm`'s Turing+ ChipHal indexes (and the open RM's `bDmaEnforce32BitPointer` set, 580 and 615) all
/// answer 0x19, so the default chip index the GSP path uses is the same answer for every one of them.
#[test]
fn dma_get_caps_is_0x19_for_every_turing_plus_chip_index() {
    use crate::rmapi::ctrl_ext;
    for idx in (37..=47)
        .chain(52..=56)
        .chain(60..=63)
        .chain(65..=66)
        .chain(69..=75)
    {
        assert_eq!(ctrl_ext::dma_caps(idx), 0x19, "{idx}");
    }
    assert_eq!(
        ctrl_ext::dma_caps(ctrl_ext::DMA_CAPS_DEFAULT_CHIP_INDEX),
        0x19
    );
}
