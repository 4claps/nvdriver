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
    let client: u32 = 0xc1d0_0000;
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
            CeState::Unknown => panic!("copy-engine state unknown"),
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
fn rm_control_watchdog_perf_util_and_gpu_cache_info() {
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, false, 1);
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
    assert_eq!(b1[0], 0);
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

    // GP102 (Tesla P40, #177): PCE 0..4 valid, PCE 4..9 0xbadf10xx -> 2 shared GRCE + 2 async CE.
    let mut p40_regs = bad;
    p40_regs[0] = 2;
    p40_regs[1] = 3;
    p40_regs[2] = 0xf;
    p40_regs[3] = 0xf;
    p40_regs[9] = (1 << 30) | 2;
    p40_regs[10] = (1 << 30) | 3;
    let p40_map = CeMapping::from_registers_for_arch([0x130, 2, 0xa1], &p40_regs).unwrap();
    assert_eq!(
        ce_all_caps_for_arch([0x130, 2, 0xa1], 0, &p40_map, &mut params),
        status::OK
    );
    assert_eq!(params[0x80], 0x0f);
    assert_eq!(u16::from_le_bytes([params[0], params[1]]), 0x01e3);
    assert_eq!(u16::from_le_bytes([params[2], params[3]]), 0x01e3);
    assert_eq!(u16::from_le_bytes([params[4], params[5]]), 0x03e4);
    assert_eq!(u16::from_le_bytes([params[6], params[7]]), 0x03e8);

    // GP100 with active NVLink exposes CE0..CE5 (present=0x3f).
    let p100_map = CeMapping::from_registers_for_arch([0x130, 0, 0xa1], &bad).unwrap();
    assert_eq!(
        ce_all_caps_for_arch([0x130, 0, 0xa1], 0x0f, &p100_map, &mut params),
        status::OK
    );
    assert_eq!(params[0x80], 0x3f);
    assert_eq!(u16::from_le_bytes([params[8], params[9]]), 0x03f0);
    assert_eq!(u16::from_le_bytes([params[10], params[11]]), 0x03f0);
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

    // 0x20801303 BAR1 + CC protected memory indices
    let mut fb = [0u8; 1028];
    fb[0..4].copy_from_slice(&3u32.to_le_bytes());
    fb[4..8].copy_from_slice(&5u32.to_le_bytes()); // BAR1_SIZE
    fb[12..16].copy_from_slice(&6u32.to_le_bytes()); // BAR1_AVAIL_SIZE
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
    let mut objv = [b'E', b'C', b'C', 0, 0];
    assert_eq!(nvml_ctrl::gpu_inforom_object_version(&mut objv), status::OK);
    assert_eq!((objv[3], objv[4]), (5, 0));
    let mut pwrv = [b'P', b'W', b'R', 0, 0];
    assert_eq!(
        nvml_ctrl::gpu_inforom_object_version(&mut pwrv),
        status::OBJECT_NOT_FOUND
    );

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

#[test]
fn ctrl_ext_rea_handlers_match_580_oracle() {
    use super::ctrl_ext;

    // 1. Device controls (0x0080xxxx)
    let mut bif = [0xAAu8; 12];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_BIF_GET_DMA_BASE_SYSMEM_ADDR, &mut bif),
        Some(status::OK)
    );
    assert_eq!(bif, [0u8; 12]);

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

    // 1. 0x2080b400 aggregate DRAM SBE/DBE counts
    let mut agg = [0xffu8; 1440];
    assert_eq!(
        nvml_ctrl::ecc_aggregate_error_counts_with_dram(true, 11, 2, &mut agg),
        status::OK
    );
    assert_eq!(word(&agg, 0x000), 0x3);
    assert_eq!(word(&agg, 0x008), 11);
    assert_eq!(word(&agg, 0x010), 2);

    // 2. 0x2080b402 detailed per-partition DRAM SBE/DBE counts
    let mut per_sbe = [0u16; 16];
    let mut per_dbe = [0u16; 16];
    per_sbe[3] = 7;
    per_dbe[3] = 1;
    let mut det = [0u8; 56];
    det[4..8].copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(
        nvml_ctrl::ecc_detailed_error_counts_with_dram(true, &per_sbe, &per_dbe, &mut det),
        status::OK
    );
    assert_eq!(word(&det, 0x10), 0x3);
    assert_eq!(word(&det, 0x18), 7);
    assert_eq!(word(&det, 0x20), 1);

    // 3. 0xc3e10101 `_nv029277rm` exact 1552-byte layout (zero-filled, no caller leak)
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
    assert_eq!(word(&fb, part3_off), 7);
    assert_eq!(word(&fb, part3_off + 8), 1);
    assert_eq!(word(&fb, 16), 0); // L2 slot zeroed, not 0xAAAAAAAA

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
    assert_eq!(gpu_short_name_string(0x1400_00a1, &mut s), status::OK);
    assert_eq!(&s[..9], b"GV100GL-A");
    assert_eq!(gpu_short_name_string(0x1720_00a1, &mut s), status::OK);
    assert_eq!(&s[..5], b"GA10x");
    assert_eq!(gpu_short_name_string(0x1920_00a1, &mut s), status::OK);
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

    // 6. Legacy escapes 0x32, 0x33, 0x37, 0x38, 0x39, 0x54, 0x59 return NOT_SUPPORTED at exact status_offset.
    for &(esc, sz, ctl_node, st_off) in &[
        (escape::RM_CONFIG_GET, 0x14usize, false, 0x10usize),
        (escape::RM_CONFIG_SET, 0x18, false, 0x14),
        (escape::RM_CONFIG_GET_EX, 0x20, false, 0x18),
        (escape::RM_CONFIG_SET_EX, 0x20, false, 0x18),
        (escape::RM_I2C_ACCESS, 0x20, false, 0x18),
        (escape::RM_ALLOC_CONTEXT_DMA2, 0x38, true, 0x30),
        (escape::RM_BIND_CONTEXT_DMA, 0x10, true, 0x0c),
    ] {
        let mut req = std::vec![0u8; sz];
        req[0..4].copy_from_slice(&client.to_le_bytes());
        let c = Call {
            caller: caller(0x7001, false, 1),
            escape: esc,
            control_node: ctl_node,
        };
        let (rc, top) = escape_call(&mut node, &c, &req, &mut Vec::new());
        assert_eq!(
            (esc, rc, word(&top, st_off)),
            (esc, 0, status::NOT_SUPPORTED.0)
        );
    }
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

    // 2. 3-tier VRAM sizing: Maxwell (0x10f20c), Pascal/Volta/Turing (0x100ce0), Ampere+ (0x1183a4).
    assert_eq!(
        read_vram_bytes_for_family(ArchFamily::Maxwell2, |r| {
            (r == 0x10_f20c).then_some(8192)
        }),
        Some(8u64 << 30)
    );
    // GM107 (Tesla M10 die): two FBPs of 4096 MB each, per the stock trace.
    assert_eq!(
        read_vram_bytes_for_family(ArchFamily::Maxwell1, |r| match r {
            0x2_2438 => Some(2),
            0x11_020c | 0x11_120c => Some(0x1000),
            0x10_f20c => Some(0x1000),
            _ => None,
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

    // All 10 R620 resized controls match both 580 and 620 sizes cleanly.
    for &(cmd, r620_sz) in &[
        (0x0073_010cu32, 20u32),
        (0x2080_0102, 588),
        (0x2080_0110, 68),
        (0x2080_019f, 688),
        (0x2080_121b, 10_264),
        (0x2080_3002, 27_704),
        (0x2080_852e, 1_432),
        (0x2080_a612, 54_352),
        (0x2080_a618, 20_512),
        (0x2081_0108, 1_376),
    ] {
        assert_eq!(r620_resized_control(cmd), Some(r620_sz));
        assert!(control_size_matches(cmd, r620_sz));
    }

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
            va_mode: 0,
            va_plain: false,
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
            va_mode: 0,
            va_plain: false,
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
}

#[test]
fn fb_info_v2_client_heap_answers_from_the_region() {
    // GM107 die: client heap [1 MiB, 7.5 GiB), 7,000 MiB allocated in it.
    let region = crate::rmapi::memory::Extent {
        base: 0x10_0000,
        last: 0x1_dfff_ffff,
    };
    let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    let mut fb = [0u8; 1028];
    for (at, v) in [
        (0usize, 3u32),
        (4, 0x9),
        (12, 0x16),
        (20, 0x8),
        (24, 0x80_0000),
    ] {
        fb[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    fb_info_v2_client_heap(region, 7000 << 20, &mut fb);
    let heap = 0x1_e000_0000u64 - 0x10_0000;
    assert_eq!(word(&fb, 8), (heap >> 10) as u32);
    assert_eq!(word(&fb, 16), ((heap - (7000u64 << 20)) >> 10) as u32);
    assert_eq!(word(&fb, 24), 0x80_0000); // RAM_SIZE is left alone
}

#[test]
fn fb_info_v2_gm10x_answers_like_stock_m10() {
    // Stock 580.196 on a Tesla M10 die, indices 0x00..=0x40 (scripts/fbinfo_probe.py,
    // 2026-12-05, same on all four dies). Heap, free and BAR1 availability are this die's.
    const STOCK: [u32; 0x41] = [
        0, 0, 32768, 0, 2, 262144, 131072, 8388608, 8388608, 8315584, 8315584, 128, 7, 8, 1, 0, 0,
        0, 8315584, 0, 3, 1024, 8315584, 0, 0, 2, 3, 2097152, 6, 261120, 0, 260992, 8388480, 0, 2,
        8, 0, 0, 0, 0, 0, 268435456, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 4294967295,
        0, 0, 0, 0, 0,
    ];
    let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    let bars = PciBars {
        bar0: 0,
        bar0_size: 16 << 20,
        bar1: 0,
        bar1_size: 256 << 20,
        bar2: 0,
        bar2_size: 32 << 20,
    };
    let heap = Gm10xHeapKib {
        size: 8_315_584,
        free: 8_315_584,
        largest_free: 8_315_584,
    };
    let mut fb = [0u8; 1028];
    fb[0..4].copy_from_slice(&0x41u32.to_le_bytes());
    for i in 0..0x41usize {
        fb[4 + 8 * i..8 + 8 * i].copy_from_slice(&(i as u32).to_le_bytes());
    }
    assert_eq!(
        fb_info_v2_gm10x(&bars, 8 << 20, heap, &mut fb),
        nv_rs_abi::NvStatus(0)
    );
    for (i, &stock) in STOCK.iter().enumerate() {
        let ours = word(&fb, 8 + 8 * i);
        match i {
            // BAR1 left after this driver's own mappings, not stock's.
            0x1d | 0x1f => assert_eq!(ours, (256 << 10) - 2048, "index {i:#x}"),
            0x13 => assert_eq!(ours, 0, "index {i:#x}"),
            _ => assert_eq!(ours, stock, "index {i:#x}"),
        }
    }
    let mut one = [0u8; 1028];
    one[0..4].copy_from_slice(&1u32.to_le_bytes());
    one[4..8].copy_from_slice(&0x41u32.to_le_bytes());
    assert_ne!(
        fb_info_v2_gm10x(&bars, 8 << 20, heap, &mut one),
        nv_rs_abi::NvStatus(0)
    );
}
