//! Replays the record of the original's RM API escape path (tools/check_rmapi_binary.py)
//! against this module. Every reply byte, parameter byte, destruction order and purge
//! count of the record must be reproduced; nothing is masked.
//!
//! Classes other than the client have no constructor in this slice. To compare the
//! server's rules independently of that, the test supplies the constructor results the
//! original produced in the oracle's GPU-less fixture: MpsApi (0x900e), GpuManagementApi
//! (0x20) and ConfidentialComputeApi (0xcb33) construct; Device (0x80) fails with
//! INVALID_STATE, or INVALID_ARGUMENT without a parameter block.
use super::client::{AttachedGpu, IdFlags, ProbedGpu, SystemView, UserWrites};
use super::control_table::ControlMethod;
use super::escape::{self, Route, Target};
use super::server::*;
use super::status;
use crate::resources::{self, ResourceDescriptor};
use nv_rs_abi::NvStatus;
extern crate std;
use std::{string::String, vec::Vec};

struct FixtureObjects {
    destroyed: Vec<u32>,
}
impl Objects for FixtureObjects {
    fn construct(
        &mut self,
        object: &ObjectRef,
        _: &'static ResourceDescriptor,
        params: &mut [u8],
        _: &Scope,
    ) -> NvStatus {
        match object.class {
            0x900e | 0x20 | 0xcb33 => status::OK,
            0x80 if params.is_empty() => status::INVALID_ARGUMENT,
            0x80 => NvStatus(0x40),
            class => panic!("the oracle never reaches the constructor of class {class:#x}"),
        }
    }
    fn destruct(&mut self, object: &ObjectRef) {
        self.destroyed.push(object.handle);
    }
    fn control(&mut self, _: &ObjectRef, _: &ControlMethod, _: &mut [u8]) -> NvStatus {
        status::NOT_SUPPORTED
    }
}

#[derive(Default)]
struct System {
    probed: Vec<ProbedGpu>,
    attached: Vec<AttachedGpu>,
}
impl SystemView for System {
    fn probed(&self, index: usize) -> Option<ProbedGpu> {
        self.probed.get(index).copied()
    }
    fn attached(&self, index: usize) -> Option<AttachedGpu> {
        self.attached.get(index).copied()
    }
    fn imex_channel_count(&self) -> u32 {
        // The fixture leaves os_imex_channel_is_supported false.
        0
    }
}

fn hex(text: &str) -> Vec<u8> {
    if text == "-" {
        return Vec::new();
    }
    (0..text.len() / 2)
        .map(|index| u8::from_str_radix(&text[2 * index..2 * index + 2], 16).unwrap())
        .collect()
}
fn number(text: &str) -> u32 {
    u32::from_str_radix(text, 16).unwrap()
}
fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn set_word(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn attached(fields: &[&str]) -> AttachedGpu {
    let offsets: Vec<u32> = if fields[11] == "-" {
        Vec::new()
    } else {
        fields[11].split(',').map(number).collect()
    };
    let has = |offset: u32| offsets.contains(&offset);
    let kind = number(fields[10]);
    AttachedGpu {
        gpu_id: number(fields[0]),
        gpu_instance: number(fields[1]),
        device_instance: number(fields[2]),
        subdevice_instance: number(fields[3]),
        board_id: number(fields[4]),
        numa_id: number(fields[5]),
        sli_status: number(fields[6]),
        flags: IdFlags {
            ats: fields[7] == "1",
            in_use: fields[8] == "1",
            sli_linked: number(fields[9]) > 1,
            mobile: has(0x94c),
            primary: has(0x90f),
            bit4: kind == 1 || kind == 2,
            soc: has(0xc98),
            zero_fb: has(0x92b),
            soc_display: has(0x921),
            soc_display_igpu: has(0x978),
        },
    }
}

struct Counts {
    dispatcher: usize,
    alloc: usize,
    free: usize,
    control: usize,
    strings: usize,
}

fn check_dispatcher(fields: &[&str], line: &str) {
    let (command, control_node, size) = (
        number(fields[1]),
        fields[2] == "ctl",
        number(fields[3]) as usize,
    );
    let class = if fields[4] == "-1" {
        0
    } else {
        number(fields[4])
    };
    let (returned, rewritten, called) = (number(fields[6]), number(fields[7]), fields[8]);
    let first = called.split(',').next().unwrap();
    match escape::route(command, size, control_node, class) {
        Route::Fail(status) => {
            assert_eq!(status.0, returned, "{line}");
            assert_eq!(called, "-", "{line}");
        }
        Route::Accept { target, class } => {
            match target {
                Target::Thunk(symbol) => {
                    assert_eq!(first, std::format!("_nv{symbol:06}rm"), "{line}");
                    assert_eq!(returned, 0, "{line}");
                }
                // The recorders answer "no such file" and "no such adapter".
                Target::RegisterFd => {
                    assert_eq!((first, returned), ("nv_get_file_private", 0x1f), "{line}")
                }
                Target::StatusCode => {
                    assert_eq!((first, returned), ("nv_get_adapter_state", 0x1f), "{line}")
                }
                // The fixture caller is not an administrator.
                Target::Lockless => assert_eq!((first, returned), ("-", 0x1b), "{line}"),
            }
            if command == escape::RM_ALLOC {
                assert_eq!(class, rewritten, "{line}");
            }
        }
    }
}

#[test]
#[ignore = "needs NV_RS_RMAPI_ORACLE (target/rmapi/original-rmapi.txt)"]
fn original_escape_path_record() {
    let path = std::env::var("NV_RS_RMAPI_ORACLE").expect("NV_RS_RMAPI_ORACLE");
    let text = std::fs::read_to_string(path).unwrap();
    let mut server = std::boxed::Box::new(Server::<64, 256>::new());
    let mut objects = FixtureObjects {
        destroyed: Vec::new(),
    };
    let mut system = System::default();
    let mut admin = false;
    let mut counts = Counts {
        dispatcher: 0,
        alloc: 0,
        free: 0,
        control: 0,
        strings: 0,
    };
    let mut purge_expected = 0;
    let mut last_writes = UserWrites::default();
    let mut case = String::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        let context = std::format!("case {case}: {line}");
        match fields[0] {
            "#" => {}
            "case" => {
                case = fields[1].into();
                *server = Server::new();
                system = System::default();
                admin = false;
            }
            "admin" => admin = fields[1] == "1",
            "probed" => system.probed.push(ProbedGpu {
                gpu_id: number(fields[1]),
                extra: number(fields[2]),
                excluded: fields[3] == "1",
            }),
            "attached" => system.attached.push(attached(&fields[1..])),
            "generator" => {
                assert_eq!(number(fields[1]), RESOURCE_HANDLE_BASE);
                assert_eq!(number(fields[2]), RESOURCE_HANDLE_COUNT);
                assert_eq!(number(fields[3]), RESTRICTED_FIRST);
                assert_eq!(number(fields[4]), RESTRICTED_LAST);
            }
            "D" => {
                check_dispatcher(&fields, line);
                counts.dispatcher += 1;
            }
            "purged" => assert_eq!(number(fields[1]), purge_expected, "{context}"),
            "freed" => {
                let expected: Vec<u32> = if fields[1] == "-" {
                    Vec::new()
                } else {
                    fields[1].split(',').map(number).collect()
                };
                assert_eq!(objects.destroyed, expected, "{context}");
            }
            "string" => {
                let index = number(fields[1]) as u64;
                let mut buffer = std::vec![0xa5u8; 0x110];
                for write in &last_writes.writes[..last_writes.count] {
                    if write.address == 0x2000 + 0x1000 * index {
                        buffer[..write.text.len()].copy_from_slice(write.text);
                    }
                }
                assert_eq!(buffer, hex(fields[2]), "{context}");
                counts.strings += 1;
            }
            "A" | "L" | "F" | "C" => {
                let caller = Caller {
                    owner: 0x1000 + u64::from(number(fields[2])),
                    pid: 0,
                    admin,
                    gpu_access: 0,
                    pinned: false,
                };
                let control_node = fields[1] == "ctl";
                let request = hex(fields[3]);
                let pointer_nonnull = fields[4] != "-";
                let mut params = hex(fields[4]);
                let (returned, reply_expected, params_expected) =
                    (number(fields[6]), hex(fields[7]), hex(fields[8]));
                let mut reply = request.clone();
                let command = match fields[0] {
                    "F" => escape::RM_FREE,
                    "C" => escape::RM_CONTROL,
                    _ => escape::RM_ALLOC,
                };
                let class = if command == escape::RM_ALLOC {
                    word(&request, 12)
                } else {
                    0
                };
                let route = escape::route(command, request.len(), control_node, class);
                let dispatcher_status = match route {
                    Route::Fail(status) => status.0,
                    Route::Accept { .. } => 0,
                };
                assert_eq!(dispatcher_status, returned, "{context}");
                objects.destroyed.clear();
                purge_expected = 0;
                match fields[0] {
                    "F" => counts.free += 1,
                    "C" => counts.control += 1,
                    _ => counts.alloc += 1,
                }
                if let Route::Accept { class, .. } = route {
                    match fields[0] {
                        "A" | "L" => {
                            let legacy = fields[0] == "L";
                            let mut alloc = Alloc {
                                root: word(&request, 0),
                                parent: word(&request, 4),
                                new: word(&request, 8),
                                class,
                                flags: if legacy { 0 } else { word(&request, 36) },
                            };
                            let size = resources::parameter_size(class, pointer_nonnull)
                                .map_or(0, |size| size as usize);
                            params.resize(params.len().max(size), 0);
                            let result = server.alloc(
                                &caller,
                                &mut alloc,
                                pointer_nonnull,
                                &mut params[..size],
                                &mut objects,
                            );
                            set_word(&mut reply, 8, alloc.new);
                            set_word(&mut reply, 12, alloc.class);
                            set_word(&mut reply, if legacy { 28 } else { 40 }, result.0);
                        }
                        "F" => {
                            let freed = server.free(
                                &caller,
                                word(&request, 0),
                                word(&request, 8),
                                &mut objects,
                            );
                            set_word(&mut reply, 12, freed.status.0);
                            purge_expected = u32::from(freed.client);
                        }
                        _ => {
                            let control = Control {
                                client: word(&request, 0),
                                object: word(&request, 4),
                                cmd: word(&request, 8),
                                flags: word(&request, 12),
                                params_size: word(&request, 24),
                                pointer_nonnull: word(&request, 16) != 0,
                            };
                            let result = match server.control_plan(&caller, &control) {
                                ControlPlan::Done(status) => status,
                                ControlPlan::Copy(size) => {
                                    // The oracle's user buffer is followed by zeroed slack.
                                    // Stock 580.178.04 uses a fixed version string (strict mode).
                                    let strict_store = super::client::VersionStore::new();
                                    strict_store.set_strict_check(true);
                                    params.resize(params.len().max(size), 0);
                                    server.control_with_version(
                                        &caller,
                                        &control,
                                        &mut params[..size],
                                        &system,
                                        &mut objects,
                                        &mut last_writes,
                                        &strict_store,
                                        None,
                                    )
                                }
                            };
                            set_word(&mut reply, 28, result.0);
                        }
                    }
                }
                assert_eq!(reply, reply_expected, "{context}");
                assert_eq!(
                    &params[..params_expected.len()],
                    &params_expected[..],
                    "{context}"
                );
            }
            other => panic!("unknown record {other}"),
        }
    }
    assert!(counts.dispatcher >= 12_344);
    assert!(counts.alloc >= 626 && counts.free >= 19 && counts.control >= 616);
    assert!(counts.strings >= 180);
    std::println!(
        "rmapi oracle: {} dispatcher cases, {} allocations, {} frees, {} controls, {} string buffers",
        counts.dispatcher, counts.alloc, counts.free, counts.control, counts.strings
    );
}
