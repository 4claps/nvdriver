//! Replays the record of the original's memory-object paths
//! (`tools/check_rmapi_memory_binary.py`, `target/rmapi/original-rmapi-memory.txt`) against
//! the node. Compared with no mask: every status, every reply byte of the escape block and
//! of the parameter block, the destruction order, and every call the original makes to the
//! open kernel interface layer (the `os` lines: page allocation and release, kernel and
//! user mappings, the mapping context handed to the file, pinning of user pages), in order
//! and with its arguments, and whether a request reached the cache-flush registers
//! (`touched`).
//!
//! Not compared: the diagnostics column, the `purged` count (the node has no OS events
//! yet), and the stage lines in front of each case (they build the original's heap; their
//! page allocations only advance the fixture's allocation counter, which the test provider
//! follows so that the fabricated addresses agree).
//!
//! The provider answers a video memory mapping with NO_MEMORY: that is what the original
//! answers in the oracle's fixture, which has no BAR1 address space.
use super::channel::{Engine, NoEngine};
use super::client::UserWrites;
use super::escape;
use super::gpu::GpuFacts;
use super::memory::{
    os_desc_prepin, Backing, MappingContext, OsDescPin, OsMemory, OsToken, VideoRegion,
};
use super::node::{Call, ControlNode, Step};
use super::server::Caller;
use super::status;
use super::system::Gpu;
use nv_rs_abi::{CardInfo, NvStatus, PciInfo};
extern crate std;
use std::{boxed::Box, collections::BTreeMap, format, string::String, vec::Vec};

type Node = ControlNode<8, 256>;

impl<const C: usize, const R: usize> ControlNode<C, R> {
    /// Models the ioctl's ownership of a descriptor pin around core execution.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_test_ioctl(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        call: &Call,
        top: &mut [u8],
        params: &mut [u8],
        nested: &mut [u8],
        writes: &mut UserWrites,
    ) -> i32 {
        let mut slot = os_desc_prepin(call.escape, top).map(|request| {
            let (token, status) =
                match os.lock_user_pages(request.address, request.pages, request.writable) {
                    Ok(token) => (token, 0),
                    Err(status) => (0, status.0),
                };
            OsDescPin {
                address: request.address,
                pages: request.pages,
                token,
                status,
                writable: request.writable,
                taken: false,
            }
        });
        let result = self.execute_full_with_file_owner(
            os,
            engine,
            call,
            call.caller.owner,
            top,
            params,
            nested,
            writes,
            slot.as_mut(),
        );
        if let Some(pin) = slot.filter(|pin| pin.token != 0 && !pin.taken) {
            os.unlock_user_pages(pin.token, pin.pages, pin.writable);
        }
        result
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
fn number(text: &str) -> u64 {
    u64::from_str_radix(text, 16).unwrap()
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

/// The fixture's operating system: allocation n gets the address 0x100000000 +
/// 0x10000000 * n, and every call is written down in the record's own form.
#[derive(Default)]
struct Recorder {
    next: u64,
    bytes: BTreeMap<u64, u64>,
    events: Vec<String>,
    flushes: usize,
    context_status: u32,
    lock_status: u32,
}

impl Recorder {
    fn base(token: OsToken) -> u64 {
        0x1_0000_0000 + 0x1000_0000 * token
    }
}

impl OsMemory for Recorder {
    fn alloc_pages(
        &mut self,
        _: u32,
        count: u64,
        page: u64,
        contiguous: bool,
        cache: u32,
        node: i32,
    ) -> Result<OsToken, NvStatus> {
        let token = self.next;
        self.next += 1;
        self.bytes.insert(token, count * 0x1000);
        self.events.push(format!(
            "os alloc-pages {count:x} {page:x} {} {cache:x} 1 0 {:x} = {token:x}",
            u8::from(contiguous),
            node as u32
        ));
        Ok(token)
    }
    fn free_pages(&mut self, _: u32, pages: OsToken, count: u64, contiguous: bool, cache: u32) {
        self.bytes.remove(&pages);
        self.events.push(format!(
            "os free-pages {pages:x} {count:x} {} {cache:x}",
            u8::from(contiguous)
        ));
    }
    fn kernel_map(&mut self, _: u32, pages: OsToken, size: u64) -> Result<(), NvStatus> {
        self.events
            .push(format!("os kernel-map {pages:x} 0 0 {size:x}"));
        Ok(())
    }
    fn kernel_map_va(
        &mut self,
        _: u32,
        pages: OsToken,
        offset: u64,
        _: u64,
    ) -> Result<u64, NvStatus> {
        let address = 0xffff_0000_0000_0000 + offset;
        self.events.push(format!(
            "os kernel-map-va {pages:x} {offset:x} = {address:x}"
        ));
        Ok(address)
    }
    fn kernel_address(&mut self, pages: OsToken) -> Result<u64, NvStatus> {
        let address = 0xffff_0000_0000_0000 + pages * 0x1000;
        self.events
            .push(format!("os kernel-address {pages:x} = {address:x}"));
        Ok(address)
    }
    fn kernel_unmap(&mut self, _: u32, _: OsToken) {
        self.events.push("os kernel-unmap".into());
    }
    fn user_map(
        &mut self,
        pages: OsToken,
        page_index: u64,
        page_offset: u32,
        size: u64,
        protection: u32,
    ) -> Result<u64, NvStatus> {
        let address = Self::base(pages) + page_index * 0x1000 + u64::from(page_offset);
        self.events.push(format!(
            "os user-map {pages:x} {page_index:x} {page_offset:x} {size:x} {protection:x} = {address:x}"
        ));
        Ok(address)
    }
    fn user_unmap(&mut self, pages: OsToken, address: u64) {
        self.events
            .push(format!("os user-unmap {pages:x} {address:x}"));
    }
    fn match_offset(&mut self, pages: OsToken, address: u64) -> Option<u64> {
        let base = Self::base(pages);
        let found = self
            .bytes
            .get(&pages)
            .filter(|bytes| {
                address >= base
                    && address - base < **bytes
                    && (address - base).is_multiple_of(0x1000)
            })
            .map(|_| (address - base) / 0x1000);
        self.events.push(match found {
            Some(page) => format!("os match-offset {address:x} = {page:x}"),
            None => format!("os match-offset {address:x} = -"),
        });
        found
    }
    fn add_context(&mut self, context: &MappingContext) -> NvStatus {
        self.events.push(format!(
            "os context ctl {:x} {:x} {:x} {:x} {:x} {:x} {:x} 0 0 0 1 {:x} - {:x}:{:x}",
            context.descriptor as u32,
            context.protection,
            context.pages,
            context.page_index,
            context.address,
            context.size,
            context.offset,
            context.caching,
            context.area_base,
            context.area_size
        ));
        NvStatus(self.context_status)
    }
    fn lock_user_pages(
        &mut self,
        address: u64,
        count: u64,
        writable: bool,
    ) -> Result<OsToken, NvStatus> {
        let token = self.next;
        self.next += 1;
        self.events.push(format!(
            "os lock-user-pages {address:x} {count:x} {} = {token:x}",
            u8::from(writable)
        ));
        if self.lock_status != 0 {
            return Err(NvStatus(self.lock_status));
        }
        Ok(token)
    }
    fn unlock_user_pages(&mut self, lock: OsToken, count: u64, writable: bool) {
        self.events.push(format!(
            "os unlock-user-pages {lock:x} {count:x} {}",
            u8::from(writable)
        ));
    }
    fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
        self.events.push("os lookup-user-io".into());
        status::INVALID_ADDRESS
    }
    fn register_user_pages(
        &mut self,
        _: u32,
        lock: OsToken,
        count: u64,
        unprotected: bool,
    ) -> Result<OsToken, NvStatus> {
        self.bytes.insert(lock, count * 0x1000);
        self.events.push(format!(
            "os register-user-pages {lock:x} {count:x} 0 {}",
            u8::from(unprotected)
        ));
        Ok(lock)
    }
    fn unregister_user_pages(&mut self, _: u32, pages: OsToken, count: u64) {
        self.bytes.remove(&pages);
        self.events
            .push(format!("os unregister-user-pages {pages:x} {count:x}"));
    }
    fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
        // The oracle's fixture has no page-level pools: the original answers this.
        status::INSUFFICIENT_RESOURCES
    }
    fn flush_gpu_cache(&mut self, _: u32) {
        self.flushes += 1;
    }
    fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
        Err(status::NO_MEMORY)
    }
    fn unmap_video(&mut self, _: u32, _: u64) {}
}

fn v100() -> Gpu {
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
            minor_number: 0,
            dev_name: [0; 10],
        },
        extra: 0,
        excluded: false,
        attached: None,
        facts: Some(GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0x1249_10de, 0xa1)),
        opens: 0,
    }
}

fn run(
    node: &mut Node,
    os: &mut Recorder,
    call: &Call,
    request: &[u8],
    params: &mut Vec<u8>,
) -> (i32, Vec<u8>) {
    let mut top = request.to_vec();
    let mut writes = UserWrites::default();
    let result = match node.prepare(call, &mut top) {
        Step::Finish(result) => result,
        Step::Copy { len, .. } => {
            params.resize(params.len().max(len), 0);
            node.execute_test_ioctl(
                os,
                &mut NoEngine,
                call,
                &mut top,
                &mut params[..len],
                &mut [],
                &mut writes,
            )
        }
    };
    (result, top)
}

/// The video region of a case: the first framebuffer region of the `regions` line that is
/// neither reserved nor the internal heap (the range the original registers with its
/// physical memory allocator).
fn video_region(line: &str) -> VideoRegion {
    let fields: Vec<&str> = line.split(' ').nth(1).unwrap().split(':').collect();
    assert_eq!((fields[3], &fields[5][6..8]), ("0", "00"));
    VideoRegion {
        base: number(fields[0]),
        last: number(fields[1]),
    }
}

#[test]
#[ignore = "needs NV_RS_RMAPI_MEMORY_ORACLE (target/rmapi/original-rmapi-memory.txt)"]
fn original_memory_record() {
    let path = std::env::var("NV_RS_RMAPI_MEMORY_ORACLE").expect("NV_RS_RMAPI_MEMORY_ORACLE");
    let text = std::fs::read_to_string(path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    let mut node = Box::new(Node::new());
    let mut os = Recorder::default();
    let mut case = String::new();
    // Device file -> the control file it registered.
    let mut registered: BTreeMap<u64, u64> = BTreeMap::new();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut problems: Vec<String> = Vec::new();
    let (mut os_compared, mut started) = (0usize, false);
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index];
        index += 1;
        let fields: Vec<&str> = line.split(' ').collect();
        let (case_name, at) = (case.clone(), index);
        let context = move |detail: String| {
            let shown: String = line.chars().take(60).collect();
            format!("case {case_name} line {at}: {detail}\n    {shown}")
        };
        match fields[0] {
            "#" | "gpu" | "registers" | "attach-reads" | "attach-writes" | "sweep-registers"
            | "sweep-writes" | "sweep-removed" | "sweep" | "stage" | "stage-reads"
            | "stage-writes" | "reserved" | "purged" | "initialized" => {}
            "case" => {
                case = fields[1].into();
                *node = Node::new();
                os = Recorder::default();
                registered.clear();
                started = false;
                node.gpus.add(v100()).unwrap();
                node.gpu_open(0).unwrap();
                // The RM's internal client: consume its handle index.
                let kernel = Caller {
                    owner: 0xffff,
                    pid: 0,
                    admin: true,
                    gpu_access: 0,
                    pinned: false,
                };
                let call = Call {
                    caller: kernel,
                    escape: escape::RM_ALLOC,
                    control_node: true,
                };
                let (_, top) = run(&mut node, &mut os, &call, &[0u8; 0x30], &mut Vec::new());
                assert_eq!(&top[8..12], &0xc1d0_0000u32.to_le_bytes());
                assert_eq!(node.close(kernel.owner), 1);
            }
            "regions" => {
                node.gpus.facts_mut(0xb300).unwrap().video = Some(video_region(line));
                started = true;
            }
            "R" => {
                // Device file `fields[2]` registered the control file of descriptor
                // `fields[3]` (descriptors 10..12 are control files 0..2).
                assert_eq!(fields[6], "0");
                registered.insert(number(fields[2]), number(fields[3]) - 10);
            }
            "context-status" => os.context_status = number(fields[1]) as u32,
            "lock-status" => os.lock_status = number(fields[1]) as u32,
            "os" => {
                // A call the original made outside a request (the stage bodies): only the
                // allocation counter matters.
                assert!(!started, "{}", context("unattributed OS call".into()));
                if fields[1] == "alloc-pages" {
                    os.next += 1;
                }
            }
            "freed" | "touched" => panic!("{}", context("line without a request".into())),
            "A" | "F" | "C" | "M" | "U" | "D" | "G" => {
                let file = number(fields[2]);
                let control_node = fields[1] == "ctl";
                // A device file acts for the control file it registered.
                let owner = if control_node {
                    file
                } else {
                    *registered.get(&file).unwrap_or(&file)
                };
                let caller = Caller {
                    owner: 0x1000 + owner,
                    pid: 0,
                    admin: false,
                    gpu_access: 1,
                    pinned: false,
                };
                let parameters = matches!(fields[0], "A" | "F" | "C");
                let request = hex(fields[3]);
                let mut params = if parameters {
                    hex(fields[4])
                } else {
                    Vec::new()
                };
                let shift = usize::from(parameters);
                let returned = number(fields[5 + shift]);
                let reply_expected = hex(fields[6 + shift]);
                let params_expected = if parameters {
                    hex(fields[8])
                } else {
                    Vec::new()
                };
                let call = Call {
                    caller,
                    escape: match fields[0] {
                        "A" => escape::RM_ALLOC,
                        "F" => escape::RM_FREE,
                        "C" => escape::RM_CONTROL,
                        "M" => escape::RM_MAP_MEMORY,
                        "U" => escape::RM_UNMAP_MEMORY,
                        "D" => escape::RM_UPDATE_DEVICE_MAPPING_INFO,
                        _ => escape::RM_ALLOC_MEMORY,
                    },
                    control_node,
                };
                node.classes.destroyed.clear();
                os.events.clear();
                os.flushes = 0;
                let (result, reply) = run(&mut node, &mut os, &call, &request, &mut params);
                *counts.entry(fields[0]).or_default() += 1;
                if result != if returned == 0 { 0 } else { -22 } {
                    problems.push(context(format!("ioctl result {result}")));
                }
                if reply != reply_expected {
                    problems.push(context(format!(
                        "reply\n    got  {}\n    want {}",
                        reply
                            .iter()
                            .map(|byte| format!("{byte:02x}"))
                            .collect::<String>(),
                        fields[6 + shift]
                    )));
                } else if params[..params_expected.len()] != params_expected[..] {
                    let words: Vec<String> = (0..params_expected.len() / 4)
                        .filter(|word| {
                            params[4 * word..4 * word + 4]
                                != params_expected[4 * word..4 * word + 4]
                        })
                        .map(|word| {
                            let value = |block: &[u8]| {
                                u32::from_le_bytes(
                                    block[4 * word..4 * word + 4].try_into().unwrap(),
                                )
                            };
                            format!(
                                "+{}: {:x} want {:x}",
                                4 * word,
                                value(&params),
                                value(&params_expected)
                            )
                        })
                        .collect();
                    problems.push(context(format!("parameter words {words:?}")));
                }
                // The lines that belong to the request.
                let mut expected_os: Vec<&str> = Vec::new();
                let mut touched = 0;
                while index < lines.len() {
                    let next = lines[index];
                    if next.starts_with("os ") {
                        expected_os.push(next);
                    } else if next.starts_with("touched ") {
                        assert_eq!(
                            next,
                            "touched r70000 r70010 r70004 w70000=1 w70010=1 w70004=1"
                        );
                        touched += 1;
                    } else if let Some(list) = next.strip_prefix("freed ") {
                        let expected: Vec<u32> = if list == "-" {
                            Vec::new()
                        } else {
                            list.split(',').map(|text| number(text) as u32).collect()
                        };
                        if node.classes.destroyed != expected {
                            problems.push(context(format!(
                                "destroyed {:x?}, the original {:x?}",
                                node.classes.destroyed, expected
                            )));
                        }
                    } else if !next.starts_with("purged ") {
                        break;
                    }
                    index += 1;
                }
                if os.events != expected_os {
                    problems.push(context(format!(
                        "OS calls\n    got  {:?}\n    want {:?}",
                        os.events, expected_os
                    )));
                }
                if os.flushes != touched {
                    problems.push(context(format!(
                        "{} cache flushes, the original {touched}",
                        os.flushes
                    )));
                }
                os_compared += expected_os.len();
            }
            other => panic!("unknown record {other}"),
        }
    }
    if !problems.is_empty() {
        for problem in problems.iter().take(30) {
            std::println!("{problem}");
        }
        panic!("{} requests differ from the original", problems.len());
    }
    assert!(counts["A"] >= 1100 && counts["F"] >= 800 && counts["M"] >= 130 && counts["G"] >= 70);
    std::println!(
        "rmapi memory oracle: {} allocations, {} frees, {} controls, {} maps, {} unmaps, \
         {} mapping updates, {} OS-descriptor allocations and {os_compared} calls to the open \
         layer compared; nothing skipped, no mask",
        counts["A"],
        counts["F"],
        counts["C"],
        counts["M"],
        counts["U"],
        counts["D"],
        counts["G"]
    );
}

/// The kernel RM API path of `nvidia-modeset` (`rm_kernel_rmapi_op`): allocate the
/// display notifier/push-buffer memory through `RM_ALLOC` with class `NV01_MEMORY_SYSTEM`
/// (`_nv003171kms`'s `_nv003172kms` call: 0xdcba owner, `size` at +0x40, LOCATION system in
/// `attr`), then `RM_MAP_MEMORY` it. A kernel client has no device-node file, so the map
/// must produce a kernel mapping (and its address), never a user mapping plus mmap context.
#[test]
fn kernel_client_allocates_and_kernel_maps_system_memory() {
    fn run_kernel(
        node: &mut Node,
        os: &mut Recorder,
        call: &Call,
        request: &[u8],
        params: &mut Vec<u8>,
    ) -> (i32, Vec<u8>) {
        let mut top = request.to_vec();
        let mut writes = UserWrites::default();
        let result = match node.prepare(call, &mut top) {
            Step::Finish(result) => result,
            Step::Copy { len, .. } => {
                params.resize(params.len().max(len), 0);
                node.execute_full_kernel(
                    os,
                    &mut NoEngine,
                    call,
                    &mut top,
                    &mut params[..len],
                    &mut [],
                    &mut writes,
                )
            }
        };
        (result, top)
    }

    let mut node = Box::new(Node::new());
    node.gpus.add(v100()).unwrap();
    node.gpu_open(0).unwrap();
    let mut os = Recorder::default();
    let who = Caller {
        owner: 0x4d4f_4445_5345_5400,
        pid: 0,
        admin: true,
        gpu_access: u32::MAX,
        pinned: false,
    };
    let alloc_call = Call {
        caller: who,
        escape: escape::RM_ALLOC,
        control_node: true,
    };

    // Root client (class 0x41).
    let mut root = [0u8; 0x30];
    root[12..16].copy_from_slice(&escape::ROOT_CLIENT_CLASS.to_le_bytes());
    let (rc, top) = run_kernel(&mut node, &mut os, &alloc_call, &root, &mut Vec::new());
    assert_eq!((rc, word(&top, 40)), (0, status::OK.0));
    let client = word(&top, 8);

    // Device object (class 0x80), parent of the memory.
    let mut dev_params = [0u8; 56];
    dev_params[4..8].copy_from_slice(&client.to_le_bytes());
    dev_params[48] = 2;
    let mut dev = [0u8; 0x30];
    dev[0..4].copy_from_slice(&client.to_le_bytes());
    dev[4..8].copy_from_slice(&client.to_le_bytes());
    dev[12..16].copy_from_slice(&0x80u32.to_le_bytes());
    dev[16..24].copy_from_slice(&(dev_params.as_ptr() as u64).to_le_bytes());
    let (rc, top) = run_kernel(
        &mut node,
        &mut os,
        &alloc_call,
        &dev,
        &mut dev_params.to_vec(),
    );
    assert_eq!((rc, word(&top, 40)), (0, status::OK.0));
    let device = word(&top, 8);

    // NV_MEMORY_ALLOCATION_PARAMS exactly as _nv003171kms builds it for the notifier:
    // owner 0xdcba, kind 0, flags 0, attr 0xaa000000 (LOCATION system), attr2 0x10008,
    // size 0x1000 at +0x40.
    let mut mem_params = [0u8; 128];
    mem_params[0..4].copy_from_slice(&0xdcbau32.to_le_bytes());
    mem_params[0x18..0x1c].copy_from_slice(&0xaa00_0000u32.to_le_bytes());
    mem_params[0x1c..0x20].copy_from_slice(&0x1_0008u32.to_le_bytes());
    mem_params[0x40..0x48].copy_from_slice(&0x1000u64.to_le_bytes());
    let mut mem = [0u8; 0x30];
    mem[0..4].copy_from_slice(&client.to_le_bytes());
    mem[4..8].copy_from_slice(&device.to_le_bytes());
    mem[12..16].copy_from_slice(&0x3eu32.to_le_bytes());
    mem[16..24].copy_from_slice(&(mem_params.as_ptr() as u64).to_le_bytes());
    // Kernel RM_ALLOC is the 0x30-byte NVOS64 block: status at +0x28.
    let (rc, top) = run_kernel(
        &mut node,
        &mut os,
        &alloc_call,
        &mem,
        &mut mem_params.to_vec(),
    );
    assert_eq!((rc, word(&top, 0x28)), (0, status::OK.0));
    let memory = word(&top, 8);
    assert_ne!(memory, 0);

    // RM_MAP_MEMORY (NVOS33, 0x38) through the kernel entry point: offset 0,
    // length 0x1000, no descriptor (there is no file to attach a context to).
    let mut map = [0u8; 0x38];
    map[0..4].copy_from_slice(&client.to_le_bytes());
    map[4..8].copy_from_slice(&device.to_le_bytes());
    map[8..12].copy_from_slice(&memory.to_le_bytes());
    map[0x18..0x20].copy_from_slice(&0x1000u64.to_le_bytes());
    let call = Call {
        caller: who,
        escape: escape::RM_MAP_MEMORY,
        control_node: true,
    };
    let mut writes = UserWrites::default();
    let rc = node.execute_full_kernel(
        &mut os,
        &mut NoEngine,
        &call,
        &mut map,
        &mut [],
        &mut [],
        &mut writes,
    );
    assert_eq!((rc, word(&map, 0x28)), (0, status::OK.0));
    let address = u64::from_le_bytes(map[0x20..0x28].try_into().unwrap());
    assert_eq!(address, 0xffff_0000_0000_0000);
    assert!(os
        .events
        .iter()
        .any(|e| e == "os kernel-map-va 0 0 = ffff000000000000"));
    assert!(
        !os.events.iter().any(|e| e.starts_with("os user-map")),
        "a kernel client must not get a user mapping: {:?}",
        os.events
    );
    assert!(
        !os.events.iter().any(|e| e.starts_with("os context")),
        "a kernel client has no mmap context: {:?}",
        os.events
    );

    // RM_UNMAP_MEMORY (NVOS34, 0x20) drops the kernel mapping.
    let mut unmap = [0u8; 0x20];
    unmap[0..4].copy_from_slice(&client.to_le_bytes());
    unmap[4..8].copy_from_slice(&device.to_le_bytes());
    unmap[8..12].copy_from_slice(&memory.to_le_bytes());
    unmap[16..24].copy_from_slice(&address.to_le_bytes());
    let call = Call {
        caller: who,
        escape: escape::RM_UNMAP_MEMORY,
        control_node: true,
    };
    let rc = node.execute_full_kernel(
        &mut os,
        &mut NoEngine,
        &call,
        &mut unmap,
        &mut [],
        &mut [],
        &mut writes,
    );
    assert_eq!((rc, word(&unmap, 0x18)), (0, status::OK.0));
    assert!(
        !os.events.iter().any(|e| e.starts_with("os user-unmap")),
        "kernel System mappings are not user-unmapped: {:?}",
        os.events
    );
}

/// `_nv015907rm` makes the class-0x3e constructor derive the attribute words from the
/// request flags (`_nv000741rm`); the kernel display client leaves them as 0xaa000000 /
/// 0x10008, which the constructor overwrites.
#[test]
fn derive_attrs_matches_the_memory_class_constructor() {
    let mut block = [0u8; 128];
    block[0x18..0x1c].copy_from_slice(&0xaa00_0000u32.to_le_bytes());
    block[0x1c..0x20].copy_from_slice(&0x1_0008u32.to_le_bytes());
    assert_eq!(super::memory::derive_attrs(&mut block, 0x3e, 0), Ok(()));
    // flags 0: LOCATION system, contiguous (LOCATION_HINT 0), cached coherency,
    // attr2 = GPU_CACHEABLE bit 3.
    assert_eq!(word(&block, 24), 0x1200_0000);
    assert_eq!(word(&block, 28), 8);
    assert_eq!(word(&block, 8), 0);

    // CACHE_TYPE 1 (bit 12), LOCATION_HINT non-zero (bit 4), bit 27: attr keeps LOCATION
    // system and turns non-contiguous/uncached; attr2 keeps bit 3 and adds 31.
    assert_eq!(
        super::memory::derive_attrs(&mut block, 0x3e, (1 << 12) | (1 << 4) | 0x800_0000),
        Ok(())
    );
    assert_eq!(word(&block, 24), (1 << 25) | (1 << 27) | (1 << 29));
    assert_eq!(word(&block, 28), 8 | 0x8000_0000);

    // A video class is framebuffer memory (LOCATION 0); MAXIMIZE (0x80000) rewrites the
    // request flags to 0x2000000, as the constructor does.
    assert_eq!(
        super::memory::derive_attrs(&mut block, 0x40, 0x8_0000),
        Ok(())
    );
    assert_eq!(word(&block, 24) & (3 << 25), 0);
    assert_eq!(word(&block, 8), 0x200_0000);

    // CACHE_TYPE 6 does not exist.
    assert_eq!(
        super::memory::derive_attrs(&mut block, 0x3e, 6 << 12),
        Err(status::INVALID_FLAGS)
    );
}

/// RUSD (`rmapi::rusd`): every `0xde` object of a GPU with a buffer maps that one buffer (no pages of its own),
/// `sizeof(NV00DE_SHARED_DATA)` long and read-only whatever the caller asked; freeing the objects keeps it, the
/// GPU's release frees it. A GPU without a buffer keeps the per-object zeroed pages.
#[test]
fn rusd_objects_share_the_gpus_read_only_buffer() {
    use super::rusd;
    let mut node = Box::new(Node::new());
    let mut os = Recorder::default();
    node.gpus.add(v100()).unwrap();
    node.gpu_open(0).unwrap();
    let who = Caller {
        owner: 0x1000,
        pid: 0,
        admin: false,
        gpu_access: 1,
        pinned: false,
    };
    let call = |escape| Call {
        caller: who,
        escape,
        control_node: true,
    };
    let word = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (result, top) = run(
        &mut node,
        &mut os,
        &call(escape::RM_ALLOC),
        &[0u8; 0x30],
        &mut Vec::new(),
    );
    assert_eq!((result, word(&top, 40)), (0, 0));
    let client = word(&top, 8);
    let alloc = |node: &mut Node, os: &mut Recorder, parent: u32, class: u32, params: &[u8]| {
        let mut request = [0u8; 0x30];
        request[0..4].copy_from_slice(&client.to_le_bytes());
        request[4..8].copy_from_slice(&parent.to_le_bytes());
        request[12..16].copy_from_slice(&class.to_le_bytes());
        request[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        let (result, top) = run(
            node,
            os,
            &call(escape::RM_ALLOC),
            &request,
            &mut params.to_vec(),
        );
        assert_eq!(result, 0);
        (word(&top, 40), word(&top, 8))
    };
    let mut device = [0u8; 56];
    device[4..8].copy_from_slice(&client.to_le_bytes());
    device[48] = 2;
    let (st, device) = alloc(&mut node, &mut os, client, 0x80, &device);
    assert_eq!(st, 0);
    let (st, subdevice) = alloc(&mut node, &mut os, device, 0x2080, &[0; 4]);
    assert_eq!(st, 0);
    // no buffer: pages of its own
    let (st, own) = alloc(&mut node, &mut os, subdevice, rusd::CLASS, &[0; 8]);
    assert_eq!(st, 0);
    let own_pages = match node.classes.memory.find(client, own).unwrap().backing {
        Backing::System { pages, .. } => pages,
        other => panic!("{other:?}"),
    };
    // the GPU's buffer: made once
    os.events.clear();
    let buffer = node.rusd_buffer(&mut os, 0xb300, false, false).unwrap();
    assert_eq!(
        node.rusd_buffer(&mut os, 0xb300, false, false).unwrap(),
        buffer
    );
    assert_eq!(
        os.events,
        [format!(
            "os alloc-pages 1 1000 1 0 1 0 ffffffff = {:x}",
            buffer.pages
        )]
    );
    assert_ne!(buffer.pages, own_pages);
    os.events.clear();
    let (st, first) = alloc(&mut node, &mut os, subdevice, rusd::CLASS, &[0; 8]);
    assert_eq!(st, 0);
    let (st, second) = alloc(&mut node, &mut os, subdevice, rusd::CLASS, &[0; 8]);
    assert_eq!(st, 0);
    assert!(os.events.is_empty(), "{:?}", os.events);
    for handle in [first, second] {
        let object = node.classes.memory.find(client, handle).unwrap();
        assert_eq!(object.size, rusd::shared_data_bytes());
        assert!(matches!(object.backing, Backing::System { pages, .. } if pages == buffer.pages));
        assert_eq!(node.classes.rusd.object_gpu(client, handle), Some(0xb300));
    }
    // mapped read-only although read-write was asked (NVOS33 access 0)
    let mut map = [0u8; 0x38];
    map[0..4].copy_from_slice(&client.to_le_bytes());
    map[4..8].copy_from_slice(&subdevice.to_le_bytes());
    map[8..12].copy_from_slice(&first.to_le_bytes());
    map[24..32].copy_from_slice(&rusd::shared_data_bytes().to_le_bytes());
    map[48..52].copy_from_slice(&10u32.to_le_bytes());
    let (result, top) = run(
        &mut node,
        &mut os,
        &call(escape::RM_MAP_MEMORY),
        &map,
        &mut Vec::new(),
    );
    assert_eq!((result, word(&top, 40)), (0, 0));
    let mapped: Vec<&String> = os
        .events
        .iter()
        .filter(|e| e.starts_with("os user-map") || e.starts_with("os context"))
        .collect();
    assert_eq!(mapped.len(), 2, "{:?}", os.events);
    assert!(
        mapped[0].starts_with(&format!("os user-map {:x} 0 0 c70 1 =", buffer.pages)),
        "{}",
        mapped[0]
    );
    assert!(
        mapped[1].starts_with("os context ctl a 1 "),
        "{}",
        mapped[1]
    );
    // Regular 0x3e system memory mapped read-only (flags=1) passes 1 to user_map and 3 to add_context
    // per stock 580.178.04 rm_create_mmap_context (`_nv054155rm`: `MEMDESC_FLAGS_USER_READ_ONLY ? 1 : 3`).
    let mut sys_params = [0u8; crate::rmapi::memory::PARAMS];
    sys_params[0..4].copy_from_slice(&client.to_le_bytes());
    sys_params[0x08..0x0c].copy_from_slice(&0xc001u32.to_le_bytes());
    sys_params[0x18..0x1c].copy_from_slice(&0x3a00_0000u32.to_le_bytes());
    sys_params[0x40..0x48].copy_from_slice(&0x5000u64.to_le_bytes());
    let mut sys_req = [0u8; 48];
    sys_req[0..4].copy_from_slice(&client.to_le_bytes());
    sys_req[4..8].copy_from_slice(&device.to_le_bytes());
    sys_req[8..12].copy_from_slice(&0x5500_003eu32.to_le_bytes());
    sys_req[12..16].copy_from_slice(&crate::rmapi::memory::CLASS_SYSTEM.to_le_bytes());
    sys_req[16..24].copy_from_slice(&1u64.to_le_bytes());
    let (sys_rc, sys_top) = run(
        &mut node,
        &mut os,
        &call(escape::RM_ALLOC),
        &sys_req,
        &mut sys_params.to_vec(),
    );
    assert_eq!((sys_rc, word(&sys_top, 40)), (0, 0));
    let mut sys_map = [0u8; 0x38];
    sys_map[0..4].copy_from_slice(&client.to_le_bytes());
    sys_map[4..8].copy_from_slice(&device.to_le_bytes());
    sys_map[8..12].copy_from_slice(&0x5500_003eu32.to_le_bytes());
    sys_map[24..32].copy_from_slice(&0x5000u64.to_le_bytes());
    sys_map[44..48].copy_from_slice(&1u32.to_le_bytes()); // NVOS33_FLAGS_ACCESS_READ_ONLY
    sys_map[48..52].copy_from_slice(&10u32.to_le_bytes());
    os.events.clear();
    let (sm_rc, sm_top) = run(
        &mut node,
        &mut os,
        &call(escape::RM_MAP_MEMORY),
        &sys_map,
        &mut Vec::new(),
    );
    assert_eq!((sm_rc, word(&sm_top, 40)), (0, 0));
    assert!(os.events.iter().any(|e| e.contains(" 5000 1 =")));
    assert!(os
        .events
        .iter()
        .any(|e| e.starts_with("os context ctl a 3 ")));
    // the object with pages of its own maps read-only as well (every 0xde object, #702)
    map[8..12].copy_from_slice(&own.to_le_bytes());
    os.events.clear();
    let (result, top) = run(
        &mut node,
        &mut os,
        &call(escape::RM_MAP_MEMORY),
        &map,
        &mut Vec::new(),
    );
    assert_eq!((result, word(&top, 40)), (0, 0));
    assert!(os
        .events
        .iter()
        .any(|e| e.starts_with(&format!("os user-map {own_pages:x} 0 0 c70 1 ="))));
    // freeing every object keeps the buffer; the per-object pages go
    os.events.clear();
    for handle in [first, second, own] {
        let mut free = [0u8; 16];
        free[0..4].copy_from_slice(&client.to_le_bytes());
        free[4..8].copy_from_slice(&subdevice.to_le_bytes());
        free[8..12].copy_from_slice(&handle.to_le_bytes());
        let (result, top) = run(
            &mut node,
            &mut os,
            &call(escape::RM_FREE),
            &free,
            &mut Vec::new(),
        );
        assert_eq!((result, word(&top, 12)), (0, 0));
    }
    let frees: Vec<&String> = os
        .events
        .iter()
        .filter(|e| e.starts_with("os free-pages"))
        .collect();
    assert_eq!(frees, [&format!("os free-pages {own_pages:x} 4 0 0")]);
    assert!(node.classes.rusd.needs_reconcile());
    // GSP-RM may still write it: kept; otherwise freed, once
    node.rusd_release(&mut os, 0xb300, false);
    assert_eq!(node.classes.rusd.buffer(0xb300), None);
    os.events.clear();
    let again = node.rusd_buffer(&mut os, 0xb300, true, false).unwrap();
    assert_eq!(
        node.classes
            .rusd
            .buffer(0xb300)
            .unwrap()
            .default_interval_ms,
        rusd::poll_interval_tesla_ms()
    );
    os.events.clear();
    node.rusd_release(&mut os, 0xb300, true);
    node.rusd_release(&mut os, 0xb300, true);
    assert_eq!(
        os.events,
        [format!("os free-pages {:x} 1 1 0", again.pages)]
    );
}

/// RUSD under GSP-RM 580 (`rusd::Buffer::shadow`): the GPU's buffer is two pages (GSP-RM writes the second), and a
/// `0xde` object maps the first, the 620-layout shadow, `sizeof(NV00DE_SHARED_DATA)` of 620.73.04 long, only for a
/// file that negotiated R620 userspace. 580 userspace keeps pages of its own (no RUSD data, as before).
#[test]
fn rusd_shadow_buffer_is_mapped_by_r620_userspace_only() {
    use super::rusd;
    use nv_rs_abi::{RmApiVersion, Wire};
    let mut node = Box::new(Node::new());
    let mut os = Recorder::default();
    node.configure_version_for_test(false, true, b"580.178.04");
    node.gpus.add(v100()).unwrap();
    node.gpu_open(0).unwrap();
    let word = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let call = |owner: u64, escape| Call {
        caller: Caller {
            owner,
            pid: 0,
            admin: false,
            gpu_access: 1,
            pinned: false,
        },
        escape,
        control_node: true,
    };
    let (r620, r580) = (0x6200u64, 0x5800u64);
    for (owner, text) in [(r620, &b"620.73.04"[..]), (r580, &b"580.178.04"[..])] {
        let mut version_string = [0u8; 64];
        version_string[..text.len()].copy_from_slice(text);
        let mut buf = [0u8; 72];
        RmApiVersion {
            cmd: 0,
            reply: 0,
            version_string,
        }
        .encode(&mut buf)
        .unwrap();
        let (result, _) = run(
            &mut node,
            &mut os,
            &call(owner, super::system::ESC_CHECK_VERSION_STR),
            &buf,
            &mut Vec::new(),
        );
        assert_eq!(result, 0);
    }
    let buffer = node.rusd_buffer(&mut os, 0xb300, false, true).unwrap();
    assert!(buffer.shadow);
    assert!(os.events.iter().any(|e| e.starts_with("os alloc-pages 2 ")));
    // a buffer of the other kind is not handed out for the GPU
    assert_eq!(
        node.rusd_buffer(&mut os, 0xb300, false, false),
        Err(status::INVALID_STATE)
    );
    let mut objects = Vec::new();
    for owner in [r620, r580] {
        let (result, top) = run(
            &mut node,
            &mut os,
            &call(owner, escape::RM_ALLOC),
            &[0u8; 0x30],
            &mut Vec::new(),
        );
        assert_eq!((result, word(&top, 40)), (0, 0));
        let client = word(&top, 8);
        let mut alloc = |parent: u32, class: u32, params: &[u8]| {
            let mut request = [0u8; 0x30];
            request[0..4].copy_from_slice(&client.to_le_bytes());
            request[4..8].copy_from_slice(&parent.to_le_bytes());
            request[12..16].copy_from_slice(&class.to_le_bytes());
            request[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
            let (result, top) = run(
                &mut node,
                &mut os,
                &call(owner, escape::RM_ALLOC),
                &request,
                &mut params.to_vec(),
            );
            assert_eq!((result, word(&top, 40)), (0, 0));
            word(&top, 8)
        };
        let mut device = [0u8; 56];
        device[4..8].copy_from_slice(&client.to_le_bytes());
        device[48] = 2;
        let device = alloc(client, 0x80, &device);
        let subdevice = alloc(device, 0x2080, &[0; 4]);
        objects.push((client, alloc(subdevice, rusd::CLASS, &[0; 8])));
    }
    let (r620_object, r580_object) = (objects[0], objects[1]);
    let object = node
        .classes
        .memory
        .find(r620_object.0, r620_object.1)
        .unwrap();
    assert_eq!(object.size, 0xc70);
    assert!(matches!(object.backing, Backing::System { pages, .. } if pages == buffer.pages));
    assert_eq!(
        node.classes.rusd.object_gpu(r620_object.0, r620_object.1),
        Some(0xb300)
    );
    assert_eq!(node.classes.rusd.mapped_shadows().count(), 1);
    let object = node
        .classes
        .memory
        .find(r580_object.0, r580_object.1)
        .unwrap();
    assert!(!matches!(object.backing, Backing::System { pages, .. } if pages == buffer.pages));
    assert_eq!(
        node.classes.rusd.object_gpu(r580_object.0, r580_object.1),
        None
    );
    assert!(!node.classes.rusd.r620_caller);
}
