//! Replays captured requests of the original driver (libcuda on an eight-V100 system)
//! through the control node and compares the replies with the captured replies.
//!
//! Reference: `NV_RS_RMAPI_CAPTURE`, one or more ':'-separated files in the format of
//! `analysis-580.178.04/reports/cuda-compute-exact-allocation-ioctl-payloads.jsonl`
//! (escape block and parameter block before and after each ioctl). These are observations
//! of the original, not executions of it; they cover only what libcuda happened to send.
//!
//! The node is given a description of the capture machine (`capture_machine`). What
//! legitimately differs is handled explicitly:
//!
//! * Client handles. The original generates `0xc1d00000 | index` from a system-wide
//!   counter; the capture started at whatever that counter was. Captured handles are
//!   translated to the ones this server generates, in requests and back in replies.
//! * `gpuFlags` bit 0 (IN_USE) of 0x202 and 0x205. The original did not set it for a
//!   device allocation on the oracle's constructed GPU, so its producer (`_nv030934rm`)
//!   reads state of the initialized GPU that this module does not have; the bit is masked.
//! * Requests on objects or classes that have no body yet are not replayed; they are
//!   counted and listed.
//!
//! Slice 3 adds the class list, the host capabilities, the PCIe atomics words and the two
//! RC watchdog requests, and the control cache: the node answers cacheable commands from
//! its cache exactly where the original did, so a stale or misfiled entry would show as a
//! difference. The host bridge of the capture machine is not an NVIDIA one and its chipset
//! object is the constructor's (I/O coherent), which is what the captured 0x801402 reply
//! (three zero bytes) is compared against.
//!
//! Slice 6 adds the channel phase of the newest capture: the groups (0xa06c), the context
//! share (0x9067), the 32 channels (0xc36f) with their engine objects (0xc3c0, 0xc3b5), the
//! OS event escapes (0xce, 0xcf) and the event objects (0x79) made through a device node,
//! and the controls 0x80170d, 0x906f0101, 0xc36f0108, 0x20801218, 0xa06c0101, 0xa06c0103
//! and 0xa06c0105, then every free. The hardware side is `channel_tests::RecordingEngine`
//! (nothing is compared against its log here; the capture holds no hardware effects).
//! Inputs and masks of that phase, each explicit in the code below:
//!
//! * Kernel channel occupancy. The first token of the capture is 0x10: the kernel channels
//!   of that GPU (RM's two, the watchdog's, UVM's twelve) held the first two blocks of
//!   eight ids. The engine is told so (`channel_blocks = 0b11`); all 32 tokens are then
//!   compared exactly.
//! * The unique-id counter (`cid` at +0x84 of the channel parameters). It is system-wide
//!   and was at 0x63d when libcuda started; the difference to this node's counter is taken
//!   from the first channel and must then hold for all 32 (the one-id gap per group is
//!   therefore compared).
//! * `data` of the 0x79 parameters. The original returns the kernel address of its event
//!   record; the node returns a cookie. Compared: both are non-zero and neither is the
//!   descriptor number that was sent.
//! * 0xea7000, the reply of 0x20801218: the sum over the context buffers of the capture
//!   machine, which the engine is given as one buffer list with that sum (an input; what
//!   is compared is that the handler finds the channel and reports the provider's sum).
//! * The nested buffers of 0x80170d are not in the capture. The handle list sent is taken
//!   to be the channel allocated just before (the public caller does that); the channel id
//!   the node writes is compared with the token the capture shows for that channel later.
//! * What the UVM node does for RM is taken from the capture's UVM records, because that
//!   node is not replayed here: `UVM_REGISTER_GPU_VASPACE` registers a page directory for
//!   the address space (its address is not in the capture and is invented),
//!   `UVM_REGISTER_CHANNEL` sets a channel's context-bound flag and
//!   `UVM_UNREGISTER_CHANNEL` clears it.
//!
//! Not replayed from that phase: 0xc361 (no class body), 0x83de and 0x83de0309,
//! 0x20801210, 0x801909.
//!
//! Since slice 2 the device (0x80), subdevice (0x2080), BinaryApi (0x2081) and
//! confidential-compute (0xcb33) objects of the capture are allocated here too, with the
//! handles libcuda chose, and the commands of `gpu::IMPLEMENTED` are replayed on them. The
//! capture's GPUs were fully initialized; the replies of these commands do not depend on
//! that, which is what the comparison shows.
use super::channel::{self, ContextBuffer, PageDir};
use super::channel_tests::RecordingEngine;
use super::client::{self, AttachedGpu, IdFlags, UserWrites};
use super::escape;
use super::event;
use super::gpu::{self, GpuFacts};
use super::memory::{self, Backing, MappingContext, OsMemory, OsToken, VideoRegion};
use super::node::{Call, ControlNode, Step};
use super::providers::class_db::DisplayFuse;
use super::providers::kernel_ce::{self, CeMapping};
use super::server::Caller;
use super::system::{self, Gpu};
use nv_rs_abi::{CardInfo, NvStatus, PciInfo};
extern crate std;
use std::{collections::BTreeMap, string::String, vec::Vec};

/// PCI facts of the capture machine (bus, interrupt line, BAR0, BAR1 of its eight Tesla
/// V100s, in probe order) and the per-GPU values the id-info controls report for them.
/// They are inputs, not results: the code under test formats them.
fn capture_machine(node: &mut ControlNode<16, 512>) {
    let facts: [(u8, u16, u64, u64); 8] = [
        (0x1a, 0xd3, 0xa900_0000, 0x3870_0000_0000),
        (0x1b, 0xd4, 0xa800_0000, 0x3860_0000_0000),
        (0x3d, 0xd5, 0xb700_0000, 0x38b0_0000_0000),
        (0x3e, 0xd6, 0xb600_0000, 0x38a0_0000_0000),
        (0x88, 0xd7, 0xdf00_0000, 0x3970_0000_0000),
        (0x89, 0xd8, 0xde00_0000, 0x3960_0000_0000),
        (0xb2, 0xd9, 0xed00_0000, 0x39b0_0000_0000),
        (0xb3, 0xda, 0xec00_0000, 0x39a0_0000_0000),
    ];
    // NVreg_ImexChannelCount of the capture machine (/proc/driver/nvidia/params).
    node.gpus.imex_channels = 2048;
    for (index, (bus, irq, bar0, bar1)) in facts.into_iter().enumerate() {
        let gpu_id = u32::from(bus) << 8;
        node.gpus
            .add(Gpu {
                card: CardInfo {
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
                    interrupt_line: irq,
                    reg_address: bar0,
                    reg_size: 0x100_0000,
                    fb_address: bar1,
                    fb_size: 0x8_0000_0000,
                    minor_number: index as u32,
                    dev_name: [0; 10],
                },
                extra: 0,
                excluded: false,
                attached: Some(AttachedGpu {
                    gpu_id,
                    gpu_instance: index as u32,
                    device_instance: index as u32,
                    subdevice_instance: 0,
                    board_id: gpu_id,
                    numa_id: client::INVALID_ID,
                    sli_status: 0x2000_0000,
                    flags: IdFlags {
                        bit4: true,
                        ..IdFlags::default()
                    },
                }),
                // PMC_BOOT_0 of a V100 and the PCI identity of the capture machine's
                // GPUs (sysfs: device 0x1db5, subsystem 10de:1249, revision 0xa1).
                facts: Some(v100_facts()),
                opens: 1,
            })
            .unwrap();
    }
}

/// The capture's GPUs were initialized, so their class databases had been through the
/// missing-engine sweep of PreInit. The Jtag and display-fuse words are those the physical
/// transcript of `0000:b3:00.0` (one of the eight) shows at attach (0x1373a0 = 0xa,
/// 0x21c04 = 1); the other seven boards are the same model and are assumed to read the
/// same, which the comparison of each GPU's captured class list then tests.
fn v100_facts() -> GpuFacts {
    let mut facts = GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0x1249_10de, 0xa1);
    facts.display_fuse = Some(DisplayFuse { jtag: 0xa, fuse: 1 });
    facts.swept = true;
    // The range the original's physical memory allocator manages on this board model: the
    // first framebuffer region of the memory oracle's world (the registers of
    // `0000:b3:00.0`; the eight boards are the same model with 32 GiB).
    facts.video = Some(VideoRegion {
        base: 0,
        last: 0x7_eef5_ffff,
    });
    facts
}

/// The operating-system side for the replay. A mapping gets the address the capture shows
/// (host physical addresses and the BAR1 address of the capture machine: inputs taken from
/// the capture, not results); everything else succeeds.
#[derive(Default)]
struct CaptureOs {
    address: u64,
    tokens: u64,
}

impl OsMemory for CaptureOs {
    fn alloc_pages(
        &mut self,
        _: u32,
        _: u64,
        _: u64,
        _: bool,
        _: u32,
        _: i32,
    ) -> Result<OsToken, NvStatus> {
        self.tokens += 1;
        Ok(self.tokens)
    }
    fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {}
    fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
        Ok(())
    }
    fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
    fn user_map(&mut self, _: OsToken, _: u64, _: u32, _: u64, _: u32) -> Result<u64, NvStatus> {
        Ok(self.address)
    }
    fn user_unmap(&mut self, _: OsToken, _: u64) {}
    fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
        Some(0)
    }
    fn add_context(&mut self, _: &MappingContext) -> NvStatus {
        NvStatus(0)
    }
    fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
        self.tokens += 1;
        Ok(self.tokens)
    }
    fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
    fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
        NvStatus(0x1e)
    }
    fn register_user_pages(
        &mut self,
        _: u32,
        lock: OsToken,
        _: u64,
        _: bool,
    ) -> Result<OsToken, NvStatus> {
        Ok(lock)
    }
    fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
    fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
        NvStatus(0)
    }
    fn flush_gpu_cache(&mut self, _: u32) {}
    fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
        Ok(self.address)
    }
    fn unmap_video(&mut self, _: u32, _: u64) {}
    fn kernel_write(&mut self, _: u32, _: OsToken, _: u64, _: &[u8]) -> NvStatus {
        NvStatus(0)
    }
}

/// UVM ioctl numbers of the capture whose effect on RM state is applied here.
const UVM_REGISTER_GPU_VASPACE: u32 = 0x19;
const UVM_REGISTER_CHANNEL: u32 = 0x1b;
const UVM_UNREGISTER_CHANNEL: u32 = 0x1c;

/// Classes with a constructor: their captured allocations are replayed.
const GPU_CLASSES: [u32; 15] = [
    channel::CLASS_GROUP,
    channel::CLASS_SHARE,
    channel::CLASS_CHANNEL,
    channel::CLASS_COMPUTE,
    channel::CLASS_COPY,
    event::CLASS_OS_EVENT,
    memory::CLASS_VIDEO,
    memory::CLASS_SYSTEM,
    memory::CLASS_VIRTUAL,
    gpu::CLASS_DEVICE,
    gpu::CLASS_SUBDEVICE,
    gpu::CLASS_BINARY_API,
    gpu::CLASS_CONFIDENTIAL_COMPUTE,
    super::vaspace::CLASS_VASPACE,
    super::vaspace::CLASS_THIRD_PARTY_P2P,
];

/// A PCE-LCE register image that leaves exactly the logical copy engines of `mask`
/// unstubbed. The capture machine's registers were not recorded, so the image is rebuilt
/// from the engine mask each GPU reported in its own 0x20802a0a reply (offset 128): an
/// input taken from the capture, against which the captured engine list is then compared.
fn ce_mapping(mask: u32) -> CeMapping {
    let mut mapping = CeMapping {
        pce2lce: [0xf; kernel_ce::PCE_COUNT],
        grce: [0; kernel_ce::GRCE_COUNT],
    };
    let present = (0..kernel_ce::LCE_COUNT as u32).filter(|lce| mask >> lce & 1 != 0);
    for (word, lce) in mapping.pce2lce.iter_mut().zip(present) {
        *word = lce;
    }
    mapping
}

fn field<'a>(line: &'a str, key: &str) -> &'a str {
    let pattern = std::format!("\"{key}\":");
    let Some(start) = line.find(&pattern) else {
        return "";
    };
    let rest = line[start + pattern.len()..].trim_start();
    if let Some(text) = rest.strip_prefix('"') {
        &text[..text.find('"').unwrap()]
    } else {
        let end = rest.find([',', '}']).unwrap();
        rest[..end].trim()
    }
}
fn hex(text: &str) -> Vec<u8> {
    (0..text.len() / 2)
        .map(|index| u8::from_str_radix(&text[2 * index..2 * index + 2], 16).unwrap())
        .collect()
}
fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn set_word(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

#[derive(Default)]
struct Tally {
    replayed: BTreeMap<String, usize>,
    skipped: BTreeMap<String, usize>,
    masked_bits: usize,
}

fn replay(path: &str, tally: &mut Tally) {
    let text = std::fs::read_to_string(path).unwrap();
    let mut node = std::boxed::Box::new(ControlNode::<16, 512>::new());
    capture_machine(&mut node);
    let mut os = CaptureOs::default();
    let mut engine = RecordingEngine::default();
    // Input: the kernel channels of the capture's GPU held ids 0..=0xf.
    engine.kernel.channel_blocks = 0b11;
    // Input: a context buffer list whose sum by the rule of 0x20801218 is the capture
    // machine's 0xea7000.
    engine.buffers = std::vec![ContextBuffer {
        size: 0xea_6000,
        alignment: 0x1000,
    }];
    // Difference between the capture's unique-id counter and this node's.
    let mut cid_base: Option<u32> = None;
    // The channel allocated last (captured handle), and the channel ids 0x80170d wrote.
    let mut last_channel = 0u32;
    let mut listed: BTreeMap<u32, u32> = BTreeMap::new();
    // In the capture the allocator's first 4 MiB of each GPU were held before libcuda's
    // first request (the page-tree chunks of the UVM driver, which registers the GPU
    // first): an input taken from the capture. With it the offsets of all later video
    // memory requests are compared exactly.
    for bus in [0x1au32, 0x1b, 0x3d, 0x3e, 0x88, 0x89, 0xb2, 0xb3] {
        node.classes
            .memory
            .insert(memory::Object {
                client: 0,
                handle: 0,
                gpu: bus << 8,
                size: 0x40_0000,
                backing: Backing::Video {
                    offset: 0,
                    bytes: 0x40_0000,
                    page: 0x20_0000,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
    }
    let caller = Caller {
        owner: 1,
        pid: 0,
        admin: false,
        // libcuda holds the device node of every GPU open (strace of the capture run).
        gpu_access: 0xff,
        pinned: false,
    };
    // Captured client handle -> handle of this server.
    let mut clients: BTreeMap<u32, u32> = BTreeMap::new();
    // Objects the original created under those clients (classes without a body here).
    let mut foreign: Vec<(u32, u32)> = Vec::new();
    // Engine masks of the successive 0x20802a0a replies (see `ce_mapping`); libcuda asks
    // for the engine list of a GPU before its copy-engine capabilities, once each.
    let mut ce_masks = text.lines().filter_map(|line| {
        let request =
            u32::from_str_radix(field(line, "request").trim_start_matches("0x"), 16).unwrap();
        let before = hex(field(line, "before"));
        let after = hex(field(line, "params_after"));
        (request & 0xff == escape::RM_CONTROL
            && word(&before, 8) == 0x2080_2a0a
            && after.len() >= 132)
            .then(|| word(&after, 128))
    });
    for (number, line) in text.lines().enumerate() {
        let request =
            u32::from_str_radix(field(line, "request").trim_start_matches("0x"), 16).unwrap();
        let (escape_number, size) = (request & 0xff, (request >> 16 & 0x3fff) as usize);
        let before = hex(field(line, "before"));
        let after = hex(field(line, "after"));
        let control_node = field(line, "device") == "/dev/nvidiactl";
        // User pages registered through a device node (class 0x71).
        let user_pages = !control_node
            && escape_number == escape::RM_ALLOC_MEMORY
            && field(line, "device") != "/dev/nvidia-uvm"
            && word(&before, 12) == memory::CLASS_OS_DESCRIPTOR
            // (only where the capture recorded the device's allocation, so that it exists)
            && clients
                .get(&word(&before, 0))
                .is_some_and(|ours| node.classes.find(*ours, word(&before, 4)).is_some());
        if field(line, "device") == "/dev/nvidia-uvm" {
            // What the UVM node does for RM (see the module text). Client and object
            // handles sit at the same place in the three requests' first words.
            let handles = |offset: usize| {
                let ours = clients.get(&word(&before, offset)).copied();
                ours.map(|ours| (ours, word(&before, offset + 4)))
            };
            match escape_number {
                UVM_REGISTER_GPU_VASPACE if before.len() >= 28 => {
                    if let Some((ours, space)) = handles(20) {
                        let _ = node.classes.set_page_directory(
                            ours,
                            space,
                            Some(PageDir {
                                address: 0x7_fdf6_4000,
                                entries: 4,
                                sysmem: false,
                            }),
                        );
                    }
                }
                UVM_REGISTER_CHANNEL if before.len() >= 28 => {
                    if let Some((ours, handle)) = handles(20) {
                        node.classes.channels.set_context_bound(ours, handle, true);
                    }
                }
                UVM_UNREGISTER_CHANNEL if before.len() >= 24 => {
                    if let Some((ours, handle)) = handles(16) {
                        node.classes.channels.set_context_bound(ours, handle, false);
                    }
                }
                _ => {}
            }
        }
        // Requests libcuda sends through a device node that have a body here: the OS
        // event escapes, and event objects whose client and source exist in this node.
        let device_event = !control_node
            && field(line, "device") != "/dev/nvidia-uvm"
            && (matches!(
                escape_number,
                event::ESC_ALLOC_OS_EVENT | event::ESC_FREE_OS_EVENT
            ) && clients.contains_key(&word(&before, 0))
                || escape_number == escape::RM_ALLOC
                    && word(&before, 12) == event::CLASS_OS_EVENT
                    && hex(field(line, "params_before")).len() >= event::PARAMS
                    && clients
                        .get(&word(&before, 0))
                        .is_some_and(|ours| node.classes.find(*ours, word(&before, 4)).is_some()));
        if !control_node && !user_pages && !device_event {
            // Objects made through a device node (events, user memory): hRoot and
            // hObjectNew sit at 0 and 8 in both NVOS02 and NVOS64.
            if matches!(escape_number, escape::RM_ALLOC | escape::RM_ALLOC_MEMORY)
                && field(line, "device") != "/dev/nvidia-uvm"
            {
                foreign.push((word(&after, 0), word(&after, 8)));
            }
            *tally.skipped.entry("other node".into()).or_default() += 1;
            continue;
        }
        assert_eq!(before.len(), size, "record {number}");
        let params_before = hex(field(line, "params_before"));
        let params_after = hex(field(line, "params_after"));
        let returned: i32 = field(line, "return").parse().unwrap();
        let mut top = before.clone();
        let label;
        let mut params_mask: Vec<(usize, u32)> = Vec::new();
        let mut translate_params = false;
        let mut translate_share = false;
        let mut nested: Vec<u8> = Vec::new();
        match escape_number {
            system::ESC_SYS_PARAMS => label = String::from("escape 0xd6 SYS_PARAMS"),
            system::ESC_CARD_INFO => label = String::from("escape 0xc8 CARD_INFO"),
            escape::RM_ALLOC => {
                let class = word(&before, 12);
                // The two older captures did not record allocation parameters; the
                // objects of those runs stay unreplayed.
                let recorded = crate::resources::parameter_size(class, word(&before, 16) != 0)
                    .is_ok_and(|size| params_before.len() >= size as usize);
                // A channel-class or event object needs its parent in this node.
                let parent_known = !(GPU_CLASSES[..6].contains(&class))
                    || clients
                        .get(&word(&before, 0))
                        .is_some_and(|ours| node.classes.find(*ours, word(&before, 4)).is_some());
                if GPU_CLASSES.contains(&class)
                    && recorded
                    && parent_known
                    && clients.contains_key(&word(&before, 0))
                {
                    // hRoot, and the parent when it is the client itself.
                    let ours = clients[&word(&before, 0)];
                    set_word(&mut top, 0, ours);
                    if word(&before, 4) == word(&before, 0) {
                        set_word(&mut top, 4, ours);
                    }
                    // hClientShare of the device parameters.
                    translate_share = class == gpu::CLASS_DEVICE;
                    // hParentClient of the event parameters.
                    translate_params = class == event::CLASS_OS_EVENT;
                    label = std::format!("alloc class {class:#06x}");
                } else if !escape::is_client_class(class) {
                    if word(&after, 40) == 0 {
                        foreign.push((word(&after, 0), word(&after, 8)));
                    }
                    *tally
                        .skipped
                        .entry(std::format!("alloc class {class:#06x}"))
                        .or_default() += 1;
                    continue;
                } else {
                    label = String::from("alloc NV01_ROOT");
                }
            }
            escape::RM_FREE => {
                let (root, object) = (word(&before, 0), word(&before, 8));
                let Some(ours) = clients.get(&root).copied() else {
                    panic!("record {number}: free under an unknown client");
                };
                if foreign.contains(&(root, object)) {
                    foreign.retain(|entry| *entry != (root, object));
                    *tally
                        .skipped
                        .entry("free of an object without a body".into())
                        .or_default() += 1;
                    continue;
                }
                label = String::from(if object == root {
                    "free client"
                } else if node.classes.find(ours, object).is_some() {
                    "free of a GPU-bound object"
                } else {
                    "free of a handle that names nothing"
                });
                set_word(&mut top, 0, ours);
                set_word(
                    &mut top,
                    4,
                    clients
                        .get(&word(&before, 4))
                        .copied()
                        .unwrap_or(word(&before, 4)),
                );
                if object == root {
                    set_word(&mut top, 8, ours);
                }
            }
            escape::RM_ALLOC_MEMORY => {
                set_word(&mut top, 0, clients[&word(&before, 0)]);
                label = String::from("alloc class 0x0071 (NV_ESC_RM_ALLOC_MEMORY)");
            }
            escape::RM_MAP_MEMORY
            | escape::RM_UNMAP_MEMORY
            | escape::RM_UPDATE_DEVICE_MAPPING_INFO => {
                let (root, object) = (word(&before, 0), word(&before, 8));
                let known = clients
                    .get(&root)
                    .is_some_and(|ours| node.classes.memory.find(*ours, object).is_some());
                if !known {
                    *tally
                        .skipped
                        .entry(std::format!(
                            "escape {escape_number:#x} on an object without a body"
                        ))
                        .or_default() += 1;
                    continue;
                }
                set_word(&mut top, 0, clients[&root]);
                // The address the original returned for this mapping.
                if escape_number == escape::RM_MAP_MEMORY {
                    os.address = u64::from_le_bytes(after[32..40].try_into().unwrap());
                }
                label = std::format!("escape {escape_number:#x}");
            }
            escape::RM_CONTROL => {
                let (root, object, cmd) = (word(&before, 0), word(&before, 4), word(&before, 8));
                // 0xd01 on the client names the object it asks about in its parameters.
                let about_memory = object == root
                    && cmd == memory::CMD_ADDR_SPACE_TYPE
                    && params_before.len() >= 4
                    && clients.get(&root).is_some_and(|ours| {
                        node.classes
                            .memory
                            .find(*ours, word(&params_before, 0))
                            .is_some()
                    });
                let on_gpu_object = about_memory
                    || object != root
                        && gpu::IMPLEMENTED.contains(&cmd)
                        && clients
                            .get(&root)
                            .is_some_and(|ours| node.classes.find(*ours, object).is_some());
                // Commands that name a channel in their parameters or nested buffers.
                let channel_known = |handle: u32| {
                    clients
                        .get(&root)
                        .is_some_and(|ours| node.classes.channels.channel(*ours, handle).is_some())
                };
                let on_gpu_object = on_gpu_object
                    && (cmd != channel::CMD_CTX_BUFFER_SIZE
                        || channel_known(word(&params_before, 0)))
                    && (cmd != channel::CMD_CHANNEL_LIST || channel_known(last_channel))
                    // (an engine object the older captures did not record is not here)
                    && (cmd != channel::CMD_CLASS_ENGINE_ID
                        || clients.get(&root).is_some_and(|ours| {
                            node.classes
                                .channels
                                .object(*ours, word(&params_before, 0))
                                .is_some()
                        }));
                let on_gpu_object = on_gpu_object
                    && (about_memory
                        || !matches!(
                            cmd,
                            memory::CMD_P2P_REGISTER_VIDMEM | memory::CMD_P2P_UNREGISTER_VIDMEM
                        )
                        || clients.get(&root).is_some_and(|ours| {
                            node.classes
                                .memory
                                .find(*ours, word(&params_before, 0))
                                .is_some()
                        }));
                if !on_gpu_object && (object != root || !client::IMPLEMENTED.contains(&cmd)) {
                    let kind = if object == root {
                        "client"
                    } else {
                        "other object"
                    };
                    *tally
                        .skipped
                        .entry(std::format!("control {cmd:#x} on {kind}"))
                        .or_default() += 1;
                    continue;
                }
                let ours = clients[&root];
                set_word(&mut top, 0, ours);
                if object == root {
                    set_word(&mut top, 4, ours);
                }
                if cmd == gpu::CMD_ENGINES {
                    let gpu_id = node.classes.find(ours, object).unwrap().gpu_id;
                    let mask = ce_masks.next().expect("a 0x20802a0a reply for this GPU");
                    node.gpus.facts_mut(gpu_id).unwrap().ce =
                        gpu::CeState::Loaded(ce_mapping(mask));
                }
                label = std::format!("control {cmd:#x}");
                if cmd == channel::CMD_CHANNEL_LIST {
                    // Input: the handle list names the channel allocated just before.
                    assert_eq!(word(&params_before, 0), 1, "record {number}");
                    nested = last_channel.to_le_bytes().to_vec();
                }
                match cmd {
                    client::CMD_ID_INFO | client::CMD_ID_INFO_V2 => params_mask.push((4, 1)),
                    client::CMD_SET_INHERITED_SHARE_POLICY => translate_params = true,
                    _ => {}
                }
            }
            event::ESC_ALLOC_OS_EVENT | event::ESC_FREE_OS_EVENT => {
                set_word(&mut top, 0, clients[&word(&before, 0)]);
                label = std::format!("escape {escape_number:#x} (OS event)");
            }
            other => {
                *tally
                    .skipped
                    .entry(std::format!("escape {other:#x}"))
                    .or_default() += 1;
                continue;
            }
        }
        let mut params = params_before.clone();
        if translate_params && word(&params, 0) == word(&before, 0) {
            let ours = clients[&word(&before, 0)];
            set_word(&mut params, 0, ours);
        }
        if translate_share && params.len() >= 8 && word(&params, 4) == word(&before, 0) {
            set_word(&mut params, 4, clients[&word(&before, 0)]);
        }
        let mut writes = UserWrites::default();
        let call = Call {
            caller,
            escape: escape_number,
            control_node,
        };
        let result = match node.prepare(&call, &mut top) {
            Step::Finish(result) => result,
            Step::Copy { len, .. } => {
                assert!(
                    params.len() >= len,
                    "record {number}: capture holds {} of {len} bytes",
                    params.len()
                );
                node.execute_test_ioctl(
                    &mut os,
                    &mut engine,
                    &call,
                    &mut top,
                    &mut params[..len],
                    &mut nested,
                    &mut writes,
                )
            }
        };
        assert_eq!(result, returned, "record {number} {label}");
        // Translate this server's handles back before comparing.
        let mut expected = after.clone();
        match escape_number {
            escape::RM_ALLOC if label == "alloc NV01_ROOT" => {
                clients.insert(word(&after, 8), word(&top, 8));
                set_word(&mut top, 8, word(&after, 8));
            }
            escape::RM_ALLOC => top[..8].copy_from_slice(&before[..8]),
            event::ESC_ALLOC_OS_EVENT | event::ESC_FREE_OS_EVENT => {
                top[..4].copy_from_slice(&before[..4])
            }
            escape::RM_ALLOC_MEMORY
            | escape::RM_MAP_MEMORY
            | escape::RM_UNMAP_MEMORY
            | escape::RM_UPDATE_DEVICE_MAPPING_INFO => top[..4].copy_from_slice(&before[..4]),
            escape::RM_FREE | escape::RM_CONTROL => {
                top[..12].copy_from_slice(&before[..12]);
                if escape_number == escape::RM_CONTROL {
                    top[..8].copy_from_slice(&before[..8]);
                    top[8..12].copy_from_slice(&before[8..12]);
                }
            }
            _ => {}
        }
        if translate_params && word(&params_before, 0) == word(&before, 0) {
            let captured = word(&params_before, 0);
            set_word(&mut params, 0, captured);
        }
        if translate_share && params.len() >= 8 {
            set_word(&mut params, 4, word(&params_before, 4));
        }
        if label == "alloc NV01_ROOT" && params.len() >= 4 {
            let captured = word(&params_after, 0);
            set_word(&mut params, 0, captured);
        }
        let mut params_expected = params_after.clone();
        if escape_number == escape::RM_ALLOC && returned == 0 && word(&after, 40) == 0 {
            match word(&before, 12) {
                channel::CLASS_CHANNEL => {
                    // The unique id: equal up to the counter base, fixed by the first
                    // channel.
                    let (ours, theirs) = (word(&params, 0x84), word(&params_after, 0x84));
                    let base = *cid_base.get_or_insert(theirs.wrapping_sub(ours));
                    assert_eq!(ours.wrapping_add(base), theirs, "record {number}: cid");
                    set_word(&mut params, 0x84, theirs);
                    last_channel = word(&before, 8);
                }
                event::CLASS_OS_EVENT => {
                    // `data`: a kernel address there, a cookie here; neither is the
                    // descriptor number that was sent.
                    let data = |block: &[u8]| u64::from_le_bytes(block[16..24].try_into().unwrap());
                    let sent = data(&params_before);
                    assert!(
                        data(&params) != 0 && data(&params) != sent,
                        "record {number}"
                    );
                    assert!(data(&params_after) != 0 && data(&params_after) != sent);
                    params[16..24].copy_from_slice(&params_after[16..24]);
                }
                _ => {}
            }
        }
        if escape_number == escape::RM_CONTROL {
            match word(&before, 8) {
                channel::CMD_CHANNEL_LIST => {
                    listed.insert(last_channel, word(&nested, 0));
                }
                channel::CMD_WORK_SUBMIT_TOKEN => {
                    // The id 0x80170d wrote for this channel is the captured token.
                    assert_eq!(
                        listed.get(&word(&before, 4)).copied(),
                        Some(word(&params_after, 0)),
                        "record {number}"
                    );
                }
                _ => {}
            }
        }
        for (offset, mask) in &params_mask {
            let (ours, theirs) = (word(&params, *offset), word(&params_expected, *offset));
            tally.masked_bits += ((ours ^ theirs) & mask).count_ones() as usize;
            set_word(&mut params, *offset, ours & !mask);
            set_word(&mut params_expected, *offset, theirs & !mask);
        }
        if escape_number == escape::RM_FREE && word(&before, 8) == word(&before, 0) {
            clients.remove(&word(&before, 0));
            expected[..12].copy_from_slice(&after[..12]);
        }
        assert_eq!(top, expected, "record {number} {label}: escape block");
        assert_eq!(
            params[..params_expected.len().min(params.len())],
            params_expected[..params_expected.len().min(params.len())],
            "record {number} {label}: parameter block"
        );
        if escape_number == escape::RM_CONTROL && word(&before, 8) == client::CMD_BUILD_VERSION {
            // The capture does not hold the three string buffers; only their destinations
            // can be compared with the pointers the caller passed.
            assert_eq!(writes.count, 3, "record {number}");
            for (index, write) in writes.writes.iter().enumerate() {
                let pointer = u64::from_le_bytes(
                    params_before[8 + 8 * index..16 + 8 * index]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(write.address, pointer, "record {number}");
            }
        }
        *tally.replayed.entry(label).or_default() += 1;
    }
}

#[test]
#[ignore = "needs NV_RS_RMAPI_CAPTURE (captured ioctl payloads of the original)"]
fn captured_client_level_requests() {
    let paths = std::env::var("NV_RS_RMAPI_CAPTURE").expect("NV_RS_RMAPI_CAPTURE");
    let mut tally = Tally::default();
    for path in paths.split(':') {
        replay(path, &mut tally);
    }
    let replayed: usize = tally.replayed.values().sum();
    let skipped: usize = tally.skipped.values().sum();
    std::println!("rmapi replay: {replayed} requests compared, {skipped} not replayed, {} masked bit differences", tally.masked_bits);
    for (label, count) in &tally.replayed {
        std::println!("rmapi replay compared: {count} x {label}");
    }
    for (label, count) in &tally.skipped {
        std::println!("rmapi replay skipped: {count} x {label}");
    }
    assert!(replayed >= 100);
}

/// One escape on a test node: (node, file owner, escape, escape block, parameters) -> return value.
type RunEscape<'a> =
    dyn FnMut(&mut ControlNode<16, 512>, u64, u32, &mut [u8], &mut [u8]) -> i32 + 'a;

/// IN_USE of the GPU id info follows `gpuIsInUse`: a file with the GPU attached (`NV_ESC_ATTACH_GPUS_TO_FD` ->
/// `nvidia_dev_get` -> `externalKernelClientCount`) holds it until that file is closed, before any device exists
/// (libcuda asks for the id info right after attaching; the stock 615 capture shows IN_USE set there).
#[test]
fn id_info_in_use_follows_attached_files() {
    let mut node = std::boxed::Box::new(ControlNode::<16, 512>::new());
    capture_machine(&mut node);
    let mut os = CaptureOs::default();
    let mut engine = RecordingEngine::default();
    let caller = |owner| Caller {
        owner,
        pid: 0,
        admin: false,
        gpu_access: 0xff,
        pinned: false,
    };
    let mut run = |node: &mut ControlNode<16, 512>,
                   owner: u64,
                   escape_number: u32,
                   top: &mut [u8],
                   params: &mut [u8]| {
        let call = Call {
            caller: caller(owner),
            escape: escape_number,
            control_node: true,
        };
        let mut writes = UserWrites::default();
        let mut nested = Vec::new();
        match node.prepare(&call, top) {
            Step::Finish(result) => result,
            Step::Copy { len, .. } => node.execute_full(
                &mut os,
                &mut engine,
                &call,
                top,
                &mut params[..len],
                &mut nested,
                &mut writes,
            ),
        }
    };
    // a client of file 1
    let mut alloc = [0u8; 48];
    assert_eq!(run(&mut node, 1, escape::RM_ALLOC, &mut alloc, &mut []), 0);
    assert_eq!(word(&alloc, 40), 0);
    let client_handle = word(&alloc, 8);
    let id_info = |node: &mut ControlNode<16, 512>, run: &mut RunEscape<'_>, gpu_id: u32| {
        let mut params = [0u8; 32];
        set_word(&mut params, 0, gpu_id);
        let mut top = [0u8; 32];
        set_word(&mut top, 0, client_handle);
        set_word(&mut top, 4, client_handle);
        set_word(&mut top, 8, client::CMD_ID_INFO_V2);
        top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        set_word(&mut top, 24, 32);
        assert_eq!(run(node, 1, escape::RM_CONTROL, &mut top, &mut params), 0);
        assert_eq!(word(&top, 28), 0);
        word(&params, 4) & 1
    };
    assert_eq!(id_info(&mut node, &mut run, 0x1b00), 0);
    // file 2 attaches the second GPU (0x1b00, instance 1)
    let mut attach = [0u8; 32 * 4];
    set_word(&mut attach, 0, 0x1b00);
    assert_eq!(
        run(
            &mut node,
            2,
            system::ESC_ATTACH_GPUS_TO_FD,
            &mut attach,
            &mut []
        ),
        0
    );
    assert_eq!(id_info(&mut node, &mut run, 0x1b00), 1);
    assert_eq!(id_info(&mut node, &mut run, 0x1a00), 0);
    // closing file 2 lets the GPU go
    node.close(2);
    assert_eq!(id_info(&mut node, &mut run, 0x1b00), 0);
    // a removed GPU leaves the files that attached it: a GPU added later under its id is not held by them
    let mut attach = [0u8; 32 * 4];
    set_word(&mut attach, 0, 0x1b00);
    assert_eq!(
        run(
            &mut node,
            3,
            system::ESC_ATTACH_GPUS_TO_FD,
            &mut attach,
            &mut []
        ),
        0
    );
    assert_eq!(id_info(&mut node, &mut run, 0x1b00), 1);
    node.forget_attachments(0x1b00);
    assert_eq!(id_info(&mut node, &mut run, 0x1b00), 0);
}
