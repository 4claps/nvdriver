//! Tests of the channel classes and the events (`rmapi::channel`, `rmapi::event`).
//!
//! [`RecordingEngine`] is the hardware side for every test: it writes each call down in
//! order and keeps the words written to each instance block, so that sequences and images
//! can be compared. `compare_original_channel` replays the record of the original
//! (`tools/check_rmapi_channel_binary.py`, `target/rmapi/original-rmapi-channel.txt`).
//!
//! The images are compared with the words of the three traced kernel channels (fifo.md
//! 3.5) where the layout is common: those channels are privileged (HCE_CTRL 0x20), which a
//! client channel is not, and the trace artifact about GP_PUT and GP_GET applies (both are
//! stored as 0).
use super::channel::{
    self, ContextBuffer, Engine, GrObject, Instance, KernelIds, MemoryInfo, PageDir, Phase,
    RamfcPolicy, Resolver, RunlistOwner, SpaceInfo, Table, CONTEXT_BUFFERS, RUNQUEUES,
};
use super::channel_image as image;
use super::client::UserWrites;
use super::escape;
use super::event;
use super::gpu::{self, GpuFacts};
use super::memory::{self, Backing, MappingContext, OsMemory, OsToken, VideoRegion};
use super::node::{Call, ControlNode, Step};
use super::providers::class_db::DisplayFuse;
use super::providers::kernel_ce::{self, CeMapping};
use super::server::Caller;
use super::status;
use super::system::Gpu;
use super::vaspace::{self, VaSpace};
use crate::fifo::{self, RamfcParameters, RamfcServices, RunlistChannel};
use crate::mmu::ramin::Aperture;
use nv_rs_abi::{CardInfo, NvStatus, PciInfo};
extern crate std;
use std::{boxed::Box, collections::BTreeMap, format, string::String, vec, vec::Vec};

type Node = ControlNode<8, 256>;

const GPU: u32 = 0xb300;
/// Runlists of the test engine table: graphics and the two graphics copy engines on 0,
/// copy engine n on n.
fn test_runlist(engine: u32) -> Option<u32> {
    match engine {
        1 | 9 | 10 => Some(0),
        11..=16 => Some(engine - 9),
        _ => None,
    }
}

/// The hardware side for tests: a log of every effect, in order.
pub(super) struct RecordingEngine {
    pub present: bool,
    pub kernel: KernelIds,
    pub policy: RamfcPolicy,
    pub time: u64,
    pub log: Vec<String>,
    /// Words of each instance block, by (address, offset).
    pub words: BTreeMap<(u64, u32), u32>,
    pub buffers: Vec<ContextBuffer>,
    /// The call with this name fails with the status.
    pub fail: Option<(&'static str, NvStatus)>,
    pub scrub_rebuild_runlist: Option<u32>,
    pub timeslice: Option<(u8, u8)>,
    pub dummy: Option<u64>,
    instances: u64,
}

impl Default for RecordingEngine {
    fn default() -> Self {
        Self {
            present: true,
            kernel: KernelIds {
                channel_blocks: 0,
                groups: 0,
                channels: 0x1000,
            },
            policy: RamfcPolicy {
                flag_3f9: false,
                engine_mode_84c: None,
                subdevice: 0,
            },
            time: 0x1122_3344_5566_7788,
            log: Vec::new(),
            words: BTreeMap::new(),
            buffers: Vec::new(),
            fail: None,
            scrub_rebuild_runlist: None,
            timeslice: None,
            dummy: None,
            instances: 0,
        }
    }
}

impl RecordingEngine {
    fn result(&self, name: &str) -> NvStatus {
        match self.fail {
            Some((failing, status)) if failing == name => status,
            _ => status::OK,
        }
    }
    pub fn word(&self, instance: u64, offset: u32) -> Option<u32> {
        self.words.get(&(instance, offset)).copied()
    }
    pub fn take(&mut self) -> Vec<String> {
        std::mem::take(&mut self.log)
    }
}

impl Engine for RecordingEngine {
    fn present(&self, _: u32) -> bool {
        self.present
    }
    fn kernel_ids(&mut self, _: u32) -> KernelIds {
        self.kernel
    }
    fn engine_runlist(&mut self, _: u32, engine: u32) -> Option<u32> {
        test_runlist(engine)
    }
    fn ramfc_policy(&mut self, _: u32) -> RamfcPolicy {
        self.policy
    }
    fn timestamp(&mut self, _: u32) -> [u32; 2] {
        [(self.time >> 32) as u32, self.time as u32]
    }
    fn dummy_page(&mut self, _: u32) -> Option<u64> {
        self.dummy
    }
    fn instance_begin(&mut self, _: u32, instance: Instance, phase: Phase) -> NvStatus {
        self.log
            .push(format!("begin {:x} {phase:?}", instance.address));
        self.result("begin")
    }
    fn instance_end(&mut self, _: u32, instance: Instance, phase: Phase) {
        self.log
            .push(format!("end {:x} {phase:?}", instance.address));
    }
    fn instance_flush(&mut self, _: u32, _: Instance) {}
    fn instance_write64(
        &mut self,
        _: u32,
        instance: Instance,
        offset: u32,
        value: u64,
    ) -> NvStatus {
        self.log.push(format!(
            "write64 {:x}+{offset:x} = {value:x}",
            instance.address
        ));
        self.words.insert((instance.address, offset), value as u32);
        self.words
            .insert((instance.address, offset + 4), (value >> 32) as u32);
        self.result("write")
    }
    fn bus_flush(&mut self, _: u32) {
        self.log.push("bus-flush".into());
    }
    fn runlist_flush(&mut self, _: u32) {
        self.log.push("runlist-flush".into());
    }
    fn method_buffers_alloc(&mut self, _: u32, group: u32) -> Result<[u64; RUNQUEUES], NvStatus> {
        let result = self.result("method-buffers-alloc");
        if result != status::OK {
            return Err(result);
        }
        let base = 0x204_1000 + 0x1_0000 * u64::from(group);
        self.log
            .push(format!("method-buffers-alloc group={group:x}"));
        Ok([base, base + 0x8000])
    }
    fn method_buffers_free(&mut self, _: u32, group: u32) {
        self.log
            .push(format!("method-buffers-free group={group:x}"));
    }
    fn instance_alloc(&mut self, _: u32, channel: u32) -> Result<Instance, NvStatus> {
        let result = self.result("instance-alloc");
        if result != status::OK {
            return Err(result);
        }
        let address = 0x7_fdb9_6000 - 0x1000 * self.instances;
        self.instances += 1;
        self.log
            .push(format!("instance-alloc ch={channel:x} = {address:x}"));
        Ok(Instance {
            address,
            aperture: Aperture::Video,
        })
    }
    fn instance_free(&mut self, _: u32, channel: u32, instance: Instance) {
        self.log.push(format!(
            "instance-free ch={channel:x} {:x}",
            instance.address
        ));
    }
    fn instance_zero(&mut self, _: u32, instance: Instance, offset: u32, bytes: u32) -> NvStatus {
        self.log
            .push(format!("zero {:x}+{offset:x} {bytes:x}", instance.address));
        for word in (offset..offset + bytes).step_by(4) {
            self.words.insert((instance.address, word), 0);
        }
        self.result("zero")
    }
    fn instance_write(&mut self, _: u32, instance: Instance, words: &[(u32, u32)]) -> NvStatus {
        for (offset, value) in words {
            self.log.push(format!(
                "write {:x}+{offset:x} = {value:x}",
                instance.address
            ));
            self.words.insert((instance.address, *offset), *value);
        }
        self.result("write")
    }
    fn instance_modify(
        &mut self,
        _: u32,
        instance: Instance,
        offset: u32,
        clear: u32,
        set: u32,
    ) -> NvStatus {
        self.log.push(format!(
            "modify {:x}+{offset:x} clear={clear:x} set={set:x}",
            instance.address
        ));
        let word = self.words.entry((instance.address, offset)).or_insert(0);
        *word = *word & !clear | set;
        self.result("modify")
    }
    fn userd_clear(&mut self, _: u32, address: u64, bytes: u32) -> NvStatus {
        self.log.push(format!("userd-clear {address:x} {bytes:x}"));
        self.result("userd-clear")
    }
    fn bind(&mut self, _: u32, channel: u32, word: u32) -> NvStatus {
        self.log.push(format!("bind ch={channel:x} {word:x}"));
        self.result("bind")
    }
    fn enable(&mut self, _: u32, channel: u32) -> NvStatus {
        self.log.push(format!("enable ch={channel:x}"));
        self.result("enable")
    }
    fn disable(&mut self, _: u32, channel: u32) -> NvStatus {
        self.log.push(format!("disable ch={channel:x}"));
        self.result("disable")
    }
    fn channel_idle(&mut self, _: u32, channel: u32) {
        self.log.push(format!("idle ch={channel:x}"));
    }
    fn unbind(&mut self, _: u32, channel: u32) -> NvStatus {
        self.log.push(format!("unbind ch={channel:x}"));
        self.result("unbind")
    }
    fn channel_status(&mut self, _: u32, channel: u32) -> u32 {
        self.log.push(format!("status ch={channel:x}"));
        0
    }
    fn runlist_begin(&mut self, _: u32, runlist: u32) -> NvStatus {
        self.log.push(format!("runlist-begin rl={runlist:x}"));
        self.result("runlist-begin")
    }
    fn runlist_group(&mut self, _: u32, header: [u32; 4]) -> NvStatus {
        self.log.push(format!(
            "runlist-group {:x} {:x} {:x} {:x}",
            header[0], header[1], header[2], header[3]
        ));
        status::OK
    }
    fn runlist_channel(&mut self, _: u32, entry: [u32; 4]) -> NvStatus {
        self.log.push(format!(
            "runlist-channel {:x} {:x} {:x} {:x}",
            entry[0], entry[1], entry[2], entry[3]
        ));
        status::OK
    }
    fn runlist_submit(&mut self, _: u32, runlist: u32) -> NvStatus {
        self.log.push(format!("runlist-submit rl={runlist:x}"));
        self.result("runlist-submit")
    }
    fn timeslice_fields(&mut self, _: u32, _: u64) -> Result<(u8, u8), NvStatus> {
        self.timeslice.ok_or(status::NOT_SUPPORTED)
    }
    fn set_timeslice(
        &mut self,
        _: u32,
        runlist: Option<u32>,
        group: u32,
        microseconds: u64,
    ) -> NvStatus {
        self.log.push(format!(
            "set-timeslice rl={runlist:x?} group={group:x} us={microseconds:x}"
        ));
        self.result("set-timeslice")
    }
    fn preempt_group(
        &mut self,
        _: u32,
        group: u32,
        wait: bool,
        timeout_us: Option<u32>,
    ) -> NvStatus {
        self.log.push(format!(
            "preempt group={group:x} wait={} timeout={timeout_us:x?}",
            u8::from(wait)
        ));
        self.result("preempt")
    }
    fn gr_object_alloc(&mut self, _: u32, object: &GrObject) -> NvStatus {
        self.log.push(format!(
            "gr-alloc group={:x} ch={:x} veid={:x} external={} first={}",
            object.group,
            object.channel,
            object.veid,
            u8::from(object.external_space),
            u8::from(object.first_in_group)
        ));
        self.result("gr-alloc")
    }
    fn gr_object_free(&mut self, _: u32, object: &GrObject) {
        self.log.push(format!(
            "gr-free group={:x} ch={:x} last={}",
            object.group,
            object.channel,
            u8::from(object.first_in_group)
        ));
    }
    fn gr_context_buffers(
        &mut self,
        _: u32,
        _: u32,
        buffers: &mut [ContextBuffer; CONTEXT_BUFFERS],
    ) -> Result<usize, NvStatus> {
        if self.buffers.is_empty() {
            return Err(status::INVALID_STATE);
        }
        buffers[..self.buffers.len()].copy_from_slice(&self.buffers);
        Ok(self.buffers.len())
    }
    fn scrub_video_memory(
        &mut self,
        gpu: u32,
        offset: u64,
        bytes: u64,
        runlists: &dyn RunlistOwner,
    ) -> NvStatus {
        if let Some(rl) = self.scrub_rebuild_runlist {
            self.log.push(format!("scrub {offset:x} {bytes:x}"));
            let _ = runlists.submit_runlist(self, gpu, rl);
        }
        self.result("scrub")
    }
}

/// The operating-system side for tests: page allocations are numbered, and what the
/// channel code stores through a kernel mapping is kept.
#[derive(Default)]
pub(super) struct TestOs {
    tokens: u64,
    pub stored: BTreeMap<(OsToken, u64), Vec<u8>>,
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
        self.tokens += 1;
        Ok(self.tokens)
    }
    fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {}
    fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
        Ok(())
    }
    fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
    fn user_map(&mut self, _: OsToken, _: u64, _: u32, _: u64, _: u32) -> Result<u64, NvStatus> {
        Ok(0x7000_0000)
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
        Err(status::NO_MEMORY)
    }
    fn unmap_video(&mut self, _: u32, _: u64) {}
    fn map_register(
        &mut self,
        _: u32,
        offset: u64,
        _length: u64,
        _write_only: bool,
        _descriptor: i32,
    ) -> Result<u64, NvStatus> {
        Ok(0xec00_0000 + offset)
    }
    fn kernel_write(&mut self, _: u32, pages: OsToken, offset: u64, bytes: &[u8]) -> NvStatus {
        self.stored.insert((pages, offset), bytes.to_vec());
        status::OK
    }
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn put(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn hex(text: &str) -> Vec<u8> {
    (0..text.len() / 2)
        .map(|index| u8::from_str_radix(&text[2 * index..2 * index + 2], 16).unwrap())
        .collect()
}

fn group_params(error: u32, space: u32, engine: u32) -> Vec<u8> {
    let mut params = vec![0u8; channel::GROUP_PARAMS];
    put(&mut params, 0, error);
    put(&mut params, 8, space);
    put(&mut params, 12, engine);
    params
}
fn share_params(space: u32, flags: u32, id: u32) -> Vec<u8> {
    let mut params = vec![0u8; channel::SHARE_PARAMS];
    put(&mut params, 0, space);
    put(&mut params, 4, flags);
    put(&mut params, 8, id);
    params
}
struct ChannelParams {
    error: u32,
    gpfifo: u64,
    flags: u32,
    share: u32,
    space: u32,
    userd: u32,
    userd_offset: u64,
}
impl ChannelParams {
    /// Channel n of the workload: GPFIFO at 0x200400000 + 0x3000 n, USERD one page after
    /// it inside the 2 MiB block, 1,024 entries.
    fn workload(n: u64, error: u32, share: u32) -> Self {
        Self {
            error,
            gpfifo: 0x2_0040_0000 + 0x3000 * n,
            flags: 0,
            share,
            space: 0,
            userd: USERD,
            userd_offset: 0x2000 + 0x3000 * n,
        }
    }
    fn bytes(&self) -> Vec<u8> {
        let mut params = vec![0u8; channel::CHANNEL_PARAMS];
        put(&mut params, 0, self.error);
        put(&mut params, 4, self.userd);
        params[8..16].copy_from_slice(&self.gpfifo.to_le_bytes());
        put(&mut params, 0x10, 0x400);
        put(&mut params, 0x14, self.flags);
        put(&mut params, 0x18, self.share);
        put(&mut params, 0x1c, self.space);
        put(&mut params, 0x20, self.userd);
        params[0x40..0x48].copy_from_slice(&self.userd_offset.to_le_bytes());
        params
    }
}

const DEVICE: u32 = 0x5c00_0001;
const SUBDEVICE: u32 = 0x5c00_0002;
const SPACE: u32 = 0x5c00_0003;
const USERD: u32 = 0x5c00_0004;
const NOTIFIER: u32 = 0x5c00_0005;
/// The page directory the tests register for the channel address space.
const DIRECTORY: PageDir = PageDir {
    address: 0x7_fdf6_4000,
    entries: 4,
    sysmem: false,
};

/// A node with one attached V100 and one client that holds what libcuda holds before its
/// first channel group: device (VA mode 2), subdevice, the externally owned address space
/// with its directory registered, the 2 MiB GPFIFO/USERD block and one 4 KiB notifier.
struct World {
    node: Box<Node>,
    engine: RecordingEngine,
    os: TestOs,
    who: Caller,
    client: u32,
}

fn v100() -> Gpu {
    let mut facts = GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0x1249_10de, 0xa1);
    facts.display_fuse = Some(DisplayFuse { jtag: 0xa, fuse: 1 });
    facts.video = Some(VideoRegion {
        base: 0,
        last: 0x7_eef5_ffff,
    });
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
            gpu_id: GPU,
            interrupt_line: 0xd3,
            reg_address: 0xa900_0000,
            reg_size: 0x100_0000,
            fb_address: 0x3870_0000_0000,
            fb_size: 0x8_0000_0000,
            minor_number: 0,
            dev_name: [0; 10],
        },
        extra: 0,
        excluded: false,
        attached: None,
        facts: Some(facts),
        opens: 0,
    }
}

impl World {
    fn bare() -> Self {
        let mut node = Box::new(Node::new());
        node.gpus.add(v100()).unwrap();
        node.gpu_open(0).unwrap();
        let mut world = Self {
            node,
            engine: RecordingEngine::default(),
            os: TestOs::default(),
            who: Caller {
                owner: 0x1000,
                pid: 0,
                admin: false,
                gpu_access: 1,
                pinned: false,
            },
            client: 0,
        };
        world.client = world.root(0x1000);
        world
    }

    fn new() -> Self {
        let mut world = Self::bare();
        let client = world.client;
        world.populate(client);
        world
    }

    /// Device, subdevice, address space, USERD block and notifier under `client`.
    fn populate(&mut self, client: u32) {
        let mut device = [0u8; 56];
        put(&mut device, 4, client);
        device[48] = 2;
        assert_eq!(self.alloc_in(client, client, DEVICE, 0x80, &device).0, 0);
        assert_eq!(
            self.alloc_in(client, DEVICE, SUBDEVICE, 0x2080, &[0; 4]).0,
            0
        );
        // The workload's address space: externally owned, replayable faults.
        let space = hex("0000000048000000000000000000000000000000000000000000000000000000000000000000000000100000000000000000000000000000");
        assert_eq!(
            self.alloc_in(client, DEVICE, SPACE, vaspace::CLASS_VASPACE, &space)
                .0,
            0
        );
        assert_eq!(
            self.node
                .classes
                .set_page_directory(client, SPACE, Some(DIRECTORY)),
            status::OK
        );
        // The workload's 2 MiB video memory request (capture record 724).
        let mut video = hex("6303d0c10000000001c101000000000000000000000000000000001800000000000000000000000000000000000000000000000000000000000000000000000000002000000000000000200000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000");
        put(&mut video, 0, client);
        assert_eq!(
            self.alloc_in(client, DEVICE, USERD, memory::CLASS_VIDEO, &video)
                .0,
            0
        );
        assert_eq!(self.notifier(client, NOTIFIER, 0x1000), 0);
    }

    /// A system memory object of `size` bytes as libcuda allocates its error notifiers
    /// (capture record 735).
    fn notifier(&mut self, client: u32, handle: u32, size: u64) -> u32 {
        let mut params = hex("3300005c0d00000001c000000000000000000000000000000000003a00000000000000000000000000000000000000000000000000000000000000000000000000100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000");
        put(&mut params, 0, DEVICE);
        params[64..72].copy_from_slice(&size.to_le_bytes());
        self.alloc_in(client, DEVICE, handle, memory::CLASS_SYSTEM, &params)
            .0
    }

    fn call(
        &mut self,
        who: &Caller,
        escape: u32,
        control_node: bool,
        top: &[u8],
        params: &[u8],
        nested: &mut [u8],
    ) -> (i32, Vec<u8>, Vec<u8>) {
        let call = Call {
            caller: *who,
            escape,
            control_node,
        };
        let mut top = top.to_vec();
        let mut params = params.to_vec();
        let mut writes = UserWrites::default();
        let result = match self.node.prepare(&call, &mut top) {
            Step::Finish(result) => result,
            Step::Copy { len, .. } => {
                params.resize(params.len().max(len), 0);
                self.node.execute_full(
                    &mut self.os,
                    &mut self.engine,
                    &call,
                    &mut top,
                    &mut params[..len],
                    nested,
                    &mut writes,
                )
            }
        };
        (result, top, params)
    }

    fn root(&mut self, owner: u64) -> u32 {
        let who = Caller { owner, ..self.who };
        let (result, top, _) = self.call(&who, escape::RM_ALLOC, true, &[0u8; 0x30], &[], &mut []);
        assert_eq!((result, word(&top, 40)), (0, 0));
        word(&top, 8)
    }

    /// An allocation under `client` by the file that owns it; returns the status and the
    /// parameter block afterwards.
    fn alloc_in(
        &mut self,
        client: u32,
        parent: u32,
        handle: u32,
        class: u32,
        params: &[u8],
    ) -> (u32, Vec<u8>) {
        let owner = self.node.server.client_owner(client).unwrap();
        let who = Caller { owner, ..self.who };
        let mut top = [0u8; 0x30];
        put(&mut top, 0, client);
        put(&mut top, 4, parent);
        put(&mut top, 8, handle);
        put(&mut top, 12, class);
        if !params.is_empty() {
            top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        }
        let (result, top, params) = self.call(&who, escape::RM_ALLOC, true, &top, params, &mut []);
        assert_eq!(result, 0);
        (word(&top, 40), params)
    }
    fn alloc(&mut self, parent: u32, handle: u32, class: u32, params: &[u8]) -> (u32, Vec<u8>) {
        self.alloc_in(self.client, parent, handle, class, params)
    }

    fn control_nested(
        &mut self,
        object: u32,
        cmd: u32,
        params: &[u8],
        nested: &mut [u8],
    ) -> (u32, Vec<u8>) {
        let mut top = [0u8; 0x20];
        put(&mut top, 0, self.client);
        put(&mut top, 4, object);
        put(&mut top, 8, cmd);
        top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        put(&mut top, 24, params.len() as u32);
        let who = self.who;
        let (result, top, params) = self.call(&who, escape::RM_CONTROL, true, &top, params, nested);
        assert_eq!(result, 0);
        (word(&top, 28), params)
    }
    fn control(&mut self, object: u32, cmd: u32, params: &[u8]) -> (u32, Vec<u8>) {
        self.control_nested(object, cmd, params, &mut [])
    }

    fn free(&mut self, object: u32) -> u32 {
        let mut top = [0u8; 0x10];
        put(&mut top, 0, self.client);
        put(&mut top, 8, object);
        let who = self.who;
        let (result, top, _) = self.call(&who, escape::RM_FREE, true, &top, &[], &mut []);
        assert_eq!(result, 0);
        word(&top, 12)
    }

    /// A compute-style group: no address space on the group, one ASYNC context share.
    fn compute_group(&mut self, group: u32, share: u32) {
        assert_eq!(
            self.alloc(DEVICE, group, channel::CLASS_GROUP, &group_params(0, 0, 1))
                .0,
            0
        );
        assert_eq!(
            self.alloc(
                group,
                share,
                channel::CLASS_SHARE,
                &share_params(SPACE, 1, 0)
            )
            .0,
            0
        );
    }
    fn channel(&mut self, group: u32, handle: u32, params: &ChannelParams) -> (u32, Vec<u8>) {
        self.alloc(group, handle, channel::CLASS_CHANNEL, &params.bytes())
    }
    fn id(&self, handle: u32) -> u32 {
        self.node
            .classes
            .channels
            .channel(self.client, handle)
            .unwrap()
            .id
    }
}

const TSG: u32 = 0x5c00_0010;
const SHARE: u32 = 0x5c00_0011;
const CH0: u32 = 0x5c00_0020;
const CH1: u32 = 0x5c00_0021;
const COPY_TSG: u32 = 0x5c00_0030;

#[test]
fn group_validation_and_ids() {
    let mut world = World::new();
    world.engine.kernel.groups = 0b1011;
    // A graphics engine other than GR0.
    for engine in 2..=8 {
        assert_eq!(
            world
                .alloc(
                    DEVICE,
                    TSG,
                    channel::CLASS_GROUP,
                    &group_params(0, 0, engine)
                )
                .0,
            status::INVALID_ARGUMENT.0
        );
    }
    // A handle that names no address space.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG,
                channel::CLASS_GROUP,
                &group_params(0, USERD, 1)
            )
            .0,
        status::INVALID_OBJECT_HANDLE.0
    );
    assert!(world.engine.log.is_empty());
    // The first group gets the least id no kernel group holds, and the first unique id.
    assert_eq!(
        world
            .alloc(DEVICE, TSG, channel::CLASS_GROUP, &group_params(0, 0, 1))
            .0,
        0
    );
    let group = world
        .node
        .classes
        .channels
        .group(world.client, TSG)
        .unwrap();
    assert_eq!(
        (
            group.id,
            group.unique_id,
            group.space,
            group.runlist_assigned
        ),
        (2, 1, None, false)
    );
    assert_eq!(group.timeslice_us, 1024);
    assert_eq!(world.engine.take(), ["method-buffers-alloc group=2"]);
    // A copy group names its address space; an invalid engine type is not looked at on a
    // GV100.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                COPY_TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0x7777)
            )
            .0,
        0
    );
    let copy = world
        .node
        .classes
        .channels
        .group(world.client, COPY_TSG)
        .unwrap();
    assert_eq!((copy.id, copy.unique_id, copy.space), (4, 2, Some(SPACE)));
    // Freeing returns the id.
    assert_eq!(world.free(TSG), 0);
    assert_eq!(world.engine.take()[1], "method-buffers-free group=2");
    assert_eq!(
        world
            .alloc(DEVICE, TSG, channel::CLASS_GROUP, &group_params(0, 0, 1))
            .0,
        0
    );
    let group = world
        .node
        .classes
        .channels
        .group(world.client, TSG)
        .unwrap();
    assert_eq!((group.id, group.unique_id), (2, 3));
}

#[test]
fn share_ids_and_the_page_directory_precondition() {
    let mut world = World::new();
    assert_eq!(
        world
            .alloc(DEVICE, TSG, channel::CLASS_GROUP, &group_params(0, 0, 1))
            .0,
        0
    );
    // An externally owned space without a registered directory.
    world
        .node
        .classes
        .set_page_directory(world.client, SPACE, None);
    assert_eq!(
        world
            .alloc(TSG, SHARE, channel::CLASS_SHARE, &share_params(SPACE, 1, 0))
            .0,
        status::INVALID_STATE.0
    );
    // No handle and a device without a default space.
    assert_eq!(
        world
            .alloc(TSG, SHARE, channel::CLASS_SHARE, &share_params(0, 1, 0))
            .0,
        status::INVALID_STATE.0
    );
    world
        .node
        .classes
        .set_page_directory(world.client, SPACE, Some(DIRECTORY));
    // Unknown flags.
    assert_eq!(
        world
            .alloc(TSG, SHARE, channel::CLASS_SHARE, &share_params(SPACE, 4, 0))
            .0,
        status::INVALID_ARGUMENT.0
    );
    // ASYNC grows down from 0x3f (the captured reply), SYNC is 0, SPECIFIED is its input.
    let mut handle = SHARE;
    let mut share = |world: &mut World, flags: u32, id: u32| {
        handle += 1;
        let (result, params) = world.alloc(
            TSG,
            handle,
            channel::CLASS_SHARE,
            &share_params(SPACE, flags, id),
        );
        (result, word(&params, 8), handle)
    };
    assert_eq!(share(&mut world, 1, 0), (0, 0x3f, SHARE + 1));
    assert_eq!(share(&mut world, 1, 0), (0, 0x3e, SHARE + 2));
    let (result, id, first_sync) = share(&mut world, 0, 0x55);
    assert_eq!((result, id), (0, 0));
    assert_eq!(share(&mut world, 0, 0).0, status::NO_MEMORY.0);
    assert_eq!(share(&mut world, 2, 5).1, 5);
    assert_eq!(share(&mut world, 2, 5).0, status::NO_MEMORY.0);
    assert_eq!(share(&mut world, 2, 0x40).0, status::NO_MEMORY.0);
    assert_eq!(share(&mut world, 1, 0).1, 0x3d);
    // ASYNC_PREFER_LOWER: lowest free non-zero VEID with bit 31 set.
    assert_eq!(share(&mut world, 3, 0).1, 0x8000_0001);
    // A freed id is available again.
    assert_eq!(world.free(first_sync), 0);
    assert_eq!(share(&mut world, 0, 0).1, 0);
    assert!(world.engine.take().len() == 1);
}

#[test]
fn channel_validation_order() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    world.engine.take();
    let good = || ChannelParams::workload(0, NOTIFIER, SHARE);
    // Not a physical channel: before the unique id is taken.
    let (result, params) = world.channel(TSG, CH0, &ChannelParams { flags: 1, ..good() });
    assert_eq!((result, word(&params, 0x84)), (status::NOT_SUPPORTED.0, 0));
    assert_eq!(world.node.classes.channels.unique, 1);
    // From here on every attempt consumes a unique id (device-parented also allocates an
    // internal group); cid is only written back on NV_OK.
    let attempt = |world: &mut World, parent: u32, params: ChannelParams| {
        let before = world.node.classes.channels.unique;
        let (result, reply) = world.channel(parent, CH0, &params);
        assert!(world.node.classes.channels.unique > before);
        assert_eq!(word(&reply, 0x84), if result == 0 { before + 1 } else { 0 });
        result
    };
    // A context share and an address space together.
    assert_eq!(
        attempt(
            &mut world,
            TSG,
            ChannelParams {
                space: SPACE,
                ..good()
            }
        ),
        status::INVALID_ARGUMENT.0
    );
    // Under a device with a context share; without one RM allocates an internal group,
    // which needs a VA space on a device with vaMode == 2.
    assert_eq!(
        attempt(&mut world, DEVICE, good()),
        status::INVALID_ARGUMENT.0
    );
    assert_eq!(
        attempt(&mut world, DEVICE, ChannelParams { share: 0, ..good() }),
        status::INVALID_STATE.0
    );
    // An address space under a group.
    assert_eq!(
        attempt(
            &mut world,
            TSG,
            ChannelParams {
                share: 0,
                space: SPACE,
                ..good()
            }
        ),
        status::INVALID_ARGUMENT.0
    );
    // SCG THREAD_ONE (compute) requires runqueue 1 (kfifoValidateSCGTypeAndRunqueue_GP102).
    assert_eq!(
        attempt(
            &mut world,
            TSG,
            ChannelParams {
                flags: 1 << 28,
                ..good()
            }
        ),
        status::INVALID_ARGUMENT.0
    );
    // A context share that does not exist, and one of another group.
    assert_eq!(
        attempt(
            &mut world,
            TSG,
            ChannelParams {
                share: 0x1234,
                ..good()
            }
        ),
        status::OBJECT_NOT_FOUND.0
    );
    world.compute_group(COPY_TSG, 0x5c00_0031);
    assert_eq!(
        attempt(
            &mut world,
            TSG,
            ChannelParams {
                share: 0x5c00_0031,
                ..good()
            }
        ),
        status::INVALID_OBJECT_PARENT.0
    );
    // USERD: a handle that is no memory object, and an offset outside the object.
    assert_eq!(
        attempt(
            &mut world,
            TSG,
            ChannelParams {
                userd: SPACE,
                ..good()
            }
        ),
        status::OBJECT_NOT_FOUND.0
    );
    assert_eq!(
        attempt(
            &mut world,
            TSG,
            ChannelParams {
                userd_offset: 0x20_0000,
                ..good()
            }
        ),
        status::INVALID_ADDRESS.0
    );
    // Nothing reached the hardware side so far (the RM-group probe and second group's buffers aside).
    let log = world.engine.take();
    assert!(log.iter().all(|entry| entry.starts_with("method-buffers-")));
    assert_eq!(attempt(&mut world, TSG, good()), 0);
    let made = world
        .node
        .classes
        .channels
        .channel(world.client, CH0)
        .unwrap();
    assert_eq!((made.veid, made.share, made.space), (0x3f, SHARE, SPACE));
    assert_eq!((made.gpfifo, made.entries), (0x2_0040_0000, 0x400));
    assert!(made.notifier.is_some() && !made.context_bound);
    // A missing notifier does not fail the allocation.
    let (result, _) = world.channel(
        TSG,
        CH1,
        &ChannelParams {
            error: 0x4444,
            ..ChannelParams::workload(1, 0, SHARE)
        },
    );
    assert_eq!(result, 0);
    assert!(world
        .node
        .classes
        .channels
        .channel(world.client, CH1)
        .unwrap()
        .notifier
        .is_none());
}

#[test]
fn channel_ids_keep_blocks_of_eight_per_owner() {
    let mut world = World::new();
    // Kernel channels hold the first two blocks, as in the capture (first token 0x10).
    world.engine.kernel.channel_blocks = 0b11;
    world.compute_group(TSG, SHARE);
    // A second client of another file, with the same objects.
    let other = world.root(0x2000);
    world.populate(other);
    assert_eq!(
        world
            .alloc_in(
                other,
                DEVICE,
                TSG,
                channel::CLASS_GROUP,
                &group_params(0, 0, 1)
            )
            .0,
        0
    );
    assert_eq!(
        world
            .alloc_in(
                other,
                TSG,
                SHARE,
                channel::CLASS_SHARE,
                &share_params(SPACE, 1, 0)
            )
            .0,
        0
    );
    let mut mine = Vec::new();
    let mut theirs = Vec::new();
    for n in 0..10u32 {
        let params = ChannelParams::workload(u64::from(n), 0, SHARE).bytes();
        assert_eq!(
            world.alloc(TSG, CH0 + n, channel::CLASS_CHANNEL, &params).0,
            0
        );
        mine.push(world.id(CH0 + n));
        if n < 3 {
            assert_eq!(
                world
                    .alloc_in(other, TSG, CH0 + n, channel::CLASS_CHANNEL, &params)
                    .0,
                0
            );
            theirs.push(
                world
                    .node
                    .classes
                    .channels
                    .channel(other, CH0 + n)
                    .unwrap()
                    .id,
            );
        }
    }
    // The first client fills 0x10..0x17, the second owns 0x18..0x1f, so the first
    // continues in the next free block.
    assert_eq!(
        mine,
        [0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x20, 0x21]
    );
    assert_eq!(theirs, [0x18, 0x19, 0x1a]);
    // The lowest free id of an own block is reused.
    assert_eq!(world.free(CH0 + 2), 0);
    let params = ChannelParams::workload(10, 0, SHARE).bytes();
    assert_eq!(
        world
            .alloc(TSG, CH0 + 10, channel::CLASS_CHANNEL, &params)
            .0,
        0
    );
    assert_eq!(world.id(CH0 + 10), 0x12);
    // The unique ids come from one counter for groups and channels of both clients.
    assert_eq!(world.node.classes.channels.unique, 2 + 13 + 1);
}

/// The other objects for tests that drive the channel table directly.
struct Fixed {
    space: SpaceInfo,
    memory: MemoryInfo,
}
impl Resolver for Fixed {
    fn space(&self, _: u32, handle: u32) -> Result<SpaceInfo, NvStatus> {
        if handle == self.space.handle {
            Ok(self.space)
        } else {
            Err(status::OBJECT_NOT_FOUND)
        }
    }
    fn memory(&self, _: u32, _: u32) -> Option<MemoryInfo> {
        Some(self.memory)
    }
}

/// Kernel channel 1 of the transcript (fifo.md 3.5): instance block 0x7fdb96000, page
/// directory 0x7fdf64000 in video memory, GPFIFO at 0x1_00064000 with 4,096 entries,
/// USERD 0x7eee30000, method buffer 0x2049000, VEID 0 in a legacy-mode group.
#[test]
fn image_has_the_words_of_the_traced_kernel_channel() {
    let mut table = Table::new();
    let mut engine = RecordingEngine {
        policy: RamfcPolicy {
            flag_3f9: true,
            engine_mode_84c: Some(2),
            subdevice: 0,
        },
        ..Default::default()
    };
    let resolver = Fixed {
        space: SpaceInfo {
            handle: 7,
            space: VaSpace {
                externally_owned: true,
                ..VaSpace::DEVICE_DEFAULT
            },
            directory: Some(DIRECTORY),
        },
        memory: MemoryInfo {
            size: 0x20_0000,
            backing: Backing::Video {
                offset: 0x7_eee0_0000,
                bytes: 0x20_0000,
                page: 0x20_0000,
                pte_kind: 0,
            },
        },
    };
    // A kernel group holds id 0, so this group is 1.
    engine.kernel.groups = 1;
    assert_eq!(
        table.group_alloc(
            &mut engine,
            &resolver,
            &channel::GroupRequest {
                client: 1,
                handle: 0x10,
                gpu: GPU,
                va_mode: 2,
                params: &group_params(0, 7, 0),
                internal: &generated,
            },
        ),
        status::OK
    );
    let owner_of = |_: u32| Some(1u64);
    let build = |table: &mut Table, engine: &mut RecordingEngine, handle: u32, n: u64| {
        let mut params = ChannelParams {
            error: 0,
            gpfifo: 0x1_0006_4000,
            flags: 0,
            share: 0,
            space: 0,
            userd: 9,
            userd_offset: 0x2_0000 + 0x1_0000 * n,
        }
        .bytes();
        put(&mut params, 0x10, 0x1000);
        table.channel_alloc(
            engine,
            &resolver,
            &owner_of,
            &mut channel::ChannelRequest {
                class: channel::CLASS_CHANNEL,
                client: 1,
                handle,
                parent: 0x10,
                parent_is_group: true,
                va_mode: 0,
                gpu: GPU,
                admin: false,
                owner: 1,
                params: &mut params,
                internal: &generated,
            },
        )
    };
    engine.instances = 1;
    assert_eq!(build(&mut table, &mut engine, 0x20, 0), status::OK);
    engine.instances = 0;
    engine.take();
    assert_eq!(build(&mut table, &mut engine, 0x21, 1), status::OK);
    let made = table.channel(1, 0x21).unwrap();
    assert_eq!((made.id, made.veid, made.userd), (1, 0, 0x7_eee3_0000));
    let block = 0x7_fdb9_6000;
    let traced: [(u32, u32); 29] = [
        (0x200, 0xfdf6_4c00),
        (0x204, 7),
        (0x208, 0xffff_ffff),
        (0x20c, 0x1_ffff),
        (0x2a0, 0xfdf6_4c00),
        (0x2a4, 7),
        (0x2b0, 0xfdf6_4c00),
        (0x2b4, 7),
        (0x2c0, 1),
        (0x2c4, 1),
        (0x690, 1),
        (0x694, 1),
        (0x298, 3),
        (0x29c, 0),
        (0x48, 0x6_4000),
        (0x4c, 0xc_0001),
        (0x00, 0),
        (0x14, 0),
        (0x10, 0xface),
        (0x84, 0x2040_0000),
        (0x94, 0x3000_0001),
        (0x9c, 0x100),
        (0x30, 0x7fff_f902),
        (0xf8, 0x1000_3080),
        (0xe8, 1),
        (0xfc, 0),
        (0xf4, 0x1120),
        (0xac, 0x2_0000),
        (0x08, 0xeee3_0000),
    ];
    for (offset, value) in traced {
        assert_eq!(engine.word(block, offset), Some(value), "word {offset:#x}");
    }
    assert_eq!(engine.word(block, 0x0c), Some(7));
    assert_eq!(engine.word(block, 0x218), Some(0));
    // The method buffer of the group, runqueue 0.
    assert_eq!(engine.word(block, 0x220), Some(0x205_1000));
    assert_eq!(engine.word(block, 0x224), Some(0));
    // The one field that differs from the kernel channels: a client channel is not
    // privileged.
    assert_eq!(engine.word(block, 0xe4), Some(0));
    // Order of the construction: directory words, subcontext table, RAMFC, USERD.
    let log = engine.take();
    assert_eq!(log[0], "instance-alloc ch=1 = 7fdb96000");
    assert_eq!(
        log[1..5],
        [
            "begin 7fdb96000 Directory",
            "write64 7fdb96000+208 = 1ffffffffffff",
            "write 7fdb96000+204 = 7",
            "write 7fdb96000+200 = fdf64c00",
        ]
    );
    let position = |line: &str| log.iter().position(|entry| entry == line).unwrap();
    let zero = position("zero 7fdb96000+0 200");
    assert!(position("write 7fdb96000+298 = 3") < zero);
    assert_eq!(log[zero + 1], "write 7fdb96000+48 = 64000");
    let config: Vec<&String> = log.iter().filter(|line| line.contains("+f4 =")).collect();
    assert_eq!(
        config,
        [
            "write 7fdb96000+f4 = 100",
            "write 7fdb96000+f4 = 1100",
            "write 7fdb96000+f4 = 1120"
        ]
    );
    let clear = position("userd-clear 7eee30000 200");
    assert!(position("write 7fdb96000+ac = 20000") < clear);
    assert_eq!(
        log[clear + 1..],
        [
            "begin 7fdb96000 Userd",
            "write 7fdb96000+8 = eee30000",
            "write 7fdb96000+c = 7",
            "end 7fdb96000 Userd",
        ]
    );
    // Schedule: the bind word and the runlist entry of the transcript
    // (`eee30000 7 fdb96001 7` after the header `80030001 n tsgid`).
    assert_eq!(
        table.schedule(&mut engine, &resolver, 1, 0x10, &[1, 0, 0]),
        status::INVALID_STATE,
        "no engine object: the default runlist is the graphics one, which needs UVM's bind"
    );
    assert!(table.set_context_bound(1, 0x20, true) && table.set_context_bound(1, 0x21, true));
    assert_eq!(
        table.schedule(&mut engine, &resolver, 1, 0x10, &[1, 0, 0]),
        status::OK
    );
    assert_eq!(
        engine.take(),
        [
            "bind ch=0 807fdb95",
            "enable ch=0",
            "bind ch=1 807fdb96",
            "enable ch=1",
            "runlist-begin rl=0",
            "runlist-group 80030001 2 1 0",
            "runlist-channel eee20000 7 fdb95000 7",
            "runlist-channel eee30000 7 fdb96001 7",
            "runlist-submit rl=0"
        ]
    );
}

#[test]
fn compute_channel_image_carries_its_subcontext() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    world.engine.take();
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, NOTIFIER, SHARE))
            .0,
        0
    );
    let made = world
        .node
        .classes
        .channels
        .channel(world.client, CH0)
        .unwrap();
    let block = made.instance.address;
    // The space takes replayable faults: both fault-replay bits beside the format bits.
    let lo = 0xfdf6_4c30;
    assert_eq!(world.engine.word(block, 0x200), Some(lo));
    assert_eq!(world.engine.word(block, 0x2a0 + 16 * 0x3f), Some(lo));
    assert_eq!(world.engine.word(block, 0x2a4 + 16 * 0x3f), Some(7));
    assert_eq!(world.engine.word(block, 0x2a0), Some(1));
    assert_eq!(world.engine.word(block, 0x298), Some(0));
    assert_eq!(world.engine.word(block, 0x29c), Some(0x8000_0000));
    // GP_BASE of the workload: 0x2_00400000, 1,024 entries; the VEID in both words.
    assert_eq!(world.engine.word(block, 0x48), Some(0x40_0000));
    assert_eq!(world.engine.word(block, 0x4c), Some(0xa_0002));
    assert_eq!(world.engine.word(block, 0xfc), Some(0x3f00));
    assert_eq!(world.engine.word(block, 0x218), Some(0x3f));
    assert_eq!(world.engine.word(block, 0xe8), Some(made.id));
    // The address limit of the space the client asked for.
    let limit = world.node.classes.space(world.client, SPACE).unwrap().limit;
    assert_eq!(world.engine.word(block, 0x208), Some(limit as u32 | 0xfff));
    assert_eq!(world.engine.word(block, 0x20c), Some((limit >> 32) as u32));
    // USERD is cleared at its framebuffer address: the block's offset plus 0x2000.
    let base = match world
        .node
        .classes
        .memory
        .find(world.client, USERD)
        .unwrap()
        .backing
    {
        Backing::Video { offset, .. } => offset,
        _ => unreachable!(),
    };
    assert!(world
        .engine
        .log
        .contains(&format!("userd-clear {:x} 200", base + 0x2000)));
}

#[test]
fn legacy_and_subcontext_modes_do_not_mix() {
    let mut world = World::new();
    // A copy-style group: its own address space, channels without a context share.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                COPY_TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0xb)
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(COPY_TSG, CH0, &ChannelParams::workload(0, 0, 0))
            .0,
        0
    );
    let group = world
        .node
        .classes
        .channels
        .group(world.client, COPY_TSG)
        .unwrap();
    assert!(group.legacy && group.subcontexts == 3);
    let first = world
        .node
        .classes
        .channels
        .channel(world.client, CH0)
        .unwrap();
    assert_eq!((first.veid, first.share), (0, group.legacy_shares[0]));
    // Both legacy subcontexts are valid in the instance block.
    assert_eq!(world.engine.word(first.instance.address, 0x298), Some(3));
    // Thread 1 (compute) with runqueue 1 selects the ASYNC share.
    assert_eq!(
        world
            .channel(
                COPY_TSG,
                CH1,
                &ChannelParams {
                    flags: (1 << 28) | (1 << 4),
                    ..ChannelParams::workload(1, 0, 0)
                }
            )
            .0,
        0
    );
    assert_eq!(
        world
            .node
            .classes
            .channels
            .channel(world.client, CH1)
            .unwrap()
            .veid,
        1
    );
    // A context share in a legacy-mode group finds its heap full, and a channel may not
    // name one.
    assert_eq!(
        world
            .alloc(
                COPY_TSG,
                SHARE,
                channel::CLASS_SHARE,
                &share_params(SPACE, 1, 0)
            )
            .0,
        status::NO_MEMORY.0
    );
    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(COPY_TSG, CH0 + 5, &ChannelParams::workload(2, 0, SHARE))
            .0,
        status::INVALID_ARGUMENT.0
    );
    // A group with a context share but no channel cannot enter legacy mode; one with
    // channels in subcontext mode refuses a channel without a share first.
    assert_eq!(
        world
            .channel(TSG, CH0 + 6, &ChannelParams::workload(3, 0, 0))
            .0,
        status::INVALID_STATE.0
    );
    assert_eq!(
        world
            .channel(TSG, CH0 + 6, &ChannelParams::workload(3, 0, SHARE))
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG, CH0 + 7, &ChannelParams::workload(4, 0, 0))
            .0,
        status::INVALID_ARGUMENT.0
    );
    // A group without an address space has nowhere to put legacy shares.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                0x5c00_0040,
                channel::CLASS_GROUP,
                &group_params(0, 0, 1)
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(0x5c00_0040, CH0 + 8, &ChannelParams::workload(5, 0, 0))
            .0,
        status::INVALID_STATE.0
    );
}

fn copy_params(version: u32, value: u32) -> Vec<u8> {
    let mut params = vec![0u8; 8];
    put(&mut params, 0, version);
    put(&mut params, 4, value);
    params
}

#[test]
fn engine_objects_fix_the_runlist() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    for n in 0..2 {
        assert_eq!(
            world
                .channel(
                    TSG,
                    CH0 + n,
                    &ChannelParams::workload(u64::from(n), 0, SHARE)
                )
                .0,
            0
        );
    }
    world.engine.take();
    let state = |world: &World, handle: u32| {
        let channel = world
            .node
            .classes
            .channels
            .channel(world.client, handle)
            .unwrap();
        let group = world
            .node
            .classes
            .channels
            .group(world.client, channel.group)
            .unwrap();
        (
            channel.runlist,
            channel.runlist_set,
            group.runlist,
            group.runlist_assigned,
        )
    };
    assert_eq!(state(&world, CH0), (0, false, 0, false));
    // 0xc3c0: the uninitialised size and caps words of libcuda are not looked at.
    let compute = hex("000000000000000070c8d168fd7f0000");
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0050, channel::CLASS_COMPUTE, &compute)
            .0,
        0
    );
    assert_eq!(state(&world, CH0), (0, true, 0, true));
    assert_eq!(
        world.engine.take(),
        ["gr-alloc group=0 ch=0 veid=3f external=1 first=1"]
    );
    // 0xc3b5 version 0: the field is the copy-engine index. Index 1 shares runlist 0.
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0051, channel::CLASS_COPY, &copy_params(0, 1))
            .0,
        0
    );
    // An engine on another runlist (and non-GR on a subcontext-mode group).
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0052, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        status::INVALID_ARGUMENT.0
    );
    // 0x906f0101: class in both words, the NV2080 engine type.
    let query = |world: &mut World, channel: u32, object: u32| {
        let mut params = vec![0u8; 16];
        put(&mut params, 0, object);
        let (result, reply) = world.control(channel, channel::CMD_CLASS_ENGINE_ID, &params);
        (result, word(&reply, 4), word(&reply, 8), word(&reply, 12))
    };
    assert_eq!(query(&mut world, CH0, 0x5c00_0050), (0, 0xc3c0, 0xc3c0, 1));
    assert_eq!(
        query(&mut world, CH0, 0x5c00_0051),
        (0, 0xc3b5, 0xc3b5, 0xa)
    );
    assert_eq!(query(&mut world, CH0, 0).0, status::OBJECT_NOT_FOUND.0);
    let client = world.client;
    assert_eq!(query(&mut world, CH0, client).0, status::INVALID_ARGUMENT.0);
    // An object of another channel is no child of this one.
    assert_eq!(
        query(&mut world, CH1, 0x5c00_0050).0,
        status::OBJECT_NOT_FOUND.0
    );
    // The second channel of the group: a copy engine of another runlist conflicts with
    // the group's.
    assert_eq!(state(&world, CH1), (0, false, 0, true));
    assert_eq!(
        world
            .alloc(CH1, 0x5c00_0053, channel::CLASS_COPY, &copy_params(0, 3))
            .0,
        status::INVALID_ARGUMENT.0
    );
    assert_eq!(
        world
            .alloc(CH1, 0x5c00_0053, channel::CLASS_COMPUTE, &compute)
            .0,
        0
    );
    assert_eq!(
        world.engine.take(),
        ["gr-alloc group=0 ch=1 veid=3f external=1 first=0"]
    );
    // A copy group: the first object fixes runlist 2; a later channel inherits it.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                COPY_TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0xb)
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(COPY_TSG, CH0 + 8, &ChannelParams::workload(8, 0, 0))
            .0,
        0
    );
    // Version 1: the field is an NV2080 engine type (0xb = COPY2).
    assert_eq!(
        world
            .alloc(
                CH0 + 8,
                0x5c00_0060,
                channel::CLASS_COPY,
                &copy_params(1, 0xb)
            )
            .0,
        0
    );
    assert_eq!(query(&mut world, CH0 + 8, 0x5c00_0060).3, 0xb);
    assert_eq!(state(&world, CH0 + 8), (2, true, 2, true));
    assert_eq!(
        world
            .channel(COPY_TSG, CH0 + 9, &ChannelParams::workload(9, 0, 0))
            .0,
        0
    );
    assert_eq!(state(&world, CH0 + 9), (2, true, 2, true));
    assert_eq!(
        world
            .alloc(CH0 + 9, 0x5c00_0061, channel::CLASS_COMPUTE, &compute)
            .0,
        status::INVALID_STATE.0
    );
    // A stubbed copy engine has no class record: INVALID_CLASS.
    let mut mapping = CeMapping {
        pce2lce: [0xf; kernel_ce::PCE_COUNT],
        grce: [0; kernel_ce::GRCE_COUNT],
    };
    mapping.pce2lce[0] = 2;
    world.node.gpus.facts_mut(GPU).unwrap().ce = gpu::CeState::Loaded(mapping);
    assert_eq!(
        world
            .alloc(
                CH0 + 9,
                0x5c00_0061,
                channel::CLASS_COPY,
                &copy_params(0, 3)
            )
            .0,
        status::INVALID_CLASS.0
    );
    assert_eq!(
        world
            .alloc(
                CH0 + 9,
                0x5c00_0061,
                channel::CLASS_COPY,
                &copy_params(0, 2)
            )
            .0,
        0
    );
    // An empty group loses its runlist.
    assert_eq!(world.free(CH0 + 9), 0);
    assert_eq!(world.free(CH0 + 8), 0);
    assert!(
        !world
            .node
            .classes
            .channels
            .group(world.client, COPY_TSG)
            .unwrap()
            .runlist_assigned
    );
}

#[test]
fn schedule_needs_bound_graphics_channels() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    for n in 0..2 {
        assert_eq!(
            world
                .channel(
                    TSG,
                    CH0 + n,
                    &ChannelParams::workload(u64::from(n), 0, SHARE)
                )
                .0,
            0
        );
        assert_eq!(
            world
                .alloc(CH0 + n, 0x5c00_0050 + n, channel::CLASS_COMPUTE, &[0; 16])
                .0,
            0
        );
    }
    world.engine.take();
    // Not one register access before every graphics channel is context-bound.
    assert_eq!(
        world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::INVALID_STATE.0
    );
    let client = world.client;
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH0, true));
    assert_eq!(
        world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::INVALID_STATE.0
    );
    assert!(world.engine.log.is_empty());
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH1, true));
    // Both skips with an enable.
    assert_eq!(
        world.control(TSG, channel::CMD_SCHEDULE, &[1, 1, 1]).0,
        status::INVALID_ARGUMENT.0
    );
    let (result, reply) = world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]);
    assert_eq!((result, reply), (0, vec![1, 0, 0]));
    let log = world.engine.take();
    assert_eq!(
        log[..5],
        [
            "bind ch=0 807fdb96",
            "enable ch=0",
            "bind ch=1 807fdb95",
            "enable ch=1",
            "runlist-begin rl=0"
        ]
    );
    assert_eq!(log[5], "runlist-group 80030001 2 0 0");
    assert_eq!(log.len(), 9);
    assert_eq!(log[8], "runlist-submit rl=0");
    // stop_channel clears the flag again.
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH0, false));
    assert_eq!(
        world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::INVALID_STATE.0
    );
    assert!(!world
        .node
        .classes
        .channels
        .set_context_bound(client, 0x999, true));
    // A copy group needs no bind: its runlist is not the graphics one.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                COPY_TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0xb)
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(COPY_TSG, CH0 + 8, &ChannelParams::workload(8, 0, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(
                CH0 + 8,
                0x5c00_0060,
                channel::CLASS_COPY,
                &copy_params(0, 2)
            )
            .0,
        0
    );
    world.engine.take();
    assert_eq!(
        world.control(COPY_TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    let log = world.engine.take();
    assert_eq!(log[2], "runlist-begin rl=2");
    assert_eq!(log[3], "runlist-group 80030001 1 1 0");
    // What UVM's retain reads.
    let info = world
        .node
        .classes
        .channels
        .channel_info(client, CH0 + 8)
        .unwrap();
    assert_eq!(
        (
            info.id,
            info.runlist,
            info.runlist_set,
            info.group_id,
            info.veid
        ),
        (2, 2, true, 1, 0)
    );
    let copy_group = world.node.classes.channels.group(client, COPY_TSG).unwrap();
    assert_eq!(
        (info.share, info.space, info.context_bound),
        (copy_group.legacy_shares[0], SPACE, false)
    );
}

#[test]
fn work_submit_token_writes_the_notifier() {
    let mut world = World::new();
    world.engine.kernel.channel_blocks = 0b11;
    world.compute_group(TSG, SHARE);
    // A notifier of one record is too small for record 1.
    assert_eq!(world.notifier(world.client, 0x5c00_0006, 0x1000), 0);
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, NOTIFIER, SHARE))
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG, CH1, &ChannelParams::workload(1, 0, SHARE))
            .0,
        0
    );
    let (result, reply) = world.control(CH0, channel::CMD_WORK_SUBMIT_TOKEN, &[0; 4]);
    assert_eq!((result, word(&reply, 0)), (0, 0x10));
    let pages = world
        .node
        .classes
        .channels
        .channel(world.client, CH0)
        .unwrap()
        .notifier
        .unwrap()
        .pages;
    // Record 1: timestamp (0x10, 0x14), info32 = token (0x18), info16 = 0 (0x1c), status = 0xffff (0x1e).
    assert_eq!(
        world.os.stored[&(pages, 0x10)],
        0x1122_3344u32.to_le_bytes()
    );
    assert_eq!(
        world.os.stored[&(pages, 0x14)],
        0x5566_7788u32.to_le_bytes()
    );
    assert_eq!(world.os.stored[&(pages, 0x18)], 0x10u32.to_le_bytes());
    assert_eq!(world.os.stored[&(pages, 0x1c)], 0u16.to_le_bytes());
    assert_eq!(world.os.stored[&(pages, 0x1e)], 0xffffu16.to_le_bytes());
    assert_eq!(world.os.stored.len(), 5);
    // No notifier: the token alone.
    let (result, reply) = world.control(CH1, channel::CMD_WORK_SUBMIT_TOKEN, &[0; 4]);
    assert_eq!((result, word(&reply, 0)), (0, 0x11));
    assert_eq!(world.os.stored.len(), 5);
    // A notifier that cannot hold record 1 is skipped silently.
    let mut table = Table::new();
    let mut engine = RecordingEngine::default();
    let resolver = Fixed {
        space: SpaceInfo {
            handle: 7,
            space: VaSpace {
                externally_owned: true,
                ..VaSpace::DEVICE_DEFAULT
            },
            directory: Some(DIRECTORY),
        },
        memory: MemoryInfo {
            size: 0x18,
            backing: Backing::System {
                pages: 9,
                contiguous: false,
                cache: 0,
                gpu_cacheable: false,
                kernel_mapped: true,
            },
        },
    };
    assert_eq!(
        table.group_alloc(
            &mut engine,
            &resolver,
            &channel::GroupRequest {
                client: 1,
                handle: 0x10,
                gpu: GPU,
                va_mode: 2,
                params: &group_params(5, 7, 0),
                internal: &generated,
            },
        ),
        status::OK
    );
    // The channel names no notifier of its own and takes the group's; its USERD handle
    // resolves to system memory here, which is not established.
    let mut params = ChannelParams::workload(0, 0, 0).bytes();
    assert_eq!(
        table.channel_alloc(
            &mut engine,
            &resolver,
            &|_| Some(1),
            &mut channel::ChannelRequest {
                class: channel::CLASS_CHANNEL,
                client: 1,
                handle: 0x20,
                parent: 0x10,
                parent_is_group: true,
                va_mode: 0,
                gpu: GPU,
                admin: false,
                owner: 1,
                params: &mut params,
                internal: &generated,
            },
        ),
        status::NOT_SUPPORTED
    );
    // The stores of one record: info16, info32, the two time words, status.
    assert_eq!(
        image::notification(0x10, [1, 2], 3, 4, 5),
        [
            (0x1c, 4, 2),
            (0x18, 3, 4),
            (0x10, 1, 4),
            (0x14, 2, 4),
            (0x1e, 5, 2)
        ]
    );
}

#[test]
fn channel_list_and_context_buffer_size() {
    let mut world = World::new();
    world.engine.kernel.channel_blocks = 0b11;
    world.compute_group(TSG, SHARE);
    for n in 0..2 {
        assert_eq!(
            world
                .channel(
                    TSG,
                    CH0 + n,
                    &ChannelParams::workload(u64::from(n), 0, SHARE)
                )
                .0,
            0
        );
    }
    let request = |count: u32| {
        let mut params = vec![0u8; 24];
        put(&mut params, 0, count);
        params[8..16].copy_from_slice(&0x7ffd_68d1_c84cu64.to_le_bytes());
        params[16..24].copy_from_slice(&0x7f8e_005a_9098u64.to_le_bytes());
        params
    };
    // The adapter's plan: numChannels words in and out at the two pointers.
    let mut top = [0u8; 0x20];
    put(&mut top, 8, channel::CMD_CHANNEL_LIST);
    let plan = Node::nested_plan(&top, &request(3)).unwrap();
    assert_eq!(
        (plan.input, plan.output, plan.len),
        (0x7ffd_68d1_c84c, 0x7f8e_005a_9098, 12)
    );
    assert!(Node::nested_plan(&top, &request(0)).is_none());
    let mut nested = Vec::new();
    for handle in [CH1, 0x1234, CH0] {
        nested.extend_from_slice(&handle.to_le_bytes());
    }
    let (result, reply) =
        world.control_nested(DEVICE, channel::CMD_CHANNEL_LIST, &request(3), &mut nested);
    // The top-level block is unchanged, pointers included.
    assert_eq!((result, reply), (0, request(3)));
    assert_eq!(
        (word(&nested, 0), word(&nested, 4), word(&nested, 8)),
        (0x11, 0xffff_ffff, 0x10)
    );
    assert_eq!(
        world
            .control(DEVICE, channel::CMD_CHANNEL_LIST, &request(0))
            .0,
        status::INVALID_ARGUMENT.0
    );
    // Without the nested buffers the request cannot be answered.
    assert_eq!(
        world
            .control(DEVICE, channel::CMD_CHANNEL_LIST, &request(1))
            .0,
        status::NOT_SUPPORTED.0
    );
    // 0x20801218: the provider's buffer list, summed by the original's rule.
    let mut params = vec![0u8; 16];
    put(&mut params, 0, CH0);
    assert_eq!(
        world
            .control(SUBDEVICE, channel::CMD_CTX_BUFFER_SIZE, &params)
            .0,
        status::INVALID_STATE.0
    );
    world.engine.buffers = vec![
        ContextBuffer {
            size: 0x11_1800,
            alignment: 0x1000,
        },
        ContextBuffer {
            size: 0xb300,
            alignment: 0x1000,
        },
        ContextBuffer {
            size: 0x2_0000,
            alignment: 0x1_0000,
        },
        ContextBuffer {
            size: 0x123,
            alignment: 0,
        },
    ];
    let (result, reply) = world.control(SUBDEVICE, channel::CMD_CTX_BUFFER_SIZE, &params);
    assert_eq!(result, 0);
    assert_eq!(
        u64::from_le_bytes(reply[8..16].try_into().unwrap()),
        0x1000 + 0x11_2000 + 0xc000 + 0x1_0000 + 0x2_0000 + 0x123
    );
    put(&mut params, 0, TSG);
    assert_eq!(
        world
            .control(SUBDEVICE, channel::CMD_CTX_BUFFER_SIZE, &params)
            .0,
        status::INVALID_CHANNEL.0
    );
    put(&mut params, 0, 0x1234);
    assert_eq!(
        world
            .control(SUBDEVICE, channel::CMD_CTX_BUFFER_SIZE, &params)
            .0,
        status::OBJECT_NOT_FOUND.0
    );
}

#[test]
fn timeslice_and_preempt() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    world.engine.take();
    let (result, reply) = world.control(TSG, channel::CMD_SET_TIMESLICE, &0x800u64.to_le_bytes());
    assert_eq!((result, reply), (0, 0x800u64.to_le_bytes().to_vec()));
    assert_eq!(
        world
            .node
            .classes
            .channels
            .group(world.client, TSG)
            .unwrap()
            .timeslice_us,
        0x800
    );
    // bWait = 1, no manual timeout: the captured request.
    assert_eq!(
        world
            .control(TSG, channel::CMD_PREEMPT, &[1, 0, 0, 0, 0, 0, 0, 0])
            .0,
        0
    );
    // A manual timeout above one second.
    let mut params = vec![0u8, 1, 0, 0, 0, 0, 0, 0];
    put(&mut params, 4, 1_000_001);
    assert_eq!(
        world.control(TSG, channel::CMD_PREEMPT, &params).0,
        status::INVALID_ARGUMENT.0
    );
    put(&mut params, 4, 500);
    assert_eq!(world.control(TSG, channel::CMD_PREEMPT, &params).0, 0);
    assert_eq!(
        world.engine.take(),
        [
            "preempt group=0 wait=1 timeout=None",
            "preempt group=0 wait=0 timeout=Some(1f4)"
        ]
    );
    // Scheduling encodes the updated timeslice (0x800 us -> timeout=0x80, scale=4) into the TSG header.
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, 0, SHARE))
            .0,
        0
    );
    let client = world.client;
    world
        .node
        .classes
        .channels
        .set_context_bound(client, CH0, true);
    world.engine.take();
    assert_eq!(world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    assert!(world
        .engine
        .log
        .contains(&String::from("runlist-group 80040001 1 0 0")));
    // Updating timeslice while scheduled resubmits the runlist with the new encoding.
    world.engine.take();
    assert_eq!(
        world
            .control(TSG, channel::CMD_SET_TIMESLICE, &0x1000u64.to_le_bytes())
            .0,
        0
    );
    assert!(world
        .engine
        .log
        .contains(&String::from("runlist-group 80050001 1 0 0")));
    // The commands of the group without a body.
    for cmd in [0xa06c_0102u32, 0xa06c_0104, 0xa06c_0106, 0xa06c_0107] {
        let size = super::server::control_info(cmd).unwrap().param_size as usize;
        assert_eq!(
            world.control(TSG, cmd, &vec![0u8; size]).0,
            status::NOT_SUPPORTED.0
        );
    }
}

#[test]
fn teardown_follows_the_original_order() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    for n in 0..2 {
        assert_eq!(
            world
                .channel(
                    TSG,
                    CH0 + n,
                    &ChannelParams::workload(u64::from(n), 0, SHARE)
                )
                .0,
            0
        );
        assert_eq!(
            world
                .alloc(CH0 + n, 0x5c00_0050 + n, channel::CLASS_COMPUTE, &[0; 16])
                .0,
            0
        );
        let client = world.client;
        world
            .node
            .classes
            .channels
            .set_context_bound(client, CH0 + n, true);
    }
    assert_eq!(world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    world.engine.take();
    world.node.classes.destroyed.clear();
    let ch0_phys = world
        .node
        .classes
        .channels
        .channel(world.client, CH0)
        .unwrap()
        .physical;
    let other = world
        .node
        .classes
        .channels
        .channel(world.client, CH1)
        .unwrap();
    let ch1_phys = other.physical;
    let group = world
        .node
        .classes
        .channels
        .group(world.client, TSG)
        .unwrap();
    let (ctx_93, gr_90) = (group.context, group.graphics_context);
    let entry = image::runlist_entry(other.userd, other.instance, other.id, 0).unwrap();
    // A channel free: its engine objects first, then its physical channel (0xc572), then the channel.
    assert_eq!(world.free(CH0), 0);
    assert_eq!(world.node.classes.destroyed, [0x5c00_0050, ch0_phys, CH0]);
    let log = world.engine.take();
    assert_eq!(log[0], "gr-free group=0 ch=0 last=0");
    let expected_entry = format!(
        "runlist-channel {:x} {:x} {:x} {:x}",
        entry[0], entry[1], entry[2], entry[3]
    );
    for step in [
        "disable ch=0",
        "preempt group=0 wait=1 timeout=None",
        "runlist-begin rl=0",
        "runlist-group 80030001 1 0 0",
        expected_entry.as_str(),
        "runlist-submit rl=0",
        "unbind ch=0",
        "instance-free ch=0 7fdb96000",
    ] {
        assert!(log.iter().any(|l| l == step), "missing {step} in {log:?}");
    }
    // A group free takes its remaining channel (and objects + physical), context share,
    // internal context objects, then the group.
    world.node.classes.destroyed.clear();
    assert_eq!(world.free(TSG), 0);
    assert_eq!(
        world.node.classes.destroyed,
        [
            ch0_phys,
            0x5c00_0051,
            ch1_phys,
            CH1,
            SHARE,
            ctx_93,
            gr_90,
            TSG
        ]
    );
    let log = world.engine.take();
    assert_eq!(log[0], "gr-free group=0 ch=1 last=1");
    // The last member leaves an empty runlist, which is still submitted.
    let rl = log.iter().position(|l| l == "runlist-begin rl=0").unwrap();
    assert_eq!(log[rl + 1], "runlist-submit rl=0");
    assert_eq!(log.last().unwrap(), "method-buffers-free group=0");
    assert_eq!(world.node.classes.len(), 5);
}

#[test]
fn client_free_destroys_channels_and_groups_first() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, NOTIFIER, SHARE))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0050, channel::CLASS_COMPUTE, &[0; 16])
            .0,
        0
    );
    let ch0_phys = world
        .node
        .classes
        .channels
        .channel(world.client, CH0)
        .unwrap()
        .physical;
    let group = world
        .node
        .classes
        .channels
        .group(world.client, TSG)
        .unwrap();
    let (ctx_93, gr_90) = (group.context, group.graphics_context);
    world.node.classes.destroyed.clear();
    let client = world.client;
    assert_eq!(world.free(client), 0);
    let order = world.node.classes.destroyed.clone();
    let position = |handle: u32| order.iter().position(|entry| *entry == handle).unwrap();
    // freePriority 1 (0xa06c, 0xc36f, 0xc572): the channel with its object and physical
    // channel, then the group with its context share and internal contexts, before priority-0 objects.
    assert_eq!(
        order[..7],
        [0x5c00_0050, ch0_phys, CH0, SHARE, ctx_93, gr_90, TSG]
    );
    for other in [NOTIFIER, USERD, SPACE, SUBDEVICE, DEVICE] {
        assert!(position(other) > position(TSG));
    }
    assert_eq!(*order.last().unwrap(), client);
    assert_eq!(world.node.classes.len(), 0);
    assert!(world.node.classes.channels.channel(client, CH0).is_none());
}

#[test]
fn dependants_are_invalidated_with_their_subtrees() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    for n in 0..2 {
        assert_eq!(
            world
                .channel(
                    TSG,
                    CH0 + n,
                    &ChannelParams::workload(
                        u64::from(n),
                        if n == 0 { NOTIFIER } else { 0 },
                        SHARE
                    )
                )
                .0,
            0
        );
        assert_eq!(
            world
                .alloc(CH0 + n, 0x5c00_0050 + n, channel::CLASS_COMPUTE, &[0; 16])
                .0,
            0
        );
    }
    let ch0_phys = world
        .node
        .classes
        .channels
        .channel(world.client, CH0)
        .unwrap()
        .physical;
    let ch1_phys = world
        .node
        .classes
        .channels
        .channel(world.client, CH1)
        .unwrap()
        .physical;
    world.engine.take();
    world.node.classes.destroyed.clear();
    // The notifier goes first: its channel is torn down, object and physical first, and keeps its handle.
    assert_eq!(world.free(NOTIFIER), 0);
    assert_eq!(
        world.node.classes.destroyed,
        [0x5c00_0050, ch0_phys, CH0, NOTIFIER]
    );
    assert_eq!(world.engine.log[0], "gr-free group=0 ch=0 last=0");
    assert!(world.engine.log.contains(&String::from("unbind ch=0")));
    assert_eq!(
        world
            .control(CH0, channel::CMD_WORK_SUBMIT_TOKEN, &[0; 4])
            .0,
        status::RESOURCE_LOST.0
    );
    // The handle is still assigned, and the channel list no longer knows it.
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(5, 0, SHARE))
            .0,
        status::INSERT_DUPLICATE_NAME.0
    );
    let mut nested = CH0.to_le_bytes().to_vec();
    let mut request = vec![0u8; 24];
    put(&mut request, 0, 1);
    world.control_nested(DEVICE, channel::CMD_CHANNEL_LIST, &request, &mut nested);
    assert_eq!(word(&nested, 0), channel::INVALID_CHANNEL);
    world.node.classes.destroyed.clear();
    assert_eq!(world.free(CH0), 0);
    assert_eq!(world.node.classes.destroyed, [0x5c00_0050, CH0]);
    // The context share goes: the channel that uses it is invalidated.
    world.node.classes.destroyed.clear();
    assert_eq!(world.free(SHARE), 0);
    assert_eq!(
        world.node.classes.destroyed,
        [0x5c00_0051, ch1_phys, CH1, SHARE]
    );
    // The address space goes: a context share and a group bound to it are invalidated.
    assert_eq!(
        world
            .alloc(TSG, SHARE, channel::CLASS_SHARE, &share_params(SPACE, 0, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(
                DEVICE,
                COPY_TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0xb)
            )
            .0,
        0
    );
    let copy_group = world
        .node
        .classes
        .channels
        .group(world.client, COPY_TSG)
        .unwrap();
    let (copy_ctx, copy_gr) = (copy_group.context, copy_group.graphics_context);
    world.node.classes.destroyed.clear();
    assert_eq!(world.free(SPACE), 0);
    assert_eq!(
        world.node.classes.destroyed,
        [copy_ctx, copy_gr, COPY_TSG, SHARE, SPACE]
    );
    assert_eq!(
        world.control(COPY_TSG, channel::CMD_PREEMPT, &[0; 8]).0,
        status::RESOURCE_LOST.0
    );
    assert!(world
        .node
        .classes
        .channels
        .group(world.client, TSG)
        .is_some());
}

#[test]
fn userd_frames_outlive_their_memory_object() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, 0, SHARE))
            .0,
        0
    );
    let extents = |world: &World| {
        (0..8)
            .filter_map(|index| world.node.classes.memory.video_extent(GPU, index))
            .count()
    };
    assert_eq!(extents(&world), 1);
    // Freeing the USERD memory object immediately returns its frames (chan-channel-free line 38818).
    assert_eq!(world.free(USERD), 0);
    assert!(world.node.classes.find(world.client, USERD).is_none());
    assert_eq!(extents(&world), 0);
    assert_eq!(
        world
            .node
            .classes
            .channels
            .channel(world.client, CH0)
            .unwrap()
            .userd_memory,
        0
    );
    assert_eq!(world.free(CH0), 0);
    assert_eq!(extents(&world), 0);
}

fn os_event(client: u32, fd: u32) -> [u8; 16] {
    let mut top = [0u8; 16];
    put(&mut top, 0, client);
    put(&mut top, 4, SUBDEVICE);
    put(&mut top, 8, fd);
    top
}
fn event_params(client: u32, index: u32, fd: u32) -> Vec<u8> {
    let mut params = vec![0u8; event::PARAMS];
    put(&mut params, 0, client);
    put(&mut params, 8, 0x79);
    put(&mut params, 12, index);
    put(&mut params, 16, fd);
    params
}

#[test]
fn os_event_escapes() {
    let mut world = World::new();
    let client = world.client;
    // The record remembers the file of the request (a device file here).
    let file = Caller {
        owner: 0x3000,
        ..world.who
    };
    let escape = |world: &mut World, number: u32, top: &[u8]| {
        let (result, top, _) = world.call(&file, number, false, top, &[], &mut []);
        (result, top)
    };
    let (result, top) = escape(
        &mut world,
        event::ESC_ALLOC_OS_EVENT,
        &os_event(client, 0x24),
    );
    assert_eq!((result, word(&top, 12)), (0, 0));
    // The same (client, descriptor) again.
    let (result, top) = escape(
        &mut world,
        event::ESC_ALLOC_OS_EVENT,
        &os_event(client, 0x24),
    );
    assert_eq!((result, word(&top, 12)), (0, 0x1a));
    // Another descriptor of the same file; a client handle nobody checks.
    assert_eq!(
        word(
            &escape(
                &mut world,
                event::ESC_ALLOC_OS_EVENT,
                &os_event(client, 0x25)
            )
            .1,
            12
        ),
        0
    );
    assert_eq!(
        word(
            &escape(
                &mut world,
                event::ESC_ALLOC_OS_EVENT,
                &os_event(0x1234, 0x24)
            )
            .1,
            12
        ),
        0
    );
    assert_eq!(world.node.classes.events.os_event_count(), 3);
    // A wrong size fails the ioctl and leaves the block alone.
    assert_eq!(
        escape(&mut world, event::ESC_ALLOC_OS_EVENT, &[0u8; 12]),
        (-22, vec![0u8; 12])
    );
    assert_eq!(
        escape(&mut world, event::ESC_FREE_OS_EVENT, &[0u8; 20]).0,
        -22
    );
    // Free: found once, then INVALID_EVENT.
    let (result, top) = escape(
        &mut world,
        event::ESC_FREE_OS_EVENT,
        &os_event(client, 0x24),
    );
    assert_eq!((result, word(&top, 12)), (0, 0));
    let (result, top) = escape(
        &mut world,
        event::ESC_FREE_OS_EVENT,
        &os_event(client, 0x24),
    );
    assert_eq!((result, word(&top, 12)), (0, 0x28));
    // Closing the file purges its records; freeing a client purges that client's.
    assert_eq!(world.node.classes.events.os_event_count(), 2);
    let control = world.who;
    world.call(
        &control,
        event::ESC_ALLOC_OS_EVENT,
        true,
        &os_event(client, 0x30),
        &[],
        &mut [],
    );
    world
        .node
        .close_full(&mut world.os, &mut world.engine, 0x3000);
    assert_eq!(world.node.classes.events.os_event_count(), 1);
    assert_eq!(world.free(client), 0);
    assert_eq!(world.node.classes.events.os_event_count(), 0);
}

#[test]
fn event_class_rules() {
    let mut world = World::new();
    let client = world.client;
    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, 0, SHARE))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0050, channel::CLASS_COMPUTE, &[0; 16])
            .0,
        0
    );
    // The request arrives on a device file that registered the control file: the adapter
    // passes the control file as the owner, so the client check passes.
    let who = world.who;
    let event = |world: &mut World, parent: u32, handle: u32, class: u32, params: &[u8]| {
        let mut top = [0u8; 0x30];
        put(&mut top, 0, client);
        put(&mut top, 4, parent);
        put(&mut top, 8, handle);
        put(&mut top, 12, class);
        top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        let (result, top, params) =
            world.call(&who, escape::RM_ALLOC, false, &top, params, &mut []);
        assert_eq!(result, 0);
        (word(&top, 40), word(&top, 12), params)
    };
    let graphics = 0x3800_000c;
    // No OS event record for the descriptor: hSrcResource is still written back.
    let (result, _, reply) = event(
        &mut world,
        SUBDEVICE,
        0x5c00_0070,
        0x79,
        &event_params(client, graphics, 0x24),
    );
    assert_eq!(
        (result, word(&reply, 4)),
        (status::OBJECT_NOT_FOUND.0, SUBDEVICE)
    );
    world.call(
        &who,
        event::ESC_ALLOC_OS_EVENT,
        false,
        &os_event(client, 0x24),
        &[],
        &mut [],
    );
    // The workload's subdevice event: NONSTALL, index 12 (graphics).
    let (result, class, reply) = event(
        &mut world,
        SUBDEVICE,
        0x5c00_0070,
        0x79,
        &event_params(client, graphics, 0x24),
    );
    assert_eq!((result, class, word(&reply, 4)), (0, 0x79, SUBDEVICE));
    // `data` comes back as an opaque non-zero cookie, not the descriptor.
    let cookie = u64::from_le_bytes(reply[16..24].try_into().unwrap());
    assert!(cookie != 0 && cookie != 0x24);
    assert_eq!(&reply[..4], &client.to_le_bytes());
    assert_eq!((word(&reply, 8), word(&reply, 12)), (0x79, graphics));
    let registered = world
        .node
        .classes
        .events
        .event(client, 0x5c00_0070)
        .unwrap();
    assert!(registered.nonstall && registered.source == SUBDEVICE);
    // The copy-engine indexes of the workload (25..30) and class 0x05 naming 0x79.
    for (n, index) in (25..=30).enumerate() {
        let (result, class, _) = event(
            &mut world,
            SUBDEVICE,
            0x5c00_0071 + n as u32,
            if n == 0 { 0x05 } else { 0x79 },
            &event_params(client, 0x3800_0000 | index, 0x24),
        );
        assert_eq!((result, class), (0, if n == 0 { 0x05 } else { 0x79 }));
    }
    // An index that names no engine; NONSTALL on something that is no subdevice.
    assert_eq!(
        event(
            &mut world,
            SUBDEVICE,
            0x5c00_0080,
            0x79,
            &event_params(client, 0x3800_0001, 0x24)
        )
        .0,
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        event(
            &mut world,
            0x5c00_0050,
            0x5c00_0080,
            0x79,
            &event_params(client, graphics, 0x24)
        )
        .0,
        status::INVALID_ARGUMENT.0
    );
    // The workload's object events: indexes 1..4 on the compute object, no NONSTALL.
    for index in 1..=4u32 {
        let (result, _, reply) = event(
            &mut world,
            0x5c00_0050,
            0x5c00_0080 + index,
            0x79,
            &event_params(client, 0x3000_0000 | index, 0x24),
        );
        assert_eq!((result, word(&reply, 4)), (0, 0x5c00_0050));
    }
    assert_eq!(
        event(
            &mut world,
            CH0,
            0x5c00_0090,
            0x79,
            &event_params(client, 0x3000_0001, 0x24)
        )
        .0,
        0
    );
    // A source that implements no notifier interface.
    for source in [DEVICE, TSG, SHARE, USERD, SPACE] {
        assert_eq!(
            event(
                &mut world,
                source,
                0x5c00_0091,
                0x79,
                &event_params(client, 0x3000_0001, 0x24)
            )
            .0,
            status::INVALID_OBJECT.0,
            "source {source:#x}"
        );
    }
    // A parent that does not exist; kernel callbacks; a class 0x05 that names no event
    // class.
    assert_eq!(
        event(
            &mut world,
            0x4321,
            0x5c00_0091,
            0x79,
            &event_params(client, graphics, 0x24)
        )
        .0,
        status::OBJECT_NOT_FOUND.0
    );
    assert_eq!(
        event(
            &mut world,
            SUBDEVICE,
            0x5c00_0091,
            0x78,
            &event_params(client, graphics, 0x24)
        )
        .0,
        status::ILLEGAL_ACTION.0
    );
    let mut wrong = event_params(client, graphics, 0x24);
    put(&mut wrong, 8, 0x80);
    assert_eq!(
        event(&mut world, SUBDEVICE, 0x5c00_0091, 0x05, &wrong).0,
        status::INVALID_CLASS.0
    );
    // hParentClient 0: the object is re-parented under the client itself.
    let (result, _, reply) = event(
        &mut world,
        SUBDEVICE,
        0x5c00_0092,
        0x79,
        &event_params(0, graphics, 0x24),
    );
    assert_eq!((result, word(&reply, 4)), (0, SUBDEVICE));
    assert_eq!(
        world
            .node
            .server
            .object(client, 0x5c00_0092)
            .unwrap()
            .parent,
        client
    );
    let count = world.node.classes.events.event_count();
    assert_eq!(count, 1 + 6 + 4 + 1 + 1);
    // Events go with their own free and with the object they hang under.
    assert_eq!(world.free(0x5c00_0070), 0);
    assert_eq!(world.node.classes.events.event_count(), count - 1);
    assert_eq!(world.free(0x5c00_0050), 0);
    assert_eq!(world.node.classes.events.event_count(), count - 5);
    // Freeing the OS event record leaves registered events alone.
    world.call(
        &who,
        event::ESC_FREE_OS_EVENT,
        false,
        &os_event(client, 0x24),
        &[],
        &mut [],
    );
    assert_eq!(world.node.classes.events.event_count(), count - 5);
    assert_eq!(world.free(client), 0);
    assert_eq!(world.node.classes.events.event_count(), 0);
}

/// The kernel node has no hardware side: after their parameter checks the channel classes
/// answer NOT_SUPPORTED and leave nothing behind.
#[test]
fn without_an_engine_the_classes_are_unavailable() {
    let mut world = World::new();
    world.engine.present = false;
    let before = world.node.server.resource_count();
    assert_eq!(
        world
            .alloc(DEVICE, TSG, channel::CLASS_GROUP, &group_params(0, 0, 2))
            .0,
        status::INVALID_ARGUMENT.0
    );
    assert_eq!(
        world
            .alloc(DEVICE, TSG, channel::CLASS_GROUP, &group_params(0, 0, 1))
            .0,
        status::NOT_SUPPORTED.0
    );
    // A channel directly under the device: unique id advances, cid is not written on failure.
    let (result, reply) = world.channel(DEVICE, CH0, &ChannelParams::workload(0, 0, 0));
    assert_eq!((result, word(&reply, 0x84)), (status::NOT_SUPPORTED.0, 0));
    assert_eq!(world.node.classes.channels.unique, 1);
    // The classes below a group or a channel find no parent.
    assert_eq!(
        world
            .alloc(TSG, SHARE, channel::CLASS_SHARE, &share_params(SPACE, 1, 0))
            .0,
        status::OBJECT_NOT_FOUND.0
    );
    assert_eq!(
        world
            .alloc(
                DEVICE,
                SHARE,
                channel::CLASS_SHARE,
                &share_params(SPACE, 1, 0)
            )
            .0,
        status::INVALID_OBJECT_PARENT.0
    );
    for class in [channel::CLASS_COMPUTE, channel::CLASS_COPY] {
        assert_eq!(
            world.alloc(DEVICE, 0x5c00_0050, class, &[0; 8]).0,
            status::INVALID_OBJECT_PARENT.0
        );
    }
    assert!(world.engine.log.is_empty());
    assert_eq!(world.node.server.resource_count(), before);
    assert_eq!(
        world.node.classes.channels.groups.iter().flatten().count(),
        0
    );
    // The plain entry points of the node use no engine at all.
    let mut top = [0u8; 0x30];
    put(&mut top, 0, world.client);
    put(&mut top, 4, DEVICE);
    put(&mut top, 8, TSG);
    put(&mut top, 12, channel::CLASS_GROUP);
    top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    let call = Call {
        caller: world.who,
        escape: escape::RM_ALLOC,
        control_node: true,
    };
    let mut params = group_params(0, 0, 1);
    let mut writes = UserWrites::default();
    assert_eq!(
        world
            .node
            .execute_with(&mut world.os, &call, &mut top, &mut params, &mut writes),
        0
    );
    assert_eq!(word(&top, 40), status::NOT_SUPPORTED.0);
}

#[test]
fn provider_failures_leave_no_object() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    for (name, failure) in [
        ("instance-alloc", status::NO_MEMORY),
        ("write", status::INVALID_STATE),
        ("zero", status::INVALID_STATE),
        ("modify", status::INVALID_STATE),
        ("userd-clear", status::NOT_SUPPORTED),
    ] {
        world.engine.fail = Some((name, failure));
        assert_eq!(
            world
                .channel(TSG, CH0, &ChannelParams::workload(0, 0, SHARE))
                .0,
            failure.0,
            "{name}"
        );
        assert!(world
            .node
            .classes
            .channels
            .channel(world.client, CH0)
            .is_none());
        if name != "instance-alloc" {
            assert!(world
                .engine
                .log
                .last()
                .unwrap()
                .starts_with("instance-free"));
        }
    }
    world.engine.fail = Some(("method-buffers-alloc", status::NO_MEMORY));
    assert_eq!(
        world
            .alloc(
                DEVICE,
                COPY_TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0)
            )
            .0,
        status::NO_MEMORY.0
    );
    world.engine.fail = None;
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, 0, SHARE))
            .0,
        0
    );
    // A graphics object the provider refuses.
    world.engine.fail = Some(("gr-alloc", status::NOT_SUPPORTED));
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0050, channel::CLASS_COMPUTE, &[0; 16])
            .0,
        status::NOT_SUPPORTED.0
    );
    assert!(world
        .node
        .classes
        .channels
        .object(world.client, 0x5c00_0050)
        .is_none());
}

/// Rules taken from the REA notes (Q3.1, Q3.3, Q4.2, Q4.4).
#[test]
fn rules_of_the_physical_side() {
    let mut world = World::new();
    // A copy group that is scheduled: a channel that joins it is bound, enabled and put
    // on the runlist by its own allocation.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                COPY_TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0xb)
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(COPY_TSG, CH0, &ChannelParams::workload(0, 0, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0060, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(
        world.control(COPY_TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    world.engine.take();
    assert_eq!(
        world
            .channel(COPY_TSG, CH1, &ChannelParams::workload(1, 0, 0))
            .0,
        0
    );
    let log = world.engine.take();
    let bind = log
        .iter()
        .position(|line| line.starts_with("bind ch=1"))
        .unwrap();
    assert!(log[bind - 1].starts_with("end ") && log[bind + 1] == "enable ch=1");
    assert_eq!(log[bind + 2], "runlist-begin rl=2");
    assert_eq!(log[bind + 3], "runlist-group 80030001 2 0 0");
    assert_eq!(log.last().unwrap(), "runlist-submit rl=2");
    // Flags bit 6 (physical channel +0x3b0): accepted and skips schedule_joined.
    world.engine.take();
    assert_eq!(
        world
            .channel(
                COPY_TSG,
                CH0 + 2,
                &ChannelParams {
                    flags: 1 << 6,
                    ..ChannelParams::workload(2, 0, 0)
                }
            )
            .0,
        0
    );
    assert!(!world
        .engine
        .take()
        .iter()
        .any(|line| line.starts_with("bind ")));
    // A copy object that goes waits for its channel to idle; the channel free follows.
    world.engine.take();
    assert_eq!(world.free(0x5c00_0060), 0);
    assert_eq!(world.engine.take(), ["idle ch=0"]);
    // A graphics channel that joins a scheduled group: not established, refused, and
    // nothing of it is left.
    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(TSG, CH0 + 3, &ChannelParams::workload(3, 0, SHARE))
            .0,
        0
    );
    let client = world.client;
    world
        .node
        .classes
        .channels
        .set_context_bound(client, CH0 + 3, true);
    assert_eq!(world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    assert_eq!(
        world
            .channel(TSG, CH0 + 4, &ChannelParams::workload(4, 0, SHARE))
            .0,
        status::NOT_SUPPORTED.0
    );
    assert!(world
        .node
        .classes
        .channels
        .channel(client, CH0 + 4)
        .is_none());
    assert_eq!(world.node.classes.channels.member_count(client, TSG), 1);
    // A context share for a group that already has channels would rewrite their instance
    // blocks: not implemented, and its subcontext id is not consumed.
    assert_eq!(
        world
            .alloc(
                TSG,
                0x5c00_0012,
                channel::CLASS_SHARE,
                &share_params(SPACE, 1, 0)
            )
            .0,
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        world
            .node
            .classes
            .channels
            .group(client, TSG)
            .unwrap()
            .subcontexts,
        1 << 0x3f
    );
    // No group id left: 0x4f.
    world.engine.kernel.channels = 2;
    assert_eq!(
        world
            .alloc(
                DEVICE,
                0x5c00_0041,
                channel::CLASS_GROUP,
                &group_params(0, 0, 1)
            )
            .0,
        status::NO_FREE_FIFOS.0
    );
}

/// The sequence of the guest test (`tests/vm/rmapi_user_test.c`, slice 6 block): what the
/// kernel node answers without an engine side, statuses in the same order.
#[test]
fn kernel_node_exposure_sequence() {
    let mut world = World::new();
    world.engine.present = false;
    let client = world.client;
    let who = world.who;
    let mut tsg = group_params(0, 0, 1);
    let group = |world: &mut World, parent: u32, params: &[u8]| {
        world
            .alloc(parent, 0x5c00_0030, channel::CLASS_GROUP, params)
            .0
    };
    assert_eq!(group(&mut world, DEVICE, &tsg), 0x56);
    put(&mut tsg, 12, 2);
    assert_eq!(group(&mut world, DEVICE, &tsg), 0x1f);
    put(&mut tsg, 12, 1);
    put(&mut tsg, 8, SUBDEVICE);
    assert_eq!(group(&mut world, DEVICE, &tsg), 0x33);
    put(&mut tsg, 8, 0);
    assert_eq!(group(&mut world, SUBDEVICE, &tsg), 0x36);
    assert_eq!(group(&mut world, DEVICE, &[]), 0x1f);
    assert_eq!(
        world
            .alloc(
                DEVICE,
                0x5c00_0031,
                channel::CLASS_SHARE,
                &share_params(0, 1, 0)
            )
            .0,
        0x36
    );
    let mut chan = vec![0u8; channel::CHANNEL_PARAMS];
    let (result, reply) = world.alloc(DEVICE, 0x5c00_0032, channel::CLASS_CHANNEL, &chan);
    assert_eq!((result, word(&reply, 0x84)), (0x56, 0));
    let (result, reply) = world.alloc(DEVICE, 0x5c00_0032, channel::CLASS_CHANNEL, &chan);
    assert_eq!((result, word(&reply, 0x84)), (0x56, 0));
    put(&mut chan, 0x14, 1);
    let (result, reply) = world.alloc(DEVICE, 0x5c00_0032, channel::CLASS_CHANNEL, &chan);
    assert_eq!((result, word(&reply, 0x84)), (0x56, 0));
    put(&mut chan, 0x14, 0);
    put(&mut chan, 0x18, 1);
    put(&mut chan, 0x1c, 1);
    let (result, reply) = world.alloc(DEVICE, 0x5c00_0032, channel::CLASS_CHANNEL, &chan);
    assert_eq!((result, word(&reply, 0x84)), (0x1f, 0));
    for class in [channel::CLASS_COMPUTE, channel::CLASS_COPY] {
        assert_eq!(world.alloc(DEVICE, 0x5c00_0033, class, &[0; 16]).0, 0x36);
    }
    let mut listing = vec![0u8; 24];
    assert_eq!(
        world.control(DEVICE, channel::CMD_CHANNEL_LIST, &listing).0,
        0x1f
    );
    put(&mut listing, 0, 1);
    assert_eq!(
        world.control(DEVICE, channel::CMD_CHANNEL_LIST, &listing).0,
        0x56
    );
    let mut query = vec![0u8; 16];
    put(&mut query, 0, 0x1234);
    assert_eq!(
        world
            .control(SUBDEVICE, channel::CMD_CTX_BUFFER_SIZE, &query)
            .0,
        0x57
    );
    assert_eq!(
        world.control(DEVICE, channel::CMD_SCHEDULE, &[0; 3]).0,
        0x56
    );
    // Events through a device file. The file that issues the OS event escapes is the
    // device file itself; the class requests arrive with the control file as owner.
    let device_file = Caller {
        owner: 0x7000,
        ..who
    };
    let fd = 5;
    let os = |world: &mut World, number: u32, top: &[u8]| {
        let (result, top, _) = world.call(&device_file, number, false, top, &[], &mut []);
        (result, if top.len() == 16 { word(&top, 12) } else { 0 })
    };
    let record = os_event(client, fd);
    assert_eq!(os(&mut world, event::ESC_ALLOC_OS_EVENT, &record), (0, 0));
    assert_eq!(
        os(&mut world, event::ESC_ALLOC_OS_EVENT, &record),
        (0, 0x1a)
    );
    assert_eq!(
        os(&mut world, event::ESC_ALLOC_OS_EVENT, &record[..12]).0,
        -22
    );
    let make = |world: &mut World,
                control_node: bool,
                parent: u32,
                handle: u32,
                class: u32,
                params: &[u8]| {
        let mut top = [0u8; 0x30];
        put(&mut top, 0, client);
        put(&mut top, 4, parent);
        put(&mut top, 8, handle);
        put(&mut top, 12, class);
        top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        let (result, top, params) =
            world.call(&who, escape::RM_ALLOC, control_node, &top, params, &mut []);
        assert_eq!(result, 0);
        (
            word(&top, 40),
            word(&params, 4),
            u64::from_le_bytes(params[16..24].try_into().unwrap()),
        )
    };
    let hev = 0x5c00_0040;
    let (result, source, data) = make(
        &mut world,
        false,
        SUBDEVICE,
        hev,
        0x79,
        &event_params(client, 0x3800_000c, fd),
    );
    assert!(result == 0 && source == SUBDEVICE && data != 0 && data != u64::from(fd));
    assert_eq!(
        make(
            &mut world,
            false,
            SUBDEVICE,
            hev + 1,
            0x79,
            &event_params(client, 0x3800_000c, 9999)
        ),
        (0x57, SUBDEVICE, 9999)
    );
    assert_eq!(
        make(
            &mut world,
            false,
            SUBDEVICE,
            hev + 1,
            0x79,
            &event_params(client, 0x3800_0001, fd)
        )
        .0,
        0x56
    );
    let (result, source, _) = make(
        &mut world,
        false,
        DEVICE,
        hev + 1,
        0x79,
        &event_params(client, 0x3000_000c, fd),
    );
    assert_eq!((result, source), (0x31, DEVICE));
    let (result, _, data) = make(
        &mut world,
        true,
        SUBDEVICE,
        hev + 1,
        0x05,
        &event_params(client, 0x3800_0019, fd),
    );
    assert!(result == 0 && data != u64::from(fd));
    assert_eq!(os(&mut world, event::ESC_FREE_OS_EVENT, &record), (0, 0));
    assert_eq!(os(&mut world, event::ESC_FREE_OS_EVENT, &record), (0, 0x28));
    assert_eq!(
        make(
            &mut world,
            false,
            SUBDEVICE,
            hev + 2,
            0x79,
            &event_params(client, 0x3800_000c, fd)
        )
        .0,
        0x57
    );
    assert_eq!(world.free(hev), 0);
    assert_eq!(
        os(&mut world, event::ESC_ALLOC_OS_EVENT, &os_event(client, 77)),
        (0, 0)
    );
    // The device file closes with a record left; then the GPU goes with an event left.
    world.node.close_with(&mut world.os, 0x7000);
    assert_eq!(world.node.classes.events.os_event_count(), 0);
    assert_eq!(world.node.classes.events.event_count(), 1);
    world.node.gpu_release_with(&mut world.os, 0);
    assert_eq!(world.node.classes.events.event_count(), 0);
    assert!(world.engine.log.is_empty());
}

#[test]
fn gpu_release_full_stops_and_unbinds_scheduled_channel() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, NOTIFIER, SHARE))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0050, channel::CLASS_COMPUTE, &[0; 16])
            .0,
        0
    );
    let client = world.client;
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH0, true));
    assert_eq!(world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    world.engine.log.clear();

    let freed = world
        .node
        .gpu_release_full(&mut world.os, &mut world.engine, 0);
    assert!(freed > 0);
    assert!(
        world.engine.log.iter().any(|e| e.contains("disable ch=0")),
        "gpu_release_full must disable scheduled channel hardware on last device-node close: {:?}",
        world.engine.log
    );
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e.contains("preempt group=0")),
        "gpu_release_full must preempt scheduled group on last device-node close: {:?}",
        world.engine.log
    );
    assert!(
        world.engine.log.iter().any(|e| e.contains("unbind ch=0")),
        "gpu_release_full must unbind scheduled channel hardware on last device-node close: {:?}",
        world.engine.log
    );
}

/// Generated handles for tests that drive the channel table without a resource server.
fn generated(_: u32, _: u32) -> Option<u32> {
    use std::sync::atomic::{AtomicU32, Ordering};
    static NEXT: AtomicU32 = AtomicU32::new(0xcaf0_0000);
    Some(NEXT.fetch_add(1, Ordering::Relaxed))
}

struct NoServices;
impl RamfcServices for NoServices {
    fn register_timeslice(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(status::OK)
    }
    fn resolve_copy_engine_runlist(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(status::OK)
    }
    fn flush_system_memory(&mut self, _: &[u8]) -> Result<NvStatus, NvStatus> {
        Ok(status::OK)
    }
}

/// Applying the RAMFC write list to zeroed memory gives the image of the verified
/// encoder, for every combination of the optional inputs.
#[test]
fn ramfc_write_list_reproduces_the_encoder() {
    for (flag_3f9, mode, buffer, veid) in [
        (false, None, None, 0u8),
        (true, Some(2), Some(0x2_0490_0000u64), 0x3f),
        (true, Some(1), Some(0x204_1000), 1),
        (false, Some(2), None, 7),
    ] {
        let parameters = RamfcParameters {
            gpfifo_va: 0x2_0040_3000,
            gpfifo_entries: 0x400,
            channel_id: 0x2f,
            veid,
            device_mask: 0,
            default_device: 0,
            acquire_timeout_ms: 0,
            acquire_timeout_enabled: false,
            privileged: false,
            flag_3f9,
            engine_mode_84c: mode,
            method_buffer: buffer,
        };
        let mut expected = [0u8; image::RAMFC_IMAGE_BYTES];
        fifo::initialize_ramfc(&mut expected, parameters, &mut NoServices).unwrap();
        let mut built = [0u8; image::RAMFC_IMAGE_BYTES];
        let mut order = Vec::new();
        let result = image::ramfc_words(&expected, &parameters, &mut |op| {
            match op {
                image::Op::Write(words) => {
                    for (offset, value) in words {
                        order.push(*offset);
                        built[*offset as usize..*offset as usize + 4]
                            .copy_from_slice(&value.to_le_bytes());
                    }
                }
                image::Op::Write64 { .. } | image::Op::Flush => unreachable!(),
                image::Op::Modify { offset, clear, set } => {
                    order.push(offset);
                    let at = offset as usize;
                    let old = word(&built, at);
                    put(&mut built, at, old & !clear | set);
                }
            }
            status::OK
        });
        assert_eq!(result, status::OK);
        assert_eq!(built[..], expected[..]);
        // The slot order of `_nv028300rm`.
        let mut slots = vec![
            0x48, 0x4c, 0x00, 0x14, 0x10, 0x84, 0x94, 0x9c, 0x30, 0xf8, 0xe8, 0xe4, 0xfc, 0x218,
            0xf4,
        ];
        if buffer.is_some() {
            slots.extend([0x220, 0x224]);
        }
        slots.extend([0xf4, 0xf4, 0xac]);
        assert_eq!(order, slots);
    }
}

#[test]
fn runlist_words_match_the_fifo_encoder() {
    let instance = Instance {
        address: 0x7_fdb9_6000,
        aperture: Aperture::Video,
    };
    let whole = fifo::single_channel_runlist(RunlistChannel {
        tsg: 5,
        channel: 1,
        runqueue: 1,
        instance_address: instance.address,
        instance_aperture: instance.aperture,
        userd_address: 0x7_eee3_0000,
        userd_aperture: Aperture::Video,
        timeslice_scale: 3,
        timeslice_timeout: 0x80,
    })
    .unwrap();
    assert_eq!(image::runlist_header(0x80, 3, 1, 5), whole[..4]);
    assert_eq!(
        image::runlist_entry(0x7_eee3_0000, instance, 1, 1).unwrap(),
        whole[4..]
    );
    assert_eq!(image::runlist_header(0x80, 3, 1, 0)[0], 0x8003_0001);
    // An instance block that is not page-aligned has no entry.
    assert!(image::runlist_entry(
        0x7_eee3_0000,
        Instance {
            address: 0x123,
            aperture: Aperture::Video
        },
        1,
        0
    )
    .is_none());
}

#[test]
fn context_buffer_total_rule() {
    let buffer = |size, alignment| ContextBuffer { size, alignment };
    assert_eq!(image::context_buffer_total(&[]), 0);
    // The workload's reply 0xea7000 from one buffer list that sums to it.
    assert_eq!(
        image::context_buffer_total(&[buffer(0xea_5800, 0x1000)]),
        0xea_7000
    );
    // One extra alignment at every change, none for a repeat.
    assert_eq!(
        image::context_buffer_total(&[
            buffer(0x1000, 0x1000),
            buffer(0x1001, 0x1000),
            buffer(0x10, 0x2_0000),
            buffer(0x10, 0x1000)
        ]),
        0x1000 + 0x1000 + 0x2000 + 0x2_0000 + 0x2_0000 + 0x1000 + 0x1000
    );
}

#[test]
fn nonstall_indexes() {
    for index in [12, 23, 25, 30, 32, 35, 146, 153, 166, 175, 180, 183] {
        assert!(event::nonstall_engine_exists(index), "{index}");
    }
    for index in [
        0, 1, 11, 33, 34, 36, 37, 41, 114, 134, 145, 154, 165, 176, 0xffff,
    ] {
        assert!(!event::nonstall_engine_exists(index), "{index}");
    }
}

#[test]
fn register_windows_usermode_and_subdevice_master() {
    let mut world = World::new();
    let client = world.client;
    let usermode = 0x5c00_0080;
    let master = 0x5c00_0081;
    // 0xc361 VOLTA_USERMODE_A and 0x90e6 GF100_SUBDEVICE_MASTER under subdevice.
    assert_eq!(
        world
            .alloc(SUBDEVICE, usermode, memory::CLASS_USERMODE, &[])
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(SUBDEVICE, master, memory::CLASS_SUBDEVICE_MASTER, &[])
            .0,
        0
    );
    // 0xd01 reports ADDR_SPACE_REGMEM (3) for both.
    for handle in [usermode, master] {
        let mut params = [0u8; 12];
        put(&mut params, 0, handle);
        let (result, reply) = world.control(client, memory::CMD_ADDR_SPACE_TYPE, &params);
        assert_eq!((result, word(&reply, 8)), (0, memory::ADDR_SPACE_REGMEM));
    }
    // 0x90e60101 returns NV_PMC_INTR_0 (0x100), ECC mask (0x0200_3000), NVLINK mask (0x0040_0000).
    let (result, reply) = world.control(master, memory::CMD_MASTER_ERROR_INTR, &[0u8; 16]);
    assert_eq!(
        (
            result,
            word(&reply, 0),
            word(&reply, 4),
            word(&reply, 8),
            word(&reply, 12)
        ),
        (0, 0x100, 0x0200_3000, 0x0200_3000, 0x0040_0000)
    );
    // RM_MAP_MEMORY and RM_UNMAP_MEMORY for 0xc361 (BAR0+0x810000, 64 KiB) and 0x90e6 (BAR0+0, 4 KiB).
    for (handle, len, expected_addr) in [
        (usermode, 0x1_0000u64, 0xec81_0000u64),
        (master, 0x1000u64, 0xec00_0000u64),
    ] {
        let mut map = [0u8; 0x38];
        put(&mut map, 0, client);
        put(&mut map, 4, SUBDEVICE);
        put(&mut map, 8, handle);
        map[24..32].copy_from_slice(&len.to_le_bytes());
        put(&mut map, 48, 5);
        let (rc, out, _) = world.call(
            &world.who.clone(),
            escape::RM_MAP_MEMORY,
            true,
            &map,
            &[],
            &mut [],
        );
        assert_eq!(rc, 0);
        assert_eq!(word(&out, 40), 0);
        assert_eq!(
            u64::from_le_bytes(out[32..40].try_into().unwrap()),
            expected_addr
        );
        assert_eq!((word(&out, 44) >> 23) & 7, 6);
        let mut unmap = [0u8; 0x20];
        put(&mut unmap, 0, client);
        put(&mut unmap, 4, SUBDEVICE);
        put(&mut unmap, 8, handle);
        unmap[16..24].copy_from_slice(&expected_addr.to_le_bytes());
        let (rc, out, _) = world.call(
            &world.who.clone(),
            escape::RM_UNMAP_MEMORY,
            true,
            &unmap,
            &[],
            &mut [],
        );
        assert_eq!((rc, word(&out, 24)), (0, 0));
    }
}

/// When CE scrubbing times out during `NV01_MEMORY_LOCAL_USER` (`0x40`) allocation,
/// rebuilding the shared CE3 runlist through `RunlistOwner` preserves already-scheduled RM
/// CE3 channels (keeping `on_runlist` / `group.in_use` consistent), and `video_memory`
/// fails closed without registering the memory object.
#[test]
fn scrub_teardown_preserves_scheduled_rm_ce3_channel_and_fails_closed() {
    let mut world = World::new();
    let client = world.client;
    // Engine 12 = CE3 -> runlist 3 in `test_runlist`.
    let ce3_rl = test_runlist(12).unwrap();
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 12)
            )
            .0,
        0
    );
    assert_eq!(
        world.channel(TSG, CH0, &ChannelParams::workload(0, 0, 0)).0,
        0
    );
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0060, channel::CLASS_COPY, &copy_params(1, 0xc))
            .0,
        0
    );
    assert_eq!(world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    let sched_log = world.engine.take();
    let expected_group = sched_log
        .iter()
        .find(|line| line.starts_with("runlist-group "))
        .cloned()
        .expect("scheduled CE3 group entry");
    let expected_channel = sched_log
        .iter()
        .find(|line| line.starts_with("runlist-channel "))
        .cloned()
        .expect("scheduled CE3 channel entry");

    // Simulate a CE scrub timeout that rebuilds the shared CE3 runlist through RunlistOwner.
    world.engine.scrub_rebuild_runlist = Some(ce3_rl);
    world.engine.fail = Some(("scrub", NvStatus(0x65)));
    let mut video = hex("6303d0c10000000001c101000000000000000000000000000000001800000000000000000000000000000000000000000000000000000000000000000000000000002000000000000000200000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000");
    put(&mut video, 0, client);
    let scrub_handle = 0x5555_0040;
    assert_eq!(
        world
            .alloc_in(client, DEVICE, scrub_handle, memory::CLASS_VIDEO, &video)
            .0,
        0x65
    );
    // The failed allocation must not have registered a memory object.
    assert!(world
        .node
        .classes
        .memory
        .find(client, scrub_handle)
        .is_none());
    // The rebuilt runlist must still include the scheduled RM CE3 group & channel.
    let rebuild_log = world.engine.take();
    assert_eq!(
        rebuild_log[1..],
        [
            format!("runlist-begin rl={ce3_rl:x}"),
            expected_group,
            expected_channel,
            format!("runlist-submit rl={ce3_rl:x}"),
        ]
    );
    assert!(
        world
            .node
            .classes
            .channels
            .group(client, TSG)
            .unwrap()
            .in_use
    );
}

/// The record of the original (`tools/check_rmapi_channel_binary.py`). Until that record
/// exists this only checks that the path is given.
#[test]
#[ignore = "needs NV_RS_RMAPI_CHANNEL_ORACLE (target/rmapi/original-rmapi-channel.txt)"]
fn compare_original_channel() {
    let path = std::env::var("NV_RS_RMAPI_CHANNEL_ORACLE").expect("NV_RS_RMAPI_CHANNEL_ORACLE");
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(!text.is_empty(), "{path} is empty");
    panic!(
        "the record at {path} exists but its replay is not written yet: see \
         rmapi-implementation-notes.md 11.8"
    );
}
