//! Tests of the CPU side of the UVM file interface.
//!
//! * Unit cases transcribed from the public source of nvidia-uvm 580.178.04 (class [S]):
//!   each names the function whose rule it checks. They are not an oracle of the loaded
//!   module; the capture replay below is the only comparison with observed behaviour.
//! * `ioctl_layout_matches_the_public_headers` (ignored): the routing table and the field
//!   offsets the handlers use against `target/uvm/ioctl-layout.txt`.
//! * `captured_uvm_requests_are_answered_as_by_the_original` (ignored): the 192 UVM ioctls
//!   of a captured libcuda run on the original driver, replied byte for byte.
use super::channel_stop;
use super::gpu_ops::Unavailable;
use super::ioctl::{self, put32, put64, MappingAttributes};
use super::mmu_v3::{va_indices_4k, NUM_VA_BITS};
use super::status;
use super::va_space::*;
use nv_rs_abi::NvStatus;
extern crate std;
use std::{format, string::String, vec, vec::Vec};

type TestFile = File<64, 40>;
const ENV: Environment = Environment::PROPRIETARY_BUILD;
const MM_ENV: Environment = Environment {
    va_space_mm: true,
    pageable_memory: true,
    ..Environment::PROPRIETARY_BUILD
};
const UUID_A: [u8; 16] = [0xa1; 16];
const UUID_B: [u8; 16] = [0xb2; 16];
const UUID_C: [u8; 16] = [0xc3; 16];

/// A backend that accepts everything, records what it was asked and fails one operation
/// on request.
#[derive(Default)]
struct Mock {
    log: Vec<String>,
    fail: Option<(&'static str, NvStatus)>,
    /// The operation that gives `Err(Unavailable)` instead of running.
    unavailable: Option<&'static str>,
    pool_free_failure: Option<NvStatus>,
    known: Vec<[u8; 16]>,
    next_token: u64,
    /// Resources `retain_channel` reports, by channel object handle.
    channels: Vec<(u32, Option<u32>, Vec<ChannelResource>)>,
    /// Optional `NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_*` override (0 = Volta default).
    arch: u32,
    /// `PMC_BOOT_0` implementation for `GpuProperties::for_arch_impl`. `0` matches `for_arch`.
    implementation: u32,
    /// Fault injection for `stop_channel`: the answers GSP-RM gives STOP_CHANNEL and the
    /// EVICT_CTX after it (`Err(errno)`: no answer), sent through
    /// `channel_stop::gsp_stop_channel` as for a graphics channel with a subdevice. `None`:
    /// the stop is confirmed without any control.
    stop_replies: Option<[Result<u32, i32>; 2]>,
    /// Injected flag simulating an unconfirmed rollback TLB invalidate after `map_external`.
    rollback_pending: bool,
    /// Optional outcome override for `quarantine_uninvalidated_va_space` when `unbind_pdb` is true.
    unconfirmed_quarantine_unset: bool,
    /// Optional per-token failure for `map_external` (for multi-GPU rollback tests).
    fail_map_token: Option<(u64, NvStatus)>,
    /// Optional pre-unmap failure returned via `unmap_external_checked` (`PreUnmapFailed`).
    pre_unmap_fail: Option<NvStatus>,
    /// Optional post-clear failure for `managed_unmap_gpu`: clears the matching mapping before
    /// returning the injected status (modelling a post-clear TLB invalidate timeout).
    managed_unmap_post_clear_fail: Option<(&'static str, NvStatus)>,
    /// Every `prepare_external_replace_tables` call observed (even when succeeding).
    prepare_replace_calls: Vec<String>,
    /// Every `release_external_replace_reservations` call observed.
    release_replace_calls: Vec<String>,
    /// Every `flush_pending_external_rollback` call observed.
    rollback_flush_calls: Vec<String>,
    /// Every `external_alloc_access` call observed.
    external_access_calls: Vec<String>,
    /// When true, `external_alloc_access` models a `device_read_only` backing (rejecting
    /// writable `mapping_type` 1/2 with `INVALID_ACCESS_TYPE`).
    read_only_backing: bool,
    /// When true, `destroy_gpu_va_space` keeps the tree alive (modelling deferred root retirement
    /// or pending TLB invalidation) until [`Self::complete_deferred_destroy`] runs.
    defer_destroy: bool,
    /// The page tree of each GPU VA space, as the kernel backend keeps them (`uvm_node.rs`):
    /// destroyed with the GPU VA space unless kept, with what unconfirmed stops made of it and
    /// the VA ranges mapped in it (external mappings and managed memory only).
    trees: Vec<MockTree>,
    /// The live references `pin_external` gave (not logged).
    pins: Vec<u32>,
    next_pin: u32,
}

struct MockTree {
    token: u64,
    hold: TreeHold,
    /// `[start, end)` of each mapping.
    mapped: Vec<(u64, u64)>,
    /// External memory pins deferred until confirmed tree destruction.
    deferred_pins: Vec<u32>,
}

impl MockTree {
    fn subtract_mapped(&mut self, base: u64, length: u64) {
        let unmap_end = base.saturating_add(length);
        let mut next = Vec::with_capacity(self.mapped.len());
        for &(start, end) in &self.mapped {
            if end <= base || start >= unmap_end {
                next.push((start, end));
            } else {
                if start < base {
                    next.push((start, base));
                }
                if end > unmap_end {
                    next.push((unmap_end, end));
                }
            }
        }
        self.mapped = next;
    }
}

impl Mock {
    fn tree(&mut self, token: u64) -> Option<&mut MockTree> {
        self.trees.iter_mut().find(|tree| tree.token == token)
    }
    /// The VA ranges mapped in the page tree of GPU VA space `token`.
    fn mapped(&self, token: u64) -> Vec<(u64, u64)> {
        let tree = self.trees.iter().find(|tree| tree.token == token).unwrap();
        tree.mapped.clone()
    }
    fn step(&mut self, name: &'static str, text: String) -> NvStatus {
        let outcome = match self.fail {
            Some((failing, result)) if failing == name || failing == text => result,
            _ => status::OK,
        };
        self.log.push(text);
        outcome
    }
    fn taken(&mut self) -> Vec<String> {
        core::mem::take(&mut self.log)
    }
    fn complete_deferred_destroy(&mut self, token: u64) {
        if let Some(pos) = self.trees.iter().position(|tree| tree.token == token) {
            let tree = self.trees.remove(pos);
            for pin in tree.deferred_pins {
                self.unpin_external(pin).unwrap();
            }
        }
    }
}

impl Backend for Mock {
    fn retain_gpu(
        &mut self,
        uuid: &[u8; 16],
        rm: &RmUserObject,
    ) -> Result<Result<GpuProperties, NvStatus>, Unavailable> {
        let result = self.step(
            "retain_gpu",
            format!("retain_gpu {:x} {:x}", uuid[0], rm.client),
        );
        if result != status::OK {
            return Ok(Err(result));
        }
        let id = match self.known.iter().position(|known| known == uuid) {
            Some(id) => id,
            None => {
                self.known.push(*uuid);
                self.known.len() - 1
            }
        };
        Ok(Ok(GpuProperties::for_arch_impl(
            id as u8,
            *uuid,
            self.arch,
            self.implementation,
        )))
    }
    fn release_gpu(&mut self, gpu: u8) -> Result<(), Unavailable> {
        self.log.push(format!("release_gpu {gpu}"));
        Ok(())
    }
    fn create_gpu_va_space(
        &mut self,
        gpu: u8,
        rm: &RmUserObject,
    ) -> Result<Result<CreatedGpuVaSpace, NvStatus>, Unavailable> {
        self.next_token += 1;
        let token = 0x100 + self.next_token;
        let result = self.step(
            "create_gpu_va_space",
            format!(
                "create_gpu_va_space {gpu} {:x} {:x} -> {token:x}",
                rm.client, rm.object
            ),
        );
        Ok(if result == status::OK {
            if self.trees.iter().any(|tree| tree.token == token) {
                Ok(CreatedGpuVaSpace::Borrowed)
            } else {
                self.trees.push(MockTree {
                    token,
                    hold: TreeHold::Normal,
                    mapped: Vec::new(),
                    deferred_pins: Vec::new(),
                });
                Ok(CreatedGpuVaSpace::New(token))
            }
        } else {
            Err(result)
        })
    }
    fn set_page_directory(&mut self, token: u64) -> Result<NvStatus, Unavailable> {
        Ok(self.step(
            "set_page_directory",
            format!("set_page_directory {token:x}"),
        ))
    }
    fn destroy_gpu_va_space(&mut self, token: u64) -> Result<(), Unavailable> {
        self.log.push(format!("destroy_gpu_va_space {token:x}"));
        if !self.defer_destroy {
            self.complete_deferred_destroy(token);
        }
        Ok(())
    }
    fn hold_gpu_va_space(&mut self, token: u64) -> Result<(), Unavailable> {
        self.log.push(format!("hold_gpu_va_space {token:x}"));
        if let Some(tree) = self.tree(token) {
            if tree.hold == TreeHold::Normal {
                tree.hold = TreeHold::Unstopped;
            }
        }
        Ok(())
    }
    fn keep_gpu_va_space(&mut self, token: u64) -> Result<(), Unavailable> {
        self.log.push(format!("keep_gpu_va_space {token:x}"));
        if let Some(tree) = self.tree(token) {
            tree.hold = TreeHold::Kept;
        }
        Ok(())
    }
    fn external_map_table_full(&mut self, gpu: u8) {
        self.log.push(format!("external map table full gpu={gpu}"));
    }
    fn external_alloc_bounds(
        &mut self,
        _token: u64,
        _memory: &RmUserObject,
        _length: u64,
        _offset: u64,
    ) -> Result<NvStatus, Unavailable> {
        if let Some(("external_alloc_bounds", result)) = self.fail {
            return Ok(result);
        }
        Ok(status::OK)
    }
    fn external_alloc_access(
        &mut self,
        token: u64,
        _memory: &RmUserObject,
        _length: u64,
        _offset: u64,
        attributes: &MappingAttributes,
    ) -> Result<NvStatus, Unavailable> {
        self.external_access_calls.push(format!(
            "external_alloc_access {token:x} {}",
            attributes.mapping_type
        ));
        if self.read_only_backing && (attributes.mapping_type == 1 || attributes.mapping_type == 2)
        {
            return Ok(status::INVALID_ACCESS_TYPE);
        }
        Ok(status::OK)
    }
    fn map_external(
        &mut self,
        token: u64,
        memory: &RmUserObject,
        base: u64,
        length: u64,
        offset: u64,
        attributes: &MappingAttributes,
    ) -> Result<NvStatus, Unavailable> {
        let mut result = self.step(
            "map_external",
            format!(
                "map_external {token:x} {:x} {base:x} {length:x} {offset:x} {}",
                memory.object, attributes.mapping_type
            ),
        );
        if result == status::OK
            && let Some((fail_token, fail_status)) = self.fail_map_token
            && fail_token == token
        {
            result = fail_status;
        }
        if result == status::OK {
            if let Some(tree) = self.tree(token) {
                tree.mapped.push((base, base + length));
            }
        }
        Ok(result)
    }
    fn prepare_unmap_external_split(
        &mut self,
        token: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        let key = format!("prepare_unmap_external_split {token:x} {base:x} {length:x}");
        match self.fail {
            Some((failing, result))
                if failing == "prepare_unmap_external_split" || failing == key =>
            {
                self.log.push(key);
                Ok(result)
            }
            _ => Ok(status::OK),
        }
    }
    fn prepare_external_replace_tables(
        &mut self,
        token: u64,
        base: u64,
        length: u64,
        _memory: &RmUserObject,
        _offset: u64,
    ) -> Result<NvStatus, Unavailable> {
        let key = format!("prepare_external_replace_tables {token:x} {base:x} {length:x}");
        self.prepare_replace_calls.push(key.clone());
        match self.fail {
            Some((failing, result))
                if failing == "prepare_external_replace_tables" || failing == key =>
            {
                self.log.push(key);
                Ok(result)
            }
            _ => Ok(status::OK),
        }
    }
    fn release_external_replace_reservations(&mut self, token: u64) -> Result<(), Unavailable> {
        let key = format!("release_external_replace_reservations {token:x}");
        self.release_replace_calls.push(key);
        Ok(())
    }
    fn defer_external_pin_on_va_space_destroy(
        &mut self,
        token: u64,
        pin: u32,
    ) -> Result<(), Unavailable> {
        if let Some(tree) = self.tree(token) {
            tree.deferred_pins.push(pin);
        }
        Ok(())
    }
    fn unmap_external(
        &mut self,
        token: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        if self.unavailable == Some("unmap_external") {
            return Err(Unavailable("unmap_external"));
        }
        let result = self.step(
            "unmap_external",
            format!("unmap_external {token:x} {base:x} {length:x}"),
        );
        // NO_MEMORY: a boundary split had no memory and nothing was unmapped; any other status:
        // the PTEs went, only the TLB invalidate was not confirmed
        if result != status::NO_MEMORY
            && let Some(tree) = self.tree(token)
        {
            tree.subtract_mapped(base, length);
        }
        Ok(result)
    }
    fn pin_external(
        &mut self,
        client: u32,
        object: u32,
    ) -> Result<Result<u32, NvStatus>, Unavailable> {
        if let Some(("pin_external", result)) = self.fail {
            return Ok(Err(result));
        }
        assert!(
            client != 0 || self.pins.contains(&object),
            "pin of a dropped pin"
        );
        self.next_pin += 1;
        self.pins.push(self.next_pin);
        Ok(Ok(self.next_pin))
    }
    fn unpin_external(&mut self, pin: u32) -> Result<(), Unavailable> {
        let at = self
            .pins
            .iter()
            .position(|&p| p == pin)
            .expect("unpin of no pin");
        self.pins.remove(at);
        Ok(())
    }
    fn unmap_external_checked(
        &mut self,
        token: u64,
        base: u64,
        length: u64,
    ) -> Result<UnmapOutcome, Unavailable> {
        if let Some(st) = self.pre_unmap_fail {
            self.log
                .push(format!("unmap_external {token:x} {base:x} {length:x}"));
            return Ok(UnmapOutcome::PreUnmapFailed(st));
        }
        let st = self.unmap_external(token, base, length)?;
        Ok(if st == status::OK {
            UnmapOutcome::Ok
        } else if st == status::NO_MEMORY {
            UnmapOutcome::PreUnmapFailed(st)
        } else {
            UnmapOutcome::PostUnmapUnconfirmed(st)
        })
    }
    fn retain_channel(
        &mut self,
        token: u64,
        channel: &RmUserObject,
    ) -> Result<Result<ChannelInfo, NvStatus>, Unavailable> {
        let result = self.step(
            "retain_channel",
            format!("retain_channel {token:x} {:x}", channel.object),
        );
        if result != status::OK {
            return Ok(Err(result));
        }
        let mut info = ChannelInfo {
            token: 0x9000 + u64::from(channel.object),
            runlist_id: 0,
            tsg: None,
            resources: [ChannelResource::default(); MAX_CHANNEL_RESOURCES],
            resource_count: 0,
        };
        if let Some((_, tsg, resources)) =
            self.channels.iter().find(|entry| entry.0 == channel.object)
        {
            info.tsg = *tsg;
            info.resource_count = resources.len();
            info.resources[..resources.len()].copy_from_slice(resources);
        }
        Ok(Ok(info))
    }
    fn map_channel_resource(
        &mut self,
        token: u64,
        resource: &ChannelResource,
        va: u64,
    ) -> Result<NvStatus, Unavailable> {
        Ok(self.step(
            "map_channel_resource",
            format!("map_channel_resource {token:x} {} {va:x}", resource.id),
        ))
    }
    fn unmap_channel_resource(
        &mut self,
        token: u64,
        va: u64,
        size: u64,
    ) -> Result<(), Unavailable> {
        self.log
            .push(format!("unmap_channel_resource {token:x} {va:x} {size:x}"));
        Ok(())
    }
    fn bind_channel(
        &mut self,
        channel: u64,
        bindings: &[(u32, u64)],
    ) -> Result<NvStatus, Unavailable> {
        let pairs: Vec<String> = bindings
            .iter()
            .map(|(id, va)| format!("{id}@{va:x}"))
            .collect();
        Ok(self.step(
            "bind_channel",
            format!("bind_channel {channel:x} {}", pairs.join(",")),
        ))
    }
    fn stop_channel(&mut self, channel: u64, immediate: bool) -> Result<ChannelStop, Unavailable> {
        // stock passes va_space->user_channel_stops_are_immediate, which is 0 outside a test
        // ioctl (uvm_user_channel.c:787-788): a stop with 1 shows up in the logs below
        let suffix = if immediate { " immediate" } else { "" };
        self.log.push(format!("stop_channel {channel:x}{suffix}"));
        let Some(replies) = self.stop_replies else {
            return Ok(ChannelStop::Stopped);
        };
        let log = &mut self.log;
        let mut control = |object: u32, cmd: u32, _: &mut [u8]| {
            log.push(format!("control {object:x} {cmd:x}"));
            if cmd == channel_stop::STOP_CHANNEL {
                replies[0]
            } else {
                replies[1]
            }
        };
        let stop = channel_stop::gsp_stop_channel(
            &mut control,
            0xc1d0_0001,
            0x2080,
            channel as u32,
            true,
            immediate,
        );
        Ok(stop.outcome())
    }
    fn release_channel(&mut self, channel: u64) -> Result<(), Unavailable> {
        self.log.push(format!("release_channel {channel:x}"));
        Ok(())
    }
    fn semaphore_pool_alloc(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        Ok(self.step("pool_alloc", format!("pool_alloc {base:x} {length:x}")))
    }
    fn semaphore_pool_map_kernel(&mut self, base: u64, gpu: u8) -> Result<NvStatus, Unavailable> {
        Ok(self.step("pool_map_kernel", format!("pool_map_kernel {base:x} {gpu}")))
    }
    fn semaphore_pool_map_user(
        &mut self,
        base: u64,
        token: u64,
        protection: Protection,
        cacheable: bool,
    ) -> Result<NvStatus, Unavailable> {
        Ok(self.step(
            "pool_map_user",
            format!("pool_map_user {base:x} {token:x} {protection:?} {cacheable}"),
        ))
    }
    fn semaphore_pool_unmap_user(&mut self, base: u64, token: u64) -> Result<(), Unavailable> {
        self.log.push(format!("pool_unmap_user {base:x} {token:x}"));
        Ok(())
    }
    fn semaphore_pool_map_cpu(&mut self, base: u64) -> Result<NvStatus, Unavailable> {
        Ok(self.step("pool_map_cpu", format!("pool_map_cpu {base:x}")))
    }
    /// As `KernelUvmBackend::semaphore_pool_free`: the pages stay, owned by no file, while a
    /// page tree of the file may map them for a channel that was not confirmed stopped.
    fn semaphore_pool_free(&mut self, base: u64) -> Result<NvStatus, Unavailable> {
        if self.trees.iter().any(|tree| tree.hold.keeps_memory()) {
            self.log.push(format!("pool_disown {base:x}"));
            Ok(status::OK)
        } else {
            let result = self.step("pool_free", format!("pool_free {base:x}"));
            Ok(self.pool_free_failure.unwrap_or(result))
        }
    }
    /// The eager path of `KernelUvmBackend::managed_map_cpu_gpu` (no replayable fault
    /// buffer): new pages go into every page tree of the file that takes new mappings, and on
    /// failure (`fail`) come out of the same trees again, by VA.
    fn managed_map_cpu_gpu(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        let end = base + length;
        for tree in self.trees.iter_mut() {
            if tree.hold.takes_new_mappings() {
                tree.mapped.push((base, end));
            }
        }
        let Some(("managed_map_cpu_gpu", result)) = self.fail else {
            return Ok(status::OK);
        };
        for tree in self.trees.iter_mut() {
            if tree.hold.takes_new_mappings() {
                tree.mapped
                    .retain(|&(start, stop)| stop <= base || start >= end);
            }
        }
        Ok(result)
    }
    fn map_sked_reflected(
        &mut self,
        token: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        Ok(self.step(
            "map_sked",
            format!("map_sked {token:x} {base:x} {length:x}"),
        ))
    }
    fn managed_prefetch_gpu(
        &mut self,
        token: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        Ok(self.step(
            "managed_prefetch_gpu",
            format!("managed_prefetch_gpu {token:x} {base:x} {length:x}"),
        ))
    }
    fn managed_unmap_gpu(
        &mut self,
        token: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        let key = format!("managed_unmap_gpu {token:x} {base:x} {length:x}");
        let st = self.step("managed_unmap_gpu", key.clone());
        if st != status::OK {
            return Ok(st);
        }
        if let Some(tree) = self.tree(token) {
            tree.subtract_mapped(base, length);
        }
        if let Some((failing, result)) = self.managed_unmap_post_clear_fail
            && (failing == "managed_unmap_gpu" || failing == key)
        {
            return Ok(result);
        }
        Ok(status::OK)
    }
    fn semaphore_pool_release(&mut self, addr: u64, payload: u32) -> Result<NvStatus, Unavailable> {
        Ok(self.step(
            "semaphore_pool_release",
            format!("semaphore_pool_release {addr:x} {payload:#x}"),
        ))
    }
    fn unmap_sked_reflected(
        &mut self,
        token: u64,
        base: u64,
        length: u64,
    ) -> Result<(), Unavailable> {
        self.log
            .push(format!("unmap_sked {token:x} {base:x} {length:x}"));
        Ok(())
    }
    fn external_map_rollback_pending(&self, _token: u64) -> bool {
        self.rollback_pending
    }
    fn flush_pending_external_rollback(&mut self, token: u64) -> Result<NvStatus, Unavailable> {
        self.rollback_flush_calls
            .push(format!("flush_pending_external_rollback {token:x}"));
        Ok(status::OK)
    }
    fn quarantine_uninvalidated_va_space(
        &mut self,
        token: u64,
        unbind_pdb: bool,
    ) -> Result<QuarantineOutcome, Unavailable> {
        self.log
            .push(format!("quarantine_va_space {token:x} {unbind_pdb}"));
        if unbind_pdb && self.unconfirmed_quarantine_unset {
            Ok(QuarantineOutcome::UnconfirmedUnset)
        } else {
            Ok(QuarantineOutcome::Confirmed)
        }
    }
}

/// Issue one request; returns `rmStatus` and the block as copied back.
fn call<const R: usize, const C: usize>(
    file: &mut File<R, C>,
    mock: &mut Mock,
    command: u32,
    fill: &[(usize, &[u8])],
) -> (u32, Vec<u8>) {
    call_in(&ENV, file, mock, command, fill)
}

fn call_in<const R: usize, const C: usize>(
    environment: &Environment,
    file: &mut File<R, C>,
    mock: &mut Mock,
    command: u32,
    fill: &[(usize, &[u8])],
) -> (u32, Vec<u8>) {
    let route = ioctl::route_of(command).unwrap();
    let mut block = vec![0u8; route.size];
    // A stale status must be overwritten.
    put32(&mut block, route.status, 0xdead_beef);
    for (offset, bytes) in fill {
        block[*offset..*offset + bytes.len()].copy_from_slice(bytes);
    }
    let returned = file
        .ioctl(environment, mock, command, &mut block, MmTarget::NotUvm)
        .unwrap();
    assert_eq!(returned, 0);
    (ioctl::get32(&block, route.status), block)
}

fn range<const R: usize, const C: usize>(
    file: &mut File<R, C>,
    mock: &mut Mock,
    command: u32,
    base: u64,
    length: u64,
) -> u32 {
    call(
        file,
        mock,
        command,
        &[(0, &base.to_le_bytes()), (8, &length.to_le_bytes())],
    )
    .0
}

fn attributes(uuid: &[u8; 16], types: [u32; 5]) -> Vec<u8> {
    let mut entry = uuid.to_vec();
    for value in types {
        entry.extend_from_slice(&value.to_le_bytes());
    }
    entry
}

/// UVM_MAP_EXTERNAL_ALLOCATION with the given attribute entries. Offset 0.
fn map<const R: usize, const C: usize>(
    file: &mut File<R, C>,
    mock: &mut Mock,
    base: u64,
    length: u64,
    entries: &[Vec<u8>],
    count: u64,
) -> u32 {
    map_offset(file, mock, base, length, 0, entries, count)
}

/// Same as [`map`], with the allocation offset at `+0x10`.
fn map_offset<const R: usize, const C: usize>(
    file: &mut File<R, C>,
    mock: &mut Mock,
    base: u64,
    length: u64,
    offset: u64,
    entries: &[Vec<u8>],
    count: u64,
) -> u32 {
    let route = ioctl::route_of(ioctl::UVM_MAP_EXTERNAL_ALLOCATION).unwrap();
    let mut block = vec![0u8; route.size];
    put64(&mut block, 0, base);
    put64(&mut block, 8, length);
    put64(&mut block, 0x10, offset);
    for (index, entry) in entries.iter().enumerate() {
        block[0x18 + 0x24 * index..0x18 + 0x24 * (index + 1)].copy_from_slice(entry);
    }
    put64(&mut block, 0x2418, count);
    put32(&mut block, 0x2420, 8);
    put32(&mut block, 0x2424, 0xc1d0_0001);
    put32(&mut block, 0x2428, 0x5c00_0052);
    assert_eq!(
        file.ioctl(&ENV, mock, route.command, &mut block, MmTarget::NotUvm),
        Ok(0)
    );
    ioctl::get32(&block, route.status)
}

fn pool(
    file: &mut TestFile,
    mock: &mut Mock,
    base: u64,
    length: u64,
    entries: &[Vec<u8>],
    count: u64,
) -> u32 {
    let route = ioctl::route_of(ioctl::UVM_ALLOC_SEMAPHORE_POOL).unwrap();
    let mut block = vec![0u8; route.size];
    put64(&mut block, 0, base);
    put64(&mut block, 8, length);
    for (index, entry) in entries.iter().enumerate() {
        block[0x10 + 0x24 * index..0x10 + 0x24 * (index + 1)].copy_from_slice(entry);
    }
    put64(&mut block, 0x2410, count);
    assert_eq!(
        file.ioctl(&ENV, mock, route.command, &mut block, MmTarget::NotUvm),
        Ok(0)
    );
    ioctl::get32(&block, route.status)
}

fn register_gpu<const R: usize, const C: usize>(
    file: &mut File<R, C>,
    mock: &mut Mock,
    uuid: &[u8; 16],
) -> (u32, Vec<u8>) {
    let fd = (-1i32).to_le_bytes();
    call(
        file,
        mock,
        ioctl::UVM_REGISTER_GPU,
        &[(0, uuid), (0x18, &fd)],
    )
}

fn register_va_space<const R: usize, const C: usize>(
    file: &mut File<R, C>,
    mock: &mut Mock,
    uuid: &[u8; 16],
) -> u32 {
    let handles = [
        8u32.to_le_bytes(),
        0xc1d0_0001u32.to_le_bytes(),
        0x5c00_0038u32.to_le_bytes(),
    ];
    call(
        file,
        mock,
        ioctl::UVM_REGISTER_GPU_VASPACE,
        &[
            (0, uuid),
            (0x10, &handles[0]),
            (0x14, &handles[1]),
            (0x18, &handles[2]),
        ],
    )
    .0
}

fn register_channel(
    file: &mut TestFile,
    mock: &mut Mock,
    uuid: &[u8; 16],
    channel: u32,
    base: u64,
    length: u64,
) -> u32 {
    call(
        file,
        mock,
        ioctl::UVM_REGISTER_CHANNEL,
        &[
            (0, uuid),
            (0x14, &0xc1d0_0001u32.to_le_bytes()),
            (0x18, &channel.to_le_bytes()),
            (0x20, &base.to_le_bytes()),
            (0x28, &length.to_le_bytes()),
        ],
    )
    .0
}

fn unregister_channel(file: &mut TestFile, mock: &mut Mock, channel: u32) -> u32 {
    call(
        file,
        mock,
        ioctl::UVM_UNREGISTER_CHANNEL,
        &[
            (0x10, &0xc1d0_0001u32.to_le_bytes()),
            (0x14, &channel.to_le_bytes()),
        ],
    )
    .0
}

/// An initialized file with GPU A registered together with its GPU VA space.
fn ready() -> (TestFile, Mock) {
    ready_in()
}

/// [`ready`] at any capacity.
fn ready_in<const R: usize, const C: usize>() -> (File<R, C>, Mock) {
    let (mut file, mut mock) = (File::open(), Mock::default());
    assert_eq!(call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0, 0);
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_A).0, 0);
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), 0);
    mock.taken();
    (file, mock)
}

const ADDRESS: u32 = status::INVALID_ADDRESS.0;
const ARGUMENT: u32 = status::INVALID_ARGUMENT.0;
const DEVICE: u32 = status::INVALID_DEVICE.0;
const IN_USE: u32 = status::UVM_ADDRESS_IN_USE.0;

#[test]
fn file_states_follow_uvm_ioctl_and_uvm_api_initialize() {
    let (mut file, mut mock) = (TestFile::open(), Mock::default());
    // __UVM_ROUTE_CMD_STACK (uvm_api.h): every handler with the init check answers
    // NV_ERR_ILLEGAL_ACTION on a file without a VA space, and the block is copied back.
    for route in ioctl::ROUTES.iter().filter(|route| route.needs_va_space) {
        let (result, block) = call(&mut file, &mut mock, route.command, &[]);
        assert_eq!(result, status::ILLEGAL_ACTION.0, "{}", route.name);
        assert!(block
            .iter()
            .enumerate()
            .all(|(at, byte)| { *byte == 0 || (route.status..route.status + 4).contains(&at) }));
    }
    // uvm_ioctl: UVM_DEINITIALIZE returns 0; an unrouted number reaches uvm_test_ioctl,
    // which returns -ENOSYS when the built-in tests are disabled (uvm_test.c).
    let mut none = [0u8; 0];
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_DEINITIALIZE,
            &mut none,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    for command in [0u32, 0x20, 0x51, 0x52, 0x53, 0x7fe, 0x3000_0003] {
        assert_eq!(
            file.ioctl(&ENV, &mut mock, command, &mut none, MmTarget::NotUvm),
            Ok(-38)
        );
    }
    // uvm_va_space_create: flags outside UVM_INIT_FLAGS_MASK; the file stays untyped.
    let bad = call(
        &mut file,
        &mut mock,
        ioctl::UVM_INITIALIZE,
        &[(0, &4u64.to_le_bytes())],
    );
    assert_eq!(bad.0, ARGUMENT);
    assert!(file.va_space().is_none());
    assert_eq!(
        call(
            &mut file,
            &mut mock,
            ioctl::UVM_INITIALIZE,
            &[(0, &1u64.to_le_bytes())]
        )
        .0,
        0
    );
    // uvm_api_initialize on a VA space file: success iff the flags match.
    assert_eq!(
        call(
            &mut file,
            &mut mock,
            ioctl::UVM_INITIALIZE,
            &[(0, &1u64.to_le_bytes())]
        )
        .0,
        0
    );
    assert_eq!(
        call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0,
        ARGUMENT
    );
    // The global fatal error replaces every handler (uvm_global_get_status).
    let broken = Environment {
        global_status: NvStatus(0x71),
        ..ENV
    };
    assert_eq!(
        call_in(
            &broken,
            &mut file,
            &mut mock,
            ioctl::UVM_PAGEABLE_MEM_ACCESS,
            &[]
        )
        .0,
        0x71
    );
    assert_eq!(
        call_in(&broken, &mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0,
        0x71
    );
    // Tools ioctls (0x3e, 0x3f, 0x40, 0x4d) are all routed and follow uvm_tools.c (45/45 routes).
    let mut tools_read = [0u8; 0x28];
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_TOOLS_READ_PROCESS_MEMORY,
            &mut tools_read,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(ioctl::get32(&tools_read, 0x20), status::OK.0);
    ioctl::put64(&mut tools_read, 8, 64);
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_TOOLS_WRITE_PROCESS_MEMORY,
            &mut tools_read,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(ioctl::get32(&tools_read, 0x20), status::INVALID_ARGUMENT.0);
    let mut uuid_tbl = [0u8; 0x10];
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE,
            &mut uuid_tbl,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(ioctl::get32(&uuid_tbl, 0x8), status::INVALID_ADDRESS.0);
    ioctl::put64(&mut uuid_tbl, 0, 0x7fff_0000);
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2,
            &mut uuid_tbl,
            MmTarget::NotUvm
        ),
        Ok(0)
    );
    assert_eq!(ioctl::get32(&uuid_tbl, 0x8), status::OK.0);
    // The adapter must pass the routed size.
    let mut block = [0u8; 0x14];
    assert!(file
        .ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_FREE,
            &mut block,
            MmTarget::NotUvm
        )
        .is_err());
    assert!(mock.log.is_empty());
}

#[test]
fn mm_initialize_follows_uvm_api_mm_initialize() {
    let mut mock = Mock::default();
    let mm = |caller: &mut TestFile, environment: &Environment, target: MmTarget<'_, 64, 40>| {
        let mut block = [9u8, 0, 0, 0, 0xee, 0xee, 0xee, 0xee];
        let mut mock = Mock::default();
        assert_eq!(
            caller.ioctl(
                environment,
                &mut mock,
                ioctl::UVM_MM_INITIALIZE,
                &mut block,
                target
            ),
            Ok(0)
        );
        ioctl::get32(&block, 4)
    };
    let mut target = TestFile::open();
    let mut caller = TestFile::open();
    // Not a UVM file, or a UVM file that is not a VA space: NV_ERR_INVALID_ARGUMENT.
    assert_eq!(mm(&mut caller, &ENV, MmTarget::NotUvm), ARGUMENT);
    assert_eq!(
        mm(&mut caller, &ENV, MmTarget::Other(&mut target)),
        ARGUMENT
    );
    assert_eq!(mm(&mut caller, &ENV, MmTarget::Caller), ARGUMENT);
    assert_eq!(
        call(&mut target, &mut mock, ioctl::UVM_INITIALIZE, &[]).0,
        0
    );
    // Without an mm association the mm file is not needed: NV_WARN_NOTHING_TO_DO, the
    // reply the original gave libcuda.
    assert_eq!(
        mm(&mut caller, &ENV, MmTarget::Other(&mut target)),
        0x1_0006
    );
    assert!(matches!(caller, File::Uninitialized { .. }));
    // With MMU notifiers: the caller becomes the mm file; a second one is refused
    // (UVM_VA_SPACE_MM_STATE_ALIVE), and a typed caller fails uvm_fd_type_init.
    assert_eq!(mm(&mut caller, &MM_ENV, MmTarget::Other(&mut target)), 0);
    assert!(matches!(caller, File::Mm));
    let mut second = TestFile::open();
    assert_eq!(
        mm(&mut second, &MM_ENV, MmTarget::Other(&mut target)),
        status::INVALID_STATE.0
    );
    assert!(matches!(second, File::Uninitialized { .. }));
    assert_eq!(mm(&mut caller, &MM_ENV, MmTarget::Other(&mut target)), 0x17);
    assert_eq!(mm(&mut target, &MM_ENV, MmTarget::Caller), 0x17);
    assert_eq!(mm(&mut target, &ENV, MmTarget::Caller), 0x1_0006);
    // Multi-process sharing mode has no mm association either.
    let mut shared = TestFile::open();
    assert_eq!(
        call(
            &mut shared,
            &mut mock,
            ioctl::UVM_INITIALIZE,
            &[(0, &2u64.to_le_bytes())]
        )
        .0,
        0
    );
    assert_eq!(
        mm(&mut second, &MM_ENV, MmTarget::Other(&mut shared)),
        0x1_0006
    );
    // An mm file is not a VA space file.
    assert_eq!(
        call(&mut caller, &mut mock, ioctl::UVM_INITIALIZE, &[]).0,
        ARGUMENT
    );
    assert_eq!(
        call(&mut caller, &mut mock, ioctl::UVM_FREE, &[]).0,
        status::ILLEGAL_ACTION.0
    );
    // uvm_api_pageable_mem_access.
    let (result, block) = call_in(
        &MM_ENV,
        &mut target,
        &mut mock,
        ioctl::UVM_PAGEABLE_MEM_ACCESS,
        &[(0, &[0xff; 4])],
    );
    assert_eq!((result, &block[..4]), (0, &[1u8, 0xff, 0xff, 0xff][..]));
    let (result, block) = call(
        &mut target,
        &mut mock,
        ioctl::UVM_PAGEABLE_MEM_ACCESS,
        &[(0, &[0xff; 4])],
    );
    assert_eq!((result, block[0]), (0, 0));
}

#[test]
fn range_groups_follow_uvm_range_group_c() {
    let (mut file, mut mock) = ready();
    let create = |file: &mut TestFile, mock: &mut Mock| {
        let (result, block) = call(
            file,
            mock,
            ioctl::UVM_CREATE_RANGE_GROUP,
            &[(0, &[0x77; 8])],
        );
        (result, ioctl::get64(&block, 0))
    };
    // atomic64_inc_return on a counter that starts at 0.
    assert_eq!(create(&mut file, &mut mock), (0, 1));
    assert_eq!(create(&mut file, &mut mock), (0, 2));
    let destroy = |file: &mut TestFile, mock: &mut Mock, id: u64| {
        call(
            file,
            mock,
            ioctl::UVM_DESTROY_RANGE_GROUP,
            &[(0, &id.to_le_bytes())],
        )
        .0
    };
    assert_eq!(destroy(&mut file, &mut mock, 1), 0);
    // radix_tree_delete finds nothing: NV_ERR_OBJECT_NOT_FOUND.
    assert_eq!(destroy(&mut file, &mut mock, 1), status::OBJECT_NOT_FOUND.0);
    assert_eq!(destroy(&mut file, &mut mock, 0), status::OBJECT_NOT_FOUND.0);
    assert_eq!(destroy(&mut file, &mut mock, 7), status::OBJECT_NOT_FOUND.0);
    // Ids are not reused.
    assert_eq!(create(&mut file, &mut mock), (0, 3));
    assert!(mock.log.is_empty());
}

#[test]
fn external_ranges_follow_uvm_create_external_range_and_uvm_free() {
    let (mut file, mut mock) = ready();
    let create = ioctl::UVM_CREATE_EXTERNAL_RANGE;
    // uvm_api_range_invalid_4k: alignment, zero base, zero length, wrap-around.
    for (base, length) in [
        (0, 0x1000),
        (0x1000, 0),
        (0x1001, 0x1000),
        (0x1000, 0x1001),
        (0xffff_ffff_ffff_f000, 0x1000),
        (0xffff_ffff_ffff_f000, 0x2000),
    ] {
        assert_eq!(
            range(&mut file, &mut mock, create, base, length),
            ADDRESS,
            "{base:x}"
        );
        assert_eq!(
            range(&mut file, &mut mock, ioctl::UVM_FREE, base, length),
            ADDRESS
        );
    }
    assert_eq!(range(&mut file, &mut mock, create, 0x20_0000, 0x40_0000), 0);
    // uvm_range_tree_add: any overlap is NV_ERR_UVM_ADDRESS_IN_USE; neighbours are fine.
    for (base, length) in [
        (0x20_0000, 0x40_0000),
        (0x10_0000, 0x10_1000),
        (0x5f_f000, 0x1000),
        (0x30_0000, 0x1000),
        (0x1000, 0x1_0000_0000),
    ] {
        assert_eq!(
            range(&mut file, &mut mock, create, base, length),
            IN_USE,
            "{base:x}"
        );
    }
    assert_eq!(range(&mut file, &mut mock, create, 0x60_0000, 0x1000), 0);
    assert_eq!(range(&mut file, &mut mock, create, 0x1f_f000, 0x1000), 0);
    // uvm_api_validate_va_range: exact extent only, no alignment rule of its own.
    let validate = ioctl::UVM_VALIDATE_VA_RANGE;
    assert_eq!(
        range(&mut file, &mut mock, validate, 0x20_0000, 0x40_0000),
        0
    );
    for (base, length) in [
        (0x20_0000, 0x3f_f000),
        (0x20_1000, 0x3f_f000),
        (0x20_0000, 0x40_1000),
        (0x80_0000, 0x1000),
        (0, 0),
    ] {
        assert_eq!(range(&mut file, &mut mock, validate, base, length), ADDRESS);
    }
    // uvm_free: the range must match exactly (no partial free of a non-managed range).
    for (base, length) in [
        (0x20_0000, 0x20_0000),
        (0x30_0000, 0x30_0000),
        (0x20_0000, 0x40_1000),
        (0x80_0000, 0x1000),
    ] {
        assert_eq!(
            range(&mut file, &mut mock, ioctl::UVM_FREE, base, length),
            ADDRESS
        );
    }
    assert!(mock.log.is_empty());
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, 0x20_0000, 0x40_0000),
        0
    );
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, 0x20_0000, 0x40_0000),
        ADDRESS
    );
    assert_eq!(
        range(&mut file, &mut mock, validate, 0x20_0000, 0x40_0000),
        ADDRESS
    );
    // A range without mappings is freed without GPU work.
    assert!(mock.log.is_empty());
    assert_eq!(file.va_space().unwrap().ranges().count(), 2);
}

#[test]
fn external_map_reports_table_exhaustion_only_for_bookkeeping() {
    let (mut file, mut mock) = ready();
    let base = 0x2_0000_0000;
    let attrs = [attributes(&UUID_A, [0; 5])];
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            128 * PAGE_SIZE
        ),
        0
    );
    // First mapping contains three pages so a later interior remap needs a split slot.
    assert_eq!(map(&mut file, &mut mock, base, 3 * PAGE_SIZE, &attrs, 1), 0);
    for i in 3..66 {
        assert_eq!(
            map(
                &mut file,
                &mut mock,
                base + i * PAGE_SIZE,
                PAGE_SIZE,
                &attrs,
                1
            ),
            0
        );
    }
    mock.taken();
    for i in [66, 1] {
        assert_eq!(
            map(
                &mut file,
                &mut mock,
                base + i * PAGE_SIZE,
                PAGE_SIZE,
                &attrs,
                1
            ),
            status::NO_MEMORY.0
        );
        assert_eq!(mock.taken(), ["external map table full gpu=0"]);
    }
    // Replacing a whole mapping frees one slot. A backend OOM must not claim table exhaustion.
    mock.fail = Some(("map_external", status::NO_MEMORY));
    assert_eq!(
        map(&mut file, &mut mock, base, 3 * PAGE_SIZE, &attrs, 1),
        status::NO_MEMORY.0
    );
    assert!(!mock.taken().iter().any(|msg| msg.contains("table full")));
}

#[test]
fn external_host_pages_batch_dma_and_write_every_pte() {
    let mut batches = Vec::new();
    let mut ptes = Vec::new();
    let dma_for = |page: u64| 0x1_0000_0000 + (199 - page) * PAGE_SIZE;
    assert_eq!(
        map_external_host_pages(
            200 * PAGE_SIZE,
            |start, out: &mut [u64]| {
                batches.push((start, out.len()));
                for (i, dma) in out.iter_mut().enumerate() {
                    *dma = dma_for(start + i as u64);
                }
                true
            },
            |offset, dma| {
                ptes.push((offset, dma));
                true
            }
        ),
        Ok(())
    );
    assert_eq!(batches, [(0, 64), (64, 64), (128, 64), (192, 8)]);
    let expected: Vec<_> = (0..200)
        .map(|page| (page * PAGE_SIZE, dma_for(page)))
        .collect();
    assert_eq!(ptes, expected);
}

#[test]
fn external_host_pages_dma_failure_discards_failed_batch() {
    for failed_start in [0, 64] {
        let mut written = 0;
        let result = map_external_host_pages(
            130 * PAGE_SIZE,
            |start, out: &mut [u64]| {
                out.fill(0x1000);
                start != failed_start
            },
            |offset, _| {
                assert_eq!(offset, written);
                written += PAGE_SIZE;
                true
            },
        );
        assert_eq!(
            result,
            Err(ExternalHostMapFailure {
                status: status::INVALID_ARGUMENT,
                stage: c"host-dma",
                mapped_bytes: failed_start * PAGE_SIZE,
            })
        );
        assert_eq!(written, failed_start * PAGE_SIZE);
    }
}

#[test]
fn external_host_pages_pte_failure_counts_only_written_pages() {
    for failed_page in [0, 2, 69] {
        let mut written = 0;
        let result = map_external_host_pages(
            130 * PAGE_SIZE,
            |_, out: &mut [u64]| {
                out.fill(0x1000);
                true
            },
            |offset, _| {
                assert_eq!(offset, written);
                if offset == failed_page * PAGE_SIZE {
                    return false;
                }
                written += PAGE_SIZE;
                true
            },
        );
        assert_eq!(
            result,
            Err(ExternalHostMapFailure {
                status: status::NO_MEMORY,
                stage: c"host-pte",
                mapped_bytes: failed_page * PAGE_SIZE,
            })
        );
        assert_eq!(written, failed_page * PAGE_SIZE);
    }
}

#[test]
fn external_host_pages_reject_unaligned_length_before_callbacks() {
    assert_eq!(
        map_external_host_pages(
            PAGE_SIZE + 1,
            |_, _| panic!("DMA lookup for an unaligned length"),
            |_, _| panic!("PTE write for an unaligned length")
        ),
        Err(ExternalHostMapFailure {
            status: status::INVALID_ARGUMENT,
            stage: c"host-align",
            mapped_bytes: 0,
        })
    );
}

#[test]
fn external_mappings_follow_uvm_map_external_allocation() {
    let (mut file, mut mock) = ready();
    let default = attributes(&UUID_A, [1, 0, 0, 0, 0]);
    let one = core::slice::from_ref(&default);
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x2_0000_0000,
            0x40_0000
        ),
        0
    );
    // Order of the checks: range form, attribute count, covering external range.
    assert_eq!(
        map(&mut file, &mut mock, 0x2_0000_0800, 0x1000, one, 1),
        ADDRESS
    );
    assert_eq!(map(&mut file, &mut mock, 0, 0x1000, one, 0), ADDRESS);
    assert_eq!(
        map(&mut file, &mut mock, 0x2_0000_0000, 0x1000, one, 0),
        ARGUMENT
    );
    assert_eq!(
        map(&mut file, &mut mock, 0x2_0000_0000, 0x1000, one, 0x101),
        ARGUMENT
    );
    assert_eq!(
        map(&mut file, &mut mock, 0x3_0000_0000, 0x1000, one, 0x101),
        ARGUMENT
    );
    assert_eq!(
        map(&mut file, &mut mock, 0x3_0000_0000, 0x1000, one, 1),
        ADDRESS
    );
    assert_eq!(
        map(&mut file, &mut mock, 0x2_0000_0000, 0x40_1000, one, 1),
        ADDRESS
    );
    assert_eq!(
        map(&mut file, &mut mock, 0x2_003f_f000, 0x2000, one, 1),
        ADDRESS
    );
    // uvm_api_mapping_type_invalid, uvm_api_caching_type_invalid, uvm_api_kind_type_invalid.
    for types in [
        [4, 0, 0, 0, 0],
        [0, 3, 0, 0, 0],
        [0, 0, 0, 0, 2],
        [0, 0, 2, 1, 0],
        [0, 0, 1, 3, 0],
        [0, 0, 1, 7, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
    ] {
        let entry = attributes(&UUID_A, types);
        assert_eq!(
            map(&mut file, &mut mock, 0x2_0000_0000, 0x1000, &[entry], 1),
            ARGUMENT,
            "{types:?}"
        );
    }
    // The type checks precede the GPU lookup; an unknown GPU and a GPU without a GPU VA
    // space are NV_ERR_INVALID_DEVICE.
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            0x2_0000_0000,
            0x1000,
            &[attributes(&UUID_B, [4, 0, 0, 0, 0])],
            1
        ),
        ARGUMENT
    );
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            0x2_0000_0000,
            0x1000,
            &[attributes(&UUID_B, [0; 5])],
            1
        ),
        DEVICE
    );
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_B).0, 0);
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            0x2_0000_0000,
            0x1000,
            &[attributes(&UUID_B, [0; 5])],
            1
        ),
        DEVICE
    );
    // uvm_map_external_allocation_on_gpu: no post-L2 compression on Volta.
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            0x2_0000_0000,
            0x1000,
            &[attributes(&UUID_A, [0, 0, 0, 0, 1])],
            1
        ),
        DEVICE
    );
    mock.taken();
    // Valid kinds reach the backend with every parameter.
    for types in [[0, 0, 0, 0, 0], [3, 2, 1, 6, 0], [2, 1, 1, 1, 0]] {
        assert_eq!(
            map(
                &mut file,
                &mut mock,
                0x2_0000_0000,
                0x1000,
                &[attributes(&UUID_A, types)],
                1
            ),
            0
        );
    }
    assert_eq!(
        mock.taken(),
        [
            "map_external 101 5c000052 200000000 1000 0 0",
            "unmap_external 101 200000000 1000",
            "map_external 101 5c000052 200000000 1000 0 3",
            "unmap_external 101 200000000 1000",
            "map_external 101 5c000052 200000000 1000 0 2",
        ]
    );
    // A backend status (DupMemory, placement, size, PTE errors) is returned as is and
    // leaves no mapping behind.
    mock.fail = Some(("map_external", NvStatus(0x37)));
    assert_eq!(
        map(&mut file, &mut mock, 0x2_0010_0000, 0x1000, one, 1),
        0x37
    );
    mock.fail = None;
    assert_eq!(
        mock.taken(),
        ["map_external 101 5c000052 200100000 1000 0 1"]
    );
    // Two entries: when the second fails, the first mapping of this call is torn down.
    let unknown = attributes(&UUID_C, [0; 5]);
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            0x2_0020_0000,
            0x1000,
            &[default.clone(), unknown],
            2
        ),
        DEVICE
    );
    assert_eq!(
        mock.taken(),
        [
            "map_external 101 5c000052 200200000 1000 0 1",
            "unmap_external 101 200200000 1000"
        ]
    );
    // A larger request swallows the mappings inside it; a partial overlap splits the
    // existing mapping (`uvm_ext_gpu_map_split`) instead of returning EOPNOTSUPP.
    assert_eq!(
        map(&mut file, &mut mock, 0x2_0000_0000, 0x40_0000, one, 1),
        0
    );
    assert_eq!(
        mock.taken(),
        [
            "unmap_external 101 200000000 1000",
            "map_external 101 5c000052 200000000 400000 0 1"
        ]
    );
    // 1) Head split: map [2_0000_0000, +1000) trims [2_0000_0000, +40_0000) to [2_0000_1000, +3f_f000).
    assert_eq!(map(&mut file, &mut mock, 0x2_0000_0000, 0x1000, one, 1), 0);
    assert_eq!(
        mock.taken(),
        [
            "unmap_external 101 200000000 1000",
            "map_external 101 5c000052 200000000 1000 0 1"
        ]
    );
    // 2) Middle hole-punch split: map [2_0010_0000, +1_0000) splits [2_0000_1000, +3f_f000)
    //    into [2_0000_1000, +f_f000) and [2_0011_0000, +2f_0000).
    assert_eq!(
        map(&mut file, &mut mock, 0x2_0010_0000, 0x1_0000, one, 1),
        0
    );
    assert_eq!(
        mock.taken(),
        [
            "unmap_external 101 200100000 10000",
            "map_external 101 5c000052 200100000 10000 0 1"
        ]
    );
    // 3) Partial UVM_UNMAP_EXTERNAL trims tail of [2_0011_0000, +2f_0000) -> [2_0011_0000, +1f_0000).
    assert_eq!(
        call(
            &mut file,
            &mut mock,
            ioctl::UVM_UNMAP_EXTERNAL,
            &[
                (0, &0x2_0030_0000u64.to_le_bytes()),
                (8, &0x10_0000u64.to_le_bytes()),
                (0x10, &UUID_A),
            ],
        )
        .0,
        0
    );
    assert_eq!(mock.taken(), ["unmap_external 101 200300000 100000"]);
    // UVM_FREE destroys all remaining split mappings in the range.
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            0x2_0000_0000,
            0x40_0000
        ),
        0
    );
    let mut freed = mock.taken();
    freed.sort();
    assert_eq!(
        freed,
        [
            "unmap_external 101 200000000 1000",
            "unmap_external 101 200001000 ff000",
            "unmap_external 101 200100000 10000",
            "unmap_external 101 200110000 1f0000",
        ]
    );
}

#[test]
fn addressable_range_follows_uvm_gpu_can_address() {
    let (mut file, mut mock) = ready();
    let default = [attributes(&UUID_A, [0; 5])];
    // A 49-bit GPU on a 48-bit CPU address space: canonical 48-bit addresses only, so the
    // range must end below 1 << 47 or start at 0xffff_8000_0000_0000.
    for (base, expected) in [
        (0x7fff_ffff_f000u64, 0),
        (0x8000_0000_0000, status::OUT_OF_RANGE.0),
        (0x1_0000_0000_0000, status::OUT_OF_RANGE.0),
        (0xffff_7fff_ffff_f000, status::OUT_OF_RANGE.0),
        (0xffff_8000_0000_0000, 0),
    ] {
        assert_eq!(
            range(
                &mut file,
                &mut mock,
                ioctl::UVM_CREATE_EXTERNAL_RANGE,
                base,
                0x1000
            ),
            0
        );
        assert_eq!(
            map(&mut file, &mut mock, base, 0x1000, &default, 1),
            expected,
            "{base:x}"
        );
    }
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x7fff_ffff_e000,
            0x1000
        ),
        0
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            0x7fff_ffff_f000,
            0x1000
        ),
        0
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            0x8000_0000_0000,
            0x1000
        ),
        0
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            0x7fff_ffff_e000,
            0x1000
        ),
        0
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x7fff_ffff_e000,
            0x3000
        ),
        0
    );
    assert_eq!(
        map(&mut file, &mut mock, 0x7fff_ffff_e000, 0x3000, &default, 1),
        status::OUT_OF_RANGE.0
    );
    assert_eq!(
        map(&mut file, &mut mock, 0x7fff_ffff_e000, 0x2000, &default, 1),
        0
    );
}

#[test]
fn sked_reflected_ranges_follow_uvm_map_sked_reflected_range() {
    let (mut file, mut mock) = ready();
    let sked = |file: &mut TestFile, mock: &mut Mock, base: u64, length: u64, uuid: &[u8; 16]| {
        call(
            file,
            mock,
            ioctl::UVM_MAP_DYNAMIC_PARALLELISM_REGION,
            &[
                (0, &base.to_le_bytes()),
                (8, &length.to_le_bytes()),
                (0x10, uuid),
            ],
        )
        .0
    };
    assert_eq!(sked(&mut file, &mut mock, 0x1800, 0x1000, &UUID_A), ADDRESS);
    // The GPU lookup precedes the page-size rule.
    assert_eq!(sked(&mut file, &mut mock, 0x4000, 0x3000, &UUID_B), DEVICE);
    assert_eq!(
        sked(&mut file, &mut mock, 0x8000_0000_0000, 0x1000, &UUID_A),
        status::OUT_OF_RANGE.0
    );
    // One supported GPU page (4K, 64K, 2M), aligned to its own size.
    for (base, length) in [
        (0x4000, 0x3000),
        (0x4000, 0x2000),
        (0x1000, 0x1_0000),
        (0x1_0000, 0x10_0000),
        (0x40_0000, 0x40_0000),
    ] {
        assert_eq!(
            sked(&mut file, &mut mock, base, length, &UUID_A),
            ADDRESS,
            "{base:x} {length:x}"
        );
    }
    assert!(mock.log.is_empty());
    assert_eq!(
        sked(&mut file, &mut mock, 0x7f8d_fac0_0000, 0x1000, &UUID_A),
        0
    );
    assert_eq!(sked(&mut file, &mut mock, 0x1_0000, 0x1_0000, &UUID_A), 0);
    assert_eq!(sked(&mut file, &mut mock, 0x20_0000, 0x20_0000, &UUID_A), 0);
    assert_eq!(
        sked(&mut file, &mut mock, 0x1_0000, 0x1_0000, &UUID_A),
        IN_USE
    );
    mock.taken();
    // A failed PTE write removes the range again.
    mock.fail = Some(("map_sked", status::NO_MEMORY));
    assert_eq!(
        sked(&mut file, &mut mock, 0x40_0000, 0x1000, &UUID_A),
        status::NO_MEMORY.0
    );
    mock.fail = None;
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_VALIDATE_VA_RANGE,
            0x40_0000,
            0x1000
        ),
        ADDRESS
    );
    mock.taken();
    // UVM_FREE of the range libcuda creates (one 4K page) clears the PTE.
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            0x7f8d_fac0_0000,
            0x1000
        ),
        0
    );
    assert_eq!(mock.taken(), ["unmap_sked 101 7f8dfac00000 1000"]);
}

#[test]
fn semaphore_pools_follow_uvm_va_range_create_semaphore_pool() {
    let (mut file, mut mock) = ready();
    let entry = |uuid: &[u8; 16], mapping, caching| attributes(uuid, [mapping, caching, 0, 0, 0]);
    // uvm_api_range_invalid (PAGE_SIZE), then the attribute count.
    assert_eq!(pool(&mut file, &mut mock, 0x800, 0x1000, &[], 0), ADDRESS);
    assert_eq!(
        pool(&mut file, &mut mock, 0x800, 0x1000, &[], 0x101),
        ADDRESS
    );
    assert_eq!(
        pool(&mut file, &mut mock, 0x1000, 0x1000, &[], 0x101),
        ARGUMENT
    );
    // The range enters the tree first, so a collision wins over a bad attribute.
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x10_0000,
            0x1000
        ),
        0
    );
    assert_eq!(
        pool(
            &mut file,
            &mut mock,
            0x10_0000,
            0x1000,
            &[entry(&UUID_A, 9, 0)],
            1
        ),
        IN_USE
    );
    // uvm_mem_translate_gpu_attributes: mapping type, caching type, then the GPU.
    assert_eq!(
        pool(
            &mut file,
            &mut mock,
            0x20_0000,
            0x1000,
            &[entry(&UUID_B, 4, 0)],
            1
        ),
        ARGUMENT
    );
    assert_eq!(
        pool(
            &mut file,
            &mut mock,
            0x20_0000,
            0x1000,
            &[entry(&UUID_B, 0, 3)],
            1
        ),
        ARGUMENT
    );
    assert_eq!(
        pool(
            &mut file,
            &mut mock,
            0x20_0000,
            0x1000,
            &[entry(&UUID_B, 0, 0)],
            1
        ),
        DEVICE
    );
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_B).0, 0);
    // At most one GPU may cache the pool, even when it is named twice.
    let cached = [entry(&UUID_A, 0, 2), entry(&UUID_B, 0, 2)];
    assert_eq!(
        pool(&mut file, &mut mock, 0x20_0000, 0x1000, &cached, 2),
        ARGUMENT
    );
    let twice = [entry(&UUID_A, 0, 2), entry(&UUID_A, 0, 2)];
    assert_eq!(
        pool(&mut file, &mut mock, 0x20_0000, 0x1000, &twice, 2),
        ARGUMENT
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_VALIDATE_VA_RANGE,
            0x20_0000,
            0x1000
        ),
        ADDRESS
    );
    mock.taken();
    // What libcuda sends: one entry, ReadWriteAtomic, ForceUncached. The pool is mapped
    // in every registered GPU's kernel space and at its own address where a GPU VA space
    // exists.
    assert_eq!(
        pool(
            &mut file,
            &mut mock,
            0x2_06a0_0000,
            0x20_0000,
            &[entry(&UUID_A, 1, 1)],
            1
        ),
        0
    );
    assert_eq!(
        mock.taken(),
        [
            "pool_alloc 206a00000 200000",
            "pool_map_kernel 206a00000 0",
            "pool_map_user 206a00000 101 ReadWriteAtomic false",
            "pool_map_kernel 206a00000 1",
        ]
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_VALIDATE_VA_RANGE,
            0x2_06a0_0000,
            0x20_0000
        ),
        0
    );
    // mmap of exactly the pool maps it for the CPU; then UVM_FREE is refused until the
    // VMA is gone (uvm_free_semaphore_pool).
    let vma = Vma {
        start: 0x2_06a0_0000,
        end: 0x2_06c0_0000,
        offset: 0x2_06a0_0000,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(file.mmap(&ENV, &mut mock, &vma), Ok(0));
    assert_eq!(mock.taken(), ["pool_map_cpu 206a00000"]);
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            0x2_06a0_0000,
            0x20_0000
        ),
        ARGUMENT
    );
    file.vma_closed(0x2_06a0_0000);
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            0x2_06a0_0000,
            0x20_0000
        ),
        0
    );
    assert_eq!(mock.taken(), ["pool_free 206a00000"]);
    // Protections and the caching owner reach the user mapping; a GPU VA space registered
    // later maps existing pools.
    let mixed = [entry(&UUID_A, 3, 2), entry(&UUID_B, 2, 0)];
    assert_eq!(pool(&mut file, &mut mock, 0x30_0000, 0x1000, &mixed, 2), 0);
    assert_eq!(mock.taken()[2], "pool_map_user 300000 101 ReadOnly true");
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_B), 0);
    assert_eq!(mock.taken()[2], "pool_map_user 300000 102 ReadWrite false");
    // A failing step frees the pool again.
    mock.fail = Some(("pool_map_user", status::NO_MEMORY));
    assert_eq!(
        pool(&mut file, &mut mock, 0x40_0000, 0x1000, &[], 0),
        status::NO_MEMORY.0
    );
    mock.fail = None;
    assert_eq!(mock.taken().last().unwrap(), "pool_free 400000");
    // uvm_mem_map_gpu_user: the pool address must be addressable by the GPU.
    assert_eq!(
        pool(&mut file, &mut mock, 0x8000_0000_0000, 0x1000, &[], 0),
        status::OUT_OF_RANGE.0
    );
}

#[test]
fn gpu_registration_follows_uvm_va_space_register_gpu() {
    let (mut file, mut mock) = (TestFile::open(), Mock::default());
    assert_eq!(call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0, 0);
    // A status of uvm_gpu_retain_by_uuid is returned and the block keeps its inputs.
    mock.fail = Some(("retain_gpu", status::GPU_UUID_NOT_FOUND));
    let (result, block) = register_gpu(&mut file, &mut mock, &UUID_A);
    assert_eq!(
        (result, &block[..0x24]),
        (
            0x12,
            &[[0xa1u8; 16].as_slice(), &[0; 8], &[0xff; 4], &[0; 8]].concat()[..]
        )
    );
    mock.fail = None;
    // Success: the GPU's UUID, numaEnabled 0 and numaNodeId -1 as in the capture.
    let (result, block) = register_gpu(&mut file, &mut mock, &UUID_A);
    assert_eq!(result, 0);
    assert_eq!(
        &block[..0x18],
        &[[0xa1u8; 16].as_slice(), &[0; 4], &[0xff; 4]].concat()[..]
    );
    mock.taken();
    // Registered twice: NV_ERR_INVALID_DEVICE after the GPU was retained, then released.
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_A).0, DEVICE);
    assert_eq!(mock.taken(), ["retain_gpu a1 0", "release_gpu 0"]);
    // uvm_va_space_register_gpu_va_space: the GPU must be registered in this VA space.
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_B), DEVICE);
    assert!(mock.log.is_empty());
    // A failed SetPageDirectory destroys the GPU VA space that was just created.
    mock.fail = Some(("set_page_directory", status::NOT_SUPPORTED));
    assert_eq!(
        register_va_space(&mut file, &mut mock, &UUID_A),
        status::NOT_SUPPORTED.0
    );
    mock.fail = None;
    assert_eq!(
        mock.taken(),
        [
            "create_gpu_va_space 0 c1d00001 5c000038 -> 101",
            "set_page_directory 101",
            "destroy_gpu_va_space 101"
        ]
    );
    mock.fail = Some(("create_gpu_va_space", status::INVALID_FLAGS));
    assert_eq!(
        register_va_space(&mut file, &mut mock, &UUID_A),
        status::INVALID_FLAGS.0
    );
    mock.fail = None;
    mock.taken();
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), 0);
    // A second registration duplicates the address space before check_gpu_va_space
    // rejects it.
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), DEVICE);
    assert_eq!(
        mock.taken(),
        [
            "create_gpu_va_space 0 c1d00001 5c000038 -> 103",
            "set_page_directory 103",
            "create_gpu_va_space 0 c1d00001 5c000038 -> 104",
            "destroy_gpu_va_space 104",
        ]
    );
    // With an mm association the mm file must have been initialized.
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_B).0, 0);
    let (result, _) = call_in(
        &MM_ENV,
        &mut file,
        &mut mock,
        ioctl::UVM_REGISTER_GPU_VASPACE,
        &[(0, &UUID_B)],
    );
    assert_eq!(result, status::PAGE_TABLE_NOT_AVAIL.0);
    // Unregistering.
    let unregister = |file: &mut TestFile, mock: &mut Mock, command, uuid: &[u8; 16]| {
        call(file, mock, command, &[(0, uuid)]).0
    };
    assert_eq!(
        unregister(
            &mut file,
            &mut mock,
            ioctl::UVM_UNREGISTER_GPU_VASPACE,
            &UUID_B
        ),
        DEVICE
    );
    assert_eq!(
        unregister(
            &mut file,
            &mut mock,
            ioctl::UVM_UNREGISTER_GPU_VASPACE,
            &UUID_C
        ),
        DEVICE
    );
    mock.taken();
    assert_eq!(
        unregister(
            &mut file,
            &mut mock,
            ioctl::UVM_UNREGISTER_GPU_VASPACE,
            &UUID_A
        ),
        0
    );
    assert_eq!(mock.taken(), ["destroy_gpu_va_space 103"]);
    assert_eq!(
        unregister(
            &mut file,
            &mut mock,
            ioctl::UVM_UNREGISTER_GPU_VASPACE,
            &UUID_A
        ),
        DEVICE
    );
    assert_eq!(
        unregister(&mut file, &mut mock, ioctl::UVM_UNREGISTER_GPU, &UUID_C),
        DEVICE
    );
    assert_eq!(
        unregister(&mut file, &mut mock, ioctl::UVM_UNREGISTER_GPU, &UUID_A),
        0
    );
    assert_eq!(
        unregister(&mut file, &mut mock, ioctl::UVM_UNREGISTER_GPU, &UUID_A),
        DEVICE
    );
    assert_eq!(mock.taken(), ["release_gpu 0"]);
}

fn resource(id: u32, alignment: u64, size: u64, page_size: u64) -> ChannelResource {
    ChannelResource {
        id,
        descriptor: 0x7700 + u64::from(id),
        alignment,
        size,
        page_size,
    }
}

#[test]
fn channels_follow_uvm_register_channel() {
    let (mut file, mut mock) = ready();
    // A copy-engine channel has no resources: base and length are not looked at.
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_B, 0x84, 0, 0),
        DEVICE
    );
    assert!(mock.log.is_empty());
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x84, 0, 0),
        0
    );
    assert_eq!(
        mock.taken(),
        ["retain_channel 101 84", "bind_channel 9084 "]
    );
    // find_user_channel: the same (client, channel) pair again is NV_ERR_INVALID_CHANNEL.
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x84, 0, 0),
        status::INVALID_CHANNEL.0
    );
    assert_eq!(
        mock.taken(),
        ["retain_channel 101 84", "release_channel 9084"]
    );
    mock.fail = Some(("retain_channel", status::INVALID_CHANNEL));
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x85, 0, 0),
        status::INVALID_CHANNEL.0
    );
    mock.fail = None;
    mock.taken();
    // A group of two graphics channels sharing three buffers. Sizes are rounded up to the
    // page size and the alignment is at least the page size (get_rm_channel_resources).
    let buffers = vec![
        resource(0, 0x1000, 0x2345, 0x1000),
        resource(2, 0x1_0000, 0x1000, 0x1000),
        resource(4, 0x1000, 0x1_0001, 0x1_0000),
    ];
    mock.channels = vec![
        (0x60, Some(5), buffers.clone()),
        (0x66, Some(5), buffers.clone()),
        (0x70, None, buffers.clone()),
        (0x72, Some(6), buffers),
    ];
    // uvm_api_range_invalid on the window, only when there are resources.
    for (base, length) in [
        (0, 0x10_0000),
        (0x2_0560_0800, 0x10_0000),
        (0x2_0560_0000, 0),
        (0x2_0560_0000, 0x800),
    ] {
        assert_eq!(
            register_channel(&mut file, &mut mock, &UUID_A, 0x60, base, length),
            ADDRESS
        );
    }
    // The window must end below max_channel_va (1 << 40 on Volta).
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x60,
            0xff_ffff_0000,
            0x2_0000
        ),
        status::OUT_OF_RANGE.0
    );
    // find_va_in_range fails when a buffer does not fit: NV_ERR_INVALID_ADDRESS, and the
    // ranges created so far are destroyed.
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x60, 0x2_0560_0000, 0x2_2000),
        ADDRESS
    );
    assert_eq!(file.va_space().unwrap().ranges().count(), 0);
    mock.taken();
    // Placement: descending alignment, first fit inside the window, skipping existing
    // ranges.
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x2_0561_0000,
            0x1000
        ),
        0
    );
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x60,
            0x2_0560_1000,
            0x10_0000
        ),
        0
    );
    assert_eq!(
        mock.taken(),
        [
            "retain_channel 101 60",
            "map_channel_resource 101 2 205620000",
            "map_channel_resource 101 4 205630000",
            "map_channel_resource 101 0 205601000",
            "bind_channel 9060 2@205620000,4@205630000,0@205601000",
        ]
    );
    let extents: Vec<(u64, u64)> = file
        .va_space()
        .unwrap()
        .ranges()
        .filter(|range| matches!(range.kind, RangeKind::Channel { .. }))
        .map(|range| (range.start, range.end))
        .collect();
    assert_eq!(
        extents,
        [
            (0x2_0560_1000, 0x2_0560_3fff),
            (0x2_0562_0000, 0x2_0562_0fff),
            (0x2_0563_0000, 0x2_0564_ffff)
        ]
    );
    // The second channel of the group reuses the ranges: nothing is mapped again, and its
    // own window is not consulted, but the buffers are bound for it too.
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x66,
            0x2_0560_1000,
            0x10_0000
        ),
        0
    );
    assert_eq!(
        mock.taken(),
        [
            "retain_channel 101 66",
            "bind_channel 9066 2@205620000,4@205630000,0@205601000"
        ]
    );
    // Another group, or a channel outside a group, gets ranges of its own.
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x72,
            0x2_0560_1000,
            0x10_0000
        ),
        0
    );
    assert_eq!(
        mock.taken()[4],
        "bind_channel 9072 2@205650000,4@205660000,0@205604000"
    );
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x70,
            0x2_0560_1000,
            0x10_0000
        ),
        0
    );
    assert_eq!(
        mock.taken()[4],
        "bind_channel 9070 2@205680000,4@205690000,0@205607000"
    );
    // Channel ranges cannot be freed or mapped over by the caller.
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, 0x2_0562_0000, 0x1000),
        ADDRESS
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x2_0562_0000,
            0x1000
        ),
        IN_USE
    );
    // uvm_unregister_channel: stop, then drop the range references; the mappings go with
    // the last channel of the group.
    assert_eq!(
        unregister_channel(&mut file, &mut mock, 0x61),
        status::INVALID_CHANNEL.0
    );
    assert_eq!(unregister_channel(&mut file, &mut mock, 0x60), 0);
    assert_eq!(mock.taken(), ["stop_channel 9060", "release_channel 9060"]);
    assert_eq!(
        unregister_channel(&mut file, &mut mock, 0x60),
        status::INVALID_CHANNEL.0
    );
    assert_eq!(unregister_channel(&mut file, &mut mock, 0x66), 0);
    assert_eq!(
        mock.taken(),
        [
            "stop_channel 9066",
            "unmap_channel_resource 101 205620000 1000",
            "unmap_channel_resource 101 205630000 20000",
            "unmap_channel_resource 101 205601000 3000",
            "release_channel 9066",
        ]
    );
    // A failed mapping or bind undoes the registration.
    mock.fail = Some(("bind_channel", status::NOT_SUPPORTED));
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x60,
            0x2_0570_0000,
            0x10_0000
        ),
        status::NOT_SUPPORTED.0
    );
    mock.fail = None;
    let log = mock.taken();
    assert_eq!(log.len(), 9);
    assert_eq!(log[8], "release_channel 9060");
    assert_eq!(file.va_space().unwrap().registered_channels(), 3);
    // A transient NO_MEMORY during bind_channel (e.g. global context PT OOM) unwinds cleanly
    // and allows a subsequent bind retry to succeed.
    mock.fail = Some(("bind_channel", status::NO_MEMORY));
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x60,
            0x2_0570_0000,
            0x10_0000
        ),
        status::NO_MEMORY.0
    );
    assert_eq!(file.va_space().unwrap().registered_channels(), 3);
    mock.fail = None;
    mock.taken();
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x60,
            0x2_0570_0000,
            0x10_0000
        ),
        0
    );
    assert_eq!(file.va_space().unwrap().registered_channels(), 4);
    assert_eq!(unregister_channel(&mut file, &mut mock, 0x60), 0);
    mock.taken();
    assert_eq!(file.va_space().unwrap().registered_channels(), 3);
    // Unregistering the GPU VA space stops and releases what is left, then destroys it.
    assert_eq!(
        call(
            &mut file,
            &mut mock,
            ioctl::UVM_UNREGISTER_GPU_VASPACE,
            &[(0, &UUID_A)]
        )
        .0,
        0
    );
    let log = mock.taken();
    assert_eq!(
        &log[..3],
        [
            "stop_channel 9084",
            "stop_channel 9072",
            "stop_channel 9070"
        ]
    );
    assert_eq!(log.last().unwrap(), "destroy_gpu_va_space 101");
    assert_eq!(file.va_space().unwrap().registered_channels(), 0);
    assert_eq!(file.va_space().unwrap().ranges().count(), 1);
}

const ETIMEDOUT: i32 = -110;

/// Fault injection on the double timeout (`channel_stop`): GSP-RM answers neither
/// STOP_CHANNEL nor the EVICT_CTX sent after it, so nothing shows that the channel left the
/// GPU. Stock carries on and unmaps. Here nothing the channel may reach is unmapped,
/// released or destroyed: the channel stays registered and mapped, and when its GPU VA space
/// goes it is kept whole (`keep_gpu_va_space`). One answer is enough to go on as before.
#[test]
fn a_channel_stop_without_any_answer_keeps_the_gpu_va_space() {
    let (mut file, mut mock) = ready();
    let one = [attributes(&UUID_A, [1, 0, 0, 0, 0])];
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x2_0000_0000,
            0x40_0000
        ),
        0
    );
    assert_eq!(map(&mut file, &mut mock, 0x2_0000_0000, 0x1000, &one, 1), 0);
    assert_eq!(pool(&mut file, &mut mock, 0x20_0000, 0x1000, &[], 0), 0);
    let buffers = vec![
        resource(0, 0x1000, 0x2000, 0x1000),
        resource(2, 0x1_0000, 0x1000, 0x1000),
    ];
    mock.channels = vec![(0x60, Some(5), buffers.clone()), (0x72, Some(6), buffers)];
    for channel in [0x60, 0x72] {
        assert_eq!(
            register_channel(
                &mut file,
                &mut mock,
                &UUID_A,
                channel,
                0x2_0560_0000,
                0x10_0000
            ),
            0
        );
    }
    mock.taken();
    // STOP_CHANNEL unanswered, EVICT_CTX answered: GSP-RM finished the stop, so the channel
    // goes as before.
    mock.stop_replies = Some([Err(ETIMEDOUT), Ok(0)]);
    assert_eq!(unregister_channel(&mut file, &mut mock, 0x72), 0);
    assert_eq!(
        mock.taken(),
        [
            "stop_channel 9072",
            "control 9072 a06f0112",
            "control 2080 2080012c",
            "unmap_channel_resource 101 205610000 1000",
            "unmap_channel_resource 101 205603000 2000",
            "release_channel 9072",
        ]
    );
    // Neither answered: EVICT_CTX still went out after the unanswered STOP_CHANNEL, and the
    // channel stays registered with its buffers mapped. The GPU VA space is held right away.
    // NV_OK, as stock answers.
    mock.stop_replies = Some([Err(ETIMEDOUT), Err(ETIMEDOUT)]);
    assert_eq!(unregister_channel(&mut file, &mut mock, 0x60), 0);
    assert_eq!(
        mock.taken(),
        [
            "stop_channel 9060",
            "control 9060 a06f0112",
            "control 2080 2080012c",
            "hold_gpu_va_space 101",
        ]
    );
    assert_eq!(file.va_space().unwrap().registered_channels(), 1);
    // Its GPU VA space goes without an unmap, release or destroy, even once GSP-RM answers
    // again: the earlier stop is still not confirmed.
    mock.stop_replies = Some([Ok(0), Ok(0)]);
    assert_eq!(
        call(
            &mut file,
            &mut mock,
            ioctl::UVM_UNREGISTER_GPU_VASPACE,
            &[(0, &UUID_A)]
        )
        .0,
        0
    );
    assert_eq!(
        mock.taken(),
        [
            "stop_channel 9060",
            "control 9060 a06f0112",
            "control 2080 2080012c",
            "keep_gpu_va_space 101",
        ]
    );
    let va_space = file.va_space().unwrap();
    assert_eq!(va_space.registered_channels(), 0);
    assert!(va_space
        .ranges()
        .all(|range| !matches!(range.kind, RangeKind::Channel { .. })));
    // A GPU VA space registered later is a new one (the external mapping stayed with the kept
    // one) and goes as before.
    mock.stop_replies = None;
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), 0);
    mock.taken();
    assert_eq!(
        call(
            &mut file,
            &mut mock,
            ioctl::UVM_UNREGISTER_GPU_VASPACE,
            &[(0, &UUID_A)]
        )
        .0,
        0
    );
    assert_eq!(
        mock.taken(),
        ["pool_unmap_user 200000 102", "destroy_gpu_va_space 102"]
    );
}

/// The double timeout at `uvm_release` (`uvm_va_space_destroy`): the GPU VA space of the
/// channel is kept instead of unmapped and destroyed.
#[test]
fn release_keeps_the_gpu_va_space_of_a_channel_stop_without_any_answer() {
    let (mut file, mut mock) = ready();
    mock.channels = vec![(0x60, Some(5), vec![resource(0, 0x1000, 0x2000, 0x1000)])];
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x60,
            0x2_0560_0000,
            0x10_0000
        ),
        0
    );
    assert_eq!(pool(&mut file, &mut mock, 0x20_0000, 0x1000, &[], 0), 0);
    mock.taken();
    mock.stop_replies = Some([Err(ETIMEDOUT), Err(ETIMEDOUT)]);
    file.release(&mut mock).unwrap();
    let log = mock.taken();
    assert_eq!(
        &log[..5],
        [
            "stop_channel 9060",
            "control 9060 a06f0112",
            "control 2080 2080012c",
            "hold_gpu_va_space 101",
            "keep_gpu_va_space 101",
        ]
    );
    assert!(
        !log.iter().any(|line| line.starts_with("unmap")
            || line.starts_with("pool_unmap_user")
            || line.starts_with("release_channel")
            || line.starts_with("destroy_gpu_va_space")),
        "{log:?}"
    );
    // The pool the kept page tree maps stays allocated.
    assert!(
        log.iter().any(|line| line == "pool_disown 200000"),
        "{log:?}"
    );
}

/// A GPU VA space is held from the unconfirmed stop on, not only once it goes: UVM_FREE of a
/// semaphore pool without a CPU mapping, between UVM_UNREGISTER_CHANNEL and
/// UVM_UNREGISTER_GPU_VASPACE, leaves the pool allocated, since the channel may still reach
/// it through its GPU VA space. After confirmed stops a pool is freed as before.
#[test]
fn an_unconfirmed_stop_holds_the_semaphore_pools_right_away() {
    let (mut file, mut mock) = ready();
    for base in [0x20_0000, 0x40_0000] {
        assert_eq!(pool(&mut file, &mut mock, base, 0x1000, &[], 0), 0);
    }
    let buffers = vec![resource(0, 0x1000, 0x2000, 0x1000)];
    mock.channels = vec![(0x60, Some(5), buffers.clone()), (0x72, Some(6), buffers)];
    for channel in [0x60, 0x72] {
        assert_eq!(
            register_channel(
                &mut file,
                &mut mock,
                &UUID_A,
                channel,
                0x2_0560_0000,
                0x10_0000
            ),
            0
        );
    }
    // Confirmed: the channel goes, and the pool is freed.
    assert_eq!(unregister_channel(&mut file, &mut mock, 0x72), 0);
    mock.taken();
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, 0x40_0000, 0x1000),
        0
    );
    assert_eq!(mock.taken(), ["pool_free 400000"]);
    // Unconfirmed: the GPU VA space is held before UVM_UNREGISTER_CHANNEL returns, and the
    // pool freed next stays allocated.
    mock.stop_replies = Some([Err(ETIMEDOUT), Err(ETIMEDOUT)]);
    assert_eq!(unregister_channel(&mut file, &mut mock, 0x60), 0);
    assert_eq!(
        mock.taken().last().map(String::as_str),
        Some("hold_gpu_va_space 101")
    );
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, 0x20_0000, 0x1000),
        0
    );
    assert_eq!(mock.taken(), ["pool_disown 200000"]);
    assert!(file
        .va_space()
        .unwrap()
        .ranges()
        .all(|range| !matches!(range.kind, RangeKind::SemaphorePool { .. })));
}

#[test]
fn duplicate_gpu_va_space_keeps_the_borrowed_tree() {
    let (mut file, mut mock) = ready();
    mock.next_token = 0;
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), DEVICE);
    assert_eq!(
        mock.taken(),
        ["create_gpu_va_space 0 c1d00001 5c000038 -> 101"]
    );
    assert!(mock.trees.iter().any(|tree| tree.token == 0x101));

    let mut other = TestFile::open();
    assert_eq!(call(&mut other, &mut mock, ioctl::UVM_INITIALIZE, &[]).0, 0);
    assert_eq!(register_gpu(&mut other, &mut mock, &UUID_A).0, 0);
    mock.taken();
    mock.next_token = 0;
    assert_eq!(
        register_va_space(&mut other, &mut mock, &UUID_A),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        mock.taken(),
        ["create_gpu_va_space 0 c1d00001 5c000038 -> 101"]
    );
    assert!(mock.trees.iter().any(|tree| tree.token == 0x101));
}

#[test]
fn semaphore_pool_va_stays_reserved_when_release_needs_retry() {
    const BASE: u64 = 0x20_0000;
    let (mut file, mut mock) = ready();
    assert_eq!(pool(&mut file, &mut mock, BASE, 0x1000, &[], 0), 0);

    mock.fail = Some(("pool_free", status::BUSY_RETRY));
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, BASE, 0x1000),
        status::BUSY_RETRY.0
    );
    assert_eq!(
        pool(&mut file, &mut mock, BASE, 0x1000, &[], 0),
        status::UVM_ADDRESS_IN_USE.0
    );

    mock.fail = None;
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, BASE, 0x1000),
        0
    );
    assert_eq!(pool(&mut file, &mut mock, BASE, 0x1000, &[], 0), 0);
}

#[test]
fn semaphore_pool_allocation_retries_failed_rollback_at_the_same_range() {
    const BASE: u64 = 0x20_0000;
    const BYTES: u64 = 0x2000;
    let (mut file, mut mock) = ready();
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_B).0, 0);
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_B), 0);
    mock.taken();

    mock.fail = Some((
        "pool_map_user 200000 102 ReadWriteAtomic false",
        status::NO_MEMORY,
    ));
    mock.pool_free_failure = Some(status::BUSY_RETRY);
    assert_eq!(
        pool(&mut file, &mut mock, BASE, BYTES, &[], 0),
        status::NO_MEMORY.0
    );
    assert_eq!(
        mock.taken(),
        [
            "pool_alloc 200000 2000",
            "pool_map_kernel 200000 0",
            "pool_map_user 200000 101 ReadWriteAtomic false",
            "pool_map_kernel 200000 1",
            "pool_map_user 200000 102 ReadWriteAtomic false",
            "pool_free 200000",
        ]
    );

    assert_eq!(pool(&mut file, &mut mock, BASE, BYTES / 2, &[], 0), IN_USE);
    assert!(mock.taken().is_empty());
    assert_eq!(
        pool(&mut file, &mut mock, BASE, BYTES, &[], 0),
        status::BUSY_RETRY.0
    );
    assert_eq!(mock.taken(), ["pool_free 200000"]);

    mock.fail = None;
    mock.pool_free_failure = None;
    assert_eq!(pool(&mut file, &mut mock, BASE, BYTES, &[], 0), 0);
    assert_eq!(
        mock.taken(),
        [
            "pool_free 200000",
            "pool_alloc 200000 2000",
            "pool_map_kernel 200000 0",
            "pool_map_user 200000 101 ReadWriteAtomic false",
            "pool_map_kernel 200000 1",
            "pool_map_user 200000 102 ReadWriteAtomic false",
        ]
    );
}

/// The eager managed mapping (no replayable fault buffer) maps new pages into every page tree
/// of the file and unmaps them from the same trees when it fails. A tree kept for a channel
/// that was not confirmed stopped gets neither: here it still holds an external mapping at a
/// VA the VA space has freed since and an mmap then takes for managed memory. The file's live
/// GPU VA space gets the mapping, and loses it on failure, as before.
#[test]
fn a_kept_gpu_va_space_neither_gets_nor_loses_managed_mappings() {
    const BASE: u64 = 0x2_0000_0000;
    let (mut file, mut mock) = ready();
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            BASE,
            0x40_0000
        ),
        0
    );
    let one = [attributes(&UUID_A, [1, 0, 0, 0, 0])];
    assert_eq!(map(&mut file, &mut mock, BASE, 0x1000, &one, 1), 0);
    mock.channels = vec![(0x60, Some(5), vec![resource(0, 0x1000, 0x2000, 0x1000)])];
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x60,
            0x2_0560_0000,
            0x10_0000
        ),
        0
    );
    mock.stop_replies = Some([Err(ETIMEDOUT), Err(ETIMEDOUT)]);
    assert_eq!(unregister_channel(&mut file, &mut mock, 0x60), 0);
    mock.stop_replies = None;
    assert_eq!(
        call(
            &mut file,
            &mut mock,
            ioctl::UVM_UNREGISTER_GPU_VASPACE,
            &[(0, &UUID_A)]
        )
        .0,
        0
    );
    assert_eq!(
        mock.taken().last().map(String::as_str),
        Some("keep_gpu_va_space 101")
    );
    let kept = [(BASE, BASE + 0x1000)];
    assert_eq!(mock.mapped(0x101), kept);
    // A new GPU VA space; the external range goes (its mapping went with the kept GPU VA
    // space) and its first page is mmapped as managed memory.
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), 0);
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, BASE, 0x40_0000),
        0
    );
    let vma = Vma {
        start: BASE,
        end: BASE + 0x1000,
        offset: BASE,
        shared_rw: true,
        same_mm: true,
    };
    mock.fail = Some(("managed_map_cpu_gpu", status::NO_MEMORY));
    assert_eq!(file.mmap(&ENV, &mut mock, &vma), Ok(-12));
    assert_eq!(mock.mapped(0x101), kept);
    assert!(mock.mapped(0x102).is_empty());
    mock.fail = None;
    assert_eq!(file.mmap(&ENV, &mut mock, &vma), Ok(0));
    assert_eq!(mock.mapped(0x101), kept);
    assert_eq!(mock.mapped(0x102), [(BASE, BASE + 0x1000)]);
}

#[test]
fn mmap_and_release_follow_uvm_mmap_and_uvm_release() {
    let (mut file, mut mock) = (TestFile::open(), Mock::default());
    let vma = Vma {
        start: 0x7f00_0000_0000,
        end: 0x7f00_0020_0000,
        offset: 0x7f00_0000_0000,
        shared_rw: true,
        same_mm: true,
    };
    // Before UVM_INITIALIZE: -EBADFD.
    assert_eq!(file.mmap(&ENV, &mut mock, &vma), Ok(-77));
    assert_eq!(call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0, 0);
    // offset must equal the address; the mapping must be shared and writable: -EINVAL.
    assert_eq!(
        file.mmap(&ENV, &mut mock, &Vma { offset: 0, ..vma }),
        Ok(-22)
    );
    assert_eq!(
        file.mmap(
            &ENV,
            &mut mock,
            &Vma {
                shared_rw: false,
                ..vma
            }
        ),
        Ok(-22)
    );
    // With an mm association, only the creating mm may map: -EOPNOTSUPP.
    assert_eq!(
        file.mmap(
            &MM_ENV,
            &mut mock,
            &Vma {
                same_mm: false,
                ..vma
            }
        ),
        Ok(-95)
    );
    assert_eq!(
        file.mmap(
            &ENV,
            &mut mock,
            &Vma {
                same_mm: false,
                ..vma
            }
        ),
        Ok(0)
    );
    // The VMA became a managed range: a collision is -EADDRINUSE, and UVM_FREE refuses it.
    assert_eq!(file.mmap(&ENV, &mut mock, &vma), Ok(-98));
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x7f00_0010_0000,
            0x1000
        ),
        IN_USE
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            0x7f00_0000_0000,
            0x20_0000
        ),
        ADDRESS
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_VALIDATE_VA_RANGE,
            0x7f00_0000_0000,
            0x20_0000
        ),
        0
    );
    // An external range is not one that expects an mmap.
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x1000,
            0x1000
        ),
        0
    );
    assert_eq!(
        file.mmap(
            &ENV,
            &mut mock,
            &Vma {
                start: 0x1000,
                end: 0x2000,
                offset: 0x1000,
                ..vma
            }
        ),
        Ok(-98)
    );
    // Managed memory cannot be handed to a GPU VA space here.
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_A).0, 0);
    let mut block = [0u8; 0x20];
    block[..16].copy_from_slice(&UUID_A);
    assert!(file
        .ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_REGISTER_GPU_VASPACE,
            &mut block,
            MmTarget::NotUvm
        )
        .is_err());
    file.vma_closed(0x7f00_0000_0000);
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_VALIDATE_VA_RANGE,
            0x7f00_0000_0000,
            0x20_0000
        ),
        ADDRESS
    );
    // Closing the file tears everything down: channels, mappings, pools, the GPU VA
    // space, and the GPU reference (libcuda never issues UVM_UNREGISTER_GPU).
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), 0);
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x84, 0, 0),
        0
    );
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            0x1000,
            0x1000,
            &[attributes(&UUID_A, [0; 5])],
            1
        ),
        0
    );
    assert_eq!(pool(&mut file, &mut mock, 0x2000, 0x1000, &[], 0), 0);
    mock.taken();
    file.release(&mut mock).unwrap();
    assert_eq!(
        mock.taken(),
        [
            "stop_channel 9084",
            "release_channel 9084",
            "unmap_external 101 1000 1000",
            "pool_unmap_user 2000 101",
            "destroy_gpu_va_space 101",
            "pool_free 2000",
            "release_gpu 0",
        ]
    );
    assert!(matches!(file, File::Uninitialized { .. }));
}

#[test]
fn a_full_table_answers_no_memory() {
    let (mut file, mut mock) = (File::<2, 1>::open(), Mock::default());
    let request = |file: &mut File<2, 1>, mock: &mut Mock, command: u32, base: u64| {
        let route = ioctl::route_of(command).unwrap();
        let mut block = vec![0u8; route.size];
        put64(&mut block, 0, base);
        put64(&mut block, 8, 0x1000);
        file.ioctl(&ENV, mock, command, &mut block, MmTarget::NotUvm)
            .unwrap();
        ioctl::get32(&block, route.status)
    };
    assert_eq!(request(&mut file, &mut mock, ioctl::UVM_INITIALIZE, 0), 0);
    for base in [0x1000, 0x2000] {
        assert_eq!(
            request(&mut file, &mut mock, ioctl::UVM_CREATE_EXTERNAL_RANGE, base),
            0
        );
    }
    // The module allocates the range object before it looks for collisions.
    for base in [0x3000, 0x1000] {
        assert_eq!(
            request(&mut file, &mut mock, ioctl::UVM_CREATE_EXTERNAL_RANGE, base),
            status::NO_MEMORY.0
        );
    }
    for expected in [0, 0, status::NO_MEMORY.0] {
        assert_eq!(
            request(&mut file, &mut mock, ioctl::UVM_CREATE_RANGE_GROUP, 0),
            expected
        );
    }
}

#[test]
#[ignore = "needs NV_RS_UVM_IOCTL_LAYOUT (target/uvm/ioctl-layout.txt)"]
fn ioctl_layout_matches_the_public_headers() {
    let text = std::fs::read_to_string(std::env::var("NV_RS_UVM_IOCTL_LAYOUT").unwrap()).unwrap();
    let hex = |text: &str| usize::from_str_radix(text, 16).unwrap();
    // Offsets the handlers of `va_space` read and write.
    let used: &[(&str, &str, usize, usize)] = &[
        ("UVM_INITIALIZE", "flags", 0, 8),
        ("UVM_MM_INITIALIZE", "uvmFd", 0, 4),
        ("UVM_PAGEABLE_MEM_ACCESS", "pageableMemAccess", 0, 1),
        ("UVM_REGISTER_GPU", "gpu_uuid", 0, 16),
        ("UVM_REGISTER_GPU", "numaEnabled", 0x10, 1),
        ("UVM_REGISTER_GPU", "numaNodeId", 0x14, 4),
        ("UVM_REGISTER_GPU", "rmCtrlFd", 0x18, 4),
        ("UVM_REGISTER_GPU", "hClient", 0x1c, 4),
        ("UVM_REGISTER_GPU", "hSmcPartRef", 0x20, 4),
        ("UVM_UNREGISTER_GPU", "gpu_uuid", 0, 16),
        ("UVM_CREATE_RANGE_GROUP", "rangeGroupId", 0, 8),
        ("UVM_DESTROY_RANGE_GROUP", "rangeGroupId", 0, 8),
        ("UVM_SET_RANGE_GROUP", "rangeGroupId", 0, 8),
        ("UVM_SET_RANGE_GROUP", "requestedBase", 8, 8),
        ("UVM_SET_RANGE_GROUP", "length", 0x10, 8),
        (
            "UVM_PREVENT_MIGRATION_RANGE_GROUPS",
            "rangeGroupIds",
            0,
            0x100,
        ),
        (
            "UVM_PREVENT_MIGRATION_RANGE_GROUPS",
            "numGroupIds",
            0x100,
            8,
        ),
        (
            "UVM_ALLOW_MIGRATION_RANGE_GROUPS",
            "rangeGroupIds",
            0,
            0x100,
        ),
        ("UVM_ALLOW_MIGRATION_RANGE_GROUPS", "numGroupIds", 0x100, 8),
        ("UVM_MIGRATE_RANGE_GROUP", "rangeGroupId", 0, 8),
        ("UVM_MIGRATE_RANGE_GROUP", "destinationUuid", 8, 16),
        ("UVM_SET_PREFERRED_LOCATION", "requestedBase", 0, 8),
        ("UVM_SET_PREFERRED_LOCATION", "length", 8, 8),
        ("UVM_SET_PREFERRED_LOCATION", "preferredLocation", 0x10, 16),
        (
            "UVM_SET_PREFERRED_LOCATION",
            "preferredCpuNumaNode",
            0x20,
            4,
        ),
        ("UVM_UNSET_PREFERRED_LOCATION", "requestedBase", 0, 8),
        ("UVM_UNSET_PREFERRED_LOCATION", "length", 8, 8),
        ("UVM_SET_ACCESSED_BY", "requestedBase", 0, 8),
        ("UVM_SET_ACCESSED_BY", "length", 8, 8),
        ("UVM_SET_ACCESSED_BY", "accessedByUuid", 0x10, 16),
        ("UVM_UNSET_ACCESSED_BY", "requestedBase", 0, 8),
        ("UVM_UNSET_ACCESSED_BY", "length", 8, 8),
        ("UVM_UNSET_ACCESSED_BY", "accessedByUuid", 0x10, 16),
        ("UVM_ENABLE_READ_DUPLICATION", "requestedBase", 0, 8),
        ("UVM_ENABLE_READ_DUPLICATION", "length", 8, 8),
        ("UVM_DISABLE_READ_DUPLICATION", "requestedBase", 0, 8),
        ("UVM_DISABLE_READ_DUPLICATION", "length", 8, 8),
        ("UVM_MIGRATE", "base", 0, 8),
        ("UVM_MIGRATE", "length", 8, 8),
        ("UVM_MIGRATE", "destinationUuid", 0x10, 16),
        ("UVM_MIGRATE", "flags", 0x20, 4),
        ("UVM_MIGRATE", "semaphoreAddress", 0x28, 8),
        ("UVM_MIGRATE", "semaphorePayload", 0x30, 4),
        ("UVM_MIGRATE", "cpuNumaNode", 0x34, 4),
        ("UVM_MIGRATE", "userSpaceStart", 0x38, 8),
        ("UVM_MIGRATE", "userSpaceLength", 0x40, 8),
        ("UVM_DISCARD", "base", 0, 8),
        ("UVM_DISCARD", "length", 8, 8),
        ("UVM_DISCARD", "flags", 0x10, 8),
        ("UVM_PAGEABLE_MEM_ACCESS_ON_GPU", "gpu_uuid", 0, 16),
        (
            "UVM_PAGEABLE_MEM_ACCESS_ON_GPU",
            "pageableMemAccess",
            0x10,
            1,
        ),
        ("UVM_ENABLE_PEER_ACCESS", "gpuUuidA", 0, 16),
        ("UVM_ENABLE_PEER_ACCESS", "gpuUuidB", 0x10, 16),
        ("UVM_DISABLE_PEER_ACCESS", "gpuUuidA", 0, 16),
        ("UVM_DISABLE_PEER_ACCESS", "gpuUuidB", 0x10, 16),
        ("UVM_REGISTER_GPU_VASPACE", "gpuUuid", 0, 16),
        ("UVM_REGISTER_GPU_VASPACE", "rmCtrlFd", 0x10, 4),
        ("UVM_REGISTER_GPU_VASPACE", "hClient", 0x14, 4),
        ("UVM_REGISTER_GPU_VASPACE", "hVaSpace", 0x18, 4),
        ("UVM_UNREGISTER_GPU_VASPACE", "gpuUuid", 0, 16),
        ("UVM_REGISTER_CHANNEL", "gpuUuid", 0, 16),
        ("UVM_REGISTER_CHANNEL", "rmCtrlFd", 0x10, 4),
        ("UVM_REGISTER_CHANNEL", "hClient", 0x14, 4),
        ("UVM_REGISTER_CHANNEL", "hChannel", 0x18, 4),
        ("UVM_REGISTER_CHANNEL", "base", 0x20, 8),
        ("UVM_REGISTER_CHANNEL", "length", 0x28, 8),
        // Present in the block but not read by uvm_api_unregister_channel.
        ("UVM_UNREGISTER_CHANNEL", "gpuUuid", 0, 16),
        ("UVM_UNREGISTER_CHANNEL", "hClient", 0x10, 4),
        ("UVM_UNREGISTER_CHANNEL", "hChannel", 0x14, 4),
        ("UVM_CREATE_EXTERNAL_RANGE", "base", 0, 8),
        ("UVM_CREATE_EXTERNAL_RANGE", "length", 8, 8),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "base", 0, 8),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "length", 8, 8),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "offset", 0x10, 8),
        (
            "UVM_MAP_EXTERNAL_ALLOCATION",
            "perGpuAttributes",
            0x18,
            0x2400,
        ),
        (
            "UVM_MAP_EXTERNAL_ALLOCATION",
            "gpuAttributesCount",
            0x2418,
            8,
        ),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "rmCtrlFd", 0x2420, 4),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "hClient", 0x2424, 4),
        ("UVM_MAP_EXTERNAL_ALLOCATION", "hMemory", 0x2428, 4),
        ("UVM_FREE", "base", 0, 8),
        ("UVM_FREE", "length", 8, 8),
        ("UVM_MAP_DYNAMIC_PARALLELISM_REGION", "base", 0, 8),
        ("UVM_MAP_DYNAMIC_PARALLELISM_REGION", "length", 8, 8),
        ("UVM_MAP_DYNAMIC_PARALLELISM_REGION", "gpuUuid", 0x10, 16),
        ("UVM_ALLOC_SEMAPHORE_POOL", "base", 0, 8),
        ("UVM_ALLOC_SEMAPHORE_POOL", "length", 8, 8),
        ("UVM_ALLOC_SEMAPHORE_POOL", "perGpuAttributes", 0x10, 0x2400),
        ("UVM_ALLOC_SEMAPHORE_POOL", "gpuAttributesCount", 0x2410, 8),
        ("UVM_VALIDATE_VA_RANGE", "base", 0, 8),
        ("UVM_VALIDATE_VA_RANGE", "length", 8, 8),
    ];
    let (mut routes, mut fields, mut attribute_fields) = (0, 0, 0);
    for line in text.lines().filter(|line| !line.starts_with('#')) {
        let field: Vec<&str> = line.split(' ').collect();
        match field[0] {
            "ioctl" => {
                let route = ioctl::ROUTES[routes];
                assert_eq!(
                    (
                        hex(field[1]) as u32,
                        field[2],
                        hex(field[3]),
                        hex(field[4]),
                        field[5] == "1",
                        field[6] == "1"
                    ),
                    (
                        route.command,
                        route.name,
                        route.size,
                        route.status,
                        route.needs_va_space,
                        route.heap
                    )
                );
                routes += 1;
            }
            "field" if field[2] == "rmStatus" => {
                let route = ioctl::ROUTES
                    .iter()
                    .find(|route| route.name == field[1])
                    .unwrap();
                assert_eq!((hex(field[3]), hex(field[4])), (route.status, 4));
            }
            "field" => {
                let expected = used
                    .iter()
                    .find(|entry| entry.0 == field[1] && entry.1 == field[2]);
                let expected = expected.unwrap_or_else(|| panic!("{line} is not used"));
                assert_eq!(
                    (hex(field[3]), hex(field[4])),
                    (expected.2, expected.3),
                    "{line}"
                );
                fields += 1;
            }
            "attributes" => assert_eq!(hex(field[1]), ioctl::ATTRIBUTES_SIZE),
            "attribute" => {
                let offsets = [
                    ("gpuUuid", 0, 16),
                    ("gpuMappingType", 0x10, 4),
                    ("gpuCachingType", 0x14, 4),
                    ("gpuFormatType", 0x18, 4),
                    ("gpuElementBits", 0x1c, 4),
                    ("gpuCompressionType", 0x20, 4),
                ];
                assert!(
                    offsets.contains(&(field[1], hex(field[2]), hex(field[3]))),
                    "{line}"
                );
                attribute_fields += 1;
            }
            "constant" => {
                let value = u64::from_str_radix(field[2], 16).unwrap();
                let expected = match field[1] {
                    "UVM_DEINITIALIZE" => u64::from(ioctl::UVM_DEINITIALIZE),
                    "UVM_MAX_GPUS" => ioctl::MAX_GPUS as u64,
                    "UVM_INIT_FLAGS_MASK" => ioctl::INIT_FLAGS_MASK,
                    other => panic!("constant {other}"),
                };
                assert_eq!(value, expected, "{line}");
            }
            other => panic!("record {other}"),
        }
    }
    assert_eq!(
        (routes, fields, attribute_fields),
        (ioctl::ROUTES.len(), used.len(), 6)
    );
}

/// Value of `"key":` in one flat JSON object line (a string without escapes, or a number).
fn json<'a>(line: &'a str, key: &str) -> &'a str {
    let start = line.find(&format!("\"{key}\":")).unwrap() + key.len() + 3;
    let rest = &line[start..];
    match rest.strip_prefix('"') {
        Some(text) => &text[..text.find('"').unwrap()],
        None => &rest[..rest.find([',', '}']).unwrap()],
    }
}

#[test]
#[ignore = "needs NV_RS_UVM_CAPTURE (captured ioctl payloads of the original)"]
fn captured_uvm_requests_are_answered_as_by_the_original() {
    // analysis-580.178.04/reports/cuda-compute-exact-allocation-ioctl-payloads.jsonl: a
    // libcuda context on the original driver with eight V100s visible. Each line has the
    // parameter block before and after the ioctl.
    //
    // The environment is the loaded module's (no MMU notifiers). The backend accepts every
    // request, reports each GPU as a Volta GPU without NUMA onlining under the UUID it was
    // asked for, and reports no context buffers for any channel: which buffers the eight
    // graphics channels have is RM state (nvUvmInterfaceRetainChannel) that the capture
    // does not contain, and no reply byte depends on it.
    //
    // Masks: none. Every byte of every reply is compared.
    let text = std::fs::read_to_string(std::env::var("NV_RS_UVM_CAPTURE").unwrap()).unwrap();
    let mut va_file = File::<128, 40>::open();
    let mut mm_file = File::<128, 40>::open();
    let mut mock = Mock::default();
    let mut counts = std::collections::BTreeMap::<u32, usize>::new();
    let mut mapped_pool = false;
    for line in text
        .lines()
        .filter(|line| json(line, "device") == "/dev/nvidia-uvm")
    {
        let command =
            u32::from_str_radix(json(line, "request").trim_start_matches("0x"), 16).unwrap();
        let parse = |key| -> Vec<u8> {
            let text = json(line, key);
            (0..text.len() / 2)
                .map(|at| u8::from_str_radix(&text[2 * at..2 * at + 2], 16).unwrap())
                .collect()
        };
        let (mut block, after) = (parse("before"), parse("after"));
        let route = ioctl::route_of(command).unwrap();
        assert_eq!(block.len(), route.size, "captured size of {}", route.name);
        assert_eq!(
            (json(line, "return"), json(line, "size_requested")),
            ("0", &*format!("{}", route.size))
        );
        // Descriptor 9 is the VA space file, 10 the mm file (it names 9).
        let returned = match json(line, "fd") {
            "9" => {
                if command == ioctl::UVM_FREE && ioctl::get64(&block, 0) == 0x2_06a0_0000 {
                    // libcuda replaced the pool's mapping by an anonymous one first.
                    assert!(mapped_pool);
                    va_file.vma_closed(0x2_06a0_0000);
                }
                va_file.ioctl(&ENV, &mut mock, command, &mut block, MmTarget::NotUvm)
            }
            "10" => {
                assert_eq!(
                    (command, ioctl::get32(&block, 0)),
                    (ioctl::UVM_MM_INITIALIZE, 9)
                );
                mm_file.ioctl(
                    &ENV,
                    &mut mock,
                    command,
                    &mut block,
                    MmTarget::Other(&mut va_file),
                )
            }
            other => panic!("descriptor {other}"),
        };
        assert_eq!(returned, Ok(0));
        assert_eq!(
            block,
            after,
            "reply of {} (request {})",
            route.name,
            counts.values().sum::<usize>() + 1
        );
        *counts.entry(command).or_default() += 1;
        if command == ioctl::UVM_ALLOC_SEMAPHORE_POOL {
            // The strace of the same sequence shows the pool mapped right after this
            // ioctl: mmap(0x206a00000, 2 MiB, MAP_SHARED | MAP_FIXED, offset = address).
            let vma = Vma {
                start: 0x2_06a0_0000,
                end: 0x2_06c0_0000,
                offset: 0x2_06a0_0000,
                shared_rw: true,
                same_mm: true,
            };
            assert_eq!(va_file.mmap(&ENV, &mut mock, &vma), Ok(0));
            mapped_pool = true;
        }
    }
    let seen: Vec<(u32, usize)> = counts.into_iter().collect();
    assert_eq!(
        seen,
        [
            (0x17, 15),
            (0x18, 14),
            (0x19, 1),
            (0x1a, 1),
            (0x1b, 32),
            (0x1c, 32),
            (0x21, 27),
            (0x22, 29),
            (0x25, 8),
            (0x27, 1),
            (0x41, 1),
            (0x44, 1),
            (0x48, 1),
            (0x49, 27),
            (0x4b, 1),
            (0x3000_0001, 1)
        ]
    );
    // What is left when libcuda is done: nothing but the eight registered GPUs.
    let va_space = va_file.va_space().unwrap();
    assert_eq!(
        (va_space.ranges().count(), va_space.registered_channels()),
        (0, 0)
    );
    assert_eq!(
        mock.log
            .iter()
            .filter(|line| line.starts_with("map_external"))
            .count(),
        27
    );
    assert_eq!(
        mock.log
            .iter()
            .filter(|line| line.starts_with("unmap_external"))
            .count(),
        27
    );
    mock.taken();
    va_file.release(&mut mock).unwrap();
    assert_eq!(mock.log.len(), 8);
    assert!(mock.log.iter().all(|line| line.starts_with("release_gpu")));
    std::println!("192 captured UVM ioctls replied identically, no mask");
}

/// Keep the helper types in use where a test does not need them.
#[test]
fn environment_of_the_proprietary_build() {
    assert_eq!(
        (ENV.va_space_mm, ENV.pageable_memory, ENV.cpu_va_bits),
        (false, false, 48)
    );
    assert_eq!(GpuProperties::volta(3, UUID_C).max_channel_va, 1 << 40);
    let _: Option<String> = None;
}

#[test]
fn pageable_on_gpu_atomics_and_maintenance_ioctls_match_580() {
    let (mut file, mut mock) = (File::<8, 4>::open(), Mock::default());
    let run = |file: &mut File<8, 4>, mock: &mut Mock, cmd: u32, block: &mut [u8]| -> u32 {
        file.ioctl(&ENV, mock, cmd, block, MmTarget::NotUvm)
            .unwrap();
        let route = ioctl::route_of(cmd).unwrap();
        ioctl::get32(block, route.status)
    };
    let mut init = vec![0u8; 0x10];
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &mut init),
        0
    );

    // Unregistered GPU -> INVALID_DEVICE (0x1b) for pageable_on_gpu & system_wide_atomics.
    let mut pg_gpu = vec![0u8; 0x18];
    pg_gpu[0..16].copy_from_slice(&UUID_A);
    pg_gpu[16] = 0xff;
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_PAGEABLE_MEM_ACCESS_ON_GPU,
            &mut pg_gpu
        ),
        status::INVALID_DEVICE.0
    );
    let mut atomics = vec![0u8; 0x14];
    atomics[0..16].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ENABLE_SYSTEM_WIDE_ATOMICS,
            &mut atomics
        ),
        status::INVALID_DEVICE.0
    );

    // Register GPU A.
    let mut reg = vec![0u8; 0x28];
    reg[0..16].copy_from_slice(&UUID_A);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_REGISTER_GPU, &mut reg),
        0
    );

    // Registered GPU A -> pageable_on_gpu succeeds (0 on non-HMM ENV), atomics -> NOT_SUPPORTED on Volta+.
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_PAGEABLE_MEM_ACCESS_ON_GPU,
            &mut pg_gpu
        ),
        0
    );
    assert_eq!(pg_gpu[16], 0);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ENABLE_SYSTEM_WIDE_ATOMICS,
            &mut atomics
        ),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_DISABLE_SYSTEM_WIDE_ATOMICS,
            &mut atomics
        ),
        status::NOT_SUPPORTED.0
    );

    // Maintenance ioctls: flush events, clean up zombie resources, clear access counters.
    for cmd in [
        ioctl::UVM_TOOLS_FLUSH_EVENTS,
        ioctl::UVM_CLEAN_UP_ZOMBIE_RESOURCES,
        ioctl::UVM_CLEAR_ALL_ACCESS_COUNTERS,
    ] {
        let mut blk = vec![0u8; 4];
        assert_eq!(run(&mut file, &mut mock, cmd, &mut blk), 0);
    }

    // Range group migration policy & set_range_group.
    let mut create_rg = vec![0u8; 0x10];
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_RANGE_GROUP,
            &mut create_rg
        ),
        0
    );
    let rg_id = ioctl::get64(&create_rg, 0);
    let mut mig_rg = vec![0u8; 0x110];
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_PREVENT_MIGRATION_RANGE_GROUPS,
            &mut mig_rg
        ),
        status::INVALID_ARGUMENT.0
    );
    put64(&mut mig_rg, 0, rg_id);
    put64(&mut mig_rg, 0x100, 1);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_PREVENT_MIGRATION_RANGE_GROUPS,
            &mut mig_rg
        ),
        0
    );
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ALLOW_MIGRATION_RANGE_GROUPS,
            &mut mig_rg
        ),
        0
    );
    let mut set_rg = vec![0u8; 0x20];
    put64(&mut set_rg, 0, 999);
    put64(&mut set_rg, 8, 0x10000);
    put64(&mut set_rg, 16, 0x1000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_RANGE_GROUP,
            &mut set_rg
        ),
        status::OBJECT_NOT_FOUND.0
    );
    put64(&mut set_rg, 0, rg_id);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_RANGE_GROUP,
            &mut set_rg
        ),
        status::INVALID_ADDRESS.0
    );

    // Peer access: register GPU B, enable A<->B, duplicate enable fails, disable succeeds, double disable fails.
    let mut reg_b = vec![0u8; 0x28];
    reg_b[0..16].copy_from_slice(&UUID_B);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_REGISTER_GPU, &mut reg_b),
        0
    );
    let mut peer = vec![0u8; 0x24];
    peer[0..16].copy_from_slice(&UUID_A);
    peer[16..32].copy_from_slice(&UUID_B);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ENABLE_PEER_ACCESS,
            &mut peer
        ),
        0
    );
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ENABLE_PEER_ACCESS,
            &mut peer
        ),
        status::INVALID_DEVICE.0
    );
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_DISABLE_PEER_ACCESS,
            &mut peer
        ),
        0
    );
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_DISABLE_PEER_ACCESS,
            &mut peer
        ),
        status::INVALID_DEVICE.0
    );

    // Memory policy & discard ioctls (uvm_policy.c error ordering).
    for cmd in [
        ioctl::UVM_SET_PREFERRED_LOCATION,
        ioctl::UVM_UNSET_PREFERRED_LOCATION,
        ioctl::UVM_ENABLE_READ_DUPLICATION,
        ioctl::UVM_DISABLE_READ_DUPLICATION,
        ioctl::UVM_SET_ACCESSED_BY,
        ioctl::UVM_UNSET_ACCESSED_BY,
    ] {
        let route = ioctl::route_of(cmd).unwrap();
        let mut blk = vec![0u8; route.size];
        assert_eq!(
            run(&mut file, &mut mock, cmd, &mut blk),
            status::INVALID_ADDRESS.0
        );
    }
    let mut discard = vec![0u8; 0x20];
    put64(&mut discard, 16, 2); // invalid flags -> INVALID_ARGUMENT before range check
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_DISCARD, &mut discard),
        status::INVALID_ARGUMENT.0
    );
    put64(&mut discard, 16, 1); // UVM_DISCARD_FLAGS_UNMAP -> INVALID_ADDRESS on non-managed range
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_DISCARD, &mut discard),
        status::INVALID_ADDRESS.0
    );

    // UVM_MIGRATE_RANGE_GROUP (0x35): rangeGroupId @ 0, destinationUuid @ 8.
    let mut mig_rg_io = vec![0u8; 0x20];
    put64(&mut mig_rg_io, 0, 999);
    mig_rg_io[8..24].copy_from_slice(&CPU_UUID); // CPU UUID
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_MIGRATE_RANGE_GROUP,
            &mut mig_rg_io
        ),
        status::OBJECT_NOT_FOUND.0
    );
    put64(&mut mig_rg_io, 0, rg_id);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_MIGRATE_RANGE_GROUP,
            &mut mig_rg_io
        ),
        0
    );

    // UVM_MIGRATE (0x33): invalid range -> INVALID_ADDRESS, invalid flags -> INVALID_ARGUMENT,
    // missing GPU VA space -> INVALID_DEVICE.
    let mut mig = vec![0u8; 0x50];
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_MIGRATE, &mut mig),
        status::INVALID_ADDRESS.0
    );
    put64(&mut mig, 0, 0x10000);
    put64(&mut mig, 8, 0x1000);
    put32(&mut mig, 32, 4); // test-only flag -> INVALID_ARGUMENT
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_MIGRATE, &mut mig),
        status::INVALID_ARGUMENT.0
    );
    put32(&mut mig, 32, 0);
    mig[16..32].copy_from_slice(&UUID_A);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_MIGRATE, &mut mig),
        status::INVALID_DEVICE.0
    );

    // UVM_ALLOC_DEVICE_P2P (0x4e): invalid range -> INVALID_ARGUMENT, unregistered -> INVALID_DEVICE, registered -> NOT_SUPPORTED.
    let mut p2p_alloc = vec![0u8; 0x38];
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ALLOC_DEVICE_P2P,
            &mut p2p_alloc
        ),
        status::INVALID_ARGUMENT.0
    );
    put64(&mut p2p_alloc, 0, 0x10000);
    put64(&mut p2p_alloc, 8, 0x1000);
    p2p_alloc[24..40].copy_from_slice(&UUID_C);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ALLOC_DEVICE_P2P,
            &mut p2p_alloc
        ),
        status::INVALID_DEVICE.0
    );
    p2p_alloc[24..40].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ALLOC_DEVICE_P2P,
            &mut p2p_alloc
        ),
        status::NOT_SUPPORTED.0
    );

    // UVM_POPULATE_PAGEABLE (0x47): non-zero flags -> INVALID_ARGUMENT, invalid range -> INVALID_ADDRESS, valid -> OK.
    let mut pop = vec![0u8; 0x18];
    put32(&mut pop, 16, 1);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_POPULATE_PAGEABLE, &mut pop),
        status::INVALID_ARGUMENT.0
    );
    put32(&mut pop, 16, 0);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_POPULATE_PAGEABLE, &mut pop),
        status::INVALID_ADDRESS.0
    );
    put64(&mut pop, 0, 0x10000);
    put64(&mut pop, 8, 0x2000);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_POPULATE_PAGEABLE, &mut pop),
        0
    );

    // UVM_MAP_EXTERNAL_SPARSE (0x4a): unaligned/missing range -> INVALID_ADDRESS, missing VA space -> INVALID_DEVICE.
    let mut sparse = vec![0u8; 0x28];
    put64(&mut sparse, 0, 0x1000);
    put64(&mut sparse, 8, 0x1000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_MAP_EXTERNAL_SPARSE,
            &mut sparse
        ),
        status::INVALID_ADDRESS.0
    );
    let mut ext = vec![0u8; 0x18];
    put64(&mut ext, 0, 0x10_0000);
    put64(&mut ext, 8, 0x20_0000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            &mut ext
        ),
        0
    );
    put64(&mut sparse, 0, 0x10_0000);
    put64(&mut sparse, 8, 0x10_0000);
    sparse[16..32].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_MAP_EXTERNAL_SPARSE,
            &mut sparse
        ),
        status::INVALID_DEVICE.0
    );
}

#[test]
fn managed_range_policy_and_migrate_match_uvm_policy_c() {
    fn run(file: &mut File<16, 4>, mock: &mut Mock, cmd: u32, block: &mut [u8]) -> u32 {
        assert_eq!(
            file.ioctl(
                &Environment::PROPRIETARY_BUILD,
                mock,
                cmd,
                block,
                MmTarget::NotUvm,
            )
            .unwrap(),
            0
        );
        let off = ioctl::route_of(cmd).unwrap().status;
        u32::from_le_bytes(block[off..off + 4].try_into().unwrap())
    }
    let mut mock = Mock::default();
    let mut file = File::<16, 4>::open();
    let mut init = vec![0u8; 0x10];
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &mut init),
        0
    );

    // mmap creates a RangeKind::Managed range [0x4000_0000, 0x4020_0000).
    let vma = Vma {
        start: 0x4000_0000,
        end: 0x4020_0000,
        offset: 0x4000_0000,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(
        file.mmap(&Environment::PROPRIETARY_BUILD, &mut mock, &vma)
            .unwrap(),
        0
    );

    // UVM_DISABLE_READ_DUPLICATION / UVM_ENABLE_READ_DUPLICATION succeed on managed subrange.
    for cmd in [
        ioctl::UVM_DISABLE_READ_DUPLICATION,
        ioctl::UVM_ENABLE_READ_DUPLICATION,
        ioctl::UVM_UNSET_PREFERRED_LOCATION,
    ] {
        let route = ioctl::route_of(cmd).unwrap();
        let mut blk = vec![0u8; route.size];
        put64(&mut blk, 0, 0x4000_0000);
        put64(&mut blk, 8, 0x20_0000);
        assert_eq!(run(&mut file, &mut mock, cmd, &mut blk), 0);
    }

    // UVM_SET_PREFERRED_LOCATION with CPU UUID succeeds; unknown GPU -> INVALID_DEVICE.
    let mut pref = vec![
        0u8;
        ioctl::route_of(ioctl::UVM_SET_PREFERRED_LOCATION)
            .unwrap()
            .size
    ];
    put64(&mut pref, 0, 0x4000_0000);
    put64(&mut pref, 8, 0x1_0000);
    pref[16..32].copy_from_slice(&CPU_UUID);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_PREFERRED_LOCATION,
            &mut pref
        ),
        0
    );
    pref[16..32].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_PREFERRED_LOCATION,
            &mut pref
        ),
        status::INVALID_DEVICE.0
    );

    // UVM_DISCARD and UVM_MIGRATE to CPU succeed on managed range.
    let mut discard = vec![0u8; 0x20];
    put64(&mut discard, 0, 0x4000_0000);
    put64(&mut discard, 8, 0x1_0000);
    put64(&mut discard, 16, 0);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_DISCARD, &mut discard),
        0
    );

    let mut mig = vec![0u8; 0x50];
    put64(&mut mig, 0, 0x4000_0000);
    put64(&mut mig, 8, 0x1_0000);
    mig[16..32].copy_from_slice(&CPU_UUID);
    assert_eq!(run(&mut file, &mut mock, ioctl::UVM_MIGRATE, &mut mig), 0);
}

#[test]
fn managed_policy_tracking_prefetch_and_range_group_migration() {
    fn run(file: &mut File<32, 4>, mock: &mut Mock, cmd: u32, block: &mut [u8]) -> u32 {
        assert_eq!(
            file.ioctl(&ENV, mock, cmd, block, MmTarget::NotUvm)
                .unwrap(),
            0
        );
        let off = ioctl::route_of(cmd).unwrap().status;
        u32::from_le_bytes(block[off..off + 4].try_into().unwrap())
    }

    let mut mock = Mock::default();
    let mut file = File::<32, 4>::open();
    let mut init = vec![0u8; 0x10];
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &mut init),
        0
    );

    // Register GPU A and its GPU VA space BEFORE mmap (matching libcuda order).
    let mut reg_gpu = vec![0u8; 0x28];
    reg_gpu[..16].copy_from_slice(&UUID_A);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_REGISTER_GPU, &mut reg_gpu),
        0
    );

    let mut reg_va = vec![0u8; 0x20];
    reg_va[..16].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_REGISTER_GPU_VASPACE,
            &mut reg_va
        ),
        0
    );

    // Allocate a semaphore pool for async UVM_MIGRATE semaphore release testing.
    let mut sem = vec![0u8; 0x2420];
    put64(&mut sem, 0, 0x2000_0000);
    put64(&mut sem, 8, 0x1000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ALLOC_SEMAPHORE_POOL,
            &mut sem
        ),
        0
    );

    // mmap creates a 256 KiB managed range [0x4000_0000, 0x4004_0000).
    let vma = Vma {
        start: 0x4000_0000,
        end: 0x4004_0000,
        offset: 0x4000_0000,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(file.mmap(&ENV, &mut mock, &vma).unwrap(), 0);
    let _ = mock.taken();

    // 1. Set preferred location to GPU A on first 128 KiB, CPU on second 128 KiB -> splits range.
    let mut pref = vec![0u8; 0x28];
    put64(&mut pref, 0, 0x4000_0000);
    put64(&mut pref, 8, 0x2_0000);
    pref[16..32].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_PREFERRED_LOCATION,
            &mut pref
        ),
        0
    );
    put64(&mut pref, 0, 0x4002_0000);
    put64(&mut pref, 8, 0x2_0000);
    pref[16..32].copy_from_slice(&CPU_UUID);
    put32(&mut pref, 32, (-1i32) as u32);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_PREFERRED_LOCATION,
            &mut pref
        ),
        0
    );
    let managed: Vec<Range> = file
        .va_space()
        .unwrap()
        .ranges()
        .copied()
        .filter(|r| matches!(r.kind, RangeKind::Managed { .. }))
        .collect();
    assert_eq!(managed.len(), 2);
    for r in &managed {
        let RangeKind::Managed { vma_base, policy } = r.kind else {
            unreachable!()
        };
        assert_eq!(vma_base, 0x4000_0000);
        if r.start == 0x4000_0000 {
            assert_eq!(r.end, 0x4001_ffff);
            assert_eq!(policy.preferred_location, Some(ProcessorId::Gpu(0)));
        } else {
            assert_eq!(r.start, 0x4002_0000);
            assert_eq!(r.end, 0x4003_ffff);
            assert_eq!(policy.preferred_location, Some(ProcessorId::Cpu));
            assert_eq!(policy.preferred_nid, -1);
        }
    }

    // 2. SET_ACCESSED_BY on GPU A eagerly maps GPU PTEs when read duplication is not enabled.
    let mut acc = vec![0u8; 0x28];
    put64(&mut acc, 0, 0x4000_0000);
    put64(&mut acc, 8, 0x2_0000);
    acc[16..32].copy_from_slice(&UUID_A);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_SET_ACCESSED_BY, &mut acc),
        0
    );
    assert_eq!(
        mock.taken(),
        vec!["managed_prefetch_gpu 101 40000000 20000"]
    );

    // 3. Enable read duplication on second half, then SET_ACCESSED_BY -> read dup takes precedence (no eager map).
    let mut rd = vec![0u8; 0x18];
    put64(&mut rd, 0, 0x4002_0000);
    put64(&mut rd, 8, 0x2_0000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ENABLE_READ_DUPLICATION,
            &mut rd
        ),
        0
    );
    put64(&mut acc, 0, 0x4002_0000);
    put64(&mut acc, 8, 0x2_0000);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_SET_ACCESSED_BY, &mut acc),
        0
    );
    assert!(mock.taken().is_empty());

    // 4. Async UVM_MIGRATE to GPU A eagerly populates PTEs and releases semaphore.
    let mut mig = vec![0u8; 0x50];
    put64(&mut mig, 0, 0x4000_0000);
    put64(&mut mig, 8, 0x4_0000);
    mig[16..32].copy_from_slice(&UUID_A);
    put32(&mut mig, 32, 1); // UVM_MIGRATE_FLAG_ASYNC
    put64(&mut mig, 40, 0x2000_0000);
    put32(&mut mig, 48, 0x42);
    assert_eq!(run(&mut file, &mut mock, ioctl::UVM_MIGRATE, &mut mig), 0);
    assert_eq!(
        mock.taken(),
        vec![
            "managed_prefetch_gpu 101 40000000 40000",
            "semaphore_pool_release 20000000 0x42",
        ]
    );

    // 5. Async UVM_MIGRATE to CPU unmaps GPU PTEs and releases semaphore.
    mig[16..32].copy_from_slice(&CPU_UUID);
    put32(&mut mig, 48, 0x43);
    put32(&mut mig, 52, (-1i32) as u32);
    assert_eq!(run(&mut file, &mut mock, ioctl::UVM_MIGRATE, &mut mig), 0);
    assert_eq!(
        mock.taken(),
        vec![
            "managed_unmap_gpu 101 40000000 40000",
            "semaphore_pool_release 20000000 0x43",
        ]
    );

    // 6. UVM_SET_RANGE_GROUP + UVM_MIGRATE_RANGE_GROUP migrates member ranges.
    let mut rg = vec![0u8; 0x10];
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_CREATE_RANGE_GROUP, &mut rg),
        0
    );
    let rg_id = u64::from_le_bytes(rg[0..8].try_into().unwrap());
    let mut set_rg = vec![0u8; 0x20];
    put64(&mut set_rg, 0, rg_id);
    put64(&mut set_rg, 8, 0x4000_0000);
    put64(&mut set_rg, 16, 0x2_0000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_RANGE_GROUP,
            &mut set_rg
        ),
        0
    );
    let mut mig_rg = vec![0u8; 0x20];
    put64(&mut mig_rg, 0, rg_id);
    mig_rg[8..24].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_MIGRATE_RANGE_GROUP,
            &mut mig_rg
        ),
        0
    );
    assert_eq!(
        mock.taken(),
        vec!["managed_prefetch_gpu 101 40000000 20000"]
    );

    // 7. vma_closed removes all split managed sub-ranges for that VMA.
    file.vma_closed(0x4000_0000);
    assert!(file
        .va_space()
        .unwrap()
        .ranges()
        .all(|r| !matches!(r.kind, RangeKind::Managed { .. })));
}

#[test]
fn unregister_gpu_clears_peers_discard_unmaps_and_kernel_file_release_resets_state() {
    fn run(file: &mut File<32, 4>, mock: &mut Mock, cmd: u32, block: &mut [u8]) -> u32 {
        assert_eq!(
            file.ioctl(&ENV, mock, cmd, block, MmTarget::NotUvm)
                .unwrap(),
            0
        );
        let off = ioctl::route_of(cmd).unwrap().status;
        u32::from_le_bytes(block[off..off + 4].try_into().unwrap())
    }

    let mut mock = Mock::default();
    let mut file = File::<32, 4>::open();
    let mut init = vec![0u8; 0x10];
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &mut init),
        0
    );

    // Register GPU A + GPU B and enable peer access between them.
    let mut reg_a = vec![0u8; 0x28];
    reg_a[..16].copy_from_slice(&UUID_A);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_REGISTER_GPU, &mut reg_a),
        0
    );
    let mut reg_b = vec![0u8; 0x28];
    reg_b[..16].copy_from_slice(&UUID_B);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_REGISTER_GPU, &mut reg_b),
        0
    );
    let mut peer = vec![0u8; 0x24];
    peer[..16].copy_from_slice(&UUID_A);
    peer[16..32].copy_from_slice(&UUID_B);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ENABLE_PEER_ACCESS,
            &mut peer
        ),
        0
    );

    // Unregister GPU A and re-register it: stale peer bit must be cleared so re-enable succeeds.
    let mut unreg_a = vec![0u8; 0x14];
    unreg_a[..16].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_UNREGISTER_GPU,
            &mut unreg_a
        ),
        0
    );
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_REGISTER_GPU, &mut reg_a),
        0
    );
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_ENABLE_PEER_ACCESS,
            &mut peer
        ),
        0
    );

    // Register VA space on GPU A, mmap a managed range, and verify UVM_DISCARD_FLAGS_UNMAP unmaps GPU PTEs.
    let mut reg_va = vec![0u8; 0x20];
    reg_va[..16].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_REGISTER_GPU_VASPACE,
            &mut reg_va
        ),
        0
    );
    // Empty VMA (end <= start) must return -EINVAL instead of panicking.
    let empty_vma = Vma {
        start: 0x4000_0000,
        end: 0x4000_0000,
        offset: 0x4000_0000,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(
        file.mmap(&ENV, &mut mock, &empty_vma).unwrap(),
        -ioctl::errno::EINVAL
    );

    let vma = Vma {
        start: 0x4000_0000,
        end: 0x4001_0000,
        offset: 0x4000_0000,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(file.mmap(&ENV, &mut mock, &vma).unwrap(), 0);
    let _ = mock.taken();

    let mut discard = vec![0u8; 0x20];
    put64(&mut discard, 0, 0x4000_0000);
    put64(&mut discard, 8, 0x1_0000);
    put64(&mut discard, 16, 1); // UVM_DISCARD_FLAGS_UNMAP
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_DISCARD, &mut discard),
        0
    );
    assert_eq!(mock.taken(), vec!["managed_unmap_gpu 101 40000000 10000"]);

    // KernelFile::release must reset peer bits, range groups, and tools state for in-place reuse.
    let mut kfile = KernelFile::<16, 4>::new();
    let mut kinit = vec![0u8; 0x10];
    assert_eq!(
        kfile
            .ioctl(
                &ENV,
                &mut mock,
                ioctl::UVM_INITIALIZE,
                &mut kinit,
                false,
                None
            )
            .unwrap(),
        0
    );
    let mut rg = vec![0u8; 0x10];
    assert_eq!(
        kfile
            .ioctl(
                &ENV,
                &mut mock,
                ioctl::UVM_CREATE_RANGE_GROUP,
                &mut rg,
                false,
                None
            )
            .unwrap(),
        0
    );
    let old_rg_id = u64::from_le_bytes(rg[0..8].try_into().unwrap());
    assert_eq!(old_rg_id, 1);
    kfile.release(&mut mock).unwrap();

    // Re-initialize the same KernelFile: range group counter & table must be fresh.
    assert_eq!(
        kfile
            .ioctl(
                &ENV,
                &mut mock,
                ioctl::UVM_INITIALIZE,
                &mut kinit,
                false,
                None
            )
            .unwrap(),
        0
    );
    let mut destroy_old = vec![0u8; 0x10];
    put64(&mut destroy_old, 0, old_rg_id);
    assert_eq!(
        kfile
            .ioctl(
                &ENV,
                &mut mock,
                ioctl::UVM_DESTROY_RANGE_GROUP,
                &mut destroy_old,
                false,
                None
            )
            .unwrap(),
        0
    );
    assert_eq!(
        u32::from_le_bytes(destroy_old[8..12].try_into().unwrap()),
        status::OBJECT_NOT_FOUND.0
    );
}

#[test]
fn set_range_group_matches_580_layout_and_non_migratable_migration() {
    fn run(file: &mut File<32, 4>, mock: &mut Mock, cmd: u32, block: &mut [u8]) -> u32 {
        assert_eq!(
            file.ioctl(&ENV, mock, cmd, block, MmTarget::NotUvm)
                .unwrap(),
            0
        );
        let off = ioctl::route_of(cmd).unwrap().status;
        u32::from_le_bytes(block[off..off + 4].try_into().unwrap())
    }

    let mut mock = Mock::default();
    let mut file = File::<32, 4>::open();
    let mut init = vec![0u8; 0x10];
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &mut init),
        0
    );

    // Register GPU A + VA space and mmap a 256 KiB managed VMA at 0x5000_0000.
    let mut reg = vec![0u8; 0x28];
    reg[0..16].copy_from_slice(&UUID_A);
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_REGISTER_GPU, &mut reg),
        0
    );
    let mut vas = vec![0u8; 0x20];
    vas[0..16].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_REGISTER_GPU_VASPACE,
            &mut vas
        ),
        0
    );
    let vma = Vma {
        start: 0x5000_0000,
        end: 0x5004_0000,
        offset: 0x5000_0000,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(file.mmap(&ENV, &mut mock, &vma).unwrap(), 0);
    let _ = mock.taken();

    // 1. rangeGroupId == 0 (UVM_RANGE_GROUP_ID_NONE) @ +0x00, requestedBase @ +0x08, length @ +0x10.
    let mut set_none = vec![0u8; 0x20];
    put64(&mut set_none, 0, 0);
    put64(&mut set_none, 8, 0x5000_0000);
    put64(&mut set_none, 16, 0x4_0000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_RANGE_GROUP,
            &mut set_none
        ),
        0
    );

    // 2. Create a range group and mark it non-migratable via UVM_PREVENT_MIGRATION_RANGE_GROUPS.
    let mut rg = vec![0u8; 0x10];
    assert_eq!(
        run(&mut file, &mut mock, ioctl::UVM_CREATE_RANGE_GROUP, &mut rg),
        0
    );
    let rg_id = u64::from_le_bytes(rg[0..8].try_into().unwrap());
    let mut prevent = vec![0u8; 0x110];
    put64(&mut prevent, 0, rg_id);
    put64(&mut prevent, 0x100, 1);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_PREVENT_MIGRATION_RANGE_GROUPS,
            &mut prevent
        ),
        0
    );

    // 3. Adding a managed range WITHOUT preferred_location to a non-migratable group fails with
    //    NV_ERR_INVALID_ADDRESS (uvm_range_group.c:336).
    let mut set_rg = vec![0u8; 0x20];
    put64(&mut set_rg, 0, rg_id);
    put64(&mut set_rg, 8, 0x5000_0000);
    put64(&mut set_rg, 16, 0x2_0000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_RANGE_GROUP,
            &mut set_rg
        ),
        status::INVALID_ADDRESS.0
    );

    // 4. Set preferred_location = GPU A on [0x5000_0000, +128 KiB) and CPU on [+128 KiB, +128 KiB).
    let mut pref_gpu = vec![0u8; 0x28];
    put64(&mut pref_gpu, 0, 0x5000_0000);
    put64(&mut pref_gpu, 8, 0x2_0000);
    pref_gpu[16..32].copy_from_slice(&UUID_A);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_PREFERRED_LOCATION,
            &mut pref_gpu
        ),
        0
    );
    let mut pref_cpu = vec![0u8; 0x28];
    put64(&mut pref_cpu, 0, 0x5002_0000);
    put64(&mut pref_cpu, 8, 0x2_0000);
    pref_cpu[16..32].copy_from_slice(&CPU_UUID);
    put32(&mut pref_cpu, 32, u32::MAX);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_PREFERRED_LOCATION,
            &mut pref_cpu
        ),
        0
    );
    mock.taken();

    // 5. Now UVM_SET_RANGE_GROUP on the full 256 KiB succeeds and migrates each sub-range to its
    //    preferred location (GPU prefetch + CPU unmap).
    put64(&mut set_rg, 0, rg_id);
    put64(&mut set_rg, 8, 0x5000_0000);
    put64(&mut set_rg, 16, 0x4_0000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_RANGE_GROUP,
            &mut set_rg
        ),
        0
    );
    assert_eq!(
        mock.taken(),
        vec![
            "managed_prefetch_gpu 101 50000000 20000",
            "managed_unmap_gpu 101 50020000 20000",
        ]
    );
    let rg_at = |file: &File<32, 4>, addr: u64| -> u64 {
        file.va_space()
            .unwrap()
            .ranges()
            .find_map(|r| {
                if r.start <= addr && addr <= r.end {
                    if let RangeKind::Managed { policy, .. } = r.kind {
                        return Some(policy.range_group_id);
                    }
                }
                None
            })
            .unwrap()
    };
    assert_eq!(rg_at(&file, 0x5000_0000), rg_id);
    assert_eq!(rg_at(&file, 0x5002_0000), rg_id);

    // 5b. Re-assigning an interior span to the same non-migratable range group still splits
    //     at the requested boundaries and migrates the interior span.
    put64(&mut set_rg, 0, rg_id);
    put64(&mut set_rg, 8, 0x5000_8000);
    put64(&mut set_rg, 16, 0x1_0000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_RANGE_GROUP,
            &mut set_rg
        ),
        0
    );
    assert_eq!(
        mock.taken(),
        vec!["managed_prefetch_gpu 101 50008000 10000"]
    );
    assert_eq!(rg_at(&file, 0x5000_8000), rg_id);

    // 6. Clearing back to UVM_RANGE_GROUP_ID_NONE (0) detaches the range group.
    put64(&mut set_rg, 0, 0);
    put64(&mut set_rg, 8, 0x5000_0000);
    put64(&mut set_rg, 16, 0x4_0000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_RANGE_GROUP,
            &mut set_rg
        ),
        0
    );
    assert_eq!(rg_at(&file, 0x5000_0000), 0);
    assert_eq!(rg_at(&file, 0x5002_0000), 0);

    // 7. If migrating/unmapping for a non-migratable range group fails (e.g., managed_unmap_gpu
    //    split OOM or managed_prefetch_gpu failure), membership is NOT committed and a retry
    //    succeeds cleanly.
    mock.fail = Some(("managed_unmap_gpu", status::NO_MEMORY));
    put64(&mut set_rg, 0, rg_id);
    put64(&mut set_rg, 8, 0x5002_0000);
    put64(&mut set_rg, 16, 0x2_0000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_RANGE_GROUP,
            &mut set_rg
        ),
        status::NO_MEMORY.0
    );
    assert_eq!(rg_at(&file, 0x5002_0000), 0);

    mock.fail = Some(("managed_prefetch_gpu", status::NO_MEMORY));
    put64(&mut set_rg, 0, rg_id);
    put64(&mut set_rg, 8, 0x5000_0000);
    put64(&mut set_rg, 16, 0x2_0000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_RANGE_GROUP,
            &mut set_rg
        ),
        status::NO_MEMORY.0
    );
    assert_eq!(rg_at(&file, 0x5000_0000), 0);

    mock.fail = None;
    put64(&mut set_rg, 0, rg_id);
    put64(&mut set_rg, 8, 0x5000_0000);
    put64(&mut set_rg, 16, 0x4_0000);
    assert_eq!(
        run(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_RANGE_GROUP,
            &mut set_rg
        ),
        0
    );
    assert_eq!(rg_at(&file, 0x5000_0000), rg_id);
    assert_eq!(rg_at(&file, 0x5002_0000), rg_id);
}

#[test]
fn pascal_system_wide_atomics_succeeds_while_volta_and_maxwell_return_not_supported() {
    let run_uvm = |file: &mut TestFile, backend: &mut Mock, cmd: u32, block: &mut [u8]| -> u32 {
        file.ioctl(&ENV, backend, cmd, block, MmTarget::NotUvm)
            .unwrap();
        let route = ioctl::route_of(cmd).unwrap();
        ioctl::get32(block, route.status)
    };
    for (arch, expected) in [
        (0x130u32, status::OK.0),
        (0x140u32, status::NOT_SUPPORTED.0),
        (0x110u32, status::NOT_SUPPORTED.0),
    ] {
        let mut file = TestFile::open();
        let mut backend = Mock {
            arch,
            ..Mock::default()
        };
        let mut init = [0u8; 16];
        assert_eq!(
            run_uvm(&mut file, &mut backend, ioctl::UVM_INITIALIZE, &mut init),
            0
        );

        let mut reg = [0u8; 0x28];
        reg[0..16].copy_from_slice(&UUID_A);
        assert_eq!(
            run_uvm(&mut file, &mut backend, ioctl::UVM_REGISTER_GPU, &mut reg),
            0
        );

        let mut disable = [0u8; 20];
        disable[0..16].copy_from_slice(&UUID_A);
        assert_eq!(
            run_uvm(
                &mut file,
                &mut backend,
                ioctl::UVM_DISABLE_SYSTEM_WIDE_ATOMICS,
                &mut disable
            ),
            expected,
            "DISABLE_SYSTEM_WIDE_ATOMICS for arch {arch:#x}"
        );

        let mut enable = [0u8; 20];
        enable[0..16].copy_from_slice(&UUID_A);
        assert_eq!(
            run_uvm(
                &mut file,
                &mut backend,
                ioctl::UVM_ENABLE_SYSTEM_WIDE_ATOMICS,
                &mut enable
            ),
            expected,
            "ENABLE_SYSTEM_WIDE_ATOMICS for arch {arch:#x}"
        );

        let mut missing = [0u8; 20];
        missing[0..16].copy_from_slice(&UUID_B);
        assert_eq!(
            run_uvm(
                &mut file,
                &mut backend,
                ioctl::UVM_DISABLE_SYSTEM_WIDE_ATOMICS,
                &mut missing
            ),
            status::INVALID_DEVICE.0
        );
    }
}

#[test]
fn gv11b_dma_bits_and_volta_properties() {
    assert_eq!(GpuProperties::dma_bits_for_arch(0x150), 40);
    assert_eq!(GpuProperties::dma_bits_for_arch(0x140), 47);
    assert_eq!(
        GpuProperties::dma_bits_for_arch((0x15b0_00a2u32 >> 20) & 0x1f0),
        40
    );
    assert_eq!(
        GpuProperties::dma_bits_for_arch((0x1400_00a1u32 >> 20) & 0x1f0),
        47
    );

    let props = GpuProperties::for_arch(0, UUID_A, 0x150);
    assert_eq!(props.va_bits, 49);
    assert_eq!(props.max_channel_va, 1 << 40);
    assert!(props.scoped_atomics_supported);
    assert!(props.replayable_faults_supported);
}

/// GB202 (`NV2080_CTRL_MC_ARCH_INFO` architecture `0x1b0`, implementation 2)
/// reports `mmu_v3::NUM_VA_BITS` and the Blackwell channel limit
/// `1 << NUM_VA_BITS`. Ampere stays on the Volta window.
#[test]
fn blackwell2_uvm_va_matches_the_57_bit_mmu() {
    let gb202 = GpuProperties::for_arch_impl(0, UUID_A, 0x1b0, 2);
    assert_eq!(u32::from(gb202.va_bits), NUM_VA_BITS);
    assert_eq!(gb202.max_channel_va, 1u64 << NUM_VA_BITS);
    // 512M and 256G stay out: this mask admits SKED, and the kernel maps that as 4 KiB PTEs.
    assert_eq!(gb202.page_sizes, 0x1000 | 0x1_0000 | 0x20_0000);
    assert!(gb202.scoped_atomics_supported);
    assert!(gb202.replayable_faults_supported);
    let gb20b = GpuProperties::for_arch_impl(0, UUID_A, 0x1b0, 0xb);
    assert_eq!(gb20b.va_bits, 57);
    assert_eq!(gb20b.max_channel_va, 1 << 57);
    assert_eq!(gb20b.page_sizes, 0x1000 | 0x1_0000 | 0x20_0000);
    let ampere = GpuProperties::for_arch(0, UUID_A, 0x170);
    assert_eq!(ampere.va_bits, 49);
    assert_eq!(ampere.max_channel_va, 1 << 40);
    assert_eq!(ampere.page_sizes, 0x1000 | 0x1_0000 | 0x20_0000);
}

/// 57-bit `can_address` on arch `0x1b0`: the lower half ends at `1 << 56`, and
/// the upper canonical half starts at `0xff00_0000_0000_0000`.
#[test]
fn blackwell2_can_address_follows_the_57_bit_halves() {
    let (mut file, mut mock) = (
        TestFile::open(),
        Mock {
            arch: 0x1b0,
            ..Mock::default()
        },
    );
    assert_eq!(call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0, 0);
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_A).0, 0);
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), 0);
    let default = [attributes(&UUID_A, [0; 5])];
    for (base, expected) in [
        ((1u64 << 56) - 0x1000, 0u32),
        (1u64 << 56, status::OUT_OF_RANGE.0),
        (0xff00_0000_0000_0000, 0),
    ] {
        assert_eq!(
            range(
                &mut file,
                &mut mock,
                ioctl::UVM_CREATE_EXTERNAL_RANGE,
                base,
                0x1000
            ),
            0,
            "{base:x} create"
        );
        assert_eq!(
            map(&mut file, &mut mock, base, 0x1000, &default, 1),
            expected,
            "{base:x}"
        );
    }
}

/// GB202 implementation 2 must not admit a 512 MiB or 256 GiB SKED range.
/// Those lengths used to match `page_sizes` and then became one 4 KiB PTE per page.
#[test]
fn blackwell2_sked_refuses_512m_and_256g_pages() {
    let (mut file, mut mock) = (
        TestFile::open(),
        Mock {
            arch: 0x1b0,
            implementation: 2,
            ..Mock::default()
        },
    );
    assert_eq!(call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0, 0);
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_A).0, 0);
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), 0);
    mock.taken();
    let sked = |file: &mut TestFile, mock: &mut Mock, base: u64, length: u64| {
        call(
            file,
            mock,
            ioctl::UVM_MAP_DYNAMIC_PARALLELISM_REGION,
            &[
                (0, &base.to_le_bytes()),
                (8, &length.to_le_bytes()),
                (0x10, &UUID_A),
            ],
        )
        .0
    };
    for (base, length) in [
        (0x2000_0000u64, 0x2000_0000u64),
        (0x40_0000_0000, 0x40_0000_0000),
    ] {
        assert_eq!(
            sked(&mut file, &mut mock, base, length),
            status::INVALID_ADDRESS.0,
            "{base:x} {length:x}"
        );
    }
    assert!(
        mock.log.iter().all(|line| !line.starts_with("map_sked")),
        "{:?}",
        mock.log
    );
    assert_eq!(sked(&mut file, &mut mock, 0x7f8d_fac0_0000, 0x1000), 0);
    assert_eq!(sked(&mut file, &mut mock, 0x1_0000, 0x1_0000), 0);
    assert_eq!(sked(&mut file, &mut mock, 0x20_0000, 0x20_0000), 0);
    assert_eq!(
        mock.taken(),
        [
            "map_sked 101 7f8dfac00000 1000",
            "map_sked 101 10000 10000",
            "map_sked 101 200000 200000",
        ]
    );
}

/// A replacement in the 57-bit upper half must keep the old mapping when the
/// new object is rejected. Addressability is not that check.
#[test]
fn blackwell2_replacement_keeps_the_map_when_bounds_fail() {
    let (mut file, mut mock) = (
        TestFile::open(),
        Mock {
            arch: 0x1b0,
            implementation: 2,
            ..Mock::default()
        },
    );
    assert_eq!(call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0, 0);
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_A).0, 0);
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), 0);
    let base = 0xff00_0000_0000_0000u64;
    let attrs = [attributes(&UUID_A, [0; 5])];
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            0x1000
        ),
        0
    );
    assert_eq!(map(&mut file, &mut mock, base, 0x1000, &attrs, 1), 0);
    assert_eq!(mock.mapped(0x101), vec![(base, base + 0x1000)]);
    mock.taken();
    mock.fail = Some(("external_alloc_bounds", status::INVALID_ARGUMENT));
    assert_eq!(
        map(&mut file, &mut mock, base, 0x1000, &attrs, 1),
        status::INVALID_ARGUMENT.0
    );
    assert_eq!(mock.mapped(0x101), vec![(base, base + 0x1000)]);
    assert!(
        mock.log
            .iter()
            .all(|line| !line.starts_with("unmap_external")),
        "{:?}",
        mock.log
    );
    mock.fail = None;
    assert_eq!(map(&mut file, &mut mock, base, 0x1000, &attrs, 1), 0);
    assert_eq!(
        mock.taken(),
        [
            "unmap_external 101 ff00000000000000 1000",
            "map_external 101 5c000052 ff00000000000000 1000 0 0",
        ]
    );
}

/// A replacement in the 57-bit upper half must keep the old mapping when the
/// new offset is inside the allocation but not a multiple of 4 KiB. Bounds
/// do not check that. An aligned offset still replaces.
#[test]
fn blackwell2_replacement_keeps_the_map_when_offset_is_unaligned() {
    let (mut file, mut mock) = (
        TestFile::open(),
        Mock {
            arch: 0x1b0,
            implementation: 2,
            ..Mock::default()
        },
    );
    assert_eq!(call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0, 0);
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_A).0, 0);
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), 0);
    let base = 0xff00_0000_0000_0000u64;
    let attrs = [attributes(&UUID_A, [0; 5])];
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            0x1000
        ),
        0
    );
    assert_eq!(map(&mut file, &mut mock, base, 0x1000, &attrs, 1), 0);
    assert_eq!(mock.mapped(0x101), vec![(base, base + 0x1000)]);
    mock.taken();
    assert_eq!(
        map_offset(&mut file, &mut mock, base, 0x1000, 0x800, &attrs, 1),
        status::INVALID_ARGUMENT.0
    );
    assert_eq!(mock.mapped(0x101), vec![(base, base + 0x1000)]);
    assert!(
        mock.log
            .iter()
            .all(|line| !line.starts_with("unmap_external")),
        "{:?}",
        mock.log
    );
    mock.taken();
    assert_eq!(
        map_offset(&mut file, &mut mock, base, 0x1000, 0x1000, &attrs, 1),
        0
    );
    assert_eq!(
        mock.taken(),
        [
            "unmap_external 101 ff00000000000000 1000",
            "map_external 101 5c000052 ff00000000000000 1000 1000 0",
        ]
    );
}

/// `mmu_v3::va_indices_4k` keeps bit 56 alone, so a channel window at `1 << 56`
/// selects the same PTE as the upper canonical half. Registration must refuse
/// that hole before a range or a PTE exists. A lower-half window still maps.
/// `max_channel_va` stays `1 << 57`.
#[test]
fn blackwell2_channel_refuses_the_noncanonical_hole() {
    let hole = 1u64 << 56;
    let upper = 0xff00_0000_0000_0000u64;
    assert_eq!(va_indices_4k(hole), va_indices_4k(upper));
    let (mut file, mut mock) = (
        TestFile::open(),
        Mock {
            arch: 0x1b0,
            implementation: 2,
            ..Mock::default()
        },
    );
    assert_eq!(call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0, 0);
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_A).0, 0);
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), 0);
    let attrs = [attributes(&UUID_A, [0; 5])];
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            upper,
            0x1000
        ),
        0
    );
    assert_eq!(map(&mut file, &mut mock, upper, 0x1000, &attrs, 1), 0);
    mock.channels = vec![(0x60, None, vec![resource(0, 0x1000, 0x1000, 0x1000)])];
    mock.taken();
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x60, hole, 0x1000),
        status::OUT_OF_RANGE.0
    );
    assert!(
        mock.log
            .iter()
            .all(|line| !line.starts_with("map_channel_resource")),
        "{:?}",
        mock.log
    );
    assert_eq!(file.va_space().unwrap().ranges().count(), 1);
    assert_eq!(mock.mapped(0x101), vec![(upper, upper + 0x1000)]);
    mock.taken();
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x60, 0x1_0000, 0x10_0000),
        0
    );
    assert!(mock
        .taken()
        .iter()
        .any(|line| line.starts_with("map_channel_resource")));
}

/// nvidia_rs dma-buf export by GPU address: an external mapping remembers the RM memory object behind it.
#[test]
fn external_object_finds_the_rm_memory_of_a_mapped_range() {
    let (mut file, mut mock) = ready();
    let default = attributes(&UUID_A, [1, 0, 0, 0, 0]);
    let one = core::slice::from_ref(&default);
    assert_eq!(file.external_object(0x2_0000_0000, 0x1000), None);
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x2_0000_0000,
            0x40_0000
        ),
        0
    );
    // a range alone has no memory behind it
    assert_eq!(file.external_object(0x2_0000_0000, 0x1000), None);
    assert_eq!(
        map(&mut file, &mut mock, 0x2_0000_0000, 0x40_0000, one, 1),
        0
    );
    // map() maps hClient 0xc1d00001 / hMemory 0x5c000052 at offset 0
    assert_eq!(
        file.external_object(0x2_0000_0000, 0x40_0000),
        Some((0xc1d0_0001, 0x5c00_0052, 0))
    );
    assert_eq!(
        file.external_object(0x2_0010_0000, 0x10_0000),
        Some((0xc1d0_0001, 0x5c00_0052, 0x10_0000))
    );
    // the last byte of the mapping
    assert_eq!(
        file.external_object(0x2_003f_ffff, 1),
        Some((0xc1d0_0001, 0x5c00_0052, 0x3f_ffff))
    );
    // past the end, outside, empty, overflowing
    assert_eq!(file.external_object(0x2_003f_f000, 0x2000), None);
    assert_eq!(file.external_object(0x1000, 0x1000), None);
    assert_eq!(file.external_object(0x2_0000_0000, 0), None);
    assert_eq!(file.external_object(u64::MAX - 0xfff, 0x2000), None);
}

/// A partial UVM_UNMAP_EXTERNAL splits a mapping (`uvm_ext_gpu_map_split`): each piece keeps the RM memory, and the
/// piece after the hole starts further into it.
#[test]
fn external_object_follows_a_split_mapping() {
    let (mut file, mut mock) = ready();
    let default = attributes(&UUID_A, [1, 0, 0, 0, 0]);
    let one = core::slice::from_ref(&default);
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x2_0000_0000,
            0x40_0000
        ),
        0
    );
    assert_eq!(
        map(&mut file, &mut mock, 0x2_0000_0000, 0x40_0000, one, 1),
        0
    );
    // punch [+1 MiB, +2 MiB) out of the middle
    assert_eq!(
        call(
            &mut file,
            &mut mock,
            ioctl::UVM_UNMAP_EXTERNAL,
            &[
                (0, &0x2_0010_0000u64.to_le_bytes()),
                (8, &0x10_0000u64.to_le_bytes()),
                (0x10, &UUID_A),
            ],
        )
        .0,
        0
    );
    assert_eq!(
        file.external_object(0x2_0000_0000, 0x10_0000),
        Some((0xc1d0_0001, 0x5c00_0052, 0))
    );
    assert_eq!(file.external_object(0x2_0010_0000, 0x1000), None);
    assert_eq!(file.external_object(0x2_000f_f000, 0x2000), None);
    assert_eq!(
        file.external_object(0x2_0020_0000, 0x20_0000),
        Some((0xc1d0_0001, 0x5c00_0052, 0x20_0000))
    );
    assert_eq!(
        file.external_object(0x2_0030_0000, 0x1000),
        Some((0xc1d0_0001, 0x5c00_0052, 0x30_0000))
    );
}

/// Each external mapping holds a reference to its RM memory (the original's
/// duped handle), so freeing the user's handle cannot free memory the GPU still maps. A split
/// takes one more reference; an unmap, a free, a failed map and the GPU VA space teardown drop
/// theirs.
#[test]
fn external_mappings_hold_their_rm_memory() {
    let (mut file, mut mock) = ready();
    let default = attributes(&UUID_A, [1, 0, 0, 0, 0]);
    let one = core::slice::from_ref(&default);
    let (base, size) = (0x2_0000_0000u64, 0x40_0000u64);
    let unmap = |file: &mut TestFile, mock: &mut Mock, at: u64, len: u64| {
        call(
            file,
            mock,
            ioctl::UVM_UNMAP_EXTERNAL,
            &[
                (0, &at.to_le_bytes()),
                (8, &len.to_le_bytes()),
                (0x10, &UUID_A),
            ],
        )
        .0
    };
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            size
        ),
        0
    );
    assert_eq!(map(&mut file, &mut mock, base, size, one, 1), 0);
    assert_eq!(mock.pins.len(), 1);
    // a hole: two pieces, two references
    assert_eq!(unmap(&mut file, &mut mock, base + 0x10_0000, 0x10_0000), 0);
    assert_eq!(mock.pins.len(), 2);
    // a trim keeps the piece and its reference
    assert_eq!(unmap(&mut file, &mut mock, base + 0x20_0000, 0x1000), 0);
    assert_eq!(mock.pins.len(), 2);
    assert_eq!(unmap(&mut file, &mut mock, base, 0x10_0000), 0);
    assert_eq!(mock.pins.len(), 1);
    // a map over the rest replaces it: one reference for the new mapping
    assert_eq!(map(&mut file, &mut mock, base, size, one, 1), 0);
    assert_eq!(mock.pins.len(), 1);
    assert_eq!(range(&mut file, &mut mock, ioctl::UVM_FREE, base, size), 0);
    assert!(mock.pins.is_empty());
    // no reference: the mapping is undone and the map fails
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            size
        ),
        0
    );
    mock.fail = Some(("pin_external", status::INSUFFICIENT_RESOURCES));
    assert_eq!(
        map(&mut file, &mut mock, base, size, one, 1),
        status::INSUFFICIENT_RESOURCES.0
    );
    mock.fail = None;
    assert!(mock.pins.is_empty());
    let token = mock.trees[0].token;
    assert_eq!(mock.mapped(token), vec![]);
    // the GPU VA space teardown drops the references of its mappings
    assert_eq!(map(&mut file, &mut mock, base, size, one, 1), 0);
    assert_eq!(mock.pins.len(), 1);
    assert_eq!(
        call(
            &mut file,
            &mut mock,
            ioctl::UVM_UNREGISTER_GPU_VASPACE,
            &[(0, &UUID_A)]
        )
        .0,
        0
    );
    assert!(mock.pins.is_empty());
}

/// A hole punch takes the tail's reference before it unmaps the hole. When that unmap fails
/// (`Unavailable`), the tail piece is never stored, so its reference must be dropped again.
#[test]
fn failed_hole_punch_unmap_drops_the_tail_pin() {
    let (mut file, mut mock) = ready();
    let default = attributes(&UUID_A, [1, 0, 0, 0, 0]);
    let one = core::slice::from_ref(&default);
    let (base, size) = (0x2_0000_0000u64, 0x40_0000u64);
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            size
        ),
        0
    );
    assert_eq!(map(&mut file, &mut mock, base, size, one, 1), 0);
    assert_eq!(mock.pins.len(), 1);
    let route = ioctl::route_of(ioctl::UVM_UNMAP_EXTERNAL).unwrap();
    let mut block = vec![0u8; route.size];
    put64(&mut block, 0, base + 0x10_0000);
    put64(&mut block, 8, 0x10_0000);
    block[0x10..0x20].copy_from_slice(&UUID_A);
    mock.unavailable = Some("unmap_external");
    let result = file.ioctl(
        &ENV,
        &mut mock,
        ioctl::UVM_UNMAP_EXTERNAL,
        &mut block,
        MmTarget::NotUvm,
    );
    mock.unavailable = None;
    assert!(result.is_err());
    assert_eq!(mock.pins.len(), 1);
}

#[test]
fn kept_gpu_va_space_retains_its_external_memory_pin() {
    let (mut file, mut mock) = ready();
    let base = 0x2_0000_0000;
    let attrs = [attributes(&UUID_A, [0; 5])];
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            PAGE_SIZE
        ),
        0
    );
    assert_eq!(map(&mut file, &mut mock, base, PAGE_SIZE, &attrs, 1), 0);
    let pin = mock.pins[0];
    assert_eq!(
        register_channel(&mut file, &mut mock, &UUID_A, 0x60, 0, 0),
        0
    );
    mock.stop_replies = Some([Err(ETIMEDOUT), Err(ETIMEDOUT)]);
    file.release(&mut mock).unwrap();
    assert_eq!(mock.pins, [pin]);
}

/// The external mappings of `file`, checked: stored by `(gpu, start)` and disjoint on each GPU
/// (`uvm_range_tree_t` order).
fn checked_maps<const R: usize, const C: usize>(file: &File<R, C>) -> Vec<(u8, u64, u64, u64)> {
    let maps = file.va_space().unwrap().external_maps();
    for pair in maps.windows(2) {
        let ((gpu, start, end, _), (next_gpu, next_start, _, _)) = (pair[0], pair[1]);
        assert!((gpu, start) < (next_gpu, next_start), "unsorted: {pair:x?}");
        assert!(gpu != next_gpu || end < next_start, "overlap: {pair:x?}");
    }
    maps
}

fn unmap_external<const R: usize, const C: usize>(
    file: &mut File<R, C>,
    mock: &mut Mock,
    base: u64,
    length: u64,
    uuid: &[u8; 16],
) -> u32 {
    call(
        file,
        mock,
        ioctl::UVM_UNMAP_EXTERNAL,
        &[
            (0, &base.to_le_bytes()),
            (8, &length.to_le_bytes()),
            (0x10, uuid),
        ],
    )
    .0
}

/// The per-open file state is charged to the opener's memory cgroup, so a local user of
/// the 0666 device cannot grow unaccounted kernel memory by opening it many times. The
/// adapter allocates the handle and the file state in `nv_rs_uvm_open` (`uvm_node.c`).
#[test]
fn uvm_open_charges_the_file_state_to_the_openers_memcg() {
    let adapter = include_str!("../../../../kernel-open/nvidia/uvm_node.c");
    assert!(adapter.contains("handle = kzalloc(sizeof(*handle), GFP_KERNEL_ACCOUNT);"));
    assert!(
        adapter.contains("handle->state = kvzalloc(nv_rs_uvm_file_size(), GFP_KERNEL_ACCOUNT);")
    );
}

/// Issue #412: the kernel file holds more than 4,096 external mappings, and still fits the
/// adapter's 4 MiB `kvzalloc` cap (`uvm_node.c` `nv_rs_uvm_open`).
#[test]
fn the_kernel_file_holds_more_than_4096_external_mappings() {
    assert!(core::mem::size_of::<KernelFile<FILE_RANGES, FILE_CHANNELS>>() <= 4 << 20);
    // A file at the kernel capacity is too large for the default test stack.
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| {
            let (mut file, mut mock) = ready_in::<FILE_RANGES, 4>();
            let (base, count) = (0x2_0000_0000u64, 9000u64);
            let attrs = [attributes(&UUID_A, [0; 5])];
            assert_eq!(
                range(
                    &mut file,
                    &mut mock,
                    ioctl::UVM_CREATE_EXTERNAL_RANGE,
                    base,
                    count * PAGE_SIZE
                ),
                0
            );
            for i in 0..count {
                let page = base + i * PAGE_SIZE;
                assert_eq!(
                    map(&mut file, &mut mock, page, PAGE_SIZE, &attrs, 1),
                    0,
                    "map {i}"
                );
                if i % 1024 == 0 {
                    mock.taken();
                }
            }
            assert_eq!(checked_maps(&file).len(), count as usize);
            assert_eq!(
                file.external_object(base + (count - 1) * PAGE_SIZE, PAGE_SIZE),
                Some((0xc1d0_0001, 0x5c00_0052, 0))
            );
            mock.taken();
            assert_eq!(
                range(
                    &mut file,
                    &mut mock,
                    ioctl::UVM_FREE,
                    base,
                    count * PAGE_SIZE
                ),
                0
            );
            assert_eq!(mock.taken().len(), count as usize);
            assert!(checked_maps(&file).is_empty());
        })
        .unwrap()
        .join()
        .unwrap();
}

/// A partial UVM_UNMAP_EXTERNAL across three mappings trims the first, removes the middle
/// one and trims the last (`uvm_ext_gpu_map_split`); GPU B's mapping of the same VA stays.
#[test]
fn a_partial_unmap_trims_and_splits_only_this_gpus_mappings() {
    let (mut file, mut mock) = ready();
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_B).0, 0);
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_B), 0);
    let (a, b) = ([attributes(&UUID_A, [0; 5])], [attributes(&UUID_B, [0; 5])]);
    let base = 0x2_0000_0000u64;
    let page = |n: u64| base + n * PAGE_SIZE;
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            32 * PAGE_SIZE
        ),
        0
    );
    // GPU B first, so its entry is stored before GPU A's would be by insertion order.
    assert_eq!(map(&mut file, &mut mock, base, 12 * PAGE_SIZE, &b, 1), 0);
    for first in [8, 0, 4] {
        assert_eq!(
            map(&mut file, &mut mock, page(first), 4 * PAGE_SIZE, &a, 1),
            0
        );
    }
    mock.taken();
    assert_eq!(
        unmap_external(&mut file, &mut mock, page(2), 8 * PAGE_SIZE, &UUID_A),
        0
    );
    assert_eq!(
        mock.taken(),
        [
            "unmap_external 101 200002000 2000",
            "unmap_external 101 200004000 4000",
            "unmap_external 101 200008000 2000",
        ]
    );
    assert_eq!(
        checked_maps(&file),
        [
            (0, page(0), page(2) - 1, 0),
            (0, page(10), page(12) - 1, 2 * PAGE_SIZE),
            (1, page(0), page(12) - 1, 0),
        ]
    );
    // A hole inside one mapping splits it in two.
    assert_eq!(
        unmap_external(&mut file, &mut mock, page(4), PAGE_SIZE, &UUID_B),
        0
    );
    assert_eq!(mock.taken(), ["unmap_external 102 200004000 1000"]);
    assert_eq!(
        checked_maps(&file),
        [
            (0, page(0), page(2) - 1, 0),
            (0, page(10), page(12) - 1, 2 * PAGE_SIZE),
            (1, page(0), page(4) - 1, 0),
            (1, page(5), page(12) - 1, 5 * PAGE_SIZE),
        ]
    );
    // Freeing the range unmaps everything that is left.
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, base, 32 * PAGE_SIZE),
        0
    );
    assert_eq!(mock.taken().len(), 4);
    assert!(checked_maps(&file).is_empty());
}

/// On split OOM during a partial unmap or overlapping external map, `NO_MEMORY` propagates
/// through `Backend::unmap_external` and the ioctl status path while existing translations
/// and `ExternalMap` bookkeeping remain untouched.
#[test]
fn partial_unmap_split_oom_returns_no_memory_and_keeps_bookkeeping() {
    let (mut file, mut mock) = ready();
    let attrs = [attributes(&UUID_A, [0; 5])];
    let base = 0x2_0000_0000u64;
    let map_len = 512 * PAGE_SIZE; // 2 MiB
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            map_len
        ),
        0
    );
    assert_eq!(map(&mut file, &mut mock, base, map_len, &attrs, 1), 0);
    mock.taken();

    mock.fail = Some(("unmap_external", status::NO_MEMORY));
    for (unmap_base, unmap_len) in [
        (base + 5 * PAGE_SIZE, PAGE_SIZE),       // hole in middle
        (base + map_len - PAGE_SIZE, PAGE_SIZE), // trim right tail
        (base, PAGE_SIZE),                       // trim left head
    ] {
        assert_eq!(
            unmap_external(&mut file, &mut mock, unmap_base, unmap_len, &UUID_A),
            status::NO_MEMORY.0
        );
        assert_eq!(checked_maps(&file), [(0, base, base + map_len - 1, 0)]);
        assert_eq!(mock.mapped(0x101), [(base, base + map_len)]);
    }

    // Overlapping map_external_allocation also propagates NO_MEMORY without falsely claiming
    // bookkeeping table exhaustion.
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            base + 5 * PAGE_SIZE,
            PAGE_SIZE,
            &attrs,
            1
        ),
        status::NO_MEMORY.0
    );
    assert!(!mock.taken().iter().any(|msg| msg.contains("table full")));
    assert_eq!(checked_maps(&file), [(0, base, base + map_len - 1, 0)]);
    assert_eq!(mock.mapped(0x101), [(base, base + map_len)]);

    // Once allocation succeeds again, the partial unmap splits the bookkeeping cleanly.
    mock.fail = None;
    assert_eq!(
        unmap_external(
            &mut file,
            &mut mock,
            base + 5 * PAGE_SIZE,
            PAGE_SIZE,
            &UUID_A
        ),
        0
    );
    assert_eq!(
        checked_maps(&file),
        [
            (0, base, base + 5 * PAGE_SIZE - 1, 0),
            (0, base + 6 * PAGE_SIZE, base + map_len - 1, 6 * PAGE_SIZE),
        ]
    );
}

/// An external replacement spanning multiple existing mappings prepares all boundary splits
/// before unmapping any earlier mapping, so a later split OOM leaves all old mappings intact.
#[test]
fn external_replacement_spanning_multiple_maps_split_oom_preserves_all_old_maps() {
    let (mut file, mut mock) = ready();
    let attrs = [attributes(&UUID_A, [0; 5])];
    let base = 0x2_0000_0000u64;
    let page_2m = 512 * PAGE_SIZE;
    let total = 4 * page_2m;
    let first_end = base + page_2m - 1;
    let second_base = base + page_2m;
    let third_base = base + 2 * page_2m;
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            total
        ),
        0
    );
    assert_eq!(map(&mut file, &mut mock, base, page_2m, &attrs, 1), 0);
    assert_eq!(
        map(&mut file, &mut mock, second_base, page_2m, &attrs, 1),
        0
    );
    assert_eq!(map(&mut file, &mut mock, third_base, page_2m, &attrs, 1), 0);
    mock.taken();

    // Replacement overlaps the tail of the 1st, all of the 2nd, and the head of the 3rd mapping.
    let rep_base = base + PAGE_SIZE;
    let rep_len = 2 * page_2m;
    // Inject split OOM on the 3rd (tail) mapping: earlier mappings must NOT be unmapped/dropped.
    mock.fail = Some((
        "prepare_unmap_external_split 101 200400000 1000",
        status::NO_MEMORY,
    ));
    assert_eq!(
        map(&mut file, &mut mock, rep_base, rep_len, &attrs, 1),
        status::NO_MEMORY.0
    );
    assert_eq!(
        checked_maps(&file),
        [
            (0, base, first_end, 0),
            (0, second_base, third_base - 1, 0),
            (0, third_base, third_base + page_2m - 1, 0),
        ]
    );
    assert_eq!(
        mock.mapped(0x101),
        [
            (base, second_base),
            (second_base, third_base),
            (third_base, third_base + page_2m),
        ]
    );
    assert!(!mock
        .taken()
        .iter()
        .any(|msg| msg.starts_with("unmap_external")));

    // Once split succeeds, the spanning replacement installs cleanly.
    mock.fail = None;
    assert_eq!(map(&mut file, &mut mock, rep_base, rep_len, &attrs, 1), 0);
    assert_eq!(
        checked_maps(&file),
        [
            (0, base, rep_base - 1, 0),
            (0, rep_base, rep_base + rep_len - 1, 0),
            (0, rep_base + rep_len, third_base + page_2m - 1, PAGE_SIZE),
        ]
    );

    // Replacing a whole mapping when small-table preflight OOMs must keep the old mapping intact.
    mock.taken();
    mock.fail = Some(("prepare_external_replace_tables", status::NO_MEMORY));
    assert_eq!(
        map(&mut file, &mut mock, rep_base, rep_len, &attrs, 1),
        status::NO_MEMORY.0
    );
    assert_eq!(
        checked_maps(&file),
        [
            (0, base, rep_base - 1, 0),
            (0, rep_base, rep_base + rep_len - 1, 0),
            (0, rep_base + rep_len, third_base + page_2m - 1, PAGE_SIZE),
        ]
    );
    assert!(!mock
        .taken()
        .iter()
        .any(|msg| msg.starts_with("unmap_external")));
}

/// Neighbours that end at `base - 1` or start at `end + 1` are not touched, a one-page
/// overlap at either end trims, and a request outside the external range at either end is
/// refused.
#[test]
fn external_map_overlap_and_refusal_at_both_ends() {
    let (mut file, mut mock) = ready();
    let a = [attributes(&UUID_A, [0; 5])];
    let base = 0x2_0000_0000u64;
    let page = |n: u64| base + n * PAGE_SIZE;
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            16 * PAGE_SIZE
        ),
        0
    );
    for first in [0, 8, 4] {
        assert_eq!(
            map(&mut file, &mut mock, page(first), 4 * PAGE_SIZE, &a, 1),
            0
        );
    }
    mock.taken();
    // Remapping [4, 8) exactly replaces only that mapping.
    assert_eq!(map(&mut file, &mut mock, page(4), 4 * PAGE_SIZE, &a, 1), 0);
    assert_eq!(
        mock.taken(),
        [
            "unmap_external 101 200004000 4000",
            "map_external 101 5c000052 200004000 4000 0 0",
        ]
    );
    // [3, 9) overlaps one page of each neighbour.
    assert_eq!(map(&mut file, &mut mock, page(3), 6 * PAGE_SIZE, &a, 1), 0);
    assert_eq!(
        mock.taken(),
        [
            "unmap_external 101 200003000 1000",
            "unmap_external 101 200004000 4000",
            "unmap_external 101 200008000 1000",
            "map_external 101 5c000052 200003000 6000 0 0",
        ]
    );
    assert_eq!(
        checked_maps(&file),
        [
            (0, page(0), page(3) - 1, 0),
            (0, page(3), page(9) - 1, 0),
            (0, page(9), page(12) - 1, PAGE_SIZE),
        ]
    );
    // Outside the external range at the low end, at the high end, and past it.
    for (first, pages) in [(-1i64, 2u64), (15, 2), (16, 1)] {
        let start = base.wrapping_add_signed(first * PAGE_SIZE as i64);
        assert_eq!(
            map(&mut file, &mut mock, start, pages * PAGE_SIZE, &a, 1),
            ADDRESS
        );
        assert_eq!(
            unmap_external(&mut file, &mut mock, start, pages * PAGE_SIZE, &UUID_A),
            ADDRESS
        );
    }
    assert!(mock.taken().is_empty());
    assert_eq!(checked_maps(&file).len(), 3);
}

/// Issue #412: a map or unmap examines O(log n) stored mappings, not every slot.
#[test]
fn an_external_map_examines_logarithmically_many_entries() {
    let (mut file, mut mock) = ready_in::<1024, 4>();
    let a = [attributes(&UUID_A, [0; 5])];
    let base = 0x2_0000_0000u64;
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            1024 * PAGE_SIZE
        ),
        0
    );
    // 1000 single pages in a scrambled order (7 is coprime to 1000).
    for k in 0..1000u64 {
        let page = base + (k * 7 % 1000) * PAGE_SIZE;
        assert_eq!(map(&mut file, &mut mock, page, PAGE_SIZE, &a, 1), 0);
    }
    mock.taken();
    // Two binary searches of 1000 entries take at most 2 * 11 probes; allow a few more.
    let bound = 2 * 11 + 4;
    MAP_PROBES.with(|probes| probes.set(0));
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            base + 1010 * PAGE_SIZE,
            PAGE_SIZE,
            &a,
            1
        ),
        0
    );
    let probes = MAP_PROBES.with(|probes| probes.replace(0));
    assert!(probes <= bound, "map examined {probes} entries");
    assert_eq!(
        unmap_external(
            &mut file,
            &mut mock,
            base + 500 * PAGE_SIZE,
            PAGE_SIZE,
            &UUID_A
        ),
        0
    );
    let probes = MAP_PROBES.with(|probes| probes.replace(0));
    assert!(probes <= bound, "unmap examined {probes} entries");
    assert_eq!(checked_maps(&file).len(), 1000);
}

/// The ranges of `file` as `(start, end)`, checked: stored by start and disjoint
/// (`uvm_range_tree_t` order).
fn checked_ranges<const R: usize, const C: usize>(file: &File<R, C>) -> Vec<(u64, u64)> {
    let ranges: Vec<(u64, u64)> = file
        .va_space()
        .unwrap()
        .ranges()
        .map(|range| (range.start, range.end))
        .collect();
    for pair in ranges.windows(2) {
        assert!(pair[0].1 < pair[1].0, "unsorted or overlapping: {pair:x?}");
    }
    ranges
}

/// Issue #412: range create, lookup and free use a binary search, not a walk over all R slots.
#[test]
fn a_range_request_examines_logarithmically_many_entries() {
    let (mut file, mut mock) = ready_in::<1024, 4>();
    let a = [attributes(&UUID_A, [0; 5])];
    let base = 0x2_0000_0000u64;
    // 1000 single-page ranges in a scrambled order (7 is coprime to 1000).
    for k in 0..1000u64 {
        let page = base + (k * 7 % 1000) * PAGE_SIZE;
        assert_eq!(
            range(
                &mut file,
                &mut mock,
                ioctl::UVM_CREATE_EXTERNAL_RANGE,
                page,
                PAGE_SIZE
            ),
            0
        );
    }
    assert_eq!(checked_ranges(&file).len(), 1000);
    // One binary search of 1001 entries takes at most 11 probes; allow a few more.
    let bound = 11 + 4;
    let page = base + 500 * PAGE_SIZE + 0x10_0000_0000;
    RANGE_PROBES.with(|probes| probes.set(0));
    let create = range(
        &mut file,
        &mut mock,
        ioctl::UVM_CREATE_EXTERNAL_RANGE,
        page,
        PAGE_SIZE,
    );
    let probes = RANGE_PROBES.with(|probes| probes.replace(0));
    assert_eq!(create, 0);
    assert!(probes <= bound, "create examined {probes} entries");
    assert_eq!(map(&mut file, &mut mock, page, PAGE_SIZE, &a, 1), 0);
    let probes = RANGE_PROBES.with(|probes| probes.replace(0));
    assert!(probes <= bound, "map examined {probes} entries");
    let middle = base + 500 * PAGE_SIZE;
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, middle, PAGE_SIZE),
        0
    );
    let probes = RANGE_PROBES.with(|probes| probes.replace(0));
    assert!(probes <= bound, "free examined {probes} entries");
    let ranges = checked_ranges(&file);
    assert_eq!(ranges.len(), 1000);
    assert!(!ranges.contains(&(middle, middle + PAGE_SIZE - 1)));
    assert_eq!(ranges.last(), Some(&(page, page + PAGE_SIZE - 1)));
}

/// A managed split puts each piece in address order between its neighbours, and closing the
/// VMA drops every piece of it.
#[test]
fn ranges_stay_sorted_through_a_managed_split_and_vma_close() {
    let (mut file, mut mock) = ready_in::<32, 4>();
    for base in [0x4010_0000u64, 0x3000_0000] {
        assert_eq!(
            range(
                &mut file,
                &mut mock,
                ioctl::UVM_CREATE_EXTERNAL_RANGE,
                base,
                PAGE_SIZE
            ),
            0
        );
    }
    let vma = Vma {
        start: 0x4000_0000,
        end: 0x4004_0000,
        offset: 0x4000_0000,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(file.mmap(&ENV, &mut mock, &vma), Ok(0));
    // A preferred location on the middle 64 KiB splits the managed range in three.
    let (result, _) = call(
        &mut file,
        &mut mock,
        ioctl::UVM_SET_PREFERRED_LOCATION,
        &[
            (0, &0x4001_0000u64.to_le_bytes()),
            (8, &0x1_0000u64.to_le_bytes()),
            (16, &UUID_A),
        ],
    );
    assert_eq!(result, 0);
    assert_eq!(
        checked_ranges(&file),
        [
            (0x3000_0000, 0x3000_0fff),
            (0x4000_0000, 0x4000_ffff),
            (0x4001_0000, 0x4001_ffff),
            (0x4002_0000, 0x4003_ffff),
            (0x4010_0000, 0x4010_0fff),
        ]
    );
    file.vma_closed(0x4000_0000);
    assert_eq!(
        checked_ranges(&file),
        [(0x3000_0000, 0x3000_0fff), (0x4010_0000, 0x4010_0fff)]
    );
}

#[test]
fn eager_uvm_kernel_pages_have_a_request_cap_and_a_host_budget() {
    const G: u64 = 1 << 30;
    let budget = 64 * G; // half of a 128 GiB host
                         // ordinary pools and managed ranges fit
    assert!(eager_pages_admit(0, 0x1000, budget));
    assert!(eager_pages_admit(G, EAGER_MAX_BYTES, budget));
    // path 1: one 64 GiB UVM_ALLOC_SEMAPHORE_POOL
    assert!(
        !eager_pages_admit(0, 64 * G, budget),
        "64 GiB pool admitted"
    );
    assert!(
        !eager_pages_admit(0, EAGER_MAX_BYTES + 0x1000, budget),
        "request cap"
    );
    // path 2: many 256 MiB mmaps; the live total stops at the budget
    assert!(eager_pages_admit(
        budget - EAGER_MAX_BYTES,
        EAGER_MAX_BYTES,
        budget
    ));
    assert!(
        !eager_pages_admit(budget - EAGER_MAX_BYTES + 0x1000, EAGER_MAX_BYTES, budget),
        "budget"
    );
    assert!(
        !eager_pages_admit(u64::MAX - 0x1000, 0x2000, u64::MAX),
        "overflow"
    );
}

#[test]
fn uvm_api_range_type_check_matches_stock_580() {
    let (mut file, mut mock) = ready();
    // Misaligned / empty / overflow -> Invalid.
    assert_eq!(
        file.va_space()
            .unwrap()
            .uvm_api_range_type_check(0x1000_0001, 0x1000, false),
        ApiRangeType::Invalid
    );
    assert_eq!(
        file.va_space()
            .unwrap()
            .uvm_api_range_type_check(0x1000_0000, 0, false),
        ApiRangeType::Invalid
    );
    assert_eq!(
        file.va_space()
            .unwrap()
            .uvm_api_range_type_check(u64::MAX - 0xfff, 0x2000, false),
        ApiRangeType::Invalid
    );

    // Unmapped span: Invalid without ATS, Ats when ats_enabled=true.
    assert_eq!(
        file.va_space()
            .unwrap()
            .uvm_api_range_type_check(0x5000_0000, 0x2000, false),
        ApiRangeType::Invalid
    );
    assert_eq!(
        file.va_space()
            .unwrap()
            .uvm_api_range_type_check(0x5000_0000, 0x2000, true),
        ApiRangeType::Ats
    );

    // Managed range -> Managed.
    let vma = Vma {
        start: 0x5000_0000,
        end: 0x5000_2000,
        offset: 0x5000_0000,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(file.mmap(&ENV, &mut mock, &vma), Ok(0));
    assert_eq!(
        file.va_space()
            .unwrap()
            .uvm_api_range_type_check(0x5000_0000, 0x2000, false),
        ApiRangeType::Managed
    );
    // Extending past the managed range into a gap -> Invalid (even with ATS enabled).
    assert_eq!(
        file.va_space()
            .unwrap()
            .uvm_api_range_type_check(0x5000_0000, 0x3000, true),
        ApiRangeType::Invalid
    );

    // External range -> Invalid (never Managed or Ats).
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x6000_0000,
            0x2000
        ),
        0
    );
    assert_eq!(
        file.va_space()
            .unwrap()
            .uvm_api_range_type_check(0x6000_0000, 0x2000, true),
        ApiRangeType::Invalid
    );
}

/// One request under the 615.71.09 interface (routes of `ioctl::route_in(R615)`).
fn call_615(
    file: &mut TestFile,
    mock: &mut Mock,
    command: u32,
    fill: &[(usize, &[u8])],
) -> (u32, Vec<u8>) {
    use crate::rmapi::abi::{self, Abi};
    abi::set_thread_override(Some(Abi::Gmc));
    let route = ioctl::route_in(Abi::Gmc, command).unwrap();
    let mut block = vec![0u8; route.size];
    put32(&mut block, route.status, 0xdead_beef);
    for (offset, bytes) in fill {
        block[*offset..*offset + bytes.len()].copy_from_slice(bytes);
    }
    let returned = file.ioctl(&ENV, mock, command, &mut block, MmTarget::NotUvm);
    abi::set_thread_override(None);
    assert_eq!(returned.unwrap(), 0);
    (ioctl::get32(&block, route.status), block)
}

#[test]
fn routes_615() {
    use crate::rmapi::abi::Abi;
    let free = ioctl::route_in(Abi::Gmc, ioctl::UVM_FREE).unwrap();
    assert_eq!((free.size, free.status), (0x10, 0x8));
    let unreg = ioctl::route_in(Abi::Gmc, ioctl::UVM_UNREGISTER_CHANNEL).unwrap();
    assert_eq!((unreg.size, unreg.status), (0xc, 0x8));
    // unchanged commands keep the 580 route; the 580 interface is untouched
    assert_eq!(
        ioctl::route_in(Abi::Gmc, ioctl::UVM_REGISTER_CHANNEL),
        ioctl::route_of(ioctl::UVM_REGISTER_CHANNEL)
    );
    assert_eq!(
        ioctl::route_in(Abi::R580, ioctl::UVM_FREE),
        ioctl::route_of(ioctl::UVM_FREE)
    );
    // range groups and the rest 615 dropped are unknown there (the hand-checked list of the 615 port; the
    // generated profile must carry exactly these)
    const REMOVED_615: [u32; 12] = [
        0x09, 0x0b, 0x12, 0x13, 0x17, 0x18, 0x1f, 0x28, 0x29, 0x35, 0x36, 0x37,
    ];
    assert_eq!(crate::profile::current().uvm.removed, &REMOVED_615[..]);
    for command in REMOVED_615 {
        assert!(ioctl::route_in(Abi::Gmc, command).is_none(), "{command:#x}");
        assert!(
            ioctl::route_in(Abi::R580, command).is_some(),
            "{command:#x}"
        );
    }
    assert!(ioctl::route_in(Abi::R580, 0x51).is_none());
    assert!(ioctl::route_in(Abi::Gmc, 0x51).is_some());
}

#[test]
fn uvm_free_615_takes_the_base_only() {
    // 615 uvm_free(va_space, base): no range check of its own, the range must start at base, all of it goes
    let (mut file, mut mock) = ready();
    let create = ioctl::UVM_CREATE_EXTERNAL_RANGE;
    assert_eq!(range(&mut file, &mut mock, create, 0x20_0000, 0x40_0000), 0);
    let base = |b: u64| b.to_le_bytes();
    for wrong in [0x30_0000u64, 0x80_0000, 0x1001, 0] {
        assert_eq!(
            call_615(&mut file, &mut mock, ioctl::UVM_FREE, &[(0, &base(wrong))]).0,
            ADDRESS,
            "{wrong:x}"
        );
    }
    assert_eq!(
        call_615(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            &[(0, &base(0x20_0000))]
        )
        .0,
        0
    );
    assert_eq!(
        call_615(
            &mut file,
            &mut mock,
            ioctl::UVM_FREE,
            &[(0, &base(0x20_0000))]
        )
        .0,
        ADDRESS
    );
    // the whole range is gone
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_VALIDATE_VA_RANGE,
            0x20_0000,
            0x40_0000
        ),
        ADDRESS
    );
}

#[test]
fn uvm_unregister_channel_615_unregisters_a_registered_channel() {
    // registered through the unchanged UVM_REGISTER_CHANNEL (client 0xc1d0_0001, channel 0x60), unregistered
    // with the 615 block: swapped or constant handles would answer INVALID_CHANNEL
    let (mut file, mut mock) = ready();
    mock.channels = vec![(0x60, None, vec![resource(0, 0x1000, 0x2345, 0x1000)])];
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0x60,
            0x2_0560_0000,
            0x10_0000
        ),
        0
    );
    mock.taken();
    let unregister = |file: &mut TestFile, mock: &mut Mock| {
        call_615(
            file,
            mock,
            ioctl::UVM_UNREGISTER_CHANNEL,
            &[
                (0, &0xc1d0_0001u32.to_le_bytes()),
                (4, &0x60u32.to_le_bytes()),
            ],
        )
        .0
    };
    assert_eq!(unregister(&mut file, &mut mock), 0);
    let log = mock.taken();
    assert_eq!(log.first().map(String::as_str), Some("stop_channel 9060"));
    assert_eq!(log.last().map(String::as_str), Some("release_channel 9060"));
    // the channel is gone
    assert_eq!(unregister(&mut file, &mut mock), status::INVALID_CHANNEL.0);
}

#[test]
fn uvm_unregister_channel_615_reads_handles_at_zero() {
    // an unknown channel: INVALID_CHANNEL whichever layout; under 615 the handles are at +0 / +4
    let (mut file, mut mock) = ready();
    let (st, block) = call_615(
        &mut file,
        &mut mock,
        ioctl::UVM_UNREGISTER_CHANNEL,
        &[
            (0, &0xc1d0_0001u32.to_le_bytes()),
            (4, &0xbeef_0001u32.to_le_bytes()),
        ],
    );
    assert_eq!(st, status::INVALID_CHANNEL.0);
    assert_eq!(block.len(), 12);
    // the session/counter/event-queue commands are routed at their 615 sizes and not ported
    for command in [0x0a, 0x0c, 0x0d, 0x0e, 0x0f, 0x10, 0x11, 0x51, 0x52] {
        assert_eq!(
            call_615(&mut file, &mut mock, command, &[]).0,
            status::NOT_SUPPORTED.0,
            "{command:#x}"
        );
    }
}

#[test]
fn r620_userspace_on_r580_abi_uses_16_byte_uvm_free() {
    // Per-file UVM_FREE layout isolation (#849): an R620-negotiated file uses the 16-byte
    // layout (base-only free, rmStatus at +0x08) while a concurrent R580 file on the same
    // driver state keeps the 24-byte layout (exact (base, length) match, rmStatus at +0x10).
    let route_r620 = ioctl::route_for_file(true, ioctl::UVM_FREE).unwrap();
    assert_eq!((route_r620.size, route_r620.status), (0x10, 0x08));
    let route_r580 = ioctl::route_for_file(false, ioctl::UVM_FREE).unwrap();
    assert_eq!((route_r580.size, route_r580.status), (0x18, 0x10));

    let (mut r620_file, mut mock_r620) = ready();
    r620_file.set_r615_uvm_free(true);
    let (mut r580_file, mut mock_r580) = ready();
    assert!(!r580_file.r615_uvm_free());

    let base = 0x7f89_c040_0000u64;
    assert_eq!(
        range(
            &mut r620_file,
            &mut mock_r620,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            0x20_0000
        ),
        0
    );
    assert_eq!(
        range(
            &mut r580_file,
            &mut mock_r580,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            0x20_0000
        ),
        0
    );

    // R620 file frees the whole range via 16-byte UVM_FREE_PARAMS (base only).
    let mut block_16 = [0u8; 0x10];
    ioctl::put64(&mut block_16, 0, base);
    let rc = r620_file
        .ioctl(
            &ENV,
            &mut mock_r620,
            ioctl::UVM_FREE,
            &mut block_16,
            MmTarget::NotUvm,
        )
        .unwrap();
    assert_eq!(rc, 0);
    assert_eq!(ioctl::get32(&block_16, 8), 0);
    assert_eq!(
        range(
            &mut r620_file,
            &mut mock_r620,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            0x20_0000
        ),
        0
    );

    // Concurrent R580 file still requires the 24-byte layout and exact (base, length) match.
    let mut block_24_bad = [0u8; 0x18];
    ioctl::put64(&mut block_24_bad, 0, base);
    ioctl::put64(&mut block_24_bad, 8, 0x10_0000);
    assert_eq!(
        r580_file
            .ioctl(
                &ENV,
                &mut mock_r580,
                ioctl::UVM_FREE,
                &mut block_24_bad,
                MmTarget::NotUvm,
            )
            .unwrap(),
        0
    );
    assert_eq!(ioctl::get32(&block_24_bad, 0x10), status::INVALID_ADDRESS.0);

    let mut block_24_ok = [0u8; 0x18];
    ioctl::put64(&mut block_24_ok, 0, base);
    ioctl::put64(&mut block_24_ok, 8, 0x20_0000);
    assert_eq!(
        r580_file
            .ioctl(
                &ENV,
                &mut mock_r580,
                ioctl::UVM_FREE,
                &mut block_24_ok,
                MmTarget::NotUvm,
            )
            .unwrap(),
        0
    );
    assert_eq!(ioctl::get32(&block_24_ok, 0x10), 0);
}

#[test]
fn r620_userspace_on_r580_abi_uses_12_byte_uvm_unregister_channel() {
    let route_r620 = ioctl::route_for_file(true, ioctl::UVM_UNREGISTER_CHANNEL).unwrap();
    assert_eq!((route_r620.size, route_r620.status), (0x0c, 0x08));
    let route_r580 = ioctl::route_for_file(false, ioctl::UVM_UNREGISTER_CHANNEL).unwrap();
    assert_eq!((route_r580.size, route_r580.status), (0x1c, 0x18));

    let (mut r620_file, mut mock) = ready();
    r620_file.set_r615_uvm_free(true);
    mock.channels = vec![(0x60, None, vec![resource(0, 0x1000, 0x2345, 0x1000)])];
    assert_eq!(
        register_channel(
            &mut r620_file,
            &mut mock,
            &UUID_A,
            0x60,
            0x2_0560_0000,
            0x10_0000
        ),
        0
    );
    mock.taken();

    let mut block_12 = [0u8; 0x0c];
    ioctl::put32(&mut block_12, 0, 0xc1d0_0001);
    ioctl::put32(&mut block_12, 4, 0x60);
    assert_eq!(
        r620_file
            .ioctl(
                &ENV,
                &mut mock,
                ioctl::UVM_UNREGISTER_CHANNEL,
                &mut block_12,
                MmTarget::NotUvm,
            )
            .unwrap(),
        0
    );
    assert_eq!(ioctl::get32(&block_12, 8), 0);
    let log = mock.taken();
    assert_eq!(log.first().map(String::as_str), Some("stop_channel 9060"));
    assert_eq!(log.last().map(String::as_str), Some("release_channel 9060"));
}

/// `UVM_INITIALIZE` on the kernel's file type; returns rmStatus.
fn kernel_initialize<const R: usize, const C: usize>(
    file: &mut KernelFile<R, C>,
    mock: &mut Mock,
    flags: u64,
) -> u32 {
    let mut block = [0u8; 0x10];
    put64(&mut block, 0, flags);
    put32(&mut block, 8, 0xdead_beef);
    let returned = file.ioctl(&ENV, mock, ioctl::UVM_INITIALIZE, &mut block, false, None);
    assert_eq!(returned, Ok(0));
    ioctl::get32(&block, 8)
}

/// `UVM_INITIALIZE` on the host model's file type; returns rmStatus.
fn initialize(file: &mut TestFile, mock: &mut Mock, flags: u64) -> u32 {
    call(
        file,
        mock,
        ioctl::UVM_INITIALIZE,
        &[(0, &flags.to_le_bytes())],
    )
    .0
}

#[test]
fn init_flags_mask_follows_the_negotiated_rm_major() {
    // UVM_INIT_FLAGS_MASK per stock release: 0x3 in 580.178.04 (uvm_types.h:69-71) and in
    // 590.44.01, 595.112.07 and 595.112.13 (uvm_types.h:62-64); 0x7 in 610.43.02, 615.71.09,
    // 620.70.06 and 620.73.04 (uvm_types.h:63-69). No major known: the 580.178.04 mask.
    for major in [None, Some(580), Some(590), Some(595)] {
        assert_eq!(
            ioctl::init_flags_mask_for_rm_major(major),
            ioctl::INIT_FLAGS_MASK,
            "{major:?}"
        );
    }
    for major in [Some(610), Some(615), Some(620)] {
        assert_eq!(
            ioctl::init_flags_mask_for_rm_major(major),
            ioctl::INIT_FLAGS_MASK_R610,
            "{major:?}"
        );
    }
}

#[test]
fn r610_kernel_file_takes_the_r610_init_flags_mask() {
    // 610.43.02 and 620.73.04 uvm_types.h:68-69 add UVM_INIT_FLAGS_DISABLE_PAGEABLE_ACCESS (0x4)
    // and widen UVM_INIT_FLAGS_MASK to 0x7. uvm_va_space_create refuses other bits with
    // NV_ERR_INVALID_ARGUMENT (620.73.04 uvm_va_space.c:253-256).
    let mut mock = Mock::default();
    for major in [610, 615, 620] {
        for flags in [0x4u64, 0x7] {
            let mut file = KernelFile::<16, 4>::new();
            file.set_r615_uvm_free(true);
            file.latch_init_flags_mask(Some(major));
            assert_eq!(
                kernel_initialize(&mut file, &mut mock, flags),
                0,
                "{major} {flags:#x}"
            );
            assert!(file.is_va_space());
            // uvm_api_initialize on the VA space (uvm.c:978): the flags were kept as passed.
            assert_eq!(kernel_initialize(&mut file, &mut mock, flags), 0);
            assert_eq!(kernel_initialize(&mut file, &mut mock, flags & 3), ARGUMENT);
        }
        let mut file = KernelFile::<16, 4>::new();
        file.set_r615_uvm_free(true);
        file.latch_init_flags_mask(Some(major));
        assert_eq!(kernel_initialize(&mut file, &mut mock, 0x8), ARGUMENT);
        assert!(!file.is_va_space());
    }
    // A file opened without a negotiated major keeps 580.178.04's mask.
    let mut r580_file = KernelFile::<16, 4>::new();
    assert_eq!(r580_file.init_flags_mask(), ioctl::INIT_FLAGS_MASK);
    assert_eq!(kernel_initialize(&mut r580_file, &mut mock, 0x4), ARGUMENT);
    assert!(!r580_file.is_va_space());
    assert_eq!(kernel_initialize(&mut r580_file, &mut mock, 0x3), 0);
}

#[test]
fn r610_file_takes_the_r610_init_flags_mask() {
    // The host model: the mask latched before UVM_INITIALIZE is checked and moves into the VA space.
    let mut mock = Mock::default();
    for flags in [0x4u64, 0x7] {
        let mut file = TestFile::open();
        file.set_r615_uvm_free(true);
        file.latch_init_flags_mask(Some(620));
        assert_eq!(initialize(&mut file, &mut mock, flags), 0, "{flags:#x}");
        assert!(file.va_space().is_some() && file.r615_uvm_free());
        assert_eq!(file.init_flags_mask(), ioctl::INIT_FLAGS_MASK_R610);
        assert_eq!(initialize(&mut file, &mut mock, flags), 0);
        assert_eq!(initialize(&mut file, &mut mock, flags & 3), ARGUMENT);
    }
    let mut file = TestFile::open();
    file.latch_init_flags_mask(Some(610));
    assert_eq!(initialize(&mut file, &mut mock, 0x8), ARGUMENT);
    assert!(file.va_space().is_none());
    assert_eq!(file.init_flags_mask(), ioctl::INIT_FLAGS_MASK_R610);
    let mut r580_file = TestFile::open();
    assert_eq!(initialize(&mut r580_file, &mut mock, 0x4), ARGUMENT);
    assert!(r580_file.va_space().is_none());
}

#[test]
fn r595_layout_latched_file_refuses_disable_pageable_access() {
    // 590.44.01, 595.112.07 and 595.112.13 uvm_types.h:62-64 keep UVM_INIT_FLAGS_MASK at 0x3 and
    // have no DISABLE_PAGEABLE_ACCESS; 595.112.07 uvm_va_space.c:191 refuses other bits. Yet
    // nv_rs_uvm_file_init sets the UVM_FREE/UVM_UNREGISTER_CHANNEL layout latch for every
    // negotiated major >= 590, so that latch alone must not widen the mask.
    let mut mock = Mock::default();
    let mut kernel_file = KernelFile::<16, 4>::new();
    kernel_file.set_r615_uvm_free(true);
    assert_eq!(
        kernel_initialize(&mut kernel_file, &mut mock, 0x4),
        ARGUMENT
    );
    assert!(!kernel_file.is_va_space());
    assert_eq!(kernel_initialize(&mut kernel_file, &mut mock, 0x3), 0);
    let mut file = TestFile::open();
    file.set_r615_uvm_free(true);
    assert_eq!(initialize(&mut file, &mut mock, 0x4), ARGUMENT);
    assert!(file.va_space().is_none());
    assert_eq!(initialize(&mut file, &mut mock, 0x3), 0);
    // The same with the mask latched from the R590/R595 majors, as nv_rs_uvm_file_init does.
    for major in [590, 595] {
        let mut kernel_file = KernelFile::<16, 4>::new();
        kernel_file.set_r615_uvm_free(true);
        kernel_file.latch_init_flags_mask(Some(major));
        assert_eq!(
            kernel_initialize(&mut kernel_file, &mut mock, 0x4),
            ARGUMENT,
            "{major}"
        );
        assert!(!kernel_file.is_va_space());
        let mut file = TestFile::open();
        file.set_r615_uvm_free(true);
        file.latch_init_flags_mask(Some(major));
        assert_eq!(initialize(&mut file, &mut mock, 0x4), ARGUMENT, "{major}");
        assert!(file.va_space().is_none() && file.r615_uvm_free());
    }
}

#[test]
fn r610_disable_pageable_access_turns_pageable_mem_access_off() {
    // 620.73.04 uvm_va_space.c:198-199: the flag leaves pageable.access_enabled false, which
    // UVM_PAGEABLE_MEM_ACCESS (uvm.c:1007) and UVM_PAGEABLE_MEM_ACCESS_ON_GPU (uvm_gpu.c:4241)
    // report. MM_ENV is a system with an mm association and pageable access (ATS or HMM).
    let mut mock = Mock::default();
    for (flags, expected) in [(0u64, 1u8), (0x4, 0)] {
        let mut file = TestFile::open();
        file.set_r615_uvm_free(true);
        file.latch_init_flags_mask(Some(620));
        let fill = flags.to_le_bytes();
        let init = call_in(
            &MM_ENV,
            &mut file,
            &mut mock,
            ioctl::UVM_INITIALIZE,
            &[(0, &fill)],
        );
        assert_eq!(init.0, 0, "{flags:#x}");
        let (result, block) = call_in(
            &MM_ENV,
            &mut file,
            &mut mock,
            ioctl::UVM_PAGEABLE_MEM_ACCESS,
            &[(0, &[0xff; 4])],
        );
        assert_eq!((result, block[0]), (0, expected), "{flags:#x}");
        assert_eq!(register_gpu(&mut file, &mut mock, &UUID_A).0, 0);
        let (result, block) = call_in(
            &MM_ENV,
            &mut file,
            &mut mock,
            ioctl::UVM_PAGEABLE_MEM_ACCESS_ON_GPU,
            &[(0, &UUID_A), (16, &[0xff])],
        );
        assert_eq!((result, block[16]), (0, expected), "{flags:#x}");
    }
}

/// `KernelFile::mmap` uses the same VMA rules as `File::mmap`; only the
/// "is this a VA space" check differs.
#[test]
fn kernel_file_mmap_uses_the_shared_vma_rules() {
    let mut file = KernelFile::<64, 40>::new();
    let mut mock = Mock::default();
    let vma = Vma {
        start: 0x7e00_0000_0000,
        end: 0x7e00_0010_0000,
        offset: 0x7e00_0000_0000,
        shared_rw: true,
        same_mm: true,
    };
    // Before UVM_INITIALIZE: -EBADFD.
    assert_eq!(file.mmap(&ENV, &mut mock, &vma), Ok(-77));
    let mut init = vec![0u8; 0x10];
    assert_eq!(
        file.ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_INITIALIZE,
            &mut init,
            false,
            None
        )
        .unwrap(),
        0
    );
    assert_eq!(file.mmap(&ENV, &mut mock, &vma), Ok(0));
    // The range is managed now: a second mapping is -EADDRINUSE.
    assert_eq!(file.mmap(&ENV, &mut mock, &vma), Ok(-98));
    // Same shared rules as File::mmap.
    assert_eq!(
        file.mmap(&ENV, &mut mock, &Vma { offset: 0, ..vma }),
        Ok(-22)
    );
    assert_eq!(
        file.mmap(
            &MM_ENV,
            &mut mock,
            &Vma {
                same_mm: false,
                ..vma
            }
        ),
        Ok(-95)
    );
}

#[test]
fn failed_map_external_rollback_stops_channels_and_quarantines_va_space() {
    let mut file = TestFile::open();
    let timeout = NvStatus(0x65);
    let uuid = [7u8; 16];
    let mut mock = Mock {
        known: vec![uuid],
        rollback_pending: true,
        ..Mock::default()
    };
    assert_eq!(call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0, 0);
    assert_eq!(register_gpu(&mut file, &mut mock, &uuid).0, 0);
    assert_eq!(register_va_space(&mut file, &mut mock, &uuid), 0);
    assert_eq!(
        register_channel(&mut file, &mut mock, &uuid, 0xc56f_0001, 0x10_0000, 0x1000),
        0
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x20_0000,
            0x1_0000
        ),
        0
    );
    let _ = mock.taken();
    mock.fail = Some(("map_external", timeout));
    let st = map(
        &mut file,
        &mut mock,
        0x20_0000,
        0x1_0000,
        &[attributes(&uuid, [1, 1, 0, 0, 0])],
        1,
    );
    assert_eq!(st, timeout.0);
    let log = mock.taken();
    let stop_idx = log
        .iter()
        .position(|e| e.starts_with("stop_channel "))
        .expect("stop_channel logged");
    let quarantine_positions: Vec<_> = log
        .iter()
        .enumerate()
        .filter(|(_, e)| e.starts_with("quarantine_va_space "))
        .collect();
    assert_eq!(quarantine_positions.len(), 1);
    assert_eq!(quarantine_positions[0].1, "quarantine_va_space 101 true");
    assert!(stop_idx < quarantine_positions[0].0);

    // When channel stop is confirmed but UNSET is unconfirmed, VaSpace must hold_gpu_va_space
    // after quarantine while preserving the original map failure status.
    mock.unconfirmed_quarantine_unset = true;
    let _ = mock.taken();
    let st_unconfirmed_unset = map(
        &mut file,
        &mut mock,
        0x20_0000,
        0x1_0000,
        &[attributes(&uuid, [1, 1, 0, 0, 0])],
        1,
    );
    assert_eq!(st_unconfirmed_unset, timeout.0);
    let log_unset = mock.taken();
    let stop_idx = log_unset
        .iter()
        .position(|e| e.starts_with("stop_channel "))
        .expect("stop_channel logged");
    let quarantine_positions: Vec<_> = log_unset
        .iter()
        .enumerate()
        .filter(|(_, e)| e.starts_with("quarantine_va_space "))
        .collect();
    assert_eq!(quarantine_positions.len(), 1);
    assert_eq!(quarantine_positions[0].1, "quarantine_va_space 101 true");
    let hold_idx = log_unset
        .iter()
        .position(|e| e == "hold_gpu_va_space 101")
        .expect("hold_gpu_va_space logged");
    assert!(stop_idx < quarantine_positions[0].0);
    assert!(quarantine_positions[0].0 < hold_idx);
    mock.unconfirmed_quarantine_unset = false;

    // When channel stop is unconfirmed, quarantine must not unbind the PDB and must hold_gpu_va_space.
    mock.stop_replies = Some([Err(-5), Err(-5)]);
    let _ = mock.taken();
    let st2 = map(
        &mut file,
        &mut mock,
        0x20_0000,
        0x1_0000,
        &[attributes(&uuid, [1, 1, 0, 0, 0])],
        1,
    );
    assert_eq!(st2, timeout.0);
    let log2 = mock.taken();
    let stop_idx2 = log2
        .iter()
        .position(|e| e.starts_with("stop_channel "))
        .expect("stop_channel logged");
    let hold_idx2 = log2
        .iter()
        .position(|e| e == "hold_gpu_va_space 101")
        .expect("hold_gpu_va_space logged");
    let quarantine_positions2: Vec<_> = log2
        .iter()
        .enumerate()
        .filter(|(_, e)| e.starts_with("quarantine_va_space "))
        .collect();
    assert_eq!(quarantine_positions2.len(), 1);
    assert_eq!(quarantine_positions2[0].1, "quarantine_va_space 101 false");
    assert!(stop_idx2 < hold_idx2);
    assert!(hold_idx2 < quarantine_positions2[0].0);
}

#[test]
fn multi_gpu_unconfirmed_unmap_rollback_quarantines_gpu_and_preserves_map_error() {
    let mut file = TestFile::open();
    let timeout = NvStatus(0x65);
    let mut mock = Mock {
        known: vec![UUID_A, UUID_B],
        ..Mock::default()
    };
    assert_eq!(call(&mut file, &mut mock, ioctl::UVM_INITIALIZE, &[]).0, 0);
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_A).0, 0);
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_B).0, 0);
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_A), 0);
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_B), 0);
    assert_eq!(
        register_channel(
            &mut file,
            &mut mock,
            &UUID_A,
            0xc56f_0001,
            0x10_0000,
            0x1000
        ),
        0
    );
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            0x20_0000,
            0x1_0000
        ),
        0
    );
    let _ = mock.taken();
    // Multi-GPU map: succeeds on UUID_A (token 101), fails on UUID_B (token 102) with NO_MEMORY,
    // then rollback unmap_external on 101 returns TIMEOUT -> preserves NO_MEMORY and quarantines 101.
    mock.fail_map_token = Some((0x102, status::NO_MEMORY));
    mock.fail = Some(("unmap_external", timeout));
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            0x20_0000,
            0x1_0000,
            &[
                attributes(&UUID_A, [1, 1, 0, 0, 0]),
                attributes(&UUID_B, [1, 1, 0, 0, 0])
            ],
            2,
        ),
        status::NO_MEMORY.0
    );
    let log_multi = mock.taken();
    let unmap_multi_idx = log_multi
        .iter()
        .position(|e| e.starts_with("unmap_external 101 "))
        .expect("unwind unmap_external on GPU A");
    let stop_multi_idx = log_multi
        .iter()
        .position(|e| e.starts_with("stop_channel "))
        .expect("stop_channel on GPU A");
    let q_multi_idx = log_multi
        .iter()
        .position(|e| e == "quarantine_va_space 101 true")
        .expect("quarantine on GPU A");
    assert!(unmap_multi_idx < stop_multi_idx);
    assert!(stop_multi_idx < q_multi_idx);
    mock.fail_map_token = None;
    mock.fail = None;

    assert_eq!(
        map(
            &mut file,
            &mut mock,
            0x20_0000,
            0x1_0000,
            &[attributes(&UUID_A, [1, 1, 0, 0, 0])],
            1,
        ),
        0
    );
    let _ = mock.taken();
    mock.fail = Some(("unmap_external", timeout));
    assert_eq!(
        unmap_external(&mut file, &mut mock, 0x20_0000, 0x1_0000, &UUID_A),
        timeout.0
    );
    let log = mock.taken();
    let unmap_idx = log
        .iter()
        .position(|e| e.starts_with("unmap_external 101 "))
        .expect("unmap_external logged");
    let stop_idx = log
        .iter()
        .position(|e| e.starts_with("stop_channel "))
        .expect("stop_channel logged");
    let q_idx = log
        .iter()
        .position(|e| e == "quarantine_va_space 101 true")
        .expect("quarantine logged");
    assert!(unmap_idx < stop_idx);
    assert!(stop_idx < q_idx);

    // Also verify UVM_FREE invokes quarantine when unmap_external is unconfirmed.
    mock.fail = None;
    assert_eq!(
        map(
            &mut file,
            &mut mock,
            0x20_0000,
            0x1_0000,
            &[attributes(&UUID_A, [1, 1, 0, 0, 0])],
            1,
        ),
        0
    );
    let _ = mock.taken();
    mock.fail = Some(("unmap_external", timeout));
    assert_eq!(
        range(&mut file, &mut mock, ioctl::UVM_FREE, 0x20_0000, 0x1_0000),
        0
    );
    let log_free = mock.taken();
    assert!(log_free.iter().any(|e| e == "quarantine_va_space 101 true"));
}

/// An external mapping whose TLB invalidate is unconfirmed keeps its reference to the memory:
/// the GPU may still translate to it, so the frames must not return to the allocator. A
/// confirmed unmap drops the reference.
#[test]
fn an_unconfirmed_unmap_keeps_the_external_mapping_pinned() {
    let (mut file, mut mock) = ready();
    let timeout = NvStatus(0x65);
    let default = attributes(&UUID_A, [1, 0, 0, 0, 0]);
    let one = core::slice::from_ref(&default);
    let (base, size) = (0x2_0000_0000u64, 0x40_0000u64);
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            size
        ),
        0
    );
    assert_eq!(map(&mut file, &mut mock, base, size, one, 1), 0);
    assert_eq!(mock.pins.len(), 1);
    mock.fail = Some(("unmap_external", timeout));
    assert_eq!(range(&mut file, &mut mock, ioctl::UVM_FREE, base, size), 0);
    mock.fail = None;
    assert_eq!(
        mock.pins.len(),
        1,
        "an unconfirmed invalidate dropped the pin"
    );
    // A confirmed unmap of a new mapping drops its reference.
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            size
        ),
        0
    );
    assert_eq!(map(&mut file, &mut mock, base, size, one, 1), 0);
    assert_eq!(mock.pins.len(), 2);
    assert_eq!(range(&mut file, &mut mock, ioctl::UVM_FREE, base, size), 0);
    assert_eq!(mock.pins.len(), 1);
}

mod policy_tests {
    use super::*;

    #[derive(Default)]
    struct PolicySpy {
        changes: Vec<(u64, u64, ManagedPolicy)>,
        prefetches: Vec<(u64, u64)>,
    }

    impl Backend for PolicySpy {
        fn retain_gpu(
            &mut self,
            _uuid: &[u8; 16],
            _rm: &RmUserObject,
        ) -> Result<Result<GpuProperties, NvStatus>, Unavailable> {
            Ok(Ok(GpuProperties {
                id: 0,
                uuid: UUID_A,
                numa_enabled: false,
                numa_node_id: -1,
                va_bits: 49,
                max_channel_va: 1u64 << 48,
                plc_supported: false,
                page_sizes: 0x20_1000,
                scoped_atomics_supported: true,
                replayable_faults_supported: true,
            }))
        }
        fn release_gpu(&mut self, _gpu: u8) -> Result<(), Unavailable> {
            Ok(())
        }
        fn create_gpu_va_space(
            &mut self,
            _gpu: u8,
            _rm: &RmUserObject,
        ) -> Result<Result<CreatedGpuVaSpace, NvStatus>, Unavailable> {
            Ok(Ok(CreatedGpuVaSpace::New(1)))
        }
        fn set_page_directory(&mut self, _gpu_va_space: u64) -> Result<NvStatus, Unavailable> {
            Ok(status::OK)
        }
        fn destroy_gpu_va_space(&mut self, _gpu_va_space: u64) -> Result<(), Unavailable> {
            Ok(())
        }
        fn hold_gpu_va_space(&mut self, _gpu_va_space: u64) -> Result<(), Unavailable> {
            Ok(())
        }
        fn keep_gpu_va_space(&mut self, _gpu_va_space: u64) -> Result<(), Unavailable> {
            Ok(())
        }
        fn map_external(
            &mut self,
            _gpu_va_space: u64,
            _memory: &RmUserObject,
            _base: u64,
            _length: u64,
            _offset: u64,
            _attributes: &MappingAttributes,
        ) -> Result<NvStatus, Unavailable> {
            Ok(status::OK)
        }
        fn unmap_external(
            &mut self,
            _gpu_va_space: u64,
            _base: u64,
            _length: u64,
        ) -> Result<NvStatus, Unavailable> {
            Ok(status::OK)
        }
        fn pin_external(
            &mut self,
            _client: u32,
            _object: u32,
        ) -> Result<Result<u32, NvStatus>, Unavailable> {
            Ok(Ok(1))
        }
        fn unpin_external(&mut self, _pin: u32) -> Result<(), Unavailable> {
            Ok(())
        }
        fn retain_channel(
            &mut self,
            _gpu_va_space: u64,
            _channel: &RmUserObject,
        ) -> Result<Result<ChannelInfo, NvStatus>, Unavailable> {
            Err(Unavailable("unused"))
        }
        fn map_channel_resource(
            &mut self,
            _gpu_va_space: u64,
            _resource: &ChannelResource,
            _va: u64,
        ) -> Result<NvStatus, Unavailable> {
            Ok(status::OK)
        }
        fn unmap_channel_resource(
            &mut self,
            _gpu_va_space: u64,
            _va: u64,
            _size: u64,
        ) -> Result<(), Unavailable> {
            Ok(())
        }
        fn bind_channel(
            &mut self,
            _channel: u64,
            _bindings: &[(u32, u64)],
        ) -> Result<NvStatus, Unavailable> {
            Ok(status::OK)
        }
        fn stop_channel(
            &mut self,
            _channel: u64,
            _immediate: bool,
        ) -> Result<ChannelStop, Unavailable> {
            Ok(ChannelStop::Stopped)
        }
        fn release_channel(&mut self, _channel: u64) -> Result<(), Unavailable> {
            Ok(())
        }
        fn semaphore_pool_alloc(
            &mut self,
            _base: u64,
            _length: u64,
        ) -> Result<NvStatus, Unavailable> {
            Ok(status::OK)
        }
        fn semaphore_pool_map_kernel(
            &mut self,
            _base: u64,
            _gpu: u8,
        ) -> Result<NvStatus, Unavailable> {
            Ok(status::OK)
        }
        fn semaphore_pool_map_user(
            &mut self,
            _base: u64,
            _gpu_va_space: u64,
            _protection: Protection,
            _cacheable: bool,
        ) -> Result<NvStatus, Unavailable> {
            Ok(status::OK)
        }
        fn semaphore_pool_unmap_user(
            &mut self,
            _base: u64,
            _gpu_va_space: u64,
        ) -> Result<(), Unavailable> {
            Ok(())
        }
        fn semaphore_pool_map_cpu(&mut self, _base: u64) -> Result<NvStatus, Unavailable> {
            Ok(status::OK)
        }
        fn semaphore_pool_free(&mut self, _base: u64) -> Result<NvStatus, Unavailable> {
            Ok(status::OK)
        }
        fn map_sked_reflected(
            &mut self,
            _gpu_va_space: u64,
            _base: u64,
            _length: u64,
        ) -> Result<NvStatus, Unavailable> {
            Ok(status::OK)
        }
        fn unmap_sked_reflected(
            &mut self,
            _gpu_va_space: u64,
            _base: u64,
            _length: u64,
        ) -> Result<(), Unavailable> {
            Ok(())
        }
        fn managed_prefetch_gpu(
            &mut self,
            _gpu_va_space: u64,
            base: u64,
            length: u64,
        ) -> Result<NvStatus, Unavailable> {
            self.prefetches.push((base, length));
            Ok(status::OK)
        }
        fn managed_policy_changed(&mut self, base: u64, length: u64, policy: &ManagedPolicy) {
            self.changes.push((base, length, *policy));
        }
    }

    fn run_policy_ioctl(
        file: &mut File<16, 4>,
        spy: &mut PolicySpy,
        cmd: u32,
        block: &mut [u8],
    ) -> u32 {
        assert_eq!(
            file.ioctl(&ENV, spy, cmd, block, MmTarget::NotUvm).unwrap(),
            0
        );
        let off = ioctl::route_of(cmd).unwrap().status;
        u32::from_le_bytes(block[off..off + 4].try_into().unwrap())
    }

    #[test]
    fn noop_policy_ioctls_skip_backend_notification_while_real_transitions_notify() {
        let mut spy = PolicySpy::default();
        let mut file = File::<16, 4>::open();

        let mut init = vec![0u8; 0x10];
        assert_eq!(
            run_policy_ioctl(&mut file, &mut spy, ioctl::UVM_INITIALIZE, &mut init),
            0
        );

        let mut reg_gpu = vec![0u8; 0x28];
        reg_gpu[..16].copy_from_slice(&UUID_A);
        assert_eq!(
            run_policy_ioctl(&mut file, &mut spy, ioctl::UVM_REGISTER_GPU, &mut reg_gpu),
            0
        );

        let mut reg_va = vec![0u8; 0x20];
        reg_va[..16].copy_from_slice(&UUID_A);
        assert_eq!(
            run_policy_ioctl(
                &mut file,
                &mut spy,
                ioctl::UVM_REGISTER_GPU_VASPACE,
                &mut reg_va
            ),
            0
        );

        // Create three separate managed ranges; middle range [0x2_0000_0000, +128K) is tested.
        for base in [0x1_0000_0000u64, 0x2_0000_0000, 0x3_0000_0000] {
            let vma = Vma {
                start: base,
                end: base + 0x2_0000,
                offset: base,
                shared_rw: true,
                same_mm: true,
            };
            assert_eq!(file.mmap(&ENV, &mut spy, &vma).unwrap(), 0);
        }
        spy.changes.clear();

        let base = 0x2_0000_0000u64;
        let len = 0x2_0000u64;

        // 1. UVM_UNSET_PREFERRED_LOCATION (0x2b) on default range is a no-op -> 0 notifications.
        let mut unset_pref = vec![0u8; 0x18];
        put64(&mut unset_pref, 0, base);
        put64(&mut unset_pref, 8, len);
        assert_eq!(
            run_policy_ioctl(
                &mut file,
                &mut spy,
                ioctl::UVM_UNSET_PREFERRED_LOCATION,
                &mut unset_pref
            ),
            0
        );
        assert!(spy.changes.is_empty());

        // 2. UVM_UNSET_ACCESSED_BY (0x2f) for GPU/CPU when bit is clear is a no-op -> 0 notifications.
        let mut accessed = vec![0u8; 0x28];
        put64(&mut accessed, 0, base);
        put64(&mut accessed, 8, len);
        accessed[16..32].copy_from_slice(&UUID_A);
        assert_eq!(
            run_policy_ioctl(
                &mut file,
                &mut spy,
                ioctl::UVM_UNSET_ACCESSED_BY,
                &mut accessed
            ),
            0
        );
        assert!(spy.changes.is_empty());
        assert!(spy.prefetches.is_empty());

        // 3. UVM_DISABLE_READ_DUPLICATION (0x2d): Unset -> Disabled notifies once; repeat is a no-op!
        let mut read_dup = vec![0u8; 0x18];
        put64(&mut read_dup, 0, base);
        put64(&mut read_dup, 8, len);
        assert_eq!(
            run_policy_ioctl(
                &mut file,
                &mut spy,
                ioctl::UVM_DISABLE_READ_DUPLICATION,
                &mut read_dup
            ),
            0
        );
        assert_eq!(spy.changes.len(), 1);
        assert_eq!(spy.changes[0].0, base);
        assert_eq!(spy.changes[0].1, len);
        assert_eq!(
            spy.changes[0].2.read_duplication,
            ReadDuplicationPolicy::Disabled
        );

        spy.changes.clear();
        assert_eq!(
            run_policy_ioctl(
                &mut file,
                &mut spy,
                ioctl::UVM_DISABLE_READ_DUPLICATION,
                &mut read_dup
            ),
            0
        );
        assert!(spy.changes.is_empty());

        // Enable (Disabled -> Enabled) notifies once; repeat Enable is a no-op.
        assert_eq!(
            run_policy_ioctl(
                &mut file,
                &mut spy,
                ioctl::UVM_ENABLE_READ_DUPLICATION,
                &mut read_dup
            ),
            0
        );
        assert_eq!(spy.changes.len(), 1);
        assert_eq!(
            spy.changes[0].2.read_duplication,
            ReadDuplicationPolicy::Enabled
        );
        spy.changes.clear();
        assert_eq!(
            run_policy_ioctl(
                &mut file,
                &mut spy,
                ioctl::UVM_ENABLE_READ_DUPLICATION,
                &mut read_dup
            ),
            0
        );
        assert!(spy.changes.is_empty());

        // 4. Real 0x2a -> 0x2b transition on sub-range [+0, +64K) notifies once per transition, then no-op.
        let mut set_pref = vec![0u8; 0x28];
        put64(&mut set_pref, 0, base);
        put64(&mut set_pref, 8, 0x1_0000);
        set_pref[16..32].copy_from_slice(&UUID_A);
        put32(&mut set_pref, 32, (-1i32) as u32);
        assert_eq!(
            run_policy_ioctl(
                &mut file,
                &mut spy,
                ioctl::UVM_SET_PREFERRED_LOCATION,
                &mut set_pref
            ),
            0
        );
        assert_eq!(spy.changes.len(), 1);
        assert_eq!(spy.changes[0].0, base);
        assert_eq!(spy.changes[0].1, 0x1_0000);
        assert_eq!(
            spy.changes[0].2.preferred_location,
            Some(ProcessorId::Gpu(0))
        );
        spy.changes.clear();

        // Repeat identical 0x2a -> no notification.
        assert_eq!(
            run_policy_ioctl(
                &mut file,
                &mut spy,
                ioctl::UVM_SET_PREFERRED_LOCATION,
                &mut set_pref
            ),
            0
        );
        assert!(spy.changes.is_empty());

        // Unset over whole 128K -> only the 64K sub-range with preferred_location=Some notifies!
        assert_eq!(
            run_policy_ioctl(
                &mut file,
                &mut spy,
                ioctl::UVM_UNSET_PREFERRED_LOCATION,
                &mut unset_pref
            ),
            0
        );
        assert_eq!(spy.changes.len(), 1);
        assert_eq!(spy.changes[0].0, base);
        assert_eq!(spy.changes[0].1, 0x1_0000);
        assert_eq!(spy.changes[0].2.preferred_location, None);
        assert_eq!(spy.changes[0].2.preferred_nid, -1);

        // 5. Real 0x2e -> 0x2f transition on whole 128K (two split 64K sub-ranges) notifies once per change.
        spy.changes.clear();
        assert_eq!(
            run_policy_ioctl(
                &mut file,
                &mut spy,
                ioctl::UVM_SET_ACCESSED_BY,
                &mut accessed
            ),
            0
        );
        let accessed_state: Vec<(u64, u64, bool)> = spy
            .changes
            .iter()
            .map(|(start, len, p)| (*start, *len, p.is_accessed_by(ProcessorId::Gpu(0))))
            .collect();
        assert_eq!(
            accessed_state,
            vec![(base, 0x1_0000, true), (base + 0x1_0000, 0x1_0000, true)]
        );
        spy.changes.clear();
        assert_eq!(
            run_policy_ioctl(
                &mut file,
                &mut spy,
                ioctl::UVM_UNSET_ACCESSED_BY,
                &mut accessed
            ),
            0
        );
        let cleared_state: Vec<(u64, u64, bool)> = spy
            .changes
            .iter()
            .map(|(start, len, p)| (*start, *len, p.is_accessed_by(ProcessorId::Gpu(0))))
            .collect();
        assert_eq!(
            cleared_state,
            vec![(base, 0x1_0000, false), (base + 0x1_0000, 0x1_0000, false)]
        );
        spy.changes.clear();
        assert_eq!(
            run_policy_ioctl(
                &mut file,
                &mut spy,
                ioctl::UVM_UNSET_ACCESSED_BY,
                &mut accessed
            ),
            0
        );
        assert!(spy.changes.is_empty());

        // 6. Repeat 4 KiB UVM_SET_ACCESSED_BY inside a larger already-accessed range (read_duplication
        // Disabled or Unset) must NOT prefetch/remap the enclosing range past the requested `end`.
        let mut disable_dup = vec![0u8; 0x18];
        put64(&mut disable_dup, 0, base);
        put64(&mut disable_dup, 8, len);
        assert_eq!(
            run_policy_ioctl(
                &mut file,
                &mut spy,
                ioctl::UVM_DISABLE_READ_DUPLICATION,
                &mut disable_dup
            ),
            0
        );
        spy.prefetches.clear();
        assert_eq!(
            run_policy_ioctl(
                &mut file,
                &mut spy,
                ioctl::UVM_SET_ACCESSED_BY,
                &mut accessed
            ),
            0
        );
        assert_eq!(spy.prefetches.len(), 2);
        spy.prefetches.clear();
        spy.changes.clear();

        // Now repeat SET_ACCESSED_BY for only the first 4 KiB of the 64 KiB sub-range [base, base + 0x1_0000).
        let mut accessed_4k = vec![0u8; 0x28];
        put64(&mut accessed_4k, 0, base);
        put64(&mut accessed_4k, 8, PAGE_SIZE);
        accessed_4k[16..32].copy_from_slice(&UUID_A);
        assert_eq!(
            run_policy_ioctl(
                &mut file,
                &mut spy,
                ioctl::UVM_SET_ACCESSED_BY,
                &mut accessed_4k
            ),
            0
        );
        assert!(spy.changes.is_empty());
        assert!(spy.prefetches.is_empty());
    }
}

fn run_uvm_ioctl<const R: usize, const C: usize>(
    file: &mut File<R, C>,
    mock: &mut Mock,
    cmd: u32,
    block: &mut [u8],
) -> u32 {
    assert_eq!(
        file.ioctl(&ENV, mock, cmd, block, MmTarget::NotUvm)
            .unwrap(),
        0
    );
    let off = ioctl::route_of(cmd).unwrap().status;
    u32::from_le_bytes(block[off..off + 4].try_into().unwrap())
}

/// Multi-GPU `UVM_DISCARD` with `UVM_DISCARD_FLAGS_UNMAP=1` (and CPU-preferred non-migratable
/// `UVM_SET_RANGE_GROUP`) must continue revoking translations across all remaining GPUs when an
/// earlier GPU's partial 2 MiB managed-unmap split fails, and then return the first revocation
/// error cleanly.
#[test]
fn uvm_discard_unmap_continues_across_remaining_gpus_on_split_failure() {
    let (mut file, mut mock) = ready();
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_B).0, 0);
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_B), 0);

    let base = 0x5000_0000u64;
    let len_2m = 0x20_0000u64;
    let vma = Vma {
        start: base,
        end: base + len_2m,
        offset: base,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(file.mmap(&ENV, &mut mock, &vma), Ok(0));
    assert_eq!(mock.mapped(0x101), vec![(base, base + len_2m)]);
    assert_eq!(mock.mapped(0x102), vec![(base, base + len_2m)]);
    mock.taken();

    // 1. UVM_DISCARD(flags=1) on the first 4 KiB: GPU 0 (0x101) fails partial 2 MiB split with
    //    NO_MEMORY, GPU 1 (0x102) also hits a post-clear TIMEOUT after revoking its 4 KiB
    //    translation, and the ioctl preserves the first error rmStatus=NO_MEMORY (rc=0) rather
    //    than overwriting it with GPU 1's TIMEOUT or returning Err(Unavailable).
    let timeout = crate::rmapi::status::TIMEOUT;
    mock.fail = Some(("managed_unmap_gpu 101 50000000 1000", status::NO_MEMORY));
    mock.managed_unmap_post_clear_fail = Some(("managed_unmap_gpu 102 50000000 1000", timeout));
    let mut discard = vec![0u8; 0x20];
    put64(&mut discard, 0, base);
    put64(&mut discard, 8, PAGE_SIZE);
    put64(&mut discard, 16, 1); // UVM_DISCARD_FLAGS_UNMAP
    assert_eq!(
        run_uvm_ioctl(&mut file, &mut mock, ioctl::UVM_DISCARD, &mut discard),
        status::NO_MEMORY.0
    );
    assert_eq!(
        mock.taken(),
        vec![
            "managed_unmap_gpu 101 50000000 1000",
            "managed_unmap_gpu 102 50000000 1000",
        ]
    );
    // GPU 0 retained its unsplit 2 MiB range; GPU 1's [base, base + 4K) is revoked.
    assert_eq!(mock.mapped(0x101), vec![(base, base + len_2m)]);
    assert_eq!(mock.mapped(0x102), vec![(base + PAGE_SIZE, base + len_2m)]);
    mock.managed_unmap_post_clear_fail = None;

    // 2. Non-migratable CPU-preferred UVM_SET_RANGE_GROUP over the second 4 KiB page:
    //    GPU 0 fails split, GPU 1 is still revoked, and range_group_id stays uncommitted (0).
    mock.fail = None;
    let mut create_rg = vec![0u8; 0x10];
    assert_eq!(
        run_uvm_ioctl(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_RANGE_GROUP,
            &mut create_rg
        ),
        0
    );
    let rg_id = u64::from_le_bytes(create_rg[0..8].try_into().unwrap());
    let mut prevent = vec![0u8; 0x110];
    put64(&mut prevent, 0, rg_id);
    put64(&mut prevent, 0x100, 1);
    assert_eq!(
        run_uvm_ioctl(
            &mut file,
            &mut mock,
            ioctl::UVM_PREVENT_MIGRATION_RANGE_GROUPS,
            &mut prevent
        ),
        0
    );
    let page1 = base + PAGE_SIZE;
    let mut set_pref = vec![0u8; 0x28];
    put64(&mut set_pref, 0, page1);
    put64(&mut set_pref, 8, PAGE_SIZE);
    set_pref[16..32].copy_from_slice(&CPU_UUID);
    put32(&mut set_pref, 32, (-1i32) as u32);
    assert_eq!(
        run_uvm_ioctl(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_PREFERRED_LOCATION,
            &mut set_pref
        ),
        0
    );
    mock.taken();

    mock.fail = Some(("managed_unmap_gpu 101 50001000 1000", status::NO_MEMORY));
    let mut set_rg = vec![0u8; 0x20];
    put64(&mut set_rg, 0, rg_id);
    put64(&mut set_rg, 8, page1);
    put64(&mut set_rg, 16, PAGE_SIZE);
    assert_eq!(
        run_uvm_ioctl(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_RANGE_GROUP,
            &mut set_rg
        ),
        status::NO_MEMORY.0
    );
    assert_eq!(
        mock.taken(),
        vec![
            "managed_unmap_gpu 101 50001000 1000",
            "managed_unmap_gpu 102 50001000 1000",
        ]
    );
    assert_eq!(
        mock.mapped(0x102),
        vec![(base + 2 * PAGE_SIZE, base + len_2m)]
    );
    let committed_rg = file
        .va_space()
        .unwrap()
        .ranges()
        .find(|r| r.start == page1)
        .map(|r| match r.kind {
            RangeKind::Managed { policy, .. } => policy.range_group_id,
            _ => u64::MAX,
        });
    assert_eq!(committed_rg, Some(0));

    // 3. UVM_MIGRATE -> CPU when GPU 0's post-clear TLB invalidate times out: GPU 0's PTE is
    //    already cleared before TIMEOUT is returned, GPU 1 is still revoked, the ioctl returns
    //    rmStatus=TIMEOUT (not Err(Unavailable)), and `last_prefetch` is NOT recorded as Cpu
    //    while revocation remains unconfirmed.
    let page2 = base + 2 * PAGE_SIZE;
    mock.fail = None;
    mock.managed_unmap_post_clear_fail = Some(("managed_unmap_gpu 101 50002000 1000", timeout));
    let mut migrate = vec![0u8; 0x50];
    put64(&mut migrate, 0, page2);
    put64(&mut migrate, 8, PAGE_SIZE);
    migrate[16..32].copy_from_slice(&CPU_UUID);
    put32(&mut migrate, 52, (-1i32) as u32);
    assert_eq!(
        run_uvm_ioctl(&mut file, &mut mock, ioctl::UVM_MIGRATE, &mut migrate),
        timeout.0
    );
    assert_eq!(
        mock.taken(),
        vec![
            "managed_unmap_gpu 101 50002000 1000",
            "managed_unmap_gpu 102 50002000 1000",
        ]
    );
    assert_eq!(
        mock.mapped(0x101),
        vec![(base, page2), (base + 3 * PAGE_SIZE, base + len_2m)]
    );
    assert_eq!(
        mock.mapped(0x102),
        vec![(base + 3 * PAGE_SIZE, base + len_2m)]
    );
    let range = file
        .va_space()
        .unwrap()
        .ranges()
        .find(|r| r.start <= page2 && page2 <= r.end)
        .expect("managed range covering page2 must survive migration timeout");
    match range.kind {
        RangeKind::Managed { policy, .. } => assert_eq!(policy.last_prefetch, None),
        other => panic!("expected Managed range covering page2, got {other:?}"),
    }
}

/// Multi-GPU external replacement must prepare required splits and small tables across ALL
/// target GPUs before unmapping or replacing ANY GPU's existing mapping. If GPU 1 fails
/// preparation with `NO_MEMORY`, GPU 0's existing translation stays completely intact.
#[test]
fn multi_gpu_external_replace_prepares_all_gpus_before_unmapping_any() {
    let (mut file, mut mock) = ready();
    assert_eq!(register_gpu(&mut file, &mut mock, &UUID_B).0, 0);
    assert_eq!(register_va_space(&mut file, &mut mock, &UUID_B), 0);

    let base = 0x2_0000_0000u64;
    let page_2m = 0x20_0000u64;
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            page_2m
        ),
        0
    );
    let both = [attributes(&UUID_A, [0; 5]), attributes(&UUID_B, [0; 5])];
    mock.prepare_replace_calls.clear();
    assert_eq!(map(&mut file, &mut mock, base, page_2m, &both, 2), 0);
    assert!(
        mock.prepare_replace_calls.is_empty(),
        "initial multi-GPU map with no prior overlap must skip replacement preflight: {:?}",
        mock.prepare_replace_calls
    );
    assert_eq!(
        checked_maps(&file),
        [
            (0, base, base + page_2m - 1, 0),
            (1, base, base + page_2m - 1, 0),
        ]
    );
    assert_eq!(mock.mapped(0x101), vec![(base, base + page_2m)]);
    assert_eq!(mock.mapped(0x102), vec![(base, base + page_2m)]);
    mock.taken();

    // 1. Whole-range replacement: GPU 1 (0x102) fails prepare_external_replace_tables with
    //    NO_MEMORY -> ZERO unmap_external / map_external calls on GPU 0 or GPU 1, and GPU 0's
    //    unpublished reservations are released immediately.
    mock.release_replace_calls.clear();
    mock.fail = Some((
        "prepare_external_replace_tables 102 200000000 200000",
        status::NO_MEMORY,
    ));
    assert_eq!(
        map(&mut file, &mut mock, base, page_2m, &both, 2),
        status::NO_MEMORY.0
    );
    assert!(
        mock.release_replace_calls
            .iter()
            .any(|m| m == "release_external_replace_reservations 101"),
        "expected aborted preflight to release GPU 0 reservations: {:?}",
        mock.release_replace_calls
    );
    assert_eq!(
        checked_maps(&file),
        [
            (0, base, base + page_2m - 1, 0),
            (1, base, base + page_2m - 1, 0),
        ]
    );
    assert_eq!(mock.mapped(0x101), vec![(base, base + page_2m)]);
    assert_eq!(mock.mapped(0x102), vec![(base, base + page_2m)]);
    let log = mock.taken();
    assert!(
        !log.iter()
            .any(|m| m.starts_with("unmap_external") || m.starts_with("map_external")),
        "unexpected mutation on multi-GPU preflight failure: {log:?}"
    );

    // 2. Interior hole-punch replacement: GPU 1 (0x102) fails prepare_unmap_external_split
    //    with NO_MEMORY -> GPU 0's existing mapping remains completely untouched!
    let hole_base = base + PAGE_SIZE;
    let hole_len = PAGE_SIZE;
    mock.fail = Some((
        "prepare_unmap_external_split 102 200001000 1000",
        status::NO_MEMORY,
    ));
    assert_eq!(
        map(&mut file, &mut mock, hole_base, hole_len, &both, 2),
        status::NO_MEMORY.0
    );
    assert_eq!(
        checked_maps(&file),
        [
            (0, base, base + page_2m - 1, 0),
            (1, base, base + page_2m - 1, 0),
        ]
    );
    assert_eq!(mock.mapped(0x101), vec![(base, base + page_2m)]);
    assert_eq!(mock.mapped(0x102), vec![(base, base + page_2m)]);
    let log = mock.taken();
    assert!(
        !log.iter()
            .any(|m| m.starts_with("unmap_external") || m.starts_with("map_external")),
        "unexpected mutation on hole-punch preflight failure: {log:?}"
    );

    // 3. Once OOM clears, retrying the multi-GPU replacement succeeds on both GPUs.
    mock.fail = None;
    assert_eq!(map(&mut file, &mut mock, base, page_2m, &both, 2), 0);
    assert_eq!(
        checked_maps(&file),
        [
            (0, base, base + page_2m - 1, 0),
            (1, base, base + page_2m - 1, 0),
        ]
    );
    assert_eq!(mock.mapped(0x101), vec![(base, base + page_2m)]);
    assert_eq!(mock.mapped(0x102), vec![(base, base + page_2m)]);

    // 4. Multi-GPU replacement when GPU B has NO overlapping ExternalMap record (`first == last`,
    //    e.g. after a prior whole-64 KiB unmap that left its big table attached): Phase 1 must
    //    STILL call `prepare_external_replace_tables` on GPU B before mutating GPU A, so an OOM on
    //    GPU B aborts cleanly with GPU A's existing mapping untouched. Once OOM clears, a repeated
    //    GPU entry `[A, B, B]` runs `prepare_external_replace_tables` for B ONLY once in Phase 1
    //    and never again during Phase 2.
    assert_eq!(
        unmap_external(&mut file, &mut mock, base, page_2m, &UUID_B),
        0
    );
    mock.taken();
    let repeated = [
        attributes(&UUID_A, [0; 5]),
        attributes(&UUID_B, [0; 5]),
        attributes(&UUID_B, [1, 0, 0, 0, 0]),
    ];
    mock.fail = Some((
        "prepare_external_replace_tables 102 200000000 200000",
        status::NO_MEMORY,
    ));
    assert_eq!(
        map(&mut file, &mut mock, base, page_2m, &repeated, 3),
        status::NO_MEMORY.0
    );
    assert_eq!(checked_maps(&file), [(0, base, base + page_2m - 1, 0)]);
    assert_eq!(mock.mapped(0x101), vec![(base, base + page_2m)]);
    assert!(mock.mapped(0x102).is_empty());
    let log = mock.taken();
    assert!(
        !log.iter()
            .any(|m| m.starts_with("unmap_external") || m.starts_with("map_external")),
        "unexpected mutation when later GPU with no overlapping record fails preflight: {log:?}"
    );
    assert!(
        log.iter()
            .any(|m| m == "prepare_external_replace_tables 102 200000000 200000"),
        "expected prepare_external_replace_tables for unmapped GPU B: {log:?}"
    );

    mock.fail = None;
    mock.prepare_replace_calls.clear();
    assert_eq!(map(&mut file, &mut mock, base, page_2m, &repeated, 3), 0);
    assert_eq!(
        checked_maps(&file),
        [
            (0, base, base + page_2m - 1, 0),
            (1, base, base + page_2m - 1, 0),
        ]
    );
    assert_eq!(mock.mapped(0x101), vec![(base, base + page_2m)]);
    assert_eq!(mock.mapped(0x102), vec![(base, base + page_2m)]);
    assert_eq!(
        mock.prepare_replace_calls,
        vec![
            "prepare_external_replace_tables 101 200000000 200000",
            "prepare_external_replace_tables 102 200000000 200000",
        ],
        "repeated GPU B entry must prepare only once in Phase 1 and never in Phase 2"
    );
    let gpu_b_maps: Vec<String> = mock
        .taken()
        .into_iter()
        .filter(|m| m.starts_with("map_external 102 "))
        .collect();
    assert_eq!(
        gpu_b_maps,
        vec![
            "map_external 102 5c000052 200000000 200000 0 0",
            "map_external 102 5c000052 200000000 200000 0 1",
        ],
        "repeated GPU B entry must install both mappings in order so mapping_type=1 wins last"
    );

    // 5. Backend `Err(Unavailable)` during Phase 2 checked unmap must STILL release all Phase 1
    //    replacement reservations across both GPUs before propagating the error.
    mock.release_replace_calls.clear();
    mock.unavailable = Some("unmap_external");
    let route = ioctl::route_of(ioctl::UVM_MAP_EXTERNAL_ALLOCATION).unwrap();
    let mut b = vec![0u8; route.size];
    put64(&mut b, 0, base);
    put64(&mut b, 8, page_2m);
    put64(&mut b, 0x10, 0);
    for (i, a) in both.iter().enumerate() {
        b[0x18 + i * ioctl::ATTRIBUTES_SIZE..0x18 + (i + 1) * ioctl::ATTRIBUTES_SIZE]
            .copy_from_slice(a);
    }
    put64(&mut b, 0x2418, 2);
    put32(&mut b, 0x2420, 3);
    put32(&mut b, 0x2424, 0xc1);
    put32(&mut b, 0x2428, 0xab);
    assert!(file
        .ioctl(
            &ENV,
            &mut mock,
            ioctl::UVM_MAP_EXTERNAL_ALLOCATION,
            &mut b,
            MmTarget::NotUvm,
        )
        .is_err());
    assert_eq!(
        mock.release_replace_calls,
        vec![
            "release_external_replace_reservations 101",
            "release_external_replace_reservations 102",
        ],
        "backend Err(Unavailable) must still release all Phase 1 reservations"
    );

    // 6. Phase 1 validation error on a later GPU (e.g. invalid mapping_type = 4 on GPU B) must
    //    return INVALID_ARGUMENT BEFORE preparing page tables on GPU A, leaving GPU A's page
    //    tables and both GPUs' existing mappings completely untouched.
    mock.unavailable = None;
    mock.prepare_replace_calls.clear();
    mock.release_replace_calls.clear();
    mock.taken();
    let bad_second = [
        attributes(&UUID_A, [0; 5]),
        attributes(&UUID_B, [4, 0, 0, 0, 0]),
    ];
    assert_eq!(
        map(&mut file, &mut mock, base, page_2m, &bad_second, 2),
        status::INVALID_ARGUMENT.0
    );
    assert_eq!(
        checked_maps(&file),
        [
            (0, base, base + page_2m - 1, 0),
            (1, base, base + page_2m - 1, 0),
        ]
    );
    assert_eq!(mock.mapped(0x101), vec![(base, base + page_2m)]);
    assert_eq!(mock.mapped(0x102), vec![(base, base + page_2m)]);
    assert!(
        mock.prepare_replace_calls.is_empty(),
        "Phase 1 validation failure must not prepare tables on earlier GPUs: {:?}",
        mock.prepare_replace_calls
    );
    assert!(
        mock.release_replace_calls.is_empty(),
        "no reservations should exist when Phase 1 rejects before preparing: {:?}",
        mock.release_replace_calls
    );
    let log = mock.taken();
    assert!(
        !log.iter()
            .any(|m| m.starts_with("unmap_external") || m.starts_with("map_external")),
        "Phase 1 validation failure must not mutate existing mappings: {log:?}"
    );

    // 7. Read-only backing access check (`INVALID_ACCESS_TYPE` on GPU B with mapping_type=1 after
    //    valid GPU A with mapping_type=0) must fail in Phase 1 BEFORE preparing tables or
    //    unmapping GPU A.
    mock.read_only_backing = true;
    mock.prepare_replace_calls.clear();
    mock.release_replace_calls.clear();
    mock.taken();
    let ro_conflict = [
        attributes(&UUID_A, [0, 0, 0, 0, 0]),
        attributes(&UUID_B, [1, 0, 0, 0, 0]),
    ];
    assert_eq!(
        map(&mut file, &mut mock, base, page_2m, &ro_conflict, 2),
        status::INVALID_ACCESS_TYPE.0
    );
    assert_eq!(
        checked_maps(&file),
        [
            (0, base, base + page_2m - 1, 0),
            (1, base, base + page_2m - 1, 0),
        ]
    );
    assert_eq!(mock.mapped(0x101), vec![(base, base + page_2m)]);
    assert_eq!(mock.mapped(0x102), vec![(base, base + page_2m)]);
    assert!(mock.prepare_replace_calls.is_empty());
    assert!(mock.release_replace_calls.is_empty());
    let log = mock.taken();
    assert!(
        !log.iter()
            .any(|m| m.starts_with("unmap_external") || m.starts_with("map_external")),
        "read-only backing preflight failure must not mutate GPU A: {log:?}"
    );
    mock.read_only_backing = false;

    // 8. Bookkeeping table-capacity exhaustion on a later GPU's interior hole-punch (when filling
    //    the 64-entry map table leaves < 2 free slots for GPU B's split + install) must fail in
    //    Phase 1 BEFORE preparing tables or unmapping GPU A.
    let (mut fill_file, mut fill_mock) = ready();
    assert_eq!(register_gpu(&mut fill_file, &mut fill_mock, &UUID_B).0, 0);
    assert_eq!(
        register_va_space(&mut fill_file, &mut fill_mock, &UUID_B),
        0
    );
    let fill_base = 0x3_0000_0000u64;
    assert_eq!(
        range(
            &mut fill_file,
            &mut fill_mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            fill_base,
            128 * PAGE_SIZE
        ),
        0
    );
    // 2 initial 3-page mappings (GPU A + GPU B) + 61 single-page fillers on GPU A = 63 records
    // (1 free slot left out of R=64). Replacing the middle page [fill_base + 4K, +8K) on both
    // GPUs: GPU A alone needs +2 slots (65 > 64) or if GPU A replaces whole 1-page record at
    // fill_base + 3*4K (net 0) and GPU B punches an interior hole in [fill_base, +12K) (needs +2
    // -> 65 > 64), GPU B overflows R=64. Put GPU A's single-page record at the exact interior
    // page `fill_base + PAGE_SIZE` so GPU A has net delta 0 while GPU B needs +2 slots!
    let only_a = [attributes(&UUID_A, [0; 5])];
    let only_b = [attributes(&UUID_B, [0; 5])];
    assert_eq!(
        map(
            &mut fill_file,
            &mut fill_mock,
            fill_base + PAGE_SIZE,
            PAGE_SIZE,
            &only_a,
            1
        ),
        0
    );
    assert_eq!(
        map(
            &mut fill_file,
            &mut fill_mock,
            fill_base,
            3 * PAGE_SIZE,
            &only_b,
            1
        ),
        0
    );
    for i in 3..64 {
        assert_eq!(
            map(
                &mut fill_file,
                &mut fill_mock,
                fill_base + i * PAGE_SIZE,
                PAGE_SIZE,
                &only_a,
                1
            ),
            0
        );
    }
    fill_mock.prepare_replace_calls.clear();
    fill_mock.release_replace_calls.clear();
    fill_mock.taken();
    assert_eq!(
        map(
            &mut fill_file,
            &mut fill_mock,
            fill_base + PAGE_SIZE,
            PAGE_SIZE,
            &both,
            2
        ),
        status::NO_MEMORY.0
    );
    assert!(fill_mock.prepare_replace_calls.is_empty());
    assert!(fill_mock.release_replace_calls.is_empty());
    assert_eq!(
        fill_mock.taken(),
        vec!["external map table full gpu=1"],
        "GPU B bookkeeping overflow must abort in Phase 1 before touching GPU A"
    );
    assert!(fill_mock
        .mapped(0x101)
        .contains(&(fill_base + PAGE_SIZE, fill_base + 2 * PAGE_SIZE)));
    assert_eq!(
        fill_mock.mapped(0x102),
        vec![(fill_base, fill_base + 3 * PAGE_SIZE)]
    );
}

/// Core-handler test verifying that the 6 opcodes classified as RM-lock-free
/// (`0x2a`, `0x2b`, `0x2c`, `0x2d`, `0x2f`, `0x48`) touch only host VA-space metadata in
/// `KernelFile::ioctl` and invoke zero RM, GPU, or page-table `Backend` methods (only
/// `managed_policy_changed`, which is a no-op on `KernelUvmBackend`).
/// Scoped to the core handler: does not cover the C lock classifier (`nv_rs_uvm_cmd_needs_rm_lock`)
/// or the Rust FFI entry point's deferred drain (`drain_deferred_tlb_and_frees(false)`).
#[test]
fn rm_lock_free_uvm_opcodes_never_invoke_rm_or_gpu_backend() {
    let (mut file, mut mock) = ready();
    let base = 0x6000_0000u64;
    let len = 0x2_0000u64;
    let vma = Vma {
        start: base,
        end: base + len,
        offset: base,
        shared_rw: true,
        same_mm: true,
    };
    assert_eq!(file.mmap(&ENV, &mut mock, &vma), Ok(0));

    // Setup: set the GPU accessed-by bit with UVM_SET_ACCESSED_BY so UVM_UNSET_ACCESSED_BY below
    // exercises a real set -> clear transition rather than a no-op on an already-clear bit.
    let mut acc = vec![0u8; 0x28];
    put64(&mut acc, 0, base);
    put64(&mut acc, 8, len);
    acc[16..32].copy_from_slice(&UUID_A);
    assert_eq!(
        run_uvm_ioctl(&mut file, &mut mock, ioctl::UVM_SET_ACCESSED_BY, &mut acc),
        0
    );
    let gpu0_accessed = |f: &TestFile| {
        f.va_space()
            .unwrap()
            .ranges()
            .find(|r| r.start == base)
            .is_some_and(|r| match r.kind {
                RangeKind::Managed { policy, .. } => policy.is_accessed_by(ProcessorId::Gpu(0)),
                _ => false,
            })
    };
    assert!(gpu0_accessed(&file));
    mock.taken();
    mock.prepare_replace_calls.clear();
    mock.release_replace_calls.clear();
    mock.rollback_flush_calls.clear();
    mock.external_access_calls.clear();

    // 0x2a UVM_SET_PREFERRED_LOCATION
    let mut set_pref = vec![0u8; 0x28];
    put64(&mut set_pref, 0, base);
    put64(&mut set_pref, 8, len);
    set_pref[16..32].copy_from_slice(&UUID_A);
    put32(&mut set_pref, 32, (-1i32) as u32);
    assert_eq!(
        run_uvm_ioctl(
            &mut file,
            &mut mock,
            ioctl::UVM_SET_PREFERRED_LOCATION,
            &mut set_pref
        ),
        0
    );

    // 0x2b UVM_UNSET_PREFERRED_LOCATION
    let mut unset_pref = vec![0u8; 0x18];
    put64(&mut unset_pref, 0, base);
    put64(&mut unset_pref, 8, len);
    assert_eq!(
        run_uvm_ioctl(
            &mut file,
            &mut mock,
            ioctl::UVM_UNSET_PREFERRED_LOCATION,
            &mut unset_pref
        ),
        0
    );

    // 0x2c UVM_ENABLE_READ_DUPLICATION
    let mut rd = vec![0u8; 0x18];
    put64(&mut rd, 0, base);
    put64(&mut rd, 8, len);
    assert_eq!(
        run_uvm_ioctl(
            &mut file,
            &mut mock,
            ioctl::UVM_ENABLE_READ_DUPLICATION,
            &mut rd
        ),
        0
    );

    // 0x2d UVM_DISABLE_READ_DUPLICATION
    assert_eq!(
        run_uvm_ioctl(
            &mut file,
            &mut mock,
            ioctl::UVM_DISABLE_READ_DUPLICATION,
            &mut rd
        ),
        0
    );

    // 0x2f UVM_UNSET_ACCESSED_BY (real set -> clear transition)
    assert_eq!(
        run_uvm_ioctl(&mut file, &mut mock, ioctl::UVM_UNSET_ACCESSED_BY, &mut acc),
        0
    );
    assert!(!gpu0_accessed(&file));

    // 0x48 UVM_VALIDATE_VA_RANGE
    let mut validate = vec![0u8; 0x18];
    put64(&mut validate, 0, base);
    put64(&mut validate, 8, len);
    assert_eq!(
        run_uvm_ioctl(
            &mut file,
            &mut mock,
            ioctl::UVM_VALIDATE_VA_RANGE,
            &mut validate
        ),
        0
    );

    // None of the 6 core-handler opcodes may invoke ANY RM/GPU/PT Backend method!
    assert!(
        mock.taken().is_empty()
            && mock.prepare_replace_calls.is_empty()
            && mock.release_replace_calls.is_empty()
            && mock.rollback_flush_calls.is_empty()
            && mock.external_access_calls.is_empty(),
        "RM-lock-free UVM opcodes must never invoke RM/GPU backend methods"
    );
}

#[test]
fn unmap_external_pre_unmap_timeout_keeps_mapping_records_and_avoids_quarantine() {
    let (mut file, mut mock) = ready();
    let base = 0x2_0000_0000u64;
    let len = 0x10_0000u64;
    let page = 0x1000u64;
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            len
        ),
        0
    );
    let attrs = [attributes(&UUID_A, [0; 5])];
    assert_eq!(map(&mut file, &mut mock, base, len, &attrs, 1), 0);
    mock.taken();

    let timeout = crate::rmapi::status::TIMEOUT;

    // 1. Interior hole-punch hitting PreUnmapFailed(TIMEOUT) returns TIMEOUT, keeps the mapping
    //    record intact, and does NOT quarantine the GPU VA space.
    mock.pre_unmap_fail = Some(timeout);
    assert_eq!(
        unmap_external(&mut file, &mut mock, base + page, page, &UUID_A),
        timeout.0
    );
    assert_eq!(checked_maps(&file), [(0, base, base + len - 1, 0)]);
    assert_eq!(mock.mapped(0x101), vec![(base, base + len)]);
    let log = mock.taken();
    assert!(
        !log.iter().any(|m| m.starts_with("quarantine_va_space")),
        "PreUnmapFailed(TIMEOUT) must not quarantine the GPU VA space: {log:?}"
    );
    assert_eq!(
        log,
        vec![format!("unmap_external 101 {:x} {:x}", base + page, page)]
    );

    // 2. Tail trim hitting PreUnmapFailed(TIMEOUT) also preserves mapping records intact without
    //    quarantine.
    assert_eq!(
        unmap_external(&mut file, &mut mock, base + len - page, page, &UUID_A),
        timeout.0
    );
    assert_eq!(checked_maps(&file), [(0, base, base + len - 1, 0)]);
    assert_eq!(mock.mapped(0x101), vec![(base, base + len)]);
    let log = mock.taken();
    assert!(
        !log.iter().any(|m| m.starts_with("quarantine_va_space")),
        "PreUnmapFailed(TIMEOUT) on tail trim must not quarantine the GPU VA space: {log:?}"
    );
    assert_eq!(
        log,
        vec![format!(
            "unmap_external 101 {:x} {:x}",
            base + len - page,
            page
        )]
    );

    // 3. Clearing the failure lets the unmap succeed normally and preserves both surviving
    //    intervals in the mapping table and the mock page tree.
    mock.pre_unmap_fail = None;
    assert_eq!(
        unmap_external(&mut file, &mut mock, base + page, page, &UUID_A),
        0
    );
    assert_eq!(
        checked_maps(&file),
        [
            (0, base, base + page - 1, 0),
            (0, base + 2 * page, base + len - 1, 2 * page),
        ]
    );
    assert_eq!(
        mock.mapped(0x101),
        vec![(base, base + page), (base + 2 * page, base + len)]
    );
}

#[test]
fn remove_gpu_va_space_continues_teardown_on_pre_unmap_split_failure() {
    let (mut file, mut mock) = ready();
    let base = 0x2_0000_0000u64;
    let len = 0x2000u64;
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            len,
        ),
        0
    );
    let attrs = [attributes(&UUID_A, [0; 5])];
    assert_eq!(map(&mut file, &mut mock, base, len, &attrs, 1), 0);
    mock.taken();

    // Even when per-mapping unmap hits PreUnmapFailed(NO_MEMORY) during file teardown,
    // remove_gpu_va_space must drop the records, destroy the GPU VA space, release the GPU,
    // and unpin the deferred external memory once confirmed tree destruction completes.
    assert_eq!(mock.pins.len(), 1);
    mock.pre_unmap_fail = Some(status::NO_MEMORY);
    assert!(file.release(&mut mock).is_ok());
    let log = mock.taken();
    assert!(
        log.iter().any(|m| m == "destroy_gpu_va_space 101"),
        "teardown must still call destroy_gpu_va_space: {log:?}"
    );
    assert!(
        log.iter().any(|m| m == "release_gpu 0"),
        "teardown must still release retained GPU: {log:?}"
    );
    assert!(
        mock.pins.is_empty(),
        "confirmed tree destruction must release deferred external pins: {:?}",
        mock.pins
    );

    // Deferred retirement: while destroy_gpu_va_space keeps the page tree pending (e.g.
    // PendingRootRetirement / PendingInvalidation), the deferred external pin MUST stay live
    // until retirement and invalidation complete, then drop to zero.
    let (mut file2, mut mock2) = ready();
    assert_eq!(
        range(
            &mut file2,
            &mut mock2,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            len,
        ),
        0
    );
    assert_eq!(map(&mut file2, &mut mock2, base, len, &attrs, 1), 0);
    assert_eq!(mock2.pins.len(), 1);
    mock2.pre_unmap_fail = Some(status::NO_MEMORY);
    mock2.defer_destroy = true;
    assert!(file2.release(&mut mock2).is_ok());
    assert_eq!(
        mock2.pins.len(),
        1,
        "pin must stay held while GPU VA space retirement is deferred"
    );
    mock2.complete_deferred_destroy(0x101);
    assert!(
        mock2.pins.is_empty(),
        "deferred pins must be released once GPU VA space destruction completes: {:?}",
        mock2.pins
    );
}

#[test]
fn external_replace_prepares_whole_interval_including_gap_between_records() {
    let (mut file, mut mock) = ready();
    let base = 0x2_0000_0000u64;
    let total = 0x40_1000u64; // [base, base+4K), 4 MiB gap, [base+4MiB, base+4MiB+4K)
    assert_eq!(
        range(
            &mut file,
            &mut mock,
            ioctl::UVM_CREATE_EXTERNAL_RANGE,
            base,
            total,
        ),
        0
    );
    let attrs = [attributes(&UUID_A, [0; 5])];
    assert_eq!(map(&mut file, &mut mock, base, 0x1000, &attrs, 1), 0);
    assert_eq!(
        map(&mut file, &mut mock, base + 0x40_0000, 0x1000, &attrs, 1),
        0
    );
    mock.taken();

    // Replacing the spanning interval [base, base + total) must prepare the whole interval
    // (including the gap 2 MiB window) before unmapping either existing record.
    mock.fail = Some((
        "prepare_external_replace_tables 101 200000000 401000",
        status::NO_MEMORY,
    ));
    assert_eq!(
        map(&mut file, &mut mock, base, total, &attrs, 1),
        status::NO_MEMORY.0
    );
    assert_eq!(
        checked_maps(&file),
        [
            (0, base, base + 0x1000 - 1, 0),
            (0, base + 0x40_0000, base + 0x40_1000 - 1, 0),
        ]
    );
    let log = mock.taken();
    assert!(
        !log.iter().any(|m| m.starts_with("unmap_external")),
        "failed whole-interval prepare must preserve existing mappings: {log:?}"
    );
    assert_eq!(
        log.iter()
            .filter(|m| m.starts_with("prepare_external_replace_tables"))
            .count(),
        1,
        "expected a single whole-interval prepare_external_replace_tables call: {log:?}"
    );
}
