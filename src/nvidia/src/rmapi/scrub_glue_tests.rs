//! Host tests of the free/alloc glue that decides Clean, Fallback, and hold.
//! The engine is scripted. Nothing here touches a GPU.
extern crate std;
use std::vec::Vec;

use super::channel::{
    self, ContextBuffer, Engine, GrObject, Instance, KernelIds, Phase, RamfcPolicy,
    CONTEXT_BUFFERS, RUNQUEUES,
};
use super::gpu;
use super::memory::{self, VideoRegion, PAGE_64K, PARAMS};
use super::status;
use nv_rs_abi::NvStatus;

#[allow(clippy::struct_excessive_bools)]
struct Scripted {
    active: bool,
    sem: u32,
    next_seq: u32,
    chunks: Vec<(u64, u64, u32)>,
    fault: Option<bool>,
    rearm_ok: bool,
    waits: Vec<u32>,
    zeros: Vec<(u64, u64)>,
    rearms: u32,
    timeout_on_wait: bool,
    unclean: bool,
    refuse_keep_active: bool,
    fail_zeros: u32,
    /// Submit fails and the channel retires: inactive, fault `Some(true)`.
    fail_submit_retire: bool,
    async_scrubs: Vec<(u64, u64)>,
    /// Every chunk this engine accepted. `chunks` holds only the last submit.
    submitted: Vec<(u64, u64, u32)>,
    /// VRAM `(base, bytes)` a dynamic BAR1 translation still reaches (#1272).
    pins: Vec<(u64, u64)>,
    /// The next `retry_bar1_pending_unmaps` retires every pin.
    unpin_on_retry: bool,
}

impl Scripted {
    fn live() -> Self {
        Self {
            active: true,
            sem: 0,
            next_seq: 1,
            chunks: Vec::new(),
            fault: None,
            rearm_ok: true,
            waits: Vec::new(),
            zeros: Vec::new(),
            rearms: 0,
            timeout_on_wait: false,
            unclean: false,
            refuse_keep_active: false,
            fail_zeros: 0,
            fail_submit_retire: false,
            async_scrubs: Vec::new(),
            submitted: Vec::new(),
            pins: Vec::new(),
            unpin_on_retry: false,
        }
    }
}

impl Engine for Scripted {
    fn has_engine(&self) -> bool {
        false
    }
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
    fn method_buffers_alloc(&mut self, _: u32, _: u32) -> Result<[u64; RUNQUEUES], NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn method_buffers_free(&mut self, _: u32, _: u32) {}
    fn instance_alloc(&mut self, _: u32, _: u32) -> Result<Instance, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn instance_free(&mut self, _: u32, _: u32, _: Instance) {}
    fn instance_begin(&mut self, _: u32, _: Instance, _: Phase) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn instance_end(&mut self, _: u32, _: Instance, _: Phase) {}
    fn instance_flush(&mut self, _: u32, _: Instance) {}
    fn instance_write64(&mut self, _: u32, _: Instance, _: u32, _: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn instance_zero(&mut self, _: u32, _: Instance, _: u32, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn instance_write(&mut self, _: u32, _: Instance, _: &[(u32, u32)]) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn instance_modify(&mut self, _: u32, _: Instance, _: u32, _: u32, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn userd_clear(&mut self, _: u32, _: u64, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn bind(&mut self, _: u32, _: u32, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn enable(&mut self, _: u32, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn disable(&mut self, _: u32, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn channel_idle(&mut self, _: u32, _: u32) {}
    fn unbind(&mut self, _: u32, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn channel_status(&mut self, _: u32, _: u32) -> u32 {
        0
    }
    fn bus_flush(&mut self, _: u32) {}
    fn runlist_flush(&mut self, _: u32) {}
    fn runlist_begin(&mut self, _: u32, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn runlist_group(&mut self, _: u32, _: [u32; 4]) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn runlist_channel(&mut self, _: u32, _: [u32; 4]) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn runlist_submit(&mut self, _: u32, _: u32) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn timeslice_fields(&mut self, _: u32, _: u64) -> Result<(u8, u8), NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn set_timeslice(&mut self, _: u32, _: Option<u32>, _: u32, _: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn preempt_group(&mut self, _: u32, _: u32, _: bool, _: Option<u32>) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn gr_object_alloc(&mut self, _: u32, _: &GrObject) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn gr_object_free(&mut self, _: u32, _: &GrObject) {}
    fn gr_context_buffers(
        &mut self,
        _: u32,
        _: u32,
        _: &mut [ContextBuffer; CONTEXT_BUFFERS],
    ) -> Result<usize, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }

    fn video_scrub_active(&mut self, _: u32) -> bool {
        self.active
    }
    fn video_scrub_submit(&mut self, _: u32, offset: u64, bytes: u64) -> bool {
        if self.fail_submit_retire {
            self.fail_submit_retire = false;
            self.active = false;
            self.fault = Some(true);
            return false;
        }
        if self.refuse_keep_active {
            self.refuse_keep_active = false;
            return false;
        }
        if !self.active {
            return false;
        }
        let seq = self.next_seq.max(1);
        self.next_seq = seq.wrapping_add(1);
        self.chunks.clear();
        self.chunks.push((offset, bytes, seq));
        self.submitted.push((offset, bytes, seq));
        true
    }
    fn video_scrub_chunks(&mut self, _: u32) -> usize {
        self.chunks.len()
    }
    fn video_scrub_chunk(&mut self, _: u32, index: usize) -> (u64, u64, u32) {
        self.chunks.get(index).copied().unwrap_or((0, 0, 0))
    }
    fn video_scrub_wait(&mut self, _: u32, seq: u32) -> NvStatus {
        self.waits.push(seq);
        // The kernel wait does not retire on a timeout (stock `_waitForPayload`).
        if self.timeout_on_wait {
            self.timeout_on_wait = false;
            return status::INSUFFICIENT_RESOURCES;
        }
        self.sem = seq;
        status::OK
    }
    fn video_scrub_retire(&mut self, _: u32) {
        self.active = false;
        if self.fault.is_none() {
            self.fault = Some(true);
        }
    }
    fn video_scrub_sample(&mut self, _: u32) -> Option<u32> {
        if self.active {
            Some(self.sem)
        } else {
            None
        }
    }
    fn video_scrub_take_fault(&mut self, _: u32) -> Option<bool> {
        if self.unclean {
            self.active = false;
            Some(false)
        } else if let Some(clean) = self.fault.take() {
            self.active = false;
            Some(clean)
        } else {
            None
        }
    }
    fn video_scrub_rearm(&mut self, _: u32) -> bool {
        self.rearms += 1;
        if !self.rearm_ok || self.unclean {
            return false;
        }
        self.active = true;
        self.sem = 0;
        self.chunks.clear();
        true
    }
    fn video_scrub_sync_zero(&mut self, _: u32, offset: u64, bytes: u64) -> NvStatus {
        if self.fail_zeros > 0 {
            self.fail_zeros -= 1;
            return status::INSUFFICIENT_RESOURCES;
        }
        self.zeros.push((offset, bytes));
        status::OK
    }
    fn scrub_video_memory_for_kind(
        &mut self,
        gpu: u32,
        offset: u64,
        bytes: u64,
        _: u8,
        _: &dyn super::channel::RunlistOwner,
    ) -> NvStatus {
        self.video_scrub_sync_zero(gpu, offset, bytes)
    }
    fn async_scrub_video_memory(&mut self, _: u32, offset: u64, bytes: u64) {
        self.async_scrubs.push((offset, bytes));
    }
    fn retry_bar1_pending_unmaps(&mut self, _: u32) {
        if self.unpin_on_retry {
            self.pins.clear();
        }
    }
    fn has_bar1_pinned_vram(&self, _: u32) -> bool {
        !self.pins.is_empty()
    }
    fn visit_bar1_pinned_vram(&self, _: u32, visit: &mut dyn FnMut(u64, u64) -> bool) -> bool {
        self.pins.iter().all(|&(b, l)| visit(b, l))
    }
}

fn video_block() -> [u8; PARAMS] {
    let mut block = [0u8; PARAMS];
    block[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    block[24..28].copy_from_slice(&(2u32 << 27).to_le_bytes());
    block[64..72].copy_from_slice(&PAGE_64K.to_le_bytes());
    block[72..80].copy_from_slice(&PAGE_64K.to_le_bytes());
    block
}

fn region() -> VideoRegion {
    VideoRegion {
        base: 0,
        last: PAGE_64K - 1,
    }
}

/// Armed, in a load whose heap zero has already finished.
fn armed() -> (memory::Table, Scripted) {
    let mut table = memory::Table::new();
    assert!(table.arm_scrub(7));
    assert!(table.note_heap_zeroed(7));
    (table, Scripted::live())
}

fn free_frame(table: &mut memory::Table, engine: &mut Scripted) {
    channel::scrub_freed_video(table, engine, 7, 0, PAGE_64K, 0);
}

fn grant(table: &mut memory::Table, engine: &mut Scripted) -> Result<memory::ScrubGrant, NvStatus> {
    let mut block = video_block();
    gpu::grant_client_video(table, engine, 7, &mut block, &region(), false)
}

/// A freed frame is Clean only after its seq completes. No CPU zero, no re-arm.
#[test]
fn free_then_alloc_is_clean_only_after_seq() {
    let (mut table, mut engine) = armed();
    free_frame(&mut table, &mut engine);
    let grant = grant(&mut table, &mut engine).unwrap();
    match grant {
        memory::ScrubGrant::Clean(video) => assert_eq!(video.offset, 0),
        other => panic!("expected Clean at 0, got {other:?}"),
    }
    assert_eq!(engine.waits, [1]);
    assert!(engine.sem >= 1);
    assert!(engine.zeros.is_empty());
    assert_eq!(engine.rearms, 0);
    assert!(engine.active);
    assert!(table.scrub_armed(7));
}

/// A wait timeout fails this alloc only. The span stays for the CE, which keeps
/// running: no CPU zero and no re-arm under the RM node lock. Once the CE reaches
/// the seq, the frame is Clean.
#[test]
fn timeout_leaves_the_span_to_the_running_ce() {
    let (mut table, mut engine) = armed();
    free_frame(&mut table, &mut engine);
    engine.timeout_on_wait = true;
    let st = grant(&mut table, &mut engine).unwrap_err();
    assert_eq!(st, status::INSUFFICIENT_RESOURCES);
    assert!(engine.zeros.is_empty(), "zeros={:?}", engine.zeros);
    assert_eq!(engine.rearms, 0);
    assert!(engine.active);
    assert!(table.scrub_armed(7));
    assert!(!table.video_held(7));
    assert_eq!(table.scrub_pending(7), 1);

    engine.sem = 1;
    let grant = grant(&mut table, &mut engine).unwrap();
    assert_clean_at(grant, 0);
    assert!(engine.zeros.is_empty());
    assert_eq!(engine.rearms, 0);
}

/// After a real fault, recovery CPU-zeros at most `RECOVERY_ZERO_BYTES` per call
/// and holds the gpu until the rest is done. Each later call zeros the next part.
/// Every pending byte is zeroed exactly once before the first grant.
#[test]
fn fault_recovery_zero_is_bounded_per_call() {
    let (mut table, mut engine) = armed();
    let total = 2 * channel::RECOVERY_ZERO_BYTES + PAGE_64K;
    assert!(table.mark_scrubbing(7, 0, total, 1));
    engine.active = false;
    engine.fault = Some(true);
    let mut calls = 0;
    let g = loop {
        let before = engine.zeros.len();
        let r = grant(&mut table, &mut engine);
        let bytes: u64 = engine.zeros[before..].iter().map(|&(_, l)| l).sum();
        assert!(
            bytes <= channel::RECOVERY_ZERO_BYTES,
            "call {calls} zeroed {bytes:#x} bytes"
        );
        calls += 1;
        match r {
            Ok(g) => break g,
            Err(st) => {
                assert_eq!(st, status::INSUFFICIENT_RESOURCES);
                assert!(table.video_held(7));
                assert!(calls < 8, "recovery does not finish");
            }
        }
    };
    assert_eq!(calls, 3);
    assert_clean_at(g, 0);
    let mut next = 0;
    for &(base, len) in &engine.zeros {
        assert_eq!(base, next, "zeros={:?}", engine.zeros);
        next = base + len;
    }
    assert_eq!(next, total);
    assert_eq!(engine.rearms, 1);
}

/// An unclean client fails the alloc and does not CPU-zero. Once the client
/// stops, recovery re-arms and the alloc succeeds.
#[test]
fn unclean_fault_fails_alloc_until_channel_stops() {
    let (mut table, mut engine) = armed();
    free_frame(&mut table, &mut engine);
    engine.unclean = true;
    let st = grant(&mut table, &mut engine).unwrap_err();
    assert_eq!(st, status::INSUFFICIENT_RESOURCES);
    assert!(table.video_held(7));
    assert!(engine.zeros.is_empty());
    assert_eq!(engine.rearms, 0);

    engine.unclean = false;
    engine.fault = Some(true);
    let grant = grant(&mut table, &mut engine).unwrap();
    match grant {
        memory::ScrubGrant::Clean(video) => assert_eq!(video.offset, 0),
        other => panic!("expected Clean after the client stopped, got {other:?}"),
    }
    assert!(!table.video_held(7));
    assert!(engine.rearms >= 1);
    assert!(engine.zeros.contains(&(0, PAGE_64K)));
    assert!(engine.active);
}

/// A submit the channel refuses without retiring sync-zeros that range and
/// leaves the channel up. The alloc is Clean and does not wait.
#[test]
fn oversized_submit_keeps_the_channel_and_sync_zeros() {
    let (mut table, mut engine) = armed();
    engine.refuse_keep_active = true;
    free_frame(&mut table, &mut engine);
    assert!(engine.zeros.contains(&(0, PAGE_64K)));
    assert!(engine.active);
    assert!(table.scrub_armed(7));
    assert!(!table.video_held(7));
    assert_eq!(engine.rearms, 0);
    let grant = grant(&mut table, &mut engine).unwrap();
    match grant {
        memory::ScrubGrant::Clean(video) => assert_eq!(video.offset, 0),
        other => panic!("expected Clean with the channel still up, got {other:?}"),
    }
    assert!(engine.waits.is_empty());
}

/// Disarm drops the span. A later arm is refused, so the alloc is Fallback
/// rather than Clean for a frame that was never zeroed.
#[test]
fn disarm_then_rearm_alloc_is_fallback() {
    let (mut table, mut engine) = armed();
    free_frame(&mut table, &mut engine);
    assert!(engine.zeros.is_empty());
    table.disarm_scrub(7);
    free_frame(&mut table, &mut engine);
    assert!(!table.arm_scrub(7));
    assert!(table.scrub_closed(7));
    assert!(!table.scrub_armed(7));
    let grant = grant(&mut table, &mut engine).unwrap();
    match grant {
        memory::ScrubGrant::Fallback(video) => assert_eq!(video.offset, 0),
        other => panic!("expected Fallback after disarm, got {other:?}"),
    }
}

/// A free during a hold is not zeroed while the client may still write.
/// Recovery zeros that span before the next grant, which is not a dirty Clean.
#[test]
fn free_during_hold_is_zeroed_before_rearm() {
    let (mut table, mut engine) = armed();
    engine.unclean = true;
    free_frame(&mut table, &mut engine);
    assert!(engine.zeros.is_empty());
    assert!(table.video_held(7));
    assert!(table.scrub_pending(7) >= 1);

    engine.unclean = false;
    engine.fault = Some(true);
    let grant = grant(&mut table, &mut engine).unwrap();
    assert!(engine.zeros.contains(&(0, PAGE_64K)));
    match grant {
        memory::ScrubGrant::Clean(video) | memory::ScrubGrant::Fallback(video) => {
            assert_eq!(video.offset, 0);
        }
    }
}

fn frame_backing() -> memory::Backing {
    memory::Backing::Video {
        offset: 0,
        bytes: PAGE_64K,
        page: PAGE_64K,
        pte_kind: 0,
        scatter_id: 0,
    }
}

fn insert_frame(table: &mut memory::Table, client: u32, duped: bool) {
    table
        .insert(memory::Object {
            client,
            handle: 1,
            gpu: 7,
            size: PAGE_64K,
            backing: frame_backing(),
            p2p: 0,
            device_read_only: false,
            duped,
        })
        .unwrap();
}

/// KMS frees a scanout buffer while a Wayland client still holds its imported
/// duplicate. The frames are not scrubbed under that client. The last holder's
/// release scrubs them.
#[test]
fn shared_scanout_is_scrubbed_only_after_the_last_handle() {
    let (mut table, mut engine) = armed();
    insert_frame(&mut table, 1, false);
    insert_frame(&mut table, 2, true);
    assert!(table.remove(1, 1).is_some());
    assert!(!channel::release_video_if_unreferenced(
        &mut table,
        &mut engine,
        7,
        frame_backing()
    ));
    assert!(engine.submitted.is_empty());
    assert_eq!(table.scrub_pending(7), 0);
    assert!(table.remove(2, 1).is_some());
    assert!(channel::release_video_if_unreferenced(
        &mut table,
        &mut engine,
        7,
        frame_backing()
    ));
    assert_eq!(engine.submitted, [(0, PAGE_64K, 1)]);
    assert_eq!(table.scrub_pending(7), 1);
}

/// An export pin keeps the frames alive after the last handle is freed.
#[test]
fn export_pin_defers_the_scrub_until_unpin() {
    let (mut table, mut engine) = armed();
    insert_frame(&mut table, 1, false);
    assert!(table.pin_export(7, frame_backing()));
    assert!(table.remove(1, 1).is_some());
    assert!(!channel::release_video_if_unreferenced(
        &mut table,
        &mut engine,
        7,
        frame_backing()
    ));
    assert!(engine.submitted.is_empty());
    table.unpin_export(7, frame_backing());
    assert!(channel::release_video_if_unreferenced(
        &mut table,
        &mut engine,
        7,
        frame_backing()
    ));
    assert_eq!(engine.submitted, [(0, PAGE_64K, 1)]);
}

/// A later free drops a span whose seq has already completed.
#[test]
fn free_drops_a_finished_span() {
    let (mut table, mut engine) = armed();
    free_frame(&mut table, &mut engine);
    assert_eq!(table.scrub_pending(7), 1);
    engine.sem = 1;
    channel::scrub_freed_video(&mut table, &mut engine, 7, PAGE_64K, PAGE_64K, 0);
    assert_eq!(table.scrub_pending(7), 1);
}

/// A free during an unclean hold is recorded at `sem + 1`, a seq the old channel
/// may still reach with a different push. A later free samples that semaphore and
/// collects the span, so recovery never zeros the frame and re-arm grants it Clean.
#[test]
fn rev5_blocked_free_span_dropped_by_old_channel_seq() {
    let (mut table, mut engine) = armed();
    channel::scrub_freed_video(&mut table, &mut engine, 7, 0, PAGE_64K, 0);
    channel::scrub_freed_video(&mut table, &mut engine, 7, PAGE_64K, PAGE_64K, 0);
    assert_eq!(table.scrub_pending(7), 2);
    engine.unclean = true;
    channel::scrub_freed_video(&mut table, &mut engine, 7, 2 * PAGE_64K, PAGE_64K, 0);
    assert!(table.video_held(7));
    assert_eq!(table.scrub_pending(7), 3);
    // The old CE, still running, completes seq 1 and 2: frames 0 and 1 only.
    engine.sem = 2;
    channel::scrub_freed_video(&mut table, &mut engine, 7, 3 * PAGE_64K, PAGE_64K, 0);
    engine.unclean = false;
    engine.fault = Some(true);
    let mut block = video_block();
    let region = VideoRegion {
        base: 2 * PAGE_64K,
        last: 3 * PAGE_64K - 1,
    };
    let g =
        gpu::grant_client_video(&mut table, &mut engine, 7, &mut block, &region, false).unwrap();
    let frame2_zeroed = engine
        .zeros
        .iter()
        .any(|&(b, l)| b <= 2 * PAGE_64K && 2 * PAGE_64K < b + l);
    if let memory::ScrubGrant::Clean(v) = g {
        assert_eq!(v.offset, 2 * PAGE_64K);
        assert!(
            frame2_zeroed,
            "frame 2 granted Clean with no zero; zeros={:?}",
            engine.zeros
        );
    }
}

/// A gpu closed by an earlier boot whose CE came up lazily from a Fallback zero.
/// Each free must not retire and rebuild the channel.
#[test]
fn rev5_closed_but_active_free_does_not_rebuild_the_channel() {
    let mut table = memory::Table::new();
    table.disarm_scrub(7);
    let mut engine = Scripted::live();
    let g = grant(&mut table, &mut engine).unwrap();
    assert!(matches!(g, memory::ScrubGrant::Fallback(_)));
    free_frame(&mut table, &mut engine);
    free_frame(&mut table, &mut engine);
    free_frame(&mut table, &mut engine);
    assert_eq!(
        engine.rearms, 0,
        "rearms={} cpu_zeros={:?}",
        engine.rearms, engine.zeros
    );
    assert_eq!(engine.zeros, [(0, PAGE_64K), (0, PAGE_64K), (0, PAGE_64K)]);
}

/// The channel is already dead, so `sample` is `None`. The free is parked.
/// A later collect at seq 1 must not drop it. Recovery still zeros the frame.
#[test]
fn parked_blocked_free_survives_a_later_collect() {
    let (mut table, mut engine) = armed();
    engine.active = false;
    engine.unclean = true;
    free_frame(&mut table, &mut engine);
    assert!(table.has_parked(7));
    assert_eq!(table.scrub_pending(7), 1);
    assert!(engine.zeros.is_empty());
    table.collect_scrubbed(7, 1);
    assert_eq!(table.scrub_pending(7), 1);
    engine.unclean = false;
    engine.fault = Some(true);
    let grant = grant(&mut table, &mut engine).unwrap();
    assert!(engine.zeros.contains(&(0, PAGE_64K)));
    assert!(!table.video_held(7));
    match grant {
        memory::ScrubGrant::Clean(video) | memory::ScrubGrant::Fallback(video) => {
            assert_eq!(video.offset, 0);
        }
    }
}

/// The recovery zero fails once. The span stays, the gpu stays held, and the
/// next grant zeros it instead of failing closed for the rest of the load.
#[test]
fn failed_recovery_zero_retries_on_the_next_grant() {
    let (mut table, mut engine) = armed();
    free_frame(&mut table, &mut engine);
    engine.fault = Some(true);
    engine.fail_zeros = 1;
    let err = grant(&mut table, &mut engine).unwrap_err();
    assert_eq!(err, status::INSUFFICIENT_RESOURCES);
    assert!(table.video_held(7));
    assert!(table.scrub_pending(7) >= 1);
    assert!(engine.zeros.is_empty());
    let grant = grant(&mut table, &mut engine).unwrap();
    assert!(engine.zeros.contains(&(0, PAGE_64K)));
    assert!(!table.video_held(7));
    match grant {
        memory::ScrubGrant::Clean(video) | memory::ScrubGrant::Fallback(video) => {
            assert_eq!(video.offset, 0);
        }
    }
}

/// A destruct whose wait finished can arm again. A client that is still live
/// is a hold. A wait that failed, with the client stopped, stays closed.
#[test]
fn waited_teardown_stays_rearmable() {
    use channel::ScrubRelease::{Close, Hold, Rearm};
    assert_eq!(channel::scrub_release(true, true), Rearm);
    assert_eq!(channel::scrub_release(false, true), Close);
    assert_eq!(channel::scrub_release(true, false), Hold);
    assert_eq!(channel::scrub_release(false, false), Hold);
}

/// Dropping the channel clears its spans and does not close the gpu.
#[test]
fn drop_scrub_channel_can_arm_again() {
    let mut table: memory::Table = memory::Table::new();
    assert!(table.arm_scrub(7));
    assert!(table.mark_scrubbing(7, 0, PAGE_64K, 1));
    table.drop_scrub_channel(7);
    assert!(!table.scrub_closed(7));
    assert!(!table.scrub_armed(7));
    assert_eq!(table.scrub_pending(7), 0);
    assert!(table.arm_scrub(7));
}

/// A parked span from a drop blocks the next arm. Closing is a different guard.
#[test]
fn arm_scrub_refuses_while_parked() {
    let mut table: memory::Table = memory::Table::new();
    assert!(table.arm_scrub(7));
    table.drop_scrub_channel(7);
    assert!(table.scrub_dropped(7));
    assert!(!table.scrub_closed(7));
    assert!(!table.scrub_armed(7));
    assert!(table.mark_parked(7, 0, PAGE_64K));
    assert!(table.has_parked(7));
    assert!(!table.arm_scrub(7));
    assert!(!table.scrub_closed(7));
    assert!(table.has_parked(7));
    assert!(!table.scrub_armed(7));
}

/// True when the union of `spans` (`(base, len)`) covers every byte of `[base, base + len)`.
fn covers_full(spans: &[(u64, u64)], base: u64, len: u64) -> bool {
    if len == 0 {
        return true;
    }
    let end = base.saturating_add(len);
    let mut intervals: Vec<(u64, u64)> = spans
        .iter()
        .filter_map(|&(b, l)| {
            let e = b.saturating_add(l);
            if l > 0 && e > base && b < end {
                Some((b.max(base), e.min(end)))
            } else {
                None
            }
        })
        .collect();
    intervals.sort_unstable();
    let mut covered = base;
    for (s, e) in intervals {
        if s > covered {
            return false;
        }
        if e > covered {
            covered = e;
        }
    }
    covered >= end
}

/// True when any span in `spans` overlaps `[base, base + len)` at all (for negative checks).
fn overlaps_any(spans: &[(u64, u64)], base: u64, len: u64) -> bool {
    let end = base.saturating_add(len);
    spans
        .iter()
        .any(|&(b, l)| l > 0 && b < end && b.saturating_add(l) > base)
}

fn covers(zeros: &[(u64, u64)], frame: u64) -> bool {
    covers_full(zeros, frame, PAGE_64K)
}

fn frame_region(frame: u64) -> VideoRegion {
    VideoRegion {
        base: frame,
        last: frame + PAGE_64K - 1,
    }
}

fn assert_clean_at(grant: memory::ScrubGrant, frame: u64) {
    match grant {
        memory::ScrubGrant::Clean(video) => assert_eq!(video.offset, frame),
        other => panic!("expected Clean at {frame}, got {other:?}"),
    }
}

/// `Ga10xGpu::apply_scrub_release` on a waited stop, then the remove path's
/// disarm-if-still-armed check.
fn rev6_rearm_teardown(table: &mut memory::Table, engine: &mut Scripted, reached: Option<u32>) {
    assert_eq!(
        channel::scrub_release(true, true),
        channel::ScrubRelease::Rearm
    );
    channel::apply_scrub_release_table(table, 7, true, true, reached, &mut |b, l| {
        engine.video_scrub_sync_zero(7, b, l) == status::OK
    });
    if table.scrub_armed(7) {
        table.disarm_scrub(7);
    }
}

/// `start_client_heap_scrub` on a fresh `Ga10xGpu`: zero parked window frees, then arm.
fn rev6_fresh_boot(table: &mut memory::Table, engine: &mut Scripted) {
    if table.scrub_closed(7) {
        table.clear_video_hold(7);
        engine.active = true;
        engine.fault = None;
        return;
    }
    if table.scrub_armed(7) {
        table.disarm_scrub(7);
    }
    table.clear_video_hold(7);
    let ready = channel::prepare_dropped_boot(table, 7, &mut |b, l| {
        engine.video_scrub_sync_zero(7, b, l) == status::OK
    });
    engine.active = true;
    engine.fault = None;
    engine.unclean = false;
    engine.sem = 0;
    engine.next_seq = 1;
    if !ready || table.scrub_closed(7) {
        return;
    }
    assert!(table.arm_scrub(7));
    assert!(heap_zero(table, engine));
}

/// Suspend / RTD3 / AER: the destruct wait finished, so the gpu is dropped, not closed.
/// `ga10x::get` is now `None` (inactive, no sample, no fault). A client that kept its
/// handle across the stop frees its frame before the next open boots GSP-RM again.
/// The next boot must zero that frame before it can grant Clean.
#[test]
fn rev6_free_between_waited_teardown_and_next_boot_is_granted_clean() {
    let (mut table, mut engine) = armed();
    rev6_rearm_teardown(&mut table, &mut engine, None);
    engine.active = false;
    // Process B frees frame 1 while no Ga10xGpu exists.
    channel::scrub_freed_video(&mut table, &mut engine, 7, PAGE_64K, PAGE_64K, 0);
    rev6_fresh_boot(&mut table, &mut engine);
    let mut block = video_block();
    let g = gpu::grant_client_video(
        &mut table,
        &mut engine,
        7,
        &mut block,
        &frame_region(PAGE_64K),
        false,
    )
    .unwrap();
    match g {
        memory::ScrubGrant::Clean(v) => {
            assert_eq!(v.offset, PAGE_64K);
            assert!(
                covers(&engine.zeros, PAGE_64K),
                "frame 1 freed in the teardown window granted Clean with no zero; zeros={:?}",
                engine.zeros
            );
        }
        other => panic!(
            "frame 1 freed in the teardown window granted {other:?}; zeros={:?}",
            engine.zeros
        ),
    }
}

/// remove → free → next arm through `apply_scrub_release_table` and `prepare_dropped_boot`.
/// The window free cannot zero: the GPU object is gone. The next boot zeros, then arms.
#[test]
fn remove_free_next_arm_zeros_before_clean() {
    let (mut table, mut engine) = armed();
    channel::apply_scrub_release_table(&mut table, 7, true, true, None, &mut |b, l| {
        engine.video_scrub_sync_zero(7, b, l) == status::OK
    });
    if table.scrub_armed(7) {
        table.disarm_scrub(7);
    }
    assert!(!table.scrub_closed(7));
    assert!(table.scrub_dropped(7));
    engine.active = false;
    let zeros_before = engine.zeros.len();
    channel::scrub_freed_video(&mut table, &mut engine, 7, PAGE_64K, PAGE_64K, 0);
    assert_eq!(
        engine.zeros.len(),
        zeros_before,
        "window free must not zero"
    );
    assert!(table.has_parked(7));
    assert!(table.scrub_dropped(7));
    assert!(!table.scrub_closed(7));
    let ready = channel::prepare_dropped_boot(&mut table, 7, &mut |b, l| {
        engine.video_scrub_sync_zero(7, b, l) == status::OK
    });
    assert!(ready);
    assert!(covers(&engine.zeros, PAGE_64K));
    assert!(!table.scrub_dropped(7));
    assert!(!table.scrub_closed(7));
    assert!(!table.has_parked(7));
    engine.active = true;
    engine.fault = None;
    engine.sem = 0;
    engine.next_seq = 1;
    assert!(table.arm_scrub(7));
    let mut block = video_block();
    let g = gpu::grant_client_video(
        &mut table,
        &mut engine,
        7,
        &mut block,
        &frame_region(PAGE_64K),
        false,
    )
    .unwrap();
    assert_clean_at(g, PAGE_64K);
}

/// A blocked free is parked, including one taken while the semaphore is live.
/// A later collect must not retire it, and Rearm must zero it.
#[test]
fn rev6_live_seq_blocked_free_dropped_by_rearm() {
    let (mut table, mut engine) = armed();
    engine.refuse_keep_active = true;
    engine.fail_zeros = 2;
    channel::scrub_freed_video(&mut table, &mut engine, 7, 0, PAGE_64K, 0);
    assert!(table.video_held(7));
    assert!(engine.active);
    engine.fail_zeros = 1;
    // A gap, so two parked frees stay two spans. Adjacent parked spans coalesce.
    channel::scrub_freed_video(&mut table, &mut engine, 7, 2 * PAGE_64K, PAGE_64K, 0);
    assert_eq!(table.scrub_pending(7), 2);
    // Seq 1, not u32::MAX: the wrap-safe check treats MAX as not having reached 1.
    table.collect_scrubbed(7, 1);
    assert_eq!(
        table.scrub_pending(7),
        2,
        "live-seq frame was not parked; pending after collect"
    );
    let reached = engine.video_scrub_sample(7);
    rev6_rearm_teardown(&mut table, &mut engine, reached);
    rev6_fresh_boot(&mut table, &mut engine);
    let mut block = video_block();
    let g = gpu::grant_client_video(
        &mut table,
        &mut engine,
        7,
        &mut block,
        &frame_region(2 * PAGE_64K),
        false,
    )
    .unwrap();
    match g {
        memory::ScrubGrant::Clean(v) => {
            assert_eq!(v.offset, 2 * PAGE_64K);
            assert!(
                covers(&engine.zeros, 2 * PAGE_64K),
                "live-seq frame granted Clean with no zero; zeros={:?}",
                engine.zeros
            );
        }
        other => panic!("live-seq frame granted {other:?}; zeros={:?}", engine.zeros),
    }
}

/// A submit that retires the channel sets STATE_FAILED, so production `destruct_wait`
/// reports `waited = false`, which selects `Close` (not `Rearm`): teardown zeros the
/// unreached span, closes the GPU, and leaves the next boot on `Fallback`.
#[test]
fn rev6_unconsumed_retire_then_teardown_reports_waited() {
    let (mut table, mut engine) = armed();
    channel::scrub_freed_video(&mut table, &mut engine, 7, 0, PAGE_64K, 0);
    assert!(engine.active);
    engine.fail_submit_retire = true;
    engine.fail_zeros = 1;
    channel::scrub_freed_video(&mut table, &mut engine, 7, PAGE_64K, PAGE_64K, 0);
    assert!(!engine.active);
    assert_eq!(engine.fault, Some(true));
    assert_eq!(
        channel::scrub_release(false, true),
        channel::ScrubRelease::Close
    );
    channel::apply_scrub_release_table(&mut table, 7, false, true, None, &mut |b, l| {
        engine.video_scrub_sync_zero(7, b, l) == status::OK
    });
    assert!(
        covers_full(&engine.zeros, 0, PAGE_64K),
        "teardown must zero unreached frame 0; zeros={:?}",
        engine.zeros
    );
    assert!(table.scrub_closed(7));
    rev6_fresh_boot(&mut table, &mut engine);
    let g = grant(&mut table, &mut engine).unwrap();
    match g {
        memory::ScrubGrant::Fallback(v) => assert_eq!(v.offset, 0),
        other => panic!(
            "closed GPU after failed retire must grant Fallback, got {other:?}; zeros={:?}",
            engine.zeros
        ),
    }
}

/// A completed push is not CPU-zeroed again. The next boot still arms.
#[test]
fn rev6_control_clean_rearm_cycle() {
    let (mut table, mut engine) = armed();
    free_frame(&mut table, &mut engine);
    engine.sem = 1;
    rev6_rearm_teardown(&mut table, &mut engine, Some(1));
    assert!(engine.zeros.is_empty());
    assert!(!table.scrub_closed(7));
    rev6_fresh_boot(&mut table, &mut engine);
    let g = grant(&mut table, &mut engine).unwrap();
    assert_clean_at(g, 0);
    assert!(engine.zeros.is_empty());
}

/// Never armed: the free stays on the async path. It is not closed and not dropped.
#[test]
fn never_armed_free_stays_on_the_async_path() {
    let mut table: memory::Table = memory::Table::new();
    let mut engine = Scripted::live();
    engine.active = false;
    channel::scrub_freed_video(&mut table, &mut engine, 7, 0, PAGE_64K, 0);
    assert_eq!(engine.async_scrubs, [(0, PAGE_64K)]);
    assert!(!table.scrub_closed(7));
    assert!(!table.scrub_dropped(7));
    assert!(!table.has_parked(7));
    assert!(!table.scrub_armed(7));
}

/// A failed channel was not waited on, even when a wait would have succeeded.
/// Nothing submitted, on a live channel, was waited in the "nothing to wait" sense.
#[test]
fn failed_channel_teardown_is_not_waited() {
    assert!(!channel::scrub_destruct_waited(true, false, true));
    assert!(!channel::scrub_destruct_waited(true, false, false));
    assert!(channel::scrub_destruct_waited(false, true, true));
    assert!(!channel::scrub_destruct_waited(false, true, false));
    assert!(channel::scrub_destruct_waited(false, false, false));
}

/// The boot zero fails. The gpu stays closed, arm is refused, and the grant is Fallback.
#[test]
fn dropped_boot_zero_failure_stays_closed() {
    let (mut table, mut engine) = armed();
    channel::apply_scrub_release_table(&mut table, 7, true, true, None, &mut |_, _| true);
    engine.active = false;
    channel::scrub_freed_video(&mut table, &mut engine, 7, PAGE_64K, PAGE_64K, 0);
    assert!(table.has_parked(7));
    let ready = channel::prepare_dropped_boot(&mut table, 7, &mut |_, _| false);
    assert!(!ready);
    assert!(table.scrub_closed(7));
    assert!(!table.arm_scrub(7));
    engine.active = true;
    engine.fault = None;
    let g = grant(&mut table, &mut engine).unwrap();
    assert!(matches!(g, memory::ScrubGrant::Fallback(_)));
}

/// Blocker at frame 1, so a 2-frame noncontiguous alloc takes frames 0 and 2.
fn rev7_scattered_two_frames(table: &mut memory::Table) -> memory::Video {
    table
        .insert(memory::Object {
            client: 1,
            handle: 1,
            gpu: 7,
            size: PAGE_64K,
            backing: memory::Backing::Video {
                offset: PAGE_64K,
                bytes: PAGE_64K,
                page: PAGE_64K,
                pte_kind: 0,
                scatter_id: 0,
            },
            p2p: 0,
            device_read_only: false,
            duped: false,
        })
        .unwrap();
    let mut block = video_block();
    block[24..28].copy_from_slice(&(1u32 << 27).to_le_bytes());
    block[64..72].copy_from_slice(&(2 * PAGE_64K).to_le_bytes());
    let region = VideoRegion {
        base: 0,
        last: 3 * PAGE_64K - 1,
    };
    let v = table
        .video_alloc_for_arch(7, &mut block, &region, false)
        .unwrap();
    assert_ne!(v.scatter_id, 0, "probe setup: expected a scatter chain");
    v
}

fn rev7_frees(table: &mut memory::Table, engine: &mut Scripted, v: &memory::Video) {
    channel::release_video_final(
        table,
        engine,
        7,
        memory::Backing::Video {
            offset: v.offset,
            bytes: 2 * PAGE_64K,
            page: PAGE_64K,
            pte_kind: 0,
            scatter_id: v.scatter_id,
        },
    );
}

/// Every grant succeeds. A Clean frame is covered by a CPU zero or by a CE chunk
/// the semaphore has reached, both issued by this engine (this load). When
/// `require_clean` is true, `Fallback` is rejected so first-arm tests prove scrub-on-free
/// actually restored Clean grants.
fn rev7_assert_no_dirty_clean(
    table: &mut memory::Table,
    engine: &mut Scripted,
    frames: &[u64],
    require_clean: bool,
) {
    for &frame in frames {
        let mut block = video_block();
        let g = gpu::grant_client_video(table, engine, 7, &mut block, &frame_region(frame), false)
            .unwrap_or_else(|st| panic!("frame {frame}: grant failed {st:?}"));
        match g {
            memory::ScrubGrant::Clean(v) => {
                let mut combined: Vec<(u64, u64)> = engine.zeros.clone();
                for &(b, l, s) in &engine.submitted {
                    if s <= engine.sem {
                        combined.push((b, l));
                    }
                }
                assert!(
                    covers_full(&combined, v.offset, v.size),
                    "frame {frame} granted Clean without full zero coverage; zeros={:?} submitted={:?}",
                    engine.zeros,
                    engine.submitted
                );
            }
            memory::ScrubGrant::Fallback(v) => {
                assert!(
                    !require_clean,
                    "frame {frame} expected ScrubGrant::Clean, got Fallback({v:?})"
                );
            }
        }
    }
}

/// Armed, CE down, one CPU zero fails on the first piece of a scattered free.
/// The loop returns: the second piece is neither zeroed nor recorded.
#[test]
fn rev7_scattered_free_skips_pieces_after_failed_zero_armed_down() {
    let (mut table, mut engine) = armed();
    let v = rev7_scattered_two_frames(&mut table);
    engine.active = false;
    engine.fail_zeros = 1;
    rev7_frees(&mut table, &mut engine, &v);
    assert!(table.video_held(7));
    rev7_assert_no_dirty_clean(&mut table, &mut engine, &[0, 2 * PAGE_64K], false);
}

/// Same, on the active path: the submit is refused with the channel up and both
/// zeros of the first piece fail.
#[test]
fn rev7_scattered_free_skips_pieces_after_failed_zero_active() {
    let (mut table, mut engine) = armed();
    let v = rev7_scattered_two_frames(&mut table);
    engine.refuse_keep_active = true;
    engine.fail_zeros = 2;
    rev7_frees(&mut table, &mut engine, &v);
    assert!(table.video_held(7));
    rev7_assert_no_dirty_clean(&mut table, &mut engine, &[0, 2 * PAGE_64K], false);
}

/// Active CE with a live SCRUBBING span + a parked span from a refused submit whose
/// fallback CPU zero failed: recovery must zero only the parked span and clear the hold,
/// preserving the live SCRUBBING span so it is not dropped while the CE is still writing.
#[test]
fn active_ce_hold_recovery_preserves_inflight_scrubbing_spans() {
    let (mut table, mut engine) = armed();
    // Queue a live SCRUBBING span at offset 0 (seq 1, not yet reached by semaphore).
    channel::scrub_freed_video(&mut table, &mut engine, 7, 0, PAGE_64K, 0);
    assert_eq!(engine.submitted, [(0, PAGE_64K, 1)]);
    assert_eq!(table.scrub_pending(7), 1);

    // Second free at PAGE_64K: submit refused while channel stays active, both sync-zero attempts fail.
    engine.refuse_keep_active = true;
    engine.fail_zeros = 2;
    channel::scrub_freed_video(&mut table, &mut engine, 7, PAGE_64K, PAGE_64K, 0);
    assert!(table.video_held(7));
    assert!(table.has_parked(7));

    // Next alloc triggers settle_scrub_fault: parked span at PAGE_64K is CPU-zeroed,
    // hold is cleared, CE remains armed, and live SCRUBBING span at 0 is NOT CPU-zeroed
    // or dropped prematurely (alloc of 0 waits for seq 1).
    engine.refuse_keep_active = false;
    let mut block = video_block();
    let g = gpu::grant_client_video(
        &mut table,
        &mut engine,
        7,
        &mut block,
        &frame_region(PAGE_64K),
        false,
    )
    .unwrap();
    assert_clean_at(g, PAGE_64K);
    assert!(!table.video_held(7));
    assert!(!table.has_parked(7));
    assert_eq!(engine.zeros, [(PAGE_64K, PAGE_64K)]);
    assert_eq!(table.scrub_pending(7), 1);

    // Allocating offset 0 must wait for CE seq 1 (proving the SCRUBBING span survived).
    let mut block2 = video_block();
    let g0 = gpu::grant_client_video(
        &mut table,
        &mut engine,
        7,
        &mut block2,
        &frame_region(0),
        false,
    )
    .unwrap();
    assert_clean_at(g0, 0);
    assert_eq!(engine.waits, [1]);
}

/// `zero_granted_video` returns `Ok(())` when the engine zeroes the span and `Err` when
/// zeroing fails, so modeset and client Fallback paths never publish unzeroed frames.
#[test]
fn zero_granted_video_reports_success_and_failure() {
    let (mut table, mut engine) = armed();
    let v = rev7_scattered_two_frames(&mut table);
    let channels = channel::Table::new();
    assert!(channel::zero_granted_video(&table, &mut engine, &channels, 7, &v, 0).is_ok());

    engine.fail_zeros = 1;
    assert!(channel::zero_granted_video(&table, &mut engine, &channels, 7, &v, 0).is_err());
}

/// Four frames of client heap.
fn rev10_heap() -> VideoRegion {
    VideoRegion {
        base: 0,
        last: 4 * PAGE_64K - 1,
    }
}

/// The kernel's submit: one CE submit per free gap, then each noted chunk.
fn heap_zero(table: &mut memory::Table, engine: &mut Scripted) -> bool {
    channel::zero_client_heap(table, 7, rev10_heap(), &mut |b, l, note| {
        if !engine.video_scrub_submit(7, b, l) {
            return false;
        }
        let n = engine.video_scrub_chunks(7);
        (0..n).all(|i| {
            let (cb, cl, seq) = engine.video_scrub_chunk(7, i);
            note(cb, cl, seq)
        })
    })
}

/// `start_client_heap_scrub` on a fresh `Ga10xGpu`: arm, then queue the heap zero.
fn rev10_boot(table: &mut memory::Table, engine: &mut Scripted) -> bool {
    table.arm_scrub(7) && heap_zero(table, engine)
}

/// (i) A new table arms over VRAM it has no record of. Before this load's heap zero
/// is queued, a grant is Fallback, which the caller zeros.
#[test]
fn rev10_fresh_arm_before_heap_zero_is_not_clean() {
    let mut table = memory::Table::new();
    let mut engine = Scripted::live();
    assert!(table.arm_scrub(7));
    assert!(!table.heap_zeroed(7));
    let g = grant(&mut table, &mut engine).unwrap();
    assert!(
        matches!(g, memory::ScrubGrant::Fallback(_)),
        "fresh arm granted {g:?} before the heap zero"
    );
}

/// (ii) The heap zero is queued as SCRUBBING spans. The first grant waits for its
/// seq, then Clean grants resume with no wait and no CPU zero.
#[test]
fn rev10_heap_zero_then_clean_after_its_seq() {
    let mut table = memory::Table::new();
    let mut engine = Scripted::live();
    assert!(rev10_boot(&mut table, &mut engine));
    assert!(table.heap_zeroed(7));
    assert_eq!(engine.submitted, [(0, 4 * PAGE_64K, 1)]);
    let g = grant(&mut table, &mut engine).unwrap();
    assert_clean_at(g, 0);
    assert_eq!(engine.waits, [1]);
    let mut block = video_block();
    let g = gpu::grant_client_video(
        &mut table,
        &mut engine,
        7,
        &mut block,
        &frame_region(PAGE_64K),
        false,
    )
    .unwrap();
    assert_clean_at(g, PAGE_64K);
    assert_eq!(engine.waits, [1]);
    assert!(engine.zeros.is_empty());
}

/// (iii) Load 1 closes the gpu. A free then fails its CPU zero (`ga10x::get` is
/// None) and is not recorded. Load 2's table is new, and that frame is still dirty.
#[test]
fn rev10_free_after_close_is_zeroed_by_the_next_load() {
    let (mut table, mut engine) = armed();
    table.disarm_scrub(7);
    engine.active = false;
    engine.fail_zeros = 1;
    channel::scrub_freed_video(&mut table, &mut engine, 7, PAGE_64K, PAGE_64K, 0);
    assert!(engine.zeros.is_empty());
    assert_eq!(table.scrub_pending(7), 0);
    let mut table = memory::Table::new();
    let mut engine = Scripted::live();
    assert!(rev10_boot(&mut table, &mut engine));
    rev7_assert_no_dirty_clean(&mut table, &mut engine, &[PAGE_64K], true);
}

/// (iv) A never-armed gpu keeps the async free path, a no-op in the kernel. The
/// next load arms and must zero that frame before a Clean grant.
#[test]
fn rev10_never_armed_free_is_zeroed_by_the_next_load() {
    let mut table: memory::Table = memory::Table::new();
    let mut engine = Scripted::live();
    engine.active = false;
    channel::scrub_freed_video(&mut table, &mut engine, 7, PAGE_64K, PAGE_64K, 0);
    assert_eq!(engine.async_scrubs, [(PAGE_64K, PAGE_64K)]);
    let mut table = memory::Table::new();
    let mut engine = Scripted::live();
    assert!(rev10_boot(&mut table, &mut engine));
    rev7_assert_no_dirty_clean(&mut table, &mut engine, &[PAGE_64K], true);
}

/// (iv) Same load: the first boot did not arm, then a later boot does.
#[test]
fn rev10_never_armed_free_is_zeroed_by_a_later_first_arm() {
    let mut table: memory::Table = memory::Table::new();
    let mut engine = Scripted::live();
    engine.active = false;
    channel::scrub_freed_video(&mut table, &mut engine, 7, PAGE_64K, PAGE_64K, 0);
    engine.active = true;
    assert!(rev10_boot(&mut table, &mut engine));
    rev7_assert_no_dirty_clean(&mut table, &mut engine, &[PAGE_64K], true);
}

/// A live object is not zeroed under its owner. Only the gaps are submitted.
#[test]
fn rev10_heap_zero_skips_live_allocations() {
    let mut table = memory::Table::new();
    let mut engine = Scripted::live();
    let v = rev7_scattered_two_frames(&mut table);
    table
        .insert(memory::Object {
            client: 1,
            handle: 2,
            gpu: 7,
            size: 2 * PAGE_64K,
            backing: memory::Backing::Video {
                offset: v.offset,
                bytes: 2 * PAGE_64K,
                page: PAGE_64K,
                pte_kind: 0,
                scatter_id: v.scatter_id,
            },
            p2p: 0,
            device_read_only: false,
            duped: false,
        })
        .unwrap();
    assert!(rev10_boot(&mut table, &mut engine));
    assert_eq!(engine.submitted, [(3 * PAGE_64K, PAGE_64K, 1)]);
}

/// A drop that is not a suspend or a remove (a failed boot's teardown) and the next boot
/// in the same load do not zero the heap again.
#[test]
fn rev10_heap_zero_runs_once_per_load() {
    let mut table = memory::Table::new();
    let mut engine = Scripted::live();
    assert!(rev10_boot(&mut table, &mut engine));
    assert_eq!(engine.submitted.len(), 1);
    engine.sem = 1;
    rev6_rearm_teardown(&mut table, &mut engine, Some(1));
    rev6_fresh_boot(&mut table, &mut engine);
    assert!(table.scrub_armed(7));
    assert_eq!(engine.submitted.len(), 1);
}

/// HIGH-1: unbind (waited teardown, then `nv_rs_rmapi_gpu_remove`), another driver writes
/// VRAM, bind again at the same BDF in the same load. The new card has the same id. Its
/// first arm must queue the heap zero again; before that, a grant is Fallback.
#[test]
fn rev11_rebind_zeroes_the_heap_again() {
    let mut table = memory::Table::new();
    let mut engine = Scripted::live();
    assert!(rev10_boot(&mut table, &mut engine));
    engine.sem = 1;
    rev6_rearm_teardown(&mut table, &mut engine, Some(1));
    table.forget_heap_zeroed(7);
    assert!(!table.heap_zeroed(7));
    assert!(!table.scrub_closed(7));
    // The new Ga10xGpu: a new channel, seqs restart.
    let mut engine = Scripted::live();
    assert!(channel::prepare_dropped_boot(&mut table, 7, &mut |b, l| {
        engine.video_scrub_sync_zero(7, b, l) == status::OK
    }));
    assert!(table.arm_scrub(7));
    let g = grant(&mut table, &mut engine).unwrap();
    assert!(
        matches!(g, memory::ScrubGrant::Fallback(_)),
        "rebound card granted {g:?} before its heap zero"
    );
    assert!(heap_zero(&mut table, &mut engine));
    assert_eq!(engine.submitted, [(0, 4 * PAGE_64K, 1)]);
    let g = grant(&mut table, &mut engine).unwrap();
    assert_clean_at(g, 0);
    assert_eq!(engine.waits, [1]);
    rev7_assert_no_dirty_clean(&mut table, &mut engine, &[PAGE_64K, 3 * PAGE_64K], true);
}

/// MED-A: hibernate, another OS writes VRAM, resume. `nv_rs_gpu_pm_suspend_cleanup` ends
/// the `Ga10xGpu` (a waited stop, the card stays bound) and forgets the heap zero. The
/// resume boot must queue the heap zero again; before that, a grant is Fallback.
#[test]
fn rev12_resume_zeroes_the_heap_again() {
    let mut table = memory::Table::new();
    let mut engine = Scripted::live();
    assert!(rev10_boot(&mut table, &mut engine));
    engine.sem = 1;
    channel::apply_scrub_release_table(&mut table, 7, true, true, Some(1), &mut |b, l| {
        engine.video_scrub_sync_zero(7, b, l) == status::OK
    });
    table.forget_heap_zeroed(7);
    assert!(!table.heap_zeroed(7));
    assert!(!table.scrub_closed(7));
    let mut engine = Scripted::live();
    if table.scrub_armed(7) {
        table.disarm_scrub(7);
    }
    assert!(channel::prepare_dropped_boot(&mut table, 7, &mut |b, l| {
        engine.video_scrub_sync_zero(7, b, l) == status::OK
    }));
    assert!(table.arm_scrub(7));
    let g = grant(&mut table, &mut engine).unwrap();
    assert!(
        matches!(g, memory::ScrubGrant::Fallback(_)),
        "resumed card granted {g:?} before its heap zero"
    );
    assert!(heap_zero(&mut table, &mut engine));
    assert_eq!(engine.submitted, [(0, 4 * PAGE_64K, 1)]);
    let g = grant(&mut table, &mut engine).unwrap();
    assert_clean_at(g, 0);
    assert_eq!(engine.waits, [1]);
    rev7_assert_no_dirty_clean(&mut table, &mut engine, &[PAGE_64K, 3 * PAGE_64K], true);
}

/// Forgetting one gpu keeps another gpu's heap zero.
#[test]
fn rev11_forget_heap_zeroed_keeps_other_gpus() {
    let mut table: memory::Table = memory::Table::new();
    assert!(table.note_heap_zeroed(7));
    assert!(table.note_heap_zeroed(9));
    table.forget_heap_zeroed(7);
    assert!(!table.heap_zeroed(7));
    assert!(table.heap_zeroed(9));
}

/// A submit that fails closes the gpu. Grants stay Fallback for the load.
#[test]
fn rev10_failed_heap_zero_closes_and_falls_back() {
    let mut table = memory::Table::new();
    let mut engine = Scripted::live();
    engine.fail_submit_retire = true;
    assert!(!rev10_boot(&mut table, &mut engine));
    assert!(table.scrub_closed(7));
    assert!(!table.scrub_armed(7));
    assert!(!table.heap_zeroed(7));
    assert_eq!(table.scrub_pending(7), 0);
    engine.active = true;
    engine.fault = None;
    let g = grant(&mut table, &mut engine).unwrap();
    assert!(matches!(g, memory::ScrubGrant::Fallback(_)));
}

/// #1272 meets scrub-on-free, armed CE: a frame freed while a dynamic BAR1 translation
/// still reaches it is neither scrubbed nor granted, and no alloc waits on the CE for a
/// fit only that frame could give. Once the pin retires, the next grant scrubs it on the
/// CE, once, and it is Clean only after that seq.
#[test]
fn bar1_pinned_free_is_held_until_the_pin_retires() {
    let (mut table, mut engine) = armed();
    engine.pins.push((0, PAGE_64K));
    free_frame(&mut table, &mut engine);
    assert!(engine.submitted.is_empty(), "pinned VRAM went to the CE");
    assert!(engine.zeros.is_empty(), "pinned VRAM was CPU-zeroed");
    assert!(table.has_pinned(7));
    // A placement with no engine in hand, before any grant loaded the pins, sees the
    // pinned span itself as occupied.
    let mut block = video_block();
    assert_eq!(
        table.video_alloc(7, &mut block, &region()).err(),
        Some(status::NO_MEMORY)
    );
    // A live scrub of another frame must not be waited for: it cannot free frame 0.
    channel::scrub_freed_video(&mut table, &mut engine, 7, PAGE_64K, PAGE_64K, 0);
    assert_eq!(engine.submitted, [(PAGE_64K, PAGE_64K, 1)]);
    assert_eq!(grant(&mut table, &mut engine), Err(status::NO_MEMORY));
    assert!(
        engine.waits.is_empty(),
        "waited on a seq that leaves frame 0 pinned"
    );
    assert_eq!(engine.submitted, [(PAGE_64K, PAGE_64K, 1)]);
    assert!(engine.zeros.is_empty());
    engine.unpin_on_retry = true;
    let g = grant(&mut table, &mut engine).unwrap();
    assert_clean_at(g, 0);
    assert_eq!(
        engine.submitted,
        [(PAGE_64K, PAGE_64K, 1), (0, PAGE_64K, 2)]
    );
    assert_eq!(engine.waits, [2]);
    assert!(engine.zeros.is_empty());
    assert!(!table.has_pinned(7));
}

/// A pinned span occupies during a probe too, loaded pin list or not. Its seq is 0, so
/// without that a reached seq would hide it and the alloc would wait for a fit it cannot get.
#[test]
fn pinned_span_occupies_during_a_probe() {
    let (mut table, _engine) = armed();
    assert!(table.mark_pinned(7, 0, PAGE_64K));
    assert!(table.mark_scrubbing(7, PAGE_64K, PAGE_64K, 1));
    let mut waits = Vec::new();
    let mut block = video_block();
    let r = table.alloc_video_scrubbed(7, &mut block, &region(), false, &mut |wait| {
        if let Some(seq) = wait {
            waits.push(seq);
        }
        Some(wait.unwrap_or(0))
    });
    assert_eq!(r, Err(status::NO_MEMORY));
    assert!(waits.is_empty(), "waited on {waits:?} for a pinned frame");
}

/// #1272 meets the async path (never armed, master's `async_scrub_video_memory` hook):
/// the hook is skipped while pinned, as on master, and the frame is not reused. The
/// next grant after the pin retires runs the hook and may place there (Fallback zeroes).
#[test]
fn bar1_pinned_free_on_the_async_path_is_released_by_the_next_grant() {
    let mut table: memory::Table = memory::Table::new();
    let mut engine = Scripted::live();
    engine.active = false;
    engine.pins.push((0, PAGE_64K));
    channel::scrub_freed_video(&mut table, &mut engine, 7, 0, PAGE_64K, 0);
    assert!(
        engine.async_scrubs.is_empty(),
        "pinned VRAM went to the async hook"
    );
    assert!(table.has_pinned(7));
    assert!(!table.scrub_armed(7) && !table.scrub_closed(7));
    assert_eq!(grant(&mut table, &mut engine), Err(status::NO_MEMORY));
    engine.unpin_on_retry = true;
    let g = grant(&mut table, &mut engine).unwrap();
    assert!(
        matches!(g, memory::ScrubGrant::Fallback(v) if v.offset == 0),
        "expected Fallback at 0, got {g:?}"
    );
    assert_eq!(engine.async_scrubs, [(0, PAGE_64K)]);
    assert!(!table.has_pinned(7));
}

/// The load-time heap zero leaves a pinned frame to its own release.
#[test]
fn heap_zero_skips_a_pinned_frame() {
    let mut table = memory::Table::new();
    let mut engine = Scripted::live();
    engine.pins.push((PAGE_64K, PAGE_64K));
    channel::scrub_freed_video(&mut table, &mut engine, 7, PAGE_64K, PAGE_64K, 0);
    assert!(table.has_pinned(7));
    assert!(rev10_boot(&mut table, &mut engine));
    assert_eq!(
        engine.submitted,
        [(0, PAGE_64K, 1), (2 * PAGE_64K, 2 * PAGE_64K, 2)]
    );
    assert!(table.has_pinned(7));
}

/// A waited teardown drops the channel's spans, not a pinned one: the next boot keeps
/// `heap_zeroed`, so a dropped pinned span would come back Clean without a zero.
#[test]
fn pinned_span_survives_a_waited_teardown() {
    let (mut table, mut engine) = armed();
    engine.pins.push((0, PAGE_64K));
    free_frame(&mut table, &mut engine);
    rev6_rearm_teardown(&mut table, &mut engine, Some(0));
    assert!(!table.scrub_armed(7));
    assert!(table.has_pinned(7));
    assert!(engine.zeros.is_empty());
    assert!(
        table.arm_scrub(7),
        "a pinned span must not block the next arm"
    );
    assert_eq!(grant(&mut table, &mut engine), Err(status::NO_MEMORY));
}

/// R2 HIGH-1. Pinned frees of frames 2, 0, 1 coalesce into slots [1F, 3F) then [0, 1F): the
/// covering slot comes after the inner one. The heap zero must still submit frame 3, the one
/// free frame no pin covers, and not report the whole gap as pinned.
#[test]
fn heap_zero_clips_pinned_spans_in_any_slot_order() {
    let mut table = memory::Table::new();
    let mut engine = Scripted::live();
    engine.pins.push((0, 3 * PAGE_64K));
    for frame in [2u64, 0, 1] {
        channel::scrub_freed_video(&mut table, &mut engine, 7, frame * PAGE_64K, PAGE_64K, 0);
    }
    assert!(table.has_pinned(7));
    assert!(rev10_boot(&mut table, &mut engine));
    assert_eq!(engine.submitted, [(3 * PAGE_64K, PAGE_64K, 1)]);
    assert!(table.heap_zeroed(7));
}

/// R2 HIGH-1, the other edge. A pin on the last frame: the run before it is zeroed, and
/// the gap that is all pin is skipped, not submitted as an empty or wrapped run.
#[test]
fn heap_zero_stops_at_a_pin_on_the_last_frame() {
    let mut table = memory::Table::new();
    let mut engine = Scripted::live();
    engine.pins.push((3 * PAGE_64K, PAGE_64K));
    channel::scrub_freed_video(&mut table, &mut engine, 7, 3 * PAGE_64K, PAGE_64K, 0);
    assert!(rev10_boot(&mut table, &mut engine));
    assert_eq!(engine.submitted, [(0, 3 * PAGE_64K, 1)]);
    assert!(table.heap_zeroed(7));
}

/// R2 MED-2, Held at entry. A free while the client may still be writing is blocked, but a
/// piece under a BAR1 pin is recorded pinned, not parked: recovery must not zero it.
#[test]
fn held_free_of_a_pinned_piece_stays_pinned_not_parked() {
    let (mut table, mut engine) = armed();
    engine.pins.push((0, PAGE_64K));
    engine.unclean = true;
    free_frame(&mut table, &mut engine);
    assert!(table.video_held(7));
    assert!(
        table.has_pinned(7),
        "blocked pinned piece was not recorded pinned"
    );
    assert!(!table.has_parked(7), "blocked pinned piece was parked");
    engine.unclean = false;
    assert_eq!(grant(&mut table, &mut engine), Err(status::NO_MEMORY));
    assert!(
        !covers(&engine.zeros, 0),
        "recovery zeroed a pinned frame: {:?}",
        engine.zeros
    );
    assert!(table.has_pinned(7));
}

/// R2 MED-2, failed zero. A scattered free with one piece under a pin and one piece whose CPU
/// zero fails blocks the whole free. Recovery zeros the failed piece and leaves the pinned one.
#[test]
fn failed_zero_of_a_scattered_free_keeps_the_pinned_piece_pinned() {
    let (mut table, mut engine) = armed();
    let v = rev7_scattered_two_frames(&mut table);
    engine.active = false;
    engine.pins.push((0, PAGE_64K));
    engine.fail_zeros = 1;
    rev7_frees(&mut table, &mut engine, &v);
    assert!(table.video_held(7));
    assert!(table.has_pinned(7));
    assert!(!overlaps_any(&engine.zeros, 0, PAGE_64K));
    let mut block = video_block();
    let g = gpu::grant_client_video(
        &mut table,
        &mut engine,
        7,
        &mut block,
        &frame_region(2 * PAGE_64K),
        false,
    )
    .expect("recovery must clear hold and make frame 2 allocatable");
    assert_clean_at(g, 2 * PAGE_64K);
    assert!(
        !overlaps_any(&engine.zeros, 0, PAGE_64K),
        "recovery zeroed the pinned piece: {:?}",
        engine.zeros
    );
    assert!(covers_full(&engine.zeros, 2 * PAGE_64K, PAGE_64K));
    assert!(table.has_pinned(7));
}

/// R2 LOW-3. A pinned span stays occupied until a grant releases it, so the heap counts must
/// still include it after the pin itself has retired.
#[test]
fn heap_stats_count_a_pinned_span_after_the_pin_retires() {
    let (mut table, mut engine) = armed();
    engine.pins.push((0, PAGE_64K));
    free_frame(&mut table, &mut engine);
    engine.pins.clear();
    let heap = memory::Extent {
        base: 0,
        last: 4 * PAGE_64K - 1,
    };
    assert_eq!(
        table.video_heap_stats_with_base_and_engine(&mut engine, 7, heap),
        Ok((PAGE_64K, 3 * PAGE_64K, PAGE_64K))
    );
    assert_eq!(
        table.video_allocated_bytes_with_engine(&mut engine, 7),
        Ok(PAGE_64K)
    );
}
