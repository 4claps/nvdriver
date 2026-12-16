use super::*;
use crate::rmapi::mem_mapper::{classify_mm_map_result, MemMapperNode, MemMapperQueue};
use crate::rmapi::node::MemMapperMapPin;
use nv_rs_abi::NvStatus;

const GPU: u32 = 0x110f;
const PHYS: u32 = 0x3e01;
const DMA: u32 = 0x202;
const PDB: u64 = 0x5000_0000;
const SPACE: u64 = 77;
const VA: u64 = 0x2_0000_0000;
const SPAN: u64 = 0x2000;

struct MapperFixture {
    node: Box<Node>,
    os: TestOs,
    engine: TestEngine,
    who: Caller,
    client: u32,
    device: u32,
}

impl MapperFixture {
    fn new() -> Self {
        let mut node = Box::new(Node::new());
        node.gpus.add(ga106(0, GPU)).unwrap();
        node.gpu_open(0).unwrap();
        let who = caller(314, true, 1);
        let client = root(&mut node, &who);
        let (st, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &device_block(client));
        assert_eq!(st, 0);
        let mut f = Self {
            node,
            os: TestOs::default(),
            engine: TestEngine::active(),
            who,
            client,
            device,
        };
        f.sysmem(PHYS);
        f
    }

    fn alloc(&mut self, parent: u32, handle: u32, class: u32, params: &mut [u8]) {
        assert_eq!(
            alloc_with(
                &mut self.node,
                &mut self.os,
                &mut self.engine,
                self.who,
                self.client,
                parent,
                handle,
                class,
                params
            ),
            0
        );
    }

    fn sysmem(&mut self, handle: u32) {
        let mut params = [0; memory::PARAMS];
        params[..4].copy_from_slice(&0x1234u32.to_le_bytes());
        params[24..28].copy_from_slice(&(1u32 << 25).to_le_bytes());
        params[64..72].copy_from_slice(&0x4000u64.to_le_bytes());
        self.alloc(self.device, handle, memory::CLASS_SYSTEM, &mut params);
    }

    fn free(&mut self, parent: u32, handle: u32) {
        let mut top = [0u8; 16];
        top[0..4].copy_from_slice(&self.client.to_le_bytes());
        top[4..8].copy_from_slice(&parent.to_le_bytes());
        top[8..12].copy_from_slice(&handle.to_le_bytes());
        assert_eq!(
            run_escape(
                &mut self.node,
                &mut self.os,
                &mut self.engine,
                self.who,
                escape::RM_FREE,
                &mut top,
                &mut []
            ),
            0
        );
        assert_eq!(word(&top, 12), 0);
    }

    fn phys(&self, handle: u32) -> memory::Object {
        self.node.classes.memory.find(self.client, handle).unwrap()
    }

    fn admit(
        &mut self,
        client: u32,
        dma: u32,
        va: u64,
        phys: u32,
    ) -> Result<MemMapperMapPin, NvStatus> {
        self.admit_in_space(client, dma, PDB, SPACE, va, phys)
    }

    fn admit_in_space(
        &mut self,
        client: u32,
        dma: u32,
        pdb: u64,
        space: u64,
        va: u64,
        phys: u32,
    ) -> Result<MemMapperMapPin, NvStatus> {
        let phys = self.phys(phys);
        self.node.admit_mem_mapper_dma_map(
            &mut self.os,
            &mut self.engine,
            client,
            dma,
            GPU,
            pdb,
            space,
            va,
            SPAN,
            phys.gpu,
            phys.size,
            phys.backing,
        )
    }

    fn record(&mut self, pin: MemMapperMapPin, touched: u64) {
        self.node
            .record_unconfirmed_dma_map(&mut self.os, &mut self.engine, pin, touched, false);
    }

    fn record_live_dma_map(&mut self) -> DmaMapRecord {
        let phys = self.phys(PHYS);
        assert!(self.node.classes.memory.pin_export(phys.gpu, phys.backing));
        let record = DmaMapRecord {
            client: self.client,
            dma: DMA,
            memory: PHYS,
            resolved_mem: PHYS,
            gpu: GPU,
            space_pdb: PDB,
            space_id: SPACE,
            va: VA,
            size: SPAN,
            phys_gpu: phys.gpu,
            phys_size: phys.size,
            phys_backing: Some(phys.backing),
            pending_cleanup: false,
            hw_mapped: true,
            mem_mapper_cleanup: false,
            dma_sparse: false,
        };
        assert_eq!(self.node.classes.record_dma_map(record), Ok(None));
        record
    }

    fn release(&mut self, pin: MemMapperMapPin) {
        self.node
            .release_mem_mapper_map_pin(&mut self.os, &mut self.engine, pin);
    }

    fn backing_pages(&self) -> OsToken {
        let Backing::System { pages, .. } = self.phys(PHYS).backing else {
            panic!("expected system memory");
        };
        pages
    }

    fn recover(&mut self, gpu: u32, hardware_quiesced: bool) {
        self.node.recover_mem_mapper_map_pins(
            &mut self.os,
            &mut self.engine,
            gpu,
            hardware_quiesced,
        );
    }
}

#[test]
fn round13_mem_mapper_unconfirmed_dma_map_pins_backing_until_drain() {
    let mut f = MapperFixture::new();
    let log = DmaCleanupLog::default();
    f.os.dma_cleanup_log = Some(log.clone());
    f.engine.dma_cleanup_log = Some(log.clone());
    let pages = f.backing_pages();
    let pin = f.admit(f.client, DMA, VA, PHYS).unwrap();
    f.record(pin, 0x1000);

    f.engine.fail_unmap = true;
    f.free(f.device, PHYS);
    assert!(log.borrow().is_empty());

    f.engine.fail_unmap = false;
    let mut bound = Bound {
        classes: &mut f.node.classes,
        gpus: &mut f.node.gpus,
        os: &mut f.os,
        engine: &mut f.engine,
        nested: &mut [],
    };
    bound.drain_pending_unmap_cleanups();
    assert_eq!(
        *log.borrow(),
        [
            DmaCleanupEvent::Unmap(GPU, PDB, SPACE, VA, 0x1000),
            DmaCleanupEvent::Free(pages)
        ]
    );
}

#[test]
fn round14_mem_mapper_overlapping_map_blocked_until_pending_cleanup_retires() {
    let mut f = MapperFixture::new();
    let pages = f.backing_pages();
    let pin = f.admit(f.client, DMA, VA, PHYS).unwrap();
    f.record(pin, SPAN);
    f.engine.fail_unmap = true;
    f.free(f.device, PHYS);
    f.sysmem(PHYS);

    let blocked = f.admit(f.client, DMA, VA + 0x1000, PHYS);
    assert_eq!(blocked, Err(status::BUSY_RETRY));
    assert_eq!(
        classify_mm_map_result(blocked.map(|_| ()).map_err(|st| (st, true))),
        Ok(false)
    );
    assert!(!f.os.freed_pages.contains(&pages));
    assert!(f.engine.unmap_space_ids.is_empty());

    let pin = f.admit(f.client, DMA, VA + SPAN, PHYS).unwrap();
    assert_eq!(f.node.classes.memory.export_pin_count(), 2);
    f.release(pin);
    assert_eq!(f.node.classes.memory.export_pin_count(), 1);

    f.engine.fail_unmap = false;
    let pin = f.admit(f.client, DMA, VA + 0x1000, PHYS).unwrap();
    f.release(pin);
    assert_eq!(f.node.classes.memory.export_pin_count(), 0);
    assert_eq!(f.os.freed_pages, [pages]);
    assert_eq!(f.engine.unmap_space_ids, [(GPU, PDB, SPACE, VA, SPAN)]);
}

#[test]
fn round15_mem_mapper_rejects_live_dma_map_overlap_and_matches_shared_space_id() {
    let mut f = MapperFixture::new();
    let record = f.record_live_dma_map();
    assert_eq!(
        f.admit(f.client, DMA + 1, VA + 0x1000, PHYS),
        Err(status::INVALID_ARGUMENT)
    );
    assert_eq!(
        f.node.classes.find_dma_map(f.client, DMA, PHYS, VA),
        Some(record)
    );
    assert_eq!(f.node.classes.memory.export_pin_count(), 1);
    let independent = f
        .admit_in_space(f.client + 1, DMA + 1, PDB, SPACE + 1, VA, PHYS)
        .unwrap();
    f.release(independent);

    let pin = f.admit(f.client, DMA, VA + SPAN, PHYS).unwrap();
    let pins = f.node.classes.memory.export_pin_count();
    let calls = f.node.classes.memory.pin_export_calls;
    assert_eq!(pins, 2);
    f.node.classes.fail_dma_map_record = true;
    f.record(pin, SPAN);
    assert_eq!(f.node.classes.memory.export_pin_count(), pins);
    assert_eq!(f.node.classes.memory.pin_export_calls, calls);

    f.engine.fail_unmap = true;
    assert_eq!(
        f.admit(f.client + 1, DMA + 1, VA + SPAN, PHYS),
        Err(status::BUSY_RETRY)
    );
}

#[test]
fn mem_mapper_unmap_rejects_live_rmapi_dma_overlap_and_allows_sparse_mapper_ranges() {
    let mut f = MapperFixture::new();
    let record = f.record_live_dma_map();
    for dma in [DMA, DMA + 1] {
        assert_eq!(
            f.node.check_mem_mapper_dma_ownership(
                f.client,
                dma,
                GPU,
                PDB,
                SPACE,
                VA + 0x1000..VA + SPAN,
            ),
            Err(status::INVALID_ARGUMENT)
        );
    }

    let adjacent = VA + SPAN;
    let pin = f.admit(f.client, DMA, adjacent, PHYS).unwrap();
    assert_eq!(
        f.node.complete_mem_mapper_dma_map(&mut f.os, &mut f.engine, pin, true, Ok(())),
        Ok(true)
    );
    assert_eq!(
        f.node.check_mem_mapper_dma_ownership(f.client, DMA, GPU, PDB, SPACE, adjacent..adjacent + SPAN),
        Ok(())
    );
    assert_eq!(f.node.classes.find_dma_map(f.client, DMA, PHYS, VA), Some(record));
    assert_eq!(f.node.classes.memory.export_pin_count(), 1);
}

#[test]
fn mem_mapper_admission_rejects_orphan_quarantined_ranges() {
    let mut f = MapperFixture::new();
    f.node
        .classes
        .memory
        .insert(memory::Object {
            client: 0,
            handle: 0,
            gpu: GPU,
            size: SPAN,
            backing: Backing::QuarantinedVirtual {
                space_pdb: PDB,
                space_id: SPACE,
                range: memory::Extent {
                    base: VA,
                    last: VA + SPAN - 1,
                },
            },
            p2p: 0,
            device_read_only: false,
            duped: false,
        })
        .unwrap();

    assert_eq!(
        f.admit(f.client, DMA, VA + 0x1000, PHYS),
        Err(status::INVALID_ARGUMENT)
    );
    assert_eq!(f.node.classes.memory.export_pin_count(), 0);

    let adjacent = f.admit(f.client, DMA, VA + SPAN, PHYS).unwrap();
    f.release(adjacent);
    let independent = f
        .admit_in_space(f.client, DMA, PDB + 0x1000, SPACE + 1, VA, PHYS)
        .unwrap();
    f.release(independent);
}

#[test]
fn mem_mapper_map_pin_releases_backing_only_after_the_last_reference() {
    let mut f = MapperFixture::new();
    let pages = f.backing_pages();
    let pin = f.admit(f.client, DMA, VA, PHYS).unwrap();
    f.release(pin);
    assert!(f.os.freed_pages.is_empty());

    let pin = f.admit(f.client, DMA, VA, PHYS).unwrap();
    f.free(f.device, PHYS);
    assert!(f.os.freed_pages.is_empty());
    f.release(pin);
    assert_eq!(f.node.classes.memory.export_pin_count(), 0);
    assert_eq!(f.os.freed_pages, [pages]);
}

#[test]
fn mem_mapper_sync_timeout_aborts_fifo_and_transfers_unconfirmed_rollback_pin() {
    for rollback_confirmed in [true, false] {
        let mut f = MapperFixture::new();
        let pages = f.backing_pages();
        let pin = f.admit(f.client, DMA, VA, PHYS).unwrap();
        let mut queue = MemMapperQueue::with_max_size(2);
        let mut pool = [MemMapperNode::EMPTY; 2];
        let mut pending = 0;
        for op_type in [1, 4] {
            assert!(queue.push(&mut pool, &mut pending, MemMapperNode {
                op_type,
                ..MemMapperNode::EMPTY
            }));
        }
        f.engine.fail_unmap = true;
        f.free(f.device, PHYS);
        assert!(f.os.freed_pages.is_empty());

        let result = f.node.complete_mem_mapper_dma_map(
            &mut f.os,
            &mut f.engine,
            pin,
            false,
            Err((status::TIMEOUT, 0x1000, rollback_confirmed)),
        );

        assert_eq!(result, Err(status::TIMEOUT.0));
        assert!(!queue.apply_op_outcome(&mut pool, &mut pending, result));
        assert_eq!(queue.failed_status, status::TIMEOUT.0);
        assert!(queue.peek(&pool).is_none());
        assert_eq!(pending, 0);
        assert_eq!(f.node.classes.memory.export_pin_count(), usize::from(!rollback_confirmed));
        assert_eq!(f.os.freed_pages.contains(&pages), rollback_confirmed);
        assert!(f.engine.unmap_space_ids.is_empty());

        if !rollback_confirmed {
            f.engine.fail_unmap = false;
            f.recover(GPU, false);
            assert_eq!(f.engine.unmap_space_ids, [(GPU, PDB, SPACE, VA, 0x1000)]);
            assert_eq!(f.node.classes.memory.export_pin_count(), 0);
            assert_eq!(f.os.freed_pages, [pages]);
        }
    }
}

#[test]
fn untouched_mem_mapper_map_releases_the_last_backing_pin() {
    let mut f = MapperFixture::new();
    let pages = f.backing_pages();
    let pin = f.admit(f.client, DMA, VA, PHYS).unwrap();
    f.free(f.device, PHYS);
    f.node
        .record_unconfirmed_dma_map(&mut f.os, &mut f.engine, pin, 0, false);
    assert_eq!(f.node.classes.memory.export_pin_count(), 0);
    assert_eq!(f.os.freed_pages, [pages]);
    assert!(f.engine.unmap_space_ids.is_empty());
}

#[test]
fn mem_mapper_runtime_handoff_retires_pins_on_confirmed_quiescence() {
    let mut f = MapperFixture::new();
    let pages = f.backing_pages();
    let pin = f.admit(f.client, DMA, VA, PHYS).unwrap();
    f.record(pin, SPAN);
    f.engine.fail_unmap = true;
    f.free(f.device, PHYS);

    f.recover(GPU + 1, true);
    assert_eq!(f.node.classes.memory.export_pin_count(), 1);
    f.recover(GPU, true);
    f.recover(GPU, true);
    assert_eq!(f.node.classes.memory.export_pin_count(), 0);
    assert_eq!(f.os.freed_pages, [pages]);
    assert!(f.engine.unmap_space_ids.is_empty());

    f.sysmem(PHYS);
    let pin = f.admit(f.client, DMA, VA, PHYS).unwrap();
    f.release(pin);
}

#[test]
fn mem_mapper_runtime_handoff_preserves_pins_when_quiescence_is_unconfirmed() {
    let mut f = MapperFixture::new();
    let pin = f.admit(f.client, DMA, VA, PHYS).unwrap();
    f.record(pin, SPAN);
    f.engine.fail_unmap = true;
    f.engine.space_active = false;
    f.free(f.device, PHYS);
    f.recover(GPU, false);
    assert_eq!(f.node.classes.memory.export_pin_count(), 1);
    assert!(f.os.freed_pages.is_empty());

    f.sysmem(PHYS);
    assert_eq!(f.admit(f.client, DMA, VA, PHYS), Err(status::BUSY_RETRY));
    assert_eq!(f.node.classes.memory.export_pin_count(), 1);
}

#[test]
fn mem_mapper_retired_root_keeps_pin_until_session_quiescence() {
    let mut f = MapperFixture::new();
    let pages = f.backing_pages();
    let pin = f.admit(f.client, DMA, VA, PHYS).unwrap();
    f.record(pin, SPAN);
    f.engine.retired_space_ids.push(SPACE);

    f.free(f.device, PHYS);
    f.recover(GPU, false);
    assert_eq!(f.node.classes.memory.export_pin_count(), 1);
    assert!(f.os.freed_pages.is_empty());

    f.recover(GPU, true);
    assert_eq!(f.node.classes.memory.export_pin_count(), 0);
    assert_eq!(f.os.freed_pages, [pages]);
    assert!(f.engine.unmap_space_ids.is_empty());
}

#[test]
fn mem_mapper_releases_backing_on_exact_space_retirement() {
    let mut f = MapperFixture::new();
    let pages = f.backing_pages();
    let pin = f.admit(f.client, DMA, VA, PHYS).unwrap();
    f.record(pin, SPAN);
    f.engine.retired_space_ids.push(SPACE);
    f.engine.confirmed_retired_spaces.extend([
        (GPU + 1, PDB, SPACE),
        (GPU, PDB + 0x1000, SPACE),
        (GPU, PDB, SPACE + 1),
    ]);

    f.free(f.device, PHYS);
    f.recover(GPU, false);
    assert_eq!(f.node.classes.memory.export_pin_count(), 1);
    assert!(f.os.freed_pages.is_empty());

    f.engine.confirmed_retired_spaces.push((GPU, PDB, SPACE));
    f.recover(GPU, false);
    assert_eq!(f.node.classes.memory.export_pin_count(), 0);
    assert_eq!(f.os.freed_pages, [pages]);
    assert!(f.engine.unmap_space_ids.is_empty());
}

#[test]
fn round18_mem_mapper_semsurf_wait_and_signal_reject_freed_or_reused_handle() {
    let mut f = MapperFixture::new();
    let (sub, surface) = (0x2080, 0x4f20);
    f.alloc(f.device, sub, CLASS_SUBDEVICE, &mut [0; 4]);
    let mut params = [0u8; 16];
    params[..4].copy_from_slice(&PHYS.to_le_bytes());
    f.alloc(sub, surface, CLASS_SEMAPHORE_SURFACE, &mut params);
    let mut ops = [3, 4].map(|op_type| MemMapperNode {
        op_type,
        ..MemMapperNode::EMPTY
    });
    for op in &mut ops {
        f.node.classes.stamp_mem_mapper_op(f.client, surface, op);
        assert_eq!(
            f.node.classes.verify_mem_mapper_op(f.client, surface, op),
            Ok(())
        );
    }
    f.free(sub, surface);
    for op in &ops {
        assert_eq!(
            f.node.classes.verify_mem_mapper_op(f.client, surface, op),
            Err(status::OBJECT_NOT_FOUND)
        );
    }
    f.alloc(sub, surface, CLASS_SEMAPHORE_SURFACE, &mut params);
    for op in &mut ops {
        assert_eq!(
            f.node.classes.verify_mem_mapper_op(f.client, surface, op),
            Err(status::OBJECT_NOT_FOUND)
        );
        f.node.classes.stamp_mem_mapper_op(f.client, surface, op);
        assert_eq!(
            f.node.classes.verify_mem_mapper_op(f.client, surface, op),
            Ok(())
        );
    }
}

#[test]
fn round18_mem_mapper_map_rejects_reused_backing_and_context_dma_handles() {
    let mut f = MapperFixture::new();
    let (va_space, virt, ctx) = (0x90f1, 0x50a1u32, 0x2001u32);
    f.alloc(
        f.device,
        va_space,
        crate::rmapi::vaspace::CLASS_VASPACE,
        &mut [0; crate::rmapi::vaspace::PARAMS_BYTES],
    );
    let mut virt_params = [0u8; memory::PARAMS];
    virt_params[..4].copy_from_slice(&1u32.to_le_bytes());
    virt_params[8..12].copy_from_slice(&(memory::FLAG_VIRTUAL | memory::FLAG_FIXED).to_le_bytes());
    virt_params[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
    virt_params[80..88].copy_from_slice(&0x1000_0000u64.to_le_bytes());
    virt_params[108..112].copy_from_slice(&va_space.to_le_bytes());
    f.alloc(f.device, virt, memory::CLASS_VIRTUAL, &mut virt_params);

    let mut ctx_params = [0u8; 32];
    ctx_params[8..12].copy_from_slice(&PHYS.to_le_bytes());
    f.alloc(f.client, ctx, 0x2, &mut ctx_params);
    let mut ops = [PHYS, ctx].map(|h_phys| MemMapperNode {
        op_type: 1,
        h_virt: virt,
        h_phys,
        size: 0x1000,
        ..MemMapperNode::EMPTY
    });
    for op in &mut ops {
        f.node.classes.stamp_mem_mapper_op(f.client, 0, op);
        assert_eq!(f.node.classes.verify_mem_mapper_op(f.client, 0, op), Ok(()));
    }
    f.free(f.device, PHYS);
    f.sysmem(PHYS);
    for op in &mut ops {
        assert_eq!(
            f.node.classes.verify_mem_mapper_op(f.client, 0, op),
            Err(status::OBJECT_NOT_FOUND)
        );
        f.node.classes.stamp_mem_mapper_op(f.client, 0, op);
        assert_eq!(f.node.classes.verify_mem_mapper_op(f.client, 0, op), Ok(()));
    }
    f.free(f.client, ctx);
    f.alloc(f.client, ctx, 0x2, &mut ctx_params);
    assert_eq!(
        f.node.classes.verify_mem_mapper_op(f.client, 0, &ops[1]),
        Err(status::OBJECT_NOT_FOUND)
    );
}
