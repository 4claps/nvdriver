//! Tests of `lock_order` (managed plan S4a's lock-order model): every modelled path of the kernel side keeps the order
//! and the RPC / worker / poller rules, the paths together make no cycle, and the checker catches each kind of
//! violation.
extern crate std;

use std::vec;
use std::vec::Vec;

use super::lock_order::*;

#[test]
fn every_path_keeps_the_order_and_the_rules() {
    for p in PATHS {
        assert_eq!(check(p), None, "{}", p.name);
    }
}

#[test]
fn the_paths_make_no_cycle() {
    let mut e = [[false; NUM_RANKS]; NUM_RANKS];
    edges(&mut e);
    assert_eq!(NUM_RANKS, 13);
    // an edge always goes up in rank, so a cycle is impossible; check it outright, and that no lock is taken under
    // itself (a second block mutex under one, a recursive rwsem)
    for (a, row) in e.iter().enumerate() {
        for (b, &on) in row.iter().enumerate() {
            if on {
                assert!(a < b, "edge {a} -> {b} goes down");
            }
        }
    }
    // the edges the plan names exist: managed_sem before a block, a block before the page-tree lock, a block before the
    // producer (the servicer's invalidate under the block), the fault service before managed_sem; the page-tree lock
    // is a leaf of the UVM node (only the DMA table's spinlock under it); VramPool, NrWork and FaultIntr are strict
    // leaves
    assert!(e[Lock::ManagedRead.rank() as usize][Lock::Block.rank() as usize]);
    assert!(e[Lock::Block.rank() as usize][Lock::Pt.rank() as usize]);
    assert!(e[Lock::Block.rank() as usize][Lock::Producer.rank() as usize]);
    assert!(e[Lock::Block.rank() as usize][Lock::VramPool.rank() as usize]);
    assert!(e[Lock::RmapiNode.rank() as usize][Lock::VramPool.rank() as usize]);
    assert!(e[Lock::RmapiNode.rank() as usize][Lock::MmapLock.rank() as usize]);
    assert!(e[Lock::MmapLock.rank() as usize][Lock::Uvm.rank() as usize]);
    assert!(e[Lock::Producer.rank() as usize][Lock::VramPool.rank() as usize]);
    assert!(e[Lock::FaultService.rank() as usize][Lock::ManagedRead.rank() as usize]);
    assert!(e[Lock::FaultService.rank() as usize][Lock::FaultIntr.rank() as usize]);
    for (b, &on) in e[Lock::Pt.rank() as usize].iter().enumerate() {
        if on {
            assert_eq!(b, Lock::CpuDma.rank() as usize);
        }
    }
    for leaf in [Lock::VramPool, Lock::NrWork, Lock::FaultIntr] {
        assert!(
            e[leaf.rank() as usize].iter().all(|&on| !on),
            "{leaf:?} must be a strict leaf lock (zero nested locks)"
        );
    }
}

#[test]
fn the_servicer_paths_take_only_what_the_poller_may() {
    for p in PATHS.iter().filter(|p| p.servicer) {
        for s in p.steps {
            match *s {
                Step::Take(l) | Step::TryTake(l) | Step::TryTakeContended(l) => assert!(
                    matches!(
                        l,
                        Lock::FaultService
                            | Lock::ManagedRead
                            | Lock::Block
                            | Lock::Pt
                            | Lock::Producer
                            | Lock::CtxLock
                            | Lock::CpuDma
                            | Lock::VramPool
                            | Lock::NrWork
                            | Lock::FaultIntr
                    ),
                    "{}: {l:?}",
                    p.name
                ),
                Step::Rpc
                | Step::WorkerFallback
                | Step::StopPoller
                | Step::QuiesceFaultIrq
                | Step::StopNrWork
                | Step::StopRefillWork => panic!("{}: {s:?}", p.name),
                _ => {}
            }
        }
    }
}

#[test]
fn the_checker_catches_each_violation() {
    use Lock::*;
    use Step::*;
    let bad = |steps: &'static [Step], servicer: bool| {
        check(&Path {
            name: "bad",
            servicer,
            steps,
        })
    };
    assert_eq!(
        bad(&[Take(Pt), Take(Block), Drop(Block), Drop(Pt)], false),
        Some(Violation::OutOfOrder { at: 1 })
    );
    assert_eq!(
        bad(&[Take(Block), Take(Block)], false),
        Some(Violation::OutOfOrder { at: 1 })
    );
    assert_eq!(
        bad(&[Take(ManagedWrite), Rpc, Drop(ManagedWrite)], false),
        Some(Violation::RpcUnder {
            at: 1,
            lock: ManagedWrite
        })
    );
    assert_eq!(
        bad(&[Take(Block), Rpc, Drop(Block)], false),
        Some(Violation::RpcUnder { at: 1, lock: Block })
    );
    assert_eq!(
        bad(&[Take(Pt), WorkerFallback, Drop(Pt)], false),
        Some(Violation::WorkerUnder { at: 1, lock: Pt })
    );
    assert_eq!(
        bad(&[Take(FaultService), Take(Uvm)], true),
        Some(Violation::ServicerTakes { at: 1 })
    );
    assert_eq!(
        bad(&[Take(FaultService), Rpc, Drop(FaultService)], true),
        Some(Violation::ServicerTakes { at: 1 })
    );
    assert_eq!(
        bad(&[Take(FaultService), Take(ManagedWrite)], true),
        Some(Violation::ServicerTakes { at: 1 })
    );
    assert_eq!(
        bad(&[Take(ManagedRead), StopPoller, Drop(ManagedRead)], false),
        Some(Violation::StopUnder {
            at: 1,
            lock: ManagedRead
        })
    );
    assert_eq!(
        bad(&[Take(ManagedWrite), StopPoller, Drop(ManagedWrite)], false),
        Some(Violation::StopUnder {
            at: 1,
            lock: ManagedWrite
        })
    );
    assert_eq!(
        bad(&[Take(Pt), Push, Drop(Pt)], false),
        Some(Violation::OutOfOrder { at: 1 })
    );
    assert_eq!(
        bad(&[Take(Pt), Take(VramPool), Drop(VramPool), Drop(Pt)], false),
        Some(Violation::OutOfOrder { at: 1 })
    );
    assert_eq!(
        bad(
            &[Take(VramPool), Take(NrWork), Drop(NrWork), Drop(VramPool)],
            false
        ),
        Some(Violation::OutOfOrder { at: 1 })
    );
    assert_eq!(
        bad(
            &[
                Take(VramPool),
                Take(FaultIntr),
                Drop(FaultIntr),
                Drop(VramPool)
            ],
            false
        ),
        Some(Violation::OutOfOrder { at: 1 })
    );
    assert_eq!(
        bad(
            &[Take(NrWork), Take(FaultIntr), Drop(FaultIntr), Drop(NrWork)],
            false
        ),
        Some(Violation::OutOfOrder { at: 1 })
    );
    assert_eq!(
        bad(&[Take(Pt), Take(CpuDma), Drop(CpuDma), Drop(Pt)], false),
        None
    );
    assert_eq!(
        bad(
            &[Take(FaultService), QuiesceFaultIrq, Drop(FaultService)],
            false
        ),
        Some(Violation::StopUnder {
            at: 1,
            lock: FaultService
        })
    );
    assert_eq!(
        bad(&[Take(FaultIntr), QuiesceFaultIrq, Drop(FaultIntr)], false),
        Some(Violation::StopUnder {
            at: 1,
            lock: FaultIntr
        })
    );
    assert_eq!(
        bad(&[Take(NrWork), StopNrWork, Drop(NrWork)], false),
        Some(Violation::StopUnder {
            at: 1,
            lock: NrWork
        })
    );
    assert_eq!(
        bad(&[QuiesceFaultIrq], true),
        Some(Violation::ServicerTakes { at: 0 })
    );
    assert_eq!(
        bad(&[StopNrWork], true),
        Some(Violation::ServicerTakes { at: 0 })
    );
    assert_eq!(
        bad(&[Take(FaultIntr), Rpc, Drop(FaultIntr)], false),
        Some(Violation::RpcUnder {
            at: 1,
            lock: FaultIntr
        })
    );
    assert_eq!(
        bad(&[Take(NrWork), WorkerFallback, Drop(NrWork)], false),
        Some(Violation::WorkerUnder {
            at: 1,
            lock: NrWork
        })
    );
    assert_eq!(
        bad(
            &[Take(FaultIntr), Take(NrWork), Drop(NrWork), Drop(FaultIntr)],
            false
        ),
        Some(Violation::OutOfOrder { at: 1 })
    );
    assert_eq!(
        bad(&[Take(Producer), Push, Drop(Producer)], false),
        Some(Violation::OutOfOrder { at: 1 })
    );
    // Stage S5 forbidden edges: VramPool leaf violations, servicer global-lock violations, mmap_lock ordering,
    // refill cancellation under RmapiNode / VramPool.
    const VRAM_POOL_FORBIDDEN: &[&[Step]] = &[
        &[
            Take(VramPool),
            Take(RmapiNode),
            Drop(RmapiNode),
            Drop(VramPool),
        ],
        &[
            Take(VramPool),
            Take(MmapLock),
            Drop(MmapLock),
            Drop(VramPool),
        ],
        &[Take(VramPool), Take(Uvm), Drop(Uvm), Drop(VramPool)],
        &[
            Take(VramPool),
            Take(FaultService),
            Drop(FaultService),
            Drop(VramPool),
        ],
        &[
            Take(VramPool),
            Take(ManagedRead),
            Drop(ManagedRead),
            Drop(VramPool),
        ],
        &[
            Take(VramPool),
            Take(ManagedWrite),
            Drop(ManagedWrite),
            Drop(VramPool),
        ],
        &[Take(VramPool), Take(Block), Drop(Block), Drop(VramPool)],
        &[Take(VramPool), Take(Pt), Drop(Pt), Drop(VramPool)],
        &[
            Take(VramPool),
            Take(Producer),
            Drop(Producer),
            Drop(VramPool),
        ],
        &[Take(VramPool), Take(CtxLock), Drop(CtxLock), Drop(VramPool)],
        &[Take(VramPool), Take(CpuDma), Drop(CpuDma), Drop(VramPool)],
        &[
            Take(VramPool),
            Take(VramPool),
            Drop(VramPool),
            Drop(VramPool),
        ],
    ];
    for steps in VRAM_POOL_FORBIDDEN {
        assert_eq!(
            bad(steps, false),
            Some(Violation::OutOfOrder { at: 1 }),
            "VramPool forbidden nesting: {steps:?}"
        );
    }
    assert_eq!(
        bad(&[Take(VramPool), Push, Drop(VramPool)], false),
        Some(Violation::OutOfOrder { at: 1 })
    );
    assert_eq!(
        bad(&[Take(VramPool), Rpc, Drop(VramPool)], false),
        Some(Violation::RpcUnder {
            at: 1,
            lock: VramPool
        })
    );
    assert_eq!(
        bad(&[Take(VramPool), WorkerFallback, Drop(VramPool)], false),
        Some(Violation::WorkerUnder {
            at: 1,
            lock: VramPool
        })
    );
    assert_eq!(
        bad(&[Take(VramPool), StopPoller, Drop(VramPool)], false),
        Some(Violation::StopUnder {
            at: 1,
            lock: VramPool
        })
    );
    assert_eq!(
        bad(&[Take(RmapiNode), StopRefillWork, Drop(RmapiNode)], false),
        Some(Violation::StopUnder {
            at: 1,
            lock: RmapiNode
        })
    );
    assert_eq!(
        bad(&[Take(VramPool), StopRefillWork, Drop(VramPool)], false),
        Some(Violation::StopUnder {
            at: 1,
            lock: VramPool
        })
    );
    assert_eq!(
        bad(&[StopRefillWork], true),
        Some(Violation::ServicerTakes { at: 0 })
    );
    assert_eq!(
        bad(&[Take(FaultService), Take(RmapiNode)], true),
        Some(Violation::ServicerTakes { at: 1 })
    );
    assert_eq!(
        bad(&[Take(FaultService), Take(MmapLock)], true),
        Some(Violation::ServicerTakes { at: 1 })
    );
    assert_eq!(
        bad(
            &[Take(Uvm), Take(MmapLock), Drop(MmapLock), Drop(Uvm)],
            false
        ),
        Some(Violation::OutOfOrder { at: 1 })
    );
    assert_eq!(
        bad(
            &[
                Take(MmapLock),
                Take(RmapiNode),
                Drop(RmapiNode),
                Drop(MmapLock)
            ],
            false
        ),
        Some(Violation::OutOfOrder { at: 1 })
    );
    assert_eq!(bad(&[Drop(Pt)], false), Some(Violation::NotHeld { at: 0 }));
    assert_eq!(bad(&[Take(Pt)], false), Some(Violation::Leaked));
    // a runtime-worker fallback under managed_sem for writing or a block is allowed (mode 3 pushes; the fallback runs
    // only after the UVM kernel channel failed, when the servicer has stopped)
    assert_eq!(
        bad(
            &[
                Take(ManagedWrite),
                WorkerFallback,
                Take(Block),
                WorkerFallback,
                Drop(Block),
                Drop(ManagedWrite)
            ],
            false
        ),
        None
    );
}

/// Managed S4a fix 1: a channel's release and a VA space's teardown drain the non-replayable queue under the fault
/// service mutex (uvm_va_space.c:2049-2054: every channel flushes the non-replayable buffer), taking what the poller's
/// non-replayable pass takes and never an RPC or the worker; RM's free of a channel only edits the table (no push, no
/// lock under the service mutex) and leaves the flush to the next registration or release.
#[test]
fn releases_drain_the_non_replayable_queue_and_rm_frees_only_edit_the_table() {
    let path = |prefix: &str| {
        PATHS
            .iter()
            .find(|p| p.name.starts_with(prefix))
            .unwrap_or_else(|| panic!("no path {prefix}"))
    };
    for prefix in [
        "UVM_REGISTER_CHANNEL / channel release",
        "UVM_UNREGISTER_GPU_VASPACE",
    ] {
        let p = path(prefix);
        let at = p
            .steps
            .iter()
            .position(|s| *s == Step::Take(Lock::FaultService))
            .unwrap();
        let until = p.steps[at..]
            .iter()
            .position(|s| *s == Step::Drop(Lock::FaultService))
            .unwrap()
            + at;
        let under = &p.steps[at..until];
        for s in [
            Step::Take(Lock::ManagedRead),
            Step::Take(Lock::Block),
            Step::Take(Lock::Pt),
            Step::Push,
        ] {
            assert!(
                under.contains(&s),
                "{prefix}: {s:?} under the service mutex"
            );
        }
        assert!(!under.contains(&Step::Rpc) && !under.contains(&Step::WorkerFallback));
    }
    let p = path("RM free of a channel");
    assert_eq!(check(p), None);
    let at = p
        .steps
        .iter()
        .position(|s| *s == Step::Take(Lock::FaultService))
        .unwrap();
    assert_eq!(p.steps[at + 1], Step::Drop(Lock::FaultService));
}

/// Managed S4b: whether a GPU services faults on lazy blocks (`uvm_r620::tree_service`) is asked before `managed_sem`
/// for writing, at the mmap and at a page tree's creation: the fault service mutex and the UVM channel's producer are
/// each taken and dropped alone, with nothing of `managed_sem` held. The servicer's population of a lazy block runs
/// under the block mutex with the page-tree lock dropped.
#[test]
fn lazy_readiness_is_asked_before_managed_sem_and_population_runs_without_pt_lock() {
    let path = |prefix: &str| {
        PATHS
            .iter()
            .find(|p| p.name.starts_with(prefix))
            .unwrap_or_else(|| panic!("no path {prefix}"))
    };
    for prefix in [
        ".mmap of a managed range, uvm_managed=2",
        "UVM_REGISTER_GPU_VASPACE, uvm_managed=2",
    ] {
        let p = path(prefix);
        assert_eq!(check(p), None, "{prefix}");
        let at = |s: Step| p.steps.iter().position(|x| *x == s).unwrap();
        let svc = at(Step::Take(Lock::FaultService));
        let producer = at(Step::Take(Lock::Producer));
        let write = at(Step::Take(Lock::ManagedWrite));
        assert_eq!(p.steps[svc + 1], Step::Drop(Lock::FaultService), "{prefix}");
        assert_eq!(
            p.steps[producer + 1],
            Step::Drop(Lock::Producer),
            "{prefix}"
        );
        assert!(svc < write && producer < write, "{prefix}");
    }
    let p = path("replayable pass, uvm_managed=2");
    assert!(p.servicer);
    assert_eq!(check(p), None);
    // between the completeness read and the mapping the page-tree lock is not held (the population runs there)
    let block = p
        .steps
        .iter()
        .position(|s| *s == Step::Take(Lock::Block))
        .unwrap();
    let pts: std::vec::Vec<usize> = p.steps[block..]
        .iter()
        .enumerate()
        .filter(|(_, s)| **s == Step::Take(Lock::Pt))
        .map(|(i, _)| i + block)
        .collect();
    assert!(
        pts.len() >= 2,
        "the tree is read, then mapped, under two holds"
    );
    assert_eq!(p.steps[pts[0] + 1], Step::Drop(Lock::Pt));
}

/// Managed S5: verifies the exact lock discipline of the four new S5 paths:
/// - `vram_pool_refill_work` takes RM API lock + `VramPool` with zero UVM locks (no self-deadlock with servicer);
/// - `uvm_migrate_cpu` takes `MmapLock` strictly between `RmapiNode` and `Uvm` (uvm_migrate.c:881);
/// - `servicer_s5_gpu_fault` runs as a servicer (`FaultService -> ManagedRead -> Block -> VramPool / Pt / Producer`),
///   never taking `RmapiNode`, `MmapLock`, `Uvm`, `ManagedWrite`, or `Rpc`;
/// - `cpu_fault_s5_migrate` takes `MmapLock -> ManagedRead -> Block -> Pt / Producer` with zero global UVM/RM locks.
#[test]
fn s5_paths_obey_vram_pool_and_migrate_lock_rules() {
    let path = |prefix: &str| {
        PATHS
            .iter()
            .find(|p| p.name.starts_with(prefix))
            .unwrap_or_else(|| panic!("no path {prefix}"))
    };

    // 1. vram_pool_refill_work: only RmapiNode + VramPool, zero UVM locks.
    let refill = path("vram_pool_refill_work");
    assert!(!refill.servicer);
    assert_eq!(check(refill), None);
    for s in refill.steps {
        if let Step::Take(l) | Step::Drop(l) = *s {
            assert!(
                matches!(l, Lock::RmapiNode | Lock::VramPool),
                "refill work must take zero UVM locks, saw {l:?}"
            );
        }
    }
    assert!(refill.steps.contains(&Step::Take(Lock::RmapiNode)));
    assert!(refill.steps.contains(&Step::Take(Lock::VramPool)));

    // 2. uvm_migrate_cpu: RmapiNode -> MmapLock -> Uvm -> ManagedRead -> Block -> Pt / Push,
    //    and MmapLock MUST remain held through the CE copy+wait push and all block migration steps.
    let mig_cpu = path("uvm_migrate_cpu");
    assert!(!mig_cpu.servicer);
    assert_eq!(check(mig_cpu), None);
    let pos = |p: &Path, step: Step| p.steps.iter().position(|s| *s == step).unwrap();
    let rm = pos(mig_cpu, Step::Take(Lock::RmapiNode));
    let mmap = pos(mig_cpu, Step::Take(Lock::MmapLock));
    let uvm = pos(mig_cpu, Step::Take(Lock::Uvm));
    let mread = pos(mig_cpu, Step::Take(Lock::ManagedRead));
    let blk = pos(mig_cpu, Step::Take(Lock::Block));
    let pt_drop = pos(mig_cpu, Step::Drop(Lock::Pt));
    let revoke_push = mig_cpu.steps[pt_drop + 1..]
        .iter()
        .position(|s| *s == Step::Push)
        .map(|o| pt_drop + 1 + o)
        .expect("uvm_migrate_cpu must push downgrade invalidate after Drop(Pt)");
    let cpu_dma_take = pos(mig_cpu, Step::Take(Lock::CpuDma));
    let cpu_dma_drop = pos(mig_cpu, Step::Drop(Lock::CpuDma));
    let blk_drop = pos(mig_cpu, Step::Drop(Lock::Block));
    let ce_copy_push = mig_cpu.steps[cpu_dma_drop + 1..blk_drop]
        .iter()
        .position(|s| *s == Step::Push)
        .map(|o| cpu_dma_drop + 1 + o)
        .expect("uvm_migrate_cpu must push CE copy+wait after CpuDma setup and before Drop(Block)");
    let mread_drop = pos(mig_cpu, Step::Drop(Lock::ManagedRead));
    let uvm_drop = pos(mig_cpu, Step::Drop(Lock::Uvm));
    let mmap_drop = pos(mig_cpu, Step::Drop(Lock::MmapLock));
    assert!(rm < mmap && mmap < uvm && uvm < mread && mread < blk);
    assert!(
        blk < pt_drop
            && pt_drop < revoke_push
            && revoke_push < cpu_dma_take
            && cpu_dma_take < cpu_dma_drop
            && cpu_dma_drop < ce_copy_push
            && ce_copy_push < blk_drop
            && blk_drop < mread_drop
            && mread_drop < uvm_drop
            && uvm_drop < mmap_drop,
        "MmapLock must remain held through distinct revoke and CE copy+wait pushes until all block migration steps finish"
    );

    // 3. servicer_s5_gpu_fault: servicer=true, takes FaultService -> ManagedRead -> Block -> VramPool / Pt / Push.
    let svc = path("servicer_s5_gpu_fault");
    assert!(svc.servicer);
    assert_eq!(check(svc), None);
    for step in [
        Step::Take(Lock::FaultService),
        Step::Take(Lock::ManagedRead),
        Step::Take(Lock::Block),
        Step::Take(Lock::VramPool),
        Step::Take(Lock::Pt),
        Step::Push,
    ] {
        assert!(
            svc.steps.contains(&step),
            "servicer_s5_gpu_fault lacks {step:?}"
        );
    }

    // 4. cpu_fault_s5_migrate: MmapLock -> ManagedRead -> Block -> Pt / Push, never RmapiNode or Uvm.
    let cpu_fault = path("cpu_fault_s5_migrate");
    assert!(!cpu_fault.servicer);
    assert_eq!(check(cpu_fault), None);
    assert!(!cpu_fault.steps.contains(&Step::Take(Lock::RmapiNode)));
    assert!(!cpu_fault.steps.contains(&Step::Take(Lock::Uvm)));
    assert!(
        pos(cpu_fault, Step::Take(Lock::MmapLock)) < pos(cpu_fault, Step::Take(Lock::ManagedRead))
    );
    assert!(
        pos(cpu_fault, Step::Take(Lock::ManagedRead)) < pos(cpu_fault, Step::Take(Lock::Block))
    );
    assert!(cpu_fault.steps.contains(&Step::Take(Lock::Pt)));
    assert!(cpu_fault.steps.contains(&Step::Push));
}

/// Managed S6: verifies deadlock-freedom of LRU victim eviction & thrashing paths:
/// - `servicer_s6_evict_and_fault` drops the faulting `Block` BEFORE picking/locking the victim `Block`, drops the
///   victim `Block` BEFORE re-acquiring the faulting `Block`, NEVER holds two `Block`s simultaneously, keeps
///   `VramPool` a strict leaf, and takes ZERO RM/Uvm/MmapLock/ManagedWrite/Rpc steps;
/// - `uvm_migrate_gpu_s6_evict` obeys the same single-Block-at-a-time discipline under `RmapiNode -> Uvm -> ManagedRead`;
/// - `servicer_s6_thrash_remote_map` and `cpu_fault_s6_thrash_pin` obey rank order and servicer rules;
/// - Attempting to take a second `Block` while holding `Block` (AB-BA / same-bucket self-deadlock) is rejected!
#[test]
fn s6_eviction_and_thrashing_paths_are_deadlock_free() {
    let path = |prefix: &str| {
        PATHS
            .iter()
            .find(|p| p.name.starts_with(prefix))
            .unwrap_or_else(|| panic!("no path {prefix}"))
    };

    for (prefix, expect_servicer) in [
        ("servicer_s6_evict_and_fault", true),
        ("uvm_migrate_gpu_s6_evict", false),
    ] {
        let p = path(prefix);
        assert_eq!(p.servicer, expect_servicer, "{prefix}");
        assert_eq!(check(p), None, "{prefix}");

        // Verify strictly at most 1 Block held at any point, the exact 3-step Block acquisition sequence
        // [Take(faulting), TryTake(victim), Take(reacquire faulting)], AND that victim selection under VramPool
        // runs strictly between releasing the faulting Block and try-locking the victim with block_depth == 0.
        let mut block_depth = 0usize;
        let mut depth_before = Vec::with_capacity(p.steps.len());
        let mut block_acqs = Vec::new();
        let mut fault_block_drop = None;
        for (idx, s) in p.steps.iter().enumerate() {
            depth_before.push(block_depth);
            match *s {
                Step::Take(Lock::Block) | Step::TryTake(Lock::Block) => {
                    assert_eq!(
                        block_depth, 0,
                        "{prefix}: must drop previous Block before acquiring {s:?} at step {idx}"
                    );
                    block_depth += 1;
                    block_acqs.push((idx, *s));
                }
                Step::TryTakeContended(Lock::Block) => {
                    panic!(
                        "{prefix}: unexpected TryTakeContended(Block) in successful eviction trace at step {idx}"
                    );
                }
                Step::Drop(Lock::Block) => {
                    assert_eq!(
                        block_depth, 1,
                        "{prefix}: unmatched Block drop at step {idx}"
                    );
                    block_depth -= 1;
                    if fault_block_drop.is_none() {
                        fault_block_drop = Some(idx);
                    }
                }
                _ => {}
            }
        }
        assert_eq!(block_depth, 0, "{prefix}: leaked Block");
        let acq_kinds: Vec<Step> = block_acqs.iter().map(|&(_, s)| s).collect();
        assert_eq!(
            acq_kinds,
            vec![
                Step::Take(Lock::Block),
                Step::TryTake(Lock::Block),
                Step::Take(Lock::Block),
            ],
            "{prefix}: expected exact Block acquisition sequence [Take, TryTake, Take]"
        );
        let fdrop = fault_block_drop.expect("faulting Block drop");
        let vtry = block_acqs[1].0;
        assert!(
            fdrop < vtry,
            "{prefix}: victim TryTake must follow faulting Block drop"
        );
        let pick_window = &p.steps[fdrop + 1..vtry];
        let pick_take = pick_window
            .iter()
            .position(|s| *s == Step::Take(Lock::VramPool))
            .expect("victim-selection Take(VramPool) between faulting Drop(Block) and victim TryTake(Block)");
        let pick_drop = pick_window
            .iter()
            .position(|s| *s == Step::Drop(Lock::VramPool))
            .expect("victim-selection Drop(VramPool) before victim TryTake(Block)");
        assert!(
            pick_take < pick_drop,
            "{prefix}: victim VramPool must drop before TryTake(Block)"
        );
        let abs_pick_take = fdrop + 1 + pick_take;
        let abs_pick_drop = fdrop + 1 + pick_drop;
        for (step_idx, &depth) in depth_before[abs_pick_take..=abs_pick_drop]
            .iter()
            .enumerate()
        {
            assert_eq!(
                depth,
                0,
                "{prefix}: victim selection VramPool hold must run with no Block held (step {})",
                abs_pick_take + step_idx
            );
        }
    }

    // Contended S6 victim try-lock paths: drop faulting Block -> pick under VramPool (block_depth == 0)
    // -> TryTakeContended(Block) -> abort back to LRU under VramPool (block_depth == 0)
    // -> re-acquire faulting Block cleanly with exact Block sequence [Take, TryTakeContended, Take].
    for (prefix, expect_servicer) in [
        ("servicer_s6_evict_contended", true),
        ("uvm_migrate_gpu_s6_evict_contended", false),
    ] {
        let p = path(prefix);
        assert_eq!(p.servicer, expect_servicer, "{prefix}");
        assert_eq!(check(p), None, "{prefix}");
        let mut block_depth = 0usize;
        let mut depth_before = Vec::with_capacity(p.steps.len());
        let mut block_acqs = Vec::new();
        let mut fault_block_drop = None;
        for (idx, s) in p.steps.iter().enumerate() {
            depth_before.push(block_depth);
            match *s {
                Step::Take(Lock::Block) | Step::TryTake(Lock::Block) => {
                    assert_eq!(
                        block_depth, 0,
                        "{prefix}: must hold no Block before {s:?} at step {idx}"
                    );
                    block_depth += 1;
                    block_acqs.push((idx, *s));
                }
                Step::TryTakeContended(Lock::Block) => {
                    assert_eq!(
                        block_depth, 0,
                        "{prefix}: must hold no Block before TryTakeContended(Block) at step {idx}"
                    );
                    block_acqs.push((idx, *s));
                }
                Step::Drop(Lock::Block) => {
                    assert_eq!(
                        block_depth, 1,
                        "{prefix}: unmatched Block drop at step {idx}"
                    );
                    block_depth -= 1;
                    if fault_block_drop.is_none() {
                        fault_block_drop = Some(idx);
                    }
                }
                _ => {}
            }
        }
        assert_eq!(block_depth, 0, "{prefix}: leaked Block");
        let acq_kinds: Vec<Step> = block_acqs.iter().map(|&(_, s)| s).collect();
        assert_eq!(
            acq_kinds,
            vec![
                Step::Take(Lock::Block),
                Step::TryTakeContended(Lock::Block),
                Step::Take(Lock::Block),
            ],
            "{prefix}: expected exact Block sequence [Take, TryTakeContended, Take]"
        );
        let fdrop = fault_block_drop.expect("faulting Block drop");
        let contended = block_acqs[1].0;
        let reacquire = block_acqs[2].0;
        assert!(fdrop < contended && contended < reacquire);

        // Victim selection VramPool hold lies strictly in (fdrop..contended) with block_depth == 0.
        let pick_window = &p.steps[fdrop + 1..contended];
        let pick_take = pick_window
            .iter()
            .position(|s| *s == Step::Take(Lock::VramPool))
            .expect("victim-selection Take(VramPool) before TryTakeContended(Block)");
        let pick_drop = pick_window
            .iter()
            .position(|s| *s == Step::Drop(Lock::VramPool))
            .expect("victim-selection Drop(VramPool) before TryTakeContended(Block)");
        assert!(
            pick_take < pick_drop,
            "{prefix}: pick VramPool out of order"
        );
        for (step_idx, &depth) in depth_before[fdrop + 1 + pick_take..=fdrop + 1 + pick_drop]
            .iter()
            .enumerate()
        {
            assert_eq!(
                depth,
                0,
                "{prefix}: contended victim selection VramPool hold must run with no Block held (step {})",
                fdrop + 1 + pick_take + step_idx
            );
        }

        // Abort VramPool hold lies strictly in (contended..reacquire) with block_depth == 0.
        let abort_window = &p.steps[contended + 1..reacquire];
        let abort_take = abort_window
            .iter()
            .position(|s| *s == Step::Take(Lock::VramPool))
            .expect("abort Take(VramPool) after TryTakeContended(Block)");
        let abort_drop = abort_window
            .iter()
            .position(|s| *s == Step::Drop(Lock::VramPool))
            .expect("abort Drop(VramPool) before faulting Block reacquire");
        assert!(
            abort_take < abort_drop,
            "{prefix}: abort VramPool out of order"
        );
        for (step_idx, &depth) in depth_before
            [contended + 1 + abort_take..=contended + 1 + abort_drop]
            .iter()
            .enumerate()
        {
            assert_eq!(
                depth,
                0,
                "{prefix}: contended abort VramPool hold must run with no Block held (step {})",
                contended + 1 + abort_take + step_idx
            );
        }
        // Fallback steps (Pt, CpuDma, Push) MUST run strictly AFTER the faulting Block is reacquired
        // and BEFORE its matching Drop(Block) (allowing a trailing servicer Push after Drop(Block)).
        assert!(
            !abort_window.iter().any(|s| matches!(
                s,
                Step::Take(Lock::Pt)
                    | Step::Drop(Lock::Pt)
                    | Step::Take(Lock::CpuDma)
                    | Step::Drop(Lock::CpuDma)
                    | Step::Push
            )),
            "{prefix}: fallback Pt/CpuDma/Push must not occur before faulting Block reacquisition"
        );
        let reacquire_drop = p.steps[reacquire + 1..]
            .iter()
            .position(|s| *s == Step::Drop(Lock::Block))
            .map(|o| reacquire + 1 + o)
            .expect("matching Drop(Block) after faulting Block reacquire");
        let fallback_window = &p.steps[reacquire + 1..reacquire_drop];
        let fb_pt_take = fallback_window
            .iter()
            .position(|s| *s == Step::Take(Lock::Pt))
            .expect("fallback Take(Pt) inside reacquired Block hold");
        let fb_pt_drop = fallback_window
            .iter()
            .position(|s| *s == Step::Drop(Lock::Pt))
            .expect("fallback Drop(Pt) inside reacquired Block hold");
        let fb_push = fallback_window
            .iter()
            .position(|s| *s == Step::Push)
            .expect("fallback Push inside reacquired Block hold");
        assert!(
            fb_pt_take < fb_pt_drop && fb_pt_drop < fb_push,
            "{prefix}: fallback Pt/Push out of order inside reacquired Block hold"
        );
        if expect_servicer {
            let fb_dma_take = fallback_window
                .iter()
                .position(|s| *s == Step::Take(Lock::CpuDma))
                .expect("contended servicer fallback Take(CpuDma) inside reacquired Block hold");
            let fb_dma_drop = fallback_window
                .iter()
                .position(|s| *s == Step::Drop(Lock::CpuDma))
                .expect("contended servicer fallback Drop(CpuDma) inside reacquired Block hold");
            assert!(
                fb_pt_take < fb_dma_take && fb_dma_take < fb_dma_drop && fb_dma_drop < fb_pt_drop,
                "{prefix}: contended servicer CpuDma must nest inside fallback Pt under reacquired Block"
            );
        }
    }

    let thrash_gpu = path("servicer_s6_thrash_remote_map");
    assert!(thrash_gpu.servicer);
    assert_eq!(check(thrash_gpu), None);
    assert!(thrash_gpu.steps.contains(&Step::Take(Lock::VramPool)));
    assert!(thrash_gpu.steps.contains(&Step::Push));

    let thrash_cpu = path("cpu_fault_s6_thrash_pin");
    assert!(!thrash_cpu.servicer);
    assert_eq!(check(thrash_cpu), None);
    assert!(thrash_cpu.steps.contains(&Step::Take(Lock::MmapLock)));
    assert!(thrash_cpu.steps.contains(&Step::Take(Lock::VramPool)));
    assert!(!thrash_cpu.steps.contains(&Step::Take(Lock::RmapiNode)));
    assert!(!thrash_cpu.steps.contains(&Step::Take(Lock::Uvm)));

    // Explicitly verify AB-BA / nested Block eviction is rejected by the lock-order checker.
    let nested_block_evict = Path {
        name: "bad_nested_block_evict",
        servicer: true,
        steps: &[
            Step::Take(Lock::FaultService),
            Step::Take(Lock::ManagedRead),
            Step::Take(Lock::Block),
            Step::Take(Lock::Block),
            Step::Drop(Lock::Block),
            Step::Drop(Lock::Block),
            Step::Drop(Lock::ManagedRead),
            Step::Drop(Lock::FaultService),
        ],
    };
    assert_eq!(
        check(&nested_block_evict),
        Some(Violation::OutOfOrder { at: 3 })
    );
}
