extern crate std;

use super::{Bar1Invalidate, Bar1RootIo};
use crate::gpu::chip_arch::BootId;
use core::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::vec::Vec;

const ROOT: u64 = 0x2_f1ca_c000;
const INSTANCE: u64 = 0x2_f1cb_0000;
const BLOCK: u32 = 0xb8_0f40;
const STATUS: u32 = 0xb8_0f50;
const INVALIDATE: u32 = 0xb8_30b0;
const BIND: u32 = 0x802f_1cb0;
const OLD: u64 = 0x0123_4562;
const NEW: u64 = 0x089a_bcd2;
const FB_LEN: u64 = 0x3_0000_0000;

// Stock open-gpu-kernel-modules 580.178.04: src/nvidia/src/kernel/mem_mgr/
// gpu_vaspace.c:1803-1812 (downgrade), :2320-2337 (non-link scope);
// src/nvidia/src/kernel/gpu/mmu/arch/maxwell/kern_gmmu_gm107.c:183-230
// (trigger, all VA, single PDB, BAR hub-only, downgrade hook);
// src/nvidia/generated/g_kern_gmmu_nvoc.c:577-596 and g_kern_gmmu_nvoc.h:2257-2259
// (GA10x downgrade hook is a no-op, unlike Turing);
// src/nvidia/src/kernel/gpu/mmu/arch/ampere/kern_gmmu_ga100.c:69-71 and
// src/common/inc/swref/published/ampere/ga100/dev_vm.h:63-92,122 (scope 2 at 16:15,
// ACK_NONE_REQUIRED and SYS_MEMBAR clear). This is a source-derived command,
// not a GA102 closed-driver capture.
const AMPERE_TRIGGER: u32 = 0x8001_0005;

#[derive(Debug, PartialEq, Eq)]
enum Op {
    Read(u32, u32),
    Write(u32, u32),
    ReadFb(u64),
    ReadRoot(u64),
    WriteRoot(u64, u64),
    Flush,
    Check,
}

use Op::*;

struct Mock {
    trace: RefCell<Vec<Op>>,
    status: RefCell<VecDeque<u32>>,
    stuck_status: u32,
    block: u32,
    pdb: u64,
    root: Cell<u64>,
    drop_new_write: bool,
}

impl Mock {
    fn new(status: &[u32]) -> Self {
        Self {
            trace: RefCell::default(),
            status: RefCell::new(status.iter().copied().collect()),
            stuck_status: 0,
            block: BIND,
            pdb: ROOT,
            root: Cell::new(OLD),
            drop_new_write: false,
        }
    }

    fn log(&self, op: Op) {
        self.trace.borrow_mut().push(op);
    }
}

impl Bar1RootIo for Mock {
    fn read_reg(&self, reg: u32) -> u32 {
        let value = match reg {
            BLOCK => self.block,
            0xb8_0f48 => BIND, // Deliberately plausible BAR2 data: the address must be checked.
            STATUS => self
                .status
                .borrow_mut()
                .pop_front()
                .unwrap_or(self.stuck_status),
            _ => 0,
        };
        self.log(Read(reg, value));
        value
    }

    fn write_reg(&self, reg: u32, value: u32) {
        self.log(Write(reg, value));
    }

    fn flush_writes(&self) {
        self.log(Flush);
    }

    fn read_fb32(&self, addr: u64) -> u32 {
        self.log(ReadFb(addr));
        match addr {
            a if a == INSTANCE + 0x200 => self.pdb as u32 | 0xc00,
            a if a == INSTANCE + 0x204 => (self.pdb >> 32) as u32,
            _ => 0,
        }
    }

    fn read_root(&self, addr: u64) -> u64 {
        self.log(ReadRoot(addr));
        self.root.get()
    }

    fn write_root(&self, addr: u64, entry: u64) {
        self.log(WriteRoot(addr, entry));
        if !(self.drop_new_write && entry == NEW) {
            self.root.set(entry);
        }
    }

    fn poll_bind(&self, mut done: impl FnMut() -> bool) -> bool {
        (0..4).any(|_| done())
    }

    fn invalidate_wait(&self) -> Result<(), i32> {
        assert_eq!(self.read_reg(INVALIDATE), 0);
        Ok(())
    }
}

fn ga102() -> Bar1Invalidate {
    Bar1Invalidate::from_boot(BootId::from_pmc_boot(0x1720_00a1, 0x1720_0000))
}

fn rebind_and_invalidate_writes(io: &Mock) -> Vec<(u32, u32)> {
    io.trace
        .borrow()
        .iter()
        .filter_map(|op| match *op {
            Write(reg, value) => Some((reg, value)),
            _ => None,
        })
        .collect()
}

#[test]
fn bar1_remap_issues_only_the_selected_invalidate() {
    let io = Mock::new(&[]);
    ga102().issue(&io, ROOT).unwrap();
    assert_eq!(
        *io.trace.borrow(),
        [
            Read(INVALIDATE, 0),
            Write(0xb8_30a0, 0x02f1_cac0),
            Write(0xb8_30a4, 0),
            Write(INVALIDATE, AMPERE_TRIGGER),
            Read(INVALIDATE, 0),
        ]
    );
    // The zeroed Ga10xMem still selects the generic path, as does GA100.
    assert_eq!(core::mem::size_of::<Bar1Invalidate>(), 1);
    assert_eq!(Bar1Invalidate::AllPdbs as u8, 0);
    let ga100 = BootId::from_pmc_boot(0x1700_00a1, 0x1700_0000);
    let io = Mock::new(&[]);
    Bar1Invalidate::from_boot(ga100).issue(&io, ROOT).unwrap();
    assert_eq!(
        *io.trace.borrow(),
        [
            Read(INVALIDATE, 0),
            Write(INVALIDATE, 0x8000_0003),
            Read(INVALIDATE, 0)
        ]
    );
}

#[test]
fn ga102_bar1_root_waits_for_both_bind_bits_before_and_after_block() {
    let io = Mock::new(&[1, 2, 4, 3, 2, 8]);
    assert_eq!(ga102().update_bar1_root(&io, ROOT, NEW, FB_LEN), Ok(()));
    // TU102 bind HAL inherited by the GA10x VF: kern_bus_tu102.c:275-325 (write, flush, poll).
    // The wait before the write is not the original's: it protects a retry after a bind timed out.
    assert_eq!(
        *io.trace.borrow(),
        [
            WriteRoot(ROOT, NEW),
            ReadRoot(ROOT),
            Read(BLOCK, BIND),
            ReadFb(INSTANCE + 0x204),
            ReadFb(INSTANCE + 0x200),
            Read(STATUS, 1),
            Read(STATUS, 2),
            Read(STATUS, 4),
            Write(BLOCK, BIND),
            Flush,
            Read(STATUS, 3),
            Read(STATUS, 2),
            Read(STATUS, 8),
            Read(INVALIDATE, 0),
            Write(0xb8_30a0, 0x02f1_cac0),
            Write(0xb8_30a4, 0),
            Write(INVALIDATE, AMPERE_TRIGGER),
            Read(INVALIDATE, 0),
        ]
    );
}

#[test]
fn ga102_bar1_rejects_bad_block_and_both_pdb_word_mismatches() {
    for (block, pdb, len, fb_reads) in [
        (BIND & !(1 << 31), ROOT, FB_LEN, 0), // MODE: physical
        (BIND | (2 << 28), ROOT, FB_LEN, 0),  // TARGET: coherent system memory
        (BIND, ROOT, INSTANCE + 0x207, 0),    // PTR: PDB high DWORD outside FB
        (BIND, ROOT ^ 0x1000, FB_LEN, 2),     // PDB low address mismatch
        (BIND, ROOT ^ (1 << 32), FB_LEN, 2),  // PDB high address mismatch
    ] {
        let mut io = Mock::new(&[]);
        io.block = block;
        io.pdb = pdb;
        assert_eq!(ga102().update_bar1_root(&io, ROOT, NEW, len), Err(-5));
        assert_eq!(io.trace.borrow().len(), 3 + fb_reads);
        assert!(rebind_and_invalidate_writes(&io).is_empty());
    }
}

#[test]
fn turing_bar1_root_invalidates_without_rebinding() {
    let io = Mock::new(&[]);
    let turing = Bar1Invalidate::from_boot(BootId::from_pmc_boot(0x1620_00a1, 0x1620_0000));
    assert_eq!(turing.update_bar1_root(&io, ROOT, NEW, FB_LEN), Ok(()));
    assert_eq!(
        *io.trace.borrow(),
        [
            WriteRoot(ROOT, NEW),
            ReadRoot(ROOT),
            Read(INVALIDATE, 0),
            Write(0xb8_30a0, 0x02f1_cac0),
            Write(0xb8_30a4, 0),
            Write(INVALIDATE, 0x8000_00c5),
            Read(INVALIDATE, 0),
        ]
    );
}

#[test]
fn ga102_bar1_root_check_failure_rolls_back_with_a_second_bind_and_invalidate() {
    let io = Mock::new(&[]);
    assert_eq!(
        ga102().replace_bar1_root(&io, ROOT, OLD, NEW, FB_LEN, || {
            assert_eq!(io.root.get(), NEW);
            assert_eq!(
                rebind_and_invalidate_writes(&io).last(),
                Some(&(INVALIDATE, AMPERE_TRIGGER))
            );
            io.log(Check);
            Err(-5)
        }),
        Err((-5, Ok(())))
    );
    assert_eq!(io.root.get(), OLD);
    assert_eq!(
        rebind_and_invalidate_writes(&io),
        [
            (BLOCK, BIND),
            (0xb8_30a0, 0x02f1_cac0),
            (0xb8_30a4, 0),
            (INVALIDATE, AMPERE_TRIGGER),
            (BLOCK, BIND),
            (0xb8_30a0, 0x02f1_cac0),
            (0xb8_30a4, 0),
            (INVALIDATE, AMPERE_TRIGGER),
        ]
    );
    assert_eq!(
        io.trace
            .borrow()
            .iter()
            .filter(|op| matches!(op, WriteRoot(..) | Check))
            .collect::<Vec<_>>(),
        [&WriteRoot(ROOT, NEW), &Check, &WriteRoot(ROOT, OLD)]
    );
}

#[test]
fn ga102_bar1_root_readback_failure_skips_check_and_rolls_back() {
    let mut io = Mock::new(&[]);
    io.drop_new_write = true;
    assert_eq!(
        ga102().replace_bar1_root(&io, ROOT, OLD, NEW, FB_LEN, || panic!(
            "root readback failed"
        )),
        Err((-5, Ok(())))
    );
    assert_eq!(io.root.get(), OLD);
    assert_eq!(
        rebind_and_invalidate_writes(&io),
        [
            (BLOCK, BIND),
            (0xb8_30a0, 0x02f1_cac0),
            (0xb8_30a4, 0),
            (INVALIDATE, AMPERE_TRIGGER)
        ]
    );
}

#[test]
fn ga102_bar1_root_bind_timeout_does_not_overwrite_pending_bind_on_rollback() {
    let mut io = Mock::new(&[0]);
    io.stuck_status = 2;
    assert_eq!(
        ga102().replace_bar1_root(&io, ROOT, OLD, NEW, FB_LEN, || panic!("bind timed out")),
        Err((-110, Err(-110)))
    );
    assert_eq!(io.root.get(), OLD);
    assert_eq!(rebind_and_invalidate_writes(&io), [(BLOCK, BIND)]);
}

#[test]
fn ga102_bar1_root_pri_error_during_bind_does_not_invalidate() {
    for status in [0xbad0_0000, 0xbadf_1100, 0xbadf_5040, u32::MAX] {
        let io = Mock::new(&[0, status]);
        assert_eq!(ga102().update_bar1_root(&io, ROOT, NEW, FB_LEN), Err(-5));
        assert_eq!(rebind_and_invalidate_writes(&io), [(BLOCK, BIND)]);
        // a busy read first: the error still ends the wait
        let io = Mock::new(&[0, 3, status]);
        assert_eq!(ga102().update_bar1_root(&io, ROOT, NEW, FB_LEN), Err(-5));
        assert_eq!(rebind_and_invalidate_writes(&io), [(BLOCK, BIND)]);
        // before the write: nothing is written
        let io = Mock::new(&[status]);
        assert_eq!(ga102().update_bar1_root(&io, ROOT, NEW, FB_LEN), Err(-5));
        assert!(rebind_and_invalidate_writes(&io).is_empty());
    }
}

#[test]
fn ga102_bar1_root_rejects_all_ones_in_either_word() {
    for entry in [0x3456_7890_ffff_ffff, 0xffff_ffff_1234_5678, u64::MAX] {
        assert!(!ga102().root_entry_readable(entry));
    }
    assert!(ga102().root_entry_readable(OLD));
    assert!(Bar1Invalidate::AllPdbs.root_entry_readable(u64::MAX));
}
