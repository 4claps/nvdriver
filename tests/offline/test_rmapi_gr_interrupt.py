"""Exercise the kernel-only GR interrupt service with scripted PCI reads."""

import re
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "src/nvidia/kernel/rmapi_engine.rs"

# The kernel module cannot be linked in a host test. Compile the production
# methods against a PCI stub and record every MMIO access they issue.
HARNESS = r"""
use std::collections::VecDeque;

// The engine shares its checked PCI reader with other engines. Keep its
// unit-test hooks inactive so all operations reach the scripted PCI stub.
use Pci as c_void;
type NvStatus = u32;
mod status {
    pub const INVALID_STATE: u32 = 1;
}
mod tests {
    use super::{NvStatus, Pci};
    pub fn mock_pci_read32(_: *mut Pci, _: u64) -> Option<Result<u32, NvStatus>> { None }
    pub fn mock_pci_write32(_: *mut Pci, _: u64, _: u32) -> Option<Result<(), NvStatus>> { None }
}

/* PCI_READER */

struct Pci {
    status: VecDeque<Option<u32>>,
    accesses: Vec<(char, u64, u32)>,
}

unsafe fn nv_rs_pci_read32(pci: *mut Pci, reg: u64, out: *mut u32) -> i32 {
    let pci = unsafe { &mut *pci };
    let value = match reg {
        0x40_0100 => pci.status.pop_front().unwrap_or(Some(0)),
        _ => Some(0),
    };
    pci.accesses.push(('r', reg, value.unwrap_or(0)));
    if let Some(value) = value {
        unsafe { *out = value };
        0
    } else {
        -5
    }
}

unsafe fn nv_rs_pci_write32(pci: *mut Pci, reg: u64, value: u32) -> i32 {
    unsafe { &mut *pci }.accesses.push(('w', reg, value));
    0
}

struct LiveEngine {
    active: bool,
    pci: *mut Pci,
    gpu_id: u32,
    runtime_gen: u64,
}

#[derive(Default)]
struct PgraphExceptionSummary {
    exception: u32,
    gpc_detail: u32,
    warp_esr: u32,
}

impl PgraphExceptionSummary {
    fn fatal_xid_code(&self) -> Option<u32> { None }
    fn faulting_inst_ptr(&self) -> Option<u64> { None }
}

unsafe fn nv_rs_rmapi_pgraph_rc_reserve_slot(_: u32, _: bool) -> u64 { 1 }
unsafe fn nv_rs_rmapi_pgraph_rc_release_slots(_: u32, _: u64, _: u32) {}

unsafe fn nv_rs_rmapi_schedule_pgraph_rc_fault(
    _: u32,
    _: u64,
    _: u64,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u64,
) {}

fn clear_pgraph_exceptions_into(
    _: &mut LiveEngine,
    _: bool,
    _: &mut PgraphExceptionSummary,
) -> Result<(), NvStatus> {
    panic!("fixture has no PGRAPH exception interrupt");
}

impl LiveEngine {
    fn clear_pfifo_pbdma_intrs(&mut self) {
        panic!("fixture has no PFIFO interrupt");
    }

    /* ENGINE_METHODS */
}

fn service(status: Option<u32>) -> Vec<(char, u64, u32)> {
    let mut pci = Pci { status: [status, Some(0)].into(), accesses: Vec::new() };
    LiveEngine { active: true, pci: &mut pci, gpu_id: 0, runtime_gen: 1 }.service_interrupts();
    pci.accesses
}

#[test]
fn invalid_status_stops_before_any_trap_read_or_write() {
    for status in [Some(0xbad0_0200), Some(0xbad0_0010), Some(u32::MAX), Some(0), None] {
        assert_eq!(service(status), [
            ('r', 0x2100, 0),
            ('r', 0x40_0100, status.unwrap_or(0)),
        ], "status {status:x?}");
    }
}

#[test]
fn valid_interrupts_keep_the_ack_and_fifo_enable() {
    for status in [0x200, 0x10] {
        let accesses = service(Some(status));
        let writes: Vec<_> = accesses.iter().copied()
            .filter(|&(op, _, _)| op == 'w').collect();
        let mut expected = vec![('w', 0x40_0100, status), ('w', 0x40_0500, 1)];
        if status == 0x10 {
            assert!(accesses.contains(&('r', 0x40_0704, 0)));
            expected.insert(0, ('w', 0x40_0500, 0x1_0000));
        }
        assert_eq!(writes, expected);
    }
}
"""


class GrInterruptServiceTests(unittest.TestCase):
    def test_mmio_accesses(self):
        engine = ENGINE.read_text()
        live = engine.split("impl LiveEngine {", 1)[1].split("\n}", 1)[0]
        methods = re.findall(
            r"^    (?:pub )?fn (?:rd32|wr32|pci_read32_checked|read_pci_checked|read_pri_register|"
            r"service_interrupts)\(.*?^    \}",
            live, re.MULTILINE | re.DOTALL,
        )
        reader = re.search(
            r"^pub\(crate\) fn pci_read32_checked\(.*?^\}",
            engine, re.MULTILINE | re.DOTALL,
        )
        self.assertIsNotNone(reader)
        harness = HARNESS.replace("/* PCI_READER */", reader.group())
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "gr_interrupt.rs"
            runner = Path(directory) / "gr_interrupt"
            source.write_text(harness.replace("/* ENGINE_METHODS */", "\n".join(methods)))
            subprocess.run(
                ["rustc", "--edition=2024", "--test", source, "-o", runner],
                cwd=ROOT, check=True,
            )
            subprocess.run([runner], check=True)


if __name__ == "__main__":
    unittest.main()
