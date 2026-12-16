"""Incomplete and unparsed accesses must be visible in mmiotrace summaries.

The kernel writes an access it could not decode as
  UNKNOWN <time> <id> 0x<phys> <b0>,<b1>,<b2> 0x<pc> <pid>
with the first three opcode bytes instead of a width and a value
(kernel/trace/trace_mmiotrace.c, MMIO_UNKNOWN_OP). On CPUs with FSRM/ERMS,
the kernel's `rep movsb` copies to a mapping are logged this way (#488).
Before this test, such records and malformed R/W records were dropped
from the summary without any count. Synthetic files only.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "analyze_mmiotrace.py"

# BAR0 at 0x1000-0x1fff, BAR1 at 0x8000-0x8fff; the third line is an I/O BAR.
RESOURCES = "0x1000 0x1fff 0x200\n0x8000 0x8fff 0x200\n0x100 0x17f 0x101\n"

TRACE = (
    "MARK 1.0 load\n"
    "R 4 1.1 1 0x1004 0x7 0x0 1\n"
    "W 4 1.2 1 0x1008 0x9 0x0 1\n"
    "MARK 2.0 copy\n"
    "UNKNOWN 2.1 1 0x1010 f3,a4,00 0xffffffff81000000 0\n"
    "UNKNOWN 2.2 1 0x1014 f3,a4,00 0xffffffff81000000 0\n"
    "UNKNOWN 2.3 1 0x8000 f3,a4,00 0xffffffff81000000 0\n"
    "UNKNOWN 2.4 1 0x9000 f3,a4,00 0xffffffff81000000 0\n"
    "W 4 2.5 1 0x1008\n"
    "R 4 2.6 1 nothex 0x1 0x0 1\n"
    "UNKNOWN 2.7 1\n"
    "W 4 2.8 1 0x100c 0x5 0x0 1\n"
)


def run(root, *extra):
    resources = root / "resource"
    resources.write_text(RESOURCES)
    trace = root / "trace"
    trace.write_text(TRACE)
    command = [sys.executable, str(SCRIPT), str(trace), "--pci", "0000:00:00.0",
               "--resource-file", str(resources), *extra]
    return json.loads(subprocess.check_output(command))


class IncompleteAccessTests(unittest.TestCase):
    def test_summary_counts_unknown_and_malformed_accesses_per_phase_and_bar(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run(Path(tmp))
        # Two BAR0 and one BAR1 UNKNOWN record of this function; the record at 0x9000
        # belongs to no BAR of the function and stays out, as R/W records outside do.
        self.assertEqual(summary["incomplete_accesses"],
                         {"unknown_opcode": 3, "malformed": 3})
        self.assertEqual(summary["unknown_opcodes"], {"f3,a4,00": 3})
        self.assertEqual(summary["phases"]["copy"]["incomplete"], {
            "BAR0 UNKNOWN": 2, "BAR1 UNKNOWN": 1,
            "BAR0 MALFORMED": 1, "unattributed MALFORMED": 2,
        })
        self.assertEqual(summary["phases"]["load"]["incomplete"], {})

    def test_complete_accesses_and_existing_fields_are_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run(Path(tmp))
        self.assertEqual(summary["reported_lost_events"], 0)
        self.assertEqual(summary["bars"], ["BAR0 0x1000-0x1fff", "BAR1 0x8000-0x8fff"])
        load, copy = summary["phases"]["load"], summary["phases"]["copy"]
        self.assertEqual((load["reads"], load["writes"]), ({"PMC": 1}, {"PMC": 1}))
        self.assertEqual(copy["writes"], {"PMC": 1})
        self.assertEqual(copy["first_writes"], {"PMC": ["00000c=00000005"]})
        self.assertEqual(copy["other_bars"], {})

    def test_find_does_not_match_across_an_access_without_a_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resources = root / "resource"
            resources.write_text(RESOURCES)
            trace = root / "trace"
            trace.write_text(
                "MARK 1.0 start\n"
                "R 4 1.1 1 0x1004 0x7 0x0 1\n"
                "UNKNOWN 1.2 1 0x1010 f3,a4,00 0x0 0\n"
                "W 4 1.3 1 0x1008 0x9 0x0 1\n"
                "R 4 1.4 1 0x1004 0x7 0x0 1\n"
                "W 4 1.5 1 0x1008 0x9 0x0 1\n"
            )
            command = [sys.executable, str(SCRIPT), str(trace), "--pci", "0000:00:00.0",
                       "--resource-file", str(resources), "--find", "r:4 w:8:9"]
            hits = json.loads(subprocess.check_output(command))["hits"]
        # Only the pair after the unknown access is a complete sequence.
        self.assertEqual([hit["bar0_access_index"] for hit in hits], [2])


if __name__ == "__main__":
    unittest.main()
