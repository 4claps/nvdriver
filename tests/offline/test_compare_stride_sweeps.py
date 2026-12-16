"""tools/compare_stride_sweeps.py on the GTX 750 Ti files in reports/ and on small synthetic files."""
import csv
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/compare_stride_sweeps.py"
DATA = ROOT / "reports/gm107-750ti-stride-sweep"
HEAD = "section,span_bytes,stride_bytes,slots,distinct_addresses,pages_4k,pages_128k,loads_per_launch,launches,rep,seconds_per_launch,mreads_per_s"


def sweep(label, before, after, rates, extra=""):
    """A small CSV in the tool's format: one pair per rate, three repetitions each."""
    lines = ["# tool=cuda_stride_sweep version=1", f"# label={label}",
             "# gpu=Some GPU Name compute_capability=5.0 total_memory_bytes=1 pci=0000:00:00.0",
             f"# sm_mhz_before={before}", HEAD]
    for i, rate in enumerate(rates):
        for rep, wobble in enumerate((0.99, 1.0, 1.01)):
            lines.append(f"sweep,{1 << (20 + i)},4096,{256 << i},{256 << i},1,1,1048576,1,{rep},0.001,{rate * wobble:.4f}")
    return "\n".join(lines + [extra, f"# sm_mhz_after={after}", "# complete=1 elapsed_seconds=1.0", ""])


class CompareTests(unittest.TestCase):
    def run_tool(self, *args):
        return subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True, timeout=60)

    def test_published_big_page_pair(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "pairs.csv"
            done = self.run_tool(DATA / "sweep-bp-minus.csv", DATA / "sweep-bp-plus.csv", "--csv", out)
            self.assertEqual(done.returncode, 0, done.stderr)
            with out.open() as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 139)
        ratios = [float(row["b_over_a"]) for row in rows]
        collapsed = [r for r in ratios if r > 60]
        self.assertEqual(len(collapsed), 55)                       # the 55 pairs of the field report
        self.assertAlmostEqual(min(collapsed), 63.555, places=2)
        self.assertAlmostEqual(max(collapsed), 231.532, places=2)
        self.assertIn("gpu=NVIDIA GeForce GTX 750 Ti", done.stdout)
        self.assertIn("SM clock 404.5 -> 404.6 MHz;", done.stdout)   # one clock: one scaled block
        self.assertEqual(done.stdout.count("if A ran at its"), 1)
        self.assertNotIn("conditional values", done.stdout)

    def test_a_clock_that_moved_gives_conditional_values_not_one_number(self):
        done = self.run_tool(DATA / "sweep-stock-580.178.04.csv", DATA / "sweep-bp-plus.csv")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("(moved during the run)", done.stdout)
        self.assertIn("if A ran at its before reading (1028.7 MHz)", done.stdout)
        self.assertIn("if A ran at its after reading (1151.1 MHz)", done.stdout)
        self.assertIn("not bounds", done.stdout)

    def test_expectations_set_the_exit_status(self):
        a, b = DATA / "sweep-bp-plus.csv", DATA / "sweep-bp-minus.csv"
        self.assertEqual(self.run_tool(b, a, "--expect-min-ratio", "0.99").returncode, 0)
        done = self.run_tool(a, b, "--expect-min-ratio", "0.9")      # reversed: the slow build is B
        self.assertEqual(done.returncode, 1)
        self.assertIn("EXPECTATION FAILED", done.stdout)
        self.assertEqual(self.run_tool(a, a, "--expect-within", "1:139").returncode, 0)
        self.assertEqual(self.run_tool(a, b, "--expect-within", "1:139").returncode, 1)

    def test_synthetic_files(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "a.csv").write_text(sweep("a", 400, 400, [100, 200, 400]))
            (tmp / "b.csv").write_text(sweep("b", 800, 800, [200, 400, 880],
                                             extra="sweep, median Mreads/s (rows: span, columns: stride)"))
            (tmp / "short.csv").write_text(sweep("short", 400, 400, [100, 200]))
            done = self.run_tool(tmp / "a.csv", tmp / "b.csv", "--within", "1,20")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("gpu=Some GPU Name", done.stdout)
            self.assertIn("B/A median 2.0000, range 2.0000 to 2.2000", done.stdout)
            # Scaled by 400 / 800: two pairs at 1.00, one at 1.10.
            self.assertIn("B/A median 1.0000, range 1.0000 to 1.1000", done.stdout)
            self.assertIn("within 1 %: 2 of 3", done.stdout)
            done = self.run_tool(tmp / "a.csv", tmp / "short.csv")
            self.assertEqual(done.returncode, 2)
            self.assertIn("different pairs", done.stderr)
            # Files that are not sweeps, or are not there, are "cannot be compared" as well.
            (tmp / "empty.csv").write_text("# label=x\n")
            (tmp / "bad.csv").write_text("section,span_bytes,stride_bytes,mreads_per_s\nsweep,1024,x,1\n")
            for other in ("empty.csv", "bad.csv", "absent.csv"):
                done = self.run_tool(tmp / "a.csv", tmp / other)
                self.assertEqual(done.returncode, 2, other)
                self.assertIn("error:", done.stderr)
                self.assertNotIn("Traceback", done.stderr)

    def test_csv_output_never_replaces_an_input(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "a.csv").write_text(sweep("a", 400, 400, [100, 200, 400]))
            (tmp / "b.csv").write_text(sweep("b", 400, 400, [200, 400, 800]))
            (tmp / "a-link.csv").symlink_to(tmp / "a.csv")
            os.link(tmp / "b.csv", tmp / "b-hard.csv")
            before = {name: (tmp / name).read_bytes() for name in ("a.csv", "b.csv")}
            for out in ("a.csv", "b.csv", "a-link.csv", "b-hard.csv"):
                done = self.run_tool(tmp / "a.csv", tmp / "b.csv", "--csv", tmp / out)
                self.assertEqual(done.returncode, 2, out)
                self.assertIn("same file as input", done.stderr)
                self.assertNotIn("Traceback", done.stderr)
                for name, data in before.items():
                    self.assertEqual((tmp / name).read_bytes(), data, (out, name))
            # A distinct output still works, and a previous report is replaced.
            (tmp / "pairs.csv").write_text("old\n")
            done = self.run_tool(tmp / "a.csv", tmp / "b.csv", "--csv", tmp / "pairs.csv")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertTrue((tmp / "pairs.csv").read_text().startswith("span_bytes,"))

    def test_csv_failure_leaves_no_temp_file_and_a_symlinked_output_is_updated(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "a.csv").write_text(sweep("a", 400, 400, [100, 200, 400]))
            (tmp / "b.csv").write_text(sweep("b", 400, 400, [200, 400, 800]))
            (tmp / "outdir").mkdir()
            done = self.run_tool(tmp / "a.csv", tmp / "b.csv", "--csv", tmp / "outdir")
            self.assertEqual(done.returncode, 2, done.stderr)
            self.assertNotIn("Traceback", done.stderr)
            self.assertEqual([p.name for p in tmp.glob(".compare_stride_sweeps-*")], [])
            (tmp / "real.csv").write_text("old\n")
            (tmp / "link.csv").symlink_to(tmp / "real.csv")
            done = self.run_tool(tmp / "a.csv", tmp / "b.csv", "--csv", tmp / "link.csv")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertTrue((tmp / "link.csv").is_symlink())
            self.assertTrue((tmp / "real.csv").read_text().startswith("span_bytes,"))
    def test_a_missing_input_with_an_existing_csv_output_is_an_input_error(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "out.csv").write_text("keep\n")
            done = self.run_tool(tmp / "nope1.csv", tmp / "nope2.csv", "--csv", tmp / "out.csv")
            self.assertEqual(done.returncode, 2, done.stderr)
            self.assertIn("error:", done.stderr)
            self.assertNotIn("Traceback", done.stderr)
            self.assertEqual((tmp / "out.csv").read_text(), "keep\n")

    def test_a_ratio_on_the_tolerance_limit_is_inside_it(self):
        # 101 / 100 - 1 is 0.010000000000000009 as a binary float.
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "a.csv").write_text(sweep("a", 400, 400, [100, 100, 100, 100]))
            (tmp / "b.csv").write_text(sweep("b", 400, 400, [101, 99, 102, 101.01]))
            done = self.run_tool(tmp / "a.csv", tmp / "b.csv", "--within", "1,2", "--expect-within", "1:2")
            self.assertEqual(done.returncode, 0, done.stdout)
            self.assertIn("within 1 %: 2 of 4", done.stdout)
            self.assertIn("within 2 %: 4 of 4", done.stdout)
            # 101.01 is outside 1 %: three pairs within 1 % is not met.
            self.assertEqual(self.run_tool(tmp / "a.csv", tmp / "b.csv", "--expect-within", "1:3").returncode, 1)

    def test_rows_that_cannot_be_a_measurement_are_an_input_error(self):
        good = sweep("a", 400, 400, [100, 200, 400])
        row = [line for line in good.splitlines() if line.startswith("sweep,")][-1]
        fields = row.split(",")
        names = [line for line in good.splitlines() if line.startswith("section,")][0].split(",")
        def changed(name, value):
            copy = list(fields)
            copy[names.index(name)] = value
            return good.replace(row, ",".join(copy))
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "a.csv").write_text(good)
            for name, value in (("span_bytes", "0"), ("span_bytes", "-1048576"), ("span_bytes", "+0"),
                                ("stride_bytes", "0"), ("stride_bytes", "-4096"), ("stride_bytes", "x"),
                                ("mreads_per_s", "0"),
                                ("mreads_per_s", "-1"), ("mreads_per_s", "nan"), ("mreads_per_s", "inf")):
                (tmp / "bad.csv").write_text(changed(name, value))
                for order in ((tmp / "a.csv", tmp / "bad.csv"), (tmp / "bad.csv", tmp / "bad.csv")):
                    done = self.run_tool(*order, "--expect-min-ratio", "0.9")
                    self.assertEqual(done.returncode, 2, (name, value, done.stdout))
                    self.assertIn("error:", done.stderr)
                    self.assertNotIn("Traceback", done.stderr)

    def test_a_clock_reading_that_is_not_positive_is_no_reading(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "a.csv").write_text(sweep("a", 400, 400, [100, 200, 400]))
            for before, after in ((0, 400), (400, 0), (-1, 400), ("nan", 400)):
                (tmp / "b.csv").write_text(sweep("b", before, after, [100, 200, 400]))
                for order in ((tmp / "a.csv", tmp / "b.csv"), (tmp / "b.csv", tmp / "a.csv")):
                    done = self.run_tool(*order)
                    self.assertEqual(done.returncode, 0, done.stderr)
                    self.assertIn("not available: a file has no SM clock readings", done.stdout)


if __name__ == "__main__":
    unittest.main()
