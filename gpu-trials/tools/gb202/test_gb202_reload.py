#!/usr/bin/env python3
"""Offline checks of gb202_reload.sh and vram_pattern.py: no GPU, no module, no sysfs writes.

The shell cases run gb202_reload.sh against a fake sysfs tree with stub insmod, rmmod and a stub
CUDA helper whose fill/scan answers come from the test; the verdict is always the real one.

    python3 gpu-trials/tools/gb202/test_gb202_reload.py
"""
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vram_pattern as vp  # noqa: E402

SH = shutil.which("sh")
WORD = 8


class PatternTests(unittest.TestCase):
    def test_patterns_are_distinct_nonzero_and_cannot_overlap_themselves(self):
        pats = vp.patterns(64)
        self.assertEqual(len(set(pats)), 64)
        for p in pats:
            self.assertEqual(len(p), WORD)
            self.assertNotIn(0, p)
            self.assertEqual(len(set(p)), WORD, p.hex())

    def test_patterns_are_stable(self):
        self.assertEqual(vp.patterns(3), vp.patterns(8)[:3])


class CountTests(unittest.TestCase):
    def test_clean_buffer_has_no_hits(self):
        self.assertEqual(vp.count_hits(bytes(1 << 16), vp.patterns(8)), 0)

    def test_full_buffer_counts_every_word(self):
        p = vp.patterns(8)[5]
        self.assertEqual(vp.count_hits(p * 4096, vp.patterns(8)), 4096)

    def test_counts_every_pattern_not_just_the_first(self):
        pats = vp.patterns(8)
        data = bytes(64) + pats[7] * 3 + bytes(8) + pats[0] + pats[3] * 2
        self.assertEqual(vp.count_hits(data, pats), 6)

    def test_one_stale_word_in_a_clean_page_is_found(self):
        data = bytearray(4096)
        data[2048:2056] = vp.patterns(8)[2]
        self.assertEqual(vp.count_hits(bytes(data), vp.patterns(8)), 1)

    def test_part_of_a_word_is_not_a_hit(self):
        data = bytearray(4096)
        data[100:107] = vp.patterns(8)[1][:7]
        self.assertEqual(vp.count_hits(bytes(data), vp.patterns(8)), 0)

    def test_only_listed_patterns_count(self):
        pats = vp.patterns(8)
        self.assertEqual(vp.count_hits(pats[4] * 10, pats[:4]), 0)


@unittest.skipUnless(hasattr(vp.mmap, "MAP_SHARED"), "needs POSIX mmap")
class PraminTests(unittest.TestCase):
    """A plain file stands in for resource0: the window register and PRAMIN are just offsets."""

    def setUp(self):
        fd, self.res = tempfile.mkstemp(prefix="bar0-")
        os.close(fd)
        with open(self.res, "wb") as f:
            f.truncate(vp.PRAMIN + vp.MIB)
            f.seek(vp.BAR0_WINDOW)
            f.write((0x1234).to_bytes(4, "little"))

    def tearDown(self):
        os.unlink(self.res)

    def test_writes_the_foreign_word_through_the_window_and_restores_it(self):
        self.assertEqual(vp.pramin(self.res, 0x20_0010, vp.MIB, 8), 0)
        data = Path(self.res).read_bytes()
        word = vp.patterns(9)[8]
        self.assertNotIn(word, vp.patterns(8))
        self.assertEqual(int.from_bytes(data[vp.BAR0_WINDOW:vp.BAR0_WINDOW + 4], "little"), 0x1234)
        # 16 writes at 64 KiB steps, each at the base's offset inside its 64 KiB window: the
        # file has one 1 MiB PRAMIN, so every write lands on PRAMIN + 0x10.
        self.assertEqual(data[vp.PRAMIN + 0x10:vp.PRAMIN + 0x18], word)
        self.assertEqual(vp.count_hits(data, [word]), 1)

    def test_a_device_that_drops_the_writes_fails(self):
        real = vp.wr32

        def dropped(mm, off, val):
            if off < vp.PRAMIN:
                real(mm, off, val)

        with mock.patch.object(vp, "wr32", dropped):
            self.assertEqual(vp.pramin(self.res, 0x20_0000, vp.MIB, 8), 3)

    def test_missing_resource_fails(self):
        self.assertEqual(vp.main(["pramin", self.res + ".none", "0x200000", "1", "8"]), 2)


def note(name, ntype, desc):
    """One ELF note: namesz, descsz, type, then name and desc, each padded to 4 bytes."""
    pad = lambda b: b + bytes(-len(b) % 4)  # noqa: E731
    return struct.pack("=III", len(name), len(desc), ntype) + pad(name) + pad(desc)


BUILD_ID = "5c0ffee0" * 5
OTHER_ID = "badbeef0" * 5


class BuildIdNoteTests(unittest.TestCase):
    def test_skips_the_note_header(self):
        self.assertEqual(vp.note_build_id(note(b"GNU\0", 3, bytes.fromhex(BUILD_ID))), BUILD_ID)

    def test_skips_other_notes_before_it(self):
        data = note(b"Linux\0", 1, b"\x01\x02\x03") + note(b"GNU\0", 1, b"abcd") + \
            note(b"GNU\0", 3, bytes.fromhex(BUILD_ID))
        self.assertEqual(vp.note_build_id(data), BUILD_ID)

    def test_no_or_truncated_note_is_empty(self):
        whole = note(b"GNU\0", 3, bytes.fromhex(BUILD_ID))
        for data in (b"", bytes(16), whole[:-1], note(b"GNU\0", 3, b""), note(b"GNX\0", 3, b"abcd")):
            self.assertEqual(vp.note_build_id(data), "", data.hex())

    def test_cli_reads_the_sysfs_note_file(self):
        fd, path = tempfile.mkstemp(prefix="note-")
        os.close(fd)
        try:
            Path(path).write_bytes(note(b"GNU\0", 3, bytes.fromhex(BUILD_ID)))
            r = subprocess.run([sys.executable, str(HERE / "vram_pattern.py"), "buildid", path],
                               capture_output=True, text=True, timeout=60)
            self.assertEqual((r.returncode, r.stdout.strip()), (0, BUILD_ID), r.stderr)
            Path(path).write_bytes(b"")
            r = subprocess.run([sys.executable, str(HERE / "vram_pattern.py"), "buildid", path],
                               capture_output=True, text=True, timeout=60)
            self.assertEqual((r.returncode, r.stdout.strip()), (1, ""))
        finally:
            os.unlink(path)
        r = subprocess.run([sys.executable, str(HERE / "vram_pattern.py"), "buildid", path],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual((r.returncode, r.stdout), (2, ""))

    def test_usage_lists_every_subcommand_the_script_needs(self):
        r = subprocess.run([sys.executable, str(HERE / "vram_pattern.py")], capture_output=True, text=True,
                           timeout=60)
        self.assertEqual(r.returncode, 64)
        for sub in ("pramin", "buildid", "inload"):
            self.assertIn(f"vram_pattern.py {sub} ", r.stderr)


class FakeVram:
    """A VRAM of 2 MiB blocks. An alloc takes blocks from the front of the free list and a free
    puts them at the back, so N fresh buffers never reach the blocks a fill just freed. A free
    zeroes its blocks only when `scrub` is on."""

    BLOCK = vp.MIN_CHUNK

    def __init__(self, mib, scrub):
        self.mem = bytearray(mib * vp.MIB)
        self.free_list = list(range(len(self.mem) // self.BLOCK))
        self.held = {}
        self.scrub = scrub
        self.quota = None
        self.next_ptr = 0

    def try_alloc(self, nbytes):
        k = nbytes // self.BLOCK
        if k > len(self.free_list) or (self.quota is not None and nbytes > self.quota):
            return None
        if self.quota is not None:
            self.quota -= nbytes
        self.next_ptr += 1
        ptr = self.next_ptr
        self.held[ptr], self.free_list = self.free_list[:k], self.free_list[k:]
        return ptr

    def free(self, ptr):
        blocks = self.held.pop(ptr)
        if self.scrub:
            for b in blocks:
                self.mem[b * self.BLOCK:(b + 1) * self.BLOCK] = bytes(self.BLOCK)
        self.free_list += blocks

    def write(self, ptr, word):
        for b in self.held[ptr]:
            self.mem[b * self.BLOCK:(b + 1) * self.BLOCK] = word * (self.BLOCK // 8)

    def read(self, ptr, buf):
        return b"".join(bytes(self.mem[b * self.BLOCK:(b + 1) * self.BLOCK]) for b in self.held[ptr])

    def mem_free(self):
        return len(self.free_list) * self.BLOCK

    def fill(self, n, mib):
        ptrs = [self.try_alloc(mib * vp.MIB) for _ in range(n)]
        for ptr, p in zip(ptrs, vp.patterns(n)):
            self.write(ptr, p)
        for ptr in ptrs:
            self.free(ptr)
        return 0


class InloadTests(unittest.TestCase):
    N, MIB, VRAM = 2, 4, 64

    def run_inload(self, vram, run_fill=None):
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            rc = vp.inload(self.N, self.MIB, cu=vram, run_fill=run_fill or vram.fill)
        return rc, json.loads(out.getvalue().strip().splitlines()[-1])

    def test_without_scrub_the_sweep_finds_the_fill_words(self):
        """Self-test: frames freed unscrubbed are found even when fresh buffers would miss them."""
        vram = FakeVram(self.VRAM, scrub=False)
        rc, out = self.run_inload(vram)
        self.assertEqual(rc, 0, out)
        self.assertIs(out["covered"], True)
        pages = self.N * self.MIB * vp.MIB // vp.SAMPLE
        self.assertEqual(out["hits"], pages, out)
        self.assertEqual(out["bytes"], self.VRAM * vp.MIB)
        self.assertEqual(vram.mem_free(), self.VRAM * vp.MIB)

    def test_n_fresh_buffers_miss_the_fill_on_this_allocator(self):
        vram = FakeVram(self.VRAM, scrub=False)
        vram.fill(self.N, self.MIB)
        ptrs = [vram.try_alloc(self.MIB * vp.MIB) for _ in range(self.N)]
        self.assertEqual(sum(vp.count_hits(vram.read(p, None), vp.patterns(self.N + 1)) for p in ptrs), 0)

    def test_with_scrub_the_sweep_is_clean(self):
        rc, out = self.run_inload(FakeVram(self.VRAM, scrub=True))
        self.assertEqual((rc, out["hits"], out["covered"]), (0, 0, True), out)

    def test_a_sweep_smaller_than_the_fill_is_not_covered(self):
        vram = FakeVram(self.VRAM, scrub=False)

        def fill_then_cap(n, mib):
            rc = vram.fill(n, mib)
            vram.quota = n * mib * vp.MIB - vp.MIN_CHUNK
            return rc

        rc, out = self.run_inload(vram, fill_then_cap)
        self.assertEqual((rc, out["covered"]), (3, False), out)

    def test_a_low_free_count_does_not_lower_the_fill_floor(self):
        vram = FakeVram(self.VRAM, scrub=False)
        vram.mem_free = lambda: 0

        def fill_then_cap(n, mib):
            rc = vram.fill(n, mib)
            vram.quota = n * mib * vp.MIB - vp.MIN_CHUNK
            return rc

        rc, out = self.run_inload(vram, fill_then_cap)
        self.assertEqual((rc, out["covered"]), (3, False), out)

    def test_an_early_oom_with_free_vram_left_is_not_covered(self):
        """A scrub-wait timeout or a held gpu returns OOM at 2 MiB with VRAM still free. The sweep
        then stops past the fill size but before it reaches fill's frames."""
        vram = FakeVram(self.VRAM, scrub=False)

        def fill_then_stall(n, mib):
            rc = vram.fill(n, mib)
            vram.quota = 2 * n * mib * vp.MIB
            return rc

        rc, out = self.run_inload(vram, fill_then_stall)
        self.assertEqual((rc, out["hits"], out["covered"]), (3, 0, False), out)
        self.assertGreater(out["bytes"], self.N * self.MIB * vp.MIB)
        self.assertEqual(out["free"] - out["bytes"], (self.VRAM - 2 * self.N * self.MIB) * vp.MIB)
        verdict = vp.verdict(ALL_OK[:1] + ["inload=%d" % rc] + ALL_OK[2:] + CLEAN)
        self.assertEqual((verdict["passed"], verdict["failed_step"]), (False, "inload"))

    def test_a_failed_fill_is_the_rc(self):
        vram = FakeVram(self.VRAM, scrub=False)
        self.assertEqual(vp.inload(self.N, self.MIB, cu=vram, run_fill=lambda n, mib: 3), 3)


ALL_OK = ["params=0", "inload=0", "fill_rmmod=0", "unbind_rmmod=0", "rmmod=0",
          "insmod=0", "bind_rmmod=0", "nodes_rmmod=0", "params_after=0", "scan_rmmod=0", "fill_unbind=0",
          "unbind=0", "foreign_write=0", "bind=0", "nodes_unbind=0", "scan_unbind=0", "heap_zero_again=0",
          "unbind_big=0", "rmmod_big=0", "insmod_big=0", "bind_big=0", "nodes_big=0", "big=0"]
ID_KEYS = ("ko_build_id", "start_build_id", "insmod_build_id", "bind_build_id")
SAME_ID = [k + "=" + BUILD_ID for k in ID_KEYS]
CLEAN = ["inload_hits=0", "rmmod_hits=0", "unbind_hits=0"] + SAME_ID


class VerdictTests(unittest.TestCase):
    def v(self, args):
        return vp.verdict(args)

    def test_all_clean_passes(self):
        out = self.v(ALL_OK + CLEAN)
        self.assertEqual(out["check"], "vram_reload")
        self.assertIs(out["passed"], True)
        self.assertIsNone(out["failed_step"])
        self.assertEqual((out["inload_hits"], out["rmmod_hits"], out["unbind_hits"]), (0, 0, 0))

    def test_any_hit_fails(self):
        for key in ("inload", "rmmod", "unbind"):
            hits = [h if not h.startswith(key) else key + "_hits=1" for h in CLEAN]
            out = self.v(ALL_OK + hits)
            self.assertIs(out["passed"], False, key)
            self.assertEqual(out[key + "_hits"], 1)

    def test_any_nonzero_rc_fails_and_names_the_first_failed_step(self):
        for i, step in enumerate(ALL_OK):
            steps = list(ALL_OK)
            steps[i] = step.split("=")[0] + "=124"
            for later in range(i + 1, len(steps)):
                steps[later] = steps[later].split("=")[0] + "=255"
            out = self.v(steps + CLEAN)
            self.assertIs(out["passed"], False, step)
            self.assertEqual(out["failed_step"], step.split("=")[0])
            self.assertEqual(out["steps"][step.split("=")[0]], 124)

    def test_unmeasured_hits_fail(self):
        out = self.v(ALL_OK + ["inload_hits=0", "rmmod_hits=", "unbind_hits=0"])
        self.assertIs(out["passed"], False)
        self.assertIsNone(out["rmmod_hits"])
        out = self.v(ALL_OK + ["inload_hits=0", "unbind_hits=0"])
        self.assertIs(out["passed"], False)

    def test_garbage_rc_or_hits_fail(self):
        steps = list(ALL_OK)
        steps[3] = "fill_rmmod=x"
        self.assertIs(self.v(steps + CLEAN)["passed"], False)
        self.assertIs(self.v(ALL_OK + ["inload_hits=-1", "rmmod_hits=0", "unbind_hits=0"])["passed"], False)

    def test_no_steps_fails(self):
        self.assertIs(self.v(CLEAN)["passed"], False)

    def test_each_loaded_build_id_must_be_the_kos(self):
        hits = CLEAN[:3]
        for key in ID_KEYS[1:]:
            for bad in (OTHER_ID, "", "unknown", "none"):
                ids = [k + "=" + (bad if k == key else BUILD_ID) for k in ID_KEYS]
                out = self.v(ALL_OK + hits + ids)
                self.assertIs(out["passed"], False, (key, bad))
                self.assertIs(out["build_id_match"], False, (key, bad))
                self.assertEqual(out["failed_step"], "build_id", (key, bad))
                self.assertIn(key, out["build_id_reason"])
            out = self.v(ALL_OK + hits + [i for i in SAME_ID if not i.startswith(key)])
            self.assertEqual(out["failed_step"], "build_id", key)
        out = self.v(ALL_OK + CLEAN)
        self.assertIs(out["build_id_match"], True)
        self.assertIsNone(out["build_id_reason"])
        self.assertEqual(out["build_ids"]["bind_build_id"], BUILD_ID)

    def test_build_id_compare_ignores_hex_case(self):
        ids = [k + "=" + (BUILD_ID.upper() if k == "ko_build_id" else BUILD_ID) for k in ID_KEYS]
        self.assertIs(self.v(ALL_OK + CLEAN[:3] + ids)["passed"], True)

    def test_a_matching_srcversion_does_not_hide_a_build_id_mismatch(self):
        src = ["ko_srcversion=F8BEBA0279637841428148C", "start_srcversion=F8BEBA0279637841428148C",
               "loaded_srcversion=F8BEBA0279637841428148C"]
        ids = [k + "=" + (OTHER_ID if k == "start_build_id" else BUILD_ID) for k in ID_KEYS]
        for args in (ids + src, src + ids, src):
            out = self.v(ALL_OK + CLEAN[:3] + args)
            self.assertIs(out["passed"], False, args)
            self.assertEqual(out["failed_step"], "build_id", args)

    def test_a_ko_without_a_build_id_note_fails_first_with_the_reason(self):
        steps = [s.split("=")[0] + "=255" for s in ALL_OK]
        for ko in ("ko_build_id=", "ko_build_id=xyz"):
            out = self.v(steps + CLEAN[:3] + [ko] + SAME_ID[1:])
            self.assertIs(out["passed"], False)
            self.assertEqual(out["failed_step"], "build_id")
            self.assertIn("no GNU build-id note", out["build_id_reason"])

    def test_a_failed_step_is_named_before_a_build_id_mismatch(self):
        steps = ["bind=1" if s == "bind=0" else s for s in ALL_OK]
        self.assertEqual(self.v(steps + CLEAN[:3] + SAME_ID[:3])["failed_step"], "bind")

    def test_cli_prints_one_json_line(self):
        r = subprocess.run([sys.executable, str(HERE / "vram_pattern.py"), "verdict", *ALL_OK, *CLEAN],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = r.stdout.strip().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertIs(json.loads(lines[0])["passed"], True)


STUB_HELPER = r'''
import json, os, sys
sys.path.insert(0, os.environ["REAL_HELPER_DIR"])
import vram_pattern
if sys.argv[1:2] in ([], ["verdict"], ["buildid"]):
    sys.exit(vram_pattern.main(sys.argv[1:]))
cmd = sys.argv[1]
log = os.environ["STUB_LOG"]
# An open pins nvidia_rs again (DMA ownership) until the next unbind.
unbind = os.path.join(os.environ["STUB_DRV"], "unbind")
if cmd in ("fill", "scan", "inload", "big") and os.path.isfile(unbind):
    open(unbind, "w").close()
# inload is a fill and a scan in one step: it is logged and answered as both, in that order.
parts = ["fill", "scan"] if cmd == "inload" else [cmd]
with open(log, "a") as f:
    for c in parts:
        f.write(" ".join([c] + sys.argv[2:]) + "\n")
with open(log) as f:
    firsts = [line.split()[:1] for line in f]


def nth(c, key):
    n = firsts.count([c])
    answers = os.environ.get(key, "").split(",")
    return answers[n - 1] if n <= len(answers) and answers[n - 1] else None


for c in parts:
    # The first open after a load arms the scrubber, which logs the heap zero.
    if c in ("scan", "big") and nth(c, "STUB_QUEUE_" + c.upper()) != "0":
        with open(os.environ["STUB_DMESG"], "a") as f:
            f.write(os.environ["STUB_HZ_LINE"] + "\n")
    a = nth(c, "STUB_" + c.upper()) or "0"
    if a == "fail":
        print(json.dumps({"error": "stub"}))
        sys.exit(3)
if parts[-1] == "scan":
    print(json.dumps({"hits": int(a), "words": 1}, separators=(",", ":")))
else:
    print(json.dumps({"filled": 1}))
'''

HZ_LINE = ("[   12.345678] nvidia_rs 0000:01:00.0: ga10x: CE scrubber: client heap zero queued, allocs wait "
           "for its chunks (bytes, chunks, last seq, base) 17fe00000 60 60 200000")

# The rmmod stub keeps master's DMA pin: an opened GPU (the helper empties unbind) holds nvidia_rs
# until its BDF is written to unbind, which also drops the driver link. Unloading clears bind.
STUB_TOOL = '''#!/bin/sh
echo "$(basename "$0") $*" >> "$STUB_LOG"
case "$(basename "$0")" in
  rmmod) [ -n "$STUB_RMMOD_SLEEP" ] && sleep "$STUB_RMMOD_SLEEP"
         unbound=$(cat "$STUB_DRV/unbind" 2>/dev/null)
         [ -n "$unbound" ] && rm -f "$STUB_DRV/$unbound"
         if [ "$1" = nvidia_rs ] && [ -z "$unbound" ]; then
             echo "rmmod: can't unload module 'nvidia_rs': Resource temporarily unavailable" >&2
             exit 1
         fi
         [ "$1" = nvidia_rs ] && [ "${STUB_RMMOD_RC:-0}" = 0 ] && [ -f "$STUB_DRV/bind" ] && : > "$STUB_DRV/bind"
         exit ${STUB_RMMOD_RC:-0} ;;
  insmod) [ -n "$STUB_INSMOD_SRC" ] && echo "$STUB_INSMOD_SRC" > "$STUB_SRCFILE"
          [ -n "$STUB_INSMOD_NOTE" ] && cp "$STUB_INSMOD_NOTE" "$STUB_NOTEFILE"
          [ "${STUB_INSMOD_RC:-0}" = 0 ] && [ "${STUB_AUTOBIND:-1}" = 1 ] && : > "$STUB_DRV/0000:01:00.0"
          exit ${STUB_INSMOD_RC:-0} ;;
esac
'''


@unittest.skipUnless(SH, "needs sh")
class ShellTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="rl-test-"))
        sysfs = self.tmp / "sys"
        params = sysfs / "module/nvidia_rs/parameters"
        params.mkdir(parents=True)
        for k, v in (("pci_target", "0000:01:00.0"), ("runtime_engines", "Y"), ("gsp_abi", "580"),
                     ("driver_version", "580.178.04")):
            (params / k).write_text(v + "\n")
        drv = sysfs / "bus/pci/drivers/nvidia_rs"
        drv.mkdir(parents=True)
        (drv / "unbind").write_text("")
        (drv / "bind").write_text("")
        (drv / "0000:01:00.0").write_text("")
        self.drv = drv
        (params.parent / "refcnt").write_text("1\n")
        (params.parent / "holders").mkdir()
        dev = self.tmp / "dev"
        dev.mkdir()
        for n in ("nvidia-rs-rmapi-ctl", "nvidia-rs-rmapi-gpu0"):
            (dev / n).write_text("")
        bin_ = self.tmp / "bin"
        bin_.mkdir()
        for n in ("insmod", "rmmod"):
            (bin_ / n).write_text(STUB_TOOL, newline="\n")
            (bin_ / n).chmod(0o755)
        (self.tmp / "helper.py").write_text(STUB_HELPER)
        self.log = self.tmp / "calls.log"
        self.log.write_text("")
        (params.parent / "srcversion").write_text("5C0FFEE\n")
        self.notefile = params.parent / "notes/.note.gnu.build-id"
        self.notefile.parent.mkdir()
        self.notefile.write_bytes(note(b"GNU\0", 3, bytes.fromhex(BUILD_ID)))
        self.tool("modinfo", '[ "$1 $2" = "-F srcversion" ] && echo 5C0FFEE\n')
        self.readelf(BUILD_ID)
        self.dmesg = self.tmp / "dmesg.txt"
        self.dmesg.write_text(HZ_LINE + "\n")
        self.tool("dmesg", '[ "$1" = -n ] && exit 0\ncat "$STUB_DMESG"\n')
        self.pcidev = self.tmp / "pcidev"
        self.pcidev.mkdir()
        (self.pcidev / "enable").write_text("")
        (self.tmp / "uptime").write_text("123.45 99.0\n")

    def tool(self, name, body):
        path = self.tmp / "bin" / name
        path.write_text("#!/bin/sh\n" + body, newline="\n")
        path.chmod(0o755)

    def readelf(self, build_id):
        """readelf -n of a module: a .note.gnu.build-id section, then the .note.Linux one."""
        gnu = ("Displaying notes found in: .note.gnu.build-id\n  Owner  Data size  Description\n"
               f"  GNU    0x00000014 NT_GNU_BUILD_ID (unique build ID bitstring)\n    Build ID: {build_id}\n"
               if build_id else "")
        self.tool("readelf", f'[ "$1" = -n ] || exit 1\ncat <<EOF\n\n{gnu}\nDisplaying notes found in: '
                  '.note.Linux\n  Owner  Data size  Description\n  Linux  0x00000004 '
                  'func\n    description data: 00 00 00 00\nEOF\n')

    def write_note(self, build_id):
        path = self.tmp / ("note-" + build_id)
        path.write_bytes(note(b"GNU\0", 3, bytes.fromhex(build_id)))
        return path

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_script(self, **env_extra):
        p = lambda x: Path(x).as_posix()  # noqa: E731
        env = dict(os.environ)
        env.update({
            "RELOAD_SYS": p(self.tmp / "sys"), "RELOAD_DEV": p(self.tmp / "dev"),
            "RELOAD_INSMOD": p(self.tmp / "bin/insmod"), "RELOAD_RMMOD": p(self.tmp / "bin/rmmod"),
            "RELOAD_HELPER": p(self.tmp / "helper.py"), "RELOAD_PY": p(sys.executable),
            "RELOAD_LAUNCH": "0", "RELOAD_TMP": p(self.tmp / "work"), "RELOAD_KO": "/fake/nvidia_rs.ko",
            "RELOAD_MODINFO": p(self.tmp / "bin/modinfo"), "RELOAD_DMESG": p(self.tmp / "bin/dmesg"),
            "RELOAD_READELF": p(self.tmp / "bin/readelf"), "STUB_NOTEFILE": str(self.notefile),
            "RELOAD_UPTIME": p(self.tmp / "uptime"), "RELOAD_PCIDEV": p(self.pcidev),
            "REAL_HELPER_DIR": str(HERE), "STUB_LOG": str(self.log), "STUB_DMESG": str(self.dmesg),
            "STUB_HZ_LINE": HZ_LINE, "STUB_SRCFILE": str(self.tmp / "sys/module/nvidia_rs/srcversion"),
            "STUB_DRV": p(self.drv),
        })
        env.update(env_extra)
        t0 = time.monotonic()
        r = subprocess.run([SH, p(HERE / "gb202_reload.sh")], capture_output=True, text=True, env=env, timeout=120)
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(lines), 1, r.stdout + r.stderr)
        return json.loads(lines[0]), r.stdout, time.monotonic() - t0

    def calls(self):
        return self.log.read_text().split()

    def test_clean_run_passes_and_runs_every_phase(self):
        out, text, _ = self.run_script()
        self.assertIs(out["passed"], True, text)
        self.assertIs(out["build_id_match"], True)
        self.assertEqual(self.calls().count("fill"), 3)
        self.assertEqual(self.calls().count("scan"), 3)
        log = self.log.read_text()
        self.assertEqual(log.count("insmod /fake/nvidia_rs.ko pci_target=0000:01:00.0 runtime_engines=1 "
                                   "gsp_abi=580 driver_version=580.178.04"), 2, log)
        self.assertEqual(log.count("rmmod nvidia_rs"), 2, log)
        self.assertEqual((out["steps"]["unbind"], out["steps"]["bind"]), (0, 0))

    def test_each_rmmod_unbinds_the_pinned_gpu_first(self):
        out, text, _ = self.run_script()
        self.assertIs(out["passed"], True, text)
        for unbind, rmmod in (("unbind_rmmod", "rmmod"), ("unbind_big", "rmmod_big")):
            self.assertEqual((out["steps"][unbind], out["steps"][rmmod]), (0, 0), text)
            self.assertLess(text.index(f"RELOAD_LOG step {unbind} rc=0"), text.index(f"RELOAD_LOG step {rmmod} rc=0"))
        self.assertNotIn("Resource temporarily unavailable", text)

    def test_refcount_and_holders_are_logged_before_each_rmmod(self):
        (self.tmp / "sys/module/nvidia_rs/holders/nvidia_rs_drm").write_text("")
        _, text, _ = self.run_script()
        for step in ("rmmod", "rmmod_big"):
            want = f"RELOAD_LOG refcnt=1 holders=nvidia_rs_drm step={step}"
            self.assertIn(want, text)
            self.assertLess(text.index(want), text.index(f"RELOAD_LOG step {step} rc="))

    def test_rmmod_still_pinned_after_the_unbind_fails_with_the_refcount(self):
        (self.tmp / "sys/module/nvidia_rs/refcnt").write_text("2\n")
        out, text, _ = self.run_script(STUB_RMMOD_RC="1")
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "rmmod")
        self.assertEqual((out["steps"]["unbind_rmmod"], out["steps"]["rmmod"]), (0, 1))
        self.assertIn("RELOAD_OUT rmmod nvidia_rs still pinned after the unbind: refcnt=2 holders=none", text)
        self.assertIsNone(out["rmmod_hits"])
        # Still loaded: the GPU is bound back and (c) still runs.
        self.assertEqual((out["steps"]["insmod"], out["steps"]["bind_rmmod"]), (255, 0))
        self.assertEqual((out["steps"]["unbind"], out["steps"]["scan_unbind"]), (0, 0))
        self.assertEqual(out["steps"]["rmmod_big"], 255)

    def test_failed_unbind_before_rmmod_skips_the_rmmod(self):
        unbind = self.drv / "unbind"
        unbind.unlink()
        unbind.mkdir()
        out, _, _ = self.run_script()
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "unbind_rmmod")
        self.assertNotIn("rmmod", self.calls())
        self.assertEqual((out["steps"]["rmmod"], out["steps"]["insmod"]), (255, 255))

    def test_insmod_that_does_not_bind_is_followed_by_a_bind(self):
        out, text, _ = self.run_script(STUB_AUTOBIND="0")
        self.assertIs(out["passed"], True, text)
        for step in ("bind_rmmod", "bind_big"):
            self.assertIn(f"RELOAD_OUT {step} 0000:01:00.0 not bound: binding", text)
        self.assertEqual((self.drv / "bind").read_text().strip(), "0000:01:00.0")

    def test_insmod_that_binds_is_not_bound_twice(self):
        (self.drv / "bind").unlink()
        (self.drv / "bind").mkdir()
        out, text, _ = self.run_script()
        self.assertEqual((out["steps"]["bind_rmmod"], out["failed_step"]), (0, "bind"), text)
        self.assertIn("RELOAD_OUT bind_rmmod 0000:01:00.0 already bound", text)

    def test_foreign_write_targets_the_heap_base_between_unbind_and_rescan(self):
        out, text, _ = self.run_script()
        self.assertIs(out["passed"], True, text)
        lines = self.log.read_text().splitlines()
        want = f"pramin {self.pcidev.as_posix()}/resource0 0x200000 {8 * 256 + 64} 8"
        self.assertIn(want, lines)
        at = lines.index(want)
        self.assertEqual(lines[at - 1].split()[0], "fill")
        self.assertEqual(lines[at + 1].split()[0], "scan")
        self.assertEqual((self.pcidev / "enable").read_text().strip(), "0")

    def test_failed_foreign_write_fails_but_the_bind_still_runs(self):
        out, _, _ = self.run_script(STUB_PRAMIN="fail")
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "foreign_write")
        self.assertEqual(out["steps"]["scan_unbind"], 0)
        self.assertEqual(out["unbind_hits"], 0)

    def test_foreign_write_needs_the_heap_base(self):
        self.dmesg.write_text("")
        out, text, _ = self.run_script(STUB_QUEUE_SCAN="0,0,0")
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "foreign_write")
        self.assertNotIn("pramin", self.calls())
        self.assertIn("heap base unknown", text)

    def test_rebind_without_a_new_heap_zero_fails(self):
        out, text, _ = self.run_script(STUB_QUEUE_SCAN="1,1,0")
        self.assertIs(out["passed"], False, text)
        self.assertEqual(out["failed_step"], "heap_zero_again")
        self.assertEqual(out["unbind_hits"], 0)

    def test_heap_zero_lines_are_logged(self):
        _, text, _ = self.run_script()
        for when, count in (("after_insmod", 3), ("after_bind", 4), ("after_big", 5)):
            self.assertIn(f"RELOAD_LOG heap_zero {when} count={count} line={HZ_LINE}", text)

    def test_big_alloc_runs_right_after_its_own_reload(self):
        out, _, _ = self.run_script(RELOAD_BIG_PCT="85")
        self.assertEqual(out["steps"]["big"], 0)
        lines = self.log.read_text().splitlines()
        self.assertEqual([ln.split()[0] for ln in lines[-3:]], ["rmmod", "insmod", "big"])
        self.assertEqual(lines[-1], "big 85 123.45")

    def test_build_id_is_checked_at_start_after_insmod_and_after_bind(self):
        out, text, _ = self.run_script()
        self.assertIs(out["passed"], True, text)
        self.assertIs(out["build_id_match"], True)
        self.assertIn(f"RELOAD_LOG ko sha256=unknown srcversion=5C0FFEE build_id={BUILD_ID}", text)
        for when in ("start", "after_insmod", "after_bind"):
            self.assertIn(f"RELOAD_LOG loaded {when} srcversion=5C0FFEE build_id={BUILD_ID}", text)
        self.assertEqual(out["build_ids"], {k: BUILD_ID for k in ID_KEYS})

    def test_a_different_rust_build_with_the_same_srcversion_fails(self):
        # The scrub10 and scrub11 .ko: one srcversion, two sha256s.
        self.notefile.write_bytes(note(b"GNU\0", 3, bytes.fromhex(OTHER_ID)))
        out, text, _ = self.run_script(STUB_INSMOD_NOTE=str(self.write_note(BUILD_ID)))
        self.assertIs(out["passed"], False, text)
        self.assertEqual(out["failed_step"], "build_id")
        self.assertIn("start_build_id", out["build_id_reason"])
        self.assertIn(f"RELOAD_LOG loaded start srcversion=5C0FFEE build_id={OTHER_ID}", text)
        self.assertIn(f"RELOAD_LOG loaded after_insmod srcversion=5C0FFEE build_id={BUILD_ID}", text)

    def test_insmod_of_another_build_fails(self):
        out, text, _ = self.run_script(STUB_INSMOD_NOTE=str(self.write_note(OTHER_ID)))
        self.assertIs(out["passed"], False, text)
        self.assertEqual(out["failed_step"], "build_id")
        self.assertIn("insmod_build_id", out["build_id_reason"])

    def test_a_ko_without_a_build_id_note_stops_before_any_step(self):
        self.readelf("")
        out, text, _ = self.run_script()
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "build_id")
        self.assertIn("no GNU build-id note", out["build_id_reason"])
        self.assertIn("RELOAD_LOG no GNU build-id note in /fake/nvidia_rs.ko", text)
        self.assertEqual(self.calls(), [])

    def test_a_loaded_module_without_a_build_id_note_fails(self):
        self.notefile.unlink()
        out, text, _ = self.run_script()
        self.assertIs(out["passed"], False, text)
        self.assertEqual(out["failed_step"], "build_id")
        self.assertIn("RELOAD_LOG loaded start srcversion=5C0FFEE build_id=none", text)

    def test_a_helper_without_pramin_is_rejected_clearly(self):
        old = self.tmp / "old_helper.py"
        old.write_text('import sys\nsys.stderr.write("    vram_pattern.py fill N MIB\\n")\nsys.exit(64)\n')
        out, text, _ = self.run_script(RELOAD_HELPER=old.as_posix())
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "verdict")
        self.assertIn(f"RELOAD_LOG {old.as_posix()} lacks a vram_pattern.py subcommand (pramin buildid inload)", text)
        self.assertIn("helper=127", out["steps"])
        self.assertEqual(self.calls(), [])

    def test_a_stale_tree_helper_is_passed_over_for_one_with_pramin(self):
        repo = self.tmp / "repo"
        stale = repo / "gpu-trials/tools/gb202/vram_pattern.py"
        stale.parent.mkdir(parents=True)
        stale.write_text('import sys\nsys.stderr.write("    vram_pattern.py fill N MIB\\n")\nsys.exit(64)\n')
        (repo / "target").mkdir()
        shutil.copy(self.tmp / "helper.py", repo / "target/vram_pattern.py")
        out, text, _ = self.run_script(RELOAD_HELPER="", RELOAD_REPO=repo.as_posix())
        self.assertIs(out["passed"], True, text)
        self.assertIn(f"helper={(repo / 'target/vram_pattern.py').as_posix()} ", text)
        self.assertIn(f"RELOAD_LOG {stale.as_posix()} lacks a vram_pattern.py subcommand", text)

    def test_stale_words_after_each_reload_kind_fail(self):
        for i, key in enumerate(("inload", "rmmod", "unbind")):
            self.log.write_text("")
            hits = ["0", "0", "0"]
            hits[i] = "17"
            out, text, _ = self.run_script(STUB_SCAN=",".join(hits))
            self.assertIs(out["passed"], False, key)
            self.assertEqual(out[key + "_hits"], 17, text)

    def test_failed_insmod_stops_and_skips_the_unbind_phase(self):
        out, _, _ = self.run_script(STUB_INSMOD_RC="1")
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "insmod")
        self.assertIsNone(out["rmmod_hits"])
        self.assertEqual((out["steps"]["bind_rmmod"], out["steps"]["unbind"]), (255, 255))
        self.assertEqual(self.calls().count("fill"), 2)

    def test_failed_fill_skips_the_reload_and_fails(self):
        out, _, _ = self.run_script(STUB_FILL="0,fail")
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "fill_rmmod")
        self.assertNotIn("rmmod", self.calls())

    def test_wrong_live_params_skip_the_rmmod_phase(self):
        (self.tmp / "sys/module/nvidia_rs/parameters/gsp_abi").write_text("570\n")
        out, _, _ = self.run_script()
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "params")
        self.assertNotIn("rmmod", self.calls())
        self.assertEqual((out["steps"]["unbind_rmmod"], out["steps"]["unbind_big"]), (255, 255))
        self.assertEqual(out["steps"]["rmmod_big"], 255)

    def test_failed_bind_fails(self):
        bind = self.tmp / "sys/bus/pci/drivers/nvidia_rs/bind"
        bind.unlink()
        bind.mkdir()
        out, _, _ = self.run_script()
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "bind")
        self.assertIsNone(out["unbind_hits"])

    def test_missing_nodes_after_reload_time_out(self):
        bin_ = self.tmp / "bin"
        (bin_ / "rmmod").write_text(STUB_TOOL.replace('case', 'rm -f "$RELOAD_DEV"/nvidia-rs-*\ncase', 1),
                                    newline="\n")
        out, _, _ = self.run_script(RELOAD_T_NODES="2")
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "nodes_rmmod")

    def test_hung_rmmod_does_not_hang_the_script(self):
        out, _, took = self.run_script(STUB_RMMOD_SLEEP="60", RELOAD_T_RMMOD="2")
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "rmmod")
        self.assertEqual(out["steps"]["rmmod"], 124)
        self.assertEqual(out["steps"]["fill_unbind"], 255)
        self.assertLess(took, 40)

    def test_overall_budget_caps_each_step(self):
        out, _, took = self.run_script(STUB_RMMOD_SLEEP="60", RELOAD_BUDGET="20")
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "rmmod")
        self.assertEqual(out["steps"]["rmmod"], 124)
        self.assertLess(took, 40)

    def test_logs_the_ko_hash_srcversion_and_build_id(self):
        ko = self.tmp / "nvidia_rs.ko"
        ko.write_bytes(b"abc")
        (self.tmp / "sys/module/nvidia_rs/srcversion").write_text("5C0FFEE\n")
        modinfo = self.tmp / "bin/modinfo"
        modinfo.write_text('#!/bin/sh\n[ "$1 $2" = "-F srcversion" ] && echo 5C0FFEE\n', newline="\n")
        modinfo.chmod(0o755)
        out, text, _ = self.run_script(RELOAD_KO=ko.as_posix(), RELOAD_MODINFO=modinfo.as_posix())
        self.assertIs(out["passed"], True, text)
        sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        self.assertIn(f"RELOAD_LOG ko sha256={sha} srcversion=5C0FFEE build_id={BUILD_ID}", text)

    def test_private_sysfs_mount_is_unmounted(self):
        bin_ = self.tmp / "bin"
        (bin_ / "mount").write_text('#!/bin/sh\necho "mount $*" >> "$STUB_LOG"\ncp -R "$FAKE_SYS/." "$4"\n',
                                    newline="\n")
        (bin_ / "umount").write_text('#!/bin/sh\necho "umount $*" >> "$STUB_LOG"\n', newline="\n")
        for n in ("mount", "umount"):
            (bin_ / n).chmod(0o755)
        path = bin_.as_posix() + os.pathsep + os.environ.get("PATH", "")
        work_sys = (self.tmp / "work/sys").as_posix()
        out, text, _ = self.run_script(RELOAD_SYS="", FAKE_SYS=(self.tmp / "sys").as_posix(), PATH=path,
                                       STUB_DRV=work_sys + "/bus/pci/drivers/nvidia_rs")
        self.assertIs(out["passed"], True, text)
        log = self.log.read_text()
        self.assertIn(f"mount -t sysfs sysfs {work_sys}", log)
        self.assertIn(f"umount {work_sys}", log)


if __name__ == "__main__":
    unittest.main()
