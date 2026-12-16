"""tools/vbios_corpus_check.py on invented VBIOS images (no third-party bytes, no cargo run)."""
import contextlib
import errno
import hashlib
import io
import json
import os
import random
import shutil
import signal
import stat
import struct
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import vbios_corpus_check as vcc

CCB40 = (0x05000080, 0x06000d01)          # I2C port 0 (speed nibble 8); DP AUX port 1

# Holds an exclusive flock on argv[1] until stdin closes.
HOLD = ("import fcntl, os, sys; fd = os.open(sys.argv[1], os.O_RDWR); fcntl.flock(fd, fcntl.LOCK_EX)\n"
        "print('locked', flush=True); sys.stdin.read()\n")


# C3: every process a test starts runs in a new session of its own (spawned). On leaving the test, every
# process of that session is killed and waited for, and the child is reaped, whatever the test saw and
# whether or not a marker file was written. A process leaves a session only by setsid(), which nothing
# here calls. A test body does not reap its child (exited() waits without reaping), so the child's pid,
# which is the session id, cannot be given to another process before the session is killed.
def kill_session(sid):
    """SIGKILLs every live process of session `sid`; True when none was left."""
    found = False
    for e in os.listdir("/proc"):
        if not e.isdigit():
            continue
        try:
            fd = os.pidfd_open(int(e))       # the signal goes to this process, never to a later one with its pid
        except (ProcessLookupError, PermissionError):
            continue
        try:
            with open(f"/proc/{e}/stat") as f:
                st = f.read().rsplit(")", 1)[1].split()
            if int(st[3]) == sid and st[0] not in "ZX":
                found = True
                signal.pidfd_send_signal(fd, signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError):
            pass
        finally:
            os.close(fd)
    return not found


def session_alive(sid):
    """Pids of the live (not zombie) processes of session `sid`."""
    out = []
    for e in (e for e in os.listdir("/proc") if e.isdigit()):
        with contextlib.suppress(FileNotFoundError, ProcessLookupError), open(f"/proc/{e}/stat") as f:
            st = f.read().rsplit(")", 1)[1].split()
            if int(st[3]) == sid and st[0] not in "ZX":
                out.append(int(e))
    return out


@contextlib.contextmanager
def spawned(*argv, **kw):
    """Popen of `argv` in a new session; see C3 above."""
    p = subprocess.Popen([str(a) for a in argv], start_new_session=True, **kw)
    try:
        yield p
    finally:
        for _ in range(600):
            if kill_session(p.pid):
                break
            time.sleep(0.05)
        else:
            raise AssertionError(f"session {p.pid} did not end")
        p.wait(timeout=60)
        for f in (p.stdin, p.stdout, p.stderr):
            if f:
                f.close()


def exited(p):
    """Waits until child `p` has exited and returns its wait status, leaving it unreaped (C3)."""
    for _ in range(600):
        info = os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if info:
            return info
        time.sleep(0.1)
    raise AssertionError(f"process {p.pid} did not exit")


def dead_pid():
    """The pid of a process that has exited (as a run in another PID namespace looks from here)."""
    with spawned(sys.executable, "-c", "pass") as p:
        exited(p)
    return p.pid


def stale_run(root, pid, tag="stale"):
    """A run directory as the tool leaves it after SIGKILL: a view and an unheld lock file."""
    d = root / f"run-{pid}-{tag}"
    d.mkdir()
    (d / "view").write_bytes(b"x")
    os.close(os.open(d / "lock", os.O_CREAT | os.O_WRONLY, 0o600))
    return d


def wait_gone(pid):
    """Waits until `pid` (not a child of this process) has exited and closed its files."""
    for _ in range(600):
        try:
            with open(f"/proc/{pid}/stat") as f:
                if f.read().rsplit(")", 1)[1].split()[0] in "ZX":
                    return
        except FileNotFoundError:
            return
        time.sleep(0.1)
    raise AssertionError(f"process {pid} did not exit")


# The tool's staging and harness, with STOP_TIMEOUT = argv[2], on a "cargo" found through PATH.
TOOL = ("import sys; sys.path.insert(0, sys.argv[1]); import vbios_corpus_check as v\n"
        "v.STOP_TIMEOUT = float(sys.argv[2])\n"
        "with v.staging() as (d, lock):\n    print(d, flush=True)\n"
        "    v.run_harness(d, d / 'list', d / 'out', d / 'fl', d / 'fz', 0, 1, lock)\n")


# TOOL, where stop_group first sends SIGHUP and SIGINT to the tool itself: a second and third signal
# that arrive while the shutdown started by the first one kills cargo's group.
TOOL_SIGNALS_IN_SHUTDOWN = TOOL.replace(
    "with v.staging()",
    "import os, signal\nreal = v.stop_group\n"
    "def stop_group(p):\n    os.kill(os.getpid(), signal.SIGHUP); os.kill(os.getpid(), signal.SIGINT); real(p)\n"
    "v.stop_group = stop_group\nwith v.staging()", 1)


# TOOL, where SIGTERM is sent at the first line run_harness's run() executes after cargo's wait returns:
# a cancellation at normal completion, before the group kill.
TOOL_CANCEL_AFTER_WAIT = TOOL.replace(
    "with v.staging()",
    "import linecache, os, signal\nstate = {'after': False, 'sent': False}\n"
    "def line(frame, event, arg):\n"
    "    if event == 'line' and not state['sent']:\n"
    "        if state['after']:\n"
    "            state['sent'] = True; os.kill(os.getpid(), signal.SIGTERM)\n"
    "        elif 'os.waitid(' in linecache.getline(frame.f_code.co_filename, frame.f_lineno):\n"
    "            state['after'] = True\n"
    "    return line\n"
    "def call(frame, event, arg):\n"
    "    return line if frame.f_code.co_name == 'run' and frame.f_code.co_filename == v.__file__ else None\n"
    "sys.settrace(call)\nwith v.staging()", 1)


def fake_cargo(bin_dir, body):
    cargo = Path(bin_dir, "cargo")
    cargo.write_text("#!/bin/sh\n" + body)
    cargo.chmod(0o700)


def wait_file(path, proc):
    for _ in range(600):
        if path.exists() or proc.poll() is not None:
            break
        time.sleep(0.1)
    return path.read_text()


def image(device=0x1380, ccb=CCB40, isbn=b"BV"):
    """A PCI image with a BIT 'P' token, a DCB 4.0 header and CCB, and optionally a 0x70 image."""
    b = bytearray(0x800)
    b[0:3] = b"\x55\xaa\x04"
    struct.pack_into("<HH", b, 0x18, 0x40, 0)
    struct.pack_into("<H", b, 0x36, 0x300)
    struct.pack_into("<4sHHHH", b, 0x40, b"PCIR", 0x10de, device, 0, 0x18)
    struct.pack_into("<HHBB", b, 0x50, 4, 0, 0, 0x00 if isbn else 0x80)
    hdr = bytearray(b"\xff\xb8BIT\x00\x00\x01\x0c\x06\x01\x00")
    hdr[11] = (-sum(hdr)) & 0xff
    b[0x100:0x10c] = hdr
    b[0x10c:0x112] = struct.pack("<BBHH", ord("P"), 2, 0x68, 0x200)
    for off, ptr in ((0x00, 0x400), (0x04, 0x410), (0x0c, 0x420), (0x10, 0x430), (0x24, 0x440), (0x28, 0x450)):
        struct.pack_into("<I", b, 0x200 + off, ptr)
    struct.pack_into("<BBBBHI", b, 0x300, 0x40, 0x17, 1, 8, 0x380, 0x4edcbdcb)
    b[0x380:0x384] = bytes((0x40, 4, len(ccb), 4))
    for i, raw in enumerate(ccb):
        struct.pack_into("<I", b, 0x384 + 4 * i, raw)
    kinds = [isbn] if isinstance(isbn, bytes) else list(isbn or ())
    for n, kind in enumerate(kinds):
        x = bytearray(0x200)
        x[0:2] = b"\x55\xaa"
        struct.pack_into("<H", x, 0x18, 0x40)
        struct.pack_into("<4sHHHH", x, 0x40, b"PCIR", 0x10de, device, 0, 0x18)
        struct.pack_into("<HHBB", x, 0x50, 1, 0, 0x70, 0x80 if n == len(kinds) - 1 else 0x00)
        x[0x58:0x64] = b"ISBN\x00\x00\x00\x00\x00\x00" + kind
        b += x
    return bytes(b)


def nvflash(img, prefix=0x600):
    return b"NVGI" + bytes(prefix - 4) + img


ENVY = """BIT table at 0x0100 version 1.0
BIT table 'P' version 2 at 0x0200 length 0x0068

BIT table 'P' at 0x10c, version 2
0x00: 0x0400 => PERFORMANCE TABLE
0x04: 0x0410 => MEMORY TIMINGS MAPPING TABLE
0x0c: 0x0420 => VOLTAGE TABLE
0x10: 0x0430 => THERMAL TABLE
0x24: 0x0440 => VENTURA TABLE
0x28: 0x0450 => POWER SENSE TABLE

DCB table at 0x0300 version 4.0 unk16 0x01
DCB 0: type 2 [TMDS] I2C 0 heads 0 1 CONN 0 [0x30] conntag 0 LOCAL OR 0 links 0 1 HDMI
DCB 1: type 0 [ANALOG] I2C 0 heads 0 1 CONN 0 [0x30] conntag 0 LOCAL OR 1
DCB 2: type 14 [EOL]
CONN 0: type 0x30 [DVI_I] tag 0 HPD_0
"""


def envy_text(data):
    """ENVY as `nvbios` prints it for the PCI image of `data` (image frame)."""
    n = len(data) - vcc.nvidia_image(data)[0]
    return f"BIOS size 0x{n:x} [orig: 0x{n:x}], 2 valid parts:\n\n" + ENVY


def parsed(base=0, ok=True, pmgr0=0, links_crt=0):
    """What the harness prints for `image()` seen with its image at `base`."""
    out = [{"type": 2, "i2c": 0, "heads": 3, "conn": 0, "bus": 0, "loc": 0, "or": 1, "links": 3,
            "ctype": 0x30, "cloc": 0, "chp": 1, "pmgr": 0, "aux": -1},
           {"type": 0, "i2c": 0, "heads": 3, "conn": 0, "bus": 0, "loc": 0, "or": 2, "links": links_crt,
            "ctype": 0x30, "cloc": 0, "chp": 1, "pmgr": 0, "aux": -1}]
    dcb = {"ok": ok, "count": 2, "conns": 1, "ccb_present": True, "supported_mask": 3, "ddc_mask": 3,
           "boot_mask": 0, "outputs": out,
           "ccb": [{"idx": 0, "raw": CCB40[0], "pmgr": pmgr0, "aux": -1, "khz": 300},
                   {"idx": 1, "raw": CCB40[1], "pmgr": -1, "aux": 1, "khz": 100}]}
    perf = {"perf": 0x400, "memory_clock": 0x410, "voltage": 0x420, "thermal": 0x430,
            "power_sensors": 0x440, "power_capping": 0x450}
    return {"dcb": dcb if ok else {"ok": False}, "enum": {"count": 2, "same": True},
            "bit": {"offset": base + 0x100, "tokens": [[80, 2, 0x68, 0x200]], "perf": perf}}


class CorpusCheckTests(unittest.TestCase):
    def corpus(self, tmp, files):
        d = Path(tmp) / "roms"
        d.mkdir()
        for name, data in files.items():
            (d / name).write_bytes(data)
        envy = Path(tmp) / "envy"
        envy.mkdir()
        for data in files.values():
            (envy / (hashlib.sha256(data).hexdigest() + ".txt")).write_text(envy_text(data))
        return d, envy

    def run_tool(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = vcc.main([str(a) for a in args])
        return rc, out.getvalue()

    def test_inventory_identity_and_manifest(self):
        a, b = image(), nvflash(image(device=0x1401))
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "a.rom").write_bytes(a)
            (d / "copy.rom").write_bytes(a)
            (d / "b.rom").write_bytes(b)
            (d / "notes.txt").write_text("not a ROM")
            imgs, skipped = vcc.inventory([str(d)])
            again, _ = vcc.inventory([str(d / "b.rom"), str(d / "a.rom")])
        self.assertEqual(len(imgs), 2)
        self.assertEqual(skipped, {"no PCI ROM image with vendor 10de": 1})
        ra, rb = imgs[hashlib.sha256(a).hexdigest()], imgs[hashlib.sha256(b).hexdigest()]
        self.assertEqual(len(ra["paths"]), 2)
        self.assertEqual((ra["prefix"], ra["file_kind"], ra["family_inferred"]), (0, "image-at-0", "GM107"))
        self.assertEqual((rb["prefix"], rb["file_kind"], rb["family_inferred"]), (0x600, "raw-ifr", "GM206"))
        self.assertEqual(vcc.manifest_hash(imgs), vcc.manifest_hash(again))
        lines = "".join(f"{s} {len(x)}\n" for s, x in sorted((hashlib.sha256(x).hexdigest(), x) for x in (a, b)))
        self.assertEqual(vcc.manifest_hash(imgs), hashlib.sha256(lines.encode()).hexdigest())

    def test_representations(self):
        img = image()
        raw = nvflash(img)
        rec = {"prefix": 0x600, "family_inferred": "GM107", "file_kind": "raw-ifr"}
        v = {n: (bases, prov, data) for n, bases, prov, data in vcc.views(rec, raw)}
        self.assertEqual(set(v), {"image", "raw-file", "prom-rotated"})
        self.assertEqual(v["image"][2], img)
        self.assertEqual(v["raw-file"][:2], ((0x600,), "as stored (raw-ifr)"))
        bases, prov, rot = v["prom-rotated"]
        self.assertEqual((bases, prov, len(rot)), ((0, 0x40000), "synthetic (one GM107 board's layout)", 0x80000))
        # the reads of the one GM107 board (#1426): 55 AA at 0, NVGI at 0x3fa00, 55 AA at 0x40000,
        # 0xffffffff at 0x7fa00; not a 256 KiB mirror
        self.assertEqual(rot[:len(img)], img)
        self.assertEqual(rot[0x3fa00:0x3fa04], b"NVGI")
        self.assertEqual(rot[0x40000:0x40000 + len(img)], img)
        self.assertEqual(rot[0x7fa00:0x7fa04], b"\xff" * 4)
        self.assertNotEqual(rot[0x40000:], rot[:0x40000])
        rec["family_inferred"] = "GM206"
        self.assertEqual({n: p for n, _, p, _ in vcc.views(rec, raw)}["prom-rotated"],
                         "synthetic (GM107 layout, other family)")
        self.assertNotIn("prom-rotated", [n for n, *_ in vcc.views(rec, raw + bytes(0x40000))])
        self.assertEqual([n for n, *_ in vcc.views({"prefix": 0}, img)], ["image"])

    def test_coordinate_frames(self):
        img, raw = image(), nvflash(image())
        rec = {"prefix": 0x600, "size": len(raw), "family_inferred": "GM107", "file_kind": "raw-ifr"}
        vs = {n: {"image_bases": list(b), "image_bytes": len(img)} for n, b, _, _ in vcc.views(rec, raw)}
        self.assertEqual(vcc.to_image(vs["raw-file"], 0x700), 0x100)
        self.assertIsNone(vcc.to_image(vs["raw-file"], 0x100))                  # inside the IFR
        self.assertEqual(vcc.to_image(vs["prom-rotated"], 0x40100), 0x100)      # second copy
        self.assertIsNone(vcc.to_image(vs["prom-rotated"], 0x3fa00))
        # what envytools nvbios prints for the image and for the prefixed file as stored
        on_image = ENVY.replace("BIT table at", f"BIOS size 0x{len(img):x} [orig: 0x{len(img):x}], 2 valid parts:\nBIT table at")
        on_file = (f"BIOS size 0x{len(raw):x} [orig: 0x{len(raw):x}], 0 valid parts:\n"
                   "BIT table at 0x0700 version 1.0\nBIT table 'P' version 2 at 0x0200 length 0x0068\n")
        self.assertEqual(vcc.envy_frame(on_image, rec), "image")
        self.assertEqual(vcc.envy_frame(on_file, rec), "file")
        self.assertIsNone(vcc.envy_frame("BIOS size 0x10 [orig: 0x10], 0 valid parts:\n", rec))
        self.assertIsNone(vcc.envy_frame(ENVY, rec))                            # no size line
        self.assertEqual(vcc.envy_frame(on_image, {"prefix": 0, "size": len(img)}), "image")
        e_img, e_file = vcc.envy_bit(on_image), vcc.envy_bit(on_file)
        for name, base in (("image", 0), ("raw-file", 0x600), ("prom-rotated", 0)):
            p = parsed(base=base)
            self.assertEqual(vcc.cmp_bit(p, e_img, vs[name])[0], "agree", name)
            self.assertEqual(vcc.cmp_bit(p, e_file, vs[name], 0x600)[0], "agree", name)
            self.assertEqual(vcc.cmp_bit(p, e_file, vs[name])[0], "semantic-discrepancy", name)
        self.assertEqual(vcc.cmp_bit(parsed(base=0x40000), e_img, vs["prom-rotated"])[0], "agree")
        self.assertEqual(vcc.cmp_bit(parsed(base=-0x100), e_img, vs["raw-file"])[1][0],
                         "BIT image offset: envytools 0x100 (text 0x100), parser outside the image (view 0x0)")
        d, b = vcc.envy_dcb(on_file), vcc.envy_bit(on_file)
        for c in ("dcb", "perf"):
            self.assertEqual(vcc.compare(c, parsed(), vs["image"], rec, on_file, "file", d, b, None)[0], "no-reference")
        self.assertEqual(vcc.compare("bit", parsed(), vs["image"], rec, on_file, "file", d, b, None)[0], "agree")
        self.assertEqual(vcc.compare("bit", parsed(), vs["image"], rec, on_file, None, d, b, None)[0], "no-reference")

    def test_references(self):
        dver, ver, ent = vcc.spec_ccb(image())
        self.assertEqual((dver, ver), (0x40, 0x40))
        self.assertEqual({i: e[:2] for i, e in ent.items()}, {0: (0, None), 1: (None, 1)})
        v41 = bytearray(image())
        v41[0x380] = 0x41
        struct.pack_into("<I", v41, 0x384, (0x1f << 5) | 3)
        self.assertEqual(vcc.spec_ccb(bytes(v41))[2][0][:2], (3, None))
        self.assertEqual(vcc.spec_ccb(bytes(0x400)), "no DCB 4.x header")
        self.assertEqual(vcc.isbn(image()), "ISBN BV")
        self.assertEqual(vcc.isbn(image(isbn=None)), "no 0x70 image")
        self.assertEqual(vcc.isbn(image(isbn=b"RI")), "ISBN RI")
        # Stock skips a non-RI 0x70 image and continues (_nv037083rm): BV then RI locates RI.
        self.assertEqual(vcc.isbn(image(isbn=(b"BV", b"RI"))), "ISBN RI")
        self.assertEqual(vcc.isbn(image(isbn=(b"BV", b"BV"))), "ISBN BV")
        e = vcc.envy_bit(ENVY)
        self.assertEqual((e["offset"], e["tokens"], e["perf"]["ptrs"][0x28]), (0x100, [(80, 2, 0x200, 0x68)], 0x450))
        d = vcc.envy_dcb(ENVY)
        self.assertEqual((d["version"], len(d["entries"]), d["hpd"]), ("4.0", 2, {0: 1}))

    def test_categories(self):
        img = image()
        d, b, spec = vcc.envy_dcb(ENVY), vcc.envy_bit(ENVY), vcc.spec_ccb(img)
        good = parsed()
        self.assertEqual(vcc.cmp_dcb(good, d)[0], "agree")
        self.assertEqual(vcc.cmp_dcb(parsed(links_crt=3), d)[0], "agree")       # CRT links not compared
        wrong = parsed()
        wrong["dcb"]["outputs"][0]["heads"] = 1
        self.assertEqual(vcc.cmp_dcb(wrong, d), ("semantic-discrepancy", ["out0 heads: envytools 3, parser 1"]))
        self.assertEqual(vcc.cmp_dcb(parsed(ok=False), d)[0], "parse-failure")
        self.assertEqual(vcc.cmp_dcb(good, {"version": "3.0", "entries": [], "hpd": {}})[0], "unsupported-format")
        self.assertEqual(vcc.cmp_ccb(good, spec)[0], "agree")
        self.assertEqual(vcc.cmp_ccb(parsed(pmgr0=-1), spec)[0], "semantic-discrepancy")
        self.assertEqual(vcc.cmp_ccb(good, "no CCB")[0], "unsupported-format")
        at0, at600 = {"image_bases": [0], "image_bytes": len(img)}, {"image_bases": [0x600], "image_bytes": len(img)}
        self.assertEqual(vcc.cmp_bit(good, b, at0)[0], "agree")
        self.assertEqual(vcc.cmp_bit(parsed(base=0x600), b, at600)[0], "agree")
        self.assertEqual(vcc.cmp_bit(parsed(base=0x600), b, at0)[0], "semantic-discrepancy")
        self.assertEqual(vcc.cmp_perf(good, b)[0], "agree")
        bad = parsed()
        bad["bit"]["perf"]["thermal"] = 0x420
        self.assertEqual(vcc.cmp_perf(bad, b)[0], "semantic-discrepancy")
        bad["bit"]["perf"] = {"err": 55}
        self.assertEqual(vcc.cmp_perf(bad, b)[0], "parse-failure")

    def test_a_reference_is_found_by_the_full_digest_only(self):
        # A reference named by a 16-digit prefix (the old naming) is not used: a prefix does not prove
        # that the reference was made from this image. Renamed to the full digest, it is used.
        data = image()
        with TemporaryDirectory() as tmp:
            roms, envy = self.corpus(tmp, {"a.rom": data})
            sha = hashlib.sha256(data).hexdigest()
            jl = Path(tmp) / "parser.jsonl"
            jl.write_text(json.dumps({"key": sha + ".image", **parsed()}) + "\n")
            dcb = []
            for name in (sha[:16], sha):
                for old in envy.iterdir():
                    old.rename(envy / f"{name}.txt")
                rep = Path(tmp) / "report.json"
                rc, _ = self.run_tool(roms, "--envytools-dir", envy, "--parser-jsonl", jl, "--checks", "dcb",
                                      "--json", rep)
                self.assertEqual(rc, 0)
                counts = json.loads(rep.read_text())["summary"]["dcb"]["image/as stored"]
                dcb.append({k: v for k, v in counts.items() if v})
        self.assertEqual(dcb, [{"no-reference": 1}, {"agree": 1}])

    def test_recorded_parser_rows_join_by_the_full_digest_only(self):
        # A recorded row keyed by a 16-digit prefix (the old key) belongs to no image of this corpus.
        data = image()
        with TemporaryDirectory() as tmp:
            roms, envy = self.corpus(tmp, {"a.rom": data})
            sha = hashlib.sha256(data).hexdigest()
            counts = []
            for key in (sha[:16], sha):
                jl = Path(tmp) / "parser.jsonl"
                jl.write_text(json.dumps({"key": key + ".image", **parsed()}) + "\n")
                rep = Path(tmp) / "report.json"
                rc, _ = self.run_tool(roms, "--envytools-dir", envy, "--parser-jsonl", jl, "--checks", "dcb",
                                      "--json", rep)
                self.assertEqual(rc, 0)
                got = json.loads(rep.read_text())["summary"]["dcb"]["image/as stored"]
                counts.append({k: v for k, v in got.items() if v})
        self.assertEqual(counts, [{"no-reference": 1}, {"agree": 1}])

    def test_end_to_end_with_recorded_parser_output(self):
        files = {"lab.rom": image(), "flash.rom": nvflash(image(device=0x1381, isbn=None))}
        with TemporaryDirectory() as tmp:
            roms, envy = self.corpus(tmp, files)
            (envy / (hashlib.sha256(files["flash.rom"]).hexdigest() + ".txt")).unlink()
            lines = []
            for data in files.values():
                sha = hashlib.sha256(data).hexdigest()
                lines.append({"key": sha + ".image", **parsed()})
                lines.append({"key": sha + ".prom-rotated", **parsed()})
                lines.append({"key": sha + ".raw-file", **parsed(base=0x600, ok=False)})
            jl = Path(tmp) / "parser.jsonl"
            jl.write_text("".join(json.dumps(x) + "\n" for x in lines))
            outs = []
            for _ in range(2):
                rep = Path(tmp) / "report.json"
                rc, text = self.run_tool(roms, "--envytools-dir", envy, "--parser-jsonl", jl, "--json", rep, "--no-paths")
                self.assertEqual(rc, 0)
                outs.append(rep.read_text())
        self.assertEqual(outs[0], outs[1])
        r = json.loads(outs[0])
        self.assertNotIn(files["lab.rom"][:64].hex(), outs[0])
        self.assertEqual(r["corpus"]["images"], 2)
        self.assertEqual(r["corpus"]["file_kinds"], {"image-at-0": 1, "raw-ifr": 1})
        s = r["summary"]
        self.assertEqual(s["dcb"]["image/as stored"]["agree"], 1)
        self.assertEqual(s["dcb"]["image/synthetic (prefix removed)"]["no-reference"], 1)
        self.assertEqual(s["ccb"]["raw-file/as stored (raw-ifr) CCB 0x40"]["parse-failure"], 1)
        self.assertEqual(s["ccb"]["prom-rotated/synthetic (one GM107 board's layout) CCB 0x40"]["agree"], 1)
        self.assertEqual(s["isbn"], {"ISBN BV": 1, "no 0x70 image": 1})
        self.assertNotIn("paths", r["images"][0])
        self.assertEqual(s["bit"]["image/as stored"]["agree"], 1)
        self.assertEqual(s["perf"]["image/as stored"]["agree"], 1)
        self.assertEqual(r["images"][0]["envytools_frame"] if "envytools_frame" in r["images"][0]
                         else r["images"][1]["envytools_frame"], "image")
        self.assertIn("ccb   prom-rotated/synthetic (one GM107 board's layout) CCB 0x40", text)

    def test_bytes_only_run_needs_no_cargo(self):
        with TemporaryDirectory() as tmp:
            roms, _ = self.corpus(tmp, {"a.rom": image()})
            rc, text = self.run_tool(roms, "--no-parser")
        self.assertEqual(rc, 0)
        self.assertIn("isbn  ISBN BV", text)

    def test_symbolic_links_are_followed_only_when_named(self):
        with TemporaryDirectory() as tmp:
            outside = Path(tmp) / "outside.rom"
            outside.write_bytes(image(device=0x1401))
            roms, _ = self.corpus(tmp, {"a.rom": image()})
            (roms / "link.rom").symlink_to(outside)
            imgs, skipped = vcc.inventory([str(roms)])
            self.assertEqual([r["device"] for r in imgs.values()], ["10de:1380"])
            self.assertEqual(skipped, {"symbolic link in a directory (not followed)": 1})
            named, skipped = vcc.inventory([str(roms / "link.rom")])
            self.assertEqual([r["device"] for r in named.values()], ["10de:1401"])
            self.assertEqual(skipped, {})

    def test_parsers_need_python_3_11_before_cargo_starts(self):
        with TemporaryDirectory() as tmp:
            roms, _ = self.corpus(tmp, {"a.rom": image()})
            with mock.patch.object(vcc.sys, "version_info", (3, 10, 14)), \
                    mock.patch.object(vcc, "run_harness") as harness, \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as stop:
                    self.run_tool(roms)
                self.assertEqual(stop.exception.code, 2)
                self.assertIn("Python 3.11", err.getvalue())
                harness.assert_not_called()
                rc, _ = self.run_tool(roms, "--no-parser")       # bytes only still runs
                self.assertEqual(rc, 0)

    def test_the_npde_length_is_a_16_bit_word(self):
        # Image 0: PCIR not last, 2 blocks; NPDE length 0x010a (16-bit), 1 block, indicator 0x80 (last).
        # Image 1 at 0x200 is a 0x70 image with an RI record that the last-image decision excludes. A
        # one-byte read gives length 0x0a (< 0x0b), clears "last" and reports the RI record.
        b = bytearray(0x400)
        b[0:3] = b"\x55\xaa\x02"
        struct.pack_into("<H", b, 0x18, 0x40)
        struct.pack_into("<4sHHHH", b, 0x40, b"PCIR", 0x10de, 0x1380, 0, 0x18)
        struct.pack_into("<HHBB", b, 0x50, 2, 0, 0x00, 0x00)
        struct.pack_into("<4sHHHB", b, 0x60, b"NPDE", 0x101, 0x010a, 1, 0x80)
        x = 0x200
        b[x:x + 2] = b"\x55\xaa"
        struct.pack_into("<H", b, x + 0x18, 0x40)
        struct.pack_into("<4sHHHH", b, x + 0x40, b"PCIR", 0x10de, 0x1380, 0, 0x18)
        struct.pack_into("<HHBB", b, x + 0x50, 1, 0, 0x70, 0x80)
        b[x + 0x58:x + 0x64] = b"ISBN\x00\x00\x00\x00\x00\x00RI"
        self.assertEqual(vcc.isbn(bytes(b)), "no 0x70 image")
        struct.pack_into("<H", b, 0x66, 0x000a)                       # a short NPDE: the chain goes on
        self.assertEqual(vcc.isbn(bytes(b)), "ISBN RI")

    def test_malformed_inputs(self):
        # the two reported cases: PCIR vendor present but device word cut off; NPDE signature only
        b = bytearray(32)
        b[0:2] = b"\x55\xaa"
        struct.pack_into("<H", b, 0x18, 0x1a)
        struct.pack_into("<4sH", b, 0x1a, b"PCIR", 0x10de)
        self.assertIsNone(vcc.nvidia_image(bytes(b)))
        self.assertEqual(vcc.nvidia_image(b"\x55\xaa" + bytes(0x3e) + image()), (0x40, 0x1380))   # a later one is kept
        # NPDE sits at the 16-byte aligned absolute position (0x1a + 0x20 + 0xf) & ~0xf = 0x40;
        # signature and version are present, the header length is cut off.
        b = bytearray(0x46)
        b[0:2] = b"\x55\xaa"
        struct.pack_into("<H", b, 0x18, 0x1a)
        struct.pack_into("<4sHHHH", b, 0x1a, b"PCIR", 0x10de, 0x1380, 0, 0x20)
        struct.pack_into("<4sH", b, 0x40, b"NPDE", 0x101)
        self.assertEqual(vcc.isbn(bytes(b)), "malformed (NPDE ends in the file)")
        # every truncation and seeded byte changes of both file kinds, through every reader of bytes
        rnd = random.Random(0x1426)
        for whole in (image(), nvflash(image())):
            mutants = [whole[:n] for n in range(len(whole) + 1)]
            for _ in range(3000):
                m = bytearray(whole)
                for _ in range(rnd.randint(1, 4)):
                    m[rnd.randrange(len(m))] = rnd.randrange(256)
                mutants.append(bytes(m))
            for m in mutants:
                found = vcc.nvidia_image(m)
                if found is None:
                    continue
                rec = {"prefix": found[0], "size": len(m), "family_inferred": "GM107", "file_kind": "raw-ifr"}
                img = m[found[0]:]
                vcc.views(rec, m)
                vcc.spec_ccb(img)
                self.assertIsInstance(vcc.isbn(img), str)
        # envytools text cut at every character
        t = envy_text(image())
        for n in range(len(t) + 1):
            vcc.envy_dcb(t[:n])
            vcc.envy_bit(t[:n])
            vcc.envy_frame(t[:n], {"prefix": 0, "size": len(image())})
        self.assertEqual(vcc.envy_dcb("DCB table at 0x10 version 4.0\nDCB 0: garbage\n")["entries"], [])

    def test_identity_views_and_references_come_from_one_read(self):
        with TemporaryDirectory() as tmp:
            roms, _ = self.corpus(tmp, {"a.rom": image(isbn=b"BV")})
            path, real = roms / "a.rom", vcc.inventory

            def replaced_after_hashing(args):
                found = real(args)
                path.write_bytes(image(isbn=b"RI"))
                return found
            rep = Path(tmp) / "r.json"
            with mock.patch.object(vcc, "inventory", replaced_after_hashing):
                self.assertEqual(self.run_tool(roms, "--no-parser", "--json", rep)[0], 0)
            r = json.loads(rep.read_text())["images"][0]
        self.assertEqual((r["sha256"], r["results"]["isbn"]), (hashlib.sha256(image(isbn=b"BV")).hexdigest(), "ISBN BV"))

    def test_seed_and_count_arguments(self):
        with TemporaryDirectory() as tmp:
            roms, _ = self.corpus(tmp, {"a.rom": image()})
            for bad in (["--seed", "0"], ["--seed", hex(1 << 64)], ["--fuzz", "-1"]):
                with self.assertRaises(SystemExit) as e, contextlib.redirect_stderr(io.StringIO()):
                    self.run_tool(roms, "--no-parser", *bad)
                self.assertEqual(e.exception.code, 2, bad)
        f = vcc.fuzz_summary({"attempts": [6000, 6000], "distinct": [5100, 4900], "panics": []}, 0x1426, 3000, 2)
        self.assertEqual((f["attempts"], f["distinct_mutated_inputs"]), ({"dcb": 6000, "bit": 6000}, {"dcb": 5100, "bit": 4900}))

    def test_staging_is_private_cleaned_and_reclaimed(self):
        with TemporaryDirectory() as xdg, mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": xdg}):
            root = vcc.staging_root()
            self.assertEqual(stat.S_IMODE(os.lstat(root).st_mode), 0o700)
            stale = stale_run(root, dead_pid())
            (root / "other").mkdir()
            with self.assertRaises(RuntimeError), vcc.staging() as (d, _):
                self.assertEqual(sorted(os.listdir(d)), ["lock"])
                self.assertEqual(stat.S_IMODE(os.lstat(d / "lock").st_mode), 0o600)
                self.assertEqual(vcc.reclaim_one(d), "held")          # its own lock is taken
                (d / "view").write_bytes(b"x")
                raise RuntimeError
            self.assertFalse(stale.exists())
            self.assertEqual(os.listdir(root), ["other"])
            for sig in (signal.SIGTERM, signal.SIGINT):
                code = ("import os, signal, sys, time; sys.path.insert(0, sys.argv[1]); import vbios_corpus_check as v\n"
                        "with v.staging() as (d, _):\n    (d / 'view').write_bytes(b'x'); print(d, flush=True)\n"
                        "    os.kill(os.getpid(), int(sys.argv[2])); time.sleep(0.2)\n"
                        "    v.check_cancelled()\n")                      # where run_harness starts
                with spawned(sys.executable, "-c", code, ROOT / "tools", int(sig), stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True) as p:
                    d = Path(p.stdout.readline().strip())
                    status = exited(p)
                self.assertNotEqual((status.si_code, status.si_status), (os.CLD_EXITED, 0), sig)
                self.assertFalse(d.exists(), sig)
            os.chmod(root, 0o755)
            with self.assertRaises(OSError):
                vcc.staging_root()

    def test_a_signal_during_cleanup_does_not_cut_it_short(self):
        # C4. A second thread is alive, as in a full test run (the kernel may deliver the process signal
        # to it). SIGTERM during the cleanup: the cleanup finishes, then the run exits 128 + SIGTERM. The
        # handler in place before the run is not called.
        got, done = [], threading.Event()
        other = threading.Thread(target=done.wait, daemon=True)
        other.start()
        before = signal.signal(signal.SIGTERM, lambda sig, _frame: got.append(sig))
        try:
            with TemporaryDirectory() as xdg, mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": xdg}):
                real = vcc.release

                def release(d):
                    os.kill(os.getpid(), signal.SIGTERM)
                    time.sleep(0.05)                                # the handler has run by now
                    return real(d)
                with self.assertRaises(SystemExit) as stop:
                    with mock.patch.object(vcc, "release", release), vcc.staging() as (d, _):
                        pass
                self.assertEqual(stop.exception.code, 128 + signal.SIGTERM)
                self.assertFalse(d.exists())
                self.assertEqual(got, [])
                self.assertIs(signal.getsignal(signal.SIGTERM).__class__, type(lambda: 0))
        finally:
            signal.signal(signal.SIGTERM, before)
            done.set()
            other.join()

    def test_a_group_leaves_the_cancel_registry_before_its_leader_is_reaped(self):
        # C4. Once the leader is reaped its id can be reused; the handler must no longer signal it.
        seen = []

        class Leader:
            pid = 424242

            def wait(self, _timeout):
                seen.append(self.pid in vcc._cancel["groups"])
        saved = dict(vcc._cancel)
        try:
            vcc._cancel.update(signal=None, groups={Leader.pid})
            with mock.patch.object(vcc.os, "killpg") as killpg:
                vcc.stop_group(Leader())
            killpg.assert_called_once_with(Leader.pid, signal.SIGKILL)
            self.assertEqual(seen, [False])
        finally:
            vcc._cancel.clear()
            vcc._cancel.update(saved)

    def test_cancel_handlers_are_in_place_before_the_run_directory_is_made(self):
        # C4. A signal while the directory and its lock are made goes to the run's handler.
        seen = []
        real_reclaim, real_lock = vcc.reclaim_stale, vcc.lock_run

        def reclaim(root):
            seen.append(signal.getsignal(signal.SIGTERM) is vcc.on_cancel_signal)
            return real_reclaim(root)

        def lock(d):
            seen.append(signal.getsignal(signal.SIGHUP) is vcc.on_cancel_signal)
            return real_lock(d)
        before = signal.getsignal(signal.SIGTERM)
        with TemporaryDirectory() as xdg, mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": xdg}), \
                mock.patch.object(vcc, "reclaim_stale", reclaim), mock.patch.object(vcc, "lock_run", lock):
            with vcc.staging() as (d, _):
                pass
            self.assertFalse(d.exists())
        self.assertEqual(seen, [True, True])
        self.assertIs(signal.getsignal(signal.SIGTERM), before)

    def test_a_cancellation_wins_over_an_error_raised_after_it(self):
        # C4. SIGTERM, then the body fails (as a view write with ENOSPC would): exit 143, not the error.
        # Without a cancellation the error propagates unchanged.
        before = signal.getsignal(signal.SIGTERM)
        with TemporaryDirectory() as xdg, mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": xdg}):
            with self.assertRaises(SystemExit) as stop:
                with vcc.staging() as (d, _):
                    os.kill(os.getpid(), signal.SIGTERM)
                    time.sleep(0.05)
                    raise OSError(errno.ENOSPC, "No space left on device")
            self.assertEqual(stop.exception.code, 128 + signal.SIGTERM)
            self.assertFalse(d.exists())
            with self.assertRaises(OSError):
                with vcc.staging() as (d, _):
                    raise OSError(errno.ENOSPC, "No space left on device")
            self.assertFalse(d.exists())
        self.assertIs(signal.getsignal(signal.SIGTERM), before)

    def test_the_cancel_handler_never_raises(self):
        # C4. It only records the first signal and kills the live groups.
        saved = dict(vcc._cancel)
        try:
            vcc._cancel.update(signal=None, groups=set())
            self.assertIsNone(vcc.on_cancel_signal(signal.SIGTERM, None))
            self.assertIsNone(vcc.on_cancel_signal(signal.SIGHUP, None))
            self.assertEqual(vcc._cancel["signal"], signal.SIGTERM)
            with self.assertRaises(SystemExit) as stop:
                vcc.check_cancelled()
            self.assertEqual(stop.exception.code, 128 + signal.SIGTERM)
        finally:
            vcc._cancel.clear()
            vcc._cancel.update(saved)

    def test_reclaim_decides_by_lock_not_pid(self):
        with TemporaryDirectory() as xdg, mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": xdg}):
            root = vcc.staging_root()
            # (a) A live run whose pid this process cannot see (another PID namespace): the name has a
            # pid that is gone here, and a process holds the lock. Kept.
            live = stale_run(root, dead_pid(), "live")
            with spawned(sys.executable, "-c", HOLD, live / "lock", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True) as holder:
                self.assertEqual(holder.stdout.readline(), "locked\n")
                self.assertEqual(vcc.reclaim_stale(root), (0, []))
                self.assertTrue((live / "view").is_file())
            # (b) The same directory once no process holds the lock: removed.
            self.assertEqual(vcc.reclaim_stale(root), (1, []))
            self.assertFalse(live.exists())
            # (c) No lock file (unknown, e.g. an older version of the tool), or a lock that cannot be
            # tested: kept and named. A pid that is gone changes nothing.
            old = root / f"run-{dead_pid()}-old"
            old.mkdir()
            (old / "view").write_bytes(b"x")
            untestable = stale_run(root, dead_pid(), "nolocks")
            with mock.patch.object(vcc.fcntl, "flock", side_effect=OSError(errno.ENOLCK, "No locks available")):
                removed, kept = vcc.reclaim_stale(root)
            # the order of the names is not the order of the pids (run-1000-... sorts before run-999-...)
            self.assertEqual(removed, 0)
            self.assertCountEqual(kept, [(old.name, "no lock file"),
                                         (untestable.name, "lock not testable (No locks available)")])
            self.assertTrue((old / "view").is_file() and (untestable / "view").is_file())
            self.assertEqual(vcc.reclaim_stale(root), (1, [(old.name, "no lock file")]))
            self.assertTrue(old.is_dir())
            # A lock that is not a regular file, or a symbolic link: kept.
            os.mkfifo(old / "lock")
            self.assertEqual(vcc.reclaim_stale(root), (0, [(old.name, "lock is not a file of this user")]))
            os.unlink(old / "lock")
            os.symlink(old / "view", old / "lock")
            self.assertEqual(vcc.reclaim_stale(root)[0], 0)
            self.assertTrue(old.is_dir())

    def test_reclaim_tolerates_directories_removed_by_other_runs(self):
        with TemporaryDirectory() as xdg, mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": xdg}):
            root = vcc.staging_root()
            # (d) Another run removes the stale directory after enumeration: before the lstat, before the
            # lock file is opened, or after the lock is taken. Skipped, not an error, not reported.
            for name in ("lstat", "open", "flock"):
                stale = stale_run(root, dead_pid())
                real, done = getattr(vcc.os if name != "flock" else vcc.fcntl, name), []

                def removed_by_other_run(*a, real=real, done=done, stale=stale, **k):
                    if not done:
                        done.append(1)
                        shutil.rmtree(stale)
                    return real(*a, **k)
                with mock.patch.object(vcc.os if name != "flock" else vcc.fcntl, name, removed_by_other_run):
                    self.assertEqual(vcc.reclaim_stale(root), (0, []), name)
                self.assertFalse(stale.exists())
            stale = stale_run(root, dead_pid())
            with mock.patch.object(vcc.os, "lstat", side_effect=PermissionError), self.assertRaises(PermissionError):
                vcc.reclaim_stale(root)
            self.assertTrue(stale.is_dir())

    def test_concurrent_runs_reclaim(self):
        with TemporaryDirectory() as xdg, mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": xdg}):
            # A live run in another process keeps its directory while this run reclaims.
            code = ("import sys; sys.path.insert(0, sys.argv[1]); import vbios_corpus_check as v\n"
                    "with v.staging() as (d, _):\n    print(d, flush=True); sys.stdin.read()\n")
            with spawned(sys.executable, "-c", code, ROOT / "tools", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True) as live:
                theirs = Path(live.stdout.readline().strip())
                with vcc.staging():
                    self.assertTrue(theirs.is_dir())
                self.assertTrue(theirs.is_dir())
                live.stdin.close()
                self.assertEqual(exited(live).si_status, 0)
            self.assertFalse(theirs.exists())

    def test_lock_lives_as_long_as_the_processes_cargo_starts(self):
        # (e) The tool is killed (SIGKILL: no cleanup) while "cargo" and a process it started still run.
        # The lock passes to them, so the directory stays until the last of them exits.
        with TemporaryDirectory() as xdg, TemporaryDirectory() as bin_dir, \
                mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": xdg}):
            root = vcc.staging_root()
            mark = Path(bin_dir, "pids")
            fake_cargo(bin_dir, 'sleep 300 &\necho "$$ $!" > "$MARK.new" && mv "$MARK.new" "$MARK"\nwait\n')
            env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", MARK=str(mark))
            with spawned(sys.executable, "-c", TOOL, ROOT / "tools", 10, stdout=subprocess.PIPE, text=True,
                         env=env) as tool:
                d = Path(tool.stdout.readline().strip())
                child, grandchild = map(int, wait_file(mark, tool).split())
                os.kill(tool.pid, signal.SIGKILL)
                exited(tool)
                self.assertEqual(vcc.reclaim_stale(root), (0, []))      # cargo and its child hold the lock
                os.kill(child, signal.SIGKILL)
                wait_gone(child)
                self.assertEqual(vcc.reclaim_stale(root), (0, []))      # its child still holds it
                self.assertTrue(d.is_dir())
                os.kill(grandchild, signal.SIGKILL)
                wait_gone(grandchild)
                self.assertEqual(vcc.reclaim_stale(root), (1, []))
                self.assertFalse(d.exists())

    def harness_run(self, cargo, stop_timeout=10, sig=None, tool=TOOL, **spawn):
        """Runs TOOL on `cargo` (a sh body) in a session of its own; `sig` is sent to the tool alone once cargo
        has written $MARK. (run directory, marker text, wait status, stderr, pids left in the session)."""
        with TemporaryDirectory() as bin_dir:
            mark, err = Path(bin_dir, "mark"), Path(bin_dir, "err")
            fake_cargo(bin_dir, cargo)
            env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", MARK=str(mark), PY=sys.executable)
            with open(err, "w") as ef, spawned(sys.executable, "-c", tool, ROOT / "tools", stop_timeout,
                                              stdout=subprocess.PIPE, stderr=ef, text=True, env=env, **spawn) as tool:
                d = Path(tool.stdout.readline().strip())
                marker = wait_file(mark, tool)
                if sig:
                    os.kill(tool.pid, sig)
                status = exited(tool)
                left = session_alive(tool.pid)
            return d, marker, status, err.read_text(), left

    def test_harness_group_is_stopped_before_staging_is_deleted(self):
        # C1. SIGTERM to the tool alone while cargo and the test process it started run: the tool kills
        # cargo's process group, and removes the run directory only after that; nothing of it is left.
        with TemporaryDirectory() as xdg, mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": xdg}):
            d, _, status, err, left = self.harness_run(
                'sleep 300 &\necho "$$ $!" > "$MARK.new" && mv "$MARK.new" "$MARK"\nwait\n', sig=signal.SIGTERM)
            self.assertEqual((status.si_code, status.si_status), (os.CLD_EXITED, 128 + signal.SIGTERM))
            self.assertEqual((left, err), ([], ""))
            self.assertFalse(d.exists())
            # Normal completion: cargo exits 0 and leaves a process behind. It is killed, and the
            # directory is removed at once.
            d, _, status, err, left = self.harness_run('sleep 300 &\necho "$!" > "$MARK"\n')
            self.assertEqual((status.si_code, status.si_status), (os.CLD_EXITED, 0))
            self.assertEqual((left, err), ([], ""))
            self.assertFalse(d.exists())
            self.assertEqual(os.listdir(vcc.staging_root()), [])

    def test_later_signals_cannot_interrupt_the_shutdown_of_the_first(self):
        # C4. SIGTERM starts the shutdown; SIGHUP and SIGINT arrive while the group is being killed. The
        # group is still killed and reaped, staging is removed, and the run ends with the first signal.
        with TemporaryDirectory() as xdg, mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": xdg}):
            d, _, status, err, left = self.harness_run(
                'sleep 300 &\necho "$$ $!" > "$MARK.new" && mv "$MARK.new" "$MARK"\nwait\n',
                sig=signal.SIGTERM, tool=TOOL_SIGNALS_IN_SHUTDOWN)
            self.assertEqual((status.si_code, status.si_status), (os.CLD_EXITED, 128 + signal.SIGTERM))
            self.assertEqual((left, err), ([], ""))
            self.assertFalse(d.exists())
            self.assertEqual(os.listdir(vcc.staging_root()), [])

    def test_an_inherited_ignored_sigchld_does_not_reap_cargo_for_us(self):
        # C1. Started with SIGCHLD ignored: cargo exits 0 and leaves a process in its group. The tool still
        # waits on cargo, kills the group and removes staging, and exits 0.
        def ignore_sigchld():
            signal.signal(signal.SIGCHLD, signal.SIG_IGN)
        with TemporaryDirectory() as xdg, mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": xdg}):
            d, _, status, err, left = self.harness_run('sleep 300 &\necho "$!" > "$MARK"\n',
                                                       preexec_fn=ignore_sigchld)
            self.assertEqual((status.si_code, status.si_status), (os.CLD_EXITED, 0), err)
            self.assertEqual((left, err), ([], ""))
            self.assertFalse(d.exists())

    def test_a_cancellation_as_cargo_ends_still_kills_its_group(self):
        # C4. cargo exits 0 and leaves a process in its group; SIGTERM arrives right after the wait
        # returns, before the group kill. The group is still killed and staging removed; exit 143.
        with TemporaryDirectory() as xdg, mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": xdg}):
            d, _, status, err, left = self.harness_run('sleep 300 &\necho "$!" > "$MARK"\n',
                                                       tool=TOOL_CANCEL_AFTER_WAIT)
            self.assertEqual((status.si_code, status.si_status), (os.CLD_EXITED, 128 + signal.SIGTERM))
            self.assertEqual((left, err), ([], ""))
            self.assertFalse(d.exists())

    def test_a_staging_root_with_a_line_break_is_refused_before_staging(self):
        # C5. The harness reads "key path" lines; a line break in the path would split a record.
        with TemporaryDirectory() as tmp:
            for bad in ("a\nb", "a\rb"):
                with self.subTest(repr(bad)):
                    xdg = Path(tmp, bad)
                    xdg.mkdir()
                    with mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": str(xdg)}):
                        with self.assertRaises(OSError):
                            vcc.staging_root()
                        corpus_dir = Path(tmp, f"corpus-{ord(bad[1])}")
                        corpus_dir.mkdir()
                        roms, _ = self.corpus(corpus_dir, {"a.rom": image()})
                        with mock.patch.object(vcc, "run_harness") as harness, \
                                contextlib.redirect_stderr(io.StringIO()) as err:
                            rc, _ = self.run_tool(roms)
                        self.assertEqual(rc, 2)
                        self.assertIn("line break", err.getvalue())
                        harness.assert_not_called()
                    self.assertEqual(os.listdir(xdg), [])               # nothing created or staged

    def test_staging_is_left_while_a_process_outside_the_group_holds_the_lock(self):
        # C1. A process that left cargo's group keeps the lock: the tool cannot confirm it is gone, so the
        # directory is left for lock-based reclamation and named on stderr; a later run removes it.
        escape = ('"$PY" -c \'import os, time; os.setpgid(0, 0); m = os.environ["MARK"]\n'
                  'open(m + ".new", "w").write(str(os.getpid())); os.rename(m + ".new", m); time.sleep(300)\' &\n'
                  'while [ ! -e "$MARK" ]; do sleep 0.05; done\n')
        with TemporaryDirectory() as xdg, mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": xdg}):
            d, marker, status, err, left = self.harness_run(escape, stop_timeout=0.5)
            self.assertEqual((status.si_code, status.si_status), (os.CLD_EXITED, 0))
            self.assertEqual(left, [int(marker)])                       # alive when the tool had exited
            self.assertEqual(err, f"left staging directory {d}: a process still holds its lock; "
                                  "a later run removes it after that\n")
            self.assertTrue((d / "lock").is_file())
            self.assertEqual(vcc.reclaim_stale(vcc.staging_root()), (1, []))   # harness_run killed it
            self.assertFalse(d.exists())

    @unittest.skipIf(os.geteuid() == 0, "root removes a directory of mode 0500")
    def test_removed_only_when_gone(self):
        # C2. A run directory that cannot be removed (mode 0500) is not counted as removed; it is kept and
        # named with the reason, by the reclaim of a later run and by the run that owns it.
        with TemporaryDirectory() as xdg, mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": xdg}):
            root = vcc.staging_root()
            stale = stale_run(root, dead_pid())
            stale.chmod(0o500)
            try:
                removed, kept = vcc.reclaim_stale(root)
                self.assertEqual((removed, [n for n, _ in kept]), (0, [stale.name]))
                self.assertRegex(kept[0][1], r"^not removed \(\[Errno 13\] Permission denied: ")
                self.assertTrue((stale / "view").is_file())
                err = io.StringIO()
                with contextlib.redirect_stderr(err), vcc.staging() as (d, _):
                    (d / "sub").mkdir()
                    (d / "sub" / "view").write_bytes(b"x")
                    (d / "sub").chmod(0o500)
                lines = err.getvalue().splitlines()
                self.assertEqual(len(lines), 2, lines)
                self.assertTrue(lines[0].startswith(f"kept staging directory {stale}: not removed ("), lines)
                self.assertTrue(lines[0].endswith("; remove it when no run uses it"), lines)
                self.assertTrue(lines[1].startswith(f"kept staging directory {d}: "), lines)
                self.assertTrue((d / "lock").is_file())                 # removed last: still reclaimable
                (d / "sub").chmod(0o700)
            finally:
                stale.chmod(0o700)
            self.assertEqual(vcc.reclaim_stale(root), (2, []))
            self.assertEqual(os.listdir(root), [])

if __name__ == "__main__":
    unittest.main()
