#!/usr/bin/env python3
"""Check the VBIOS parsers of nv-rs-core on a corpus of VBIOS images that you supply.

    python3 tools/vbios_corpus_check.py DIR_OR_FILE... --envytools-dir DIR --json report.json
    python3 tools/vbios_corpus_check.py DIR... --checks isbn --no-parser        # bytes only, no cargo

The repository contains no VBIOS image, and this tool writes none to the report: the report
holds hashes, offsets, counts and decoded fields, never image bytes. Do not commit images or
views. Views are staged on disk only while cargo runs (see "Staging" below).

Steps:
1. Inventory. Every regular file up to 64 MiB under the arguments is read once. A file named
   as an argument is read through a symbolic link; a symbolic link found while searching a
   directory is not followed (it is counted as skipped), so a directory argument reads only
   files inside that directory. A file is a
   VBIOS image when it holds a complete PCI expansion ROM header (55 AA, PCIR, vendor and
   device words) with vendor 10de. Identity is the SHA-256 of the bytes read; the views and
   the byte-derived references (CCB, ISBN) are made from those same bytes, never from a second
   read of the path. The manifest hash is the SHA-256 of the sorted "sha256 size" lines, so it
   does not depend on paths or on the order of the arguments. Copies of one file count once
   (all paths are kept).
2. Representations. A file is "image-at-0" (e.g. a ROM shadow read through BAR0) or has a
   prefix before the PCI image: "raw-ifr" for an nvflash dump with an IFR ("NVGI") at 0, else
   "other-prefix". The parsers read a PROM window from offset 0. Views given to them:
   - "image": the PCI image at 0 (the file itself, or the file with the prefix removed; the
     latter is synthetic: no board is known to show exactly that).
   - "raw-file": a prefixed file as stored, IFR first (seen in PROM 0 by nouveau on some later
     boards, not on GM107).
   - "prom-rotated": SYNTHETIC, for files up to 256 KiB. A 512 KiB window modelled on the
     reads of one GM107 board (EVGA GTX 750 Ti, 3842:3751, mmiotrace, #1426): PROM 0 = 55 AA,
     NVGI at 0x3fa00, 55 AA again at 0x40000, 0xffffffff at 0x7fa00. This is not a 256 KiB
     wrap or mirror; it fits a flash of at least 512 KiB that holds the IFR + image twice,
     read from flash offset `prefix`. The view is built that way: the file, FF-padded to
     256 KiB, twice, read from `prefix`, FF-padded to 512 KiB. The FF padding, the second
     copy and the flash size are assumptions; no other board has been checked. One GP102
     (Tesla P40, #1468) shows 55 AA at 0 and NVGI at 0x7f600 in a 512 KiB window: one board's
     observation of a different layout, which this view does not model.
3. Parsers. src/nvidia/tests/vbios_corpus.rs runs, on each view at offset 0: the PROM DCB
   reader (display_outputs::read_prom_dcb_board_info_checked_into), BoardOutputs::enumerate,
   rom_bit::locate_validated and the BIT token directory, and parse_bit_perf_ptrs.
   --tree selects the source tree (default: this repository).
4. References, which do not use nv-rs-core:
   - dcb:  envytools nvbios text (DCB entries and connector table), DIR/<sha256>.txt, named by
           the full SHA-256 of the file so that a reference can belong to one image only.
           Make it from the PCI image, not from a prefixed file: `nvbios IMAGE > DIR/<sha256
           of the FILE>.txt`, where IMAGE is the file without its first `prefix` bytes
           (`tail -c +$((prefix + 1)) FILE`). SOR links are not compared on CRT and WFD
           entries (envytools prints none there).
   - ccb:  this file's decode of the CCB per the public DCB 4.x specification, primary port
           field only (CCB 4.0 access 5: I2C port 3:0; access 6: AUX port 3:0; CCB 4.1: I2C 4:0,
           AUX 9:5, 0x1f = none). The hybrid partner port (4.0 bits 12:9) is not compared.
   - bit:  envytools "BIT table" lines (offset, token id, version, pointer, length).
   - perf: envytools BIT 'P' pointer lines, at the offsets that parse_bit_perf_ptrs reads.
   - isbn: observation only, no nv-rs-core parser: the 0x70 PCI image and its ISBN record
           type, found by walking the image chain of the image bytes (PCIR/NPDS, NPDE length
           override). A header that ends inside the file is reported as malformed.
5. Coordinate frames. "image": offset from the 55 AA of the PCI image. "file": offset in the
   file as stored (= image + prefix). "view": offset in one view; a view holds its image at
   the "image_bases" listed in the report (image: 0; raw-file: prefix; prom-rotated: 0 and
   0x40000). Rules:
   - Pointer values stored in the ROM (DCB pointer at 0x36, DCB -> CCB, BIT token pointers,
     BIT 'P' pointers) are image-frame in every view and are compared as stored.
   - The CCB and ISBN references are read from the image bytes (image frame); the DCB, CCB,
     'P' and ISBN comparisons compare decoded values, not offsets.
   - The BIT offset is the only located offset compared. The parser's offset (view frame) and
     the envytools offset are both converted to the image frame first.
   - The frame of an envytools text comes from its "BIOS size ... [orig: N]" line: N = image
     length -> image frame; N = length of a prefixed file -> file frame. In the file frame
     nvbios finds no PCI image at 0: its BIT offset is converted (minus prefix), but it reads
     the DCB pointer at file 0x36 and the 'P' pointers at image-frame token pointers taken as
     file offsets, so dcb and perf are no-reference for that text. Any other N: no-reference.
6. Each (check, image, view) gets one category: agree, semantic-discrepancy, parse-failure,
   unsupported-format (no such structure, or a version the check does not compare), or
   no-reference. Different views of one image are reported separately.
7. Malformed inputs (--fuzz N, default 3000 attempts per image and region, --seed, default
   0x1426, non-zero): the harness changes 1-4 bytes or truncates after the DCB pointer and after
   the BIT header of each "image" view, calls every parser and accessor, and counts panics.
   The report gives attempts and distinct mutated inputs (attempts that left the input
   unchanged or repeated an earlier mutant of the same image and region are not counted).
   No panic is not semantic correctness: mutated inputs have no reference. A run repeats
   exactly for the same corpus, seed and count.

Staging: the views are written to a new run-<pid>-* directory under a private per-user directory
($XDG_RUNTIME_DIR/vbios-corpus-check, else <tmp>/vbios-corpus-check-<uid>; mode 0700, owned by the
user, or the tool stops). The run holds an exclusive flock on the file "lock" in its directory, and
cargo and every process it starts inherit that lock, so the directory is locked while the tool or
any of them runs. The lists given to the harness hold one path per line, so a staging root with a
line break in its path is refused before anything is staged. cargo runs in a process group of its
own. When cargo exits, and on an exception, SIGINT, SIGTERM or SIGHUP, the tool kills that group and
removes the directory once no process holds the lock (it waits up to 10 s). A directory that is
still locked then is left for a later run and named on stderr; so is a directory that cannot be
removed, with the reason. Those signals never interrupt the tool: the first one is recorded and
kills cargo's group, the run then shuts down in order and exits with 128 + the signal number.
SIGKILL, a crash of the interpreter or a power loss leaves the copies on disk. Each run that stages
views for cargo first removes the run directories whose lock it can take without waiting: no process
holds them. A run with --no-parser or --parser-jsonl does not touch the staging directory, so it
neither removes nor reports copies left by an interrupted run; the next run that starts cargo does,
or remove them by hand. It does not use the pid in the name: a run in another PID namespace (a
container) that shares the directory is invisible to kill(), but its lock is not. A run directory
without a lock file (an older version of this tool), whose lock cannot be tested (a filesystem
without flock), or that cannot be removed is kept and named on stderr; remove it by hand. A process
that inherited the lock, left cargo's process group and never exits keeps a left-over directory
until it exits. $XDG_RUNTIME_DIR is also emptied at logout.

Exit status: 0 done (whatever the findings), 2 bad arguments or the harness failed.
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE = 64 << 20
FLASH = 0x40000          # one copy of the flash content in the synthetic PROM view
WINDOW = 0x80000         # GM107 PROM window size
CATEGORIES = ("agree", "semantic-discrepancy", "parse-failure", "unsupported-format", "no-reference")
CHECKS = ("dcb", "ccb", "bit", "perf", "isbn")
PARSER_CHECKS = ("dcb", "ccb", "bit", "perf")
# envytools prints no SOR links for CRT (0) and WFD (8) entries; the parser decodes the
# reserved bits there, and no consumer reads links for these types. Not compared.
NO_LINKS = (0, 8)
CCB_SLOTS = 16           # BoardDisplayInfo::i2c_ports
PROM_PROV = {True: "synthetic (one GM107 board's layout)", False: "synthetic (GM107 layout, other family)"}
# PCI device id ranges by public id lists; an inference, reported as such.
FAMILIES = ((0x0090, 0x009f, "G70"), (0x0290, 0x029f, "G71"), (0x0400, 0x042f, "G84/G86"),
            (0x0600, 0x062f, "G92"), (0x0640, 0x065f, "G96"), (0x05e0, 0x05ff, "GT200"),
            (0x06c0, 0x06df, "GF100"), (0x0dc0, 0x0dff, "GF106/GF108"), (0x0e20, 0x0e3f, "GF104"),
            (0x1080, 0x109f, "GF110"), (0x1200, 0x121f, "GF114"), (0x1240, 0x125f, "GF116"),
            (0x0fc0, 0x0fff, "GK107"), (0x11c0, 0x11ff, "GK106"), (0x1180, 0x11bf, "GK104"),
            (0x1000, 0x103f, "GK110"), (0x1280, 0x12bf, "GK208"), (0x1340, 0x134f, "GM108"),
            (0x1380, 0x13bf, "GM107"), (0x13c0, 0x13ff, "GM204"), (0x1400, 0x143f, "GM206"),
            (0x17c0, 0x17ff, "GM200"), (0x1b00, 0x1bff, "GP102/GP104"), (0x1c00, 0x1cff, "GP106/GP107"),
            (0x1d00, 0x1d7f, "GP108"), (0x15f0, 0x15ff, "GP100"), (0x1db0, 0x1dbf, "GV100"))
# parse_bit_perf_ptrs field -> BIT 'P' dword offset, per data version (rom_bit.rs)
PERF_FIELDS = {2: {"perf": 0x00, "memory_clock": 0x04, "voltage": 0x0c, "thermal": 0x10,
                   "power_sensors": 0x24, "power_capping": 0x28},
               1: {"perf": 0x00, "memory_clock": 0x04, "voltage": 0x10, "thermal": 0x0c}}


# Every read of a field from untrusted bytes goes through these: None when the field does not fit.
def u8(b, o):
    return b[o] if 0 <= o < len(b) else None


def u16(b, o):
    return struct.unpack_from("<H", b, o)[0] if 0 <= o and o + 2 <= len(b) else None


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0] if 0 <= o and o + 4 <= len(b) else None


# ---------------------------------------------------------------- inventory

def nvidia_image(b):
    """(offset, device id) of the first complete PCI ROM header with vendor 10de, or None."""
    o = b.find(b"\x55\xaa")
    while o >= 0:
        p = u16(b, o + 0x18)
        if p is not None and b[o + p:o + p + 4] == b"PCIR" and u16(b, o + p + 4) == 0x10de:
            device = u16(b, o + p + 6)
            if device is not None:
                return o, device
        o = b.find(b"\x55\xaa", o + 1)
    return None


def family(device):
    return next((f for lo, hi, f in FAMILIES if lo <= device <= hi), "unknown")


def read_regular(p, follow=True):
    """The bytes of regular file `p` from one read, or None (not regular, unreadable, over 64 MiB, or a
    symbolic link when `follow` is false)."""
    try:
        with open(os.open(p, os.O_RDONLY | os.O_NONBLOCK | (0 if follow else os.O_NOFOLLOW)), "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                return None
            b = f.read(MAX_FILE + 1)
    except OSError:
        return None
    return b if len(b) <= MAX_FILE else None


def inventory(args):
    """{sha256: record} for the VBIOS images found under `args`; and the skipped files.

    Each record keeps the bytes that were hashed under "_bytes"; everything later uses them."""
    paths = []                                  # (path, named): named files may be links, found ones not
    for a in args:
        if os.path.isdir(a):
            for top, dirs, files in os.walk(a):
                dirs.sort()
                paths += [(os.path.join(top, f), False) for f in sorted(files)]
        else:
            paths.append((a, True))
    images, skipped = {}, Counter()
    for p, named in paths:
        if not named and os.path.islink(p):
            skipped["symbolic link in a directory (not followed)"] += 1
            continue
        b = read_regular(p, follow=named)
        if b is None:
            skipped["not a regular file, unreadable or over 64 MiB"] += 1
            continue
        found = nvidia_image(b)
        if found is None:
            skipped["no PCI ROM image with vendor 10de"] += 1
            continue
        sha = hashlib.sha256(b).hexdigest()
        if sha in images:
            images[sha]["paths"].append(p)
            continue
        base, device = found
        kind = "image-at-0" if base == 0 else ("raw-ifr" if b[:4] == b"NVGI" else "other-prefix")
        images[sha] = {"sha256": sha, "size": len(b), "paths": [p], "prefix": base, "file_kind": kind,
                       "device": f"10de:{device:04x}", "family_inferred": family(device), "_bytes": b}
    return images, skipped


def manifest_hash(images):
    lines = "".join(f"{s} {images[s]['size']}\n" for s in sorted(images))
    return hashlib.sha256(lines.encode()).hexdigest()


# ---------------------------------------------------------------- representations

def views(rec, b):
    """[(name, image_bases_in_view, provenance, bytes)] for one file."""
    pre = rec["prefix"]
    if not pre:
        return [("image", (0,), "as stored", b)]
    out = [("image", (0,), "synthetic (prefix removed)", b[pre:]),
           ("raw-file", (pre,), f"as stored ({rec['file_kind']})", b)]
    if len(b) <= FLASH:
        flash = (b + b"\xff" * (FLASH - len(b))) * (WINDOW // FLASH)
        out.append(("prom-rotated", (0, FLASH), PROM_PROV[rec["family_inferred"] == "GM107"],
                    flash[pre:] + b"\xff" * pre))
    return out


def to_image(view, off):
    """Image-frame offset of view-frame offset `off`, or None outside every image copy of the view."""
    for base in view["image_bases"]:
        if base <= off < base + view["image_bytes"]:
            return off - base
    return None


def envy_frame(t, rec):
    """Frame of the offsets in envytools text `t`: "image", "file" (prefixed file as stored) or None."""
    m = re.search(r"^BIOS size 0x[0-9a-f]+ \[orig: 0x([0-9a-f]+)\]", t, re.MULTILINE)
    n = int(m.group(1), 16) if m else None
    if n == rec["size"] - rec["prefix"]:
        return "image"
    if n == rec["size"]:
        return "file"
    return None


# ---------------------------------------------------------------- references

def spec_ccb(img):
    """(dcb_version, ccb_version, {index: (i2c, aux, raw)}) from the image bytes, or a reason string."""
    dcb = u16(img, 0x36)
    if not dcb or u32(img, dcb + 6) != 0x4edcbdcb:
        return "no DCB 4.x header"
    dver, ccb = u8(img, dcb), u16(img, dcb + 4)
    if not ccb or u32(img, ccb) is None:
        return "no CCB"
    ver, hl, cnt, sz = img[ccb:ccb + 4]
    if ver not in (0x40, 0x41):
        return f"CCB version 0x{ver:02x}"
    out = {}
    for i in range(cnt):
        raw = u32(img, ccb + hl + i * sz)
        if raw is None:
            return "CCB beyond the image"
        if ver == 0x41:
            i2c, aux = raw & 0x1f, (raw >> 5) & 0x1f
            out[i] = (None if i2c == 0x1f else i2c, None if aux == 0x1f else aux, raw)
        else:
            acc = raw >> 24
            out[i] = (raw & 0xf if acc == 5 else None, raw & 0xf if acc == 6 else None, raw)
    return dver, ver, out


def envy_dcb(t):
    """envytools DCB entries (up to the end-of-list type 14) and connector hotplug masks."""
    m = re.search(r"DCB table at 0x[0-9a-f]+ version ([\d.]+)", t)
    if not m:
        return None
    ev = []
    for idx, ty, rest in re.findall(r"^DCB (\d+): type (\d+)(.*)$", t, re.MULTILINE):
        ty = int(ty)
        if ty == 14:
            break
        e = {"type": ty}
        mm = re.search(r"I2C (\d+)", rest)
        e["i2c"] = int(mm.group(1)) if mm else 15
        mm = re.search(r"heads ((?:\d )+)", rest)
        e["heads"] = sum(1 << int(x) for x in mm.group(1).split()) if mm else 0
        mm = re.search(r"CONN (\d+) \[0x([0-9a-f]+)\] conntag (\d+)", rest)
        e["conn"], e["ctype"], e["bus"] = (int(mm.group(1)), int(mm.group(2), 16), int(mm.group(3))) if mm else (None,) * 3
        e["loc"] = 0 if " LOCAL" in rest else 1
        mm = re.search(r" OR (\d+)", rest)
        e["or"] = 1 << int(mm.group(1)) if mm else 0
        mm = re.search(r"links ((?:\d ?)+)", rest)
        e["links"] = sum(1 << int(x) for x in mm.group(1).split()) if mm else 0
        ev.append(e)
    hpd = {int(a): sum(1 << int(x) for x in re.findall(r"HPD_(\d)", c))
           for a, c in re.findall(r"^CONN (\d+): type 0x[0-9a-f]+ \[[^\]]*\] tag \d+((?: HPD_\d)*)", t, re.MULTILINE)}
    return {"version": m.group(1), "entries": ev, "hpd": hpd}


def envy_bit(t):
    m = re.search(r"^BIT table at 0x([0-9a-f]+) version", t, re.MULTILINE)
    if not m:
        return None
    toks = [(ord(i), int(v), int(p, 16), int(n, 16))
            for i, v, p, n in re.findall(r"^BIT table '(.)' version (\d+) at 0x([0-9a-f]+) length 0x([0-9a-f]+)$", t, re.MULTILINE)]
    perf = None
    mp = re.search(r"^BIT table 'P' at 0x[0-9a-f]+, version (\d+)\n((?:0x[0-9a-f]+: 0x[0-9a-f]+ => .*\n?)*)", t, re.MULTILINE)
    if mp:
        perf = {"version": int(mp.group(1)),
                "ptrs": {int(o, 16): int(p, 16) for o, p in re.findall(r"^0x([0-9a-f]+): 0x([0-9a-f]+) =>", mp.group(2), re.MULTILINE)}}
    return {"offset": int(m.group(1), 16), "tokens": toks, "perf": perf}


def isbn(img):
    """The stock InfoROM locate result (`_nv037083rm`, see #1454): "ISBN RI" when some code-type 0x70
    image has an ISBN record of type RI. Stock skips a 0x70 image whose record is not RI and goes on
    to the next image, so a first BV record does not end the walk. Otherwise the first non-RI record
    type found, or why there is none."""
    first = None
    off = 0
    for _ in range(16):
        if u16(img, off) not in (0xaa55, 0x4e56, 0xbb77):
            return first or "no 0x70 image"
        hr = u16(img, off + 0x18)
        h = off + (hr or 0)
        if hr is None or img[h:h + 4] not in (b"PCIR", b"NPDS", b"RGIS"):
            return first or "no 0x70 image"
        if u16(img, h + 0x16) is None:              # the 0x18-byte data structure
            return "malformed (data structure ends in the file)"
        pl, blocks, code, last = u16(img, h + 0xa), u16(img, h + 0x10), img[h + 0x14], img[h + 0x15] >> 7
        npde = (h + pl + 0xf) & ~0xf                 # 16-byte aligned absolute position (as nouveau)
        if img[npde:npde + 4] == b"NPDE" and u16(img, npde + 4) in (0x100, 0x101):
            hlen, nblocks = u16(img, npde + 6), u16(img, npde + 8)     # 16-bit, as rom_validate/rom_prom
            if hlen is None or nblocks is None:
                return "malformed (NPDE ends in the file)"
            if hlen < 0x0b:
                # A short NPDE has no indicator: fewer blocks than the PCIR header means the PCIR
                # "last" bit marks only the end of the PCI ROM, and NVIDIA's image chain continues.
                if nblocks < blocks:
                    last = 0
            else:
                ind = u8(img, npde + 0xa)
                if ind is None:
                    return "malformed (NPDE ends in the file)"
                last = ind >> 7
            blocks = nblocks
        if code == 0x70:
            found = None
            for r in (h + pl, off + (u16(img, off + 0x16) or 0)):
                if img[r:r + 4] == b"ISBN":
                    kind = img[r + 10:r + 12]
                    found = "ISBN " + kind.decode("latin-1") if len(kind) == 2 else "malformed (ISBN record ends in the file)"
                    break
            if found == "ISBN RI":
                return found
            first = first or found or "0x70 image without ISBN"
        if last or not blocks:
            return first or "no 0x70 image"
        off += blocks * 512
    return first or "no 0x70 image"


# ---------------------------------------------------------------- comparison

def cmp_dcb(p, envy):
    if envy is None:
        return "unsupported-format", ["envytools found no DCB table"]
    if not envy["version"].startswith("4."):
        return "unsupported-format", ["DCB version " + envy["version"]]
    d = p["dcb"]
    if d.get("ok") is not True:
        return "parse-failure", [f"PROM DCB reader returned {d.get('ok')}"]
    iss = []
    if p["enum"] in ("PANIC", None) or not p["enum"].get("same", False):
        iss.append(f"enumerate() differs from the PROM reader: {p['enum']}")
    ev, outs = envy["entries"], d["outputs"]
    if len(ev) != d["count"]:
        iss.append(f"entry count envytools {len(ev)}, parser {d['count']}")
    for i, (e, o) in enumerate(zip(ev, outs)):
        for k in ("type", "i2c", "heads", "conn", "ctype", "bus", "loc", "links"):
            if e[k] != o[k] and not (k == "links" and e["type"] in NO_LINKS):
                iss.append(f"out{i} {k}: envytools {e[k]}, parser {o[k]}")
        if e["type"] != 8 and e["or"] != o["or"]:      # envytools prints OR 0 for WFD
            iss.append(f"out{i} or: envytools {e['or']}, parser {o['or']}")
        h = envy["hpd"].get(e["conn"])
        if h is not None and h != o["chp"]:
            iss.append(f"out{i} hotplug: envytools {h:#x}, parser {o['chp']:#x}")
    return ("semantic-discrepancy" if iss else "agree"), iss


def cmp_ccb(p, spec):
    if isinstance(spec, str):
        return "unsupported-format", [spec]
    d = p["dcb"]
    if d.get("ok") is not True:
        return "parse-failure", [f"PROM DCB reader returned {d.get('ok')}"]
    got = {c["idx"]: c for c in d["ccb"]}
    iss = []
    for i, (i2c, aux, raw) in sorted(spec[2].items()):
        if i >= CCB_SLOTS:
            if i2c is not None or aux is not None:
                iss.append(f"ccb{i}: ports beyond the parser's {CCB_SLOTS} slots")
            continue
        c = got.get(i)
        pi = None if c is None or c["pmgr"] < 0 else c["pmgr"]
        pa = None if c is None or c["aux"] < 0 else c["aux"]
        if (pi, pa) != (i2c, aux):
            iss.append(f"ccb{i} raw {raw:#010x}: spec i2c={i2c} aux={aux}, parser i2c={pi} aux={pa}")
    return ("semantic-discrepancy" if iss else "agree"), iss


def cmp_bit(p, envy, view, ref_shift=0):
    """BIT offsets compared in the image frame; `ref_shift` = image start in the envytools text's frame."""
    if envy is None:
        return "unsupported-format", ["envytools found no BIT"]
    b = p["bit"]
    if b.get("offset") in (None, "PANIC"):
        return "parse-failure", [f"locate_validated returned {b.get('offset')}"]
    iss = []
    want, got = envy["offset"] - ref_shift, to_image(view, b["offset"])
    if got != want:
        iss.append(f"BIT image offset: envytools {want:#x} (text {envy['offset']:#x}), "
                   f"parser {'outside the image' if got is None else hex(got)} (view {b['offset']:#x})")
    got = [tuple(t) for t in b["tokens"]]
    want = [(i, v, sz, ptr) for i, v, ptr, sz in envy["tokens"]]
    if got != want:
        first = next((k for k, (x, y) in enumerate(zip(want, got)) if x != y), min(len(want), len(got)))
        iss.append(f"tokens differ: {len(want)} from envytools, {len(got)} from parser, first difference at {first}")
    return ("semantic-discrepancy" if iss else "agree"), iss


def cmp_perf(p, envy):
    if envy is None or envy["perf"] is None:
        return "unsupported-format", ["envytools printed no BIT 'P' pointers"]
    fields = PERF_FIELDS.get(envy["perf"]["version"])
    if fields is None:
        return "unsupported-format", [f"BIT 'P' version {envy['perf']['version']}"]
    got = p["bit"].get("perf")
    if not got or "err" in got:
        return "parse-failure", [f"parse_bit_perf_ptrs: {got}"]
    want = envy["perf"]["ptrs"]
    iss = [f"{k} (P+{o:#04x}): envytools {want.get(o, 0):#x}, parser {got[k]:#x}"
           for k, o in fields.items() if want.get(o, 0) != got[k]]
    return ("semantic-discrepancy" if iss else "agree"), iss


def compare(c, p, v, rec, t, frame, ed, eb, spec):
    """(category, issues) of check `c` on parser output `p` for view `v`."""
    if p is None:
        return "no-reference", ["no parser output for this view"]
    if c == "ccb":
        return cmp_ccb(p, spec)
    if t is None:
        return "no-reference", ["no envytools text"]
    if frame is None:
        return "no-reference", [(f"envytools text is of another length than the image "
                                 f"({rec['size'] - rec['prefix']:#x}) and the file ({rec['size']:#x})")]
    shift = rec["prefix"] if frame == "file" else 0
    if c == "bit":
        return cmp_bit(p, eb, v, shift)
    if shift:
        return "no-reference", [("envytools text made on the prefixed file: it reads the DCB pointer and "
                                 "the 'P' pointers in file coordinates; make it from the image")]
    return cmp_dcb(p, ed) if c == "dcb" else cmp_perf(p, eb)


# ---------------------------------------------------------------- staging

# Contracts of the staging and harness code (tests/offline/test_vbios_corpus_check.py checks each):
# C1 ownership. cargo runs in a process group of its own that this tool starts and owns. Whenever
#    run_harness returns or raises (cargo done or failed, or SIGINT, SIGTERM or SIGHUP as
#    SystemExit), it kills that group while the group leader is not yet reaped (so the group id
#    cannot belong to another group), then reaps the leader, waiting at most STOP_TIMEOUT. Every
#    process of the group inherits the run's lock, so the run directory is deleted only after no
#    process holds that lock; if that is not so within STOP_TIMEOUT, the directory is left for
#    lock-based reclamation by a later run and stderr says so.
# C2 deletion. A run directory counts as removed only if it no longer exists after the attempt
#    (remove_run). Each one that is still there is named on stderr with the reason; nothing is
#    reported as removed that was not.
# C4 cancellation. The handler for SIGINT, SIGTERM and SIGHUP never raises, so no signal can cut
#    the group kill (C1) or the directory removal (C2) short at any point. It records the first
#    signal and kills every live cargo group. The run leaves at fixed points (check_cancelled):
#    before it starts cargo, after it has reaped cargo, and after the staging cleanup, with
#    SystemExit(128 + signal); after the cleanup this also replaces an exception the run raised.
# C5 manifest. The harness reads its lists one view per line ("key path"), so a staging root that
#    contains a line break is refused before anything is staged.
# The pid in a run directory's name is a label for a person; no decision uses it.
RUN_DIR = re.compile(r"run-\d+-[A-Za-z0-9_]+")
LOCK = "lock"
STOP_TIMEOUT = 10.0      # seconds: for a killed group's leader to exit, and for the run's lock to be free
CANCEL_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
_cancel = {"signal": None, "groups": set()}   # C4: the first cancelling signal, and live cargo groups


def on_cancel_signal(sig, _frame):
    """C4: records the first cancelling signal and kills the live cargo groups. Never raises."""
    if _cancel["signal"] is None:
        _cancel["signal"] = sig
    for group in tuple(_cancel["groups"]):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(group, signal.SIGKILL)


def check_cancelled():
    """C4: leaves the run here with SystemExit(128 + signal) when a cancelling signal was recorded."""
    if _cancel["signal"] is not None:
        raise SystemExit(128 + _cancel["signal"])


def staging_root():
    """The private per-user directory under which views are staged (created 0700 if missing)."""
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    root = Path(xdg, "vbios-corpus-check") if xdg else Path(tempfile.gettempdir(), f"vbios-corpus-check-{os.getuid()}")
    if "\n" in str(root) or "\r" in str(root):               # C5: the lists hold one path per line
        raise OSError(f"staging root {str(root)!r} contains a line break; the harness lists one path per line")
    with contextlib.suppress(FileExistsError):
        os.mkdir(root, 0o700)
    st = os.lstat(root)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise OSError(f"{root} is not a directory of this user with mode 0700")
    return root


def remove_run(d):
    """Removes run directory `d` (C2). None if `d` no longer exists afterwards, else why it is still there.

    The lock file goes last, so a directory that cannot be removed keeps it and stays reclaimable by lock."""
    why = "still present"
    try:
        fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)   # as rmtree: not a link
        try:
            with os.scandir(fd) as it:
                entries = sorted(it, key=lambda e: e.name == LOCK)
            for e in entries:
                if e.is_dir(follow_symlinks=False):
                    shutil.rmtree(e.name, dir_fd=fd)
                else:
                    os.unlink(e.name, dir_fd=fd)
        finally:
            os.close(fd)
        os.rmdir(d)
    except OSError as x:
        why = str(x)
    return None if not os.path.lexists(d) else f"not removed ({why})"


def reclaim_one(e):
    """Removes run directory `e` if no process holds its lock. "removed" (it is gone now), "held", "gone"
    (it was gone before), or why it is kept."""
    try:
        st = os.lstat(e)
    except FileNotFoundError:          # a concurrent run removed it first
        return "gone"
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        return "not a directory of this user"
    try:
        fd = os.open(e / LOCK, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError:
        return "no lock file" if os.path.lexists(e) else "gone"
    except OSError as x:
        return f"lock file not opened ({x.strerror})"
    try:
        ls = os.fstat(fd)
        if not stat.S_ISREG(ls.st_mode) or ls.st_uid != os.getuid():
            return "lock is not a file of this user"
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "held"
        except OSError as x:
            return f"lock not testable ({x.strerror})"
        # No process holds this lock. It must still be the lock of `e`, not of a removed directory.
        try:
            now = os.lstat(e / LOCK)
        except FileNotFoundError:
            return "gone"
        if (now.st_dev, now.st_ino) != (ls.st_dev, ls.st_ino):
            return "held"
        return remove_run(e) or "removed"          # while the lock is held
    finally:
        os.close(fd)


def reclaim_stale(root):
    """Removes the run directories of `root` whose lock no process holds.

    Returns the number removed and [(name, reason)] of those kept: state unknown, or removal failed."""
    removed, kept = 0, []
    for e in sorted(root.iterdir()):
        if RUN_DIR.fullmatch(e.name):
            r = reclaim_one(e)
            if r == "removed":
                removed += 1
            elif r not in ("held", "gone"):
                kept.append((e.name, r))
    return removed, kept


def kept_notice(d, why):
    return f"kept staging directory {d}: {why}; remove it when no run uses it"


def release(d):
    """Removes this run's directory `d` after the run closed its lock fd, once no process holds the lock
    (C1), waiting at most STOP_TIMEOUT. None when it is gone, else the line for stderr."""
    deadline = time.monotonic() + STOP_TIMEOUT
    while (r := reclaim_one(d)) == "held" and time.monotonic() < deadline:
        time.sleep(0.05)
    if r in ("removed", "gone"):
        return None
    if r == "held":
        return f"left staging directory {d}: a process still holds its lock; a later run removes it after that"
    return kept_notice(d, r)


def lock_run(d):
    """An fd holding an exclusive flock on d/lock. The file is locked before it gets its name, so a lock
    file that another run can open is always locked already."""
    new = d / (LOCK + ".new")
    fd = os.open(new, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.rename(new, d / LOCK)
    except BaseException:
        os.close(fd)
        raise
    return fd


@contextlib.contextmanager
def staging():
    """(directory, lock fd) of a new private run. On exit, exception, SIGINT, SIGTERM and SIGHUP the directory
    is removed once no process holds its lock (C1, C2); if it cannot be, it is left and named on stderr."""
    # C4: the handlers come first, so a signal while the run directory and its lock are made is handled.
    _cancel.update(signal=None, groups=set())
    old, d, fd = {}, None, None
    for s in CANCEL_SIGNALS:
        with contextlib.suppress(ValueError):          # not the main thread: no handler
            old[s] = signal.signal(s, on_cancel_signal)
    try:
        root = staging_root()
        removed, kept = reclaim_stale(root)
        if removed:
            print(f"removed {removed} staging directories left by interrupted runs", file=sys.stderr)
        for name, why in kept:
            print(kept_notice(root / name, why), file=sys.stderr)
        d = Path(tempfile.mkdtemp(prefix=f"run-{os.getpid()}-", dir=root))
        fd = lock_run(d)
        check_cancelled()                              # C4: cancelled while the run was set up
        yield d, fd
    finally:
        # C4: the handler never raises, so this cleanup (at most STOP_TIMEOUT) runs to its end.
        try:
            if d is None:
                why = None
            elif fd is None:                           # never locked: no process was started with it
                why = remove_run(d)
                why = why and kept_notice(d, why)
            else:
                os.close(fd)
                why = release(d)
            if why:
                print(why, file=sys.stderr)
        finally:
            for s, h in old.items():
                signal.signal(s, h)
            check_cancelled()                          # C4: also when the body raised; else it propagates


# ---------------------------------------------------------------- harness

def stop_group(p):
    """Kills process group `p.pid` and reaps its leader `p` (C1). `p` must not be reaped yet: a leader that is
    not reaped keeps its pid, and with it the group id, from being given to another process."""
    _cancel["groups"].discard(p.pid)    # C4: before the reap, while the unreaped leader still pins the id
    with contextlib.suppress(ProcessLookupError):
        os.killpg(p.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        p.wait(STOP_TIMEOUT)


def run_harness(tree, listfile, outfile, fuzzlist, fuzzout, fuzz, seed, lock):
    """cargo test of the two ignored tests in src/nvidia/tests/vbios_corpus.rs; its output goes to stderr.

    cargo and the processes it starts inherit `lock`, the run's locked fd, so the run directory stays
    locked while any of them runs, also when this process is gone. Each cargo runs in a new process
    group, killed when cargo exits or this function is left by an exception (C1)."""
    env = dict(os.environ, NV_RS_VBIOS_CORPUS_LIST=str(listfile), NV_RS_VBIOS_CORPUS_OUT=str(outfile))
    cmd = ["cargo", "test", "-q", "-p", "nv-rs-core", "--test", "vbios_corpus", "--", "--ignored", "--test-threads=1"]

    def run(args, env):
        check_cancelled()                                            # C4: no cargo after a cancellation
        p = subprocess.Popen(cmd + args, cwd=tree, stdin=subprocess.DEVNULL, stdout=sys.stderr, env=env,
                             pass_fds=(lock,), process_group=0)
        _cancel["groups"].add(p.pid)
        try:
            if _cancel["signal"] is not None:                        # C4: cancelled while it started
                on_cancel_signal(_cancel["signal"], None)
            os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOWAIT)    # exited, left unreaped for stop_group
        finally:
            stop_group(p)
        check_cancelled()                                            # C4: after the group is gone
        if p.returncode != 0:
            raise subprocess.CalledProcessError(p.returncode, p.args)
    # C1: the group kill relies on an unreaped leader. An inherited ignored SIGCHLD would make the kernel
    # reap cargo by itself, so the default disposition is in place while cargo runs.
    chld = None
    with contextlib.suppress(ValueError):              # not the main thread: the caller's disposition
        chld = signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    try:
        if fuzz:
            env.update(NV_RS_VBIOS_CORPUS_FUZZ_OUT=str(fuzzout), NV_RS_VBIOS_CORPUS_SEED=str(seed),
                       NV_RS_VBIOS_CORPUS_MUTATIONS=str(fuzz))
            run(["--exact", "vbios_corpus_mutations"], dict(env, NV_RS_VBIOS_CORPUS_LIST=str(fuzzlist)))
        run(["--exact", "vbios_corpus"], env)
    finally:
        if chld is not None:
            signal.signal(signal.SIGCHLD, chld)


def fuzz_summary(fz, seed, per, images):
    """The report's "fuzz" object from the harness's mutation output."""
    return {"seed": f"{seed:#x}", "attempts_per_image_and_region": per, "images": images,
            "attempts": dict(zip(("dcb", "bit"), fz["attempts"])),
            "distinct_mutated_inputs": dict(zip(("dcb", "bit"), fz["distinct"])), "panics": fz["panics"]}


def parse_seed(s):
    v = int(s, 0)
    if not 0 < v < 1 << 64:
        raise argparse.ArgumentTypeError("the xorshift64 seed must be in 1..2^64-1 (0 never changes state)")
    return v


def parse_count(s):
    v = int(s, 0)
    if v < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", help="VBIOS files or directories (searched recursively)")
    ap.add_argument("--envytools-dir", help="envytools nvbios text per image, <full sha256 of the file>.txt")
    ap.add_argument("--checks", default=",".join(CHECKS), help=f"comma list of {','.join(CHECKS)}")
    ap.add_argument("--tree", default=str(ROOT), help="source tree whose parsers are run (default: this one)")
    ap.add_argument("--parser-jsonl", help="use this harness output instead of running cargo")
    ap.add_argument("--no-parser", action="store_true", help="run no parser (only inventory and isbn)")
    ap.add_argument("--fuzz", type=parse_count, default=3000, help="mutation attempts per image and region; 0 = none")
    ap.add_argument("--seed", type=parse_seed, default=0x1426, help="non-zero xorshift64 seed")
    ap.add_argument("--json", help="write the full report here")
    ap.add_argument("--no-paths", action="store_true", help="leave file paths out of the report")
    a = ap.parse_args(argv)
    checks = [c for c in a.checks.split(",") if c]
    if set(checks) - set(CHECKS):
        ap.error(f"unknown check: {','.join(sorted(set(checks) - set(CHECKS)))}")
    if a.no_parser:
        checks = [c for c in checks if c not in PARSER_CHECKS]
    if any(c in PARSER_CHECKS for c in checks) and not a.parser_jsonl and sys.version_info < (3, 11):
        ap.error("running the parsers needs Python 3.11 or later (cargo runs in a process group of its "
                 "own); use --no-parser or --parser-jsonl with an older python3")
    images, skipped = inventory(a.inputs)
    if not images:
        ap.error("no VBIOS image found")
    order = sorted(images)
    data = {sha: images[sha].pop("_bytes") for sha in order}
    staged = {}
    for sha in order:
        rec = images[sha]
        rec["views"] = []
        for name, bases, prov, vb in views(rec, data[sha]):
            key = f"{sha}.{name}"          # full digest: a recorded row names one image only
            rec["views"].append({"view": name, "image_bases": list(bases), "image_bytes": rec["size"] - rec["prefix"],
                                 "provenance": prov, "bytes": len(vb), "key": key})
            staged[key] = vb
    parser, fuzz = {}, None
    if any(c in PARSER_CHECKS for c in checks):
        if a.parser_jsonl:
            src = Path(a.parser_jsonl).read_text()
        else:
            try:
                with staging() as (tmp, lock):
                    for key, vb in staged.items():
                        (tmp / key).write_bytes(vb)
                    (tmp / "list").write_text("".join(f"{k} {tmp / k}\n" for k in staged))
                    image_keys = [k for k in staged if k.endswith(".image")]
                    (tmp / "fuzzlist").write_text("".join(f"{k} {tmp / k}\n" for k in image_keys))
                    run_harness(a.tree, tmp / "list", tmp / "out.jsonl", tmp / "fuzzlist", tmp / "fuzz.json",
                                a.fuzz, a.seed, lock)
                    src = (tmp / "out.jsonl").read_text()
                    if a.fuzz:
                        fuzz = fuzz_summary(json.loads((tmp / "fuzz.json").read_text()), a.seed, a.fuzz,
                                            len(image_keys))
            except (OSError, subprocess.CalledProcessError) as e:
                print(f"harness failed: {e}", file=sys.stderr)
                return 2
        for line in src.splitlines():
            if line.strip():
                r = json.loads(line)
                parser[r.pop("key")] = r
    del staged
    # ---- compare
    summary = {c: {} for c in checks}
    for sha in order:
        rec = images[sha]
        img = data[sha][rec["prefix"]:]
        t = frame = None
        if a.envytools_dir:
            ep = Path(a.envytools_dir) / f"{sha}.txt"        # full digest: one image only
            t = ep.read_text(errors="replace") if ep.exists() else None
        if t is not None:
            frame = envy_frame(t, rec)
            rec["envytools_frame"] = frame
        ed, eb = (envy_dcb(t), envy_bit(t)) if t is not None else (None, None)
        spec = spec_ccb(img) if "ccb" in checks else None
        if isinstance(spec, tuple):
            rec["dcb_version"], rec["ccb_version"] = f"{spec[0] >> 4}.{spec[0] & 0xf}", f"{spec[1]:#x}"
        rec["results"] = {}
        if "isbn" in checks:
            obs = isbn(img)
            rec["results"]["isbn"] = obs
            summary["isbn"][obs] = summary["isbn"].get(obs, 0) + 1
        for v in rec["views"]:
            p = parser.get(v["key"])
            for c in (c for c in checks if c in PARSER_CHECKS):
                cat, iss = compare(c, p, v, rec, t, frame, ed, eb, spec)
                v.setdefault("results", {})[c] = {"category": cat, "issues": iss}
                key = f"{v['view']}/{v['provenance']}"
                if c == "ccb" and isinstance(spec, tuple):
                    key += f" CCB {spec[1]:#x}"
                row = summary[c].setdefault(key, dict.fromkeys(CATEGORIES, 0))
                row[cat] += 1
            if p is not None and "PANIC" in json.dumps(p):
                v["panic"] = True
        if a.no_paths:
            rec.pop("paths")
    # ---- report
    kinds = Counter(images[s]["file_kind"] for s in order)
    fams = Counter(images[s]["family_inferred"] for s in order)
    report = {"tool": "vbios_corpus_check", "format": 2, "checks": checks,
              "corpus": {"images": len(order), "manifest_sha256": manifest_hash(images),
                         "file_kinds": dict(sorted(kinds.items())), "families_inferred": dict(sorted(fams.items())),
                         "skipped_files": dict(sorted(skipped.items()))},
              "summary": summary, "fuzz": fuzz, "images": [images[s] for s in order]}
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")

    def counts(pairs):
        return ", ".join(f"{k} {n}" for k, n in pairs if n)

    print(f"corpus: {len(order)} images, manifest {report['corpus']['manifest_sha256'][:16]}")
    print(f"  files: {counts(sorted(kinds.items()))}; families (from device id): {counts(fams.most_common())}")
    if skipped:
        print(f"  skipped: {counts(sorted(skipped.items()))}")
    for c in checks:
        for view, row in sorted(summary[c].items()):
            print(f"{c:<5} {view:<52} {row if c == 'isbn' else counts(row.items())}")
    if fuzz:
        at, di = fuzz["attempts"], fuzz["distinct_mutated_inputs"]
        print(f"fuzz: seed {fuzz['seed']}, {at['dcb']}+{at['bit']} attempts (DCB, BIT region) over {fuzz['images']} "
              f"images, {di['dcb']}+{di['bit']} distinct mutated inputs, {len(fuzz['panics'])} panics "
              f"(no panic is not semantic correctness)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
