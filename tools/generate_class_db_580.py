#!/usr/bin/env python3
"""The 580.178.04 CPU-RM class database of AD10x (`src/nvidia/src/gpu/class_db_580.rs`), for
NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2 on the 580 GSP path (reports/graphics-rea/R11-class-db-580.md).

    python3 tools/generate_class_db_580.py [--check]              # render the Rust from the checked-in rows
    python3 tools/generate_class_db_580.py extract NV_KERNEL_O    # re-extract the rows (maintainers only)

`gpuInitEngineOrder` concatenates the generic class list, the chip's engine-less list (both ENG_GPU) and the chip's
{class, engdesc} table; `gpuBuildClassDB` keeps that order and drops ENG_INVALID entries. The closed 580.178.04 tables
are larger than the public ones, so the rows come from nv-kernel.o_binary [A]: the generic list at .rodata+0x21de0 (54),
the engine-less list of `_nv030648rm` at .rodata+0x1fba0 (11) and the engine table of `_nv030488rm`
(`movl $0x4e,(%rsi)`) at .rodata+0x1fbe0 (78 rows), .rodata at file offset 0x101d6a0. The binary is needed only by
`extract`; the build reads `analysis/closed-driver-580/class-db-ad10x.json`.

An engdesc is NVOC class id << 8 | instance (generated/g_*_nvoc.h [S]); an engine this tool does not know fails it.
"""
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "analysis/closed-driver-580/class-db-ad10x.json"
DEST = ROOT / "src/nvidia/src/gpu/class_db_580.rs"
SHA256 = "5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b"
RODATA = 0x101D6A0
TABLES = {"generic": (0x21DE0, 54), "no_eng": (0x1FBA0, 11), "eng": (0x1FBE0, 78)}
# AD102..AD107: their engine-less and engine lists are textually identical in g_gpu_class_list.c [S], and the binary
# holds one folded table for them (`_nv030488rm` is the only function returning it) [A]
CHIPS = {"AD102": 0x192, "AD103": 0x193, "AD104": 0x194, "AD106": 0x196, "AD107": 0x197}
ENG_INVALID = 0xB33B15
# NVOC class id -> (Rust `Eng`, NV2080 engine type of instance 0 for indexed engines, instances allowed)
ENGINES = {
    0x7EF3CB: ("Gpu", None, 1),                  # OBJGPU (ENG_GPU)
    0xF3E155: ("KernelFifo", None, 1),
    0xB02365: ("Fifo", None, 1),                 # OBJFIFO
    0x899E48: ("Dma", None, 1),                  # VirtMemAllocator
    0xCC4C31: ("Bus", None, 1),                  # OBJBUS
    0x95A6F5: ("Sw", None, 1),                   # OBJSWENG
    0x7FAFF1: ("KernelMemorySystem", None, 1),
    0x55952E: ("KernelDisplay", None, 1),
    0x9798CC: ("ConfCompute", None, 1),          # ConfidentialCompute
    0xA576E2: ("HdaCodec", None, 1),             # OBJHDACODEC
    0x28C408: ("Sec2", None, 1),                 # OBJSEC2
    0xDA3DE4: ("Gsp", None, 1),
    0xDF8918: ("Vmmu", None, 1),                 # OBJVMMU
    0xF3D722: ("Pmu", None, 1),
    0xD334DF: ("Gr", 0x1, 8),                    # Graphics: NV2080_ENGINE_TYPE_GR(i)
    0x793CEB: ("Ce", 0x9, 10),                   # OBJCE: COPY0..9 (COPY10+ are not contiguous)
    0x8F99E1: ("Nvdec", 0x13, 8),                # OBJBSP
    0xE97B6C: ("Nvenc", 0x1B, 3),                # OBJMSENC
    0x2B3A54: ("Nvjpeg", 0x2B, 8),               # OBJNVJPG
    0xDD7BAB: ("Ofa", 0x33, 1),                  # OBJOFA
}


def extract(binary: Path):
    b = binary.read_bytes()
    if hashlib.sha256(b).hexdigest() != SHA256:
        sys.exit(f"{binary}: not the 580.178.04 nv-kernel.o_binary (sha256 {SHA256})")
    data = {"binary": "580.178.04 kernel-open/nvidia/nv-kernel.o_binary", "sha256": SHA256}
    for name, (off, n) in TABLES.items():
        words = struct.unpack_from("<%dI" % (n * (2 if name == "eng" else 1)), b, RODATA + off)
        data[name] = [list(words[i:i + 2]) for i in range(0, len(words), 2)] if name == "eng" else list(words)
    DATA.write_text(json.dumps(data, indent=1) + "\n")


def eng(desc: int) -> str:
    cls, inst = desc >> 8, desc & 0xFF
    if cls not in ENGINES:
        sys.exit(f"engdesc {desc:#x}: unknown NVOC class {cls:#x}")
    name, base, count = ENGINES[cls]
    if inst >= count:
        sys.exit(f"engdesc {desc:#x}: instance {inst} out of range for {name}")
    return name if base is None else f"{name}({base + inst:#x})"


def render():
    d = json.loads(DATA.read_text())
    if d["sha256"] != SHA256 or [len(d[k]) for k in TABLES] != [n for _, n in TABLES.values()]:
        sys.exit(f"{DATA}: unexpected digest or table sizes")
    rows = [(c, "Gpu", "generic") for c in d["generic"]] + [(c, "Gpu", "engine-less") for c in d["no_eng"]]
    rows += [(c, eng(e), f"{e:#x}") for c, e in d["eng"] if e >> 8 != ENG_INVALID]
    # class_list_580_into appends the Pmu row at the end: that is _nv013518rm only while the Pmu row is the one
    # database row of its class (else stock inserts it after the last row of that class)
    if [(c, e) for c, e, _ in rows if e == "Pmu" or c == 0x85B6] != [(0x85B6, "Pmu")]:
        sys.exit("expected exactly one Pmu row, class 0x85b6, and no other row of that class")
    out = [
        f"// Generated by tools/generate_class_db_580.py from {DATA.relative_to(ROOT)}; do not edit.",
        "//! The 580.178.04 CPU-RM class database of AD10x (`gpuInitEngineOrder` + `gpuBuildClassDB`: generic classes, the",
        "//! chip's engine-less classes, the chip's {class, engdesc} table, ENG_INVALID entries dropped; order kept), as the",
        "//! closed nv-kernel.o_binary holds it, and the NV2080 engine type of each indexed engine instance.",
        "",
        "use super::class_list_gmc::Eng::{self, *};",
        "use crate::profile::ChipClasses;",
        "",
        "/// AD102, AD103, AD104, AD106, AD107 (comment: list, or the row's engdesc).",
        "#[rustfmt::skip]",
        f"static AD10X: [(u32, Eng); {len(rows)}] = [",
    ]
    out += [f"    ({c:#x}, {e}), // {note}" for c, e, note in rows]
    out += ["];", "", "/// The chips that share [`AD10X`].", f"pub static CHIPS: [ChipClasses; {len(CHIPS)}] = ["]
    for name, chip in CHIPS.items():
        out += ["    ChipClasses {", f'        name: "{name}",', f"        chip_id: {chip:#x},",
                "        classes: &AD10X,", "    },"]
    out.append("];")
    return "\n".join(out) + "\n"


USAGE = "usage: generate_class_db_580.py [--check] | extract NV_KERNEL_O"


def main(argv):
    if argv[:1] == ["extract"]:
        if len(argv) != 2 or argv[1].startswith("-"):
            sys.exit(USAGE)
        extract(Path(argv[1]))
    elif argv not in ([], ["--check"]):
        sys.exit(USAGE)
    text = render()
    if argv == ["--check"]:
        if not DEST.exists() or DEST.read_text() != text:
            sys.exit(f"{DEST.relative_to(ROOT)} is stale: run tools/generate_class_db_580.py")
    else:
        DEST.write_text(text)
    print(f"{DEST.relative_to(ROOT)}: up to date")


if __name__ == "__main__":
    main(sys.argv[1:])
