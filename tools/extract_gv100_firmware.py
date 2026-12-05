#!/usr/bin/env python3
"""Extract the packed GV100 firmware payloads from the user's 580.178.04 driver.

The original driver carries its signed GPU firmware as packed descriptors in the
kernel object's read-only data. This tool copies the selected descriptors'
stored bytes, unchanged, into one container file that nvidia_rs loads with
request_firmware. It copies data only: no CPU code from the object is used, and
the payloads stay packed exactly as stored.

Container layout, little endian:
  0   magic "NVRSFW01"
  8   u32 version (1), u32 record count
  16  SHA-256 of the source kernel object
  48  records, 64 bytes each:
        u32 descriptor, u32 bundle, u32 tag, u32 decoded_size,
        u32 stored_bytes, u32 flags, u32 offset, u32 reserved,
        SHA-256 of the stored bytes
  ..  stored payload bytes, each 8-byte aligned

`descriptor` and `bundle` are addresses in the project's analysis database and `tag` is
the entry's tag in its tagged bundle; bundle and tag are zero for descriptors
selected directly.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OBJECT_CANDIDATES = (
    Path("/usr/src/nvidia-srv-580.178.04/nvidia/nv-kernel.o_binary"),
    Path("/usr/src/nvidia-580.178.04/nvidia/nv-kernel.o_binary"),
)
DEFAULT_OBJECT = next(
    (p for p in DEFAULT_OBJECT_CANDIDATES if p.exists()),
    DEFAULT_OBJECT_CANDIDATES[0],
)
DIGEST = "5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b"
MAGIC = b"NVRSFW01"
# Tagged bundles selected for GV100 by the recovered ACR and SEC2 getters.
BUNDLES = (0x11430c8, 0x1141ea0, 0x1141350, 0x1141058, 0x1140830, 0x11407a0, 0x11401d8)
# Descriptors selected directly: netlist, LSF signatures and metadata for FECS
# and GPCCS, their bootloaders and the remaining GV100 candidates on record.
DIRECT = (0x1148528, 0x1148cd8, 0x1148e10, 0x1149410, 0x1149e90, 0x114a568, 0x1149308,
          0x114a460, 0x114a478, 0x114c6f8, 0x114cad0, 0x114fb18, 0x11508b0, 0x11509a0,
          0x1150b50, 0x1150c40, 0x1150d30, 0x1150ef8, 0x1150fb8, 0x11510a8, 0x1151528,
          0x1151618, 0x1151b28, 0x1151be8, 0x1151ca8, 0x1151e28, 0x1152368, 0x1152608,
          0x11545e8)
# Images the original loads on a GV100 that the first 59 records lacked
# (reports/gv100-acr-bootstrap-analysis.json). They follow the earlier records
# so those keep their order, descriptors, bundles and tags.
#   0x1146eb0  OBJBSP+0x260: HS image run on NVDEC in MemorySystem Load
#              (tags 0x23 image, 0x18 layout, 0x31/0x32 patch, 0xd/0xe signatures)
#   0x1146be8  OBJBSP+0x270: the bundle the same step uses instead when bits
#              24:20 of register 0x1180fc are at most 6 (_nv044493rm,
#              _nv018167rm); the traced V100 reads 7 and uses 0x1146eb0
#   0x1143718  PMU LS image (0x23) and its descriptor (0x12)
#   0x1140490  SEC2 LS image (0x23), descriptor (0x12) and signature (0x27)
LATER_BUNDLES = (0x1146eb0, 0x1143718, 0x1140490, 0x1146be8)
#   0x1147220  OBJBSP+0x288: NVDEC LS image
# The three records the WPR image builder reads besides the images
# (tools/check_gpu_wpr_blob_binary.py): the Falcon fields +0x490 and +0x4b0 the
# original fills for NVDEC and +0x4b0 for the PMU.
#   0x11471f0  OBJBSP+0x2c8: NVDEC LS image descriptor (364 bytes)
#   0x1147610  OBJBSP+0x2e8: NVDEC LS signature
#   0x114b138  PMU LS signature
LATER_DIRECT = (0x1147220, 0x11471f0, 0x1147610, 0x114b138)
# The header of the boot loader the PMU launcher _nv052043rm uses for the ACR
# unload image (tools/check_gpu_acr_unload_binary.py): tag 0x12 of the bundle
# 0x11432e0 that the PMU function at +370 (_nv052066rm) returns. Its code
# record, tag 0x23, is descriptor 0x114fb18, already selected directly above.
#   0x114fb00  entry and size of the PMU HS boot loader (24 bytes)
UNLOAD_DIRECT = (0x114fb00,)
# GV100 OBJMSENC (NVENC0..2) non-LS Falcon firmware (OBJMSENC+0x218 / +0x230):
#   0x114acd0  _nv046337rm: NVENC ucode image (110,336 B decoded / 59,630 B stored)
#   0x114ae08  _nv046327rm: NVENC segment header (236 B decoded / 79 B stored)
MSENC_DIRECT = (0x114acd0, 0x114ae08)
# GV100 MINION (NVLink 2.0) Falcon firmware bundle (_nv037963rm -> _nv005900rm bit 3):
#   0x114f3e0  tag 0x23: MINION ucode image (8,448 B decoded / 4,306 B stored)
#   0x114f3f8  tag 0x18: MINION 11-word layout header (44 B decoded / 29 B stored)
MINION_BUNDLES = (0x1143968,)

# Maxwell & Pascal pre-GSP firmware bundles recovered via REA from 580.178.04 nv-kernel.o_binary:
#   GM20x (gm20x.fw): _nv016827rm (0x11432b8 ACR HS), _nv016823rm/_nv016824rm (0x1143200/0x1143248 ACR sigs),
#                     _nv052064rm (0x1143330 PMU HS bl), _nv052095rm/_nv052096rm (0x11437b8/0x1143790 PMU LS)
#   GP100 (gp100.fw): _nv016828rm (0x1143290 ACR HS), _nv016825rm (0x11431b8 ACR sigs),
#                     _nv052065rm (0x1143308 PMU HS bl), _nv052097rm (0x1143740 PMU LS)
#   GP10x (gp10x.fw): _nv016888rm (0x1143150 ACR HS + sigs), _nv052065rm (0x1143308 PMU HS bl),
#                     _nv052098rm (0x1143768 PMU LS)
# Descriptors appended to a family pack after its bundles (their records keep their order):
#   0x11482b8  GM10x GR netlist (FECS/GPCCS code and data in regions 0..3, plus the
#              SW_* init lists). GM107 has no ACR, so its FECS/GPCCS are loaded non-secure
#              from this netlist (#245, #84). Chosen by its 32-region Maxwell layout and by
#              its SW_NON_CTX_LOAD matching 125 of 181 registers read live on a GM107 under
#              the original driver (the GM20x candidate matches 113 of 309).
#   0x1147e08  GR netlist that stock GM107 actually runs: its FECS code region is byte-identical
#              to FECS IMEM dumped from a GM107 under the stock driver (2026-12-04). The FECS
#              ucode in 0x11482b8 waits on a 0x122230/0x122234 handshake GM107 never answers.
LEGACY_FAMILY_DIRECT = {
    "gm20x": (0x11482b8, 0x1147e08),
}
LEGACY_FAMILY_BUNDLES = {
    "gm20x": (0x11432b8, 0x1143200, 0x1143248, 0x1143330, 0x11437b8, 0x1143790),
    "gp100": (0x1143290, 0x11431b8, 0x1143308, 0x1143740),
    "gp10x": (0x1143150, 0x1143308, 0x1143768),
}

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--rm-object", type=Path, default=DEFAULT_OBJECT)
parser.add_argument("--family", choices=("gv100", "gm20x", "gp100", "gp10x", "all"),
                    default="gv100",
                    help="target firmware family to extract (default: gv100; 'all' extracts gv100+gm20x+gp100+gp10x)")
parser.add_argument("--out", type=Path,
                    default=ROOT / "target/firmware/nvidia-rs/580.178.04/gv100.fw")
parser.add_argument("--manifest", type=Path,
                    default=ROOT / "reports/gv100-firmware-pack.json")
parser.add_argument("--check", action="store_true",
                    help="fail if the existing container or manifest would change")
arguments = parser.parse_args()

source = arguments.rm_object.read_bytes()
if hashlib.sha256(source).hexdigest() != DIGEST:
    raise SystemExit("the kernel object is not the 580.178.04 build this list was recovered from")
e_shoff, = struct.unpack_from("<Q", source, 40)
e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", source, 58)
def _sh(idx):
    return struct.unpack_from("<IIQQQQIIQQ", source, e_shoff + idx * e_shentsize)
shstr_off = _sh(e_shstrndx)[4]
secs = {}
for idx in range(e_shnum):
    s = _sh(idx)
    end = source.index(b"\0", shstr_off + s[0])
    secs[source[shstr_off + s[0]:end].decode()] = (idx, s)
_, symtab = secs[".symtab"]
sym_off, sym_ent = symtab[4], symtab[9]
regions = {}
for name, base in ((".data", 0x00f7e890), (".rodata", 0x0111d660)):
    idx, s = secs[name]
    regions[idx] = (base, source[s[4]:s[4] + s[5]])
pointers = {}
for rname, tname in ((".rela.data", ".data"), (".rela.rodata", ".rodata")):
    _, rs = secs[rname]
    tidx, _ = secs[tname]
    tbase = regions[tidx][0]
    for off in range(rs[4], rs[4] + rs[5], rs[9]):
        r_off, r_info, r_add = struct.unpack_from("<QQq", source, off)
        if (r_info & 0xffffffff) == 1:
            r_sym = r_info >> 32
            _, _, _, st_shndx, st_val, _ = struct.unpack_from("<IBBHQQ", source, sym_off + r_sym * sym_ent)
            if st_shndx in regions:
                pointers[tbase + r_off] = regions[st_shndx][0] + st_val + r_add


def read(address, length):
    for base, data in regions.values():
        if base <= address and address + length <= base + len(data):
            return bytes(data[address - base:address - base + length])
    raise SystemExit(f"{address:#x}+{length:#x} is outside the object's data sections")


def word(address):
    return struct.unpack("<I", read(address, 4))[0]


def descriptor(offset, bundle=0, tag=0):
    decoded_size, stored_bytes = word(offset), word(offset + 4)
    flags = word(offset + 0x10)
    stored = read(pointers[offset + 8], stored_bytes)
    if flags & 1:
        inflater = zlib.decompressobj(-15)
        decoded = inflater.decompress(stored)
        consumed = stored_bytes - len(inflater.unused_data)
    else:
        decoded, consumed = stored, stored_bytes
    # The original pads primary outputs to 256 bytes; only the prefix is produced here.
    if len(decoded) > decoded_size:
        raise SystemExit(f"descriptor {offset:#x} decodes past its declared size")
    return {"descriptor": offset, "bundle": bundle, "tag": tag, "decoded_size": decoded_size,
            "stored_bytes": stored_bytes, "flags": flags, "stored": stored,
            "consumed": consumed, "produced": len(decoded),
            "decoded_sha256": hashlib.sha256(decoded).hexdigest()}


records = []
seen = {}
for bundle in BUNDLES:
    for index in range(word(bundle)):
        entry = bundle + 8 + 16 * index
        record = descriptor(pointers[entry + 8], bundle, word(entry))
        records.append(record)
        seen[record["descriptor"]] = record
for offset in DIRECT:
    if offset not in seen:
        records.append(descriptor(offset))
        seen[offset] = records[-1]
for bundle in LATER_BUNDLES:
    for index in range(word(bundle)):
        entry = bundle + 8 + 16 * index
        if pointers[entry + 8] in seen:
            raise SystemExit(f"bundle {bundle:#x} repeats descriptor {pointers[entry + 8]:#x}")
        records.append(descriptor(pointers[entry + 8], bundle, word(entry)))
        seen[records[-1]["descriptor"]] = records[-1]
for offset in LATER_DIRECT:
    if offset in seen:
        raise SystemExit(f"descriptor {offset:#x} is already selected")
    records.append(descriptor(offset))
    seen[offset] = records[-1]

for offset in UNLOAD_DIRECT:
    if offset in seen:
        raise SystemExit(f"descriptor {offset:#x} is already selected")
    records.append(descriptor(offset))
    seen[offset] = records[-1]
for offset in MSENC_DIRECT:
    if offset in seen:
        raise SystemExit(f"descriptor {offset:#x} is already selected")
    records.append(descriptor(offset))
    seen[offset] = records[-1]
for bundle in MINION_BUNDLES:
    for index in range(word(bundle)):
        entry = bundle + 8 + 16 * index
        if pointers[entry + 8] in seen:
            raise SystemExit(f"bundle {bundle:#x} repeats descriptor {pointers[entry + 8]:#x}")
        records.append(descriptor(pointers[entry + 8], bundle, word(entry)))
        seen[records[-1]["descriptor"]] = records[-1]
if [pointers[0x11432e0 + 8 + 16 * index + 8] for index in range(word(0x11432e0))] != [
        0x114fb00, 0x114fb18] or [word(0x11432e0 + 8 + 16 * index) for index in range(2)] != [
            0x12, 0x23]:
    raise SystemExit("bundle 0x11432e0 is not the PMU boot loader pair")

def pack_container(recs):
    hdr = 48 + 64 * len(recs)
    pay = bytearray()
    tbl = bytearray()
    for rec in recs:
        while (hdr + len(pay)) % 8:
            pay.append(0)
        rec["offset"] = hdr + len(pay)
        pay += rec["stored"]
        tbl += struct.pack("<8I", rec["descriptor"], rec["bundle"], rec["tag"],
                           rec["decoded_size"], rec["stored_bytes"], rec["flags"],
                           rec["offset"], 0)
        tbl += hashlib.sha256(rec["stored"]).digest()
    return (MAGIC + struct.pack("<II", 1, len(recs)) + bytes.fromhex(DIGEST)
            + bytes(tbl) + bytes(pay))


container = pack_container(records)
manifest = {
    "source_sha256": DIGEST,
    "container": "nvidia-rs/580.178.04/gv100.fw",
    "container_bytes": len(container),
    "container_sha256": hashlib.sha256(container).hexdigest(),
    "previous_container": {
        "records": 59, "bytes": 93476,
        "sha256": "d0cc11446bf4c2422a47845216535f001fa51b868f541d54d9fbd3fbf28cb4e6",
        "note": "Container before the NVDEC HS (both bundles), NVDEC LS, PMU LS and SEC2 LS records were "
                "appended. Its 59 records are the first 59 of this one with the same "
                "descriptor, bundle, tag, sizes, flags and stored hashes; only their payload "
                "offsets moved because the record table grew.",
    },
    "container_of_77_records": {
        "records": 77, "bytes": 407461,
        "sha256": "e4609de4e540648ac2c008d953229f952c9fdae984fb4dc11a76e0e5afa8d8f3",
        "note": "Container before the NVDEC LS descriptor, the NVDEC LS signature and the PMU LS "
                "signature were appended for the WPR image builder. Its 77 records are the "
                "first 77 of this one, unchanged except for their payload offsets.",
    },
    "container_of_80_records": {
        "records": 80, "bytes": 408216,
        "sha256": "949c532bc7579b7c1b2c57741f34019fea48967b4456f2a3a6aae0b6b5dd741a",
        "note": "Container before the header of the PMU HS boot loader (descriptor 0x114fb00) "
                "was appended for the ACR unload. Its 80 records are the first 80 of this one, "
                "unchanged except for their payload offsets.",
    },
    "scope": "Stored bytes of the selected packed firmware descriptors, copied unchanged from "
             "the original kernel object's read-only data. Payloads remain packed and their "
             "authenticity is established only by the GPU.",
    "records": [{key: (f"{value:#x}" if key in ("descriptor", "bundle", "tag", "flags") else value)
                 for key, value in record.items() if key != "stored"}
                | {"stored_sha256": hashlib.sha256(record["stored"]).hexdigest()}
                for record in records],
}
manifest_text = json.dumps(manifest, indent=1) + "\n"
def build_legacy_pack(family_name):
    fam_records = []
    fam_seen = {}
    for bundle in LEGACY_FAMILY_BUNDLES[family_name]:
        for index in range(word(bundle)):
            entry = bundle + 8 + 16 * index
            desc_addr = pointers[entry + 8]
            if desc_addr in fam_seen:
                continue
            rec = descriptor(desc_addr, bundle, word(entry))
            fam_records.append(rec)
            fam_seen[desc_addr] = rec
    for desc_addr in LEGACY_FAMILY_DIRECT.get(family_name, ()):
        if desc_addr not in fam_seen:
            rec = descriptor(desc_addr)
            fam_records.append(rec)
            fam_seen[desc_addr] = rec
    blob = pack_container(fam_records)
    out_path = arguments.out.parent / f"{family_name}.fw"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    print(f"{family_name}.fw: {len(fam_records)} records, {len(blob)} bytes, "
          f"sha256 {hashlib.sha256(blob).hexdigest()}")


if arguments.family in ("gv100", "all"):
    if arguments.check:
        if (not arguments.out.exists() or arguments.out.read_bytes() != container
                or arguments.manifest.read_text() != manifest_text):
            raise SystemExit("the firmware container or manifest is stale")
    else:
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_bytes(container)
        arguments.manifest.write_text(manifest_text)
    print(f"{len(records)} records, {len(container)} bytes, sha256 {manifest['container_sha256']}")

if arguments.family == "all":
    for fam in ("gm20x", "gp100", "gp10x"):
        build_legacy_pack(fam)
elif arguments.family in LEGACY_FAMILY_BUNDLES:
    build_legacy_pack(arguments.family)
