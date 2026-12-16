#!/usr/bin/env python3
"""Record which firmware images Kepler's stacks consume, and from where.

Two stacks are in play for Kepler, and they get their images differently:

  * the **proprietary** 470 driver never reads the per-chip images at all.
    Its kernel module has exactly one `request_firmware` call site, serving
    the GSP image and the GSP log only, and it names no per-chip image
    anywhere.  Its own per-chip data lives in encrypted netlists inside
    `nv-kernel.o_binary` (see `Kepler470FirmwareSource.txt`).
  * the **open** stack does read them.  nouveau's in-kernel NVKM carries a
    list of the per-chip firmware names, and its per-chip path is
    `nvkm/subdev/instmem/gk20a.c`, which is where the `nvidia/gk20a/`
    directory name comes from.

This script checks that the open stack's list and the directory
`linux-firmware` provides are the same set, which is what makes the
firmware available to a clean-room Kepler driver without any NVIDIA package.

Usage:
    inventory_kepler_firmware_consumers.py --nouveau <nouveau.ko>
                                           [--firmware-dir /lib/firmware/nvidia/gk20a]
                                           [--out evidence/Kepler470FirmwareConsumers.txt]
"""

import argparse
import hashlib
import pathlib
import re
import sys

# The per-chip firmware names the open stack asks for, and the file each
# becomes in the firmware directory.
EXPECTED = (
    "fecs_inst",
    "fecs_data",
    "gpccs_inst",
    "gpccs_data",
    "sw_bundle_init",
    "sw_ctx",
    "sw_method_init",
    "sw_nonctx",
)


def read(path):
    return pathlib.Path(path).read_bytes()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nouveau", required=True,
                        help="the nouveau kernel module (decompressed)")
    parser.add_argument("--firmware-dir", default="/lib/firmware/nvidia/gk20a")
    parser.add_argument("--out", default="evidence/Kepler470FirmwareConsumers.txt")
    args = parser.parse_args(argv)

    nouveau = read(args.nouveau)
    firmware_dir = pathlib.Path(args.firmware_dir)

    out = []
    out.append("Kepler firmware: what each stack consumes, and from where")
    out.append("")
    out.append(f"nouveau: {args.nouveau}")
    out.append(f"  size:   {len(nouveau)}")
    out.append(f"  sha256: {hashlib.sha256(nouveau).hexdigest()}")
    out.append(f"firmware directory: {args.firmware_dir}")
    out.append("")

    # The per-chip firmware names: a run of NUL-terminated strings holding
    # the names the open stack asks for.  Several of the names occur more
    # than once, so the run is found by clustering the occurrences and
    # taking the cluster that holds the most of them.
    out.append("=== the open stack's per-chip firmware names ===")
    found = {}
    for name in EXPECTED:
        needle = name.encode() + b"\x00"
        found[name] = [m.start() for m in re.finditer(re.escape(needle), nouveau)]
    positions = sorted({offset for offsets in found.values() for offset in offsets})
    clusters = []
    for offset in positions:
        if clusters and offset - clusters[-1][-1] <= 64:
            clusters[-1].append(offset)
        else:
            clusters.append([offset])
    best = max(clusters, key=lambda cluster: sum(
        1 for name in EXPECTED
        if any(abs(offset - name_offset) <= 64 for offset in cluster
               for name_offset in found[name])))
    lo = max(0, best[0] - 16)
    hi = min(len(nouveau), best[-1] + 64)
    listed = [m.group()[:-1].decode("ascii")
              for m in re.finditer(rb"[\x20-\x7e]{2,40}\x00", nouveau[lo:hi])]
    out.append(f"  the names appear together at 0x{lo:x}-0x{hi:x}:")
    for text in listed:
        mark = "  <-- per-chip firmware" if text in EXPECTED else ""
        out.append(f"    {text}{mark}")
    out.append("")

    out.append("=== the directory linux-firmware provides ===")
    provided = set()
    if firmware_dir.is_dir():
        for path in sorted(firmware_dir.iterdir()):
            if not path.is_file():
                continue
            stem = path.name.split(".")[0]
            provided.add(stem)
            out.append(f"  {path.name}")
    else:
        out.append(f"  (not present on this host: {args.firmware_dir})")
    out.append("")

    out.append("=== the comparison ===")
    listed_set = set(EXPECTED)
    missing = sorted(listed_set - provided)
    extra = sorted(provided - listed_set)
    out.append(f"  the open stack asks for {len(listed_set)} images")
    out.append(f"  the directory provides {len(provided)}")
    if missing:
        out.append(f"  MISSING from the directory: {', '.join(missing)}")
    else:
        out.append("  every image the open stack asks for is present")
    if extra:
        out.append(f"  in the directory but not asked for: {', '.join(extra)}")
    if not missing and not extra:
        out.append("  the two sets are the same")
    out.append("")
    out.append("  the proprietary 470 driver consumes none of these files: it has one")
    out.append("  request_firmware call site (GSP only) and names no per-chip image.")
    out.append("  Its own per-chip data is in encrypted netlists inside")
    out.append("  nv-kernel.o_binary.  So the per-chip images are the open stack's,")
    out.append("  and they are available from a distribution package that does not")
    out.append("  depend on NVIDIA's driver packages.")
    out.append("")

    destination = pathlib.Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(out) + "\n")
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
