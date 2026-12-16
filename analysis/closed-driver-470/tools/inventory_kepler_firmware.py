#!/usr/bin/env python3
"""Inventory the per-chip firmware images for Kepler (GK20A).

Kepler's falcon and PMU images live at `/lib/firmware/nvidia/gk20a/`
(`GK20A` is NVIDIA's name for the GK104 / GTX 770 family) as zstd-compressed
per-chip files.  **They are provided by the `linux-firmware` distribution
package, not by NVIDIA's 470 packages** -- `dpkg -S` on the target host says
`linux-firmware`, and `evidence/Kepler470FirmwareSource.txt` shows that the
NVIDIA 470 stack never reads them.

This script lists that directory, records the SHA-256 and the decompressed
size and first bytes of each image, and writes the result as committed
evidence.

The firmware itself is proprietary and is **not** copied into this
repository; only the inventory is.

Usage:
    inventory_kepler_firmware.py [--dir /lib/firmware/nvidia/gk20a]
                                 [--out evidence/Kepler470Firmware.txt]
"""

import argparse
import hashlib
import pathlib
import subprocess
import sys

DEFAULT_DIR = "/lib/firmware/nvidia/gk20a"
DEFAULT_OUT = "evidence/Kepler470Firmware.txt"

# The images the 470 driver's `flcn` HAL loads for a Kepler chip.
EXPECTED = (
    "fecs_data.bin.zst",
    "fecs_inst.bin.zst",
    "gpccs_data.bin.zst",
    "gpccs_inst.bin.zst",
    "sw_bundle_init.bin.zst",
    "sw_ctx.bin.zst",
    "sw_method_init.bin.zst",
    "sw_nonctx.bin.zst",
)

ROLE = {
    "fecs_inst.bin.zst": "FECS falcon instructions",
    "fecs_data.bin.zst": "FECS falcon data",
    "gpccs_inst.bin.zst": "GPCCS falcon instructions",
    "gpccs_data.bin.zst": "GPCCS falcon data",
    "sw_method_init.bin.zst": "PMU software-method init table",
    "sw_bundle_init.bin.zst": "PMU bundle init",
    "sw_ctx.bin.zst": "PMU context image",
    "sw_nonctx.bin.zst": "PMU non-context image",
}


def decompress(path):
    """Return the decompressed bytes, or None when zstd is unavailable."""
    try:
        result = subprocess.run(
            ["zstd", "-d", "-q", "-c", str(path)],
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", default=DEFAULT_DIR)
    parser.add_argument(
        "--label",
        default=None,
        help="path to record in the output (defaults to --dir)",
    )
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    directory = pathlib.Path(args.dir)
    if not directory.is_dir():
        raise SystemExit(f"not a directory: {directory}")

    lines = [
        f"source: {args.label or args.dir}",
        "",
        "Kepler's per-chip falcon and PMU images, in the standard",
        "linux-firmware placement.  They are provided by the `linux-firmware`",
        "distribution package, not by NVIDIA's 470 packages; see",
        "evidence/Kepler470FirmwareSource.txt.  The firmware is proprietary and",
        "is not committed; this is the inventory only.",
        "",
    ]

    missing = []
    for name in EXPECTED:
        path = directory / name
        if not path.is_file():
            missing.append(name)
            continue
        raw = path.read_bytes()
        lines.append(f"{name}")
        lines.append(f"  role:       {ROLE.get(name, '?')}")
        lines.append(f"  compressed: {len(raw)} bytes")
        lines.append(f"  sha256:     {hashlib.sha256(raw).hexdigest()}")
        plain = decompress(path)
        if plain is None:
            lines.append("  decompressed: (zstd unavailable)")
        else:
            lines.append(f"  decompressed: {len(plain)} bytes")
            lines.append(f"  sha256:       {hashlib.sha256(plain).hexdigest()}")
            lines.append("  first bytes:  " + plain[:16].hex(" "))
        lines.append("")

    if missing:
        lines.append("missing: " + ", ".join(missing))
        lines.append("")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(f"wrote {out} ({len(EXPECTED) - len(missing)}/{len(EXPECTED)} images)")
    if missing:
        raise SystemExit("missing images: " + ", ".join(missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
