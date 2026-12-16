#!/usr/bin/env python3
"""Record where Kepler's per-chip firmware comes from, and who provides it.

An earlier note in this directory said that the NVIDIA 470.256.02 driver
"installs Kepler's falcon images at /lib/firmware/nvidia/gk20a/" and that
"the per-chip images are loaded by the userspace driver".  Both statements
are wrong, and this script is the recipe that shows why.

The checks, in order:

  1. Ownership of the per-chip firmware directory on the target host
     (`dpkg -S`), so the claim names the package that actually ships it.
  2. Every firmware path string in the built kernel module.
  3. Every `request_firmware` call site in NVIDIA's own published 470
     kernel source, and the firmware types `nv_firmware_path` serves.
  4. Whether the per-chip images appear verbatim in the kernel module or in
     the resource-manager blob.
  5. The build stamps in the resource-manager blob's per-chip entries, and
     whether the per-chip images' own build stamp occurs there.

The 470 sources, the kernel module and the resource-manager blob are
proprietary and are not committed; only this script and its output are.

Usage:
    inventory_kepler_firmware_source.py --kernel-src DIR --module FILE \\
        --rm-object FILE [--firmware-dir DIR] [--owner PACKAGE] \\
        [--out evidence/Kepler470FirmwareSource.txt]
"""

import argparse
import hashlib
import pathlib
import re
import subprocess
import sys

# The per-chip images, and the build stamp the two `*_data` images carry.
IMAGE_NAMES = (
    "fecs_data.bin",
    "fecs_inst.bin",
    "gpccs_data.bin",
    "gpccs_inst.bin",
    "sw_bundle_init.bin",
    "sw_ctx.bin",
    "sw_method_init.bin",
    "sw_nonctx.bin",
)

# A firmware path the kernel module would ask the Linux loader for: under
# "nvidia/", ending in one of the file names the loader serves.  The module
# also carries hundreds of "nvidia/capabilities/..." sysfs paths, which are
# not firmware and are excluded by requiring a firmware file extension.
FIRMWARE_PATH_RE = re.compile(
    rb"nvidia/[A-Za-z0-9_./+-]{1,80}\.(?:bin|fw|ucode|zst|xz|gsp)"
)

# The resource-manager blob's per-chip entries carry a build stamp of the
# form "Jun 28 2019 12:06:24".
STAMP_RE = re.compile(rb"[A-Z][a-z]{2} [ 0-3][0-9] 20[0-9]{2}( [0-9]{2}:[0-9]{2}:[0-9]{2})?")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return pathlib.Path(path).read_bytes()


def package_owner(path):
    """The distribution package that owns `path`, or None when unknown."""
    try:
        result = subprocess.run(
            ["dpkg", "-S", str(path)], capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.split(":", 1)[0].strip()


def module_firmware_paths(module):
    """Every distinct firmware-looking path string in the kernel module."""
    found = set()
    for match in FIRMWARE_PATH_RE.finditer(module):
        found.add(match.group().decode("ascii", "replace"))
    return sorted(found)


def source_request_firmware(kernel_src):
    """The `request_firmware` call sites and the firmware types served."""
    kernel_src = pathlib.Path(kernel_src)
    calls, served = [], []
    for path in sorted(kernel_src.rglob("*.c")):
        text = path.read_text(errors="replace")
        for number, line in enumerate(text.splitlines(), start=1):
            if "request_firmware" in line:
                calls.append(f"{path.relative_to(kernel_src)}:{number}: {line.strip()}")
            if "NV_FIRMWARE_" in line and ("FILENAME" in line or "return" in line):
                served.append(f"{path.relative_to(kernel_src)}:{number}: {line.strip()}")
    return calls, served


def contains(haystack, needle):
    return haystack.find(needle) >= 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kernel-src", required=True,
                        help="the extracted 470 kernel source tree")
    parser.add_argument("--module", required=True, help="the built 470 nvidia.ko")
    parser.add_argument("--rm-object", required=True,
                        help="the 470 nv-kernel.o_binary")
    parser.add_argument("--firmware-dir", default="/lib/firmware/nvidia/gk20a")
    parser.add_argument("--owner", default=None,
                        help="the package that provides the firmware directory, "
                             "when it cannot be queried on this host")
    parser.add_argument("--out", default="evidence/Kepler470FirmwareSource.txt")
    args = parser.parse_args(argv)

    module = read(args.module)
    rm_object = read(args.rm_object)
    firmware_dir = pathlib.Path(args.firmware_dir)

    out = []
    out.append("Kepler per-chip firmware: where it comes from and who provides it")
    out.append("")
    out.append(f"module:    {args.module}")
    out.append(f"  size:    {len(module)}")
    out.append(f"  sha256:  {sha256(module)}")
    out.append(f"rm object: {args.rm_object}")
    out.append(f"  size:    {len(rm_object)}")
    out.append(f"  sha256:  {sha256(rm_object)}")
    out.append("")

    out.append("=== 1. who provides the per-chip firmware directory ===")
    if firmware_dir.is_dir():
        owner = args.owner or package_owner(firmware_dir)
        out.append(f"directory: {firmware_dir}")
        out.append(f"owner:     {owner or '(unknown: dpkg did not answer)'}")
        for name in sorted(p.name for p in firmware_dir.iterdir() if p.is_file()):
            out.append(f"  {name}")
    else:
        out.append(f"directory: {firmware_dir} (not present on this host)")
    out.append("")

    out.append("=== 2. firmware path strings in the built kernel module ===")
    for path in module_firmware_paths(module):
        out.append(f"  {path}")
    out.append("")

    out.append("=== 3. request_firmware call sites in NVIDIA's 470 source ===")
    calls, served = source_request_firmware(args.kernel_src)
    for line in calls:
        out.append(f"  {line}")
    out.append("  firmware types served by nv_firmware_path:")
    for line in served:
        out.append(f"    {line}")
    out.append("")

    out.append("=== 4. are the per-chip images in the module or the RM blob? ===")
    images = {}
    for name in IMAGE_NAMES:
        path = firmware_dir / name
        if path.is_file():
            images[name] = path.read_bytes()
    if not images:
        out.append("  (no decompressed images available; run against a host that has them)")
    for name, data in sorted(images.items()):
        in_module = contains(module, data[:64]) or contains(module, data)
        in_rm = contains(rm_object, data[:64]) or contains(rm_object, data)
        out.append(f"  {name}: {len(data)} bytes, in module={in_module}, in RM blob={in_rm}")
    out.append("")

    out.append("=== 5. build stamps in the RM blob ===")
    stamps = sorted({m.group().decode("ascii", "replace") for m in STAMP_RE.finditer(rm_object)})
    for stamp in stamps:
        out.append(f"  {stamp}")
    image_stamps = set()
    for data in images.values():
        for match in STAMP_RE.finditer(data):
            image_stamps.add(match.group().decode("ascii", "replace"))
    for stamp in sorted(image_stamps):
        present = contains(rm_object, stamp.encode("ascii"))
        out.append(f"  per-chip image stamp {stamp!r} occurs in the RM blob: {present}")
    out.append("")

    destination = pathlib.Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(out) + "\n")
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
