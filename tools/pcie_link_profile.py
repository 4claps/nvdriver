#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Sample PCIe link state without changing it. Run beside a transfer benchmark."""
import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import time

if __package__:
    from .gpu_binding import normalize_bdf
else:
    from gpu_binding import normalize_bdf

BDF = re.compile(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", re.I)
ATTRS = ("current_link_speed", "current_link_width", "max_link_speed", "max_link_width")
# Effective encoded bit rate, before TLP/DLLP overhead, for non-FLIT PCIe.
ENCODING = {2.5: 8 / 10, 5.0: 8 / 10, 8.0: 128 / 130,
            16.0: 128 / 130, 32.0: 128 / 130}


def read_attr(path):
    try:
        return path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None


def encoded_ceiling_gbps(speed, width):
    """Return one-direction GB/s, not a measured DMA throughput prediction."""
    if speed is None or width is None:
        return None
    match = re.fullmatch(r"(\d+(?:\.\d+)?) GT/s(?: PCIe)?", speed)
    if match is None or re.fullmatch(r"[0-9]+", width) is None:
        return None
    rate, lanes = float(match[1]), int(width)
    factor = ENCODING.get(rate)
    if factor is None or lanes not in (1, 2, 4, 8, 12, 16, 32):
        return None
    return rate * lanes * factor / 8


def pci_path(sysfs, bdf):
    if not BDF.fullmatch(bdf):
        raise ValueError("PCI address must be a full domain:bus:device.function")
    root = sysfs / "bus/pci/devices"
    canonical = normalize_bdf(bdf)
    endpoint = (root / canonical).resolve(strict=True)
    if endpoint.name.lower() != canonical:
        raise ValueError("PCI endpoint identity could not be resolved")
    # Only actual PCI ancestors, not arbitrary parent filesystem names.
    return [p for p in (endpoint, *endpoint.parents) if BDF.fullmatch(p.name)]


def sample_link(path):
    values = {name: read_attr(path / name) for name in ATTRS}
    try:
        driver = (path / "driver").readlink().name
    except OSError:
        driver = None
    return {
        "bdf": path.name,
        "vendor": read_attr(path / "vendor"),
        "device": read_attr(path / "device"),
        "class": read_attr(path / "class"),
        "driver": driver,
        **values,
        "current_encoded_ceiling_GBps": encoded_ceiling_gbps(
            values["current_link_speed"], values["current_link_width"]),
        "max_encoded_ceiling_GBps": encoded_ceiling_gbps(
            values["max_link_speed"], values["max_link_width"]),
    }


def profile(bdf, count, interval, sysfs=Path("/sys"), *, clock=time.monotonic,
            sleep=time.sleep, boot_id_path=Path("/proc/sys/kernel/random/boot_id")):
    if count < 1 or not math.isfinite(interval) or interval <= 0:
        raise ValueError("samples and interval must be positive; interval must be finite")
    paths = pci_path(sysfs, bdf)
    # Ephemeral per-boot clock domain, not a persistent host identifier.
    boot_id = read_attr(boot_id_path)
    boot_hash = hashlib.sha256(boot_id.encode("ascii")).hexdigest() if boot_id else None
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t0 = clock()
    samples = []
    for index in range(count):
        if index:
            sleep(max(0.0, t0 + index * interval - clock()))
        # Bracket the non-atomic sysfs reads in the same monotonic clock domain
        # as a cooperating transfer benchmark; do not imply simultaneous reads.
        start = clock()
        links = [sample_link(p) for p in paths]
        end = clock()
        observed = [link["current_encoded_ceiling_GBps"] for link in links]
        known = [rate for rate in observed if rate is not None]
        ceiling = min(known, default=None)
        samples.append({"elapsed_s": start - t0,
                        "monotonic_start_s": start, "monotonic_end_s": end,
                        "known_path_ceiling_GBps": ceiling,
                        "known_ceiling_bdfs": [link["bdf"] for link, rate in zip(links, observed)
                                               if rate is not None and rate == ceiling],
                        "all_path_links_known": len(known) == len(observed),
                        "links": links})
    return {
        "schema": 2, "started_utc": started, "clock": "time.monotonic (same host only)",
        "boot_id_sha256": boot_hash, "endpoint": paths[0].name.lower(),
        "interval_s": interval, "samples": samples,
        "scope": "Read-only sysfs observations; link rates are encoded upper bounds, "
                 "not measured DMA bandwidth. Unknown, inaccessible, or unsupported "
                 "attributes remain null. Idle and loaded samples must be distinguished "
                 "using benchmark timing; sampling can miss link transitions. "
                 "The minimum known path ceiling is an upper bound from observed links, "
                 "not a complete path estimate when any link is unknown. "
                 "known_ceiling_bdfs lists every observation tied at that minimum, endpoint first. "
                 "Use bracketed sample times and the same GPU identity for comparisons.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pci", required=True, help="Full GPU PCI address")
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--interval", type=float, default=0.25, help="Seconds between samples")
    args = parser.parse_args()
    try:
        result = profile(args.pci, args.samples, args.interval)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
