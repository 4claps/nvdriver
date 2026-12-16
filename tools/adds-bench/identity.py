# SPDX-License-Identifier: MIT
"""Physical target attribution, without changing driver bindings."""
import re
from pathlib import Path

BDF = re.compile(r"([0-9a-f]{4}|[0-9a-f]{8}):([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])", re.I)


def normalize_bdf(value):
    match = BDF.fullmatch(value.strip())
    if not match or int(match[1], 16) > 0xffff or int(match[3],16) > 31:
        raise ValueError("invalid PCI BDF")
    return f"{int(match[1],16):04x}:{match[2].lower()}:{match[3].lower()}.{match[4]}"


def binding(bdf, root=Path("/sys/bus/pci/devices")):
    device = root / normalize_bdf(bdf)
    driver = (device / "driver").resolve(strict=True).name
    return {"pci_bdf": normalize_bdf(bdf), "pci_driver": driver,
            **{k: (device/k).read_text().strip() for k in ("vendor","device","subsystem_vendor","subsystem_device")}}


def reported_bdf(stderr):
    values = [line.split("=", 1)[1] for line in stderr.splitlines() if line.startswith("pci_bdf=")]
    if len(values) != 1:
        raise ValueError("exactly one physical device attribution required")
    return normalize_bdf(values[0])
