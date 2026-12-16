#!/usr/bin/env python3
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from emulated_qemu import qemu_command
from guest_results import validate_guest_results


def _decode_stream(chunk):
    if chunk is None:
        return ""
    if isinstance(chunk, bytes):
        return chunk.decode(errors="replace")
    return str(chunk)


def _parse_ram_mb(raw):
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise SystemExit(f"invalid NV_RS_VM_RAM_MB={raw!r}: positive integer expected") from None
    if value <= 0:
        raise SystemExit(f"invalid NV_RS_VM_RAM_MB={raw!r}: positive integer expected")
    return str(value)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--iommu", action="store_true")
    options = parser.parse_args(argv)
    R = Path(__file__).resolve().parents[2]
    O = R / "target/vm"
    try:
        lock = (O / ".build.lock").open("rb")
    except FileNotFoundError:
        return run_guest(R, O, options)  # Standalone or missing artifacts.
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return run_guest(R, O, options, build_busy=True)
        return run_guest(R, O, options)


def run_guest(R, O, options, build_busy=False):
    initrd = O / "initramfs.cpio.gz"
    kernel = O / "vmlinuz"
    edu_kernel = O / "edu-vmlinuz"
    try:
        dedicated = initrd.samefile(O / "edu-initramfs.cpio.gz")
    except FileNotFoundError:
        # Older output directories could contain only the dedicated kernel or only the shared one.
        dedicated = not os.path.lexists(kernel) and os.path.lexists(edu_kernel)
    if dedicated:
        kernel = edu_kernel
    ram_mb = _parse_ram_mb(os.environ.get("NV_RS_VM_RAM_MB", "1024"))
    args = qemu_command() + [
        "-m", ram_mb,
        "-smp", "2",
        "-nodefaults",
        "-display", "none",
        "-serial", "stdio",
        "-monitor", "none",
        "-no-reboot",
        "-nic", "none",
        "-device", "edu,addr=01.0,dma_mask=4294967295",
        "-kernel", str(kernel),
        "-initrd", str(initrd),
        "-append", "console=ttyS0 rdinit=/init panic=-1 nokaslr ignore_loglevel printk.devkmsg=on",
    ]
    if options.iommu:
        args[args.index("-append") + 1] += " intel_iommu=on iommu.strict=1"
        args += ["-device", "intel-iommu,intremap=off,caching-mode=on"]
    suffix = "-iommu" if options.iommu else ""
    timeout = False
    stderr = ""
    validation_errors = []
    required_inputs = (kernel, initrd, R / "target/vm-module/nv_rs_edu_test.ko")
    publishing = O / ".edu-publishing"
    if build_busy:
        validation_errors.append("EDU guest artifacts are being built")
    elif publishing.is_file() and initrd.is_file() and publishing.samefile(initrd):
        validation_errors.append("EDU publication was interrupted. Rebuild with tools/vm/build_initramfs.sh")
    if validation_errors:
        required_inputs = ()
    missing = [str(p.relative_to(R)) for p in required_inputs if not p.is_file()]
    if missing or validation_errors:
        out = ""
        code = None
        for rel in missing:
            validation_errors.append(f"missing EDU guest artifact: {rel}")
    else:
        try:
            p = subprocess.run(args, capture_output=True, encoding="utf-8", errors="replace", timeout=90)
            stderr = p.stderr
            out = p.stdout + stderr
            code = p.returncode
        except subprocess.TimeoutExpired as e:
            timeout = True
            out = _decode_stream(e.stdout) + _decode_stream(e.stderr)
            code = None
        except OSError as e:
            out = ""
            code = None
            validation_errors.append(f"cannot launch EDU guest: {e}")

    reports = R / "reports"
    reports.mkdir(exist_ok=True)
    (reports / f"vm-adapter{suffix}-serial.log").write_text(out, encoding="utf-8")
    results = []
    for match in re.findall(r"NV_RS_VM_PASS ([^\r\n]*)", out):
        try:
            result = json.loads(match)
        except json.JSONDecodeError:
            validation_errors.append("unreadable EDU guest result")
            continue
        if not isinstance(result, dict):
            validation_errors.append("EDU guest result is not a JSON object")
            continue
        results.append(result)
    if code not in (None, 0) and not results:
        detail = stderr.strip()[:1024]
        message = f"EDU guest command exited with status {code} without a valid guest result"
        validation_errors.append(f"{message}: {detail}" if detail else message)
    validation_errors.extend(validate_guest_results(results, out, options.iommu))

    input_hashes = {}
    for artifact in required_inputs:
        relative = str(artifact.relative_to(R))
        try:
            input_hashes[relative] = hashlib.sha256(artifact.read_bytes()).hexdigest()
        except OSError as e:
            validation_errors.append(f"cannot hash EDU guest input {relative}: {e}")

    d = {
        "passed": not timeout and code == 0 and not validation_errors,
        "validation_errors": validation_errors,
        "exit_code": code,
        "timeout": timeout,
        "guest_results": results,
        "command": args,
        "scope": "Real Linux PCI/MMIO/coherent-DMA/IRQ adapters and Rust-backed unpublished GV100-format page tables and coherent instance blocks in QEMU EDU, not NVIDIA hardware or CUDA parity. Production adapter sources use guest-only EDU admission macro.",
        "inputs": input_hashes,
        "specification": "https://www.qemu.org/docs/master/specs/edu.html",
    }
    (reports / f"vm-adapter{suffix}-validation.json").write_text(json.dumps(d, indent=2) + "\n")
    print(json.dumps(d, indent=2))
    return 0 if d["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
