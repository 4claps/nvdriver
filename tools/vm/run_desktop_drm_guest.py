#!/usr/bin/env python3
"""Boot a disposable QEMU/KVM guest running the host Linux kernel, load standalone
nvidia_rs.ko + nvidia_rs_modeset.ko + nvidia_rs_drm.ko (zero stock modules),
execute tools/desktop_drm_smoke.c (bare run: /dev/dri/card0 and /dev/nvidia-rs-modeset),
and verify clean module unload with zero kernel oops/warnings.
"""
from pathlib import Path
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "target" / "vm-desktop"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from emulated_qemu import qemu_command
from run_vfio_guest import stage_busybox  # noqa: E402

PROJECT_MODULES = ("nvidia_rs.ko", "nvidia_rs_modeset.ko", "nvidia_rs_drm.ko")
PROJECT_MODULE_NAMES = {Path(m).stem.replace("-", "_") for m in PROJECT_MODULES}


def normalize_mod_name(name: str) -> str:
    return name.strip().replace("-", "_")


def decompress_ko(src: Path, dst: Path) -> None:
    if src.suffix == ".zst":
        subprocess.run(["zstd", "-dc", str(src)], stdout=dst.open("wb"), check=True)
    elif src.suffix == ".xz":
        subprocess.run(["xz", "-dc", str(src)], stdout=dst.open("wb"), check=True)
    elif src.suffix == ".gz":
        subprocess.run(["gzip", "-dc", str(src)], stdout=dst.open("wb"), check=True)
    else:
        shutil.copy2(src, dst)


def find_kernel_mod(name: str, krel: str | None = None) -> Path | None:
    cmd = ["modinfo"]
    if krel:
        cmd.extend(["-k", krel])
    cmd.extend(["-n", name])
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return None
    out = p.stdout.strip()
    if not out or out == "(builtin)":
        return None
    path = Path(out)
    return path if path.is_file() else None


def query_mod_depends(target: str | Path, krel: str | None = None) -> list[str]:
    cmd = ["modinfo"]
    if krel and not isinstance(target, Path):
        cmd.extend(["-k", krel])
    cmd.extend(["-F", "depends", str(target)])
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return []
    deps: list[str] = []
    for line in p.stdout.splitlines():
        for tok in line.split(","):
            tok = normalize_mod_name(tok)
            if tok:
                deps.append(tok)
    return deps


def resolve_kernel_dep_closure(krel: str, project_ko_paths: list[Path]) -> list[tuple[str, Path]]:
    """Resolve the host kernel's modular dependency closure in topological load order."""
    ordered: list[tuple[str, Path]] = []
    visited: set[str] = set()
    visiting: set[str] = set()

    def visit(mod_name: str) -> None:
        norm = normalize_mod_name(mod_name)
        if not norm or norm in PROJECT_MODULE_NAMES or norm in visited or norm in visiting:
            return
        mod_path = find_kernel_mod(norm, krel)
        if mod_path is None:
            visited.add(norm)
            return
        visiting.add(norm)
        for dep in query_mod_depends(mod_path):
            visit(dep)
        visiting.remove(norm)
        visited.add(norm)
        ordered.append((norm, mod_path))

    # First collect dependencies of project modules (excluding ttm/drm_ttm_helper so
    # all prerequisites are resolved cleanly, then ensure ttm and drm_ttm_helper follow).
    root_deps: list[str] = []
    for ko_path in project_ko_paths:
        for dep in query_mod_depends(ko_path):
            if dep not in PROJECT_MODULE_NAMES and dep not in ("ttm", "drm_ttm_helper"):
                root_deps.append(dep)
    root_deps.extend(["ttm", "drm_ttm_helper"])
    for dep in root_deps:
        visit(dep)
    return ordered


def guest_console_text(serial: str) -> str:
    # printk can insert a full timestamped line into a userspace write to ttyS0.
    return re.sub(r"\[ *[0-9]+\.[0-9]+\] [^\n]*\n", "", serial)


def validate_desktop_serial(serial: str) -> list[str]:
    errors = []
    guest_text = guest_console_text(serial)
    for marker in (
        "NV_RS_DESKTOP_VM_START",
        "NV_RS_DESKTOP_MODULES_LOADED",
        "NV_RS_DESKTOP_SMOKE_OK",
        "NV_RS_DESKTOP_CLEAN_UNLOAD",
    ):
        if marker not in serial and marker not in guest_text:
            errors.append(f"missing marker: {marker}")
    for bad in (
        "BUG:", "Oops:", "WARNING: CPU:", "Kernel panic", "checksum is invalid",
        "NV_RS_MOD_FAIL", "NV_RS_DESKTOP_SMOKE_FAIL", "NV_RS_DESKTOP_UNLOAD_FAIL",
        "NV_RS_DESKTOP_POWEROFF_FAIL",
    ):
        if bad in serial or bad in guest_text:
            errors.append(f"found error pattern: {bad}")
    return errors


def write_initramfs(fs: Path, initrd: Path) -> None:
    with (
        initrd.open("wb") as output,
        subprocess.Popen(["find", ".", "-print0"], cwd=fs, stdout=subprocess.PIPE) as find_p,
        subprocess.Popen(
            ["cpio", "--null", "-o", "-H", "newc"],
            cwd=fs,
            stdin=find_p.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as cpio_p,
    ):
        assert find_p.stdout is not None
        find_p.stdout.close()
        subprocess.run(["gzip", "-n", "-1"], stdin=cpio_p.stdout, stdout=output, check=True)

    for writer in (cpio_p, find_p):
        if writer.returncode:
            raise subprocess.CalledProcessError(writer.returncode, writer.args)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--virtual-heads", type=int, choices=range(1, 5), default=1,
                        help="number of virtual DisplayPort outputs to exercise (default 1)")
    virtual_heads = parser.parse_args().virtual_heads
    OUT.mkdir(parents=True, exist_ok=True)
    smoke_src = ROOT / "tools" / "desktop_drm_smoke.c"
    smoke_bin = OUT / "desktop-drm-smoke"
    if not smoke_src.exists():
        print(f"ERROR: missing {smoke_src}", file=sys.stderr)
        return 2

    subprocess.run(
        ["gcc", "-static", "-O2", "-Wall", "-Wextra", "-o", str(smoke_bin), str(smoke_src)],
        check=True,
    )

    krel = os.uname().release
    vmlinuz = OUT / "vmlinuz"
    if os.environ.get("NV_RS_VMLINUZ"):
        shutil.copy2(os.environ["NV_RS_VMLINUZ"], vmlinuz)
    elif Path(f"/usr/lib/modules/{krel}/vmlinuz").is_file():
        shutil.copy2(f"/usr/lib/modules/{krel}/vmlinuz", vmlinuz)
    else:
        subprocess.run(
            ["sudo", "-n", "cat", f"/boot/vmlinuz-{krel}"],
            stdout=vmlinuz.open("wb"),
            check=True,
        )

    for ko in ("nvidia_rs.ko", "nvidia_rs_modeset.ko", "nvidia_rs_drm.ko"):
        if not (ROOT / "kernel-open" / ko).exists():
            print(f"ERROR: missing kernel-open/{ko}; run 'make modules' first", file=sys.stderr)
            return 2

    with tempfile.TemporaryDirectory(prefix="nvrs-desktop-initramfs-") as tmp:
        fs = Path(tmp)
        for d in ("bin", "dev", "proc", "sys", "tmp", "mods"):
            (fs / d).mkdir(parents=True, exist_ok=True)
        stage_busybox(fs)
        shutil.copy2(smoke_bin, fs / "desktop-drm-smoke")

        project_ko_paths = [ROOT / "kernel-open" / ko for ko in PROJECT_MODULES]
        load_deps: list[str] = []
        for dep_name, dep_path in resolve_kernel_dep_closure(krel, project_ko_paths):
            decompress_ko(dep_path, fs / "mods" / f"{dep_name}.ko")
            load_deps.append(f"/mods/{dep_name}.ko")

        for ko in PROJECT_MODULES:
            shutil.copy2(ROOT / "kernel-open" / ko, fs / "mods" / ko)

        dep_lines = "\n".join(f"insmod {d} || echo NV_RS_DEP_FAIL {d}" for d in load_deps)
        init_script = f"""#!/bin/busybox sh
/bin/busybox --install -s /bin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
shutdown_guest() {{
    sync
    # Some BusyBox builds omit poweroff. SysRq can return before the kernel
    # shuts down, so keep PID 1 alive and report a request that never completes.
    if poweroff -f 2>/dev/null || echo o > /proc/sysrq-trigger; then
        sleep 10
    fi
    echo NV_RS_DESKTOP_POWEROFF_FAIL
    exit 1
}}
echo NV_RS_DESKTOP_VM_START
{dep_lines}
insmod /mods/nvidia_rs.ko pci_target="" || {{ echo NV_RS_MOD_FAIL nvidia_rs; shutdown_guest; }}
insmod /mods/nvidia_rs_modeset.ko virtual_display=1 virtual_heads={virtual_heads} || {{ echo NV_RS_MOD_FAIL nvidia_rs_modeset; shutdown_guest; }}
insmod /mods/nvidia_rs_drm.ko modeset=1 compat_drm_name=1 || {{ echo NV_RS_MOD_FAIL nvidia_rs_drm; shutdown_guest; }}
echo NV_RS_DESKTOP_MODULES_LOADED
ls -la /dev/dri /dev/nvidia-rs-modeset 2>&1 || true
# a bare run: only it has the live NVKMS part (a named node is checked over DRM only); same nodes by default
if /desktop-drm-smoke > /tmp/smoke.json; then
    echo "NV_RS_DESKTOP_JSON $(cat /tmp/smoke.json)"
    echo NV_RS_DESKTOP_SMOKE_OK
else
    smoke_rc=$?
    echo "NV_RS_DESKTOP_JSON $(cat /tmp/smoke.json)"
    echo NV_RS_DESKTOP_SMOKE_FAIL exit=$smoke_rc
fi
# The smoke binary needs just one usable route. Check the other virtual
# outputs too, after DRM has probed the connector modes.
for output in /sys/class/drm/card0-*; do
    [ -f "$output/status" ] || continue
    read -r state < "$output/status" || state=unknown
    read -r mode < "$output/modes" || mode=none
    echo "NV_RS_DESKTOP_OUTPUT ${{output##*/}} $state $mode"
done
if rmmod nvidia_rs_drm && rmmod nvidia_rs_modeset && rmmod nvidia_rs; then
    echo NV_RS_DESKTOP_CLEAN_UNLOAD
else
    echo NV_RS_DESKTOP_UNLOAD_FAIL
fi
shutdown_guest
"""
        init_path = fs / "init"
        init_path.write_text(init_script)
        init_path.chmod(0o755)

        initrd = OUT / "initramfs.cpio.gz"
        write_initramfs(fs, initrd)

    args = qemu_command() + [
        "-m", "1024",
        "-smp", "2",
        "-nodefaults",
        "-display", "none",
        "-serial", "stdio",
        "-monitor", "none",
        "-no-reboot",
        "-nic", "none",
        "-kernel", str(vmlinuz),
        "-initrd", str(OUT / "initramfs.cpio.gz"),
        "-append", "console=ttyS0 rdinit=/init panic=-1 nokaslr ignore_loglevel",
    ]

    errors: list[str] = []
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=90)
        out = (p.stdout or "") + (p.stderr or "")
        exit_code = p.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        stderr = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        out = stdout + stderr
        exit_code = 124
        errors.append(f"guest timed out after {exc.timeout}s")

    log_path = ROOT / "reports" / "vm-desktop-drm-serial.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(out)
    errors.extend(validate_desktop_serial(out))

    smoke_json = read_smoke_result(out, errors, expected_heads=virtual_heads)

    report = {
        "passed": not errors and exit_code == 0 and smoke_json is not None and smoke_json["passed"],
        "errors": errors,
        "exit_code": exit_code,
        "smoke_result": smoke_json,
    }
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


def read_smoke_result(
    serial: str, errors: list[str], expected_heads: int | None = None,
) -> dict | None:
    prefix = "NV_RS_DESKTOP_JSON "
    lines = [line.strip() for line in guest_console_text(serial).splitlines()]
    payloads = [line[len(prefix):] for line in lines if line.startswith(prefix)]
    if len(payloads) != 1:
        errors.append(f"expected exactly one desktop smoke result, found {len(payloads)}")
        return None
    try:
        result = json.loads(payloads[0])
    except json.JSONDecodeError:
        errors.append("invalid desktop smoke JSON")
        return None
    if not isinstance(result, dict) or type(result.get("passed")) is not bool:
        errors.append("desktop smoke result must contain a boolean passed field")
        return None
    if expected_heads is not None:
        counts = result.get("counts")
        for resource in ("crtcs", "encoders", "connectors"):
            actual = counts.get(resource) if isinstance(counts, dict) else None
            if type(actual) is not int or actual != expected_heads:
                errors.append(f"expected {expected_heads} {resource}, got {actual}")
        outputs = set()
        for line in lines:
            if not line.startswith("NV_RS_DESKTOP_OUTPUT "):
                continue
            fields = line.split(maxsplit=3)
            if len(fields) != 4 or not fields[1].startswith("card0-"):
                errors.append(f"invalid virtual output record: {line}")
                continue
            _, connector, state, mode = fields
            if connector in outputs:
                errors.append(f"duplicate virtual output: {connector}")
            outputs.add(connector)
            if state != "connected" or mode == "none":
                errors.append(f"{connector}: expected a connected output with modes, got {state} {mode}")
        if len(outputs) != expected_heads:
            errors.append(f"expected {expected_heads} virtual outputs, got {len(outputs)}")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
