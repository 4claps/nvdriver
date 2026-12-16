#!/usr/bin/env python3
"""Disposable VFIO QEMU/KVM VM runner for testing nvidia_rs.ko on real physical GPUs.

Passes one or more IOMMU-isolated NVIDIA GPUs (default 0000:b3:00.0) into a lightweight
QEMU/KVM VM running the host kernel + 9p mounts of /usr and the repo, loads
kernel-open/nvidia_rs.ko inside the VM, runs a test command (default: cuda-parity-suite),
and powers off the VM.

If nvidia_rs.ko oopses, deadlocks, or panics inside the VM, only the disposable VM exits (~3s);
the host kernel stays 100% untainted and never needs a reboot.

Run `--self-check` for the offline unit test suite (touches no GPU or sysfs).

Trust model: the checkout and its owner are trusted, as for any `sudo python3` run from a checkout.
The guest and other local users are not: the checkout is exported read-only, every run writes only
into its own fresh 0700 directory, and the generated init loads only the module copies this tool staged and hashed
(a guest script may still name the live kernel-open/nvidia_rs.ko, which is digested before and after the run; the
stock arm's drm.ko is read from the host /usr export and the helper modules are not hashed).
Anything only a hostile owner of the checkout can do is out of scope.
"""
from __future__ import annotations

import argparse
import atexit
import fcntl
import fnmatch
import glob
import gzip
import hashlib
import json
import lzma
import math
import os
import re
import secrets
import select
import shlex
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "target/vm-vfio"
FS = OUT / "root"
INITRAMFS = OUT / "initramfs.cpio.gz"

# Only needed when --extra-blk is used; missing (built-in) entries are skipped.
OPTIONAL_KMODS = [
    ("virtio", "kernel/drivers/virtio/virtio.ko"),
    ("virtio_ring", "kernel/drivers/virtio/virtio_ring.ko"),
    ("virtio_pci", "kernel/drivers/virtio/virtio_pci.ko"),
    ("virtio_blk", "kernel/drivers/block/virtio_blk.ko"),
]

KMODS_ORDER = [
    ("netfs", "kernel/fs/netfs/netfs.ko", True),
    ("fscache", "kernel/fs/fscache/fscache.ko", False),  # merged into netfs in Linux 6.8+
    ("9pnet", "kernel/net/9p/9pnet.ko", True),
    ("9pnet_virtio", "kernel/net/9p/9pnet_virtio.ko", True),
    ("9p", "kernel/fs/9p/9p.ko", True),
]

# Stock `nvidia.ko` (580.x) links against the kernel's ECDH helpers for its SPDM/confidential
# computing code (`crypto_ecdh_shared_secret`, `ecc_*`). Distribution kernels such as Ubuntu's
# build them as modules, so the stock arm stages them (when not built in) ahead of nvidia.ko.
STOCK_KMODS = [
    ("ecc", "kernel/crypto/ecc.ko"),
    ("ecdh_generic", "kernel/crypto/ecdh_generic.ko"),
]

def resolve_host_kmod(kbase: Path, rel: str) -> Path | None:
    """Locate a host kernel module whether uncompressed (.ko) or compressed (.ko.zst/.xz/.gz)."""
    for suffix in ("", ".zst", ".xz", ".gz"):
        cand = kbase / f"{rel}{suffix}"
        if cand.exists():
            return cand
    return None


# The guest command used when --cmd is not given: the default parity suite, which loads UVM.
DEFAULT_GUEST_CMD = '/repo/target/hardware-hello/cuda-parity-suite /repo/target/hardware-hello/native_hello.sm70.cubin "$GPU_BDF"'


def stage_kmod(src: Path, dst_dir: Path, mod_name: str, dir_fd: Optional[int] = None, trusted_owner: bool = False) -> Path:
    """Copy or decompress a host kernel module into dst_dir as <mod_name>.ko for busybox insmod.

    The source is opened once with O_NOFOLLOW and checked on that fd; the bytes then come from
    the fd (copied or fed to the decompressor's stdin), so a path swapped after the check is
    never read. With `dir_fd`, `src` is a name relative to that already-open directory. `trusted_owner`
    applies the directory rule to the file itself: owned by root, the effective user or the sudo user, and
    not group/other-writable."""
    dst = dst_dir / f"{mod_name}.ko"
    tools = {".zst": ["zstd", "-d", "-q", "-c"], ".xz": ["xz", "-d", "-c"], ".gz": ["gzip", "-d", "-c"]}
    if src.suffix != ".ko" and src.suffix not in tools:
        raise ValueError(f"Unsupported kernel module compression suffix: {src}")
    try:
        # O_NONBLOCK: opening a FIFO named like a module must not block; the fstat below refuses it.
        fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK, dir_fd=dir_fd)
    except OSError as exc:
        raise ValueError(f"{src}: cannot open module without following links: {exc}") from exc
    with os.fdopen(fd, "rb") as in_f:
        if not stat.S_ISREG(os.fstat(in_f.fileno()).st_mode):
            raise ValueError(f"{src}: module must be a regular file")
        if trusted_owner:
            st = os.fstat(in_f.fileno())
            ok_uids = {0, os.geteuid()} | ({int(os.environ["SUDO_UID"])} if os.environ.get("SUDO_UID", "").isdigit() else set())
            if st.st_uid not in ok_uids or st.st_mode & 0o022:
                raise ValueError(f"{src}: module file is owned by uid {st.st_uid} with mode {st.st_mode & 0o7777:04o}; "
                                 "it must belong to root or the invoking user and not be group/other-writable")
        with dst.open("wb") as out_f:
            if src.suffix == ".ko":
                shutil.copyfileobj(in_f, out_f)
            else:
                subprocess.run(tools[src.suffix], stdin=in_f, stdout=out_f, check=True, timeout=30)
    return dst

def stage_rom(src: str, dst: Path) -> str:
    """Copy the ROM file named by --romfile into the private run directory (one open, checked on the fd, bytes
    read from the fd) and return the SHA-256 of the copy. QEMU is given the copy, never the original path."""
    try:
        fd = os.open(src, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK)
    except OSError as exc:
        raise ValueError(f"--romfile {src}: cannot open ({exc.strerror})") from exc
    with os.fdopen(fd, "rb") as in_f:
        if not stat.S_ISREG(os.fstat(in_f.fileno()).st_mode):
            raise ValueError(f"--romfile {src}: must be a regular file")
        digest = hashlib.sha256()
        with open(os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600), "wb") as out_f:
            for chunk in iter(lambda: in_f.read(1 << 20), b""):
                digest.update(chunk)
                out_f.write(chunk)
    return digest.hexdigest()

def _present(dir_fd: int, name: str) -> bool:
    try:
        os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True

def trusted_dir_problem(path: Path, leaf_strict: bool = False) -> Optional[str]:
    """None when every component of the resolved `path` (itself and each ancestor up to /) belongs to root, the
    effective user or the invoking sudo user and cannot be replaced by anyone else: a group/other-writable
    component is accepted only with the sticky bit. Otherwise the reason."""
    leaf = Path(os.path.realpath(path))
    ok_uids = {0, os.geteuid()}
    if os.environ.get("SUDO_UID", "").isdigit():
        ok_uids.add(int(os.environ["SUDO_UID"]))
    cur = Path(os.path.realpath(path))
    while True:
        try:
            st = os.lstat(cur)
        except OSError as exc:
            return f"{cur}: {exc.strerror}"
        if st.st_uid not in ok_uids:
            return f"{cur} is owned by uid {st.st_uid}"
        if st.st_mode & 0o022 and (leaf_strict and cur == leaf or not st.st_mode & stat.S_ISVTX):
            return f"{cur} is group/other-writable without the sticky bit"
        if cur.parent == cur:
            return None
        cur = cur.parent


def open_trusted_dir(path: Path) -> int:
    """Open the directory `path` once (O_NOFOLLOW on the resolved name) after the ancestry check; the caller
    works through the returned fd, never through the name again. FileNotFoundError when it does not exist."""
    real = Path(os.path.realpath(path))
    fd = os.open(real, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    problem = trusted_dir_problem(real, leaf_strict=True)  # the directory itself must not let others add files
    if not problem:  # the checks above are about the NAME: the directory opened must be the one they looked at
        try:
            a, b = os.fstat(fd), os.lstat(real)
            if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
                problem = "the directory was replaced while it was being checked"
        except OSError as exc:
            problem = f"{real}: {exc.strerror}"
    if problem:
        os.close(fd)
        raise ValueError(f"{path}: not a trusted directory ({problem})")
    return fd


def stage_stock_modules(override: Optional[Path], kver: str, dst_dir: Path,
                        require_uvm: bool = False) -> Dict[str, Any]:
    """The only stock-module path: resolve on the host, copy into `dst_dir`, and let the guest load those bytes.

    The source directory (the override, else dkms then target/stock-580-kmods) is opened once and every
    module is opened relative to that fd with O_NOFOLLOW. nvidia.ko is required. nvidia-uvm.ko is required
    for an automatically selected source and whenever `require_uvm`; an explicitly chosen directory may lack
    it otherwise, and the record then says `uvm_loaded: false`. A missing directory moves on to the next
    default source; any other error opening it is reported, not skipped.
    Returns the report record: source kind, directory, per-module SHA-256 of the staged bytes, version."""
    default = [Path(f"/usr/lib/modules/{kver}/updates/dkms"), ROOT / "target/stock-580-kmods"]
    for d in [override] if override else default:
        try:
            # the checkout and dkms defaults are trusted as the tool itself; a caller-named directory is not
            dfd = open_trusted_dir(d) if override else os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise ValueError(f"{d}: cannot open stock module directory: {exc.strerror}") from exc
        try:
            try:
                found = {name: next((f"{name}.ko{sfx}" for sfx in ("", ".zst", ".xz", ".gz")
                                     if _present(dfd, f"{name}.ko{sfx}")), None)
                         for name in ("nvidia", "nvidia-uvm")}
            except OSError as exc:  # not ENOENT: say which directory, and do not fall through to the next source
                raise ValueError(f"{d}: cannot look up the stock modules: {exc.strerror}") from exc
            if found["nvidia"] is None:
                continue
            if found["nvidia-uvm"] is None and (require_uvm or not override):
                raise ValueError(f"{d}: no nvidia-uvm.ko (or .zst/.xz/.gz); the UVM tests and every automatically "
                                 "selected stock source need it")
            dst_dir.mkdir(parents=True, exist_ok=True)
            mods = {}
            for name, fname in found.items():
                if fname is not None:
                    ko = stage_kmod(Path(fname), dst_dir, name, dir_fd=dfd, trusted_owner=bool(override))
                    mods[ko.name] = file_sha256(str(ko))
        finally:
            os.close(dfd)
        return {"source": "override" if override else "default", "dir": str(d), "modules": mods,
                "uvm_loaded": "nvidia-uvm.ko" in mods,
                "version": module_version(dst_dir / "nvidia.ko")}
    raise ValueError("no stock nvidia.ko the guest can load (--stock-kmods-dir, dkms, target/stock-580-kmods)")

def stage_rust_module(dst_dir: Path, src_dir: Optional[Path] = None) -> Dict[str, str]:
    """Copy kernel-open/nvidia_rs.ko (opened O_NOFOLLOW, regular file) into `dst_dir`; the generated init
    loads only that copy (a guest script may name the live file: it is digested in `ignored_inputs`). A missing module is refused here, before the lock and any unbind. Returns {path, sha256}."""
    src_dir = src_dir or ROOT / "kernel-open"
    try:
        dfd = os.open(src_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError as exc:
        raise ValueError(f"{src_dir}: {exc.strerror}") from exc
    try:
        dst_dir.mkdir(parents=True, exist_ok=True)
        ko = stage_kmod(Path("nvidia_rs.ko"), dst_dir, "nvidia_rs", dir_fd=dfd)
    finally:
        os.close(dfd)
    return {"path": str(src_dir / "nvidia_rs.ko"), "sha256": file_sha256(str(ko))}

def check_clean_unload(out: str, driver: str) -> bool:
    """Verify clean driver teardown for pre-GSP (GV100/Maxwell/Pascal) and GSP-RM GPUs."""
    return evaluate_clean_unload(driver, out)


# The PCI lock fds, set once the lock is taken: every host step that touches the device (unbind/bind
# writes) inherits them, so the lock lasts as long as a step stuck in the kernel does.
HOST_STEP_FDS: List[int] = []
HOST_STEP_KILL_WAIT_S = 5.0


def sh(cmd: str, check: bool = True, timeout: int = 60, binary: bool = False) -> subprocess.CompletedProcess:
    """Run a host shell step with a bounded life: after `timeout` it is killed and waited for a
    bounded time; a step that survives the KILL (stuck in the kernel) raises HostStepStuck with its
    PID while its inherited lock fds keep the PCI lock held."""
    proc = subprocess.Popen(cmd, shell=True, text=not binary, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            pass_fds=tuple(HOST_STEP_FDS), start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # the shell forks its commands: kill the whole group
        except OSError:
            proc.kill()
        try:
            proc.communicate(timeout=HOST_STEP_KILL_WAIT_S)
        except subprocess.TimeoutExpired:
            raise HostStepStuck(proc.pid, cmd, group_members(proc.pid)) from exc
        raise
    res = subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    if check:
        res.check_returncode()
    return res


def _as_text(data) -> str:
    """Host-step output as text; foreign bytes (process or file names) are replaced, never raised on."""
    return data.decode("utf-8", errors="replace") if isinstance(data, bytes) else (data or "")


def pci_slot_prefix(bdf: str) -> str:
    """Returns `domain:bus:slot` (dropping `.func`), e.g. `0000:01:00.0` -> `0000:01:00`."""
    return bdf.rsplit(".", 1)[0]


# PCI class code for a PCI-to-PCI bridge (base class 0x06, sub-class 0x04), top 16 bits of
# the 24-bit class code sysfs exposes as e.g. "0x060400".
PCI_CLASS_BRIDGE_PCI_TO_PCI = 0x0604


def pci_class(bdf: str, sys_root: Path = Path("/sys")) -> int | None:
    """24-bit PCI class code for `bdf` (e.g. `0x060400` for a PCI-to-PCI bridge), or None
    if it cannot be read.

    `sys_root` is injectable so the lookup can be tested against a synthetic sysfs tree."""
    path = sys_root / "bus/pci/devices" / bdf / "class"
    try:
        return int(path.read_text().strip(), 16)
    except (OSError, ValueError):
        return None


_BDF_RE = re.compile(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]")


def parent_bdf(bdf: str, sys_root: Path = Path("/sys")) -> str | None:
    """BDF of `bdf`'s upstream bridge/root port, resolved from the sysfs device-tree
    symlink (`/sys/bus/pci/devices/<bdf>` -> `.../devices/pci.../<parent>/<bdf>`), or None
    if the link is missing or its parent directory name isn't a BDF (e.g. a PCI root bus).

    `sys_root` is injectable so the lookup can be tested against a synthetic sysfs tree."""
    link = sys_root / "bus/pci/devices" / bdf
    try:
        resolved = link.resolve(strict=True)
    except OSError:
        return None
    parent_name = resolved.parent.name
    return parent_name if _BDF_RE.fullmatch(parent_name) else None


def bridge_driver_ok(bdf: str, sys_root: Path = Path("/sys")) -> bool:
    """True if `bdf` (an accepted-upstream-bridge candidate) is unbound or bound to
    `pcieport`, read directly via `os.readlink()` on its own driver symlink -- never
    inferred. `FileNotFoundError` (no `driver` symlink at all) means unbound: True. Any
    other `OSError` reading the link fails closed: False. Otherwise the last path
    component of the link's target is compared to `pcieport`.

    `ensure_vfio_bound()` never rebinds the accepted bridge, so `pcieport`'s own
    `driver_managed_dma = true` (the kernel-side exemption documented in this PR's
    description) is what keeps a VFIO ownership claim from blocking on it -- a different
    driver gives no such guarantee.

    `sys_root` is injectable so the lookup can be tested against a synthetic sysfs tree."""
    link = sys_root / "bus/pci/devices" / bdf / "driver"
    try:
        target = os.readlink(link)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return os.path.basename(target) == "pcieport"


def bindable_members(bdf: str, members: Sequence[str]) -> List[str]:
    """The members of an already-`validate_iommu_group`-checked group that should be
    bound to `vfio-pci`: those sharing `bdf`'s own `domain:bus:slot`. Never includes an
    accepted upstream bridge on a different slot -- passthrough only needs the GPU's own
    slot; the bridge stays on its own driver (normally `pcieport`).
    """
    slot = pci_slot_prefix(bdf)
    return [m for m in members if pci_slot_prefix(m) == slot]


def validate_iommu_group(bdf: str, members: Sequence[str], *, sys_root: Path = Path("/sys")) -> List[str]:
    """Validates an IOMMU group for VFIO passthrough.

    Accepts a single-device group (`[bdf]`), a consumer multifunction GPU group where
    every member shares the exact same `domain:bus:slot` prefix (e.g., `.0` GPU + `.1`
    HDA audio + `.2` USB-C + `.3` UCSI), or either of those plus `bdf`'s own upstream
    PCI-to-PCI bridge (class `0x0604`, verified via sysfs to be `bdf`'s actual parent
    device, not merely some other bridge sharing the group, and currently unbound or
    bound to `pcieport` -- see `bridge_driver_ok()`) -- the root port a desktop/laptop
    chipset commonly places in the same IOMMU group as the GPU behind it. Rejects any
    group containing a device on an unrelated slot that is not that specific, safely-owned
    bridge.
    """
    ordered = sorted(set(members))
    if bdf not in ordered:
        raise RuntimeError(f"{bdf} not present in IOMMU group members: {ordered}")
    slot = pci_slot_prefix(bdf)
    foreign = [m for m in ordered if pci_slot_prefix(m) != slot]
    upstream = parent_bdf(bdf, sys_root=sys_root)
    bad_foreign = [
        m for m in foreign
        if not (
            m == upstream
            and (pci_class(m, sys_root=sys_root) or 0) >> 8 == PCI_CLASS_BRIDGE_PCI_TO_PCI
            and bridge_driver_ok(m, sys_root=sys_root)
        )
    ]
    if bad_foreign:
        raise RuntimeError(
            f"{bdf} IOMMU group is not isolated (unrelated devices: {bad_foreign}, all: {ordered})"
        )
    return ordered


def find_nvidia_dev_holders(proc_root: Path = Path("/proc")) -> List[Tuple[int, str, str]]:
    """Returns `[(pid, comm, target_path), ...]` for processes holding `/dev/nvidia*` open.

    Scans both `/proc/<pid>/fd` and live worker threads under `/proc/<pid>/task/<tid>/fd`
    so an exited thread-group leader (e.g. `pthread_exit()`) or unshared worker FD table
    cannot hide an active `/dev/nvidia*` holder. Fails closed (raises `RuntimeError`) if
    `/proc`, `task/`, or any readable thread's `fd/` directory cannot be inspected (e.g.
    `PermissionError` when running unprivileged), while tolerating transient
    `FileNotFoundError` / `ProcessLookupError` from fully departed processes or threads.
    """
    holders: List[Tuple[int, str, str]] = []
    if not proc_root.is_dir():
        raise RuntimeError(
            f"Cannot scan {proc_root} for active /dev/nvidia* holders (not a directory)"
        )
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        fd_dirs: List[Path] = [entry / "fd"]
        task_dir = entry / "task"
        try:
            task_entries = list(task_dir.iterdir())
        except (FileNotFoundError, ProcessLookupError):
            task_entries = []
        except OSError as exc:
            raise RuntimeError(
                f"Incomplete /dev/nvidia* holder scan: cannot inspect {task_dir} ({exc}). "
                "Re-run with sufficient privileges (e.g. sudo) or pass --force-unbind at your own risk."
            ) from exc
        for tid_entry in task_entries:
            if tid_entry.name.isdigit() and tid_entry.name != entry.name:
                fd_dirs.append(tid_entry / "fd")

        comm = ""
        found = False
        for fd_dir in fd_dirs:
            try:
                fds = list(fd_dir.iterdir())
            except (FileNotFoundError, ProcessLookupError):
                continue
            except OSError as exc:
                raise RuntimeError(
                    f"Incomplete /dev/nvidia* holder scan: cannot inspect {fd_dir} ({exc}). "
                    "Re-run with sufficient privileges (e.g. sudo) or pass --force-unbind at your own risk."
                ) from exc
            for fd in fds:
                try:
                    target = os.readlink(fd)
                except (FileNotFoundError, ProcessLookupError):
                    continue
                except OSError as exc:
                    raise RuntimeError(
                        f"Incomplete /dev/nvidia* holder scan: cannot readlink {fd} ({exc}). "
                        "Re-run with sufficient privileges (e.g. sudo) or pass --force-unbind at your own risk."
                    ) from exc
                if target.startswith("/dev/nvidia"):
                    if not comm:
                        try:
                            comm = (entry / "comm").read_text(errors="replace").strip()  # any byte may be in a name
                        except OSError:
                            comm = "?"
                    holders.append((pid, comm, target))
                    found = True
                    break
            if found:
                break
    return holders


def target_gpu_dev_nodes(
    bdf: str,
    dev_root: Path = Path("/dev"),
    proc_root: Path = Path("/proc"),
    sys_root: Path = Path("/sys"),
) -> list[str]:
    """Resolve device nodes belonging to the target GPU `bdf`.

    Resolves the GPU's exact `/dev/nvidia<minor>` from `/proc/driver/nvidia/gpus/<bdf>/information`
    and its DRM nodes from `/sys/bus/pci/devices/<bdf>/drm` and `/dev/dri/by-path/pci-<bdf>-*`,
    avoiding false rejections when another GPU on a multi-GPU host is busy. Shared control nodes
    (`/dev/nvidiactl`, `/dev/nvidia-modeset`, `/dev/nvidia-uvm*`) are included only when `bdf` is
    the sole NVIDIA GPU under `/proc/driver/nvidia/gpus` (e.g. an Optimus laptop).
    """
    nodes: list[str] = []
    seen: set[str] = set()

    def add_node(path: Path) -> None:
        if not (path.is_char_device() or path.is_file()):
            return
        resolved = str(path.resolve())
        if resolved not in seen:
            seen.add(resolved)
            nodes.append(resolved)

    gpus_dir = proc_root / "driver/nvidia/gpus"
    gpu_dirs = sorted(p for p in gpus_dir.iterdir() if p.is_dir()) if gpus_dir.exists() else []
    target_info: Path | None = None
    for gd in gpu_dirs:
        if gd.name.lower() == bdf.lower():
            candidate = gd / "information"
            if candidate.is_file():
                target_info = candidate
            break

    minor_found = False
    if target_info is not None:
        m = re.search(r"^\s*Device Minor:\s*(\d+)\s*$", target_info.read_text(errors="replace"), re.M)
        if m:
            minor_found = True
            add_node(dev_root / f"nvidia{m.group(1)}")

    # Target GPU's DRM card/render nodes from sysfs and /dev/dri/by-path.
    sys_drm = sys_root / "bus/pci/devices" / bdf / "drm"
    if sys_drm.exists():
        for entry in sorted(sys_drm.iterdir()):
            if entry.name.startswith(("card", "renderD")):
                add_node(dev_root / "dri" / entry.name)
    by_path = dev_root / "dri/by-path"
    if by_path.exists():
        for p in sorted(by_path.glob(f"pci-{bdf}-*")):
            add_node(p)

    # Include shared NVIDIA control/modeset nodes only when this is the sole NVIDIA GPU
    # (on multi-GPU hosts, another GPU's client legitimately holds /dev/nvidiactl).
    if len(gpu_dirs) == 1 and target_info is not None:
        for shared in ("nvidiactl", "nvidia-modeset", "nvidia-uvm", "nvidia-uvm-tools"):
            add_node(dev_root / shared)
    elif not minor_found and not gpu_dirs and dev_root.exists():
        # Procfs unavailable: fall back conservatively to all nvidia* nodes if no minor was resolved.
        for p in sorted(dev_root.glob("nvidia*")):
            add_node(p)

    return nodes


def check_no_active_gpu_clients(
    bdf: str,
    dev_root: Path = Path("/dev"),
    proc_root: Path = Path("/proc"),
    sys_root: Path = Path("/sys"),
) -> None:
    """Refuse to unbind a GPU from stock nvidia while host clients hold its device nodes.

    Stock nvidia.ko's nv_pci_remove() waits indefinitely while nvl->usage_count != 0.
    Checking the target GPU's resolved `/dev/nvidia<minor>` and DRI nodes prevents hanging
    unbind without blocking on clients attached to a different GPU on multi-GPU hosts.
    """
    nodes = target_gpu_dev_nodes(bdf, dev_root=dev_root, proc_root=proc_root, sys_root=sys_root)
    if not nodes:
        return
    # The live path runs as root (root_refusal), so fuser sees every process.
    clean_rc = 1
    try:
        # sh() is the bounded host step: a fuser stuck in the kernel raises HostStepStuck, not a hang.
        # binary: fuser prints foreign process names; strict decoding would raise UnicodeDecodeError.
        res = sh(shlex.join(["fuser", "-v", *nodes]), check=False, timeout=15, binary=True)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"cannot verify active clients before unbinding {bdf}: {exc}") from exc
    except OSError as exc:
        raise RuntimeError(f"cannot verify active clients before unbinding {bdf}: {exc}") from exc
    if res.returncode == 0:
        detail = (_as_text(res.stdout) + _as_text(res.stderr)).strip()
        raise RuntimeError(
            f"refusing to unbind {bdf} from stock nvidia while processes hold GPU nodes:\n{detail}"
        )
    detail = (_as_text(res.stdout) + _as_text(res.stderr)).strip()
    # psmisc 23.7 (checked): no holder = exit 1 and no output; a missing path = exit 1 and an error on stderr.
    # Exit 1 with any text is an unknown scan, never "no holders".
    if res.returncode != clean_rc or detail:
        raise RuntimeError(
            f"cannot guarantee complete GPU client visibility before unbinding {bdf} "
            f"(exit code {res.returncode}): {detail}"
        )


def bound_driver(bdf: str, sys_root: Path = Path("/sys")) -> str | None:
    """Name of the driver currently bound to `bdf`, or None when the device is unbound.

    `sys_root` is injectable so the lookup can be tested against a synthetic sysfs tree."""
    link = sys_root / "bus/pci/devices" / bdf / "driver"
    if not link.exists():
        return None
    return link.resolve().name


def _read_sysfs_hex(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip().lower()
    except OSError as exc:
        raise RuntimeError(f"cannot read PCI sysfs attribute {path}: {exc}") from exc


def validate_nvidia_gpu_device(
    bdf: str,
    bindable: Sequence[str] | None = None,
    *,
    sys_root: Path = Path("/sys"),
) -> None:
    """Refuse to touch any PCI device that is not an NVIDIA display/compute GPU.

    Verifies `bdf` has `vendor == 0x10de` and PCI `class` in `0x03xxxx` (VGA/3D/Display),
    and when `bindable` is provided verifies every same-slot device to be bound also
    belongs to NVIDIA (`vendor == 0x10de`, e.g. GPU HDA audio / USB-C). Fails closed
    before any driver unbind so a wrong BDF (such as an NVMe boot drive or NIC) can never
    be detached from the host.
    """
    dev_dir = sys_root / "bus/pci/devices" / bdf
    if not dev_dir.exists():
        raise RuntimeError(f"refusing to bind {bdf} to vfio-pci: PCI device does not exist")
    vendor = _read_sysfs_hex(dev_dir / "vendor")
    pci_class = _read_sysfs_hex(dev_dir / "class")
    if vendor != "0x10de" or not pci_class.startswith("0x03"):
        raise RuntimeError(
            f"refusing to bind {bdf} to vfio-pci: not an NVIDIA display/compute GPU "
            f"(vendor={vendor}, class={pci_class}; expected vendor=0x10de, class=0x03xxxx)"
        )
    if bindable is not None:
        for dev in bindable:
            m_dir = sys_root / "bus/pci/devices" / dev
            m_vendor = _read_sysfs_hex(m_dir / "vendor")
            if m_vendor != "0x10de":
                m_class = _read_sysfs_hex(m_dir / "class") if (m_dir / "class").exists() else "?"
                raise RuntimeError(
                    f"refusing to bind {dev} (IOMMU group sibling of {bdf}) to vfio-pci: "
                    f"non-NVIDIA device (vendor={m_vendor}, class={m_class})"
                )


def check_no_gpu_framebuffer(bdf: str, *, sys_root: Path = Path("/sys")) -> None:
    """Refuse a host framebuffer, which fuser cannot identify as a GPU client."""
    graphics = sys_root / "class/graphics"
    try:
        frames = list(graphics.iterdir())
    except FileNotFoundError:
        return  # A kernel without framebuffer support has no graphics class.
    except OSError as exc:
        raise RuntimeError(f"cannot inspect host framebuffers: {exc}") from exc
    try:
        gpu = (sys_root / "bus/pci/devices" / bdf).resolve(strict=True)
        for fb in frames:
            if not re.fullmatch(r"fb\d+", fb.name):
                continue
            device = fb / "device"
            if not device.is_symlink():
                continue  # Virtual framebuffers need not have a PCI device link.
            if device.resolve(strict=True) == gpu:
                raise RuntimeError(
                    f"refusing to unbind {bdf}: host framebuffer {fb.name} belongs to the GPU; "
                    "release the host display through a verified recovery procedure first"
                )
    except OSError as exc:
        raise RuntimeError(f"cannot resolve framebuffer or GPU device: {exc}") from exc


def validate_vfio_targets(
    bdfs: Sequence[str],
    *,
    force_unbind: bool = False,
    sys_root: Path = Path("/sys"),
    audio_bdfs: dict[str, str] | None = None,
) -> list[list[str]]:
    """Validate every requested GPU and its IOMMU group before mutating any driver binding.

    Returns the list of bindable same-slot device lists (one per BDF) only after all
    requested BDFs (and any separately grouped `--pass-audio` `.1` siblings) pass NVIDIA
    device/class, IOMMU group, sibling-vendor, and active-client checks, so a later invalid
    target never leaves an earlier GPU detached from its host driver.
    """
    plans: list[list[str]] = []
    for bdf in bdfs:
        # Hard safety guard: verify target is an NVIDIA GPU before inspecting or touching sysfs.
        validate_nvidia_gpu_device(bdf, sys_root=sys_root)

        iommu_dir = sys_root / "bus/pci/devices" / bdf / "iommu_group/devices"
        if not iommu_dir.exists():
            raise RuntimeError(f"{bdf} has no IOMMU group (is intel_iommu=on / amd_iommu=on active?)")
        members = validate_iommu_group(bdf, [p.name for p in iommu_dir.iterdir()], sys_root=sys_root)

        # Only the GPU's own same-slot functions get bound to vfio-pci. An upstream PCI
        # bridge validate_iommu_group accepted into the group (e.g. a shared root port) stays
        # on its own driver (normally pcieport); passthrough only needs the GPU's slot.
        bindable = bindable_members(bdf, members)
        validate_nvidia_gpu_device(bdf, bindable, sys_root=sys_root)

        # When --pass-audio targets a .1 HDA sibling that sits in its own IOMMU group
        # (e.g., ACS multifunction isolation), fail closed before mutating any GPU binding
        # unless that separate group isolates ONLY the audio function itself and it is
        # already detached from any host audio driver (unbound or on vfio-pci). We never
        # detach unrelated USB-C/UCSI functions or unbind a host-active snd_hda_intel
        # device from a separate IOMMU group.
        aud = (audio_bdfs or {}).get(bdf)
        if aud and aud not in bindable:
            aud_iommu_dir = sys_root / "bus/pci/devices" / aud / "iommu_group/devices"
            if not aud_iommu_dir.exists():
                raise RuntimeError(
                    f"{aud} (audio sibling of {bdf}) has no IOMMU group "
                    "(is intel_iommu=on / amd_iommu=on active?)"
                )
            aud_members = validate_iommu_group(
                aud, [p.name for p in aud_iommu_dir.iterdir()], sys_root=sys_root
            )
            aud_bindable = bindable_members(aud, aud_members)
            if aud_bindable != [aud]:
                extra = [d for d in aud_bindable if d != aud]
                raise RuntimeError(
                    f"refusing --pass-audio for separately grouped {aud}: IOMMU group "
                    f"contains additional same-slot functions {extra} that QEMU does not attach"
                )
            validate_nvidia_gpu_device(bdf, aud_bindable, sys_root=sys_root)
            aud_drv = bound_driver(aud, sys_root=sys_root)
            if aud_drv not in (None, "vfio-pci"):
                raise RuntimeError(
                    f"refusing to unbind separately grouped audio {aud} from host driver "
                    f"'{aud_drv}' (active ALSA clients could hang unbind); bind {aud} to "
                    "vfio-pci manually first or omit --pass-audio"
                )
            bindable.append(aud)

        # Kernel framebuffer clients do not hold /dev/nvidia* and evade fuser.
        # The force flag only bypasses the userspace-client check, not this guard.
        check_no_gpu_framebuffer(bdf, sys_root=sys_root)

        # Check whether any member is still bound to stock `nvidia` while processes hold target GPU nodes.
        if not force_unbind:
            for dev in bindable:
                if bound_driver(dev, sys_root=sys_root) == "nvidia":
                    check_no_active_gpu_clients(dev, sys_root=sys_root)

        plans.append(bindable)
    return plans


def check_oops_taint(taint_file: Path, before: str, record: Optional[List[Dict[str, Any]]] = None) -> None:
    """Refuse further GPU work once the host kernel has oopsed (taint bit 128) or the taint cannot be read.
    `record` (the bindings already attempted) is named in the message; the report keeps it as well."""
    try:
        taint = int(taint_file.read_text().strip())
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"cannot read the host taint before {before}: {exc}; nothing further was touched") from exc
    if taint & 128:
        done = [f"{r['bdf']} ({r['before']} -> {r['after']})" for r in (record or [])]
        raise RuntimeError(f"host kernel has oops taint bit set ({taint}) before {before}; nothing further was touched; "
                           f"devices already switched: {', '.join(done) or 'none'}")


def ensure_all_vfio_bound(
    bdfs: Sequence[str],
    *,
    force_unbind: bool = False,
    sys_root: Path = Path("/sys"),
    flag: Optional["SignalFlag"] = None,
    record: Optional[List[Dict[str, Any]]] = None,
    expect_plans: Optional[List[List[str]]] = None,
    taint_file: Optional[Path] = None,
    audio_bdfs: dict[str, str] | None = None,
) -> None:
    """Bind every validated same-slot member to vfio-pci so VFIO group ownership succeeds.

    The plans are rebuilt here, under the caller's locks; if they differ from `expect_plans` (the
    ones the lock set was derived from) nothing is touched. `flag` is read before every device: a
    signal finishes the device being switched, then raises Interrupted, so no further GPU is unbound
    or bound. `record` receives {bdf, before, after} per device (appended before the switch, `after`
    filled when it ends), which the report publishes. Nothing is ever rebound to the old driver."""
    plans = validate_vfio_targets(bdfs, force_unbind=force_unbind, sys_root=sys_root, audio_bdfs=audio_bdfs)
    separate_audio = {aud for bdf, aud in (audio_bdfs or {}).items()
                      if not (sys_root / "bus/pci/devices" / bdf / "iommu_group/devices" / aud).exists()}
    if expect_plans is not None and plans != expect_plans:
        raise RuntimeError("the binding plan changed after the PCI locks were taken; nothing was unbound")
    if not (sys_root / "bus/pci/drivers/vfio-pci").exists() and any(
            bound_driver(d, sys_root=sys_root) != "vfio-pci" for plan in plans for d in plan):
        if taint_file is not None:  # validation ran since the caller's check: no module load after an oops
            check_oops_taint(taint_file, "loading vfio-pci", record)
        sh("modprobe vfio-pci")  # a failure here must leave every card on its host driver, so it comes before the first unbind
    for bindable in plans:
        for dev in bindable:
            if flag is not None:
                flag.check()
            if taint_file is not None:  # an earlier switch may have oopsed: no GPU work after that (AGENTS.md section 2)
                check_oops_taint(taint_file, f"touching {dev}", record)
            drv = bound_driver(dev, sys_root=sys_root)
            entry = {"bdf": dev, "before": drv, "after": drv}
            if record is not None:
                record.append(entry)
            if drv == "vfio-pci":
                continue
            try:
                bind_entry = sys_root / "bus/pci/drivers/vfio-pci/bind"
                if not bind_entry.exists():
                    # A host that has never used passthrough does not have the module loaded; a module policy can also
                    # report success without registering it. Nothing is unbound until the bind entry is really there.
                    sh("modprobe vfio-pci")
                    if taint_file is not None:
                        check_oops_taint(taint_file, f"unbinding {dev}", record)
                    if not bind_entry.exists():
                        raise RuntimeError(f"vfio-pci has no bind entry ({bind_entry}) after modprobe; {dev} was not unbound")
                if drv is not None:
                    if dev in separate_audio:  # validated as unbound or vfio-pci; a host driver now means it attached after
                        raise RuntimeError(
                            f"refusing to unbind separately grouped audio {dev} from host driver '{drv}' "
                            f"(acquired after preflight); bind {dev} to vfio-pci manually first or omit --pass-audio")
                    sh(f"echo {dev} > /sys/bus/pci/drivers/{drv}/unbind")
                    if taint_file is not None:  # the unbind itself may have oopsed: no further write to this device
                        check_oops_taint(taint_file, f"writing driver_override of {dev}", record)
                sh(f"echo vfio-pci > /sys/bus/pci/devices/{dev}/driver_override")
                if taint_file is not None:
                    check_oops_taint(taint_file, f"binding {dev}", record)
                try:
                    sh(f"echo {dev} > /sys/bus/pci/drivers/vfio-pci/bind")
                except subprocess.CalledProcessError:
                    # Writing driver_override can make the driver core bind the device on its own, in
                    # which case the explicit bind returns EBUSY even though the device is where we
                    # want it. Only re-raise if it really did not end up on vfio-pci.
                    if bound_driver(dev, sys_root=sys_root) != "vfio-pci":
                        raise
            finally:
                # re-read after every step, also after a failure at any of them; a failed lookup must not replace
                # the exception in flight (HostStepStuck carries the live PIDs), the driver is then recorded as unknown
                try:
                    entry["after"] = bound_driver(dev, sys_root=sys_root)
                except (OSError, RuntimeError):
                    entry["after"] = "unknown"


def ensure_vfio_bound(
    bdf: str,
    *,
    force_unbind: bool = False,
    sys_root: Path = Path("/sys"),
) -> None:
    ensure_all_vfio_bound([bdf], force_unbind=force_unbind, sys_root=sys_root)


def stage_busybox(fs: Path, src: Path | None = None) -> None:
    """Copy busybox into the initramfs and, when it is dynamically linked (Debian's is),
    stage its ELF interpreter and shared libraries too. Without this the kernel cannot exec
    /init and panics with "Failed to execute /init (error -2)".

    `src` is overridable so the staging behaviour is unit-testable without touching the
    host's own busybox."""
    if src is None:
        search_path = os.pathsep.join((os.environ.get("PATH", os.defpath), os.defpath))
        configured = (
            os.environ.get("BUSYBOX")
            or shutil.which("busybox.static", path=search_path)
            or shutil.which("busybox", path=search_path)
        )
        if not configured:
            raise FileNotFoundError("BusyBox not found (set BUSYBOX to its executable)")
        src = Path(configured)
    src = Path(src)
    (fs / "bin").mkdir(parents=True, exist_ok=True)
    dst = fs / "bin/busybox"
    shutil.copy2(src, dst)
    try:
        # ldd localises its "not a dynamic executable" message (e.g. German "Das Programm ist
        # nicht dynamisch gelinkt"); force the C locale so the static-binary check below matches.
        ldd = subprocess.run(
            ["ldd", str(src)],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            env={**os.environ, "LC_ALL": "C", "LANGUAGE": "C"},
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"failed to inspect busybox dependencies with ldd for {src}: {exc}") from exc
    out = ldd.stdout or ""
    err = ldd.stderr or ""
    combined = f"{out}\n{err}"
    if "not a dynamic executable" in combined or "statically linked" in combined:
        return
    if ldd.returncode != 0:
        raise RuntimeError(
            f"ldd failed while inspecting busybox {src} (exit {ldd.returncode}): {combined.strip()}"
        )
    libs = []
    for line in out.splitlines():
        if "=> not found" in line:
            raise RuntimeError(f"unresolved library required by busybox: {line.strip()}")
        for tok in line.split():
            if tok.startswith("/"):
                libs.append(tok)
    for lib in libs:
        real = Path(lib)
        if not real.exists():
            raise RuntimeError(f"missing library required by busybox: {lib}")
        target = fs / lib.lstrip("/")
        # fs/lib and fs/lib64 are symlinks into usr/, so create the resolved parent.
        Path(os.path.realpath(target.parent)).mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(Path(os.path.realpath(real)), target)


def stock_drm_preload_line(kver: str) -> str:
    """The `insmod drm.ko` that must precede stock `nvidia.ko`.

    Best-effort on purpose: CONFIG_DRM is built in on PVE and several distro kernels, so
    `drm.ko` does not exist there, and a hard `insmod ... && \\` chain aborts the whole stock
    arm before `nvidia.ko` is ever tried."""
    return f"insmod /usr/lib/modules/{kver}/kernel/drivers/gpu/drm/drm.ko 2>/dev/null || true"


def resolve_host_kmod_kind(kbase: Path, rel_ko: str, builtin_lines: Optional[set[str]] = None) -> Tuple[str, Optional[Path]]:
    """Resolves a host kernel module path across `.ko`, `.ko.zst`, `.ko.xz`, `.ko.gz`, or built-in.

    Returns `(kind, path)` where `kind` is one of `"builtin"`, `"raw"`, `"zst"`, `"xz"`, `"gz"`, or `"missing"`.
    """
    if builtin_lines is not None and rel_ko in builtin_lines:
        return "builtin", None
    raw = kbase / rel_ko
    if raw.exists():
        return "raw", raw
    for kind, suffix in (("zst", ".zst"), ("xz", ".xz"), ("gz", ".gz")):
        cand = kbase / (rel_ko + suffix)
        if cand.exists():
            return kind, cand
    return "missing", None


def stage_host_kmod(kind: str, src: Path, dst_ko: Path) -> None:
    """Stages a raw or compressed kernel module as an uncompressed `.ko` inside the initramfs."""
    if kind == "raw":
        shutil.copy2(src, dst_ko)
    elif kind == "gz":
        with gzip.open(src, "rb") as fin, dst_ko.open("wb") as fout:
            shutil.copyfileobj(fin, fout)
    elif kind == "xz":
        with lzma.open(src, "rb") as fin, dst_ko.open("wb") as fout:
            shutil.copyfileobj(fin, fout)
    elif kind == "zst":
        zstd_bin = shutil.which("zstd") or shutil.which("unzstd")
        if not zstd_bin:
            raise RuntimeError(f"zstd is required to decompress {src}")
        subprocess.run([zstd_bin, "-d", "-q", "-f", str(src), "-o", str(dst_ko)], check=True, timeout=30)
    else:
        raise ValueError(f"unsupported kmod kind: {kind}")


def lock_pci(bdf: str, sys_root: Path = Path("/sys")) -> int:
    """Exclusive non-blocking flock on a read-only fd of the device's sysfs directory.

    Host-wide (every checkout and user), creates nothing, reads nothing from the device.
    The fd is returned open; hand it to QEMU (`pass_fds`) so the lock outlives a killed runner.
    """
    path = sys_root / "bus/pci/devices" / bdf
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError as exc:
        raise ValueError(f"cannot open {path} to lock it: {exc.strerror}") from exc
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        raise ValueError(f"{bdf} is in use by another run (flock on {path})") from exc
    return fd


# Report/log lifecycle (one writer per state; a reader may conclude only what is in the last column):
#   absent       nobody     -- no run reached "started" for this path; nothing is known
#   started      runner     -- published (valid JSON, passed=false) before the first unbind; a run is
#                              or was in progress; never a result. Every report carries `phase` ("prepare":
#                              nothing has touched the lock, an unbind or QEMU yet; "hardware": it may have)
#                              and `live_children` ([{role: qemu|host_step, pid, holds_lock}]; NOT republished
#                              when QEMU is spawned: the PID is in `qemu_pidfile`, and a stuck host step is
#                              published when the run ends). A `started` report that is still last with phase
#                              "hardware" means the runner died and something may still be running, even with
#                              an empty `live_children`; readers
#                              decide from state/phase/live_children and the exit status, never from `error`
#   refused      runner     -- failed before the guest was started (bind/launch); `error` says why; no result
#   errored      runner     -- an exception after the guest started, or a child (QEMU, or a host step stuck
#                              in the kernel: HostStepStuck, which keeps the PCI lock fd) could not be
#                              reaped (`live_children` lists it, the workspace is kept); partial log; no result
#   interrupted  runner     -- SIGTERM/SIGINT/SIGHUP, published only after QEMU is confirmed gone; log is
#                              partial; no result
#   timed_out    runner     -- the guest hit --timeout and was stopped; log is partial; no result
#   failed       runner     -- the guest ran to the end and a verdict condition was false
#   passed       runner     -- the guest ran to the end and every condition held
# Every publish replaces the previous report atomically, so an old passed=true cannot sit next to a
# newer log, and an empty or half-written report cannot exist. Only passed/failed carry a verdict.
# Signal policy: handlers only record the first signal (SignalFlag); SignalFlag.check() is read at fixed
# points (between host phases, right before Popen, per 0.25 s poll pass, right before the final publish),
# never in the stop path. QEMU is reaped (TERM, bounded wait, KILL, bounded wait) whatever ends the run, and
# the state comes from decide_state(): "not confirmed gone" (errored, with the PID, whatever else happened) beats a signal
# (interrupted) beats an exception (refused before the guest started, else errored) beats timed_out;
# a run that ended before the guest boot marker is errored; only then passed/failed.
def lock_all(bdfs: Iterable[str], sys_root: Path = Path("/sys")) -> List[int]:
    """Lock every device in sorted, deduplicated order; on a failure close what was taken and raise."""
    fds: List[int] = []
    try:
        for b in sorted(set(bdfs)):
            fds.append(lock_pci(b, sys_root))
    except BaseException:
        for fd in fds:
            os.close(fd)
        raise
    return fds

FINAL_STATES = ("passed", "failed")
# Worst case for the runner to stop QEMU once the guest runs (TERM wait + KILL wait) plus slack to publish and clean
# up. NOT a bound for the whole run: a signal is not read during the bind steps of one device (up to four host steps
# of 60 s each) or during the post-exit digests (four git calls of up to 120 s each, plus unbounded hashing), and the
# PCI locks are held meanwhile. A parent must not KILL the runner (it owns QEMU and the lock) on this timer alone.
QEMU_TERM_WAIT_S = 5.0
QEMU_KILL_WAIT_S = 5.0
RUNNER_STOP_MAX_S = QEMU_TERM_WAIT_S + QEMU_KILL_WAIT_S + 10.0

class Interrupted(BaseException):
    def __init__(self, signum: int, note: str = "") -> None:
        super().__init__(signum)
        self.signum = signum
        self.note = note

class SignalFlag:
    """Record-only signal handling: the handler stores the first signal number and never raises.

    `check()` is the one place the flag is read; callers invoke it at fixed points (between host
    phases, right before Popen, once per poll-loop pass, right before the final publish). The stop
    path never calls it, so a signal can never abort a reap."""
    SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)

    def __init__(self) -> None:
        self.signum: Optional[int] = None
        self._old: Dict[int, Any] = {}

    def _on(self, signum: int, _frame: Any) -> None:
        if self.signum is None:
            self.signum = signum

    def install(self) -> "SignalFlag":
        for sig in self.SIGNALS:
            self._old[sig] = signal.signal(sig, self._on)
        return self

    def restore(self) -> None:
        for sig, h in self._old.items():
            signal.signal(sig, h)
        self._old.clear()

    def check(self) -> None:
        if self.signum is not None:
            raise Interrupted(self.signum)

def decide_state(*, phase: str, guest_started: bool, live_children: bool, signal_seen: bool, raised: bool,
                 timed_out: bool = False, booted: bool = True, passed: bool = False,
                 teardown_unconfirmed: bool = False) -> str:
    """The one place the final state is computed (pure; table-tested over every combination).

    `phase` is "prepare" (nothing has touched the lock, a unbind or QEMU yet) or "hardware".
    Precedence: a child that is not confirmed gone (`live_children`, or `teardown_unconfirmed` when a child may
    exist but none could be named) always wins (`errored`; the
    report lists a known child, and for an unnamed one only `error` says that QEMU may still be running); then a seen signal; then an exception (`refused` if the guest was never started
    or the run never left "prepare", else `errored`); then a timeout; a run that ended before the
    guest boot marker is `errored` (never a verdict); only then passed/failed."""
    if live_children or teardown_unconfirmed:  # no PID is known, but nobody confirmed that the hardware side is gone
        return "errored"
    if signal_seen:
        return "interrupted"
    if raised:
        return "errored" if guest_started and phase == "hardware" else "refused"
    if timed_out:
        return "timed_out"
    if not booted:
        return "errored"
    return "passed" if passed else "failed"

def live_child(role: str, pid: int, holds_lock: bool) -> Dict[str, Any]:
    """One entry of the report's `live_children`: a process that may still be running."""
    return {"role": role, "pid": pid, "holds_lock": holds_lock}


class QemuStillRunning(Exception):
    """A child could not be confirmed gone (QEMU by default): it may still hold the GPU and the PCI lock.
    `children` is what the report publishes as `live_children`; readers decide from it, never from the message."""
    def __init__(self, pid: int, message: Optional[str] = None, children: Optional[List[Dict[str, Any]]] = None) -> None:
        super().__init__(message or f"QEMU may still be running, PID {pid}")
        self.pid = pid
        self.children = children if children is not None else [live_child("qemu", pid, True)]


def group_members(pgid: int, proc_root: str = "/proc") -> List[int]:
    """PIDs of live (not zombie) processes whose process group is `pgid`, read from /proc."""
    found: List[int] = []
    try:
        names = os.listdir(proc_root)
    except OSError:
        return found
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f"{proc_root}/{name}/stat", "rb") as fh:  # bytes: a process name may hold any byte
                rest = fh.read().rsplit(b")", 1)[1].split()  # after "(comm)": state, ppid, pgrp, ...
        except (FileNotFoundError, ProcessLookupError, IndexError):
            continue  # exited while we looked (or no "(comm)" yet): gone
        except OSError:
            found.append(int(name))  # cannot tell, so count it: a survivor missed here would be a live child nobody lists
            continue
        if len(rest) > 2 and rest[0] != b"Z" and rest[2] == str(pgid).encode():
            found.append(int(name))
    return found


def holds_fds(pid: int, fds: Sequence[int], proc_root: str = "/proc") -> bool:
    """True when `pid` has an open descriptor onto the same file as one of our `fds` (the lock fds)."""
    try:
        ours = {(os.fstat(fd).st_dev, os.fstat(fd).st_ino) for fd in fds}
    except OSError:
        return bool(fds)
    try:
        for ent in os.listdir(f"{proc_root}/{pid}/fd"):
            try:
                st = os.stat(f"{proc_root}/{pid}/fd/{ent}")
            except (FileNotFoundError, ProcessLookupError):
                continue  # that descriptor was closed while we looked
            except OSError:
                return True  # cannot look: assume it holds the lock
            if (st.st_dev, st.st_ino) in ours:
                return True
    except OSError:
        return bool(fds)  # cannot look: assume the worst when a lock was taken
    return False


class HostStepStuck(QemuStillRunning):
    """A host step (unbind/bind write) survived its KILL: it is stuck in the kernel and, holding the
    lock fds, keeps the PCI lock for as long as it lives. `children` names the surviving members of the
    step's process group (the shell forks its commands), each with whether it holds the lock fds."""
    def __init__(self, pid: int, cmd: str, survivors: Optional[Sequence[int]] = None) -> None:
        pids = list(survivors) if survivors else [pid]
        children = [live_child("host_step", p, holds_fds(p, HOST_STEP_FDS)) for p in pids]
        super().__init__(pid, f"host step stuck in the kernel, PIDs {pids} ({cmd[:80]})", children)

class Workspace:
    """The private per-run directory; kept (never removed) while QEMU may still be using it."""
    def __init__(self, path: Path) -> None:
        self.path = path
        self.keep = False

    def remove(self) -> None:
        if not self.keep:
            shutil.rmtree(self.path, ignore_errors=True)

def file_sha256(path: Optional[str]) -> Optional[str]:
    """SHA-256 of a regular file, None when there is none to hash (no path, or not a readable regular file)."""
    if not path:
        return None
    try:
        # O_NONBLOCK so a FIFO or device path is refused by the fstat instead of blocking the open.
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK), "rb") as fh:
            if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
                return None
            digest = hashlib.sha256()
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
            return digest.hexdigest()
    except OSError:
        return None


def _stat_kind(p: Any) -> Optional[int]:
    """st_mode of what `p` resolves to; None only when it is genuinely missing (dangling link, no such file).
    Any other lookup error (EIO, EACCES, ELOOP) raises ValueError: the identity is unknown, never `dangling`."""
    try:
        return os.stat(p).st_mode
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as exc:
        raise ValueError(f"{p}: cannot look up ({exc.strerror})") from exc


def _hash_files(root: Path, names: Sequence[str], _seen: Optional[set] = None) -> str:
    """One digest over `names` (relative to root, sorted): name, kind, exec bit and content. A symlink is hashed
    by its target text AND by what it resolves to (a file's bytes, a directory's whole tree), so retargeting it
    or editing the file behind it changes the digest. A file that cannot be read raises ValueError: the digest
    is unknown, never a constant that two different unreadable files share."""
    seen = _seen if _seen is not None else set()
    d = hashlib.sha256()
    for name in sorted(names):
        p = root / name
        d.update(os.fsencode(name) + b"\0")
        if not _lexists(p):  # a tracked file deleted from the checkout is a defined state, not an unknown
            d.update(b"absent")
        elif p.is_symlink():
            d.update(b"L" + os.fsencode(os.readlink(p)))
            real = os.path.realpath(p)
            mode = _stat_kind(real)
            if mode is not None and stat.S_ISDIR(mode):
                if real in seen:
                    d.update(b"loop")
                else:
                    seen.add(real)
                    d.update(b"D" + _hash_files(Path(real), _walk_names(Path(real)), seen).encode())
            elif mode is not None:
                h = file_sha256(real)
                if h is None:
                    raise ValueError(f"{p}: cannot read what the link resolves to")
                d.update(b"T" + (b"x" if mode & 0o111 else b"-") + h.encode())
            else:
                d.update(b"dangling")
        else:
            x = b"x" if (_stat_kind(p) or 0) & 0o111 else b"-"
            h = file_sha256(str(p))
            if h is None:
                raise ValueError(f"{p}: unreadable")
            d.update(b"F" + x + h.encode())
        d.update(b"\n")
    return d.hexdigest()

def _walk_names(top: Path) -> List[str]:
    """Every file and every symlink (also one to a directory) below `top`, relative to it. ValueError when a
    directory cannot be listed: the identity is then unknown, never a digest that leaves files out."""
    out: List[str] = []

    def fail(exc: OSError) -> None:  # os.walk skips a directory it cannot list unless told: that would be a silent gap
        raise ValueError(f"{exc.filename}: cannot list directory ({exc.strerror})")
    for dp, dns, fs in os.walk(top, onerror=fail):
        out += [os.path.relpath(os.path.join(dp, n), top) for n in fs]
        out += [os.path.relpath(os.path.join(dp, n), top) for n in dns if os.path.islink(os.path.join(dp, n))]
    return out

# `git rev-parse --local-env-vars`: an inherited GIT_DIR (e.g. from a git hook) would make git read another repository.
GIT_LOCAL_ENV = ("GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_CONFIG", "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT",
                 "GIT_OBJECT_DIRECTORY", "GIT_DIR", "GIT_WORK_TREE", "GIT_IMPLICIT_WORK_TREE", "GIT_GRAFT_FILE",
                 "GIT_INDEX_FILE", "GIT_NO_REPLACE_OBJECTS", "GIT_REPLACE_REF_BASE", "GIT_PREFIX", "GIT_SHALLOW_FILE",
                 "GIT_COMMON_DIR")

def git_cmd(repo: Path, *a: str, extra: Sequence[str] = ()) -> str:
    """Shell text for `git -C repo a...` that ignores git's repository-local environment and takes no optional locks."""
    unset = [x for v in GIT_LOCAL_ENV for x in ("-u", v)]
    return shlex.join(["env", *unset, "git", "--no-optional-locks", "-c", f"safe.directory={repo}", *extra, "-C", str(repo), *a])

def tree_identity(repo: Optional[Path] = None) -> Any:
    """What the guest sees of the checkout (it is exported read-only): HEAD; a SHA-256 over `git diff --binary
    HEAD`; one over the content and exec bit of every tracked file as it is on disk (so skip-worktree or
    filemode settings cannot hide an edit); one over the sorted untracked, non-ignored files. Git never takes
    optional locks (no index rewrite as root). Any failure, or an unreadable untracked file, gives "unknown",
    which no run passes."""
    repo = repo or ROOT
    def git(*a: str) -> bytes:
        r = sh(git_cmd(repo, *a, extra=("-c", "core.filemode=true")), timeout=120, binary=True)
        return r.stdout
    def names(*a: str) -> List[str]:
        return [os.fsdecode(n) for n in git(*a).split(b"\0") if n]
    try:
        head = git("rev-parse", "HEAD").decode().strip()
        diff = hashlib.sha256(git("diff", "--binary", "--no-ext-diff", "HEAD")).hexdigest()
        tracked = names("ls-files", "-z")
        untracked = names("ls-files", "-z", "--others", "--exclude-standard")
        bad = next((n for n in untracked if not (repo / n).is_symlink() and file_sha256(str(repo / n)) is None), None)
        if bad is not None:  # e.g. an untracked nested repository (a directory): refused, and the path is named
            print(f"tree identity unknown: untracked {repo / bad} is not a readable regular file", file=sys.stderr)
            return "unknown"
        return {"head": head, "diff_sha256": diff, "tracked_sha256": _hash_files(repo, tracked),
                "untracked_sha256": _hash_files(repo, untracked)}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"tree identity unknown: {exc}", file=sys.stderr)
        return "unknown"

USERSPACE_DIR = "target/stock-580.178.04/userspace"
# Git-ignored directories the default workload runs from. Both are ALWAYS digested (before the guest starts and
# after it exits), whatever the command text says; the command is never parsed.
IGNORED_INPUT_DIRS = (USERSPACE_DIR, "target/hardware-hello")

def dir_digest(rel: str, repo: Optional[Path] = None) -> str:
    """"absent", None (a file below could not be read: unknown), or one digest over everything below `repo/rel`
    (contents and exec bits; links by target text and by what they resolve to)."""
    d = (repo or ROOT) / rel
    try:
        if not stat.S_ISDIR(os.stat(d).st_mode):  # Path.is_dir() calls any lookup error "not a directory"
            return "absent"
    except (FileNotFoundError, NotADirectoryError):
        return "absent"
    except OSError:
        return None
    try:
        return _hash_files(d, _walk_names(d))
    except (ValueError, OSError):  # a lookup or link read that fails below the top is an unknown identity, not an error
        return None

LIVE_RUST_MODULE = "kernel-open/nvidia_rs.ko"  # git-ignored; a guest script (gb202_reload.sh) may insmod it from /repo

def _lexists(p: Path) -> bool:
    """False only for a path that is not there; any other lookup error (EACCES, EIO) propagates as unknown,
    where os.path.lexists would have called the file absent."""
    try:
        os.lstat(p)
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def ignored_inputs(repo: Optional[Path] = None) -> Dict[str, Optional[str]]:
    r = repo or ROOT
    mod = r / LIVE_RUST_MODULE
    try:
        mod_digest = file_sha256(str(mod)) if _lexists(mod) else "absent"
    except OSError:
        mod_digest = None  # unknown, like an unreadable directory
    return {**{rel: dir_digest(rel, repo) for rel in IGNORED_INPUT_DIRS}, LIVE_RUST_MODULE: mod_digest}

# Accepted limits (named in the report as `provenance_note`): an edit made and reverted between the two digests
# is not seen; other git-ignored files a custom --cmd uses are not fingerprinted, so a pass is not proof that
# two runs executed identical workloads unless the command only uses the digested directories.
PROVENANCE_NOTE = ("tree, the two ignored workload directories, the live kernel-open/nvidia_rs.ko, the host nvidia userspace and the host GPU firmware "
                   "are digested before the guest starts and after it exits; a change reverted in between is not seen, "
                   "and other git-ignored files and other host /usr files (python, libc, /usr/local/cuda) used by a "
                   "custom --cmd are not fingerprinted")

def all_known_and_equal(before: Any, after: Any) -> bool:
    """Equal, and no value anywhere (nested dicts included) is unknown (None)."""
    def known(v: Any) -> bool:
        return all(known(x) for x in v.values()) if isinstance(v, dict) else v is not None
    return known(before) and known(after) and before == after

def unknown_paths(v: Any) -> List[str]:
    """The keys (file paths) of every unknown (None) value in a nested identity, so a refusal can name them."""
    if isinstance(v, dict):
        return [k if x is None else f"{k}: {q}" for k, x in v.items() for q in ([None] if x is None else unknown_paths(x))]
    return []

def tree_known_and_equal(before: Any, after: Any) -> bool:
    """Two identities are the same experiment only when both were actually computed ("unknown" is not equal to "unknown")."""
    return isinstance(before, dict) and isinstance(after, dict) and before == after

# The guest's /usr is the host's: request_firmware reads these, so they are part of the experiment.
HOST_FIRMWARE_DIRS = ("usr/lib/firmware/nvidia", "usr/lib/firmware/nvidia-rs")

def host_firmware_digests() -> Dict[str, Optional[str]]:
    return {"/" + rel: dir_digest(rel, Path("/")) for rel in HOST_FIRMWARE_DIRS}

HOST_USERSPACE_GLOBS = ("/usr/bin/nvidia-smi", "/usr/lib/x86_64-linux-gnu/libnvidia-*.so*",
                        "/usr/lib/x86_64-linux-gnu/libcuda*.so*")

def _scan_glob(g: str) -> List[str]:
    """Matches of `g` (a literal path, or a pattern in the last component only), read to completion. A missing
    directory or path gives []; any other error raises OSError, where glob.glob would return a partial list."""
    if not glob.has_magic(g):
        return [g] if _lexists(Path(g)) else []
    d, pat = os.path.split(g)
    try:
        names = os.listdir(d)
    except (FileNotFoundError, NotADirectoryError):
        return []
    return sorted(os.path.join(d, n) for n in fnmatch.filter(names, pat) if not n.startswith(".") or pat.startswith("."))


def host_userspace_digests(globs: Sequence[str] = HOST_USERSPACE_GLOBS) -> Dict[str, Optional[str]]:
    """The host /usr files the guest runs its workload against (it mounts /usr): SHA-256 of what each path resolves to."""
    out: Dict[str, Optional[str]] = {}
    seen: Dict[str, Optional[str]] = {}
    for g in globs:
        try:
            matches = _scan_glob(g)
        except OSError:
            out[g] = None  # could not look: unknown, never `absent`
            continue
        if not matches:
            out[g] = "absent"  # the scan completed and nothing matched: a host with its libraries elsewhere is not digested
        for path in matches:
            real = os.path.realpath(path)
            if real not in seen:
                seen[real] = file_sha256(real)
            out[path] = seen[real]
    return out

def path_stat(path: Optional[str]) -> Optional[Dict[str, int]]:
    """Size and mtime of a --home-mount / --extra-blk source (a block device's size is its capacity)."""
    if not path:
        return None
    try:
        st = os.stat(path)
        size = st.st_size
        if stat.S_ISBLK(st.st_mode):
            fd = os.open(path, os.O_RDONLY)
            try:
                size = os.lseek(fd, 0, os.SEEK_END)
            finally:
                os.close(fd)
        return {"size": size, "mtime_ns": st.st_mtime_ns}
    except OSError:
        return None

def root_refusal() -> Optional[str]:
    if os.geteuid() == 0:
        return None
    return ("the live run must be root: sudo python3 tools/vm/run_vfio_guest.py ... "
            "(--self-check works without root)")

_RETAINED_DIRS: Dict[Path, int] = {}  # run directory -> fd opened when it was created; closed at exit


def publish_json(path: Path, obj: Dict[str, Any]) -> None:
    """Atomically replace `path` (inside this run's private directory) with `obj`, working through the
    directory's retained fd: an exclusive mode-0600 temp name, fsync, rename, fsync of the directory."""
    dfd = _RETAINED_DIRS.get(path.parent)
    own = dfd is None
    if own:
        dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    tmp = f".{path.name}.{secrets.token_hex(6)}"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=dfd)
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(obj, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.rename(tmp, path.name, src_dir_fd=dfd, dst_dir_fd=dfd)
        tmp = ""
        os.fsync(dfd)
    finally:
        if tmp:
            try:
                os.unlink(tmp, dir_fd=dfd)
            except FileNotFoundError:
                pass
        if own:
            os.close(dfd)


# What each QEMU option that carries one of our paths cannot take (checked before anything is bound):
#   ","   every QemuOpts value: -virtfs path=, -drive file=, -acpitable file=  (-device romfile= escapes it as ",,")
#   ":"   -acpitable file= only: QEMU splits the value on ":" into several table files
#   none  -kernel, -initrd, -pidfile (taken verbatim)
def make_out_dir(arg: Optional[str], tag: str, shared: Sequence[str] = (), acpitable: bool = False) -> Path:
    """This run's own directory (mode 0700, never reused): `serial.log`, `report.json`, `work/` and nothing from
    an earlier run. The default is a fresh mkdtemp under /var/tmp, outside the checkout. `--out-dir` must not
    exist yet, must resolve outside the checkout and must sit under a trusted ancestry (`trusted_dir_problem`).
    The run directory must not be, or lie inside, any directory exported to the guest (the checkout, /usr,
    `shared` = --home-mount and any other 9p export), compared on resolved paths before anything is created;
    the runner shares nothing from inside it. The directory is opened once here; reports go through that fd."""
    exports = [Path(os.path.realpath(x)) for x in (ROOT, "/usr", *shared)]

    def overlap(d: Path) -> Optional[Path]:
        return next((x for x in exports if d == x or x in d.parents or d in x.parents), None)

    if arg:
        want = Path(os.path.abspath(arg))  # relative to the caller, not to a later cd
        parent = Path(os.path.realpath(want.parent))
        d = parent / want.name
        if "," in str(d):  # the RESOLVED path is what QEMU options carry (-acpitable file=...), so a link into a comma name counts
            raise ValueError(f"--out-dir resolves to {d}, which contains a comma; QEMU options cannot carry it")
        if acpitable and ":" in str(d):  # the SSDT lives in this directory (--acpi-pr3)
            raise ValueError(f"--out-dir resolves to {d}, which contains a colon; QEMU's -acpitable would split it")
        hit = overlap(d)
        if hit is not None:
            raise ValueError(f"--out-dir {d} is inside or around {hit}, a directory the guest can read (or the checkout, "
                             "whose tree identity it would change); use a directory outside every shared one")
        problem = trusted_dir_problem(parent)
        if problem:
            raise ValueError(f"--out-dir {d}: untrusted parent ({problem})")
        try:
            pfd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except OSError as exc:
            raise ValueError(f"--out-dir {d}: cannot open the parent ({exc.strerror})") from exc
        try:
            a, b = os.fstat(pfd), os.lstat(parent)
            if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
                raise ValueError(f"--out-dir {d}: the parent was replaced while it was being checked")
            os.mkdir(want.name, 0o700, dir_fd=pfd)  # the one resolved parent, not a second lookup of the name
            rfd = os.open(want.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=pfd)
        except FileExistsError as exc:
            raise ValueError(f"--out-dir {d} already exists (every run needs a fresh directory)") from exc
        except OSError as exc:
            raise ValueError(f"cannot create the run directory {d}: {exc.strerror}") from exc
        finally:
            os.close(pfd)
    else:
        base = Path("/var/tmp") if Path("/var/tmp").is_dir() else Path(tempfile.gettempdir())
        if "," in os.path.realpath(base):
            raise ValueError(f"run directory parent {base} contains a comma; QEMU options cannot carry it, pass --out-dir")
        if acpitable and ":" in os.path.realpath(base):
            raise ValueError(f"run directory parent {base} contains a colon; QEMU's -acpitable would split it, pass --out-dir")
        hit = overlap(Path(os.path.realpath(base)) / "run")
        if hit is not None:
            raise ValueError(f"run directory parent {base} is inside or around {hit}, which the guest can read; "
                             "pass --out-dir outside every shared directory")
        problem = trusted_dir_problem(base)
        if problem:
            raise ValueError(f"run directory parent {base}: untrusted ({problem})")
        d = Path(tempfile.mkdtemp(prefix=f"nv-rs-vfio-{tag}-", dir=base))
        rfd = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    _RETAINED_DIRS[d] = rfd
    return d

def run_lifecycle(
    report_out: Path,
    run_id: str,
    base: Dict[str, Any],
    do_run: Any,
    flag: Optional[SignalFlag] = None,
    tool: str = "run_vfio_guest",
    phase: Optional[Dict[str, Any]] = None,
    workspace: Optional[Workspace] = None,
    phase_name: str = "hardware",
) -> Dict[str, Any]:
    """The caller published `started`; this publishes the one final state atomically, chosen by `decide_state`.

    `do_run()` returns the final fields (must include `passed`; may include `timed_out` and
    `booted`) and calls `flag.check()` at its own fixed points; it sets `phase["guest"]` once its
    child is started. The flag is read once more right before the final publish. `flag` (already
    installed by the caller) is None for a run with no signal handling. Raises only when nothing
    was published as started."""
    phase = phase if phase is not None else {}
    ident = {"run_id": run_id, **base, "phase": phase_name}  # a tool that touches no hardware says so
    fields: Dict[str, Any] = {}
    error: Optional[str] = None
    exc_to_raise: Optional[BaseException] = None
    signum: Optional[int] = None
    live: List[Dict[str, Any]] = []
    unconfirmed = False
    raised = False
    note = ""
    try:
        fields = do_run()
        if flag is not None:
            flag.check()
    except Interrupted as exc:
        signum, note = exc.signum, exc.note
    except QemuStillRunning as exc:
        live, error, exc_to_raise = list(exc.children), str(exc), exc
        unconfirmed = not live  # a child may exist that nobody could list: the same precedence as a listed one
        if workspace is not None:
            workspace.keep = True
    except Exception as exc:
        raised, error, exc_to_raise = True, str(exc), exc
    if signum is None and flag is not None:
        signum = flag.signum  # a signal recorded while another error was in flight still decides the state
    state = decide_state(
        phase="hardware", guest_started=bool(phase.get("guest")), live_children=bool(live),
        signal_seen=signum is not None, raised=raised,
        timed_out=bool(fields.get("timed_out")), booted=bool(fields.get("booted", True)),
        passed=bool(fields.get("passed")), teardown_unconfirmed=unconfirmed)
    out: Dict[str, Any] = {**ident, **fields, "state": state, "live_children": live,
                           "bindings": list(phase.get("bindings", []))}
    if state not in FINAL_STATES:
        out["passed"] = False
    if unconfirmed:
        out["teardown_unconfirmed"] = True  # no PID is known; a reader must not treat the empty live_children as confirmed
    if signum is not None and state == "interrupted":
        out["error"] = f"signal {signum}" + (f"; {note}" if note else "")
    elif error:
        out["error"] = error
    elif state == "errored":
        out["error"] = "the guest run ended before the boot marker" if not fields.get("booted", True) else "run errored"
    # The outcome reaches stderr first, so a failed publish (ENOSPC, EIO) cannot hide a live QEMU's PID.
    try:
        print(f"{tool}: final state {state!r}" + (f": {out['error']}" if out.get("error") else ""), file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass  # a closed or full stderr must not skip the report
    try:
        publish_json(report_out, out)
    except Exception as pub_exc:
        if exc_to_raise is not None:
            raise pub_exc from exc_to_raise
        raise
    finally:
        if workspace is not None:
            workspace.remove()
    if state == "interrupted":
        raise SystemExit(128 + (signum or 0))
    if exc_to_raise is not None:
        raise exc_to_raise
    return out

def module_version(ko: Path) -> Optional[str]:
    """`modinfo -F version` of a staged (uncompressed) module file; None when absent/unreadable."""
    try:
        r = subprocess.run(["modinfo", "-F", "version", str(ko)], capture_output=True, text=True, errors="replace", timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    v = r.stdout.strip().splitlines()
    return v[0] if r.returncode == 0 and v else None


KVM_DEVICE = Path("/dev/kvm")


def validate_inputs(args: Any, sys_root: Path = Path("/sys")) -> Optional[str]:
    """Phase A, before any lock, build or unbind: every input exists and is usable; first problem wins."""
    def readable(label: str, path: str, kinds: Tuple[str, ...]) -> Optional[str]:
        try:
            st = os.stat(path)
        except OSError as exc:
            return f"{label} {path}: {exc.strerror}"
        ok = (("file" in kinds and stat.S_ISREG(st.st_mode)) or ("block" in kinds and stat.S_ISBLK(st.st_mode))
              or ("dir" in kinds and stat.S_ISDIR(st.st_mode)))
        if not ok:
            return f"{label} {path}: must be a {' or '.join(kinds)}"
        return None if os.access(path, os.R_OK) else f"{label} {path}: not readable"
    checks: List[Optional[str]] = []
    if args.romfile:
        checks.append(readable("--romfile", args.romfile, ("file",)))
    for spec in args.extra_blk:
        checks.append(readable("--extra-blk", spec.partition(":")[0], ("file", "block")))
    if args.home_mount:
        checks.append(readable("--home-mount", args.home_mount, ("dir",)))
    if args.stock_kmods_dir:
        checks.append(readable("--stock-kmods-dir", args.stock_kmods_dir, ("dir",)))
        if resolve_host_kmod(Path(args.stock_kmods_dir), "nvidia.ko") is None:
            checks.append(f"--stock-kmods-dir {args.stock_kmods_dir} does not contain nvidia.ko (or .ko.zst/.xz/.gz)")
    if len(set(args.bdf or [])) != len(args.bdf or []):
        checks.append(f"--bdf given twice: {args.bdf}")
    if not shutil.which("qemu-system-x86_64"):
        checks.append("qemu-system-x86_64 not found in PATH")
    if not KVM_DEVICE.exists():
        checks.append(f"{KVM_DEVICE} not found (the guest needs KVM)")
    for label, path in (("the checkout path", str(ROOT)), ("--home-mount", args.home_mount or ""),
                        ("--out-dir", os.path.abspath(args.out_dir) if getattr(args, "out_dir", None) else ""),
                        *(("--extra-blk", e.partition(":")[0]) for e in args.extra_blk)):
        if "," in path:  # QEMU option strings are comma separated
            checks.append(f"{label} {path!r} contains a comma, which QEMU would read as an option separator")
    for bdf in args.bdf or []:
        if not (sys_root / "bus/pci/devices" / bdf).is_dir():
            checks.append(f"--bdf {bdf}: no such PCI device")
    return next((c for c in checks if c), None)


def parse_suite_summaries(text: str) -> List[Dict[str, Any]]:
    """Every `{...}` line of `text` that parses as a JSON object with a `passed` key, in order."""
    found: List[Dict[str, Any]] = []
    for line in text.splitlines():
        t = line.strip()
        if not (t.startswith("{") and t.endswith("}")):
            continue
        try:
            obj = json.loads(t)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "passed" in obj:
            found.append(obj)
    return found


def suites_passed(summaries: Sequence[Dict[str, Any]]) -> bool:
    """True when there is no summary or every summary says `passed` is exactly true."""
    return all(j.get("passed") is True for j in summaries)


def find_audio_sibling_bdf(bdf: str, sys_root: Path = Path("/sys")) -> Optional[str]:
    """Return the validated same-slot NVIDIA HD Audio (.1) sibling BDF, if present."""
    if not bdf.endswith(".0"):
        return None
    sib = f"{bdf[:-2]}.1"
    dev_dir = sys_root / "bus/pci/devices" / sib
    if not dev_dir.exists():
        return None
    try:
        vendor = _read_sysfs_hex(dev_dir / "vendor")
        pci_class = _read_sysfs_hex(dev_dir / "class")
    except RuntimeError:
        return None
    if vendor == "0x10de" and pci_class.startswith("0x0403"):
        return sib
    return None


def build_vfio_device_arg(
    bdf: str,
    bus: str,
    *,
    rombar_off: bool = False,
    romfile: Optional[str] = None,
    addr: Optional[str] = None,
    multifunction: bool = False,
) -> str:
    """Constructs the QEMU `-device vfio-pci,...` argument."""
    parts = ["vfio-pci", f"host={bdf}", f"bus={bus}"]
    if addr:
        parts.append(f"addr={addr}")
    if multifunction:
        parts.append("multifunction=on")
    if rombar_off:
        parts.append("rombar=0")
    if romfile:
        parts.append(f"romfile={romfile.replace(',', ',,')}")
    return ",".join(parts)


def vfio_slot_device_args(
    bdf: str,
    comps: Sequence[str],
    bus: str,
    *,
    rombar_off: bool = False,
    romfile: Optional[str] = None,
) -> List[str]:
    """`-device vfio-pci` args for the target plus its same-slot companions on one guest slot.

    Each device keeps its host function number as guest function; function 0 carries
    `multifunction=on`. A group without a function-0 device cannot be exposed as multifunction.
    """
    if not comps:
        return ["-device", build_vfio_device_arg(bdf, bus, rombar_off=rombar_off, romfile=romfile)]
    devs = [(bdf, True)] + [(c, False) for c in comps]
    fns = [int(b.rsplit(".", 1)[1], 16) for b, _ in devs]
    if len(set(fns)) != len(fns) or 0 not in fns:
        raise ValueError(f"cannot place {bdf} with companions {list(comps)} on one guest slot (duplicate or missing function 0)")
    out: List[str] = []
    for (dev, is_target), fn in zip(devs, fns, strict=True):
        out += ["-device", build_vfio_device_arg(
            dev, bus,
            rombar_off=rombar_off and is_target,
            romfile=romfile if is_target else None,
            addr=f"0x00.{fn}",
            multifunction=(fn == 0),
        )]
    return out


def _aml_pkg_length(payload_len: int) -> bytes:
    """Encode an ACPI AML PkgLength covering `payload_len` + the PkgLength itself."""
    if payload_len + 1 <= 0x3F:
        return bytes([payload_len + 1])
    if payload_len + 2 <= 0xFFF:
        total = payload_len + 2
        return bytes([0x40 | (total & 0x0F), (total >> 4) & 0xFF])
    if payload_len + 3 <= 0xFFFFF:
        total = payload_len + 3
        return bytes([0x80 | (total & 0x0F), (total >> 4) & 0xFF, (total >> 12) & 0xFF])
    total = payload_len + 4
    return bytes([0xC0 | (total & 0x0F), (total >> 4) & 0xFF, (total >> 12) & 0xFF, (total >> 20) & 0xFF])


def _aml_nameseg(seg: str) -> bytes:
    if len(seg) > 4 or not seg.isascii():
        raise ValueError(f"invalid ACPI NameSeg: {seg!r}")
    return seg.upper().ljust(4, "_").encode("ascii")


def _aml_method(name: str, arg_count: int, body: bytes) -> bytes:
    inner = _aml_nameseg(name) + bytes([arg_count & 0x07]) + body
    return b"\x14" + _aml_pkg_length(len(inner)) + inner


def build_pr3_ssdt_aml(root_port_dev: int = 0x1C, root_port_fn: int = 0) -> bytes:
    """Build a valid ACPI SSDT attaching a _PR3 PowerResource + _S0W(4)/_DSW to a q35 root port.

    QEMU q35 names PCIe root ports on PCI0 as `S%.02X` where byte = (dev << 3) | fn.
    For `dev=0x1c, fn=0`, `devfn=0xe0`, so the ACPI path is `\\_SB_.PCI0.SE0_`.
    """
    devfn = ((root_port_dev & 0x1F) << 3) | (root_port_fn & 0x07)
    rp_seg = f"S{devfn:02X}"
    rp_path = b"\x5c\x2f\x03" + _aml_nameseg("_SB") + _aml_nameseg("PCI0") + _aml_nameseg(rp_seg)

    # External(\_SB.PCI0.Sxx, DeviceObj, 0)
    ext_op = b"\x15" + rp_path + b"\x06\x00"

    # PowerResource(PR3P, 0x00, 0x0000) { Name(PSTA, 1); _STA; _ON; _OFF }
    psta = b"\x08" + _aml_nameseg("PSTA") + b"\x01"
    m_sta = _aml_method("_STA", 0, b"\xA4" + _aml_nameseg("PSTA"))
    m_on = _aml_method("_ON", 0, b"\x70\x01" + _aml_nameseg("PSTA"))
    m_off = _aml_method("_OFF", 0, b"\x70\x00" + _aml_nameseg("PSTA"))
    pr_inner = _aml_nameseg("PR3P") + b"\x00\x00\x00" + psta + m_sta + m_on + m_off
    pr_res = b"\x5B\x84" + _aml_pkg_length(len(pr_inner)) + pr_inner

    pkg_inner = b"\x01" + _aml_nameseg("PR3P")
    pkg = b"\x12" + _aml_pkg_length(len(pkg_inner)) + pkg_inner
    name_pr0 = b"\x08" + _aml_nameseg("_PR0") + pkg
    name_pr3 = b"\x08" + _aml_nameseg("_PR3") + pkg
    m_s0w = _aml_method("_S0W", 0, b"\xA4\x0A\x04")
    m_dsw = _aml_method("_DSW", 3, b"")

    scope_inner = rp_path + pr_res + name_pr0 + name_pr3 + m_s0w + m_dsw
    scope_op = b"\x10" + _aml_pkg_length(len(scope_inner)) + scope_inner
    aml_body = ext_op + scope_op

    total_len = 36 + len(aml_body)
    hdr = bytearray(
        struct.pack(
            "<4sIBB6s8sI4sI",
            b"SSDT",
            total_len,
            2,
            0,
            b"NVRS  ",
            b"NVRSPR3 ",
            1,
            b"NVRS",
            1,
        )
    )
    table = bytes(hdr) + aml_body
    checksum = (-sum(table)) & 0xFF
    hdr[9] = checksum
    return bytes(hdr) + aml_body


def companion_bdfs_for(bdf: str, sys_root: Path = Path("/sys")) -> List[str]:
    """Return non-GPU sibling functions in the same IOMMU group/slot (e.g. .1 HDA audio)."""
    iommu_dir = sys_root / "bus/pci/devices" / bdf / "iommu_group/devices"
    if not iommu_dir.is_dir():
        return []
    members = validate_iommu_group(bdf, [p.name for p in iommu_dir.iterdir()], sys_root=sys_root)
    return [m for m in bindable_members(bdf, members) if m != bdf]


def evaluate_clean_unload(driver: str, serial_log: str) -> bool:
    """Checks whether the guest driver unloaded cleanly across GV100, Maxwell/Pascal, and GSP-RM."""
    if any(tok in serial_log for tok in ("BUG:", "Oops:", "Kernel panic")):
        return False
    if driver != "rust":
        return True
    for bad in (
        "unload: falcon reset failed",
        "unload: GSP mailbox0",
        "unload: BAR0 reads all-ones",
        "GSP-RM not confirmed stopped",
    ):
        if bad in serial_log:
            return False
    if "NV_RS_VFIO_RMMOD_OK" not in serial_log:
        return False
    # Only enforce GV100 GR teardown sentinel `4752001a 00000000` when GV100 GR bring-up ran.
    if "bringup note 475200" in serial_log:
        return "4752001a 00000000" in serial_log
    return True


def build_initramfs(
    guest_cmd: str,
    extra_modparams: str,
    driver: str,
    work: Path,
    initramfs_path: Path,
    vmlinuz_path: Path,
    mount_block: str = "",
    stage_virtio: bool = False,
    stock_kmods_dir: Optional[Path] = None,
    rust_ko: Optional[Path] = None,
    require_uvm: bool = False,
) -> Optional[Dict[str, Any]]:
    """Build the initramfs and a private copy of the kernel image in `work`; for the stock driver also
    stage its modules there and return their record (None for the Rust driver)."""
    fs = work / "root"
    if fs.exists():
        shutil.rmtree(fs)
    for d in ("bin", "dev", "etc", "proc", "sys", "tmp", "usr", "repo", "run", "kmods"):
        (fs / d).mkdir(parents=True, exist_ok=True)
    for link_name, target in (("lib", "usr/lib"), ("lib64", "usr/lib64"), ("sbin", "usr/sbin")):
        (fs / link_name).symlink_to(target)

    stage_busybox(fs)
    shutil.copy2("/etc/ld.so.cache", fs / "etc/ld.so.cache")

    kver = os.uname().release
    kbase = Path(f"/lib/modules/{kver}")
    builtin_file = kbase / "modules.builtin"
    builtin_lines = set(builtin_file.read_text().splitlines()) if builtin_file.exists() else set()
    staged_kmods: List[str] = []
    for mod_name, rel, required in KMODS_ORDER:
        kind, src = resolve_host_kmod_kind(kbase, rel, builtin_lines)
        if kind == "builtin":
            continue
        if kind == "missing" or src is None:
            if required:
                raise FileNotFoundError(
                    f"Missing host kernel module: {kbase / rel} (also checked .zst/.xz/.gz/builtin)"
                )
            continue
        ko_name = f"{mod_name}.ko"
        stage_host_kmod(kind, src, fs / "kmods" / ko_name)
        staged_kmods.append(ko_name)
    if driver == "stock":
        for mod_name, rel in STOCK_KMODS:
            kind, src = resolve_host_kmod_kind(kbase, rel, builtin_lines)
            if kind not in ("builtin", "missing") and src is not None:
                ko_name = f"{mod_name}.ko"
                stage_host_kmod(kind, src, fs / "kmods" / ko_name)
                staged_kmods.append(ko_name)
    if stage_virtio:
        # --extra-blk: the guest needs virtio_blk (and its deps) before it can mount the disk.
        # Absent on kernels that build these in, which is why each is best-effort.
        for mod_name, rel in OPTIONAL_KMODS:
            kind, src = resolve_host_kmod_kind(kbase, rel, builtin_lines)
            if kind not in ("builtin", "missing") and src is not None:
                stage_host_kmod(kind, src, fs / "kmods" / f"{mod_name}.ko")

    shutil.copyfile(f"/boot/vmlinuz-{kver}", vmlinuz_path)

    kmod_insmod_lines = "\n".join(f"insmod /kmods/{name}" for name in staged_kmods)
    stock = stage_stock_modules(stock_kmods_dir, kver, fs / "kmods/stock", require_uvm) if driver == "stock" else None
    if driver != "stock":
        if rust_ko is None:
            raise ValueError("the Rust driver needs its staged nvidia_rs.ko (stage_rust_module)")
        shutil.copyfile(rust_ko, fs / "kmods/nvidia_rs.ko")

    if driver == "stock":
        stock_dir_init = 'STOCK_DIR="/kmods/stock"'
        uvm_load = '( [ ! -f "$STOCK_DIR/nvidia-uvm.ko" ] || insmod "$STOCK_DIR/nvidia-uvm.ko" )'
        load_block = f"""
{stock_dir_init}
{stock_drm_preload_line(kver)}
insmod "$STOCK_DIR/nvidia.ko" {extra_modparams} && \\
{uvm_load} && \\
mark "NV_RS_VFIO_INSMOD_OK $GPU_BDFS stock" || {{ mark "NV_RS_VFIO_INSMOD_FAIL $GPU_BDFS stock"; dmesg | tail -n 40; poweroff -f; }}
mknod -m 666 /dev/nvidiactl c 195 255 2>/dev/null || true
i=0
while [ "$i" -lt "$GPU_COUNT" ]; do
    mknod -m 666 "/dev/nvidia$i" c 195 "$i" 2>/dev/null || true
    i=$((i + 1))
done
UVM_MAJ=$(awk '$2=="nvidia-uvm"{{print $1}}' /proc/devices)
[ -n "$UVM_MAJ" ] && mknod -m 666 /dev/nvidia-uvm c "$UVM_MAJ" 0 2>/dev/null || true
"""
        unload_block = """
rmmod nvidia_uvm 2>/dev/null || true
if rmmod nvidia; then mark "NV_RS_VFIO_RMMOD_OK"; else mark "NV_RS_VFIO_RMMOD_FAIL"; fi
"""
    else:
        load_block = f"""
if insmod /kmods/nvidia_rs.ko pci_target="$GPU_BDFS" runtime_engines=1 {extra_modparams}; then
    mark "NV_RS_VFIO_INSMOD_OK $GPU_BDFS"
else
    mark "NV_RS_VFIO_INSMOD_FAIL $GPU_BDFS"
    dmesg | tail -n 40
    poweroff -f
fi

# Expose standalone /dev/nvidia* character device nodes + /proc/driver/nvidia/params + /sys/module/nvidia*/initstate
touch /dev/nvidiactl /dev/nvidia-uvm
mount --bind /dev/nvidia-rs-rmapi-ctl /dev/nvidiactl
mount --bind /dev/nvidia-rs-uvm /dev/nvidia-uvm
ln -sf ../nvidiactl /dev/char/195:255
if [ -e /dev/nvidia-rs-modeset ]; then
    touch /dev/nvidia-modeset
    mount --bind /dev/nvidia-rs-modeset /dev/nvidia-modeset
    ln -sf ../nvidia-modeset /dev/char/195:254
fi
i=0
while [ "$i" -lt "$GPU_COUNT" ]; do
    if [ -e "/dev/nvidia-rs-rmapi-gpu$i" ]; then
        touch "/dev/nvidia$i"
        mount --bind "/dev/nvidia-rs-rmapi-gpu$i" "/dev/nvidia$i"
        ln -sf "../nvidia$i" "/dev/char/195:$i"
    fi
    i=$((i + 1))
done

mkdir -p /tmp/proc_driver/nvidia/gpus
for bdf in $GPU_BDF_LIST; do
    mkdir -p "/tmp/proc_driver/nvidia/gpus/$bdf"
done
printf 'ModifyDeviceFiles: 0\\nDeviceFileUID: 0\\nDeviceFileGID: 0\\nDeviceFileMode: 438\\n' > /tmp/proc_driver/nvidia/params
mount --bind /tmp/proc_driver /proc/driver

mkdir -p /tmp/sys_module/nvidia /tmp/sys_module/nvidia_uvm
echo live > /tmp/sys_module/nvidia/initstate
echo live > /tmp/sys_module/nvidia_uvm/initstate
mount --bind /tmp/sys_module /sys/module
"""
        unload_block = """
for bdf in $GPU_BDF_LIST; do
    echo "$bdf" > /sys/bus/pci/drivers/nvidia_rs/unbind 2>/dev/null || true
done
if rmmod nvidia_rs; then
    mark "NV_RS_VFIO_RMMOD_OK"
else
    mark "NV_RS_VFIO_RMMOD_FAIL"
fi
"""

    init_script = f"""#!/bin/busybox sh
/bin/busybox --install -s /bin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
mkdir -p /dev/pts /dev/shm /dev/char /tmp
mount -t devpts devpts /dev/pts
mount -t tmpfs -o mode=1777 tmpfs /dev/shm
mount -t tmpfs tmpfs /tmp

# Emit guest result markers via /dev/kmsg (booted with printk.devkmsg=on) so
# kernel log lines cannot split a marker on the shared serial console (#1648).
mark() {{ if [ -c /dev/kmsg ] && [ -w /dev/kmsg ]; then printf '<0>%s\n' "$*" > /dev/kmsg 2>/dev/null || echo "$*"; else echo "$*"; fi; }}

mark "NV_RS_VFIO_BOOT_OK"
{kmod_insmod_lines}

mount -t 9p -o trans=virtio,version=9p2000.L,ro,msize=1048576 hostusr /usr
{mount_block}
mount -t 9p -o trans=virtio,version=9p2000.L,ro,msize=1048576 repo /repo
export PATH="/bin:/usr/bin:/usr/sbin"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64"

mark "NV_RS_VFIO_PCI_DEVICES:"
ls -la /sys/bus/pci/devices/
GPU_BDF=""
GPU_BDFS=""
GPU_BDF_LIST=""
GPU_COUNT=0
for p in /sys/bus/pci/devices/*; do
    v=$(cat "$p/vendor" 2>/dev/null || true)
    d=$(cat "$p/device" 2>/dev/null || true)
    c=$(cat "$p/class" 2>/dev/null || true)
    case "$c" in
        0x03*) ;;
        *) continue ;;
    esac
    if [ "$v" = "0x10de" ]; then
        bdf=$(basename "$p")
        if [ -z "$GPU_BDF" ]; then
            GPU_BDF="$bdf"
            GPU_BDFS="$bdf"
        else
            GPU_BDFS="$GPU_BDFS,$bdf"
        fi
        GPU_BDF_LIST="$GPU_BDF_LIST $bdf"
        GPU_COUNT=$((GPU_COUNT + 1))
        mark "NV_RS_VFIO_FOUND_GPU $bdf vendor=$v device=$d class=$c index=$((GPU_COUNT - 1))"
    fi
done

if [ "$GPU_COUNT" -eq 0 ]; then
    mark "NV_RS_VFIO_ERROR no_nvidia_gpu_found"
    poweroff -f
fi
{load_block}
mark "NV_RS_VFIO_RUN_START"
{guest_cmd}
RC=$?
mark "NV_RS_VFIO_RUN_END rc=$RC"
{unload_block}
dmesg | grep -E 'unload: (falcon reset failed|GSP mailbox0|BAR0 reads all-ones)|GSP-RM not confirmed stopped|4752001a|BUG:|Oops:|Kernel panic' || true
dmesg | grep -E 'nvidia_rs|ga10x|NVRM|4752001a|BUG|Oops' | tail -n 120
sync
if dmesg | grep -q 'Waking up from system sleep state S3'; then
    reboot -f
else
    poweroff -f
fi
"""
    init_path = fs / "init"
    init_path.write_text(init_script)
    init_path.chmod(0o755)
    for tool in ("find", "cpio", "gzip"):  # each is checked here and its status below, before anything is bound
        if not shutil.which(tool):
            raise FileNotFoundError(f"{tool} is required to build the initramfs")
    # Three separate steps chained with &&: a pipeline returns only its last status, so a failing cpio followed by a
    # successful gzip would publish an empty or partial archive. stderr is kept (sh() raises with it).
    flist, raw = shlex.quote(str(initramfs_path) + ".files"), shlex.quote(str(initramfs_path) + ".cpio")
    sh(f"(cd {shlex.quote(str(fs))} && find . -print0 > {flist} && cpio --null -o -H newc < {flist} > {raw} "
       f"&& gzip -n -1 < {raw} > {shlex.quote(str(initramfs_path))}); rc=$?; rm -f {flist} {raw}; exit $rc")
    return stock


DEFAULT_PHYS_BITS_LIMIT = 39
DEFAULT_GUEST_CPU = f"host,host-phys-bits=on,host-phys-bits-limit={DEFAULT_PHYS_BITS_LIMIT}"


def _bar_sizes(bdf: str, sysfs: str) -> Iterable[int]:
    for line in Path(sysfs, bdf, "resource").read_text().splitlines()[:6]:
        start, end = (int(v, 16) for v in line.split()[:2])
        if end > start:
            yield end - start + 1


def hole64_gb_for(bdfs: list[str], *, sysfs: str = "/sys/bus/pci/devices") -> int:
    """Size in GiB of the guest 64-bit PCI hole: at least 64 GiB per GPU, and at least twice the
    sum of the GPUs' BAR sizes, rounded up to a power of two, so that each BAR fits at its
    natural alignment. A 128 GiB BAR1 (RTX PRO 6000 Blackwell Server Edition) needs 512 GiB."""
    floor = max(64, 64 * len(bdfs))
    total = 0
    for bdf in bdfs:
        try:
            for size in _bar_sizes(bdf, sysfs):
                total += size
        except (OSError, ValueError):
            continue
    need = 1 << max(0, (2 * total - 1).bit_length() - 30) if total else 0
    return max(floor, need)


def use_pcie_switch(bdfs: list[str], *, sysfs: str = "/sys/bus/pci/devices") -> bool:
    """SeaBIOS misplaces a 128 GiB BAR behind the x3130 switch, so guests with a GPU BAR
    larger than 64 GiB get one root port per GPU. A 64 GiB BAR1 (A100 40 GB) keeps the switch."""
    if len(bdfs) < 2:
        return False
    for bdf in bdfs:
        try:
            largest = max(_bar_sizes(bdf, sysfs), default=0)
        except (OSError, ValueError):
            continue
        if largest > (64 << 30):
            return False
    return True


def required_guest_phys_bits(*, ram_mb: int = 4096, hole64_gb: int = 64) -> int:
    """Minimum guest physical address width needed for RAM + aligned 64-bit PCI hole.

    Clamped to at least 39 bits (512 GiB) so single/small-GPU guests fit inside a 39-bit
    host DMAR aperture, while expanding automatically for large multi-GPU guests (e.g.
    8 GPUs -> 512 GiB PCI hole + 16 GiB RAM -> 40 bits / 1024 GiB)."""
    ram_gb = (max(0, ram_mb) + 1023) // 1024
    hole = max(0, hole64_gb)
    if hole > 0:
        # QEMU aligns the 64-bit PCI hole above guest RAM + 4 GiB low MMIO.
        hole_base = ((ram_gb + 4 + hole - 1) // hole) * hole
        top_gb = hole_base + hole
    else:
        top_gb = max(1, ram_gb + 4)
    bits = 30 + (top_gb - 1).bit_length()
    return max(DEFAULT_PHYS_BITS_LIMIT, bits)


def host_iommu_aperture_bits(bdfs: Iterable[str] = (), *, sys_class: str = "/sys/class/iommu",
                             sysfs: str = "/sys/bus/pci/devices") -> Optional[int]:
    """Return the minimum Intel VT-d aperture width of the units that own `bdfs`. AMD hosts
    return None and are not checked."""
    links = [Path(sysfs, bdf, "iommu") for bdf in bdfs]
    # Without an iommu link for every device the owners are unknown, so every unit counts.
    owners = {link.resolve().name for link in links} if links and all(link.exists() for link in links) else None
    widths = []
    for cap_path in Path(sys_class).glob("dmar*/intel-iommu/cap"):
        if owners is not None and cap_path.parent.parent.name not in owners:
            continue
        try:
            cap = int(cap_path.read_text(encoding="ascii").strip(), 16)
        except (OSError, ValueError):
            continue
        widths.append(((cap >> 16) & 0x3f) + 1)
    return min(widths, default=None)


def check_host_aperture(guest_bits: int, bdfs: Iterable[str] = (), *, sys_class: str = "/sys/class/iommu",
                        sysfs: str = "/sys/bus/pci/devices") -> None:
    aperture = host_iommu_aperture_bits(bdfs, sys_class=sys_class, sysfs=sysfs)
    if aperture is not None and guest_bits > aperture:
        raise RuntimeError(
            f"The {guest_bits}-bit guest RAM plus 64-bit PCI window does not fit the "
            f"{aperture}-bit host IOMMU aperture, so every BAR map would fail with "
            "VFIO_MAP_DMA EINVAL. Use fewer GPUs, lower NV_RS_VM_RAM_MB, or set "
            "NV_RS_VM_CPU to override."
        )


def guest_cpu(*, ram_mb: int = 4096, hole64_gb: int = 64) -> str:
    """Guest CPU model for the FW/VM.

    The physical address width is clamped to the host IOMMU aperture by default (39 bits
    for single/small-GPU guests), expanding only when the requested RAM + 64-bit PCI
    window requires more address space (such as 8-GPU guests). With host-phys-bits=on
    alone, q35 places the GPU's 64-bit BARs far above the aperture a 39-bit DMAR
    advertises, and every BAR map then fails with `VFIO_MAP_DMA ... EINVAL`.
    `phys-bits=39` is not a substitute: QEMU only warns about the mismatch and leaves the
    64-bit hole where it was. Override with NV_RS_VM_CPU."""
    override = os.environ.get("NV_RS_VM_CPU")
    if override is not None:
        return override
    limit_bits = required_guest_phys_bits(ram_mb=ram_mb, hole64_gb=hole64_gb)
    return f"host,host-phys-bits=on,host-phys-bits-limit={limit_bits}"


def build_qemu_cmd(
    bdfs: list[str],
    *,
    ram_mb: int,
    hole64_gb: int,
    root: Path,
    extra_args: list[str],
    vmlinuz: Path,
    initramfs: Path,
    cpu: str | None = None,
    rombar_off: bool = False,
    romfile: Optional[str] = None,
    pcie_switch: bool = True,
    acpi_ssdt: Optional[Path] = None,
    companions: Optional[Dict[str, List[str]]] = None,
    qemu: str = "qemu-system-x86_64",
    pidfile: Optional[Path] = None,
) -> list[str]:
    """Assemble the QEMU argument list. Pure (no syscalls) so the shape is unit-testable.

    QEMU is launched directly (the runner is root): it is our child, inherits the lock fds and
    receives our signals."""
    qemu_cmd = [
        qemu,
        "-machine", "q35,accel=kvm",
        "-cpu", cpu or guest_cpu(ram_mb=ram_mb, hole64_gb=hole64_gb),
        "-m", str(ram_mb),
        "-smp", "4",
        "-nodefaults",
        "-display", "none",
        "-serial", "stdio",
        "-monitor", "none",
        "-no-reboot",
        *(["-pidfile", str(pidfile)] if pidfile else []),
        "-nic", "none",
        "-global", f"q35-pcihost.pci-hole64-size={hole64_gb}G",
    ]
    if acpi_ssdt is not None:
        qemu_cmd += ["-acpitable", f"file={acpi_ssdt}"]
    comp_map = companions or {}
    if len(bdfs) >= 2 and pcie_switch:
        # Place the VFIO devices behind a common virtual PCIe switch so
        # direct PCIe BAR1 P2P is supported across every GPU pair in stock & Rust drivers.
        rp_arg = "pcie-root-port,id=rp0,slot=1,chassis=1"
        if acpi_ssdt is not None:
            rp_arg += ",bus=pcie.0,addr=1c.0"
        qemu_cmd += [
            "-device", rp_arg,
            "-device", "x3130-upstream,id=sw_up,bus=rp0",
        ]
        for idx, bdf in enumerate(bdfs):
            slot = idx + 1
            bus_id = f"sw_dn{idx}"
            comps = comp_map.get(bdf, [])
            qemu_cmd += [
                "-device", f"xio3130-downstream,id={bus_id},bus=sw_up,slot={slot},chassis={slot + 1}",
            ]
            qemu_cmd += vfio_slot_device_args(bdf, comps, bus_id, rombar_off=rombar_off, romfile=romfile)
    else:
        for idx, bdf in enumerate(bdfs):
            slot = idx + 1
            rp_id = f"rp{idx}"
            rp_arg = f"pcie-root-port,id={rp_id},slot={slot},chassis={slot}"
            if acpi_ssdt is not None and idx == 0:
                rp_arg += ",bus=pcie.0,addr=1c.0"
            comps = comp_map.get(bdf, [])
            qemu_cmd += [
                "-device", rp_arg,
            ]
            qemu_cmd += vfio_slot_device_args(bdf, comps, rp_id, rombar_off=rombar_off, romfile=romfile)
    qemu_cmd += [
        # Read-only on the QEMU side AND in the guest mount: the guest alone could remount rw.
        "-virtfs", f"local,path={root},mount_tag=repo,security_model=none,readonly=on",
        "-virtfs", "local,path=/usr,mount_tag=hostusr,security_model=none,readonly=on",
        *extra_args,
        "-kernel", str(vmlinuz),
        "-initrd", str(initramfs),
        "-append", "console=ttyS0 rdinit=/init panic=-1 nokaslr pci=realloc ignore_loglevel printk.devkmsg=on",
    ]
    return qemu_cmd


def guest_devices(qemu_cmd: Sequence[str], romfile: Optional[str] = None) -> List[str]:
    """The -machine and -device values of a QEMU command: which host card sits at which slot of which virtual
    root port or switch port, i.e. what fixes the guest PCI addresses. Recorded in `config` so a comparison can
    tell that two arms gave the same guest address to the same card. The staged ROM path differs in every run
    directory, so it is recorded as `<staged-rom>` (its bytes are compared through `romfile_sha256`)."""
    staged = f"romfile={romfile.replace(',', ',,')}" if romfile else None
    return [v.replace(staged, "romfile=<staged-rom>") if staged else v
            for a, v in zip(qemu_cmd, qemu_cmd[1:], strict=False) if a in ("-machine", "-device")]


STOP_LOG_BUFFER_MAX = 4 * 1024 * 1024  # output kept in memory while QEMU is being stopped; the rest is dropped


def run_qemu_streaming(
    cmd: Sequence[str],
    log_out: Path,
    timeout: float,
    digest: Any = None,
    pass_fds: Sequence[int] = (),
    flag: Optional["SignalFlag"] = None,
    on_start: Any = None,
) -> Tuple[str, Optional[int], bool]:
    """Run QEMU and stream stdout+stderr directly to `log_out` with fsync so guest dmesg
    survives a mid-VM host panic or power loss. `digest` (a hashlib object) receives exactly the
    bytes written to the log, so a report can bind the log content it was derived from.

    Ownership: `proc` is None until Popen succeeds (inside the try); whatever exists in the
    `finally` is reaped there (TERM, bounded wait, KILL, bounded wait) and, if it is still alive,
    QemuStillRunning replaces whatever was propagating. `flag.check()` is read right before Popen
    and once per 0.25 s loop pass, nowhere else; the stop path never reads it and every wait in it
    is bounded."""
    if not (math.isfinite(timeout) and timeout > 0):
        raise ValueError(f"timeout must be a positive finite number, got {timeout!r}")
    chunks: List[bytes] = []
    timed_out = False
    rc: Optional[int] = None
    deadline = time.monotonic() + timeout
    fd_ = os.open(log_out, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    proc: Optional[subprocess.Popen] = None
    with os.fdopen(fd_, "wb", buffering=0) as log_f:
        def _write_all(buf: bytes) -> None:
            view = memoryview(buf)
            while view:
                written = log_f.write(view)
                if not written:
                    raise OSError("short write (0 bytes) persisting QEMU serial log")
                if digest is not None:
                    digest.update(view[:written])  # only bytes that reached the log
                view = view[written:]
            os.fsync(log_f.fileno())

        def _drain_available(fd: int, wait_s: float = 0.0, stop_at: Optional[float] = None) -> bool:
            """Read and fsync any available bytes from `fd`; return False on EOF."""
            while True:
                if stop_at is not None:
                    rem = stop_at - time.monotonic()
                    if rem <= 0.0:
                        return True
                    wait_s = min(wait_s, rem)
                r, _, _ = select.select([fd], [], [], wait_s)
                if not r:
                    return True
                data = os.read(fd, 4096)
                if not data:
                    return False
                chunks.append(data)
                _write_all(data)
                wait_s = 0.0

        stop_tried = [False]

        def _read_late(fd: int, late: bytearray, wait_s: float, stop_at: Optional[float]) -> bool:
            """Stop path: read what QEMU printed into the bounded buffer `late`, NO log write and no fsync (a stalled
            log disk must not delay KILL). Bytes past the bound are read and dropped so QEMU never blocks on the
            pipe. Returns False on EOF."""
            while True:
                if stop_at is not None:
                    rem = stop_at - time.monotonic()
                    if rem <= 0.0:
                        return True
                    wait_s = min(wait_s, rem)
                r, _, _ = select.select([fd], [], [], wait_s)
                if not r:
                    return True
                data = os.read(fd, 4096)
                if not data:
                    return False
                late += data[:max(0, STOP_LOG_BUFFER_MAX - len(late))]
                wait_s = 0.0

        def _stop(p: subprocess.Popen, drain_output: bool) -> None:
            """TERM, bounded wait, KILL, bounded wait. Never reads the signal flag. Tried once only. Output printed
            while stopping is held in a bounded buffer and written to the log only once QEMU is reaped (or KILLed
            and waited for): the TERM and KILL deadlines never wait for log storage."""
            late = bytearray()
            stop_tried[0] = True
            if p.stdout is None:
                raise RuntimeError("QEMU was started without a serial pipe")
            if p.poll() is None:
                try:
                    p.terminate()
                except OSError:
                    pass
                term_deadline = time.monotonic() + QEMU_TERM_WAIT_S
                while p.poll() is None and time.monotonic() < term_deadline:
                    if drain_output:
                        try:
                            if not _read_late(p.stdout.fileno(), late, min(0.1, max(0.0, term_deadline - time.monotonic())),
                                              term_deadline):
                                drain_output = False  # serial closed: keep the TERM grace, wait on the process
                        except OSError:
                            drain_output = False  # unreadable pipe: keep stopping, stop reading
                    else:
                        try:
                            p.wait(timeout=max(0.0, term_deadline - time.monotonic()))
                        except subprocess.TimeoutExpired:
                            pass
                        break
            if p.poll() is None:
                try:
                    p.kill()
                except OSError:
                    pass
                try:
                    p.wait(timeout=QEMU_KILL_WAIT_S)
                except subprocess.TimeoutExpired:
                    pass
            if drain_output:
                try:
                    _read_late(p.stdout.fileno(), late, 0.0, None)
                except OSError:
                    pass
            if late:  # QEMU is reaped or abandoned: only now may the log write block
                try:
                    chunks.append(bytes(late))
                    _write_all(bytes(late))
                except OSError:
                    pass

        try:
            if flag is not None:
                flag.check()
            proc = subprocess.Popen(
                list(cmd),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                pass_fds=tuple(pass_fds),  # e.g. the PCI lock fds: held as long as QEMU lives
            )
            if on_start is not None:
                on_start(proc.pid)
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            while True:
                if flag is not None:
                    flag.check()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    _stop(proc, drain_output=True)
                    break
                ready, _, _ = select.select([fd], [], [], min(0.25, remaining))
                if ready:
                    data = os.read(fd, 4096)
                    if not data:
                        break
                    chunks.append(data)
                    _write_all(data)
                elif proc.poll() is not None:
                    _drain_available(fd, 0.0)
                    break
            if not timed_out:
                # The serial stream closed but QEMU may live on: keep polling the signal flag and the process
                # in one loop, under the same deadline.
                while rc is None:
                    if flag is not None:
                        flag.check()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        timed_out = True
                        _stop(proc, drain_output=True)
                        break
                    try:
                        rc = proc.wait(timeout=min(0.25, remaining))
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            if proc is not None:
                if proc.poll() is None and not stop_tried[0]:
                    _stop(proc, drain_output=False)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.poll() is None:  # KILL did not take: report it, never claim QEMU is gone
                    raise QemuStillRunning(proc.pid)
    return b"".join(chunks).decode(errors="replace"), rc, timed_out


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def run_self_check() -> int:
    """Offline unit test suite verifying VFIO runner helpers without touching any GPU (-O safe)."""
    # 1. IOMMU group validation: single-device V100 and consumer multifunction GPU pass; unrelated fails.
    _check(validate_iommu_group("0000:b3:00.0", ["0000:b3:00.0"]) == ["0000:b3:00.0"], "single V100 group")
    _check(
        validate_iommu_group(
            "0000:01:00.0",
            ["0000:01:00.1", "0000:01:00.0", "0000:01:00.2", "0000:01:00.3"],
        ) == ["0000:01:00.0", "0000:01:00.1", "0000:01:00.2", "0000:01:00.3"],
        "multifunction consumer GPU group",
    )
    try:
        validate_iommu_group("0000:01:00.0", ["0000:01:00.0", "0000:02:00.0"])
        raise AssertionError("expected unrelated PCI device in IOMMU group to fail")
    except RuntimeError:
        pass

    # 1b. The GPU's own upstream PCI-to-PCI bridge (the root port, found as the parent of
    # the GPU's BDF in sysfs) sharing the group is accepted; a non-bridge device, and a
    # bridge that is NOT that specific parent, on a different slot are both still refused.
    # bindable_members() must never include the accepted bridge.
    with tempfile.TemporaryDirectory() as td:
        sys_root = Path(td)
        pci_root = sys_root / "devices/pci0000:00"
        real_parent = pci_root / "0000:00:01.0"
        gpu_dir = real_parent / "0000:01:00.0"
        gpu_dir.mkdir(parents=True)
        (real_parent / "class").write_text("0x060400\n")
        bus_devices = sys_root / "bus/pci/devices"
        bus_devices.mkdir(parents=True)
        gpu_fn1_dir = real_parent / "0000:01:00.1"
        gpu_fn1_dir.mkdir()
        (bus_devices / "0000:00:01.0").symlink_to(real_parent)
        (bus_devices / "0000:01:00.0").symlink_to(gpu_dir)
        (bus_devices / "0000:01:00.1").symlink_to(gpu_fn1_dir)

        _check(
            validate_iommu_group(
                "0000:01:00.0",
                ["0000:00:01.0", "0000:01:00.0", "0000:01:00.1"],
                sys_root=sys_root,
            ) == ["0000:00:01.0", "0000:01:00.0", "0000:01:00.1"],
            "GPU's own upstream root-port bridge accepted alongside its slot",
        )
        _check(
            bindable_members(
                "0000:01:00.0", ["0000:00:01.0", "0000:01:00.0", "0000:01:00.1"]
            ) == ["0000:01:00.0", "0000:01:00.1"],
            "bindable_members never includes the accepted bridge",
        )

        # A different bridge, same class, elsewhere on the bus -- NOT 0000:01:00.0's parent.
        other_bridge = pci_root / "0000:00:03.0"
        other_bridge.mkdir(parents=True)
        (other_bridge / "class").write_text("0x060400\n")
        (bus_devices / "0000:00:03.0").symlink_to(other_bridge)
        try:
            validate_iommu_group(
                "0000:01:00.0",
                ["0000:00:03.0", "0000:01:00.0", "0000:01:00.1"],
                sys_root=sys_root,
            )
            raise AssertionError("expected an unrelated bridge (not the GPU's parent) to still fail")
        except RuntimeError:
            pass

        other = pci_root / "0000:02:00.0"
        other.mkdir(parents=True)
        (other / "class").write_text("0x020000\n")  # Ethernet controller, not a bridge
        (bus_devices / "0000:02:00.0").symlink_to(other)
        try:
            validate_iommu_group(
                "0000:01:00.0",
                ["0000:00:01.0", "0000:01:00.0", "0000:02:00.0"],
                sys_root=sys_root,
            )
            raise AssertionError("expected non-bridge unrelated device to still fail")
        except RuntimeError:
            pass

    # 2. QEMU vfio-pci device argument generation with --rombar-off and --romfile.
    _check(build_vfio_device_arg("0000:01:00.0", "rp0") == "vfio-pci,host=0000:01:00.0,bus=rp0", "basic vfio arg")
    _check(
        build_vfio_device_arg("0000:01:00.0", "rp0", rombar_off=True)
        == "vfio-pci,host=0000:01:00.0,bus=rp0,rombar=0",
        "rombar=0 arg",
    )
    _check(
        build_vfio_device_arg("0000:01:00.0", "sw_dn0", rombar_off=True, romfile="/tmp/vbios.rom")
        == "vfio-pci,host=0000:01:00.0,bus=sw_dn0,rombar=0,romfile=/tmp/vbios.rom",
        "romfile arg",
    )
    _check(
        build_vfio_device_arg("0000:01:00.0", "rp0", romfile="/tmp/gpu,backup.rom")
        == "vfio-pci,host=0000:01:00.0,bus=rp0,romfile=/tmp/gpu,,backup.rom",
        "comma-escaped romfile arg",
    )

    # 3. Clean unload verification across GV100, Maxwell/Pascal, GSP-RM, and shutdown/Oops errors.
    _check(
        evaluate_clean_unload("rust", "bringup note 47520001\nbringup note 4752001a 00000000\nNV_RS_VFIO_RMMOD_OK"),
        "GV100 clean unload",
    )
    _check(
        not evaluate_clean_unload("rust", "bringup note 47520001\nNV_RS_VFIO_RMMOD_OK"),
        "GV100 missing teardown sentinel must fail",
    )
    _check(
        evaluate_clean_unload("rust", "Pascal GP102 ready\nNV_RS_VFIO_RMMOD_OK"),
        "Maxwell/Pascal clean unload without GV100 sentinel",
    )
    _check(
        check_clean_unload("Pascal GP102 ready\nNV_RS_VFIO_RMMOD_OK", "rust"),
        "check_clean_unload delegates to unified evaluate_clean_unload",
    )
    _check(
        not evaluate_clean_unload("rust", "ga10x: GSP-RM up\nunload: falcon reset failed\nNV_RS_VFIO_RMMOD_OK"),
        "GSP shutdown error must fail",
    )
    _check(
        not evaluate_clean_unload("rust", "GSP-RM up\nBUG: unable to handle\nNV_RS_VFIO_RMMOD_OK"),
        "kernel BUG must fail",
    )

    # 4. Compressed & built-in kmod resolution + staging.
    with tempfile.TemporaryDirectory() as td:
        kbase = Path(td)
        (kbase / "kernel/net/9p").mkdir(parents=True)
        gz_src = kbase / "kernel/net/9p/9pnet.ko.gz"
        with gzip.open(gz_src, "wb") as f:
            f.write(b"\x7fELFfake-kmod")
        kind, src = resolve_host_kmod_kind(kbase, "kernel/net/9p/9pnet.ko", set())
        _check(kind == "gz" and src == gz_src, "gz kmod resolution")
        out_ko = kbase / "9pnet.ko"
        stage_host_kmod(kind, src, out_ko)
        _check(out_ko.read_bytes() == b"\x7fELFfake-kmod", "gz kmod staging")
        _check(
            resolve_host_kmod_kind(kbase, "kernel/fs/9p/9p.ko", {"kernel/fs/9p/9p.ko"}) == ("builtin", None),
            "builtin kmod resolution",
        )
        _check(
            resolve_host_kmod_kind(kbase, "kernel/fs/missing.ko", set()) == ("missing", None),
            "missing kmod resolution",
        )

    # 5. Active /dev/nvidia* holder scan: detects holders, tolerates vanishing pids, fails closed on errors.
    with tempfile.TemporaryDirectory() as td:
        proc = Path(td)
        # Disappearing process (pid dir without fd/) is tolerated.
        (proc / "100").mkdir()
        # Clean process with non-nvidia fd.
        (proc / "101/fd").mkdir(parents=True)
        os.symlink("/dev/null", proc / "101/fd/0")
        _check(find_nvidia_dev_holders(proc) == [], "clean proc has no holders")

        # Process holding /dev/nvidia0 is detected.
        (proc / "102/fd").mkdir(parents=True)
        (proc / "102/comm").write_text("python3\n")
        os.symlink("/dev/nvidia0", proc / "102/fd/3")
        _check(
            find_nvidia_dev_holders(proc) == [(102, "python3", "/dev/nvidia0")],
            "detect /dev/nvidia0 holder",
        )

        # Exited main thread (empty leader fd/) with live worker thread holding /dev/nvidia0.
        (proc / "104/fd").mkdir(parents=True)
        (proc / "104/comm").write_text("worker\n")
        (proc / "104/task/104/fd").mkdir(parents=True)
        (proc / "104/task/105/fd").mkdir(parents=True)
        os.symlink("/dev/nvidia0", proc / "104/task/105/fd/4")
        _check(
            sorted(find_nvidia_dev_holders(proc))
            == [
                (102, "python3", "/dev/nvidia0"),
                (104, "worker", "/dev/nvidia0"),
            ],
            "detect worker thread holder",
        )

        # Non-symlink or unreadable fd/ fails closed instead of silently skipping.
        (proc / "103").mkdir()
        (proc / "103/fd").write_text("not-a-dir")
        try:
            find_nvidia_dev_holders(proc)
            raise AssertionError("expected unreadable fd entry to fail closed")
        except RuntimeError as exc:
            _check("Incomplete /dev/nvidia* holder scan" in str(exc), "fail closed error message")

        # Unreadable worker thread task/<tid>/fd also fails closed.
        (proc / "103/fd").unlink()
        (proc / "105/fd").mkdir(parents=True)
        (proc / "105/task/106").mkdir(parents=True)
        (proc / "105/task/106/fd").write_text("not-a-dir")
        try:
            find_nvidia_dev_holders(proc)
            raise AssertionError("expected unreadable worker fd entry to fail closed")
        except RuntimeError as exc:
            _check("Incomplete /dev/nvidia* holder scan" in str(exc), "worker fail closed error message")

        # 6. Live streaming serial logger persists output immediately and handles timeouts.
        stream_log = Path(td) / "stream.log"
        out, rc, timed_out = run_qemu_streaming(
            [sys.executable, "-c", "import sys; print('line1'); sys.stdout.flush(); print('line2')"],
            stream_log,
            timeout=5.0,
        )
        _check(not timed_out and rc == 0 and "line1" in out and "line2" in out, "streaming normal exit")
        _check(stream_log.read_text() == out, "streaming log is the captured output")

        timeout_log = Path(td) / "timeout.log"
        out_t, rc_t, timed_out_t = run_qemu_streaming(
            [sys.executable, "-c", "import sys, time; print('before_hang'); sys.stdout.flush(); time.sleep(5)"],
            timeout_log,
            timeout=0.4,
        )
        _check(timed_out_t and rc_t is None and "before_hang" in out_t, "streaming timeout capture")
        _check("before_hang" in timeout_log.read_text(), "streaming timeout persisted to disk")

    # 7. NVIDIA GPU device guard: accepts NVIDIA VGA/3D + NVIDIA HDA sibling; rejects NVMe/NIC/non-display/foreign sibling.
    with tempfile.TemporaryDirectory() as td:
        sysfs = Path(td)
        for bdf, vendor, cls in (
            ("0000:26:00.0", "0x10de\n", "0x030000\n"),
            ("0000:26:00.1", "0x10de\n", "0x040300\n"),
            ("0000:01:00.0", "0x144d\n", "0x010802\n"),
            ("0000:26:00.2", "0x8086\n", "0x020000\n"),
        ):
            d = sysfs / "bus/pci/devices" / bdf
            d.mkdir(parents=True)
            (d / "vendor").write_text(vendor)
            (d / "class").write_text(cls)
        validate_nvidia_gpu_device("0000:26:00.0", ["0000:26:00.0", "0000:26:00.1"], sys_root=sysfs)
        for bad_bdf, bad_members in (
            ("0000:01:00.0", None),
            ("0000:26:00.1", None),
            ("0000:26:00.0", ["0000:26:00.0", "0000:26:00.2"]),
        ):
            try:
                validate_nvidia_gpu_device(bad_bdf, bad_members, sys_root=sysfs)
                raise AssertionError(f"expected rejection for {bad_bdf} / {bad_members}")
            except RuntimeError:
                pass

        _check(find_audio_sibling_bdf("0000:26:00.0", sys_root=sysfs) == "0000:26:00.1", "find NVIDIA HDA .1 sibling")
        _check(find_audio_sibling_bdf("0000:01:00.0", sys_root=sysfs) is None, "absent .1 sibling returns None")
        _check(find_audio_sibling_bdf("0000:26:00.1", sys_root=sysfs) is None, "non-.0 BDF returns None")
        _check(
            build_vfio_device_arg("0000:26:00.0", "rp0", rombar_off=True, addr="00.0", multifunction=True)
            == "vfio-pci,host=0000:26:00.0,bus=rp0,addr=00.0,multifunction=on,rombar=0",
            "multifunction GPU vfio arg",
        )
        _check(
            build_vfio_device_arg("0000:26:00.1", "rp0", addr="00.1")
            == "vfio-pci,host=0000:26:00.1,bus=rp0,addr=00.1",
            "HDA sibling vfio arg",
        )

    print(json.dumps({"self_check": "PASS", "checks": 8}, indent=2))
    return 0


# The pending "prepare" report (set by _main right after its first publish, cleared right before the
# hardware phase): any exit in between is published as its final state, so a stale "started" never remains.
_PREPARE: Dict[str, Any] = {}


# The message of the last ap.error(): SystemExit carries only the exit code 2, which is no reason.
_REFUSAL = ""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Any:
        global _REFUSAL
        _REFUSAL = message
        super().error(message)


def _finish_prepare(state: str, error: str, children: Sequence[Dict[str, Any]] = ()) -> None:
    """Final report for an exit before the hardware phase. A host step stuck in the kernel (`children`)
    is reported as errored with its PIDs and keeps the workspace it may still be writing to."""
    if not _PREPARE:
        return
    if children:
        state = "errored"
        if "workspace" in _PREPARE:
            _PREPARE["workspace"].keep = True
    try:
        publish_json(_PREPARE["report"], {**_PREPARE["ident"], "state": state, "passed": False, "error": error,
                                          "live_children": list(children)})
    except Exception as exc:  # noqa: BLE001 - best effort: the exit status still tells the parent
        print(f"could not publish the {state} report: {exc}", file=sys.stderr)
    _PREPARE.clear()


def _refuse_hardware(report_out: Path, ident: Dict[str, Any], error: str) -> None:
    """Final `refused` for a failure after the hardware-phase publish and before run_lifecycle: no lock was
    held by a child, nothing was unbound, no QEMU exists."""
    try:
        publish_json(report_out, {**ident, "phase": "hardware", "state": "refused", "passed": False,
                                  "live_children": [], "error": error})
    except Exception as exc:  # noqa: BLE001 - best effort
        print(f"could not publish the refused report: {exc}", file=sys.stderr)


def main() -> int:
    flag = SignalFlag()
    try:
        return _main(flag)
    except Interrupted as exc:  # before the hardware phase: nothing was locked, unbound or started
        _finish_prepare("interrupted", f"signal {exc.signum}")
        print(f"interrupted by signal {exc.signum} before the run started", file=sys.stderr)
        return 128 + exc.signum
    except (SystemExit, Exception) as exc:
        if isinstance(exc, QemuStillRunning):  # HostStepStuck in the initramfs build: PIDs, not text, say what lives
            _finish_prepare("errored", str(exc), exc.children)
            raise
        if flag.signum and _PREPARE:  # a signal beats an exception (a host tool may have died of the same Ctrl-C)
            _finish_prepare("interrupted", f"signal {flag.signum}")
            print(f"interrupted by signal {flag.signum} before the run started", file=sys.stderr)
            return 128 + flag.signum
        if not isinstance(exc, SystemExit):
            _finish_prepare("refused", f"{type(exc).__name__}: {exc}")
            raise
        _finish_prepare("refused", _REFUSAL or (str(exc.code) if exc.code not in (None, 0) else "exited"))
        raise
    finally:
        flag.restore()


def _main(flag: SignalFlag, sys_root: Path = Path("/sys"), taint_file: Path = Path("/proc/sys/kernel/tainted")) -> int:
    ap = _Parser(description="Run nvidia_rs.ko or stock nvidia.ko on one or more VFIO-passed GPUs inside a disposable QEMU/KVM VM")
    ap.add_argument("--self-check", action="store_true", help="Run offline unit tests without touching any GPU")
    ap.add_argument(
        "--bdf",
        action="append",
        default=None,
        help="Host PCI BDF to pass through (may be repeated; default: 0000:b3:00.0)",
    )
    ap.add_argument("--driver", choices=("rust", "stock"), default="rust", help="Driver to load inside the VM")
    ap.add_argument("--expect-stock-version", default=None, metavar="VER",
                    help="refuse (before the lock and any unbind) unless the stock nvidia.ko the guest loads has this version")
    ap.add_argument("--out-dir", default=None, metavar="DIR",
                    help="this run's own output directory (serial.log, report.json); it must not exist yet. "
                    "It must resolve outside the checkout under a trusted ancestry. Default: a fresh mkdtemp under /var/tmp")
    ap.add_argument("--timeout", type=int, default=90, help="QEMU wall-clock timeout in seconds")
    ap.add_argument(
        "--home-mount",
        metavar="PATH",
        help="also share PATH read-only into the guest as 9p tag 'hosthome' at the same path "
        "(for large model/pack trees); off by default",
    )
    ap.add_argument(
        "--extra-blk",
        metavar="DEV[:MOUNTPOINT]",
        action="append",
        default=[],
        help="attach a raw block device read-only as virtio-blk and mount it in the guest "
        "(9p is single-threaded and far too slow for multi-GiB model loads); repeatable",
    )
    ap.add_argument("--modparams", default="", help="Extra kernel module parameters")
    ap.add_argument("--rombar-off", action="store_true", help="Pass rombar=0 to QEMU vfio-pci (recommended on Turing+ consumer cards)")
    ap.add_argument("--romfile", default=None, help="Optional dumped VBIOS ROM file passed via romfile=<path> to QEMU vfio-pci")
    ap.add_argument("--pass-audio", action="store_true", help="Also pass through each GPU's validated NVIDIA HD Audio (.1) PCI sibling as multifunction")
    ap.add_argument("--force-unbind", action="store_true", help="Allow unbinding stock nvidia even if /dev/nvidia* holders exist")
    ap.add_argument(
        "--require-uvm",
        action="store_true",
        help="--driver stock: refuse a stock module source without nvidia-uvm.ko (always required for an "
        "automatically selected source; set by the parity tool for its default UVM suite)",
    )
    ap.add_argument(
        "--stock-kmods-dir",
        default=None,
        help="Directory holding stock nvidia.ko / nvidia-uvm.ko (or .ko.zst/.xz/.gz) for --driver stock",
    )
    ap.add_argument(
        "--acpi-pr3",
        action="store_true",
        help="Inject a synthetic ACPI SSDT with _PR3/_PR0/_S0W/_DSW on root port 00:1c.0 for guest RTD3 testing",
    )
    ap.add_argument(
        "--with-companions",
        action="store_true",
        help="Pass through same-slot IOMMU companion functions (e.g. .1 HDA audio) as multifunction VFIO devices",
    )
    ap.add_argument(
        "--cmd",
        default=DEFAULT_GUEST_CMD,
        help="Command to execute inside the guest VM ($GPU_BDF is the first GPU BDF, $GPU_BDFS is comma-separated)",
    )
    args = ap.parse_args()
    if args.timeout <= 0:
        ap.error("--timeout must be a positive number of seconds")
    for opt in ("cmd", "expect_stock_version", "romfile", "home_mount", "stock_kmods_dir", "out_dir"):
        if getattr(args, opt, None) == "":  # an unset shell variable must not read as "option not given"
            ap.error(f"--{opt.replace('_', '-')} must not be empty")
    if any(not e.partition(":")[0] for e in args.extra_blk):
        ap.error("--extra-blk must name a source")
    if args.stock_kmods_dir and args.driver != "stock":
        ap.error("--stock-kmods-dir requires --driver stock")
    if args.self_check:
        return run_self_check()
    why = root_refusal()
    if why:
        ap.error(why)
    flag.install()  # first thing in the live path, before any workspace exists; record-only
    bdfs = args.bdf if args.bdf else ["0000:b3:00.0"]
    args.bdf = bdfs
    if args.acpi_pr3 and len(bdfs) > 1:
        ap.error("--acpi-pr3 supports a single --bdf (the SSDT powers only the first root port)")
    taint = int(taint_file.read_text().strip())
    if taint & 128:
        print(f"ABORT: host kernel has oops taint bit set ({taint})")
        return 1

    tag = "-".join(b.replace(":", "_").replace(".", "_") for b in bdfs) + f"-{args.driver}"
    # Phase A: every input is validated here, before any lock, build or unbind.
    why = validate_inputs(args, sys_root)
    if why:
        ap.error(why)
    home_real: Optional[str] = None
    if args.home_mount:  # resolved ONCE: the overlap check and the QEMU export below both use this path
        home_real = os.path.realpath(args.home_mount)
        why = trusted_dir_problem(Path(home_real))
        if why:
            ap.error(f"--home-mount {args.home_mount}: not a trusted directory ({why})")
        if "," in home_real:
            ap.error(f"--home-mount resolves to {home_real!r}, which contains a comma (a QEMU option separator)")
    try:
        run_dir = make_out_dir(args.out_dir, tag, [home_real] if home_real else [], acpitable=bool(args.acpi_pr3))
    except ValueError as exc:
        ap.error(str(exc))
    print(f"run directory: {run_dir}", flush=True)
    log_out = run_dir / "serial.log"
    report_out = run_dir / "report.json"
    run_id = uuid.uuid4().hex
    # First report of the live path: nothing below has touched the lock, a unbind or QEMU, and a reader
    # may rely on that for as long as phase is "prepare".
    ident0 = {"run_id": run_id, "driver": args.driver, "bdfs": bdfs, "log": str(log_out), "phase": "prepare",
              "live_children": []}
    publish_json(report_out, {**ident0, "state": "started", "passed": False})
    _PREPARE.update(report=report_out, ident=ident0)
    flag.check()
    # Scratch space (initramfs, kernel copy, staged stock modules, PR3 table) inside the 0700 run
    # directory; removed when the run ends, kept while QEMU may still be using it.
    out_dir = run_dir / "work"
    out_dir.mkdir(mode=0o700)
    workspace = Workspace(out_dir)
    _PREPARE["workspace"] = workspace
    atexit.register(workspace.remove)
    initramfs_path = out_dir / "initramfs.cpio.gz"
    vmlinuz_path = out_dir / "vmlinuz"

    mount_lines = []
    extra_args = []
    block_index = 0
    if args.home_mount:
        home = os.path.abspath(args.home_mount)
        extra_args += ["-virtfs", f"local,path={home_real},mount_tag=hosthome,security_model=none,readonly=on"]
        qhome = shlex.quote(home)
        mount_lines += [f"mkdir -p {qhome}",
                        f"mount -t 9p -o trans=virtio,version=9p2000.L,ro,msize=1048576 hosthome {qhome}"]
    for spec in args.extra_blk:
        dev, _, mp = spec.partition(":")
        # Distinct default mountpoints: two disks both at /mnt/extra would hide each other.
        mp = mp or f"/mnt/extra{block_index}"
        qmp = shlex.quote(mp)
        extra_args += ["-drive", f"file={dev},format=raw,if=virtio,readonly=on,cache=writeback"]
        # virtio-blk enumerates in attach order as vda, vdb, ...; the guest needs the driver
        # loaded first when the host kernel builds it as a module.
        mount_lines += ["insmod /kmods/virtio_blk.ko 2>/dev/null || true",
                        f"mkdir -p {qmp}",
                        f"mount -t ext4 -o ro,noload /dev/vd{chr(ord('a') + block_index)} {qmp}"]
        block_index += 1
    mount_block = "\n".join(mount_lines)

    hole64_gb = hole64_gb_for(bdfs)
    ram_mb = int(os.environ.get("NV_RS_VM_RAM_MB") or max(4096, 2048 * len(bdfs)))
    if os.environ.get("NV_RS_VM_CPU") is None:
        check_host_aperture(required_guest_phys_bits(ram_mb=ram_mb, hole64_gb=hole64_gb), bdfs)
    stock_kmods_dir = Path(args.stock_kmods_dir) if args.stock_kmods_dir else None
    rust_module = stage_rust_module(out_dir / "rust") if args.driver == "rust" else None
    stock = build_initramfs(
        args.cmd,
        args.modparams,
        args.driver,
        out_dir,
        initramfs_path,
        vmlinuz_path,
        mount_block,
        bool(args.extra_blk),
        stock_kmods_dir=stock_kmods_dir,
        rust_ko=out_dir / "rust/nvidia_rs.ko" if rust_module else None,
        require_uvm=args.require_uvm or args.cmd == DEFAULT_GUEST_CMD,  # only a custom --cmd may go without UVM
    )
    stock_version = stock["version"] if stock else None
    if stock and not stock["uvm_loaded"]:
        print("NOTE: nvidia-uvm.ko is not in the chosen stock module directory; the guest runs WITHOUT UVM "
              "(recorded as stock.uvm_loaded=false in the report)", flush=True)
    if args.expect_stock_version and stock_version != args.expect_stock_version:
        ap.error(f"stock nvidia.ko is {stock_version}, expected {args.expect_stock_version} (host phase: nothing was locked or unbound)")
    flag.check()

    acpi_ssdt: Optional[Path] = None
    if args.acpi_pr3:
        acpi_ssdt = out_dir / "pr3-ssdt.aml"
        acpi_ssdt.write_bytes(build_pr3_ssdt_aml())  # private 0700 dir: nobody else can pre-place a link

    # The binding plans decide what is passed through, locked and bound: QEMU's companion functions come from
    # the same plans (never a second sysfs read), and ensure_all_vfio_bound re-checks them under the lock.
    audio_bdfs: Dict[str, str] = {}
    if args.pass_audio:  # a separately grouped .1 joins the plan (locked, bound, recorded); an in-group one is already in it
        audio_bdfs = {b: a for b in bdfs if (a := find_audio_sibling_bdf(b, sys_root))}
    plans = validate_vfio_targets(bdfs, force_unbind=args.force_unbind, sys_root=sys_root, audio_bdfs=audio_bdfs or None)
    lock_set = sorted({d for plan in plans for d in plan} | set(bdfs))
    companions: Dict[str, List[str]] = {}
    if args.with_companions:
        companions = {bdf: [m for m in plan if m != bdf] for bdf, plan in zip(bdfs, plans, strict=True)}
        both = sorted(b for b in bdfs if any(b in c for o, c in companions.items() if o != b))
        if both:  # one host function must go to one guest device: QEMU would be given it twice
            ap.error(f"{', '.join(both)} requested as a target and also as a companion of another target with "
                     "--with-companions; request one function per slot (host phase: nothing was locked or unbound)")
    elif audio_bdfs:  # --pass-audio alone attaches only the HDA function, not the other same-slot functions
        companions = {b: [a] for b, a in audio_bdfs.items()}
    pidfile = run_dir / "qemu.pid"
    rom_copy: Optional[Path] = None
    rom_sha256: Optional[str] = None
    if args.romfile:
        rom_copy = out_dir / "vbios.rom"
        rom_sha256 = stage_rom(args.romfile, rom_copy)
    qemu_cmd = build_qemu_cmd(
        bdfs,
        ram_mb=ram_mb,
        hole64_gb=hole64_gb,
        root=ROOT,
        extra_args=extra_args,
        vmlinuz=vmlinuz_path,
        initramfs=initramfs_path,
        rombar_off=args.rombar_off,
        romfile=str(rom_copy) if rom_copy else None,
        pcie_switch=use_pcie_switch(bdfs),
        acpi_ssdt=acpi_ssdt,
        companions=companions,
        pidfile=pidfile,
    )
    flag.check()

    base = {
        "bdf": bdfs[0] if len(bdfs) == 1 else ",".join(bdfs),
        "bdfs": bdfs,
        "driver": args.driver,
        "log": str(log_out),
        "qemu_pidfile": str(pidfile),  # QEMU writes its own PID here: a dead runner's report still names it
        "stock_module_version": stock_version,
        "stock": stock,
        "rust_module": rust_module,
        "provenance_note": PROVENANCE_NOTE,
        # What this arm ran, so an offline comparison can refuse arms that did not run the same thing.
        "config": {
            "cmd": args.cmd,
            "modparams": args.modparams,
            "acpi_pr3": bool(args.acpi_pr3),
            "with_companions": bool(args.with_companions),
            "pass_audio": bool(args.pass_audio),
            "rombar_off": bool(args.rombar_off),
            "romfile": bool(args.romfile),  # the path stays out of the compared configuration; the bytes are hashed
            "romfile_sha256": rom_sha256,  # hash of the private copy QEMU was given
            "home_mount": args.home_mount,
            "extra_blk": list(args.extra_blk),
            "ram_mb": ram_mb,
            "cpu": os.environ.get("NV_RS_VM_CPU"),
            # Host-derived inputs of the effective experiment (the checkout the guest sees, read-only, is identified by `tree`).
            "cpu_effective": os.environ.get("NV_RS_VM_CPU") or guest_cpu(ram_mb=ram_mb, hole64_gb=hole64_gb),
            "hole64_gb": hole64_gb,
            "pcie_switch": bool(use_pcie_switch(bdfs)),
            "guest_devices": guest_devices(qemu_cmd, str(rom_copy) if rom_copy else None),
            "kernel_sha256": file_sha256(str(vmlinuz_path)),
            "tree": tree_identity(),
            "ignored_inputs": ignored_inputs(),
            "host_userspace": host_userspace_digests(),
            "host_firmware": host_firmware_digests(),
            "home_mount_stat": path_stat(home_real),  # the directory QEMU exports, not a second lookup of the typed path
            "extra_blk_stat": [path_stat(e.partition(":")[0]) for e in args.extra_blk],
        },
    }

    unknown = [k for k, v in (("tree", base["config"]["tree"]), ("ignored_inputs", base["config"]["ignored_inputs"]),
                              ("host_userspace", base["config"]["host_userspace"]),
                              ("host_firmware", base["config"]["host_firmware"]))
               if not all_known_and_equal(v, v) or (k == "tree" and not isinstance(v, dict))]
    if unknown:  # no run can pass with an unknown identity: stop before anything is locked or unbound
        names = [p for k in unknown for p in unknown_paths(base["config"][k])][:5]
        ap.error(f"the identity of {', '.join(unknown)} is unknown (git failed, or a file could not be read"
                 f"{'; unreadable: ' + ', '.join(names) if names else ''}); "
                 "such a run could not pass, so nothing was locked or unbound")

    live_ko = base["config"]["ignored_inputs"].get(LIVE_RUST_MODULE)
    if rust_module and live_ko != rust_module["sha256"]:  # rebuilt between staging and the digest: the guest would load another module
        ap.error(f"the staged nvidia_rs.ko ({rust_module['sha256']}) is not the live {LIVE_RUST_MODULE} ({live_ko}); "
                 "it was rebuilt while the run was prepared, nothing was locked or unbound")

    # Last step of "prepare": from the next line on, the lock, the unbinds and QEMU may be touched.
    publish_json(report_out, {"run_id": run_id, **base, "phase": "hardware", "state": "started", "passed": False,
                              "live_children": []})
    _PREPARE.clear()
    try:
        lock_fds = lock_all(lock_set, sys_root)
    except ValueError as exc:
        _refuse_hardware(report_out, {"run_id": run_id, **base}, str(exc))
        ap.error(str(exc))
    HOST_STEP_FDS[:] = lock_fds

    phase: Dict[str, Any] = {"bindings": []}

    def _guest_started(pid: int) -> None:
        # No report I/O between Popen and the first signal/deadline check; the PID is in `qemu_pidfile`.
        phase["guest"] = True

    def do_run() -> Dict[str, Any]:
        flag.check()
        # Staging, builds and digests ran since the first taint check; AGENTS.md section 2: no GPU work after an oops.
        check_oops_taint(taint_file, "the first unbind")
        ensure_all_vfio_bound(bdfs, force_unbind=args.force_unbind, sys_root=sys_root, flag=flag,
                              record=phase["bindings"], expect_plans=plans, taint_file=taint_file,
                         audio_bdfs=audio_bdfs or None)
        check_oops_taint(taint_file, "launching QEMU", phase["bindings"])  # the last switch may have oopsed
        t0 = time.monotonic()
        log_digest = hashlib.sha256()
        out, rc, timed_out = run_qemu_streaming(
            qemu_cmd, log_out, args.timeout, digest=log_digest, pass_fds=lock_fds,
            flag=flag, on_start=_guest_started)
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        run_rc = None
        for line in out.splitlines():
            s_ = line.strip()
            if "NV_RS_VFIO_RUN_END rc=" in s_:
                tail = s_.split("NV_RS_VFIO_RUN_END rc=", 1)[1].split()  # empty when the stream was cut at "rc="
                try:
                    run_rc = int(tail[0]) if tail else None
                except ValueError:
                    pass
        summaries = parse_suite_summaries(out)
        clean_unload = check_clean_unload(out, args.driver)
        rmmod_ok = "NV_RS_VFIO_RMMOD_OK" in out
        booted = "NV_RS_VFIO_BOOT_OK" in out
        # The checkout is a live read-only export: an edit while the guest ran is not the experiment recorded.
        tree_after = tree_identity()
        tree_unchanged = tree_known_and_equal(base["config"]["tree"], tree_after)
        ignored_after = ignored_inputs()
        ignored_unchanged = all_known_and_equal(base["config"]["ignored_inputs"], ignored_after)
        host_after = {"host_userspace": host_userspace_digests(), "host_firmware": host_firmware_digests()}
        host_unchanged = all_known_and_equal({k: base["config"][k] for k in host_after}, host_after)
        why_not = [n for n, ok in (("tree", tree_unchanged), ("ignored_inputs", ignored_unchanged),
                                   ("host_inputs", host_unchanged)) if not ok]
        inputs_ok = tree_unchanged and ignored_unchanged and host_unchanged  # tree_unchanged stays about the checkout
        try:  # a host oops while the guest ran (an unreadable taint counts) is no pass
            check_oops_taint(taint_file, "publishing the verdict", phase["bindings"])
            host_oops = False
        except RuntimeError:
            host_oops = True
        passed = booted and (not timed_out) and (rc == 0) and (run_rc == 0) and rmmod_ok and clean_unload and (
            suites_passed(summaries)
        ) and inputs_ok and not host_oops
        return {
            "passed": passed,
            "booted": booted,
            "elapsed_ms": elapsed_ms,
            "timed_out": timed_out,
            "qemu_rc": rc,
            "guest_run_rc": run_rc,
            "rmmod_ok": rmmod_ok,
            "clean_unload": clean_unload,
            "suite_result": summaries[-1] if summaries else None,
            "log_sha256": log_digest.hexdigest(),
            "tree_unchanged": tree_unchanged,
            "tree_after": tree_after,
            "ignored_inputs_after": ignored_after,
            "ignored_inputs_unchanged": ignored_unchanged,
            "host_inputs_after": host_after,
            "host_inputs_unchanged": host_unchanged,
            "host_oops_or_unknown_taint": host_oops,
            "inputs_changed_or_unknown": why_not,  # which identity made the run not pass, when it did not
        }

    try:
        report = run_lifecycle(report_out, run_id, base, do_run, flag=flag, phase=phase, workspace=workspace)
    finally:  # QEMU or a stuck step holds its own copies of the lock fds, so the lock outlives these
        HOST_STEP_FDS.clear()
        for fd in lock_fds:
            os.close(fd)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
