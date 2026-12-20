#!/usr/bin/env python3
"""[M10 fork for Fedora hosts: .ko.xz modules, /usr/lib64, longer dmesg]
Disposable VFIO QEMU/KVM VM runner for testing nvidia_rs.ko on a real physical Tesla V100.

Passes a single IOMMU-isolated V100 (default 0000:b3:00.0) into a lightweight QEMU/KVM VM
running the exact host kernel (5.15.0-204-generic) + 9p mounts of /usr and the repo, loads
kernel-open/nvidia_rs.ko inside the VM, runs cuda-parity-suite (or any custom command), and
powers off the VM.

If nvidia_rs.ko oopses, deadlocks, or panics inside the VM, only the disposable VM exits (~3s);
the host kernel stays 100% untainted and never needs a reboot.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "target/vm-vfio"
FS = OUT / "root"
VMLINUZ = ROOT / "target/vm/vmlinuz"
INITRAMFS = OUT / "initramfs.cpio.gz"
LOG_OUT = ROOT / "reports/vfio-guest-serial.log"
REPORT_OUT = ROOT / "reports/vfio-guest-result.json"

# M10 fork: Fedora ships .ko.xz modules and builds some of these in; resolved at runtime.
KMODS_ORDER = ["netfs", "9pnet", "9pnet_virtio", "9p"]
STOCK_KMODS = ["nvidia", "nvidia_uvm"]


def host_module(name: str, dest_dir: Path) -> str | None:
    """Copy (decompressing .xz/.zst) a host module into dest_dir; None if built in."""
    path = subprocess.run(["modinfo", "-n", name], text=True, capture_output=True).stdout.strip()
    if not path or path == "(builtin)":
        return None
    base = os.path.basename(path)
    for ext in (".xz", ".zst"):
        if base.endswith(ext):
            base = base[: -len(ext)]
    out = dest_dir / base
    if path.endswith(".xz"):
        sh(f"xz -dc {path} > {out}")
    elif path.endswith(".zst"):
        sh(f"zstd -dqc {path} > {out}")
    else:
        shutil.copy2(path, out)
    return out.name


def sh(cmd: str, check: bool = True, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, text=True, capture_output=True, check=check, timeout=timeout)


def ensure_vfio_bound(bdf: str) -> None:
    iommu_dir = Path(f"/sys/bus/pci/devices/{bdf}/iommu_group/devices")
    if not iommu_dir.exists():
        raise RuntimeError(f"{bdf} has no IOMMU group (is intel_iommu=on active?)")
    members = sorted(p.name for p in iommu_dir.iterdir())
    if members != [bdf]:
        raise RuntimeError(f"{bdf} IOMMU group is not isolated: {members}")

    drv_link = Path(f"/sys/bus/pci/devices/{bdf}/driver")
    if drv_link.exists():
        drv = drv_link.resolve().name
        if drv == "vfio-pci":
            return
        sh(f"echo {bdf} | sudo tee /sys/bus/pci/drivers/{drv}/unbind >/dev/null")

    sh(f"echo vfio-pci | sudo tee /sys/bus/pci/devices/{bdf}/driver_override >/dev/null")
    sh(f"echo {bdf} | sudo tee /sys/bus/pci/drivers/vfio-pci/bind >/dev/null")


def build_initramfs(guest_cmd: str, extra_modparams: str, driver: str, out_dir: Path, initramfs_path: Path) -> None:
    fs = out_dir / "root"
    if fs.exists():
        shutil.rmtree(fs)
    for d in ("bin", "dev", "etc", "proc", "sys", "tmp", "usr", "repo", "run", "kmods"):
        (fs / d).mkdir(parents=True, exist_ok=True)
    for link_name, target in (("lib", "usr/lib"), ("lib64", "usr/lib64"), ("sbin", "usr/sbin")):
        (fs / link_name).symlink_to(target)

    shutil.copy2("/usr/bin/busybox", fs / "bin/busybox")
    shutil.copy2("/etc/ld.so.cache", fs / "etc/ld.so.cache")

    kver = os.uname().release
    kmod_lines = []
    for name in KMODS_ORDER:
        got = host_module(name, fs / "kmods")
        if got:
            kmod_lines.append(f"insmod /kmods/{got}")
    stock_dir = fs / "kmods" / "stock"
    stock_dir.mkdir(exist_ok=True)
    if driver == "stock" or os.environ.get("GUEST_WARM_STOCK") == "1":
        for name in STOCK_KMODS:
            host_module(name, stock_dir)

    if not VMLINUZ.exists():
        VMLINUZ.parent.mkdir(parents=True, exist_ok=True)
        sh(f"sudo -n cat /boot/vmlinuz-{kver} > {VMLINUZ}")

    if driver == "stock":
        load_block = f"""
STOCK_DIR="/kmods/stock"
insmod "$STOCK_DIR/nvidia.ko" {extra_modparams} && \\
insmod "$STOCK_DIR/nvidia-uvm.ko" && \\
echo "NV_RS_VFIO_INSMOD_OK $GPU_BDFS stock" || {{ echo "NV_RS_VFIO_INSMOD_FAIL $GPU_BDFS stock"; dmesg | tail -n 40; poweroff -f; }}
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
if rmmod nvidia; then echo "NV_RS_VFIO_RMMOD_OK"; else echo "NV_RS_VFIO_RMMOD_FAIL"; fi
"""
    else:
        warm = ""
        if os.environ.get("GUEST_WARM_STOCK") == "1":
            warm = """
# M10 exploration: let stock nvidia.ko POST (devinit) the freshly reset die, then unload it.
echo "NV_RS_VFIO_WARM_START"
insmod /kmods/stock/nvidia.ko && echo "WARM insmod ok"
mknod -m 666 /dev/nvidiactl c 195 255 2>/dev/null
i=0; while [ "$i" -lt "$GPU_COUNT" ]; do mknod -m 666 "/dev/nvidia$i" c 195 "$i" 2>/dev/null; i=$((i + 1)); done
grep "^nvidia" /proc/modules
# Every die must be opened (and so POSTed) by stock; our driver on an un-POSTed die froze the host.
# Stock 580.196 sometimes oopses in rm_init_adapter here (NULL deref in nv_open_q, hwtest 29ch/29cn)
# and the guest then hangs until the host timeout: give up after 90 s so the run can be retried.
(LD_LIBRARY_PATH=/usr/lib64 /usr/bin/nvidia-smi -L > /tmp/warm-smi.txt 2>&1; echo done > /tmp/warm-smi.rc) &
w=0; while [ ! -e /tmp/warm-smi.rc ] && [ "$w" -lt 90 ]; do sleep 1; w=$((w + 1)); done
if [ ! -e /tmp/warm-smi.rc ]; then
    echo "NV_RS_VFIO_WARM_HUNG after ${w}s"; dmesg | grep -a -m1 "BUG:"; poweroff -f
fi
WARM_SEEN=$(tee /dev/console < /tmp/warm-smi.txt | grep -c "^GPU ")
grep "^nvidia" /proc/modules; ls -l /proc/*/fd 2>/dev/null | grep -c nvidia
rmmod nvidia_uvm 2>/dev/null
i=0; until rmmod nvidia 2>/dev/null; do i=$((i+1)); [ $i -ge 20 ] && break; sleep 1; done
grep -q "^nvidia " /proc/modules && echo "WARM rmmod FAILED" || echo "WARM rmmod ok after $i retries"
rm -f /dev/nvidiactl; i=0; while [ "$i" -lt "$GPU_COUNT" ]; do rm -f "/dev/nvidia$i"; i=$((i + 1)); done
if [ "$WARM_SEEN" -ne "$GPU_COUNT" ]; then
    echo "NV_RS_VFIO_WARM_INCOMPLETE stock saw $WARM_SEEN of $GPU_COUNT GPUs; not loading nvidia_rs"
    poweroff -f
fi
echo "NV_RS_VFIO_WARM_END $WARM_SEEN"
"""
        load_block = warm + f"""
if insmod /repo/kernel-open/nvidia_rs.ko pci_target="$GPU_BDFS" runtime_engines=1 {extra_modparams}; then
    echo "NV_RS_VFIO_INSMOD_OK $GPU_BDFS"
else
    echo "NV_RS_VFIO_INSMOD_FAIL $GPU_BDFS"
    dmesg | tail -n 40
    poweroff -f
fi

# Expose standalone /dev/nvidia* character device nodes + /proc/driver/nvidia/params + /sys/module/nvidia*/initstate
touch /dev/nvidiactl /dev/nvidia-uvm
mount --bind /dev/nvidia-rs-rmapi-ctl /dev/nvidiactl
mount --bind /dev/nvidia-rs-uvm /dev/nvidia-uvm
ln -sf ../nvidiactl /dev/char/195:255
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
    echo "NV_RS_VFIO_RMMOD_OK"
else
    echo "NV_RS_VFIO_RMMOD_FAIL"
fi
"""

    kmod_block = "\n".join(kmod_lines)
    init_script = f"""#!/bin/busybox sh
/bin/busybox --install -s /bin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
mkdir -p /dev/pts /dev/shm /dev/char /tmp
mount -t devpts devpts /dev/pts
mount -t tmpfs -o mode=1777 tmpfs /dev/shm
mount -t tmpfs tmpfs /tmp

echo "NV_RS_VFIO_BOOT_OK"
{kmod_block}

mount -t 9p -o trans=virtio,version=9p2000.L,ro,msize=1048576 hostusr /usr
# Optional read-only host /data (GUEST_DATA_9P=1): models and tuned llama.cpp builds.
if grep -q hostdata /sys/bus/virtio/drivers/9pnet_virtio/*/mount_tag 2>/dev/null; then
    mkdir -p /data && mount -t 9p -o trans=virtio,version=9p2000.L,ro,msize=1048576 hostdata /data
fi
mount -t 9p -o trans=virtio,version=9p2000.L,msize=1048576 repo /repo
export PATH="/bin:/usr/bin:/usr/sbin"
export LD_LIBRARY_PATH="{os.environ.get('GUEST_LD_LIBRARY_PATH', '/usr/lib64:/usr/local/cuda/lib64')}"

echo "NV_RS_VFIO_PCI_DEVICES:"
ls -la /sys/bus/pci/devices/
GPU_BDF=""
GPU_BDFS=""
GPU_BDF_LIST=""
GPU_COUNT=0
for p in /sys/bus/pci/devices/*; do
    v=$(cat "$p/vendor" 2>/dev/null || true)
    d=$(cat "$p/device" 2>/dev/null || true)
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
        echo "NV_RS_VFIO_FOUND_GPU $bdf vendor=$v device=$d index=$((GPU_COUNT - 1))"
    fi
done

if [ "$GPU_COUNT" -eq 0 ]; then
    echo "NV_RS_VFIO_ERROR no_nvidia_gpu_found"
    poweroff -f
fi
echo "NV_RS_VFIO_PRE_START"
{os.environ.get('GUEST_PRE_CMD', 'true')}
echo "NV_RS_VFIO_PRE_END"
{load_block}
echo "NV_RS_VFIO_RUN_START"
{guest_cmd}
RC=$?
echo "NV_RS_VFIO_RUN_END rc=$RC"
{unload_block}
echo "NV_RS_VFIO_POST_START"
{os.environ.get('GUEST_POST_CMD', 'true')}
echo "NV_RS_VFIO_POST_END"
echo "NV_RS_VFIO_DMESG_BEGIN"
dmesg | grep -v -E '9p|virtio|ACPI|pci 0000:00|e820|BIOS' | tail -n 600
echo "NV_RS_VFIO_DMESG_END"
sync
poweroff -f
"""
    init_path = fs / "init"
    init_path.write_text(init_script)
    init_path.chmod(0o755)
    sh(f"(cd {fs} && find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > {initramfs_path})")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run nvidia_rs.ko or stock nvidia.ko on one or more VFIO-passed V100s inside a disposable QEMU/KVM VM")
    ap.add_argument(
        "--bdf",
        action="append",
        default=None,
        help="Host PCI BDF to pass through (may be repeated; default: 0000:b3:00.0)",
    )
    ap.add_argument("--driver", choices=("rust", "stock"), default="rust", help="Driver to load inside the VM")
    ap.add_argument("--timeout", type=int, default=90, help="QEMU wall-clock timeout in seconds")
    ap.add_argument("--modparams", default="", help="Extra kernel module parameters")
    ap.add_argument(
        "--cmd",
        default='/repo/target/hardware-hello/cuda-parity-suite /repo/target/hardware-hello/native_hello.sm70.cubin "$GPU_BDF"',
        help="Command to execute inside the guest VM ($GPU_BDF is the first GPU BDF, $GPU_BDFS is comma-separated)",
    )
    args = ap.parse_args()
    bdfs = args.bdf if args.bdf else ["0000:b3:00.0"]

    taint = int(Path("/proc/sys/kernel/tainted").read_text().strip())
    if taint & 128:
        print(f"ABORT: host kernel has oops taint bit set ({taint})")
        return 1

    tag = "-".join(b.replace(":", "_").replace(".", "_") for b in bdfs) + f"-{args.driver}"
    out_dir = OUT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    initramfs_path = out_dir / "initramfs.cpio.gz"
    log_out = ROOT / f"reports/vfio-guest-{tag}.log"
    report_out = ROOT / f"reports/vfio-guest-{tag}.json"

    for bdf in bdfs:
        ensure_vfio_bound(bdf)
    build_initramfs(args.cmd, args.modparams, args.driver, out_dir, initramfs_path)

    hole64_gb = max(64, 64 * len(bdfs))
    ram_mb = int(os.environ.get("GUEST_RAM_MB", max(4096, 2048 * len(bdfs))))
    qemu_cmd = [
        "sudo", "-n", "qemu-system-x86_64",
        # GUEST_VIOMMU=1: an emulated VT-d in front of the VFIO devices (guest DMA domains, IOVAs).
        "-machine", "q35,accel=kvm" + (",kernel-irqchip=split" if os.environ.get("GUEST_VIOMMU") == "1" else ""),
        # GUEST_PHYS_BITS_LIMIT=40 keeps the guest's 64-bit BARs below 1 TiB, where a Maxwell
        # sysmem PTE can reach them; the host IOMMU then maps them to the real (46-bit) BARs.
        "-cpu", "host,host-phys-bits=on" + (
            f",host-phys-bits-limit={os.environ['GUEST_PHYS_BITS_LIMIT']}"
            if os.environ.get("GUEST_PHYS_BITS_LIMIT") else ""),
        "-m", str(ram_mb),
        "-smp", "4",
        "-nodefaults",
        "-display", "none",
        "-serial", "stdio",
        "-monitor", "none",
        "-no-reboot",
        "-nic", "none",
        "-global", f"q35-pcihost.pci-hole64-size={hole64_gb}G",
    ]
    if os.environ.get("GUEST_VIOMMU") == "1":
        qemu_cmd += ["-device", "intel-iommu,intremap=on,caching-mode=on"]
    if len(bdfs) >= 2:
        # Place all multi-GPU VFIO devices behind a common virtual PCIe switch so
        # direct PCIe BAR1 P2P is supported across every GPU pair in stock & Rust drivers.
        qemu_cmd += [
            "-device", "pcie-root-port,id=rp0,slot=1,chassis=1",
            "-device", "x3130-upstream,id=sw_up,bus=rp0",
        ]
        for idx, bdf in enumerate(bdfs):
            slot = idx + 1
            qemu_cmd += [
                "-device", f"xio3130-downstream,id=sw_dn{idx},bus=sw_up,slot={slot},chassis={slot + 1}",
                "-device", f"vfio-pci,host={bdf},bus=sw_dn{idx}",
            ]
    else:
        for idx, bdf in enumerate(bdfs):
            slot = idx + 1
            qemu_cmd += [
                "-device", f"pcie-root-port,id=rp{idx},slot={slot},chassis={slot}",
                "-device", f"vfio-pci,host={bdf},bus=rp{idx}",
            ]
    qemu_cmd += [
        "-virtfs", f"local,path={ROOT},mount_tag=repo,security_model=none",
        "-virtfs", "local,path=/usr,mount_tag=hostusr,security_model=none,readonly=on",
        "-kernel", str(VMLINUZ),
        "-initrd", str(initramfs_path),
        "-append", "console=ttyS0 rdinit=/init panic=-1 nokaslr pci=realloc log_buf_len=32M iomem=relaxed"
        + (" intel_iommu=on" if os.environ.get("GUEST_VIOMMU") == "1" else ""),
    ]
    model_disk = os.environ.get("GUEST_MODEL_DISK")
    if model_disk:
        # Read-only raw virtio disk (/dev/vda in the guest): one large file read far faster
        # than over 9p (~87 MB/s, hwtest 29cg).
        qemu_cmd += ["-drive", f"file={model_disk},format=raw,readonly=on,if=virtio,cache=writeback"]
    if os.environ.get("GUEST_DATA_9P") == "1":
        qemu_cmd += ["-virtfs", "local,path=/data,mount_tag=hostdata,security_model=none,readonly=on"]

    # QEMU runs under sudo, so the kill subprocess.run does on timeout only hits sudo and the
    # root QEMU survived (hwtest 29cn): record its pid and stop it explicitly.
    qemu_pidfile = f"/tmp/nv-rs-qemu-{os.getpid()}.pid"
    qemu_cmd += ["-pidfile", qemu_pidfile]
    def stop_qemu() -> None:
        sh(f"sudo -n kill $(sudo -n cat {qemu_pidfile})", check=False)
        for _ in range(60):
            if sh(f"sudo -n kill -0 $(sudo -n cat {qemu_pidfile}) 2>/dev/null", check=False).returncode != 0:
                return
            time.sleep(1)
        sh(f"sudo -n kill -9 $(sudo -n cat {qemu_pidfile})", check=False)

    # Stream the console so a guest that reports a hung warm step (stock oops; it often
    # cannot power itself off) is stopped at once instead of at the full timeout.
    t0 = time.monotonic()
    timed_out = False
    lines: list[str] = []
    proc = subprocess.Popen(qemu_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace")
    def reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)
            if "NV_RS_VFIO_WARM_HUNG" in line:
                threading.Thread(target=lambda: (time.sleep(5), stop_qemu()), daemon=True).start()
    rt = threading.Thread(target=reader, daemon=True)
    rt.start()
    try:
        proc.wait(timeout=args.timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        stop_qemu()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    rt.join(timeout=10)
    out = "".join(lines)
    rc = None if timed_out else proc.returncode
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)

    log_out.write_text(out)
    run_rc = None
    suite_json = None
    for line in out.splitlines():
        s = line.strip()
        if "NV_RS_VFIO_RUN_END rc=" in s:
            tail = s.split("NV_RS_VFIO_RUN_END rc=", 1)[1].split()[0]
            try:
                run_rc = int(tail)
            except ValueError:
                pass
        elif s.startswith("{") and s.endswith("}") and '"passed":' in s:
            try:
                suite_json = json.loads(s)
            except json.JSONDecodeError:
                pass

    clean_unload = ("4752001a 00000000" in out) if args.driver == "rust" else True
    rmmod_ok = "NV_RS_VFIO_RMMOD_OK" in out
    passed = (not timed_out) and (rc == 0) and (run_rc == 0) and rmmod_ok and clean_unload and (
        suite_json is None or suite_json.get("passed") is True
    )
    report = {
        "passed": passed,
        "bdf": bdfs[0] if len(bdfs) == 1 else ",".join(bdfs),
        "bdfs": bdfs,
        "driver": args.driver,
        "elapsed_ms": elapsed_ms,
        "timed_out": timed_out,
        "qemu_rc": rc,
        "guest_run_rc": run_rc,
        "rmmod_ok": rmmod_ok,
        "clean_unload": clean_unload,
        "suite_result": suite_json,
        "log": str(log_out),
    }
    report_out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
