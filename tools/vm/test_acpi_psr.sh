#!/bin/sh
# SPDX-License-Identifier: MIT
# Requires QEMU/KVM, ACPICA iasl, a static BusyBox and matching x86-64 kernel headers/image.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
KERNEL_BUILD=${KERNEL_OUTPUT:-${SYSOUT:-${SYSSRC:-/lib/modules/$(uname -r)/build}}}
VMLINUX=${NV_RS_VMLINUZ:-/usr/lib/modules/$(uname -r)/vmlinuz}
BUSYBOX=${BUSYBOX:-$(command -v busybox.static || command -v busybox)}
IASL=${IASL:-iasl}
FIXTURE="$ROOT/tests/acpi-psr-guest"

mkdir -p "$ROOT/target"
OUT=$(mktemp -d "$ROOT/target/acpi-psr-guest.XXXXXXXX")
trap 'rm -rf -- "$OUT"' 0
mkdir -p "$OUT/module" "$OUT/root/bin" "$OUT/root/dev" "$OUT/root/proc"
cp "$FIXTURE/probe.c" "$ROOT/kernel-open/nvidia/acpi_power_adapter.c" \
   "$ROOT/kernel-open/nvidia/acpi_power_adapter.h" "$ROOT/kernel-open/nvidia/pci_adapter.h" \
   "$ROOT/kernel-open/nvidia/nv_rs_wq.h" "$OUT/module/"
cat > "$OUT/module/Makefile" <<'EOF'
obj-m := nvrs_psr_test.o
nvrs_psr_test-y := probe.o acpi_power_adapter.o
EOF
if [ -z "${LLVM+x}" ] && grep -q '^CONFIG_CC_IS_CLANG=y$' "$KERNEL_BUILD/.config"; then
    export LLVM=1
fi
make -C "$KERNEL_BUILD" M="$OUT/module" modules
"$IASL" -p "$OUT/psr" "$FIXTURE/psr.asl"
cp "$OUT/module/nvrs_psr_test.ko" "$OUT/root/"
cp "$BUSYBOX" "$OUT/root/bin/busybox"
cat > "$OUT/root/init" <<'EOF'
#!/bin/busybox sh
/bin/busybox mount -t proc proc /proc
/bin/busybox mount -t devtmpfs devtmpfs /dev
if /bin/busybox insmod /nvrs_psr_test.ko && /bin/busybox rmmod nvrs_psr_test; then
    echo NV_RS_PSR_RESAMPLE_UNLOADED > /dev/kmsg
fi
EOF
cat "$ROOT/tools/vm/guest_poweroff.sh" >> "$OUT/root/init"
echo guest_poweroff >> "$OUT/root/init"
chmod +x "$OUT/root/init"
(
    cd "$OUT/root"
    find . -print0 > "$OUT/files"
    cpio --null -o -H newc < "$OUT/files" > "$OUT/initramfs.cpio"
)
gzip -n "$OUT/initramfs.cpio"

status=0
timeout 55 qemu-system-x86_64 -machine q35,accel=kvm -cpu host -smp 2 -m 768 \
    -nodefaults -display none -serial stdio -monitor none -no-reboot \
    -kernel "$VMLINUX" -initrd "$OUT/initramfs.cpio.gz" \
    -append 'console=ttyS0 rdinit=/init panic=-1 loglevel=7 module.sig_enforce=0 printk.devkmsg=on' \
    -device edu,addr=01.0 -device edu,addr=02.0 \
    -acpitable "file=$OUT/psr.aml" > "$OUT/serial.log" 2>&1 || status=$?
cat "$OUT/serial.log"
[ "$status" -eq 0 ]
if grep -Eq '(^|] )NV_RS_VM_FAIL_POWEROFF|Kernel panic - not syncing:' "$OUT/serial.log"; then
    exit 1
fi
grep -q 'NV_RS_PSR_RESAMPLE_PASS' "$OUT/serial.log"
grep -Eq '(^|] )NV_RS_PSR_RESAMPLE_UNLOADED[[:space:]]*$' "$OUT/serial.log"
