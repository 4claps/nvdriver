#!/bin/bash
# Host-native bring-up of several M10 dies under nvidia_rs. Each die is warmed by stock ON ITS
# OWN (bind -> nvidia-smi -> unbind), since the stock oops was only ever seen with several dies
# opened together; then the stock stack is unloaded and nvidia_rs loads with all of them.
# Usage: tools/host/load-host.sh DIE...   Undo: tools/host/unload-host.sh DIE (per die).
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
KO=$REPO/kernel-open/nvidia_rs.ko
say() { echo "HN $*"; }
pgrep -x qemu-system-x86 >/dev/null && { say "ABORT qemu running"; exit 1; }
grep -q "^nvidia_rs " /proc/modules && { say "ABORT nvidia_rs already loaded"; exit 1; }
[ "$(modinfo -F vermagic $KO | cut -d" " -f1)" = "$(uname -r)" ] || { say "ABORT vermagic"; exit 1; }
systemctl stop nvidia-persistenced 2>/dev/null
LIST=""
for DIE in "$@"; do
  BDF=0000:$DIE:00.0; DEV=/sys/bus/pci/devices/$BDF
  drv=$(basename "$(readlink $DEV/driver)" 2>/dev/null)
  [ -n "$drv" ] && echo $BDF > /sys/bus/pci/drivers/$drv/unbind
  echo nvidia > $DEV/driver_override
  # Stock refuses to load with no free GPU, so it is loaded once the first die is released.
  if ! grep -q "^nvidia " /proc/modules; then
    modprobe nvidia || { say "ABORT modprobe nvidia"; exit 1; }
  fi
  [ "$(basename "$(readlink $DEV/driver)" 2>/dev/null)" = nvidia ] || echo $BDF > /sys/bus/pci/drivers/nvidia/bind     || { say "ABORT stock bind $BDF"; exit 1; }
  out=$(timeout 90 nvidia-smi -L 2>&1); rc=$?
  echo "$out"
  [ $rc = 0 ] && echo "$out" | grep -q "Tesla M10" || { say "ABORT stock warm $BDF rc=$rc"; exit 1; }
  echo $BDF > /sys/bus/pci/drivers/nvidia/unbind
  echo nvidia_rs > $DEV/driver_override
  say "warmed $BDF (was $drv)"
  LIST="${LIST:+$LIST,}$BDF"
done
for m in nvidia_drm nvidia_modeset nvidia_uvm nvidia; do
  grep -q "^$m " /proc/modules || continue
  i=0; until rmmod $m 2>/dev/null; do i=$((i+1)); [ $i -ge 20 ] && { say "ABORT rmmod $m"; exit 1; }; sleep 1; done
done
say "stock unloaded"
N0=$(dmesg | wc -l)
if insmod $KO pci_target=$LIST runtime_engines=1 ${MODPARAMS:-}; then say "INSMOD_OK $LIST"; else say "INSMOD_FAIL"; dmesg | tail -n +$((N0 + 1)) | tail -40; exit 1; fi
sleep 2
ls /dev/nvidia-rs-*
for DIE in "$@"; do say "0000:$DIE:00.0 driver=$(basename "$(readlink /sys/bus/pci/devices/0000:$DIE:00.0/driver)")"; done
dmesg | tail -n +$((N0 + 1)) | grep -v "bringup note" | grep -i "nvidia_rs\|error\|fail" | tail -12
