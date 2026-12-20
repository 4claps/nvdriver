#!/bin/bash
# Undo tools/host/load-host.sh: nvidia_rs off, die back on vfio-pci, stock stack back.
set -u
DIE=$1; BDF=0000:$DIE:00.0; DEV=/sys/bus/pci/devices/$BDF
[ -e $DEV/driver ] && echo $BDF > $DEV/driver/unbind
grep -q "^nvidia_rs " /proc/modules && { rmmod nvidia_rs && echo "HN rmmod nvidia_rs ok" || echo "HN rmmod nvidia_rs FAIL"; }
echo vfio-pci > $DEV/driver_override
echo $BDF > /sys/bus/pci/drivers/vfio-pci/bind && echo "HN die back on vfio-pci"
modprobe nvidia_uvm; modprobe nvidia_drm; echo "HN stock: $(grep -c "^nvidia" /proc/modules) modules"
