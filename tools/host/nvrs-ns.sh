#!/bin/bash
# Run a command in a private mount namespace where the standard NVIDIA paths point at
# nvidia_rs (/dev/nvidiactl, /dev/nvidia0.., /dev/nvidia-uvm, /proc/driver/nvidia,
# /sys/module/nvidia*/initstate) and libcuda comes from the matching 580.178 userspace.
# Same shims as the VFIO guest init. Usage: nvrs-ns.sh CMD ARGS...
NVRS_LIB=$(cd "$(dirname "$0")/../.." && pwd)/target/nv178/lib; export NVRS_LIB
exec unshare -m --propagation private bash -c '
set -e
T=$(mktemp -d)
for n in nvidiactl nvidia-uvm; do [ -e /dev/$n ] || touch /dev/$n; done
mount --bind /dev/nvidia-rs-rmapi-ctl /dev/nvidiactl
mount --bind /dev/nvidia-rs-uvm /dev/nvidia-uvm
i=0; bdfs=""
for g in /dev/nvidia-rs-rmapi-gpu*; do
  [ -e /dev/nvidia$i ] || touch /dev/nvidia$i
  mount --bind $g /dev/nvidia$i; i=$((i+1))
done
mkdir -p $T/proc/nvidia/gpus $T/sys/nvidia $T/sys/nvidia_uvm
for d in /sys/bus/pci/drivers/nvidia_rs/0000:*; do mkdir -p $T/proc/nvidia/gpus/$(basename $d); done
printf "ModifyDeviceFiles: 0\nDeviceFileUID: 0\nDeviceFileGID: 0\nDeviceFileMode: 438\n" > $T/proc/nvidia/params
echo live > $T/sys/nvidia/initstate; echo live > $T/sys/nvidia_uvm/initstate
mount --bind $T/proc /proc/driver
mount --bind $T/sys /sys/module
export LD_LIBRARY_PATH=$NVRS_LIB:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
exec "$@"
' nvrs-ns "$@"
