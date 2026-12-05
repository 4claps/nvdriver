#!/bin/bash
# docker run with every die nvidia_rs owns exposed under the standard NVIDIA names.
# Usage: nvrs-docker.sh [docker run options...] IMAGE [CMD...]
# Adds: /dev/nvidiactl, /dev/nvidia-uvm, /dev/nvidiaN (our misc nodes), our 580.178 userspace
# at /nvlib (LD_LIBRARY_PATH), the /sys/module/nvidia shim (libcuda checks initstate), and an
# entrypoint that creates the /dev/char/195:* links libcuda looks for. Test containers are
# capped (--memory, --oom-score-adj) by the caller.
REPO=$(cd "$(dirname "$0")/../.." && pwd)
T=$REPO/target
SH=$T/ctr-shim
mkdir -p $SH/sys/nvidia $SH/sys/nvidia_uvm
echo live > $SH/sys/nvidia/initstate; echo live > $SH/sys/nvidia_uvm/initstate
args=(--device /dev/nvidia-rs-rmapi-ctl:/dev/nvidiactl --device /dev/nvidia-rs-uvm:/dev/nvidia-uvm)
links="mkdir -p /dev/char && ln -sf ../nvidiactl /dev/char/195:255"
i=0
for g in /dev/nvidia-rs-rmapi-gpu*; do
  args+=(--device $g:/dev/nvidia$i); links="$links && ln -sf ../nvidia$i /dev/char/195:$i"; i=$((i+1))
done
args+=(-v $T/nv178/lib:/nvlib:ro -v $SH/sys:/sys/module:ro -e LD_LIBRARY_PATH=/nvlib)
# Split user options from IMAGE CMD: the first argument not starting with "-" whose previous
# argument is not an option taking a value is the image. Keep it simple: require "--" before IMAGE.
opts=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do opts+=("$1"); shift; done
[ "${1:-}" = "--" ] || { echo "usage: nvrs-docker.sh [opts...] -- IMAGE CMD..." >&2; exit 2; }
shift; img=$1; shift
exec docker run "${args[@]}" "${opts[@]}" --entrypoint sh "$img" -c "$links && exec \"\$@\"" nvrs "$@"
