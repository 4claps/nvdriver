#!/bin/sh
# Replays the recorded stock workloads against the loaded nvidia_rs and diffs the ioctl
# transcript with the unpinned device-zero stock golden (captures/golden/stock-620.73.04.json).
#
#   sh tools/ioctl_capture/replay_live.sh            # fail on a divergence not in captures/baseline/
#   sh tools/ioctl_capture/replay_live.sh --update   # accept the current divergences as the baseline
#
# Needs nvidia_rs loaded and healthy (tools/dev_health.sh). It only opens the driver's nodes
# like any CUDA program; it never swaps drivers. Each invocation writes to a private,
# run-specific artifact directory. PCI-pinned captures are rejected because this wrapper's
# golden and baseline describe the unpinned device-zero workload.
set -u
usage() {
    cat <<'EOF'
usage: replay_live.sh [--update]
       replay_live.sh -h | --help

Replay nvidia-smi -L, nvidia-smi and cuda-basic against the loaded driver.
By default, compare with the unpinned device-zero stock capture and fail on new divergences.
--update  Replace each replayed workload's baseline with its current divergences.
PCI-pinned captures are rejected; use the documented private stock/candidate workflow.
EOF
}

UPDATE=
[ "$#" -le 1 ] || { usage >&2; exit 2; }
if [ "$#" -eq 1 ]; then
    case "$1" in
        --update) UPDATE=--update-baseline ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
fi
umask 077
cd "$(dirname "$0")/../.." || exit 2
if [ -n "${NV_CAPTURE_PCI_BUS_ID:-}" ]; then
    echo "refusing PCI-pinned live replay: this wrapper uses the unpinned device-zero golden and baseline; use the documented private stock/candidate workflow" >&2
    exit 2
fi
GOLDEN=captures/golden/stock-620.73.04.json
[ -f "$GOLDEN" ] || { echo "missing golden capture: $GOLDEN" >&2; exit 2; }
[ ! -f tools/dev_health.sh ] || sh tools/dev_health.sh pre >/dev/null 2>&1 || { echo "dev_health pre failed; not replaying"; exit 1; }
[ -d /sys/module/nvidia_rs ] || { echo "nvidia_rs is not loaded"; exit 1; }
mkdir -p captures/ours captures/baseline
command -v flock >/dev/null 2>&1 || {
    echo "flock is required to serialize live replay in one checkout" >&2
    exit 2
}
# Keep this lock file in place: replacing it would let a new process lock a
# different inode while this invocation still owns the old one.  The descriptor
# stays inherited by capture and comparison children, so a surviving child
# keeps the handoff fail-closed if this parent is interrupted.
lock_path="$PWD/captures/ours/.replay.lock"
exec 9>>"$lock_path" || {
    echo "could not open the live-replay lock" >&2
    exit 2
}
flock -n 9 || {
    echo "another live replay is running in this checkout; refusing to overlap" >&2
    exit 2
}
[ "/proc/$$/fd/9" -ef "$lock_path" ] || {
    echo "live-replay lock file was replaced; refusing a split lock" >&2
    exit 2
}
run_dir=$(mktemp -d "$PWD/captures/ours/replay.XXXXXX") || {
    echo "could not create a private replay artifact directory" >&2
    exit 2
}
echo "replay artifacts: $run_dir"
rc=0
for w in nvidia-smi-L:"nvidia-smi -L" nvidia-smi:"nvidia-smi" cuda-basic:"python3 tools/ioctl_capture/cuda_basic.py"; do
    name=${w%%:*}
    cmd=${w#*:}
    # Preserve records from a failed workload for diagnosis, but reject its
    # nonzero verdict before diffing or updating a baseline. Stop the loop
    # immediately on timeout (exit 124).
    # shellcheck disable=SC2086
    NV_CAPTURE_ROOT="$run_dir" \
        CAPTURE_SUDO=sudo NV_CAPTURE_ALLOW_WORKLOAD_FAIL=1 \
        sh tools/ioctl_capture/capture_stock.sh run "$name" -- $cmd >/dev/null
    cap_rc=$?
    if [ "$cap_rc" -eq 124 ]; then
        echo "capture timed out on $name (exit=124); stopping replay loop" >&2
        exit 124
    fi
    if [ "$cap_rc" -ne 0 ]; then
        rc=1
        continue
    fi
    if [ ! -s "$run_dir/$name.jsonl" ]; then
        echo "empty capture for $name despite exit=0; refusing to diff or update baseline" >&2
        rc=1
        continue
    fi
    verdict="$run_dir/$name.verdict"
    if [ ! -s "$verdict" ] || ! grep -q '^exit=0 ' "$verdict"; then
        echo "workload failed for $name; retaining stdout/stderr and refusing to diff or update baseline" >&2
        rc=1
        continue
    fi
    python3 tools/ioctl_capture/replay_diff.py diff "$GOLDEN" "$name" \
        "$run_dir/$name.jsonl" --baseline "captures/baseline/$name.json" $UPDATE || rc=1
done
exit $rc
