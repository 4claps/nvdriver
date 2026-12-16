#!/bin/sh
# Swaps the laptop GPU to the stock NVIDIA open modules, records userspace ioctls, swaps back.
#
#   sh tools/ioctl_capture/capture_stock.sh swap      # unload nvidia_rs, load stock nvidia + nvidia-uvm
#   sh tools/ioctl_capture/capture_stock.sh run NAME -- CMD...   # record CMD into <artifact-root>/NAME.jsonl (+ .stdout/.stderr/.verdict)
#   sh tools/ioctl_capture/capture_stock.sh restore   # unload stock, reload nvidia_rs via dev_reload.sh
#
# NV_CAPTURE_LIBRARY_PATH overrides the workload library path after CAPTURE_SUDO.
# Use only trusted library directories, especially for privileged captures.
# NV_CAPTURE_ROOT selects the artifact root for this invocation; it defaults to
# captures/.  The preload library is always built in a private run directory
# under this checkout's trusted captures/.build tree, never under an
# operator-selected artifact root.
# Needs the stock modules built for the running kernel (STOCK_SRC, default
# ../nvidia-open-620.73.04/kernel-open) and the user's explicit approval for the swap.
# Never reset the GPU or reboot from here. A command that times out is a stop signal.
set -u
# Raw captures contain unmasked RM payloads and machine identifiers.  Keep all
# newly created capture artifacts private even when the caller's umask is
# permissive.
umask 077
cd "$(dirname "$0")/../.." || exit 2
repo_root=$(pwd)
STOCK_SRC=${STOCK_SRC:-$repo_root/../nvidia-open-620.73.04/kernel-open}

# Preserve the configured artifact root byte-for-byte; command substitution
# would silently remove a trailing newline and could route artifacts elsewhere.
configured_root=${NV_CAPTURE_ROOT:-captures}
case "$configured_root" in
/*) CAPTURE_ROOT=$configured_root ;;
*) CAPTURE_ROOT=$repo_root/$configured_root ;;
esac
BUILD_ROOT=$repo_root/captures/.build
SHIM_DIR=

secure_capture_file() { # restrict an existing capture artifact without changing its contents
    if [ -L "$1" ]; then
        echo "refusing symlink capture file '$1'" >&2
        exit 2
    fi
    [ -e "$1" ] || return 0
    chmod 600 "$1" || { echo "cannot secure capture file '$1'" >&2; exit 2; }
}

private_capture_file() { # create/truncate one capture artifact and restrict its mode
    secure_capture_file "$1"
    : > "$1" || { echo "cannot create capture file '$1'" >&2; exit 2; }
    secure_capture_file "$1"
}

bounded() { # bounded SECONDS CMD...: run, report and fail if it does not return in time
    t=$1; shift
    "$@" &
    pid=$!
    i=0
    while kill -0 "$pid" 2>/dev/null && [ "$i" -lt "$t" ]; do sleep 1; i=$((i + 1)); done
    if kill -0 "$pid" 2>/dev/null; then
        echo "'$*' did not return after ${t}s (pid $pid left running); stopping here."
        return 1
    fi
    wait "$pid"
}

case "${1:-}" in
swap)
    [ "$#" -eq 1 ] || { echo "usage: $0 swap"; exit 2; }
    # Opt-in: the swap unbinds a GPU from nvidia_rs and loads the stock modules. Name the one device.
    CAPTURE_BDF=${NV_RS_CAPTURE_BDF:-}
    case "$CAPTURE_BDF" in
    [0-9a-f][0-9a-f][0-9a-f][0-9a-f]:[0-9a-f][0-9a-f]:[0-9a-f][0-9a-f].[0-7]) ;;
    *) echo "refusing: set NV_RS_CAPTURE_BDF=<domain:bus:dev.fn> (lowercase hex, the one GPU the swap may unbind)"; exit 2 ;;
    esac
    [ -d "/sys/bus/pci/devices/$CAPTURE_BDF" ] || { echo "refusing: PCI device $CAPTURE_BDF does not exist"; exit 2; }
    for d in /sys/bus/pci/drivers/nvidia_rs/*:*:*.*; do
        [ -e "$d" ] || continue
        [ "${d##*/}" = "$CAPTURE_BDF" ] || { echo "refusing: nvidia_rs is also bound to ${d##*/}"; exit 2; }
    done
    [ ! -f tools/dev_health.sh ] || sh tools/dev_health.sh pre || exit 1
    for m in nvidia.ko nvidia-uvm.ko; do
        [ -f "$STOCK_SRC/$m" ] || { echo "missing $STOCK_SRC/$m"; exit 2; }
    done
    sudo systemctl stop nvidia-persistenced 2>/dev/null
    for d in /sys/bus/pci/drivers/nvidia_rs/*:*:*.*; do
        [ -e "$d" ] || continue
        bounded 60 sh -c 'printf "%s\n" "$1" | sudo tee /sys/bus/pci/drivers/nvidia_rs/unbind >/dev/null' _ "${d##*/}" || exit 1
    done
    for m in nvidia_rs nvidia_uvm nvidia; do
        [ -e "/sys/module/$m" ] || continue
        bounded 90 sudo rmmod "$m" || exit 1
    done
    bounded 120 sudo insmod "$STOCK_SRC/nvidia.ko" || exit 1
    bounded 60 sudo insmod "$STOCK_SRC/nvidia-uvm.ko" || exit 1
    sleep 2
    ls -l /dev/nvidia* && cat /proc/driver/nvidia/version
    ;;
run)
    [ "$#" -ge 2 ] || { echo "usage: $0 run NAME -- CMD..."; exit 2; }
    name=$2; shift 2
    [ "${1:-}" = "--" ] && shift
    case "$name" in
    ""|/*|*/|..|../*|*/..|*/../*|*[![:alnum:]._/-]*)
        echo "invalid capture name: $name"; exit 2 ;;
    esac
    [ "$#" -gt 0 ] || { echo "missing command for capture '$name'"; exit 2; }
    mkdir -p "$CAPTURE_ROOT" "$BUILD_ROOT"
    SHIM_DIR=$(mktemp -d "$BUILD_ROOT/run.XXXXXX") || {
        echo "could not create a private preload build directory" >&2
        exit 2
    }
    cleanup_build() {
        if [ -n "$SHIM_DIR" ]; then
            rm -rf "$SHIM_DIR"
        fi
    }
    trap cleanup_build 0
    trap 'exit 129' 1
    trap 'exit 130' 2
    trap 'exit 143' 15
    chmod 700 "$SHIM_DIR" || exit 2
    case "$SHIM_DIR" in
    *:*|*[[:space:]]*|*\$*)
        echo "loader-incompatible capture build path: $SHIM_DIR" >&2
        echo "the checkout path must contain no whitespace, colon, or dollar sign" >&2
        exit 2 ;;
    esac
    gcc -shared -fPIC -O1 -pthread -o "$SHIM_DIR/nv_ioctl_capture.so" tools/ioctl_capture/nv_ioctl_capture.c -ldl || exit 2
    out=$CAPTURE_ROOT/$name.jsonl
    stdout=$CAPTURE_ROOT/$name.stdout
    stderr=$CAPTURE_ROOT/$name.stderr
    verdict=$CAPTURE_ROOT/$name.verdict
    mkdir -p "$(dirname "$out")"
    # Tighten any existing artifacts without truncating them.  A preflight
    # refusal below must preserve the previous diagnostics.
    secure_capture_file "$out"
    secure_capture_file "$stdout"
    secure_capture_file "$stderr"
    secure_capture_file "$verdict"
    # CAPTURE_SUDO=sudo is needed against nvidia_rs when dev mode makes the nodes root-only.
    if [ -n "${CAPTURE_SUDO:-}" ]; then
        if ! ${CAPTURE_SUDO} true; then
            echo "CAPTURE_SUDO (${CAPTURE_SUDO}) failed; refusing to run capture" >&2
            exit 1
        fi
    fi
    timeout_s=${CAPTURE_TIMEOUT:-120}
    case "$timeout_s" in
    ""|*[!0-9]*)
        echo "invalid CAPTURE_TIMEOUT=$timeout_s (expected positive integer seconds)" >&2
        exit 2 ;;
    esac
    if printf '%s\n' "$timeout_s" | grep -Eq '^0+$'; then
        echo "invalid CAPTURE_TIMEOUT=$timeout_s (expected positive integer seconds)" >&2
        exit 2
    fi
    # Do not destroy any previous diagnostics until all preflight checks pass.
    private_capture_file "$out"
    private_capture_file "$stdout"
    private_capture_file "$stderr"
    private_capture_file "$verdict"
    # Apply the explicit library path to the workload, not the timeout supervisor.
    if [ -n "${NV_CAPTURE_LIBRARY_PATH:-}" ]; then
        # Pass the path as data and exec the exact argv; env would parse a
        # workload executable containing "=" as another assignment.
        set -- bash -p -c 'export LD_LIBRARY_PATH="$1"; shift; exec -- "$@"' _ "$NV_CAPTURE_LIBRARY_PATH" "$@"
    fi
    ${CAPTURE_SUDO:-} env NV_CAPTURE_OUT="$out" NV_CAPTURE_PCI_BUS_ID="${NV_CAPTURE_PCI_BUS_ID:-}" LD_PRELOAD="$SHIM_DIR/nv_ioctl_capture.so" timeout -k 5 -- "$timeout_s" "$@" \
        > "$stdout" 2> "$stderr"
    rc=$?
    records=$(wc -l < "$out" | tr -d '[:space:]')
    verdict_status=0
    printf 'exit=%s records=%s\n' "$rc" "$records" > "$verdict" || verdict_status=2
    chmod 600 "$verdict" || verdict_status=2
    if [ "$verdict_status" -ne 0 ]; then
        echo "could not persist the capture verdict" >&2
    fi
    echo "exit=$rc records=$records"
    # Keep launch failures (125/126/127), timeouts (124), and signal kills (>=128) fatal
    # even when NV_CAPTURE_ALLOW_WORKLOAD_FAIL=1 permits expected non-zero driver exits.
    # Propagate those statuses even if verdict persistence failed, so the caller
    # knows that workload-exit verification is required before changing modules.
    if [ "$rc" -eq 124 ] || [ "$rc" -eq 125 ] || [ "$rc" -eq 126 ] || [ "$rc" -eq 127 ] || [ "$rc" -ge 128 ]; then
        echo "capture launch/timeout/signal failure (exit=$rc); refusing to accept result" >&2
        exit "$rc"
    fi
    if [ "$verdict_status" -ne 0 ]; then
        exit "$verdict_status"
    fi
    if [ "${NV_CAPTURE_ALLOW_WORKLOAD_FAIL:-0}" = "1" ]; then
        if [ "$rc" -ne 0 ] && [ "$records" -eq 0 ]; then
            echo "capture exited non-zero ($rc) with 0 ioctl records; refusing to accept empty capture" >&2
            exit "$rc"
        fi
        exit 0
    fi
    exit "$rc"
    ;;
restore)
    [ "$#" -eq 1 ] || { echo "usage: $0 restore"; exit 2; }
    if [ -n "${NV_RS_CAPTURE_BDF:-}" ]; then
        case "$NV_RS_CAPTURE_BDF" in
        [0-9a-f][0-9a-f][0-9a-f][0-9a-f]:[0-9a-f][0-9a-f]:[0-9a-f][0-9a-f].[0-7]) ;;
        *) echo "refusing: invalid NV_RS_CAPTURE_BDF=$NV_RS_CAPTURE_BDF"; exit 2 ;;
        esac
    fi
    # Prepare memory on every restore, including retries with a loaded core.
    sync; sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory'
    # On a restore retry the replacement may already own the device aliases
    # and compatibility modules. Leave them intact if dev_reload refuses.
    if [ ! -e /sys/module/nvidia_rs ]; then
        for m in nvidia_uvm nvidia; do
            [ -e "/sys/module/$m" ] || continue
            bounded 120 sudo rmmod "$m" || exit 1
        done
        # nvidia-modprobe made real nodes (major != nvidia_rs's misc 10) that would shadow our symlinks.
        sudo rm -f /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidiactl
        for n in /dev/nvidia[0-9]*; do
            [ -e "$n" ] || [ -L "$n" ] || continue
            sudo rm -f "$n"
        done
    fi
    reload_rc=0
    # Reloading nvidia_rs needs tools/dev_reload.sh (development-mode tooling, separate PR).
    if [ -f tools/dev_reload.sh ]; then
        NV_RS_DEV_RELOAD_BDF=${NV_RS_CAPTURE_BDF:-} sh tools/dev_reload.sh || reload_rc=$?
        # Only exit 3 confirms that this invocation reached replacement.
        if [ "$reload_rc" -ne 0 ] &&
           { [ "$reload_rc" -ne 3 ] ||
             [ "$(cat /sys/module/nvidia_rs/initstate 2>/dev/null)" != live ]; }; then
            exit "$reload_rc"
        fi
    else
        echo "stock modules unloaded; load nvidia_rs yourself (tools/dev_reload.sh is not in this tree)"
    fi
    # The failed-settle path skipped the post probe. Recheck passive safety
    # before replaying events, without opening a GPU node before device readiness.
    if [ "$reload_rc" -eq 3 ]; then
        sh tools/dev_health.sh pre || exit "$reload_rc"
    fi
    # A live replacement may still need these events after a failed settle.
    trigger_rc=0
    sudo udevadm trigger --action=add --subsystem-match=misc || trigger_rc=$?
    [ "$reload_rc" -eq 0 ] || exit "$reload_rc"
    exit "$trigger_rc"
    ;;
*)
    echo "usage: $0 swap | run NAME -- CMD... | restore"; exit 2 ;;
esac
