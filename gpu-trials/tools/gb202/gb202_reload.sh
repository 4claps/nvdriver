#!/bin/sh
# GB202 VRAM persistence across a driver reload (REVIEW-SCRUB-8 condition 1). Runs inside the VFIO
# guest as /repo/target/gb202_reload.sh, with nvidia_rs loaded by tools/vm/run_vfio_guest.py.
# Fill N buffers, free, then rescan fresh buffers (a) in the same load (all free VRAM), (b) after unbind + rmmod +
# insmod with the same params, (c) after a PCI unbind + bind of the GPU. In (c), while no driver is bound,
# a foreign word is written over the client heap through BAR0's PRAMIN window (d); the rebound GPU
# must queue its heap zero again. (e) times one allocation of most of VRAM right after a reload.
# POSIX sh, busybox-safe.
# Prints exactly one JSON line ({"check":"vram_reload",...}) and exits 0; progress is RELOAD_LOG.
REPO=${RELOAD_REPO:-/repo}
U580=$REPO/target/u580
export LD_LIBRARY_PATH="$U580:$U580/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO/target/sp312:${PYTHONPATH:-}"
BDF=${RELOAD_BDF:-0000:01:00.0}
N=${RELOAD_N:-8}
MIB=${RELOAD_MIB:-256}
KO=${RELOAD_KO:-$REPO/kernel-open/nvidia_rs.ko}
# run_guest.sh's insmod: run_vfio_guest.py adds pci_target and runtime_engines=1 to its --modparams.
MODPARAMS=${RELOAD_MODPARAMS:-"pci_target=$BDF runtime_engines=1 gsp_abi=580 driver_version=580.178.04"}
DEV=${RELOAD_DEV:-/dev}
INSMOD=${RELOAD_INSMOD:-insmod}
RMMOD=${RELOAD_RMMOD:-rmmod}
MODINFO=${RELOAD_MODINFO:-modinfo}
READELF=${RELOAD_READELF:-readelf}
DMESG=${RELOAD_DMESG:-dmesg}
UPTIME=${RELOAD_UPTIME:-/proc/uptime}
BIG_PCT=${RELOAD_BIG_PCT:-90}
PY=${RELOAD_PY:-python3}
TMP=${RELOAD_TMP:-/tmp/reload$$}
T_CUDA=${RELOAD_T_CUDA:-180}
T_RMMOD=${RELOAD_T_RMMOD:-90}
T_INSMOD=${RELOAD_T_INSMOD:-240}
T_BIND=${RELOAD_T_BIND:-240}
T_NODES=${RELOAD_T_NODES:-60}
# Every step ends by this deadline, so the verdict prints before run_guest.sh's 1200 s VM timeout.
DEADLINE=$(($(date +%s) + ${RELOAD_BUDGET:-900}))
mkdir -p "$TMP"

log() {
    printf 'RELOAD_LOG %s\n' "$*"
}

# The helper is the first candidate whose usage lists every subcommand used here: an older
# vram_pattern.py in the tree answers pramin with its usage and rc 64.
NEEDS="pramin buildid inload"
has_subcommands() {
    u=$("$PY" "$1" 2>&1)
    for s in $NEEDS; do
        case "$u" in
            *"vram_pattern.py $s "*) ;;
            *) return 1 ;;
        esac
    done
}

if [ "${RELOAD_STEP_MODE:-0}" = 1 ]; then
    HELPER=${RELOAD_HELPER:-}
else
    if [ -n "${RELOAD_HELPER:-}" ]; then
        set -- "$RELOAD_HELPER"
    else
        set -- "$REPO/gpu-trials/tools/gb202/vram_pattern.py" "$REPO/target/vram_pattern.py" "$(dirname "$0")/vram_pattern.py"
    fi
    HELPER=""
    for c in "$@"; do
        if [ ! -f "$c" ]; then
            continue
        elif has_subcommands "$c"; then
            HELPER=$c
            break
        fi
        log "$c lacks a vram_pattern.py subcommand ($NEEDS)"
    done
fi

# The launcher bind-mounts a stub tree over /sys/module, so the module's live parameters are read
# from a private sysfs mount. It is unmounted before the verdict.
SYS=${RELOAD_SYS:-}
MOUNTED=""
if [ -z "$SYS" ]; then
    SYS=$TMP/sys
    mkdir -p "$SYS"
    if mount -t sysfs sysfs "$SYS" 2>/dev/null; then
        MOUNTED=$SYS
    else
        SYS=/sys
    fi
fi
PCIDEV=${RELOAD_PCIDEV:-$SYS/bus/pci/devices/$BDF}
DRV=$SYS/bus/pci/drivers/nvidia_rs

STEPS=""
STOP=0
LAST=0

# step NAME SECS CMD...: run CMD in the background and poll for its rc. A task stuck in D state
# cannot be killed, so timeout(1) would wait on it forever; this loop gives up and moves on. A
# timeout (rc 124) stops every later step: AGENTS.md treats it as a stop signal.
step() {
    name=$1
    secs=$2
    shift 2
    left=$((DEADLINE - $(date +%s)))
    [ "$secs" -le "$left" ] || secs=$left
    if [ "$STOP" -ne 0 ]; then
        LAST=255
    else
        rm -f "$TMP/$name.rc"
        RELOAD_STEP_MODE=1 RELOAD_TMP="$TMP" RELOAD_SYS="$SYS" RELOAD_HELPER="$HELPER" \
            RELOAD_STEP_NAME="$name" RELOAD_STEP_OUT="$TMP/$name.out" RELOAD_STEP_RC="$TMP/$name.rc" \
            HZ_BEFORE="${HZ_BEFORE:-0}" \
            setsid sh "$0" "$@" </dev/null &
        pid=$!
        t=0
        while [ ! -s "$TMP/$name.rc" ] && [ "$t" -lt "$secs" ]; do
            sleep 1
            t=$((t + 1))
        done
        if [ -s "$TMP/$name.rc" ]; then
            LAST=$(cat "$TMP/$name.rc")
        else
            kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
            LAST=124
            STOP=1
        fi
        sed "s/^/RELOAD_OUT $name /" "$TMP/$name.out" 2>/dev/null | tail -n 20
    fi
    log "step $name rc=$LAST"
    STEPS="$STEPS $name=$LAST"
    return "$LAST"
}

skip() {
    for s in "$@"; do
        log "step $s rc=255 (not run)"
        STEPS="$STEPS $s=255"
    done
}

# cuda fill|scan|inload N MIB, in the namespace launcher's private /dev. It is built from the
# nvidia-rs-* nodes on every call, so it survives a reload; $name is the calling step's.
cuda() {
    if [ "${RELOAD_LAUNCH:-1}" = 0 ]; then
        "$PY" "$HELPER" "$@"
    else
        python3 "$REPO/tools/rmapi_namespace_launcher.py" --gpu-node "0=$DEV/nvidia-rs-rmapi-gpu0" --bdf "0=$BDF" \
            --workdir "$TMP/ns-$name" -- env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" PYTHONPATH="$PYTHONPATH" "$PY" "$HELPER" "$@"
    fi
}

# scan_hits NAME: the hits count from step NAME's scan output, empty when absent.
scan_hits() {
    sed -n 's/.*"hits":\([0-9][0-9]*\).*/\1/p' "$TMP/$1.out" 2>/dev/null | tail -n 1
}

check_params() {
    for kv in $MODPARAMS; do
        k=${kv%%=*}
        want=${kv#*=}
        got=$(cat "$SYS/module/nvidia_rs/parameters/$k" 2>/dev/null)
        case "$want:$got" in
            1:Y | 0:N) got=$want ;;
        esac
        echo "param $k want=$want got=$got"
        [ "$got" = "$want" ] || return 1
    done
}

wait_nodes() {
    t=0
    while [ "$t" -lt "$T_NODES" ]; do
        if [ -e "$DEV/nvidia-rs-rmapi-ctl" ] && [ -e "$DEV/nvidia-rs-rmapi-gpu0" ]; then
            return 0
        fi
        sleep 1
        t=$((t + 1))
    done
    return 1
}

pin_state() {
    r=$(cat "$SYS/module/nvidia_rs/refcnt" 2>/dev/null)
    h=$(ls "$SYS/module/nvidia_rs/holders" 2>/dev/null | tr '\n' ',')
    h=${h%,}
    echo "refcnt=${r:-unknown} holders=${h:-none}"
}

# An opened GPU pins nvidia_rs (DMA ownership) until it is unbound, so the caller unbinds first.
unload() {
    for m in $(awk '$1 ~ /^nvidia_rs_/ { print $1 }' /proc/modules 2>/dev/null); do
        "$RMMOD" "$m" || return
    done
    "$RMMOD" nvidia_rs && return
    rc=$?
    echo "nvidia_rs still pinned after the unbind: $(pin_state)"
    return $rc
}

sysfs_write() {
    echo "$1" >"$2"
}

# The insmod probe binds the GPU named by pci_target; bind it only when that did not happen.
bind_unbound() {
    if [ -e "$DRV/$BDF" ]; then
        echo "$BDF already bound"
    else
        echo "$BDF not bound: binding"
        sysfs_write "$BDF" "$DRV/bind"
    fi
}

# loaded WHEN: the build-id of the module in the kernel, which the verdict compares with the .ko's.
# srcversion is only logged: it hashes the C sources, not the Rust objects.
loaded() {
    src=$(cat "$SYS/module/nvidia_rs/srcversion" 2>/dev/null)
    id=$("$PY" "$HELPER" buildid "$SYS/module/nvidia_rs/notes/.note.gnu.build-id" 2>/dev/null)
    log "loaded $1 srcversion=${src:-unknown} build_id=${id:-none}"
    case $1 in
        start) START_ID=$id ;;
        after_insmod) INSMOD_ID=$id ;;
        after_bind) BIND_ID=$id ;;
    esac
}

# The line a first arm logs when it queues the zero of the free client heap (ga10x.rs
# boot_zero_heap): "... (bytes, chunks, last seq, base) <hex> <hex> <hex> <hex>".
HZ="client heap zero queued"

heap_zero_count() {
    "$DMESG" 2>/dev/null | grep -c "$HZ"
}

# heap_zero_log WHEN: the latest line, with its kernel timestamp and chunk count.
heap_zero_log() {
    line=$("$DMESG" 2>/dev/null | grep "$HZ" | tail -n 1)
    log "heap_zero $1 count=$(heap_zero_count) line=${line:-none}"
}

heap_zero_again() {
    [ "$(heap_zero_count)" -gt "$HZ_BEFORE" ]
}

# (d) Another writer while no driver is bound: the foreign word every 64 KiB from the heap base
# over the scanned range plus 64 MiB, read back as the positive control.
foreign_write() {
    base=$("$DMESG" 2>/dev/null | grep "$HZ" | tail -n 1 | awk '{ print $NF }')
    if [ -z "$base" ]; then
        echo "no '$HZ' line: heap base unknown"
        return 2
    fi
    sysfs_write 1 "$PCIDEV/enable" || return
    "$PY" "$HELPER" pramin "$PCIDEV/resource0" "0x$base" "$((N * MIB + 64))" "$N"
    rc=$?
    sysfs_write 0 "$PCIDEV/enable"
    return $rc
}

if [ "${RELOAD_STEP_MODE:-0}" = 1 ]; then
    name=$RELOAD_STEP_NAME
    rc=0
    "$@" >"$RELOAD_STEP_OUT" 2>&1 || rc=$?
    echo "$rc" >"$RELOAD_STEP_RC"
    exit "$rc"
fi

"$DMESG" -n 1 2>/dev/null || true
log "bdf=$BDF n=$N mib=$MIB ko=$KO helper=$HELPER sys=$SYS modparams=$MODPARAMS"
KO_SHA=$(sha256sum "$KO" 2>/dev/null | cut -d' ' -f1)
KO_SRC=$("$MODINFO" -F srcversion "$KO" 2>/dev/null)
KO_ID=$("$READELF" -n "$KO" 2>/dev/null | sed -n 's/^ *Build ID: *\([0-9a-fA-F][0-9a-fA-F]*\) *$/\1/p' | head -n 1)
log "ko sha256=${KO_SHA:-unknown} srcversion=${KO_SRC:-unknown} build_id=${KO_ID:-none}"
START_ID=""
INSMOD_ID=""
BIND_ID=""
loaded start
INLOAD_HITS=""
RMMOD_HITS=""
UNBIND_HITS=""
HZ_BEFORE=0
LOADED=1
RELOADED=0

if [ -z "$HELPER" ]; then
    log "missing vram_pattern.py with the subcommands $NEEDS"
    STEPS=" helper=127"
    STOP=1
elif [ -z "$KO_ID" ]; then
    log "no GNU build-id note in $KO (readelf -n): cannot tell which build is loaded"
    STOP=1
fi

# (a) Same load. Scrub-on-free must already make this clean. inload sweeps all free VRAM after
# a child's fill, so the frames that fill freed are scanned whatever order they come back in.
if step inload "$T_CUDA" cuda inload "$N" "$MIB"; then
    INLOAD_HITS=$(scan_hits inload)
fi

# (b) Unbind, rmmod, insmod with the params the live module has, then bind if the probe did not.
if step params 10 check_params; then
    if ! step fill_rmmod "$T_CUDA" cuda fill "$N" "$MIB"; then
        skip unbind_rmmod rmmod insmod bind_rmmod nodes_rmmod params_after scan_rmmod
    elif ! step unbind_rmmod "$T_RMMOD" sysfs_write "$BDF" "$DRV/unbind"; then
        skip rmmod insmod bind_rmmod nodes_rmmod params_after scan_rmmod
    else
        log "$(pin_state) step=rmmod"
        if step rmmod "$T_RMMOD" unload; then
            LOADED=0
            # shellcheck disable=SC2086
            if ! step insmod "$T_INSMOD" "$INSMOD" "$KO" $MODPARAMS; then
                skip bind_rmmod nodes_rmmod params_after scan_rmmod
            elif ! step bind_rmmod "$T_BIND" bind_unbound; then
                skip nodes_rmmod params_after scan_rmmod
            elif ! step nodes_rmmod "$((T_NODES + 5))" wait_nodes; then
                skip params_after scan_rmmod
            else
                LOADED=1
                RELOADED=1
                loaded after_insmod
                step params_after 10 check_params
                if step scan_rmmod "$T_CUDA" cuda scan "$N" "$MIB"; then
                    RMMOD_HITS=$(scan_hits scan_rmmod)
                fi
                heap_zero_log after_insmod
            fi
        else
            # Still loaded with the GPU unbound: bind it back so (c) can run.
            skip insmod
            if ! step bind_rmmod "$T_BIND" bind_unbound; then
                LOADED=0
                skip nodes_rmmod
            elif ! step nodes_rmmod "$((T_NODES + 5))" wait_nodes; then
                LOADED=0
            fi
            skip params_after scan_rmmod
        fi
    fi
else
    skip fill_rmmod unbind_rmmod rmmod insmod bind_rmmod nodes_rmmod params_after scan_rmmod
fi

# (c) PCI unbind + bind of the GPU's function, module kept loaded. The rebound GPU has the same id.
if [ "$LOADED" -eq 1 ] && step fill_unbind "$T_CUDA" cuda fill "$N" "$MIB"; then
    HZ_BEFORE=$(heap_zero_count)
    if step unbind "$T_RMMOD" sysfs_write "$BDF" "$SYS/bus/pci/drivers/nvidia_rs/unbind"; then
        # A failed write is a failed check, but the bind still runs.
        step foreign_write 60 foreign_write
        if ! step bind "$T_BIND" sysfs_write "$BDF" "$SYS/bus/pci/drivers/nvidia_rs/bind"; then
            skip nodes_unbind scan_unbind heap_zero_again
        elif ! step nodes_unbind "$((T_NODES + 5))" wait_nodes; then
            skip scan_unbind heap_zero_again
        else
            loaded after_bind
            if step scan_unbind "$T_CUDA" cuda scan "$N" "$MIB"; then
                UNBIND_HITS=$(scan_hits scan_unbind)
                heap_zero_log after_bind
                step heap_zero_again 5 heap_zero_again
            else
                skip heap_zero_again
            fi
        fi
    else
        skip foreign_write bind nodes_unbind scan_unbind heap_zero_again
    fi
elif [ "$LOADED" -ne 1 ]; then
    skip fill_unbind unbind foreign_write bind nodes_unbind scan_unbind heap_zero_again
else
    skip unbind foreign_write bind nodes_unbind scan_unbind heap_zero_again
fi

# (e) Reload, then one allocation of BIG_PCT% of free VRAM while the heap zero may still run. The
# result line has init_s (load to cuInit done) and alloc_ms; timeout=true means the alloc hit the
# 2 s scrub wait. A measurement: only a failed step fails the check. Runs only when (b) reloaded
# with the live params. The reload is (b)'s: unbind, rmmod, insmod, bind if needed.
if [ "$RELOADED" -eq 1 ] && [ "$LOADED" -eq 1 ] && step unbind_big "$T_RMMOD" sysfs_write "$BDF" "$DRV/unbind"; then
    log "$(pin_state) step=rmmod_big"
    if ! step rmmod_big "$T_RMMOD" unload; then
        skip insmod_big bind_big nodes_big big
    else
        LOADED=0
        # shellcheck disable=SC2086
        if ! step insmod_big "$T_INSMOD" "$INSMOD" "$KO" $MODPARAMS; then
            skip bind_big nodes_big big
        else
            LOAD_UP=$(cut -d' ' -f1 "$UPTIME" 2>/dev/null)
            if ! step bind_big "$T_BIND" bind_unbound; then
                skip nodes_big big
            elif ! step nodes_big "$((T_NODES + 5))" wait_nodes; then
                skip big
            else
                LOADED=1
                step big "$T_CUDA" cuda big "$BIG_PCT" "${LOAD_UP:-0}"
                heap_zero_log after_big
            fi
        fi
    fi
elif [ "$RELOADED" -ne 1 ] || [ "$LOADED" -ne 1 ]; then
    skip unbind_big rmmod_big insmod_big bind_big nodes_big big
else
    skip rmmod_big insmod_big bind_big nodes_big big
fi

"$DMESG" 2>/dev/null | grep -E 'nvidia_rs|Xid|Oops|BUG:' | tail -n 40 | sed 's/^/RELOAD_DMESG /'
if [ -n "$MOUNTED" ] && ! umount "$MOUNTED" 2>/dev/null; then
    log "umount $MOUNTED failed"
fi
# shellcheck disable=SC2086
LINE=$("$PY" "$HELPER" verdict $STEPS "inload_hits=$INLOAD_HITS" "rmmod_hits=$RMMOD_HITS" "unbind_hits=$UNBIND_HITS" \
    "ko_build_id=$KO_ID" "start_build_id=$START_ID" "insmod_build_id=$INSMOD_ID" "bind_build_id=$BIND_ID" 2>/dev/null | tail -n 1)
case "$LINE" in
    '{"check":"vram_reload"'*) printf '%s\n' "$LINE" ;;
    *) printf '{"check":"vram_reload","rmmod_hits":null,"unbind_hits":null,"inload_hits":null,"passed":false,"failed_step":"verdict","steps":"%s"}\n' "$STEPS" ;;
esac
exit 0
