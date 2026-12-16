#!/usr/bin/env bash
# Record what the STOCK nvidia driver does when AC is unplugged under GPU load (issue #753, step 4 baseline).
# Read-only apart from the optional load command; never touches nvidia_rs, sysfs resets or module state.
#
# usage: bash tools/ac_unplug_log.sh [-d SECONDS] [-i INTERVAL] [-P -- LOAD_CMD ARGS...]
#   e.g. bash tools/ac_unplug_log.sh -d 120 -P -- python3 tools/gpu_load.py 110
# Start it on AC, wait for "UNPLUG NOW", pull the adapter, wait for the end, replug.
# -P (paired capture, off by default; a LOAD_CMD without it is refused) runs nvidia-smi queries while the load
#    uses the GPU. AGENTS.md section 2 requires checking each driver-opening command's result before starting
#    the next, and paired mode overlaps them: a wedged driver can strand both callers. NEVER use -P on geodd03;
#    it is for the stock-driver laptop baseline only. The load and the event helpers run as transient
#    systemd user units (a user systemd 254 or later is required, otherwise the logger refuses; only PATH, LD_LIBRARY_PATH and the
#    CUDA selection is forwarded to the load: CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=<first index>): the load gets RuntimeMaxSec = capture window + 60 s, stopping a unit
#    takes down all its descendants, and the result is read with `systemctl --user show`. The load's GPU identity is
#    verified only if it prints "pci_bus_id=<bdf>" (tools/gpu_load.py does); otherwise the report says
#    "identity not verified". The logger also waits (30 s, plus at most one status query and one sleep; not a strict bound) for the line "load_ready=1", which gpu_load.py prints
#    flushed after its first kernel has completed, before it prints UNPLUG NOW. The evidence of "process overlap" is
#    that the load process had done GPU work (that line, seen BEFORE the first recorded AC transition) and was still
#    running after it; a ready line first seen after the unplug does not count. It is NOT a measurement
#    that the GPU was busy at that moment. Without the line (a custom load) the load still runs, but the process
#    overlap is always reported as unverified.
# Output: reports/ac-unplug-stock/<timestamp>.XXXXXX/. samples.csv is synced after every sample; the event logs
#    (ACPI, udev, kernel, AC transitions) are synced once at the end, after the helpers have stopped.
set -u
DUR=90 INT=0.5 PAIRED=0
while getopts d:i:P o; do case $o in d) DUR=$OPTARG;; i) INT=$OPTARG;; P) PAIRED=1;; *) exit 2;; esac; done
shift $((OPTIND - 1)); [ "${1:-}" = -- ] && shift
if [ $# -eq 0 ] && [ "$PAIRED" = 1 ]; then echo "-P needs a LOAD_CMD after --" >&2; exit 2; fi
if [ $# -gt 0 ] && [ "$PAIRED" != 1 ]; then
  echo "a LOAD_CMD needs -P (paired capture overlaps nvidia-smi with the load; never on geodd03, see the header)" >&2; exit 2
fi
# decimal only (a leading 0 would be read as octal by bash arithmetic), 1..86400 s
case $DUR in ''|*[!0-9]*) echo "-d needs integer seconds"; exit 2;; esac
DUR=$((10#$DUR))
[ "$DUR" -ge 1 ] && [ "$DUR" -le 86400 ] || { echo "-d must be 1..86400"; exit 2; }
case $INT in ''|*[!0-9.]*|*.*.*|.) echo "-i needs a positive number"; exit 2;; esac
awk -v i="$INT" 'BEGIN { exit !(i >= 0.1 && i <= 3600) }' || { echo "-i must be 0.1..3600"; exit 2; }
# nvidia-smi numbers GPUs in PCI order; make CUDA (the load) agree.
export CUDA_DEVICE_ORDER=PCI_BUS_ID

cd "$(dirname "$0")/.." || exit 1
# Health gate from AGENTS.md section 2: nothing opens /dev/nvidia* on a sick driver. Called before every GPU access.
# The same check also lives in tools/gpu_load.py (it runs before CUDA opens the device, in its own process, and must
# work when started on its own) and tools/dev_health.sh (the wider VM/dev gate with other thread names and stricter
# reporting). It is kept as three small copies on purpose: each tool must refuse on its own when launched alone, and
# sharing one file would make the safety gate depend on a second file being present and current. Keep them in step.
# true when /proc is mounted with any hidepid value other than 0/off (arg: a mounts file, for the host test)
proc_hides_tasks() {
  awk '$2=="/proc" && $3=="proc" {n=split($4,o,","); for(i=1;i<=n;i++) if (o[i] ~ /^hidepid=/ && o[i] !~ /^hidepid=(0|off)$/) f=1} END {exit !f}' "${1:-/proc/self/mounts}"
}
health_gate() {
  local taint procs
  taint=$(cat "${AC_UNPLUG_TAINT:-/proc/sys/kernel/tainted}" 2>/dev/null) || { echo "failed to read /proc/sys/kernel/tainted: stop" >&2; return 1; } # AC_UNPLUG_TAINT: test hook
  case $taint in ''|*[!0-9]*) echo "non-numeric kernel taint '$taint': stop" >&2; return 1;; esac
  if [ $((10#$taint & 128)) -ne 0 ]; then echo "kernel oops taint ($taint): stop" >&2; return 1; fi
  [ "$(id -u)" -eq 0 ] || [ -r "${AC_UNPLUG_MOUNTS:-/proc/self/mounts}" ] || { echo "cannot read the mounts file (hidepid unknown): stop" >&2; return 1; }
  if [ "$(id -u)" -ne 0 ] && proc_hides_tasks "${AC_UNPLUG_MOUNTS:-}"; then
    echo "/proc is mounted with hidepid: other users' tasks are hidden, the D-state gate cannot pass (mount /proc without hidepid): stop" >&2; return 1
  fi
  procs=$(ps -eo stat,comm 2>/dev/null) || { echo "process list unavailable: stop" >&2; return 1; }
  if grep -qE '^D.*(nv_open_q|nvidia)' <<<"$procs"; then echo "D-state nvidia task: stop" >&2; return 1; fi
}
# the gate inputs can be replaced only by the host tests (they also fake the supplies with AC_UNPLUG_PS): never silently
if [ -n "${AC_UNPLUG_TAINT:-}${AC_UNPLUG_MOUNTS:-}" ]; then
  [ -n "${AC_UNPLUG_PS:-}" ] || { echo "AC_UNPLUG_TAINT/AC_UNPLUG_MOUNTS replace the health gate inputs and are honoured only by the host tests (with AC_UNPLUG_PS): refusing" >&2; exit 1; }
  echo "WARNING: health gate inputs are overridden by test hooks (not a real capture)" >&2
fi
health_gate || exit 1
command -v nvidia-smi >/dev/null || { echo "no nvidia-smi"; exit 1; }
lsmod | grep -q '^nvidia ' || { echo "stock nvidia not loaded; this logs the stock baseline only"; exit 1; }

PS=${AC_UNPLUG_PS:-/sys/class/power_supply} # override: host tests with fake supplies
AC=$(ls -d $PS/A* 2>/dev/null | head -1); BAT=$(ls -d $PS/BAT* 2>/dev/null | head -1)
[ -n "$AC" ] && [ -n "$BAT" ] || { echo "no AC/battery supply found"; exit 1; }
[ "$(cat "$AC/online")" = 1 ] || { echo "start on AC"; exit 1; }

# unique per run: two runs in the same second must not share (and truncate) a directory
OUTROOT=${AC_UNPLUG_OUT:-reports/ac-unplug-stock} # override: host tests
mkdir -p "$OUTROOT" || exit 1
OUT=$(mktemp -d "$OUTROOT/$(date +%Y%m%d-%H%M%S).XXXXXX") || { echo "cannot create output dir"; exit 1; }
# -k: escalate to KILL, a TERM-ignoring nvidia-smi must not stall the failure handlers
# bounded wait too: a child stuck in D state survives KILL and timeout would wait for it forever
B() {
  local o p n=0 rc
  o=$(mktemp) || return 1
  timeout -k 2 10 "$@" > "$o" 2>&1 &
  p=$!
  while kill -0 "$p" 2>/dev/null; do
    if [ "$n" -ge 150 ]; then echo "$1 did not exit within 15 s (unkillable?)" >&2; rm -f "$o"; return 124; fi
    sleep 0.1; n=$((n + 1))
  done
  wait "$p"; rc=$?
  cat "$o" || { [ "$rc" -ne 0 ] || rc=1; }
  rm -f "$o"
  return "$rc"
}
# set-but-empty means "no device" to CUDA: refuse instead of treating it as unset
GPU_IDX=${CUDA_VISIBLE_DEVICES-0}
GPU_IDX=${GPU_IDX%%,*}
case $GPU_IDX in ''|*[!0-9]*) echo "CUDA_VISIBLE_DEVICES must be unset or start with a numeric index (empty means no device)"; exit 2;; esac
{
  date -Is; uname -r; cat /proc/sys/kernel/tainted; cat /proc/driver/nvidia/version
  cat /sys/class/dmi/id/{sys_vendor,product_name,bios_version} 2>/dev/null
} > "$OUT/before.txt" 2>&1 || { echo "cannot write $OUT/before.txt (or the last command of the block, a DMI file, failed)" >&2; exit 1; }
if ! B nvidia-smi -i "$GPU_IDX" -q -d POWER,CLOCK,PERFORMANCE >> "$OUT/before.txt" 2>&1; then
  echo "baseline nvidia-smi query failed" >&2
  sync; exit 1
fi
sync

# PCI bus id as domain(4 hex):bus:dev.fn, lowercase; nvidia-smi prints an 8-digit domain, CUDA a 4-digit one
norm_bdf() {
  local b=${1,,} d rest
  case $b in *:*:*) d=${b%%:*}; rest=${b#*:};; *) d=0; rest=$b;; esac
  case $d in ''|*[!0-9a-f]*) echo "$b"; return;; esac
  printf '%04x:%s\n' "$((16#$d))" "$rest"
}
# Processes (the load and the event helpers) run as transient user units: systemd owns them, so there are no pids,
# groups or signals here. A unit name is fixed BEFORE its start and registered for cleanup first, so stopping a unit
# that never started is harmless. KillMode=control-group takes every descendant down with the unit.
UNIT_PREFIX="acul-$(basename "$OUT" | tr -c 'A-Za-z0-9\n' '-')"
UNITS=()
SC() { timeout -k 2 15 systemctl --user "$@"; }
# run_unit SUFFIX LOGFILE [-p PROP]... -- CMD ARGS...
run_unit() {
  local n="$UNIT_PREFIX-$1" log=$2; shift 2
  case $log in /*) ;; *) log=$PWD/$log;; esac
  UNITS+=("$n.service")
  local props=() env=()
  while [ "${1:-}" = -p ]; do props+=(-p "$2"); shift 2; done
  [ "${1:-}" = -- ] && shift
  local v; for v in PATH LD_LIBRARY_PATH; do [ -z "${!v+x}" ] || env+=("--setenv=$v=${!v}"); done
  # the effective GPU selection is always passed explicitly: the user manager may carry its own CUDA_VISIBLE_DEVICES
  env+=(--setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID "--setenv=CUDA_VISIBLE_DEVICES=$GPU_IDX")
  timeout -k 2 15 systemd-run --user --quiet --unit="$n" -p TimeoutStopSec=5 -p TasksAccounting=yes -p "LimitNOFILE=$(ulimit -Sn):$(ulimit -Hn)" --expand-environment=no \
    -p "StandardOutput=append:$log" -p "StandardError=append:$log" \
    --working-directory="$PWD" "${env[@]}" "${props[@]}" -- "$@"
}
# one `show` read; sets U_LOAD ("loaded"), U_ACTIVE, U_SUB, U_RESULT, U_STATUS, U_TASKS; fails when unreadable
unit_show() {
  local out k v
  U_LOAD="" U_ACTIVE="" U_SUB="" U_RESULT="" U_STATUS="" U_TASKS="" U_CG="?"
  out=$(SC show -p LoadState -p ActiveState -p SubState -p Result -p ExecMainStatus -p TasksCurrent -p ControlGroup "$1" 2>/dev/null) || return 1
  while IFS="=" read -r k v; do
    case $k in LoadState) U_LOAD=$v;; ActiveState) U_ACTIVE=$v;; SubState) U_SUB=$v;; Result) U_RESULT=$v;; ExecMainStatus) U_STATUS=$v;; TasksCurrent) U_TASKS=$v;; ControlGroup) U_CG=$v;; esac
  done <<<"$out"
  [ "$U_LOAD" = loaded ] && [ -n "$U_ACTIVE" ] && [ -n "$U_STATUS" ]
}
# true when the unit's cgroup holds no process: systemd dropped it (empty ControlGroup, what it reports for a unit
# whose processes are all gone), the directory is gone, or cgroup.events says populated 0; "?" (unread) is no proof
CGROOT=/sys/fs/cgroup # fixed, never read from the caller (the host test assigns it after sourcing the function)
# cgroup v2 only (CGROOT is the unified hierarchy); a missing dir counts as empty there
cgroup_empty() {
  [ "$U_CG" != "?" ] || return 1
  [ -n "$U_CG" ] || return 0
  [ -d "$CGROOT$U_CG" ] || return 0
  grep -qx 'populated 0' "$CGROOT$U_CG/cgroup.events" 2>/dev/null
}
# true when the tasks left in a unit's cgroup are provably none (needs U_TASKS and U_CG from a show)
tasks_empty() {
  case $U_TASKS in 0) return 0;; "[not set]") cgroup_empty;; *) return 1;; esac
}
# a unit counts as stopped only when it is inactive/failed AND no process is left in its cgroup: a failed unit can
# still hold a D-state task. An unreadable state or count is unconfirmed, unless systemd no longer knows the unit.
stop_confirmed() {
  local st out k v ls=""
  st=$(SC is-active "$1" 2>/dev/null)
  case $st in inactive|failed) ;; *) return 1;; esac
  U_TASKS="" U_CG="?"
  out=$(SC show -p LoadState -p TasksCurrent -p ControlGroup "$1" 2>/dev/null) || return 1
  while IFS="=" read -r k v; do
    case $k in LoadState) ls=$v;; TasksCurrent) U_TASKS=$v;; ControlGroup) U_CG=$v;; esac
  done <<<"$out"
  [ "$ls" = not-found ] && return 0
  tasks_empty
}
# load verdict: 0 finished by itself with status 0 and nothing left in its cgroup, 1 still running,
# 2 failed (nonzero status, timeout, workers left behind) or unreadable
load_verdict() {
  unit_show "$LOAD_UNIT" || { echo "cannot read the state of $LOAD_UNIT" >&2; return 2; }
  case "$U_ACTIVE/$U_SUB" in
    active/running|activating/*) return 1;;
    active/exited)
      [ "$U_RESULT" = success ] && [ "$U_STATUS" = 0 ] || { echo "load ended with result $U_RESULT status $U_STATUS" >&2; return 2; }
      # "[not set]" is what systemd reports for an exited unit with no cgroup: it needs the second proof
      tasks_empty && return 0
      echo "load left process(es) in its unit (tasks '$U_TASKS') or the cgroup state is unreadable: result unknown" >&2; return 2;;
    *) echo "load unit is $U_ACTIVE/$U_SUB result $U_RESULT status $U_STATUS (see $OUT/load.log)" >&2; return 2;;
  esac
}
unit_active() { SC is-active -q "$1"; }
helpers_alive() { local u; for u in "${UNITS[@]}"; do [ "$u" = "$LOAD_UNIT.service" ] || unit_active "$u" || return 1; done; }
# stop every registered unit (stopping one that never started is harmless), then clear failed state;
# 1 when a unit is still active afterwards
stop_units() {
  local u i keep=()
  for ((i = ${#UNITS[@]} - 1; i >= 0; i--)); do # newest first: the load before the helpers that log it
    u=${UNITS[i]}
    SC stop "$u" >/dev/null 2>&1
    if stop_confirmed "$u"; then # inactive/failed with an empty cgroup; a hung or failing systemctl is unconfirmed
      SC reset-failed "$u" >/dev/null 2>&1
    else
      echo "unit $u is not confirmed stopped (still active, processes left in it, or state unreadable)" >&2
      keep=("$u" "${keep[@]}") # prepend: the list stays in registration order for the next pass
    fi
  done
  UNITS=("${keep[@]}") # only confirmed units leave the list, so EXIT cleanup can retry the others
  [ ${#UNITS[@]} -eq 0 ]
}
cleanup() {
  local u
  trap '' INT TERM HUP PIPE # a closed pipe (| tee) must not end the teardown either
  if ! stop_units; then
    sleep 2 # retry once; the retained units are tried newest first again
    stop_units || {
      echo "units still running, stop them yourself:" >&2
      for u in "${UNITS[@]}"; do echo "  systemctl --user stop $u" >&2; done
      sync "$OUT"/* 2>/dev/null; exit 1
    }
  fi
  sync "$OUT"/* 2>/dev/null # best effort: the helpers are stopped, keep what they logged
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

command -v systemd-run >/dev/null && command -v systemctl >/dev/null \
  && case $(SC is-system-running 2>/dev/null) in running|degraded) true;; *) false;; esac \
  && [ "$(systemd-run --version 2>/dev/null | awk 'NR==1 {print $2 + 0}')" -ge 254 ] 2>/dev/null \
  || { echo "no user systemd 254 or later (systemd-run/systemctl --user; --expand-environment=no needs 254): this logger runs its helpers and load as user units; refusing" >&2; exit 1; }
LOAD_UNIT="" LOAD_READY=0 INCOMPLETE=""
# readiness is latched whenever it is first seen (ready wait, capture loop, final wait), never cleared
latch_ready() { [ -z "$LOAD_UNIT" ] || [ "$LOAD_READY" = 1 ] || ! grep -qE '^(gpu_load )?load_ready=1$' "$OUT/load.log" 2>/dev/null || LOAD_READY=1; }
command -v acpi_listen >/dev/null && { run_unit acpi "$OUT/acpi_events.log" -p "RuntimeMaxSec=$((DUR + 300))" -- acpi_listen || { echo "cannot start acpi_listen unit" >&2; exit 1; }; }
run_unit udev "$OUT/uevents.log" -p "RuntimeMaxSec=$((DUR + 300))" -- udevadm monitor -k -u -s power_supply -p || { echo "cannot start udevadm unit" >&2; exit 1; }
run_unit klog "$OUT/kernel.log" -p "RuntimeMaxSec=$((DUR + 300))" -- journalctl -k -f -o short-precise --no-pager || { echo "cannot start journalctl unit" >&2; exit 1; }
sleep 1
helpers_alive || { echo "a logger helper unit (acpi_listen/udevadm/journalctl) exited at start; see $OUT/*.log" >&2; sync; exit 1; }
check_journal() { ! grep -qiE "not seeing messages|insufficient permissions" "$OUT/kernel.log" 2>/dev/null || INCOMPLETE="kernel.log has no kernel messages (no journal access: join adm/systemd-journal)"; }
check_journal # again at the end: the hint can arrive late
if [ -n "$INCOMPLETE" ]; then
  echo "WARNING: $INCOMPLETE" | tee -a "$OUT/events.txt" >&2 || { echo "cannot record the journal warning" >&2; exit 1; }
fi
if [ $# -gt 0 ]; then
  health_gate || { sync; exit 1; } # the baseline and the delay above come first; re-check before the workload opens the GPU
  if ! SMI_BUS=$(B nvidia-smi -i "$GPU_IDX" --query-gpu=pci.bus_id --format=csv,noheader 2>&1); then
    echo "nvidia-smi bus id query failed: $SMI_BUS" >&2; sync; exit 1
  fi
  SMI_BUS=${SMI_BUS%%$'\n'*}
  case $SMI_BUS in ''|*[!0-9a-fA-F:.]*) echo "unexpected nvidia-smi bus id output: $SMI_BUS" >&2; sync; exit 1;; esac
  health_gate || { sync; exit 1; }
  LOAD_UNIT="$UNIT_PREFIX-load"
  # RuntimeMaxSec gives every load a deadline: capture window plus margin, then TERM/KILL of the whole unit
  run_unit load "$OUT/load.log" -p RemainAfterExit=yes -p "RuntimeMaxSec=$((DUR + 60))" -- "$@" || { echo "cannot start the load unit" >&2; sync; exit 1; }
  echo "load unit $LOAD_UNIT.service: $*"
  # the load must report which GPU it really uses (gpu_load.py prints pci_bus_id=<bdf>); wait up to 150 polls of 0.2 s plus one status query each
  LOAD_BUS=""
  for i in $(seq 150); do
    LOAD_BUS=$(grep -o 'pci_bus_id=[0-9a-fA-F:.]*' "$OUT/load.log" 2>/dev/null | head -1)
    [ -z "$LOAD_BUS" ] && unit_active "$LOAD_UNIT.service" || break
    sleep 0.2
  done
  LOAD_BUS=${LOAD_BUS#pci_bus_id=}
  if [ -z "$LOAD_BUS" ]; then
    echo "gpu identity not verified: nvidia-smi sampled $SMI_BUS, the load did not report a bus id" | tee -a "$OUT/before.txt" >&2 \
      || { echo "cannot record the identity result" >&2; exit 1; }
  elif [ "$(norm_bdf "$LOAD_BUS")" != "$(norm_bdf "$SMI_BUS")" ]; then
    echo "gpu mismatch: nvidia-smi samples $SMI_BUS but the load runs on $LOAD_BUS" | tee -a "$OUT/before.txt" >&2
    sync; exit 1
  else
    echo "gpu identity verified: $SMI_BUS (nvidia-smi) == $LOAD_BUS (load)" >> "$OUT/before.txt" \
      || { echo "cannot record the identity result" >&2; exit 1; }
  fi
  # ready line: the first kernel has completed, so the load really runs on the GPU; bounded wait, then go on
  # (AC_UNPLUG_READY_WAIT is a test hook, seconds)
  RW=${AC_UNPLUG_READY_WAIT:-30}; case $RW in ''|*[!0-9]*) RW=30;; esac
  RV=1; RDL=$((SECONDS + RW)) # elapsed-time deadline: every query (grep, load_verdict) counts against it
  while [ "$SECONDS" -lt "$RDL" ]; do
    latch_ready; [ "$LOAD_READY" != 1 ] || break
    load_verdict; RV=$?; [ "$RV" -eq 1 ] || { [ "$RV" -ne 0 ] || latch_ready; break; } # an exited load stays "active" (RemainAfterExit): ask for its verdict
    sleep 0.2
  done
  # a load that failed before it was ready ends the run: no prompt for a dead load
  [ "$RV" -le 1 ] || { echo "the load failed before it was ready: run FAILED" >&2; sync; exit 1; }
fi

Q=timestamp,power.draw,power.limit,power.max_limit,clocks.sm,clocks.mem,pstate,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active
echo "t_epoch,ac,bat_status,bat_w,$Q" > "$OUT/samples.csv" || { echo "cannot write samples.csv" >&2; exit 1; }
# AC was read long before the load started: unplugged since then means the transition cannot be timed against the load.
# Last thing before the prompt (nothing slow in between), so an unplug after the prompt is never refused.
if [ -n "$LOAD_UNIT" ]; then load_verdict; [ $? -le 1 ] || { echo "the load failed before the prompt: run FAILED" >&2; sync; exit 1; }; fi # a failure after this line stays an accepted limit
latch_ready; READY_ONLINE=$LOAD_READY # read BEFORE this AC check: readiness known while AC was last seen online
[ "$(cat "$AC/online")" = 1 ] || { echo "AC went offline before logging started; replug and rerun" >&2; sync; exit 1; }
echo "logging to $OUT for ${DUR}s -- UNPLUG NOW (after the load ramps up), replug at the end"
check_load() { # mid-run: an already failed load ends the run; the result that counts is read after the final report
  [ -n "$LOAD_UNIT" ] || return 0
  load_verdict; v=$?
  [ "$v" -le 1 ] || { sync; exit 1; }
  [ "$v" -ne 1 ] || note_load_running
}
# the unplug overlapped the load process only if the load was still seen RUNNING after the first AC transition had been
# recorded; a later transition or a load seen finished never changes this (set once, never cleared)
# READY_BEFORE_AC is frozen at the FIRST recorded transition from READY_ONLINE: the readiness read before the last sample
# that still saw AC online. A marker that appears later, or in the interval between that sample and the one that
# detected the unplug, never verifies the overlap
AC_SEEN=0 LOADED_AFTER_AC=0 READY_BEFORE_AC=0
note_load_running() { latch_ready; [ "$AC_SEEN" != 1 ] || [ "$READY_BEFORE_AC" != 1 ] || LOADED_AFTER_AC=1; }
END=$(( $(date +%s) + DUR )); prev=1
while [ "$(date +%s)" -lt "$END" ]; do
  check_load
  # health gate again: the unplug itself may oops the stock driver
  health_gate || { sync; exit 1; }
  helpers_alive || { echo "a logger helper exited mid-run; capture incomplete" >&2; sync; exit 1; }
  ts=$(date +%s.%N)
  latch_ready; READY_PRE=$LOAD_READY # read BEFORE the AC sample
  ac=$(cat "$AC/online") && st=$(cat "$BAT/status") || { echo "cannot read the AC/battery state" >&2; sync; exit 1; }
  acat=$(date +%T.%N) # the time of the AC observation, not of the (possibly slow) GPU query below
  # watts with 3 decimals; NA when the battery exposes neither power_now nor current_now*voltage_now
  uw=$(awk -v d="$BAT" 'function rd(f,  v){ if ((getline v < (d "/" f)) <= 0) return ""; return v }
    BEGIN { p = rd("power_now"); if (p == "") { i = rd("current_now"); v = rd("voltage_now"); if (i != "" && v != "") p = i * v / 1000000 }
            if (p == "") print "NA"; else printf "%.3f\n", p / 1000000 }')
  if ! raw=$(B nvidia-smi -i "$GPU_IDX" --query-gpu=$Q --format=csv,noheader,nounits 2>&1); then
    echo "nvidia-smi sample query failed: $raw" >&2
    sync; exit 1
  fi
  g=${raw%%$'\n'*}; g=${g//, /,}  # first line, ", " -> ","  (no pipe, so no masked status)
  [ "$(tr -cd , <<<"$g" | wc -c)" -eq 9 ] || { echo "unexpected nvidia-smi sample (not 10 fields): $g" >&2; sync; exit 1; }
  echo "$ts,$ac,$st,$uw,$g" >> "$OUT/samples.csv" || { echo "cannot append to samples.csv" >&2; exit 1; }
  if [ "$ac" != "$prev" ]; then
    echo "AC $prev -> $ac at $acat" | tee -a "$OUT/events.txt" || { echo "cannot write events.txt" >&2; exit 1; }
    prev=$ac; [ "$AC_SEEN" = 1 ] || { AC_SEEN=1; READY_BEFORE_AC=$READY_ONLINE; }
  fi
  [ "$ac" != 1 ] || READY_ONLINE=$READY_PRE # readiness known before a sample that still saw AC online
  sync "$OUT/samples.csv" || { echo "cannot flush $OUT/samples.csv to disk" >&2; exit 1; }
  # never sleep past the end of the capture (the load keeps running meanwhile)
  rem=$(( END - $(date +%s) ))
  [ "$rem" -gt 0 ] || break
  sleep "$(awk -v i="$INT" -v r="$rem" 'BEGIN { print (i < r ? i : r) }')"
done
helpers_alive || { echo "a logger helper exited before the end; capture incomplete" >&2; sync; exit 1; }
[ "$(wc -l < "$OUT/samples.csv")" -gt 1 ] || { echo "no sample was recorded in the capture window: run FAILED" >&2; sync; exit 1; }
health_gate || { sync; exit 1; }
if ! { date -Is; B nvidia-smi -i "$GPU_IDX" -q -d POWER,CLOCK,PERFORMANCE; } > "$OUT/after.txt" 2>&1; then
  echo "final nvidia-smi report incomplete (see $OUT/after.txt): capture is missing its last GPU snapshot" >&2
  sync; exit 1
fi
# last step that touches the GPU is done: read the load's result, only a load that finished by itself with
# status 0 and left nothing running passes; one still running after a bounded wait is unknown, hence a failure
if [ -n "$LOAD_UNIT" ]; then
  for i in $(seq 150); do load_verdict; v=$?; [ "$v" -eq 1 ] || break; note_load_running; sleep 0.2; done
  [ "$v" -eq 0 ] || { echo "load result is not a clean finish (verdict $v): run FAILED" >&2; sync; exit 1; }
fi
# the wait above can be long: re-check the helpers and the driver before declaring success
helpers_alive || { echo "a logger helper exited during the final wait; capture incomplete" >&2; sync; exit 1; }
health_gate || { sync; exit 1; }
# stop and reap the helpers first so their logs are complete, then flush everything
latch_ready # a load that printed ready and ended before the last sample is still ready (but not before the unplug)
if [ -n "$LOAD_UNIT" ] && [ "$LOADED_AFTER_AC" != 1 ]; then
  if [ "$LOAD_READY" != 1 ]; then w="the load never printed load_ready=1 (custom load, or it ended or timed out before its first kernel completed)"
  elif [ "$AC_SEEN" != 1 ]; then w="no AC transition was observed during the capture"
  elif [ "$READY_BEFORE_AC" != 1 ]; then w="the load became ready only after the first recorded unplug (or within the sample interval that detected it), or its marker was first seen after the load ended (not seen before the unplug, so it cannot be dated)"
  else w="the load was not seen running after the first AC transition (it ended before it or in the same sample interval)"; fi
  echo "WARNING: process overlap of load and unplug is unverified: $w" | tee -a "$OUT/events.txt" >&2 \
    || { echo "cannot record the process overlap warning" >&2; exit 1; }
fi
if [ -z "$LOAD_UNIT" ] && [ "$AC_SEEN" != 1 ]; then
  echo "WARNING: no AC unplug was seen during the capture" | tee -a "$OUT/events.txt" >&2 || { echo "cannot record the no-unplug warning" >&2; exit 1; }
fi
stop_units || { sync; exit 1; }
sync "$OUT"/* || { echo "final flush of $OUT to disk failed" >&2; exit 1; }
check_journal
[ -z "$INCOMPLETE" ] || { echo "capture incomplete: $INCOMPLETE ($OUT)" >&2; exit 1; }
echo "done: $OUT"
