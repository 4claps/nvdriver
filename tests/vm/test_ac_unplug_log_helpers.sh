#!/usr/bin/env bash
# Host test (no GPU, no nvidia-smi): the pure helpers of tools/ac_unplug_log.sh and, where a user systemd exists,
# its unit handling with harmless loads (sleep, fork, exit status, TERM ignored). Units use this run's own names.
set -u
SRC="$(cd "$(dirname "$0")/../.." && pwd)/tools/ac_unplug_log.sh"
T=$(mktemp -d)
UNITS=()
# stop_units keeps unconfirmed names, so one retry (with the real SC, even if a test replaced it) can finish the job
MOCK="actest-mock-$$-$(date +%s)" # every mock unit name starts with this run's unique prefix and is never a real unit
# the real SC is restored first; mock names (registered by the mock cases below) are dropped so a failed assertion
# can never hand them to the real systemctl: only real units started by this run are stopped
cleanup() { eval "$(sed -n '/^SC() /p' "$SRC")"; local k=() u; for u in "${UNITS[@]}"; do case $u in "$MOCK"-*) ;; *) k+=("$u");; esac; done; UNITS=(${k[@]+"${k[@]}"}); stop_units 2>/dev/null || { sleep 2; stop_units 2>/dev/null; }; rm -rf "$T"; }
trap cleanup EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }
for f in B norm_bdf proc_hides_tasks unit_show cgroup_empty tasks_empty stop_confirmed load_verdict helpers_alive stop_units run_unit; do eval "$(sed -n "/^$f() {/,/^}/p" "$SRC")"; done
eval "$(sed -n '/^SC() /p;/^unit_active() /p' "$SRC")"

# B passes output and the exit status through, even a nonzero one
[ "$(B echo hi)" = hi ] || fail "B output"
B sh -c 'exit 3' >/dev/null; [ $? -eq 3 ] || fail "B status"

# the hidepid test health_gate uses (the shipped function, on fake mounts files)
hid() { echo "proc /proc proc $1 0 0" > "$T/mounts"; proc_hides_tasks "$T/mounts"; }
hid rw,hidepid=2 || fail "hidepid=2"
hid rw,hidepid=ptraceable || fail "hidepid=ptraceable"
hid rw,hidepid=off && fail "hidepid=off"
hid rw && fail "no hidepid"

# bus ids from nvidia-smi (8-digit domain) and CUDA (4-digit) compare equal, a different one does not
[ "$(norm_bdf 00000000:01:00.0)" = "$(norm_bdf 0000:01:00.0)" ] || fail "norm_bdf equal"
[ "$(norm_bdf 0000:0A:00.0)" = "$(norm_bdf 00000000:0a:00.0)" ] || fail "norm_bdf case"
[ "$(norm_bdf 0000:02:00.0)" != "$(norm_bdf 0000:01:00.0)" ] || fail "norm_bdf differ"
[ "$(norm_bdf 0000:01:00.0)" = 0000:01:00.0 ] || fail "norm_bdf form"

# argument refusals happen before any health or GPU access
bash "$SRC" -d 5 -- true >/dev/null 2>"$T/err"; [ $? -eq 2 ] || fail "load without -P not refused"
grep -q 'needs -P' "$T/err" || fail "refusal message"
bash "$SRC" -d 5 -P >/dev/null 2>&1; [ $? -eq 2 ] || fail "-P without a load not refused"

# cgroup_empty: "?" (unread) is no proof; an empty name, a missing directory or populated 0 are
CGROOT=$T/cg; mkdir -p "$CGROOT/g1" "$CGROOT/g2"
printf 'populated 1\nfrozen 0\n' > "$CGROOT/g1/cgroup.events"; printf 'populated 0\nfrozen 0\n' > "$CGROOT/g2/cgroup.events"
U_CG="?"; cgroup_empty && fail "unread ControlGroup accepted"
U_CG=""; cgroup_empty || fail "empty ControlGroup refused"
U_CG=/gone; cgroup_empty || fail "missing cgroup directory refused"
U_CG=/g1; cgroup_empty && fail "populated 1 accepted"
U_CG=/g2; cgroup_empty || fail "populated 0 refused"
mkdir "$CGROOT/g3"; U_CG=/g3; cgroup_empty && fail "unreadable cgroup.events accepted"
CGROOT=/sys/fs/cgroup

# stop_confirmed with a scripted systemctl: inactive/failed alone is not enough, the cgroup must be provably empty
sc_stub() { # STATE LOADSTATE TASKS CG|- ; SHOWFAIL=1 makes `show` fail
  SC() { case $1 in
      is-active) echo "$SC_STATE";;
      show) [ -z "${SC_SHOWFAIL:-}" ] || return 1; echo "LoadState=$SC_LOAD"; echo "TasksCurrent=$SC_TASKS"; [ "$SC_CG" = - ] || echo "ControlGroup=$SC_CG";;
    esac; }
}
sc_stub; CGROOT=$T/cg2; mkdir -p "$CGROOT/busy" "$CGROOT/idle"
printf 'populated 1\n' > "$CGROOT/busy/cgroup.events"; printf 'populated 0\n' > "$CGROOT/idle/cgroup.events"
sc() { SC_STATE=$1 SC_LOAD=$2 SC_TASKS=$3 SC_CG=$4 SC_SHOWFAIL=${5:-}; export SC_STATE SC_LOAD SC_TASKS SC_CG SC_SHOWFAIL; stop_confirmed u; }
sc failed loaded 1 /busy && fail "failed unit with tasks confirmed"
sc failed loaded "[not set]" "" && true || fail "failed and empty (no cgroup) refused"
sc failed loaded "[not set]" /busy && fail "failed, tasks not set, populated cgroup confirmed"
sc failed loaded "[not set]" /idle || fail "failed, populated 0 refused"
sc failed loaded "[not set]" - && fail "failed with unread ControlGroup confirmed"
sc inactive loaded 2 /busy && fail "inactive unit with tasks confirmed"
sc inactive loaded 0 "" || fail "inactive with 0 tasks refused"
sc inactive not-found "[not set]" - || fail "unit unknown to systemd refused"
sc failed loaded 1 /busy 1 && fail "unreadable show confirmed"
sc active loaded 0 "" && fail "active unit confirmed"
sc "" loaded 0 "" && fail "unknown is-active output confirmed"
# a failed unit that still has processes stays in UNITS (retry and manual-stop message), a clean one leaves
SC_STATE=failed SC_LOAD=loaded SC_TASKS=1 SC_CG=/busy; export SC_STATE SC_LOAD SC_TASKS SC_CG
UNITS=($MOCK-x.service); SC_SHOWFAIL=; stop_units 2>/dev/null && fail "failed unit with processes dropped"
[ "${UNITS[*]}" = $MOCK-x.service ] || fail "unit with processes forgotten"
SC_TASKS="[not set]"; SC_CG=""; stop_units || fail "failed and empty not stopped"
UNITS=(); unset SC_STATE SC_LOAD SC_TASKS SC_CG SC_SHOWFAIL; CGROOT=/sys/fs/cgroup; eval "$(sed -n '/^SC() /p' "$SRC")"

# unit handling needs a user systemd: skip visibly without one
case $(systemctl --user is-system-running 2>/dev/null) in
  running|degraded) ;;
  *) echo "SKIP: no user systemd, unit tests not run"; exit 77;; # 77: validate_all reports SKIP, not PASS
esac
sv=$(systemd-run --version 2>/dev/null | awk 'NR==1 {print $2 + 0}')
[ "${sv:-0}" -ge 254 ] || { echo "SKIP: systemd ${sv:-?} < 254 (systemd-run --expand-environment=no), unit tests not run"; exit 77; }
GPU_IDX=2; OUT=$T; UNIT_PREFIX="actest-$$-$(date +%s)"; LOAD_UNIT=""
verdict_of() { # SUFFIX [-p PROP...] -- CMD: start a load unit and return its verdict after SETTLE seconds
  local s=$1; shift
  LOAD_UNIT="$UNIT_PREFIX-$s"
  run_unit "$s" "$T/$s.log" -p RemainAfterExit=yes "$@" || fail "cannot start $s"
  sleep "${SETTLE:-1.5}"; load_verdict 2>"$T/$s.err"; return $?
}
SETTLE=0.5 verdict_of run -- sleep 30; [ $? -eq 1 ] || fail "running load not reported as running"
SETTLE=1.5 verdict_of ok -- true; [ $? -eq 0 ] || fail "clean exit not accepted"
verdict_of bad -- sh -c 'echo out; exit 3'; [ $? -eq 2 ] || fail "exit 3 accepted"
grep -q out "$T/bad.log" || fail "load output not in its log"
verdict_of fork -- sh -c 'sleep 60 & exit 0'; [ $? -eq 2 ] || fail "left-behind worker accepted"
grep -q 'left process' "$T/fork.err" || fail "worker message"
# a TERM-ignoring load still ends at its deadline: RuntimeMaxSec, then KILL after TimeoutStopSec
SETTLE=10 verdict_of ign -p RuntimeMaxSec=2 -p TimeoutStopSec=2 -- sh -c 'trap "" TERM; while :; do sleep 1; done'
[ $? -eq 2 ] || fail "deadline did not end a TERM-ignoring load"
verdict_of lit -- echo '${HOME}x $$'; grep -qF '${HOME}x $$' "$T/lit.log" || fail "load argv was expanded by systemd"
# the GPU selection is explicit, whatever the caller (or the user manager) has
CUDA_VISIBLE_DEVICES=7 verdict_of env -- sh -c 'echo "$CUDA_VISIBLE_DEVICES $CUDA_DEVICE_ORDER"'; grep -qx '2 PCI_BUS_ID' "$T/env.log" || fail "CUDA selection not explicit: $(cat "$T/env.log")"
# a clean exited unit reports no tasks and no cgroup: accepted only through the second proof
U_CG="?"; verdict_of cg -- true; [ $? -eq 0 ] || fail "clean exit refused"
unit_show "$LOAD_UNIT"; [ "$U_TASKS" = "[not set]" ] && [ -z "$U_CG" ] || echo "note: this systemd reports tasks '$U_TASKS' cgroup '$U_CG'"
LOAD_UNIT="$UNIT_PREFIX-nonexistent"; load_verdict 2>/dev/null; [ $? -eq 2 ] || fail "unreadable state accepted"
# helpers_alive: a helper that exited is noticed, a running one is not a failure
stop_units || fail "stop_units after the load cases"
UNITS=(); LOAD_UNIT="x"; run_unit h1 "$T/h1.log" -- sleep 30 || fail "start h1"
helpers_alive || fail "running helper reported dead"
run_unit h2 "$T/h2.log" -- true; sleep 1
helpers_alive && fail "exited helper not noticed"
# stop_units takes every registered unit down, including a worker its command forked
stop_units || fail "stop_units rc"
# a systemctl that cannot confirm the stop (hang or failure) is not "stopped": stop_units must fail, not forget the unit
run_unit h3 "$T/h3.log" -- sleep 30 || fail "start h3"
SC() { return 1; }
stop_units 2>/dev/null && fail "unconfirmed stop treated as stopped"
eval "$(sed -n '/^SC() /p' "$SRC")"
[ "${#UNITS[@]}" -eq 1 ] || fail "unconfirmed unit forgotten (${#UNITS[@]} left)"
stop_units || fail "retry of the retained unit"
# retained units keep registration order over several failing passes: the load is still stopped before its helpers
UNITS=($MOCK-a.service $MOCK-b.service $MOCK-c.service); ORDER=$T/order; : > "$ORDER"
SC() { case $1 in stop) echo "$2" >> "$ORDER"; return 1;; esac; return 1; }
for pass in 1 2 3; do stop_units 2>/dev/null && fail "unconfirmed units accepted"; done
[ "${UNITS[*]}" = "$MOCK-a.service $MOCK-b.service $MOCK-c.service" ] || fail "order changed: ${UNITS[*]}"
[ "$(tr '\n' ' ' < "$ORDER")" = "$MOCK-c.service $MOCK-b.service $MOCK-a.service $MOCK-c.service $MOCK-b.service $MOCK-a.service $MOCK-c.service $MOCK-b.service $MOCK-a.service " ] || fail "stop order: $(tr '\n' ' ' < "$ORDER")"
UNITS=(); eval "$(sed -n '/^SC() /p' "$SRC")"
ul=$(systemctl --user list-units --all --plain --no-legend "$UNIT_PREFIX-*") || fail "systemctl list-units failed: no proof that no units are left"
[ -z "$ul" ] || {
  systemctl --user list-units --all --plain --no-legend "$UNIT_PREFIX-*" >&2; fail "units left after stop_units"; }

# end-to-end with stub binaries in a private PATH (no GPU, no real nvidia-smi): success, failure, INT and TERM
STUB=$T/stub; mkdir -p "$STUB" "$T/ps/ACAD" "$T/ps/BAT1" "$T/out"
printf 1 > "$T/ps/ACAD/online"; printf Discharging > "$T/ps/BAT1/status"; printf 15000000 > "$T/ps/BAT1/power_now"
cat > "$STUB/nvidia-smi" <<'S'
#!/bin/sh
case "$*" in
  *pci.bus_id*) [ -e @T@/busstderr ] && echo "ld.so: object cannot be preloaded" >&2; echo 00000000:01:00.0;;
  *--query-gpu=*) [ -e @T@/smislow ] && sleep "$(cat @T@/smislow)"; [ -e @T@/smifail ] && exit 1; [ -e @T@/smistderr ] && echo "ld.so: object cannot be preloaded" >&2; echo "2026/12/15 10:00:00.000, 20.0, 80.0, 90.0, 300, 400, P8, 40, 0, 0x0";;
  *) [ -e @T@/reportfail ] && exit 1; echo "stub nvidia-smi report";;
esac
S
python3 - "$STUB/nvidia-smi" "$T" <<'PY'
import sys; p, t = sys.argv[1:3]; s = open(p).read().replace("@T@", t); open(p, "w").write(s)
PY
printf '#!/bin/sh\necho "nvidia 1 0"\n' > "$STUB/lsmod"
for t in acpi_listen udevadm journalctl; do
  printf '#!/bin/sh\n[ "%s" = journalctl ] && [ -e %s/jhint ] && echo "Hint: You are currently not seeing messages from other users and the system."\nexec sleep "$(cat %s/helperlife 2>/dev/null || echo 600)"\n' "$t" "$T" "$T" > "$STUB/$t"
done
# a healthy, fixed process list, taint and mounts: the host's own state must not decide this offline test
printf '#!/bin/sh\nif [ -e %s/psD ]; then echo "D nv_open_q"; else echo "S sh"; fi\n' "$T" > "$STUB/ps"
printf 0 > "$T/taint0"; printf 'proc /proc proc rw 0 0\n' > "$T/mounts0"; export AC_UNPLUG_TAINT=$T/taint0 AC_UNPLUG_MOUNTS=$T/mounts0
chmod +x "$STUB"/*
[ "$(PATH=$STUB:$PATH command -v nvidia-smi)" = "$STUB/nvidia-smi" ] || { echo "SKIP: stub binaries not executable here (noexec tmp?), end-to-end part not run"; exit 77; }
base_of() { basename "$(ls -d "$T"/out/*/ | tail -1)"; }
units_left() { local o; o=$(systemctl --user list-units --all --plain --no-legend "acul-$(echo "$1" | tr -c 'A-Za-z0-9\n' '-')*") || { echo "?"; return; }; printf '%s\n' "$o" | grep -c .; } # "?" (never 0) when systemctl fails
e2e() { # EXTRA_SH_FOR_LOAD ; runs the script with stubs, SIGNAL after N seconds if SIG is set
  rm -rf "$T/out"/*; : > "$T/e2e.out"
  python3 - "$SRC" "$T" "$STUB" "$1" "${SIG:-}" "${SIG_AFTER:-3}" <<'PY'
import os, signal, subprocess, sys, time
src, t, stub, load, sig, after = sys.argv[1:7]
env = dict(os.environ, PATH=f"{stub}:{os.environ['PATH']}", AC_UNPLUG_PS=f"{t}/ps", AC_UNPLUG_OUT=f"{t}/out")
env.pop("CUDA_VISIBLE_DEVICES", None)
unplug = float(os.environ.get("UNPLUG_AT", "0"))
if unplug:
    import threading
    def pull():  # relative to the logger's "UNPLUG NOW" line: an earlier unplug is refused by the script
        for _ in range(600):
            if "UNPLUG NOW" in open(f"{t}/e2e.out").read(): break
            time.sleep(0.05)
        time.sleep(unplug); open(f"{t}/ps/ACAD/online", "w").write("0")
    threading.Thread(target=pull, daemon=True).start()
open(f"{t}/ps/ACAD/online", "w").write("1")
args = ["bash", src, "-d", os.environ.get("E2E_D", "6"), "-i", os.environ.get("E2E_I", "0.5")]
args += [] if os.environ.get("E2E_NOLOAD") else ["-P", "--", "sh", "-c", load]
p = subprocess.Popen(args, env=env,
                     stdout=open(f"{t}/e2e.out", "w"), stderr=subprocess.STDOUT, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
if sig:
    time.sleep(float(after)); p.send_signal(getattr(signal, "SIG" + sig))
try:
    sys.exit(p.wait(timeout=90))
except subprocess.TimeoutExpired:
    p.send_signal(signal.SIGTERM)  # do not leave the logger and its units behind
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill()
    sys.exit(99)
PY
}
e2e 'echo pci_bus_id=0000:01:00.0; echo load_ready=1; sleep 2'; rc=$?
[ $rc -eq 0 ] && grep -q '^done:' "$T/e2e.out" || { cat "$T/e2e.out" >&2; fail "stub run did not finish cleanly (rc=$rc)"; }
D=$(ls -d "$T"/out/*/ | tail -1); [ "$(wc -l < "$D/samples.csv")" -ge 3 ] || fail "no samples recorded"
grep -q 'identity verified' "$D/before.txt" || fail "identity not recorded"
grep -q "no AC transition was observed" "$D/events.txt" || fail "no-transition run not flagged"
# health gate: a non-numeric or empty taint value is refused with a message (never reaches bash arithmetic), oops taint is refused
for tv in abc "" "1 2" 0x80; do
  printf '%s' "$tv" > "$T/taint"; AC_UNPLUG_TAINT=$T/taint e2e 'true'; rc=$?
  [ $rc -eq 1 ] && grep -q "non-numeric kernel taint" "$T/e2e.out" && ! grep -q 'UNPLUG NOW' "$T/e2e.out" || { cat "$T/e2e.out" >&2; fail "taint '$tv' not refused (rc=$rc)"; }
done
printf 128 > "$T/taint"; AC_UNPLUG_TAINT=$T/taint e2e 'true'; rc=$?
[ $rc -eq 1 ] && grep -q "kernel oops taint (128)" "$T/e2e.out" || fail "oops taint not refused (rc=$rc)"
printf 4 > "$T/taint"; AC_UNPLUG_TAINT=$T/taint E2E_D=2 e2e 'echo pci_bus_id=0000:01:00.0; echo load_ready=1'; [ $? -eq 0 ] || fail "non-oops taint refused"
# battery power: missing -> NA, 0 -> 0.000, 42000000 -> 42.000 (column 4 of samples.csv)
bw() { rm -f "$T/ps/BAT1/power_now" "$T/ps/BAT1/current_now" "$T/ps/BAT1/voltage_now"; [ -z "$1" ] || printf %s "$1" > "$T/ps/BAT1/power_now"
  E2E_D=2 e2e 'echo pci_bus_id=0000:01:00.0; echo load_ready=1' || fail "battery run ($1) did not finish"
  awk -F, 'NR==2 {print $4}' "$T/out"/*/samples.csv; }
[ "$(bw '')" = NA ] || fail "missing battery power not NA"
[ "$(bw 0)" = 0.000 ] || fail "battery power 0 not 0.000"
[ "$(bw 42000000)" = 42.000 ] || fail "battery power 42000000 not 42.000"
printf 15000000 > "$T/ps/BAT1/power_now"
# refusal paths that stop GPU access on a sick driver / stop "done" on an incomplete capture (each must end rc 1, never "done:")
LDR='echo pci_bus_id=0000:01:00.0; echo load_ready=1;'
refuses() { local what=$1 pat=$2 rc=$3; [ "$rc" -eq 1 ] && grep -q "$pat" "$T/e2e.out" && ! grep -q '^done:' "$T/e2e.out" || { cat "$T/e2e.out" >&2; fail "$what (rc=$rc)"; }
  [ -n "$(ls -d "$T"/out/*/ 2>/dev/null)" ] && { [ "$(units_left "$(base_of)")" = 0 ] || fail "$what: units left after the refusal"; }; }
nsamples() { wc -l < "$(ls -d "$T"/out/*/ | tail -1)samples.csv"; }
e2e 'echo pci_bus_id=0000:02:00.0; echo load_ready=1; sleep 5'; refuses "gpu identity mismatch" "gpu mismatch" $?
: > "$T/psD"; e2e "$LDR sleep 3"; refuses "D-state nvidia task at the start" "D-state nvidia task" $?; rm -f "$T/psD"
E2E_D=8 e2e "$LDR sleep 1; touch $T/psD; sleep 12"; refuses "D-state appearing mid-run" "D-state nvidia task" $?; rm -f "$T/psD"
[ "$(nsamples)" -le 6 ] || fail "sampling went on after the D-state appeared ($(nsamples) samples): the per-sample health gate is missing"
E2E_D=6 e2e "$LDR sleep 1; touch $T/smifail; sleep 8"; refuses "failed nvidia-smi sample" "sample query failed" $?; rm -f "$T/smifail"
E2E_D=3 e2e "$LDR sleep 1; touch $T/reportfail; sleep 6"; refuses "incomplete final report" "final nvidia-smi report incomplete" $?; rm -f "$T/reportfail"
: > "$T/busstderr"; e2e "$LDR sleep 3"; refuses "stderr text in the bus id" "unexpected nvidia-smi bus id" $?; rm -f "$T/busstderr"
E2E_D=6 e2e "$LDR sleep 1; touch $T/smistderr; sleep 8"; refuses "stderr text in the sampled value" "not 10 fields" $?; rm -f "$T/smistderr"
printf 3 > "$T/helperlife"; E2E_D=6 e2e "$LDR sleep 12"; refuses "helper dying mid-run" "helper exited mid-run" $?
printf 5 > "$T/helperlife"; E2E_D=2 e2e "$LDR sleep 9"; refuses "helper dying in the final wait" "exited during the final wait" $?; rm -f "$T/helperlife"
: > "$T/jhint"; e2e "$LDR sleep 3"; refuses "journal without access reported complete" "capture incomplete" $?; rm -f "$T/jhint"
e2e "$LDR exit 3"; refuses "failed load got the prompt" "failed before the prompt" $?
! grep -q 'UNPLUG NOW' "$T/e2e.out" || fail "failed load printed UNPLUG NOW"
# the AC transition is dated at the AC read, not after a slow GPU query
printf 3 > "$T/smislow"; UNPLUG_AT=1 E2E_D=7 e2e "$LDR sleep 12"; rc=$?; rm -f "$T/smislow"
[ $rc -eq 0 ] && grep -q '^done:' "$T/e2e.out" || { cat "$T/e2e.out" >&2; fail "slow query run did not finish (rc=$rc)"; }
ev=$(sed -n 's/^AC 1 -> 0 at //p' "$(ls -d "$T"/out/*/ | tail -1)events.txt" | head -1); sd=$(awk -F, '$2 == 0 {print $1; exit}' "$(ls -d "$T"/out/*/ | tail -1)samples.csv")
[ -n "$ev" ] && [ -n "$sd" ] || fail "slow query: no transition or no ac=0 sample"
[ "$(awk -v e="$(date -d "${ev%.*}" +%s)" -v s="${sd%.*}" 'BEGIN { print (e - s < 2) ? 1 : 0 }')" = 1 ] || fail "AC transition dated after the GPU query ($ev vs sample $sd)"
# a non-root run whose mounts file cannot be read is refused (hidepid unknown)
if [ "$(id -u)" -ne 0 ]; then AC_UNPLUG_MOUNTS=$T/nomounts e2e "$LDR sleep 3"; refuses "unreadable mounts file" "cannot read the mounts file" $?; fi
# the gate-input hooks alone (a real capture, no AC_UNPLUG_PS) are refused
AC_UNPLUG_TAINT=$T/taint0 bash "$SRC" -d 2 >"$T/hook.out" 2>&1; [ $? -eq 1 ] && grep -q "honoured only by the host tests" "$T/hook.out" || fail "gate hook honoured outside the host tests"
# a capture without a load that saw no unplug says so
E2E_NOLOAD=1 E2E_D=2 e2e ''; rc=$?
[ $rc -eq 0 ] && grep -q '^done:' "$T/e2e.out" && grep -q "no AC unplug was seen" "$T/e2e.out" || { cat "$T/e2e.out" >&2; fail "no-load capture without an unplug not flagged (rc=$rc)"; }
[ "$(units_left "$(base_of)")" = 0 ] || fail "units left after the refusal paths"
# overlap evidence: the load must be seen running AFTER the first AC transition; a later unplug or the same interval never counts
# ov prints the events plus the run's status; every positive case goes through okrun, so a failed run cannot pass
ov() { UNPLUG_AT=$1 e2e "$2"; local rc=$?; D=$(ls -d "$T"/out/*/ | tail -1); [ -f "$D/events.txt" ] && cat "$D/events.txt"; echo "OV_RC=$rc"; echo "OV_DONE=$(grep -c '^done:' "$T/e2e.out")"; }
okrun() { grep -qx 'OV_RC=0' <<<"$1" && grep -qx 'OV_DONE=1' <<<"$1" || { cat "$T/e2e.out" >&2; fail "run did not finish cleanly: $2"; }; }
LD='echo pci_bus_id=0000:01:00.0; echo load_ready=1;'
o=$(ov 4.5 "$LD sleep 1"); okrun "$o" "end then unplug"; grep -q "not seen running after the first AC transition" <<<"$o" || fail "end then unplug not flagged"
o=$(ov 1.5 "$LD sleep 4"); okrun "$o" "unplug then end"; grep -q "AC 1 -> 0" <<<"$o" || fail "unplug then end: transition not recorded"
grep -q "unverified" <<<"$o" && fail "unplug then end (load still running after it) flagged"
o=$(ov 0 "$LD sleep 1; printf 0 > $T/ps/ACAD/online"); okrun "$o" "same interval"; grep -q "not seen running after the first AC transition" <<<"$o" || fail "same interval not flagged"
[ "$(units_left "$(base_of)")" = 0 ] || fail "units left after a normal run"
# F1: AC offline before the prompt is refused and the prompt is never printed; an unplug right after the prompt is accepted
e2e "$LD printf 0 > $T/ps/ACAD/online; sleep 5"; rc=$?
[ $rc -eq 1 ] && grep -q 'AC went offline before logging started' "$T/e2e.out" && ! grep -q 'UNPLUG NOW' "$T/e2e.out" || { cat "$T/e2e.out" >&2; fail "offline-before-prompt not refused (rc=$rc) or prompt printed"; }
o=$(ov 0.01 "$LD sleep 4"); okrun "$o" "unplug right after the prompt"
grep -q "AC 1 -> 0" <<<"$o" || fail "unplug right after the prompt was refused or not recorded"
# ready line: identity alone is not process overlap; ready then unplug is verified; a load that ends or stalls before ready is unverified
LI='echo pci_bus_id=0000:01:00.0;'
o=$(ov 1 "$LI sleep 4"); okrun "$o" "identity without ready"; grep -q "AC 1 -> 0" <<<"$o" && grep -q "never printed load_ready=1" <<<"$o" || fail "identity without ready not reported unverified"
o=$(ov 1 "$LI sleep 2; echo load_ready=1; sleep 5"); okrun "$o" "ready then unplug"; grep -q "AC 1 -> 0" <<<"$o" && ! grep -q unverified <<<"$o" || fail "ready then unplug not verified: $o"
o=$(ov 0.5 "$LI exit 0"); okrun "$o" "load exits before ready"; grep -q "never printed load_ready=1" <<<"$o" || fail "load exiting before ready not reported"
# bounded: the load records its start, the unplug (prompt + 0.5 s) must come ~2 s after it, not after the load ended (12 s)
o=$(AC_UNPLUG_READY_WAIT=2 E2E_D=3 ov 0.5 "$LI date +%s > $T/ls; sleep 12"); okrun "$o" "ready timeout"
ut=$(sed -n 's/^AC 1 -> 0 at //p' <<<"$o" | head -1); [ -n "$ut" ] || fail "ready timeout: no transition recorded"
[ $(( $(date -d "${ut%.*}" +%s) - $(cat "$T/ls") )) -lt 8 ] || fail "ready wait not bounded (unplug came $(( $(date -d "${ut%.*}" +%s) - $(cat "$T/ls") )) s after the load started)"
grep -q "never printed load_ready=1" <<<"$o" || fail "ready timeout not reported"
grep -q 'UNPLUG NOW' "$T/e2e.out" || fail "prompt not printed after the ready timeout"
# slow queries count against the deadline: every `systemctl show` takes 2 s here, the wait is 3 s of elapsed time
REALSC=$(command -v systemctl)
printf '#!/bin/sh\n[ "$2" = show ] && [ -e "%s/slowshow" ] && sleep 2\nexec "%s" "$@"\n' "$T" "$REALSC" > "$STUB/systemctl"; chmod +x "$STUB/systemctl"
: > "$T/slowshow"
o=$(AC_UNPLUG_READY_WAIT=3 E2E_D=3 ov 0.5 "$LI date +%s > $T/ls; sleep 12"); rm -f "$T/slowshow"; okrun "$o" "slow queries"
ut=$(sed -n 's/^AC 1 -> 0 at //p' <<<"$o" | head -1); [ -n "$ut" ] || fail "slow queries: no transition recorded"
[ $(( $(date -d "${ut%.*}" +%s) - $(cat "$T/ls") )) -lt 14 ] || fail "ready wait counted iterations, not elapsed time (unplug $(( $(date -d "${ut%.*}" +%s) - $(cat "$T/ls") )) s after the load started)"
rm -f "$STUB/systemctl"
# ready printed after the initial wait (3 s in, wait is 1 s) is latched during the capture; the unplug (4 s after the prompt) follows it
o=$(AC_UNPLUG_READY_WAIT=1 E2E_D=8 ov 4 "$LI sleep 3; echo load_ready=1; sleep 9"); okrun "$o" "late ready"
grep -q "AC 1 -> 0" <<<"$o" && ! grep -q unverified <<<"$o" || fail "ready printed after the initial wait was not latched: $o"
# State table (ready x load -> warning); the rows not listed here are covered above:
#   ready never ............................ load running / ended -> "never printed"   (identity without ready; exits before ready)
#   ready before the wait ends ............. running after AC -> verified; ended before AC / same interval -> "not seen running"
#   ready after the wait, before AC ........ running after AC -> verified (late ready above); ended before AC -> "not seen running" (regression row, passes on the old script too)
#   ready only after AC .................... running / ended -> "became ready only after the first recorded unplug"
#   no AC transition ....................... "no AC transition was observed"
o=$(AC_UNPLUG_READY_WAIT=1 E2E_D=8 ov 4 "$LI sleep 1; echo load_ready=1; sleep 1"); okrun "$o" "ready after wait, load ended before AC"
grep -q "not seen running after the first AC transition" <<<"$o" || fail "ready after the wait, load ended before AC: wrong warning: $o"
o=$(AC_UNPLUG_READY_WAIT=1 E2E_D=8 ov 0.5 "$LI sleep 4; echo load_ready=1; sleep 6"); okrun "$o" "ready after AC, load running"
grep -q "became ready only after the first recorded unplug" <<<"$o" || fail "ready after AC (running) not flagged as late: $o"
o=$(AC_UNPLUG_READY_WAIT=1 E2E_D=8 ov 0.5 "$LI sleep 4; echo load_ready=1"); okrun "$o" "ready after AC, load ended"
grep -q "became ready only after the first recorded unplug" <<<"$o" || fail "ready after AC (ended) not flagged as late: $o"
#   ready after the last AC-online sample, before the sample that detects the unplug -> late text (same interval)
o=$(AC_UNPLUG_READY_WAIT=1 E2E_D=10 E2E_I=3 ov 1 "$LI sleep 3; echo load_ready=1; sleep 12"); okrun "$o" "ready in the unplug sample interval"
grep -q "AC 1 -> 0" <<<"$o" && grep -q "became ready only after the first recorded unplug (or within the sample interval" <<<"$o" || fail "ready between the unplug and its detecting sample verified overlap: $o"
#   ready printed after the last sample, load exits: only the final latch sees it -> "no AC transition", not "never printed"
o=$(AC_UNPLUG_READY_WAIT=1 E2E_D=3 E2E_I=2 ov 99 "$LI sleep 3.5; echo load_ready=1"); okrun "$o" "ready after the last sample"
grep -q "no AC transition was observed" <<<"$o" || fail "ready seen only by the final latch reported wrongly: $o"
# F3: transition recorded in the LAST sample iteration; only the final wait loop sees the load running after it
o=$(E2E_D=4 E2E_I=2 ov 1 "$LD sleep 6"); okrun "$o" "final-loop case"; grep -q "AC 1 -> 0" <<<"$o" || fail "final-loop case: no transition recorded"
grep -q "unverified" <<<"$o" && fail "final wait loop did not count the load running after the transition"
e2e 'echo pci_bus_id=0000:01:00.0; exit 3'; rc=$?
[ $rc -eq 1 ] && ! grep -q '^done:' "$T/e2e.out" || { cat "$T/e2e.out" >&2; fail "failed load gave rc=$rc or printed done"; }
grep -q 'failed before it was ready' "$T/e2e.out" && ! grep -q 'UNPLUG NOW' "$T/e2e.out" || { cat "$T/e2e.out" >&2; fail "a load that died during the ready wait still got the prompt"; }
[ "$(units_left "$(base_of)")" = 0 ] || fail "units left after a failed load"
for sg in INT:130 TERM:143; do
  SIG=${sg%%:*} SIG_AFTER=3 e2e 'echo pci_bus_id=0000:01:00.0; echo load_ready=1; sleep 30'; rc=$?
  [ $rc -eq "${sg##*:}" ] || { cat "$T/e2e.out" >&2; fail "SIG${sg%%:*} gave rc=$rc, want ${sg##*:}"; }
  grep -q '^done:' "$T/e2e.out" && fail "done printed after SIG${sg%%:*}"
  [ "$(units_left "$(base_of)")" = 0 ] || fail "units left after SIG${sg%%:*}"
done
echo "ac_unplug_log helpers: ok"
