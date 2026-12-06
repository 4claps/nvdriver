#!/usr/bin/env bash
# tests.sh — build a fake sysfs tree in a temp dir and exercise both tools.
# Prints PASS/FAIL per case and a total. Exit 0 only if everything passes.
set -u
cd "$(dirname "$0")"

ROOT=$(mktemp -d); trap 'rm -rf "$ROOT"' EXIT
D1=0000:03:00.0
D2=0000:04:00.0
pass=0
fail=0

check() { # name expected actual
  if [ "$2" = "$3" ]; then
    echo "PASS: $1"
    pass=$((pass+1))
  else
    echo "FAIL: $1 (expected '$2', got '$3')"
    fail=$((fail+1))
  fi
}

set_die() { # dierel temp gpc busy(empty=absent)
  local d="$ROOT/sys/bus/pci/devices/$1"
  printf '%s\n' "$2" > "$d/gm107_temp"
  printf '%s\n' "$3" > "$d/gm107_gpc_n"
  rm -f "$d/gm107_busy"
  if [ -n "$4" ]; then printf '%s\n' "$4" > "$d/gm107_busy"; fi
}

first_field() { cut -d' ' -f1 "$1" | tr -d '\n'; }

build_tree() {
  rm -rf "$ROOT"
  mkdir -p "$ROOT/sys/bus/pci/drivers/nvidia_rs"
  mkdir -p "$ROOT/sys/bus/pci/devices/$D1" "$ROOT/sys/bus/pci/devices/$D2"
  ln -s "../devices/$D1" "$ROOT/sys/bus/pci/drivers/nvidia_rs/$D1"
  ln -s "../devices/$D2" "$ROOT/sys/bus/pci/drivers/nvidia_rs/$D2"
  # die 03: temp 34, N 45 (cfg form), busy present
  set_die "$D1" "34 raw20400=00000022 raw20460=badf5040" \
    "45 cfg=00010000 coeff=00022d08 cfg2=0200f4f4 slowdown=41001d14 sel=00000001 pwm=00000024" \
    "samples=123456 gr=40000 gr_eng=41000 copy=900 period_us=2000"
  # die 04: temp 50, N 41, busy file missing (older driver)
  set_die "$D2" "50 raw20400=00000032" "41 cfg=00010000 coeff=00022d08" ""
}

build_tree

# ---------- case 1: smi --json shows both dies with right temp/N/MHz ----------
json=$(python3 nvrs_smi.py --sysfs-root "$ROOT" --json)
got=$(printf '%s' "$json" | python3 -c '
import json, sys
d = {r["die"]: r for r in json.load(sys.stdin)}
print(len(d),
      d["03"]["temp"], d["03"]["n"], d["03"]["mhz"],
      d["04"]["temp"], d["04"]["n"], d["04"]["mhz"])')
# MHz: round(45*1032/37)=1255 ; round(41*1032/37)=1144
check "case1 json: 2 dies, temp/N/MHz correct" "2 34 45 1255 50 41 1144" "$got"

# ---------- case 2: smi --prom writes all metric names ----------
timeout 2 python3 nvrs_smi.py --sysfs-root "$ROOT" --prom "$ROOT/nvrs.prom" >/dev/null 2>&1
for m in nvrs_die_up nvrs_die_temp_celsius nvrs_die_gpc_n nvrs_die_clock_mhz \
         nvrs_die_busy_samples_total nvrs_die_engine_busy_samples_total; do
  if grep -q "$m" "$ROOT/nvrs.prom"; then check "case2 prom contains $m" 0 0
  else check "case2 prom contains $m" 0 1; fi
done
if grep -q '^# TYPE nvrs_die_up gauge' "$ROOT/nvrs.prom" \
   && grep -q '^# TYPE nvrs_die_busy_samples_total counter' "$ROOT/nvrs.prom"; then
  check "case2 prom has HELP/TYPE lines" 0 0
else check "case2 prom has HELP/TYPE lines" 0 1; fi
if grep -q 'die="03"' "$ROOT/nvrs.prom" && grep -q 'engine="gr_eng"' "$ROOT/nvrs.prom"; then
  check "case2 prom has die/engine labels" 0 0
else check "case2 prom has die/engine labels" 0 1; fi

# ---------- case 3: thermald --once writes the right N ----------
therm_case() { # name temp gpc expected [extra args]
  local name="$1" temp="$2" gpc="$3" expected="$4"
  shift 4
  set_die "$D1" "$temp" "$gpc" "samples=1 gr=0 gr_eng=0 copy=0 period_us=2000"
  set_die "$D2" "80 hold-die" "44 cfg=1" ""   # neutral: 78<80<85 -> hold
  python3 nvrs_thermald.py --sysfs-root "$ROOT" --once "$@" >/dev/null 2>&1
  check "$name" "$expected" "$(first_field "$ROOT/sys/bus/pci/devices/$D1/gm107_gpc_n")"
}

therm_case "case3a temp 60 N 41 target 45 -> 42 (cool +1)" "60 x" "41 cfg=1" "42"
therm_case "case3b temp 86 N 45 -> 44 (hot -1)"            "86 x" "45 cfg=1" "44"
therm_case "case3c temp 90 N 45 -> 30 (crit -> min-n)"     "90 x" "45 cfg=1" "30"
therm_case "case3d temp 80 N 44 -> 44 (hold)"              "80 x" "44 cfg=1" "44"
therm_case "case3e N 19 -> unchanged (die not started)"    "60 x" "19 cfg=1" "19"
therm_case "case3e2 N 21 boot clock -> unchanged"          "60 x" "21 cfg=1" "21"

# 3h: settle. Hot for 1.5 s at a 0.1 s interval with --settle 8 -> one step only (45 -> 44);
#     with --settle 0 it keeps stepping down to min-n.
set_die "$D1" "86 x" "45 cfg=1" ""
set_die "$D2" "80 hold-die" "44 cfg=1" ""
python3 nvrs_thermald.py --sysfs-root "$ROOT" --interval 0.1 --settle 8 >/dev/null 2>&1 &
pid=$!; sleep 1.5; kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
check "case3h hot with settle 8 -> one step (44)" "44" "$(first_field "$ROOT/sys/bus/pci/devices/$D1/gm107_gpc_n")"
set_die "$D1" "86 x" "45 cfg=1" ""
python3 nvrs_thermald.py --sysfs-root "$ROOT" --interval 0.1 --settle 0 >/dev/null 2>&1 &
pid=$!; sleep 2.5; kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
check "case3i hot with settle 0 -> min-n (30)" "30" "$(first_field "$ROOT/sys/bus/pci/devices/$D1/gm107_gpc_n")"

# 3f: bad temp ("0 ...") three passes in a row -> fail-safe to min-n.
#     One process with a short interval; strikes are per-process state.
set_die "$D1" "0 raw20400=00000000" "45 cfg=1" ""
set_die "$D2" "80 hold-die" "44 cfg=1" ""
python3 nvrs_thermald.py --sysfs-root "$ROOT" --interval 0.1 >/dev/null 2>&1 &
pid=$!
sleep 1.5
kill "$pid" 2>/dev/null || true
wait "$pid" 2>/dev/null || true
check "case3f temp 0 x3 passes -> 30 (fail-safe)" "30" \
  "$(first_field "$ROOT/sys/bus/pci/devices/$D1/gm107_gpc_n")"

# 3g: --dry-run never changes the file.
therm_case "case3g --dry-run leaves file untouched" "60 x" "41 cfg=1" "41" --dry-run

# ---------- extras: spec-mandated behaviors ----------
# validation rejects bad combos with exit 2
python3 nvrs_thermald.py --once --cool 80 --hot 79 >/dev/null 2>&1
check "extra: bad cool/hot combo exits 2" "2" "$?"
python3 nvrs_thermald.py --once --min-n 19 >/dev/null 2>&1
check "extra: min-n < 20 exits 2" "2" "$?"
python3 nvrs_thermald.py --once --target-n 48 >/dev/null 2>&1
check "extra: target-n > 47 exits 2" "2" "$?"
python3 nvrs_thermald.py --once --min-n 40 --target-n 35 >/dev/null 2>&1
check "extra: min-n > target-n exits 2" "2" "$?"

# plain table mode: die 04 has no busy file -> '-' in busy columns
build_tree
out=$(python3 nvrs_smi.py --sysfs-root "$ROOT")
echo "$out" | head -1 | grep -q '^DIE  TEMP  N  MHZ  GR%  COPY%$' \
  && check "extra: table header exact" 0 0 || check "extra: table header exact" 0 1
row04=$(echo "$out" | grep '^04 ')
[ "${row04##* }" = "-" ] && [ "$(echo "$row04" | awk '{print $5}')" = "-" ] \
  && check "extra: missing busy prints '-' columns" 0 0 \
  || check "extra: missing busy prints '-' columns" 0 1

echo
echo "TOTAL: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
