# Replay testing against the stock driver

Real ioctl transcripts of the stock NVIDIA 620.73.04 open modules, recorded on the RTX 4060 Laptop
(AD107), compared with what `nvidia_rs` does for the same workloads. Three layers:

| Layer | Needs hardware | Command | Catches |
|---|---|---|---|
| Offline table check | no | `cd src/nvidia && cargo test --test stock_capture_controls` | a control the stock driver serves that our tables lack or size differently |
| Live replay gate | yes (nvidia_rs loaded) | `sh tools/ioctl_capture/replay_live.sh` | any new divergence from the unpinned device-zero stock transcript: status, missing or extra steps |
| Re-record | yes, swaps drivers | `tools/ioctl_capture/capture_stock.sh swap / run / restore` | refreshes `captures/stock/` and the golden after a driver or firmware bump |

`replay_live.sh` is deliberately limited to the unpinned device-zero workload
whose committed golden and baseline it owns.  It rejects a nonempty
`NV_CAPTURE_PCI_BUS_ID`; use the private stock/candidate workflow below for a
PCI-pinned device, and compare that pair with the matching pinned stock
reference rather than the ordinary golden or baseline.  Each live-replay
invocation takes an exclusive checkout lock and writes its transcript,
verdict, stdout, and stderr to one private run-specific directory.  At most one
live replay is admitted in a checkout; a concurrent invocation is refused.  The
lock remains inherited through capture and comparison, so a surviving child
keeps the handoff fail-closed if the replay parent is interrupted, and one
invocation cannot consume another invocation's transcript.  If a capture times
out, confirm that its surviving workload has exited before retrying; never
remove or replace the lock file to force progress.

Completed run directories are retained because they contain unmasked payloads
and machine identifiers.  After payload coverage, review, and any baseline
acceptance are complete and disposal is explicitly approved, the operator may
remove a completed run directory individually.  Preserve failed runs and runs
still under review.  Never remove `captures/ours/.replay.lock`.

## Compare saved recordings offline

Run the comparator from the repository root with an existing candidate recording:

```sh
python3 tools/ioctl_capture/replay_diff.py diff \
  captures/golden/stock-620.73.04.json cuda-basic \
  captures/ours/cuda-basic.jsonl
```

`captures/ours/cuda-basic.jsonl` in this example is a conventional saved
recording.  `replay_live.sh` writes each invocation below
`captures/ours/replay.XXXXXX/` and prints that run directory; use the printed
path when comparing a live-replay candidate.

The arguments after `diff` are the golden file, its workload name, and the
candidate JSONL file. The committed golden contains `nvidia-smi-L`,
`nvidia-smi`, and `cuda-basic`. This command reads the recordings without
opening GPU devices or loading modules.

Without a baseline, exit status 0 means the normalized comparison found no
differences; differences return 1. Add
`--baseline captures/baseline/cuda-basic.json` to compare against an existing
set of accepted differences. In that mode, 0 means no new differences under
the comparator's matching rules, and resolved differences are counted without
changing the baseline file. Accepted extra or missing steps match by kind,
the command/class or node/request fields present in the step, and status.
RM control and allocation signatures also include parameter size, regardless
of other calls in the trace. Legacy size-free RM entries cannot identify the
accepted size; review these newly reported divergences before explicitly
updating the baseline. For extra or missing UVM calls with a successful ioctl,
the signature includes `rm_status` when the trace recorded it. A baseline
entry without that field matches only another call without it.

Baseline matching ignores occurrence counts. One accepted extra control
can suppress multiple identical extras, so a passing comparison may miss
additional occurrences of an accepted divergence.
Input errors can also return nonzero; read the diagnostic before treating a
failure as a driver regression.

The golden records the stock driver's transcript. A baseline records accepted
candidate divergences from that transcript. Before updating a baseline, compare
the number of printed `NEW` lines with the header's `new` count. The default
`--limit` is 40; if the output is truncated, repeat the comparison with
`--limit <count>` large enough to show every new difference. An update writes
all current divergences, including those omitted from the printed list.

After reviewing every new difference, replace the baseline explicitly.  For a
live replay, set `replay_candidate` to the exact candidate path in the run
directory printed by `replay_live.sh`, and use that same path for both review
and acceptance.  Do not substitute an older conventional
`captures/ours/cuda-basic.jsonl` file:

```sh
replay_candidate="$PWD/captures/ours/replay.REPLACE_WITH_RUN_ID/cuda-basic.jsonl"
test -s "$replay_candidate" || exit 1
mkdir -p captures/baseline
python3 tools/ioctl_capture/replay_diff.py diff \
  captures/golden/stock-620.73.04.json cuda-basic \
  "$replay_candidate" \
  --require-verdict \
  --baseline captures/baseline/cuda-basic.json --update-baseline
```

`--require-verdict` derives the companion `.verdict` path from the selected
candidate and refuses a missing, empty, or failed verdict before comparison or
baseline acceptance.  This keeps retained partial evidence ineligible for
ordinary baseline approval.

Updating a baseline accepts the current differences and leaves the golden
unchanged. The comparator checks the normalized ioctl sequence and statuses.
Parameter size is part of alignment and the extra or missing step signatures
for `RM_CONTROL` and `RM_ALLOC`; RM baseline entries are matched by label
string. With `--diff-payload`, payload-mismatch labels omit both parameter size
and the differing byte offset. An accepted mismatch at offset 0 can therefore
suppress a new mismatch at offset 4 for the same command and size. The loader
also strips the offset suffix from legacy baseline labels before matching, so
legacy entries are not matched exactly as stored.

## Protect raw captures

Raw JSONL files contain unmasked RM payloads and machine-specific identifiers,
including the GPU UUID.  `capture_stock.sh run` now applies `umask 077` and
creates or truncates its raw JSONL, stdout, and stderr artifacts with mode
`0600`; this also tightens the mode of existing files.  `NV_CAPTURE_ROOT`
lets one invocation use a private artifact root.  The preload library is
always compiled into a unique mode-`0700` run directory under this checkout's
trusted `captures/.build` tree and removed after the capture; it is never built
under the operator-selected artifact root.  Consequently an artifact root may
contain whitespace, colons, or dollar signs.  The checkout's own build path
must still contain none of those because `LD_PRELOAD` splits on whitespace and
colons and expands loader tokens such as `$ORIGIN`, `$LIB`, and `$PLATFORM`.
`replay_live.sh` uses the artifact-root control for its run-specific candidate
captures.

For a two-capture `NV_CAPTURE_OUT` workflow, create the private directory and
set `umask 077` **before** either workload starts, then direct both
recordings into that directory.  The shim creates or appends to the output
file under the active umask, so the raw payload is protected from creation
onward.

Run this preparation block before any driver swap, whichever capture workflow
you choose.  It validates the private directory, compiles the shim, validates
the bounded timeout and optional elevation command, and pre-creates both
output files as invoking-user-owned mode-`0600` files.  A preparation failure
therefore cannot leave the stock driver loaded:

```sh
umask 077
raw_dir=$(mktemp -d) || exit 1
if [ -z "$raw_dir" ] || [ ! -d "$raw_dir" ]; then
  echo "could not create a private raw-capture directory" >&2
  exit 1
fi
chmod 700 "$raw_dir" || exit 1
printf 'private raw-capture directory: %s\n' "$raw_dir"
gcc -shared -fPIC -O1 -pthread \
  -o "$raw_dir/nv_ioctl_capture.so" \
  tools/ioctl_capture/nv_ioctl_capture.c -ldl || exit 1

capture_timeout_s=${CAPTURE_TIMEOUT:-120}
case "$capture_timeout_s" in
  ""|*[!0-9]*)
    echo "invalid CAPTURE_TIMEOUT=$capture_timeout_s (expected positive integer seconds)" >&2
    exit 2
    ;;
esac
if printf '%s\n' "$capture_timeout_s" | grep -Eq '^0+$'; then
  echo "invalid CAPTURE_TIMEOUT=$capture_timeout_s (expected positive integer seconds)" >&2
  exit 2
fi
check_driver() { # expected-module unexpected-module
  if ! grep -q "^$1 " /proc/modules; then
    echo "expected driver module '$1' is not active" >&2
    return 1
  fi
  if grep -q "^$2 " /proc/modules; then
    echo "both '$1' and '$2' are active; refusing the capture" >&2
    return 1
  fi
  return 0
}
if [ -n "${CAPTURE_SUDO:-}" ]; then
  ${CAPTURE_SUDO} true || {
    echo "CAPTURE_SUDO (${CAPTURE_SUDO}) failed; refusing the capture" >&2
    exit 1
  }
fi
: > "$raw_dir/cuda-basic.jsonl" || exit 1
: > "$raw_dir/ours.jsonl" || exit 1
: > "$raw_dir/stock.stdout" || exit 1
: > "$raw_dir/stock.stderr" || exit 1
: > "$raw_dir/candidate.stdout" || exit 1
: > "$raw_dir/candidate.stderr" || exit 1
chmod 600 "$raw_dir"/* || exit 1
```

The direct workflow requires the user's explicit approval and the approved
driver swap/restore procedure described under **Re-recording** below.  After
preparation, export the approved `NV_RS_CAPTURE_BDF` and use
`capture_stock.sh swap` to put the stock driver in place.  Keep that exported
variable set through the restore step.  Then run this capture block.  It
verifies the
active driver before each capture, restores `nvidia_rs` between them, bounds
both workloads, checks their exit statuses, and retains the private
recordings on failure.  `CAPTURE_SUDO` is applied to both runs so development
mode's root-only nodes remain accessible; because the output files already
exist and are owned by the invoking user, an elevated capture does not make
them root-owned.  If `NV_CAPTURE_LIBRARY_PATH` is set, it must name a trusted
directory; the capture function applies it inside the elevated workload just
as `capture_stock.sh` does.

Both runs set `NV_CAPTURE_PCI_BUS_ID=$NV_RS_CAPTURE_BDF`.  In that mode
`cuda_basic.py` selects the device with `cuDeviceGetByPCIBusId`, verifies the
selected PCI bus ID, and writes `selected_pci_bus_id=...` to its private stdout
log.  The direct workflow verifies that line before accepting either capture.
This pinned mode changes the CUDA API call sequence relative to the committed
golden's historical `cuDeviceGet(0)` path, so compare the two direct captures
with each other (or regenerate the golden from this stock capture), not with
the committed golden.

If `capture_stock.sh swap` fails, distinguish a preflight refusal from a
partial or timed-out swap.  Invalid-BDF, missing-stock-module, and
`dev_health pre` refusals occur before the driver state changes; do **not**
run `restore` after those.  A failure or timeout after persistenced is
stopped, a device is unbound, or modules are unloaded/reloaded can leave a
partial state.  Stop before any capture in that case.  The bounded helper can
leave a timed-out command running and reports that command's PID.  First check
that reported PID (and any other swap process) has exited; do not run
`restore` concurrently with it.  Then recover the clean-room driver with the
exported `NV_RS_CAPTURE_BDF` still set:

```sh
sh tools/ioctl_capture/capture_stock.sh restore
```

Do not resume the capture until restore has completed and the active driver
has been verified.  The private recordings remain in `$raw_dir` for
diagnosis.

```sh
run_cuda_capture() { # output stdout stderr workload...
  output=$1
  stdout=$2
  stderr=$3
  shift 3
  if [ -n "${NV_CAPTURE_LIBRARY_PATH:-}" ]; then
    # Apply the trusted library path inside the elevated workload, as
    # capture_stock.sh does.
    set -- bash -p -c \
      'export LD_LIBRARY_PATH="$1"; shift; exec -- "$@"' \
      _ "$NV_CAPTURE_LIBRARY_PATH" "$@"
  fi
  ${CAPTURE_SUDO:-} env \
    NV_CAPTURE_OUT="$output" \
    NV_CAPTURE_PCI_BUS_ID="$NV_RS_CAPTURE_BDF" \
    LD_PRELOAD="$raw_dir/nv_ioctl_capture.so" \
    timeout -k 5 -- "$capture_timeout_s" \
    "$@" > "$stdout" 2> "$stderr"
}

# The approved swap must already have put the stock driver in place.
stock_driver_status=0
check_driver nvidia nvidia_rs || stock_driver_status=$?
if [ "$stock_driver_status" -ne 0 ]; then
  restore_status=0
  sh tools/ioctl_capture/capture_stock.sh restore || restore_status=$?
  echo "stock driver verification failed (restore_status=$restore_status); raw captures retained in $raw_dir" >&2
  exit 1
fi
stock_status=0
run_cuda_capture \
  "$raw_dir/cuda-basic.jsonl" "$raw_dir/stock.stdout" "$raw_dir/stock.stderr" \
  python3 tools/ioctl_capture/cuda_basic.py || stock_status=$?
stock_mode_status=0
chmod 600 "$raw_dir/cuda-basic.jsonl" || stock_mode_status=$?
stock_bdf_status=0
grep -Fqx "selected_pci_bus_id=$NV_RS_CAPTURE_BDF" \
  "$raw_dir/stock.stdout" || stock_bdf_status=$?

# Always attempt the restore, including after a workload timeout.
restore_status=0
sh tools/ioctl_capture/capture_stock.sh restore || restore_status=$?
if [ "$stock_status" -ne 0 ] || [ "$stock_mode_status" -ne 0 ] || \
   [ "$stock_bdf_status" -ne 0 ] || [ "$restore_status" -ne 0 ]; then
  echo "stock capture or restore failed; retaining $raw_dir" >&2
  exit 1
fi

candidate_driver_status=0
check_driver nvidia_rs nvidia || candidate_driver_status=$?
if [ "$candidate_driver_status" -ne 0 ]; then
  echo "candidate driver verification failed; raw captures retained in $raw_dir" >&2
  exit 1
fi
candidate_status=0
run_cuda_capture \
  "$raw_dir/ours.jsonl" "$raw_dir/candidate.stdout" "$raw_dir/candidate.stderr" \
  python3 tools/ioctl_capture/cuda_basic.py || candidate_status=$?
candidate_mode_status=0
chmod 600 "$raw_dir/ours.jsonl" || candidate_mode_status=$?
candidate_bdf_status=0
grep -Fqx "selected_pci_bus_id=$NV_RS_CAPTURE_BDF" \
  "$raw_dir/candidate.stdout" || candidate_bdf_status=$?
if [ "$candidate_status" -ne 0 ] || [ "$candidate_mode_status" -ne 0 ] || \
   [ "$candidate_bdf_status" -ne 0 ]; then
  echo "candidate capture failed; retaining $raw_dir" >&2
  exit 1
fi
```

For helper-created pinned captures, do not stage shared `captures/stock` and
`captures/ours` files after the fact: moving the transcript and its
diagnostics separately can combine artifacts from different runs.  Instead,
give the helper the private directory directly and use distinct names for the
stock and candidate invocations.  Both helper commands pass the validated
`capture_timeout_s` explicitly.

Run the stock capture first.  An unexpected driver state is a refusal, not a
reason to capture blindly: check whether the approved swap changed state and
whether any swap process is still running, then follow the swap recovery
procedure above before retrying.  The stock status is saved so an ordinary
nonzero workload failure is reported only after restoration.

```sh
export NV_CAPTURE_PCI_BUS_ID="$NV_RS_CAPTURE_BDF"

# check_driver is defined in the earlier block and must remain in this shell.
# The approved swap must already have put the stock driver in place.
if ! check_driver nvidia nvidia_rs; then
  echo "stock driver verification failed; do not capture. Check whether the swap changed state and whether a swap process is still running, then follow the swap recovery procedure above." >&2
  exit 1
fi
stock_status=0
CAPTURE_SUDO="${CAPTURE_SUDO:-}" \
CAPTURE_TIMEOUT="$capture_timeout_s" \
NV_CAPTURE_LIBRARY_PATH="${NV_CAPTURE_LIBRARY_PATH:-}" \
NV_CAPTURE_ROOT="$raw_dir" \
  sh tools/ioctl_capture/capture_stock.sh run cuda-basic -- \
  python3 tools/ioctl_capture/cuda_basic.py || stock_status=$?
if [ "$stock_status" -eq 124 ] || [ "$stock_status" -ge 128 ]; then
  echo "stock capture ended by timeout or signal; do not restore yet. Confirm that no workload process survived, then run the restore block below." >&2
fi
```

After the stock capture returns without a timeout or signal termination, run
the restore and candidate block immediately.  After status 124 or any
signal-derived status (including 137), first confirm that the workload
exited; only then run that block.  It restores and verifies
`nvidia_rs` before the candidate capture and retains the private artifacts on
failure:

```sh
restore_status=0
sh tools/ioctl_capture/capture_stock.sh restore || restore_status=$?
if [ "$stock_status" -ne 0 ] || [ "$restore_status" -ne 0 ]; then
  echo "stock capture or restore failed; retaining $raw_dir" >&2
  exit 1
fi
check_driver nvidia_rs nvidia || exit 1
candidate_status=0
CAPTURE_SUDO="${CAPTURE_SUDO:-}" \
CAPTURE_TIMEOUT="$capture_timeout_s" \
NV_CAPTURE_LIBRARY_PATH="${NV_CAPTURE_LIBRARY_PATH:-}" \
NV_CAPTURE_ROOT="$raw_dir" \
  sh tools/ioctl_capture/capture_stock.sh run ours -- \
  python3 tools/ioctl_capture/cuda_basic.py || candidate_status=$?
if [ "$candidate_status" -ne 0 ]; then
  echo "candidate capture failed; retaining $raw_dir" >&2
  exit 1
fi

grep -q '^exit=0 ' "$raw_dir/cuda-basic.verdict" || exit 1
grep -q '^exit=0 ' "$raw_dir/ours.verdict" || exit 1
grep -Fqx "selected_pci_bus_id=$NV_RS_CAPTURE_BDF" \
  "$raw_dir/cuda-basic.stdout" || exit 1
grep -Fqx "selected_pci_bus_id=$NV_RS_CAPTURE_BDF" \
  "$raw_dir/ours.stdout" || exit 1
```

The helper preserves `NV_CAPTURE_PCI_BUS_ID` through `CAPTURE_SUDO` and keeps
its raw artifacts and verdict in the private root.  Because pinned mode
changes the API call sequence, compare the pinned stock and candidate files
with each other (or regenerate a pinned golden from the stock file), not with
the committed device-zero golden or its ordinary baseline.

Run the coverage check and diff commands below in the same shell so they use
these private paths.  Neither the raw inputs nor a generated payload-bearing
golden is deleted automatically.  Keep them private until the operator has
verified payload coverage and explicitly approved disposal; a private
generated golden does not protect raw inputs that remain elsewhere.

The committed `captures/golden/stock-620.73.04.json` contains **no `pout`
payload fields**.  Consequently, `--diff-payload` against that file compares
zero payload bytes; it does not add a byte-level check to the committed
sequence/status comparison.  To exercise payload comparison, use the
uncommitted raw stock capture directly.  Both payload-diff forms below can
complete without comparing any payload bytes when a successful step does not
have nonempty `pout` fields in both recordings.  After each run, verify that
the status line contains a `payload N/M (P% bytes)` summary with a numeric
`P`.  If the summary is absent, or its percentage is `None`, investigate the
missing payload fields before treating the result as a payload comparison.

A numeric percentage is the match rate over the payload bytes actually
compared; it does **not** measure coverage of all successful stock steps.
The comparator skips a successful stock step whose `pout` field is empty or
missing, and it compares only the shorter of the two retained payloads.  The
capture shim caps each nested parameter buffer at 64 KiB (`1 << 16` bytes),
and `safe_read` can stop at a failed page read and retain a shorter nonempty
prefix.  If both recordings retain the same prefix, the comparator can report
`payload 1/1 (100% bytes)` while leaving the remaining bytes unchecked.

Treat every payload result as **partial** until the expected captured length
has been verified independently for every successful RM control or allocation
step on both sides.  Allocation payloads need the class parameter size from
the same stock release's NVOC definitions: the client-declared `paramsSize` may
be smaller than the class size that the backend copies.  Save the
release-specific JSON object mapping allocation class IDs to integer class
parameter sizes in `$raw_dir/alloc-class-sizes.json` with mode `0600`, then set
the environment variable to that **file path**:

```sh
export NV_CAPTURE_ALLOC_CLASS_SIZES="$raw_dir/alloc-class-sizes.json"
```

Do not infer class sizes from `paramsSize` or from a captured prefix.  For a
non-null allocation parameter pointer, a missing class entry or a `paramsSize`
different from the class size fails the check.  A null pointer is accepted only
when the candidate's repository-owned resource policy marks the class optional
and the request declares `paramsSize=0`; a required class with a null pointer
is rejected.

The default candidate policy is the generated R580 table in
`src/nvidia/src/resources.rs`; run the check below from the repository root so
this relative path resolves.  For a GMCAPI-generation candidate, set
`NV_CAPTURE_ALLOC_CLASS_POLICY` to that profile's
`src/nvidia/src/profile/<release>/tables.rs` file instead.  This policy source
is deliberately separate from the release-specific stock class sizes: it
records whether the candidate permits a null optional parameter pointer rather
than inferring that policy from a capture.

The following check mirrors the capture shim's control/allocation decoding and
`replay_diff.py`'s RM-status decoding.  It filters for RM (`type == 'F'`)
requests on control/GPU nodes before decoding the RM offsets, rejects an empty
or truncated payload, applies `CMD_BUILD_VERSION`'s 40-byte effective size,
distinguishes optional null allocation parameters from required ones, reports a
non-null zero-`paramsSize` parameter buffer as unverified, and reports an
expected length above the shim's 64 KiB limit:

```sh
if [ -z "${NV_CAPTURE_ALLOC_CLASS_SIZES:-}" ] || \
   [ ! -r "$NV_CAPTURE_ALLOC_CLASS_SIZES" ]; then
  echo "NV_CAPTURE_ALLOC_CLASS_SIZES must name a readable JSON file" >&2
  exit 1
fi
alloc_class_policy=${NV_CAPTURE_ALLOC_CLASS_POLICY:-src/nvidia/src/resources.rs}
if [ ! -r "$alloc_class_policy" ]; then
  echo "NV_CAPTURE_ALLOC_CLASS_POLICY must name a readable resource table" >&2
  exit 1
fi
coverage_status=0
for capture in "$raw_dir/cuda-basic.jsonl" "$raw_dir/ours.jsonl"; do
  python3 - "$capture" "$alloc_class_policy" <<'PY' || coverage_status=$?
import json
import os
import re
import sys
from pathlib import Path

capture_limit = 1 << 16
path = sys.argv[1]
policy_path = Path(sys.argv[2])
issues = 0
checked = 0
class_sizes = {}
class_size_path = os.environ.get("NV_CAPTURE_ALLOC_CLASS_SIZES", "")
if class_size_path:
    with open(class_size_path) as fh:
        class_sizes = {
            int(class_id, 0): int(class_size)
            for class_id, class_size in json.load(fh).items()
        }

policy_source = policy_path.read_text()
policy_records = re.findall(
    r"ResourceDescriptor\s*\{\s*class:\s*0x([0-9a-fA-F]+),"
    r"\s*internal_class:\s*0x[0-9a-fA-F]+,"
    r"\s*parameter_size:\s*\d+,"
    r"\s*required:\s*(true|false),",
    policy_source,
)
if not policy_records:
    print(f"{policy_path}: no resource descriptors found", file=sys.stderr)
    sys.exit(1)
required_classes = {
    int(class_id, 16): required == "true"
    for class_id, required in policy_records
}

for line_no, line in enumerate(open(path), 1):
    rec = json.loads(line)
    if rec["rc"] != 0:
        continue
    request = int(rec["request"], 16)
    if ((request >> 8) & 0xFF) != 0x46:  # RM request type 'F'
        continue
    base = rec.get("dev", "").rsplit("/", 1)[-1]
    if not (base in ("nvidiactl", "nvidia-rs-rmapi-ctl") or
            re.fullmatch(r"nvidia\d+", base) or
            re.fullmatch(r"nvidia-rs-rmapi-gpu\d+", base)):
        continue

    nr = int(rec["nr"], 16)
    if nr not in (0x2A, 0x2B):
        continue

    ioctl_size = (request >> 16) & 0x3FFF
    param_offset = 24 if nr == 0x2A or ioctl_size < 48 else 32
    status_offset = 28 if nr == 0x2A or ioctl_size < 48 else 40
    top_in = bytes.fromhex(rec.get("in", ""))
    top_out = bytes.fromhex(rec.get("out", ""))
    required_top = min(ioctl_size, 1024)  # the shim's top-level capture cap
    if len(top_in) < required_top or len(top_out) < required_top:
        print(f"{path}:{line_no}: incomplete top-level capture "
              f"(need {required_top} bytes, got in={len(top_in)} out={len(top_out)})",
              file=sys.stderr)
        issues += 1
        continue

    expected = int.from_bytes(top_in[param_offset:param_offset + 4], "little")
    rm_status = int.from_bytes(top_out[status_offset:status_offset + 4], "little")
    if rm_status != 0:
        continue
    captured = len(bytes.fromhex(rec.get("pout", "")))
    parameter_pointer = int.from_bytes(top_in[16:24], "little")

    if nr == 0x2A:
        command = int.from_bytes(top_in[8:12], "little")
        if command == 0x101:  # CMD_BUILD_VERSION has a fixed 40-byte structure.
            if expected != 40 or captured != 40:
                print(f"{path}:{line_no}: CMD_BUILD_VERSION declares "
                      f"paramsSize={expected} and retained {captured} payload "
                      "bytes; the effective size is 40, so payload coverage is "
                      "unverified", file=sys.stderr)
                issues += 1
                continue
            expected = 40

    if nr == 0x2B:
        class_id = int.from_bytes(top_in[12:16], "little")
        class_size = class_sizes.get(class_id)
        class_required = required_classes.get(class_id)
        if class_size is None:
            print(f"{path}:{line_no}: no class parameter size for allocation "
                  f"class 0x{class_id:x}; payload coverage is unverified",
                  file=sys.stderr)
            issues += 1
            continue
        if class_required is None:
            print(f"{path}:{line_no}: no required/optional policy for allocation "
                  f"class 0x{class_id:x}; payload coverage is unverified",
                  file=sys.stderr)
            issues += 1
            continue
        if parameter_pointer == 0:
            if class_required:
                print(f"{path}:{line_no}: required allocation class "
                      f"0x{class_id:x} has a null parameter pointer",
                      file=sys.stderr)
                issues += 1
                continue
            if expected != 0:
                print(f"{path}:{line_no}: optional allocation class "
                      f"0x{class_id:x} has a null parameter pointer but declares "
                      f"paramsSize={expected}; the effective size is 0",
                      file=sys.stderr)
                issues += 1
                continue
            expected = 0
        else:
            if expected != class_size:
                print(f"{path}:{line_no}: allocation class 0x{class_id:x} declares "
                      f"paramsSize={expected}, expected class size={class_size}; "
                      "payload coverage is unverified", file=sys.stderr)
                issues += 1
                continue
            expected = class_size

    if expected == 0:
        if parameter_pointer != 0:
            print(f"{path}:{line_no}: non-null RM parameter pointer with zero "
                  "paramsSize; no pout was captured, so this step is unverified",
                  file=sys.stderr)
            issues += 1
        continue
    checked += 1
    if expected > capture_limit:
        print(f"{path}:{line_no}: expected {expected} payload bytes exceeds "
              f"the {capture_limit}-byte capture limit", file=sys.stderr)
        issues += 1
    elif captured != expected:
        print(f"{path}:{line_no}: captured {captured} payload bytes, "
              f"expected {expected}", file=sys.stderr)
        issues += 1

if checked == 0:
    print(f"{path}: no successful RM payload steps found", file=sys.stderr)
    issues += 1
sys.exit(1 if issues else 0)
PY
done
test "$coverage_status" -eq 0
```

Run the check for every raw recording used by the diff.  A failure from either
side remains the loop's overall failure; a passing candidate check cannot hide
a failed stock check.  The zero exit establishes **capture completeness only**.
Before treating the numeric payload summary as complete, resolve every
unmatched step and status divergence reported by `replay_diff.py`: unmatched
steps are excluded from its payload percentage.  The percentage also covers
only the payload bytes that remain after the ignore and volatile ranges in
`tools/ioctl_capture/field_masks.json` are applied.  The resulting claim is
complete coverage of the retained, **unmasked** bytes for aligned successful
RM control payloads whose command-specific effective size matched and
allocation payloads whose release-specific class size and null-pointer policy
matched the supplied metadata—not full payload parity.  The shim also records
nested
NVKMS and DRM data, but `replay_diff.py` does not normalize or compare those
payloads, so this coverage check makes no claim about them.

```sh
python3 tools/ioctl_capture/replay_diff.py diff \
  "$raw_dir/cuda-basic.jsonl" cuda-basic \
  "$raw_dir/ours.jsonl" --gold-raw --diff-payload
```

Alternatively, create a local payload-bearing golden from the raw capture.
Run this block in the same shell as the `$raw_dir` setup above.  Keep the
golden in a uniquely created private directory: the exporter writes the
unmasked payload with ordinary file creation, so a fixed path in shared `/tmp`
is not private enough.

```sh
umask 077
payload_dir=$(mktemp -d) || exit 1
if [ -z "$payload_dir" ] || [ ! -d "$payload_dir" ]; then
  echo "could not create a private payload-golden directory" >&2
  exit 1
fi
chmod 700 "$payload_dir" || exit 1
printf 'private payload-golden directory: %s\n' "$payload_dir"

overall_status=${coverage_status:-1}
(
  export_status=0
  python3 tools/ioctl_capture/replay_diff.py golden \
    "$raw_dir/cuda-basic.jsonl" -o "$payload_dir/stock-620-with-payload.json" \
    --keep-payload || export_status=$?
  if [ "$export_status" -ne 0 ]; then
    exit "$export_status"
  fi

  comparison_status=0
  python3 tools/ioctl_capture/replay_diff.py diff \
    "$payload_dir/stock-620-with-payload.json" cuda-basic \
    "$raw_dir/ours.jsonl" --diff-payload || comparison_status=$?

  exit "$comparison_status"
) || overall_status=$?
if [ "$overall_status" -ne 0 ]; then
  echo "replay failed; raw captures retained in $raw_dir and payload golden retained in $payload_dir" >&2
else
  echo "replay finished; verify payload coverage before disposing of $raw_dir and $payload_dir" >&2
fi
test "$overall_status" -eq 0
```

Before disposing of either private directory, verify that both coverage checks
passed, the diff status line contains the required numeric payload summary,
and no unmatched-step or status divergence remains unresolved.  Preserve any
evidence needed for investigation.  Only after that verification and explicit
approval should the operator remove the private directories (omit
`$payload_dir` when the direct raw-stock workflow was used):

```sh
[ -n "${raw_dir:-}" ] && [ -d "$raw_dir" ] || exit 1
rm -rf -- "$raw_dir" || exit 1
if [ -n "${payload_dir:-}" ]; then
  [ -d "$payload_dir" ] || exit 1
  rm -rf -- "$payload_dir" || exit 1
fi
```

Raw captures embed machine-specific identifiers and are intentionally not
committed.  Do not replace the shared golden with a payload-bearing copy
without the same privacy and review treatment used for the original capture.

Generic ioctl steps compare their normalized node kind, request number, and status.
For aligned UVM calls that succeeded, the comparator also checks the embedded
RM status when the stock trace recorded it.
An `RM_CONTROL` or `RM_ALLOC` call with a negative `rc` becomes a generic
ioctl step: its command or class and parameter size are omitted. Such calls
can compare equal when their node kind, request number, and errno match,
even if their commands, classes, or parameter sizes differ.
The comparison does not validate GPU execution or memory contents.

## Files

- `tools/ioctl_capture/nv_ioctl_capture.c`: `LD_PRELOAD` shim; records each `/dev/nvidia*` ioctl
  (top struct before/after, and the RM_CONTROL/RM_ALLOC parameter buffer) as JSONL. It only reads
  memory. Nested pointers inside parameter buffers are not followed.
- `tools/ioctl_capture/capture_stock.sh`: `swap` (nvidia_rs → stock modules), `run NAME -- CMD`
  (record into `$NV_CAPTURE_ROOT/NAME.jsonl`, default root `captures/`), `restore` (stock → nvidia_rs through `dev_reload.sh`).
  The preload library is built under the checkout's trusted `captures/.build` tree, never under the selected artifact root.
  `CAPTURE_SUDO=sudo` is needed against nvidia_rs when dev mode makes the nodes root-only.
- `tools/ioctl_capture/replay_diff.py`: `golden` reduces raw captures to a handle-free transcript;
  `diff` aligns a candidate with it step by step and gates on a baseline.
- `captures/stock/*.jsonl`: raw stock recordings (evidence, category `[O]`). Not committed: they embed the GPU UUID. Re-record locally with `capture_stock.sh`.
- `captures/golden/stock-620.73.04.json`, `controls.tsv`: normalised transcript and the control set.
- `captures/golden/known-gaps.tsv`: controls the stock driver served that our 580-derived table does
  not match. The offline test fails on a new entry and on a stale one.
- `captures/baseline/*.json`: divergences of the candidate driver you accept, written locally by
  `replay_live.sh --update` or `replay_diff.py diff --update-baseline` (not committed).
  Ordinary comparisons report new and resolved divergences without rewriting the baseline;
  an explicit update can add or remove accepted divergences.
- Workloads: `nvidia-smi -L`, `nvidia-smi`, `tools/ioctl_capture/cuda_basic.py` (cuInit, context,
  alloc, H2D, D2H, free, destroy). Add a workload by recording it with `run` and listing it in
  `replay_live.sh` and `replay_diff.py golden`.

## Re-recording (needs the user's explicit yes)

The swap unloads `nvidia_rs` and loads the stock modules built for the running kernel
(`STOCK_SRC`, default `../nvidia-open-620.73.04/kernel-open`, from the NVIDIA tag
`620.73.04`, `make modules SYSSRC=/usr/lib/modules/$(uname -r)/build`). It is opt-in: export
`NV_RS_CAPTURE_BDF=<bdf>` for the one GPU it may unbind and keep it exported through `restore`.  The
guard checks only devices currently bound to `nvidia_rs`; an additional unbound GPU does not trigger
refusal.  The swap stops `nvidia-persistenced` and unloads or reloads modules host-wide, so it is not
safe to run on an ordinary multi-GPU production host.  Use it only on a dedicated, disposable host
with the user's explicit approval.  Never reset the GPU or reboot from the script. After `swap`, run
`sudo nvidia-modprobe -c0 -u -m` if
the nodes are missing. `restore` drops caches and compacts memory first: after the stock driver ran,
DMA32 order-7 allocations fail with `runtime initialization failed: -12` otherwise.

If `swap` fails, distinguish a preflight refusal from a partial or
timed-out swap.  Invalid-BDF, missing-stock-module, and `dev_health pre`
refusals occur before the driver state changes; do **not** run `restore` after
those.  After persistenced is stopped, a device is unbound, or modules are
unloaded/reloaded, a failure can leave a partial state.  Its bounded helper may
leave the timed-out command running and reports that command's PID.  Check
that PID (and any other swap process) has exited before running `restore`
concurrently with it.  Then recover the clean-room driver with the exported
BDF still set:

```sh
sh tools/ioctl_capture/capture_stock.sh restore
```

Do not resume capture work until restore has completed and the active driver
has been verified.

## What the golden transcript shows (stock 620.73.04)

- `nvidia-smi` and a CUDA round trip (`cuInit` … `cuCtxDestroy`) succeed; the CUDA workload
  is 551 ioctls over 65 distinct controls and 18 allocation classes.
- Not covered: nested pointers inside parameter buffers, mmap contents, GPU-side effects.

## Offline pointer-control check (620 and 580 trees)

`gsp_bringup::forward_escape` does not forward a control to GSP-RM as a flat block when its
parameter struct holds an `NvP64`, or when stock FINN-serializes it or converts it from a
deprecated v1 control (`nv_rs_core::gpu::gsp_pointer_controls`); nvdriver's own server answers
it. The exceptions mirror stock: an exported control flagged `RMCTRL_FLAGS_ROUTE_TO_PHYSICAL`
that FINN does not serialize goes to GSP-RM flat in stock (`serverSerializeCtrlDown` leaves the
block unchanged, `rmresControl_Prologue_IMPL` sends `NV_RM_RPC_CONTROL`), so it goes flat here
too. Those are DEFERRED_API, DEFERRED_API_INTERNAL and MIGRATE_ENGINE_CTX_DATA in both releases.
Each GSP-RM ABI has its own `NvP64` list: `NVP64_CONTROLS_620` for `gsp_abi=620` and
`NVP64_CONTROLS_580` for `gsp_abi=580`. Two checks keep the lists right, neither needs hardware:

```sh
cargo test -p nv-rs-core --lib gsp_pointer_controls
python3 tools/check_pointer_controls.py <open-gpu-kernel-modules 620 tree> <580 tree>
```

The script reads the release from each tree's `version.mk` and checks the matching list. Without
an argument it checks only a 620 tree, found through `NV_RS_OGKM_620`, `OPEN_GPU_ROOT` or
`target/ref/ogkm`.

- The unit tests check that the lists are sorted and disjoint, that the 580 list is the 620 list
  without the three commands the trees differ in, that `forwards_flat` refuses every entry on
  its ABI, that the three ROUTE_TO_PHYSICAL controls stock forwards flat are on no list and go
  flat on both ABIs, that `escape_forwards_flat` (the check `forward_escape` makes) reads the
  command of an `NV_ESC_RM_CONTROL` block and leaves other escapes alone, and that every control
  `rmapi::node::Node::nested_plan` copies a nested buffer for is on the lists of both ABIs.
- The script recomputes, from the tree, every exported control whose parameter struct holds an
  `NvP64` (the NVOC method tables and the SDK headers), and which of them stock forwards flat:
  those whose every method entry is flagged `RMCTRL_FLAGS_ROUTE_TO_PHYSICAL` (its value read from
  the tree's control.h) and that FINN's serializer list leaves out. It fails unless the release's
  list holds exactly the others, and unless every FINN-serialized control and every command of
  the deprecated converter table is on that list or on `POINTER_CONTROLS`. As a cross-check it
  requires every command `embeddedParamCopyIn` copies a buffer in for to be on a list too, unless
  stock forwards it flat (MIGRATE_ENGINE_CTX_DATA) or the release does not export or define it.
  It passes on 620.73.04 and 620.70.06 (56 exported `NvP64` controls in each, 3 forwarded flat,
  53 listed) and on 580.178.04 (53, 3, 50).
- Not covered: plain `T *` members (only `NvP64` is looked at), allocation parameters, and
  `gsp_route` (the GA10x runtime), which has its own handling of controls with user pointers.
