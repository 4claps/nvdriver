#!/usr/bin/env python3
"""Compare two CSV files written by tools/cuda_stride_sweep.c, pair by pair.

    python3 tools/compare_stride_sweeps.py A.csv B.csv
    python3 tools/compare_stride_sweeps.py A.csv B.csv --csv pairs.csv --expect-min-ratio 0.9

Each pair's value is the median of its repetitions. The ratio is B / A. The report gives the
run identity of both files, how many pairs agree within each tolerance, the median and range
of the ratio, the largest differences, and the same ratio scaled by the measured SM clock.

Clock scaling is conditional. The tool reads the SM clock before and after a run. When the two
readings of a file agree, the ratio is scaled by their mean. When they differ, the clock at
the time of a pair is not known, and it need not lie between the readings; the scaled ratio is
then printed once for each reading and never as one number.

--csv never writes to a file that is also A or B, by name, symlink or hard link.

Exit status: 0 done, 1 an --expect check failed, 2 the files cannot be compared or --csv names an input.
"""
import argparse
import csv
import math
import os
import statistics
import sys
import tempfile

STEADY = 0.005   # readings within 0.5 % of each other count as one clock


def load(path):
    """(header, {(span, stride): median}, {(span, stride): spread}) for the sweep section."""
    header, samples = {}, {}
    with open(path, newline="") as stream:
        lines = stream.read().splitlines()
    for line in lines:
        if line.startswith("# gpu="):      # the GPU name has spaces
            header.setdefault("gpu", line[6:].split(" compute_capability=")[0])
        if line.startswith("# "):
            for item in line[2:].split():
                key, sep, value = item.partition("=")
                if sep:
                    header.setdefault(key, value)
    data = [line for line in lines if line and not line.startswith("#")]
    for row in csv.DictReader(data):
        if row.get("section") != "sweep":
            continue
        try:
            span = int(row.get("span_bytes") or "")
        except ValueError:
            # A log that also caught stderr can hold a summary line ("sweep, median Mreads/s
            # ..."); its second field is text. A signed number is a row and is checked below.
            continue
        key = (span, int(row["stride_bytes"]))
        rate = float(row["mreads_per_s"])
        # A zero stride or rate would divide by zero later; NaN would pass every --expect check.
        if key[0] <= 0 or key[1] <= 0 or not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"{path}: span {key[0]}, stride {key[1]}, rate {row['mreads_per_s']} is not a sweep row")
        samples.setdefault(key, []).append(rate)
    if not samples:
        raise ValueError(f"{path} has no sweep rows")
    medians = {key: statistics.median(values) for key, values in samples.items()}
    spreads = {key: (max(v) - min(v)) / medians[key] for key, v in samples.items()}
    return header, medians, spreads


def clocks(header):
    """(before, after) in MHz, or None when a reading is absent or is not a positive number."""
    try:
        pair = float(header["sm_mhz_before"]), float(header["sm_mhz_after"])
    except (KeyError, ValueError):
        return None
    return pair if all(math.isfinite(value) and value > 0 for value in pair) else None


def steady(pair):
    return pair is not None and abs(pair[1] - pair[0]) / pair[0] <= STEADY


def size(n):
    for unit, shift in (("GiB", 30), ("MiB", 20), ("KiB", 10)):
        if n >= 1 << shift and n % (1 << shift) == 0:
            return f"{n >> shift} {unit}"
    return f"{n} B"


def within(ratio, pct):
    """True when the ratio is inside 1 +/- pct percent, limits included.

    101 / 100 - 1 is 0.010000000000000009 in binary floating point, so a plain <= puts a
    ratio that is exactly on the limit outside it. The allowance is far below one part
    in the 4 or 5 decimal places the report and the CSV carry.
    """
    return abs(ratio - 1) <= pct / 100 + 1e-12


def summary(ratios, tolerances):
    values = sorted(ratios.values())
    lines = [f"pairs {len(values)}; B/A median {statistics.median(values):.4f}, "
             f"range {values[0]:.4f} to {values[-1]:.4f}"]
    for pct in tolerances:
        count = sum(within(v, pct) for v in values)
        lines.append(f"  within {pct:g} %: {count} of {len(values)}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--within", default="1,2,5,10", help="tolerances in percent (default 1,2,5,10)")
    parser.add_argument("--top", type=int, default=10, help="largest differences to list (default 10)")
    parser.add_argument("--csv", help="write one row per pair to this file")
    parser.add_argument("--expect-min-ratio", type=float, help="fail if any pair's B/A is below this")
    parser.add_argument("--expect-within", metavar="PCT:COUNT",
                        help="fail unless at least COUNT pairs are within PCT percent")
    args = parser.parse_args(argv)
    try:
        tolerances = [float(t) for t in args.within.split(",")]
        expect_within = None
        if args.expect_within:
            pct, count = args.expect_within.split(":")
            expect_within = (float(pct), int(count))
    except ValueError:
        parser.error("--within takes numbers; --expect-within takes PCT:COUNT")

    csv_path = os.path.realpath(args.csv) if args.csv else None
    for name in (args.a, args.b):
        # A missing input is reported by load() below, not here.
        if csv_path and os.path.exists(csv_path) and os.path.exists(name) and os.path.samefile(csv_path, name):
            print(f"error: --csv {args.csv} is the same file as input {name}; refusing to overwrite it",
                  file=sys.stderr)
            return 2
    try:
        (ha, ma, sa), (hb, mb, sb) = load(args.a), load(args.b)
    except (OSError, ValueError, KeyError, TypeError) as error:   # unreadable, or not a sweep CSV
        print(f"error: {error}", file=sys.stderr)
        return 2
    if set(ma) != set(mb):
        print(f"error: the files hold different pairs ({len(set(ma) - set(mb))} only in A, "
              f"{len(set(mb) - set(ma))} only in B)", file=sys.stderr)
        return 2
    keys = sorted(ma)
    ratios = {key: mb[key] / ma[key] for key in keys}

    for name, header, spreads in (("A", ha, sa), ("B", hb, sb)):
        clock = clocks(header)
        clock_text = "not recorded" if clock is None else f"{clock[0]:.1f} -> {clock[1]:.1f} MHz"
        print(f"{name}: label={header.get('label', '?')} gpu={header.get('gpu', '?')} "
              f"complete={header.get('complete', '?')} SM clock {clock_text}"
              f"{'' if clock is None or steady(clock) else ' (moved during the run)'}; "
              f"largest repetition spread {max(spreads.values()) * 100:.2f} %")
    for key in ("grid", "loads_per_launch_min", "reps", "min_slots"):
        if ha.get(key) != hb.get(key):
            print(f"note: {key} differs: A {ha.get(key)}, B {hb.get(key)}")
    if "0" in (ha.get("complete"), hb.get("complete")):
        print("note: at least one run did not complete")

    print("\nB / A, million reads/s, not scaled")
    print("\n".join(summary(ratios, tolerances)))
    print(f"largest differences (of {len(keys)}):")
    for key in sorted(keys, key=lambda k: -abs(ratios[k] - 1))[:args.top]:
        print(f"  span {size(key[0]):>8}  stride {size(key[1]):>8}  addresses {key[0] // key[1]:>8}  "
              f"A {ma[key]:10.2f}  B {mb[key]:10.2f}  B/A {ratios[key]:.4f}")

    ca, cb = clocks(ha), clocks(hb)
    print("\nB / A scaled by the measured SM clock (aggregate reads per SM-clock tick)")
    if ca is None or cb is None:
        print("  not available: a file has no SM clock readings")
    else:
        for label_a, fa in ([("mean", sum(ca) / 2)] if steady(ca) else [("before", ca[0]), ("after", ca[1])]):
            for label_b, fb in ([("mean", sum(cb) / 2)] if steady(cb) else [("before", cb[0]), ("after", cb[1])]):
                scaled = {key: value * fa / fb for key, value in ratios.items()}
                print(f"  if A ran at its {label_a} reading ({fa:.1f} MHz) and B at its {label_b} reading ({fb:.1f} MHz):")
                print("  " + "\n  ".join(summary(scaled, tolerances)))
        if not (steady(ca) and steady(cb)):
            print("  A clock that moved was read only before and after the run. These are conditional values,")
            print("  not bounds: the clock during a pair may have been outside the two readings.")

    if args.csv:
        # Write a new file next to the output and rename it over the output, so an input that the
        # output name came to point at while the files loaded is never opened for writing. The
        # output path was resolved before loading, so a symlink is updated in place of its target.
        directory = os.path.dirname(csv_path)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile("w", newline="", dir=directory, delete=False,
                                             prefix=".compare_stride_sweeps-", suffix=".tmp") as stream:
                tmp_path = stream.name
                out = csv.writer(stream)
                out.writerow(["span_bytes", "stride_bytes", "distinct_addresses", "a_mreads_per_s", "b_mreads_per_s",
                              "b_over_a", "a_spread", "b_spread"])
                for key in keys:
                    out.writerow([key[0], key[1], key[0] // key[1], f"{ma[key]:.4f}", f"{mb[key]:.4f}",
                                  f"{ratios[key]:.5f}", f"{sa[key]:.5f}", f"{sb[key]:.5f}"])
            os.replace(tmp_path, csv_path)
        except OSError as err:
            if tmp_path is not None and os.path.exists(tmp_path):
                os.unlink(tmp_path)
            print(f"error: cannot write --csv {args.csv}: {err}", file=sys.stderr)
            return 2

    failed = []
    if args.expect_min_ratio is not None and min(ratios.values()) < args.expect_min_ratio:
        worst = min(keys, key=lambda k: ratios[k])
        failed.append(f"B/A {ratios[worst]:.4f} at span {size(worst[0])}, stride {size(worst[1])} "
                      f"is below {args.expect_min_ratio}")
    if expect_within:
        count = sum(within(v, expect_within[0]) for v in ratios.values())
        if count < expect_within[1]:
            failed.append(f"{count} pairs within {expect_within[0]:g} %, expected at least {expect_within[1]}")
    for line in failed:
        print(f"EXPECTATION FAILED: {line}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
