#!/usr/bin/env python3
"""nvrs-smi: table / JSON / Prometheus textfile output for Tesla M10 dies
exposed by the nvidia_rs driver.

Dies are the PCI-address entries under <root>/sys/bus/pci/drivers/nvidia_rs/.
Standard library only. Never crashes on a read error.
"""

import argparse
import json
import os
import re
import sys
import time

DIE_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
ENGINES = ("gr", "gr_eng", "copy")

# metric -> (help text, type)
FAMILIES = {
    "nvrs_die_up": ("Die files readable (1) or not (0).", "gauge"),
    "nvrs_die_temp_celsius": ("Die temperature in degrees Celsius.", "gauge"),
    "nvrs_die_gpc_n": ("GPC clock step N.", "gauge"),
    "nvrs_die_clock_mhz": ("GPC clock in MHz (round(N*1032/37)).", "gauge"),
    "nvrs_die_busy_samples_total": ("Busy sampler cumulative samples.", "counter"),
    "nvrs_die_engine_busy_samples_total": (
        'Busy sampler cumulative engine samples {engine="gr"|"gr_eng"|"copy"}.',
        "counter",
    ),
}


def discover(root):
    """Sorted list of die PCI addresses under the nvidia_rs driver dir."""
    path = os.path.join(root, "sys", "bus", "pci", "drivers", "nvidia_rs")
    try:
        names = [n for n in os.listdir(path) if DIE_RE.match(n)]
    except OSError:
        return []
    return sorted(names)


def dev_dir(root, die):
    return os.path.join(root, "sys", "bus", "pci", "devices", die)


def short(die):
    """0000:03:00.0 -> 03"""
    return die.split(":")[1]


def read_first_int(path):
    with open(path) as f:
        tok = f.read().split()[0]
    return int(tok, 10)


def read_busy(path):
    """Parse key=value tokens of gm107_busy; None when samples is absent."""
    with open(path) as f:
        toks = f.read().split()
    vals = {}
    for t in toks:
        k, sep, v = t.partition("=")
        if not sep:
            continue
        try:
            vals[k] = int(v, 10)
        except ValueError:
            pass
    return vals if "samples" in vals else None


def read_die(root, die):
    """One snapshot (temp, N, busy). Never raises."""
    d = dev_dir(root, die)
    row = {"die_full": die, "die": short(die), "temp": None,
           "n": None, "mhz": None, "busy": None, "busy2": None}
    try:
        row["temp"] = read_first_int(os.path.join(d, "gm107_temp"))
    except (OSError, ValueError, IndexError):
        pass
    try:
        n = read_first_int(os.path.join(d, "gm107_gpc_n"))
        row["n"] = n
        row["mhz"] = int(round(n * 1032 / 37))
    except (OSError, ValueError, IndexError):
        pass
    try:
        row["busy"] = read_busy(os.path.join(d, "gm107_busy"))
    except (OSError, ValueError, IndexError):
        pass
    return row


def take(root, secs):
    """Read all dies, sleep secs, then a second busy snapshot per die."""
    rows = [read_die(root, die) for die in discover(root)]
    if secs > 0:
        time.sleep(secs)
    for r in rows:
        try:
            r["busy2"] = read_busy(
                os.path.join(dev_dir(root, r["die_full"]), "gm107_busy"))
        except (OSError, ValueError, IndexError):
            r["busy2"] = None
    return rows


def busy_pct(row, engine):
    b1, b2 = row.get("busy"), row.get("busy2")
    if not b1 or not b2:
        return None
    if engine not in b1 or engine not in b2:
        return None
    ds = b2["samples"] - b1["samples"]
    if ds <= 0:
        return None
    return 100.0 * (b2[engine] - b1[engine]) / ds


def print_table(rows):
    print("DIE  TEMP  N  MHZ  GR%  COPY%")
    for r in rows:
        gr = busy_pct(r, "gr")
        cp = busy_pct(r, "copy")
        print("  ".join([
            r["die"],
            "-" if r["temp"] is None else str(r["temp"]),
            "-" if r["n"] is None else str(r["n"]),
            "-" if r["mhz"] is None else str(r["mhz"]),
            "-" if gr is None else f"{gr:.1f}",
            "-" if cp is None else f"{cp:.1f}",
        ]))


def to_json(rows):
    out = []
    for r in rows:
        gr = busy_pct(r, "gr")
        cp = busy_pct(r, "copy")
        out.append({
            "die": r["die"],
            "temp": r["temp"],
            "n": r["n"],
            "mhz": r["mhz"],
            "gr_busy_pct": None if gr is None else round(gr, 1),
            "copy_busy_pct": None if cp is None else round(cp, 1),
        })
    return json.dumps(out, indent=2)


def prom_text(rows):
    fam = {name: [] for name in FAMILIES}
    for r in rows:
        die = r["die"]
        b = r.get("busy")
        up = r["temp"] is not None or r["n"] is not None or b is not None
        fam["nvrs_die_up"].append(f'nvrs_die_up{{die="{die}"}} {1 if up else 0}')
        if not up:
            continue
        if r["temp"] is not None:
            fam["nvrs_die_temp_celsius"].append(
                f'nvrs_die_temp_celsius{{die="{die}"}} {r["temp"]}')
        if r["n"] is not None:
            fam["nvrs_die_gpc_n"].append(f'nvrs_die_gpc_n{{die="{die}"}} {r["n"]}')
        if r["mhz"] is not None:
            fam["nvrs_die_clock_mhz"].append(
                f'nvrs_die_clock_mhz{{die="{die}"}} {r["mhz"]}')
        if b:
            fam["nvrs_die_busy_samples_total"].append(
                f'nvrs_die_busy_samples_total{{die="{die}"}} {b["samples"]}')
            for e in ENGINES:
                if e in b:
                    fam["nvrs_die_engine_busy_samples_total"].append(
                        f'nvrs_die_engine_busy_samples_total'
                        f'{{die="{die}",engine="{e}"}} {b[e]}')
    lines = []
    for name, (help_text, typ) in FAMILIES.items():
        if not fam[name]:
            continue
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {typ}")
        lines.extend(fam[name])
    return "\n".join(lines) + "\n"


def write_prom(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(prom_text(rows))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(prog="nvrs-smi")
    ap.add_argument("--sysfs-root", default="/", metavar="DIR",
                    help="prefix for the sysfs tree (default: real /sys)")
    ap.add_argument("-l", type=float, metavar="SECONDS", default=None,
                    help="repeat every SECONDS seconds")
    ap.add_argument("--json", action="store_true", help="JSON output")
    ap.add_argument("--prom", metavar="FILE", default=None,
                    help="write Prometheus textfile to FILE every interval")
    args = ap.parse_args()

    try:
        if args.prom:
            interval = args.l if args.l is not None else 5.0
            while True:
                try:
                    rows = [read_die(args.sysfs_root, die)
                            for die in discover(args.sysfs_root)]
                    write_prom(args.prom, rows)
                except OSError as e:
                    print(f"prom write failed: {e}", file=sys.stderr)
                time.sleep(interval)
        interval = args.l if args.l is not None else 1.0
        while True:
            rows = take(args.sysfs_root, interval)
            if args.json:
                print(to_json(rows), flush=True)
            else:
                print_table(rows)
                sys.stdout.flush()
            if args.l is None:
                break
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
