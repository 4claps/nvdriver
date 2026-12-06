#!/usr/bin/env python3
"""nvrs-thermald: GPC clock governor for Tesla M10 dies under nvidia_rs.

Loop every --interval seconds; per die, lower N when hot, raise it slowly
when cool, fail-safe to --min-n after 3 consecutive bad temp readings.
Standard library only.
"""

import argparse
import os
import re
import signal
import sys
import time

DIE_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")


def discover(root):
    path = os.path.join(root, "sys", "bus", "pci", "drivers", "nvidia_rs")
    try:
        names = [n for n in os.listdir(path) if DIE_RE.match(n)]
    except OSError:
        return []
    return sorted(names)


def dev_dir(root, die):
    return os.path.join(root, "sys", "bus", "pci", "devices", die)


def short(die):
    return die.split(":")[1]


def read_first_int(path):
    with open(path) as f:
        tok = f.read().split()[0]
    return int(tok, 10)


def set_n(args, die, d, old, new, reason, temp, st=None):
    """Write N (unless --dry-run) and log the change. OSError: log and go on
    (a failure repeated with the same value and errno is logged once)."""
    label = f"die {short(die)}"
    tpart = f"temp {temp}C " if temp is not None else ""
    if args.dry_run:
        print(f"{label} {tpart}N {old} -> {new} ({reason}) [dry-run]", flush=True)
        return
    try:
        with open(os.path.join(d, "gm107_gpc_n"), "w") as f:
            f.write(f"{new}\n")
    except OSError as e:
        key = (new, e.errno)
        if st is None or st.get("last_err") != key:
            print(f"{label} write {new} failed: {e}", flush=True)
        if st is not None:
            st["last_err"] = key
        return
    if st is not None:
        st["last_err"] = None
    print(f"{label} {tpart}N {old} -> {new} ({reason})", flush=True)


def pass_once(args, state):
    for die in discover(args.sysfs_root):
        d = dev_dir(args.sysfs_root, die)
        st = state.setdefault(die, {"strikes": 0, "waiting": False,
                                    "gone_logged": False, "changed": -1e9})
        try:
            n = read_first_int(os.path.join(d, "gm107_gpc_n"))
        except (OSError, ValueError, IndexError):
            if not st["gone_logged"]:
                print(f"die {short(die)} gpc_n unreadable, skipping", flush=True)
                st["gone_logged"] = True
            continue
        st["gone_logged"] = False
        if n < args.min_n:
            # Die not started yet: boot clocks are N 19-21 until its first job raises it
            # to N 37, and this governor never sets anything below min-n itself.
            if not st["waiting"]:
                print(f"die {short(die)} waiting for first job", flush=True)
                st["waiting"] = True
            continue
        st["waiting"] = False
        try:
            temp = read_first_int(os.path.join(d, "gm107_temp"))
            good = 0 < temp <= 125
        except (OSError, ValueError, IndexError):
            temp, good = None, False
        if not good:
            st["strikes"] += 1
            if st["strikes"] >= 3 and n != args.min_n:
                set_n(args, die, d, n, args.min_n, "fail-safe", None, st)
            continue
        st["strikes"] = 0
        if n > args.target_n and temp < args.hot:
            new, reason = args.target_n, "over target"
        elif temp >= args.crit:
            new, reason = args.min_n, "crit"
        elif time.monotonic() - st["changed"] < args.settle:
            continue  # the die's temperature lags a clock change: wait for it
        elif temp >= args.hot:
            new, reason = max(args.min_n, n - args.step), "hot"
        elif temp <= args.cool and n < args.target_n:
            new, reason = n + 1, "cool"
        else:
            continue  # hold
        new = max(args.min_n, min(args.target_n, new))
        if new == n:
            continue
        set_n(args, die, d, n, new, reason, temp, st)
        st["changed"] = time.monotonic()


def main():
    ap = argparse.ArgumentParser(prog="nvrs-thermald")
    ap.add_argument("--sysfs-root", default="/", metavar="DIR",
                    help="prefix for the sysfs tree (default: real /sys)")
    ap.add_argument("--interval", type=float, default=2.0, metavar="SECONDS")
    ap.add_argument("--crit", type=int, default=89)
    ap.add_argument("--hot", type=int, default=85)
    ap.add_argument("--cool", type=int, default=78)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--settle", type=float, default=8.0, metavar="SECONDS",
                    help="after a change, wait this long before the next hot/cool step "
                         "(crit acts at once)")
    ap.add_argument("--target-n", type=int, default=45)
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true",
                    help="log decisions, never write")
    ap.add_argument("--once", action="store_true", help="one pass then exit")
    args = ap.parse_args()

    if (args.min_n > args.target_n
            or not (args.cool < args.hot < args.crit)
            or args.min_n < 20
            or args.target_n > 47):
        print("invalid parameters: need min-n <= target-n, cool < hot < crit, "
              "20 <= min-n, target-n <= 47", file=sys.stderr)
        sys.exit(2)

    def _bye(signum, frame):
        sys.exit(0)

    signal.signal(signal.SIGTERM, _bye)
    signal.signal(signal.SIGINT, _bye)

    state = {}
    try:
        while True:
            pass_once(args, state)
            if args.once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
