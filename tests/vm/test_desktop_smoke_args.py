#!/usr/bin/env python3
"""Argument parsing of tools/desktop_drm_smoke.c. Built with -DSMOKE_PARSE_ONLY: it prints what it parsed and exits
before opening anything, so no case can reach a device node (every path below is nonexistent anyway)."""
import os
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NO = "/nonexistent"


def main():
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "smoke")
        subprocess.run(["gcc", "-O0", "-Wall", "-Wextra", "-Werror", "-DSMOKE_PARSE_ONLY", "-o", exe,
                        os.path.join(ROOT, "tools/desktop_drm_smoke.c")], check=True)

        def run(*args):
            return subprocess.run([exe, *args], capture_output=True, text=True, timeout=10)

        # a positional path before --card would be replaced by the card, or replace it: refused at parsing
        for args in ([f"{NO}/modeset", "--card", f"{NO}/card1"], [f"{NO}/modeset", f"--card={NO}/card1"],
                     [f"{NO}/card1", "--card", f"{NO}/card2"]):
            cp = run(*args)
            if not (cp.returncode == 2 and "--card must come before positional arguments" in cp.stderr):
                raise SystemExit((args, cp))
        for args in (["--card", f"{NO}/a", "--card", f"{NO}/b"], [f"--card={NO}/a", f"--card={NO}/b"],
                     ["--card", f"{NO}/a", f"--card={NO}/b"], ["--connector", "DP-1", "--connector", "DP-2"],
                     ["--connector=DP-1", "--connector", "DP-2"]):
            cp = run(*args)
            if not (cp.returncode == 2 and "given twice" in cp.stderr and cp.stdout == ""):
                raise SystemExit((args, cp))
        for args in (["--card"], ["--card="], ["--connector"], ["--bogus"], ["a", "b", "c"]):
            cp = run(*args)
            if not (cp.returncode == 2 and cp.stdout == ""):
                raise SystemExit((args, cp))
        # accepted forms parse to the node and connector that were named
        cp = run("--card", f"{NO}/card1", "--connector", "DP-2", f"{NO}/modeset")
        if not (cp.returncode == 0 and cp.stdout == f"card={NO}/card1 connector=DP-2 modeset={NO}/modeset\n"):
            raise SystemExit(cp)
        cp = run(f"--card={NO}/card1", "--connector=DP-2")
        if not (cp.returncode == 0 and cp.stdout == f"card={NO}/card1 connector=DP-2 modeset=\n"):
            raise SystemExit(cp)
        cp = run(f"{NO}/card1", f"{NO}/modeset")
        if not (cp.stdout == f"card={NO}/card1 connector= modeset={NO}/modeset\n"):
            raise SystemExit(cp)
    print("desktop smoke args: ok")


if __name__ == "__main__":
    main()
