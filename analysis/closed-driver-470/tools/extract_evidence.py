#!/usr/bin/env python3
"""Extract Ghidra headless script output into committed evidence files.

`analyzeHeadless` writes the script's `println` output as INFO lines of the
form `INFO  <Script>.java> <payload>`.  The evidence files keep only the
payload, so a diff shows what the script actually reported rather than the
harness noise.

Usage:
    extract_evidence.py <raw-output> <script-name> <evidence-out>
"""

import re
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    raw_path, script, out_path = argv

    pattern = re.compile(r"^INFO\s+" + re.escape(script) + r"(?:\.java)?>\s?(.*)$")
    kept = []
    with open(raw_path, "r", errors="replace") as handle:
        for line in handle:
            line = line.rstrip("\n")
            match = pattern.match(line)
            if match:
                kept.append(match.group(1))

    with open(out_path, "w") as handle:
        for line in kept:
            handle.write(line + "\n")
    print(f"wrote {out_path}: {len(kept)} lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
