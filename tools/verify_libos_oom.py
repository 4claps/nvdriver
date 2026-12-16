#!/usr/bin/env python3
"""Run native LibOS construction against CPU backing, including every fallible boundary."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = root / 'src/nvidia/kernel/ga10x_gsp.rs'
    fixture = root / 'tests/file-cleanup/libos_oom_fixture.rs'
    text = source.read_text()
    method = re.search(r'^    fn libos_init\([^{}]*\{.*?^    \}', text, re.M | re.S)
    logs = re.search(r'^const LOGS_GMC:.*?^\];', text, re.M | re.S)
    if method is None or logs is None:
        raise RuntimeError('Actual native LibOS method/log table missing')
    extra = re.search(r'^    fn append_oom_report\([^{}]*\{.*?^    \}', text, re.M | re.S)
    # Absence is allowed only to execute the original missing-buffer regression.
    code = logs[0] + '\nimpl Ga10xGsp {\n' + method[0] + '\n' + (extra[0] if extra else '') + '\n}\n'
    build = subprocess.run(['cargo', 'build', '--offline', '-p', 'nv-rs-core', '--message-format=json'],
                           cwd=root, text=True, capture_output=True)
    print(build.stderr, end='')
    build.check_returncode()
    rows = [json.loads(line) for line in build.stdout.splitlines() if line.startswith('{')]
    rlibs = [Path(f) for row in rows if row.get('reason') == 'compiler-artifact'
             and row.get('target', {}).get('name') == 'nv_rs_core'
             for f in row.get('filenames', []) if f.endswith('.rlib')]
    if len(rlibs) != 1:
        raise RuntimeError(f'Expected one exact core artifact, got {rlibs}')
    rlib = rlibs[0].resolve(strict=True)
    dependencies = sorted(rlib.parent.rglob('*.rlib'))
    search = sorted({str(p.parent) for p in dependencies})
    with tempfile.TemporaryDirectory(prefix='libos-oom-') as tmp:
        tmp = Path(tmp)
        (tmp / 'libos_oom_production.inc').write_text(code)
        (tmp / fixture.name).write_bytes(fixture.read_bytes())
        subprocess.run([os.environ.get('RUSTC', 'rustc'), '--edition=2024', '-Dwarnings',
                        str(tmp / fixture.name), '--extern', 'nv_rs_core=' + str(rlib),
                        *[x for directory in search for x in ('-L', 'dependency=' + directory)],
                        '-o', str(tmp / 'fixture')], check=True)
        run = subprocess.run([str(tmp / 'fixture')], text=True, capture_output=True)
    inputs = [source, fixture, Path(__file__).resolve(), rlib]
    result = {'passed': run.returncode == 0, 'exit_code': run.returncode,
              'stdout': run.stdout, 'stderr': run.stderr,
              'inputs': [{'source_file': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                         for p in inputs],
              'scope': 'Actual native LibOS builder with CPU DMA boundary faults. No device or native retirement execution.'}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(run.stdout, end='')
    print(run.stderr, end='')
    return run.returncode


if __name__ == '__main__':
    raise SystemExit(main())
