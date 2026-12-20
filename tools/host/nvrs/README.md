# nvrs tools (GM107 / Tesla M10 under nvidia_rs)

- `nvrs_smi.py`: table (`-l SECONDS` to repeat), `--json`, or `--prom FILE` for the
  node_exporter textfile collector. Reads `gm107_temp`, `gm107_gpc_n`, `gm107_busy`.
- `nvrs_thermald.py`: clock governor. Raises each die one step per interval to `--target-n`
  (45) while at or below `--cool` (78 C), drops 1 step at `--hot` (85 C) then waits `--settle`
  (8 s) for the temperature to follow before the next step, goes to `--min-n`
  (30) at `--crit` (89 C) or after 3 bad temperature readings. Leaves dies that have not run a
  job yet (N below `--min-n`; boot clocks are N 19-21) alone. The driver has no power cap on GM107, so run this whenever clocks
  are raised.
- `tests.sh`: both tools against a fake sysfs tree. Stdlib Python only.
- Install: copy the .py files to /usr/local/sbin and the units to /etc/systemd/system.
