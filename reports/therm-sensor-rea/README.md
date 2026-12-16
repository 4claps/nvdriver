# GPU die temperature sensor per chip: what 580.178.04 reads

Date: 2026-12-13. Evidence classes: `[D]` static REA of `nv-kernel.o_binary` 580.178.04 (SHA-256
`5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b`, Ghidra read-only), `[E]` the original
instructions under Unicorn, `[O]` archived captures. No hardware was used for this change.

## Call path `[D]`

- The temperature path calls `_nv059099rm(gpu, therm, 1, 0, out)` (`0x06bd1cc0`); it calls the thermal HAL
  slot `+0x1b0` with sensor index 0. Its callers (`_nv060923rm`, `_nv016672rm`, `_nv016221rm`,
  `_nv016222rm`) get its status; `_nv060923rm` returns it unchanged.
- Retry in `_nv059099rm`: before the first call it starts a timeout with `_nv059509rm(gpu+0x1e08, &t, 0, 0)`
  (0 = the GPU default timeout). While the slot returns `0x40` (`INVALID_STATE`) it calls `_nv049819rm`
  (an empty function, so no delay) and the timeout check `_nv059505rm(gpu+0x1e08, &t, 0xab)`
  (`0x06754960`), and calls the slot again. When the check returns `0x65` it logs and returns `0x65` (`TIMEOUT`). There is no
  count. The default timeout is 4 s, or 30 s with compute references (`gpu/timeout/config.rs`, from
  `_nv049687rm`). With GPU+0x90e or GPU+0x4de2 set (emulation/simulation) it returns 0 °C, status 0,
  without a read; on silicon these are clear.
- The thermal HAL constructor `_nv006048rm` (`0x06e14de0`) fills `+0x1b0` from the chip index, the u16 at
  `+0x10` of the chip descriptor (`index >> 5` group, `index & 0x1f` bit). It calls nothing.
- The functions it stores there:

| Function | Address | Register | Rule |
|---|---|---|---|
| `_nv059301rm` | `0x06bf8d60` | `0x200f8` (read first) | sensor != 0: `0x56`; `(raw >> 29) & 3 == 0`: `0x40`; else `out = ((int32)(raw << 15) >> 18) << 3` |
| `_nv059302rm` | `0x06bf96c0` | `0x20460 + 4 * sensor` | sensor >= count (slot `+0x260`): `0x1f`, no read; then as above |
| `_nv059303rm` | `0x06bfaf60` | `0x20460 + 4 * sensor` | as `_nv059302rm` (only the log condition differs) |
| `_nv059300rm` | | `0x20460 + 4 * sensor` | other validity rule; GSP-RM chips; not modelled |
| `_nv059299rm` | `0x06e14a50` | none | returns `0x56` |

The output is 1/256 °C (bits 16:3 of the word, signed, in 1/32 °C).

## Emulation `[E]`

`tools/generate_therm_sensor_oracle.py` (`--check` in `make check-maintainer`) runs `_nv006048rm` for
chip indices 0..=127 and the three readers for sensors 0 and 1 over 16 raw words. It writes
`src/nvidia/src/gpu/therm_sensor_vectors.rs`. Result, as masks per 32-index group:

| Function at `+0x1b0` | group 0 | group 1 | groups 2, 3 |
|---|---|---|---|
| `_nv059301rm` | `0x1f000000` (0x18..=0x1c: GM107, GM108, GM200, GM204, GM206) | 0 | 0 |
| `_nv059302rm` | `0xe0000000` (0x1d..=0x1f: GP100, GP102, GP104) | `0x7` (0x20..=0x22: GP106, GP107, GP108) | 0 |
| `_nv059303rm` | 0 | `0x7e8` (0x23 = GV100, ...) | 0 |
| `_nv059300rm` | 0 | `0x19f8f800` | 0 |
| `_nv059299rm` | everything else | | |

Chip indices are those of `legacy_hal_data.rs` (GM107 `0x18` .. GP108 `0x22`).

## Observation `[O]`

- GTX 750 Ti (GM107), `clock-re/stock-clock.HCQg1REx` (mmiotrace, stock 580.178.04): 155 reads of `0x200f8`
  (`R` records at `0xc20200f8` in `mmiotrace.txt`), none of `0x20400` or `0x20460`; words `0x20001bf0`
  (27.94 °C) to `0x20001f08` (31.03 °C), all with bits 30:29 = 1, so the retry above never ran.
- Same board, `clock-re/nvdriver-clock.fA1HrfDQ` and `.Kkrapyyc` (nvidia_rs): `0x20400` only, read as
  whole degrees (`0x1d`/`0x1e`).
- GTX 850M (GM107), master test `control_temperature_ignores_pri_errors_gtx_850m`: three stock samples
  where nvidia-smi equals the `0x200f8` value rounded down, and `0x20460` reads `0xbadf5040`.

## Which sensor registers each chip reads `[D]` `[O]`

- In `nv-kernel.o_binary`, the immediate `0x200f8` occurs only in `_nv059301rm`, and `0x20460` only in
  `_nv059300rm`, `_nv059302rm` and `_nv059303rm` (byte search of the code; a computed offset would not be
  found this way). So stock reads `0x200f8` only on the GM10x/GM20x indices and `0x20460` only on the
  others. In the 750 Ti trace above it reads `0x200f8` and never `0x20460`.
- `0x20460` on GM107 reads `0xbadf5040` (`[O]` GTX 850M, master test
  `control_temperature_ignores_pri_errors_gtx_850m`): a PRI error word, no sensor. `0x200f8` on Pascal: no
  observation in our archive; stock never reads it there.
- So the attach reads one sensor register per chip, the one stock reads (`Node::gpu_attach_register`
  puts it at `ATTACH_REGISTERS[29]` in place of `0x20400`). Reading both on every chip, as the first
  version of this change did, put a PRI error access on GM107 that stock never makes.

## What nvidia_rs does after this change

- `thermal_power::DieSensor::for_chip_index` is the table above for the three modelled readers.
  `DieSensor::for_pmc_boot0` applies it to the chips in the Maxwell/Pascal profiles.
- `die_temperature_celsius` reads the one register of the chip's sensor, decodes it as stock does and
  rounds down to whole degrees (1..=125, else no reading). A PRI-error or all-ones word is no reading;
  stock has no such test because it reads only a register the chip has. The 1/32 °C fraction is not
  kept: hwmon `temp1_input` and the thermal controls report whole degrees, as before.
- No reading is unknown everywhere: `GpuFacts::temp_celsius` is 0, which no reading in 1..=125 can be;
  hwmon publishes no temperature for it, and `0x20800513` / `0x2080853b` answer `NOT_SUPPORTED`. The
  attach snapshot sets 0 too (before, it kept an earlier value). Out of scope here (GV100 paths, separate
  owners): the PMU control tick (`pmu_control_tick`) still evaluates no reading as 45 °C, and the GV100 P0 boost
  guard reads `0x20400` bits 8:0 = 0 as 0 °C. Both are reported separately, not changed in this PR.
- One read, no retry. Stock's retry has no delay and lasts up to the GPU timeout (4 s or 30 s). Both
  nvidia_rs readers hold the RM API lock (`update_live_telemetry`) or `nv_rs_rmapi_lock` (attach), so a
  sensor that stays invalid would block every RM call for that time on each tick. Consequence: a
  transiently invalid word gives no reading until the next telemetry tick (about 1 s) or, at attach,
  until the first tick; it is never reported as a temperature. No invalid word was seen in the stock
  trace or in the 7,491 `therm-agree` samples, so how often stock's retry runs is not known.
- The attach snapshot: `nv_rs_rmapi_attach_register(node, minor, index, &optional)` gives the C reader
  the register and whether its read is optional (`node::attach_register_optional`: the temperature
  only). A failed optional read is passed on as all ones (no reading); a failed read of any other word
  leaves the snapshot unpublished, as before. A read fails only for a removed device or an offset beyond
  BAR0 (`nv_rs_pci_access`); the EDU guest fixture refuses unlisted offsets the same way.
- Chips outside the profiles (GV100, Tegra, GSP-RM chips) keep `0x20400`. GV100 maps to `_nv059303rm`
  (`0x20460`) in stock, and nvidia_rs's GV100 control tick already reads `0x20460` first; moving the
  GV100 telemetry is left for a change that can be checked on a V100.
- Users: `update_live_telemetry` (legacy runtime telemetry, hwmon `temp1_input`, the thermal controls)
  and the attach snapshot (`ATTACH_REGISTERS[29]`, per chip).

## Not established

- How NVML turns the 1/256 °C value into whole degrees (round down is suggested by the 850M samples only).
- A paired stock/nvidia_rs reading on the same board and moment (none in the archive).
- Whether `0x200f8` is valid on a card that stock has never initialised. The `therm-agree` session (13 Dec,
  750 Ti, 7,491 reads, `0x20400` = floor of `0x200f8` every time) was stock-initialised; it says nothing
  about a cold start under nvidia_rs.
- What `0x200f8` reads on Pascal.
- Pre-existing, not changed here: the GV100 P0 boost thermal guard (`gv100_p0_boost::thermal_tick_gv100_p0`)
  reads `0x20400` and takes bits 8:0 = 0 as 0 °C (full clocks); a GV100 change to check on a V100.
