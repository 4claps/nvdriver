# RM control 0x2080a709: GPU+0x6b40

Date: 2026-12-13. Issue #1383.

This is the `[D]` static REA of 580.178.04 (`nv-kernel.o_binary`, SHA-256 `5269a23f…`), plus `[E]` emulation of the stock HAL binder. There is no hardware observation of this control.

- **Handler.** `_nv058610rm` (`0x2080a709`, 8 bytes, flags `0x80044a`: not privileged, not internal) writes `u64::from(*(u32*)(gpu+0x6b40))` and returns OK.
- **Writers.** The only stores to displacement `0x6b40` in the object are:
  - `_nv030840rm`: `movl $0x7a1200,0x6b40(%rdi)`, 8,000,000;
  - `_nv030841rm`: `movl $0x1312d00,0x6b40(%rdi)`, 20,000,000.
- **Binding.** Both functions are candidates for GPU HAL slot `0x688`, bound in `_nv005982rm`.
  - For chip-group 0, mask `0x1f000000` installs `_nv030840rm` at `0xbf77a6`/`0xbf77b6`.
  - `[E]` Running the binder under Unicorn (RM variant 2, not Tegra) gives `_nv030840rm` for chip indices `0x18..=0x1c` (GM107, GM108, GM200, GM204, GM206). It gives `_nv030841rm` for `0x1d..=0x22` (GP100..GP108) and `0x23` (GV100).
- **Caller.** `_nv031221rm`, GPU HAL slot `0xb0`, calls slot `0x688` as its first action (`0x6045ff`). That slot `0xb0` runs in GPU PreInit is taken from this tree's init-sequence notes, not re-derived here.
- **Lifecycle.** The field is written once, at init, from the chip alone. No registry key or later code changes it.

## Change

- `0x2080a709` now returns this value for the discrete chips whose index was resolved, with the chip found from the `PMC_BOOT_0` architecture and implementation.
- Everything else keeps the earlier reply, 0:
  - Tegra parts (implementation `0xb`), whose HAL was not resolved;
  - GSP-RM chips;
  - a call without GPU facts.
- The GV100 value changes from 0 to 20,000,000. The earlier 0 came from the zeroed mock object in `tools/mock_gv100_diff.py`, which never runs PreInit.
