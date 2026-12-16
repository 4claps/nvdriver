# Kepler in nvdriver: upstream status, and what a Kepler target would actually require

Date: 2026-12-16
Checked against upstream `master` at `0bf821c5` and the live GitHub issue/PR list.

## The short version

**Kepler runtime support remains an open upstream request: issue #5, "Kepler
support"** (opened by Rito95-bot, label `needs volunteer`).  The
analysis is no longer unstarted: #1238 and #1608 merged metadata-only recovery
of the 470 per-chip compute/graphics/channel/copy class sets, media-class
identities, chip tuples, HAL surface, V1 MMU geometry, and complete RM-control
catalogue.  **No Kepler admission or runtime path exists.**

The maintainer's stated position (ehartford, issue #5, 2026-12-01):

> Right now our hardware bring-up focus is **Volta (GV100)** and
> **Turing–Blackwell (GSP-RM)**, followed by **Maxwell & Pascal** (which share
> the 580.178.04 RMAPI/non-GSP architecture).
>
> Kepler (`GK10x`/`GK110`/`GK208`) was dropped in R470 and has an older
> pre-Maxwell MMU/FIFO/PMU register set, so it's not on the immediate roadmap —
> but we'll keep this issue open to gauge community interest and coordinate if
> contributors with Kepler hardware want to tackle a Kepler HAL.

The README is explicit about scope:

> Pre-Maxwell GPUs (Kepler, Fermi, Tesla) are outside the `580.x` driver scope.

The #1608 metadata merge did not change that scope decision.  New issue #1716
adds a K80/GK210 hardware lead but has no implementation or maintainer runtime
approval.  A Kepler target therefore remains a **new scope decision for the
project**, not an extension of landed runtime work.  It needs a maintainer
decision.

## What already exists that a Kepler target would build on

### Maxwell is the closest architectural precedent — and its landing path is still moving

| PR / issue | Status | What it does |
|---|---|---|
| #1337 | open issue | Coordinates the current GM10x/GM20x Maxwell series that is outside `master` |
| #1493 | OPEN | Maxwell2 ACR/PMU/FECS/GPCCS, MMU-v1, golden context, and semsurf stack |
| #1623 | OPEN | Maxwell MMU-v1 page tree and live CUDA work, stacked on #1493 |
| #1633 | OPEN | Per-GPU Maxwell MMU page geometry (GM10x 128 KiB, GM20x 64 KiB) |
| #1653 | OPEN | Read-only legacy hardware inventory for Maxwell/Pascal |
| #643 / #645 | OPEN, idle | Older Maxwell MMU/FIFO and netlist/FECS/GPCCS proposals, superseded as the active landing path by the #1337 series |
| #1668 | merged | Maxwell MMU-v1 index-bit geometry and PDE/PTE encoder fixture only; not a stock oracle, page-tree-operation test, or hardware qualification |
| #1732 | merged | Passes the live PCI device and BAR0 address for legacy Pascal/Maxwell UVM/RMAPI; no Kepler arm |
| #1636 | merged | Stock-parity `GR_GET_CAPS` control for Maxwell/Pascal; no Kepler arm |
| #611 | closed | `PRI_FIFO_EMPTY` wait polarity |
| #617 / #1045 | merged | Maxwell per-FBPA VRAM sizing and GM107 copy-engine enable order |
| #856 | closed | Maxwell runlist/CCSR/UVM bring-up proposal, not merged |

The merged #1238/#1608 work now recovers the per-chip compute, graphics,
channel, and copy class sets for chips represented in the recovered tuple
table, together with the shared V1 MMU geometry.  Media-class identities are
also recovered, but do not have a complete per-chip mapping.  The primary-role
class IDs for the covered chips are therefore no longer only partly known;
GK210 remains outside the recovered tuple table.  The current Maxwell series
remains the implementation template; none of these PRs adds Kepler admission
or runtime support.

The README's support matrix has Maxwell 1 (`GM107`–`GM108`) at **50% bring-up**
for both Core and CUDA, with Graphics and Display blank.

### The GTX 750 Ti result is the proof of concept for your exact goal

PR #1125 (merged) records a **GeForce GTX 750 Ti (`GM107`, `10de:1380`)** where:

- After **stock R580.178.04 prepared the card first**, the first `nvidia_rs`
  load passed a 64-word CUDA smoke test.
- **llama.cpp ran MiniCPM5-1B Q4_K_M with all 25 layers on CUDA**, at
  104.25 tokens/s prompt and 9.79 tokens/s generation.
- **Separate native-POST builds without stock preparation complete POST, then
  stall in CUDA context creation** (tracked in #245).

So on consumer Maxwell the project has already achieved "llama.cpp on the GPU"
with a consumer card — but only after the proprietary driver primes the card.
**That priming dependency is the blocker to solve**, and it is the same blocker
for Kepler.

### Related field reports, all consumer/legacy silicon

| Issue | Card | State |
|---|---|---|
| #1043 | GTX 750 (`GM107`, `10de:1381`) | stages 0–9, full 2 GiB VRAM, live hwmon/clocks, `nvidia-smi` OK; `cuInit=0` but `cuCtxCreate_v2` → 999 |
| #245 | Tesla M10 (4x `GM107`) | binds after a product-table row; legacy stages 1–3 + `nvidia-smi` work; `cuInit` 100 at `CE_GET_ALL_CAPS` (control `0x20802a0a` → `0x56`); 47 comments at the 2026-12-16 snapshot, `needs volunteer` |
| #84 | GTX 960 (`GM206`) | bring-up runs, two verified one-line fixes; enumeration walls: STATUS_CODE stub, GV100-only control bodies, missing FECS/GPCCS netlist boot |
| #1183 | GM107 | GPC PLL transition accepts more entry states than #798's preflight |
| #1201 / #1222 | GM107 / Tesla M10 | clock PLL entry state and board-profile evidence |

Issue #245's finding 2 is the clearest statement of the architectural gap:

> `CE_GET_ALL_CAPS` stops `cuInit` on GM107. The `CMD_CE_ALL_CAPS` arm answers
> only when `facts.ce` is `CeState::Loaded`, which comes from the GV100 PCE-LCE
> attach registers. On GM107 it stays `Unknown`, the control returns `0x56`.

That is a **GV100-specific implementation leaking into the shared path**, and
it is exactly the class of problem a Kepler HAL would have to avoid repeating.

## Demand for Kepler, from issue #5

Real interest, with **people offering test hardware**:

- `ZK-Andy`: GK104M (GeForce GTX 675MX, `10de:11a7`) in a 2012 laptop; R470 no
  longer builds on current kernels; "the practical choice is nouveau + NVK with
  manual pstate selection. Even basic bring-up and compute would keep this
  generation usable. I can test on this card if a Kepler HAL gets started."
- `BrainSlugs83`: two Tesla K80s (24 GB), willing to send one over.
- Issue #1716 (`Morketh`): two Tesla K80 cards, each with dual **GK210**,
  compute capability 3.7, PCI ID `10de:102d`, offered for validation.  This is
  a hardware-specific request with no implementation or maintainer response.
  The recovered tuple table names GK104/GK106/GK107, GK110/GK110B/GK110-family,
  and GK208B/GK208, but not GK210 explicitly; a K80 target therefore needs
  separate tuple, class-set, and HAL recovery.
- `softcookiepp`: "tons of old NVIDIA Tesla K80s out there that, while slow
  compared to modern GPUs, are still magnitudes faster than CPUs."
- `banzr`: several GK106 and GK107 cards.
- `appleeimac`: K1000M, willing to help test.
- `f1ac0`: "Nouveau is great for support, but it leaves performance on the table."
- `spotuser`: older Apple iMacs (2011, self-upgraded MXM cards).

This matches the argument in this investigation: **nouveau/NVK completed
the ZONOS3 workload at stable but much slower timings** (31.7 s per decode
against the Kaveri's 1.71-2.09 s).  The 470 proprietary driver had lower
pre-crash decode timings, but its simple Vulkan compute correctness remains
unestablished, its ZAC decode path segfaults with its mechanism still
unexplained, and the retained evidence contains a standalone historical
timeline-API submit/device-loss result and, separately, an observed blocked
close-path task. No retained record orders or causally links those
observations; the timeline-specific cause remains unresolved — see
`KEPLER_VULKAN_ROOTCAUSE.md`.

## What a Kepler target would actually require

The maintainer's reason for excluding Kepler is specific: *"an older pre-Maxwell
MMU/FIFO/PMU register set"*. Concretely, against the current codebase:

1. **A new parity oracle.** The whole project is built against the `580.178.04`
   `nv-kernel.o_binary`, whose closed driver has **no Kepler runtime or HAL to
   port**. A Kepler target needs the **470.256.02** module as its oracle — a
   different release vintage, with its own RM class database, control table,
   and per-chip HAL slots. That is a second oracle alongside 580, not a variant
   of it.
   - The 470 module is REA-able: unstripped, 38,640 `_nv*rm` symbols, parses
     cleanly under REA (`analysis/closed-driver-470/`).
   - #1608 merged the complete 470 RM-control catalogue: 216 resource rows,
     108 internal classes, 49 exporting classes, and 1,633 exported methods.
     That completes the catalogue's metadata recovery, not all metadata
     recovery: media classes still lack a complete per-chip mapping, GK210
     still needs tuple and class-set recovery, and no Kepler behavior or
     admission was added.
   - 2,180 of this repo's 4,542 `_nv*rm` names also exist in 470. This is a
     symbol-name overlap, not a class-ID comparison; the Kepler class IDs
     are recovered separately from the 470 class tables and UVM sources.
2. **A legacy-RM profile family.** The 470 module has **no GMCAPI/GSP-RM** (zero
   `gmcapi` symbols), so it is the old pre-GSP Resource Manager. The existing
   `v615_71_09`/`v620_85_02`/`v621_73_03` profiles are all GSP-RM and cannot be
   reused. Kepler needs an `Abi::R470`-style legacy-RM variant.
3. **The pre-Maxwell FIFO/PMU and older-generation register work.** Kepler
   shares Maxwell1's V1 page-table encoding and geometry, including matching
   PDE/PTE construction. The current #1337/#1493/#1623/#1633 Maxwell series is
   the reusable implementation precedent; merged #1668 pins its V1 index-bit
   geometry and PDE/PTE encoders, not page-tree operations. The register-level
   work still differs: Kepler's FIFO runlist format, channel/CCSR layout, and
   PMU/ACR plan remain to be recovered.  The complete #1608 class catalogue and
   tuple metadata recover class and tuple metadata, not those hardware layouts;
   in particular, the Kepler PMU register set and power/thermal HAL details
   remain unresolved.
4. **Native POST.** The GTX 750 Ti result shows consumer cards complete POST
   natively but **stall in CUDA context creation** without stock preparation.
   Kepler will have the same or a worse version of this problem, and solving it
   is the difference between "a driver that needs the blob once to prime
   itself" and "a driver that owns the card".

## Recommendation

1. **Ask the maintainer first, on issue #5.** The issue explicitly says the
   project will "coordinate if contributors with Kepler hardware want to tackle a
   Kepler HAL". That is the sanctioned route, and the demand (K80s, GK104M,
   GK106/107, K1000M) is already visible there. A Kepler target that does not
   have maintainer alignment is likely to be a large unreviewed effort.
2. **Propose Kepler against the current Maxwell work, not against 580.** The
   relevant precedent is the #1337/#1493/#1623/#1633 series plus merged #1732
   legacy PCI-device/BAR0 plumbing: MMU-v1 geometry, ACR/PMU/FECS/GPCCS, FIFO
   runlists, and golden context. Kepler is the generation *before* Maxwell, so
   it should reuse the same pre-GSP scaffolding (`legacy_hal.rs`,
   `chip_arch.rs`, `rmapi_node.c`, `va_space.rs`) with its own register set.
   Firmware/netlist recovery remains unresolved: the 470 module has no
   580-style firmware descriptor table and its netlists are encrypted, so a
   `0x1147e08`-style descriptor cannot be assumed to be obtainable from it.
3. **Volunteer the hardware and the oracle.** This investigation already has:
   - a GTX 770 (`GK104`, `10de:1184`) on `192.168.4.5` as a live test card,
   - the 470.256.02 module extracted and REA-parsed,
   - a measured characterisation of the proprietary driver's confirmed observed
     failures (ZAC decode segfault, 2 s per-iteration degradation, observed
     blocked close path) that a clean-room implementation must not inherit,
     plus a separate standalone timeline-submit device-loss observation with an
     unresolved cause (the retained submit omitted the base semaphore-signal
     list),
   - an AMD fallback (RADV Kaveri, Vulkan 1.3) that completes the workload
     with stable timings, so the card can stay in production use while the
     Kepler work proceeds.
4. **Do not wait for Kepler to run ZONOS3.** The AMD Kaveri completes with
   stable timings today (`ZONOS3_DEVICE_SELECTION.md`).

## Current upstream state

The canonical `nvdriver/nvdriver` issue and PR lists were checked on
2026-12-16.  The relevant state is:

| Item | State | Qualification |
|---|---|---|
| #5 | open, `needs volunteer` | Canonical coordination issue; no newer maintainer runtime approval |
| #1716 | open, `enhancement` | Tesla K80/GK210 hardware and validation lead; no implementation |
| #1238 / #1608 | merged | Metadata-only 470 analysis and complete RM-control catalogue; media/per-chip and GK210 gaps remain, with no admission or runtime path |
| #972 | open and conflicting | Independent GK208 identity/control-smoke implementation reference, not landed |
| #1493 / #1623 / #1633 / #1653 | open | Current Maxwell/Pascal implementation and diagnostic series |
| #1668 | merged | Maxwell MMU-v1 index-bit geometry and PDE/PTE encoder fixture only |
| #1732 | merged | Legacy Pascal/Maxwell PCI-device/BAR0 plumbing; no Kepler arm |
| #1636 | merged | Maxwell/Pascal `GR_GET_CAPS`; no Kepler arm |

No other Kepler runtime implementation was found in the surveyed forks, and
**no pre-Maxwell runtime generation has landed upstream**.  PR #648, the
Fermi GF106 implementation, was closed unmerged because Fermi is outside the
580.x parity scope.
