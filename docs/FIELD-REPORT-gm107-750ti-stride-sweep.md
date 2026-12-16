# Field report: GeForce GTX 750 Ti (GM107), sparse-read throughput against span and stride

Status: **observed on physical silicon, 2026-12-12.** One complete sweep per configuration with
`tools/cuda_stride_sweep.c` (#1350): stock 580.178.04, and two nvdriver builds that differ in one change.
The two nvdriver builds are a controlled pair. The stock run is a reference at stock's own clocks and is **not**
a controlled arm.

This report continues [the big-page report](FIELD-REPORT-gm107-750ti-big-pages.md) (#1284), which measured four
points. It measures 139 points and corrects one statement of that report (see "Correction to the big-page report").

- **Result (controlled pair):** without big pages, 55 of the 139 (span, stride) pairs read at 1.7 to 4.4 million
  reads/s; the other 84 read at 281 or more. With 128 KiB big pages no pair is slow, and those 55 pairs read 64× to
  232× faster.
- **What that gain is:** sparse-read throughput inside that region of the matrix. It is not a general gain in GPU
  memory performance: outside the region the two builds agree within 4.5 % from 32 MiB up, and in the big-page report
  contiguous reads and compute did not change.
- **Where the slow pairs are:** in this matrix, exactly the pairs with a span of 64 MiB or more **and** 1,024 or
  more distinct addresses read per launch. Neither condition alone is enough.
- **Stock** has no slow pair either.
- **Two other steps** appear in all three configurations and do not depend on the big-page change.
- **Safety:** every repetition passed its checksum. No Xid, DMAR fault or oops. Both nvdriver builds unloaded cleanly.

This report describes what was measured. It does not say which hardware structure causes any boundary.

Tags: `[O]` observed on the card. Host identifiers are reduced to what identifies the setup.

## Who did what

- **Big-page implementation:** SAFry76, commit `44b9f43b` on `m10-gm107-cuda-31338120` of SAFry76/nvdriver, as in
  the big-page report.
- **Benchmark, runs and analysis:** h4rm0n1c. The benchmark is #1350.
- The two nvdriver builds and their validation-only commits are the ones of the big-page report, unchanged.

## Configurations

| Label | Driver | Tree | Sealed module (sha256) |
|---|---|---|---|
| stock | NVIDIA 580.178.04 | stock modules | `52c1f6c1…9c7410` (`nvidia.ko`), `99f5fdcb…280501` (`nvidia-uvm.ko`) |
| BP− | nvidia_rs | `3ef8ff3f`: SAFry76 `5540d3c3` with only `44b9f43b` reverted, + #1123 + #1176 + ledger regenerated | `1cac4b51037f0c6f5c177a6b30a11e90915ca01b080c4d5026e871041d053d17` |
| BP+ | nvidia_rs | `109570c2`: SAFry76 `5540d3c3` + #1123 + #1176 + ledger regenerated | `1e0d4f9e3337dafc7be44ddd6446abdda79c6affda6ef9acb472a308d642ccdf` |

- BP− and BP+ differ only in `src/nvidia/kernel/uvm_node.rs` (the revert of `44b9f43b`, 109 lines). Both passed the
  offline gate (45 PASS, 0 FAIL) on 10 December and were not rebuilt.
- Board: EVGA GTX 750 Ti (`10de:1380`, `3842:3751`, VBIOS `82.07.32.00.50`), bare metal in a Thunderbolt
  enclosure, IOMMU on, kernel 6.12.117. CUDA userspace in all three: the stock 580.178.04 `libcuda`.
- Benchmark: `tools/cuda_stride_sweep.c` at `fdf2f99a`, binary sha256
  `209610b7a514b0c686faf01498e2d4c75f9349b5d30130c8bb39cb7e4b86cd4a`, the same binary in all three runs.
  (#1350's head changes two summary strings on stderr after this run and nothing else.)

## Method

- Two boots. Boot 1: stock runs the sweep, stock is unloaded, BP− is loaded and runs the sweep. Boot 2: stock
  prepares the card as in every earlier session, is unloaded, BP+ is loaded and runs the sweep.
- nvdriver ran at the boot clocks; nothing wrote a clock register. Stock ran at its own operating point.
- The sweep is one process and one CUDA context: one 1 GiB device allocation, filled once by the GPU; every span is
  a prefix of it. For each pair the kernel reads one 32-bit word per slot, in a pseudo-random order over
  `span / stride` slots, from 8,192 threads. A launch does at least 2^20 reads; each pair gets one warm-up and three
  repetitions. A repetition is 1 to 64 launches, sized from the warm-up with a target of about 0.2 s. The target
  is not a fixed duration: with the 64-launch limit the fastest pairs ran for as little as 6 ms per repetition,
  and in the slowest BP− pairs a single launch took up to 2.4 s. Spans 1 MiB to 1 GiB, strides 256 B to 2 MiB,
  powers of two, at least 16 slots.
- "Distinct addresses" is the number of different words a launch reads (= slots). The **span is not the working
  set**: 1 GiB at a 2 MiB stride touches 512 words.

| | stock | BP− | BP+ |
|---|---|---|---|
| Sweep completed on the full 1 GiB span | yes | yes | yes |
| Checksum of every repetition | pass | pass | pass |
| Sweep time | 23.6 s | 188.5 s | 60.1 s |
| Measured SM clock, before → after | 1028.7 → 1151.1 MHz | 404.5 → 404.6 MHz | 404.5 → 404.6 MHz |
| CUDA `CLOCK_RATE` / `MEMORY_CLOCK_RATE` attribute | 1084500 / 2700000 kHz | 1215000 / 1752000 kHz | 1215000 / 1752000 kHz |
| Largest spread of three repetitions (max − min, of the median) | 26.53 % | 8.87 % | 1.03 % |
| Pairs with a spread above 5 % | 2 | 10 | 0 |
| Smoke test before and after, clean unload, kernel fault scan | n/a (stock unloaded normally) | pass | pass |

- The nvdriver clock attributes are the defaults this 9 December base reports, not measurements. The measured SM
  clock is.
- **Stock's SM clock rose during its run** (1029 → 1151 MHz). Stock's numbers are therefore not at one clock.
- The spread row is repetition-to-repetition variability inside one run. It is a different thing from the clock
  conditions: the nvdriver builds had a steady clock and still show up to 8.87 % spread (in the collapsed region),
  and stock's 26.53 % may or may not come from its moving clock; this run cannot tell.

## Results

Values are million reads per second, median of three repetitions. Data: `reports/gm107-750ti-stride-sweep/`
(the three raw CSV files as the tool wrote them, and `medians.csv`).

> **Figure caption (all four maps).** For every (span, stride) cell, 8,192 GPU threads read one 32-bit word from
> each of `span / stride` slots in a pseudo-random order, at least 2^20 reads per kernel launch; the cell shows the
> median of three checksum-verified repetitions. Rows are the **allocation span**, the address range the reads are
> spread over. This is not the working set: the number of **distinct addresses read** in a cell is `span / stride`
> (512 at 1 GiB and a 2 MiB stride; 4,194,304 at 1 GiB and a 256 B stride). Colour is logarithmic. The three
> throughput maps share one colour scale; the speedup map has its own, with 1× in neutral grey. Hatched cells were
> not measured (fewer than 16 slots); they are not low values. Cells are discrete samples at powers of two: nothing
> is interpolated, and a change between two neighbouring cells only brackets where a transition lies.

### BP− (4 KiB pages only)

![BP− throughput by allocation span and access stride](assets/gm107-750ti-stride-sweep-bp-minus.png)

### BP+ (128 KiB big pages)

![BP+ throughput by allocation span and access stride](assets/gm107-750ti-stride-sweep-bp-plus.png)

### Speedup BP+ / BP− (controlled)

![BP+ over BP− speedup by allocation span and access stride](assets/gm107-750ti-stride-sweep-speedup.png)

### Stock 580.178.04 (unmatched-clock reference only)

![Stock throughput by allocation span and access stride](assets/gm107-750ti-stride-sweep-stock.png)

Vector versions of the four maps are beside the PNG files in `docs/assets/` (`.svg`).

## What the maps show

**1. The collapse without big pages.**
- 55 of 139 pairs on BP− read at 1.74 to 4.42 million reads/s. The other 84 read at 281 or more.
- In this matrix the 55 are exactly the pairs with span ≥ 64 MiB and ≥ 1,024 distinct addresses.
  - Spans up to 32 MiB are never slow: 32 MiB at a 256 B stride reads 131,072 distinct addresses on 8,192
    different 4 KiB pages at 281.
  - At 64 MiB and above, 512 distinct addresses are fast (404) and 1,024 are slow, at every stride.
  - So the number of 4 KiB pages touched does not predict it by itself: 8,192 pages inside 32 MiB are fast,
    1,024 pages spread over 64 MiB are slow.
- These are the sampled values on either side of each boundary. The matrix uses powers of two, so the real
  boundaries lie somewhere between 32 and 64 MiB and between 512 and 1,024 addresses. They are not exact thresholds.

**2. No collapse with big pages, and none under stock.**
- On BP+ the same 55 pairs read at 279 to 412, which is 64× to 232× BP−. This ratio is for sparse reads in these
  pairs only.
- Stock reads those pairs at 822 to 1,170.

**3. Where the two builds agree and where they do not.**
- Outside the 55 pairs, for spans of 32 MiB and more, the two builds agree within 4.5 % (BP+ / BP− between 0.995
  and 1.045 over 29 pairs).
- At 16 MiB it is 1.00 to 1.17 and at 8 MiB 1.00 to 1.45.
- At 4 MiB it is 1.24 to 1.60 when at least 64 addresses are read, and 1.00 at 32 and at 16 addresses.
- At 1 and 2 MiB it is 2.3 to 4.1 when at least 32 addresses are read, and 1.00 at 16 addresses.

**4. A step that all three configurations share.**
- With 32,768 or more distinct addresses per launch, both nvdriver builds read at 279 to 292 and stock at 822 to
  885. With 512 to 16,384 they read at 403 or more (nvdriver) and 1,143 or more (stock).
- This step follows the number of distinct addresses, not the span, and it is the same in BP− and BP+ wherever BP−
  is not collapsed. It is not an effect of the big-page change.

**5. Very few distinct addresses.**
- With 16 to 256 distinct addresses every configuration reads much faster (up to 3,839 on nvdriver, 10,656 on
  stock). These are repeated reads of the same few words.

**6. An observation without a conclusion.**
- The 404 plateau of both nvdriver builds is numerically close to their measured SM clock in MHz (404.5).

## Competing explanations

The data separates some of these and not others.

| Possible cause | What the data says |
|---|---|
| Page size of the mapping | Established as the lever for item 1 and for the small-span differences in item 3: it is the only difference between BP− and BP+. |
| Which translation structure runs out, and its size | **Not established.** The "32 to 64 MiB, or 512 to 1,024 addresses" shape is a description of this matrix. No TLB organisation is claimed. |
| Repeated-access locality (a data cache, or the like) | Fits items 4 and 5, which follow the count of distinct addresses and appear in all three configurations. Not tested directly. |
| Launch overhead | About 13 µs per launch (from the legacy points below). Below about 1,000 million reads/s it changes a value by under 1 %. The fastest cells (launches of 0.1 to 0.3 ms) are up to about 13 % low. |
| Clock | BP− and BP+ ran at the same measured clock. Stock did not, and its clock moved during the run. |
| Access parallelism | Not varied: always 8,192 threads in 64 blocks. |

Not varied in this run: memory clock, thread and block counts, read width, writes, more than one allocation,
allocation alignment.

**About stock.** Stock has no collapse, and its map has the same shape as BP+'s at higher values. This does not
show which page size stock uses, and no stock value is a like-for-like comparison with either nvdriver build.

## Legacy points, and a correction to the big-page report

The tool also repeats the big-page report's four points the way that report measured them: a separate allocation
per span, every slot read once per launch, 64 launches per sample.

| Point | Stock | BP− | BP+ | BP− in #1284 | BP+ in #1284 |
|---|---:|---:|---:|---:|---:|
| 64 MiB at 4 KiB stride | 695.1 | 3.15 | 299.5 | 3.18 | 305.1 |
| 64 MiB at 128 KiB stride | 67.0 | 39.8 | 39.7 | 24.52 | 39.85 |
| 1 GiB at 4 KiB stride | 804.1 | 1.77 | 273.7 | 1.772 | 273.6 |
| 1 GiB at 128 KiB stride | 542.5 | 1.74 | 260.3 | 1.753 | 259.3 |

- Three of the four points reproduce the earlier values within 2 %.
- **64 MiB at 128 KiB does not, and the earlier reading of it was wrong.** That point has 512 slots, so a launch
  does 512 reads. In this run it took 12.9 µs per launch in **both** builds: the value is the fixed cost of a
  launch, not a memory rate. The sweep, which does at least 2^20 reads per launch, reads the same pair at
  **403.7 million reads/s in both builds**, a ratio of 1.00.
- The big-page report said that big pages gain "about 1.6×" at 64 MiB and 128 KiB stride (24.52 against 39.85).
  **That difference is not established as a big-page benefit.** Why BP− measured 24.52 on 10 December and 39.8 on
  12 December is not known; both are overhead-dominated.
- The legacy method also lowers the other BP+ values, because their launches are short too. Amortised, 1 GiB at
  128 KiB is 232× (not 148×) and 64 MiB at 4 KiB is 119× (not 96×). Those earlier ratios were understated, not
  overstated.
- The big-page report keeps its original numbers and now carries a note that points here.

## Mapping evidence

The big-page report identified big-page mappings by kernel log lines with `NVD9` tags `0x4d` and `0x4e`. In these
runs BP− logged 3 and 3 such lines and BP+ 20 and 195. The 3 + 3 lines that both builds log show that the tags are
not exclusive to big-page mappings; the excess is in BP+ only. `[O]`

## Limitations

- One board, one run per configuration, three repetitions per pair.
- Powers of two only: boundaries are bracketed, not located.
- nvdriver at the boot clocks, on a 9 December base (`5540d3c3`), on a card that stock prepared first. Nothing here
  is about cold POST or current master.
- Stock at unmatched and moving clocks.
- Ten BP− pairs and two stock pairs had a repetition spread above 5 %; the BP− ones are inside the collapsed
  region, where one launch takes over half a second.
- No mechanism was tested.

## Reproducing

The tool is `tools/cuda_stride_sweep.c` from #1350. It is not in the tree until that pull request is merged; take
the file and `tools/cuda_ptx_target.h` from there. These measurements used its first commit, `fdf2f99a`.

```sh
mkdir -p target/hardware-hello
cc -O2 -Wall -Wextra tools/cuda_stride_sweep.c -ldl -lm -o target/hardware-hello/cuda-stride-sweep
target/hardware-hello/cuda-stride-sweep --label <driver-or-build> --csv sweep-<label>.csv
```

One run per driver or build on the same card, about 1 GiB of free GPU memory. Compare the `# sm_mhz` lines of two
files before comparing their rows.

## Provenance

| Item | Value |
|---|---|
| Boot 1 (stock, then BP−) | stage `nvdriver-commit.h1PC22eB`; run manifest sha256 `5fae1f842adcaaa6eaf2c506e526e9e1d3f22d512221ab9adb161c3dc9c34f53` |
| Boot 2 (BP+) | stage `nvdriver-commit.eIkmccBD`; run manifest sha256 `1c398041b5473a04b557330ff83fc2c51ddcf49534d87ea8992c865b15e3fd4a` |
| Raw CSV sha256 | stock `ce9bd043…cfb1`, BP− `6b5ee668…09fc`, BP+ `dca43618…2cb2` (before the one stray summary line per file was removed; see below) |
| Run directories | harness log, kernel log, harness as run and checksums per boot; kept by the author |

Each raw CSV in `reports/gm107-750ti-stride-sweep/` is the tool's output with one line removed: the summary header
`sweep, median Mreads/s …`, which the tool wrote to stderr and which landed in the shared log. #1350 renames that
line. No data row was changed.
