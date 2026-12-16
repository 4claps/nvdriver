# Field report: GeForce GTX 750 Ti (GM107), 128 KiB big pages for local VRAM, controlled A/B

Status: **observed on physical silicon, 2026-12-10.** This is a controlled comparison of two nvdriver builds that
differ in one change. It is **not** a comparison with the stock NVIDIA driver: both arms run `nvidia_rs`.
A separate stock run at stock's own clocks is added below as a reference; the clocks do not match the arms.

- **Result:** with 128 KiB big pages, sparse reads at 4 KiB stride are about 96× to 154× faster. At 128 KiB
  stride the gain is about 148× over 1 GiB but only about 1.6× over 64 MiB (see the table). Contiguous reads and
  compute are unchanged.
- **llama.cpp:** token generation is about 15% faster, prompt processing about 0.7%. These are single runs (see
  Limitations). The greedy output text is identical in both arms.
- **Safety:** no Xid, DMAR fault or oops in either arm. Both unloaded cleanly.

> **Correction, 2026-12-12.** The statement below that big pages gain "about 1.6×" at 128 KiB stride over 64 MiB
> is not established. That measurement did 512 reads per launch and was dominated by the fixed cost of a launch.
> A later sweep that amortises that cost reads the same pair at about 403.7 million reads/s in **both** builds.
> The original numbers are kept unchanged in this report; see
> [the stride-sweep report](FIELD-REPORT-gm107-750ti-stride-sweep.md#legacy-points-and-a-correction-to-the-big-page-report).
> The same later sweep finds the other sparse-read ratios here to be understated, not overstated.

Tags: `[O]` observed on the card. Host identifiers are reduced to what identifies the setup.

## Who did what

- **Big-page implementation:** SAFry76, commit `44b9f43b` ("local: Maxwell 128 KiB big pages for aligned local
  VRAM", `src/nvidia/kernel/uvm_node.rs`) on the branch `m10-gm107-cuda-31338120` of SAFry76/nvdriver. That branch
  also carries vandrak's GM107 copy-runlist commits (`a55a6cd9`, `5c4af8d3`) and builds on master `31338120`.
- **Validation-only corrections in both arms:** #1123 (`05c0e71b`, h4rm0n1c) and #1176 (`36a2bcf7`, gdevenyi),
  cherry-picked unchanged, then the parity ledger regenerated. They fix offline gate failures that the base branch
  inherited. They do not touch the big-page code.
- **Experiment design, A/B pair, harness, runs and analysis:** h4rm0n1c, on the GTX 750 Ti described below. The
  results were first posted on #245
  ([comment](https://github.com/nvdriver/nvdriver/issues/245#issuecomment-7582413149)).

## Environment

| Item | Value |
|---|---|
| GPU | EVGA GeForce GTX 750 Ti (GM107), `10de:1380`, subsystem `3842:3751` |
| Attachment | Thunderbolt enclosure, Thunderbolt router 0-1 authorised |
| Host | MacBook Pro (Intel, VT-d DMAR present), Debian kernel `6.12.117+deb13-amd64` |
| Stock reference used for preparation | NVIDIA 580.178.04: `nvidia.ko` `52c1f6c1…`, `nvidia-uvm.ko` `99f5fdcb…`, `libcuda.so.1` `dcdf334a…` |
| CUDA userspace in both arms | the same stock 580.178.04 `libcuda`, through `tools/rmapi_namespace_launcher.py` |

## Builds under test (the controlled difference)

| Arm | Tree | Gate (`tools/validate_all.sh`, offline) | Sealed module (sha256) |
|---|---|---|---|
| BP+ | SAFry76 `5540d3c3` (contains `44b9f43b`) + #1123 + #1176 + ledger regenerated = `109570c2` | 45 PASS, 0 FAIL, 1 SKIP (`live`, offline) | `1e0d4f9e3337dafc7be44ddd6446abdda79c6affda6ef9acb472a308d642ccdf` |
| BP− | the same, with only `44b9f43b` reverted = `3ef8ff3f` | 45 PASS, 0 FAIL, 1 SKIP | `1cac4b51037f0c6f5c177a6b30a11e90915ca01b080c4d5026e871041d053d17` |

- The arms differ only in `src/nvidia/kernel/uvm_node.rs` (the revert of `44b9f43b`, 109 lines).
- Every gate step had the same result in both arms. The regenerated parity ledger is identical in both.
- The harness checked each module's sha256 against its seal before loading it.

## Method

One fresh boot per arm (BP− first, then BP+), with the same steps:

1. **Checks before any GPU work:** a fresh boot, no earlier GPU driver activity or kernel fault in this boot, the
   PCI identity above, and the stock module hashes.
2. **Stock preparation:** load stock 580.178.04, run one `nvidia-smi` query and a five-sample compute probe at stock
   P0 (SM 1019 MHz, memory 2700 MHz as reported by `nvidia-smi`), then unload stock. This puts the card in the same
   state before each arm.
3. **Load nvdriver:** `runtime_engines=1 bringup=0 enable_resizable_bar=0 nvlink=0 driver_version=580.178.04`.
   There are no clock changes: the GPU stays at its boot clock (measured SM 404.8 MHz in both arms).
4. **Workloads, in order:**
   - a smoke test (64 words verified);
   - compute;
   - contiguous reads;
   - device mode with the sparse passes;
   - `llama-completion`;
   - `llama-bench`;
   - the smoke test again.
5. **Unload and check:** check the kernel log, unload, and confirm the GPU is unbound and the taint is unchanged.

The same binaries, cubins, `libcuda` and model were used in both arms (sha256 values are recorded in the run logs).
The benchmark program is a small CUDA test program that is not in this repository. Its binary hashes are recorded.
llama.cpp is build `7f6ead1` (sm_50), with model `MiniCPM5-1B-Q4_K_M.gguf`.

- **llama-completion:** `-ngl 999 -fa on -ctk f16 -ctv f16 --temp 0 --seed 42 -n 64 -p 'The three primary colours
  of light are'`.
- **llama-bench:** `-p 256 -n 128 -r 1 -b 256 -ub 128 -t 4`.

**Big-page check.** `44b9f43b` logs big-page mappings as `NVD9` lines with tags `0x4d` (big PDE) and `0x4e` (big
PTE). Both arms also use these two tags for one UVM command log line pair: 9 pairs in each arm here. Those were
separated by content. (SAFry76 later gave the big-page lines their own tags, `0x60`/`0x61`, in `a9d64211`. That
commit was not part of this run.)

| Arm | big PDE lines | big PTE lines |
|---|---|---|
| BP− | 0 | 0 |
| BP+ | 49 | 448 (7 address spaces × the 64-line log cap; PTE virtual addresses step by `0x20000`) |

## Results (medians of 5 samples per arm)

All five-sample series had a spread (max − min) under 1% of the median.

| Workload | BP− | BP+ | BP+ / BP− |
|---|---:|---:|---:|
| Compute, GFLOP/s | 457.65 | 457.67 | 1.00 |
| Contiguous read, 64 MiB, GB/s | 9.20 | 9.19 | 1.00 |
| Contiguous read, 1 GiB, GB/s | 9.22 | 9.20 | 1.00 |
| Sparse read, 64 MiB at 4 KiB stride, million reads/s | 3.18 | 305.1 | ≈ 96 |
| Sparse read, 64 MiB at 128 KiB stride, million reads/s (launch overhead, see the correction above) | 24.52 | 39.85 | ≈ 1.6 |
| Sparse read, 1 GiB at 4 KiB stride, million reads/s | 1.772 | 273.6 | ≈ 154 |
| Sparse read, 1 GiB at 128 KiB stride, million reads/s | 1.753 | 259.3 | ≈ 148 |

## llama.cpp results (one run per arm)

| Measurement | BP− | BP+ | BP+ / BP− |
|---|---:|---:|---:|
| llama-bench pp256, tokens/s | 104.39 | 105.09 | 1.007 |
| llama-bench tg128, tokens/s | 9.81 | 11.24 | 1.145 |
| llama-completion eval (63 runs), tokens/s | 9.82 | 11.28 | 1.149 |

- The greedy completion text is byte-identical in both arms.
- The two generation measurements agree: about 15% in both.

## Stock reference at stock's own clocks (unmatched, 2026-12-11)

A later session ran the same benchmark binary under stock 580.178.04 on the same card, on its own fresh boot.
nvdriver was not loaded. Stock runs the card at its P0 point: `nvidia-smi` reported SM 1019 MHz and memory 2700 MHz,
and the benchmark measured about 1029 MHz. The arms above ran at the boot clock (SM 404.8 MHz). **The clocks do not
match, so this is a reference, not a like-for-like comparison.** Values are medians of 5 samples.

| Workload | BP− | BP+ | Stock (P0) | Stock / BP+ | Stock / BP− |
|---|---:|---:|---:|---:|---:|
| Compute, GFLOP/s | 457.65 | 457.67 | 1159.5 | 2.5 | 2.5 |
| Contiguous read, 64 MiB, GB/s | 9.20 | 9.19 | 78.79 | 8.6 | 8.6 |
| Contiguous read, 1 GiB, GB/s | 9.22 | 9.20 | 79.59 | 8.7 | 8.6 |
| Sparse read, 64 MiB at 4 KiB stride, million reads/s | 3.18 | 305.1 | 694.1 | 2.3 | 218 |
| Sparse read, 64 MiB at 128 KiB stride, million reads/s | 24.52 | 39.85 | 66.73 | 1.7 | 2.7 |
| Sparse read, 1 GiB at 4 KiB stride, million reads/s | 1.772 | 273.6 | 805.2 | 2.9 | 454 |
| Sparse read, 1 GiB at 128 KiB stride, million reads/s | 1.753 | 259.3 | 591.5 | 2.3 | 337 |

- Stock compute is about 2.5 times the arms, which is the ratio of the SM clocks.
- On sparse reads, stock is 1.7 to 2.9 times the big-page arm, a ratio of the same size as the clock ratio. Stock
  is 218 to 454 times the 4 KiB arm on the three rows where big pages matter.
- So stock's sparse-read behaviour is in the same regime as the big-page arm, not the 4 KiB arm. This does not show
  which page size stock uses, and it is not a result at equal clocks.
- The contiguous rows differ by more than the SM clock ratio. The memory clock under nvdriver at boot was not
  measured, so this report does not explain that difference.
- The session's runner exited with status 1 after all measurements had completed, because of a wrong check in the
  runner (it expected the kernel taint value not to change when the stock module loaded). The card was unbound and
  no module was loaded afterwards, and the kernel log has no fault. The evidence directory records this.

## Reading

- On this card at its boot clock, 128 KiB pages remove most of the address-translation cost that limits sparse
  access with 4 KiB pages.
- Contiguous bandwidth and compute do not change. At the boot clock they are not limited by translation.
- Generation in llama.cpp benefits; prompt processing barely changes.

## Limitations

- **No comparison with stock at equal clocks.** Both arms are nvdriver at the boot clock. The stock reference
  section is at stock P0 and is not like-for-like. The stock numbers in step 2 only prepare the card.
- **One card, one boot per arm.** The llama.cpp numbers are single runs (`-r 1`) with no spread. Treat the 15% as
  indicative.
- **Boot clock only.** The result at P0 clocks was not measured. The relative gain may differ when the memory and
  SM clocks are higher.
- **The working-set sweep was not run.** A first attempt called a `sweep` mode that the deployed benchmark binary
  does not have. That attempt failed before any big-page workload and is kept, labelled invalid. The sparse rows
  above come from `device` mode in a complete rerun of both arms with a corrected harness.
- **The big-page code is a local branch commit** (`44b9f43b`), not on master. This report records its measured
  effect on one GM107 board. It is not a review or qualification of that commit for other boards.

## Evidence

| Item | Identifier |
|---|---|
| BP− stage / run | stage `nvdriver-commit.h1PC22eB`, boot `4a707376-8158-4aef-83cb-660e04f02d96` |
| BP+ stage / run | stage `nvdriver-commit.eIkmccBD`, boot `151327be-79d3-47e7-8c3a-d97d8751532e` |
| Harness | `bp-qual.sh` sha256 `3348dc8a69864966…` (the same in both runs) |
| Stock reference run | `stock-clock.20261211T092627`, boot `c690256f-a86c-47f2-9ca0-17b52bc492a8`, stock `nvidia.ko` `52c1f6c1…`, `libcuda.so.1` `dcdf334a…`, the same `gm107-perf` binary (`a4534818…`) |
| Run directories | `bp-qual.log`, `kernel-after.log`, `after-status.txt` and `SHA256SUMS` per arm; the invalid first attempt is kept with `INVALID.txt` and the runner as run |

The run directories are held by the experimenter and are available on request.
