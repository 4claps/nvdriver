# Contributing to `nvdriver`

Thank you for contributing to `nvdriver` (`nvidia_rs.ko`)! This guide outlines our engineering standards so pull requests stay clean, verifiable, and safe to merge.

## Core Principles

1. **Clean-Room MIT Implementation:** Never copy proprietary NVIDIA source code or machine code into the repository. Derive exact algorithms, register sequences, struct layouts, and error-status ordering through static reverse engineering (REA) of NVIDIA `580.178.04` (and `620.x` where applicable), then implement them cleanly in `#![no_std]` Rust.
2. **Exact-Logic Parity (No Guessing or Stubs):** Before modifying RM controls, class constructors/destructors, UVM ioctls, MMU page-table formats, FIFO/runlist/CCSR logic, or GSP-RM boot sequences, verify exact field offsets, bitmasks, status codes, and hardware register sequences against the original driver.
3. **No Artificial Restrictions:** Match hardware behavior faithfully, but do not reproduce NVIDIA's software-only product-tier, brand, virtualization, or chipset lockouts (see [docs/PARITY_AND_UNLOCKS.md](docs/PARITY_AND_UNLOCKS.md)).
4. **Keep C Minimal & Stateless:** New tables, refcounting, and lifecycle state machines belong in `#![no_std]` Rust (`src/nvidia/src/` and `src/nvidia/kernel/`). Keep C in `kernel-open/` limited to thin Linux kernel header wrappers (see #142).
5. **Keep Evidence Categories Separate:** In commit messages, PR descriptions, and comments, distinguish static analysis/emulation (`[A]`/`[D]`/`[E]`), observed stock behavior (`[T]`/`[O]`), software QEMU EDU guest tests, and live physical silicon runs. Never claim physical-silicon verification that was not actually run.

## Strict Kernel-Module Hygiene Rules

`nvidia_rs.ko` links `#![no_std]` Rust directly into a Linux kernel module and enforces strict static checks via `tools/check_kernel_module.py`:

- **Zero** `R_X86_64_GOTPCREL` / unsupported GOT relocations
- **Zero** compiler-emitted calls to `memcpy`, `memset`, `memmove`, or `strlen`
- **Zero** SIMD / x87 instructions (x86_64) or NEON/FP instructions (ARM64)
- **Zero** unwind tables (`.eh_frame`, `.gcc_except_table`)
- Every function stack frame **<= 1,024 bytes** (`#[inline(never)]` + heap workspace for large buffers)
- Mitigation clean under `CONFIG_MITIGATION_RETHUNK`, `CONFIG_MITIGATION_SLS`, `CONFIG_X86_KERNEL_IBT`, and `CONFIG_CALL_PADDING`

## Local Validation Gate

Before opening a pull request, run the offline build and test commands (these do not require `sudo` or load any kernel module):

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
make modules
make -C src/nvidia audit-codegen
python3 tools/check_native_codegen.py
NV_RS_KERNEL_IBT=1 python3 -m unittest tests/kernel-module-gate/test_gate_cases.py
python3 tests/kernel-module-gate/test_kernel_archive.py
```

On a dedicated/disposable test machine where loading experimental kernel modules is acceptable, you can run the full validation suite including live `sudo insmod`/`rmmod` of `nvidia_rs.ko` and `/dev/nvidia-rsctl` smoke tests:

```sh
sh tools/validate_all.sh
```

When modifying kernel C adapters (`kernel-open/`), DMA/IOMMU paths, or PCI/owner lifecycle code, also run the software QEMU EDU guest tests (no physical GPU required):

```sh
sh tools/vm/build_guest_test.sh
sh tools/vm/build_initramfs.sh
python3 tools/vm/run_guest.py
python3 tools/vm/run_guest.py --iommu
```

### Refreshing the parity ledger

Use the CUDA and NVML libraries from NVIDIA's
[Linux x86-64 580.178.04 installer](https://download.nvidia.com/XFree86/Linux-x86_64/580.178.04/).
Extract `libcuda.so.580.178.04` and `libnvidia-ml.so.580.178.04` alongside
the stock modules in `target/stock-580-kmods` or `NV_RS_STOCK_KMODS_DIR`.
Use `NV_RS_LIBCUDA` and `NV_RS_LIBNVML` for other paths to those same
files. Both libraries are verified by SHA-256.

Run `python3 tools/build_parity_ledger.py --strict --check` after rebasing,
before a full validation run. For an intentional inventory change, run the
same command without `--check` and review the generated JSON and Markdown
in the same patch. If it also fails on clean `master` with the same inputs,
refresh the upstream ledger separately. When stock modules are available,
`tools/validate_all.sh` runs this check first and stops on failure.

To see what a regenerated ledger actually changes, compare the two JSON files
with `python3 tools/build_parity_ledger.py --semantic-diff OLD.json NEW.json`.
It needs no stock inputs. It reports rows whose only change is a moved source
line (`location_drift`, exit 0) separately from added or removed rows and from
changed status, verification or evidence (`semantic`, exit 5). Rows of one file
that share a masked id (several loops in that file) cannot be matched to one
loop from the ledger; a line-only change among them is reported as
`uncertain_correspondence` (`uncertain`, exit 6), not as drift.

## Hardware Testing Safety

- Prefer disposable VFIO QEMU/KVM VMs (`sudo python3 tools/vm/run_vfio_guest.py --bdf <bdf> --driver rust`) over bare-metal testing whenever IOMMU isolation is available.
- Never issue a sysfs PCI reset (`.../reset`) on a GPU bound to stock `nvidia.ko`, and never run `mmiotrace` across workloads on stock `nvidia.ko`.
- Check `dmesg` and clean module unload (`rmmod nvidia_rs`) after hardware runs, and report exact commit SHA, kernel version, GPU PCI ID, and logs in your issue or PR.

## Pull Request Guidelines

`nvdriver` is a fast-moving, pre-1.0 open-source project optimizing for high velocity alongside strict correctness. `master` is protected against direct pushes and requires green CI (`build-gate`) before merging.

- **One issue or subsystem per PR:** Keep PRs small and single-topic—avoid bundling unrelated fixes into a single PR so reviews, rebases against active `master`, and `git bisect` stay fast and conflict-free.
- **All changes via PR + CI:** Direct pushes to `master` are disabled; every PR must pass `build-gate` and automated review before merging.
- **Stay in sync with `master`:** Fetch and rebase on `origin/master` before pushing.
- **Add unit tests:** Every bug fix or new subsystem behavior should include host unit tests (`cargo test` or `tests/` Python tests) that fail without the fix and pass with it.
- **Kernel compatibility:** Read [docs/KERNEL_COMPAT.md](docs/KERNEL_COMPAT.md) before adding any Linux kernel version guard.
