# Maxwell UVM MMU v1 regression fixture

This repository carries an exact Maxwell (GM10x/GM20x) 2-level MMU v1 encoder
implementation in `src/nvidia/src/uvm/mmu_v1.rs` (citing NVIDIA 580.178.04
`nvidia-uvm/uvm_maxwell_mmu.c` and `hwref/maxwell/gm107/dev_mmu.h`).

The regression fixture pins golden values for that encoder so accidental changes
fail offline:

- `tests/oracles/maxwell_mmu_v1.json` — pinned vector fixture (schema
  `nvdriver.maxwell_mmu_v1_regression_fixture.v1`), covering index-bit geometry
  (GM20x 64 KiB big page / GM10x 128 KiB big page), PDE cases, PTE cases
  (Video/SystemCoherent/Peer, RO/RW/RWAtomic, cached/volatile), and special
  entries (`sked_reflected`, unmapped 4K/64K/128K, poisoned).
- `src/nvidia/tests/maxwell_mmu_v1_oracle.rs` — Rust integration test asserting
  `nv_rs_core::uvm::mmu_v1` matches the pinned vectors.
- `tests/offline/test_maxwell_mmu_v1_fixture.py` — offline schema/consistency
  check for the JSON fixture.

Provenance/status: this is a **pinned regression fixture** derived from the
in-tree exact implementation at base commit `ac1dd0bbb...` (master). It is
**not** a C-compiled oracle against the original 580.178.04 UVM source because
that source was not available on the generating host. If the original
`uvm_maxwell_mmu.c` / `dev_mmu.h` source becomes available, a C-oracle generator
(following the `tools/generate_gpfifo_oracle.py` pattern) should replace/confirm
these vectors.

Scope/ownership: this fixture does not implement Maxwell UVM PDB/VA-space
behavior and does not overlap with #1623/#1633 implementation ownership; it only
pins existing MMU v1 encoder behavior.
