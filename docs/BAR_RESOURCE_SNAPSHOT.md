# Original BAR0 mapping and PCI resource snapshot

These C helpers provide read-only Linux metadata for a caller that already
retains the PCI lease. They do not acquire a reference, freeze the resource
tree, read fresh PCI configuration or establish physical BAR decoding.

## Mapping getter

`nv_rs_pci_open` saves BAR0's physical start beside its existing saved length
immediately before `pci_iomap`. `nv_rs_pci_bar0_info` returns the kernel mapping,
saved physical start and saved extent only when the mapping exists, the device
is not removed/disconnected and current Linux start/length still match.

Invalid arguments return `-EINVAL`; removed devices return `-ENODEV`; missing
mapping or geometry drift returns `-EIO`. Every error leaves all outputs
unchanged. The kernel mapping must not be exposed as a userspace address.
The existing constructor and its ordering are otherwise unchanged: this does
not add an atomic resource snapshot, a post-iomap recheck or protection against
arbitrary concurrent resource mutation/ABA. Callers must retain ownership and
the applicable lifecycle/resource serialization throughout use.

## Collector and cached identity

`nv_rs_ga10x_pci_identity` returns the cached `pci_dev` vendor/device pair after
an argument/removal check. It is not a fresh configuration-space identity read.

`nv_rs_ga10x_bar_resources` collects three logical GPU BARs, two parent windows,
cached PCI identity/location and the original mapping geometry. It uses the
existing `nv_rs_pci_bar_index`: typical 32-bit BAR0/64-bit BAR1 gives resource
indices 0/1/3; 64-bit BAR0/64-bit BAR1 gives 0/2/4. The dynamic helper remains
the single implementation. For BAR1 and BAR3, the actual `resource.parent`
must equal `pci_find_parent_resource` and have ordered bounds; a merely
compatible aperture does not suffice. BAR0 has no new parent requirement.

The getter's geometry must match the collected BAR0, and removal is checked
again at exit. Null device/output/bus or removal returns `-ENODEV`; mapping
getter failure, missing mapping, parent mismatch or geometry mismatch returns
`-EIO`. Once initialization begins, an error can leave a zeroed or partially
filled output. **Only return zero denotes a completed collector call.** Discard
the output as admission input on error; completion alone is not validation.

The C layout uses only `u64` and `u32` fields:

| Type/field | Size or byte offset |
| --- | ---: |
| `nv_rs_bar_range` (`start`, `bus`, `bytes`, `flags`) | 32 |
| `nv_rs_bar_resources` | 192 |
| `bars[3]` | 0 |
| `parents[2]` | 96 |
| `domain`, `bdf`, `identity`, `subsystem` | 160, 164, 168, 172 |
| `mapped_bar0[2]` (physical start, extent) | 176 |

Parent `bus` fields are zero. BAR bus addresses may differ from physical starts.
The layout is separate from `nv_rs_ga10x_pci_info`; no chipset facts or PciInfo
layout change is required by this collector.

## Caller and validation boundary

Future admission callers must combine these facts with fresh raw config/PMC
checks and their own policy, reject incomplete captures, and preserve their
existing failed-startup ownership. This change adds no Rust startup caller,
ReBAR policy, ROM override, config/MMIO write, reset or retirement result.
Generic collector width support does not broaden any board-specific portable
admission policy.

`pci-fixtures.c` includes the actual mapping getter and constructor and checks
rebase/extent drift, missing mapping, unchanged error outputs, restored success
and no MMIO/refcount mutation. `tools/test_bar_resources.py` extracts the actual
collector, identity helper and dynamic index into an ordinary-RAM fixture. It
covers both index layouts, actual-parent mismatch, mapping failure, late removal
and the independent 32/192-byte ABI constants. Linux boundary calls, including
the collector's mapping getter, are modeled there. Neither fixture proves real
locking, hot-remove concurrency, physical decode or DMA retirement.

Focused checks (not executed for this source contribution):

```sh
python3 tools/test_bar_resources.py --output-dir target/t19-bar-resources
sh tools/test_pci_bridge.sh
```

The coordinator must run exact-head module/codegen and software EDU guest gates
as well as required repository checks before publication. Historical checks of
earlier source do not validate this upstream composition.
