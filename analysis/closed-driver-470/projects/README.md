# Ghidra project and oracle artifacts

The `projects/` directory holds the analysed Ghidra project for the 470 module.
It is a **build product**, not source: it is several hundred megabytes and is
excluded from version control.

```gitignore
analysis/closed-driver-470/projects/
analysis/closed-driver-470/nvidia.ko
```

## Creating the project

```sh
export GHIDRA_INSTALL_DIR=/mnt/build/ghidraStuff/ghidra_12.2_PUBLIC
export JAVA_HOME=/opt/openjdk-bin-21.0.8_p9

analyzeHeadless analysis/closed-driver-470/projects/kepler470 kepler470 \
    -import analysis/closed-driver-470/nvidia.ko \
    -analysisTimeoutPerFile 1800
```

Ghidra **12.2 or newer** is required. REA's Ghidra provider rejects 12.1.x
(`unsupported_version`), and the project's `opencode.json` sets
`GHIDRA_INSTALL_DIR` for that reason.

## Querying it

```sh
python3 analysis/closed-driver-470/tools/kepler_rea.py \
    --project analysis/closed-driver-470/projects/kepler470
```

This runs the three scripts in `scripts/` and writes the stripped output to
`evidence/`:

| Script | Evidence |
|---|---|
| `KeplerProbe.java` | the 470 module's symbol-naming scheme, and every symbol naming a Kepler generation |
| `KeplerHalSurface.java` | the complete Kepler HAL surface, per generation and per subsystem |
| `KeplerArchMap.java` | the architecture families the 470 module names, the RM-class construct entry points, and candidate HAL slot tables |

## The oracle itself

`nvidia.ko` is a proprietary NVIDIA artifact and is not committed. Fetch it with:

```sh
zstd -dc /lib/modules/$(uname -r)/updates/dkms/nvidia.ko.zst > nvidia.ko
sha256sum nvidia.ko
```

Expected for 470.256.02:

```
4cb77d9dfb3ce96d9d134bce21fe33007e636c5fae96a13e2d1e12f5d7ba20ac  nvidia.ko
```

## Why the 470 module and not a Windows build

The Linux 470 module is the same code lineage the project already analyses (the
580 `nv-kernel.o_binary`), so the RM class objects, the HAL body naming and the
register conventions all match the tooling. The Windows 475 driver would give
the same algorithms behind a different object model, for no benefit.

## Ghidra API notes

This Ghidra build's `MemoryBlock` has no `isReadOnly()` or `getPermissions()`;
use `isWrite()` (true when writable) and invert it. `Memory.getBlocks()`
returns an array, not an iterator.
