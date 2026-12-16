# Opt-in startup provenance capture (epic #1034)

This diagnostic is default-off. It does not change the admission, fallback,
DMA ownership, firmware validation or startup policy. On an authorized
isolated test GPU, enable the read-only module parameter
`firmware_provenance=1` when loading the test module using the existing
bring-up procedure. Do not rebind a working display GPU for this test.

Version 2 of the existing split-RM loader associates observations with a module-lifetime
attempt ID and the existing suspend/DMA generation. After a main GSP-RM
container or the GMC auxiliary ucodes container has staged successfully,
and before its original firmware handle is released, the kernel hashes the
loader-owned container using the Linux crypto API. Missing crypto support,
allocation failure or hash failure emits a digest_error record; it does not
change the loader result. The observed SHA-256 identifies the original
container bytes, not transformed DMA data or all firmware inputs. This is
not an attestation of signature validation or successful firmware execution.

After GSP boot and static-info/PCI discovery, the driver logs its already
read chip/product/subsystem, revision and interface-mode facts, all three
engine capability words, memory/heap and BAR sizes, and available PMA/VA
facts. It performs no additional MMIO reads. Zero can mean unavailable for
some legacy facts (e.g. PMA total). These observations are not a complete
topology, board-limit or ABI digest. They omit fuses/runlist details, actual power and thermal limits and other sources
that need separate evidence and review. No hardware manifest is activated
from these records.

Retain the raw kernel log for a single module lifetime, including the begin
records. Run:

```sh
python3 tools/parse_startup_provenance.py captured-kernel.log > observations.json
```

The parser correlates device BDF and attempt, validates required staged roles
and fact fields, preserves digest failures and missing data, and refuses
duplicates/ambiguous or malformed records with the identifiable nvidia_rs provenance v1/v2 marker. Lines lacking that marker cannot be identified as provenance; a truncated or omitted log is not proof of completeness. The input hash identifies the
capture; it does not authenticate it. A complete capture means only that
this diagnostic's defined observation set was collected. It does not imply
successful full startup, real hardware qualification, verified ABI/board
limits or authorization to switch to generated provider selection.

Attempt IDs come from a module-wide atomic counter. In both versions, the
parser rejects reuse of an ID even on a different PCI device in one capture.
Interleaved observations with distinct IDs remain valid; numeric begin order
is not required. Keep separate module lifetimes in separate captures.

## Version 2 auxiliary observations

The attempt begins before the existing initialization step. The capture records
the already-prepared bootloader input (bundled image or external container),
external booter inputs before handle release, and the final bundled load/unload
pair after release fallback is settled. On non-FMC paths it also hashes the
existing VBIOS copy (including its normalized padding), not a new ROM read.
An explicit required-role mask records the existing FMC/non-FMC path selection.
The parser requires role 0 (bootloader) for FMC and all four roles (bootloader,
load/unload booters, copied VBIOS) otherwise; missing hashes and inconsistent
roles are incomplete. Version 1 logs remain parseable but cannot supply these
additional observations. These are input fingerprints, not hashes of patched
DMA images, all FWSEC inputs, or an authenticated ABI/board-limit scope.
