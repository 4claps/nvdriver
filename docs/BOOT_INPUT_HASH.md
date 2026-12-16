# Owned CPU input digest and BAR-plan opt-in

`nv_rs_boot_input_sha256(const void *buffer, size_t bytes, u8 out[32])`
hashes an already-owned immutable CPU buffer synchronously. The caller must
keep the input alive and unchanged through return and provide a valid writable
32-byte output. It does not acquire a firmware handle, map device memory or
validate arbitrary pointer ranges.

The wrapper rejects null input/output, zero length and lengths above 64 MiB
with `-EINVAL`, before checking context. It reuses
`nv_rs_clock_store_process_context` (`!in_interrupt() && !irqs_disabled() &&
!in_atomic()`); a refused context returns `-EWOULDBLOCK` before crypto work.
Callers must also obey their normal sleeping/lock constraints.

The existing private `provenance_hash` remains the only hashing implementation.
It uses the kernel crypto shash API for SHA-256. Crypto unavailable at build
time returns `-EOPNOTSUPP`; transform allocation/lookup errors are propagated;
descriptor allocation failure returns `-ENOMEM`; digest errors are propagated.
Allocated descriptors/transforms are freed on their existing paths.

The wrapper computes into a private 32-byte scratch buffer and copies all 32
bytes to the output only on success. Every error leaves the caller's output
unchanged, including an error after crypto has partially written its scratch
output. This does not authenticate the input or prove signature validity,
firmware admission, final DMA contents or physical operation.

`preserve_tu106_bar1` is a new static boolean module option, default off with
permissions `0444`. `nv_rs_preserve_tu106_bar1()` reads that policy. The option
alone does not activate a ROM Plan: no startup caller is added here. Future
callers must still enforce their exact target/profile, immutable ROM/firmware
digests, input ownership, typed transport and final admission requirements.

Existing diagnostic provenance calls and logging remain unchanged. Their
hash/error logs remain observations, not admission decisions. Existing module
and software EDU build lists already include `gpu_owner` and `clock_store_adapter`
and their headers; no new Rust export root or guest staging change is needed.

## Focused fixture and dependencies

`tools/test_boot_input_hash.py` extracts the actual option/getter, private
helper and public wrapper into the original ordinary-RAM C fixture. It shares
T19's `test_bar_resources.function` parser, extended only to recognize an
optional `static` prefix on `int` functions. Existing public function extraction
remains byte-for-byte unchanged; the production hash wrapper does not depend
on BAR collection.

The fixture retains enabled and disabled crypto branches, argument/context
ordering, exact error status, partial-output preservation, allocation/free
accounting, the inclusive 64 MiB limit and the default-off/read-only option
checks. Crypto, allocator and process context are modeled endpoints. They do
not validate hash mathematics, actual kernel crypto availability, kernel
locking or firmware/hardware behavior.

Focused commands:

```sh
python3 tools/test_boot_input_hash.py
python3 tools/test_bar_resources.py --output-dir target/t20-bar-resources
```

The new hash tool is standalone; existing test-group scripts are unchanged.
Before publication, run the focused checks and the repository's required
module/code-generation and software EDU gates. Review the option's default,
permissions and caller wiring explicitly: the parity ledger is not a complete
module-option inventory.
