#!/usr/bin/env python3
"""Pin an existing audited build to a clean source checkout; no hardware I/O.

The operator attests that the supplied build log and audit belong to that
checkout. This is content integrity, not an independently witnessed build.
"""
import argparse
import hashlib
import json
from evidence_json import loads as load_evidence
from pathlib import Path
import re
import shutil
import subprocess

HEX = re.compile(r"[0-9a-f]{64}\Z")
COMMIT = re.compile(r"[0-9a-f]{40}\Z")
CHECKS = frozenset("""
data_relocation_targets_resolve_to_instructions module_present
no_SIMD_x87_registers no_ARM64_NEON_FP no_ARM64_x18_clobber_under_scs
no_naked_ret_under_rethunk no_bare_indirect_branch_under_retpoline
no_unhardened_sls_return no_Rust_object_calls_to_memcpy_memset_memmove
no_Rust_unwind_sections bounded_fixed_function_stack no_dynamic_RSP_subtraction
no_RSP_redzone_reference endbr64_at_data_relocation_targets protocol_exports_present
no_unresolved_private_or_Rust_runtime_symbols no_unsupported_GOT_relocations
distinct_diagnostic_module_name no_PCI_aliases
""".split())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pinned_path(root, name):
    require(isinstance(name, str) and name and not Path(name).is_absolute(),
            "relative build artifact path required")
    path = (root / name).resolve(strict=True)
    require(path.is_file() and path.is_relative_to(root), "build artifact outside evidence root")
    return path


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def pin(root, name):
    path = pinned_path(root, name)
    return {"path": path.relative_to(root).as_posix(), "sha256": digest(path)}


def checked_path(root, ref):
    require(isinstance(ref.get("sha256"), str) and HEX.fullmatch(ref["sha256"]),
            "build artifact digest required")
    path = pinned_path(root, ref["path"])
    require(digest(path) == ref["sha256"], "build artifact digest mismatch: " + ref["path"])
    return path


def module_metadata(path):
    """Read the actual pinned module's metadata without loading it."""
    tool = shutil.which("modinfo") or shutil.which("modinfo", path="/usr/sbin:/sbin")
    require(tool is not None, "modinfo required for build receipt validation")
    try:
        fields = {field: subprocess.check_output(
            [tool, "-F", field, str(path)], text=True, stderr=subprocess.PIPE,
            timeout=15).strip() for field in ("name", "vermagic", "alias")}
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise ValueError("unable to read module metadata") from exc
    return fields


def validate(receipt, root, commit, module_sha256, kernel):
    require(type(receipt.get("schema")) is int and receipt["schema"] == 1,
            "invalid build receipt schema")
    require(isinstance(commit, str) and COMMIT.fullmatch(commit) and
            receipt.get("candidate_commit") == commit, "build receipt source revision mismatch")
    require(isinstance(receipt.get("source_tree"), str) and COMMIT.fullmatch(receipt["source_tree"]),
            "build receipt source tree required")
    require(receipt.get("source_clean_at_capture") is True and
            receipt.get("operator_attested_build_linkage") is True,
            "clean source and explicit build linkage required")
    require(isinstance(kernel, str) and kernel.strip() and receipt.get("kernel") == kernel,
            "build receipt kernel mismatch")
    artifacts = receipt["artifacts"]
    require(set(artifacts) == {"module", "rust_object", "audit", "build_log", "kernel_config"},
            "incomplete build receipt artifacts")
    paths = {k: checked_path(root, ref) for k, ref in artifacts.items()}
    stats = {key: path.stat() for key, path in paths.items()}
    identities = {(info.st_dev, info.st_ino) for info in stats.values()}
    require(len(identities) == len(paths), "build artifact paths reused")
    require(isinstance(module_sha256, str) and HEX.fullmatch(module_sha256) and
            artifacts["module"]["sha256"] == module_sha256, "build receipt module mismatch")
    for k in ("module", "rust_object", "build_log", "kernel_config"):
        require(stats[k].st_size > 0, "empty build artifact: " + k)
    # The audit JSON itself is pinned and must name both exact binary digests.
    raw = paths["audit"].read_bytes()
    require(hashlib.sha256(raw).hexdigest() == artifacts["audit"]["sha256"],
            "build audit changed while reading")
    audit = load_evidence(raw)
    require(audit.get("passed") is True and audit.get("module_checks_run") is True and
            isinstance(audit.get("checks"), dict) and CHECKS <= audit["checks"].keys() and
            all(v is True for v in audit["checks"].values()), "kernel audit incomplete or failed")
    require(audit.get("module_sha256") == module_sha256 and
            audit.get("object_sha256") == artifacts["rust_object"]["sha256"],
            "kernel audit binary digests mismatch")
    fields = module_metadata(paths["module"])
    require(fields["name"] == "nvidia_rs", "unexpected diagnostic module name")
    words = fields["vermagic"].split()
    require(bool(words) and words[0] == kernel, "module vermagic kernel mismatch")
    require(not any(alias.lower().startswith("pci:") for alias in fields["alias"].splitlines()),
            "diagnostic module advertises PCI aliases")
    require(digest(paths["module"]) == module_sha256, "module changed during metadata read")
    require(receipt.get("activation_allowed") is False, "invalid activation claim")


def capture(repo, root, commit, kernel, artifacts):
    repo, root = repo.resolve(strict=True), root.resolve(strict=True)
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True, timeout=15).strip()
    def source():
        require(git("rev-parse", "--show-toplevel") == str(repo), "checkout root required")
        require(not git("status", "--porcelain", "--untracked-files=normal"), "checkout must be clean")
        return git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
    head, tree = source()
    require(head == commit and COMMIT.fullmatch(commit), "checkout revision mismatch")
    receipt = {"schema": 1, "candidate_commit": commit, "source_tree": tree,
               "source_clean_at_capture": True, "operator_attested_build_linkage": True,
               "kernel": kernel, "artifacts": {k: pin(root, v) for k,v in artifacts.items()},
               "activation_allowed": False,
               "scope": "Content-pinned existing build and audit; operator-attested source linkage, not independent build or physical qualification"}
    validate(receipt, root, commit, receipt["artifacts"]["module"]["sha256"], kernel)
    require(source() == (head,tree), "checkout changed during capture")
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--artifact-dir", type=Path, required=True)
    p.add_argument("--candidate-commit", required=True)
    p.add_argument("--kernel", required=True)
    for k in ("module", "rust-object", "audit", "build-log", "kernel-config"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--attest-build-linkage", action="store_true", required=True)
    args = p.parse_args()
    try:
        names = {k: getattr(args,k) for k in ("module","rust_object","audit","build_log","kernel_config")}
        receipt = capture(args.repo,args.artifact_dir,args.candidate_commit,args.kernel,names)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError) as exc:
        p.error(str(exc))
    print(json.dumps(receipt,indent=2,sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
