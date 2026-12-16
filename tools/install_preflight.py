#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Read-only installation diagnostics; no driver loading, sudo or system writes."""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil

EFI_GLOBAL = "8be4df61-93ca-11d2-aa0d-00e098032b8c"
KERNEL_FLAGS = (
    "CONFIG_MODULES", "CONFIG_CC_IS_CLANG", "CONFIG_MODVERSIONS",
    "CONFIG_MODULE_SIG_FORCE", "CONFIG_X86_KERNEL_IBT", "CONFIG_CFI_CLANG",
    "CONFIG_MITIGATION_RETHUNK", "CONFIG_MITIGATION_RETPOLINE",
    "CONFIG_ARM64_BTI_KERNEL", "CONFIG_ARM64_PTR_AUTH_KERNEL",
    "CONFIG_SHADOW_CALL_STACK",
)
TOOLS = ("make", "rustc", "python3", "modinfo", "cc", "clang",
         "ld", "ld.lld", "nm", "llvm-nm", "objdump", "readelf")


def read_text(path):
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None


def file_state(path):
    try:
        with path.open("rb") as handle:
            handle.read(1)
        return "readable"
    except FileNotFoundError:
        return "missing"
    except PermissionError:
        return "inaccessible"
    except OSError:
        return "unavailable"


def directory_entries(path):
    try:
        return sorted(path.iterdir()), "visible"
    except FileNotFoundError:
        return [], "missing"
    except PermissionError:
        return [], "inaccessible"
    except OSError:
        return [], "unavailable"


def parse_kernel_flags(data):
    config = {}
    invalid = set()
    seen = set()
    for line in data.splitlines():
        if line.startswith("CONFIG_") and "=" in line:
            key, value = line.split("=", 1)
        elif line.startswith("# CONFIG_") and line.endswith(" is not set"):
            key, value = line[2:-11], "n"
        else:
            continue
        if key not in KERNEL_FLAGS:
            continue
        # The reported flags are booleans. Never disclose an arbitrary
        # assignment or silently trust a duplicate definition.
        if key in seen or value not in ("y", "n"):
            invalid.add(key)
            config.pop(key, None)
        elif key not in invalid:
            config[key] = value
        seen.add(key)
    return config, invalid


def kernel_config(output):
    configs = {}
    invalid = set()
    conflicts = set()
    states = {}
    for name in (".config", "include/config/auto.conf"):
        try:
            data = (output / name).read_text(encoding="utf-8")
        except FileNotFoundError:
            states[name] = "missing"
        except PermissionError:
            states[name] = "inaccessible"
        except UnicodeError:
            states[name] = "invalid_encoding"
        except OSError:
            states[name] = "unavailable"
        else:
            configs[name], bad = parse_kernel_flags(data)
            invalid.update(bad)
            states[name] = "parsed"
    source_flags = configs.get(".config", {})
    if not configs:
        return {}, None, [], [], states, "unverified", source_flags
    source = next(iter(configs))
    config = dict(configs[source])
    if len(configs) == 2:
        desired, prepared = configs[".config"], configs["include/config/auto.conf"]
        for flag in KERNEL_FLAGS:
            if flag in invalid:
                continue
            # auto.conf omits disabled boolean flags. Treat a missing enabled
            # flag as a mismatch, not evidence that the kernel supports it.
            if ((flag in desired and flag in prepared and desired[flag] != prepared[flag])
                    or (desired.get(flag) == "y" and flag not in prepared)
                    or (prepared.get(flag) == "y" and flag not in desired)):
                conflicts.add(flag)
    for flag in invalid | conflicts:
        config.pop(flag, None)
    basis = "compared" if len(configs) == 2 else (
        "prepared_only" if source == "include/config/auto.conf" else "source_only")
    # A source file may describe desired settings, not the prepared headers.
    # An unreadable/undecodable prepared file cannot confirm a source value.
    if basis == "source_only" and states["include/config/auto.conf"] != "missing":
        config = {}
    return config, source, sorted(invalid), sorted(conflicts), states, basis, source_flags

def secure_boot(sys_root):
    path = sys_root / "firmware/efi/efivars" / f"SecureBoot-{EFI_GLOBAL}"
    try:
        data = path.read_bytes()
    except OSError:
        return {"state": "unknown", "source": "EFI variable not readable"}
    # Linux efivarfs prefixes the value with four bytes of attributes.
    if len(data) == 5 and data[4] in (0, 1):
        return {"state": "enabled" if data[4] else "disabled",
                "source": "EFI SecureBoot variable"}
    return {"state": "unknown", "source": "unexpected EFI variable format"}


def pci_devices(sys_root):
    entries, visibility = directory_entries(sys_root / "bus/pci/devices")
    devices = []
    unidentified = []
    for entry in entries:
        if not re.fullmatch(r"[0-9a-fA-F]{4,}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", entry.name):
            continue
        vendor = read_text(entry / "vendor")
        if vendor is None:
            unidentified.append(entry.name)
            continue
        if vendor != "0x10de":
            continue
        try:
            driver = (entry / "driver").readlink().name
        except FileNotFoundError:
            driver = "unbound"
        except OSError:
            driver = "unknown"
        pci_class = read_text(entry / "class")
        devices.append({
            "bdf": entry.name, "device": read_text(entry / "device"),
            "class": pci_class, "driver": driver,
            "display_or_accelerator": (pci_class.startswith(("0x03", "0x12"))
                                       if pci_class is not None else None),
            "boot_vga": read_text(entry / "boot_vga"),
        })
    return {"visibility": visibility, "nvidia_functions": devices,
            "unidentified_functions": unidentified,
            "identification_complete": visibility == "visible" and not unidentified}


def firmware_inventory(firmware_root, release):
    found = []
    visibility = {}
    suffix = re.compile(r"\.(?:bin|fw)(?:\.(?:xz|zst|gz))?$")

    def record(entry):
        if suffix.search(entry.name):
            found.append({
                "file": entry.relative_to(firmware_root).as_posix(),
                "state": file_state(entry),
            })

    # Kernel and desktop installer search these roots in this order. Reject
    # path components that could escape the supplied firmware directory.
    roots = [firmware_root / "updates", firmware_root]
    if release and release not in (".", "..", "updates") and Path(release).name == release:
        roots = [firmware_root / "updates" / release, roots[0],
                 firmware_root / release, roots[1]]
    for root in roots:
        for family in ("nvidia", "nvidia-rs", "nvdriver"):
            versions, state = directory_entries(root / family)
            visibility[(root / family).relative_to(firmware_root).as_posix()] = state
            for version in versions:
                # Regular metadata files are not firmware directories. If the
                # type cannot be determined, retain the directory visibility probe.
                try:
                    if version.is_file():
                        if family == "nvidia-rs" or version.name.startswith(("gsp_", "gsp-")):
                            record(version)
                        continue
                except OSError:
                    pass
                entries, state = directory_entries(version)
                visibility[version.relative_to(firmware_root).as_posix()] = state
                for entry in entries:
                    if family == "nvidia" and entry.name in ("gsp", "sec2"):
                        # linux-firmware chipset layout, e.g.
                        # nvidia/ga102/gsp/gsp-535.113.01.bin. Also inventory
                        # the boot microcode emitted by extract_gsp_boot_ucode.py.
                        gsp_entries, state = directory_entries(entry)
                        visibility[entry.relative_to(firmware_root).as_posix()] = state
                        for firmware in gsp_entries:
                            if firmware.name.startswith((
                                "gsp-", "gsp_", "bootloader-", "booter_load-",
                                "booter_unload-", "scrubber-", "fmc-",
                            )):
                                record(firmware)
                    elif family == "nvidia-rs" or entry.name.startswith(("gsp_", "gsp-")):
                        record(entry)
    return {"visibility": visibility, "files": found,
            "note": "Inventory only; firmware ABI and per-GPU compatibility are not verified."}


def cargo_command_available(name):
    try:
        fallback = Path.home() / ".cargo/bin" / name
        return fallback.is_file() and os.access(fallback, os.X_OK)
    except (OSError, RuntimeError):
        return False


def rust_fallback_available():
    return cargo_command_available("rustc")


def rust_override_state():
    """Inspect command presence only; never evaluate shell or Make expressions."""
    override = os.environ.get("RUSTC")
    if override is None:
        return "unset"
    if not override.strip():
        return "invalid"
    # Current Makefile quotes RUSTC as a single executable pathname.
    # Never execute it; defer Make expansions and shell-sensitive syntax.
    if re.search(r"[$`;&|<>*?~(){}\[\]\n\r]", override):
        return "unverified"
    try:
        return "present" if shutil.which(override) else "invalid"
    except (OSError, ValueError):
        return "unverified"


def select_kernel_output(release, explicit=None, environ=None):
    """Mirror utils.mk: ?= preserves empty values; if/or skip empty values."""
    env = os.environ if environ is None else environ
    if explicit is not None:
        selected = explicit
    elif "KERNEL_OUTPUT" in env:
        selected = env["KERNEL_OUTPUT"]
    elif env.get("SYSOUT"):
        selected = env["SYSOUT"]
    elif "KERNEL_SOURCES" in env:
        selected = env["KERNEL_SOURCES"]
    else:
        selected = env.get("KDIR") or env.get("SYSSRC") or f"/lib/modules/{release}/build"
    return Path(selected) if selected else None


def collect(release, output, sys_root=Path("/sys"),
            firmware_root=Path("/lib/firmware"), which=shutil.which):
    files = {name: (file_state(output / name) if output is not None else "unverified") for name in (
        "Makefile", ".config", "include/config/auto.conf",
        "include/generated/autoconf.h", "include/config/kernel.release", "Module.symvers",
    )}
    config, config_source, invalid_flags, conflicting_flags, config_states, flag_basis, source_flags = kernel_config(output) if output is not None else ({}, None, [], [], {}, "unverified", {})
    configured_release = read_text(output / "include/config/kernel.release") if output is not None else None
    tools = {name: bool(which(name)) for name in TOOLS}
    # Match the project's build/inspection fallbacks without executing tools.
    fallback_tools = {
        "rustc": rust_fallback_available(),
        "modinfo": bool(shutil.which("modinfo", path="/usr/sbin:/sbin")),
    }
    rust_state = rust_override_state()
    overrides = {"rustc": rust_state == "present"}
    missing = []
    warnings = []
    for name, state in config_states.items():
        if state not in ("parsed", "missing"):
            warnings.append(f"Kernel configuration {name}: {state}; unverified")
    if flag_basis == "source_only":
        warnings.append("Source configuration only; prepared kernel flags unverified")
    for flag in conflicting_flags:
        warnings.append(f"Kernel flag {flag} differs between source and prepared configuration; unverified")
    for flag in invalid_flags:
        warnings.append(f"Kernel flag {flag} malformed or duplicated; unverified")
    if output is None:
        missing.append("Selected kernel output is explicitly empty")
    else:
        for name in ("Makefile", "include/config/auto.conf", "include/generated/autoconf.h"):
            if files[name] != "readable":
                missing.append(f"Kernel build file {name}: {files[name]}")
    if configured_release is not None and configured_release != release:
        missing.append("Prepared kernel release differs from requested release")
    if config.get("CONFIG_MODULES") == "n":
        missing.append("Target kernel explicitly has CONFIG_MODULES disabled")
    if config.get("CONFIG_MODVERSIONS") == "y" and files["Module.symvers"] != "readable":
        missing.append("CONFIG_MODVERSIONS enabled but Module.symvers is not readable")
    elif files["Module.symvers"] != "readable":
        warnings.append("Module.symvers not readable; verify external-module symbol availability")
    if config_source is None:
        warnings.append("Kernel configuration not readable; mitigation/compiler detection unverified")
    for name in ("make", "modinfo"):
        if not (tools[name] or fallback_tools.get(name, False)):
            missing.append(f"Required build/inspection command not found: {name}")
    # GNU make's RUSTC ?= preserves an explicitly defined value, even
    # an empty one. A usable default cannot repair an invalid override.
    if "RUSTC" in os.environ:
        if rust_state == "invalid":
            missing.append("Configured RUSTC override is not an executable command")
        elif rust_state == "unverified":
            warnings.append("Configured RUSTC override requires manual command validation")
    elif not (tools["rustc"] or fallback_tools["rustc"]):
        # utils.mk tries rustup before looking for a standalone compiler.
        # Its presence is not proof of a configured toolchain; never invoke it.
        if which("rustup") or cargo_command_available("rustup"):
            warnings.append("rustc availability unverified; rustup may resolve the compiler")
        else:
            missing.append("Required build/inspection command not found: rustc")
    if config.get("CONFIG_CC_IS_CLANG") == "y" and not tools["clang"]:
        warnings.append("Target kernel uses Clang; ensure LLVM toolchain or explicit compiler overrides")
    sb = secure_boot(sys_root)
    if sb["state"] == "enabled":
        warnings.append("Secure Boot enabled; verify signing key and enrollment before installation")
    elif sb["state"] == "unknown":
        warnings.append("Secure Boot state unknown; check before loading modules")
    if config.get("CONFIG_MODULE_SIG_FORCE") == "y":
        warnings.append("Target kernel enforces module signatures")
    pci = pci_devices(sys_root)
    if any(d["driver"] == "nvidia" for d in pci["nvidia_functions"]):
        warnings.append("Stock NVIDIA owns PCI functions; assess active desktop/workloads before replacement")
    if not pci["identification_complete"]:
        warnings.append("PCI enumeration incomplete; GPU ownership unverified")
    firmware = firmware_inventory(firmware_root, release)
    if any(state in ("inaccessible", "unavailable")
           for state in firmware["visibility"].values()):
        warnings.append("Firmware inventory incomplete; some directories could not be read")
    return {
        "schema": 1, "running_kernel": platform.release(), "target_kernel": release,
        "host_architecture": platform.machine(),
        "kernel_build": {"files": files, "configured_release": configured_release,
                         "config_source": config_source, "invalid_flags": invalid_flags, "conflicting_flags": conflicting_flags,
                         "config_states": config_states, "flag_basis": flag_basis,
                         "source_flags": {flag: source_flags.get(flag) for flag in KERNEL_FLAGS},
                         "flags": {flag: config.get(flag) for flag in KERNEL_FLAGS}},
        "commands_on_path": tools, "command_fallbacks": fallback_tools,
        "command_overrides": overrides,
        "rustc_override_configured": "RUSTC" in os.environ,
        "rustc_override_state": rust_state,
        "secure_boot": sb,
        "runtime_lockdown": read_text(sys_root / "kernel/security/lockdown"),
        "runtime_signature_enforcement": read_text(sys_root / "module/module/parameters/sig_enforce"),
        "pci": pci, "firmware": firmware,
        "observed_build_blockers": missing, "warnings": warnings,
        "scope": "Advisory checks only; no build, module load, GPU operations or compatibility verdict. Command presence is not toolchain validation.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-release", default=os.environ.get("KERNEL_UNAME", platform.release()))
    parser.add_argument("--kernel-output",
                        help="Prepared kernel build tree; defaults to Makefile-style environment or /lib/modules/<release>/build")
    args = parser.parse_args(argv)
    output = select_kernel_output(args.kernel_release, args.kernel_output)
    print(json.dumps(collect(args.kernel_release, output), indent=2))


if __name__ == "__main__":
    main()
