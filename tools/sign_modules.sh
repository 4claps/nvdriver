#!/usr/bin/env sh
# Sign built nvidia_rs kernel modules for UEFI Secure Boot using an enrolled MOK key.
#
# Usage:
#   sudo sh tools/sign_modules.sh
#   sudo sh tools/sign_modules.sh kernel-open/nvidia_rs.ko ...
#   sudo MOK_KEY=/path/to/MOK.priv MOK_CERT=/path/to/MOK.der sh tools/sign_modules.sh
#
# NV_RS_SIGN_OPTIONAL=1 (set by nv_rs_sign_modules in tools/desktop_release.sh only for NV_RS_ALLOW_UNSIGNED=1 on a
# kernel that loads unsigned modules): without sign-file or a signing key the modules stay unsigned and this exits 0.
set -eu

skip_unsigned() {
    if [ "${NV_RS_SIGN_OPTIONAL:-0}" = 1 ]; then
        echo "note: $1; modules left unsigned (NV_RS_ALLOW_UNSIGNED=1; loading taints the kernel: E)" >&2
        exit 0
    fi
    echo "error: $1" >&2
    exit 1
}

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
KVER=${KVER:-$(uname -r)}
if [ -z "${SIGN_FILE:-}" ]; then
    SIGN_FILE="${KERNEL_OUTPUT:-/lib/modules/$KVER/build}/scripts/sign-file"
    if [ ! -x "$SIGN_FILE" ] && [ -x "/usr/src/linux-headers-$KVER/scripts/sign-file" ]; then
        SIGN_FILE="/usr/src/linux-headers-$KVER/scripts/sign-file"
    fi
fi
HASH_ALGO=${HASH_ALGO:-sha256}

if [ ! -x "$SIGN_FILE" ]; then
    skip_unsigned "sign-file not found or not executable: $SIGN_FILE"
fi

# Auto-detect standard Ubuntu MOK locations unless explicitly overridden.
if [ -z "${MOK_KEY:-}" ] && [ -z "${MOK_CERT:-}" ]; then
    if [ -r /var/lib/shim-signed/mok/MOK.priv ] && [ -r /var/lib/shim-signed/mok/MOK.der ]; then
        MOK_KEY=/var/lib/shim-signed/mok/MOK.priv
        MOK_CERT=/var/lib/shim-signed/mok/MOK.der
    elif [ -r /var/lib/dkms/mok.key ] && [ -r /var/lib/dkms/mok.pub ]; then
        MOK_KEY=/var/lib/dkms/mok.key
        MOK_CERT=/var/lib/dkms/mok.pub
    else
        skip_unsigned "could not find readable MOK key/cert (set MOK_KEY and MOK_CERT, or run with sudo)"
    fi
elif [ -z "${MOK_KEY:-}" ] || [ -z "${MOK_CERT:-}" ]; then
    echo "error: set both MOK_KEY and MOK_CERT to override the signing identity" >&2
    exit 1
fi

if [ ! -r "$MOK_KEY" ] || [ ! -r "$MOK_CERT" ]; then
    echo "error: MOK_KEY ($MOK_KEY) or MOK_CERT ($MOK_CERT) is not readable (try running with sudo)" >&2
    exit 1
fi

if command -v mokutil >/dev/null 2>&1; then
    mokutil --test-key "$MOK_CERT" 2>&1 || true
fi

if [ "$#" -eq 0 ]; then
    for candidate in \
        "$ROOT/kernel-open/nvidia_rs.ko" \
        "$ROOT/kernel-open/nvidia_rs_modeset.ko" \
        "$ROOT/kernel-open/nvidia_rs_drm.ko" \
        "$ROOT/kernel-open/nvidia_rs_peermem.ko" \
        "$ROOT/kernel-open/modeset_bridge/nvidia_rs_modeset_bridge.ko" \
        "$ROOT/kernel-open/uvm_bridge/nvidia_rs_uvm_bridge.ko"
    do
        if [ -f "$candidate" ]; then
            set -- "$@" "$candidate"
        fi
    done
fi

if [ "$#" -eq 0 ]; then
    echo "error: no .ko modules found to sign (run 'make modules && make modeset-bridge' first)" >&2
    exit 1
fi

signed=0
for mod do
    if [ ! -f "$mod" ]; then
        echo "error: module not found: $mod" >&2
        exit 1
    fi
    "$SIGN_FILE" "$HASH_ALGO" "$MOK_KEY" "$MOK_CERT" "$mod"
    signer=$(modinfo -F signer "$mod" 2>/dev/null || echo "unknown")
    sig_id=$(modinfo -F sig_id "$mod" 2>/dev/null || echo "unknown")
    echo "signed: $mod (sig_id=$sig_id, signer=$signer)"
    signed=$((signed + 1))
done

echo "done: signed $signed module(s) with $MOK_CERT"
