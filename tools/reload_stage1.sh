#!/usr/bin/env bash
# Safely reload Stage 1 live desktop stack:
#   nvidia_rs.ko + nvidia_rs_modeset_bridge.ko + stock nvidia-modeset.ko + stock nvidia-drm.ko
# for the installed driver release (tools/desktop_release.sh: 580.x or 615.71.09; NV_RS_DRIVER_VERSION
# overrides). For 615.71.09 build the bridge with `make modeset-bridge NV_RS_MODESET_RELEASE=615.71.09`.
# Run from an SSH session (stopping the display manager ends any active graphical session): gdm3 under systemd,
# the enabled display manager service under runit (tools/desktop_release.sh, nv_rs_dm_service).
# The replacements must be signed with a MOK key (MOK_KEY/MOK_CERT or the usual locations, tools/sign_modules.sh).
# On a machine without Secure Boot, module.sig_enforce or lockdown, NV_RS_ALLOW_UNSIGNED=1 accepts unsigned modules,
# unless a published boot entry that loads the installed modules enforces signatures on its command line.
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "error: run with sudo: sudo bash $0" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KVER="$(uname -r)"
MOD_DIR="/lib/modules/${KVER}/updates/nvidia-rs"
PCI_BDF="${NV_RS_PCI_TARGET:-0000:01:00.0}"
# shellcheck source=tools/desktop_release.sh
. "${REPO_ROOT}/tools/desktop_release.sh"
nv_rs_desktop_lock || exit 1
nv_rs_desktop_release "${KVER}"
if [ "${NV_RS_FORM}" = 580 ]; then
    STOCK_MODESET="$(nv_rs_stock_580_pair_ko "${KVER}" nvidia-modeset)"
    STOCK_DRM="$(nv_rs_stock_580_pair_ko "${KVER}" nvidia-drm)"
    STOCK_MODESET_DIR="$(basename -- "$(dirname -- "${STOCK_MODESET}")")"
    STOCK_DRM_DIR="$(basename -- "$(dirname -- "${STOCK_DRM}")")"
    # the dependencies are read from the canonical files this reload loads
    DEPS_MODESET="${STOCK_MODESET}"
    DEPS_DRM="${STOCK_DRM}"
else
    # Loaded by path (insmod; modprobe would pull in the stock nvidia.ko through `depends: video,nvidia`).
    # Refuse before any teardown unless both are this release.
    DRIVER_VER="${NV_RS_RELEASE}"
    STOCK_MODESET="$(nv_rs_stock_ko "${KVER}" nvidia-modeset)" || STOCK_MODESET=""
    STOCK_DRM="$(nv_rs_stock_ko "${KVER}" nvidia-drm)" || STOCK_DRM=""
fi
# Everything this reload checks, signs, installs and loads is a private copy made here, before any check: the desktop
# lock keeps the other desktop scripts out, not the package manager or a build, and a file replaced or removed after
# this point must change neither what was checked nor what is installed, loaded or restored. nvidia_rs.ko and the
# bridge come from the repository build when present (they replace the installed ones), else from the installed ones.
STAGE="$(mktemp -d /run/nvidia-rs-reload.XXXXXX)"
trap 'rm -rf -- "${STAGE}"' EXIT
stage_module() { # stage_module SRC: prints the private copy's path; fails when SRC is missing or cannot be copied
    if [ -z "$1" ] || [ ! -f "$1" ] || ! cp -- "$1" "${STAGE}/$(basename -- "$1")"; then
        echo "error: cannot copy ${1:-a required module}; nothing was replaced or torn down" >&2
        return 1
    fi
    printf '%s\n' "${STAGE}/$(basename -- "$1")"
}
repo_or_installed() { # repo_or_installed REPO_PATH NAME
    if [ -f "$1" ]; then printf '%s\n' "$1"; else printf '%s\n' "${MOD_DIR}/$2"; fi
}
RS_KO="$(stage_module "$(repo_or_installed "${REPO_ROOT}/kernel-open/nvidia_rs.ko" nvidia_rs.ko)")" || exit 1
BRIDGE_KO="$(stage_module "$(repo_or_installed "${REPO_ROOT}/kernel-open/modeset_bridge/nvidia_rs_modeset_bridge.ko" \
    nvidia_rs_modeset_bridge.ko)")" || exit 1
STOCK_MODESET="$(stage_module "${STOCK_MODESET}")" || exit 1
STOCK_DRM="$(stage_module "${STOCK_DRM}")" || exit 1
# the stock modules' dependencies are read from the copies this reload loads
DEPS_MODESET="${STOCK_MODESET}"
DEPS_DRM="${STOCK_DRM}"
if [ "${NV_RS_FORM}" = 580 ]; then
    # Derive and validate the 580 release from the staged private copies so a concurrent package
    # update or mismatched NV_RS_DRIVER_VERSION override cannot separate the checked release from
    # the bytes loaded below.
    if [ "${STOCK_MODESET_DIR}" != "${STOCK_DRM_DIR}" ]; then
        echo "error: stock nvidia-modeset (kernel/${STOCK_MODESET_DIR}) and nvidia-drm" \
            "(kernel/${STOCK_DRM_DIR}) come from different trees; refusing to mix releases." >&2
        exit 1
    fi
    STOCK_MODESET_VER="$(modinfo -F version "${STOCK_MODESET}" 2>/dev/null || true)"
    STOCK_DRM_VER="$(modinfo -F version "${STOCK_DRM}" 2>/dev/null || true)"
    DRIVER_VER="${NV_RS_DRIVER_VERSION:-${STOCK_MODESET_VER:-580.178.04}}"
    if [ -n "${STOCK_MODESET_VER}" ] && [ "${STOCK_MODESET_VER}" != "${DRIVER_VER}" ]; then
        echo "error: staged stock nvidia-modeset (${STOCK_MODESET_VER}) does not match selected" \
            "release ${DRIVER_VER}; refusing to tear down the running desktop." >&2
        exit 1
    fi
    if [ -n "${STOCK_DRM_VER}" ] && [ "${STOCK_DRM_VER}" != "${DRIVER_VER}" ]; then
        echo "error: staged stock nvidia-drm (${STOCK_DRM_VER}) does not match selected" \
            "release ${DRIVER_VER}; refusing to tear down the running desktop." >&2
        exit 1
    fi
fi
if [ "${NV_RS_FORM}" = 615 ]; then
    # The stock modules and the bridge (its NV_RS_MODESET_RELEASE as MODULE_VERSION) must be this release; checked on
    # the copies, which are the bytes installed and loaded below.
    for ko in "${STOCK_MODESET}" "${STOCK_DRM}"; do
        nv_rs_check_release "${ko}" "${DRIVER_VER}" || exit 1
    done
    if ! nv_rs_check_release "${BRIDGE_KO}" "${DRIVER_VER}"; then
        echo "       rebuild the bridge: make modeset-bridge NV_RS_MODESET_RELEASE=${DRIVER_VER}" >&2
        exit 1
    fi
fi
# A failed teardown restores the removed modules from the files this reload installs, so the running stack must be
# the same release. Refuse before anything is replaced when it is not (a driver update since the stack was loaded):
# boot the Stage 1 entry instead. A running Stage 2 (nvidia_rs_modeset, 580 only) has no stock nvidia_modeset
# version to compare: it needs a 580 reload and its own modules still installed, which a 615 install withdraws.
if [ -d /sys/module/nvidia_rs_modeset ] || [ -d /sys/module/nvidia_rs_drm ]; then
    if [ "${NV_RS_FORM}" != 580 ] || [ ! -f "${MOD_DIR}/nvidia_rs_modeset.ko" ] || [ ! -f "${MOD_DIR}/nvidia_rs_drm.ko" ]; then
        echo "error: Stage 2 (nvidia_rs_modeset) is running and this reload (${DRIVER_VER}) could not restore it" \
            "after a failed teardown. Boot the Stage 1 entry instead." >&2
        exit 1
    fi
fi
if [ -r /sys/module/nvidia_modeset/version ]; then
    RUNNING_VER="$(cat /sys/module/nvidia_modeset/version)"
    if [ "${RUNNING_VER}" != "${DRIVER_VER}" ]; then
        echo "error: the running nvidia-modeset is ${RUNNING_VER}, this reload loads ${DRIVER_VER}; a failed" \
            "teardown could not restore the running stack. Boot the Stage 1 entry instead." >&2
        exit 1
    fi
fi
# This reload replaces nvidia_rs.ko and the bridge that the installed boot hook loads at the next Stage 1 boot. Refuse
# before anything is replaced when the hook is for another release: the hook would refuse the replaced bridge.
if nv_rs_hook_differs "${NV_RS_FORM}" "${DRIVER_VER}"; then
    echo "error: the installed boot hook (${NV_RS_BOOT_HOOK}) loads form ${HOOK_FORM} ${HOOK_VER}; this reload" \
        "(${DRIVER_VER}) would replace the modules it uses. Run install_desktop_boot.sh for ${DRIVER_VER} first," \
        "or select the hook's release with NV_RS_DRIVER_VERSION." >&2
    exit 1
fi
if [ "${NV_RS_FORM}" = 580 ]; then
    for stock_dir in "${STOCK_MODESET_DIR}" "${STOCK_DRM_DIR}"; do
        if nv_rs_hook_missing_580_dir "${stock_dir}"; then
            echo "error: the installed boot hook (${NV_RS_BOOT_HOOK}) does not resolve stock modules under" \
                "kernel/${stock_dir}; run install_desktop_boot.sh first so Stage 1 boot can load them." >&2
            exit 1
        fi
    done
    if [ "${STOCK_MODESET_DIR}" != "nvidia-580-open" ] && \
       [ "${NV_RS_ALLOW_MISSING_FW:-0}" != "1" ]; then
        GSP_RC=0
        nv_rs_gsp_image_present "${KVER}" "${DRIVER_VER}" "${PCI_BDF}" || GSP_RC=$?
        if [ "${GSP_RC}" -eq 2 ]; then
            echo "error: GSP-RM ${DRIVER_VER} firmware for ${PCI_BDF} is compressed and kernel ${KVER}" \
                "decompression support is unknown; refusing to tear down the running desktop" \
                "(set NV_RS_FW_COMPRESSION or NV_RS_ALLOW_MISSING_FW=1 to override)." >&2
            exit 1
        elif [ "${GSP_RC}" -ne 0 ]; then
            echo "error: GSP-RM ${DRIVER_VER} firmware not found for ${PCI_BDF} (needed by Stage 1 under" \
                "kernel/${STOCK_MODESET_DIR}); refusing to tear down the running desktop" \
                "(set NV_RS_ALLOW_MISSING_FW=1 to override)." >&2
            exit 1
        fi
    fi
fi
read -r -a RELEASE_ARGS <<< "$(nv_rs_release_args "${NV_RS_FORM}" "${DRIVER_VER}")"
INIT_SYSTEM="$(nv_rs_init_system)"
DM_SERVICE="$(nv_rs_dm_service "${INIT_SYSTEM}")"

# Pre-flight health check (allow nvidia_rs_rt* normally parked in nv_rs_runtime_park_wait)
STUCK_NV="$(ps -eLo pid,stat,comm,wchan:32 | awk '$2 ~ /^D/ && ($3 ~ /nv_open_q|nvidia/) && !($3 ~ /^nvidia_rs_rt/ && $4 == "nv_rs_runtime_park_wait")')"
if [ -n "${STUCK_NV}" ]; then
    echo "error: found uninterruptible (D-state) nvidia process; refusing to reload" >&2
    echo "${STUCK_NV}" >&2
    exit 1
fi

# The chip's cold-boot ucodes (nv_rs_boot_ucode_ok), before GDM stops and stock nvidia is unbound.
nv_rs_boot_ucode_ok "${KVER}" "${PCI_BDF}" "${DRIVER_VER}" "${REPO_ROOT}" "cutting over the live desktop" || exit 1
MISSING_RELEASE_FW="$(nv_rs_release_fw_missing "${KVER}" "${NV_RS_FORM}" "${DRIVER_VER}")"
if [ -n "${MISSING_RELEASE_FW}" ]; then
    echo "error: GSP-RM ${DRIVER_VER} firmware not usable under /lib/firmware:${MISSING_RELEASE_FW} (installed by the ${DRIVER_VER} driver itself)" >&2
    if [ "${NV_RS_ALLOW_MISSING_FW:-0}" != "1" ]; then
        echo "       Refusing to stop GDM without it (set NV_RS_ALLOW_MISSING_FW=1 to override)." >&2
        exit 1
    fi
fi

# Resolve the selected MOK certificate using the same key-pair precedence as
# tools/sign_modules.sh, with certificate-only fallback for pre-signed modules.
SELECTED_MOK_CERT=""
if [ -n "${MOK_KEY:-}" ] && [ -n "${MOK_CERT:-}" ]; then
    SELECTED_MOK_CERT="${MOK_CERT}"
elif [ -n "${MOK_CERT:-}" ]; then
    SELECTED_MOK_CERT="${MOK_CERT}"
elif [ -r /var/lib/shim-signed/mok/MOK.priv ] && [ -r /var/lib/shim-signed/mok/MOK.der ]; then
    SELECTED_MOK_CERT="/var/lib/shim-signed/mok/MOK.der"
elif [ -r /var/lib/dkms/mok.key ] && [ -r /var/lib/dkms/mok.pub ]; then
    SELECTED_MOK_CERT="/var/lib/dkms/mok.pub"
elif [ -r /var/lib/shim-signed/mok/MOK.der ]; then
    SELECTED_MOK_CERT="/var/lib/shim-signed/mok/MOK.der"
elif [ -r /var/lib/dkms/mok.pub ]; then
    SELECTED_MOK_CERT="/var/lib/dkms/mok.pub"
fi

module_matches_mok() {
    local ko="$1"
    [ -r "${ko}" ] || return 1
    [ -n "${SELECTED_MOK_CERT}" ] && [ -r "${SELECTED_MOK_CERT}" ] || return 1
    command -v openssl >/dev/null 2>&1 || return 1

    local size id_type b0 b1 b2 b3 sig_len payload_len tmpdir rc=0
    size="$(stat -c '%s' "${ko}" 2>/dev/null || echo 0)"
    if [ "${size}" -le 40 ]; then
        return 1
    fi

    # Verify exact 28-byte kernel module signature magic: "~Module signature appended~\n"
    if [ "$(tail -c 28 "${ko}" | od -An -tx1 -v | tr -d ' \n')" != "7e4d6f64756c65207369676e617475726520617070656e6465647e0a" ]; then
        return 1
    fi

    # Parse 12-byte struct module_signature preceding the magic (id_type=2 is PKCS#7).
    read -r _ _ id_type _ _ _ _ _ b0 b1 b2 b3 <<< "$(
        tail -c 40 "${ko}" | head -c 12 | od -An -tu1 -v | tr '\n' ' '
    )" || return 1
    if [ -z "${id_type}" ] || [ -z "${b3}" ] || [ "${id_type}" -ne 2 ]; then
        return 1
    fi
    sig_len=$(( (b0 << 24) | (b1 << 16) | (b2 << 8) | b3 ))
    if [ "${sig_len}" -le 0 ] || [ "${size}" -le $((sig_len + 40)) ]; then
        return 1
    fi
    payload_len=$((size - 40 - sig_len))

    tmpdir="$(mktemp -d)"
    if ! { openssl x509 -inform DER -in "${SELECTED_MOK_CERT}" -out "${tmpdir}/mok.pem" 2>/dev/null \
           || openssl x509 -inform PEM -in "${SELECTED_MOK_CERT}" -out "${tmpdir}/mok.pem" 2>/dev/null; }; then
        rm -rf "${tmpdir}"
        return 1
    fi

    head -c "${payload_len}" "${ko}" > "${tmpdir}/payload"
    tail -c "$((sig_len + 40))" "${ko}" | head -c "${sig_len}" > "${tmpdir}/sig.der"

    openssl cms -verify -binary -inform DER \
        -in "${tmpdir}/sig.der" \
        -content "${tmpdir}/payload" \
        -certfile "${tmpdir}/mok.pem" \
        -nointern -noverify \
        -out /dev/null >/dev/null 2>&1 || rc=$?
    rm -rf "${tmpdir}"
    return "${rc}"
}

# Install freshly built & signed modules from repo if present, and ensure
# required Stage 1 modules verify against the selected MOK before teardown.
SIGN_TARGETS=()
for ko in "${RS_KO}" "${BRIDGE_KO}"; do
    if ! module_matches_mok "${ko}"; then
        SIGN_TARGETS+=("${ko}")
    fi
done
# The stock modules' dependencies (drm helpers, video) are loaded now: a failure stops here, before the modules are
# signed or installed, the display manager is stopped and the running stack is torn down.
if ! nv_rs_load_stock_deps "${DEPS_MODESET}" || ! nv_rs_load_stock_deps "${DEPS_DRM}"; then
    echo "error: the stock modules' dependencies could not be loaded; nothing was replaced or torn down" >&2
    exit 1
fi

# Signing is required unless NV_RS_ALLOW_UNSIGNED=1 on a kernel that loads unsigned modules (nv_rs_unsigned_allowed):
# the replacements are signed and verified against the selected certificate before they are installed, so a missing
# key or a bad signature stops here, before anything is replaced or torn down. The installed files are what the
# published Stage 1 (and 580 Stage 2) entries load at their next boot: unsigned replacements are refused as well when
# one of them enforces signatures on its command line.
NV_RS_ENTRY_CMDLINES=()
nv_rs_add_published_cmdlines || exit 1
VERIFY_SIGNATURES=1
if [ "${NV_RS_ALLOW_UNSIGNED:-0}" = 1 ]; then
    nv_rs_unsigned_allowed || exit 1
    VERIFY_SIGNATURES=0
    echo "note: NV_RS_ALLOW_UNSIGNED=1: unsigned modules replace the installed ones; a boot entry that enforces" \
        "signatures refuses them" >&2
fi
if [ "${#SIGN_TARGETS[@]}" -gt 0 ]; then
    echo "=== Signing required Stage 1 modules ==="
    nv_rs_sign_modules "${REPO_ROOT}" "${SIGN_TARGETS[@]}"
fi
for ko in "${RS_KO}" "${BRIDGE_KO}"; do
    if [ "${VERIFY_SIGNATURES}" -eq 1 ] && ! module_matches_mok "${ko}"; then
        echo "error: module signature failed verification against ${SELECTED_MOK_CERT:-<none>}: ${ko}" >&2
        exit 1
    fi
done
# The installed files are the verified copies, which are also the ones loaded below.
install -d -m 0755 "${MOD_DIR}"
install -m 0644 "${RS_KO}" "${MOD_DIR}/nvidia_rs.ko"
install -m 0644 "${BRIDGE_KO}" "${MOD_DIR}/nvidia_rs_modeset_bridge.ko"

GDM_WAS_ACTIVE=0
if nv_rs_dm "${INIT_SYSTEM}" is-active "${DM_SERVICE}"; then
    GDM_WAS_ACTIVE=1
fi

restore_module() { # fails when the module could not be loaded again
    local mod="$1"
    case "${mod}" in
        nvidia_rs_modeset_bridge)
            insmod "${BRIDGE_KO}" || return 1
            ;;
        nvidia_modeset)
            insmod "${STOCK_MODESET}" || return 1
            if [ ! -e /dev/nvidia-modeset ]; then
                mknod -m 0666 /dev/nvidia-modeset c 195 254 || true
            else
                chmod 0666 /dev/nvidia-modeset || true
            fi
            ;;
        nvidia_drm)
            insmod "${STOCK_DRM}" modeset=1 || return 1
            ;;
        nvidia_rs_modeset)
            insmod "${MOD_DIR}/nvidia_rs_modeset.ko" "${SAVED_MODESET_ARGS[@]}" || return 1
            if [ -e /dev/nvidia-rs-modeset ] && [ ! -e /dev/nvidia-modeset ]; then
                ln -sf nvidia-rs-modeset /dev/nvidia-modeset || true
            fi
            ;;
        nvidia_rs_drm)
            insmod "${MOD_DIR}/nvidia_rs_drm.ko" modeset=1 compat_drm_name=1 || return 1
            ;;
    esac
}

bind_nvidia_rs() {
    local driver=/sys/bus/pci/drivers/nvidia_rs
    if [ ! -e "${driver}/${PCI_BDF}" ]; then
        if ! echo "${PCI_BDF}" > "${driver}/bind" || [ ! -e "${driver}/${PCI_BDF}" ]; then
            echo "error: failed to bind ${PCI_BDF} to nvidia_rs" >&2
            return 1
        fi
    fi
}

wait_nvidia_rs_unloadable() {
    local module=/sys/module/nvidia_rs
    local deadline=$((SECONDS + 60)) refcnt
    while :; do
        if [ ! -e "${module}" ]; then
            return 0
        fi
        if read -r refcnt 2>/dev/null < "${module}/refcnt" && [ "${refcnt}" = 0 ] &&
            [ -d "${module}/holders" ] && ! compgen -G "${module}/holders/*" > /dev/null; then
            return 0
        fi
        if [ "${SECONDS}" -ge "${deadline}" ]; then
            return 1
        fi
        sleep 1
    done
}

rollback_teardown() {
    local reason="$1"
    echo "error: teardown failed (${reason}); restoring removed modules..." >&2
    if [ "${UNBOUND_NVIDIA_RS}" -eq 1 ] && ! bind_nvidia_rs; then
        exit 1
    fi
    local i failed=0
    for (( i=${#REMOVED_MODS[@]}-1; i>=0; i-- )); do
        echo "  restoring ${REMOVED_MODS[$i]}" >&2
        if ! restore_module "${REMOVED_MODS[$i]}"; then
            echo "  failed to restore ${REMOVED_MODS[$i]}" >&2
            failed=1
        fi
    done
    if [ "${failed}" -eq 1 ]; then
        echo "  not restarting ${DM_SERVICE}: the stack is incomplete; boot the stock entry" >&2
    elif [ "${GDM_WAS_ACTIVE}" -eq 1 ]; then
        echo "  restarting ${DM_SERVICE}" >&2
        nv_rs_dm "${INIT_SYSTEM}" start "${DM_SERVICE}" || true
    fi
    exit 1
}

echo "=== 1. Stopping ${DM_SERVICE} ==="
nv_rs_dm "${INIT_SYSTEM}" stop "${DM_SERVICE}" || true

# Give GUI apps a few seconds to release /dev/dri/* and /dev/nvidia*
for _ in $(seq 1 20); do
    if ! lsof /dev/dri/card0 /dev/dri/renderD128 /dev/nvidiactl /dev/nvidia0 /dev/nvidia-modeset >/dev/null 2>&1; then
        break
    fi
    sleep 0.5
done

REMOVED_MODS=()
UNBOUND_NVIDIA_RS=0
SAVED_MODESET_ARGS=()
if [ -r /sys/module/nvidia_rs_modeset/parameters/modeset_sysfs_compat ]; then
    case "$(cat /sys/module/nvidia_rs_modeset/parameters/modeset_sysfs_compat 2>/dev/null || true)" in
        Y|y|1) SAVED_MODESET_ARGS+=("modeset_sysfs_compat=1") ;;
        N|n|0) SAVED_MODESET_ARGS+=("modeset_sysfs_compat=0") ;;
    esac
fi
echo "=== 2. Unloading Stage 1/2 modules ==="
for mod in nvidia_rs_drm nvidia_rs_modeset nvidia_drm nvidia_modeset nvidia_rs_modeset_bridge; do
    if lsmod | awk '{print $1}' | grep -qx "${mod}"; then
        if ! rmmod "${mod}"; then
            rollback_teardown "rmmod ${mod}"
        fi
        REMOVED_MODS+=("${mod}")
    fi
done

if [ -e "/sys/bus/pci/drivers/nvidia_rs/${PCI_BDF}" ]; then
    if ! echo "${PCI_BDF}" > /sys/bus/pci/drivers/nvidia_rs/unbind; then
        rollback_teardown "unbind ${PCI_BDF}"
    fi
    UNBOUND_NVIDIA_RS=1
    if ! wait_nvidia_rs_unloadable; then
        rollback_teardown "nvidia_rs still pinned after 60 seconds"
    fi
fi

if [ -e /sys/module/nvidia_rs ]; then
    if ! rmmod nvidia_rs; then
        rollback_teardown "rmmod nvidia_rs"
    fi
fi

echo "=== 3. Loading Stage 1 modules ==="
mkdir -p /run/modprobe.d
cat > /run/modprobe.d/nvidia-rs-mask.conf <<'MASK'
install nvidia /bin/true
install nvidia_uvm /bin/true
MASK

modprobe drm_ttm_helper || true
modprobe video || true

# uvm_sysfs_compat: libcuda checks /sys/module/nvidia_uvm/initstate before it opens /dev/nvidia-uvm and otherwise
# asks nvidia-modprobe -u for the stock module (masked above): without it cuInit fails with 999
insmod "${RS_KO}" \
    compat_chardev_major=1 \
    uvm_sysfs_compat=1 \
    pci_target="${PCI_BDF}" \
    runtime_engines=1 \
    "${RELEASE_ARGS[@]}"

bind_nvidia_rs

chmod 0666 /dev/nvidiactl /dev/nvidia0 2>/dev/null || true
if [ -e /dev/nvidia-rs-uvm ] && [ ! -e /dev/nvidia-uvm ]; then
    ln -sf nvidia-rs-uvm /dev/nvidia-uvm
fi

insmod "${BRIDGE_KO}"
insmod "${STOCK_MODESET}"
if [ ! -e /dev/nvidia-modeset ]; then
    mknod -m 0666 /dev/nvidia-modeset c 195 254
else
    chmod 0666 /dev/nvidia-modeset
fi
insmod "${STOCK_DRM}" modeset=1

udevadm trigger --subsystem-match=drm --action=add || true
udevadm trigger --subsystem-match=misc --action=add || true
udevadm settle --timeout=10 || true

echo "=== 4. Starting ${DM_SERVICE} ==="
nv_rs_dm "${INIT_SYSTEM}" start "${DM_SERVICE}"

echo "=== Loaded modules ==="
lsmod | grep -iE 'nvidia|drm'
echo "=== Reload complete ==="
