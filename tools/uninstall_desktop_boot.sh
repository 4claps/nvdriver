#!/usr/bin/env bash
# Cleanly removes all nvidia_rs normal-boot desktop integration installed by install_desktop_boot.sh.
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "error: run with sudo: sudo bash $0" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KVER="$(uname -r)"
DEST_DIR="/lib/modules/${KVER}/updates/nvidia-rs"
# shellcheck source=tools/desktop_release.sh
. "${REPO_ROOT}/tools/desktop_release.sh"
nv_rs_desktop_lock || exit 1
INIT_SYSTEM="$(nv_rs_init_system)"
nv_rs_grub_select || exit 1

# The entries go from the menu first, while their hook still loads nvidia_rs: an entry left published without its hook
# would blacklist the stock modules and load nothing. If regenerating fails, nothing else is removed.
rm -f /etc/grub.d/42_nvidia_rs
rm -f /etc/default/grub.d/42-nvidia-rs-saved.cfg
if ! nv_rs_grub_update; then
    echo "error: regenerating the GRUB menu failed; the boot hook and modules stay so its entries still work." \
        "Run this again once the menu regenerates" >&2
    exit 1
fi

if [ "${INIT_SYSTEM}" = systemd ]; then
    systemctl disable nvidia-rs-boot.service 2>/dev/null || true
fi
rm -f /etc/systemd/system/nvidia-rs-boot.service
rm -f "${NV_RS_RUNIT_HOOK}"
rm -f /usr/local/sbin/nvidia-rs-boot.sh
rm -f /etc/udev/rules.d/72-nvidia-rs.rules
if [[ -d "$DEST_DIR" && ! -L "$DEST_DIR" ]]; then
    for module in nvidia_rs nvidia_rs_modeset nvidia_rs_drm nvidia_rs_peermem nvidia_rs_modeset_bridge; do
        rm -f -- "$DEST_DIR/$module.ko"
    done
    rmdir --ignore-fail-on-non-empty -- "$DEST_DIR"
fi

depmod -a "${KVER}"
udevadm control --reload-rules
if [ "${INIT_SYSTEM}" = systemd ]; then
    systemctl daemon-reload
fi

echo "Uninstalled nvidia_rs desktop boot integration cleanly."
grep -E "^menuentry " "${NV_RS_GRUB_CFG}" | nl -v 0
