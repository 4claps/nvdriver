#!/usr/bin/env bash
# Reversible normal-boot desktop integration for nvidia_rs on Ubuntu (systemd, UEFI Secure Boot + MOK) and on
# Void Linux (runit; modules signed only when a key is there or the kernel requires it).
# - NEVER overwrites the installed stock driver's modules (580: /lib/modules/$(uname -r)/kernel/nvidia-580-open/*)
# - Keeps the distribution's entry with the stock nvidia as permanent default GRUB entry 0
# - Adds GRUB entries for Stage 1 and (580 only) Stage 2: one-shot via `sudo grub-reboot` on Ubuntu, picked in the
#   GRUB menu elsewhere (GRUB_DEFAULT stays as it is and nothing writes grubenv)
# - Starts its boot hook from a systemd unit (systemd) or from a core service of its own, before the services (runit)
# - The installed driver release (tools/desktop_release.sh: 580.x or 615.71.09, NV_RS_DRIVER_VERSION overrides)
#   selects what Stage 1 loads; for 615.71.09 build the bridge with
#   `make modeset-bridge NV_RS_MODESET_RELEASE=615.71.09` first. Stage 2 is 580-only: on a host whose installed
#   release is not 580.x, NV_RS_DRIVER_VERSION=580.178.04 installs the 580 stack (its Stage 2 entry needs no stock
#   module; its Stage 1 entry needs the 580 stock modules)
# - The modules must be signed with a MOK key (MOK_KEY/MOK_CERT or the usual locations, tools/sign_modules.sh). On a
#   machine without Secure Boot, module.sig_enforce or lockdown, NV_RS_ALLOW_UNSIGNED=1 accepts unsigned modules,
#   unless an entry this install publishes (GRUB_CMDLINE_LINUX*) or one the menu already offers enforces signatures
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "error: run with sudo: sudo bash $0" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KVER="$(uname -r)"
DEST_DIR="/lib/modules/${KVER}/updates/nvidia-rs"
PCI_BDF="${NV_RS_PCI_TARGET:-0000:01:00.0}"
# shellcheck source=tools/desktop_release.sh
. "${REPO_ROOT}/tools/desktop_release.sh"
nv_rs_desktop_lock || exit 1
nv_rs_desktop_release "${KVER}"
echo "Installed driver release: ${NV_RS_RELEASE} (Stage 1 form ${NV_RS_FORM})"
INIT_SYSTEM="$(nv_rs_init_system)"
# GRUB entry style: Debian/Ubuntu (recordfail, /etc/default/grub.d, grub-reboot with GRUB_DEFAULT=saved) or the
# plain grub-mkconfig style of other distributions (Void: load_video, gfxpayload=keep, /boot/initramfs-*.img).
GRUB_STYLE=generic
if [ -r /etc/os-release ]; then
    # shellcheck disable=SC1091
    case " $(. /etc/os-release; printf '%s %s' "${ID:-}" "${ID_LIKE:-}") " in
        *" ubuntu "* | *" debian "*) GRUB_STYLE=debian ;;
    esac
fi
nv_rs_grub_select || exit 1
echo "Init system: ${INIT_SYSTEM}; GRUB entry style: ${GRUB_STYLE}; GRUB menu: ${NV_RS_GRUB_MKCONFIG:-update-grub} -> ${NV_RS_GRUB_CFG}"
if [ "${INIT_SYSTEM}" = runit ] && [ ! -d "$(dirname "${NV_RS_RUNIT_HOOK}")" ]; then
    echo "error: no $(dirname "${NV_RS_RUNIT_HOOK}") (the runit layout of Void Linux); refusing to install" >&2
    exit 1
fi

# GRUB defaults are shell configuration. Evaluate local overrides in the same
# order as grub-mkconfig, keeping their assignments inside this subshell.
KERNEL_CMDLINE="$(
    set +u
    . /etc/default/grub >&2
    for config in /etc/default/grub.d/*.cfg; do
        if [ -f "$config" ]; then . "$config" >&2; fi
    done
    printf '%s %s' "${GRUB_CMDLINE_LINUX_DEFAULT:-}" "${GRUB_CMDLINE_LINUX:-}"
)"
# The replacement entries boot this command line, not the running kernel's: firmware is checked where their kernel
# looks for it (firmware_class.path, if the line sets one, then the standard tree; nv_rs_cmdline_firmware_path).
# A line whose words depend on GRUB's state counts as none: the standard tree only.
if ! NV_RS_FW_CLASS_PATH="$(nv_rs_cmdline_firmware_path "/vmlinuz-${KVER} ro ${KERNEL_CMDLINE}")"; then
    NV_RS_FW_CLASS_PATH=""
fi

KERNEL_OPEN="${REPO_ROOT}/kernel-open"
BRIDGE_KO="${KERNEL_OPEN}/modeset_bridge/nvidia_rs_modeset_bridge.ko"
# Stage 2 (own nvidia_rs_modeset.ko / nvidia_rs_drm.ko) speaks 580's nvkms-api.h: 580 only.
STAGE2_MODULES=(nvidia_rs_modeset nvidia_rs_drm)
desktop_modules=("${KERNEL_OPEN}/nvidia_rs.ko")
if [ "${NV_RS_FORM}" = 580 ]; then
    for module in "${STAGE2_MODULES[@]}"; do
        desktop_modules+=("${KERNEL_OPEN}/${module}.ko")
    done
fi
desktop_modules+=("${KERNEL_OPEN}/nvidia_rs_peermem.ko" "${BRIDGE_KO}")
for module in "${desktop_modules[@]}"; do
    if [[ ! -f "$module" || ! -r "$module" ]]; then
        echo "error: missing or unreadable desktop module: $module (run 'make modeset-bridge' first)" >&2
        exit 1
    fi
done
# Everything below checks, signs and installs private copies of the built modules, made here before any check: the
# desktop lock keeps the other desktop scripts out, not a build, and a module rebuilt after this point must change
# neither what was checked (the bridge's release) nor what is signed and installed.
STAGE="$(mktemp -d /run/nvidia-rs-install.XXXXXX)"
trap 'rm -rf -- "${STAGE}"' EXIT
staged_modules=()
for module in "${desktop_modules[@]}"; do
    if ! cp -- "$module" "${STAGE}/$(basename -- "$module")"; then
        echo "error: cannot copy $module; nothing was changed" >&2
        exit 1
    fi
    staged_modules+=("${STAGE}/$(basename -- "$module")")
done
desktop_modules=("${staged_modules[@]}")
BRIDGE_KO="${STAGE}/$(basename -- "${BRIDGE_KO}")"

STOCK_DESC="kernel/nvidia-580-open"
if [ "${NV_RS_FORM}" = 615 ]; then
    # Stage 1 loads these files by path (insmod; modprobe would pull in the stock nvidia.ko through
    # `depends: video,nvidia`). Refuse before changing anything unless they and the bridge are this release.
    STOCK_MODESET="$(nv_rs_stock_ko "${KVER}" nvidia-modeset)" || STOCK_MODESET=""
    STOCK_DRM="$(nv_rs_stock_ko "${KVER}" nvidia-drm)" || STOCK_DRM=""
    for module in "${STOCK_MODESET}" "${STOCK_DRM}"; do
        if [[ -z "$module" || ! -f "$module" ]]; then
            echo "error: stock nvidia-modeset.ko / nvidia-drm.ko of ${NV_RS_RELEASE} not found (modinfo -n)" >&2
            exit 1
        fi
        nv_rs_check_release "$module" "${NV_RS_RELEASE}"
    done
    if ! nv_rs_check_release "${BRIDGE_KO}" "${NV_RS_RELEASE}"; then
        echo "       rebuild the bridge: make modeset-bridge NV_RS_MODESET_RELEASE=${NV_RS_RELEASE}" >&2
        exit 1
    fi
    # Stage 1 is the only 615 entry, and its hook reads the stock modules' dependencies from these files and loads
    # them for this kernel: each must be in its module tree (or built in) before the earlier entries are withdrawn.
    for module in "${STOCK_MODESET}" "${STOCK_DRM}"; do
        nv_rs_stock_deps_installed "${KVER}" "${module}" || exit 1
    done
    # Stage 1 cannot boot the GPU without the release's GSP-RM firmware: checked before the entries are withdrawn
    # (1b), so the operator can install it and run again with the earlier desktop entry still offered.
    MISSING_RELEASE_FW="$(nv_rs_release_fw_missing "${KVER}" "${NV_RS_FORM}" "${NV_RS_RELEASE}")"
    if [ -n "${MISSING_RELEASE_FW}" ]; then
        echo "error: GSP-RM ${NV_RS_RELEASE} firmware not usable under /lib/firmware:${MISSING_RELEASE_FW}" \
            "(installed by the ${NV_RS_RELEASE} driver itself); Stage 1 cannot boot the GPU without it" >&2
        exit 1
    fi
    STOCK_DESC="$(dirname "${STOCK_MODESET}")"
else
    # 580 also installs Stage 2, which loads no stock module: without readable stock modules at their canonical
    # paths, or with a dependency of theirs missing from this kernel's module tree, the install goes on and only the
    # Stage 1 entry refuses at boot, before it changes anything.
    STOCK_MODESET_580="$(nv_rs_stock_580_pair_ko "${KVER}" nvidia-modeset)"
    if [ -f "${STOCK_MODESET_580}" ]; then
        STOCK_DESC="$(dirname "${STOCK_MODESET_580}")"
    fi
    for module in nvidia-modeset nvidia-drm; do
        if ! nv_rs_stock_deps_installed "${KVER}" "$(nv_rs_stock_580_pair_ko "${KVER}" "${module}")" > /dev/null; then
            echo "note: the Stage 1 entry will refuse to load (${module}); Stage 2 does not need it" >&2
        fi
    done
fi

# What a Stage 1 boot needs besides the release files, checked before any entry is withdrawn (1b) so that the earlier
# desktop entry stays offered while the operator fixes it: the chip's cold-boot ucodes, and the target kernel's image
# and initramfs, which the entries name (Debian/Ubuntu: initrd.img-KVER; the generic path also takes initramfs-KVER.img).
nv_rs_boot_ucode_ok "${KVER}" "${PCI_BDF}" "${NV_RS_RELEASE}" "${REPO_ROOT}" "withdrawing the desktop entries" || exit 1
# the kernel image the entries name (linux ${BOOT_PREFIX}/vmlinuz-KVER)
if [ ! -f "/boot/vmlinuz-${KVER}" ]; then
    echo "error: no kernel image /boot/vmlinuz-${KVER}, which the entries boot" >&2
    exit 1
fi
INITRD=""
INITRD_CANDIDATES=("initrd.img-${KVER}")
if [ "${GRUB_STYLE}" = generic ]; then
    INITRD_CANDIDATES=("initramfs-${KVER}.img" "initrd.img-${KVER}")
fi
for candidate in "${INITRD_CANDIDATES[@]}"; do
    if [ -f "/boot/${candidate}" ]; then
        INITRD="${candidate}"
        break
    fi
done
if [ -z "${INITRD}" ]; then
    echo "error: no initramfs for ${KVER} in /boot (${INITRD_CANDIDATES[*]})" >&2
    exit 1
fi


echo "=== 1. MOK-signing ${#desktop_modules[@]} nvidia_rs modules ==="
# Signing is required (a missing key stops here, before anything changes) unless NV_RS_ALLOW_UNSIGNED=1 on a kernel
# that loads unsigned modules, and no entry that loads these modules enforces signatures: neither the entries this
# install publishes (KERNEL_CMDLINE is written into their linux line as GRUB text, after the image and root= ro,
# which have no quotes) nor those the menu and its source offer now, which load the replaced modules until the menu
# is regenerated.
NV_RS_ENTRY_CMDLINES=("/vmlinuz-${KVER} ro ${KERNEL_CMDLINE}")
nv_rs_add_published_cmdlines || exit 1
if [ "${NV_RS_ALLOW_UNSIGNED:-0}" = 1 ]; then
    nv_rs_unsigned_allowed || exit 1
    echo "note: NV_RS_ALLOW_UNSIGNED=1: the entries load unsigned modules; an entry that enforces signatures" \
        "(module.sig_enforce, lockdown, Secure Boot) refuses them" >&2
fi
nv_rs_sign_modules "${REPO_ROOT}" "${desktop_modules[@]}"

# Withdraws the menu entries whose titles match the awk pattern from /etc/grub.d/42_nvidia_rs and regenerates the
# menu (written to a non-executable temporary file first, which grub-mkconfig skips).
withdraw_entries() { # withdraw_entries AWK_TITLE_PATTERN
    awk "/^menuentry '$1/ { skip = 1 } !skip { print } skip && /^}/ { skip = 0 }" \
        /etc/grub.d/42_nvidia_rs > /etc/grub.d/.42_nvidia_rs.new
    chmod 0755 /etc/grub.d/.42_nvidia_rs.new
    mv -f /etc/grub.d/.42_nvidia_rs.new /etc/grub.d/42_nvidia_rs
    nv_rs_grub_update
}
# Signing above changes no boot state, so a missing signing key stops the install before this point.
# Entries an earlier install published keep running its boot hook until this install replaces it, and that hook
# refuses what this install puts in place of a module it shares (it checks the bridge's release; a 615 hook refuses
# Stage 2). They are withdrawn from the menu first, before any module, hook or rule changes: if this fails or is
# interrupted the earlier install stays complete, and once it succeeded no menu offers an entry its hook would refuse.
# The published menu is checked too: an interrupted run (or uninstall) may have changed or removed the source without
# regenerating the menu, which then still offers entries the hook installed below would refuse.
published_has() { # published_has PATTERN: the generated menu boots an entry matching PATTERN
    [ -f "${NV_RS_GRUB_CFG}" ] && grep -q "$1" "${NV_RS_GRUB_CFG}"
}
# The hook is global and the 615 hook pins the stock modules of the kernel it was written for: for 615 a hook for
# another kernel is replaced like one for another release (a 580 hook loads the booted kernel's modules, so a 580
# install for a newer kernel leaves the older kernel's entries published). Without a hook (an interrupted uninstall
# removes it before the menu source and regenerates the menu last) the entries still offered have no known owner:
# they may select another kernel, which the hook installed below refuses, so they are withdrawn the same way
# (nv_rs_entries_withdrawn). A hook that binds another GPU than this install's is withdrawn as well.
if nv_rs_entries_withdrawn "${NV_RS_FORM}" "${NV_RS_RELEASE}" "${KVER}" "${PCI_BDF}"; then
    if [ -f "${NV_RS_BOOT_HOOK}" ]; then
        HOOK_DESC="the installed boot hook (${HOOK_FORM} ${HOOK_VER}, kernel ${HOOK_KVER:-?}, GPU ${HOOK_TARGET:-?})"
    else
        HOOK_DESC="no installed boot hook"
    fi
    if [ -f /etc/grub.d/42_nvidia_rs ]; then
        echo "=== 1b. Withdrawing the nvidia_rs entries from the GRUB menu (${HOOK_DESC}) ==="
        withdraw_entries ".*"
    elif published_has "nv_rs_desktop="; then
        echo "=== 1b. Regenerating the GRUB menu without the nvidia_rs entries (${HOOK_DESC}) ==="
        nv_rs_grub_update
    fi
elif [ "${NV_RS_FORM}" != 580 ]; then
    if [ -f /etc/grub.d/42_nvidia_rs ] && grep -q "^menuentry '.* (Stage 2)'" /etc/grub.d/42_nvidia_rs; then
        echo "=== 1b. Withdrawing the 580 Stage 2 entry from the GRUB menu ==="
        withdraw_entries ".* \\(Stage 2\\)'"
    elif published_has "nv_rs_desktop=stage2"; then
        # The source no longer offers Stage 2 (withdrawn or removed by an interrupted run) but the menu still does.
        echo "=== 1b. Regenerating the GRUB menu without the stale Stage 2 entry ==="
        nv_rs_grub_update
    fi
fi

echo "=== 2. Installing signed modules to ${DEST_DIR} (stock ${STOCK_DESC} untouched) ==="
install -d -m 0755 "${DEST_DIR}"
install -m 0644 "${desktop_modules[@]}" "${DEST_DIR}/"
depmod -a "${KVER}"

echo "=== 3. Installing udev rules (/etc/udev/rules.d/72-nvidia-rs.rules) ==="
cat > /etc/udev/rules.d/72-nvidia-rs.rules <<'EOF'
# nvidia_rs desktop device permissions, symlinks, and logind/switcheroo seat tags.
# Matches stock 71-nvidia.rules & 30-discrete-gpu.rules for DRIVERS=="nvidia_rs".
KERNEL=="nvidiactl", MODE="0666"
KERNEL=="nvidia[0-9]*", MODE="0666"
KERNEL=="nvidia-modeset", MODE="0666"
KERNEL=="nvidia-uvm", MODE="0666"
KERNEL=="nvidia-rs-rmapi-ctl", MODE="0666"
KERNEL=="nvidia-rs-rmapi-gpu[0-9]*", MODE="0666"
KERNEL=="nvidia-rs-uvm", MODE="0666", SYMLINK+="nvidia-uvm"
KERNEL=="nvidia-rs-modeset", MODE="0666", SYMLINK+="nvidia-modeset"
SUBSYSTEM=="drm", KERNEL=="card[0-9]*", DRIVERS=="nvidia_rs", TAG+="seat", TAG+="master-of-seat", TAG+="switcheroo-discrete-gpu"
SUBSYSTEM=="drm", KERNEL=="renderD[0-9]*", DRIVERS=="nvidia_rs", TAG+="seat", TAG+="switcheroo-discrete-gpu"
SUBSYSTEM=="pci", DRIVERS=="nvidia_rs", TAG+="seat", TAG+="switcheroo-discrete-gpu"
EOF
chmod 0644 /etc/udev/rules.d/72-nvidia-rs.rules
udevadm control --reload-rules

echo "=== 4. Installing early boot loader (/usr/local/sbin/nvidia-rs-boot.sh, started by ${INIT_SYSTEM}) ==="
{
    cat <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

STAGE=""
for tok in $(cat /proc/cmdline); do
    case "$tok" in
        nv_rs_desktop=stage1) STAGE="stage1" ;;
        nv_rs_desktop=stage2) STAGE="stage2" ;;
        nv_rs_desktop=*) STAGE="${tok#nv_rs_desktop=}" ;;
    esac
done

case "$STAGE" in
    "") exit 0 ;;
    stage1|stage2) ;;
    *) echo "nvidia-rs-boot: unknown stage '$STAGE'" >&2; exit 1 ;;
esac

KVER="$(uname -r)"
MOD_DIR="/lib/modules/${KVER}/updates/nvidia-rs"
EOF
    printf 'PCI_BDF=%q\nFORM=%q\nINSTALL_KVER=%q\n' "${PCI_BDF}" "${NV_RS_FORM}" "${KVER}"
    # the shared rules, copied from tools/desktop_release.sh
    declare -f nv_rs_release_args nv_rs_stock_deps nv_rs_load_stock_deps
    if [ "${NV_RS_FORM}" = 580 ]; then
        declare -f nv_rs_stock_580_ko nv_rs_stock_580_pair_ko nv_rs_fw_suffixes fw_file_exists nv_rs_gsp_image_present
        cat <<'EOF'
if [ "$STAGE" = "stage2" ]; then
    STOCK_MODESET="$(nv_rs_stock_580_ko "$KVER" nvidia-modeset)"
    STOCK_DRM=""
else
    STOCK_MODESET="$(nv_rs_stock_580_pair_ko "$KVER" nvidia-modeset)"
    STOCK_DRM="$(nv_rs_stock_580_pair_ko "$KVER" nvidia-drm)"
fi
DRIVER_VER="$(modinfo -F version "$STOCK_MODESET" 2>/dev/null || echo 580.178.04)"
if [ "$STAGE" = "stage2" ] && [ "$DRIVER_VER" != "580.178.04" ]; then
    # Stage 2 does not load stock nvidia-modeset.ko; do not let a server-layout
    # stock module pin a 580.x version whose target-GPU GSP-RM image is absent
    # when the default 580.178.04 image is installed in any firmware store.
    GSP_RC=0
    nv_rs_gsp_image_present "${KVER}" "${DRIVER_VER}" "${PCI_BDF}" || GSP_RC=$?
    if [ "${GSP_RC}" -eq 1 ] && \
       nv_rs_gsp_image_present "${KVER}" "580.178.04" "${PCI_BDF}"; then
        DRIVER_VER="580.178.04"
    fi
fi
# the dependencies are read from the canonical files Stage 1 loads
DEPS_MODESET="$STOCK_MODESET"
DEPS_DRM="$STOCK_DRM"
EOF
    else
        declare -f nv_rs_check_release
        printf 'STOCK_MODESET=%q\nSTOCK_DRM=%q\nDRIVER_VER=%q\n' "${STOCK_MODESET}" "${STOCK_DRM}" "${NV_RS_RELEASE}"
        cat <<'EOF'
# the dependencies are read from the files Stage 1 loads (as modinfo resolved them at install)
DEPS_MODESET="$STOCK_MODESET"
DEPS_DRM="$STOCK_DRM"
# The stock modules above were built for INSTALL_KVER: load nothing in another kernel.
if [ "$KVER" != "$INSTALL_KVER" ]; then
    echo "nvidia-rs-boot: this hook is for kernel ${INSTALL_KVER}, not ${KVER}; run install_desktop_boot.sh there" >&2
    exit 1
fi
if [ "$STAGE" = "stage2" ]; then
    echo "nvidia-rs-boot: Stage 2 (nvidia_rs_modeset.ko) is 580-only; this install is for ${DRIVER_VER}" >&2
    exit 1
fi
# Load nothing unless the stock modules and the bridge are still this release (no driver update since install).
for ko in "$STOCK_MODESET" "$STOCK_DRM" "${MOD_DIR}/nvidia_rs_modeset_bridge.ko"; do
    nv_rs_check_release "$ko" "$DRIVER_VER" || exit 1
done
EOF
    fi
    cat <<'EOF'
read -r -a RELEASE_ARGS <<< "$(nv_rs_release_args "$FORM" "$DRIVER_VER")"
# Stage 1's stock-module dependencies are looked up and loaded before anything else is changed: a failure leaves
# this boot without the module mask and without nvidia_rs or the bridge.
if [ "$STAGE" = "stage1" ]; then
    nv_rs_load_stock_deps "$DEPS_MODESET"
    nv_rs_load_stock_deps "$DEPS_DRM"
fi

# Prevent nvidia-modprobe / udev from triggering stock nvidia*.ko during desktop startup.
mkdir -p /run/modprobe.d
if [ "$STAGE" = "stage2" ]; then
    cat > /run/modprobe.d/nvidia-rs-mask.conf <<'MASK'
install nvidia /bin/true
install nvidia_uvm /bin/true
install nvidia_modeset /bin/true
install nvidia_drm /bin/true
MASK
else
    cat > /run/modprobe.d/nvidia-rs-mask.conf <<'MASK'
install nvidia /bin/true
install nvidia_uvm /bin/true
MASK
fi

modprobe drm_ttm_helper || true
modprobe video || true

if [ ! -d /sys/module/nvidia_rs ]; then
    # uvm_sysfs_compat: libcuda needs /sys/module/nvidia_uvm/initstate for the built-in UVM (cuInit 999 without it)
    insmod "${MOD_DIR}/nvidia_rs.ko" \
        compat_chardev_major=1 \
        uvm_sysfs_compat=1 \
        pci_target="${PCI_BDF}" \
        runtime_engines=1 \
        "${RELEASE_ARGS[@]}"
else
    check_nvidia_rs_param() {
        local param="$1" expected="$2" pfile="/sys/module/nvidia_rs/parameters/$1" actual
        if [ ! -r "${pfile}" ]; then
            echo "nvidia-rs-boot: cannot read loaded nvidia_rs parameter '${param}' (${pfile})" >&2
            exit 1
        fi
        actual="$(cat "${pfile}")"
        if [ "${expected}" = "__BOOL_TRUE__" ]; then
            case "${actual}" in
                Y|1) return 0 ;;
            esac
            echo "nvidia-rs-boot: loaded nvidia_rs parameter ${param}='${actual}' does not match expected enabled (Y/1)" >&2
            exit 1
        elif [ "${actual}" != "${expected}" ]; then
            echo "nvidia-rs-boot: loaded nvidia_rs parameter ${param}='${actual}' does not match expected '${expected}'" >&2
            exit 1
        fi
    }
    check_nvidia_rs_param compat_chardev_major __BOOL_TRUE__
    # Stage 1's CUDA needs it (stock libcuda with the built-in UVM); Stage 2 runs without it, as before this check
    if [ "$STAGE" = "stage1" ]; then
        check_nvidia_rs_param uvm_sysfs_compat __BOOL_TRUE__
    fi
    check_nvidia_rs_param pci_target "${PCI_BDF}"
    check_nvidia_rs_param runtime_engines __BOOL_TRUE__
    for arg in "${RELEASE_ARGS[@]}"; do
        check_nvidia_rs_param "${arg%%=*}" "${arg#*=}"
    done
fi

if [ ! -e "/sys/bus/pci/drivers/nvidia_rs/${PCI_BDF}" ]; then
    echo "${PCI_BDF}" > /sys/bus/pci/drivers/nvidia_rs/bind 2>/dev/null || true
fi
if [ ! -e "/sys/bus/pci/drivers/nvidia_rs/${PCI_BDF}" ]; then
    echo "nvidia-rs-boot: failed to bind ${PCI_BDF} to nvidia_rs" >&2
    exit 1
fi

# Ensure standard device node permissions and UVM symlink.
chmod 0666 /dev/nvidiactl /dev/nvidia0 2>/dev/null || true
if [ -e /dev/nvidia-rs-uvm ] && [ ! -e /dev/nvidia-uvm ]; then
    ln -sf nvidia-rs-uvm /dev/nvidia-uvm
fi

if [ "$STAGE" = "stage1" ]; then
    insmod "${MOD_DIR}/nvidia_rs_modeset_bridge.ko"
    insmod "$STOCK_MODESET"
    if [ ! -e /dev/nvidia-modeset ]; then
        mknod -m 0666 /dev/nvidia-modeset c 195 254
    else
        chmod 0666 /dev/nvidia-modeset
    fi
    insmod "$STOCK_DRM" modeset=1
elif [ "$STAGE" = "stage2" ]; then
    insmod "${MOD_DIR}/nvidia_rs_modeset.ko"
    if [ -e /dev/nvidia-rs-modeset ] && [ ! -e /dev/nvidia-modeset ]; then
        ln -sf nvidia-rs-modeset /dev/nvidia-modeset
    fi
    insmod "${MOD_DIR}/nvidia_rs_drm.ko" modeset=1 compat_drm_name=1
else
    echo "nvidia-rs-boot: unknown stage '$STAGE'" >&2
    exit 1
fi

udevadm trigger --subsystem-match=drm --action=add || true
udevadm trigger --subsystem-match=misc --action=add || true
udevadm settle --timeout=10 || true
EOF
} > /usr/local/sbin/nvidia-rs-boot.sh
chmod 0755 /usr/local/sbin/nvidia-rs-boot.sh

if [ "${INIT_SYSTEM}" = runit ]; then
    # A core service of its own (tools/desktop_release.sh, NV_RS_RUNIT_HOOK), sourced by runit stage 1 before stage 2
    # starts the display manager. The hook does nothing without nv_rs_desktop= on the kernel command line; a refusal
    # is reported on the console, and this boot then has no NVIDIA driver (the stock modules are blacklisted).
    cat > "${NV_RS_RUNIT_HOOK}" <<'EOF'
# nvidia-rs-boot (tools/install_desktop_boot.sh): sourced by runit stage 1 (/etc/runit/1).
if [ -x /usr/local/sbin/nvidia-rs-boot.sh ]; then
    /usr/local/sbin/nvidia-rs-boot.sh ||
        echo "nvidia-rs-boot: failed (status $?); no NVIDIA driver in this boot, start the stock entry" >&2
fi
EOF
    chmod 0644 "${NV_RS_RUNIT_HOOK}"
else
cat > /etc/systemd/system/nvidia-rs-boot.service <<'EOF'
[Unit]
Description=Load nvidia_rs desktop driver stack (conditioned on nv_rs_desktop kernel cmdline)
ConditionKernelCommandLine=nv_rs_desktop
DefaultDependencies=no
After=local-fs.target systemd-udev-settle.service
Before=display-manager.service gdm3.service systemd-logind.service multi-user.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/local/sbin/nvidia-rs-boot.sh

[Install]
WantedBy=multi-user.target
EOF
chmod 0644 /etc/systemd/system/nvidia-rs-boot.service
systemctl daemon-reload
systemctl enable nvidia-rs-boot.service
fi

echo "=== 5. Installing GRUB entries (/etc/grub.d/42_nvidia_rs) ==="
if [ "${GRUB_STYLE}" = debian ]; then
install -d -m 0755 /etc/default/grub.d
cat > /etc/default/grub.d/42-nvidia-rs-saved.cfg <<'EOF'
# Keep entry 0 (stock Ubuntu + stock nvidia) as permanent default while allowing
# one-shot `sudo grub-reboot "Ubuntu — nvidia_rs Desktop (Stage 1|2)"`.
GRUB_DEFAULT=saved
GRUB_SAVEDEFAULT=false
EOF
chmod 0644 /etc/default/grub.d/42-nvidia-rs-saved.cfg
fi

ROOT_UUID="$(findmnt -no UUID /)"
BOOT_UUID="$(findmnt -no UUID --target /boot)"
BOOT_MNT="$(findmnt -no TARGET --target /boot)"
if [ "${BOOT_MNT}" = "/boot" ]; then
    BOOT_PREFIX=""
else
    BOOT_PREFIX="/boot"
fi
GRUB_DIST="Ubuntu"
if [ "${GRUB_STYLE}" = generic ]; then
    # shellcheck disable=SC1091
    GRUB_DIST="$(set +u; . /etc/default/grub >&2; printf '%s' "${GRUB_DISTRIBUTOR:-Linux}")"
    # the partition map and file system modules of /boot, as grub-mkconfig's 10_linux loads them
    GRUB_INSMODS=""
    for partmap in $(grub-probe --target=partmap /boot); do
        GRUB_INSMODS="${GRUB_INSMODS}	insmod part_${partmap}
"
    done
    GRUB_INSMODS="${GRUB_INSMODS}	insmod $(grub-probe --target=fs /boot)"
fi
STAGE_CMDLINE="modprobe.blacklist=nvidia,nvidia_drm,nvidia_modeset,nvidia_uvm"

grub_entry() { # grub_entry N: the menu entry for Stage N
    if [ "${GRUB_STYLE}" = generic ]; then
        cat <<EOF
menuentry '${GRUB_DIST} — nvidia_rs Desktop (Stage $1)' --class gnu-linux --class gnu --class os {
	load_video
	set gfxpayload=keep
	insmod gzio
${GRUB_INSMODS}
	search --no-floppy --fs-uuid --set=root ${BOOT_UUID}
	linux	${BOOT_PREFIX}/vmlinuz-${KVER} root=UUID=${ROOT_UUID} ro ${KERNEL_CMDLINE} ${STAGE_CMDLINE} nv_rs_desktop=stage$1
	initrd	${BOOT_PREFIX}/${INITRD}
}
EOF
        return
    fi
    cat <<EOF
menuentry 'Ubuntu — nvidia_rs Desktop (Stage $1)' --class ubuntu --class gnu-linux --class gnu --class os {
	recordfail
	load_video
	set gfxpayload=\$linux_gfx_mode
	insmod gzio
	if [ x\$grub_platform = xxen ]; then insmod xzio; insmod lzopio; fi
	insmod part_gpt
	insmod ext2
	search --no-floppy --fs-uuid --set=root ${BOOT_UUID}
	linux	${BOOT_PREFIX}/vmlinuz-${KVER} root=UUID=${ROOT_UUID} ro ${KERNEL_CMDLINE} ${STAGE_CMDLINE} nv_rs_desktop=stage$1
	initrd	${BOOT_PREFIX}/${INITRD}
}
EOF
}
{
    cat <<'EOF'
#!/bin/sh
exec tail -n +3 $0
# Managed by tools/install_desktop_boot.sh — do not edit manually.
EOF
    grub_entry 1
    if [ "${NV_RS_FORM}" = 580 ]; then
        echo ""
        grub_entry 2
    fi
} > /etc/grub.d/42_nvidia_rs
chmod 0755 /etc/grub.d/42_nvidia_rs

nv_rs_grub_update
if [ "${GRUB_STYLE}" = debian ]; then
    grub-set-default 0
fi
if [ "${NV_RS_FORM}" != 580 ]; then
    # No Stage 2 modules from an earlier 580 install next to a Stage 1 of another release. Its menu entry was withdrawn
    # in step 0, before anything else changed; the modules go only now, after the menu was regenerated again.
    for module in "${STAGE2_MODULES[@]}"; do
        rm -f -- "${DEST_DIR}/${module}.ko"
    done
    depmod -a "${KVER}"
fi

echo "=== 6. Verifying GRUB menu entries (entry 0 must remain stock ${GRUB_DIST}) ==="
grep -E "^menuentry " "${NV_RS_GRUB_CFG}" | nl -v 0
echo ""
echo "Installed cleanly for driver ${NV_RS_RELEASE}. Permanent default remains entry 0 (stock ${GRUB_DIST} + stock nvidia)."
if [ "${GRUB_STYLE}" = generic ]; then
    # GRUB clears a grub-reboot entry from inside GRUB (save_env); whether that works depends on the file system
    # of /boot/grub. Picking the entry by hand never writes grubenv and falls back to entry 0 on the next boot.
    echo "To boot into nvidia_rs Stage 1 once, pick it in the GRUB menu at the next boot:"
    echo "  '${GRUB_DIST} — nvidia_rs Desktop (Stage 1)'"
    if [ "${NV_RS_FORM}" = 580 ]; then
        echo "  Stage 2 (zero stock modules): '${GRUB_DIST} — nvidia_rs Desktop (Stage 2)'"
    fi
else
    echo "To boot once into nvidia_rs Stage 1:"
    echo "  sudo grub-reboot 'Ubuntu — nvidia_rs Desktop (Stage 1)'"
    if [ "${NV_RS_FORM}" = 580 ]; then
        echo "To boot once into nvidia_rs Stage 2 (zero stock modules):"
        echo "  sudo grub-reboot 'Ubuntu — nvidia_rs Desktop (Stage 2)'"
    fi
fi
if [ "${NV_RS_FORM}" != 580 ]; then
    echo "No Stage 2 entry: Stage 2 (own nvidia_rs_modeset.ko) is 580-only (NV_RS_DRIVER_VERSION=580.178.04 installs the 580 stack instead)."
fi
