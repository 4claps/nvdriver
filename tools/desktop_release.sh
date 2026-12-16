# shellcheck shell=bash
# Sourced (bash) by tools/install_desktop_boot.sh and tools/reload_stage1.sh: the release of the installed stock
# driver the Stage 1 desktop runs against (nvidia_rs + nvidia_rs_modeset_bridge + the stock nvidia-modeset.ko and
# nvidia-drm.ko), and what follows from it. install_desktop_boot.sh copies the functions its boot hook needs into
# the hook with `declare -f`, so the hook runs the same code without the repository.
#
# Supported releases; any other is refused:
# - 580.x: nvidia_rs presents the 580 RM API (gsp_abi=580 driver_version=<release>); the stock modules come from
#   Ubuntu's kernel/nvidia-580{,srv}{-open,} (unchanged). Stage 2 (own nvidia_rs_modeset.ko, 580's nvkms-api.h) too.
# - 615.71.09: nvidia_rs boots GSP-RM 615 through its driver profile (ga10x_gsp_rm=<release>, as
#   `GSP_RM=615 tools/ada_single_gpu_trial.sh run`); the bridge must be built for it
#   (`make modeset-bridge NV_RS_MODESET_RELEASE=615.71.09`, MODULE_VERSION = the release); the stock modules are
#   where modinfo finds them. Stage 1 only: Stage 2's nvkms-api.h is 580's.

# The exact release, not the major: `ga10x_gsp_rm=615` would pick the newest compiled-in 615 profile, and the
# firmware nvidia_rs loads is nvidia/<release>/ (as in tools/ada_single_gpu_trial.sh).
NV_RS_RELEASE_615=615.71.09
# Used when no stock nvidia-modeset.ko is installed, as the 580 scripts always did (Stage 2 needs none).
NV_RS_RELEASE_DEFAULT=580.178.04

# A 580 stock module at its canonical path, in whatever compression form is installed (the canonical .ko path when
# none is, so diagnostics name it). Checks Ubuntu's desktop (`nvidia-580-open`), server (`nvidia-580srv-open`),
# and proprietary (`nvidia-580`, `nvidia-580srv`) 580 module trees in order.
nv_rs_stock_580_ko() { # nv_rs_stock_580_ko KVER MODULE
    local dir base path
    for dir in nvidia-580-open nvidia-580srv-open nvidia-580 nvidia-580srv; do
        base="/lib/modules/$1/kernel/${dir}/$2.ko"
        for path in "$base"{,.zst,.xz,.gz}; do
            if [ -f "$path" ]; then
                printf '%s\n' "$path"
                return
            fi
        done
    done
    printf '/lib/modules/%s/kernel/nvidia-580-open/%s.ko\n' "$1" "$2"
}

# Stage 1 matched-pair resolver: resolves MODULE only from the first 580 tree containing BOTH
# nvidia-modeset and nvidia-drm so Stage 1 never mixes modules across mismatched package releases.
nv_rs_stock_580_pair_ko() { # nv_rs_stock_580_pair_ko KVER MODULE
    local dir base path modeset_ok drm_ok
    for dir in nvidia-580-open nvidia-580srv-open nvidia-580 nvidia-580srv; do
        modeset_ok=0
        drm_ok=0
        for path in "/lib/modules/$1/kernel/${dir}/nvidia-modeset.ko"{,.zst,.xz,.gz}; do
            if [ -f "$path" ]; then modeset_ok=1; break; fi
        done
        for path in "/lib/modules/$1/kernel/${dir}/nvidia-drm.ko"{,.zst,.xz,.gz}; do
            if [ -f "$path" ]; then drm_ok=1; break; fi
        done
        if [ "${modeset_ok}" = 1 ] && [ "${drm_ok}" = 1 ]; then
            base="/lib/modules/$1/kernel/${dir}/$2.ko"
            for path in "$base"{,.zst,.xz,.gz}; do
                if [ -f "$path" ]; then
                    printf '%s\n' "$path"
                    return
                fi
            done
        fi
    done
    printf '/lib/modules/%s/kernel/nvidia-580-open/%s.ko\n' "$1" "$2"
}

# A stock module of the installed driver as the kernel's module index resolves it (`modinfo -n`, inside the
# root-owned module tree); tools/check_modeset_symbol_conformance.py defaults to the same files.
nv_rs_stock_ko() { # nv_rs_stock_ko KVER MODULE
    modinfo -k "$1" -n "$2" 2>/dev/null
}

# Sets NV_RS_RELEASE and NV_RS_FORM (580 or 615). The release is NV_RS_DRIVER_VERSION when set, else the version
# of the installed stock nvidia-modeset.ko (the module Stage 1 loads), else NV_RS_RELEASE_DEFAULT.
nv_rs_desktop_release() { # nv_rs_desktop_release KVER
    local ko
    NV_RS_RELEASE="${NV_RS_DRIVER_VERSION:-}"
    if [ -z "${NV_RS_RELEASE}" ]; then
        ko="$(nv_rs_stock_ko "$1" nvidia-modeset)" || ko=""
        if [ -n "${ko}" ]; then
            NV_RS_RELEASE="$(modinfo -F version "${ko}" 2>/dev/null)" || NV_RS_RELEASE=""
        fi
        if [ -z "${NV_RS_RELEASE}" ]; then
            echo "note: no stock nvidia-modeset.ko found for ${1}; assuming ${NV_RS_RELEASE_DEFAULT}" >&2
            NV_RS_RELEASE="${NV_RS_RELEASE_DEFAULT}"
        fi
    fi
    # shellcheck disable=SC2034 # NV_RS_FORM is read by the scripts that source this file
    case "${NV_RS_RELEASE}" in
        580.*) NV_RS_FORM=580 ;;
        "${NV_RS_RELEASE_615}") NV_RS_FORM=615 ;;
        *)
            echo "error: driver release '${NV_RS_RELEASE}' is not supported by the nvidia_rs desktop" \
                "(580.x or ${NV_RS_RELEASE_615}); for the 580 Stage 2 stack alone set NV_RS_DRIVER_VERSION=580.178.04" >&2
            return 1
            ;;
    esac
}

# The nvidia_rs parameters that select the release, on top of compat_chardev_major, pci_target and
# runtime_engines. 615: as the 615 trial (tools/ada_single_gpu_trial.sh INSMOD_ARGS, GSP_RM=615), which keeps
# gsp_abi=580.
nv_rs_release_args() { # nv_rs_release_args FORM DRIVER_VERSION
    case "$1" in
        580) printf '%s\n' "gsp_abi=580 driver_version=$2" ;;
        615) printf '%s\n' "gsp_abi=580 ga10x_gsp_rm=$2 driver_version=$2" ;;
        *) echo "error: unknown desktop release form '$1'" >&2; return 1 ;;
    esac
}

# 0 when the module's `version:` is RELEASE. Stock nvidia-modeset.ko hands the RM its NV_VERSION_STRING and the
# RM refuses a different one (615 nv-modeset-interface.c:162; the bridge follows it), and nvidia-drm.ko is
# refused by an nvidia-modeset.ko of another version (615 nvkms-kapi.c:4139). Both carry
# MODULE_VERSION(NV_VERSION_STRING) (615 nvidia-modeset-linux.c:2299, nvidia-drm-linux.c:78).
nv_rs_check_release() { # nv_rs_check_release KO RELEASE
    local v
    v="$(modinfo -F version "$1" 2>/dev/null)" || v=""
    if [ "${v}" = "$2" ]; then
        return 0
    fi
    echo "error: $1 is version '${v:-<none>}', not $2" >&2
    return 1
}

# Loads what a stock module depends on (its modinfo `depends:`) except the NVIDIA modules that nvidia_rs and the
# bridge stand in for: `insmod <path>` resolves no dependencies. Without the stock nvidia.ko nothing else pulls in
# helpers such as drm_display_helper or drm_client_lib (on the user's Void 7.3 kernel nvidia_drm uses both, and
# `insmod nvidia-drm.ko` failed with "Unknown symbol in module" while only drm_ttm_helper and video were loaded).
# The list is read from the very file Stage 1 loads (an absolute path in the root-owned module tree: 615's as
# modinfo resolved it at install, 580's canonical one), so a later change of the module index cannot pair the loaded
# file with another build's dependencies.
# nv_rs_stock_deps prints the list, one per line, and fails when the file cannot be read; a module without
# dependencies prints nothing and succeeds. Install and reload check both stock modules with it before any
# change, and nv_rs_load_stock_deps fails on a lookup or modprobe failure, so a reload stops before its teardown.
nv_rs_stock_deps() { # nv_rs_stock_deps PATH (the stock nvidia-modeset.ko or nvidia-drm.ko Stage 1 loads)
    local deps dep
    case "$1" in
        /*) ;;
        *) echo "error: nv_rs_stock_deps needs the module's absolute path, not '$1'" >&2; return 1 ;;
    esac
    if [ ! -f "$1" ] || ! deps="$(modinfo -F depends "$1" 2>/dev/null)"; then
        echo "error: $1 cannot be read: its dependencies are read from there" >&2
        return 1
    fi
    for dep in ${deps//,/ }; do
        case "${dep//-/_}" in
            nvidia | nvidia_modeset | nvidia_drm | nvidia_uvm) ;;
            *) printf '%s\n' "${dep}" ;;
        esac
    done
}
# Whether every dependency of the stock module PATH (nv_rs_stock_deps) can be loaded on kernel KVER: modprobe resolves
# it for that kernel without loading anything (--show-depends), and each module file it would insert is readable (its
# index can still name a file that was deleted since the last depmod) or it is built in. The Stage 1 hook loads them at
# boot (nv_rs_load_stock_deps) and stops before nvidia_rs when one is missing. Prints which and fails otherwise.
nv_rs_stock_deps_installed() { # nv_rs_stock_deps_installed KVER PATH
    local deps dep plan line found ko
    deps="$(nv_rs_stock_deps "$2")" || return 1
    for dep in ${deps}; do
        found=0
        if plan="$(modprobe --dry-run --show-depends --set-version="$1" "${dep}" 2> /dev/null)"; then
            found=1
            while IFS= read -r line; do
                case "${line}" in
                    "insmod "*)
                        ko="${line#insmod }"
                        ko="${ko%% *}"
                        [ -r "${ko}" ] || found=0
                        ;;
                    "builtin "*) ;;
                esac
            done <<< "${plan}"
            [ -n "${plan}" ] || found=0
        fi
        if [ "${found}" = 0 ]; then
            echo "error: ${dep}, a dependency of $2, cannot be loaded on $1 (modprobe --show-depends" \
                "--set-version=$1 ${dep}: not found, or a module file it names is missing); Stage 1 would stop" \
                "before loading nvidia_rs" >&2
            return 1
        fi
    done
}

nv_rs_load_stock_deps() { # nv_rs_load_stock_deps PATH (as nv_rs_stock_deps)
    local deps dep
    deps="$(nv_rs_stock_deps "$1")" || return 1
    for dep in ${deps}; do
        if ! modprobe "${dep}"; then
            echo "error: modprobe ${dep} (a dependency of $1) failed" >&2
            return 1
        fi
    done
}

# The compressed firmware suffixes kernel KVER's loader decompresses, one per line, as nv_rs_firmware_installed in
# kernel-open/nvidia/ga10x_adapter.c decides at build time: .zst with CONFIG_FW_LOADER_COMPRESS_ZSTD, .xz with
# CONFIG_FW_LOADER_COMPRESS_XZ (or CONFIG_FW_LOADER_COMPRESS before 5.19). Read from KVER's kernel configuration
# (/boot/config-KVER, the build tree's .config, or /proc/config.gz for the running kernel). Fails (1), printing nothing,
# when no configuration can be read: whether the kernel decompresses is then unknown, which is not the same as "no".
# NV_RS_FW_COMPRESSION (e.g. "zst xz", or empty) is the operator's statement instead of a configuration;
# NV_RS_KERNEL_CONFIG names the configuration for the offline tests.
nv_rs_fw_suffixes() { # nv_rs_fw_suffixes KVER
    local config="" candidate text major minor word
    if [ "${NV_RS_FW_COMPRESSION+set}" = set ]; then
        for word in ${NV_RS_FW_COMPRESSION}; do
            case "${word#.}" in zst | xz) printf '.%s\n' "${word#.}" ;; esac
        done
        return 0
    fi
    for candidate in "${NV_RS_KERNEL_CONFIG:-}" "/boot/config-$1" "/lib/modules/$1/build/.config" "/lib/modules/$1/config"; do
        if [ -n "${candidate}" ] && [ -r "${candidate}" ]; then config="${candidate}"; break; fi
    done
    if [ -n "${config}" ]; then
        text=$'\n'"$(cat "${config}" 2>/dev/null)" || return 1
    elif [ "$1" = "$(uname -r)" ] && [ -r /proc/config.gz ]; then
        text=$'\n'"$(gzip -dc /proc/config.gz 2>/dev/null)" || return 1
    else
        return 1
    fi
    [[ "${text}" == *$'\n'CONFIG_FW_LOADER_COMPRESS_ZSTD=y* ]] && echo .zst
    if [[ "${text}" == *$'\n'CONFIG_FW_LOADER_COMPRESS_XZ=y* ]]; then
        echo .xz
    elif [[ "${text}" == *$'\n'CONFIG_FW_LOADER_COMPRESS=y* ]]; then
        major="${1%%.*}" minor="${1#*.}" minor="${minor%%[!0-9]*}"
        if [[ "${major}" =~ ^[0-9]+$ ]] && [[ "${minor}" =~ ^[0-9]+$ ]] &&
           { [ "${major}" -lt 5 ] || { [ "${major}" = 5 ] && [ "${minor}" -lt 19 ]; }; }; then
            echo .xz
        fi
    fi
}

# Whether request_firmware finds RELATIVE_PATH for kernel KVER: first in firmware_class.path when it is set (the boot's
# command line: NV_RS_FW_CLASS_PATH when the caller set it, else the running kernel's parameter), then in
# the firmware root's updates/KVER, updates, KVER and the root itself (drivers/base/firmware_loader/main.c, fw_path),
# each as the file itself or in a compressed form KVER's loader decompresses (nv_rs_fw_suffixes).
# NV_RS_FIRMWARE_DIR overrides the root and NV_RS_FW_PATH_PARAM the parameter's file for the offline tests, whose
# sandbox cannot write /lib/firmware.
fw_file_exists() { # fw_file_exists KVER RELATIVE_PATH
    local dir suffix custom="" root="${NV_RS_FIRMWARE_DIR:-/lib/firmware}" suffixes
    # the installer sets NV_RS_FW_CLASS_PATH (empty: none) for the kernel it installs for; otherwise the running one's
    if [ "${NV_RS_FW_CLASS_PATH+set}" = set ]; then
        custom="${NV_RS_FW_CLASS_PATH}"
    else
        custom="$(cat "${NV_RS_FW_PATH_PARAM:-/sys/module/firmware_class/parameters/path}" 2>/dev/null || true)"
    fi
    # the kernel opens it from init's root, not from this script's working directory
    case "${custom}" in "" | /*) ;; *) custom="/${custom}" ;; esac
    local text known=1
    text="$(nv_rs_fw_suffixes "$1")" || known=0
    mapfile -t suffixes <<< "${text}"
    for dir in ${custom:+"${custom}"} "${root}/updates/$1" "${root}/updates" "${root}/$1" "${root}"; do
        for suffix in "" "${suffixes[@]}"; do
            if [ -r "${dir}/$2${suffix}" ]; then
                return 0
            fi
        done
    done
    # Only a compressed file, and whether KVER decompresses it is unknown: not "missing". Said so, and refused (2),
    # so the operator checks the kernel instead of the firmware.
    if [ "${known}" = 0 ]; then
        for dir in ${custom:+"${custom}"} "${root}/updates/$1" "${root}/updates" "${root}/$1" "${root}"; do
            for suffix in .zst .xz; do
                if [ -r "${dir}/$2${suffix}" ]; then
                    local option=XZ
                    [ "${suffix}" = .zst ] && option=ZSTD
                    echo "note: ${dir}/$2${suffix} is compressed, and whether kernel $1 decompresses ${suffix#.}" \
                        "firmware is unknown (no /boot/config-$1); install that configuration, or state it with" \
                        "NV_RS_FW_COMPRESSION=${suffix#.} if the kernel has CONFIG_FW_LOADER_COMPRESS_${option}=y" >&2
                    return 2
                fi
            done
        done
    fi
    return 1
}

# Prints the firmware files of the release that are missing (empty for 580: its files are checked per chip by
# the callers). 615: GSP-RM and its ucodes, both required on AD10x (src/nvidia/kernel/ga10x_gsp.rs,
# RmFetchGspRmImages), installed by the 615 driver itself.
nv_rs_release_fw_missing() { # nv_rs_release_fw_missing KVER FORM RELEASE
    local fw
    [ "$2" = 615 ] || return 0
    for fw in gsp_ga10x.bin ucodes_ga10x.bin; do
        nv_rs_fw_problem "$1" "nvidia/$3/${fw}" "nvidia/$3/${fw}"
    done
}

# Prints LABEL (with a leading space) when firmware RELATIVE is not usable on kernel KVER: missing, or present only
# compressed while whether KVER decompresses it is unknown (fw_file_exists status 2), which is said as such. Prints
# nothing when it is usable. Several RELATIVE paths are alternatives: usable when one is.
nv_rs_fw_problem() { # nv_rs_fw_problem KVER RELATIVE... LABEL
    local kver="$1" label="${*: -1}" rel rc unknown=0
    shift
    for rel in "${@:1:$#-1}"; do
        rc=0
        fw_file_exists "${kver}" "${rel}" || rc=$?
        case "${rc}" in
            0) return 0 ;;
            2) unknown=1 ;;
        esac
    done
    if [ "${unknown}" = 1 ]; then
        printf ' %s (only compressed; whether %s decompresses it is unknown)' "${label}" "${kver}"
    else
        printf ' %s (missing)' "${label}"
    fi
}

# Checks the 580 boot ucodes a cold boot of PCI_BDF's chip needs, whatever the release (the AD10x SEC2 scrubber with
# the GSP bootloader and booters, the Blackwell GSP-FMC; src/nvidia/kernel/ga10x_gsp.rs). Prints what is missing and
# how to extract it and fails, unless NV_RS_ALLOW_MISSING_FW=1. WHAT says what the caller would do next.
# NV_RS_PCI_SYSFS overrides the PCI device directory (the offline tests).
nv_rs_boot_ucode_ok() { # nv_rs_boot_ucode_ok KVER PCI_BDF DRIVER_VER REPO_ROOT WHAT
    local dev_file="${NV_RS_PCI_SYSFS:-/sys/bus/pci/devices}/$2/device" dev_hex dev chip kind what missing="" fw hint
    [ -r "${dev_file}" ] || return 0
    dev_hex="$(cat "${dev_file}" 2>/dev/null || echo 0)"
    dev=$((dev_hex))
    if [ "${dev}" -ge $((0x2680)) ] && [ "${dev}" -le $((0x28ff)) ]; then
        chip=ad102 kind="Ada Lovelace" what="GSP boot/scrubber"
        for fw in bootloader-580.bin booter_load-580.bin booter_unload-580.bin; do
            missing+="$(nv_rs_fw_problem "$1" "nvidia/ad102/gsp/${fw}" "${fw}")"
        done
        missing+="$(nv_rs_fw_problem "$1" nvidia/ad102/gsp/scrubber-580.bin nvidia/ad102/sec2/scrubber-580.bin \
            scrubber-580.bin)"
    elif { [ "${dev}" -ge $((0x2b80)) ] && [ "${dev}" -le $((0x2dff)) ]; } ||
         { [ "${dev}" -ge $((0x2f00)) ] && [ "${dev}" -le $((0x2fff)) ]; }; then
        chip=gb202 kind="Blackwell" what="GSP-FMC"
        for fw in bootloader-580.bin fmc-580.bin; do
            missing+="$(nv_rs_fw_problem "$1" "nvidia/gb202/gsp/${fw}" "${fw}")"
        done
    fi
    [ -n "${missing}" ] || return 0
    hint="/usr/src/nvidia-$3/nvidia/nv-kernel.o_binary"
    if [ "${3#580}" = "$3" ] || [ ! -r "${hint}" ]; then
        hint="$(find /usr/src -maxdepth 3 -path '/usr/src/nvidia-580*/nvidia/nv-kernel.o_binary' 2>/dev/null | head -n 1 || true)"
        [ -n "${hint}" ] || hint="/usr/src/nvidia-580.178.04/nvidia/nv-kernel.o_binary"
    fi
    echo "error: ${kind} GPU ($2, dev=${dev_hex}) cannot use its cold-boot ucode in /lib/firmware/nvidia/${chip}/:${missing}" >&2
    echo "       Extract the 580 ${kind} ${what} ucode before $5:" >&2
    echo "         sudo python3 $4/tools/extract_gsp_boot_ucode.py --rm-object \"${hint}\" --chip ${chip} --out-dir /lib/firmware/nvidia" >&2
    if [ "${NV_RS_ALLOW_MISSING_FW:-0}" = 1 ]; then
        echo "       NV_RS_ALLOW_MISSING_FW=1: going on without it" >&2
        return 0
    fi
    echo "       Stage 1 cannot cold-boot the GPU without it (set NV_RS_ALLOW_MISSING_FW=1 to override)." >&2
    return 1
}

# --- The machine around the desktop: init system, display manager, module signatures ---
# Ubuntu runs systemd and GDM with Secure Boot and a MOK; Void Linux runs runit and its display manager as a runit
# service. The scripts differ only in how the boot hook is started, how the display manager is stopped and
# started, and whether the modules must be signed.

# Under runit the boot hook is started from a core service of its own: runit stage 1 (/etc/runit/1) sources every
# /etc/runit/core-services/*.sh once udev and the file systems are up, and stage 2 starts the display manager after
# that. /etc/rc.local stays as the administrator left it.
# shellcheck disable=SC2034 # read by the scripts that source this file
NV_RS_RUNIT_HOOK=/etc/runit/core-services/99-nvidia-rs-boot.sh

# install_desktop_boot.sh, uninstall_desktop_boot.sh and reload_stage1.sh share the boot hook, the menu and the
# installed nvidia_rs modules: one runs at a time (an exclusive lock held until the script exits), so none removes
# or replaces what another has just published.
nv_rs_desktop_lock() {
    exec 9> /run/nvidia-rs-desktop.lock || return 1
    if ! flock -n 9; then
        echo "error: another install_desktop_boot.sh / uninstall_desktop_boot.sh / reload_stage1.sh is running" >&2
        return 1
    fi
}

NV_RS_BOOT_HOOK=/usr/local/sbin/nvidia-rs-boot.sh
# Prints the form the installed boot hook loads and, for 615, its release ("580 " or "615 615.71.09"); nothing
# without a hook. Read from the hook's own assignments, which install_desktop_boot.sh writes with printf %q (FORM=
# and, for 615, DRIVER_VER=); the hook is never executed. A hook without FORM= was written by the 580-only scripts.
nv_rs_hook_release() {
    local form ver=""
    [ -f "${NV_RS_BOOT_HOOK}" ] || return 0
    form="$(sed -n 's/^FORM=\([0-9][0-9]*\)$/\1/p' "${NV_RS_BOOT_HOOK}" | head -n 1)"
    form="${form:-580}"
    if [ "${form}" = 615 ]; then
        ver="$(sed -n 's/^DRIVER_VER=\([0-9][0-9.]*\)$/\1/p' "${NV_RS_BOOT_HOOK}" | head -n 1)"
    fi
    printf '%s %s\n' "${form}" "${ver}"
}

# Prints the kernel release the installed boot hook was written for (its INSTALL_KVER=), nothing without one.
nv_rs_hook_kernel() {
    [ -f "${NV_RS_BOOT_HOOK}" ] || return 0
    sed -n 's/^INSTALL_KVER=\(.*\)$/\1/p' "${NV_RS_BOOT_HOOK}" | head -n 1
}

# Prints the GPU the installed boot hook binds (its PCI_BDF=), nothing without one.
nv_rs_hook_target() {
    [ -f "${NV_RS_BOOT_HOOK}" ] || return 0
    sed -n 's/^PCI_BDF=\(.*\)$/\1/p' "${NV_RS_BOOT_HOOK}" | head -n 1
}

# 0 when an installed boot hook loads another form than FORM, or for 615 another release than RELEASE: it would
# refuse a bridge of FORM/RELEASE. Sets HOOK_FORM and HOOK_VER (empty without a hook).
nv_rs_hook_differs() { # nv_rs_hook_differs FORM RELEASE
    read -r HOOK_FORM HOOK_VER <<< "$(nv_rs_hook_release)"
    [ -n "${HOOK_FORM}" ] || return 1
    [ "${HOOK_FORM}" != "$1" ] || { [ "$1" = 615 ] && [ "${HOOK_VER}" != "$2" ]; }
}

# 0 when an installed 580 boot hook does not know how to resolve stock modules under STOCK_DIR
# (e.g. an older hook that only searches kernel/nvidia-580-open on a host using nvidia-580srv-open
# or proprietary nvidia-580). Matches complete directory tokens so nvidia-580 never matches nvidia-580-open.
nv_rs_hook_missing_580_dir() { # nv_rs_hook_missing_580_dir STOCK_DIR
    [ -f "${NV_RS_BOOT_HOOK}" ] || return 1
    [ "$1" = "nvidia-580-open" ] && return 1
    ! grep -Eq -- "(^|[[:space:]/\"'])$1([[:space:]/\"';]|$)" "${NV_RS_BOOT_HOOK}"
}

# 0 when a kernel-loadable GSP-RM firmware file for VER matching PCI_BDF's chip family is
# found by fw_file_exists; 2 when only a compressed file exists and kernel decompression
# support is unknown (preserving fw_file_exists's note on stderr); 1 when absent.
# Maps 580.x driver versions onto the exact GSP-RM release directory the R580 runtime loads
# (`580.196.07` for 580.196.07 except GA100 whose bundled Booters are 580.178.04-only, and
# `580.178.04` for all other 580.x releases; see ga10x_gsp.rs and gsp_ucode.rs).
nv_rs_gsp_image_present() { # nv_rs_gsp_image_present KVER VER PCI_BDF
    local kver="$1" ver="$2" bdf="$3" fw_ver="$2" dev_id=0 name rc unknown=0
    local dev_file="${NV_RS_PCI_SYSFS:-/sys/bus/pci/devices}/${bdf}/device"
    local names=(gsp_ga10x.bin gsp_tu10x.bin)
    case "${ver}" in
        580.196.07) fw_ver="580.196.07" ;;
        580.*)      fw_ver="580.178.04" ;;
    esac
    if [ -r "${dev_file}" ]; then
        dev_id=$(( $(cat "${dev_file}" 2>/dev/null || echo 0) ))
        if [ "${dev_id}" -ge $((0x2080)) ] && [ "${dev_id}" -le $((0x20ff)) ]; then
            names=(gsp_tu10x.bin)
            [ "${fw_ver}" = "580.196.07" ] && fw_ver="580.178.04"
        elif [ "${dev_id}" -ge $((0x1e00)) ] && [ "${dev_id}" -le $((0x21ff)) ]; then
            names=(gsp_tu10x.bin)
        elif [ "${dev_id}" -ge $((0x2200)) ]; then
            names=(gsp_ga10x.bin)
        fi
    fi
    for name in "${names[@]}"; do
        rc=0
        fw_file_exists "${kver}" "nvidia/${fw_ver}/${name}" || rc=$?
        if [ "${rc}" -eq 0 ]; then
            return 0
        elif [ "${rc}" -eq 2 ]; then
            # Stock path exists compressed with unknown kernel decompression;
            # match firmware_store.h (only falls back to nvdriver/ on -ENOENT).
            unknown=1
            continue
        fi
        rc=0
        fw_file_exists "${kver}" "nvdriver/${fw_ver}/${name}" || rc=$?
        case "${rc}" in
            0) return 0 ;;
            2) unknown=1 ;;
        esac
    done
    [ "${unknown}" = 1 ] && return 2
    return 1
}

# 0 when the nvidia_rs entries the menu offers are withdrawn before an install of FORM/RELEASE for kernel KVER
# replaces anything: the installed hook would refuse what the install puts in its place (nv_rs_hook_differs), there is
# no hook (an interrupted uninstall removes it first: the entries left have no known owner and may select a kernel the
# new hook refuses), or both are 615 and the hook was written for another kernel (a 615 hook loads nothing in a kernel
# other than its INSTALL_KVER, whose stock modules it pins). A 580 hook loads from the booted kernel's module tree
# whatever kernel it was written for, so the entries of another kernel keep working with the hook a 580 install
# writes and stay published until its final regeneration, as long as that hook binds the same GPU (PCI_BDF): with
# another target an entry of another kernel would run a hook that may not bind there, so they are withdrawn. Sets
# HOOK_FORM, HOOK_VER, HOOK_KVER and HOOK_TARGET.
nv_rs_entries_withdrawn() { # nv_rs_entries_withdrawn FORM RELEASE KVER PCI_BDF
    HOOK_KVER="$(nv_rs_hook_kernel)"
    HOOK_TARGET="$(nv_rs_hook_target)"
    if nv_rs_hook_differs "$1" "$2" || [ ! -f "${NV_RS_BOOT_HOOK}" ]; then
        return 0
    fi
    if [ "$1" = 580 ]; then
        [ "${HOOK_TARGET}" != "$4" ]
    else
        [ "${HOOK_KVER}" != "$3" ] || [ "${HOOK_TARGET}" != "$4" ]
    fi
}

nv_rs_init_system() { # prints systemd or runit
    if [ -d /run/systemd/system ]; then
        echo systemd
    elif [ -d /run/runit ] || [ "$(readlink /sbin/init 2>/dev/null)" = runit-init ]; then
        echo runit
    else
        echo "error: neither systemd nor runit runs this machine" >&2
        return 1
    fi
}

# The display manager service: gdm3 under systemd; under runit the first enabled one in /var/service.
nv_rs_dm_service() { # nv_rs_dm_service INIT
    local dm
    case "$1" in
        systemd) echo gdm3 ;;
        runit)
            for dm in sddm gdm lightdm lxdm greetd ly; do
                if [ -e "/var/service/${dm}" ]; then
                    echo "${dm}"
                    return 0
                fi
            done
            echo "error: no display manager service enabled in /var/service" >&2
            return 1
            ;;
        *) echo "error: unknown init system '$1'" >&2; return 1 ;;
    esac
}

nv_rs_dm() { # nv_rs_dm INIT is-active|stop|start SERVICE
    case "$1:$2" in
        systemd:is-active) systemctl is-active --quiet "$3" ;;
        systemd:stop | systemd:start) systemctl "$2" "$3" ;;
        runit:is-active) sv status "$3" 2>/dev/null | grep -q '^run:' ;;
        runit:stop | runit:start) sv "$2" "$3" ;;
        *) echo "error: nv_rs_dm $*" >&2; return 1 ;;
    esac
}

# Prints the running kernel's lockdown file (securityfs brackets the active level, e.g. "none [integrity]
# confidentiality"), read from /sys/kernel/security or, when securityfs is not mounted there, from a private securityfs
# mount; prints "absent" when securityfs is readable but has no lockdown file (no lockdown LSM), and nothing when
# securityfs cannot be read at all.
nv_rs_lockdown_state() {
    local mnt
    if [ -r /sys/kernel/security/lockdown ]; then
        cat /sys/kernel/security/lockdown
        return 0
    fi
    if [ -d /sys/kernel/security ] && grep -qs ' /sys/kernel/security securityfs ' /proc/mounts; then
        echo absent
        return 0
    fi
    mnt="$(mktemp -d /run/nvidia-rs-securityfs.XXXXXX 2>/dev/null)" || return 0
    if mount -t securityfs securityfs "${mnt}" 2>/dev/null; then
        if [ -r "${mnt}/lockdown" ]; then cat "${mnt}/lockdown"; else echo absent; fi
        umount "${mnt}" 2>/dev/null || true
    fi
    rmdir "${mnt}" 2>/dev/null || true
}

# 0 when the running kernel loads only signed modules, or when that cannot be established: module.sig_enforce, an
# active lockdown at integrity or above (module_sig_check: LOCKDOWN_MODULE_SIGNATURE), a lockdown state that cannot be
# read (securityfs neither mounted nor mountable), or Secure Boot.
nv_rs_signature_required() {
    local sb
    if [ "$(cat /sys/module/module/parameters/sig_enforce 2>/dev/null)" = Y ]; then
        return 0
    fi
    case "$(nv_rs_lockdown_state)" in
        *"[none]"* | absent) ;;
        *) return 0 ;;
    esac
    # mokutil's answer when it gives one; when it fails (no EFI variable access, no shim), the EFI variable itself
    if command -v mokutil >/dev/null 2>&1 && sb="$(mokutil --sb-state 2>/dev/null)"; then
        case "${sb}" in
            *'SecureBoot enabled'*) return 0 ;;
            *) return 1 ;;
        esac
    fi
    sb="$(od -An -tu1 -j4 -N1 /sys/firmware/efi/efivars/SecureBoot-8be4df61-93ca-11d2-aa0d-00e098032b8c \
        2>/dev/null | tr -d ' ')"
    [ "${sb}" = 1 ]
}

# The words GRUB's `linux` command receives from its argument text TEXT, in NV_RS_GRUB_WORDS, as GRUB evaluates them
# (grub-core/script/yylex.l and grub_script_arglist_to_argv in script/execute.c): blanks (space, tab) separate words,
# a word that starts with # starts a comment to the end of the line; single quotes keep their text, double quotes
# take \$ \\ \" (and drop \newline), keep any other backslash; outside quotes \c is c. Quoted text is wildcard-escaped
# and the whole word unescaped again (\xHH stays), so quoted text arrives unchanged. Sets NV_RS_GRUB_WHY and fails (2)
# for text
# whose words depend on GRUB's state when the entry boots, which this cannot know: a variable ($, also in double
# quotes), an unterminated quote, a line break or a trailing backslash, the control characters | & ; < > { }, and a
# word GRUB may expand as a path pattern (it starts with / ( or * and has a wildcard or a backslash: commands/
# wildcard.c, whose unescape differs in \xHH at the end).
nv_rs_grub_words() { # nv_rs_grub_words TEXT
    local LC_ALL=C s="$1" i=0 j n c q e w
    n=${#s}
    NV_RS_GRUB_WORDS=()
    NV_RS_GRUB_WHY=""
    while :; do
        while [ "${i}" -lt "${n}" ] && [[ "${s:i:1}" == [$' \t'] ]]; do i=$((i + 1)); done
        if [ "${i}" -ge "${n}" ] || [ "${s:i:1}" = "#" ]; then return 0; fi
        e=""
        while [ "${i}" -lt "${n}" ]; do
            c="${s:i:1}"
            q=""
            case "${c}" in
                ' ' | $'\t') break ;;
                \\)
                    if [ $((i + 1)) -ge "${n}" ] || [ "${s:i+1:1}" = $'\n' ]; then
                        NV_RS_GRUB_WHY="a trailing backslash"
                        return 2
                    fi
                    e+="${s:i:2}"
                    i=$((i + 2))
                    continue
                    ;;
                "'")
                    j=$((i + 1))
                    while [ "${j}" -lt "${n}" ] && [ "${s:j:1}" != "'" ]; do q+="${s:j:1}"; j=$((j + 1)); done
                    if [ "${j}" -ge "${n}" ]; then NV_RS_GRUB_WHY="an unterminated quote"; return 2; fi
                    i=$((j + 1))
                    ;;
                '"')
                    j=$((i + 1))
                    while :; do
                        if [ "${j}" -ge "${n}" ]; then NV_RS_GRUB_WHY="an unterminated quote"; return 2; fi
                        c="${s:j:1}"
                        case "${c}" in
                            '"') break ;;
                            '$') NV_RS_GRUB_WHY="a GRUB variable"; return 2 ;;
                            \\)
                                case "${s:j+1:1}" in
                                    '$' | '"' | \\) q+="${s:j+1:1}"; j=$((j + 2)); continue ;;
                                    $'\n') j=$((j + 2)); continue ;;
                                esac
                                ;;
                        esac
                        q+="${c}"
                        j=$((j + 1))
                    done
                    i=$((j + 1))
                    ;;
                '$') NV_RS_GRUB_WHY="a GRUB variable"; return 2 ;;
                '|' | '&' | ';' | '<' | '>' | '{' | '}' | $'\n') NV_RS_GRUB_WHY="GRUB syntax (${c@Q})"; return 2 ;;
                *)
                    e+="${c}"
                    i=$((i + 1))
                    continue
                    ;;
            esac
            # wildcard_escape: \ * ? escaped, \xHH kept
            j=0
            while [ "${j}" -lt "${#q}" ]; do
                c="${q:j:1}"
                if [ "${c}" = \\ ] && [[ "${q:j+1:3}" == x[0-9a-fA-F][0-9a-fA-F] ]]; then
                    e+="${q:j:4}"
                    j=$((j + 4))
                    continue
                fi
                case "${c}" in \\ | '*' | '?') e+=\\ ;; esac
                e+="${c}"
                j=$((j + 1))
            done
        done
        if [[ "${e}" == [/\(*]* && "${e}" == *[\\*?]* ]]; then
            NV_RS_GRUB_WHY="a GRUB path pattern (${e@Q})"
            return 2
        fi
        # wildcard_unescape: \c is c, \xHH stays
        w=""
        j=0
        while [ "${j}" -lt "${#e}" ]; do
            c="${e:j:1}"
            if [ "${c}" = \\ ]; then
                if [[ "${e:j+1:3}" == x[0-9a-fA-F][0-9a-fA-F] ]]; then
                    w+="${e:j:4}"
                    j=$((j + 4))
                    continue
                fi
                j=$((j + 1))
                c="${e:j:1}"
            fi
            w+="${c}"
            j=$((j + 1))
        done
        NV_RS_GRUB_WORDS+=("${w}")
    done
}

# The kernel command line GRUB's `linux` command builds from the words WORD... (the image first): BOOT_IMAGE= and the
# words separated by spaces, each \ ' " escaped with a backslash (\xHH stays) and a word with a space in double quotes
# (grub_create_loader_cmdline, grub-core/lib/cmdline.c; loader/i386/linux.c).
nv_rs_grub_loader_cmdline() { # nv_rs_grub_loader_cmdline WORD...
    local LC_ALL=C w out="BOOT_IMAGE=" sep="" j c x
    for w in "$@"; do
        x=""
        j=0
        while [ "${j}" -lt "${#w}" ]; do
            c="${w:j:1}"
            if [ "${c}" = \\ ] && [[ "${w:j+1:3}" == x[0-9a-fA-F][0-9a-fA-F] ]]; then
                x+="${w:j:4}"
                j=$((j + 4))
                continue
            fi
            case "${c}" in \\ | "'" | '"') x+=\\ ;; esac
            x+="${c}"
            j=$((j + 1))
        done
        case "${w}" in *' '*) x="\"${x}\"" ;; esac
        out+="${sep}${x}"
        sep=" "
    done
    printf '%s' "${out}"
}

# The kernel's parameters on command line CMDLINE, in order, into NV_RS_KERNEL_PARAM_NAMES, NV_RS_KERNEL_PARAM_VALUES
# and NV_RS_KERNEL_PARAM_HAS_VALUE (1 when the argument has an =). The arguments are split as the kernel splits them
# (next_arg, lib/cmdline.c: spaces as isspace reads them, Latin-1 0xa0 included; double quotes group, one around the
# argument and one around the value are dropped) up to the first bare --, after which they belong to init
# (parse_args, kernel/params.c).
nv_rs_kernel_params() { # nv_rs_kernel_params CMDLINE
    local LC_ALL=C s="$1" n p=0 i c start quoted inq equals arg cut vs param value has_value sp=$' \t\n\v\f\r\xa0'
    NV_RS_KERNEL_PARAM_NAMES=()
    NV_RS_KERNEL_PARAM_VALUES=()
    NV_RS_KERNEL_PARAM_HAS_VALUE=()
    n=${#s}
    while :; do
        while [ "${p}" -lt "${n}" ] && [[ "${sp}" == *"${s:p:1}"* ]]; do p=$((p + 1)); done
        [ "${p}" -lt "${n}" ] || return 0
        quoted=0
        inq=0
        if [ "${s:p:1}" = '"' ]; then
            p=$((p + 1))
            quoted=1
            inq=1
        fi
        start=${p}
        i=0
        equals=0
        while [ $((start + i)) -lt "${n}" ]; do
            c="${s:start+i:1}"
            if [ "${inq}" = 0 ] && [[ "${sp}" == *"${c}"* ]]; then break; fi
            if [ "${equals}" = 0 ] && [ "${c}" = = ]; then equals=${i}; fi
            if [ "${c}" = '"' ]; then inq=$((1 - inq)); fi
            i=$((i + 1))
        done
        arg="${s:start:i}"
        p=$((start + i + 1))
        cut=${i}
        if [ "${equals}" = 0 ]; then
            has_value=0
        else
            has_value=1
            vs=$((equals + 1))
            if [ "${arg:vs:1}" = '"' ]; then
                vs=$((vs + 1))
                if [ "${arg:i-1:1}" = '"' ]; then cut=$((i - 1)); fi
            fi
        fi
        if [ "${quoted}" = 1 ] && [ "${i}" -gt 0 ] && [ "${arg:i-1:1}" = '"' ]; then cut=$((i - 1)); fi
        if [ "${has_value}" = 0 ]; then
            param="${arg:0:cut}"
            [ "${param}" != "--" ] || return 0
            value=""
        else
            param="${arg:0:equals}"
            value=""
            if [ "${cut}" -gt "${vs}" ]; then value="${arg:vs:cut-vs}"; fi
        fi
        NV_RS_KERNEL_PARAM_NAMES+=("${param}")
        NV_RS_KERNEL_PARAM_VALUES+=("${value}")
        NV_RS_KERNEL_PARAM_HAS_VALUE+=("${has_value}")
    done
}

# Prints the first parameter of the kernel command line CMDLINE that makes that boot load only signed modules, and
# fails (1) when there is none. The parameters are the kernel's (nv_rs_kernel_params). Names compare with - and _
# alike (parameq). Enforcing: module.sig_enforce, bare (true) or with a value kstrtobool reads as true; it is
# bool_enable_only, so a later false does not clear it (kernel/module/signing.c, kernel/params.c); or
# lockdown=integrity|confidentiality (security/lockdown/lockdown.c; module_sig_check refuses unsigned modules from
# integrity up).
nv_rs_kernel_cmdline_enforces_signatures() { # nv_rs_kernel_cmdline_enforces_signatures CMDLINE
    local k param value has_value
    local -a NV_RS_KERNEL_PARAM_NAMES=() NV_RS_KERNEL_PARAM_VALUES=() NV_RS_KERNEL_PARAM_HAS_VALUE=()
    nv_rs_kernel_params "$1"
    for k in "${!NV_RS_KERNEL_PARAM_NAMES[@]}"; do
        param="${NV_RS_KERNEL_PARAM_NAMES[k]}"
        value="${NV_RS_KERNEL_PARAM_VALUES[k]}"
        has_value="${NV_RS_KERNEL_PARAM_HAS_VALUE[k]}"
        case "${param//-/_}" in
            module.sig_enforce)
                if [ "${has_value}" = 1 ]; then
                    case "${value}" in [eEyYtT1]* | [oO][nN]*) ;; *) continue ;; esac
                fi
                ;;
            lockdown)
                [ "${has_value}" = 1 ] || continue
                case "${value}" in integrity | confidentiality) ;; *) continue ;; esac
                ;;
            *) continue ;;
        esac
        if [ "${has_value}" = 1 ]; then printf '%s=%s\n' "${param}" "${value}"; else printf '%s\n' "${param}"; fi
        return 0
    done
    return 1
}

# Prints the first kernel parameter that makes a boot of the GRUB `linux` command with the argument text TEXT (the
# image first, as on the entry's linux line) load only signed modules, and fails (1) when there is none: the text as
# GRUB evaluates it (nv_rs_grub_words), the command line GRUB builds from it (nv_rs_grub_loader_cmdline), the
# parameters the kernel reads from that (nv_rs_kernel_cmdline_enforces_signatures). Prints why and fails (2) when
# the text cannot be evaluated without booting it. Secure Boot and CONFIG_MODULE_SIG_FORCE are not on the command
# line: nv_rs_signature_required reads them from the running kernel, the one the entries boot.
nv_rs_cmdline_enforces_signatures() { # nv_rs_cmdline_enforces_signatures TEXT
    local -a NV_RS_GRUB_WORDS=()
    local NV_RS_GRUB_WHY=""
    if ! nv_rs_grub_words "$1"; then
        printf '%s\n' "${NV_RS_GRUB_WHY}"
        return 2
    fi
    nv_rs_kernel_cmdline_enforces_signatures "$(nv_rs_grub_loader_cmdline "${NV_RS_GRUB_WORDS[@]}")"
}

# Prints the firmware_class.path a boot of the GRUB `linux` command with the argument text TEXT sets (empty when none),
# evaluated as nv_rs_cmdline_enforces_signatures evaluates it. A later value replaces an earlier one, but only one the
# kernel accepts: the parameter is a 256-byte module_param_string (drivers/base/firmware_loader/main.c), whose
# param_set_copystring refuses a value of 256 bytes or more and keeps the one before. A relative path is resolved
# from the root, as the kernel opens firmware from init's root (kernel_read_file_from_path_initns). Fails (2) when the
# text cannot be evaluated without booting it.
nv_rs_cmdline_firmware_path() { # nv_rs_cmdline_firmware_path TEXT
    local -a NV_RS_GRUB_WORDS=() NV_RS_KERNEL_PARAM_NAMES=() NV_RS_KERNEL_PARAM_VALUES=() NV_RS_KERNEL_PARAM_HAS_VALUE=()
    local NV_RS_GRUB_WHY="" k path="" value
    nv_rs_grub_words "$1" || return 2
    nv_rs_kernel_params "$(nv_rs_grub_loader_cmdline "${NV_RS_GRUB_WORDS[@]}")"
    for k in "${!NV_RS_KERNEL_PARAM_NAMES[@]}"; do
        if [ "${NV_RS_KERNEL_PARAM_NAMES[k]//-/_}" = firmware_class.path ] && [ "${NV_RS_KERNEL_PARAM_HAS_VALUE[k]}" = 1 ]; then
            value="${NV_RS_KERNEL_PARAM_VALUES[k]}"
            if [ "$(LC_ALL=C; printf '%s' "${#value}")" -lt 256 ]; then
                path="${value}"
            fi
        fi
    done
    case "${path}" in "" | /*) ;; *) path="/${path}" ;; esac
    printf '%s' "${path}"
}

# Adds to NV_RS_ENTRY_CMDLINES the argument text of the linux command (the image first, as GRUB reads it:
# nv_rs_cmdline_enforces_signatures) of each nvidia_rs desktop entry (nv_rs_desktop=) of the menu GRUB boots and of
# the managed source its next regeneration publishes: the entries that load the installed modules. The text is kept
# as written, without the command word: quoting and blanks are GRUB's to evaluate. GRUB reads a command on as long as
# a line ends in an unescaped backslash (an odd number of them), so the lines of such a command are taken together,
# with their backslash and line break, which nv_rs_cmdline_enforces_signatures evaluates as GRUB does or refuses. A
# comment line (its first word begins with #) ends at its line break whatever it ends in, as GRUB's does.
# Fails with a message when a menu file exists but cannot be read: a scan that missed its entries would let the
# unsigned opt-out pass an entry that enforces signatures. A scan without managed entries adds nothing and succeeds.
nv_rs_add_published_cmdlines() {
    local file
    for file in "${NV_RS_GRUB_CFG:-}" /boot/grub/grub.cfg /boot/grub2/grub.cfg /etc/grub.d/42_nvidia_rs; do
        if [ -z "${file}" ] || [ ! -f "${file}" ]; then continue; fi
        if ! nv_rs_add_published_from "${file}" 2>/dev/null; then
            echo "error: cannot read ${file}, whose boot entries may load these modules" >&2
            return 1
        fi
    done
}

# nv_rs_add_published_cmdlines for one menu file; fails when FILE cannot be opened.
nv_rs_add_published_from() { # nv_rs_add_published_from FILE
    local line cmd="" more=0 trail
    {
        while IFS= read -r line || [ -n "${line}" ]; do
            if [ "${more}" = 1 ]; then
                cmd+=$'\n'"${line}"
            else
                cmd="${line}"
                if [[ "${line}" =~ ^[[:blank:]]*# ]]; then
                    continue
                fi
            fi
            trail="${line##*[!\\]}"
            if [ $((${#trail} % 2)) = 1 ]; then
                more=1
                continue
            fi
            more=0
            nv_rs_add_published_command "${cmd}"
        done
        # a command whose last line ends in a backslash still counts
        if [ "${more}" = 1 ]; then nv_rs_add_published_command "${cmd}"; fi
    } < "${file}"
}

# Adds the argument text of the GRUB command CMD (its lines joined) when it is a linux command of an nvidia_rs entry.
nv_rs_add_published_command() { # nv_rs_add_published_command CMD
    local rest="${1#"${1%%[![:blank:]]*}"}" word
    word="${rest%%[[:space:]]*}"
    case "${word}" in
        linux | linux16 | linuxefi) ;;
        *) return 0 ;;
    esac
    [[ "$1" == *nv_rs_desktop=* ]] || return 0
    rest="${rest#"${word}"}"
    NV_RS_ENTRY_CMDLINES+=("${rest#"${rest%%[![:blank:]]*}"}")
}

# The linux-command argument text (nv_rs_cmdline_enforces_signatures) of the boot entries that load the modules the
# caller installs: the ones it publishes and nv_rs_add_published_cmdlines. Set by the caller before
# nv_rs_unsigned_allowed.
NV_RS_ENTRY_CMDLINES=()

# Signing is required. NV_RS_ALLOW_UNSIGNED=1 is the operator's explicit statement that the modules may stay
# unsigned: it is honored only on a running kernel that loads unsigned modules (nv_rs_signature_required), and only
# when no boot entry that loads these modules (NV_RS_ENTRY_CMDLINES) enforces signatures on its kernel command line
# (nv_rs_cmdline_enforces_signatures), nor has a linux line whose evaluation depends on GRUB's state at boot. Prints
# why and fails when unsigned modules are not allowed; the callers stop then, before anything is replaced.
nv_rs_unsigned_allowed() {
    local cmdline enforcing rc
    [ "${NV_RS_ALLOW_UNSIGNED:-0}" = 1 ] || return 1
    if nv_rs_signature_required; then
        echo "error: NV_RS_ALLOW_UNSIGNED=1, but the running kernel loads only signed modules" \
            "(module.sig_enforce, lockdown or Secure Boot)" >&2
        return 1
    fi
    for cmdline in "${NV_RS_ENTRY_CMDLINES[@]}"; do
        rc=0
        enforcing="$(nv_rs_cmdline_enforces_signatures "${cmdline}")" || rc=$?
        if [ "${rc}" = 0 ]; then
            echo "error: NV_RS_ALLOW_UNSIGNED=1, but a boot entry that loads these modules enforces signatures" \
                "(${enforcing} on its kernel command line): sign the modules (MOK_KEY/MOK_CERT) and run without" \
                "NV_RS_ALLOW_UNSIGNED, or remove it from GRUB_CMDLINE_LINUX* and regenerate the menu" >&2
            return 1
        elif [ "${rc}" != 1 ]; then
            echo "error: NV_RS_ALLOW_UNSIGNED=1, but whether a boot entry that loads these modules enforces" \
                "signatures depends on how GRUB evaluates its linux line (${enforcing}): sign the modules" \
                "(MOK_KEY/MOK_CERT) and run without NV_RS_ALLOW_UNSIGNED" >&2
            return 1
        fi
    done
}

# Selects how the GRUB menu is regenerated, before anything is changed: update-grub where the distribution has it
# (Debian/Ubuntu; Void ships one too; it writes /boot/grub/grub.cfg, which that GRUB reads), else grub-mkconfig (or
# grub2-mkconfig) writing the configuration file GRUB reads. That file must be unambiguous: with both
# /boot/grub/grub.cfg and /boot/grub2/grub.cfg present, writing the one GRUB does not read would let an uninstall remove
# the hook while the active menu still offers its entries, so the operator names it (NV_RS_GRUB_MENU). Sets
# NV_RS_GRUB_CFG and NV_RS_GRUB_MKCONFIG (empty for update-grub); fails when there is neither tool, no menu, or two.
nv_rs_grub_select() {
    local mk cfg
    local -a menus=()
    NV_RS_GRUB_MKCONFIG=""
    if command -v update-grub >/dev/null 2>&1; then
        NV_RS_GRUB_CFG=/boot/grub/grub.cfg
        return 0
    fi
    for mk in grub-mkconfig grub2-mkconfig; do
        if command -v "${mk}" >/dev/null 2>&1; then
            NV_RS_GRUB_MKCONFIG="${mk}"
            break
        fi
    done
    if [ -z "${NV_RS_GRUB_MKCONFIG}" ]; then
        echo "error: no update-grub, and no grub-mkconfig/grub2-mkconfig" >&2
        return 1
    fi
    for cfg in /boot/grub/grub.cfg /boot/grub2/grub.cfg; do
        if [ -f "${cfg}" ]; then menus+=("${cfg}"); fi
    done
    if [ -n "${NV_RS_GRUB_MENU:-}" ]; then
        for cfg in "${menus[@]}"; do
            if [ "${cfg}" = "${NV_RS_GRUB_MENU}" ]; then
                NV_RS_GRUB_CFG="${cfg}"
                return 0
            fi
        done
        echo "error: NV_RS_GRUB_MENU=${NV_RS_GRUB_MENU} is not an existing /boot/grub/grub.cfg or /boot/grub2/grub.cfg" >&2
        return 1
    fi
    case "${#menus[@]}" in
        1)
            NV_RS_GRUB_CFG="${menus[0]}"
            return 0
            ;;
        0) echo "error: ${NV_RS_GRUB_MKCONFIG} found, but no /boot/grub/grub.cfg or /boot/grub2/grub.cfg" >&2 ;;
        *)
            echo "error: both /boot/grub/grub.cfg and /boot/grub2/grub.cfg exist; set NV_RS_GRUB_MENU to the one GRUB" \
                "boots from (its prefix: grub-editenv list, or the 'prefix' GRUB shows), nothing was changed" >&2
            ;;
    esac
    return 1
}

# Regenerates the GRUB menu the way nv_rs_grub_select chose.
nv_rs_grub_update() {
    if [ -z "${NV_RS_GRUB_MKCONFIG}" ]; then
        update-grub
    else
        "${NV_RS_GRUB_MKCONFIG}" -o "${NV_RS_GRUB_CFG}"
    fi
}

# Signs the modules with tools/sign_modules.sh. A missing signing key is an error unless nv_rs_unsigned_allowed.
nv_rs_sign_modules() { # nv_rs_sign_modules REPO_ROOT KO...
    local root="$1" optional=0
    shift
    if nv_rs_unsigned_allowed 2>/dev/null; then
        optional=1
    fi
    NV_RS_SIGN_OPTIONAL="${optional}" bash "${root}/tools/sign_modules.sh" "$@"
}
