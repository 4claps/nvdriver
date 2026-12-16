#!/bin/bash
# One-shot trial of nvidia_rs on a single, display-attached Ada GPU (AD10x, e.g. RTX 4090) on a
# machine without a second GPU or a second screen. The text console is switched off before the
# driver loads (the firmware console lives in the GPU's BAR1), so the trial runs unattended, writes
# everything to disk as it goes, and restarts the machine through the kernel's sysrq path at the end
# (or when a step hangs).
#
#   bash tools/ada_single_gpu_trial.sh prepare      normal boot, as the desktop user (uses sudo for
#                                                   /lib/firmware only); offline gate
#                                                   (tools/validate_all.sh --offline, reused for the
#                                                   same clean commit and kernel; `run` refuses without a
#                                                   pass for the prepared tree), builds, downloads, checks
#   sudo bash tools/ada_single_gpu_trial.sh run     test boot only (see below); asks for "YES"
#   bash tools/ada_single_gpu_trial.sh report       normal boot again; summary + tarball to share
#   sudo bash tools/ada_single_gpu_trial.sh reboot  sysrq restart (for NO_REBOOT=1 runs over SSH)
#
# Test boot: start the machine once with these words added to the kernel command line (GRUB: press
# `e` on the entry, append them to the `linux` line, boot with Ctrl-X; nothing is saved):
#
#   module_blacklist=nvidia,nvidia_drm,nvidia_modeset,nvidia_uvm,nouveau panic=30 sysrq_always_enabled=1
#
# so that neither the installed NVIDIA driver nor nouveau touches the GPU before nvidia_rs, a kernel
# panic restarts the machine after 30 s instead of freezing a screen nobody can see, and the
# Alt+SysRq keys work. Do not start X or a display manager in that boot (`run` refuses while any
# process holds /dev/fb* or /dev/dri/card*). On Void (runit), a word on the kernel command line
# that names a directory under /etc/runit/runsvdir selects that runlevel for this boot only, so a
# copy of the default runlevel without the display manager keeps it from starting:
#   sudo cp -a /etc/runit/runsvdir/default /etc/runit/runsvdir/nvtest
#   sudo rm /etc/runit/runsvdir/nvtest/sddm        # or lightdm, gdm, ...
# and append `nvtest` to the test boot's command line.
#
# What `run` does, in order, each step under its own time budget:
#   unbind fbcon from the firmware framebuffer, console loglevel 1   (the screen stops updating)
#   insmod nvidia_rs pci_target=<the GPU> runtime_engines=1 enable_resizable_bar=0
#          ga10x_gsp=1 gsp_abi=580 driver_version=580.178.04
#   nvidia-smi under the LD_PRELOAD ioctl recorder     (first open: boots GSP-RM; stop if it fails)
#   nvidia-smi -L, nvidia-smi -q                       (580.178.04 userspace, extracted, not installed)
#   tools/ioctl_capture/cuda_basic.py under the recorder
#   tools/cuda_parity_suite.c                          only if cuda_basic.py round-tripped its data
#   tools/perf_bench.py (3 runs, no llama.cpp)         only if SKIP_PERF != 1 and the parity suite
#                                                      passed; a failed perf run ends the series
# result=pass in summary.txt means every step completed; it is no parity verdict (the stock reference results
# are kept beside the run, in RUN/reference, for comparing afterwards).
# The kernel log is streamed to disk the whole time. After every step: taint and stuck-task check; a
# new oops/soft-lockup/machine-check taint or any task stuck in uninterruptible sleep stops the
# remaining steps, and so does a timeout. A separate watchdog restarts the machine through sysrq
# (after saving the kernel log and blocked-task stacks) when a step overruns its budget by 60 s.
# nvidia_rs is never unloaded and the normal `reboot` path is not used: both would run the driver's
# shutdown hooks on a GPU in an unknown state.
#
# enable_resizable_bar=0: with ReBAR on, nvidia_rs releases and re-assigns BAR1 at probe time while
# the firmware framebuffer of this display-attached GPU lives in it.
#
# The userspace libraries (libcuda, NVML, nvidia-smi) and the GSP firmware come from NVIDIA's
# 580.178.04 .run package, checked against NVIDIA's published SHA-256. The four Ada boot ucode files
# nvidia_rs requests (bootloader, booter_load, booter_unload, scrubber) are extracted from that
# package's open-kernel RM object with tools/extract_gsp_boot_ucode.py. The installed driver stays
# as it is; only files under /lib/firmware/nvidia/580.178.04/ and /lib/firmware/nvidia/ad102/gsp/
# are added (an existing file with different content is never overwritten).
#
# GSP_RM=615, e.g. `sudo GSP_RM=615 bash tools/ada_single_gpu_trial.sh run`: boots
# GSP-RM 615.71.09 instead (insmod ... ga10x_gsp_rm=615.71.09 driver_version=615.71.09; GSP_RM=615.71.09 is the same) from the files the installed 615.71.09 driver
# put under /lib/firmware/nvidia/615.71.09/ (gsp_ga10x.bin, ucodes_ga10x.bin; nothing is installed or
# changed there; the AD102 boot ucode of 615 is byte-identical to the 580 files above). nvidia_rs boots
# GSP-RM, sends GMCAPI GSP_INIT, sets up the kernel-side RM over 615 RPCs (heap, BAR1 window, GR buffers,
# device info, events) and keeps the GPU up, presenting the 615.71.09 RM API (control tables decoded from
# the 615 nv-kernel.o_binary, driver version 615.71.09). The steps are nvidia-smi (first open, recorded),
# nvidia-smi -L and nvidia-smi -q of the INSTALLED 615.71.09 userspace (/usr/bin/nvidia-smi and the
# system's libnvidia-ml, nothing from the 580 package), then tools/ioctl_capture/cuda_basic.py under the
# recorder with the installed libcuda.so.1, and when its round trip matched, the parity suite and the
# benchmark as in 580 mode (the CUDA 12 libraries of the suite on LD_LIBRARY_PATH, libcuda/NVML from the
# system). nvidia_rs boots GSP-RM at most once per module load in this mode. `prepare` is the
# same as for 580 (it provides the boot ucode files).
set -u
export PATH="$PATH:/usr/sbin:/sbin"
LC_ALL=C
export LC_ALL

SELF=$(readlink -f "$0")
REPO=$(cd "$(dirname "$SELF")/.." && pwd)

NV_VER=580.178.04
RUN_NAME=NVIDIA-Linux-x86_64-$NV_VER.run
RUN_URL=https://download.nvidia.com/XFree86/Linux-x86_64/$NV_VER/$RUN_NAME
RUN_SHA256=5975a86ee45bffcb626f51ae33d1169b108186a2ea47ad651e72f13fa4b6d6f9
GSP_FW_SHA256=3b89a63f2e7a0b496113d6e727564e902456fd81017b21d35d3eaba76b24dab2
BOOT_FW_NAMES="bootloader-580.bin booter_load-580.bin booter_unload-580.bin scrubber-580.bin"
boot_fw_sha256() {
    case "$1" in
        bootloader-580.bin) echo 65ab2e6b6e0fca95365c4deac79a34582abcfeb15b6ae234138f22e7183118a8 ;;
        booter_load-580.bin) echo 8b293e19b637c5e22c87a2428d1c71bb13e0904e8a88ac6b3c6c1f2679c6e37a ;;
        booter_unload-580.bin) echo 975b85a14ded8e430d30f000c3c1afdd55c15dee04f35ff9dfd876acd7e67186 ;;
        scrubber-580.bin) echo c397358e5c4258dab070966589c7b172eb00771fd15d0bb74b8e22f327c1909b ;;
        *) echo none ;;
    esac
}
FW_ROOT=/lib/firmware
GSP_FW_DST=$FW_ROOT/nvidia/$NV_VER/gsp_ga10x.bin
BOOT_FW_DIR=$FW_ROOT/nvidia/ad102/gsp
USER_LIBS="libcuda libnvidia-ml libnvidia-ptxjitcompiler libnvidia-nvvm libnvidia-gpucomp"
BLACKLIST_REQUIRED="nvidia nvidia_drm nvidia_modeset nvidia_uvm nouveau"
CONFLICTING_MODULES="nvidia nvidia_drm nvidia_modeset nvidia_uvm nouveau nvidia_rs"
TAINT_STOP_MASK=$(( 16 | 128 | 16384 ))   # M (machine check), D (oops/die), L (soft lockup)
# shellcheck source=tools/desktop_release.sh
. "$REPO/tools/desktop_release.sh"   # nv_rs_release_args: the release's parameters, shared with the desktop
INSMOD_ARGS="runtime_engines=1 enable_resizable_bar=0 ga10x_gsp=1"
GSP_RM=${GSP_RM:-580}
case "$GSP_RM" in 615.71.09) GSP_RM=615 ;; 580.178.04) GSP_RM=580 ;; esac  # the exact release names the same mode
case "$GSP_RM" in
    580) INSMOD_ARGS="$INSMOD_ARGS $(nv_rs_release_args 580 "$NV_VER")" ;;
    # the exact release, not the major: the firmware and userspace checks are for 615.71.09, and `615` would pick
    # the newest compiled-in 615 profile
    615) INSMOD_ARGS="$INSMOD_ARGS $(nv_rs_release_args 615 "$NV_RS_RELEASE_615")" ;;
    *) echo "ABORT: GSP_RM must be 580 (580.178.04) or 615 (615.71.09)" >&2; exit 1 ;;
esac
# EXTRA_INSMOD: further module parameters for a diagnostic run, e.g. EXTRA_INSMOD="gsp_route_trace=1". The ones
# that select the release, the userspace interface or the GPU are the mode's own and cannot be overridden.
# Names are compared as the kernel's parser does (`-` and `_` are the same); a word with quotes, a module prefix or
# anything but a plain name[=value] is refused, and the words that pass go to insmod as they are (EXTRA_ARGS, no
# re-splitting), ahead of the mode's own parameters and pci_target, which therefore win either way.
EXTRA_ARGS=()
read -r -a _words <<< "${EXTRA_INSMOD:-}"
for _p in "${_words[@]}"; do
    _n=${_p%%=*}; _n=${_n//-/_}
    case "$_p" in
        *[\"\'\\]*) echo "ABORT: EXTRA_INSMOD word '$_p' has quotes or backslashes" >&2; exit 1 ;;
    esac
    case "$_n" in
        ''|*[!A-Za-z0-9_]*) echo "ABORT: EXTRA_INSMOD word '$_p' is not a plain module parameter" >&2; exit 1 ;;
        ga10x_gsp_rm|driver_version|gsp_abi|ga10x_gsp|pci_target)
            echo "ABORT: EXTRA_INSMOD must not set ${_p%%=*} (GSP_RM selects the release, the trial the GPU)" >&2; exit 1 ;;
    esac
    EXTRA_ARGS+=("$_p")
done
export GSP_RM   # the namespace child (__ns) picks the userspace by it
NO_REBOOT=${NO_REBOOT:-0}
export NO_REBOOT   # the watchdog (__watchdog) restarts nothing with NO_REBOOT=1 either
FW615_DIR=$FW_ROOT/nvidia/615.71.09
FW615_NAMES="gsp_ga10x.bin ucodes_ga10x.bin"
# Step budgets in seconds (the watchdog adds 60 s of grace to each).
B_INSMOD=180 B_NODES=60 B_FIRST_OPEN=240 B_SMI=120 B_CUDA_BASIC=180 B_PARITY=900 B_PERF=600 PERF_RUNS=3

OWNER=${SUDO_USER:-$(id -un)}
OWNER_HOME=$(getent passwd "$OWNER" | cut -d: -f6)
[ -n "$OWNER_HOME" ] || { echo "ABORT: no home directory for user $OWNER" >&2; exit 1; }
BASE=${NVRS_BASE:-$OWNER_HOME/nvdriver-baseline}
export NVRS_BASE=$BASE   # children (__ns, __watchdog) must resolve the same paths
PREP=$BASE/nvrs-ada
CONF=$PREP/config

log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf 'ABORT: %s\n' "$*" >&2; exit 1; }
# die once the watchdog runs but before anything touched the GPU: disarm it first, or it restarts the machine
die_disarmed() {
    touch "$RUN/disarm"; kill "${KMSG_PID:-0}" 2>/dev/null
    echo "stopped: $*" >> "$RUN/summary.txt"
    die "$*"
}
sha_of() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
# The release of the installed (reference) kernel driver, e.g. 615.71.09; empty when none is loaded.
ref_release() { head -n 1 /proc/driver/nvidia/version 2>/dev/null | grep -oE '[[:space:]][0-9]+\.[0-9]+(\.[0-9]+)?([[:space:]]|$)' | head -n 1 | tr -d '[:space:]'; }
REF_FILES="reference-parity.json reference-parity.err reference-perf.jsonl reference-perf.err reference-fb-stats.json
    reference-fb-stats.err reference-capture-cuda-basic.jsonl reference-cuda-basic.out reference-capture-smi-q.jsonl
    reference-smi-q.out"
sha_ok() { [ -f "$1" ] && [ "$(sha_of "$1")" = "$2" ]; }
cfg() { sed -n "s/^$1=//p" "$CONF" | tail -n 1; }
write_atomic() { printf '%s\n' "$2" > "$1.tmp" && mv -f "$1.tmp" "$1"; }
# Monotonic seconds since boot: wall-clock steps (NTP, RTC in local time) must not move deadlines.
now() { local up _rest; read -r up _rest < /proc/uptime; echo "${up%.*}"; }

# Tasks in uninterruptible sleep, read from /proc only (ps can block on a stuck task).
d_state_pids() {
    local s line pid
    for s in /proc/[0-9]*/stat; do
        { read -r line < "$s"; } 2>/dev/null || continue
        case "$line" in
            *") D "*) pid=${s#/proc/}; echo "${pid%/stat}" ;;
        esac
    done
}
PF_KTHREAD=2097152 # 0x00200000, include/linux/sched.h; bit in field 9 (flags) of /proc/PID/stat
# 0 when a task that stays in D must stop the run (AGENTS.md section 2 is about the driver's tasks):
# - its name is a driver thread's (nv_open_q, nvidia*), the check AGENTS.md section 2 gives;
# - its kernel stack has a frame in a driver module ([nvidia*]) or a driver function (nvidia_, nv_rs_, uvm_);
# - its stack cannot be read (not root: /proc/PID/stack needs CAP_SYS_ADMIN) and it is not a kernel thread,
#   e.g. a CUDA or nvidia-smi process blocked in an open: cannot tell, so it counts.
# A kernel thread without a driver name or frame (an f2fs checkpoint or a kworker flushing writeback after a
# benchmark) does not count; stuck_pids names it on stderr instead.
driver_task() { # driver_task PID
    local comm stack stat rest flags
    comm=$(cat "/proc/$1/comm" 2>/dev/null)
    case "$comm" in *nv_open_q*|*nvidia*) return 0 ;; esac
    stack=$(cat "/proc/$1/stack" 2>/dev/null)
    if [ -n "$stack" ]; then
        printf '%s\n' "$stack" | grep -Eq '\[nvidia|nvidia_|nv_rs_|uvm_'
        return
    fi
    stat=$(cat "/proc/$1/stat" 2>/dev/null) || return 1   # gone meanwhile
    rest=${stat##*) }
    # shellcheck disable=SC2086
    set -- $rest
    flags=${7:-0}
    [ $(( flags & PF_KTHREAD )) -eq 0 ]
}
# PIDs that stay in D across three samples over ~10 s, without nvidia_rs's parked runtime thread
# (kernel-open/nvidia/gpu_owner.c nv_rs_runtime_park: wait_event_timeout, i.e. D, by design). `stuck_pids all` counts
# every such task: the trial itself (run) keeps that conservative rule, since a stalled filesystem under the run
# directory would also delay the watchdog's diagnostics before its sysrq restart. `stuck_pids driver` counts only
# driver tasks (driver_task): the reference run of prepare, where a slow f2fs checkpoint after the benchmark was a
# false alarm; the others are named on stderr.
stuck_pids() { # stuck_pids all|driver
    local a b c p stack comm
    a=" $(d_state_pids | tr '\n' ' ') "
    sleep 5
    b=" $(d_state_pids | tr '\n' ' ') "
    sleep 5
    c=$(d_state_pids)
    for p in $c; do
        case "$a" in *" $p "*) ;; *) continue ;; esac
        case "$b" in *" $p "*) ;; *) continue ;; esac
        stack=$(cat "/proc/$p/stack" 2>/dev/null)
        comm=$(cat "/proc/$p/comm" 2>/dev/null)
        case "$stack" in *nv_rs_runtime_park*) continue ;; esac
        case "$comm:$stack" in nvidia_rs_rt*:) continue ;; esac   # stack unreadable: cannot tell
        if [ "$1" = all ] || driver_task "$p"; then
            echo "$p"
        else
            echo "note: pid $p ($(printf '%q' "$comm")) in D for ~10 s without a driver name or frame; not counted" >&2
        fi
    done
}
# "PID:comm" for each PID, for messages; a task sets its own name, so control characters are escaped (%q).
name_pids() {
    local p
    for p in "$@"; do printf '%s:%q ' "$p" "$(cat "/proc/$p/comm" 2>/dev/null)"; done
}
# Each PID's stat line and kernel stack. /proc/PID/stack needs CAP_SYS_ADMIN: as a user, sudo -n (no prompt, cached
# credentials only) under a 5 s timeout, so a stop is never delayed by a password prompt. DESCRIBED_STACKS counts the
# stacks that could be read; a stack that could not is marked with the root command that captures it.
describe_pids() {
    local p stack
    DESCRIBED_STACKS=0
    for p in "$@"; do
        echo "--- pid $p: $(cut -c1-120 "/proc/$p/stat" 2>/dev/null | tr -c '[:print:]\n' '?')"
        stack=$(cat "/proc/$p/stack" 2>/dev/null)
        if [ -z "$stack" ] && [ "$(id -u)" -ne 0 ]; then
            stack=$(timeout -k 2 5 sudo -n cat "/proc/$p/stack" 2>/dev/null)
        fi
        if [ -n "$stack" ]; then
            printf '%s\n' "$stack"
            DESCRIBED_STACKS=$((DESCRIBED_STACKS + 1))
        else
            echo "(stack not readable without root; capture it before rebooting: sudo cat /proc/$p/stack)"
        fi
    done
}
# Processes holding a framebuffer or DRM card node (X, a compositor, a display manager greeter).
display_holders() {
    local fd t pid
    for fd in /proc/[0-9]*/fd/*; do
        t=$(readlink "$fd" 2>/dev/null) || continue
        case "$t" in
            /dev/fb[0-9]*|/dev/dri/card[0-9]*)
                pid=${fd#/proc/}; pid=${pid%%/*}
                echo "$pid $(cat "/proc/$pid/comm" 2>/dev/null) $t" ;;
        esac
    done | sort -u
}

# BAR1 size in bytes from sysfs (resource line 2 = BAR1); 0 when unassigned.
bar1_bytes() {
    local start end _flags
    read -r start end _flags < <(sed -n 2p "/sys/bus/pci/devices/$1/resource")
    if [ "$((start))" -eq 0 ]; then echo 0; else echo $(( end - start + 1 )); fi
}
# The GA10x path maps video memory through BAR1 in 512 MiB blocks and refuses a smaller BAR1 with
# EINVAL (src/nvidia/kernel/ga10x_mem.rs bar1_identity); `run` keeps enable_resizable_bar=0, so the
# firmware must already have sized it (Above 4G Decoding + Resizable BAR in the BIOS setup).
check_bar1() {
    local b
    b=$(bar1_bytes "$1")
    [ "$b" -ge $(( 512 << 20 )) ] || die "BAR1 of $1 is $(( b >> 20 )) MiB; nvidia_rs's Ada path needs at least 512 MiB.
Enable 'Above 4G Decoding' and 'Resizable BAR' (Re-Size BAR Support) in the BIOS setup, then retry."
}

find_gpu() {
    local d found=""
    for d in /sys/bus/pci/devices/*; do
        [ "$(cat "$d/vendor" 2>/dev/null)" = 0x10de ] || continue
        case "$(cat "$d/class" 2>/dev/null)" in
            0x0300*|0x0302*) found="$found ${d##*/}" ;;
        esac
    done
    # shellcheck disable=SC2086
    set -- $found
    [ "$#" -eq 1 ] || die "expected exactly one NVIDIA display/3D controller, found: ${found:- none}"
    echo "$1"
}

# .fwversion of a GSP-RM ELF container (the string the driver checks)
fw_version() {
    python3 -I - "$1" <<'PY'
import struct, sys
b = open(sys.argv[1], "rb").read()
if b[:4] != b"\x7fELF" or b[4] != 2:
    sys.exit(2)
shoff = struct.unpack_from("<Q", b, 40)[0]
shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 58)
def sh(i):
    return struct.unpack_from("<IIQQQQ", b, shoff + i * shentsize)
stroff = sh(shstrndx)[4]
for i in range(shnum):
    name, _t, _f, _a, off, size = sh(i)
    if b[stroff + name:b.index(b"\0", stroff + name)] == b".fwversion":
        print(b[off:off + size].split(b"\0")[0].decode("ascii", "replace"))
        sys.exit(0)
sys.exit(3)
PY
}

check_fw615() {
    local f v
    for f in $FW615_NAMES; do
        [ -s "$FW615_DIR/$f" ] || die "$FW615_DIR/$f missing (it comes with the installed 615.71.09 driver)"
    done
    v=$(fw_version "$FW615_DIR/gsp_ga10x.bin") || die "$FW615_DIR/gsp_ga10x.bin is not a GSP-RM ELF container"
    [ "$v" = 615.71.09 ] || die "$FW615_DIR/gsp_ga10x.bin is version '$v', not 615.71.09"
}

# One line on how far the 615 trial got, from the kernel log.
r615_verdict() { # r615_verdict KERNEL_LOG
    local k=$1 l s u d=""
    grep -qE 'ga10x: (615|gmc): static info decode' "$k" && d="; static info decode FAILED"
    grep -qE 'ga10x: (615|gmc): EXEC_HS_BINARY failed' "$k" && d="$d; EXEC_HS_BINARY FAILED"
    # DEBUGINFO = CrashCat wayfinder level 0: signature 0xdead in bits 15:0 when GSP left a crash report
    l=$(grep -E 'ga10x: (615|gmc): GSP mailbox0, mailbox1, DEBUGINFO' "$k" | tail -n 1)
    if [ -n "$l" ]; then
        s=$(printf '%s\n' "$l" | sed 's/.*RISC-V CPUCTL //' | cut -d' ' -f3)
        case "$s" in *dead) d="$d; GSP CRASH REPORT (DEBUGINFO 0x$s)" ;; *) d="$d; no GSP crash report (DEBUGINFO 0x$s)" ;; esac
    fi
    l=$(grep -E 'ga10x: (615|gmc): GSP_INIT answered' "$k" | tail -n 1)
    if [ -n "$l" ]; then
        s=$(printf '%s\n' "$l" | sed 's/.*bytes) //' | cut -d' ' -f2)
        u="GPU not published"
        grep -qE 'ga10x: (615|gmc): GSP-RM suspended' "$k" && u="GSP-RM suspended (unloaded)"
        grep -qE 'ga10x: (615|gmc): GSP-RM and kernel-side RM up; GPU published' "$k" && u="GPU published (615 RM API)"
        r="kernel-side RM not reached"
        grep -qE 'ga10x: (615|gmc): GSP-RM and kernel-side RM up' "$k" && r="kernel-side RM UP"
        grep -q 'ga10x: kernel-side RM setup failed' "$k" && r="kernel-side RM FAILED"
        grep -qE 'ga10x: (615|gmc): rpc timeout' "$k" && r="$r (rpc timeout)"
        echo "GSP_INIT answered, NV_STATUS 0x$s$d; $r; $u"
    elif grep -qE 'ga10x: (615|gmc): GSP_INIT sent' "$k"; then
        echo "GSP_INIT sent, no answer$d"
    elif grep -qE 'ga10x: (615|gmc): status queue linked' "$k"; then
        echo "status queue linked, GSP_INIT not sent$d"
    elif grep -qE 'ga10x: (booter-load: mailbox|booter-load failed|RISC-V not active after booter-load)' "$k"; then
        echo "booter-load FAILED$d"
    elif grep -q 'ga10x: booter-load (halted' "$k"; then
        echo "booter-load ran, status queue not linked$d"
    else
        echo "GSP-RM 615 not started (see the kernel log)$d"
    fi
}

# The installed 615.71.09 nvidia-smi and NVML (the 615 trial runs these, not the 580 package's).
SMI615=/usr/bin/nvidia-smi
check_userspace615() {
    local nvml cuda
    [ -x "$SMI615" ] || die "$SMI615 missing (it comes with the installed 615.71.09 driver)"
    nvml=$(ldconfig -p 2>/dev/null | sed -n 's/.*libnvidia-ml\.so\.1 (libc6,x86-64) => //p' | head -n 1)
    [ -n "$nvml" ] || die "libnvidia-ml.so.1 not found by ldconfig"
    case "$(readlink -f "$nvml")" in
        */*.so.615.71.09) ;;  # the release exactly, not a longer one that contains it
        *) die "libnvidia-ml.so.1 is $(readlink -f "$nvml"), not 615.71.09" ;;
    esac
    cuda=$(ldconfig -p 2>/dev/null | sed -n 's/.*libcuda\.so\.1 (libc6,x86-64) => //p' | head -n 1)
    [ -n "$cuda" ] || die "libcuda.so.1 not found by ldconfig"
    case "$(readlink -f "$cuda")" in
        */*.so.615.71.09) ;;  # the release exactly, not a longer one that contains it
        *) die "libcuda.so.1 is $(readlink -f "$cuda"), not 615.71.09" ;;
    esac
}

# AGENTS.md section 1.4: tools/validate_all.sh passes on this tree before anything runs on hardware (prepare's
# reference run included). --offline: its live step would insmod nvidia_rs here, which the trial does itself.
# A pass is reused for the same clean commit and kernel (the gate takes long); a tree with uncommitted or untracked
# files is validated every time. There is no way to skip it: `run` refuses unless the config records a pass for the
# tree and kernel the module was built from.
offline_gate() {
    local rev
    rev=$(gate_key)
    [ "${SKIP_OFFLINE_GATE:-0}" = 0 ] || die "SKIP_OFFLINE_GATE is not supported: the offline gate has to pass before any hardware run (AGENTS.md 1.4)"
    # reused only for a tree with nothing uncommitted or untracked (the build below uses the same tree) and the
    # same target kernel
    if [ "${rev%-dirty *}" = "$rev" ] && [ "$(cat "$PREP/validate.ok" 2>/dev/null)" = "passed $rev" ]; then
        log "== offline gate: passed before for $rev ($PREP/validate.txt)"
        return 0
    fi
    rm -f "$PREP/validate.ok"
    log "== offline gate: tools/validate_all.sh --offline (log: $PREP/validate.txt; this takes a while)"
    (cd "$REPO" && sh tools/validate_all.sh --offline) > "$PREP/validate.txt" 2>&1 \
        || die "the offline gate failed (see $PREP/validate.txt and $REPO/target/validate-logs/): no hardware run before it passes"
    ! grep -q '^FAIL ' "$PREP/validate.txt" || die "the offline gate reported FAIL steps (see $PREP/validate.txt)"
    printf 'passed %s\n' "$rev" > "$PREP/validate.ok"
}

# What a pass of the offline gate is bound to: the commit (`-dirty` with any uncommitted or untracked file) and the
# kernel the module is built for.
gate_key() {
    local rev
    rev=$(git -C "$REPO" describe --always --dirty --abbrev=12)
    [ -z "$(git -C "$REPO" status --porcelain --untracked-files=normal 2>/dev/null)" ] || rev="${rev%-dirty}-dirty"
    echo "$rev $(uname -r)"
}

worst_case_minutes() {
    if [ "$GSP_RM" = 615 ]; then
        local perf615=0
        [ "${SKIP_PERF:-0}" = 1 ] || perf615=$(( PERF_RUNS * (B_PERF + 70) ))
        echo $(( (300 + B_INSMOD + B_NODES + B_FIRST_OPEN + 2 * B_SMI + B_CUDA_BASIC + B_PARITY + 6 * 70 \
                  + perf615 + 240 + 59) / 60 ))
        return
    fi
    local perf=0
    [ "${SKIP_PERF:-0}" = 1 ] || perf=$(( PERF_RUNS * (B_PERF + 70) ))
    echo $(( (300 + B_INSMOD + B_NODES + B_FIRST_OPEN + 2 * B_SMI + B_CUDA_BASIC + B_PARITY \
              + 7 * 70 + perf + 240 + 59) / 60 ))
}

# The reference run's health gate (AGENTS.md section 2): new oops/machine-check/soft-lockup taint bits or a task
# stuck in uninterruptible sleep stop it before anything else opens /dev/nvidia*; output written so far stays.
ref_healthy() { # ref_healthy WHEN
    local t new stuck
    # the taint is read after the ~10 s stuck-task sampling, so a stop bit raised meanwhile counts too
    stuck=$(stuck_pids driver | tr '\n' ' ')
    t=$(cat /proc/sys/kernel/tainted)
    new=$(( t & ~REF_TAINT0 & TAINT_STOP_MASK ))
    { [ "$new" -eq 0 ] && [ -z "${stuck// /}" ]; } && return
    local where
    # shellcheck disable=SC2086
    { describe_pids $stuck > "$PREP/stuck.txt"; } 2>/dev/null
    if [ -z "${stuck// /}" ]; then
        where="no stuck tasks"
    elif [ "${DESCRIBED_STACKS:-0}" -gt 0 ]; then
        where="stacks in $PREP/stuck.txt"
    else
        where="stacks not readable without root, capture commands in $PREP/stuck.txt"
    fi
    # shellcheck disable=SC2086
    die "kernel unhealthy $1 (tainted $t, new bits $new, stuck tasks [$(name_pids $stuck)]; $where): reference run stopped; do not open /dev/nvidia* again in this boot"
}
# A timed-out reference step is a stop signal, not something to go past.
ref_check() { # ref_check WHAT RC
    case "$2" in
        124|137) die "reference $1 timed out (rc $2): reference run stopped (partial output kept in $PREP); check the driver's health before anything else opens /dev/nvidia*" ;;
    esac
    ref_healthy "after the reference $1"
}

# ---------------------------------------------------------------------------------------------
prepare() {
    [ "$(id -u)" != 0 ] || die "run prepare as your normal user; it calls sudo only to add firmware files"
    local t
    for t in git make gcc cc python3 curl sha256sum objdump readelf nm modinfo unshare insmod \
             timeout setsid ldconfig rustup sudo tar; do
        command -v "$t" >/dev/null 2>&1 || die "missing tool: $t"
    done
    mkdir -p "$PREP" || die "cannot create $PREP"
    # the config is what `run` trusts: none of an earlier prepare may stay valid for this one's module or references
    rm -f "$CONF"

    local krel hdr bdf devid
    krel=$(uname -r)
    hdr="linux$(echo "$krel" | cut -d. -f1-2)-headers"
    [ -e "/lib/modules/$krel/build/Makefile" ] || die "kernel headers for $krel missing (Void: sudo xbps-install -S $hdr)"
    bdf=$(find_gpu) || exit 1
    devid=$(cat "/sys/bus/pci/devices/$bdf/device")
    case "$devid" in
        0x26??|0x27??|0x28??) ;;
        *) die "GPU $bdf has device id $devid, which is not in the Ada (AD10x) range this script is for" ;;
    esac
    check_bar1 "$bdf"
    log "GPU: $bdf device $devid, BAR1 $(( $(bar1_bytes "$bdf") >> 20 )) MiB, kernel $krel"

    log "== build nvidia_rs.ko (log: $PREP/build.log)"
    (cd "$REPO" && rustup toolchain install 1.100.0 --profile minimal --target x86_64-unknown-none) \
        > "$PREP/build.log" 2>&1 || die "rustup toolchain install failed, see $PREP/build.log"
    (cd "$REPO" && rustc --version) 2>&1 | grep -q '^rustc 1\.100\.0 ' \
        || die "rustc in $REPO is not 1.100.0 ($(cd "$REPO" && rustc --version 2>&1)); put ~/.cargo/bin (rustup) before a distribution rustc in PATH"
    offline_gate
    # a build that was cut off (crash, power loss, OOM) leaves half-written objects make takes as up to date:
    # always start from a clean tree, and never reuse the module copy of an earlier run
    rm -f "$PREP/nvidia_rs.ko"
    (cd "$REPO" && make clean) >> "$PREP/build.log" 2>&1 || log "WARN: make clean failed (see $PREP/build.log); building anyway"
    (cd "$REPO" && make modules) >> "$PREP/build.log" 2>&1 || die "build failed, see $PREP/build.log"
    cp -f "$REPO/kernel-open/nvidia_rs.ko" "$PREP/nvidia_rs.ko" || die "copy of nvidia_rs.ko failed"
    [ "$(modinfo -F vermagic "$PREP/nvidia_rs.ko" | cut -d' ' -f1)" = "$krel" ] \
        || die "nvidia_rs.ko was not built for the running kernel $krel"

    log "== NVIDIA $NV_VER package"
    local run="$PREP/$RUN_NAME" pkg="$PREP/pkg"
    if ! sha_ok "$run" "$RUN_SHA256"; then
        rm -f "$run" "$run.part"
        curl -fL --proto '=https' --retry 3 -o "$run.part" "$RUN_URL" || die "download failed: $RUN_URL"
        mv -f "$run.part" "$run"
    fi
    sha_ok "$run" "$RUN_SHA256" || die "$run does not match NVIDIA's published SHA-256"
    # the marker alone is not enough after a crash: files written just before it can come back empty
    if [ ! -f "$pkg/.extracted" ] || [ ! -s "$pkg/kernel-open/nvidia/nv-kernel.o_binary" ] \
        || [ ! -s "$pkg/nvidia-smi" ] || [ ! -s "$pkg/firmware/gsp_ga10x.bin" ]; then
        rm -rf "${pkg:?}"
        sh "$run" --extract-only --target "$pkg" > "$PREP/extract.log" 2>&1 || die "extract failed, see $PREP/extract.log"
        touch "$pkg/.extracted"
    fi

    log "== firmware"
    rm -rf "${PREP:?}/fw"
    python3 -I "$REPO/tools/extract_gsp_boot_ucode.py" --rm-object "$pkg/kernel-open/nvidia/nv-kernel.o_binary" \
        --chip ad102 --out-dir "$PREP/fw" > "$PREP/fw-extract.log" 2>&1 || die "boot ucode extraction failed, see $PREP/fw-extract.log"
    install_fw "$pkg/firmware/gsp_ga10x.bin" "$GSP_FW_DST" "$GSP_FW_SHA256"
    local f
    for f in $BOOT_FW_NAMES; do
        install_fw "$PREP/fw/ad102/gsp/$f" "$BOOT_FW_DIR/$f" "$(boot_fw_sha256 "$f")"
    done

    log "== $NV_VER userspace (private copy, not installed)"
    local lib="$PREP/lib" n
    rm -rf "${lib:?}" "${PREP:?}/bin"
    mkdir -p "$lib" "$PREP/bin"
    for n in $USER_LIBS; do
        cp -f "$pkg/$n.so.$NV_VER" "$lib/" || die "missing $n.so.$NV_VER in the package"
    done
    ldconfig -n "$lib"
    for n in libcuda.so.1 libnvidia-ml.so.1 libnvidia-ptxjitcompiler.so.1; do
        [ -e "$lib/$n" ] || die "ldconfig did not create $lib/$n"
    done
    install -m 0755 "$pkg/nvidia-smi" "$PREP/bin/nvidia-smi" || die "could not copy nvidia-smi"

    log "== test programs"
    cc -O2 -Wall -Wextra "$REPO/tools/cuda_parity_suite.c" -ldl -o "$PREP/cuda-parity-suite" 2> "$PREP/suite-build.log" \
        || die "parity suite build failed, see $PREP/suite-build.log"
    gcc -shared -fPIC -O1 -o "$PREP/nv_ioctl_capture.so" "$REPO/tools/ioctl_capture/nv_ioctl_capture.c" -ldl \
        || die "ioctl recorder build failed"
    write_ptx "$PREP/native_hello.ptx"
    local tools_venv="$PREP/venv-tools"
    if [ ! -f "$PREP/cu12libs/.ok" ]; then
        [ -x "$tools_venv/bin/pip" ] || python3 -m venv "$tools_venv" || die "python3 -m venv failed"
        rm -rf "${PREP:?}/cu12libs" "${PREP:?}/cu12libs.tmp"
        PIP_CONFIG_FILE=/dev/null "$tools_venv/bin/pip" install -q --target "$PREP/cu12libs.tmp" \
            nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 nvidia-cusolver-cu12 \
            nvidia-cusparse-cu12 nvidia-nvjitlink-cu12 nvidia-cuda-nvrtc-cu12 || die "pip install of the CUDA 12 libraries failed"
        mv "$PREP/cu12libs.tmp" "$PREP/cu12libs" && touch "$PREP/cu12libs/.ok"
    fi
    if [ "${SKIP_PERF:-0}" != 1 ] && [ ! -f "$PREP/venv-cu128/.ok" ]; then
        # 580.178.04 supports CUDA <= 13.0, so the benchmark needs a CUDA 12.8 build of PyTorch.
        # Only the cu128 index (it also hosts torch's dependencies): a second index could win
        # with a newer non-cu128 build.
        rm -rf "${PREP:?}/venv-cu128"
        python3 -m venv "$PREP/venv-cu128" || die "python3 -m venv failed"
        PIP_CONFIG_FILE=/dev/null "$PREP/venv-cu128/bin/pip" install -q torch \
            --index-url https://download.pytorch.org/whl/cu128 || die "pip install torch (cu128) failed"
        "$PREP/venv-cu128/bin/python" -c 'import sys, torch; sys.exit(0 if (torch.version.cuda or "").startswith("12.8") else 1)' \
            || die "installed torch is not a CUDA 12.8 build"
        touch "$PREP/venv-cu128/.ok"
    fi

    log "== reference run on the installed driver ($(head -n 1 /proc/driver/nvidia/version 2>/dev/null))"
    local cu12 rc
    # the references are a set from this run only: none of an earlier prepare survives (the recorder appends, and
    # SKIP_PERF=1 writes no perf files)
    for f in $REF_FILES; do rm -f "$PREP/$f"; done
    # AGENTS.md section 2: a healthy kernel before the installed driver is opened, and after each step
    REF_TAINT0=$(cat /proc/sys/kernel/tainted)
    ref_healthy "before the reference run"
    # the stock CPU-RM's FB split (reserved heap and its owners, region table, heap size), before any CUDA load
    timeout -k 10 60 python3 "$REPO/tools/probe_fb_stats.py" > "$PREP/reference-fb-stats.json" 2> "$PREP/reference-fb-stats.err"
    rc=$?; [ "$rc" -eq 0 ] || log "WARN: reference FB stats probe failed (rc $rc)"
    [ "$rc" -ne 3 ] || rc=124   # the probe's own deadline expired: a timeout as well
    ref_check "FB stats probe" "$rc"
    # the stock driver's ioctls for the same CUDA load and nvidia-smi -q the 615 run records, in the card's
    # current ECC mode (the run's captures are compared with these)
    NV_CAPTURE_OUT="$PREP/reference-capture-cuda-basic.jsonl" LD_PRELOAD="$PREP/nv_ioctl_capture.so" \
        timeout -k 10 300 python3 "$REPO/tools/ioctl_capture/cuda_basic.py" > "$PREP/reference-cuda-basic.out" 2>&1
    rc=$?; [ "$rc" -eq 0 ] || log "WARN: reference cuda_basic.py capture failed (rc $rc)"
    ref_check "cuda_basic.py capture" "$rc"
    if command -v nvidia-smi > /dev/null; then
        NV_CAPTURE_OUT="$PREP/reference-capture-smi-q.jsonl" LD_PRELOAD="$PREP/nv_ioctl_capture.so" \
            timeout -k 10 120 nvidia-smi -q > "$PREP/reference-smi-q.out" 2>&1
        rc=$?; [ "$rc" -eq 0 ] || log "WARN: reference nvidia-smi -q capture failed (rc $rc)"
        ref_check "nvidia-smi -q capture" "$rc"
    fi
    cu12=$(ls -d "$PREP"/cu12libs/nvidia/*/lib | paste -sd: -)
    LD_LIBRARY_PATH=$cu12 timeout -k 10 900 "$PREP/cuda-parity-suite" "$PREP/native_hello.ptx" "$bdf" \
        > "$PREP/reference-parity.json" 2> "$PREP/reference-parity.err"
    rc=$?; [ "$rc" -eq 0 ] || log "WARN: reference parity run failed (rc $rc)"
    ref_check "parity run" "$rc"
    if [ "${SKIP_PERF:-0}" != 1 ]; then
        : > "$PREP/reference-perf.jsonl"
        local t0 took
        for n in $(seq "$PERF_RUNS"); do
            t0=$(now)
            timeout -k 10 900 "$PREP/venv-cu128/bin/python" -c "$(perf_snippet)" >> "$PREP/reference-perf.jsonl" \
                2>> "$PREP/reference-perf.err"
            rc=$?; took=$(( $(now) - t0 ))
            [ "$rc" -eq 0 ] || log "WARN: reference perf run $n failed (rc $rc)"
            ref_check "perf run $n" "$rc"
            [ "$took" -le $(( B_PERF / 2 )) ] \
                || log "WARN: reference perf run $n took ${took}s, more than half the trial budget of ${B_PERF}s; consider SKIP_PERF=1"
        done
    fi

    {
        echo "KREL=$krel"
        echo "BDF=$bdf"
        echo "DEVID=$devid"
        echo "KO_SHA256=$(sha_of "$PREP/nvidia_rs.ko")"
        echo "GIT_REV=$(git -C "$REPO" describe --always --dirty --abbrev=12)"
        echo "PREPARED=$(date -Iseconds)"
        # the driver the reference results were recorded on: a run is compared only with its own release's
        echo "REF_DRIVER=$(ref_release)"
        echo "OFFLINE_GATE=$(cat "$PREP/validate.ok" 2>/dev/null || echo none)"
        # the tree and kernel as they are after the build: `run` refuses unless the gate passed for exactly these
        echo "GATE_KEY=$(gate_key)"
    } > "$CONF"
    sync  # the module, the firmware and the references on disk before the test boot
    log "prepared. Reference results: $PREP/reference-parity.json, $PREP/reference-perf.jsonl"
    cat <<EOF

Next: restart, and at the GRUB menu press 'e' on your normal entry, append to the line that
starts with 'linux':

  module_blacklist=nvidia,nvidia_drm,nvidia_modeset,nvidia_uvm,nouveau panic=30 sysrq_always_enabled=1

boot with Ctrl-X, do not start X, log in on a text console and run ONE of:

  sudo GSP_RM=615 bash $SELF run     (GSP-RM 615.71.09 with the installed 615 userspace)
  sudo bash $SELF run                (GSP-RM 580.178.04 with the 580 userspace prepared here)

The screen stops updating when the trial starts; the machine restarts by itself within about
$(GSP_RM=615 worst_case_minutes) (615) or $(GSP_RM=580 worst_case_minutes) (580) minutes. After that (normal boot):
bash $SELF report
EOF
}

install_fw() { # install_fw SRC DST SHA256
    sha_ok "$1" "$3" || die "$1 does not have the expected SHA-256"
    if [ -e "$2" ]; then
        sha_ok "$2" "$3" && return 0
        die "$2 exists with different content; not overwriting it"
    fi
    sudo install -D -m 0644 "$1" "$2" || die "could not install $2"
    log "installed $2"
}

# native_hello (tests/hardware/native_hello.cu) as PTX for the sm_70 baseline target, so the driver
# JIT-compiles it for any newer GPU (the suite's default argument is an sm_70-only cubin).
# Generated with clang 18 (CUDA device-only, -O2) and checked with ptxas -arch=sm_89.
write_ptx() {
    cat > "$1" <<'EOF'
.version 6.0
.target sm_70
.address_size 64

.visible .entry native_hello(
	.param .u64 native_hello_param_0,
	.param .u32 native_hello_param_1,
	.param .u32 native_hello_param_2
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<9>;
	.reg .b64 	%rd<5>;

	ld.param.u32 	%r3, [native_hello_param_2];
	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ntid.x;
	mov.u32 	%r6, %tid.x;
	mad.lo.s32 	%r7, %r4, %r5, %r6;
	setp.ge.u32 	%p1, %r7, %r3;
	@%p1 bra 	$L__BB0_2;
	ld.param.u64 	%rd2, [native_hello_param_0];
	cvta.to.global.u64 	%rd3, %rd2;
	ld.param.u32 	%r2, [native_hello_param_1];
	mul.wide.u32 	%rd4, %r7, 4;
	add.s64 	%rd1, %rd3, %rd4;
	mul.lo.s32 	%r8, %r7, -1640531527;
	xor.b32  	%r1, %r8, %r2;
	st.global.u32 	[%rd1], %r1;
$L__BB0_2:
	ret;
}
EOF
}

# tools/perf_bench.py without its llama.cpp part (hard-coded to the developers' paths and sm_70).
perf_snippet() {
    cat <<EOF
import sys, json
sys.path.insert(0, "$REPO/tools")
import torch, perf_bench as p
torch.empty(1, device="cuda")
torch.cuda.synchronize()
r = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__}
r.update(p.bench_pcie_and_d2d())
r.update(p.bench_pytorch())
print(json.dumps(r))
EOF
}

# ---------------------------------------------------------------------------------------------
sysrq_reboot() {
    echo s > /proc/sysrq-trigger   # sync
    sleep 5
    echo u > /proc/sysrq-trigger   # remount read-only
    sleep 5
    echo b > /proc/sysrq-trigger   # restart now, without driver shutdown hooks
    sleep 60
}

emergency() { # emergency RUNDIR MESSAGE
    {
        echo "$(date -Iseconds) $2"
        echo "tainted: $(cat /proc/sys/kernel/tainted)"
        echo "--- tasks in uninterruptible sleep"
        # shellcheck disable=SC2046
        describe_pids $(d_state_pids)
    } >> "$1/emergency.txt" 2>&1
    echo w > /proc/sysrq-trigger 2>/dev/null   # blocked-task stacks into the kernel log
    sleep 2
    dmesg > "$1/dmesg-emergency.txt" 2>&1
    chown -R "$OWNER": "$1" 2>/dev/null
    # NO_REBOOT=1 (a run watched over SSH): evidence only, the restart is the operator's (`reboot` subcommand)
    if [ "${NO_REBOOT:-0}" = 1 ]; then
        echo "$(date -Iseconds) NO_REBOOT=1: not restarting; restart with: sudo bash $SELF reboot" >> "$1/emergency.txt"
        return 0
    fi
    sysrq_reboot
}

# Runs detached. Disarmed only by RUNDIR/disarm (NO_REBOOT=1 finish, or an interrupt with
# NO_REBOOT=1); on the reboot path it stays armed so a failed restart still ends in one. With NO_REBOOT=1 an
# overrun saves the evidence and restarts nothing.
watchdog() { # watchdog RUNDIR
    local run=$1 hard dl t sync_pid=""
    hard=$(( $(now) + 3 * 3600 ))
    while :; do
        [ -e "$run/disarm" ] && exit 0
        # Push the streamed kernel log to disk; never wait for it here.
        if [ -z "$sync_pid" ] || ! kill -0 "$sync_pid" 2>/dev/null; then
            sync -f "$run/kmsg-live.txt" 2>/dev/null &
            sync_pid=$!
        fi
        t=$(now)
        dl=$(cat "$run/deadline" 2>/dev/null)
        # an unreadable step deadline (being replaced, or a failed write) leaves the hard deadline in force
        case "$dl" in ''|*[!0-9]*) dl=$hard ;; esac
        if [ "$t" -gt "$dl" ] || [ "$t" -gt "$hard" ]; then
            [ -e "$run/disarm" ] && exit 0
            emergency "$run" "watchdog: step '$(cat "$run/step" 2>/dev/null)' overran its time budget"
            exit 0
        fi
        sleep 5
    done
}

# A /dev private to this mount namespace: a tmpfs holding a bind mount of every host /dev entry (symlinks
# copied, /dev/char rebuilt), so the mount points and links made for the nvidia nodes below exist only here and
# nothing is left in the host's /dev when the namespace ends.
private_dev() { # private_dev STAGEDIR
    local host=$1/host-dev e n
    mkdir -p "$host" && mount --rbind /dev "$host" || return 1
    mount -t tmpfs -o mode=755,nosuid ns-dev /dev || return 1
    for e in "$host"/* "$host"/.[!.]*; do
        [ -e "$e" ] || [ -L "$e" ] || continue
        n=/dev/${e##*/}
        if [ -L "$e" ]; then
            cp -P "$e" "$n" || return 1
        elif [ "$n" = /dev/char ]; then
            mkdir "$n" && cp -P "$e"/* "$n"/ 2>/dev/null
            [ -d "$n" ] || return 1
        elif [ -d "$e" ]; then
            mkdir "$n" && mount --rbind "$e" "$n" || return 1
        else
            touch "$n" && mount --bind "$e" "$n" || return 1
        fi
    done
}

# Runs inside `unshare --mount --propagation private`: presents nvidia_rs's nodes under the names
# the unmodified libraries open (same layout as tools/vm/run_vfio_guest.py), then execs the command.
# Setup failures exit with 230..238 (no tested program uses those codes).
ns_child() { # ns_child RUNDIR BDF CMD...
    local run=$1 bdf=$2 st node idx p
    shift 2
    st=$run/ns-stage
    private_dev "$st" || exit 238
    touch /dev/nvidiactl /dev/nvidia-uvm || exit 230
    mount --bind /dev/nvidia-rs-rmapi-ctl /dev/nvidiactl || exit 231
    if [ -c /dev/nvidia-rs-uvm ]; then mount --bind /dev/nvidia-rs-uvm /dev/nvidia-uvm || exit 232; fi
    mkdir -p /dev/char
    ln -sfn ../nvidiactl /dev/char/195:255
    for node in /dev/nvidia-rs-rmapi-gpu[0-9]*; do
        [ -c "$node" ] || continue
        idx=${node#/dev/nvidia-rs-rmapi-gpu}
        touch "/dev/nvidia$idx" || exit 233
        mount --bind "$node" "/dev/nvidia$idx" || exit 234
        ln -sfn "../nvidia$idx" "/dev/char/195:$idx"
    done
    mkdir -p "$st/proc_driver/nvidia/gpus/$bdf" "$st/sys_module/nvidia" "$st/sys_module/nvidia_uvm"
    # nvidia_rs's own per-GPU information (Device Minor = the N of nvidia-rs-rmapi-gpuN, bound to /dev/nvidiaN
    # above): tools that map a bus id to its node read it here, as under the stock driver. Without it (no procfs
    # tree of nvidia_rs) the trial's one GPU node is the mapping; anything else stops the step.
    if [ -r "/proc/driver/nvidia/gpus/$bdf/information" ]; then
        cat "/proc/driver/nvidia/gpus/$bdf/information" > "$st/proc_driver/nvidia/gpus/$bdf/information" || exit 230
    else
        local nodes=()   # not `set --`: "$@" is the command exec'd below
        for node in /dev/nvidia-rs-rmapi-gpu[0-9]*; do [ -c "$node" ] && nodes+=("$node"); done
        [ "${#nodes[@]}" -eq 1 ] || exit 230
        printf 'Bus Location: \t %s\nDevice Minor: \t %s\n' "$bdf" "${nodes[0]#/dev/nvidia-rs-rmapi-gpu}" \
            > "$st/proc_driver/nvidia/gpus/$bdf/information" || exit 230
    fi
    printf 'ModifyDeviceFiles: 0\nDeviceFileUID: 0\nDeviceFileGID: 0\nDeviceFileMode: 438\n' \
        > "$st/proc_driver/nvidia/params"
    echo live > "$st/sys_module/nvidia/initstate"
    echo live > "$st/sys_module/nvidia_uvm/initstate"
    mount --bind "$st/proc_driver" /proc/driver || exit 235
    mount --bind "$st/sys_module" /sys/module || exit 236
    # libcuda falls back to the setuid nvidia-modprobe to load the original driver; neutralise it.
    for p in /usr/bin/nvidia-modprobe /bin/nvidia-modprobe /usr/local/bin/nvidia-modprobe; do
        if [ -e "$p" ]; then mount --bind /bin/true "$p" || exit 237; fi
    done
    # 615: the installed userspace and its own libraries; 580: the extracted package's
    if [ "${GSP_RM:-580}" = 615 ]; then
        # the installed 615 libcuda/NVML from the system paths; only the CUDA 12 libraries of the parity suite
        if [ -n "${NS_EXTRA_LD:-}" ]; then export LD_LIBRARY_PATH="$NS_EXTRA_LD"; else unset LD_LIBRARY_PATH; fi
    else
        export LD_LIBRARY_PATH="$PREP/lib${NS_EXTRA_LD:+:$NS_EXTRA_LD}"
    fi
    exec "$@"
}

STEP_RC=0
# Required steps that failed but let the run go on (their output is still worth recording): finish counts them,
# so a later step's success cannot turn the run into a pass.
REQUIRED_FAILED=""
required() { # required WHAT (after the step's gate)
    [ "$STEP_RC" -eq 0 ] || REQUIRED_FAILED="${REQUIRED_FAILED:+$REQUIRED_FAILED; }$1 rc $STEP_RC"
}
# A recorded workload counts only with its capture: missing or empty recorder output fails the run (the run
# directory is new, so nothing of an earlier run can stand in for it).
recorded() { # recorded FILE WHAT
    [ -s "$RUN/$1" ] || REQUIRED_FAILED="${REQUIRED_FAILED:+$REQUIRED_FAILED; }$2: no ioctl capture ($1)"
}
step() { # step NAME BUDGET_SECONDS CMD... (CMD must be a program, not a shell function)
    local name=$1 budget=$2
    shift 2
    if ! { write_atomic "$RUN/step" "$name" && write_atomic "$RUN/deadline" "$(( $(now) + budget + 60 ))"; }; then
        # the watchdog would time this step by the previous one's deadline: do not start it (gate: rc 125)
        STEP_RC=125
        echo "$name not started: the watchdog's step/deadline files could not be written" >> "$RUN/summary.txt"
        log "$name: not started (deadline file)"
        return "$STEP_RC"
    fi
    log "== $name (budget ${budget}s)"
    timeout -k 10 "$budget" "$@" > "$RUN/$name.out" 2>&1
    STEP_RC=$?
    dmesg > "$RUN/dmesg-after-$name.txt" 2>&1
    echo "$name rc=$STEP_RC" >> "$RUN/summary.txt"
    tail -n 5 "$RUN/$name.out"
    log "$name: rc=$STEP_RC"
    sync -f "$RUN/summary.txt" 2>/dev/null
    return "$STEP_RC"
}

# 0 = healthy; 1 = stop the remaining steps
health() {
    local t new stuck
    # the taint is read after the ~10 s stuck-task sampling, so a stop bit raised meanwhile counts too
    stuck=$(stuck_pids all | tr '\n' ' ')
    t=$(cat /proc/sys/kernel/tainted)
    new=$(( t & ~TAINT0 & TAINT_STOP_MASK ))
    echo "health after $(cat "$RUN/step"): tainted=$t new_stop_bits=$new stuck=[${stuck}]" >> "$RUN/summary.txt"
    if [ "$new" -ne 0 ] || [ -n "${stuck// /}" ]; then
        # shellcheck disable=SC2086
        describe_pids $stuck >> "$RUN/stuck.txt" 2>&1
        log "STOP: kernel taint $t (new bits $new) or stuck tasks [${stuck}]"
        return 1
    fi
    return 0
}

# After a step: stop on an unhealthy kernel; a timeout or a harness failure is a stop signal too.
gate() { # gate WHAT
    health || finish "unhealthy after $1"
    case "$STEP_RC" in
        124|137) finish "$1 timed out" ;;
        125|126|127) finish "$1: command could not be run (rc $STEP_RC)" ;;
        23[0-8]) finish "$1: namespace setup failed (rc $STEP_RC)" ;;
    esac
}

finish() { # finish REASON [PASSED]; never returns. PASSED=1 only when every step of the run passed.
    local passed=${2:-0}
    if [ -n "$REQUIRED_FAILED" ]; then
        passed=0
        set -- "$1 (required steps failed: $REQUIRED_FAILED)"
    fi
    trap - INT TERM
    write_atomic "$RUN/step" finish
    write_atomic "$RUN/deadline" "$(( $(now) + 180 ))"
    dmesg > "$RUN/dmesg-final.txt" 2>&1
    cat /proc/modules > "$RUN/modules-final.txt" 2>&1
    cat /proc/sys/kernel/tainted > "$RUN/tainted-final.txt"
    echo "finished $(date -Iseconds) reason=$1 result=$([ "$passed" = 1 ] && echo pass || echo fail)" >> "$RUN/summary.txt"
    chown -R "$OWNER": "$RUN" 2>/dev/null
    touch "$RUN/finished"
    if [ "${NO_REBOOT:-0}" = 1 ]; then
        touch "$RUN/disarm"
        [ -n "${KMSG_PID:-}" ] && kill "$KMSG_PID" 2>/dev/null
        log "done ($1, NO_REBOOT=1). Do not load the installed NVIDIA driver in this boot; restart with: sudo bash $SELF reboot"
        [ "$passed" = 1 ] && exit 0
        exit 1
    fi
    # The watchdog stays armed (deadline above) in case anything below blocks.
    echo "$(date -Iseconds) restarting through sysrq" >> "$RUN/summary.txt"
    sync
    sysrq_reboot
    echo "$(date -Iseconds) sysrq restart did not happen" >> "$RUN/summary.txt"
    exit 1
}

run() {
    [ "$(id -u)" = 0 ] || die "run needs root: sudo bash $SELF run"
    # one trial per host: held (fd 9, inherited by the watchdog and the log streamer) until the machine restarts
    # or the run ends; a second `run` stops here, before it can arm a watchdog of its own
    command -v flock > /dev/null || die "flock (util-linux) is required"
    exec 9> /run/nvrs-ada-trial.lock || die "cannot open /run/nvrs-ada-trial.lock"
    flock -n 9 || die "another trial is running on this host (/run/nvrs-ada-trial.lock)"
    [ -f "$CONF" ] || die "$CONF missing; run 'bash $SELF prepare' in a normal boot first (or set NVRS_BASE)"
    # The preparation tree is the desktop user's: the module and the config it is checked against are copied once
    # into a root-only directory, and everything below (checks, prompt, insmod) uses those copies, so a prepare
    # running meanwhile cannot swap the module that was checked and authorised.
    local stage
    stage=$(mktemp -d /run/nvrs-ada-trial.XXXXXX) || die "cannot create a staging directory under /run"
    # removed on every exit of this process (a refusal, a die, finish); insmod has read the module by then, and a
    # sysrq restart clears /run anyway. The path is fixed now, so the trap does not depend on the local's scope.
    # shellcheck disable=SC2064
    trap "rm -rf -- '$stage'" EXIT
    cp "$CONF" "$stage/config" && cp "$PREP/nvidia_rs.ko" "$stage/nvidia_rs.ko" \
        || die "cannot copy the prepared config and module into $stage"
    CONF=$stage/config
    KO=$stage/nvidia_rs.ko
    local krel ko_sha m tok list b f holders
    krel=$(cfg KREL); BDF=$(cfg BDF); ko_sha=$(cfg KO_SHA256)
    [ "$(uname -r)" = "$krel" ] || die "running kernel $(uname -r), prepared for $krel"
    sha_ok "$KO" "$ko_sha" || die "$PREP/nvidia_rs.ko does not match the prepared config (changed since prepare?)"
    # AGENTS.md 1.4: no hardware work without a passed offline gate for the revision the module was built from
    case "$(cfg OFFLINE_GATE)" in
        "passed $(cfg GATE_KEY)") ;;
        *) die "offline gate for this build is '$(cfg OFFLINE_GATE)', not 'passed $(cfg GATE_KEY)' (the tree or kernel changed during prepare?): rerun prepare (it runs tools/validate_all.sh --offline)" ;;
    esac
    list=""   # the kernel honours only the last module_blacklist= on the command line
    for tok in $(cat /proc/cmdline); do
        case "$tok" in module_blacklist=*) list=${tok#module_blacklist=} ;; esac
    done
    for m in $BLACKLIST_REQUIRED; do
        case ",$list," in *",$m,"*) ;; *) die "kernel command line lacks module_blacklist entry '$m' (see the header of this script)" ;; esac
    done
    for m in $CONFLICTING_MODULES; do
        [ ! -e "/sys/module/$m" ] || die "module $m is loaded; this must be a fresh test boot"
    done
    # gpu_unlock (out-of-tree pre-driver register unlocker) acts only on its `targets`: refuse when it has any.
    local unlock_note=""
    if [ -e /sys/module/gpu_unlock ]; then
        case " $(cat /proc/cmdline) " in
            *" gpu_unlock.targets="*) die "gpu_unlock.targets= is on the kernel command line; drop it (or blacklist gpu_unlock) for the test boot" ;;
        esac
        m=$(cat /sys/module/gpu_unlock/parameters/targets 2>/dev/null)
        case "$m" in ''|'(null)') ;; *) die "gpu_unlock is loaded with targets=$m" ;; esac
        unlock_note="gpu_unlock loaded without targets"
        log "note: $unlock_note"
    fi
    [ -e "/sys/bus/pci/devices/$BDF" ] || die "GPU $BDF not present"
    [ "$(cat "/sys/bus/pci/devices/$BDF/device")" = "$(cfg DEVID)" ] || die "device at $BDF is not the prepared GPU"
    check_bar1 "$BDF"
    [ ! -e "/sys/bus/pci/devices/$BDF/driver" ] || die "GPU $BDF is bound to $(basename "$(readlink -f "/sys/bus/pci/devices/$BDF/driver")")"
    sha_ok "$GSP_FW_DST" "$GSP_FW_SHA256" || die "$GSP_FW_DST missing or wrong"
    for f in $BOOT_FW_NAMES; do sha_ok "$BOOT_FW_DIR/$f" "$(boot_fw_sha256 "$f")" || die "$BOOT_FW_DIR/$f missing or wrong"; done
    [ "$GSP_RM" != 615 ] || { check_fw615; check_userspace615; }
    case "$GSP_RM:$(cfg REF_DRIVER)" in
        615:615.71.09|580:580.178.04) ;;
        *) log "WARN: the reference results were recorded on driver '$(cfg REF_DRIVER)', not the GSP_RM=$GSP_RM release; the run is not compared with its own release (rerun prepare on that driver)" ;;
    esac
    for f in lib/libcuda.so.1 bin/nvidia-smi cuda-parity-suite native_hello.ptx nv_ioctl_capture.so; do
        [ -e "$PREP/$f" ] || die "$PREP/$f missing; rerun prepare"
    done
    # the benchmark is part of the run unless SKIP_PERF=1 says otherwise: never left out silently
    [ "${SKIP_PERF:-0}" = 1 ] || [ -f "$PREP/venv-cu128/.ok" ] \
        || die "the benchmark environment $PREP/venv-cu128 is missing (prepared with SKIP_PERF=1?): rerun prepare, or run with SKIP_PERF=1"
    holders=$(display_holders)
    [ -z "$holders" ] || die "processes hold the display (stop X / the display manager, e.g. sudo sv down <dm>):
$holders"
    [ -z "$(stuck_pids all)" ] || die "tasks are already stuck in uninterruptible sleep; not starting"
    case " $(cat /proc/cmdline) " in *" panic="[1-9]*) ;; *) log "WARN: no panic=<seconds> on the kernel command line: a kernel panic would freeze instead of restarting" ;; esac
    TAINT0=$(cat /proc/sys/kernel/tainted)

    cat <<EOF

nvidia_rs trial on $BDF ($(cfg DEVID)), kernel $krel, module $PREP/nvidia_rs.ko as checked (copy: $KO; git $(cfg GIT_REV)).
After you type YES the text console is switched off: the screen freezes or goes dark and stays so.
All results go to $PREP/run-<time>/. At the end, or when a step hangs, the machine restarts by
itself (sysrq: sync, read-only remount, restart). Worst case about $(worst_case_minutes) minutes; if nothing has
happened after that, press the reset button. Then boot normally and run: bash $SELF report
EOF
    printf 'Type YES to start: '
    read -r b
    [ "$b" = YES ] || die "not started"
    # the prompt may have been open a while: the kernel must still be as healthy as when the checks above ran
    # (same TAINT0 baseline, so a stop bit raised meanwhile stops here)
    local t_now stuck_now
    stuck_now=$(stuck_pids all | tr '\n' ' ')
    t_now=$(cat /proc/sys/kernel/tainted)
    [ $(( t_now & ~TAINT0 & TAINT_STOP_MASK )) -eq 0 ] && [ -z "${stuck_now// /}" ] \
        || die "kernel unhealthy since the checks (tainted $t_now, was $TAINT0; stuck [${stuck_now}]); not starting"

    RUN=$PREP/run-$(date +%Y%m%d-%H%M%S)
    # private until finish hands it to the preparing user (chown): root's kernel log stream goes into it
    mkdir -m 0700 "$RUN" || die "cannot create $RUN"
    NS=(unshare --mount --propagation private bash "$SELF" __ns "$RUN" "$BDF")
    exec > >(tee -ia "$RUN/console.log") 2>&1
    # the watchdog runs on these files: without them nothing below may touch the machine
    write_atomic "$RUN/step" setup && write_atomic "$RUN/deadline" "$(( $(now) + 300 ))" \
        || die "cannot write the watchdog's step and deadline files in $RUN; not starting"
    # Before the console goes dark nothing needs a restart: an interrupt just disarms and stops.
    trap 'touch "$RUN/disarm"; kill "${KMSG_PID:-0}" 2>/dev/null; echo "interrupted before start" >> "$RUN/summary.txt"; exit 130' INT TERM
    # dmesg --follow retries after EPIPE (ring-buffer overrun), unlike a plain read of /dev/kmsg.
    setsid dmesg --follow < /dev/null > "$RUN/kmsg-live.txt" 2>&1 &
    KMSG_PID=$!
    setsid bash "$SELF" __watchdog "$RUN" < /dev/null > /dev/null 2>&1 &
    local wd_pid=$!
    sleep 1
    if ! kill -0 "$wd_pid" 2>/dev/null; then
        kill "$KMSG_PID" 2>/dev/null
        die "the watchdog did not start; not starting (nothing has touched the GPU)"
    fi

    {
        echo "git: $(cfg GIT_REV)"; echo "kernel: $(uname -a)"; echo "cmdline: $(cat /proc/cmdline)"
        echo "tainted before: $TAINT0"; echo "device: $BDF $(cfg DEVID)"
        echo "ko sha256: $ko_sha"; echo "insmod: ${EXTRA_ARGS[*]} $INSMOD_ARGS pci_target=$BDF"; echo "extra insmod: ${EXTRA_INSMOD:-none}"
        echo "gsp_rm: $GSP_RM"
        echo "reference driver: $(cfg REF_DRIVER)"
        echo "offline gate: $(cfg OFFLINE_GATE)"
        if [ "$GSP_RM" = 615 ]; then
            for f in $FW615_NAMES; do echo "fw615 $f sha256: $(sha_of "$FW615_DIR/$f") bytes: $(stat -c %s "$FW615_DIR/$f")"; done
            echo "userspace615: $SMI615 sha256 $(sha_of "$SMI615"); nvml $(readlink -f "$(ldconfig -p | sed -n 's/.*libnvidia-ml\.so\.1 (libc6,x86-64) => //p' | head -n 1)")"
        fi
        [ -z "$unlock_note" ] || echo "note: $unlock_note"
    } > "$RUN/info.txt"
    # the run keeps the config and the references it is compared with: a later prepare replaces those in $PREP
    mkdir -p "$RUN/reference" && cp -p "$CONF" "$RUN/config" || die_disarmed "cannot snapshot $CONF into $RUN"
    [ ! -f "$PREP/validate.txt" ] || cp -p "$PREP/validate.txt" "$RUN/validate.txt" \
        || die_disarmed "cannot snapshot $PREP/validate.txt into $RUN"
    for f in $REF_FILES; do
        [ ! -f "$PREP/$f" ] || cp -p "$PREP/$f" "$RUN/reference/" || die_disarmed "cannot snapshot $PREP/$f into $RUN"
    done
    command -v lspci > /dev/null && timeout -k 10 30 lspci -vv -s "$BDF" > "$RUN/lspci-before.txt" 2>&1
    dmesg > "$RUN/dmesg-before.txt" 2>&1

    # From here on the screen is dark, so any interrupt ends in the restart path.
    trap 'finish "interrupted"' INT TERM
    # The firmware console draws into BAR1 of this GPU; stop it before the driver owns BAR1.
    local unbound=()
    for f in /sys/class/vtconsole/vtcon*; do
        grep -qi 'frame buffer' "$f/name" 2>/dev/null || continue
        if echo 0 > "$f/bind" && [ "$(cat "$f/bind" 2>/dev/null)" = 0 ]; then
            unbound+=("$f")
            echo "unbound console: $(cat "$f/name")" >> "$RUN/info.txt"
        else
            # nothing has touched the GPU yet: no restart needed, but the driver must not share BAR1 with it; the
            # consoles this run unbound (and this one, if its write went through) are bound again for the operator
            for b in "${unbound[@]}" "$f"; do echo 1 > "$b/bind" 2>/dev/null; done
            die_disarmed "could not unbind the framebuffer console $(cat "$f/name" 2>/dev/null); not loading nvidia_rs (consoles bound again)"
        fi
    done
    dmesg -n 1
    sync

    # shellcheck disable=SC2086
    step insmod "$B_INSMOD" insmod "$KO" "${EXTRA_ARGS[@]}" $INSMOD_ARGS "pci_target=$BDF"
    gate "insmod"
    [ "$STEP_RC" -eq 0 ] || finish "insmod failed (rc $STEP_RC)"
    for f in /sys/module/nvidia_rs/parameters/*; do echo "${f##*/}=$(cat "$f" 2>/dev/null)"; done > "$RUN/params.txt"
    command -v lspci > /dev/null && timeout -k 10 30 lspci -vv -s "$BDF" > "$RUN/lspci-after-insmod.txt" 2>&1

    step nodes "$B_NODES" bash -c 'for i in $(seq 60); do [ -c /dev/nvidia-rs-rmapi-ctl ] && ls /dev/nvidia-rs-rmapi-gpu[0-9]* && exit 0; sleep 1; done; ls -l /dev/nvidia-rs-* 2>&1; exit 1'
    gate "device-node discovery"
    [ "$STEP_RC" -eq 0 ] || finish "device nodes did not appear"

    if [ "$GSP_RM" = 615 ]; then
        # GSP-RM 615 with the 615 RM API: the installed 615 nvidia-smi, first open recorded. A failed first
        # open is not retried (nvidia_rs refuses a second 615 boot anyway).
        local v615
        step first_open "$B_FIRST_OPEN" "${NS[@]}" env "NV_CAPTURE_OUT=$RUN/capture-nvidia-smi.jsonl" \
            "LD_PRELOAD=$PREP/nv_ioctl_capture.so" "$SMI615"
        gate "the first open (615 nvidia-smi)"
        dmesg > "$RUN/dmesg-615.txt" 2>&1
        grep -E 'ga10x: |nvidia_rs' "$RUN/dmesg-615.txt" > "$RUN/r615.txt"
        v615=$(r615_verdict "$RUN/dmesg-615.txt")
        [ "$STEP_RC" -eq 0 ] || finish "615: first open failed (nvidia-smi rc $STEP_RC); $v615"
        recorded capture-nvidia-smi.jsonl "first open"
        # 615 evidence only with positive proof that GSP-RM 615 runs under the 615 RM API: a fallback to 580 (or
        # a GPU that was not published by the GMC path) stops here instead of running under the 615 label
        grep -qE 'ga10x: (615|gmc): GSP-RM and kernel-side RM up; GPU published' "$RUN/dmesg-615.txt" \
            || finish "615: nvidia-smi ran, but the kernel log does not confirm GSP-RM 615 with its RM API; $v615"
        step smi_L "$B_SMI" "${NS[@]}" env "NV_CAPTURE_OUT=$RUN/capture-615-smi-L.jsonl" \
            "LD_PRELOAD=$PREP/nv_ioctl_capture.so" "$SMI615" -L
        gate "nvidia-smi -L (615)"
        required "nvidia-smi -L"
        recorded capture-615-smi-L.jsonl "nvidia-smi -L"
        step smi_q "$B_SMI" "${NS[@]}" env "NV_CAPTURE_OUT=$RUN/capture-615-smi-q.jsonl" \
            "LD_PRELOAD=$PREP/nv_ioctl_capture.so" "$SMI615" -q
        gate "nvidia-smi -q (615)"
        required "nvidia-smi -q"
        recorded capture-615-smi-q.jsonl "nvidia-smi -q"
        # the FB split as nvidia_rs reports it, before any CUDA load (compared with reference-fb-stats.json)
        step fb_stats 60 "${NS[@]}" python3 "$REPO/tools/probe_fb_stats.py"
        # rc 3: the probe's own deadline expired, a timeout like 124 (2: queries completed, some failed)
        [ "$STEP_RC" -ne 3 ] || STEP_RC=124
        gate "the FB accounting probe (615)"
        local fb_rc=$STEP_RC  # 0 every FB query answered, 2 some, 1 none or setup failed: counts toward the result
        # CUDA with the installed 615 libcuda (LD_LIBRARY_PATH is unset in the namespace in 615 mode)
        step capture_cuda_basic "$B_CUDA_BASIC" "${NS[@]}" env "NV_CAPTURE_OUT=$RUN/capture-cuda-basic.jsonl" \
            "LD_PRELOAD=$PREP/nv_ioctl_capture.so" python3 "$REPO/tools/ioctl_capture/cuda_basic.py"
        gate "cuda_basic.py (615)"
        recorded capture-cuda-basic.jsonl "cuda_basic.py"
        local cuda_verdict="cuda_basic rc $STEP_RC" passed=0
        if [ "$STEP_RC" -eq 0 ] && grep -q '^roundtrip_match True' "$RUN/capture_cuda_basic.out"; then
            cuda_verdict="$cuda_verdict, host-device round trip OK"
            # as in 580 mode: the parity suite, then the benchmark. A pass means every step completed; the stock
            # reference results are only kept beside the run (RUN/reference) for comparing afterwards
            local cu12 i
            cu12=$(ls -d "$PREP"/cu12libs/nvidia/*/lib 2>/dev/null | paste -sd: -)
            NS_EXTRA_LD=$cu12 step parity "$B_PARITY" "${NS[@]}" "$PREP/cuda-parity-suite" "$PREP/native_hello.ptx" "$BDF"
            gate "the parity suite (615)"
            cuda_verdict="$cuda_verdict; parity rc $STEP_RC"
            [ "$STEP_RC" -eq 0 ] && passed=1
            # no benchmark after a failed parity run, no further perf run after a failed one (as in 580 mode)
            if [ "$STEP_RC" -ne 0 ]; then
                cuda_verdict="$cuda_verdict; benchmark not run"
            elif [ "${SKIP_PERF:-0}" != 1 ]; then
                for i in $(seq "$PERF_RUNS"); do
                    step "perf$i" "$B_PERF" "${NS[@]}" "$PREP/venv-cu128/bin/python" -c "$(perf_snippet)"
                    gate "perf run $i (615)"
                    if [ "$STEP_RC" -ne 0 ]; then
                        passed=0; cuda_verdict="$cuda_verdict; perf run $i rc $STEP_RC, later runs skipped"
                        break
                    fi
                done
                cuda_verdict="$cuda_verdict; perf ran"
            fi
        else
            cuda_verdict="$cuda_verdict, round trip NOT confirmed"
        fi
        [ "$fb_rc" -eq 0 ] || { passed=0; cuda_verdict="$cuda_verdict; FB probe rc $fb_rc"; }
        dmesg > "$RUN/dmesg-615.txt" 2>&1
        grep -E 'ga10x: |nvidia_rs' "$RUN/dmesg-615.txt" > "$RUN/r615.txt"
        finish "615: nvidia-smi steps ran; $cuda_verdict; $v615" "$passed"
    fi
    # First open of the GPU node boots GSP-RM; record it, and stop if it fails (a failed boot is
    # retried in full by every later open, on a GPU in an unknown state).
    step first_open "$B_FIRST_OPEN" "${NS[@]}" env "NV_CAPTURE_OUT=$RUN/capture-nvidia-smi.jsonl" \
        "LD_PRELOAD=$PREP/nv_ioctl_capture.so" "$PREP/bin/nvidia-smi"
    gate "the first open (nvidia-smi)"
    [ "$STEP_RC" -eq 0 ] || finish "first open failed (nvidia-smi rc $STEP_RC)"
    recorded capture-nvidia-smi.jsonl "first open"
    step smi_L "$B_SMI" "${NS[@]}" "$PREP/bin/nvidia-smi" -L
    gate "nvidia-smi -L"
    required "nvidia-smi -L"
    step smi_q "$B_SMI" "${NS[@]}" "$PREP/bin/nvidia-smi" -q
    gate "nvidia-smi -q"
    required "nvidia-smi -q"
    step capture_cuda_basic "$B_CUDA_BASIC" "${NS[@]}" env "NV_CAPTURE_OUT=$RUN/capture-cuda-basic.jsonl" \
        "LD_PRELOAD=$PREP/nv_ioctl_capture.so" python3 "$REPO/tools/ioctl_capture/cuda_basic.py"
    gate "cuda_basic.py"
    recorded capture-cuda-basic.jsonl "cuda_basic.py"
    [ "$STEP_RC" -eq 0 ] || finish "cuda_basic.py failed (rc $STEP_RC); skipping the CUDA suite and benchmark"
    grep -q '^roundtrip_match True' "$RUN/capture_cuda_basic.out" \
        || finish "cuda_basic.py: host-device round trip did not match; skipping the CUDA suite and benchmark"

    local cu12 i
    cu12=$(ls -d "$PREP"/cu12libs/nvidia/*/lib 2>/dev/null | paste -sd: -)
    NS_EXTRA_LD=$cu12 step parity "$B_PARITY" "${NS[@]}" "$PREP/cuda-parity-suite" "$PREP/native_hello.ptx" "$BDF"
    gate "the parity suite"
    # a failed step stops the GPU work after it: a wrong parity result can mean corrupted device state, and the
    # benchmark would only load it further
    local passed=1 failed=""
    [ "$STEP_RC" -eq 0 ] || finish "the parity suite failed (rc $STEP_RC); benchmark not run"
    if [ "${SKIP_PERF:-0}" != 1 ]; then
        for i in $(seq "$PERF_RUNS"); do
            step "perf$i" "$B_PERF" "${NS[@]}" "$PREP/venv-cu128/bin/python" -c "$(perf_snippet)"
            gate "perf run $i"
            [ "$STEP_RC" -eq 0 ] || { passed=0; failed=" (perf run $i rc $STEP_RC; later runs skipped"; break; }
        done
    fi
    finish "all steps ran${failed:+$failed)}" "$passed"
}

report() {
    local run
    run=$(ls -d "$PREP"/run-*/ 2>/dev/null | tail -n 1)
    run=${run%/}
    [ -n "$run" ] || die "no run directory under $PREP"
    echo "run: $run"
    # a run that ended without finish (panic, freeze, reset) is still root's: take it over (mode stays 0700)
    if [ ! -x "$run" ] || [ ! -r "$run" ] || [ -n "$(find "$run" ! -user "$(id -un)" -print -quit 2>/dev/null)" ]; then
        log "$run (or files in it) belongs to root: taking it over with sudo chown"
        sudo chown -R "$(id -un):" "$run" || die "cannot take over $run; run: sudo chown -R $(id -un): $run"
    fi
    [ -r "$run/summary.txt" ] || [ ! -e "$run/summary.txt" ] || die "cannot read $run; run: sudo chown -R $(id -un): $run"
    if [ -f "$run/summary.txt" ]; then cat "$run/summary.txt"; else echo "(no summary: the run stopped before its first step finished)"; fi
    [ -e "$run/finished" ] || echo "NOTE: no 'finished' marker: the machine froze, panicked or was reset during step '$(cat "$run/step" 2>/dev/null)'"
    [ -f "$run/emergency.txt" ] && { echo "--- watchdog fired:"; cat "$run/emergency.txt"; }
    local last
    last=$(ls -t "$run"/dmesg-*.txt 2>/dev/null | head -n 1)
    [ -s "$run/kmsg-live.txt" ] && [ ! -e "$run/finished" ] && last=$run/kmsg-live.txt
    [ -s "$run/dmesg-emergency.txt" ] && last=$run/dmesg-emergency.txt
    if [ -n "$last" ]; then
        echo "--- kernel messages of interest ($last)"
        grep -iE 'nvidia_rs|nv_rs|gsp|xid|bug|oops|panic|call trace|warning|error|fail' "$last" | tail -n 60
    fi
    if [ -f "$run/r615.txt" ]; then
        echo "--- 615 ($run/r615.txt)"
        grep -E 'ga10x: (615|gmc|GSP-RM|RUSD|gsp|ucodes|booter|fwsec|WPR2|boot failed|unload|static info|heap|BAR1|GR0|runlists|events|internal control|kernel-side)|nvidia_rs: ga10x_gsp_rm' "$run/r615.txt" | tail -n 80
    fi
    for f in first_open smi_L capture_cuda_basic parity perf1; do
        [ -f "$run/$f.out" ] && { echo "--- $f"; tail -c 2000 "$run/$f.out"; echo; }
    done
    local tarball
    tarball="$PREP/$(basename "$run").tar.gz"
    if [ -f "$run/config" ]; then
        # the run carries its own config and references (snapshotted when it started)
        tar -czf "$tarball" -C "$PREP" "$(basename "$run")" || die "cannot write $tarball"
    else
        # a run from before the snapshot: the current config and references may belong to a later prepare
        echo "NOTE: $run has no config snapshot; packing the current $CONF and references, which may not be the run's"
        local refs=() f
        for f in $REF_FILES; do [ -f "$PREP/$f" ] && refs+=("$f"); done
        tar -czf "$tarball" -C "$PREP" "$(basename "$run")" config "${refs[@]}" || die "cannot write $tarball"
    fi
    echo "--- everything in one file: $tarball"
    echo "(the capture-*.jsonl files and nvidia-smi output contain the GPU's UUID: share privately)"
}

case "${1:-}" in
    prepare) prepare ;;
    run) run ;;
    report) report ;;
    reboot)
        [ "$(id -u)" = 0 ] || die "needs root"
        printf 'Restart now through sysrq (no clean service shutdown)? Type YES: '
        read -r ans
        [ "$ans" = YES ] && sysrq_reboot
        ;;
    __watchdog) watchdog "$2" ;;
    __ns) RUN=$2; BDF=$3; shift 3; ns_child "$RUN" "$BDF" "$@" ;;
    *) sed -n '2,13p' "$SELF"; exit 2 ;;
esac
