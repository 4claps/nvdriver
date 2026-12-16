# shellcheck shell=sh
# SPDX-License-Identifier: MIT
# Appended to the guest /init. SysRq can return before the kernel shuts down.
guest_poweroff() {
    /bin/busybox sync
    if /bin/busybox poweroff -f 2>/dev/null || echo o > /proc/sysrq-trigger; then
        i=0
        while [ "$i" -lt 10 ]; do
            /bin/busybox sleep 1
            i=$((i + 1))
        done
        failure="NV_RS_VM_FAIL_POWEROFF: guest still running 10 s after the power-off request"
    else
        failure="NV_RS_VM_FAIL_POWEROFF: poweroff failed and /proc/sysrq-trigger is not writable"
    fi
    echo "$failure"
    echo "$failure" > /dev/kmsg || :
    # panic=-1 and QEMU -no-reboot end the guest when PID 1 exits.
    exit 1
}
