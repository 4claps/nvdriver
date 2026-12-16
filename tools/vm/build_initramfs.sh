#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/target/vm"
FS="$OUT/root"
mkdir -p "$OUT"
# One build per output directory at a time, from the first change to the staging tree until the archive is
# published: the tree is shared between builds (and links in it are replaced), so an overlapping build could archive
# it half-updated. The lock is flock(2) on target/vm/.build.lock, taken through fd 9, which every staging command
# inherits: the kernel holds it while the shell or any command it started is alive and releases it when the last of
# them exits, so a killed build leaves nothing to clean up and its surviving staging work still excludes the next
# build (no PIDs, no stale state). flock -n is retried once a second (BusyBox flock has no -w) up to
# NV_RS_INITRAMFS_LOCK_WAIT seconds (default 600; tests shorten it); a build that gets no lock stages and
# publishes nothing. The lock file is never removed, and must not be removed or replaced by hand: a builder holding or
# waiting on the old file and one opening the new one would each get a lock. A waiter whose file was replaced anyway
# opens the current one and waits again.
if ! command -v flock >/dev/null 2>&1; then
    echo "error: flock (util-linux or BusyBox) is required to keep builds of $OUT apart" >&2
    exit 1
fi
trap 'exit 1' HUP INT TERM
exec 9>>"$OUT/.build.lock"
lock_wait=${NV_RS_INITRAMFS_LOCK_WAIT:-600}
# Some test builtins saturate an overflowing operand. printf reports overflow,
# but reads leading zeros as octal, so pass it the decimal digits without padding.
digits=${lock_wait#+}
digits=${digits#"${digits%%[!0]*}"}
if ! [ "$lock_wait" -ge 0 ] 2>/dev/null || ! printf '%d' "${digits:-0}" >/dev/null 2>&1; then
    echo "error: NV_RS_INITRAMFS_LOCK_WAIT must be a nonnegative integer: $lock_wait" >&2
    exit 1
fi
lock_waited=0
while :; do
    if flock -n 9; then
        # the lock counts only on the file the path names now; otherwise the current file is opened and the wait
        # goes on, within the same bound
        if [ "/proc/$$/fd/9" -ef "$OUT/.build.lock" ]; then
            break
        fi
        exec 9>>"$OUT/.build.lock"
    fi
    if [ "$lock_waited" -ge "$lock_wait" ]; then
        echo "error: another build_initramfs.sh still holds $OUT/.build.lock after $lock_waited s" >&2
        exit 1
    fi
    sleep 1
    lock_waited=$((lock_waited + 1))
done
# The staging tree is shared between builds, so it is cleared only under the lock:
# leftovers of an earlier build would otherwise be archived with this one.
rm -rf "$FS"
mkdir -p "$FS/bin" "$FS/dev" "$FS/proc" "$FS/sys" "$FS/tmp"

# A static busybox needs nothing else in the initramfs: prefer it when installed (Void: busybox-static installs
# /usr/bin/busybox.static next to the dynamic busybox).
BUSYBOX_BIN=${BUSYBOX:-$(command -v busybox.static 2>/dev/null || command -v busybox 2>/dev/null || echo /usr/bin/busybox)}
if [ ! -f "$BUSYBOX_BIN" ] || [ ! -r "$BUSYBOX_BIN" ]; then
    echo "error: busybox not found at $BUSYBOX_BIN (set BUSYBOX=...)" >&2
    exit 1
fi

# Library directories that are symlinks on the host are symlinks in the initramfs too. The guest has no
# ld.so.cache, so its dynamic loader looks only in its built-in directories: Void's glibc searches /usr/lib64/,
# which there is a link to /usr/lib, where ldd reports the libraries (with real directories the loader finds
# only itself and /init dies with "error while loading shared libraries"). Merged-/usr systems link /lib and
# /lib64 the same way. Links are made relative, so nothing written below the initramfs root leaves it.
# NV_RS_INITRAMFS_HOST_ROOT (tests only) inspects a fixture tree instead of /.
mirror_lib_dir_links() {
    m_root=$1
    m_host=${NV_RS_INITRAMFS_HOST_ROOT:-}
    for m_dir in lib lib64 lib32 usr/lib64 usr/lib32; do
        [ -L "$m_host/$m_dir" ] || continue
        m_target=$(readlink -f "$m_host/$m_dir") || continue
        m_target=${m_target#"$m_host"}
        case "$m_target" in /*) ;; *) continue ;; esac
        [ "$m_target" != "/$m_dir" ] || continue
        m_parent=$(dirname "/$m_dir")
        if [ "$m_parent" = / ]; then
            m_rel=${m_target#/}
        else
            m_rel=$(printf '%s' "$m_parent" | sed 's|/[^/]*|../|g')${m_target#/}
        fi
        if [ -L "$m_root/$m_dir" ] && [ "$(readlink "$m_root/$m_dir")" = "$m_rel" ]; then
            continue
        fi
        mkdir -p "$m_root$m_target" "$m_root$m_parent"
        rm -rf "$m_root/$m_dir"
        ln -s "$m_rel" "$m_root/$m_dir"
    done
}
# The staging tree outlives a build: a link mirrored by an earlier build whose host path is no longer a link would
# send later library copies through a stale alias. Such links go before anything is staged (only links: real
# directories are left alone), so the layout is the one a clean build of the current host gets.
drop_stale_lib_dir_links() {
    d_root=$1
    d_host=${NV_RS_INITRAMFS_HOST_ROOT:-}
    for d_dir in lib lib64 lib32 usr/lib64 usr/lib32; do
        if [ -L "$d_root/$d_dir" ] && [ ! -L "$d_host/$d_dir" ]; then
            rm -f "$d_root/$d_dir"
        fi
    done
}

# Copy the dynamic loader and shared libraries needed by a dynamically linked
# binary (e.g. distro busybox on Arch/CachyOS/Fedora without busybox-static).
# No-op for statically linked / non-dynamic executables; fails closed on ldd
# errors or missing shared libraries before publishing the archive.
stage_elf_deps() {
    bin=$1
    root=$2
    if ! command -v ldd >/dev/null 2>&1; then
        echo "error: ldd is required to stage executable dependencies" >&2
        return 1
    fi
    ldd_rc=0
    ldd_out=$(LC_ALL=C ldd "$bin" 2>&1) || ldd_rc=$?
    case "$ldd_out" in
        *"not found"*)
            echo "error: missing shared library for $bin:" >&2
            printf '%s\n' "$ldd_out" >&2
            return 1
            ;;
        *"not a dynamic executable"*|*"statically linked"*)
            return 0
            ;;
    esac
    if [ "$ldd_rc" -ne 0 ]; then
        echo "error: ldd failed for $bin (exit $ldd_rc):" >&2
        printf '%s\n' "$ldd_out" >&2
        return 1
    fi
    libs=$(printf '%s\n' "$ldd_out" | awk '{
        for (i = 1; i <= NF; i++) {
            if (substr($i, 1, 1) == "/") print $i;
        }
    }' | sort -u)
    [ -z "$libs" ] || mirror_lib_dir_links "$root"
    printf '%s\n' "$libs" | while IFS= read -r lib; do
        [ -n "$lib" ] || continue
        if [ ! -r "$lib" ]; then
            echo "error: unreadable shared library $lib required by $bin" >&2
            exit 1
        fi
        rel=${lib#/}
        mkdir -p "$root/$(dirname "$rel")"
        if [ -L "$lib" ]; then
            real=$(readlink -f "$lib")
            if [ -z "$real" ] || [ ! -r "$real" ]; then
                echo "error: broken symlink $lib required by $bin" >&2
                exit 1
            fi
            cp -L "$real" "$root/$rel"
        else
            cp "$lib" "$root/$rel"
        fi
    done
}

drop_stale_lib_dir_links "$FS"
cp "$BUSYBOX_BIN" "$FS/bin/busybox"
stage_elf_deps "$BUSYBOX_BIN" "$FS"
cp "$ROOT/target/vm-module/nv_rs_edu_test.ko" "$FS/test.ko"
cp "$ROOT/target/vm-module/rmapi_user_test" "$FS/rmapi_test"
stage_elf_deps "$FS/rmapi_test" "$FS"

stage=$(mktemp -d "$OUT/.initramfs.XXXXXXXX")
trap 'rm -f "$stage/vmlinuz" "$stage/legacy-vmlinuz" "$stage/files" "$stage/archive" "$stage/archive.gz" "$stage/edu-archive.gz"; rmdir "$stage"' 0

readable_kernel_image() {
    for image in "${NV_RS_INITRAMFS_HOST_ROOT:-}/usr/lib/modules/$1/vmlinuz" "${NV_RS_INITRAMFS_HOST_ROOT:-}/boot/vmlinuz-$1"; do
        if [ -f "$image" ] && [ -r "$image" ] && [ -s "$image" ]; then
            printf '%s\n' "$image"
            return 0
        fi
    done
    return 1
}

# NV_RS_VMLINUZ supplies a custom image for build_guest_test.sh's selected module release.
running_release=$(uname -r)
release=${KERNEL_UNAME:-$running_release}
if [ -n "${NV_RS_VMLINUZ:-}" ]; then
    cat "$NV_RS_VMLINUZ"
elif image=$(readable_kernel_image "$release"); then
    cat "$image"
else
    sudo -n cat "/boot/vmlinuz-$release"
fi > "$stage/vmlinuz"
if [ ! -s "$stage/vmlinuz" ]; then
    echo "error: empty kernel image" >&2
    exit 1
fi
cat > "$FS/init" <<'INIT'
#!/bin/busybox sh
/bin/busybox --install -s /bin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
# devtmpfs provides the real console even when the host stages an unprivileged archive.
exec </dev/console >/dev/console 2>&1
# Markers go to the kernel log as one write each (/dev/kmsg), never through the shared tty: a console line
# written by userspace can be split by a kernel message, a kmsg record cannot (guest boots printk.devkmsg=on).
mark() { echo "$*" > /dev/kmsg; }
mark NV_RS_VM_START
for irq_mode in 2 4; do
    if [ "$irq_mode" -eq 2 ]; then
        set -- NVreg_EnableMSI=0 NVreg_RegistryDwords=EnableMSI=1
    else
        set -- NVreg_EnableMSI=1 'NVreg_RegistryDwordsPerDevice=pci=0000:00:01.0;EnableMSI=0'
    fi
    if insmod /test.ko irq_allowed=$irq_mode "$@"; then
        mark NV_RS_VM_MODULE_LOADED_$irq_mode
        # RM API control and device nodes from userspace (tests/vm/rmapi_user_test.c).
        /rmapi_test || mark NV_RS_VM_RMAPI_FAIL exit $?
        if rmmod nv_rs_edu_test; then mark NV_RS_VM_CLEAN_UNLOAD_$irq_mode; else mark NV_RS_VM_UNLOAD_FAIL_$irq_mode; fi
    else
        mark NV_RS_VM_MODULE_FAIL_$irq_mode
    fi
done
INIT
cat "$ROOT/tools/vm/guest_poweroff.sh" >> "$FS/init"
echo guest_poweroff >> "$FS/init"
chmod +x "$FS/init"
# Check each writer before publishing either boot file. A POSIX pipeline only
# returns the last command's status, so gzip can hide a failed archive build.
(
    cd "$FS"
    find . -print0 > "$stage/files"
    cpio --null -o -H newc < "$stage/files" > "$stage/archive"
)
gzip -n -1 < "$stage/archive" > "$stage/archive.gz"
# A legacy builder replaces initramfs.cpio.gz. Its inode then differs from this build's archive.
ln "$stage/archive.gz" "$stage/edu-archive.gz"
# VFIO also reads vmlinuz and stages modules for the running kernel.
if [ "$release" = "$running_release" ]; then
    ln "$stage/vmlinuz" "$stage/legacy-vmlinuz"
fi
# An interrupted rebuild may replace a kernel before committing its archive.
# A retry keeps the old archive marked until this or a legacy builder replaces it.
archive="$OUT/initramfs.cpio.gz"
publishing="$OUT/.edu-publishing"
if [ -f "$archive" ] && ! [ "$archive" -ef "$publishing" ]; then
    ln -f "$archive" "$publishing"
fi
if [ -f "$stage/legacy-vmlinuz" ]; then
    mv "$stage/legacy-vmlinuz" "$OUT/vmlinuz"
elif [ ! -e "$OUT/vmlinuz" ] && [ ! -L "$OUT/vmlinuz" ] &&
     image=$(readable_kernel_image "$running_release") &&
     cat "$image" > "$stage/legacy-vmlinuz" && [ -s "$stage/legacy-vmlinuz" ]; then
    # Seed a clean directory without replacing a cache created by another consumer.
    ln "$stage/legacy-vmlinuz" "$OUT/vmlinuz" || [ -e "$OUT/vmlinuz" ] || [ -L "$OUT/vmlinuz" ]
fi
mv "$stage/vmlinuz" "$OUT/edu-vmlinuz"
mv "$stage/edu-archive.gz" "$OUT/edu-initramfs.cpio.gz"
mv "$stage/archive.gz" "$archive"
rm -f "$publishing"
