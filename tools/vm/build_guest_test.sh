#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/target/vm-module"
mkdir -p "$OUT"

KBUILD_JOBS=${NV_RS_KBUILD_JOBS:-$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)}
case "$KBUILD_JOBS" in
    ''|*[!0-9]*|0*)
        echo "error: NV_RS_KBUILD_JOBS must be a positive integer: $KBUILD_JOBS" >&2
        exit 2
        ;;
esac

# Serialize concurrent guest module builds sharing $OUT (mirrors build_initramfs.sh).
# Only reuse or publish receipts when exclusive lock ownership is established.
LOCK_HELD=0
if command -v flock >/dev/null 2>&1; then
    exec 9>>"$OUT/.build.lock"
    while :; do
        if flock -n 9; then
            if [ "/proc/$$/fd/9" -ef "$OUT/.build.lock" ]; then
                LOCK_HELD=1
                break
            fi
            exec 9>>"$OUT/.build.lock"
        else
            sleep 1
        fi
    done
fi

cleanup_tmp() {
    rm -f \
        "$OUT/.hash.$$.tmp" \
        "$OUT/.hash.$$.list" \
        "$OUT/libnv_rs_abi.rlib.tmp.$$" \
        "$OUT/libnv_rs_core.rlib.tmp.$$" \
        "$OUT/rust_backing.o_binary.tmp.$$" \
        "$OUT/.libnv_rs_abi.receipt.tmp.$$" \
        "$OUT/.libnv_rs_core.receipt.tmp.$$" \
        "$OUT/.rust_backing.receipt.tmp.$$" \
        "$OUT/Makefile.tmp.$$"
}
trap cleanup_tmp EXIT
trap 'cleanup_tmp; exit 129' HUP
trap 'cleanup_tmp; exit 130' INT
trap 'cleanup_tmp; exit 143' TERM

copy_if_changed() {
    src=$1
    dst=$2
    if [ ! -f "$dst" ] || ! cmp -s "$src" "$dst"; then
        cp "$src" "$dst"
    fi
}

for source in pci_adapter dma_adapter irq_adapter clock_adapter nano_timer_adapter event_work_adapter rom_buffer scheduling_adapter thread_adapter thread_state_adapter rom_fw_adapter gpu_owner memory_copy clock_store_adapter registry_adapter software_manager_adapter; do
    copy_if_changed "$ROOT/kernel-open/nvidia/$source.c" "$OUT/$source.c"
    copy_if_changed "$ROOT/kernel-open/nvidia/$source.h" "$OUT/$source.h"
done
copy_if_changed "$ROOT/kernel-open/nvidia/firmware_store.h" "$OUT/firmware_store.h"
copy_if_changed "$ROOT/kernel-open/nvidia/gpu_bridge.h" "$OUT/gpu_bridge.h"
copy_if_changed "$ROOT/kernel-open/nvidia/system_memory_bridge.h" "$OUT/system_memory_bridge.h"
copy_if_changed "$ROOT/tests/vm/gpu_close_fault.c" "$OUT/gpu_close_fault.c"
# RM API control node: the production adapter, driven from guest userspace.
for name in rmapi_node.c rmapi_node.h rmapi_plat_io.h uvm_node.h nv_rs_wq.h dmabuf_p2p.c dmabuf_p2p.h ioctl_policy.h procfs_params.h; do
    copy_if_changed "$ROOT/kernel-open/nvidia/$name" "$OUT/$name"
done

gcc -O1 -Wall -Wextra -Werror -static -o "$OUT/rmapi_user_test" "$ROOT/tests/vm/rmapi_user_test.c"

for name in edu_adapter_test.c rom_fw_test.c rom_fw_test.h rom_cpu_test.c fault_word_test.c fault_word_test.h; do
    copy_if_changed "$ROOT/tests/vm/$name" "$OUT/$name"
done
copy_if_changed "$ROOT/tests/dma-mock/page_table_oracle.c" "$OUT/page_table_oracle.c"
for name in volta_dev_mmu.h gp100_dev_ram.h gv100_dev_ram.h; do
    copy_if_changed "$ROOT/abi/mmu/$name" "$OUT/$name"
done

cd "$ROOT"
# Match the output-tree and source-tree selectors in utils.mk.
KERNEL_SOURCES=${KERNEL_SOURCES:-${KDIR:-${SYSSRC:-/lib/modules/${KERNEL_UNAME:-$(uname -r)}/build}}}
KERNEL_BUILD=${KERNEL_OUTPUT:-${SYSOUT:-$KERNEL_SOURCES}}
KERNEL_CONFIG="$KERNEL_BUILD/.config"
RUSTC=${RUSTC:-$(command -v rustc || printf '%s/.cargo/bin/rustc' "${HOME:-}")}
RUSTFLAGS="--cfg=nv_rs_build_product_resolved --cfg=nv_rs_edu_guest --edition=2024 --target=x86_64-unknown-none -C opt-level=2 -C panic=abort -C relocation-model=static -C code-model=kernel -C llvm-args=--max-store-memcpy=4096 -C llvm-args=--max-store-memset=4096 -C no-redzone=yes -C force-frame-pointers=yes -C overflow-checks=yes -C embed-bitcode=yes"
# Mirror utils.mk kernel mitigation flags so the EDU guest module links and loads cleanly
# on IBT / call-padding / rethunk / retpoline / SLS kernels (e.g. Arch 7.x, Ubuntu 7.0).
if [ -r "$KERNEL_CONFIG" ]; then
    if grep -q '^CONFIG_X86_KERNEL_IBT=y$' "$KERNEL_CONFIG" 2>/dev/null; then
        RUSTFLAGS="$RUSTFLAGS -Z cf-protection=branch -C jump-tables=no"
        export RUSTC_BOOTSTRAP=1
    fi
    if grep -Eq '^CONFIG_MITIGATION_RETHUNK=y$|^CONFIG_RETHUNK=y$' "$KERNEL_CONFIG" 2>/dev/null; then
        RUSTFLAGS="$RUSTFLAGS -Z function-return=thunk-extern"
        export RUSTC_BOOTSTRAP=1
    fi
    if grep -Eq '^CONFIG_MITIGATION_RETPOLINE=y$|^CONFIG_RETPOLINE=y$' "$KERNEL_CONFIG" 2>/dev/null; then
        RUSTFLAGS="$RUSTFLAGS -Z retpoline-external-thunk -C jump-tables=no -C unsafe-allow-abi-mismatch=retpoline,retpoline-external-thunk"
        export RUSTC_BOOTSTRAP=1
    fi
    if grep -Eq '^CONFIG_MITIGATION_SLS=y$|^CONFIG_SLS=y$' "$KERNEL_CONFIG" 2>/dev/null; then
        RUSTFLAGS="$RUSTFLAGS -C target-feature=+harden-sls-ret,+harden-sls-ijmp"
    fi
    if grep -q '^CONFIG_CALL_PADDING=y$' "$KERNEL_CONFIG" 2>/dev/null; then
        PAD_BYTES=$(sed -n 's/^CONFIG_FUNCTION_PADDING_BYTES=\([0-9][0-9]*\)$/\1/p' "$KERNEL_CONFIG" 2>/dev/null | head -n 1)
        PAD_BYTES=${PAD_BYTES:-16}
        RUSTFLAGS="$RUSTFLAGS -Z patchable-function-entry=${PAD_BYTES},${PAD_BYTES}"
        export RUSTC_BOOTSTRAP=1
    fi
    if grep -q '^CONFIG_FUNCTION_ALIGNMENT_16B=y$' "$KERNEL_CONFIG" 2>/dev/null; then
        RUSTFLAGS="$RUSTFLAGS -C llvm-args=-align-all-functions=4"
    fi
fi

# Content-hashed receipts skip unchanged guest Rust compiles while staying safe
# under git checkout (backwards mtimes), flag/toolchain changes, and fixture trees
# without src/ (tests/vm/test_guest_module_build.py).
RUSTC_VER=$("$RUSTC" -vV 2>/dev/null || true)
# The archive tools follow AR and NM, as they do in src/nvidia/Makefile. GNU nm cannot list
# the Rust LTO members of the backing archive when the LLVM plugin it loads is older than
# rustc's LLVM; NM=llvm-nm (for example the one in rustup's llvm-tools component) can.
AR=${AR:-ar}
NM=${NM:-nm}
BINUTILS_VER=""
for _tool in "$AR" "$NM" ld objcopy; do
    _tpath=$(command -v "$_tool" 2>/dev/null || true)
    # The whole output: llvm tools print the same banner line for every release and the
    # version below it.
    _tver=$("$_tool" --version 2>&1 || true)
    BINUTILS_VER="${BINUTILS_VER}${_tool}=${_tpath}|${_tver}
"
done
unset _tool _tpath _tver
HASH_READY=0
if [ "$LOCK_HELD" = 1 ] && [ -n "$RUSTC_VER" ] && [ -d src/common/abi/src ] && [ -d src/nvidia/src ] && [ -d src/nvidia/kernel ] && command -v sha256sum >/dev/null 2>&1; then
    HASH_READY=1
fi

hash_files() {
    h_tmp="$OUT/.hash.$$.tmp"
    h_list="$OUT/.hash.$$.list"
    rm -f "$h_tmp" "$h_list"
    printf '%s\n%s\n%s\n' "$RUSTC" "$RUSTC_VER" "$RUSTFLAGS" > "$h_tmp"
    "$@" > "$h_list"
    if [ ! -s "$h_list" ]; then
        rm -f "$h_tmp" "$h_list"
        return 1
    fi
    LC_ALL=C sort "$h_list" >> "$h_tmp"
    h_out=$(sha256sum "$h_tmp")
    rm -f "$h_tmp" "$h_list"
    printf '%s\n' "${h_out%% *}"
}

receipt_matches() {
    artifact=$1
    receipt=$2
    in_hash=$3
    [ "$HASH_READY" = 1 ] && [ -n "$in_hash" ] && [ -f "$artifact" ] && [ -f "$receipt" ] || return 1
    r_out=$(sha256sum "$artifact")
    printf '%s %s\n' "$in_hash" "${r_out%% *}" | cmp -s - "$receipt"
}

write_receipt() {
    artifact=$1
    receipt=$2
    in_hash=$3
    post_hash=$4
    if [ "$HASH_READY" = 1 ] && [ -n "$in_hash" ] && [ "$in_hash" = "$post_hash" ] && [ -f "$artifact" ]; then
        r_out=$(sha256sum "$artifact")
        printf '%s %s\n' "$in_hash" "${r_out%% *}" > "$receipt.tmp.$$"
        mv -f "$receipt.tmp.$$" "$receipt"
    fi
}

abi_inputs() {
    find src/common/abi/src/ -type f \( -name '*.rs' -o -name '*.bin' \) -exec sha256sum -- {} +
}
core_inputs() {
    sha256sum -- "$OUT/libnv_rs_abi.rlib"
    find src/nvidia/src/ -type f \( -name '*.rs' -o -name '*.bin' \) -exec sha256sum -- {} +
}
backing_inputs() {
    printf '%s' "$BINUTILS_VER"
    sha256sum -- "$OUT/libnv_rs_abi.rlib" "$OUT/libnv_rs_core.rlib" tools/prepare_kernel_archive.py tools/vm/build_guest_test.sh
    find src/nvidia/kernel/ tests/vm/ -type f \( -name '*.rs' -o -name '*.bin' \) -exec sha256sum -- {} +
}

ABI_RECEIPT="$OUT/.libnv_rs_abi.receipt"
abi_pre=""
if [ "$HASH_READY" = 1 ]; then
    abi_pre=$(hash_files abi_inputs)
fi
if ! receipt_matches "$OUT/libnv_rs_abi.rlib" "$ABI_RECEIPT" "$abi_pre"; then
    rm -f "$ABI_RECEIPT" "$OUT/libnv_rs_abi.rlib.tmp.$$"
    "$RUSTC" $RUSTFLAGS --crate-name nv_rs_abi --crate-type=rlib src/common/abi/src/lib.rs -o "$OUT/libnv_rs_abi.rlib.tmp.$$"
    if [ -f "$OUT/libnv_rs_abi.rlib.tmp.$$" ]; then
        mv -f "$OUT/libnv_rs_abi.rlib.tmp.$$" "$OUT/libnv_rs_abi.rlib"
    fi
    if [ "$HASH_READY" = 1 ]; then
        write_receipt "$OUT/libnv_rs_abi.rlib" "$ABI_RECEIPT" "$abi_pre" "$(hash_files abi_inputs)"
    fi
fi

CORE_RECEIPT="$OUT/.libnv_rs_core.receipt"
core_pre=""
if [ "$HASH_READY" = 1 ] && [ -f "$OUT/libnv_rs_abi.rlib" ]; then
    core_pre=$(hash_files core_inputs)
fi
if ! receipt_matches "$OUT/libnv_rs_core.rlib" "$CORE_RECEIPT" "$core_pre"; then
    rm -f "$CORE_RECEIPT" "$OUT/libnv_rs_core.rlib.tmp.$$"
    "$RUSTC" $RUSTFLAGS --crate-name nv_rs_core --crate-type=rlib src/nvidia/src/lib.rs --extern nv_rs_abi="$OUT/libnv_rs_abi.rlib" -o "$OUT/libnv_rs_core.rlib.tmp.$$"
    if [ -f "$OUT/libnv_rs_core.rlib.tmp.$$" ]; then
        mv -f "$OUT/libnv_rs_core.rlib.tmp.$$" "$OUT/libnv_rs_core.rlib"
    fi
    if [ "$HASH_READY" = 1 ] && [ -f "$OUT/libnv_rs_abi.rlib" ]; then
        write_receipt "$OUT/libnv_rs_core.rlib" "$CORE_RECEIPT" "$core_pre" "$(hash_files core_inputs)"
    fi
fi

BACKING_RECEIPT="$OUT/.rust_backing.receipt"
backing_pre=""
if [ "$HASH_READY" = 1 ] && [ -f "$OUT/libnv_rs_abi.rlib" ] && [ -f "$OUT/libnv_rs_core.rlib" ]; then
    backing_pre=$(hash_files backing_inputs)
fi
if ! receipt_matches "$OUT/rust_backing.o_binary" "$BACKING_RECEIPT" "$backing_pre"; then
    rm -f "$BACKING_RECEIPT" "$OUT/rust_backing.o_binary.tmp.$$"
    "$RUSTC" $RUSTFLAGS --crate-name vm_rust_backing --crate-type=staticlib -C lto=fat tests/vm/rust_backing.rs --extern nv_rs_abi="$OUT/libnv_rs_abi.rlib" --extern nv_rs_core="$OUT/libnv_rs_core.rlib" -L dependency="$OUT" -o "$OUT/libvm_rust_backing.a"
    python3 "$ROOT/tools/prepare_kernel_archive.py" "$OUT/libvm_rust_backing.a" "$OUT/libvm_rust_backing.kernel.a" --ar "$AR" --nm "$NM"
    ld -r --gc-sections --whole-archive "$OUT/libvm_rust_backing.kernel.a" --no-whole-archive -u vm_rust_backing -u vm_rust_backing_size -u vm_rust_backing_align -u vm_gpu_lease_size -u vm_gpu_lease_acquire -u vm_gpu_lease_ready -u vm_gpu_lease_drop -u vm_gpu_registers_size -u vm_gpu_registers_acquire -u vm_gpu_registers_read -u vm_gpu_registers_write -u vm_gpu_registers_drop -u vm_gpu_locked_size -u vm_gpu_locked_acquire -u vm_cold_msi_config -u vm_gpu_locked_read -u vm_gpu_locked_write -u vm_gpu_locked_drop -u vm_gpu_waited_acquire -u vm_native_memory -u vm_gpu_registry_probe -u vm_gpu_registry_removed -u vm_nano_timer -u vm_os_event -u vm_device_software -u vm_first_open_cpu_state -u vm_software_manager_init -u vm_software_manager_shutdown -u vm_nano_size -u vm_nano_hold -u vm_nano_removed -u vm_host_services -u vm_host_irq_services -u vm_thread_state -u nv_rs_gpu_state_size -u nv_rs_gpu_state_align -u nv_rs_gpu_prepare_owned -u nv_rs_gpu_set_probe_identity -u nv_rs_gpu_first_open -u nv_rs_gpu_registry_publish -u nv_rs_gpu_registry_retire -u nv_rs_gpu_mark_removed -u nv_rs_gpu_release_driver -u nv_rs_gpu_retry_cleanup -u nv_rs_gpu_pm_retry_dma_leases -u nv_rs_gpu_retry_gp100_hbm_restore -u nv_rs_gpu_retry_gv100_p0_restore -u nv_rs_gpu_close -u nv_rs_sysmem_state_size -u nv_rs_sysmem_state_align -u nv_rs_sysmem_prepare -u nv_rs_sysmem_allocate -u nv_rs_sysmem_close -u nv_rs_rmapi_state_size -u nv_rs_rmapi_state_align -u nv_rs_rmapi_init -u nv_rs_rmapi_gpu_add -u nv_rs_rmapi_gpu_remove -u nv_rs_rmapi_hbm_slot_reclaim -u nv_rs_rmapi_gpu_minor -u nv_rs_rmapi_gpu_uuid -u nv_rs_rmapi_gpu_open -u nv_rs_rmapi_attach_register_count -u nv_rs_rmapi_attach_register -u nv_rs_rmapi_gpu_needs_registers -u nv_rs_rmapi_gpu_attach_registers -u nv_rs_rmapi_set_host_bridge -u nv_rs_rmapi_set_cpu_info -u nv_rs_rmapi_set_force_p2p -u nv_rs_rmapi_set_gsp_abi -u nv_rs_rmapi_set_driver_version -u nv_rs_rmapi_hint_caller_version -u nv_rs_rmapi_set_strict_version_check -u nv_rs_rmapi_get_driver_version -u nv_rs_rmapi_gpu_release -u nv_rs_rmapi_register_fd -u nv_rs_rmapi_resolve_dmabuf_object -u nv_rs_rmapi_dmabuf_unpin -u nv_rs_rmapi_prepare -u nv_rs_rmapi_prepare_alloc -u nv_rs_rmapi_nested_plan -u nv_rs_rmapi_execute -u nv_rs_rmapi_reserve_build_version -u nv_rs_rmapi_finish_build_version -u nv_rs_rmapi_copy_fault -u nv_rs_rmapi_close -u nv_rs_rmapi_rc_recover_fault -u nv_rs_gpu_nice_set_policy -u nv_rs_gpu_nice_get_policy -u nv_rs_gpu_nice_refresh_fallbacks -u nv_rs_gpu_nice_get_row -u nv_rs_gpu_nice_active_count -u nv_rs_gpu_nice_has_tracked -u nv_rs_gpu_nice_list_pids -u nv_rs_gpu_nice_query_pid -u nv_rs_gpu_nice_preview_nice -u nv_rs_gpu_nice_set_pid -u nv_rs_gpu_nice_sync_pid -u nv_rs_gpu_nice_drain -u nv_rs_gpu_nice_desktop_comm -u nv_rs_gpu_nice_copy_custom_comms -u nv_rs_gpu_nice_drm_master -u nv_rs_alloc_reg_can_admit -u nv_rs_alloc_reg_reserve -u nv_rs_alloc_reg_unreserve -u nv_rs_alloc_reg_reserve_map -u nv_rs_alloc_reg_unreserve_map -u nv_rs_alloc_reg_charge_map -u nv_rs_alloc_reg_map_fresh_need -u nv_rs_alloc_reg_return_map_charge -u nv_rs_alloc_reg_pool_popped -u nv_rs_alloc_reg_pool_trim_target -u nv_rs_alloc_reg_pool_trim_target_fresh -u nv_rs_alloc_reg_pool_claim -u nv_rs_alloc_reg_release_charge -u nv_rs_alloc_reg_reserved_pages -u nv_rs_alloc_reg_charge_extra -u nv_rs_alloc_reg_uncharge_extra -u nv_rs_alloc_reg_charge_shared -u nv_rs_alloc_reg_uncharge_shared -u nv_rs_alloc_reg_insert -u nv_rs_alloc_reg_find -u nv_rs_alloc_reg_retain -u nv_rs_alloc_reg_retain_any -u nv_rs_alloc_reg_retain_ptr -u nv_rs_alloc_reg_mark_freed_and_put -u nv_rs_alloc_reg_put_token -u nv_rs_alloc_reg_put_ptr -u nv_rs_alloc_reg_for_each -u nv_rs_alloc_reg_total_pages -u nv_rs_alloc_reg_pop_any -u nv_rs_alloc_reg_abandon -u nv_rs_alloc_reg_release_storage -u nv_rs_dma_reg_find -u nv_rs_dma_reg_can_admit -u nv_rs_dma_reg_insert -u nv_rs_dma_reg_mark_needs_sync -u nv_rs_dma_reg_clear_needs_sync -u nv_rs_dma_reg_has_any_needs_sync -u nv_rs_dma_reg_slot_len -u nv_rs_dma_reg_entry_at -u nv_rs_dma_reg_remove -u nv_rs_dma_reg_pop_for_alloc -u nv_rs_dma_reg_pop_for_dev -u nv_rs_dma_reg_for_each_alloc -u nv_rs_file_map_insert_alloc -u nv_rs_file_map_insert_io -u nv_rs_file_map_insert_io_scatter -u nv_rs_file_map_get -u nv_rs_file_map_take -u nv_rs_file_map_remove -u nv_rs_gpu_slot_activate -u nv_rs_gpu_slot_deactivate -u nv_rs_gpu_slot_is_live_gen -u nv_rs_gpu_slot_set_numa -u nv_rs_gpu_slot_validate_bar0 -u nv_rs_gpu_slot_validate_bar1 -u nv_rs_gpu_pm_has_resume_failed -u nv_rs_gpu_pm_is_runtime_suspended -u nv_rs_gpu_pm_is_suspended -u nv_rs_modeset_register_gpu -u nv_rs_modeset_unregister_gpu -u nv_rs_sysmem_pool_push -u nv_rs_sysmem_pool_pop_batch -u nv_rs_sysmem_pool_pop_for_trim -u nv_rs_sysmem_pool_len -u nv_rs_sysmem_pool_release_storage -u nv_rs_sysmem_make_uncached -u nv_rs_sysmem_may_release -u nv_rs_pinned_area_bytes -u nv_rs_pinned_range_cache -u nv_rs_pinned_sources_add -u nv_rs_uvm_dma_bits_for_boot0 -u nv_rs_rmapi_os_desc_request -u nv_rs_rmapi_drain_uvm_unpins -o "$OUT/rust_backing.o_binary.tmp.$$"
    # --strip-debug: with -C lto=fat the object carries core's DWARF, which pahole cannot encode
    # when the kernel builds module BTF (same failure #42 fixed for the production module).
    objcopy --strip-debug --remove-section=.llvmbc --remove-section=.llvmcmd --remove-section=.eh_frame --remove-section=.eh_frame_hdr --remove-section=.gcc_except_table "$OUT/rust_backing.o_binary.tmp.$$"
    if [ -f "$OUT/rust_backing.o_binary.tmp.$$" ]; then
        mv -f "$OUT/rust_backing.o_binary.tmp.$$" "$OUT/rust_backing.o_binary"
    fi
    if [ "$HASH_READY" = 1 ] && [ -f "$OUT/libnv_rs_abi.rlib" ] && [ -f "$OUT/libnv_rs_core.rlib" ]; then
        write_receipt "$OUT/rust_backing.o_binary" "$BACKING_RECEIPT" "$backing_pre" "$(hash_files backing_inputs)"
    fi
fi

# Kbuild resolves the physical module directory, which can be outside the checkout.
copy_if_changed "$ROOT/kernel-open/compat_probes.mk" "$OUT/compat_probes.mk"
cat > "$OUT/Makefile.tmp.$$" <<'MAKEFILE'
include $(src)/compat_probes.mk
obj-m += nv_rs_edu_test.o
nv_rs_edu_test-y := edu_adapter_test.o pci_adapter.o dma_adapter.o irq_adapter.o clock_adapter.o nano_timer_adapter.o event_work_adapter.o rom_buffer.o rom_cpu_test.o scheduling_adapter.o thread_adapter.o thread_state_adapter.o rom_fw_adapter.o rom_fw_test.o fault_word_test.o gpu_owner.o gpu_close_fault.o memory_copy.o clock_store_adapter.o registry_adapter.o software_manager_adapter.o dmabuf_p2p.o rmapi_node.o rust_backing.o page_table_oracle.o
ccflags-y += -DNV_RS_PCI_TEST_EDU -DNV_RS_ROM_FW_VM_FIXTURE -Dnv_rs_dma_context_close=nv_rs_dma_context_close_inner
ifeq ($(NV_RS_EDU_FORCE_SCALAR_MMAP),1)
ccflags-y += -DNV_RS_EDU_FORCE_SCALAR_MMAP
endif
quiet_cmd_rustcopy = RUSTOBJ $@
      cmd_rustcopy = cp $< $@
targets += rust_backing.o
$(obj)/rust_backing.o: $(src)/rust_backing.o_binary FORCE
	$(call if_changed,rustcopy)
MAKEFILE
copy_if_changed "$OUT/Makefile.tmp.$$" "$OUT/Makefile"
rm -f "$OUT/Makefile.tmp.$$"
# clang-built kernels need LLVM=1 for external modules (see utils.mk).
if [ -z "${LLVM+x}" ] && grep -q '^CONFIG_CC_IS_CLANG=y$' "$KERNEL_BUILD/.config" 2>/dev/null; then export LLVM=1; fi
make -C "$KERNEL_BUILD" -j"$KBUILD_JOBS" M="$OUT" modules
RUSTC="$RUSTC" python3 "$ROOT/tools/vm/verify_rust_guest.py" --build-flags="$RUSTFLAGS"
