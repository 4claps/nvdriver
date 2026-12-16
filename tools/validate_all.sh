#!/bin/bash
# The handoff's full validation list. Prints one PASS/FAIL/SKIP line per step; logs go
# to target/validate-logs/. A strict ledger failure stops before compilation.
# Exit status is nonzero if any step failed.
# Pass --offline (or NV_RS_SKIP_LIVE=1) to skip the host-kernel `run_live_control.py` step.
cd "$(dirname "$0")/.." || exit 2
export PATH="$HOME/.cargo/bin:$PATH"
SKIP_LIVE=${NV_RS_SKIP_LIVE:-0}
for arg in "$@"; do
    case "$arg" in
        --offline) SKIP_LIVE=1 ;;
        -h|--help)
            echo "usage: $0 [--offline]"
            exit 0
            ;;
        *)
            echo "unknown option: $arg" >&2
            exit 2
            ;;
    esac
done
case "$SKIP_LIVE" in
    0|1) ;;
    *) echo "invalid NV_RS_SKIP_LIVE=$SKIP_LIVE (expected 0 or 1)" >&2; exit 2 ;;
esac
LOGS=target/validate-logs; mkdir -p "$LOGS"; rc=0
step() {
    local name=$1
    shift
    if "$@" >"$LOGS/$name.log" 2>&1; then
        echo "PASS $name"
    else
        echo "FAIL $name (see $LOGS/$name.log)"
        rc=1
        return 1
    fi
}
skip77_step() {
    local n=$1 c
    shift
    "$@" >"$LOGS/$n.log" 2>&1
    c=$?
    case $c in
        0) echo "PASS $n" ;;
        77) echo "SKIP $n (see $LOGS/$n.log)" ;;
        *) echo "FAIL $n (see $LOGS/$n.log)"; rc=1 ;;
    esac
}
optional_step() {
    local n=$1
    shift
    if "$@" >"$LOGS/$n.log" 2>&1; then
        echo "PASS $n"
    elif [ "$?" -eq 2 ]; then
        echo "SKIP $n (see $LOGS/$n.log)"
    else
        echo "FAIL $n (see $LOGS/$n.log)"
        rc=1
    fi
}
STOCK_KMODS_DIR=${NV_RS_STOCK_KMODS_DIR:-target/stock-580-kmods}
if [ -f "$STOCK_KMODS_DIR/nvidia/nv-kernel.o_binary" ]; then
    step parity_ledger_strict python3 tools/build_parity_ledger.py --strict --check || exit "$rc"
else
    echo "SKIP parity_ledger_strict (stock 580.178.04 binaries not present in $STOCK_KMODS_DIR)"
fi
step fmt cargo fmt --all -- --check
step clippy cargo clippy --workspace --all-targets -- -D warnings
step test cargo test --workspace
step dev_health_module_state python3 tests/offline/test_dev_health_module_state.py
step generation_integration env NV_RS_VERIFY_GENERATION=1 python3 tests/offline/test_generation_integration.py
step test_uninstall_unbind_order python3 tests/offline/test_uninstall_unbind_order.py
step board_reference python3 tests/offline/test_board_reference.py
step hda_audio_probe python3 tests/offline/test_hda_audio_probe.py
step gsp_firmware_store python3 tests/offline/test_gsp_firmware_store.py
step startup_provenance python3 tests/offline/test_startup_provenance.py
step test_bind_dev_nodes python3 tests/offline/test_dev_loop_and_fw_extractor.py TestBindDevNodesArguments
step ga10x_firmware_request python3 tools/test_ga10x_firmware_request.py src/nvidia/kernel/ga10x_gsp.rs src/nvidia/src/gpu/gsp_image.rs
step ga10x_parity_cleanup python3 tests/vm/test_ga10x_core_parity_cleanup.py
step gsp_radix3_adapter python3 tests/offline/test_gsp_radix3_adapter.py
step ga10x_cmdq_push python3 tools/test_ga10x_cmdq_push.py src/nvidia/kernel/ga10x_gsp.rs src/nvidia/src/gpu/ga10x_gsp.rs
step test_dev_reload python3 tests/offline/test_dev_loop_and_fw_extractor.py TestDevLoopScripts
skip77_step ac_unplug_helpers bash tests/vm/test_ac_unplug_log_helpers.sh # exit 77 = parts skipped (no user systemd 254, noexec tmp); a syntax error (2) is a FAIL
step gpu_load_gate python3 tests/vm/test_gpu_load_gate.py
step test_selected_device_aliases python3 tests/offline/test_dev_loop_and_fw_extractor.py TestSelectedDeviceAliases
step test_ioctl_capture python3 tests/offline/test_ioctl_capture.py
step test_capture_verdict_tools python3 tests/offline/test_capture_hello_and_verdict_tools.py
step desktop_output_route python3 tests/vm/test_desktop_output_route.py
step connector_edid python3 tests/vm/test_connector_edid.py
step gl_vk_probe_args python3 tests/vm/test_gl_vk_probe_args.py
step gl_vk_probe_egl_device python3 tests/vm/test_gl_vk_probe_egl_device.py
step desktop_smoke_args python3 tests/vm/test_desktop_smoke_args.py
step desktop_crc python3 tests/vm/test_desktop_crc.py
step desktop_gl_probe_gate python3 tests/offline/test_verify_desktop_gl_probe.py
step desktop_acceptance_script python3 tests/offline/test_verify_desktop_acceptance.py
for t in device_software software_manager timeout_runtime pf_software dma_bridge clock_store file_cleanup gpu_arch_codegen gpu_registry pci_bridge registry_bridge rom_capture_bridge system_memory_bridge thread_state_bridge wpr_shadow_owner; do step test_$t sh tools/test_$t.sh; done
optional_step test_native_compute sh tools/test_native_compute.sh
step test_kernel_unit sh tools/test_kernel_unit.sh
step test_kernel_make_flags python3 tests/offline/test_kernel_make_flags.py
step test_kernel_module_gate python3 tests/kernel-module-gate/test_gate_cases.py
step test_symbol_conformance python3 tests/kernel-module-gate/test_symbol_conformance.py
step test_replay_uvm_status python3 tests/offline/test_replay_uvm_status.py
step test_kernel_archive python3 tests/kernel-module-gate/test_kernel_archive.py
step test_first_open_verdict python3 tests/first-open-verdict/test_runner.py
step test_parity_ledger python3 tests/parity-ledger/test_ledger_integrity.py
step composable_qualification python3 tests/offline/test_qualify_composable_hardware.py
step qualification_assembly python3 tests/offline/test_assemble_qualification_evidence.py
step build_receipt python3 tests/offline/test_build_receipt.py
step qualification_cargo python3 tests/offline/test_qualification_cargo.py
step evidence_json python3 tests/offline/test_evidence_json.py
for t in gpu_firmware_owner lsf_image_owner; do step test_$t bash tools/test_$t.sh; done
step ctrl_ext_commands python3 tools/check_ctrl_ext_commands.py
step test_nvkms_idle_base_channel python3 tests/vm/test_nvkms_idle_base_channel.py
step modules make modules
step audit make -C src/nvidia audit-codegen
step native_codegen python3 tools/check_native_codegen.py
optional_step gsp_620_headers python3 tools/oracle_gsp_620.py
optional_step gp106_oracles bash tools/gp106/check.sh all
skip_step() {
    local name=$1 reason=$2
    echo "$reason" >"$LOGS/$name.log"
    echo "SKIP $name ($reason)"
}
if ! step guest_build sh tools/vm/build_guest_test.sh; then
    skip_step initramfs "guest build failed"
    skip_step guest "guest build failed"
    skip_step guest_iommu "guest build failed"
elif ! step initramfs sh tools/vm/build_initramfs.sh; then
    skip_step guest "initramfs build failed"
    skip_step guest_iommu "initramfs build failed"
else
    step guest python3 tools/vm/run_guest.py
    step guest_iommu python3 tools/vm/run_guest.py --iommu
fi
step result_gate python3 tests/vm/test_result_gate.py
step run_guest_report python3 tests/vm/test_run_guest_report.py
step git_isolation python3 tests/offline/test_git_isolation.py
step guest_poweroff_marker python3 tests/offline/test_guest_poweroff_marker.py
# A fresh tree needs the compat32 probe before the live control test can run.
# Never load the module after an earlier validation step failed: the repeated
# checks in this invocation are authoritative even when a prior offline run
# passed.
if [ "$rc" -ne 0 ]; then
    skip_step live "an earlier validation step failed"
elif [ "$SKIP_LIVE" = "1" ]; then
    skip_step live "--offline / NV_RS_SKIP_LIVE=1"
elif [ ! -x target/compat32-rust-driver ] && ! step compat32_build python3 tools/build_compat32_probe.py \
        --node /dev/nvidia-rsctl --out target/compat32-rust-driver; then
    skip_step live "compat32 probe build failed"
else
    step live sudo -n python3 tools/run_live_control.py
fi
grep -h "test result" "$LOGS/test.log" | awk '{p+=$4; f+=$6} END{print "tests passed",p,"failed",f}'
MODINFO=$(command -v modinfo 2>/dev/null || ([ -x /sbin/modinfo ] && echo /sbin/modinfo) || ([ -x /usr/sbin/modinfo ] && echo /usr/sbin/modinfo) || true)
if [ -n "$MODINFO" ]; then
    "$MODINFO" -F vermagic kernel-open/nvidia_rs.ko
fi
sha256sum kernel-open/nvidia_rs.ko target/vm-module/nv_rs_edu_test.ko
exit $rc
