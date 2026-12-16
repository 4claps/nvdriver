ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
include $(ROOT)/version.mk
include $(ROOT)/utils.mk
# TARGET_STOCK_ABI=580|620|<release> (or NV_RS_TARGET_STOCK_ABI) selects the stock release the bridge checks conform to.
TARGET_STOCK_ABI_ARG := $(if $(TARGET_STOCK_ABI),--target-stock-abi $(TARGET_STOCK_ABI))
.PHONY: all modules uvm-bridge modeset-bridge modules_install clean help
all: modules
modules:
	@test "$(NV_KERNEL_MODULES)" = "" -o "$(NV_KERNEL_MODULES)" = "nvidia_rs" || { echo "modules builds nvidia_rs only; use uvm-bridge or modeset-bridge for those bridges"; exit 2; }
	$(MAKE) -C $(ROOT)/src/nvidia all
	$(MAKE) -C $(KERNEL_OUTPUT) $(if $(LLVM),LLVM=$(LLVM)) M=$(ROOT)/kernel-open modules
	cd $(ROOT) && \
		KERNEL_OUTPUT=$(call nv_rs_shell_quote,$(realpath $(KERNEL_OUTPUT))) \
		python3 tools/check_kernel_module.py
uvm-bridge: modules
	$(MAKE) -C $(KERNEL_OUTPUT) $(if $(LLVM),LLVM=$(LLVM)) M=$(ROOT)/kernel-open/uvm_bridge KBUILD_EXTRA_SYMBOLS=$(ROOT)/kernel-open/Module.symvers modules
	cd $(ROOT) && python3 tools/check_uvm_symbol_conformance.py $(TARGET_STOCK_ABI_ARG) $(UVM_CONFORMANCE_ARGS)
modeset-bridge: modules
	$(MAKE) -C $(KERNEL_OUTPUT) $(if $(LLVM),LLVM=$(LLVM)) M=$(ROOT)/kernel-open/modeset_bridge KBUILD_EXTRA_SYMBOLS=$(ROOT)/kernel-open/Module.symvers modules
	cd $(ROOT) && python3 tools/check_modeset_symbol_conformance.py $(TARGET_STOCK_ABI_ARG) $(MODESET_CONFORMANCE_ARGS)
# Staging is mandatory: this project must never replace the working driver.
modules_install: modules
	@stage=$(call nv_rs_shell_quote,$(INSTALL_MOD_PATH)); \
	resolved=$$(python3 -c 'import os, sys; print(os.path.realpath(os.path.abspath(sys.argv[1])))' "$$stage") && \
	test -n "$$stage" && test "$$resolved" != / || { echo "Set INSTALL_MOD_PATH to a staging directory" >&2; exit 2; }; \
	$(MAKE) -C $(KERNEL_OUTPUT) $(if $(LLVM),LLVM=$(LLVM)) M=$(ROOT)/kernel-open INSTALL_MOD_PATH="$$resolved" DEPMOD=true modules_install
clean:
	$(MAKE) -C $(KERNEL_OUTPUT) $(if $(LLVM),LLVM=$(LLVM)) M=$(ROOT)/kernel-open/modeset_bridge clean
	$(MAKE) -C $(KERNEL_OUTPUT) $(if $(LLVM),LLVM=$(LLVM)) M=$(ROOT)/kernel-open/uvm_bridge clean
	$(MAKE) -C $(KERNEL_OUTPUT) $(if $(LLVM),LLVM=$(LLVM)) M=$(ROOT)/kernel-open clean
	$(MAKE) -C $(ROOT)/src/nvidia clean
help:
	@echo "make modules: build the nvidia_rs kernel module"
	@echo "make uvm-bridge: build nvidia_rs and the nvidia_rs_uvm_bridge module"
	@echo "make modeset-bridge: build nvidia_rs and the nvidia_rs_modeset_bridge module"
	@echo "make uvm-bridge|modeset-bridge TARGET_STOCK_ABI=580|620: conform to that stock release (default: the installed one)"
	@echo "make test: run the Rust workspace tests on the host"
	@echo "make modules_install INSTALL_MOD_PATH=/absolute/staging: stage only"
	@echo "make clean; override KERNEL_UNAME/KERNEL_SOURCES/KERNEL_OUTPUT as needed"

# Honor the active toolchain on PATH and retain the rustup fallback.
CARGO ?= $(or $(shell command -v cargo),$(wildcard $(HOME)/.cargo/bin/cargo),cargo)
REA_PYTHON ?= $(or $(wildcard $(HOME)/.local/opt/rea-python/bin/python),python3)
NV_RS_ANALYSIS_ROOT ?= $(HOME)/nvidia-driver/analysis-580.178.04
# Captured ioctl payloads of the original driver for the RM API replay test.
RMAPI_CAPTURE_DIR ?= $(NV_RS_ANALYSIS_ROOT)/reports
RMAPI_CAPTURES ?= $(RMAPI_CAPTURE_DIR)/cuda-compute-exact-allocation-ioctl-payloads.jsonl:$(RMAPI_CAPTURE_DIR)/cuda-compute-allocation-ioctl-payloads.jsonl:$(RMAPI_CAPTURE_DIR)/cuda-compute-ioctl-payloads.jsonl
.PHONY: test check check-maintainer
# Run from repository root so rustup selects the pinned toolchain.
test:
	cd $(ROOT) && $(CARGO) test --workspace
.PHONY: native-hello test-native-hello
native-hello: $(ROOT)/target/hardware-hello/native-hello $(ROOT)/target/hardware-hello/native_hello.sm70.cubin
$(ROOT)/target/hardware-hello/native-hello: $(ROOT)/tests/hardware/native_hello.rs
	@mkdir -p $(dir $@)
	cd $(ROOT) && $(RUSTC) --edition 2024 -D warnings $< -o $@
$(ROOT)/target/hardware-hello/native_hello.sm70.cubin: $(ROOT)/tests/hardware/native_hello.cu
	@mkdir -p $(dir $@)
	nvcc --cubin -arch=sm_70 $< -o $@
test-native-hello: native-hello
	@test -n "$(PCI_BDF)" -a -n "$(EXPECT_PCI_DRIVER)" -a -n "$(EVIDENCE_LABEL)" || { echo "Set PCI_BDF, EXPECT_PCI_DRIVER and EVIDENCE_LABEL"; exit 2; }
	cd $(ROOT) && python3 tools/run_native_hello.py --pci "$(PCI_BDF)" --expect-pci-driver "$(EXPECT_PCI_DRIVER)" --label "$(EVIDENCE_LABEL)"
# Portable verification gate: works on any contributor host without proprietary analysis artifacts (#161).
# Runs maintainer binary/header oracles automatically when NV_RS_ANALYSIS_ROOT/extracted/kernel is present.
check:
	cd $(ROOT) && $(CARGO) fmt --all -- --check
	cd $(ROOT) && $(CARGO) clippy --workspace --all-targets -- -D warnings
	cd $(ROOT) && $(CARGO) test --workspace --lib
	cd $(ROOT) && python3 tools/generate_hardware.py --check
	cd $(ROOT) && python3 tools/driver_profile.py generate --check
	cd $(ROOT) && CARGO="$(CARGO)" NV_RS_VERIFY_GENERATION=1 python3 tests/offline/test_generation_integration.py
	cd $(ROOT) && python3 tools/gen_uvm_nr_queue_vectors.py --check
	cd $(ROOT) && python3 tools/gen_uvm_push_vectors.py --check
	cd $(ROOT) && python3 tools/gen_uvm_prefetch_vectors.py --check
	cd $(ROOT) && python3 tools/generate_class_db_580.py --check
	cd $(ROOT) && python3 tests/kernel-module-gate/test_gate_cases.py
	cd $(ROOT) && python3 tests/kernel-module-gate/test_uvm_node_lock_order.py
	cd $(ROOT) && python3 tests/kernel-module-gate/test_rmapi_dma_direction.py
	cd $(ROOT) && python3 tests/kernel-module-gate/test_rmapi_map_video_owner.py
	cd $(ROOT) && python3 tests/kernel-module-gate/test_symbol_conformance.py
	cd $(ROOT) && python3 tests/offline/test_ensure_host_rlibs.py
	cd $(ROOT) && python3 tests/vm/test_vfio_parity_diff.py
	cd $(ROOT) && python3 tests/vm/test_vfio_guest_helpers.py
	cd $(ROOT) && python3 tests/test_llama_cpp_load.py
	cd $(ROOT) && python3 tests/test_pytorch_training_perf.py
	cd $(ROOT) && python3 -m unittest discover -s tests/gpu-bench
	@if [ -d "$(NV_RS_ANALYSIS_ROOT)/extracted/kernel" ]; then \
		$(MAKE) check-maintainer; \
	else \
		echo "NOTE: skipping maintainer binary/header oracles (set NV_RS_ANALYSIS_ROOT to run 'make check-maintainer')"; \
	fi
check-maintainer:
	cd $(ROOT) && python3 tools/generate_gpfifo_oracle.py --check
	cd $(ROOT) && python3 tools/generate_native_gpfifo_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_native_method_size_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_control_privilege_oracle.py --check
	cd $(ROOT) && python3 tools/generate_timeout_oracle.py --check
	cd $(ROOT) && python3 tools/generate_thread_timeout_oracle.py --check
	cd $(ROOT) && tools/generate_pf_board_ids.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_timer_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_timer_low_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_timer_delay_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_timer_bindings_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/gpu_generate_aspm_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/gpu_generate_register_policy_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_dma_caps_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/gpu_check_lpwr108.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/gpu_generate_clock_pool_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/gpu_generate_clock_objects_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/gpu_generate_clock_object_metadata.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/gpu_generate_owned_clock_templates.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_clock_factory_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_clock_registry_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_pcie_power_control_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_vram_size_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_vram_pramin_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_vram_pramin_read_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_bar2_root_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_bar2_bind_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_bar2_tlb_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_clock_preinit_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_instances_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_stage_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_base_pre_init_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_base_load_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_base_post_load_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_bus_stage_binary.py
	cd $(ROOT) && python3 tools/gen_engine_set_tables.py --check
	cd $(ROOT) && python3 tools/bringup_verdict.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_engine_dispatch_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_engine_live_binary.py
	cd $(ROOT) && python3 tools/first_open_coverage.py --check
	cd $(ROOT) && NV_RS_ENGINE_DISPATCH_ORACLE=$(ROOT)/target/gpu-stage/original-engine-dispatch.txt NV_RS_ENGINE_LIVE_ORACLE=$(ROOT)/target/gpu-stage/original-engine-live.txt $(CARGO) test -p nv-rs-core --lib gpu::engine_ -- --include-ignored
	cd $(ROOT) && $(REA_PYTHON) tools/extract_gv100_firmware.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_mc_load_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_mc_reset_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_nvdec_hs_run_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_bar2_setup_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_bar1_setup_binary.py
	cd $(ROOT) && NV_RS_BAR1_SETUP_ORACLE=$(ROOT)/target/gpu-stage/original-bar1-setup.txt $(CARGO) test -p nv-rs-core --lib mmu::bar1_setup -- --include-ignored
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_memory_placement_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_fifo_load_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_wpr_blob_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_acr_load_binary.py
	cd $(ROOT) && NV_RS_ACR_LOAD_ORACLE=$(ROOT)/target/gpu-stage/original-acr-load.txt NV_RS_ACR_HS_IMAGE=$(ROOT)/target/gpu-stage/original-acr-hs-image-gv100.bin NV_RS_GV100_FIRMWARE=$(ROOT)/target/firmware/nvidia-rs/580.178.04/gv100.fw NV_RS_B3_BAR0_TRANSCRIPT=$(ROOT)/target/trace/b3-bar0.txt NV_RS_B3_BAR12_EXTRACT=$(ROOT)/target/trace/b3-bar12-rle.txt $(CARGO) test -p nv-rs-core --lib acr_load -- --include-ignored
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_pmu_ls_start_binary.py
	cd $(ROOT) && NV_RS_PMU_LS_START_ORACLE=$(ROOT)/target/gpu-stage/original-pmu-ls-start.txt NV_RS_B3_BAR0_TRANSCRIPT=$(ROOT)/target/trace/b3-bar0.txt $(CARGO) test -p nv-rs-core --lib pmu_ls_start -- --include-ignored
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_pmu_fbq_binary.py
	cd $(ROOT) && NV_RS_PMU_FBQ_ORACLE=$(ROOT)/target/gpu-stage/original-pmu-fbq.txt NV_RS_B3_BAR0_TRANSCRIPT=$(ROOT)/target/trace/b3-bar0.txt $(CARGO) test -p nv-rs-core --lib pmu_fbq -- --include-ignored
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_pmu_service_binary.py
	cd $(ROOT) && NV_RS_PMU_SERVICE_ORACLE=$(ROOT)/target/gpu-stage/original-pmu-service.txt $(CARGO) test -p nv-rs-core --lib gpu::pmu_events:: -- --include-ignored
	cd $(ROOT) && NV_RS_PMU_SERVICE_ORACLE=$(ROOT)/target/gpu-stage/original-pmu-service.txt $(CARGO) test -p nv-rs-core --lib gpu::pmu_irq_service:: -- --include-ignored
	cd $(ROOT) && NV_RS_PMU_SERVICE_ORACLE=$(ROOT)/target/gpu-stage/original-pmu-service.txt $(CARGO) test -p nv-rs-core --lib gpu::pmu_unload:: -- --include-ignored
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_acr_unload_binary.py
	cd $(ROOT) && NV_RS_ACR_UNLOAD_ORACLE=$(ROOT)/target/gpu-stage/original-acr-unload.txt NV_RS_ACR_UNLOAD_IMAGE=$(ROOT)/target/gpu-stage/original-acr-unload-image-gv100.bin NV_RS_GV100_FIRMWARE=$(ROOT)/target/firmware/nvidia-rs/580.178.04/gv100.fw $(CARGO) test -p nv-rs-core --lib acr_unload -- --include-ignored
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_clock_gating_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_clock_gating_providers_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_graphics_load_binary.py
	cd $(ROOT) && NV_RS_GRAPHICS_LOAD_ORACLE=$(ROOT)/target/gpu-stage/original-graphics-load.txt NV_RS_GV100_FIRMWARE=$(ROOT)/target/firmware/nvidia-rs/580.178.04/gv100.fw NV_RS_B3_BAR0_TRANSCRIPT=$(ROOT)/target/trace/b3-bar0.txt $(CARGO) test -p nv-rs-core --lib gr_load_sequence -- --include-ignored
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_graphics_init_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_graphics_level_binary.py
	cd $(ROOT) && NV_RS_GRAPHICS_LEVEL_ORACLE=$(ROOT)/target/gpu-stage/original-graphics-level.txt NV_RS_GRAPHICS_INIT_ORACLE=$(ROOT)/target/gpu-stage/original-graphics-init.txt NV_RS_GRAPHICS_LOAD_ORACLE=$(ROOT)/target/gpu-stage/original-graphics-load.txt NV_RS_GV100_FIRMWARE=$(ROOT)/target/firmware/nvidia-rs/580.178.04/gv100.fw NV_RS_B3_BAR0_TRANSCRIPT=$(ROOT)/target/trace/b3-bar0.txt $(CARGO) test -p nv-rs-core --lib gr_init -- --include-ignored
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_graphics_zbc_binary.py
	cd $(ROOT) && NV_RS_GRAPHICS_ZBC_ORACLE=$(ROOT)/target/gpu-stage/original-graphics-zbc.txt NV_RS_GRAPHICS_LOAD_ORACLE=$(ROOT)/target/gpu-stage/original-graphics-load.txt NV_RS_GV100_FIRMWARE=$(ROOT)/target/firmware/nvidia-rs/580.178.04/gv100.fw NV_RS_B3_BAR0_TRANSCRIPT=$(ROOT)/target/trace/b3-bar0.txt $(CARGO) test -p nv-rs-core --lib zbc -- --include-ignored
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_graphics_unload_binary.py
	cd $(ROOT) && NV_RS_GRAPHICS_UNLOAD_ORACLE=$(ROOT)/target/gpu-stage/original-graphics-unload.txt $(CARGO) test -p nv-rs-core --lib gr_unload -- --include-ignored
	cd $(ROOT) && NV_RS_GRAPHICS_LEVEL_ORACLE=$(ROOT)/target/gpu-stage/original-graphics-level.txt NV_RS_PHYSICAL_PROM=$(ROOT)/target/physical/prom-b3.bin $(CARGO) test -p nv-rs-core --lib gr_level -- --include-ignored
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_gmmu_fault_buffer_size_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_acr_wpr_region_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_lsfm_mask_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_kernel_mc_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_intr_init_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_intr_table_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_mc_init_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_native_shader.py
	cd $(ROOT) && $(REA_PYTHON) tools/generate_gr_load_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_gr_netlist_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_fecs_mailbox_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_nbsi_prefix_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_pf_rom_acpi_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_pf_rom_acpi_history_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_ccb_entry_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/gpu_generate_clock_level_program.py --check
	cd $(ROOT) && python3 tools/gpu_generate_clock_owned_oracle.py --check
	cd $(ROOT) && python3 tools/gpu_generate_clock_factory_oracle.py --check
	cd $(ROOT) && python3 tools/gpu_generate_clock_cache_data.py --check
	cd $(ROOT) && python3 tools/gpu_generate_clock_cache_oracle.py --check
	cd $(ROOT) && python3 tools/gpu_generate_clock_inputs_oracle.py --check
	cd $(ROOT) && python3 tools/generate_host_time_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_therm_sensor_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_host_time_bindings.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_thread_registration_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_timer_init_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_gpu_timer_interrupt_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/timer-state-load-oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/timer-alarm-oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/timer-alarm-vectors.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_bar2_timeout_policy_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_timeout_config_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_timeout_registry_binary.py --check
	cd $(ROOT) && python3 tools/check_system_time_source.py
	cd $(ROOT) && $(REA_PYTHON) tools/generate_pf_rom_fwcopy_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_pf_rom_tail_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_pf_rom_source_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_pf_rom_selection_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_pf_rom_supplied_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_pf_rom_cached_source_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_pf_rom_prom_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/generate_vbios_voltage_map_oracle.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_pf_rom_linux_leaves_binary.py
	cd $(ROOT) && $(REA_PYTHON) tools/check_fault_backing_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_fault_default_size_binary.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_channel_bindings_binary.py
	cd $(ROOT) && python3 tools/generate_rmapi_tables.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_rmapi_binary.py
	cd $(ROOT) && python3 tools/generate_rmapi_class_db.py --check
	cd $(ROOT) && NV_RS_RMAPI_ORACLE=$(ROOT)/target/rmapi/original-rmapi.txt $(CARGO) test -p nv-rs-core --lib rmapi::oracle_tests -- --include-ignored
	cd $(ROOT) && NV_RS_RMAPI_GPU_ORACLE=$(ROOT)/target/rmapi/original-rmapi-gpu.txt $(CARGO) test -p nv-rs-core --lib rmapi::gpu_tests -- --include-ignored
	cd $(ROOT) && NV_RS_RMAPI_CAPTURE=$(RMAPI_CAPTURES) $(CARGO) test -p nv-rs-core --lib rmapi::replay_tests -- --include-ignored
	cd $(ROOT) && python3 tools/extract_rmapi_memory_workload.py --check
	cd $(ROOT) && $(REA_PYTHON) tools/check_rmapi_memory_binary.py
	cd $(ROOT) && NV_RS_RMAPI_MEMORY_ORACLE=$(ROOT)/target/rmapi/original-rmapi-memory.txt $(CARGO) test -p nv-rs-core --lib rmapi::memory_tests -- --include-ignored
	cd $(ROOT) && $(REA_PYTHON) tools/check_uvm_gpu_ops2_binary.py --check
	cd $(ROOT) && NV_RS_UVM_GPU_OPS2_ORACLE=$(ROOT)/target/uvm/original-gpu-ops2.txt $(CARGO) test -p nv-rs-core --lib uvm::gpu_ops2_tests -- --include-ignored

.PHONY: test-host-adapters test-vm-adapters
test-host-adapters:
	cd $(ROOT) && CARGO="$(CARGO)" $(REA_PYTHON) tools/test_gpu_firmware_unpack.py
	cd $(ROOT) && bash tools/test_gpu_firmware_owner.sh
	cd $(ROOT) && bash tools/test_lsf_image_owner.sh
	cd $(ROOT) && sh tools/test_file_cleanup.sh
	cd $(ROOT) && sh tools/test_native_compute.sh
	cd $(ROOT) && src/nvidia/kernel/run-host-fixtures.sh
	cd $(ROOT) && tools/test_dma_bridge.sh
	cd $(ROOT) && tools/test_system_memory_bridge.sh
	cd $(ROOT) && sh tools/test_rom_capture_bridge.sh
	cd $(ROOT) && sh tools/test_thread_state_bridge.sh
	cd $(ROOT) && sh tools/test_gpu_registry.sh
	cd $(ROOT) && sh tools/test_clock_store.sh
	cd $(ROOT) && sh tools/test_timer_init_bridge.sh
	cd $(ROOT) && sh tools/test_rom_fw_bridge.sh
	cd $(ROOT) && tools/check_irq_mock.sh
	cd $(ROOT) && tools/test_pci_bridge.sh
	cd $(ROOT) && mkdir -p target
	cd $(ROOT) && $(CC) -std=c11 -Wall -Wextra -Werror -I src/nvidia/kernel src/nvidia/kernel/pci-fixtures.c -o target/pci-fixtures
	cd $(ROOT) && target/pci-fixtures
# Requires QEMU/KVM and sudo access for reading the host kernel and /dev/kvm.
# No host device is passed through to the guest.
test-vm-adapters:
	cd $(ROOT) && tools/vm/build_guest_test.sh
	cd $(ROOT) && tools/vm/build_initramfs.sh
	cd $(ROOT) && python3 tools/vm/run_guest.py
	cd $(ROOT) && python3 tools/vm/run_guest.py --iommu
	cd $(ROOT) && python3 tests/vm/test_result_gate.py
