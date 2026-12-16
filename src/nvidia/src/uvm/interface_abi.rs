//! Exact 580.178.04 C ABI layouts for the `nvUvmInterface*` RM<->UVM boundary
//! (`/usr/src/nvidia-srv-580.178.04/common/inc/nv_uvm_types.h`).
//!
//! Every struct size, alignment, and field offset is verified by compile-time
//! `size_of`/`offset_of!` assertions against the C compiler's layout of
//! `nv_uvm_types.h` (580.178.04).
use crate::gpu::chip_arch::ArchFamily;
use core::mem::{align_of, offset_of, size_of};

pub const UVM_GPU_NAME_LENGTH: usize = 0x40;
pub const UVM_COPY_ENGINE_COUNT_MAX: usize = 64;

/// `UVM_LINK_TYPE` enum from `nv_uvm_types.h`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UvmLinkType {
    None = 0,
    Pcie = 1,
    NvLink1 = 2,
    NvLink2 = 3,
    NvLink3 = 4,
    NvLink4 = 5,
    NvLink5 = 6,
    C2c = 7,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmPlatformInfo {
    pub ats_supported: u8,
    pub conf_computing_enabled: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuClientInfo {
    pub h_client: u32,
    pub h_smc_part_ref: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuConfComputeCaps {
    pub b_conf_computing_enabled: u8,
    pub b_key_rotation_enabled: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuInfo {
    pub name: [u8; UVM_GPU_NAME_LENGTH],
    pub uuid: [u8; 16],
    pub gpu_arch: u32,
    pub gpu_implementation: u32,
    pub host_class: u32,
    pub ce_class: u32,
    pub compute_class: u32,
    pub gpu_in_tcc: u8,
    pub subdevice_count: u32,
    pub virt_mode: u32,
    pub is_simulated: u8,
    pub gpc_count: u32,
    pub max_gpc_count: u32,
    pub tpc_count: u32,
    pub max_tpc_per_gpc_count: u32,
    pub access_cntr_buffer_count: u32,
    pub smc_enabled: u8,
    pub smc_swizz_id: u32,
    pub smc_user_client_info: UvmGpuClientInfo,
    pub gpu_conf_compute_caps: UvmGpuConfComputeCaps,
    pub sysmem_link: u32,
    pub sysmem_link_rate_mbps: u32,
    pub system_memory_window_start: u64,
    pub system_memory_window_size: u64,
    pub connected_to_switch: u8,
    pub nvswitch_memory_window_start: u64,
    pub egm_enabled: u8,
    pub egm_peer_id: u8,
    pub egm_base_addr: u64,
    pub nvswitch_egm_memory_window_start: u64,
    pub ats_support: u8,
    pub non_pasid_ats_support: u8,
    pub cdmm_enabled: u8,
    pub nvl_direct_connect: u8,
    pub nvl_direct_connect_memory_window_start: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuCaps {
    pub numa_enabled: u8,
    pub numa_node_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuFbInfo {
    pub max_allocatable_address: u64,
    pub heap_size: u32,
    pub reserved_heap_size: u32,
    pub b_zero_fb: u8,
    pub max_vidmem_page_size: u64,
    pub b_static_bar1_enabled: u8,
    pub b_static_bar1_write_combined: u8,
    pub static_bar1_start_offset: u64,
    pub static_bar1_size: u64,
    pub heap_start: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuEccInfo {
    pub ecc_mask: u32,
    pub ecc_offset: u32,
    pub ecc_read_location: *mut u8,
    pub ecc_error_notifier: *mut u8,
    pub b_ecc_enabled: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuNvlinkInfo {
    pub nvlink_mask: u32,
    pub nvlink_offset: u32,
    pub nvlink_read_location: *mut u8,
    pub nvlink_error_notifier: *mut u8,
    pub b_nvlink_recovery_enabled: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuAddressSpaceInfo {
    pub big_page_size: u64,
    pub ats_enabled: u8,
    pub time0_offset: *mut u32,
    pub time1_offset: *mut u32,
    pub max_subctx_count: u32,
    pub smc_enabled: u8,
    pub smc_swizz_id: u32,
    pub smc_gpc_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuTsgAllocParams {
    pub engine_type: u32,
    pub engine_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuChannelAllocParams {
    pub num_gp_fifo_entries: u32,
    pub gp_fifo_loc: u32,
    pub gp_put_loc: u32,
}

impl UvmGpuChannelAllocParams {
    pub fn validate_gpfifo_entries(&self) -> Result<(), nv_rs_abi::NvStatus> {
        if self.num_gp_fifo_entries.is_power_of_two() {
            Ok(())
        } else {
            Err(nv_rs_abi::NvStatus::INVALID_ARGUMENT)
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuPagingChannelAllocParams {
    pub engine_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuAllocInfo {
    pub gpu_phys_offset: u64,
    pub page_size: u64,
    pub alignment: u64,
    pub b_contiguous_phys_alloc: u8,
    pub b_mem_grows_down: u8,
    pub b_persistent_vidmem: u8,
    pub h_phys_handle: u32,
    pub b_unprotected: u8,
}

/// Bitfield flags for `UvmGpuCopyEngineCaps` (`nv_uvm_types.h:335-374`).
pub mod ce_cap_bits {
    pub const SUPPORTED: u16 = 1 << 0;
    pub const GRCE: u16 = 1 << 1;
    pub const SHARED: u16 = 1 << 2;
    pub const SYSMEM_READ: u16 = 1 << 3;
    pub const SYSMEM_WRITE: u16 = 1 << 4;
    pub const SYSMEM: u16 = 1 << 5;
    pub const NVLINK_P2P: u16 = 1 << 6;
    pub const P2P: u16 = 1 << 7;
    pub const SECURE: u16 = 1 << 8;
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UvmGpuCopyEngineCaps {
    pub flags: u16,
    pub ce_pce_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuCopyEnginesCaps {
    pub copy_engine_caps: [UvmGpuCopyEngineCaps; UVM_COPY_ENGINE_COUNT_MAX],
}

impl Default for UvmGpuCopyEnginesCaps {
    fn default() -> Self {
        Self {
            copy_engine_caps: [UvmGpuCopyEngineCaps {
                flags: 0,
                ce_pce_mask: 0,
            }; UVM_COPY_ENGINE_COUNT_MAX],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuAccessCntrConfig {
    pub granularity: u32,
    pub threshold: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuAccessCntrInfo {
    pub access_cntr_buffer_get: *mut u32,
    pub access_cntr_buffer_put: *mut u32,
    pub access_cntr_buffer_full: *mut u32,
    pub hub_intr: *mut u32,
    pub hub_intr_en_set: *mut u32,
    pub hub_intr_en_clear: *mut u32,
    pub access_counter_mask: u32,
    pub buffer_address: *mut u8,
    pub buffer_size: u32,
    pub access_cntr_buffer_handle: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuP2PCapsParams {
    pub peer_ids: [u32; 2],
    pub egm_peer_ids: [u32; 2],
    pub p2p_link: u32,
    pub optimal_nvlink_write_ces: [u32; 2],
    pub total_link_line_rate_mbps: u32,
    pub bar1_dma_address: [u64; 2],
    pub bar1_dma_size: [u64; 2],
}

// Compile-time C ABI verification against 580.178.04 `nv_uvm_types.h`.
const _: () = {
    assert!(size_of::<UvmPlatformInfo>() == 2 && align_of::<UvmPlatformInfo>() == 1);
    assert!(size_of::<UvmGpuClientInfo>() == 8 && align_of::<UvmGpuClientInfo>() == 4);
    assert!(size_of::<UvmGpuConfComputeCaps>() == 2 && align_of::<UvmGpuConfComputeCaps>() == 1);
    assert!(size_of::<UvmGpuInfo>() == 240 && align_of::<UvmGpuInfo>() == 8);
    assert!(offset_of!(UvmGpuInfo, uuid) == 0x40);
    assert!(offset_of!(UvmGpuInfo, gpu_arch) == 0x50);
    assert!(offset_of!(UvmGpuInfo, host_class) == 0x58);
    assert!(offset_of!(UvmGpuInfo, subdevice_count) == 0x68);
    assert!(offset_of!(UvmGpuInfo, gpc_count) == 0x74);
    assert!(offset_of!(UvmGpuInfo, smc_enabled) == 0x88);
    assert!(offset_of!(UvmGpuInfo, smc_user_client_info) == 0x90);
    assert!(offset_of!(UvmGpuInfo, sysmem_link) == 0x9c);
    assert!(offset_of!(UvmGpuInfo, system_memory_window_start) == 0xa8);
    assert!(offset_of!(UvmGpuInfo, nvswitch_memory_window_start) == 0xc0);
    assert!(offset_of!(UvmGpuInfo, egm_base_addr) == 0xd0);
    assert!(offset_of!(UvmGpuInfo, nvl_direct_connect_memory_window_start) == 0xe8);

    assert!(size_of::<UvmGpuCaps>() == 8 && align_of::<UvmGpuCaps>() == 4);
    assert!(offset_of!(UvmGpuCaps, numa_node_id) == 0x4);

    assert!(size_of::<UvmGpuFbInfo>() == 64 && align_of::<UvmGpuFbInfo>() == 8);
    assert!(offset_of!(UvmGpuFbInfo, max_vidmem_page_size) == 0x18);
    assert!(offset_of!(UvmGpuFbInfo, static_bar1_start_offset) == 0x28);
    assert!(offset_of!(UvmGpuFbInfo, heap_start) == 0x38);

    assert!(size_of::<UvmGpuEccInfo>() == 32 && align_of::<UvmGpuEccInfo>() == 8);
    assert!(offset_of!(UvmGpuEccInfo, b_ecc_enabled) == 0x18);
    assert!(size_of::<UvmGpuNvlinkInfo>() == 32 && align_of::<UvmGpuNvlinkInfo>() == 8);

    assert!(size_of::<UvmGpuAddressSpaceInfo>() == 48 && align_of::<UvmGpuAddressSpaceInfo>() == 8);
    assert!(offset_of!(UvmGpuAddressSpaceInfo, time0_offset) == 0x10);
    assert!(offset_of!(UvmGpuAddressSpaceInfo, max_subctx_count) == 0x20);
    assert!(offset_of!(UvmGpuAddressSpaceInfo, smc_gpc_count) == 0x2c);

    assert!(size_of::<UvmGpuP2PCapsParams>() == 64 && align_of::<UvmGpuP2PCapsParams>() == 8);
    assert!(offset_of!(UvmGpuP2PCapsParams, p2p_link) == 0x10);
    assert!(offset_of!(UvmGpuP2PCapsParams, bar1_dma_address) == 0x20);
    assert!(offset_of!(UvmGpuP2PCapsParams, bar1_dma_size) == 0x30);

    assert!(size_of::<UvmGpuTsgAllocParams>() == 8 && align_of::<UvmGpuTsgAllocParams>() == 4);
    assert!(offset_of!(UvmGpuTsgAllocParams, engine_index) == 0x4);
    assert!(
        size_of::<UvmGpuChannelAllocParams>() == 12 && align_of::<UvmGpuChannelAllocParams>() == 4
    );
    assert!(offset_of!(UvmGpuChannelAllocParams, gp_put_loc) == 0x8);
    assert!(
        size_of::<UvmGpuPagingChannelAllocParams>() == 4
            && align_of::<UvmGpuPagingChannelAllocParams>() == 4
    );

    assert!(size_of::<UvmGpuAllocInfo>() == 40 && align_of::<UvmGpuAllocInfo>() == 8);
    assert!(offset_of!(UvmGpuAllocInfo, h_phys_handle) == 28);
    assert!(offset_of!(UvmGpuAllocInfo, b_unprotected) == 32);

    assert!(size_of::<UvmGpuCopyEngineCaps>() == 8 && align_of::<UvmGpuCopyEngineCaps>() == 4);
    assert!(offset_of!(UvmGpuCopyEngineCaps, ce_pce_mask) == 4);
    assert!(size_of::<UvmGpuCopyEnginesCaps>() == 512 && align_of::<UvmGpuCopyEnginesCaps>() == 4);

    assert!(size_of::<UvmGpuAccessCntrConfig>() == 8 && align_of::<UvmGpuAccessCntrConfig>() == 4);
    assert!(size_of::<UvmGpuAccessCntrInfo>() == 72 && align_of::<UvmGpuAccessCntrInfo>() == 8);
    assert!(offset_of!(UvmGpuAccessCntrInfo, access_counter_mask) == 48);
    assert!(offset_of!(UvmGpuAccessCntrInfo, buffer_address) == 56);
    assert!(offset_of!(UvmGpuAccessCntrInfo, buffer_size) == 64);
    assert!(offset_of!(UvmGpuAccessCntrInfo, access_cntr_buffer_handle) == 68);
};

/// Returns the `(host_class, ce_class, compute_class, access_cntr_buffers)` tuple
/// reported by `nvUvmInterfaceGetGpuInfo` for each 580.178.04 architecture family.
///
/// Verified against `nv-kernel.o_binary` class tables (`0x103bd60..0x103f230`) and
/// `nvidia-uvm/uvm_hal.c` (`ce_table` / `host_table`):
/// - GM10x (`Maxwell1`) reports `KEPLER_CHANNEL_GPFIFO_B` (`0xa16f`), while GM20x reports `0xb06f`.
/// - `Pascal` returns the GP100 baseline (`0xc0b5`/`0xc0c0`) and `Ampere` returns the GA100
///   baseline (`0xc6b5`/`0xc6c0`); per-chip callers use [`arch_uvm_classes_for_chip`] or
///   [`arch_uvm_classes_for_boot0`] to split GP102..108 (`0xc1b5`/`0xc1c0`) and GA102..107
///   (`0xc7b5`/`0xc7c0`).
/// - AD10x (`Ada`) reports `AMPERE_DMA_COPY_B` (`0xc7b5`), not `HOPPER_DMA_COPY_A` (`0xc8b5`).
/// - GB20x (`Blackwell2`) reports `BLACKWELL_CHANNEL_GPFIFO_B` (`0xca6f`), `BLACKWELL_DMA_COPY_B` (`0xcab5`),
///   and `BLACKWELL_COMPUTE_B` (`0xcec0`).
pub const fn arch_uvm_classes(family: ArchFamily) -> (u32, u32, u32, u32) {
    // Kepler's family-only baseline is the A class set (the GTX 770/GK104
    // target). Per-chip callers select GK110/GK208 through
    // `arch_uvm_classes_for_chip`.
    uvm_class_profile(family, 0).as_tuple()
}

/// UVM-specific class selection composed from primary classes and an
/// explicit UVM override. Never assume a graphics class is a UVM class.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UvmClassProfile {
    pub host: u32,
    pub copy: u32,
    pub compute: u32,
    pub access_counter_buffers: u32,
}

impl UvmClassProfile {
    pub const fn from_primary(
        classes: crate::gpu::chip_arch::PrimaryClasses,
        host_override: Option<u32>,
        access_counter_buffers: u32,
    ) -> Self {
        Self {
            host: match host_override {
                Some(host) => host,
                None => classes.channel as u32,
            },
            copy: classes.copy as u32,
            compute: classes.compute as u32,
            access_counter_buffers,
        }
    }
    pub const fn as_tuple(self) -> (u32, u32, u32, u32) {
        (
            self.host,
            self.copy,
            self.compute,
            self.access_counter_buffers,
        )
    }
}

pub const fn uvm_class_profile(family: ArchFamily, implementation: u32) -> UvmClassProfile {
    uvm_class_profile_for_chip(family, 0, implementation)
}

/// Exact per-chip UVM class profile. Kepler needs the unscaled architecture
/// as well as the implementation because implementation 6 occurs in two
/// Kepler architectures with different class sets.
pub const fn uvm_class_profile_for_chip(
    family: ArchFamily,
    boot42_arch: u32,
    implementation: u32,
) -> UvmClassProfile {
    use crate::gpu::chip_arch::primary_classes_for_chip;
    // Retain the existing Rubin UVM ABI, distinct from Rubin primary classes.
    let classes = primary_classes_for_chip(
        match family {
            ArchFamily::Rubin => ArchFamily::Blackwell1,
            _ => family,
        },
        boot42_arch,
        implementation,
    );
    let access = match family {
        ArchFamily::Kepler | ArchFamily::Maxwell1 | ArchFamily::Maxwell2 | ArchFamily::Pascal => 0,
        ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin => 2,
        _ => 1,
    };
    let host = match family {
        ArchFamily::Maxwell1 => Some(0xa16f),
        _ => None,
    };
    UvmClassProfile::from_primary(classes, host, access)
}

/// Exact per-chip UVM class lookup; preserve legacy masked identity and
/// family-mismatch fallback behavior for the existing callers.
pub const fn arch_uvm_classes_for_chip(
    family: ArchFamily,
    gpu_arch: u32,
    gpu_implementation: u32,
) -> (u32, u32, u32, u32) {
    let chip = (gpu_arch & 0x1f0) | (gpu_implementation & 0x0f);
    let implementation = match (family, chip) {
        (ArchFamily::Kepler, 0x0e0..=0x10f)
        | (ArchFamily::Pascal, 0x130..=0x13f)
        | (ArchFamily::Ampere, 0x170..=0x17f) => chip & 0xf,
        _ => 0,
    };
    let boot42_arch = match family {
        ArchFamily::Kepler => chip >> 4,
        _ => 0,
    };
    uvm_class_profile_for_chip(family, boot42_arch, implementation).as_tuple()
}

/// Exact per-chip UVM class lookup from raw `NV_PMC_BOOT_0` (`boot0`).
pub const fn arch_uvm_classes_for_boot0(boot0: u32) -> (u32, u32, u32, u32) {
    let arch = (boot0 >> 20) & 0x1ff;
    // The arch ladder lives in one place: `ArchFamily::from_boot0_arch`.
    let family = match ArchFamily::from_boot0_arch(arch) {
        Some(family) => family,
        None => ArchFamily::Volta,
    };
    arch_uvm_classes_for_chip(family, arch & 0x1f0, arch & 0x0f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gv100_and_hopper_blackwell_uvm_classes_match_580() {
        assert_eq!(
            arch_uvm_classes(ArchFamily::Volta),
            (0xc36f, 0xc3b5, 0xc3c0, 1)
        );
        assert_eq!(
            arch_uvm_classes(ArchFamily::Hopper),
            (0xc86f, 0xc8b5, 0xcbc0, 1)
        );
        assert_eq!(
            arch_uvm_classes(ArchFamily::Blackwell1),
            (0xc96f, 0xc9b5, 0xcdc0, 2)
        );
        assert_eq!(
            arch_uvm_classes(ArchFamily::Blackwell2),
            (0xca6f, 0xcab5, 0xcec0, 2)
        );
        assert_eq!(
            arch_uvm_classes(ArchFamily::Ada),
            (0xc56f, 0xc7b5, 0xc9c0, 1)
        );
        assert_eq!(
            arch_uvm_classes(ArchFamily::Maxwell1),
            (0xa16f, 0xb0b5, 0xb0c0, 0)
        );
        assert_eq!(
            arch_uvm_classes(ArchFamily::Maxwell2),
            (0xb06f, 0xb0b5, 0xb1c0, 0)
        );
        // Per-chip Ampere split: GA100 (0x170) vs GA102+ (0x172).
        assert_eq!(
            arch_uvm_classes_for_boot0(0x1700_00a1),
            (0xc56f, 0xc6b5, 0xc6c0, 1)
        );
        assert_eq!(
            arch_uvm_classes_for_boot0(0x1720_00a1),
            (0xc56f, 0xc7b5, 0xc7c0, 1)
        );
        // AD102 (0x192) and GB202 (0x1b2).
        assert_eq!(
            arch_uvm_classes_for_boot0(0x1920_00a1),
            (0xc56f, 0xc7b5, 0xc9c0, 1)
        );
        assert_eq!(
            arch_uvm_classes_for_boot0(0x1b20_00a1),
            (0xca6f, 0xcab5, 0xcec0, 2)
        );
        // Tegra194 GV11B (arch 0x150, impl 0xb) is a Volta chip: the T194 profile in
        // `gpu::chip_arch` lists the same channel, copy and compute classes as GV100.
        assert_eq!(
            arch_uvm_classes_for_boot0(0x15b0_00a2),
            arch_uvm_classes(ArchFamily::Volta)
        );
        assert_eq!(
            arch_uvm_classes_for_chip(ArchFamily::Volta, 0x150, 0xb),
            (0xc36f, 0xc3b5, 0xc3c0, 1)
        );
    }

    #[test]
    fn kepler_uvm_classes_follow_the_470_per_chip_class_sets() {
        // GK104/GK106/GK107 use the A classes.
        assert_eq!(
            arch_uvm_classes_for_chip(ArchFamily::Kepler, 0x0e0, 6),
            (0xa06f, 0xa0b5, 0xa0c0, 0)
        );
        // GK110 uses the B compute, graphics, and channel classes.
        assert_eq!(
            arch_uvm_classes_for_chip(ArchFamily::Kepler, 0x0f0, 0),
            (0xa16f, 0xa0b5, 0xa1c0, 0)
        );
        // GK208B and GK208 use B compute/graphics but retain the A channel.
        assert_eq!(
            arch_uvm_classes_for_chip(ArchFamily::Kepler, 0x100, 6),
            (0xa06f, 0xa0b5, 0xa1c0, 0)
        );
        assert_eq!(
            arch_uvm_classes_for_chip(ArchFamily::Kepler, 0x100, 8),
            (0xa06f, 0xa0b5, 0xa1c0, 0)
        );
    }

    #[test]
    fn all_uvm_interface_offsets_match_580_c_oracle() {
        assert_eq!(offset_of!(UvmGpuInfo, name), 0x0);
        assert_eq!(offset_of!(UvmGpuInfo, gpu_implementation), 0x54);
        assert_eq!(offset_of!(UvmGpuInfo, ce_class), 0x5c);
        assert_eq!(offset_of!(UvmGpuInfo, compute_class), 0x60);
        assert_eq!(offset_of!(UvmGpuInfo, gpu_in_tcc), 0x64);
        assert_eq!(offset_of!(UvmGpuInfo, virt_mode), 0x6c);
        assert_eq!(offset_of!(UvmGpuInfo, is_simulated), 0x70);
        assert_eq!(offset_of!(UvmGpuInfo, max_gpc_count), 0x78);
        assert_eq!(offset_of!(UvmGpuInfo, tpc_count), 0x7c);
        assert_eq!(offset_of!(UvmGpuInfo, max_tpc_per_gpc_count), 0x80);
        assert_eq!(offset_of!(UvmGpuInfo, access_cntr_buffer_count), 0x84);
        assert_eq!(offset_of!(UvmGpuInfo, smc_swizz_id), 0x8c);
        assert_eq!(offset_of!(UvmGpuInfo, gpu_conf_compute_caps), 0x98);
        assert_eq!(offset_of!(UvmGpuInfo, sysmem_link_rate_mbps), 0xa0);
        assert_eq!(offset_of!(UvmGpuInfo, system_memory_window_size), 0xb0);
        assert_eq!(offset_of!(UvmGpuInfo, connected_to_switch), 0xb8);
        assert_eq!(offset_of!(UvmGpuInfo, egm_enabled), 0xc8);
        assert_eq!(offset_of!(UvmGpuInfo, egm_peer_id), 0xc9);
        assert_eq!(
            offset_of!(UvmGpuInfo, nvswitch_egm_memory_window_start),
            0xd8
        );
        assert_eq!(offset_of!(UvmGpuInfo, ats_support), 0xe0);
        assert_eq!(offset_of!(UvmGpuInfo, non_pasid_ats_support), 0xe1);
        assert_eq!(offset_of!(UvmGpuInfo, cdmm_enabled), 0xe2);
        assert_eq!(offset_of!(UvmGpuInfo, nvl_direct_connect), 0xe3);
    }
}
