//! RM controls that `gsp_bringup` never forwards to GSP-RM as a flat parameter block.
//!
//! Stock almost never hands GSP-RM a parameter block that holds a user pointer, in 620.73.04 or
//! in 580.178.04. rmapi copies the embedded buffers in (`embeddedParamCopyIn`, src/nvidia/src/
//! kernel/rmapi/embedded_param_copy.c; GPU_EXEC_REG_OPS at :478-488 in 620, :507-517 in 580), and
//! CPU-RM then FINN-serializes the control (`rpcRmApiControl_GSP`, src/nvidia/src/kernel/vgpu/
//! rpc.c:11503-11512 in 620, :10929-10938 in 580), sends a dedicated RPC (GPU_EXEC_REG_OPS as
//! `NV_RM_RPC_GPU_EXEC_REG_OPS` with the ops inline, src/nvidia/src/kernel/gpu/subdevice/
//! subdevice_ctrl_gpu_regops.c:205-231 in both) or answers it alone (FB_GET_BAR1_OFFSET from its
//! own CPU mappings, src/nvidia/src/kernel/gpu/mem_mgr/mem_mgr_ctrl.c:299-322 in 620, :310-333 in
//! 580). The deprecated v1 controls are converted to their V2 form before any export table is
//! searched (`rmDeprecatedControlTable`, src/nvidia/interface/deprecated/
//! rmapi_deprecated_control.c:78-88 in both, called from src/nvidia/src/kernel/rmapi/
//! entry_points.c:498 in 620, :500 in 580).
//!
//! The exceptions are the exported controls flagged `RMCTRL_FLAGS_ROUTE_TO_PHYSICAL` (0x40,
//! src/nvidia/inc/kernel/rmapi/control.h:230 in 620, :233 in 580) that FINN does not serialize,
//! three in both releases: NV5080_CTRL_CMD_DEFERRED_API (0x5080_0101),
//! NV5080_CTRL_CMD_DEFERRED_API_INTERNAL (0x5080_0104) and
//! NVB06F_CTRL_CMD_MIGRATE_ENGINE_CTX_DATA (0xb06f_010d). For those, `serverSerializeCtrlDown`
//! returns with the block unchanged (src/nvidia/src/kernel/rmapi/rmapi_finn.c:85-87 in 620,
//! :86-88 in 580) and `rmresControl_Prologue_IMPL` sends it to GSP-RM as it is
//! (src/nvidia/src/kernel/rmapi/resource.c:254, `NV_RM_RPC_CONTROL` at :289, both releases).
//! They are on no list here, so `gsp_bringup` forwards them flat as stock does, and
//! MIGRATE_ENGINE_CTX_DATA on a channel GSP-RM created reaches GSP-RM rather than nvdriver's own
//! server, which does not hold that channel. One difference remains: for MIGRATE_ENGINE_CTX_DATA
//! stock first copies `pEngineCtxBuff` in (embedded_param_copy.c:661-672 in 620, :673-684 in
//! 580), so the `NvP64` GSP-RM receives is the address of CPU-RM's kernel copy, where
//! `gsp_bringup` passes the caller's block unchanged.
//!
//! `tools/check_pointer_controls.py` recomputes the lists from the open-gpu-kernel-modules tree
//! of either release, and the controls stock forwards flat from the method flags and the FINN
//! serializer. A "user pointer" here is an `NvP64` member; the script does not look at plain
//! `T *` members.

use super::gsp_rpc::GspAbiVersion;
use crate::rmapi::escape;

/// Every control the RM of 620.73.04 exports (the NVOC method tables, `generated/g_*_nvoc.c`)
/// whose parameter struct holds an `NvP64`, directly or in a nested struct or union, less the
/// three ROUTE_TO_PHYSICAL controls stock forwards flat (module doc): 53 commands, the same in
/// 620.70.06. Sorted: [`holds_user_pointer`] binary-searches it.
pub const NVP64_CONTROLS_620: [u32; 53] = [
    0x0000_0127, // NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS
    0x0000_0130, // NV0000_CTRL_CMD_SYSTEM_EXECUTE_ACPI_METHOD
    0x0000_013b, // NV0000_CTRL_CMD_SYSTEM_NVPCF_GET_POWER_MODE_INFO
    0x0000_0202, // NV0000_CTRL_CMD_GPU_GET_ID_INFO
    0x0000_0283, // NV0000_CTRL_CMD_IDLE_CHANNELS
    0x0000_0285, // NV0000_CTRL_CMD_PUSH_UCODE_IMAGE
    0x0000_0602, // NV0000_CTRL_CMD_NVD_GET_DUMP
    0x003e_0103, // NV003E_CTRL_CMD_GET_SURFACE_PHYS_PAGES
    0x0041_0110, // NV0041_CTRL_CMD_GET_SURFACE_INFO
    0x0073_0120, // NV0073_CTRL_CMD_SYSTEM_EXECUTE_ACPI_METHOD
    0x0080_0201, // NV0080_CTRL_CMD_GPU_GET_CLASSLIST
    0x0080_1102, // NV0080_CTRL_CMD_GR_GET_CAPS
    0x0080_1104, // NV0080_CTRL_CMD_GR_GET_INFO
    0x0080_1301, // NV0080_CTRL_CMD_FB_GET_CAPS
    0x0080_1401, // NV0080_CTRL_CMD_HOST_GET_CAPS
    0x0080_1701, // NV0080_CTRL_CMD_FIFO_GET_CAPS
    0x0080_170d, // NV0080_CTRL_CMD_FIFO_GET_CHANNELLIST
    0x0080_180f, // NV0080_CTRL_CMD_DMA_UPDATE_PDE_2
    0x00fd_0103, // NV00FD_CTRL_CMD_REGISTER_EVENT
    0x2080_0122, // NV2080_CTRL_CMD_GPU_EXEC_REG_OPS
    0x2080_0123, // NV2080_CTRL_CMD_GPU_GET_ENGINES
    0x2080_0124, // NV2080_CTRL_CMD_GPU_GET_ENGINE_CLASSLIST
    0x2080_016e, // NV2080_CTRL_GPU_GET_NVENC_SW_SESSION_INFO
    0x2080_01e8, // NV2080_CTRL_CMD_GPU_RPC_GSP_TEST
    0x2080_01f2, // NV2080_CTRL_CMD_GSP_CRYPTO_CONTROL
    0x2080_110b, // NV2080_CTRL_CMD_FIFO_DISABLE_CHANNELS
    0x2080_1201, // NV2080_CTRL_CMD_GR_GET_INFO
    0x2080_1219, // NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_INFO (in NV2080_CTRL_GR_CTX_BUFFER_INFO)
    0x2080_1310, // NV2080_CTRL_CMD_FB_GET_BAR1_OFFSET
    0x2080_2204, // NV2080_CTRL_CMD_RC_READ_VIRTUAL_MEM
    0x2080_2402, // NV2080_CTRL_CMD_NVD_GET_DUMP
    0x2080_2a01, // NV2080_CTRL_CMD_CE_GET_CAPS
    0x2080_3124, // NV2080_CTRL_CMD_FLCN_GET_CTX_BUFFER_INFO
    0x402c_0102, // NV402C_CTRL_CMD_I2C_INDEXED
    0x402c_0105, // NV402C_CTRL_CMD_I2C_TRANSACTION (in NV402C_CTRL_I2C_TRANSACTION_DATA)
    0x5080_0103, // NV5080_CTRL_CMD_DEFERRED_API_V2 (in NV2080_CTRL_FIFO_DISABLE_CHANNELS_PARAMS)
    0x83de_0315, // NV83DE_CTRL_CMD_DEBUG_READ_MEMORY
    0x83de_0316, // NV83DE_CTRL_CMD_DEBUG_WRITE_MEMORY
    0x83de_031a, // NV83DE_CTRL_CMD_READ_SURFACE (in NV83DE_CTRL_DEBUG_ACCESS_OP)
    0x83de_031b, // NV83DE_CTRL_CMD_WRITE_SURFACE (in NV83DE_CTRL_DEBUG_ACCESS_OP)
    0x83de_0326, // NV83DE_CTRL_CMD_DEBUG_READ_BATCH_MEMORY
    0x83de_0327, // NV83DE_CTRL_CMD_DEBUG_WRITE_BATCH_MEMORY
    0x90f1_0101, // NV90F1_CTRL_CMD_VASPACE_GET_GMMU_FORMAT
    0xa080_0301, // NVA080_CTRL_CMD_VGPU_GET_CONFIG
    0xa083_0103, // NVA083_CTRL_CMD_VIRTUAL_DISPLAY_GET_DEFAULT_EDID
    0xa0bc_0101, // NVA0BC_CTRL_CMD_NVENC_SW_SESSION_UPDATE_INFO
    0xb069_0106, // NVB069_CTRL_CMD_FAULTBUFFER_GET_REGISTER_MAPPINGS
    0xb06f_010c, // NVB06F_CTRL_CMD_GET_ENGINE_CTX_DATA
    0xc365_0106, // NVC365_CTRL_CMD_ACCESS_CNTR_BUFFER_GET_REGISTER_MAPPINGS
    0xc369_0101, // NVC369_CTRL_CMD_MMU_FAULT_BUFFER_REGISTER_NON_REPLAY_BUF
    0xc369_0102, // NVC369_CTRL_CMD_MMU_FAULT_BUFFER_UNREGISTER_NON_REPLAY_BUF
    0xc369_0103, // NVC369_CTRL_CMD_MMU_FAULT_BUFFER_REGISTER_REPLAY_BUF
    0xc369_0104, // NVC369_CTRL_CMD_MMU_FAULT_BUFFER_UNREGISTER_REPLAY_BUF
];

/// Every control the RM of 580.178.04 exports whose parameter struct holds an `NvP64`, less the
/// same three ROUTE_TO_PHYSICAL controls stock forwards flat, found the same way in the
/// 580.178.04 tree: 50 commands. These are the 620 list without three entries.
/// NV0000_CTRL_CMD_SYSTEM_NVPCF_GET_POWER_MODE_INFO is exported, but 580's parameter struct has
/// no `inOutData` (ctrl0000system.h:2136). NV2080_CTRL_CMD_GSP_CRYPTO_CONTROL and
/// NVA083_CTRL_CMD_VIRTUAL_DISPLAY_GET_DEFAULT_EDID are neither exported nor defined in 580.
/// Sorted: [`holds_user_pointer`] binary-searches it.
pub const NVP64_CONTROLS_580: [u32; 50] = [
    0x0000_0127, // NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS
    0x0000_0130, // NV0000_CTRL_CMD_SYSTEM_EXECUTE_ACPI_METHOD
    0x0000_0202, // NV0000_CTRL_CMD_GPU_GET_ID_INFO
    0x0000_0283, // NV0000_CTRL_CMD_IDLE_CHANNELS
    0x0000_0285, // NV0000_CTRL_CMD_PUSH_UCODE_IMAGE
    0x0000_0602, // NV0000_CTRL_CMD_NVD_GET_DUMP
    0x003e_0103, // NV003E_CTRL_CMD_GET_SURFACE_PHYS_PAGES
    0x0041_0110, // NV0041_CTRL_CMD_GET_SURFACE_INFO
    0x0073_0120, // NV0073_CTRL_CMD_SYSTEM_EXECUTE_ACPI_METHOD
    0x0080_0201, // NV0080_CTRL_CMD_GPU_GET_CLASSLIST
    0x0080_1102, // NV0080_CTRL_CMD_GR_GET_CAPS
    0x0080_1104, // NV0080_CTRL_CMD_GR_GET_INFO
    0x0080_1301, // NV0080_CTRL_CMD_FB_GET_CAPS
    0x0080_1401, // NV0080_CTRL_CMD_HOST_GET_CAPS
    0x0080_1701, // NV0080_CTRL_CMD_FIFO_GET_CAPS
    0x0080_170d, // NV0080_CTRL_CMD_FIFO_GET_CHANNELLIST
    0x0080_180f, // NV0080_CTRL_CMD_DMA_UPDATE_PDE_2
    0x00fd_0103, // NV00FD_CTRL_CMD_REGISTER_EVENT
    0x2080_0122, // NV2080_CTRL_CMD_GPU_EXEC_REG_OPS
    0x2080_0123, // NV2080_CTRL_CMD_GPU_GET_ENGINES
    0x2080_0124, // NV2080_CTRL_CMD_GPU_GET_ENGINE_CLASSLIST
    0x2080_016e, // NV2080_CTRL_GPU_GET_NVENC_SW_SESSION_INFO
    0x2080_01e8, // NV2080_CTRL_CMD_GPU_RPC_GSP_TEST
    0x2080_110b, // NV2080_CTRL_CMD_FIFO_DISABLE_CHANNELS
    0x2080_1201, // NV2080_CTRL_CMD_GR_GET_INFO
    0x2080_1219, // NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_INFO (in NV2080_CTRL_GR_CTX_BUFFER_INFO)
    0x2080_1310, // NV2080_CTRL_CMD_FB_GET_BAR1_OFFSET
    0x2080_2204, // NV2080_CTRL_CMD_RC_READ_VIRTUAL_MEM
    0x2080_2402, // NV2080_CTRL_CMD_NVD_GET_DUMP
    0x2080_2a01, // NV2080_CTRL_CMD_CE_GET_CAPS
    0x2080_3124, // NV2080_CTRL_CMD_FLCN_GET_CTX_BUFFER_INFO
    0x402c_0102, // NV402C_CTRL_CMD_I2C_INDEXED
    0x402c_0105, // NV402C_CTRL_CMD_I2C_TRANSACTION (in NV402C_CTRL_I2C_TRANSACTION_DATA)
    0x5080_0103, // NV5080_CTRL_CMD_DEFERRED_API_V2 (in NV2080_CTRL_FIFO_DISABLE_CHANNELS_PARAMS)
    0x83de_0315, // NV83DE_CTRL_CMD_DEBUG_READ_MEMORY
    0x83de_0316, // NV83DE_CTRL_CMD_DEBUG_WRITE_MEMORY
    0x83de_031a, // NV83DE_CTRL_CMD_READ_SURFACE (in NV83DE_CTRL_DEBUG_ACCESS_OP)
    0x83de_031b, // NV83DE_CTRL_CMD_WRITE_SURFACE (in NV83DE_CTRL_DEBUG_ACCESS_OP)
    0x83de_0326, // NV83DE_CTRL_CMD_DEBUG_READ_BATCH_MEMORY
    0x83de_0327, // NV83DE_CTRL_CMD_DEBUG_WRITE_BATCH_MEMORY
    0x90f1_0101, // NV90F1_CTRL_CMD_VASPACE_GET_GMMU_FORMAT
    0xa080_0301, // NVA080_CTRL_CMD_VGPU_GET_CONFIG
    0xa0bc_0101, // NVA0BC_CTRL_CMD_NVENC_SW_SESSION_UPDATE_INFO
    0xb069_0106, // NVB069_CTRL_CMD_FAULTBUFFER_GET_REGISTER_MAPPINGS
    0xb06f_010c, // NVB06F_CTRL_CMD_GET_ENGINE_CTX_DATA
    0xc365_0106, // NVC365_CTRL_CMD_ACCESS_CNTR_BUFFER_GET_REGISTER_MAPPINGS
    0xc369_0101, // NVC369_CTRL_CMD_MMU_FAULT_BUFFER_REGISTER_NON_REPLAY_BUF
    0xc369_0102, // NVC369_CTRL_CMD_MMU_FAULT_BUFFER_UNREGISTER_NON_REPLAY_BUF
    0xc369_0103, // NVC369_CTRL_CMD_MMU_FAULT_BUFFER_REGISTER_REPLAY_BUF
    0xc369_0104, // NVC369_CTRL_CMD_MMU_FAULT_BUFFER_UNREGISTER_REPLAY_BUF
];

/// Controls outside the NvP64 lists that stock does not send to GSP-RM flat either, the same 13 in
/// 620.73.04 and 580.178.04:
/// the rest of the FINN serializer's list (`finnUnserializedInterfaceSize_*`,
/// src/nvidia/interface/rmapi/src/g_finn_rm_api.c), whose commands the RM no longer exports or
/// whose buffer is inline, and the deprecated v1 controls (`rmDeprecatedControlTable`), several
/// of which nvdriver copies a nested buffer for (`rmapi::node::Node::nested_plan`).
pub const POINTER_CONTROLS: [u32; 13] = [
    // FINN-serialized (620.73.04 and 580.178.04)
    0x0080_1b01, // NV0080_CTRL_CMD_NVENC_GET_CAPS (also deprecated, as MSENC_GET_CAPS)
    0x2080_0610, // NV2080_CTRL_CMD_I2C_ACCESS
    0x2080_0806, // NV2080_CTRL_CMD_BIOS_GET_NBSI_OBJ
    0x2080_2083, // NV2080_CTRL_PERF_GET_GPUMON_PERFMON_UTIL_SAMPLES_PARAM (message 0x83)
    0xb06f_0111, // NVB06F_CTRL_CMD_SAVE_ENGINE_CTX_DATA
    0xb06f_0112, // NVB06F_CTRL_CMD_RESTORE_ENGINE_CTX_DATA
    // rmDeprecatedControlTable
    0x0000_0101, // NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION
    0x0073_136a, // NV0073_CTRL_CMD_DP_SET_MSA_PROPERTIES
    0x0080_1c01, // NV0080_CTRL_CMD_BSP_GET_CAPS
    0x2080_0101, // NV2080_CTRL_CMD_GPU_GET_INFO
    0x2080_0802, // NV2080_CTRL_CMD_BIOS_GET_INFO
    0x2080_1301, // NV2080_CTRL_CMD_FB_GET_INFO
    0x2080_1802, // NV2080_CTRL_CMD_BUS_GET_INFO
];

/// Whether the parameters of `cmd` hold a user pointer under `abi` that stock of that release
/// does not send to GSP-RM flat, or stock never sends it flat for another reason:
/// [`NVP64_CONTROLS_620`] or [`NVP64_CONTROLS_580`], and [`POINTER_CONTROLS`]. False for the three
/// ROUTE_TO_PHYSICAL controls stock forwards flat although they hold an `NvP64` (module doc).
pub fn holds_user_pointer(abi: GspAbiVersion, cmd: u32) -> bool {
    let nvp64: &[u32] = match abi {
        GspAbiVersion::R620 => &NVP64_CONTROLS_620,
        GspAbiVersion::R580 => &NVP64_CONTROLS_580,
    };
    nvp64.binary_search(&cmd).is_ok() || POINTER_CONTROLS.contains(&cmd)
}

/// Whether `gsp_bringup` may forward the control `cmd` to GSP-RM as a flat block under `abi`: not
/// when [`holds_user_pointer`]; nvdriver's own server answers it instead.
pub fn forwards_flat(abi: GspAbiVersion, cmd: u32) -> bool {
    !holds_user_pointer(abi, cmd)
}

/// The check `gsp_bringup::forward_escape` makes before it forwards an escape: whether the escape
/// `escape` with the top-level block `top` may go to GSP-RM flat under `abi`. Only
/// `NV_ESC_RM_CONTROL` with a full `NVOS54_PARAMETERS` block (0x20 bytes, the command at +8) is
/// looked at; for it, [`forwards_flat`] decides. Every other escape, and a shorter block, is
/// left to the forwarder as before.
///
/// A control in `server::gsp_host_side_control` (CPU-RM-only in stock, no ROUTE_TO_PHYSICAL) is not
/// forwarded: both dispatch sites (ioctl and kernel modeset escape) reach GSP-RM only through
/// `gsp_bringup::forward_escape`, which asks this first, so nvdriver's own server answers it. The rule is
/// `server::gsp_forwarder_keeps_host_side`, the same as `ControlNode::gsp_forward_allowed`'s (a GSS-legacy
/// command under 615 still forwards).
pub fn escape_forwards_flat(abi: GspAbiVersion, escape: u32, top: &[u8]) -> bool {
    if escape != escape::RM_CONTROL || top.len() < 0x20 {
        return true;
    }
    let cmd = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
    !crate::rmapi::server::gsp_forwarder_keeps_host_side(cmd) && forwards_flat(abi, cmd)
}

/// The check the GA10x route (`gsp_route::pre`, `ga10x_gsp=1`) makes before it forwards the
/// control `cmd` to GSP-RM as a flat block: not when the caller's block carries a nested buffer
/// (`nested_empty` false), not for the v1 pointer controls nvdriver answers itself, and not
/// when [`holds_user_pointer`] under either ABI. GA10x GSP-RM speaks R580 (`ga10x_gsp::RPC_ABI`)
/// but the caller's block can be in the R620 layout, so both lists apply. A flat block puts
/// the caller's `NvP64` into GSP-RM as a pointer in GSP-RM's own address space.
pub fn ga10x_route_forwards_flat(cmd: u32, nested_empty: bool) -> bool {
    nested_empty
        && !matches!(
            cmd,
            0x0080_1102 | 0x0080_1301 | 0x0080_1401 | 0x0080_1701 | 0x0080_1801 | 0x2080_2a01
        )
        // NVP64_CONTROLS_620 holds every NVP64_CONTROLS_580 entry (tested), so this covers both.
        && !holds_user_pointer(GspAbiVersion::R620, cmd)
}

#[cfg(test)]
#[path = "gsp_pointer_controls_tests.rs"]
mod tests;
